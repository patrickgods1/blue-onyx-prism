//! Tests of Ctrl-C ([`super`]): the first interrupt, the second, and a run that ends without one.

use super::*;

/// Interrupts from a channel (None: it closed), for [`interrupt_loop`].
struct Fake(tokio::sync::mpsc::UnboundedReceiver<()>);

impl Interrupt for Fake {
    async fn next(&mut self) -> Option<()> {
        self.0.recv().await
    }
}

/// Never an interrupt.
struct Quiet;

impl Interrupt for Quiet {
    async fn next(&mut self) -> Option<()> {
        std::future::pending().await
    }
}

/// Audit 2026-11 phase 1: the first interrupt cancels the run, a second quits; a run that
/// ends stops the listening.
#[tokio::test]
async fn the_first_interrupt_cancels_and_the_second_quits() {
    // Two interrupts.
    let (sig_tx, sig_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    let (_done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
    let (cancel, quit) = (AtomicBool::new(false), AtomicBool::new(false));
    sig_tx.send(()).unwrap();
    sig_tx.send(()).unwrap();
    let mut fake = Fake(sig_rx);
    interrupt_loop(done_rx, &mut fake, &cancel, || {
        quit.store(true, Ordering::SeqCst);
    })
    .await;
    assert!(cancel.load(Ordering::SeqCst) && quit.load(Ordering::SeqCst));

    // One interrupt, then the run ends: cancelled, never quit.
    let (sig_tx, sig_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
    let (cancel, quit) = (AtomicBool::new(false), AtomicBool::new(false));
    sig_tx.send(()).unwrap();
    let ended = async {
        while !cancel.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
        done_tx.send(()).unwrap();
    };
    let mut fake = Fake(sig_rx);
    let listen = interrupt_loop(done_rx, &mut fake, &cancel, || {
        quit.store(true, Ordering::SeqCst);
    });
    tokio::join!(listen, ended);
    assert!(cancel.load(Ordering::SeqCst) && !quit.load(Ordering::SeqCst));
    drop(sig_tx);

    // No interrupt: the run's end stops it, nothing cancelled.
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
    let cancel = AtomicBool::new(false);
    done_tx.send(()).unwrap();
    interrupt_loop(done_rx, &mut Quiet, &cancel, || panic!("quit")).await;
    assert!(!cancel.load(Ordering::SeqCst));
    // Signals that cannot be listened to: nothing happens either.
    let (sig_tx, sig_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    drop(sig_tx);
    let (_keep, done_rx) = tokio::sync::oneshot::channel::<()>();
    interrupt_loop(done_rx, &mut Fake(sig_rx), &cancel, || panic!("quit")).await;
    assert!(!cancel.load(Ordering::SeqCst));
}
