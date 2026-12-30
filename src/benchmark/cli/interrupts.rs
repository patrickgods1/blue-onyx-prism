//! Ctrl-C of a benchmark run ([`Interrupts`]): the first one cancels the run, the second quits; and what
//! a cancelled run says.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// The error of a run Ctrl-C cancelled: `finished` models swept, saved to `saved` (None = nothing
/// saved: a run of single devices, `--no-save`, or no model finished).
pub(super) fn cancelled_message(finished: usize, saved: Option<&Path>) -> String {
    match saved {
        Some(p) if finished > 0 => format!(
            "the benchmark was cancelled; the {finished} model(s) it finished were saved to {}",
            p.display()
        ),
        _ => "the benchmark was cancelled; nothing was saved".to_string(),
    }
}

/// Ctrl-C (and SIGTERM on Unix, Ctrl-Break on Windows) of a CLI benchmark: the first sets the
/// cancel flag, so the run stops at its next check and unwinds normally (its breadcrumb goes, the
/// priority is restored, the results lock is released); a second one quits at once (exit 130).
/// Stops listening when dropped. Without it the default handler would end the process mid-run,
/// leaving a breadcrumb the next start reports as an interrupted run.
pub(super) struct Interrupts {
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Interrupts {
    pub(super) fn cancel(cancel: Arc<AtomicBool>) -> Self {
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let thread = std::thread::Builder::new()
            .name("ctrl-c".into())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        tracing::warn!("Ctrl-C will not cancel the benchmark cleanly: {e}");
                        return;
                    }
                };
                rt.block_on(async move {
                    let mut signals = Signals::new();
                    interrupt_loop(rx, &mut signals, &cancel, || std::process::exit(130)).await;
                });
            });
        match thread {
            Ok(t) => Self {
                stop: Some(tx),
                thread: Some(t),
            },
            Err(e) => {
                tracing::warn!("Ctrl-C will not cancel the benchmark cleanly: {e}");
                Self {
                    stop: None,
                    thread: None,
                }
            }
        }
    }
}

impl Drop for Interrupts {
    fn drop(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The signals [`Interrupts`] listens to.
struct Signals {
    #[cfg(unix)]
    term: Option<tokio::signal::unix::Signal>,
    #[cfg(windows)]
    brk: Option<tokio::signal::windows::CtrlBreak>,
}

impl Signals {
    fn new() -> Self {
        Self {
            #[cfg(unix)]
            term: tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok(),
            #[cfg(windows)]
            brk: tokio::signal::windows::ctrl_break().ok(),
        }
    }
}

/// Where [`interrupt_loop`] hears of interrupts.
trait Interrupt {
    /// The next interrupt; None when they cannot be listened to.
    fn next(&mut self) -> impl std::future::Future<Output = Option<()>>;
}

impl Interrupt for Signals {
    async fn next(&mut self) -> Option<()> {
        #[cfg(unix)]
        let other = async {
            match self.term.as_mut() {
                Some(t) => t.recv().await,
                None => std::future::pending().await,
            }
        };
        #[cfg(windows)]
        let other = async {
            match self.brk.as_mut() {
                Some(b) => b.recv().await,
                None => std::future::pending().await,
            }
        };
        #[cfg(not(any(unix, windows)))]
        let other = std::future::pending::<Option<()>>();
        tokio::select! {
            r = tokio::signal::ctrl_c() => r.ok(),
            r = other => r,
        }
    }
}

/// [`Interrupts`]' loop: the first interrupt from `source` sets `cancel` (and says so on
/// stderr), the second calls `quit`; `done` firing (the run ended) ends it.
async fn interrupt_loop(
    mut done: tokio::sync::oneshot::Receiver<()>,
    source: &mut impl Interrupt,
    cancel: &AtomicBool,
    quit: impl FnOnce(),
) {
    tokio::select! {
        _ = &mut done => return,
        r = source.next() => if r.is_none() { return },
    }
    eprintln!(
        "Ctrl-C: cancelling the benchmark; the device in hand stops at its next step (a compile \
         in progress ends first). Press Ctrl-C again to quit at once."
    );
    cancel.store(true, Ordering::SeqCst);
    tokio::select! {
        _ = &mut done => {}
        r = source.next() => if r.is_some() { quit() },
    }
}

#[cfg(test)]
mod tests;
