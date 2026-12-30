//! Tests of the resource watcher's wait ([`super::CancelSignal`]). What it does with a download is
//! tested on real generations in `runner/runtime_tests.rs`.

use super::*;
use std::time::Instant;

/// The resources watcher's wait: an event arrives as soon as it is sent; a cancel (of the
/// token or a parent) ends a wait with no event within a second, with the channel still
/// open; a disconnected channel ends it too.
#[test]
fn cancel_signal_wakes_a_channel_wait() {
    let (tx, rx) = crossbeam_channel::unbounded::<u32>();
    let parent = CancellationToken::new();
    let mut stop = CancelSignal::new(parent.child_token());
    tx.send(7).unwrap();
    assert_eq!(stop.recv(&rx), Some(7));

    let h = std::thread::spawn(move || {
        let got = stop.recv(&rx);
        (got, rx)
    });
    std::thread::sleep(Duration::from_millis(50));
    assert!(!h.is_finished(), "returned with no event and no cancel");
    let t = Instant::now();
    parent.cancel();
    while !h.is_finished() {
        assert!(
            t.elapsed() < Duration::from_secs(1),
            "the cancel did not wake the wait"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let (got, _rx) = h.join().unwrap();
    assert_eq!(got, None);
    drop(tx);

    let (tx, rx) = crossbeam_channel::unbounded::<u32>();
    drop(tx);
    assert_eq!(CancelSignal::new(CancellationToken::new()).recv(&rx), None);
}
