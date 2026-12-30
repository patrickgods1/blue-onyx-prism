//! Tests of stopping workers ([`super`]): the `stop-{name}` helper, and the shutdown of all of
//! them.

use super::*;
use crate::metrics::Metrics;
use crate::registry::RuntimeInfo;
use std::sync::Arc;

/// A slot whose "worker" thread runs until its token is cancelled, or for `ignore` when it
/// ignores the token (a compile that cannot be interrupted).
fn slot_of(name: &str, ignore: Option<Duration>) -> WorkerSlot {
    let stop = CancellationToken::new();
    let seen = stop.clone();
    let join = std::thread::spawn(move || match ignore {
        Some(d) => std::thread::sleep(d),
        None => {
            while !seen.is_cancelled() {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    });
    let metrics = Arc::new(crate::metrics::ModelMetrics::new(name, "auto", ""));
    WorkerSlot {
        handle: Arc::new(WorkerHandle::failed(name, "test", metrics)),
        stop,
        join: Some(join),
    }
}

/// RA-038: a helper that cannot be started still cancels the worker's token, as its comment
/// always claimed (before, the token was dropped uncancelled with the closure).
#[test]
fn a_retire_whose_helper_cannot_start_still_stops_the_worker() {
    let slot = slot_of("m", None);
    let stop = slot.stop.clone();
    let helper = retire_worker_with(slot, Stop::at_once(), |_, _| {
        Err(std::io::Error::other("no more threads"))
    });
    assert!(helper.is_none());
    assert!(stop.is_cancelled());
}

/// RA-016: the `stop-{name}` helper leaves a worker that does not end after its cancel
/// (inside a compile) behind after its join wait, instead of blocking in `join` (and with
/// it `ModelRegistry::shutdown`).
#[test]
fn a_retire_helper_leaves_a_worker_that_does_not_stop() {
    let slot = slot_of("m", Some(Duration::from_secs(5)));
    let how = Stop {
        join: Duration::from_millis(200),
        ..Stop::at_once()
    };
    let t = Instant::now();
    let helper = retire_worker(slot, how).unwrap();
    helper.join().unwrap();
    let took = t.elapsed();
    assert!(took >= Duration::from_millis(200), "{took:?}");
    assert!(took < Duration::from_secs(4), "{took:?}");
    // A worker that does stop is joined.
    let slot = slot_of("n", None);
    let helper = retire_worker(slot, Stop::at_once()).unwrap();
    let t = Instant::now();
    helper.join().unwrap();
    assert!(t.elapsed() < Duration::from_secs(4));
}

/// `shutdown_by` over hand-built slots: the ones that stop are joined, the others left
/// behind at the shared deadline, and an empty registry has nothing to wait for.
#[test]
fn shutdown_by_joins_what_stops_and_leaves_the_rest() {
    let reg = ModelRegistry::from_handles(Vec::new(), None, RuntimeInfo::default());
    {
        let mut s = reg.write();
        s.workers = vec![
            slot_of("slow1", Some(Duration::from_secs(5))),
            slot_of("quick", None),
            slot_of("slow2", Some(Duration::from_secs(5))),
        ];
        s.rebuild_names();
    }
    let t = Instant::now();
    let stopped = reg.shutdown_by(Instant::now() + Duration::from_millis(300));
    let took = t.elapsed();
    assert_eq!(stopped.joined, 1, "{stopped:?}");
    assert_eq!(stopped.left, ["slow1", "slow2"], "{stopped:?}");
    assert!(took < Duration::from_secs(2), "{took:?}");
    assert!(reg.names().is_empty());
    let again = reg.shutdown_by(Instant::now());
    assert_eq!(again.joined, 0);
    assert!(again.left.is_empty());
}

#[test]
fn shutdown_joins_retired_workers() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let metrics = Metrics::new("0");
    let reg = ModelRegistry::from_handles(Vec::new(), None, RuntimeInfo::default());
    let generation = CancellationToken::new();
    let stopped = Arc::new(AtomicBool::new(false));
    // A worker that only exits once its token is cancelled (its sender is still held).
    let stop = generation.child_token();
    let (token, flag) = (stop.clone(), stopped.clone());
    let join = std::thread::spawn(move || {
        while !token.is_cancelled() {
            std::thread::sleep(Duration::from_millis(5));
        }
        std::thread::sleep(Duration::from_millis(50));
        flag.store(true, Ordering::SeqCst);
    });
    let slot = WorkerSlot {
        handle: Arc::new(WorkerHandle::failed("a", "test", metrics.model("a"))),
        stop,
        join: Some(join),
    };
    let how = Stop::draining(&slot.handle);
    reg.served.retire(slot, how);
    // A handle without a thread is cancelled in place; no helper is kept.
    let b_stop = generation.child_token();
    let slot = WorkerSlot {
        handle: Arc::new(WorkerHandle::failed("b", "test", metrics.model("b"))),
        stop: b_stop.clone(),
        join: None,
    };
    let how = Stop::draining(&slot.handle);
    reg.served.retire(slot, how);
    assert!(b_stop.is_cancelled());
    assert_eq!(reg.served.retiring.lock_recover().len(), 1);
    assert!(!stopped.load(Ordering::SeqCst));
    // Cancelling the generation token first (as the runner does) cuts the drain short; the
    // helper then joins the worker, and shutdown joins the helper.
    let t = Instant::now();
    generation.cancel();
    reg.shutdown();
    assert!(
        stopped.load(Ordering::SeqCst),
        "shutdown returned before the worker"
    );
    assert!(t.elapsed() < Duration::from_secs(5));
}
