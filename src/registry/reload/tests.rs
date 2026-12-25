//! Tests of the pieces of a reload ([`super`]): the bounded wait for the runtimes lock, the wait
//! for a replacement, and the texts. Whole reloads are in `registry/reload_tests.rs`.

use super::*;
use crate::metrics::Metrics;
use crate::registry::RuntimeInfo;

#[test]
fn bounded_lock_wait_gives_up_on_a_busy_lock() {
    let m = Arc::new(Mutex::new(1u32));
    assert_eq!(
        try_lock_within(&m, Duration::from_millis(10)).map(|g| *g),
        Some(1)
    );
    // Held for the whole wait (a compiling model): give up after about `wait`.
    let held = m.lock().unwrap();
    let t = Instant::now();
    assert!(try_lock_within(&m, Duration::from_millis(100)).is_none());
    let waited = t.elapsed();
    assert!(waited >= Duration::from_millis(100), "{waited:?}");
    assert!(waited < Duration::from_secs(2), "{waited:?}");
    drop(held);
    // Released during the wait: taken.
    let m2 = m.clone();
    let g = m.lock().unwrap();
    let h = std::thread::spawn(move || try_lock_within(&m2, Duration::from_secs(5)).map(|g| *g));
    std::thread::sleep(Duration::from_millis(50));
    drop(g);
    assert_eq!(h.join().unwrap(), Some(1));
    assert_eq!(RELOAD_LOCK_WAIT, Duration::from_secs(2));
}

/// The `swap-{name}` wait sleeps on the gate: a replacement that stays `Initializing` is
/// looked at about once per recheck (the old 50 ms poll looked ~10 times in 500 ms), a
/// cancel ends the wait at once, and a replacement that turns Ready ends it at once.
#[test]
fn swap_wait_sleeps_on_the_gate_and_ends_at_once() {
    use crate::startup::StateHandle;
    let wait = |state: StateHandle, gate: LoadGate, stop: CancellationToken| {
        std::thread::spawn(move || {
            await_replacement(
                &state,
                &gate,
                &stop,
                || true,
                Duration::from_secs(60),
                Duration::from_millis(250),
            )
        })
    };
    let until_done = |h: &std::thread::JoinHandle<(SwapEnd, u32)>, what: &str| {
        let t = Instant::now();
        while !h.is_finished() {
            assert!(t.elapsed() < Duration::from_secs(1), "{what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    };

    // Stays Initializing: one look, then asleep until the cancel.
    let (state, gate, stop) = (
        StateHandle::new(),
        LoadGate::new(),
        CancellationToken::new(),
    );
    let h = wait(state.clone(), gate.clone(), stop.child_token());
    std::thread::sleep(Duration::from_millis(500));
    assert!(!h.is_finished());
    stop.cancel();
    until_done(&h, "a cancel did not end the wait within 1 s");
    let (end, looks) = h.join().unwrap();
    assert_eq!(end, SwapEnd::Gone);
    assert!(looks <= 2, "{looks} looks in 500 ms while Initializing");

    // Turns Ready (the state is set before the gate opens): taken over at once.
    let (state, gate, stop) = (
        StateHandle::new(),
        LoadGate::new(),
        CancellationToken::new(),
    );
    let h = wait(state.clone(), gate.clone(), stop.clone());
    std::thread::sleep(Duration::from_millis(50));
    state.set(ModelState::Ready);
    gate.open();
    until_done(&h, "a Ready replacement was not taken within 1 s");
    assert_eq!(h.join().unwrap().0, SwapEnd::Ready);

    // Failed works the same way.
    let (state, gate, stop) = (
        StateHandle::new(),
        LoadGate::new(),
        CancellationToken::new(),
    );
    let h = wait(state.clone(), gate.clone(), stop.clone());
    state.set(ModelState::Failed("no device".into()));
    gate.open();
    until_done(&h, "a Failed replacement was not seen within 1 s");
    assert_eq!(h.join().unwrap().0, SwapEnd::Failed);

    // Waiting for a download (gate open, still Initializing): looks at the slower poll,
    // then takes over once it is Ready.
    let (state, gate, stop) = (
        StateHandle::new(),
        LoadGate::new(),
        CancellationToken::new(),
    );
    gate.open();
    state.set_waiting_for_download("downloading 42%");
    let h = wait(state.clone(), gate.clone(), stop.clone());
    std::thread::sleep(Duration::from_millis(600));
    state.set(ModelState::Ready);
    let t = Instant::now();
    while !h.is_finished() {
        assert!(
            t.elapsed() < Duration::from_secs(2),
            "not taken after the download"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let (end, looks) = h.join().unwrap();
    assert_eq!(end, SwapEnd::Ready);
    assert!(looks <= 5, "{looks} looks in ~600 ms of a download wait");

    // No longer pending (put in place by make_room): ends at the next recheck.
    let (state, gate) = (StateHandle::new(), LoadGate::new());
    let pending = std::sync::atomic::AtomicBool::new(true);
    std::thread::scope(|sc| {
        let h = sc.spawn(|| {
            await_replacement(
                &state,
                &gate,
                &CancellationToken::new(),
                || pending.load(std::sync::atomic::Ordering::SeqCst),
                Duration::from_millis(100),
                Duration::from_millis(250),
            )
        });
        pending.store(false, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(h.join().unwrap().0, SwapEnd::Gone);
    });
}

#[test]
fn registries_from_handles_cannot_reload() {
    let metrics = Metrics::new("0");
    let reg = ModelRegistry::from_handles(
        vec![WorkerHandle::failed("a", "test", metrics.model("a"))],
        Some(0),
        RuntimeInfo::default(),
    );
    assert!(!reg.can_reload());
    let c = Config::default();
    assert!(reg.reload_model("a", &c, None).is_err());
    assert_eq!(reg.reloads("a"), 0);
    assert_eq!(reg.names(), ["a"]);
}

#[test]
fn reload_texts() {
    let r = Reload::Spawned {
        name: "m".into(),
        device: "OpenVINO CPU".into(),
        replaced: true,
    };
    assert_eq!(r.describe(), "reloading m on OpenVINO CPU");
    let r = Reload::Spawned {
        name: "m".into(),
        device: "auto".into(),
        replaced: false,
    };
    assert_eq!(r.describe(), "loading m on auto");
    assert_eq!(
        Reload::Stopped { name: "m".into() }.describe(),
        "stopping m"
    );
}
