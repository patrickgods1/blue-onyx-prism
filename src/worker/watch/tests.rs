//! Tests of the watchdogs ([`super`]): a blocked collect and a slow compile.

use super::*;
use crate::worker::run::session_dead;
use std::sync::Mutex;

fn watch() -> StuckWatch {
    let state = StateHandle::new();
    state.set(ModelState::Ready);
    StuckWatch {
        name: "m".into(),
        device: "openvino:gpu".into(),
        state,
        stuck: Arc::new(AtomicBool::new(false)),
        hangs: Box::leak(Box::new(Hangs::new())),
    }
}

/// The calls marked as hanging on `w`'s device now.
fn hanging(w: &StuckWatch) -> usize {
    let gpu = crate::backend::hang::device_of(&w.device).unwrap();
    w.hangs.hung(&gpu, Instant::now()).map_or(0, |c| c.blocked)
}

/// Blocks until `w`'s watchdog marked the model.
fn wait_marked(w: &StuckWatch) {
    let t = Instant::now();
    while !w.stuck.load(Ordering::Acquire) && t.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The device counts as hung from before the model is marked until the call returns,
/// whatever it returns with; a collect in time marks nothing.
#[test]
fn a_blocked_collect_marks_its_device_until_it_returns() {
    let limit = Duration::from_millis(20);
    let w = watch();
    let seen = collect_watched(&w, Duration::from_secs(60), || Ok(hanging(&w)));
    assert_eq!(seen.unwrap(), 0, "in time");
    assert_eq!(hanging(&w), 0);

    // The mark is there before the model is `Failed` (which waits here for the state): whoever
    // reloads it then must see the device hung.
    let w = watch();
    let seen = collect_watched(&w, limit, || {
        let before_failed = w.state.frozen();
        wait_marked(&w);
        let seen = hanging(&w);
        drop(before_failed);
        Ok(seen)
    });
    assert_eq!(seen.unwrap(), 1, "marked before the model is");
    assert_eq!(w.state.get(), ModelState::Ready);
    assert_eq!(hanging(&w), 0, "gone after a success");

    let w = watch();
    let mut seen = 0;
    let r: Result<()> = collect_watched(&w, limit, || {
        wait_marked(&w);
        seen = hanging(&w);
        anyhow::bail!("device lost")
    });
    assert!(r.is_err());
    assert_eq!(seen, 1);
    assert_eq!(hanging(&w), 0, "gone after an error");

    let w = watch();
    let seen = AtomicBool::new(false);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        collect_watched::<()>(&w, limit, || {
            wait_marked(&w);
            seen.store(hanging(&w) == 1, Ordering::Release);
            panic!("expected: a collect panics");
        })
    }));
    assert!(r.is_err());
    assert!(seen.load(Ordering::Acquire));
    assert_eq!(hanging(&w), 0, "gone after a panic");
}

#[test]
fn stuck_watchdog_marks_failed_and_recovers() {
    // Returns in time: nothing changes.
    let w = watch();
    let r = collect_watched(&w, Duration::from_secs(5), || Ok(7));
    assert_eq!(r.unwrap(), 7);
    assert_eq!(w.state.get(), ModelState::Ready);
    assert!(!w.stuck.load(Ordering::Acquire));

    // Outlasts the limit, then fails: the model stays Failed and is flagged stuck.
    let w = watch();
    let seen = Arc::new(Mutex::new(None));
    let r: Result<()> = collect_watched(&w, Duration::from_millis(20), || {
        let t = Instant::now();
        while !w.stuck.load(Ordering::Acquire) && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(5));
        }
        *seen.lock().unwrap() = Some(w.state.get());
        anyhow::bail!("device lost")
    });
    assert!(r.is_err());
    let ModelState::Failed(msg) = w.state.get() else {
        panic!("expected Failed");
    };
    assert!(msg.starts_with(STUCK_PREFIX), "{msg}");
    assert!(msg.contains("openvino:gpu"), "{msg}");
    assert!(msg.contains("reloaded automatically"), "{msg}");
    assert!(matches!(*seen.lock().unwrap(), Some(ModelState::Failed(_))));
    assert!(w.stuck.load(Ordering::Acquire));

    // Outlasts the limit, then succeeds: Ready again.
    let w = watch();
    let r = collect_watched(&w, Duration::from_millis(20), || {
        let t = Instant::now();
        while !w.stuck.load(Ordering::Acquire) && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(1)
    });
    assert_eq!(r.unwrap(), 1);
    assert_eq!(w.state.get(), ModelState::Ready);
    assert!(!w.stuck.load(Ordering::Acquire));

    // A dead session (marked directly) carries the runtime error.
    let w = watch();
    w.mark(
        Duration::from_secs(3),
        Some(&anyhow::anyhow!("session thread exited")),
    );
    let ModelState::Failed(msg) = w.state.get() else {
        panic!("expected Failed");
    };
    assert!(msg.contains("session thread exited"), "{msg}");
    assert!(!session_dead(&anyhow::anyhow!("x")));
}

// QA-118: a collect that outlasted the limit and then succeeded cleared the stuck flag
// even when this watchdog had not set it (a broken model stayed Failed but unflagged, so
// the supervisor never reloaded it).
#[test]
fn a_late_success_does_not_clear_a_mark_it_did_not_make() {
    let w = watch();
    w.mark_broken("x");
    let r = collect_watched(&w, Duration::from_millis(20), || Ok(1));
    assert_eq!(r.unwrap(), 1);
    assert!(w.stuck.load(Ordering::Acquire), "the broken mark stays");
    let ModelState::Failed(msg) = w.state.get() else {
        panic!("expected Failed");
    };
    assert!(msg.starts_with(BROKEN_PREFIX), "{msg}");
    // Marked broken while overdue: the watchdog's own stuck mark was replaced, so the flag
    // and the broken text stay (clear undoes a stuck mark only).
    let w = watch();
    let r = collect_watched(&w, Duration::from_millis(20), || {
        let t = Instant::now();
        while !w.stuck.load(Ordering::Acquire) && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(5));
        }
        w.mark_broken("y");
        Ok(2)
    });
    assert_eq!(r.unwrap(), 2);
    assert!(w.stuck.load(Ordering::Acquire));
    assert!(matches!(w.state.get(), ModelState::Failed(m) if m.starts_with(BROKEN_PREFIX)));
}

#[test]
fn slow_compile_warns_and_shows_minutes() {
    let state = StateHandle::new();
    state.set_initializing(format!("{COMPILING_ON} openvino:gpu"));
    let slow = SlowCompile {
        after: Duration::from_millis(40),
        tick: Duration::from_millis(5),
    };
    // Fast compile: no warning, detail untouched.
    let (v, warned) = watch_slow_compile("m", "openvino:gpu", &state, slow, || 3);
    assert_eq!((v, warned), (3, 0));
    assert_eq!(state.detail().as_deref(), Some("compiling on openvino:gpu"));
    // Slow compile: the first warning after `after`, repeated at most every `after`.
    let t = Instant::now();
    let (_, warned) = watch_slow_compile("m", "openvino:gpu", &state, slow, || {
        std::thread::sleep(Duration::from_millis(150));
    });
    // The sleep can overrun on a loaded CI runner, so bound the count by the time that
    // actually passed: one warning per `after`, plus one for the first.
    let max = u32::try_from(t.elapsed().as_millis() / 40).unwrap_or(u32::MAX) + 1;
    assert!(
        (1..=max).contains(&warned),
        "{warned} warnings in {:?}",
        t.elapsed()
    );
    let d = state.detail().unwrap();
    assert!(d.starts_with(COMPILING_ON), "{d}");
    assert_eq!(d, "compiling on openvino:gpu for 0 min");
    assert_eq!(
        compiling_for("ort:cuda", Duration::from_secs(7 * 60 + 5)),
        "compiling on ort:cuda for 7 min"
    );
}
