//! Tests of the load gate ([`super`]): what ends a wait.

use super::*;

#[test]
fn gate_and_cancel() {
    let g = LoadGate::new();
    assert!(!g.is_open());
    let token = CancellationToken::new();
    let g2 = g.clone();
    let t2 = token.clone();
    let h = std::thread::spawn(move || g2.wait(&t2));
    std::thread::sleep(Duration::from_millis(20));
    g.open();
    assert!(h.join().unwrap());

    let g = LoadGate::new();
    let t3 = token.clone();
    let g3 = g.clone();
    let h = std::thread::spawn(move || g3.wait(&t3));
    token.cancel();
    assert!(!h.join().unwrap());
}

/// `wait_timeout` ends on the gate, on a cancel of the token or a parent (within a second
/// of a long timeout), or at its timeout; an open gate or a cancelled token answer at once.
#[test]
fn gate_wait_timeout_ends_on_open_cancel_or_time() {
    let g = LoadGate::new();
    let token = CancellationToken::new();
    let t = Instant::now();
    assert_eq!(
        g.wait_timeout(&token, Duration::from_millis(60)),
        GateWait::TimedOut
    );
    assert!(t.elapsed() >= Duration::from_millis(60));

    for through_parent in [false, true] {
        let parent = CancellationToken::new();
        let child = parent.child_token();
        let canceller = if through_parent {
            parent.clone()
        } else {
            child.clone()
        };
        let g2 = g.clone();
        let h = std::thread::spawn(move || g2.wait_timeout(&child, Duration::from_secs(600)));
        std::thread::sleep(Duration::from_millis(30));
        let t = Instant::now();
        canceller.cancel();
        while !h.is_finished() {
            assert!(
                t.elapsed() < Duration::from_secs(1),
                "a cancel did not wake it"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(h.join().unwrap(), GateWait::Cancelled);
    }

    let token = CancellationToken::new();
    let g2 = g.clone();
    let t2 = token.clone();
    let h = std::thread::spawn(move || g2.wait_timeout(&t2, Duration::from_secs(600)));
    std::thread::sleep(Duration::from_millis(30));
    g.open();
    assert_eq!(h.join().unwrap(), GateWait::Open);
    assert_eq!(g.wait_timeout(&token, Duration::ZERO), GateWait::Open);
    token.cancel();
    assert_eq!(
        LoadGate::new().wait_timeout(&token, Duration::from_secs(600)),
        GateWait::Cancelled
    );
}
