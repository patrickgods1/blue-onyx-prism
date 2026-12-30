//! Tests of the live network table ([`super`]): the first read, kicks, a read that panics and the
//! end of the thread.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn lan_with(subnet: &str) -> Lan {
    Lan::from_interfaces(
        &[Interface {
            addrs: vec![subnet.parse().unwrap()],
            gateways: Vec::new(),
        }],
        false,
    )
}

/// Wait (bounded) until `f` holds.
fn eventually(what: &str, f: impl Fn() -> bool) {
    let end = Instant::now() + Duration::from_secs(10);
    while !f() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// An adapter that appears after start: a kick (a refusal) makes the refresher read again
/// long before its period, and the next snapshot has the new subnet.
#[test]
fn a_kick_reads_the_table_again() {
    let reads = Arc::new(AtomicUsize::new(0));
    let r = reads.clone();
    let state = NetworkState::spawn(
        Box::new(move || {
            if r.fetch_add(1, Ordering::SeqCst) == 0 {
                lan_with("192.168.1.10/24")
            } else {
                lan_with("10.50.0.2/24")
            }
        }),
        false,
        Duration::from_secs(3600),
        Duration::ZERO,
        Duration::from_secs(10),
    );
    let ip: IpAddr = "10.50.0.7".parse().unwrap();
    assert!(!super::super::allowed(ip, &[], &state.snapshot()));
    assert_eq!(reads.load(Ordering::SeqCst), 1);
    state.kick();
    eventually("the second read", || {
        super::super::allowed(ip, &[], &state.snapshot())
    });
    assert_eq!(reads.load(Ordering::SeqCst), 2);
}

/// A first read slower than the start waits for: the rule stays closed (loopback only) and
/// opens the moment the read lands.
#[test]
fn a_slow_first_read_fails_closed_until_it_lands() {
    let release = CancellationToken::new();
    let r = release.clone();
    let started = Instant::now();
    let state = NetworkState::spawn(
        Box::new(move || {
            crate::sync::nap(Duration::from_secs(30), &r);
            lan_with("192.168.1.10/24")
        }),
        false,
        Duration::from_secs(3600),
        Duration::ZERO,
        Duration::from_millis(50),
    );
    assert!(started.elapsed() < Duration::from_secs(5));
    let peer: IpAddr = "192.168.1.20".parse().unwrap();
    let me: IpAddr = "127.0.0.1".parse().unwrap();
    assert!(!super::super::allowed(peer, &[], &state.snapshot()));
    assert!(super::super::allowed(me, &[], &state.snapshot()));
    release.cancel();
    eventually("the first read", || {
        super::super::allowed(peer, &[], &state.snapshot())
    });
}

/// A start waits for a first read that takes a moment (up to the bound), so the first
/// clients after a start see the real table.
#[test]
fn the_start_waits_for_the_first_read() {
    let state = NetworkState::spawn(
        Box::new(|| {
            std::thread::sleep(Duration::from_millis(200));
            lan_with("192.168.1.10/24")
        }),
        false,
        Duration::from_secs(3600),
        Duration::ZERO,
        Duration::from_secs(10),
    );
    let peer: IpAddr = "192.168.1.20".parse().unwrap();
    assert!(super::super::allowed(peer, &[], &state.snapshot()));
}

/// A down adapter (cable out, VPN disconnected, Wi-Fi off) counts for nothing: the OS may
/// still list its address and subnet after it stopped reporting its gateway.
#[test]
fn a_down_adapter_counts_for_nothing() {
    let iface = |addr: &str, gw: &str| Interface {
        addrs: vec![addr.parse().unwrap()],
        gateways: vec![gw.parse().unwrap()],
    };
    let lan = table(
        [
            (true, iface("192.168.1.10/24", "192.168.1.1")),
            (false, iface("10.50.0.2/24", "10.50.0.1")),
            (true, iface("127.0.0.1/8", "0.0.0.0")),
        ],
        false,
    );
    let ip = |s: &str| -> IpAddr { s.parse().unwrap() };
    assert!(super::super::allowed(ip("192.168.1.20"), &[], &lan));
    assert!(super::super::allowed(ip("127.0.0.1"), &[], &lan));
    for a in ["10.50.0.7", "10.50.0.2"] {
        assert!(!super::super::allowed(ip(a), &[], &lan), "{a}");
    }
    assert_eq!(lan.gateways, vec![ip("192.168.1.1")]);
}

/// A read that panics (a driver returning something the crate did not expect) keeps the
/// last table and the refresher: the next read is used.
#[test]
fn a_panicking_read_keeps_the_last_table_and_the_thread() {
    let reads = Arc::new(AtomicUsize::new(0));
    let r = reads.clone();
    let state = NetworkState::spawn(
        Box::new(move || match r.fetch_add(1, Ordering::SeqCst) {
            0 => lan_with("192.168.1.10/24"),
            1 => panic!("a broken adapter table"),
            _ => lan_with("10.50.0.2/24"),
        }),
        false,
        Duration::from_secs(3600),
        Duration::ZERO,
        Duration::from_secs(10),
    );
    let peer = |s: &str| -> IpAddr { s.parse().unwrap() };
    state.kick();
    eventually("the panicking read", || reads.load(Ordering::SeqCst) >= 2);
    assert!(super::super::allowed(
        peer("192.168.1.20"),
        &[],
        &state.snapshot()
    ));
    eventually("the read after it", || {
        state.kick();
        super::super::allowed(peer("10.50.0.7"), &[], &state.snapshot())
    });
}

/// The process's state starts reading at once and waits later, so a slow first read
/// overlaps the rest of the start; the wait is bounded by a deadline from the start.
#[test]
fn the_first_read_overlaps_the_start() {
    let release = CancellationToken::new();
    let r = release.clone();
    let started = Instant::now();
    let state = NetworkState::spawn(
        Box::new(move || {
            crate::sync::nap(Duration::from_secs(30), &r);
            lan_with("192.168.1.10/24")
        }),
        false,
        Duration::from_secs(3600),
        Duration::ZERO,
        Duration::ZERO,
    );
    assert!(started.elapsed() < Duration::from_secs(5));
    // A deadline already past: no wait.
    let t = Instant::now();
    assert!(!state.wait_first_read(Instant::now()));
    assert!(t.elapsed() < Duration::from_secs(5));
    release.cancel();
    assert!(state.wait_first_read(Instant::now() + Duration::from_secs(10)));
    let peer: IpAddr = "192.168.1.20".parse().unwrap();
    assert!(super::super::allowed(peer, &[], &state.snapshot()));
}

/// Kicks closer than the gap cost one read per gap, not one per kick.
#[test]
fn kicks_are_throttled_by_the_gap() {
    let reads = Arc::new(AtomicUsize::new(0));
    let r = reads.clone();
    let state = NetworkState::spawn(
        Box::new(move || {
            r.fetch_add(1, Ordering::SeqCst);
            Lan::default()
        }),
        false,
        Duration::from_secs(3600),
        Duration::from_millis(400),
        Duration::from_secs(10),
    );
    let start = Instant::now();
    while start.elapsed() < Duration::from_millis(300) {
        state.kick();
        std::thread::sleep(Duration::from_millis(2));
    }
    // The start's read, then at most one more inside the first gap.
    assert!(reads.load(Ordering::SeqCst) <= 2, "{reads:?}");
    eventually("a read after the gap", || reads.load(Ordering::SeqCst) >= 2);
}

/// Dropping the state ends its thread (a test's state does not leak a refresher).
#[test]
fn dropping_the_state_ends_the_refresher() {
    let reads = Arc::new(AtomicUsize::new(0));
    let r = reads.clone();
    let state = NetworkState::spawn(
        Box::new(move || {
            r.fetch_add(1, Ordering::SeqCst);
            Lan::default()
        }),
        false,
        Duration::from_millis(20),
        Duration::ZERO,
        Duration::from_secs(10),
    );
    eventually("a periodic read", || reads.load(Ordering::SeqCst) >= 2);
    drop(state);
    std::thread::sleep(Duration::from_millis(100));
    let n = reads.load(Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(200));
    assert!(reads.load(Ordering::SeqCst) <= n + 1);
}

/// This machine's table has a subnet, printed with how long the read took:
/// `cargo test --lib read_this_machine -- --ignored --nocapture`.
#[test]
#[ignore = "needs a machine on a local network"]
fn read_this_machine() {
    for _ in 0..3 {
        let t = Instant::now();
        let lan = read_system(false);
        eprintln!("read in {:?}: {lan:#?}", t.elapsed());
        assert!(!lan.subnets.is_empty(), "{lan:?}");
    }
}
