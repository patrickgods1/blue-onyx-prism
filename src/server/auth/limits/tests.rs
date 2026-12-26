//! Tests of the limits ([`super`]): the failures counted per address and per IPv6 /64, and an
//! address's share of the hashing permits.

use super::*;

#[test]
fn the_limit_allows_five_failures_a_minute_per_peer() {
    let mut l = FailureLimit::default();
    let ip: IpAddr = "10.0.0.5".parse().unwrap();
    let other: IpAddr = "10.0.0.6".parse().unwrap();
    let t0 = Instant::now();
    for i in 0..5 {
        assert_eq!(
            l.blocked(ip, t0 + Duration::from_secs(i)),
            None,
            "failure {i}"
        );
        l.fail(ip, t0 + Duration::from_secs(i));
    }
    // Blocked until the oldest of the five is a minute old, and the wait is rounded up.
    assert_eq!(l.blocked(ip, t0 + Duration::from_secs(5)), Some(55));
    assert_eq!(l.blocked(ip, t0 + Duration::from_millis(59_500)), Some(1));
    assert_eq!(l.blocked(other, t0 + Duration::from_secs(5)), None);
    assert_eq!(l.blocked(ip, t0 + Duration::from_secs(60)), None);
    // One failure left the window: one more may happen, then the next oldest decides.
    l.fail(ip, t0 + Duration::from_secs(60));
    assert_eq!(l.blocked(ip, t0 + Duration::from_secs(60)), Some(1));
    assert_eq!(l.blocked(ip, t0 + Duration::from_secs(120)), None);
}

/// A reservation counts at once (so concurrent attempts see it) and a refund takes exactly that
/// one back.
#[test]
fn reserve_counts_before_the_work_and_refund_gives_it_back() {
    let mut l = FailureLimit::default();
    let ip: IpAddr = "10.0.0.5".parse().unwrap();
    let t0 = Instant::now();
    let mut held = Vec::new();
    for i in 0..MAX_FAILURES {
        held.push(l.reserve(ip, t0 + Duration::from_millis(i as u64)).unwrap());
    }
    assert_eq!(l.reserve(ip, t0), Err(60));
    assert_eq!(l.count(ip), MAX_FAILURES);
    // One succeeded: its slot comes back, the others still count.
    l.refund(held.pop().unwrap());
    assert_eq!(l.count(ip), MAX_FAILURES - 1);
    let again = l.reserve(ip, t0).unwrap();
    assert!(l.reserve(ip, t0).is_err());
    for r in held.drain(..).chain([again]) {
        l.refund(r);
    }
    assert_eq!(l.count(ip), 0);
    assert_eq!(l.peers(), 0);
    // A refund after the entry aged out is harmless.
    let r = l.reserve(ip, t0).unwrap();
    assert!(l.blocked(ip, t0 + WINDOW).is_none());
    l.refund(r);
    assert_eq!(l.count(ip), 0);
}

#[test]
fn the_limit_treats_a_mapped_address_as_the_same_peer() {
    let mut l = FailureLimit::default();
    let t0 = Instant::now();
    for _ in 0..5 {
        l.fail("::ffff:10.0.0.5".parse().unwrap(), t0);
    }
    assert!(l.blocked("10.0.0.5".parse().unwrap(), t0).is_some());
}

/// One IPv6 host can use any address of its /64, so the limit counts the /64; IPv4 counts the
/// address, also when it arrives mapped into IPv6.
#[test]
fn the_limit_keys_ipv6_peers_by_their_64() {
    let key = |s: &str| peer_key(s.parse().unwrap());
    assert_eq!(
        key("2001:db8:1:2:aaaa::1"),
        key("2001:db8:1:2:ffff:ffff:ffff:ffff")
    );
    assert_eq!(
        key("2001:db8:1:2:aaaa::1"),
        "2001:db8:1:2::".parse::<IpAddr>().unwrap()
    );
    assert_ne!(key("2001:db8:1:2::1"), key("2001:db8:1:3::1"));
    assert_eq!(key("fe80::1"), key("fe80::2"));
    assert_eq!(key("10.0.0.5"), "10.0.0.5".parse::<IpAddr>().unwrap());
    assert_eq!(key("::ffff:10.0.0.5"), key("10.0.0.5"));
    assert_ne!(key("10.0.0.5"), key("10.0.0.6"));

    // Two tiers. One address at its limit does not block another address of the same /64 ...
    let mut l = FailureLimit::default();
    let t0 = Instant::now();
    let one: IpAddr = "fd00:0:0:7::1".parse().unwrap();
    for _ in 0..MAX_FAILURES {
        assert!(l.reserve(one, t0).is_ok());
    }
    assert!(l.reserve(one, t0).is_err(), "the address is at its limit");
    assert_eq!(l.blocked("fd00:0:0:7:beef::9".parse().unwrap(), t0), None);
    // ... nor do fewer than NET_MIN_ADDRESSES addresses, however many failures they fill the
    // /64 with: below that a single address is limited by itself only.
    let mut l = FailureLimit::default();
    for i in 0..(NET_MIN_ADDRESSES - 1) as u16 {
        let ip = IpAddr::V6(std::net::Ipv6Addr::new(0xfd00, 0, 0, 7, i, 0, 0, 1));
        for _ in 0..MAX_FAILURES {
            assert!(l.reserve(ip, t0).is_ok(), "address {i}");
        }
    }
    // (They fill more than NET_MAX_FAILURES, and less than the tier keeps.)
    const {
        assert!(
            (NET_MIN_ADDRESSES - 1) * MAX_FAILURES >= NET_MAX_FAILURES
                && (NET_MIN_ADDRESSES - 1) * MAX_FAILURES < NET_RETAIN
        )
    };
    assert_eq!(l.blocked(fresh_in(7), t0), None, "too few addresses");
    // ... but rotating through addresses of one /64 meets the /64 cap.
    let mut l = FailureLimit::default();
    for i in 0..NET_MAX_FAILURES as u16 {
        let ip = IpAddr::V6(std::net::Ipv6Addr::new(0xfd00, 0, 0, 7, i, 0, 0, 1));
        assert!(l.reserve(ip, t0).is_ok(), "address {i}");
    }
    assert_eq!(l.count(fresh_in(7)), 0, "never seen by itself");
    assert!(l.reserve(fresh_in(7), t0).is_err(), "the /64 cap");
    assert_eq!(l.peers(), NET_MAX_FAILURES);
    // The next /64 is another network; a refund gives back both tiers.
    assert!(l.reserve("fd00:0:0:8::1".parse().unwrap(), t0).is_ok());
    let mut l = FailureLimit::default();
    let mut held = Vec::new();
    for i in 0..NET_MAX_FAILURES as u16 {
        let ip = IpAddr::V6(std::net::Ipv6Addr::new(0xfd00, 0, 0, 9, i, 0, 0, 1));
        held.push(l.reserve(ip, t0).unwrap());
    }
    assert!(l.reserve(fresh_in(9), t0).is_err());
    l.refund(held.pop().unwrap());
    assert!(
        l.reserve(fresh_in(9), t0).is_ok(),
        "the refund freed the /64 slot"
    );
    // A minute later the /64 may try again.
    assert!(l.blocked(fresh_in(9), t0 + WINDOW).is_none());
    // Link-local addresses are counted per address only, however many of them fail.
    let mut l = FailureLimit::default();
    for _ in 0..MAX_FAILURES {
        assert!(l.reserve("fe80::1".parse().unwrap(), t0).is_ok());
    }
    assert_eq!(
        l.blocked("fe80::2".parse().unwrap(), t0),
        None,
        "link-local neighbours"
    );
    for i in 1..=200_u16 {
        let ip = IpAddr::V6(std::net::Ipv6Addr::new(0xfe80, 0, 0, 0, i, 0, 0, 1));
        assert!(l.reserve(ip, t0).is_ok(), "link-local {i}");
    }
    assert_eq!(l.blocked("fe80::beef".parse().unwrap(), t0), None);
    assert!(l.nets.as_ref().unwrap().is_empty(), "no /64 entry for fe80");
    // IPv4 neighbours are not lumped together.
    let mut l = FailureLimit::default();
    for _ in 0..5 {
        l.fail("10.0.0.5".parse().unwrap(), t0);
    }
    assert!(l.blocked("10.0.0.5".parse().unwrap(), t0).is_some());
    assert_eq!(l.blocked("10.0.0.6".parse().unwrap(), t0), None);
}

/// The API token's bucket is per address only: addresses of one /64 sending wrong tokens never
/// block another address of it, while each is still limited by itself.
#[test]
fn the_token_bucket_is_per_address_only() {
    let mut l = FailureLimit::per_address();
    let t0 = Instant::now();
    // Rotating through addresses of one /64, one failure each: no /64 cap.
    for i in 0..40_u16 {
        let ip = IpAddr::V6(std::net::Ipv6Addr::new(0xfd00, 0, 0, 7, i, 0, 0, 1));
        assert!(l.reserve(ip, t0).is_ok(), "address {i}");
    }
    assert_eq!(l.blocked(fresh_in(7), t0), None);
    // Each address is still limited by itself.
    let one: IpAddr = "fd00:0:0:7::1".parse().unwrap();
    for _ in 1..MAX_FAILURES {
        assert!(l.reserve(one, t0).is_ok());
    }
    assert!(l.reserve(one, t0).is_err(), "at its limit");
    assert_eq!(l.blocked(fresh_in(7), t0), None);
    assert!(l.nets.is_none());
}

/// One host rotating through addresses of its /64 in runs of the per-address limit (5 guesses
/// each) still meets the /64 cap after about four addresses: the tier keeps enough entries to
/// see four distinct addresses among them.
#[test]
fn rotating_in_runs_of_the_address_limit_meets_the_64_cap() {
    let mut l = FailureLimit::default();
    let t0 = Instant::now();
    let mut allowed = Vec::new();
    for i in 0..20_u16 {
        let ip = IpAddr::V6(std::net::Ipv6Addr::new(0xfd00, 0, 0, 7, i, 0, 0, 1));
        let ok = (0..MAX_FAILURES)
            .filter(|_| l.reserve(ip, t0).is_ok())
            .count();
        allowed.push(ok);
    }
    let total: usize = allowed.iter().sum();
    assert!(
        total <= NET_RETAIN,
        "{total} guesses a minute from one /64: {allowed:?}"
    );
    assert!(
        allowed[NET_MIN_ADDRESSES..].iter().all(|n| *n == 0),
        "{allowed:?}"
    );
    // A minute on, the /64 may try again.
    assert_eq!(l.blocked(fresh_in(7), t0 + WINDOW), None);
}

fn fresh_in(net: u16) -> IpAddr {
    IpAddr::V6(std::net::Ipv6Addr::new(0xfd00, 0, 0, net, 0xbeef, 0, 0, 9))
}

#[test]
fn the_limit_keeps_at_most_1024_peers_and_drops_the_oldest() {
    let mut l = FailureLimit::default();
    let t0 = Instant::now();
    let peer = |i: u32| IpAddr::from(std::net::Ipv4Addr::from(0x0a00_0000 + i));
    for _ in 0..5 {
        l.fail(peer(0), t0);
    }
    for i in 1..=(MAX_PEERS as u32) {
        l.fail(peer(i), t0 + Duration::from_millis(u64::from(i)));
        assert!(l.peers() <= MAX_PEERS);
    }
    assert_eq!(l.peers(), MAX_PEERS);
    let t = t0 + Duration::from_secs(2);
    assert_eq!(l.blocked(peer(0), t), None);
    for _ in 0..4 {
        l.fail(peer(MAX_PEERS as u32), t);
    }
    assert!(l.blocked(peer(MAX_PEERS as u32), t).is_some());
    l.fail(peer(5000), t0 + Duration::from_secs(120));
    assert_eq!(l.peers(), 1);
}

/// An attempt over its address's hashing share waits (up to `hash_wait`) for one of that
/// address's own attempts to finish, instead of a 503 at once: a double-click or two tabs on a
/// machine of few permits. The free permit stays for other addresses meanwhile.
#[test]
fn an_attempt_over_its_hashing_share_waits_for_its_turn() {
    let l = Logins {
        hashing: Box::leak(Box::new(crate::accounts::password::Semaphore::new(2))),
        hash_wait: Duration::from_secs(10),
        ..Logins::default()
    };
    assert_eq!(l.per_address(), 1);
    let at = |s: &str| Some(SocketAddr::new(s.parse().unwrap(), 9));
    let first = l.acquire(at("10.0.0.5")).unwrap();
    let (started, starts) = std::sync::mpsc::channel();
    std::thread::scope(|s| {
        let second = s.spawn(|| {
            let t = Instant::now();
            started.send(()).unwrap();
            let got = l.acquire(at("::ffff:10.0.0.5")).map(|_| ());
            (got, t.elapsed())
        });
        // Its clock runs from here on: a busy machine can start a thread late.
        starts.recv().unwrap();
        std::thread::sleep(Duration::from_millis(300));
        assert!(!second.is_finished(), "the second attempt waits");
        // Another address takes the free permit meanwhile, and gives it back.
        drop(l.acquire(at("10.0.0.6")).expect("the other address"));
        std::thread::sleep(Duration::from_millis(100));
        assert!(!second.is_finished(), "still the first's turn");
        drop(first);
        let (got, waited) = second.join().unwrap();
        assert!(got.is_some(), "its turn came");
        assert!(waited >= Duration::from_millis(300), "{waited:?}");
        assert!(waited < Duration::from_secs(9), "{waited:?}");
    });
    assert!(l.hashers.lock().unwrap().is_empty(), "given back");
    // No turn within hash_wait: busy, after the wait.
    let l = Logins {
        hash_wait: Duration::from_millis(300),
        ..l
    };
    let held = l.acquire(at("10.0.0.5")).unwrap();
    let t = Instant::now();
    assert!(l.acquire(at("10.0.0.5")).is_none());
    assert!(
        t.elapsed() >= Duration::from_millis(300),
        "{:?}",
        t.elapsed()
    );
    drop(held);
    assert!(l.hashers.lock().unwrap().is_empty());
}
