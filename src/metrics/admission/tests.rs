//! Tests of the detection path's slots ([`super`]): the read permits, the in-flight permits and
//! the fair share between clients.

use super::*;

/// One peer's uploads being read: capped per address, not across peers, and the map holds
/// nothing once the last permit is gone.
#[test]
fn body_read_permits_are_per_peer_and_leave_no_entry() {
    let m = Arc::new(Metrics::new("x"));
    let a: IpAddr = "10.0.0.7".parse().unwrap();
    let b: IpAddr = "10.0.0.8".parse().unwrap();
    let held: Vec<_> = (0..2)
        .map(|_| m.try_begin_body_read(a, 2).unwrap())
        .collect();
    assert!(m.try_begin_body_read(a, 2).is_none(), "a is at its limit");
    let other = m.try_begin_body_read(b, 2).unwrap();
    assert_eq!((m.body_reads(), m.body_read_peers()), (3, 2));
    drop(other);
    assert_eq!((m.body_reads(), m.body_read_peers()), (2, 1));
    drop(held);
    assert_eq!((m.body_reads(), m.body_read_peers()), (0, 0));
    // A refused peer gets no entry.
    assert!(m.try_begin_body_read(a, 0).is_none());
    assert_eq!(m.body_read_peers(), 0);
}

/// An IPv4 client seen through a dual-stack socket is the same peer.
#[test]
fn body_reads_key_an_ipv4_mapped_peer_as_ipv4() {
    let m = Arc::new(Metrics::new("x"));
    let plain: IpAddr = "192.168.1.5".parse().unwrap();
    let mapped: IpAddr = "::ffff:192.168.1.5".parse().unwrap();
    let held = m.try_begin_body_read(plain, 1).unwrap();
    assert!(m.try_begin_body_read(mapped, 1).is_none());
    drop(held);
    let held = m.try_begin_body_read(mapped, 1).unwrap();
    assert!(m.try_begin_body_read(plain, 1).is_none());
    assert_eq!(m.body_read_peers(), 1);
    drop(held);
    assert_eq!(m.body_read_peers(), 0);
}

/// The per-peer map is one mutex on the detection path: many threads hammering it end
/// with nothing left behind.
#[test]
fn body_read_permits_survive_concurrent_use() {
    let m = Arc::new(Metrics::new("x"));
    std::thread::scope(|s| {
        for t in 0..8u8 {
            let m = m.clone();
            s.spawn(move || {
                let peer = IpAddr::from([10, 0, 0, t % 3]);
                for _ in 0..2000 {
                    drop(m.try_begin_body_read(peer, 4));
                }
            });
        }
    });
    assert_eq!((m.body_reads(), m.body_read_peers()), (0, 0));
}

/// S2b review: clients that hold slots but ask for no more reserve nothing. Next to N
/// addresses holding one slot each (one slow upload per address), Blue Iris still takes
/// every other slot (`limit - N`), in flight and for reads.
#[test]
fn holders_that_ask_for_no_more_reserve_nothing() {
    for (limit, n) in [(64usize, 32usize), (32, 16), (64, 8)] {
        let m = Arc::new(Metrics::new("x"));
        let bi: IpAddr = "192.168.1.20".parse().unwrap();
        let others: Vec<IpAddr> = (0..n)
            .map(|i| format!("10.0.{}.{}", i / 200, i % 200 + 1).parse().unwrap())
            .collect();
        let _theirs: Vec<_> = others
            .iter()
            .map(|p| m.try_begin_detection_from(Some(*p), limit).unwrap())
            .collect();
        let mut mine = Vec::new();
        while let Ok(p) = m.try_begin_detection_from(Some(bi), limit) {
            mine.push(p);
        }
        assert_eq!(mine.len(), limit - n, "in flight, cap {limit}, {n} holders");
        let _their_reads: Vec<_> = others
            .iter()
            .map(|p| m.try_begin_peer_read(*p, limit, limit).unwrap())
            .collect();
        let mut reads = Vec::new();
        while let Ok(r) = m.try_begin_peer_read(bi, limit, limit) {
            reads.push(r);
        }
        assert_eq!(reads.len(), limit - n, "reads, pool {limit}, {n} holders");
    }
}

/// S2b review: one machine is one client. Blue Iris on this machine alternating between
/// `127.0.0.1` and `::1` is never split against itself (it takes every slot), and the
/// addresses of one IPv6 /64 count together.
#[test]
fn loopback_and_one_ipv6_64_are_one_client() {
    let m = Arc::new(Metrics::new("x"));
    let (v4, v6): (IpAddr, IpAddr) = ("127.0.0.1".parse().unwrap(), "::1".parse().unwrap());
    let held: Vec<_> = (0..64)
        .map(|i| {
            let p = if i % 2 == 0 { v4 } else { v6 };
            m.try_begin_detection_from(Some(p), 64)
                .unwrap_or_else(|e| panic!("slot {i}: {e:?}"))
        })
        .collect();
    assert_eq!((m.inflight_of(v4), m.inflight_of(v6)), (64, 64));
    drop(held);
    let (a, b): (IpAddr, IpAddr) = ("fd00::1".parse().unwrap(), "fd00::2:3".parse().unwrap());
    let _one = m.try_begin_detection_from(Some(a), 64).unwrap();
    assert_eq!(m.inflight_of(b), 1, "the same /64");
    let reads: Vec<_> = (0..16)
        .map(|i| {
            let p = if i % 2 == 0 { v4 } else { v6 };
            m.try_begin_peer_read(p, 16, 16)
                .unwrap_or_else(|e| panic!("read {i}: {e:?}"))
        })
        .collect();
    assert_eq!(reads.len(), 16, "one client takes the whole read pool");
}

/// S2b review: the client of an address.
#[test]
fn peer_groups() {
    let g = |s: &str| peer_group(s.parse().unwrap()).to_string();
    assert_eq!(g("10.0.0.7"), "10.0.0.7");
    assert_eq!(g("::ffff:10.0.0.7"), "10.0.0.7");
    assert_eq!(g("127.0.0.1"), "127.0.0.1");
    assert_eq!(g("127.4.5.6"), "127.0.0.1");
    assert_eq!(g("::1"), "127.0.0.1");
    assert_eq!(g("::ffff:127.0.0.1"), "127.0.0.1");
    assert_eq!(g("fd00:1:2:3:4:5:6:7"), "fd00:1:2:3::");
    assert_eq!(g("fe80::1234:5678"), "fe80::");
    assert_eq!(g("2001:db8:0:1::99"), "2001:db8:0:1::");
    assert_eq!(g("::"), "::", "the overload drains' key stays unspecified");
    assert_eq!(g("0.0.0.0"), "0.0.0.0", "and the refused clients' one");
}

/// S2b (c): addresses that were only refused count as one contender together, so a LAN client
/// with many addresses cannot shrink Blue Iris's share by asking from each of them: Blue Iris
/// still takes every slot but the one kept for them.
#[test]
fn many_refused_addresses_count_as_one_contender() {
    let m = Arc::new(Metrics::new("x"));
    let bi: IpAddr = "192.168.1.20".parse().unwrap();
    let mut held: Vec<_> = (0..64)
        .map(|_| m.try_begin_detection_from(Some(bi), 64).unwrap())
        .collect();
    for i in 0..200u32 {
        let other = IpAddr::V6(std::net::Ipv6Addr::from(
            (0xfd00_u128 << 112) | u128::from(i),
        ));
        assert_eq!(
            m.try_begin_detection_from(Some(other), 64).unwrap_err(),
            Refused::Full
        );
    }
    held.truncate(32);
    while let Ok(p) = m.try_begin_detection_from(Some(bi), 64) {
        held.push(p);
    }
    assert_eq!(held.len(), 63, "all but the one slot kept for the waiting");
    assert_eq!(m.inflight_of(bi), 63);
}

/// S2b (c): the fair share never caps a lone peer: one Blue Iris takes every in-flight slot
/// and as many reads as its own read limit allows, as before.
#[test]
fn a_lone_peer_is_never_throttled_by_the_fair_share() {
    let m = Arc::new(Metrics::new("x"));
    let bi: IpAddr = "192.168.1.20".parse().unwrap();
    let held: Vec<_> = (0..64)
        .map(|i| {
            m.try_begin_detection_from(Some(bi), 64)
                .unwrap_or_else(|e| panic!("slot {i}: {e:?}"))
        })
        .collect();
    assert_eq!(
        m.try_begin_detection_from(Some(bi), 64).unwrap_err(),
        Refused::Full,
        "the cap, not a share"
    );
    assert_eq!(m.inflight_of(bi), 64);
    let reads: Vec<_> = (0..32)
        .map(|i| {
            m.try_begin_peer_read(bi, 32, 64)
                .unwrap_or_else(|e| panic!("read {i}: {e:?}"))
        })
        .collect();
    assert_eq!(
        m.try_begin_peer_read(bi, 32, 64).unwrap_err(),
        Refused::Full
    );
    // The overload drains (the unspecified address) are no second peer.
    let drain = m.try_begin_body_read(IpAddr::V6(std::net::Ipv6Addr::UNSPECIFIED), 8);
    drop(reads.into_iter().take(1).collect::<Vec<_>>());
    assert!(drain.is_some());
    assert!(m.try_begin_peer_read(bi, 32, 64).is_ok());
    drop(held);
    assert_eq!((m.inflight(), m.inflight_of(bi)), (0, 0));
    // Pure: no other client, every slot (whether or not some client asked lately).
    for limit in 1..80 {
        for asking in [false, true] {
            for used in 0..limit {
                assert!(
                    fair_share_allows(used, 0, asking, used, limit),
                    "{used}/{limit}"
                );
            }
            assert!(!fair_share_allows(limit, 0, asking, limit, limit));
        }
    }
}

/// S2b (c): two peers that keep asking split the in-flight slots. Peer A filled the cap
/// alone; as its requests finish, B (below its share) gets the freed slots and A (at or
/// above it) does not, until each holds half. Reads split the same way.
#[test]
fn two_contending_peers_split_the_slots() {
    let m = Arc::new(Metrics::new("x"));
    let (a, b): (IpAddr, IpAddr) = ("10.0.0.7".parse().unwrap(), "10.0.0.8".parse().unwrap());
    let mut held_a: std::collections::VecDeque<_> = (0..64)
        .map(|_| m.try_begin_detection_from(Some(a), 64).unwrap())
        .collect();
    let mut held_b = Vec::new();
    assert_eq!(
        m.try_begin_detection_from(Some(b), 64).unwrap_err(),
        Refused::Full
    );
    for _ in 0..200 {
        if held_a.len() > held_b.len() {
            held_a.pop_front();
        } else {
            held_b.pop();
        }
        // A asks first every round: the rule, not the order, decides.
        if let Ok(p) = m.try_begin_detection_from(Some(a), 64) {
            held_a.push_back(p);
        }
        if let Ok(p) = m.try_begin_detection_from(Some(b), 64) {
            held_b.push(p);
        }
    }
    assert_eq!((held_a.len(), held_b.len()), (32, 32));
    assert_eq!((m.inflight_of(a), m.inflight_of(b)), (32, 32));
    assert_eq!(
        m.try_begin_detection_from(Some(a), 64).unwrap_err(),
        Refused::Full
    );
    drop(held_b.pop());
    assert_eq!(
        m.try_begin_detection_from(Some(a), 64).unwrap_err(),
        Refused::FairShare,
        "A holds its share and one slot is free: it stays B's"
    );
    assert!(m.try_begin_detection_from(Some(b), 64).is_ok());
    // Reads, a pool of 16: with B reading one and asking for nothing more, A takes the rest.
    let rb = m.try_begin_peer_read(b, 16, 16).unwrap();
    let mut ra: Vec<_> = std::iter::from_fn(|| m.try_begin_peer_read(a, 16, 16).ok())
        .take(20)
        .collect();
    assert_eq!(ra.len(), 15);
    // B asks and is refused (the pool is full): the next read A gives back is B's.
    assert_eq!(m.try_begin_peer_read(b, 16, 16).unwrap_err(), Refused::Full);
    drop(ra.pop());
    assert_eq!(
        m.try_begin_peer_read(a, 16, 16).unwrap_err(),
        Refused::FairShare,
        "A is over its share and the last free read is kept for B"
    );
    let rb2 = m
        .try_begin_peer_read(b, 16, 16)
        .expect("B is below its share");
    drop((rb, rb2));
}

/// The rule over a grid: a client below its share is let in whenever a slot is free; at or
/// above it too, except for the last free slot while another client is asking.
#[test]
fn the_fair_share_rule() {
    for limit in 1..=40usize {
        for contenders in 0..6usize {
            let share = limit.div_ceil(contenders + 1);
            for asking in [false, true] {
                for used in 0..=limit {
                    for held in 0..=used {
                        let free = limit - used;
                        let want = free > 0 && (held < share || free > usize::from(asking));
                        assert_eq!(
                            fair_share_allows(held, contenders, asking, used, limit),
                            want,
                            "held {held}, contenders {contenders}, asking {asking}, used \
                                 {used}, limit {limit}"
                        );
                    }
                }
            }
        }
    }
    // Blue Iris at 60 of 64 next to one browser request: it takes 63 when nobody else asks,
    // and 62 while the browser asks, leaving it the last slot.
    assert!(fair_share_allows(62, 1, false, 63, 64));
    assert!(fair_share_allows(61, 1, true, 62, 64));
    assert!(!fair_share_allows(62, 1, true, 63, 64));
}

#[test]
fn inflight_permits_respect_the_limit() {
    let m = Arc::new(Metrics::new("0"));
    let a = m.try_begin_detection(2).expect("first");
    let b = m.try_begin_detection(2).expect("second");
    assert!(m.try_begin_detection(2).is_none());
    assert_eq!(m.inflight(), 2);
    drop(a);
    assert_eq!(m.inflight(), 1);
    let c = m.try_begin_detection(2).expect("slot freed");
    drop((b, c));
    assert_eq!(m.inflight(), 0);
    assert!(m.try_begin_detection(0).is_none());
}
