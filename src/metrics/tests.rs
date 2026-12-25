//! Tests of the metrics ([`super`]): the fair share of the read permits, the counters, the
//! histogram, the process readings and the Prometheus text.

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
    assert_eq!(g("::"), "::", "the drains' key stays unspecified");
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

#[test]
fn log_throttle_once_per_interval() {
    let t = LogThrottle::default();
    let iv = u64::try_from(LOG_THROTTLE_INTERVAL.as_millis()).unwrap();
    assert_eq!(t.allow(5), Some(0));
    assert_eq!(t.allow(6), None);
    assert_eq!(t.allow(5 + iv - 1), None);
    assert_eq!(t.allow(5 + iv), Some(2));
    assert_eq!(t.allow(5 + iv + 1), None);
    assert_eq!(t.allow(5 + 3 * iv), Some(1));
}

#[test]
fn prometheus_verify_outcomes() {
    use crate::verify::{Counts, Outcome};
    let m = Metrics::new("0");
    let mm = m.model("a");
    mm.record_verify(&Counts {
        kept: 2,
        rejected: 1,
        unverified: 0,
    });
    mm.record_verify(&Counts {
        kept: 0,
        rejected: 1,
        unverified: 3,
    });
    assert_eq!(mm.verified(Outcome::Kept), 2);
    assert_eq!(mm.verified(Outcome::Rejected), 2);
    assert_eq!(mm.verified(Outcome::Unverified), 3);
    let text = render_prometheus(&m, &[]);
    assert!(text.contains("# TYPE blue_onyx_prism_verify_total counter"));
    assert!(text.contains("blue_onyx_prism_verify_total{model=\"a\",outcome=\"rejected\"} 2"));
    assert!(text.contains("blue_onyx_prism_verify_total{model=\"a\",outcome=\"unverified\"} 3"));
    assert!(
        text.contains(
            "blue_onyx_prism_detections_suppressed_total{model=\"a\",reason=\"verify\"} 0"
        )
    );
}

#[test]
fn prometheus_suppressed_by_reason() {
    let m = Metrics::new("0");
    let mm = m.model("a");
    let mut c = SuppressCounts::default();
    c.add(SuppressReason::Static, 2);
    c.add(SuppressReason::NightThreshold, 1);
    mm.record_suppressed(&c);
    mm.record_suppressed(&c);
    assert_eq!(mm.suppressed(SuppressReason::Static), 4);
    let text = render_prometheus(&m, &[]);
    assert!(text.contains("# TYPE blue_onyx_prism_detections_suppressed_total counter"));
    assert!(
        text.contains(
            "blue_onyx_prism_detections_suppressed_total{model=\"a\",reason=\"static\"} 4"
        )
    );
    assert!(
        text.contains(
            "blue_onyx_prism_detections_suppressed_total{model=\"a\",reason=\"aspect\"} 0"
        )
    );
}

#[test]
fn prometheus_night_model_routing() {
    let m = Metrics::new("0");
    let mm = m.model("a");
    mm.record_night_routed();
    mm.record_night_routed();
    mm.record_night_fallback(RouteFallback::NotReady);
    assert_eq!(mm.night_routed(), 2);
    assert_eq!(mm.night_fallback(RouteFallback::NotReady), 1);
    assert_eq!(mm.night_fallback(RouteFallback::QueueFull), 0);
    let text = render_prometheus(&m, &[]);
    assert!(text.contains("# TYPE blue_onyx_prism_night_model_routed_total counter"));
    assert!(text.contains("blue_onyx_prism_night_model_routed_total{model=\"a\"} 2"));
    assert!(text.contains(
        "blue_onyx_prism_night_model_fallback_total{model=\"a\",reason=\"not_ready\"} 1"
    ));
    assert!(
        text.contains(
            "blue_onyx_prism_night_model_fallback_total{model=\"a\",reason=\"unknown\"} 0"
        )
    );
}

#[test]
fn prometheus_rejected_and_inflight() {
    let m = Arc::new(Metrics::new("0"));
    for _ in 0..3 {
        m.record_rejected(RejectReason::Overloaded);
    }
    let _p = m.try_begin_detection(5).unwrap();
    let text = render_prometheus(&m, &[]);
    assert!(text.contains("blue_onyx_prism_requests_rejected_total{reason=\"overloaded\"} 3"));
    assert!(text.contains("# TYPE blue_onyx_prism_requests_rejected_total counter"));
    assert!(text.contains("blue_onyx_prism_inflight_requests 1"));
}

/// The rejection counter's HELP text explains every reason it is exported with (extra [9]:
/// it once missed `upload_budget`).
#[test]
fn the_rejected_help_names_every_reason() {
    let text = render_prometheus(&Arc::new(Metrics::new("0")), &[]);
    let help = text
        .lines()
        .find(|l| l.starts_with("# HELP blue_onyx_prism_requests_rejected_total "))
        .unwrap();
    for r in RejectReason::ALL {
        assert!(help.contains(&format!("{}: ", r.as_str())), "{help}");
    }
}

#[test]
fn prometheus_reject_reasons_build_info_and_downloads() {
    let m = Arc::new(Metrics::new("9.8.7"));
    m.record_rejected(RejectReason::BodyTooLarge);
    m.record_rejected(RejectReason::BadRequest);
    m.record_rejected(RejectReason::BadRequest);
    m.record_rejected(RejectReason::DecodeError); // per model: no-op here
    m.record_rejected(RejectReason::PeerBodyReads);
    m.record_rejected(RejectReason::BodyTimeout);
    m.record_rejected(RejectReason::BodyTimeout);
    m.record_rejected(RejectReason::UnknownModel);
    m.model("a").record_decode_error();
    m.model("b").record_decode_error();
    m.model("b").record_decode_error();
    assert_eq!(m.rejected(RejectReason::DecodeError), 3);
    let text = render_prometheus(&m, &[]);
    let has = |line: &str| {
        assert!(
            text.lines().any(|l| l == line),
            "missing line {line:?} in:\n{text}"
        )
    };
    has("blue_onyx_prism_requests_rejected_total{reason=\"overloaded\"} 0");
    has("blue_onyx_prism_requests_rejected_total{reason=\"body_too_large\"} 1");
    has("blue_onyx_prism_requests_rejected_total{reason=\"decode_error\"} 3");
    has("blue_onyx_prism_requests_rejected_total{reason=\"peer_body_reads\"} 1");
    has("blue_onyx_prism_requests_rejected_total{reason=\"body_timeout\"} 2");
    has("blue_onyx_prism_requests_rejected_total{reason=\"bad_request\"} 2");
    has("blue_onyx_prism_requests_rejected_total{reason=\"unknown_model\"} 1");
    has("blue_onyx_prism_info{version=\"9.8.7\"} 1");
    has("# TYPE blue_onyx_prism_build_info gauge");
    has(&format!(
        "blue_onyx_prism_build_info{{version=\"9.8.7\",git_sha=\"{}\",build_date=\"{}\"}} 1",
        crate::GIT_SHA,
        crate::BUILD_DATE
    ));
    // Process-wide counters (other tests may add to them): present and numeric.
    has("# TYPE blue_onyx_prism_download_bytes_total counter");
    has("# TYPE blue_onyx_prism_download_failures_total counter");
    for name in ["download_bytes_total", "download_failures_total"] {
        let prefix = format!("blue_onyx_prism_{name} ");
        let line = text.lines().find(|l| l.starts_with(&prefix)).unwrap();
        assert!(line[prefix.len()..].parse::<u64>().is_ok(), "{line}");
    }
    assert!(text.contains("blue_onyx_prism_process_resident_memory_bytes "));
    assert!(text.contains("# TYPE blue_onyx_prism_process_private_bytes gauge"));
    assert!(text.contains("blue_onyx_prism_process_private_bytes "));
    assert_eq!(
        text.contains("blue_onyx_prism_process_memory_footprint_bytes "),
        cfg!(target_os = "macos")
    );
    assert_eq!(
        text.contains("blue_onyx_prism_process_open_fds "),
        cfg!(target_os = "linux")
    );
    for l in text.lines().filter(|l| !l.starts_with('#')) {
        let v = l.rsplit(' ').next().unwrap();
        assert!(v.parse::<f64>().is_ok(), "bad sample line {l:?}");
    }
}

/// A [`Metrics`] with every series it renders holding a distinct, non-zero value where it
/// can (two models, one with a label to escape), and gauges in every state.
fn populated() -> (Arc<Metrics>, Vec<ModelGauges>, InflightPermit) {
    let m = Arc::new(Metrics::new("1.2.\"3\""));
    m.restarts.store(2, Ordering::Relaxed);
    for (i, r) in RejectReason::ALL.into_iter().enumerate() {
        for _ in 0..=i {
            m.record_rejected(r);
        }
    }
    let permit = m.try_begin_detection(4).unwrap();
    for (ku, name) in ["a", "b\"q"].into_iter().enumerate() {
        let k = u32::try_from(ku).unwrap();
        let mm = m.model(name);
        mm.requests.store(10 + u64::from(k), Ordering::Relaxed);
        for (i, r) in DropReason::ALL.into_iter().enumerate() {
            for _ in 0..=(i + ku) {
                mm.record_drop(r);
            }
        }
        for _ in 0..=k {
            mm.record_decode_error();
        }
        let mut c = SuppressCounts::default();
        for (i, r) in SuppressReason::ALL.into_iter().enumerate() {
            c.add(r, u32::try_from(i).unwrap() + k + 1);
        }
        mm.record_suppressed(&c);
        for _ in 0..=k {
            mm.record_night_routed();
        }
        for (i, r) in RouteFallback::ALL.into_iter().enumerate() {
            for _ in 0..=(i + ku) {
                mm.record_night_fallback(r);
            }
        }
        mm.record_verify(&crate::verify::Counts {
            kept: 1 + k,
            rejected: 2 + k,
            unverified: 3 + k,
        });
        for ms in [0, 3, 15, 700, 9000] {
            mm.inference_ms.record(ms + u64::from(k));
            mm.process_ms.record(ms * 2 + 1);
            mm.round_trip_ms.record(ms * 3 + 2);
        }
    }
    let g = |name: &str, state, queue_length, queue_capacity| ModelGauges {
        name: name.into(),
        device: "GPU.\"1\"".into(),
        provider: "OpenVINO GPU (x)".into(),
        state,
        queue_length,
        queue_capacity,
    };
    let gauges = vec![
        g("a", ModelStateLabel::Ready, 2, 30),
        g("b\"q", ModelStateLabel::Initializing, 0, 64),
        g("c", ModelStateLabel::Failed, 0, 0),
        g("d", ModelStateLabel::Lazy, 1, 8),
    ];
    (m, gauges, permit)
}

/// The family a line of the exposition belongs to (`# HELP`/`# TYPE` name, else the sample
/// name before its labels).
fn family_of(line: &str) -> &str {
    if let Some(rest) = line
        .strip_prefix("# HELP ")
        .or_else(|| line.strip_prefix("# TYPE "))
    {
        return rest.split(' ').next().unwrap();
    }
    line.split(['{', ' ']).next().unwrap()
}

/// The exposition without what depends on the host or on other tests: the process and GPU
/// families are dropped (they vary by platform and machine), and the values of the uptime,
/// download and dataset samples (process-wide counters) are masked.
fn stable(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        let fam = family_of(line);
        if fam.starts_with("blue_onyx_prism_process_")
            || fam.starts_with("blue_onyx_prism_gpu_memory_")
        {
            continue;
        }
        let masked = !line.starts_with('#')
            && (fam == "blue_onyx_prism_uptime_seconds"
                || fam.starts_with("blue_onyx_prism_download_")
                || fam.starts_with("blue_onyx_prism_dataset_"));
        if masked {
            let (sample, _) = line.rsplit_once(' ').unwrap();
            out.push_str(sample);
            out.push_str(" <v>\n");
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Exposition-format structure: every family has one `# HELP` then one `# TYPE` before its
/// samples, and a family's lines are contiguous (a histogram's `_bucket`/`_sum`/`_count`
/// belong to it).
fn assert_well_formed(text: &str) {
    let mut seen = std::collections::HashSet::new();
    let mut current: Option<(String, String)> = None; // (family, type)
    let mut lines = text.lines().peekable();
    while let Some(line) = lines.next() {
        if let Some(rest) = line.strip_prefix("# HELP ") {
            let name = rest.split(' ').next().unwrap().to_string();
            assert!(seen.insert(name.clone()), "family {name} twice");
            let ty = lines.next().unwrap();
            let kind = ty
                .strip_prefix(&format!("# TYPE {name} "))
                .unwrap_or_else(|| panic!("HELP of {name} not followed by its TYPE: {ty}"));
            assert!(["counter", "gauge", "histogram"].contains(&kind), "{kind}");
            current = Some((name, kind.to_string()));
            continue;
        }
        assert!(!line.starts_with('#'), "TYPE without HELP: {line}");
        let (fam, kind) = current.as_ref().expect("sample before any HELP");
        let name = family_of(line);
        let ok = name == fam
            || (kind == "histogram"
                && ["_bucket", "_sum", "_count"]
                    .iter()
                    .any(|s| name.strip_suffix(s) == Some(fam.as_str())));
        assert!(ok, "sample {line:?} outside its family {fam}");
    }
}

/// Golden: the whole exposition of a fully populated [`Metrics`] plus gauges (audit 2026-11,
/// QA-217: pinned before the renderer was split into helpers).
#[test]
fn prometheus_golden_text() {
    let (m, gauges, _permit) = populated();
    let text = render_prometheus(&m, &gauges);
    assert_well_formed(&text);
    let got = stable(&text);
    let want = GOLDEN
        .replace("@SHA@", crate::GIT_SHA)
        .replace("@DATE@", crate::BUILD_DATE);
    assert_eq!(got, want);
}

/// [`prometheus_golden_text`]'s expected text (`@SHA@` / `@DATE@`: the build's
/// [`crate::GIT_SHA`] / [`crate::BUILD_DATE`]).
const GOLDEN: &str = r#"# HELP blue_onyx_prism_info Build information.
# TYPE blue_onyx_prism_info gauge
blue_onyx_prism_info{version="1.2.\"3\""} 1
# HELP blue_onyx_prism_build_info Build information: version, git commit and build date; value is always 1.
# TYPE blue_onyx_prism_build_info gauge
blue_onyx_prism_build_info{version="1.2.\"3\"",git_sha="@SHA@",build_date="@DATE@"} 1
# HELP blue_onyx_prism_uptime_seconds Seconds since the service started.
# TYPE blue_onyx_prism_uptime_seconds gauge
blue_onyx_prism_uptime_seconds <v>
# HELP blue_onyx_prism_restarts_total Registry restarts since the process started.
# TYPE blue_onyx_prism_restarts_total counter
blue_onyx_prism_restarts_total 2
# HELP blue_onyx_prism_requests_rejected_total Detection requests rejected before inference, by reason (overloaded: the server-wide in-flight cap was reached; body_too_large: the upload exceeded the body limit; decode_error: the image could not be decoded; bad_request: no usable multipart image upload; peer_body_reads: one client had too many uploads still being read, a stalled or very slow sender; body_timeout: the upload was not received in time; upload_budget: the uploads in flight held the most memory allowed; unknown_model: the request named no enabled model; fair_share: several clients contended for the slots and this one already held its share).
# TYPE blue_onyx_prism_requests_rejected_total counter
blue_onyx_prism_requests_rejected_total{reason="overloaded"} 1
blue_onyx_prism_requests_rejected_total{reason="body_too_large"} 2
blue_onyx_prism_requests_rejected_total{reason="decode_error"} 3
blue_onyx_prism_requests_rejected_total{reason="bad_request"} 4
blue_onyx_prism_requests_rejected_total{reason="peer_body_reads"} 5
blue_onyx_prism_requests_rejected_total{reason="body_timeout"} 6
blue_onyx_prism_requests_rejected_total{reason="upload_budget"} 7
blue_onyx_prism_requests_rejected_total{reason="unknown_model"} 8
blue_onyx_prism_requests_rejected_total{reason="fair_share"} 9
# HELP blue_onyx_prism_download_bytes_total Bytes received by on-demand resource downloads.
# TYPE blue_onyx_prism_download_bytes_total counter
blue_onyx_prism_download_bytes_total <v>
# HELP blue_onyx_prism_download_failures_total On-demand resource download jobs that failed.
# TYPE blue_onyx_prism_download_failures_total counter
blue_onyx_prism_download_failures_total <v>
# HELP blue_onyx_prism_dataset_requests_total Detection requests received since the service started (test page uploads excluded).
# TYPE blue_onyx_prism_dataset_requests_total counter
blue_onyx_prism_dataset_requests_total <v>
# HELP blue_onyx_prism_dataset_offered_total Answered requests handed to the dataset collector.
# TYPE blue_onyx_prism_dataset_offered_total counter
blue_onyx_prism_dataset_offered_total <v>
# HELP blue_onyx_prism_dataset_saved_total Frames the dataset collector saved.
# TYPE blue_onyx_prism_dataset_saved_total counter
blue_onyx_prism_dataset_saved_total <v>
# HELP blue_onyx_prism_dataset_no_bucket_total Frames the dataset collector skipped because they matched no enabled bucket.
# TYPE blue_onyx_prism_dataset_no_bucket_total counter
blue_onyx_prism_dataset_no_bucket_total <v>
# HELP blue_onyx_prism_dataset_frames_total Frames saved by the dataset collector, by bucket (a frame counts once in each bucket it was kept for).
# TYPE blue_onyx_prism_dataset_frames_total counter
blue_onyx_prism_dataset_frames_total{bucket="positive"} <v>
blue_onyx_prism_dataset_frames_total{bucket="empty"} <v>
blue_onyx_prism_dataset_frames_total{bucket="suppressed"} <v>
blue_onyx_prism_dataset_frames_total{bucket="verify_rejected"} <v>
blue_onyx_prism_dataset_frames_total{bucket="verify_kept"} <v>
blue_onyx_prism_dataset_frames_total{bucket="near_threshold"} <v>
blue_onyx_prism_dataset_frames_total{bucket="disagreement"} <v>
# HELP blue_onyx_prism_dataset_dropped_total Frames the dataset collector did not save, by reason (queue_full|rate|dup|disk|error).
# TYPE blue_onyx_prism_dataset_dropped_total counter
blue_onyx_prism_dataset_dropped_total{reason="queue_full"} <v>
blue_onyx_prism_dataset_dropped_total{reason="rate"} <v>
blue_onyx_prism_dataset_dropped_total{reason="dup"} <v>
blue_onyx_prism_dataset_dropped_total{reason="disk"} <v>
blue_onyx_prism_dataset_dropped_total{reason="error"} <v>
# HELP blue_onyx_prism_dataset_bytes Bytes of the frames and sidecars in the dataset folder.
# TYPE blue_onyx_prism_dataset_bytes gauge
blue_onyx_prism_dataset_bytes <v>
# HELP blue_onyx_prism_dataset_collect_disabled 1 while the collector is stopped for low disk space, a full disk or a missing dataset folder.
# TYPE blue_onyx_prism_dataset_collect_disabled gauge
blue_onyx_prism_dataset_collect_disabled <v>
# HELP blue_onyx_prism_inflight_requests Detection requests being handled now (body read, queue wait, inference).
# TYPE blue_onyx_prism_inflight_requests gauge
blue_onyx_prism_inflight_requests 1
# HELP blue_onyx_prism_requests_total Detection requests received.
# TYPE blue_onyx_prism_requests_total counter
blue_onyx_prism_requests_total{model="a"} 10
blue_onyx_prism_requests_total{model="b\"q"} 11
# HELP blue_onyx_prism_dropped_total Requests not served by inference, by reason (queue_full|timeout|initializing|failed|worker_gone).
# TYPE blue_onyx_prism_dropped_total counter
blue_onyx_prism_dropped_total{model="a",reason="queue_full"} 1
blue_onyx_prism_dropped_total{model="a",reason="timeout"} 2
blue_onyx_prism_dropped_total{model="a",reason="initializing"} 3
blue_onyx_prism_dropped_total{model="a",reason="failed"} 4
blue_onyx_prism_dropped_total{model="a",reason="worker_gone"} 5
blue_onyx_prism_dropped_total{model="b\"q",reason="queue_full"} 2
blue_onyx_prism_dropped_total{model="b\"q",reason="timeout"} 3
blue_onyx_prism_dropped_total{model="b\"q",reason="initializing"} 4
blue_onyx_prism_dropped_total{model="b\"q",reason="failed"} 5
blue_onyx_prism_dropped_total{model="b\"q",reason="worker_gone"} 6
# HELP blue_onyx_prism_detections_suppressed_total Detections removed by the night / IR rules and the verifier, by reason (night_threshold|label_threshold|aspect|min_area|overlap|static|verify).
# TYPE blue_onyx_prism_detections_suppressed_total counter
blue_onyx_prism_detections_suppressed_total{model="a",reason="night_threshold"} 1
blue_onyx_prism_detections_suppressed_total{model="a",reason="label_threshold"} 2
blue_onyx_prism_detections_suppressed_total{model="a",reason="aspect"} 3
blue_onyx_prism_detections_suppressed_total{model="a",reason="min_area"} 4
blue_onyx_prism_detections_suppressed_total{model="a",reason="overlap"} 5
blue_onyx_prism_detections_suppressed_total{model="a",reason="static"} 6
blue_onyx_prism_detections_suppressed_total{model="a",reason="verify"} 7
blue_onyx_prism_detections_suppressed_total{model="b\"q",reason="night_threshold"} 2
blue_onyx_prism_detections_suppressed_total{model="b\"q",reason="label_threshold"} 3
blue_onyx_prism_detections_suppressed_total{model="b\"q",reason="aspect"} 4
blue_onyx_prism_detections_suppressed_total{model="b\"q",reason="min_area"} 5
blue_onyx_prism_detections_suppressed_total{model="b\"q",reason="overlap"} 6
blue_onyx_prism_detections_suppressed_total{model="b\"q",reason="static"} 7
blue_onyx_prism_detections_suppressed_total{model="b\"q",reason="verify"} 8
# HELP blue_onyx_prism_night_model_routed_total Night / IR frames forwarded to the model's night_model.
# TYPE blue_onyx_prism_night_model_routed_total counter
blue_onyx_prism_night_model_routed_total{model="a"} 1
blue_onyx_prism_night_model_routed_total{model="b\"q"} 2
# HELP blue_onyx_prism_night_model_fallback_total Night / IR frames that ran on the model itself because its night_model was unavailable, by reason (unknown|not_ready|queue_full|stopped).
# TYPE blue_onyx_prism_night_model_fallback_total counter
blue_onyx_prism_night_model_fallback_total{model="a",reason="unknown"} 1
blue_onyx_prism_night_model_fallback_total{model="a",reason="not_ready"} 2
blue_onyx_prism_night_model_fallback_total{model="a",reason="queue_full"} 3
blue_onyx_prism_night_model_fallback_total{model="a",reason="stopped"} 4
blue_onyx_prism_night_model_fallback_total{model="b\"q",reason="unknown"} 2
blue_onyx_prism_night_model_fallback_total{model="b\"q",reason="not_ready"} 3
blue_onyx_prism_night_model_fallback_total{model="b\"q",reason="queue_full"} 4
blue_onyx_prism_night_model_fallback_total{model="b\"q",reason="stopped"} 5
# HELP blue_onyx_prism_verify_total Candidate boxes checked by the model's verifier (verify), by outcome (kept|rejected|unverified; unverified = the verifier was unavailable, busy, late or failed, or over max_crops, and the box was kept).
# TYPE blue_onyx_prism_verify_total counter
blue_onyx_prism_verify_total{model="a",outcome="kept"} 1
blue_onyx_prism_verify_total{model="a",outcome="rejected"} 2
blue_onyx_prism_verify_total{model="a",outcome="unverified"} 3
blue_onyx_prism_verify_total{model="b\"q",outcome="kept"} 2
blue_onyx_prism_verify_total{model="b\"q",outcome="rejected"} 3
blue_onyx_prism_verify_total{model="b\"q",outcome="unverified"} 4
# HELP blue_onyx_prism_inference_ms Model inference time in ms (histogram).
# TYPE blue_onyx_prism_inference_ms histogram
blue_onyx_prism_inference_ms_bucket{model="a",le="1"} 1
blue_onyx_prism_inference_ms_bucket{model="a",le="2"} 1
blue_onyx_prism_inference_ms_bucket{model="a",le="5"} 2
blue_onyx_prism_inference_ms_bucket{model="a",le="10"} 2
blue_onyx_prism_inference_ms_bucket{model="a",le="20"} 3
blue_onyx_prism_inference_ms_bucket{model="a",le="50"} 3
blue_onyx_prism_inference_ms_bucket{model="a",le="100"} 3
blue_onyx_prism_inference_ms_bucket{model="a",le="200"} 3
blue_onyx_prism_inference_ms_bucket{model="a",le="500"} 3
blue_onyx_prism_inference_ms_bucket{model="a",le="1000"} 4
blue_onyx_prism_inference_ms_bucket{model="a",le="2000"} 4
blue_onyx_prism_inference_ms_bucket{model="a",le="5000"} 4
blue_onyx_prism_inference_ms_bucket{model="a",le="+Inf"} 5
blue_onyx_prism_inference_ms_sum{model="a"} 9718
blue_onyx_prism_inference_ms_count{model="a"} 5
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="1"} 1
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="2"} 1
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="5"} 2
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="10"} 2
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="20"} 3
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="50"} 3
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="100"} 3
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="200"} 3
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="500"} 3
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="1000"} 4
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="2000"} 4
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="5000"} 4
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="+Inf"} 5
blue_onyx_prism_inference_ms_sum{model="b\"q"} 9723
blue_onyx_prism_inference_ms_count{model="b\"q"} 5
# HELP blue_onyx_prism_inference_ms_avg Model inference time in ms (avg).
# TYPE blue_onyx_prism_inference_ms_avg gauge
blue_onyx_prism_inference_ms_avg{model="a"} 1943.600
blue_onyx_prism_inference_ms_avg{model="b\"q"} 1944.600
# HELP blue_onyx_prism_inference_ms_min Model inference time in ms (min).
# TYPE blue_onyx_prism_inference_ms_min gauge
blue_onyx_prism_inference_ms_min{model="a"} 0
blue_onyx_prism_inference_ms_min{model="b\"q"} 1
# HELP blue_onyx_prism_inference_ms_max Model inference time in ms (max).
# TYPE blue_onyx_prism_inference_ms_max gauge
blue_onyx_prism_inference_ms_max{model="a"} 9000
blue_onyx_prism_inference_ms_max{model="b\"q"} 9001
# HELP blue_onyx_prism_round_trip_ms Request round trip time in ms (histogram).
# TYPE blue_onyx_prism_round_trip_ms histogram
blue_onyx_prism_round_trip_ms_bucket{model="a",le="1"} 0
blue_onyx_prism_round_trip_ms_bucket{model="a",le="2"} 1
blue_onyx_prism_round_trip_ms_bucket{model="a",le="5"} 1
blue_onyx_prism_round_trip_ms_bucket{model="a",le="10"} 1
blue_onyx_prism_round_trip_ms_bucket{model="a",le="20"} 2
blue_onyx_prism_round_trip_ms_bucket{model="a",le="50"} 3
blue_onyx_prism_round_trip_ms_bucket{model="a",le="100"} 3
blue_onyx_prism_round_trip_ms_bucket{model="a",le="200"} 3
blue_onyx_prism_round_trip_ms_bucket{model="a",le="500"} 3
blue_onyx_prism_round_trip_ms_bucket{model="a",le="1000"} 3
blue_onyx_prism_round_trip_ms_bucket{model="a",le="2000"} 3
blue_onyx_prism_round_trip_ms_bucket{model="a",le="5000"} 4
blue_onyx_prism_round_trip_ms_bucket{model="a",le="+Inf"} 5
blue_onyx_prism_round_trip_ms_sum{model="a"} 29164
blue_onyx_prism_round_trip_ms_count{model="a"} 5
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="1"} 0
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="2"} 1
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="5"} 1
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="10"} 1
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="20"} 2
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="50"} 3
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="100"} 3
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="200"} 3
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="500"} 3
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="1000"} 3
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="2000"} 3
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="5000"} 4
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="+Inf"} 5
blue_onyx_prism_round_trip_ms_sum{model="b\"q"} 29164
blue_onyx_prism_round_trip_ms_count{model="b\"q"} 5
# HELP blue_onyx_prism_round_trip_ms_avg Request round trip time in ms (avg).
# TYPE blue_onyx_prism_round_trip_ms_avg gauge
blue_onyx_prism_round_trip_ms_avg{model="a"} 5832.800
blue_onyx_prism_round_trip_ms_avg{model="b\"q"} 5832.800
# HELP blue_onyx_prism_round_trip_ms_min Request round trip time in ms (min).
# TYPE blue_onyx_prism_round_trip_ms_min gauge
blue_onyx_prism_round_trip_ms_min{model="a"} 2
blue_onyx_prism_round_trip_ms_min{model="b\"q"} 2
# HELP blue_onyx_prism_round_trip_ms_max Request round trip time in ms (max).
# TYPE blue_onyx_prism_round_trip_ms_max gauge
blue_onyx_prism_round_trip_ms_max{model="a"} 27002
blue_onyx_prism_round_trip_ms_max{model="b\"q"} 27002
# HELP blue_onyx_prism_model_info Model device, execution provider and state (initializing|ready|failed|lazy); value is always 1.
# TYPE blue_onyx_prism_model_info gauge
blue_onyx_prism_model_info{model="a",device="GPU.\"1\"",provider="OpenVINO GPU (x)",state="ready"} 1
blue_onyx_prism_model_info{model="b\"q",device="GPU.\"1\"",provider="OpenVINO GPU (x)",state="initializing"} 1
blue_onyx_prism_model_info{model="c",device="GPU.\"1\"",provider="OpenVINO GPU (x)",state="failed"} 1
blue_onyx_prism_model_info{model="d",device="GPU.\"1\"",provider="OpenVINO GPU (x)",state="lazy"} 1
# HELP blue_onyx_prism_model_ready 1 when the model is compiled and serving requests, else 0.
# TYPE blue_onyx_prism_model_ready gauge
blue_onyx_prism_model_ready{model="a"} 1
blue_onyx_prism_model_ready{model="b\"q"} 0
blue_onyx_prism_model_ready{model="c"} 0
blue_onyx_prism_model_ready{model="d"} 0
# HELP blue_onyx_prism_queue_length Requests waiting in the worker queue.
# TYPE blue_onyx_prism_queue_length gauge
blue_onyx_prism_queue_length{model="a"} 2
blue_onyx_prism_queue_length{model="b\"q"} 0
blue_onyx_prism_queue_length{model="c"} 0
blue_onyx_prism_queue_length{model="d"} 1
# HELP blue_onyx_prism_queue_capacity Effective worker queue depth limit (sized after warm-up).
# TYPE blue_onyx_prism_queue_capacity gauge
blue_onyx_prism_queue_capacity{model="a"} 30
blue_onyx_prism_queue_capacity{model="b\"q"} 64
blue_onyx_prism_queue_capacity{model="c"} 0
blue_onyx_prism_queue_capacity{model="d"} 8
"#;

/// The counters are indexed by `reason as usize`: [`RejectReason::ALL`] lists the reasons in
/// declaration order (likewise the per-model label enums).
#[test]
fn reason_lists_follow_declaration_order() {
    for (i, r) in RejectReason::ALL.into_iter().enumerate() {
        assert_eq!(r as usize, i, "{r:?}");
    }
    for (i, r) in DropReason::ALL.into_iter().enumerate() {
        assert_eq!(r as usize, i, "{r:?}");
    }
    for (i, r) in RouteFallback::ALL.into_iter().enumerate() {
        assert_eq!(r as usize, i, "{r:?}");
    }
}

#[test]
fn rejected_counts_each_reason_apart() {
    let m = Metrics::new("0");
    for (i, r) in RejectReason::ALL.into_iter().enumerate() {
        for _ in 0..=i {
            m.record_rejected(r);
        }
    }
    for (i, r) in RejectReason::ALL.into_iter().enumerate() {
        let want = if r == RejectReason::DecodeError {
            0
        } else {
            u64::try_from(i).unwrap() + 1
        };
        assert_eq!(m.rejected(r), want, "{r:?}");
    }
}

#[test]
fn family_and_per_model_helpers() {
    let mut out = String::new();
    family(&mut out, "x_total", Kind::Counter, "Some help.");
    sample(&mut out, "x_total", 7);
    let models = vec![
        Arc::new(ModelMetrics::new("a", "", "")),
        Arc::new(ModelMetrics::new("b\"c", "", "")),
    ];
    models[1].record_drop(DropReason::Timeout);
    per_model(&mut out, "y", &models, |mm| mm.name.len());
    per_model_labeled(
        &mut out,
        "z",
        "reason",
        &models,
        &[DropReason::QueueFull, DropReason::Timeout],
        DropReason::as_str,
        ModelMetrics::dropped,
    );
    assert_eq!(
        out,
        r#"# HELP blue_onyx_prism_x_total Some help.
# TYPE blue_onyx_prism_x_total counter
blue_onyx_prism_x_total 7
blue_onyx_prism_y{model="a"} 1
blue_onyx_prism_y{model="b\"c"} 3
blue_onyx_prism_z{model="a",reason="queue_full"} 0
blue_onyx_prism_z{model="a",reason="timeout"} 0
blue_onyx_prism_z{model="b\"c",reason="queue_full"} 0
blue_onyx_prism_z{model="b\"c",reason="timeout"} 1
"#
    );
}

#[test]
fn vm_rss_parsing() {
    let status = "Name:\tblue\nVmPeak:\t  9999 kB\nVmRSS:\t   12345 kB\nThreads:\t4\n";
    assert_eq!(parse_vm_rss(status), Some(12345 * 1024));
    assert_eq!(parse_vm_rss("Name: x\n"), None);
    assert_eq!(parse_vm_rss("VmRSS: lots kB\n"), None);
    assert_eq!(parse_vm_rss("VmRSS: 5 MB\n"), None);
    let status = "VmRSS:\t   12345 kB\nRssAnon:\t    4321 kB\nRssFile:\t 8000 kB\n";
    assert_eq!(parse_rss_anon(status), Some(4321 * 1024));
    assert_eq!(parse_rss_anon("VmRSS:\t1 kB\n"), None);
}

#[cfg(target_os = "linux")]
#[test]
fn process_stats_on_linux() {
    let p = ProcessStats::read();
    assert!(p.resident_memory_bytes.is_some_and(|b| b > 0));
    assert!(p.open_fds.is_some_and(|n| n >= 3));
    assert_eq!(p.memory_footprint_bytes, None);
    // Anonymous memory is part of the resident set.
    let private = p.private_memory_bytes.unwrap();
    assert!(private > 0, "{p:?}");
    assert!(private <= p.resident_memory_bytes.unwrap(), "{p:?}");
}

#[cfg(target_os = "macos")]
#[test]
fn process_stats_on_macos() {
    let p = ProcessStats::read();
    assert!(p.resident_memory_bytes.is_some_and(|b| b > 0));
    assert!(p.memory_footprint_bytes.is_some_and(|b| b > 0));
    assert!(p.private_memory_bytes.is_some_and(|b| b > 0));
    assert_eq!(p.open_fds, None);
}

#[cfg(windows)]
#[test]
fn process_stats_on_windows() {
    let p = ProcessStats::read();
    assert!(p.resident_memory_bytes.is_some_and(|b| b > 0));
    assert!(p.private_memory_bytes.is_some_and(|b| b > 0));
    assert_eq!((p.memory_footprint_bytes, p.open_fds), (None, None));
}

#[test]
fn histogram_basics() {
    let s = Histogram::new();
    assert_eq!((s.count(), s.min(), s.max()), (0, 0, 0));
    assert_eq!(s.avg(), 0.0);
    s.record(10);
    s.record(30);
    s.record(20);
    assert_eq!(s.count(), 3);
    assert_eq!(s.min(), 10);
    assert_eq!(s.max(), 30);
    assert!((s.avg() - 20.0).abs() < 1e-9);
}

#[test]
fn prometheus_rendering() {
    let m = Metrics::new("1.2.3");
    let mm = Arc::new(ModelMetrics::new("ipcam\"x", "CPU", "OpenVINO CPU"));
    mm.requests.fetch_add(5, Ordering::Relaxed);
    mm.record_drop(DropReason::QueueFull);
    mm.record_drop(DropReason::Initializing);
    mm.record_drop(DropReason::Initializing);
    m.restarts.fetch_add(1, Ordering::Relaxed);
    mm.inference_ms.record(12);
    mm.inference_ms.record(8);
    m.models.write().unwrap().push(mm);
    let text = render_prometheus(&m, &[]);
    assert!(text.contains("blue_onyx_prism_requests_total{model=\"ipcam\\\"x\"} 5"));
    assert!(
        text.contains(
            "blue_onyx_prism_dropped_total{model=\"ipcam\\\"x\",reason=\"queue_full\"} 1"
        )
    );
    assert!(
        text.contains(
            "blue_onyx_prism_dropped_total{model=\"ipcam\\\"x\",reason=\"initializing\"} 2"
        )
    );
    assert!(text.contains("blue_onyx_prism_restarts_total 1"));
    assert!(text.contains("# TYPE blue_onyx_prism_inference_ms histogram"));
    assert!(text.contains("blue_onyx_prism_inference_ms_bucket{model=\"ipcam\\\"x\",le=\"10\"} 1"));
    assert!(text.contains("blue_onyx_prism_inference_ms_bucket{model=\"ipcam\\\"x\",le=\"20\"} 2"));
    assert!(
        text.contains("blue_onyx_prism_inference_ms_bucket{model=\"ipcam\\\"x\",le=\"+Inf\"} 2")
    );
    assert!(text.contains("blue_onyx_prism_inference_ms_sum{model=\"ipcam\\\"x\"} 20"));
    assert!(text.contains("blue_onyx_prism_inference_ms_count{model=\"ipcam\\\"x\"} 2"));
    assert!(text.contains("blue_onyx_prism_inference_ms_avg{model=\"ipcam\\\"x\"} 10.000"));
    assert!(text.contains("blue_onyx_prism_inference_ms_min{model=\"ipcam\\\"x\"} 8"));
    assert!(text.contains("blue_onyx_prism_inference_ms_max{model=\"ipcam\\\"x\"} 12"));
    assert!(text.contains("blue_onyx_prism_uptime_seconds "));
    assert!(text.contains("# TYPE blue_onyx_prism_round_trip_ms_avg gauge"));
    assert!(text.contains("# TYPE blue_onyx_prism_model_info gauge"));
    assert!(!text.contains("blue_onyx_prism_model_info{"));
}

#[test]
fn device_and_provider_update_after_load() {
    let mm = ModelMetrics::new("m", "GPU", "");
    assert_eq!(mm.requested_device(), "GPU");
    assert_eq!(mm.device(), "GPU");
    assert_eq!(mm.execution_provider(), "");
    mm.set_loaded("CPU", "OpenVINO CPU (Apple M2, fallback)");
    assert_eq!(mm.requested_device(), "GPU");
    assert_eq!(mm.device(), "CPU");
    assert_eq!(mm.execution_provider(), "OpenVINO CPU (Apple M2, fallback)");
}

#[test]
fn prometheus_model_gauges() {
    let m = Metrics::new("0.1.0");
    let gauges = vec![
        ModelGauges {
            name: "yolo26s".into(),
            device: "GPU".into(),
            provider: "OpenVINO GPU (Intel(R) UHD Graphics 630 (iGPU))".into(),
            state: ModelStateLabel::Ready,
            queue_length: 2,
            queue_capacity: 30,
        },
        ModelGauges {
            name: "ipcam-general".into(),
            device: "CPU".into(),
            provider: String::new(),
            state: ModelStateLabel::Initializing,
            queue_length: 0,
            queue_capacity: 64,
        },
        ModelGauges {
            name: "rt\"detr".into(),
            device: "CPU".into(),
            provider: String::new(),
            state: ModelStateLabel::Lazy,
            queue_length: 0,
            queue_capacity: 64,
        },
        ModelGauges {
            name: "broken".into(),
            device: "CPU".into(),
            provider: String::new(),
            state: ModelStateLabel::Failed,
            queue_length: 0,
            queue_capacity: 0,
        },
    ];
    let text = render_prometheus(&m, &gauges);
    let has = |line: &str| {
        assert!(
            text.lines().any(|l| l == line),
            "missing line {line:?} in:\n{text}"
        )
    };
    has("# TYPE blue_onyx_prism_model_info gauge");
    has(
        "blue_onyx_prism_model_info{model=\"yolo26s\",device=\"GPU\",provider=\"OpenVINO GPU (Intel(R) UHD Graphics 630 (iGPU))\",state=\"ready\"} 1",
    );
    has(
        "blue_onyx_prism_model_info{model=\"ipcam-general\",device=\"CPU\",provider=\"\",state=\"initializing\"} 1",
    );
    has(
        "blue_onyx_prism_model_info{model=\"rt\\\"detr\",device=\"CPU\",provider=\"\",state=\"lazy\"} 1",
    );
    has(
        "blue_onyx_prism_model_info{model=\"broken\",device=\"CPU\",provider=\"\",state=\"failed\"} 1",
    );
    has("blue_onyx_prism_model_ready{model=\"yolo26s\"} 1");
    has("blue_onyx_prism_model_ready{model=\"ipcam-general\"} 0");
    has("blue_onyx_prism_model_ready{model=\"broken\"} 0");
    has("blue_onyx_prism_queue_length{model=\"yolo26s\"} 2");
    has("blue_onyx_prism_queue_capacity{model=\"yolo26s\"} 30");
    has("blue_onyx_prism_queue_capacity{model=\"broken\"} 0");
    has("# TYPE blue_onyx_prism_queue_length gauge");
    has("# TYPE blue_onyx_prism_queue_capacity gauge");
    has("# TYPE blue_onyx_prism_model_ready gauge");
    // Every sample line is `name{labels} value` with a numeric value.
    for l in text.lines().filter(|l| !l.starts_with('#')) {
        let v = l.rsplit(' ').next().unwrap();
        assert!(v.parse::<f64>().is_ok(), "bad sample line {l:?}");
    }
}

#[test]
fn histogram_bucket_boundaries() {
    let h = Histogram::new();
    for ms in [0, 1, 2, 3, 5000, 5001] {
        h.record(ms);
    }
    let c = h.bucket_counts();
    assert_eq!(c[0], 2, "0 and 1 ms land in le=1");
    assert_eq!(c[1], 1, "2 ms lands in le=2");
    assert_eq!(c[2], 1, "3 ms lands in le=5");
    assert_eq!(c[11], 1, "5000 ms lands in le=5000");
    assert_eq!(c[12], 1, "5001 ms lands in +Inf");
    assert_eq!(c.iter().sum::<u64>(), 6);
    assert_eq!((h.count(), h.sum()), (6, 10_007));
}

#[test]
fn model_entry_is_shared_by_normalized_name() {
    let m = Metrics::new("0");
    let a = m.model("IPcam-General");
    let b = m.model("ipcam-general.onnx");
    assert!(Arc::ptr_eq(&a, &b));
    assert_eq!(m.models.read().unwrap().len(), 1);
    assert!(!Arc::ptr_eq(&a, &m.model("other")));
}

#[test]
fn gpu_memory_gauges_per_adapter() {
    use crate::backend::vram::{MemoryKind, Source, VramReading};
    let mut out = String::new();
    render_gpu_memory(&mut out, &[]);
    assert!(out.is_empty(), "no reading, no series");
    let r = |index, name: &str, kind, total_mb, free_mb, source| VramReading {
        index,
        name: name.into(),
        vendor: crate::backend::detect::GpuVendor::Nvidia,
        kind,
        total_mb,
        free_mb,
        source,
    };
    render_gpu_memory(
        &mut out,
        &[
            r(
                0,
                "Intel(R) UHD Graphics 630",
                MemoryKind::Shared,
                8000,
                7000,
                Source::Dxgi,
            ),
            r(
                1,
                "GTX \"1070\" Ti",
                MemoryKind::Dedicated,
                8192,
                2048,
                Source::Nvml,
            ),
        ],
    );
    assert!(
        out.contains("# TYPE blue_onyx_prism_gpu_memory_total_bytes gauge"),
        "{out}"
    );
    assert!(
        out.contains(
            "blue_onyx_prism_gpu_memory_total_bytes{adapter=\"0\",name=\"Intel(R) UHD Graphics 630\",kind=\"shared\",source=\"dxgi\"} 8388608000"
        ),
        "{out}"
    );
    assert!(
        out.contains(
            "blue_onyx_prism_gpu_memory_free_bytes{adapter=\"1\",name=\"GTX \\\"1070\\\" Ti\",kind=\"dedicated\",source=\"nvml\"} 2147483648"
        ),
        "{out}"
    );
}
