//! Tests of the Recommended order ([`super`]): events, decided frames, the bands of the need and the
//! random slots.

use super::*;

#[test]
fn times_parse_exactly() {
    assert_eq!(event_ms("1970-01-01T00:00:00Z"), Some(0));
    assert_eq!(event_ms("1970-01-01T00:00:01.250Z"), Some(1250));
    assert_eq!(event_ms("1969-12-31T23:59:59.999Z"), Some(-1));
    // The fixed layout agrees with chrono, leap days and month ends included.
    let mut day = chrono::NaiveDate::from_ymd_opt(1999, 12, 25).unwrap();
    let end = chrono::NaiveDate::from_ymd_opt(2101, 1, 10).unwrap();
    while day < end {
        for (h, m, s, ms) in [(0, 0, 0, 0), (23, 59, 59, 999), (12, 34, 56, 789)] {
            let t = day.and_hms_milli_opt(h, m, s, ms).unwrap().and_utc();
            let text = crate::collect::utc_rfc3339(t.into());
            assert_eq!(
                fixed_layout(text.as_bytes()),
                Some(t.timestamp_millis()),
                "{text}"
            );
        }
        day = day + chrono::Days::new(17);
    }
    for leap in ["2024-02-29T00:00:00Z", "2000-02-29T00:00:00Z"] {
        assert!(fixed_layout(leap.as_bytes()).is_some(), "{leap}");
    }
    // Not the layout: chrono's, or nothing.
    for bad in [
        "2023-02-29T00:00:00Z",
        "1900-02-29T00:00:00Z",
        "2026-13-01T00:00:00Z",
        "2026-04-31T00:00:00Z",
        "2026-10-22T24:00:00Z",
        "2026-10-22T12:00:0xZ",
        "",
        "yesterday",
    ] {
        assert_eq!(fixed_layout(bad.as_bytes()), None, "{bad}");
        assert_eq!(event_ms(bad), None, "{bad}");
    }
    assert_eq!(
        event_ms("2026-10-22T14:00:00+02:00"),
        event_ms("2026-10-22T12:00:00Z")
    );
    assert_eq!(
        event_ms("2026-10-22T12:00:00.5Z"),
        Some(event_ms("2026-10-22T12:00:00Z").unwrap() + 500)
    );
}

fn at(s: i64) -> Member {
    Member {
        ms: Some(s * 1000),
        alone: false,
        decided: false,
        listed: None,
    }
}

/// The event of each member, numbered from 0 in the order of `members` (each listed as its
/// index).
fn events_of(members: &[Member]) -> Vec<usize> {
    let mut ms: Vec<Member> = members
        .iter()
        .enumerate()
        .map(|(i, m)| Member {
            listed: Some(i),
            ..*m
        })
        .collect();
    let mut e = Events::default();
    e.add_day(&mut ms);
    let mut of: Vec<(usize, usize)> = e.listed.iter().map(|&(ev, i)| (i, ev)).collect();
    of.sort_unstable();
    // Renumber by first appearance in `members`' order.
    let mut names = std::collections::BTreeMap::new();
    of.into_iter()
        .map(|(_, ev)| {
            let n = names.len();
            *names.entry(ev).or_insert(n)
        })
        .collect()
}

#[test]
fn a_gap_over_a_minute_starts_an_event() {
    assert_eq!(
        events_of(&[at(0), at(60), at(121), at(150), at(1000)]),
        [0, 0, 1, 1, 2]
    );
    // The input order does not matter.
    assert_eq!(events_of(&[at(121), at(0), at(60)]), [0, 1, 1]);
}

#[test]
fn an_event_spans_at_most_ten_minutes() {
    let steady: Vec<Member> = (0..25).map(|i| at(i * 30)).collect();
    let of = events_of(&steady);
    // 0..=600 s is one event, 630 s starts the next.
    assert!(of[..21].iter().all(|e| *e == 0), "{of:?}");
    assert!(of[21..].iter().all(|e| *e == 1), "{of:?}");
}

#[test]
fn imports_and_unknown_times_are_alone_and_split_nothing() {
    let import = Member {
        alone: true,
        ..at(30)
    };
    let unknown = Member { ms: None, ..at(0) };
    let of = events_of(&[at(0), import, unknown, at(50), import, unknown]);
    assert_eq!(of[0], of[3], "the live frames stay one event: {of:?}");
    let mut alone = vec![of[1], of[2], of[4], of[5]];
    alone.sort_unstable();
    alone.dedup();
    assert_eq!(alone.len(), 4, "{of:?}");
    assert!(!alone.contains(&of[0]));
}

/// The sidecar of an imported frame: `kind` with `offset` seconds from the video's start, or
/// no provenance at all for `None`.
fn imported(kind: Option<&str>, offset: Option<f64>) -> Record {
    let mut r = crate::collect::record::empty_record();
    r.model = IMPORT_MODEL.into();
    r.provenance = kind.map(|kind| crate::collect::record::Provenance {
        import_id: "20261027-170500-abcd".into(),
        kind: kind.into(),
        path: Some("Garage.20261027_170000_1.mp4".into()),
        time_offset_s: offset,
        ..crate::collect::record::Provenance::default()
    });
    r
}

/// The ranks [`arrange`] gives two listed frames of sidecars `a` and `b`, `secs` apart, of one
/// day folder and equal keys.
fn ranks_of_two(a: &Record, b: &Record, secs: i64) -> Vec<u32> {
    let mut members = [
        Member {
            alone: own_event(a),
            listed: Some(0),
            ..at(0)
        },
        Member {
            alone: own_event(b),
            listed: Some(1),
            ..at(secs)
        },
    ];
    let mut e = Events::default();
    e.add_day(&mut members);
    let keys = [key(&u(0.2), Visit::default()); 2];
    let mut got: Vec<(usize, u32)> = arrange(&e, &keys, &[], &|a, b| a.cmp(&b));
    got.sort_unstable();
    got.into_iter().map(|(_, r)| r).collect()
}

#[test]
fn frames_of_an_imported_video_chain_and_imported_images_stand_alone() {
    // Two frames of one Blue Iris clip 10 s apart (offsets 0 and 10.034 s): one event.
    let first = imported(Some("video"), Some(0.0));
    let second = imported(Some("video"), Some(10.034));
    assert!(!own_event(&first) && !own_event(&second));
    assert_eq!(ranks_of_two(&first, &second, 10), [0, 1]);
    // A URL or a dataset import is a video too.
    for kind in ["url", "dataset"] {
        let f = imported(Some(kind), Some(3.0));
        assert!(!own_event(&f), "{kind}");
        assert_eq!(ranks_of_two(&first, &f, 10), [0, 1], "{kind}");
    }
    // Two images of a folder 10 s apart: file times, two events.
    let image = imported(Some(IMAGE_KIND), None);
    assert!(own_event(&image));
    assert_eq!(ranks_of_two(&image, &image, 10), [0, 0]);
    // An image with an offset (none is written) is still an image.
    assert!(own_event(&imported(Some(IMAGE_KIND), Some(1.0))));
    // A video frame without an offset, or an import without provenance: alone.
    let no_offset = imported(Some("video"), None);
    assert!(own_event(&no_offset));
    assert_eq!(ranks_of_two(&first, &no_offset, 10), [0, 0]);
    assert!(own_event(&imported(None, None)));
    assert_eq!(ranks_of_two(&first, &imported(None, None), 10), [0, 0]);
    // A collected frame is never alone, provenance or not.
    let mut collected = imported(Some(IMAGE_KIND), None);
    collected.model = "m0".into();
    assert!(!own_event(&collected));
}

fn u(margin: f32) -> Uncertainty {
    Uncertainty {
        margin: Some(margin),
        ..Uncertainty::default()
    }
}

/// The need every frame of [`order`] has: 5 bands, 2 at rank 1, 1 at rank 2.
const NEED: Visit = Visit {
    score: 500,
    expanded: false,
};

/// `arrange` over one day of listed frames `us` (times `secs`, each of need [`NEED`]) with
/// `decided` more decided frames at `decided_at`: the listed indices in order, with ranks.
fn order(us: &[Uncertainty], secs: &[i64], decided_at: &[i64]) -> Vec<(usize, u32)> {
    order_of(us, &vec![NEED; us.len()], secs, decided_at)
}

/// [`order`] with each frame's need.
fn order_of(
    us: &[Uncertainty],
    visits: &[Visit],
    secs: &[i64],
    decided_at: &[i64],
) -> Vec<(usize, u32)> {
    let mut members: Vec<Member> = secs
        .iter()
        .enumerate()
        .map(|(i, s)| Member {
            listed: Some(i),
            ..at(*s)
        })
        .collect();
    members.extend(decided_at.iter().map(|s| Member {
        decided: true,
        ..at(*s)
    }));
    let mut e = Events::default();
    e.add_day(&mut members);
    let keys: Vec<Key> = us.iter().zip(visits).map(|(u, v)| key(u, *v)).collect();
    arrange(&e, &keys, visits, &|a, b| a.cmp(&b))
}

#[test]
fn the_first_frame_of_each_event_comes_before_any_second() {
    // Event A at 0..20 s holds the two most uncertain frames; event B at 1000 s one more.
    let us = [u(0.0), u(0.01), u(0.3)];
    let got = order(&us, &[0, 20, 1000], &[]);
    assert_eq!(got, [(0, 0), (2, 0), (1, 1)]);
}

#[test]
fn decided_frames_raise_the_rank() {
    let us = [u(0.0), u(0.3)];
    // A reviewed frame of event A that the queue does not list.
    let got = order(&us, &[0, 1000], &[30]);
    assert_eq!(got, [(1, 0), (0, 1)]);
    // A decided frame far from both is an event of its own: nothing moves.
    assert_eq!(order(&us, &[0, 1000], &[5000]), [(0, 0), (1, 0)]);
}

#[test]
fn reopened_frames_come_first_and_repeat_only_frames_last() {
    let reopened = Uncertainty {
        relabel: Some("model m: 1 new box".into()),
        ..u(0.4)
    };
    let repeats = Uncertainty {
        repeats_only: true,
        relabel: Some("x".into()),
        ..u(0.0)
    };
    // Reopened, second in its event, still before a lone first frame.
    let us = [u(0.0), reopened, u(0.1), repeats];
    let got = order(&us, &[0, 10, 5000, 9000], &[]);
    assert_eq!(
        got.iter().map(|x| x.0).collect::<Vec<_>>(),
        [1, 2, 0, 3],
        "{got:?}"
    );
    // Ahead of its event's other frame, it took rank 0.
    assert_eq!(got[0], (1, 0));
    assert_eq!(got[2], (0, 1));
}

fn need(score: u32) -> Visit {
    Visit {
        score,
        expanded: false,
    }
}

#[test]
fn the_need_counts_in_bands_and_uncertainty_decides_within_one() {
    // 0 and 99 share a band: the more uncertain first. 100 is a band above both.
    let us = [u(0.4), u(0.0), u(0.45)];
    let got = order_of(&us, &[need(99), need(0), need(100)], &[0, 1000, 2000], &[]);
    assert_eq!(got.iter().map(|x| x.0).collect::<Vec<_>>(), [2, 1, 0]);
    assert_eq!(NEED_BAND, 100);
}

#[test]
fn a_rare_second_frame_beats_a_common_first() {
    // Event A: a frame of need 3000 and its second frame of the same need; event B a common
    // first frame of need 300, more uncertain. The rank divides: 3000 / 2 = 1500 > 300.
    let us = [u(0.3), u(0.3), u(0.0)];
    let visits = [need(3000), need(3000), need(300)];
    let got = order_of(&us, &visits, &[0, 10, 1000], &[]);
    assert_eq!(got, [(0, 0), (1, 1), (2, 0)]);
    // Equal needs: the first frame of each event before any second.
    let got = order_of(&us, &[need(300); 3], &[0, 10, 1000], &[]);
    assert_eq!(got, [(2, 0), (0, 0), (1, 1)]);
}

#[test]
fn a_rare_visit_expands() {
    // Two events of four frames each, one decided frame ahead in each; one visit expands.
    let us = vec![u(0.2); 6];
    let mut visits = vec![need(1000); 6];
    for v in &mut visits[..3] {
        v.expanded = true;
    }
    let got = order_of(&us, &visits, &[0, 10, 20, 1000, 1010, 1020], &[30, 1030]);
    // Expanded: 1000 * 4 / (4 + r) at r = 1, 2, 3 (800, 666, 571); else 1000 / (1 + r)
    // (500, 333, 250).
    assert_eq!(visit_score(1000, 1, true), 800);
    assert_eq!(visit_score(1000, 3, true), 571);
    assert_eq!(visit_score(1000, 1, false), 500);
    assert_eq!(visit_score(1000, 0, false), 1000);
    let ids: Vec<usize> = got.iter().map(|x| x.0).collect();
    assert_eq!(ids, [0, 1, 2, 3, 4, 5], "{got:?}");
    assert_eq!(got[2].1, 3);
    assert_eq!(got[5].1, 3);
}

#[test]
fn the_order_is_total() {
    // Equal keys: only `tie` tells them apart, and it decides every pair.
    let us = vec![u(0.2); 6];
    let secs = [0, 0, 0, 1000, 1000, 5000];
    let got = order(&us, &secs, &[]);
    let ids: Vec<usize> = got.iter().map(|x| x.0).collect();
    assert_eq!(ids, [0, 3, 5, 1, 4, 2]);
    let ranks: Vec<u32> = got.iter().map(|x| x.1).collect();
    assert_eq!(ranks, [0, 0, 0, 1, 1, 2]);
    // With a tie that never says Equal for two indices, two calls agree whatever the input
    // order.
    let mut e = Events::default();
    let mut members: Vec<Member> = secs
        .iter()
        .enumerate()
        .rev()
        .map(|(i, s)| Member {
            listed: Some(i),
            ..at(*s)
        })
        .collect();
    e.add_day(&mut members);
    let keys: Vec<Key> = us.iter().map(|u| key(u, NEED)).collect();
    let visits = vec![NEED; us.len()];
    assert_eq!(arrange(&e, &keys, &visits, &|a, b| a.cmp(&b)), got);
}

#[test]
fn the_pool_hash_is_pinned() {
    // FNV-1a 64 itself: of nothing, the offset basis; of "a", the published value.
    let fnv = |bytes: &[u8]| {
        bytes.iter().fold(FNV_OFFSET, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(FNV_PRIME)
        })
    };
    assert_eq!(fnv(b""), 14_695_981_039_346_656_037);
    assert_eq!(fnv(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(RANDOM_SALT, "bop-random-pick-v1/");
    assert_eq!(RANDOM_EVERY, 5);
    // A changed salt or hash would move every frame in or out of the pool: the frames already
    // marked would no longer be pool frames.
    let a = "day/drive/2026-10-21/20261021T010203004Z_a.jpg";
    assert_eq!(pool_hash(a), 3_014_258_616_504_270_761);
    assert_eq!(pool_hash(a), fnv(format!("{RANDOM_SALT}{a}").as_bytes()));
    assert_eq!(pool_hash_bytes(a.bytes()), pool_hash(a));
    assert!(!in_pool(a));
    let b = "day/drive/2026-10-21/20261021T010203004Z_b.jpg";
    assert_eq!(pool_hash(b), 8_372_720_720_226_647_124);
    // About one frame in five, by path alone.
    let n = 10_000;
    let pooled = (0..n)
        .filter(|i| in_pool(&format!("day/cam/2026-10-21/f{i}.jpg")))
        .count();
    assert!((1_800..=2_200).contains(&pooled), "{pooled}");
    // A reopened frame takes no random slot.
    let h = (0..)
        .map(|i| pool_hash(&format!("day/cam/2026-10-21/f{i}.jpg")))
        .find(|h| h.is_multiple_of(RANDOM_EVERY))
        .unwrap();
    assert!(is_pool_frame(h, false));
    assert!(!is_pool_frame(h, true));
    assert!(!is_pool_frame(h + 1, false));
}

/// The served list as text: `r<i>` for rest, `P<i>` for pool.
fn served(rest: usize, pool: usize, decided: u64) -> Vec<String> {
    let r: Vec<usize> = (0..rest).collect();
    let p: Vec<usize> = (100..100 + pool).collect();
    interleave(&r, &p, decided)
        .into_iter()
        .map(|(i, random)| {
            assert_eq!(random, i >= 100);
            if random {
                format!("P{}", i - 100)
            } else {
                format!("r{i}")
            }
        })
        .collect()
}

#[test]
fn every_fifth_slot_is_random_from_the_decided_count() {
    let s = |v: &[&str]| v.iter().map(|x| (*x).to_string()).collect::<Vec<_>>();
    assert_eq!(
        served(8, 3, 0),
        s(&[
            "r0", "r1", "r2", "r3", "P0", "r4", "r5", "r6", "r7", "P1", "P2"
        ])
    );
    assert_eq!(served(4, 2, 4), s(&["P0", "r0", "r1", "r2", "r3", "P1"]));
    assert_eq!(served(4, 2, 2), s(&["r0", "r1", "P0", "r2", "r3", "P1"]));
    // Only the phase counts: 7 decided is 2 decided.
    assert_eq!(served(4, 2, 7), served(4, 2, 2));
    assert_eq!(served(4, 2, u64::MAX), served(4, 2, u64::MAX % 5));
    for decided in 0..20u64 {
        let got = served(40, 40, decided);
        assert_eq!(got.len(), 80);
        for (i, x) in got.iter().take(45).enumerate() {
            let random = (decided + i as u64) % RANDOM_EVERY == RANDOM_EVERY - 1;
            assert_eq!(x.starts_with('P'), random, "{decided}: slot {i} of {got:?}");
        }
    }
}

#[test]
fn when_one_side_runs_out_the_other_fills() {
    let s = |v: &[&str]| v.iter().map(|x| (*x).to_string()).collect::<Vec<_>>();
    // No pool frame left: the random slots take the rest.
    assert_eq!(served(3, 0, 4), s(&["r0", "r1", "r2"]));
    assert_eq!(
        served(7, 1, 0),
        s(&["r0", "r1", "r2", "r3", "P0", "r4", "r5", "r6"])
    );
    // Nothing but pool frames: in hash order, all random picks.
    assert_eq!(served(0, 3, 0), s(&["P0", "P1", "P2"]));
    assert_eq!(served(1, 4, 0), s(&["r0", "P0", "P1", "P2", "P3"]));
    assert!(served(0, 0, 3).is_empty());
}

#[test]
fn the_frames_ahead_keep_their_slots_across_a_save_or_a_skip() {
    // A save or a skip of the frame shown (the first) takes it out and adds one decided
    // frame: what the page loaded ahead is still what comes, whichever side it was.
    for decided in 0..10u64 {
        let rest: Vec<usize> = (0..12).collect();
        let pool: Vec<usize> = (100..106).collect();
        let before = interleave(&rest, &pool, decided);
        let (first, _) = before[0];
        let rest2: Vec<usize> = rest.iter().copied().filter(|i| *i != first).collect();
        let pool2: Vec<usize> = pool.iter().copied().filter(|i| *i != first).collect();
        assert_eq!(
            interleave(&rest2, &pool2, decided + 1),
            before[1..],
            "decided {decided}"
        );
    }
    // Next without a save changes nothing: the same list, one place on.
    assert_eq!(served(5, 5, 3), served(5, 5, 3));
}

#[test]
fn random_slots_hold_pool_frames_and_the_rest_keeps_its_order() {
    // Six listed frames in arrange's order 5, 3, 1, 0, 2, 4 (ranks = index); 1 and 4 are pool
    // frames, 4 of the smaller hash.
    let order: Vec<(usize, u32)> = [5, 3, 1, 0, 2, 4]
        .iter()
        .map(|&i| (i, u32::try_from(i).unwrap()))
        .collect();
    let hash = |i: usize| match i {
        1 => Some(10),
        4 => Some(5),
        _ => None,
    };
    let got = with_random_slots(&order, &hash, &|a, b| a.cmp(&b), 3);
    assert_eq!(
        got,
        [
            (5, 5, false),
            (4, 4, true),
            (3, 3, false),
            (0, 0, false),
            (2, 2, false),
            (1, 1, true),
        ]
    );
    // Pool and rest are disjoint, and every frame comes once.
    let mut seen: Vec<usize> = got.iter().map(|x| x.0).collect();
    seen.sort_unstable();
    assert_eq!(seen, [0, 1, 2, 3, 4, 5]);
    // A hash tie: the path decides.
    let tie = |i: usize| (i == 1 || i == 4).then_some(5);
    let got = with_random_slots(&order, &tie, &|a, b| b.cmp(&a), 0);
    let pool: Vec<usize> = got.iter().filter(|x| x.2).map(|x| x.0).collect();
    assert_eq!(pool, [4, 1]);
}

#[test]
fn only_the_default_view_has_random_slots() {
    let default = Filters {
        order: Order::Recommended,
        ..Filters::default()
    };
    assert!(random_slots(&default));
    // The source is the population: allowed.
    assert!(random_slots(&Filters {
        source: super::super::queue::QueueSource::All,
        ..default.clone()
    }));
    let not = [
        Filters {
            order: Order::Uncertain,
            ..default.clone()
        },
        Filters {
            status: StatusFilter::Any,
            ..default.clone()
        },
        Filters {
            status: StatusFilter::Is(Status::Skipped),
            ..default.clone()
        },
        Filters {
            camera: Some("gate".into()),
            ..default.clone()
        },
        Filters {
            scene: Some("night".into()),
            ..default.clone()
        },
        Filters {
            label: ["person".to_string()].into(),
            ..default.clone()
        },
        Filters {
            bucket: Some(crate::collect::Bucket::Positive),
            ..default.clone()
        },
        Filters {
            auto: Some(super::super::queue::AutoFilter::Review),
            ..default.clone()
        },
        Filters {
            balance: super::super::queue::Balance::parse("class").unwrap(),
            ..default.clone()
        },
        Filters {
            order: Order::Newest,
            ..default.clone()
        },
        Filters {
            order: Order::Oldest,
            ..default.clone()
        },
    ];
    // A time range, either end or both, with times or not: the picks must stay a sample of
    // every day.
    let not = not.into_iter().chain(
        [
            (Some("2026-10-21"), None, None, None),
            (None, None, Some("2026-10-21"), None),
            (Some("2026-10-01"), None, Some("2026-10-31"), None),
            (
                Some("2026-10-21"),
                Some("16:00"),
                Some("2026-10-21"),
                Some("18:00"),
            ),
        ]
        .map(|(df, tf, dt, tt)| Filters {
            range: super::super::queue::TimeRange::parse(df, tf, dt, tt, crate::clock::Zone::Utc)
                .unwrap(),
            ..default.clone()
        }),
    );
    for f in not {
        assert!(!random_slots(&f), "{f:?}");
    }
    // The class list the route adds is no filter.
    assert!(random_slots(&Filters {
        wanted: Some((vec!["person".into()], vec![])),
        ..default
    }));
}
