//! Tests of the static spots ([`super`]) on synthetic observations: what is a spot, ids, and that
//! clustering stays bounded on a large camera.

use super::*;

/// A car box on frame `i` of `camera` on day `d` (of 2026-10-0d), at `b` shifted by `j`.
fn obs(camera: &str, i: usize, d: usize, label: &str, b: [f32; 4], j: f32) -> Obs {
    Obs {
        camera: camera.into(),
        frame: format!("{camera}/{d}/{i:04}"),
        day: format!("2026-10-{d:02}"),
        scene: if i.is_multiple_of(3) { "night" } else { "day" }.into(),
        label: label.into(),
        bbox: [b[0] + j, b[1] + j, b[2] + j, b[3] + j],
    }
}

const A: [f32; 4] = [0.10, 0.50, 0.30, 0.70];
/// Beside [`A`]: IoU 0.
const B: [f32; 4] = [0.32, 0.50, 0.52, 0.70];

/// `n` frames of `camera` over `days` days with a car at `b`, jittered a little.
fn parked(camera: &str, n: usize, days: usize, b: [f32; 4], from: usize) -> Vec<Obs> {
    (0..n)
        .map(|i| {
            let j = ((i * 7) % 5) as f32 * 0.002;
            obs(camera, from + i, i % days + 1, "car", b, j)
        })
        .collect()
}

// QA-192: the frame sample's hash is pinned (FNV-1a 64): of nothing, the offset basis; of "a",
// the published value; a key as the sample hashes it.
#[test]
fn the_sample_hash_is_pinned() {
    assert_eq!(fnv1a(""), 14_695_981_039_346_656_037);
    assert_eq!(fnv1a("a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(
        fnv1a("day/drive/2026-10-21/20261021T010203004Z_a"),
        6_932_700_042_157_016_026
    );
}

#[test]
fn a_place_on_enough_frames_and_days_is_a_spot() {
    let t = Table::build(parked("patio", 12, 3, A, 0));
    let s = t.camera("patio");
    assert_eq!(s.len(), 1, "{t:?}");
    let s = &s[0];
    assert_eq!((s.frames, s.days, s.label.as_str()), (12, 3, "car"));
    assert_eq!(s.object, VEHICLE);
    assert_eq!(s.scenes.values().sum::<usize>(), 12);
    assert!(iou(&s.bbox, &A) > 0.9, "{:?}", s.bbox);
    assert_eq!(s.id, "patio/vehicle/5-25-15-35");
    // Too few frames, or one day only: no spot.
    assert!(Table::build(parked("patio", 9, 3, A, 0)).is_empty());
    assert!(Table::build(parked("patio", 30, 1, A, 0)).is_empty());
    // Another camera is its own.
    let mut two = parked("patio", 12, 3, A, 0);
    two.extend(parked("drive", 5, 3, A, 100));
    let t = Table::build(two);
    assert_eq!(t.len(), 1);
    assert!(t.camera("drive").is_empty());
}

#[test]
fn neighbouring_places_stay_two_spots() {
    // Two cars side by side on the same frames, and a chain of boxes from one to the other,
    // each at IoU > 0.9 with the next (single linkage would make it all one spot).
    let mut v = parked("cam", 20, 4, A, 0);
    v.extend(parked("cam", 20, 4, B, 0));
    for k in 0..=22 {
        let x = 0.10 + k as f32 * 0.01;
        v.push(obs("cam", 500 + k, 1, "car", [x, 0.50, x + 0.2, 0.70], 0.0));
    }
    let t = Table::build(v);
    let s = t.camera("cam");
    assert_eq!(s.len(), 2, "{t:?}");
    assert!(s.iter().all(|s| s.frames >= 20), "{t:?}");
    assert!(
        iou(&s[0].bbox, &A) > 0.9 && iou(&s[1].bbox, &B) > 0.9,
        "{t:?}"
    );
    // A box half way lies at neither.
    assert!(t.spot_at("cam", "car", &[0.21, 0.50, 0.41, 0.70]).is_none());
}

#[test]
fn vehicles_are_one_object_and_the_label_is_the_majority() {
    let mut v = parked("cam", 12, 3, A, 0);
    for o in v.iter_mut().take(5) {
        o.label = "truck".into();
    }
    let t = Table::build(v.clone());
    assert_eq!(t.len(), 1);
    assert_eq!(t.camera("cam")[0].label, "car");
    // A tie goes to the first by name.
    for o in v.iter_mut().take(6) {
        o.label = "truck".into();
    }
    assert_eq!(Table::build(v).camera("cam")[0].label, "car");
    // A person at the place is another object: no spot of it, and it is not at the car's.
    let t = Table::build(parked("cam", 12, 3, A, 0));
    assert!(t.spot_at("cam", "person", &A).is_none());
    assert!(t.spot_at("cam", "truck", &A).is_some());
    assert!(t.spot_at("cam", "Car", &A).is_some(), "case-insensitive");
}

#[test]
fn the_result_does_not_depend_on_the_order() {
    let mut v = parked("cam", 30, 5, A, 0);
    v.extend(parked("cam", 15, 3, B, 100));
    v.extend(parked("other", 11, 2, B, 300));
    let first = Table::build(v.clone());
    assert_eq!(first.len(), 3);
    // Reversed, and rotated: the same spots and ids.
    let mut r = v.clone();
    r.reverse();
    assert_eq!(Table::build(r), first);
    let mut rot = v;
    rot.rotate_left(17);
    assert_eq!(Table::build(rot), first);
}

#[test]
fn static_only_needs_every_box_at_a_spot() {
    let t = Table::build(parked("cam", 12, 3, A, 0));
    let id = t.camera("cam")[0].id.clone();
    assert_eq!(t.static_only("cam", [("car", A)]), Some(vec![id.as_str()]));
    assert_eq!(
        is_static_only([("truck", A)], t.camera("cam")),
        Some(vec![id.as_str()])
    );
    assert_eq!(t.static_only("cam", [("car", A), ("person", B)]), None);
    assert_eq!(t.static_only("cam", Vec::<(&str, [f32; 4])>::new()), None);
    assert_eq!(t.static_only("elsewhere", [("car", A)]), None);
}

#[test]
fn a_spot_without_a_day_is_counted_without_it() {
    let t = Table::build(parked("cam", 12, 2, A, 0));
    let s = &t.camera("cam")[0];
    assert_eq!(s.by_day.get("2026-10-01"), Some(&6));
    assert_eq!(s.frames_without("2026-10-01"), 6);
    assert_eq!(s.days_without("2026-10-01"), 1);
    assert!(!s.holds_without("2026-10-01"));
    assert_eq!(s.frames_without("2026-11-30"), 12);
    let t = Table::build(parked("cam", 33, 3, A, 0));
    assert!(t.camera("cam")[0].holds_without("2026-10-01"));
}

#[test]
fn ids_round_to_steps_and_collisions_get_a_suffix() {
    assert_eq!(
        spot_id("c", "vehicle", &[0.1, 0.2, 0.3, 0.4]),
        "c/vehicle/5-10-15-20"
    );
    assert_eq!(
        spot_id("c", "dog", &[0.0, 0.0, 1.0, 1.2]),
        "c/dog/0-0-50-50"
    );
    // A little jitter keeps the id.
    let a = Table::build(parked("cam", 12, 3, A, 0));
    let b = Table::build(parked("cam", 13, 3, A, 50));
    assert_eq!(a.camera("cam")[0].id, b.camera("cam")[0].id);
    // Two bench places so close they round alike (they cannot both be spots at the spot IoU,
    // so a high test IoU makes them).
    let benches = |b: [f32; 4], from: usize| -> Vec<Obs> {
        (0..12)
            .map(|i| obs("cam", from + i, i % 3 + 1, "bench", b, 0.0))
            .collect()
    };
    let mut v = benches([0.40, 0.40, 0.60, 0.60], 0);
    v.extend(benches([0.405, 0.40, 0.605, 0.60], 100));
    let t = Table::build_at(v, 0.99);
    let ids: Vec<&str> = t.spots().map(|s| s.id.as_str()).collect();
    assert_eq!(ids.len(), 2, "{t:?}");
    assert_eq!(ids[1], format!("{}~2", ids[0]));
}

#[test]
fn a_large_camera_is_clustered_on_a_fixed_sample() {
    let v: Vec<Obs> = (0..MAX_OBS_PER_CAMERA + 50)
        .map(|i| obs("big", i, i % 4 + 1, "car", A, 0.0))
        .collect();
    let s = sample_frames(&v);
    assert_eq!(s.len(), MAX_OBS_PER_CAMERA);
    let mut r = v.clone();
    r.reverse();
    assert_eq!(
        sample_frames(&r),
        s,
        "the sample does not depend on the order"
    );
    // Frames without a box that may be static come along without using the bound.
    let mut with_people = v.clone();
    with_people.extend((0..30).map(|i| obs("big", 90_000 + i, 1, "person", B, 0.0)));
    let car_frames: BTreeSet<&str> = v.iter().map(|o| o.frame.as_str()).collect();
    let s2 = sample_frames(&with_people);
    let cars2: BTreeSet<&str> = s2
        .iter()
        .copied()
        .filter(|f| car_frames.contains(f))
        .collect();
    assert_eq!(cars2, s);
    // The spot is found on the sample and counted on every frame.
    let t = Table::build(v);
    let sp = &t.camera("big")[0];
    assert_eq!((sp.frames, sp.days), (MAX_OBS_PER_CAMERA + 50, 4));
}

/// One car jittered in every one of `n` frames over 20 days of camera `cam`, plus `noise`
/// small boxes scattered over the frame on frames of their own.
fn one_car_everywhere(n: usize, noise: usize) -> Vec<Obs> {
    let mut v: Vec<Obs> = (0..n)
        .map(|i| {
            let j = (i % 7) as f32 * 0.0015;
            obs("cam", i, i % 20 + 1, "car", A, j)
        })
        .collect();
    for k in 0..noise {
        // A fixed scatter (a multiplicative hash), 3% boxes away from the car.
        let h = (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let x = 0.35 + (h % 1000) as f32 / 1000.0 * 0.6;
        let y = ((h >> 20) % 1000) as f32 / 1000.0 * 0.9;
        v.push(obs(
            "cam",
            1_000_000 + k,
            k % 20 + 1,
            "car",
            [x, y, x + 0.03, y + 0.03],
            0.0,
        ));
    }
    v
}

#[test]
fn clustering_is_bounded_by_the_sample_and_counting_is_linear() {
    // The case that took 21.6 s and 4.1 GB when every neighbour pair was stored: one car in
    // 20,000 frames (all mutual neighbours), plus noise. The work is counted, not timed.
    let n = 20_000;
    let mut work = Work::default();
    let t = Table::build_counted(
        one_car_everywhere(n, 2_000),
        SPOT_IOU,
        MIN_DAY_SHARE,
        &mut work,
    );
    let spots = t.camera("cam");
    let car = spots
        .iter()
        .find(|s| iou(&s.bbox, &A) > 0.9)
        .unwrap_or_else(|| panic!("{t:?}"));
    // Counted over every frame, not only the sample.
    assert_eq!((car.frames, car.days, car.stay_days), (n, 20, 20));
    assert_eq!(car.by_day.values().sum::<usize>(), n);
    let s = MAX_OBS_PER_CAMERA as u64;
    assert!(work.clustered <= s, "{work:?}");
    // At most the sweep over every pair of the sample, plus the rounds' gathers; and in any
    // case what a sample of a few thousand boxes costs (a bound of 20,000 boxes, as before,
    // would cost 200 million here).
    assert!(
        work.cluster_ious <= s * s + 2 * MAX_ROUNDS as u64 * s * 4,
        "{work:?}"
    );
    assert!(work.cluster_ious <= 20_000_000, "{work:?}");
    // Counting: each box against the few candidates of its object.
    let boxes = (n + 2_000) as u64;
    assert!(
        work.count_ious <= boxes * 2 * spots.len() as u64,
        "{work:?}"
    );
    // Twice the frames: the clustering costs the same order, the counting twice.
    let mut more = Work::default();
    let t2 = Table::build_counted(
        one_car_everywhere(2 * n, 4_000),
        SPOT_IOU,
        MIN_DAY_SHARE,
        &mut more,
    );
    let car2 = t2
        .camera("cam")
        .iter()
        .find(|s| iou(&s.bbox, &A) > 0.9)
        .unwrap();
    assert_eq!(car2.frames, 2 * n);
    assert!(more.clustered <= s, "{more:?}");
    assert!(
        more.cluster_ious <= s * s + 2 * MAX_ROUNDS as u64 * s * 4,
        "{more:?}"
    );
    // What storing every pair took: n^2 / 2 IoUs for the car alone.
    assert!(
        work.cluster_ious + work.count_ious < (n as u64 * n as u64) / 10,
        "{work:?}"
    );
}

/// The clustering as it was before the bound (every neighbour pair stored, supports kept
/// exact eagerly), without the dwell rule: the reference the lazy seed must equal.
fn eager(obs: &[&Obs], t: f32) -> Vec<[f32; 4]> {
    let n = obs.len();
    let mut frame_ids: BTreeMap<&str, usize> = BTreeMap::new();
    for o in obs {
        let next = frame_ids.len();
        frame_ids.entry(o.frame.as_str()).or_insert(next);
    }
    let frame_of: Vec<usize> = obs.iter().map(|o| frame_ids[o.frame.as_str()]).collect();
    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in (i + 1)..n {
            if frame_of[i] != frame_of[j] && iou(&obs[i].bbox, &obs[j].bbox) >= t {
                nbrs[i].push(j);
                nbrs[j].push(i);
            }
        }
    }
    let mut assigned = vec![false; n];
    let mut no_seed = vec![false; n];
    let support_of = |i: usize, assigned: &[bool]| -> usize {
        let f: BTreeSet<usize> = std::iter::once(&i)
            .chain(&nbrs[i])
            .filter(|&&j| !assigned[j])
            .map(|&j| frame_of[j])
            .collect();
        f.len()
    };
    let gather = |rep: &[f32; 4], assigned: &[bool]| -> Vec<usize> {
        let mut best: BTreeMap<usize, (f32, usize)> = BTreeMap::new();
        for (i, o) in obs.iter().enumerate() {
            let v = iou(rep, &o.bbox);
            if assigned[i] || v < t {
                continue;
            }
            match best.get(&frame_of[i]) {
                Some((bv, _)) if *bv >= v => {}
                _ => {
                    best.insert(frame_of[i], (v, i));
                }
            }
        }
        let mut m: Vec<usize> = best.into_values().map(|(_, i)| i).collect();
        m.sort_unstable();
        m
    };
    let median = |m: &[usize]| -> [f32; 4] {
        let at = |k: usize| lower_median(m.iter().map(|&i| obs[i].bbox[k]).collect());
        [at(0), at(1), at(2), at(3)]
    };
    let mut out = Vec::new();
    loop {
        let support: Vec<usize> = (0..n).map(|i| support_of(i, &assigned)).collect();
        let Some(seed) = (0..n)
            .filter(|&i| !assigned[i] && !no_seed[i] && support[i] >= MIN_FRAMES)
            .max_by(|&a, &b| support[a].cmp(&support[b]).then(b.cmp(&a)))
        else {
            break;
        };
        let mut rep = obs[seed].bbox;
        let mut members = gather(&rep, &assigned);
        for _ in 0..MAX_ROUNDS {
            if members.is_empty() {
                break;
            }
            let next_rep = median(&members);
            let next = gather(&next_rep, &assigned);
            let same = next == members;
            rep = next_rep;
            members = next;
            if same {
                break;
            }
        }
        let days: BTreeSet<&str> = members.iter().map(|&i| obs[i].day.as_str()).collect();
        if members.len() < MIN_FRAMES || days.len() < MIN_DAYS || !proper_box(&rep) {
            no_seed[seed] = true;
            members.iter().for_each(|&i| no_seed[i] = true);
            continue;
        }
        members.iter().for_each(|&i| assigned[i] = true);
        out.push(rep);
    }
    out
}

#[test]
fn the_lazy_seed_finds_what_storing_every_pair_found() {
    // Neighbouring places, a chain between them, places of uneven support that overlap, one
    // that fails the days rule, and scattered boxes: the representatives are those of the
    // eager rule, in the same order, at several IoUs.
    let mut v = parked("cam", 30, 3, A, 0);
    v.extend(parked("cam", 14, 2, B, 100));
    v.extend(parked("cam", 25, 1, [0.13, 0.52, 0.33, 0.72], 200));
    v.extend(parked("cam", 18, 4, [0.16, 0.50, 0.36, 0.70], 300));
    for k in 0..=22 {
        let x = 0.10 + k as f32 * 0.01;
        v.push(obs(
            "cam",
            500 + k,
            k % 3 + 1,
            "car",
            [x, 0.50, x + 0.2, 0.70],
            0.0,
        ));
    }
    for k in 0..60usize {
        let h = (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let x = (h % 700) as f32 / 1000.0;
        let y = ((h >> 24) % 700) as f32 / 1000.0;
        let w = 0.05 + ((h >> 40) % 100) as f32 / 1000.0;
        v.push(obs(
            "cam",
            700 + k,
            k % 4 + 1,
            "car",
            [x, y, x + w, y + w],
            0.0,
        ));
    }
    let mut sorted: Vec<&Obs> = v.iter().collect();
    sorted.sort_by(|a, b| canonical(a, b));
    let totals = day_totals(v.iter());
    for t in [0.5f32, 0.6, 0.7, 0.8] {
        let mut work = Work::default();
        let lazy = cluster(&sorted, t, 0.0, &totals, &mut work);
        let reference = eager(&sorted, t);
        assert!(!reference.is_empty(), "{t}");
        assert_eq!(lazy, reference, "IoU {t}");
    }
    // The table is the same whatever the order, and every box was clustered (no sample).
    let mut work = Work::default();
    let t = Table::build_counted(v.clone(), SPOT_IOU, MIN_DAY_SHARE, &mut work);
    assert_eq!(work.clustered, v.len() as u64);
    let mut r = v;
    r.reverse();
    assert_eq!(Table::build(r), t);
}

/// `per_day` frames of camera `gate` on each of `days` days with people only, and on `with`
/// of them a car at `b` too.
fn busy(per_day: usize, days: usize, with: usize, b: [f32; 4], label: &str) -> Vec<Obs> {
    let mut v = Vec::new();
    for d in 1..=days {
        for i in 0..per_day {
            let frame = d * 1000 + i;
            let x = 0.02 * (i % 20) as f32;
            v.push(obs(
                "gate",
                frame,
                d,
                "person",
                [x, 0.1, x + 0.05, 0.3],
                0.0,
            ));
            if i < with {
                let j = (i % 5) as f32 * 0.002;
                v.push(obs("gate", frame, d, label, b, j));
            }
        }
    }
    v
}

#[test]
fn visitors_stopping_now_and_then_are_no_spot_a_parked_car_is() {
    // Visitors' cars stop at the gate on 6 of 40 busy frames a day, 4 days: 24 frames on 4
    // days would have made a spot; on 15% of each day's frames they did not stay.
    let visitors = busy(40, 4, 6, A, "car");
    assert!(Table::build_with(visitors.clone(), SPOT_IOU, 0.0).len() == 1);
    let t = Table::build(visitors.clone());
    assert!(t.is_empty(), "{t:?}");
    assert!(t.spot_at("gate", "car", &A).is_none());
    // A car parked through the day is on most frames: a spot, every day counts.
    let parked_car = busy(40, 4, 30, A, "car");
    let t = Table::build(parked_car);
    let s = &t.camera("gate")[0];
    assert_eq!((s.frames, s.days, s.stay_days), (120, 4, 4));
    assert_eq!(s.day_frames.get("2026-10-01"), Some(&40));
    assert!((s.day_shares()["2026-10-01"] - 0.75).abs() < 1e-9);
    // 3 of 10 reach 0.3 exactly.
    assert!(reaches(3, 10, 0.3) && !reaches(2, 10, 0.3));
}

#[test]
fn a_day_it_did_not_stay_counts_frames_but_not_days() {
    // Parked on day 1 (all of 20 frames) and day 2 (all of 20); on day 3 it shows on 5 of 40.
    let mut v = busy(20, 2, 20, A, "car");
    for i in 0..40 {
        let frame = 3000 + i;
        let x = 0.02 * (i % 20) as f32;
        v.push(obs(
            "gate",
            frame,
            3,
            "person",
            [x, 0.1, x + 0.05, 0.3],
            0.0,
        ));
        if i < 5 {
            v.push(obs("gate", frame, 3, "car", A, 0.0));
        }
    }
    let t = Table::build(v);
    let s = &t.camera("gate")[0];
    assert_eq!((s.frames, s.days, s.stay_days), (45, 3, 2));
    assert!(s.stayed_on("2026-10-01") && !s.stayed_on("2026-10-03"));
    // Without day 3 it still holds; without day 1 one day it stayed is left: no evidence.
    assert!(s.holds_without("2026-10-03"));
    assert!(!s.holds_without("2026-10-01"));
    assert_eq!(s.stay_days_without("2026-10-01"), 1);
}

#[test]
fn spot_at_takes_the_best_iou() {
    let mut v = parked("cam", 12, 3, A, 0);
    let near = [0.16, 0.50, 0.36, 0.70];
    v.extend(parked("cam", 12, 3, near, 100));
    let t = Table::build_at(v, 0.7);
    assert_eq!(t.len(), 2, "{t:?}");
    let probe = [0.15, 0.50, 0.35, 0.70];
    let s = t.spot_at("cam", "car", &probe).unwrap();
    let other = t.spots().find(|x| x.id != s.id).unwrap();
    assert!(iou(&s.bbox, &probe) >= iou(&other.bbox, &probe));
}

#[test]
fn only_things_that_park_may_be_static() {
    for l in [
        "car",
        "Truck",
        "bus",
        "van",
        "motorcycle",
        "motorbike",
        "bicycle",
        "boat",
    ] {
        assert!(may_be_static(l), "{l}");
        assert!(!is_animate(l), "{l}");
    }
    // Known inanimate COCO classes, also under an alias.
    for l in ["bench", "potted plant", "pottedplant", "chair"] {
        assert!(may_be_static(l), "{l}");
    }
    // People and animals: COCO's, and those the auto-labeler knows besides.
    for l in [
        "person", " Person ", "dog", "cat", "bird", "horse", "raccoon", "deer", "fox",
    ] {
        assert!(is_animate(l), "{l}");
        assert!(!may_be_static(l), "{l}");
    }
    // A class this build cannot place is never static either (the safe side).
    for l in ["groundhog", "trash can", ""] {
        assert!(!is_animate(l), "{l}");
        assert!(!may_be_static(l), "{l}");
    }
}

#[test]
fn people_and_animals_never_form_a_spot() {
    // A person sitting at one place on 12 frames over 3 days, a raccoon at its den, and a
    // parked car: only the car is a spot.
    let mut v = parked("cam", 12, 3, A, 0);
    for label in ["person", "raccoon", "groundhog"] {
        for o in parked("cam", 12, 3, B, 100) {
            v.push(Obs {
                label: label.into(),
                ..o
            });
        }
    }
    let t = Table::build(v.clone());
    assert_eq!(t.len(), 1, "{t:?}");
    assert_eq!(t.camera("cam")[0].object, VEHICLE);
    for label in ["person", "raccoon", "groundhog"] {
        assert!(t.spot_at("cam", label, &B).is_none(), "{label}");
        assert_eq!(t.static_only("cam", [(label, B)]), None, "{label}");
    }
    // A parked car with a person beside it: not static-only, as before.
    assert_eq!(t.static_only("cam", [("car", A), ("person", B)]), None);
    assert!(t.static_only("cam", [("car", A)]).is_some());
    // The same boxes as a bench form a spot.
    let benches: Vec<Obs> = v
        .into_iter()
        .filter(|o| o.label == "person")
        .map(|o| Obs {
            label: "bench".into(),
            ..o
        })
        .collect();
    assert_eq!(Table::build(benches).len(), 1);
    // A person matched against a spot of persons (a table made elsewhere) is not at it.
    let mut fake = t.clone();
    if let Some(s) = fake.cameras.get_mut("cam").and_then(|v| v.first_mut()) {
        s.object = "person".into();
        s.bbox = B;
    }
    assert!(fake.spot_at("cam", "person", &B).is_none());
}
