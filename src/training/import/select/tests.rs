//! Tests of the frame selection ([`super`]): the FFmpeg expression, near duplicates, quotas,
//! k-center and the budget.

use super::*;

#[test]
fn select_expression_keeps_scene_changes_at_a_bounded_rate() {
    assert_eq!(
        select_expr(0.3, 2.0, 10.0),
        "if(isnan(prev_selected_t),1,gt(scene,0.3)*gte(t-prev_selected_t,0.5)+gte(t-prev_selected_t,10))"
    );
    assert_eq!(
        select_expr(0.25, 0.0, 0.0),
        "if(isnan(prev_selected_t),1,gt(scene,0.25))"
    );
    assert_eq!(
        select_expr(2.0, 3.0, 2.5),
        "if(isnan(prev_selected_t),1,gt(scene,1)*gte(t-prev_selected_t,0.3333)+gte(t-prev_selected_t,2.5))"
    );
    // Never exponent notation (FFmpeg reads `1e+05` differently).
    let tiny = select_expr(0.3, 1e-5, 1e-6);
    assert!(!tiny.contains("e+") && !tiny.contains("e-"), "{tiny}");
}

#[test]
fn dedup_drops_near_duplicates_per_camera() {
    let a = 0u64;
    let b = 0b111111u64; // 6 bits from a: a duplicate at <= 6
    let c = 0b1111111u64; // 7 bits from a, 1 from b
    let far = u64::MAX;
    let f = |h: u64, g: &'static str, t: f64| (h, g, t);
    let kept = dedup(
        &[
            f(a, "x", 0.0),
            f(b, "x", 1.0),
            f(c, "x", 2.0),
            f(far, "x", 3.0),
            f(a, "y", 4.0),
        ],
        6,
        0.0,
    );
    // c is within 6 of b, but b was dropped: compared with kept frames only (a: 7 bits).
    assert_eq!(kept, [0, 2, 3, 4]);
    assert_eq!(dedup(&[f(a, "x", 0.0), f(b, "x", 1.0)], 5, 0.0), [0, 1]);
    assert!(dedup(&[], 6, 10.0).is_empty());
    // The window: the same picture 30 s later is kept, 5 s later dropped.
    assert_eq!(
        dedup(
            &[
                f(a, "x", 0.0),
                f(a, "x", 5.0),
                f(a, "x", 30.0),
                f(a, "x", 33.0)
            ],
            6,
            10.0
        ),
        [0, 2]
    );
}

#[test]
fn quotas_fill_equal_shares_then_redistribute() {
    let m = |v: &[(&str, usize)]| -> BTreeMap<String, usize> {
        v.iter().map(|(k, n)| ((*k).to_string(), *n)).collect()
    };
    assert_eq!(
        quotas(&m(&[("day", 100), ("ir", 3), ("night", 10)]), 30),
        m(&[("day", 17), ("ir", 3), ("night", 10)])
    );
    assert_eq!(
        quotas(&m(&[("day", 100), ("ir", 100)]), 31),
        m(&[("day", 16), ("ir", 15)])
    );
    assert_eq!(
        quotas(&m(&[("day", 2), ("ir", 1)]), 10),
        m(&[("day", 2), ("ir", 1)])
    );
    assert_eq!(quotas(&m(&[("day", 5)]), 0), m(&[("day", 0)]));
    let q = quotas(&m(&[("a", 7), ("b", 7), ("c", 7)]), 20);
    assert_eq!(q.values().sum::<usize>(), 20);
    assert!(q.values().all(|v| *v >= 6));
}

fn unit(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / n).collect()
}

#[test]
fn k_center_covers_the_clusters_before_repeating_one() {
    // Three tight clusters on the axes; ten points near x, three near y, two near z.
    let mut pts = Vec::new();
    for i in 0..10 {
        pts.push(unit(&[1.0, 0.01 * i as f32, 0.0]));
    }
    for i in 0..3 {
        pts.push(unit(&[0.01 * i as f32, 1.0, 0.0]));
    }
    for i in 0..2 {
        pts.push(unit(&[0.0, 0.01 * i as f32, 1.0]));
    }
    let refs: Vec<&[f32]> = pts.iter().map(Vec::as_slice).collect();
    let picked = k_center(&refs, 3);
    let cluster = |i: usize| {
        if i < 10 {
            0
        } else if i < 13 {
            1
        } else {
            2
        }
    };
    let mut cs: Vec<usize> = picked.iter().map(|i| cluster(*i)).collect();
    cs.sort_unstable();
    assert_eq!(cs, [0, 1, 2], "{picked:?}");
    // Starts from the medoid (the big x cluster) and is deterministic.
    assert_eq!(cluster(picked[0]), 0);
    assert_eq!(k_center(&refs, 3), picked);
    assert_eq!(k_center(&refs, 100).len(), pts.len());
    assert!(k_center(&[], 3).is_empty());
    // Every pick is distinct.
    let mut all = k_center(&refs, 15);
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), 15);
}

#[test]
fn k_center_on_dhashes_and_balanced_pick() {
    let hashes = [0u64, 1, 3, u64::MAX, u64::MAX - 1, 0xFFFF_0000_0000_0000];
    let p = k_center_hamming(&hashes, 3);
    assert_eq!(p[0], 0);
    assert_eq!(p[1], 3, "the farthest from 0 first");
    assert_eq!(p[2], 5);
    let groups = ["day", "day", "day", "day", "ir", "ir"];
    let picked = pick(&groups, &hashes, None, 4, true);
    assert_eq!(picked.len(), 4);
    assert_eq!(picked.iter().filter(|i| **i >= 4).count(), 2, "{picked:?}");
    let unbalanced = pick(&groups, &hashes, None, 2, false);
    assert_eq!(unbalanced, [0, 3]);
    // With embeddings: k-center on them.
    let e: Vec<Vec<f32>> = (0..6)
        .map(|i| unit(&[1.0, if i == 2 { 5.0 } else { 0.01 * i as f32 }]))
        .collect();
    let flat: Vec<f32> = e.concat();
    let picked = pick(&groups, &hashes, Some((&flat, 2)), 3, false);
    assert!(picked.contains(&2), "the outlier is covered: {picked:?}");
    // Rows that do not cover every candidate: the dHash.
    assert_eq!(
        pick(&groups, &hashes, Some((&flat[..10], 2)), 2, false),
        unbalanced
    );
    assert_eq!(pick(&groups, &hashes, Some((&[], 0)), 2, false), unbalanced);
}

/// Audit 2026-11 (QA-109): exact duplicates (distance 0 to everything) are taken in index
/// order, each once: the tie rule of the picks list holds with the `taken` marks.
#[test]
fn k_center_takes_identical_points_in_index_order() {
    assert_eq!(
        k_center_hamming(&[7u64; 50], 10),
        (0..10).collect::<Vec<_>>()
    );
    assert_eq!(k_center_hamming(&[7u64; 5], 10), (0..5).collect::<Vec<_>>());
    // NaN distances (a broken embedding): every point is still taken exactly once.
    let nan = [f32::NAN, f32::NAN];
    let (a, b) = (unit(&[1.0, 0.0]), unit(&[0.0, 1.0]));
    let refs: Vec<&[f32]> = vec![&a, &nan, &b, &nan];
    let mut p = k_center(&refs, 4);
    assert_eq!(p.len(), 4);
    p.sort_unstable();
    assert_eq!(p, [0, 1, 2, 3]);
}

/// Audit 2026-11 (QA-109): an import's largest selection (20,000 candidates, thousands of
/// frames) is O(n*k) distance work, seconds even unoptimized; the picks list lookup it had
/// made it O(n*k^2), minutes.
#[test]
fn k_center_of_a_large_import_is_fast() {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let hashes: Vec<u64> = (0..20_000)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        })
        .collect();
    let start = std::time::Instant::now();
    let p = k_center_hamming(&hashes, 3_000);
    let took = start.elapsed();
    assert_eq!(p.len(), 3_000);
    let mut d = p.clone();
    d.sort_unstable();
    d.dedup();
    assert_eq!(d.len(), 3_000, "every pick distinct");
    assert!(took < std::time::Duration::from_secs(30), "{took:?}");
}

#[test]
fn stride_spreads_evenly() {
    assert_eq!(stride(10, 3), [1, 5, 8]);
    assert_eq!(stride(4, 4), [0, 1, 2, 3]);
    assert_eq!(stride(3, 10), [0, 1, 2]);
    assert!(stride(5, 0).is_empty());
    let s = stride(1000, 7);
    assert_eq!(s.len(), 7);
    assert!(s.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn budget_is_fair_across_cameras_then_videos() {
    // Camera a has 1 video, b has 9: each camera gets half of 1000, not 100 per video.
    let mut cams = vec!["a"];
    cams.extend(["b"; 9]);
    let b = budget(&cams, 0, 1000, 1500);
    assert_eq!(b.per_video[0], 500);
    assert_eq!(b.per_video[1..].iter().sum::<usize>(), 500);
    assert!(
        b.per_video[1..].iter().all(|q| *q == 55 || *q == 56),
        "{b:?}"
    );
    assert_eq!(b.images, 0);
    // The per-video cap leaves the rest to the other camera.
    let b = budget(&cams, 0, 1000, 100);
    assert_eq!(b.per_video[0], 100);
    assert!(b.per_video[1..].iter().all(|q| *q == 100), "{b:?}");
    // Plenty of budget: everyone gets the cap.
    let b = budget(&["x", "y"], 10, 20_000, 1500);
    assert_eq!(b.per_video, [1500, 1500]);
    assert_eq!((b.images, b.image_total), (10, 10));
    assert!(b.warnings(20_000).is_empty());
    assert_eq!((b.max_per_video(), b.min_per_video()), (1500, 1500));
}

#[test]
fn budget_keeps_images_when_videos_are_many() {
    // 200 videos of 1500 each could fill 20 000 alone; the images keep a fair share.
    let cams: Vec<&str> = (0..200).map(|i| ["c1", "c2", "c3", "c4"][i % 4]).collect();
    let b = budget(&cams, 5000, 20_000, 1500);
    assert_eq!(b.images, 4000, "one fifth: four cameras and the images");
    assert_eq!(b.per_video.iter().sum::<usize>() + b.images, 20_000);
    assert!(
        b.per_video.iter().all(|q| *q == 80),
        "{:?}",
        &b.per_video[..4]
    );
    assert!(b.warnings(20_000)[0].contains("4000 of 5000 images"));
    // Few images: all of them, the videos get the rest.
    let b = budget(&cams, 30, 20_000, 1500);
    assert_eq!(b.images, 30);
    assert_eq!(b.per_video.iter().sum::<usize>(), 19_970);
    assert_eq!(b.skipped_videos(), 0);
}

#[test]
fn budget_stride_samples_videos_beyond_the_budget() {
    // 10 videos of one camera, 4 frames of budget: 4 videos spread over the 10, 1 each.
    let b = budget(&["a"; 10], 0, 4, 1500);
    assert_eq!(b.per_video.iter().sum::<usize>(), 4);
    assert_eq!(b.skipped_videos(), 6);
    let read: Vec<usize> = (0..10).filter(|i| b.per_video[*i] > 0).collect();
    assert_eq!(read, stride(10, 4));
    assert!(b.warnings(4)[0].contains("6 of 10 videos skipped"));
    assert_eq!(b.min_per_video(), 1);
    // Only images.
    let b = budget(&[], 50, 20, 1500);
    assert!(b.per_video.is_empty());
    assert_eq!(b.images, 20);
    assert_eq!(b.max_per_video(), 0);
}
