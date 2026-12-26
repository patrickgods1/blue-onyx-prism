//! Tests of the threshold advice ([`super`]): the objectives, the exact and the grid pick against
//! brute force, targets that are not met, and what may be applied.

use super::super::metrics::Counts;
use super::super::roc::FrameRates;
use super::*;
use crate::benchmark::metrics::SWEEP_THRESHOLDS;

fn pt(t: f32, tp: usize, fp: usize, fn_: usize) -> ThresholdPoint {
    ThresholdPoint::new(t, Counts { tp, fp, fn_ }, 10)
}

/// A typical curve over 10 objects: recall falls and precision rises with the threshold.
fn curve() -> Vec<ThresholdPoint> {
    vec![
        pt(0.1, 10, 30, 0), // P .25  R 1   F1 .4    F2 .625
        pt(0.2, 9, 6, 1),   // P .6   R .9  F1 .72   F2 .818
        pt(0.3, 8, 2, 2),   // P .8   R .8  F1 .8    F2 .8
        pt(0.4, 7, 1, 3),   // P .875 R .7  F1 .778  F2 .729
        pt(0.5, 6, 0, 4),   // P 1    R .6  F1 .75   F2 .652
        pt(0.6, 0, 0, 10),  // nothing detected
    ]
}

#[test]
fn objectives_parse_and_print() {
    for (s, o) in [
        ("f1", Objective::F1),
        (" F2 ", Objective::F2),
        ("precision:0.9", Objective::Precision(0.9)),
        ("Precision:1", Objective::Precision(1.0)),
        ("", Objective::F1),
    ] {
        assert_eq!(s.parse::<Objective>().unwrap(), o, "{s}");
    }
    for bad in [
        "f3",
        "precision:",
        "precision:abc",
        "precision:0",
        "precision:1.5",
    ] {
        assert!(bad.parse::<Objective>().is_err(), "{bad}");
    }
    assert_eq!(Objective::Precision(0.9).to_string(), "precision:0.9");
    assert_eq!(
        "recall:0.8".parse::<Objective>().unwrap(),
        Objective::Recall(0.8)
    );
    assert_eq!(Objective::Recall(0.8).to_string(), "recall:0.8");
    assert!("recall:2".parse::<Objective>().is_err());
    assert_eq!(
        serde_json::to_string(&Objective::Precision(0.85)).unwrap(),
        "\"precision:0.85\""
    );
    let o: Objective = serde_json::from_str("\"f2\"").unwrap();
    assert_eq!(o, Objective::F2);
    assert!(serde_json::from_str::<Objective>("\"recall\"").is_err());
    assert_eq!(
        Objective::Precision(0.9).describe(),
        "recall at precision \u{2265} 90%"
    );
    // Frame objectives.
    assert_eq!("youden".parse::<Objective>().unwrap(), Objective::Youden);
    assert_eq!(" Youden ".parse::<Objective>().unwrap(), Objective::Youden);
    assert_eq!(
        "fpr:0.05".parse::<Objective>().unwrap(),
        Objective::Fpr(0.05)
    );
    assert_eq!("fpr:0".parse::<Objective>().unwrap(), Objective::Fpr(0.0));
    for bad in ["fpr:", "fpr:x", "fpr:1", "fpr:-0.1"] {
        assert!(bad.parse::<Objective>().is_err(), "{bad}");
    }
    assert_eq!(Objective::Youden.to_string(), "youden");
    assert_eq!(Objective::Fpr(0.05).to_string(), "fpr:0.05");
    assert_eq!(
        serde_json::to_string(&Objective::Fpr(0.1)).unwrap(),
        "\"fpr:0.1\""
    );
    assert!(Objective::Youden.is_frame() && Objective::Fpr(0.1).is_frame());
    assert!(!Objective::F1.is_frame());
    assert!(Objective::STANDARD.contains(&Objective::Youden));
}

/// Images with person/car frames (scores tend higher on positive frames) and matching box
/// predictions; `coarse` rounds scores so frames tie.
fn random_frames(seed: u64, n: usize, coarse: bool) -> Vec<super::super::metrics::SweepImage> {
    use super::super::metrics::{SweepImage, SweepPred};
    use super::super::roc::FrameSample;
    let mut seed = seed;
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as f32 / (1u64 << 31) as f32
    };
    (0..n)
        .map(|_| {
            let mut img = SweepImage {
                frame_classes: vec!["person".into(), "car".into()],
                ..SweepImage::default()
            };
            for class in ["person", "car"] {
                let positive = rnd() < 0.4;
                let mut score = if rnd() < 0.25 {
                    0.0
                } else {
                    (0.05 + rnd() * 0.6 + if positive { 0.3 } else { 0.0 }).min(1.0)
                };
                if coarse && score > 0.0 {
                    score = ((score * 20.0).round() / 20.0).max(0.05);
                }
                if positive {
                    img.gt.push((class.into(), false));
                }
                if score > 0.0 {
                    img.preds.push(SweepPred {
                        confidence: score,
                        after: f32::NEG_INFINITY,
                        score,
                        class: class.into(),
                        tp: positive,
                        small: false,
                    });
                }
                img.frames.push(FrameSample {
                    class: class.into(),
                    positive,
                    score,
                    spans: None,
                });
            }
            img
        })
        .collect()
}

/// Youden and fpr:x picks equal brute force over the 0.01 grid of the per-frame rates; the
/// reported threshold keeps the FPR target and sits in the middle of its plateau.
#[test]
fn frame_objectives_match_brute_force() {
    use super::super::metrics::SweepScope;
    for seed in 1..40u64 {
        let imgs = random_frames(seed, 20 + seed as usize * 2, seed % 2 == 0);
        let refs: Vec<&super::super::metrics::SweepImage> = imgs.iter().collect();
        let bp = Breakpoints::new(&refs, SweepScope::All);
        let fs = bp.per_frame.as_ref().unwrap();
        // One sample per frame: as many as frames (none is ignore-only here).
        assert_eq!(fs.positives + fs.negatives, imgs.len());
        for o in [
            Objective::Youden,
            Objective::Fpr(0.0),
            Objective::Fpr(0.05),
            Objective::Fpr(0.2),
        ] {
            let score = |t: f32| {
                let r = fs.rates_at(t);
                match o {
                    Objective::Youden => r.youden(),
                    Objective::Fpr(x) => r.fpr.filter(|&v| v <= x + 1e-12).and(r.tpr),
                    _ => unreachable!(),
                }
            };
            let brute = grid()
                .into_iter()
                .filter_map(score)
                .fold(f64::NEG_INFINITY, f64::max);
            let p = exact_pick(&bp, o).unwrap();
            assert!(p.met, "seed {seed} {o}");
            assert!(
                (p.exact_score.unwrap() - brute).abs() < 1e-12,
                "seed {seed} {o}: {:?} vs {brute}",
                p.exact_score
            );
            assert_eq!(p.point, bp.point_at(p.threshold));
            assert_eq!(p.point.per_frame, Some(fs.rates_at(p.threshold)));
            assert!(p.threshold >= MIN_THRESHOLD);
            let f = p.point.per_frame.unwrap();
            if let Objective::Fpr(x) = o {
                assert!(f.fpr.unwrap() <= x + 1e-12, "seed {seed} {o}: {f:?}");
            }
            // Every grid value of the plateau scores within PLATEAU of the optimum, the
            // pick is its middle.
            let [lo, hi] = p.plateau.unwrap();
            let run: Vec<f32> = grid()
                .into_iter()
                .filter(|&t| t >= lo - 1e-6 && t <= hi + 1e-6)
                .collect();
            for &t in &run {
                let v = score(t).unwrap();
                assert!(v >= brute - PLATEAU - 1e-9, "seed {seed} t {t}");
            }
            assert_eq!(run.get((run.len() - 1) / 2).copied(), Some(p.threshold));
            // Ties go to the higher threshold: no higher grid value scores as well.
            let et = p.exact_threshold.unwrap();
            for t in grid().into_iter().filter(|&t| t > et) {
                assert!(
                    score(t).is_none_or(|v| v < brute - 1e-12),
                    "seed {seed} {o}: {t} ties {et}"
                );
            }
        }
    }
}

#[test]
fn frame_objectives_hand_computed_and_undefined() {
    use super::super::metrics::{SweepImage, SweepScope};
    // Positive frames .9 .6 .3; negative frames .7 .2 0.
    let mut imgs = Vec::new();
    for (score, positive) in [
        (0.9, true),
        (0.6, true),
        (0.3, true),
        (0.7, false),
        (0.2, false),
        (0.0, false),
    ] {
        let mut i = SweepImage {
            frame_classes: vec!["person".into()],
            ..SweepImage::default()
        };
        if positive {
            i.gt.push(("person".into(), false));
        }
        if score > 0.0 {
            i.preds.push(sp("person", score, positive));
        }
        imgs.push(i);
    }
    let refs: Vec<&SweepImage> = imgs.iter().collect();
    let bp = Breakpoints::new(&refs, SweepScope::All);
    // J = TPR - FPR by alerting set: {.9} 1/3, {+.7} 0, {+.6} 1/3, {+.3} 2/3, {+.2} 1/3.
    // Best: thresholds (0.2, 0.3], grid 0.21 ..= 0.30, middle 0.25.
    let p = exact_pick(&bp, Objective::Youden).unwrap();
    assert_eq!(p.exact_threshold, Some(0.3));
    assert!((p.exact_score.unwrap() - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(p.plateau, Some([0.21, 0.3]));
    assert_eq!(p.threshold, 0.25);
    let f = p.point.per_frame.unwrap();
    assert_eq!((f.tp, f.fp), (3, 1));
    // FPR <= 0.4 (1 of 3 negatives may alert): highest TPR keeps down to .3 (FPR 1/3).
    let q = exact_pick(&bp, Objective::Fpr(0.4)).unwrap();
    assert_eq!(q.exact_threshold, Some(0.3));
    // FPR 0: only the .9 frame may alert -> 0.71 ..= 0.90; middle 0.80.
    let z = exact_pick(&bp, Objective::Fpr(0.0)).unwrap();
    assert_eq!((z.exact_threshold, z.threshold), (Some(0.9), 0.8));
    assert_eq!(z.point.per_frame.unwrap().fp, 0);
    // No negative frames: frame objectives are undefined; box objectives still work.
    let only_pos: Vec<&SweepImage> = refs.iter().take(3).copied().collect();
    let bp = Breakpoints::new(&only_pos, SweepScope::All);
    assert!(exact_pick(&bp, Objective::Youden).is_none());
    assert!(exact_pick(&bp, Objective::Fpr(0.1)).is_none());
    assert!(exact_pick(&bp, Objective::F1).is_some());
    // No frame samples at all (small-object scope).
    let bp = Breakpoints::new(&refs, SweepScope::Small);
    assert!(bp.frames.is_none() && bp.per_frame.is_none() && bp.empty.is_none());
    assert!(exact_pick(&bp, Objective::Youden).is_none());
    assert!(exact_pick(&bp, Objective::RecallAtFa(5.0)).is_none());
}

#[test]
fn picks_by_objective() {
    let c = curve();
    let f1 = pick(&c, Objective::F1).unwrap();
    assert_eq!((f1.threshold, f1.met, f1.note.is_none()), (0.3, true, true));
    let f2 = pick(&c, Objective::F2).unwrap();
    assert_eq!(f2.threshold, 0.2);
    // Highest recall with precision >= 0.85: 0.4 (P .875 R .7).
    let p = pick(&c, Objective::Precision(0.85)).unwrap();
    assert_eq!((p.threshold, p.met), (0.4, true));
    assert_eq!(p.objective, "precision:0.85");
    // Highest precision with recall >= 0.8: 0.3 (P .8 R .8); recall 1 only at 0.1.
    assert_eq!(pick(&c, Objective::Recall(0.8)).unwrap().threshold, 0.3);
    assert_eq!(pick(&c, Objective::Recall(1.0)).unwrap().threshold, 0.1);
    // Precision 1 is reached at 0.5 only.
    assert_eq!(pick(&c, Objective::Precision(1.0)).unwrap().threshold, 0.5);
}

#[test]
fn ties_go_to_the_higher_threshold() {
    // Same counts at 0.3 and 0.35: same F1, the higher threshold wins.
    let c = vec![
        pt(0.25, 5, 5, 5),
        pt(0.3, 8, 2, 2),
        pt(0.35, 8, 2, 2),
        pt(0.4, 1, 0, 9),
    ];
    assert_eq!(pick(&c, Objective::F1).unwrap().threshold, 0.35);
    assert_eq!(pick(&c, Objective::Precision(0.8)).unwrap().threshold, 0.35);
    // Order of the input does not matter.
    let mut r = c.clone();
    r.reverse();
    assert_eq!(pick(&r, Objective::F1).unwrap().threshold, 0.35);
}

#[test]
fn unreachable_precision_falls_back_with_a_note() {
    let c = vec![pt(0.1, 10, 30, 0), pt(0.2, 9, 6, 1), pt(0.3, 8, 2, 2)];
    let p = pick(&c, Objective::Precision(0.95)).unwrap();
    assert!(!p.met);
    assert_eq!(p.threshold, 0.3, "the most precise threshold");
    let note = p.note.unwrap();
    assert!(note.contains("95%") && note.contains("80%"), "{note}");
    // Equal precision: the higher recall.
    let c = vec![pt(0.1, 4, 4, 6), pt(0.2, 2, 2, 8)];
    let p = pick(&c, Objective::Precision(0.9)).unwrap();
    assert_eq!(p.threshold, 0.1);
    // No ground truth, or no detections at all.
    let none = vec![ThresholdPoint::new(
        0.5,
        Counts {
            tp: 0,
            fp: 3,
            fn_: 0,
        },
        2,
    )];
    assert!(pick(&none, Objective::F1).is_none());
    let silent = vec![pt(0.5, 0, 0, 3), pt(0.6, 0, 0, 3)];
    assert!(pick(&silent, Objective::Precision(0.9)).is_none());
    // F1 0 everywhere: still a pick (highest threshold), with a note.
    let f = pick(&silent, Objective::F1).unwrap();
    assert_eq!(f.threshold, 0.6);
    assert!(f.note.is_some());
}

#[test]
fn table_rows_cover_the_middle_and_the_marks() {
    let full: Vec<ThresholdPoint> = SWEEP_THRESHOLDS.iter().map(|&t| pt(t, 1, 1, 1)).collect();
    let rows = table_points(&full, &[]);
    assert_eq!(rows.len(), 13);
    assert_eq!((rows[0].threshold, rows[12].threshold), (0.2, 0.8));
    let rows = table_points(
        &full,
        &[pt(0.1, 1, 1, 1), pt(0.42, 1, 1, 1), pt(0.5, 1, 1, 1)],
    );
    assert_eq!(rows.len(), 15);
    assert_eq!(rows[0].threshold, 0.1);
    assert!(rows.iter().any(|p| p.threshold == 0.42));
}

/// NMS families post-processed at 0.05 and filtered at `t` give exactly the detections of
/// post-processing at `t` (greedy NMS keeps a box based on more confident boxes only).
#[test]
fn nms_after_low_threshold_then_filter_is_exact() {
    use crate::model::yolo5::Yolo5;
    use crate::model::{Family, NamedOutput, OutputBuf, PostParams, PreprocessCtx, ResizeMode};
    let mut seed: u64 = 42;
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as f32 / (1u64 << 31) as f32
    };
    let classes = 3;
    let rows = 400;
    let mut data = Vec::with_capacity(rows * (5 + classes));
    for _ in 0..rows {
        // Many boxes on a small canvas: plenty overlap.
        let (cx, cy) = (20.0 + rnd() * 600.0, 20.0 + rnd() * 600.0);
        data.extend([cx, cy, 30.0 + rnd() * 40.0, 30.0 + rnd() * 40.0, rnd()]);
        for _ in 0..classes {
            data.push(rnd());
        }
    }
    let out = vec![NamedOutput {
        name: "output0".into(),
        shape: vec![1, rows, 5 + classes],
        data: OutputBuf::F32(data),
    }];
    let ctx = PreprocessCtx {
        orig_w: 640,
        orig_h: 640,
        input_w: 640,
        input_h: 640,
        mode: ResizeMode::Letterbox,
        scale: 1.0,
        pad_x: 0.0,
        pad_y: 0.0,
    };
    let fam = Yolo5::new(classes);
    let at = |t: f32| {
        fam.postprocess(
            &out,
            &ctx,
            &PostParams {
                confidence_threshold: t,
                nms_iou: 0.45,
            },
        )
        .unwrap()
    };
    let low = at(0.05);
    assert!(low.len() > 20);
    for t in SWEEP_THRESHOLDS {
        let filtered: Vec<_> = low.iter().filter(|d| d.score >= t).cloned().collect();
        assert_eq!(filtered, at(t), "t = {t}");
    }
}

#[test]
fn plateau_prefers_the_widest_near_best_run() {
    let v = |x: &[Option<f64>]| x.to_vec();
    // A lone spike (0.800 at index 1) vs a broad top within 0.002 (indices 3..=5).
    let s = v(&[
        Some(0.70),
        Some(0.800),
        Some(0.70),
        Some(0.7985),
        Some(0.7990),
        Some(0.7981),
        Some(0.0),
    ]);
    let r = grid_run(&s, PLATEAU).unwrap();
    assert_eq!((r.best, r.first, r.last, r.middle()), (1, 3, 5, 4));
    // Without tolerance: the spike only.
    let r = grid_run(&s, 0.0).unwrap();
    assert_eq!((r.first, r.last), (1, 1));
    // Equally wide runs: the higher one; equal scores: the higher value is the best. An
    // even count takes the lower middle.
    let t = v(&[Some(0.5), Some(0.5), Some(0.1), Some(0.5), Some(0.5), None]);
    let r = grid_run(&t, PLATEAU).unwrap();
    assert_eq!((r.best, r.first, r.last, r.middle()), (4, 3, 4, 3));
    // A missed target (None) splits runs.
    let u = v(&[Some(0.9), None, Some(0.9), Some(0.9)]);
    assert_eq!(
        grid_run(&u, PLATEAU).map(|r| (r.first, r.last)),
        Some((2, 3))
    );
    assert!(grid_run(&[None, None], PLATEAU).is_none());
    assert!(grid_run(&[], PLATEAU).is_none());
    // The grid: 0.05 ..= 1.00 by 0.01, exact literals.
    let g = grid();
    assert_eq!(g.len(), 96);
    assert_eq!((g[0], g[30], g[95]), (0.05, 0.35, 1.0));
    assert!(g.iter().all(|t| *t == floor_cent(f64::from(*t))));
    assert_eq!(floor_cent(0.35f32 as f64), 0.35);
    assert_eq!(floor_cent(0.3549), 0.35);
    assert_eq!(floor_cent(0.0599), 0.05);
}

fn random_breakpoints(seed: u64, n: usize) -> Breakpoints {
    use super::super::metrics::{SweepImage, SweepPred, SweepScope};
    let mut seed = seed;
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as f32 / (1u64 << 31) as f32
    };
    let mut img = SweepImage::default();
    let objects = n / 2;
    for _ in 0..objects {
        img.gt.push(("person".into(), false));
    }
    let mut tps = 0;
    for _ in 0..n {
        let c = 0.05 + rnd() * 0.95;
        // More confident detections are more often right.
        let tp = tps < objects && rnd() < c;
        tps += usize::from(tp);
        img.preds.push(SweepPred {
            confidence: c,
            after: f32::NEG_INFINITY,
            score: c,
            class: "person".into(),
            tp,
            small: false,
        });
    }
    Breakpoints::new(&[&img], SweepScope::All)
}

/// The pick equals brute force over the 0.01 grid (so it is at least the 0.05 grid's best),
/// is the middle of its plateau, at least 0.05, and its numbers are its own.
#[test]
fn exact_pick_matches_brute_force_on_the_grid() {
    for seed in 1..40u64 {
        let bp = random_breakpoints(seed, 30 + seed as usize * 3);
        for o in [
            Objective::F1,
            Objective::F2,
            Objective::F05,
            Objective::Precision(0.8),
            Objective::Precision(0.9),
            Objective::Recall(0.7),
            Objective::Recall(0.95),
        ] {
            let score = |t: f32| o.score(&bp.point_at(t));
            let brute = grid()
                .into_iter()
                .filter_map(score)
                .fold(None, |m: Option<f64>, v| Some(m.map_or(v, |m| m.max(v))));
            let coarse: Vec<ThresholdPoint> =
                SWEEP_THRESHOLDS.iter().map(|&t| bp.point_at(t)).collect();
            let g = pick(&coarse, o);
            let Some(p) = exact_pick(&bp, o) else {
                assert!(brute.is_none() && g.is_none(), "seed {seed} {o}");
                continue;
            };
            if !p.met {
                // No grid value meets the target.
                assert!(brute.is_none(), "seed {seed} {o}");
                assert!(p.note.as_deref().unwrap().contains("not reached"));
                continue;
            }
            let exact = p.exact_score.unwrap();
            assert!((exact - brute.unwrap()).abs() < 1e-12, "seed {seed} {o}");
            if let Some(g) = g.filter(|g| g.met) {
                assert!(
                    exact >= o.score(&g.point).unwrap() - 1e-12,
                    "seed {seed} {o}"
                );
            }
            assert!(p.threshold >= MIN_THRESHOLD);
            assert!(((p.threshold * 100.0).round() / 100.0 - p.threshold).abs() < 1e-6);
            assert_eq!(p.point, bp.point_at(p.threshold));
            let [lo, hi] = p.plateau.unwrap();
            assert!(lo <= hi && lo >= MIN_THRESHOLD && hi <= MAX_THRESHOLD);
            let run: Vec<f32> = grid()
                .into_iter()
                .filter(|&t| t >= lo - 1e-6 && t <= hi + 1e-6)
                .collect();
            for &t in &run {
                let v = score(t).unwrap();
                assert!(v >= exact - PLATEAU - 1e-9, "seed {seed} {o} t {t}");
            }
            assert_eq!(run.get((run.len() - 1) / 2).copied(), Some(p.threshold));
            // The pick itself is within PLATEAU of the best grid value and meets the target.
            assert!(score(p.threshold).unwrap() >= exact - PLATEAU - 1e-9);
            assert!(o.target_met(&p.point).unwrap_or(true));
        }
    }
}

/// A precision target met only between two 0.01 steps is unmet on the grid, so it is never
/// applied (BQ-07). Detections: FP .519, TP .515, FP .512: precision 0.5 holds only for
/// thresholds in (0.512, 0.515]; 0.51 keeps 1/3, 0.52 and above keep nothing.
#[test]
fn target_met_only_between_steps_is_not_applied() {
    use super::super::metrics::{SweepImage, SweepScope};
    let mut img = SweepImage::default();
    img.gt.push(("person".into(), false));
    for (c, tp) in [(0.519, false), (0.515, true), (0.512, false)] {
        img.preds.push(sp("person", c, tp));
    }
    let bp = Breakpoints::new(&[&img], SweepScope::All);
    let o = Objective::Precision(0.5);
    let p = exact_pick(&bp, o).unwrap();
    assert!(!p.met, "{p:?}");
    assert!(p.note.as_deref().unwrap().contains("not reached"), "{p:?}");
    // The most precise grid value: 0.05 ..= 0.51 all keep 1 of 3.
    assert_eq!(p.threshold, 0.51);
    assert_eq!(o.target_met(&bp.point_at(p.threshold)), Some(false));
    let mut advice = test_advice(0.5);
    advice.best = Some(p.clone());
    assert_eq!(advice.apply_value(), None);
    // The same pick when the target holds is applied.
    advice.best = Some(Pick { met: true, ..p });
    assert!(advice.apply_value().is_some());
}

#[test]
fn exact_pick_hand_computed() {
    use super::super::metrics::{SweepImage, SweepScope};
    // 4 objects; detections by confidence: TP .92, TP .81, FP .63, TP .47, FP .12.
    let mut img = SweepImage::default();
    for _ in 0..4 {
        img.gt.push(("person".into(), false));
    }
    for (c, tp) in [
        (0.92, true),
        (0.81, true),
        (0.63, false),
        (0.47, true),
        (0.12, false),
    ] {
        img.preds.push(sp("person", c, tp));
    }
    let bp = Breakpoints::new(&[&img], SweepScope::All);
    // F1 by kept set: {.92} 2/5=.4, {..81} 4/6=.667, {..63} 4/7=.571, {..47} 6/8=.75,
    // {..12} 6/9=.667. Best: keep down to .47, i.e. grid 0.13 ..= 0.47 (35 values).
    let p = exact_pick(&bp, Objective::F1).unwrap();
    assert_eq!(p.exact_threshold, Some(0.47));
    assert!((p.exact_score.unwrap() - 0.75).abs() < 1e-12);
    assert_eq!(p.plateau, Some([0.13, 0.47]));
    // The 18th of 35 values.
    assert_eq!(p.threshold, 0.3);
    assert!((p.point.f1.unwrap() - 0.75).abs() < 1e-12);
    // The 0.05 grid would say 0.15..0.45 (equal F1), tie -> 0.45.
    let coarse: Vec<ThresholdPoint> = SWEEP_THRESHOLDS.iter().map(|&t| bp.point_at(t)).collect();
    assert_eq!(pick(&coarse, Objective::F1).unwrap().threshold, 0.45);
    // Precision 1: highest recall is keeping {.92, .81} (R .5): 0.64 ..= 0.81 -> 0.72.
    let p = exact_pick(&bp, Objective::Precision(1.0)).unwrap();
    assert_eq!((p.threshold, p.point.recall), (0.72, Some(0.5)));
    // F0.5 (precision counts more): {.92, .81} 1.25*2/(1.25*2+.25*2) = .833 beats
    // {..47} 1.25*3/(3.75+.25+1)=.75.
    let p = exact_pick(&bp, Objective::F05).unwrap();
    assert_eq!(p.plateau, Some([0.64, 0.81]));
}

#[test]
fn device_apply_values_keep_the_apply_rule() {
    let base = test_advice(0.3);
    let pick = |t: f32, met: bool, tp: usize| {
        let mut p = base.best.clone().unwrap();
        p.threshold = t;
        p.met = met;
        p.point.counts.tp = tp;
        Some(p)
    };
    let mut a = base.clone();
    a.by_device = vec![
        DevicePick {
            device: "ort:coreml".into(),
            best: pick(0.3, true, 3),
        },
        DevicePick {
            device: "openvino:cpu".into(),
            best: pick(0.34, true, 3),
        },
        // Target not met: not applied.
        DevicePick {
            device: "openvino:gpu".into(),
            best: pick(0.5, false, 3),
        },
        // Finds nothing: not applied.
        DevicePick {
            device: "ort:cuda:0".into(),
            best: pick(0.6, true, 0),
        },
        DevicePick {
            device: "ort:cpu".into(),
            best: None,
        },
    ];
    assert_eq!(a.apply_value_on("ort:coreml"), Some(0.3));
    assert_eq!(a.apply_value_on("openvino:cpu"), Some(0.34));
    assert_eq!(
        a.apply_value_on("CPU"),
        Some(0.34),
        "same device, other spelling"
    );
    assert_eq!(a.apply_value_on("openvino:gpu"), None);
    assert_eq!(a.apply_value_on("openvino:gpu.0"), None);
    assert_eq!(a.apply_value_on("ort:cuda"), None);
    assert_eq!(a.apply_value_on("ort:cpu"), None);
    assert_eq!(a.apply_value_on("ort:directml"), None, "did not run");
    // The overall pick is independent of the device rows.
    assert_eq!(a.apply_value(), Some(0.3));
    a.by_device[1].best = pick(0.34, true, 3);
    a.by_device.push(DevicePick {
        device: "openvino:gpu.1".into(),
        best: pick(0.41, true, 2),
    });
    assert_eq!(a.apply_value_on("openvino:gpu.1"), Some(0.41));
}

/// One detection of the sweep tests.
/// QA-167: the unmet-target fallback is one rule for the exact grid and the stored grid:
/// equal precision goes to the higher recall, not the higher threshold, and a full tie to
/// the higher threshold.
#[test]
fn unmet_target_fallback_is_shared_by_both_picks() {
    use super::super::metrics::{SweepImage, SweepScope};
    // Four persons; detections fp .9, tp .8, fp .5, tp .4. Precision .5 at 0.51 ..= 0.80
    // (recall .25) and at or below 0.40 (recall .5); never 0.9.
    let img = SweepImage {
        gt: vec![("person".into(), false); 4],
        preds: vec![
            sp("person", 0.9, false),
            sp("person", 0.8, true),
            sp("person", 0.5, false),
            sp("person", 0.4, true),
        ],
        ..SweepImage::default()
    };
    let bp = Breakpoints::new(&[&img], SweepScope::All);
    let o = Objective::Precision(0.9);
    let exact = exact_pick(&bp, o).unwrap();
    assert!(!exact.met);
    assert_eq!(exact.threshold, 0.4);
    assert_eq!(exact.plateau, Some([0.4, 0.4]));
    let points: Vec<ThresholdPoint> = grid().into_iter().map(|t| bp.point_at(t)).collect();
    let stored = pick(&points, o).unwrap();
    assert_eq!((stored.threshold, stored.met), (0.4, false));
    assert_eq!(stored.note, exact.note);
    // Unsorted input: `pick` sorts before the fallback.
    let mut shuffled = points.clone();
    shuffled.reverse();
    assert_eq!(pick(&shuffled, o).unwrap().threshold, 0.4);
    // A full tie goes to the higher threshold.
    let c = vec![pt(0.3, 2, 2, 8), pt(0.5, 2, 2, 8), pt(0.7, 1, 2, 9)];
    assert_eq!(pick(&c, o).unwrap().threshold, 0.5);
    assert_eq!(fallback_point(&c, o).map(|p| p.threshold), Some(0.5));
    // An objective without a target has no fallback.
    assert!(fallback_point(&c, Objective::F1).is_none());
}

fn sp(class: &str, confidence: f32, tp: bool) -> super::super::metrics::SweepPred {
    super::super::metrics::SweepPred {
        confidence,
        after: f32::NEG_INFINITY,
        score: confidence,
        class: class.into(),
        tp,
        small: false,
    }
}

/// B3: the best kept set lies between two 0.01 steps ((0.302, 0.308]: no multiple of 0.01
/// inside). The pick is the best value of the 0.01 grid, never a rounded value outside the
/// optimum that scores worse.
#[test]
fn grid_pick_is_the_best_grid_value_when_the_optimum_is_between_steps() {
    use super::super::metrics::{SweepImage, SweepScope};
    // 2 objects; TP .9, TP .308, 5 FP at .302.
    let mut img = SweepImage {
        gt: vec![("person".into(), false), ("person".into(), false)],
        preds: vec![sp("person", 0.9, true), sp("person", 0.308, true)],
        ..SweepImage::default()
    };
    img.preds.extend((0..5).map(|_| sp("person", 0.302, false)));
    let bp = Breakpoints::new(&[&img], SweepScope::All);
    let p = exact_pick(&bp, Objective::F1).unwrap();
    let grid_best = (5..=100)
        .filter_map(|k| bp.point_at(k as f32 / 100.0).f1)
        .fold(f64::NEG_INFINITY, f64::max);
    // F1: 2/3 at 0.31 ..= 0.90 (TP .9 only), 4/9 at 0.30 and below.
    assert!((grid_best - 2.0 / 3.0).abs() < 1e-12);
    assert!(
        (p.point.f1.unwrap() - grid_best).abs() < 1e-12,
        "{} at {}",
        p.point.f1.unwrap(),
        p.threshold
    );
    // The 60 values 0.31 ..= 0.90 tie: the lower middle one.
    assert_eq!(p.threshold, 0.60);
    assert_eq!(p.plateau, Some([0.31, 0.90]));
}

/// F0.5 weighs precision four times as much as recall.
#[test]
fn f05_counts_precision_twice() {
    let o: Objective = "f05".parse().unwrap();
    assert_eq!("F0.5".parse::<Objective>().unwrap(), o);
    assert_eq!(o.to_string(), "f05");
    assert_eq!(serde_json::to_string(&o).unwrap(), "\"f05\"");
    assert_eq!(serde_json::from_str::<Objective>("\"f0.5\"").unwrap(), o);
    assert!(o.describe().contains("F0.5"), "{}", o.describe());
    let c = curve();
    for p in &c {
        assert_eq!(o.score(p), p.counts.f_beta(0.5), "{}", p.threshold);
    }
    // F0.5 by threshold: .3 -> 10/12.5 = .8, .4 -> 8.75/10.5 = .833, .5 -> 7.5/8.5 = .882.
    assert_eq!(pick(&c, o).unwrap().threshold, 0.5);
}

/// One image of the frame tests: its ground-truth labels and its (label, confidence)
/// predictions.
type FrameSpec<'a> = (&'a [&'a str], &'a [(&'a str, f32)]);

/// Images of the frame tests, classes person, car, dog, cat, every one annotated.
fn frame_images(spec: &[FrameSpec<'_>]) -> Vec<super::super::metrics::SweepImage> {
    use super::super::metrics::{EvalImage, GtBox, PredBox, SweepImage};
    let classes: Vec<String> = ["person", "car", "dog", "cat"].map(String::from).to_vec();
    spec.iter()
        .map(|(gt, preds)| {
            let e = EvalImage {
                gt: gt
                    .iter()
                    .enumerate()
                    .map(|(i, l)| GtBox {
                        label: l.to_string(),
                        bbox: [i as f32 * 200.0, 0.0, i as f32 * 200.0 + 100.0, 100.0],
                        ignore: false,
                        crowd: false,
                    })
                    .collect(),
                preds: preds
                    .iter()
                    .enumerate()
                    .map(|(i, (l, c))| PredBox {
                        label: l.to_string(),
                        confidence: *c,
                        bbox: [i as f32 * 200.0, 0.0, i as f32 * 200.0 + 100.0, 100.0],
                        window: None,
                    })
                    .collect(),
                ..Default::default()
            };
            SweepImage::of(&e).with_frames(&e, &classes)
        })
        .collect()
}

/// Youden and fpr:x use one sample per frame: frames with an object (.8, .5) and five
/// without, three of them with a stray car at .6. Pooled (frame, class) samples would count
/// 26 negatives (each frame once per class it lacks) and pick a low threshold that alerts
/// on 3 of the 5 empty frames.
#[test]
fn frame_objectives_use_one_sample_per_frame() {
    use super::super::metrics::{SweepImage, SweepScope};
    let imgs = frame_images(&[
        (&["person"], &[("person", 0.8)]),
        (&["person"], &[("person", 0.5)]),
        (&[], &[("car", 0.6)]),
        (&[], &[("car", 0.6)]),
        (&[], &[("car", 0.6)]),
        (&[], &[]),
        (&[], &[]),
    ]);
    let refs: Vec<&SweepImage> = imgs.iter().collect();
    let bp = Breakpoints::new(&refs, SweepScope::All);
    // J per frame: t <= .5: 1 - 3/5 = .4; (.6, .8]: .5 - 0 = .5 at 0.61 ..= 0.80.
    let y = exact_pick(&bp, Objective::Youden).unwrap();
    assert_eq!(y.threshold, 0.70, "{y:?}");
    // FPR <= .2: no stray car may alert: 0.61 ..= 0.80 (TPR .5).
    let f = exact_pick(&bp, Objective::Fpr(0.2)).unwrap();
    assert_eq!(f.threshold, 0.70, "{f:?}");
    // The rates beside the pick are per frame: 1 of 2 frames with an object, none of 5
    // without; the pooled (frame, class) rates the ROC chart uses have 26 negatives.
    let f = y.point.per_frame.unwrap();
    assert_eq!((f.tp, f.fp, f.positives, f.negatives), (1, 0, 2, 5));
    assert_eq!(y.point.frame.unwrap().negatives, 26);
    assert_eq!(y.point.alert_rates(), Some(&f));
    assert!(frame_rates(&y.point).contains("TPR 50.0% FPR 0.0%"));
    // Empty frames: 5, three alert at 0.60 and below.
    let fa = bp.point_at(0.6).false_alerts.unwrap();
    assert_eq!((fa.empty_frames, fa.alerts), (5, 3));
    assert_eq!(fa.per_100(), Some(60.0));
    // An old point (pooled `frame` only) still scores the frame objectives.
    let old = ThresholdPoint {
        per_frame: None,
        ..y.point
    };
    assert_eq!(
        Objective::Youden.score(&old),
        old.frame.as_ref().and_then(FrameRates::youden)
    );
}

/// recall_at_fa:N: the highest box recall with at most N false alerts per 100 empty
/// frames. Empty frames: no object of a scored class (an ignore region alone keeps a
/// frame empty; a detection inside it is no alert).
#[test]
fn recall_at_false_alerts_per_100_empty_frames() {
    use super::super::metrics::{EvalImage, GtBox, PredBox, SweepImage, SweepScope};
    let mut imgs = frame_images(&[
        (&["person"], &[("person", 0.9)]),
        (&["person"], &[("person", 0.4)]),
        (&[], &[("car", 0.6)]),
        (&[], &[("person", 0.3)]),
        (&[], &[]),
    ]);
    let region = [0.0, 0.0, 100.0, 100.0];
    let e = EvalImage {
        gt: vec![GtBox {
            label: "person".into(),
            bbox: region,
            ignore: true,
            crowd: false,
        }],
        preds: vec![PredBox {
            label: "person".into(),
            confidence: 0.8,
            bbox: [1.0, 1.0, 100.0, 100.0],
            window: None,
        }],
        ..Default::default()
    };
    let classes: Vec<String> = ["person", "car", "dog", "cat"].map(String::from).to_vec();
    imgs.push(SweepImage::of(&e).with_frames(&e, &classes));
    let refs: Vec<&SweepImage> = imgs.iter().collect();
    let bp = Breakpoints::new(&refs, SweepScope::All);
    // 4 empty frames. <= 25 per 100: one may alert; recall 1 needs t <= .4, where only
    // the car (.6) alerts above .3: 0.31 ..= 0.40.
    let o: Objective = "recall_at_fa:25".parse().unwrap();
    assert_eq!(o.to_string(), "recall_at_fa:25");
    let p = exact_pick(&bp, o).unwrap();
    assert!(p.met);
    assert_eq!(p.threshold, 0.35, "{p:?}");
    assert_eq!(p.point.recall, Some(1.0));
    // <= 10 per 100: none may alert: 0.61 ..= 0.90 (recall .5).
    let p = exact_pick(&bp, "recall_at_fa:10".parse().unwrap()).unwrap();
    assert_eq!((p.threshold, p.point.recall), (0.75, Some(0.5)));
    for bad in [
        "recall_at_fa:0",
        "recall_at_fa:101",
        "recall_at_fa:x",
        "recall_at_fa:",
    ] {
        assert!(bad.parse::<Objective>().is_err(), "{bad}");
    }
    let p = exact_pick(&bp, o).unwrap();
    assert_eq!(
        p.point.false_alerts,
        Some(super::super::metrics::FalseAlerts {
            empty_frames: 4,
            alerts: 1
        })
    );
    assert_eq!(
        o.describe(),
        "recall at \u{2264} 25 false alerts per 100 empty frames"
    );
    assert!(o.is_alerts() && !o.is_frame());
    assert_eq!(serde_json::to_string(&o).unwrap(), "\"recall_at_fa:25\"");
    assert_eq!(
        "recall_at_fa:2.5".parse::<Objective>().unwrap(),
        Objective::RecallAtFa(2.5)
    );
    // Unreachable (a detection at confidence 1 on an empty frame): the fewest false
    // alerts (1 of 5 from 0.61 up), then the highest recall (.5 up to 0.90), unmet.
    let mut loud = imgs.clone();
    loud.push(frame_images(&[(&[], &[("car", 1.0)])]).remove(0));
    let refs: Vec<&SweepImage> = loud.iter().collect();
    let bp = Breakpoints::new(&refs, SweepScope::All);
    let p = exact_pick(&bp, "recall_at_fa:10".parse().unwrap()).unwrap();
    assert!(!p.met);
    assert_eq!((p.threshold, p.point.recall), (0.9, Some(0.5)));
    assert!(p.note.as_deref().unwrap().contains("not reached"), "{p:?}");
    // No empty frame: undefined.
    let busy: Vec<&SweepImage> = imgs.iter().take(2).collect();
    assert!(exact_pick(&Breakpoints::new(&busy, SweepScope::All), o).is_none());
}

/// B10: a pick fitted on pseudo ground truth (another model's detections) is never
/// written into the config.
#[test]
fn picks_fitted_on_pseudo_labels_are_not_applied() {
    let mut a = test_advice(0.3);
    assert_eq!(a.apply_value(), Some(0.3));
    assert_eq!(a.not_on_labels(), None);
    a.relative = true;
    assert_eq!(a.apply_value(), None);
    assert_eq!(a.not_on_labels(), Some(NOT_ON_LABELS));
    // A device row's pick from a curve of pseudo ground truth.
    let curve = |relative: bool| Curve {
        key: "overall".into(),
        images: 2,
        gt: 5,
        relative,
        points: a.curve.clone(),
        configured: a.configured,
        picks: vec![a.best.clone().unwrap()],
        exact: vec![],
        roc_auc: None,
    };
    let real = curve(false).best(Objective::F1).unwrap();
    let pseudo = curve(true).best(Objective::F1).unwrap();
    assert!(!real.relative && pseudo.relative);
    let mut b = test_advice(0.3);
    b.by_device = vec![
        DevicePick {
            device: "openvino:cpu".into(),
            best: Some(real),
        },
        DevicePick {
            device: "ort:coreml".into(),
            best: Some(pseudo.clone()),
        },
    ];
    assert_eq!(b.apply_value_on("openvino:cpu"), Some(0.3));
    assert_eq!(b.apply_value_on("ort:coreml"), None);
    b.best = Some(pseudo);
    assert_eq!(b.apply_value(), None);
    assert_eq!(b.not_on_labels(), Some(NOT_ON_LABELS));
}
