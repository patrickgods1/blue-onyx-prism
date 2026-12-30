//! Tests of the rank-only metrics with weights ([`super`]): unit weights equal the plain
//! evaluation, the weighted AUC equals brute force.

use super::*;
use crate::benchmark::metrics::evaluate;

/// QA-188: a NaN score ends (each NaN its own group); ties keep half credit, -0.0 and 0.0
/// still tie (no `total_cmp` grouping).
#[test]
fn auc_with_nan_scores_terminates() {
    let data = |samples: Vec<(f32, bool, u32)>| {
        let mut samples = samples;
        samples.sort_by(|a, b| a.0.total_cmp(&b.0));
        AucData { samples }
    };
    let nan = data(vec![
        (0.9, true, 0),
        (f32::NAN, true, 0),
        (0.2, false, 0),
        (f32::NAN, false, 0),
    ]);
    // Sorted: 0.2 neg, 0.9 pos, NaN pos, NaN neg (one group each). Pairs (pos, neg) where
    // the positive ranks above: (0.9, 0.2), (NaN+, 0.2); 2 of 4.
    assert_eq!(nan.auc(None), Some(0.5));
    // Ties: half credit, -0.0 and 0.0 one group.
    let tie = data(vec![(0.0, true, 0), (-0.0, false, 0)]);
    assert_eq!(tie.auc(None), Some(0.5));
    let ranked = data(vec![(0.8, true, 0), (0.3, false, 0), (0.3, true, 1)]);
    // (0.8 > 0.3) = 1, (0.3 = 0.3) = 0.5: 1.5 of 2.
    assert_eq!(ranked.auc(None), Some(0.75));
    // Group weights: group 1 left out.
    assert_eq!(ranked.auc(Some(&[1, 0])), Some(1.0));
}

fn gt(label: &str, x: f32, ignore: bool) -> GtBox {
    GtBox {
        label: label.into(),
        bbox: [x, 0.0, x + 50.0, 50.0],
        ignore,
        crowd: false,
    }
}

fn p(label: &str, c: f32, x: f32) -> PredBox {
    PredBox {
        label: label.into(),
        confidence: c,
        bbox: [x, 0.0, x + 50.0, 50.0],
        window: None,
    }
}

fn images() -> Vec<EvalImage> {
    let mut out = Vec::new();
    for i in 0..30 {
        let f = i as f32;
        let mut gts = vec![gt("person", 0.0, false)];
        if i % 3 == 0 {
            gts.push(gt("car", 100.0, false));
        }
        if i % 7 == 0 {
            gts.push(gt("person", 300.0, true));
        }
        let mut preds = vec![p("person", 0.3 + (f * 0.37) % 0.6, 2.0 * (i % 4) as f32)];
        if i % 2 == 0 {
            preds.push(p(
                "car",
                0.2 + (f * 0.11) % 0.7,
                100.0 + (i % 5) as f32 * 6.0,
            ));
        }
        if i % 5 == 0 {
            preds.push(p("person", 0.5, 600.0));
        }
        out.push(EvalImage {
            gt: gts,
            preds,
            annotated: None,
        });
    }
    out
}

#[test]
fn unit_weights_equal_evaluate() {
    let imgs = images();
    let classes = vec!["person".to_string(), "car".to_string()];
    let groups = Groups::new((0..imgs.len()).map(|i| ["a", "b", "c", "d"][i % 4]));
    let d = ApData::new(&imgs, &groups, &classes, true);
    let s = evaluate(&imgs, &classes, 0.5);
    let close = |a: Option<f64>, b: Option<f64>| match (a, b) {
        (Some(a), Some(b)) => (a - b).abs() < 1e-12,
        (a, b) => a == b,
    };
    assert!(
        close(d.ap50(None), s.ap50),
        "{:?} {:?}",
        d.ap50(None),
        s.ap50
    );
    assert!(close(d.ap50_95(None), s.ap50_95));
    // Weights of 1 are no weights.
    let ones = vec![1u32; groups.len()];
    assert_eq!(d.ap50(Some(&ones)), d.ap50(None));
    // A group drawn twice equals its images duplicated.
    let mut w = vec![1u32; groups.len()];
    w[1] = 2;
    w[3] = 0;
    let dup: Vec<EvalImage> = imgs
        .iter()
        .enumerate()
        .flat_map(|(i, e)| {
            let n = w[groups.of_image[i]];
            std::iter::repeat_n(e.clone(), n as usize)
        })
        .collect();
    let s2 = evaluate(&dup, &classes, 0.5);
    assert!(
        close(d.ap50(Some(&w)), s2.ap50),
        "{:?} {:?}",
        d.ap50(Some(&w)),
        s2.ap50
    );
}

#[test]
fn weighted_auc_equals_brute_force() {
    let imgs = images();
    let classes = vec!["person".to_string(), "car".to_string()];
    let mut sweep: Vec<SweepImage> = imgs
        .iter()
        .map(|e| SweepImage::of(e).with_frames(e, &classes))
        .collect();
    // Some frames without objects.
    for (i, e) in imgs.iter().enumerate().take(8) {
        let empty = EvalImage {
            gt: vec![],
            preds: e
                .preds
                .iter()
                .map(|p| PredBox {
                    confidence: p.confidence * 0.8,
                    ..p.clone()
                })
                .take(i % 3)
                .collect(),
            annotated: None,
        };
        sweep.push(SweepImage::of(&empty).with_frames(&empty, &classes));
    }
    let groups = Groups::new((0..sweep.len()).map(|i| ["a", "b", "c"][i % 3]));
    let d = AucData::new(&sweep, &groups);
    let w = [2u32, 0, 1];
    let samples: Vec<(f32, bool, f64)> = sweep
        .iter()
        .zip(&groups.of_image)
        .filter_map(|(s, &g)| {
            let a = s.alert_sample(SweepScope::All)?;
            (a.positive || !a.ignore_only).then(|| (a.score, a.positive, f64::from(w[g])))
        })
        .collect();
    let (mut num, mut pw, mut nw) = (0.0, 0.0, 0.0);
    for &(s, pos, wp) in &samples {
        if pos {
            pw += wp;
            for &(t, neg_pos, wn) in &samples {
                if !neg_pos {
                    num += wp
                        * wn
                        * if s > t {
                            1.0
                        } else if s == t {
                            0.5
                        } else {
                            0.0
                        };
                }
            }
        } else {
            nw += wp;
        }
    }
    let want = num / (pw * nw);
    assert!((d.auc(Some(&w)).unwrap() - want).abs() < 1e-12);
    assert!(d.auc(None).is_some());
    assert_eq!(AucData::default().auc(None), None);
}

/// A box of a night frame at a fixed threshold is returned at every threshold
/// ([`Window::ALWAYS`]): its frame still ranks by the box's own confidence, as in the run's own ROC
/// AUC ([`crate::benchmark::roc`]), not above every day frame.
#[test]
fn a_box_returned_at_every_threshold_ranks_by_its_own_confidence() {
    use crate::benchmark::metrics::Window;
    use crate::benchmark::roc::auc;
    let night = |c: f32| PredBox {
        window: Some(Window::ALWAYS),
        ..p("person", c, 300.0)
    };
    let frame = |gt: Vec<GtBox>, preds: Vec<PredBox>| EvalImage {
        gt,
        preds,
        annotated: None,
    };
    let person = || vec![gt("person", 0.0, false)];
    let imgs = [
        frame(vec![], vec![night(0.3)]),
        frame(person(), vec![p("person", 0.9, 0.0)]),
        // On a stretch of its own (overlap rules): the box's confidence too, not the stretch's end.
        frame(
            person(),
            vec![PredBox {
                window: Some(Window::from([0.05, 0.2])),
                ..p("person", 0.6, 0.0)
            }],
        ),
        frame(vec![], vec![night(0.7)]),
    ];
    let classes = vec!["person".to_string()];
    let sweep: Vec<SweepImage> = imgs
        .iter()
        .map(|e| SweepImage::of(e).with_frames(e, &classes))
        .collect();
    let two = AucData::new(&sweep[..2], &Groups::new(["a", "b"]));
    assert_eq!(two.auc(None), Some(1.0));
    // 0.9 is above 0.3 and 0.7, 0.6 only above 0.3: 3 of 4 pairs. The run's own samples agree.
    let all = AucData::new(&sweep, &Groups::new(["a", "b", "c", "d"]));
    assert_eq!(all.auc(None), Some(0.75));
    let own: Vec<(f32, bool)> = sweep
        .iter()
        .flat_map(|s| &s.frames)
        .map(|f| (f.score, f.positive))
        .collect();
    assert_eq!(auc(&own), Some(0.75));
}

/// S5: an As served box returned on two separate threshold stretches is stored once per
/// stretch; AP counts it once (the copy is not a second, unmatched detection).
#[test]
fn a_box_stored_per_stretch_counts_once_in_ap() {
    use crate::benchmark::metrics::Window;
    let windowed = |w: [f32; 2]| PredBox {
        window: Some(Window::from(w)),
        ..p("person", 0.8, 100.0)
    };
    // Three persons found at 0.9, 0.8 (stored once per stretch) and 0.7: a copy counted as a
    // false positive before the 0.7 find would lower its precision.
    let imgs = vec![EvalImage {
        gt: vec![
            gt("person", 0.0, false),
            gt("person", 100.0, false),
            gt("person", 200.0, false),
        ],
        preds: vec![
            p("person", 0.9, 0.0),
            windowed([f32::NEG_INFINITY, 0.3]),
            windowed([0.5, 0.8]),
            p("person", 0.7, 200.0),
        ],
        annotated: None,
    }];
    let classes = vec!["person".to_string()];
    let groups = Groups::new(["a"]);
    let d = ApData::new(&imgs, &groups, &classes, false);
    assert_eq!(d.ap50(None), Some(1.0));
    assert_eq!(evaluate(&imgs, &classes, 0.5).ap50, Some(1.0));
}
