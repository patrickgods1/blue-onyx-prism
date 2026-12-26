//! Tests of the counts per image ([`super`]): their sums equal the sweep at every grid value, and
//! an empty tally has no rates.

use super::*;
use crate::benchmark::metrics::{Breakpoints, EvalImage, GtBox, PredBox, Window};

fn gt(label: &str, b: [f32; 4], ignore: bool) -> GtBox {
    GtBox {
        label: label.into(),
        bbox: b,
        ignore,
        crowd: false,
    }
}

fn p(label: &str, c: f32, b: [f32; 4]) -> PredBox {
    PredBox {
        label: label.into(),
        confidence: c,
        bbox: b,
        window: None,
    }
}

const A: [f32; 4] = [0.0, 0.0, 100.0, 100.0];
const B: [f32; 4] = [200.0, 200.0, 300.0, 300.0];
const C: [f32; 4] = [400.0, 0.0, 500.0, 100.0];

pub(crate) fn sample_images() -> Vec<EvalImage> {
    let classes = Some(vec!["person".to_string(), "car".to_string()]);
    vec![
        // Two objects, one found at 0.9, a false positive at 0.4.
        EvalImage {
            gt: vec![gt("person", A, false), gt("car", B, false)],
            preds: vec![p("person", 0.9, A), p("car", 0.4, C), p("car", 0.07, B)],
            annotated: classes.clone(),
        },
        // Empty frame with a false alert at 0.62.
        EvalImage {
            gt: vec![],
            preds: vec![p("person", 0.62, A), p("person", 0.2, B)],
            annotated: classes.clone(),
        },
        // Ignore-only frame: an empty frame, but not a negative one.
        EvalImage {
            gt: vec![gt("person", A, true)],
            preds: vec![p("person", 0.8, A), p("car", 0.3, C)],
            annotated: classes.clone(),
        },
        // Windowed (served) predictions: returned only on (0.3, 0.7].
        EvalImage {
            gt: vec![gt("person", A, false)],
            preds: vec![PredBox {
                window: Some(Window {
                    after: 0.3,
                    until: 0.7,
                }),
                ..p("person", 0.7, A)
            }],
            annotated: classes,
        },
        // A frame of a set that labels only cars: person boxes are no frames of it.
        EvalImage {
            gt: vec![gt("car", B, false)],
            preds: vec![p("car", 0.55, B)],
            annotated: Some(vec!["car".to_string()]),
        },
    ]
}

#[test]
fn grid_sums_equal_the_sweep_at_every_grid_value() {
    let classes = ["person".to_string(), "car".to_string()];
    let imgs: Vec<SweepImage> = sample_images()
        .iter()
        .map(|e| {
            let fc: Vec<String> = classes.iter().filter(|c| e.annotates(c)).cloned().collect();
            SweepImage::of(e).with_frames(e, &fc)
        })
        .collect();
    let t = tallies(&imgs);
    let refs: Vec<&SweepImage> = imgs.iter().collect();
    let bp = Breakpoints::new(&refs, SweepScope::All);
    let g = grid();
    let sums = sum_all(&t, g.len());
    for (k, &thr) in g.iter().enumerate() {
        let want = bp.point_at(thr);
        let a = sums[k];
        assert_eq!(a.counts(), want.counts, "counts at {thr}");
        let f = want.per_frame.unwrap();
        assert_eq!(
            (a.pos + a.neg, a.pos_alerts + a.neg_alerts),
            (f.positives + f.negatives, f.tp + f.fp),
            "frames at {thr}"
        );
        assert_eq!((a.pos, a.pos_alerts), (f.positives, f.tp), "{thr}");
        assert_eq!((a.neg, a.neg_alerts), (f.negatives, f.fp), "{thr}");
        let fa = want.false_alerts.unwrap();
        assert_eq!(
            (a.empty, a.empty_alerts),
            (fa.empty_frames, fa.alerts),
            "{thr}"
        );
    }
    // Hand-checked at 0.5: found are the 0.9 person, the windowed person and the 0.55 car
    // (the 0.07 car is below), missed the first car; the 0.62 person on the empty frame is
    // the false positive and its false alert; the 0.8 person lies in the ignore region.
    let k = g.iter().position(|&x| x == 0.5).unwrap();
    let a = sums[k];
    assert_eq!((a.tp, a.fp, a.fn_), (3, 1, 1));
    assert_eq!((a.empty, a.empty_alerts), (2, 1));
    assert_eq!(a.fa100(), Some(50.0));
    let k = g.iter().position(|&x| x == 0.75).unwrap();
    assert_eq!(sums[k].tp, 1, "the served box is gone above its window");
}

#[test]
fn rates_of_an_empty_tally_are_none() {
    let a = At::default();
    assert_eq!(
        (a.precision(), a.recall(), a.fa100(), a.tpr(), a.fpr()),
        (None, None, None, None, None)
    );
    assert_eq!(a.f_beta(1.0), None);
    let a = At {
        fn_: 3,
        ..At::default()
    };
    assert_eq!(a.f_beta(2.0), Some(0.0));
}
