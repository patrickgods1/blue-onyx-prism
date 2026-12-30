//! Tests of the frame ROC ([`super`]): the AUC against brute force, which frames count, the
//! averages and the rates.

use super::super::metrics::{GtBox, PredBox};
use super::*;

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut seed = seed;
    move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as f32 / (1u64 << 31) as f32
    }
}

/// Brute force over every (positive, negative) pair.
fn brute(s: &[(f32, bool)]) -> Option<f64> {
    let (mut num, mut den) = (0.0, 0.0);
    for a in s.iter().filter(|x| x.1) {
        for b in s.iter().filter(|x| !x.1) {
            den += 1.0;
            num += if a.0 > b.0 {
                1.0
            } else if a.0 == b.0 {
                0.5
            } else {
                0.0
            };
        }
    }
    (den > 0.0).then(|| num / den)
}

#[test]
fn auc_with_nan_scores_terminates() {
    let a = auc(&[
        (f32::NAN, true),
        (f32::NAN, false),
        (0.5, true),
        (0.1, false),
    ]);
    assert!(a.is_some_and(|v| (0.0..=1.0).contains(&v)), "{a:?}");
}

#[test]
fn mann_whitney_equals_brute_force_and_trapezoid_with_ties() {
    for seed in 1..60u64 {
        let mut r = rng(seed);
        let n = 5 + (r() * 80.0) as usize;
        // Coarse scores (many ties), some zeros (no prediction).
        let s: Vec<(f32, bool)> = (0..n)
            .map(|_| {
                let pos = r() < 0.4;
                let raw = if r() < 0.2 {
                    0.0
                } else {
                    ((r() + if pos { 0.3 } else { 0.0 }).min(1.0) * 12.0).round() / 12.0
                };
                (raw, pos)
            })
            .collect();
        let a = auc(&s);
        let b = brute(&s);
        assert_eq!(a.is_some(), b.is_some(), "seed {seed}");
        if let (Some(a), Some(b)) = (a, b) {
            assert!((a - b).abs() < 1e-12, "seed {seed}: {a} vs {b}");
            let samples: Vec<FrameSample> = s
                .iter()
                .map(|&(score, positive)| FrameSample {
                    class: "person".into(),
                    positive,
                    score,
                    spans: None,
                })
                .collect();
            let fs = FrameSteps::new(&samples).unwrap();
            assert!(
                (fs.trapezoid_auc().unwrap() - a).abs() < 1e-12,
                "seed {seed}"
            );
            let c = fs.curve(1000);
            assert_eq!((c.last().unwrap().tpr, c.last().unwrap().fpr), (1.0, 1.0));
        }
    }
}

#[test]
fn separability_extremes_and_undefined() {
    let perfect = [(0.9, true), (0.8, true), (0.3, false), (0.0, false)];
    assert_eq!(auc(&perfect), Some(1.0));
    let inverse = [(0.1, true), (0.0, true), (0.7, false), (0.6, false)];
    assert_eq!(auc(&inverse), Some(0.0));
    // All tied: 0.5.
    assert_eq!(auc(&[(0.5, true), (0.5, false), (0.5, false)]), Some(0.5));
    // Random scores independent of the label: ~0.5.
    let mut r = rng(99);
    let s: Vec<(f32, bool)> = (0..4000).map(|_| (r(), r() < 0.5)).collect();
    assert!((auc(&s).unwrap() - 0.5).abs() < 0.03);
    // No positives / no negatives / nothing.
    assert_eq!(auc(&[(0.5, false), (0.2, false)]), None);
    assert_eq!(auc(&[(0.5, true)]), None);
    assert_eq!(auc(&[]), None);
    // 2 positives, 2 negatives, one tie: (1 + 1 + 0.5 + 1) / 4.
    let s = [(0.9, true), (0.5, true), (0.5, false), (0.2, false)];
    assert!((auc(&s).unwrap() - 0.875).abs() < 1e-12);
}

fn gt(label: &str, ignore: bool) -> GtBox {
    GtBox {
        label: label.into(),
        bbox: [0.0, 0.0, 10.0, 10.0],
        ignore,
        crowd: false,
    }
}

fn pred(label: &str, c: f32) -> PredBox {
    PredBox {
        label: label.into(),
        confidence: c,
        bbox: [0.0, 0.0, 10.0, 10.0],
        window: None,
    }
}

#[test]
fn frame_samples_positive_negative_excluded() {
    let classes: Vec<String> = vec!["person".into(), "vehicle".into(), "dog".into()];
    let img = EvalImage {
        gt: vec![gt("person", false), gt("person", true), gt("vehicle", true)],
        preds: vec![
            pred("person", 0.3),
            pred("person", 0.8),
            pred("vehicle", 0.6),
        ],
        annotated: None,
    };
    let s = frame_samples(&img, &classes);
    // vehicle: only an ignore region -> excluded; dog: negative without prediction -> 0.
    assert_eq!(
        s,
        [
            FrameSample {
                class: "person".into(),
                positive: true,
                score: 0.8,
                spans: None,
            },
            FrameSample {
                class: "dog".into(),
                positive: false,
                score: 0.0,
                spans: None,
            },
        ]
    );
    // A class not annotated in the dataset is not passed in: no sample.
    assert_eq!(frame_samples(&img, &["person".to_string()]).len(), 1);
}

#[test]
fn frame_roc_macro_micro_and_rates() {
    let mk = |class: &str, positive: bool, score: f32| FrameSample {
        class: class.into(),
        positive,
        score,
        spans: None,
    };
    let samples = vec![
        mk("person", true, 0.9),
        mk("person", false, 0.4),
        mk("person", true, 0.6),
        mk("person", false, 0.0),
        mk("vehicle", true, 0.3),
        mk("vehicle", false, 0.5),
        // No negatives for dog: undefined, left out of the macro mean.
        mk("dog", true, 0.7),
    ];
    let classes: Vec<String> = vec!["person".into(), "vehicle".into(), "dog".into()];
    let r = FrameRoc::of(&samples, &classes, 50);
    assert_eq!(r.class_auc("person"), Some(1.0));
    assert_eq!(r.class_auc("vehicle"), Some(0.0));
    assert_eq!(r.class_auc("dog"), None);
    assert_eq!(r.auc, Some(0.5));
    let pooled: Vec<(f32, bool)> = samples.iter().map(|s| (s.score, s.positive)).collect();
    assert_eq!(r.micro_auc, auc(&pooled));
    assert_eq!((r.positives, r.negatives), (4, 3));
    assert!(!r.curve.is_empty());
    let fs = FrameSteps::new(&samples).unwrap();
    // At 0.5: positives .9 .6 .7 alert (3 of 4), negatives .5 (1 of 3).
    let at = fs.rates_at(0.5);
    assert_eq!((at.tp, at.fp), (3, 1));
    assert!((at.youden().unwrap() - (0.75 - 1.0 / 3.0)).abs() < 1e-12);
    // Above everything nothing alerts; 0.05 leaves out the score-0 negative.
    assert_eq!(fs.rates_at(0.95).fpr, Some(0.0));
    assert_eq!(fs.rates_at(0.05).fp, 2);
    // Thinning keeps the ends.
    let c = fs.curve(3);
    assert_eq!(c.len(), 3);
    assert_eq!((c[2].tpr, c[2].fpr), (1.0, 1.0));
    // Every class under 20 positive frames: all defined classes, said so.
    let b = r.auc_basis.as_ref().unwrap();
    assert!(b.fell_back);
    assert_eq!(b.classes, ["person", "vehicle"]);
    assert_eq!(r.auc_all, r.auc);
}

/// The macro AUC averages the classes with at least `MIN_CLASS_GT` positive frames, like AP.
#[test]
fn macro_auc_averages_supported_classes() {
    let mk = |class: &str, positive: bool, score: f32| FrameSample {
        class: class.into(),
        positive,
        score,
        spans: None,
    };
    let mut samples = Vec::new();
    // person: 25 positive frames above 10 negatives: AUC 1.
    samples.extend((0..25).map(|_| mk("person", true, 0.9)));
    samples.extend((0..10).map(|_| mk("person", false, 0.1)));
    // dog: 2 positive frames below its negatives: AUC 0, too few to count.
    samples.extend((0..2).map(|_| mk("dog", true, 0.1)));
    samples.extend((0..10).map(|_| mk("dog", false, 0.5)));
    let classes: Vec<String> = vec!["person".into(), "dog".into()];
    let r = FrameRoc::of(&samples, &classes, 0);
    assert_eq!(r.class_auc("dog"), Some(0.0));
    assert_eq!(r.auc, Some(1.0));
    assert_eq!(r.auc_all, Some(0.5));
    let b = r.auc_basis.as_ref().unwrap();
    assert_eq!(
        (b.classes.clone(), b.fell_back),
        (vec!["person".to_string()], false)
    );
    // Nothing defined: neither.
    let none = FrameRoc::of(&samples[..25], &classes, 0);
    assert_eq!((none.auc, none.auc_basis), (None, None));
    // Old results load without them.
    let old: FrameRoc = serde_json::from_str(
        r#"{"auc":0.7,"micro_auc":0.8,"positives":3,"negatives":4,"per_class":[]}"#,
    )
    .unwrap();
    assert_eq!(
        (old.auc, old.auc_basis, old.auc_all),
        (Some(0.7), None, None)
    );
}
