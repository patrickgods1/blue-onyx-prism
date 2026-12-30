//! Tests of the letter grades ([`super`]): the speed and accuracy limits, the metric, the weighting
//! and the order.

use super::*;

/// BQ-12: non-finite inputs are sanitized and an old `p50_ms: null` file still loads.
#[test]
fn non_finite_grade_inputs_are_sanitized() {
    let w = Weights::default();
    let g = Grades::new(Some(f64::NAN), f64::INFINITY, w, false);
    assert_eq!(g.accuracy_score, None);
    assert_eq!(g.accuracy, None);
    assert_eq!(g.p50_ms, f64::MAX);
    assert_eq!(g.speed, Grade::F);
    let back: Grades = serde_json::from_str(&serde_json::to_string(&g).unwrap()).unwrap();
    assert_eq!(back, g);
    let ok = Grades::new(Some(0.8), 30.0, w, false);
    let mut v = serde_json::to_value(ok).unwrap();
    v["p50_ms"] = serde_json::Value::Null;
    let loaded: Grades = serde_json::from_value(v).unwrap();
    assert_eq!(loaded.p50_ms, f64::MAX);
    assert_eq!(loaded.accuracy_score, Some(0.8));
}

#[test]
fn speed_thresholds() {
    assert_eq!(Grade::speed(0.0), Grade::A);
    assert_eq!(Grade::speed(49.9), Grade::A);
    assert_eq!(Grade::speed(50.0), Grade::B);
    assert_eq!(Grade::speed(99.0), Grade::B);
    assert_eq!(Grade::speed(150.0), Grade::C);
    assert_eq!(Grade::speed(399.0), Grade::D);
    assert_eq!(Grade::speed(400.0), Grade::F);
}

#[test]
fn accuracy_thresholds() {
    assert_eq!(Grade::accuracy_for(AccuracyMetric::Ap50, 0.95), Grade::A);
    assert_eq!(Grade::accuracy_for(AccuracyMetric::Ap50, 0.70), Grade::A);
    assert_eq!(Grade::accuracy_for(AccuracyMetric::Ap50, 0.69), Grade::B);
    assert_eq!(Grade::accuracy_for(AccuracyMetric::Ap50, 0.55), Grade::C);
    assert_eq!(Grade::accuracy_for(AccuracyMetric::Ap50, 0.40), Grade::D);
    assert_eq!(Grade::accuracy_for(AccuracyMetric::Ap50, 0.1), Grade::F);
    assert!((accuracy_score(0.8, Some(0.3)) - 0.70).abs() < 1e-12);
    assert_eq!(accuracy_score(0.8, None), 0.8);
}

#[test]
fn roc_auc_thresholds_and_metric_parsing() {
    use AccuracyMetric::RocAuc;
    assert_eq!(Grade::accuracy_for(RocAuc, 0.95), Grade::A);
    assert_eq!(Grade::accuracy_for(RocAuc, 0.949), Grade::B);
    assert_eq!(Grade::accuracy_for(RocAuc, 0.90), Grade::B);
    assert_eq!(Grade::accuracy_for(RocAuc, 0.85), Grade::C);
    assert_eq!(Grade::accuracy_for(RocAuc, 0.70), Grade::D);
    assert_eq!(Grade::accuracy_for(RocAuc, 0.5), Grade::F);
    // The same score grades differently per metric: 0.75 is an A for AP50, a D for AUC.
    assert_eq!(Grade::accuracy_for(AccuracyMetric::Ap50, 0.75), Grade::A);
    assert_eq!(Grade::accuracy_for(RocAuc, 0.75), Grade::D);
    let g = Grades::with_metric(RocAuc, Some(0.93), 30.0, Weights::default(), false);
    assert_eq!((g.accuracy, g.metric), (Some(Grade::B), RocAuc));
    assert_eq!(
        Grades::new(Some(0.5), 1.0, Weights::default(), false).metric,
        AccuracyMetric::Ap50
    );
    for (s, m) in [
        ("ap50", AccuracyMetric::Ap50),
        ("AP50", AccuracyMetric::Ap50),
        ("roc_auc", RocAuc),
        ("ROC-AUC", RocAuc),
        ("auc", RocAuc),
    ] {
        assert_eq!(s.parse::<AccuracyMetric>().unwrap(), m, "{s}");
    }
    assert!("f1".parse::<AccuracyMetric>().is_err());
    assert_eq!(serde_json::to_string(&RocAuc).unwrap(), "\"roc_auc\"");
    let m: AccuracyMetric = serde_json::from_str("\"ap50\"").unwrap();
    assert_eq!(m, AccuracyMetric::Ap50);
    // Grades of older versions (no metric) are AP50.
    let mut v = serde_json::to_value(g).unwrap();
    v.as_object_mut().unwrap().remove("metric");
    let old: Grades = serde_json::from_value(v).unwrap();
    assert_eq!(old.metric, AccuracyMetric::Ap50);
}

#[test]
fn overall_weighting() {
    let w = Weights::default();
    assert!((w.accuracy_share() - 0.6).abs() < 1e-12);
    // A accuracy (4), C speed (2): 0.6*4 + 0.4*2 = 3.2 -> B.
    let g = Grades::new(Some(0.75), 150.0, w, false);
    assert_eq!((g.accuracy, g.speed), (Some(Grade::A), Grade::C));
    assert!((g.overall_points - 3.2).abs() < 1e-12);
    assert_eq!(g.overall, Grade::B);
    // Speed only.
    let g = Grades::new(None, 30.0, w, false);
    assert_eq!((g.overall, g.overall_points), (Grade::A, 4.0));
    // Accuracy-only weighting.
    let g = Grades::new(
        Some(0.75),
        1000.0,
        Weights {
            accuracy: 1.0,
            speed: 0.0,
        },
        false,
    );
    assert_eq!(g.overall, Grade::A);
    // Degenerate weights fall back to the default.
    assert!(
        (Weights {
            accuracy: 0.0,
            speed: 0.0
        }
        .accuracy_share()
            - 0.6)
            .abs()
            < 1e-12
    );
    assert_eq!(Grade::from_points(3.5), Grade::A);
    assert_eq!(Grade::from_points(0.49), Grade::F);
}

#[test]
fn ranking() {
    let w = Weights::default();
    let mut v = [
        Grades::new(Some(0.5), 40.0, w, false),
        Grades::new(Some(0.75), 40.0, w, false),
        Grades::new(Some(0.75), 30.0, w, false),
    ];
    v.sort_by(Grades::rank_cmp);
    assert_eq!(v[0].p50_ms, 30.0);
    assert_eq!(v[2].accuracy_score, Some(0.5));
    // An unscored model (speed-only A) ranks after a scored D.
    let mut v = [
        Grades::new(None, 30.0, w, false),
        Grades::new(Some(0.42), 380.0, w, false),
    ];
    v.sort_by(Grades::rank_cmp);
    assert!(v[0].accuracy.is_some() && v[1].accuracy.is_none());
}

/// A model that finds nothing scores 0 by AP50 and 0.5 by ROC AUC, give or take the last digit.
#[test]
fn nothing_found_is_half_an_auc() {
    use AccuracyMetric::{Ap50, RocAuc};
    for (metric, score, above) in [
        (Ap50, 0.0, false),
        (Ap50, 0.001, true),
        (RocAuc, 0.3, false),
        (RocAuc, 0.5, false),
        (RocAuc, 0.5 + 1e-15, false),
        (RocAuc, 0.501, true),
    ] {
        assert_eq!(metric.above_nothing(score), above, "{metric} {score}");
    }
}
