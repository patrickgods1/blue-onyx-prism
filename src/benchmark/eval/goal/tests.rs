//! Tests of the benchmark goal ([`super`]): its spellings, the older keys, the JSON and targets
//! that no set can show.

use super::*;

#[test]
fn optimize_for_parses_every_goal_and_round_trips() {
    for (text, want) in [
        ("f1", Optimize::Threshold(Objective::F1)),
        ("f2", Optimize::Threshold(Objective::F2)),
        ("f05", Optimize::Threshold(Objective::F05)),
        (
            "recall_at_fa:5",
            Optimize::Threshold(Objective::RecallAtFa(5.0)),
        ),
        (
            "precision:0.9",
            Optimize::Threshold(Objective::Precision(0.9)),
        ),
        ("recall:0.8", Optimize::Threshold(Objective::Recall(0.8))),
        ("youden", Optimize::Threshold(Objective::Youden)),
        ("fpr:0.05", Optimize::Threshold(Objective::Fpr(0.05))),
        ("ap50", Optimize::Ap50),
        ("ap50_95", Optimize::Ap5095),
        ("AP50-95", Optimize::Ap5095),
        ("roc_auc", Optimize::RocAuc),
        ("grade", Optimize::Grade),
    ] {
        let o: Optimize = text.parse().unwrap();
        assert_eq!(o, want, "{text}");
        assert_eq!(o.to_string().parse::<Optimize>().unwrap(), o);
    }
    let e = "f3".parse::<Optimize>().unwrap_err();
    assert!(e.contains("ap50_95"), "{e}");
    assert!(Optimize::Ap50.rank_only() && !Optimize::default().rank_only());
}

#[test]
fn legacy_keys_map_onto_the_goal_both_ways() {
    let g = Goal::from_legacy(Objective::Youden, AccuracyMetric::RocAuc);
    assert_eq!(g.optimize_for, Optimize::RocAuc);
    assert_eq!(g.tune_for, Objective::Youden);
    assert_eq!(g.tuning(), Objective::Youden);
    assert_eq!(g.legacy(), (Objective::Youden, AccuracyMetric::RocAuc));
    let g = Goal::from_legacy(Objective::Precision(0.9), AccuracyMetric::Ap50);
    assert_eq!(
        g.optimize_for,
        Optimize::Threshold(Objective::Precision(0.9))
    );
    assert_eq!(
        g.legacy(),
        (Objective::Precision(0.9), AccuracyMetric::Ap50)
    );
    // A goal older binaries cannot express writes its tuning objective and ap50.
    let g = Goal {
        optimize_for: Optimize::Ap5095,
        tune_for: Objective::F2,
        ..Goal::default()
    };
    assert_eq!(g.legacy(), (Objective::F2, AccuracyMetric::Ap50));
    // An old flag keeps the classes and the budget.
    let base = Goal {
        classes: vec!["person".into()],
        speed_budget_ms: Some(500.0),
        ..Goal::default()
    };
    let g = base.with_legacy(Some(Objective::F2), Some(AccuracyMetric::Ap50));
    assert_eq!(g.optimize_for, Optimize::Threshold(Objective::F2));
    assert_eq!(g.classes, ["person"]);
    assert_eq!(g.speed_budget_ms, Some(500.0));
    // roc_auc and back.
    let g = g.with_legacy(None, Some(AccuracyMetric::RocAuc));
    assert_eq!(
        (g.optimize_for, g.tune_for),
        (Optimize::RocAuc, Objective::F2)
    );
    let g = g.with_legacy(None, Some(AccuracyMetric::Ap50));
    assert_eq!(g.optimize_for, Optimize::Threshold(Objective::F2));
    // On a rank-only goal an objective is what it is tuned for.
    let g = Goal {
        optimize_for: Optimize::Ap5095,
        ..base
    }
    .with_legacy(Some(Objective::Youden), Some(AccuracyMetric::Ap50));
    assert_eq!(
        (g.optimize_for, g.tune_for),
        (Optimize::Ap5095, Objective::Youden)
    );
}

#[test]
fn goal_json_and_tries() {
    let g: Goal = serde_json::from_str(
        r#"{"optimize_for":"ap50","tune_for":"f2","classes":["person"],"speed_budget_ms":250}"#,
    )
    .unwrap();
    assert_eq!(g.optimize_for, Optimize::Ap50);
    assert_eq!(g.tuning(), Objective::F2);
    assert_eq!(
        g.describe(),
        "AP50 \u{b7} tuned for F2 \u{b7} person \u{b7} budget 250 ms"
    );
    let back: Goal = serde_json::from_str(&serde_json::to_string(&g).unwrap()).unwrap();
    assert_eq!(back, g);
    let d: Goal = serde_json::from_str("{}").unwrap();
    assert_eq!(d, Goal::default());
    assert!(serde_json::from_str::<Goal>(r#"{"optimize_for":"f3"}"#).is_err());
    let t = g
        .try_with(Some("f2"), None, Some("Person, car,person"), Some("1.5s"))
        .unwrap();
    assert_eq!(t.optimize_for, Optimize::Threshold(Objective::F2));
    assert_eq!(t.classes, ["person", "car"]);
    assert_eq!(t.speed_budget_ms, Some(1500.0));
    let t = g.try_with(None, None, Some("all"), Some("none")).unwrap();
    assert!(t.classes.is_empty() && t.speed_budget_ms.is_none());
    assert!(g.try_with(None, None, None, Some("-3")).is_err());
    assert!(g.try_with(None, Some("ap50"), None, None).is_err());
    assert!(
        Goal {
            speed_budget_ms: Some(f64::NAN),
            ..Goal::default()
        }
        .validate()
        .is_err()
    );
    assert_eq!(ms_text(1000.0), "1 s");
    assert_eq!(ms_text(420.4), "420 ms");
}

/// S2: a 100% target (precision or recall 1, a false positive rate of 0) can never be shown
/// on the 95% bound of a finite set: refused wherever a goal is set.
#[test]
fn a_target_no_finite_set_can_show_is_refused() {
    for bad in ["precision:1", "recall:1.0", "fpr:0", "precision:1.00"] {
        let e = Goal::default()
            .try_with(Some(bad), None, None, None)
            .unwrap_err();
        assert!(e.contains("100%") && e.contains("0.99"), "{bad}: {e}");
        let e = Goal::default()
            .try_with(Some("ap50"), Some(bad), None, None)
            .unwrap_err();
        assert!(e.contains("100%"), "tune_for {bad}: {e}");
    }
    for ok in [
        "precision:0.99",
        "recall:0.5",
        "fpr:0.01",
        "recall_at_fa:0.5",
    ] {
        assert!(
            Goal::default().try_with(Some(ok), None, None, None).is_ok(),
            "{ok}"
        );
    }
}
