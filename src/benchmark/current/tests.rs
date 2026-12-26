//! Tests of the saved results seen through the config now ([`super`]): the threshold and device
//! configured now, and the results with advice that the server's tests use too.

use super::*;
use crate::benchmark::search::{SearchRequest, search};
use crate::benchmark::threshold::{Objective, ThresholdAdvice};

/// The search fixture with model `m`'s threshold advice on its recommended device built as
/// a benchmark run builds it (configured 0.50, best 0.35 for F1) and a recommendation that
/// ends with the advice summary.
pub(crate) fn advised_fixture() -> (BenchmarkResults, StoredPreds) {
    let (mut results, preds) = crate::benchmark::search::tests::fixture();
    let r = search(&results, &preds, &SearchRequest::default(), &|_, _| None)
        .unwrap()
        .results
        .remove(0);
    let a = ThresholdAdvice {
        objective: Objective::F1.to_string(),
        device: r.device.clone(),
        relative: r.relative,
        configured: r.configured,
        best: r.best.clone(),
        alternatives: r.alternatives.clone(),
        curve: r.grid.clone(),
        exact: r.exact.clone(),
        by_dataset: r
            .by_dataset
            .iter()
            .map(|g| crate::benchmark::threshold::GroupPick {
                now: None,
                ..g.clone()
            })
            .collect(),
        by_tag: vec![],
        per_class: r
            .per_class
            .iter()
            .map(|g| crate::benchmark::threshold::GroupPick {
                now: None,
                ..g.clone()
            })
            .collect(),
        by_device: vec![],
        roc: r.roc.clone(),
        now: None,
    };
    let m = &mut results.models[0];
    m.recommendation = format!(
        "fastest agreeing device; {}",
        a.summary().expect("best threshold")
    );
    m.threshold = Some(a);
    (results, preds)
}

fn now(t: f32) -> ModelNow {
    ModelNow::new(t, None, None)
}

#[test]
fn rebase_evaluates_the_configured_threshold_now_exactly() {
    let (results, preds) = advised_fixture();
    // Unchanged config: the run's own counts.
    let mut r = results.clone();
    rebase_model(
        &mut r.models[0],
        &results.image_sets,
        Some(&preds),
        &now(0.5),
    );
    let a = r.models[0].threshold.as_ref().unwrap();
    let n = a.now.as_ref().unwrap();
    assert_eq!((n.source, n.threshold), (NowSource::Run, 0.5));
    assert_eq!(n.point, Some(a.configured));
    assert!(a.by_dataset.iter().all(|g| g.now == Some(g.configured)));
    assert_eq!(r.models[0].recommendation, results.models[0].recommendation);

    // After "Apply threshold" (0.35, the best): exact from the stored predictions, equal
    // to the search's evaluation at the threshold configured now.
    let s = search(&results, &preds, &SearchRequest::default(), &|_, _| {
        Some(0.35)
    })
    .unwrap()
    .results
    .remove(0);
    let mut r = results.clone();
    let n35 = ModelNow {
        running: Some(0.5),
        ..now(0.35)
    };
    rebase_model(&mut r.models[0], &results.image_sets, Some(&preds), &n35);
    let a = r.models[0].threshold.as_ref().unwrap();
    let n = a.now.as_ref().unwrap();
    assert_eq!(
        (n.source, n.threshold, n.running),
        (NowSource::Preds, 0.35, Some(0.5))
    );
    assert_eq!(n.point, Some(s.now));
    // At 0.35 every object is found and the FP (.3) is filtered: P = R = F1 = 1.
    let p = n.point.unwrap();
    assert_eq!((p.counts.tp, p.counts.fp, p.counts.fn_), (3, 0, 0));
    assert_eq!(p.f1, Some(1.0));
    assert_eq!(a.now_point(), Some(&p));
    for (g, sg) in a.by_dataset.iter().zip(&s.by_dataset) {
        assert_eq!(g.now, sg.now, "{}", g.key);
    }
    for (g, sg) in a.per_class.iter().zip(&s.per_class) {
        assert_eq!(g.now, sg.now, "{}", g.key);
    }
    // The recommendation now compares with the configured 0.35 (= the best).
    let rec = &r.models[0].recommendation;
    assert!(rec.starts_with("fastest agreeing device; "), "{rec}");
    assert!(rec.contains("(the configured threshold)"), "{rec}");
    assert!(rec.contains("running 0.50 until a restart"), "{rec}");
    assert!(!rec.contains("at the configured 0.50"), "{rec}");

    // Without stored predictions: a stored grid point is exact (0.35 is on the grid) ...
    let mut r = results.clone();
    rebase_model(&mut r.models[0], &results.image_sets, None, &now(0.35));
    let n = r.models[0].threshold.as_ref().unwrap().now.clone().unwrap();
    assert_eq!(
        (n.source, n.point.unwrap().counts),
        (NowSource::Curve, p.counts)
    );
    assert!(
        r.models[0]
            .threshold
            .as_ref()
            .unwrap()
            .by_dataset
            .iter()
            .all(|g| g.now.is_none())
    );
    // ... an off-grid threshold is not evaluated (never interpolated).
    let mut r = results.clone();
    rebase_model(&mut r.models[0], &results.image_sets, None, &now(0.37));
    let a = r.models[0].threshold.as_ref().unwrap();
    let n = a.now.as_ref().unwrap();
    assert_eq!((n.source, n.point), (NowSource::None, None));
    assert_eq!(a.now_point(), None);
    assert!(
        r.models[0]
            .recommendation
            .contains("(configured 0.37, not evaluated)"),
        "{}",
        r.models[0].recommendation
    );
    // An off-grid threshold with predictions: exact.
    let mut r = results.clone();
    rebase_model(
        &mut r.models[0],
        &results.image_sets,
        Some(&preds),
        &now(0.42),
    );
    let n = r.models[0].threshold.as_ref().unwrap().now.clone().unwrap();
    assert_eq!(n.source, NowSource::Preds);
    // .85 and .6 TP, .4 car below: 2 TP, 0 FP, 1 FN.
    let c = n.point.unwrap().counts;
    assert_eq!((c.tp, c.fp, c.fn_), (2, 0, 1));

    // Stored predictions of another run (counts at the run's threshold differ) are not
    // mixed in.
    let mut other = preds.clone();
    for run in &mut other.runs {
        for img in &mut run.images {
            img.preds.clear();
        }
    }
    let mut r = results.clone();
    rebase_model(
        &mut r.models[0],
        &results.image_sets,
        Some(&other),
        &now(0.37),
    );
    let n = r.models[0].threshold.as_ref().unwrap().now.clone().unwrap();
    assert_eq!(n.source, NowSource::None);
}

#[test]
fn rebase_from_config_sets_device_and_threshold() {
    let (mut results, preds) = advised_fixture();
    // What is saved never carries `now`.
    let text = serde_json::to_string(&results).unwrap();
    assert!(!text.contains("\"now\""));
    let mut cfg = Config {
        confidence_threshold: 0.5,
        ..Default::default()
    };
    cfg.models.push(ModelConfig {
        name: Some("M".into()),
        path: "m.onnx".into(),
        confidence_threshold: Some(0.35),
        ..Default::default()
    });
    let map = from_config(&cfg, &|_| Some("openvino:cpu".into()), &|_| Some(0.5));
    rebase(&mut results, Some(&preds), &map);
    let m = &results.models[0];
    assert_eq!(m.configured.as_deref(), Some("openvino:cpu"));
    let n = m.threshold.as_ref().unwrap().now.as_ref().unwrap();
    assert_eq!((n.threshold, n.running), (0.35, Some(0.5)));
    // Served: `now` on the advice and its groups.
    let v = serde_json::to_value(m).unwrap();
    assert_eq!(v["threshold"]["now"]["source"], "preds");
    assert!(v["threshold"]["by_dataset"][0]["now"]["f1"].is_number());
}
#[test]
fn rebase_uses_the_profile_of_the_advice_device() {
    let (results, preds) = advised_fixture();
    let device = results.models[0].threshold.as_ref().unwrap().device.clone();
    assert_eq!(device, "ort:coreml");
    let at = |n: &ModelNow| {
        let mut r = results.clone();
        rebase_model(&mut r.models[0], &results.image_sets, Some(&preds), n);
        r.models[0].threshold.clone().unwrap().now.unwrap()
    };
    // A profile for the advice's device (the curves' device) replaces the model threshold.
    let profiled = now(0.5).with_profiles([("ort:coreml".to_string(), 0.35)].into());
    assert_eq!(profiled.threshold_for("ort:coreml"), 0.35);
    assert_eq!(profiled.threshold_for("openvino:cpu"), 0.5);
    let n = at(&profiled);
    assert_eq!((n.threshold, n.source), (0.35, NowSource::Preds));
    let p = n.point.unwrap().counts;
    assert_eq!((p.tp, p.fp, p.fn_), (3, 0, 0));
    // A profile of another device does not: the model's 0.50, the run's own counts.
    let other = now(0.5).with_profiles([("openvino:cpu".to_string(), 0.35)].into());
    let n = at(&other);
    assert_eq!((n.threshold, n.source), (0.5, NowSource::Run));

    // from_config carries the profiles (any spelling the config canonicalized).
    let mut cfg = Config::default();
    cfg.models.push(ModelConfig {
        name: Some("M".into()),
        path: "m.onnx".into(),
        device_thresholds: [("ort:coreml".to_string(), 0.35)].into(),
        ..Default::default()
    });
    let map = from_config(&cfg, &|_| None, &|_| None);
    let mut r = results.clone();
    rebase(&mut r, Some(&preds), &map);
    let n = r.models[0].threshold.as_ref().unwrap().now.clone().unwrap();
    assert_eq!(n.threshold, 0.35);
    assert!(
        r.models[0]
            .recommendation
            .contains("(the configured threshold)"),
        "{}",
        r.models[0].recommendation
    );
}
