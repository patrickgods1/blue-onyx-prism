//! Tests of running a fold model ([`super`]): its model entry and the runtimes it uses.

use super::*;

#[test]
fn the_entry_is_disabled_and_names_the_fold_files() {
    let m = FoldModel {
        name: "refine-fold-2".into(),
        onnx: PathBuf::from("/w/fold-2/model/refine-fold-2.onnx"),
        yaml: PathBuf::from("/w/fold-2/model/refine-fold-2.yaml"),
        family: ModelFamilyKind::RfDetr,
        classes: vec!["person".into()],
        entry: None,
    };
    let e = model_entry(&m);
    assert!(!e.enabled);
    assert_eq!(e.effective_name(), "refine-fold-2");
    assert_eq!(e.path, m.onnx);
    assert_eq!(e.classes.as_deref(), Some(m.yaml.as_path()));
    assert_eq!(e.family, ModelFamilyKind::RfDetr);
    // Nothing else of the default entry changes: the config's device, thresholds, filters.
    let d = ModelConfig::default();
    assert_eq!(e.device, d.device);
    assert_eq!(e.confidence_threshold, d.confidence_threshold);
    // A quick check's model: its own entry, as given.
    let own = ModelConfig {
        name: Some("mine".into()),
        path: PathBuf::from("models/mine.onnx"),
        device: Some("openvino:gpu.0".into()),
        ..ModelConfig::default()
    };
    let q = FoldModel {
        entry: Some(own.clone()),
        ..m
    };
    assert_eq!(model_entry(&q), own);
}

/// A queued check asks for the runtimes when it predicts, not when it was queued: after a
/// generation restart it gets the new generation's, and it keeps none of them in between
/// (audit 2026-11, RA-100).
#[test]
fn a_queued_check_uses_the_current_generations_runtimes() {
    let fake = || {
        Arc::new(Mutex::new(Runtimes::fake(
            crate::backend::fake::FakeScript::new(1, (64, 64)),
        )))
    };
    let current = Arc::new(Mutex::new(fake()));
    let asked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (c, n) = (current.clone(), asked.clone());
    let resolve: RuntimesResolver = Arc::new(move || {
        n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(c.lock().unwrap().clone())
    });
    let p = LocalPredictor::resolving(Config::default(), resolve);
    assert_eq!(
        asked.load(std::sync::atomic::Ordering::Relaxed),
        0,
        "nothing at queue time"
    );
    let first = current.lock().unwrap().clone();
    let got = p.runtimes().unwrap();
    assert!(Arc::ptr_eq(&got, &first));
    drop(got);
    // A generation restart: the old runtimes are only the test's now.
    let second = fake();
    *current.lock().unwrap() = second.clone();
    assert_eq!(Arc::strong_count(&first), 1, "the predictor keeps none");
    assert!(Arc::ptr_eq(&p.runtimes().unwrap(), &second));
    assert_eq!(
        Arc::strong_count(&second),
        2,
        "the resolver's and the test's only"
    );
    assert_eq!(asked.load(std::sync::atomic::Ordering::Relaxed), 2);
    // Given runtimes (no resolver) stay those.
    let given = fake();
    let q = LocalPredictor::new(Config::default(), Some(given.clone()));
    assert!(Arc::ptr_eq(&q.runtimes().unwrap(), &given));
}
