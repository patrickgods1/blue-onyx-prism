//! Tests of running a fold model ([`super`]): its model entry, the runtimes it uses and a frame
//! that cannot be read.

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

fn image(frame: &str, path: PathBuf) -> Image {
    Image {
        frame: frame.into(),
        path,
        width: 8,
        height: 8,
    }
}

#[test]
fn an_unreadable_frame_is_left_out_and_the_others_are_answered() {
    let dir = std::env::temp_dir().join(format!("bop-refine-predict-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let good = dir.join("good.jpg");
    ::image::RgbImage::new(8, 8).save(&good).unwrap();
    let broken = dir.join("broken.jpg");
    std::fs::write(&broken, [0xFF, 0xD8, 0xFF, 0x00, 1, 2, 3]).unwrap();
    let images = [
        image("ir/a/2026-10-21/1.jpg", good.clone()),
        image("ir/a/2026-10-21/2.jpg", broken.clone()),
        image("ir/a/2026-10-21/3.jpg", dir.join("gone.jpg")),
        image("ir/a/2026-10-21/4.jpg", good.clone()),
    ];
    readable(&images[0]).unwrap();
    assert!(readable(&images[1]).is_err(), "a damaged JPEG");
    assert!(
        readable(&images[2]).is_err(),
        "a frame deleted since the selection"
    );
    // A detector like the real one: one pass, failed whole by one image it cannot read.
    let calls = std::cell::RefCell::new(Vec::new());
    let mut detect = |imgs: &[Image]| -> Result<Detections> {
        calls
            .borrow_mut()
            .push(imgs.iter().map(|i| i.frame.clone()).collect::<Vec<_>>());
        for i in imgs {
            readable(i).with_context(|| format!("image {}", i.frame))?;
        }
        Ok(Detections {
            frames: imgs.iter().map(|i| (i.frame.clone(), Vec::new())).collect(),
            device: "ort:cpu".into(),
            cancelled: false,
            load_s: None,
        })
    };
    let d = skipping_unreadable(&images, &mut detect, &readable).unwrap();
    let answered: Vec<&str> = d.frames.keys().map(String::as_str).collect();
    assert_eq!(answered, ["ir/a/2026-10-21/1.jpg", "ir/a/2026-10-21/4.jpg"]);
    assert!(!d.cancelled);
    assert_eq!(
        calls.borrow().len(),
        2,
        "the batch, then the readable frames once"
    );
    // All readable: one pass. A failure with every frame readable is the error.
    calls.borrow_mut().clear();
    let ok = [images[0].clone(), images[3].clone()];
    assert_eq!(
        skipping_unreadable(&ok, &mut detect, &readable)
            .unwrap()
            .frames
            .len(),
        2
    );
    assert_eq!(calls.borrow().len(), 1);
    let mut broken_model = |_: &[Image]| -> Result<Detections> { anyhow::bail!("no device") };
    let e = skipping_unreadable(&ok, &mut broken_model, &readable).unwrap_err();
    assert_eq!(e.to_string(), "no device");
    // Nothing readable: no answer, no error (every frame gets the writer's warning).
    let none = [images[1].clone(), images[2].clone()];
    assert!(
        skipping_unreadable(&none, &mut detect, &readable)
            .unwrap()
            .frames
            .is_empty()
    );
    let _ = std::fs::remove_dir_all(&dir);
}
