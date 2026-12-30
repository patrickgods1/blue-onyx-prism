//! Tests of the device sweep ([`super`]): devices that cannot run, and the summary while it runs.

use super::*;
use crate::model::ModelFamilyKind;

#[test]
fn sweep_without_runtimes_records_failures() {
    // No OpenVINO and no ONNX Runtime: every explicitly requested device fails with its
    // reason, nothing is recommended, and the sweep itself succeeds.
    let dir = crate::test_dirs::TempDir::new("sweep");
    let model = dir.join("m.onnx");
    std::fs::write(&model, b"not a model").unwrap();
    let rt = Runtimes::new_with(
        &crate::backend::CoreOptions {
            openvino_dir: Some(dir.join("no-openvino")),
            ..Default::default()
        },
        &crate::backend::OrtOptions {
            onnxruntime_dir: Some(dir.join("no-ort")),
            default_dir: Some(dir.join("no-ort")),
            cuda_libs_dir: None,
        },
    );
    if rt.openvino().is_some() || rt.has_ort() {
        // A system-wide runtime was found; this test is about the failure path only.
        return;
    }
    let rt = Mutex::new(rt);
    let job = Job {
        name: "m".into(),
        path: model,
        family: ModelFamilyKind::Yolo5,
        classes: vec!["a".into()],
        device: "auto".into(),
        gpu_precision: None,
        confidence_threshold: None,
        object_filter: None,
        variant: None,
        concurrency: None,
        device_thresholds: Default::default(),
    };
    let params = PostParams {
        confidence_threshold: 0.5,
        nms_iou: 0.5,
    };
    let sets = [ImageSet::sample()];
    let bench = Bench::new(&sets, 0, 1, params);
    let opts = SweepOptions {
        devices: Some(REFERENCE_DEVICES.to_vec()),
        configured: None,
        ..Default::default()
    };
    let mut seen = 0;
    let r = sweep(&bench, &rt, &job, &opts, &mut |_| seen += 1).unwrap();
    assert_eq!(seen, 2);
    assert_eq!(r.devices.len(), 2);
    assert!(
        r.devices
            .iter()
            .all(|d| d.error.is_some() && d.run.is_none())
    );
    assert_eq!(r.recommended, None);
}

/// The breadcrumb hook sees a device only when it is about to start: one that cannot run
/// starts nothing.
#[test]
fn nothing_is_noted_for_a_device_that_cannot_run() {
    let dir = crate::test_dirs::TempDir::new("note");
    let rt = Mutex::new(Runtimes::new_with(
        &crate::backend::CoreOptions {
            openvino_dir: Some(dir.join("no-openvino")),
            ..Default::default()
        },
        &crate::backend::OrtOptions {
            onnxruntime_dir: Some(dir.join("no-ort")),
            default_dir: Some(dir.join("no-ort")),
            cuda_libs_dir: None,
        },
    ));
    let job = Job {
        name: "m".into(),
        path: dir.join("m.onnx"),
        family: ModelFamilyKind::Yolo5,
        classes: vec!["a".into()],
        device: "auto".into(),
        gpu_precision: None,
        confidence_threshold: None,
        object_filter: None,
        variant: None,
        concurrency: None,
        device_thresholds: Default::default(),
    };
    let params = PostParams {
        confidence_threshold: 0.5,
        nms_iou: 0.5,
    };
    let sets = [ImageSet::sample()];
    let bench = Bench::new(&sets, 0, 1, params);
    let opts = SweepOptions {
        // Never an option of this machine, so never attempted.
        devices: Some(vec![
            spec::parse("ort:tensorrt:7")
                .unwrap()
                .device()
                .copied()
                .unwrap(),
        ]),
        ..Default::default()
    };
    let mut noted = 0;
    let r = sweep_with(&bench, &rt, &job, &opts, &mut |_| noted += 1, &mut |_| {}).unwrap();
    assert_eq!(noted, 0);
    assert_eq!(r.devices.len(), 1);
}

/// The live partial view of a sweep equals the summary of the finished partial result,
/// and the slots keep their per-image details for the final result (BM-11).
#[test]
fn partial_summary_matches_the_summary_and_keeps_details() {
    let run = |spec: &str, conf: f32| {
        let mut r: RunResult = serde_json::from_value(serde_json::json!({
            "model": "m",
            "device": spec,
            "spec": spec,
            "detections": [{"label": "dog", "confidence": conf,
                "x_min": 0, "y_min": 0, "x_max": 10, "y_max": 10}],
        }))
        .unwrap();
        r.stages_ms.total.p50 = 10.0;
        r.per_image = vec![ImageRun {
            set: "s".into(),
            file: "a.jpg".into(),
            total_ms: 10.0,
            infer_ms: 5.0,
            preds: Vec::new(),
            gt_matched: Vec::new(),
            counts: None,
            scene: None,
        }];
        r.eval_preds = vec![vec![PredBox {
            label: "dog".into(),
            confidence: conf,
            bbox: [0.0, 0.0, 10.0, 10.0],
            window: None,
        }]];
        r
    };
    let dev = |spec: &str, conf: f32| {
        let d = spec::parse(spec).unwrap();
        DeviceResult::ran(d.device().unwrap(), spec, run(spec, conf))
    };
    let mut result = ModelResult::failed("m", "m.onnx", String::new());
    result.error = None;
    let mut slots = vec![
        Some(dev("ort:cpu", 0.8)),
        None,
        Some(dev("openvino:cpu", 0.9)),
    ];
    let before = slots.clone();
    // What the sweep did before: finish a full clone, then the caller summarized it.
    let mut old = result.clone();
    old.devices = slots.iter().flatten().cloned().collect();
    old.finish();
    let expected = old.summary();

    let got = partial_summary(&mut result, &mut slots);
    assert_eq!(got, expected);
    assert!(
        got.devices
            .iter()
            .all(|d| d.run.as_ref().unwrap().per_image.is_empty())
    );
    // The slots are where they were, with their details (and the finished agreement).
    assert!(slots[1].is_none());
    for (s, b) in slots.iter().zip(&before) {
        let (Some(s), Some(b)) = (s, b) else { continue };
        let (r, rb) = (s.run.as_ref().unwrap(), b.run.as_ref().unwrap());
        assert_eq!(
            (&r.per_image, &r.eval_preds),
            (&rb.per_image, &rb.eval_preds)
        );
        assert!(r.agreement.is_some());
    }
    assert!(result.devices.is_empty());
}

/// A result records the labels of the images it is scored on: a model whose own frames were left out
/// has another fingerprint than one scored on the whole set.
#[test]
fn a_result_records_the_labels_of_its_own_images() {
    let mut whole = ImageSet::sample();
    whole.id = "own".into();
    whole.ground_truth = GroundTruth::Yolo;
    whole.images[0].gt = Some(Vec::new());
    let mut second = whole.images[0].clone();
    second.file = "b.jpg".into();
    whole.images.push(second);
    let mut less = whole.clone();
    less.images.pop();
    let job = Job {
        name: "m".into(),
        path: "m.onnx".into(),
        family: ModelFamilyKind::Yolo5,
        classes: vec!["a".into()],
        device: "auto".into(),
        gpu_precision: None,
        confidence_threshold: None,
        object_filter: None,
        variant: None,
        concurrency: None,
        device_thresholds: Default::default(),
    };
    let params = PostParams {
        confidence_threshold: 0.5,
        nms_iou: 0.5,
    };
    let prints = |sets: &[ImageSet]| {
        ModelResult::new(&job, &Bench::new(sets, 0, 1, params), None).label_prints
    };
    let all = prints(&[whole, ImageSet::sample()]);
    assert_eq!(
        all.keys().collect::<Vec<_>>(),
        ["own"],
        "the sample has no labels"
    );
    assert_ne!(all, prints(&[less]));
}
