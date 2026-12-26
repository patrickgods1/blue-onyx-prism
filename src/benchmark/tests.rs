//! Tests of the benchmark core ([`super`]): the statistics, IoU and the comparison of two results,
//! the configured device, the reference model, and false alerts. The read-ahead loop of a run has
//! its tests in `src/benchmark/run_tests.rs`.

use super::scoring::reference_device;
use super::*;

fn det(label: &str, conf: f32, b: [usize; 4]) -> Detection {
    Detection {
        label: label.into(),
        confidence: conf,
        x_min: b[0],
        y_min: b[1],
        x_max: b[2],
        y_max: b[3],
    }
}

#[test]
fn stats_helpers_handle_empty_and_nan() {
    assert_eq!(percentile(&[], 50.0), 0.0);
    assert_eq!(percentile(&[1.0, 2.0], f64::NAN), 1.0);
    assert_eq!(percentile(&[1.0, 2.0], 1e9), 2.0);
    assert_eq!(percentile(&[1.0, 2.0], -5.0), 1.0);
    assert_eq!(Stats::from_samples(&[]), Stats::default());
    let s = Stats::from_samples(&[3.0, 1.0, 2.0]);
    assert_eq!((s.min, s.p50, s.max), (1.0, 2.0, 3.0));
}

#[test]
fn config_models_are_the_enabled_entries() {
    let m = |n: &str, enabled: bool| ModelConfig {
        path: format!("models/{n}.onnx").into(),
        enabled,
        ..Default::default()
    };
    let mut config = Config {
        models: vec![m("a", false), m("b", true), m("c", false), m("d", true)],
        ..Default::default()
    };
    let names: Vec<String> = config_models(&config)
        .unwrap()
        .iter()
        .map(|m| m.effective_name())
        .collect();
    assert_eq!(names, ["b", "d"]);
    assert_eq!(find_model(&config, "C.onnx").unwrap().effective_name(), "c");
    assert!(find_model(&config, "zzz").is_none());

    for model in &mut config.models {
        model.enabled = false;
    }
    let err = config_models(&config).unwrap_err();
    assert!(format!("{err:#}").contains("disabled"), "{err:#}");
    let err = config_models(&Config::default()).unwrap_err();
    assert!(format!("{err:#}").contains("no models"), "{err:#}");
}

#[test]
fn stats_nearest_rank() {
    let v: Vec<f64> = (1..=100).map(f64::from).collect();
    let s = Stats::from_samples(&v);
    assert_eq!(s.min, 1.0);
    assert_eq!(s.max, 100.0);
    assert_eq!(s.p50, 50.0);
    assert_eq!(s.p95, 95.0);
    assert_eq!(s.p99, 99.0);
    assert_eq!(s.p99_of(), Some(99.0));
    assert!((s.mean - 50.5).abs() < 1e-12);
    // Nearest rank: of 200 samples the 198th, of 20 the largest.
    let v: Vec<f64> = (1..=200).map(f64::from).collect();
    assert_eq!(Stats::from_samples(&v).p99, 198.0);
    let v: Vec<f64> = (1..=20).map(f64::from).collect();
    assert_eq!(Stats::from_samples(&v).p99, 20.0);
    // Results saved before p99: it reads 0, shown as unknown.
    let old: Stats = serde_json::from_value(
        serde_json::json!({"min": 1.0, "mean": 2.0, "p50": 2.0, "p95": 3.0, "max": 3.0}),
    )
    .unwrap();
    assert_eq!((old.p99, old.p99_of()), (0.0, None));
    assert_eq!(Stats::default().p99_of(), Some(0.0));

    // Unsorted input, small n: p95 of 3 samples is the max; p50 the middle.
    let s = Stats::from_samples(&[3.0, 1.0, 2.0]);
    assert_eq!((s.p50, s.p95), (2.0, 3.0));
    let s = Stats::from_samples(&[7.0]);
    assert_eq!((s.min, s.p50, s.p95, s.max), (7.0, 7.0, 7.0, 7.0));
    assert_eq!(Stats::from_samples(&[]).max, 0.0);
}

#[test]
fn iou_math() {
    let a = det("a", 1.0, [0, 0, 10, 10]);
    assert_eq!(iou(&a, &a), 1.0);
    // Half-overlap: inter 50, union 150.
    let b = det("a", 1.0, [5, 0, 15, 10]);
    assert!((iou(&a, &b) - 1.0 / 3.0).abs() < 1e-6);
    let c = det("a", 1.0, [20, 20, 30, 30]);
    assert_eq!(iou(&a, &c), 0.0);
}

/// BM-07: boxes near `usize::MAX` (a hand-edited benchmark.json) do not overflow.
#[test]
fn iou_near_usize_max_does_not_overflow() {
    let big = det("a", 1.0, [0, 0, usize::MAX, usize::MAX]);
    assert_eq!(iou(&big, &big), 1.0);
    let half = det("a", 1.0, [0, 0, usize::MAX, usize::MAX / 2]);
    let v = iou(&big, &half);
    assert!(v.is_finite() && (v - 0.5).abs() < 1e-3, "{v}");
    let small = det("a", 1.0, [0, 0, 10, 10]);
    assert!(iou(&big, &small) < 1e-9);
}

#[test]
fn compare_matches_same_label_one_to_one() {
    let gpu = vec![
        det("dog", 0.90, [0, 0, 100, 100]),
        det("car", 0.80, [200, 200, 300, 300]),
        det("person", 0.6, [400, 0, 450, 100]),
    ];
    let cpu = vec![
        det("car", 0.78, [201, 200, 300, 301]),
        det("dog", 0.93, [1, 1, 100, 100]),
        // Same box as the GPU dog but another label: not a match.
        det("cat", 0.5, [0, 0, 100, 100]),
    ];
    let c = compare(&gpu, &cpu, 0.5);
    assert_eq!(c.matched, 2);
    assert_eq!(c.only_primary, 1);
    assert_eq!(c.only_cpu, 1);
    assert!((c.max_confidence_diff - 0.03).abs() < 1e-5);
    assert!((c.mean_confidence_diff - 0.025).abs() < 1e-5);

    // Two CPU boxes compete for one GPU box: only the higher-IoU one is matched.
    let gpu = vec![det("dog", 0.9, [0, 0, 100, 100])];
    let cpu = vec![
        det("dog", 0.5, [30, 0, 130, 100]),
        det("dog", 0.8, [0, 0, 100, 100]),
    ];
    let c = compare(&gpu, &cpu, 0.5);
    assert_eq!((c.matched, c.only_primary, c.only_cpu), (1, 0, 1));
    assert!((c.max_confidence_diff - 0.1).abs() < 1e-6);

    let c = compare(&[], &[], 0.5);
    assert_eq!(c.matched, 0);
    assert_eq!(c.max_confidence_diff, 0.0);

    // Merging per-image comparisons weights the mean by matches.
    let mut a = Comparison {
        matched: 1,
        mean_confidence_diff: 0.1,
        max_confidence_diff: 0.1,
        ..Default::default()
    };
    a.merge(&Comparison {
        matched: 3,
        only_cpu: 2,
        mean_confidence_diff: 0.02,
        max_confidence_diff: 0.05,
        ..Default::default()
    });
    assert_eq!((a.matched, a.only_cpu), (4, 2));
    assert!((a.mean_confidence_diff - 0.04).abs() < 1e-6);
    assert!((a.max_confidence_diff - 0.1).abs() < 1e-6);
}

#[test]
fn embedded_image_decodes() {
    let img = crate::image::decode(DEFAULT_IMAGE).unwrap();
    assert!(img.width > 0 && img.height > 0);
    assert_eq!(img.rgb.len(), (img.width * img.height * 3) as usize);
}

#[test]
fn configured_device_resolves_auto_and_force_cpu() {
    use crate::backend::select::{RuntimeProbe, select};
    let hw = crate::backend::HardwareInfo::this_platform_without_gpus();
    let sel = select(&hw, &RuntimeProbe::openvino_only(&["CPU".into()]), true);
    let m = ModelConfig::default();
    let mut c = Config::default();
    assert_eq!(
        configured_device(&c, &m, &sel).as_deref(),
        Some("openvino:cpu")
    );
    let over = ModelConfig {
        device: Some("ort:coreml".into()),
        ..Default::default()
    };
    assert_eq!(
        configured_device(&c, &over, &sel).as_deref(),
        Some("ort:coreml")
    );
    c.force_cpu = true;
    assert_eq!(
        configured_device(&c, &over, &sel).as_deref(),
        Some("openvino:cpu")
    );
    assert_eq!(reference_device(&sel), Some(Device::OPENVINO_CPU));
}

#[test]
fn reference_model_choice() {
    let dir = std::env::temp_dir().join(format!("bop-ref-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["IPcam-general.onnx", "dfine-s.onnx", "rt-detrv2-l.onnx"] {
        std::fs::write(dir.join(f), b"x").unwrap();
    }
    std::fs::write(
        dir.join("IPcam-general.yaml"),
        "NAMES:\n  - person\n  - vehicle\n  - unknown\n",
    )
    .unwrap();
    let m = |n: &str| ModelConfig {
        name: Some(n.into()),
        path: dir.join(format!("{n}.onnx")),
        ..Default::default()
    };
    let c = Config {
        models: vec![
            m("IPcam-general"),
            m("dfine-s"),
            m("rt-detrv2-x"),
            m("rt-detrv2-l"),
        ],
        ..Default::default()
    };
    // rt-detrv2-x is configured but its file is missing: the next best present one.
    assert_eq!(
        pick_reference(&c, None).unwrap().effective_name(),
        "rt-detrv2-l"
    );
    assert_eq!(
        pick_reference(&c, Some("DFINE-S"))
            .unwrap()
            .effective_name(),
        "dfine-s"
    );
    let e = pick_reference(&c, Some("rt-detrv2-x")).unwrap_err();
    assert!(format!("{e:#}").contains("not found"), "{e:#}");
    assert!(pick_reference(&c, Some("zzz")).is_err());
    // Only a non-COCO model: no reference.
    let only = Config {
        models: vec![m("IPcam-general")],
        ..Default::default()
    };
    assert!(pick_reference(&only, None).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

/// QA-048: `rt-detrv2-ms` starts with `rt-detrv2-m`; it ranks as itself (below dfine-m), not
/// as the larger model whose name is its prefix.
#[test]
fn reference_rank_uses_the_longest_prefix() {
    let dir = crate::test_dirs::TempDir::new("ref-prefix");
    for f in ["rt-detrv2-ms.onnx", "dfine-m.onnx"] {
        std::fs::write(dir.join(f), b"x").unwrap();
    }
    let m = |n: &str| ModelConfig {
        name: Some(n.into()),
        path: dir.join(format!("{n}.onnx")),
        ..Default::default()
    };
    let c = Config {
        models: vec![m("rt-detrv2-ms"), m("dfine-m")],
        ..Default::default()
    };
    assert_eq!(
        pick_reference(&c, None).unwrap().effective_name(),
        "dfine-m"
    );
}

/// Camera-trap wildlife a model cannot score (raccoon, opossum for a COCO model) is not a
/// miss, and an animal-class box on it is neither TP nor FP; a person box on it is still a
/// false positive. A model that has the class is scored on it.
#[test]
fn unscorable_wildlife_is_an_animal_ignore_region() {
    let g = |l: &str, b: [f32; 4], ignore: bool| GtBox {
        label: l.into(),
        bbox: b,
        ignore,
        crowd: false,
    };
    let p = |l: &str, b: [f32; 4]| PredBox {
        label: l.into(),
        confidence: 0.9,
        bbox: b,
        window: None,
    };
    let raccoon = [0.0, 0.0, 100.0, 100.0];
    let opossum = [200.0, 0.0, 300.0, 100.0];
    let gt = vec![
        g("raccoon", raccoon, false),
        g("Virginia Opossum", opossum, true),
        g("dog", [400.0, 0.0, 500.0, 100.0], false),
    ];
    let preds = vec![
        p("cat", raccoon),
        p("dog", opossum),
        p("person", raccoon),
        p("dog", [400.0, 0.0, 500.0, 100.0]),
    ];
    let scored: Vec<String> = ["person", "car", "dog", "cat", "raccoon"]
        .map(String::from)
        .to_vec();
    let coco = ClassMap::for_model(&crate::model::classes::coco80());
    let (mapped, eval, allowed) = eval_input(&coco, Some(&scored), &gt, &preds);
    assert_eq!(
        allowed.as_deref(),
        Some(&["car", "cat", "dog", "person"].map(String::from)[..])
    );
    assert!(
        mapped[0].is_none() && mapped[1].is_none(),
        "raccoon/opossum not scored"
    );
    // dog + 2 x (dog, cat) ignore regions (bird/horse/... are not scored on this set).
    assert_eq!(eval.gt.len(), 5, "{:?}", eval.gt);
    let (c, _, m) = metrics::image_counts(&eval, 0.5);
    assert_eq!((c.tp, c.fp, c.fn_), (1, 1, 0), "{m:?}");
    assert_eq!(m.pred, [None, None, Some(false), Some(true)]);
    // Frame level: cat and dog are excluded / positive, person is a false alert.
    let frames = roc::frame_samples(&eval, &frame_classes(&coco, allowed.as_deref()));
    let classes: Vec<&str> = frames.iter().map(|f| f.class.as_str()).collect();
    assert_eq!(
        classes,
        ["person", "car", "dog"],
        "cat excluded: only an ignore region"
    );

    // A model with a raccoon class (all classes) is scored on it: no proxies for raccoon.
    let mut labels = crate::model::classes::coco80();
    labels.push("raccoon".into());
    let all = ClassMap::all_classes(&labels);
    let (mapped, eval, _) = eval_input(&all, Some(&scored), &gt, &preds);
    assert_eq!(
        mapped[0].as_ref().map(|g| g.label.as_str()),
        Some("raccoon")
    );
    assert_eq!(
        eval.gt.len(),
        4,
        "raccoon + dog + opossum's dog/cat regions"
    );
    // Models without animal classes get no regions; existing labels are not wildlife.
    let ipcam = ClassMap::for_model(&["person".into(), "vehicle".into()]);
    assert!(ipcam.wildlife_ignore("raccoon").is_empty());
    for l in [
        "dog",
        "teddy bear",
        "baseball bat",
        "person",
        "mouse",
        "car",
    ] {
        assert!(!metrics::is_wildlife(l), "{l}");
    }
    for l in [
        "mountain_lion",
        "Striped Skunk",
        "Eastern Gray Squirrel",
        "animal",
        "black bear",
    ] {
        assert!(metrics::is_wildlife(l), "{l}");
    }
}

/// B1: a class a frame's dataset does not label is out of that frame's alert counts. A
/// vehicle-only set (bmd45-cctv: no person labels) adds no "frames without a person", and a
/// set that labels none of the model's classes adds no empty frame.
#[test]
fn alert_counts_skip_classes_the_dataset_does_not_label() {
    let g = |l: &str, b: [f32; 4]| GtBox {
        label: l.into(),
        bbox: b,
        ignore: false,
        crowd: false,
    };
    let p = |l: &str, c: f32, b: [f32; 4]| PredBox {
        label: l.into(),
        confidence: c,
        bbox: b,
        window: None,
    };
    let a = [0.0, 0.0, 100.0, 100.0];
    let b = [300.0, 0.0, 400.0, 100.0];
    let coco = ClassMap::for_model(&crate::model::classes::coco80());
    let vehicles: Vec<String> = ["car", "bus", "truck"].map(String::from).to_vec();
    let packages: Vec<String> = vec!["package".into()];
    let inputs = [
        // Vehicle-only set: a car, found; a person detection (not labelled there).
        eval_input(
            &coco,
            Some(&vehicles),
            &[g("car", a)],
            &[p("car", 0.9, a), p("person", 0.9, b)],
        )
        .1,
        // Vehicle-only set, no vehicle: empty for car / bus / truck only.
        eval_input(&coco, Some(&vehicles), &[], &[p("person", 0.8, b)]).1,
        // A set that labels none of the scored classes: in no count.
        eval_input(&coco, Some(&packages), &[], &[p("car", 0.9, a)]).1,
        // Every label scored: a car and a stray person detection, a false person alert.
        eval_input(
            &coco,
            None,
            &[g("car", a)],
            &[p("car", 0.9, a), p("person", 0.7, b)],
        )
        .1,
    ];
    let s = metrics::evaluate(&inputs, &coco.classes, 0.5);
    let person = s.class_alert("person").unwrap();
    assert_eq!((person.frames_without, person.alerts), (1, 1), "{person:?}");
    let car = s.class_alert("car").unwrap();
    assert_eq!((car.frames_without, car.alerts), (1, 0), "{car:?}");
    // The dog is labelled by the last set only.
    let dog = s.class_alert("dog").unwrap();
    assert_eq!(dog.frames_without, 1, "{dog:?}");
    assert_eq!((s.empty_frames, s.empty_frame_alerts), (Some(1), Some(0)));
}

/// The run's empty-frame false alerts ([`metrics::AlertStats`], Summary) and the sweep's
/// ([`metrics::ThresholdPoint::false_alerts`], `recall_at_fa`) count the same frames at
/// every threshold, sets with and without `scored_labels` mixed, ignore regions included.
#[test]
fn alert_stats_and_the_sweep_count_the_same_false_alerts() {
    use metrics::{AlertStats, Breakpoints, SweepImage, SweepScope};
    let mut seed: u64 = 7;
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as f32 / (1u64 << 31) as f32
    };
    let coco = ClassMap::for_model(&crate::model::classes::coco80());
    let labels = ["person", "car", "dog"];
    let vehicles: Vec<String> = vec!["car".into(), "truck".into()];
    let mut evals = Vec::new();
    let mut sweep = Vec::new();
    for i in 0..200 {
        let mut gt = Vec::new();
        let mut preds = Vec::new();
        for k in 0..3 {
            let x = k as f32 * 200.0;
            let b = [x, 0.0, x + 100.0, 100.0];
            let l = labels[(rnd() * 3.0) as usize % 3];
            let r = rnd();
            if r < 0.3 {
                gt.push(GtBox {
                    label: l.into(),
                    bbox: b,
                    ignore: rnd() < 0.3,
                    crowd: false,
                });
            }
            if rnd() < 0.6 {
                preds.push(PredBox {
                    label: labels[(rnd() * 3.0) as usize % 3].into(),
                    confidence: 0.05 + rnd() * 0.95,
                    bbox: [x + 2.0, 0.0, x + 100.0, 100.0],
                    window: None,
                });
            }
        }
        let scored = (i % 3 == 0).then_some(vehicles.as_slice());
        let (_, e, allowed) = eval_input(&coco, scored, &gt, &preds);
        let fc = frame_classes(&coco, allowed.as_deref());
        sweep.push(SweepImage::of(&e).with_frames(&e, &fc));
        evals.push(e);
    }
    let refs: Vec<&SweepImage> = sweep.iter().collect();
    let bp = Breakpoints::new(&refs, SweepScope::All);
    for t in threshold::grid() {
        let a = AlertStats::of(&evals, &coco.classes, t);
        let f = bp.false_alerts_at(t).unwrap();
        assert_eq!(
            (a.empty_frames, a.empty_frame_alerts),
            (f.empty_frames, f.alerts),
            "t {t}"
        );
    }
    assert!(bp.false_alerts_at(0.05).unwrap().alerts > 0);
}

/// B10 for results of older versions: a relative score whose references name the model
/// itself is no accuracy when re-graded.
#[test]
fn old_scores_on_own_labels_are_recognized() {
    let acc = |relative: bool, gt: &str| AccuracyReport {
        ground_truth: gt.into(),
        relative,
        classes: vec![],
        threshold: 0.5,
        overall: Summary::default(),
        by_dataset: vec![],
        by_tag: vec![],
        all_classes: None,
        sweep: None,
        frame_roc: None,
    };
    let own = acc(
        true,
        "relative to RT-DETRv2-X on openvino:cpu, not ground truth",
    );
    assert!(own.scored_on_own_labels("rt-detrv2-x"));
    assert!(!own.scored_on_own_labels("yolo26s"));
    let two = acc(
        true,
        "relative to a on openvino:cpu, b on ort:cpu, not ground truth",
    );
    assert!(two.scored_on_own_labels("b") && !two.scored_on_own_labels("c"));
    assert!(!acc(false, "ground truth").scored_on_own_labels("rt-detrv2-x"));
    // Only a whole description counts (the trailing ", not ground truth" is required here).
    assert!(
        !acc(true, "relative to RT-DETRv2-X on openvino:cpu").scored_on_own_labels("rt-detrv2-x")
    );
    // QA-027: the reference's As served and variant results are its own too.
    assert!(own.scored_on_own_labels("rt-detrv2-x+served"));
    assert!(own.scored_on_own_labels("RT-DETRv2-X.onnx+filters"));
}

/// QA-027 / QA-143: B10 covers every result of the reference model (As served, `--variants`),
/// and no other model whose name merely starts with it.
#[test]
fn own_labels_cover_served_and_variant_names() {
    let r = "m on openvino:cpu";
    for own in [
        "m",
        "M.onnx",
        "m+served",
        "M.onnx+filters",
        "m+pre:clahe:2,8",
    ] {
        assert!(is_reference(r, own), "{own}");
    }
    for other in ["mm+served", "mm", "m+blur", "n+served"] {
        assert!(!is_reference(r, other), "{other}");
    }
}
