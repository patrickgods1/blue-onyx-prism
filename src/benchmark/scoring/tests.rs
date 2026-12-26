//! Tests of the accuracy scoring ([`super`]): real and pseudo ground truth, the reference and its
//! own labels, tags, scenes, held-out frames and the reference device.

use super::super::run::{Sample, image_run};
use super::*;
use crate::model::ModelFamilyKind;

/// A selection with these (spec, runnable) options.
fn selection_of(opts: &[(&str, bool)]) -> Selection {
    let options: Vec<_> = opts
        .iter()
        .map(|&(s, runnable)| crate::backend::select::DeviceOption {
            spec: dev(s),
            label: s.to_string(),
            runnable,
            reason: (!runnable).then(|| "not runnable".to_string()),
            download: None,
            after_restart: false,
        })
        .collect();
    let auto = options
        .iter()
        .filter(|o| o.runnable)
        .map(|o| o.spec)
        .collect();
    Selection {
        options,
        auto,
        auto_measured: false,
    }
}

fn dev(s: &str) -> Device {
    *spec::parse(s).unwrap().device().unwrap()
}

fn machine() -> Selection {
    selection_of(&[
        ("openvino:gpu.0", false),
        ("openvino:gpu.1", true),
        ("ort:directml:0", true),
        ("openvino:cpu", true),
        ("ort:cpu", true),
    ])
}

#[test]
fn pseudo_gt_device_without_limit_is_cpu() {
    let sel = machine();
    assert_eq!(pseudo_gt_device(&sel, None), Some(Device::OPENVINO_CPU));
    assert_eq!(
        pseudo_gt_device(&sel, Some(&[])),
        Some(Device::OPENVINO_CPU)
    );
    // No runnable CPU and no limit: nothing (never a GPU by surprise).
    let gpu_only = selection_of(&[("openvino:gpu.1", true), ("openvino:cpu", false)]);
    assert_eq!(pseudo_gt_device(&gpu_only, None), None);
}

#[test]
fn pseudo_gt_device_gpu_only_list_takes_first_runnable_listed() {
    let sel = machine();
    let list = [
        dev("openvino:gpu.0"),
        dev("ort:directml:0"),
        dev("openvino:gpu.1"),
    ];
    assert_eq!(
        pseudo_gt_device(&sel, Some(&list)),
        Some(dev("ort:directml:0"))
    );
    let list = [dev("openvino:gpu.1"), dev("ort:directml:0")];
    assert_eq!(
        pseudo_gt_device(&sel, Some(&list)),
        Some(dev("openvino:gpu.1"))
    );
}

#[test]
fn pseudo_gt_device_prefers_a_listed_cpu() {
    let sel = machine();
    let list = [dev("openvino:gpu.1"), dev("ort:cpu")];
    assert_eq!(pseudo_gt_device(&sel, Some(&list)), Some(dev("ort:cpu")));
    let list = [dev("ort:cpu"), dev("openvino:cpu")];
    assert_eq!(
        pseudo_gt_device(&sel, Some(&list)),
        Some(Device::OPENVINO_CPU)
    );
    // A listed CPU that cannot run falls back to the listed GPU, not another CPU.
    let sel = selection_of(&[
        ("openvino:gpu.1", true),
        ("openvino:cpu", false),
        ("ort:cpu", true),
    ]);
    let list = [dev("openvino:cpu"), dev("openvino:gpu.1")];
    assert_eq!(
        pseudo_gt_device(&sel, Some(&list)),
        Some(dev("openvino:gpu.1"))
    );
}

#[test]
fn pseudo_gt_device_nothing_runnable_is_none() {
    let sel = machine();
    let list = [dev("openvino:gpu.0"), dev("ort:cuda:0")];
    assert_eq!(pseudo_gt_device(&sel, Some(&list)), None);
    let msg = no_pseudo_gt_device(Some(&list));
    assert!(msg.contains("openvino:gpu.0, ort:cuda:0"), "{msg}");
    assert!(no_pseudo_gt_device(None).contains("CPU"));
}

/// A score over synthetic per-image predictions: ground truth, pseudo ground truth and the
/// drill-down flags.
#[test]
fn scoring_real_and_pseudo_ground_truth() {
    let mut set = ImageSet::sample();
    set.id = "real".into();
    set.ground_truth = GroundTruth::Manifest;
    set.images[0].gt = Some(vec![
        GtBox {
            label: "dog".into(),
            bbox: [0.0, 0.0, 100.0, 100.0],
            ignore: false,
            crowd: false,
        },
        GtBox {
            label: "umbrella".into(),
            bbox: [0.0, 0.0, 10.0, 10.0],
            ignore: false,
            crowd: false,
        },
        GtBox {
            label: "car".into(),
            bbox: [300.0, 300.0, 400.0, 400.0],
            ignore: false,
            crowd: false,
        },
    ]);
    let mut pseudo = set.clone();
    pseudo.id = "pseudo".into();
    pseudo.ground_truth = GroundTruth::Pseudo("ref on openvino:cpu".into());
    let job = Job {
        name: "m".into(),
        path: "m.onnx".into(),
        family: ModelFamilyKind::Yolo5,
        classes: crate::model::classes::coco80(),
        device: "auto".into(),
        gpu_precision: None,
        confidence_threshold: None,
        object_filter: None,
        variant: None,
        concurrency: None,
        device_thresholds: Default::default(),
    };
    let pred = |l: &str, c: f32, b: [f32; 4]| PredBox {
        label: l.into(),
        confidence: c,
        bbox: b,
        window: None,
    };
    let eval = vec![
        pred("dog", 0.9, [1.0, 1.0, 100.0, 100.0]),
        pred("person", 0.2, [500.0, 0.0, 600.0, 100.0]),
    ];
    let stored = |e: &[PredBox]| {
        e.iter()
            .filter(|p| p.confidence >= 0.5)
            .map(|p| ImagePred {
                label: p.label.clone(),
                confidence: p.confidence,
                bbox: p.bbox,
                tp: None,
            })
            .collect::<Vec<_>>()
    };
    let all = vec![(&set, &set.images[0]), (&pseudo, &pseudo.images[0])];
    let mut per_image: Vec<ImageRun> = all
        .iter()
        .map(|(s, i)| ImageRun {
            set: s.id.clone(),
            file: i.file.clone(),
            total_ms: 1.0,
            infer_ms: 1.0,
            preds: stored(&eval),
            gt_matched: vec![],
            counts: None,
            scene: None,
        })
        .collect();
    let (acc, note) = score(
        &job,
        &all,
        &mut per_image,
        &[eval.clone(), eval],
        0.5,
        Default::default(),
    );
    assert!(note.is_none());
    let acc = acc.unwrap();
    // Real ground truth wins for the overall score.
    assert!(!acc.relative);
    assert_eq!(acc.ground_truth, "ground truth");
    assert_eq!(acc.overall.images, 1);
    assert_eq!(
        (
            acc.overall.counts.tp,
            acc.overall.counts.fp,
            acc.overall.counts.fn_
        ),
        (1, 0, 1)
    );
    // dog AP 1, car AP 0 -> 0.5.
    assert!((acc.overall.ap50.unwrap() - 0.5).abs() < 1e-12);
    assert_eq!(acc.by_dataset.len(), 2);
    assert!(acc.by_dataset[1].relative);
    assert!(acc.by_tag.iter().any(|t| t.key.starts_with("res:")));
    // Drill-down: the dog is a TP, the umbrella is not scored, the car is missed.
    assert_eq!(per_image[0].preds[0].tp, Some(true));
    assert_eq!(per_image[0].gt_matched, [Some(true), None, Some(false)]);

    // Pseudo only: relative, labelled with the reference.
    let all = vec![(&pseudo, &pseudo.images[0])];
    let mut pi = vec![per_image[1].clone()];
    let ev = vec![pred("dog", 0.9, [1.0, 1.0, 100.0, 100.0])];
    let (acc, _) = score(&job, &all, &mut pi, &[ev], 0.5, Default::default());
    let acc = acc.unwrap();
    assert!(acc.relative);
    assert_eq!(
        acc.ground_truth,
        "relative to ref on openvino:cpu, not ground truth"
    );

    // No scored classes / no ground truth.
    let pkg = Job {
        classes: vec!["package".into()],
        ..job.clone()
    };
    let (acc, note) = score(&pkg, &all, &mut pi, &[vec![]], 0.5, Default::default());
    assert!(acc.is_none() && note.unwrap().contains("CCTV"));
    let bare = ImageSet::sample();
    let all = vec![(&bare, &bare.images[0])];
    let (acc, note) = score(&job, &all, &mut pi, &[vec![]], 0.5, Default::default());
    assert!(acc.is_none() && note.unwrap().contains("no ground truth"));
}

/// B10: the reference model's detections are the labels of a pseudo-ground-truth set, so
/// it is never scored on that set: alone, it gets no accuracy (a note says why); beside a
/// set with real ground truth, the pseudo set is left out of every breakdown.
#[test]
fn the_reference_is_not_scored_against_its_own_labels() {
    let mut real = ImageSet::sample();
    real.id = "real".into();
    real.ground_truth = GroundTruth::Manifest;
    real.images[0].gt = Some(vec![GtBox {
        label: "dog".into(),
        bbox: [0.0, 0.0, 100.0, 100.0],
        ignore: false,
        crowd: false,
    }]);
    let mut pseudo = real.clone();
    pseudo.id = "pseudo".into();
    pseudo.ground_truth = GroundTruth::Pseudo("Ref-Model on openvino:cpu".into());
    let job = Job {
        name: "ref-model".into(),
        path: "m.onnx".into(),
        family: ModelFamilyKind::Yolo5,
        classes: crate::model::classes::coco80(),
        device: "auto".into(),
        gpu_precision: None,
        confidence_threshold: None,
        object_filter: None,
        variant: None,
        concurrency: None,
        device_thresholds: Default::default(),
    };
    let eval = vec![PredBox {
        label: "dog".into(),
        confidence: 0.9,
        bbox: [1.0, 1.0, 100.0, 100.0],
        window: None,
    }];
    let run = |s: &ImageSet| ImageRun {
        set: s.id.clone(),
        file: s.images[0].file.clone(),
        total_ms: 1.0,
        infer_ms: 1.0,
        preds: vec![],
        gt_matched: vec![],
        counts: None,
        scene: None,
    };
    // Alone: nothing to score it against.
    let all = vec![(&pseudo, &pseudo.images[0])];
    let mut pi = vec![run(&pseudo)];
    let (acc, note) = score(
        &job,
        &all,
        &mut pi,
        std::slice::from_ref(&eval),
        0.5,
        Default::default(),
    );
    assert!(acc.is_none(), "{acc:?}");
    let note = note.unwrap();
    assert!(note.contains("own detections"), "{note}");
    assert_eq!(reference_sets(&job.name, &all), ["pseudo"]);
    // Another model is scored on it as before (relative).
    let other = Job {
        name: "other".into(),
        ..job.clone()
    };
    let (acc, _) = score(
        &other,
        &all,
        &mut pi,
        std::slice::from_ref(&eval),
        0.5,
        Default::default(),
    );
    assert!(acc.unwrap().relative);
    assert!(reference_sets(&other.name, &all).is_empty());
    // Beside real ground truth: the pseudo set is in no breakdown or curve.
    let all = vec![(&real, &real.images[0]), (&pseudo, &pseudo.images[0])];
    let mut pi = vec![run(&real), run(&pseudo)];
    let (acc, _) = score(
        &job,
        &all,
        &mut pi,
        &[eval.clone(), eval],
        0.5,
        Default::default(),
    );
    let acc = acc.unwrap();
    assert!(!acc.relative);
    let ids: Vec<&str> = acc.by_dataset.iter().map(|b| b.key.as_str()).collect();
    assert_eq!(ids, ["real"]);
    let sweep = acc.sweep.unwrap();
    assert!(sweep.by_dataset.iter().all(|c| c.key != "pseudo"));
}

/// QA-027 / QA-143: the reference model's As served and `--variants` jobs (named
/// `<model>+served`, `<model>+<variant>`) are its own detections on the pseudo set too: alone
/// there, they get no accuracy.
#[test]
fn served_and_variant_jobs_of_the_reference_are_not_scored_on_its_labels() {
    let mut pseudo = ImageSet::sample();
    pseudo.id = "pseudo".into();
    pseudo.ground_truth = GroundTruth::Pseudo("Ref-Model on openvino:cpu".into());
    pseudo.images[0].gt = Some(vec![GtBox {
        label: "dog".into(),
        bbox: [0.0, 0.0, 100.0, 100.0],
        ignore: false,
        crowd: false,
    }]);
    let all = vec![(&pseudo, &pseudo.images[0])];
    let job = |name: &str| Job {
        name: name.into(),
        path: "m.onnx".into(),
        family: ModelFamilyKind::Yolo5,
        classes: crate::model::classes::coco80(),
        device: "auto".into(),
        gpu_precision: None,
        confidence_threshold: None,
        object_filter: None,
        variant: None,
        concurrency: None,
        device_thresholds: Default::default(),
    };
    let eval = vec![PredBox {
        label: "dog".into(),
        confidence: 0.9,
        bbox: [1.0, 1.0, 100.0, 100.0],
        window: None,
    }];
    for name in ["ref-model+served", "Ref-Model.onnx+filters"] {
        let j = job(name);
        assert_eq!(reference_sets(&j.name, &all), ["pseudo"], "{name}");
        let mut pi = vec![ImageRun {
            set: pseudo.id.clone(),
            file: pseudo.images[0].file.clone(),
            total_ms: 1.0,
            infer_ms: 1.0,
            preds: vec![],
            gt_matched: vec![],
            counts: None,
            scene: None,
        }];
        let (acc, note) = score(
            &j,
            &all,
            &mut pi,
            std::slice::from_ref(&eval),
            0.5,
            Default::default(),
        );
        assert!(acc.is_none(), "{name}: {acc:?}");
        assert!(note.unwrap().contains("own detections"), "{name}");
    }
    assert!(reference_sets("ref-modelx+served", &all).is_empty());
}

#[test]
fn scored_labels_limit_a_set() {
    // A vehicles-only set: the person prediction is neither TP nor FP, person ground truth
    // is not a miss.
    let mut set = ImageSet::sample();
    set.ground_truth = GroundTruth::Manifest;
    set.scored_labels = Some(vec!["car".into(), "motorbike".into()]);
    set.images[0].gt = Some(vec![
        GtBox {
            label: "car".into(),
            bbox: [0.0, 0.0, 100.0, 100.0],
            ignore: false,
            crowd: false,
        },
        GtBox {
            label: "person".into(),
            bbox: [200.0, 0.0, 300.0, 100.0],
            ignore: false,
            crowd: false,
        },
    ]);
    let job = Job {
        name: "m".into(),
        path: "m.onnx".into(),
        family: ModelFamilyKind::Yolo5,
        classes: crate::model::classes::coco80(),
        device: "auto".into(),
        gpu_precision: None,
        confidence_threshold: None,
        object_filter: None,
        variant: None,
        concurrency: None,
        device_thresholds: Default::default(),
    };
    let p = |l: &str, b: [f32; 4]| PredBox {
        label: l.into(),
        confidence: 0.9,
        bbox: b,
        window: None,
    };
    let eval = vec![
        p("car", [0.0, 0.0, 100.0, 100.0]),
        p("person", [500.0, 0.0, 600.0, 100.0]),
        // A low-confidence false positive: only in the threshold curve below 0.5.
        PredBox {
            confidence: 0.3,
            ..p("car", [700.0, 0.0, 800.0, 100.0])
        },
    ];
    let all = vec![(&set, &set.images[0])];
    let mut pi = vec![ImageRun {
        set: set.id.clone(),
        file: "f".into(),
        total_ms: 1.0,
        infer_ms: 1.0,
        preds: eval
            .iter()
            .map(|e| ImagePred {
                label: e.label.clone(),
                confidence: e.confidence,
                bbox: e.bbox,
                tp: None,
            })
            .collect(),
        gt_matched: vec![],
        counts: None,
        scene: None,
    }];
    let (acc, _) = score(&job, &all, &mut pi, &[eval], 0.5, Default::default());
    let acc = acc.unwrap();
    assert_eq!(
        (
            acc.overall.counts.tp,
            acc.overall.counts.fp,
            acc.overall.counts.fn_
        ),
        (1, 0, 0)
    );
    assert_eq!(pi[0].preds[1].tp, None);
    assert_eq!(pi[0].gt_matched, [Some(true), None]);
    // All-class AP is reported for a COCO model (more classes than the CCTV ones).
    let all_c = acc.all_classes.unwrap();
    assert_eq!(all_c.classes, 1);
    assert!((all_c.ap50.unwrap() - 1.0).abs() < 1e-12);

    // Threshold sweep: the person prediction and person object are out of scope.
    let sw = acc.sweep.unwrap();
    assert_eq!(sw.configured, 0.5);
    let at = |t: f32| {
        let p = sw.overall.points.iter().find(|p| p.threshold == t).unwrap();
        (p.counts.tp, p.counts.fp, p.counts.fn_)
    };
    assert_eq!(at(0.25), (1, 1, 0));
    assert_eq!(at(0.5), (1, 0, 0));
    assert_eq!(at(0.95), (0, 0, 1));
    assert_eq!(sw.overall.gt, 1);
    assert_eq!(sw.overall.configured.counts, acc.overall.counts);
    assert_eq!(sw.by_dataset.len(), 1);
    let classes: Vec<&str> = sw.per_class.iter().map(|c| c.key.as_str()).collect();
    assert_eq!(classes, ["car"]);
    assert!(!sw.overall.exact.is_empty());
    // F1 1 for thresholds in (0.3, 0.9]: grid 0.31 ..= 0.90, the lower middle of 60.
    let best = sw.overall.best(threshold::Objective::F1).unwrap();
    assert_eq!(best.exact_threshold, Some(0.9));
    assert_eq!(best.plateau, Some([0.31, 0.9]));
    assert_eq!(best.threshold, 0.6);
    assert_eq!(best.point.f1, Some(1.0));
    // Every standard objective but Youden has a pick: one sample per frame, and the only
    // frame has a car (the pooled samples had its motorcycle class as a negative).
    assert_eq!(sw.overall.picks.len(), 3);
    assert!(sw.overall.picks.iter().all(|p| p.objective != "youden"));
    // Frame samples only for the set's scored labels: person is not a sample at all.
    let roc = acc.frame_roc.as_ref().unwrap();
    let keys: Vec<(&str, usize, usize)> = roc
        .per_class
        .iter()
        .map(|c| (c.class.as_str(), c.positives, c.negatives))
        .collect();
    assert_eq!(keys, [("car", 1, 0), ("motorcycle", 0, 1)]);
    // One-sided per class: undefined, so no macro AUC.
    assert_eq!(roc.auc, None);
}

/// A custom model trained on the default review classes, on its held-out set (a folder set
/// whose scored labels are the export's classes): every tag lists the recall of each class
/// with ground truth, the wildlife classes the CCTV scoring leaves out included, while the
/// AP of the tag and of the run stays on the CCTV classes. Datasets get no per-class list.
#[test]
fn tags_carry_recall_of_every_class_custom_animals_included() {
    let classes: Vec<String> = crate::collect::config::DEFAULT_CLASSES
        .map(String::from)
        .to_vec();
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
    let mut set = ImageSet::sample();
    set.id = "heldout-m".into();
    set.ground_truth = GroundTruth::Manifest;
    set.scored_labels = Some(classes.clone());
    let tags = |scene: &str| -> Vec<String> {
        [
            format!("heldout:{scene}"),
            "heldout:all".into(),
            "heldout:cam:back".into(),
            format!("heldout:camscene:{scene}:back"),
        ]
        .to_vec()
    };
    let mut night = set.images[0].clone();
    night.tags = tags("night");
    night.gt = Some(vec![
        g("person", [0.0, 0.0, 100.0, 200.0]),
        g("raccoon", [300.0, 300.0, 360.0, 340.0]),
        g("fox", [500.0, 300.0, 580.0, 360.0]),
    ]);
    let mut ir = set.images[0].clone();
    ir.tags = tags("ir");
    ir.gt = Some(vec![
        g("raccoon", [0.0, 0.0, 60.0, 40.0]),
        g("opossum", [200.0, 200.0, 260.0, 240.0]),
        g("bird", [400.0, 0.0, 420.0, 20.0]),
    ]);
    set.images = vec![night, ir];
    let preds = vec![
        vec![
            p("person", 0.9, [0.0, 0.0, 100.0, 200.0]),
            p("raccoon", 0.8, [300.0, 300.0, 360.0, 340.0]),
            // The fox called a cat: a missed fox (and a false cat).
            p("cat", 0.7, [500.0, 300.0, 580.0, 360.0]),
        ],
        vec![
            p("opossum", 0.6, [200.0, 200.0, 260.0, 240.0]),
            p("bird", 0.9, [400.0, 0.0, 420.0, 20.0]),
            // Below the threshold: the raccoon is missed.
            p("raccoon", 0.2, [0.0, 0.0, 60.0, 40.0]),
        ],
    ];
    let job = Job {
        name: "custom".into(),
        path: "custom.onnx".into(),
        family: ModelFamilyKind::Yolo8,
        classes,
        device: "auto".into(),
        gpu_precision: None,
        confidence_threshold: None,
        object_filter: None,
        variant: None,
        concurrency: None,
        device_thresholds: Default::default(),
    };
    let all: Vec<_> = set.images.iter().map(|i| (&set, i)).collect();
    let mut pi: Vec<ImageRun> = all
        .iter()
        .map(|(s, i)| ImageRun {
            set: s.id.clone(),
            file: i.file.clone(),
            total_ms: 1.0,
            infer_ms: 1.0,
            preds: vec![],
            gt_matched: vec![],
            counts: None,
            scene: None,
        })
        .collect();
    let (acc, note) = score(&job, &all, &mut pi, &preds, 0.5, Default::default());
    assert!(note.is_none());
    let acc = acc.unwrap();
    let cells = |key: &str| -> BTreeMap<String, (usize, usize)> {
        acc.by_tag
            .iter()
            .find(|b| b.key == key)
            .unwrap()
            .per_class
            .iter()
            .map(|c| (c.class.clone(), (c.gt, c.missed)))
            .collect()
    };
    let want = |v: &[(&str, usize, usize)]| -> BTreeMap<String, (usize, usize)> {
        v.iter()
            .map(|&(c, gt, m)| (c.to_string(), (gt, m)))
            .collect()
    };
    let every = want(&[
        ("person", 1, 0),
        ("raccoon", 2, 1),
        ("fox", 1, 1),
        ("opossum", 1, 0),
        ("bird", 1, 0),
    ]);
    assert_eq!(cells("heldout:all"), every);
    assert_eq!(cells("heldout:cam:back"), every);
    assert_eq!(
        cells("heldout:night"),
        want(&[("person", 1, 0), ("raccoon", 1, 0), ("fox", 1, 1)])
    );
    assert_eq!(
        cells("heldout:camscene:ir:back"),
        want(&[("raccoon", 1, 1), ("opossum", 1, 0), ("bird", 1, 0)])
    );
    let racc = acc.by_tag[0]
        .per_class
        .iter()
        .find(|c| c.class == "raccoon")
        .cloned();
    assert!(racc.is_some_and(|c| c.recall() == Some(0.5)));
    // The AP of the run and of each tag stays on the CCTV classes.
    assert_eq!(
        acc.classes,
        [
            "person",
            "bicycle",
            "car",
            "motorcycle",
            "truck",
            "dog",
            "cat",
            "bird"
        ]
    );
    let tag = acc.by_tag.iter().find(|b| b.key == "heldout:all").unwrap();
    assert_eq!(tag.gt, 2, "person and bird: the CCTV classes with objects");
    assert!(acc.all_classes.is_some());
    assert!(acc.by_dataset.iter().all(|b| b.per_class.is_empty()));
    // The tag tables leave the per-camera held-out tags out.
    let shown: Vec<&str> = acc.shown_tags().iter().map(|b| b.key.as_str()).collect();
    assert!(shown.contains(&"heldout:all") && shown.contains(&"heldout:night"));
    assert!(
        shown.iter().all(|k| !k.starts_with("heldout:cam")),
        "{shown:?}"
    );
    assert!(acc.by_tag.iter().any(|b| b.key == "heldout:cam:back"));
    // Round trip, and a breakdown of an older version without the field parses.
    let j = serde_json::to_value(tag).unwrap();
    assert!(j["per_class"].as_array().is_some_and(|a| a.len() == 5));
    let back: Breakdown = serde_json::from_value(j).unwrap();
    assert_eq!(&back, tag);
    let mut old = serde_json::to_value(tag).unwrap();
    old.as_object_mut().unwrap().remove("per_class");
    let old: Breakdown = serde_json::from_value(old).unwrap();
    assert!(old.per_class.is_empty());
    assert!(
        !serde_json::to_string(&old).unwrap().contains("per_class"),
        "an empty list is not written"
    );
}

/// Frame-level ROC through scoring: an IPcam-style model (person + vehicle group), ignore
/// regions, and a vehicles-only set.
#[test]
fn frame_roc_through_scoring() {
    let g = |l: &str, ignore: bool| GtBox {
        label: l.into(),
        bbox: [0.0, 0.0, 100.0, 100.0],
        ignore,
        crowd: false,
    };
    let p = |l: &str, c: f32| PredBox {
        label: l.into(),
        confidence: c,
        bbox: [0.0, 0.0, 100.0, 100.0],
        window: None,
    };
    let img = |file: &str, gt: Vec<GtBox>| images::SetImage {
        file: file.into(),
        path: None,
        width: 640,
        height: 480,
        tags: vec!["night".into()],
        gt: Some(gt),
    };
    let mut set = ImageSet::sample();
    set.id = "s".into();
    set.ground_truth = GroundTruth::Manifest;
    set.images = vec![
        img("a", vec![g("person", false), g("truck", false)]), // person+, vehicle+ (truck)
        img("b", vec![g("car", false)]),                       // person-, vehicle+
        img("c", vec![]),                                      // person-, vehicle-
        img("d", vec![g("person", true)]),                     // person excluded, vehicle-
    ];
    // Vehicles-only set: person is not annotated there, so never a negative.
    let mut cars = set.clone();
    cars.id = "cars".into();
    cars.scored_labels = Some(vec!["car".into(), "truck".into(), "bus".into()]);
    cars.images = vec![img("e", vec![g("bus", false)]), img("f", vec![])];
    let job = Job {
        name: "ipcam".into(),
        path: "m.onnx".into(),
        family: ModelFamilyKind::Yolo5,
        classes: vec!["person".into(), "vehicle".into(), "unknown".into()],
        device: "auto".into(),
        gpu_precision: None,
        confidence_threshold: None,
        object_filter: None,
        variant: None,
        concurrency: None,
        device_thresholds: Default::default(),
    };
    let eval = vec![
        vec![p("person", 0.9), p("vehicle", 0.4)],
        vec![p("person", 0.6), p("vehicle", 0.8)],
        vec![p("vehicle", 0.5)],
        vec![p("person", 0.95)],
        vec![p("person", 0.99), p("vehicle", 0.7)],
        vec![p("person", 0.99), p("vehicle", 0.2)],
    ];
    let all: Vec<(&ImageSet, &images::SetImage)> = set
        .images
        .iter()
        .map(|i| (&set, i))
        .chain(cars.images.iter().map(|i| (&cars, i)))
        .collect();
    let mut pi: Vec<ImageRun> = all
        .iter()
        .map(|(s, i)| ImageRun {
            set: s.id.clone(),
            file: i.file.clone(),
            total_ms: 1.0,
            infer_ms: 1.0,
            preds: vec![],
            gt_matched: vec![],
            counts: None,
            scene: None,
        })
        .collect();
    let (acc, _) = score(
        &job,
        &all,
        &mut pi,
        &eval,
        0.5,
        threshold::Objective::Youden,
    );
    let acc = acc.unwrap();
    let roc = acc.frame_roc.clone().unwrap();
    // person: positives {a .9}; negatives {b .6, c 0}; d excluded (ignore only); the cars
    // set has no person samples -> AUC 1.
    let person = &roc.per_class[0];
    assert_eq!((person.positives, person.negatives), (1, 2));
    assert_eq!(person.auc, Some(1.0));
    // vehicle: positives {a .4, b .8, e .7}; negatives {c .5, d 0, f .2}:
    // pairs won: .4>{0,.2} 2, .8>all 3, .7>all 3 -> 8 / 9.
    let vehicle = &roc.per_class[1];
    assert_eq!((vehicle.positives, vehicle.negatives), (3, 3));
    assert!((vehicle.auc.unwrap() - 8.0 / 9.0).abs() < 1e-12);
    assert!((roc.auc.unwrap() - (1.0 + 8.0 / 9.0) / 2.0).abs() < 1e-12);
    assert!((acc.roc_auc().unwrap() - roc.auc.unwrap()).abs() < 1e-15);
    assert_eq!(
        acc.score(grade::AccuracyMetric::RocAuc),
        acc.roc_auc(),
        "the ROC AUC metric grades on the macro AUC"
    );
    // Per dataset and per tag.
    let s = acc.by_dataset.iter().find(|b| b.key == "s").unwrap();
    // s alone: person 1.0; vehicle positives {.4, .8} vs negatives {.5, 0}: 3 / 4.
    assert!((s.roc_auc.unwrap() - (1.0 + 0.75) / 2.0).abs() < 1e-12);
    assert!(
        acc.by_tag
            .iter()
            .any(|b| b.key == "night" && b.roc_auc.is_some())
    );
    // Sweep: pooled frame rates and a Youden pick; the curve ends at (1, 1).
    let sw = acc.sweep.as_ref().unwrap();
    let curve = &sw.roc.as_ref().unwrap().curve;
    assert_eq!(
        (curve.last().unwrap().tpr, curve.last().unwrap().fpr),
        (1.0, 1.0)
    );
    let f = sw.overall.configured.frame.unwrap();
    // At 0.5: positives a.person .9, b.vehicle .8, e.vehicle .7 alert, a.vehicle .4 does
    // not (3 of 4); negatives b.person .6, c.vehicle .5 alert (2 of 5).
    assert_eq!((f.tp, f.positives, f.fp, f.negatives), (3, 4, 2, 5));
    let y = sw.overall.best(threshold::Objective::Youden).unwrap();
    assert!(y.met);
    // Brute force over the grid: no threshold beats the pick's best value (per frame).
    let bp_best = y.exact_score.unwrap();
    for k in 5..=100 {
        let t = k as f32 / 100.0;
        let j = sw
            .overall
            .points
            .iter()
            .find(|p| (p.threshold - t).abs() < 1e-6)
            .and_then(|p| p.per_frame?.youden());
        if let Some(j) = j {
            assert!(j <= bp_best + 1e-12, "{t}: {j} > {bp_best}");
        }
    }
    // Per class curves carry the class AUC.
    let pc = sw.per_class.iter().find(|c| c.key == "vehicle").unwrap();
    assert!((pc.roc_auc.unwrap() - 8.0 / 9.0).abs() < 1e-12);
    // Group grids carry no frame rates (size); their configured points and picks do.
    assert!(
        pc.points
            .iter()
            .all(|p| p.frame.is_none() && p.per_frame.is_none() && p.false_alerts.is_none())
    );
    assert!(pc.configured.frame.is_some());
    assert!(
        sw.overall
            .points
            .iter()
            .all(|p| p.frame.is_some() && p.per_frame.is_some())
    );
}

/// The computed scene splits the run: each image's `scene:<scene>` breakdown beside the
/// manifest's tags, and the day / night / IR threshold curves by the computed scene, an
/// image without one (an older result) by its tags.
#[test]
fn the_computed_scene_splits_the_run() {
    use crate::image_stats::Scene;
    let img = |file: &str| images::SetImage {
        file: file.into(),
        path: None,
        width: 640,
        height: 480,
        tags: vec!["night".into()],
        gt: Some(vec![GtBox {
            label: "person".into(),
            bbox: [0.0, 0.0, 100.0, 100.0],
            ignore: false,
            crowd: false,
        }]),
    };
    let mut set = ImageSet::sample();
    set.id = "s".into();
    set.ground_truth = GroundTruth::Manifest;
    set.images = vec![img("a"), img("b"), img("c"), img("d")];
    let job = job_of(&["person".into()]);
    let eval: Vec<Vec<PredBox>> = (0..4)
        .map(|_| {
            vec![PredBox {
                label: "person".into(),
                confidence: 0.9,
                bbox: [0.0, 0.0, 100.0, 100.0],
                window: None,
            }]
        })
        .collect();
    let all: Vec<(&ImageSet, &images::SetImage)> = set.images.iter().map(|i| (&set, i)).collect();
    let scenes = [Some(Scene::Day), Some(Scene::Night), Some(Scene::Ir), None];
    let mut pi: Vec<ImageRun> = all
        .iter()
        .zip(scenes)
        .map(|((s, i), scene)| ImageRun {
            set: s.id.clone(),
            file: i.file.clone(),
            total_ms: 1.0,
            infer_ms: 1.0,
            preds: vec![],
            gt_matched: vec![],
            counts: None,
            scene,
        })
        .collect();
    let (acc, _) = score(&job, &all, &mut pi, &eval, 0.5, Default::default());
    let acc = acc.unwrap();
    let tag = |k: &str| acc.by_tag.iter().find(|b| b.key == k).map(|b| b.images);
    assert_eq!(tag("night"), Some(4), "the manifest's tag stays");
    assert_eq!(
        (tag("scene:day"), tag("scene:night"), tag("scene:ir")),
        (Some(1), Some(1), Some(1))
    );
    let sw = acc.sweep.unwrap();
    let curve = |k: &str| sw.by_tag.iter().find(|c| c.key == k).map(|c| c.images);
    // Night: b (computed) and d (tagged, no computed scene); day a, IR c.
    assert_eq!(
        (curve("day"), curve("night"), curve("ir")),
        (Some(1), Some(2), Some(1))
    );
}

/// The stored drill-down predictions are capped, but the pseudo ground truth run keeps
/// every reference detection, so a crowded image's 101st object is still ground truth
/// (BM-10).
#[test]
fn pseudo_ground_truth_keeps_every_reference_detection() {
    let set = ImageSet::sample();
    let img = &set.images[0];
    let n = MAX_STORED_PREDS + 50;
    // Confidences from 0.99 down to 0.30: some objects, the rest ignore regions.
    let predictions: Vec<Prediction> = (0..n)
        .map(|i| Prediction {
            x_min: i,
            y_min: 0,
            x_max: i + 10,
            y_max: 10,
            confidence: 0.99 - 0.69 * i as f32 / (n - 1) as f32,
            label: "person".into(),
        })
        .collect();
    let last = Sample {
        stages: [1.0; 4],
        predictions,
        eval: Vec::new(),
        scene: crate::image_stats::Scene::Day,
        routed: false,
    };
    let (capped, _) = image_run(&set, img, &last, &[4.0], &[1.0], MAX_STORED_PREDS);
    assert_eq!(capped.preds.len(), MAX_STORED_PREDS);
    let (all, _) = image_run(&set, img, &last, &[4.0], &[1.0], usize::MAX);
    assert_eq!(all.preds.len(), n);
    let gt = pseudo_gt_boxes(&all.preds);
    assert_eq!(gt.len(), n);
    let objects = gt.iter().filter(|g| !g.ignore).count();
    let expected = all
        .preds
        .iter()
        .filter(|p| p.confidence >= PSEUDO_GT_CONFIDENCE)
        .count();
    assert_eq!(objects, expected);
    assert!(
        gt.iter().any(|g| g.ignore),
        "low confidences are ignore regions"
    );
    assert!(gt.iter().all(|g| g.label == "person"));
}

/// A held-out-like set of two night images on camera `back`, tagged like the held-out
/// manifest plus a bare `date:` tag: image 1 person (found) and raccoon (found), image 2
/// raccoon (missed) and fox (called a cat).
fn heldout_pair(classes: &[String]) -> (ImageSet, Vec<Vec<PredBox>>) {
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
    let mut set = ImageSet::sample();
    set.id = "heldout-m".into();
    set.ground_truth = GroundTruth::Manifest;
    set.scored_labels = Some(classes.to_vec());
    let tags: Vec<String> = [
        "heldout:night",
        "heldout:all",
        "heldout:cam:back",
        "heldout:camscene:night:back",
        "date:2026-11-01",
        "camera:back",
    ]
    .map(String::from)
    .to_vec();
    let mut one = set.images[0].clone();
    one.tags = tags.clone();
    one.gt = Some(vec![
        g("person", [0.0, 0.0, 100.0, 200.0]),
        g("raccoon", [300.0, 300.0, 360.0, 340.0]),
    ]);
    let mut two = set.images[0].clone();
    two.tags = tags;
    two.gt = Some(vec![
        g("raccoon", [0.0, 0.0, 60.0, 40.0]),
        g("fox", [500.0, 300.0, 580.0, 360.0]),
    ]);
    set.images = vec![one, two];
    let preds = vec![
        vec![
            p("person", 0.9, [0.0, 0.0, 100.0, 200.0]),
            p("raccoon", 0.8, [300.0, 300.0, 360.0, 340.0]),
        ],
        vec![p("cat", 0.7, [500.0, 300.0, 580.0, 360.0])],
    ];
    (set, preds)
}

fn job_of(classes: &[String]) -> Job {
    Job {
        name: "custom".into(),
        path: "custom.onnx".into(),
        family: ModelFamilyKind::Yolo8,
        classes: classes.to_vec(),
        device: "auto".into(),
        gpu_precision: None,
        confidence_threshold: None,
        object_filter: None,
        variant: None,
        concurrency: None,
        device_thresholds: Default::default(),
    }
}

fn runs_of(set: &ImageSet) -> Vec<ImageRun> {
    set.images
        .iter()
        .map(|i| ImageRun {
            set: set.id.clone(),
            file: i.file.clone(),
            total_ms: 1.0,
            infer_ms: 1.0,
            preds: vec![],
            gt_matched: vec![],
            counts: None,
            scene: None,
        })
        .collect()
}

/// A model of CCTV classes only (no wider class map): the tags' per-class recall comes from
/// the scored classes themselves, and only on the held-out tags.
#[test]
fn per_class_of_a_cctv_only_model_uses_the_scored_classes() {
    let classes: Vec<String> = ["person", "cat"].map(String::from).to_vec();
    let (set, preds) = heldout_pair(&classes);
    let all: Vec<_> = set.images.iter().map(|i| (&set, i)).collect();
    let job = job_of(&classes);
    assert_eq!(
        ClassMap::all_classes(&job.classes).classes.len(),
        ClassMap::for_model(&job.classes).classes.len(),
        "no wider map"
    );
    let (acc, _) = score(
        &job,
        &all,
        &mut runs_of(&set),
        &preds,
        0.5,
        Default::default(),
    );
    let acc = acc.unwrap();
    assert!(acc.all_classes.is_none());
    let tag = |k: &str| acc.by_tag.iter().find(|b| b.key == k).unwrap();
    // The raccoon and the fox are wildlife ignore regions here, not misses.
    assert_eq!(
        tag("heldout:all").per_class,
        [ClassRecall::new("person", 1, 0)]
    );
    assert_eq!(
        tag("heldout:camscene:night:back").per_class,
        [ClassRecall::new("person", 1, 0)]
    );
    // Not on other tags.
    assert!(tag("date:2026-11-01").per_class.is_empty());
    assert!(tag("camera:back").per_class.is_empty());
}

/// A model without any CCTV class: no accuracy, the same note, and the held-out tags'
/// per-class recall from `tag_recall_only` (only on images with real ground truth, held-out
/// tags only).
#[test]
fn a_model_without_cctv_classes_still_gets_heldout_recall() {
    let classes: Vec<String> = ["raccoon", "opossum", "skunk", "fox"]
        .map(String::from)
        .to_vec();
    let (set, preds) = heldout_pair(&classes);
    let all: Vec<_> = set.images.iter().map(|i| (&set, i)).collect();
    let job = job_of(&classes);
    let (acc, note) = score(
        &job,
        &all,
        &mut runs_of(&set),
        &preds,
        0.5,
        Default::default(),
    );
    assert!(acc.is_none());
    assert_eq!(
        note.as_deref(),
        Some("the model has none of the scored CCTV classes")
    );
    let tags = tag_recall_only(&job, &all, &preds, 0.5);
    let keys: Vec<&str> = tags.iter().map(|t| t.key.as_str()).collect();
    assert_eq!(
        keys,
        [
            "heldout:all",
            "heldout:cam:back",
            "heldout:camscene:night:back",
            "heldout:night"
        ]
    );
    let all_tag = &tags[0];
    assert_eq!(all_tag.images, 2);
    assert_eq!(
        all_tag.per_class,
        [
            ClassRecall::new("raccoon", 2, 1),
            ClassRecall::new("fox", 1, 1)
        ]
    );
    // Pseudo ground truth is no recall.
    let mut pseudo = set.clone();
    pseudo.ground_truth = GroundTruth::Pseudo("ref".into());
    let all: Vec<_> = pseudo.images.iter().map(|i| (&pseudo, i)).collect();
    assert!(tag_recall_only(&job, &all, &preds, 0.5).is_empty());
    // A model with no class at all: nothing.
    assert!(tag_recall_only(&job_of(&[]), &all, &preds, 0.5).is_empty());
}
