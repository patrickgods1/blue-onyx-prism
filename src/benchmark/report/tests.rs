//! Tests of the benchmark results ([`super`]): the agreement of devices, merging, damaged and
//! unreadable files, the order of the rows, regrading and the stored sets.

use super::super::grade::Grade;
use super::super::images::{GroundTruth, SetKind};
use super::super::threshold::Objective;
use super::super::{Detection, RunResult};
use super::test_support::*;
use super::*;

/// QA-174: the one naming of a dropped entry (benchmark.json's lists and
/// benchmark-preds.json's `runs`).
#[test]
fn entry_names() {
    let v = |t: &str| serde_json::from_str::<serde_json::Value>(t).unwrap();
    assert_eq!(
        entry_name(3, &v(r#"{"model":"m","device":"ort:cpu"}"#)),
        "#3 ('m' on ort:cpu)"
    );
    assert_eq!(entry_name(1, &v(r#"{"model":"m"}"#)), "#1 ('m')");
    assert_eq!(entry_name(2, &v(r#"{"device":"ort:cpu"}"#)), "#2");
    assert_eq!(entry_name(4, &v(r#"{"model":7,"device":"x"}"#)), "#4");
    assert_eq!(entry_name(5, &v("[1]")), "#5");
}

/// One image of a run with `dets` as its stored predictions.
fn image_run(file: &str, dets: Vec<Detection>) -> super::super::ImageRun {
    super::super::ImageRun {
        set: "s".into(),
        file: file.into(),
        total_ms: 1.0,
        infer_ms: 1.0,
        preds: dets
            .iter()
            .map(|d| super::super::ImagePred {
                label: d.label.clone(),
                confidence: d.confidence,
                bbox: [
                    d.x_min as f32,
                    d.y_min as f32,
                    d.x_max as f32,
                    d.y_max as f32,
                ],
                tp: None,
            })
            .collect(),
        gt_matched: vec![],
        counts: None,
        scene: None,
    }
}

#[test]
fn agreement_verdicts() {
    let r = scene();
    // Identical: agrees.
    let a = agreement(&r, &r, "openvino:cpu");
    assert_eq!((a.matched, a.score, a.verdict), (3, 1.0, Verdict::Agrees));
    // Slightly shifted boxes and confidences: still agrees.
    let near: Vec<Detection> = r
        .iter()
        .map(|d| Detection {
            confidence: d.confidence - 0.01,
            x_min: d.x_min + 2,
            ..d.clone()
        })
        .collect();
    assert_eq!(agreement(&near, &r, "x").verdict, Verdict::Agrees);
    // One of three missing: 2/3 matched -> minor.
    let a = agreement(&r[..2], &r, "x");
    assert_eq!(a.only_reference, 1);
    assert_eq!(a.verdict, Verdict::Minor);
    // Nothing found where the reference found three: disagrees.
    assert_eq!(agreement(&[], &r, "x").verdict, Verdict::Disagrees);
    // Wrong labels: disagrees.
    let wrong: Vec<Detection> = r
        .iter()
        .map(|d| Detection {
            label: "person".into(),
            ..d.clone()
        })
        .collect();
    assert_eq!(agreement(&wrong, &r, "x").verdict, Verdict::Disagrees);
    // Same boxes, confidences far off (precision problem): disagrees.
    let off: Vec<Detection> = r
        .iter()
        .map(|d| Detection {
            confidence: d.confidence - 0.3,
            ..d.clone()
        })
        .collect();
    assert_eq!(agreement(&off, &r, "x").verdict, Verdict::Disagrees);
    // Both empty: agrees.
    assert_eq!(agreement(&[], &[], "x").verdict, Verdict::Agrees);
}

/// D2: concurrent saves of the results, the snapshot and the stored predictions to one path
/// each use their own temporary file: every save succeeds and the file is always whole.
#[test]
fn concurrent_saves_use_their_own_temporary_files() {
    let dir = crate::test_dirs::TempDir::new("bench");
    let path = dir.join(RESULTS_FILE);
    let gt = super::super::cameras::snapshot::path_beside(&path);
    let preds = dir.join(super::super::search::PREDS_FILE);
    let mut a = model(vec![dev("openvino:cpu", 37.0, scene())], None);
    a.model = "IPcam-general".into();
    let r = BenchmarkResults::new(Default::default(), Default::default(), vec![a.clone()]);
    let snap: super::super::cameras::snapshot::GtSnapshot = serde_json::from_str(
        r#"{"version":1,"set":"cameras","dir":"/x","created":"t","frames":[]}"#,
    )
    .unwrap();
    let stored = super::super::search::StoredPreds::merge(None, &r, &[a]);
    let errors = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for _ in 0..25 {
                    for e in [
                        r.save(&path).err(),
                        snap.save(&gt).err(),
                        stored.save(&preds).err(),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        errors.lock().unwrap().push(format!("{e:#}"));
                    }
                }
            });
        }
    });
    let errors = errors.into_inner().unwrap();
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(
        BenchmarkResults::load(&path).unwrap().unwrap().models.len(),
        1
    );
    let left: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".tmp"))
        .collect();
    assert!(left.is_empty(), "{left:?}");
}

#[test]
fn results_round_trip_and_merge() {
    let dir = crate::test_dirs::TempDir::unmade("bench");
    let cfg = dir.join("blue_onyx_prism_config.json");
    let path = results_path(&cfg);
    assert_eq!(path, dir.join(RESULTS_FILE));
    assert!(BenchmarkResults::load(&path).unwrap().is_none());

    let hw = HardwareSummary {
        os: "macos".into(),
        arch: "aarch64".into(),
        cpu: "Apple M1".into(),
        gpus: vec!["#0 Apple M1".into()],
    };
    let rtv = RuntimeVersions {
        openvino: Some("2026.0.0".into()),
        onnxruntime: Some("1.24.4".into()),
        onnxruntime_flavor: Some("coreml".into()),
    };
    let mut a = model(vec![dev("openvino:cpu", 37.0, scene())], None);
    a.model = "IPcam-general".into();
    let mut b = model(
        vec![
            dev("ort:coreml", 44.0, scene()),
            dev("openvino:cpu", 89.0, scene()),
        ],
        None,
    );
    b.model = "dfine-s".into();
    let first = BenchmarkResults::new(hw.clone(), rtv.clone(), vec![a.clone(), b.clone()]);
    first.save(&path).unwrap();
    let back = BenchmarkResults::load(&path).unwrap().unwrap();
    assert_eq!(back, first);
    assert_eq!(
        back.find("ipcam-general.onnx").unwrap().model,
        "IPcam-general"
    );
    assert_eq!(
        back.recommendations(None),
        [
            ("IPcam-general".to_string(), "openvino:cpu".to_string()),
            ("dfine-s".to_string(), "ort:coreml".to_string())
        ]
    );
    assert_eq!(
        back.recommendations(Some(&["DFINE-S".to_string()])).len(),
        1
    );

    // A new run of one model replaces only that model.
    let mut a2 = model(vec![dev("ort:cpu", 50.0, scene())], None);
    a2.model = "ipcam-general".into();
    let second = BenchmarkResults::new(hw.clone(), rtv.clone(), vec![a2.clone()]);
    let merged = BenchmarkResults::merge(Some(back.clone()), second);
    assert_eq!(merged.models.len(), 2);
    assert_eq!(merged.models[0], a2);
    assert_eq!(merged.models[1], b);
    // Different runtimes: the old results are dropped.
    let other = RuntimeVersions {
        onnxruntime: Some("1.25.0".into()),
        ..rtv
    };
    let third = BenchmarkResults::new(hw, other, vec![a2]);
    assert_eq!(BenchmarkResults::merge(Some(back), third).models.len(), 1);

    // Garbage is an error, not a panic.
    std::fs::write(&path, "{not json").unwrap();
    assert!(BenchmarkResults::load(&path).is_err());
    assert!(BenchmarkResults::load_or_warn(&path).is_none());
}

/// Results stay comparable when only GPU facts (VRAM, CUDA suffix) changed; another GPU,
/// CPU, platform or runtime drops them, with a warning naming the lost models (BM-03).
/// N155: a run replaces its model's whole result, the labels' fingerprint with the devices; the other
/// models keep theirs, also when their set has other labels by now.
#[test]
fn a_merge_keeps_each_model_with_the_labels_it_was_scored_on() {
    let scored = |name: &str, device: &str, print: &str| {
        let mut m = model(vec![dev(device, 37.0, scene())], None);
        m.model = name.into();
        m.label_prints = [("cameras".to_string(), print.to_string())].into();
        m
    };
    let file = |models| BenchmarkResults::new(Default::default(), Default::default(), models);
    let prev = file(vec![
        scored("a", "openvino:cpu", "old"),
        scored("b", "openvino:cpu", "old"),
    ]);
    let merged = BenchmarkResults::merge(Some(prev), file(vec![scored("b", "ort:cpu", "new")]));
    let of = |name: &str| merged.find(name).unwrap();
    assert_eq!(of("a").label_prints["cameras"], "old");
    assert_eq!(of("b").label_prints["cameras"], "new");
    let devices: Vec<&str> = of("b").devices.iter().map(|d| d.device.as_str()).collect();
    assert_eq!(
        devices,
        ["ort:cpu"],
        "no device of the labels before stays beside it"
    );
}

#[test]
fn merge_compares_gpus_by_index_and_name() {
    let hw = |gpu: &str| HardwareSummary {
        os: "windows".into(),
        arch: "x86_64".into(),
        cpu: "Intel(R) Core(TM) i5-8500 CPU @ 3.00GHz".into(),
        gpus: vec![
            gpu.into(),
            "#1 Intel(R) UHD Graphics 630 (Intel, integrated, 128 MB VRAM)".into(),
        ],
    };
    let old_gpu = "#0 NVIDIA GeForce GTX 1070 Ti (NVIDIA, discrete, 8060 MB VRAM)";
    let new_gpu = "#0 NVIDIA GeForce GTX 1070 Ti (NVIDIA, discrete, 8192 MB VRAM, \
                       CUDA device 0 compute capability 6.1)";
    let named = |name: &str| {
        let mut m = model(vec![dev("openvino:cpu", 37.0, scene())], None);
        m.model = name.into();
        m
    };
    let prev = BenchmarkResults::new(
        hw(old_gpu),
        RuntimeVersions::default(),
        vec![named("a"), named("b")],
    );
    let new = BenchmarkResults::new(hw(new_gpu), RuntimeVersions::default(), vec![named("a")]);
    assert_eq!(prev.incomparable(&new), None);
    assert_eq!(BenchmarkResults::merge_warning(Some(&prev), &new), None);
    assert_eq!(
        BenchmarkResults::merge(Some(prev.clone()), new)
            .models
            .len(),
        2
    );

    // Another GPU: dropped, and the warning names the lost model and the change.
    let other = BenchmarkResults::new(
        hw("#0 NVIDIA GeForce RTX 3060 (NVIDIA, discrete, 12288 MB VRAM)"),
        RuntimeVersions::default(),
        vec![named("a")],
    );
    let w = BenchmarkResults::merge_warning(Some(&prev), &other).unwrap();
    assert!(w.contains(" b ") && !w.contains(" a,"), "{w}");
    assert!(w.contains("RTX 3060"), "{w}");
    assert_eq!(
        BenchmarkResults::merge(Some(prev.clone()), other)
            .models
            .len(),
        1
    );

    // A GPU without the facts suffix (older files) matches by index and name.
    let mut bare = prev.clone();
    bare.hardware.gpus[0] = "#0 NVIDIA GeForce GTX 1070 Ti".into();
    let new = BenchmarkResults::new(hw(new_gpu), RuntimeVersions::default(), vec![]);
    assert_eq!(bare.incomparable(&new), None);

    // Another CPU (when both name one), platform or runtime is not comparable.
    let mut cpu = new.clone();
    cpu.hardware.cpu = "AMD Ryzen 5 5600X".into();
    assert!(prev.incomparable(&cpu).unwrap().contains("CPU"));
    cpu.hardware.cpu.clear();
    assert_eq!(prev.incomparable(&cpu), None);
    let mut os = new.clone();
    os.hardware.os = "linux".into();
    assert!(prev.incomparable(&os).unwrap().contains("platform"));
    let mut rt = new.clone();
    rt.runtimes.onnxruntime = Some("1.24.4".into());
    assert!(
        prev.incomparable(&rt)
            .unwrap()
            .contains("ONNX Runtime 1.24.4")
    );
    // Nothing lost (the new run re-measured every earlier model): no warning.
    let mut all = rt.clone();
    all.models = vec![named("A"), named("b")];
    assert_eq!(BenchmarkResults::merge_warning(Some(&prev), &all), None);
}

/// The `<name>.bad-*` file names in `dir`, sorted.
fn bad_asides(dir: &Path, name: &str) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(&format!("{name}.bad-")))
        .collect();
    v.sort();
    v
}

/// Two models' results saved at a new `benchmark.json` in a fresh folder.
fn two_model_file(tag: &str) -> (crate::test_dirs::TempDir, PathBuf, BenchmarkResults) {
    let dir = crate::test_dirs::TempDir::new(tag);
    let path = dir.join(RESULTS_FILE);
    let mut a = model(vec![dev("openvino:cpu", 37.0, scene())], None);
    a.model = "IPcam-general".into();
    let mut b = model(vec![dev("ort:cpu", 44.0, scene())], None);
    b.model = "dfine-s".into();
    let r = BenchmarkResults::new(
        HardwareSummary::default(),
        RuntimeVersions::default(),
        vec![a, b],
    );
    r.save(&path).unwrap();
    (dir, path, r)
}

/// QA-032 / QA-144: a file that cannot be read (here a folder in its place, which fails to
/// read on every OS) is not set aside and not written over: the merge load refuses.
#[test]
fn an_unreadable_results_file_is_refused_and_left_alone() {
    let dir = crate::test_dirs::TempDir::new("bench-unreadable");
    let path = dir.join(RESULTS_FILE);
    std::fs::create_dir(&path).unwrap();
    let e = BenchmarkResults::load_for_merge(&path).unwrap_err();
    let text = format!("{e:#}");
    assert!(text.contains("not overwriting"), "{text}");
    assert!(text.contains("cannot be read"), "{text}");
    assert!(path.is_dir(), "still a folder");
    assert!(bad_asides(&dir, RESULTS_FILE).is_empty());
    // Text that is not UTF-8 was read: damaged, so it is set aside.
    std::fs::remove_dir(&path).unwrap();
    std::fs::write(&path, b"{\"models\": \"\xff\"}").unwrap();
    let (back, warnings) = BenchmarkResults::load_for_merge(&path).unwrap();
    assert!(back.is_none());
    assert!(warnings[0].contains("moved it aside"), "{warnings:?}");
    assert_eq!(bad_asides(&dir, RESULTS_FILE).len(), 1);
}

/// QA-057 / QA-144: two damaged files set aside in the same second are both kept.
#[test]
fn a_second_damaged_results_file_does_not_replace_the_first() {
    let dir = crate::test_dirs::TempDir::new("bench-twice");
    let path = dir.join(RESULTS_FILE);
    std::fs::write(&path, b"first").unwrap();
    BenchmarkResults::load_for_merge(&path).unwrap();
    std::fs::write(&path, b"second").unwrap();
    BenchmarkResults::load_for_merge(&path).unwrap();
    let texts: std::collections::BTreeSet<Vec<u8>> = bad_asides(&dir, RESULTS_FILE)
        .iter()
        .map(|a| std::fs::read(dir.join(a)).unwrap())
        .collect();
    assert_eq!(
        texts,
        [b"first".to_vec(), b"second".to_vec()]
            .into_iter()
            .collect()
    );
}

/// QA-033 / QA-144: an entry this build cannot read survives the merge and save: the whole
/// original file is copied aside first, once.
#[test]
fn a_dropped_results_entry_is_kept_aside_before_the_save() {
    let (dir, path, r) = two_model_file("bench-dropped");
    let mut v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    v["models"][1]["devices"] = serde_json::json!("from a later version");
    let original = v.to_string();
    std::fs::write(&path, &original).unwrap();
    let (back, warnings) = BenchmarkResults::load_for_merge(&path).unwrap();
    assert_eq!(back.as_ref().unwrap().models.len(), 1);
    assert!(
        warnings.iter().any(|w| w.contains("kept a copy")),
        "{warnings:?}"
    );
    let aside = bad_asides(&dir, RESULTS_FILE);
    assert_eq!(aside.len(), 1);
    assert_eq!(
        std::fs::read_to_string(dir.join(&aside[0])).unwrap(),
        original
    );
    // A second load of the same file adds no copy.
    BenchmarkResults::load_for_merge(&path).unwrap();
    assert_eq!(bad_asides(&dir, RESULTS_FILE), aside);
    // The save drops the entry from the file, not from the disk; the next load drops nothing.
    back.unwrap().save(&path).unwrap();
    let (again, warnings) = BenchmarkResults::load_for_merge(&path).unwrap();
    assert_eq!(again.unwrap().models.len(), 1);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(bad_asides(&dir, RESULTS_FILE), aside);
    assert_eq!(r.models.len(), 2);
}

/// QA-187 / QA-058: a damaged file that cannot be renamed (Windows: another process holds
/// it) is copied once, the original stays, and the next save replaces it.
#[test]
fn a_damaged_results_file_that_cannot_be_renamed_is_copied_once() {
    let (dir, path, r) = two_model_file("bench-held");
    std::fs::write(&path, b"{\"models\": [").unwrap();
    let held = |_: &Path, _: &Path| -> std::io::Result<()> {
        Err(std::io::Error::other("held by another process"))
    };
    let load = || load_or_move_aside_with(&path, BenchmarkResults::load_counted, &held);
    let (back, warnings) = load().unwrap();
    assert!(back.is_none());
    assert!(warnings[0].contains("copied to"), "{warnings:?}");
    assert_eq!(
        std::fs::read(&path).unwrap(),
        b"{\"models\": [",
        "still there"
    );
    let aside = bad_asides(&dir, RESULTS_FILE);
    assert_eq!(aside.len(), 1);
    let (_, warnings) = load().unwrap();
    assert!(warnings[0].contains("already copied to"), "{warnings:?}");
    assert_eq!(bad_asides(&dir, RESULTS_FILE), aside);
    r.save(&path).unwrap();
    assert_eq!(BenchmarkResults::load(&path).unwrap().unwrap(), r);
    assert_eq!(bad_asides(&dir, RESULTS_FILE), aside);
}

#[test]
fn unloadable_results_are_moved_aside_and_bad_entries_dropped() {
    let dir = crate::test_dirs::TempDir::new("bench");
    let path = dir.join(RESULTS_FILE);
    let mut a = model(vec![dev("openvino:cpu", 37.0, scene())], None);
    a.model = "IPcam-general".into();
    let mut b = model(vec![dev("ort:cpu", 44.0, scene())], None);
    b.model = "dfine-s".into();
    let r = BenchmarkResults::new(
        HardwareSummary::default(),
        RuntimeVersions::default(),
        vec![a.clone(), b],
    );
    r.save(&path).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();

    // One bad entry (devices is not a list): only that entry is dropped, with a warning.
    let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
    v["models"][1]["devices"] = serde_json::json!("oops");
    std::fs::write(&path, v.to_string()).unwrap();
    let (back, warnings) = BenchmarkResults::load_for_merge(&path).unwrap();
    let back = back.unwrap();
    assert_eq!(back.models, vec![a.clone()]);
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert!(warnings[0].contains("dfine-s"), "{}", warnings[0]);
    assert!(path.is_file(), "a partly bad file is not moved");
    // ...but copied whole before a save can drop the entry (QA-033); that copy is set aside
    // here so the truncated case below finds its own.
    let copied = bad_asides(&dir, RESULTS_FILE);
    assert_eq!(copied.len(), 1);
    assert!(warnings[1].contains(&copied[0]), "{}", warnings[1]);
    std::fs::remove_file(dir.join(&copied[0])).unwrap();

    // Missing optional fields load (older/newer writers).
    let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
    v["models"][0]["devices"][0]["run"]
        .as_object_mut()
        .unwrap()
        .remove("cache");
    v.as_object_mut().unwrap().remove("timestamp");
    std::fs::write(&path, v.to_string()).unwrap();
    let (back, warnings) = BenchmarkResults::load_with_warnings(&path).unwrap();
    assert_eq!(back.unwrap().models.len(), 2);
    assert!(warnings.is_empty(), "{warnings:?}");

    // Truncated: moved aside to `benchmark.json.bad-<ts>`, with a warning naming it.
    std::fs::write(&path, &text[..text.len() / 2]).unwrap();
    let (back, warnings) = BenchmarkResults::load_for_merge(&path).unwrap();
    assert!(back.is_none());
    assert!(!path.exists());
    let aside = bad_asides(&dir, RESULTS_FILE);
    assert_eq!(aside.len(), 1, "{aside:?}");
    assert_eq!(aside[0].len(), RESULTS_FILE.len() + ".bad-".len() + 15);
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains(&aside[0]), "{}", warnings[0]);
}

#[test]
fn rank_rows_follow_the_goal_order() {
    let r = BenchmarkResults::new(
        HardwareSummary::default(),
        RuntimeVersions::default(),
        vec![
            {
                let mut m = model(
                    vec![
                        dev("ort:cpu", 10.0, scene()),
                        dev("openvino:cpu", 20.0, scene()),
                    ],
                    None,
                );
                m.model = "a".into();
                m.recommended = Some("ort:cpu".into());
                m
            },
            {
                let mut m = model(vec![dev("ort:cpu", 30.0, scene())], None);
                m.model = "b".into();
                m.recommended = Some("ort:cpu".into());
                m
            },
            {
                let mut m = model(vec![dev("ort:cpu", 5.0, scene())], None);
                m.model = "c".into();
                m.recommended = Some("ort:cpu".into());
                m
            },
        ],
    );
    // b's combo first, then a on openvino:cpu; c is not in the view.
    let order = vec![
        ("B".to_string(), "ort:cpu".to_string()),
        ("a".to_string(), "openvino:cpu".to_string()),
    ];
    let ranking = follow_order(r.ranking(), &order);
    let names: Vec<(&str, usize)> = ranking.iter().map(|x| (x.model.as_str(), x.rank)).collect();
    // a's recommended combo is not in the view: its model's best place counts.
    assert_eq!(names, [("b", 1), ("a", 2), ("c", 3)]);
    let points = follow_order(r.points(), &order);
    let first: Vec<(&str, &str)> = points
        .iter()
        .take(2)
        .map(|x| (x.model.as_str(), x.device.as_str()))
        .collect();
    assert_eq!(first, [("b", "ort:cpu"), ("a", "openvino:cpu")]);
    assert_eq!(
        follow_order(r.ranking(), &[]),
        r.ranking(),
        "no view: the grades"
    );
}

#[test]
fn regrade_switches_metric_from_stored_accuracy() {
    use super::super::AccuracyReport;
    use super::super::metrics::{ClassMetrics, Summary};
    use super::super::roc::FrameRoc;
    // Model a: AP50 0.80, AUC 0.85; model b: AP50 0.55, AUC 0.97. AP50 ranks a first,
    // ROC AUC ranks b first.
    let with_acc = |name: &str, ap: f64, auc: f64| {
        let mut d = graded("openvino:cpu", 40.0, Some(ap));
        d.run.as_mut().unwrap().accuracy = Some(AccuracyReport {
            ground_truth: "ground truth".into(),
            relative: false,
            classes: vec!["person".into()],
            threshold: 0.5,
            overall: Summary {
                ap50: Some(ap),
                per_class: vec![ClassMetrics {
                    class: "person".into(),
                    gt: 3,
                    ap50: Some(ap),
                    ap50_95: None,
                    precision: None,
                    recall: None,
                }],
                ..Default::default()
            },
            by_dataset: vec![],
            by_tag: vec![],
            all_classes: None,
            sweep: None,
            frame_roc: Some(FrameRoc {
                auc: Some(auc),
                ..Default::default()
            }),
        });
        let mut m = model(vec![d], None);
        m.model = name.into();
        m
    };
    let mut r = BenchmarkResults::new(
        Default::default(),
        Default::default(),
        vec![with_acc("a", 0.80, 0.85), with_acc("b", 0.55, 0.97)],
    );
    let names = |r: &BenchmarkResults| -> Vec<String> {
        r.ranking().into_iter().map(|x| x.model).collect()
    };
    assert_eq!(names(&r), ["a", "b"]);
    assert_eq!(r.accuracy_metric(), AccuracyMetric::Ap50);
    r.regrade(AccuracyMetric::RocAuc, Default::default());
    assert_eq!(r.accuracy_metric(), AccuracyMetric::RocAuc);
    assert_eq!(names(&r), ["b", "a"]);
    let g = r.models[1].recommended_grades().unwrap();
    assert_eq!((g.accuracy, g.accuracy_score), (Some(Grade::A), Some(0.97)));
    assert!(r.models[1].recommendation.contains("by ROC AUC"));
    // And back.
    r.regrade(AccuracyMetric::Ap50, Default::default());
    assert_eq!(names(&r), ["a", "b"]);
    // A run without frame ROC (older results) is unscored under ROC AUC.
    let mut old = with_acc("old", 0.7, 0.9);
    old.devices[0]
        .run
        .as_mut()
        .unwrap()
        .accuracy
        .as_mut()
        .unwrap()
        .frame_roc = None;
    let mut r = BenchmarkResults::new(Default::default(), Default::default(), vec![old]);
    r.regrade(AccuracyMetric::RocAuc, Default::default());
    assert_eq!(r.models[0].recommended_grades().unwrap().accuracy, None);
}

#[test]
fn agreement_over_many_images() {
    let mut reference = run("openvino:cpu", 10.0, vec![]);
    reference.per_image = vec![image_run("a", scene()), image_run("b", scene())];
    let mut same = run("ort:coreml", 5.0, vec![]);
    same.per_image = vec![image_run("a", scene()), image_run("b", scene())];
    let a = run_agreement(&same, &reference, "openvino:cpu");
    assert_eq!((a.matched, a.verdict, a.images), (6, Verdict::Agrees, 2));
    // Second image empty: 3 of 6 matched, per image 1 and 0 -> minor.
    let mut half = run("ort:coreml", 5.0, vec![]);
    half.per_image = vec![image_run("a", scene()), image_run("b", vec![])];
    let a = run_agreement(&half, &reference, "openvino:cpu");
    assert_eq!(
        (a.matched, a.only_reference, a.score, a.verdict),
        (3, 3, 0.5, Verdict::Minor)
    );
    let mut none = run("ort:coreml", 5.0, vec![]);
    none.per_image = vec![image_run("a", vec![]), image_run("b", vec![])];
    assert_eq!(
        run_agreement(&none, &reference, "x").verdict,
        Verdict::Disagrees
    );
}

/// B7: images are matched by set and file name, not by position, and runs of different
/// image counts compare the images both ran (the old rule fell back to the first image's
/// detections then, which agreed here).
#[test]
fn agreement_compares_the_images_both_ran_by_name() {
    let mut reference = run("openvino:cpu", 10.0, scene());
    reference.per_image = vec![
        image_run("a", scene()),
        image_run("b", scene()),
        image_run("c", scene()),
    ];
    // The first image agrees; the two others both ran are empty on the device; "x" only ran
    // here.
    let mut device = run("ort:coreml", 5.0, scene());
    device.per_image = vec![
        image_run("x", scene()),
        image_run("b", vec![]),
        image_run("c", vec![]),
    ];
    let a = run_agreement(&device, &reference, "openvino:cpu");
    assert_eq!(
        (a.images, a.matched, a.only_reference, a.verdict),
        (2, 0, 6, Verdict::Disagrees)
    );
    // In another order, the same images agree.
    device.per_image = vec![image_run("c", scene()), image_run("b", scene())];
    let a = run_agreement(&device, &reference, "openvino:cpu");
    assert_eq!((a.images, a.matched, a.verdict), (2, 6, Verdict::Agrees));
    // Another set's image of the same name is another image.
    let mut other = image_run("b", scene());
    other.set = "t".into();
    device.per_image = vec![other];
    let a = run_agreement(&device, &reference, "openvino:cpu");
    assert_eq!((a.images, a.verdict), (0, Verdict::NotChecked));
}

/// B7: the score is the mean of the per-image scores (1 for an image both left empty), not
/// the pooled share, so one crowded image does not outweigh the others; the confidence rule
/// still applies.
#[test]
fn agreement_is_the_mean_per_image_score() {
    let cars = |n: usize, conf: f32| -> Vec<Detection> {
        (0..n)
            .map(|i| det("car", conf, [i * 100, 0, i * 100 + 50, 50]))
            .collect()
    };
    let mut reference = run("openvino:cpu", 10.0, vec![]);
    reference.per_image = vec![
        image_run("a", cars(1, 0.9)),
        image_run("b", vec![]),
        image_run("c", cars(8, 0.9)),
    ];
    let mut device = run("ort:coreml", 5.0, vec![]);
    device.per_image = vec![
        image_run("a", cars(1, 0.9)),
        image_run("b", vec![]),
        image_run("c", cars(4, 0.9)),
    ];
    // Per image 1, 1 and 4/8: mean 0.83 agrees (pooled 5 of 9 was "minor").
    let a = run_agreement(&device, &reference, "openvino:cpu");
    assert!((a.score - 2.5 / 3.0).abs() < 1e-6, "{}", a.score);
    assert_eq!((a.matched, a.verdict), (5, Verdict::Agrees));
    // The same boxes 0.1 apart in confidence: minor, 0.2 apart: disagrees.
    for (conf, verdict) in [(0.8, Verdict::Minor), (0.7, Verdict::Disagrees)] {
        device.per_image = vec![
            image_run("a", cars(1, conf)),
            image_run("b", vec![]),
            image_run("c", cars(8, conf)),
        ];
        let a = run_agreement(&device, &reference, "openvino:cpu");
        assert_eq!((a.score, a.verdict), (1.0, verdict), "{conf}");
    }
}

/// The agreement compares both devices at the checked device's served threshold, applied
/// to both sides' 0.05 evaluation predictions: saved confidence profiles (GPU 0.35, CPU
/// 0.40) over identical raw outputs agree. Results loaded from `benchmark.json` (no
/// evaluation predictions) compare the stored predictions at the higher of the two
/// thresholds, again the same on both sides.
#[test]
fn agreement_compares_both_devices_at_one_threshold() {
    use super::super::metrics::PredBox;
    let raw = |k: usize| -> Vec<PredBox> {
        [0.9f32, 0.38, 0.36]
            .iter()
            .enumerate()
            .map(|(i, &c)| PredBox {
                label: "person".into(),
                confidence: c,
                bbox: [
                    (k * 10 + i * 200) as f32,
                    0.0,
                    (k * 10 + i * 200 + 50) as f32,
                    80.0,
                ],
                window: None,
            })
            .collect()
    };
    let run_at = |spec: &str, t: f32| {
        let mut r = run(spec, 10.0, vec![]);
        r.served_threshold = Some(t);
        r.eval_preds = (0..3).map(raw).collect();
        r.per_image = (0..3)
            .map(|k| {
                let dets: Vec<Detection> = raw(k)
                    .iter()
                    .filter(|p| p.confidence >= t)
                    .map(|p| {
                        let b = p.bbox.map(|v| v as usize);
                        det(&p.label, p.confidence, b)
                    })
                    .collect();
                image_run(&format!("{k}.jpg"), dets)
            })
            .collect();
        r
    };
    let gpu = run_at("openvino:gpu.0", 0.35);
    let cpu = run_at("openvino:cpu", 0.40);
    let a = run_agreement(&gpu, &cpu, "openvino:cpu");
    assert_eq!(
        (a.verdict, a.score, a.matched, a.images),
        (Verdict::Agrees, 1.0, 9, 3),
        "{a:?}"
    );
    // Loaded results: no evaluation predictions; the stored ones at max(0.35, 0.40).
    let (mut g, mut c) = (gpu.clone(), cpu.clone());
    g.eval_preds.clear();
    c.eval_preds.clear();
    let a = run_agreement(&g, &c, "openvino:cpu");
    assert_eq!(
        (a.verdict, a.score, a.matched),
        (Verdict::Agrees, 1.0, 3),
        "{a:?}"
    );
    // A different hardware path still shows: the GPU loses its strongest box.
    let mut broken = gpu.clone();
    for v in &mut broken.eval_preds {
        v.remove(0);
    }
    let a = run_agreement(&broken, &cpu, "openvino:cpu");
    assert_ne!(a.verdict, Verdict::Agrees, "{a:?}");
}

/// QA-049: `--compare-cpu` pairs the runs through [`paired_comparison`], both at one
/// threshold: a GPU profile at 0.3 and a CPU one at 0.5 over the same raw boxes leave no box
/// "only on the device" (zipping the stored predictions counted the 0.4 box as one).
#[test]
fn compare_cpu_ignores_saved_threshold_profiles() {
    let boxes = |t: f32| -> Vec<Detection> {
        [
            det("person", 0.9, [0, 0, 50, 80]),
            det("car", 0.4, [200, 0, 300, 80]),
        ]
        .into_iter()
        .filter(|d| d.confidence >= t)
        .collect()
    };
    let run_at = |spec: &str, t: f32| {
        let mut r = run(spec, 10.0, vec![]);
        r.served_threshold = Some(t);
        r.per_image = vec![image_run("a.jpg", boxes(t)), image_run("b.jpg", boxes(t))];
        r
    };
    let (gpu, cpu) = (run_at("openvino:gpu", 0.3), run_at("openvino:cpu", 0.5));
    let (c, score, images) = paired_comparison(&gpu, &cpu).unwrap();
    assert_eq!(
        (c.matched, c.only_primary, c.only_cpu, score, images),
        (2, 0, 0, 1.0, 2)
    );
    // Images paired by name, not position.
    let mut swapped = cpu.clone();
    swapped.per_image.reverse();
    swapped.per_image[0].preds.clear();
    let (c, _, _) = paired_comparison(&gpu, &swapped).unwrap();
    assert_eq!((c.matched, c.only_primary), (1, 1));
    // No image in common: nothing compared.
    let mut other = cpu.clone();
    for i in &mut other.per_image {
        i.file = format!("x-{}", i.file);
    }
    assert!(paired_comparison(&gpu, &other).is_none());
}

/// B7: only a checked, agreeing device (or the reference) is recommended: a faster device
/// with minor differences is reported, never recommended. The reference row counts every
/// image's detections.
#[test]
fn a_minor_device_is_never_recommended() {
    let mut cpu = dev("openvino:cpu", 50.0, scene());
    let mut gpu = dev("openvino:gpu.0", 5.0, scene());
    if let (Some(c), Some(g)) = (cpu.run.as_mut(), gpu.run.as_mut()) {
        c.per_image = vec![image_run("a", scene()), image_run("b", scene())];
        // Two of three objects on each image: 0.67, minor.
        g.per_image = vec![
            image_run("a", scene()[..2].to_vec()),
            image_run("b", scene()[..2].to_vec()),
        ];
    }
    let m = model(vec![gpu, cpu], None);
    let verdicts: Vec<_> = m
        .devices
        .iter()
        .map(|d| d.agreement().map(|a| (a.verdict, a.matched)))
        .collect();
    assert_eq!(
        verdicts,
        [Some((Verdict::Minor, 4)), Some((Verdict::Reference, 6))]
    );
    assert!(!m.devices[0].eligible(&m.devices));
    assert_eq!(m.recommended.as_deref(), Some("openvino:cpu"));
    assert!(
        m.recommendation
            .contains("openvino:gpu.0 (minor differences)"),
        "{}",
        m.recommendation
    );
    assert_eq!(speed_order(&m.devices), ["openvino:cpu"]);
}

/// B7: without a CPU reference a device is "not checked": alone (a default run, each model on
/// its own device) it is still recommended, with that said; two unchecked devices are not
/// ranked against each other, and one that ran beside a failed one is still alone.
#[test]
fn unchecked_devices_are_recommended_only_alone() {
    let m = model(vec![dev("ort:coreml", 5.0, scene())], Some("ort:coreml"));
    assert_eq!(
        m.devices[0].agreement().map(|a| a.verdict),
        Some(Verdict::NotChecked)
    );
    assert_eq!(m.recommended.as_deref(), Some("ort:coreml"));
    assert!(
        m.recommendation.contains("not checked against CPU"),
        "{}",
        m.recommendation
    );
    let m = model(
        vec![
            dev("ort:coreml", 5.0, scene()),
            dev("openvino:gpu.0", 9.0, scene()),
        ],
        Some("ort:coreml"),
    );
    assert_eq!(m.recommended, None);
    assert!(
        m.recommendation.contains("no CPU reference ran"),
        "{}",
        m.recommendation
    );
    assert!(speed_order(&m.devices).is_empty());
    let m = model(
        vec![dev("ort:coreml", 5.0, scene()), failed("openvino:gpu.0")],
        None,
    );
    assert_eq!(m.recommended.as_deref(), Some("ort:coreml"));
    // The verdict round-trips; results of older versions without `images` load.
    let json = serde_json::to_value(m.devices[0].agreement().unwrap()).unwrap();
    assert_eq!(json["verdict"], "not_checked");
    let old: Agreement = serde_json::from_value(serde_json::json!({
        "reference": "openvino:cpu", "matched": 3, "only_device": 0, "only_reference": 0,
        "max_confidence_diff": 0.0, "mean_confidence_diff": 0.0, "score": 1.0,
        "verdict": "minor"
    }))
    .unwrap();
    assert_eq!((old.verdict, old.images), (Verdict::Minor, 0));
    assert!(!Verdict::Minor.acceptable() && !Verdict::NotChecked.acceptable());
}

/// The stored image sets carry each frame's computed scene from the runs (what the
/// Compare view and threshold search split Day / Night / IR by).
#[test]
fn stored_sets_carry_the_computed_scene() {
    use crate::image_stats::Scene;
    let mut set = ImageSet::sample();
    set.id = "s".into();
    let file = set.images[0].file.clone();
    let mut m = model(vec![dev("openvino:cpu", 5.0, vec![])], None);
    if let Some(r) = m.devices[0].run.as_mut() {
        let mut i = image_run(&file, vec![]);
        i.scene = Some(Scene::Ir);
        r.per_image = vec![i];
    }
    let results = BenchmarkResults::new(HardwareSummary::default(), Default::default(), vec![m])
        .with_sets(std::slice::from_ref(&set));
    let info = &results.image_sets[0].images[0];
    assert_eq!(info.scene, Some(Scene::Ir));
    let json = serde_json::to_value(info).unwrap();
    assert_eq!(json["scene"], "ir");
    // Without a run of the frame, no scene (the manifest's tags then split it).
    let bare = BenchmarkResults::new(HardwareSummary::default(), Default::default(), vec![])
        .with_sets(std::slice::from_ref(&set));
    assert_eq!(bare.image_sets[0].images[0].scene, None);
    assert!(serde_json::to_value(&bare.image_sets[0].images[0]).unwrap()["scene"].is_null());
}

/// The first-load cell ("2.1 s, cached" / "24 s, compiled") and the shared-load sentence.
#[test]
fn first_load_and_shared_load_texts() {
    assert_eq!(first_load_text(2_140.0, "hit"), "2.1 s, cached");
    assert_eq!(first_load_text(24_300.0, "miss"), "24 s, compiled");
    assert_eq!(first_load_text(800.0, "none"), "0.8 s");
    assert_eq!(first_load_text(3_000.0, "disabled"), "3.0 s, cache off");
    assert_eq!(first_load_text(3_000.0, "unknown"), "3.0 s, cache unknown");
    let mut r = run("openvino:gpu.0", 5.0, vec![]);
    assert_eq!(shared_load_text(&r), None);
    r.live_requests = Some(0);
    r.live_requests_per_min = Some(0.0);
    assert_eq!(shared_load_text(&r), None);
    r.live_requests = Some(7);
    r.live_requests_per_min = Some(14.2);
    r.video_decode_pct = Some(crate::backend::video_decode::VideoDecode {
        mean: 31.4,
        max: 48.0,
        samples: 20,
    });
    assert_eq!(
        shared_load_text(&r).as_deref(),
        Some(
            "measured while serving 14 requests/min (7 live requests during the timed \
                 runs); Blue Iris / other video decode on the GPU: 31% during the run (max 48%)"
        )
    );
    let mut m = model(vec![dev("openvino:gpu.0", 5.0, vec![])], None);
    if let Some(run) = m.devices[0].run.as_mut() {
        run.video_decode_pct = r.video_decode_pct;
    }
    assert_eq!(
        m.shared_load_warnings(),
        [
            "m on openvino:gpu.0: Blue Iris / other video decode on the GPU: 31% during the run (max 48%)"
        ]
    );
}

#[test]
fn image_paths_are_restricted_to_the_set() {
    let info = ImageSetInfo {
        snapshot: None,
        labels_stale: None,
        id: "s".into(),
        title: "s".into(),
        kind: SetKind::Dir,
        dir: Some("/data/s".into()),
        license: String::new(),
        attribution: String::new(),
        source: String::new(),
        ground_truth: GroundTruth::None,
        scored_labels: None,
        images: vec![ImageInfo {
            file: "a.jpg".into(),
            width: 1,
            height: 1,
            tags: vec![],
            objects: None,
            scene: None,
            group: None,
        }],
    };
    assert_eq!(info.image_path("a.jpg"), Some("/data/s/a.jpg".into()));
    assert_eq!(info.image_path("b.jpg"), None);
    assert_eq!(info.image_path("../a.jpg"), None);
}

#[test]
fn threshold_advice_from_the_recommended_device() {
    // CPU (reference) and a faster CoreML that agrees: CoreML is recommended and its curve
    // is used. Kept sets: CPU best keeps down to 0.45, CoreML down to 0.35.
    let cpu = with_sweep(
        dev("openvino:cpu", 50.0, scene()),
        3,
        &[(0.9, true), (0.6, true), (0.45, true), (0.2, false)],
    );
    let coreml = with_sweep(
        dev("ort:coreml", 10.0, scene()),
        3,
        &[
            (0.9, true),
            (0.6, true),
            (0.55, false),
            (0.35, true),
            (0.2, false),
        ],
    );
    let m = model(vec![cpu, coreml], None);
    assert_eq!(m.recommended.as_deref(), Some("ort:coreml"));
    let a = m.threshold.as_ref().unwrap();
    assert_eq!(a.device, "ort:coreml");
    assert_eq!(a.objective, "f1");
    let best = a.best.as_ref().unwrap();
    // F1: {.9,.6} .8, {+.55 FP} .667, {+.35} .857, {+.2 FP} .75 -> grid 0.21 ..= 0.35,
    // the middle of 15: 0.28.
    assert_eq!(best.exact_threshold, Some(0.35));
    assert_eq!(best.threshold, 0.28);
    assert_eq!(a.configured.threshold, 0.5);
    assert_eq!(a.by_device.len(), 2);
    let cpu_best = a.by_device[0].best.as_ref().unwrap();
    assert_eq!(cpu_best.exact_threshold, Some(0.45));
    assert_eq!(a.alternatives.len(), 3);
    assert_eq!(a.by_dataset[0].key, "exdark-night");
    assert_eq!(a.per_class[0].key, "person");
    assert!(!a.exact.is_empty() && a.curve.len() == 19);
    // The best of the curve is not what a save writes: the recommendation does not name it, and a
    // text of an older version, which did, is shown without it.
    assert!(
        !m.recommendation.contains("confidence threshold"),
        "{}",
        m.recommendation
    );
    let reason = m.recommendation.clone();
    let mut old = m.clone();
    old.recommendation = format!("{reason}; {}", a.summary().unwrap());
    assert!(old.recommendation.contains("0.28 (F1)"));
    assert_eq!(old.recommendation_text(), reason);
    assert_eq!(m.recommendation_text(), reason);
    // Polling summary: no per-device curves, the advice stays.
    let s = m.summary();
    assert!(s.devices.iter().all(|d| {
        d.run
            .as_ref()
            .unwrap()
            .accuracy
            .as_ref()
            .unwrap()
            .sweep
            .is_none()
    }));
    assert_eq!(s.threshold, m.threshold);
    // Another objective: F2 favors the lower threshold that finds everything.
    let mut m2 = m.clone();
    m2.threshold_objective = Objective::F2;
    m2.finish();
    let b2 = m2.threshold.as_ref().unwrap().best.as_ref().unwrap();
    assert_eq!(b2.objective, "f2");
    assert!(b2.point.recall.unwrap() >= best.point.recall.unwrap());

    // Results of older versions (no sweep, no advice fields) still load.
    let mut v = serde_json::to_value(&m).unwrap();
    let o = v.as_object_mut().unwrap();
    o.remove("threshold");
    o.remove("threshold_objective");
    for d in o["devices"].as_array_mut().unwrap() {
        d["run"]["accuracy"]
            .as_object_mut()
            .unwrap()
            .remove("sweep");
    }
    let mut old: ModelResult = serde_json::from_value(v).unwrap();
    assert!(old.threshold.is_none());
    assert_eq!(old.threshold_objective, Objective::F1);
    old.finish();
    assert!(old.threshold.is_none());
    // A round trip keeps everything.
    let back: ModelResult = serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
    assert_eq!(back, m);
}

/// BM-11 / RA-088: `finish` takes the reference run out of its slot and puts it back; the
/// agreements equal a direct `run_agreement` on copies, every run keeps its details, and
/// `summary_in_place` equals `summary` and leaves the result unchanged.
#[test]
fn finish_and_summary_in_place_keep_every_run_whole() {
    let mut m = model(
        vec![
            dev("ort:coreml", 5.0, scene()),
            dev("openvino:cpu", 10.0, scene()),
            dev("ort:cpu", 12.0, vec![]),
        ],
        None,
    );
    for d in &mut m.devices {
        let r = d.run.as_mut().unwrap();
        r.per_image = vec![image_run("a", scene()), image_run("b", scene())];
        r.eval_preds = vec![Vec::new(), Vec::new()];
    }
    let before = m.devices[1].run.as_ref().unwrap().per_image.as_ptr();
    m.devices[0].run.as_mut().unwrap().per_image[1]
        .preds
        .clear();
    let copies: Vec<RunResult> = m.devices.iter().map(|d| d.run.clone().unwrap()).collect();
    m.finish();
    assert_eq!(m.reference.as_deref(), Some("openvino:cpu"));
    let verdicts: Vec<_> = m
        .devices
        .iter()
        .map(|d| d.run.as_ref().unwrap().agreement.as_ref().unwrap().verdict)
        .collect();
    assert_eq!(verdicts[1], Verdict::Reference);
    for i in [0, 2] {
        let want = run_agreement(&copies[i], &copies[1], "openvino:cpu");
        assert_eq!(m.devices[i].run.as_ref().unwrap().agreement, Some(want));
    }
    for (d, c) in m.devices.iter().zip(&copies) {
        let r = d.run.as_ref().unwrap();
        assert_eq!(r.per_image, c.per_image, "{}", d.device);
        assert_eq!(r.eval_preds, c.eval_preds, "{}", d.device);
    }
    assert_eq!(
        m.devices[1].run.as_ref().unwrap().per_image.as_ptr(),
        before,
        "the reference run was put back, not replaced"
    );

    let whole = m.clone();
    let expect = m.summary();
    assert_eq!(m.summary_in_place(), expect);
    assert_eq!(m, whole, "summary_in_place restores every detail");
    assert!(expect.devices.iter().all(|d| {
        let r = d.run.as_ref().unwrap();
        r.per_image.is_empty() && r.eval_preds.is_empty()
    }));
}
