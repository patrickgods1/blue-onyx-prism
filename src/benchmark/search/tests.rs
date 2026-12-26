//! Tests of the threshold search over stored predictions ([`super`]): the counts, filters and CSV,
//! the file of predictions with its cache, and damaged or unreadable files. Other tests of the
//! benchmark use its results.

/// A windowed prediction (a run with serving rules) keeps its window in the file; a plain
/// one keeps the six-number form.
#[test]
fn stored_predictions_keep_their_windows() {
    let w = crate::benchmark::metrics::Window {
        after: 0.07,
        until: 0.8,
    };
    let p = |window| StoredPred {
        class: 1,
        confidence: 0.8,
        bbox: [1.0, 2.0, 30.0, 40.0],
        window,
    };
    let text = serde_json::to_string(&[p(None), p(Some(w))]).unwrap();
    assert_eq!(text, "[[1,0.8,1,2,30,40],[1,0.8,1,2,30,40,0.07,0.8]]");
    let back: Vec<StoredPred> = serde_json::from_str(&text).unwrap();
    assert_eq!(back, [p(None), p(Some(w))]);
}
use super::*;
use crate::benchmark::images::SetKind;
use crate::benchmark::metrics::GtBox;

fn gt(label: &str, b: [f32; 4], ignore: bool) -> GtBox {
    GtBox {
        label: label.into(),
        bbox: b,
        ignore,
        crowd: false,
    }
}

/// QA-173: the overall score's images (real ground truth, else all) and the per-dataset
/// groups (first-seen order, ascending indexes) that `points_at` and `search_run` share.
#[test]
fn chosen_inputs_and_by_set() {
    let (results, _) = fixture();
    let sets = &results.image_sets;
    let real = sets.iter().find(|s| s.ground_truth.is_real()).unwrap();
    let pseudo = sets.iter().find(|s| !s.ground_truth.is_real()).unwrap();
    let info = real.images.first().unwrap();
    fn inputs<'a>(of: &[&'a ImageSetInfo], info: &'a ImageInfo) -> Vec<Input<'a>> {
        of.iter()
            .map(|&s| (s, info, EvalImage::default(), Vec::new()))
            .collect()
    }
    let mixed = inputs(&[pseudo, real, pseudo, real], info);
    assert_eq!(chosen_inputs(&mixed), (vec![1, 3], false));
    let ids = |v: Vec<(&ImageSetInfo, Vec<usize>)>| -> Vec<(String, Vec<usize>)> {
        v.into_iter().map(|(s, ks)| (s.id.clone(), ks)).collect()
    };
    assert_eq!(
        ids(by_set(&mixed)),
        [
            (pseudo.id.clone(), vec![0, 2]),
            (real.id.clone(), vec![1, 3])
        ]
    );
    let only_pseudo = inputs(&[pseudo, pseudo], info);
    assert_eq!(chosen_inputs(&only_pseudo), (vec![0, 1], true));
    assert_eq!(chosen_inputs(&[]), (vec![], true));
    assert!(by_set(&[]).is_empty());
}

/// Results with two datasets (one real, night-tagged; one pseudo) and stored predictions of
/// one model on two devices.
pub(crate) fn fixture() -> (BenchmarkResults, StoredPreds) {
    let info = |file: &str, tags: &[&str], objects: Vec<GtBox>| ImageInfo {
        file: file.into(),
        width: 640,
        height: 480,
        tags: tags.iter().map(|t| t.to_string()).collect(),
        objects: Some(objects),
        scene: None,
        group: None,
    };
    let set = |id: &str, gt: GroundTruth, images: Vec<ImageInfo>| ImageSetInfo {
        snapshot: None,
        labels_stale: None,
        id: id.into(),
        title: id.into(),
        kind: SetKind::Builtin,
        dir: None,
        license: String::new(),
        attribution: String::new(),
        source: String::new(),
        ground_truth: gt,
        scored_labels: None,
        images,
    };
    let mut results = BenchmarkResults::new(Default::default(), Default::default(), vec![]);
    results.image_sets = vec![
        set(
            "night-set",
            GroundTruth::Coco,
            vec![
                info(
                    "a.jpg",
                    &["night"],
                    vec![
                        gt("person", [0.0, 0.0, 100.0, 100.0], false),
                        gt("car", [200.0, 200.0, 300.0, 300.0], false),
                        gt("person", [400.0, 0.0, 500.0, 100.0], true),
                    ],
                ),
                info(
                    "b.jpg",
                    &["day"],
                    vec![gt("person", [0.0, 0.0, 50.0, 50.0], false)],
                ),
            ],
        ),
        set(
            "pseudo-set",
            GroundTruth::Pseudo("ref on openvino:cpu".into()),
            vec![info(
                "c.jpg",
                &["day"],
                vec![gt("person", [0.0, 0.0, 100.0, 100.0], false)],
            )],
        ),
    ];
    let mut m = ModelResult::failed("m", "m.onnx", String::new());
    m.error = None;
    m.recommended = Some("ort:coreml".into());
    results.models.push(m);
    let p = |class: u32, confidence: f32, b: [f32; 4]| StoredPred {
        class,
        confidence,
        bbox: b,
        window: None,
    };
    let run = |device: &str, shift: f32| StoredRun {
        model: "m".into(),
        device: device.into(),
        timestamp: String::new(),
        classes: vec!["person".into(), "car".into()],
        configured: 0.5,
        eval_confidence: 0.05,
        images: vec![
            StoredImage {
                set: "night-set".into(),
                file: "a.jpg".into(),
                preds: vec![
                    p(0, 0.9 - shift, [0.0, 0.0, 100.0, 100.0]), // TP person
                    p(1, 0.4, [200.0, 200.0, 300.0, 300.0]),     // TP car
                    p(0, 0.7, [400.0, 0.0, 500.0, 100.0]),       // ignore region
                    p(0, 0.3, [600.0, 300.0, 640.0, 400.0]),     // FP
                ],
                group: None,
            },
            StoredImage {
                set: "night-set".into(),
                file: "b.jpg".into(),
                preds: vec![p(0, 0.6, [0.0, 0.0, 50.0, 60.0])], // IoU 0.83: TP at 0.5
                group: None,
            },
            StoredImage {
                set: "pseudo-set".into(),
                file: "c.jpg".into(),
                preds: vec![p(0, 0.8, [0.0, 0.0, 100.0, 100.0])],
                group: None,
            },
        ],
    };
    let preds = StoredPreds {
        version: "test".into(),
        runs: vec![run("openvino:cpu", 0.0), run("ort:coreml", 0.05)],
    };
    (results, preds)
}

#[test]
fn wanted_classes_resolve_dedupe_and_reject() {
    let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let coco = ClassMap::for_model(&names(&["person", "car", "dog"]));
    assert_eq!(wanted_classes(&coco, &[]).unwrap(), coco.classes);
    assert_eq!(
        wanted_classes(&coco, &names(&["car", "person", "car"])).unwrap(),
        ["car", "person"]
    );
    let err = wanted_classes(&coco, &names(&["zebra"])).unwrap_err();
    assert_eq!(
        format!("{err:#}"),
        format!(
            "class 'zebra' is not scored for this model (scored: {})",
            coco.classes.join(", ")
        )
    );
    // A ground-truth label of a merged model class names that class.
    let ipcam = ClassMap::for_model(&names(&["person", "vehicle"]));
    assert_eq!(
        wanted_classes(&ipcam, &names(&["car"])).unwrap(),
        ["vehicle"]
    );
}

/// B12: the run counts the images with more scored predictions than are stored, and a
/// search over them says so.
#[test]
fn capped_images_are_counted_and_surfaced() {
    use crate::benchmark::report::test_support::{dev, scene};
    let many = |n: usize| -> Vec<PredBox> {
        (0..n)
            .map(|i| PredBox {
                label: "person".into(),
                confidence: 0.05 + i as f32 * 1e-3,
                bbox: [0.0; 4],
                window: None,
            })
            .collect()
    };
    let at_cap = MAX_STORED_PREDS_PER_IMAGE;
    assert_eq!(
        capped_images(&[many(at_cap), many(at_cap + 1), vec![], many(250)]),
        2
    );
    let (mut results, preds) = fixture();
    let none = |_: &str, _: &str| None;
    let out = search(&results, &preds, &SearchRequest::default(), &none).unwrap();
    assert_eq!(
        out.results[0].preds_capped_images, 0,
        "no device run in the results"
    );
    let mut d = dev("ort:coreml", 10.0, scene());
    let run = d.run.as_mut().unwrap();
    run.preds_capped_images = 3;
    // Written only when some image hit the cap; older results load as 0.
    let j = serde_json::to_value(&*run).unwrap();
    assert_eq!(j["preds_capped_images"], 3);
    let mut old = j.clone();
    old.as_object_mut().unwrap().remove("preds_capped_images");
    let back: crate::benchmark::RunResult = serde_json::from_value(old).unwrap();
    assert_eq!(back.preds_capped_images, 0);
    assert!(
        serde_json::to_value(&back)
            .unwrap()
            .get("preds_capped_images")
            .is_none()
    );
    results.models[0].devices.push(d);
    let out = search(&results, &preds, &SearchRequest::default(), &none).unwrap();
    assert_eq!(out.results[0].device, "ort:coreml");
    assert_eq!(out.results[0].preds_capped_images, 3);
}

#[test]
fn search_hand_computed_and_filters() {
    let (results, preds) = fixture();
    let none = |_: &str, _: &str| None;
    let out = search(&results, &preds, &SearchRequest::default(), &none).unwrap();
    assert!(out.errors.is_empty(), "{:?}", out.errors);
    let r = &out.results[0];
    // Recommended device; only the real-ground-truth set counts overall.
    assert_eq!(r.device, "ort:coreml");
    assert!(!r.relative);
    assert_eq!((r.images, r.gt), (2, 3));
    // At 0.5: person .85 TP, .7 ignored, b .6 TP; car .4 and FP .3 below -> 2 TP, 0 FP, 1 FN.
    let c = r.configured.counts;
    assert_eq!((c.tp, c.fp, c.fn_), (2, 0, 1));
    // F1 by kept set: down to .6: 2/(2+0+1) -> .8; +car .4: 1.0; +FP .3: 6/7. Grid
    // 0.31 ..= 0.40, the lower middle of 10.
    let b = r.best.as_ref().unwrap();
    assert_eq!(b.exact_threshold, Some(0.4));
    assert_eq!(b.plateau, Some([0.31, 0.4]));
    assert_eq!(b.threshold, 0.35);
    assert_eq!(b.point.f1, Some(1.0));
    assert_eq!(r.grid.len(), 19);
    assert!(!r.exact.is_empty());
    assert_eq!(r.by_dataset.len(), 2);
    assert!(r.by_dataset[1].relative);
    let classes: Vec<&str> = r.per_class.iter().map(|g| g.key.as_str()).collect();
    assert_eq!(classes, ["person", "car"]);

    // Tag filter: night only (a.jpg): person TP, car TP, FP.
    let req = SearchRequest {
        tags: vec!["night".into()],
        device: Some("openvino:cpu".into()),
        ..Default::default()
    };
    let r = &search(&results, &preds, &req, &none).unwrap().results[0];
    assert_eq!((r.device.as_str(), r.images, r.gt), ("openvino:cpu", 1, 2));
    // Class subset: cars only.
    let req = SearchRequest {
        classes: vec!["Car".into()],
        ..Default::default()
    };
    let r = &search(&results, &preds, &req, &none).unwrap().results[0];
    assert_eq!((r.gt, r.classes.clone()), (1, vec!["car".to_string()]));
    // Pseudo set only: relative.
    let req = SearchRequest {
        datasets: vec!["pseudo-set".into()],
        ..Default::default()
    };
    let r = &search(&results, &preds, &req, &none).unwrap().results[0];
    assert!(r.relative && r.ground_truth.contains("ref on openvino:cpu"));
    // Stricter IoU: b.jpg (IoU 0.83) no longer matches at 0.9.
    let req = SearchRequest {
        iou: 0.9,
        ..Default::default()
    };
    let r = &search(&results, &preds, &req, &none).unwrap().results[0];
    assert_eq!(r.configured.counts.fp, 1);
    // The config's current threshold is evaluated too.
    let cur = |_: &str, _: &str| Some(0.3);
    let r = &search(&results, &preds, &SearchRequest::default(), &cur)
        .unwrap()
        .results[0];
    assert_eq!(r.current.unwrap().counts.fp, 1);

    // Errors: unknown model / device / class / nothing left; no stored predictions at all.
    for req in [
        SearchRequest {
            models: vec!["zzz".into()],
            ..Default::default()
        },
        SearchRequest {
            device: Some("ort:cpu".into()),
            ..Default::default()
        },
        SearchRequest {
            classes: vec!["dog".into()],
            ..Default::default()
        },
        SearchRequest {
            tags: vec!["fog".into()],
            ..Default::default()
        },
    ] {
        let out = search(&results, &preds, &req, &none).unwrap();
        assert!(out.results.is_empty() && out.errors.len() == 1, "{req:?}");
    }
    let err = search(
        &results,
        &StoredPreds::default(),
        &SearchRequest::default(),
        &none,
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("run a benchmark first"));
    let csv = to_csv(&out_of(&results, &preds));
    assert!(csv.starts_with("model,device,objective,configured"));
    assert!(csv.contains("\nm,0.05,"), "{csv}");
}

/// Frame ROC and the frame objectives from the stored predictions alone.
#[test]
fn search_frame_roc_and_youden() {
    let (results, preds) = fixture();
    let none = |_: &str, _: &str| None;
    let req = SearchRequest {
        objective: Objective::Youden,
        ..Default::default()
    };
    let r = &search(&results, &preds, &req, &none).unwrap().results[0];
    // Frames (real set, coreml): a person+ .85 (max of .85, the .7 in the ignore region and
    // the .3 FP), a car+ .4, b person+ .6, b car- 0. Person has no negative frame:
    // undefined; car 1.0.
    let roc = r.roc.as_ref().unwrap();
    let person = roc.per_class.iter().find(|c| c.class == "person").unwrap();
    assert_eq!(
        (person.positives, person.negatives, person.auc),
        (2, 0, None)
    );
    assert_eq!(roc.class_auc("car"), Some(1.0));
    assert_eq!((roc.auc, roc.micro_auc), (Some(1.0), Some(1.0)));
    assert_eq!((roc.positives, roc.negatives), (3, 1));
    // One sample per frame: both frames have an object, so Youden is undefined over every
    // class (the pooled samples above had the car-less frame b as a negative).
    assert!(r.best.is_none(), "{:?}", r.best);
    // Cars only: a car+ .4, b car- 0: J = 1 up to 0.4 -> 0.05 ..= 0.40, middle 0.22.
    let req = SearchRequest {
        objective: Objective::Youden,
        classes: vec!["car".into()],
        ..Default::default()
    };
    let rc = &search(&results, &preds, &req, &none).unwrap().results[0];
    let b = rc.best.as_ref().unwrap();
    assert_eq!((b.threshold, b.exact_threshold), (0.22, Some(0.4)));
    assert_eq!(b.plateau, Some([0.05, 0.4]));
    let f = b.point.per_frame.unwrap();
    assert_eq!((f.tpr, f.fpr), (Some(1.0), Some(0.0)));
    // At the configured 0.5 the car frame (.4) does not alert: TPR 2/3.
    let c = r.configured.frame.unwrap();
    assert_eq!((c.tp, c.positives), (2, 3));
    // Youden is among the alternatives of a search with frames without objects.
    assert!(rc.alternatives.iter().any(|p| p.objective == "youden"));
    // Per class / per dataset AUC.
    let car = r.per_class.iter().find(|g| g.key == "car").unwrap();
    assert_eq!(car.roc_auc, Some(1.0));
    assert_eq!(r.by_dataset[0].roc_auc, Some(1.0));
    // Class filter: person only has no negative frames -> no Youden pick, no AUC.
    let req = SearchRequest {
        objective: Objective::Youden,
        classes: vec!["person".into()],
        ..Default::default()
    };
    let r = &search(&results, &preds, &req, &none).unwrap().results[0];
    assert!(r.best.is_none());
    assert_eq!(r.roc.as_ref().unwrap().auc, None);
    // fpr:0 -> the highest TPR without false alerts: everything (the negative scores 0).
    let req = SearchRequest {
        objective: Objective::Fpr(0.0),
        classes: vec!["car".into()],
        ..Default::default()
    };
    let r = &search(&results, &preds, &req, &none).unwrap().results[0];
    let f = r.best.as_ref().unwrap().point.per_frame.unwrap();
    assert_eq!((f.tpr, f.fpr), (Some(1.0), Some(0.0)));
    // CSV carries the AUC and the frame rates.
    let csv = to_csv(&out_of(&results, &preds));
    assert!(csv.contains(",roc_auc,roc_auc_micro,"), "{csv}");
    assert!(csv.contains("\nm,car,1,1,1.0000\n"), "{csv}");
}

/// QA-029: "configured now" is the threshold the stored run's device serves at: its
/// confidence profile (what `--apply-threshold` writes), else the model's, else the global
/// one; an As served or variant result follows its model.
#[test]
fn configured_now_uses_the_device_profile() {
    let (results, preds) = fixture();
    let config = crate::config::Config {
        confidence_threshold: 0.6,
        models: vec![crate::config::ModelConfig {
            name: Some("m".into()),
            confidence_threshold: Some(0.45),
            device_thresholds: [("ort:coreml".to_string(), 0.35)].into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    let current = |m: &str, d: &str| configured_threshold(&config, m, d);
    let at = |device: &str| {
        let req = SearchRequest {
            device: Some(device.into()),
            ..Default::default()
        };
        search(&results, &preds, &req, &current).unwrap().results[0]
            .now
            .threshold
    };
    assert_eq!(at("ort:coreml"), 0.35, "the device's profile");
    assert_eq!(at("openvino:cpu"), 0.45, "no profile: the model's own");
    assert_eq!(
        configured_threshold(&config, "m+served", "ort:coreml"),
        Some(0.35)
    );
    assert_eq!(
        configured_threshold(&config, "m+filters", "ort:cpu"),
        Some(0.45)
    );
    assert_eq!(configured_threshold(&config, "zzz", "ort:cpu"), None);
    let bare = crate::config::Config {
        confidence_threshold: 0.6,
        models: vec![crate::config::ModelConfig {
            name: Some("m".into()),
            ..Default::default()
        }],
        ..Default::default()
    };
    assert_eq!(
        configured_threshold(&bare, "m", "ort:cpu"),
        Some(0.6),
        "global"
    );
}

/// BQ-13: repeated or differently-cased model names search once.
#[test]
fn duplicate_model_names_search_once() {
    let (results, preds) = fixture();
    for names in [["m", "m", "m"], ["m", "M", "m"]] {
        let req = SearchRequest {
            models: names.iter().map(|n| n.to_string()).collect(),
            ..Default::default()
        };
        let out = search(&results, &preds, &req, &|_, _| None).unwrap();
        assert_eq!(out.results.len(), 1, "{names:?}");
        assert!(out.errors.is_empty());
    }
}

/// BQ-13: CSV text fields are quoted and neutralized against spreadsheet formulas.
#[test]
fn csv_fields_are_escaped_and_formula_safe() {
    assert_eq!(csv_field("plain"), "plain");
    assert_eq!(csv_field("a,b"), "\"a,b\"");
    assert_eq!(csv_field("=cmd()"), "'=cmd()");
    assert_eq!(csv_field("+1"), "'+1");
    assert_eq!(csv_field("-1"), "'-1");
    assert_eq!(csv_field("@SUM(A1)"), "'@SUM(A1)");
    assert_eq!(csv_field("\tx"), "'\tx");
    assert_eq!(csv_field("=a,b"), "\"'=a,b\"");
    let (results, preds) = fixture();
    let mut out = out_of(&results, &preds);
    out.results[0].device = "=evil,x".into();
    out.results[0].objective = "@o".into();
    let csv = to_csv(&out);
    assert!(csv.contains(",\"'=evil,x\",'@o,"), "{csv}");
}

fn out_of(results: &BenchmarkResults, preds: &StoredPreds) -> SearchOutput {
    search(results, preds, &SearchRequest::default(), &|_, _| None).unwrap()
}

#[test]
fn form_parsing() {
    let f = |pairs: &[(&str, &str)]| -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    };
    let r = SearchRequest::from_form(
        &f(&[
            ("model", "a"),
            ("model", "b"),
            ("device", ""),
            ("dataset", "x,y"),
            ("tag", "night"),
            ("objective", "recall:0.9"),
            ("iou", "0.6"),
        ]),
        Objective::F1,
    )
    .unwrap();
    assert_eq!(r.models, ["a", "b"]);
    assert_eq!(r.device, None);
    assert_eq!(r.datasets, ["x", "y"]);
    assert_eq!(r.objective, Objective::Recall(0.9));
    assert_eq!(r.iou, 0.6);
    let r = SearchRequest::from_form(&f(&[("model", "all")]), Objective::F2).unwrap();
    assert!(r.models.is_empty());
    assert_eq!(r.objective, Objective::F2);
    for bad in [
        ("iou", "1.2"),
        ("objective", "f9"),
        ("device", "vulkan"),
        ("iou", "x"),
    ] {
        assert!(
            SearchRequest::from_form(&f(&[bad]), Objective::F1).is_err(),
            "{bad:?}"
        );
    }
}

#[test]
fn stored_predictions_round_trip_and_merge() {
    let (results, preds) = fixture();
    let dir = std::env::temp_dir().join(format!("bop-preds-{}", uuid::Uuid::new_v4()));
    let path = dir.join(PREDS_FILE);
    assert!(StoredPreds::load(&path).unwrap().is_none());
    preds.save(&path).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("[0,0.9,0,0,100,100]"), "{text}");
    let back = StoredPreds::load(&path).unwrap().unwrap();
    assert_eq!(back, preds);
    // The search over the loaded file equals the one over the original.
    assert_eq!(
        out_of(&results, &back).results,
        out_of(&results, &preds).results
    );
    // Merge: a model no longer in the results is dropped; a re-run model is replaced.
    let mut other = preds.runs[0].clone();
    other.model = "gone".into();
    let prev = StoredPreds {
        version: "x".into(),
        runs: vec![preds.runs[0].clone(), other],
    };
    let merged = StoredPreds::merge(Some(prev.clone()), &results, &[]);
    assert_eq!(merged.runs.len(), 1);
    assert_eq!(merged.runs[0].model, "m");
    let rerun = results.models[0].clone();
    let merged = StoredPreds::merge(Some(prev), &results, &[rerun]);
    assert!(
        merged.runs.is_empty(),
        "re-run without stored runs replaces the old ones"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn unloadable_preds_are_moved_aside_and_bad_runs_dropped() {
    let (results, preds) = fixture();
    let dir = std::env::temp_dir().join(format!("bop-preds-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(PREDS_FILE);
    preds.save(&path).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();

    // One bad run: dropped with a warning naming it; the others load.
    let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
    v["runs"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({"model": "broken", "device": "ort:cpu", "configured": "x"}));
    std::fs::write(&path, v.to_string()).unwrap();
    let (back, warnings) = StoredPreds::load_with_warnings(&path).unwrap();
    assert_eq!(back.unwrap().runs, preds.runs);
    assert_eq!(warnings.len(), 1);
    assert!(
        warnings[0].contains("'broken' on ort:cpu"),
        "{}",
        warnings[0]
    );

    // Truncated: moved aside before the new file is written.
    std::fs::write(&path, &text[..text.len() / 2]).unwrap();
    let warnings = save_beside(&dir.join("benchmark.json"), &results, &[]);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains(".bad-"), "{}", warnings[0]);
    let aside = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with(&format!("{PREDS_FILE}.bad-"))
        })
        .count();
    assert_eq!(aside, 1);
    assert!(
        StoredPreds::load(&path).unwrap().is_some(),
        "a new file was saved"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// The `benchmark-preds.json.bad-*` files in `dir`, sorted.
fn preds_asides(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with(&format!("{PREDS_FILE}.bad-"))
        })
        .map(|e| e.path())
        .collect();
    v.sort();
    v
}

/// QA-032 / QA-144: stored predictions that cannot be read (a folder in the file's place)
/// are neither set aside nor written over.
#[test]
fn unreadable_preds_are_left_alone_and_not_saved_over() {
    let (results, _) = fixture();
    let dir = crate::test_dirs::TempDir::new("preds-unreadable");
    let path = dir.join(PREDS_FILE);
    std::fs::create_dir(&path).unwrap();
    let warnings = save_beside(&dir.join("benchmark.json"), &results, &[]);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("not saved"), "{}", warnings[0]);
    assert!(warnings[0].contains("cannot be read"), "{}", warnings[0]);
    assert!(path.is_dir(), "still a folder");
    assert!(preds_asides(&dir).is_empty());
}

/// QA-057 / QA-144: two damaged files set aside in the same second are both kept.
#[test]
fn a_second_damaged_preds_file_does_not_replace_the_first() {
    let (results, _) = fixture();
    let dir = crate::test_dirs::TempDir::new("preds-twice");
    let path = dir.join(PREDS_FILE);
    std::fs::write(&path, b"first").unwrap();
    save_beside(&dir.join("benchmark.json"), &results, &[]);
    std::fs::write(&path, b"second").unwrap();
    save_beside(&dir.join("benchmark.json"), &results, &[]);
    let texts: std::collections::BTreeSet<Vec<u8>> = preds_asides(&dir)
        .iter()
        .map(|a| std::fs::read(a).unwrap())
        .collect();
    assert_eq!(
        texts,
        [b"first".to_vec(), b"second".to_vec()]
            .into_iter()
            .collect()
    );
}

/// QA-033 / QA-144: a run this build cannot read survives the merge and save: the whole
/// original file is copied aside first, once.
#[test]
fn a_dropped_preds_run_is_kept_aside_before_the_save() {
    let (results, preds) = fixture();
    let dir = crate::test_dirs::TempDir::new("preds-dropped");
    let path = dir.join(PREDS_FILE);
    let mut v = serde_json::to_value(&preds).unwrap();
    v["runs"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({"model": "m", "device": "ort:cpu", "configured": "x"}));
    let original = v.to_string();
    std::fs::write(&path, &original).unwrap();
    let warnings = save_beside(&dir.join("benchmark.json"), &results, &[]);
    assert!(
        warnings.iter().any(|w| w.contains("kept a copy")),
        "{warnings:?}"
    );
    let aside = preds_asides(&dir);
    assert_eq!(aside.len(), 1);
    assert_eq!(std::fs::read_to_string(&aside[0]).unwrap(), original);
    // Saved without the run; the next merge drops nothing and copies nothing.
    assert_eq!(StoredPreds::load(&path).unwrap().unwrap().runs, preds.runs);
    let warnings = save_beside(&dir.join("benchmark.json"), &results, &[]);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(preds_asides(&dir), aside);
}

#[test]
fn stored_preds_keep_the_most_confident_in_order() {
    let p = |c: f32| StoredPred {
        class: 0,
        confidence: c,
        bbox: [c, 0.0, 1.0, 1.0],
        window: None,
    };
    let conf = |v: &[StoredPred]| v.iter().map(|p| p.confidence).collect::<Vec<_>>();
    let few = vec![p(0.1), p(0.9)];
    assert_eq!(most_confident(few.clone(), 2), few);
    // Top 3 of 0.2 .9 .5 .9 .1 .7: .9 .9 .7, in their original order; ties keep the first.
    let v = vec![p(0.2), p(0.9), p(0.5), p(0.9), p(0.1), p(0.7)];
    assert_eq!(conf(&most_confident(v, 3)), [0.9, 0.9, 0.7]);
    let v = vec![p(0.5), p(0.6), p(0.6), p(0.6)];
    let kept = most_confident(v, 2);
    assert_eq!(conf(&kept), [0.6, 0.6]);
    assert_eq!(kept.len(), 2);
    // NaN goes last.
    assert_eq!(conf(&most_confident(vec![p(f32::NAN), p(0.3)], 1)), [0.3]);
    // The per-image cap applies to previously stored runs on merge.
    let many: Vec<StoredPred> = (0..250).map(|i| p(i as f32 / 1000.0)).collect();
    let (results, mut preds) = fixture();
    preds.runs[0].images[0].preds = many;
    let merged = StoredPreds::merge(Some(preds), &results, &[]);
    let img = &merged.runs[0].images[0].preds;
    assert_eq!(img.len(), MAX_STORED_PREDS_PER_IMAGE);
    assert_eq!(img[0].confidence, 0.15);
    assert_eq!(img.last().unwrap().confidence, 0.249);
}

#[test]
fn stored_preds_cache_hits_until_the_file_changes() {
    let dir = std::env::temp_dir().join(format!("bop-preds-cache-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(PREDS_FILE);
    let cache: &'static PredsCache = Box::leak(Box::new(IdleCache::new(CACHE_IDLE)));
    assert!(StoredPreds::load_cached_in(cache, &path).unwrap().is_none());
    let (_, preds) = fixture();
    preds.save(&path).unwrap();
    let a = StoredPreds::load_cached_in(cache, &path).unwrap().unwrap();
    assert_eq!(*a, preds);
    let b = StoredPreds::load_cached_in(cache, &path).unwrap().unwrap();
    assert!(Arc::ptr_eq(&a, &b), "same stamp: no re-parse");
    // A changed file (other length) is parsed again.
    let mut fewer = preds.clone();
    fewer.runs.truncate(1);
    fewer.save(&path).unwrap();
    let c = StoredPreds::load_cached_in(cache, &path).unwrap().unwrap();
    assert!(!Arc::ptr_eq(&a, &c));
    assert_eq!(*c, fewer);
    std::fs::remove_dir_all(&dir).ok();
}

/// The streamed read keeps the lenient rules: a bad run is dropped by name, other keys and a
/// null list are fine, a missing file is None and a broken one an error naming it.
#[test]
fn stored_preds_stream_leniently() {
    let dir = std::env::temp_dir().join(format!("bop-preds-stream-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(PREDS_FILE);
    assert!(StoredPreds::load_with_warnings(&path).unwrap().0.is_none());
    let (_, preds) = fixture();
    preds.save(&path).unwrap();
    let (back, w) = StoredPreds::load_with_warnings(&path).unwrap();
    assert_eq!(back.unwrap(), preds);
    assert!(w.is_empty(), "{w:?}");
    let mut v = serde_json::to_value(&preds).unwrap();
    v["extra"] = serde_json::json!({"nested": [1, 2]});
    v["runs"].as_array_mut().unwrap().insert(
        0,
        serde_json::json!({"model": "bad", "device": "cpu", "images": 7}),
    );
    std::fs::write(&path, v.to_string()).unwrap();
    let (back, w) = StoredPreds::load_with_warnings(&path).unwrap();
    assert_eq!(back.as_ref().unwrap(), &preds);
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].contains("dropped `runs` entry #1 ('bad' on cpu)"),
        "{}",
        w[0]
    );
    // The same as the whole-text reader it replaced.
    let text = std::fs::read_to_string(&path).unwrap();
    let (head, runs, old) =
        super::super::report::parse_lenient::<StoredPreds, StoredRun>(&text, "runs", &path)
            .unwrap();
    assert_eq!(StoredPreds { runs, ..head }, back.unwrap());
    assert_eq!(old, w);
    std::fs::write(&path, r#"{"version":"v","runs":null}"#).unwrap();
    let back = StoredPreds::load_with_warnings(&path).unwrap().0.unwrap();
    assert_eq!((back.version.as_str(), back.runs.len()), ("v", 0));
    for broken in [r#"{"runs":[{"#, r#"{"runs":5}"#, "[1]", r#"{"runs":[]} x"#] {
        std::fs::write(&path, broken).unwrap();
        let err = format!("{:#}", StoredPreds::load_with_warnings(&path).unwrap_err());
        assert!(
            err.contains("parsing") && err.contains(PREDS_FILE),
            "{broken}: {err}"
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The tag choices leave out the held-out set's per-camera tags.
#[test]
fn options_leave_out_the_per_camera_heldout_tags() {
    let (mut results, preds) = fixture();
    results.image_sets[0].images[0].tags.extend(
        [
            "heldout:all",
            "heldout:cam:back",
            "heldout:camscene:night:back",
            "camera:back",
        ]
        .map(String::from),
    );
    let o = options(&results, &preds);
    assert!(o.tags.iter().any(|t| t == "heldout:all"), "{:?}", o.tags);
    assert!(o.tags.iter().any(|t| t == "camera:back"));
    assert!(
        o.tags.iter().all(|t| !t.starts_with("heldout:cam")),
        "{:?}",
        o.tags
    );
}

/// One stored-run rule for Search and Tune (QA-124): an explicit device matches its other
/// spelling, the recommendation wins, then a CPU reference, then the first stored run.
#[test]
fn run_for_picks_like_search_and_tune() {
    let run = |model: &str, device: &str| StoredRun {
        model: model.into(),
        device: device.into(),
        timestamp: String::new(),
        classes: Vec::new(),
        configured: 0.5,
        eval_confidence: 0.1,
        images: Vec::new(),
    };
    let preds = StoredPreds {
        version: String::new(),
        runs: vec![
            run("m", "ort:coreml"),
            run("m", "openvino:gpu.0"),
            run("m", "openvino:cpu"),
            run("other", "ort:cpu"),
        ],
    };
    let dev =
        |d: Option<&str>, rec: Option<&str>| preds.run_for("M", d, rec).map(|r| r.device.as_str());
    assert_eq!(dev(Some("openvino:gpu"), None), Ok("openvino:gpu.0"));
    assert_eq!(dev(Some("GPU.0"), Some("ort:coreml")), Ok("openvino:gpu.0"));
    assert_eq!(dev(None, None), Ok("openvino:cpu"));
    assert_eq!(dev(None, Some("ort:coreml")), Ok("ort:coreml"));
    assert_eq!(dev(None, Some("ort:cuda")), Ok("openvino:cpu"));
    let e = preds.run_for("m", Some("ort:cuda"), None).unwrap_err();
    assert_eq!(
        e.to_string(),
        "no stored predictions on ort:cuda (stored: ort:coreml, openvino:gpu.0, openvino:cpu)"
    );
    // Without a CPU reference: the first stored run.
    let only = StoredPreds {
        version: String::new(),
        runs: vec![run("m", "ort:coreml"), run("m", "openvino:gpu.0")],
    };
    assert_eq!(only.run_for("m", None, None).unwrap().device, "ort:coreml");
    assert_eq!(only.run_for("x", None, None).unwrap_err(), NoRun::Empty);
    assert_eq!(NoRun::Empty.to_string(), "no stored predictions");
}
