//! Tests of the dataset check's request and preview ([`super`]): bounds, the recipe, the time, the
//! warnings and the open suggestions it replaces. The job and its parts have theirs beside them.

use super::*;

#[test]
fn the_request_parses_and_checks_its_bounds() {
    let r = RefineRequest::default();
    assert_eq!((r.folds, r.epochs), (4, 8));
    r.validate().unwrap();
    for bad in [
        RefineRequest {
            folds: 1,
            ..r.clone()
        },
        RefineRequest {
            folds: 9,
            ..r.clone()
        },
        RefineRequest {
            epochs: 0,
            ..r.clone()
        },
        RefineRequest {
            epochs: 51,
            ..r.clone()
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
    let back: RefineRequest = serde_json::from_str("{}").unwrap();
    assert_eq!(back, r);
    let f = RefineFrames::parse(" scene=ir, camera=patio,camera=front,scene=ir ").unwrap();
    assert_eq!(f.scenes, ["ir"]);
    assert_eq!(f.cameras, ["front", "patio"]);
    assert_eq!(
        f.describe(),
        "reviewed frames of scene ir, camera front+patio"
    );
    assert_eq!(
        RefineFrames::parse("").unwrap().describe(),
        "all reviewed frames"
    );
    for bad in ["scene=dusk", "status=any", "camera=", "patio"] {
        assert!(RefineFrames::parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn the_recipe_is_the_newest_finished_runs_or_rf_detr_nano() {
    let rec = |family, size: &str, imgsz: u32, batch: u32| {
        let mut r = TrainRecipe::new(family, size).unwrap();
        r.imgsz = imgsz;
        r.batch = batch;
        r.epochs = 60;
        r.patience = 12;
        r
    };
    let runs = serde_json::json!([
        record(
            "a",
            "2026-10-01T00:00:00Z",
            "done",
            rec(TrainFamily::Yolo26, "n", 640, 8)
        ),
        record(
            "b",
            "2026-10-05T00:00:00Z",
            "done",
            rec(TrainFamily::Rfdetr, "small", 448, 2)
        ),
        record(
            "c",
            "2026-10-09T00:00:00Z",
            "failed",
            rec(TrainFamily::Yolo11, "s", 640, 8)
        ),
        record("d", "2026-10-08T00:00:00Z", "done", "broken")
    ]);
    let r = newest_done_recipe(&records(&runs)).unwrap();
    assert_eq!(
        (r.family, r.size.as_str(), r.imgsz, r.batch),
        (TrainFamily::Rfdetr, "small", 448, 2)
    );
    assert!(newest_done_recipe(&[]).is_none());
    // On a config: no runs.json -> RF-DETR nano; with one -> its model, input and batch, the
    // check's epochs and no early stopping.
    let root = std::env::temp_dir().join(format!("bop-refine-recipe-{}", uuid::Uuid::new_v4()));
    let c = Config {
        download_dir: Some(root.clone()),
        ..Config::default()
    };
    let cap = super::super::capability::host_for_tests();
    let (r, from) = choose_recipe(&c, 8, &cap).unwrap();
    assert_eq!((r.family, r.size.as_str()), (TrainFamily::Rfdetr, "nano"));
    assert_eq!(
        (r.epochs, r.patience, r.patience_recommended),
        (8, 0, false)
    );
    assert!(!r.early_stopping() && r.anneal_epochs() == 0);
    // Patience 0: the convergence rule never stops the run, even on a small validation split.
    assert_eq!(r.convergence_patience(5).0, 0);
    assert!(from.contains("default"), "{from}");
    r.validate().unwrap();
    let runs_file = super::super::runs_file(&c);
    std::fs::create_dir_all(runs_file.parent().unwrap()).unwrap();
    std::fs::write(&runs_file, runs.to_string()).unwrap();
    let before = std::fs::read(&runs_file).unwrap();
    let (r, from) = choose_recipe(&c, 3, &cap).unwrap();
    assert_eq!(r.label(), "rfdetr-small");
    assert_eq!((r.imgsz, r.batch, r.epochs, r.patience), (448, 2, 3, 0));
    assert!(from.contains("rfdetr-small"), "{from}");
    assert_eq!(std::fs::read(&runs_file).unwrap(), before, "read only");
    // A runs.json that does not parse is no runs, and stays as it is.
    std::fs::write(&runs_file, "not json").unwrap();
    assert!(read_runs(&c).records.is_empty());
    let (r, from) = choose_recipe(&c, 3, &cap).unwrap();
    // That is not "no training run has finished".
    assert!(
        from.contains("it is not known")
            && from.contains(&format!("{} is damaged", runs_file.display())),
        "{from}"
    );
    assert_eq!(r.label(), "rfdetr-nano");
    assert_eq!(std::fs::read(&runs_file).unwrap(), b"not json");
    let _ = std::fs::remove_dir_all(&root);
}

/// A `runs.json` entry of run `id` with `recipe` (a value that does not parse as one makes the
/// whole record unreadable).
fn record(
    id: &str,
    created: &str,
    state: &str,
    recipe: impl serde::Serialize,
) -> serde_json::Value {
    serde_json::json!({
        "id": id, "name": id, "created": created, "state": state,
        "request": {"recipe": recipe, "datasets": []},
        "device": "cuda", "stage": null, "step": 0, "steps": 0, "percent": 0, "detail": "",
        "run_dir": ""
    })
}

/// The records of the `runs.json` list `runs` that parse, as [`read_runs`] reads them.
fn records(runs: &serde_json::Value) -> Vec<RunRecord> {
    runs.as_array()
        .unwrap()
        .iter()
        .filter_map(|r| serde_json::from_value(r.clone()).ok())
        .collect()
}

/// One `runs.json` entry as [`read_runs`] reads it.
fn typed(run: &serde_json::Value) -> RunRecord {
    serde_json::from_value(run.clone()).unwrap()
}

const GTX: &str = "NVIDIA GeForce GTX 1070 Ti";

/// A `runs.json` entry shaped like the real ones (RF-DETR nano at 384 px, batch 8, balanced to
/// 1,331 training images per epoch with 83 validation images, stopped after 51 epochs on a
/// GTX 1070 Ti; the record holds no history, `history.jsonl` does).
fn real_run(run_dir: &str) -> serde_json::Value {
    let mut recipe = TrainRecipe::new(TrainFamily::Rfdetr, "nano").unwrap();
    recipe.imgsz = 384;
    recipe.batch = 8;
    recipe.epochs = 100;
    recipe.patience = 10;
    serde_json::json!({
        "format": 1,
        "id": "20261111-020504-2fff",
        "name": "rfdetr-nano-s2",
        "created": "2026-11-11T02:05:06Z",
        "request": {"recipe": recipe, "datasets": []},
        "device": format!("{GTX} (compute capability 6.1, 7 GB, PyTorch cu126)"),
        "state": "done", "stage": null, "step": 8, "steps": 8, "percent": 100, "detail": "",
        "progress": {
            "device": "cuda:0", "epoch": 51, "epochs": 100, "batch": 168, "batches": 168,
            "elapsed_s": 7707.1700769, "eta_s": null, "phase": "export", "history": [],
            "best": {"metric": "f2", "epoch": 34, "value": 0.67},
            "batch_size": 8, "imgsz": 384,
            "settings": {"lr_schedule": "cosine", "lr_min_factor": 0.01,
                         "select_metric": "f2", "epochs": 100, "patience": 10,
                         "patience_doubled": false, "batch": 8, "workers": 0, "seed": 1,
                         "scene": "all", "gpu": GTX}
        },
        "dataset": {"classes": ["person", "car"], "train_images": 1331, "train_frames": 564,
                    "valid_images": 83, "heldout_images": 169, "warnings": []},
        "finished": "2026-11-11T06:20:49Z",
        "run_dir": run_dir
    })
}

/// History rows of `epochs` epochs at `step` seconds each after a slower first one, with a
/// pause of `pause` seconds before epoch 20 (the clock runs through pauses).
fn rows(epochs: u32, step: f64, pause: f64) -> Vec<EpochPoint> {
    (1..=epochs)
        .map(|e| EpochPoint {
            epoch: e,
            elapsed_s: 155.5 + f64::from(e - 1) * step + if e >= 20 { pause } else { 0.0 },
            metrics: BTreeMap::new(),
        })
        .collect()
}

#[test]
fn the_pace_is_the_last_runs_median_epoch_over_its_images() {
    let run = real_run("");
    let images = 1331.0 + 83.0;
    // From the history: the median epoch, untouched by an hour's pause or the first epoch.
    let p = pace_of(&typed(&run), &rows(51, 150.45, 3600.0), GTX).unwrap();
    assert!((p.s_per_image - 150.45 / images).abs() < 1e-9, "{p:?}");
    // Without a history: the record's elapsed time over its epochs (pause and all).
    let p = pace_of(&typed(&run), &[], GTX).unwrap();
    assert!(
        (p.s_per_image - 7_707.170_076_9 / 51.0 / images).abs() < 1e-9,
        "{p:?}"
    );
    // One history row: its time over its epoch.
    let one = [EpochPoint {
        epoch: 4,
        elapsed_s: 600.0,
        metrics: BTreeMap::new(),
    }];
    let p = pace_of(&typed(&run), &one, GTX).unwrap();
    assert!((p.s_per_image - 150.0 / images).abs() < 1e-9);
    // Another GPU, or none named: nothing measured here.
    assert!(pace_of(&typed(&run), &[], "NVIDIA GeForce RTX 3060").is_none());
    let mut nameless = run.clone();
    nameless["progress"]["settings"]["gpu"] = serde_json::Value::Null;
    nameless["device"] = "".into();
    assert!(pace_of(&typed(&nameless), &[], GTX).is_none());
    // The device names the GPU when the settings do not (records before RunSettings).
    let mut old = run.clone();
    old["progress"].as_object_mut().unwrap().remove("settings");
    assert!(pace_of(&typed(&old), &[], GTX).is_some());
    // No epoch, no images: none.
    let mut fresh = run.clone();
    fresh["progress"]["epoch"] = 0.into();
    assert!(pace_of(&typed(&fresh), &[], GTX).is_none());
    let mut empty = run.clone();
    empty["dataset"]["train_images"] = 0.into();
    empty["dataset"]["valid_images"] = 0.into();
    assert!(pace_of(&typed(&empty), &rows(51, 150.45, 0.0), GTX).is_none());
    let mut no_dataset = run;
    no_dataset.as_object_mut().unwrap().remove("dataset");
    assert!(pace_of(&typed(&no_dataset), &[], GTX).is_none());
}

#[test]
fn the_measured_check_takes_about_what_two_real_checks_took() {
    // 851 frames in 4 folds (213, 213, 213, 212 held out): each fold model trains on the rest,
    // 8 epochs, at the last run's pace (150.45 s per epoch of 1,414 images).
    let held = [213_usize, 213, 213, 212];
    let train: Vec<usize> = held.iter().map(|h| 851 - h).collect();
    assert_eq!(train.iter().sum::<usize>(), 3 * 851);
    let pace = pace_of(&typed(&real_run("")), &rows(51, 150.45, 0.0), GTX).unwrap();
    let none = |_: usize| -> Option<f64> { panic!("the guess is not used with a pace") };
    let s = check_seconds(&train, 8, Some(pace), none);
    let want = 150.45 / 1414.0 * 2553.0 * 8.0 + 4.0 * FOLD_OVERHEAD_S;
    assert!((s - want).abs() < 1e-6, "{s} vs {want}");
    // About 65 min; the two real checks took 4,204 s and 4,096 s (70 and 68 min).
    assert!((3850.0..3950.0).contains(&s), "{s}");
    assert_eq!(super::super::estimate::format_duration(s), "65 min");
    // The generic estimate when nothing was measured: its training time per fold plus the
    // fixed cost; a fold it cannot estimate counts the fixed cost only.
    let s = check_seconds(&train, 8, None, |n| Some(n as f64 * 0.5));
    assert!((s - (2553.0 * 0.5 + 4.0 * FOLD_OVERHEAD_S)).abs() < 1e-9);
    assert!((check_seconds(&train, 8, None, |_| None) - 4.0 * FOLD_OVERHEAD_S).abs() < 1e-9);
    assert!(check_seconds(&[], 8, Some(pace), |_| None).abs() < 1e-9);
}

#[test]
fn the_preview_says_whether_its_time_was_measured() {
    let root = std::env::temp_dir().join(format!("bop-refine-pace-{}", uuid::Uuid::new_v4()));
    let c = Config {
        download_dir: Some(root.clone()),
        ..Config::default()
    };
    let cap = super::super::capability::host_for_tests();
    let gpu = cap.resolve_gpu(None).unwrap().unwrap();
    let req = RefineRequest::default();
    // No runs.json: the generic estimate (no reviewed frame: no fold, no time either).
    let p = preview(&c, &req, &cap).unwrap();
    assert_eq!((p.seconds, p.time_basis), (None, None));
    // A finished run on this GPU with its history file: its recipe and its pace.
    let run_dir = root.join("training").join("20261111-020504-2fff");
    std::fs::create_dir_all(&run_dir).unwrap();
    let lines: String = rows(51, 150.45, 0.0)
        .iter()
        .map(|r| serde_json::to_string(r).unwrap() + "\n")
        .collect();
    std::fs::write(
        super::super::service::history::history_path(&run_dir),
        lines,
    )
    .unwrap();
    let mut run = real_run(run_dir.to_str().unwrap());
    run["progress"]["settings"]["gpu"] = gpu.name().into();
    let runs_file = super::super::runs_file(&c);
    std::fs::create_dir_all(runs_file.parent().unwrap()).unwrap();
    std::fs::write(&runs_file, serde_json::json!([run]).to_string()).unwrap();
    let chosen = choose(&read_runs(&c), 8, &cap).unwrap();
    assert_eq!(chosen.recipe.label(), "rfdetr-nano");
    let pace = measured_pace(chosen.run.as_ref().unwrap(), gpu.name()).unwrap();
    assert!(
        (pace.s_per_image - 150.45 / 1414.0).abs() < 1e-9,
        "{pace:?}"
    );
    // The same record from another GPU: not this machine's pace.
    assert_ne!(gpu.name(), GTX);
    assert!(measured_pace(chosen.run.as_ref().unwrap(), GTX).is_none());
    let text = |basis| {
        preview_text(&RefinePreview {
            dataset_dir: root.clone(),
            filter: "all reviewed frames".into(),
            frames: 851,
            left_out: LeftOut::default(),
            camera_days: 12,
            folds: Vec::new(),
            recipe: recipe_info(&chosen.recipe, &chosen.from),
            seconds: Some(3893.0),
            time_basis: basis,
            tighten: false,
            warnings: Vec::new(),
            open_suggestions: 0,
            open_tightens: 0,
            open_frames: 0,
            refused: None,
            folder_missing: false,
            mode: Mode::Folds,
            model: None,
            memory: None,
        })
    };
    assert!(
        text(Some(TimeBasis::LastRun))
            .contains("about 65 min on this GPU (from your last training run)")
    );
    assert!(text(Some(TimeBasis::Guess)).contains("(a rough guess)"));
    assert!(text(None).contains("(a rough guess)"));
    assert_eq!(
        serde_json::to_value(TimeBasis::LastRun).unwrap(),
        serde_json::json!("last_run")
    );
    let _ = std::fs::remove_dir_all(&root);
}

use crate::collect::labels::refine::{Answer, Kind, Suggestion};
use crate::collect::labels::{BoxState, LabelBox, LabelFile, Source, Status};
use crate::collect::layout::Rel;

/// A frame of `camera` on `date` in memory, with `labels`.
fn frame(camera: &str, date: &str, stem: &str, labels: LabelFile) -> ExportFrame {
    ExportFrame {
        rel: Rel {
            scene: "day".into(),
            camera: camera.into(),
            date: date.into(),
            stem: stem.into(),
        },
        name: format!("{camera}-{stem}.jpg"),
        image: PathBuf::from(format!("{stem}.jpg")),
        width: 320,
        height: 240,
        buckets: Vec::new(),
        split: export::Split::Train,
        labels,
        floor: None,
    }
}

/// `n` frames of a camera day of `camera` in fold `fold` of `s`.
fn day_in_fold(s: &mut Selected, camera: &str, n: usize, fold: usize) {
    let group = (camera.to_string(), "2026-11-10".to_string());
    for i in 0..n {
        s.frames.push(frame(
            camera,
            "2026-11-10",
            &format!("f{i:04}"),
            LabelFile::default(),
        ));
    }
    s.groups.insert(group.clone(), n);
    s.folds.insert(group, fold);
}

fn held_warnings(s: &Selected) -> Vec<String> {
    s.fold_warnings(&[], &[])
        .into_iter()
        .filter(|w| w.contains("holds out"))
        .collect()
}

#[test]
fn two_even_folds_are_no_warning_and_a_dominant_day_still_is() {
    // The real check: 851 frames in two folds of 426 and 425. Each fold model trains on the
    // other fold; one frame less is no warning.
    let mut s = Selected {
        k: 2,
        ..Selected::default()
    };
    day_in_fold(&mut s, "alpha", 426, 0);
    day_in_fold(&mut s, "bravo", 425, 1);
    assert_eq!(s.fold_frames(0).0.len(), 426);
    assert_eq!(s.fold_frames(0).1.len(), 425);
    assert!(held_warnings(&s).is_empty(), "{:?}", held_warnings(&s));
    // One camera day of 55 frames against 9 others: still a warning, for that fold only.
    let mut s = Selected {
        k: 2,
        ..Selected::default()
    };
    day_in_fold(&mut s, "big", 55, 0);
    day_in_fold(&mut s, "small", 9, 1);
    let w = held_warnings(&s);
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].starts_with("fold 1 of 2 holds out 55 frames and its model trains on only 9"),
        "{w:?}"
    );
    // The edge: training on exactly 90% of the held-out frames is fine, one fewer is not.
    for (train, warns) in [(90, false), (89, true)] {
        let mut s = Selected {
            k: 2,
            ..Selected::default()
        };
        day_in_fold(&mut s, "held", 100, 0);
        day_in_fold(&mut s, "rest", train, 1);
        assert_eq!(!held_warnings(&s).is_empty(), warns, "{train}");
    }
}

fn boxed(label: &str, bbox: [f32; 4]) -> LabelBox {
    LabelBox {
        label: label.into(),
        bbox,
        source: Source::Auto,
        score: Some(0.8),
        state: BoxState::Accepted,
        origin: None,
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: Default::default(),
    }
}

const CAR: [f32; 4] = [10.0, 10.0, 60.0, 50.0];
const FAR: [f32; 4] = [150.0, 100.0, 200.0, 160.0];

fn suggestion(kind: Kind, target: Option<[f32; 4]>, bbox: Option<[f32; 4]>) -> Suggestion {
    Suggestion {
        kind,
        target,
        target_label: target.map(|_| "car".into()),
        bbox,
        label: Some("car".into()),
        score: Some(0.7),
        why: "a fold model disagreed".into(),
        spot: None,
        answer: None,
        run: "r1".into(),
    }
}

fn reviewed(refine: Vec<Suggestion>) -> LabelFile {
    LabelFile {
        status: Status::Reviewed,
        reviewed_at: Some("2026-11-10T00:00:00Z".into()),
        boxes: vec![boxed("car", CAR)],
        refine,
        ..LabelFile::default()
    }
}

#[test]
fn the_open_suggestions_a_check_replaces_are_its_kinds_unanswered_and_live() {
    let classes: Vec<String> = ["car", "dog", "person"].map(String::from).to_vec();
    let hidden = vec!["person".to_string()];
    let wanted = Wanted {
        classes: &classes,
        hidden: &hidden,
    };
    let add = || suggestion(Kind::Add, None, Some(FAR));
    let verify = || suggestion(Kind::Verify, Some(CAR), None);
    let relabel = || {
        let mut s = suggestion(Kind::Relabel, Some(CAR), None);
        s.label = Some("dog".into());
        s
    };
    let answered = || {
        let mut s = add();
        s.answer = Some(Answer::Dismissed);
        s
    };
    // Live, of the closer look's kind: counted apart (only a check with the look touches it).
    let tighten = suggestion(Kind::Tighten, Some(CAR), Some([12.0, 12.0, 58.0, 48.0]));
    // Stale (its box is not there) or of a hidden class: nobody sees them.
    let stale = suggestion(Kind::Verify, Some([1.0, 1.0, 9.0, 9.0]), None);
    let mut hidden_add = add();
    hidden_add.label = Some("person".into());
    let frames = [
        frame("a", "d1", "f1", reviewed(vec![add(), verify()])),
        frame("a", "d1", "f2", reviewed(vec![relabel(), answered()])),
        frame("b", "d1", "f3", reviewed(vec![answered(), tighten.clone()])),
        frame("b", "d1", "f4", reviewed(vec![stale, hidden_add])),
        frame("b", "d2", "f5", reviewed(vec![])),
    ];
    let open = open_to_replace(&frames, &wanted);
    assert_eq!(
        open,
        OpenCounts {
            folds: 3,
            fold_frames: 2,
            tightens: 1,
            any_frames: 3
        }
    );
    // Without the look the tighten is not touched, so not counted; with it, it is.
    assert_eq!(open.for_check(false), (3, 0, 2));
    assert_eq!(open.for_check(true), (3, 1, 3));
    assert_eq!(
        crate::collect::labels::refine::live(&frames[2].labels, Some(&wanted)).len(),
        1
    );
    // An answered or stale tighten is not counted.
    let mut done = tighten.clone();
    done.answer = Some(Answer::Dismissed);
    let gone = suggestion(Kind::Tighten, Some([1.0, 1.0, 9.0, 9.0]), Some(FAR));
    let more = [frame("c", "d1", "f6", reviewed(vec![done, gone]))];
    assert_eq!(open_to_replace(&more, &wanted), OpenCounts::default());
    assert_eq!(open_to_replace(&[], &wanted), OpenCounts::default());
}

#[test]
fn short_fold_models_are_weak_for_every_family() {
    for family in [
        TrainFamily::Yolo26,
        TrainFamily::Yolo11,
        TrainFamily::Yolov8,
        TrainFamily::Rfdetr,
        TrainFamily::Rtdetrv2,
        TrainFamily::Dfine,
    ] {
        let min = super::super::recipe::recommended(family).min_epochs;
        for e in *EPOCHS.start()..=*EPOCHS.end() {
            assert_eq!(weak_epochs(family, e), e * 2 < min, "{family:?} {e}");
        }
        // The real case (1 epoch) is weak, the default (8) is not.
        assert!(weak_epochs(family, 1) && !weak_epochs(family, DEFAULT_EPOCHS));
    }
    assert!(weak_epochs(TrainFamily::Rfdetr, 4) && !weak_epochs(TrainFamily::Rfdetr, 5));
    assert_eq!(
        weak_epochs_warning(TrainFamily::Rfdetr, 1, 0),
        "1 epoch per fold model is under half the 10 epochs RF-DETR training takes before it \
             may stop: fold models this short find little (on one dataset, fold models of 1 epoch \
             found no missing box where fold models of 8 epochs found 123), so the check says \
             little about the labels"
    );
    let w = weak_epochs_warning(TrainFamily::Yolo26, 3, 5);
    assert!(w.starts_with("3 epochs per fold model"), "{w}");
    assert!(
        w.ends_with(", and the open suggestions it replaces likely came from stronger fold models"),
        "{w}"
    );
}

#[test]
fn the_replace_warning_counts_suggestions_and_frames() {
    assert_eq!(
        replace_warning(139, 0, 52),
        "this check replaces the 139 open suggestions on 52 frames with what its fold models \
             find; answered ones stay. Answer them on the Review tab first, or run it to recompute \
             them"
    );
    assert!(
        replace_warning(1, 0, 1)
            .starts_with("this check replaces the 1 open suggestion on 1 frame with")
    );
    // With the closer look: its open proposed boxes, as a bound.
    assert_eq!(
        replace_warning(139, 6, 55),
        "this check replaces the 139 open suggestions on 55 frames with what its fold models \
             find, and up to 6 open proposed boxes for loose labels with what its closer look \
             finds; answered ones stay. Answer them on the Review tab first, or run it to \
             recompute them"
    );
    assert_eq!(
        replace_warning(0, 1, 1),
        "this check replaces up to 1 open proposed box for loose labels on 1 frame with what \
             its closer look finds; answered ones stay. Answer them on the Review tab first, or \
             run it to recompute them"
    );
}

#[test]
fn the_preview_counts_the_open_suggestions_and_warns_first() {
    use crate::collect::labels::bulk::test_support::put_frame_at;
    let root = std::env::temp_dir().join(format!("bop-refine-open-{}", uuid::Uuid::new_v4()));
    let mut c = Config {
        download_dir: Some(root.clone()),
        ..Config::default()
    };
    let dataset = root.join("dataset");
    c.collect.dir = Some(dataset.clone());
    let cap = super::super::capability::host_for_tests();
    let put = |stem: &str, refine: Vec<Suggestion>| {
        let rel = put_frame_at(
            &dataset,
            "patio",
            stem,
            (320, 240),
            None,
            vec![boxed("car", CAR)],
        );
        let path = crate::collect::labels::Frame::resolve(&dataset, &rel)
            .unwrap()
            .labels;
        let mut f = crate::collect::labels::read(&path).unwrap().unwrap();
        f.status = Status::Reviewed;
        f.reviewed_at = Some("2026-11-10T00:00:00Z".into());
        f.refine = refine;
        crate::collect::labels::write(&path, &f).unwrap();
    };
    put("a1", vec![]);
    // Nothing open: no warning about it, and 8 epochs are not weak.
    let p = preview(&c, &RefineRequest::default(), &cap).unwrap();
    assert_eq!((p.open_suggestions, p.open_frames), (0, 0));
    assert!(
        !p.warnings
            .iter()
            .any(|w| w.contains("open suggestion") || w.contains("per fold model")),
        "{:?}",
        p.warnings
    );
    put(
        "a2",
        vec![
            suggestion(Kind::Add, None, Some(FAR)),
            suggestion(Kind::Verify, Some(CAR), None),
        ],
    );
    put("a3", vec![suggestion(Kind::Add, None, Some(FAR))]);
    let p = preview(&c, &RefineRequest::default(), &cap).unwrap();
    assert_eq!((p.open_suggestions, p.open_frames), (3, 2));
    assert_eq!(p.warnings[0], replace_warning(3, 0, 2), "{:?}", p.warnings);
    assert!(
        p.refused.is_some(),
        "3 frames are too few, and still counted"
    );
    let text = preview_text(&p);
    assert!(
        text.contains(&format!("warning: {}\n", replace_warning(3, 0, 2))),
        "{text}"
    );
    // The frame filter narrows what is replaced.
    let elsewhere = RefineRequest {
        frames: RefineFrames::parse("camera=front").unwrap(),
        ..RefineRequest::default()
    };
    let p = preview(&c, &elsewhere, &cap).unwrap();
    assert_eq!((p.open_suggestions, p.open_frames), (0, 0));
    // One epoch: the second warning, which says the open ones came from stronger models.
    let short = RefineRequest {
        epochs: 1,
        ..RefineRequest::default()
    };
    let p = preview(&c, &short, &cap).unwrap();
    let family = choose_recipe(&c, 1, &cap).unwrap().0.family;
    assert_eq!(
        p.warnings[1],
        weak_epochs_warning(family, 1, 3),
        "{:?}",
        p.warnings
    );
    assert!(preview_text(&p).contains("warning: 1 epoch per fold model"));
    // RF-DETR L's weights are not here: no closer look, said once, last.
    assert!(!p.tighten);
    assert_eq!(p.warnings.last(), Some(&tighten::skipped_warning()));
    assert_eq!(
        start_warnings(&p, Some(family)),
        vec![
            replace_warning(3, 0, 2),
            weak_epochs_warning(family, 1, 3),
            tighten::skipped_warning()
        ]
    );
    assert!(preview_text(&p).contains("loose labels: counted only (no closer look)"));
    // Asked for, or told not to: no such warning.
    for asked in [Some(true), Some(false)] {
        let p = preview(
            &c,
            &RefineRequest {
                tighten: asked,
                ..short.clone()
            },
            &cap,
        )
        .unwrap();
        assert_eq!(p.tighten, asked == Some(true));
        assert!(
            !p.warnings.contains(&tighten::skipped_warning()),
            "{:?}",
            p.warnings
        );
    }
    // An open better box of an earlier look: counted (as a bound) and warned about only when
    // the check takes the closer look, which may replace it; without the look it is untouched.
    put(
        "a4",
        vec![suggestion(
            Kind::Tighten,
            Some(CAR),
            Some([12.0, 12.0, 58.0, 48.0]),
        )],
    );
    let with = |tighten: Option<bool>| {
        preview(
            &c,
            &RefineRequest {
                tighten,
                ..RefineRequest::default()
            },
            &cap,
        )
        .unwrap()
    };
    let p = with(Some(false));
    assert_eq!(
        (p.open_suggestions, p.open_tightens, p.open_frames),
        (3, 0, 2)
    );
    assert_eq!(p.warnings[0], replace_warning(3, 0, 2));
    let p = with(Some(true));
    assert_eq!(
        (p.open_suggestions, p.open_tightens, p.open_frames),
        (3, 1, 3)
    );
    assert_eq!(p.warnings[0], replace_warning(3, 1, 3), "{:?}", p.warnings);
    assert_eq!(
        start_warnings(&p, Some(family))[0],
        replace_warning(3, 1, 3)
    );
    assert!(
        preview_text(&p).contains("loose labels: a closer look by RF-DETR L"),
        "{}",
        preview_text(&p)
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn the_closer_look_is_on_by_default_only_with_its_weights_and_its_time_is_said() {
    let root = std::env::temp_dir().join(format!("bop-refine-tighten-{}", uuid::Uuid::new_v4()));
    let c = Config {
        download_dir: Some(root.clone()),
        allow_large_downloads: true,
        ..Config::default()
    };
    let req = RefineRequest::default();
    assert!(!tighten_weights_ready(&c));
    assert!(!tighten_on(&c, &req));
    assert!(tighten_on(
        &c,
        &RefineRequest {
            tighten: Some(true),
            ..req.clone()
        }
    ));
    // The weights on disk (every part at its pinned size): on unless told not to.
    let paths = TrainPaths::for_config(&c);
    let (res, dir) = crate::training::overlaps::rfdetr_weights(&paths).unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    for p in res.parts {
        let f = std::fs::File::create(dir.join(p.file_name)).unwrap();
        f.set_len(p.size).unwrap();
    }
    assert!(tighten_weights_ready(&c));
    assert!(tighten_on(&c, &req));
    assert!(!tighten_on(
        &c,
        &RefineRequest {
            tighten: Some(false),
            ..req.clone()
        }
    ));
    // The time line bounds the look per loose label (no promise of minutes); the basis stays
    // the folds'.
    let text = |tighten: bool| {
        preview_text(&RefinePreview {
            dataset_dir: root.clone(),
            filter: "all reviewed frames".into(),
            frames: 851,
            left_out: LeftOut::default(),
            camera_days: 12,
            folds: Vec::new(),
            recipe: RecipeInfo {
                model: "rfdetr-nano".into(),
                imgsz: 384,
                epochs: 8,
                batch: 8,
                from: "the default".into(),
            },
            seconds: Some(4100.0),
            time_basis: Some(TimeBasis::LastRun),
            tighten,
            warnings: Vec::new(),
            open_suggestions: 0,
            open_tightens: 0,
            open_frames: 0,
            refused: None,
            folder_missing: false,
            mode: Mode::Folds,
            model: None,
            memory: None,
        })
    };
    let on = text(true);
    assert!(
        on.contains(&format!(
            "(from your last training run); {}\n",
            tighten::time_line()
        )),
        "{on}"
    );
    assert!(
        on.contains("loose labels: a closer look by RF-DETR L"),
        "{on}"
    );
    assert!(!text(false).contains("closer look adds"));
    let _ = std::fs::remove_dir_all(&root);
}
