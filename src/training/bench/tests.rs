//! Tests of the benchmark at the end of a run ([`super`]): waiting for and cancelling one, the
//! devices and image sets, the summary, the kept baseline and the measured recall.

use super::*;

fn ctx_with(device: Option<&str>) -> RunContext {
    let mut config = crate::config::Config::default();
    config.models = vec![crate::config::ModelConfig {
        name: Some("custom-1".into()),
        path: "models/custom-1.onnx".into(),
        device: device.map(str::to_string),
        ..Default::default()
    }];
    RunContext {
        config,
        results_path: "benchmark.json".into(),
        runtimes: None,
        loaded: Default::default(),
        resources: None,
        profile: None,
        metrics: None,
    }
}

/// A fake benchmark that ignores the cancel for a while (a model compile), then stops.
fn compiling(svc: &Arc<BenchmarkService>, busy: Duration) -> u64 {
    let req = RunRequest::defaults(&crate::config::Config::default().benchmark);
    svc.start_job_run(req, move |h| {
        let t = Instant::now();
        while t.elapsed() < busy || !h.is_cancelled() {
            std::thread::sleep(Duration::from_millis(5));
        }
        Err(anyhow!(Cancelled))
    })
    .unwrap()
}

#[test]
fn a_cancelled_benchmark_is_waited_for_until_it_stopped() {
    let svc = BenchmarkService::new();
    let ours = compiling(&svc, Duration::from_millis(300));
    let cancel = AtomicBool::new(true);
    let ms = Duration::from_millis;
    let t = Instant::now();
    let e = wait_own(&svc, ours, &cancel, ms(10_000), ms(5), ms(50)).unwrap_err();
    assert!(e.downcast_ref::<Cancelled>().is_some());
    assert!(t.elapsed() >= ms(250), "returned before the compile ended");
    assert!(
        !svc.is_running(),
        "the benchmark had stopped when the run went on"
    );
}

/// A cancelled benchmark that could not save its finished model says so to the training run too.
#[test]
fn what_a_cancelled_benchmark_did_not_save_is_passed_on() {
    let ms = Duration::from_millis;
    for (more, want) in [
        (None, "cancelled"),
        (
            Some("m was not saved"),
            "m was not saved: benchmark cancelled",
        ),
    ] {
        let svc = BenchmarkService::new();
        let req = RunRequest::defaults(&crate::config::Config::default().benchmark);
        let ours = svc
            .start_job_run(req, move |h| {
                while !h.is_cancelled() {
                    std::thread::sleep(Duration::from_millis(5));
                }
                let e = anyhow::Error::new(crate::benchmark::Cancelled);
                Err(match more {
                    Some(m) => e.context(m),
                    None => e,
                })
            })
            .unwrap();
        let cancel = AtomicBool::new(true);
        let e = wait_own(&svc, ours, &cancel, ms(10_000), ms(5), ms(50)).unwrap_err();
        assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
        assert_eq!(e.to_string(), want);
    }
}

#[test]
fn the_wait_for_a_cancelled_benchmark_is_bounded() {
    let svc = BenchmarkService::new();
    let ours = compiling(&svc, Duration::from_secs(5));
    let cancel = AtomicBool::new(true);
    let ms = Duration::from_millis;
    let t = Instant::now();
    let e = wait_own(&svc, ours, &cancel, ms(100), ms(5), ms(20)).unwrap_err();
    assert!(e.downcast_ref::<Cancelled>().is_some());
    assert!(t.elapsed() < Duration::from_secs(3));
    assert!(svc.is_running(), "past the bound the run ends anyway");
    svc.wait_idle(Duration::from_secs(10));
}

#[test]
fn only_its_own_benchmark_is_waited_for() {
    let svc = BenchmarkService::new();
    let ms = Duration::from_millis;
    // Not ours (another start), or ours already over: no wait, no cancel.
    let other = compiling(&svc, ms(0));
    let cancel = AtomicBool::new(false);
    let t = Instant::now();
    wait_own(&svc, other + 1, &cancel, ms(100), ms(5), ms(20)).unwrap();
    wait_own(&svc, other - 1, &cancel, ms(100), ms(5), ms(20)).unwrap();
    assert!(t.elapsed() < Duration::from_secs(1));
    assert!(svc.is_running(), "another run's benchmark is left alone");
    svc.cancel();
    assert!(svc.wait_idle(Duration::from_secs(10)));
    // Ours, not cancelled: waited for until it ends.
    let ours = compiling(&svc, ms(0));
    let stopper = {
        let svc = svc.clone();
        std::thread::spawn(move || {
            std::thread::sleep(ms(100));
            svc.cancel();
        })
    };
    wait_own(&svc, ours, &cancel, ms(100), ms(5), ms(20)).unwrap();
    assert!(!svc.is_running());
    stopper.join().unwrap();
}

/// Audit 2026-11 (QA-099): our benchmark ended and another one (the Benchmark page) started
/// before the stage looked again. Our id neither waits on it, cancels it (also with the
/// run's cancel set) nor reads its results as ours.
#[test]
fn a_benchmark_started_after_ours_is_neither_read_nor_cancelled() {
    let svc = BenchmarkService::new();
    let ms = Duration::from_millis;
    let req = RunRequest::defaults(&crate::config::Config::default().benchmark);
    let ours = svc
        .start_job_run(req.clone(), |_| Ok("ours".into()))
        .unwrap();
    assert!(svc.wait_idle(Duration::from_secs(10)));
    // Ended, nothing after it: its own status.
    assert_eq!(
        own_status(&svc, ours).unwrap().message.as_deref(),
        Some("ours")
    );
    let theirs = compiling(&svc, ms(0));
    assert_ne!(theirs, ours);
    let cancel = AtomicBool::new(true);
    let t = Instant::now();
    wait_own(&svc, ours, &cancel, ms(100), ms(5), ms(20)).unwrap();
    assert!(t.elapsed() < Duration::from_secs(1));
    assert!(!svc.cancel_run(ours), "not ours to cancel");
    std::thread::sleep(ms(50));
    assert!(svc.is_running(), "the later benchmark keeps running");
    assert!(svc.is_run_running(theirs) && !svc.is_run_running(ours));
    let e = own_status(&svc, ours).unwrap_err();
    assert!(
        format!("{e:#}").contains("another benchmark started"),
        "{e:#}"
    );
    assert!(svc.status_of(theirs).is_some_and(|s| s.running));
    assert!(svc.cancel_run(theirs));
    assert!(svc.wait_idle(Duration::from_secs(10)));
}

/// Short waits for [`run_with`] tests.
fn quick(busy: Duration) -> Waits {
    let ms = Duration::from_millis;
    Waits {
        busy,
        retry: ms(10),
        stop: ms(10_000),
        poll: ms(5),
        log_every: ms(50),
    }
}

/// A fake benchmark of `model` that reports one result (its model only) and ends.
fn finishes(svc: &Arc<BenchmarkService>, req: RunRequest, model: &str) -> Result<u64, StartError> {
    let m: ModelResult = serde_json::from_value(serde_json::json!({ "model": model })).unwrap();
    svc.start_job_run(req, move |h| {
        h.push_done(m);
        Ok("ours".into())
    })
}

/// [`run_with`] on `custom-1` (on its own device, no runtime) with one built-in set.
fn bench_custom(
    svc: &Arc<BenchmarkService>,
    start: &Start<'_>,
    cancel: &AtomicBool,
    waits: Waits,
) -> Result<Option<BenchSummary>> {
    run_with(
        svc,
        start,
        &|| ctx_with(Some("openvino:cpu")),
        "custom-1",
        vec![DatasetRef::Id("coco-cctv".into())],
        &[],
        cancel,
        waits,
    )
}

/// N155: the summary carries the fingerprint of the held-out set's labels, not that of a built-in
/// set beside it; a record without one loads and is written without the key.
#[test]
fn the_summary_carries_the_heldout_labels() {
    let svc = BenchmarkService::new();
    let start = |_c: RunContext, req: RunRequest| {
        let m = serde_json::json!({"model": "custom-1", "label_prints": {"heldout-custom-1": "h1", "coco-cctv": "c1"}});
        let m: ModelResult = serde_json::from_value(m).unwrap();
        svc.start_job_run(req, move |h| {
            h.push_done(m);
            Ok("ours".into())
        })
    };
    let run = |sets: Vec<DatasetRef>| {
        run_with(
            &svc,
            &start,
            &|| ctx_with(Some("openvino:cpu")),
            "custom-1",
            sets,
            &[],
            &AtomicBool::new(false),
            quick(Duration::from_secs(60)),
        )
        .unwrap()
        .expect("a summary")
    };
    let extra = ["coco-cctv".to_string()];
    let b = run(datasets("custom-1", Some(Path::new("/x/heldout")), &extra));
    assert_eq!(b.heldout_labels.as_deref(), Some("h1"));
    assert_eq!(serde_json::to_value(&b).unwrap()["heldout_labels"], "h1");
    let b = run(datasets("custom-1", None, &extra));
    assert_eq!(b.heldout_labels, None);
    assert!(
        serde_json::to_value(&b)
            .unwrap()
            .get("heldout_labels")
            .is_none()
    );
}

/// Audit 2026-11 (QA-250): a benchmark already running is waited for, then ours starts
/// and its own result is read.
#[test]
fn run_waits_for_a_running_benchmark_then_starts_its_own() {
    let svc = BenchmarkService::new();
    let req = RunRequest::defaults(&crate::config::Config::default().benchmark);
    let theirs = svc
        .start_job_run(req, |_| {
            std::thread::sleep(Duration::from_millis(200));
            Ok("theirs".into())
        })
        .unwrap();
    let tries = std::sync::atomic::AtomicUsize::new(0);
    let start = |_c: RunContext, req: RunRequest| {
        tries.fetch_add(1, Ordering::Relaxed);
        let r = finishes(&svc, req.clone(), "custom-1");
        if let Ok(id) = r {
            // What it was asked to run: the model on its own device, the set, no burst.
            assert_eq!(req.models, ["custom-1"]);
            assert_eq!(req.devices, ["openvino:cpu"]);
            assert!(!req.burst.enabled);
            assert_ne!(id, theirs);
        }
        r
    };
    let cancel = AtomicBool::new(false);
    let got = bench_custom(&svc, &start, &cancel, quick(Duration::from_secs(60)))
        .unwrap()
        .expect("a summary");
    assert!(
        tries.load(Ordering::Relaxed) > 1,
        "started while another ran"
    );
    assert_eq!(got.heldout_fingerprint, None);
    assert!(!svc.is_running());
    // No set: nothing started.
    let none = run_with(
        &svc,
        &start,
        &|| ctx_with(Some("openvino:cpu")),
        "custom-1",
        Vec::new(),
        &[],
        &cancel,
        quick(Duration::from_secs(60)),
    );
    assert!(none.unwrap().is_none());
}

/// A cancel while our benchmark runs cancels it, waits for it to stop and answers
/// [`Cancelled`]; the service is idle after.
#[test]
fn a_cancel_during_the_run_stops_its_benchmark() {
    let svc = BenchmarkService::new();
    let cancel = Arc::new(AtomicBool::new(false));
    let start = |_c: RunContext, req: RunRequest| {
        let id = svc.start_job_run(req, |h| {
            while !h.is_cancelled() {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(anyhow!(Cancelled))
        });
        let cancel = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            cancel.store(true, Ordering::Relaxed);
        });
        id
    };
    let e = bench_custom(&svc, &start, &cancel, quick(Duration::from_secs(60))).unwrap_err();
    assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
    assert!(!svc.is_running(), "the run's benchmark stopped first");
    // Cancelled before it started: nothing starts.
    let never = |_c: RunContext, _r: RunRequest| -> Result<u64, StartError> {
        panic!("started after a cancel")
    };
    let e = bench_custom(&svc, &never, &cancel, quick(Duration::from_secs(60))).unwrap_err();
    assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
}

/// Another benchmark that outlasts the busy wait: the run gives up with the "kept running"
/// error and leaves that benchmark running.
#[test]
fn a_benchmark_that_keeps_running_past_the_busy_wait_is_left_alone() {
    let svc = BenchmarkService::new();
    let theirs = compiling(&svc, Duration::ZERO);
    let start = |_c: RunContext, req: RunRequest| finishes(&svc, req, "custom-1");
    let cancel = AtomicBool::new(false);
    let e = bench_custom(&svc, &start, &cancel, quick(Duration::from_millis(100))).unwrap_err();
    assert!(
        format!("{e:#}").contains("another benchmark kept running for"),
        "{e:#}"
    );
    assert!(svc.is_run_running(theirs), "theirs is not cancelled");
    assert!(svc.cancel_run(theirs));
    assert!(svc.wait_idle(Duration::from_secs(10)));
}

/// Our benchmark ended and another one started before the run read its result: the run
/// neither reads the other's result as its own nor cancels it.
#[test]
fn run_never_reads_or_cancels_a_benchmark_started_after_its_own() {
    let svc = BenchmarkService::new();
    let theirs = std::sync::Mutex::new(None);
    let start = |_c: RunContext, req: RunRequest| {
        let ours = finishes(&svc, req, "custom-1")?;
        assert!(svc.wait_idle(Duration::from_secs(10)));
        *theirs.lock().unwrap() = Some(compiling(&svc, Duration::ZERO));
        Ok(ours)
    };
    let cancel = AtomicBool::new(false);
    let e = bench_custom(&svc, &start, &cancel, quick(Duration::from_secs(60))).unwrap_err();
    assert!(
        format!("{e:#}").contains("another benchmark started right after"),
        "{e:#}"
    );
    let theirs = theirs.lock().unwrap().expect("the other benchmark started");
    assert!(
        svc.is_run_running(theirs),
        "the later benchmark keeps running"
    );
    assert!(svc.cancel_run(theirs));
    assert!(svc.wait_idle(Duration::from_secs(10)));
}

#[test]
fn devices_are_the_chosen_ones_else_the_models_own() {
    // Chosen devices win, in order.
    let mut c = ctx_with(Some("openvino:cpu"));
    let chosen = ["ort:cuda:0".to_string(), "openvino:gpu.0".to_string()];
    assert_eq!(devices_for(&mut c, "custom-1", &chosen).unwrap(), chosen);
    // None chosen: the model's own device, one only, without starting any runtime.
    assert_eq!(
        devices_for(&mut c, "custom-1", &[]).unwrap(),
        ["openvino:cpu"]
    );
    assert!(c.runtimes.is_none());
    assert!(devices_for(&mut c, "other", &[]).is_err());
}

#[test]
fn baseline_skip_reasons() {
    let new = vec!["person".to_string(), "car".to_string()];
    let skip = |d, c, l| baseline_skip(d, "new-model", &new, c, l);
    let coco = ["person".to_string(), "dog".to_string()];
    assert_eq!(skip(Some("IPcam"), Some(&coco[..]), true), None);
    // An unreadable class list does not stop it: the run will tell.
    assert_eq!(skip(Some("IPcam"), None, true), None);
    assert_eq!(skip(Some("IPcam"), Some(&[]), true), None);
    assert!(skip(None, None, true).unwrap().contains("no model"));
    let e = skip(Some("New-Model.onnx"), None, true).unwrap();
    assert!(e.contains("default model itself"), "{e}");
    let e = skip(Some("IPcam"), Some(&coco[..]), false).unwrap();
    assert!(
        e.contains("IPcam is not loaded") && e.contains("Benchmark page"),
        "{e}"
    );
    let dogs = ["dog".to_string()];
    let e = skip(Some("IPcam"), Some(&dogs[..]), true).unwrap();
    assert!(
        e.contains("none of the classes") && e.contains("person, car"),
        "{e}"
    );
    // Same class under two spellings: shared.
    let cycles = ["motorbike".to_string()];
    let m = ["motorcycle".to_string()];
    assert_eq!(
        baseline_skip(Some("a"), "b", &m, Some(&cycles[..]), true),
        None
    );
}

fn summary(person: f64, alerts: usize) -> BenchSummary {
    BenchSummary {
        datasets: vec!["heldout-x".into()],
        images: 251,
        threshold: Some(0.5),
        person_recall: Some(person),
        vehicle_recall: Some(0.8),
        empty_frames: Some(120),
        empty_frame_alerts: Some(alerts),
        ..BenchSummary::default()
    }
}

#[test]
fn compare_text_sets_both_models_side_by_side() {
    let new = summary(0.91, 3);
    let base = Baseline {
        model: "IPcam".into(),
        summary: Some(summary(0.72, 9)),
        note: None,
        ..Baseline::default()
    };
    let t = compare_text(Some(&new), Some(&base));
    assert_eq!(
        t,
        "On 251 held-out frames: new finds 91% of people, 80% of vehicles, false alerts 3 on \
             120 empty frames (threshold 0.50); the default when it trained (IPcam) finds 72% of \
             people, 80% of vehicles, false alerts 9 on 120 empty frames (threshold 0.50)."
    );
    // A default that trained on these frames has a lead the reader must see.
    let mut unfair = base.clone();
    unfair.summary.as_mut().unwrap().trained_on_share = Some(0.25);
    assert!(compare_text(Some(&new), Some(&unfair)).contains("25% of these frames"));
    // Skipped, or never tried.
    let skipped = Baseline {
        model: "IPcam".into(),
        summary: None,
        note: Some("IPcam is not loaded".into()),
        ..Baseline::default()
    };
    assert_eq!(
        compare_text(Some(&new), Some(&skipped)),
        "Not compared with the default model it had when it trained: IPcam is not loaded."
    );
    assert_eq!(compare_text(Some(&new), None), "");
    assert_eq!(compare_text(None, Some(&base)), "");
    // With a built-in set beside the held-out frames the words say so.
    let mut more = new.clone();
    more.datasets.push("nir-night".into());
    assert!(compare_text(Some(&more), Some(&base)).contains("frames (heldout-x + nir-night)"));
}

#[test]
fn the_chip_only_shows_a_share_above_zero() {
    assert_eq!(trained_chip(0.0), None);
    assert_eq!(trained_chip(f64::NAN), None);
    assert_eq!(
        trained_chip(0.625).as_deref(),
        Some("63% of these frames are its own training frames")
    );
    assert!(
        trained_chip(0.001).unwrap().starts_with("1%"),
        "never rounds away"
    );
    let mut m = result(vec![], false);
    m.trained_on_share = Some(0.5);
    assert_eq!(summarize(&m).trained_on_share, Some(0.5));
}

#[test]
fn datasets_put_the_heldout_set_first() {
    let d = datasets(
        "night-yolo26n-x",
        Some(Path::new("/r/data/heldout")),
        &["nir-night".into()],
    );
    assert_eq!(d.len(), 2);
    assert_eq!(
        d[0],
        DatasetRef::Dir {
            dir: "/r/data/heldout".into(),
            gt: None,
            name: Some("heldout-night-yolo26n-x".into())
        }
    );
    assert_eq!(d[1], DatasetRef::Id("nir-night".into()));
    assert!(datasets("x", None, &[]).is_empty());
}

fn breakdown(key: &str, images: usize, ap: f64) -> Breakdown {
    Breakdown {
        key: key.into(),
        images,
        gt: images,
        precision: None,
        recall: None,
        f1: None,
        ap50: Some(ap + 0.2),
        ap50_95: Some(ap),
        relative: false,
        roc_auc: None,
        ap_basis: None,
        per_class: vec![],
    }
}

fn cr(class: &str, gt: usize, missed: usize) -> ClassRecall {
    ClassRecall::new(class, gt, missed)
}

/// [`breakdown`] with per-class recall.
fn cells(key: &str, per_class: Vec<ClassRecall>) -> Breakdown {
    Breakdown {
        per_class,
        ..breakdown(key, 10, 0.5)
    }
}

/// A trained model's result on its held-out set (+ `extra` datasets) with `tags`.
fn result(tags: Vec<Breakdown>, extra: bool) -> ModelResult {
    use crate::benchmark::report::test_support::{dev, model, scene};
    let mut d = dev("openvino:cpu", 12.0, scene());
    let overall = crate::benchmark::metrics::Summary {
        images: 30,
        ap50: Some(0.7),
        ap50_95: Some(0.4),
        person_recall: Some(0.39),
        vehicle_recall: Some(0.67),
        empty_frames: Some(130),
        empty_frame_alerts: Some(4),
        ..Default::default()
    };
    d.run.as_mut().unwrap().accuracy = Some(crate::benchmark::AccuracyReport {
        ground_truth: "ground truth".into(),
        relative: false,
        classes: vec!["person".into()],
        threshold: 0.5,
        overall,
        by_dataset: vec![],
        by_tag: tags,
        all_classes: None,
        sweep: None,
        frame_roc: None,
    });
    let mut m = model(vec![d], Some("openvino:cpu"));
    m.datasets = vec!["heldout-x".into()];
    if extra {
        m.datasets.push("nir-night".into());
    }
    m
}

/// False person alerts and the AP's classes reach the summary and the Use card's words.
#[test]
fn person_alerts_and_the_ap_basis_reach_the_summary_and_the_text() {
    use crate::benchmark::metrics::{ApBasis, ClassAlerts};
    let basis = ApBasis {
        min_gt: 20,
        classes: vec!["car".into(), "person".into()],
        fell_back: false,
    };
    let mut m = result(vec![], false);
    let acc = m.devices[0]
        .run
        .as_mut()
        .unwrap()
        .accuracy
        .as_mut()
        .unwrap();
    acc.overall.ap_basis = Some(basis.clone());
    acc.overall.class_alerts = vec![
        ClassAlerts {
            class: "person".into(),
            frames_without: 210,
            alerts: 3,
        },
        ClassAlerts {
            class: "car".into(),
            frames_without: 5,
            alerts: 1,
        },
    ];
    let b = summarize(&m);
    assert_eq!(b.ap_basis.as_ref(), Some(&basis));
    assert_eq!(
        (b.person_free_frames, b.person_false_alerts),
        (Some(210), Some(3))
    );
    let j = serde_json::to_value(&b).unwrap();
    assert_eq!(j["person_false_alerts"], 3);
    assert_eq!(j["ap_basis"]["classes"][1], "person");
    // The all-classes AP brings its own basis.
    let all_basis = ApBasis {
        classes: vec!["car".into()],
        ..basis.clone()
    };
    m.devices[0]
        .run
        .as_mut()
        .unwrap()
        .accuracy
        .as_mut()
        .unwrap()
        .all_classes = Some(crate::benchmark::AllClasses {
        classes: 3,
        ap50: Some(0.5),
        ap50_95: Some(0.3),
        ap_basis: Some(all_basis.clone()),
    });
    assert_eq!(summarize(&m).ap_basis, Some(all_basis));
    // The words: after the empty-frame alerts, before the threshold.
    let mut s = summary(0.91, 3);
    s.person_free_frames = Some(210);
    s.person_false_alerts = Some(2);
    assert_eq!(
        finds_text(&s),
        "finds 91% of people, 80% of vehicles, false alerts 3 on 120 empty frames, person \
             alerts 2 on 210 frames without a person (threshold 0.50)"
    );
    // No frame without a person: nothing said.
    s.person_free_frames = Some(0);
    assert!(!finds_text(&s).contains("person alerts"));
    // A record of an older version loads without them.
    let old: BenchSummary = serde_json::from_str(
        r#"{"datasets":[],"device":null,"ms_p50":null,"ap50":0.5,"ap50_95":null,"images":3,
               "by_scene":{"day":{"ap50":0.5,"ap50_95":0.3,"images":3}},
               "random":{"images":1,"gt":1,"ap50":null,"ap50_95":null,"recall":null}}"#,
    )
    .unwrap();
    assert_eq!((old.ap_basis, old.person_free_frames), (None, None));
    assert_eq!(old.by_scene["day"].ap_basis, None);
    assert_eq!(old.random.unwrap().ap_basis, None);
}

#[test]
fn summarize_reads_ap_per_scene_from_the_heldout_tags() {
    // Bare tags mix in a built-in set run beside; the `heldout:` ones do not.
    let tags = vec![
        breakdown("day", 50, 0.9),
        breakdown("night", 210, 0.1),
        breakdown("heldout:all", 30, 0.45),
        breakdown("heldout:day", 10, 0.6),
        breakdown("heldout:night", 12, 0.3),
        breakdown("heldout:ir", 8, 0.35),
        breakdown("heldout:in-scope", 20, 0.32),
        breakdown("res:sd", 30, 0.45),
    ];
    let b = summarize(&result(tags, true));
    assert_eq!(b.by_scene.len(), 4);
    let day = &b.by_scene["day"];
    assert_eq!(
        (day.ap50_95, day.ap50, day.images),
        (Some(0.6), Some(0.8), 10)
    );
    assert_eq!(b.by_scene["night"].ap50_95, Some(0.3));
    assert_eq!(b.by_scene["ir"].images, 8);
    assert_eq!(b.by_scene["all"].ap50_95, Some(0.45));
    let s = b.in_scope.unwrap();
    assert_eq!((s.ap50_95, s.images), (Some(0.32), 20));
    assert_eq!(b.ms_p50, Some(12.0));
    assert_eq!(
        b.heldout_fingerprint, None,
        "set by run() from dataset.json"
    );
    // Serialized only when present (old records stay as they were).
    let j = serde_json::to_value(BenchSummary::default()).unwrap();
    assert!(j.get("by_scene").is_none() && j.get("in_scope").is_none());
    let back: BenchSummary = serde_json::from_str(
        r#"{"datasets":[],"device":null,"ms_p50":null,"ap50":null,"ap50_95":null,"images":0}"#,
    )
    .unwrap();
    assert!(back.by_scene.is_empty());
}

#[test]
fn summarize_reads_the_random_picks_from_their_heldout_tag() {
    let mut random = breakdown("heldout:random", 60, 0.38);
    random.gt = 85;
    random.recall = Some(0.71);
    let tags = vec![
        breakdown("heldout:all", 300, 0.45),
        breakdown("heldout:day", 300, 0.45),
        // A bare `random` tag (the Dataset tab's benchmark set) beside it is not this one.
        breakdown("random", 90, 0.9),
        random,
    ];
    let b = summarize(&result(tags, true));
    assert_eq!(
        b.random,
        Some(SubsetScore {
            images: 60,
            gt: 85,
            ap50: Some(0.38 + 0.2),
            ap50_95: Some(0.38),
            recall: Some(0.71),
            ap_basis: None,
        })
    );
    let j = serde_json::to_value(&b).unwrap();
    assert_eq!(j["random"]["images"], 60);
    assert_eq!(j["random"]["ap50_95"], 0.38);
    let back: BenchSummary = serde_json::from_value(j).unwrap();
    assert_eq!(back.random, b.random);
    // No random pick among the held-out frames: none, and not serialized.
    let b = summarize(&result(vec![breakdown("heldout:all", 300, 0.45)], false));
    assert_eq!(b.random, None);
    assert!(serde_json::to_value(&b).unwrap().get("random").is_none());
    let old: BenchSummary = serde_json::from_str(
        r#"{"datasets":[],"device":null,"ms_p50":null,"ap50":0.5,"ap50_95":null,"images":3}"#,
    )
    .unwrap();
    assert_eq!(old.random, None);
}

#[test]
fn summarize_carries_the_alerting_figures_and_threshold() {
    let b = summarize(&result(vec![], false));
    assert_eq!(b.threshold, Some(0.5));
    assert_eq!(
        (b.person_recall, b.vehicle_recall),
        (Some(0.39), Some(0.67))
    );
    assert_eq!((b.empty_frames, b.empty_frame_alerts), (Some(130), Some(4)));
    let j = serde_json::to_value(&b).unwrap();
    assert_eq!(j["empty_frame_alerts"], 4);
    assert_eq!(j["threshold"], 0.5);
    // Without accuracy (failed or unscored run): none, and not serialized.
    let mut m = result(vec![], false);
    m.devices[0].run.as_mut().unwrap().accuracy = None;
    let b = summarize(&m);
    assert_eq!(
        (b.threshold, b.person_recall, b.empty_frames),
        (None, None, None)
    );
    let j = serde_json::to_value(&b).unwrap();
    for k in [
        "threshold",
        "person_recall",
        "vehicle_recall",
        "empty_frames",
        "empty_frame_alerts",
    ] {
        assert!(j.get(k).is_none(), "{k}");
    }
    // A record of an older version loads without them.
    let old: BenchSummary = serde_json::from_str(
        r#"{"datasets":[],"device":null,"ms_p50":null,"ap50":0.5,"ap50_95":null,"images":3}"#,
    )
    .unwrap();
    assert_eq!((old.threshold, old.vehicle_recall), (None, None));
}

#[test]
fn older_heldout_sets_use_the_bare_tags_only_when_alone() {
    let tags = vec![breakdown("day", 10, 0.6), breakdown("ir", 8, 0.35)];
    let b = summarize(&result(tags.clone(), false));
    assert_eq!(b.by_scene["day"].ap50_95, Some(0.6));
    assert_eq!(b.by_scene["ir"].ap50_95, Some(0.35));
    assert_eq!(b.by_scene["all"].ap50_95, Some(0.4));
    assert!(!b.by_scene.contains_key("night"));
    assert_eq!(b.in_scope, None);
    // Beside a built-in set the bare tags are not the held-out set's.
    assert!(summarize(&result(tags, true)).by_scene.is_empty());
}

fn tmp(tag: &str) -> PathBuf {
    crate::test_dirs::of_this_test(&format!("bench-{tag}"))
}

/// A held-out set in `dir`: two images, a manifest, a class file.
fn heldout(dir: &Path) {
    std::fs::create_dir_all(dir.join("images")).unwrap();
    std::fs::write(dir.join("images/s0-a.jpg"), b"aaaa").unwrap();
    std::fs::write(dir.join("images/s0-b.jpg"), b"bbbbbb").unwrap();
    std::fs::write(
        dir.join("manifest.json"),
        br#"{"id":"heldout","heldout_fingerprint":"f1","images":[]}"#,
    )
    .unwrap();
    std::fs::write(dir.join("classes.txt"), "person\n").unwrap();
}

fn config_with(root: &Path) -> crate::config::Config {
    std::fs::create_dir_all(root.join("models")).unwrap();
    std::fs::write(root.join("models/base.onnx"), b"onnx-bytes").unwrap();
    crate::config::Config {
        models: vec![crate::config::ModelConfig {
            name: Some("base".into()),
            path: root.join("models/base.onnx"),
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn key_of(c: &crate::config::Config, sets: &[DatasetRef], devices: &[&str]) -> String {
    let d = devices.iter().map(|d| d.to_string()).collect();
    baseline_key(&baseline_inputs(c, "base", sets, d).unwrap())
}

#[test]
fn the_baseline_key_follows_everything_the_measurement_depends_on() {
    let root = tmp("key");
    let (h1, h2) = (root.join("run1/heldout"), root.join("run2/heldout"));
    heldout(&h1);
    heldout(&h2);
    let c = config_with(&root);
    // Two runs' copies of the same frames, under their own names: one key.
    let set = |dir: &Path, name: &str| DatasetRef::Dir {
        dir: dir.to_path_buf(),
        gt: None,
        name: Some(format!("heldout-{name}")),
    };
    let k = key_of(&c, &[set(&h1, "seed0")], &["openvino:gpu.0"]);
    assert_eq!(k, key_of(&c, &[set(&h2, "seed1")], &["openvino:gpu.0"]));
    // Registering another model (the trained one) does not change it.
    let mut more = c.clone();
    more.models.push(crate::config::ModelConfig {
        name: Some("night-yolo26n-s1".into()),
        path: root.join("models/other.onnx"),
        ..Default::default()
    });
    assert_eq!(k, key_of(&more, &[set(&h1, "a")], &["openvino:gpu.0"]));
    // Another device, set, extra set or held-out content: another key.
    assert_ne!(k, key_of(&c, &[set(&h1, "a")], &["openvino:cpu"]));
    assert_ne!(
        k,
        key_of(
            &c,
            &[set(&h1, "a"), DatasetRef::Id("nir-night".into())],
            &["openvino:gpu.0"]
        )
    );
    std::fs::write(h2.join("images/s0-b.jpg"), b"bbbbbbb").unwrap();
    assert_ne!(
        k,
        key_of(&c, &[set(&h2, "a")], &["openvino:gpu.0"]),
        "an image"
    );
    heldout(&h2);
    std::fs::write(
        h2.join("manifest.json"),
        br#"{"id":"heldout","images":[1]}"#,
    )
    .unwrap();
    assert_ne!(
        k,
        key_of(&c, &[set(&h2, "a")], &["openvino:gpu.0"]),
        "the manifest"
    );
    heldout(&h2);
    std::fs::write(h2.join("classes.txt"), "person\ncar\n").unwrap();
    assert_ne!(
        k,
        key_of(&c, &[set(&h2, "a")], &["openvino:gpu.0"]),
        "the classes"
    );
    // The default's settings, a global setting, or its file: another key.
    let mut t = c.clone();
    t.models[0].confidence_threshold = Some(0.3);
    assert_ne!(
        k,
        key_of(&t, &[set(&h1, "a")], &["openvino:gpu.0"]),
        "its threshold"
    );
    let mut g = c.clone();
    g.nms_iou += 0.05;
    assert_ne!(
        k,
        key_of(&g, &[set(&h1, "a")], &["openvino:gpu.0"]),
        "a global"
    );
    std::fs::write(root.join("models/base.onnx"), b"onnx-bytes-retrained").unwrap();
    assert_ne!(
        k,
        key_of(&c, &[set(&h1, "a")], &["openvino:gpu.0"]),
        "a new file"
    );
    // Nothing to tell: no key.
    let sets = [set(&root.join("gone"), "a")];
    assert!(baseline_inputs(&c, "base", &sets, vec![]).is_none());
    assert!(baseline_inputs(&c, "missing", &[set(&h1, "a")], vec![]).is_none());
    std::fs::remove_file(root.join("models/base.onnx")).unwrap();
    assert!(baseline_inputs(&c, "base", &[set(&h1, "a")], vec![]).is_none());
}

fn rec(
    id: &str,
    group: Option<&str>,
    baseline: Option<Baseline>,
) -> super::super::service::RunRecord {
    use super::super::job::TrainRequest;
    use super::super::recipe::TrainRecipe;
    use crate::resources::catalog::TrainFamily;
    super::super::service::RunRecord {
        id: id.into(),
        name: id.into(),
        created: String::new(),
        request: TrainRequest {
            recipe: TrainRecipe::new(TrainFamily::Yolo26, "n").unwrap(),
            datasets: Vec::new(),
            include_public: false,
            scene: Default::default(),
            classes: None,
            rename: Default::default(),
            benchmark_sets: Vec::new(),
            benchmark_devices: Vec::new(),
            allow_large: false,
            install_dir: None,
            gpu: None,
            excluded: Default::default(),
            balance: Default::default(),
            compare_group: group.map(str::to_string),
            train_seed: None,
            ignore_memory_check: false,
        },
        device: String::new(),
        state: super::super::service::RunState::Done,
        stage: None,
        step: 0,
        steps: 8,
        percent: 0,
        detail: String::new(),
        progress: None,
        log: Vec::new(),
        dataset: None,
        output: None,
        registered: None,
        benchmark: None,
        benchmark_error: None,
        baseline,
        error: None,
        finished: None,
        run_dir: PathBuf::from(format!("/training/{id}")),
        retrying: false,
        resources: None,
        drive_went: false,
    }
}

fn measured(key: &str) -> Baseline {
    Baseline {
        model: "base".into(),
        summary: Some(BenchSummary {
            ap50: Some(0.5793),
            device: Some("openvino:gpu.0".into()),
            ..BenchSummary::default()
        }),
        key: Some(key.into()),
        ..Baseline::default()
    }
}

#[test]
fn a_baseline_is_reused_only_within_the_group_and_with_an_equal_key() {
    let me = Path::new("/training/s2");
    let runs = vec![
        rec("other", Some("cmp-2"), Some(measured("k"))),
        rec("s0", Some("cmp-1"), Some(measured("k"))),
        rec("s1", Some("cmp-1"), None),
        rec("s2", Some("cmp-1"), None),
    ];
    let b = reusable_baseline(&runs, me, "k").unwrap();
    assert_eq!(
        b.reused_from.as_deref(),
        Some("s0"),
        "the group's, not the other group's"
    );
    assert_eq!(b.summary.as_ref().unwrap().ap50, Some(0.5793));
    assert_eq!(b.key.as_deref(), Some("k"));
    // Another key, no group, a note, no result or no device: measured again.
    assert!(reusable_baseline(&runs, me, "other").is_none());
    let mut lone = runs.clone();
    lone[3].request.compare_group = None;
    assert!(reusable_baseline(&lone, me, "k").is_none());
    for spoil in [
        |b: &mut Baseline| b.note = Some("not loaded".into()),
        |b: &mut Baseline| b.summary = None,
        |b: &mut Baseline| b.summary.as_mut().unwrap().device = None,
        |b: &mut Baseline| b.key = None,
    ] {
        let mut r = runs.clone();
        spoil(r[1].baseline.as_mut().unwrap());
        assert!(reusable_baseline(&r, me, "k").is_none());
    }
    // A reused one passes on where it came from.
    let mut chain = runs.clone();
    chain[1].baseline = None;
    chain[2].baseline = Some(Baseline {
        reused_from: Some("s-first".into()),
        ..measured("k")
    });
    assert_eq!(
        reusable_baseline(&chain, me, "k")
            .unwrap()
            .reused_from
            .as_deref(),
        Some("s-first")
    );
    // Never its own.
    let mut own = runs;
    own[3].baseline = Some(measured("k"));
    own[1].baseline = None;
    assert!(reusable_baseline(&own, me, "k").is_none());
}

#[test]
fn summarize_reads_recall_cells_from_the_heldout_tags_only() {
    let tags = vec![
        // Bare tags of a built-in set run beside: never cells.
        cells("night", vec![cr("person", 500, 100)]),
        cells("camera:back", vec![cr("person", 500, 100)]),
        cells(
            "heldout:all",
            vec![cr("person", 40, 4), cr("raccoon", 9, 5)],
        ),
        cells("heldout:night", vec![cr("raccoon", 9, 5)]),
        cells("heldout:day", vec![cr("person", 40, 4)]),
        cells("heldout:in-scope", vec![cr("raccoon", 9, 5)]),
        cells("heldout:random", vec![cr("person", 4, 1)]),
        cells("heldout:cam:back:yard", vec![cr("raccoon", 9, 5)]),
        cells(
            "heldout:camscene:night:back:yard",
            vec![cr("raccoon", 9, 5)],
        ),
        cells("heldout:cam:front", vec![cr("person", 40, 4)]),
        cells("heldout:camscene:day:front", vec![cr("person", 40, 4)]),
    ];
    let b = summarize(&result(tags.clone(), true));
    let c = &b.recall_cells;
    assert_eq!(
        c.by_scene.keys().collect::<Vec<_>>(),
        ["all", "day", "night"]
    );
    assert_eq!(c.by_scene["night"], [cr("raccoon", 9, 5)]);
    assert_eq!(
        c.by_scene["all"],
        [cr("person", 40, 4), cr("raccoon", 9, 5)]
    );
    assert_eq!(
        c.by_camera.keys().collect::<Vec<_>>(),
        ["back:yard", "front"]
    );
    assert_eq!(
        c.by_camera_scene,
        [
            CameraSceneRecall {
                camera: "back:yard".into(),
                scene: "night".into(),
                classes: vec![cr("raccoon", 9, 5)],
            },
            CameraSceneRecall {
                camera: "front".into(),
                scene: "day".into(),
                classes: vec![cr("person", 40, 4)],
            },
        ]
    );
    // The JSON shape, and a round trip.
    let j = serde_json::to_value(&b).unwrap();
    let cell = &j["recall_cells"]["by_scene"]["night"][0];
    assert_eq!(cell["class"], "raccoon");
    assert_eq!(
        (cell["gt"].as_u64(), cell["missed"].as_u64()),
        (Some(9), Some(5))
    );
    assert_eq!(j["recall_cells"]["by_camera"]["back:yard"][0]["gt"], 9);
    assert_eq!(j["recall_cells"]["by_camera_scene"][1]["camera"], "front");
    assert_eq!(j["recall_cells"]["by_camera_scene"][1]["scene"], "day");
    let back: BenchSummary = serde_json::from_value(j).unwrap();
    assert_eq!(back.recall_cells, b.recall_cells);
    // Without the held-out set's own tags: no cells, whatever the bare tags say, and
    // nothing written.
    let bare: Vec<Breakdown> = tags
        .into_iter()
        .filter(|t| !t.key.starts_with("heldout:"))
        .collect();
    let b = summarize(&result(bare, false));
    assert!(b.recall_cells.is_empty());
    assert!(
        serde_json::to_value(&b)
            .unwrap()
            .get("recall_cells")
            .is_none()
    );
    // A run scored against pseudo ground truth (every breakdown of it relative, as the
    // benchmark writes them): no cells.
    let mut m = result(
        ["heldout:all", "heldout:night", "heldout:cam:back"]
            .map(|k| Breakdown {
                relative: true,
                ..cells(k, vec![cr("raccoon", 9, 5)])
            })
            .to_vec(),
        false,
    );
    m.devices[0]
        .run
        .as_mut()
        .unwrap()
        .accuracy
        .as_mut()
        .unwrap()
        .relative = true;
    let b = summarize(&m);
    assert!(b.recall_cells.is_empty());
    assert!(b.by_scene.contains_key("all"), "its AP per scene stays");
}

/// A model without any CCTV class has no accuracy report: its cells come from the run's
/// `tag_recall`, held-out tags only, and nothing else is summarized from them.
#[test]
fn summarize_reads_the_tag_recall_of_a_run_without_accuracy() {
    use crate::benchmark::TagRecall;
    let mut m = result(vec![], false);
    let run = m.devices[0].run.as_mut().unwrap();
    run.accuracy = None;
    run.accuracy_note = Some("the model has none of the scored CCTV classes".into());
    let tag = |k: &str, v: Vec<ClassRecall>| TagRecall {
        key: k.into(),
        images: 3,
        per_class: v,
    };
    run.tag_recall = vec![
        tag("heldout:all", vec![cr("raccoon", 9, 5), cr("fox", 2, 2)]),
        tag("heldout:night", vec![cr("raccoon", 9, 5)]),
        tag("heldout:cam:back", vec![cr("fox", 2, 2)]),
        tag("heldout:camscene:night:back", vec![cr("raccoon", 9, 5)]),
    ];
    let b = summarize(&m);
    let c = &b.recall_cells;
    assert_eq!(c.by_scene["all"], [cr("raccoon", 9, 5), cr("fox", 2, 2)]);
    assert_eq!(c.by_scene["night"], [cr("raccoon", 9, 5)]);
    assert_eq!(c.by_camera["back"], [cr("fox", 2, 2)]);
    assert_eq!(c.by_camera_scene.len(), 1);
    assert!(b.by_scene.is_empty() && b.ap50.is_none());
    // Without the held-out set's `heldout:all`: nothing.
    m.devices[0].run.as_mut().unwrap().tag_recall.remove(0);
    assert!(summarize(&m).recall_cells.is_empty());
}

/// Cells per camera: (camera, cells).
type CamCells<'a> = Vec<(&'a str, Vec<ClassRecall>)>;

/// A finished run of filter `scene` with a fingerprint and cells: per scene `scenes`
/// ((scene, cells, camera-in-scene cells)), over all held-out frames `all`, per camera
/// `cams`.
fn cell_run(
    id: &str,
    finished: &str,
    scene: dataset::SceneFilter,
    scenes: &[(&str, Vec<ClassRecall>, CamCells<'_>)],
    all: Vec<ClassRecall>,
    cams: CamCells<'_>,
) -> super::super::service::RunRecord {
    let mut r = rec(id, None, None);
    r.request.scene = scene;
    r.finished = Some(finished.into());
    r.output = Some(super::super::job::TrainOutput {
        name: id.into(),
        onnx: PathBuf::from(format!("/models/{id}.onnx")),
        yaml: PathBuf::from(format!("/models/{id}.yaml")),
        provenance: PathBuf::new(),
        family: crate::model::ModelFamilyKind::Yolo26,
        classes: vec!["person".into(), "raccoon".into()],
        license: String::new(),
        heldout: None,
        device: String::new(),
        train_seconds: 0.0,
    });
    let mut c = RecallCells::default();
    for (s, classes, by_cam) in scenes {
        c.by_scene.insert(s.to_string(), classes.clone());
        for (cam, v) in by_cam {
            c.by_camera_scene.push(CameraSceneRecall {
                camera: cam.to_string(),
                scene: s.to_string(),
                classes: v.clone(),
            });
        }
    }
    if !all.is_empty() {
        c.by_scene.insert("all".into(), all);
    }
    c.by_camera = cams.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    r.benchmark = Some(BenchSummary {
        heldout_fingerprint: Some("fp".into()),
        recall_cells: c,
        ..BenchSummary::default()
    });
    r
}

#[test]
fn measured_recall_takes_the_newest_run_per_scene_that_trained_on_it() {
    use dataset::SceneFilter;
    let general = cell_run(
        "general",
        "2026-11-01T10:00:00Z",
        SceneFilter::ALL_SCENES,
        &[
            (
                "day",
                vec![cr("person", 100, 10)],
                vec![("front", vec![cr("person", 60, 6)])],
            ),
            (
                "night",
                vec![cr("raccoon", 30, 15)],
                vec![("back", vec![cr("raccoon", 30, 15)])],
            ),
        ],
        vec![cr("person", 100, 10), cr("raccoon", 30, 15)],
        vec![
            ("front", vec![cr("person", 60, 6)]),
            ("back", vec![cr("raccoon", 30, 15)]),
        ],
    );
    // Newer, a night model: its night cells win; its day cells (frames it never trained
    // on) and its overall cells do not.
    let night = cell_run(
        "night",
        "2026-11-05T10:00:00Z",
        SceneFilter::NIGHT_IR,
        &[
            ("day", vec![cr("person", 100, 90)], vec![]),
            (
                "night",
                vec![cr("raccoon", 30, 3)],
                vec![("back", vec![cr("raccoon", 30, 3)])],
            ),
        ],
        vec![cr("person", 100, 90), cr("raccoon", 30, 3)],
        vec![("back", vec![cr("raccoon", 30, 3)])],
    );
    // Newest, but without a held-out fingerprint (an older version's run): skipped.
    let mut old = cell_run(
        "no-fingerprint",
        "2026-11-09T10:00:00Z",
        SceneFilter::ALL_SCENES,
        &[("day", vec![cr("person", 10, 10)], vec![])],
        vec![cr("person", 10, 10)],
        vec![],
    );
    old.benchmark.as_mut().unwrap().heldout_fingerprint = None;
    // Newest, failed: skipped.
    let mut failed = cell_run(
        "failed",
        "2026-11-10T10:00:00Z",
        SceneFilter::ALL_SCENES,
        &[("day", vec![cr("person", 10, 10)], vec![])],
        vec![cr("person", 10, 10)],
        vec![],
    );
    failed.state = super::super::service::RunState::Failed;
    let runs = vec![night.clone(), general.clone(), old, failed];
    let m = measured_recall(&runs).unwrap();
    assert_eq!(m.scenes["day"].run.id, "general");
    assert_eq!(m.scenes["night"].run.id, "night");
    assert!(!m.scenes.contains_key("ir"), "no run measured IR");
    assert_eq!(
        m.scenes["night"].camera_class("back", "raccoon"),
        recall::Cell { gt: 30, missed: 3 }
    );
    assert_eq!(
        m.scenes["day"].camera_class("front", "person"),
        recall::Cell { gt: 60, missed: 6 }
    );
    let o = m.overall.as_ref().unwrap();
    assert_eq!(
        o.run.id, "general",
        "the newest run that trained on every scene"
    );
    // The slices know what their model can detect.
    assert_eq!(o.run.classes, ["person", "raccoon"]);
    assert_eq!(
        m.miss("back", "night", "fox").map(|x| x.class),
        Some(recall::InRun::Absent)
    );
    assert_eq!(o.class("raccoon"), recall::Cell { gt: 30, missed: 15 });
    assert_eq!(
        m.class_recall_on_camera("back", "raccoon").unwrap().cell,
        recall::Cell { gt: 30, missed: 15 }
    );
    // The order of the records does not matter, the stamps do.
    assert_eq!(
        measured_recall(&[general.clone(), night.clone()]),
        Some(m.clone())
    );
    // Only the night model: no overall slice (it never trained on the day frames among its
    // held-out frames), and its day cells are not the day scene's either.
    let m = measured_recall(std::slice::from_ref(&night)).unwrap();
    assert!(m.overall.is_none());
    assert!(!m.scenes.contains_key("day"));
    assert_eq!(m.scenes["night"].run.id, "night");
    assert!(m.miss("back", "day", "person").is_none());
    // A run without its model's output (its classes) is not used.
    let mut no_output = general.clone();
    no_output.output = None;
    assert_eq!(measured_recall(&[no_output]), None);
    // No runs, or none measured: None.
    assert_eq!(measured_recall(&[]), None);
    let mut bare = rec("bare", None, None);
    bare.benchmark = Some(BenchSummary {
        heldout_fingerprint: Some("fp".into()),
        ..BenchSummary::default()
    });
    assert_eq!(measured_recall(&[bare]), None);
}

/// Equal stamps: the later record wins (a run of the same second queued after).
#[test]
fn measured_recall_breaks_equal_stamps_by_record_order() {
    use dataset::SceneFilter;
    let at = "2026-11-01T10:00:00Z";
    let one = |id: &str, missed: usize| {
        cell_run(
            id,
            at,
            SceneFilter::ALL_SCENES,
            &[("day", vec![cr("person", 40, missed)], vec![])],
            vec![cr("person", 40, missed)],
            vec![],
        )
    };
    let (a, b) = (one("first", 4), one("second", 8));
    let m = measured_recall(&[a.clone(), b.clone()]).unwrap();
    assert_eq!(m.scenes["day"].run.id, "second");
    assert_eq!(m.overall.as_ref().unwrap().run.id, "second");
    let m = measured_recall(&[b, a]).unwrap();
    assert_eq!(m.scenes["day"].run.id, "first");
    // `finished` missing: `created` decides.
    let mut c = one("created-later", 1);
    c.finished = None;
    c.created = "2026-11-02T00:00:00Z".into();
    let m = measured_recall(&[c, one("finished-earlier", 2)]).unwrap();
    assert_eq!(m.scenes["day"].run.id, "created-later");
}
