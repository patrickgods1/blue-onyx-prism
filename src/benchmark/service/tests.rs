//! Tests of the server's benchmark runner ([`super`]): the form, one run at a time, cancelling,
//! waiting for image sets, the image cap, the breadcrumb and the saves.

use super::*;

fn form(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

pub(crate) fn request(models: &[&str]) -> RunRequest {
    RunRequest {
        models: models.iter().map(|m| m.to_string()).collect(),
        devices: vec![],
        datasets: vec![DatasetRef::Id("sample".into())],
        max_images: 0,
        repeat: 1,
        warmup: 0,
        reference_model: None,
        weights: Weights::default(),
        threshold_objective: Objective::default(),
        accuracy_metric: AccuracyMetric::default(),
        // Tests never change the test process's priority.
        low_priority: false,
        served: false,
        burst: crate::config::BurstConfig::default(),
    }
}

/// `burst` on the form: off by default; the switch's last value wins, the three numbers
/// replace the configured load and are range-checked by name; Save as default writes
/// `benchmark.burst`.
#[test]
fn the_burst_test_on_the_form() {
    let defaults = BenchmarkConfig::default();
    let r = RunRequest::from_form(&form(&[("dataset", "sample")]), &defaults).unwrap();
    assert_eq!(r.burst, crate::config::BurstConfig::default());
    assert!(!r.burst.enabled);
    let r = RunRequest::from_form(
        &form(&[
            ("dataset", "sample"),
            ("burst", "0"),
            ("burst", "1"),
            ("burst_cameras", "5"),
            ("burst_images", "3"),
            ("burst_interval_ms", "250"),
        ]),
        &defaults,
    )
    .unwrap();
    assert_eq!(
        r.burst,
        crate::config::BurstConfig {
            enabled: true,
            cameras: 5,
            images: 3,
            interval_ms: 250
        }
    );
    let mut saved = BenchmarkConfig::default();
    r.to_config(&mut saved);
    assert_eq!(saved.burst, r.burst);
    assert_eq!(RunRequest::defaults(&saved).burst, r.burst);
    for (k, v, want) in [
        ("burst_cameras", "33", "benchmark.burst.cameras"),
        ("burst_images", "0", "benchmark.burst.images"),
        ("burst_interval_ms", "10", "benchmark.burst.interval_ms"),
        ("burst_images", "x", "burst_images: 'x' is not a number"),
        ("burst", "maybe", "burst: 'maybe' is not a yes/no value"),
    ] {
        let e = RunRequest::from_form(&form(&[("dataset", "sample"), (k, v)]), &defaults)
            .unwrap_err()
            .to_string();
        assert!(e.contains(want), "{k}={v}: {e}");
    }
}

/// `served` on the form: the config's default when absent, the last value wins (the page's
/// hidden 0, then the checkbox's 1), saved as `benchmark.served` by Save as default.
#[test]
fn the_served_switch_on_the_form() {
    let defaults = BenchmarkConfig::default();
    assert!(!defaults.served, "off by default: the bare model");
    let r = RunRequest::from_form(&form(&[("dataset", "sample")]), &defaults).unwrap();
    assert!(!r.served);
    let on = BenchmarkConfig {
        served: true,
        ..BenchmarkConfig::default()
    };
    assert!(RunRequest::from_form(&form(&[]), &on).unwrap().served);
    let r = RunRequest::from_form(&form(&[("served", "0"), ("served", "1")]), &defaults).unwrap();
    assert!(r.served);
    let mut b = BenchmarkConfig::default();
    r.to_config(&mut b);
    assert!(b.served);
    let r = RunRequest::from_form(&form(&[("served", "0")]), &on).unwrap();
    assert!(!r.served);
    let e = RunRequest::from_form(&form(&[("served", "maybe")]), &defaults).unwrap_err();
    assert!(e.to_string().contains("served"), "{e}");
}

#[test]
fn request_from_form_over_config_defaults() {
    let defaults = BenchmarkConfig::default();
    let r = RunRequest::from_form(
        &form(&[
            ("model", "IPcam-general"),
            ("model", "dfine-s"),
            ("device", "openvino:cpu"),
            ("device", "ORT:CoreML"),
            ("device", "openvino:cpu"),
            ("dataset", "sample"),
            ("dataset", "dir:/tmp/x"),
            ("repeat", "10"),
            ("warmup", ""),
            ("max_images", "25"),
            ("reference_model", "rt-detrv2-x"),
            ("accuracy_weight", "0.8"),
            ("threshold_objective", "precision:0.9"),
            ("accuracy_metric", "roc_auc"),
        ]),
        &defaults,
    )
    .unwrap();
    assert_eq!(r.models, ["IPcam-general", "dfine-s"]);
    assert_eq!(r.repeat, 10);
    assert_eq!(r.warmup, defaults.warmup);
    assert_eq!(r.max_images, 25);
    assert_eq!(r.datasets.len(), 2);
    assert_eq!(r.reference_model.as_deref(), Some("rt-detrv2-x"));
    assert!((r.weights.accuracy_share() - 0.8).abs() < 1e-12);
    assert_eq!(r.threshold_objective, Objective::Precision(0.9));
    assert_eq!(r.accuracy_metric, AccuracyMetric::RocAuc);
    assert!(r.low_priority, "absent = the config default");
    let d = r.parsed_devices().unwrap().unwrap();
    assert_eq!(d.len(), 2);
    assert_eq!(d[1].to_string(), "ort:coreml");

    // Absent fields take the config defaults.
    let mut b = BenchmarkConfig {
        max_images_per_dataset: 7,
        repeat_per_image: 2,
        devices: vec!["ort:cpu".into()],
        ..Default::default()
    };
    let r = RunRequest::from_form(&form(&[]), &b).unwrap();
    assert_eq!((r.max_images, r.repeat), (7, 2));
    assert_eq!(r.devices, ["ort:cpu"]);
    assert_eq!(r.datasets, b.datasets);
    assert!(r.models.is_empty());
    // ...and save back.
    let r = RunRequest::from_form(
        &form(&[
            ("dataset", "sample"),
            ("repeat", "3"),
            ("threshold_objective", "youden"),
            ("accuracy_metric", "roc_auc"),
            ("low_priority", "0"),
        ]),
        &b,
    )
    .unwrap();
    assert!(!r.low_priority);
    r.to_config(&mut b);
    assert!(!b.low_priority);
    // Hidden 0 then the checked checkbox's 1: the last value wins.
    let r =
        RunRequest::from_form(&form(&[("low_priority", "0"), ("low_priority", "1")]), &b).unwrap();
    assert!(r.low_priority);
    let r = RunRequest::from_form(&form(&[("low_priority", "0")]), &defaults).unwrap();
    assert!(!r.low_priority);
    let r = RunRequest::from_form(&form(&[("low_priority", " ON ")]), &b).unwrap();
    assert!(r.low_priority);
    assert_eq!(b.accuracy_metric, AccuracyMetric::RocAuc);
    assert_eq!(b.repeat_per_image, 3);
    assert_eq!(b.threshold_objective, Objective::Youden);
    assert_eq!(b.datasets, [DatasetRef::Id("sample".into())]);

    for (bad, needle) in [
        (form(&[("repeat", "0")]), "repeat"),
        (form(&[("repeat", "x")]), "repeat"),
        (form(&[("warmup", "1000")]), "warmup"),
        (form(&[("device", "vulkan")]), "vulkan"),
        (form(&[("device", "auto")]), "auto"),
        (form(&[("accuracy_weight", "2")]), "accuracy_weight"),
        (form(&[("dataset", "")]), "dataset"),
        (form(&[("threshold_objective", "f3")]), "objective"),
        (form(&[("low_priority", "maybe")]), "low_priority"),
        (form(&[("accuracy_metric", "map")]), "accuracy metric"),
    ] {
        let e = RunRequest::from_form(&bad, &defaults).unwrap_err();
        assert!(format!("{e:#}").contains(needle), "{e:#}");
    }
}

#[test]
fn one_run_at_a_time_and_cancel() {
    let svc = BenchmarkService::new();
    assert_eq!(svc.status().state, RunState::Idle);
    assert!(!svc.cancel());
    let req = request(&["m"]);
    svc.start_job(req.clone(), |h| {
        while !h.is_cancelled() {
            std::thread::sleep(Duration::from_millis(5));
        }
        Err(super::super::Cancelled.into())
    })
    .unwrap();
    assert!(svc.is_running());
    assert_eq!(
        svc.start_job(req.clone(), |_| Ok(String::new())),
        Err(StartError::Busy)
    );
    assert!(svc.cancel());
    assert!(svc.wait_idle(Duration::from_secs(5)));
    let st = svc.status();
    assert_eq!(st.state, RunState::Cancelled);
    assert!(st.finished_at.is_some());

    // A job that publishes partial results and warnings, and finishes.
    svc.start_job(req.clone(), |h| {
        let r = ModelResult::failed("m", "m.onnx", "x".into());
        h.set_current(r.clone());
        h.push_done(r);
        h.warn("careful".into());
        Ok("done".into())
    })
    .unwrap();
    assert!(svc.wait_idle(Duration::from_secs(5)));
    let st = svc.status();
    assert_eq!(st.state, RunState::Done);
    assert_eq!(st.message.as_deref(), Some("done"));
    assert_eq!(st.models.len(), 1);
    assert_eq!(st.warnings, ["careful"]);

    // Failures and panics end in Failed.
    svc.start_job(req.clone(), |_| bail!("boom")).unwrap();
    assert!(svc.wait_idle(Duration::from_secs(5)));
    assert_eq!(svc.status().error.as_deref(), Some("boom"));
    assert!(svc.status().warnings.is_empty(), "cleared per run");
    svc.start_job(req, |_| panic!("test panic")).unwrap();
    assert!(svc.wait_idle(Duration::from_secs(5)));
    assert_eq!(svc.status().state, RunState::Failed);
}

fn wait_of(ids: &[&str]) -> DownloadWait {
    DownloadWait::new(
        Instant::now(),
        ids.iter()
            .map(|i| (i.to_string(), format!("key-{i}")))
            .collect(),
    )
}

/// The dataset wait ends: installed sets drop out, failures and keys the manager never
/// knew become warnings after the grace period, and a wait with no progress for the
/// stall time turns the remaining sets into warnings (BM-06).
#[test]
fn dataset_wait_has_deadlines() {
    use crate::resources::State;
    let t0 = Instant::now();
    let s = |secs: u64| t0 + Duration::from_secs(secs);
    let dl = |b: u64| State::Downloading {
        bytes: b,
        total: 100,
    };

    // Unknown key: waits during the grace period, then a warning.
    let mut w = wait_of(&["a"]);
    w.last_change = t0;
    let step = w.step(s(0), |_| None);
    assert_eq!(step.waiting, ["a"]);
    let step = w.step(s(DOWNLOAD_UNKNOWN_GRACE.as_secs() + 1), |_| None);
    assert!(step.waiting.is_empty());
    assert_eq!(step.warnings.len(), 1);
    assert!(
        step.warnings[0].contains("does not know"),
        "{:?}",
        step.warnings
    );

    // Progress keeps the wait alive past the stall time; a later stall ends it.
    let mut w = wait_of(&["a", "b"]);
    let stall = DOWNLOAD_STALL.as_secs();
    let step = w.step(s(0), |k| {
        Some(if k == "key-a" { dl(10) } else { State::Queued })
    });
    assert_eq!((step.bytes, step.total), (10, 100));
    let step = w.step(s(stall - 1), |k| {
        Some(if k == "key-a" { dl(50) } else { State::Queued })
    });
    assert_eq!(step.waiting, ["a", "b"]);
    let step = w.step(s(2 * stall - 2), |k| {
        Some(if k == "key-a" { dl(50) } else { State::Queued })
    });
    assert_eq!(step.waiting, ["a", "b"], "not stalled yet");
    let step = w.step(s(2 * stall), |k| {
        Some(if k == "key-a" { dl(50) } else { State::Queued })
    });
    assert!(step.waiting.is_empty());
    assert_eq!(step.warnings.len(), 2);
    assert!(step.warnings[0].contains("no download progress"));

    // Installed and failed sets leave the wait; a failure is reported once.
    let mut w = wait_of(&["a", "b"]);
    let step = w.step(s(0), |k| {
        Some(if k == "key-a" {
            State::Installed
        } else {
            State::Failed {
                error: "HTTP 404".into(),
                retry_at: None,
                attempts: 1,
            }
        })
    });
    assert!(step.waiting.is_empty());
    assert_eq!(step.warnings.len(), 1);
    assert!(step.warnings[0].contains("HTTP 404"));
}

/// A cancel that lands while `start_job` is still starting the run is never lost: a
/// `cancel()` that returned true is seen by the job (BM-05). A second thread spins on
/// `cancel()` so it hits the moment the state turns Running.
#[test]
fn cancel_right_after_start_is_not_lost() {
    let svc = BenchmarkService::new();
    let req = request(&["m"]);
    for _ in 0..50 {
        let s2 = svc.clone();
        let canceller = std::thread::spawn(move || {
            let t = std::time::Instant::now();
            while t.elapsed() < Duration::from_secs(5) {
                if s2.cancel() {
                    return true;
                }
                std::hint::spin_loop();
            }
            false
        });
        svc.start_job(req.clone(), |h| {
            // Long enough for the spinning cancel to land.
            let t = std::time::Instant::now();
            while t.elapsed() < Duration::from_secs(5) {
                if h.is_cancelled() {
                    return Err(super::super::Cancelled.into());
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok("not cancelled".into())
        })
        .unwrap();
        assert!(canceller.join().unwrap(), "cancel saw the run");
        assert!(svc.wait_idle(Duration::from_secs(10)));
        assert_eq!(svc.status().state, RunState::Cancelled);
    }
}

#[test]
fn run_records_unknown_and_missing_models() {
    let dir = std::env::temp_dir().join(format!("bop-bsvc-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = Config {
        models: vec![crate::config::ModelConfig {
            name: Some("gone".into()),
            path: dir.join("gone.onnx"),
            ..Default::default()
        }],
        ..Default::default()
    };
    // Runtimes that load nothing: the run must not need them for these models.
    let rt = Runtimes::new_with(
        &CoreOptions {
            openvino_dir: Some(dir.join("none")),
            ..Default::default()
        },
        &crate::backend::OrtOptions {
            onnxruntime_dir: Some(dir.join("none")),
            default_dir: Some(dir.join("none")),
            cuda_libs_dir: None,
        },
    );
    let ctx = RunContext {
        config,
        results_path: dir.join("benchmark.json"),
        runtimes: Some(Arc::new(Mutex::new(rt))),
        loaded: HashMap::new(),
        resources: None,
        profile: None,
        metrics: None,
    };
    let svc = BenchmarkService::new();
    let mut req = request(&["gone", "nope"]);
    req.devices = vec!["openvino:cpu".into()];
    svc.start(ctx, req).unwrap();
    assert!(svc.wait_idle(Duration::from_secs(30)));
    let st = svc.status();
    assert_eq!(st.state, RunState::Done, "{st:?}");
    assert_eq!(st.models.len(), 2);
    assert!(st.models[0].error.as_deref().unwrap().contains("not found"));
    assert!(
        st.models[1]
            .error
            .as_deref()
            .unwrap()
            .contains("not a configured")
    );
    // No reference model for the unannotated sample: a warning, not a failure.
    assert!(
        st.warnings.iter().any(|w| w.contains("reference model")),
        "{:?}",
        st.warnings
    );
    let saved = BenchmarkResults::load(&dir.join("benchmark.json"))
        .unwrap()
        .unwrap();
    assert_eq!(saved.models.len(), 2);
    // Both carry the run's id; failed models are not recorded in the history.
    assert!(saved.models[0].run_id.is_some());
    assert_eq!(saved.models[0].run_id, saved.models[1].run_id);
    assert!(
        !super::super::history::history_path(&dir.join("benchmark.json")).exists(),
        "failed models make no history"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// G1: a request without devices runs a model on its own device only, whatever else the
/// machine has. (No runtime here: the one row fails, which is what counts.)
#[test]
fn no_devices_means_the_models_own_device() {
    assert_eq!(
        own_device(Some("ort:cpu")),
        Some(vec![
            spec::parse("ort:cpu").unwrap().device().copied().unwrap()
        ])
    );
    assert_eq!(own_device(None), None);

    let dir = std::env::temp_dir().join(format!("bop-own-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("m.onnx");
    std::fs::write(&model, b"not a model").unwrap();
    let config = Config {
        models: vec![crate::config::ModelConfig {
            name: Some("m".into()),
            path: model,
            device: Some("ort:cuda:0".into()),
            family: crate::model::ModelFamilyKind::Yolo5,
            ..Default::default()
        }],
        download_dir: Some(dir.clone()),
        ..Default::default()
    };
    let rt = Runtimes::new_with(
        &CoreOptions {
            openvino_dir: Some(dir.join("none")),
            ..Default::default()
        },
        &crate::backend::OrtOptions {
            onnxruntime_dir: Some(dir.join("none")),
            default_dir: Some(dir.join("none")),
            cuda_libs_dir: None,
        },
    );
    let ctx = RunContext {
        config,
        results_path: dir.join("benchmark.json"),
        runtimes: Some(Arc::new(Mutex::new(rt))),
        loaded: HashMap::new(),
        resources: None,
        profile: None,
        metrics: None,
    };
    let svc = BenchmarkService::new();
    svc.start(ctx, request(&["m"])).unwrap();
    assert!(svc.wait_idle(Duration::from_secs(30)));
    let st = svc.status();
    assert_eq!(st.state, RunState::Done, "{st:?}");
    let devices: Vec<&str> = st.models[0]
        .devices
        .iter()
        .map(|d| d.device.as_str())
        .collect();
    assert_eq!(devices, ["ort:cuda:0"], "{st:?}");
    std::fs::remove_dir_all(&dir).ok();
}

/// A breadcrumb is claimed only with no run alive, logged once, handed out once.
#[test]
fn a_left_breadcrumb_waits_for_the_run_to_end_and_is_handed_out_once() {
    let dir = std::env::temp_dir().join(format!("bop-claim-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(breadcrumb::BREADCRUMB_FILE);
    let svc = BenchmarkService::new();
    assert_eq!(svc.take_interrupted(&dir), None);

    std::fs::write(
        &file,
        br#"{"device":"ort:cuda:0","model":"m","time":"2026-11-06T10:00:00Z"}"#,
    )
    .unwrap();
    let mut req = request(&[]);
    req.low_priority = false;
    svc.start_job(req, |h| {
        while !h.is_cancelled() {
            std::thread::sleep(Duration::from_millis(5));
        }
        Err(crate::benchmark::Cancelled.into())
    })
    .unwrap();
    assert_eq!(
        svc.take_interrupted(&dir),
        None,
        "this process's run owns the file"
    );
    assert!(file.exists());
    svc.cancel();
    assert!(svc.wait_idle(Duration::from_secs(10)));

    svc.claim_breadcrumb(&dir);
    svc.claim_breadcrumb(&dir);
    assert!(file.exists(), "kept until it is shown");
    let note = svc.take_interrupted(&dir).expect("the note");
    assert!(note.contains("ort:cuda:0"), "{note}");
    assert!(!file.exists());
    assert_eq!(svc.take_interrupted(&dir), None);
    std::fs::remove_dir_all(&dir).ok();
}

/// Audit 2026-11 phase 1: a planned stop of a run that ends in time leaves no breadcrumb; one
/// still busy keeps it, marked as stopped by the service.
#[test]
fn a_stop_clears_the_breadcrumb_of_a_run_that_ends_and_marks_one_that_does_not() {
    let dir = std::env::temp_dir().join(format!("bop-stop-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(breadcrumb::BREADCRUMB_FILE);
    let svc = BenchmarkService::new();
    assert!(svc.stop_for_exit(Instant::now()), "nothing running");
    let mut req = request(&[]);
    req.low_priority = false;

    // Honours the cancel.
    let root = dir.clone();
    svc.start_job(req.clone(), move |h| {
        let trail = h.trail(&root);
        trail.note("openvino:gpu.0", "m");
        while !h.is_cancelled() {
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(trail);
        Err(crate::benchmark::Cancelled.into())
    })
    .unwrap();
    while !file.exists() {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(svc.stop_for_exit(Instant::now() + Duration::from_secs(10)));
    assert!(!file.exists(), "a planned stop leaves nothing to report");
    assert_eq!(svc.status().state, RunState::Cancelled);

    // Stuck in a compile: the stop gives up, and the breadcrumb says why it is there.
    let release = Arc::new(AtomicBool::new(false));
    let (root, free) = (dir.clone(), release.clone());
    svc.start_job(req, move |h| {
        let trail = h.trail(&root);
        trail.note("openvino:gpu.0", "rtdetr");
        while !free.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(trail);
        Err(crate::benchmark::Cancelled.into())
    })
    .unwrap();
    while !file.exists() {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(!svc.stop_for_exit(Instant::now() + Duration::from_millis(50)));
    let left = svc.trail.lock().unwrap().upgrade().unwrap().recorded_left();
    assert!(left.stopped_at.is_some(), "{left:?}");
    assert_eq!(left.crumb.device, "openvino:gpu.0");
    // The run ends after all with the process alive (an in-process restart): the file goes.
    release.store(true, Ordering::SeqCst);
    assert!(svc.wait_idle(Duration::from_secs(10)));
    assert!(!file.exists());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn max_images_is_capped_per_run() {
    let mut r = request(&[]);
    r.max_images = MAX_IMAGES_PER_RUN;
    r.validate().unwrap();
    r.max_images = 0;
    r.validate().unwrap();
    r.max_images = MAX_IMAGES_PER_RUN + 1;
    let e = r.validate().unwrap_err().to_string();
    assert!(e.contains("max_images") && e.contains("0 = all"), "{e}");
    let defaults = BenchmarkConfig::default();
    assert!(RunRequest::from_form(&form(&[("max_images", "999999")]), &defaults).is_err());
}

fn set_of(id: &str, n: usize) -> ImageSet {
    let mut s = ImageSet::sample();
    s.id = id.into();
    let img = s.images[0].clone();
    s.images = (0..n)
        .map(|i| {
            let mut x = img.clone();
            x.file = format!("{i}.jpg");
            x
        })
        .collect();
    s
}

#[test]
fn cap_images_spreads_the_cap_over_the_sets() {
    let mut sets = vec![set_of("a", 10), set_of("b", 5)];
    assert_eq!(cap_images(&mut sets, 15), None);
    assert_eq!(sets[0].images.len() + sets[1].images.len(), 15);
    let mut sets = vec![set_of("big", 3000), set_of("small", 30), set_of("one", 1)];
    let w = cap_images(&mut sets, MAX_IMAGES_PER_RUN).unwrap();
    assert!(w.contains("at most 2000"), "{w}");
    let lens: Vec<usize> = sets.iter().map(|s| s.images.len()).collect();
    // 3000 * 2000 / 3031 = 1979, 30 * 2000 / 3031 = 19, and at least one image.
    assert_eq!(lens, [1979, 19, 1]);
    assert!(lens.iter().sum::<usize>() <= MAX_IMAGES_PER_RUN);
    // Evenly spread: the first and a late image of the big set are kept.
    assert_eq!(sets[0].images[0].file, "0.jpg");
    assert!(sets[0].images.last().unwrap().file != "1978.jpg");
}

fn model(name: &str, datasets: &[&str]) -> ModelResult {
    let mut m = ModelResult::failed(name, "", String::new());
    m.error = None;
    m.datasets = datasets.iter().map(|d| d.to_string()).collect();
    m
}

fn info(id: &str, title: &str) -> super::super::report::ImageSetInfo {
    let mut s = super::super::report::ImageSetInfo::of(&ImageSet::sample());
    s.id = id.into();
    s.title = title.into();
    s
}

fn results(
    hw: &str,
    models: Vec<ModelResult>,
    sets: Vec<super::super::report::ImageSetInfo>,
) -> BenchmarkResults {
    let mut r = BenchmarkResults::new(
        HardwareSummary {
            cpu: hw.into(),
            ..Default::default()
        },
        RuntimeVersions::default(),
        models,
    );
    r.image_sets = sets;
    r
}

/// Merging a run's models one at a time (each through the file) gives the single merge
/// of all of them, also where a merge of the first model alone would drop a set (BM-11).
#[test]
fn per_model_saves_equal_one_merge() {
    let run_sets = || vec![info("s1", "new"), info("s3", "new")];
    let run_models = || vec![model("a", &[]), model("c", &["s1", "s3"])];
    let prevs = [
        Some(results(
            "hw",
            vec![model("a", &["s1"]), model("b", &["s2"])],
            vec![info("s1", "old"), info("s2", "old")],
        )),
        Some(results(
            "other",
            vec![model("b", &["s2"])],
            vec![info("s2", "old")],
        )),
        None,
    ];
    for prev in prevs {
        for models in [run_models(), vec![model("a", &[]), model("x", &[])]] {
            let one =
                BenchmarkResults::merge(prev.clone(), results("hw", models.clone(), run_sets()));
            let mut saver = Saver {
                hardware: HardwareSummary {
                    cpu: "hw".into(),
                    ..Default::default()
                },
                versions: RuntimeVersions::default(),
                retain_sets: None,
                finalized: false,
                bookkeeping_ms: 0.0,
                snapshot_written: false,
                snapshot: None,
            };
            let mut file = prev.clone();
            let n = models.len();
            for (i, m) in models.into_iter().enumerate() {
                let new = results("hw", vec![m], run_sets());
                // Through JSON, like the file.
                let merged = saver.merge(file.take(), new, i + 1 == n);
                file =
                    Some(serde_json::from_str(&serde_json::to_string(&merged).unwrap()).unwrap());
            }
            let file = file.unwrap();
            assert_eq!(file.models, one.models);
            assert_eq!(file.image_sets, one.image_sets, "{prev:?}");
        }
    }
    // The case a naive per-model merge gets wrong: "a" alone drops s1 (only "a" referred
    // to it), which then comes back after s2.
    let one = BenchmarkResults::merge(
        Some(results(
            "hw",
            vec![model("a", &["s1"]), model("b", &["s2"])],
            vec![info("s1", "old"), info("s2", "old")],
        )),
        results("hw", run_models(), run_sets()),
    );
    let ids: Vec<&str> = one.image_sets.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, ["s1", "s2", "s3"]);
}

/// The CLI's one save of a run and the service's save per model, both through
/// [`super::super::save::commit`] and the file, write the same `benchmark.json` (QA-123).
#[test]
fn cli_and_service_saves_write_the_same_file() {
    // Every stamp fixed, the models' too: `ModelResult::failed` stamps the current second, and
    // the CLI's and the service's results are built at different moments (a slow runner
    // crossed a second between them).
    let fixed = |mut r: BenchmarkResults| {
        r.timestamp = "2026-11-24T00:00:00Z".into();
        for m in &mut r.models {
            m.timestamp = "2026-11-24T00:00:00Z".into();
        }
        r
    };
    let grade = (AccuracyMetric::default(), Weights::default());
    let run_sets = || vec![info("s1", "new"), info("s3", "new")];
    let prevs = [
        Some(results(
            "hw",
            vec![model("a", &["s1"]), model("b", &["s2"])],
            vec![info("s1", "old"), info("s2", "old")],
        )),
        Some(results(
            "other",
            vec![model("b", &["s2"])],
            vec![info("s2", "old")],
        )),
        None,
    ];
    for prev in prevs {
        let dir = crate::test_dirs::TempDir::new("bench-save");
        let (cli, svc) = (dir.join("cli.json"), dir.join("svc.json"));
        if let Some(p) = &prev {
            p.save(&cli).unwrap();
            p.save(&svc).unwrap();
        }
        let models = || vec![model("a", &[]), model("c", &["s1", "s3"])];
        // The CLI: one merge of the whole run.
        let (loaded, _) = BenchmarkResults::load_for_merge(&cli).unwrap();
        let new = fixed(results("hw", models(), run_sets()));
        let c = super::super::save::commit(&cli, loaded, new, BenchmarkResults::merge, None, grade)
            .unwrap();
        assert_eq!(
            c.merge_warning.is_some(),
            prev.as_ref().is_some_and(|p| p.hardware.cpu == "other")
        );
        // The service: one save per finished model, each through the file.
        let mut saver = Saver {
            hardware: HardwareSummary {
                cpu: "hw".into(),
                ..Default::default()
            },
            versions: RuntimeVersions::default(),
            retain_sets: None,
            finalized: false,
            bookkeeping_ms: 0.0,
            snapshot_written: false,
            snapshot: None,
        };
        let n = models().len();
        for (i, m) in models().into_iter().enumerate() {
            let (loaded, _) = BenchmarkResults::load_for_merge(&svc).unwrap();
            let new = fixed(results("hw", vec![m], run_sets()));
            super::super::save::commit(
                &svc,
                loaded,
                new,
                |p, n2| saver.merge(p, n2, i + 1 == n),
                None,
                grade,
            )
            .unwrap();
        }
        assert_eq!(
            std::fs::read_to_string(&cli).unwrap(),
            std::fs::read_to_string(&svc).unwrap(),
            "{prev:?}"
        );
    }
}
