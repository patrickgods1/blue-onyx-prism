//! Tests of the server's benchmark runner ([`super`]): the form, one run at a time, cancelling,
//! the image cap and the breadcrumb. The wait for image sets has its test in
//! `src/benchmark/service/download/tests.rs`, a model's own device and the saves in
//! `src/benchmark/service/run/tests.rs`.

use super::super::BenchmarkResults;
use super::super::grade::{AccuracyMetric, Weights};
use super::super::images::ImageSet;
use super::super::threshold::Objective;
use super::*;
use crate::backend::{CoreOptions, Runtimes};
use crate::config::{BenchmarkConfig, Config, DatasetRef};
use anyhow::bail;
use std::collections::HashMap;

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
