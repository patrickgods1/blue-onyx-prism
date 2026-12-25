//! Tests of the worker's run loop ([`super`]): thresholds, the log line, warm-up, failure texts and
//! throttled warnings.

use super::*;
use crate::config::ThresholdSource;

/// QA-142: the threshold stage of `finish`. The configured value keeps its source; a
/// request's `min_confidence` that changes it is "request" (a fraction, or a percentage).
#[test]
fn threshold_with_source_names_the_request_only_when_it_changed_the_value() {
    let t =
        |min, configured, source: ThresholdSource| threshold_with_source(min, configured, &source);
    assert_eq!(t(0.0, 0.5, ThresholdSource::Model), (0.5, "model".into()));
    assert_eq!(
        t(0.7, 0.5, ThresholdSource::Global),
        (0.7, "request".into())
    );
    assert_eq!(
        t(40.0, 0.5, ThresholdSource::Global),
        (0.4, "request".into())
    );
    // The same value as configured, or one ignored (over 100), keeps the source.
    assert_eq!(t(0.5, 0.5, ThresholdSource::Model), (0.5, "model".into()));
    assert_eq!(
        t(250.0, 0.5, ThresholdSource::Device("openvino:gpu".into())),
        (0.5, "profile for openvino:gpu".into())
    );
    let floor = crate::model::nms::MIN_CONFIDENCE_FLOOR;
    assert_eq!(
        t(0.0, 0.0, ThresholdSource::Global),
        (floor, "global".into())
    );
}

/// A night / IR frame runs at the model's `night_threshold`; a day frame at the fallback.
#[test]
fn request_threshold_follows_the_scene() {
    let mut f = InFlight::for_test(1);
    f.meta.live = Arc::new(super::super::LiveSettings {
        confidence_threshold: 0.5,
        fallback_source: ThresholdSource::Model,
        night_threshold: Some(0.3),
        ..super::super::LiveSettings::default()
    });
    assert_eq!(request_threshold("openvino:cpu", &f), (0.5, "model".into()));
    f.stats.is_ir = true;
    assert_eq!(
        request_threshold("openvino:cpu", &f),
        (0.3, "night threshold".into())
    );
    f.meta.min_confidence = 0.8;
    assert_eq!(
        request_threshold("openvino:cpu", &f),
        (0.8, "request".into())
    );
}

/// Postprocessing runs below the threshold only while the collector records the boxes
/// there, and never under the floor.
#[test]
fn post_threshold_goes_below_only_for_the_collector() {
    assert!((post_threshold(0.5, None) - 0.5).abs() < 1e-6);
    assert!((post_threshold(0.5, Some(0.1)) - 0.4).abs() < 1e-6);
    let floor = crate::model::nms::MIN_CONFIDENCE_FLOOR;
    assert!((post_threshold(0.05, Some(0.1)) - floor).abs() < 1e-6);
}

/// The done line carries the request's fields and the sum of its stage times.
#[test]
fn done_line_from_a_request() {
    let mut f = InFlight::for_test(1);
    f.meta.request_id = "abcd1234".into();
    f.meta.image_name = "cam1.jpg".into();
    f.meta.routed_from = Some("day".into());
    f.ctx.orig_w = 640;
    f.ctx.orig_h = 480;
    f.stats.is_dark = true;
    f.stats.mean_luma = 20.0;
    f.stats.chroma_spread = 3.0;
    f.stats.tint_spread = 2.0;
    f.decode = Duration::from_millis(4);
    f.preprocess = Duration::from_millis(3);
    f.submitted = f.meta.enqueued + Duration::from_millis(7);
    let mut suppressed = SuppressCounts::default();
    suppressed.add(SuppressReason::Static, 1);
    let line = DoneLine::new(
        "m",
        "openvino:gpu",
        &f,
        2,
        0.45,
        "request".into(),
        &suppressed,
        Duration::from_millis(20),
        Duration::from_millis(1),
    );
    assert_eq!(
        (line.model.as_str(), line.device.as_str()),
        ("m", "openvino:gpu")
    );
    assert_eq!(line.request_id, "abcd1234");
    assert_eq!(line.routed_from.as_deref(), Some("day"));
    assert!(!line.verify_crop);
    assert_eq!(
        (line.image.as_str(), line.size.as_str()),
        ("cam1.jpg", "640x480")
    );
    assert_eq!(line.scene, Scene::Night);
    assert!((line.luma - 20.0).abs() < 1e-9 && (line.chroma - 2.0).abs() < 1e-9);
    assert_eq!(line.suppressed, suppressed_summary(&suppressed));
    assert!((line.threshold - 0.45).abs() < 1e-6);
    assert_eq!((line.threshold_source.as_str(), line.slot), ("request", 2));
    assert_eq!(line.queue_ms, 7);
    assert!((line.decode_ms - 4.0).abs() < 1e-9 && (line.preprocess_ms - 3.0).abs() < 1e-9);
    assert!((line.inference_ms - 20.0).abs() < 1e-9);
    assert!((line.postprocess_ms - 1.0).abs() < 1e-9);
    assert_eq!(line.process, Duration::from_millis(28));
    assert_eq!(line.enqueued, f.meta.enqueued);
}

#[test]
fn detections_summary_lists_labels_with_percent() {
    let p = |label: &str, confidence: f32| crate::api::Prediction {
        x_max: 0,
        x_min: 0,
        y_max: 0,
        y_min: 0,
        confidence,
        label: label.into(),
    };
    assert_eq!(
        detections_summary(&[p("person", 0.664), p("car", 0.91)]),
        "person 66%, car 91%"
    );
    assert_eq!(detections_summary(&[]), "");
}

fn fake_backend(slots: usize, warmup_hangs: bool) -> (Backend, crate::backend::fake::FakeScript) {
    use crate::backend::LoadRequest;
    let mut script = crate::backend::fake::FakeScript::new(slots, (64, 64));
    script.warmup_hangs = warmup_hangs;
    let req = LoadRequest {
        path: std::path::PathBuf::from("models/fake.onnx"),
        requested: "auto".into(),
        gpu_precision: None,
        no_cache: false,
    };
    let b = script
        .compile(
            &req,
            "openvino:cpu",
            false,
            &crate::profile::DeviceTuning::SERIAL,
        )
        .into_backend();
    (Backend::Fake(b), script)
}

#[test]
fn warm_up_covers_every_slot_and_leaves_no_completion_behind() {
    use crate::backend::fake::Call;
    let (mut backend, script) = fake_backend(3, false);
    let chw = vec![0.0f32; 3 * 64 * 64];
    let (outs, ms) = warm_up(
        &mut backend,
        &chw,
        &[],
        Duration::from_secs(5),
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(outs.len(), 1);
    assert!(ms < 1000);
    let calls = script.calls();
    assert_eq!(calls[0], Call::WarmupSubmit { slot: 0 });
    assert_eq!(calls[1], Call::Collect { slot: 0 });
    assert!(calls.contains(&Call::WarmupSubmit { slot: 1 }));
    assert!(calls.contains(&Call::WarmupSubmit { slot: 2 }));
    assert!(calls.contains(&Call::Collect { slot: 2 }));
    assert!(backend.completions().try_recv().is_err());
    assert!(!backend.is_busy(0) && !backend.is_busy(1) && !backend.is_busy(2));
}

#[test]
fn warm_up_gives_up_on_a_device_that_never_answers() {
    let (mut backend, _script) = fake_backend(2, true);
    let chw = vec![0.0f32; 3 * 64 * 64];
    let t = Instant::now();
    let err = warm_up(
        &mut backend,
        &chw,
        &[],
        Duration::from_millis(100),
        &CancellationToken::new(),
    )
    .unwrap_err();
    assert!(t.elapsed() < Duration::from_secs(5));
    assert!(err.is::<WarmupTimeout>(), "{err:#}");
    let text = format!("{err:#}");
    assert!(text.contains("did not finish"), "{text}");
    assert!(text.contains("openvino:cpu"), "{text}");
    // Still in flight: the caller leaks the backend instead of waiting for it.
    assert!(backend.is_busy(0));
    std::mem::forget(backend);
}

/// A stop during a warm-up that hangs ends it within one [`POLL`] slice, long before its
/// timeout, with [`LoadStopped`] (not [`WarmupTimeout`]).
#[test]
fn warm_up_ends_soon_after_a_stop() {
    let (mut backend, _script) = fake_backend(1, true);
    let chw = vec![0.0f32; 3 * 64 * 64];
    let stop = CancellationToken::new();
    let canceller = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            stop.cancel();
        })
    };
    let t = Instant::now();
    let err = warm_up(&mut backend, &chw, &[], Duration::from_secs(60), &stop).unwrap_err();
    let waited = t.elapsed();
    canceller.join().unwrap();
    assert!(err.is::<LoadStopped>(), "{err:#}");
    assert!(!err.is::<WarmupTimeout>(), "{err:#}");
    assert!(waited < Duration::from_secs(10), "{waited:?}");
    assert!(backend.is_busy(0));
    std::mem::forget(backend);
}

#[test]
fn panic_text_reads_str_and_string_payloads() {
    let s = std::panic::catch_unwind(|| panic!("plain")).unwrap_err();
    assert_eq!(panic_text(s.as_ref()), "plain");
    let n = 3;
    let f = std::panic::catch_unwind(move || panic!("formatted {n}")).unwrap_err();
    assert_eq!(panic_text(f.as_ref()), "formatted 3");
    let other = std::panic::catch_unwind(|| std::panic::panic_any(7u8)).unwrap_err();
    assert_eq!(panic_text(other.as_ref()), "non-string panic payload");
}

#[test]
fn degenerate_outputs() {
    use crate::model::{NamedOutput, OutputBuf};
    let out = |data: OutputBuf| NamedOutput {
        name: "o".into(),
        shape: vec![],
        data,
    };
    assert!(!outputs_degenerate(&[]));
    assert!(!outputs_degenerate(&[out(OutputBuf::F32(vec![]))]));
    assert!(outputs_degenerate(&[out(OutputBuf::F32(vec![0.0; 8]))]));
    assert!(!outputs_degenerate(&[out(OutputBuf::F32(vec![
        0.0, 0.0, 0.5
    ]))]));
    // One overflowed logit among normal values is a working model; only zeros and
    // non-finite values everywhere are not.
    assert!(!outputs_degenerate(&[out(OutputBuf::F32(vec![
        1.0,
        f32::NAN
    ]))]));
    assert!(outputs_degenerate(&[out(OutputBuf::F32(vec![
        f32::INFINITY
    ]))]));
    assert!(outputs_degenerate(&[out(OutputBuf::F32(vec![
        0.0,
        f32::NAN,
        0.0
    ]))]));
    // Zero labels with non-zero scores are a legitimate RT-DETR result.
    assert!(!outputs_degenerate(&[
        out(OutputBuf::I64(vec![0, 0, 0])),
        out(OutputBuf::F32(vec![0.9, 0.2, 0.1]))
    ]));
    assert!(outputs_degenerate(&[
        out(OutputBuf::I64(vec![0, 0])),
        out(OutputBuf::I32(vec![0])),
        out(OutputBuf::F32(vec![0.0]))
    ]));
}

#[test]
fn load_failure_says_what_to_do() {
    let m = load_failure_message(&anyhow::anyhow!("every device failed"));
    assert!(m.starts_with("every device failed; "), "{m}");
    assert!(m.contains("check the log"), "{m}");
}

/// RA-109 / RA-110: queue timeouts and bad images log one line per interval each (their
/// own throttles, so one flood cannot hide the other), the held-back count on the next.
#[test]
fn timeout_and_bad_image_warnings_are_throttled_apart() {
    let m = ModelMetrics::new("m", "CPU", "");
    let every = u64::try_from(crate::metrics::LOG_THROTTLE_INTERVAL.as_millis()).unwrap();
    let (w, t) = (Duration::from_secs(20), Duration::from_secs(15));
    let e = anyhow::anyhow!("not an image");
    let timeouts: Vec<_> = (0..20)
        .map(|i| warn_timed_out(&m, 100 + i, "m", "r", w, t))
        .collect();
    let bad: Vec<_> = (0..20)
        .map(|i| warn_decode_failure(&m, 100 + i, "m", ("r", "cam.jpg"), &e))
        .collect();
    for got in [&timeouts, &bad] {
        assert_eq!(got.first(), Some(&Some(0)), "the first one logs");
        assert!(got.iter().skip(1).all(Option::is_none), "{got:?}");
    }
    assert_eq!(warn_timed_out(&m, 100 + every, "m", "r", w, t), Some(19));
    assert_eq!(
        warn_decode_failure(&m, 100 + every, "m", ("r", "cam.jpg"), &e),
        Some(19)
    );
}

/// The verify lane's start is tried again only after the backoff, and the warning of the
/// next failure counts the requests that went unverified without a try.
#[test]
fn a_failed_verifier_start_backs_off() {
    let t0 = Instant::now();
    let mut b = SpawnBackoff::new();
    assert!(b.may_try(t0));
    assert_eq!(b.failed(t0), 0);
    for s in 0..9 {
        assert!(!b.may_try(t0 + Duration::from_secs(s)), "{s}");
    }
    assert!(b.may_try(t0 + VERIFY_SPAWN_BACKOFF));
    assert_eq!(b.failed(t0 + VERIFY_SPAWN_BACKOFF), 9);
    assert!(!b.may_try(t0 + VERIFY_SPAWN_BACKOFF));
    b.started();
    assert!(b.may_try(t0 + VERIFY_SPAWN_BACKOFF));
    assert_eq!(b.skipped, 0);
}
