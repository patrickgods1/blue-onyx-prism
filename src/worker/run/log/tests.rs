//! Tests of the run loop's log lines and texts ([`super`]): the threshold's source, the done line,
//! the summary of the detections, the text of a failed load and the throttled warnings.

use super::*;
use crate::config::ThresholdSource;
use crate::model::filters::SuppressReason;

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
