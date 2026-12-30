//! Tests of the way from an inference to its answer ([`super`]): the threshold a request runs and
//! postprocesses at and its source.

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
    f.meta.live = Arc::new(super::super::super::LiveSettings {
        confidence_threshold: 0.5,
        fallback_source: ThresholdSource::Model,
        night_threshold: Some(0.3),
        ..super::super::super::LiveSettings::default()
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
