//! Tests of the live settings ([`super`]): thresholds per device, scene and request, night rules
//! per model, and what a swap on a handle changes.

use super::*;
use crate::backend::DeviceInfo;
use crate::metrics::ModelMetrics;
use crate::worker::WorkerHandle;

#[test]
fn threshold_override() {
    assert_eq!(effective_threshold(0.0, 0.5), 0.5);
    assert_eq!(effective_threshold(0.3, 0.5), 0.3);
    assert_eq!(effective_threshold(-1.0, 0.5), 0.5);
    assert_eq!(effective_threshold(f32::NAN, 0.5), 0.5);
    // PL-01: never below the floor, whether from the request or the config.
    let floor = crate::model::nms::MIN_CONFIDENCE_FLOOR;
    assert_eq!(floor, 0.01);
    assert_eq!(effective_threshold(0.000_001, 0.5), floor);
    assert_eq!(effective_threshold(0.0, 0.0), floor);
    assert_eq!(effective_threshold(0.0, 0.005), floor);
    assert_eq!(effective_threshold(f32::INFINITY, f32::NAN), floor);
    assert_eq!(effective_threshold(0.01, 0.5), 0.01);
    assert_eq!(effective_threshold(0.0, 0.02), 0.02);
    // Percent from a client that does not send a fraction; nonsense above 100 ignored.
    assert_eq!(effective_threshold(1.0, 0.5), 1.0);
    assert_eq!(effective_threshold(40.0, 0.5), 0.4);
    assert_eq!(effective_threshold(100.0, 0.5), 1.0);
    assert_eq!(effective_threshold(101.0, 0.5), 0.5);
    assert_eq!(effective_threshold(1e9, 0.5), 0.5);
}

#[test]
fn live_settings_resolve_night_rules_per_model() {
    use std::collections::BTreeMap;
    let mut c = Config {
        night_confidence_threshold: Some(0.6),
        label_thresholds: BTreeMap::from([("Person".to_string(), 0.5), ("car".to_string(), 0.7)]),
        person_aspect: Some([0.2, 0.9]),
        ..Config::default()
    };
    c.static_suppression.enabled = true;
    let plain = ModelConfig::default();
    let l = LiveSettings::for_model(&c, &plain);
    assert_eq!(l.filters.night_confidence_threshold, Some(0.6));
    assert_eq!(l.filters.person_aspect, Some([0.2, 0.9]));
    assert_eq!(l.filters.label_thresholds.len(), 2);
    assert!(l.static_suppression.enabled);
    let own = ModelConfig {
        night_confidence_threshold: Some(0.8),
        label_thresholds: Some(BTreeMap::from([("person".to_string(), 0.65)])),
        suppress_overlaps: Some(Vec::new()),
        static_suppression: Some(crate::static_memory::StaticSuppression::default()),
        ..ModelConfig::default()
    };
    let l = LiveSettings::for_model(&c, &own);
    assert_eq!(l.filters.night_confidence_threshold, Some(0.8));
    // Merged: the model's `person` replaces the global `Person`, `car` stays.
    assert_eq!(
        l.filters.label_thresholds,
        BTreeMap::from([("car".to_string(), 0.7), ("person".to_string(), 0.65)])
    );
    assert_eq!(l.filters.person_aspect, Some([0.2, 0.9]));
    assert!(!l.static_suppression.enabled);
    // Defaults: nothing to do.
    assert!(LiveSettings::default().filters.is_noop());
    assert!(!LiveSettings::default().static_suppression.enabled);
}

fn profiled(model: Option<f32>, profiles: &[(&str, f32)]) -> LiveSettings {
    let m = ModelConfig {
        confidence_threshold: model,
        device_thresholds: profiles.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        ..ModelConfig::default()
    };
    LiveSettings::for_model(&Config::default(), &m)
}

#[test]
fn night_threshold_replaces_the_threshold_on_night_and_ir_frames() {
    use crate::image_stats::Scene;
    let mut l = profiled(Some(0.5), &[("ort:coreml", 0.45)]);
    // Off: every scene uses the day value.
    assert_eq!(l.threshold_for_scene("ort:coreml", Scene::Ir).0, 0.45);
    l.night_threshold = Some(0.3);
    assert_eq!(
        l.threshold_for_scene("ort:coreml", Scene::Day),
        (0.45, ThresholdSource::Device("ort:coreml".into()))
    );
    // Lower than the profile and the model value at night and on IR frames.
    for s in [Scene::Night, Scene::Ir] {
        assert_eq!(
            l.threshold_for_scene("ort:coreml", s),
            (0.3, ThresholdSource::Night)
        );
        assert_eq!(l.threshold_for_scene("openvino:cpu", s).0, 0.3);
    }
    // A request's `min_confidence` still wins.
    assert_eq!(effective_threshold(0.6, 0.3), 0.6);
    let m = ModelConfig {
        night_threshold: Some(0.7),
        ..ModelConfig::default()
    };
    let l = LiveSettings::for_model(&Config::default(), &m);
    assert_eq!(l.threshold_for_scene("", Scene::Night).0, 0.7);
}

#[test]
fn threshold_for_picks_the_profile_of_the_device() {
    let dev = |s: &str| ThresholdSource::Device(s.into());
    let l = profiled(
        None,
        &[
            ("openvino:gpu", 0.25),
            ("ort:coreml", 0.3),
            ("ort:cuda:1", 0.2),
        ],
    );
    let global = Config::default().confidence_threshold;
    assert_eq!(l.confidence_threshold, global);
    assert_eq!(l.fallback_source, ThresholdSource::Global);
    assert_eq!(l.threshold_for("ort:coreml"), (0.3, dev("ort:coreml")));
    // No index = index 0, any spelling.
    for d in ["openvino:gpu", "openvino:gpu.0", "GPU", "GPU.0"] {
        assert_eq!(l.threshold_for(d), (0.25, dev("openvino:gpu")), "{d}");
    }
    assert_eq!(l.threshold_for("ort:cuda:1"), (0.2, dev("ort:cuda:1")));
    // Other devices and `auto`: the fallback.
    for d in ["openvino:gpu.1", "ort:cuda", "openvino:cpu", "auto", ""] {
        assert_eq!(l.threshold_for(d), (global, ThresholdSource::Global), "{d}");
    }
    let l = profiled(Some(0.4), &[("openvino:gpu.0", 0.25)]);
    assert_eq!(l.fallback_source, ThresholdSource::Model);
    assert_eq!(
        l.threshold_for("openvino:gpu"),
        (0.25, dev("openvino:gpu.0"))
    );
    assert_eq!(
        l.threshold_for("openvino:cpu"),
        (0.4, ThresholdSource::Model)
    );
    // A request's `min_confidence` still wins over the profile.
    let (t, _) = l.threshold_for("openvino:gpu");
    assert_eq!(effective_threshold(0.6, t), 0.6);
    assert_eq!(effective_threshold(0.0, t), 0.25);
}

#[test]
fn set_live_sees_a_profile_change_and_effective_threshold_follows_the_device() {
    let h = WorkerHandle::failed("m", "x", Arc::new(ModelMetrics::new("m", "CPU", "")));
    // Same as the defaults: no change.
    assert!(!h.set_live(profiled(None, &[])));
    assert!(h.set_live(profiled(None, &[("openvino:cpu", 0.3)])));
    assert!(!h.set_live(profiled(None, &[("openvino:cpu", 0.3)])));
    assert!(h.set_live(profiled(None, &[("openvino:cpu", 0.35)])));
    // Not loaded: the fallback.
    let global = Config::default().confidence_threshold;
    assert_eq!(h.effective_threshold(), (global, ThresholdSource::Global));
    *h.device.write().unwrap() = Some(DeviceInfo {
        requested: "auto".into(),
        spec: "openvino:cpu".into(),
        ..DeviceInfo::default()
    });
    assert_eq!(
        h.effective_threshold(),
        (0.35, ThresholdSource::Device("openvino:cpu".into()))
    );
    // A fallback to another device: its own value.
    *h.device.write().unwrap() = Some(DeviceInfo {
        requested: "openvino:cpu".into(),
        spec: "ort:cpu".into(),
        fell_back: true,
        ..DeviceInfo::default()
    });
    assert_eq!(h.effective_threshold(), (global, ThresholdSource::Global));
}
