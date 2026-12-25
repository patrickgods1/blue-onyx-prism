//! Tests of the model registry ([`super`]): names, load requests, live settings, and the workers'
//! directory.

use super::*;
use crate::metrics::Metrics;
use std::time::Duration;

#[test]
fn name_normalization() {
    assert_eq!(normalize_name("IPcam-General"), "ipcam-general");
    assert_eq!(normalize_name("IPcam-general.onnx"), "ipcam-general");
    assert_eq!(normalize_name("yolo26s.XML"), "yolo26s");
    assert_eq!(normalize_name(".onnx"), ".onnx");
    assert_eq!(normalize_name(" a.b "), "a.b");
}

#[test]
fn load_request_fallback_rules() {
    use crate::backend::plan_candidates;
    let gpu = ["CPU".to_string(), "GPU".to_string()];
    let plan = |c: &Config, m: &ModelConfig| -> Vec<String> {
        plan_candidates(&c.device_spec_for(m).unwrap(), &gpu)
            .iter()
            .map(|c| c.device.to_string())
            .collect()
    };
    let mut c = Config {
        device: "GPU".into(),
        ..Config::default()
    };
    let m = ModelConfig::default();
    let r = load_request(&c, &m, "m.xml".into());
    assert_eq!(r.requested, "GPU");
    assert_eq!(plan(&c, &m), ["openvino:gpu", "openvino:cpu"]);
    c.force_cpu = true;
    let r = load_request(&c, &m, "m.xml".into());
    assert_eq!(r.requested, "CPU");
    assert_eq!(plan(&c, &m), ["openvino:cpu"]);
}

#[test]
fn apply_live_swaps_settings_and_default() {
    let metrics = Metrics::new("0");
    let workers = ["a", "b"]
        .iter()
        .map(|n| WorkerHandle::failed(*n, "test", metrics.model(n)))
        .collect();
    let reg = ModelRegistry::from_handles(workers, Some(0), RuntimeInfo::default());
    let mut c = Config::default();
    for n in ["a", "b", "off"] {
        c.models.push(ModelConfig {
            name: Some(n.into()),
            path: format!("{n}.onnx").into(),
            enabled: n != "off",
            ..Default::default()
        });
    }
    // Defaults everywhere: nothing changes.
    assert_eq!(reg.apply_live(&c), LiveApplied::default());
    c.confidence_threshold = 0.3;
    c.models[1].confidence_threshold = Some(0.8);
    c.models[1].object_filter = Some(vec!["person".into()]);
    c.request_timeout_secs = 3;
    c.default_model = Some("B".into());
    let applied = reg.apply_live(&c);
    assert_eq!(applied.models, ["a", "b"]);
    assert!(applied.default_changed);
    assert_eq!(reg.default_model().unwrap().name, "b");
    let a = reg.by_name("a").unwrap();
    assert_eq!(a.live().confidence_threshold, 0.3);
    assert_eq!(a.request_timeout(), Duration::from_secs(3));
    let b = reg.by_name("b").unwrap().live();
    assert_eq!(b.confidence_threshold, 0.8);
    assert_eq!(b.object_filter, ["person"]);
    // Idempotent.
    assert_eq!(reg.apply_live(&c), LiveApplied::default());
    // A device profile is live too: swapped in, no reload.
    c.models[0]
        .device_thresholds
        .insert("openvino:gpu".into(), 0.25);
    let applied = reg.apply_live(&c);
    assert_eq!(applied.models, ["a"]);
    assert!(!applied.default_changed);
    assert_eq!(reg.reloads("a"), 0);
    let a = reg.by_name("a").unwrap();
    assert_eq!(a.live().confidence_threshold, 0.3);
    assert_eq!(
        a.live().threshold_for("openvino:gpu.0"),
        (
            0.25,
            crate::config::ThresholdSource::Device("openvino:gpu".into())
        )
    );
    // Not loaded: the fallback.
    assert_eq!(
        a.effective_threshold(),
        (0.3, crate::config::ThresholdSource::Global)
    );
    *a.device.write().unwrap() = Some(crate::backend::DeviceInfo {
        spec: "openvino:gpu".into(),
        ..Default::default()
    });
    assert_eq!(a.effective_threshold().0, 0.25);
    c.models[0]
        .device_thresholds
        .insert("openvino:gpu".into(), 0.2);
    assert_eq!(reg.apply_live(&c).models, ["a"]);
    assert_eq!(a.effective_threshold().0, 0.2);
    assert_eq!(reg.apply_live(&c), LiveApplied::default());
    // A default that is not served falls back to the first served model.
    c.default_model = Some("off".into());
    assert!(reg.apply_live(&c).default_changed);
    assert_eq!(reg.default_model().unwrap().name, "a");
}

#[test]
fn peers_follow_the_served_workers() {
    let metrics = Metrics::new("0");
    let reg = ModelRegistry::from_handles(
        vec![
            WorkerHandle::failed("Day", "test", metrics.model("Day")),
            WorkerHandle::failed("night", "test", metrics.model("night")),
        ],
        Some(0),
        RuntimeInfo::default(),
    );
    let peers = reg.peers();
    assert_eq!(peers.get("NIGHT.onnx").unwrap().name, "night");
    assert_eq!(peers.get("day").unwrap().name, "Day");
    assert!(peers.get("other").is_none());
    // A worker taken out of the registry drops out of the directory with its last handle.
    let night = {
        let mut s = reg.write();
        let i = s.by_name["night"];
        let slot = s.workers.remove(i);
        s.rebuild_names();
        slot
    };
    assert!(peers.get("night").is_none());
    drop(night);
    reg.shutdown();
    assert!(peers.get("day").is_none(), "cleared at shutdown");
}
