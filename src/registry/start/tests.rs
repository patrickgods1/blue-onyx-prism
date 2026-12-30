//! Tests of starting a registry ([`super`]): configs that are refused, the default model, and the
//! size of the decode + preprocess pool.

use super::*;
use std::collections::HashMap;

#[test]
fn empty_config_is_an_error() {
    let c = Config::default();
    let m = Arc::new(Metrics::new("0"));
    let err = ModelRegistry::start(&c, &m, CancellationToken::new()).expect_err("must fail");
    assert!(format!("{err:#}").contains("--model"));
}

#[test]
fn duplicate_names_rejected() {
    let mut c = Config::default();
    for p in ["a/x.onnx", "b/X.xml"] {
        c.models.push(ModelConfig {
            path: p.into(),
            ..Default::default()
        });
    }
    let m = Arc::new(Metrics::new("0"));
    let err = ModelRegistry::start(&c, &m, CancellationToken::new()).expect_err("must fail");
    assert!(format!("{err:#}").contains("duplicate"));
}

#[test]
fn default_model_resolution() {
    let mut c = Config::default();
    for p in ["models/yolo26s.xml", "models/IPcam-general.onnx"] {
        c.models.push(ModelConfig {
            path: p.into(),
            ..Default::default()
        });
    }
    assert_eq!(resolve_default(&c), Some(0));
    for name in ["IPcam-general", "ipcam-GENERAL.onnx", " ipcam-general "] {
        c.default_model = Some(name.into());
        assert_eq!(resolve_default(&c), Some(1), "{name}");
    }
    c.default_model = Some("yolo26s.XML".into());
    assert_eq!(resolve_default(&c), Some(0));
    c.default_model = Some("nope".into());
    assert_eq!(resolve_default(&c), Some(0));
    c.default_model = Some(String::new());
    assert_eq!(resolve_default(&c), Some(0));
    c.models.clear();
    assert_eq!(resolve_default(&c), None);
}

#[test]
fn default_model_resolution_over_enabled_models() {
    let mut c = Config::default();
    for (p, enabled) in [("a.onnx", false), ("b.onnx", true), ("c.onnx", true)] {
        c.models.push(ModelConfig {
            path: p.into(),
            enabled,
            ..Default::default()
        });
    }
    // Indices are into the enabled models (= the workers): b -> 0, c -> 1.
    assert_eq!(resolve_default(&c), Some(0));
    c.default_model = Some("c".into());
    assert_eq!(resolve_default(&c), Some(1));
    // Default names a disabled model: first enabled one.
    c.default_model = Some("a".into());
    assert_eq!(resolve_default(&c), Some(0));
    for m in &mut c.models {
        m.enabled = false;
    }
    assert_eq!(resolve_default(&c), None);
}

/// Startup's default (enabled models counted before it) equals the by-name one every later
/// change uses, with disabled entries before the default (QA-278).
#[test]
fn startup_and_by_name_defaults_agree_with_disabled_entries_first() {
    let mut c = Config::default();
    for (p, enabled) in [
        ("a.onnx", false),
        ("b.onnx", false),
        ("c.onnx", true),
        ("d.onnx", false),
        ("e.onnx", true),
    ] {
        c.models.push(ModelConfig {
            path: p.into(),
            enabled,
            ..Default::default()
        });
    }
    // The workers are the enabled models in config order, as `plan_models` makes them.
    let by_name: HashMap<String, usize> = c
        .enabled_models()
        .enumerate()
        .map(|(i, m)| (m.key(), i))
        .collect();
    for default in [
        None,
        Some("a"),
        Some("C"),
        Some("d"),
        Some("e.onnx"),
        Some("nope"),
    ] {
        c.default_model = default.map(str::to_string);
        assert_eq!(
            resolve_default(&c),
            default_by_name(&c, &by_name, by_name.len()),
            "{default:?}"
        );
    }
    c.default_model = Some("e".into());
    assert_eq!(resolve_default(&c), Some(1));
}

#[test]
fn all_disabled_still_validates_names() {
    let mut c = Config::default();
    for p in ["a/x.onnx", "b/X.xml"] {
        c.models.push(ModelConfig {
            path: p.into(),
            enabled: false,
            ..Default::default()
        });
    }
    let m = Arc::new(Metrics::new("0"));
    let err = ModelRegistry::start(&c, &m, CancellationToken::new()).expect_err("must fail");
    assert!(format!("{err:#}").contains("duplicate"));
}

#[test]
fn pool_size_from_profile_and_planned_devices() {
    use crate::backend::spec::{Device, Runtime, Target};
    use crate::backend::{GpuAdapter, GpuVendor, HardwareInfo};
    use crate::profile::{Facts, classify};
    let hw = HardwareInfo::new(
        "windows",
        "x86_64",
        vec![GpuAdapter {
            vendor: GpuVendor::Intel,
            name: "Intel(R) UHD Graphics 630".into(),
            vram_mb: 0,
            index: 0,
            discrete: false,
            cuda: None,
        }],
    );
    let profile = classify(&Facts::from_hardware(6, Some(16.0), &hw));
    let cpu = Device::new(Runtime::OpenVino, Target::Cpu, None).unwrap();
    let ort_cpu = Device::new(Runtime::Ort, Target::Cpu, None).unwrap();
    let gpu = Device::new(Runtime::OpenVino, Target::Gpu, None).unwrap();
    let mut c = Config::default();
    assert_eq!(preprocess_threads(&c, &profile, &[]), 3);
    assert_eq!(preprocess_threads(&c, &profile, &[Some(gpu), Some(cpu)]), 3);
    assert_eq!(
        preprocess_threads(&c, &profile, &[Some(cpu), Some(ort_cpu), None]),
        2,
        "every model on a CPU device"
    );
    assert_eq!(preprocess_threads(&c, &profile, &[None]), 3);
    c.preprocess_threads = 6;
    assert_eq!(preprocess_threads(&c, &profile, &[Some(cpu)]), 6);
    // QA-120: accepted up to 256, applied up to the cap (with a warning, once).
    c.preprocess_threads = 200;
    let cap = crate::profile::MAX_PREPROCESS_THREADS_SETTING;
    assert_eq!(preprocess_threads(&c, &profile, &[Some(gpu)]), cap);
    assert!(
        !crate::profile::warn_capped("", "preprocess_threads", 200, cap),
        "the call above warned"
    );
}
