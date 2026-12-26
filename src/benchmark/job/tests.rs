//! Tests of what a run needs before it starts ([`super`]): the config's models, the configured
//! device and the reference model.

use super::super::scoring::reference_device;
use super::*;
use crate::backend::spec::Device;

#[test]
fn config_models_are_the_enabled_entries() {
    let m = |n: &str, enabled: bool| ModelConfig {
        path: format!("models/{n}.onnx").into(),
        enabled,
        ..Default::default()
    };
    let mut config = Config {
        models: vec![m("a", false), m("b", true), m("c", false), m("d", true)],
        ..Default::default()
    };
    let names: Vec<String> = config_models(&config)
        .unwrap()
        .iter()
        .map(|m| m.effective_name())
        .collect();
    assert_eq!(names, ["b", "d"]);
    assert_eq!(find_model(&config, "C.onnx").unwrap().effective_name(), "c");
    assert!(find_model(&config, "zzz").is_none());

    for model in &mut config.models {
        model.enabled = false;
    }
    let err = config_models(&config).unwrap_err();
    assert!(format!("{err:#}").contains("disabled"), "{err:#}");
    let err = config_models(&Config::default()).unwrap_err();
    assert!(format!("{err:#}").contains("no models"), "{err:#}");
}

#[test]
fn configured_device_resolves_auto_and_force_cpu() {
    use crate::backend::select::{RuntimeProbe, select};
    let hw = crate::backend::HardwareInfo::this_platform_without_gpus();
    let sel = select(&hw, &RuntimeProbe::openvino_only(&["CPU".into()]), true);
    let m = ModelConfig::default();
    let mut c = Config::default();
    assert_eq!(
        configured_device(&c, &m, &sel).as_deref(),
        Some("openvino:cpu")
    );
    let over = ModelConfig {
        device: Some("ort:coreml".into()),
        ..Default::default()
    };
    assert_eq!(
        configured_device(&c, &over, &sel).as_deref(),
        Some("ort:coreml")
    );
    c.force_cpu = true;
    assert_eq!(
        configured_device(&c, &over, &sel).as_deref(),
        Some("openvino:cpu")
    );
    assert_eq!(reference_device(&sel), Some(Device::OPENVINO_CPU));
}

#[test]
fn reference_model_choice() {
    let dir = std::env::temp_dir().join(format!("bop-ref-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["IPcam-general.onnx", "dfine-s.onnx", "rt-detrv2-l.onnx"] {
        std::fs::write(dir.join(f), b"x").unwrap();
    }
    std::fs::write(
        dir.join("IPcam-general.yaml"),
        "NAMES:\n  - person\n  - vehicle\n  - unknown\n",
    )
    .unwrap();
    let m = |n: &str| ModelConfig {
        name: Some(n.into()),
        path: dir.join(format!("{n}.onnx")),
        ..Default::default()
    };
    let c = Config {
        models: vec![
            m("IPcam-general"),
            m("dfine-s"),
            m("rt-detrv2-x"),
            m("rt-detrv2-l"),
        ],
        ..Default::default()
    };
    // rt-detrv2-x is configured but its file is missing: the next best present one.
    assert_eq!(
        pick_reference(&c, None).unwrap().effective_name(),
        "rt-detrv2-l"
    );
    assert_eq!(
        pick_reference(&c, Some("DFINE-S"))
            .unwrap()
            .effective_name(),
        "dfine-s"
    );
    let e = pick_reference(&c, Some("rt-detrv2-x")).unwrap_err();
    assert!(format!("{e:#}").contains("not found"), "{e:#}");
    assert!(pick_reference(&c, Some("zzz")).is_err());
    // Only a non-COCO model: no reference.
    let only = Config {
        models: vec![m("IPcam-general")],
        ..Default::default()
    };
    assert!(pick_reference(&only, None).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

/// QA-048: `rt-detrv2-ms` starts with `rt-detrv2-m`; it ranks as itself (below dfine-m), not
/// as the larger model whose name is its prefix.
#[test]
fn reference_rank_uses_the_longest_prefix() {
    let dir = crate::test_dirs::TempDir::new("ref-prefix");
    for f in ["rt-detrv2-ms.onnx", "dfine-m.onnx"] {
        std::fs::write(dir.join(f), b"x").unwrap();
    }
    let m = |n: &str| ModelConfig {
        name: Some(n.into()),
        path: dir.join(format!("{n}.onnx")),
        ..Default::default()
    };
    let c = Config {
        models: vec![m("rt-detrv2-ms"), m("dfine-m")],
        ..Default::default()
    };
    assert_eq!(
        pick_reference(&c, None).unwrap().effective_name(),
        "dfine-m"
    );
}
