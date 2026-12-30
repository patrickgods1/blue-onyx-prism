//! Tests of the config forms ([`super`]): which fields are applied, what is refused as a whole, and
//! what no form can change.

use super::*;
use crate::config::{LogLevel, ModelConfig};
use crate::model::ModelFamilyKind;
use std::collections::HashMap;

fn three_models() -> Config {
    Config {
        models: ["a", "b", "c"]
            .iter()
            .map(|n| ModelConfig {
                path: format!("models/{n}.onnx").into(),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    }
}

#[test]
fn apply_thresholds_writes_per_model_values() {
    use super::apply_model_thresholds;
    let m = |n: &str, t: Option<f32>| ModelConfig {
        name: Some(n.into()),
        path: format!("models/{n}.onnx").into(),
        confidence_threshold: t,
        ..Default::default()
    };
    let mut c = Config {
        confidence_threshold: 0.5,
        models: vec![m("a", None), m("b", Some(0.4)), m("c", None)],
        ..Default::default()
    };
    let changes = apply_model_thresholds(
        &mut c,
        &[("A".into(), 0.35), ("b".into(), 0.4), ("c".into(), 0.5)],
    )
    .unwrap();
    // b and c already have these effective thresholds.
    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].describe(), "a: 0.50 (global) -> 0.35");
    assert_eq!(c.models[0].confidence_threshold, Some(0.35));
    assert_eq!(c.models[2].confidence_threshold, None);
    let changes = apply_model_thresholds(&mut c, &[("b".into(), 0.6)]).unwrap();
    assert_eq!(changes[0].describe(), "b: 0.40 -> 0.60");
    // Bad input changes nothing.
    let before = c.clone();
    for bad in [("zzz", 0.3), ("a", 0.0), ("a", 1.5), ("a", f32::NAN)] {
        assert!(
            apply_model_thresholds(&mut c, &[("c".into(), 0.3), (bad.0.into(), bad.1)]).is_err()
        );
        assert_eq!(c, before);
    }
    // The value round-trips through the config file as written.
    let text = serde_json::to_string(&c).unwrap();
    assert!(text.contains(r#""confidence_threshold":0.35"#), "{text}");
}

#[test]
fn device_thresholds_set_remove_skip_and_stay_atomic() {
    let mut c = three_models();
    c.fill_model_names();
    c.models[1].confidence_threshold = Some(0.38);
    c.models[1]
        .device_thresholds
        .insert("ort:coreml".into(), 0.38);
    let e = |m: &str, d: &str, t: Option<f32>| (m.to_string(), d.to_string(), t);
    let changes = apply_device_thresholds(
        &mut c,
        &[
            e("B", "ort:coreml", Some(0.30)),
            e("b", "CPU", Some(0.344)),
            // No profile to remove, and an unchanged value: skipped.
            e("a", "ort:cpu", None),
            e("c", "ort:cpu", None),
        ],
    )
    .unwrap();
    let text: Vec<String> = changes.iter().map(ProfileChange::describe).collect();
    assert_eq!(
        text,
        [
            "b on ort:coreml: 0.38 -> 0.30",
            "b on openvino:cpu: none -> 0.34"
        ]
    );
    let p = &c.models[1].device_thresholds;
    assert_eq!(p.get("ort:coreml"), Some(&0.3));
    assert_eq!(p.get("openvino:cpu"), Some(&0.34));
    // The model default is left alone.
    assert_eq!(c.models[1].confidence_threshold, Some(0.38));
    assert!(c.models[0].device_thresholds.is_empty());
    let json = serde_json::to_value(&changes[1]).unwrap();
    assert_eq!(
        json,
        serde_json::json!({"model": "b", "device": "openvino:cpu", "from": null, "to": 0.34})
    );

    // The same value again: no change. Removing: from -> none.
    assert!(
        apply_device_thresholds(&mut c, &[e("b", "ort:coreml", Some(0.3))])
            .unwrap()
            .is_empty()
    );
    let changes = apply_device_thresholds(&mut c, &[e("b", "ort:coreml", None)]).unwrap();
    assert_eq!(changes[0].describe(), "b on ort:coreml: 0.30 -> none");
    assert!(!c.models[1].device_thresholds.contains_key("ort:coreml"));

    // Another spelling of a saved device replaces that entry (gpu.0 == gpu).
    c.models[2]
        .device_thresholds
        .insert("openvino:gpu.0".into(), 0.2);
    let changes = apply_device_thresholds(&mut c, &[e("c", "GPU", Some(0.25))]).unwrap();
    assert_eq!(changes[0].describe(), "c on openvino:gpu: 0.20 -> 0.25");
    let keys: Vec<&String> = c.models[2].device_thresholds.keys().collect();
    assert_eq!(keys, ["openvino:gpu"]);
    // A later entry for the same device wins; set and back is no change.
    let changes = apply_device_thresholds(
        &mut c,
        &[e("c", "openvino:gpu", Some(0.4)), e("c", "GPU", Some(0.25))],
    )
    .unwrap();
    assert!(changes.is_empty(), "{changes:?}");
    assert!(c.validate().is_ok());

    // Bad input changes nothing.
    let before = c.clone();
    for bad in [
        e("zzz", "ort:cpu", Some(0.3)),
        e("a", "auto", Some(0.3)),
        e("a", "nonsense", Some(0.3)),
        e("a", "ort:cpu", Some(0.0)),
        e("a", "ort:cpu", Some(0.004)),
        e("a", "ort:cpu", Some(1.5)),
        e("a", "ort:cpu", Some(f32::NAN)),
    ] {
        let r = apply_device_thresholds(&mut c, &[e("a", "ort:cpu", Some(0.3)), bad.clone()]);
        assert!(r.is_err(), "{bad:?}");
        assert_eq!(c, before, "{bad:?}");
    }
    let err = apply_device_thresholds(&mut c, &[e("a", "auto", Some(0.3))]).unwrap_err();
    assert!(format!("{err:#}").contains("one device"), "{err:#}");
}

#[test]
fn model_devices_are_applied_atomically() {
    let mut c = super::Config {
        models: ["IPcam-general", "dfine-s"]
            .iter()
            .map(|n| ModelConfig {
                path: format!("models/{n}.onnx").into(),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    let set = |pairs: &[(&str, Option<&str>)]| -> Vec<(String, Option<String>)> {
        pairs
            .iter()
            .map(|(n, d)| (n.to_string(), d.map(str::to_string)))
            .collect()
    };
    let ch = super::apply_model_devices(
        &mut c,
        &set(&[
            ("ipcam-general.onnx", Some("openvino:cpu")),
            ("DFINE-S", Some(" ort:coreml ")),
        ]),
    )
    .unwrap();
    assert_eq!(ch.len(), 2);
    assert_eq!(ch[0].describe(), "IPcam-general: global -> openvino:cpu");
    assert_eq!(c.models[1].device.as_deref(), Some("ort:coreml"));
    // Unchanged values are not reported; "" and "global" clear the override.
    let ch = super::apply_model_devices(
        &mut c,
        &set(&[
            ("IPcam-general", Some("openvino:cpu")),
            ("dfine-s", Some("global")),
        ]),
    )
    .unwrap();
    assert_eq!(ch.len(), 1);
    assert_eq!(ch[0].to, None);
    assert_eq!(c.models[1].device, None);
    // Bad device or unknown model: error, nothing changed.
    let before = c.clone();
    for bad in [
        set(&[
            ("dfine-s", Some("ort:coreml")),
            ("IPcam-general", Some("vulkan")),
        ]),
        set(&[("dfine-s", Some("ort:coreml")), ("zzz", Some("ort:cpu"))]),
    ] {
        assert!(super::apply_model_devices(&mut c, &bad).is_err());
        assert_eq!(c, before);
    }
}

fn form(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn with_model() -> Config {
    Config {
        models: vec![ModelConfig {
            path: "models/IPcam-general.onnx".into(),
            family: ModelFamilyKind::Yolo5,
            ..Default::default()
        }],
        ..Default::default()
    }
}

#[test]
fn checkboxes_change_only_with_their_marker() {
    let mut c = with_model();
    c.force_cpu = true;
    c.save_ref_image = true;
    // A post without the markers (e.g. the models JSON form) leaves both boxes alone.
    apply_config_form(&mut c, &form(&[("port", "4000")])).unwrap();
    assert!(c.force_cpu && c.save_ref_image);
    // With the markers an absent box means unchecked.
    apply_config_form(
        &mut c,
        &form(&[("inference_settings", "1"), ("image_settings", "1")]),
    )
    .unwrap();
    assert!(!c.force_cpu && !c.save_ref_image);
}

#[test]
fn save_image_retention_fields_apply() {
    let mut c = with_model();
    apply_config_form(
        &mut c,
        &form(&[
            ("save_image_max_age_days", "0"),
            ("save_image_max_mb", "512"),
        ]),
    )
    .unwrap();
    assert_eq!((c.save_image_max_age_days, c.save_image_max_mb), (0, 512));
}

#[test]
fn config_form_applies_all_fields() {
    let mut c = with_model();
    let models = r#"[{"name":"a","path":"m/a.xml","family":"yolo26"},
                         {"path":"m/IPcam-general.onnx","family":"yolo5","lazy":true}]"#;
    let f = form(&[
        ("port", " 4000 "),
        ("request_timeout_secs", "20"),
        ("worker_queue_size", "8"),
        ("device", "GPU.1"),
        ("gpu_index", "1"),
        ("inference_settings", "1"),
        ("force_cpu", "on"),
        ("cache_dir", ""),
        ("confidence_threshold", "0.35"),
        ("nms_iou", "0.6"),
        ("object_filter", " person, car ,,dog "),
        ("log_level", "DEBUG"),
        ("log_path", "logs"),
        ("save_image_path", ""),
        ("image_settings", "1"),
        ("save_ref_image", "true"),
        ("intra_threads", "4"),
        ("default_model", "ipcam-general.onnx"),
        ("models_json", models),
    ]);
    apply_config_form(&mut c, &f).unwrap();
    assert_eq!(c.port, 4000);
    assert_eq!(c.request_timeout_secs, 20);
    assert_eq!(c.worker_queue_size, 8);
    assert_eq!(c.device, "GPU.1");
    assert_eq!(c.gpu_index, 1);
    assert!(c.force_cpu);
    assert_eq!(c.cache_dir, "");
    assert_eq!(c.confidence_threshold, 0.35);
    assert_eq!(c.nms_iou, 0.6);
    assert_eq!(c.object_filter, vec!["person", "car", "dog"]);
    assert_eq!(c.log_level, LogLevel::Debug);
    // Relative directory settings are stored resolved under the data root.
    assert_eq!(c.log_path, Some(c.data_root().join("logs")));
    assert_eq!(c.save_image_path, None);
    assert!(c.save_ref_image);
    assert_eq!(c.intra_threads, 4);
    assert_eq!(c.models.len(), 2);
    assert!(c.models[1].lazy);
    assert_eq!(c.default_model_index(), Some(1));

    // Unchecked boxes are absent from a form that shows them (marker fields); absent text
    // fields keep their values.
    apply_config_form(
        &mut c,
        &form(&[
            ("default_model", ""),
            ("inference_settings", "1"),
            ("image_settings", "1"),
        ]),
    )
    .unwrap();
    assert!(!c.force_cpu && !c.save_ref_image);
    assert_eq!(c.port, 4000);
    assert_eq!(c.default_model, None);
    assert_eq!(c.models.len(), 2);
}

/// `bind_address` round-trips; `allow_remote_admin` (retired) is read from old files but is no
/// form field any more and is never written.
#[test]
fn access_settings() {
    let d = Config::default();
    assert_eq!(d.bind_address.to_string(), "0.0.0.0");
    let c: Config = serde_json::from_str(r#"{"port": 1234}"#).unwrap();
    assert_eq!(c.bind_address, d.bind_address);
    let c: Config =
        serde_json::from_str(r#"{"bind_address": "::1", "allow_remote_admin": true}"#).unwrap();
    assert_eq!(c.bind_address.to_string(), "::1");
    assert!(
        c.allow_remote_admin,
        "read, so the start can warn and rotate"
    );
    let v = serde_json::to_value(&c).unwrap();
    assert_eq!(v["bind_address"], "::1");
    assert!(v.get("allow_remote_admin").is_none(), "never written: {v}");

    let mut c = with_model();
    apply_config_form(
        &mut c,
        &form(&[
            ("bind_address", "127.0.0.1"),
            ("access_settings", "1"),
            ("allow_remote_admin", "on"),
        ]),
    )
    .unwrap();
    assert_eq!(c.bind_address.to_string(), "127.0.0.1");
    assert!(!c.allow_remote_admin, "the form does not set it");
    assert!(!FORM_FIELDS.contains(&"allow_remote_admin"));
}

#[test]
fn config_form_rejects_invalid_input_atomically() {
    let original = with_model();
    let cases: &[(&str, &str, &str)] = &[
        ("port", "0", "port"),
        ("port", "70000", "port"),
        ("port", "abc", "port"),
        ("request_timeout_secs", "0", "request_timeout_secs"),
        ("save_image_max_age_days", "3651", "save_image_max_age_days"),
        ("save_image_max_mb", "x", "save_image_max_mb"),
        ("worker_queue_size", "-1", "worker_queue_size"),
        ("confidence_threshold", "1.5", "confidence_threshold"),
        ("nms_iou", "x", "nms_iou"),
        ("log_level", "loud", "log_level"),
        ("device", "G P U", "device"),
        ("models_json", "[{not json", "models"),
        ("models_json", "[]", "at least one"),
        ("models_json", r#"{"path":"a.xml"}"#, "models"),
        (
            "models_json",
            r#"[{"path":"a/x.onnx"},{"path":"b/X.xml"}]"#,
            "duplicate",
        ),
        ("models_json", r#"[{"name":"x"}]"#, "path"),
        (
            "models_json",
            r#"[{"path":"a.xml","enabled":false}]"#,
            "must be enabled",
        ),
        ("default_model", "nope", "default_model"),
        ("bind_address", "localhost", "bind_address"),
        ("save_image_path", "/etc/cron.d", "system directory"),
        (
            "save_image_path",
            "C:\\Windows\\System32",
            "system directory",
        ),
        ("log_path", "../../x", "'..'"),
        ("log_path", "\\\\server\\share", "UNC"),
        ("cache_dir", "C:cache", "drive-relative"),
        ("cache_dir", "a\u{0}b", "NUL"),
    ];
    for (field, value, needle) in cases {
        let mut c = original.clone();
        let f = form(&[(field, value), ("force_cpu", "on"), ("port", "1234")]);
        let f = if *field == "port" {
            form(&[(field, value), ("force_cpu", "on")])
        } else {
            f
        };
        let err = apply_config_form(&mut c, &f)
            .err()
            .unwrap_or_else(|| panic!("{field}={value} must fail"));
        assert!(
            format!("{err:#}").contains(needle),
            "{field}={value}: {err:#}"
        );
        assert_eq!(c, original, "{field}={value} must not modify the config");
    }
}

// Unix path layout (absolute `/...` paths, lib64 / ld.so.conf dirs).
#[cfg(unix)]
#[test]
fn directory_settings_are_resolved_under_the_data_root() {
    let mut c = with_model();
    c.download_dir = Some(PathBuf::from("/srv/prism"));
    apply_config_form(
        &mut c,
        &form(&[
            ("cache_dir", "cache"),
            ("log_path", " \"logs\" "),
            ("save_image_path", "/var/lib/prism/shots/"),
        ]),
    )
    .unwrap();
    let root = PathBuf::from("/srv/prism");
    assert_eq!(c.cache_dir, root.join("cache").display().to_string());
    assert_eq!(c.log_path, Some(root.join("logs")));
    assert_eq!(
        c.save_image_path,
        Some(PathBuf::from("/var/lib/prism/shots/"))
    );
    // Empty clears the optional ones and disables the cache.
    apply_config_form(
        &mut c,
        &form(&[("cache_dir", ""), ("log_path", ""), ("save_image_path", "")]),
    )
    .unwrap();
    assert_eq!(c.cache_dir, "");
    assert_eq!((c.log_path, c.save_image_path), (None, None));
}

/// S1: the Config page cannot point a folder at the data root (it holds `auth`), at its
/// `auth` / `tools` / `openvino` / `onnxruntime` or at a drive root; a file already holding
/// such a folder still saves other changes.
#[test]
fn folder_edits_refuse_protected_and_root_folders() {
    let root = crate::test_dirs::TempDir::new("form-folders");
    let mut c = with_model();
    c.download_dir = Some(root.to_path_buf());
    let root_text = root.display().to_string();
    let auth = root.join("auth").display().to_string();
    let tools = root.join("tools").join("x").display().to_string();
    let drive = if cfg!(windows) { r"C:\" } else { "/" };
    for (key, v) in [
        ("save_image_path", root_text.as_str()),
        ("log_path", auth.as_str()),
        ("cache_dir", tools.as_str()),
        ("models_dir", root_text.as_str()),
        ("save_image_path", drive),
    ] {
        let before = c.clone();
        let e = apply_config_form(&mut c, &form(&[(key, v)])).unwrap_err();
        assert!(
            e.to_string().starts_with(&format!("{key}: ")),
            "{key}={v}: {e}"
        );
        assert_eq!(c, before, "nothing applied");
    }
    let shots = root.join("shots").display().to_string();
    apply_config_form(&mut c, &form(&[("save_image_path", shots.as_str())])).unwrap();
    // Already in the file: saving the same value with another change works.
    c.save_image_path = Some(root.to_path_buf());
    apply_config_form(
        &mut c,
        &form(&[("save_image_path", root_text.as_str()), ("port", "4001")]),
    )
    .unwrap();
    assert_eq!(c.port, 4001);
}

/// S1 review: a relative folder from an older file that the page sends back as it is counts
/// as unchanged, whatever the exe folder: the old and the new value are resolved alike (under
/// the data root, as the form resolves what it is sent).
#[test]
fn a_relative_folder_sent_back_unchanged_is_not_checked_again() {
    let root = crate::test_dirs::TempDir::new("form-legacy");
    assert_ne!(root.to_path_buf(), crate::exe_dir());
    let mut c = with_model();
    c.download_dir = Some(root.to_path_buf());
    c.log_path = Some(PathBuf::from("."));
    apply_config_form(&mut c, &form(&[("log_path", "."), ("port", "4002")])).unwrap();
    assert_eq!(c.port, 4002);
    // A real change to the same kind of folder is still refused.
    let mut c = with_model();
    c.download_dir = Some(root.to_path_buf());
    let e = apply_config_form(&mut c, &form(&[("log_path", ".")])).unwrap_err();
    assert!(e.to_string().starts_with("log_path: "), "{e}");
}

#[test]
fn models_selection() {
    let mut c = three_models();
    apply_models_selection(&mut c, &["B".into(), "c.onnx".into()], Some("c")).unwrap();
    let on: Vec<bool> = c.models.iter().map(|m| m.enabled).collect();
    assert_eq!(on, [false, true, true]);
    assert_eq!(c.default_model.as_deref(), Some("c"));

    // A default that is not checked gets enabled.
    apply_models_selection(&mut c, &["b".into()], Some("a")).unwrap();
    let on: Vec<bool> = c.models.iter().map(|m| m.enabled).collect();
    assert_eq!(on, [true, true, false]);
    assert_eq!(c.default_model.as_deref(), Some("a"));

    // No default chosen clears it.
    apply_models_selection(&mut c, &["c".into()], None).unwrap();
    assert_eq!(c.default_model, None);
    assert_eq!(c.effective_default_index(), Some(2));

    let before = c.clone();
    for (enabled, default, needle) in [
        (vec![], None, "at least one"),
        (vec![], Some(" "), "at least one"),
        (vec!["zzz".to_string()], None, "zzz"),
        (vec!["a".to_string()], Some("zzz"), "zzz"),
    ] {
        let err = apply_models_selection(&mut c, &enabled, default).unwrap_err();
        assert!(format!("{err:#}").contains(needle), "{err:#}");
        assert_eq!(c, before);
    }
}

#[test]
fn config_form_device_specs() {
    for ok in ["auto", "openvino:gpu.1", "ort:cuda:0", "cpu", "NPU"] {
        let mut c = with_model();
        apply_config_form(&mut c, &form(&[("device", ok)])).unwrap();
        assert_eq!(c.device, ok);
    }
    let mut c = with_model();
    let err = apply_config_form(&mut c, &form(&[("device", "ort:gpu")])).unwrap_err();
    assert!(format!("{err:#}").starts_with("device:"), "{err:#}");
    let models = r#"[{"path":"a.onnx","device":"XPU"}]"#;
    let err = apply_config_form(&mut c, &form(&[("models_json", models)])).unwrap_err();
    assert!(format!("{err:#}").contains("device"), "{err:#}");
}

#[test]
fn timezone_is_parsed_from_the_form() {
    let mut c = Config::default();
    parse_config_form(&mut c, &form(&[("timezone", " America/New_York ")])).unwrap();
    assert_eq!(c.timezone.to_string(), "America/New_York");
    let err = parse_config_form(&mut c, &form(&[("timezone", "mars")])).unwrap_err();
    assert!(format!("{err:#}").contains("timezone"), "{err:#}");
    // The retired name is not a form field.
    parse_config_form(&mut c, &form(&[("log_timezone", "utc")])).unwrap();
    assert_eq!(c.timezone.to_string(), "America/New_York");
}

#[test]
fn log_format_is_accepted_from_api_forms() {
    let mut c = Config::default();
    parse_config_form(&mut c, &form(&[("log_format", "json")])).unwrap();
    assert_eq!(c.log_format, crate::config::LogFormat::Json);
    let err = parse_config_form(&mut c, &form(&[("log_format", "xml")])).unwrap_err();
    assert!(format!("{err:#}").contains("log_format"), "{err:#}");
}

#[test]
fn night_fieldset_sets_and_clears_only_its_parts() {
    let mut c = with_model();
    c.night_label_thresholds.insert("car".into(), 0.8);
    c.suppress_overlaps
        .push(crate::model::filters::OverlapRule {
            drop: "dog".into(),
            if_overlaps: "cat".into(),
            iou: 0.5,
            night_only: false,
        });
    let on = form(&[
        ("night_settings", "1"),
        ("night_confidence_threshold", "0.6"),
        ("night_person_threshold", "0.7"),
        ("person_aspect_min", "0.2"),
        ("person_aspect_max", "0.9"),
        ("drop_person_on_plant", "on"),
        ("static_suppression", "on"),
    ]);
    apply_config_form(&mut c, &on).unwrap();
    assert_eq!(c.night_confidence_threshold, Some(0.6));
    assert_eq!(night_person_threshold(&c), Some(0.7));
    assert_eq!(c.night_label_thresholds.get("car"), Some(&0.8));
    assert_eq!(c.person_aspect, Some([0.2, 0.9]));
    assert!(has_plant_rule(&c));
    assert_eq!(c.suppress_overlaps.len(), 2);
    assert!(c.static_suppression.enabled);
    // Posting it again adds no second plant rule.
    apply_config_form(&mut c, &on).unwrap();
    assert_eq!(c.suppress_overlaps.len(), 2);
    // A form without the marker (another form, an API client) leaves the checkboxes.
    apply_config_form(&mut c, &form(&[("port", "4000")])).unwrap();
    assert!(has_plant_rule(&c) && c.static_suppression.enabled);
    // Cleared fields and unchecked boxes turn the parts off; the rest stays.
    let off = form(&[
        ("night_settings", "1"),
        ("night_confidence_threshold", ""),
        ("night_person_threshold", ""),
        ("person_aspect_min", ""),
        ("person_aspect_max", ""),
    ]);
    apply_config_form(&mut c, &off).unwrap();
    assert_eq!(c.night_confidence_threshold, None);
    assert_eq!(night_person_threshold(&c), None);
    assert_eq!(c.night_label_thresholds.get("car"), Some(&0.8));
    assert_eq!(c.person_aspect, None);
    assert!(!has_plant_rule(&c));
    assert_eq!(c.suppress_overlaps.len(), 1, "the dog/cat rule stays");
    assert!(!c.static_suppression.enabled);
    // Errors leave the config untouched.
    let before = c.clone();
    for (k, v, want) in [
        (
            "night_confidence_threshold",
            "2",
            "night_confidence_threshold",
        ),
        ("night_person_threshold", "x", "night_person_threshold"),
        ("person_aspect_min", "0.2", "person_aspect"),
        ("person_aspect_max", "0.1", "person_aspect"),
    ] {
        let mut f = form(&[(k, v)]);
        if k == "person_aspect_max" {
            f.insert("person_aspect_min".into(), "0.5".into());
        }
        let e = format!("{:#}", apply_config_form(&mut c, &f).unwrap_err());
        assert!(e.contains(want), "{k}: {e}");
        assert_eq!(c, before);
    }
}

/// The Folders fieldset: `models_dir` resolves under the data root and empty = the default;
/// an unchanged value keeps its stored (possibly relative) form; bad values are refused
/// without touching the config.
#[test]
fn folder_fields_parse_default_and_validate() {
    let dl = std::env::temp_dir().join("bop-folders").join("data");
    let mut c = with_model();
    c.download_dir = Some(dl.clone());
    apply_config_form(&mut c, &form(&[("models_dir", "my-models")])).unwrap();
    assert_eq!(c.models_dir, dl.join("my-models"));

    // Empty = the default.
    apply_config_form(&mut c, &form(&[("models_dir", " ")])).unwrap();
    assert_eq!(c.models_dir, Config::default().models_dir);

    // The page posts the shown value back: a relative stored value stays as it is.
    let mut c = with_model();
    c.models_dir = "models".into();
    c.normalize();
    let before = c.clone();
    apply_config_form(&mut c, &form(&[("models_dir", "models")])).unwrap();
    assert_eq!(c, before);

    for (value, needle) in [
        ("/usr/share/models", "system directory"),
        ("../models", "'..'"),
        ("\\\\nas\\share", "UNC"),
        ("C:models", "drive-relative"),
    ] {
        let mut c = with_model();
        let e = format!(
            "{:#}",
            apply_config_form(&mut c, &form(&[("models_dir", value)])).unwrap_err()
        );
        assert!(
            e.contains("models_dir") && e.contains(needle),
            "{value}: {e}"
        );
        assert_eq!(c, with_model());
    }
}

/// S2: these three decide which shared libraries the service loads, so no form may change
/// them, in any spelling; the value the page shows still passes.
#[test]
fn library_path_settings_cannot_change_through_a_form() {
    for key in LIBRARY_PATH_SETTINGS {
        for value in ["/srv/evil", "evil", "\\\\nas\\share"] {
            let mut c = with_model();
            let before = c.clone();
            let e = format!(
                "{:#}",
                apply_config_form(&mut c, &form(&[(key, value)])).unwrap_err()
            );
            assert!(e.starts_with(&format!("{key}: ")), "{e}");
            assert!(e.contains("config file") && e.contains("restart"), "{e}");
            assert_eq!(c, before);
        }
        // Clearing a set value is a change too.
        let mut c = with_model();
        c.download_dir = Some("/srv/a".into());
        c.onnxruntime_dir = Some("rt/ort".into());
        c.openvino_dir = Some("ov".into());
        let before = c.clone();
        assert!(apply_config_form(&mut c, &form(&[(key, "")])).is_err());
        assert_eq!(c, before);
    }
    // Unchanged values pass and keep their stored form, set or not.
    let mut c = with_model();
    c.normalize();
    let before = c.clone();
    let empty = form(&[
        ("download_dir", ""),
        ("onnxruntime_dir", " "),
        ("openvino_dir", ""),
    ]);
    apply_config_form(&mut c, &empty).unwrap();
    assert_eq!(c, before);
    c.download_dir = Some("/srv/a".into());
    c.onnxruntime_dir = Some("rt/ort".into());
    c.openvino_dir = Some("ov".into());
    let before = c.clone();
    let same = form(&[
        ("download_dir", "/srv/a"),
        ("onnxruntime_dir", "rt/ort"),
        ("openvino_dir", "ov"),
    ]);
    apply_config_form(&mut c, &same).unwrap();
    assert_eq!(c, before);
    // The page no longer offers them, so a redisplayed form cannot show a refused value.
    for key in LIBRARY_PATH_SETTINGS {
        assert!(!FORM_FIELDS.contains(&key), "{key}");
    }
}

/// `allowed_networks` decides who reaches the server at all: no form may change it, a form
/// that shows the current list (in any order or spelling) passes, and every other form keeps
/// it.
#[test]
fn allowed_networks_cannot_change_through_a_form() {
    let mut c = with_model();
    c.allowed_networks = vec!["100.64.0.0/10".into(), "fd7a:115c:a1e0::/48".into()];
    c.normalize();
    let before = c.clone();
    for value in [
        "0.0.0.0/1",
        "",
        "100.64.0.0/10",
        "100.64.0.0/10, 8.8.8.0/24",
        "nope",
    ] {
        let mut c = before.clone();
        let e = format!(
            "{:#}",
            apply_config_form(&mut c, &form(&[("allowed_networks", value)])).unwrap_err()
        );
        assert!(
            e.starts_with("allowed_networks: not changed"),
            "{value}: {e}"
        );
        assert!(e.contains("config file"), "{e}");
        assert_eq!(c, before);
    }
    for same in [
        "100.64.0.0/10, fd7a:115c:a1e0::/48",
        " fd7a:115c:a1e0::/48\n100.64.0.9/10 ",
    ] {
        let mut c = before.clone();
        apply_config_form(&mut c, &form(&[("allowed_networks", same)])).unwrap();
        assert_eq!(c, before, "{same}");
    }
    let mut c = before.clone();
    apply_config_form(
        &mut c,
        &form(&[("port", "4000"), ("allowed_hosts", "nas.local")]),
    )
    .unwrap();
    assert_eq!(c.allowed_networks, before.allowed_networks);
    for key in FILE_ONLY_SETTINGS {
        assert!(!FORM_FIELDS.contains(&key), "{key}");
    }
}

/// `detection_clients` decides who may call the detection API: no form may set or change it,
/// a form showing the current value passes, every other form keeps it.
#[test]
fn detection_clients_cannot_change_through_a_form() {
    let mut c = with_model();
    for value in ["lan", "[\"10.0.0.0/8\"]", "\"lan\""] {
        let mut c2 = c.clone();
        let e = apply_config_form(&mut c2, &form(&[("detection_clients", value)]))
            .unwrap_err()
            .to_string();
        assert!(e.starts_with("detection_clients: not changed"), "{e}");
        assert_eq!(c2, c);
    }
    apply_config_form(&mut c, &form(&[("detection_clients", "")])).unwrap();
    c.detection_clients = Some(crate::config::DetectionClients::List(vec![
        "this machine".into(),
        "192.168.1.20/32".into(),
    ]));
    let before = c.clone();
    let shown = detection_clients_shown(&c);
    assert_eq!(shown, "[\"this machine\",\"192.168.1.20/32\"]");
    apply_config_form(&mut c, &form(&[("detection_clients", &shown)])).unwrap();
    apply_config_form(&mut c, &form(&[("port", "4000")])).unwrap();
    assert_eq!(c.detection_clients, before.detection_clients);
    assert!(apply_config_form(&mut c, &form(&[("detection_clients", "")])).is_err());
    assert!(!FORM_FIELDS.contains(&"detection_clients"));
}

/// The TLS files are the HTTPS identity: no form may set, change or clear them; a form that
/// shows the current value passes, and every other form keeps them.
#[test]
fn tls_files_cannot_change_through_a_form() {
    let mut unset = with_model();
    for (key, value) in [
        ("tls_cert_path", "/elsewhere/cert.pem"),
        ("tls_key_path", "/elsewhere/key.pem"),
    ] {
        let mut c = unset.clone();
        let e = apply_config_form(&mut c, &form(&[(key, value)]))
            .unwrap_err()
            .to_string();
        assert!(e.starts_with(&format!("{key}: not changed")), "{e}");
        assert!(e.contains("config file"), "{e}");
        assert_eq!(c, unset);
    }
    apply_config_form(&mut unset, &form(&[("tls_cert_path", " ")])).unwrap();
    assert_eq!(unset.tls_cert_path, None);

    let mut c = with_model();
    c.tls_cert_path = Some(PathBuf::from("certs").join("prism.pem"));
    c.tls_key_path = Some(PathBuf::from("certs").join("prism.key"));
    c.normalize();
    let before = c.clone();
    let shown = |p: &Option<PathBuf>| p.as_ref().unwrap().display().to_string();
    let same = form(&[
        ("tls_cert_path", &shown(&before.tls_cert_path)),
        ("tls_key_path", &shown(&before.tls_key_path)),
    ]);
    apply_config_form(&mut c, &same).unwrap();
    assert_eq!(c, before);
    for clear in ["tls_cert_path", "tls_key_path"] {
        let mut c = before.clone();
        assert!(apply_config_form(&mut c, &form(&[(clear, "")])).is_err());
        assert_eq!(c, before);
    }
    apply_config_form(&mut c, &form(&[("port", "4000")])).unwrap();
    assert_eq!(
        (&c.tls_cert_path, &c.tls_key_path),
        (&before.tls_cert_path, &before.tls_key_path)
    );
    for key in FILE_ONLY_SETTINGS {
        assert!(!FORM_FIELDS.contains(&key), "{key}");
    }
}

/// `https_port` is a form field like `port`, refused when it equals `port`.
#[test]
fn https_port_field() {
    let mut c = with_model();
    apply_config_form(&mut c, &form(&[("https_port", "8443")])).unwrap();
    assert_eq!(c.https_port, 8443);
    let before = c.clone();
    for (value, what) in [
        ("0", "https_port"),
        ("70000", "https_port"),
        ("x", "https_port"),
        ("32168", "also `port`"),
    ] {
        let e = apply_config_form(&mut c, &form(&[("https_port", value)]))
            .unwrap_err()
            .to_string();
        assert!(e.contains(what), "{value}: {e}");
        assert_eq!(c, before);
    }
    // Swapping both in one post is fine.
    apply_config_form(&mut c, &form(&[("port", "8443"), ("https_port", "32168")])).unwrap();
    assert_eq!((c.port, c.https_port), (8443, 32168));
}

#[test]
fn allowed_hosts_field() {
    let mut c = with_model();
    let f = form(&[(
        "allowed_hosts",
        " NAS.local, prism.example.com.\nnas.local ",
    )]);
    apply_config_form(&mut c, &f).unwrap();
    assert_eq!(c.allowed_hosts, vec!["nas.local", "prism.example.com"]);
    // A post of other fields keeps it; an empty field clears it.
    apply_config_form(&mut c, &form(&[("port", "4000")])).unwrap();
    assert_eq!(c.allowed_hosts.len(), 2);
    // A refused value leaves the config as it was.
    for bad in [
        "http://nas.local",
        "nas.local:32168",
        "nas.local/x",
        "*.local",
    ] {
        let before = c.clone();
        let e = apply_config_form(&mut c, &form(&[("allowed_hosts", bad)])).unwrap_err();
        assert!(format!("{e:#}").contains("allowed_hosts"), "{bad}: {e:#}");
        assert_eq!(c, before);
    }
    apply_config_form(&mut c, &form(&[("allowed_hosts", "  ")])).unwrap();
    assert!(c.allowed_hosts.is_empty());
}

#[test]
fn new_model_paths_lists_only_new_or_changed_files() {
    let before = Config {
        models: vec![
            ModelConfig {
                path: "/far/away/a.onnx".into(),
                classes: Some("/far/away/a.yaml".into()),
                ..Default::default()
            },
            ModelConfig {
                path: "models/b.onnx".into(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    // Unchanged (also with other fields edited, or reordered): nothing to check.
    let mut after = before.clone();
    after.models[0].lazy = true;
    after.models.swap(0, 1);
    assert!(new_model_paths(&before, &after).is_empty());
    // A changed path, a new classes file and a new entry are listed.
    after.models[0].path = "/elsewhere/b.onnx".into();
    after.models[1].classes = Some("/far/away/other.yaml".into());
    after.models.push(ModelConfig {
        name: Some("c".into()),
        path: "/x/c.onnx".into(),
        ..Default::default()
    });
    let got: Vec<(String, &str, PathBuf)> = new_model_paths(&before, &after)
        .into_iter()
        .map(|n| (n.model, n.field, n.path))
        .collect();
    assert_eq!(
        got,
        vec![
            (
                after.models[0].effective_name(),
                "path",
                "/elsewhere/b.onnx".into()
            ),
            (
                after.models[1].effective_name(),
                "classes",
                "/far/away/other.yaml".into()
            ),
            ("c".to_string(), "path", "/x/c.onnx".into()),
        ]
    );
}

/// A file saved first as a `path` is still new as `classes`, and the other way round; within
/// one field a value may move between entries.
#[test]
fn class_file_known_as_a_path_is_still_new() {
    let entry = |path: &str, classes: Option<&str>| ModelConfig {
        path: path.into(),
        classes: classes.map(Into::into),
        ..Default::default()
    };
    let config = |models| Config {
        models,
        ..Default::default()
    };
    let before = config(vec![
        entry("notes.txt", None),
        entry("a.onnx", Some("a.yaml")),
        entry("b.onnx", None),
    ]);
    let after = config(vec![
        entry("a.onnx", Some("notes.txt")),
        entry("b.onnx", Some("a.yaml")),
        entry("a.yaml", None),
    ]);
    let got: Vec<(&str, PathBuf)> = new_model_paths(&before, &after)
        .into_iter()
        .map(|n| (n.field, n.path))
        .collect();
    assert_eq!(
        got,
        [
            ("classes", PathBuf::from("notes.txt")),
            ("path", PathBuf::from("a.yaml"))
        ]
    );
}
