//! Tests of the names in the config file that are no setting ([`super`]): every section is looked
//! through, no real setting is named, and what is said holds no value.

use super::*;

/// Something that must not be shown: the value under a misspelled name.
const SECRET: &str = "hunter2";

/// Settings with names of the user's own.
const OWN_NAMES: [&str; 5] = [
    "label_thresholds",
    "night_label_thresholds",
    "device_thresholds",
    "aliases",
    "synonyms",
];
/// Settings that are read from an old file and never written.
const RETIRED: [&str; 2] = ["allow_remote_admin", "log_timezone"];

const RULES: &str = r#"
    "night_confidence_threshold": 0.6, "label_thresholds": {"car": 0.7},
    "night_label_thresholds": {"person": 0.65}, "person_aspect": [0.2, 0.9],
    "min_box_area_frac": 0.001, "preprocess": "clahe", "night_preprocess": "grayscale",
    "suppress_overlaps": [{"drop": "person", "if_overlaps": "car", "iou": 0.4, "night_only": true}],
    "static_suppression": {"enabled": true},
    "verify": {"model": "v", "aliases": {"vehicle": "car"}},
    "performance_hint": "latency""#;

const MODEL_ENTRY: &str = r#"{@RULES@,
    "name": "m", "path": "models/m.onnx", "classes": "m.yaml", "device": "openvino:cpu",
    "confidence_threshold": 0.4, "device_thresholds": {"openvino:cpu": 0.3},
    "object_filter": ["car"], "gpu_precision": "f16", "inflight": 2, "night_model": "n",
    "night_threshold": 0.3}"#;

const FULL: &str = r#"{@RULES@,
    "tls_cert_path": "c.pem", "tls_key_path": "k.pem", "allowed_hosts": ["nas.local"],
    "allowed_networks": ["100.64.0.0/10"], "detection_clients": "lan", "openvino_dir": "o",
    "onnxruntime_dir": "r", "object_filter": ["car"], "log_path": "l", "save_image_path": "s",
    "ort_gpu_mem_limit_mb": 2048, "download_dir": "d", "default_model": "m",
    "previous_default": {"default_model": "m", "changed": ["device"], "settings": @MODEL@},
    "models": [@MODEL@],
    "benchmark": {"datasets": [{"dir": "x", "gt": "y", "name": "z"}], "devices": ["openvino:cpu"],
        "models": ["m"], "reference_model": "m", "goal": {"classes": ["car"], "speed_budget_ms": 50}},
    "collect": {"dir": "x", "review_dir": "y", "hidden_classes": ["dog"],
        "size_floor": {"px": 10, "input": 384},
        "buckets": {"positive": @BUCKET@, "empty": @BUCKET@, "suppressed": @BUCKET@,
            "verify_rejected": @BUCKET@, "verify_kept": @BUCKET@, "near_threshold": @BUCKET@,
            "disagreement": @BUCKET@}},
    "training": {"dir": "x", "datasets": ["y"], "epochs": 30, "patience": 5, "lr": 0.001,
        "lr_schedule": "cosine", "lr_min_factor": 0.1, "select_metric": "map",
        "synonyms": {"car": ["automobile"]}, "metric_columns": ["map"],
        "balance": {"axes": ["class"], "cap_dominant": 3}, "workers": 2,
        "benchmark_devices": ["openvino:cpu"], "static_cap": 7, "ignore": "drop-frame"}}"#;

/// A config with every setting, as a save writes it.
fn full() -> Value {
    let text = FULL
        .replace("@MODEL@", MODEL_ENTRY)
        .replace("@RULES@", RULES)
        .replace("@BUCKET@", r#"{"margin": 0.1, "night_interval": 60}"#);
    let config: Config = serde_json::from_str(&text).unwrap();
    serde_json::from_str(&config.saved_text().unwrap()).unwrap()
}

fn in_config(text: &str) -> Option<UnknownKeys> {
    serde_json::from_str::<Config>(text).expect("the file is used");
    unknown_keys(text)
}

fn holds_object(v: &Value) -> bool {
    match v {
        Value::Object(_) => true,
        Value::Array(items) => items.iter().any(holds_object),
        _ => false,
    }
}

fn check(v: &Value, section: &Section, at: &str) {
    if let Value::Array(items) = v {
        return items.iter().for_each(|item| check(item, section, at));
    }
    let settings = v.as_object().unwrap_or_else(|| panic!("{at} is a section"));
    let keys = (section.keys)();
    assert!(
        !keys.is_empty(),
        "{at}: serde gives no list of its settings"
    );
    for (inner, _) in section.inner {
        assert!(keys.contains(inner), "{at}.{inner} is no setting");
    }
    for key in keys.iter().filter(|k| !RETIRED.contains(k)) {
        let at = format!("{at}.{key}");
        let value = match settings.get(*key) {
            None | Some(Value::Null) => panic!("{at} is not set in `FULL`"),
            Some(Value::Array(items)) if items.is_empty() => panic!("{at} is empty in `FULL`"),
            Some(value) => value,
        };
        match section.inner.iter().find(|(k, _)| k == key) {
            Some((_, inner)) => check(value, inner, &at),
            None => assert!(
                OWN_NAMES.contains(key) || !holds_object(value),
                "{at} holds settings: name it in the `inner` of its section, or, with names of the \
                 user's own, in `OWN_NAMES`"
            ),
        }
    }
}

/// The table is complete: a new setting, and a new section, has to be in `FULL` and is then either
/// looked through or listed as one with names of the user's own.
#[test]
fn every_section_of_the_config_is_looked_through() {
    let full = full();
    check(&full, &CONFIG, "config");
    assert_eq!(
        in_config(&full.to_string()),
        None,
        "a real setting is known"
    );
}

#[test]
fn a_correct_file_has_no_unknown_names() {
    for text in [
        "{}",
        Config::default().saved_text().unwrap().as_str(),
        include_str!("../../../tests/data/0.2.0/config.json"),
        include_str!("../../../deploy/docker-config.json"),
        r#"{"allow_remote_admin": true, "log_timezone": "utc", "benchmark": {"datasets": ["sample"]}}"#,
        r##"{"_comment": 1, "//": "x", "$schema": "y", "#": 2, "collect": {"_note": {"a": 1}}}"##,
        r#"{"verify": null, "label_thresholds": {"trash panda": 0.5}}"#,
    ] {
        assert_eq!(in_config(text), None, "{text}");
    }
    assert_eq!(unknown_keys("{ not json"), None);
    // The parse of the config skips a value it does not need; this check cannot read it. The file is
    // used, and nothing is said.
    assert_eq!(in_config(r#"{"port": 4000, "later": 1e999}"#), None);
}

/// Aliases and new names are known, the name of the field in Rust is not.
#[test]
fn serdes_list_has_aliases_and_new_names() {
    #[derive(Deserialize)]
    #[allow(dead_code)]
    struct Renamed {
        #[serde(alias = "old")]
        now: u8,
        #[serde(rename = "written")]
        in_rust: u8,
    }
    let mut keys = serde_fields(Renamed::deserialize).to_vec();
    keys.sort_unstable();
    assert_eq!(keys, ["now", "old", "written"]);
}

#[test]
fn a_misspelled_name_is_named_with_its_place_in_every_section() {
    let full = full();
    for (pointer, at) in [
        ("", ""),
        ("/models/0", "models[0]."),
        ("/models/0/verify", "models[0].verify."),
        (
            "/models/0/static_suppression",
            "models[0].static_suppression.",
        ),
        (
            "/models/0/suppress_overlaps/0",
            "models[0].suppress_overlaps[0].",
        ),
        ("/previous_default", "previous_default."),
        ("/previous_default/settings", "previous_default.settings."),
        ("/verify", "verify."),
        ("/static_suppression", "static_suppression."),
        ("/suppress_overlaps/0", "suppress_overlaps[0]."),
        ("/benchmark", "benchmark."),
        ("/benchmark/datasets/0", "benchmark.datasets[0]."),
        ("/benchmark/weights", "benchmark.weights."),
        ("/benchmark/goal", "benchmark.goal."),
        ("/benchmark/burst", "benchmark.burst."),
        ("/collect", "collect."),
        ("/collect/buckets", "collect.buckets."),
        ("/collect/buckets/empty", "collect.buckets.empty."),
        ("/collect/size_floor", "collect.size_floor."),
        ("/training", "training."),
        ("/training/balance", "training.balance."),
    ] {
        let mut file = full.clone();
        let section = file.pointer_mut(pointer).unwrap().as_object_mut();
        section
            .unwrap()
            .insert("later_setting".into(), SECRET.into());
        let found = in_config(&file.to_string()).unwrap_or_else(|| panic!("{pointer}"));
        assert_eq!(found.names, [(format!("\"{at}later_setting\""), None)]);
    }
}

#[test]
fn the_words_name_the_setting_and_never_its_value() {
    let path = Path::new("/etc/prism.json");
    let one = in_config(r#"{"confidence_treshold": "hunter2"}"#).unwrap();
    assert_eq!(
        one.line(),
        "The config file has a setting that this version does not know: \"confidence_treshold\". It \
         is ignored."
    );
    let meant = "\"confidence_treshold\" (did you mean \"confidence_threshold\"?)";
    assert!(one.details(path)[0].contains(meant));
    assert!(one.log_line(path).contains(meant));
    let two = in_config(r#"{"collect": {"enable": "hunter2"}, "zzz": {"hunter2": 1}}"#).unwrap();
    assert_eq!(
        two.line(),
        "The config file has 2 settings that this version does not know: \"collect.enable\" and \
         \"zzz\". They are ignored."
    );
    let editor = unknown_model_keys(r#"[{"path": "a"}, {"treshold": "hunter2"}]"#).unwrap();
    assert_eq!(
        editor.left_out(),
        "\"models[1].treshold\" is not a setting this version knows and was left out."
    );
    for found in [one, two, editor] {
        let mut said = found.details(path);
        said.extend([found.line(), found.left_out(), found.log_line(path)]);
        assert!(!said.concat().contains(SECRET), "{said:?}");
    }
}

/// A name is text from anywhere: it cannot break the line it is shown in, hide or fill the page.
#[test]
fn names_are_cut_escaped_and_counted() {
    let mut file = serde_json::Map::new();
    file.insert(
        "a\n2026-01-01 ERROR \u{1b}[31m\u{202e}\". <b>".into(),
        1.into(),
    );
    file.insert("b".repeat(1_000_000), 1.into());
    for i in 0..500 {
        file.insert(format!("c{i}"), 1.into());
    }
    let found = in_config(&Value::Object(file).to_string()).unwrap();
    assert_eq!((found.names.len(), found.more), (SHOWN, 492));
    assert_eq!(
        found.names[0].0,
        r#""a\n2026-01-01 ERROR \u{1b}[31m\u{202e}\". <b>""#
    );
    assert_eq!(found.names[1].0, format!("\"{}...\"", "b".repeat(NAME_MAX)));
    let line = found.line();
    assert!(line.contains("has 502 settings"), "{line}");
    assert!(line.contains(" and 492 more. They"), "{line}");
    assert!(
        line.len() < 1000 && !line.contains(char::is_control),
        "{line}"
    );
}

#[test]
fn the_setting_most_like_it_is_offered() {
    let known = &[
        "port",
        "https_port",
        "iou",
        "gt",
        "enabled",
        "confidence_threshold",
    ];
    for (typed, meant) in [
        ("prot", Some("port")),
        ("Port", Some("port")),
        ("ports", Some("port")),
        ("enable", Some("enabled")),
        ("confidenceThreshold", Some("confidence_threshold")),
        ("confidence_tresholt", Some("confidence_threshold")),
        // Too far, or too short to say.
        ("confidence", None),
        ("xy", None),
        ("", None),
    ] {
        assert_eq!(nearest(typed, known), meant, "{typed}");
    }
}

/// The start reads the config before logging is set up: the line is kept for the log then (it was
/// lost, and counted as said). Said once for as long as the file has the names, and again when they
/// come back.
#[test]
fn unknown_names_reach_the_log_of_a_start_once() {
    if !crate::test_dirs::in_own_process(
        "config::unknown::tests::unknown_names_reach_the_log_of_a_start_once",
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("unknown");
    let path = dir.join("config.json");
    let odd = r#"{"models": [{"path": "models/a.onnx"}], "collect": {"enable": "hunter2"}}"#;
    let kept = || {
        let lines = crate::logbuf::take_early();
        assert!(lines.iter().all(|(l, _)| *l == tracing::Level::WARN));
        lines.into_iter().map(|(_, m)| m).collect::<Vec<_>>()
    };
    std::fs::write(&path, odd).unwrap();
    let config = Config::load(&path).unwrap();
    let said = kept();
    assert_eq!(said.len(), 1, "{said:?}");
    let meant = "\"collect.enable\" (did you mean \"enabled\"?)";
    assert!(
        said[0].contains(meant) && !said[0].contains(SECRET),
        "{said:?}"
    );
    // The store reads the file again right after, a restart of the server too.
    let store = crate::config_store::ConfigStore::new(config, path.clone());
    Config::load(&path).unwrap();
    assert_eq!(kept(), [""; 0]);
    // A save takes the name out; typed again, it is said again.
    store
        .update("test", |c| {
            c.port = 4000;
            Ok(())
        })
        .unwrap();
    assert_eq!(kept(), [""; 0]);
    std::fs::write(&path, odd).unwrap();
    store.check_disk();
    store.check_disk();
    assert_eq!(kept(), said);
}
