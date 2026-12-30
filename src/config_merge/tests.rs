//! Tests of the field view of the config ([`super`]): the keys, what applies live, by a reload or a
//! restart, and that `docs/reference/config.md` says the same.

use super::*;

fn cfg() -> Config {
    let mut c = Config {
        models: ["IPcam-general", "yolo26s"]
            .iter()
            .map(|n| ModelConfig {
                name: Some(n.to_string()),
                path: format!("models/{n}.onnx").into(),
                ..Default::default()
            })
            .collect(),
        default_model: Some("IPcam-general".into()),
        ..Default::default()
    };
    c.normalize();
    c
}

#[test]
fn keys_round_trip() {
    assert_eq!(parse_key("port"), Key::Global("port"));
    assert_eq!(parse_key("benchmark.warmup"), Key::Bench("warmup"));
    assert_eq!(parse_key("model::a.b:c"), Key::Presence("a.b:c"));
    assert_eq!(
        parse_key("model:device:a.b:c"),
        Key::Model {
            field: "device",
            name: "a.b:c"
        }
    );
    assert_eq!(
        model_key("device", "IPcam-general.onnx"),
        "model:device:ipcam-general"
    );
}

#[test]
fn thresholds_flatten_as_two_decimals() {
    let mut c = cfg();
    c.models[0].confidence_threshold = Some(0.35);
    c.confidence_threshold = 0.4;
    let f = flatten_all(&c);
    assert_eq!(
        f["model:confidence_threshold:ipcam-general"].to_string(),
        "0.35"
    );
    assert_eq!(f["confidence_threshold"].to_string(), "0.4");
    assert_eq!(f["nms_iou"].to_string(), "0.5");
}

#[test]
fn change_summaries() {
    let a = cfg();
    let mut b = a.clone();
    b.models[0].device = Some("openvino:cpu".into());
    b.models[0].confidence_threshold = Some(0.35);
    b.port = 4000;
    let (changes, summary) = describe_changes(&a, &b);
    assert_eq!(changes.len(), 3);
    assert_eq!(
        summary,
        "IPcam-general device \u{2192} openvino:cpu, threshold \u{2192} 0.35; Port \u{2192} 4000"
    );
    b.models.push(ModelConfig {
        name: Some("x".into()),
        path: "x.onnx".into(),
        ..Default::default()
    });
    let (_, summary) = describe_changes(&a, &b);
    assert!(summary.contains("x added"), "{summary}");
}

/// QA-207: clearing the global `default_model` reads "first enabled" (the model that then
/// serves `/v1/vision/detection`), not "(none)"; setting it names the model.
#[test]
fn clearing_the_default_model_reads_first_enabled() {
    let a = cfg();
    assert!(a.default_model.is_some());
    let mut b = a.clone();
    b.default_model = None;
    let (changes, summary) = describe_changes(&a, &b);
    assert_eq!(changes.len(), 1, "{changes:?}");
    assert_eq!(summary, "Default model \u{2192} first enabled");
    let (_, summary) = describe_changes(&b, &a);
    assert_eq!(summary, "Default model \u{2192} IPcam-general");
    assert_eq!(applied_live(&changes), ["Default model"]);
}

#[test]
fn applied_live_lists_live_fields_only() {
    let a = cfg();
    let mut b = a.clone();
    b.models[0].confidence_threshold = Some(0.35);
    b.models[1].object_filter = Some(vec!["person".into()]);
    b.models[1].lazy = true;
    b.nms_iou = 0.6;
    b.request_timeout_secs = 5;
    b.port = 4000;
    b.default_model = Some("yolo26s".into());
    b.benchmark.warmup = 9;
    let (changes, _) = describe_changes(&a, &b);
    let live = applied_live(&changes);
    for l in [
        "IPcam-general \u{b7} threshold",
        "yolo26s \u{b7} object filter",
        "NMS IoU",
        "Request timeout",
        "Default model",
    ] {
        assert!(live.contains(&l.to_string()), "{l}: {live:?}");
    }
    assert_eq!(live.len(), 5, "{live:?}");
}

/// A failed restart takes back what may have made it fail, and nothing else.
#[test]
fn a_failed_restart_keeps_what_only_the_next_process_applies() {
    let running = Config {
        request_timeout_secs: 7,
        openvino_dir: Some("good".into()),
        log_path: Some("old.log".into()),
        ..Default::default()
    };
    let mut saved = Config {
        openvino_dir: Some("mistyped".into()),
        onnxruntime_dir: Some("mistyped".into()),
        log_path: None,
        port: 4321,
        https_port: 4322,
        intra_threads: 3,
        ..running.clone()
    };
    saved.request_timeout_secs = 8;
    let want = Config {
        log_path: None,
        port: 4321,
        https_port: 4322,
        ..running.clone()
    };
    assert_eq!(restart_fallback(&running, &running, &saved), want);
}

/// A setting that needs no restart and was saved right before one that fails, not applied yet,
/// stays. The rest of that config may be why the restart fails.
#[test]
fn a_failed_restart_keeps_the_log_level_just_saved_and_no_unapplied_edit() {
    let running = cfg();
    let mut live = running.clone();
    live.log_level = crate::config::LogLevel::Debug;
    live.device = "openvino:cpu".into();
    live.models[0].enabled = !live.models[0].enabled;
    live.default_model = Some("only-in-the-edit".into());
    live.verify = Some(crate::verify::VerifyConfig {
        enabled: true,
        model: "only-in-the-edit".into(),
        ..Default::default()
    });
    let want = Config {
        log_level: live.log_level,
        ..running.clone()
    };
    assert_eq!(restart_fallback(&running, &live, &live), want);
}

#[test]
fn overlay_keeps_runtime_level_globals() {
    let running = cfg();
    let mut current = running.clone();
    current.port = 4000;
    current.device = "openvino:cpu".into();
    current.force_cpu = true;
    current.worker_queue_size = 3;
    current.confidence_threshold = 0.3;
    current.request_timeout_secs = 7;
    current.default_model = Some("yolo26s".into());
    current.models[1].lazy = true;
    current.benchmark.warmup = 9;
    let o = runtime_overlay(&running, &current);
    assert_eq!(
        (o.port, o.device.as_str(), o.force_cpu, o.worker_queue_size),
        (running.port, running.device.as_str(), false, 0)
    );
    assert_eq!(o.confidence_threshold, 0.3);
    assert_eq!(o.request_timeout_secs, 7);
    assert_eq!(o.default_model.as_deref(), Some("yolo26s"));
    assert!(o.models[1].lazy);
    assert_eq!(o.benchmark.warmup, 9);
    // What stays pending is exactly the runtime-level part (the global device also shows
    // on each model it moves).
    let p = pending(&o, &current);
    assert_eq!(p.global.len(), 3, "{p:?}");
    assert_eq!(p.process.len(), 1, "{p:?}");
    assert_eq!(p.for_model("yolo26s"), ["device: auto \u{2192} CPU"]);
}

#[test]
fn reloads_for_structural_model_changes_only() {
    let running = cfg();
    let mut next = running.clone();
    assert!(model_reloads(&running, &next).is_empty());
    // Live fields: no reload.
    next.models[0].confidence_threshold = Some(0.35);
    next.models[0].object_filter = Some(vec!["car".into()]);
    assert!(model_reloads(&running, &next).is_empty());
    // Device, lazy, a new model, a disabled one.
    next.models[0].device = Some("openvino:cpu".into());
    next.models[1].enabled = false;
    next.models.push(ModelConfig {
        name: Some("extra".into()),
        path: "models/extra.onnx".into(),
        ..Default::default()
    });
    next.models.push(ModelConfig {
        name: Some("off".into()),
        path: "models/off.onnx".into(),
        enabled: false,
        ..Default::default()
    });
    assert_eq!(
        model_reloads(&running, &next),
        ["IPcam-general", "yolo26s", "extra"]
    );
    // Removed from the config.
    let mut gone = running.clone();
    gone.models.remove(1);
    assert_eq!(model_reloads(&running, &gone), ["yolo26s"]);
    // A model whose reload did not happen keeps its running entry.
    keep_model_from(&mut next, &running, "extra");
    keep_model_from(&mut next, &running, "IPcam-general");
    assert_eq!(model_reloads(&running, &next), ["yolo26s"]);
    let mut back = gone.clone();
    keep_model_from(&mut back, &running, "yolo26s");
    assert!(model_reloads(&running, &back).is_empty());
}

#[test]
fn performance_hint_reloads_like_the_device() {
    use crate::profile::PerformanceHint::{Latency, Throughput};
    let running = cfg();
    // A model's own hint: that model reloads, the other does not.
    let mut next = running.clone();
    next.models[1].performance_hint = Some(Throughput);
    assert_eq!(model_reloads(&running, &next), ["yolo26s"]);
    assert!(
        !applied_live(&describe_changes(&running, &next).0)
            .iter()
            .any(|l| l.contains("hint"))
    );
    let p = pending(&running, &next);
    assert_eq!(
        p.for_model("yolo26s"),
        ["performance hint: profile default \u{2192} throughput"]
    );
    assert!(p.for_model("IPcam-general").is_empty() && p.global.is_empty());
    // The global hint is runtime-level (a restart), shown on every model it moves; a model
    // with its own value is not moved.
    assert!(!live_global("performance_hint"));
    let mut global = next.clone();
    global.performance_hint = Some(Latency);
    let p = pending(&next, &global);
    assert_eq!(p.global.len(), 1, "{p:?}");
    assert!(
        p.global[0].starts_with("OpenVINO GPU performance hint"),
        "{p:?}"
    );
    assert_eq!(
        p.for_model("IPcam-general"),
        ["performance hint: profile default \u{2192} latency"]
    );
    assert!(p.for_model("yolo26s").is_empty(), "{p:?}");
    // Through the runtime overlay the running global stays until the restart (also when
    // only the new config writes the key), and so does any other key written only while set.
    let overlay = runtime_overlay(&next, &global);
    assert_eq!(overlay.performance_hint, None);
    let mut capped = global.clone();
    capped.ort_gpu_mem_limit_mb = Some(2048);
    assert_eq!(runtime_overlay(&next, &capped).ort_gpu_mem_limit_mb, None);
    assert_eq!(
        runtime_overlay(&global, &next).performance_hint,
        Some(Latency),
        "unset in the new config: the running value stays"
    );
    assert!(model_reloads(&next, &overlay).is_empty());
    // Same effective hint written explicitly: still a field change, so a reload.
    let mut same = global.clone();
    same.models[0].performance_hint = Some(Latency);
    assert_eq!(model_reloads(&global, &same), ["IPcam-general"]);
}

#[test]
fn device_thresholds_apply_live() {
    let running = cfg();
    let mut next = running.clone();
    next.models[0].device_thresholds =
        BTreeMap::from([("ort:coreml".into(), 0.3), ("openvino:cpu".into(), 0.34)]);
    next.normalize();
    // No reload, nothing pending, listed as applied live.
    assert!(model_reloads(&running, &next).is_empty());
    assert!(!pending(&running, &next).restart_needed());
    let (changes, summary) = describe_changes(&running, &next);
    assert_eq!(changes.len(), 1, "{changes:?}");
    assert_eq!(
        changes[0].label,
        "IPcam-general \u{b7} confidence per device"
    );
    assert_eq!(changes[0].from, "none");
    assert_eq!(changes[0].to, "openvino:cpu 0.34, ort:coreml 0.3");
    assert_eq!(
        summary,
        "IPcam-general confidence per device \u{2192} openvino:cpu 0.34, ort:coreml 0.3"
    );
    assert_eq!(
        applied_live(&changes),
        ["IPcam-general \u{b7} confidence per device"]
    );
    // Removing every profile is live too.
    assert!(model_reloads(&next, &running).is_empty());
    assert!(!pending(&next, &running).restart_needed());
    let (changes, _) = describe_changes(&next, &running);
    assert_eq!(changes[0].to, "none");
}

/// A runtime folder waits for the next process only while this one is tied to the old folder.
#[test]
fn a_runtime_folder_needs_a_process_restart_only_while_tied() {
    let running = cfg();
    let edited = Config {
        openvino_dir: Some("ov".into()),
        onnxruntime_dir: Some("ort".into()),
        ..running.clone()
    };
    let folders = ["openvino_dir", "onnxruntime_dir"];
    for tied in [&[][..], &folders[..1], &folders[1..], &folders[..]] {
        let p = pending_when(&running, &edited, |k| tied.contains(&k));
        assert_eq!(p.process.len(), tied.len(), "{tied:?}: {p:?}");
        assert_eq!(p.global.len(), 2 - tied.len(), "{tied:?}: {p:?}");
        assert!(p.process.iter().all(|t| t.contains("process restart")));
        assert!(p.global.iter().all(|t| !t.contains("process restart")));
    }
    // Nothing else asks.
    let port = Config {
        port: 4000,
        ..running.clone()
    };
    let p = pending_when(&running, &port, |k| panic!("{k}"));
    assert_eq!(p.process.len(), 1);
}

type Edit = Box<dyn Fn(&mut Config)>;

/// Phase 3 classification: live globals and per-model live fields are never pending;
/// every runtime-level global is, one reason each.
#[test]
fn pending_lists_only_runtime_level_fields() {
    let running = cfg();
    let live: Vec<Edit> = vec![
        Box::new(|c| c.confidence_threshold = 0.3),
        Box::new(|c| c.nms_iou = 0.6),
        Box::new(|c| c.object_filter = vec!["person".into()]),
        Box::new(|c| c.save_image_path = Some("shots".into())),
        Box::new(|c| c.save_ref_image = true),
        Box::new(|c| c.save_image_max_age_days = 7),
        Box::new(|c| c.save_image_max_mb = 100),
        Box::new(|c| c.request_timeout_secs = 3),
        Box::new(|c| c.log_level = crate::config::LogLevel::Trace),
        Box::new(|c| c.timezone = "America/Los_Angeles".parse().unwrap()),
        Box::new(|c| c.allowed_hosts = vec!["nas.home.arpa".into()]),
        Box::new(|c| c.max_image_pixels = 2_000_000),
        Box::new(|c| c.check_updates = false),
        Box::new(|c| c.default_model = Some("yolo26s".into())),
        Box::new(|c| c.benchmark.repeat_per_image = 7),
        Box::new(|c| c.models[0].confidence_threshold = Some(0.2)),
        Box::new(|c| c.models[1].object_filter = Some(vec!["car".into()])),
        Box::new(|c| {
            c.models[0]
                .device_thresholds
                .insert("ort:coreml".into(), 0.3);
        }),
    ];
    for (i, edit) in live.iter().enumerate() {
        let mut c = running.clone();
        edit(&mut c);
        c.normalize();
        assert_ne!(c, running, "edit {i} changes something");
        let p = pending(&running, &c);
        assert!(!p.restart_needed(), "edit {i} is live: {p:?}");
    }
    let runtime: Vec<(&str, Edit)> = vec![
        ("port", Box::new(|c| c.port = 4000)),
        ("https_port", Box::new(|c| c.https_port = 4001)),
        (
            "tls_cert_path",
            Box::new(|c| c.tls_cert_path = Some("cert.pem".into())),
        ),
        (
            "tls_key_path",
            Box::new(|c| c.tls_key_path = Some("key.pem".into())),
        ),
        (
            "bind_address",
            Box::new(|c| c.bind_address = "127.0.0.1".parse().unwrap()),
        ),
        ("log_path", Box::new(|c| c.log_path = Some("logs".into()))),
        (
            "log_format",
            Box::new(|c| c.log_format = crate::config::LogFormat::Json),
        ),
        (
            "openvino_dir",
            Box::new(|c| c.openvino_dir = Some("ov".into())),
        ),
        (
            "onnxruntime_dir",
            Box::new(|c| c.onnxruntime_dir = Some("ort".into())),
        ),
        ("cache_dir", Box::new(|c| c.cache_dir = "c2".into())),
        ("intra_threads", Box::new(|c| c.intra_threads = 2)),
        (
            "download_dir",
            Box::new(|c| c.download_dir = Some("dl".into())),
        ),
        ("models_dir", Box::new(|c| c.models_dir = "m2".into())),
        ("worker_queue_size", Box::new(|c| c.worker_queue_size = 4)),
        ("preprocess_threads", Box::new(|c| c.preprocess_threads = 2)),
        ("inflight", Box::new(|c| c.inflight = 2)),
        ("ort_sessions", Box::new(|c| c.ort_sessions = 2)),
        (
            "auto_download",
            Box::new(|c| c.auto_download = !c.auto_download),
        ),
        (
            "allow_large_downloads",
            Box::new(|c| c.allow_large_downloads = !c.allow_large_downloads),
        ),
        ("gpu_index", Box::new(|c| c.gpu_index = 1)),
    ];
    for (k, edit) in &runtime {
        assert!(!live_global(k), "{k}");
        let mut c = running.clone();
        edit(&mut c);
        let p = pending(&running, &c);
        assert_eq!(p.global.len() + p.process.len(), 1, "{k}: {p:?}");
        assert!(p.models.is_empty(), "{k}: {p:?}");
    }
    // The global device and force_cpu also show on every model they move.
    for edit in [
        Box::new(|c: &mut Config| c.device = "openvino:cpu".into()) as Edit,
        Box::new(|c: &mut Config| c.force_cpu = true),
    ] {
        let mut c = running.clone();
        edit(&mut c);
        let p = pending(&running, &c);
        assert_eq!(p.global.len(), 1, "{p:?}");
        assert_eq!(p.models.len(), 2, "{p:?}");
    }
    // Per-model structural changes stay pending until the model reloads.
    let mut c = running.clone();
    c.models[1].lazy = true;
    c.models[0].enabled = false;
    let p = pending(&running, &c);
    assert_eq!(p.for_model("yolo26s"), ["lazy changed"]);
    assert_eq!(p.for_model("IPcam-general"), ["disabled; still loaded"]);
}

#[test]
fn pending_restart_reasons() {
    let running = cfg();
    assert!(!pending(&running, &running).restart_needed());
    let mut c = running.clone();
    c.models[0].device = Some("openvino:cpu".into());
    c.models[0].confidence_threshold = Some(0.35);
    c.log_level = crate::config::LogLevel::Debug;
    c.benchmark.warmup = 9;
    let p = pending(&running, &c);
    // The threshold applies live.
    assert_eq!(
        p.for_model("IPcam-general"),
        ["device: auto \u{2192} openvino:cpu"]
    );
    assert!(p.global.is_empty(), "{:?}", p.global);
    assert_eq!(p.count(), 1);
    // Global changes and enable/disable.
    c.port = 4000;
    c.models[1].enabled = false;
    c.log_path = Some("logs".into());
    c.bind_address = "127.0.0.1".parse().unwrap();
    // Applies at once: never pending.
    c.allowed_hosts = vec!["nas.home.arpa".into()];
    let p = pending(&running, &c);
    assert!(p.global.is_empty(), "{:?}", p.global);
    assert_eq!(p.for_model("yolo26s"), ["disabled; still loaded"]);
    assert_eq!(p.process.len(), 3, "{:?}", p.process);
    assert!(
        p.process
            .contains(&"Port: 32168 \u{2192} 4000 (needs a process restart)".to_string()),
        "{:?}",
        p.process
    );
    // A threshold that only differs below 0.01 is not pending.
    let mut d = running.clone();
    d.confidence_threshold = 0.5000001;
    assert!(!pending(&running, &d).restart_needed());
}

#[test]
fn pending_reports_a_removed_or_added_optional_model_field() {
    let mut running = cfg();
    running.models[0].inflight = Some(2);
    let current = cfg();
    // `inflight` is not serialized when None: removing it must still show.
    let p = pending(&running, &current);
    assert_eq!(p.for_model("IPcam-general"), ["inflight changed"], "{p:?}");
    let p = pending(&current, &running);
    assert_eq!(p.for_model("IPcam-general"), ["inflight changed"], "{p:?}");
    assert!(!pending(&running, &running).restart_needed());
}

/// When docs/reference/config.md says each key applies: the words after `Applies: ` in the
/// table rows of `text`, "retired" for a key only read from an old file, "" for a row that
/// does not say. One row may name several keys.
fn applies_in(text: &str) -> BTreeMap<&str, &str> {
    let mut out = BTreeMap::new();
    for row in text.lines().filter(|l| l.starts_with("| `")) {
        let when = match row.split_once("Applies: ") {
            Some((_, words)) => words.split('.').next().unwrap_or(""),
            None if row.contains("` | retired |") => "retired",
            None => "",
        };
        let keys = row[2..].split(" |").next().unwrap_or("");
        for key in keys.split(", ") {
            out.insert(key.trim_matches('`'), when);
        }
    }
    out
}

/// docs/reference/config.md says when a change of each key applies; what the server does
/// with it (applied at once, or listed as waiting for a restart) says the same. The keys are
/// serde's field lists, so a new key cannot be left out.
#[test]
fn config_reference_says_when_each_key_applies() {
    use crate::config::{BenchmarkConfig, serde_fields};
    use serde::Deserialize;
    let doc = include_str!("../../docs/reference/config.md");
    let (top, rest) = doc.split_once("\n## Model entries").unwrap();
    let (model, bench) = rest.split_once("\n## Benchmark settings").unwrap();
    let (globals, model) = (applies_in(top), applies_in(model));
    let written = flatten_all(&Config::default());
    let mut wrong = Vec::new();
    for &k in serde_fields(Config::deserialize) {
        let doc = globals[k];
        let code = if live_global(k) {
            "at once"
        } else if PROCESS_GLOBALS.contains(&k) {
            "process restart"
        } else {
            "restart"
        };
        let ok = match k {
            // A list of entries: each key of an entry has its own row (below).
            "models" => doc == "per key, see there",
            // The file's layout version: the program writes it, nobody changes it.
            "format" => doc == "not editable",
            // A section flattened into `benchmark.<field>`, checked below.
            "benchmark" => doc.starts_with("at once"),
            _ if doc == "retired" => !written.contains_key(k) && !live_global(k),
            _ => doc.starts_with(code),
        };
        if !ok {
            wrong.push(format!("{k}: the page says {doc:?}"));
        }
    }
    // `collect` and `training` apply as a whole (one global each, live), so none of their
    // keys may ask for a restart; some say what reads the new value next instead.
    for (k, doc) in &globals {
        let waits = ["restart", "process restart", "model reload", "retired"];
        if k.contains('.') && (doc.is_empty() || waits.iter().any(|w| doc.starts_with(w))) {
            wrong.push(format!("{k}: the page says {doc:?}"));
        }
    }
    // One sentence covers the benchmark keys.
    assert!(bench.contains("All of them apply at once"));
    for k in serde_fields(BenchmarkConfig::deserialize) {
        assert!(live_global(&format!("benchmark.{k}")), "{k}");
    }
    for &k in serde_fields(ModelConfig::deserialize) {
        let code = if LIVE_MODEL_FIELDS.contains(&k) {
            "at once"
        } else {
            "model reload"
        };
        if !model[k].starts_with(code) {
            wrong.push(format!("model entry {k}: the page says {:?}", model[k]));
        }
    }
    assert!(
        wrong.is_empty(),
        "docs/reference/config.md and config_merge.rs disagree: {wrong:#?}"
    );
}

/// *Restart server* leaves what needs a process restart as it is, so what a save asks for
/// depends on which of the two waits.
#[test]
fn a_save_asks_only_for_a_restart_that_helps() {
    let running = cfg();
    let asks = |change: &[fn(&mut Config)]| {
        let mut c = running.clone();
        change.iter().for_each(|f| f(&mut c));
        pending(&running, &c).what_to_do()
    };
    let port: fn(&mut Config) = |c| c.port += 1;
    let cpu: fn(&mut Config) = |c| c.force_cpu = !c.force_cpu;
    let model: fn(&mut Config) = |c| c.models[0].enabled = !c.models[0].enabled;
    let (server, program) = ("Restart the server to apply", "the service or the program");
    assert_eq!(asks(&[]), "");
    for change in [&[cpu][..], &[model]] {
        let text = asks(change);
        assert!(text.contains(server) && !text.contains(program), "{text}");
    }
    let text = asks(&[port]);
    assert!(!text.contains(server) && text.contains(program), "{text}");
    for change in [&[port, cpu][..], &[port, model]] {
        let text = asks(change);
        assert!(text.contains(server) && text.contains(program), "{text}");
    }
}

#[test]
fn timezone_is_live() {
    let running = cfg();
    let mut c = running.clone();
    c.timezone = "+08:00".parse().unwrap();
    assert!(!pending(&running, &c).restart_needed());
    assert!(live_global("timezone"));
    assert_eq!(global_label("timezone"), "Time zone");
}

#[test]
fn log_format_needs_a_process_restart() {
    let running = cfg();
    let mut c = running.clone();
    c.log_format = crate::config::LogFormat::Json;
    let p = pending(&running, &c);
    assert_eq!(
        p.process,
        ["Log file format: text \u{2192} json (needs a process restart)"]
    );
    assert!(!live_global("log_format"));
}

#[test]
fn night_rules_apply_live_without_a_reload() {
    let old = cfg();
    let mut new = old.clone();
    new.night_confidence_threshold = Some(0.6);
    new.static_suppression.enabled = true;
    new.models[0].person_aspect = Some([0.2, 0.9]);
    new.models[1].label_thresholds = Some(std::collections::BTreeMap::from([(
        "person".to_string(),
        0.7,
    )]));
    assert!(model_reloads(&old, &new).is_empty());
    let p = pending(&old, &new);
    assert!(p.global.is_empty() && p.process.is_empty(), "{p:?}");
    assert!(p.models.is_empty(), "{p:?}");
    let (changes, _) = describe_changes(&old, &new);
    let live = applied_live(&changes);
    assert_eq!(live.len(), 4, "{changes:?}");
    assert!(
        live.contains(&"Night / IR threshold".to_string()),
        "{live:?}"
    );
    assert!(
        live.contains(&"IPcam-general \u{b7} person aspect".to_string()),
        "{live:?}"
    );
    let c = changes
        .iter()
        .find(|c| c.label == "IPcam-general \u{b7} person aspect")
        .unwrap();
    assert_eq!((c.from.as_str(), c.to.as_str()), ("global", "[0.2,0.9]"));
}

#[test]
fn night_model_applies_live_without_a_reload() {
    let old = cfg();
    let mut new = old.clone();
    new.models[0].night_model = Some("yolo26s".into());
    assert!(model_reloads(&old, &new).is_empty());
    let p = pending(&old, &new);
    assert!(p.models.is_empty() && p.global.is_empty(), "{p:?}");
    let (changes, _) = describe_changes(&old, &new);
    assert_eq!(
        applied_live(&changes),
        ["IPcam-general \u{b7} night model"],
        "{changes:?}"
    );
}

#[test]
fn verify_applies_live_without_a_reload() {
    let old = cfg();
    let mut new = old.clone();
    new.models[0].verify = Some(crate::verify::VerifyConfig::with_model("yolo26s"));
    new.verify = Some(crate::verify::VerifyConfig::with_model("yolo26s"));
    assert!(model_reloads(&old, &new).is_empty());
    let p = pending(&old, &new);
    assert!(p.models.is_empty() && p.global.is_empty(), "{p:?}");
    let (changes, _) = describe_changes(&old, &new);
    let live = applied_live(&changes);
    assert!(
        live.contains(&"Verifier cascade".to_string())
            && live.contains(&"IPcam-general \u{b7} verifier".to_string()),
        "{live:?}"
    );
    let c = changes
        .iter()
        .find(|c| c.label == "IPcam-general \u{b7} verifier")
        .unwrap();
    assert_eq!(c.from, "global");
}

#[test]
fn collect_applies_live_without_a_restart() {
    let old = cfg();
    let mut new = old.clone();
    new.collect.enabled = true;
    new.collect.buckets.empty.enabled = false;
    assert!(model_reloads(&old, &new).is_empty());
    let p = pending(&old, &new);
    assert!(!p.restart_needed(), "{p:?}");
    let (changes, _) = describe_changes(&old, &new);
    assert!(
        applied_live(&changes).contains(&"Dataset collector".to_string()),
        "{changes:?}"
    );
}

#[test]
fn preprocess_applies_live_and_absent_means_global() {
    use crate::model::enhance::Preprocess;
    let old = cfg();
    let mut new = old.clone();
    new.preprocess = Some(Preprocess::Gamma(0.6));
    new.models[0].night_preprocess = Some(Preprocess::CLAHE);
    assert!(model_reloads(&old, &new).is_empty());
    let p = pending(&old, &new);
    assert!(p.models.is_empty() && p.global.is_empty(), "{p:?}");
    let (changes, _) = describe_changes(&old, &new);
    let live = applied_live(&changes);
    assert!(
        live.contains(&"Image preprocessing".to_string())
            && live.contains(&"IPcam-general \u{b7} night preprocess".to_string()),
        "{live:?}"
    );
    let c = changes
        .iter()
        .find(|c| c.label == "IPcam-general \u{b7} night preprocess")
        .unwrap();
    assert_eq!((c.from.as_str(), c.to.as_str()), ("global", "clahe"));
}
