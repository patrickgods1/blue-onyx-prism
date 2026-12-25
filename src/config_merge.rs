//! Field-level view of the config for the web UI: flatten a [`Config`] into canonical
//! `key -> JSON value` maps, describe what changed between two configs (the change log), say
//! which changes apply without a restart, and compute what a restart would still apply.
//!
//! Keys:
//! - `port`, `device`, ... : top-level config fields (`benchmark.<field>` for the benchmark section);
//! - `model::<name>`: the model exists (value `true`);
//! - `model:<field>:<name>`: a field of a model entry (`device`, `confidence_threshold`, ...);
//! - `default_model` (a top-level field): the model that serves `/v1/vision/detection` (the
//!   Models card's radio); none = the first enabled model;
//! - `models:order`: the models' order (normalized names).
//!
//! `<name>` is the model's normalized name ([`normalize_name`]), so entries are identified by
//! name, not by position.
//!
//! Saving is last write wins: a form posts the section it edits and the server applies it as
//! is (the Config page refreshes the fields the user has not touched from `GET /v1/config`).

use crate::config::{Config, ModelConfig};
use crate::registry::normalize_name;
use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Canonical field values (see the module docs for the keys).
pub type Fields = BTreeMap<String, Value>;

pub const ORDER_KEY: &str = "models:order";

pub fn model_key(field: &str, name: &str) -> String {
    format!("model:{field}:{}", normalize_name(name))
}

pub fn presence_key(name: &str) -> String {
    format!("model::{}", normalize_name(name))
}

/// A parsed key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key<'a> {
    Global(&'a str),
    Bench(&'a str),
    Order,
    Presence(&'a str),
    Model { field: &'a str, name: &'a str },
}

pub fn parse_key(k: &str) -> Key<'_> {
    if k == ORDER_KEY {
        return Key::Order;
    }
    if let Some(rest) = k.strip_prefix("model:")
        && let Some((field, name)) = rest.split_once(':')
    {
        return if field.is_empty() {
            Key::Presence(name)
        } else {
            Key::Model { field, name }
        };
    }
    if let Some(f) = k.strip_prefix("benchmark.") {
        return Key::Bench(f);
    }
    Key::Global(k)
}

/// The config as a JSON object (thresholds rounded, see [`crate::config::thr`]).
fn config_object(c: &Config) -> Map<String, Value> {
    let mut n = c.clone();
    n.normalize();
    match serde_json::to_value(&n) {
        Ok(Value::Object(m)) => m,
        _ => Map::new(),
    }
}

fn model_object(m: &ModelConfig) -> Map<String, Value> {
    match serde_json::to_value(m) {
        Ok(Value::Object(o)) => o,
        _ => Map::new(),
    }
}

/// Normalized name and JSON object of every model, in config order (names filled in).
fn models_of(c: &Config) -> Vec<(String, Map<String, Value>)> {
    let mut n = c.clone();
    n.normalize();
    n.models
        .iter()
        .map(|m| (m.key(), model_object(m)))
        .collect()
}

/// Every field of `c`: globals, `benchmark.*`, `default_model`, models (presence, fields, order).
pub fn flatten_all(c: &Config) -> Fields {
    let mut out = Fields::new();
    for (k, v) in config_object(c) {
        match (k.as_str(), v) {
            ("models", _) => {}
            ("benchmark", Value::Object(b)) => {
                for (bk, bv) in b {
                    out.insert(format!("benchmark.{bk}"), bv);
                }
            }
            (_, v) => {
                out.insert(k, v);
            }
        }
    }
    add_models(&mut out, c);
    out
}

fn add_models(out: &mut Fields, c: &Config) {
    let models = models_of(c);
    out.insert(
        ORDER_KEY.to_string(),
        Value::Array(
            models
                .iter()
                .map(|(n, _)| Value::String(n.clone()))
                .collect(),
        ),
    );
    for (name, obj) in models {
        out.insert(format!("model::{name}"), Value::Bool(true));
        for (f, v) in obj {
            out.insert(format!("model:{f}:{name}"), v);
        }
    }
}

/// Display names of the models mentioned in `maps` (normalized name -> name as configured).
fn display_names(maps: &[&Fields]) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for m in maps {
        for (k, v) in m.iter() {
            if let Key::Model {
                field: "name",
                name,
            } = parse_key(k)
                && let Some(s) = v.as_str()
            {
                out.entry(name.to_string()).or_insert_with(|| s.to_string());
            }
        }
    }
    out
}

pub(crate) fn field_label(field: &str) -> String {
    match field {
        "confidence_threshold" => "threshold".into(),
        "device_thresholds" => "confidence per device".into(),
        "enabled" => "load".into(),
        "gpu_precision" => "GPU precision".into(),
        "performance_hint" => "performance hint".into(),
        "object_filter" => "object filter".into(),
        "night_confidence_threshold" => "night threshold".into(),
        "label_thresholds" => "label thresholds".into(),
        "night_label_thresholds" => "night label thresholds".into(),
        "person_aspect" => "person aspect".into(),
        "min_box_area_frac" => "min box area".into(),
        "suppress_overlaps" => "overlap suppression".into(),
        "static_suppression" => "static-box suppression".into(),
        "preprocess" => "preprocess".into(),
        "night_preprocess" => "night preprocess".into(),
        "night_model" => "night model".into(),
        "night_threshold" => "night threshold (same model)".into(),
        "verify" => "verifier".into(),
        other => other.replace('_', " "),
    }
}

fn global_label(k: &str) -> String {
    match k {
        "port" => "Port".into(),
        "bind_address" => "Bind address".into(),
        "https_port" => "HTTPS port".into(),
        "tls_cert_path" => "TLS certificate file".into(),
        "tls_key_path" => "TLS key file".into(),
        "allowed_hosts" => "Allowed host names".into(),
        "allowed_networks" => "Allowed networks".into(),
        "detection_clients" => "Detection clients".into(),
        "request_timeout_secs" => "Request timeout".into(),
        "worker_queue_size" => "Worker queue size".into(),
        "device" => "Device".into(),
        "gpu_index" => "GPU index".into(),
        "force_cpu" => "Force CPU".into(),
        "cache_dir" => "Cache dir".into(),
        "confidence_threshold" => "Threshold".into(),
        "nms_iou" => "NMS IoU".into(),
        "object_filter" => "Object filter".into(),
        "log_level" => "Log level".into(),
        "log_path" => "Log directory".into(),
        "openvino_dir" => "OpenVINO folder".into(),
        "onnxruntime_dir" => "ONNX Runtime folder".into(),
        "timezone" => "Time zone".into(),
        "log_format" => "Log file format".into(),
        "save_image_path" => "Save annotated images to".into(),
        "save_ref_image" => "Save the unannotated image".into(),
        "intra_threads" => "CPU threads".into(),
        "save_image_max_age_days" => "Saved images: max age (days)".into(),
        "save_image_max_mb" => "Saved images: max size (MB)".into(),
        "preprocess_threads" => "Preprocess threads".into(),
        "inflight" => "Inferences in flight".into(),
        "ort_sessions" => "ONNX Runtime sessions".into(),
        "hardware_profile" => "Hardware profile".into(),
        "performance_hint" => "OpenVINO GPU performance hint".into(),
        "auto_download" => "Auto download".into(),
        "check_updates" => "Check for updates".into(),
        "allow_large_downloads" => "Allow large downloads".into(),
        "default_model" => "Default model".into(),
        "previous_default" => "Revert record of the default model".into(),
        "max_image_pixels" => "Max image pixels".into(),
        "night_confidence_threshold" => "Night / IR threshold".into(),
        "label_thresholds" => "Label thresholds".into(),
        "night_label_thresholds" => "Night / IR label thresholds".into(),
        "person_aspect" => "Person aspect (width/height)".into(),
        "min_box_area_frac" => "Min box area (share of image)".into(),
        "suppress_overlaps" => "Overlap suppression".into(),
        "static_suppression" => "Static-box suppression".into(),
        "preprocess" => "Image preprocessing".into(),
        "night_preprocess" => "Night / IR image preprocessing".into(),
        "verify" => "Verifier cascade".into(),
        "collect" => "Dataset collector".into(),
        "training" => "Training".into(),
        other => other.replace('_', " "),
    }
}

/// Human label of a key, with model display names from `names`.
pub fn label(key: &str, names: &BTreeMap<String, String>) -> String {
    let show = |n: &str| names.get(n).cloned().unwrap_or_else(|| n.to_string());
    match parse_key(key) {
        Key::Global(k) => global_label(k),
        Key::Bench(k) => format!("Benchmark {}", k.replace('_', " ")),
        Key::Order => "Models order".into(),
        Key::Presence(n) => format!("Model {}", show(n)),
        Key::Model { field, name } => format!("{} \u{b7} {}", show(name), field_label(field)),
    }
}

/// Display text of a value of `key` (None = absent).
pub fn value_text(key: &str, v: Option<&Value>) -> String {
    let (field, presence) = match parse_key(key) {
        // Confidence profiles: "ort:coreml 0.3, openvino:cpu 0.34"; none = the model default.
        Key::Model {
            field: "device_thresholds",
            ..
        } => {
            return match v.and_then(Value::as_object).filter(|o| !o.is_empty()) {
                Some(o) => o
                    .iter()
                    .map(|(d, t)| format!("{d} {}", value_text("", Some(t))))
                    .collect::<Vec<_>>()
                    .join(", "),
                None => "none".into(),
            };
        }
        // A per-model rule that is absent follows the global value.
        Key::Model { field, .. } if v.is_none() && NIGHT_MODEL_FIELDS.contains(&field) => {
            return "global".into();
        }
        Key::Model { field, .. } => (field, false),
        Key::Presence(_) => ("", true),
        Key::Global(k) => (k, false),
        _ => ("", false),
    };
    match v {
        None if presence => "removed".into(),
        None => "(none)".into(),
        Some(Value::Bool(true)) if presence => "present".into(),
        Some(Value::Null) => match field {
            "device" | "confidence_threshold" | "object_filter" => "global".into(),
            "default_model" => "first enabled".into(),
            _ => "(none)".into(),
        },
        Some(Value::String(s)) if s.is_empty() => "(empty)".into(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "on" } else { "off" }.into(),
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Array(a)) if a.iter().all(Value::is_string) => {
            if a.is_empty() {
                "(none)".into()
            } else {
                a.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        }
        Some(v) => v.to_string(),
    }
}

/// One changed field, for the change log.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FieldChange {
    pub key: String,
    pub label: String,
    pub from: String,
    pub to: String,
}

/// Fields that differ between `old` and `new`, and a one-line summary grouped by model:
/// "IPcam-general device → openvino:cpu, threshold → 0.35; Port → 4000".
pub fn describe_changes(old: &Config, new: &Config) -> (Vec<FieldChange>, String) {
    let a = flatten_all(old);
    let b = flatten_all(new);
    let names = display_names(&[&b, &a]);
    let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    let mut changes = Vec::new();
    // Summary parts: per model (in first-seen order) and globals.
    let mut model_parts: Vec<(String, Vec<(usize, String)>)> = Vec::new();
    // Model fields in the order the UI shows them.
    let rank = |f: &str| {
        [
            "name",
            "path",
            "family",
            "enabled",
            "device",
            "confidence_threshold",
            "device_thresholds",
        ]
        .iter()
        .position(|x| *x == f)
        .unwrap_or(99)
    };
    let mut global_parts: Vec<String> = Vec::new();
    let mut model_part = |name: &str, field: &str, text: String| {
        let display = names.get(name).cloned().unwrap_or_else(|| name.to_string());
        let item = (rank(field), text);
        match model_parts.iter_mut().find(|(n, _)| *n == display) {
            Some((_, v)) => v.push(item),
            None => model_parts.push((display, vec![item])),
        }
    };
    for k in keys {
        let (x, y) = (a.get(k), b.get(k));
        if x == y {
            continue;
        }
        let from = value_text(k, x);
        let to = value_text(k, y);
        changes.push(FieldChange {
            key: k.clone(),
            label: label(k, &names),
            from: from.clone(),
            to: to.clone(),
        });
        match parse_key(k) {
            Key::Presence(n) => {
                model_part(n, "", if y.is_some() { "added" } else { "removed" }.into());
            }
            // Fields of an added/removed model are covered by "added"/"removed" (an optional
            // field set or cleared on a model present in both is a change like any other).
            Key::Model { name, .. }
                if !(a.contains_key(&presence_key(name))
                    && b.contains_key(&presence_key(name))) => {}
            Key::Model { field, name } => {
                model_part(name, field, format!("{} \u{2192} {to}", field_label(field)));
            }
            Key::Order => global_parts.push("models reordered".into()),
            _ => global_parts.push(format!("{} \u{2192} {to}", label(k, &names))),
        }
    }
    let mut parts: Vec<String> = model_parts
        .into_iter()
        .map(|(n, mut v)| {
            v.sort_by_key(|(r, _)| *r);
            let v: Vec<String> = v.into_iter().map(|(_, t)| t).collect();
            format!("{n} {}", v.join(", "))
        })
        .collect();
    parts.extend(global_parts);
    (changes, parts.join("; "))
}

// ---------------------------------------------------------------------------------------------
// Pending restart

/// What a restart would change: differences between the config this generation runs with and
/// the current config.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Pending {
    /// Server-wide reasons ("Port: 32168 → 4000", "default model: a → b").
    pub global: Vec<String>,
    /// Reasons per model (normalized name), e.g. "device: auto → openvino:cpu".
    pub models: BTreeMap<String, Vec<String>>,
    /// Changes only a process restart applies ([`PROCESS_GLOBALS`]).
    pub process: Vec<String>,
}

/// Globals only a process restart applies: the listeners are bound once per process (the
/// HTTPS one with its certificate source), the log file is opened once, and a process keeps the
/// OpenVINO folder (`backend::libs::openvino_folder_fixed`) and the ONNX Runtime library
/// (`backend::ort`) it first used. A generation restart leaves them as they are (`runner`).
pub const PROCESS_GLOBALS: &[&str] = &[
    "port",
    "bind_address",
    "https_port",
    "tls_cert_path",
    "tls_key_path",
    "log_path",
    "log_format",
    "openvino_dir",
    "onnxruntime_dir",
];

/// The two of them that wait for the next process only once this one is tied to a folder.
const RUNTIME_FOLDERS: &[&str] = &["openvino_dir", "onnxruntime_dir"];

impl Pending {
    pub fn count(&self) -> usize {
        self.global.len() + self.models.values().map(Vec::len).sum::<usize>() + self.process.len()
    }

    pub fn restart_needed(&self) -> bool {
        self.count() > 0
    }

    /// Whether *Restart server* applies any of these changes: all but `process`. The pages offer
    /// that button only then.
    pub fn server_restart_helps(&self) -> bool {
        !self.global.is_empty() || !self.models.is_empty()
    }

    /// What is left to do for these changes, as a sentence after "Saved."; empty when there are
    /// none.
    pub fn what_to_do(&self) -> &'static str {
        match (self.server_restart_helps(), !self.process.is_empty()) {
            (false, false) => "",
            (true, false) => "Restart the server to apply what still waits.",
            (false, true) => {
                "Restart the service or the program to apply what still waits; Restart server \
                 does not apply it."
            }
            (true, true) => {
                "Restart the server to apply what still waits, except settings that need a process \
                 restart: they wait until the service or the program is restarted."
            }
        }
    }

    pub fn for_model(&self, name: &str) -> &[String] {
        self.models
            .get(&normalize_name(name))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

/// Globals a restart does not need: the log level, the time zone ([`crate::clock::change`]),
/// `allowed_hosts`, `allowed_networks` and `detection_clients` apply immediately (read per
/// request, `allowed_networks` also per connection), the per-request settings go into every
/// worker's live settings ([`crate::worker::LiveSettings`], through
/// `ModelRegistry::apply_live`), `default_model`
/// switches the registry's default at once, and the benchmark section is read when a
/// benchmark starts. `max_image_pixels` is the process-wide decode ceiling, set again after
/// every config change; `check_updates` is read at each update check. Every other global is
/// runtime-level and needs a restart.
pub fn live_global(k: &str) -> bool {
    matches!(
        k,
        "log_level"
            | "timezone"
            | "default_model"
            | "previous_default"
            | "allowed_hosts"
            | "allowed_networks"
            | "detection_clients"
            | "request_timeout_secs"
            | "confidence_threshold"
            | "nms_iou"
            | "object_filter"
            | "save_image_path"
            | "save_ref_image"
            | "save_image_max_age_days"
            | "save_image_max_mb"
            | "max_image_pixels"
            | "check_updates"
            | "night_confidence_threshold"
            | "label_thresholds"
            | "night_label_thresholds"
            | "person_aspect"
            | "min_box_area_frac"
            | "suppress_overlaps"
            | "static_suppression"
            | "preprocess"
            | "night_preprocess"
            | "verify"
            | "collect"
            | "training"
    ) || k.starts_with("benchmark.")
}

/// Model fields applied live (the worker reads them per request).
pub const LIVE_MODEL_FIELDS: &[&str] = &[
    "confidence_threshold",
    "device_thresholds",
    "object_filter",
    "night_model",
    "night_threshold",
    "night_confidence_threshold",
    "label_thresholds",
    "night_label_thresholds",
    "person_aspect",
    "min_box_area_frac",
    "suppress_overlaps",
    "static_suppression",
    "preprocess",
    "night_preprocess",
    "verify",
];

/// The per-model night / IR rule fields (serialized only when set; absent = the global value).
pub const NIGHT_MODEL_FIELDS: &[&str] = &[
    "night_confidence_threshold",
    "label_thresholds",
    "night_label_thresholds",
    "person_aspect",
    "min_box_area_frac",
    "suppress_overlaps",
    "static_suppression",
    "preprocess",
    "night_preprocess",
    "verify",
];

/// Labels of the changed fields that applied without a restart (live globals, the default
/// model, per-model thresholds and object filters; the benchmark section is not listed: it is
/// only read when a benchmark starts).
pub fn applied_live(changes: &[FieldChange]) -> Vec<String> {
    changes
        .iter()
        .filter(|c| match parse_key(&c.key) {
            Key::Global(g) => live_global(g),
            Key::Model { field, .. } => LIVE_MODEL_FIELDS.contains(&field),
            _ => false,
        })
        .map(|c| c.label.clone())
        .collect()
}

/// `current` with the runtime-level globals (everything [`live_global`] does not list, e.g.
/// `port`, `device`, `force_cpu`, `cache_dir`) of `running`: what this generation can apply
/// without a restart. Models, live globals and the benchmark section come from `current`.
pub fn runtime_overlay(running: &Config, current: &Config) -> Config {
    overlay(current, running, |k| {
        !matches!(k, "models" | "benchmark" | "default_model") && !live_global(k)
    })
}

/// What a restart that fails goes back to: `running`, what the leaving generation runs (every
/// change it applied is in it), with two kinds of settings that did not make the restart fail, and
/// that taking back would lose:
/// - the log level of `live`, the config in memory when the restart began: the Logs page saves it
///   without applying the config, so it may not be in `running` yet. Nothing else of `live`: it can
///   hold an edit of the file that nobody applied, and a `verify` that names a model only that edit
///   has would make every later save fail;
/// - those of `next`, the config it failed with, that wait for the next process
///   ([`PROCESS_GLOBALS`]). Not so the runtime folders: one whose library does not load makes it
///   fail.
pub fn restart_fallback(running: &Config, live: &Config, next: &Config) -> Config {
    let running = overlay(running, live, |k| k == "log_level");
    overlay(&running, next, |k| {
        PROCESS_GLOBALS.contains(&k) && !RUNTIME_FOLDERS.contains(&k)
    })
}

/// `base` with the globals that `take` names as `from` has them.
fn overlay(base: &Config, from: &Config, take: impl Fn(&str) -> bool) -> Config {
    let mut obj = config_object(base);
    let from = config_object(from);
    // A key written only while set (`performance_hint`, `ort_gpu_mem_limit_mb`) and set only in
    // `base` is unset then too.
    obj.retain(|k, _| !take(k) || from.contains_key(k));
    obj.extend(from.into_iter().filter(|(k, _)| take(k)));
    match serde_json::from_value::<Config>(Value::Object(obj)) {
        Ok(mut c) => {
            c.normalize();
            c
        }
        Err(_) => base.clone(),
    }
}

/// The enabled entry of model `key` (normalized name).
fn enabled_model<'a>(c: &'a Config, key: &str) -> Option<&'a ModelConfig> {
    c.models.iter().find(|m| m.enabled && m.key() == key)
}

/// The models whose worker has to be replaced, started or stopped to go from `running` to
/// `next` (same runtime-level globals, see [`runtime_overlay`]): enabled in one and not the
/// other, or enabled in both with a field other than the live ones ([`LIVE_MODEL_FIELDS`])
/// changed. Names as `next` spells them (else `running`), in `next` order.
pub fn model_reloads(running: &Config, next: &Config) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for m in next.models.iter().chain(running.models.iter()) {
        let name = m.effective_name();
        let key = normalize_name(&name);
        if !seen.insert(key.clone()) {
            continue;
        }
        let changed = match (enabled_model(running, &key), enabled_model(next, &key)) {
            (None, None) => false,
            (Some(r), Some(n)) => {
                let strip = |m: &ModelConfig| {
                    let mut o = model_object(m);
                    for f in LIVE_MODEL_FIELDS {
                        o.remove(*f);
                    }
                    o
                };
                strip(r) != strip(n)
                    || running.device_for(r) != next.device_for(n)
                    || running.hint_for(r) != next.hint_for(n)
            }
            _ => true,
        };
        if changed {
            out.push(name);
        }
    }
    out
}

/// Put `source`'s entry of model `name` into `target` (replace it, add it at the end, or
/// remove it when `source` has none): a model whose reload did not happen keeps showing what
/// runs.
pub fn keep_model_from(target: &mut Config, source: &Config, name: &str) {
    let from = source.model(name).cloned();
    match (target.model_index(name), from) {
        (Some(i), Some(m)) => {
            if let Some(slot) = target.models.get_mut(i) {
                *slot = m;
            }
        }
        (Some(i), None) => {
            target.models.remove(i);
        }
        (None, Some(m)) => target.models.push(m),
        (None, None) => {}
    }
}

/// What a restart would apply, comparing the running config with the current one. A changed runtime
/// folder waits for a process restart only when this process keeps the one it has: *Restart server*
/// looks in the new one otherwise (`runner::generation::Process::in_force`).
pub fn pending(running: &Config, current: &Config) -> Pending {
    pending_when(running, current, keeps_folder)
}

/// Whether this process keeps the runtime folder it has for `key`, one of [`RUNTIME_FOLDERS`].
fn keeps_folder(key: &str) -> bool {
    match key {
        "openvino_dir" => crate::backend::libs::openvino_folder_fixed(),
        _ => crate::backend::held_onnxruntime().is_some(),
    }
}

/// Whether a change of the global `key` waits for a process restart in this process.
pub(crate) fn needs_process(key: &str) -> bool {
    needs_process_when(key, keeps_folder)
}

/// [`needs_process`], with `tied` as for [`pending_when`].
pub(crate) fn needs_process_when(key: &str, tied: impl Fn(&str) -> bool) -> bool {
    PROCESS_GLOBALS.contains(&key) && (!RUNTIME_FOLDERS.contains(&key) || tied(key))
}

/// [`pending`], with `tied` asked only for a runtime folder that changed: whether the process keeps
/// the one it has.
pub(crate) fn pending_when(
    running: &Config,
    current: &Config,
    tied: impl Fn(&str) -> bool,
) -> Pending {
    let mut out = Pending::default();
    let (a, b) = (flatten_all(running), flatten_all(current));
    let names = display_names(&[&b, &a]);
    let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    for k in keys {
        let Key::Global(g) = parse_key(k) else {
            continue;
        };
        let (x, y) = (a.get(k), b.get(k));
        if x == y || live_global(g) {
            continue;
        }
        let text = format!(
            "{}: {} \u{2192} {}",
            label(k, &names),
            value_text(k, x),
            value_text(k, y)
        );
        if needs_process_when(g, &tied) {
            out.process
                .push(format!("{text} (needs a process restart)"));
        } else {
            out.global.push(text);
        }
    }
    // The default model applies live (a default that is not loaded yet shows as that model's
    // "enabled; not loaded yet").
    let find = |c: &'_ Config, key: &str| -> Option<ModelConfig> {
        c.models.iter().find(|m| m.key() == key).cloned()
    };
    let mut all: Vec<String> = Vec::new();
    for m in running.models.iter().chain(current.models.iter()) {
        let k = m.key();
        if !all.contains(&k) {
            all.push(k);
        }
    }
    for key in all {
        let (r, c) = (find(running, &key), find(current, &key));
        let mut reasons = Vec::new();
        match (r.filter(|m| m.enabled), c) {
            (None, Some(c)) if c.enabled => reasons.push("enabled; not loaded yet".to_string()),
            (None, _) => {}
            (Some(_), None) => reasons.push("removed from the config; still loaded".to_string()),
            (Some(_), Some(c)) if !c.enabled => reasons.push("disabled; still loaded".to_string()),
            (Some(r), Some(c)) => {
                let (dr, dc) = (running.device_for(&r), current.device_for(&c));
                if dr != dc {
                    reasons.push(format!("device: {dr} \u{2192} {dc}"));
                }
                // Like the device: the hint the model compiles with (its own, else the global).
                let (hr, hc) = (running.hint_for(&r), current.hint_for(&c));
                if hr != hc {
                    let text = |h: Option<crate::profile::PerformanceHint>| {
                        h.map_or("profile default", |h| h.as_str())
                    };
                    reasons.push(format!(
                        "performance hint: {} \u{2192} {}",
                        text(hr),
                        text(hc)
                    ));
                }
                // Threshold and object filter apply live. Both sides' keys: a field serialized
                // only when set (`inflight`) is absent from one side when removed (CO-09).
                let (or, oc) = (model_object(&r), model_object(&c));
                let fields: BTreeSet<&String> = or.keys().chain(oc.keys()).collect();
                for f in fields {
                    if matches!(
                        f.as_str(),
                        "name" | "device" | "enabled" | "performance_hint"
                    ) || LIVE_MODEL_FIELDS.contains(&f.as_str())
                    {
                        continue;
                    }
                    if or.get(f) != oc.get(f) {
                        reasons.push(format!("{} changed", field_label(f)));
                    }
                }
            }
        }
        if !reasons.is_empty() {
            out.models.insert(key, reasons);
        }
    }
    out
}

#[cfg(test)]
mod tests;
