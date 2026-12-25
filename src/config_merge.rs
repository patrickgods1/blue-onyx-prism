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
mod tests {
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
        let doc = include_str!("../docs/reference/config.md");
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
}
