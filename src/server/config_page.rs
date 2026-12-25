//! The config page and its writers (form, models, restart, log level).

use super::answer::{json_error, json_fail};
use super::apply::{apply_config_locked, sync_config};
use super::devices::{DevicesSnapshot, devices_snapshot, force_cpu_note};
use super::pages::level_choices;
use super::resources::{FamilyChoice, family_choices};
use super::{AppState, blocking, form, live, render, wants_html, wants_json};
use crate::backend::spec::{self, DeviceSpec};
use crate::config::{Config, LogLevel};
use crate::config_form::FORM_FIELDS;
use crate::server::page::Page;
use crate::sync::LockExt;
use askama::Template;
use axum::Json;
use axum::extract::rejection::{ExtensionRejection, FormRejection, QueryRejection};
use axum::extract::{ConnectInfo, Extension, Form, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

/// Delay between answering `POST /config/restart` and stopping the server, so the reply gets out.
pub(super) const RESTART_DELAY: Duration = Duration::from_millis(250);

// ---------------------------------------------------------------------------------------------
// Config page

/// Form values as strings, so a rejected submission can be shown again as typed (also the
/// `forms.server.view` of `GET /v1/config`, which the page compares its inputs with).
#[derive(serde::Serialize)]
pub(super) struct ConfigView {
    port: String,
    bind_address: String,
    https_port: String,
    tls_cert_path: String,
    tls_key_path: String,
    allowed_hosts: String,
    allowed_networks: String,
    detection_clients: String,
    request_timeout_secs: String,
    worker_queue_size: String,
    device: String,
    gpu_index: String,
    force_cpu: bool,
    cache_dir: String,
    download_dir: String,
    models_dir: String,
    onnxruntime_dir: String,
    openvino_dir: String,
    confidence_threshold: String,
    nms_iou: String,
    object_filter: String,
    timezone: String,
    log_level: String,
    log_path: String,
    save_image_path: String,
    save_ref_image: bool,
    save_image_max_age_days: String,
    save_image_max_mb: String,
    intra_threads: String,
    models_json: String,
    auto_download: bool,
    allow_large_downloads: bool,
    night_confidence_threshold: String,
    night_person_threshold: String,
    person_aspect_min: String,
    person_aspect_max: String,
    drop_person_on_plant: bool,
    static_suppression: bool,
}

impl ConfigView {
    pub(super) fn from_config(c: &Config) -> Self {
        let path = |p: &Option<PathBuf>| {
            p.as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        };
        let opt = |v: Option<f32>| {
            v.map(|x| crate::config::clean_f32(x).to_string())
                .unwrap_or_default()
        };
        Self {
            port: c.port.to_string(),
            bind_address: c.bind_address.to_string(),
            https_port: c.https_port.to_string(),
            tls_cert_path: c
                .tls_cert_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            tls_key_path: c
                .tls_key_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            allowed_hosts: c.allowed_hosts.join(", "),
            allowed_networks: c.allowed_networks.join(", "),
            detection_clients: crate::config_form::detection_clients_shown(c),
            request_timeout_secs: c.request_timeout_secs.to_string(),
            worker_queue_size: c.worker_queue_size.to_string(),
            device: c.device.clone(),
            gpu_index: c.gpu_index.to_string(),
            force_cpu: c.force_cpu,
            cache_dir: c.cache_dir.clone(),
            download_dir: path(&c.download_dir),
            models_dir: c.models_dir.display().to_string(),
            onnxruntime_dir: path(&c.onnxruntime_dir),
            openvino_dir: path(&c.openvino_dir),
            confidence_threshold: crate::config::round_threshold_f64(c.confidence_threshold)
                .to_string(),
            nms_iou: crate::config::clean_f32(c.nms_iou).to_string(),
            object_filter: c.object_filter.join(", "),
            timezone: c.timezone.to_string(),
            log_level: c.log_level.as_str().to_string(),
            log_path: path(&c.log_path),
            save_image_path: path(&c.save_image_path),
            save_ref_image: c.save_ref_image,
            save_image_max_age_days: c.save_image_max_age_days.to_string(),
            save_image_max_mb: c.save_image_max_mb.to_string(),
            intra_threads: c.intra_threads.to_string(),
            models_json: serde_json::to_string_pretty(&c.models).unwrap_or_default(),
            auto_download: c.auto_download,
            allow_large_downloads: c.allow_large_downloads,
            night_confidence_threshold: opt(c.night_confidence_threshold),
            night_person_threshold: opt(crate::config_form::night_person_threshold(c)),
            person_aspect_min: opt(c.person_aspect.map(|[lo, _]| lo)),
            person_aspect_max: opt(c.person_aspect.map(|[_, hi]| hi)),
            drop_person_on_plant: crate::config_form::has_plant_rule(c),
            static_suppression: c.static_suppression.enabled,
        }
    }

    /// Replace the values with what the user submitted.
    fn overlay(&mut self, form: &HashMap<String, String>) {
        for &key in FORM_FIELDS {
            let v = form.get(key).cloned();
            match key {
                "force_cpu" if !form.contains_key("inference_settings") => {}
                "save_ref_image" if !form.contains_key("image_settings") => {}
                "force_cpu" => self.force_cpu = v.is_some(),
                "save_ref_image" => self.save_ref_image = v.is_some(),
                "auto_download" | "allow_large_downloads"
                    if !form.contains_key("download_settings") => {}
                "auto_download" => self.auto_download = v.is_some(),
                "drop_person_on_plant" | "static_suppression"
                    if !form.contains_key("night_settings") => {}
                "drop_person_on_plant" => self.drop_person_on_plant = v.is_some(),
                "static_suppression" => self.static_suppression = v.is_some(),
                "allow_large_downloads" => self.allow_large_downloads = v.is_some(),
                _ => {
                    let Some(v) = v else { continue };
                    let slot = match key {
                        "port" => &mut self.port,
                        "bind_address" => &mut self.bind_address,
                        "allowed_hosts" => &mut self.allowed_hosts,
                        "request_timeout_secs" => &mut self.request_timeout_secs,
                        "worker_queue_size" => &mut self.worker_queue_size,
                        "device" => &mut self.device,
                        "gpu_index" => &mut self.gpu_index,
                        "cache_dir" => &mut self.cache_dir,
                        "models_dir" => &mut self.models_dir,
                        "confidence_threshold" => &mut self.confidence_threshold,
                        "nms_iou" => &mut self.nms_iou,
                        "object_filter" => &mut self.object_filter,
                        "log_level" => &mut self.log_level,
                        "timezone" => &mut self.timezone,
                        "log_path" => &mut self.log_path,
                        "save_image_path" => &mut self.save_image_path,
                        "save_image_max_age_days" => &mut self.save_image_max_age_days,
                        "save_image_max_mb" => &mut self.save_image_max_mb,
                        "intra_threads" => &mut self.intra_threads,
                        "night_confidence_threshold" => &mut self.night_confidence_threshold,
                        "night_person_threshold" => &mut self.night_person_threshold,
                        "person_aspect_min" => &mut self.person_aspect_min,
                        "person_aspect_max" => &mut self.person_aspect_max,
                        _ => continue,
                    };
                    *slot = v;
                }
            }
        }
        if let Some(v) = form.get("models_json") {
            self.models_json = v.clone();
        }
    }
}

/// One row of the Models card.
struct ModelSelectRow {
    name: String,
    /// Normalized name (the row's merge keys are `model:<field>:<key>`).
    key: String,
    family: String,
    path: String,
    /// The last path component, shown in the table (the full path is its tooltip).
    file_name: String,
    /// The model file exists (resolved against the exe dir).
    exists: bool,
    enabled: bool,
    is_default: bool,
    /// Per-model Device select: "Global (...)" first, then every device option.
    devices: Vec<DeviceChoice>,
    /// The Threshold input: the profile for `threshold_key` ("" = none: the device uses
    /// the fallback); with no key, the model's own threshold ("" = global).
    threshold: String,
    /// The device the Threshold input is for (`threshold_key.<name>`; "" = not known).
    threshold_key: String,
    /// What an empty field means ("0.38 model default"): the hint and the label say it, the
    /// placeholder holds the value alone ([`Self::threshold_fallback`]).
    threshold_placeholder: String,
    /// The fallback value alone ("0.38") and its source ("model default" / "global").
    threshold_fallback: String,
    threshold_fallback_source: &'static str,
    /// The model's own threshold, the default for devices without a profile ("" = global).
    default_threshold: String,
    /// The model's confidence profiles: (device, "0.30").
    profiles: Vec<(String, String)>,
    /// The threshold the loaded worker uses ("" = not loaded).
    running_threshold: String,
    /// Night model select: "none" first, "same model" ([`NIGHT_SELF`]), then the other models
    /// it may name.
    night_models: Vec<DeviceChoice>,
    /// The licence of a catalog model's weights (by its name, else its file's stem); None for a
    /// model of your own.
    license: Option<&'static str>,
    /// The model's `night_threshold` ("" = none), the field beside "same model".
    night_threshold: String,
    /// "same model" is chosen (the night threshold field shows).
    night_self: bool,
    /// The hidden `object_filter.<name>` field: `__global__`, empty (all) or a comma list.
    object_filter: String,
    /// What the Classes cell shows before the script adds the counts: "global", "all", "person, car".
    object_filter_text: String,
    /// What the running worker uses ("OpenVINO CPU · threshold 0.50", "not loaded", ...).
    running: String,
    running_class: &'static str,
    /// Why the model failed, under "Failed" on one truncated line (full text on open).
    running_detail: Option<String>,
    /// What a restart would change for this model (empty = nothing).
    pending: Vec<String>,
    /// Latest benchmark recommendation for this model.
    bench: Option<BenchHint>,
    /// Best confidence threshold of the latest benchmark on `threshold_key`'s device (with no
    /// key: the overall best): (value "0.35", objective "f1", "in use" / "set" when the device
    /// already uses it).
    best_threshold: Option<(String, String, Option<&'static str>)>,
    /// The file is missing (or outdated) and made by exporting this resource (`model:yolo26s`).
    needs_export: Option<String>,
}

/// "benchmark: ort:coreml" link on the Models card.
struct BenchHint {
    text: String,
    title: String,
    /// `/benchmark/tune?model=<name>`: the model on the Benchmark's Tune & save step.
    href: String,
}

/// JavaScript `encodeURIComponent` (the Benchmark page builds its card ids with it).
pub(super) fn encode_uri_component(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z'
            | b'a'..=b'z'
            | b'0'..=b'9'
            | b'-'
            | b'_'
            | b'.'
            | b'!'
            | b'~'
            | b'*'
            | b'\''
            | b'('
            | b')' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// Display text of the global device: "auto (ort:coreml)", "openvino:gpu.1", "Force CPU".
pub(super) fn global_device_label(c: &Config, snap: &DevicesSnapshot) -> String {
    if c.force_cpu {
        return "Force CPU".to_string();
    }
    match spec::parse(&c.device) {
        Ok(DeviceSpec::Auto) => match snap.selection.auto_pick() {
            Some(o) => format!("auto \u{2192} {}", o.spec),
            None => "auto".to_string(),
        },
        Ok(d) => d.with_default_index(c.gpu_index).to_string(),
        Err(_) => c.device.trim().to_string(),
    }
}

/// Options of the Night model select of `models[me]`: "none", then every other model that has
/// no night model of its own (night models do not chain; a disabled one is marked: the switch
/// falls back to the model itself while it is off). A model this one already names is always
/// listed (as "missing" when it is not configured).
/// The Night model select's value for "the same model with its own night threshold"
/// (`night_threshold`, no `night_model`); a model of that name cannot be chosen as a night
/// model on the card (the JSON editor still can).
pub(super) const NIGHT_SELF: &str = "@self";

/// The value of the Models card's `object_filter.<name>` field for "no per-model filter: use the
/// global Object filter" (`ModelConfig.object_filter` = `None`); empty = every class.
pub(super) const OBJECT_FILTER_GLOBAL: &str = "__global__";

/// `(field value, summary text)` of a model's Classes cell.
fn object_filter_cell(filter: Option<&[String]>) -> (String, String) {
    match filter {
        None => (OBJECT_FILTER_GLOBAL.to_string(), "global".to_string()),
        Some([]) => (String::new(), "all".to_string()),
        Some(v) => (v.join(","), v.join(", ")),
    }
}

fn night_model_choices(models: &[crate::config::ModelConfig], me: usize) -> Vec<DeviceChoice> {
    use crate::registry::normalize_name;
    let Some(m) = models.get(me) else {
        return Vec::new();
    };
    let current = m.night_model.as_deref().map(normalize_name);
    let same = current.is_none() && m.night_threshold.is_some();
    let mut v = vec![
        DeviceChoice {
            value: String::new(),
            label: "none".to_string(),
            selected: current.is_none() && !same,
            disabled: false,
            ..Default::default()
        },
        DeviceChoice {
            value: NIGHT_SELF.to_string(),
            label: "same model, night threshold".to_string(),
            selected: same,
            disabled: false,
            ..Default::default()
        },
    ];
    let mut found = false;
    for (i, o) in models.iter().enumerate() {
        let name = o.effective_name();
        let selected = current.as_deref() == Some(normalize_name(&name).as_str());
        if i == me || (o.night_model.is_some() && !selected) {
            continue;
        }
        found |= selected;
        v.push(DeviceChoice {
            label: if o.enabled {
                name.clone()
            } else {
                format!("{name} (disabled)")
            },
            value: name,
            selected,
            disabled: false,
            ..Default::default()
        });
    }
    if let (Some(n), false) = (m.night_model.as_deref(), found) {
        v.push(DeviceChoice {
            value: n.to_string(),
            label: format!("{n} (missing)"),
            selected: true,
            disabled: false,
            ..Default::default()
        });
    }
    v
}

/// Options of a model's Device select. `current` None = follows the global device.
fn model_device_choices(
    snap: &DevicesSnapshot,
    current: Option<&str>,
    global: &str,
) -> Vec<DeviceChoice> {
    let mut v = device_choices(snap, current.unwrap_or("auto"), "0");
    if current.is_none() {
        for c in &mut v {
            c.selected = false;
        }
    }
    v.insert(
        0,
        DeviceChoice {
            value: String::new(),
            label: format!("Global ({global})"),
            selected: current.is_none(),
            disabled: false,
            ..Default::default()
        },
    );
    v
}

/// Fills in the per-model facts of a model's Device options (see [`DeviceChoice`]): the device
/// each option resolves to for model `m` (`sel` = its selection; the selected option resolves to
/// `running`, the device the model loaded on, when it is loaded), the confidence profile and the
/// benchmark facts there, and labels with the benchmark's speed and best threshold
/// ("ort:coreml — CoreML · 24 ms · threshold 0.30").
fn annotate_model_devices(
    choices: &mut [DeviceChoice],
    c: &Config,
    m: &crate::config::ModelConfig,
    sel: &crate::backend::select::Selection,
    running: Option<&str>,
    facts: Option<&live::BenchFacts>,
) {
    let global_auto = !c.force_cpu && matches!(spec::parse(&c.device), Ok(DeviceSpec::Auto));
    for o in choices.iter_mut() {
        let mut probe = m.clone();
        probe.device = (!o.value.is_empty()).then(|| o.value.clone());
        let resolved = match running {
            Some(r) if o.selected => Some(r.to_string()),
            _ => crate::benchmark::configured_device(c, &probe, sel),
        };
        let key = live::device_key(resolved.as_deref());
        let cell = live::ThresholdCell::new(m, c.confidence_threshold, &key);
        o.thr = cell.profile.map(live::fmt_thr).unwrap_or_default();
        o.src = cell.source_text();
        let bench = facts.and_then(|f| (!key.is_empty()).then(|| f.best_on(&key)).flatten());
        o.bench = bench.map(live::fmt_thr).unwrap_or_default();
        if !key.is_empty() {
            if o.value == "auto" {
                o.label = format!("Auto \u{2014} currently: {key}");
            } else if o.value.is_empty() && global_auto {
                o.label = format!("Global (auto \u{2192} {key})");
            }
            let p50 = facts
                .and_then(|f| f.device_fact(&key))
                .and_then(|d| d.p50_ms);
            if let Some(ms) = p50 {
                if ms >= 10.0 {
                    o.label.push_str(&format!(" \u{b7} {ms:.0} ms"));
                } else {
                    o.label.push_str(&format!(" \u{b7} {ms:.1} ms"));
                }
            }
            if let Some(t) = bench {
                o.label
                    .push_str(&format!(" \u{b7} threshold {}", live::fmt_thr(t)));
            }
        }
        o.key = key;
    }
}

fn model_choices(
    c: &Config,
    snap: &DevicesSnapshot,
    state: &AppState,
    bench: Option<&live::BenchSummary>,
) -> Vec<ModelSelectRow> {
    let default = c.effective_default_index();
    let global = global_device_label(c, snap);
    let pending = crate::config_merge::pending(&state.running(), c);
    let thr = crate::config::round_threshold_f64;
    let mut rows: Vec<ModelSelectRow> = c
        .models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let name = m.effective_name();
            let key = crate::registry::normalize_name(&name);
            let facts = bench.and_then(|b| b.models.get(&key));
            let run = live::running_view(state, &name);
            let sel = snap.model_selection(state, c, m);
            let configured = crate::benchmark::configured_device(c, m, &sel);
            let hint = facts.map(|r| {
                let text = match &r.recommended {
                    Some(d) if configured.as_deref() == Some(d.as_str()) => {
                        if run.device.as_deref() == Some(d.as_str()) {
                            format!("benchmark: {d} (in use)")
                        } else {
                            format!("benchmark: {d} (configured; restart to use)")
                        }
                    }
                    Some(d) => format!("benchmark recommends {d}"),
                    None => "benchmark: no recommendation".to_string(),
                };
                BenchHint {
                    text,
                    title: r.recommendation_now(
                        m,
                        c.confidence_threshold,
                        run.threshold,
                        configured.clone(),
                    ),
                    href: format!("/benchmark/tune?model={}", encode_uri_component(&r.model)),
                }
            });
            let mut devices = model_device_choices(snap, m.device.as_deref(), &global);
            annotate_model_devices(&mut devices, c, m, &sel, run.device.as_deref(), facts);
            // The cell follows the selected option's device.
            let threshold_key = devices
                .iter()
                .find(|d| d.selected)
                .map(|d| d.key.clone())
                .unwrap_or_default();
            let cell = live::ThresholdCell::new(m, c.confidence_threshold, &threshold_key);
            let effective = thr(cell.effective());
            let best_threshold = facts.and_then(|f| {
                let t = if threshold_key.is_empty() {
                    f.best_threshold?
                } else {
                    f.best_on(&threshold_key)?
                };
                let t = thr(t);
                let state = if t != effective {
                    None
                } else if run.threshold == Some(t) {
                    Some("in use")
                } else {
                    Some("set")
                };
                Some((format!("{t:.2}"), f.objective.clone(), state))
            });
            let own = m
                .confidence_threshold
                .map(live::fmt_thr)
                .unwrap_or_default();
            let threshold = if threshold_key.is_empty() {
                own.clone()
            } else {
                cell.profile.map(live::fmt_thr).unwrap_or_default()
            };
            let exists = c.data_path(&m.path).is_file();
            // Missing, or from another version (the old RF-DETR large download).
            let needs_export = crate::resources::export::pending_export(&c.data_path(&m.path))
                .map(|r| r.id.to_string());
            let license = m
                .name
                .as_deref()
                .and_then(crate::resources::catalog::model)
                .or_else(|| {
                    m.path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .and_then(crate::resources::catalog::model)
                })
                .map(|r| r.license);
            ModelSelectRow {
                devices,
                license,
                night_models: night_model_choices(&c.models, i),
                night_threshold: m.night_threshold.map(live::fmt_thr).unwrap_or_default(),
                night_self: m.night_model.is_none() && m.night_threshold.is_some(),
                object_filter: object_filter_cell(m.object_filter.as_deref()).0,
                object_filter_text: object_filter_cell(m.object_filter.as_deref()).1,
                key,
                family: m.family.to_string(),
                path: m.path.display().to_string(),
                file_name: m
                    .path
                    .file_name()
                    .map(|f| f.to_string_lossy().into_owned())
                    .unwrap_or_else(|| m.path.display().to_string()),
                exists,
                needs_export,
                enabled: m.enabled,
                is_default: default == Some(i),
                threshold,
                threshold_placeholder: cell.placeholder(),
                threshold_fallback: live::fmt_thr(cell.fallback),
                threshold_fallback_source: cell.fallback_source,
                threshold_key,
                default_threshold: own,
                profiles: m
                    .device_thresholds
                    .iter()
                    .map(|(d, t)| (d.clone(), live::fmt_thr(*t)))
                    .collect(),
                running_threshold: run.threshold.map(|t| format!("{t:.2}")).unwrap_or_default(),
                // Running is said of enabled models only (a disabled one runs nowhere).
                running_detail: run
                    .detail
                    .clone()
                    .filter(|_| m.enabled && run.state_class == "fail"),
                running: if m.enabled { run.text } else { String::new() },
                running_class: run.state_class,
                pending: pending.for_model(&name).to_vec(),
                bench: hint,
                best_threshold,
                name,
            }
        })
        .collect();
    // Enabled models first, each group in config order (a stable sort).
    rows.sort_by_key(|r| !r.enabled);
    rows
}

pub(super) struct LevelChoice {
    pub(super) value: &'static str,
    pub(super) selected: bool,
}

/// An option of the "Time zone" dropdown.
struct TimezoneChoice {
    value: String,
    label: String,
    selected: bool,
}

/// Time zones offered by the dropdown: `(timezone value, label)`.
const TIMEZONES: &[(&str, &str)] = &[
    ("local", "Local (this computer's time zone)"),
    ("utc", "UTC"),
    ("America/Los_Angeles", "Pacific (Los Angeles)"),
    ("America/Denver", "Mountain (Denver)"),
    ("America/Phoenix", "Arizona (Phoenix, no DST)"),
    ("America/Chicago", "Central (Chicago)"),
    ("America/New_York", "Eastern (New York)"),
    ("America/Halifax", "Atlantic (Halifax)"),
    ("America/Anchorage", "Alaska (Anchorage)"),
    ("Pacific/Honolulu", "Hawaii (Honolulu)"),
    ("America/Sao_Paulo", "Brazil (Sao Paulo)"),
    ("Europe/London", "UK (London)"),
    ("Europe/Berlin", "Central Europe (Berlin)"),
    ("Europe/Helsinki", "Eastern Europe (Helsinki)"),
    ("Asia/Kolkata", "India (Kolkata)"),
    ("Asia/Shanghai", "China (Shanghai)"),
    ("Asia/Tokyo", "Japan (Tokyo)"),
    ("Australia/Sydney", "Australia East (Sydney)"),
    ("Pacific/Auckland", "New Zealand (Auckland)"),
];

/// The dropdown's options with `current` selected. A value not in [`TIMEZONES`] (an offset or
/// another IANA name set in the config file, or a rejected submission) is kept as a first
/// "Custom" option so saving the page does not change it.
fn timezone_choices(current: &str) -> Vec<TimezoneChoice> {
    let current = current.trim();
    let current = if current.is_empty() { "local" } else { current };
    let mut out: Vec<TimezoneChoice> = TIMEZONES
        .iter()
        .map(|&(value, label)| TimezoneChoice {
            value: value.to_string(),
            label: label.to_string(),
            selected: value.eq_ignore_ascii_case(current),
        })
        .collect();
    if !out.iter().any(|t| t.selected) {
        out.insert(
            0,
            TimezoneChoice {
                value: current.to_string(),
                label: format!("Custom: {current}"),
                selected: true,
            },
        );
    }
    out
}

/// The API token card (scripts and Prometheus, `Authorization: Bearer` over HTTPS). Never the
/// token itself.
pub(super) struct TokenPanel {
    /// Where the file is.
    path: String,
    /// The command that prints it on the server.
    command: crate::cli::shown::ShownCommand,
    /// The Rotate button: only for a browser on the server itself ([`super::direct_local`]).
    can_rotate: bool,
}

impl TokenPanel {
    fn of(state: &AppState, can_rotate: bool) -> Self {
        Self {
            path: crate::admin_token::path_in(state.auth.data_root())
                .display()
                .to_string(),
            command: crate::admin_token::read_command(&state.config_path),
            can_rotate,
        }
    }
}

/// The card for this request.
fn token_panel(
    state: &AppState,
    peer: Option<SocketAddr>,
    headers: &HeaderMap,
) -> Option<TokenPanel> {
    Some(TokenPanel::of(state, super::direct_local(peer, headers)))
}

/// The Config page after an account change, at the Accounts card
/// ([`super::accounts`]): `signed` is marked "you" there.
pub(super) fn accounts_result(
    state: &AppState,
    signed: &super::auth::SignedIn,
    peer: Option<SocketAddr>,
    headers: &HeaderMap,
    message: Option<String>,
    error: Option<String>,
) -> Response {
    let mut t = config_template_at(state, message, error, None, "accounts");
    t.token_panel = token_panel(state, peer, headers);
    t.accounts.signed_in(Some(signed));
    render(&t)
}

/// The Config page as `GET /config` renders it, with `edit` applied to its Accounts card first
/// (tests: what the template does with any name).
#[cfg(test)]
pub(super) fn page_with_accounts(
    state: &AppState,
    edit: impl FnOnce(&mut super::accounts::AccountsPanel),
) -> String {
    let mut t = config_template(state, None, None, None);
    edit(&mut t.accounts);
    t.render().expect("the Config page renders")
}

/// The Config page after a rotation, at the API token card. Only this machine gets here.
pub(super) fn token_result(
    state: &AppState,
    message: Option<String>,
    error: Option<String>,
) -> Response {
    let mut t = config_template_at(state, message, error, None, "admin-token");
    t.token_panel = Some(TokenPanel::of(state, true));
    render(&t)
}

#[derive(Template)]
#[template(path = "config.html")]
pub(super) struct ConfigTemplate {
    page: Page,
    config_path: String,
    c: ConfigView,
    /// Enabled models first ([`model_choices`]).
    models: Vec<ModelSelectRow>,
    /// Disabled models, hidden behind "Show N disabled models" while any model is enabled
    /// (0 = nothing hidden; their fields still post, Save is unchanged).
    models_off: usize,
    log_levels: Vec<LevelChoice>,
    timezones: Vec<TimezoneChoice>,
    device_choices: Vec<DeviceChoice>,
    message: Option<String>,
    error: Option<String>,
    /// The API token card (Accounts tab): set where the peer is known ([`token_panel`]).
    token_panel: Option<TokenPanel>,
    /// The Accounts card (Accounts tab); "you" is marked where the handler knows who is signed in.
    accounts: super::accounts::AccountsPanel,
    /// Resources card, grouped (Runtimes, GPU libraries, Models by family).
    pub(super) resource_groups: Vec<crate::resources::status::ResourceGroup>,
    /// Model files in `models_dir` that no config entry uses.
    pub(super) local_models: Vec<crate::resources::status::LocalModel>,
    /// Families of the "Add a model by path" form.
    family_choices: Vec<FamilyChoice>,
    /// Resolved data root (relative model paths are under it).
    data_root: String,
    /// The program's directory (the default data root; relative runtime dirs are under it).
    exe_dir: String,
    /// Placeholder of the model path field: a file under `models_dir` with this OS's separators
    /// (where Browse starts).
    model_path_example: String,
    resources_enabled: bool,
    /// Resolved `models_dir` (where exported models go).
    models_dir: String,
    /// Where the model export toolchain lives (`<data root>/tools`).
    tools_dir: String,
    /// License notices of the export recipes, shown with the export group.
    export_notice: String,
    force_cpu_note: Option<String>,
    /// One line about the `benchmark` config section and the last results.
    bench_summary: String,
    /// Config revision the page was rendered from.
    revision: u64,
    /// Global confidence threshold (placeholder of the per-model inputs).
    global_threshold: String,
    /// What a restart would apply (all reasons).
    pending: Vec<String>,
    /// *Restart server* applies one of `pending`: its buttons show.
    restart_helps: bool,
    /// Where `message` / `error` are shown: "" (top), "models", "server", "resources",
    /// "admin-token", "accounts" or "resources-row" (in the row of resource `at_row`). The forms post to their section's
    /// `#fragment`, so a no-JS answer lands there.
    pub(super) at: &'static str,
    pub(super) at_row: String,
}

/// When a change of a global config field takes effect, as the Server tab's badges say it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ApplyWhen {
    /// Live: [`crate::config_merge::live_global`].
    Now,
    /// A server restart (a new registry generation) applies it.
    Restart,
    /// Only a restart of the process applies it (the listeners, the log file, the runtime
    /// libraries).
    Process,
}

impl ApplyWhen {
    pub(super) fn of(key: &str) -> Self {
        if crate::config_merge::live_global(key) {
            Self::Now
        } else if crate::config_merge::needs_process(key) {
            Self::Process
        } else {
            Self::Restart
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Self::Now => "<span class=\"tag now\">applies on save</span>",
            Self::Restart => "<span class=\"tag restart\">applies after restart</span>",
            Self::Process => "<span class=\"tag restart\">applies after a process restart</span>",
        }
    }
}

/// The badge of comma-separated global config `keys` when they all take effect alike, else
/// "" (a group of mixed fields shows a badge on each field instead).
pub(super) fn when_badge(keys: &str) -> &'static str {
    let mut it = keys.split(',').map(str::trim).filter(|k| !k.is_empty());
    let Some(first) = it.next().map(ApplyWhen::of) else {
        return "";
    };
    if it.all(|k| ApplyWhen::of(k) == first) {
        first.tag()
    } else {
        ""
    }
}

impl ConfigTemplate {
    /// Server tab badge of a group or a field (static HTML; see [`when_badge`]).
    fn badge(&self, keys: &str) -> &'static str {
        when_badge(keys)
    }

    /// A description the Resources card shows as one clamped line plus More (CSS cuts the line;
    /// opening it shows the whole text).
    fn long_desc(&self, text: &str) -> bool {
        text.chars().count() > DESCRIPTION_LINE
    }
}

/// Longest resource description shown without More on the Resources card (the benchmark image
/// sets' run to several hundred characters).
const DESCRIPTION_LINE: usize = 140;

/// One `<option>` of the Device select.
#[derive(Debug, Clone, Default)]
struct DeviceChoice {
    value: String,
    label: String,
    selected: bool,
    disabled: bool,
    /// Per-model Device select only (else empty): the canonical device the option resolves to
    /// for this model (`data-key`; "" = none), its confidence profile (`data-thr`, "" = none),
    /// where the threshold on it comes from (`data-src`: "profile", "model default 0.38",
    /// "global 0.50") and the benchmark's best threshold on it (`data-bench`, "" = none).
    key: String,
    thr: String,
    src: String,
    bench: String,
}

/// Options for the Device select: `auto` first, then every runnable option, then the ones that
/// cannot run (disabled, with the reason). The current value is always present; when it is not
/// runnable it stays enabled so saving the form does not silently change it.
fn device_choices(snap: &DevicesSnapshot, current: &str, gpu_index: &str) -> Vec<DeviceChoice> {
    let parsed = spec::parse(current).ok();
    let gpu_index = gpu_index.trim().parse::<u32>().unwrap_or(0);
    let is_current = |d: &crate::backend::spec::Device| match parsed {
        Some(DeviceSpec::Device(p)) => p == *d || p.with_default_index(gpu_index) == *d,
        _ => false,
    };
    let mut out = vec![DeviceChoice {
        value: "auto".to_string(),
        label: format!("Auto \u{2014} currently: {}", snap.auto_pick_label()),
        selected: matches!(parsed, Some(DeviceSpec::Auto)),
        disabled: false,
        ..Default::default()
    }];
    let (ok, bad): (Vec<_>, Vec<_>) = snap.selection.options.iter().partition(|o| o.runnable);
    for o in ok {
        out.push(DeviceChoice {
            value: o.spec.to_string(),
            label: format!("{} \u{2014} {}", o.spec, o.label),
            selected: is_current(&o.spec),
            disabled: false,
            ..Default::default()
        });
    }
    // Downloadable options are selectable (the download itself is started from the Resources
    // card / `fetch`; until it is installed the model falls back as usual). So are those that only
    // wait for a restart of the process: choosing one is what makes the next process load it.
    let (later, bad): (Vec<_>, Vec<_>) = bad
        .into_iter()
        .partition(|o| o.is_downloadable() || o.after_restart);
    for o in later {
        let summary = match &o.download {
            Some(d) => d.summary.as_str(),
            None => o.reason.as_deref().unwrap_or_default(),
        };
        out.push(DeviceChoice {
            value: o.spec.to_string(),
            label: format!("{} \u{2014} {summary}", o.spec),
            selected: is_current(&o.spec),
            disabled: false,
            ..Default::default()
        });
    }
    for o in bad {
        let selected = is_current(&o.spec);
        out.push(DeviceChoice {
            value: o.spec.to_string(),
            label: format!(
                "{} \u{2014} not available: {}",
                o.spec,
                o.reason.as_deref().unwrap_or("not runnable")
            ),
            selected,
            disabled: !selected,
            ..Default::default()
        });
    }
    if !out.iter().any(|c| c.selected) {
        out.push(DeviceChoice {
            value: current.trim().to_string(),
            label: format!("{} \u{2014} not a known option", current.trim()),
            selected: true,
            disabled: false,
            ..Default::default()
        });
    }
    out
}

/// The "About exports" notice, derived from the catalog so a new recipe or a restrictive model
/// license cannot be left out: the notice of every [`ExportRecipe`] an exportable model uses
/// (catalog order), then each non-commercial / personal-use license with the models under it.
///
/// [`ExportRecipe`]: crate::resources::catalog::ExportRecipe
pub(super) fn export_notice() -> String {
    use crate::resources::catalog;
    let mut recipes: Vec<catalog::ExportRecipe> = Vec::new();
    let mut restricted: Vec<(&'static str, Vec<&'static str>)> = Vec::new();
    for res in catalog::all() {
        let Some(recipe) = catalog::export_recipe(res) else {
            continue;
        };
        if !recipes.contains(&recipe) {
            recipes.push(recipe);
        }
        let license = res.license.to_ascii_lowercase();
        if license.contains("non-commercial") || license.contains("personal use") {
            let name = res.model_name().unwrap_or(res.title);
            match restricted.iter_mut().find(|(l, _)| *l == res.license) {
                Some((_, names)) => names.push(name),
                None => restricted.push((res.license, vec![name])),
            }
        }
    }
    let mut parts: Vec<String> = recipes.iter().map(|r| r.notice().to_string()).collect();
    for (license, names) in restricted {
        parts.push(format!("{}: {license}.", names.join(", ")));
    }
    parts.join(" ")
}

pub(super) fn config_template(
    state: &AppState,
    message: Option<String>,
    error: Option<String>,
    submitted: Option<&HashMap<String, String>>,
) -> ConfigTemplate {
    sync_config(state);
    let snap = devices_snapshot(state);
    let bench = live::bench_summary(&crate::benchmark::results_path(&state.config_path));
    let (revision, cfg) = state.config.snapshot();
    let mut c = ConfigView::from_config(&cfg);
    let models = model_choices(&cfg, &snap, state, (*bench).as_ref());
    if let Some(form) = submitted {
        c.overlay(form);
    }
    let log_levels = level_choices(&c.log_level);
    let timezones = timezone_choices(&c.timezone);
    let device_choices = device_choices(&snap, &c.device, &c.gpu_index);
    let resource_groups = crate::resources::status::grouped(
        crate::resources::status::rows(state.resources.as_ref(), &cfg),
        crate::resources::status::export_group_note(&cfg),
    );
    let local_models = crate::resources::status::local_models(state.resources.as_ref(), &cfg);
    let models_path = cfg.data_path(&cfg.models_dir);
    let model_path_example = models_path
        .join("my-rfdetr")
        .join("inference_model.onnx")
        .display()
        .to_string();
    let models_dir = models_path.display().to_string();
    let force_cpu_note = force_cpu_note(&cfg, &snap);
    let tools_dir = cfg
        .data_root()
        .join(crate::resources::export::TOOLS_DIR)
        .display()
        .to_string();
    let bench_summary = {
        let b = &cfg.benchmark;
        let datasets: Vec<String> = b.datasets.iter().map(|d| d.label()).collect();
        let plural = |n: usize, one: &str, many: &str| {
            if n == 1 {
                format!("1 {one}")
            } else {
                format!("{n} {many}")
            }
        };
        let last = match (*bench).as_ref() {
            Some(r) => {
                let when = chrono::DateTime::parse_from_rfc3339(&r.timestamp)
                    .map(crate::clock::display)
                    .unwrap_or_else(|_| r.timestamp.clone());
                format!(
                    "Last benchmark: {}, {when}.",
                    plural(r.count, "model", "models")
                )
            }
            None => "No benchmark results yet.".to_string(),
        };
        let images = if b.max_images_per_dataset == 0 {
            "all images".to_string()
        } else {
            plural(b.max_images_per_dataset, "image", "images")
        };
        format!(
            "{last} Defaults: {}; {images} per dataset; {} per image; accuracy is {:.0}% of the grade.",
            if datasets.is_empty() {
                "no datasets".to_string()
            } else {
                datasets.join(", ")
            },
            plural(b.repeat_per_image, "timed run", "timed runs"),
            b.weights.accuracy_share() * 100.0
        )
    };
    let (pending, restart_helps) = {
        let p = crate::config_merge::pending(&state.running(), &cfg);
        let mut all = p.global.clone();
        for m in &cfg.models {
            for r in p.for_model(&m.effective_name()) {
                all.push(format!("{}: {r}", m.effective_name()));
            }
        }
        all.extend(p.process.iter().cloned());
        (all, p.server_restart_helps())
    };
    // Hidden only beside an enabled model: with none, every row shows.
    let models_off = if models.iter().any(|m| m.enabled) {
        models.iter().filter(|m| !m.enabled).count()
    } else {
        0
    };
    ConfigTemplate {
        models_off,
        bench_summary,
        resource_groups,
        local_models,
        family_choices: family_choices(),
        data_root: cfg.data_root().display().to_string(),
        exe_dir: crate::exe_dir().display().to_string(),
        model_path_example,
        models_dir,
        tools_dir,
        export_notice: export_notice(),
        force_cpu_note,
        resources_enabled: state.resources.is_some(),
        page: Page::new("config"),
        config_path: state.config_path.display().to_string(),
        c,
        models,
        log_levels,
        timezones,
        device_choices,
        message,
        error,
        token_panel: None,
        accounts: super::accounts::AccountsPanel::of(state),
        revision,
        global_threshold: format!(
            "{:.2}",
            crate::config::round_threshold_f64(cfg.confidence_threshold)
        ),
        pending,
        restart_helps,
        at: "",
        at_row: String::new(),
    }
}

/// [`config_template`] with the message shown in section `at` (see [`ConfigTemplate::at`]).
fn config_template_at(
    state: &AppState,
    message: Option<String>,
    error: Option<String>,
    submitted: Option<&HashMap<String, String>>,
    at: &'static str,
) -> ConfigTemplate {
    let mut t = config_template(state, message, error, submitted);
    t.at = at;
    t
}

pub(super) async fn config_page(
    State(state): State<Arc<AppState>>,
    signed: Option<Extension<super::auth::SignedIn>>,
    peer: Result<ConnectInfo<SocketAddr>, ExtensionRejection>,
    headers: HeaderMap,
) -> Response {
    let peer = peer.ok().map(|c| c.0);
    blocking(move || {
        let mut t = config_template(&state, None, None, None);
        t.token_panel = token_panel(&state, peer, &headers);
        t.accounts.signed_in(signed.as_ref().map(|e| &e.0));
        render(&t)
    })
    .await
}

/// Apply `edit` to the current config through the config store (one writer for everything:
/// it bumps the revision and logs the change under `source`), write the file and apply what
/// can be applied now ([`apply_config`](super::apply::apply_config): live settings, per-model reloads, the log level).
/// Returns the message for the page ("Applied now: ...", "reloading x on y", "restart to
/// apply ...").
pub(super) fn save_config(
    state: &AppState,
    source: &str,
    edit: impl FnOnce(&mut Config) -> anyhow::Result<()>,
) -> anyhow::Result<String> {
    // Write and apply under the apply lock: another applier (a page's config sync, the runner
    // after a restart) could otherwise apply this edit in between, and the message below would
    // miss what it reloaded ("Saved." without "Loading x on y; stopping z.").
    let (up, applied) = {
        let held = state.apply_lock.lock_recover();
        let up = state.config.update(source, edit)?;
        // Also applies a change picked up from the file before the edit.
        (up, apply_config_locked(state, held))
    };
    if !up.changed {
        // Not "the file has these values": it may be one the service does not use.
        let mut msg = "No changes: the service already uses these values.".to_string();
        if state.config.file_error().is_some() {
            msg.push_str(&format!(
                " The config file {} was left as it is, and the service still cannot use it.",
                state.config_path.display()
            ));
        }
        return Ok(msg);
    }
    info!(path = %state.config_path.display(), revision = up.revision, source, "config saved from the web UI");
    let mut msg = format!("Saved to {}.", state.config_path.display());
    if let Some(r) = &up.kept {
        msg.push_str(&format!(" {}", r.line()));
    }
    let live = up.record.as_ref().map(|r| r.live.clone());
    let live = live.unwrap_or_default();
    if !live.is_empty() {
        msg.push_str(&format!(" Applied now: {}.", live.join(", ")));
    }
    if let Some(text) = applied.describe() {
        msg.push(' ');
        msg.push_str(&text);
    }
    let mut pending = crate::config_merge::pending(&state.running(), &state.config_read());
    if applied.to_load.is_some() {
        // The server restarts by itself, from the config just saved: that applies these too.
        pending.global.clear();
        pending.models.clear();
    }
    if pending.restart_needed() {
        msg.push(' ');
        msg.push_str(pending.what_to_do());
    }
    Ok(msg)
}

/// The end of a refused save's message: what to correct (`which`: "value"), unless the config file
/// itself is why nothing was saved; that error says what to do.
fn what_to_correct(e: &anyhow::Error, which: &str) -> String {
    if e.is::<crate::config_store::NotSaved>() || e.is::<crate::config_file::LockBusy>() {
        ".".to_string()
    } else {
        format!(". Correct that {which} and save again.")
    }
}

/// Validate and save the form, as submitted (last write wins; the change log records what
/// changed). Changes apply at once where they can ([`apply_config`](super::apply::apply_config): live settings, per-model
/// reloads, the log level); runtime-level settings on restart. `default_model` and the
/// `enabled` flags are only changed when the form carries them (the page's main form does
/// not; the Models card posts to `/config/models`). Clients that send
/// `Accept: application/json` get JSON.
pub(super) async fn config_submit(
    State(state): State<Arc<AppState>>,
    signed: Option<Extension<super::auth::SignedIn>>,
    peer: Result<ConnectInfo<SocketAddr>, ExtensionRejection>,
    headers: HeaderMap,
    posted: Result<Form<Vec<(String, String)>>, FormRejection>,
) -> Response {
    let peer = peer.ok().map(|c| c.0);
    blocking(move || {
        let json = wants_json(&headers);
        let pairs = match posted {
            Ok(Form(f)) => f,
            Err(e) => {
                let (status, why) = form::rejected(e).into_parts();
                let msg = format!("Not saved: {why}.");
                if json {
                    return json_error(status, msg);
                }
                return render(&config_template(&state, None, Some(msg), None));
            }
        };
        let form: HashMap<String, String> = pairs.into_iter().collect();
        let edit = |c: &mut Config| {
            let before = c.clone();
            live::server_form_edit(c, &form)?;
            check_new_model_paths(&before, c, super::browse::allowed_or_missing_inside_roots)
        };
        match save_config(&state, "config page", edit) {
            Ok(msg) => {
                // A device change to an option that needs a download was queued by
                // `apply_config`: the model serves on what it can meanwhile; an installed runtime
                // starts a new generation (runtime libraries load once per generation).
                if json {
                    return live::saved_json(&state, msg, false);
                }
                let mut t = config_template_at(&state, Some(msg), None, None, "server");
                t.token_panel = token_panel(&state, peer, &headers);
                t.accounts.signed_in(signed.as_ref().map(|e| &e.0));
                render(&t)
            }
            Err(e) => {
                warn!("rejected config form: {e:#}");
                let msg = format!("Not saved: {e:#}{}", what_to_correct(&e, "value"));
                if json {
                    return json_error(StatusCode::BAD_REQUEST, msg);
                }
                let mut t = config_template_at(&state, None, Some(msg), Some(&form), "server");
                t.token_panel = token_panel(&state, peer, &headers);
                t.accounts.signed_in(signed.as_ref().map(|e| &e.0));
                render(&t)
            }
        }
    })
    .await
}

/// Model files typed into the models JSON editor: every `path` / `classes` that is new or
/// changed against `before` ([`crate::config_form::new_model_paths`]) must pass `allowed`
/// (the server's [`super::browse::allowed_or_missing_inside_roots`]: inside the browsable
/// folders, even when not downloaded yet, or covered by a recent native pick), like the
/// "Add a model by path" form. It is checked against the roots of the saved config and of the
/// edited one (a `models_dir` changed in the same post), and resolved under the edited
/// config's data root. A new `classes` must also be a classes file
/// ([`crate::config_form::check_new_classes`]). Unchanged entries are never re-checked.
fn check_new_model_paths<E>(
    before: &Config,
    after: &Config,
    mut allowed: impl FnMut(&Config, &str) -> Result<PathBuf, E>,
) -> anyhow::Result<()> {
    for n in crate::config_form::new_model_paths(before, after) {
        let full = after.data_path(&n.path).display().to_string();
        if allowed(before, &full).is_err() && allowed(after, &full).is_err() {
            anyhow::bail!(
                "models: the {} of model '{}' ({}) is outside the folders this page may use \
                 (the data root {}, the models folder, the download folder and your home \
                 folder); choose the file with Browse... under Add a model by path (or move \
                 it into the models folder) and save again",
                n.field,
                n.model,
                n.path.display(),
                after.data_root().display()
            );
        }
    }
    crate::config_form::check_new_classes(before, after)
}

/// The Models card: `enabled` (repeated, one per checked model), `default_model` (radio),
/// `device.<name>` / `threshold.<name>` ("" = global) and `action` (`save` or `restart`). Saves like `config_submit` (a changed model reloads on its
/// own: "reloading <model> on <device>"); `restart` then restarts like `POST /config/restart`.
pub(super) async fn config_models(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    posted: Result<Form<Vec<(String, String)>>, FormRejection>,
) -> Response {
    blocking(move || {
        let json = wants_json(&headers);
        let fields = match posted {
            Ok(Form(f)) => f,
            Err(e) => {
                let (status, why) = form::rejected(e).into_parts();
                let msg = format!("Not saved: {why}.");
                if json {
                    return json_error(status, msg);
                }
                return render(&config_template(&state, None, Some(msg), None));
            }
        };
        let restart = form::all(&fields, "action").contains(&"restart");
        let result = save_config(&state, "config page (Models card)", |c| {
            live::models_card_edit(c, &fields)
        });
        match result {
            Ok(msg) if restart => {
                if json {
                    schedule_restart(&state);
                    return live::saved_json(&state, msg, true);
                }
                restart_response(&state, "models")
            }
            Ok(msg) if json => live::saved_json(&state, msg, false),
            Ok(msg) => render(&config_template_at(&state, Some(msg), None, None, "models")),
            Err(e) => {
                warn!("rejected models selection: {e:#}");
                let msg = format!("Models not saved: {e:#}{}", what_to_correct(&e, "entry"));
                if json {
                    return json_error(StatusCode::BAD_REQUEST, msg);
                }
                render(&config_template_at(&state, None, Some(msg), None, "models"))
            }
        }
    })
    .await
}

/// `POST /v1/models/remove` (`name`): the Models card's Remove. Drops the config entry of a
/// disabled model, saves like the other writers, then deletes its files when they are ours
/// (inside the models folder, not a catalog model, not used by another entry).
/// 404 for an unknown name, 409 for an enabled model. JSON unless the client asks for HTML
/// (then the config page at the Models card).
pub(super) async fn config_models_remove(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    posted: Result<Form<Vec<(String, String)>>, FormRejection>,
) -> Response {
    blocking(move || {
        use crate::resources::actions::{ActionError, remove_config_entry};
        let html = wants_html(&headers);
        let name = match posted {
            Ok(Form(f)) => form::field(&f, "name")
                .map(str::to_string)
                .ok_or_else(|| form::missing("name")),
            Err(e) => Err(form::rejected(e)),
        };
        let result = match name {
            Err(e) => Err(ActionError::BadRequest(e.into_parts().1)),
            Ok(name) => {
                let mut outcome = None;
                save_config(&state, "config page (remove model entry)", |c| {
                    outcome = Some(remove_config_entry(c, &name).map_err(|e| anyhow::anyhow!(e))?);
                    Ok(())
                })
                .map(|msg| {
                    // Files go only once the entry is saved out of the config.
                    let mut done = outcome
                        .as_ref()
                        .map(|o| o.delete_files())
                        .unwrap_or_default();
                    // Its benchmark results go too (the Benchmark page lists what they hold).
                    if let Some(o) = &outcome {
                        let results = crate::benchmark::results_path(&state.config_path);
                        let keep = crate::benchmark::forget::configured_names(&state.config_read());
                        match crate::benchmark::forget::forget_model(&results, &o.name, &keep) {
                            Ok(f) if f.any() => done.push_str(" and dropped its benchmark results"),
                            Ok(_) => {}
                            Err(e) => {
                                warn!("benchmark results of '{}' not dropped: {e:#}", o.name);
                                done.push_str(&format!(
                                    "; its benchmark results stay ({e:#}): remove them on the \
                                     Benchmark page"
                                ));
                            }
                        }
                    }
                    format!("{done}. {msg}")
                })
                .map_err(|e| match e.downcast::<ActionError>() {
                    Ok(a) => a,
                    Err(e) => ActionError::Failed(format!("{e:#}")),
                })
            }
        };
        match result {
            Ok(msg) if html => render(&config_template_at(&state, Some(msg), None, None, "models")),
            Ok(msg) => live::saved_json(&state, msg, false),
            Err(e) => {
                warn!("model entry not removed: {e}");
                let msg = format!("Not removed: {e}.");
                if html {
                    return render(&config_template_at(&state, None, Some(msg), None, "models"));
                }
                json_error(
                    StatusCode::from_u16(e.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
                    msg,
                )
            }
        }
    })
    .await
}

#[derive(Template)]
#[template(path = "message.html")]
pub(super) struct MessageTemplate {
    pub(super) page: Page,
    pub(super) heading: String,
    pub(super) message: String,
    pub(super) refresh_secs: u32,
    pub(super) refresh_url: String,
    /// The server is restarting: poll until it answers, then go to `refresh_url` (the meta
    /// refresh stays as the no-JS fallback).
    pub(super) restarting: bool,
    /// Config-store generation when the restart was requested; the page waits until
    /// `/v1/config` reports another one (the listener stays up across a restart).
    pub(super) generation: u64,
    /// The process's start (`ConfigStore::epoch`): a process that restarts answers generation 1
    /// again, so the page waits for another generation or another epoch (QA-113).
    pub(super) epoch: u64,
}

/// Ends this generation: the run loop (`runner`) reloads the config file, starts the next
/// generation and swaps it in; the listener stays up and the old workers stop once their
/// requests have drained.
/// `back` (query): the Config page section to return to (`models`, `server`, `restart`).
pub(super) async fn config_restart(
    State(state): State<Arc<AppState>>,
    query: Result<Query<HashMap<String, String>>, QueryRejection>,
) -> Response {
    let back = query
        .ok()
        .and_then(|Query(q)| q.get("back").cloned())
        .unwrap_or_default();
    restart_response(&state, &back)
}

/// Cancel this generation's restart token shortly (so the reply gets out) and render the
/// "Restarting" page, which returns to the Config page's section `back` (when known).
fn restart_response(state: &AppState, back: &str) -> Response {
    let mut url = "/config".to_string();
    if matches!(back, "models" | "server" | "restart" | "resources") {
        url.push_str(&format!("#at-{back}"));
        if back == "resources" {
            url = "/config#resources".into();
        }
    }
    restart_response_to(
        state,
        "The server is reloading its config and recompiling the enabled models. This page \
         reloads as soon as the server answers again."
            .into(),
        url,
    )
}

/// Cancel this generation's restart token after [`RESTART_DELAY`] (so the reply gets out).
pub(super) fn schedule_restart(state: &AppState) {
    info!("restart requested from the web UI");
    let token = state.restart.clone();
    tokio::spawn(async move {
        tokio::time::sleep(RESTART_DELAY).await;
        token.cancel();
    });
}

/// Restart, showing `message`, then go to `url`.
fn restart_response_to(state: &AppState, message: String, url: String) -> Response {
    schedule_restart(state);
    render(&MessageTemplate {
        page: Page::new("config"),
        heading: "Restarting\u{2026}".into(),
        message,
        refresh_secs: 5,
        refresh_url: url,
        restarting: true,
        generation: state.config.generation(),
        epoch: state.config.epoch(),
    })
}

/// `level` from the urlencoded body or the query string. Saved as `log_level` in the config file and
/// applied at once through the tracing reload handle. Browsers (Accept:
/// text/html) get the config page back, other clients JSON.
pub(super) async fn config_loglevel(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    query: Result<Query<HashMap<String, String>>, QueryRejection>,
    posted: Result<Form<HashMap<String, String>>, FormRejection>,
) -> Response {
    blocking(move || {
        let level = posted
            .ok()
            .and_then(|Form(f)| form::field_in(&f, "level").map(str::to_string))
            .or_else(|| {
                let Query(q) = query.ok()?;
                form::field_in(&q, "level").map(str::to_string)
            });
        let result = (|| -> anyhow::Result<LogLevel> {
            let raw =
                level.ok_or_else(|| anyhow::anyhow!(form::missing("level").into_parts().1))?;
            let level: LogLevel = raw.parse()?;
            // Nothing is saved when live control is unavailable, and nothing is applied when the save
            // fails, so "not changed" is true (QA-093).
            if state.log_reload.is_none() {
                anyhow::bail!(
                    "runtime log level control is not available in this process (logging was set up \
                     elsewhere); set log_level in the config file and restart"
                );
            }
            state.config.update("log level", |c| {
                c.log_level = level;
                Ok(())
            })?;
            Ok(level)
        })();
        // The log follows the store, never `level`: a restart meanwhile does the same, so neither
        // undoes the other.
        let result = match (result, &state.log_reload) {
            (Ok(level), Some(log)) => log.follow(&state.config).map(|()| level).map_err(|e| {
                format!("Log level {} saved, but not applied: {e:#}", level.as_str())
            }),
            (r, _) => r.map_err(|e| format!("Log level not changed: {e:#}")),
        };
        let html = wants_html(&headers);
        match result {
            Ok(level) => {
                info!(level = level.as_str(), "log level changed from the web UI");
                let msg = format!("Log level set to {} and saved.", level.as_str());
                if html {
                    render(&config_template(&state, Some(msg), None, None))
                } else {
                    Json(
                    serde_json::json!({ "success": true, "message": msg, "level": level.as_str() }),
                )
                .into_response()
                }
            }
            Err(msg) => {
                if html {
                    render(&config_template(&state, None, Some(msg), None))
                } else {
                    json_fail(StatusCode::BAD_REQUEST, msg)
                }
            }
        }
    })
    .await
}

#[cfg(test)]
mod tests;
