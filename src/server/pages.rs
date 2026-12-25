//! Read-only pages and assets: welcome, stats, test, logs, static files, fallback.

use super::answer::json_error;
use super::config_page::LevelChoice;
use super::detect::{Upload, new_request_id, parse_detection_body, run_detection};
use super::devices::{devices_snapshot, force_cpu_note, profile_view};
use super::{AppState, blocking, default_name, form, render, state_view, state_view_with};
use crate::config::LogLevel;
use crate::metrics::{DropReason, Histogram};
use crate::registry::ModelRegistry;
use crate::resources::catalog::ResourceKind;
use crate::server::page::Page;
use crate::startup::ModelState;
use crate::sync::RwLockExt;
use crate::worker::WorkerHandle;
use askama::Template;
use axum::Json;
use axum::extract::rejection::QueryRejection;
use axum::extract::{Path, Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

const CSS: &str = "text/css; charset=utf-8";
const JS: &str = "text/javascript; charset=utf-8";

/// The text of `assets/<file>` in a release build. A debug build embeds nothing: `include_str!`
/// alone makes cargo recompile the crate when the file changes, however the body is used, so the
/// embedded copy has to go for a page edit to need no rebuild ([`static_body`] reads the file).
#[cfg(not(debug_assertions))]
macro_rules! embedded {
    ($file:literal) => {
        include_str!(concat!("../../assets/", $file))
    };
}

#[cfg(debug_assertions)]
macro_rules! embedded {
    ($file:literal) => {
        ""
    };
}

macro_rules! asset {
    ($file:literal, $content_type:expr) => {
        ($file, $content_type, embedded!($file))
    };
}

/// Files served under `/static/<name>`: name, Content-Type, embedded body (empty in a debug
/// build, use [`static_body`]). Every page script lives here (the CSP allows `script-src 'self'`
/// only: no inline scripts, handlers or style attributes); pages pass server values through
/// `data-*` attributes.
pub(super) static STATIC_FILES: &[(&str, &str, &str)] = &[
    asset!("style.css", CSS),
    asset!("theme.js", JS),
    asset!("live.js", JS),
    asset!("dom.js", JS),
    asset!("glossary.js", JS),
    asset!("shell.js", JS),
    asset!("time.js", JS),
    asset!("sort.js", JS),
    asset!("bench-core.js", JS),
    asset!("bench-charts.js", JS),
    asset!("bench-shell.js", JS),
    asset!("bench-frames.js", JS),
    asset!("bench-run.js", JS),
    asset!("bench-compare.js", JS),
    asset!("bench-tune.js", JS),
    asset!("bench-history.js", JS),
    asset!("bench-images.js", JS),
    asset!("config.js", JS),
    asset!("logs.js", JS),
    asset!("stats.js", JS),
    asset!("test.js", JS),
    asset!("train-area.js", JS),
    asset!("train-import.js", JS),
    asset!("train-autolabel.js", JS),
    asset!("train-train.js", JS),
    asset!("train-models.js", JS),
    asset!("train-jobs.js", JS),
    asset!("train-dataset.js", JS),
    asset!("train-refine.js", JS),
    asset!("train-metrics.js", JS),
    asset!("browse.js", JS),
    asset!("class-picker.js", JS),
    asset!("model-picker.js", JS),
    asset!("review-rules.js", JS),
    asset!("review-touch.js", JS),
    asset!("review-need.js", JS),
    asset!("review-draft.js", JS),
    asset!("review-pace.js", JS),
    asset!("review-keys.js", JS),
    asset!("review-bulk.js", JS),
    asset!("review-view.js", JS),
    asset!("review-spots.js", JS),
    asset!("review-panel-width.js", JS),
    asset!("review-filters.js", JS),
    asset!("review-rescan.js", JS),
    asset!("review-lock.js", JS),
    asset!("review.js", JS),
    asset!("welcome.js", JS),
    asset!("manifest.webmanifest", "application/manifest+json"),
];

/// `Cache-Control` of a static file. A debug build must show an edit on the next reload.
const STATIC_CACHE: &str = if cfg!(debug_assertions) {
    "no-cache"
} else {
    "public, max-age=3600"
};

/// The body of the static file `name`: the embedded copy.
#[cfg(not(debug_assertions))]
fn static_body(_name: &str, embedded: &'static str) -> std::io::Result<Cow<'static, str>> {
    Ok(Cow::Borrowed(embedded))
}

/// The body of the static file `name`, read from the source tree on every request, so a JS or CSS
/// edit needs a reload and no rebuild. There is no embedded copy to fall back on ([`embedded`]): a
/// debug binary moved off its source tree fails here, and says so.
#[cfg(debug_assertions)]
fn static_body(name: &str, _embedded: &'static str) -> std::io::Result<Cow<'static, str>> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("assets")
        .join(name);
    std::fs::read_to_string(&path)
        .map(Cow::Owned)
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))
}

/// Body of the static file `name` (`"bench-shell.js"`), for tests that check page code.
#[cfg(test)]
pub(super) fn static_file(name: &str) -> Option<&'static str> {
    let (_, _, embedded) = STATIC_FILES.iter().find(|(n, _, _)| *n == name)?;
    let body = static_body(name, embedded).ok()?;
    Some(Box::leak(body.into_owned().into_boxed_str()))
}

static FAVICON_ICO: &[u8] = include_bytes!("../../assets/favicon.ico");

const PNG: &str = "image/png";

/// `Cache-Control` of the icons: they change with a release at most, and a stale one only looks old.
const ICON_CACHE: &str = "public, max-age=86400";

/// Binary files served under `/static/<name>` (flat names, `{file}` matches no `/`): name,
/// Content-Type, body. Always embedded, in a debug build too: they are made by
/// `scripts/gen_icons.py` (`--check` in CI), never edited by hand. The manifest
/// (`manifest.webmanifest`) lists the `icon-*` ones; `/apple-touch-icon.png` serves the first.
pub(super) static STATIC_BINARY: &[(&str, &str, &[u8])] = &[
    (
        "apple-touch-icon.png",
        PNG,
        include_bytes!("../../assets/icons/apple-touch-icon.png"),
    ),
    (
        "icon-192.png",
        PNG,
        include_bytes!("../../assets/icons/icon-192.png"),
    ),
    (
        "icon-512.png",
        PNG,
        include_bytes!("../../assets/icons/icon-512.png"),
    ),
    (
        "icon-maskable-512.png",
        PNG,
        include_bytes!("../../assets/icons/icon-maskable-512.png"),
    ),
];

/// The `?v=` tag on every `/static/` URL a page names (`/static/live.js?v=<tag>`), so a browser
/// that keeps a file for [`STATIC_CACHE`] fetches it again once it changed. A release build
/// hashes what it embeds ([`STATIC_FILES`] and [`STATIC_BINARY`], [`content_tag`]): the tag
/// changes with any asset, and only then, so a release that changes none keeps the browsers'
/// copies. A debug build has no embedded copy to hash (it reads the files per request,
/// [`static_body`], and sends `no-cache`), so its tag is the process's start time. Computed once:
/// [`super::router`] asks for it at start, every page after.
pub(crate) fn asset_tag() -> &'static str {
    static TAG: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    TAG.get_or_init(|| {
        if cfg!(debug_assertions) {
            let start = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();
            format!("{:x}", start.as_millis())
        } else {
            content_tag(
                STATIC_FILES
                    .iter()
                    .map(|(name, _, body)| (*name, body.as_bytes()))
                    .chain(STATIC_BINARY.iter().map(|(name, _, body)| (*name, *body))),
            )
        }
    })
}

/// 12 hex digits of the SHA-256 of `files` (name, body), each part length-prefixed so moving a
/// byte from one file or name to the next changes the tag too.
fn content_tag<'a>(files: impl IntoIterator<Item = (&'a str, &'a [u8])>) -> String {
    use sha2::{Digest as _, Sha256};
    let mut hash = Sha256::new();
    for (name, body) in files {
        for part in [name.as_bytes(), body] {
            hash.update((part.len() as u64).to_le_bytes());
            hash.update(part);
        }
    }
    let digest: Vec<u8> = hash.finalize().iter().take(6).copied().collect();
    crate::secret::hex(&digest)
}

/// State text for the HTML pages and `/stats`: "Initializing (downloading ...)", "Ready", ...;
/// a lazy model that has not been requested yet says so.
fn state_label(w: &WorkerHandle) -> String {
    let s = w.state.get();
    match (&s, w.lazy) {
        (ModelState::Initializing, true) if w.accepts_while_initializing() => {
            "Lazy (loads on first request)".to_string()
        }
        _ => w.state.describe(),
    }
}

/// `1d 2h 3m 4s`, leading zero units omitted.
fn format_uptime(d: Duration) -> String {
    let s = d.as_secs();
    let (days, h, m, sec) = (s / 86_400, s / 3600 % 24, s / 60 % 60, s % 60);
    match (days, h, m) {
        (0, 0, 0) => format!("{sec}s"),
        (0, 0, _) => format!("{m}m {sec}s"),
        (0, _, _) => format!("{h}h {m}m {sec}s"),
        _ => format!("{days}d {h}h {m}m {sec}s"),
    }
}

// ---------------------------------------------------------------------------------------------
// Welcome page

struct ModelRow {
    name: String,
    /// `registry::normalize_name(name)`, the key `/v1/config` lists the model under; the page's
    /// restart badge matches by it (QA-116: no second normalizer in `welcome.js`).
    key: String,
    is_default: bool,
    /// Short state text ("Ready", "Loading", "Waiting for download", "Failed:", "Lazy").
    state: String,
    /// CSS class of the state badge: `ok`, `loading`, `wait`, `fail`, `lazy`.
    state_class: &'static str,
    /// Download progress, failure reason, ...
    state_detail: Option<String>,
    /// A failed model's one-line reason and its fix ([`super::home::failure`]).
    fail: Option<super::home::Failure>,
    /// The device's spec (`openvino:gpu.0`) and the line under it (the adapter's name), from
    /// [`crate::worker::WorkerHandle::device_lines`].
    device: String,
    device_name: String,
    requests: u64,
    queue: String,
    /// What a restart would change for this model ("" = nothing).
    pending: String,
    /// Its place in the benchmark ranking (`data-best`; None = not benchmarked: after the
    /// ranked models, in config order).
    best: Option<usize>,
}

/// Distinct devices of the loaded models as the pages write them
/// ([`crate::backend::DeviceInfo::shown_spec`]), in config order.
fn devices_in_use(reg: &ModelRegistry) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for w in reg.workers() {
        let p = w.device.read_recover().as_ref().map(|d| d.shown_spec());
        if let Some(p) = p
            && !out.contains(&p)
        {
            out.push(p);
        }
    }
    out
}

/// Another OpenVINO than the one the server downloads runs: there are `devices`, and the library this
/// process loaded is not in `<data root>/openvino`. Ours can be damaged and still load; the models
/// then wait for its download.
fn another_openvino_runs(
    devices: &[String],
    loaded: Option<&std::path::Path>,
    data_root: &std::path::Path,
) -> bool {
    let ours = data_root.join(crate::backend::libs::BUNDLED_DIR_NAME);
    let is_ours = loaded.is_some_and(|lib| crate::resources::status::is_inside(lib, &ours));
    !devices.is_empty() && !is_ours
}

/// What Home's first lines need of a served model: its [`super::status::Kind`]; if it failed, why
/// ([`super::home::Why`]: from what this generation's provision lists it waiting for, never from
/// its message); if it is Ready, whether it left a device that hangs. Where another OpenVINO runs
/// (`openvino_runs`), a model did not fail for want of ours.
fn home_facts(
    w: &WorkerHandle,
    provision: Option<&crate::resources::provision::Provision>,
    openvino_runs: bool,
) -> super::home::Facts {
    let kind = super::status::kind_of(w);
    let why = (kind == super::status::Kind::Failed).then(|| {
        let waits: Vec<super::home::Waiting> = provision.map_or_else(Vec::new, |p| {
            p.blocks(&w.name)
                .iter()
                .filter(|b| !openvino_runs || b.resource.kind != ResourceKind::OpenVinoRuntime)
                .map(|b| super::home::Waiting {
                    id: b.resource.id.to_string(),
                    title: b.resource.title.to_string(),
                    installed: p.block_installed(b),
                })
                .collect()
        });
        let auto_download_off = provision.is_some_and(|p| !p.auto_download);
        super::home::why_failed(w.is_stuck(), waits, auto_download_off)
    });
    super::home::Facts {
        name: w.name.clone(),
        key: crate::registry::normalize_name(&w.name),
        kind,
        why,
        gpu_hung: super::home::gpu_hung(w, crate::worker::hung_device),
    }
}

#[derive(Template)]
#[template(path = "welcome.html")]
struct WelcomeTemplate {
    page: Page,
    version: &'static str,
    openvino_version: String,
    onnxruntime: String,
    devices: String,
    gpus: Vec<String>,
    auto_pick: String,
    /// The hardware profile line ("low-spec: 6 logical cores, ...").
    profile: String,
    /// The first line, the banner and the "Running on" value ([`super::home::view`]).
    status: super::home::View,
    force_cpu_note: Option<String>,
    /// A runtime folder of the config that is not used: it lacks the library
    /// ([`crate::resources::provision::folder_warnings`], as at the generation's start), or
    /// `OPENVINO_INSTALL_DIR` overrides it (BE-08).
    runtime_notes: Vec<String>,
    uptime: String,
    port: u16,
    default_model: String,
    models: Vec<ModelRow>,
    /// The last default switch, while it can be reverted.
    revert: Option<crate::training::switch::RevertView>,
    /// The dataset collector: `collecting`, `stopped` or `not collecting`.
    dataset_state: &'static str,
    /// Frames collected (the collector's own count, as the Train area's `frames_collected`).
    dataset_frames: u64,
    /// Why collection stopped on its own, while it is stopped.
    dataset_stopped: Option<String>,
    /// Why the dataset folder is not available: its frame count is then unknown.
    dataset_missing: Option<String>,
    /// Show the review counts (or why there are none); false when `dataset_missing` says the same
    /// of the same folder below them.
    review_counts: bool,
    /// `collect.enabled`: off, Home suggests it in one line.
    collecting: bool,
    /// This machine cannot train ([`crate::training::capability::Capability::no_training_note`]):
    /// said beside the suggestion to collect.
    no_training: Option<&'static str>,
    /// Detection requests refused by `detection_clients` that it still refuses, with the line
    /// that lets them in ([`super::network::clients::home_banner`]). Signed-in Home only.
    detection_refused: Vec<String>,
    /// Who the detection API answers ([`super::home::clients_line`]), under the status line and
    /// in Usage.
    clients_line: String,
}

pub(super) async fn welcome(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || welcome_page(&state, &crate::training::capability_now())).await
}

/// Home on a machine that can train `cap`.
fn welcome_page(state: &AppState, cap: &crate::training::capability::Capability) -> Response {
    let reg = &state.registry;
    let snap = devices_snapshot(state);
    let default = default_name(reg);
    let pending = crate::config_merge::pending(&state.running(), &state.config_read());
    let ranks = super::benchmark::model_ranks(state);
    let provision = state.resources.as_ref().map(|r| r.provision.clone());
    let workers = reg.workers();
    let openvino_runs = another_openvino_runs(
        &reg.runtime_info.available_devices,
        crate::backend::libs::loaded_openvino_c().as_deref(),
        &state.running().data_root(),
    );
    let facts: Vec<super::home::Facts> = workers
        .iter()
        .map(|w| home_facts(w, provision.as_deref(), openvino_runs))
        .collect();
    let models = workers
        .iter()
        .zip(&facts)
        .map(|(w, f)| {
            // The banner's answer: the row and the banner never disagree.
            let (state, state_class, state_detail) = state_view_with(w, f.gpu_hung.clone());
            let (device, device_name) = w.device_lines();
            ModelRow {
                fail: f.why.as_ref().map(|why| super::home::failure(&f.key, why)),
                best: ranks
                    .get(&crate::registry::normalize_name(&w.name))
                    .copied(),
                pending: pending.for_model(&w.name).join("; "),
                key: crate::registry::normalize_name(&w.name),
                name: w.name.clone(),
                is_default: w.name == default,
                state,
                state_class,
                state_detail,
                device,
                device_name,
                requests: w.metrics.requests.load(Ordering::Relaxed),
                queue: format!("{}/{}", w.sender.len(), w.queue_capacity()),
            }
        })
        .collect();
    let status = super::home::view(
        &facts,
        workers.iter().position(|w| w.name == default),
        &devices_in_use(reg),
    );
    let force_cpu_note = force_cpu_note(&state.config_read(), &snap);
    let (settings, review_elsewhere) = {
        let cfg = state.config_read();
        let s = crate::collect::CollectSettings::for_config(&cfg);
        let elsewhere = cfg.collect.resolved_review_dir(&cfg.data_root()) != s.dir;
        (s, elsewhere)
    };
    let collecting = settings.enabled;
    let dataset = crate::collect::global().brief_for(&settings);
    render(&WelcomeTemplate {
        page: Page::new("home"),
        version: crate::VERSION,
        openvino_version: if reg.runtime_info.openvino_version.is_empty() {
            "not available (run setup-openvino)".to_string()
        } else {
            reg.runtime_info.openvino_version.clone()
        },
        onnxruntime: snap.onnxruntime_label(),
        runtime_notes: {
            let notes = provision.as_ref().map(|p| p.folder_warnings.clone());
            let mut notes = notes.unwrap_or_default();
            notes.extend(crate::backend::libs::openvino_dir_override_warning());
            notes
        },
        devices: if reg.runtime_info.available_devices.is_empty() {
            "none".to_string()
        } else {
            reg.runtime_info
                .available_devices
                .iter()
                .map(|d| crate::backend::device::openvino_name_spec(d))
                .collect::<Vec<_>>()
                .join(", ")
        },
        gpus: snap.hardware.gpus.iter().map(|g| g.to_string()).collect(),
        // The device spec `auto` resolves to now ("auto device ..." read as a device's name).
        auto_pick: if snap.selection.auto_pick().is_some() {
            format!("auto would pick {}", snap.auto_pick_label())
        } else {
            "auto finds no device that can run".to_string()
        },
        profile: {
            let (p, n) = profile_view(state);
            p.summary(n)
        },
        status,
        force_cpu_note,
        uptime: format_uptime(state.started.elapsed()),
        port: state.config_read().port,
        default_model: default,
        models,
        revert: crate::training::switch::revert_view(&state.config_read()),
        dataset_state: crate::collect::health::state_word(
            collecting,
            dataset.disabled.is_some() || dataset.folder_problem.is_some(),
        ),
        review_counts: dataset.folder_problem.is_none() || review_elsewhere || !collecting,
        dataset_missing: dataset.folder_problem,
        dataset_frames: dataset.summary.frames,
        dataset_stopped: dataset.disabled,
        collecting,
        no_training: cap.no_training_note(),
        detection_refused: super::network::clients::home_banner(state),
        clients_line: super::home::clients_line(&crate::config::DetectionClients::effective(
            state.config_read().detection_clients.as_ref(),
            state.network.snapshot().container,
        )),
    })
}

pub(super) async fn update_available(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    if !state.config_read().check_updates {
        return Json(crate::update::check_off(crate::VERSION));
    }
    Json(crate::update::check_update(crate::VERSION).await)
}

// ---------------------------------------------------------------------------------------------
// Stats

/// One timing in one cell: the average, with min-max under it (`seen` false = no requests yet).
struct TimingCells {
    avg: String,
    min: String,
    max: String,
    seen: bool,
}

impl TimingCells {
    fn from_stat(s: &Histogram) -> Self {
        if s.count() == 0 {
            let dash = || "-".to_string();
            return Self {
                avg: dash(),
                min: dash(),
                max: dash(),
                seen: false,
            };
        }
        Self {
            avg: format!("{:.1}", s.avg()),
            min: s.min().to_string(),
            max: s.max().to_string(),
            seen: true,
        }
    }
}

struct StatsRow {
    name: String,
    is_default: bool,
    /// Short state ("Ready", "Failed", "Loading"): one word, the detail behind a `?` tip.
    state_word: String,
    state_class: &'static str,
    /// The failure, download, compile or hung-device detail under the short state.
    state_detail: Option<String>,
    /// The device's spec and the line under it ([`crate::worker::WorkerHandle::device_lines`]).
    device: String,
    device_name: String,
    /// "OpenVINO 2026.0.0", "ONNX Runtime 1.24.4"; "-" before the model has loaded.
    runtime: String,
    fell_back: &'static str,
    requests: u64,
    dropped: u64,
    queue: String,
    /// Inference, process, round trip.
    timings: [TimingCells; 3],
    /// Its place in the benchmark ranking (as [`ModelRow::best`]).
    best: Option<usize>,
}

#[derive(Template)]
#[template(path = "stats.html")]
struct StatsTemplate {
    page: Page,
    uptime: String,
    models: Vec<StatsRow>,
}

/// Runtime name and version a loaded model runs on ("OpenVINO 2026.0.0").
fn runtime_text(
    reg: &ModelRegistry,
    ort_version: &Option<String>,
    dev: Option<&crate::backend::DeviceInfo>,
) -> String {
    use crate::backend::spec::Runtime;
    match dev.map(|d| d.runtime) {
        None => "-".to_string(),
        Some(Runtime::OpenVino) => {
            // "2026.4.0-22959-99c81491cc3-releases/2026/4 (OpenVINO Runtime)" -> "2026.4.0".
            let v = &reg.runtime_info.openvino_version;
            let short = v.split(['-', ' ']).next().unwrap_or(v);
            format!("OpenVINO {short}").trim().to_string()
        }
        Some(Runtime::Ort) => match ort_version {
            Some(v) => format!("ONNX Runtime {v}"),
            None => "ONNX Runtime".to_string(),
        },
    }
}

/// Version of the loaded ONNX Runtime: the shared runtimes' when they are free to ask, else
/// (a worker compiles) the one recorded at startup ([`crate::registry::StartupDevices`]).
pub(super) fn ort_version(reg: &ModelRegistry) -> Option<String> {
    let live = reg.runtimes().and_then(|rt| {
        let rt = rt.try_lock().ok()?;
        Some(rt.onnxruntime_version())
    });
    match live {
        Some(v) => v,
        None => reg
            .startup_devices()
            .and_then(|s| s.onnxruntime_version.clone()),
    }
}

pub(super) async fn stats_page(State(state): State<Arc<AppState>>) -> Response {
    let ranks = ranks(&state).await;
    let reg = &state.registry;
    let default = default_name(reg);
    let ortv = ort_version(reg);
    let models = reg
        .workers()
        .iter()
        .map(|w| {
            let m = &w.metrics;
            let dev = w.device.read_recover().clone();
            let (state, state_class, state_detail) = state_view(w);
            let (device, device_name) = w.device_lines();
            StatsRow {
                best: ranks
                    .get(&crate::registry::normalize_name(&w.name))
                    .copied(),
                name: w.name.clone(),
                is_default: w.name == default,
                state_word: state.trim_end_matches(':').to_string(),
                state_class,
                state_detail,
                runtime: runtime_text(reg, &ortv, dev.as_ref()),
                device,
                device_name,
                fell_back: match dev.as_ref().map(|d| d.fell_back) {
                    Some(true) => "yes",
                    Some(false) => "no",
                    None => "-",
                },
                requests: m.requests.load(Ordering::Relaxed),
                dropped: m.dropped_failures(),
                queue: format!("{}/{}", w.sender.len(), w.queue_capacity()),
                timings: [
                    TimingCells::from_stat(&m.inference_ms),
                    TimingCells::from_stat(&m.process_ms),
                    TimingCells::from_stat(&m.round_trip_ms),
                ],
            }
        })
        .collect();
    render(&StatsTemplate {
        page: Page::new("stats"),
        uptime: format_uptime(state.started.elapsed()),
        models,
    })
}

/// [`super::benchmark::model_ranks`] off the runtime threads (a new results file is parsed).
async fn ranks(state: &Arc<AppState>) -> Arc<std::collections::HashMap<String, usize>> {
    let state = state.clone();
    blocking(move || super::benchmark::model_ranks(&state)).await
}

pub(super) async fn stats_json(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let ranks = ranks(&state).await;
    let reg = &state.registry;
    let default = reg.default_model().map(|w| w.name.clone());
    let ortv = ort_version(reg);
    let models: Vec<serde_json::Value> = reg
        .workers()
        .iter()
        .map(|w| {
            let m = &w.metrics;
            let dev = w.device.read_recover().clone();
            let stat = |s: &Histogram| {
                serde_json::json!({ "count": s.count(), "avg": s.avg(), "min": s.min(), "max": s.max() })
            };
            let (short, class, detail) = state_view(w);
            let (device_spec, device_detail) = w.device_lines();
            serde_json::json!({
                "name": w.name,
                // The benchmark rank (Stats' `data-best`); null = not benchmarked.
                "best": ranks.get(&crate::registry::normalize_name(&w.name)),
                "default": default.as_deref() == Some(w.name.as_str()),
                "state": w.state.describe(),
                // Short state + detail as the pages show them (Home, Stats): the failure,
                // download, compile or hung-device detail goes on its own line.
                "stateShort": short,
                "stateDetail": detail,
                "stateText": state_label(w),
                "stateClass": class,
                "runtime": runtime_text(reg, &ortv, dev.as_ref()),
                "lazy": w.lazy,
                "reloads": reg.reloads(&w.name),
                "requestedDevice": m.requested_device(),
                "device": dev.as_ref().map(|d| d.actual.clone()),
                "deviceName": dev.as_ref().map(|d| d.full_name.clone()),
                // The device as the pages write it (`openvino:gpu.0`) and the line under it
                // (the adapter's name, "fallback"; "loading", "loads on first request" or
                // "not loaded" before it loads).
                "deviceSpec": device_spec,
                "deviceDetail": device_detail,
                "fellBack": dev.as_ref().map(|d| d.fell_back),
                "executionProvider": w.execution_provider(),
                "queueLength": w.sender.len(),
                "queueCapacity": w.queue_capacity(),
                "requests": m.requests.load(Ordering::Relaxed),
                "dropped": m.dropped_failures(),
                "rejectedInitializing": m.dropped(DropReason::Initializing),
                "inferenceMs": stat(&m.inference_ms),
                "processMs": stat(&m.process_ms),
                "roundTripMs": stat(&m.round_trip_ms),
            })
        })
        .collect();
    // QA-086: `/proc/self` reads (Linux) or the OS memory call, off the two runtime threads.
    let process = blocking(crate::metrics::ProcessStats::read).await;
    Json(serde_json::json!({
        "version": crate::VERSION,
        "uptimeSecs": state.metrics.uptime().as_secs(),
        "uptime": format_uptime(state.started.elapsed()),
        "openvino": reg.runtime_info,
        "models": models,
        "rejectedOverloaded": state
            .metrics
            .rejected(crate::metrics::RejectReason::Overloaded),
        "inflightRequests": state.metrics.inflight(),
        // null where the platform has no cheap source; the footprint is macOS only.
        "residentMemoryBytes": process.resident_memory_bytes,
        "memoryFootprintBytes": process.memory_footprint_bytes,
    }))
}

/// The Prometheus scrape. Rendered on the blocking pool (QA-086): it reads the process stats and
/// the GPU memory (`vram::readings`, NVML / DXGI / sysfs under a global lock when the cached
/// reading is stale, which it always is at a 15 s scrape), which must not hold one of the two
/// runtime threads Blue Iris's detections run on.
pub(super) async fn prometheus(State(state): State<Arc<AppState>>) -> Response {
    let text = blocking(move || {
        crate::metrics::render_prometheus(&state.metrics, &state.registry.gauges())
    })
    .await;
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        text,
    )
        .into_response()
}

// ---------------------------------------------------------------------------------------------
// Test page

struct ModelChoice {
    value: String,
    selected: bool,
    is_default: bool,
    /// After the name in the option: "not loaded", "still loading", ... ("" when ready).
    note: &'static str,
    /// What Detect does with it now ([`model_warning`]; "" when it answers).
    warning: String,
}

/// The Test page's note and warning for a served model of [`super::status::Kind`] `kind`: what a
/// Detect gets while it is not ready (a lazy model's first request starts its load and is
/// answered without detections, as a loading one's; a failed one is refused).
fn model_warning(name: &str, kind: super::status::Kind) -> (&'static str, String) {
    use super::status::Kind;
    match kind {
        Kind::Ready => ("", String::new()),
        Kind::Lazy => (
            "not loaded yet",
            format!(
                "{name} is not loaded yet: the first Detect starts loading it and gets no \
                 detections; press Detect again once it is loaded."
            ),
        ),
        Kind::Initializing => (
            "still loading",
            format!("{name} is still loading: Detect gets no detections until it is loaded."),
        ),
        Kind::Failed => (
            "not loaded",
            format!(
                "{name} is not loaded: it failed, so Detect is refused. Home says why and how to \
                 fix it."
            ),
        ),
    }
}

struct TestResult {
    summary: String,
    /// The sentence shown when nothing was found ([`no_objects_line`]); empty otherwise.
    none_found: String,
    /// Its hint (how to see weaker boxes); empty when there is none.
    none_hint: &'static str,
    /// `data:image/jpeg;base64,...` of the annotated image; empty when it could not be drawn.
    image_data_uri: String,
    json: String,
}

/// A threshold as the Test page shows it: two decimals, three when they matter (0.375).
fn fmt_threshold(t: f32) -> String {
    let s = format!("{t:.3}");
    s.strip_suffix('0').map(str::to_string).unwrap_or(s)
}

/// The Test page's sentence for a detection that found nothing: the threshold it ran at, as the
/// worker reads it ([`crate::worker::effective_threshold`]: the form's Threshold field
/// (`min_confidence`) when it is set, a value over 1 being a percentage, else the model's `model` threshold, with its
/// `night` threshold named when it differs), and how to see weaker boxes ([`LOWER_HINT`],
/// unless the threshold is already the floor). `assets/test.js` `noneLine` is its twin.
fn no_objects_line(min_confidence: &str, model: f32, night: Option<f32>) -> (String, &'static str) {
    use crate::worker::effective_threshold;
    let asked = min_confidence.trim().parse::<f32>().unwrap_or(0.0);
    let t = effective_threshold(asked, model);
    let from_request = t != effective_threshold(0.0, model);
    let night = night
        .filter(|_| !from_request)
        .map(|n| effective_threshold(asked, n))
        .filter(|n| fmt_threshold(*n) != fmt_threshold(t));
    let mut line = format!("No objects at or above {}", fmt_threshold(t));
    if let Some(n) = night {
        line.push_str(&format!(" ({} on night and IR frames)", fmt_threshold(n)));
    }
    line.push('.');
    let hint = if t.min(night.unwrap_or(t)) > crate::model::nms::MIN_CONFIDENCE_FLOOR {
        LOWER_HINT
    } else {
        ""
    };
    (line, hint)
}

/// The hint under "No objects at or above ..." (also in `assets/test.js`).
const LOWER_HINT: &str = "Lower the threshold to see weaker detections.";

#[derive(Template)]
#[template(path = "test.html")]
struct TestTemplate {
    page: Page,
    models: Vec<ModelChoice>,
    /// The selected model's [`ModelChoice::warning`] (test.js follows the select).
    warning: String,
    /// `{"<model>": {"t": <threshold now>, "night": <night_threshold>|null}}`: what test.js
    /// names when a detection finds nothing (the select's `data-thresholds`).
    thresholds: String,
    min_confidence: String,
    error: Option<String>,
    result: Option<TestResult>,
}

fn test_template(
    state: &AppState,
    selected: &str,
    min_confidence: String,
    error: Option<String>,
    result: Option<TestResult>,
) -> TestTemplate {
    let default = default_name(&state.registry);
    let selected = if selected.is_empty() {
        default.as_str()
    } else {
        selected
    };
    let models = state
        .registry
        .workers()
        .iter()
        .map(|w| {
            let (note, warning) = model_warning(&w.name, super::status::kind_of(w));
            ModelChoice {
                selected: crate::registry::normalize_name(&w.name)
                    == crate::registry::normalize_name(selected),
                is_default: w.name == default,
                note,
                warning,
                value: w.name.clone(),
            }
        })
        .collect::<Vec<_>>();
    let warning = models
        .iter()
        .find(|m| m.selected)
        .map(|m| m.warning.clone())
        .unwrap_or_default();
    let thresholds: serde_json::Map<String, serde_json::Value> = models
        .iter()
        .filter_map(|m| {
            let h = state.registry.by_name(&m.value)?;
            // Three decimals, as shown (an f32 0.21 would read 0.20999999344348907).
            let round = |t: f32| (f64::from(t) * 1000.0).round() / 1000.0;
            let t = serde_json::json!({
                "t": round(h.effective_threshold().0),
                "night": h.live().night_threshold.map(round),
            });
            Some((m.value.clone(), t))
        })
        .collect();
    TestTemplate {
        page: Page::new("test"),
        warning,
        models,
        thresholds: serde_json::Value::Object(thresholds).to_string(),
        min_confidence,
        error,
        result,
    }
}

pub(super) async fn test_page(State(state): State<Arc<AppState>>) -> Response {
    render(&test_template(&state, "", String::new(), None, None))
}

/// Same dispatch path as the API (metrics and queues behave identically), except that the upload
/// is no camera's frame and stays out of the dataset; then draws the predictions on the uploaded
/// image off the async thread.
pub(super) async fn test_submit(State(state): State<Arc<AppState>>, upload: Upload) -> Response {
    let start = Instant::now();
    let id = new_request_id();
    let (mut req, fields) = match parse_detection_body(upload).await {
        Ok(v) => v,
        Err(e) => {
            e.record(&state);
            return render(&test_template(
                &state,
                "",
                String::new(),
                Some(e.message),
                None,
            ));
        }
    };

    let model = fields.get("model").map(|s| s.trim()).unwrap_or_default();
    let min_conf = fields.get("min_confidence").cloned().unwrap_or_default();
    let (handle, command) = if model.is_empty() {
        (state.registry.default_model(), "detect")
    } else {
        (state.registry.by_name(model), "custom")
    };
    let Some(handle) = handle else {
        let e = if model.is_empty() {
            "No default model: enable a model on the Config page".to_string()
        } else {
            format!("Unknown model '{model}'")
        };
        return render(&test_template(&state, model, min_conf, Some(e), None));
    };

    req.no_collect = true;
    let image = req.image_data.clone();
    let resp = run_detection(&state, &handle, Ok(req), start, command, &id).await;
    let json = serde_json::to_string_pretty(&resp).unwrap_or_default();
    let mut summary = if resp.success {
        format!(
            "{} object(s) from model '{}' on {}: inference {} ms, process {} ms, round trip {} ms.",
            resp.count,
            handle.name,
            resp.executionProvider,
            resp.inferenceMs,
            resp.processMs,
            resp.analysisRoundTripMs
        )
    } else {
        format!("Detection failed: {}", resp.message)
    };
    let (none_found, none_hint) = if resp.success && resp.predictions.is_empty() {
        no_objects_line(
            &min_conf,
            handle.effective_threshold().0,
            handle.live().night_threshold,
        )
    } else {
        (String::new(), "")
    };
    let mut image_data_uri = String::new();
    if resp.success {
        let preds = resp.predictions.clone();
        let drawn = tokio::task::spawn_blocking(move || -> anyhow::Result<String> {
            let img = crate::image::decode(&image)?;
            let jpeg =
                crate::image::encode_jpeg(&crate::image::draw_predictions(&img, &preds), 85)?;
            Ok(format!(
                "data:image/jpeg;base64,{}",
                base64::engine::general_purpose::STANDARD.encode(jpeg)
            ))
        })
        .await;
        match drawn {
            Ok(Ok(uri)) => image_data_uri = uri,
            Ok(Err(e)) => summary.push_str(&format!(" (could not draw the image: {e:#})")),
            Err(e) => summary.push_str(&format!(" (could not draw the image: {e})")),
        }
    }
    let selected = handle.name.clone();
    render(&test_template(
        &state,
        &selected,
        min_conf,
        None,
        Some(TestResult {
            summary,
            none_found,
            none_hint,
            image_data_uri,
            json,
        }),
    ))
}

// ---------------------------------------------------------------------------------------------
// Logs page

#[derive(Template)]
#[template(path = "logs.html")]
struct LogsTemplate {
    page: Page,
    log_levels: Vec<LevelChoice>,
    /// Log capture is available (this process initialized logging).
    available: bool,
    capacity: usize,
    /// Today's log file reached its cap ([`crate::cli::file_log_capped`]).
    file_capped: bool,
}

pub(super) fn level_choices(current: &str) -> Vec<LevelChoice> {
    [
        LogLevel::Trace,
        LogLevel::Debug,
        LogLevel::Info,
        LogLevel::Warn,
        LogLevel::Error,
    ]
    .iter()
    .map(|l| LevelChoice {
        value: l.as_str(),
        selected: l.as_str().eq_ignore_ascii_case(current.trim()),
    })
    .collect()
}

pub(super) async fn logs_page(State(state): State<Arc<AppState>>) -> Response {
    let level = state.config_read().log_level.as_str().to_string();
    render(&LogsTemplate {
        page: Page::new("logs"),
        log_levels: level_choices(&level),
        available: state.log_buffer().is_some(),
        capacity: crate::logbuf::DEFAULT_CAPACITY,
        file_capped: crate::cli::file_log_capped(),
    })
}

/// What `/v1/logs` answers in a process that captures no log (both `message` and `error`, as
/// its refusals: [`json_error`]).
const NO_LOG_CAPTURE: &str = "log capture is not available in this process";

/// `GET /v1/logs?after=<seq>&level=<min>&limit=<n>`: captured log events newer than `after`
/// at `level` or more severe, oldest first. `last` is the cursor for the next poll; a `last`
/// below the client's cursor means the process restarted. 400 ([`json_error`]) for a bad
/// `after` / `level` or a query that cannot be read.
pub(super) async fn logs_json(
    State(state): State<Arc<AppState>>,
    query: Result<Query<HashMap<String, String>>, QueryRejection>,
) -> Response {
    let q = match query {
        Ok(Query(q)) => q,
        Err(e) => {
            let (status, message) = form::rejected(e).into_parts();
            return json_error(status, message);
        }
    };
    let bad = |msg: String| json_error(StatusCode::BAD_REQUEST, msg);
    let after = match form::field_in(&q, "after") {
        None => 0,
        Some(v) => match v.parse::<u64>() {
            Ok(n) => n,
            Err(_) => return bad(format!("after: '{v}' is not a number")),
        },
    };
    let min = match form::field_in(&q, "level") {
        None => None,
        Some(v) if v.eq_ignore_ascii_case("all") => None,
        Some(v) => match crate::logbuf::parse_level(v) {
            Some(l) => Some(l),
            None => return bad(format!("level: '{v}' is not trace|debug|info|warn|error")),
        },
    };
    let limit = form::field_in(&q, "limit")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(crate::logbuf::MAX_PAGE)
        .clamp(1, crate::logbuf::MAX_PAGE);
    let level = state.config_read().log_level.as_str();
    match state.log_buffer() {
        Some(buf) => {
            let page = buf.since(after, min, limit);
            Json(serde_json::json!({
                "success": true,
                "level": level,
                "entries": page.entries,
                "last": page.last,
                "first": page.first,
                "truncated": page.truncated,
            }))
            .into_response()
        }
        None => Json(serde_json::json!({
            "success": false,
            "message": NO_LOG_CAPTURE,
            "error": NO_LOG_CAPTURE,
            "level": level,
            "entries": [],
            "last": 0,
            "first": 1,
            "truncated": false,
        }))
        .into_response(),
    }
}

// ---------------------------------------------------------------------------------------------
// Static assets

/// One entry of [`STATIC_FILES`] or [`STATIC_BINARY`]; 404 (JSON, like the router's fallback) for
/// any other name.
fn serve_static(name: &str) -> Response {
    if let Some((_, content_type, body)) = STATIC_BINARY.iter().find(|(n, _, _)| *n == name) {
        return (
            [
                (header::CONTENT_TYPE, *content_type),
                (header::CACHE_CONTROL, ICON_CACHE),
            ],
            *body,
        )
            .into_response();
    }
    let Some((_, content_type, embedded)) = STATIC_FILES.iter().find(|(n, _, _)| *n == name) else {
        return json_error(StatusCode::NOT_FOUND, format!("Not found: /static/{name}"));
    };
    match static_body(name, embedded) {
        Ok(body) => (
            [
                (header::CONTENT_TYPE, *content_type),
                (header::CACHE_CONTROL, STATIC_CACHE),
            ],
            body,
        )
            .into_response(),
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!(
                "A debug build reads its pages from the source tree and could not read one \
                 ({e}). Run it where it was built, or use a release build."
            ),
        ),
    }
}

/// `GET /static/{file}`: the page scripts, the stylesheet, the web app manifest and its icons.
pub(super) async fn static_asset(Path(file): Path<String>) -> Response {
    serve_static(&file)
}

pub(super) async fn style_css() -> Response {
    serve_static("style.css")
}

/// Shared page script: polls `GET /v1/config` and keeps the header's pending-restart indicator
/// (and the pages that listen) up to date.
pub(super) async fn live_js() -> Response {
    serve_static("live.js")
}

/// `GET /apple-touch-icon.png` (and `-precomposed`): iOS asks the site's root for it when a page is
/// added to the Home Screen without a `<link rel="apple-touch-icon">` it could read, so it is open.
pub(super) async fn apple_touch_icon() -> Response {
    serve_static("apple-touch-icon.png")
}

pub(super) async fn favicon() -> Response {
    (
        [
            (header::CONTENT_TYPE, "image/x-icon"),
            (header::CACHE_CONTROL, ICON_CACHE),
        ],
        FAVICON_ICO,
    )
        .into_response()
}

#[cfg(test)]
mod tests;
