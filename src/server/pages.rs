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
    let canonical = |p: &std::path::Path| std::fs::canonicalize(p).ok();
    let is_ours = loaded.is_some_and(|lib| {
        // As written too: a file that is gone has no canonical path.
        let real = canonical(lib).zip(canonical(&ours));
        lib.starts_with(&ours) || real.is_some_and(|(lib, ours)| lib.starts_with(ours))
    });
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
mod tests {
    use super::*;

    use crate::server::test_util::*;

    use crate::cli::LogReloadHandle;
    use crate::config::{Config, LogLevel};

    use axum::http::{StatusCode, header};

    use std::sync::Arc;
    use std::time::Duration;

    #[tokio::test]
    async fn the_update_check_can_be_turned_off_and_then_asks_nobody() {
        let state = test_state_with(|c| c.check_updates = false);
        let r = update_available(State(state)).await.into_response();
        assert_eq!(r.status(), StatusCode::OK);
        let b = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(
            (v["success"].as_bool(), v["updateAvailable"].as_bool()),
            (Some(false), Some(false))
        );
        assert!(
            v["message"].as_str().unwrap().contains("check_updates"),
            "{v}"
        );
    }

    use axum::body::Body;
    use axum::http::Request;

    /// Our OpenVINO can be damaged and still load: a model that waits for its download says so, with
    /// the link. Where another one is loaded it did not fail for want of ours.
    #[test]
    fn a_damaged_openvino_of_ours_is_not_another_one() {
        use crate::resources::manager::{Manager, ManagerOptions};
        use crate::resources::provision::{Block, Provision};
        let dir = crate::test_dirs::TempDir::new("home-openvino");
        let (root, elsewhere) = (dir.join("data"), dir.join("elsewhere"));
        for folder in [root.join("openvino"), elsewhere.clone()] {
            std::fs::create_dir_all(&folder).unwrap();
            std::fs::write(folder.join("lib"), b"").unwrap();
        }
        let linked = dir.join("linked");
        crate::test_dirs::link_dir(&root, &linked);
        let cpu = ["CPU".to_string()];
        let runs = |lib: &std::path::Path| another_openvino_runs(&cpu, Some(lib), &root);
        assert!(!runs(&root.join("openvino/lib")));
        assert!(!runs(&linked.join("openvino/lib")), "the same folder");
        assert!(!runs(&root.join("openvino/gone")));
        assert!(runs(&elsewhere.join("lib")));
        assert!(another_openvino_runs(&cpu, None, &root));
        assert!(!another_openvino_runs(&[], Some(&elsewhere), &root));

        let state = test_state();
        let workers = state.registry.workers();
        let worker = &workers[0];
        let here = crate::resources::catalog::Platform::current();
        let openvino = crate::resources::catalog::openvino_runtime(here.os, here.arch).unwrap();
        let waits = Provision::with_blocks(
            &Config::default(),
            Arc::new(Manager::start(ManagerOptions::new(root.clone()))),
            &worker.name,
            vec![Block {
                key: openvino.id.into(),
                resource: openvino,
            }],
        );
        let why = |lib: &std::path::Path| home_facts(worker, Some(&waits), runs(lib)).why.unwrap();
        use crate::server::home::Why;
        assert!(matches!(
            why(&root.join("openvino/lib")),
            Why::Download { resources, .. } if resources[0].0 == openvino.id
        ));
        assert_eq!(why(&elsewhere.join("lib")), Why::Load);
    }

    #[test]
    fn uptime_format() {
        assert_eq!(format_uptime(Duration::from_secs(5)), "5s");
        assert_eq!(format_uptime(Duration::from_secs(65)), "1m 5s");
        assert_eq!(format_uptime(Duration::from_secs(3 * 3600 + 5)), "3h 0m 5s");
        assert_eq!(format_uptime(Duration::from_secs(90_061)), "1d 1h 1m 1s");
    }

    /// Home and Stats rank their rows by the benchmark (`data-best` = the model's place in the
    /// cross-model ranking; `/v1/stats` `best`), unbenchmarked models without one (after the
    /// ranked ones, in config order).
    /// Home suggests collecting while it is off; on a machine that cannot train it says so there.
    #[tokio::test]
    async fn home_says_that_this_machine_cannot_train_before_you_collect() {
        use crate::backend::detect::HardwareInfo;
        use crate::training::capability::{capability, host_for_tests};
        let none = capability(&HardwareInfo::new("windows", "x86_64", vec![]), None);
        let home = async |state: &Arc<AppState>, cap| {
            let b = welcome_page(state, cap).into_body();
            let b = axum::body::to_bytes(b, usize::MAX).await.unwrap();
            String::from_utf8(b.to_vec()).unwrap()
        };
        let off = test_state_with(|c| c.collect.enabled = false);
        let html = home(&off, &none).await;
        assert!(html.contains("Turn on collecting"), "{html}");
        assert_eq!(html.matches("cannot train a model").count(), 1, "{html}");
        let trains = host_for_tests();
        assert!(!home(&off, &trains).await.contains("cannot train"));
        let on = test_state_with(|c| c.collect.enabled = true);
        assert!(!home(&on, &none).await.contains("cannot train"));
    }

    #[tokio::test]
    async fn home_and_stats_carry_the_benchmark_rank() {
        use crate::benchmark::report::test_support::{graded, model};
        use crate::benchmark::report::{BenchmarkResults, HardwareSummary, RuntimeVersions};
        let state = test_state();
        let (_, home) = get_text(&state, "/").await;
        assert!(home.contains("data-sort=\"models\" data-sort-default=\"best\""));
        assert!(!home.contains("data-best="), "no results, no ranks");
        let mut a = model(vec![graded("openvino:cpu", 10.0, Some(0.9))], None);
        a.model = "<b>evil</b>".into();
        let mut b = model(vec![graded("openvino:cpu", 10.0, Some(0.2))], None);
        b.model = "other".into();
        BenchmarkResults::new(
            HardwareSummary::default(),
            RuntimeVersions::default(),
            vec![b, a],
        )
        .save(&crate::benchmark::results_path(&state.config_path))
        .unwrap();
        let (_, home) = get_text(&state, "/").await;
        assert!(
            home.contains("data-model=\"&#60;b&#62;evil&#60;/b&#62;\" data-best=\"1\">"),
            "{home}"
        );
        assert!(home.contains("<tr class=\"st-fail\" data-model=\"ipcam-general\">"));
        let (_, stats) = get_text(&state, "/stats").await;
        assert!(stats.contains("data-sort=\"models\" data-sort-default=\"best\""));
        assert!(stats.contains("data-best=\"1\">"), "{stats}");
        let (_, json) = get_text(&state, "/v1/stats").await;
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(v["models"][0]["best"].is_null(), "{v}");
        assert_eq!(v["models"][1]["best"], 1);
        assert!(static_file("stats.js").is_some_and(|js| js.contains("\"data-best\"")));
    }

    /// One written form for a device: Home and Stats name a loaded model's device by its spec with
    /// the index (`openvino:gpu.0`, from a spec stored without it), the adapter's name under it;
    /// never the runtime's `GPU` nor the provider string (which stays the API's
    /// `executionProvider`). Before it loads: where it is headed and "not loaded".
    #[tokio::test]
    async fn home_and_stats_write_a_device_as_its_spec() {
        let state = test_state();
        let (_, json) = get_text(&state, "/v1/stats").await;
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["models"][0]["deviceDetail"], "not loaded", "{v}");
        assert!(
            v["models"][0]["deviceSpec"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "{v}"
        );
        let w = state.registry.workers()[0].clone();
        *w.device.write().unwrap() = Some(crate::backend::DeviceInfo {
            requested: "auto".into(),
            actual: "GPU".into(),
            full_name: "Intel(R) UHD Graphics 630 (iGPU)".into(),
            fell_back: false,
            runtime: crate::backend::Runtime::OpenVino,
            spec: "openvino:gpu".into(),
        });
        w.state.set(crate::startup::ModelState::Ready);
        let cell = "<td class=\"dev\" data-label=\"Device\">openvino:gpu.0<span class=\"sub\">\
                    Intel(R) UHD Graphics 630 (iGPU)</span></td>";
        let (_, home) = get_text(&state, "/").await;
        assert!(home.contains(cell), "{home}");
        assert!(
            home.contains("<span class=\"v\">openvino:gpu.0"),
            "Running on: {home}"
        );
        let (_, stats) = get_text(&state, "/stats").await;
        assert!(stats.contains(cell), "{stats}");
        assert!(!stats.contains("OpenVINO GPU ("), "{stats}");
        let (_, json) = get_text(&state, "/v1/stats").await;
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        let m = &v["models"][0];
        assert_eq!(m["deviceSpec"], "openvino:gpu.0");
        assert_eq!(m["deviceDetail"], "Intel(R) UHD Graphics 630 (iGPU)");
        assert_eq!(m["device"], "GPU", "`device` keeps its meaning");
        assert_eq!(
            m["executionProvider"],
            "OpenVINO GPU (Intel(R) UHD Graphics 630 (iGPU))"
        );
        let js = static_file("stats.js").unwrap();
        assert!(js.contains("m.deviceSpec") && js.contains("m.deviceDetail"));
    }

    /// Home's first line follows the default model (built in test states, never the machine's
    /// devices): Ready with no banner while it serves, even beside a failed model; a lazy
    /// default serves too; a loading default is not ready, with the info banner.
    #[tokio::test]
    async fn home_ready_follows_the_default_model() {
        use crate::startup::ModelState;
        let state = test_state();
        let workers = state.registry.workers();
        workers[0].state.set(ModelState::Ready);
        let (_, home) = get_text(&state, "/").await;
        assert!(
            home.contains(
                "<p class=\"home-status is-ready\" id=\"home-status\">Ready (1 other model did \
                 not load; see Models below).</p>"
            ),
            "{home}"
        );
        assert!(!home.contains("id=\"home-banner\""), "{home}");
        assert!(
            home.contains("<td>Ready</td>"),
            "the HTTP tests poll for it"
        );
        workers[0].state.set_initializing("compiling on CPU");
        let (_, home) = get_text(&state, "/").await;
        assert!(home.contains("Not ready: the default model ipcam-general is still loading."));
        assert!(
            home.contains(
                "<div class=\"note-info home-banner\" id=\"home-banner\" role=\"status\">"
            )
        );
        assert!(home.contains("nothing yet: 1 model loading"), "{home}");

        // No model enabled: a sentence instead of a table of bare headers.
        let none = crate::server::test_util::test_state_no_models();
        let (_, home) = get_text(&none, "/").await;
        assert!(
            home.contains(
                "<p class=\"muted\" id=\"home-models-empty\">No model is enabled: enable one \
                 on <a href=\"/config#tab-models\">Config &gt; Models</a>.</p>"
            ),
            "{home}"
        );
        assert!(!home.contains("<table class=\"models rcards\""), "{home}");
    }

    #[tokio::test]
    async fn pages_render_and_escape() {
        let state = test_state();
        let (s, home) = get_text(&state, "/").await;
        assert_eq!(s, StatusCode::OK);
        assert!(home.contains("2026.0.0-test"), "{home}");
        // The footer names the build: version, git commit and build date.
        assert!(
            home.contains(&format!(
                "Blue Onyx Prism {} &middot;",
                crate::long_version()
            )),
            "{home}"
        );
        assert!(home.contains("<td>ipcam-general</td>"));
        // The HTTP integration tests poll for `<td>Ready</td>` / `Failed:` in this page. A
        // failed row is one line plus More: the reason, then the message and its fix.
        assert!(
            home.contains(
                "<td><details class=\"more-line home-fail\"><summary>Failed: it did not load \
                 <span class=\"more-word\" aria-hidden=\"true\">More</span></summary>\
                 <p class=\"detail\">model file not found: x.onnx</p><p class=\"home-fix\">\
                 <a href=\"/logs\">See the log</a>"
            ),
            "{home}"
        );
        // The default failed: not ready, and the banner says Blue Iris gets nothing.
        assert!(home.contains(
            "<p class=\"home-status not-ready\" id=\"home-status\">Not ready: the default \
             model ipcam-general failed to load.</p>"
        ));
        assert!(
            home.contains("<div class=\"error home-banner\" id=\"home-banner\" role=\"alert\">")
        );
        assert!(home.contains("href=\"/config#mrow-ipcam-general\""));
        assert!(home.contains("<tr class=\"st-fail\" data-model=\"ipcam-general\">"));
        // A restart badge's reasons open on a tap (live.js PrismTip), not only as a title.
        assert!(
            home.contains("<button type=\"button\" class=\"term tag restart pending-badge\" data-model=\"ipcam-general\" data-key=\"ipcam-general\" data-tip=\""), // QA-116
            "{home}"
        );
        assert!(home.contains("Running on") && home.contains("nothing: no enabled model loaded"));
        // Who the detection API answers (the test state's `lan`), under the status line and
        // again in Usage, with the refused-peer list (none here) beside the first.
        let clients = "Answers Blue Iris from the local network (detection_clients &#34;lan&#34;).";
        assert!(home.contains(&format!(
            "<p class=\"muted\" id=\"home-clients\">{clients}</p>"
        )));
        assert_eq!(home.matches(clients).count(), 2, "{home}");
        // The hardware's More links the Storage card (what uses the disk).
        assert!(home.contains(
            "<div id=\"home-disk\"><span class=\"k\">Disk use</span> <span class=\"v\"><a href=\"/config#storage\">Config &gt; Resources &gt; Storage</a>"
        ));
        // The specs are one line plus More.
        assert!(home.contains("<details class=\"more-line\" id=\"home-hardware\">"));
        assert!(home.contains("OpenVINO devices"));
        // The dataset counts carry the Train area's terms; the review counts fill in from the
        // summary poll (welcome.js).
        for key in ["frames_collected", "frames_to_review", "frames_reviewed"] {
            assert!(home.contains(&format!("data-term=\"{key}\"")), "{key}");
        }
        assert!(home.contains("<span data-home=\"to-review\">&hellip;</span> to review"));
        assert!(!home.contains("Force CPU is on"));
        // Prometheus moved to the footer, Logs is in the rail.
        assert!(home.contains("<a href=\"/logs\"><svg"));
        assert!(home.contains("<a href=\"/prometheus\">Prometheus metrics</a>"));
        assert!(!home.contains("<b>evil</b>") && home.contains("&#60;b&#62;evil"));
        let tag = asset_tag();
        assert!(home.contains(&format!("href=\"/static/style.css?v={tag}\"")));

        let (s, stats) = get_text(&state, "/stats").await;
        assert_eq!(s, StatusCode::OK);
        assert!(!stats.contains("http-equiv=\"refresh\""));
        assert!(stats.contains("<script src=\"/static/stats.js?v="));
        assert!(static_file("stats.js").is_some_and(|js| js.contains("fetch(\"/v1/stats\"")));
        assert!(stats.contains("class=\"stats sticky-first rcards rgrid\""));
        // The device is its spec (a model not loaded: the configured one, legacy `CPU` written
        // as its spec) with the line under it visible (a title a finger cannot open).
        assert!(
            stats.contains("ipcam-general")
                && stats.contains(
                    "<td class=\"dev\" data-label=\"Device\">openvino:cpu<span class=\"sub\">not loaded</span></td>"
                ),
            "{stats}"
        );
        assert!(!stats.contains("<b>evil</b>"));
        // One line: the short state, the reason behind a tap-to-pin "?", the way to its fix.
        assert!(
            stats.contains(
                "<td class=\"state\">Failed <button type=\"button\" class=\"term term-q\" \
                 data-tip=\"model file not found: x.onnx\" data-tip-id=\"state-ipcam-general\" \
                 aria-label=\"About ipcam-general's \
                 state\">?</button> <a href=\"/\">fix on Home</a></td>"
            ),
            "{stats}"
        );
        for key in ["fell_back", "dropped", "queue"] {
            assert!(stats.contains(&format!("data-term=\"{key}\"")), "{key}");
        }
        assert!(stats.contains("<p class=\"muted\" id=\"stats-empty\" hidden>"));

        let (s, json) = get_text(&state, "/v1/stats").await;
        assert_eq!(s, StatusCode::OK);
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["models"][0]["name"], "ipcam-general");
        assert_eq!(v["models"][0]["default"], true);
        assert!(v["residentMemoryBytes"].as_u64().is_some_and(|b| b > 0));
        assert_eq!(
            v["memoryFootprintBytes"].as_u64().is_some(),
            cfg!(target_os = "macos")
        );
        assert_eq!(v["models"][0]["stateClass"], "fail");
        assert_eq!(v["models"][0]["stateShort"], "Failed:");
        assert!(
            v["models"][0]["stateDetail"]
                .as_str()
                .is_some_and(|d| !d.is_empty())
        );
        assert!(static_file("stats.js").is_some_and(|js| js.contains("m.stateShort")));
        assert_eq!(v["models"][0]["runtime"], "-");
        assert_eq!(v["models"][0]["executionProvider"], "not loaded");

        let (s, test) = get_text(&state, "/test").await;
        assert_eq!(s, StatusCode::OK);
        // A failed model is marked in the select, and the page warns before Detect.
        assert!(test.contains(
            "<option value=\"ipcam-general\" selected data-warn=\"ipcam-general is not loaded: it \
             failed, so Detect is refused. Home says why and how to fix it.\">ipcam-general \
             (default) &mdash; not loaded</option>"
        ), "{test}");
        assert!(test.contains(
            "<p class=\"warn\" id=\"model-warn\" role=\"status\">ipcam-general is not loaded"
        ));
        assert!(test.contains("enctype=\"multipart/form-data\""));
        assert!(test.contains("<p class=\"warn\" id=\"test-no-model\" hidden>"));
        // No model enabled: the page says so, and test.js turns Detect off with an empty select.
        let none = crate::server::test_util::test_state_no_models();
        let (_, test) = get_text(&none, "/test").await;
        assert!(
            test.contains(
                "<p class=\"warn\" id=\"test-no-model\">No model is enabled: enable one on \
                 <a href=\"/config#tab-models\">Config &gt; Models</a>.</p>"
            ),
            "{test}"
        );
        assert!(static_file("test.js").is_some_and(|js| js.contains(
            "if (!modelSel.options.length) document.getElementById(\"detect\").disabled = true;"
        )));

        let (s, cfg) = get_text(&state, "/config").await;
        assert_eq!(s, StatusCode::OK);
        assert!(cfg.contains("name=\"models_json\""));
        assert!(cfg.contains("&#34;ipcam-general&#34;"), "{cfg}");
        assert!(cfg.contains("<option value=\"info\" selected>"));
        // One log level control on this page (the Server form); the JSON is under Advanced.
        assert_eq!(cfg.matches("name=\"log_level\"").count(), 1);
        assert!(!cfg.contains("action=\"/v1/logs/level\""));
        assert!(cfg.contains("<summary>Advanced: Models (JSON)</summary>"));
        assert!(cfg.contains("nav class=\"toc tabs\" role=\"tablist\""));
        assert!(cfg.contains("Local models (not in config)"));
        // Tab panels and the deep-link anchors other pages and the README use.
        for id in [
            "tab-models",
            "tab-resources",
            "tab-server",
            "at-models",
            "at-server",
            "at-restart",
            "inference",
            "logging",
            "resources",
            "local-models",
            "custom-model",
            "models-json",
            "pending-box",
            "downloads",
            "tab-accounts",
            "accounts",
            "admin-token",
        ] {
            assert!(cfg.contains(&format!("id=\"{id}\"")), "missing #{id}");
        }
        // Four tabs; the Accounts and API token cards are on the Accounts tab, after the Server
        // form (whose Save bar then covers everything on the Server tab).
        assert!(cfg.contains("<a role=\"tab\" href=\"#tab-accounts\">Accounts</a>"));
        let at = |needle: &str| cfg.find(needle).unwrap_or_else(|| panic!("{needle}"));
        assert!(at("<section class=\"panel\" id=\"tab-server\">") < at("id=\"server\""));
        assert!(at("id=\"server\"") < at("<section class=\"panel\" id=\"tab-accounts\">"));
        assert!(at("<section class=\"panel\" id=\"tab-accounts\">") < at("id=\"accounts\""));
        assert!(at("id=\"accounts\"") < at("id=\"admin-token\""));
        // Server fields with a glossary term keep the term out of their <label>.
        for (input, term) in [
            ("cfg-bind-address", "bind_address"),
            ("cfg-nms-iou", "nms_iou"),
        ] {
            let field =
                &cfg[at(&format!("<label for=\"{input}\">"))..at(&format!("id=\"{input}\""))];
            assert!(
                field.contains("</label> ") && field.contains(&format!("data-term=\"{term}\"")),
                "{field}"
            );
        }
        assert!(cfg.contains("data-term=\"dns_rebinding\""));
        assert!(cfg.contains("Static-box suppression, day and night</label> <button type=\"button\" class=\"term term-q\" data-term=\"static_suppression\""));
        // The models JSON has its own form; the Server form carries the checkbox markers.
        assert!(cfg.contains("id=\"models-json-form\""));
        assert!(cfg.contains("name=\"inference_settings\""));
        assert!(cfg.contains("name=\"image_settings\""));
    }

    #[test]
    fn a_debug_build_embeds_no_page_so_a_page_edit_needs_no_rebuild() {
        for (name, _, embedded) in STATIC_FILES {
            assert_eq!(embedded.is_empty(), cfg!(debug_assertions), "{name}");
        }
        assert_eq!(
            STATIC_CACHE == "no-cache",
            cfg!(debug_assertions),
            "a debug build must show an edit on the next reload"
        );
    }

    /// The `?v=` tag follows the content: one changed byte, a renamed file, a byte moved from
    /// one file to the next or an added file each give another tag; the same files the same tag.
    #[test]
    fn the_asset_tag_changes_when_the_content_does() {
        let base: [(&str, &[u8]); 2] = [("a.js", &b"let x = 1;"[..]), ("b.css", &b"p{}"[..])];
        let tag = content_tag(base);
        assert_eq!(tag.len(), 12);
        assert!(tag.bytes().all(|b| b.is_ascii_hexdigit()), "{tag}");
        assert_eq!(content_tag(base), tag, "the same files");
        let changed: [&[(&str, &[u8])]; 4] = [
            &[("a.js", &b"let x = 2;"[..]), ("b.css", &b"p{}"[..])],
            &[("c.js", &b"let x = 1;"[..]), ("b.css", &b"p{}"[..])],
            &[("a.js", &b"let x = 1"[..]), ("b.css", &b";p{}"[..])],
            &[
                ("a.js", &b"let x = 1;"[..]),
                ("b.css", &b"p{}"[..]),
                ("d.png", &b""[..]),
            ],
        ];
        for files in changed {
            assert_ne!(content_tag(files.iter().copied()), tag, "{files:?}");
        }
        // Every page names its assets with the one tag of this process, fixed at the start.
        assert_eq!(asset_tag(), asset_tag());
        assert!(!asset_tag().is_empty());
    }

    #[cfg(debug_assertions)]
    #[test]
    fn a_debug_build_names_the_page_it_cannot_read() {
        let e = static_body("no-such-page.js", "").unwrap_err().to_string();
        assert!(e.contains("no-such-page.js"), "{e}");
    }

    #[tokio::test]
    async fn static_assets() {
        let state = test_state();
        let (s, h, b) = call(
            &state,
            Request::get("/favicon.ico").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(h[header::CONTENT_TYPE], "image/x-icon");
        assert_eq!(&b[..4], &[0, 0, 1, 0]);
        let (s, h, b) = call(
            &state,
            Request::get("/static/style.css")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        assert!(
            h[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .starts_with("text/css")
        );
        assert!(
            String::from_utf8(b)
                .unwrap()
                .contains(":root[data-theme=\"dark\"] {")
        );
        let (s, _) = get_text(&state, "/nope").await;
        assert_eq!(s, StatusCode::NOT_FOUND);

        // Every page script and the stylesheet, with its Content-Type and cache policy.
        for (name, content_type, _) in STATIC_FILES {
            let body = static_file(name).unwrap();
            assert!(!body.is_empty(), "{name}");
            let (s, h, b) = call(
                &state,
                Request::get(format!("/static/{name}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            assert_eq!(s, StatusCode::OK, "{name}");
            assert_eq!(h[header::CONTENT_TYPE], *content_type, "{name}");
            assert_eq!(h[header::CACHE_CONTROL], STATIC_CACHE, "{name}");
            assert_eq!(b, body.as_bytes(), "{name}");
            if name.ends_with(".js") {
                assert!(content_type.starts_with("text/javascript"), "{name}");
                // Server values come from data-* attributes, never template tags.
                assert!(!body.contains("{{") && !body.contains("{%"), "{name}");
            }
        }
        for name in [
            "theme.js",
            "shell.js",
            "glossary.js",
            "live.js",
            "sort.js",
            "bench-core.js",
            "bench-shell.js",
            "class-picker.js",
            "model-picker.js",
            "config.js",
            "logs.js",
            "stats.js",
            "test.js",
            "welcome.js",
        ] {
            assert!(static_file(name).is_some(), "{name}");
        }
        for uri in ["/static/nope.js", "/static/..%2Fsrc%2Fmain.rs"] {
            let (s, _) = get_text(&state, uri).await;
            assert_eq!(s, StatusCode::NOT_FOUND, "{uri}");
        }
    }

    /// Every file served under `/static/` and the root icons, with its type and SHA-256, one line each
    /// (`scripts/ci/check_move.py`, part `served`, which sets `BOP_SERVED_SNAPSHOT` to keep the list).
    /// The router must answer every name in the tables and the icons. It is also asked for the name of
    /// every file below `assets/`, which may be no served file: so a lost table entry shows in the list.
    #[tokio::test]
    async fn served_files_snapshot() {
        use sha2::{Digest as _, Sha256};
        let state = test_state();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut uris = std::collections::BTreeSet::from(
            [
                "/favicon.ico",
                "/apple-touch-icon.png",
                "/apple-touch-icon-precomposed.png",
            ]
            .map(String::from),
        );
        let tables = STATIC_FILES.iter().map(|(name, _, _)| *name);
        let tables = tables.chain(STATIC_BINARY.iter().map(|(name, _, _)| *name));
        uris.extend(tables.map(|name| format!("/static/{name}")));
        let must_answer = uris.clone();
        let mut folders = vec![root.join("assets")];
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(folder).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    folders.push(path);
                } else {
                    let name = path.file_name().unwrap().to_str().unwrap();
                    uris.insert(format!("/static/{name}"));
                }
            }
        }
        let mut lines = String::new();
        for uri in uris {
            let (s, h, b) = call(&state, Request::get(&uri).body(Body::empty()).unwrap()).await;
            assert!(
                s == StatusCode::OK || !must_answer.contains(&uri),
                "{uri}: {s}"
            );
            if s == StatusCode::OK {
                let content_type = h[header::CONTENT_TYPE].to_str().unwrap();
                let hash = crate::secret::hex(&Sha256::digest(&b));
                lines.push_str(&format!("{uri}\t{content_type} {hash}\n"));
            }
        }
        if let Some(out) = std::env::var_os("BOP_SERVED_SNAPSHOT").filter(|v| !v.is_empty()) {
            let out = root.join(out);
            std::fs::create_dir_all(out.parent().unwrap()).unwrap();
            std::fs::write(out, lines).unwrap();
        }
    }

    /// `uri` with no credential: over HTTPS from another machine, or on the plain port.
    async fn fetch_anonymous(
        state: &Arc<AppState>,
        uri: &str,
        on_plain_port: bool,
    ) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
        let req = from_peer(Request::get(uri).body(Body::empty()).unwrap(), REMOTE);
        let req = if on_plain_port {
            plain(req)
        } else {
            anonymous(req)
        };
        call(state, req).await
    }

    /// The PNG at `uri`, answered to nobody signed in on both ports: its width and height and
    /// whether every pixel is opaque.
    async fn served_png(state: &Arc<AppState>, uri: &str) -> (u32, u32, bool) {
        let mut seen = None;
        for on_plain_port in [false, true] {
            let (s, h, b) = fetch_anonymous(state, uri, on_plain_port).await;
            assert_eq!(s, StatusCode::OK, "{uri} plain={on_plain_port}");
            assert_eq!(h[header::CONTENT_TYPE], "image/png", "{uri}");
            assert_eq!(h[header::CACHE_CONTROL], ICON_CACHE, "{uri}");
            // No session for nobody (the plain port only ever clears the legacy cookie).
            if !on_plain_port {
                assert!(!h.contains_key(header::SET_COOKIE), "{uri}");
            }
            if let Some(first) = &seen {
                assert_eq!(&b, first, "{uri}: the same bytes on both ports");
            }
            seen = Some(b);
        }
        let png = seen.unwrap();
        let img = image::load_from_memory_with_format(&png, image::ImageFormat::Png)
            .unwrap_or_else(|e| panic!("{uri}: {e}"))
            .to_rgba8();
        let opaque = img.pixels().all(|p| p.0[3] == 255);
        (img.width(), img.height(), opaque)
    }

    /// A Home Screen app: the icons iOS asks the root for, the manifest Chrome reads and every
    /// icon it lists, all without a sign-in (browsers fetch them without cookies) and on the
    /// plain port too.
    #[tokio::test]
    async fn the_home_screen_icons_and_manifest_are_open() {
        let state = test_state();
        for uri in ["/apple-touch-icon.png", "/apple-touch-icon-precomposed.png"] {
            // Opaque: iOS shows black where an icon is transparent.
            assert_eq!(served_png(&state, uri).await, (180, 180, true), "{uri}");
        }
        assert_eq!(
            served_png(&state, "/static/apple-touch-icon.png").await,
            (180, 180, true)
        );

        let (s, h, b) = fetch_anonymous(&state, "/static/manifest.webmanifest", true).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(h[header::CONTENT_TYPE], "application/manifest+json");
        let m: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(m["id"], "/");
        assert_eq!(m["name"], "Blue Onyx Prism");
        assert_eq!(m["short_name"], "Prism");
        assert_eq!(m["start_url"], "/");
        assert_eq!(m["scope"], "/");
        assert_eq!(m["display"], "standalone");
        assert_eq!(m["background_color"], "#0f2747");
        assert_eq!(m["theme_color"], "#0f2747");
        let icons = m["icons"].as_array().unwrap();
        let mut purposes = Vec::new();
        for icon in icons {
            let src = icon["src"].as_str().unwrap();
            assert_eq!(icon["type"], "image/png", "{src}");
            let (w, h, opaque) = served_png(&state, src).await;
            assert_eq!(icon["sizes"], format!("{w}x{h}"), "{src}");
            let purpose = icon["purpose"].as_str().unwrap();
            // A maskable icon is cropped by the launcher: it must have no transparent edge.
            if purpose == "maskable" {
                assert!(opaque, "{src}");
            }
            purposes.push((purpose.to_string(), w));
        }
        for want in [("any", 192), ("any", 512), ("maskable", 512)] {
            assert!(
                purposes.contains(&(want.0.to_string(), want.1)),
                "{want:?}: {purposes:?}"
            );
        }
        // Every binary file is served, and listed or the root icon.
        for (name, _, _) in STATIC_BINARY {
            let listed = icons.iter().any(|i| i["src"] == format!("/static/{name}"));
            assert!(listed || *name == "apple-touch-icon.png", "{name}");
        }
    }

    /// Every page links the manifest, the touch icon and a header colour per scheme; signed in,
    /// the nav and the JSON links are there.
    #[tokio::test]
    async fn pages_link_the_manifest_icon_and_theme_colours() {
        let state = test_state();
        let (s, home) = get_text(&state, "/").await;
        assert_eq!(s, StatusCode::OK);
        for want in [
            "<link rel=\"manifest\" href=\"/static/manifest.webmanifest?v=",
            "<link rel=\"apple-touch-icon\" href=\"/apple-touch-icon.png\">",
            "<meta name=\"apple-mobile-web-app-title\" content=\"Prism\">",
            "<meta name=\"theme-color\" content=\"#0f2747\" media=\"(prefers-color-scheme: light)\">",
            "<meta name=\"theme-color\" content=\"#0a0d12\" media=\"(prefers-color-scheme: dark)\">",
            "<nav aria-label=\"Main\"",
            "<div class=\"endpoints\">",
            "id=\"pending-restart\"",
        ] {
            assert!(home.contains(want), "{want}");
        }
        // The theme colours are the header's (`--head`), light then dark: theme.js sets both
        // metas to the page's theme, so the browser's bar matches the page.
        let css = static_file("style.css").unwrap();
        let (light, dark) = css.split_once(":root[data-theme=\"dark\"] {").unwrap();
        let dark = &dark[..dark.find('}').unwrap()];
        assert!(light.contains("--head: #0f2747;"));
        assert!(dark.contains("--head: #0a0d12;"));
        // One dark block, the only theme switch in the sheet; the Review box colours are drawn
        // over a photo and stay the same in both themes.
        assert!(!css.contains("prefers-color-scheme") && !css.contains("light-dark("));
        assert_eq!(css.matches("[data-theme").count(), 1);
        assert!(!dark.contains("--rv-"), "{dark}");
        // theme.js runs blocking before the stylesheet: the first paint is in the theme.
        let theme = home.find("<script src=\"/static/theme.js?v=").unwrap();
        assert!(theme < home.find("<link rel=\"stylesheet\"").unwrap());
        assert!(home.contains("data-theme-switch hidden"));
        // A Home Screen app has no address bar to come back from raw JSON.
        assert!(css.contains(
            "@media (display-mode: standalone) {\n  footer .endpoints { display: none; }\n}"
        ));
    }

    /// A page for nobody signed in (login, setup, a refusal) has nothing that leads to a
    /// sign-in: no nav links, no JSON links, no restart indicator, no sign-out.
    #[tokio::test]
    async fn a_page_without_nav_links_nowhere_it_cannot_open() {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(header::ACCEPT, "text/html".parse().unwrap());
        let page =
            super::super::guard::refused(StatusCode::FORBIDDEN, &headers, "Forbidden", "no".into());
        let body = axum::body::to_bytes(page.into_body(), usize::MAX)
            .await
            .unwrap();
        let html = String::from_utf8(body.to_vec()).unwrap();
        assert!(html.contains("<a class=\"brand\" href=\"/\">"), "{html}");
        assert!(html.contains("rel=\"manifest\""), "{html}");
        for absent in [
            "<nav",
            "href=\"/stats",
            "href=\"/config",
            "class=\"endpoints\"",
            "href=\"/v1/",
            "pending-restart",
            "action=\"/logout\"",
        ] {
            assert!(!html.contains(absent), "{absent}: {html}");
        }
    }

    /// The committed icons are what `scripts/gen_icons.py` draws (CI also runs `--check` in
    /// `scripts/ci/python_self_tests.sh`); skipped without a Python 3 unless
    /// `BOP_REQUIRE_PYTHON` is set.
    #[test]
    fn the_committed_icons_are_what_gen_icons_draws() {
        use crate::training::progress::test_python;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let script = root.join("scripts/gen_icons.py");
        let Some(py) = test_python::python3("gen_icons.py --check") else {
            return;
        };
        let out = test_python::run(py, &["-I", script.to_str().unwrap(), "--check"], "");
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.contains("icons ok"), "{text}");
    }

    /// Attribute names of every tag in `html` (quoted values skipped), with the tag text.
    fn tags(html: &str) -> Vec<(String, Vec<String>)> {
        let mut out = Vec::new();
        let mut rest = html;
        while let Some(start) = rest.find('<') {
            let after = &rest[start + 1..];
            let mut end = after.len();
            let mut quote: Option<char> = None;
            for (i, c) in after.char_indices() {
                match (quote, c) {
                    (Some(q), c) if c == q => quote = None,
                    (Some(_), _) => {}
                    (None, '"' | '\'') => quote = Some(c),
                    (None, '>') => {
                        end = i;
                        break;
                    }
                    _ => {}
                }
            }
            let tag = &after[..end];
            rest = after.get(end + 1..).unwrap_or("");
            // End tags, comments and the doctype carry no attributes.
            if tag.starts_with(['/', '!']) {
                continue;
            }
            let mut names = Vec::new();
            let mut quote: Option<char> = None;
            let mut word = String::new();
            for c in tag.chars() {
                match (quote, c) {
                    (Some(q), c) if c == q => quote = None,
                    (Some(_), _) => {}
                    (None, '"' | '\'') => quote = Some(c),
                    (None, '=') => {
                        names.push(std::mem::take(&mut word).to_ascii_lowercase());
                    }
                    (None, c) if c.is_whitespace() || c == '/' => {
                        if !word.is_empty() {
                            names.push(std::mem::take(&mut word).to_ascii_lowercase());
                        }
                    }
                    (None, c) => word.push(c),
                }
            }
            if !word.is_empty() {
                names.push(word.to_ascii_lowercase());
            }
            out.push((tag.to_string(), names));
        }
        out
    }

    /// The page works under `script-src 'self'; style-src 'self'`: every `<script>` loads a
    /// file or is a JSON data block, and no tag carries an `on*=` handler or a `style=`.
    fn assert_csp_clean(page: &str, html: &str) {
        for (tag, attrs) in tags(html) {
            // The first word is the element name; the rest are attributes.
            let (name, attrs) = attrs
                .split_first()
                .map_or(("", &[][..]), |(n, a)| (n.as_str(), a));
            if name == "script" {
                assert!(
                    attrs.iter().any(|a| a == "src") || tag.contains("type=\"application/json\""),
                    "{page}: inline <{tag}>"
                );
            }
            for a in attrs {
                assert!(
                    !(a.starts_with("on")
                        && a.len() > 2
                        && a[2..].bytes().all(|b| b.is_ascii_lowercase())),
                    "{page}: handler attribute in <{tag}>"
                );
                assert!(a != "style", "{page}: style attribute in <{tag}>");
            }
        }
        // Belt and braces on the raw text.
        assert!(!html.contains("<script>"), "{page}: inline script");
        assert!(!html.contains(" style=\""), "{page}: style attribute");
    }

    #[tokio::test]
    async fn pages_need_no_inline_script_or_style() {
        let state = test_state();
        for page in [
            "/",
            "/stats",
            "/test",
            "/config",
            "/logs",
            "/benchmark/run",
            "/benchmark/compare",
            "/benchmark/tune",
            "/benchmark/history",
            "/benchmark/images",
            "/train/collect",
            "/train/import",
            "/train/autolabel",
            "/train/review",
            "/train/dataset",
            "/train/train",
            "/train/models",
            "/train/jobs",
        ] {
            let (s, html) = get_text(&state, page).await;
            assert_eq!(s, StatusCode::OK, "{page}");
            assert!(html.contains("<script src=\"/static/live.js?v="), "{page}");
            assert_csp_clean(page, &html);
        }
        // A test result page (data: image, JSON in <pre>) and the logs page with capture.
        let img = crate::image::RgbImage {
            width: 8,
            height: 8,
            rgb: vec![100; 8 * 8 * 3],
        };
        let jpeg = crate::image::encode_jpeg(&img, 90).unwrap();
        let mut req = multipart(&[("image", &jpeg), ("model", b"ipcam-general")]);
        req.headers_mut()
            .insert(header::HOST, header::HeaderValue::from_static("127.0.0.1"));
        let (s, _, b) = call(&state, req).await;
        let html = String::from_utf8(b).unwrap();
        assert_eq!(s, StatusCode::OK, "{html}");
        assert!(html.contains("id=\"server-result\""), "{html}");
        assert_csp_clean("/test (POST)", &html);
        let (_, html) = get_text(&logs_state(), "/logs").await;
        assert!(html.contains("data-capacity=\"2000\""), "{html}");
        // logs.js says there when the Show filter hides every event.
        assert!(html.contains("<p class=\"muted\" id=\"log-empty\" role=\"status\" hidden></p>"));
        assert_csp_clean("/logs", &html);

        // The restart page passes its values as data attributes, HTML-escaped (SV-16).
        let html = super::super::config_page::MessageTemplate {
            page: Page::new("config"),
            heading: "Restarting".into(),
            message: "m".into(),
            refresh_secs: 5,
            refresh_url: "/config\"></p><script>alert(1)</script>".into(),
            restarting: true,
            generation: 7,
            epoch: 42,
        }
        .render()
        .unwrap();
        assert_csp_clean("message", &html);
        assert!(html.contains("data-generation=\"7\""), "{html}");
        assert!(html.contains("data-epoch=\"42\""), "{html}"); // QA-113
        assert!(
            html.contains("data-target=\"/config&#34;&#62;&#60;/p&#62;&#60;script&#62;alert(1)&#60;/script&#62;\""),
            "{html}"
        );
    }

    /// Every signed-in page draws the one rail (`page::RAIL`) with exactly its own item marked
    /// current, and names itself on <body> (Review's narrow rail and full width key on it).
    #[tokio::test]
    async fn every_page_draws_the_rail_with_its_own_item_current() {
        use crate::server::page::{Page, RAIL, assert_rail};
        let state = test_state();
        let mut pages: Vec<(String, &str)> = [
            ("/", "home"),
            ("/stats", "stats"),
            ("/test", "test"),
            ("/config", "config"),
            ("/logs", "logs"),
        ]
        .map(|(u, k)| (u.to_string(), k))
        .into();
        for b in ["run", "compare", "tune", "history", "images"] {
            pages.push((format!("/benchmark/{b}"), "benchmark"));
        }
        for g in RAIL {
            for i in g.items.iter().filter(|i| i.href.starts_with("/train/")) {
                pages.push((i.href.to_string(), i.key));
            }
        }
        assert_eq!(pages.len(), 19);
        for (uri, key) in pages {
            let (s, html) = get_text(&state, &uri).await;
            assert_eq!(s, StatusCode::OK, "{uri}");
            assert_rail(&html, key, &uri);
        }
        // The Config page's restart answer (a POST that would restart this state's server); a
        // job action's answer of the Refine tab: `runs::view`'s `each_tab_renders_only_its_own_cards`.
        let restart = crate::server::config_page::MessageTemplate {
            page: Page::new("config"),
            heading: "Restarting".into(),
            message: "m".into(),
            refresh_secs: 5,
            refresh_url: "/config".into(),
            restarting: true,
            generation: 1,
            epoch: 1,
        };
        assert_rail(&restart.render().unwrap(), "config", "restart");
    }

    /// The phone drawer: style.css hides the rail and shows the Menu button under one media query,
    /// and shell.js closes an open drawer when the window leaves it; both name the same query.
    #[test]
    fn the_drawer_and_the_rail_switch_at_one_query() {
        let js = static_file("shell.js").unwrap();
        let q = js.split("var NARROW = \"").nth(1).unwrap();
        let q = &q[..q.find('"').unwrap()];
        let css = static_file("style.css").unwrap();
        let at = format!("@media {q}");
        let rules = css_selectors(css);
        for sel in [".rail-slot", ".rail-menu"] {
            assert!(
                rules
                    .iter()
                    .any(|(within, s)| s == sel && within == std::slice::from_ref(&at)),
                "{sel} under {at}"
            );
        }
    }

    /// The keyboard focus ring: buttons, links, summaries and fields share the one rule that
    /// draws it, and no other rule was pasted into that selector list (a `::placeholder` rule
    /// once was, which took the ring off buttons, links and summaries).
    #[test]
    fn the_focus_ring_rule_keeps_its_whole_selector_list() {
        let css = static_file("style.css").unwrap();
        let rules = css_selectors(css);
        let (within, list) = rules
            .iter()
            .find(|(_, s)| s.split(", ").any(|p| p == "button:focus-visible"))
            .expect("the focus ring rule");
        assert!(within.is_empty(), "{within:?}");
        let parts: Vec<&str> = list.split(", ").collect();
        for want in [
            "button:focus-visible",
            "a:focus-visible",
            "summary:focus-visible",
            "input:focus-visible",
            "select:focus-visible",
            "textarea:focus-visible",
        ] {
            assert!(parts.contains(&want), "{want} in {list}");
        }
        assert!(
            parts.iter().all(|p| p.ends_with(":focus-visible")),
            "{list}"
        );
        let at = css.find("button:focus-visible,").unwrap();
        let body = &css[at..];
        let body = &body[body.find('{').unwrap()..body.find('}').unwrap()];
        assert!(body.contains("outline: 2px solid var(--accent)"), "{body}");
        // Example text has its own rule.
        assert!(
            rules
                .iter()
                .filter(|(_, s)| s.contains("::placeholder"))
                .all(|(_, s)| s == "::placeholder"),
            "::placeholder joined to another selector"
        );
    }

    /// The Models tab's table (`table.tr-results`): a fixed table from a 40rem card, one card per
    /// run below that, chosen by the card's width (a container query on its box), never a table
    /// that scrolls sideways. The set columns leave the Model column at least 6.5rem.
    #[test]
    fn the_models_table_is_cards_below_the_width_its_columns_need() {
        let css = static_file("style.css").unwrap();
        let rules = css_selectors(css);
        let wide = ["@container tr-results (width >= 40rem)".to_string()];
        let narrow = ["@container tr-results (width < 40rem)".to_string()];
        assert!(css.contains(
            ".scroll:has(> table.tr-results) { container: tr-results / inline-size; overflow-x: \
             visible; }"
        ));
        let under =
            |within: &[String], sel: &str| rules.iter().any(|(w, s)| w == within && s == sel);
        assert!(under(&wide, "table.tr-results"), "the fixed table");
        assert!(under(&narrow, "table.tr-results"), "the cards");
        assert!(under(
            &narrow,
            "table.tr-results > tbody > tr > td[data-label]::before"
        ));
        // The set columns, three figures, Speed and the buttons, leave Model 6.5rem of 40.
        let width = |sel: &str| -> f64 {
            let at = css
                .find(&format!("{sel} {{ width: "))
                .unwrap_or_else(|| panic!("{sel}"));
            let rest = &css[at + sel.len() + " { width: ".len()..];
            rest[..rest.find("rem").unwrap()].parse().unwrap()
        };
        let set = 3.0 * width("table.tr-results th.tr-c-num")
            + width("table.tr-results th.tr-c-speed")
            + width("table.tr-results th.tr-c-use");
        assert!(set + 6.5 <= 40.0, "{set}rem of set columns");
        // Nothing of it sticks to an edge: it never scrolls.
        let models = &css[css.find("/* The Models tab. Six columns").unwrap()..];
        let models = &models[..models.find("table.tr-results tr[id^=").unwrap()];
        assert!(!models.contains("sticky"), "{models}");
    }

    /// The Test page marks every model that would not answer Detect now, and says what Detect
    /// gets; a ready model has neither.
    #[test]
    fn the_test_page_warns_for_every_model_that_does_not_answer() {
        use crate::server::status::Kind;
        assert_eq!(model_warning("m", Kind::Ready), ("", String::new()));
        for (kind, note, says) in [
            (
                Kind::Lazy,
                "not loaded yet",
                "the first Detect starts loading it",
            ),
            (
                Kind::Initializing,
                "still loading",
                "gets no detections until it is loaded",
            ),
            (Kind::Failed, "not loaded", "Detect is refused"),
        ] {
            let (n, w) = model_warning("m", kind);
            assert_eq!(n, note);
            assert!(w.starts_with("m is ") && w.contains(says), "{w}");
        }
    }

    #[tokio::test]
    async fn test_page_uses_dispatch_path() {
        let state = test_state();
        let img = crate::image::RgbImage {
            width: 8,
            height: 8,
            rgb: vec![100; 8 * 8 * 3],
        };
        let jpeg = crate::image::encode_jpeg(&img, 90).unwrap();
        let (s, _, b) = call(
            &state,
            multipart(&[
                ("image", &jpeg),
                ("model", b"IPCAM-General.onnx"),
                ("min_confidence", b"0.3"),
            ]),
        )
        .await;
        let page = String::from_utf8(b).unwrap();
        assert_eq!(s, StatusCode::OK);
        assert!(page.contains("Detection failed: Model &#39;ipcam-general&#39; failed to load"));
        assert!(
            page.contains("&#34;command&#34;: &#34;custom&#34;"),
            "{page}"
        );
        assert!(page.contains("value=\"0.3\""));
        // Counted like an API request.
        let w = state.registry.by_name("ipcam-general").unwrap();
        assert_eq!(w.metrics.requests.load(Ordering::Relaxed), 1);

        let (_, _, b) = call(&state, multipart(&[("model", b"ipcam-general")])).await;
        assert!(String::from_utf8(b).unwrap().contains("No image provided"));
        let (_, _, b) = call(&state, multipart(&[("image", &jpeg), ("model", b"zzz")])).await;
        assert!(
            String::from_utf8(b)
                .unwrap()
                .contains("Unknown model &#39;zzz&#39;")
        );
    }

    #[test]
    fn no_objects_line_names_the_threshold_that_ran() {
        // The model's own threshold, its night one when it differs.
        assert_eq!(
            super::no_objects_line("", 0.5, None),
            ("No objects at or above 0.50.".into(), super::LOWER_HINT)
        );
        assert_eq!(
            super::no_objects_line(" ", 0.375, Some(0.3)).0,
            "No objects at or above 0.375 (0.30 on night and IR frames)."
        );
        assert_eq!(
            super::no_objects_line("", 0.4, Some(0.4)).0,
            "No objects at or above 0.40."
        );
        // The form's value wins over both, read like the worker reads it.
        assert_eq!(
            super::no_objects_line("0.3", 0.5, Some(0.2)).0,
            "No objects at or above 0.30."
        );
        assert_eq!(
            super::no_objects_line("45", 0.5, None).0,
            "No objects at or above 0.45."
        );
        assert_eq!(
            super::no_objects_line("500", 0.5, None).0,
            "No objects at or above 0.50."
        );
        assert_eq!(
            super::no_objects_line("abc", 0.6, None).0,
            "No objects at or above 0.60."
        );
        // At the floor there is nothing lower to try.
        assert_eq!(
            super::no_objects_line("0.001", 0.5, None),
            ("No objects at or above 0.01.".into(), "")
        );
    }

    /// QA-114: `assets/test.js` `PrismTestPage.noneLine` / `effective` print what
    /// `no_objects_line` / `worker::effective_threshold` do, over a grid of Threshold field texts,
    /// model thresholds and night thresholds. Needs `node` (skipped without it, unless
    /// `BOP_REQUIRE_NODE=1`).
    #[test]
    fn test_js_none_line_matches_the_rust_sentence() {
        let have_node = std::process::Command::new("node")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
        if !have_node {
            assert!(
                std::env::var("BOP_REQUIRE_NODE").as_deref() != Ok("1"),
                "BOP_REQUIRE_NODE=1 but `node` does not run"
            );
            return;
        }
        let mut cases = Vec::new();
        for text in [
            "", " ", "abc", "0", "-1", "0.005", "0.01", "0.3", "0.5", "1", "45", "50", "100",
            "101", "150",
        ] {
            for model in [0.5_f32, 0.375, 0.01] {
                for night in [None, Some(0.3_f32), Some(0.5), Some(0.01)] {
                    let (line, hint) = super::no_objects_line(text, model, night);
                    cases.push(serde_json::json!({
                        "text": text, "model": model, "night": night,
                        "line": line, "hint": hint,
                        "effective": crate::worker::effective_threshold(
                            text.trim().parse::<f32>().unwrap_or(0.0), model),
                    }));
                }
            }
        }
        let dir = crate::test_dirs::TempDir::new("test-js");
        let driver = dir.join("driver.js");
        std::fs::write(
            &driver,
            r#"
const assert = require('assert'), fs = require('fs'), vm = require('vm');
const ctx = vm.createContext({});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);
const P = vm.runInContext('PrismTestPage', ctx);
for (const c of JSON.parse(process.argv[3])) {
  const m = {t: c.model, night: c.night};
  const [line, hint] = P.noneLine(c.text, m);
  assert.strictEqual(line, c.line, JSON.stringify(c));
  assert.strictEqual(hint, c.hint, JSON.stringify(c));
  const asked = parseFloat(c.text);
  assert.ok(Math.abs(P.effective(asked, c.model) - c.effective) < 1e-6, JSON.stringify(c));
}
assert.strictEqual(P.noneLine('', undefined)[0], 'No objects found.');
console.log('ok');
"#,
        )
        .unwrap();
        let out = std::process::Command::new("node")
            .arg(&driver)
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/test.js"))
            .arg(serde_json::to_string(&cases).unwrap())
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "node failed ({}): {}{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn test_page_says_when_nothing_was_found() {
        let state = test_state();
        let result = |none_found: &str, none_hint: &'static str| super::TestResult {
            summary: "0 object(s) from model 'ipcam-general'".into(),
            none_found: none_found.into(),
            none_hint,
            image_data_uri: String::new(),
            json: "{}".into(),
        };
        let (line, hint) = super::no_objects_line("", 0.5, None);
        let html = super::test_template(&state, "", String::new(), None, Some(result(&line, hint)))
            .render()
            .unwrap();
        assert!(
            html.contains(
                "<p class=\"zero-state\">No objects at or above 0.50. <span class=\"muted\">Lower the threshold to see weaker detections.</span></p>"
            ),
            "{html}"
        );
        assert_csp_clean("/test (no objects)", &html);
        // test.js reads each model's threshold from the select.
        assert!(html.contains("data-thresholds=\"{"), "{html}");
        assert!(html.contains("ipcam-general"), "{html}");
        // An answer with boxes has no such line.
        let html = super::test_template(&state, "", String::new(), None, Some(result("", "")))
            .render()
            .unwrap();
        assert!(!html.contains("zero-state"), "{html}");
    }

    fn logs_state() -> Arc<AppState> {
        let base = test_state();
        let mut state = AppState::new(
            base.registry.clone(),
            base.metrics.clone(),
            base.config_read().clone(),
            base.config_path.clone(),
        );
        state.log_reload = Some(LogReloadHandle::detached(LogLevel::Info));
        Arc::new(state)
    }

    #[tokio::test]
    async fn logs_page_and_endpoint() {
        let state = logs_state();
        let buf = state.log_buffer().unwrap().clone();
        buf.push(
            tracing::Level::INFO,
            "blue_onyx_prism::registry",
            "model ready".into(),
        );
        buf.push(
            tracing::Level::WARN,
            "blue_onyx_prism::server",
            "queue <full>".into(),
        );
        buf.push(tracing::Level::DEBUG, "x", "detail".into());

        let (s, page) = get_text(&state, "/logs").await;
        assert_eq!(s, StatusCode::OK);
        assert!(page.contains("id=\"logview\""));
        // The server's log level (it writes the config) is a form of its own; the view's
        // controls say they act on this page only.
        assert!(page.contains("<form method=\"post\" action=\"/v1/logs/level\" class=\"inline log-level\" id=\"level-form\">"));
        assert!(page.contains("aria-label=\"View (this page only)\""));
        let view = &page[page.find("log-view").unwrap()..];
        assert!(view.contains("id=\"show-level\"") && !view.contains("level-apply"));
        // No log file in tests, so never capped; the notice shows only when it is.
        assert!(!page.contains("reached its size cap"), "{page}");
        let capped = render(&LogsTemplate {
            page: Page::new("logs"),
            log_levels: level_choices("info"),
            available: true,
            capacity: 10,
            file_capped: true,
        });
        let capped = axum::body::to_bytes(capped.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&capped).contains("reached its size cap"));
        assert!(page.contains("<option value=\"info\" selected>info</option>"));
        assert!(page.contains("<a href=\"/logs\" aria-current=\"page\">"));

        let (s, body) = get_text(&state, "/v1/logs").await;
        assert_eq!(s, StatusCode::OK);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["success"], true);
        assert_eq!(v["last"], 3);
        assert_eq!(v["entries"].as_array().unwrap().len(), 3);
        assert_eq!(v["entries"][1]["message"], "queue <full>");
        assert_eq!(v["entries"][1]["level"], "WARN");
        assert_eq!(v["level"], "info");

        let (_, body) = get_text(&state, "/v1/logs?after=1&level=warn").await;
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        let e = v["entries"].as_array().unwrap();
        assert_eq!(e.len(), 1);
        assert_eq!(e[0]["seq"], 2);

        let (_, body) = get_text(&state, "/v1/logs?after=3").await;
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert!(v["entries"].as_array().unwrap().is_empty());
        assert_eq!(v["last"], 3);

        let (s, _) = get_text(&state, "/v1/logs?level=loud").await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        let (s, _) = get_text(&state, "/v1/logs?after=x").await;
        assert_eq!(s, StatusCode::BAD_REQUEST);

        // The level control applies through the handle and is saved.
        let (s, _, b) = call(&state, post_form("/v1/logs/level", "level=debug", false)).await;
        assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
        assert_eq!(
            Config::load(&state.config_path).unwrap().log_level,
            LogLevel::Debug
        );

        // Without a handle the endpoint says so.
        let plain = test_state();
        let (s, body) = get_text(&plain, "/v1/logs").await;
        assert_eq!(s, StatusCode::OK);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["success"], false);
        // Its callers read `error` (answer.rs), logs.js reads `message`.
        assert_eq!(v["error"], NO_LOG_CAPTURE);
        assert_eq!(v["message"], NO_LOG_CAPTURE);
    }

    /// review-bulk.js reads its followed task through `TrainArea.jobs`: the Review tab must load
    /// train-area.js (`train/head.html`, every tab's head) before it.
    #[tokio::test]
    async fn the_review_tab_loads_the_train_area_before_its_bulk_script() {
        let state = test_state();
        let (s, html) = get_text(&state, "/train/review").await;
        assert_eq!(s, StatusCode::OK);
        let area = html.find("/static/train-area.js?v=");
        let bulk = html.find("/static/review-bulk.js?v=");
        assert!(area.is_some() && bulk.is_some(), "both scripts load");
        assert!(area < bulk, "train-area.js before review-bulk.js");
    }

    #[tokio::test]
    async fn train_tabs_load_the_class_picker() {
        let state = test_state();
        for (uri, own_js) in [
            ("/train/review", "/static/review.js?v="),
            ("/train/dataset", "/static/train-dataset.js?v="),
            ("/train/import", "/static/train-import.js?v="),
            ("/train/autolabel", "/static/train-autolabel.js?v="),
            ("/train/train", "/static/train-train.js?v="),
            ("/config", "/static/config.js?v="),
        ] {
            let (s, html) = get_text(&state, uri).await;
            assert_eq!(s, StatusCode::OK, "{uri}");
            if uri == "/train/autolabel" {
                let mp = html.find("/static/model-picker.js?v=");
                assert!(mp.is_some() && mp < html.find(own_js), "{uri}");
            }
            let picker = html.find("/static/class-picker.js?v=");
            let own = html.find(own_js);
            assert!(picker.is_some() && own.is_some(), "{uri}");
            // The picker defines ClassPicker before the page script uses it.
            assert!(picker < own, "{uri}");
        }
        let (_, review) = get_text(&state, "/train/review").await;
        // The date range: two day inputs, a preset select the filters never send (no name), and the
        // two date orders.
        for needle in [
            "<input type=\"date\" name=\"date_from\"",
            "<input type=\"date\" name=\"date_to\"",
            "<input type=\"time\" name=\"time_from\"",
            "<input type=\"time\" name=\"time_to\"",
            "<select id=\"rv-date-preset\"",
            "<option value=\"newest\">Newest first</option>",
            "<option value=\"oldest\">Oldest first</option>",
        ] {
            assert!(review.contains(needle), "{needle}");
        }
        assert!(!review.contains("name=\"rv-date-preset\""));
        // The overview's places, the layout switch, the side panel's width handle (it replaced
        // "Wider panel"), View's Brightness and Contrast (they replaced Brighter / Darker), and no
        // close-up.
        for needle in [
            "id=\"rv-side-top\"",
            "id=\"rv-ov-slot\"",
            "id=\"rv-ov-layout\"",
            "data-view=\"ov-layout\"",
            "id=\"rv-side-resize\"",
            "id=\"rv-bright\"",
            "id=\"rv-contrast\"",
            "id=\"rv-tag-size\"",
        ] {
            assert!(review.contains(needle), "{needle}");
        }
        for gone in [
            "rv-crop",
            "rv-side-wide",
            "data-view=\"brighter\"",
            "data-view=\"darker\"",
        ] {
            assert!(!review.contains(gone), "{gone}");
        }
        // Top to bottom (and in the tab order): the HUD, the frame box, the view buttons under it.
        let at = |needle: &str| review.find(needle).unwrap_or_else(|| panic!("{needle}"));
        assert!(
            at("class=\"rv-hud\"") < at("class=\"rv-frame-box\"")
                && at("class=\"rv-frame-box\"") < at("rv-tools\""),
            "HUD, then the frame box, then the tools"
        );
        // The finger rules (pinch, two-tap box, one finger's drag) come before the page script
        // that reads them.
        let touch = review.find("/static/review-touch.js?v=");
        assert!(
            touch.is_some() && touch < review.find("/static/review.js?v="),
            "review-touch.js before review.js"
        );
        assert!(static_file("review-touch.js").is_some_and(|js| js.contains("ReviewTouch")));
        // The need sentences too.
        let need = review.find("/static/review-need.js?v=");
        assert!(
            need.is_some() && need < review.find("/static/review.js?v="),
            "review-need.js before review.js"
        );
        assert!(static_file("review-need.js").is_some_and(|js| js.contains("ReviewNeed")));
        // The parts split out of review.js (QA-139): each before it, each defining its global.
        for (file, global) in [
            ("review-draft.js", "ReviewDraft"),
            ("review-pace.js", "ReviewPace"),
            ("review-keys.js", "ReviewKeys"),
            ("review-bulk.js", "ReviewBulk"),
            ("review-view.js", "ReviewView"),
            ("review-spots.js", "ReviewSpots"),
            ("review-panel-width.js", "ReviewPanelWidth"),
            ("review-filters.js", "ReviewFilters"),
            ("review-rescan.js", "ReviewRescan"),
            ("review-lock.js", "ReviewLock"),
        ] {
            let part = review.find(&format!("/static/{file}?v="));
            assert!(
                part.is_some() && part < review.find("/static/review.js?v="),
                "{file} before review.js"
            );
            assert!(
                static_file(file).is_some_and(|js| js.contains(&format!("globalThis.{global} ="))),
                "{file}"
            );
        }
        for id in ["rv-draw", "rv-redraw", "rv-view-menu"] {
            assert!(review.contains(&format!("id=\"{id}\"")), "missing #{id}");
        }
        assert!(review.contains("id=\"rv-label-picker\""));
        assert!(review.contains("id=\"rv-show-picker\""));
        assert!(review.contains("<option value=\"both\">found by 2+ labelers</option>"));
        // The dataset check's suggestions (auto=refine; the Refine tab links here with a kind).
        assert!(review.contains("<option value=\"refine\">dataset check suggestions</option>"));
        assert!(review.contains("<select name=\"refine_kind\">"));
        let (_, dataset) = get_text(&state, "/train/dataset").await;
        assert!(dataset.contains("id=\"rv-classes-picker\""));
        let (_, import) = get_text(&state, "/train/import").await;
        assert!(import.contains("id=\"import-al-picker\""));
        let (_, training) = get_text(&state, "/train/autolabel").await;
        assert!(training.contains("id=\"al-picker\""));
        assert!(training.contains("name=\"mode\" value=\"labelers\""));
        assert!(training.contains("name=\"mode\" value=\"model\""));
        assert!(training.contains("id=\"al-hide-unticked\""));
        assert!(training.contains("id=\"al-preset\""));
        assert!(training.contains("id=\"al-model-picker\""));
        assert!(training.contains("name=\"sam3_threshold\""));
        assert!(training.contains("<option value=\"both\">found by 2+ labelers</option>"));
    }

    /// Phones: the page may use the whole screen (notch insets reach the CSS only with
    /// `viewport-fit=cover`), follows the system's light / dark choice from the first paint, and
    /// can always be zoomed (WCAG 1.4.4: never `maximum-scale` or `user-scalable`).
    #[tokio::test]
    async fn the_base_page_covers_the_screen_and_stays_zoomable() {
        let state = test_state();
        for uri in [
            "/",
            "/config",
            "/train/review",
            "/benchmark/compare",
            "/logs",
        ] {
            let (s, html) = get_text(&state, uri).await;
            assert_eq!(s, StatusCode::OK, "{uri}");
            assert!(
                html.contains("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">"),
                "{uri}"
            );
            assert!(
                html.contains("<meta name=\"color-scheme\" content=\"light dark\">"),
                "{uri}"
            );
            assert!(
                !html.contains("user-scalable") && !html.contains("maximum-scale"),
                "{uri}: the page must stay zoomable"
            );
        }
        let css = static_file("style.css").unwrap();
        // The insets are 0 without `viewport-fit=cover`: every use of them depends on it.
        assert!(css.contains("env(safe-area-inset-bottom)"));
        assert!(css.contains("env(safe-area-inset-left)"));
    }

    /// The declarations of each rule of `css` as (property, value), comments left out. Nested
    /// blocks (`@media`) give their inner rules; a rule is what follows the last `{` before a `}`.
    fn css_rules(css: &str) -> Vec<Vec<(String, String)>> {
        let mut text = String::with_capacity(css.len());
        let mut rest = css;
        while let Some(start) = rest.find("/*") {
            text.push_str(&rest[..start]);
            rest = rest[start..]
                .find("*/")
                .map_or("", |end| &rest[start + end + 2..]);
        }
        text.push_str(rest);
        text.split('}')
            .filter_map(|chunk| chunk.rsplit_once('{').map(|(_, body)| body))
            .map(|body| {
                body.split(';')
                    .filter_map(|d| d.split_once(':'))
                    .map(|(p, v)| (p.trim().to_ascii_lowercase(), v.trim().to_string()))
                    .collect()
            })
            .collect()
    }

    /// Each style rule's selector in `css` with the at-rule preludes around it (outermost
    /// first), comments and quoted strings skipped.
    fn css_selectors(css: &str) -> Vec<(Vec<String>, String)> {
        let (mut out, mut stack, mut prelude) = (Vec::new(), Vec::<String>::new(), String::new());
        let mut chars = css.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '/' if chars.peek() == Some(&'*') => {
                    chars.next();
                    let mut last = ' ';
                    for d in chars.by_ref() {
                        if last == '*' && d == '/' {
                            break;
                        }
                        last = d;
                    }
                }
                '"' | '\'' => {
                    prelude.push(c);
                    for d in chars.by_ref() {
                        prelude.push(d);
                        if d == c {
                            break;
                        }
                    }
                }
                '{' => {
                    let p = prelude.split_whitespace().collect::<Vec<_>>().join(" ");
                    if !p.starts_with('@') {
                        out.push((stack.clone(), p.clone()));
                    }
                    stack.push(p);
                    prelude.clear();
                }
                '}' => {
                    stack.pop();
                    prelude.clear();
                }
                ';' => prelude.clear(),
                _ => prelude.push(c),
            }
        }
        out
    }

    #[test]
    fn css_selectors_know_their_media_blocks() {
        let got = css_selectors(
            "a:hover { x: \"}\" } /* b:hover { } */\n@media (hover: hover) { b:hover { y: 1; } }\nc { }",
        );
        assert_eq!(got.len(), 3, "{got:?}");
        assert_eq!(got[0], (vec![], "a:hover".to_string()));
        assert_eq!(got[1].0, vec!["@media (hover: hover)".to_string()]);
        assert_eq!(got[2], (vec![], "c".to_string()));
    }

    /// The shell's small fixes: a finger gets a 44 px hit box on the term chips, the table heads'
    /// sort buttons (not beside a "?", whose box would overlap) and the brand links; Review's
    /// narrow rail puts a badge right of its icon and fits a short window; a card that starts with
    /// an h3 opens without a blank band.
    #[test]
    fn shell_hit_boxes_narrow_rail_and_card_heads() {
        let css = static_file("style.css").unwrap();
        let rules = css_selectors(css);
        let within = |media: &str, sel: &str| {
            rules.iter().any(|(w, s)| {
                w.iter().any(|m| m.contains(media)) && s.split(',').any(|x| x.trim() == sel)
            })
        };
        for sel in [
            "button.term.chip::before",
            "th:not(:has(.term-q)) .th-sort::before",
            ".topbar .brand::before",
            ".rail .brand::before",
        ] {
            assert!(within("pointer: coarse", sel), "{sel}");
        }
        assert!(
            !rules
                .iter()
                .any(|(_, s)| s.split(',').any(|x| x.trim() == "th .th-sort::before")),
            "a sort button beside a ? gets no hit box"
        );
        // Room for "132" or "9.5k" (cut to "1…" once): from just past the icon's middle out to
        // the rail's own right padding, 3 px sides.
        assert!(css.contains(
            ".shell[data-page=\"review\"] .rail-slot .rail-badge { position: absolute; top: -2px; \
             left: calc(50% + 0.5rem); max-width: calc(50% - 0.5rem + var(--sp-1));"
        ));
        assert!(css.contains(".rail-slot .rail { padding-left: max(var(--sp-1), env(safe-area-inset-left)); padding-right: var(--sp-1); }"));
        assert!(css.contains(
            ".shell[data-page=\"review\"] .rail-slot .theme-switch legend { position: absolute; \
             width: 1px; height: 1px;"
        ));
        assert!(within(
            "pointer: fine",
            ".shell[data-page=\"review\"] .rail-slot nav a"
        ));
        assert!(
            rules
                .iter()
                .any(|(w, s)| w.is_empty() && s.starts_with(".card > :is(h2, h3):nth-child(1 of "))
        );
    }

    /// Nothing inside a sideways scroller widens the page: `.scroll` is the containing block of a
    /// header's absolute `.sr-only` text (it landed past the window's edge and scrolled the whole
    /// Config page), and the Config Models table turns into cards by its box's width (container
    /// `mc`), never by the window's, so it never needs a sideways scroll of its own.
    #[test]
    fn scrollers_hold_what_is_inside_them() {
        let css = static_file("style.css").unwrap();
        let rules = css_selectors(css);
        let body = |sel: &str| {
            let i = css
                .find(&format!("\n{sel} {{"))
                .unwrap_or_else(|| panic!("{sel}"));
            let rest = &css[i..];
            rest[..rest.find('}').unwrap()].to_string()
        };
        assert!(body(".scroll").contains("position: relative"));
        assert!(body(".scroll:has(> table.model-card)").contains("container: mc / inline-size"));
        let cards: Vec<&Vec<String>> = rules
            .iter()
            .filter(|(_, sel)| sel == "table.model-card > thead")
            .map(|(within, _)| within)
            .collect();
        assert!(
            cards
                .iter()
                .any(|w| w.iter().any(|p| p.starts_with("@container mc (width <"))),
            "{cards:?}"
        );
        assert!(
            !cards
                .iter()
                .any(|w| w.iter().any(|p| p.contains("max-width: 900px"))),
            "the window no longer decides: {cards:?}"
        );
        // An in-place row menu's items are as wide as their words: a narrow last column once
        // squeezed them to one letter per line.
        assert!(
            body("details.row-menu.in-place .row-menu-items").contains("min-width: max-content")
        );
        assert!(!css.contains(".row-menu-items { min-width: 0; }"));
        assert!(css.contains("table.model-card > tbody > tr > td:empty { display: none; }"));
        // Home's Models and Stats: cards while their box is narrower than the table needs, the
        // phones' Sort by with them; the device wraps instead of being cut.
        assert!(body(".cq-cards").contains("container: cq-cards / inline-size"));
        assert!(body(".cq-cards.cq-wide").contains("container-name: cq-cards-wide"));
        for name in ["cq-cards", "cq-cards-wide"] {
            let within = |sel: &str| {
                rules.iter().any(|(w, s)| {
                    s == sel
                        && w.iter()
                            .any(|p| p.starts_with(&format!("@container {name} (width <")))
                })
            };
            for sel in [
                "table.rcards > thead",
                ".sort-tools .sort-by",
                ".scroll:has(> table.rcards)",
                "table.stats.rcards td:first-child",
            ] {
                assert!(within(sel), "{name}: {sel}");
            }
        }
        let home = include_str!("../../templates/welcome.html");
        let stats = include_str!("../../templates/stats.html");
        assert!(home.contains(
            "<div class=\"cq-cards\"><div class=\"scroll\">\n<table class=\"models rcards\""
        ));
        assert!(stats.contains("<div class=\"cq-cards cq-wide\"><div class=\"scroll\""));
        assert!(css.contains("table.models td.dev, table.stats td.dev { white-space: normal;"));
        assert!(!css.contains("td.trunc"));
        assert!(!home.contains("class=\"trunc\"") && !stats.contains("class=\"trunc\""));
    }

    /// Phones and tablets: a tap leaves `:hover` set (iOS until the next tap elsewhere), so a
    /// hover fill such as `button.danger:hover` stayed red after a tap and a cancelled confirm.
    /// Every `:hover` rule is inside an `@media` whose condition has `hover: hover`; the
    /// `:focus-visible` and `[aria-expanded]` twins that shared a rule with one stay outside.
    #[test]
    fn hover_styles_apply_only_where_a_pointer_hovers() {
        let css = static_file("style.css").unwrap();
        let rules = css_selectors(css);
        let bare: Vec<&String> = rules
            .iter()
            .filter(|(within, sel)| {
                sel.contains(":hover")
                    && !within
                        .iter()
                        .any(|w| w.starts_with("@media") && w.contains("hover: hover"))
            })
            .map(|(_, sel)| sel)
            .collect();
        assert!(
            bare.is_empty(),
            ":hover outside @media (hover: hover): {bare:?}"
        );
        assert!(
            rules.iter().filter(|(_, s)| s.contains(":hover")).count() >= 20,
            "the parser finds the hover rules"
        );
        for twin in [
            ".rail nav a[aria-current=\"page\"]",
            "button.browse-item:focus-visible",
            "button.term[aria-expanded=\"true\"]",
            "button.term.chip[aria-expanded=\"true\"]",
        ] {
            assert!(
                rules
                    .iter()
                    .any(|(within, s)| s == twin && within.is_empty()),
                "{twin} applies without hover"
            );
        }
        // A line chart scrolls up and down and pinch-zooms under a finger and scrubs sideways
        // (on the svg: Chrome ignores touch-action on its shapes).
        assert!(css.contains(
            "svg.thr-chart:not(.pb-scatter), .thr-chart .thr-hit { touch-action: pan-y pinch-zoom; }"
        ));
    }

    /// Whether `value` holds a plain `vh` length (`65vh`, `100vh`; not `dvh` / `svh` / `lvh`).
    fn plain_vh(value: &str) -> bool {
        let b = value.as_bytes();
        value
            .match_indices("vh")
            .any(|(i, _)| i > 0 && b.get(i - 1).is_some_and(u8::is_ascii_digit))
    }

    #[test]
    fn css_rules_reads_declarations_inside_media_blocks() {
        let rules = css_rules(
            "a { height: 1vh; /* x: 2vh; */ }\n@media (max-width: 1px) { b { max-height: 3vh; max-height: 3dvh } }",
        );
        assert_eq!(
            rules[0],
            vec![("height".to_string(), "1vh".to_string())],
            "comments are no declarations"
        );
        assert_eq!(rules[1].len(), 2);
        assert!(plain_vh("calc(100vh - 1rem)") && !plain_vh("90dvh") && !plain_vh("80svh"));
    }

    /// The Review legend's swatches and chips use `--rv-*`, the canvas draws with review.js
    /// `COLORS`: each `--rv-<name>` token is the colour of the same name there (`sug-drop` =
    /// `sugDrop`), so the legend shows what the frame shows.
    #[test]
    fn the_review_box_tokens_are_the_canvas_colours() {
        let css = static_file("style.css").unwrap();
        let js = static_file("review.js").unwrap();
        let colors = &js[js.find("var COLORS = {").unwrap()..];
        let colors = &colors[..colors.find("};").unwrap()];
        let mut seen = 0;
        for line in css.lines() {
            let Some((name, value)) = line
                .trim()
                .strip_prefix("--rv-")
                .and_then(|l| l.strip_suffix(';'))
                .and_then(|l| l.split_once(": "))
            else {
                continue;
            };
            if !value.starts_with('#') {
                continue;
            }
            let key = match name.split_once('-') {
                Some((a, b)) => format!("{a}{}{}", b[..1].to_uppercase(), &b[1..]),
                None => name.to_string(),
            };
            assert!(
                colors.contains(&format!("{key}: '{value}'")),
                "--rv-{name}: {value} is not COLORS.{key}"
            );
            seen += 1;
        }
        assert!(seen >= 10, "the tokens are found: {seen}");
    }

    /// One chip class (`.chip` + a tone) replaced the per-page ones, which style.css no longer
    /// styles: no template, script or Rust string names them (scripts build class names too).
    #[test]
    fn no_page_names_a_removed_chip_class() {
        const REMOVED: [&str; 6] = [
            "rv-chip",
            "bn-chip",
            "cp-badge",
            "rv-hud-chip",
            "chip-nc",
            "chip-same",
        ];
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p
                    .extension()
                    .is_some_and(|x| x == "html" || x == "js" || x == "css" || x == "rs")
                {
                    out.push(p);
                }
            }
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = Vec::new();
        for dir in ["templates", "assets", "src"] {
            walk(&root.join(dir), &mut files);
        }
        assert!(files.len() > 100, "{}", files.len());
        for f in files.iter().filter(|f| !f.ends_with("server/pages.rs")) {
            let text = std::fs::read_to_string(f).unwrap();
            for name in REMOVED {
                assert!(!text.contains(name), "{} names .{name}", f.display());
            }
        }
    }

    /// `button.term` resets colour, fill and border (0,1,1 beats `.chip`), so a chip that is also
    /// a term (Compare's `same`, Tune's reasons) lost its look: a tone sets only `--chip-*`
    /// tokens and the one rule that paints them also names `button.term.chip`, after the
    /// `button.term` rules it must win against at equal specificity.
    #[test]
    fn a_term_chip_keeps_its_tone() {
        let css = static_file("style.css").unwrap();
        let rule = |selector: &str| -> (usize, &str) {
            let at = css
                .find(&format!("\n{selector} {{"))
                .unwrap_or_else(|| panic!("{selector}"));
            let body = &css[at..];
            (
                at,
                &body[body.find('{').unwrap() + 1..body.find('}').unwrap()],
            )
        };
        let (paint_at, paint) = rule(".chip, button.term.chip");
        for d in [
            "background: var(--chip-bg)",
            "color: var(--chip-fg)",
            "border: 1px solid var(--chip-bd)",
        ] {
            assert!(paint.contains(d), "{d}");
        }
        for before in ["button.term", "button.term[aria-expanded=\"true\"]"] {
            assert!(rule(before).0 < paint_at, "{before} comes first");
        }
        for tone in [
            ".chip",
            ".chip.ok",
            ".chip.warn",
            ".chip.bad",
            ".chip.info",
            ".chip.likely",
            ".chip.drawn",
            ".chip.refine",
        ] {
            let decls: Vec<_> = rule(tone)
                .1
                .split(';')
                .filter_map(|d| d.split_once(':'))
                .collect();
            assert_eq!(decls.len(), 3, "{tone}");
            for (prop, value) in decls {
                assert!(prop.trim().starts_with("--chip-"), "{tone} sets {prop}");
                assert!(
                    value.trim().starts_with("var(--"),
                    "{tone}: {value} is a token"
                );
            }
        }
    }

    /// Phones: `vh` is the tallest viewport (toolbars hidden), so a panel or dialog sized by it
    /// runs under the browser's toolbars. Each such height is followed by a `dvh` / `svh` one in
    /// the same rule (the `vh` stays first as the fallback). iOS inflates text in landscape
    /// unless told not to.
    #[test]
    fn heights_follow_the_visible_screen_and_text_keeps_its_size() {
        let css = static_file("style.css").unwrap();
        let mut missing = Vec::new();
        for rule in css_rules(css) {
            for (i, (prop, value)) in rule.iter().enumerate() {
                if !matches!(prop.as_str(), "height" | "max-height" | "min-height")
                    || !plain_vh(value)
                {
                    continue;
                }
                let followed = rule
                    .iter()
                    .skip(i + 1)
                    .any(|(p, v)| p == prop && (v.contains("dvh") || v.contains("svh")));
                if !followed {
                    missing.push(format!("{prop}: {value}"));
                }
            }
        }
        assert!(
            missing.is_empty(),
            "vh without a dvh/svh after it: {missing:?}"
        );
        // The ones the phone pass is about, by name (the parser above could miss a rule).
        for needle in [
            "height: calc(100vh - 1rem); height: calc(100dvh - 1rem);",
            "height: 65vh;\n  height: 65dvh;",
            "max-height: calc(100vh - 24px); max-height: calc(100dvh - 24px);",
            ".browse-list { max-height: 60vh; max-height: 60dvh;",
        ] {
            assert!(css.contains(needle), "{needle}");
        }
        let html_rule = css_rules(css)
            .into_iter()
            .find(|r| r.iter().any(|(p, _)| p == "-webkit-text-size-adjust"))
            .expect("-webkit-text-size-adjust is set");
        assert!(
            html_rule
                .iter()
                .any(|(p, v)| p == "text-size-adjust" && v == "100%")
        );
        // The on-screen keyboard lets the sticky bars scroll away (live.js sets the class).
        assert!(css.contains("html.kb-open .action-bar { position: static; }"));
        assert!(
            static_file("live.js").is_some_and(|js| js.contains("PrismViewport")
                && js.contains("\"kb-open\"")
                && js.contains("\"--toc-h\""))
        );
    }

    /// The server-side file browser is one include on every page that has it: Close at the top,
    /// Use / Cancel at the bottom, and browse.js loaded once.
    #[tokio::test]
    async fn every_browse_dialog_has_a_close_button_and_one_script() {
        let state = test_state();
        for uri in [
            "/config",
            "/benchmark/run",
            "/benchmark/compare",
            "/train/review",
            "/train/dataset",
            "/train/collect",
        ] {
            let (s, html) = get_text(&state, uri).await;
            assert_eq!(s, StatusCode::OK, "{uri}");
            assert_eq!(
                html.matches("<dialog id=\"browse-dialog\">").count(),
                1,
                "{uri}"
            );
            assert!(
                html.contains("id=\"browse-close\" class=\"small secondary\" aria-label=\"Close\""),
                "{uri}"
            );
            assert!(html.contains("id=\"browse-cancel\""), "{uri}");
            assert_eq!(html.matches("/static/browse.js?v=").count(), 1, "{uri}");
        }
        let js = static_file("browse.js").unwrap();
        assert!(js.contains("(pointer: fine)") && js.contains("browse-close"));
    }

    /// The "Start anyway" box beside a memory commit refusal: in each page with a preview that
    /// shows one, a hidden, disabled checkbox row (named `ignore_memory_check` where a native form or
    /// the page posts it), shown only by `PrismMemory.sync` with the preview's `memory`; and a
    /// hidden check row stays hidden (`form label` sets display).
    #[test]
    fn the_start_anyway_box_is_hidden_until_a_preview_has_a_memory_refusal() {
        for (page, id, named) in [
            (
                include_str!("../../templates/train/autolabel.html"),
                "al-memory-anyway",
                true,
            ),
            (
                include_str!("../../templates/train/refine.html"),
                "refine-memory-anyway",
                true,
            ),
            (
                include_str!("../../templates/train/train.html"),
                "train-memory-anyway",
                true,
            ),
            (
                include_str!("../../templates/train/review.html"),
                "rv-suggest-anyway",
                false,
            ),
        ] {
            let at = page
                .find(&format!("id=\"{id}\""))
                .unwrap_or_else(|| panic!("{id} missing"));
            let start = page[..at].rfind("<label").unwrap();
            let end = at + page[at..].find("</label>").unwrap();
            let row = &page[start..end];
            assert!(row.contains(" hidden>"), "{id} is not hidden: {row}");
            assert!(
                row.contains("type=\"checkbox\"") && row.contains(" disabled>"),
                "{row}"
            );
            assert!(row.contains("data-memory-label"), "{row}");
            assert_eq!(row.contains("name=\"ignore_memory_check\""), named, "{row}");
            assert!(!row.contains(" checked"), "it starts unticked: {row}");
        }
        for (js, id) in [
            ("train-autolabel.js", "al-memory-anyway"),
            ("train-train.js", "train-memory-anyway"),
            ("train-refine.js", "refine-memory-anyway"),
            ("review-bulk.js", "rv-suggest-anyway"),
        ] {
            let text = static_file(js).unwrap();
            assert!(
                text.contains(id) && text.contains("PrismMemory.sync"),
                "{js}: {id}"
            );
        }
        assert!(
            static_file("live.js")
                .unwrap()
                .contains("root.PrismMemory = {")
        );
        assert!(
            static_file("style.css")
                .unwrap()
                .contains("label.check[hidden] { display: none; }")
        );
        // The JSON pages send the field by name.
        assert!(
            static_file("train-refine.js")
                .unwrap()
                .contains("o.ignore_memory_check = true")
        );
        assert!(
            static_file("review-bulk.js")
                .unwrap()
                .contains("body.ignore_memory_check = true")
        );
    }
}
