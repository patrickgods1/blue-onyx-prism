//! Stats: the page (`GET /stats`), its data (`GET /v1/stats`) and the Prometheus scrape
//! (`GET /prometheus`).

use super::format_uptime;
use crate::metrics::{DropReason, Histogram};
use crate::registry::ModelRegistry;
use crate::server::page::Page;
use crate::server::{AppState, blocking, default_name, render, state_view};
use crate::startup::ModelState;
use crate::sync::RwLockExt;
use crate::worker::WorkerHandle;
use askama::Template;
use axum::Json;
use axum::extract::State;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;
use std::sync::atomic::Ordering;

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
    /// Its place in the benchmark ranking (as [`super::welcome::ModelRow::best`]).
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
pub(in crate::server) fn ort_version(reg: &ModelRegistry) -> Option<String> {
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

pub(in crate::server) async fn stats_page(State(state): State<Arc<AppState>>) -> Response {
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

/// [`crate::server::benchmark::model_ranks`] off the runtime threads (a new results file is parsed).
async fn ranks(state: &Arc<AppState>) -> Arc<std::collections::HashMap<String, usize>> {
    let state = state.clone();
    blocking(move || crate::server::benchmark::model_ranks(&state)).await
}

pub(in crate::server) async fn stats_json(
    State(state): State<Arc<AppState>>,
) -> Json<serde_json::Value> {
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
pub(in crate::server) async fn prometheus(State(state): State<Arc<AppState>>) -> Response {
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
