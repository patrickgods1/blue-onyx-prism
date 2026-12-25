//! Home (`GET /`): the page's models, devices, runtimes and collector lines. Its first line, the
//! banner and a failed model's fix are decided in [`crate::server::home`].

use super::format_uptime;
use crate::registry::ModelRegistry;
use crate::resources::catalog::ResourceKind;
use crate::server::devices::{devices_snapshot, force_cpu_note, profile_view};
use crate::server::page::Page;
use crate::server::{AppState, blocking, default_name, render, state_view_with};
use crate::sync::RwLockExt;
use crate::worker::WorkerHandle;
use askama::Template;
use axum::extract::State;
use axum::response::Response;
use std::sync::Arc;
use std::sync::atomic::Ordering;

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
    /// A failed model's one-line reason and its fix ([`crate::server::home::failure`]).
    fail: Option<crate::server::home::Failure>,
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

/// What Home's first lines need of a served model: its [`crate::server::status::Kind`]; if it failed, why
/// ([`crate::server::home::Why`]: from what this generation's provision lists it waiting for, never from
/// its message); if it is Ready, whether it left a device that hangs. Where another OpenVINO runs
/// (`openvino_runs`), a model did not fail for want of ours.
fn home_facts(
    w: &WorkerHandle,
    provision: Option<&crate::resources::provision::Provision>,
    openvino_runs: bool,
) -> crate::server::home::Facts {
    let kind = crate::server::status::kind_of(w);
    let why = (kind == crate::server::status::Kind::Failed).then(|| {
        let waits: Vec<crate::server::home::Waiting> = provision.map_or_else(Vec::new, |p| {
            p.blocks(&w.name)
                .iter()
                .filter(|b| !openvino_runs || b.resource.kind != ResourceKind::OpenVinoRuntime)
                .map(|b| crate::server::home::Waiting {
                    id: b.resource.id.to_string(),
                    title: b.resource.title.to_string(),
                    installed: p.block_installed(b),
                })
                .collect()
        });
        let auto_download_off = provision.is_some_and(|p| !p.auto_download);
        crate::server::home::why_failed(w.is_stuck(), waits, auto_download_off)
    });
    crate::server::home::Facts {
        name: w.name.clone(),
        key: crate::registry::normalize_name(&w.name),
        kind,
        why,
        gpu_hung: crate::server::home::gpu_hung(w, crate::worker::hung_device),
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
    /// The first line, the banner and the "Running on" value ([`crate::server::home::view`]).
    status: crate::server::home::View,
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
    /// that lets them in ([`crate::server::network::clients::home_banner`]). Signed-in Home only.
    detection_refused: Vec<String>,
    /// Who the detection API answers ([`crate::server::home::clients_line`]), under the status line and
    /// in Usage.
    clients_line: String,
}

pub(in crate::server) async fn welcome(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || welcome_page(&state, &crate::training::capability_now())).await
}

/// Home on a machine that can train `cap`.
fn welcome_page(state: &AppState, cap: &crate::training::capability::Capability) -> Response {
    let reg = &state.registry;
    let snap = devices_snapshot(state);
    let default = default_name(reg);
    let pending = crate::config_merge::pending(&state.running(), &state.config_read());
    let ranks = crate::server::benchmark::model_ranks(state);
    let provision = state.resources.as_ref().map(|r| r.provision.clone());
    let workers = reg.workers();
    let openvino_runs = another_openvino_runs(
        &reg.runtime_info.available_devices,
        crate::backend::libs::loaded_openvino_c().as_deref(),
        &state.running().data_root(),
    );
    let facts: Vec<crate::server::home::Facts> = workers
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
                fail: f
                    .why
                    .as_ref()
                    .map(|why| crate::server::home::failure(&f.key, why)),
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
    let status = crate::server::home::view(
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
        detection_refused: crate::server::network::clients::home_banner(state),
        clients_line: crate::server::home::clients_line(
            &crate::config::DetectionClients::effective(
                state.config_read().detection_clients.as_ref(),
                state.network.snapshot().container,
            ),
        ),
    })
}

#[cfg(test)]
mod tests;
