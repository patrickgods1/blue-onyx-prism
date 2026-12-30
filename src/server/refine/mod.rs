//! The Refine tab of the Train area (`GET /train/refine`, admin only): starts the dataset check
//! ([`crate::training::refine`]) and shows what it found. Three JSON routes serve the page
//! (`assets/train-refine.js`):
//!
//! - `GET /v1/refine`: the folder under review, the parsed `refine/report.json` of the last full
//!   check (`report`; null when there is none, with `report_problem` when it is damaged or newer
//!   than this build) and `refine/report-quick.json` of the last quick check (`quick_report`,
//!   `quick_report_problem`), the open suggestions
//!   per kind (a walk of the label files, off the async workers, kept 60 s per folder and class
//!   list and dropped when a check starts or ends or a save changes a frame's suggestions; the
//!   Train area's strip reads them through [`open_cached`], which never waits for a walk and takes
//!   a kept count up to 10 min old), the check in the queue, the newest finished
//!   one, and what the form needs of this machine;
//! - `GET /v1/refine/preview`: what a check would do ([`check::preview`]), no GPU, download or
//!   write;
//! - `POST /v1/refine/check`: plans the check, hands it the registry's runtimes for the fold models'
//!   predictions (no second OpenVINO / ONNX Runtime instance) and queues it on the one-at-a-time
//!   queue. Refusals come back as `{success: false, message}` in the check's own words. A check
//!   that would replace open suggestions on the frames it checks asks first: 409 with
//!   `needs_confirm` and the counts, until the request says `replace_open: true`.
//!
//! A quick check (`model` in the preview's query and the start's body, never with folds or epochs;
//! [`check::quick`]) runs a model trained here on the reviewed frames it never saw: `GET /v1/refine`
//! `capability.models` lists the usable ones (read from their training records, no frame walk, kept
//! a few seconds), and
//! the replace count of its 409 covers only the frames it checks.
//!
//! The check writes suggestions and the report only; nothing here changes a box. The Static
//! objects card's routes (`GET /v1/refine/spots`, `POST /v1/refine/accept-spot`,
//! `POST /v1/refine/static-cap`) are in [`crate::server::refine::spots`], the one place of this tab that
//! writes boxes (through [`crate::collect::labels::refine::accept`]) or the config.
//!
//! Its parts:
//! - `open`: the open suggestions per kind: the walk, its kept answers and what drops them;
//! - `report`: reading the full and the quick check's report, and the frames the last one covered;
//! - `start`: a check's request, its preview and its start, with every refusal;
//! - `spots`, `floor`, `coverage`: the Static objects, Too small and Coverage cards.
//!
//! This file holds the page, `GET /v1/refine` with the list of models a quick check can use, the
//! route list, and [`label_files_changed`], which drops the kept answers of `open` and of the three
//! cards.

pub(super) mod coverage;
pub(super) mod floor;
mod open;
mod report;
pub(super) mod spots;
mod start;

use super::review::review_ctx;
use super::{AppState, Shared, blocking, render, train::runs};
use crate::config::Config;
use crate::server::page::Page;
use crate::server::train::{REFINE, tab_title};
use crate::sync::LockExt;
use crate::training::capability::Capability;
use crate::training::eta::JobTiming;
use crate::training::refine as check;
use crate::training::service::RunRecord;
use crate::training::task::{TaskKind, TaskRecord};
use askama::Template;
use axum::Json;
use axum::extract::{DefaultBodyLimit, State};
use axum::response::{IntoResponse, Response};
use axum::routing::{MethodRouter, get, post};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use open::{OPEN, open_counts};
pub(super) use open::{forget_counts, open_cached, save_changes_open};
#[cfg(test)]
pub(super) use open::{keep_open_now, kept_open};
pub(super) use report::{check_covered, recall_report};
use report::{read_quick_report, read_report};
use start::{preview, start};

/// Largest request body of `POST /v1/refine/check` (its scene and camera lists).
pub(super) const BODY_LIMIT: usize = 16 * 1024;
/// Largest request body of the cards' POST routes (`refine::floor`, `refine::spots`): a few small
/// fields each.
pub(super) const CARD_BODY_LIMIT: usize = 4 * 1024;

// ---------------------------------------------------------------------------------------------
// The page

/// One option of the GPU select.
struct GpuOption {
    value: String,
    label: String,
}

/// The GPUs the form offers: only when there is a choice, as the Auto-label and Train forms do.
fn gpu_options(cap: &Capability) -> Vec<GpuOption> {
    if !cap.has_gpu_choice() {
        return Vec::new();
    }
    cap.cuda_options
        .iter()
        .map(|a| GpuOption {
            value: a.device_arg(),
            label: a.choice_label(),
        })
        .collect()
}

#[derive(Template)]
#[template(path = "train/refine.html")]
struct RefineTemplate {
    page: Page,
    tab: &'static str,
    tab_title: &'static str,
    scenes: [&'static str; 3],
    gpu_choices: Vec<GpuOption>,
    folds_min: usize,
    folds_max: usize,
    folds_default: usize,
    epochs_min: u32,
    epochs_max: u32,
    epochs_default: u32,
    /// The "Propose better boxes for loose labels" box starts ticked: RF-DETR L's weights are on
    /// disk ([`check::tighten_weights_ready`]), the check's own default.
    tighten_default: bool,
}

/// `GET /train/refine`. The cards are filled by `assets/train-refine.js` from `GET /v1/refine`,
/// so the page never waits for a walk of the label files.
pub(super) async fn page(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        let config = state.config_read().clone();
        render(&RefineTemplate {
            page: Page::new("refine"),
            tab: REFINE,
            tab_title: tab_title(REFINE),
            scenes: crate::collect::layout::SCENES,
            gpu_choices: gpu_options(&crate::training::capability_now()),
            folds_min: *check::FOLDS.start(),
            folds_max: *check::FOLDS.end(),
            folds_default: check::DEFAULT_FOLDS,
            epochs_min: *check::EPOCHS.start(),
            epochs_max: *check::EPOCHS.end(),
            epochs_default: check::DEFAULT_EPOCHS,
            tighten_default: check::tighten_weights_ready(&config),
        })
    })
    .await
}

// ---------------------------------------------------------------------------------------------
// GET /v1/refine

/// Drop every Refine cache of the process: the kept open counts and the static spots', size
/// floor's and coverage's answers. Each reads the label files, so every label write the Review and
/// Refine routes make outside a single review save (a bulk tool or spot edit that changed a frame,
/// an import, a rescan, the Refine tab's own writes) calls this, all four alike: dropping some
/// left the others stale (QA-091).
pub(super) fn label_files_changed() {
    OPEN.forget();
    crate::server::refine::spots::CACHE.forget();
    crate::server::refine::floor::CACHE.forget();
    crate::server::refine::coverage::CACHE.forget();
}

/// A configured model a quick check can use exists ([`quick_models`], kept [`MODELS_TTL`]).
pub(super) fn quick_model_ready(config: &Config, revision: u64) -> bool {
    !quick_models(&MODELS, config, revision, MODELS_TTL)
        .0
        .is_empty()
}

/// The check in the queue (running, paused or queued) as the Jobs list words it, plus its state;
/// None when there is none.
pub(super) fn job_of(
    runs: &[RunRecord],
    tasks: &[TaskRecord],
    timing: &dyn Fn(&str) -> Option<JobTiming>,
) -> Option<serde_json::Value> {
    let rec = tasks
        .iter()
        .find(|t| t.kind == TaskKind::Refine && t.state.is_busy())?;
    let jobs = crate::server::train::jobs::view(
        runs,
        tasks,
        timing,
        &crate::server::train::jobs::Beside::default(),
    );
    let line = jobs
        .active
        .iter()
        .chain(jobs.queued.iter())
        .find(|l| l.id == rec.id)?;
    let mut v = serde_json::to_value(line).ok()?;
    if let Some(o) = v.as_object_mut() {
        o.insert("state".into(), rec.state.as_str().into());
    }
    Some(v)
}

/// The newest check that is over: how it ended, in the words the queue recorded.
fn last_of(tasks: &[TaskRecord]) -> Option<serde_json::Value> {
    let t = tasks
        .iter()
        .rev()
        .find(|t| t.kind == TaskKind::Refine && !t.state.is_busy())?;
    Some(serde_json::json!({
        "id": t.id,
        "state": t.state.as_str(),
        "title": t.title,
        "summary": t.summary,
        "error": t.error,
        "finished": t.finished,
    }))
}

/// Ids and states of the checks on the queue: the kept counts are dropped when it changes.
pub(super) fn queue_stamp(tasks: &[TaskRecord]) -> String {
    tasks
        .iter()
        .filter(|t| t.kind == TaskKind::Refine)
        .map(|t| format!("{}:{}", t.id, t.state.as_str()))
        .collect::<Vec<_>>()
        .join(",")
}

/// What the form needs of this machine; `tighten_default`: the closer look's weights are on disk,
/// so a check looks closer at its loose labels unless told not to. `can_check` is the full check's
/// (it trains, so it needs a GPU); a quick check runs its model on the model's own device, so
/// `models` (the configured models a quick check can use, [`check::quick::models`], newest first:
/// `{name, run, recipe, imgsz, enabled}`) is offered without one, and `unusable` names the models
/// with a training record it cannot use, with why. The frames each never saw are counted on Preview
/// (a walk of the label files). The list is kept a few seconds ([`quick_models`]).
fn capability_bits(
    cap: &Capability,
    tighten_default: bool,
    config: &Config,
    revision: u64,
) -> serde_json::Value {
    let (models, unusable) = quick_models(&MODELS, config, revision, MODELS_TTL);
    serde_json::json!({
        "can_check": cap.accelerator.is_some(),
        "tighten_default": tighten_default,
        "why": cap.accelerator.is_none().then(|| cap.summary()),
        "gpus": gpu_options(cap)
            .into_iter()
            .map(|g| serde_json::json!({ "value": g.value, "label": g.label }))
            .collect::<Vec<_>>(),
        "models": models,
        "unusable": unusable,
    })
}

/// How long the quick check's models list is kept: `GET /v1/refine` is read on every load of the
/// Refine and Dataset tabs, and the list reads `runs.json` and every model's training record.
const MODELS_TTL: Duration = Duration::from_secs(5);

/// The kept models list ([`quick_models`]): one answer, so it stays small.
struct KeptModels {
    at: Instant,
    key: String,
    value: (Vec<check::quick::QuickModel>, Vec<check::quick::Unusable>),
}

/// The process's kept models list.
static MODELS: Mutex<Option<KeptModels>> = Mutex::new(None);

/// What the kept list is valid for: the config's revision and data root, and each configured
/// model's training record as a stat sees it (size, time), so a record written or removed between
/// two reads is never served stale (a run folder or model file that goes is, for [`MODELS_TTL`]).
fn models_key(config: &Config, revision: u64) -> String {
    let mut key = format!("{revision}\u{1f}{}", config.data_root().display());
    for m in &config.models {
        let record = check::quick::record_path(config, m);
        let stamp = std::fs::metadata(&record)
            .map(|md| format!("{}:{:?}", md.len(), md.modified().ok()))
            .unwrap_or_else(|_| "-".into());
        key.push_str(&format!("\u{1f}{}={stamp}", record.display()));
    }
    key
}

/// [`check::quick::models`] of `config` (at `revision`), kept `ttl` ([`MODELS_TTL`]) in `slot`
/// while [`models_key`] is the same.
fn quick_models(
    slot: &Mutex<Option<KeptModels>>,
    config: &Config,
    revision: u64,
    ttl: Duration,
) -> (Vec<check::quick::QuickModel>, Vec<check::quick::Unusable>) {
    let key = models_key(config, revision);
    if let Some(k) = slot
        .lock_recover()
        .as_ref()
        .filter(|k| k.key == key && k.at.elapsed() < ttl)
    {
        return k.value.clone();
    }
    let value = check::quick::models(config);
    *slot.lock_recover() = Some(KeptModels {
        at: Instant::now(),
        key,
        value: value.clone(),
    });
    value
}

/// The answer of `GET /v1/refine`: the full check's report (`report`, `report_problem`) and the
/// quick check's (`quick_report`, `quick_report_problem`), each its mode's last one.
fn status_of(state: &AppState, cap: &Capability) -> serde_json::Value {
    let revision = state.config.revision();
    let ctx = review_ctx(state);
    let (config, dir) = (&ctx.config, &ctx.dir);
    let runs = runs::records(state);
    let tasks = runs::tasks(state);
    let mut v = serde_json::json!({
        "success": true,
        "review_folder": dir.display().to_string(),
        "folder_missing": false,
        "report": null,
        "quick_report": null,
        "open": null,
        "job": job_of(&runs, &tasks, &runs::job_timing),
        "last": last_of(&tasks),
        "capability": capability_bits(
            cap,
            check::tighten_weights_ready(config),
            config,
            revision,
        ),
        "limits": {
            "folds": [check::FOLDS.start(), check::FOLDS.end()],
            "epochs": [check::EPOCHS.start(), check::EPOCHS.end()],
        },
    });
    let Some(o) = v.as_object_mut() else {
        return v;
    };
    // An unplugged drive is never an empty dataset: nothing is read from it.
    if let Some(why) = ctx.folder_problem() {
        o.insert("folder_missing".into(), true.into());
        o.insert("message".into(), why.into());
        return v;
    }
    for (key, (report, problem)) in [
        ("report", read_report(dir)),
        ("quick_report", read_quick_report(dir)),
    ] {
        o.insert(key.into(), serde_json::to_value(report).unwrap_or_default());
        if let Some(p) = problem {
            o.insert(format!("{key}_problem"), p.into());
        }
    }
    let open = open_counts(dir, &ctx.classes, &ctx.hidden, &queue_stamp(&tasks));
    o.insert(
        "open".into(),
        serde_json::to_value(open).unwrap_or_default(),
    );
    v
}

/// `GET /v1/refine`: see the module docs.
pub(super) async fn status(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        let cap = crate::training::capability_now();
        Json(status_of(&state, &cap)).into_response()
    })
    .await
}

/// The Refine tab's routes (admin, [`crate::server::admin_routes`]), with their body limits.
pub(super) fn routes() -> Vec<(&'static str, MethodRouter<Shared>)> {
    vec![
        ("/train/refine", get(page)),
        ("/v1/refine", get(status)),
        ("/v1/refine/preview", get(preview)),
        (
            "/v1/refine/check",
            post(start).layer(DefaultBodyLimit::max(BODY_LIMIT)),
        ),
        ("/v1/refine/spots", get(spots::spots)),
        ("/v1/refine/coverage", get(coverage::coverage)),
        (
            "/v1/refine/accept-spot",
            post(spots::accept_spot_route).layer(DefaultBodyLimit::max(CARD_BODY_LIMIT)),
        ),
        (
            "/v1/refine/static-cap",
            post(spots::static_cap).layer(DefaultBodyLimit::max(CARD_BODY_LIMIT)),
        ),
        ("/v1/refine/floor", get(floor::floor)),
        (
            "/v1/refine/size-floor",
            post(floor::size_floor).layer(DefaultBodyLimit::max(CARD_BODY_LIMIT)),
        ),
        (
            "/v1/refine/ignore-mode",
            post(floor::ignore_mode).layer(DefaultBodyLimit::max(CARD_BODY_LIMIT)),
        ),
        (
            "/v1/refine/resolve-small",
            post(floor::resolve_small).layer(DefaultBodyLimit::max(CARD_BODY_LIMIT)),
        ),
    ]
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
