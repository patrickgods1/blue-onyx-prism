//! Benchmark page (`/benchmark`) and API:
//! - `GET /v1/benchmark`: the current/last run (state, progress, ETA, partial results), the
//!   saved results (`benchmark.json`, without per-image details), the cross-model ranking, the
//!   datasets and the config's per-model devices;
//! - `POST /v1/benchmark`: start a run; `POST /v1/benchmark/cancel`;
//! - `POST /v1/benchmark/apply`: write per-model devices into the config;
//! - `POST /v1/benchmark/apply-threshold`: write per-model confidence thresholds (or one device's
//!   confidence profile) into the config;
//! - `POST /v1/benchmark/apply-profiles`: write per-device confidence profiles and per-model
//!   devices into the config in one save (one revision, one Undo);
//! - `GET /v1/benchmark/threshold-search`: what can be searched (models, devices, datasets,
//!   tags, classes); `POST /v1/benchmark/threshold-search`: the exact confidence-threshold
//!   search over the stored predictions (no inference; [`crate::benchmark::search`]);
//! - `POST /v1/benchmark/settings`: save the form as the `benchmark` config defaults;
//! - `POST /v1/benchmark/datasets/remove`: drop one saved folder dataset from those defaults;
//! - `POST /v1/benchmark/report`: save the HTML report of the saved results into a chosen
//!   folder (`report`);
//! - `GET /v1/benchmark/images?model=&device=`: per-image drill-down (ground truth and
//!   predictions); `GET /v1/benchmark/image?set=&file=`: the image file itself (only files
//!   listed in the saved results);
//! - `GET /v1/benchmark/compare`, `GET /v1/benchmark/tune`, `GET /v1/benchmark/tune/images`,
//!   `POST /v1/benchmark/goal`: the evaluation core's views and the goal (`eval`,
//!   [`crate::benchmark::eval`]);
//! - `GET /v1/benchmark/history[?model=]`, `GET /v1/benchmark/history/compare?model=&a=&b=`,
//!   `POST /v1/benchmark/history/pin`, `POST /v1/benchmark/history/delete`: the run history
//!   (`benchmark-history.json`, [`crate::benchmark::history`]).
//!
//! The run itself is [`crate::benchmark::service`]. This module keeps the page, the status
//! (`GET /v1/benchmark`) and the shared form/error helpers; `run` holds the start, settings,
//! cancel and drill-down endpoints, `apply` the device/threshold apply and threshold search,
//! `history` the run history endpoints.

mod apply;
mod cameras;
mod eval;
mod history;
mod pages;
mod poll;
mod report;
mod run;

use apply::BLUE_IRIS_THRESHOLD_NOTE;
pub(super) use pages::{compare_page, history_page, images_page, index, run_page, tune_page};

pub(super) use apply::{apply, apply_profiles, apply_threshold, search_options, threshold_search};
pub(super) use cameras::rescore;
pub(super) use eval::{compare_route, goal_route, tune_images_route, tune_route};
pub(super) use history::{history_compare, history_delete, history_get, history_pin};
pub(super) use report::save_report;
pub(super) use run::{cancel, image_file, images_detail, remove_dataset, settings, start};

use super::answer::json_fail;
use super::{AppState, DevicesSnapshot, devices_snapshot, global_device_label};
use crate::benchmark::search::file_stamp;
use crate::benchmark::{BenchmarkResults, configured_device, results_path};
use crate::config::Config;
use crate::server::Shared;
use axum::extract::{RawQuery, State};
use axum::response::Response;
use axum::routing::{MethodRouter, get, post};
use serde_json::value::RawValue;
use std::collections::HashMap;
use std::sync::Arc;
use tracing::warn;

/// Shown on the page and in the API: benchmarking competes with live requests.
pub(super) const LIVE_WARNING: &str = "Benchmarking runs on the same CPU/GPU as live detections: \
     Blue Iris requests are slower while it runs, and its numbers are noisier when the server is \
     busy. Run it when the cameras are quiet.";

/// Normalized model name -> spec of the device it is loaded on (this generation).
pub(super) fn loaded_devices(state: &AppState) -> HashMap<String, String> {
    state
        .registry
        .workers()
        .iter()
        .filter_map(|w| {
            let d = w.device.read().ok()?.clone()?;
            Some((crate::registry::normalize_name(&w.name), d.spec))
        })
        .collect()
}

/// The benchmark context of `state` (its config, runtimes, loaded devices, resources, hardware
/// profile and metrics), saving into `results_path`: the one builder for page-started runs and the
/// training queue's hooks, so both benchmark on the same devices and profile.
pub(in crate::server) fn run_context(
    state: &AppState,
    results_path: std::path::PathBuf,
) -> crate::benchmark::service::RunContext {
    crate::benchmark::service::RunContext {
        config: state.config_read().clone(),
        results_path,
        runtimes: state.registry.runtimes().cloned(),
        loaded: loaded_devices(state),
        resources: state.resources.clone(),
        profile: state.registry.profile().map(|(p, _)| p.clone()),
        metrics: Some(state.metrics.clone()),
    }
}

/// The config's view for the page: global device, and per model its `device`, the device it
/// runs on (loaded, else what the config resolves to) and its execution provider.
fn config_view(state: &AppState, snap: &DevicesSnapshot) -> serde_json::Value {
    super::sync_config(state);
    let (revision, cfg) = state.config.snapshot();
    let pending = crate::config_merge::pending(&state.running(), &cfg);
    let thr = crate::config::round_threshold_f64;
    let loaded = loaded_devices(state);
    let models: Vec<serde_json::Value> = cfg
        .models
        .iter()
        .map(|m| {
            let name = m.effective_name();
            let key = m.key();
            let sel = snap.model_selection(state, &cfg, m);
            let configured = configured_device(&cfg, m, &sel);
            let loaded_spec = loaded.get(&key).cloned().filter(|_| m.enabled);
            // Where the running threshold comes from: the worker's (its loaded device's
            // profile, else the fallback), else the config's view for the loaded device.
            let source = m
                .enabled
                .then(|| state.registry.by_name(&name))
                .flatten()
                .map(|w| w.effective_threshold().1)
                .unwrap_or_else(|| {
                    m.threshold_on(loaded_spec.as_deref(), cfg.confidence_threshold)
                        .1
                });
            let effective = loaded_spec.or_else(|| configured.clone());
            let provider = m
                .enabled
                .then(|| state.registry.by_name(&name))
                .flatten()
                .map(|w| w.execution_provider());
            let reasons = pending.for_model(&name);
            let running = super::live::running_view(state, &name);
            serde_json::json!({
                "name": name,
                "enabled": m.enabled,
                "configuredDevice": configured,
                "confidenceThreshold": thr(m.confidence_threshold.unwrap_or(cfg.confidence_threshold)),
                "ownThreshold": m.confidence_threshold.is_some(),
                "deviceThresholds": m
                    .device_thresholds
                    .iter()
                    .map(|(k, v)| (k.clone(), serde_json::json!(thr(*v))))
                    .collect::<serde_json::Map<_, _>>(),
                "thresholdSource": source,
                "device": m.device,
                "effective": effective,
                "provider": provider,
                "runningThreshold": running.threshold,
                "runningDevice": running.device,
                "restartNeeded": !reasons.is_empty(),
                "pending": reasons,
            })
        })
        .collect();
    serde_json::json!({
        "revision": revision,
        "restartNeeded": pending.restart_needed(),
        "forceCpu": cfg.force_cpu,
        "globalDevice": cfg.device,
        "globalLabel": global_device_label(&cfg, snap),
        "confidenceThreshold": thr(cfg.confidence_threshold),
        "models": models,
        "benchmark": cfg.benchmark,
    })
}

/// What the config says now about each model (threshold, device, running threshold): the saved
/// results are shown against it ([`crate::benchmark::current`]).
fn models_now(
    state: &AppState,
    cfg: &Config,
    snap: &DevicesSnapshot,
) -> HashMap<String, crate::benchmark::current::ModelNow> {
    // The threshold the served model's worker uses now (live settings: the profile of the
    // device it loaded on, else the fallback); a model without a worker (disabled) runs with
    // nothing.
    let running = |name: &str| {
        state
            .registry
            .by_name(name)
            .map(|w| w.effective_threshold().0)
    };
    crate::benchmark::current::from_config(
        cfg,
        &|m| configured_device(cfg, m, &snap.model_selection(state, cfg, m)),
        &running,
    )
}

/// Each benchmarked model's place in the cross-model ranking ([`BenchmarkResults::ranking`],
/// [`crate::benchmark::grade::Grades::rank_cmp`]), keyed by normalized model name: the `best`
/// ordinal of the Home and Stats tables (`data-best`, `/v1/stats` `best`). A model without a
/// graded result on its recommended device has none.
fn ranks_of(ranking: &[crate::benchmark::report::RankRow]) -> HashMap<String, usize> {
    let mut out = HashMap::new();
    for r in ranking {
        out.entry(crate::registry::normalize_name(&r.model))
            .or_insert(r.rank);
    }
    out
}

/// The last [`ranks_of`] of the saved results, keyed by [`ranks_key`]: the Stats poll (every 5 s)
/// parses the file again only after a benchmark rewrote it, the config changed or a model moved
/// to another device or threshold.
static RANKS_CACHE: crate::benchmark::search::IdleCache<String, Arc<HashMap<String, usize>>> =
    crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE);

/// What the served models run with now, sorted by name: each worker's loaded device and running
/// threshold. Part of [`model_ranks`]' key (QA-095: a fallback to another device or a new
/// running threshold changes no file and no config revision, yet [`models_now`] rebases the
/// ranks on it). Read from the registry's memory only: the Stats poll never probes devices.
fn running_stamp(state: &AppState) -> Vec<(String, Option<String>, u32)> {
    let mut out: Vec<_> = state
        .registry
        .workers()
        .iter()
        .map(|w| {
            let device = w
                .device
                .read()
                .ok()
                .and_then(|d| d.as_ref().map(|d| d.spec.clone()));
            (w.name.clone(), device, w.effective_threshold().0.to_bits())
        })
        .collect();
    out.sort();
    out
}

/// The [`RANKS_CACHE`] key of the results at `path` (stamped `stamp`): the files the ranks are
/// computed from, the config revision and the [`running_stamp`].
fn ranks_key(
    state: &AppState,
    path: &std::path::Path,
    stamp: (Option<std::time::SystemTime>, u64),
) -> String {
    let preds = crate::benchmark::search::preds_path(&state.config_path);
    let gt = crate::benchmark::cameras::snapshot::path_beside(path);
    format!(
        "{}|{stamp:?}|{:?}|{:?}|{}|{:?}",
        path.display(),
        file_stamp(&preds),
        file_stamp(&gt),
        state.config.revision(),
        running_stamp(state)
    )
}

/// [`ranks_of`] of the results beside the config (empty without results), in the goal's order
/// on the default Compare set ([`goal_order`]). Blocking: it may parse the files.
pub(in crate::server) fn model_ranks(state: &AppState) -> Arc<HashMap<String, usize>> {
    let path = results_path(&state.config_path);
    let Some(stamp) = file_stamp(&path) else {
        return Arc::default();
    };
    let preds = crate::benchmark::search::preds_path(&state.config_path);
    let key = ranks_key(state, &path, stamp);
    RANKS_CACHE.get_or_insert_with(key, || {
        Arc::new(
            BenchmarkResults::load_or_warn(&path)
                .map(|r| {
                    let stored = crate::benchmark::search::StoredPreds::load_cached(&preds)
                        .ok()
                        .flatten();
                    let snap = devices_snapshot(state);
                    let cfg = state.config_read().clone();
                    let now = models_now(state, &cfg, &snap);
                    let order = goal_order(state, &r, stored.as_deref(), &now);
                    ranks_of(&crate::benchmark::report::follow_order(r.ranking(), &order))
                })
                .unwrap_or_default(),
        )
    })
}

/// `results`, `ranking`, `points` and `latest_run_id` of `GET /v1/benchmark`: the saved results
/// rebased on the config now, with the history-derived fields
/// ([`crate::benchmark::history::view`]). The trees are kept serialized: a poll copies their
/// bytes into the answer, never the trees.
#[derive(Debug, Clone)]
struct SavedView {
    /// The [`SAVED_CACHE`] key this view was computed for (part of the answer's tag,
    /// [`poll`]).
    key: String,
    results: Box<RawValue>,
    ranking: Box<RawValue>,
    points: Box<RawValue>,
    latest_run_id: Option<String>,
    /// The hardware the results were measured on (`otherHardware`).
    hardware: Option<crate::benchmark::report::HardwareSummary>,
}

/// `value` serialized as its `serde_json::Value` serializes (sorted keys, f32 widened to f64:
/// the bytes `json!` gave), `null` if it cannot be (as `to_value(..).unwrap_or_default()` gave).
fn raw<T: serde::Serialize + ?Sized>(value: &T) -> Box<RawValue> {
    serde_json::to_value(value)
        .and_then(|v| serde_json::value::to_raw_value(&v))
        .unwrap_or_else(|_| null())
}

fn null() -> Box<RawValue> {
    RawValue::NULL.to_owned()
}

/// The last [`SavedView`] and what it was computed from: the results, stored-predictions and
/// history files' stamps and the config revision with what it says about each model. Polling
/// reads none of the files (tens of MB) again until one of them or the config changes. The view
/// goes after [`crate::benchmark::search::CACHE_IDLE`] with no poll (M10): an idle
/// service does not keep it.
static SAVED_CACHE: crate::benchmark::search::IdleCache<String, Arc<SavedView>> =
    crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE);

/// How many times [`saved_view`] computed (tests: polling does not recompute).
static SAVED_COMPUTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn saved_view(
    state: &AppState,
    revision: u64,
    now: &HashMap<String, crate::benchmark::current::ModelNow>,
) -> Arc<SavedView> {
    use crate::benchmark::history::history_path;
    use crate::benchmark::search::preds_path;
    let path = results_path(&state.config_path);
    let preds = preds_path(&state.config_path);
    let hist = history_path(&path);
    let gt = crate::benchmark::cameras::snapshot::path_beside(&path);
    let mut sorted: Vec<_> = now.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    // The snapshot too: the results are scored against it.
    let key = format!(
        "{}|{:?}|{:?}|{:?}|{:?}|{revision}|{sorted:?}",
        path.display(),
        file_stamp(&path),
        file_stamp(&preds),
        file_stamp(&hist),
        file_stamp(&gt)
    );
    // Computed under the cache's lock: polls arriving together compute once.
    SAVED_CACHE.get_or_insert_with(key.clone(), || {
        Arc::new(compute_saved_view(state, key, &path, &preds, &hist, now))
    })
}

/// What [`saved_view`] caches.
fn compute_saved_view(
    state: &AppState,
    key: String,
    path: &std::path::Path,
    preds: &std::path::Path,
    hist: &std::path::Path,
    now: &HashMap<String, crate::benchmark::current::ModelNow>,
) -> SavedView {
    use crate::benchmark::history::{History, view};
    use crate::benchmark::search::StoredPreds;
    SAVED_COMPUTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    match BenchmarkResults::load_or_warn(path) {
        Some(mut r) => {
            let stored = StoredPreds::load_cached(preds)
                .map_err(|e| warn!("{e:#}"))
                .ok()
                .flatten();
            // `ranking` and `points` follow the goal's rank on the default Compare set.
            let order = goal_order(state, &r, stored.as_deref(), now);
            let ranking = raw(&crate::benchmark::report::follow_order(r.ranking(), &order));
            let points = raw(&crate::benchmark::report::follow_order(r.points(), &order));
            crate::benchmark::current::rebase(&mut r, stored.as_deref(), now);
            crate::benchmark::trained_on::backfill(&mut r, &state.config_read());
            // No history file yet: seeded in memory (written by the next run, pin or delete).
            let history = History::load_or_seed(hist, Some(&r));
            let mut results = serde_json::to_value(r.summary()).unwrap_or_default();
            view::annotate(&mut results, &r, &history);
            SavedView {
                key,
                results: raw(&results),
                ranking,
                points,
                latest_run_id: view::latest_run_id(&r),
                hardware: Some(r.hardware.clone()),
            }
        }
        None => SavedView {
            key,
            results: null(),
            ranking: null(),
            points: null(),
            latest_run_id: None,
            hardware: None,
        },
    }
}

/// The (model, device) order of the goal's Compare view on the default set of `results`
/// ([`crate::benchmark::eval::compare`], the saved goal); empty without stored predictions.
fn goal_order(
    state: &AppState,
    results: &BenchmarkResults,
    preds: Option<&crate::benchmark::search::StoredPreds>,
    now: &HashMap<String, crate::benchmark::current::ModelNow>,
) -> Vec<(String, String)> {
    use crate::benchmark::combos::{Inputs, Parts};
    let Some(preds) = preds else {
        return Vec::new();
    };
    let cfg = state.config_read();
    let mut view = results.clone();
    crate::benchmark::current::rebase(&mut view, Some(preds), now);
    crate::benchmark::trained_on::backfill(&mut view, &cfg);
    let parts = Parts::of(&view, &cfg);
    let default_model = crate::training::switch::current_default(&cfg);
    let inputs = Inputs {
        results: &view,
        preds: Some(preds),
        now,
        default_model: default_model.as_deref(),
        configured: &parts.configured,
        trained: &parts.trained,
        seen: &parts.seen,
        reachable: &|s| s.dir.as_deref().is_some_and(std::path::Path::is_dir),
    };
    crate::benchmark::eval::compare::build(
        &inputs,
        crate::benchmark::eval::compare::Request {
            goal: &cfg.benchmark.goal,
            weights: cfg.benchmark.weights,
            set: None,
            scene: None,
        },
    )
    .rows
    .into_iter()
    .map(|r| (r.model, r.device))
    .collect()
}

/// `GET /v1/benchmark`: the current/last run (state, progress, partial results), the saved
/// results (without per-image details), the ranking and the config's per-model devices. Results
/// are shown against the config now: each threshold advice carries `now` (the effective
/// threshold in the config, the counts there, exact from the stored predictions) and each
/// model's `configured` is the device the config resolves to now. `otherHardware` says whether
/// the results were measured on other GPUs, `goal` is the saved goal as the views name it
/// ([`crate::benchmark::eval::compare::GoalView`]). The pages read the evaluation views instead
/// (`/v1/benchmark/compare`, `/tune`) and poll `?only=run`.
///
/// `?only=run[&models=<modelsTag>]` answers the run alone with the tag of the rest (`viewTag`),
/// for polling during a run; the full answer has an `ETag` (304 on `If-None-Match`) and
/// `X-Benchmark-View` ([`poll`]).
pub(super) async fn status(
    State(state): State<Arc<AppState>>,
    RawQuery(query): RawQuery,
    headers: axum::http::HeaderMap,
) -> Response {
    let if_none_match = headers
        .get(axum::http::header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    super::blocking(move || poll::answer(&state, query.as_deref(), if_none_match.as_deref())).await
}

/// The Benchmark pages and their JSON (admin, [`crate::server::admin_routes`]).
pub(super) fn routes() -> Vec<(&'static str, MethodRouter<Shared>)> {
    vec![
        ("/benchmark", get(index)),
        ("/benchmark/run", get(run_page)),
        ("/benchmark/compare", get(compare_page)),
        ("/benchmark/tune", get(tune_page)),
        ("/benchmark/history", get(history_page)),
        ("/benchmark/images", get(images_page)),
        ("/v1/benchmark", get(status).post(start)),
        ("/v1/benchmark/cancel", post(cancel)),
        ("/v1/benchmark/apply", post(apply)),
        ("/v1/benchmark/apply-threshold", post(apply_threshold)),
        ("/v1/benchmark/apply-profiles", post(apply_profiles)),
        (
            "/v1/benchmark/threshold-search",
            get(search_options).post(threshold_search),
        ),
        ("/v1/benchmark/settings", post(settings)),
        ("/v1/benchmark/datasets/remove", post(remove_dataset)),
        ("/v1/benchmark/report", post(save_report)),
        ("/v1/benchmark/rescore", post(rescore)),
        ("/v1/benchmark/compare", get(compare_route)),
        ("/v1/benchmark/tune", get(tune_route)),
        ("/v1/benchmark/tune/images", get(tune_images_route)),
        ("/v1/benchmark/goal", post(goal_route)),
        ("/v1/benchmark/images", get(images_detail)),
        ("/v1/benchmark/image", get(image_file)),
        ("/v1/benchmark/history", get(history_get)),
        ("/v1/benchmark/history/compare", get(history_compare)),
        ("/v1/benchmark/history/pin", post(history_pin)),
        ("/v1/benchmark/history/delete", post(history_delete)),
    ]
}

#[cfg(test)]
mod tests;
