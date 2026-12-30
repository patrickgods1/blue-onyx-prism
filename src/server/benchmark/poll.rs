//! Polling `GET /v1/benchmark` cheaply ([`answer`]).
//!
//! The answer is two parts: the run (state, progress, this run's models), which changes every
//! second during a run, and the rest (saved results, ranking, config view, goal), which
//! changes when a model's results are saved or the config, a worker or the saved files change.
//! The rest has a tag (`viewTag`): the [`super::SAVED_CACHE`] key (the files' stamps, the config
//! revision and what it says about each model), the registry generation and the config epoch,
//! and the bytes of the small parts built per request (config view, goal). So a tag
//! that matches means the same bytes, never a stale view the cache would not also serve.
//!
//! - `GET /v1/benchmark?only=run`: `{success, state, running, run, viewTag, modelsTag,
//!   labelsChanged}`, what the Benchmark pages poll (the run's per-combo states, the shell's
//!   Re-score banner); a page reloads its own view when `viewTag` changes or the run ends.
//! - `GET /v1/benchmark`: the full answer, unchanged, with `ETag: W/"<viewTag>-<run hash>"`
//!   (`If-None-Match` that matches = 304, no body) and `X-Benchmark-View: <viewTag>`; 500 with the
//!   reason when the results do not load, or when the history or the predictions cannot be read now.
//!   The run is answered then all the same, and the reason is in the tag: Compare, which follows
//!   it, loads again once the files do; the other pages show them after a reload.
//!
//! The saved trees are cached serialized ([`super::SavedView`]), so neither answer copies or
//! re-serializes them; the body is serialized here, inside `blocking`.
//!
//! The devices snapshot behind the config view and the models' current state costs manifest
//! reads and a stat of every runtime file, and the run page polls every 1.5 s while a benchmark
//! (which measures latency on this machine) runs. [`views`] reuses one for [`SNAPSHOT_TTL`]
//! while the registry, the config store, the config generation and revision stay the same.

use super::{
    AppState, DevicesSnapshot, LIVE_WARNING, config_view, devices_snapshot, json_fail, models_now,
    raw, results_path, saved_view,
};
use crate::benchmark::service::{RunState, Status};
use crate::sync::LockExt;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use serde_json::value::RawValue;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

/// How long [`views`] reuses a devices snapshot. Nothing tells the server that a runtime
/// install finished, so this bounds how late a fresh install shows on the run page (any config
/// change or restart rebuilds at once); a few seconds is invisible next to a 1.5 s poll of a run
/// that takes minutes.
const SNAPSHOT_TTL: Duration = Duration::from_secs(5);

/// One cached value with the key it was built for and when.
struct OneEntry<K, V>(Mutex<Option<(K, Instant, Arc<V>)>>);

impl<K: PartialEq, V> OneEntry<K, V> {
    const fn new() -> Self {
        Self(Mutex::new(None))
    }

    /// The cached value when it was built for `key` less than `ttl` before `now`, else the
    /// result of `build`, kept. Concurrent pollers wait for one build instead of making several.
    fn get(&self, key: K, now: Instant, ttl: Duration, build: impl FnOnce() -> V) -> Arc<V> {
        let mut slot = self.0.lock_recover();
        if let Some((k, at, v)) = slot.as_ref()
            && *k == key
            && now.saturating_duration_since(*at) < ttl
        {
            return Arc::clone(v);
        }
        let v = Arc::new(build());
        *slot = Some((key, now, Arc::clone(&v)));
        v
    }
}

/// What a devices snapshot was built from: the registry and config store by identity (a `Weak`
/// keeps the allocation, so an address is never reused for another one; it does not keep the
/// registry's models alive), the config generation and revision.
struct SnapshotKey {
    registry: Weak<crate::registry::ModelRegistry>,
    config: Weak<crate::config_store::ConfigStore>,
    generation: u64,
    revision: u64,
}

impl PartialEq for SnapshotKey {
    fn eq(&self, other: &Self) -> bool {
        self.registry.ptr_eq(&other.registry)
            && self.config.ptr_eq(&other.config)
            && self.generation == other.generation
            && self.revision == other.revision
    }
}

static SNAPSHOT: OneEntry<SnapshotKey, DevicesSnapshot> = OneEntry::new();

/// The devices snapshot for a poll: [`devices_snapshot`], reused within [`SNAPSHOT_TTL`].
fn poll_snapshot(state: &AppState) -> Arc<DevicesSnapshot> {
    let key = SnapshotKey {
        registry: Arc::downgrade(&state.registry),
        config: Arc::downgrade(&state.config),
        generation: state.config.generation(),
        revision: state.config.revision(),
    };
    SNAPSHOT.get(key, Instant::now(), SNAPSHOT_TTL, || {
        devices_snapshot(state)
    })
}

/// The `X-Benchmark-View` header of the full answer: its `viewTag`.
pub(super) const VIEW_HEADER: &str = "x-benchmark-view";

/// What a `GET /v1/benchmark` query asks for.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Ask {
    /// `only=run`: the run alone (any other query: the full answer, as before).
    pub only_run: bool,
    /// `models=<modelsTag>` (with `only=run`): the run's models the page has; when they are
    /// still these, the answer leaves `run.models` out.
    pub models: Option<String>,
}

pub(super) fn ask(query: Option<&str>) -> Ask {
    let mut a = Ask::default();
    for pair in query.unwrap_or_default().split('&') {
        match pair.split_once('=') {
            Some(("only", "run")) => a.only_run = true,
            Some(("models", t)) if !t.is_empty() => a.models = Some(t.to_string()),
            _ => {}
        }
    }
    a
}

/// The run's models as last serialized, under the view tag (which covers what the rebase reads,
/// the config now): the models as the service had them (before the rebase), their JSON and its
/// tag. Their progress ticks every second, they change once per device run, so most polls of a
/// run reuse the JSON (equal models, compared, never guessed). Kept only while a run goes: a
/// poll after the run drops it, and so does the cache's idle thread when no page polls any more
/// (a tab closed mid-run), after [`crate::benchmark::search::CACHE_IDLE`] (RA-098).
struct RunModels {
    models: Vec<crate::benchmark::ModelResult>,
    json: std::sync::Arc<RawValue>,
    tag: String,
}

type RunModelsSlot = crate::benchmark::search::IdleCache<String, std::sync::Arc<RunModels>>;

/// The service's slot (one benchmark per process).
static RUN_MODELS: RunModelsSlot =
    crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE);

/// `models` shown against the config now (as the saved results are), serialized, and the tag
/// of that JSON; `slot` keeps the last one ([`RunModels`]).
fn models_json(
    slot: &'static RunModelsSlot,
    view_tag: &str,
    models: Vec<crate::benchmark::ModelResult>,
    now: &std::collections::HashMap<String, crate::benchmark::current::ModelNow>,
    running: bool,
) -> (std::sync::Arc<RawValue>, String) {
    let key = view_tag.to_string();
    if running && let Some(c) = slot.get(&key).filter(|c| c.models == models) {
        return (c.json.clone(), c.tag.clone());
    }
    let mut rebased = models.clone();
    for m in &mut rebased {
        if let Some(n) = now.get(&crate::registry::normalize_name(&m.model)) {
            crate::benchmark::current::rebase_model(m, &[], None, n);
        }
    }
    let json: std::sync::Arc<RawValue> = raw(&rebased).into();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    json.get().hash(&mut h);
    let tag = format!("{:016x}", h.finish());
    if running {
        slot.put(
            key,
            std::sync::Arc::new(RunModels {
                models,
                json: json.clone(),
                tag: tag.clone(),
            }),
        );
    } else {
        slot.clear();
    }
    (json, tag)
}

/// `run` of the answer: [`Status`] as its `serde_json::Value` serializes (sorted keys), the
/// models spliced in from [`models_json`], or left out (`None`).
#[derive(Serialize)]
struct RunView<'a> {
    error: &'a Option<String>,
    #[serde(rename = "finishedAt")]
    finished_at: &'a Option<String>,
    message: &'a Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    models: Option<&'a RawValue>,
    progress: Box<RawValue>,
    request: Box<RawValue>,
    running: bool,
    #[serde(rename = "startedAt")]
    started_at: &'a Option<String>,
    state: RunState,
    warnings: &'a [String],
}

fn run_view<'a>(run: &'a Status, models: Option<&'a RawValue>) -> RunView<'a> {
    RunView {
        error: &run.error,
        finished_at: &run.finished_at,
        message: &run.message,
        models,
        progress: raw(&run.progress),
        request: raw(&run.request),
        running: run.running,
        started_at: &run.started_at,
        state: run.state,
        warnings: &run.warnings,
    }
}

/// Everything of the answer but the run, with its tag.
struct Views {
    tag: String,
    saved: std::sync::Arc<super::SavedView>,
    config: Box<RawValue>,
    goal: Box<RawValue>,
    /// Your cameras' labels since the snapshot ([`super::cameras::labels_changed`]).
    labels_changed: std::sync::Arc<RawValue>,
    other_hardware: bool,
    results_file: String,
    /// What the config says now about each model (the run's models are shown against it).
    now: std::collections::HashMap<String, crate::benchmark::current::ModelNow>,
}

fn views(state: &AppState) -> Views {
    let snap = poll_snapshot(state);
    let config = raw(&config_view(state, &snap));
    let (revision, cfg) = state.config.snapshot();
    let now = models_now(state, &cfg, &snap);
    let saved = saved_view(state, revision, &now);
    let other_hardware = saved
        .hardware
        .as_ref()
        .is_some_and(|h| !h.same_gpus(&snap.hardware));
    let goal = raw(&crate::benchmark::eval::compare::GoalView::of(
        &cfg.benchmark.goal,
    ));
    let results_file = results_path(&state.config_path).display().to_string();
    let labels_changed = super::cameras::labels_changed(state, &cfg);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (
        &saved.key,
        &saved.error,
        state.config.generation(),
        state.config.epoch(),
        config.get(),
        goal.get(),
        labels_changed.get(),
        other_hardware,
        &results_file,
    )
        .hash(&mut h);
    Views {
        tag: format!("{revision}.{:016x}", h.finish()),
        saved,
        config,
        goal,
        labels_changed,
        other_hardware,
        results_file,
        now,
    }
}

/// `GET /v1/benchmark?only=run`.
#[derive(Serialize)]
struct RunAnswer<'a> {
    success: bool,
    state: RunState,
    running: bool,
    run: RunView<'a>,
    #[serde(rename = "viewTag")]
    view_tag: &'a str,
    /// The tag of `run.models` (sent back as `models=`).
    #[serde(rename = "modelsTag")]
    models_tag: &'a str,
    /// Your cameras' labels since the run's snapshot (as in the full answer): the pages' Re-score
    /// banner.
    #[serde(rename = "labelsChanged")]
    labels_changed: &'a RawValue,
}

/// The full `GET /v1/benchmark`, fields in the order `json!` gave them (sorted), so the bytes
/// are those of the answer built as a `serde_json::Value` before.
#[derive(Serialize)]
struct FullAnswer<'a> {
    config: &'a RawValue,
    goal: &'a RawValue,
    #[serde(rename = "labelsChanged")]
    labels_changed: &'a RawValue,
    latest_run_id: &'a Option<String>,
    #[serde(rename = "otherHardware")]
    other_hardware: bool,
    points: &'a RawValue,
    ranking: &'a RawValue,
    results: &'a RawValue,
    #[serde(rename = "resultsFile")]
    results_file: &'a str,
    run: RunView<'a>,
    running: bool,
    state: RunState,
    success: bool,
    warning: &'static str,
}

fn json_response(body: Vec<u8>) -> Response {
    (
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            ),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        body,
    )
        .into_response()
}

fn serialize<T: Serialize>(value: &T) -> Vec<u8> {
    serde_json::to_vec(value).unwrap_or_else(|e| {
        tracing::warn!("could not serialize the benchmark status: {e}");
        b"{\"success\":false,\"message\":\"could not serialize the benchmark status (see the log)\"}"
            .to_vec()
    })
}

/// `GET /v1/benchmark` (`query`: [`ask`]), built and serialized on the calling (blocking)
/// thread.
pub(super) fn answer(
    state: &AppState,
    query: Option<&str>,
    if_none_match: Option<&str>,
) -> Response {
    let ask = ask(query);
    let v = views(state);
    let mut run = state.benchmark.status();
    let (models, models_tag) = models_json(
        &RUN_MODELS,
        &v.tag,
        std::mem::take(&mut run.models),
        &v.now,
        run.running,
    );
    if ask.only_run {
        let same = ask.models.as_deref() == Some(models_tag.as_str());
        return json_response(serialize(&RunAnswer {
            success: true,
            state: run.state,
            running: run.running,
            run: run_view(&run, (!same).then_some(&*models)),
            view_tag: &v.tag,
            models_tag: &models_tag,
            labels_changed: &v.labels_changed,
        }));
    }
    if let Some(why) = &v.saved.error {
        return json_fail(StatusCode::INTERNAL_SERVER_ERROR, why);
    }
    let run_view = run_view(&run, Some(&models));
    let mut h = std::collections::hash_map::DefaultHasher::new();
    serialize(&run_view).hash(&mut h);
    let etag = format!("W/\"{}-{:016x}\"", v.tag, h.finish());
    let etag_value = HeaderValue::from_str(&etag).unwrap_or(HeaderValue::from_static("W/\"0\""));
    let view_value = HeaderValue::from_str(&v.tag).unwrap_or(HeaderValue::from_static("0"));
    let matches = if_none_match.is_some_and(|m| m.split(',').any(|t| t.trim() == etag));
    let mut resp = if matches {
        (
            StatusCode::NOT_MODIFIED,
            [(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"))],
        )
            .into_response()
    } else {
        let saved = &v.saved;
        json_response(serialize(&FullAnswer {
            config: &v.config,
            goal: &v.goal,
            labels_changed: &v.labels_changed,
            latest_run_id: &saved.latest_run_id,
            other_hardware: v.other_hardware,
            points: &saved.points,
            ranking: &saved.ranking,
            results: &saved.results,
            results_file: &v.results_file,
            run: run_view,
            running: run.running,
            state: run.state,
            success: true,
            warning: LIVE_WARNING,
        }))
    };
    resp.headers_mut().insert(header::ETAG, etag_value);
    resp.headers_mut().insert(VIEW_HEADER, view_value);
    resp
}

#[cfg(test)]
mod tests;
