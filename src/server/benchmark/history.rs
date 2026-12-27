//! Benchmark run history endpoints over `benchmark-history.json`
//! ([`crate::benchmark::history`]): `GET /v1/benchmark/history[?model=]` (entries newest
//! first, with their comparability to the newest), `GET /v1/benchmark/history/compare?model=&a=
//! &b=` (what changed from run `a` to run `b`), and the edits `POST /v1/benchmark/history/pin`
//! and `POST /v1/benchmark/history/delete`. Without a history file the history is seeded from
//! `benchmark.json` (in memory for reads, written by the first edit). A file that is there and does
//! not load is a 500 with the reason, never an empty or a seeded history. Admin routes; file I/O
//! runs in `server::blocking`.

use crate::benchmark::history::{
    self, History, HistoryEntry, comparable, default_pair, history_path,
};
use crate::benchmark::{BenchmarkResults, results_path};
use crate::server::AppState;
use crate::server::form::{self, field};
// The history routes answer `error` too ([`json_error`]); `message` keeps the shape of the other
// benchmark endpoints.
use crate::server::answer::{Refused, json_error};
use axum::Json;
use axum::extract::rejection::{FormRejection, QueryRejection};
use axum::extract::{Form, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::collections::HashMap;
use std::sync::Arc;
use tracing::{info, warn};

/// The history, seeded from the saved results when it has no file yet: only then are the results
/// read. 500 when the file it needs does not load.
fn load(state: &AppState) -> Result<History, Refused> {
    let path = results_path(&state.config_path);
    let saved =
        History::load(&history_path(&path)).map_err(|e| super::not_loaded(super::HISTORY, &e))?;
    if let Some(h) = saved {
        return Ok(h);
    }
    let results =
        BenchmarkResults::load(&path).map_err(|e| super::not_loaded(super::RESULTS, &e))?;
    Ok(History::seeded(results.as_ref()))
}

/// `e` in this module's error shape ([`json_error`]).
fn refuse(e: Refused) -> Response {
    let (status, message) = e.into_parts();
    json_error(status, message)
}

/// The devices of `e` whose goal metric is of another goal than the newest one of `newest_first` on
/// that device ([`crate::benchmark::eval::tune::GoalSnap::same_goal`]), with that goal in words.
fn other_goals(e: &HistoryEntry, newest_first: &[&HistoryEntry]) -> HashMap<String, String> {
    e.devices
        .iter()
        .filter_map(|d| {
            let g = d.goal.as_ref()?;
            let newest = newest_first
                .iter()
                .find_map(|n| n.device(&d.device)?.goal.as_ref())?;
            if g.same_goal(newest) {
                return None;
            }
            Some((d.device.clone(), g.name_beside(newest)))
        })
        .collect()
}

/// `{run_id, comparable, reasons, otherGoal, otherLabels}` of every entry (newest first) against the
/// newest; `otherGoal` = device -> the goal of its goal metric where it is another one
/// ([`other_goals`]); `otherLabels` = why its accuracy is not judged against the newest run's
/// ([`history::labels_changed`]), else null.
fn comparability(newest_first: &[&HistoryEntry]) -> Vec<serde_json::Value> {
    let Some(newest) = newest_first.first() else {
        return Vec::new();
    };
    newest_first
        .iter()
        .map(|e| {
            let reasons = if e.run_id == newest.run_id {
                Vec::new()
            } else {
                comparable(e, newest).err().unwrap_or_default()
            };
            serde_json::json!({
                "run_id": e.run_id,
                "comparable": reasons.is_empty(),
                "reasons": reasons,
                "otherGoal": other_goals(e, newest_first),
                "otherLabels": history::labels_changed(e, newest)
                    .then_some(history::compare::LABELS_CHANGED),
            })
        })
        .collect()
}

/// The entries as the page gets them: a stored interval that is none
/// ([`crate::benchmark::eval::tune::GoalSnap::interval`]) left out. The file is not changed.
fn shown(newest_first: &[&HistoryEntry]) -> serde_json::Value {
    let mut entries: Vec<HistoryEntry> = newest_first.iter().map(|e| (*e).clone()).collect();
    for g in entries
        .iter_mut()
        .flat_map(|e| &mut e.devices)
        .filter_map(|d| d.goal.as_mut())
    {
        (g.low, g.high) = g.interval().unzip();
    }
    serde_json::to_value(entries).unwrap_or_default()
}

/// `GET /v1/benchmark/history[?model=NAME]`: `models` = model -> entries newest first (only
/// NAME when given), `comparability` = model -> per entry whether it is comparable with the
/// model's newest entry, and why not, which goal metrics are of another goal, and whether the
/// labels are others ([`comparability`]); `pairs` = model -> `{a, b}`, the A / B pair the page opens
/// on (later, earlier; [`default_pair`]; absent when no pair compares); `defaultModel` = the
/// history's name of the model that serves `/v1/vision/detection` when it has runs (else null),
/// which the page opens first.
pub(in crate::server) async fn history_get(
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
    crate::server::blocking(move || {
        let h = match load(&state) {
            Ok(h) => h,
            Err(e) => return refuse(e),
        };
        let only = form::field_in(&q, "model");
        let key = crate::registry::normalize_name;
        let default_model = {
            let c = state.config_read();
            c.effective_default_index()
                .and_then(|i| c.models.get(i))
                .map(|m| key(&m.effective_name()))
                .and_then(|d| h.models.keys().find(|n| key(n) == d).cloned())
        };
        let mut models = serde_json::Map::new();
        let mut comp = serde_json::Map::new();
        let mut pairs = serde_json::Map::new();
        for (name, list) in &h.models {
            if only.is_some_and(|o| key(o) != key(name)) {
                continue;
            }
            let newest: Vec<&HistoryEntry> = list.iter().rev().collect();
            comp.insert(name.clone(), comparability(&newest).into());
            if let Some((a, b)) = default_pair(&newest) {
                pairs.insert(name.clone(), serde_json::json!({"a": a, "b": b}));
            }
            models.insert(name.clone(), shown(&newest));
        }
        Json(serde_json::json!({
            "success": true,
            "models": models,
            "comparability": comp,
            "pairs": pairs,
            "defaultModel": default_model,
            "max_entries_per_model": history::MAX_ENTRIES_PER_MODEL,
        }))
        .into_response()
    })
    .await
}

/// `GET /v1/benchmark/history/compare?model=NAME&a=RUN_ID&b=RUN_ID`: what changed from run `a`
/// (before) to run `b` (after). 400 without the three, 404 for an unknown model or run.
pub(in crate::server) async fn history_compare(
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
    crate::server::blocking(move || {
        let field = |k| form::field_in(&q, k);
        let (Some(model), Some(a), Some(b)) = (field("model"), field("a"), field("b")) else {
            return json_error(
                StatusCode::BAD_REQUEST,
                "give `model`, `a` (the earlier run id) and `b` (the later run id)",
            );
        };
        let h = match load(&state) {
            Ok(h) => h,
            Err(e) => return refuse(e),
        };
        let missing = |id: &str| {
            json_error(
                StatusCode::NOT_FOUND,
                format!(
                    "'{model}' has no run {id} in the benchmark history; reload the page (the \
                     run may have been deleted or dropped past the last {} runs)",
                    history::MAX_ENTRIES_PER_MODEL
                ),
            )
        };
        let (ea, eb) = match (h.find(model, a), h.find(model, b)) {
            (Some(x), Some(y)) => (x, y),
            (None, _) => return missing(a),
            (_, None) => return missing(b),
        };
        Json(serde_json::json!({
            "success": true,
            "changes": history::compare(ea, eb),
        }))
        .into_response()
    })
    .await
}

/// A pin or delete of a run the history (as read under its update lock) does not hold: 404,
/// never the 500 of a failed write (QA-096: a second tab deleting the same run was told to check
/// that the file is writable).
#[derive(Debug)]
struct UnknownRun {
    model: String,
    run_id: String,
}

impl UnknownRun {
    /// `Err(UnknownRun)` unless `h` holds run `run_id` of `model`.
    fn check(h: &History, model: &str, run_id: &str) -> anyhow::Result<()> {
        if h.find(model, run_id).is_some() {
            return Ok(());
        }
        Err(Self {
            model: model.to_string(),
            run_id: run_id.to_string(),
        }
        .into())
    }
}

impl std::fmt::Display for UnknownRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "'{}' has no run {} in the benchmark history; reload the page",
            self.model, self.run_id
        )
    }
}

impl std::error::Error for UnknownRun {}

/// Save `edit` of the history (seeded from the saved results when there is no file yet). An
/// [`UnknownRun`] from `edit` answers 404, any other error 500, also when the results it would be
/// seeded from do not load: an empty history would be saved, and a model's saved result gets into it
/// only when a run replaces or drops it ([`crate::benchmark::history::keep_replaced`]).
fn edit_history(
    state: &AppState,
    what: &str,
    edit: impl FnOnce(&mut History) -> anyhow::Result<String>,
) -> Response {
    let path = results_path(&state.config_path);
    // The results lock first (it excludes a `blue-onyx-prism benchmark` run's record in another
    // process), then History::update's own in-process lock: the order of `record` and `forget`.
    let _results_lock = match crate::benchmark::results_io::lock(
        &path,
        crate::benchmark::results_io::Holder::Writer,
    ) {
        Ok(l) => l,
        Err(e) => {
            warn!("benchmark history {what} waited for the results lock in vain: {e:#}");
            return json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                format!(
                    "The benchmark history was not changed: the benchmark results are busy ({e:#}). \
                     Wait for the running benchmark command to finish, then try again."
                ),
            );
        }
    };
    let hist = history_path(&path);
    let results = match BenchmarkResults::load(&path) {
        Ok(r) => r,
        // The history is there: nothing is seeded.
        Err(_) if matches!(History::load(&hist), Ok(Some(_))) => None,
        Err(e) => {
            let (status, why) = super::not_loaded(super::RESULTS, &e).into_parts();
            return json_error(
                status,
                format!("The benchmark history was not changed. {why}"),
            );
        }
    };
    match History::update(&hist, results.as_ref(), edit) {
        Ok((message, warnings)) => {
            info!("benchmark history {what}: {message}");
            Json(serde_json::json!({
                "success": true,
                "message": message,
                "warnings": warnings,
            }))
            .into_response()
        }
        Err(e) if e.downcast_ref::<UnknownRun>().is_some() => {
            json_error(StatusCode::NOT_FOUND, e.to_string())
        }
        Err(e) => {
            warn!("benchmark history {what} failed: {e:#}");
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!(
                    "The benchmark history was not changed: {e:#}. Check that {} is writable.",
                    hist.display()
                ),
            )
        }
    }
}

/// `POST /v1/benchmark/history/pin` (form `model`, `run_id`, `pinned=1|0`, default 1): pin a
/// run as the model's baseline (unpinning its other runs), or unpin it. 400 without `model` /
/// `run_id`, 404 for an unknown run.
pub(in crate::server) async fn history_pin(
    State(state): State<Arc<AppState>>,
    form: Result<Form<Vec<(String, String)>>, FormRejection>,
) -> Response {
    let form = match form {
        Ok(Form(f)) => f,
        Err(e) => {
            let (status, message) = form::rejected(e).into_parts();
            return json_error(status, message);
        }
    };
    crate::server::blocking(move || {
        let (Some(model), Some(run_id)) = (field(&form, "model"), field(&form, "run_id")) else {
            return json_error(StatusCode::BAD_REQUEST, "give `model` and `run_id`");
        };
        let pinned = field(&form, "pinned").is_none_or(crate::server::form::truthy);
        let (model, run_id) = (model.to_string(), run_id.to_string());
        edit_history(&state, "pin", move |h| {
            UnknownRun::check(h, &model, &run_id)?;
            h.pin(&model, &run_id, pinned)?;
            Ok(if pinned {
                format!(
                    "Run {run_id} of {model} is now its baseline: changes are shown against it."
                )
            } else {
                format!(
                    "Run {run_id} of {model} is no longer pinned: changes are shown against the \
                     previous comparable run."
                )
            })
        })
    })
    .await
}

/// `POST /v1/benchmark/history/delete` (form `model` + `run_id`: one run; `model` + `all=1`:
/// every run of the model; `all=1` alone: the whole history). 400 for another combination and for
/// a `model` or `run_id` that is there but empty (a script's unset variable must not delete more than
/// it names), 404 for an unknown run.
pub(in crate::server) async fn history_delete(
    State(state): State<Arc<AppState>>,
    form: Result<Form<Vec<(String, String)>>, FormRejection>,
) -> Response {
    let form = match form {
        Ok(Form(f)) => f,
        Err(e) => {
            let (status, message) = form::rejected(e).into_parts();
            return json_error(status, message);
        }
    };
    if let Some(k) = ["model", "run_id"]
        .into_iter()
        .find(|k| form::value(&form, k) == Some(""))
    {
        return json_error(
            StatusCode::BAD_REQUEST,
            format!("`{k}` is empty, so nothing was deleted; name it, or leave the field out"),
        );
    }
    crate::server::blocking(move || {
        let model = field(&form, "model").map(str::to_string);
        let run_id = field(&form, "run_id").map(str::to_string);
        let all = field(&form, "all").is_some_and(crate::server::form::truthy);
        match (model, run_id, all) {
            (Some(model), Some(run_id), false) => edit_history(&state, "delete", move |h| {
                UnknownRun::check(h, &model, &run_id)?;
                h.delete(&model, &run_id)?;
                Ok(format!(
                    "Deleted run {run_id} of {model} from the benchmark history."
                ))
            }),
            (Some(model), None, true) => edit_history(&state, "delete", move |h| {
                let n = h.delete_model(&model);
                Ok(format!(
                    "Deleted {n} run(s) of {model} from the benchmark history."
                ))
            }),
            (None, None, true) => edit_history(&state, "delete", |h| {
                let n = h.clear();
                Ok(format!(
                    "Deleted the whole benchmark history ({n} run(s)). The saved results are \
                     kept; the next run starts a new history."
                ))
            }),
            _ => json_error(
                StatusCode::BAD_REQUEST,
                "give `model` and `run_id` (one run), `model` and `all=1` (every run of the \
                 model), or `all=1` (the whole history)",
            ),
        }
    })
    .await
}

#[cfg(test)]
mod tests;
