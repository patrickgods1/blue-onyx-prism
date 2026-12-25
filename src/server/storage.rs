//! The Storage card of the Config page's Resources tab. Admin only.
//!
//! - `GET /v1/storage`: the card ([`crate::storage::usage::Report`]): "safe to clear" and "your
//!   data", with sizes. Measured on its own thread and kept a minute; while a measurement runs the
//!   answer has `computing: true` (and the previous report, if any), and the page asks again.
//! - `POST /v1/storage/clear` (`id`: `cache:<name>`, `staging`, `work`, `logs`, `uv-cache`): one
//!   Clear. Only rebuildable files go; a crashed auto-label's finished frames are written to their
//!   label files before its folder goes; the uv cache is refused (409) while an export or a
//!   training environment setup holds the export lock. What could not be deleted is named in the message
//!   (`success: false`).
//! - `POST /v1/storage/exports/remove` (`name`): delete one review export; refused while a queued
//!   or running training run reads it, and while the list of runs that says so cannot be read
//!   ([`runs_to_check`]).
//!
//! Both POSTs answer 400 for a form without their field ([`form::missing`]).

use super::answer::{Answer, Refused, json_fail};
use super::{AppState, blocking, form};
use crate::config::Config;
use crate::resources::catalog::format_size;
use crate::storage::{self, sweep, usage};
use crate::training::service::{RunRecord, load_bare_records};
use crate::training::task;
use axum::Json;
use axum::extract::rejection::FormRejection;
use axum::extract::{Form, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

/// How long `GET /v1/storage` waits for a measurement before answering `computing`.
const WAIT: Duration = Duration::from_millis(1500);

/// `GET /v1/storage`.
pub(super) async fn status(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        let s = sweep::Settings::for_config(&state.config_read());
        let runs = crate::server::train::runs::records(&state);
        let (report, computing) = usage::current(s, runs, WAIT);
        Json(serde_json::json!({
            "success": true,
            "computing": computing,
            "report": report.as_deref(),
        }))
        .into_response()
    })
    .await
}

/// The required field `key` of the form: 400 when the request could not be read or lacks it.
fn required(
    posted: Result<Form<HashMap<String, String>>, FormRejection>,
    key: &str,
) -> Result<String, Refused> {
    let Form(f) = posted.map_err(form::rejected)?;
    form::field_in(&f, key)
        .map(str::to_string)
        .ok_or_else(|| form::missing(key))
}

/// `POST /v1/storage/clear` (`id`).
pub(super) async fn clear(
    State(state): State<Arc<AppState>>,
    posted: Result<Form<HashMap<String, String>>, FormRejection>,
) -> Answer {
    let id = required(posted, "id")?;
    Ok(blocking(move || {
        let Some(what) = sweep::Clear::parse(&id) else {
            return json_fail(
                StatusCode::BAD_REQUEST,
                format!("'{id}' is not something the Storage card can clear; reload the page"),
            );
        };
        let s = sweep::Settings::for_config(&state.config_read());
        let result = sweep::clear(&s, &what);
        usage::invalidate();
        match result {
            Ok(rep) => {
                let freed = storage::total(&rep.removed);
                let mut message = match (rep.removed.len(), rep.kept.is_empty()) {
                    (0, true) => "nothing to clear".to_string(),
                    (0, false) => "nothing was removed".to_string(),
                    (n, _) => format!("removed {n} item(s), {} freed", format_size(freed)),
                };
                if !rep.kept.is_empty() {
                    message.push_str(&format!("; kept: {}", rep.kept.join("; ")));
                }
                Json(serde_json::json!({
                    "success": rep.kept.is_empty(),
                    "message": message,
                    "freed": freed,
                    "removed": rep.removed,
                }))
                .into_response()
            }
            Err(e) => json_fail(StatusCode::CONFLICT, format!("{e:#}")),
        }
    })
    .await)
}

/// The training runs a removal of an export is checked against. While another process owns the
/// training folder (a `train` command, a second service), its `runs.json` alone says which exports
/// it uses: Err, with why, when that list cannot be read in full. In a folder nobody owns a damaged
/// list blocks nothing (it stays damaged until a queue starts there); one that cannot be read now
/// still does: it may name a run that is going on (its busy marker is then held).
fn runs_to_check(state: &AppState, config: &Config) -> Result<Vec<RunRecord>, String> {
    // First: it may make a queue that waited for the folder its owner.
    let mut runs = crate::server::train::runs::records(state);
    let file = crate::training::runs_file(config);
    let ours = crate::server::train::runs::started_queue()
        .is_some_and(|q| q.store().as_deref() == Some(file.as_path()) && !q.foreign_owner());
    if ours {
        // The lock in hand may be of a file under the mount of a drive connected since: the drive's list
        // then names the runs of another process (the queue finds out at its next save). Of a run in
        // both, the queue knows best.
        let there = load_bare_records(&file);
        let others: Vec<RunRecord> = there
            .into_iter()
            .filter(|r| !runs.iter().any(|own| own.id == r.id))
            .collect();
        runs.extend(others);
        return Ok(runs);
    }
    let owned = task::queue_owned(&task::queue_lock_file(&file));
    let problem = |why: String| {
        let file = file.display();
        if owned {
            format!(
                "another blue-onyx-prism process is using the training folder, and which exports \
                 its runs use is not known: {file} {why}. Try again, or wait for that process to \
                 finish"
            )
        } else {
            format!(
                "which exports the training runs use is not known: {file} {why}. Check that no \
                 other program holds it and that the service may read it, then try again"
            )
        }
    };
    let bytes = crate::json_aside::read_retrying(&file)
        .map_err(|e| problem(format!("cannot be read ({e})")))?
        .unwrap_or_else(|| b"[]".to_vec());
    let listed = match serde_json::from_slice::<Vec<serde::de::IgnoredAny>>(&bytes) {
        Ok(list) => list.len(),
        Err(e) if owned => return Err(problem(format!("is damaged ({e})"))),
        Err(_) => return Ok(runs),
    };
    // Read again as records: one of a later version, or a read that fails, makes it too few.
    let there = load_bare_records(&file);
    if owned && there.len() < listed {
        return Err(problem(format!(
            "holds {} run(s) that could not be read",
            listed - there.len()
        )));
    }
    runs.extend(there);
    Ok(runs)
}

/// `POST /v1/storage/exports/remove` (`name`).
pub(super) async fn remove_export(
    State(state): State<Arc<AppState>>,
    posted: Result<Form<HashMap<String, String>>, FormRejection>,
) -> Answer {
    let name = required(posted, "name")?;
    Ok(blocking(move || {
        let config = state.config_read().clone();
        let runs = match runs_to_check(&state, &config) {
            Ok(r) => r,
            Err(why) => {
                return json_fail(
                    StatusCode::CONFLICT,
                    format!("the export {name} was not removed: {why}"),
                );
            }
        };
        let training = crate::training::training_dir(&config);
        let configured: Vec<_> = config
            .training
            .datasets
            .iter()
            .map(|d| config.data_path(d))
            .collect();
        let result = sweep::remove_export(&training, &name, &runs, &configured);
        usage::invalidate();
        match result {
            Ok(r) => Json(serde_json::json!({
                "success": true,
                "message": format!("removed the export {name} ({} freed)", format_size(r.bytes)),
                "freed": r.bytes,
            }))
            .into_response(),
            Err(e) => json_fail(StatusCode::CONFLICT, format!("{e:#}")),
        }
    })
    .await)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
