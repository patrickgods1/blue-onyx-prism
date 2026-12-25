//! The training settings the tabs save in the config: the epoch table's columns
//! ([`metric_columns`]), the offered export folders ([`datasets`]) and the training folder
//! ([`set_dir`]); and the removal of the training environment ([`remove_env`]). What must not meet
//! a job runs with the queue held idle ([`while_queue_idle`]).

use super::super::fields::{DatasetEdit, allow_in, checked_training_dir, dataset_edit};
use super::super::view::{flash, view};
use super::super::{started_queue, sync_store};
use crate::resources::export::train::{self as env, TrainPaths};
use crate::server::answer::{json_body, json_fail};
use crate::server::form::field;
use crate::server::train::TRAIN;
use crate::server::{AppState, blocking, save_config};
use crate::training::service::TrainingService;
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;

/// Body of `POST /v1/train/metric-columns`.
#[derive(serde::Deserialize)]
struct MetricColumnsBody {
    columns: Vec<String>,
}

/// `POST /v1/train/metric-columns` with `{columns: ["map", "f2", ...]}`: saves the per-epoch
/// table's columns (`training.metric_columns`, [`crate::training::config::
/// validate_metric_columns`]; the default list is stored as empty) and answers the effective
/// list. 413 over [`crate::server::review::SMALL_BODY_LIMIT`], 415 without a JSON body, 400 on a
/// bad list.
pub(in crate::server) async fn metric_columns(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    body: Result<axum::body::Bytes, axum::extract::rejection::BytesRejection>,
) -> Response {
    let b: MetricColumnsBody = match json_body(&headers, body) {
        Ok(b) => b,
        Err((status, message)) => return json_fail(status, message),
    };
    blocking(move || {
        use crate::training::config::{DEFAULT_METRIC_COLUMNS, validate_metric_columns};
        let cols: Vec<String> = b.columns.iter().map(|c| c.trim().to_string()).collect();
        if cols.is_empty() {
            return json_fail(
                StatusCode::BAD_REQUEST,
                "Not saved: choose at least one column",
            );
        }
        if let Err(e) = validate_metric_columns(&cols) {
            return json_fail(StatusCode::BAD_REQUEST, format!("Not saved: {e:#}"));
        }
        let stored = if cols == DEFAULT_METRIC_COLUMNS {
            Vec::new()
        } else {
            cols.clone()
        };
        let result = save_config(&state, "training page", |c| {
            c.training.metric_columns.clone_from(&stored);
            c.training.validate()
        });
        match result {
            Ok(msg) => Json(serde_json::json!({
                "success": true,
                "message": msg,
                "columns": cols,
            }))
            .into_response(),
            Err(e) => json_fail(StatusCode::BAD_REQUEST, format!("Not saved: {e:#}")),
        }
    })
    .await
}

/// `POST /train/train/datasets` (see [`dataset_edit`]): the export folders offered.
pub(in crate::server) async fn datasets(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    blocking(move || {
        let f = crate::server::form::parse(&body);
        let config = state.config_read().clone();
        let result = dataset_edit(&f)
            .and_then(|edit| match edit {
                // The same check as the queue: a browsable folder or one picked natively.
                DatasetEdit::Add(p) => allow_in(&config)(&p.to_string_lossy())
                    .map(DatasetEdit::Add)
                    .map_err(|e| anyhow::anyhow!("another folder: {e}")),
                remove => Ok(remove),
            })
            .and_then(|edit| {
                save_config(&state, "training page", |c| {
                    match &edit {
                        DatasetEdit::Add(p) => {
                            let dir = c.data_path(p);
                            crate::training::dataset::read_classes(&dir)?;
                            if !c.training.datasets.contains(p) {
                                c.training.datasets.push(p.clone());
                            }
                        }
                        DatasetEdit::Remove(p) => c.training.datasets.retain(|d| d != p),
                    }
                    c.training.validate()
                })
            });
        flash(
            &state,
            TRAIN,
            result.map_err(|e| format!("Not saved: {e:#}")),
        )
    })
    .await
}

/// `POST /train/train/dir` (`training_dir`; empty = the default `<data root>/training`): the
/// training folder (`training.dir`), saved with [`save_config`]. The folder must exist and pass
/// [`checked_training_dir`] (the folder rules, and no write for other accounts). Refused (409) while a run or task is queued or running; otherwise the
/// save and the queue's move to the new folder ([`sync_store`]) run with every enqueue held off
/// ([`while_queue_idle`]), so no job is queued into the old folder in between: runs, imports
/// and exports in the old folder stay there.
pub(in crate::server) async fn set_dir(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    blocking(move || {
        let refused = |message: String| {
            (
                StatusCode::CONFLICT,
                view(&state, TRAIN, None, Some(message)),
            )
                .into_response()
        };
        if started_queue().is_some_and(|s| s.busy()) {
            return refused(
                "Not saved: a training run, import or auto-label job is queued or running; wait \
                 for it or cancel it, then change the training folder."
                    .into(),
            );
        }
        let f = crate::server::form::parse(&body);
        let config = state.config_read().clone();
        let root = config.data_root();
        let new = match checked_training_dir(
            field(&f, "training_dir"),
            &root,
            &allow_in(&config),
            &crate::private_dir::open_to_others,
        ) {
            // The default folder is kept as the default (it follows the data root).
            Ok(new) => {
                let default = crate::training::config::TrainingConfig::default().dir_in(&root);
                new.filter(|p| default.canonicalize().ok().as_ref() != Some(p))
            }
            Err(e) => {
                return view(&state, TRAIN, None, Some(format!("Not saved: {e:#}")));
            }
        };
        let save = || -> anyhow::Result<String> {
            let old = crate::training::training_dir(&state.config_read());
            let saved = save_config(&state, "training page", |c| {
                c.training.dir.clone_from(&new);
                Ok(())
            })?;
            let now = crate::training::training_dir(&state.config_read());
            if let Some(svc) = started_queue() {
                sync_store(&svc, &now.join(crate::training::service::RUNS_FILE));
            }
            Ok(if now == old {
                saved
            } else {
                format!(
                    "Training folder: {}. Runs, imports and exports in {} stay there (not moved). \
                     {saved}",
                    now.display(),
                    old.display()
                )
            })
        };
        match while_queue_idle(started_queue().as_deref(), save) {
            Err(why) => refused(format!("Not saved: {why}.")),
            Ok(saved) => flash(
                &state,
                TRAIN,
                saved.map_err(|e| format!("Not saved: {e:#}")),
            ),
        }
    })
    .await
}

/// `POST /train/train/remove-env`: delete the training environment ([`remove_env_in`]).
pub(in crate::server) async fn remove_env(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        let paths = TrainPaths::for_config(&state.config_read());
        match remove_env_in(started_queue().as_deref(), &paths) {
            Ok(message) => view(&state, TRAIN, Some(message), None),
            Err((code, message)) => {
                (code, view(&state, TRAIN, None, Some(message))).into_response()
            }
        }
    })
    .await
}

/// Run `act` with every enqueue of `queue` held off ([`TrainingService::while_idle`]); refused
/// with its reason while the queue is busy or stopped. Without a started queue nothing of this
/// process can run, so `act` runs at once (the tool locks cover a job that starts meanwhile).
pub(in crate::server::train::runs) fn while_queue_idle<T>(
    queue: Option<&TrainingService>,
    act: impl FnOnce() -> T,
) -> Result<T, String> {
    match queue {
        Some(q) => q.while_idle(&|_, _| None, act),
        None => Ok(act()),
    }
}

/// Delete the training environment under `paths`: refused (409) while `queue` has a job queued
/// or running, and while a training, import, auto-label, dataset check, environment setup or
/// export of any process holds a tool lock ([`env::remove_train_env`], [`ToolsBusy`]). The
/// removal runs with enqueues held off ([`while_queue_idle`]). Another failure is shown with
/// 200, as the page always did.
///
/// [`ToolsBusy`]: crate::resources::export::ToolsBusy
pub(in crate::server::train::runs) fn remove_env_in(
    queue: Option<&TrainingService>,
    paths: &TrainPaths,
) -> Result<String, (StatusCode, String)> {
    if queue.is_some_and(TrainingService::busy) {
        return Err((
            StatusCode::CONFLICT,
            "A run is queued or running; cancel it first.".into(),
        ));
    }
    match while_queue_idle(queue, || env::remove_train_env(paths)) {
        Err(why) => Err((StatusCode::CONFLICT, format!("Not removed: {why}."))),
        Ok(Ok(())) => Ok("Removed the training environment.".into()),
        Ok(Err(e)) if e.is::<crate::resources::export::ToolsBusy>() => {
            Err((StatusCode::CONFLICT, format!("Not removed: {e:#}.")))
        }
        Ok(Err(e)) => Err((StatusCode::OK, format!("Not removed: {e:#}"))),
    }
}
