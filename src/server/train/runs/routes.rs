//! The handlers of the Import, Auto-label, Train, Models and Jobs tabs (`GET /train/...`), the run
//! queue's actions (`POST /train/{train,jobs}/*`: queue, cancel, finish, pause, resume, retry
//! export, remove) and the page's JSON (`GET /v1/train`, the comparison). Forms are read with
//! [`crate::server::form`] and [`super::fields`]; pages are [`view`]. The other actions and JSON
//! routes are in the parts:
//! - [`queue_form`]: what the Train tab's form asks for, as the runs [`queue`] queues;
//! - [`use_as`]: `POST /train/models/use`, a trained model as default, night model or verifier;
//! - [`preview`]: what the Train form asks while it is filled in (the class list, the balance
//!   preview);
//! - [`settings`]: metric columns, datasets, training folder, remove environment.

use super::history::HistoryFilter;
use super::view::{flash, flash_in, group_comparison, tab_view, view};
use super::{foreign_jobs, poll, records, runs, service, shown, started_queue, tasks};
use crate::resources::catalog;
use crate::server::answer::json_fail;
use crate::server::form::{Params, checked, field};
use crate::server::train::{AUTOLABEL, IMPORT, JOBS, MODELS, TRAIN, jobs_tab};
use crate::server::{AppState, Shared, blocking, save_config};
use crate::training::job::stop_file;
use crate::training::retry;
use crate::training::service::{ForeignJobs, RunRecord, TrainingService};
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use queue_form::Batch;
use std::sync::Arc;

mod preview;
mod queue_form;
mod settings;
mod use_as;

#[cfg(test)]
pub(super) use preview::unreviewed_now;
pub(in crate::server) use preview::{balance_preview, dataset_classes};
pub(in crate::server) use settings::{datasets, metric_columns, remove_env, set_dir};
#[cfg(test)]
pub(super) use settings::{remove_env_in, while_queue_idle};
pub(in crate::server) use use_as::use_model;
#[cfg(test)]
pub(crate) use use_as::{UseOptions, apply_use};

/// `GET /train/import`.
pub(in crate::server) async fn import_tab(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || view(&state, IMPORT, None, None)).await
}

/// `GET /train/autolabel`.
pub(in crate::server) async fn autolabel_tab(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || view(&state, AUTOLABEL, None, None)).await
}

/// `GET /train/train`.
pub(in crate::server) async fn train_tab(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || view(&state, TRAIN, None, None)).await
}

/// `GET /train/models`.
pub(in crate::server) async fn models_tab(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || view(&state, MODELS, None, None)).await
}

/// `GET /train/jobs` (`?kind=<kind>&failed=1&all=1`: [`HistoryFilter`]).
pub(in crate::server) async fn jobs_page(
    State(state): State<Arc<AppState>>,
    axum::extract::RawQuery(query): axum::extract::RawQuery,
) -> Response {
    let filter = HistoryFilter::of(&crate::server::form::parse(
        query.unwrap_or_default().as_bytes(),
    ));
    blocking(move || {
        crate::server::html(tab_view(
            &state,
            JOBS,
            None,
            None,
            runs(&state),
            filter,
            crate::training::capability_with_runs,
        ))
    })
    .await
}

/// Query of `GET /v1/train`: `poll=1` asks for the light answer of the page's tick, `have`
/// names the history it holds ([`poll`]).
#[derive(Debug, Default, serde::Deserialize)]
pub(in crate::server) struct TrainingQuery {
    #[serde(default)]
    poll: Option<String>,
    #[serde(default)]
    have: Option<String>,
}

/// `GET /v1/train`: capability and runs as JSON. With `poll=1` the page's poller gets only
/// the epochs it does not hold, and none of what its tick never reads ([`poll`]).
pub(in crate::server) async fn json(
    State(state): State<Arc<AppState>>,
    Params(q): Params<TrainingQuery>,
) -> Response {
    blocking(move || {
        let columns = state.config_read().training.effective_metric_columns();
        let busy = started_queue().is_some_and(|s| s.busy());
        let tasks = tasks(&state);
        if q.poll.as_deref().is_some_and(|p| !p.is_empty() && p != "0") {
            let have = q.have.as_deref().map(poll::parse_have);
            let v = poll::answer(
                shown(&state),
                &tasks,
                busy,
                serde_json::json!(columns),
                serde_json::json!(crate::training::progress::METRICS),
                have.as_ref(),
            );
            return Json(v).into_response();
        }
        let all = runs(&state);
        let cap = crate::training::capability_with_runs(&all);
        // What a run of each recipe trained here before would get now (none without a GPU).
        let forced = state.config_read().training.workers;
        let workers_learned = cap.accelerator.as_ref().map_or_else(Vec::new, |a| {
            crate::training::workers::learned_now(a, forced, &all)
        });
        Json(serde_json::json!({
            "capability": cap,
            "workers_learned": workers_learned,
            "busy": busy,
            "runs": all,
            "tasks": tasks,
            "metric_columns": columns,
            "metrics": crate::training::progress::METRICS,
        }))
        .into_response()
    })
    .await
}

/// `GET /v1/train/compare?group=<id>`: the day / night / mixed comparison of the runs queued
/// together as `group` ([`compare::compare`]): `runs` (id, name, state), `comparison` (rows,
/// best per column, comparable, warnings) and `text` (the CLI's table). 400 without a group,
/// 404 for an unknown one.
pub(in crate::server) async fn compare_json(
    State(state): State<Arc<AppState>>,
    axum::extract::Query(q): axum::extract::Query<Vec<(String, String)>>,
) -> Response {
    blocking(move || {
        let Some(group) = field(&q, "group").map(str::to_string) else {
            return json_fail(
                StatusCode::BAD_REQUEST,
                "give a comparison group (group=...)",
            );
        };
        let records = records(&state);
        match group_comparison(&records, &group) {
            Some((rs, c)) => Json(serde_json::json!({
                "success": true,
                "group": group,
                "runs": rs
                    .iter()
                    .map(|r| serde_json::json!({
                        "id": r.id, "name": r.name, "state": r.state.as_str()
                    }))
                    .collect::<Vec<_>>(),
                "text": c.render_text(),
                "comparison": c,
            }))
            .into_response(),
            None => json_fail(
                StatusCode::NOT_FOUND,
                format!("no comparison group {group} in the run list"),
            ),
        }
    })
    .await
}

/// `POST /train/train/queue`: queue one run per ticked model, scene and seed, all of them or none
/// ([`queue_form::plan_batch`], then [`TrainingService::enqueue_all`]).
pub(in crate::server) async fn queue(
    State(shared): State<Shared>,
    body: axum::body::Bytes,
) -> Response {
    blocking(move || {
        let state = shared.current();
        let f = crate::server::form::parse(&body);
        let config = state.config_read().clone();
        let all = runs(&state);
        let cap = crate::training::capability_with_runs(&all);
        let result = (|| -> anyhow::Result<String> {
            let busy: Vec<String> = all
                .into_iter()
                .filter(|r| r.state.is_busy())
                .map(|r| r.name)
                .collect();
            let stamp = crate::clock::zone()
                .wall(std::time::SystemTime::now())
                .format("%Y%m%d-%H%M")
                .to_string();
            let Batch {
                jobs,
                bench_devices,
            } = queue_form::plan_batch(&f, &config, &cap, &busy, &stamp)?;
            crate::training::check_jobs(&config, &jobs)?;
            let queued: Vec<String> = jobs.iter().map(queue_form::label).collect();
            // The queue starts here, not for a form refused above: from then on it owns the folder,
            // and `train` commands are refused.
            service(&shared)
                .enqueue_all(jobs)
                .map_err(anyhow::Error::msg)?;
            // The ticked benchmark devices become the setting (the next form starts from them).
            if bench_devices != config.training.benchmark_devices
                && let Err(e) = save_config(&state, "training page", |c| {
                    c.training.benchmark_devices.clone_from(&bench_devices);
                    Ok(())
                })
            {
                tracing::warn!("benchmark devices not saved: {e:#}");
            }
            Ok(format!("Queued: {}.", queued.join(", ")))
        })();
        flash(
            &state,
            TRAIN,
            result.map_err(|e| format!("Not queued: {e:#}")),
        )
    })
    .await
}

/// What Ctrl+C does to the jobs of [`foreign_jobs`].
const CTRL_C: &str = "Ctrl+C in that command cancels all of them";

/// Why an action on the jobs `f` is not done, and `instead`, what to do in the command that has them (not
/// when it is not known that there is one).
fn not_ours(f: ForeignJobs, instead: &str) -> String {
    if f.held {
        format!("{}. {instead}", f.why)
    } else {
        f.why
    }
}

/// Why nothing was done to job `id`: it has ended ([`TrainingService::ending`]), else `none`.
fn nothing_done(not_done: &str, id: &str, none: String) -> String {
    match started_queue().and_then(|s| s.ending(id)) {
        Some(why) => format!("{not_done}: {why}."),
        None => none,
    }
}

/// How to finish early the run `id` of [`foreign_jobs`], one of `runs`: only Ctrl+C would lose the
/// training.
fn finish_there(runs: &[RunRecord], id: &str) -> String {
    let file = runs.iter().find(|r| r.id == id).map_or_else(
        || "<run dir>/work/stop-request".to_string(),
        |r| stop_file(&r.run_dir).display().to_string(),
    );
    format!(
        "While the run trains, create the file {file}: the run ends after its current epoch and \
         makes a model of its best one. {CTRL_C}, and a cancelled training makes no model"
    )
}

/// `POST /train/jobs/cancel` (`id`).
pub(in crate::server) async fn cancel(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    blocking(move || {
        let f = crate::server::form::parse(&body);
        let tab = jobs_tab(field(&f, "tab"), TRAIN);
        let filter = HistoryFilter::of(&f);
        let id = field(&f, "id").unwrap_or_default().to_string();
        let done = match foreign_jobs(&state) {
            Some(f) => Err(format!("Not cancelled: {}.", not_ours(f, CTRL_C))),
            None if started_queue().is_some_and(|s| s.cancel(&id)) => {
                Ok(format!("Cancelling run {id}."))
            }
            None => Err(nothing_done(
                "Not cancelled",
                &id,
                format!("No queued or running run {id}."),
            )),
        };
        flash_in(&state, tab, filter, done)
    })
    .await
}

/// `POST /train/jobs/finish` (`id`): stop the running run after its current epoch and export its
/// best epoch ([`crate::training::service::TrainingService::finish`]).
pub(in crate::server) async fn finish(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    blocking(move || {
        let f = crate::server::form::parse(&body);
        let tab = jobs_tab(field(&f, "tab"), TRAIN);
        let filter = HistoryFilter::of(&f);
        let id = field(&f, "id").unwrap_or_default().to_string();
        let r = match (foreign_jobs(&state), started_queue()) {
            (Some(f), _) => Err(not_ours(f, &finish_there(&records(&state), &id))),
            (None, Some(s)) => s.finish(&id),
            (None, None) => Err(format!("no run {id}")),
        };
        flash_in(
            &state,
            tab,
            filter,
            r.map_err(|e| format!("Not finished: {e}.")),
        )
    })
    .await
}

/// `POST /train/jobs/pause` (`id`): suspend the running run or job's helper processes where they
/// are (models stay loaded, GPU memory stays held); the queue keeps its place.
pub(in crate::server) async fn pause(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    pause_or_resume(state, body, true).await
}

/// `POST /train/jobs/resume` (`id`): continue a paused run or job.
pub(in crate::server) async fn resume(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    pause_or_resume(state, body, false).await
}

async fn pause_or_resume(state: Arc<AppState>, body: axum::body::Bytes, pause: bool) -> Response {
    blocking(move || {
        let f = crate::server::form::parse(&body);
        let tab = jobs_tab(field(&f, "tab"), TRAIN);
        let filter = HistoryFilter::of(&f);
        let id = field(&f, "id").unwrap_or_default().to_string();
        let act = |s: Arc<TrainingService>| if pause { s.pause(&id) } else { s.resume(&id) };
        let done = match (foreign_jobs(&state), pause) {
            (Some(f), true) => Err(format!("Not paused: {}.", not_ours(f, CTRL_C))),
            (Some(f), false) => Err(format!("Not resumed: {}.", not_ours(f, CTRL_C))),
            (None, _) => match (started_queue().is_some_and(act), pause) {
                (true, true) => Ok(format!(
                    "Paused {id}: its processes are suspended (models stay loaded and GPU memory \
                     stays in use); nothing else starts until you resume or cancel it."
                )),
                (true, false) => Ok(format!("Resumed {id}.")),
                (false, true) => Err(nothing_done(
                    "Not paused",
                    &id,
                    format!("No running job {id}."),
                )),
                (false, false) => Err(format!("No paused job {id}.")),
            },
        };
        flash_in(&state, tab, filter, done)
    })
    .await
}

/// `POST /train/jobs/retry-export` (`id`): queue the export of a failed run's kept checkpoint
/// ([`retry::plan_retry`]).
pub(in crate::server) async fn retry_export(
    State(shared): State<Shared>,
    body: axum::body::Bytes,
) -> Response {
    blocking(move || {
        let state = shared.current();
        let f = crate::server::form::parse(&body);
        let tab = jobs_tab(field(&f, "tab"), TRAIN);
        let filter = HistoryFilter::of(&f);
        let id = field(&f, "id").unwrap_or_default().to_string();
        let result = (|| -> anyhow::Result<String> {
            let svc = service(&shared);
            let rec = svc.get(&id).ok_or_else(|| anyhow::anyhow!("no run {id}"))?;
            let config = state.config_read().clone();
            let cap = crate::training::capability_with_runs(&runs(&state));
            let job = retry::plan_retry(&config, &rec, &cap)?;
            svc.enqueue_retry(job).map_err(anyhow::Error::msg)?;
            Ok(format!(
                "Exporting {} from its best checkpoint. It is added to the config and benchmarked \
                 when that works.",
                rec.name
            ))
        })();
        flash_in(
            &state,
            tab,
            filter,
            result.map_err(|e| format!("Not queued: {e:#}.")),
        )
    })
    .await
}

/// `POST /train/jobs/remove` (`id`, optional `delete_files`): forget a finished run; with
/// `delete_files` its folder goes too ([`retry::delete_run_files`]), else its files stay.
pub(in crate::server) async fn remove(
    State(shared): State<Shared>,
    body: axum::body::Bytes,
) -> Response {
    blocking(move || {
        let state = shared.current();
        let f = crate::server::form::parse(&body);
        let tab = jobs_tab(field(&f, "tab"), TRAIN);
        let filter = HistoryFilter::of(&f);
        let id = field(&f, "id").unwrap_or_default().to_string();
        if checked(&f, "delete_files") {
            let config = state.config_read().clone();
            let size = service(&shared)
                .record(&id)
                .map_or(0, |r| retry::disk_use(&r.run_dir));
            let done =
                service(&shared).remove_with_files(&id, |r| retry::delete_files_of(&config, r));
            let done = done.map(|r| {
                format!(
                    "Removed run {} and deleted its files ({}).",
                    r.name,
                    catalog::format_size(size)
                )
            });
            return flash_in(&state, tab, filter, done);
        }
        let removed = service(&shared)
            .remove(&id)
            .map(|()| format!("Removed run {id} from the list."));
        flash_in(&state, tab, filter, removed)
    })
    .await
}
