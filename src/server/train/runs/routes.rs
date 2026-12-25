//! The handlers of the Import, Auto-label, Train, Models and Jobs tabs (`GET /train/...`), the run
//! queue's actions (`POST /train/{train,jobs}/*`: queue, cancel, finish, pause, resume, retry
//! export, remove) and the page's JSON (`GET /v1/train`, the comparison). Forms are read with
//! [`crate::server::form`] and [`super::fields`]; pages are [`view`]. The other actions and JSON
//! routes are in the parts:
//! - [`use_as`]: `POST /train/models/use`, a trained model as default, night model or verifier;
//! - [`preview`]: what the Train form asks while it is filled in (the class list, the balance
//!   preview);
//! - [`settings`]: metric columns, datasets, training folder, remove environment.

use super::fields::{
    allow_in, checked_datasets, checked_folder, offered_datasets, requests_from_form, unique_name,
};
use super::history::HistoryFilter;
use super::view::{flash, flash_in, group_comparison, tab_view, view, view_in};
use super::{poll, records, runs, service, shown, started_queue, tasks};
use crate::resources::catalog::{self, Platform};
use crate::resources::export::train::{self as env, TrainPaths};
use crate::server::answer::json_fail;
use crate::server::form::{checked, field};
use crate::server::train::{AUTOLABEL, IMPORT, JOBS, MODELS, TRAIN, jobs_tab};
use crate::server::{AppState, Shared, blocking, save_config};
use crate::training::retry;
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;

mod preview;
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
    axum::extract::Query(q): axum::extract::Query<TrainingQuery>,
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

/// `POST /train/train/queue`: queue one run per ticked model.
pub(in crate::server) async fn queue(
    State(shared): State<Shared>,
    body: axum::body::Bytes,
) -> Response {
    blocking(move || {
        let state = shared.current();
        let f = crate::server::form::parse(&body);
        let config = state.config_read().clone();
        let cap = crate::training::capability_with_runs(&runs(&state));
        let result = (|| -> anyhow::Result<String> {
            let (mut reqs, name) = requests_from_form(&f, &cap, &config.training)?;
            let bench_devices = reqs
                .first()
                .map(|r| r.benchmark_devices.clone())
                .unwrap_or_default();
            // Only folders the page offers, or ones the file browser may show / picked natively.
            let allow = allow_in(&config);
            let datasets = checked_datasets(&f, &offered_datasets(&config), &allow)?;
            let install_dir = checked_folder(
                "install the model in",
                field(&f, "install_dir"),
                &config.data_root(),
                &allow,
            )?;
            if let Some(d) = &install_dir {
                crate::config::check_output_folder("install the model in", d, &config.data_root())?;
            }
            for r in &mut reqs {
                r.datasets.clone_from(&datasets);
                r.install_dir.clone_from(&install_dir);
            }
            // The chosen GPU's lane (another GPU may need the other PyTorch build).
            if let Some(a) = &cap.resolve_gpu(field(&f, "gpu"))? {
                let paths = TrainPaths::for_config(&config);
                if !env::train_env_ready(&paths, Platform::current(), a.lane())
                    && !config.allow_large_downloads
                    && !checked(&f, "confirm_large")
                {
                    let (dl, _) = a.lane().estimate();
                    anyhow::bail!(
                        "the training environment (PyTorch {}) is a large download (about {}): \
                         tick \"Allow downloads over 500 MB\" to confirm, or enable \
                         allow_large_downloads",
                        a.lane().as_str(),
                        catalog::format_size(dl)
                    );
                }
            }
            let svc = service(&shared);
            // Default names, made unique here: a comparison queued again within the minute
            // (the stamp's resolution) gets `-2`, ... instead of a refusal.
            let stamp = crate::clock::zone()
                .wall(std::time::SystemTime::now())
                .format("%Y%m%d-%H%M")
                .to_string();
            let busy: Vec<String> = svc
                .records()
                .into_iter()
                .filter(|r| r.state.is_busy())
                .map(|r| r.name)
                .collect();
            let models_dir = TrainPaths::for_config(&config).export.models;
            let mut names: Vec<String> = Vec::new();
            let mut jobs = Vec::new();
            for r in reqs {
                // Repeats of a seed beyond the first: `-s<i>` after the typed / default name.
                let seed_suffix = match r.train_seed {
                    Some(i) if i > 0 => format!("-s{i}"),
                    _ => String::new(),
                };
                let typed = name.as_ref().map(|n| format!("{n}{seed_suffix}"));
                let name = typed.unwrap_or_else(|| {
                    let base = format!(
                        "{}{seed_suffix}",
                        r.recipe.default_name(r.scene.label(), &stamp)
                    );
                    let dir = r.install_dir.as_deref().unwrap_or(&models_dir);
                    unique_name(&base, |n| {
                        names.iter().chain(&busy).any(|o| o.eq_ignore_ascii_case(n))
                            || config
                                .models
                                .iter()
                                .any(|m| m.effective_name().eq_ignore_ascii_case(n))
                            || dir.join(format!("{n}.onnx")).exists()
                    })
                });
                names.push(name.clone());
                jobs.push(crate::training::plan_job(&config, r, &cap, Some(name))?);
            }
            crate::training::check_jobs(&config, &jobs)?;
            let mut queued = Vec::new();
            for job in jobs {
                let on = job
                    .request
                    .gpu
                    .as_ref()
                    .map(|_| format!(" on {}", job.accelerator.device_arg()))
                    .unwrap_or_default();
                let label = format!("{} ({}{on})", job.name, job.request.recipe.label());
                svc.enqueue(job).map_err(anyhow::Error::msg)?;
                queued.push(label);
            }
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
        let ok = started_queue().is_some_and(|s| s.cancel(&id));
        if ok {
            view_in(
                &state,
                tab,
                filter,
                Some(format!("Cancelling run {id}.")),
                None,
            )
        } else {
            view_in(
                &state,
                tab,
                filter,
                None,
                Some(format!("No queued or running run {id}.")),
            )
        }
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
        let r = started_queue()
            .ok_or_else(|| format!("no run {id}"))
            .and_then(|s| s.finish(&id));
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
        let ok = started_queue().is_some_and(|s| if pause { s.pause(&id) } else { s.resume(&id) });
        match (ok, pause) {
            (true, true) => view_in(
                &state,
                tab,
                filter,
                Some(format!(
                    "Paused {id}: its processes are suspended (models stay loaded and GPU memory \
                     stays in use); nothing else starts until you resume or cancel it."
                )),
                None,
            ),
            (true, false) => view_in(&state, tab, filter, Some(format!("Resumed {id}.")), None),
            (false, true) => view_in(
                &state,
                tab,
                filter,
                None,
                Some(format!("No running job {id}.")),
            ),
            (false, false) => view_in(
                &state,
                tab,
                filter,
                None,
                Some(format!("No paused job {id}.")),
            ),
        }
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
