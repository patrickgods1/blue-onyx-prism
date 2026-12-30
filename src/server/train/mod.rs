//! The Train area: nine tabs at their own URLs, each an item of the app's side rail
//! ([`crate::server::page::RAIL`]: Collect, Import, Auto-label, Review, Refine, Dataset, Train, Models,
//! Jobs). This file holds what the tabs share: the tab list, `GET /train` (the most useful tab) and the
//! area's routes.
//!
//! Its parts:
//! - `next_step`: the one suggested next action, a pure rule over the strip's counts;
//! - `counts`: the walks of the folder under review and their kept answers;
//! - `summary`: `GET /v1/train/summary`, the counts of the status strip and the suggested action;
//! - `exports`: a review export folder as the tabs list it;
//! - `dataset_tab`: the Dataset tab.
//!
//! The other tabs render in [`crate::server::train::collect`], [`super::review`], [`super::refine`],
//! [`crate::server::train::runs`] and [`crate::server::train::jobs`].
//!
//! Nothing here walks the frames on the request path: the walk (`queue::tally`, then `auto_gap`
//! for the frames no auto-label run has seen) runs on its own thread and its answer is kept
//! ([`tally_of`]), so a large dataset delays neither the pages (the strip and the
//! rail's badges are filled by `assets/train-area.js` / `assets/shell.js` after the page is up) nor
//! the summary route.

pub(super) mod collect;
mod counts;
mod dataset_tab;
mod exports;
pub(super) mod jobs;
mod next_step;
pub(super) mod runs;
pub(super) mod sam3_access;
mod summary;
pub(super) mod switch;
pub(super) mod tasks;

pub(super) use counts::{forget_tally, tally_of};
pub(super) use exports::{ExportRow, export_row};
pub(crate) use next_step::{NextStep, next_step};
pub(super) use summary::{history_runs, summary_of};

use super::{AppState, blocking};
use crate::server::Shared;
use crate::training::task::TaskKind;
use axum::extract::DefaultBodyLimit;
use axum::extract::State;
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::{MethodRouter, get, post};
use dataset_tab::dataset_page;
use std::sync::Arc;
use std::time::Duration;
use summary::summary;

pub(super) const COLLECT: &str = "collect";
pub(super) const IMPORT: &str = "import";
pub(super) const AUTOLABEL: &str = "autolabel";
pub(super) const REVIEW: &str = "review";
pub(super) const REFINE: &str = "refine";
pub(super) const DATASET: &str = "dataset";
pub(super) const TRAIN: &str = "train";
pub(super) const MODELS: &str = "models";
pub(super) const JOBS: &str = "jobs";
/// Not a tab of the area: the one [`NextStep`] that leads out of it (`/benchmark/run`).
const BENCHMARK: &str = "benchmark";

/// The tabs in nav order: id, title.
pub(super) const TABS: [(&str, &str); 9] = [
    (COLLECT, "Collect"),
    (IMPORT, "Import"),
    (AUTOLABEL, "Auto-label"),
    (REVIEW, "Review"),
    (REFINE, "Refine"),
    (DATASET, "Dataset"),
    (TRAIN, "Train"),
    (MODELS, "Trained models"),
    (JOBS, "Jobs"),
];

/// The tab a job action's form came from (its hidden `tab` field: the Jobs tab's history, the
/// Models tab's rows, Refine's check), so its answer lands where it was pressed; `default` for
/// anything else.
pub(super) fn jobs_tab(field: Option<&str>, default: &'static str) -> &'static str {
    [IMPORT, AUTOLABEL, REFINE, TRAIN, MODELS, JOBS]
        .into_iter()
        .find(|t| field == Some(*t))
        .unwrap_or(default)
}

/// The title of tab `id`.
pub(super) fn tab_title(id: &str) -> &'static str {
    TABS.iter().find(|(t, _)| *t == id).map_or("Train", |t| t.1)
}

/// The tab with the jobs of `kind`.
pub(super) const fn task_tab(kind: TaskKind) -> &'static str {
    match kind {
        TaskKind::Import => IMPORT,
        // The overlap check is started from Review and shows with the auto-label jobs.
        TaskKind::Autolabel | TaskKind::Overlaps => AUTOLABEL,
        TaskKind::Refine => REFINE,
    }
}

/// `GET /train`: the tab [`next_step`] points at ([`entry_link`]). It never waits long: a folder
/// still being counted opens Review, which counts for itself.
pub(super) async fn entry(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        let (s, _) = summary_of(&state, Duration::from_millis(400), Duration::ZERO);
        let link = entry_link(next_step(&s));
        // The server's redirect drops the fragment on some clients; the tab is what matters.
        let at = link.split('#').next().unwrap_or(&link).to_string();
        Redirect::temporary(&at).into_response()
    })
    .await
}

/// Where `GET /train` goes for `next`: its link, except the one step that leads out of the area
/// (*Benchmark it*), which opens the Models tab: `/train` stays in the area.
fn entry_link(next: NextStep) -> String {
    if next.tab == BENCHMARK {
        "/train/models".to_string()
    } else {
        next.link
    }
}

/// The Train area's routes (admin, [`crate::server::admin_routes`]): the tabs, their forms and
/// their JSON, with their body limits.
pub(super) fn routes() -> Vec<(&'static str, MethodRouter<Shared>)> {
    vec![
        ("/train", get(entry)),
        ("/train/collect", get(collect::page)),
        ("/train/import", get(runs::import_tab)),
        ("/train/autolabel", get(runs::autolabel_tab)),
        ("/train/dataset", get(dataset_page)),
        ("/train/train", get(runs::train_tab)),
        ("/train/models", get(runs::models_tab)),
        ("/train/jobs", get(runs::jobs_page)),
        ("/v1/train/summary", get(summary)),
        ("/v1/train/jobs", get(jobs::jobs)),
        ("/train/collect/settings", post(collect::settings)),
        ("/train/collect/review", post(collect::review)),
        ("/train/collect/resume", post(collect::resume)),
        ("/v1/dataset/image", get(collect::image)),
        ("/v1/dataset/sidecar", get(collect::sidecar)),
        ("/v1/dataset", get(collect::json)),
        ("/v1/train", get(runs::json)),
        (
            "/v1/train/metric-columns",
            super::small(post(runs::metric_columns)),
        ),
        ("/v1/train/dataset-classes", get(runs::dataset_classes)),
        (
            "/v1/train/balance-preview",
            post(runs::balance_preview).layer(DefaultBodyLimit::max(runs::BALANCE_PREVIEW_LIMIT)),
        ),
        ("/v1/train/compare", get(runs::compare_json)),
        ("/train/train/queue", post(runs::queue)),
        ("/train/jobs/cancel", post(runs::cancel)),
        ("/train/jobs/finish", post(runs::finish)),
        ("/train/jobs/pause", post(runs::pause)),
        ("/train/jobs/resume", post(runs::resume)),
        ("/train/jobs/remove", post(runs::remove)),
        ("/train/jobs/retry-export", post(runs::retry_export)),
        ("/train/models/use", post(runs::use_model)),
        ("/train/models/revert", post(switch::revert)),
        ("/v1/train/switch-preview", get(switch::preview)),
        ("/train/train/datasets", post(runs::datasets)),
        ("/train/train/dir", post(runs::set_dir)),
        ("/train/train/remove-env", post(runs::remove_env)),
        ("/train/import/start", post(tasks::import)),
        ("/v1/import/preview", get(tasks::import_preview)),
        ("/train/autolabel/start", post(tasks::autolabel)),
        ("/v1/autolabel/preview", post(tasks::autolabel_preview)),
        ("/v1/autolabel/models", get(tasks::autolabel_models)),
        ("/v1/autolabel/sam3", get(sam3_access::status)),
        ("/v1/autolabel/sam3/download", post(sam3_access::download)),
        ("/v1/autolabel/sam3/remove", post(sam3_access::remove)),
    ]
}

#[cfg(test)]
mod tests;
