//! The Import, Auto-label, Train, Models and Jobs tabs' pages: [`view`] reads the run records and
//! the config, builds the part every tab shows ([`TrainPage`], `train/training.html`: the tab
//! strip, the message line, the "Last <kind>" line of Import, Auto-label and Train), then only what
//! the asked tab shows ([`tab_view`]), each tab its own template extending that page. What this
//! machine can train ([`Capability`]) is probed only for Import, Auto-label and Train.
//!
//! This file holds the shared page and the Jobs tab ([`JobsTab`]: the history of the queue's jobs,
//! [`super::history`], one row per job). The parts, whose stages are pure, one per card:
//! - [`import_autolabel`]: the Import and Auto-label tabs and their large-download confirmations;
//! - [`train_tab`](mod@train_tab): the Train tab (family / size grid, dataset list, form defaults);
//! - [`models_tab`](mod@models_tab): the Models tab (current default, finished runs in
//!   comparable groups);
//! - [`compare`]: the Models tab's Comparison cards;
//! - [`env`]: the environment line and GPU choices of Import, Auto-label and Train;
//! - [`run_row`](mod@run_row): the row of a training run, and a run's files and warnings.

use super::history::{History, HistoryFilter, HistoryKind, LastLine, history, last_line_with};
use super::{runs, tasks};
use crate::server::AppState;
use crate::server::page::Page;
use crate::server::train::{AUTOLABEL, IMPORT, JOBS, MODELS, TRAIN, tab_title};
use crate::training::capability::Capability;
use crate::training::ledger::Offers;
use crate::training::retry::sizes::PageSizes;
use crate::training::service::RunRecord;
use crate::training::task::TaskKind;
use askama::Template;
use import_autolabel::{AutolabelTab, ImportTab, autolabel_tab, import_tab};
use models_tab::{ModelsTab, models_tab};
use train_tab::{TrainTab, train_tab};

mod compare;
mod env;
mod import_autolabel;
mod models_tab;
mod run_row;
mod train_tab;

pub(super) use compare::group_comparison;
#[cfg(test)]
pub(super) use compare::{compare_cards, compare_groups};
#[cfg(test)]
pub(super) use models_tab::{bench_text, compare_href, merges_text};
pub(super) use run_row::{RunRow, run_row};
pub(super) use train_tab::SCENE_CHOICES;
#[cfg(test)]
pub(super) use train_tab::latency_parts;

/// What every tab of the page shows (`train/training.html`, which each tab's template extends):
/// the tab strip, the message line and, on Import, Auto-label and Train, the line of the tab's
/// jobs. Rendered alone it answers a job action of a tab without a page of its own here (the
/// Refine tab's, read by its fetch).
#[derive(Template)]
#[template(path = "train/training.html")]
pub(in crate::server) struct TrainPage {
    page: Page,
    /// The tab of the Train area this renders ([`crate::server::train::TABS`]).
    tab: &'static str,
    tab_title: &'static str,
    message: Option<String>,
    error: Option<String>,
    /// "Last import: ..." / "Training run running: ..." ([`last_line`]), on Import, Auto-label
    /// and Train; the Jobs tab holds the jobs themselves.
    last: Option<LastLine>,
    /// Why the training folder is not available ([`crate::training::folder_problem`]): what is in it is
    /// then not known, which is not "nothing yet".
    training_missing: Option<String>,
    /// A run or task is queued or running (the training folder cannot change).
    jobs_busy: bool,
    /// The Jobs or Models tab with a run that may have charts: the training charts' scripts load.
    charts: bool,
}

/// The Jobs tab (`train/jobs.html`): the live list of every job still working (drawn by
/// `train-area.js`) and the history of the queue's jobs ([`history`]).
#[derive(Template)]
#[template(path = "train/jobs.html")]
pub(in crate::server) struct JobsTab {
    shared: TrainPage,
    history: History,
}

/// `p` as shown on a page with one separator: a configured `D:/x/training` joined with `exports`
/// would read `D:/x/training\exports` on Windows.
fn one_separator(p: &std::path::Path) -> String {
    let s = p.display().to_string();
    if cfg!(windows) {
        s.replace('/', "\\")
    } else {
        s
    }
}

/// A tab's template reads the shared fields (`base.html`, `train/training.html`,
/// `train/jobs.html`) as its own.
macro_rules! shows_page {
    ($($tab:ty),*) => {$(
        impl std::ops::Deref for $tab {
            type Target = TrainPage;
            fn deref(&self) -> &TrainPage {
                &self.shared
            }
        }
    )*};
}

shows_page!(ImportTab, AutolabelTab, TrainTab, ModelsTab, JobsTab);

/// The page of `tab` with `r`'s message (`Ok`) or error (`Err`), in the caller's words: the end of
/// a form action that answers with the page either way.
pub(in crate::server) fn flash(
    state: &AppState,
    tab: &'static str,
    r: Result<String, String>,
) -> axum::response::Response {
    flash_in(state, tab, HistoryFilter::default(), r)
}

/// [`flash`] with the Jobs tab's history under `filter` (a job action posts the filter it was
/// shown under, so its answer keeps it).
pub(in crate::server) fn flash_in(
    state: &AppState,
    tab: &'static str,
    filter: HistoryFilter,
    r: Result<String, String>,
) -> axum::response::Response {
    match r {
        Ok(m) => view_in(state, tab, filter, Some(m), None),
        Err(e) => view_in(state, tab, filter, None, Some(e)),
    }
}

/// The page of `tab` (any other tab: the message alone, [`TrainPage`]).
pub(in crate::server) fn view(
    state: &AppState,
    tab: &'static str,
    message: Option<String>,
    error: Option<String>,
) -> axum::response::Response {
    view_in(state, tab, HistoryFilter::default(), message, error)
}

/// [`view`] with the Jobs tab's history under `filter` (every other tab ignores it).
pub(in crate::server) fn view_in(
    state: &AppState,
    tab: &'static str,
    filter: HistoryFilter,
    message: Option<String>,
    error: Option<String>,
) -> axum::response::Response {
    crate::server::html(tab_view(
        state,
        tab,
        message,
        error,
        runs(state),
        filter,
        crate::training::capability_with_runs,
    ))
}

/// [`view`] of the run records `all` on `cap`, so the page does not depend on the machine the
/// tests run on.
#[cfg(test)]
pub(super) fn view_with(
    state: &AppState,
    tab: &'static str,
    message: Option<String>,
    error: Option<String>,
    all: Vec<RunRecord>,
    cap: Capability,
) -> askama::Result<String> {
    tab_view(
        state,
        tab,
        message,
        error,
        all,
        HistoryFilter::default(),
        move |_| cap,
    )
}

/// The shared part of the page, then only what `tab` shows; `cap` (what this machine can train,
/// from `all`'s measured memory peaks) is asked for only by the tabs that show it. `filter`: the
/// Jobs tab's history (`GET /train/jobs?kind=...`, a job action's posted filter); every other tab
/// ignores it.
pub(super) fn tab_view(
    state: &AppState,
    tab: &'static str,
    message: Option<String>,
    error: Option<String>,
    all: Vec<RunRecord>,
    filter: HistoryFilter,
    cap: impl FnOnce(&[RunRecord]) -> Capability,
) -> askama::Result<String> {
    let config = state.config_read().clone();
    let tasks = tasks(state);
    let missing = crate::training::folder_problem(&config);
    let page = shared_page(tab, message, error, &all, &tasks, missing);
    match tab {
        IMPORT => import_tab(page, &config, &cap(&all)).render(),
        AUTOLABEL => autolabel_tab(page, &config, &cap(&all)).render(),
        TRAIN => train_tab(state, page, &config, &cap(&all)).render(),
        MODELS => {
            let ranks = crate::server::benchmark::model_ranks(state);
            let mut tab = models_tab(
                page,
                &config,
                &all,
                |m| ranks.contains_key(m),
                &PageSizes::for_page(),
            );
            tab.current = std::mem::take(&mut tab.current)
                .with_history(|m| super::super::history_runs(&state.config_path, m));
            tab.render()
        }
        JOBS => JobsTab {
            shared: page,
            history: history(
                &all,
                &tasks,
                filter,
                &Offers::of(&config),
                &PageSizes::for_page(),
            ),
        }
        .render(),
        _ => page.render(),
    }
}

/// What every tab shows of the run records `all` and the task records `tasks`; `training_missing`: why
/// the training folder is not available.
fn shared_page(
    tab: &'static str,
    message: Option<String>,
    error: Option<String>,
    all: &[RunRecord],
    tasks: &[crate::training::task::TaskRecord],
    training_missing: Option<String>,
) -> TrainPage {
    let last = match tab {
        IMPORT => Some(HistoryKind::Task(TaskKind::Import)),
        AUTOLABEL => Some(HistoryKind::Task(TaskKind::Autolabel)),
        TRAIN => Some(HistoryKind::Training),
        _ => None,
    };
    TrainPage {
        page: Page::new(tab),
        tab,
        tab_title: tab_title(tab),
        message,
        error,
        // Auto-label's line also follows a busy overlap check (Review starts it; nothing else
        // outside Jobs shows it).
        last: last.map(|k| {
            let also: &[HistoryKind] = if tab == AUTOLABEL {
                &[HistoryKind::Task(TaskKind::Overlaps)]
            } else {
                &[]
            };
            last_line_with(k, also, all, tasks)
        }),
        training_missing,
        jobs_busy: tasks.iter().any(|t| t.state.is_busy()) || all.iter().any(|r| r.state.is_busy()),
        // The history's runs and the Models tab's results ([`models_tab::result_items`]).
        charts: (tab == JOBS && !all.is_empty())
            || (tab == MODELS && all.iter().any(|r| r.output.is_some())),
    }
}

#[cfg(test)]
mod tests;
