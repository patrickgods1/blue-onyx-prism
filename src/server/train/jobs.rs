//! The live list at the top of the Jobs tab (`GET /v1/train/jobs`, drawn by
//! `assets/train-area.js`; the tab's page and its history are `runs::history`): every job a person
//! started that is still working, in one list, with its step, percent, time left and a link to
//! where it lives:
//!
//! - the training queue: imports, auto-label runs, overlap checks and training runs (their rows in
//!   the Jobs tab's history, `/train/jobs#job-<id>`) and dataset checks (the Refine tab's card,
//!   `/train/refine#job-<id>`, which follows the check by that link);
//! - side jobs beside it ([`crate::server::side_jobs`]): dataset exports and X-AnyLabeling imports of the
//!   Dataset tab (`side-<n>`);
//! - a benchmark run (`/benchmark/run`, id `benchmark`), from the benchmark runner's progress;
//! - model exports, queued or running (the Config page's exported models, id
//!   `model-export-<resource>`), from the exporter's state.
//!
//! The ids never collide: queue ids are times, the others carry their prefix. Everything is read
//! from memory (the queue's records, the side jobs, the benchmark runner, the exporter), no disk,
//! so the page can ask every few seconds.
//!
//! The estimates say what they cover. Training comes from its epochs and is a range, from the
//! early stop if nothing improves any more to the epoch cap, and leaves out the export and the
//! benchmark after it. Any other step extrapolates that step's own percent
//! ([`crate::training::eta`]), and the steps after it are unknown, so a step that is not the job's
//! last says "in this step".

use crate::benchmark::service::Running as BenchRunning;
use crate::resources::export::{ExportState, ExportStatus};
use crate::server::form::Params;
use crate::server::side_jobs::SideView;
use crate::server::train::{JOBS, REFINE, tab_title};
use crate::server::{AppState, blocking, train::runs};
use crate::text::capitalized;
use crate::training::estimate::{format_duration, to_u64};
use crate::training::eta::JobTiming;
use crate::training::job::TrainStage;
use crate::training::progress::TrainProgress;
use crate::training::service::{RunRecord, RunState};
use crate::training::task::{TaskKind, TaskRecord};
use axum::Json;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use std::sync::Arc;
use std::time::Instant;

/// Under this an estimate is "under a minute" and a range's two ends read as one.
const SAME_ESTIMATE_S: f64 = 60.0;

/// The time line of a queued job.
const WAITING: &str = "waiting for its turn";

/// A job of the list: on the queue or beside it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(in crate::server) struct JobLine {
    pub(in crate::server) id: String,
    /// "Training", "Import", "Dataset export", "Benchmark", ...
    pub(in crate::server) kind: &'static str,
    /// The run's model name, the task's title, the export's formats and folder, ...
    pub(in crate::server) title: String,
    pub(in crate::server) paused: bool,
    /// Waiting for its turn: nothing to measure yet.
    pub(in crate::server) queued: bool,
    /// `Step 5 of 8`; empty before the first step.
    pub(in crate::server) step: String,
    /// The step's name, capitalised: `Labelling`.
    pub(in crate::server) phase: String,
    /// The step's own short line: `312 of 900 frames`, `Epoch 12 of 50`.
    pub(in crate::server) detail: String,
    /// Of the whole job.
    pub(in crate::server) percent: u8,
    /// `about 12 min left in this step`, `running for 3 min` until it can tell.
    pub(in crate::server) time: String,
    /// The tab's (or page's) title, for the link.
    pub(in crate::server) tab: &'static str,
    /// The job's row in the Jobs tab's history (a dataset check: its Refine card), or the card or
    /// page that shows it.
    pub(in crate::server) link: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub(in crate::server) struct Jobs {
    pub(in crate::server) active: Vec<JobLine>,
    pub(in crate::server) queued: Vec<JobLine>,
}

/// What the training stage has left, `least` to `most` seconds.
fn training_time(least: f64, most: f64) -> String {
    if most < SAME_ESTIMATE_S {
        "under a minute of training left".to_string()
    } else if most - least < SAME_ESTIMATE_S.max(most * 0.1) {
        format!("about {} of training left", format_duration(most))
    } else if least < SAME_ESTIMATE_S {
        format!("up to {} of training left", format_duration(most))
    } else {
        format!(
            "{} to {} of training left",
            format_duration(least),
            format_duration(most)
        )
    }
}

/// The time column of a job; `timing` is None when the clock has not started.
fn time_text(
    paused: bool,
    last_step: bool,
    timing: Option<JobTiming>,
    training: Option<&TrainProgress>,
) -> String {
    let Some(t) = timing else {
        return "starting".to_string();
    };
    let ran = format_duration(t.elapsed_s);
    if paused {
        return format!("paused after {ran}");
    }
    let estimate = match training {
        Some(p) => p
            .time_left(t.paused_s)
            .map(|(least, most)| training_time(least, most)),
        None => t.step_left_s.map(|s| {
            let scope = if last_step { "" } else { " in this step" };
            if s < SAME_ESTIMATE_S {
                format!("under a minute left{scope}")
            } else {
                format!("about {} left{scope}", format_duration(s))
            }
        }),
    };
    estimate.unwrap_or_else(|| format!("running for {ran}"))
}

fn step_text(step: usize, steps: usize) -> String {
    if step == 0 || steps == 0 {
        String::new()
    } else {
        format!("Step {step} of {steps}")
    }
}

/// Where a queue job lives: its row in the Jobs tab's history, except a dataset check, whose
/// Refine card follows it by this link (`assets/train-refine.js`). (tab, link).
fn row_of(kind: Option<TaskKind>, id: &str) -> (&'static str, String) {
    let tab = if kind == Some(TaskKind::Refine) {
        REFINE
    } else {
        JOBS
    };
    (tab_title(tab), format!("/train/{tab}#job-{id}"))
}

fn run_line(r: &RunRecord, timing: Option<JobTiming>) -> JobLine {
    // In the training stage only the epochs tell; its percent jumps at the export.
    let training =
        (r.stage == Some(TrainStage::Train)).then(|| r.progress.clone().unwrap_or_default());
    let (tab, link) = row_of(None, &r.id);
    JobLine {
        id: r.id.clone(),
        kind: "Training",
        title: r.name.clone(),
        paused: r.state == RunState::Paused,
        queued: r.state == RunState::Queued,
        step: step_text(r.step, r.steps),
        phase: r.stage.map_or_else(String::new, |s| capitalized(s.label())),
        detail: training
            .as_ref()
            .and_then(TrainProgress::brief)
            .map_or_else(|| r.detail.clone(), |b| capitalized(&b)),
        percent: r.percent,
        time: if r.state == RunState::Queued {
            WAITING.to_string()
        } else {
            time_text(
                r.state == RunState::Paused,
                r.step >= r.steps,
                timing,
                training.as_ref(),
            )
        },
        tab,
        link,
    }
}

fn task_line(t: &TaskRecord, timing: Option<JobTiming>, tasks: &[TaskRecord]) -> JobLine {
    let (tab, link) = row_of(Some(t.kind), &t.id);
    JobLine {
        id: t.id.clone(),
        kind: t.kind.label(),
        title: t.title.clone(),
        paused: t.state == RunState::Paused,
        queued: t.state == RunState::Queued,
        step: step_text(t.step, t.steps),
        phase: t.stage.as_deref().map_or_else(String::new, capitalized),
        detail: t.detail.clone(),
        percent: t.percent,
        time: if t.state == RunState::Queued {
            match &t.after {
                Some(a) => {
                    let dep = tasks.iter().find(|d| d.id == *a);
                    format!("starts after {}", dep.map_or(a, |d| &d.title))
                }
                None => WAITING.to_string(),
            }
        } else {
            time_text(t.state == RunState::Paused, t.step >= t.steps, timing, None)
        },
        tab,
        link,
    }
}

/// What works beside the queue, read at `now` ([`beside`]).
#[derive(Debug, Clone)]
pub(in crate::server) struct Beside {
    pub(in crate::server) side: Vec<SideView>,
    pub(in crate::server) benchmark: Option<BenchRunning>,
    /// The exporter's busy (queued or running) exports.
    pub(in crate::server) exports: Vec<ExportStatus>,
    pub(in crate::server) now: Instant,
}

impl Default for Beside {
    fn default() -> Self {
        Self {
            side: Vec::new(),
            benchmark: None,
            exports: Vec::new(),
            now: Instant::now(),
        }
    }
}

/// What works beside the queue now: memory only, one short lock each.
pub(in crate::server) fn beside(state: &AppState) -> Beside {
    let now = Instant::now();
    let exports = state
        .resources
        .as_ref()
        .and_then(|c| c.provisioner.exporter())
        .map(|e| e.statuses())
        .unwrap_or_default();
    Beside {
        side: state.side_jobs.views(now),
        benchmark: state.benchmark.running(),
        exports: exports.into_iter().filter(|s| s.state.is_busy()).collect(),
        now,
    }
}

/// A clock that only says how long a job ran, and its estimate of the rest when it has one.
fn plain_timing(elapsed_s: f64, left_s: Option<f64>) -> JobTiming {
    JobTiming {
        elapsed_s,
        paused_s: 0.0,
        step_left_s: left_s,
    }
}

/// Seconds from `since` to `now`.
fn seconds(since: Instant, now: Instant) -> f64 {
    now.saturating_duration_since(since).as_secs_f64()
}

fn side_line(v: &SideView) -> JobLine {
    let r = v.report.as_ref();
    JobLine {
        id: v.id.clone(),
        kind: v.kind.label(),
        title: v.title.clone(),
        paused: false,
        queued: false,
        // A job of one step has no "Step 1 of 1".
        step: r
            .filter(|r| r.steps > 1)
            .map_or_else(String::new, |r| step_text(r.step, r.steps)),
        phase: r.map_or_else(String::new, |r| capitalized(r.stage)),
        detail: r.map_or_else(String::new, |r| r.detail.clone()),
        percent: r.map_or(0, |r| r.percent),
        time: time_text(
            false,
            r.is_none_or(|r| r.step >= r.steps),
            r.map(|_| v.timing),
            None,
        ),
        tab: tab_title(v.kind.tab()),
        link: format!("/train/{}#{}", v.kind.tab(), v.kind.anchor()),
    }
}

/// Models a benchmark line names before "and N more".
const BENCH_TITLE_MODELS: usize = 3;

/// The benchmark run's title: its models.
fn bench_title(models: &[String]) -> String {
    match models.len() {
        0 => "The enabled models".to_string(),
        n if n <= BENCH_TITLE_MODELS => models.join(", "),
        n => format!(
            "{} and {} more",
            models
                .iter()
                .take(BENCH_TITLE_MODELS)
                .cloned()
                .collect::<Vec<_>>()
                .join(", "),
            n - BENCH_TITLE_MODELS
        ),
    }
}

/// The running benchmark, from the runner's own progress (`GET /v1/benchmark`).
fn bench_line(b: &BenchRunning, now: Instant) -> JobLine {
    let p = b.progress.as_ref();
    let phase = match p.map(|p| p.stage.as_str()) {
        None => String::new(),
        Some("download") => "Downloading image sets".to_string(),
        Some("pseudo-gt") => "Reference labels".to_string(),
        Some("benchmark") => "Measuring".to_string(),
        Some(other) => capitalized(other),
    };
    let step = p
        .filter(|p| p.stage == "benchmark" && p.runs_total > 0)
        .map_or_else(String::new, |p| {
            let run = (p.runs_done + 1).min(p.runs_total);
            format!("Run {run} of {}", p.runs_total)
        });
    let detail = p.map_or_else(String::new, |p| {
        if !p.text.is_empty() {
            capitalized(&p.text)
        } else if p.model.is_empty() {
            String::new()
        } else if p.total > 0 {
            format!(
                "{} on {}: {} {} of {}",
                p.model, p.device, p.phase, p.done, p.total
            )
        } else {
            format!("{} on {}: {}", p.model, p.device, p.phase)
        }
    });
    let timing = b
        .started
        .filter(|_| p.is_some())
        .map(|s| plain_timing(seconds(s, now), p.and_then(|p| p.eta_secs)));
    JobLine {
        id: "benchmark".to_string(),
        kind: "Benchmark",
        title: bench_title(&b.models),
        paused: false,
        queued: false,
        step,
        phase,
        detail,
        percent: p.map_or(0, |p| {
            u8::try_from(to_u64(p.percent.min(100.0))).unwrap_or(100)
        }),
        // The runner's estimate covers the whole run.
        time: time_text(false, true, timing, None),
        tab: "Benchmark",
        link: "/benchmark/run".to_string(),
    }
}

/// A model export of the exporter that is queued or running (None for any other state).
fn export_line(s: &ExportStatus, now: Instant) -> Option<JobLine> {
    let base = |queued: bool| JobLine {
        id: format!("model-export-{}", s.id),
        kind: "Model export",
        title: s.title.to_string(),
        paused: false,
        queued,
        step: String::new(),
        phase: String::new(),
        detail: String::new(),
        percent: 0,
        time: WAITING.to_string(),
        tab: "Resources",
        link: "/config#res-models-export".to_string(),
    };
    match &s.state {
        ExportState::Queued => Some(base(true)),
        ExportState::Running {
            stage,
            step,
            steps,
            percent,
            detail,
        } => Some(JobLine {
            step: step_text(*step, *steps),
            phase: capitalized(stage.label()),
            detail: detail.clone(),
            percent: *percent,
            time: time_text(
                false,
                step >= steps,
                s.started.map(|t| plain_timing(seconds(t, now), None)),
                None,
            ),
            ..base(false)
        }),
        _ => None,
    }
}

/// Every job of `runs` and `tasks` on the queue (`timing` is the queue's clock) and what works
/// `beside` it: queue jobs first, then side jobs, the benchmark and model exports.
pub(in crate::server) fn view(
    runs: &[RunRecord],
    tasks: &[TaskRecord],
    timing: &dyn Fn(&str) -> Option<JobTiming>,
    beside: &Beside,
) -> Jobs {
    let lines = |keep: &dyn Fn(RunState) -> bool| -> Vec<JobLine> {
        runs.iter()
            .filter(|r| keep(r.state))
            .map(|r| run_line(r, timing(&r.id)))
            .chain(
                tasks
                    .iter()
                    .filter(|t| keep(t.state))
                    .map(|t| task_line(t, timing(&t.id), tasks)),
            )
            .collect()
    };
    let exports = beside
        .exports
        .iter()
        .filter_map(|s| export_line(s, beside.now));
    let (queued_exports, running_exports): (Vec<JobLine>, Vec<JobLine>) =
        exports.partition(|l| l.queued);
    let mut active = lines(&RunState::is_active);
    active.extend(beside.side.iter().map(side_line));
    active.extend(beside.benchmark.iter().map(|b| bench_line(b, beside.now)));
    active.extend(running_exports);
    let mut queued = lines(&|s| s == RunState::Queued);
    queued.extend(queued_exports);
    Jobs { active, queued }
}

/// Query of `GET /v1/train/jobs`: `task=<id>` adds that task's record (`task`, null when there
/// is none), `tasks=busy` the records of every queued, running or paused task (`tasks`), both
/// without `log` and `result` ([`task_brief`]). For a page that follows one job (Review) without
/// the runs and histories of `GET /v1/train`.
#[derive(Debug, Default, serde::Deserialize)]
pub(in crate::server) struct JobsQuery {
    #[serde(default)]
    task: Option<String>,
    #[serde(default)]
    tasks: Option<String>,
}

/// A task's record as the Jobs answer carries it: what a follower shows (state, stage, step,
/// percent, detail, summary, error), not its log or result.
fn task_brief(t: &TaskRecord) -> serde_json::Value {
    let mut v = serde_json::to_value(t).unwrap_or(serde_json::Value::Null);
    if let Some(o) = v.as_object_mut() {
        o.remove("log");
        o.remove("result");
    }
    v
}

/// The answer of `GET /v1/train/jobs` for `q`: `jobs` ([`view`]), and the task records `q` asks
/// for.
fn answer(
    runs: &[RunRecord],
    tasks: &[TaskRecord],
    timing: &dyn Fn(&str) -> Option<JobTiming>,
    beside: &Beside,
    q: &JobsQuery,
) -> serde_json::Value {
    let mut v = serde_json::Map::new();
    v.insert("success".into(), true.into());
    v.insert(
        "jobs".into(),
        serde_json::to_value(view(runs, tasks, timing, beside)).unwrap_or_default(),
    );
    if let Some(id) = q.task.as_deref() {
        let t = tasks.iter().find(|t| t.id == id);
        v.insert("task".into(), t.map_or(serde_json::Value::Null, task_brief));
    }
    if q.tasks.as_deref() == Some("busy") {
        let busy = tasks.iter().filter(|t| t.state.is_busy()).map(task_brief);
        v.insert("tasks".into(), busy.collect());
    }
    serde_json::Value::Object(v)
}

/// `GET /v1/train/jobs` (`?task=<id>`, `?tasks=busy`: [`JobsQuery`]). Off the async workers: the
/// queue's records are cloned under its locks and, without a started queue, `runs.json` and
/// `tasks.json` are read; what works beside the queue is read from memory ([`beside`]); the
/// answer is serialized there too.
pub(in crate::server) async fn jobs(
    State(state): State<Arc<AppState>>,
    Params(q): Params<JobsQuery>,
) -> Response {
    blocking(move || {
        let v = answer(
            &runs::records(&state),
            &runs::tasks(&state),
            &runs::job_timing,
            &beside(&state),
            &q,
        );
        Json(v).into_response()
    })
    .await
}

#[cfg(test)]
mod tests;
