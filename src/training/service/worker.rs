//! The queue's thread ([`worker_loop`]): it takes the jobs in their order, makes one the current job
//! ([`claim`]), runs it ([`run_job`], [`run_task`]) and records how it ended, a panic included.

use super::records::{
    DatasetCounts, RunState, detail_text, group_data_dirs, interrupt, now, progress_save_due,
    trim_finished_log,
};
use super::settle::{record_end, record_start};
use super::{CHILD_LOG_TARGET, Current, Inner, history};
use crate::panic::payload_message;
use crate::resources::export::PausableRunner;
use crate::storage::busy;
use crate::sync::LockExt;
use crate::training::job::{TrainError, TrainJob, TrainReport, TrainStage};
use crate::training::task::{self, Task, TaskContext, TaskReport};
use crossbeam_channel::Receiver;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// What a job that panicked tells the user (the panic itself is in the log).
fn internal_error(panic: &str, run: bool) -> String {
    let next = if run {
        "use Retry export if the row offers it, else queue the run again"
    } else {
        "start the job again"
    };
    format!(
        "internal error: {panic}. Its files are kept. Please report this with the bug-report \
         zip (blue-onyx-prism diagnostics), then {next}"
    )
}

/// Clears the queue's `current` job (and the live epochs) when dropped: on the normal path, and
/// while a panic unwinds out of the job.
struct ClearCurrent<'a>(&'a Inner);

/// A job the queue claimed ([`claim`]): its cancel and pause flags, and the guard that clears
/// [`Inner::current`] when dropped.
struct Claim<'a> {
    cancel: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
    clear: ClearCurrent<'a>,
}

impl Claim<'_> {
    /// The queue's runner, suspended while the job is paused.
    fn runner(&self) -> PausableRunner<'_> {
        PausableRunner {
            inner: self.clear.0.runner.as_ref(),
            pause: &self.pause,
        }
    }
}

/// Make `id` the queue's current job (fresh cancel and pause flags), then flip its record
/// Queued -> Running through `start`, which hands the flip the record's state under its list's
/// lock (`|flip| inner.update(id, |r| flip(&mut r.state))`): a cancel that marked it Cancelled
/// after the caller's `cancelled` check wins, else Running would overwrite it and the cancel be
/// lost. None when the record was no longer queued: `current` is cleared and `id` taken out of
/// `cancelled`, nothing saved. The caller saves the Running state.
fn claim<'a>(
    inner: &'a Inner,
    id: &str,
    start: impl FnOnce(&mut dyn FnMut(&mut RunState)),
) -> Option<Claim<'a>> {
    let cur = Current::new(id);
    let (cancel, pause) = (cur.cancel.clone(), cur.pause.clone());
    *inner.current.lock_recover() = Some(cur);
    let clear = ClearCurrent(inner);
    let mut started = false;
    start(&mut |state| {
        if *state == RunState::Queued {
            *state = RunState::Running;
            started = true;
        }
    });
    if !started {
        drop(clear);
        inner.cancelled.lock_recover().remove(id);
        return None;
    }
    Some(Claim {
        cancel,
        pause,
        clear,
    })
}

impl Drop for ClearCurrent<'_> {
    fn drop(&mut self) {
        *self.0.current.lock_recover() = None;
        // Readers go to the file from now on (or to the record, which holds the epochs itself
        // when the file could not be written).
        self.0.set_live("", None);
    }
}

pub(super) enum Msg {
    Job(Box<TrainJob>),
    Task(Box<dyn Task>),
    Stop,
}

pub(super) fn worker_loop(inner: &Inner, rx: &Receiver<Msg>) {
    while let Ok(msg) = rx.recv() {
        if inner.stop.load(Ordering::SeqCst) {
            return;
        }
        let (id, is_task, finished) = match &msg {
            Msg::Stop => return,
            Msg::Job(j) => (j.id.clone(), false, "training run finished"),
            Msg::Task(t) => (t.id().to_string(), true, finished_reason(t.kind())),
        };
        // Asked again at its turn: the drive can go while a job waits, and the job would make the
        // folder in its place.
        if let Some(why) = inner.store_problem() {
            tracing::warn!(job = %id, "the job was not started: {why}");
            inner.cancelled.lock_recover().remove(&id);
            fail_busy(inner, &id, is_task, format!("Not started: {why}"));
            continue;
        }
        // A panic anywhere in a job ends that job, never the queue.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match msg {
            Msg::Job(j) => run_job(inner, *j),
            Msg::Task(t) => {
                if !inner.cancelled.lock_recover().remove(t.id()) {
                    run_task(inner, t.as_ref());
                }
            }
            Msg::Stop => {}
        }));
        if let Err(p) = outcome {
            contain_panic(inner, &id, is_task, payload_message(p.as_ref()));
        }
        // The job and what it held are dropped: give the freed heap back (audit 2026-11, phase
        // 5; coalesced, off this thread).
        crate::backend::memory::trim_soon(finished);
        if inner.stop.load(Ordering::SeqCst) {
            return;
        }
    }
}

/// The trim reason ([`crate::backend::memory::trim_soon`]) of a finished task of `kind`.
fn finished_reason(kind: task::TaskKind) -> &'static str {
    match kind {
        task::TaskKind::Import => "import finished",
        task::TaskKind::Autolabel => "auto-label finished",
        task::TaskKind::Overlaps => "overlaps finished",
        task::TaskKind::Refine => "refine check finished",
    }
}

/// A job's panic that got past its own catch: its record, still busy, fails.
fn contain_panic(inner: &Inner, id: &str, is_task: bool, panic: &str) {
    tracing::error!(job = %id, "the training queue caught a panic ({panic}); the job failed and the queue goes on");
    fail_busy(inner, id, is_task, internal_error(panic, !is_task));
}

/// End a job that is still queued or running as failed with `error`.
fn fail_busy(inner: &Inner, id: &str, is_task: bool, error: String) {
    if is_task {
        inner.update_persist_task(id, |r| {
            if r.state.is_busy() {
                r.state = RunState::Failed;
                r.error = Some(error);
                r.finished = Some(now());
            }
        });
    } else {
        inner.update_persist(id, |r| {
            if r.state.is_busy() {
                r.state = RunState::Failed;
                r.error = Some(error);
                r.retrying = false;
                r.finished = Some(now());
            }
        });
    }
}

/// Run one training run on the queue's thread (see [`worker_loop`]).
fn run_job(inner: &Inner, mut job: TrainJob) {
    if inner.cancelled.lock_recover().remove(&job.id) {
        return;
    }
    let id = job.id.clone();
    // Queued -> Running under the runs lock.
    let Some(claimed) = claim(inner, &id, |flip| inner.update(&id, |r| flip(&mut r.state))) else {
        return;
    };
    // Before anything of the run is on disk, and before `runs.json` says it runs.
    let recorded = record_start(inner, &job);
    inner.persist();
    job.reuse_from = group_data_dirs(&inner.runs.lock_recover(), &job);
    inner.start_clock(&id);
    // What an automatic worker count learns from: the runs that recorded their resources.
    if job.workers == super::super::job::Workers::Auto && job.past_runs.is_empty() {
        job.past_runs = inner
            .runs
            .lock_recover()
            .iter()
            .filter(|r| r.resources.is_some() && r.id != id)
            .cloned()
            .collect();
    }
    tracing::info!(run = %id, model = %job.name, "training started: {} on {}", job.request.recipe.label(), job.accelerator.describe());
    let started = Instant::now();
    let mut last_stage = None;
    let mut last_save = Instant::now();
    // An export retry trains nothing: it never touches the history its run already has.
    let mut epochs = job
        .export_only
        .is_none()
        .then(|| history::HistoryLog::new(&job.run_dir));
    let mut report = |p: TrainReport<'_>| match p {
        TrainReport::Stage {
            stage,
            percent,
            detail,
        } => {
            let new_stage = last_stage != Some(stage);
            if new_stage {
                tracing::info!(run = %id, "training stage {}/{}: {}", stage.number(), TrainStage::ALL.len(), stage.label());
                last_stage = Some(stage);
            }
            inner.on_clock(|c| c.report(Instant::now(), stage.number(), percent));
            inner.update(&id, |r| {
                r.stage = Some(stage);
                r.step = stage.number();
                r.percent = stage.overall(percent);
                r.detail = detail_text(detail);
            });
            if progress_save_due(new_stage, last_save.elapsed()) {
                inner.persist();
                last_save = Instant::now();
            }
        }
        TrainReport::Line(l) => {
            tracing::debug!(target: CHILD_LOG_TARGET, run = %id, "{l}");
            inner.push_run_log(&id, l);
        }
        TrainReport::Progress(tp) => {
            let stored = match epochs.as_mut() {
                Some(log) => {
                    if log.sync(tp) {
                        inner.set_live(&id, Some(Arc::new(tp.history.clone())));
                    }
                    log.stored(tp)
                }
                None => tp.clone(),
            };
            inner.update(&id, |r| r.progress = Some(stored));
        }
        TrainReport::Batch(b) => {
            tracing::warn!(run = %id, "out of GPU memory: retrying at batch {b}");
            inner.set_live(&id, None);
            inner.update_persist(&id, |r| {
                r.request.recipe.batch = b;
                r.progress = None;
            });
        }
        TrainReport::Prepared(p) => {
            // Its images may be links to an earlier run's, which then frees less.
            super::super::retry::sizes::forget();
            inner.update_persist(&id, |r| r.dataset = Some(DatasetCounts::of(p)));
        }
        TrainReport::Installed(o) => {
            inner.update_persist(&id, |r| r.output = Some(o.clone()));
        }
        TrainReport::Registered(m) => {
            inner.update_persist(&id, |r| r.registered = Some(m.to_string()));
        }
        TrainReport::Resources(x) => {
            inner.update_persist(&id, |r| r.resources = Some(x.clone()));
        }
    };
    let flag = Arc::clone(&claimed.cancel);
    let runner = claimed.runner();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        super::super::job::run_training_or_exit(
            &job,
            &runner,
            inner.fetcher.as_ref(),
            inner.hooks.as_ref(),
            &mut report,
            &flag,
            &inner.exiting,
        )
    }))
    .unwrap_or_else(|p| {
        let panic = payload_message(p.as_ref());
        tracing::error!(run = %id, "training panicked: {panic}");
        Err(TrainError {
            stage: inner.stage_of(&id),
            message: internal_error(panic, true),
            cancelled: false,
        })
    });
    // Now, not after the hash below: a run that failed before the stop keeps its own error.
    let interrupted = inner.exiting.load(Ordering::SeqCst);
    // The run ended here: a marker a panic left unlocked ([`busy`]) is a crash's no more.
    if let busy::State::Crashed(claim) = busy::probe(&job.run_dir) {
        claim.finish();
    }
    drop(claimed);
    if result.is_err() {
        // Links to an earlier run's images may have been made, or deleted with its dataset.
        super::super::retry::sizes::forget();
    }
    // Before `runs.json` says how it ended; the record stays Running meanwhile.
    if let Some(folder) = recorded {
        record_end(inner, &job, &folder, &result);
    }
    match result {
        Ok(out) => {
            tracing::info!(run = %id, model = %job.name, "training finished in {:.0} s: {}", started.elapsed().as_secs_f64(), out.output.onnx.display());
            inner.update_persist(&id, |r| {
                r.state = RunState::Done;
                r.percent = 100;
                r.output = Some(out.output);
                r.registered = Some(out.registered);
                r.benchmark = out.benchmark;
                r.benchmark_error = out.benchmark_error;
                r.baseline = out.baseline;
                r.error = None;
                r.retrying = false;
                r.finished = Some(now());
                trim_finished_log(r);
            });
        }
        // Stopped for the process's exit: interrupted, its files kept for a retry.
        Err(e) if interrupted => {
            tracing::warn!(run = %id, "training interrupted: the service is stopping ({})", e.message);
            inner.update_persist(&id, |r| {
                r.stage = e.stage.or(r.stage);
                interrupt(r);
                r.finished = Some(now());
            });
        }
        Err(TrainError {
            cancelled: true, ..
        }) => {
            tracing::warn!(run = %id, "training cancelled");
            inner.update_persist(&id, |r| {
                // A retry goes back to its failure, unless it got as far as installing: then
                // that failure is over.
                r.state = if r.retrying && r.output.is_none() {
                    RunState::Failed
                } else {
                    RunState::Cancelled
                };
                r.retrying = false;
                r.finished = Some(now());
                trim_finished_log(r);
            });
        }
        Err(e) => {
            tracing::warn!(run = %id, "training failed{}: {}", e.stage.map(|s| format!(" while {}", s.label())).unwrap_or_default(), e.message);
            inner.update_persist(&id, |r| {
                r.state = RunState::Failed;
                r.stage = e.stage;
                r.error = Some(e.message);
                r.retrying = false;
                r.finished = Some(now());
            });
        }
    }
}

/// Run one task on the queue's thread (see [`worker_loop`]).
fn run_task(inner: &Inner, t: &dyn Task) {
    let id = t.id().to_string();
    // A task that follows another runs only when that one allows it (a record removed since
    // does not stop it).
    if let Some(dep) = t.after() {
        let rec = inner
            .tasks
            .lock_recover()
            .iter()
            .find(|r| r.id == dep)
            .cloned();
        if let Some(why) = rec.and_then(|r| t.skip_reason(&r)) {
            tracing::info!(job = %id, "{} {why}", t.kind().as_str());
            inner.cancelled.lock_recover().remove(&id);
            inner.update_persist_task(&id, |r| {
                if r.state == RunState::Queued {
                    r.state = RunState::Cancelled;
                    r.summary = Some(why);
                    r.finished = Some(now());
                }
            });
            return;
        }
    }
    // Queued -> Running under the tasks lock, so a cancel just before the start is not lost.
    let Some(claimed) = claim(inner, &id, |flip| {
        inner.update_task(&id, |r| flip(&mut r.state));
    }) else {
        return;
    };
    inner.persist_tasks();
    inner.start_clock(&id);
    tracing::info!(job = %id, "{} started: {}", t.kind().as_str(), t.title());
    let started = Instant::now();
    let mut last_step = 0usize;
    let mut last_save = Instant::now();
    let mut report = |p: TaskReport<'_>| match p {
        TaskReport::Stage {
            stage,
            step,
            steps,
            percent,
            step_percent,
            detail,
        } => {
            let new_step = step != last_step;
            if new_step {
                tracing::info!(job = %id, "stage {step}/{steps}: {stage}");
                last_step = step;
            }
            inner.on_clock(|c| c.report(Instant::now(), step, step_percent));
            inner.update_task(&id, |r| {
                r.stage = Some(stage.to_string());
                r.step = step;
                r.steps = steps;
                r.percent = percent;
                r.detail = detail_text(detail);
            });
            if progress_save_due(new_step, last_save.elapsed()) {
                inner.persist_tasks();
                last_save = Instant::now();
            }
        }
        TaskReport::Line(l) => {
            tracing::debug!(target: CHILD_LOG_TARGET, job = %id, "{l}");
            inner.push_task_log(&id, l);
        }
    };
    let flag = Arc::clone(&claimed.cancel);
    let runner = claimed.runner();
    let ctx = TaskContext {
        runner: &runner,
        fetcher: inner.fetcher.as_ref(),
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        t.run(ctx, &mut report, &flag)
    }))
    .unwrap_or_else(|p| {
        let panic = payload_message(p.as_ref());
        tracing::error!(job = %id, "{} panicked: {panic}", t.kind().as_str());
        Err(anyhow::anyhow!(internal_error(panic, false)))
    });
    drop(claimed);
    match result {
        // Stopped for the process's exit: interrupted (what it kept, it keeps).
        Ok(out) if inner.exiting.load(Ordering::SeqCst) => {
            tracing::warn!(job = %id, "{} interrupted: the service is stopping ({})", t.kind().as_str(), out.summary);
            inner.update_persist_task(&id, |r| {
                task::interrupt(r);
                r.summary = Some(out.summary);
                r.result = Some(out.result);
                r.finished = Some(now());
            });
        }
        Err(e) if inner.exiting.load(Ordering::SeqCst) => {
            tracing::warn!(job = %id, "{} interrupted: the service is stopping ({e:#})", t.kind().as_str());
            inner.update_persist_task(&id, |r| {
                task::interrupt(r);
                r.finished = Some(now());
            });
        }
        // Cancelled, but the task stopped cleanly and kept what it had (its summary says what).
        Ok(out) if flag.load(Ordering::Relaxed) => {
            tracing::warn!(job = %id, "{} cancelled: {}", t.kind().as_str(), out.summary);
            inner.update_persist_task(&id, |r| {
                r.state = RunState::Cancelled;
                r.summary = Some(out.summary);
                r.result = Some(out.result);
                r.finished = Some(now());
            });
        }
        Ok(out) => {
            tracing::info!(job = %id, "{} finished in {:.0} s: {}", t.kind().as_str(), started.elapsed().as_secs_f64(), out.summary);
            inner.update_persist_task(&id, |r| {
                r.state = RunState::Done;
                r.percent = 100;
                r.summary = Some(out.summary);
                r.result = Some(out.result);
                r.finished = Some(now());
            });
        }
        Err(e)
            if e.downcast_ref::<crate::resources::export::Cancelled>()
                .is_some()
                || flag.load(Ordering::Relaxed) =>
        {
            tracing::warn!(job = %id, "{} cancelled", t.kind().as_str());
            inner.update_persist_task(&id, |r| {
                r.state = RunState::Cancelled;
                r.finished = Some(now());
            });
        }
        Err(e) => {
            tracing::warn!(job = %id, "{} failed: {e:#}", t.kind().as_str());
            inner.update_persist_task(&id, |r| {
                r.state = RunState::Failed;
                r.error = Some(format!("{e:#}"));
                r.finished = Some(now());
            });
        }
    }
}
