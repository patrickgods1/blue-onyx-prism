//! One training run as a stage machine ([`run_training`]) over the model export's seams
//! ([`CommandRunner`] for processes, [`Fetcher`] for verified downloads) plus [`Hooks`] for what
//! the caller owns (adding the model to the config, the benchmark).
//!
//! Stages ([`TrainStage`]): setup (uv, Python, the training lock's packages, the Visual C++
//! runtime; shared code with the export, under its lock) -> self-check (`train_model.py
//! --self-check`: PyTorch imports and sees the GPU; skipped when nothing it checks changed since
//! the last one passed, [`super::self_check`]) -> weights (the pinned base weights, and the
//! public subset when asked) -> dataset (assembled in Rust, [`super::dataset`]; a cancel stops it
//! between frames and removes the half-written `<run>/data`) -> train (the
//! script trains and exports a static ONNX, checked against PyTorch with ONNX Runtime; progress
//! from its `@train` events) -> install (`<name>.onnx`, `.yaml` and `<name>.provenance.json`
//! in the models folder or the request's `install_dir`, [`TrainJob::install_dir`]) -> register
//! ([`Hooks::register`], the `add-model` code, with the installed path) -> benchmark
//! ([`Hooks::benchmark`] on the held-out `dir:` set; a failure there is reported but does not
//! undo the model). Cancellation kills the child's process tree (the runner's job). A stop for the
//! process's exit ([`run_training_or_exit`]) kills it the same way but is no cancel: the run is
//! interrupted and keeps its checkpoints.
//!
//! The installed model goes on the run's record at once ([`TrainReport::Installed`]): from then on
//! the run owns a file that blocks its name, however it ends. The checkpoints (`<run>/work`) go once
//! the model is registered, or when the run is cancelled before it installed. A failed or
//! interrupted run keeps them: training and export share one process, so a late failure would
//! otherwise cost the whole training. A failure (not an interruption) deletes only the scratch no
//! Retry export reads ([`FAILED_RUN_SCRATCH`]) once the trainer is gone. [`TrainJob::export_only`] exports such a run again
//! ([`super::retry`]): setup, self-check, then only the export and the stages after it. A run out
//! of memory restarts only while that costs little ([`keeps_checkpoints`]).
//!
//! A run holds the training lock (`tools/.train.lock`) and its own busy marker (`<run dir>.busy`,
//! [`crate::storage::busy`]) from the lock to its end, so another process sees that it trains
//! ([`super::service::run_in_use`]).
//!
//! # Parts
//!
//! - `types`: what a run is asked, reports and answers, and [`Hooks`];
//! - `stages`: the stages, one function each (the driver `stages` reads as the stage list), with
//!   the training itself in `stages/attempts`;
//! - `attempt`: the out-of-memory restart rule, the pure `next_attempt`;
//! - `finish`: the stages after the export (install, register, benchmark);
//! - `install`: the model files put into the install folder, never over a file that is there
//!   ([`in_the_way`]), and their [`Provenance`];
//! - `failure`: what a failed run leaves and says;
//! - `log`: the run's `train.log`.
//!
//! This file holds the ways to start a run and what each end of it removes or keeps, its limits, and
//! how its sources are read. Its imports serve the parts too.

use super::capability::Accelerator;
use super::dataset::{self, Prepared, SceneFilter};
use super::preflight;
use super::progress::{self, TrainEvent, TrainProgress};
use super::pyenv::{self, check};
use super::recipe::TrainRecipe;
use crate::benchmark::metrics::{ApBasis, ClassRecall};
use crate::model::ModelFamilyKind;
use crate::resources::catalog::{self, Platform, Resource, TrainFamily};
use crate::resources::export::train::{self as env, TrainLock, TrainPaths};
use crate::resources::export::{Cancelled, CommandRunner, Fetcher, Progress, Stage};
use crate::resources::manager;
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

mod attempt;
mod failure;
mod finish;
mod install;
mod log;
mod stages;
mod types;

pub use failure::{FAILED_RUN_SCRATCH, HostMemory, classify_train_failure};
pub use install::{
    BaseWeights, Provenance, in_the_way, install_folder_problem, not_in_config, provenance_path,
};
pub use log::{LOG_FILE, MAX_LOG_BYTES};
pub use types::{
    Baseline, BenchSummary, CameraSceneRecall, ExportRetry, Hooks, NoHooks, RecallCells,
    RunOutcome, SceneAp, SubsetScore, TrainError, TrainJob, TrainOutput, TrainReport, TrainRequest,
    TrainStage, Workers,
};

pub use super::oom::{host_out_of_memory_line, out_of_memory_line};

use failure::{
    TRAINING_TASK, explain_full_disk, keeps_checkpoints, kept_note, remove_failed_scratch,
};
use finish::Finish;
#[cfg(test)]
use install::{ClaimLeft, Files, claim, move_file, place, put_all, put_in_place};
use install::{install, make_install_folder};
use log::Log;
#[cfg(test)]
use log::cut_note;
use stages::stages;

/// The sources of a run: the review exports `datasets` (absolute), then the public subset
/// installed in `public` when given. The job and [`super::preview_plan`] read the same way.
pub fn read_sources(datasets: &[PathBuf], public: Option<&Path>) -> Result<Vec<dataset::Source>> {
    let mut sources = Vec::new();
    for d in datasets {
        sources.push(dataset::read_export(d).with_context(|| format!("reading {}", d.display()))?);
    }
    if let Some(dir) = public {
        let m = catalog::lila_night_manifest()
            .ok_or_else(|| anyhow!("the public subset's manifest does not parse"))?;
        sources.push(dataset::read_public_set(dir, m)?);
    }
    Ok(sources)
}

/// `base` (the config's assembly defaults, [`TrainJob::options`]) with the request's own choices:
/// scene filter, classes, renames, excluded mode, balance and the recipe's input size (the size
/// floor regions are judged at it, [`dataset::Options::imgsz`]).
pub fn request_options(base: &dataset::Options, request: &TrainRequest) -> dataset::Options {
    dataset::Options {
        scene: request.scene,
        classes: request.classes.clone(),
        rename: request.rename.clone(),
        excluded: request.excluded,
        balance: request.balance.clone(),
        imgsz: Some(request.recipe.imgsz),
        ..base.clone()
    }
}

/// The file whose presence asks the trainer to finish after the current epoch and export its
/// best one (`train_model.py --stop-file`; written by [`super::TrainingService::finish`]).
pub fn stop_file(run_dir: &Path) -> PathBuf {
    run_dir.join("work").join("stop-request")
}

/// Timeout of the self-check.
const SELF_CHECK_TIMEOUT: Duration = Duration::from_secs(15 * 60);
/// Restarts of a run that ran out of GPU memory, each at half the batch (down to 1); as many
/// again for running out of system memory, each with half the data loader workers (down to 0).
pub const OOM_RETRIES: u32 = 3;
/// Only an out-of-memory failure before this many finished epochs is retried (later, the batch
/// had fitted; restarting would throw away the epochs).
pub const OOM_RETRY_EPOCHS: usize = 3;
/// MPS allocator limits on macOS (ratios of the recommended working set; see
/// `scripts/train_model.py` `main`): an oversized batch fails in seconds instead of swapping.
/// The script sets the same values by `setdefault` for runs by hand (twin, checked by
/// `progress::tests::mps_watermarks_match_the_script`).
pub const MPS_WATERMARKS: [(&str, &str); 2] = [
    ("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0"),
    ("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.8"),
];

/// Longest export of an export-only run: minutes on a CPU, so this only catches a hang.
const EXPORT_ONLY_TIMEOUT: Duration = Duration::from_secs(2 * 3600);

/// Run every stage of `job` (see the module docs). A failure names the checkpoint left behind, if
/// any, or the model that was installed but not registered; a cancelled training takes its
/// checkpoints along, a cancelled retry keeps them (the failed run it came from is still there to
/// retry), and so does a run cancelled with a model not registered.
pub fn run_training(
    job: &TrainJob,
    runner: &dyn CommandRunner,
    fetcher: &dyn Fetcher,
    hooks: &dyn Hooks,
    report: &mut dyn FnMut(TrainReport<'_>),
    cancel: &AtomicBool,
) -> Result<RunOutcome, TrainError> {
    run_training_with(job, None, runner, fetcher, hooks, report, cancel, None)
}

/// [`run_training`] for the queue, which can stop for the process's exit: `exit` set together
/// with `cancel` kills the child tree like a cancel, but the run is interrupted, not given up. It
/// keeps its work folder (the checkpoints a Retry export makes the model from) and the self-check
/// marker, and fails with `cancelled: false` and an "interrupted" message, as a run the process
/// stopped under reads after a restart.
pub fn run_training_or_exit(
    job: &TrainJob,
    runner: &dyn CommandRunner,
    fetcher: &dyn Fetcher,
    hooks: &dyn Hooks,
    report: &mut dyn FnMut(TrainReport<'_>),
    cancel: &AtomicBool,
    exit: &AtomicBool,
) -> Result<RunOutcome, TrainError> {
    run_training_with(
        job,
        None,
        runner,
        fetcher,
        hooks,
        report,
        cancel,
        Some(exit),
    )
}

/// [`run_training`] for a task that holds the training lock already, across several training runs
/// and the GPU work between them (the dataset check's folds): the run uses `lock` instead of
/// taking the lock itself, which would fail against the task's own hold. `lock` must be the lock
/// of `job.paths` (an error otherwise).
pub fn run_training_holding(
    job: &TrainJob,
    lock: &TrainLock,
    runner: &dyn CommandRunner,
    fetcher: &dyn Fetcher,
    hooks: &dyn Hooks,
    report: &mut dyn FnMut(TrainReport<'_>),
    cancel: &AtomicBool,
) -> Result<RunOutcome, TrainError> {
    run_training_with(
        job,
        Some(lock),
        runner,
        fetcher,
        hooks,
        report,
        cancel,
        None,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "the run's seams and its two stop flags, passed straight through"
)]
fn run_training_with(
    job: &TrainJob,
    held: Option<&TrainLock>,
    runner: &dyn CommandRunner,
    fetcher: &dyn Fetcher,
    hooks: &dyn Hooks,
    report: &mut dyn FnMut(TrainReport<'_>),
    cancel: &AtomicBool,
    exit: Option<&AtomicBool>,
) -> Result<RunOutcome, TrainError> {
    let mut stage = None;
    let mut unregistered = None;
    let mut watch = |p: TrainReport<'_>| {
        match &p {
            TrainReport::Installed(o) => unregistered = Some(not_in_config(o)),
            TrainReport::Registered(_) => unregistered = None,
            _ => {}
        }
        report(p);
    };
    let r = stages(
        job, held, runner, fetcher, hooks, &mut watch, cancel, &mut stage,
    );
    r.map_err(|e| {
        // Stopped for the process's exit: neither a failure of the run nor the user's cancel.
        let exiting = exit.is_some_and(|x| x.load(Ordering::SeqCst));
        let cancelled =
            !exiting && (e.downcast_ref::<Cancelled>().is_some() || cancel.load(Ordering::Relaxed));
        let work = super::retry::work_dir(&job.run_dir);
        // A training process that failed: the next run runs the self-check again, whether this
        // one skipped it or not ([`super::self_check`]).
        if !cancelled && !exiting && stage == Some(TrainStage::Train) {
            super::self_check::forget(
                &super::self_check::marker_path(&job.paths),
                &super::self_check::key(
                    job.request.recipe.family.trainer().as_str(),
                    &job.accelerator.device_arg(),
                ),
            );
        }
        if cancelled && !job.keep_work && job.export_only.is_none() && unregistered.is_none() {
            let _ = manager::remove_any(&work);
        }
        // Cancelled while the dataset was written: the half-written `<run>/data` serves nothing
        // (no trainer read it, no later run links from it: its prepared-files record is written
        // last). Only the run's own folder; the exports it was read from are never touched.
        if cancelled && job.export_only.is_none() && stage == Some(TrainStage::Dataset) {
            let data = job.run_dir.join("data");
            if let Err(e) = manager::remove_any(&data) {
                tracing::warn!(
                    run = %job.id,
                    "could not remove the cancelled run's half-written dataset {} ({e:#}); \
                     another program may hold a file in it. The run's Remove on the Jobs tab \
                     deletes it, or delete it by hand",
                    data.display()
                );
            }
        }
        // A failure: the runner has reaped the trainer, so nothing writes `work` any more. What
        // a Retry export never reads goes; the checkpoints and the trainer's logs stay. Not on
        // the way out of the process (a stop must not wait on deleting GBs).
        if !cancelled && !exiting && !job.keep_work && job.export_only.is_none() {
            remove_failed_scratch(&job.id, &work);
        }
        TrainError {
            stage,
            message: match &unregistered {
                _ if exiting => {
                    format!("interrupted: the service stopped{}", kept_note(job, &work))
                }
                _ if cancelled => "cancelled".into(),
                Some(note) => format!("{e:#}. {note}"),
                // Refused as not its own: nothing to offer.
                None if e.downcast_ref::<super::ledger::Changed>().is_some() => format!("{e:#}"),
                None => format!("{e:#}{}", kept_note(job, &work)),
            },
            cancelled,
            interrupted: exiting,
        }
    })
}

/// Report `stage` and remember it as the one a failure happens in.
fn enter(
    current: &mut Option<TrainStage>,
    report: &mut dyn FnMut(TrainReport<'_>),
    stage: TrainStage,
    percent: u8,
    detail: &str,
) {
    *current = Some(stage);
    report(TrainReport::Stage {
        stage,
        percent,
        detail,
    });
}

#[cfg(test)]
mod tests;
