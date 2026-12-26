//! [`TrainingService`]: the queue of training runs. One thread runs one [`TrainJob`] at a time
//! ([`super::job::run_training`]), the rest wait; any run can be cancelled (a queued one is
//! dropped, a running one has its process tree killed). Every run's record ([`RunRecord`]: state,
//! stage, progress, log tail, dataset counts, the installed model, the benchmark) is kept in
//! memory and saved to `<training dir>/runs.json`, so the Train tab shows past runs after a
//! restart; a run that was queued or running when the process stopped is marked interrupted. A
//! damaged file is set aside, never written over ([`task::load_or_move_aside`]).
//! While idle the queue can move to another training folder ([`TrainingService::set_store`]).
//! Footage imports and auto-label runs ([`super::task::Task`]) go through the same queue and
//! thread (one GPU job at a time); their records are kept in `tasks.json`.
//!
//! One owner per folder. A queue writes its folder's files only while it holds the folder's
//! [`task::QueueLock`] (`.queue.lock`), from the moment that folder becomes its store until it
//! moves, stops or is dropped. A queue that finds the lock held by another process (the service
//! beside a `train` command) is a *guest* ([`TrainingService::foreign_owner`]): it shows that
//! folder's records as the files hold them, writes nothing and refuses every job and removal
//! until it gets the lock ([`TrainingService::refresh`]); the CLI refuses to run at all
//! ([`TrainingService::start_owner`]). Only the owner marks busy records interrupted when it opens
//! the folder (`open_records`), and a run's own busy marker (`<run dir>.busy`, held by
//! [`super::job`] for the whole run) tells a run another process still trains (left alone,
//! failed with [`STILL_RUNNING`]) from one a crash left. Readers ([`load_records`],
//! [`load_bare_records`]) never write, and show a busy record interrupted only when its owner is
//! provably gone. Remove with files and Retry export refuse a run whose marker is held
//! ([`run_in_use`]).
//!
//! A folder that is not there. A training folder on a drive that is not connected is not an empty one
//! ([`super::folder_problem_at`]). A queue that opens such a folder is *away*: it makes nothing, holds
//! no lock, has no records, writes nothing and refuses every job and removal, naming the folder, until
//! [`TrainingService::refresh`] finds the folder there. A queue whose folder goes later refuses them
//! too, fails a queued job whose turn comes meanwhile (`worker_loop`), and keeps its records in memory
//! until the folder is back.
//!
//! What a save replaces. The rule cannot see everything: an empty mount point looks like a new
//! folder, and the drive's own files are at the same path once it is mounted. So a save only ever
//! replaces what this queue read or wrote last ([`task::mark`]). Another file there is loaded first and
//! its records are added to the list (`Inner::merge_found`).
//!
//! What reaches the disk: a state or stage change at once, progress at most every
//! [`PROGRESS_SAVE_EVERY`] (a crash loses at most that much of the progress shown, never a state
//! change or a result), and a run's per-epoch metrics in its own `history.jsonl`, appended per
//! epoch ([`history`]); `runs.json` holds none of them. No run record is dropped (a run owns its
//! folder and model); `tasks.json` keeps the newest [`task::MAX_FINISHED_TASKS`] finished tasks.
//! A job's log tail grows only through [`push_log`], which also counts the lines in memory
//! (never in the files), so the CLI's `--verbose` ([`LogFollower`]) keeps following it once the
//! tail is full.
//!
//! The running job can be paused ([`TrainingService::pause`]): its helper processes (Python,
//! ffmpeg, run through the queue's [`CommandRunner`] wrapped in a [`PausableRunner`]) are
//! suspended where they are, keeping their memory, loaded models and GPU allocations, and no new
//! helper starts; work the service does itself between helpers (frame analysis, an in-process
//! benchmark, a download) finishes first. The queue keeps the job's place (nothing else starts)
//! until [`TrainingService::resume`] or a cancel. A running run can also finish early
//! ([`TrainingService::finish`]): the trainer stops after its current epoch and exports the best.
//!
//! Stopping. [`TrainingService::shutdown`] is the CLI's stop: the running job is cancelled as by
//! the user (a cancelled training takes its checkpoints along) and the thread joined.
//! [`TrainingService::stop_for_exit`] is the service's: the running job's process tree is killed
//! the same way, but the run is *interrupted* ([`super::job::run_training_or_exit`]): it keeps its
//! work folder and checkpoint and is recorded as a failure that says the service stopped (the row
//! offers Retry export when there is a checkpoint), exactly as [`open_records`] marks a run a crash
//! left busy; queued runs and tasks are written that way at once. The thread is waited for until a
//! deadline, then left behind, and the queue never writes its files again (a later queue of the
//! same process, after an in-process restart, owns them). A stopped queue refuses new jobs without
//! recording them; a job whose message cannot reach the thread is recorded as failed, never left
//! queued.
//!
//! The training ledger ([`super::ledger`], in the data root) alone decides whether a failed run may
//! export its checkpoint again. The queue's thread opens a run's entry before the training starts
//! and settles it once the run ended, before `runs.json` says so ([`record_start`], [`record_end`]):
//! a failure with the hash of what it left, read with no lock of the queue held. A run that ends
//! because the process is stopping is not hashed (the stop has a deadline): its entry stays open,
//! and the next start of an owner settles the folder's open entries on a thread of its own
//! ([`settle_open`]), so a start never waits for it. Those that a start finds without the folder's drive
//! it settles once the drive is back ([`TrainingService::refresh`]), and so it does with the entry of a run
//! whose drive went while it trained ([`Inner::drive_went`]). No other open entry is settled: a
//! guest, a guest that became the owner and a move to another folder ([`TrainingService::set_store`])
//! leave the entries alone, and so does a start for a run whose busy marker is held (another process
//! trains it still).
//! A retry reads the ledger and writes nothing to it. The ledger's lock and file are only touched
//! with no lock of the queue held but `admit` (a removal closes an open entry).
//!
//! Panics. A panic in a job (dataset assembly, an import, an auto-label, the progress parser) is
//! caught on the queue's thread: the job's record fails with the panic's message, `current` is
//! cleared (a drop guard, so every exit path clears it), its files are kept, and the next job runs.

use super::eta::{JobClock, JobTiming};
use super::job::{
    BenchSummary, Hooks, RunOutcome, TrainError, TrainJob, TrainOutput, TrainReport, TrainRequest,
    TrainStage, not_in_config,
};
use super::ledger::{self, Ledger};
use super::progress::{EpochPoint, TrainProgress};
use super::task::{self, Task, TaskContext, TaskRecord, TaskReport};
use crate::model::name::same_model_name;
use crate::panic::payload_message;
use crate::resources::export::{CommandRunner, Fetcher, PausableRunner};
use crate::storage::busy;
use crate::sync::{LockExt, join_within};
use crossbeam_channel::{Receiver, Sender};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub mod history;

/// File of the run records in the training folder.
pub const RUNS_FILE: &str = "runs.json";
/// Log target of a job's child-process output lines (debug level). The text is fixed, wherever the
/// module lives: people search logs for it.
pub(crate) const CHILD_LOG_TARGET: &str = "blue_onyx_prism::training::child";
/// Log lines kept per run while it runs, and after it failed (the row's Log box shows why).
const LOG_TAIL: usize = 60;
/// Log lines a run keeps on its record once it ended Done or Cancelled ([`trim_finished_log`]):
/// more than the row's Log box shows (6), and the full text is in `<run>/train.log`. Runs are
/// never dropped, so this is what each finished record costs `runs.json` from then on.
pub const FINISHED_LOG_TAIL: usize = 15;

/// Trim a run that ended Done or Cancelled to its last [`FINISHED_LOG_TAIL`] log lines; a failed
/// or busy run keeps its [`LOG_TAIL`].
fn trim_finished_log(r: &mut RunRecord) {
    if matches!(r.state, RunState::Done | RunState::Cancelled) {
        let skip = r.log.len().saturating_sub(FINISHED_LOG_TAIL);
        r.log.drain(..skip);
    }
}
/// Characters of a child's line kept on a record.
const LOG_LINE_CHARS: usize = 300;
/// Characters of a stage's detail kept on a record ([`detail_text`]).
const DETAIL_CHARS: usize = 300;

/// A stage report's detail as a record keeps it: its first [`DETAIL_CHARS`] characters.
fn detail_text(detail: &str) -> String {
    detail.chars().take(DETAIL_CHARS).collect()
}

/// Add `line` (its first [`LOG_LINE_CHARS`] characters) to the log tail `log`, dropping the oldest
/// line once it holds [`LOG_TAIL`], and count it in `seq`: the number of lines ever pushed, which
/// [`LogFollower`] needs to tell new lines from old once the tail is full (QA-039). The one way a
/// run's or a task's log grows.
pub fn push_log(log: &mut Vec<String>, seq: &mut u64, line: &str) {
    if log.len() >= LOG_TAIL {
        let over = log.len() + 1 - LOG_TAIL;
        log.drain(..over);
    }
    log.push(line.chars().take(LOG_LINE_CHARS).collect());
    *seq = seq.saturating_add(1);
}

/// Follows a log tail that [`push_log`] keeps, for a reader that polls it (the CLI's
/// `--verbose`): each poll gives the lines pushed since the last one, each once and in order.
/// Lines pushed and evicted between two polls (more than [`LOG_TAIL`] of them) are skipped: the
/// tail no longer holds them (the full text is in the run's `train.log`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LogFollower {
    seen: u64,
}

impl LogFollower {
    pub fn new() -> Self {
        Self::default()
    }

    /// The lines of `log` not returned before, given `seq`, the push count `log` was read at.
    pub fn new_lines<'a>(&mut self, log: &'a [String], seq: u64) -> &'a [String] {
        let fresh = seq.saturating_sub(self.seen);
        self.seen = self.seen.max(seq);
        let n = usize::try_from(fresh).map_or(log.len(), |f| f.min(log.len()));
        log.get(log.len() - n..).unwrap_or_default()
    }
}

/// How often a running job's progress (percent, epoch, detail, log tail) is saved when nothing
/// else changed; state changes, stage changes and results are saved at once.
pub const PROGRESS_SAVE_EVERY: Duration = Duration::from_secs(5 * 60);

/// Whether a job's progress report is saved now: on a new stage (or step) at once, else when
/// [`PROGRESS_SAVE_EVERY`] passed since the last save.
pub fn progress_save_due(new_stage: bool, since_save: Duration) -> bool {
    new_stage || since_save >= PROGRESS_SAVE_EVERY
}

/// Where a run is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunState {
    Queued,
    Running,
    /// Running, with its helper processes suspended ([`TrainingService::pause`]).
    Paused,
    Done,
    Failed,
    Cancelled,
}

impl RunState {
    /// The state as the pages and the API spell it: equal to its serde (snake_case) name.
    pub fn as_str(self) -> &'static str {
        match self {
            RunState::Queued => "queued",
            RunState::Running => "running",
            RunState::Paused => "paused",
            RunState::Done => "done",
            RunState::Failed => "failed",
            RunState::Cancelled => "cancelled",
        }
    }

    pub fn is_busy(self) -> bool {
        matches!(
            self,
            RunState::Queued | RunState::Running | RunState::Paused
        )
    }

    /// Running or paused: the job holds the queue's thread.
    pub fn is_active(self) -> bool {
        matches!(self, RunState::Running | RunState::Paused)
    }
}

/// Why [`TrainingService::enqueue_task_unless`] did not queue a task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotQueued {
    /// The caller's rule refused it, in the rule's words.
    Refused(String),
    /// The queue could not take it (an id already listed, the training thread gone).
    Failed(String),
}

/// Dataset counts of a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct DatasetCounts {
    pub classes: Vec<String>,
    pub train_images: usize,
    /// Unique training frames (0 in records of older versions).
    #[serde(default)]
    pub train_frames: usize,
    pub valid_images: usize,
    /// [`super::dataset::Stats::valid_groups`] (empty in records of older versions).
    #[serde(default)]
    pub valid_groups: Vec<String>,
    pub heldout_images: usize,
    pub heldout_dir: Option<PathBuf>,
    pub warnings: Vec<String>,
    /// [`super::dataset::BalanceReport::summary`] when the run balanced its training frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance_summary: Option<String>,
}

impl DatasetCounts {
    /// The counts of a prepared dataset (recorded when the job reports it).
    pub fn of(p: &super::dataset::Prepared) -> Self {
        Self {
            classes: p.classes.clone(),
            train_images: p.train_images,
            train_frames: p.train_frames,
            valid_images: p.valid_images,
            valid_groups: p.valid_groups.clone(),
            heldout_images: p.heldout_images,
            heldout_dir: p.heldout_dir.clone(),
            warnings: p.warnings.clone(),
            balance_summary: p.balance_summary.clone(),
        }
    }
}

/// One run as the Train tab and `train list` show it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    pub id: String,
    pub name: String,
    pub created: String,
    pub request: TrainRequest,
    /// The accelerator it runs on (`describe()`).
    pub device: String,
    pub state: RunState,
    pub stage: Option<TrainStage>,
    pub step: usize,
    pub steps: usize,
    pub percent: u8,
    pub detail: String,
    #[serde(default)]
    pub progress: Option<TrainProgress>,
    #[serde(default)]
    pub log: Vec<String>,
    #[serde(default)]
    pub dataset: Option<DatasetCounts>,
    #[serde(default)]
    pub output: Option<TrainOutput>,
    #[serde(default)]
    pub registered: Option<String>,
    #[serde(default)]
    pub benchmark: Option<BenchSummary>,
    #[serde(default)]
    pub benchmark_error: Option<String>,
    /// The current default model on the same frames ([`super::job::Baseline`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<super::job::Baseline>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub finished: Option<String>,
    pub run_dir: PathBuf,
    /// Queued or running again to export its checkpoint ([`TrainingService::enqueue_retry`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub retrying: bool,
    /// What its training used: data loader workers, the machine, commit and RAM
    /// ([`super::workers::RunResources`]; None before the training stage and in records from
    /// before it was recorded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resources: Option<super::workers::RunResources>,
    /// Its folder was not there when its end was recorded, or could not be asked: its drive may have gone,
    /// and a `runs.json` saved in the drive's place that lists it does not say that it was deleted
    /// ([`is_listed`]). Only of a run that trained ([`trained`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub drive_went: bool,
}

impl RunRecord {
    /// The metric that picks the run's best epoch: the progress' once it trains (a fall-back to
    /// mAP included), else the request's.
    pub fn select_metric(&self) -> super::recipe::SelectMetric {
        self.progress
            .as_ref()
            .filter(|p| p.settings.is_some())
            .map_or(
                self.request.recipe.select_metric,
                super::progress::TrainProgress::select_metric,
            )
    }

    fn new(job: &TrainJob) -> Self {
        Self {
            id: job.id.clone(),
            name: job.name.clone(),
            created: now(),
            request: job.request.clone(),
            device: job.accelerator.describe(),
            state: RunState::Queued,
            stage: None,
            step: 0,
            steps: TrainStage::ALL.len(),
            percent: 0,
            detail: String::new(),
            progress: None,
            log: Vec::new(),
            dataset: None,
            output: None,
            registered: None,
            benchmark: None,
            benchmark_error: None,
            baseline: None,
            error: None,
            finished: None,
            run_dir: job.run_dir.clone(),
            retrying: false,
            resources: None,
            drive_went: false,
        }
    }

    /// "training (5/8): epoch 3/50, ..." / "failed while training: ...".
    pub fn describe(&self) -> String {
        match self.state {
            RunState::Queued => "queued".into(),
            RunState::Running | RunState::Paused => progress_text(
                self.state == RunState::Paused,
                self.stage.map(TrainStage::label),
                self.step,
                self.steps,
                &self.detail,
            ),
            RunState::Done => format!(
                "done: {}",
                self.output
                    .as_ref()
                    .map_or_else(String::new, |o| o.onnx.display().to_string())
            ),
            RunState::Failed => format!(
                "failed{}: {}",
                self.stage
                    .map(|s| format!(" while {}", s.label()))
                    .unwrap_or_default(),
                self.error.as_deref().unwrap_or("unknown error")
            ),
            RunState::Cancelled => match self.output.as_ref() {
                Some(o) if self.registered.is_none() => {
                    format!("cancelled after the install. {}", not_in_config(o))
                }
                Some(o) => format!("cancelled after the install: {} is in the config", o.name),
                None => "cancelled".into(),
            },
        }
    }
}

/// A busy job's line ([`RunRecord::describe`]'s and [`task::TaskRecord::describe`]'s running and
/// paused arms): "<stage> (<step>/<steps>): <detail>", "paused (<stage> <step>/<steps>): <detail>"
/// (no ": <detail>" when it is empty), "starting" / "paused" before the first stage.
pub(crate) fn progress_text(
    paused: bool,
    stage: Option<&str>,
    step: usize,
    steps: usize,
    detail: &str,
) -> String {
    let Some(s) = stage else {
        return if paused { "paused" } else { "starting" }.into();
    };
    let head = if paused {
        format!("paused ({s} {step}/{steps})")
    } else {
        format!("{s} ({step}/{steps})")
    };
    if detail.is_empty() {
        head
    } else {
        format!("{head}: {detail}")
    }
}

fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

/// A new run id: `YYYYMMDD-HHMMSS-<4 hex>`.
pub fn new_run_id() -> String {
    let u = uuid::Uuid::new_v4().simple().to_string();
    format!(
        "{}-{}",
        crate::clock::name_stamp(std::time::SystemTime::now()),
        u.get(..4).unwrap_or("0000")
    )
}

/// What the owner's open says of a busy run whose folder another process still holds (a run of an
/// older version, or of a process outside the queue): it is no longer this queue's to follow.
pub const STILL_RUNNING: &str =
    "still running in another process when this queue opened the folder; its files are kept";

/// The owner's load ([`task::load_or_move_aside`]; the caller holds the folder's
/// [`task::QueueLock`]). Each run's busy marker ([`busy::probe`] of its folder) decides a busy
/// record: held by another process -> failed with [`STILL_RUNNING`]; a crash's -> interrupted
/// ([`interrupt`]) and the marker deleted; none -> interrupted. A crash's marker of a finished
/// record is deleted too (a panic in a run, a process that ended under a run it had left behind).
/// Also returns whether a record changed (the owner saves the file then).
fn open_records(path: &Path) -> (task::Loaded<RunRecord>, bool) {
    let mut loaded = task::load_or_move_aside::<RunRecord>(path);
    let mut changed = false;
    for r in &mut loaded.records {
        changed |= end_busy(r);
    }
    (loaded, changed)
}

/// [`open_records`]'s rule for one record; whether it was busy.
fn end_busy(r: &mut RunRecord) -> bool {
    let busy_now = r.state.is_busy();
    if left_unseen(r) {
        r.drive_went = !run_is_there(&r.run_dir);
    }
    match busy::probe(&r.run_dir) {
        busy::State::Live => {
            if busy_now {
                r.state = RunState::Failed;
                r.error = Some(STILL_RUNNING.into());
                r.retrying = false;
            }
        }
        busy::State::Crashed(claim) => {
            if busy_now {
                interrupt(r);
            }
            claim.finish();
        }
        busy::State::Ended => {
            if busy_now {
                interrupt(r);
            }
        }
    }
    busy_now
}

/// The run got as far as its training: only then can it have left a checkpoint.
fn trained(stage: Option<TrainStage>) -> bool {
    stage.is_some_and(|s| s.number() >= TrainStage::Train.number())
}

/// Nobody looked at the end of this run, which trained, whether its folder is there: the process crashed
/// under it.
fn left_unseen(r: &RunRecord) -> bool {
    r.state.is_active() && trained(r.stage)
}

/// The run folder `dir` is there, with what the run had before it trained. The folder alone says nothing:
/// a trainer that outlives its drive makes it again, in the mount point.
fn run_is_there(dir: &Path) -> bool {
    dir.join("data").join("dataset.json").is_file()
}

/// Why run `r` cannot be removed with its files or retried: a training in another process (or a
/// queue thread this process left behind) holds its folder's busy marker. Checked for every record
/// whatever its stored state; a crash's marker is let go at once (the owner's next open deletes
/// it).
pub fn run_in_use(r: &RunRecord) -> Option<String> {
    matches!(busy::probe(&r.run_dir), busy::State::Live).then(|| {
        format!(
            "a training in another process is using run {} ({}) and its folder {}; wait for it \
             to finish (or stop that `train` command), then try again",
            r.name,
            r.id,
            r.run_dir.display()
        )
    })
}

/// How long a save waits for the folder's lock ([`Inner::merge_found`]): a page that only looks whether
/// somebody holds it ([`task::queue_owned`]) has it for a moment, and is no owner.
const LOOK_GRACE: Duration = Duration::from_millis(100);

/// Why a guest queue ([`TrainingService::foreign_owner`]) takes no job and removes nothing.
fn guest_refusal(dir: &Path) -> String {
    format!("{}; wait for it to finish, then try again", in_use(dir))
}

/// Another process's queue owns the training folder `dir`.
fn in_use(dir: &Path) -> String {
    format!(
        "another blue-onyx-prism process (a `train` command) is using the training folder {}",
        dir.display()
    )
}

/// Why the jobs shown of the training folder `dir`, which another process's queue owns, cannot be
/// cancelled, finished early, paused or resumed from here. What to do instead is the caller's to say:
/// Ctrl+C there cancels them, and a cancelled training is lost.
fn foreign_jobs(dir: &Path) -> String {
    format!("{}, so this page cannot act on its jobs", in_use(dir))
}

/// [`TrainingService::foreign_jobs`] before this process's queue has started: whether another
/// process's queue owns the folder of `runs`, its `runs.json`.
pub fn foreign_jobs_in(runs: &Path) -> Option<String> {
    task::queue_owned(&task::queue_lock_file(runs)).then(|| foreign_jobs(&folder_of(runs)))
}

/// Why a `train` command does not run beside a queue that owns its folder
/// ([`TrainingService::start_owner`]).
pub fn owner_refusal(dir: &Path) -> String {
    format!(
        "the service's training queue owns {}; queue it on the Train tab, or stop the service and \
         run the command again",
        dir.display()
    )
}

/// A run the service stopped under (a crash read back at the next start, or
/// [`TrainingService::stop_for_exit`]): failed, saying how far it got and what to do; its files
/// stay (Retry export when it left a checkpoint).
fn interrupt(r: &mut RunRecord) {
    if let Some(p) = r.progress.as_mut() {
        history::refresh_best(p, &r.run_dir);
    }
    r.state = RunState::Failed;
    r.error = Some(match (&r.output, &r.registered) {
        (Some(o), None) => {
            format!("interrupted after the install. {}", not_in_config(o))
        }
        (Some(o), Some(_)) => format!(
            "interrupted after {} was added to the config: the model is ready, only its \
             benchmark did not finish; run it on the Benchmark page",
            o.name
        ),
        (None, _) => "interrupted: the service stopped while this run was queued or \
                      running; use Retry export if the row offers it, else queue it again"
            .into(),
    });
    r.retrying = false;
}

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

/// [`TrainingService::while_idle`]'s rule: why not, given the run and task records as they stand.
pub type IdleRule<'a> = dyn Fn(&[RunRecord], &[TaskRecord]) -> Option<String> + 'a;

/// Why a stopped queue takes no job.
const STOPPED: &str = "the training queue has stopped (the service is stopping or restarting); \
                       queue it again once the service is back";
/// Why a retry is refused while what the run left is still hashed ([`check_left`]).
const CHECKING: &str = "is still being checked, which can take a minute for a large one; try again \
                        shortly";
/// Why a job whose message could not reach the queue's thread failed.
const THREAD_GONE: &str = "the training thread has stopped, so this job never ran; restart the \
                           service and queue it again";

/// [`load_bare_records`] with each run's epochs ([`history::attach`]): `train list`, the page
/// before the queue starts.
pub fn load_records(path: &Path) -> Vec<RunRecord> {
    let mut runs = load_bare_records(path);
    for r in &mut runs {
        history::attach(r, None);
    }
    runs
}

/// [`load_bare_records`] with each run's epochs shared ([`history::share`]): the page's poll
/// before the queue starts.
pub fn load_shown(path: &Path) -> Vec<Shown> {
    load_bare_records(path)
        .into_iter()
        .map(|r| share_with(r, None))
        .collect()
}

/// The run records of `path` as stored, for a reader that never saves (the Jobs list, the
/// storage card, a dataset check's plan, the Review queue's steer, a guest queue): the records
/// that parse ([`task::read_records`]: a damaged file is no records and stays where it is, nothing
/// is ever renamed, moved aside, copied or written; an older record keeps its epochs, migrated
/// only by the owner). A busy record is shown interrupted (`interrupt`, in memory) only when its
/// owner is provably gone: no queue holds the folder's lock ([`task::queue_owned`]) and no process
/// holds its run's busy marker; otherwise it keeps its state.
pub fn load_bare_records(path: &Path) -> Vec<RunRecord> {
    let mut runs = task::read_records::<RunRecord>(path);
    if runs.iter().any(|r| r.state.is_busy()) && !task::queue_owned(&task::queue_lock_file(path)) {
        for r in runs.iter_mut().filter(|r| r.state.is_busy()) {
            if !matches!(busy::probe(&r.run_dir), busy::State::Live) {
                interrupt(r);
            }
        }
    }
    runs
}

/// Folders of `training_dir` holding a run's files (`train.log` or `history.jsonl`) that no
/// record of `records` names, by folder or by run id: runs whose record an earlier version lost
/// (two processes saving `runs.json` over each other). Report only: nothing removes them.
pub fn unlisted_run_dirs(training_dir: &Path, records: &[RunRecord]) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(training_dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path())
        .filter(|p| {
            p.join(super::job::LOG_FILE).is_file() || p.join(history::HISTORY_FILE).is_file()
        })
        .filter(|p| {
            !records.iter().any(|r| {
                r.run_dir == *p
                    || p.file_name()
                        .is_some_and(|n| n == std::ffi::OsStr::new(&r.id))
            })
        })
        .collect();
    out.sort();
    out
}

/// The queue's state. Lock order (a lock is only ever taken while holding locks before it):
/// `admit` > `persist_lock` > `runs` > `tasks` > `stores`. `current` is held over others only by
/// [`TrainingService::set_paused`] (`current` > `runs` / `tasks` > `clock`, with no `persist_lock`
/// or `stores` under it); `cancelled`, `clock`, `live`, `run_log_seq` and `task_log_seq` are
/// leaves.
struct Inner {
    runner: Arc<dyn CommandRunner>,
    fetcher: Arc<dyn Fetcher>,
    hooks: Arc<dyn Hooks>,
    runs: Mutex<Vec<RunRecord>>,
    /// Waited on with `runs` only ([`TrainingService::wait`]): a condvar must always be used with
    /// the same mutex (std may panic otherwise, and does on macOS).
    runs_changed: Condvar,
    /// Waited on with `tasks` only ([`TrainingService::wait_task`]).
    tasks_changed: Condvar,
    current: Mutex<Option<Current>>,
    cancelled: Mutex<HashSet<String>>,
    /// `runs.json` and `tasks.json` beside it (None = memory only); moved by
    /// [`TrainingService::set_store`] while idle.
    stores: Mutex<Stores>,
    /// Serializes snapshot + write, so the file always ends with the latest state (and a
    /// store move never splits an update from its write).
    persist_lock: Mutex<()>,
    /// Taken by every enqueue (runs, retries, tasks) for its check and push, and by
    /// [`TrainingService::while_idle`] and [`TrainingService::remove_with_files`] for their whole
    /// action: one that needs the queue idle (removing the training environment, the SAM 3 weights)
    /// never has a job queued under it, and no retry of a run is queued while its files are deleted.
    /// Taken before any other lock of the queue.
    admit: Mutex<()>,
    /// No job starts any more (set by [`TrainingService::shutdown`] and
    /// [`TrainingService::stop_for_exit`]); new jobs are refused.
    stop: AtomicBool,
    /// The stop is for the process's exit: a job that ends now is interrupted, not cancelled
    /// ([`TrainingService::stop_for_exit`]). Set before the job's cancel flag.
    exiting: AtomicBool,
    tasks: Mutex<Vec<TaskRecord>>,
    /// The clock of the job that last held the queue's thread. A leaf lock: nothing is taken
    /// under it.
    clock: Mutex<Option<(String, JobClock)>>,
    /// The running run's epochs (its record holds none, [`history`]): readers get these rather
    /// than the file, which may lag or have failed. A leaf lock.
    live: Mutex<Option<(String, Arc<Vec<EpochPoint>>)>>,
    /// Log lines pushed so far per run id ([`push_log`]'s counter; memory only): what
    /// [`LogFollower`] needs once the tail is full. A leaf lock, taken under `runs`.
    run_log_seq: Mutex<HashMap<String, u64>>,
    /// The same per task id, taken under `tasks`.
    task_log_seq: Mutex<HashMap<String, u64>>,
    ledger: Ledger,
    /// The runs [`check_left`] has not hashed yet. A leaf lock.
    settling: Mutex<HashSet<String>>,
    /// Waited on with `settling` only ([`TrainingService::wait_settled`]).
    settled: Condvar,
}

/// The job on the queue's thread and its flags.
struct Current {
    id: String,
    cancel: Arc<AtomicBool>,
    /// Suspends the job's helper processes while set ([`PausableRunner`]).
    pause: Arc<AtomicBool>,
}

impl Current {
    fn new(id: &str) -> Self {
        Self {
            id: id.to_string(),
            cancel: Arc::new(AtomicBool::new(false)),
            pause: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[derive(Debug, Default)]
struct Stores {
    runs: Option<PathBuf>,
    tasks: Option<PathBuf>,
    /// This file holds damage that could not be set aside, or another process owns it (a
    /// guest), or the folder is not there: this process does not write it
    /// ([`task::Loaded::writable`]), and its records live in memory.
    hold_runs: bool,
    hold_tasks: bool,
    /// What each file held when this queue last read or wrote it ([`task::mark`]); None: there was no
    /// file, or one with an empty list. A save replaces nothing else ([`Inner::save`]).
    seen_runs: Option<String>,
    seen_tasks: Option<String>,
    /// Why the folder cannot be used: it was not there when this queue opened it. Every job and
    /// removal is refused with it.
    away: Option<String>,
    /// The folder's owner lock, held for as long as this is the store (None: memory only, a
    /// guest, a folder that is not there, or one whose lock cannot work, warned).
    lock: Option<task::QueueLock>,
    /// The lock was let go for that of the file at the path now, and this queue does not have that one
    /// ([`Inner::merge_found`]): the folder is another process's.
    lock_lost: bool,
    /// The ledger entries left open because the folder's drive was not there: at this queue's start
    /// ([`settle_open`]), or when a run ended ([`Inner::drive_went`]). [`TrainingService::refresh`] has
    /// them checked once the drive is back. None for a guest and for a store moved to
    /// ([`TrainingService::set_store`]).
    owed: Vec<ledger::Entry>,
    /// Another process's queue owns the folder: its records are read, never written, and every
    /// job and removal is refused ([`guest_refusal`]).
    guest: bool,
}

/// What [`Stores::open`] read.
struct Opened {
    stores: Stores,
    runs: Vec<RunRecord>,
    tasks: Vec<TaskRecord>,
    /// The owner changed run records as it opened them (busy ones interrupted, histories of an
    /// older `runs.json` moved to their files, [`history::migrate`]): `runs.json` is to be saved
    /// once.
    runs_changed: bool,
    /// Busy task records were interrupted: `tasks.json` is to be saved once.
    tasks_changed: bool,
}

impl Opened {
    /// Log that the folder is not there.
    fn warn_away(&self) {
        if let Some(why) = &self.stores.away {
            tracing::warn!("{why}. Until then no job starts and nothing is saved there");
        }
    }
}

impl Stores {
    /// The stores at `runs` and the records they hold. With the folder's lock (tried for
    /// `grace`) this queue is its owner: busy records a crash left are interrupted
    /// ([`open_records`]) and histories moved out ([`history::migrate`]). Held by another queue:
    /// a guest, with the records as a reader sees them ([`load_bare_records`],
    /// [`task::load_records`]). A lock that cannot work (a read-only folder, a file system
    /// without locks) is warned and the queue owns the folder without it, as before locks.
    /// A folder that is not there and is no new one ([`super::folder_problem_at`], which gets
    /// `data_root`) is not made: [`Self::away`].
    fn open(runs: Option<PathBuf>, grace: Duration, data_root: Option<&Path>) -> Opened {
        let Some(path) = runs else {
            return Opened {
                stores: Self::default(),
                runs: Vec::new(),
                tasks: Vec::new(),
                runs_changed: false,
                tasks_changed: false,
            };
        };
        let dir = folder_of(&path);
        if let Some(why) = folder_problem(&dir, data_root) {
            return Self::absent(path, why);
        }
        let lock_file = task::queue_lock_file(&path);
        match task::QueueLock::try_take(&lock_file, grace) {
            Ok(Some(lock)) => Self::own(path, Some(lock)),
            Ok(None) => Self::visit(path),
            Err(e) if !dir.is_dir() => {
                let why = match super::folder_not_made(&dir, data_root) {
                    Some(why) => {
                        tracing::warn!("cannot make {}: {e}", dir.display());
                        without_full_stop(&why)
                    }
                    // The default folder, tried again at every look.
                    None => format!(
                        "The training folder is not available: {} cannot be made ({e}); check the \
                         permissions of the folder above it or choose another folder",
                        dir.display()
                    ),
                };
                Self::absent(path, why)
            }
            Err(e) => {
                tracing::warn!(
                    "cannot lock {} ({e}): this queue writes the training folder without the \
                     check that keeps a second blue-onyx-prism process (the service and a `train` \
                     command) from writing it too; check the permissions of the folder",
                    lock_file.display()
                );
                Self::own(path, None)
            }
        }
    }

    /// The owner's open of `runs` and `tasks.json` beside it.
    fn own(runs: PathBuf, lock: Option<task::QueueLock>) -> Opened {
        let tasks = task::tasks_file(&runs);
        let (mut run_records, interrupted) = open_records(&runs);
        let mut task_records = task::load_or_move_aside::<TaskRecord>(&tasks);
        let tasks_changed = task::interrupt_busy(&mut task_records.records) > 0;
        let migrated = history::migrate(&mut run_records.records) > 0;
        Opened {
            stores: Self {
                hold_runs: !run_records.writable,
                hold_tasks: !task_records.writable,
                seen_runs: run_records.seen,
                seen_tasks: task_records.seen,
                away: None,
                runs: Some(runs),
                tasks: Some(tasks),
                lock,
                lock_lost: false,
                owed: Vec::new(),
                guest: false,
            },
            runs: run_records.records,
            tasks: task_records.records,
            runs_changed: interrupted || migrated,
            tasks_changed,
        }
    }

    /// A guest's open: the records as the files hold them, nothing to write.
    fn visit(runs: PathBuf) -> Opened {
        let tasks = task::tasks_file(&runs);
        Opened {
            runs: load_bare_records(&runs),
            tasks: task::load_records(&tasks),
            stores: Self {
                hold_runs: true,
                hold_tasks: true,
                runs: Some(runs),
                tasks: Some(tasks),
                guest: true,
                ..Self::default()
            },
            runs_changed: false,
            tasks_changed: false,
        }
    }

    /// The open of a folder that is not there ([`Self::away`]): nothing is known, nothing is written.
    fn absent(runs: PathBuf, why: String) -> Opened {
        Opened {
            stores: Self {
                hold_runs: true,
                hold_tasks: true,
                tasks: Some(task::tasks_file(&runs)),
                runs: Some(runs),
                away: Some(why),
                ..Self::default()
            },
            runs: Vec::new(),
            tasks: Vec::new(),
            runs_changed: false,
            tasks_changed: false,
        }
    }

    /// The training folder of a guest ([`Self::guest`]).
    fn guest_dir(&self) -> Option<PathBuf> {
        self.runs.as_deref().filter(|_| self.guest).map(folder_of)
    }

    /// These are the files of the training folder `folder`.
    fn is_in(&self, folder: &Path) -> bool {
        self.runs.as_deref().map(folder_of).as_deref() == Some(folder)
    }

    /// `runs.json` and [`Self::seen_runs`], when this queue writes it.
    fn runs_to_write(&self) -> Option<(PathBuf, Option<String>)> {
        let path = self.runs.clone().filter(|_| !self.hold_runs)?;
        Some((path, self.seen_runs.clone()))
    }

    /// `tasks.json` and [`Self::seen_tasks`], when this queue writes it.
    fn tasks_to_write(&self) -> Option<(PathBuf, Option<String>)> {
        let path = self.tasks.clone().filter(|_| !self.hold_tasks)?;
        Some((path, self.seen_tasks.clone()))
    }

    /// This queue owns its folder and has neither read nor written a record there: a new folder, or an
    /// empty mount point whose drive comes later.
    fn never_filled(&self) -> bool {
        // A guest and a queue whose folder is not there hold both files.
        self.runs.is_some()
            && !(self.hold_runs || self.hold_tasks)
            && self.seen_runs.is_none()
            && self.seen_tasks.is_none()
    }
}

/// Why the training folder `dir` cannot be used now ([`super::folder_problem_at`]), without the full
/// stop, as the queue's other refusals.
fn folder_problem(dir: &Path, data_root: Option<&Path>) -> Option<String> {
    super::folder_problem_at(dir, data_root).map(|why| without_full_stop(&why))
}

fn without_full_stop(why: &str) -> String {
    why.trim_end_matches('.').to_string()
}

/// What [`Inner::save`] asks of a record, a run or a task.
struct Key<'a> {
    id: &'a str,
    created: &'a str,
    finished: Option<&'a str>,
    busy: bool,
}

fn run_key(r: &RunRecord) -> Key<'_> {
    Key {
        id: &r.id,
        created: &r.created,
        finished: r.finished.as_deref(),
        busy: r.state.is_busy(),
    }
}

fn task_key(r: &TaskRecord) -> Key<'_> {
    Key {
        id: &r.id,
        created: &r.created,
        finished: r.finished.as_deref(),
        busy: r.state.is_busy(),
    }
}

/// Whether the record `found` in the file goes over this queue's `own` of the same id: only when it
/// finished later, and never over a job of this queue that still waits or runs.
fn goes_over(found: &Key<'_>, own: &Key<'_>) -> bool {
    !own.busy && found.finished > own.finished
}

/// Why `jobs` cannot all be queued beside `runs`: one trains a model name that a queued or running
/// run trains, or that an earlier one of `jobs` does; or its id is taken.
fn refuse_batch(runs: &[RunRecord], jobs: &[TrainJob]) -> Result<(), String> {
    for (i, job) in jobs.iter().enumerate() {
        let earlier = || jobs.iter().take(i);
        if runs
            .iter()
            .any(|r| r.state.is_busy() && same_model_name(&r.name, &job.name))
        {
            return Err(format!(
                "a run training {} is already queued or running",
                job.name
            ));
        }
        if earlier().any(|e| same_model_name(&e.name, &job.name)) {
            return Err(format!(
                "two of these runs would train a model named {}; give each model only once",
                job.name
            ));
        }
        if runs.iter().any(|r| r.id == job.id) || earlier().any(|e| e.id == job.id) {
            return Err(format!("run {} exists", job.id));
        }
    }
    Ok(())
}

/// The training folder of its `runs.json`.
fn folder_of(runs: &Path) -> PathBuf {
    runs.parent().unwrap_or(runs).to_path_buf()
}

impl Inner {
    /// The runs `due` are being checked from now on.
    fn settling(&self, due: &[Due]) {
        let ids = due.iter().map(|d| d.entry.run.clone());
        self.settling.lock_recover().extend(ids);
    }

    /// The folder of the run of `entry`, in the training folder `folder`, went away with its drive before
    /// what the run left was checked: its entry stays open, for [`TrainingService::refresh`] or the next
    /// start. Only for the next start when the queue stopped or moved meanwhile, or when `unreadable`: the
    /// folder still seems to be there, and every refresh would try again.
    fn drive_went(&self, folder: &Path, entry: ledger::Entry, unreadable: bool) {
        tracing::warn!(
            run = %entry.run,
            "{} went away before the run's checkpoint was checked: it is checked {}",
            folder.join(&entry.run).display(),
            if unreadable {
                "at the next start of the service"
            } else {
                "once its drive is connected"
            }
        );
        self.update(&entry.run, |r| r.drive_went = true);
        let mut stores = self.stores.lock_recover();
        if !unreadable && !stores.guest && stores.is_in(folder) {
            stores.owed.push(entry);
        }
    }

    fn update(&self, id: &str, f: impl FnOnce(&mut RunRecord)) {
        let mut runs = self.runs.lock_recover();
        if let Some(r) = runs.iter_mut().find(|r| r.id == id) {
            f(r);
        }
        drop(runs);
        self.runs_changed.notify_all();
    }

    /// Save what an owner's open changed ([`Opened::runs_changed`], [`Opened::tasks_changed`];
    /// the caller holds `persist_lock`, or no other thread has the queue yet).
    fn save_opened(&self, runs: bool, tasks: bool) {
        if runs {
            self.write_runs();
        }
        if tasks {
            self.write_tasks();
        }
    }

    /// Wake every waiter (a store move, a stop).
    fn notify_all(&self) {
        self.runs_changed.notify_all();
        self.tasks_changed.notify_all();
    }

    /// Why the folder of the file `path` cannot be used now.
    fn folder_problem(&self, path: &Path) -> Option<String> {
        folder_problem(&folder_of(path), self.ledger.data_root())
    }

    /// [`Self::folder_problem`] of the training folder; None in memory.
    fn store_problem(&self) -> Option<String> {
        let runs = self.stores.lock_recover().runs.clone();
        runs.and_then(|p| self.folder_problem(&p))
    }

    /// Every job and removal is refused while the folder is not there ([`Stores::away`]) or another
    /// process owns it.
    fn refuse_unowned(&self) -> Result<(), String> {
        let away = self.stores.lock_recover().away.clone();
        match away {
            Some(why) => Err(why),
            None => self.refuse_guest(),
        }
    }

    /// Refused with [`guest_refusal`] while another process owns the folder.
    fn refuse_guest(&self) -> Result<(), String> {
        match self.stores.lock_recover().guest_dir() {
            Some(dir) => Err(guest_refusal(&dir)),
            None => Ok(()),
        }
    }

    fn persist(&self) {
        let _order = self.persist_lock.lock_recover();
        self.write_runs();
    }

    /// Write the runs (the caller holds `persist_lock`). The path is copied out first: `stores`
    /// is never held while `runs` is taken or the file written (the lock order on [`Inner`]).
    fn write_runs(&self) {
        let to = self.stores.lock_recover().runs_to_write();
        if let Some((path, seen)) = to {
            let seen = self.save(&path, seen, &self.runs, run_key, |r| {
                end_busy(r);
            });
            self.stores.lock_recover().seen_runs = seen;
        }
    }

    /// Write `list` to `path` over what this queue read or wrote there last (`seen`), and over nothing
    /// else: a file with other content is loaded first ([`Self::merge_found`]). Nothing is written
    /// while that file cannot be read, or while the folder is not there (it would be made in the
    /// drive's place); the next save tries again. An empty list makes no file: without one the queue
    /// still looks for the drive's ([`Stores::never_filled`]). Returns what `path` holds now, as far as
    /// this queue knows. The caller holds `persist_lock`.
    fn save<T: Serialize + DeserializeOwned + Clone>(
        &self,
        path: &Path,
        seen: Option<String>,
        list: &Mutex<Vec<T>>,
        key: fn(&T) -> Key<'_>,
        end_busy: fn(&mut T),
    ) -> Option<String> {
        match crate::json_aside::read_retrying(path) {
            Ok(Some(b)) => {
                let found = task::mark(&b);
                if found.is_none() && list.lock_recover().is_empty() {
                    return None;
                }
                if seen != found && !self.merge_found(path, list, key, end_busy) {
                    return seen;
                }
            }
            Ok(None) => {
                if let Some(why) = self.folder_problem(path) {
                    tracing::warn!("{} is not saved for now: {why}", path.display());
                    return seen;
                }
                if list.lock_recover().is_empty() {
                    return None;
                }
            }
            Err(e) => {
                tracing::error!(
                    "{} is not saved for now, because what is in it cannot be read ({e}); check that \
                     no other program holds it",
                    path.display()
                );
                return seen;
            }
        }
        let records = list.lock_recover().clone();
        match task::save_file(path, &records) {
            // The last record was removed: nothing is saved there, as after a load ([`task::mark`]).
            Some(_) if records.is_empty() => None,
            saved => saved.or(seen),
        }
    }

    /// `path` holds a file this queue neither read nor wrote: the drive it is on was connected after
    /// the queue opened the folder, or it was put back. Its records are added to `list`, a busy one
    /// ended as at an open (`end_busy`), so that the save that follows loses none; of one that is in
    /// both, [`goes_over`] decides. Epochs an older version kept in `runs.json` stay in the record: only
    /// an open moves them to their files ([`history::migrate`]). False when the file must not be
    /// written over: another process owns the folder now, or it holds damage that could not be set
    /// aside.
    fn merge_found<T: DeserializeOwned>(
        &self,
        path: &Path,
        list: &Mutex<Vec<T>>,
        key: fn(&T) -> Key<'_>,
        end_busy: fn(&mut T),
    ) -> bool {
        // The lock in hand may be of a file under the mount. Let go first: held here, it would keep this
        // queue out too. `stores` is not held over the disk (`persist_lock` keeps others from it).
        let old = {
            let mut stores = self.stores.lock_recover();
            stores.lock_lost = true;
            stores.lock.take()
        };
        drop(old);
        let lock = match task::QueueLock::try_take(&task::queue_lock_file(path), LOOK_GRACE) {
            Ok(None) => {
                tracing::error!(
                    "{} is not saved for now: {}",
                    path.display(),
                    guest_refusal(&folder_of(path))
                );
                return false;
            }
            Ok(l) => l,
            // As in [`Stores::open`]: a folder whose lock cannot work.
            Err(_) => None,
        };
        {
            let mut stores = self.stores.lock_recover();
            stores.lock = lock;
            stores.lock_lost = false;
        }
        let mut found = task::load_or_move_aside::<T>(path);
        if !found.writable {
            return false;
        }
        // Before the list is taken: it looks at the run folders.
        found.records.iter_mut().for_each(end_busy);
        let mut taken = 0;
        let mut list = list.lock_recover();
        for r in found.records {
            match list.iter_mut().find(|own| key(own).id == key(&r).id) {
                Some(own) if !goes_over(&key(&r), &key(own)) => continue,
                Some(own) => *own = r,
                None => list.push(r),
            }
            taken += 1;
        }
        list.sort_by(|a, b| key(a).created.cmp(key(b).created));
        drop(list);
        tracing::warn!(
            "{} is not the file this training queue saved last (a drive connected since?): {taken} \
             record(s) of it are taken into the list",
            path.display()
        );
        true
    }

    /// [`Self::update`] and [`Self::persist`] as one step: a record that stops being busy is
    /// written before the store can move.
    fn update_persist(&self, id: &str, f: impl FnOnce(&mut RunRecord)) {
        let _order = self.persist_lock.lock_recover();
        self.update(id, f);
        self.write_runs();
    }

    /// The queue's thread is gone: fail the runs `ids` that still wait for it, in one save.
    fn fail_queued(&self, ids: &[String]) {
        let _order = self.persist_lock.lock_recover();
        let mut runs = self.runs.lock_recover();
        for r in runs
            .iter_mut()
            .filter(|r| r.state == RunState::Queued && ids.contains(&r.id))
        {
            r.state = RunState::Failed;
            r.error = Some(THREAD_GONE.into());
            r.finished = Some(now());
        }
        drop(runs);
        self.runs_changed.notify_all();
        self.write_runs();
    }

    /// A reader's copy of `r` with its epochs ([`history::attach`]).
    fn with_history(&self, r: RunRecord) -> RunRecord {
        let live = self.live.lock_recover().clone();
        attach_with(r, live.as_ref())
    }

    fn set_live(&self, id: &str, h: Option<Arc<Vec<EpochPoint>>>) {
        *self.live.lock_recover() = h.map(|h| (id.to_string(), h));
    }

    /// Start the clock of job `id`.
    fn start_clock(&self, id: &str) {
        *self.clock.lock_recover() = Some((id.to_string(), JobClock::new(Instant::now())));
    }

    fn on_clock(&self, f: impl FnOnce(&mut JobClock)) {
        if let Some((_, c)) = self.clock.lock_recover().as_mut() {
            f(c);
        }
    }

    fn update_task(&self, id: &str, f: impl FnOnce(&mut TaskRecord)) {
        let mut tasks = self.tasks.lock_recover();
        if let Some(r) = tasks.iter_mut().find(|r| r.id == id) {
            f(r);
        }
        drop(tasks);
        self.tasks_changed.notify_all();
    }

    /// Add line `l` to run `id`'s log tail ([`push_log`]).
    fn push_run_log(&self, id: &str, l: &str) {
        let mut runs = self.runs.lock_recover();
        if let Some(r) = runs.iter_mut().find(|r| r.id == id) {
            let mut seqs = self.run_log_seq.lock_recover();
            push_log(&mut r.log, seqs.entry(id.to_string()).or_default(), l);
        }
        drop(runs);
        self.runs_changed.notify_all();
    }

    /// Add line `l` to task `id`'s log tail ([`push_log`]).
    fn push_task_log(&self, id: &str, l: &str) {
        let mut tasks = self.tasks.lock_recover();
        if let Some(r) = tasks.iter_mut().find(|r| r.id == id) {
            let mut seqs = self.task_log_seq.lock_recover();
            push_log(&mut r.log, seqs.entry(id.to_string()).or_default(), l);
        }
        drop(tasks);
        self.tasks_changed.notify_all();
    }

    fn persist_tasks(&self) {
        let _order = self.persist_lock.lock_recover();
        self.write_tasks();
    }

    /// Write the tasks (the caller holds `persist_lock`; the path copied out first, as in
    /// [`Self::write_runs`]).
    fn write_tasks(&self) {
        let to = self.stores.lock_recover().tasks_to_write();
        if let Some((path, seen)) = to {
            let seen = self.save(&path, seen, &self.tasks, task_key, |r| {
                if r.state.is_busy() {
                    task::interrupt(r);
                }
            });
            self.stores.lock_recover().seen_tasks = seen;
        }
    }

    /// [`Self::update_task`] and [`Self::persist_tasks`] as one step.
    fn update_persist_task(&self, id: &str, f: impl FnOnce(&mut TaskRecord)) {
        let _order = self.persist_lock.lock_recover();
        self.update_task(id, f);
        self.write_tasks();
    }

    /// Mark every run and task whose state `pick` selects interrupted ([`interrupt`],
    /// [`interrupt_task`]) and write both files; returns how many.
    fn interrupt_where(&self, pick: impl Fn(RunState) -> bool) -> usize {
        let _order = self.persist_lock.lock_recover();
        let stamp = now();
        let mut n = 0;
        for r in self
            .runs
            .lock_recover()
            .iter_mut()
            .filter(|r| pick(r.state))
        {
            // Its thread hangs, maybe on its drive: not asked here.
            r.drive_went |= left_unseen(r);
            interrupt(r);
            r.finished.get_or_insert_with(|| stamp.clone());
            n += 1;
        }
        for r in self
            .tasks
            .lock_recover()
            .iter_mut()
            .filter(|r| pick(r.state))
        {
            task::interrupt(r);
            r.finished.get_or_insert_with(|| stamp.clone());
            n += 1;
        }
        self.notify_all();
        self.write_runs();
        self.write_tasks();
        n
    }

    /// Never write `runs.json` or `tasks.json` again, and let go of the folder's lock (a stopped
    /// queue whose thread may still end a job: the files are the next queue's, in this process
    /// after an in-process restart or in another).
    fn forget_stores(&self) {
        let _order = self.persist_lock.lock_recover();
        let old = std::mem::take(&mut *self.stores.lock_recover());
        drop(old);
        self.notify_all();
    }

    /// The training folder of the run in `run_dir`: the store's, or the one it lies in for a queue
    /// without files (or one that let go of them).
    fn training_folder(&self, run_dir: &Path) -> Option<PathBuf> {
        let stores = self.stores.lock_recover();
        let dir = stores.runs.as_deref().unwrap_or(run_dir).parent();
        dir.map(Path::to_path_buf)
    }

    /// The stage run `id`'s record is in.
    fn stage_of(&self, id: &str) -> Option<TrainStage> {
        self.runs
            .lock_recover()
            .iter()
            .find(|r| r.id == id)
            .and_then(|r| r.stage)
    }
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

/// A run record without its epochs and the epochs, shared ([`TrainingService::shown`]).
pub type Shown = (RunRecord, Arc<Vec<EpochPoint>>);

/// `r` and its epochs, shared: `live`'s when it is that run's ([`history::share`]).
fn share_with(mut r: RunRecord, live: Option<&(String, Arc<Vec<EpochPoint>>)>) -> Shown {
    let live = live.filter(|(id, _)| *id == r.id).map(|(_, h)| h);
    let h = history::share(&mut r, live);
    (r, h)
}

/// `r` with its epochs: `live`'s when it is that run's ([`history::attach`]).
fn attach_with(mut r: RunRecord, live: Option<&(String, Arc<Vec<EpochPoint>>)>) -> RunRecord {
    let live = live.filter(|(id, _)| *id == r.id).map(|(_, h)| h);
    history::attach(&mut r, live);
    r
}

enum Msg {
    Job(Box<TrainJob>),
    Task(Box<dyn Task>),
    Stop,
}

/// The training queue (see the module docs).
pub struct TrainingService {
    inner: Arc<Inner>,
    tx: Sender<Msg>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl std::fmt::Debug for TrainingService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrainingService")
            .field("store", &self.inner.stores.lock_recover().runs)
            .finish_non_exhaustive()
    }
}

impl TrainingService {
    /// [`Self::start_with`] a ledger in memory.
    #[cfg(test)]
    pub fn start(
        runner: Arc<dyn CommandRunner>,
        fetcher: Arc<dyn Fetcher>,
        hooks: Arc<dyn Hooks>,
        store: Option<PathBuf>,
    ) -> Arc<Self> {
        Self::start_with(runner, fetcher, hooks, store, Ledger::memory())
    }

    /// [`Self::start_unsettled`], then the folder's open ledger entries are settled when this queue
    /// owns it ([`settle_open`]).
    pub fn start_with(
        runner: Arc<dyn CommandRunner>,
        fetcher: Arc<dyn Fetcher>,
        hooks: Arc<dyn Hooks>,
        store: Option<PathBuf>,
        ledger: Ledger,
    ) -> Arc<Self> {
        let svc = Self::start_unsettled(runner, fetcher, hooks, store, ledger);
        settle_open(&svc.inner);
        svc
    }

    /// Start the worker thread. `store`: the `runs.json` to load and keep (None = memory only);
    /// `ledger`: the data root's training ledger, whose open entries are left as they are: for a
    /// folder the service was switched to while it runs.
    #[allow(
        clippy::expect_used,
        reason = "invariant: one more thread at first use; without it training cannot work, so \
                  failing to spawn is a controlled abort"
    )]
    pub fn start_unsettled(
        runner: Arc<dyn CommandRunner>,
        fetcher: Arc<dyn Fetcher>,
        hooks: Arc<dyn Hooks>,
        store: Option<PathBuf>,
        ledger: Ledger,
    ) -> Arc<Self> {
        let opened = Stores::open(
            store,
            crate::resources::export::train::LOCK_GRACE,
            ledger.data_root(),
        );
        opened.warn_away();
        let inner = Arc::new(Inner {
            runner,
            fetcher,
            hooks,
            runs: Mutex::new(opened.runs),
            runs_changed: Condvar::new(),
            tasks_changed: Condvar::new(),
            current: Mutex::new(None),
            clock: Mutex::new(None),
            live: Mutex::new(None),
            run_log_seq: Mutex::new(HashMap::new()),
            task_log_seq: Mutex::new(HashMap::new()),
            cancelled: Mutex::new(HashSet::new()),
            stores: Mutex::new(opened.stores),
            persist_lock: Mutex::new(()),
            admit: Mutex::new(()),
            stop: AtomicBool::new(false),
            exiting: AtomicBool::new(false),
            tasks: Mutex::new(opened.tasks),
            ledger,
            settling: Mutex::new(HashSet::new()),
            settled: Condvar::new(),
        });
        {
            let _order = inner.persist_lock.lock_recover();
            inner.save_opened(opened.runs_changed, opened.tasks_changed);
        }
        let (tx, rx) = crossbeam_channel::unbounded();
        let worker = Arc::clone(&inner);
        let thread = std::thread::Builder::new()
            .name("model-training".into())
            .spawn(move || worker_loop(&worker, &rx))
            .expect("spawning the training thread");
        Arc::new(Self {
            inner,
            tx,
            thread: Mutex::new(Some(thread)),
        })
    }

    /// [`Self::start`] for a command that must own `store`'s folder (the CLI's `train run`,
    /// `retry-export`, import, auto-label, overlaps and dataset check): when another process's
    /// queue owns it, the queue is shut down unwritten and the answer is [`owner_refusal`]; when the
    /// folder is not there, the answer says so ([`super::folder_problem_at`]). A refused command changes
    /// nothing in the ledger either: the open entries are settled ([`settle_open`]) by an owner only.
    pub fn start_owner(
        runner: Arc<dyn CommandRunner>,
        fetcher: Arc<dyn Fetcher>,
        hooks: Arc<dyn Hooks>,
        store: PathBuf,
        ledger: Ledger,
    ) -> Result<Arc<Self>, String> {
        let svc = Self::start_unsettled(runner, fetcher, hooks, Some(store), ledger);
        let refused = {
            let stores = svc.inner.stores.lock_recover();
            let guest = stores.guest_dir().map(|dir| owner_refusal(&dir));
            guest.or_else(|| stores.away.clone())
        };
        match refused {
            Some(why) => {
                svc.shutdown();
                Err(why)
            }
            None => {
                settle_open(&svc.inner);
                Ok(svc)
            }
        }
    }

    /// Another process's queue owns this queue's folder: its records are shown as the files hold
    /// them, nothing is written, and every job and removal is refused until [`Self::refresh`]
    /// gets the folder's lock.
    pub fn foreign_owner(&self) -> bool {
        self.inner.stores.lock_recover().guest
    }

    /// This queue owns the folder that is at its path now. Not one that lies under the mount of a drive
    /// connected since: its lock is of the file down there, and another process may own the drive's. A
    /// folder whose lock cannot work is taken for its own.
    pub fn owns_folder(&self) -> bool {
        // The files are looked at with no lock held.
        let (path, file) = {
            let stores = self.inner.stores.lock_recover();
            match (&stores.runs, &stores.lock) {
                _ if stores.guest || stores.lock_lost => return false,
                (Some(runs), Some(lock)) => (task::queue_lock_file(runs), lock.file()),
                _ => return true,
            }
        };
        file.is_ok_and(|f| crate::fsx::names_file(&f, &path))
    }

    /// Why the jobs this queue shows cannot be cancelled, finished early, paused or resumed: they are
    /// another process's ([`Self::foreign_owner`]). None: they are its own.
    pub fn foreign_jobs(&self) -> Option<String> {
        let dir = self.inner.stores.lock_recover().guest_dir()?;
        Some(foreign_jobs(&dir))
    }

    /// A guest ([`Self::foreign_owner`]) tries once more to own its folder: with the lock it
    /// loads the folder as at start (as the owner: busy records a crash left are interrupted, the
    /// file saved); else it reads the files again, so it shows the owner's records as they stand.
    /// A queue whose folder was not there looks whether it is, and opens it the same way. So does an
    /// owner that found no record in the folder and has saved none: records that are there now came with
    /// a drive. The checkpoints that could not be checked without the drive ([`Stores::owed`]) are checked
    /// then; that is all it does for any other owner ([`Self::check_returned`]). Nothing for a memory-only
    /// or a stopped queue.
    pub fn refresh(&self) {
        // An owner's reads never wait for a save (`persist_lock`).
        let look = {
            let stores = self.inner.stores.lock_recover();
            let never_filled = stores.never_filled();
            match &stores.runs {
                Some(p) if stores.guest || stores.away.is_some() || never_filled => {
                    Some((p.clone(), stores.away.is_some(), never_filled))
                }
                _ => None,
            }
        };
        let Some((path, away, never_filled)) = look else {
            return self.check_returned();
        };
        // Asked with no lock held: a dead network drive would stop every page.
        if away && self.inner.folder_problem(&path).is_some() {
            return;
        }
        if never_filled
            && !task::holds_records(&path)
            && !task::holds_records(&task::tasks_file(&path))
        {
            return;
        }
        let order = self.inner.persist_lock.lock_recover();
        let mut runs = self.inner.runs.lock_recover();
        let mut tasks = self.inner.tasks.lock_recover();
        let mut stores = self.inner.stores.lock_recover();
        if self.stopped() || stores.runs.as_ref() != Some(&path) {
            return;
        }
        if stores.never_filled() {
            // Records whose save failed: the next save adds the file's ([`Inner::merge_found`]).
            if !(runs.is_empty() && tasks.is_empty()) {
                return;
            }
            // Its own lock would make it a guest of itself.
            stores.lock = None;
        } else if !stores.guest && stores.away.is_none() {
            return;
        }
        let owed = std::mem::take(&mut stores.owed);
        // A short look of another process at the lock must not cost the entries owed.
        let grace = if owed.is_empty() {
            Duration::ZERO
        } else {
            LOOK_GRACE
        };
        let data_root = self.inner.ledger.data_root();
        let folder = folder_of(&path);
        let mut opened = Stores::open(Some(path), grace, data_root);
        let owner = !opened.stores.guest && opened.stores.away.is_none();
        let mut due = Vec::new();
        if owner {
            (due, opened.stores.owed) = due_and_owed(&folder, data_root, &opened.runs, owed);
        } else if !opened.stores.guest {
            opened.stores.owed = owed;
        }
        // Before the records show: a retry meanwhile is told to try again shortly.
        self.inner.settling(&due);
        let save = (opened.runs_changed, opened.tasks_changed);
        (*stores, *runs, *tasks) = (opened.stores, opened.runs, opened.tasks);
        drop((stores, tasks, runs));
        if owner {
            tracing::info!("the training queue owns its folder again");
            // `order` is held: no other write can come between.
            self.inner.save_opened(save.0, save.1);
        }
        drop(order);
        check_left(&self.inner, folder, due);
        self.inner.notify_all();
    }

    /// The drive went under a queue that owned its folder: of the runs it owes a check
    /// ([`Stores::owed`]), those whose folder is there again are checked now ([`check_left`]). One that
    /// another process trains is not.
    fn check_returned(&self) {
        let (folder, owed) = {
            let stores = self.inner.stores.lock_recover();
            match &stores.runs {
                Some(runs) if !stores.owed.is_empty() => (folder_of(runs), stores.owed.clone()),
                _ => return,
            }
        };
        // Asked with no lock held, as in [`Self::refresh`].
        let back: HashSet<String> = owed
            .into_iter()
            .map(|e| e.run)
            .filter(|run| {
                let dir = folder.join(run);
                run_is_there(&dir) && !matches!(busy::probe(&dir), busy::State::Live)
            })
            .collect();
        if back.is_empty() {
            return;
        }
        let due: Vec<Due> = {
            let mut stores = self.inner.stores.lock_recover();
            // Moved or stopped meanwhile.
            if !stores.is_in(&folder) {
                return;
            }
            let (due, owed): (Vec<_>, Vec<_>) = std::mem::take(&mut stores.owed)
                .into_iter()
                .partition(|e| back.contains(&e.run));
            stores.owed = owed;
            let due = due
                .into_iter()
                .map(|entry| Due { entry, there: true })
                .collect::<Vec<_>>();
            // Before another call finds them gone from `owed`: a retry meanwhile is told to try again.
            self.inner.settling(&due);
            due
        };
        check_left(&self.inner, folder, due);
    }

    /// A queue that is stopped from the start: no thread, no store, no records; every job is
    /// refused. What a server that is stopping hands a late request instead of a new queue.
    pub fn closed(
        runner: Arc<dyn CommandRunner>,
        fetcher: Arc<dyn Fetcher>,
        hooks: Arc<dyn Hooks>,
    ) -> Arc<Self> {
        let (tx, _) = crossbeam_channel::unbounded();
        Arc::new(Self {
            inner: Arc::new(Inner {
                runner,
                fetcher,
                hooks,
                runs: Mutex::new(Vec::new()),
                runs_changed: Condvar::new(),
                tasks_changed: Condvar::new(),
                current: Mutex::new(None),
                clock: Mutex::new(None),
                live: Mutex::new(None),
                run_log_seq: Mutex::new(HashMap::new()),
                task_log_seq: Mutex::new(HashMap::new()),
                cancelled: Mutex::new(HashSet::new()),
                stores: Mutex::new(Stores::default()),
                persist_lock: Mutex::new(()),
                admit: Mutex::new(()),
                stop: AtomicBool::new(true),
                exiting: AtomicBool::new(true),
                tasks: Mutex::new(Vec::new()),
                ledger: Ledger::memory(),
                settling: Mutex::new(HashSet::new()),
                settled: Condvar::new(),
            }),
            tx,
            thread: Mutex::new(None),
        })
    }

    /// The queue was stopped ([`Self::shutdown`], [`Self::stop_for_exit`], [`Self::closed`]).
    pub fn stopped(&self) -> bool {
        self.inner.stop.load(Ordering::SeqCst)
    }

    /// The `runs.json` the queue keeps (None = memory only).
    pub fn store(&self) -> Option<PathBuf> {
        self.inner.stores.lock_recover().runs.clone()
    }

    /// Keep the runs in `store` (and `tasks.json` beside it) from now on: the records shown
    /// become that folder's (loaded like at start); the old folder's files stay where they are.
    /// The new folder's lock is taken before the old one is let go. A folder that is not there becomes
    /// the store too, and jobs are refused until it is ([`Self::refresh`]): the old folder must not
    /// get the records of jobs whose files go to the new one. `Ok(false)` when it already
    /// is the store; refused while a run or task is queued or running (its records belong to the
    /// old folder), and when another process's queue owns the new folder (the queue stays where
    /// it is).
    pub fn set_store(&self, store: &Path) -> Result<bool, String> {
        let _order = self.inner.persist_lock.lock_recover();
        let mut runs = self.inner.runs.lock_recover();
        let mut tasks = self.inner.tasks.lock_recover();
        let mut stores = self.inner.stores.lock_recover();
        if stores.runs.as_deref() == Some(store) {
            return Ok(false);
        }
        if self.stopped() {
            return Err(STOPPED.into());
        }
        if runs.iter().any(|r| r.state.is_busy()) || tasks.iter().any(|r| r.state.is_busy()) {
            return Err(
                "a training run, import or auto-label job is queued or running; wait for it or \
                 cancel it first"
                    .into(),
            );
        }
        let opened = Stores::open(
            Some(store.to_path_buf()),
            Duration::ZERO,
            self.inner.ledger.data_root(),
        );
        if let Some(dir) = opened.stores.guest_dir() {
            return Err(guest_refusal(&dir));
        }
        opened.warn_away();
        let save = (opened.runs_changed, opened.tasks_changed);
        // The old folder's lock goes with the old stores, after the new one was taken.
        (*stores, *runs, *tasks) = (opened.stores, opened.runs, opened.tasks);
        drop((stores, tasks, runs));
        // `_order` is held: no other write can come between.
        self.inner.save_opened(save.0, save.1);
        self.inner.notify_all();
        Ok(true)
    }

    /// Asked before every job and removal, with no lock held that a page waits for: why the training
    /// folder cannot be used now, a drive that went since included. One that is back is opened first
    /// ([`Self::refresh`]).
    fn folder_there(&self) -> Result<(), String> {
        self.refresh();
        match self.inner.store_problem() {
            Some(why) => Err(why),
            None => Ok(()),
        }
    }

    /// Queue a run ([`Self::enqueue_all`] of one); returns its id.
    pub fn enqueue(&self, job: TrainJob) -> Result<String, String> {
        let id = job.id.clone();
        self.enqueue_all(vec![job]).map(|_| id)
    }

    /// Queue `jobs` in their order, all or none; returns their ids. Everything that refuses one of
    /// them ([`refuse_batch`] too) is asked before the first is recorded, and `admit` is held until
    /// the last is with the queue's thread. Without that thread every one still waiting fails.
    pub fn enqueue_all(&self, jobs: Vec<TrainJob>) -> Result<Vec<String>, String> {
        let ids: Vec<String> = jobs.iter().map(|j| j.id.clone()).collect();
        if ids.is_empty() {
            return Ok(ids);
        }
        let _admit = self.inner.admit.lock_recover();
        self.folder_there()?;
        {
            let mut runs = self.inner.runs.lock_recover();
            // Under the runs lock: a stop that comes later finds these records and marks them.
            if self.stopped() {
                return Err(STOPPED.into());
            }
            // Under the runs lock too: a store move cannot come between the check and the push.
            self.inner.refuse_unowned()?;
            refuse_batch(&runs, &jobs)?;
            // Never dropped: a run owns its folder and model, which only Remove deletes.
            runs.extend(jobs.iter().map(RunRecord::new));
        }
        self.inner.persist();
        self.inner.runs_changed.notify_all();
        let sent = jobs
            .into_iter()
            .all(|j| self.tx.send(Msg::Job(Box::new(j))).is_ok());
        if !sent {
            self.inner.fail_queued(&ids);
            return Err(match ids.len() {
                1 => THREAD_GONE.into(),
                n => format!(
                    "the training thread has stopped, so these {n} runs failed; restart the \
                     service and queue them again"
                ),
            });
        }
        Ok(ids)
    }

    /// [`check_left`] of the entry `e`, whose run's folder was there just before.
    #[cfg(test)]
    pub(super) fn check_one(&self, folder: &Path, e: ledger::Entry) {
        let due = vec![Due {
            entry: e,
            there: true,
        }];
        self.inner.settling(&due);
        check_left(&self.inner, folder.to_path_buf(), due);
    }

    /// Block until the start has checked what run `id` left ([`settle_open`]): for a command, whose
    /// queue ends with it.
    pub fn wait_settled(&self, id: &str) {
        let mut settling = self.inner.settling.lock_recover();
        while settling.contains(id) {
            settling = self
                .inner
                .settled
                .wait(settling)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The record of the failed run `job` would export again, or why it cannot as the queue
    /// stands.
    fn retryable<'a>(
        &self,
        runs: &'a mut [RunRecord],
        job: &TrainJob,
    ) -> Result<&'a mut RunRecord, String> {
        let id = &job.id;
        if self.stopped() {
            return Err(STOPPED.into());
        }
        self.inner.refuse_unowned()?;
        if runs
            .iter()
            .any(|r| r.state.is_busy() && same_model_name(&r.name, &job.name))
        {
            return Err(format!(
                "a run training {} is already queued or running",
                job.name
            ));
        }
        let Some(r) = runs.iter_mut().find(|r| r.id == *id) else {
            return Err(format!("no run {id}"));
        };
        if r.state != RunState::Failed {
            return Err(format!("run {id} is {}, not failed", r.describe()));
        }
        match run_in_use(r) {
            Some(why) => Err(why),
            None => Ok(r),
        }
    }

    /// The checkpoint the ledger has for the retry `job` and where it is, compared with the disk
    /// now; or why it is not loaded. Hashes it: no lock of the queue is held.
    fn kept_checkpoint(&self, job: &TrainJob) -> Result<(ledger::Checkpoint, PathBuf), String> {
        let (id, family) = (&job.id, job.request.recipe.family);
        let folder = self
            .inner
            .training_folder(&job.run_dir)
            .filter(|f| super::retry::is_run_dir(&job.run_dir, id, f))
            .ok_or_else(|| {
                format!(
                    "{} is not the folder of run {id} under the training folder, so nothing in it \
                     is loaded; train it again",
                    job.run_dir.display()
                )
            })?;
        // Before the ledger is read: a run that is not in here any more has its answer there.
        if self.inner.settling.lock_recover().contains(id) {
            return Err(format!("the checkpoint of run {id} {CHECKING}"));
        }
        let entries = self
            .inner
            .ledger
            .entries()
            .map_err(|e| format!("{e}. Without it no checkpoint is loaded"))?;
        let kept = ledger::kept(&entries, id, &folder, family)?.clone();
        let work = super::retry::work_dir(&job.run_dir);
        let path = kept
            .verify(family.trainer(), &work, &self.inner.stop)
            .map_err(|e| {
                if self.stopped() {
                    STOPPED.into()
                } else {
                    format!("{e:#}")
                }
            })?;
        Ok((kept, path))
    }

    /// Queue the export of a failed run's checkpoint ([`super::retry::plan_retry`]) on its own
    /// record: same id, folder and history. Refused unless the training ledger has the run as
    /// failed with exactly the checkpoint that is there ([`super::ledger`]), whatever the record
    /// says. A cancelled retry goes back to the failure it came from.
    pub fn enqueue_retry(&self, mut job: TrainJob) -> Result<String, String> {
        let id = job.id.clone();
        if job.export_only.is_none() {
            return Err(format!("the job of run {id} trains, it is no export retry"));
        }
        self.folder_there()?;
        // Asked before the hash as well as after it: a refusal should not take that long.
        self.retryable(&mut self.inner.runs.lock_recover(), &job)?;
        let (kept, path) = self.kept_checkpoint(&job)?;
        if let Some(x) = job.export_only.as_mut() {
            (x.kept, x.checkpoint) = (Some(kept), path);
        }
        let _admit = self.inner.admit.lock_recover();
        let before;
        {
            let mut runs = self.inner.runs.lock_recover();
            let r = self.retryable(&mut runs, &job)?;
            before = (r.percent, std::mem::take(&mut r.detail), r.finished.take());
            r.state = RunState::Queued;
            r.retrying = true;
            r.percent = 0;
        }
        self.inner.persist();
        self.inner.runs_changed.notify_all();
        if self.tx.send(Msg::Job(Box::new(job))).is_err() {
            // Back to the failure it was, its checkpoint still there to retry.
            let (percent, detail, finished) = before;
            self.inner.update_persist(&id, |r| {
                if r.state == RunState::Queued {
                    r.state = RunState::Failed;
                    r.retrying = false;
                    r.percent = percent;
                    r.detail = detail;
                    r.finished = finished;
                }
            });
            return Err(THREAD_GONE.into());
        }
        Ok(id)
    }

    /// Queue an import or auto-label task (after the runs and tasks queued before it).
    pub fn enqueue_task(&self, task: Box<dyn Task>) -> Result<String, String> {
        self.enqueue_task_unless(task, &|_| None)
            .map_err(|e| match e {
                NotQueued::Refused(m) | NotQueued::Failed(m) => m,
            })
    }

    /// [`Self::enqueue_task`], unless `refuse` answers a reason for the task list as it stands.
    /// `refuse` runs under the list's own lock, so no other enqueue comes between its decision
    /// and the queueing: two starts of a job that runs one at a time (the dataset check) cannot
    /// both pass. `refuse` gets the records only; it must take no lock of this queue.
    pub fn enqueue_task_unless(
        &self,
        task: Box<dyn Task>,
        refuse: &dyn Fn(&[TaskRecord]) -> Option<String>,
    ) -> Result<String, NotQueued> {
        let id = task.id().to_string();
        let _admit = self.inner.admit.lock_recover();
        self.folder_there().map_err(NotQueued::Failed)?;
        {
            let mut tasks = self.inner.tasks.lock_recover();
            if self.stopped() {
                return Err(NotQueued::Failed(STOPPED.into()));
            }
            self.inner.refuse_unowned().map_err(NotQueued::Failed)?;
            if let Some(why) = refuse(&tasks) {
                return Err(NotQueued::Refused(why));
            }
            if tasks.iter().any(|r| r.id == id) {
                return Err(NotQueued::Failed(format!("job {id} exists")));
            }
            tasks.push(TaskRecord::new(task.as_ref(), now()));
            task::cap_finished(&mut tasks);
        }
        self.inner.persist_tasks();
        self.inner.tasks_changed.notify_all();
        if self.tx.send(Msg::Task(task)).is_err() {
            self.inner.update_persist_task(&id, |r| {
                if r.state == RunState::Queued {
                    r.state = RunState::Failed;
                    r.error = Some(THREAD_GONE.into());
                    r.finished = Some(now());
                }
            });
            return Err(NotQueued::Failed(THREAD_GONE.into()));
        }
        Ok(id)
    }

    /// Put `r` in the task list as it is (replacing the record of its id): page tests show
    /// busy jobs without running one.
    #[cfg(test)]
    pub(crate) fn put_task_record(&self, r: TaskRecord) {
        let mut tasks = self.inner.tasks.lock_recover();
        tasks.retain(|t| t.id != r.id);
        tasks.push(r);
        drop(tasks);
        self.inner.tasks_changed.notify_all();
    }

    /// The import and auto-label records.
    pub fn tasks(&self) -> Vec<TaskRecord> {
        self.inner.tasks.lock_recover().clone()
    }

    pub fn get_task(&self, id: &str) -> Option<TaskRecord> {
        self.inner
            .tasks
            .lock_recover()
            .iter()
            .find(|r| r.id == id)
            .cloned()
    }

    /// Block until task `id` is no longer busy or `timeout` passes.
    pub fn wait_task(&self, id: &str, timeout: Duration) -> Option<TaskRecord> {
        self.wait_task_logged(id, timeout).map(|(r, _)| r)
    }

    /// [`Self::wait_task`] with the number of log lines pushed to the task so far, read with the
    /// record (for [`LogFollower::new_lines`]).
    pub fn wait_task_logged(&self, id: &str, timeout: Duration) -> Option<(TaskRecord, u64)> {
        let deadline = Instant::now() + timeout;
        let mut tasks = self.inner.tasks.lock_recover();
        loop {
            let r = tasks.iter().find(|r| r.id == id).cloned();
            let seq = || {
                self.inner
                    .task_log_seq
                    .lock_recover()
                    .get(id)
                    .copied()
                    .unwrap_or(0)
            };
            if r.as_ref().is_none_or(|r| !r.state.is_busy()) {
                return r.map(|r| (r, seq()));
            }
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                return r.map(|r| (r, seq()));
            };
            tasks = self
                .inner
                .tasks_changed
                .wait_timeout(tasks, left.min(Duration::from_secs(1)))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    /// Cancel a queued or running run or task; returns whether there was one. The queued tasks
    /// that follow a cancelled task ([`Task::after`]) are cancelled with it. A guest
    /// ([`Self::foreign_owner`]) cancels nothing: the jobs it shows are another process's.
    pub fn cancel(&self, id: &str) -> bool {
        if self.foreign_owner() {
            return false;
        }
        if let Some(st) = self.get_task(id).map(|r| r.state) {
            let done = match st {
                RunState::Queued => self.cancel_queued_task(id, None),
                RunState::Running | RunState::Paused => self.flag_current(id),
                _ => false,
            };
            if done {
                self.cancel_followers(id);
            }
            return done;
        }
        let Some(st) = self.get_bare(id).map(|r| r.state) else {
            return false;
        };
        match st {
            RunState::Queued => self.cancel_queued_run(id),
            RunState::Running | RunState::Paused => self.flag_current(id),
            _ => false,
        }
    }

    /// Cancel a run read as queued. The queue may have started it since: then it is the running
    /// run that must stop, and only it may change its record ([`Self::flag_current`]).
    pub(super) fn cancel_queued_run(&self, id: &str) -> bool {
        self.inner.cancelled.lock_recover().insert(id.to_string());
        let mut queued = false;
        self.inner.update_persist(id, |r| {
            if r.state == RunState::Queued {
                queued = true;
                r.state = if r.retrying {
                    RunState::Failed
                } else {
                    RunState::Cancelled
                };
                r.retrying = false;
                r.finished = Some(now());
            }
        });
        queued || self.cancel_started(id)
    }

    /// The job `id` left the queue while it was being cancelled: drop the mark that was for the
    /// queue, or a later job of that id would be skipped, and stop the job. `current` is set before
    /// a job turns Running, so a running job is found; a finished one answers false.
    fn cancel_started(&self, id: &str) -> bool {
        self.inner.cancelled.lock_recover().remove(id);
        self.flag_current(id)
    }

    /// Mark the queued task `id` Cancelled (with `summary`) and drop it when the worker gets it.
    fn cancel_queued_task(&self, id: &str, summary: Option<String>) -> bool {
        self.inner.cancelled.lock_recover().insert(id.to_string());
        let mut queued = false;
        self.inner.update_persist_task(id, |r| {
            if r.state == RunState::Queued {
                queued = true;
                r.state = RunState::Cancelled;
                r.summary = summary;
                r.finished = Some(now());
            }
        });
        queued || self.cancel_started(id)
    }

    /// Cancel the queued tasks that follow `id`, and the ones that follow those.
    fn cancel_followers(&self, id: &str) {
        let mut todo = vec![id.to_string()];
        while let Some(dep) = todo.pop() {
            let kind = self.get_task(&dep).map_or("task", |r| r.kind.as_str());
            let followers: Vec<String> = self
                .inner
                .tasks
                .lock_recover()
                .iter()
                .filter(|r| r.state == RunState::Queued && r.after.as_deref() == Some(&dep))
                .map(|r| r.id.clone())
                .collect();
            for f in followers {
                let why = format!("not run: the {kind} it follows was cancelled");
                let _ = self.cancel_queued_task(&f, Some(why));
                todo.push(f);
            }
        }
    }

    /// Set the cancel flag of the running job `id` (a paused one is resumed by its runner
    /// to be stopped).
    fn flag_current(&self, id: &str) -> bool {
        let cur = self.inner.current.lock_recover();
        match cur.as_ref() {
            Some(c) if c.id == id => {
                c.cancel.store(true, Ordering::Relaxed);
                true
            }
            _ => false,
        }
    }

    /// Finish the running run `id` after its current epoch, exporting its best one: writes the
    /// stop file the trainer checks after each epoch ([`super::job::stop_file`]); a paused run is
    /// resumed first. Refused (with the reason) unless `id` is the run on the queue's thread in
    /// its training stage.
    pub fn finish(&self, id: &str) -> Result<String, String> {
        let Some(r) = self.get_bare(id) else {
            return Err(if self.get_task(id).is_some() {
                format!("{id} is an import or auto-label job; only a training run can finish early")
            } else {
                format!("no run {id}")
            });
        };
        if !r.state.is_active() {
            return Err(format!(
                "run {id} is {}; only a running run can finish early",
                r.describe()
            ));
        }
        if r.retrying {
            return Err(format!("run {id} is exporting its best checkpoint"));
        }
        if r.stage != Some(TrainStage::Train) {
            return Err(format!(
                "run {id} is not training yet ({}); cancel it instead, or wait for its training \
                 stage",
                r.stage.map_or("starting", |s| s.label())
            ));
        }
        let p = r.progress.as_ref();
        if let Some(t) = p.and_then(TrainProgress::stop_text) {
            return Err(format!("run {id} already stopped training: {t}"));
        }
        if p.is_some_and(|p| p.phase.is_some()) {
            return Err(format!("run {id} has finished training and is exporting"));
        }
        let cancelling = {
            let cur = self.inner.current.lock_recover();
            match cur.as_ref().filter(|c| c.id == id) {
                Some(c) => c.cancel.load(Ordering::Relaxed),
                None => return Err(format!("run {id} is not the running job")),
            }
        };
        if cancelling {
            return Err(format!("run {id} is being cancelled"));
        }
        // Never made in its drive's place.
        if !r.run_dir.is_dir() {
            return Err(format!(
                "the folder of run {id} is not there ({}); connect its drive",
                r.run_dir.display()
            ));
        }
        let path = super::job::stop_file(&r.run_dir);
        let written = path
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&path, now()));
        if let Err(e) = written {
            return Err(format!(
                "cannot write the stop request {}: {e}",
                path.display()
            ));
        }
        if r.state == RunState::Paused {
            self.resume(id);
        }
        tracing::info!(run = %id, "finish requested");
        Ok(format!(
            "Finishing {id} after the current epoch; its best epoch is exported, installed and \
             benchmarked."
        ))
    }

    /// Pause the running run or task `id` (see the module docs); false when it is not running
    /// (queued, already paused, finished, unknown).
    pub fn pause(&self, id: &str) -> bool {
        self.set_paused(id, true)
    }

    /// Continue the paused run or task `id`; false when it is not paused.
    pub fn resume(&self, id: &str) -> bool {
        self.set_paused(id, false)
    }

    /// Flip the current job `id` between Running and Paused. Under the `current` lock, so the
    /// flip cannot land after the worker finished the job (it clears `current` before writing
    /// the final state, which then overwrites Paused).
    fn set_paused(&self, id: &str, paused: bool) -> bool {
        let (from, to) = if paused {
            (RunState::Running, RunState::Paused)
        } else {
            (RunState::Paused, RunState::Running)
        };
        let cur = self.inner.current.lock_recover();
        let Some(c) = cur.as_ref().filter(|c| c.id == id) else {
            return false;
        };
        if c.cancel.load(Ordering::Relaxed) {
            return false;
        }
        let mut flipped = false;
        let mut flip = |state: &mut RunState| {
            if *state == from {
                *state = to;
                flipped = true;
            }
        };
        let is_task = self.inner.tasks.lock_recover().iter().any(|r| r.id == id);
        if is_task {
            self.inner.update_task(id, |r| flip(&mut r.state));
        } else {
            self.inner.update(id, |r| flip(&mut r.state));
        }
        if flipped {
            c.pause.store(paused, Ordering::Relaxed);
            self.inner.on_clock(|c| {
                if paused {
                    c.pause(Instant::now());
                } else {
                    c.resume(Instant::now());
                }
            });
        }
        drop(cur);
        if flipped {
            tracing::info!(job = %id, "{}", if paused { "paused" } else { "resumed" });
            if is_task {
                self.inner.persist_tasks();
            } else {
                self.inner.persist();
            }
        }
        flipped
    }

    /// Every run, with its epochs ([`history::attach`]).
    pub fn runs(&self) -> Vec<RunRecord> {
        let runs = self.inner.runs.lock_recover().clone();
        let live = self.inner.live.lock_recover().clone();
        runs.into_iter()
            .map(|r| attach_with(r, live.as_ref()))
            .collect()
    }

    /// Every run as stored, without its epochs: for readers that do not show them (the Jobs list,
    /// the storage card). A record of an older `runs.json` not migrated yet still holds its own.
    pub fn records(&self) -> Vec<RunRecord> {
        self.inner.runs.lock_recover().clone()
    }

    /// Every run as stored, each with its epochs shared rather than copied ([`history::share`]:
    /// the running job's live `Arc`, else the history file's cached one, the same `Arc` while the
    /// file is unchanged): for readers that only serialize the epochs (the page's poll). The
    /// records hold no history of their own.
    pub fn shown(&self) -> Vec<Shown> {
        let runs = self.inner.runs.lock_recover().clone();
        let live = self.inner.live.lock_recover().clone();
        runs.into_iter()
            .map(|r| share_with(r, live.as_ref()))
            .collect()
    }

    /// The epochs of run `id`, shared ([`Self::shown`]); None for no such run.
    pub fn history(&self, id: &str) -> Option<Arc<Vec<EpochPoint>>> {
        let r = self.get_bare(id)?;
        let live = self.inner.live.lock_recover().clone();
        Some(share_with(r, live.as_ref()).1)
    }

    /// How long job `id` has run and how long its step should still take; None unless it is the
    /// job on the queue's thread.
    pub fn timing(&self, id: &str) -> Option<JobTiming> {
        let clock = self.inner.clock.lock_recover();
        let (_, c) = clock.as_ref().filter(|(job, _)| job == id)?;
        Some(c.timing(Instant::now()))
    }

    /// Run `id`, with its epochs ([`history::attach`]).
    pub fn get(&self, id: &str) -> Option<RunRecord> {
        self.get_bare(id).map(|r| self.inner.with_history(r))
    }

    /// Run `id` as stored, without its epochs ([`Self::records`]).
    pub fn record(&self, id: &str) -> Option<RunRecord> {
        self.get_bare(id)
    }

    /// Run `id` as stored (no epochs): for the checks that read its state.
    fn get_bare(&self, id: &str) -> Option<RunRecord> {
        self.inner
            .runs
            .lock_recover()
            .iter()
            .find(|r| r.id == id)
            .cloned()
    }

    /// Run `act` while no run or task is queued or running and none can be queued (every enqueue
    /// waits for it), unless `refuse` answers a reason for the records as they stand. Refused with
    /// a message when the queue is busy (`refuse` is asked only when it is idle) or stopped.
    /// `refuse` must take no lock of this queue. `act` runs with no lock of the queue held but
    /// `admit`: it may use the queue (`set_store`), never enqueue, and may take its time (readers
    /// of the queue are not held up, only enqueues). Not refused while the training folder is not
    /// there: choosing another folder is one of these actions.
    pub fn while_idle<T>(
        &self,
        refuse: &IdleRule<'_>,
        act: impl FnOnce() -> T,
    ) -> Result<T, String> {
        let _admit = self.inner.admit.lock_recover();
        if self.stopped() {
            return Err(STOPPED.into());
        }
        self.inner.refuse_guest()?;
        if self.busy() {
            return Err(
                "a training run, import or auto-label job is queued or running; wait for it or \
                 cancel it first"
                    .into(),
            );
        }
        let runs = self.inner.runs.lock_recover().clone();
        let tasks = self.inner.tasks.lock_recover().clone();
        if let Some(why) = refuse(&runs, &tasks) {
            return Err(why);
        }
        drop((runs, tasks));
        Ok(act())
    }

    /// A run or task is queued or running.
    pub fn busy(&self) -> bool {
        self.inner
            .runs
            .lock_recover()
            .iter()
            .any(|r| r.state.is_busy())
            || self
                .inner
                .tasks
                .lock_recover()
                .iter()
                .any(|r| r.state.is_busy())
    }

    /// Forget the finished run `id` and delete its folder ([`super::retry::delete_run_files`]),
    /// in that order of checks: nothing is forgotten when the files cannot go. Refused while a
    /// training in another process holds the folder ([`run_in_use`]), whatever the record says.
    /// `admit` is held throughout: a retry of the run is queued only when the delete failed. An open
    /// ledger entry of the run is closed: nothing that is in its folder later is its checkpoint. Returns
    /// the record.
    pub fn remove_with_files(
        &self,
        id: &str,
        delete: impl FnOnce(&RunRecord) -> anyhow::Result<()>,
    ) -> Result<RunRecord, String> {
        let _admit = self.inner.admit.lock_recover();
        if self.stopped() {
            return Err(STOPPED.into());
        }
        self.folder_there()?;
        self.inner.refuse_unowned()?;
        let Some(r) = self.get_bare(id) else {
            return Err(format!("no run {id}"));
        };
        if r.state.is_busy() {
            return Err("the run is queued or running; cancel it first".into());
        }
        if let Some(why) = run_in_use(&r) {
            return Err(why);
        }
        delete(&r).map_err(|e| {
            format!(
                "the files of run {id} could not be deleted: {e:#}. The run stays in the list; \
                 close what uses them and try again"
            )
        })?;
        if let Some(folder) = self.inner.training_folder(&r.run_dir) {
            self.inner
                .stores
                .lock_recover()
                .owed
                .retain(|e| e.run != id);
            if let Err(e) = self.inner.ledger.close(id, &folder) {
                tracing::error!(run = %id, "the removal of the run was not written to the training ledger ({e:#})");
            }
        }
        self.remove(id)?;
        Ok(r)
    }

    /// Forget a finished run or task (its files stay). Refused once the queue stopped: its
    /// files are no longer written, so the record would come back.
    pub fn remove(&self, id: &str) -> Result<(), String> {
        if self.stopped() {
            return Err(STOPPED.into());
        }
        self.folder_there()?;
        self.inner.refuse_unowned()?;
        {
            let mut tasks = self.inner.tasks.lock_recover();
            if let Some(i) = tasks.iter().position(|r| r.id == id) {
                if tasks.get(i).is_some_and(|r| r.state.is_busy()) {
                    return Err("the job is queued or running; cancel it first".into());
                }
                tasks.remove(i);
                drop(tasks);
                self.inner.persist_tasks();
                return Ok(());
            }
        }
        let mut runs = self.inner.runs.lock_recover();
        match runs.iter().position(|r| r.id == id) {
            Some(i) if runs.get(i).is_some_and(|r| r.state.is_busy()) => {
                Err("the run is queued or running; cancel it first".into())
            }
            Some(i) => {
                let gone = runs.remove(i);
                drop(runs);
                self.inner.persist();
                history::forget(&history::history_path(&gone.run_dir));
                Ok(())
            }
            None => Err(format!("no run {id}")),
        }
    }

    /// Block until `id` is no longer busy or `timeout` passes.
    pub fn wait(&self, id: &str, timeout: Duration) -> Option<RunRecord> {
        self.wait_logged(id, timeout).map(|(r, _)| r)
    }

    /// [`Self::wait`] with the number of log lines pushed to the run so far, read with the
    /// record (for [`LogFollower::new_lines`]).
    pub fn wait_logged(&self, id: &str, timeout: Duration) -> Option<(RunRecord, u64)> {
        let deadline = Instant::now() + timeout;
        let mut runs = self.inner.runs.lock_recover();
        loop {
            let r = runs.iter().find(|r| r.id == id).cloned();
            let done = r.as_ref().is_none_or(|r| !r.state.is_busy());
            if done || Instant::now() >= deadline {
                let seq = self
                    .inner
                    .run_log_seq
                    .lock_recover()
                    .get(id)
                    .copied()
                    .unwrap_or(0);
                drop(runs);
                return r.map(|r| (self.inner.with_history(r), seq));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            runs = self
                .inner
                .runs_changed
                .wait_timeout(runs, left.min(Duration::from_secs(1)))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    /// Stop: the running run is cancelled (its processes killed), the thread joined, and the
    /// folder let go (`Inner::forget_stores`): its records stay readable in memory, its files
    /// are the next queue's.
    pub fn shutdown(&self) {
        self.inner.stop.store(true, Ordering::SeqCst);
        if let Some(c) = self.inner.current.lock_recover().as_ref() {
            c.cancel.store(true, Ordering::Relaxed);
        }
        let _ = self.tx.send(Msg::Stop);
        if let Some(h) = self.thread.lock_recover().take() {
            let _ = h.join();
        }
        self.inner.forget_stores();
    }

    /// Stop for the process's exit (see the module docs): queued jobs are written as interrupted,
    /// the running one has its process tree killed and is recorded as interrupted with its files
    /// kept, and the thread is waited for until `deadline`. Past it the thread is left behind
    /// (its record is written as interrupted now) and the queue writes nothing again. Returns
    /// whether the thread ended in time. Idempotent.
    pub fn stop_for_exit(&self, deadline: Instant) -> bool {
        // `exiting` before the cancel flag: the job that sees the cancel sees why.
        self.inner.exiting.store(true, Ordering::SeqCst);
        self.inner.stop.store(true, Ordering::SeqCst);
        let queued = self.inner.interrupt_where(|s| s == RunState::Queued);
        let running = self.inner.current.lock_recover().as_ref().map(|c| {
            c.cancel.store(true, Ordering::SeqCst);
            c.id.clone()
        });
        let _ = self.tx.send(Msg::Stop);
        let thread = self.thread.lock_recover().take();
        let ended = thread.is_none_or(|h| join_within(h, deadline, "training").is_ok());
        if !ended {
            tracing::warn!(
                job = running.as_deref().unwrap_or("-"),
                "the training queue did not stop in time; its job is recorded as interrupted \
                 and ends with the process"
            );
            self.inner.interrupt_where(RunState::is_busy);
        }
        self.inner.forget_stores();
        if running.is_some() || queued > 0 {
            tracing::info!(
                job = running.as_deref().unwrap_or("-"),
                queued,
                "training queue stopped for exit; interrupted jobs keep their files"
            );
        }
        ended
    }

    /// End the queue's thread without stopping the queue: what a thread that died leaves, for
    /// the tests of the enqueue paths that find no thread.
    #[cfg(test)]
    pub(crate) fn end_thread_only(&self) {
        let _ = self.tx.send(Msg::Stop);
        if let Some(h) = self.thread.lock_recover().take() {
            let _ = h.join();
        }
    }
}

impl Drop for TrainingService {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// The dataset folders (`<run>/data`) of the runs of `job`'s comparison group that started before
/// it (not queued, not `job`), in queue order: where an identical dataset may already be
/// ([`super::dataset::write_reusing`] checks that it is, file by file). Empty without a group, and
/// for an export retry (it writes no dataset). Pure.
pub fn group_data_dirs(records: &[RunRecord], job: &TrainJob) -> Vec<PathBuf> {
    let Some(group) = job.request.compare_group.as_deref() else {
        return Vec::new();
    };
    if job.export_only.is_some() {
        return Vec::new();
    }
    records
        .iter()
        .filter(|r| {
            r.id != job.id
                && r.state != RunState::Queued
                && r.request.compare_group.as_deref() == Some(group)
                && r.run_dir != job.run_dir
        })
        .map(|r| r.run_dir.join("data"))
        .collect()
}

fn worker_loop(inner: &Inner, rx: &Receiver<Msg>) {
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

/// The start of a training, on the ledger: its training folder, for [`record_end`]. None for an
/// export retry (it never writes there), and for a run that could not be recorded: it trains, but
/// has no Retry export.
fn record_start(inner: &Inner, job: &TrainJob) -> Option<PathBuf> {
    if job.export_only.is_some() {
        return None;
    }
    let folder = inner
        .training_folder(&job.run_dir)
        .filter(|f| super::retry::is_run_dir(&job.run_dir, &job.id, f));
    let Some(folder) = folder else {
        tracing::warn!(
            run = %job.id,
            "{} is not this run's folder under the training folder: it gets no Retry export",
            job.run_dir.display()
        );
        return None;
    };
    match inner
        .ledger
        .open(&job.id, &folder, job.request.recipe.family)
    {
        Ok(true) => Some(folder),
        Ok(false) => {
            tracing::warn!(run = %job.id, "the training ledger has this run already: it gets no Retry export");
            None
        }
        Err(e) => {
            tracing::error!(run = %job.id, "the training ledger was not written ({e:#}): if this run fails, it gets no Retry export");
            None
        }
    }
}

/// The end of a training, on the ledger: closed when it finished or was cancelled, failed with the
/// hash of what it left. A run ended by the process's stop stays open: the next start settles it
/// ([`settle_open`]). So does one whose drive went, until the drive is back ([`Inner::drive_went`]);
/// what is changed on the drive meanwhile is trusted (the owner's decision of 2026-12-25). On the
/// queue's thread, no lock of the queue held.
fn record_end(
    inner: &Inner,
    job: &TrainJob,
    folder: &Path,
    result: &Result<RunOutcome, TrainError>,
) {
    let family = job.request.recipe.family;
    let exiting = inner.exiting.load(Ordering::SeqCst);
    let done = match result {
        Ok(_) => inner.ledger.close(&job.id, folder),
        Err(e) if e.cancelled && !exiting => inner.ledger.close(&job.id, folder),
        Err(e) => {
            // None: a stop, before the hash or during it.
            let look = || {
                if exiting {
                    return None;
                }
                let work = super::retry::work_dir(&job.run_dir);
                ledger::read_failed(&job.id, family.trainer(), &work, &inner.exiting)
            };
            // A run that trained had its folder. One that did not has no checkpoint.
            let had = trained(e.stage);
            let left = match look_at(folder, inner.ledger.data_root(), &job.id, had, look) {
                Looked::Left(left) => left,
                Looked::Stopped => return,
                Looked::DriveWent { unreadable } => {
                    let entry = ledger::Entry {
                        run: job.id.clone(),
                        folder: folder.to_path_buf(),
                        family,
                        state: ledger::State::Open,
                    };
                    return inner.drive_went(folder, entry, unreadable);
                }
            };
            inner.ledger.fail(&job.id, folder, left)
        }
    };
    if let Err(e) = done {
        tracing::error!(run = %job.id, "the end of the run was not written to the training ledger ({e:#}); the next start of the service does it");
    }
}

/// What [`look_at`] found.
enum Looked {
    /// The run left this.
    Left(Option<ledger::Checkpoint>),
    /// The queue stops.
    Stopped,
    /// The run's drive went. `unreadable`: its folder still seems to be there.
    DriveWent { unreadable: bool },
}

/// What the run `run` of the training folder `folder` left, by `read` ([`ledger::read_failed`]). `had`: its
/// folder was there before. When it is not there before or after the read, its drive went, and what was read
/// says nothing. Never in the default folder of the data root, where a missing run was deleted. (Files that
/// someone deletes by hand from a chosen folder just then look the same.)
fn look_at(
    folder: &Path,
    data_root: Option<&Path>,
    run: &str,
    had: bool,
    read: impl FnOnce() -> Option<Result<Option<ledger::Checkpoint>, ledger::Unreachable>>,
) -> Looked {
    let on_drive = had && super::is_chosen(folder, data_root);
    let dir = folder.join(run);
    let before = run_is_there(&dir);
    let left = read();
    if on_drive && !(before && run_is_there(&dir)) {
        return Looked::DriveWent { unreadable: false };
    }
    match left {
        None => Looked::Stopped,
        Some(Err(ledger::Unreachable)) if on_drive => Looked::DriveWent { unreadable: true },
        Some(left) => Looked::Left(left.unwrap_or_default()),
    }
}

#[cfg(test)]
thread_local! {
    /// How often this thread called [`settle_open`]: what its own thread writes comes at some later time.
    pub(super) static SETTLED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// An owner's start: the folder's runs whose ledger entries are still open (the process crashed or
/// stopped under them) become failed, with the hash of what they left ([`check_left`]). A start never
/// waits for that; until a run's turn came, its retry is refused ([`CHECKING`]). Nothing for a guest. A
/// run another process still trains keeps its open entry ([`STILL_RUNNING`]).
///
/// Without the folder's drive a checkpoint that is there would count as none for good. So every entry
/// stays open while the folder is not there ([`Stores::away`]), else the entry of each run that may be on
/// a drive ([`may_be_on_drive`]). They are owed ([`Stores::owed`]) until [`TrainingService::refresh`]
/// finds the drive, or a later start does. What is changed on the drive until then is trusted
/// (the owner's decision of 2026-12-25).
fn settle_open(inner: &Arc<Inner>) {
    #[cfg(test)]
    SETTLED.with(|n| n.set(n.get() + 1));
    let (store, away) = {
        let stores = inner.stores.lock_recover();
        if stores.guest {
            return;
        }
        (stores.runs.clone(), stores.away.is_some())
    };
    let Some(store) = store else { return };
    let folder = folder_of(&store);
    let open = match inner.ledger.unsettled(&folder) {
        Ok(v) => v,
        Err(e) => {
            tracing::error!("{e}. Until that is solved, no failed training run can be retried");
            return;
        }
    };
    let (due, owed) = if away {
        (Vec::new(), open)
    } else {
        due_and_owed(
            &folder,
            inner.ledger.data_root(),
            &inner.runs.lock_recover(),
            open,
        )
    };
    if !owed.is_empty() {
        tracing::warn!(
            "{} interrupted training run(s) are not in {}: their checkpoints are checked once the drive \
             with them is connected",
            owed.len(),
            folder.display()
        );
        inner.stores.lock_recover().owed = owed;
    }
    inner.settling(&due);
    check_left(inner, folder, due);
}

/// Whether the run `run` of the training folder `folder`, whose ledger entry is open, may be on a drive
/// that is not connected: its folder is missing, and `runs.json` does not list it either (`listed`,
/// [`is_listed`]). The folder may be there all the same: a mount point stays, and jobs can have written
/// records into it. Never in the default folder of the data root, where a missing run was deleted.
fn may_be_on_drive(folder: &Path, data_root: Option<&Path>, run: &str, listed: bool) -> bool {
    !listed && super::is_chosen(folder, data_root) && !run_is_there(&folder.join(run))
}

/// Whether `runs`, a folder's records, list the run `run` as one whose folder was there: when it is
/// missing now, it was deleted.
fn is_listed(runs: &[RunRecord], run: &str) -> bool {
    runs.iter()
        .any(|r| r.id == run && !r.drive_went && !left_unseen(r))
}

/// Whether the service's start has to start the queue on `store` for the ledger's open entries `open`:
/// one can be checked now, or the folder is not there and is to be opened once it is. Not for runs alone
/// that may be on a drive while their folder is there: the queue would own it from every start on, and
/// `train` commands would be refused, also when that drive never comes back.
pub fn start_settles(store: &Path, data_root: Option<&Path>, open: &[ledger::Entry]) -> bool {
    let folder = folder_of(store);
    if open.is_empty() || folder_problem(&folder, data_root).is_some() {
        return !open.is_empty();
    }
    let runs = task::read_records::<RunRecord>(store);
    open.iter()
        .any(|e| !may_be_on_drive(&folder, data_root, &e.run, is_listed(&runs, &e.run)))
}

/// An open ledger entry to check now ([`check_left`]).
struct Due {
    entry: ledger::Entry,
    /// The run's folder was there: when it is not any more, its drive went.
    there: bool,
}

/// `open`, the open entries of the folder `folder` with the records `runs`: those to check now and those
/// that wait for a drive ([`may_be_on_drive`]). A run another process still trains is in neither.
fn due_and_owed(
    folder: &Path,
    data_root: Option<&Path>,
    runs: &[RunRecord],
    open: Vec<ledger::Entry>,
) -> (Vec<Due>, Vec<ledger::Entry>) {
    let (mut due, mut owed) = (Vec::new(), Vec::new());
    for entry in open {
        let dir = folder.join(&entry.run);
        if may_be_on_drive(folder, data_root, &entry.run, is_listed(runs, &entry.run)) {
            owed.push(entry);
        } else if !matches!(busy::probe(&dir), busy::State::Live) {
            due.push(Due {
                there: run_is_there(&dir),
                entry,
            });
        }
    }
    (due, owed)
}

/// Hash what the runs `due` of `folder` left and write it to the ledger, on a thread of its own. Their
/// ids are in [`Inner::settling`] already. One not reached when the queue stops keeps its open entry, as
/// does one whose folder goes meanwhile ([`Inner::drive_went`]).
fn check_left(inner: &Arc<Inner>, folder: PathBuf, due: Vec<Due>) {
    if due.is_empty() {
        return;
    }
    /// The runs whose turn has not come. However the thread ends, nobody waits for them any more.
    struct Over(Arc<Inner>, Vec<String>);
    impl Over {
        fn reached(&mut self, run: &str) {
            self.1.retain(|r| r != run);
            self.0.settling.lock_recover().remove(run);
            self.0.settled.notify_all();
        }
    }
    impl Drop for Over {
        fn drop(&mut self) {
            let mut settling = self.0.settling.lock_recover();
            for run in &self.1 {
                settling.remove(run);
            }
            drop(settling);
            self.0.settled.notify_all();
        }
    }
    let mut over = Over(
        Arc::clone(inner),
        due.iter().map(|d| d.entry.run.clone()).collect(),
    );
    let spawned = std::thread::Builder::new()
        .name("training-ledger".into())
        .spawn(move || {
            let inner = Arc::clone(&over.0);
            for Due { entry: e, there } in due {
                let dir = folder.join(&e.run);
                let work = super::retry::work_dir(&dir);
                let read =
                    || ledger::read_failed(&e.run, e.family.trainer(), &work, &inner.stop);
                match look_at(&folder, inner.ledger.data_root(), &e.run, there, read) {
                    Looked::Stopped => return,
                    Looked::Left(left) => {
                        if let Err(x) = inner.ledger.fail(&e.run, &folder, left) {
                            tracing::error!(run = %e.run, "the training ledger was not written ({x:#}): restart the service to retry this run's export");
                        }
                        over.reached(&e.run);
                    }
                    Looked::DriveWent { unreadable } => {
                        // First: once it is owed again, a refresh may have it checked.
                        over.reached(&e.run);
                        inner.drive_went(&folder, e, unreadable);
                    }
                }
            }
        });
    if let Err(e) = spawned {
        tracing::error!(
            "checking the checkpoints of interrupted training runs did not start ({e}); restart the service to retry them"
        );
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
    if job.workers == super::job::Workers::Auto && job.past_runs.is_empty() {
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
            super::retry::sizes::forget();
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
        super::job::run_training_or_exit(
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
    // The run ended here: a marker a panic left unlocked ([`busy`]) is a crash's no more.
    if let busy::State::Crashed(claim) = busy::probe(&job.run_dir) {
        claim.finish();
    }
    drop(claimed);
    if result.is_err() {
        // Links to an earlier run's images may have been made, or deleted with its dataset.
        super::retry::sizes::forget();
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
        Err(e) if inner.exiting.load(Ordering::SeqCst) => {
            tracing::warn!(run = %id, "training interrupted: the service is stopping");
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
        Err(_) if inner.exiting.load(Ordering::SeqCst) => {
            tracing::warn!(job = %id, "{} interrupted: the service is stopping", t.kind().as_str());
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

#[cfg(test)]
mod tests;

#[cfg(test)]
mod run_state_tests {
    use super::RunState;

    #[test]
    fn as_str_is_the_serde_name_of_every_state() {
        let all = [
            RunState::Queued,
            RunState::Running,
            RunState::Paused,
            RunState::Done,
            RunState::Failed,
            RunState::Cancelled,
        ];
        // An exhaustive match: a new variant breaks this build until it is listed above.
        for s in all {
            match s {
                RunState::Queued
                | RunState::Running
                | RunState::Paused
                | RunState::Done
                | RunState::Failed
                | RunState::Cancelled => {}
            }
            assert_eq!(
                serde_json::to_string(&s).unwrap(),
                format!("\"{}\"", s.as_str())
            );
        }
    }
}
