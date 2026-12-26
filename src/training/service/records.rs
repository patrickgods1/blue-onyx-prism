//! A run as `runs.json` keeps it ([`RunRecord`], [`RunState`], its log tail and how often it is saved), what
//! an open or a stop makes of a busy one ([`open_records`], [`interrupt`]), and the readers that never write
//! ([`load_records`], [`load_known`], [`load_shown`], [`load_bare_records`], [`unlisted_runs`]). Also whether
//! a run is in use ([`run_in_use`]) and the data folders of the runs it is compared with ([`group_data_dirs`]).

use super::history;
use crate::storage::busy;
use crate::training::job::{
    BenchSummary, TrainJob, TrainOutput, TrainRequest, TrainStage, not_in_config,
};
use crate::training::progress::{EpochPoint, TrainProgress};
use crate::training::task;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// File of the run records in the training folder.
pub const RUNS_FILE: &str = "runs.json";

/// Log lines kept per run while it runs, and after it failed (the row's Log box shows why).
pub(super) const LOG_TAIL: usize = 60;
/// Log lines a run keeps on its record once it ended Done or Cancelled ([`trim_finished_log`]):
/// more than the row's Log box shows (6), and the full text is in `<run>/train.log`. Runs are
/// never dropped, so this is what each finished record costs `runs.json` from then on.
pub const FINISHED_LOG_TAIL: usize = 15;

/// Trim a run that ended Done or Cancelled to its last [`FINISHED_LOG_TAIL`] log lines; a failed
/// or busy run keeps its [`LOG_TAIL`].
pub(super) fn trim_finished_log(r: &mut RunRecord) {
    if matches!(r.state, RunState::Done | RunState::Cancelled) {
        let skip = r.log.len().saturating_sub(FINISHED_LOG_TAIL);
        r.log.drain(..skip);
    }
}
/// Characters of a child's line kept on a record.
pub(super) const LOG_LINE_CHARS: usize = 300;
/// Characters of a stage's detail kept on a record ([`detail_text`]).
pub(super) const DETAIL_CHARS: usize = 300;

/// A stage report's detail as a record keeps it: its first [`DETAIL_CHARS`] characters.
pub(super) fn detail_text(detail: &str) -> String {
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
    /// Running, with its helper processes suspended ([`super::TrainingService::pause`]).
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

/// Dataset counts of a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct DatasetCounts {
    pub classes: Vec<String>,
    pub train_images: usize,
    /// Unique training frames (0 in records of older versions).
    #[serde(default)]
    pub train_frames: usize,
    pub valid_images: usize,
    /// [`super::super::dataset::Stats::valid_groups`] (empty in records of older versions).
    #[serde(default)]
    pub valid_groups: Vec<String>,
    pub heldout_images: usize,
    pub heldout_dir: Option<PathBuf>,
    pub warnings: Vec<String>,
    /// [`super::super::dataset::BalanceReport::summary`] when the run balanced its training frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance_summary: Option<String>,
}

impl DatasetCounts {
    /// The counts of a prepared dataset (recorded when the job reports it).
    pub fn of(p: &super::super::dataset::Prepared) -> Self {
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
    /// The current default model on the same frames ([`super::super::job::Baseline`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<super::super::job::Baseline>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub finished: Option<String>,
    pub run_dir: PathBuf,
    /// Queued or running again to export its checkpoint ([`super::TrainingService::enqueue_retry`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub retrying: bool,
    /// What its training used: data loader workers, the machine, commit and RAM
    /// ([`super::super::workers::RunResources`]; None before the training stage and in records from
    /// before it was recorded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resources: Option<super::super::workers::RunResources>,
    /// Its folder was not there when its end was recorded, or could not be asked: its drive may have gone,
    /// and a `runs.json` saved in the drive's place that lists it does not say that it was deleted
    /// ([`super::settle::is_listed`]). Only of a run that trained ([`trained`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub drive_went: bool,
}

impl RunRecord {
    /// The metric that picks the run's best epoch: the progress' once it trains (a fall-back to
    /// mAP included), else the request's.
    pub fn select_metric(&self) -> super::super::recipe::SelectMetric {
        self.progress
            .as_ref()
            .filter(|p| p.settings.is_some())
            .map_or(
                self.request.recipe.select_metric,
                super::super::progress::TrainProgress::select_metric,
            )
    }

    pub(super) fn new(job: &TrainJob) -> Self {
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

pub(super) fn now() -> String {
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
pub(super) fn open_records(path: &Path) -> (task::Loaded<RunRecord>, bool) {
    let mut loaded = task::load_or_move_aside::<RunRecord>(path);
    let mut changed = false;
    for r in &mut loaded.records {
        changed |= end_busy(r);
    }
    (loaded, changed)
}

/// [`open_records`]'s rule for one record; whether it was busy.
pub(super) fn end_busy(r: &mut RunRecord) -> bool {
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
pub(super) fn trained(stage: Option<TrainStage>) -> bool {
    stage.is_some_and(|s| s.number() >= TrainStage::Train.number())
}

/// Nobody looked at the end of this run, which trained, whether its folder is there: the process crashed
/// under it.
pub(super) fn left_unseen(r: &RunRecord) -> bool {
    r.state.is_active() && trained(r.stage)
}

/// The run folder `dir` is there, with what the run had before it trained. The folder alone says nothing:
/// a trainer that outlives its drive makes it again, in the mount point.
pub(super) fn run_is_there(dir: &Path) -> bool {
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

/// A run the service stopped under (a crash read back at the next start, or
/// [`super::TrainingService::stop_for_exit`]): failed, saying how far it got and what to do; its files
/// stay (Retry export when it left a checkpoint).
pub(super) fn interrupt(r: &mut RunRecord) {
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

/// [`load_bare_records`] with each run's epochs ([`history::attach`]): the page before the queue
/// starts.
pub fn load_records(path: &Path) -> Vec<RunRecord> {
    let mut runs = load_bare_records(path);
    for r in &mut runs {
        history::attach(r, None);
    }
    runs
}

/// [`load_records`] from one read that also says what is not known ([`task::read_known`]): `train list`.
pub fn load_known(path: &Path) -> task::Known<RunRecord> {
    let mut known = task::read_known::<RunRecord>(path);
    end_abandoned(&mut known.records, path);
    for r in &mut known.records {
        history::attach(r, None);
    }
    known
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
    end_abandoned(&mut runs, path);
    runs
}

/// A reader's view of the busy records of `runs`, read from `path` ([`load_bare_records`]).
fn end_abandoned(runs: &mut [RunRecord], path: &Path) {
    if runs.iter().any(|r| r.state.is_busy()) && !task::queue_owned(&task::queue_lock_file(path)) {
        for r in runs.iter_mut().filter(|r| r.state.is_busy()) {
            if !matches!(busy::probe(&r.run_dir), busy::State::Live) {
                interrupt(r);
            }
        }
    }
}

/// Run folders no record names ([`unlisted_runs`]).
#[derive(Debug)]
pub struct Unlisted {
    pub dirs: Vec<PathBuf>,
    /// Why their records may exist all the same. Whoever shows the folders then does not say that they can go.
    /// None: `runs.json` was read whole, nothing was ever set aside, and no training uses one of them.
    pub unknown: Option<String>,
}

/// [`unlisted_run_dirs`] of the shown `records`, and whether it is known that these folders have no record:
/// `known` is what `runs.json` of `training_dir` holds now. `records` can be a queue's, which has none when
/// it could not read the file at its start. A record can also be in a queue's memory alone, when that queue
/// could not save the file: a training still shows by its run's busy marker.
pub fn unlisted_runs(
    training_dir: &Path,
    records: &[RunRecord],
    known: &task::Known<RunRecord>,
) -> Unlisted {
    let dirs = unlisted_run_dirs(training_dir, records);
    let file = training_dir.join(RUNS_FILE);
    let not_in_file = unlisted_run_dirs(training_dir, &known.records);
    let unknown = if known.unknown.is_some() {
        known.unknown.clone()
    } else if let Some(d) = dirs
        .iter()
        .find(|d| matches!(busy::probe(d), busy::State::Live))
    {
        Some(format!(
            "a training is using {}; look again when it has ended",
            d.display()
        ))
    } else if !known.there {
        Some(format!("{} is not there", file.display()))
    } else if dirs.iter().any(|d| !not_in_file.contains(d)) {
        Some(format!(
            "{} names some of them, but the list of runs does not; if that stays when no job is \
             running, restart the service",
            file.display()
        ))
    } else {
        None
    };
    Unlisted { dirs, unknown }
}

/// Folders of `training_dir` holding a run's files (`train.log` or `history.jsonl`) that no
/// record of `records` names, by folder or by run id: a run whose record was not saved, one removed from
/// the list with its files kept, or one an earlier version lost (two processes saving `runs.json` over each
/// other). Report only: nothing removes them.
pub fn unlisted_run_dirs(training_dir: &Path, records: &[RunRecord]) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(training_dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path())
        .filter(|p| {
            p.join(super::super::job::LOG_FILE).is_file() || p.join(history::HISTORY_FILE).is_file()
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

/// A run record without its epochs and the epochs, shared ([`super::TrainingService::shown`]).
pub type Shown = (RunRecord, Arc<Vec<EpochPoint>>);

/// `r` and its epochs, shared: `live`'s when it is that run's ([`history::share`]).
pub(super) fn share_with(mut r: RunRecord, live: Option<&(String, Arc<Vec<EpochPoint>>)>) -> Shown {
    let live = live.filter(|(id, _)| *id == r.id).map(|(_, h)| h);
    let h = history::share(&mut r, live);
    (r, h)
}

/// `r` with its epochs: `live`'s when it is that run's ([`history::attach`]).
pub(super) fn attach_with(
    mut r: RunRecord,
    live: Option<&(String, Arc<Vec<EpochPoint>>)>,
) -> RunRecord {
    let live = live.filter(|(id, _)| *id == r.id).map(|(_, h)| h);
    history::attach(&mut r, live);
    r
}

/// The dataset folders (`<run>/data`) of the runs of `job`'s comparison group that started before
/// it (not queued, not `job`), in queue order: where an identical dataset may already be
/// ([`super::super::dataset::write_reusing`] checks that it is, file by file). Empty without a group, and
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
