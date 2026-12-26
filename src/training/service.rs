//! [`TrainingService`]: the queue of training runs. One thread runs one [`super::job::TrainJob`] at a time
//! ([`super::job::run_training`]), the rest wait; any run can be cancelled (a queued one is
//! dropped, a running one has its process tree killed). Every run's record ([`RunRecord`]: state,
//! stage, progress, log tail, dataset counts, the installed model, the benchmark) is kept in
//! memory and saved to `<training dir>/runs.json`, so the Train tab shows past runs after a
//! restart; a run that was queued or running when the process stopped is marked interrupted. A
//! damaged file is set aside, never written over ([`super::task::load_or_move_aside`]).
//! While idle the queue can move to another training folder ([`TrainingService::set_store`]).
//! Footage imports and auto-label runs ([`super::task::Task`]) go through the same queue and
//! thread (one GPU job at a time); their records are kept in `tasks.json`.
//!
//! One owner per folder. A queue writes its folder's files only while it holds the folder's
//! [`super::task::QueueLock`] (`.queue.lock`), from the moment that folder becomes its store until it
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
//! replaces what this queue read or wrote last ([`super::task::mark`]). Another file there is loaded first and
//! its records are added to the list (`Inner::merge_found`).
//!
//! What reaches the disk: a state or stage change at once, progress at most every
//! [`PROGRESS_SAVE_EVERY`] (a crash loses at most that much of the progress shown, never a state
//! change or a result), and a run's per-epoch metrics in its own `history.jsonl`, appended per
//! epoch ([`history`]); `runs.json` holds none of them. No run record is dropped (a run owns its
//! folder and model); `tasks.json` keeps the newest [`super::task::MAX_FINISHED_TASKS`] finished tasks.
//! A job's log tail grows only through [`push_log`], which also counts the lines in memory
//! (never in the files), so the CLI's `--verbose` ([`LogFollower`]) keeps following it once the
//! tail is full.
//!
//! The running job can be paused ([`TrainingService::pause`]): its helper processes (Python,
//! ffmpeg, run through the queue's [`CommandRunner`] wrapped in a [`crate::resources::export::PausableRunner`]) are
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
//! offers Retry export when there is a checkpoint), exactly as [`records::open_records`] marks a run a crash
//! left busy; queued runs and tasks are written that way at once. The running job is told first, because
//! that write can wait for the folder's drive. A run that had failed before the stop keeps its own
//! error. The thread is waited for until a deadline, then left behind, and the queue never writes its
//! files again (a later queue of the same process, after an in-process restart, owns them). A stopped queue
//! refuses new jobs without recording them; a job whose message cannot reach the thread is recorded as
//! failed, never left queued.
//!
//! The training ledger ([`super::ledger`], in the data root) alone decides whether a failed run may
//! export its checkpoint again. The queue's thread opens a run's entry before the training starts
//! and settles it once the run ended, before `runs.json` says so ([`settle::record_start`], [`settle::record_end`]):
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
//!
//! Its parts:
//! - `records`: a run's record, its log tail, and the readers of `runs.json` that never write;
//! - `store`: the folder's files, who owns them, and every save;
//! - `enqueue`: queueing runs, retries and tasks, and what refuses a batch or a retry;
//! - `worker`: the queue's thread, a job from its claim to its last record;
//! - `settle`: the queue's side of the training ledger;
//! - [`history`]: a run's epochs in its own file.
//!
//! This file has the queue itself (`Inner`, whose doc has the lock order), its start and stop, cancel,
//! finish and pause, what readers ask, and removing.

use super::eta::{JobClock, JobTiming};
use super::job::{Hooks, TrainStage};
use super::ledger::Ledger;
use super::progress::{EpochPoint, TrainProgress};
use super::task::TaskRecord;
use crate::resources::export::{CommandRunner, Fetcher};
use crate::sync::{LockExt, join_within};
use crossbeam_channel::Sender;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

mod enqueue;
pub mod history;
mod records;
mod settle;
mod store;
mod worker;

pub use enqueue::NotQueued;
pub(crate) use records::progress_text;
pub use records::{
    DatasetCounts, FINISHED_LOG_TAIL, LogFollower, PROGRESS_SAVE_EVERY, RUNS_FILE, RunRecord,
    RunState, STILL_RUNNING, Shown, Unlisted, group_data_dirs, load_bare_records, load_known,
    load_records, load_shown, new_run_id, progress_save_due, push_log, run_in_use,
    unlisted_run_dirs, unlisted_runs,
};
use records::{attach_with, now, share_with};
#[cfg(test)]
pub(super) use settle::SETTLED;
use settle::settle_open;
pub use settle::start_settles;
use store::Stores;
pub use store::{ForeignJobs, foreign_jobs_in, owner_refusal};
use worker::{Msg, worker_loop};

/// Log target of a job's child-process output lines (debug level). The text is fixed, wherever the
/// module lives: people search logs for it.
pub(crate) const CHILD_LOG_TARGET: &str = "blue_onyx_prism::training::child";

/// [`TrainingService::while_idle`]'s rule: why not, given the run and task records as they stand.
pub type IdleRule<'a> = dyn Fn(&[RunRecord], &[TaskRecord]) -> Option<String> + 'a;

/// Why a stopped queue takes no job.
const STOPPED: &str = "the training queue has stopped (the service is stopping or restarting); \
                       queue it again once the service is back";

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
    /// The runs [`settle::check_left`] has not hashed yet. A leaf lock.
    settling: Mutex<HashSet<String>>,
    /// Waited on with `settling` only ([`TrainingService::wait_settled`]).
    settled: Condvar,
}

/// The job on the queue's thread and its flags.
struct Current {
    id: String,
    cancel: Arc<AtomicBool>,
    /// Suspends the job's helper processes while set ([`crate::resources::export::PausableRunner`]).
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

impl Inner {
    fn update(&self, id: &str, f: impl FnOnce(&mut RunRecord)) {
        let mut runs = self.runs.lock_recover();
        if let Some(r) = runs.iter_mut().find(|r| r.id == id) {
            f(r);
        }
        drop(runs);
        self.runs_changed.notify_all();
    }

    /// Wake every waiter (a store move, a stop).
    fn notify_all(&self) {
        self.runs_changed.notify_all();
        self.tasks_changed.notify_all();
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

    /// The stage run `id`'s record is in.
    fn stage_of(&self, id: &str) -> Option<TrainStage> {
        self.runs
            .lock_recover()
            .iter()
            .find(|r| r.id == id)
            .and_then(|r| r.stage)
    }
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

    /// Put `r` in the list of runs as it is, like [`Self::put_task_record`].
    #[cfg(test)]
    pub(crate) fn put_run_record(&self, r: RunRecord) {
        let mut runs = self.inner.runs.lock_recover();
        runs.retain(|t| t.id != r.id);
        runs.push(r);
        drop(runs);
        self.inner.runs_changed.notify_all();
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
    /// that follow a cancelled task ([`super::task::Task::after`]) are cancelled with it. A guest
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

    /// Run `id` still shows as running, but has ended: what it left is being checked
    /// ([`settle::record_end`]), a minute for a large checkpoint. What to say then to a cancel, a pause or
    /// a finish, which come too late. (`current` is set before a run turns Running.)
    pub fn ending(&self, id: &str) -> Option<String> {
        let shown = self.get_bare(id).is_some_and(|r| r.state.is_active());
        let on_thread = self
            .inner
            .current
            .lock_recover()
            .as_ref()
            .is_some_and(|c| c.id == id);
        // A guest shows another process's runs, which are never on this thread.
        (shown && !on_thread && !self.foreign_owner()).then(|| {
            format!(
                "run {id} has ended, and the files it left are being checked; its result shows in a \
                 moment"
            )
        })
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
        if let Some(why) = self.ending(id) {
            return Err(why);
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

    /// Cancel the job on the queue's thread, whichever it is; its id.
    fn cancel_current(&self) -> Option<String> {
        self.inner.current.lock_recover().as_ref().map(|c| {
            c.cancel.store(true, Ordering::SeqCst);
            c.id.clone()
        })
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
        // First, because what follows writes to the training folder, whose drive may hang.
        let first = self.cancel_current();
        let queued = self.inner.interrupt_where(|s| s == RunState::Queued);
        // Again for a job that started in between: it is `current` before it stops being Queued.
        let running = self.cancel_current().or(first);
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

#[cfg(test)]
mod tests;
