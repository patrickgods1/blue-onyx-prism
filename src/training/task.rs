//! Jobs of the training queue other than a training run: footage imports
//! ([`super::import`]), auto-label runs ([`super::autolabel`]), overlap checks
//! ([`super::overlaps`]) and dataset checks ([`TaskKind::Refine`]). They share the queue's one worker thread with the training runs ([`super::service::TrainingService`]), so a GPU or the
//! training environment is used by one job at a time, and each holds the cross-process
//! training lock (`tools/.train.lock`) while it runs. A [`Task`] reports numbered stages and
//! log lines; its [`TaskRecord`] (state, progress, log tail, result) is kept like a run's, in
//! `<training dir>/tasks.json`. A task can follow another ([`Task::after`]: an auto-label run
//! queued with its import): it runs only when that one finished as it needs
//! ([`Task::skip_reason`]), else it ends Cancelled with the reason as its summary.
//!
//! [`load_or_move_aside`] and [`save_file`] are how `tasks.json` and `runs.json` reach the disk: a
//! damaged file or a record this build cannot read is set aside as `<name>.corrupt-<time>` before
//! the next save could write over it ([`crate::json_aside`]'s policy, shared with the benchmark's
//! files). Each saved record carries a `format` ([`RECORD_FORMAT`]); the file stays a bare JSON
//! list, so an older build (which ignores unknown fields) still reads it.
//!
//! One owner per training folder. The queue that writes `runs.json` and `tasks.json` holds
//! [`QueueLock`] (`<training dir>/.queue.lock`, a zero-byte fs4 lock file that is never deleted)
//! for as long as that folder is its store, so the service and a `train` command never both write
//! the files (each would save its own list over the other's). Only the owner uses
//! [`load_or_move_aside`] and turns a busy record a crash left into an interrupted failure
//! ([`open_records`]). Every other reader ([`load_records`], [`read_records`]) only reads: the
//! file is never renamed, moved aside, copied or written, and a busy record is shown interrupted
//! only when its owner is provably gone ([`queue_owned`] is false).

use super::service::RunState;
use crate::resources::export::{CommandRunner, Fetcher};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

/// File of the task records in the training folder.
pub const TASKS_FILE: &str = "tasks.json";
/// Layout version of a `runs.json` / `tasks.json` record, the `format` key [`save_file`] writes
/// on each. Bumped only when an older build would misread a record of this one; a new field
/// keeps it. A record of a later format is set aside unread ([`load_or_move_aside`]); 0.2.0
/// wrote none, which is this format.
pub const RECORD_FORMAT: u32 = 1;
/// Finished task records kept in `tasks.json` (the oldest go first); queued and running ones are
/// always kept. A task owns no files the list is needed for.
pub const MAX_FINISHED_TASKS: usize = 200;

/// Drop the oldest finished records of `tasks` (in list order, which is queue order) past
/// [`MAX_FINISHED_TASKS`]; busy ones stay whatever their number.
pub fn cap_finished(tasks: &mut Vec<TaskRecord>) {
    let finished = tasks.iter().filter(|r| !r.state.is_busy()).count();
    let mut extra = finished.saturating_sub(MAX_FINISHED_TASKS);
    tasks.retain(|r| {
        if extra > 0 && !r.state.is_busy() {
            extra -= 1;
            false
        } else {
            true
        }
    });
}

/// What a task does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TaskKind {
    Import,
    Autolabel,
    Overlaps,
    /// The dataset check (cross-check by fold models): writes only refine suggestions
    /// ([`crate::collect::labels::refine`]).
    Refine,
}

impl TaskKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            TaskKind::Import => "import",
            TaskKind::Autolabel => "autolabel",
            TaskKind::Overlaps => "overlaps",
            TaskKind::Refine => "refine",
        }
    }

    /// What the task is called in a sentence, lower case: "import", "auto-label run", "overlap
    /// check", "refine check" (the one name of the Refine tab's job). Pages derive the capitalized and article forms from it; the job
    /// lists' short kind column is [`Self::label`].
    pub const fn noun(self) -> &'static str {
        match self {
            TaskKind::Import => "import",
            TaskKind::Autolabel => "auto-label run",
            TaskKind::Overlaps => "overlap check",
            TaskKind::Refine => "refine check",
        }
    }

    /// The kind column of the job lists (the Jobs tab, the Import and Auto-label tabs' task
    /// table): "Import", "Auto-label", "Overlap check", "Refine check" (named
    /// after the tab it runs from, as [`Self::noun`] is). Shorter than [`Self::noun`] ("Auto-label", not "Auto-label run"): a column, not a sentence.
    pub const fn label(self) -> &'static str {
        match self {
            TaskKind::Import => "Import",
            TaskKind::Autolabel => "Auto-label",
            TaskKind::Overlaps => "Overlap check",
            TaskKind::Refine => "Refine check",
        }
    }
}

/// The seams a task runs on (the queue's).
#[derive(Clone, Copy)]
pub struct TaskContext<'a> {
    pub runner: &'a dyn CommandRunner,
    pub fetcher: &'a dyn Fetcher,
}

impl std::fmt::Debug for TaskContext<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TaskContext").finish_non_exhaustive()
    }
}

/// What a task reports while it runs.
#[derive(Debug)]
pub enum TaskReport<'a> {
    /// Stage `step` of `steps` (1-based), `percent` of the whole task, `step_percent` of the stage.
    Stage {
        stage: &'a str,
        step: usize,
        steps: usize,
        percent: u8,
        step_percent: u8,
        detail: &'a str,
    },
    Line(&'a str),
}

/// A finished task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskOutcome {
    /// One line for the page and the CLI.
    pub summary: String,
    /// The task's report (counts, frames, warnings).
    pub result: serde_json::Value,
}

/// A queued job (see the module docs).
pub trait Task: Send {
    fn id(&self) -> &str;
    fn kind(&self) -> TaskKind;
    /// "import of clip.mp4", "auto-label 20 frames".
    fn title(&self) -> String;
    /// Number of stages.
    fn steps(&self) -> usize;
    /// Run every stage. A cancelled run returns an error carrying
    /// [`crate::resources::export::Cancelled`], or `Ok` when it stopped cleanly and kept partial
    /// work: the record is then Cancelled with that outcome's summary and result.
    fn run(
        &self,
        ctx: TaskContext<'_>,
        report: &mut dyn FnMut(TaskReport<'_>),
        cancel: &AtomicBool,
    ) -> anyhow::Result<TaskOutcome>;
    /// Ids of the resources it reads while queued or running, for the ones removable by hand
    /// (kept in its record: [`TaskRecord::uses`]).
    fn uses(&self) -> Vec<String> {
        Vec::new()
    }
    /// The task this one follows (queued before it): it runs only when that one allows it
    /// ([`Self::skip_reason`]).
    fn after(&self) -> Option<&str> {
        None
    }
    /// Why this task does not run after `dep` (the record of [`Self::after`]); None = run. By
    /// default it runs only after a finished (Done) task.
    fn skip_reason(&self, dep: &TaskRecord) -> Option<String> {
        default_skip_reason(dep)
    }
}

/// [`Task::skip_reason`]'s default: "not run: the import it follows failed" unless `dep` is
/// Done.
pub fn default_skip_reason(dep: &TaskRecord) -> Option<String> {
    let what = match dep.state {
        RunState::Done => return None,
        RunState::Cancelled => "was cancelled",
        RunState::Failed => "failed",
        RunState::Queued | RunState::Running | RunState::Paused => "did not finish",
    };
    Some(format!(
        "not run: the {} it follows {what}",
        dep.kind.as_str()
    ))
}

/// One task as the Train tab and the CLI show it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskRecord {
    pub id: String,
    pub kind: TaskKind,
    pub title: String,
    pub created: String,
    pub state: RunState,
    #[serde(default)]
    pub stage: Option<String>,
    pub step: usize,
    pub steps: usize,
    pub percent: u8,
    #[serde(default)]
    pub detail: String,
    #[serde(default)]
    pub log: Vec<String>,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub result: Option<serde_json::Value>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub finished: Option<String>,
    /// The task it follows ([`Task::after`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    /// [`Task::uses`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub uses: Vec<String>,
}

impl TaskRecord {
    pub fn new(task: &dyn Task, created: String) -> Self {
        Self {
            id: task.id().to_string(),
            kind: task.kind(),
            title: task.title(),
            created,
            state: RunState::Queued,
            stage: None,
            step: 0,
            steps: task.steps(),
            percent: 0,
            detail: String::new(),
            log: Vec::new(),
            summary: None,
            result: None,
            error: None,
            finished: None,
            after: task.after().map(str::to_string),
            uses: task.uses(),
        }
    }

    /// "extracting frames (2/5): 12 of 40" / "failed while ...: ..." / "done: ...".
    pub fn describe(&self) -> String {
        match self.state {
            RunState::Queued => match &self.after {
                Some(a) => format!("queued (after {a})"),
                None => "queued".into(),
            },
            RunState::Running | RunState::Paused => crate::training::service::progress_text(
                self.state == RunState::Paused,
                self.stage.as_deref(),
                self.step,
                self.steps,
                &self.detail,
            ),
            RunState::Done => format!("done: {}", self.summary.as_deref().unwrap_or("")),
            RunState::Failed => {
                let error = self.error.as_deref().unwrap_or("unknown error");
                match self.stage.as_deref() {
                    Some(s) => format!("failed while {s}: {}", after_stage(s, error)),
                    None => format!("failed: {error}"),
                }
            }
            RunState::Cancelled => match self.summary.as_deref() {
                Some(s) if !s.is_empty() => format!("cancelled: {s}"),
                _ => "cancelled".into(),
            },
        }
    }
}

/// `tasks.json` beside `runs.json`.
/// A failed task's `error` without a leading "<words>: " its `stage` already ends with (a dataset
/// check's "fold 3 of 4: ..." under the stage "checking fold 3 of 4"), so a line that says the
/// stage first says it once. The error keeps it where no stage is shown (the CLI).
pub fn after_stage<'a>(stage: &str, error: &'a str) -> &'a str {
    match error.split_once(": ") {
        Some((head, rest)) if !head.is_empty() && stage.ends_with(head) => rest,
        _ => error,
    }
}

pub fn tasks_file(runs_file: &Path) -> PathBuf {
    runs_file.with_file_name(TASKS_FILE)
}

/// What [`load_or_move_aside`] read.
#[derive(Debug)]
pub struct Loaded<T> {
    pub records: Vec<T>,
    /// False when something damaged could not be set aside: it is still only in the file, so
    /// nothing may be saved over that.
    pub writable: bool,
    /// [`mark`] of the file as it was read; None when there was none or it could not be read.
    pub seen: Option<String>,
}

/// What tells one content of `runs.json` / `tasks.json` from another (its SHA-256). The queue saves
/// only over what it read or wrote last ([`super::service`]): a time stamp would not do, since a
/// drive that was taken out and put back can show another one for the same file.
pub fn mark(bytes: &[u8]) -> String {
    crate::resources::manager::sha256_hex(bytes)
}

/// Tag of the asides of `runs.json` / `tasks.json` ([`crate::json_aside`]):
/// `<name>.corrupt-<time>`.
const ASIDE_TAG: &str = "corrupt";

/// The records of the JSON list at `path`. A missing file is an empty list. Anything else that
/// cannot be used is kept where the next save cannot reach it, logged as an error:
///
/// - a file that was read and is not a JSON list moves to `<name>.corrupt-<time>`, and the history
///   starts empty. When it cannot be renamed (Windows: another process has it open) a copy will
///   do and the next save replaces the original; a copy an earlier load made is not made again
///   ([`crate::json_aside::move_or_copy_aside`]);
/// - a file that cannot be read stays where it is: a failed read says nothing about its content,
///   and antivirus or a backup can hold a file for a moment on Windows. After
///   [`crate::json_aside::READ_TRIES`] tries the history is empty and nothing is saved over the
///   file until a restart;
/// - a record of an otherwise good file that does not parse (a [`TaskKind`] of a later version,
///   after a downgrade), or of a later `format` than [`RECORD_FORMAT`] (it might parse into
///   something it does not mean), is copied, alone, to such a file, and the others load. The file
///   itself keeps it until the next save, so a later load finds it again: the same records are not
///   copied twice.
///
/// Only the queue that owns the folder ([`QueueLock`]) loads through here; readers use
/// [`read_records`] (a damaged file is no records for them, and stays where it is).
pub fn load_or_move_aside<T: DeserializeOwned>(path: &Path) -> Loaded<T> {
    load_checked(path, &|from, to| std::fs::rename(from, to))
}

/// The records of `path` that parse, for a reader that only reads (the Review queue's steer):
/// a missing, unreadable or damaged file is no records, a record that does not parse (or of a
/// newer format) is skipped, and the file is never renamed, moved aside or written, whatever it
/// holds. Its owner ([`load_or_move_aside`], the training queue) deals with damage.
pub fn read_records<T: DeserializeOwned>(path: &Path) -> Vec<T> {
    let Ok(bytes) = std::fs::read(path) else {
        return Vec::new();
    };
    let Ok(list) = serde_json::from_slice::<Vec<serde_json::Value>>(&bytes) else {
        return Vec::new();
    };
    list.iter()
        .filter(|v| record_format(v).is_ok())
        .filter_map(|v| T::deserialize(v).ok())
        .collect()
}

/// [`load_or_move_aside`] with the rename step of a move aside given (tests make it fail).
fn load_checked<T: DeserializeOwned>(
    path: &Path,
    rename: &dyn Fn(&Path, &Path) -> std::io::Result<()>,
) -> Loaded<T> {
    let bytes = match crate::json_aside::read_retrying(path) {
        Ok(Some(b)) => b,
        Ok(None) => {
            return Loaded {
                records: Vec::new(),
                writable: true,
                seen: None,
            };
        }
        Err(e) => {
            tracing::error!(
                "{} cannot be read ({e}): job history is empty for now and nothing is saved over \
                 the file. Check that no other program holds it, then restart",
                path.display()
            );
            return Loaded {
                records: Vec::new(),
                writable: false,
                seen: None,
            };
        }
    };
    let seen = Some(mark(&bytes));
    let list: Vec<serde_json::Value> = match serde_json::from_slice(&bytes) {
        Ok(l) => l,
        Err(e) => {
            return Loaded {
                records: Vec::new(),
                writable: move_aside(path, &format!("is damaged ({e})"), rename),
                seen,
            };
        }
    };
    let mut records = Vec::with_capacity(list.len());
    let mut unread = Vec::new();
    let mut first_error = None;
    for v in list {
        match record_format(&v).and_then(|()| T::deserialize(&v).map_err(|e| e.to_string())) {
            Ok(r) => records.push(r),
            Err(e) => {
                first_error.get_or_insert(e);
                unread.push(v);
            }
        }
    }
    let writable = match first_error {
        Some(e) => keep_aside(path, &unread, &e),
        None => true,
    };
    Loaded {
        records,
        writable,
        seen,
    }
}

/// Whether this build reads record `v` by its `format`: none (0.2.0) or at most
/// [`RECORD_FORMAT`].
fn record_format(v: &serde_json::Value) -> Result<(), String> {
    match v.get(FORMAT_KEY) {
        None => Ok(()),
        Some(f) if f.as_u64().is_some_and(|f| f <= u64::from(RECORD_FORMAT)) => Ok(()),
        Some(f) => Err(format!(
            "record format {f}, this version reads format {RECORD_FORMAT} and older"
        )),
    }
}

/// The key of [`RECORD_FORMAT`] in a saved record.
const FORMAT_KEY: &str = "format";

/// A record as [`save_file`] writes it: `format` first, then the record's own fields.
#[derive(Serialize)]
struct Stamped<'a, T> {
    format: u32,
    #[serde(flatten)]
    record: &'a T,
}

/// Set the whole of `path` aside ([`crate::json_aside::move_or_copy_aside`]): renamed, else
/// copied (Windows: another process has it open), and the original can then be written over.
/// Returns whether it is safe there.
fn move_aside(
    path: &Path,
    why: &str,
    rename: &dyn Fn(&Path, &Path) -> std::io::Result<()>,
) -> bool {
    let set = crate::json_aside::move_or_copy_aside_with(path, ASIDE_TAG, rename);
    match &set {
        Err(e) => tracing::error!(
            "{} {why} and could not be set aside ({e}); job history starts empty and nothing is \
             saved over the file until a restart: check the permissions of its folder",
            path.display()
        ),
        Ok((aside, how)) => tracing::error!(
            "{} {why}: {} {}{}; job history starts empty. Nothing was deleted: restore that \
             file by hand if it can be repaired",
            path.display(),
            how.verb(),
            aside.display(),
            match how {
                crate::json_aside::Aside::Moved => "",
                _ =>
                    " (it could not be moved: another program may hold it; the next save \
                       replaces it)",
            }
        ),
    }
    set.is_ok()
}

/// Copy `unread`, the records of `path` this build cannot read, to a file of their own, unless an
/// earlier load did ([`crate::json_aside::keep_copy`]). Returns whether they are safe there.
fn keep_aside(path: &Path, unread: &[serde_json::Value], error: &str) -> bool {
    let Ok(bytes) = serde_json::to_vec_pretty(unread) else {
        return false;
    };
    match crate::json_aside::keep_copy(path, &bytes, ASIDE_TAG) {
        Ok((_, false)) => true,
        Ok((aside, true)) => {
            tracing::error!(
                "{}: {} record(s) this version cannot read ({error}), most likely written by a \
                 later version; kept in {}, the others loaded",
                path.display(),
                unread.len(),
                aside.display()
            );
            true
        }
        Err(e) => {
            tracing::error!(
                "{}: {} record(s) this version cannot read ({error}) could not be copied aside \
                 ({e}); nothing is saved over the file until a restart: check the disk and the \
                 permissions of its folder",
                path.display(),
                unread.len()
            );
            false
        }
    }
}

/// Write `records` to `path` as a JSON list, each stamped with its `format` ([`RECORD_FORMAT`]):
/// through a temporary file of its own (`.<name>.<uuid>.tmp`, [`crate::fsx::write_atomic_with`]),
/// on the disk before the rename, so a crash leaves the old file or the new one. The folder is
/// created when missing. A failure only warns. Returns the [`mark`] of what was written, None when
/// it failed.
pub fn save_file<T: Serialize>(path: &Path, records: &[T]) -> Option<String> {
    let stamped: Vec<Stamped<'_, T>> = records
        .iter()
        .map(|record| Stamped {
            format: RECORD_FORMAT,
            record,
        })
        .collect();
    let opts = crate::fsx::Options {
        create_parent: true,
        ..crate::fsx::Options::default()
    };
    let r = serde_json::to_vec_pretty(&stamped)
        .map_err(anyhow::Error::from)
        .and_then(|b| {
            crate::fsx::write_atomic_with(path, &b, &opts).map_err(std::io::Error::from)?;
            Ok(mark(&b))
        });
    r.inspect_err(|e| tracing::warn!("saving {}: {e:#}", path.display()))
        .ok()
}

/// The owner's load ([`load_or_move_aside`], the caller holds the folder's [`QueueLock`]): busy
/// records become interrupted failures ([`interrupt`]), since no other queue can be running them.
pub fn open_records(path: &Path) -> Loaded<TaskRecord> {
    let mut loaded = load_or_move_aside::<TaskRecord>(path);
    interrupt_busy(&mut loaded.records);
    loaded
}

/// [`interrupt`] every busy record of `tasks`; how many there were.
pub fn interrupt_busy(tasks: &mut [TaskRecord]) -> usize {
    let mut n = 0;
    for r in tasks.iter_mut().filter(|r| r.state.is_busy()) {
        interrupt(r);
        n += 1;
    }
    n
}

/// The words a task gets when the queue that ran it stopped under it (a crash read back by the
/// next owner, the service's stop for exit).
pub fn interrupt(r: &mut TaskRecord) {
    r.state = RunState::Failed;
    r.error = Some(
        "interrupted: the service stopped while this job was queued or running; start it again"
            .into(),
    );
}

/// The task records of `path` for a reader that never saves (the pages before the queue starts,
/// a queue that is not the folder's owner): [`read_records`], so the file is never moved aside or
/// written. A busy record shows as interrupted ([`interrupt`], in memory only) when no queue owns
/// the folder ([`queue_owned`] is false), else it keeps its state: another process runs it.
pub fn load_records(path: &Path) -> Vec<TaskRecord> {
    let mut tasks = read_records::<TaskRecord>(path);
    if tasks.iter().any(|r| r.state.is_busy()) && !queue_owned(&queue_lock_file(path)) {
        for r in tasks.iter_mut().filter(|r| r.state.is_busy()) {
            interrupt(r);
        }
    }
    tasks
}

/// Name of the queue's owner lock in the training folder ([`QueueLock`]).
pub const QUEUE_LOCK_FILE: &str = ".queue.lock";

/// `.queue.lock` beside `file` (`runs.json` or `tasks.json`).
pub fn queue_lock_file(file: &Path) -> PathBuf {
    file.with_file_name(QUEUE_LOCK_FILE)
}

/// The training queue's hold on its folder (see the module docs): an exclusive fs4 lock on
/// [`QUEUE_LOCK_FILE`], released on drop (explicitly, so a child process spawned meanwhile, which
/// shares the open file until it execs, does not keep it). The file is never deleted: a holder
/// keeps its lock on a deleted file while the next taker creates a new one and also gets it.
#[derive(Debug)]
pub struct QueueLock {
    file: std::fs::File,
    path: PathBuf,
    /// Which file it is ([`file_at`]).
    id: Option<(u64, u64)>,
}

/// The volume and number of the file at `path`; None where they cannot be read.
fn file_at(path: &Path) -> Option<(u64, u64)> {
    let md = std::fs::metadata(path).ok()?;
    let id = super::retry::link_id(path, &md)?;
    Some((id.volume, id.index))
}

impl QueueLock {
    /// Take the lock at `path` (the folder is created when missing, as a folder of the service's:
    /// [`crate::private_dir::make_service_folder`], a protected DACL on Windows, 0750 on Unix),
    /// retrying for `grace` while another holder has it. `Ok(None)`: another queue (this
    /// process's or another's) holds it. `Err`: the file cannot be made or locked (a read-only
    /// folder, a file system without locks); the caller decides.
    pub fn try_take(path: &Path, grace: std::time::Duration) -> std::io::Result<Option<Self>> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            crate::private_dir::make_service_folder(parent).map_err(std::io::Error::other)?;
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)?;
        let waited = crate::fsx::lock_wait_with(
            &file,
            crate::fsx::LockKind::Exclusive,
            crate::fsx::deadline_after(grace),
            crate::fsx::Pauses::fixed(std::time::Duration::from_millis(20)),
            || true,
        )?;
        Ok((waited == crate::fsx::Waited::Held).then(|| Self {
            file,
            path: path.to_path_buf(),
            id: file_at(path),
        }))
    }

    /// Whether the file at [`Self::path`] is still the locked one. It is not once the folder's drive
    /// was taken out and put back, or mounted over the folder: the folder that is there now is then
    /// anyone's to lock.
    pub fn in_place(&self) -> bool {
        self.id.is_some() && file_at(&self.path) == self.id
    }

    /// The lock file.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for QueueLock {
    fn drop(&mut self) {
        let _ = fs4::FileExt::unlock(&self.file);
    }
}

/// Whether a queue holds the lock file `lock` ([`QueueLock`]) now: tried once and let go at once.
/// A missing file is no owner (no queue of this version ever opened the folder); a file that
/// cannot be opened or locked counts as owned (nothing is known, so a reader keeps what the
/// records say).
pub fn queue_owned(lock: &Path) -> bool {
    let file = match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(lock)
    {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return false,
        Err(_) => return true,
    };
    match fs4::FileExt::try_lock(&file) {
        Ok(()) => {
            let _ = fs4::FileExt::unlock(&file);
            false
        }
        Err(_) => true,
    }
}

/// Save `records` to `path` ([`save_file`]).
pub fn save_records(path: &Path, records: &[TaskRecord]) -> Option<String> {
    save_file(path, records)
}

/// Overall percent of stage `step` (1-based) of `steps` at `pct` percent, with equal stages.
pub fn overall(step: usize, steps: usize, pct: u8) -> u8 {
    let steps = steps.max(1);
    let done = step.saturating_sub(1).min(steps);
    let p = (done * 100 + usize::from(pct.min(100))) / steps;
    u8::try_from(p.min(100)).unwrap_or(100)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Saves create the folder, leave no temporary file, and two writers at once (the tcore-1
    /// case: the service and a CLI command) never rename a mixed file into place.
    #[test]
    fn save_file_is_atomic_per_writer() {
        let dir = std::env::temp_dir().join(format!("bop-save-file-{}", uuid::Uuid::new_v4()));
        let path = std::sync::Arc::new(dir.join("sub").join("runs.json"));
        save_file(&path, &[serde_json::json!({"n": 0})]);
        assert_eq!(read_records::<serde_json::Value>(&path).len(), 1);
        let writers: Vec<_> = [1usize, 300]
            .into_iter()
            .map(|n| {
                let path = path.clone();
                std::thread::spawn(move || {
                    let records: Vec<serde_json::Value> =
                        (0..n).map(|i| serde_json::json!({ "n": i })).collect();
                    for _ in 0..50 {
                        save_file(&path, &records);
                    }
                })
            })
            .collect();
        for w in writers {
            w.join().unwrap();
        }
        let text = std::fs::read(&*path).unwrap();
        let list: Vec<serde_json::Value> = serde_json::from_slice(&text).unwrap();
        assert!(matches!(list.len(), 1 | 300), "{}", list.len());
        let names: Vec<String> = std::fs::read_dir(dir.join("sub"))
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .collect();
        assert_eq!(names, ["runs.json"]);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The pure reader takes what parses and leaves the file exactly as it was, damaged or not.
    #[test]
    fn read_records_only_reads() {
        let dir = std::env::temp_dir().join(format!("bop-read-records-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("runs.json");
        let listing = || -> Vec<String> {
            let mut v: Vec<String> = std::fs::read_dir(&dir)
                .unwrap()
                .filter_map(|e| e.ok()?.file_name().into_string().ok())
                .collect();
            v.sort();
            v
        };
        assert!(read_records::<serde_json::Value>(&path).is_empty());
        for bytes in [&b"{ not json"[..], b"{\"a\": 1}", b""] {
            std::fs::write(&path, bytes).unwrap();
            assert!(read_records::<serde_json::Value>(&path).is_empty());
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            assert_eq!(listing(), ["runs.json"]);
        }
        // A record of a newer format, and one of the wrong shape, are skipped; the rest read.
        let newer = format!("{{\"{FORMAT_KEY}\": {}}}", RECORD_FORMAT + 1);
        let text = format!("[{{\"n\": 1}}, {newer}, 7, {{\"n\": 2}}]");
        std::fs::write(&path, &text).unwrap();
        #[derive(serde::Deserialize, Debug, PartialEq)]
        struct N {
            n: u32,
        }
        assert_eq!(read_records::<N>(&path), [N { n: 1 }, N { n: 2 }]);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
        assert_eq!(listing(), ["runs.json"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn overall_percent_and_describe() {
        assert_eq!(overall(1, 4, 0), 0);
        assert_eq!(overall(1, 4, 100), 25);
        assert_eq!(overall(3, 4, 50), 62);
        assert_eq!(overall(4, 4, 100), 100);
        assert_eq!(overall(9, 4, 100), 100);
        let mut r = TaskRecord {
            id: "x".into(),
            kind: TaskKind::Import,
            title: "import".into(),
            created: String::new(),
            state: RunState::Running,
            stage: Some("extracting frames".into()),
            step: 2,
            steps: 5,
            percent: 30,
            detail: "12 frames".into(),
            log: vec![],
            summary: None,
            result: None,
            error: None,
            finished: None,
            after: None,
            uses: Vec::new(),
        };
        assert_eq!(r.describe(), "extracting frames (2/5): 12 frames");
        r.state = RunState::Paused;
        assert_eq!(r.describe(), "paused (extracting frames 2/5): 12 frames");
        r.state = RunState::Cancelled;
        assert_eq!(r.describe(), "cancelled");
        r.summary = Some("kept 7 labelled frames".into());
        assert_eq!(r.describe(), "cancelled: kept 7 labelled frames");
        r.summary = None;
        r.state = RunState::Failed;
        r.error = Some("boom".into());
        assert_eq!(r.describe(), "failed while extracting frames: boom");
        // An error that starts with what its stage already says says it once.
        r.stage = Some("checking fold 3 of 4".into());
        r.error = Some("fold 3 of 4: training failed".into());
        assert_eq!(
            r.describe(),
            "failed while checking fold 3 of 4: training failed"
        );
        assert_eq!(after_stage("extracting frames", "frames: none"), "none");
        assert_eq!(after_stage("checking fold 3 of 4", "boom: x"), "boom: x");
    }

    #[test]
    fn the_newest_finished_tasks_are_kept_and_busy_ones_always() {
        let mut tasks: Vec<TaskRecord> = Vec::new();
        // A queued and a running task among the oldest, then 2 more finished than the cap.
        for i in 0..MAX_FINISHED_TASKS + 4 {
            let mut r = record(&format!("t{i}"));
            r.state = match i {
                1 => RunState::Queued,
                2 => RunState::Running,
                3 => RunState::Failed,
                _ => RunState::Done,
            };
            tasks.push(r);
        }
        cap_finished(&mut tasks);
        let ids: Vec<&str> = tasks.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(tasks.len(), MAX_FINISHED_TASKS + 2);
        assert_eq!(
            ids[..3],
            ["t1", "t2", "t4"],
            "t0 and t3 were the oldest finished"
        );
        assert_eq!(
            tasks.iter().filter(|r| !r.state.is_busy()).count(),
            MAX_FINISHED_TASKS
        );
        assert_eq!(*ids.last().unwrap(), format!("t{}", MAX_FINISHED_TASKS + 3));
        // Under the cap nothing goes, busy or not.
        let before = tasks.clone();
        cap_finished(&mut tasks);
        assert_eq!(tasks, before);
        let mut busy: Vec<TaskRecord> = (0..MAX_FINISHED_TASKS + 5)
            .map(|i| {
                let mut r = record(&format!("q{i}"));
                r.state = RunState::Queued;
                r
            })
            .collect();
        cap_finished(&mut busy);
        assert_eq!(busy.len(), MAX_FINISHED_TASKS + 5);
    }

    #[test]
    fn a_tasks_json_from_before_uses_still_parses() {
        let old = r#"[{"id":"a","kind":"autolabel","title":"t","created":"c","state":"done",
            "step":1,"steps":1,"percent":100}]"#;
        let r: Vec<TaskRecord> = serde_json::from_str(old).unwrap();
        assert!(r[0].uses.is_empty());
        let json = serde_json::to_string(&r[0]).unwrap();
        assert!(!json.contains("uses"), "{json}");
    }

    #[test]
    fn a_dataset_check_round_trips_as_refine_beside_older_records() {
        assert_eq!(TaskKind::Refine.as_str(), "refine");
        let mut r = record("c");
        r.kind = TaskKind::Refine;
        let json = serde_json::to_string(&r).unwrap();
        assert!(json.contains(r#""kind":"refine""#), "{json}");
        assert_eq!(serde_json::from_str::<TaskRecord>(&json).unwrap(), r);
        // Each kind's spelling is its serde name.
        for k in [
            TaskKind::Import,
            TaskKind::Autolabel,
            TaskKind::Overlaps,
            TaskKind::Refine,
        ] {
            assert_eq!(
                serde_json::to_value(k).unwrap(),
                serde_json::Value::from(k.as_str())
            );
        }
        // A file of an older build (no format, no uses) with a refine record of this one: all load.
        let dir = scratch("refine");
        let p = dir.join(TASKS_FILE);
        let old = r#"[{"id":"a","kind":"overlaps","title":"t","created":"c","state":"done",
            "step":1,"steps":1,"percent":100}]"#;
        let mut list: Vec<serde_json::Value> = serde_json::from_str(old).unwrap();
        list.push(serde_json::to_value(&r).unwrap());
        std::fs::write(&p, serde_json::to_vec(&list).unwrap()).unwrap();
        let back = load_records(&p);
        assert_eq!(
            back.iter().map(|x| x.kind).collect::<Vec<_>>(),
            [TaskKind::Overlaps, TaskKind::Refine]
        );
        assert!(asides(&p).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn records_round_trip_and_busy_ones_are_interrupted() {
        let dir = std::env::temp_dir().join(format!("bop-tasks-{}", uuid::Uuid::new_v4()));
        let p = tasks_file(&dir.join("runs.json"));
        assert!(p.ends_with(TASKS_FILE));
        let r = TaskRecord {
            id: "a".into(),
            kind: TaskKind::Autolabel,
            title: "t".into(),
            created: "c".into(),
            state: RunState::Paused,
            stage: None,
            step: 0,
            steps: 3,
            percent: 0,
            detail: String::new(),
            log: vec![],
            summary: None,
            result: None,
            error: None,
            finished: None,
            after: None,
            uses: Vec::new(),
        };
        let json = serde_json::to_string(&r).unwrap();
        assert!(json.contains(r#""state":"paused""#), "{json}");
        assert_eq!(serde_json::from_str::<TaskRecord>(&json).unwrap(), r);
        save_records(&p, &[r]);
        let back = load_records(&p);
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].state, RunState::Failed);
        assert!(back[0].error.as_deref().unwrap().contains("interrupted"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("bop-records-{tag}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn record(id: &str) -> TaskRecord {
        TaskRecord {
            id: id.into(),
            kind: TaskKind::Import,
            title: "import".into(),
            created: String::new(),
            state: RunState::Done,
            stage: None,
            step: 1,
            steps: 1,
            percent: 100,
            detail: String::new(),
            log: vec![],
            summary: None,
            result: None,
            error: None,
            finished: None,
            after: None,
            uses: Vec::new(),
        }
    }

    /// The `<name>.corrupt-<time>` files beside `path`, oldest name first.
    fn asides(path: &Path) -> Vec<PathBuf> {
        let name = path.file_name().unwrap().to_str().unwrap().to_string();
        let mut v: Vec<PathBuf> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| {
                p.file_name()
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .starts_with(&format!("{name}.corrupt-"))
            })
            .collect();
        v.sort();
        v
    }

    #[test]
    fn a_missing_file_is_an_empty_history() {
        let dir = scratch("missing");
        let p = dir.join(TASKS_FILE);
        assert!(load_records(&p).is_empty());
        assert!(asides(&p).is_empty());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_corrupt_file_goes_aside_and_the_next_save_cannot_touch_it() {
        // Cut by a crash, emptied by one, or not the list this version writes.
        for bytes in [&b"[{\"id\":\"cut"[..], b"", b"{\"id\": \"x\"}", b"\xff\xfe"] {
            let dir = scratch("corrupt");
            let p = dir.join(TASKS_FILE);
            std::fs::write(&p, bytes).unwrap();
            // A reader leaves it where it is; the owner's load moves it.
            assert!(load_records(&p).is_empty());
            assert_eq!(std::fs::read(&p).unwrap(), bytes);
            assert!(asides(&p).is_empty());
            assert!(open_records(&p).records.is_empty());
            assert!(!p.exists(), "moved, not copied");
            let aside = asides(&p);
            assert_eq!(aside.len(), 1);
            assert_eq!(std::fs::read(&aside[0]).unwrap(), bytes);
            save_records(&p, &[record("a")]);
            assert_eq!(open_records(&p).records.len(), 1);
            assert_eq!(std::fs::read(&aside[0]).unwrap(), bytes, "still there");
            assert_eq!(asides(&p).len(), 1);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A read that fails says nothing about the file: antivirus or a backup can hold it for a
    /// moment. It stays where it is, and nothing is saved over it.
    #[test]
    fn a_file_that_cannot_be_read_stays_and_is_not_written_over() {
        let dir = scratch("unreadable");
        let p = dir.join(TASKS_FILE);
        // Reading a folder fails on every OS, with something other than "not found".
        std::fs::create_dir(&p).unwrap();
        let l: Loaded<TaskRecord> = load_or_move_aside(&p);
        assert!(l.records.is_empty());
        assert!(!l.writable);
        assert!(p.exists());
        assert!(asides(&p).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_record_this_build_cannot_read_stays_aside_and_the_rest_load() {
        let dir = scratch("one-record");
        let p = dir.join(TASKS_FILE);
        // What a downgrade finds: a kind added by a later version.
        let mut newer = serde_json::to_value(record("newer")).unwrap();
        newer["kind"] = "transcode".into();
        let list = serde_json::json!([record("a"), newer, record("b")]);
        std::fs::write(&p, serde_json::to_vec(&list).unwrap()).unwrap();
        let ids = |v: &[TaskRecord]| v.iter().map(|r| r.id.clone()).collect::<Vec<_>>();
        // A reader skips it and copies nothing.
        assert_eq!(ids(&load_records(&p)), ["a", "b"]);
        assert!(asides(&p).is_empty());
        let own = || open_records(&p).records;
        assert_eq!(ids(&own()), ["a", "b"]);
        let aside = asides(&p);
        assert_eq!(aside.len(), 1);
        let kept: Vec<serde_json::Value> =
            serde_json::from_slice(&std::fs::read(&aside[0]).unwrap()).unwrap();
        assert_eq!(kept, [newer.clone()]);
        // Loading again (the owner opens the folder once more, after a restart) adds no copy.
        assert_eq!(ids(&own()), ["a", "b"]);
        assert_eq!(asides(&p).len(), 1);
        // The next save drops it from the file, not from the disk.
        save_records(&p, &own());
        assert_eq!(ids(&own()), ["a", "b"]);
        assert_eq!(asides(&p).len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn saved_records_carry_their_format_and_the_file_stays_a_bare_list() {
        let dir = scratch("format");
        let p = dir.join(TASKS_FILE);
        let mut r = record("a");
        r.uses = vec!["sam3".into()];
        save_records(&p, &[r.clone(), record("b")]);
        let text = std::fs::read_to_string(&p).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        let list = v.as_array().expect("a bare JSON list");
        assert!(
            list.iter().all(|x| x[FORMAT_KEY] == RECORD_FORMAT),
            "{text}"
        );
        assert_eq!(
            text.matches("\"format\"").count(),
            2,
            "once per record: {text}"
        );
        assert!(
            serde_json::to_value(&r).unwrap().get(FORMAT_KEY).is_none(),
            "the record has no field of that name: the stamp is the only one"
        );
        // This build reads it back unchanged...
        assert_eq!(load_records(&p), [r.clone(), record("b")]);
        // ...and so does a reader that knows no `format` and ignores unknown fields, as 0.2.0
        // did (today's struct, read the old way: the whole file as one list).
        let old_way: Vec<TaskRecord> = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        assert_eq!(old_way, [r, record("b")]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_record_of_a_later_format_is_set_aside_unread_and_the_rest_load() {
        let dir = scratch("later-format");
        let p = dir.join(TASKS_FILE);
        let stamp = |id: &str, format: serde_json::Value| {
            let mut v = serde_json::to_value(record(id)).unwrap();
            v[FORMAT_KEY] = format;
            v
        };
        // A later format parses as a record here, and is still not read: its fields may mean
        // something else now. A field this build does not know is fine at a known format.
        let mut known = stamp("known", RECORD_FORMAT.into());
        known["later_field"] = "ignored".into();
        let later = stamp("later", (RECORD_FORMAT + 1).into());
        let odd = stamp("odd", "1".into());
        let list = serde_json::json!([
            record("old"),
            known,
            later.clone(),
            odd.clone(),
            stamp("zero", 0.into())
        ]);
        std::fs::write(&p, serde_json::to_vec(&list).unwrap()).unwrap();
        let l = load_or_move_aside::<TaskRecord>(&p);
        let ids: Vec<&str> = l.records.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids, ["old", "known", "zero"]);
        assert!(l.writable, "the unread ones are safe aside");
        let aside = asides(&p);
        assert_eq!(aside.len(), 1);
        let kept: Vec<serde_json::Value> =
            serde_json::from_slice(&std::fs::read(&aside[0]).unwrap()).unwrap();
        assert_eq!(kept, [later, odd]);
        assert!(
            record_format(&stamp("x", (RECORD_FORMAT + 1).into()))
                .unwrap_err()
                .contains(&format!("this version reads format {RECORD_FORMAT}"))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_second_corrupt_file_does_not_replace_the_first() {
        let dir = scratch("twice");
        let p = dir.join(TASKS_FILE);
        std::fs::write(&p, b"first").unwrap();
        open_records(&p);
        std::fs::write(&p, b"second").unwrap();
        open_records(&p);
        let texts: std::collections::BTreeSet<Vec<u8>> = asides(&p)
            .iter()
            .map(|a| std::fs::read(a).unwrap())
            .collect();
        assert_eq!(
            texts,
            [b"first".to_vec(), b"second".to_vec()]
                .into_iter()
                .collect()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// QA-187 / QA-058: a damaged file that cannot be renamed (Windows: another process holds
    /// it) is copied once: the first load copies it and stays writable, a second load adds no
    /// copy, and a save then replaces the original.
    #[test]
    fn a_damaged_file_that_cannot_be_renamed_is_copied_once() {
        let dir = scratch("held");
        let p = dir.join(TASKS_FILE);
        std::fs::write(&p, b"[{\"id\":\"cut").unwrap();
        let held = |_: &Path, _: &Path| -> std::io::Result<()> {
            Err(std::io::Error::other("held by another process"))
        };
        let l = load_checked::<TaskRecord>(&p, &held);
        assert!(l.records.is_empty());
        assert!(
            l.writable,
            "a copy is safe aside: the file may be written over"
        );
        assert_eq!(std::fs::read(&p).unwrap(), b"[{\"id\":\"cut", "still there");
        let aside = asides(&p);
        assert_eq!(aside.len(), 1);
        assert_eq!(std::fs::read(&aside[0]).unwrap(), b"[{\"id\":\"cut");
        // The file is still held and still damaged: no second copy.
        let l = load_checked::<TaskRecord>(&p, &held);
        assert!(l.writable);
        assert_eq!(asides(&p), aside);
        save_records(&p, &[record("a")]);
        assert_eq!(load_records(&p), [record("a")]);
        assert_eq!(asides(&p), aside);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The lock file at the path is another one once a drive was mounted over the folder: the lock in
    /// hand is then not the folder's.
    #[cfg(unix)]
    #[test]
    fn a_lock_knows_whether_its_file_is_still_there() {
        let dir = crate::test_dirs::TempDir::new("queue-lock-place");
        let folder = dir.join("training");
        let path = folder.join(QUEUE_LOCK_FILE);
        let take = || QueueLock::try_take(&path, std::time::Duration::ZERO).unwrap();
        let mine = take().unwrap();
        assert!(mine.in_place());
        std::fs::rename(&folder, dir.join("under the mount")).unwrap();
        assert!(!mine.in_place(), "gone");
        let other = take().unwrap();
        assert!(!mine.in_place(), "another file");
        assert!(other.in_place());
    }

    /// quality extra 22: a reader never shows another process's live job as interrupted. While a
    /// second handle holds `.queue.lock` (what the owner's process does), a running record reads
    /// as running; with the lock free it reads interrupted; the file is never written.
    #[test]
    fn a_reader_keeps_a_live_owners_busy_record_and_never_writes() {
        let dir = scratch("reader-owner");
        let p = dir.join(TASKS_FILE);
        let mut r = record("live");
        r.state = RunState::Running;
        save_records(&p, &[r]);
        let before = std::fs::read(&p).unwrap();
        // No lock file at all: no queue of this version ever owned the folder.
        assert_eq!(load_records(&p)[0].state, RunState::Failed);
        assert!(
            !queue_lock_file(&p).exists(),
            "a reader creates no lock file"
        );
        let held = QueueLock::try_take(&queue_lock_file(&p), std::time::Duration::ZERO)
            .unwrap()
            .expect("free");
        assert!(queue_owned(&queue_lock_file(&p)));
        assert_eq!(load_records(&p)[0].state, RunState::Running);
        assert!(
            QueueLock::try_take(&queue_lock_file(&p), std::time::Duration::ZERO)
                .unwrap()
                .is_none(),
            "one owner at a time"
        );
        drop(held);
        assert!(!queue_owned(&queue_lock_file(&p)));
        let shown = load_records(&p);
        assert_eq!(shown[0].state, RunState::Failed);
        assert!(
            shown[0]
                .error
                .as_deref()
                .unwrap()
                .starts_with("interrupted")
        );
        assert_eq!(std::fs::read(&p).unwrap(), before, "the file is unchanged");
        assert!(
            queue_lock_file(&p).exists(),
            "the lock file is never deleted"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
