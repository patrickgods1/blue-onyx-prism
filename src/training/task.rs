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

/// A failed task's `error` without a leading "<words>: " its `stage` already ends with (a dataset
/// check's "fold 3 of 4: ..." under the stage "checking fold 3 of 4"), so a line that says the
/// stage first says it once. The error keeps it where no stage is shown (the CLI).
pub fn after_stage<'a>(stage: &str, error: &'a str) -> &'a str {
    match error.split_once(": ") {
        Some((head, rest)) if !head.is_empty() && stage.ends_with(head) => rest,
        _ => error,
    }
}

/// `tasks.json` beside `runs.json`.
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
    /// [`mark`] of the file as it was read; None too when there was none or it could not be read.
    pub seen: Option<String>,
}

/// `runs.json` / `tasks.json` without a record, as [`save_file`] writes it: nothing is saved there. A
/// stop of version 0.3.0 left such files in every folder it opened, an empty mount point too.
const EMPTY_LIST: &[u8] = b"[]";

/// What tells one content of `runs.json` / `tasks.json` from another (its SHA-256); None for an
/// [`EMPTY_LIST`]. The queue saves only over what it read or wrote last ([`super::service`]): a time
/// stamp would not do, since a drive that was taken out and put back can show another one for the
/// same file.
pub fn mark(bytes: &[u8]) -> Option<String> {
    (bytes != EMPTY_LIST).then(|| crate::resources::manager::sha256_hex(bytes))
}

/// Whether `path` is a file with more than an [`EMPTY_LIST`], by its size: asked at every poll.
pub fn holds_records(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > EMPTY_LIST.len() as u64)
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
    try_read_records(path).unwrap_or_default()
}

/// [`read_records`] for a reader that keeps the answer: a file that is missing or cannot be read is an
/// error, since that says nothing about what it holds. A damaged one is no records.
pub fn try_read_records<T: DeserializeOwned>(path: &Path) -> std::io::Result<Vec<T>> {
    let bytes = std::fs::read(path)?;
    let list: Vec<serde_json::Value> = serde_json::from_slice(&bytes).unwrap_or_default();
    Ok(list
        .iter()
        .filter(|v| record_format(v).is_ok())
        .filter_map(|v| T::deserialize(v).ok())
        .collect())
}

/// What [`read_known`] read.
#[derive(Debug)]
pub struct Known<T> {
    /// The records that parse.
    pub records: Vec<T>,
    /// Why there may be records beyond [`Self::records`]: the file cannot be read, is damaged or holds
    /// records this build cannot read, or an earlier load set some of them aside. It names the file, or the
    /// `.corrupt-*` beside it. None: `records` are all of them.
    pub unknown: Option<String>,
    /// Whether there is a file. A folder without one is mostly a new one, so this is not in
    /// [`Self::unknown`].
    pub there: bool,
}

/// [`read_records`] for a reader that says what it does not know: a record it did not get is not one that
/// does not exist. The file is tried like the owner's load ([`crate::json_aside::read_retrying`]).
pub fn read_known<T: DeserializeOwned>(path: &Path) -> Known<T> {
    let mut known = read_present(path);
    let mut asides = crate::json_aside::asides(path, ASIDE_TAG);
    if known.unknown.is_none() && !asides.is_empty() {
        asides.sort();
        let names: Vec<String> = asides.iter().map(|p| p.display().to_string()).collect();
        known.unknown = Some(format!(
            "records that could not be read were set aside in {}; put them back into {} if they can be \
             repaired, then move what was set aside to another folder",
            names.join(", "),
            path.display()
        ));
    }
    known
}

/// [`read_known`] without what an earlier load set aside, for a reader that asks which jobs wait or run:
/// the queue that set a record aside does not have it any more and never starts it.
pub fn read_present<T: DeserializeOwned>(path: &Path) -> Known<T> {
    let mut known = Known {
        records: Vec::new(),
        unknown: None,
        there: true,
    };
    match crate::json_aside::read_retrying(path) {
        Ok(Some(b)) => match parse_list(&b) {
            Ok(list) => {
                known.records = list.records;
                known.unknown = list.first_error.map(|e| {
                    format!(
                        "{} holds {} record(s) this version cannot read ({e})",
                        path.display(),
                        list.unread.len()
                    )
                });
            }
            Err(e) => known.unknown = Some(format!("{} is damaged ({e})", path.display())),
        },
        Ok(None) => known.there = false,
        Err(e) => {
            known.unknown = Some(format!(
                "{} cannot be read ({e}); check that no other program holds it and that this account \
                 may read it",
                path.display()
            ));
        }
    }
    known
}

/// The JSON list of a file, as [`parse_list`] read it.
struct Parsed<T> {
    records: Vec<T>,
    /// The records this build cannot read, and why the first of them.
    unread: Vec<serde_json::Value>,
    first_error: Option<String>,
}

fn parse_list<T: DeserializeOwned>(bytes: &[u8]) -> serde_json::Result<Parsed<T>> {
    let list: Vec<serde_json::Value> = serde_json::from_slice(bytes)?;
    let mut parsed = Parsed {
        records: Vec::with_capacity(list.len()),
        unread: Vec::new(),
        first_error: None,
    };
    for v in list {
        match record_format(&v).and_then(|()| T::deserialize(&v).map_err(|e| e.to_string())) {
            Ok(r) => parsed.records.push(r),
            Err(e) => {
                parsed.first_error.get_or_insert(e);
                parsed.unread.push(v);
            }
        }
    }
    Ok(parsed)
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
    let seen = mark(&bytes);
    let list = match parse_list(&bytes) {
        Ok(l) => l,
        Err(e) => {
            return Loaded {
                records: Vec::new(),
                writable: move_aside(path, &format!("is damaged ({e})"), rename),
                seen,
            };
        }
    };
    let writable = match list.first_error {
        Some(e) => keep_aside(path, &list.unread, &e),
        None => true,
    };
    Loaded {
        records: list.records,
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
/// created when missing. A failure only warns. Returns the SHA-256 of what was written, None when it
/// failed.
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
            Ok(crate::resources::manager::sha256_hex(&b))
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
        }))
    }

    /// A second handle of the open lock file, to compare it with what is at a path now
    /// ([`crate::fsx::names_file`]).
    pub(super) fn file(&self) -> std::io::Result<std::fs::File> {
        self.file.try_clone()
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

/// Who holds the lock file of a training folder ([`queue_holder`]).
#[derive(Debug)]
pub enum Holder {
    Nobody,
    Queue,
    /// The file cannot be opened or locked.
    Unknown(std::io::Error),
}

/// Whether a queue holds the lock file `lock` ([`QueueLock`]) now, or may hold it: one that cannot be
/// opened or locked counts as owned (nothing is known, so a reader keeps what the records say).
pub fn queue_owned(lock: &Path) -> bool {
    !matches!(queue_holder(lock), Holder::Nobody)
}

/// Whether a queue holds the lock file `lock` ([`QueueLock`]) now: tried once and let go at once.
/// A missing file has no holder (no queue of this version ever opened the folder).
pub fn queue_holder(lock: &Path) -> Holder {
    let file = match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(lock)
    {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Holder::Nobody,
        Err(e) => return Holder::Unknown(e),
    };
    match fs4::FileExt::try_lock(&file) {
        Ok(()) => {
            let _ = fs4::FileExt::unlock(&file);
            Holder::Nobody
        }
        Err(fs4::TryLockError::WouldBlock) => Holder::Queue,
        Err(fs4::TryLockError::Error(e)) => Holder::Unknown(e),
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
mod tests;
