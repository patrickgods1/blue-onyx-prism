//! The training ledger (`<data root>/.training-runs.json`): the one thing that decides whether a
//! failed run may export its checkpoint again ([`super::retry`]). That export unpickles the
//! checkpoint, which runs whatever code the file holds with the service's rights, and a training
//! folder can be prepared or edited by someone else. So nothing in the training folder is asked,
//! `runs.json` least of all: the ledger lives in the data root and says which runs this
//! installation trained, how they ended, and the SHA-256 of what they left.
//!
//! One [`Entry`] per training run: the run's id, the training folder, the family, and a [`State`]:
//! - **open** from the start of the training ([`Ledger::open`], before the trainer runs);
//! - then changed exactly once, before `runs.json` is written: to **failed**, with the hash of
//!   every file the trainer's export reads or with "no checkpoint" ([`Ledger::fail`]), or to
//!   **closed** for a run that finished, was cancelled or was removed with its files
//!   ([`Ledger::close`]). An entry that is not open never changes again, so a finished run cannot be
//!   turned into a failed one.
//!
//! An entry still open when a queue that owns the folder starts (a crash, an ordinary stop) becomes
//! failed then, hashed on a thread of its own ([`super::service`], "The training ledger"); when the
//! folder's drive is not there, once it is back. So does that of a run whose drive went while it
//! trained. A retry never writes here, however it ends. A run without an entry (trained by an
//! earlier version, or in a folder from elsewhere) is refused: [`kept`].
//!
//! What is hashed ([`Checkpoint::read`]) is what the script's `--export-only` loads: the
//! Ultralytics file; RF-DETR's file and `training_config.json`; every file of the `hf-best` folder
//! used. [`Checkpoint::verify`] compares when a retry is queued and again just before the script
//! starts: the same file picked, the same list of files, the same hashes.
//!
//! The file: `{ "format": 1, "runs": [{ "run", "folder", "family", "state", "checkpoint" }] }`
//! (docs/reference/file-formats.md, "Training ledger"). Every change holds
//! `<data root>/.training-runs.lock` (fs4, never deleted) after this process's mutex, because the
//! service and a `train` command may both write, and goes through [`crate::fsx::write_atomic`].
//! Readers take no lock. A file that cannot be read, or of a newer format, is never written over; a
//! damaged one is set aside by the next change ([`crate::json_aside`], tag `corrupt`), and its runs
//! are then unknown. Entries are never removed: a removed run's is a few hundred bytes.

use super::retry::{best_checkpoint, work_dir};
use crate::resources::catalog::{TrainFamily, Trainer};
use crate::sync::LockExt as _;
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// The ledger, in the data root.
pub const FILE: &str = ".training-runs.json";
/// Its lock file, in the data root (zero bytes, never deleted).
pub const LOCK_FILE: &str = ".training-runs.lock";
/// The format written; a newer one is refused and left alone.
pub const FORMAT: u32 = 1;
/// How long a change waits for another process holding the lock (a change takes a moment).
const LOCK_WAIT: Duration = Duration::from_secs(10);
const LOCK_POLL: Duration = Duration::from_millis(20);
/// Tag of the asides of a damaged ledger.
const ASIDE_TAG: &str = "corrupt";
/// Tries at hashing a checkpoint before it counts as none, and the pause between them: antivirus or
/// a backup can hold a file for a moment.
const READ_TRIES: u32 = 3;
const READ_PAUSE: Duration = Duration::from_millis(200);

/// Serializes this process's changes. Taken before [`LOCK_FILE`].
static WRITE: Mutex<()> = Mutex::new(());
static WARNED_NO_LOCK: AtomicBool = AtomicBool::new(false);

/// One hashed file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileHash {
    pub size: u64,
    pub sha256: String,
}

/// What a failed run left for its export, as it was when the run ended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checkpoint {
    /// [`best_checkpoint`], relative to the run's `work`, with `/`.
    pub path: String,
    /// Every file the export reads, by its path relative to `work`.
    pub files: BTreeMap<String, FileHash>,
}

/// Where a run stands (see the module docs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "lowercase")]
pub enum State {
    Open,
    /// It failed; `None` = it left no checkpoint.
    Failed {
        #[serde(default)]
        checkpoint: Option<Checkpoint>,
    },
    /// It finished, was cancelled, or was removed with its files before it was checked.
    Closed,
}

/// One training run of this installation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    pub run: String,
    /// The training folder the run's own folder `<folder>/<run>` lies in.
    pub folder: PathBuf,
    pub family: TrainFamily,
    #[serde(flatten)]
    pub state: State,
}

impl Entry {
    fn is(&self, run: &str, folder: &Path) -> bool {
        self.run == run && self.folder == folder
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct File {
    format: u32,
    runs: Vec<Entry>,
}

/// The checkpoint is not the one the ledger has: refused, never loaded.
#[derive(Debug)]
pub struct Changed(String);

impl std::fmt::Display for Changed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Changed {}

/// A file of a checkpoint: its name in the ledger, where it is, its size.
struct Listed {
    name: String,
    path: PathBuf,
    size: u64,
}

/// `p` relative to `work`, with `/`.
fn name_in(work: &Path, p: &Path) -> Result<String> {
    let rel = p
        .strip_prefix(work)
        .with_context(|| format!("{} is not in {}", p.display(), work.display()))?;
    let parts: Option<Vec<&str>> = rel.components().map(|c| c.as_os_str().to_str()).collect();
    Ok(parts
        .with_context(|| format!("{} has a name that is not Unicode", p.display()))?
        .join("/"))
}

/// Every file under `dir`. A link (or anything else that is no file or folder) is an error: what it
/// points at could change unseen.
fn files_under(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    let mut todo = vec![dir.to_path_buf()];
    while let Some(d) = todo.pop() {
        for e in std::fs::read_dir(&d).with_context(|| format!("listing {}", d.display()))? {
            let e = e.with_context(|| format!("listing {}", d.display()))?;
            let (p, t) = (e.path(), e.file_type()?);
            if t.is_dir() {
                todo.push(p);
            } else if t.is_file() {
                out.push(p);
            } else {
                bail!("{} is a link or a special file", p.display());
            }
        }
    }
    Ok(out)
}

/// The checkpoint `trainer`'s export would read in `work` and every file of it, not hashed.
fn list(trainer: Trainer, work: &Path) -> Result<Option<(PathBuf, Vec<Listed>)>> {
    let Some(best) = best_checkpoint(trainer, work) else {
        return Ok(None);
    };
    let paths = match trainer {
        Trainer::Ultralytics => vec![best.clone()],
        Trainer::RfDetr => vec![best.clone(), best.with_file_name("training_config.json")],
        Trainer::Transformers => files_under(&best)?,
    };
    let mut files = Vec::with_capacity(paths.len());
    for path in paths {
        let size = std::fs::metadata(&path)
            .with_context(|| format!("reading {}", path.display()))?
            .len();
        files.push(Listed {
            name: name_in(work, &path)?,
            path,
            size,
        });
    }
    Ok(Some((best, files)))
}

impl Checkpoint {
    /// What `trainer`'s export would read in `work` now, hashed (None: no checkpoint). Reads every
    /// byte, so never under a lock of the queue; gives up with an error once `stop` is set.
    pub fn read(trainer: Trainer, work: &Path, stop: &AtomicBool) -> Result<Option<Self>> {
        let Some((best, listed)) = list(trainer, work)? else {
            return Ok(None);
        };
        let mut files = BTreeMap::new();
        for f in listed {
            let sha256 = crate::resources::manager::sha256_file_until(&f.path, stop)?;
            files.insert(
                f.name,
                FileHash {
                    size: f.size,
                    sha256,
                },
            );
        }
        Ok(Some(Self {
            path: name_in(work, &best)?,
            files,
        }))
    }

    /// The same file picked and the same files with the same sizes: what a page can ask on every
    /// view. [`Self::verify`] decides.
    pub fn looks_unchanged(&self, trainer: Trainer, work: &Path) -> bool {
        let Ok(Some((best, listed))) = list(trainer, work) else {
            return false;
        };
        name_in(work, &best).is_ok_and(|n| n == self.path)
            && listed.len() == self.files.len()
            && listed
                .iter()
                .all(|f| self.files.get(&f.name).is_some_and(|h| h.size == f.size))
    }

    /// The path to load, when what `trainer`'s export would read in `work` is byte for byte this
    /// checkpoint; else [`Changed`].
    pub fn verify(&self, trainer: Trainer, work: &Path, stop: &AtomicBool) -> Result<PathBuf> {
        let changed = || {
            anyhow!(Changed(format!(
                "the checkpoint in {} is not the one this run's training left there: a file was \
                 changed, added or removed since. It is not loaded, because loading a checkpoint \
                 can run code from it; train the model again",
                work.display()
            )))
        };
        if !self.looks_unchanged(trainer, work) {
            return Err(changed());
        }
        match Self::read(trainer, work, stop)? {
            Some(now) if now == *self => Ok(work.join(&self.path)),
            _ => Err(changed()),
        }
    }
}

/// The device a checkpoint is on does not answer: a drive that was pulled out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unreachable;

/// Whether `e` is the answer of a device that is gone. Unix only (EIO, ENXIO, ENODEV): there the folder
/// can seem to be there still; on Windows it is missing at once.
fn device_gone(e: &anyhow::Error) -> bool {
    cfg!(unix)
        && e.chain()
            .filter_map(|c| c.downcast_ref::<std::io::Error>())
            .any(|io| matches!(io.raw_os_error(), Some(5 | 6 | 19)))
}

/// [`Checkpoint::read`] for a run that failed: tried [`READ_TRIES`] times; files that still cannot
/// be read are no checkpoint (logged), because an entry left open would trust what is there at some
/// later start; [`Unreachable`] when their device does not answer. `None` once `stop` is set: the entry
/// then stays open for the next start.
pub fn read_failed(
    run: &str,
    trainer: Trainer,
    work: &Path,
    stop: &AtomicBool,
) -> Option<Result<Option<Checkpoint>, Unreachable>> {
    let mut tries = 1;
    loop {
        let r = Checkpoint::read(trainer, work, stop);
        if stop.load(Ordering::SeqCst) {
            return None;
        }
        match r {
            Ok(c) => return Some(Ok(c)),
            Err(_) if tries < READ_TRIES => {
                tries += 1;
                std::thread::sleep(READ_PAUSE);
            }
            Err(e) => {
                tracing::error!(
                    run = %run,
                    "the kept checkpoint in {} cannot be read ({e:#}); unless its drive went away, \
                     this run has no Retry export: train it again",
                    work.display()
                );
                return Some(if device_gone(&e) {
                    Err(Unreachable)
                } else {
                    Ok(None)
                });
            }
        }
    }
}

/// The checkpoint run `run` of the training folder `folder` may export again, by `entries` alone,
/// or why not.
pub fn kept<'a>(
    entries: &'a [Entry],
    run: &str,
    folder: &Path,
    family: TrainFamily,
) -> Result<&'a Checkpoint, String> {
    let Some(e) = entries.iter().find(|e| e.is(run, folder)) else {
        return Err(format!(
            "this installation has no record of training run {run} in {}: an earlier version \
             trained it, or the folder comes from elsewhere. Loading a checkpoint can run code \
             from it, so only a run recorded here can be exported again; train it again",
            folder.display()
        ));
    };
    match &e.state {
        State::Closed => Err(format!(
            "run {run} finished, was cancelled or was removed: it has no checkpoint to export again; \
             train it again"
        )),
        State::Open => Err(format!(
            "the checkpoint of run {run} has not been checked yet; that happens when the service \
             starts with this training folder. Restart the service, then try again"
        )),
        State::Failed { checkpoint: None } => Err(format!(
            "run {run} left no checkpoint when it failed, so a file found there now is not \
             loaded; train it again"
        )),
        State::Failed { .. } if e.family != family => Err(format!(
            "run {run} trained {}, not {}: its record was changed, so nothing is loaded; train it \
             again",
            e.family.title(),
            family.title()
        )),
        State::Failed {
            checkpoint: Some(c),
        } => Ok(c),
    }
}

/// Where the entries are.
#[derive(Debug)]
enum Home {
    Root(PathBuf),
    /// This process only (a queue without files).
    Memory(Mutex<Vec<Entry>>),
}

/// The ledger of a data root.
#[derive(Debug)]
pub struct Ledger(Home);

impl Ledger {
    pub fn in_root(data_root: &Path) -> Self {
        Self(Home::Root(data_root.to_path_buf()))
    }

    /// For a queue that keeps nothing on disk.
    pub fn memory() -> Self {
        Self(Home::Memory(Mutex::new(Vec::new())))
    }

    /// The data root it is in; None in memory.
    pub fn data_root(&self) -> Option<&Path> {
        match &self.0 {
            Home::Root(root) => Some(root),
            Home::Memory(_) => None,
        }
    }

    /// Every entry; a missing file has none. An error (why) for a file that cannot be used; the
    /// file is not touched.
    pub fn entries(&self) -> Result<Vec<Entry>, String> {
        match &self.0 {
            Home::Memory(m) => Ok(m.lock_recover().clone()),
            Home::Root(root) => {
                let path = root.join(FILE);
                load(&path).map_err(|e| match e {
                    LoadError::Unusable(e) => e,
                    LoadError::Damaged(e) => format!("{} is damaged ({e})", path.display()),
                })
            }
        }
    }

    /// The runs of `folder` whose entries are open.
    pub fn unsettled(&self, folder: &Path) -> Result<Vec<Entry>, String> {
        let mut v = self.entries()?;
        v.retain(|e| e.folder == folder && e.state == State::Open);
        Ok(v)
    }

    /// Run `run` starts training. False when it has an entry already, which is left as it is.
    pub fn open(&self, run: &str, folder: &Path, family: TrainFamily) -> Result<bool> {
        self.modify(|v| {
            if v.iter().any(|e| e.is(run, folder)) {
                return false;
            }
            v.push(Entry {
                run: run.to_string(),
                folder: folder.to_path_buf(),
                family,
                state: State::Open,
            });
            true
        })
    }

    /// Run `run` failed, leaving `checkpoint`. False when its entry was not open (nothing changes).
    pub fn fail(&self, run: &str, folder: &Path, checkpoint: Option<Checkpoint>) -> Result<bool> {
        self.settle(run, folder, State::Failed { checkpoint })
    }

    /// Run `run` finished, was cancelled or was removed with its files. False when its entry was not
    /// open (nothing changes).
    pub fn close(&self, run: &str, folder: &Path) -> Result<bool> {
        self.settle(run, folder, State::Closed)
    }

    /// The one change an entry has.
    fn settle(&self, run: &str, folder: &Path, to: State) -> Result<bool> {
        self.modify(|v| {
            let open = v
                .iter_mut()
                .find(|e| e.is(run, folder))
                .filter(|e| e.state == State::Open);
            match open {
                Some(e) => {
                    e.state = to;
                    true
                }
                None => false,
            }
        })
    }

    /// Read, change and write under the lock; written only when `change` answers true, which is
    /// returned.
    fn modify(&self, change: impl FnOnce(&mut Vec<Entry>) -> bool) -> Result<bool> {
        let root = match &self.0 {
            Home::Memory(m) => return Ok(change(&mut m.lock_recover())),
            Home::Root(root) => root,
        };
        let _process = WRITE.lock_recover();
        std::fs::create_dir_all(root)
            .with_context(|| format!("creating the data root {}", root.display()))?;
        let _lock = Lock::take(&root.join(LOCK_FILE))?;
        let path = root.join(FILE);
        let mut runs = match load(&path) {
            Ok(v) => v,
            Err(LoadError::Unusable(e)) => bail!(e),
            Err(LoadError::Damaged(e)) => {
                let (aside, how) = crate::json_aside::move_or_copy_aside(&path, ASIDE_TAG)
                    .with_context(|| {
                        format!(
                            "{} is damaged ({e}) and cannot be set aside",
                            path.display()
                        )
                    })?;
                tracing::error!(
                    "{} is damaged ({e}): {} {}. Runs it listed have no Retry export any more; \
                     restore that file by hand if it can be repaired",
                    path.display(),
                    how.verb(),
                    aside.display()
                );
                Vec::new()
            }
        };
        if !change(&mut runs) {
            return Ok(false);
        }
        let bytes = serde_json::to_vec_pretty(&File {
            format: FORMAT,
            runs,
        })
        .context("serializing the training ledger")?;
        crate::fsx::write_atomic(&path, &bytes).with_context(|| {
            format!(
                "writing {} (is the data root writable and the disk not full?)",
                path.display()
            )
        })?;
        Ok(true)
    }
}

/// The hold on [`LOCK_FILE`], let go on drop (explicitly: a child spawned meanwhile shares the open
/// file until it execs).
struct Lock(std::fs::File);

impl Lock {
    fn take(path: &Path) -> Result<Self> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .with_context(|| format!("opening {}", path.display()))?;
        let deadline = std::time::Instant::now() + LOCK_WAIT;
        match crate::fsx::lock_wait(&file, crate::fsx::LockKind::Exclusive, deadline, LOCK_POLL) {
            Ok(true) => {}
            Ok(false) => bail!(
                "{} is held by another process for more than {} s; look for a stuck \
                 blue-onyx-prism process",
                path.display(),
                LOCK_WAIT.as_secs()
            ),
            Err(e) => {
                if !WARNED_NO_LOCK.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        "{} cannot be locked ({e}); the training ledger is guarded within this \
                         process only",
                        path.display()
                    );
                }
            }
        }
        Ok(Self(file))
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = fs4::FileExt::unlock(&self.0);
    }
}

enum LoadError {
    /// It cannot be read, or a newer version wrote it: never written over.
    Unusable(String),
    /// It was read and is not a ledger.
    Damaged(String),
}

fn load(path: &Path) -> Result<Vec<Entry>, LoadError> {
    let bytes = match crate::json_aside::read_retrying(path) {
        Ok(Some(b)) => b,
        Ok(None) => return Ok(Vec::new()),
        Err(e) => {
            return Err(LoadError::Unusable(format!(
                "{} cannot be read ({e}); check that no other program holds it and that this \
                 account may read it",
                path.display()
            )));
        }
    };
    let damaged = |e: serde_json::Error| LoadError::Damaged(e.to_string());
    let v: serde_json::Value = serde_json::from_slice(&bytes).map_err(damaged)?;
    if let Some(f) = v.get("format").and_then(serde_json::Value::as_u64)
        && f > u64::from(FORMAT)
    {
        return Err(LoadError::Unusable(format!(
            "{} has format {f}, written by a newer version (this one reads {FORMAT}); it is left \
             as it is",
            path.display()
        )));
    }
    let file: File = serde_json::from_value(v).map_err(damaged)?;
    Ok(file.runs)
}

/// The ledger as a page sees it, read once per view: which failed runs get a Retry button.
#[derive(Debug, Default)]
pub struct Offers {
    folder: PathBuf,
    entries: Vec<Entry>,
    /// Why the ledger cannot be read.
    problem: Option<String>,
}

impl Offers {
    /// Of the configured training folder; none when the ledger cannot be read ([`Self::withheld`]).
    pub fn of(config: &crate::config::Config) -> Self {
        let (entries, problem) = match Ledger::in_root(&config.data_root()).entries() {
            Ok(entries) => (entries, None),
            Err(why) => (Vec::new(), Some(why)),
        };
        Self {
            folder: super::training_dir(config),
            entries,
            problem,
        }
    }

    /// Why the failed run `r`, which left a checkpoint, gets no button although it may have one: the
    /// ledger cannot be read.
    pub fn withheld(&self, r: &super::service::RunRecord) -> Option<&str> {
        self.problem.as_deref().filter(|_| self.left_checkpoint(r))
    }

    /// As far as its record and its own folder tell.
    fn left_checkpoint(&self, r: &super::service::RunRecord) -> bool {
        super::retry::retry_checkpoint(r).is_ok()
            && super::retry::is_run_dir(&r.run_dir, &r.id, &self.folder)
    }

    /// Whether `r` gets the button: a failed run with a checkpoint, in its own folder, whose entry
    /// says the same (names and sizes only, nothing is hashed). A run not checked since the last
    /// stop has it too: the click says what to do.
    pub fn retry(&self, r: &super::service::RunRecord) -> bool {
        if !self.left_checkpoint(r) {
            return false;
        }
        let family = r.request.recipe.family;
        match self.entries.iter().find(|e| e.is(&r.id, &self.folder)) {
            Some(Entry {
                state: State::Open, ..
            }) => true,
            _ => kept(&self.entries, &r.id, &self.folder, family)
                .is_ok_and(|c| c.looks_unchanged(family.trainer(), &work_dir(&r.run_dir))),
        }
    }
}

#[cfg(test)]
mod tests;
