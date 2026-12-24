//! The label write lock, one mutex for this process and one lock file ([`LOCK_FILE`]) for the dataset
//! folder: how long a write waits for it and when it goes on without the folder's part
//! ([`folder_lock`]), and the delete, which never goes past a held one ([`unless_protected`]).

use super::super::layout;
use super::store::keeps_frame;
use super::{index, read, repeats};
use crate::fsx::{FileLock, LockGuard, Pauses, take_lock};
use crate::sync::LockExt as _;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Serializes label writes within the process (a save, an import and an auto-label run of the
/// same frame). Not reentrant: only [`write_lock`] and [`unless_protected`] take it.
static WRITE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The folder lock of a dataset, a zero-byte file never deleted: at the dataset's root, so day
/// folders keep emptying for retention.
pub(crate) const LOCK_FILE: &str = ".labels.lock";
/// Longest wait for the folder lock. A write holds it for milliseconds, on Windows up to a second (it
/// retries while another program holds the file), but a bulk job in another process takes it again at
/// once, and a flush can take tens of milliseconds, so a waiter can miss many turns. Running out
/// means a stopped process: that one write goes on, saving winning over waiting, and the next one
/// waits again.
const LOCK_WAIT: Duration = Duration::from_secs(30);
/// How long a folder whose lock cannot work (it will not open or lock) goes without one before it
/// is tried again by a save. A lock that is merely held never gets this pause: every write tries it
/// again, or the next write would race the holder, with its work lost. Nor does a delete, which must
/// not go past a holder on the word of an earlier failure ([`unless_protected`]).
const LOCK_RETRY: Duration = Duration::from_secs(60);
/// Wait for a lock that outlasted [`LOCK_WAIT`] until it is next taken: writes still respect it
/// the moment it frees, without each costing the long wait while a process stays stopped.
const HELD_WAIT: Duration = Duration::from_secs(1);
/// Longest pause between tries of a held lock: short, to catch the moment a busy holder lets go.
const LOCK_POLL: Duration = Duration::from_millis(1);
/// Longest wait of [`unless_protected`]: retention is a chore, tried again at its next pass, and the
/// saves of this process wait behind it ([`WRITE_LOCK`]). Shorter in tests, where every label write of
/// every test waits behind it.
pub(crate) const DELETE_LOCK_WAIT: Duration =
    Duration::from_millis(if cfg!(test) { 200 } else { 2000 });

/// Locks that outlasted a wait, until they are next taken: see [`HELD_WAIT`].
static LONG_HELD: std::sync::Mutex<std::collections::BTreeSet<PathBuf>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Folders whose lock failed, with when: see [`LOCK_RETRY`]. A folder is listed from its first
/// failure until a lock works there again, so it warns once.
static NO_FOLDER_LOCK: std::sync::Mutex<BTreeMap<PathBuf, Instant>> =
    std::sync::Mutex::new(BTreeMap::new());

/// What [`write_lock`] holds, released on drop.
pub(super) struct WriteGuard {
    /// Before `_process`: the folder lock goes first.
    _folder: Option<LockGuard>,
    _process: std::sync::MutexGuard<'static, ()>,
}

/// The dataset folder's [`LOCK_FILE`] for the label file at `path`; beside it when `path` is not
/// in the layout (`<dir>/<scene>/<camera>/<date>/<file>`).
fn lock_path(path: &Path) -> PathBuf {
    let mut up = path.ancestors().skip(3);
    let root = up
        .next()
        .and_then(Path::file_name)
        .and_then(|n| n.to_str())
        .filter(|n| layout::SCENES.contains(n))
        .and_then(|_| up.next())
        .or_else(|| path.parent())
        .unwrap_or(Path::new("."));
    root.join(LOCK_FILE)
}

/// Remember that `lock` failed; true the first time since a lock last worked there.
fn folder_lock_failed(lock: &Path) -> bool {
    let mut failed = NO_FOLDER_LOCK.lock_recover();
    failed.insert(lock.to_path_buf(), Instant::now()).is_none()
}

/// Going on without the lock of `lock`: one warning per folder.
fn without_folder_lock(lock: &Path, why: &str) {
    if folder_lock_failed(lock) {
        tracing::warn!(
            "label files: {why}, so {} locks nothing for now (a network share or read-only \
             folder, or a stopped process). Saves go on under this process's own lock; a \
             `blue-onyx-prism train` command writing this folder at the same moment could \
             overwrite one. Avoid running both, or move the folder to a local disk.",
            lock.display()
        );
    }
}

/// What [`take_folder_lock`] got.
enum FolderLock {
    Held(LockGuard),
    /// It cannot work here.
    Without,
    /// The dataset folder is not there: a write itself says so.
    Away,
    /// Another process kept it for the whole wait, or `keep_waiting` said stop.
    Busy,
}

/// The folder lock `lock`, waiting at most `wait` and while `keep_waiting` says yes. One that
/// cannot work is remembered ([`NO_FOLDER_LOCK`]).
fn take_folder_lock(lock: &Path, wait: Duration, keep_waiting: impl FnMut() -> bool) -> FolderLock {
    let pauses = Pauses::doubling(Duration::from_micros(100), LOCK_POLL);
    match take_lock(lock, wait, pauses, keep_waiting) {
        FileLock::Held(guard) => {
            LONG_HELD.lock_recover().remove(lock);
            NO_FOLDER_LOCK.lock_recover().remove(lock);
            FolderLock::Held(guard)
        }
        FileLock::Busy => FolderLock::Busy,
        FileLock::Broken(why) if why.no_folder() => FolderLock::Away,
        FileLock::Broken(why) => {
            without_folder_lock(lock, &format!("it {why}"));
            FolderLock::Without
        }
    }
}

/// The lock of the folder of the label file at `path` for a write, waiting at most `wait`, or None
/// to go on without it: another process writes the same files (`train autolabel` from the command
/// line), but a lock that fails or never comes must not stop a save. One that failed is left untried
/// for [`LOCK_RETRY`].
fn folder_lock(path: &Path, wait: Duration) -> Option<LockGuard> {
    let lock = lock_path(path);
    let failed = NO_FOLDER_LOCK.lock_recover().get(&lock).copied();
    if failed.is_some_and(|t| t.elapsed() < LOCK_RETRY) {
        return None;
    }
    let long_held = || LONG_HELD.lock_recover();
    let wait = if long_held().contains(&lock) {
        wait.min(HELD_WAIT)
    } else {
        wait
    };
    match take_folder_lock(&lock, wait, || true) {
        FolderLock::Held(guard) => Some(guard),
        FolderLock::Without | FolderLock::Away => None,
        FolderLock::Busy => {
            long_held().insert(lock.clone());
            tracing::warn!(
                "{} stayed held for {wait:?}, so this one label write goes on without it: \
                 another process may have stopped while writing. If it is running, its \
                 change to the same frame could be overwritten",
                lock.display()
            );
            None
        }
    }
}

/// The label write lock for the file at `path`: [`WRITE_LOCK`], then the lock of its dataset
/// folder. Held around one read-modify-rename only, never across a job.
pub(super) fn write_lock(path: &Path) -> WriteGuard {
    let process = WRITE_LOCK.lock_recover();
    WriteGuard {
        _folder: folder_lock(path, LOCK_WAIT),
        _process: process,
    }
}

/// What [`unless_protected`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Removal<T> {
    /// `delete` ran: its answer.
    Done(T),
    /// The label file must stay, and its frame with it.
    Protected,
    /// The dataset folder is not there, or no label file was found in a day folder that cannot be
    /// looked at: nothing is known of the frame.
    Away,
    /// Another process held the folder lock for the whole wait, or this thread was asked to stop.
    Busy,
}

/// Run `delete` under the write lock unless the label file at `path` is protected
/// ([`super::is_protected`]), so a save cannot land between the check and the delete. "No label file"
/// counts only in a folder that can be looked at, asked in the order of [`layout::file_gone`], which
/// says why.
///
/// A held folder lock is waited for up to [`DELETE_LOCK_WAIT`] (less when the collector thread
/// running this is asked to stop, [`super::super::stop_requested`]), then nothing is deleted. A save goes
/// on without it, a delete must not: the holder may be writing a person's work on this very frame.
/// It leaves no mark in [`LONG_HELD`]: so short a wait says nothing about a stopped holder, and
/// would cut the next save's own wait down to [`HELD_WAIT`]. Where locks cannot work, the write lock
/// of this process is enough, or such a dataset would never be cleaned; each delete finds that out
/// for itself, never from an earlier failure ([`LOCK_RETRY`]).
pub fn unless_protected<T>(path: &Path, delete: impl FnOnce() -> T) -> Removal<T> {
    // Dropped in reverse: the folder lock goes first.
    let _process = WRITE_LOCK.lock_recover();
    let keep_waiting = || !super::super::stop_requested();
    let _folder = match take_folder_lock(&lock_path(path), DELETE_LOCK_WAIT, keep_waiting) {
        FolderLock::Held(guard) => Some(guard),
        FolderLock::Without => None,
        FolderLock::Away => return Removal::Away,
        FolderLock::Busy => return Removal::Busy,
    };
    let mut label_file = read(path);
    if matches!(label_file, Ok(None)) {
        if !path.parent().is_some_and(Path::is_dir) {
            return Removal::Away;
        }
        label_file = read(path);
    }
    if keeps_frame(label_file) {
        return Removal::Protected;
    }
    let out = delete();
    repeats::written(path);
    index::written(path);
    Removal::Done(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
