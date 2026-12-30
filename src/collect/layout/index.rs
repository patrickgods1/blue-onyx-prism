//! A day folder's `index.jsonl`: which frames it names, the append that lists a frame, and the
//! rewrite that takes out the lines of frames whose image is gone. Every writer of it (the frame
//! writer's [`append_index`], retention's [`rewrite_index`] and its removal of emptied folders) holds
//! the dataset's cross-process [`INDEX_LOCK_FILE`].

use super::lines::{append_line, write_atomic};
use super::names::{is_os_metadata, stem_ok};
use super::unread::index_lines;
use super::{FolderLock, file_gone, folder_lock, index_root};
use crate::collect::record::IndexLine;
use crate::fsx::FileLock;
use crate::sync::LockExt as _;
use anyhow::{Context, Result};
use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Index file of a day folder.
pub const INDEX_FILE: &str = "index.jsonl";

/// The parsable lines of an index file (none when it is missing or cannot be read: a caller to whom
/// that is not the same asks [`index_lines`]).
pub fn read_index(path: &Path) -> Vec<IndexLine> {
    index_lines(path).lines
}

/// The frame stem the index line `line` names: its `id`, read alone, so a line of a newer version
/// names its frame too. None when it names none: no JSON, no `id`, or one that is no stem (a
/// damaged byte).
pub(crate) fn line_frame(line: &[u8]) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct Named {
        id: String,
    }
    // Decoded as [`super::read_lines`] does, so both take the same lines for damaged.
    let named: Named = serde_json::from_str(&String::from_utf8_lossy(line)).ok()?;
    stem_ok(&named.id).then_some(named.id)
}

/// The frame stems the index of `day` names ([`line_frame`]), none when it has no index. Err: it
/// could not be read, so nothing is known of its frames.
pub(crate) fn index_stems(day: &Path) -> std::io::Result<HashSet<String>> {
    let path = day.join(INDEX_FILE);
    match std::fs::read(&path) {
        Ok(bytes) => Ok(bytes
            .split(|b| *b == b'\n')
            .filter_map(line_frame)
            .collect()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && file_gone(&path, day) => {
            Ok(HashSet::new())
        }
        Err(e) => Err(e),
    }
}

/// Whether `day` holds an image, whoever put it there; yes when its listing fails.
fn holds_an_image(day: &Path) -> bool {
    let image = |name: &str| name.ends_with(".jpg") && !is_os_metadata(name);
    std::fs::read_dir(day).map_or(true, |mut entries| {
        entries.any(|e| e.map_or(true, |e| image(&e.file_name().to_string_lossy())))
    })
}

/// Take the lines of frames whose image is gone ([`file_gone`]) out of `day`'s index (after
/// retention), atomically, under [`INDEX_LOCK_FILE`] ([`lock_index`]: an error when another holds
/// it too long). Returns how many of the lines left name a frame.
///
/// Every other line is kept byte for byte: fields this build does not know, a newer version's line,
/// and a damaged one, also one cut off by a crash. Once the next append has ended it with a newline,
/// nothing tells that one from other damage, and it is the only trace of a frame without a line.
///
/// Lines that name no frame ([`line_frame`]) may be about any image of the folder, so they stay
/// while it holds one. An index whose lines name no frame, in a folder without an image, is
/// deleted, as is one with no line at all: the emptied day folder can then go.
pub fn rewrite_index(day: &Path) -> Result<usize> {
    let lock = lock_index(day)?;
    rewrite_index_locked(day, &lock)
}

/// [`rewrite_index`] under the caller's [`lock_index`] of the same dataset (retention holds it
/// on through the removal of emptied folders).
pub fn rewrite_index_locked(day: &Path, _lock: &IndexLock) -> Result<usize> {
    let path = day.join(INDEX_FILE);
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        // Nothing to take out, and nothing to delete: a share that is back by now has its index.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            super::super::labels::index::day_written(day);
            return Ok(0);
        }
        // Rewriting from an index that could not be read would drop every frame's line.
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let mut text: Vec<u8> = Vec::with_capacity(bytes.len());
    let (mut named, mut gone) = (0, 0);
    for line in bytes.split(|b| *b == b'\n') {
        if line.trim_ascii().is_empty() {
            continue;
        }
        if let Some(stem) = line_frame(line) {
            if file_gone(&day.join(format!("{stem}.jpg")), day) {
                gone += 1;
                continue;
            }
            named += 1;
        }
        text.extend_from_slice(line);
        text.push(b'\n');
    }
    if text.is_empty() || (named == 0 && !holds_an_image(day)) {
        match std::fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("removing {}", path.display())),
        }
    } else if gone > 0 {
        write_atomic(&path, &text)?;
    } else {
        return Ok(named);
    }
    super::super::labels::index::day_written(day);
    Ok(named)
}

/// Serializes the writers of the day folders' `index.jsonl` within the process. Taken before
/// [`INDEX_LOCK_FILE`].
static INDEX_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The cross-process lock of every day folder's `index.jsonl` at the dataset's root (zero bytes,
/// never deleted; audit 2026-11 phase 2). Its writers: the collector's and the import's appends
/// ([`append_index`]: the import runs on a job thread of the service or in a `blue-onyx-prism
/// train import` process) and retention's rewrite ([`rewrite_index`]), which also removes the
/// emptied day, camera and scene folders under it. Without it a rewrite that read the index
/// before an import's append and renamed its copy after would drop the imported frame's line,
/// hiding the frame from the Collect tab and the review walk.
pub const INDEX_LOCK_FILE: &str = ".index.lock";
/// Longest wait for [`INDEX_LOCK_FILE`]. Holders keep it for one append or one day's rewrite
/// (milliseconds, on Windows up to a second: a rewrite retries while another program holds the
/// file); running out means a stopped process. An append then goes on without it (saving a frame
/// wins over waiting), a rewrite is left for the next retention pass.
pub const INDEX_LOCK_WAIT: Duration = Duration::from_secs(10);
/// The wait for a lock that outlasted an append's [`INDEX_LOCK_WAIT`], until it is next taken:
/// everyone still respects it the moment it frees, and the collector's queue does not fill up
/// behind an append or a retention pass.
const INDEX_HELD_WAIT: Duration = Duration::from_secs(1);

/// Index locks that outlasted an append's wait, until they are next taken: see [`INDEX_HELD_WAIT`].
static INDEX_LONG_HELD: std::sync::Mutex<BTreeSet<PathBuf>> =
    std::sync::Mutex::new(BTreeSet::new());

#[cfg(test)]
thread_local! {
    /// [`INDEX_LOCK_WAIT`] on this thread (tests of a lock that stays held: the wait holds up every
    /// index writer of the process).
    static INDEX_WAIT: std::cell::Cell<Duration> = const { std::cell::Cell::new(INDEX_LOCK_WAIT) };
}

/// Wait only this long for a held index lock on this thread. Tests only.
#[cfg(test)]
pub(crate) fn wait_for_index(wait: Duration) {
    INDEX_WAIT.with(|w| w.set(wait));
}

/// The wait for the index lock `path`: [`INDEX_LOCK_WAIT`] (or what a test asked for), or
/// [`INDEX_HELD_WAIT`] while it is in [`INDEX_LONG_HELD`].
fn index_wait(path: &Path) -> Duration {
    if INDEX_LONG_HELD.lock_recover().contains(path) {
        return INDEX_HELD_WAIT;
    }
    #[cfg(test)]
    return INDEX_WAIT.with(std::cell::Cell::get);
    #[cfg(not(test))]
    INDEX_LOCK_WAIT
}

/// [`INDEX_LOCK_FILE`] held for a rewrite of a day's index ([`lock_index`]), released on drop.
#[derive(Debug)]
pub struct IndexLock {
    _held: FolderLock,
}

/// Why [`lock_index`] gave no lock: the index is left as it is.
#[derive(Debug, thiserror::Error)]
pub enum NoIndexLock {
    #[error(
        "{} is held by another process (an import writing frames?) or the service is stopping; the \
         index of {} is left as it is and the next retention pass tries again",
        lock.display(),
        day.display()
    )]
    Held { lock: PathBuf, day: PathBuf },
    #[error(
        "the dataset folder of {} is not there; the index is left as it is",
        day.display()
    )]
    Away { day: PathBuf },
}

/// The index lock of the dataset holding the day folder `day`, for a writer that must not go on
/// while another holds it ([`rewrite_index`], and retention around its folder removal). Waits at
/// most [`INDEX_LOCK_WAIT`] ([`INDEX_HELD_WAIT`] once an append waited that long in vain; this one
/// leaves no such mark), and stops waiting when the collector thread running it is asked to
/// stop ([`super::super::stop_requested`]); either is an error (try again later), as is a dataset folder that
/// is not there. Where a lock cannot work at all (some network shares) it goes on under this
/// process's own lock.
pub fn lock_index(day: &Path) -> Result<IndexLock, NoIndexLock> {
    let path = index_root(day).join(INDEX_LOCK_FILE);
    let process = INDEX_LOCK.lock_recover();
    let held = folder_lock(&path, process, index_wait(&path), || {
        !super::super::stop_requested()
    });
    let day = day.to_path_buf();
    match &held.file {
        FileLock::Held(_) => {
            INDEX_LONG_HELD.lock_recover().remove(&path);
        }
        FileLock::Busy => return Err(NoIndexLock::Held { lock: path, day }),
        FileLock::Broken(why) if why.no_folder() => return Err(NoIndexLock::Away { day }),
        FileLock::Broken(_) => {}
    }
    Ok(IndexLock { _held: held })
}

/// Append `line` to the index of the day folder `day` under [`INDEX_LOCK_FILE`] (the one way a
/// frame is listed: the collector and the import call it after the frame's image and sidecar
/// are in). A lock that cannot work does not stop the append, nor does one still held after
/// [`INDEX_LOCK_WAIT`]: that is warned about once, and until the lock is taken again each append
/// waits only [`INDEX_HELD_WAIT`].
pub fn append_index(day: &Path, line: &IndexLine) -> std::io::Result<()> {
    let text = serde_json::to_string(line).map_err(std::io::Error::other)?;
    let path = index_root(day).join(INDEX_LOCK_FILE);
    let process = INDEX_LOCK.lock_recover();
    let long_held = || INDEX_LONG_HELD.lock_recover();
    let wait = index_wait(&path);
    let held = folder_lock(&path, process, wait, || true);
    match &held.file {
        FileLock::Held(_) => {
            long_held().remove(&path);
        }
        FileLock::Busy => {
            if long_held().insert(path.clone()) {
                tracing::warn!(
                    "{} stayed held for {wait:?}, so frames are listed without it until it is \
                     free: another process may have stopped while writing. If it is running, a \
                     frame's index line could be lost (`blue-onyx-prism repair-index` writes it \
                     again)",
                    path.display()
                );
            }
        }
        FileLock::Broken(_) => tracing::debug!(
            "{}: appending without the folder lock (it could not be had)",
            path.display()
        ),
    }
    let out = append_line(&day.join(INDEX_FILE), &text);
    drop(held);
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
