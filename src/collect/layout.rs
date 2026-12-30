//! On-disk layout of the dataset folder (`docs/reference/file-formats.md`):
//! `<dir>/<scene>/<camera>/<YYYY-MM-DD>/<ts>_<request_id>.{jpg,json}`, one `index.jsonl` per day
//! folder, and `<dir>/review-queue.jsonl`. A new frame's day folder ([`day_folder`]) and `<ts>`
//! ([`crate::clock::Zone::frame_stamp`], `20261116T140211583-0800`) are in the configured
//! `timezone`; frames written before that key have UTC folders and `...Z` stems, and both read
//! alike ([`crate::clock::parse_frame_stamp`]).
//!
//! Its parts:
//! - `names`: the folder and file names, the listing of the day folders, and the check every path from
//!   outside goes through;
//! - `lines`: reading, appending to and replacing the JSONL files;
//! - `summary`: what the folder holds, rebuilt from the index files;
//! - `index`: a day folder's `index.jsonl` and the dataset's index lock;
//! - `frame`: making the dataset's folders and writing one frame;
//! - `stamp`: whether a day folder changed since it was read, asked without reading it;
//! - `review_queue`: `review-queue.jsonl`;
//! - `unread`: the reads that say when they failed, and the log line about it.
//!
//! This file holds what they share: the lock on a file of the dataset folder (`folder_lock`), when a
//! file counts as gone (`file_gone`), and the dataset folder a day folder belongs to (`index_root`).

use crate::fsx::{FileLock, Pauses, take_lock};
use std::path::Path;
use std::time::Duration;

mod frame;
mod index;
mod lines;
mod names;
mod review_queue;
mod stamp;
mod summary;
mod unread;

#[cfg(test)]
pub(crate) use frame::fail_frames_at;
pub use frame::{
    FrameStep, FrameWriteError, REENCODE_QUALITY, create_day, create_folder, write_frame,
    write_in_day,
};
#[cfg(test)]
pub(crate) use index::wait_for_index;
pub use index::{
    INDEX_FILE, INDEX_LOCK_FILE, INDEX_LOCK_WAIT, IndexLock, NoIndexLock, append_index, lock_index,
    read_index, rewrite_index, rewrite_index_locked,
};
pub(crate) use index::{index_stems, line_frame};
pub use lines::{JsonLines, append_line, append_lines, read_lines, write_atomic};
pub(crate) use names::date_ok;
pub use names::{
    Rel, SCENES, Walker, camera_day_dirs, camera_dir, camera_ok, day_dirs, day_dirs_checked,
    day_folder, is_frame_stem, is_os_metadata, parse_rel, resolve, safe_id,
};
#[cfg(test)]
pub(crate) use review_queue::before_queueing;
pub(crate) use review_queue::queue_unread;
pub use review_queue::{
    Compacted, QUEUE_LOCK_FILE, Queued, REVIEW_QUEUE_FILE, REVIEW_VERSION, ReviewLine,
    append_review, compact_review, damaged_lines, read_review,
};
pub(crate) use stamp::{DayStamp, FileStat, IndexLengths};
pub use summary::{CameraTotals, FrameRef, NEWEST_PER_BUCKET, NO_DETECTION, Summary};
#[cfg(test)]
pub(crate) use unread::{break_off, broken_at};
pub(crate) use unread::{index_lines, list, queue_lines};

/// Whether the dataset's file `path` is gone: nothing is there, not even a dangling link, while
/// `folder`, which it is in at some depth, can be looked at. "Not found" alone does not say so:
/// Windows answers that for every file of a share or drive that is itself gone. Any other error (a
/// share that timed out, a folder without rights) never does.
///
/// `folder` is the day folder where that must be there. A frame of the review queue may have lost
/// its day folder too, so there it is the dataset folder.
pub(crate) fn file_gone(path: &Path, folder: &Path) -> bool {
    // Asked again once the folder answered: a share that came back in between would vouch for a "not
    // found" from while it was away.
    let nothing = || super::config::nothing_at(path);
    nothing() && folder.is_dir() && nothing()
}

/// Whether the frame `rel` (`<scene>/<camera>/<date>/<stem>.jpg`) of the dataset `dir` is gone: its
/// image or its sidecar certainly is ([`file_gone`]).
pub(crate) fn frame_gone(dir: &Path, rel: &str) -> bool {
    parse_rel(rel).is_some_and(|r| {
        ["jpg", "json"]
            .iter()
            .any(|ext| file_gone(&r.to_path(dir, ext), dir))
    })
}

/// What [`folder_lock`] holds, released on drop.
#[derive(Debug)]
struct FolderLock {
    /// Before `_process`: the lock file goes first.
    file: FileLock,
    _process: std::sync::MutexGuard<'static, ()>,
}

/// The lock file `path` ([`take_lock`]) for the holder of `process`, this process's mutex of its
/// writers. A held lock is waited for at most `wait`, polling every 2 ms, and while `keep_waiting`
/// says yes. The caller decides what a lock it did not get means.
fn folder_lock(
    path: &Path,
    process: std::sync::MutexGuard<'static, ()>,
    wait: Duration,
    keep_waiting: impl FnMut() -> bool,
) -> FolderLock {
    let pauses = Pauses::fixed(Duration::from_millis(2));
    let file = take_lock(path, wait, pauses, keep_waiting);
    match &file {
        FileLock::Held(_) => {}
        FileLock::Busy => tracing::debug!("{}: still locked after {wait:?}", path.display()),
        FileLock::Broken(why) => tracing::debug!("{} {why}", path.display()),
    }
    FolderLock {
        file,
        _process: process,
    }
}

/// The folder [`INDEX_LOCK_FILE`] of the day folder `day` lives in: the dataset root
/// (`<root>/<scene>/<camera>/<date>`), or `day` itself when it is not in the layout.
fn index_root(day: &Path) -> &Path {
    let mut up = day.ancestors().skip(2);
    up.next()
        .and_then(Path::file_name)
        .and_then(|n| n.to_str())
        .filter(|n| SCENES.contains(n))
        .and_then(|_| up.next())
        .unwrap_or(day)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
