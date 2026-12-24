//! Disk hygiene: retention of the saved-image folder and a low-free-space warning.
//!
//! [`plan_prune`] is the pure decision (which files go), [`prune_saved_images`] applies it to
//! one folder, [`prune_dataset`] to the dataset collector's folder tree ([`crate::collect`]),
//! and [`spawn_sweeper`] runs them periodically on a background thread, reading the current
//! settings each tick so a config change applies without a restart. The dataset is pruned on
//! the collector's own thread (the collector's writes and the prune never meet; an import is the
//! other writer, see [`prune_dataset`]): the sweeper asks it to. The same thread runs the
//! storage sweep of rebuildable files once a day ([`crate::storage::sweep`]).
//!
//! Own files only (security audit S1): `save_image_path` may name a folder that holds other
//! files, so the saved-image prune counts and deletes only what the writer makes there, an
//! annotated `<stem>_od.jpg` and, beside it, its reference `<stem>.jpg` ([`saved_images()`]), one
//! saved image per pair, directly in the folder; anything else is never counted or touched. A
//! save-image folder that is, holds or lies inside a protected data folder
//! ([`crate::config::protected_conflict`]: `auth`, `tools`, `openvino`, `onnxruntime`) is never
//! pruned, by the sweeper or the image writer (warned once per folder); the dataset prune touches
//! only frames inside the collector's `<scene>/<camera>/<date>` day folders and runs wherever
//! `collect.dir` is. Between sweeps the image
//! writer keeps a running byte count and a free-space floor of [`MIN_FREE_MB`] (`worker/save.rs`),
//! so a burst cannot fill the disk in the ten minutes between two ticks.
//!
//! Crash repair (audit 2026-11 phase 2): the dataset prune's walk also finds what an interrupted
//! write or a killed pass left (stale temporary files, orphan sidecars, day folders whose index
//! names deleted frames, empty day folders) and puts it right ([`prune_dataset`]). Index rewrites
//! and folder removals hold the dataset's cross-process index lock, which the import's appends take
//! as well ([`crate::collect::layout::INDEX_LOCK_FILE`]).
//!
//! Stopping (audit 2026-11 phase 1): the dataset prune checks the collector's stop flag
//! ([`crate::collect::stop_requested`]) between two frames and handles one day at a time, its
//! `index.jsonl` rewritten as soon as that day's frames are gone, so a stop (or a kill) mid-prune
//! leaves no index line naming a deleted frame outside the day in hand. The storage sweep gets the
//! sweeper's cancel token and checks it between items, the saved-image prune between two
//! deletions. [`join_within`] is the bounded join of a stopping thread.
//!
//! Held locks: a dataset pass ends at the first dataset lock another process keeps
//! ([`PruneReport::busy`]), instead of deleting without it or waiting again for each frame or day.
//!
//! Idle cost (audit 2026-11 phase 6): the sweeper parks between ticks ([`crate::sync::nap`], one
//! wake-up per [`SWEEP_INTERVAL`]); [`plan_prune`] hands back the doomed entries themselves, so a
//! prune of n files is O(n log n); and a dataset walk takes the day folders that look unchanged
//! from a [`DayCache`] (two stats a day instead of a stat per file and a read per label file).
//! Whether the 10-minute tick walks the dataset at all is the collector's decision
//! ([`crate::collect::store::Store::prune_if_due`]).
//!
//! Its parts, their items re-exported here for the callers outside:
//! - `saved_images`: the saved images of the writer in one folder ([`saved_images()`]), their prune,
//!   and the folders it leaves alone;
//! - `dataset`: the walk of the dataset folder, its day cache ([`DayCache`]), its size
//!   ([`DatasetUsage`]), and the prune with its crash repair ([`prune_dataset`]);
//! - `sweeper`: the background thread and its ticks ([`spawn_sweeper`]), the free-space check
//!   ([`MIN_FREE_MB`], [`free_bytes`]) and the bounded join ([`join_within`]).
//!
//! This file holds what the prunes share: the decision ([`plan_prune`]) and the report
//! ([`PruneReport`]).

mod dataset;
mod saved_images;
mod sweeper;

pub use dataset::{
    DatasetUsage, DayCache, LEFTOVER_AGE, Survey, dataset_survey, dataset_usage, prune_dataset,
    prune_dataset_until, prune_dataset_with,
};
pub(crate) use saved_images::refused_folder;
pub use saved_images::{ANNOTATED_SUFFIX, prune_saved_images, saved_images};
pub use sweeper::{
    FIRST_SWEEP_DELAY, FREE_SPACE_WARN_INTERVAL, MIN_FREE_MB, SWEEP_INTERVAL, SweeperConfig,
    free_bytes, free_space_warning, join_within, low_space_message, spawn_sweeper,
};

use std::path::PathBuf;
use std::time::{Duration, SystemTime};

const BYTES_PER_MB: u64 = 1024 * 1024;
/// A file retention may delete: (path, modified time, bytes).
pub type Entry = (PathBuf, SystemTime, u64);
const SECS_PER_DAY: u64 = 24 * 60 * 60;

/// Which of `entries` (path, modified time, size) to delete, oldest first: first everything
/// older than `max_age`, then the oldest of the rest until the total is at most `max_bytes`.
/// `None` disables the respective limit. The entries themselves come back, so a caller reads each
/// one's size from it (audit 2026-11 phase 6: looking every doomed path up again in `entries` was
/// quadratic, minutes of a core on a large folder).
pub fn plan_prune(
    entries: &[(PathBuf, SystemTime, u64)],
    now: SystemTime,
    max_age: Option<Duration>,
    max_bytes: Option<u64>,
) -> Vec<&(PathBuf, SystemTime, u64)> {
    plan(entries, now, max_age, max_bytes)
        .into_iter()
        .map(|(_, e)| e)
        .collect()
}

/// [`plan_prune`] with each doomed entry's index in `entries`. O(n log n) in the entries.
fn plan(
    entries: &[(PathBuf, SystemTime, u64)],
    now: SystemTime,
    max_age: Option<Duration>,
    max_bytes: Option<u64>,
) -> Vec<(usize, &Entry)> {
    let mut sorted: Vec<(usize, &(PathBuf, SystemTime, u64))> =
        entries.iter().enumerate().collect();
    sorted.sort_by(|(_, a), (_, b)| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    let mut out = Vec::new();
    let mut kept = Vec::new();
    for (i, e) in sorted {
        let too_old =
            max_age.is_some_and(|age| now.duration_since(e.1).is_ok_and(|elapsed| elapsed > age));
        if too_old {
            out.push((i, e));
        } else {
            kept.push((i, e));
        }
    }
    if let Some(cap) = max_bytes {
        let mut total: u64 = kept.iter().map(|(_, e)| e.2).fold(0, u64::saturating_add);
        for (i, e) in kept {
            if total <= cap {
                break;
            }
            total = total.saturating_sub(e.2);
            out.push((i, e));
        }
    }
    out
}

/// What a prune pass did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PruneReport {
    /// Files deleted.
    pub deleted: usize,
    /// Bytes freed by the deleted files.
    pub freed_bytes: u64,
    /// Files that should have gone but could not be deleted.
    pub failed: usize,
    /// Prunable files left in the folder.
    pub remaining: usize,
    /// Their bytes ([`prune_saved_images`] only: what the image-save thread counts from).
    pub remaining_bytes: u64,
    /// The dataset's size after this pass ([`prune_dataset`] only).
    pub usage: DatasetUsage,
    /// The pass ended early for a stop ([`prune_dataset_until`], [`prune_saved_images`]); the
    /// rest goes at the next one.
    pub stopped: bool,
    /// The pass ended early because another process held this lock file of the dataset, the labels'
    /// or the index's ([`prune_dataset`]); the rest goes at the next one. [`Self::usage`] and
    /// [`Self::oldest_prunable`] still tell of the whole folder.
    pub busy: Option<&'static str>,
    /// Day folders an interrupted prune or write had left out of step, put right
    /// ([`prune_dataset`]: index lines of deleted frames dropped, emptied folders removed).
    pub repaired_days: usize,
    /// Sidecars whose image was gone, removed ([`prune_dataset`]).
    pub orphan_sidecars: usize,
    /// The modified time of the oldest deletable frame left ([`prune_dataset`]; None when none
    /// is, or the pass stopped in its walk).
    pub oldest_prunable: Option<SystemTime>,
    /// The figures may be too low ([`prune_dataset`]): a scene or camera folder could not be listed, a
    /// day not be read, or no day is there at all where some were. Such a pass deletes no more than a
    /// whole one: what it did not see stays, and counts toward no cap.
    pub incomplete: bool,
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
