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
//! annotated `<stem>_od.jpg` and, beside it, its reference `<stem>.jpg` ([`saved_images`]), one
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

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use tokio_util::sync::CancellationToken;

/// Free space under the data root below which the sweeper warns, in MB.
pub const MIN_FREE_MB: u64 = 1024;
/// Time between sweeps.
pub const SWEEP_INTERVAL: Duration = Duration::from_secs(10 * 60);
/// Delay before the first sweep after startup.
pub const FIRST_SWEEP_DELAY: Duration = Duration::from_secs(30);
/// A persisting low-space condition is logged at most this often.
pub const FREE_SPACE_WARN_INTERVAL: Duration = Duration::from_secs(60 * 60);
/// The end of the annotated image's name the saved-image writer gives it, `<stem>_od.jpg`
/// ([`crate::image::save_annotated`]); its reference copy (`save_ref_image`) is `<stem>.jpg`.
/// The pruner deletes only those two ([`saved_images`]): any other file in the folder stays.
pub const ANNOTATED_SUFFIX: &str = "_od.jpg";
/// The reference copy's extension, as the writer spells it.
const REFERENCE_EXT: &str = ".jpg";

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
    /// The pass ended early because another process held the dataset's label or index lock
    /// ([`prune_dataset`]); the rest goes at the next one. [`Self::usage`] and
    /// [`Self::oldest_prunable`] still tell of the whole folder.
    pub busy: bool,
    /// Day folders an interrupted prune or write had left out of step, put right
    /// ([`prune_dataset`]: index lines of deleted frames dropped, emptied folders removed).
    pub repaired_days: usize,
    /// Sidecars whose image was gone, removed ([`prune_dataset`]).
    pub orphan_sidecars: usize,
    /// The modified time of the oldest deletable frame left ([`prune_dataset`]; None when none
    /// is, or the pass stopped in its walk).
    pub oldest_prunable: Option<SystemTime>,
}

/// How the dataset folder's frames (image + sidecar, label files not counted) divide up. The size
/// cap applies to `prunable_bytes`, the one figure the collector compares with it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct DatasetUsage {
    /// Frames retention may delete.
    pub prunable_bytes: u64,
    /// Reviewed frames and frames with a human decision
    /// ([`LabelFile::has_human_decision`](crate::collect::labels::LabelFile::has_human_decision)):
    /// never deleted, outside the cap.
    pub protected_bytes: u64,
    pub protected_frames: u64,
    /// Images someone put into a day folder ([`walk_day`]: no sidecar, no index line, no human
    /// decision): never deleted, outside the cap.
    pub hand_placed_bytes: u64,
    pub hand_placed_frames: u64,
}

impl DatasetUsage {
    /// Add another folder's figures.
    fn add(&mut self, o: &Self) {
        for (mine, theirs) in [
            (&mut self.prunable_bytes, o.prunable_bytes),
            (&mut self.protected_bytes, o.protected_bytes),
            (&mut self.protected_frames, o.protected_frames),
            (&mut self.hand_placed_bytes, o.hand_placed_bytes),
            (&mut self.hand_placed_frames, o.hand_placed_frames),
        ] {
            *mine = mine.saturating_add(theirs);
        }
    }
}

/// The saved images of the writer directly in `dir` ([`ANNOTATED_SUFFIX`]): one entry per
/// annotated image `<stem>_od.jpg`, with its time and the size of it plus its reference copy
/// `<stem>.jpg` when that exists (the two go together, so a reference never outlives its
/// annotated image and is never left unowned), and the reference of each entry that has one.
/// Regular files only (a symlink is never followed or listed), named exactly as the writer names
/// them; every other file (a `.png`, a `.jpg` with no `_od.jpg` beside it, anything the user put
/// there, and macOS's `._*` / `.DS_Store` metadata files even when named like the writer's,
/// [`crate::collect::layout::is_os_metadata`]) is not listed, so retention never deletes it. A
/// missing folder lists nothing.
pub fn saved_images(
    dir: &Path,
) -> Result<(Vec<Entry>, std::collections::HashMap<PathBuf, PathBuf>)> {
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok((Vec::new(), std::collections::HashMap::new()));
        }
        Err(e) => return Err(e).with_context(|| format!("listing {}", dir.display())),
    };
    // Regular files by name, with their time and size. `DirEntry::file_type` / `metadata` do
    // not follow symlinks.
    let mut files: std::collections::BTreeMap<String, (SystemTime, u64)> =
        std::collections::BTreeMap::new();
    for ent in rd.flatten() {
        let Ok(ft) = ent.file_type() else { continue };
        if !ft.is_file() {
            continue;
        }
        let Some(name) = ent.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if !name.ends_with(REFERENCE_EXT) || crate::collect::layout::is_os_metadata(&name) {
            continue;
        }
        let Ok(meta) = ent.metadata() else { continue };
        let Ok(modified) = meta.modified() else {
            continue;
        };
        files.insert(name, (modified, meta.len()));
    }
    // The references first: a `<stem>.jpg` beside `<stem>_od.jpg` belongs to that one, even when
    // its own name ends in `_od.jpg` (an upload named `x_od.jpg` makes `x_od_od.jpg` and
    // `x_od.jpg`).
    let reference_of = |od: &str| {
        od.strip_suffix(ANNOTATED_SUFFIX)
            .map(|stem| format!("{stem}{REFERENCE_EXT}"))
    };
    let references: std::collections::HashSet<String> = files
        .keys()
        .filter_map(|n| reference_of(n))
        .filter(|r| files.contains_key(r))
        .collect();
    let mut entries = Vec::new();
    let mut pairs = std::collections::HashMap::new();
    for (name, (modified, len)) in &files {
        if !name.ends_with(ANNOTATED_SUFFIX) || references.contains(name) {
            continue;
        }
        let path = dir.join(name);
        let mut bytes = *len;
        if let Some(r) = reference_of(name)
            && let Some((_, rlen)) = files.get(&r)
        {
            bytes = bytes.saturating_add(*rlen);
            pairs.insert(path.clone(), dir.join(r));
        }
        entries.push((path, *modified, bytes));
    }
    Ok((entries, pairs))
}

/// Delete the oldest saved images of the writer directly in `dir` ([`saved_images`]: each
/// `<stem>_od.jpg` with its `<stem>.jpg`; no recursion, symlinks and every other file never
/// touched) until none is older than `max_age_days` and their total is at most `max_mb`. 0
/// disables a limit. A missing folder is not an error. `stop` is checked between two deletions:
/// once it is cancelled the pass ends with [`PruneReport::stopped`] (the service's stop joins the
/// sweeper thread running it), and the next pass goes on. The counts are of saved images (an
/// annotated image and its reference count once).
pub fn prune_saved_images(
    dir: &Path,
    max_age_days: u32,
    max_mb: u64,
    stop: &CancellationToken,
) -> Result<PruneReport> {
    let (entries, pairs) = saved_images(dir)?;
    let age =
        (max_age_days > 0).then(|| Duration::from_secs(u64::from(max_age_days) * SECS_PER_DAY));
    let cap = (max_mb > 0).then(|| max_mb.saturating_mul(BYTES_PER_MB));
    // The reference first: a stop or a failure between the two leaves the annotated image,
    // which still owns nothing and is pruned at the next pass.
    let report = delete_planned(&entries, SystemTime::now(), age, cap, stop, &mut |p| {
        if let Some(r) = pairs.get(p) {
            match std::fs::remove_file(r) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
                _ => {}
            }
        }
        std::fs::remove_file(p)
    });
    if report.deleted > 0 || report.failed > 0 || report.stopped {
        tracing::info!(
            "saved images in {}: deleted {} file(s) ({} MB), {} failed, {} left{}",
            dir.display(),
            report.deleted,
            report.freed_bytes / BYTES_PER_MB,
            report.failed,
            report.remaining,
            if report.stopped {
                "; stopped early because the service is stopping, the next pass goes on"
            } else {
                ""
            }
        );
    }
    Ok(report)
}

/// [`prune_saved_images`]'s plan and deletions over `entries`, each doomed file removed with
/// `remove` and its size read from its entry; `stop` is checked before each removal. A file
/// already gone (`NotFound`: the image-save thread and the sweeper both prune the folder, and the
/// other got there first) is neither deleted nor failed here; it only leaves the remaining count.
fn delete_planned(
    entries: &[(PathBuf, SystemTime, u64)],
    now: SystemTime,
    max_age: Option<Duration>,
    max_bytes: Option<u64>,
    stop: &CancellationToken,
    remove: &mut dyn FnMut(&Path) -> std::io::Result<()>,
) -> PruneReport {
    let mut report = PruneReport {
        remaining: entries.len(),
        remaining_bytes: entries.iter().map(|e| e.2).fold(0, u64::saturating_add),
        ..PruneReport::default()
    };
    for (path, _, size) in plan_prune(entries, now, max_age, max_bytes) {
        if stop.is_cancelled() {
            report.stopped = true;
            break;
        }
        match remove(path) {
            Ok(()) => {
                report.deleted += 1;
                report.freed_bytes = report.freed_bytes.saturating_add(*size);
                report.remaining = report.remaining.saturating_sub(1);
                report.remaining_bytes = report.remaining_bytes.saturating_sub(*size);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                report.remaining = report.remaining.saturating_sub(1);
                report.remaining_bytes = report.remaining_bytes.saturating_sub(*size);
            }
            Err(e) => {
                report.failed += 1;
                tracing::debug!("retention: removing {}: {e}", path.display());
            }
        }
    }
    report
}

/// How old a leftover of an interrupted write must be before a cleaning walk removes it (a
/// temporary file of [`crate::fsx::write_atomic`], an orphan sidecar): older than any write in
/// progress, so a live writer in this or another process never loses one.
pub const LEFTOVER_AGE: Duration = Duration::from_secs(60 * 60);

/// What [`walk_dataset`] found.
#[derive(Debug, Default)]
struct Walked {
    /// The frames retention may delete, as (path, modified, bytes).
    entries: Vec<(PathBuf, SystemTime, u64)>,
    usage: DatasetUsage,
    /// Day folders an interrupted prune or write left out of step (cleaning walks only): an
    /// `index.jsonl` naming a frame whose image is not in the folder, or nothing in the folder at
    /// all but perhaps an index. [`prune_dataset`] rewrites their index and removes the emptied folders.
    repair: Vec<PathBuf>,
    cleaning: Cleaning,
}

/// The cleaning of a walk ([`walk_dataset`]).
#[derive(Debug, Default)]
struct Cleaning {
    /// Leftovers are removed. Off for a walk that only counts, and for the rest of one that met a
    /// held label lock.
    on: bool,
    /// Another process held the label lock ([`Removal::Busy`](crate::collect::labels::Removal)).
    busy: bool,
    /// Orphan sidecars removed.
    orphan_sidecars: usize,
}

impl Cleaning {
    /// Remove the leftover `path` of the frame of `label_file` under the label lock, unless that
    /// one is protected; true when it is gone. A held lock ends the cleaning.
    fn remove(&mut self, label_file: &Path, path: &Path) -> bool {
        use crate::collect::labels::{Removal, unless_protected};
        match unless_protected(label_file, || std::fs::remove_file(path)) {
            Removal::Done(r) => r.is_ok(),
            Removal::Protected => false,
            Removal::Busy => {
                self.on = false;
                self.busy = true;
                false
            }
        }
    }
}

fn is_stale(now: SystemTime, modified: SystemTime) -> bool {
    now.duration_since(modified).is_ok_and(|d| d > LEFTOVER_AGE)
}

/// A folder or file time this close to the walk (or later than it) may still change unseen within
/// the file system's time resolution, so that day is not kept in a [`DayCache`] (the review index's
/// day stat uses the same window).
const RACY_WINDOW: Duration = Duration::from_secs(2);

/// How a day folder looked when it was walked: its own modified time and its `index.jsonl`'s length
/// and modified time. Every change a walk could see moves one of them: frames, sidecars, label files
/// and temporary files are created, renamed into place or removed in the folder (each moves the
/// folder's time), and index lines are appended (length and time).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DayKey {
    folder: SystemTime,
    index: Option<(u64, Option<SystemTime>)>,
}

impl DayKey {
    /// The key of `day` now; None when it is too fresh to trust ([`RACY_WINDOW`]) or unreadable.
    fn of(day: &Path, now: SystemTime) -> Option<Self> {
        let folder = std::fs::metadata(day).ok()?.modified().ok()?;
        let index = std::fs::metadata(day.join(crate::collect::layout::INDEX_FILE))
            .ok()
            .map(|m| (m.len(), m.modified().ok()));
        let racy = |t: SystemTime| !now.duration_since(t).is_ok_and(|d| d >= RACY_WINDOW);
        let fresh = racy(folder) || index.is_some_and(|(_, t)| t.is_none_or(racy));
        (!fresh).then_some(Self { folder, index })
    }
}

/// One day folder's part of a walk.
#[derive(Debug, Clone, Default)]
struct DayWalk {
    entries: Vec<(PathBuf, SystemTime, u64)>,
    usage: DatasetUsage,
    /// Needs the repair of [`Walked::repair`].
    repair: bool,
    /// Walked with `clean` (only then is `repair` known).
    cleaned: bool,
    /// The day's index was needed and could not be read: not kept in the cache, so the next walk
    /// asks it again.
    index_unread: bool,
}

/// What earlier walks found in each day folder of one dataset folder, reused while the day looks
/// unchanged ([`DayKey`]): a walk then costs two stats for such a day instead of a stat of every
/// file and a read of every label file (audit 2026-11 phase 6). The owner (the collector's
/// [`crate::collect::store::Store`]) clears it now and then ([`Self::clear`]) so a file system
/// whose folder times do not move (some network shares) is walked in full anyway. A stale entry
/// can only list a frame whose label file changed meanwhile: each frame's label file is read
/// again, under the label write lock, right before it goes, so a frame with human work is never
/// deleted on the cache's word.
#[derive(Debug, Default)]
pub struct DayCache {
    root: Option<PathBuf>,
    days: std::collections::HashMap<PathBuf, (DayKey, DayWalk)>,
    /// Days walked (not taken from the cache), for tests.
    walked: usize,
}

impl DayCache {
    /// Forget every day: the next walk reads them all.
    pub fn clear(&mut self) {
        self.root = None;
        self.days.clear();
    }

    /// Day folders read from disk by the walks so far (the rest came from the cache).
    pub fn days_walked(&self) -> usize {
        self.walked
    }

    /// Day folders kept.
    pub fn len(&self) -> usize {
        self.days.len()
    }

    /// Whether no day is kept.
    pub fn is_empty(&self) -> bool {
        self.days.is_empty()
    }

    /// Point the cache at `dir`, forgetting another folder's days.
    fn root_at(&mut self, dir: &Path) {
        if self.root.as_deref() != Some(dir) {
            self.days.clear();
            self.root = Some(dir.to_path_buf());
        }
    }
}

/// The frames of the dataset folder `dir` retention may delete and how the folder divides up.
/// `stop` is asked between two day folders: once it says yes the walk ends there, incomplete
/// (the caller checks `stop` again). A day folder that looks as it did at an earlier walk
/// ([`DayKey`]) is taken from `cache` (a cleaning walk takes only what a cleaning walk found);
/// the rest are read and kept there.
///
/// With `clean` (audit 2026-11 phase 2), what an interrupted write or prune left is dealt with on
/// the way, each kind matched exactly:
/// - [`crate::fsx::write_atomic`]'s temporary files ([`crate::fsx::is_temp_name`]) older than
///   [`LEFTOVER_AGE`] are removed;
/// - a label file whose image is gone, unless it holds human work;
/// - an orphan sidecar: a regular file `<stem>.json` (never `*.labels.json`) whose stem is a frame
///   stem ([`layout::is_frame_stem`]) and that is that frame's record ([`is_sidecar`]), older than
///   [`LEFTOVER_AGE`], with no `<stem>.jpg` on disk and no protected label file. Images go in before their sidecar, so only a deletion that stopped
///   part way leaves one;
/// - the day folders to repair ([`Walked::repair`]) are listed, by reading their index.
///
/// A label lock another process holds ends the cleaning ([`Cleaning::busy`]), not the walk: the rest
/// is only counted, as the collector goes by these figures until its next pass.
///
/// A day taken from the cache is not cleaned this time (its leftovers wait for the walk that
/// reads it again; the cache's owner clears it at least hourly).
///
/// A frame whose image and sidecar are in but whose index line is not (a kill between the two) is
/// not repaired: the caps still count and delete it, and adding its line would race the writer.
/// An image with neither a sidecar nor an index line is someone's own ([`walk_day`]): counted, never
/// deleted (the Review tab's Rescan folder lists it).
fn walk_dataset(
    dir: &Path,
    now: SystemTime,
    clean: bool,
    stop: &dyn Fn() -> bool,
    cache: &mut DayCache,
) -> Walked {
    use crate::collect::layout;
    cache.root_at(dir);
    let mut out = Walked::default();
    out.cleaning.on = clean;
    let mut seen = std::collections::HashSet::new();
    let mut complete = true;
    for day in layout::day_dirs(dir) {
        if stop() {
            complete = false;
            break;
        }
        let key = DayKey::of(&day, now);
        let cached = cache
            .days
            .get(&day)
            .filter(|(k, w)| Some(*k) == key && (w.cleaned || !out.cleaning.on))
            .map(|(_, w)| w.clone());
        let walk = match cached {
            Some(w) => w,
            None => {
                cache.walked = cache.walked.saturating_add(1);
                let w = walk_day(&day, now, &mut out.cleaning);
                match key.filter(|_| !w.index_unread) {
                    Some(k) => {
                        cache.days.insert(day.clone(), (k, w.clone()));
                    }
                    None => {
                        cache.days.remove(&day);
                    }
                }
                w
            }
        };
        out.usage.add(&walk.usage);
        out.entries.extend(walk.entries);
        if out.cleaning.on && walk.repair {
            out.repair.push(day.clone());
        }
        seen.insert(day);
    }
    if complete {
        // Day folders that are gone.
        cache.days.retain(|d, _| seen.contains(d));
    }
    out
}

/// [`walk_dataset`]'s reading of one day folder.
///
/// Every frame the collector or an import writes has a frame's name ([`layout::is_frame_stem`]), a
/// sidecar and an index line. An image without a line is collected only when it has the other two
/// (a dataset copied without its index); any other was put there by someone, and is not retention's to
/// delete: it is counted on its own ([`DatasetUsage::hand_placed_frames`]), and the files beside it
/// stay. A `<stem>.json` is a sidecar only when it reads as this frame's record ([`is_sidecar`]: LabelMe
/// writes that name beside any image, and one can carry a frame's name); it is read only for an image
/// without a line. A line without a sidecar is a collected frame that lost its sidecar,
/// deleted like the others. An index that is missing, cannot be read or has that line damaged says
/// nothing. The index is read at most once.
///
/// [`layout::is_frame_stem`]: crate::collect::layout::is_frame_stem
fn walk_day(day: &Path, now: SystemTime, cleaning: &mut Cleaning) -> DayWalk {
    use crate::collect::{labels, layout};
    use std::collections::HashSet;
    let mut out = DayWalk {
        cleaned: cleaning.on,
        ..DayWalk::default()
    };
    let Ok(rd) = std::fs::read_dir(day) else {
        return out;
    };
    // What is still in the folder, and the stems of its images.
    let mut left = 0usize;
    let mut has_index = false;
    let mut images: HashSet<String> = HashSet::new();
    let mut index: Option<DayIndex> = None;
    for ent in rd.flatten() {
        left += 1;
        let Ok(ft) = ent.file_type() else { continue };
        if !ft.is_file() {
            continue;
        }
        let path = ent.path();
        let name = ent.file_name().to_string_lossy().into_owned();
        // Not ours (`._<name>` AppleDouble, `.DS_Store`): no frame, never read or deleted.
        if layout::is_os_metadata(&name) {
            continue;
        }
        has_index |= name == layout::INDEX_FILE;
        let Ok(meta) = ent.metadata() else { continue };
        let modified = meta.modified().unwrap_or(now);
        if crate::fsx::is_temp_name(&name) {
            if cleaning.on && is_stale(now, modified) && std::fs::remove_file(&path).is_ok() {
                left -= 1;
            }
            continue;
        }
        // A run that was labelling a frame as it went leaves a label file behind.
        if let Some(stem) = name.strip_suffix(labels::LABELS_SUFFIX) {
            if cleaning.on && image_gone(day, stem) && cleaning.remove(&path, &path) {
                left -= 1;
            }
            continue;
        }
        if let Some(stem) = name.strip_suffix(".json") {
            let label_file = day.join(format!("{stem}{}", labels::LABELS_SUFFIX));
            if cleaning.on
                && layout::is_frame_stem(stem)
                && is_stale(now, modified)
                && image_gone(day, stem)
                && !labels::is_protected(&label_file)
                && is_sidecar(day, stem)
                && cleaning.remove(&label_file, &path)
            {
                tracing::debug!("retention: removed the orphan sidecar {}", path.display());
                cleaning.orphan_sidecars += 1;
                left -= 1;
            }
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) != Some("jpg") {
            continue;
        }
        let stem = name.strip_suffix(".jpg").unwrap_or(&name);
        images.insert(stem.to_string());
        let sidecar = std::fs::symlink_metadata(path.with_extension("json"))
            .ok()
            .filter(|m| m.file_type().is_file());
        let size = meta
            .len()
            .saturating_add(sidecar.as_ref().map_or(0, |m| m.len()));
        if labels::is_protected(&labels::path_of_frame(&path)) {
            out.usage.protected_bytes = out.usage.protected_bytes.saturating_add(size);
            out.usage.protected_frames += 1;
        } else if !index
            .get_or_insert_with(|| DayIndex::read(day))
            .ids
            .contains(stem)
            && !(sidecar.is_some() && layout::is_frame_stem(stem) && is_sidecar(day, stem))
        {
            out.usage.hand_placed_bytes = out.usage.hand_placed_bytes.saturating_add(size);
            out.usage.hand_placed_frames += 1;
        } else {
            out.usage.prunable_bytes = out.usage.prunable_bytes.saturating_add(size);
            out.entries.push((path, modified, size));
        }
    }
    // Ended by a held lock part way: the next cleaning walk reads the day again.
    out.cleaned = cleaning.on;
    out.repair = cleaning.on
        && (left == 0 || {
            let index = index.get_or_insert_with(|| DayIndex::read(day));
            // Only its index left: lines that name no frame, which the rewrite then deletes.
            (left == 1 && has_index && !index.unread) || index.names_a_missing_image(day, &images)
        });
    out.index_unread = index.is_some_and(|i| i.unread);
    out
}

/// The frame stems a day folder's `index.jsonl` lists (none when it is missing).
struct DayIndex {
    ids: std::collections::HashSet<String>,
    /// It exists and could not be read.
    unread: bool,
}

impl DayIndex {
    fn read(day: &Path) -> Self {
        use crate::collect::{layout, record::IndexLine};
        let index = layout::read_lines::<IndexLine>(&day.join(layout::INDEX_FILE));
        Self {
            unread: index.failed.is_some(),
            // As the rewrite sees them: an id with a damaged byte names no frame, so its line
            // stays and is nothing to repair.
            ids: index
                .lines
                .into_iter()
                .map(|l| l.id)
                .filter(|id| layout::names_a_frame(id))
                .collect(),
        }
    }

    /// Whether it lists a frame whose image is gone from `day`: not among `images` (the folder's
    /// listing), and gone for the rewrite too ([`layout::image_gone`]), or the day would be taken for
    /// repaired at every pass. An index that cannot be read names nothing here (the rewrite would
    /// refuse it anyway).
    ///
    /// [`layout::image_gone`]: crate::collect::layout::image_gone
    fn names_a_missing_image(
        &self,
        day: &Path,
        images: &std::collections::HashSet<String>,
    ) -> bool {
        let gone = |id: &str| crate::collect::layout::image_gone(&day.join(format!("{id}.jpg")));
        self.ids.iter().any(|id| !images.contains(id) && gone(id))
    }
}

/// Whether `<day>/<stem>.json` is the sidecar of the frame `stem`
/// ([`crate::collect::reindex::sidecar_of`]).
fn is_sidecar(day: &Path, stem: &str) -> bool {
    crate::collect::reindex::sidecar_of(day, stem).is_ok()
}

/// Whether the image `<day>/<stem>.jpg` is gone: nothing of that name, not even a symlink. One the
/// system would not look at (a share that timed out) is not.
fn image_gone(day: &Path, stem: &str) -> bool {
    std::fs::symlink_metadata(day.join(format!("{stem}.jpg")))
        .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
}

/// How the frames of the dataset folder `dir` divide up (reads every label file; call it off the
/// async runtime). A missing folder is empty.
pub fn dataset_usage(dir: &Path) -> DatasetUsage {
    dataset_survey(dir, &mut DayCache::default()).usage
}

/// What a walk of the dataset folder knows that decides whether retention has work there.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Survey {
    pub usage: DatasetUsage,
    /// The modified time of the oldest frame retention may delete, None when there is none: the
    /// age cap has nothing to do before this frame is `max_age_days` old.
    pub oldest_prunable: Option<SystemTime>,
}

/// [`dataset_usage`] and the oldest deletable frame, days that look unchanged taken from `cache`
/// (nothing is cleaned or deleted).
pub fn dataset_survey(dir: &Path, cache: &mut DayCache) -> Survey {
    let w = walk_dataset(dir, SystemTime::now(), false, &|| false, cache);
    Survey {
        usage: w.usage,
        oldest_prunable: w.entries.iter().map(|e| e.1).min(),
    }
}

/// Delete the oldest frames of the dataset folder `dir` (`<scene>/<camera>/<date>/<stem>.jpg`
/// with its `.json` sidecar and `.labels.json`, see `docs/reference/file-formats.md`) until none is older than
/// `max_age_days` and the deletable frames total at most `max_bytes` (0 disables a limit), then
/// drop the deleted frames from their day's `index.jsonl` and remove emptied folders. Reviewed
/// frames, frames with a human decision and images someone put into a day folder ([`walk_day`]) are
/// never deleted and do not count toward the cap; a
/// label file with nothing human on it (an auto-label run writes one even when it finds nothing)
/// goes with its frame. Only those names are touched (no symlinks, nothing outside the layout,
/// never `review-queue.jsonl`).
///
/// Crash repair (audit 2026-11 phase 2): what an interrupted write or an earlier pass that was
/// killed left behind is put right on the way ([`walk_dataset`]): temporary files and orphan
/// sidecars older than [`LEFTOVER_AGE`] go, and each day folder whose index names a frame whose
/// image is gone, or that holds nothing (or only an index), gets the same index rewrite and folder removal as a day
/// whose frames were just deleted. A missing folder is not an error.
///
/// Writers: the collector thread, where this runs, and an import (a job thread of the service or a
/// `train import` process) write frames and index lines into the same day folders. Each day's
/// index rewrite and the removal of its emptied folders run under the dataset's index lock
/// ([`crate::collect::layout::lock_index`]), which every index append takes too, so no appended
/// line is lost; an import whose freshly made, still empty day folder goes makes it again
/// ([`crate::collect::layout::write_in_day`]). Label files can change at any time, so each frame's
/// is read again, under the label write lock, right before the frame goes.
///
/// Neither lock is taken while the other is held, and another process that keeps one ends the pass
/// ([`PruneReport::busy`]): nothing is deleted without the label lock
/// ([`crate::collect::labels::unless_protected`], a short wait), since the holder may be writing the
/// labels of that very frame, and no second day waits for the index lock. The day in hand still gets
/// its index in step when the index lock is free. Stops between two frames when the collector
/// thread running it is asked to stop ([`crate::collect::stop_requested`]; never elsewhere).
pub fn prune_dataset(dir: &Path, max_age_days: u32, max_bytes: u64) -> Result<PruneReport> {
    prune_dataset_until(
        dir,
        max_age_days,
        max_bytes,
        &crate::collect::stop_requested,
    )
}

/// [`prune_dataset`], asking `stop` between two frames (and between two day folders of the walk):
/// once it says yes the pass ends with [`PruneReport::stopped`]. The doomed frames go one day
/// folder at a time, the days in the order of their oldest doomed frame, and each day's index is
/// rewritten (and its emptied folders removed) as soon as its frames are gone, before the next
/// day starts: a stop, or a kill, leaves at most the day in hand with index lines of deleted
/// frames, and the readers skip a line whose image is gone.
pub fn prune_dataset_until(
    dir: &Path,
    max_age_days: u32,
    max_bytes: u64,
    stop: &dyn Fn() -> bool,
) -> Result<PruneReport> {
    prune_dataset_with(dir, max_age_days, max_bytes, stop, &mut DayCache::default())
}

/// [`prune_dataset_until`], the walk taking the days that look unchanged from `cache`
/// ([`DayCache`]); the days it deletes from are dropped from the cache, so the next walk reads
/// them again. [`PruneReport::oldest_prunable`] is the oldest deletable frame left.
pub fn prune_dataset_with(
    dir: &Path,
    max_age_days: u32,
    max_bytes: u64,
    stop: &dyn Fn() -> bool,
    cache: &mut DayCache,
) -> Result<PruneReport> {
    prune_dataset_at(dir, max_age_days, max_bytes, stop, cache, SystemTime::now())
}

/// [`prune_dataset_with`] as of `now` (tests move it past [`RACY_WINDOW`]).
fn prune_dataset_at(
    dir: &Path,
    max_age_days: u32,
    max_bytes: u64,
    stop: &dyn Fn() -> bool,
    cache: &mut DayCache,
    now: SystemTime,
) -> Result<PruneReport> {
    use crate::collect::labels::{self, Removal};
    use std::collections::HashMap;
    if !dir.is_dir() {
        cache.clear();
        return Ok(PruneReport::default());
    }
    let Walked {
        entries,
        mut usage,
        mut repair,
        cleaning,
    } = walk_dataset(dir, now, true, stop, cache);
    if stop() {
        // The walk may be incomplete: a cap decided on it would be wrong.
        tracing::info!(
            "dataset retention of {} stopped before it deleted anything (the service is \
             stopping); the next pass applies the caps",
            dir.display()
        );
        return Ok(PruneReport {
            remaining: entries.len(),
            usage,
            stopped: true,
            orphan_sidecars: cleaning.orphan_sidecars,
            ..PruneReport::default()
        });
    }
    let age =
        (max_age_days > 0).then(|| Duration::from_secs(u64::from(max_age_days) * SECS_PER_DAY));
    let cap = (max_bytes > 0).then_some(max_bytes);
    let mut doomed = plan(&entries, now, age, cap);
    let mut report = PruneReport {
        remaining: entries.len(),
        orphan_sidecars: cleaning.orphan_sidecars,
        ..PruneReport::default()
    };
    // The lock file another process holds: the pass ends there.
    let mut held: Option<&str> = None;
    if cleaning.busy {
        held = Some(labels::LOCK_FILE);
        doomed.clear();
        repair.clear();
    }
    // Entries no longer deletable after this pass: deleted, or protected meanwhile.
    let mut gone = vec![false; entries.len()];
    let mut to_repair: std::collections::HashSet<&Path> =
        repair.iter().map(PathBuf::as_path).collect();
    // One day folder at a time, oldest doomed frame first.
    let mut days: Vec<(&Path, Vec<(usize, &Entry)>)> = Vec::new();
    let mut day_of: HashMap<&Path, usize> = HashMap::new();
    for (i, e) in doomed {
        let day = e.0.parent().unwrap_or(Path::new(""));
        let at = *day_of.entry(day).or_insert_with(|| {
            days.push((day, Vec::new()));
            days.len() - 1
        });
        if let Some((_, frames)) = days.get_mut(at) {
            frames.push((i, e));
        }
    }
    for (day, frames) in &days {
        let mut deleted_here = false;
        // Its files change now: the next walk reads it again.
        cache.days.remove(*day);
        for &(i, (path, _, size)) in frames {
            if stop() {
                report.stopped = true;
                break;
            }
            let size = *size;
            let label_file = labels::path_of_frame(path);
            let removed = labels::unless_protected(&label_file, || {
                std::fs::remove_file(path)?;
                for extra in [path.with_extension("json"), label_file.clone()] {
                    if let Err(e) = std::fs::remove_file(&extra)
                        && e.kind() != std::io::ErrorKind::NotFound
                    {
                        tracing::debug!("retention: removing {}: {e}", extra.display());
                    }
                }
                Ok::<(), std::io::Error>(())
            });
            match removed {
                // A reviewer got to it during this pass.
                Removal::Protected => {
                    usage.prunable_bytes = usage.prunable_bytes.saturating_sub(size);
                    usage.protected_bytes = usage.protected_bytes.saturating_add(size);
                    usage.protected_frames += 1;
                    report.remaining = report.remaining.saturating_sub(1);
                    if let Some(g) = gone.get_mut(i) {
                        *g = true;
                    }
                }
                Removal::Done(Ok(())) => {
                    usage.prunable_bytes = usage.prunable_bytes.saturating_sub(size);
                    if let Some(g) = gone.get_mut(i) {
                        *g = true;
                    }
                    report.deleted += 1;
                    report.freed_bytes = report.freed_bytes.saturating_add(size);
                    report.remaining = report.remaining.saturating_sub(1);
                    deleted_here = true;
                }
                Removal::Done(Err(e)) => {
                    report.failed += 1;
                    tracing::debug!("retention: removing {}: {e}", path.display());
                }
                Removal::Busy => {
                    if stop() {
                        report.stopped = true;
                    } else {
                        held = Some(labels::LOCK_FILE);
                    }
                    break;
                }
            }
        }
        let repairing = to_repair.remove(*day) && held.is_none();
        if deleted_here || repairing {
            if finish_day(day) {
                report.repaired_days += usize::from(repairing);
            } else if stop() {
                report.stopped = true;
            } else {
                held = held.or(Some(crate::collect::layout::INDEX_LOCK_FILE));
            }
        }
        if report.stopped || held.is_some() {
            break;
        }
    }
    // The days left out of step that lost no frame in this pass, in walk order.
    for day in &repair {
        if report.stopped || held.is_some() {
            break;
        }
        if !to_repair.contains(day.as_path()) {
            continue;
        }
        if stop() {
            report.stopped = true;
            break;
        }
        cache.days.remove(day);
        if finish_day(day) {
            report.repaired_days += 1;
        } else if stop() {
            report.stopped = true;
        } else {
            held = Some(crate::collect::layout::INDEX_LOCK_FILE);
        }
    }
    report.busy = held.is_some();
    if report.repaired_days > 0 || report.orphan_sidecars > 0 {
        tracing::info!(
            "dataset in {}: repaired {} day folder(s) and removed {} orphan sidecar(s) left by an \
             interrupted write or retention pass (a crash or a forced stop): index lines of \
             deleted frames dropped, empty folders removed",
            dir.display(),
            report.repaired_days,
            report.orphan_sidecars
        );
    }
    report.usage = usage;
    report.oldest_prunable = entries
        .iter()
        .zip(&gone)
        .filter(|(_, gone)| !**gone)
        .map(|(e, _)| e.1)
        .min();
    if let Some(lock) = held {
        tracing::warn!(
            "dataset in {}: the clean-up ended early because another process holds {lock} (a \
             `blue-onyx-prism train` command writing here, or one that hangs): deleted {} \
             frame(s) ({} MB), {} failed, {} left. The next pass goes on",
            dir.display(),
            report.deleted,
            report.freed_bytes / BYTES_PER_MB,
            report.failed,
            report.remaining
        );
    } else if report.deleted > 0 || report.failed > 0 || report.stopped {
        tracing::info!(
            "dataset in {}: deleted {} frame(s) ({} MB), {} failed, {} left{}",
            dir.display(),
            report.deleted,
            report.freed_bytes / BYTES_PER_MB,
            report.failed,
            report.remaining,
            if report.stopped {
                "; stopped early because the service is stopping, the next pass goes on"
            } else {
                ""
            }
        );
    }
    Ok(report)
}

/// After frames of `day` were deleted (or the walk found it out of step): its index without them,
/// and the emptied day, camera and scene folders removed (`remove_dir` fails on a non-empty one),
/// all under the dataset's index lock, so an append of an import is never lost to the rewrite.
/// When the lock cannot be had (another process holds it past the wait, or the service is
/// stopping) the day is left as it is, and false: this pass ends, and the next finds the day out of
/// step and finishes it.
fn finish_day(day: &Path) -> bool {
    use crate::collect::layout;
    let lock = match layout::lock_index(day) {
        Ok(lock) => lock,
        Err(e) => {
            // The pass says so in its one line.
            tracing::debug!("dataset retention: {e:#}");
            return false;
        }
    };
    if let Err(e) = layout::rewrite_index_locked(day, &lock) {
        tracing::warn!("dataset retention: {e:#}");
    }
    let mut p = Some(day);
    for _ in 0..3 {
        let Some(d) = p else { break };
        if std::fs::remove_dir(d).is_err() {
            break;
        }
        p = d.parent();
    }
    drop(lock);
    true
}

/// A warning text when the file system holding `data_root` has less than `min_free_mb` MB
/// available. None when there is enough, or when the space cannot be determined.
pub fn free_space_warning(data_root: &Path, min_free_mb: u64) -> Option<String> {
    low_space_message(data_root, free_bytes(data_root)?, min_free_mb)
}

/// Bytes available to this process on the file system holding `path`, None when unknown. The path
/// may not exist yet: the nearest existing ancestor is asked.
pub fn free_bytes(path: &Path) -> Option<u64> {
    let probe = path.ancestors().find(|p| p.exists())?;
    fs4::available_space(probe).ok()
}

/// The low-space warning for `free_bytes` under `data_root`, None at or above `min_free_mb`.
pub fn low_space_message(data_root: &Path, free_bytes: u64, min_free_mb: u64) -> Option<String> {
    (free_bytes < min_free_mb.saturating_mul(BYTES_PER_MB)).then(|| {
        format!(
            "low disk space under {}: {} MB free (threshold {} MB); saved images, logs, caches and downloads may fail",
            data_root.display(),
            free_bytes / BYTES_PER_MB,
            min_free_mb
        )
    })
}

/// What the sweeper does on one tick, resolved from the current config.
#[derive(Debug, Clone)]
pub struct SweeperConfig {
    /// Saved-image folder (`save_image_path`); None = no pruning.
    pub save_image_dir: Option<PathBuf>,
    /// `save_image_max_age_days` (0 = unlimited).
    pub max_age_days: u32,
    /// `save_image_max_mb` (0 = unlimited).
    pub max_mb: u64,
    /// Directory whose free space is watched.
    pub data_root: PathBuf,
    /// Warn below this many MB free (normally [`MIN_FREE_MB`]).
    pub min_free_mb: u64,
    /// The dataset collector's settings (`collect`): every tick asks the collector thread to
    /// apply the caps when the folder exists, whether collection is on or not; it walks the folder
    /// only when a cap may have work ([`crate::collect::store::Store::prune_if_due`]).
    pub dataset: Option<crate::collect::CollectSettings>,
    /// The storage sweep ([`crate::storage::sweep`]): on the first tick, then once every
    /// [`crate::storage::sweep::INTERVAL`]. None = never.
    pub storage: Option<crate::storage::Settings>,
}

/// Folder settings the sweeper already warned about ([`refused_folder`]), once per process.
static REFUSED_WARNED: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());

/// Whether retention (the sweeper and the image writer's own prune, `worker/save.rs`) leaves the
/// saved-image folder `dir` of setting `key` unpruned: it is, holds or lies
/// inside a protected folder of the data root ([`crate::config::protected_conflict`]; a config
/// file can hold such a value, the web UI refuses it). Warned once per folder and process.
pub(crate) fn refused_folder(key: &str, dir: &Path, data_root: &Path) -> bool {
    use crate::sync::LockExt as _;
    let Some(p) = crate::config::protected_conflict(dir, data_root) else {
        return false;
    };
    let mut warned = REFUSED_WARNED.lock_recover();
    if !warned.iter().any(|w| w == dir) {
        warned.push(dir.to_path_buf());
        tracing::warn!(
            "{key} {} is, holds or lies inside {}: retention prunes nothing there; set {key} to \
             a folder of its own",
            dir.display(),
            p.display()
        );
    }
    true
}

/// True when a low-space warning may be logged now (never yet, or the last is old enough).
fn may_warn(last: Option<Instant>, now: Instant) -> bool {
    last.is_none_or(|t| now.saturating_duration_since(t) >= FREE_SPACE_WARN_INTERVAL)
}

/// Whether the storage sweep is due: never run yet, or [`crate::storage::sweep::INTERVAL`] ago.
fn storage_due(last: Option<Instant>, now: Instant) -> bool {
    last.is_none_or(|t| now.saturating_duration_since(t) >= crate::storage::sweep::INTERVAL)
}

/// One sweep: prune the saved images, then check free space (`last_warn` throttles the log),
/// then the storage sweep when it is due (`last_storage`), which checks `shutdown` between items.
fn sweep(
    cfg: &SweeperConfig,
    last_warn: &mut Option<Instant>,
    last_storage: &mut Option<Instant>,
    shutdown: &CancellationToken,
) {
    if let Some(dir) = &cfg.save_image_dir
        && !refused_folder("save_image_path", dir, &cfg.data_root)
        && let Err(e) = prune_saved_images(dir, cfg.max_age_days, cfg.max_mb, shutdown)
    {
        tracing::warn!("saved-image retention: {e:#}");
    }
    if shutdown.is_cancelled() {
        return;
    }
    // The dataset prune deletes only frames inside the collector's day folders, so a
    // `collect.dir` the web UI would refuse is still pruned (the start warning names it).
    if let Some(ds) = &cfg.dataset {
        crate::collect::global().request_prune(ds.clone());
    }
    match free_space_warning(&cfg.data_root, cfg.min_free_mb) {
        Some(msg) => {
            let now = Instant::now();
            if may_warn(*last_warn, now) {
                tracing::warn!("{msg}");
                *last_warn = Some(now);
            }
        }
        None => *last_warn = None,
    }
    if let Some(st) = &cfg.storage {
        let now = Instant::now();
        if storage_due(*last_storage, now) {
            *last_storage = Some(now);
            crate::storage::sweep::run(st, shutdown);
        }
    }
}

/// Run [`prune_saved_images`] and the free-space check every [`SWEEP_INTERVAL`] (first after
/// [`FIRST_SWEEP_DELAY`]), and the storage sweep once a day, until `shutdown`. `settings` is called on every tick, so config
/// changes apply at once. Between ticks the thread is parked ([`crate::sync::nap`]), so it wakes
/// once per interval. The thread runs below normal priority
/// ([`crate::backend::priority::lower_this_thread`]). Once `shutdown` is cancelled the thread
/// ends within one item of the storage sweep or one saved-image prune; join it with
/// [`join_within`].
#[allow(
    clippy::expect_used,
    reason = "the OS can create one more thread; without it the sweeper cannot exist, and it \
              is a best-effort helper, so a failure to spawn aborts startup loudly"
)]
pub fn spawn_sweeper(
    settings: Arc<dyn Fn() -> SweeperConfig + Send + Sync>,
    shutdown: CancellationToken,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("retention".into())
        .spawn(move || {
            crate::backend::priority::lower_this_thread(
                crate::backend::priority::ThreadRole::Background,
            );
            let mut last_warn = None;
            let mut last_storage = None;
            let mut delay = FIRST_SWEEP_DELAY;
            // `nap` parks the thread for the whole interval (no wake-up in between) and returns
            // false at once when `shutdown` or a parent token is cancelled.
            while crate::sync::nap(delay, &shutdown) && !shutdown.is_cancelled() {
                sweep(&settings(), &mut last_warn, &mut last_storage, &shutdown);
                delay = SWEEP_INTERVAL;
            }
        })
        .expect("spawning the retention thread (OS thread limit or out of memory)")
}

/// Join `handle` if its thread ends by `deadline` (polled every 10 ms; std has no timed join).
/// Err(handle) when it is still running then: the caller warns and leaves it (detached when the
/// handle drops). A thread that panicked counts as ended, with a warning naming `what`.
pub fn join_within(
    handle: std::thread::JoinHandle<()>,
    deadline: Instant,
    what: &str,
) -> std::result::Result<(), std::thread::JoinHandle<()>> {
    while !handle.is_finished() {
        if Instant::now() >= deadline {
            return Err(handle);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    if handle.join().is_err() {
        tracing::warn!("the {what} thread panicked while stopping");
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
