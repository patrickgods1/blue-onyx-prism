//! The dataset folder ([`crate::collect`]): the walk that counts its frames and, for a prune, removes
//! or lists what a crash left ([`walk_dataset`]), the cache of its unchanged days ([`DayCache`]), and
//! the prune that applies the caps and puts the day folders right ([`prune_dataset`]).

use super::{BYTES_PER_MB, Entry, PruneReport, SECS_PER_DAY, plan};
use crate::collect::layout::DayStamp;
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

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
    /// Frames may be missing in the figures: a scene or camera folder could not be listed, a day not
    /// be read, or no day is there at all where some were ([`DayCache::had_days`]). A stop is not
    /// among these.
    incomplete: bool,
    /// Day folders an interrupted prune or write left out of step (cleaning walks only): an
    /// `index.jsonl` naming a frame whose image is not in the folder, or nothing in the folder at
    /// all but perhaps an index. [`prune_dataset`] rewrites their index and removes the emptied folders.
    repair: Vec<PathBuf>,
    cleaning: Cleaning,
}

/// The cleaning of a walk ([`walk_dataset`]).
#[derive(Debug, Default)]
struct Cleaning {
    /// Leftovers are removed. Off for a walk that only counts, and from the moment another process
    /// held the label lock ([`Removal::Busy`](crate::collect::labels::Removal)).
    on: bool,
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
            Removal::Protected | Removal::Away => false,
            Removal::Busy => {
                self.on = false;
                false
            }
        }
    }
}

fn is_stale(now: SystemTime, modified: SystemTime) -> bool {
    now.duration_since(modified).is_ok_and(|d| d > LEFTOVER_AGE)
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
    /// Something of the day could not be read (its index, a file, its listing to the end): not kept in
    /// the cache, so the next walk asks again.
    unread: bool,
}

/// What earlier walks found in each day folder of one dataset folder, reused while the day looks
/// unchanged ([`DayStamp`]): a walk then costs two stats for such a day instead of a stat of every
/// file and a read of every label file (audit 2026-11 phase 6). The owner (the collector's
/// [`crate::collect::store::Store`]) clears it now and then ([`Self::clear`]) so a file system
/// whose folder times do not move (some network shares) is walked in full anyway. A stale entry
/// can only list a frame whose label file changed meanwhile: each frame's label file is read
/// again, under the label write lock, right before it goes, so a frame with human work is never
/// deleted on the cache's word.
#[derive(Debug, Default)]
pub struct DayCache {
    root: Option<PathBuf>,
    days: std::collections::HashMap<PathBuf, (DayStamp, DayWalk)>,
    /// A walk of `root` found days, and no prune emptied the folder since: with none there now it is
    /// more likely an empty mount point than an emptied dataset. [`Self::clear`] keeps it.
    had_days: bool,
    /// Days walked (not taken from the cache), for tests.
    walked: usize,
}

impl DayCache {
    /// Forget every day: the next walk reads them all.
    pub fn clear(&mut self) {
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
            self.had_days = false;
            self.root = Some(dir.to_path_buf());
        }
    }
}

/// The frames of the dataset folder `dir` retention may delete and how the folder divides up.
/// `stop` is asked between two day folders: once it says yes the walk ends there, incomplete
/// (the caller checks `stop` again). A day folder that looks as it did at an earlier walk
/// ([`DayStamp`]) is taken from `cache` (a cleaning walk takes only what a cleaning walk found);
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
/// A label lock another process holds ends the cleaning ([`Cleaning::on`]), not the walk: the rest
/// is only counted, as the collector goes by these figures until its next pass.
///
/// A day taken from the cache is not cleaned this time (its leftovers wait for the walk that
/// reads it again; the cache's owner clears it now and then).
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
    let (days, unlisted) = layout::day_dirs_checked(dir);
    cache.had_days |= !days.is_empty();
    out.incomplete = !unlisted.is_empty() || (days.is_empty() && cache.had_days);
    for day in days {
        if stop() {
            complete = false;
            break;
        }
        let key = DayStamp::of(&day, now).settled();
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
                match key.filter(|_| !w.unread) {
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
        out.incomplete |= walk.unread;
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
        out.unread = true;
        return out;
    };
    // Not listed to its end, or a file could not be asked about ([`not_known`]); one deleted meanwhile
    // has moved the folder's time.
    let mut cut = false;
    let gone = |stem: &str| layout::file_gone(&day.join(format!("{stem}.jpg")), day);
    // What is still in the folder, and the stems of its images.
    let mut left = 0usize;
    let mut has_index = false;
    let mut images: HashSet<String> = HashSet::new();
    let mut index: Option<DayIndex> = None;
    // Ends where a test broke the listing off ([`layout::break_off`]).
    #[cfg(test)]
    let rd = rd
        .enumerate()
        .map(|(i, e)| layout::broken_at(day, i).map_or(e, Err));
    for ent in rd {
        // What comes after an error is not known, and Windows can answer the same one for ever.
        let Ok(ent) = ent else {
            cut = true;
            break;
        };
        left += 1;
        let path = ent.path();
        let ft = match ent.file_type() {
            Ok(ft) => ft,
            Err(e) => {
                cut |= not_known(&e, &path, day);
                continue;
            }
        };
        if !ft.is_file() {
            continue;
        }
        let name = ent.file_name().to_string_lossy().into_owned();
        // Not ours (`._<name>` AppleDouble, `.DS_Store`): no frame, never read or deleted.
        if layout::is_os_metadata(&name) {
            continue;
        }
        has_index |= name == layout::INDEX_FILE;
        let meta = match ent.metadata() {
            Ok(m) => m,
            Err(e) => {
                cut |= not_known(&e, &path, day);
                continue;
            }
        };
        let modified = meta.modified().unwrap_or(now);
        if crate::fsx::is_temp_name(&name) {
            if cleaning.on && is_stale(now, modified) && std::fs::remove_file(&path).is_ok() {
                left -= 1;
            }
            continue;
        }
        // A run that was labelling a frame as it went leaves a label file behind.
        if let Some(stem) = name.strip_suffix(labels::LABELS_SUFFIX) {
            if cleaning.on && gone(stem) && cleaning.remove(&path, &path) {
                left -= 1;
            }
            continue;
        }
        if let Some(stem) = name.strip_suffix(".json") {
            let label_file = day.join(format!("{stem}{}", labels::LABELS_SUFFIX));
            if cleaning.on
                && layout::is_frame_stem(stem)
                && is_stale(now, modified)
                && gone(stem)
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
        let beside = path.with_extension("json");
        let sidecar = match std::fs::symlink_metadata(&beside) {
            Ok(m) => Some(m).filter(|m| m.file_type().is_file()),
            Err(e) => {
                cut |= not_known(&e, &beside, day);
                None
            }
        };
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
    // What was not listed may be there: nothing to put right on the word of a cut listing.
    out.repair = cleaning.on
        && !cut
        && (left == 0 || {
            let index = index.get_or_insert_with(|| DayIndex::read(day));
            // Only its index left: lines that name no frame, which the rewrite then deletes. Else
            // lines of missing frames, by the rewrite's own rule, or the day would be taken for
            // repaired at every pass.
            (left == 1 && has_index && !index.unread)
                || index.ids.iter().any(|id| !images.contains(id) && gone(id))
        });
    out.unread = cut || index.is_some_and(|i| i.unread);
    out
}

/// Whether the error `e` of looking at `path` leaves open what is there: any but a "not found" of a file
/// that is certainly gone from `day` ([`crate::collect::layout::file_gone`]). A share that is away
/// answers "not found" for each of its files.
fn not_known(e: &std::io::Error, path: &Path, day: &Path) -> bool {
    e.kind() != std::io::ErrorKind::NotFound || !crate::collect::layout::file_gone(path, day)
}

/// The frame stems a day folder's `index.jsonl` names ([`crate::collect::layout::index_stems`]).
struct DayIndex {
    ids: std::collections::HashSet<String>,
    /// It could not be read, so it names none here.
    unread: bool,
}

impl DayIndex {
    fn read(day: &Path) -> Self {
        let stems = crate::collect::layout::index_stems(day);
        Self {
            unread: stems.is_err(),
            ids: stems.unwrap_or_default(),
        }
    }
}

/// Whether `<day>/<stem>.json` is the sidecar of the frame `stem`
/// ([`crate::collect::reindex::sidecar_of`]).
fn is_sidecar(day: &Path, stem: &str) -> bool {
    crate::collect::reindex::sidecar_of(day, stem).is_ok()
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
    /// The figures may be too low: something of the folder could not be read ([`PruneReport::incomplete`]).
    pub incomplete: bool,
}

/// [`dataset_usage`] and the oldest deletable frame, days that look unchanged taken from `cache`
/// (nothing is cleaned or deleted). Ends early when the collector thread it runs on is asked to stop.
pub fn dataset_survey(dir: &Path, cache: &mut DayCache) -> Survey {
    let stop = &crate::collect::stop_requested;
    let w = walk_dataset(dir, SystemTime::now(), false, stop, cache);
    Survey {
        usage: w.usage,
        oldest_prunable: w.entries.iter().map(|e| e.1).min(),
        incomplete: w.incomplete,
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
/// its index in step, also when it lost no frame yet, if the index lock is free. Stops between two
/// frames when the collector thread running it is asked to stop
/// ([`crate::collect::stop_requested`]; never elsewhere).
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

/// [`prune_dataset_with`] as of `now` (tests move it past the time a [`DayStamp`] is not relied on).
fn prune_dataset_at(
    dir: &Path,
    max_age_days: u32,
    max_bytes: u64,
    stop: &dyn Fn() -> bool,
    cache: &mut DayCache,
    now: SystemTime,
) -> Result<PruneReport> {
    use crate::collect::labels::{self, Removal};
    use crate::collect::layout::{INDEX_LOCK_FILE, NoIndexLock};
    use std::collections::HashMap;
    if !dir.is_dir() {
        cache.root_at(dir);
        cache.clear();
        return Ok(PruneReport {
            incomplete: cache.had_days,
            ..PruneReport::default()
        });
    }
    let Walked {
        entries,
        mut usage,
        incomplete,
        repair,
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
            incomplete,
            stopped: true,
            orphan_sidecars: cleaning.orphan_sidecars,
            ..PruneReport::default()
        });
    }
    let age =
        (max_age_days > 0).then(|| Duration::from_secs(u64::from(max_age_days) * SECS_PER_DAY));
    let cap = (max_bytes > 0).then_some(max_bytes);
    let doomed = plan(&entries, now, age, cap);
    let mut report = PruneReport {
        remaining: entries.len(),
        incomplete,
        orphan_sidecars: cleaning.orphan_sidecars,
        ..PruneReport::default()
    };
    // The lock file another process holds: the pass ends there.
    let mut held = (!cleaning.on).then_some(labels::LOCK_FILE);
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
        if report.stopped || held.is_some() {
            break;
        }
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
                Removal::Away => {
                    report.failed += 1;
                    tracing::debug!("retention: {}: its folder is gone", path.display());
                }
                Removal::Busy => {
                    held = Some(labels::LOCK_FILE);
                    break;
                }
            }
        }
        let repairing = to_repair.remove(*day);
        if deleted_here || repairing {
            match finish_day(day) {
                Ok(()) => report.repaired_days += usize::from(repairing),
                Err(NoIndexLock::Held { .. }) => held = held.or(Some(INDEX_LOCK_FILE)),
                Err(NoIndexLock::Away { .. }) => {}
            }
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
        match finish_day(day) {
            Ok(()) => report.repaired_days += 1,
            Err(NoIndexLock::Held { .. }) => held = Some(INDEX_LOCK_FILE),
            Err(NoIndexLock::Away { .. }) => {}
        }
    }
    if held.is_some() && stop() {
        // The stop cut the wait short, so nothing says the lock stayed held.
        report.stopped = true;
        held = None;
    }
    report.busy = held;
    if report.remaining == 0 && report.deleted + report.repaired_days > 0 {
        // No day left may be this pass's own doing.
        cache.had_days = false;
    }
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
    // A pass that met a held lock and did nothing is the caller's to tell of.
    if report.deleted > 0 || report.failed > 0 || report.stopped {
        let ending = match held {
            _ if report.stopped => {
                "; stopped early because the service is stopping, the next pass goes on".to_string()
            }
            Some(lock) => {
                format!("; ended early at {lock}, held by another process, the next pass goes on")
            }
            None => String::new(),
        };
        tracing::info!(
            "dataset in {}: deleted {} frame(s) ({} MB), {} failed, {} left{ending}",
            dir.display(),
            report.deleted,
            report.freed_bytes / BYTES_PER_MB,
            report.failed,
            report.remaining
        );
    }
    Ok(report)
}

/// After frames of `day` were deleted (or the walk found it out of step): its index without them,
/// and the emptied day, camera and scene folders removed (`remove_dir` fails on a non-empty one),
/// all under the dataset's index lock, so an append of an import is never lost to the rewrite.
/// Without the lock the day is left as it is, and the next pass finds it out of step and finishes it.
/// This pass ends at a held one.
fn finish_day(day: &Path) -> Result<(), crate::collect::layout::NoIndexLock> {
    use crate::collect::layout;
    // The pass reports a held lock once ([`PruneReport::busy`]).
    let lock =
        layout::lock_index(day).inspect_err(|e| tracing::debug!("dataset retention: {e}"))?;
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
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
