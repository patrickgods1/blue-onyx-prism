//! Images in the folder under review that no frame of the dataset layout names ("strays"), for the
//! Review tab's Rescan folder (`POST /v1/review/rescan`): a `.jpg` copied into a day folder with no
//! `index.jsonl` or `review-queue.jsonl` line, a `.png` there, or an image at the wrong depth (in
//! the folder itself, a scene folder or a camera folder). Neither the review index nor the walk
//! ([`super::queue::candidates`]) can list them; Import is how outside images enter the layout.
//!
//! Two kinds, told apart because they need different help. A **stray** is an image of the kinds
//! above: Import is the way in, from a copy outside the folder (it never reads this one:
//! [`crate::training::import::source::Own`]). An **unlisted** frame is a `<stem>.jpg` in a day folder with its
//! `<stem>.json` sidecar beside it and no line: a whole frame the collector wrote, whose line a
//! copy or restore of the folder left behind (the `index.jsonl` taken before the frame came, or
//! not at all). Import would add it a second time; [`crate::collect::reindex`] writes its line
//! from the sidecar. [`Strays::count`] counts strays only, [`Strays::unlisted`] the others.
//!
//! Read only: nothing here writes, moves or deletes a file. What is looked at:
//!
//! - every day folder of [`layout::day_dirs_checked`] (symlinked and badly named folders skipped as
//!   everywhere), listed on [`crate::parallel::map_all`]'s threads. An image there is a regular
//!   file (a symlink is not followed, and not counted) with an extension of
//!   [`IMAGE_EXTS`], in any case. It is known when its stem has a line naming that day folder: a
//!   review-queue line, or an index line of any day folder (a line naming another folder than its
//!   own, as a foreign index has, counts for the folder it names). A `.JPG` of a known stem is
//!   known where the file system finds it as `<stem>.jpg` (no exact `<stem>.jpg` beside it): there
//!   [`super::Frame::resolve`] opens it;
//! - images directly in the folder, a scene folder (`day`, `night`, `ir`) or a camera folder (one
//!   with a camera name the layout takes): always strays, no line can name them. No other folder
//!   is walked: an export's `images/`, `refine/`, `spots/` and whatever else a user keeps there are
//!   left alone.
//!
//! A file another OS left in a copied folder ([`layout::is_os_metadata`]: macOS `._<name>`
//! AppleDouble files, `.DS_Store`) is no image, whatever its extension.
//!
//! A folder that cannot be listed, or not to its end, is counted in [`Strays::unreadable`] (the scene
//! and camera folders as [`layout::day_dirs_checked`] reports them), never an error. So is a day folder
//! whose `index.jsonl` cannot be read: nothing says which of its `.jpg` files have a line, so none is
//! called unlisted or a stray. With the review queue unreadable that holds for every `.jpg` without an
//! index line, and the queue counts as one more. Memory: the queue's
//! frames, and per day folder being listed its index ids and image names; the strays' paths
//! until they are counted. The sample is the first [`SAMPLE`] paths in sorted order, with `/`
//! separators on every OS.

use crate::collect::layout::{self, INDEX_FILE, REVIEW_QUEUE_FILE, SCENES};
use crate::training::import::source::IMAGE_EXTS;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Most stray paths an answer names.
pub const SAMPLE: usize = 5;

/// What [`find`] found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Strays {
    /// Images no frame of the layout names, with no sidecar beside them.
    pub count: u64,
    /// The first [`SAMPLE`] of them in sorted order, relative to the folder, `/`-separated.
    pub sample: Vec<String>,
    /// `<stem>.jpg` frames of a day folder with their sidecar and no index or queue line.
    pub unlisted: u64,
    /// The first [`SAMPLE`] of them, as `sample`.
    pub unlisted_sample: Vec<String>,
    /// Folders that could not be listed, or whose index could not be read, and 1 for a review queue
    /// that could not be read.
    pub unreadable: u64,
}

/// Everything [`find`] knows, the unlisted frames in full (what the repair writes lines for).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Found {
    /// Stray images, sorted, relative to the folder.
    pub strays: Vec<String>,
    /// Unlisted frames' images, sorted, relative to the folder.
    pub unlisted: Vec<String>,
    /// As [`Strays::unreadable`].
    pub unreadable: u64,
    /// All of them but the dataset folder itself: the scene, camera and day folders that could not be
    /// listed, the day folders whose index could not be read and the review queue, each as
    /// `<what>: <why>`: their unlisted frames are not known.
    pub unread: Vec<String>,
}

/// The strays of the folder `dir` (see the module's first lines).
pub fn find(dir: &Path) -> Strays {
    let found = scan(dir);
    Strays {
        count: found.strays.len() as u64,
        sample: found.strays.iter().take(SAMPLE).cloned().collect(),
        unlisted: found.unlisted.len() as u64,
        unlisted_sample: found.unlisted.iter().take(SAMPLE).cloned().collect(),
        unreadable: found.unreadable,
    }
}

/// [`find`] with every path: the strays and the unlisted frames of `dir`.
pub fn scan(dir: &Path) -> Found {
    if crate::collect::config::nothing_at(dir) {
        return Found::default();
    }
    let mut unread: Vec<String> = Vec::new();
    let queued = queued_by_day(dir)
        .map_err(|why| unread.push(format!("{REVIEW_QUEUE_FILE}: reading {why}")))
        .ok();
    let (days, unlisted) = layout::day_dirs_checked(dir);
    unread.extend(
        unlisted
            .iter()
            .map(|folder| not_listed(&key_of(dir, folder))),
    );
    let mut strays: Vec<String> = Vec::new();
    let top_unreadable = wrong_depth(dir, &mut strays);
    let threads = crate::parallel::walk_threads_over(days.len());
    // A UI walk like the review index's: its spawned threads run below normal priority.
    let spawned = crate::parallel::Spawned::Background;
    let found = crate::parallel::map_all_at(days.len(), threads, spawned, &|i| {
        days.get(i)
            .map(|day| in_day(dir, day, queued.as_ref()))
            .unwrap_or_default()
    });
    let mut unlisted: Vec<String> = Vec::new();
    let mut foreign: HashSet<String> = HashSet::new();
    for day in found {
        strays.extend(day.strays);
        unlisted.extend(day.unlisted);
        foreign.extend(day.foreign);
        unread.extend(day.unread);
    }
    if !foreign.is_empty() {
        strays.retain(|rel| !foreign.contains(rel));
        unlisted.retain(|rel| !foreign.contains(rel));
    }
    strays.sort_unstable();
    unlisted.sort_unstable();
    Found {
        strays,
        unlisted,
        unreadable: unread.len() as u64 + top_unreadable,
        unread,
    }
}

/// The stems of the review queue's frames, by `<scene>/<camera>/<date>`. Err: why it could not be
/// read.
fn queued_by_day(dir: &Path) -> Result<HashMap<String, HashSet<String>>, String> {
    let mut by_day: HashMap<String, HashSet<String>> = HashMap::new();
    let queue = layout::queue_lines(&dir.join(REVIEW_QUEUE_FILE));
    if let Some(why) = queue.failed {
        return Err(why);
    }
    for line in queue.lines {
        if let Some(r) = layout::parse_rel(&line.frame).filter(|_| line.frame.ends_with(".jpg")) {
            by_day.entry(r.day_dir()).or_default().insert(r.stem);
        }
    }
    Ok(by_day)
}

/// Whether `name` is an image by its extension, in any case.
fn is_image(name: &str) -> bool {
    Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| IMAGE_EXTS.iter().any(|x| x.eq_ignore_ascii_case(e)))
}

/// The names of the images in `folder` of `dir` (regular files only, symlinks not followed); None when
/// it exists and cannot be listed, or not to its end.
fn images_in(folder: &Path, dir: &Path) -> Option<Vec<String>> {
    let listing = layout::list(folder, dir);
    (!listing.failed).then(|| {
        listing
            .entries
            .iter()
            .filter(|(_, t)| t.is_file())
            .map(|(name, _)| name.to_string_lossy().into_owned())
            .filter(|n| is_image(n) && !layout::is_os_metadata(n))
            .collect()
    })
}

/// The real folders in `folder` of `dir` (symlinks skipped), by name; those read so far when it cannot
/// be listed ([`layout::day_dirs_checked`] counts that).
fn folders_in(folder: &Path, dir: &Path) -> Vec<String> {
    layout::list(folder, dir)
        .entries
        .into_iter()
        .filter(|(_, t)| t.is_dir())
        .filter_map(|(name, _)| name.into_string().ok())
        .collect()
}

/// Add the images directly in `dir`, its scene folders and their camera folders to `strays`;
/// 1 when `dir` itself cannot be listed, else 0.
fn wrong_depth(dir: &Path, strays: &mut Vec<String>) -> u64 {
    let Some(top) = images_in(dir, dir) else {
        return 1;
    };
    strays.extend(top);
    for scene in SCENES {
        let scene_dir = dir.join(scene);
        // A symlinked scene folder is not walked, as `day_dirs_checked` skips it.
        if !std::fs::symlink_metadata(&scene_dir).is_ok_and(|m| m.file_type().is_dir()) {
            continue;
        }
        strays.extend(
            images_in(&scene_dir, dir)
                .unwrap_or_default()
                .into_iter()
                .map(|n| format!("{scene}/{n}")),
        );
        for camera in folders_in(&scene_dir, dir) {
            // A camera name the layout takes: the folders `day_dirs_checked` looks in.
            if layout::parse_rel(&format!("{scene}/{camera}/2000-01-01/a.jpg")).is_none() {
                continue;
            }
            strays.extend(
                images_in(&scene_dir.join(&camera), dir)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|n| format!("{scene}/{camera}/{n}")),
            );
        }
    }
    0
}

/// What one day folder holds.
#[derive(Debug, Default)]
struct DayFound {
    strays: Vec<String>,
    /// Frames with a sidecar and no line.
    unlisted: Vec<String>,
    /// Frames its index lines name in other day folders.
    foreign: Vec<String>,
    /// Why it could not be listed or its index not read ([`Found::unread`]).
    unread: Option<String>,
}

/// Whether the image `name` (no line names it) is a frame whose sidecar is there: `<stem>.jpg`
/// exactly (another spelling or type is not what the collector or an import wrote) with a regular
/// `<stem>.json` beside it.
fn has_sidecar(day: &Path, name: &str) -> bool {
    name.strip_suffix(".jpg").is_some_and(|stem| {
        std::fs::symlink_metadata(day.join(format!("{stem}.json")))
            .is_ok_and(|m| m.file_type().is_file())
    })
}

/// The path of `folder` relative to `dir`, `/`-separated.
fn key_of(dir: &Path, folder: &Path) -> String {
    let rel = folder.strip_prefix(dir).unwrap_or(folder);
    let parts: Vec<_> = rel.iter().map(|p| p.to_string_lossy()).collect();
    parts.join("/")
}

/// The entry of [`Found::unread`] for the folder `key`.
fn not_listed(key: &str) -> String {
    format!("{key}: the folder could not be listed")
}

/// The strays of the day folder `day` of `dir`; `queued` None: the review queue could not be read.
fn in_day(dir: &Path, day: &Path, queued: Option<&HashMap<String, HashSet<String>>>) -> DayFound {
    let key = key_of(dir, day);
    let Some(images) = images_in(day, dir) else {
        return DayFound {
            unread: Some(not_listed(&key)),
            ..DayFound::default()
        };
    };
    if images.is_empty() {
        return DayFound::default();
    }
    let date = day.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let mut ids: HashSet<String> = HashSet::new();
    let mut foreign = Vec::new();
    let index = layout::index_lines(&day.join(INDEX_FILE));
    let unread = index.failed.map(|why| format!("{key}: reading {why}"));
    for line in index.lines {
        let rel = line.rel(date);
        let Some(r) = layout::parse_rel(&rel) else {
            continue;
        };
        if r.day_dir() == key {
            ids.insert(r.stem);
        } else {
            foreign.push(rel);
        }
    }
    // With one of the files unread, a stem no line names may well have its line there.
    let all_read = unread.is_none() && queued.is_some();
    let queue = queued.and_then(|q| q.get(&key));
    let known =
        |stem: &str| !all_read || ids.contains(stem) || queue.is_some_and(|q| q.contains(stem));
    let exact: HashSet<&str> = images
        .iter()
        .filter_map(|n| n.strip_suffix(".jpg"))
        .collect();
    let (with_sidecar, strays): (Vec<&String>, Vec<&String>) = images
        .iter()
        .filter(|name| {
            if let Some(stem) = name.strip_suffix(".jpg") {
                return !known(stem);
            }
            let path = Path::new(name.as_str());
            let jpg = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("jpg"));
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                return true;
            };
            // `x.JPG` is the frame `x` where `x.jpg` opens it (a file system that ignores case).
            let opens = jpg
                && known(stem)
                && !exact.contains(stem)
                && std::fs::symlink_metadata(day.join(format!("{stem}.jpg")))
                    .is_ok_and(|m| m.file_type().is_file());
            !opens
        })
        .partition(|name| has_sidecar(day, name));
    let rel = |name: &&String| format!("{key}/{name}");
    DayFound {
        strays: strays.iter().map(rel).collect(),
        unlisted: with_sidecar.iter().map(rel).collect(),
        foreign,
        unread,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
