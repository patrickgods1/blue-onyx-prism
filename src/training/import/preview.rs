//! What an import of a path would read, before it is queued (`GET /v1/import/preview`,
//! the line under the Train tab's path field): the videos and images [`super::source::discover`]
//! finds, the cameras of the videos, their size, the skipped files, and the candidate budget
//! ([`super::select::budget`]) each video would get. A video the import would skip, because it is in the
//! dataset already or twice in the path, is named and not counted ([`super::repeats`]; [`leave_out`]).
//!
//! The page previews while a path is typed, and a path may be a whole drive, so the walk of
//! [`preview_latest`] has a budget ([`PREVIEW_MAX_DIRS`] folders, [`PREVIEW_TIME`]) and is
//! single-flight: one walk runs at a time, process-wide. A newer request supersedes the
//! running one: the running walk stops at its next check (a folder, or [`source::CHECK_EVERY`]
//! entries) and answers [`Busy`], and the newer one starts as soon as the walk let go. A request
//! that is itself superseded while waiting answers [`Busy`] at once, and none waits longer than
//! [`PREVIEW_TIME`] plus [`WAIT_SLACK`].

use super::repeats::{self, Known, Look, Same};
use super::select;
use super::source;
use super::{DEFAULT_MAX_CANDIDATES, MAX_CANDIDATES_TOTAL};
use anyhow::{Result, bail};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, TryLockError};
use std::time::{Duration, Instant};

/// Most folders a preview reads.
pub const PREVIEW_MAX_DIRS: usize = 2_000;
/// Longest walk of a preview.
pub const PREVIEW_TIME: Duration = Duration::from_secs(2);
/// How much longer than [`PREVIEW_TIME`] a request waits for the running walk.
pub const WAIT_SLACK: Duration = Duration::from_millis(500);

/// The single-flight state of the previews (one process-wide instance, [`PREVIEWS`]).
#[derive(Debug)]
pub struct SingleFlight {
    /// The newest request (its number).
    latest: AtomicU64,
    /// Held by the running walk.
    walk: Mutex<()>,
}

impl SingleFlight {
    pub const fn new() -> SingleFlight {
        SingleFlight {
            latest: AtomicU64::new(0),
            walk: Mutex::new(()),
        }
    }

    /// Run `f` as the newest request: wait for the running walk (stopped by this request's
    /// arrival through its `cancel`), unless a newer request arrives or [`PREVIEW_TIME`] +
    /// [`WAIT_SLACK`] pass ([`Busy`]). `f` gets the cancel check of its own walk.
    pub fn run<T>(&self, f: impl FnOnce(&(dyn Fn() -> bool + Sync)) -> Result<T>) -> Result<T> {
        let me = self.latest.fetch_add(1, Ordering::SeqCst) + 1;
        let newer = || self.latest.load(Ordering::SeqCst) != me;
        let until = Instant::now() + PREVIEW_TIME + WAIT_SLACK;
        let _walk = loop {
            if newer() {
                bail!(Busy);
            }
            match self.walk.try_lock() {
                Ok(g) => break g,
                Err(TryLockError::Poisoned(p)) => break p.into_inner(),
                Err(TryLockError::WouldBlock) => {}
            }
            if Instant::now() >= until {
                bail!(Busy);
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        f(&newer)
    }
}

impl Default for SingleFlight {
    fn default() -> Self {
        SingleFlight::new()
    }
}

/// The previews of this process.
static PREVIEWS: SingleFlight = SingleFlight::new();

/// A preview that did not run or stopped: a newer one replaced it, or the running walk did not
/// let go in time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Busy;

impl std::fmt::Display for Busy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "busy: a newer preview replaced this one")
    }
}

impl std::error::Error for Busy {}

/// Videos of one camera folder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CameraVideos {
    pub camera: String,
    pub videos: usize,
}

/// The preview of a path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Preview {
    pub videos: usize,
    pub images: usize,
    /// Videos per camera folder (from the file names or the camera given), by name.
    pub cameras: Vec<CameraVideos>,
    /// Size of the videos and images.
    pub bytes: u64,
    /// `bytes` for people (`3.1 GB`).
    pub size: String,
    /// Blue Iris `.bvr` clips skipped.
    pub bvr: usize,
    /// Other files skipped.
    pub other: usize,
    /// The listing stopped at [`source::MAX_FILES`].
    pub truncated: bool,
    /// The candidate budget of the import.
    pub budget_total: usize,
    /// Most candidate frames a video gives (the largest per-video quota).
    pub per_video: usize,
    /// The smallest quota of a video that is read.
    pub per_video_min: usize,
    pub videos_skipped: usize,
    /// Videos left out of every other count, because the same video is in already.
    pub copies: usize,
    /// Images used (an even spread when over their share).
    pub images_used: usize,
    pub warnings: Vec<String>,
    /// One line: "12 videos from 4 cameras, 240 images (3.1 GB); 2 .bvr skipped; up to 1,500
    /// frames per video".
    pub summary: String,
}

/// `n` with thousands separators (`1,500`); lives in [`crate::training::text`].
pub use crate::training::text::thousands;

fn plural(n: usize, one: &str, many: &str) -> String {
    format!("{} {}", thousands(n), if n == 1 { one } else { many })
}

/// [`preview_with`] within the preview budget, one walk at a time (see the module doc); an
/// error that is [`Busy`] (`downcast_ref`) means a newer request replaced this one. `own`: the folders
/// the import leaves out ([`super::own_folders`]); `dataset`: the folder it writes to, whose videos it
/// skips.
pub fn preview_latest(
    path: &Path,
    camera: Option<&str>,
    per_video_max: usize,
    own: &[source::Own],
    dataset: Option<&Path>,
) -> Result<Preview> {
    PREVIEWS.run(|newer| {
        let budget = source::Budget {
            max_dirs: Some(PREVIEW_MAX_DIRS),
            deadline: Some(Instant::now() + PREVIEW_TIME),
            cancel: Some(newer),
            sizes: true,
            own,
            ..source::Budget::default()
        };
        preview_with(path, camera, per_video_max, &budget, dataset)
    })
}

/// The preview of an import of `path` (already checked by the caller) with the camera folder
/// `camera` (None = from the file names) and `per_video_max` candidates per video at most, with
/// no limit on the walk but [`source::MAX_FILES`].
pub fn preview(path: &Path, camera: Option<&str>, per_video_max: usize) -> Result<Preview> {
    preview_with(
        path,
        camera,
        per_video_max,
        &source::Budget {
            sizes: true,
            ..source::Budget::default()
        },
        None,
    )
}

/// What of `videos` (with their `cams`) the import into `dataset` reads: the indices of those it does
/// not skip, the skipped ones with their size, and how many could not be compared before `budget` ran out
/// (they are taken for new ones).
fn leave_out(
    videos: &[PathBuf],
    cams: &[String],
    dataset: Option<&Path>,
    budget: &source::Budget<'_>,
) -> (Vec<usize>, Vec<(Same, u64)>, usize) {
    let mut known = dataset.map_or_else(Known::default, |d| Known::read(d, crate::clock::zone()));
    let stop = || budget.interrupted().is_some();
    let sizes: Vec<Option<u64>> = videos
        .iter()
        .map(|v| (!stop()).then(|| std::fs::metadata(v).map_or(0, |m| m.len())))
        .collect();
    let mut times: HashMap<u64, usize> = HashMap::new();
    for s in sizes.iter().flatten() {
        *times.entry(*s).or_default() += 1;
    }
    let earlier = known.sizes();
    let mut late = 0;
    // The name and the print of each.
    let mut signs: Vec<(String, Option<String>)> = Vec::with_capacity(videos.len());
    for (video, size) in videos.iter().zip(&sizes) {
        // A video of a size of its own is no copy: it is not opened.
        let may_be =
            size.is_none_or(|s| earlier.contains(&s) || times.get(&s).is_some_and(|n| *n > 1));
        let print = may_be.then(|| repeats::print_of(video, &stop)).flatten();
        late += usize::from(may_be && print.is_none() && stop());
        let name = video
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        signs.push((name, print));
    }
    let looks: Vec<Look<'_>> = videos
        .iter()
        .zip(cams)
        .zip(&signs)
        .map(|((path, camera), (name, print))| Look {
            path,
            name,
            camera,
            print: print.as_deref(),
            site: None,
        })
        .collect();
    let (kept, copies) = repeats::split(&mut known, &looks);
    let skipped = copies
        .into_iter()
        .map(|(i, same)| (same, sizes.get(i).copied().flatten().unwrap_or(0)))
        .collect();
    (kept, skipped, late)
}

/// [`preview`] with the walk limited by `budget` (its `sizes` should be set: the size comes from
/// the walk). A cancelled walk is [`Busy`].
pub fn preview_with(
    path: &Path,
    camera: Option<&str>,
    per_video_max: usize,
    budget: &source::Budget<'_>,
    dataset: Option<&Path>,
) -> Result<Preview> {
    let d = source::discover_with(path, budget)?;
    if d.stopped == Some(source::Stop::Cancelled) {
        bail!(Busy);
    }
    let all_cams: Vec<String> = d
        .videos
        .iter()
        .map(|v| source::camera_of(v, camera))
        .collect();
    let (kept, skipped, late) = leave_out(&d.videos, &all_cams, dataset, budget);
    if budget.interrupted() == Some(source::Stop::Cancelled) {
        bail!(Busy);
    }
    let per_video_max = if per_video_max == 0 {
        DEFAULT_MAX_CANDIDATES
    } else {
        per_video_max.min(MAX_CANDIDATES_TOTAL)
    };
    let refs: Vec<&str> = kept
        .iter()
        .filter_map(|i| all_cams.get(*i).map(String::as_str))
        .collect();
    let mut by_cam: BTreeMap<&str, usize> = BTreeMap::new();
    for c in &refs {
        *by_cam.entry(*c).or_default() += 1;
    }
    let b = select::budget(&refs, d.images.len(), MAX_CANDIDATES_TOTAL, per_video_max);
    let bytes = d
        .bytes
        .saturating_sub(skipped.iter().map(|(_, size)| size).sum());
    let size = crate::resources::catalog::format_size(bytes);
    let mut warnings = d.warnings();
    warnings.extend(b.warnings(MAX_CANDIDATES_TOTAL));
    let copies: Vec<Same> = skipped.into_iter().map(|(same, _)| same).collect();
    warnings.extend(repeats::note(&copies));
    if late > 0 {
        warnings.push(format!(
            "there was no time to compare {} with earlier imports; the import does, and skips those \
             that are in already",
            plural(late, "video", "videos")
        ));
    }

    let mut parts: Vec<String> = Vec::new();
    if !kept.is_empty() {
        parts.push(format!(
            "{} from {}",
            plural(kept.len(), "video", "videos"),
            plural(by_cam.len(), "camera", "cameras")
        ));
    }
    if !d.images.is_empty() {
        parts.push(plural(d.images.len(), "image", "images"));
    }
    let listed = d.videos.len() + d.images.len();
    let mut summary = match d.stopped {
        // "large folder: 20,000+ videos and images, counted the first 20,000: ..."
        Some(source::Stop::Files) => format!(
            "large folder: {}+ videos and images, counted the first {}: ",
            thousands(listed),
            thousands(listed)
        ),
        Some(source::Stop::Folders | source::Stop::Time) => format!(
            "large folder: counted the first {} in {} (the preview stops there{}): ",
            plural(listed, "video or image", "videos and images"),
            plural(d.dirs, "folder", "folders"),
            if d.stopped == Some(source::Stop::Time) {
                format!(", after {} s", PREVIEW_TIME.as_secs())
            } else {
                String::new()
            }
        ),
        _ => String::new(),
    };
    if parts.is_empty() && !copies.is_empty() {
        summary.push_str("nothing new to import");
    } else if parts.is_empty() {
        summary.push_str("nothing to import");
    } else {
        summary.push_str(&format!("{} ({size})", parts.join(", ")));
    }
    if !copies.is_empty() {
        summary.push_str(&format!(
            "; {} skipped",
            plural(copies.len(), "copy", "copies")
        ));
    }
    if d.bvr > 0 {
        summary.push_str(&format!("; {} .bvr skipped", thousands(d.bvr)));
    }
    if !kept.is_empty() {
        let (lo, hi) = (b.min_per_video(), b.max_per_video());
        if lo == hi {
            summary.push_str(&format!("; up to {} frames per video", thousands(hi)));
        } else {
            summary.push_str(&format!(
                "; up to {}-{} frames per video",
                thousands(lo),
                thousands(hi)
            ));
        }
        if b.skipped_videos() > 0 {
            summary.push_str(&format!(
                " ({} skipped)",
                plural(b.skipped_videos(), "video", "videos")
            ));
        }
    }
    if b.images < b.image_total {
        summary.push_str(&format!("; {} images used", thousands(b.images)));
    }
    Ok(Preview {
        videos: kept.len(),
        images: d.images.len(),
        cameras: by_cam
            .into_iter()
            .map(|(camera, videos)| CameraVideos {
                camera: camera.to_string(),
                videos,
            })
            .collect(),
        bytes,
        size,
        bvr: d.bvr,
        other: d.other,
        truncated: d.truncated,
        budget_total: MAX_CANDIDATES_TOTAL,
        per_video: b.max_per_video(),
        per_video_min: b.min_per_video(),
        videos_skipped: b.skipped_videos(),
        copies: copies.len(),
        images_used: b.images,
        warnings,
        summary,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
