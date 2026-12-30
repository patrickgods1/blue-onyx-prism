//! What an import reads: local video files and image folders (Blue Iris clip and alert folders
//! included), a video URL (what it may reach and how it is shown: the part [`url`]), or pinned open
//! footage. Pure planning plus a directory walk: [`discover`] lists the videos and images under a
//! path (Blue Iris `.bvr` clips are counted and explained, never read), [`check_license`] enforces
//! the per-import licence confirmation, and [`blue_iris_time`] (wall time in the configured zone) /
//! [`camera_of`] read Blue Iris file names (`Driveway.20240315_083012.mp4`).

use crate::collect::layout::SCENES;
use anyhow::{Result, bail};
use std::path::{Path, PathBuf};

mod url;

pub(super) use url::site_of;
pub use url::{DENYLIST, check_resolved, check_url, redact_url, system_resolve};

/// Video extensions read by the import (PyAV / FFmpeg decodes them).
pub const VIDEO_EXTS: [&str; 4] = ["mp4", "mkv", "avi", "mov"];
/// Image extensions read by the import.
pub const IMAGE_EXTS: [&str; 4] = ["jpg", "jpeg", "png", "bmp"];
/// Most files a folder import lists.
pub const MAX_FILES: usize = 20_000;
/// Deepest folder level walked below the import path.
pub const MAX_DEPTH: usize = 6;

/// Where the frames come from.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase", tag = "kind", content = "value")]
pub enum ImportSource {
    /// A video file, an image, or a folder of them (a Blue Iris clip / alert folder).
    Path(PathBuf),
    /// A video page or file URL, downloaded with yt-dlp.
    Url(String),
    /// Pinned open footage (`meva-sample`).
    Dataset(String),
}

impl ImportSource {
    /// Short text for titles and the provenance (`clip.mp4`, `https://...` as [`redact_url`]
    /// shows it, `meva-sample`).
    pub fn describe(&self) -> String {
        match self {
            ImportSource::Path(p) => p.file_name().map_or_else(
                || p.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            ),
            ImportSource::Url(u) => redact_url(u),
            ImportSource::Dataset(d) => d.clone(),
        }
    }
}

fn ext_of(p: &Path) -> String {
    p.extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default()
}

/// A video file the import reads.
pub fn is_video(p: &Path) -> bool {
    VIDEO_EXTS.contains(&ext_of(p).as_str())
}

/// An image file the import reads.
pub fn is_image(p: &Path) -> bool {
    IMAGE_EXTS.contains(&ext_of(p).as_str())
}

/// A folder of our own that no import reads: its pictures are in use already, so a second copy of one
/// could be used for training and for testing ([`super::own_folders`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Own {
    pub kind: OwnKind,
    pub dir: PathBuf,
}

/// Which folder an [`Own`] is, and with it what of the folder is ours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnKind {
    /// All of it.
    Dataset,
    /// Its scene folders ([`SCENES`]): a person's clips can be beside them.
    Review,
    /// Like [`Self::Review`].
    SavedTo,
    /// All of it.
    Training,
}

impl OwnKind {
    /// What the walk leaves out of it.
    fn left_out(self) -> &'static str {
        match self {
            Self::Dataset => "the dataset folder",
            Self::Review => "the frames in the folder under review",
            Self::SavedTo => "the frames in the folder they are saved to",
            Self::Training => "the training folder",
        }
    }
}

impl Own {
    /// The folders of it that are ours.
    fn dirs(&self) -> Vec<PathBuf> {
        match self.kind {
            OwnKind::Dataset | OwnKind::Training => vec![self.dir.clone()],
            OwnKind::Review | OwnKind::SavedTo => SCENES.iter().map(|s| self.dir.join(s)).collect(),
        }
    }

    /// Why `path` is not imported, which is `ours` (one of [`Self::dirs`]) or in it, and what to do.
    fn refusal(&self, path: &Path, ours: &Path, same: bool) -> String {
        let whole = |name: &str, why: &str| {
            let place = if same {
                format!("the {name}")
            } else {
                format!("in the {name} ({})", self.dir.display())
            };
            format!("is {place}, {why}: choose a video or folder outside it")
        };
        let ours = ours.display();
        let why = match self.kind {
            OwnKind::Dataset => whole("dataset folder", "whose pictures are in use already"),
            OwnKind::Training => whole(
                "training folder",
                "which holds copies of pictures that are in use already",
            ),
            OwnKind::Review => format!(
                "is where the frames of the folder under review ({}) are, which are in use already: \
                 choose a video or folder outside {ours}",
                self.dir.display()
            ),
            OwnKind::SavedTo => format!(
                "is where the frames of imports into {} are saved: choose a video or folder outside \
                 {ours}, or save the frames to another folder",
                self.dir.display()
            ),
        };
        format!(
            "{} {why}, so that no picture comes in twice",
            path.display()
        )
    }
}

/// Why a listing stopped before the end of the walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Stop {
    /// [`MAX_FILES`] videos and images listed, with more entries left.
    Files,
    /// [`Budget::max_dirs`] folders read.
    Folders,
    /// [`Budget::deadline`] passed.
    Time,
    /// [`Budget::cancel`] said so (a newer preview).
    Cancelled,
}

/// Limits of a walk on top of [`MAX_FILES`] and [`MAX_DEPTH`] (the preview's budget; an import
/// lists with [`Budget::default`], no further limit).
#[derive(Default)]
pub struct Budget<'a> {
    /// Most videos and images listed (None = [`MAX_FILES`]; smaller in tests).
    pub max_files: Option<usize>,
    /// Most folders read (`read_dir` calls).
    pub max_dirs: Option<usize>,
    /// The walk stops when this passes (checked per folder and every [`CHECK_EVERY`] entries).
    pub deadline: Option<std::time::Instant>,
    /// Stop when this answers true (checked like the deadline).
    pub cancel: Option<&'a (dyn Fn() -> bool + Sync)>,
    /// Sum the sizes of the videos and images into [`Discovered::bytes`].
    pub sizes: bool,
    /// Folders the walk leaves out; a path inside one is refused.
    pub own: &'a [Own],
}

/// Entries between two checks of the deadline and the cancel flag inside one folder.
pub const CHECK_EVERY: usize = 256;

impl std::fmt::Debug for Budget<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Budget")
            .field("max_files", &self.max_files)
            .field("max_dirs", &self.max_dirs)
            .field("deadline", &self.deadline)
            .field("cancel", &self.cancel.is_some())
            .field("sizes", &self.sizes)
            .field("own", &self.own)
            .finish()
    }
}

impl Budget<'_> {
    /// Why the walk stops now, or what follows it.
    pub(super) fn interrupted(&self) -> Option<Stop> {
        if self.cancel.is_some_and(|c| c()) {
            return Some(Stop::Cancelled);
        }
        if self
            .deadline
            .is_some_and(|d| std::time::Instant::now() >= d)
        {
            return Some(Stop::Time);
        }
        None
    }
}

/// What a path holds.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct Discovered {
    pub videos: Vec<PathBuf>,
    pub images: Vec<PathBuf>,
    /// Blue Iris `.bvr` clips (not readable: export them to MP4 in Blue Iris).
    pub bvr: usize,
    /// Other files skipped.
    pub other: usize,
    /// The listing stopped early ([`Discovered::stopped`] says why).
    pub truncated: bool,
    pub stopped: Option<Stop>,
    /// Folders read.
    pub dirs: usize,
    /// Size of the videos and images (only with [`Budget::sizes`]).
    pub bytes: u64,
    /// Folders that could not be listed, or not to their end, and entries that could not be looked
    /// at. One count without names: a whole drive always has system folders nobody may read.
    pub unreadable: usize,
    /// What of our own folders was left out ([`OwnKind::left_out`]).
    pub own: Vec<&'static str>,
}

impl Discovered {
    /// Warnings for the report.
    pub fn warnings(&self) -> Vec<String> {
        let mut w = Vec::new();
        if self.bvr > 0 {
            w.push(format!(
                "{} Blue Iris .bvr clip(s) skipped: .bvr is Blue Iris's own format and cannot be \
                 read; export the clips to MP4 in Blue Iris (select the clips, right-click, Export, \
                 format MP4) and import the exported files",
                self.bvr
            ));
        }
        if self.unreadable > 0 {
            w.push(format!(
                "{} file(s) or folder(s) could not be read and are left out",
                self.unreadable
            ));
        }
        if !self.own.is_empty() {
            w.push(format!(
                "left out, so that no picture comes in twice: {}",
                self.own.join(", ")
            ));
        }
        match self.stopped {
            Some(Stop::Files) => w.push(format!(
                "only the first {MAX_FILES} videos and images are listed; import sub-folders one \
                 at a time"
            )),
            Some(Stop::Folders | Stop::Time) => w.push(format!(
                "a large folder: the preview counted the first {} folders only; an import lists \
                 up to {MAX_FILES} videos and images",
                self.dirs
            )),
            Some(Stop::Cancelled) | None => {}
        }
        w
    }
}

/// The videos and images at `path` (a file, or a folder walked [`MAX_DEPTH`] levels deep; hidden
/// entries and symlinked folders skipped), sorted by path. The walk stops as soon as
/// [`MAX_FILES`] videos and images are listed.
pub fn discover(path: &Path) -> Result<Discovered> {
    discover_with(path, &Budget::default())
}

/// [`discover`] within `budget`: the walk stops (`truncated`, [`Discovered::stopped`]) at the
/// first limit reached and never reads another folder after it. A cancelled walk answers what
/// it found (maybe nothing) without an error; a walk stopped by the budget before finding
/// anything is an error that says so. [`Budget::own`] is left out; a path inside is an error.
pub fn discover_with(path: &Path, budget: &Budget<'_>) -> Result<Discovered> {
    let meta = std::fs::metadata(path)
        .map_err(|e| anyhow::anyhow!("cannot read {}: {e}", path.display()))?;
    let own = own_in(path, budget.own)?;
    let mut d = Discovered::default();
    if meta.is_file() {
        classify(path, &mut d);
        if budget.sizes && (!d.videos.is_empty() || !d.images.is_empty()) {
            d.bytes = meta.len();
        }
        if d.videos.is_empty() && d.images.is_empty() {
            if d.bvr > 0 {
                bail!("{}", d.warnings().join("; "));
            }
            bail!(
                "{} is not a video ({}) or image ({}) file",
                path.display(),
                VIDEO_EXTS.join(", "),
                IMAGE_EXTS.join(", ")
            );
        }
        return Ok(d);
    }
    d.stopped = walk(path, budget, &own, &mut d);
    if d.stopped != Some(Stop::Cancelled) {
        // A folder that cannot be listed is no empty one. After the walk: its drive may have gone
        // during it, and what is not there any more counts as deleted.
        std::fs::read_dir(path)
            .map_err(|e| anyhow::anyhow!("cannot read {}: {e}", path.display()))?;
    }
    d.truncated = d.stopped.is_some();
    d.videos.sort();
    d.images.sort();
    let empty = d.videos.is_empty() && d.images.is_empty();
    if d.stopped == Some(Stop::Cancelled) {
        return Ok(d);
    }
    if empty && matches!(d.stopped, Some(Stop::Folders | Stop::Time)) {
        bail!(
            "{} is a large folder: no video ({}) or image ({}) files in the first {} folders the \
             preview reads; choose the sub-folder that holds the clips",
            path.display(),
            VIDEO_EXTS.join(", "),
            IMAGE_EXTS.join(", "),
            d.dirs
        );
    }
    if empty {
        let mut why = format!(
            "{} has no video ({}) or image ({}) files",
            path.display(),
            VIDEO_EXTS.join(", "),
            IMAGE_EXTS.join(", ")
        );
        for w in d.warnings() {
            why.push_str("; ");
            why.push_str(&w);
        }
        bail!("{why}");
    }
    Ok(d)
}

/// Which folders of `own` are below `path`, as the walk of `path` meets them, with what they are. An error
/// when `path` is one of them or in one. Links are resolved on both sides; the walk itself follows none.
fn own_in(path: &Path, own: &[Own]) -> Result<Vec<(PathBuf, &'static str)>> {
    // As written where there is no canonical path: a folder that is not there yet, some drives.
    let real = |p: &Path| p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    let root = real(path);
    let mut below = Vec::new();
    for o in own {
        for ours in o.dirs() {
            let dir = real(&ours);
            if root.starts_with(&dir) {
                bail!("{}", o.refusal(path, &ours, root == dir));
            }
            if let Ok(rel) = dir.strip_prefix(&root) {
                below.push((path.join(rel), o.kind.left_out()));
            }
        }
    }
    Ok(below)
}

/// The folder walk of [`discover_with`], without the folders `own` ([`own_in`]): why it stopped early,
/// None when it listed everything it could read ([`Discovered::unreadable`]; what was deleted meanwhile
/// is not there, so it does not count).
fn walk(
    path: &Path,
    budget: &Budget<'_>,
    own: &[(PathBuf, &'static str)],
    d: &mut Discovered,
) -> Option<Stop> {
    let mut stack = vec![(path.to_path_buf(), 0usize)];
    let mut seen = 0usize;
    let mut tick = |budget: &Budget<'_>| -> Option<Stop> {
        seen += 1;
        if seen.is_multiple_of(CHECK_EVERY) {
            budget.interrupted()
        } else {
            None
        }
    };
    while let Some((dir, depth)) = stack.pop() {
        if let Some(stop) = budget.interrupted() {
            return Some(stop);
        }
        if budget.max_dirs.is_some_and(|m| d.dirs >= m) {
            return Some(Stop::Folders);
        }
        d.dirs += 1;
        let there = |e: &std::io::Error| e.kind() != std::io::ErrorKind::NotFound;
        let rd = match std::fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(e) => {
                d.unreadable += usize::from(there(&e));
                continue;
            }
        };
        let mut entries = Vec::new();
        let mut cut = false;
        for e in rd {
            match e {
                Ok(e) => entries.push(e),
                Err(_) => cut = true,
            }
            if let Some(stop) = tick(budget) {
                return Some(stop);
            }
        }
        d.unreadable += usize::from(cut);
        entries.sort_by_key(std::fs::DirEntry::file_name);
        let mut rest = entries.into_iter().peekable();
        while let Some(e) = rest.next() {
            if let Some(stop) = tick(budget) {
                return Some(stop);
            }
            if e.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            let ft = match e.file_type() {
                Ok(ft) => ft,
                Err(e) => {
                    d.unreadable += usize::from(there(&e));
                    continue;
                }
            };
            if ft.is_dir() {
                let sub = e.path();
                if let Some((_, what)) = own.iter().find(|(dir, _)| *dir == sub) {
                    if !d.own.contains(what) {
                        d.own.push(*what);
                    }
                } else if depth < MAX_DEPTH {
                    stack.push((sub, depth + 1));
                }
            } else if ft.is_file() {
                let p = e.path();
                let media = is_video(&p) || is_image(&p);
                classify(&p, d);
                if media && budget.sizes {
                    d.bytes += e.metadata().map_or(0, |m| m.len());
                }
                if media && d.videos.len() + d.images.len() >= budget.max_files.unwrap_or(MAX_FILES)
                {
                    // Full: stop here; "more" when anything is left to look at.
                    let more = rest.peek().is_some() || !stack.is_empty();
                    return more.then_some(Stop::Files);
                }
            }
        }
    }
    None
}

fn classify(p: &Path, d: &mut Discovered) {
    if is_video(p) {
        d.videos.push(p.to_path_buf());
    } else if is_image(p) {
        d.images.push(p.to_path_buf());
    } else if ext_of(p) == "bvr" {
        d.bvr += 1;
    } else {
        d.other += 1;
    }
}

/// The licence of an import: the stated one (or `default` when allowed) and the confirmation,
/// which a file or URL import must carry. Errors say what to pass.
pub fn check_license(
    source: &ImportSource,
    license: Option<&str>,
    confirmed: bool,
) -> Result<String> {
    let stated = license.map(str::trim).filter(|l| !l.is_empty());
    match source {
        ImportSource::Dataset(_) => Ok(stated.unwrap_or_default().to_string()),
        ImportSource::Url(_) => {
            let Some(l) = stated else {
                bail!(
                    "state the video's licence (--license, e.g. \"CC BY 4.0\" or \"own footage\") \
                     and confirm you may use it for training (--confirm-license)"
                );
            };
            if !confirmed {
                bail!(
                    "confirm that the licence \"{l}\" allows you to use this video for training \
                     (--confirm-license, or tick the box on the Import tab)"
                );
            }
            if l.chars().count() > 200 || l.chars().any(char::is_control) {
                bail!("the licence text must be one line of at most 200 characters");
            }
            Ok(l.to_string())
        }
        ImportSource::Path(_) => {
            let l = stated.unwrap_or("own footage");
            if !confirmed {
                bail!(
                    "confirm that you may use this footage for training (licence \"{l}\"; \
                     --confirm-license, or tick the box on the Import tab)"
                );
            }
            if l.chars().count() > 200 || l.chars().any(char::is_control) {
                bail!("the licence text must be one line of at most 200 characters");
            }
            Ok(l.to_string())
        }
    }
}

/// The recording time of a Blue Iris file name (`Driveway.20240315_083012.mp4`,
/// `Cam1.20240315_083012.123456.3-1.jpg`): the first `.YYYYMMDD_HHMMSS` part. Blue Iris names
/// files by the wall clock of its computer, so the time is read in `zone` (the configured
/// `timezone`, [`crate::clock::Zone::parse_wall`]: the earlier hour at a DST fold).
pub fn blue_iris_time(
    name: &str,
    zone: crate::clock::Zone,
) -> Option<chrono::DateTime<chrono::Utc>> {
    let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
    for part in file.split('.').skip(1) {
        let b = part.as_bytes();
        if b.len() >= 15
            && b.get(8) == Some(&b'_')
            && b.get(..8).is_some_and(|d| d.iter().all(u8::is_ascii_digit))
            && b.get(9..15)
                .is_some_and(|d| d.iter().all(u8::is_ascii_digit))
        {
            let s = part.get(..15)?;
            if let Ok(t) = chrono::NaiveDateTime::parse_from_str(s, "%Y%m%d_%H%M%S") {
                return zone.parse_wall(t);
            }
        }
    }
    None
}

/// Whether the file name `name` gives the recording time ([`blue_iris_time`], [`meva_time`]).
pub fn names_time(name: &str) -> bool {
    blue_iris_time(name, crate::clock::Zone::Utc).is_some() || meva_time(name).is_some()
}

/// The part of a Blue Iris recording exported in segments (`Back.20261010_160000_3.mp4`: every
/// part carries the recording's start time, numbered `_1`, `_2`, ...): the input up to and
/// including the time (folder, camera and time: the recording's key) and the part number; `None`
/// for any other name.
pub fn blue_iris_segment(name: &str) -> Option<(&str, u32)> {
    let start = name.rfind(['/', '\\']).map_or(0, |i| i + 1);
    let file = name.get(start..)?;
    let mut at = file.find('.')? + 1;
    for part in file.split('.').skip(1) {
        let b = part.as_bytes();
        let digits = |r: std::ops::Range<usize>| {
            b.get(r)
                .is_some_and(|d| !d.is_empty() && d.iter().all(u8::is_ascii_digit))
        };
        if b.len() > 16
            && b.len() <= 21
            && digits(0..8)
            && b.get(8) == Some(&b'_')
            && digits(9..15)
            && b.get(15) == Some(&b'_')
            && digits(16..b.len())
        {
            let n = part.get(16..)?.parse().ok()?;
            return Some((name.get(..start + at + 15)?, n));
        }
        at += part.len() + 1;
    }
    None
}

/// Start offsets (seconds after the time in the name) of `videos` (path, length in seconds): the
/// parts of one segmented Blue Iris recording ([`blue_iris_segment`], same folder, camera and
/// time) follow each other in part order, each after the lengths of the lower parts in the list
/// (a part of unknown length counts as 0); every other video starts at 0. Without this, all the
/// parts of a recording claim the same minute and the dedup drops them as near duplicates.
pub fn segment_offsets(videos: &[(&str, Option<f64>)]) -> Vec<f64> {
    let mut by_rec: std::collections::BTreeMap<&str, Vec<(u32, usize)>> =
        std::collections::BTreeMap::new();
    for (i, (name, _)) in videos.iter().enumerate() {
        if let Some((key, n)) = blue_iris_segment(name) {
            by_rec.entry(key).or_default().push((n, i));
        }
    }
    let mut out = vec![0.0; videos.len()];
    for parts in by_rec.values_mut() {
        parts.sort_unstable();
        let mut at = 0.0;
        for (_, i) in parts.iter() {
            if let Some(o) = out.get_mut(*i) {
                *o = at;
            }
            let len = videos.get(*i).and_then(|v| v.1);
            at += len.filter(|d| d.is_finite() && *d > 0.0).unwrap_or(0.0);
        }
    }
    out
}

/// The recording time of a MEVA clip name (`2018-03-11.23-55-00.00-00-00.school.G639.r13.avi`),
/// UTC: a public dataset's times, not the user's cameras.
pub fn meva_time(name: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let mut parts = file.split('.');
    let (d, t) = (parts.next()?, parts.next()?);
    chrono::NaiveDateTime::parse_from_str(&format!("{d} {t}"), "%Y-%m-%d %H-%M-%S")
        .ok()
        .map(|x| x.and_utc())
}

/// The camera folder of a file: `camera` when given, else the file name's camera part the way
/// the collector names Blue Iris uploads (`Driveway.20240315_083012.mp4` -> `driveway`; a MEVA
/// clip -> `<site>-<camera>`), else `import`.
pub fn camera_of(file: &Path, camera: Option<&str>) -> String {
    let fallback = |s: &str| crate::collect::layout::camera_dir(&format!("import|cam:{s}"), 0, 0);
    if let Some(c) = camera.map(str::trim).filter(|c| !c.is_empty()) {
        return fallback(c);
    }
    let name = file
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if meva_time(&name).is_some() {
        let parts: Vec<&str> = name.split('.').collect();
        if let (Some(site), Some(cam)) = (parts.get(3), parts.get(4)) {
            return fallback(&format!("meva-{site}-{cam}"));
        }
    }
    let key = crate::static_memory::camera_key("import", &name, 0, 0);
    if key.contains("|cam:") {
        crate::collect::layout::camera_dir(&key, 0, 0)
    } else {
        "import".into()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
