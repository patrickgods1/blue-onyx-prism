//! Names in the dataset folder: a request's camera folder, day folder and file stem, the
//! relative-path check every served or queued path goes through ([`parse_rel`], [`resolve`], and
//! [`Walker`] for a walk over many frames), and the listing of the day folders ([`day_dirs`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Scene folders: [`Scene::ALL`](crate::image_stats::Scene::ALL) spelled (`day`, `night`, `ir`).
pub const SCENES: [&str; 3] = [
    crate::image_stats::Scene::Day.as_str(),
    crate::image_stats::Scene::Night.as_str(),
    crate::image_stats::Scene::Ir.as_str(),
];

/// Longest camera folder name.
const MAX_CAMERA_LEN: usize = 64;
/// Longest request id in a file name.
const MAX_ID_LEN: usize = 32;

/// The camera folder of a request: the camera part of `camera_key` (`<model>|cam:<camera>`),
/// else `frame-<w>x<h>`; lowercase ASCII letters, digits, `-` and `_` only. A Windows device name
/// (`aux`, `con`, `nul`, `prn`, `com1`-style, [`crate::fsx::is_windows_reserved`]) gets a `_`
/// (`aux_`) on every OS, since Windows cannot create such a folder and datasets get copied there
/// (QA-059); a camera folder `aux` written before on Linux / macOS stays readable ([`camera_ok`],
/// [`parse_rel`]), and that camera's new frames go to `aux_`.
pub fn camera_dir(camera_key: &str, w: u32, h: u32) -> String {
    let raw = match camera_key.split_once("|cam:") {
        Some((_, cam)) => cam.to_string(),
        None => format!("frame-{w}x{h}"),
    };
    let mut s: String = raw
        .chars()
        .map(|c| {
            let c = c.to_ascii_lowercase();
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(MAX_CAMERA_LEN)
        .collect();
    if s.trim_matches('_').is_empty() {
        s = format!("frame-{w}x{h}");
    }
    // Never at the length limit: a reserved name has at most 4 characters.
    if crate::fsx::is_windows_reserved(&s) {
        s.push('_');
    }
    s
}

/// A request id safe for a file name (`[A-Za-z0-9_-]`, at most 32 characters).
pub fn safe_id(id: &str) -> String {
    let s: String = id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(MAX_ID_LEN)
        .collect();
    if s.is_empty() { "req".into() } else { s }
}

/// The day folder (`YYYY-MM-DD`) of a frame taken at `t`: its date in `zone`, the same date as
/// the first 8 digits of its stem ([`crate::clock::Zone::frame_stamp`]). The collector and the
/// import both name folders through this.
pub fn day_folder(zone: crate::clock::Zone, t: impl Into<chrono::DateTime<chrono::Utc>>) -> String {
    zone.day(t).format("%Y-%m-%d").to_string()
}

/// A frame's path relative to the dataset folder, checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rel {
    pub scene: String,
    pub camera: String,
    pub date: String,
    /// File stem (`<ts>_<request_id>`).
    pub stem: String,
}

impl Rel {
    pub fn day_dir(&self) -> String {
        format!("{}/{}/{}", self.scene, self.camera, self.date)
    }
    pub fn jpg(&self) -> String {
        format!("{}/{}.jpg", self.day_dir(), self.stem)
    }
    pub fn json(&self) -> String {
        format!("{}/{}.json", self.day_dir(), self.stem)
    }
    pub fn to_path(&self, dir: &Path, ext: &str) -> PathBuf {
        dir.join(&self.scene)
            .join(&self.camera)
            .join(&self.date)
            .join(format!("{}.{ext}", self.stem))
    }
}

fn name_ok(s: &str, max: usize) -> bool {
    !s.is_empty()
        && s.len() <= max
        && s.chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
}

/// Whether `s` can be a camera folder ([`camera_dir`]'s alphabet and length).
pub fn camera_ok(s: &str) -> bool {
    name_ok(s, MAX_CAMERA_LEN)
}

/// Whether `s` has a day folder's shape, `YYYY-MM-DD` (digits and dashes only; no calendar check).
pub(crate) fn date_ok(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 10
        && b.iter().enumerate().all(|(i, c)| match i {
            4 | 7 => *c == b'-',
            _ => c.is_ascii_digit(),
        })
}

pub(super) fn stem_ok(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Whether the file `name` is one another OS leaves in a folder copied from it: a macOS
/// AppleDouble file (`._<name>`, written beside every file copied to exFAT, FAT or SMB) or
/// `.DS_Store`. Never a frame, sidecar or label file whatever its extension: folder scans of the
/// dataset skip it (no stray, no damaged label file, no frame to prune) and nothing deletes it,
/// since it is not ours. Such names already fail [`parse_rel`] (a stem has no `.`).
pub fn is_os_metadata(name: &str) -> bool {
    name.starts_with("._") || name == ".DS_Store"
}

/// Whether `stem` is a frame's file stem the collector or an import writes: the layout's alphabet
/// and length, starting with a frame stamp ([`crate::clock::parse_frame_stamp`]; both zones'
/// shapes). Retention removes an orphan `<stem>.json` only under such a name.
pub fn is_frame_stem(stem: &str) -> bool {
    stem_ok(stem) && crate::clock::parse_frame_stamp(stem).is_some()
}

/// Parse `<scene>/<camera>/<YYYY-MM-DD>/<stem>.jpg` (or `.json`): exactly four components of
/// the allowed characters, a known scene, no `.`/`..`, no separators other than `/`. Anything
/// else is None, so a path from a client can never leave the dataset folder.
pub fn parse_rel(rel: &str) -> Option<Rel> {
    if rel.contains('\\') || rel.contains('\0') {
        return None;
    }
    let parts: Vec<&str> = rel.split('/').collect();
    let [scene, camera, date, file] = parts.as_slice() else {
        return None;
    };
    let stem = file
        .strip_suffix(".jpg")
        .or_else(|| file.strip_suffix(".json"))?;
    (SCENES.contains(scene) && name_ok(camera, MAX_CAMERA_LEN) && date_ok(date) && stem_ok(stem))
        .then(|| Rel {
            scene: (*scene).to_string(),
            camera: (*camera).to_string(),
            date: (*date).to_string(),
            stem: stem.to_string(),
        })
}

/// The file `rel` names under `dir` (`ext` = `jpg` or `json`), only when it parses, exists as
/// a regular file (not a symlink) and its canonical path is inside the canonical `dir`.
pub fn resolve(dir: &Path, rel: &str, ext: &str) -> Option<PathBuf> {
    let r = parse_rel(rel)?;
    let p = r.to_path(dir, ext);
    let meta = std::fs::symlink_metadata(&p).ok()?;
    if !meta.file_type().is_file() {
        return None;
    }
    let (root, real) = (dir.canonicalize().ok()?, p.canonicalize().ok()?);
    real.starts_with(&root).then_some(real)
}

/// [`resolve`] for one walk over many frames: the same answers, with the root canonicalized once
/// and each `<scene>/<camera>/<date>` folder once, then per file only a look at the leaf
/// (`symlink_metadata`: a regular file, no symlink). The real path is the canonical day folder
/// plus the leaf's name, which is what canonicalizing a regular file's path gives.
///
/// A day folder is checked once: one that is missing, or that a symlink takes outside the root,
/// refuses all its frames for one failed call; one a symlink keeps inside the root works, as in
/// [`resolve`]. Scope it to a walk, not longer: the answers are as of the first look. [`Clone`] it
/// for the threads of a walk, so the root is not looked at again.
#[derive(Debug, Clone)]
pub struct Walker<'a> {
    dir: &'a Path,
    /// The canonical root, None when `dir` has none (then nothing resolves).
    root: Option<PathBuf>,
    /// `<scene>/<camera>/<date>` -> its canonical folder, None when it refuses.
    days: HashMap<String, Option<PathBuf>>,
    /// Day folders looked at on disk.
    #[cfg(test)]
    day_lookups: usize,
}

impl<'a> Walker<'a> {
    pub fn new(dir: &'a Path) -> Self {
        Self {
            dir,
            root: dir.canonicalize().ok(),
            days: HashMap::new(),
            #[cfg(test)]
            day_lookups: 0,
        }
    }

    /// The canonical folder of `r`'s day, when it is inside the root.
    fn day(&mut self, r: &Rel) -> Option<&Path> {
        let root = self.root.as_ref()?;
        let dir = self.dir;
        #[cfg(test)]
        let lookups = &mut self.day_lookups;
        self.days
            .entry(r.day_dir())
            .or_insert_with(|| {
                #[cfg(test)]
                {
                    *lookups += 1;
                }
                let day = dir.join(&r.scene).join(&r.camera).join(&r.date);
                let real = day.canonicalize().ok()?;
                real.starts_with(root).then_some(real)
            })
            .as_deref()
    }

    /// The file of `r` with extension `ext`: [`resolve`] of an already parsed path.
    pub fn file(&mut self, r: &Rel, ext: &str) -> Option<PathBuf> {
        let p = self.day(r)?.join(format!("{}.{ext}", r.stem));
        let meta = std::fs::symlink_metadata(&p).ok()?;
        meta.file_type().is_file().then_some(p)
    }

    /// [`resolve`].
    pub fn resolve(&mut self, rel: &str, ext: &str) -> Option<PathBuf> {
        self.file(&parse_rel(rel)?, ext)
    }
}

/// Subfolders of `p`, a folder of the dataset `dir`, that are real directories (symlinks skipped),
/// sorted; `p` itself in `unreadable` when it exists and cannot be listed, or not to its end
/// ([`super::list`]: then those read so far are in the answer).
fn subdirs(p: &Path, dir: &Path, unreadable: &mut Vec<PathBuf>) -> Vec<PathBuf> {
    let listing = super::list(p, dir);
    if listing.failed {
        unreadable.push(p.to_path_buf());
    }
    let mut out: Vec<PathBuf> = listing
        .entries
        .into_iter()
        .filter(|(_, t)| t.is_dir())
        .map(|(name, _)| p.join(name))
        .collect();
    out.sort();
    out
}

/// Every `<dir>/<scene>/<camera>/<date>` folder with valid names, oldest date first.
pub fn day_dirs(dir: &Path) -> Vec<PathBuf> {
    day_dirs_checked(dir).0
}

/// [`day_dirs`], and the scene and camera folders it could not list, or not to their end, so a caller
/// that must not shrink silently can say so. A `dir` that is not there is an empty dataset.
pub fn day_dirs_checked(dir: &Path) -> (Vec<PathBuf>, Vec<PathBuf>) {
    days_of(dir, None)
}

/// [`day_dirs_checked`] of one camera: what filtering its answer by camera folder gives, without
/// listing the other cameras. The camera folders are listed, never joined from `camera`: a name
/// from a client reaches no path, and a symlinked camera folder is skipped like any other.
pub fn camera_day_dirs(dir: &Path, camera: &str) -> (Vec<PathBuf>, Vec<PathBuf>) {
    days_of(dir, Some(camera))
}

fn days_of(dir: &Path, only: Option<&str>) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let mut out = Vec::new();
    let mut unreadable = Vec::new();
    if super::super::config::nothing_at(dir) {
        return (out, unreadable);
    }
    for scene in SCENES {
        for cam in subdirs(&dir.join(scene), dir, &mut unreadable) {
            let cam_ok = cam
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| name_ok(n, MAX_CAMERA_LEN) && only.is_none_or(|c| c == n));
            if !cam_ok {
                continue;
            }
            for day in subdirs(&cam, dir, &mut unreadable) {
                if day
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(date_ok)
                {
                    out.push(day);
                }
            }
        }
    }
    out.sort_by(|a, b| a.file_name().cmp(&b.file_name()).then_with(|| a.cmp(b)));
    (out, unreadable)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
