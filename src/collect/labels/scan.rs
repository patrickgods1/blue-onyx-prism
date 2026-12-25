//! The frames of a dataset folder and their label files: one frame, resolved ([`Frame::resolve`],
//! [`Frame::resolve_in`] on a walk; every frame reference goes through [`layout::parse_rel`] /
//! [`layout::resolve`]), and the walks that list the label files ([`label_files`], [`scan_labels`],
//! [`camera_label_files`]). Reads only.

use super::super::layout::{self, Rel};
use super::super::record::Record;
use super::{LABELS_SUFFIX, LabelFile, MAX_SIDECAR_BYTES, read, read_capped};
use anyhow::{Context, Result, bail};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// A frame of the dataset, resolved: every path is inside the dataset folder.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub rel: Rel,
    /// Canonical image path.
    pub jpg: PathBuf,
    /// Canonical sidecar path.
    pub sidecar: PathBuf,
    /// `<stem>.labels.json` in the same folder (may not exist).
    pub labels: PathBuf,
}

impl Frame {
    /// The frame `rel` (`<scene>/<camera>/<date>/<stem>.jpg`) names under `dir`, when it parses,
    /// its image and sidecar exist as regular files inside `dir` ([`layout::resolve`]) and its
    /// label file, if present, is a regular file (no symlink).
    pub fn resolve(dir: &Path, rel: &str) -> Option<Self> {
        let r = layout::parse_rel(rel).filter(|_| rel.ends_with(".jpg"))?;
        let jpg = layout::resolve(dir, &r.jpg(), "jpg")?;
        let sidecar = layout::resolve(dir, &r.json(), "json")?;
        Self::with_labels(r, jpg, sidecar)
    }

    /// [`Self::resolve`] on a walk over many frames ([`layout::Walker`]): the same answers.
    pub fn resolve_in(walker: &mut layout::Walker<'_>, rel: &str) -> Option<Self> {
        let r = layout::parse_rel(rel).filter(|_| rel.ends_with(".jpg"))?;
        let jpg = walker.file(&r, "jpg")?;
        let sidecar = walker.file(&r, "json")?;
        Self::with_labels(r, jpg, sidecar)
    }

    /// The frame of `jpg` and `sidecar`, resolved, when its label file is no symlink.
    fn with_labels(r: Rel, jpg: PathBuf, sidecar: PathBuf) -> Option<Self> {
        let labels = jpg.parent()?.join(format!("{}{LABELS_SUFFIX}", r.stem));
        if let Ok(m) = std::fs::symlink_metadata(&labels)
            && !m.file_type().is_file()
        {
            return None;
        }
        Some(Self {
            rel: r,
            jpg,
            sidecar,
            labels,
        })
    }

    /// The sidecar.
    pub fn record(&self) -> Result<Record> {
        let bytes = read_capped(&self.sidecar, MAX_SIDECAR_BYTES)?;
        let rec: Record = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", self.sidecar.display()))?;
        if rec.version > super::super::record::RECORD_VERSION {
            bail!(
                "{}: sidecar version {} is newer than this build understands",
                self.sidecar.display(),
                rec.version
            );
        }
        Ok(rec)
    }

    /// The saved label file, if any.
    pub fn labels(&self) -> Result<Option<LabelFile>> {
        read(&self.labels)
    }
}

/// Which frames of a walk that did not resolve could not be looked at: a share that went away, a folder
/// without rights. Not one that is certainly gone ([`layout::frame_gone`]), and not one that never
/// resolves: no path of a frame, something else than a regular file (a symlink, a folder) as its image,
/// sidecar or label file, a day folder that is none or that a symlink takes outside the dataset.
///
/// A day folder that could not be looked at is asked once for all its frames: on a share that went away
/// every look may take its time-out. Scope it to a walk, like [`layout::Walker`].
#[derive(Debug)]
pub(super) struct Unseen<'a> {
    dir: &'a Path,
    /// The canonical root once it was asked for; `Some(None)` when it could not be looked at.
    root: Option<Option<PathBuf>>,
    /// `<scene>/<camera>/<date>` -> the answer for each of its frames, None when each has its own.
    days: HashMap<String, Option<bool>>,
}

impl<'a> Unseen<'a> {
    pub(super) fn new(dir: &'a Path) -> Self {
        Self {
            dir,
            root: None,
            days: HashMap::new(),
        }
    }

    /// Whether the frame `rel`, which did not resolve, could not be looked at.
    pub(super) fn frame(&mut self, rel: &str) -> bool {
        let Some(r) = layout::parse_rel(rel).filter(|_| rel.ends_with(".jpg")) else {
            return false;
        };
        let key = r.day_dir();
        let day = self.dir.join(&key);
        let known = match self.days.get(&key) {
            Some(known) => *known,
            None => {
                let known = self.day(&day);
                self.days.insert(key.clone(), known);
                known
            }
        };
        if let Some(unseen) = known {
            return unseen;
        }
        let look = |ext: &str| std::fs::symlink_metadata(day.join(format!("{}{ext}", r.stem)));
        let no_file = |ext: &str| look(ext).is_ok_and(|m| !m.file_type().is_file());
        if layout::frame_gone(self.dir, rel)
            || no_file(".jpg")
            || no_file(".json")
            || no_file(LABELS_SUFFIX)
        {
            return false;
        }
        // An error, or "not found" in a dataset folder that went: that says nothing of this one file.
        if look(".jpg")
            .is_err_and(|e| e.kind() != std::io::ErrorKind::NotFound || !self.dir.is_dir())
        {
            self.days.insert(key, Some(true));
        }
        true
    }

    /// The answer for every frame of the day folder `day`, None when it can be looked into.
    fn day(&mut self, day: &Path) -> Option<bool> {
        let dir = self.dir;
        let Some(root) = self.root.get_or_insert_with(|| dir.canonicalize().ok()) else {
            return Some(true);
        };
        let real = day.canonicalize();
        match real.and_then(|real| Ok((std::fs::metadata(&real)?, real))) {
            Ok((m, real)) => (!m.is_dir() || !real.starts_with(root)).then_some(false),
            Err(e) => match e.kind() {
                // A file in the place of the scene or camera folder.
                std::io::ErrorKind::NotADirectory => Some(false),
                // Gone, or the dataset folder went: each frame's look tells ([`layout::frame_gone`]).
                std::io::ErrorKind::NotFound => None,
                _ => Some(true),
            },
        }
    }
}

/// Every label file under `dir` with its frame (`<scene>/<camera>/<date>/<stem>.jpg`), in day
/// folder order then by name. Files whose frame image is gone are left out.
pub fn label_files(dir: &Path) -> Vec<(String, PathBuf)> {
    scan_labels(dir).files
}

/// What [`scan_labels`] found.
#[derive(Debug, Default)]
pub struct LabelScan {
    /// Label files with their frame, as [`label_files`] lists them.
    pub files: Vec<(String, PathBuf)>,
    /// Label files whose frame image is gone, the same way.
    pub orphans: Vec<(String, PathBuf)>,
    /// Scene, camera and day folders that exist but could not be listed, or not to their end: some
    /// or all of their frames are in neither list.
    pub unreadable: Vec<PathBuf>,
}

/// The label files under `dir`, and what a caller that must not shrink silently (an export) has
/// to tell about the ones it cannot use.
pub fn scan_labels(dir: &Path) -> LabelScan {
    scan_days(dir, layout::day_dirs_checked(dir))
}

/// [`label_files`] of one camera, without listing the other cameras' folders.
pub fn camera_label_files(dir: &Path, camera: &str) -> Vec<(String, PathBuf)> {
    scan_days(dir, layout::camera_day_dirs(dir, camera)).files
}

/// [`scan_labels`] of the `(day folders, folders not listed)` of [`layout::day_dirs_checked`].
fn scan_days(dir: &Path, (days, unreadable): (Vec<PathBuf>, Vec<PathBuf>)) -> LabelScan {
    let mut out = LabelScan {
        unreadable,
        ..LabelScan::default()
    };
    for day in days {
        let listing = layout::list(&day, dir);
        if listing.failed {
            out.unreadable.push(day.clone());
        }
        // The listing says what is a regular file, so a frame costs no look of its own.
        let (mut names, mut images) = (Vec::new(), HashSet::new());
        for name in listing
            .entries
            .into_iter()
            .filter(|(_, t)| t.is_file())
            .filter_map(|(name, _)| name.into_string().ok())
        {
            if name.ends_with(LABELS_SUFFIX) {
                names.push(name);
            } else if name.ends_with(".jpg") {
                images.insert(name);
            }
        }
        names.sort();
        let Ok(rel_day) = day.strip_prefix(dir) else {
            continue;
        };
        let rel_day: Vec<String> = rel_day
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect();
        for n in names {
            let Some(stem) = n.strip_suffix(LABELS_SUFFIX) else {
                continue;
            };
            let rel = format!("{}/{stem}.jpg", rel_day.join("/"));
            if layout::parse_rel(&rel).is_none() {
                continue;
            }
            // Not listed as a regular file: a symlink, or another case on a blind file system.
            let image = format!("{stem}.jpg");
            let at = day.join(&image);
            if images.contains(&image) || at.is_file() {
                out.files.push((rel, day.join(n)));
            } else if !listing.failed || layout::file_gone(&at, &day) {
                out.orphans.push((rel, day.join(n)));
            }
        }
    }
    out
}
