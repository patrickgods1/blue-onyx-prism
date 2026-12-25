//! The frames of a dataset folder and their label files: one frame, resolved ([`Frame::resolve`],
//! [`Frame::resolve_in`] on a walk; every frame reference goes through [`layout::parse_rel`] /
//! [`layout::resolve`]), and the walks that list the label files ([`label_files`], [`scan_labels`],
//! [`camera_label_files`]). Reads only.

use super::super::layout::{self, Rel};
use super::super::record::Record;
use super::{LABELS_SUFFIX, LabelFile, MAX_SIDECAR_BYTES, read, read_capped};
use anyhow::{Context, Result, bail};
use std::collections::HashSet;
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

    /// Whether the frame `rel` of `dir`, which did not resolve, could not be looked at: a share that went
    /// away, a folder without rights. Not one that is certainly gone ([`layout::frame_gone`]), and not
    /// one that never resolves: no path of a frame, something else than a regular file (a symlink, a
    /// folder) as its image, sidecar or label file, a day folder that is none or that a symlink takes
    /// outside `dir`.
    pub(super) fn unseen(dir: &Path, rel: &str) -> bool {
        let Some(r) = layout::parse_rel(rel).filter(|_| rel.ends_with(".jpg")) else {
            return false;
        };
        let day = dir.join(r.day_dir());
        let no_file = |name: String| {
            std::fs::symlink_metadata(day.join(name)).is_ok_and(|m| !m.file_type().is_file())
        };
        if layout::frame_gone(dir, rel)
            || no_file(format!("{}.jpg", r.stem))
            || no_file(format!("{}.json", r.stem))
            || no_file(format!("{}{LABELS_SUFFIX}", r.stem))
        {
            return false;
        }
        match (dir.canonicalize(), day.canonicalize()) {
            (Ok(root), Ok(real)) => real.starts_with(&root) && real.is_dir(),
            _ => true,
        }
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
