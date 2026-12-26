//! What is read back of a prepared dataset: the dataset itself ([`read_prepared`]), the source of
//! each image ([`read_image_sources`], [`seen_sources`]), its inputs ([`read_summary_sources`])
//! and its held-out fingerprint ([`read_heldout_fingerprint`]).

use super::names;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// What [`write`] produced.
///
/// [`write`]: super::write()
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Prepared {
    pub dir: PathBuf,
    pub classes: Vec<String>,
    /// Training image entries (repeats counted).
    pub train_images: usize,
    /// Unique training frames (repeats counted once).
    pub train_frames: usize,
    pub valid_images: usize,
    /// [`Stats::valid_groups`].
    ///
    /// [`Stats::valid_groups`]: super::Stats::valid_groups
    pub valid_groups: Vec<String>,
    /// The held-out benchmark set (`dir:<path>`), when frames were held out.
    pub heldout_dir: Option<PathBuf>,
    pub heldout_images: usize,
    /// [`Plan::heldout_fingerprint`].
    ///
    /// [`Plan::heldout_fingerprint`]: super::Plan::heldout_fingerprint
    pub heldout_fingerprint: String,
    pub warnings: Vec<String>,
    /// [`BalanceReport::summary`] when the run balanced.
    ///
    /// [`BalanceReport::summary`]: super::BalanceReport::summary
    #[serde(skip_serializing_if = "Option::is_none")]
    pub balance_summary: Option<String>,
}

/// The [`Prepared`] of the dataset already in `dir` (its `dataset.json`, `<dir>/heldout`), for a
/// run that exports again without assembling anything. A file that does not read is an error: the
/// export checks the class list against it.
pub fn read_prepared(dir: &Path) -> Result<Prepared> {
    #[derive(Deserialize, Default)]
    struct SavedStats {
        #[serde(default)]
        valid_groups: Vec<String>,
    }
    #[derive(Deserialize)]
    struct Saved {
        classes: Vec<String>,
        train_images: usize,
        #[serde(default)]
        train_frames: usize,
        valid_images: usize,
        heldout_images: usize,
        #[serde(default)]
        heldout_fingerprint: String,
        #[serde(default)]
        warnings: Vec<String>,
        #[serde(default)]
        stats: SavedStats,
    }
    let p = dir.join("dataset.json");
    let bytes = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
    let s: Saved =
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", p.display()))?;
    let heldout = dir.join("heldout");
    Ok(Prepared {
        dir: dir.to_path_buf(),
        classes: s.classes,
        train_images: s.train_images,
        train_frames: s.train_frames,
        valid_images: s.valid_images,
        valid_groups: s.stats.valid_groups,
        heldout_dir: heldout.is_dir().then_some(heldout),
        heldout_images: s.heldout_images,
        heldout_fingerprint: s.heldout_fingerprint,
        warnings: s.warnings,
        balance_summary: None,
    })
}

/// The file of a prepared dataset that names, for every image in `images/` (the names
/// `train.txt` and `valid.txt` list), the source image it was linked or copied from: a JSON object
/// `{"<name>": "<source path>"}`. The names are not the sources' own (a source prefix, a 120-byte
/// cut, a `-2` for a name taken twice), so a reader that must know which frame an image is (the
/// dataset check's unseen check) reads this instead of guessing.
pub const IMAGE_SOURCES_FILE: &str = "image_sources.json";

/// [`IMAGE_SOURCES_FILE`] of the prepared dataset in `dir`.
pub fn read_image_sources(dir: &Path) -> Result<BTreeMap<String, PathBuf>> {
    let p = dir.join(IMAGE_SOURCES_FILE);
    let bytes = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", p.display()))
}

/// The source file names of the images a prepared dataset (`<run>/data`) lists in `train.txt` and
/// `valid.txt` ([`seen_sources`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SeenSources {
    /// One per line of `train.txt` (balancing's repeats kept): the file name of the image's source
    /// (for a review export's frame, its flat name `<scene>.<camera>.<date>.<stem>.jpg`).
    pub train: Vec<String>,
    /// The same for `valid.txt` (a dataset without the list has none).
    pub valid: Vec<String>,
    /// Why [`IMAGE_SOURCES_FILE`] was not used for some or all names (it does not read, or does
    /// not list a name), for the caller's warnings; the names there were taken as they are.
    pub notes: Vec<String>,
}

/// [`SeenSources`] of the prepared dataset in `data` (QA-104): each listed image as its source's
/// file name from [`IMAGE_SOURCES_FILE`], which is exact whatever the dataset named the image (a
/// stem cut to 120 bytes, a `-2` for a name taken twice). A dataset written without that record,
/// a record that does not read, or a name it does not list falls back to the name itself without
/// its `s<N>-` prefix ([`names::split_source`]), which is the source's file name unless
/// [`names`] cut or numbered it (such a name then reads as no frame). The one rule of the readers
/// that tell which frames a run saw and only warn about the rest (auto-label's `--missing-only`,
/// the benchmark's fair frames, the camera days trained on); the dataset check refuses instead
/// (`refine::quick::seen_of`). An error: `train.txt` does not read, or `valid.txt` does not read
/// for another reason than being absent.
pub fn seen_sources(data: &Path) -> Result<SeenSources> {
    fn list(path: &Path, missing_ok: bool) -> Result<Vec<String>> {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if missing_ok && e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        Ok(text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(|l| l.rsplit('/').next().unwrap_or(l).to_string())
            .collect())
    }
    let train = list(&data.join("train.txt"), false)?;
    let valid = list(&data.join("valid.txt"), true)?;
    let mut notes = Vec::new();
    let record = data.join(IMAGE_SOURCES_FILE);
    let sources = if record.is_file() {
        match read_image_sources(data) {
            Ok(s) => Some(s),
            Err(e) => {
                notes.push(format!("{e:#}; its images are told by their names"));
                None
            }
        }
    } else {
        None
    };
    let mut unlisted = 0usize;
    let mut source_of = |n: String| -> String {
        if let Some(sources) = &sources {
            match sources.get(&n).and_then(|p| p.file_name()) {
                Some(f) => return f.to_string_lossy().into_owned(),
                None => unlisted += 1,
            }
        }
        match names::split_source(&n) {
            Some((_, rest)) => rest.to_string(),
            None => n,
        }
    };
    let train: Vec<String> = train.into_iter().map(&mut source_of).collect();
    let valid: Vec<String> = valid.into_iter().map(&mut source_of).collect();
    if unlisted > 0 {
        notes.push(format!(
            "{unlisted} listed images are not in {}; they are told by their names",
            record.display()
        ));
    }
    Ok(SeenSources {
        train,
        valid,
        notes,
    })
}

/// One source in `dataset.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceSummary {
    pub dir: PathBuf,
    /// `review` or the public set's id.
    pub kind: String,
    pub license: String,
    pub frames: usize,
    pub used_train: usize,
    pub used_heldout: usize,
}

/// Read `dataset.json` sources of a prepared dataset (provenance).
pub fn read_summary_sources(dir: &Path) -> Vec<SourceSummary> {
    #[derive(Deserialize)]
    struct S {
        #[serde(default)]
        sources: Vec<SourceSummary>,
    }
    std::fs::read(dir.join("dataset.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<S>(&b).ok())
        .map(|s| s.sources)
        .unwrap_or_default()
}

/// The held-out fingerprint in the `dataset.json` beside a held-out set (`<data>/heldout`); None
/// for datasets of older versions.
pub fn read_heldout_fingerprint(heldout_dir: &Path) -> Option<String> {
    #[derive(Deserialize)]
    struct S {
        #[serde(default)]
        heldout_fingerprint: Option<String>,
    }
    let b = std::fs::read(heldout_dir.parent()?.join("dataset.json")).ok()?;
    serde_json::from_slice::<S>(&b)
        .ok()?
        .heldout_fingerprint
        .filter(|f| !f.is_empty())
}
