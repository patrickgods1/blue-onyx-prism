//! Writing the selected frames of an import into the dataset folder, in the collector's layout
//! (`<dir>/<scene>/<camera>/<date>/<stem>.{jpg,json}` + `index.jsonl`, `docs/reference/file-formats.md`): a
//! version-1 sidecar without detections, `source: "import:<id>"` and its provenance; then the
//! frames are queued for review (`review-queue.jsonl`) and the import is listed in
//! `<dir>/imports.jsonl`. Each frame goes in through the writer the collector uses too,
//! [`layout::write_frame`]: each file atomically, image first, then sidecar, then the index line;
//! when the sidecar or the index line fails (a full disk), the frame's files are removed again, so
//! a frame is either complete or absent. A write that
//! stops part way ([`write_frames_with`]) answers the frames written so far, and whoever calls it
//! decides whether it goes on without a frame whose image cannot be read. A frame already
//! imported (the same camera, millisecond and dHash) is skipped; each day folder that check needs
//! is listed once per write ([`Imported`]), not once per frame.
//!
//! The dataset folder is shared with the collector thread, whose retention rewrites day indexes and
//! removes emptied folders: the frame writer appends index lines through [`layout::append_index`]
//! (the dataset's cross-process index lock), and writes the image through [`layout::write_in_day`],
//! which makes the day folder again when retention removed it, still empty, after this made it
//! (why a retry rather than holding the lock across the frame's decode: its doc).

use crate::clock::Zone;
use crate::collect::config::make_dataset_folder;
use crate::collect::layout::{self, FrameStep, FrameWriteError, Rel};
use crate::collect::record::{self, Provenance, Record, Stats};
use crate::image_stats::ImageStats;
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// The list of imports in the dataset folder.
pub const IMPORTS_FILE: &str = "imports.jsonl";

/// One frame to write.
#[derive(Debug, Clone)]
pub struct Frame {
    /// The image file to copy (a JPEG from the extraction, or the source image).
    pub file: PathBuf,
    /// The original file name (Blue Iris names carry the camera).
    pub image_name: String,
    pub camera: String,
    /// Recording time of the frame (the camera folder's date and the file name come from it).
    pub time: SystemTime,
    pub width: u32,
    pub height: u32,
    pub stats: ImageStats,
    pub dhash: u64,
    pub provenance: Provenance,
}

/// One line of `imports.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportLine {
    pub id: String,
    pub created: String,
    /// What was imported (file name, URL or dataset).
    pub source: String,
    /// `path | url | dataset`.
    pub kind: String,
    pub license: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution: Option<String>,
    pub frames: usize,
    pub cameras: Vec<String>,
    /// Frames per scene.
    pub scenes: std::collections::BTreeMap<String, usize>,
    /// The videos whose frames are in, to know them again ([`super::repeats`]); none in a line from
    /// before 0.3.1.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub videos: Vec<ImportedVideo>,
}

/// A video an import finished and wrote frames of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportedVideo {
    /// Its file name, or its URL as [`super::source::redact_url`] shows it.
    pub name: String,
    pub camera: String,
    /// [`super::repeats::print_of`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub print: Option<String>,
    /// [`super::repeats::site_key`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub site: Option<String>,
    /// Its length: a later part of the same recording starts after it
    /// ([`super::source::segment_offsets`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    /// Its frames in the dataset (`<scene>/<camera>/<date>/<stem>.jpg`), also those an earlier import had
    /// written: [`ImportLine::frames`] does not count them.
    pub frames: Vec<String>,
}

impl ImportLine {
    /// `created` (stored UTC) for people, in `zone` ([`Zone::display`], `2026-11-16 14:02 PST`);
    /// the stored text when it is not RFC 3339.
    pub fn created_in(&self, zone: Zone) -> String {
        zone.display_stored(&self.created)
    }

    /// [`Self::created_in`] the process-wide zone, for the import lists of the Import and
    /// Collect tabs.
    pub fn created_shown(&self) -> String {
        self.created_in(crate::clock::zone())
    }
}

/// The imports listed in `dir` (newest last; lines that do not parse are skipped).
pub fn read_imports(dir: &Path) -> Vec<ImportLine> {
    layout::read_lines(&dir.join(IMPORTS_FILE)).lines
}

/// The timestamp an imported frame's stem starts with: [`crate::clock::Zone::frame_stamp`] of its
/// recording time in `zone` (the import job matches written frames by it, so both use this).
pub fn stamp(zone: Zone, time: SystemTime) -> String {
    zone.frame_stamp(time)
}

/// The part of the import `import_id` that the names of its frames have after `_imp-`.
pub fn tag_of(import_id: &str) -> String {
    import_id
        .rsplit('-')
        .next()
        .unwrap_or("0000")
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(8)
        .collect()
}

fn stem_of(zone: Zone, time: SystemTime, id4: &str, n: usize) -> String {
    format!("{}_imp-{id4}-{n:05}", stamp(zone, time))
}

/// The record of an imported frame (no detections); [`layout::write_frame`] sets its `id` and
/// `image`.
fn record_of(f: &Frame, rel: &Rel, import_id: &str) -> Record {
    let mut r = record::empty_record();
    r.request_id = rel
        .stem
        .split_once('_')
        .map_or_else(|| rel.stem.clone(), |(_, x)| x.to_string());
    r.timestamp = crate::collect::utc_rfc3339(f.time);
    r.model = "import".into();
    r.image_name = f.image_name.clone();
    r.camera = f.camera.clone();
    r.camera_key = format!("import|cam:{}", f.camera);
    r.scene = rel.scene.clone();
    r.stats = Stats::from(f.stats);
    r.width = f.width;
    r.height = f.height;
    r.threshold = 0.0;
    r.dhash = crate::collect::dhash::hex(f.dhash);
    r.source = Some(format!("import:{import_id}"));
    r.provenance = Some(f.provenance.clone());
    r
}

/// The imported sidecars (`<stamp>_imp-*.json`, never a label file) of the day folders one
/// write looked in, by stamp: each folder is listed once per [`write_frames_with`] and the frames
/// it writes are added as they go, so the already-imported check costs one listing per folder
/// rather than one per frame (a day of 5,000 imported frames used to be listed 5,000 times while
/// it grew). A sidecar is read only on a stamp hit, for its dHash.
#[derive(Debug, Default)]
struct Imported {
    days: HashMap<PathBuf, HashMap<DateTime<Utc>, Vec<PathBuf>>>,
}

#[cfg(test)]
thread_local! {
    /// Day folders listed by [`list_imported`] on this thread (tests count them).
    static LISTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The stamp of `name` when it names an imported frame's sidecar (cheap name checks first, the
/// stamp parsed only for those).
fn imported_stamp(name: &str) -> Option<DateTime<Utc>> {
    if !name.contains("_imp-")
        || !name.ends_with(".json")
        || name.ends_with(crate::collect::labels::LABELS_SUFFIX)
    {
        return None;
    }
    crate::clock::parse_frame_stamp(name)
}

/// The imported sidecars in `day` by stamp; none when it cannot be read (not there yet).
fn list_imported(day: &Path) -> HashMap<DateTime<Utc>, Vec<PathBuf>> {
    #[cfg(test)]
    LISTED.with(|n| n.set(n.get() + 1));
    let mut by_stamp: HashMap<DateTime<Utc>, Vec<PathBuf>> = HashMap::new();
    let Ok(rd) = std::fs::read_dir(day) else {
        return by_stamp;
    };
    for e in rd.flatten() {
        if let Some(at) = imported_stamp(&e.file_name().to_string_lossy()) {
            by_stamp.entry(at).or_default().push(e.path());
        }
    }
    by_stamp
}

impl Imported {
    /// The sidecar of the imported frame (`<stamp>_imp-*.json`) the camera folder `camera_dir` already
    /// holds of the millisecond `ts` (a frame stamp) with the dHash `hash`: the
    /// same footage imported again. Stamps are compared as instants, so a frame imported before
    /// the `timezone` key (UTC names) or in another zone is found: it looks in the day folder of
    /// `ts` in `zone`, then in the UTC day and the days either side of it (every zone's date is
    /// one of those three).
    fn find(&mut self, camera_dir: &Path, zone: Zone, ts: &str, hash: u64) -> Option<PathBuf> {
        let at = crate::clock::parse_frame_stamp(ts)?;
        let utc = at.date_naive();
        let mut days = vec![zone.day(at)];
        for d in [utc.pred_opt(), Some(utc), utc.succ_opt()]
            .into_iter()
            .flatten()
        {
            if !days.contains(&d) {
                days.push(d);
            }
        }
        let want = crate::collect::dhash::hex(hash);
        days.iter().find_map(|day| {
            let folder = camera_dir.join(day.format("%Y-%m-%d").to_string());
            let listed = self
                .days
                .entry(folder)
                .or_insert_with_key(|f| list_imported(f));
            let same = |p: &&PathBuf| {
                std::fs::read(p)
                    .ok()
                    .and_then(|b| serde_json::from_slice::<Record>(&b).ok())
                    .is_some_and(|r| r.dhash == want)
            };
            listed.get(&at)?.iter().find(same).cloned()
        })
    }

    /// The sidecar `side` was just written: a later frame of this write finds it. A folder not
    /// listed yet reads it from disk when it is.
    fn add(&mut self, side: &Path) {
        let (Some(day), Some(at)) = (
            side.parent(),
            side.file_name()
                .and_then(|n| imported_stamp(&n.to_string_lossy())),
        ) else {
            return;
        };
        if let Some(listed) = self.days.get_mut(day) {
            listed.entry(at).or_default().push(side.to_path_buf());
        }
    }
}

/// Write `frames` of import `import_id` into `dir`; returns the image paths relative to `dir`
/// (`<scene>/<camera>/<date>/<stem>.jpg`), in the order written, and how many frames were
/// skipped as already imported (the same camera, millisecond and dHash). Frames of one import at
/// the same millisecond get distinct numbers; an existing file is never overwritten.
pub fn write_frames(dir: &Path, import_id: &str, frames: &[Frame]) -> Result<(Vec<String>, usize)> {
    write_frames_with(
        dir,
        crate::clock::zone(),
        import_id,
        frames,
        &mut stop_at_unreadable,
    )
    .map_err(|p| p.error)
}

/// What [`write_frames_with`] tells its caller around each frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    /// Frame `n` is next; an error stops the write before it.
    Before(usize),
    /// Frame `n` is in the dataset (its image, sidecar and index line).
    Written(usize),
    /// Frame `n` is skipped: an import wrote it before, as this image path relative to the dataset.
    Already(usize, String),
    /// The image of frame `n` cannot be read or decoded: Ok goes on without the frame, an error stops
    /// the write with the reason of the image.
    Unreadable(usize),
}

/// The hook of a write that needs every frame.
fn stop_at_unreadable(step: Step) -> Result<()> {
    match step {
        Step::Unreadable(n) => anyhow::bail!("the image of frame {n} cannot be read"),
        Step::Before(_) | Step::Written(_) | Step::Already(..) => Ok(()),
    }
}

/// A write that stopped part way: the frames written before `error` (complete, in the index).
#[derive(Debug)]
pub struct Partial {
    pub rels: Vec<String>,
    pub skipped: usize,
    pub error: anyhow::Error,
}

/// [`write_frames`] with the day folders and stems in `zone` (the process-wide zone for
/// [`write_frames`]) and `hook` called before and after each frame (free-space checks, cleanup) and
/// asked about one whose image cannot be read.
pub fn write_frames_with(
    dir: &Path,
    zone: Zone,
    import_id: &str,
    frames: &[Frame],
    hook: &mut dyn FnMut(Step) -> Result<()>,
) -> std::result::Result<(Vec<String>, usize), Partial> {
    let mut out = Vec::with_capacity(frames.len());
    let mut skipped = 0;
    match write_into(dir, zone, import_id, frames, hook, &mut out, &mut skipped) {
        Ok(()) => Ok((out, skipped)),
        Err(error) => Err(Partial {
            rels: out,
            skipped,
            error,
        }),
    }
}

fn write_into(
    dir: &Path,
    zone: Zone,
    import_id: &str,
    frames: &[Frame],
    hook: &mut dyn FnMut(Step) -> Result<()>,
    out: &mut Vec<String>,
    skipped: &mut usize,
) -> Result<()> {
    let id4 = tag_of(import_id);
    let mut imported = Imported::default();
    for (n, f) in frames.iter().enumerate() {
        hook(Step::Before(n))?;
        let scene = f.stats.scene().as_str().to_string();
        let date = layout::day_folder(zone, f.time);
        let ts = stamp(zone, f.time);
        let camera_dir = dir.join(&scene).join(&f.camera);
        if let Some(side) = imported.find(&camera_dir, zone, &ts, f.dhash) {
            *skipped += 1;
            let name = |p: Option<&std::ffi::OsStr>| {
                p.map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
            };
            let there = Rel {
                scene,
                camera: f.camera.clone(),
                date: name(side.parent().and_then(Path::file_name)),
                stem: name(side.file_stem()),
            };
            hook(Step::Already(n, there.jpg()))?;
            continue;
        }
        let mut k = n;
        let rel = loop {
            let rel = Rel {
                scene: scene.clone(),
                camera: f.camera.clone(),
                date: date.clone(),
                stem: stem_of(zone, f.time, &id4, k),
            };
            if !rel.to_path(dir, "jpg").exists() && !rel.to_path(dir, "json").exists() {
                break rel;
            }
            k += frames.len().max(1);
        };
        if layout::parse_rel(&rel.jpg()).is_none() {
            anyhow::bail!(
                "internal: {} is not a valid dataset path (camera {:?})",
                rel.jpg(),
                f.camera
            );
        }
        let day = dir.join(&rel.scene).join(&rel.camera).join(&rel.date);
        // Asks to go on without the frame whose image failed with `e`.
        let mut skip = |e: anyhow::Error| match hook(Step::Unreadable(n)) {
            Ok(()) => {
                tracing::warn!("import: a frame is not written: {e:#}");
                Ok(())
            }
            Err(_) => Err(e),
        };
        let raw = match std::fs::read(&f.file) {
            Ok(raw) => raw,
            Err(e) => {
                skip(anyhow::Error::from(e).context(format!("reading {}", f.file.display())))?;
                continue;
            }
        };
        let mut rec = record_of(f, &rel, import_id);
        if let Err(e) = layout::write_frame(&day, &rel.stem, &raw, &mut rec) {
            let image = matches!(e, FrameWriteError::Decode(_));
            let e = frame_error(e, f, dir, &rel);
            if !image {
                return Err(e);
            }
            skip(e)?;
            continue;
        }
        imported.add(&rel.to_path(dir, "json"));
        out.push(rel.jpg());
        hook(Step::Written(n))?;
    }
    Ok(())
}

/// A failed [`layout::write_frame`] of `f` (as `rel` under `dir`) with the import's context: the
/// file it decoded, or the folder or file it could not write.
fn frame_error(e: FrameWriteError, f: &Frame, dir: &Path, rel: &Rel) -> anyhow::Error {
    let day = || dir.join(&rel.scene).join(&rel.camera).join(&rel.date);
    match e {
        FrameWriteError::Decode(e) => e.context(format!("decoding {}", f.file.display())),
        FrameWriteError::Encode(e) => e,
        FrameWriteError::Io { step, error } => {
            let what = match step {
                FrameStep::Folder => format!("creating {}", day().display()),
                FrameStep::Image => format!("writing {}", rel.to_path(dir, "jpg").display()),
                FrameStep::Sidecar => format!("writing {}", rel.to_path(dir, "json").display()),
                FrameStep::Index => {
                    format!("writing {}", day().join(layout::INDEX_FILE).display())
                }
            };
            anyhow::Error::from(error).context(what)
        }
    }
}

/// Append `line` to `<dir>/imports.jsonl`. An import that kept no frame has not made the folder yet
/// ([`make_dataset_folder`]: one level, never in the place of a drive that is gone).
pub fn append_import(dir: &Path, line: &ImportLine) -> Result<()> {
    make_dataset_folder(dir).with_context(|| format!("creating {}", dir.display()))?;
    layout::append_line(&dir.join(IMPORTS_FILE), &serde_json::to_string(line)?)
        .with_context(|| format!("writing {}", dir.join(IMPORTS_FILE).display()))
}

/// The recording time of a frame `offset_s` seconds into a video that started at `base`.
pub fn frame_time(base: SystemTime, offset_s: Option<f64>) -> SystemTime {
    match offset_s.filter(|o| o.is_finite() && *o >= 0.0) {
        Some(o) => base + Duration::from_secs_f64(o.min(1e9)),
        None => base,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
