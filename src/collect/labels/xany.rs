//! X-AnyLabeling interop. X-AnyLabeling (github.com/CVHub520/X-AnyLabeling) saves one
//! LabelMe-style JSON per image beside it: `{version, flags, shapes, imagePath, imageData,
//! imageHeight, imageWidth, description, checked}`, each shape `{label, score, points,
//! group_id, description, difficult, shape_type, flags, attributes, kie_linking}`. Its
//! `label_file.py` saves a rectangle as four corner points (`[xmin, ymin]`, `[xmax, ymin]`,
//! `[xmax, ymax]`, `[xmin, ymax]`) and loads two-point (diagonal) rectangles too.
//!
//! Export ([`to_xany`]) writes the training boxes of a frame as rectangles, `checked: true` for
//! a reviewed frame, and a record of what was exported beside the files ([`record`]).
//!
//! Import ([`import`]) reads such files back: a file counts as reviewed when `checked` is true (or
//! the caller treats unchecked files as reviewed, except one with no shapes: nobody looked at that
//! frame; and never one marked `failed`, [`CheckedMark`]) and its shapes become the frame's complete set
//! of training boxes ([`apply_import`]). Work done in Review since the export stays: per frame, under
//! the label write lock, the first of these that holds decides ([`Importer::decide`]):
//!
//! 1. the frame is already what the import would make it: nothing is written;
//! 2. its file is as at the export or the last import, and it was reviewed then or its labels changed
//!    since: nothing is written (the file holds nothing new), unless its label file is gone;
//! 3. its labels are as exported: imported;
//! 4. else (or without a record of the frame) a [`Clash`]: left alone and listed, until the caller
//!    names it with the revision it was listed at ([`ImportRequest::anyway`]); a frame no longer at
//!    that revision is listed again ([`ClashWhy::ChangedSinceListed`]).
//!
//! A frame has one file: `<flat name>.json`, else the first that names it. Any other is an error.
//!
//! Each frame is its own label write, so the frames done before a stop
//! ([`super::export::Stopped`]: the service is stopping) are saved and whole, and an import of the
//! same folder again leaves them as they are.

pub mod record;

use super::export::{flat_name, parse_flat_name};
use super::{BoxState, Frame, LabelBox, LabelFile, Source, Status, iou, normalize};
use crate::collect::layout::Rel;
use crate::collect::record::Record;
use anyhow::{Context, Result, bail};
use record::{Entry, ExportRecord, RECORD_FILE, same_result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// `version` written in exported files (X-AnyLabeling only checks it is present).
pub const XANY_VERSION: &str = "2.5.4";
/// IoU at or above which an imported rectangle is an existing box (moved or relabeled).
pub const IMPORT_MATCH_IOU: f32 = 0.9;
/// Most JSON files read by one import.
pub const MAX_IMPORT_FILES: usize = 100_000;
/// Largest X-AnyLabeling JSON read (embedded `imageData` makes files large).
pub const MAX_IMPORT_FILE_BYTES: u64 = 32 * 1024 * 1024;

/// One shape of an X-AnyLabeling file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XShape {
    pub label: String,
    #[serde(default)]
    pub score: Option<f64>,
    pub points: Vec<Vec<f64>>,
    #[serde(default)]
    pub group_id: Option<i64>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub difficult: bool,
    #[serde(default = "polygon")]
    pub shape_type: String,
    #[serde(default)]
    pub flags: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(default)]
    pub attributes: serde_json::Map<String, serde_json::Value>,
    #[serde(default)]
    pub kie_linking: Vec<serde_json::Value>,
}

fn polygon() -> String {
    "polygon".into()
}

/// The `checked` of a file: a flag, or a mark that is neither yes nor no. X-AnyLabeling writes
/// `"failed"` for an image marked so; any other value is unknown here. A mark counts as unchecked,
/// and no option imports such a file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CheckedMark {
    Flag(bool),
    Mark(serde_json::Value),
}

impl Default for CheckedMark {
    fn default() -> Self {
        Self::Flag(false)
    }
}

/// The [`CheckedMark::Mark`] of an image marked as failed.
const FAILED: &str = "failed";

/// An X-AnyLabeling file (unknown keys are ignored on import).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct XFile {
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub flags: serde_json::Map<String, serde_json::Value>,
    #[serde(default)]
    pub shapes: Vec<XShape>,
    pub image_path: String,
    #[serde(default)]
    pub image_data: Option<String>,
    #[serde(default)]
    pub image_height: Option<i64>,
    #[serde(default)]
    pub image_width: Option<i64>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub checked: CheckedMark,
}

/// Where JSON does not parse. The message of `e` itself can quote a value of the file.
fn place_of(e: &serde_json::Error) -> String {
    format!("line {}, column {}", e.line(), e.column())
}

fn round2(x: f32) -> f64 {
    (f64::from(x) * 100.0).round() / 100.0
}

/// The X-AnyLabeling file of a frame saved as `name` (`w` x `h`): one rectangle per box of
/// `boxes` (the caller picks training boxes), `checked` as given.
pub fn to_xany<'a>(
    name: &str,
    w: u32,
    h: u32,
    boxes: impl IntoIterator<Item = &'a LabelBox>,
    checked: bool,
) -> XFile {
    let shapes = boxes
        .into_iter()
        .map(|b| {
            let [x0, y0, x1, y1] = b.bbox.map(round2);
            XShape {
                label: b.label.clone(),
                score: b
                    .score
                    .map(|s| (f64::from(s) * 10_000.0).round() / 10_000.0),
                points: vec![vec![x0, y0], vec![x1, y0], vec![x1, y1], vec![x0, y1]],
                group_id: None,
                description: Some(String::new()),
                difficult: b.difficult,
                shape_type: "rectangle".into(),
                flags: Some(serde_json::Map::new()),
                attributes: serde_json::Map::new(),
                kie_linking: Vec::new(),
            }
        })
        .collect();
    XFile {
        version: Some(XANY_VERSION.into()),
        flags: serde_json::Map::new(),
        shapes,
        image_path: name.to_string(),
        image_data: None,
        image_height: Some(i64::from(h)),
        image_width: Some(i64::from(w)),
        description: Some(String::new()),
        checked: CheckedMark::Flag(checked),
    }
}

/// An imported rectangle: label, `[x0, y0, x1, y1]`, score, unsure (`difficult`).
pub type Rect = (String, [f32; 4], Option<f32>, bool);

/// The rectangles of `x`: `rectangle` (2 or 4 points), `polygon` and `rotation` shapes (their
/// bounding box). Other shape types (points, lines, circles) are skipped with a warning.
#[allow(
    clippy::cast_possible_truncation,
    reason = "pixel coordinates of camera frames fit f32"
)]
pub fn rects(x: &XFile) -> (Vec<Rect>, Vec<String>) {
    let mut out = Vec::new();
    let mut warnings = Vec::new();
    for (i, s) in x.shapes.iter().enumerate() {
        let pts: Vec<(f64, f64)> = s
            .points
            .iter()
            .filter_map(|p| match p.as_slice() {
                [a, b, ..] if a.is_finite() && b.is_finite() => Some((*a, *b)),
                _ => None,
            })
            .collect();
        let need = match s.shape_type.as_str() {
            "rectangle" => 2,
            "polygon" | "rotation" => 3,
            other => {
                warnings.push(format!(
                    "shape {} ({}): a '{other}' shape is not a box; skipped",
                    i + 1,
                    s.label
                ));
                continue;
            }
        };
        if pts.len() < need || pts.len() != s.points.len() {
            warnings.push(format!(
                "shape {} ({}): {} point(s), not a valid {}; skipped",
                i + 1,
                s.label,
                s.points.len(),
                s.shape_type
            ));
            continue;
        }
        let fold = |f: fn(f64, f64) -> f64, init: f64, sel: fn(&(f64, f64)) -> f64| {
            pts.iter().map(sel).fold(init, f)
        };
        let b = [
            fold(f64::min, f64::INFINITY, |p| p.0) as f32,
            fold(f64::min, f64::INFINITY, |p| p.1) as f32,
            fold(f64::max, f64::NEG_INFINITY, |p| p.0) as f32,
            fold(f64::max, f64::NEG_INFINITY, |p| p.1) as f32,
        ];
        let score = s
            .score
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
            .map(|v| v as f32);
        out.push((s.label.trim().to_string(), b, score, s.difficult));
    }
    (out, warnings)
}

/// For each of `rects`, the box of `boxes` it is (its index): IoU >= [`IMPORT_MATCH_IOU`], one of the
/// same label preferred, then one not rejected, then the highest IoU; each box taken once.
fn matches(boxes: &[LabelBox], rects: &[Rect]) -> Vec<Option<usize>> {
    let mut taken = BTreeSet::new();
    rects
        .iter()
        .map(|(label, bbox, ..)| {
            let best = boxes
                .iter()
                .enumerate()
                .filter(|(i, _)| !taken.contains(i))
                .map(|(i, b)| {
                    let preferred = (b.label == *label, b.state != BoxState::Rejected);
                    (i, preferred, iou(&b.bbox, bbox))
                })
                .filter(|(_, _, v)| *v >= IMPORT_MATCH_IOU)
                .max_by(|a, b| a.1.cmp(&b.1).then(a.2.total_cmp(&b.2)))
                .map(|(i, _, _)| i);
            taken.extend(best);
            best
        })
        .collect()
}

/// Whether one of `rects` would bring back a box rejected on the frame `saved`, which is not
/// reviewed. Such a reject (by score, by class, of a stacked duplicate) is not in the labels'
/// fingerprint ([`record`]), since an auto-label run rejects so too. A dismissal is no decision.
fn brings_back_a_reject(saved: Option<&LabelFile>, rects: &[Rect]) -> bool {
    let Some(f) = saved.filter(|f| f.status != Status::Reviewed) else {
        return false;
    };
    let taken = matches(&f.boxes, rects);
    rects.iter().zip(taken).any(|((label, ..), i)| {
        i.and_then(|i| f.boxes.get(i)).is_some_and(|b| {
            b.state == BoxState::Rejected && !b.is_dismissed() && b.label == *label
        })
    })
}

/// `base` (the frame's saved labels, else its pre-fill) with the imported rectangles as the
/// complete set of training boxes, reviewed:
///
/// - a rectangle matching a box of `base` ([`matches`]) takes that box's place: its coordinates and
///   label (the old label kept in `model_label`), accepted (added for a human box);
/// - any other rectangle is a new human box (`added`);
/// - every box of `base` no rectangle matched is rejected (a model or auto box: hard-negative
///   evidence) or dropped (a human box);
/// - `empty_confirmed` = no rectangle;
/// - what the jobs and the page keep on the frame (`overlaps_checked`, the overlap and refine
///   suggestions, `review_pick`, the `auto_run` marker) carried over from `base`.
pub fn apply_import(base: LabelFile, rects: &[Rect]) -> LabelFile {
    let mut boxes = base.boxes;
    let mut matched = vec![false; boxes.len()];
    let mut added = Vec::new();
    for ((label, bbox, score, difficult), best) in rects.iter().zip(matches(&boxes, rects)) {
        match best.and_then(|i| Some((i, boxes.get_mut(i)?))) {
            Some((i, b)) => {
                if let Some(m) = matched.get_mut(i) {
                    *m = true;
                }
                if b.label != *label {
                    if b.model_label.is_none() {
                        b.model_label = Some(b.label.clone());
                    }
                    b.label = label.clone();
                }
                b.bbox = *bbox;
                b.difficult = *difficult;
                b.state = if b.source == Source::Human {
                    BoxState::Added
                } else {
                    BoxState::Accepted
                };
            }
            None => added.push(LabelBox {
                label: label.clone(),
                bbox: *bbox,
                source: Source::Human,
                score: *score,
                state: BoxState::Added,
                origin: None,
                reason: None,
                model_label: None,
                orig_bbox: None,
                difficult: *difficult,
                reject_reason: None,
                auto: Default::default(),
            }),
        }
    }
    let mut out: Vec<LabelBox> = boxes
        .into_iter()
        .zip(matched)
        .filter_map(|(mut b, m)| {
            if m {
                return Some(b);
            }
            if b.source == Source::Human {
                return None;
            }
            b.state = BoxState::Rejected;
            Some(b)
        })
        .collect();
    out.extend(added);
    LabelFile {
        status: Status::Reviewed,
        empty_confirmed: rects.is_empty(),
        boxes: out,
        overlaps_checked: base.overlaps_checked,
        overlap_suggestions: base.overlap_suggestions,
        refine: base.refine,
        review_pick: base.review_pick,
        // QA-053: the last auto-label run's marker stays, so a skip-done run still skips it.
        auto_run: base.auto_run,
        ..LabelFile::default()
    }
}

/// Why a frame was not imported ([`Clash`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ClashWhy {
    /// Its labels are not those of the export (or of the last import): changed in Review, or by a
    /// run that sent the frame back to review.
    ChangedSinceExport,
    /// [`ImportRequest::anyway`] names it, but its label file is no longer at the revision given.
    ChangedSinceListed,
    /// The folder has no usable record of the frame ([`record`]), so what changed is not known.
    NoRecord,
}

/// A file whose frame differs from it and may hold newer work of Review: left alone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Clash {
    /// The JSON file's name.
    pub file: String,
    /// `<scene>/<camera>/<date>/<stem>.jpg`.
    pub frame: String,
    /// The [`super::revision`] of the frame's label file: with [`Self::file`], what
    /// [`ImportRequest::anyway`] takes.
    pub revision: String,
    pub why: ClashWhy,
}

/// What [`import`] did.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ImportReport {
    /// Frames whose labels were written.
    pub imported: usize,
    /// Files whose frame already is what they say.
    pub same: usize,
    /// Files as they were at the export or the last import, with nothing new for their frames.
    pub untouched: usize,
    /// Files left alone because they are not checked.
    pub unchecked: usize,
    /// Files naming no frame of the dataset.
    pub unmatched: usize,
    /// Files left alone because Review may hold newer work.
    pub clashes: Vec<Clash>,
    /// What concerns the folder as a whole; to be shown before the lists by file.
    pub notes: Vec<String>,
    /// Per-file problems (file: message).
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

/// The frame an X-AnyLabeling file is for: its `imagePath` file name (any folder dropped), else
/// the JSON's own stem, as an exported flat name (`<scene>.<camera>.<date>.<stem>.jpg`).
fn frame_of(x: &XFile, json_name: &str) -> Option<String> {
    let base = x
        .image_path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or_default()
        .to_string();
    parse_flat_name(&base)
        .or_else(|| named_frame(json_name))
        .map(|r| r.jpg())
}

/// The frame the name of a JSON file says it is for (`<flat name>.json`).
fn named_frame(json_name: &str) -> Option<Rel> {
    let stem = json_name.strip_suffix(".json")?;
    parse_flat_name(&format!("{stem}.jpg"))
}

/// What [`import`] works on.
#[derive(Debug, Clone, Copy)]
pub struct ImportRequest<'a> {
    /// The dataset.
    pub dir: &'a Path,
    /// The folder with the X-AnyLabeling files.
    pub src: &'a Path,
    /// The class list; a label outside it is an error for that file.
    pub classes: &'a [String],
    /// Classes left out of the pre-fill of a frame without a label file ([`super::prefill`]).
    pub hidden: &'a [String],
    pub treat_unchecked_as_reviewed: bool,
    /// Import only these files (names in `src`), also where they clash, as long as the frame's
    /// label file still has the revision given ([`Clash::revision`]). None = every file; one that
    /// clashes is listed, not imported.
    pub anyway: Option<&'a BTreeMap<String, String>>,
    /// The time of the import (RFC 3339).
    pub now: &'a str,
}

/// Import the `*.json` files directly in `req.src` into the dataset (see the module doc), each frame
/// under the label write lock ([`super::update`]). A file whose image size differs from the frame's
/// (a resized copy) or whose labels are not in the class list is an error for that file only.
///
/// `progress(done, of)` gets the files looked at so far: once before the first and after each one.
/// `stop` is asked before each file; once it says yes the import ends with an error whose cause is
/// [`super::export::Stopped`] and that says how many files were done. Fails otherwise only when
/// `src` cannot be listed or holds too many files.
pub fn import(
    req: &ImportRequest<'_>,
    progress: &dyn Fn(usize, usize),
    stop: &dyn Fn() -> bool,
) -> Result<ImportReport> {
    let listing = json_files(req.src)?;
    let names: Vec<&String> = listing
        .iter()
        .filter(|n| req.anyway.is_none_or(|a| a.contains_key(*n)))
        .collect();
    let mut im = Importer {
        req,
        listing: &listing,
        used: BTreeMap::new(),
        record: ExportRecord::load(req.src),
        report: ImportReport::default(),
        failed: 0,
        unchecked_empty: 0,
    };
    if let Some(anyway) = req.anyway {
        // Names are only ever looked up in the listing, so none reaches another folder.
        for gone in anyway.keys().filter(|n| !listing.contains(*n)) {
            im.report
                .errors
                .push(format!("{gone}: no such file in the folder"));
        }
    }
    if let Some(why) = im.record.unusable() {
        im.report.notes.push(format!(
            "{RECORD_FILE}, the record of the export in that folder, {why}. Without it, every import \
             asks about each file that differs from Review. To be asked only once, delete that file: \
             the next import then starts a new record."
        ));
    }
    let of = names.len();
    progress(0, of);
    let mut stopped_after = None;
    for (i, name) in names.iter().enumerate() {
        if stop() {
            stopped_after = Some(i);
            break;
        }
        if let Err(e) = im.file(name) {
            im.report.errors.push(format!("{name}: {e:#}"));
        }
        progress(i + 1, of);
    }
    // Also after a stop: the frames done are saved, and the record must know them.
    if let Err(e) = im.record.save(req.src) {
        tracing::warn!("X-AnyLabeling import: the export record was not saved: {e:#}");
        if im.report.imported > 0 {
            im.report.notes.push(format!(
                "the labels are saved, but the record of the export is not ({e:#}): a later import \
                 of this folder may ask about the frames imported now, or not notice that Review \
                 changed them back"
            ));
        }
    }
    let r = im.finish();
    match stopped_after {
        None => Ok(r),
        Some(i) => Err(anyhow::Error::new(super::export::Stopped).context(format!(
            "the import stopped after {i} of {of} files ({} frame(s) imported and saved)",
            r.imported
        ))),
    }
}

/// The names of the `*.json` files directly in `src`, without the export's record; at most
/// [`MAX_IMPORT_FILES`].
fn json_files(src: &Path) -> Result<BTreeSet<String>> {
    let names: BTreeSet<String> = std::fs::read_dir(src)
        .with_context(|| format!("reading {}", src.display()))?
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter_map(|e| e.file_name().to_str().map(str::to_string))
        .filter(|n| n.ends_with(".json") && !n.starts_with('.') && n != RECORD_FILE)
        .collect();
    if names.len() > MAX_IMPORT_FILES {
        bail!(
            "{} holds {} JSON files; at most {MAX_IMPORT_FILES} per import",
            src.display(),
            names.len()
        );
    }
    Ok(names)
}

/// What [`Importer::decide`] made of a file; an [`Entry`] is the frame's new one in the record.
enum Outcome {
    Imported(Entry),
    Same(Entry),
    Untouched,
    Clash(Clash),
}

/// An [`import`] at work.
struct Importer<'a> {
    req: &'a ImportRequest<'a>,
    /// Every JSON file of the folder, also those the request does not name.
    listing: &'a BTreeSet<String>,
    /// The file taken for a frame (its flat name) that has none named after it.
    used: BTreeMap<String, String>,
    record: ExportRecord,
    report: ImportReport,
    /// Unchecked files marked as failed.
    failed: usize,
    /// Unchecked files without a shape that the caller wanted imported.
    unchecked_empty: usize,
}

impl Importer<'_> {
    /// Import the file `name` of the folder.
    fn file(&mut self, name: &str) -> Result<()> {
        let bytes = super::read_capped(&self.req.src.join(name), MAX_IMPORT_FILE_BYTES)?;
        let x = match serde_json::from_slice::<XFile>(&bytes) {
            Ok(x) => x,
            Err(e) if self.req.anyway.is_some() || named_frame(name).is_some() => {
                bail!("not a whole X-AnyLabeling file ({})", place_of(&e));
            }
            // Not an X-AnyLabeling file (export.json, a classes file, ...).
            Err(_) => return Ok(()),
        };
        let Some(frame) = frame_of(&x, name).and_then(|rel| Frame::resolve(self.req.dir, &rel))
        else {
            self.report.unmatched += 1;
            return Ok(());
        };
        let flat = flat_name(&frame.rel);
        let own = format!("{}.json", flat.trim_end_matches(".jpg"));
        if name != own && self.listing.contains(&own) {
            bail!(
                "a second file for {}; {own} is the frame's file",
                frame.rel.jpg()
            );
        }
        let checked = match &x.checked {
            CheckedMark::Flag(c) => *c,
            CheckedMark::Mark(m) => {
                self.report.unchecked += 1;
                if m == FAILED {
                    self.failed += 1;
                } else {
                    let m: String = m.to_string().chars().take(40).collect();
                    self.report.warnings.push(format!(
                        "{name}: `checked` is {m}, neither true nor false; left alone as unchecked"
                    ));
                }
                return Ok(());
            }
        };
        if !(checked || self.req.treat_unchecked_as_reviewed) {
            self.report.unchecked += 1;
            return Ok(());
        }
        let rec = frame.record()?;
        if let (Some(iw), Some(ih)) = (x.image_width, x.image_height)
            && iw > 0
            && ih > 0
            && (iw != i64::from(rec.width) || ih != i64::from(rec.height))
        {
            bail!(
                "the image is {iw}x{ih} but the frame is {}x{}; label the original frame",
                rec.width,
                rec.height
            );
        }
        let (rects, warnings) = rects(&x);
        self.report
            .warnings
            .extend(warnings.into_iter().map(|w| format!("{name}: {w}")));
        // No rectangle means "confirmed empty" only from a reviewer: an unchecked file with
        // none is a frame nobody looked at (its boxes may all have been flagged, and those
        // stay out of the export).
        if rects.is_empty() && !checked {
            self.report.unchecked += 1;
            self.unchecked_empty += 1;
            return Ok(());
        }
        if let Some(first) = self.used.get(&flat) {
            bail!("a second file for {}; {first} is used", frame.rel.jpg());
        }
        self.used.insert(flat.clone(), name.to_string());
        let mut outcome = None;
        super::update(&frame.labels, |saved| {
            let (o, write) = self.decide(name, &frame, saved, &rec, (&rects, checked))?;
            outcome = Some(o);
            Ok(write)
        })?;
        match outcome {
            Some(Outcome::Imported(e)) => {
                self.report.imported += 1;
                self.record.set(flat, e);
            }
            Some(Outcome::Same(e)) => {
                self.report.same += 1;
                self.record.set(flat, e);
            }
            Some(Outcome::Untouched) => self.report.untouched += 1,
            Some(Outcome::Clash(c)) => self.report.clashes.push(c),
            None => {}
        }
        Ok(())
    }

    /// The module doc's rules for the file `name` (its `rects`, `checked` or not) of `frame`, whose
    /// label file is `saved`: the outcome and the label file to write. Called under the label write
    /// lock, so nothing changes between the check and the write.
    fn decide(
        &self,
        name: &str,
        frame: &Frame,
        saved: Option<LabelFile>,
        rec: &Record,
        (rects, checked): (&[Rect], bool),
    ) -> Result<(Outcome, Option<LabelFile>)> {
        let ImportRequest {
            classes,
            hidden,
            anyway,
            now,
            ..
        } = *self.req;
        let entry = self.record.get(&flat_name(&frame.rel));
        let current = Entry::of(saved.as_ref(), rects, checked)?;
        let base = saved
            .clone()
            .unwrap_or_else(|| super::prefill(rec, classes, hidden));
        let new = normalize(
            apply_import(base, rects),
            classes,
            rec.width,
            rec.height,
            now,
        );
        if let (Some(saved), Ok(new)) = (&saved, &new)
            && same_result(saved, new)
        {
            return Ok((Outcome::Same(current), None));
        }
        let same_labels = entry.is_some_and(|e| e.same_labels(&current))
            && !brings_back_a_reject(saved.as_ref(), rects);
        // Without a label file there is no work of Review to keep, and the file may restore it.
        if saved.is_some()
            && entry.is_some_and(|e| e.same_shapes(&current) && (e.reviewed() || !same_labels))
        {
            return Ok((Outcome::Untouched, None));
        }
        // Only now: a file nobody touched is no error when its class went since the export.
        let new = new?;
        let revision = super::revision(&frame.labels)?;
        let listed_at = anyway.and_then(|a| a.get(name));
        let go = match listed_at {
            Some(at) => *at == revision,
            None => same_labels,
        };
        if !go {
            let clash = Clash {
                file: name.to_string(),
                frame: frame.rel.jpg(),
                revision,
                why: match (listed_at, entry) {
                    (Some(_), _) => ClashWhy::ChangedSinceListed,
                    (None, Some(_)) => ClashWhy::ChangedSinceExport,
                    (None, None) => ClashWhy::NoRecord,
                },
            };
            return Ok((Outcome::Clash(clash), None));
        }
        let entry = Entry::of(Some(&new), rects, checked)?;
        Ok((Outcome::Imported(entry), Some(new)))
    }

    /// The report, with the notes that count files.
    fn finish(self) -> ImportReport {
        let mut r = self.report;
        if self.failed > 0 {
            r.notes.push(format!(
                "{} file(s) marked as failed in X-AnyLabeling left alone",
                self.failed
            ));
        }
        if self.unchecked_empty > 0 {
            r.notes.push(format!(
                "{} unchecked file(s) with no boxes left alone: nobody confirmed those frames are \
                 empty. Review them on the Review tab, or mark the files checked in X-AnyLabeling.",
                self.unchecked_empty
            ));
        }
        r
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod round_trip;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::super::{Origin, prefill};
    use super::*;

    fn model_box(label: &str, b: [f32; 4], state: BoxState) -> LabelBox {
        LabelBox {
            label: label.into(),
            bbox: b,
            source: Source::Model,
            score: Some(0.8),
            state,
            origin: Some(Origin::Prediction),
            reason: None,
            model_label: None,
            orig_bbox: None,
            difficult: false,
            reject_reason: None,
            auto: Default::default(),
        }
    }

    /// The label decides first, then that the box is not rejected, then the IoU.
    #[test]
    fn a_shape_matches_its_label_before_a_live_box_before_the_closest() {
        let at = [10.0, 10.0, 110.0, 110.0];
        let near = [11.0, 10.0, 111.0, 110.0];
        let boxes = [
            model_box("raccoon", at, BoxState::Accepted),
            model_box("person", at, BoxState::Rejected),
        ];
        let shape = |label: &str| (label.to_string(), at, None, false);
        assert_eq!(matches(&boxes, &[shape("person")]), [Some(1)]);
        assert_eq!(matches(&boxes, &[shape("dog")]), [Some(0)]);
        let boxes = [
            model_box("person", near, BoxState::Accepted),
            model_box("person", at, BoxState::Rejected),
        ];
        let twice = [shape("person"), shape("person"), shape("person")];
        assert_eq!(matches(&boxes, &twice), [Some(0), Some(1), None]);
    }

    #[test]
    fn export_writes_four_corner_rectangles() {
        let b = model_box("person", [10.0, 20.0, 30.5, 40.25], BoxState::Accepted);
        let x = to_xany("ir.cam.2026-10-22.s.jpg", 640, 480, [&b], true);
        let v = serde_json::to_value(&x).unwrap();
        assert_eq!(v["imagePath"], "ir.cam.2026-10-22.s.jpg");
        assert_eq!(v["imageWidth"], 640);
        assert_eq!(v["imageHeight"], 480);
        assert_eq!(v["imageData"], serde_json::Value::Null);
        assert_eq!(v["checked"], true);
        let s = &v["shapes"][0];
        assert_eq!(s["shape_type"], "rectangle");
        assert_eq!(
            s["points"],
            serde_json::json!([[10.0, 20.0], [30.5, 20.0], [30.5, 40.25], [10.0, 40.25]])
        );
        assert_eq!(s["score"], 0.8);
        assert_eq!(s["kie_linking"], serde_json::json!([]));
    }

    #[test]
    fn reads_two_point_rectangles_polygons_and_skips_others() {
        let x: XFile = serde_json::from_str(
            r#"{"version": "2.4.0", "flags": {}, "imagePath": "a.jpg", "imageData": null,
                "imageHeight": 480, "imageWidth": 640, "extra": 1,
                "shapes": [
                  {"label": "dog", "points": [[50, 60], [10, 20]], "shape_type": "rectangle"},
                  {"label": "cat", "points": [[1, 1], [9, 2], [5, 8]], "shape_type": "polygon", "score": 0.4, "difficult": true},
                  {"label": "p", "points": [[1, 1]], "shape_type": "point"},
                  {"label": "bad", "points": [[1, 1]], "shape_type": "rectangle"}
                ]}"#,
        )
        .unwrap();
        let (r, w) = rects(&x);
        assert_eq!(r[0], ("dog".into(), [10.0, 20.0, 50.0, 60.0], None, false));
        assert_eq!(r[1], ("cat".into(), [1.0, 1.0, 9.0, 8.0], Some(0.4), true));
        assert_eq!(r.len(), 2);
        assert_eq!(w.len(), 2, "{w:?}");
        assert_eq!(x.checked, CheckedMark::Flag(false));
    }

    /// QA-053: an import keeps the last auto-label run's marker, through the save's checks too,
    /// so a skip-done run does not label the corrected frame again.
    #[test]
    fn apply_import_keeps_the_auto_run_marker() {
        let base = LabelFile {
            boxes: vec![model_box(
                "person",
                [10.0, 10.0, 50.0, 90.0],
                BoxState::Pending,
            )],
            auto_run: Some(super::super::AutoRun {
                at: "2026-10-22T00:00:00Z".into(),
                labeler: "mm-gdino-tiny + rfdetr-large".into(),
                classes: vec!["person".into()],
            }),
            ..LabelFile::default()
        };
        let rects = [("person".to_string(), [11.0, 10.0, 50.0, 90.0], None, false)];
        let merged = apply_import(base.clone(), &rects);
        assert_eq!(merged.auto_run, base.auto_run);
        let classes = vec!["person".to_string()];
        let saved = normalize(merged, &classes, 640, 480, "2026-10-23T00:00:00Z").unwrap();
        assert_eq!(saved.auto_run, base.auto_run);
    }

    #[test]
    fn import_replaces_training_boxes_and_keeps_evidence() {
        let base = LabelFile {
            boxes: vec![
                model_box("person", [10.0, 10.0, 50.0, 90.0], BoxState::Pending),
                model_box("dog", [100.0, 100.0, 150.0, 140.0], BoxState::Accepted),
                LabelBox {
                    source: Source::Human,
                    ..model_box("cat", [300.0, 300.0, 340.0, 340.0], BoxState::Added)
                },
            ],
            ..LabelFile::default()
        };
        let rects = vec![
            // The person, moved a little and relabeled.
            ("raccoon".to_string(), [10.0, 10.0, 50.0, 88.0], None, false),
            // New.
            ("deer".to_string(), [400.0, 10.0, 500.0, 100.0], None, false),
        ];
        let f = apply_import(base.clone(), &rects);
        assert_eq!(f.status, Status::Reviewed);
        assert!(!f.empty_confirmed);
        let got: Vec<(&str, BoxState, Source)> = f
            .boxes
            .iter()
            .map(|b| (b.label.as_str(), b.state, b.source))
            .collect();
        assert_eq!(
            got,
            [
                ("raccoon", BoxState::Accepted, Source::Model),
                ("dog", BoxState::Rejected, Source::Model),
                ("deer", BoxState::Added, Source::Human),
            ]
        );
        assert_eq!(f.boxes[0].model_label.as_deref(), Some("person"));
        assert_eq!(f.boxes[0].bbox, [10.0, 10.0, 50.0, 88.0]);
        let mut checked = base.clone();
        checked.overlaps_checked = true;
        assert!(
            apply_import(checked, &rects).overlaps_checked,
            "the reviewer's look survives the rebuild"
        );
        let mut picked = base.clone();
        picked.review_pick = Some(super::super::ReviewPick::Random);
        assert_eq!(
            apply_import(picked, &rects).review_pick,
            Some(super::super::ReviewPick::Random),
            "how the frame was chosen survives the rebuild"
        );
        let empty = apply_import(base, &[]);
        assert!(empty.empty_confirmed);
        assert_eq!(empty.training().count(), 0);
        assert_eq!(empty.rejected().count(), 2);
    }

    #[test]
    fn round_trip_through_the_files() {
        let mut rec = super::super::super::record::empty_record();
        rec.width = 640;
        rec.height = 480;
        rec.predictions = vec![super::super::super::record::Det {
            label: "person".into(),
            score: 0.81,
            bbox: [10.0, 10.0, 50.0, 90.0],
        }];
        let classes = super::super::super::config::default_classes();
        let mut reviewed = prefill(&rec, &classes, &[]);
        reviewed.status = Status::Reviewed;
        reviewed.boxes.push(LabelBox {
            label: "dog".into(),
            bbox: [100.5, 100.25, 150.0, 140.0],
            source: Source::Human,
            score: None,
            state: BoxState::Added,
            origin: None,
            reason: None,
            model_label: None,
            orig_bbox: None,
            difficult: false,
            reject_reason: None,
            auto: Default::default(),
        });
        let reviewed = normalize(reviewed, &classes, 640, 480, "t").unwrap();
        let x = to_xany("n.jpg", 640, 480, reviewed.training(), true);
        let text = serde_json::to_string_pretty(&x).unwrap();
        let back: XFile = serde_json::from_str(&text).unwrap();
        assert_eq!(back, x);
        let (r, w) = rects(&back);
        assert!(w.is_empty());
        let again = normalize(apply_import(reviewed.clone(), &r), &classes, 640, 480, "t").unwrap();
        assert_eq!(again, reviewed, "an unchanged round trip changes nothing");
    }

    #[test]
    fn unsure_round_trips_through_the_files() {
        let unsure = LabelBox {
            difficult: true,
            ..model_box("person", [10.0, 10.0, 50.0, 90.0], BoxState::Accepted)
        };
        let sure = model_box("dog", [100.0, 100.0, 150.0, 140.0], BoxState::Accepted);
        let x = to_xany("n.jpg", 640, 480, [&unsure, &sure], true);
        let v = serde_json::to_value(&x).unwrap();
        assert_eq!(v["shapes"][0]["difficult"], true);
        assert_eq!(v["shapes"][1]["difficult"], false);
        let (r, _) = rects(&x);
        // Marked unsure in X-AnyLabeling: the matched box and a new one take the flag.
        let mut flipped = r.clone();
        flipped[0].3 = false;
        flipped[1].3 = true;
        flipped.push(("cat".into(), [300.0, 300.0, 340.0, 340.0], None, true));
        let base = LabelFile {
            boxes: vec![unsure, sure],
            ..LabelFile::default()
        };
        let f = apply_import(base, &flipped);
        let got: Vec<(&str, bool)> = f
            .boxes
            .iter()
            .map(|b| (b.label.as_str(), b.difficult))
            .collect();
        assert_eq!(got, [("person", false), ("dog", true), ("cat", true)]);
    }

    #[test]
    fn import_keeps_a_dismissed_box_out_of_the_negatives_until_a_rectangle_claims_it() {
        let d = LabelBox {
            reason: Some(super::super::bulk::DISMISSED_REASON.into()),
            ..model_box("dog", [100.0, 100.0, 150.0, 140.0], BoxState::Rejected)
        };
        let base = LabelFile {
            boxes: vec![d],
            ..LabelFile::default()
        };
        // No rectangle on it: still dismissed, no negative.
        let f = apply_import(base.clone(), &[]);
        assert!(f.boxes[0].is_dismissed());
        assert_eq!(f.hard_negatives().count(), 0);
        // A rectangle on it: a label, the reason gone once normalized.
        let rects = vec![("dog".to_string(), [100.0, 100.0, 150.0, 140.0], None, false)];
        let f = normalize(
            apply_import(base, &rects),
            &crate::collect::config::default_classes(),
            640,
            480,
            "t",
        )
        .unwrap();
        assert_eq!(
            (f.boxes[0].state, f.boxes[0].reason.as_deref()),
            (BoxState::Accepted, None)
        );
    }
}
