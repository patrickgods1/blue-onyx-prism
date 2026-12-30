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
//! A model or auto box the file does not hold was rejected there, unless the file never showed it: such a
//! box is left out of the labels, no rejection ([`leave_out_unseen`]). An unchecked file does not import
//! where that would lose a box nobody decided on, unless the frame was reviewed.
//!
//! A frame has one file: `<flat name>.json`, else the first that names it. Any other is an error.
//!
//! Each frame is its own label write, so the frames done before a stop
//! ([`super::export::Stopped`]: the service is stopping) are saved and whole, and an import of the
//! same folder again leaves them as they are.

pub mod record;

use super::bulk::first_names;
use super::export::{flat_name, parse_flat_name};
use super::model::MIN_BOX_PX;
use super::normalize::is_model_sliver;
use super::repeats::same_object;
use super::spots::PARKED_REASON;
use super::{
    BoxState, Frame, LabelBox, LabelFile, MATCH_IOU, Source, Status, covers, iou, normalize,
    resolve_pending, stacks,
};
use crate::collect::layout::Rel;
use crate::collect::record::Record;
use anyhow::{Context, Result, anyhow, bail};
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

/// Whether nobody decided on `b`: it is pending, or a run accepted it at a parked spot.
fn awaits_decision(b: &LabelBox) -> bool {
    b.state == BoxState::Pending
        || (b.state == BoxState::Accepted && b.reason.as_deref() == Some(PARKED_REASON))
}

/// Whether one of `rects` is a box of the object of `b` ([`same_object`], [`covers`]), so that `b` was
/// adjusted there or is a second box on it. [`covers`] and not the tighter stack rule of the Review
/// tab: a box drawn anew over a loose one still says that the object is real.
fn is_covered(b: &LabelBox, rects: &[Rect]) -> bool {
    rects
        .iter()
        .any(|(label, bbox, ..)| same_object(label, &b.label) && covers(bbox, &b.bbox))
}

/// The boxes of `boxes` (their indices) that a drawn rectangle of `rects` speaks for, one that is no
/// box by `matches` ([`matches`]). It belongs to the box it overlaps best (the highest IoU, the first of
/// equals) of all, whatever their state, class or match, and speaks for that one if it is the same
/// object ([`same_object`]) at an IoU of [`MATCH_IOU`] or more. No box is left out of the choice: the
/// rectangle would fall to the next one, which may be a second object nobody saw. [`covers`] is too
/// loose here for the same reason: a large rectangle covers a small object far behind it.
fn spoken_for(boxes: &[LabelBox], rects: &[Rect], matches: &[Option<usize>]) -> BTreeSet<usize> {
    let drawn = rects.iter().zip(matches).filter(|(_, m)| m.is_none());
    drawn
        .filter_map(|(r, _)| {
            boxes
                .iter()
                .enumerate()
                .rev() // `max_by` takes the last of equals
                .max_by(|(_, a), (_, b)| iou(&a.bbox, &r.1).total_cmp(&iou(&b.bbox, &r.1)))
                .filter(|(_, b)| same_object(&r.0, &b.label) && iou(&b.bbox, &r.1) >= MATCH_IOU)
                .map(|(i, _)| i)
        })
        .collect()
}

/// Take out of `base` the boxes that no rectangle is and that the file did not show by its entry in
/// the record, `exported`: found by a run, accepted or drawn in Review after the export, or left out of
/// the export for a decision. [`apply_import`] would make a model or auto box among them a rejection by
/// a person who never saw it, and so a hard negative. When the record does not say what the file
/// showed, those nobody decided on are taken out.
///
/// A box that a drawn rectangle speaks for ([`spoken_for`]) stays: a person labelled that object, so
/// [`apply_import`] makes it a duplicate, or drops it for the rectangle when a person drew it too. Any
/// other may be an object nobody saw. So a box is left out once too often when something else fits the
/// rectangle on its object better.
///
/// They are not kept as dismissed ([`super::bulk::is_dismissal`]): each of those marks names a rule that
/// set the box aside, which none did here. Returns those that a save would have made labels, so
/// without the model's hints.
fn leave_out_unseen(
    base: &mut LabelFile,
    rects: &[Rect],
    exported: Option<&Entry>,
) -> Result<Vec<LabelBox>> {
    let matches = matches(&base.boxes, rects);
    let spoken_for = spoken_for(&base.boxes, rects, &matches);
    let mut left_out = Vec::new();
    let mut kept = Vec::with_capacity(base.boxes.len());
    for (i, b) in std::mem::take(&mut base.boxes).into_iter().enumerate() {
        let settled = matches.contains(&Some(i)) || b.state == BoxState::Rejected;
        let shown = exported.map_or(Ok(None), |e| e.showed(&b))?;
        let seen = shown.unwrap_or_else(|| !awaits_decision(&b));
        if settled || seen || spoken_for.contains(&i) {
            kept.push(b);
        } else if resolve_pending(&b) != BoxState::Rejected {
            left_out.push(b);
        }
    }
    base.boxes = kept;
    Ok(left_out)
}

/// `base` (the frame's saved labels, else its pre-fill) with the imported rectangles as the
/// complete set of training boxes, reviewed:
///
/// - a rectangle matching a box of `base` ([`matches`]) takes that box's place: its coordinates and
///   label (the old label kept in `model_label`), accepted (added for a human box);
/// - any other rectangle is a new human box (`added`);
/// - every box of `base` no rectangle matched is dropped (a human box) or rejected (a model or auto
///   box: hard-negative evidence, unless a rectangle covers it ([`is_covered`]): then the object is
///   real and the box a duplicate, [`stacks::mark`]);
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
            if b.state != BoxState::Rejected {
                b.state = BoxState::Rejected;
                if is_covered(&b, rects) {
                    stacks::mark(&mut b);
                }
            }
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
    /// Classes left out of the pre-fill of a frame without a label file ([`super::prefill()`]).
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
        unseen_on: Vec::new(),
        left_out: 0,
        left_out_on: Vec::new(),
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
    /// With the number of boxes left out ([`leave_out_unseen`]).
    Imported(Entry, usize),
    Same(Entry),
    Untouched,
    /// An unchecked file: an import would leave out boxes nobody decided on.
    Unseen,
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
    /// The frames of unchecked files left alone for a box nobody decided on.
    unseen_on: Vec<String>,
    /// Boxes left out of the labels ([`leave_out_unseen`]), and the frames they were on.
    left_out: usize,
    left_out_on: Vec<String>,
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
            Some(Outcome::Imported(e, left_out)) => {
                self.report.imported += 1;
                if left_out > 0 {
                    let frame = frame.rel.jpg();
                    // No class and no place: the diagnostics zip takes the log and holds no labels.
                    tracing::warn!(
                        "X-AnyLabeling import: {frame}: {left_out} box(es) left out, not known to \
                         have been in the file"
                    );
                    self.left_out += left_out;
                    self.left_out_on.push(frame);
                }
                self.record.set(flat, e);
            }
            Some(Outcome::Same(e)) => {
                self.report.same += 1;
                self.record.set(flat, e);
            }
            Some(Outcome::Untouched) => self.report.untouched += 1,
            Some(Outcome::Unseen) => {
                self.report.unchecked += 1;
                self.unseen_on.push(frame.rel.jpg());
            }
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
        let mut base = saved
            .clone()
            .unwrap_or_else(|| super::prefill(rec, classes, hidden));
        let left_out = leave_out_unseen(&mut base, rects, entry)?;
        let (w, h) = (rec.width, rec.height);
        let imported = apply_import(base, rects);
        // A save leaves a model's sliver out. One the file holds as a label is told instead: left out
        // without a word, a file with nothing else would make the frame an example of nothing there.
        let sliver = imported
            .boxes
            .iter()
            .find(|b| b.state == BoxState::Accepted && is_model_sliver(b, w, h));
        let new = match sliver {
            Some(b) => Err(anyhow!(
                "a {} box is smaller than {MIN_BOX_PX} px inside the {w}x{h} frame; make it larger or \
                 delete it in X-AnyLabeling",
                b.label
            )),
            None => normalize(imported, classes, w, h, now),
        };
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
        let reviewed = saved.as_ref().is_some_and(|f| f.status == Status::Reviewed);
        if !checked && !reviewed && left_out.iter().any(awaits_decision) {
            return Ok((Outcome::Unseen, None));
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
        Ok((Outcome::Imported(entry, left_out.len()), Some(new)))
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
        if !self.unseen_on.is_empty() {
            r.notes.push(format!(
                "{} unchecked file(s) left alone: their frames have boxes nobody decided on that the \
                 files are not known to have shown. Review the frames on the Review tab, or mark the \
                 files checked in X-AnyLabeling: {}.",
                self.unseen_on.len(),
                first_names(&self.unseen_on)
            ));
        }
        if self.left_out > 0 {
            r.notes.push(format!(
                "{} box(es) that a save in Review would have made labels were left out on {} \
                 frame(s), not counted as rejected, because the files are not known to have shown \
                 them: they were found, accepted or drawn after the export, they waited for a decision, or \
                 the folder has no record of what its files showed (an export of an older version). \
                 The log names each of these frames. Look at them in Review if they may lack a label: {}.",
                self.left_out,
                self.left_out_on.len(),
                first_names(&self.left_out_on)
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
mod tests;
