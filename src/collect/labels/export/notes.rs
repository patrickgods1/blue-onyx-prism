//! What an export says about its frames beyond their boxes, in files at its root that a training run
//! reads.
//!
//! Ignore regions ([`LabelBox::is_ignore`](crate::collect::labels::LabelBox::is_ignore): unsure boxes,
//! boxes rejected as too small) are real
//! objects not to train on. They stay out of the YOLO labels, so `ignore.json` ([`IgnoreFile`],
//! at the export's root) names them per image: a training run knows the object is there (it
//! trains the frame with the object as background, or leaves the frame out:
//! `training::dataset::IgnoreMode`; validation never holds such a frame). They are `ignore` in
//! the benchmark set.
//!
//! Frames whose only boxes a labelers run accepted at parked spots ([`ExportFrame::parked_spots`])
//! are listed in `ignore.json` too (`parked`): identical crops can dominate training, so a training
//! run caps them per spot. They train normally otherwise.
//!
//! `frames.json` ([`FrameNotes`], at the export's root, every format): the frames a reviewer
//! confirmed empty, the frames accepted in bulk and the Review queue's random picks
//! ([`ReviewPick::Random`]), so a training run knows them whichever formats were ticked (it scores
//! the held-out random picks apart, `heldout:random`). The benchmark manifest tags a random pick
//! `random`. `hard_negatives.json` lists the rejected boxes.

use super::formats::{Dirs, yolo_numbers};
use super::{ExportFrame, ExportReport, ExportRequest, json_bytes, write_file};
use crate::collect::labels::{LabelFile, ReviewPick, SizeFloor};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// File at the root of an export: the ignore regions of its images. A missing file means none
/// (exports of older versions).
pub const IGNORE_FILE: &str = "ignore.json";
/// Version [`ignore_file`] writes.
pub const IGNORE_VERSION: u32 = 1;

/// One ignore region, in the numbers of a YOLO label line (normalised to the image, center and
/// size, 6 decimals), so a reader treats it like the frame's boxes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IgnoreBox {
    pub label: String,
    pub cx: f64,
    pub cy: f64,
    pub w: f64,
    pub h: f64,
    /// A training box the export's size floor made an ignore region ([`ExportFrame::under_floor`]),
    /// not one a reviewer marked. Written only when true; older builds ignore the key and read the
    /// region like any other.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub size_floor: bool,
}

/// [`IGNORE_FILE`]: image file name (the [`super::flat_name`] of `images/<split>/`) -> its ignore regions.
/// Images without any are not listed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IgnoreFile {
    pub version: u32,
    pub images: BTreeMap<String, Vec<IgnoreBox>>,
    /// Image file name -> the spots of a frame with nothing but parked-spot boxes
    /// ([`ExportFrame::parked_spots`]). These are no ignore regions: the frames train, up to a cap
    /// per spot. Absent in exports of older versions, and older builds skip it.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parked: BTreeMap<String, Vec<String>>,
    /// The size floor the export applied ([`super::ExportRequest::size_floor`]); absent when off (and in
    /// exports of older versions, which older builds read the same).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_floor: Option<SizeFloor>,
}

/// File at the root of an export: what a training run needs to know about its frames beyond their
/// boxes. A missing file means not known (exports of older versions).
pub const FRAMES_FILE: &str = "frames.json";
/// File at the root of an export: its rejected boxes ([`LabelFile::hard_negatives`]).
pub const HARD_NEGATIVES_FILE: &str = "hard_negatives.json";
/// Version [`frame_notes`] writes.
pub const FRAMES_VERSION: u32 = 1;

/// [`FRAMES_FILE`]: image file names ([`super::flat_name`]), sorted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameNotes {
    pub version: u32,
    /// Confirmed empty by a reviewer.
    #[serde(default)]
    pub empty_confirmed: Vec<String>,
    /// Accepted in bulk: nobody looked at the frame on its own.
    #[serde(default)]
    pub bulk_accepted: Vec<String>,
    /// Served by the Review queue as a random pick ([`ReviewPick::Random`]): chosen whatever it
    /// shows. Added within version 1: older builds ignore it, older files have none.
    #[serde(default)]
    pub random_pick: Vec<String>,
}

/// The [`FrameNotes`] of `frames`.
pub fn frame_notes(frames: &[ExportFrame]) -> FrameNotes {
    let names = |keep: &dyn Fn(&LabelFile) -> bool| {
        let mut v: Vec<String> = frames
            .iter()
            .filter(|f| keep(&f.labels))
            .map(|f| f.name.clone())
            .collect();
        v.sort_unstable();
        v
    };
    FrameNotes {
        version: FRAMES_VERSION,
        empty_confirmed: names(&|l| l.empty_confirmed),
        bulk_accepted: names(&|l| l.bulk_accepted),
        random_pick: names(&|l| l.review_pick == Some(ReviewPick::Random)),
    }
}

/// The ignore regions of `frames` ([`IgnoreFile`]; the training boxes under a frame's size floor
/// among them, marked `size_floor`). Labels are kept as reviewed, in the class list or not: such a
/// box needs no class id, and the object is just as real. `size_floor` is left for the caller.
pub fn ignore_file(frames: &[ExportFrame]) -> IgnoreFile {
    let images = frames
        .iter()
        .filter_map(|f| {
            let list: Vec<IgnoreBox> = f
                .ignore_boxes()
                .into_iter()
                .map(|b| {
                    let [cx, cy, w, h] = yolo_numbers(b, f);
                    IgnoreBox {
                        label: b.label.clone(),
                        cx,
                        cy,
                        w,
                        h,
                        size_floor: f.under_floor(b),
                    }
                })
                .collect();
            (!list.is_empty()).then(|| (f.name.clone(), list))
        })
        .collect();
    let parked = frames
        .iter()
        .filter_map(|f| {
            let spots = f.parked_spots();
            (!spots.is_empty()).then(|| (f.name.clone(), spots))
        })
        .collect();
    IgnoreFile {
        version: IGNORE_VERSION,
        images,
        parked,
        size_floor: None,
    }
}

/// What every export has: the rejected boxes (counted in `r` always; [`HARD_NEGATIVES_FILE`]),
/// the frame notes ([`FRAMES_FILE`]) and the ignore regions ([`IGNORE_FILE`], counted in `r`),
/// the files written only with a reviewed frame. None is counted in
/// [`super::ExportStep::Writing`].
pub(super) fn write_extras(
    dirs: Dirs<'_>,
    frames: &[ExportFrame],
    req: &ExportRequest,
    r: &mut ExportReport,
) -> Result<()> {
    let negatives: Vec<serde_json::Value> = frames
        .iter()
        .flat_map(|f| {
            f.labels.hard_negatives().map(move |b| {
                serde_json::json!({
                    "frame": f.rel.jpg(),
                    "file": f.name,
                    "split": f.split,
                    "label": b.label,
                    "bbox": b.bbox,
                    "score": b.score,
                    "source": b.source,
                    "origin": b.origin,
                    "reason": b.reason,
                    "reject_reason": b.reject_reason,
                })
            })
        })
        .collect();
    r.hard_negative_boxes = negatives.len();
    if !frames.is_empty() {
        let build = dirs.build;
        write_file(&build.join(HARD_NEGATIVES_FILE), &json_bytes(&negatives)?)?;
        write_file(&build.join(FRAMES_FILE), &json_bytes(&frame_notes(frames))?)?;
        let mut ignore = ignore_file(frames);
        ignore.size_floor = req.size_floor;
        r.ignore_boxes = ignore.images.values().map(Vec::len).sum();
        write_file(&build.join(IGNORE_FILE), &json_bytes(&ignore)?)?;
    }
    Ok(())
}
