//! Exports of the reviewed frames (`POST /v1/review/export`): YOLO txt (`labels/<split>/*.txt`,
//! `classes.txt`, `data.yaml`), COCO instances JSON (`annotations/instances_<split>.json`),
//! X-AnyLabeling JSON (`xanylabeling/`) and a benchmark `dir:` set (`benchmark/images/` +
//! `benchmark/manifest.json`, tags `<scene>`, `camera:<c>`, `date:<d>`, `split:<s>`,
//! `bucket:<b>` and `hard-negative` for a frame confirmed empty). Only reviewed frames are
//! exported (X-AnyLabeling may add the queue's unreviewed frames, pre-filled, unchecked).
//!
//! Split ([`assign_splits`]): whole (camera, day) groups, so frames of one camera on one day never
//! sit on both sides. Other days of a held-out group's camera still train, unless a camera is
//! named. Explicit `holdout_cameras` / `holdout_days` decide when given;
//! else a (camera, date) group is held out when the first 8 bytes of SHA-256(`camera/date`), as a
//! fraction of 2^64, are below `holdout_fraction` ([`hash_heldout`], stable when days are added;
//! the Review queue's held-out steering asks the same function), with at least
//! one group on each side once there are two groups. With [`ExportRequest::heldout`] (the Dataset
//! tab's export only) the review folder's `heldout-days.json` ([`super::heldout`]) holds out every
//! day it lists too, and an export of the default split adds its held-out days to it, plus days
//! for cameras with fewer than two ([`ExportReport::heldout`]); exports of other settings only
//! read it. Selections for other uses ([`reviewed_frames_filtered`], [`run_selected`], the dataset
//! check's folds) never touch it.
//!
//! Class filter ([`ClassFilter`]): with `labels`, only frames with a training box of one of
//! them are exported (other-class boxes in a kept frame stay labelled, class ids still follow
//! the class list); frames confirmed empty are exported while `include_empty` is set (default).
//! Applied before the split, recorded in `export.json`.
//!
//! Ignore regions ([`LabelBox::is_ignore`]: unsure boxes, boxes rejected as too small) are real
//! objects not to train on. They stay out of the YOLO labels, so `ignore.json` ([`IgnoreFile`],
//! at the export's root) names them per image: a training run knows the object is there (it
//! trains the frame with the object as background, or leaves the frame out:
//! `training::dataset::IgnoreMode`; validation never holds such a frame). They are `ignore` in
//! the benchmark set.
//!
//! The size floor ([`ExportRequest::size_floor`], `collect.size_floor`, off by default): a
//! training box whose short side at the floor's model input is under it ([`super::under_floor`])
//! is exported as an ignore region exactly as an unsure box is (out of YOLO, in `ignore.json`
//! marked `size_floor`, `ignore` in the benchmark set, `attributes.difficult` + `size_floor` in
//! COCO); the X-AnyLabeling files keep it as a plain box (an import would otherwise make it
//! `difficult` in the label file for good). The label file is never changed: a floor change is a
//! re-export. `export.json` records the floor and counts the boxes under it ([`UnderFloor`]). A
//! frame whose only training boxes are under the floor has ignore regions and no label, as a frame
//! of unsure boxes only: an empty YOLO file, listed in `ignore.json`, never "confirmed empty"
//! (that is the reviewer's flag) and left out of training.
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
//!
//! Pure builders ([`yolo_txt`], [`coco_json`], [`benchmark_manifest`], [`ignore_file`],
//! [`frame_notes`]) plus
//! [`run`], which exports into an empty or new folder, or a new `export-<UTC time>` folder inside a
//! non-empty one, never into the dataset (images hard-linked, else copied). An export appears
//! whole or not at all, since a part of one reads as a valid folder (its `classes.txt`, without
//! its `ignore.json`, teaches unsure objects as background): see [`Staging`].
//!
//! A reviewed frame that lost its image or sidecar and a folder that cannot be listed cannot be
//! exported; the report counts them (`lost_frames`, `unreadable_folders`) and warns.
//!
//! Progress ([`run_filtered_with`], [`ExportStep`]): the label files read, every image placed and
//! per-frame label file written, then the publish, for a caller that shows a running export (the
//! Jobs tab of the Train area). The plain entry points report to nobody. The export runs one
//! writer per format ([`formats`]), each beside the count of the files it reports, so the count
//! shown up front is what it then writes.
//!
//! Stopping ([`run_filtered_until`]): a caller's stop (the service stopping) is asked between two
//! label files read and two files written; once it says yes the export ends with [`Stopped`]
//! (before the held-out list is touched when it comes during the walk) and its staging folder is
//! removed. [`Staging`] also removes itself when dropped unpublished, so a panic leaves no
//! `.building-<id>` folder either; one a kill or a crash leaves is held busy, so the next storage
//! sweep removes it ([`crate::storage::sweep`]; [`run_filtered_recorded`] also records it, for a
//! folder of the user's choice).

use super::super::layout::{self, Rel, Walker};
use super::super::record::{Bucket, Record};
use super::heldout::{self, HeldoutPolicy, HeldoutReport};
use super::xany;
use super::{
    BoxState, Frame, LabelBox, LabelFile, ReviewPick, SizeFloor, Status, clamp_box, spots,
};
use crate::benchmark::images::{Manifest, ManifestImage, ManifestObject};
use anyhow::{Context, Result, bail};
use formats::Writer;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

mod formats;

/// An export or import ended early because its caller asked it to stop ([`StopFn`]): the service
/// is stopping. An export keeps nothing of itself; an import keeps the frames it had done.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("stopped because the service is stopping")]
pub struct Stopped;

/// Whether `e` (or its cause chain) is a [`Stopped`].
pub fn is_stopped(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.downcast_ref::<Stopped>().is_some())
}

/// Asked between two steps of an export or import: true = stop now ([`Stopped`]). Called from the
/// walk's threads too, so it must be `Sync` and cheap.
pub type StopFn<'a> = &'a (dyn Fn() -> bool + Sync);

/// Default share of (camera, day) groups held out for validation.
pub const DEFAULT_HOLDOUT_FRACTION: f32 = 0.2;

/// An export format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Yolo,
    Coco,
    #[serde(rename = "xanylabeling")]
    XAnyLabeling,
    Benchmark,
}

impl Format {
    pub const ALL: [Format; 4] = [
        Format::Yolo,
        Format::Coco,
        Format::XAnyLabeling,
        Format::Benchmark,
    ];
    pub fn as_str(self) -> &'static str {
        match self {
            Format::Yolo => "yolo",
            Format::Coco => "coco",
            Format::XAnyLabeling => "xanylabeling",
            Format::Benchmark => "benchmark",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|f| f.as_str().eq_ignore_ascii_case(s.trim()))
    }
}

/// Train or validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Split {
    Train,
    Val,
}

impl Split {
    pub fn as_str(self) -> &'static str {
        match self {
            Split::Train => "train",
            Split::Val => "val",
        }
    }
}

/// How frames are split (see the module doc).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SplitConfig {
    /// Cameras whose frames all go to `val`.
    pub holdout_cameras: Vec<String>,
    /// Dates (`YYYY-MM-DD`) whose frames all go to `val`.
    pub holdout_days: Vec<String>,
    /// Share of (camera, day) groups held out when no camera or day is named (0..=1).
    pub holdout_fraction: f32,
}

impl Default for SplitConfig {
    fn default() -> Self {
        Self {
            holdout_cameras: Vec::new(),
            holdout_days: Vec::new(),
            holdout_fraction: DEFAULT_HOLDOUT_FRACTION,
        }
    }
}

/// A (camera, date) group.
pub type Group = (String, String);

/// First 8 bytes of SHA-256(`camera/date`): the rank of a group in the split.
pub fn group_hash(g: &Group) -> u64 {
    day_hash(&g.0, &g.1)
}

/// [`group_hash`] of the camera day `camera`, `date`.
fn day_hash(camera: &str, date: &str) -> u64 {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(camera.as_bytes());
    h.update(b"/");
    h.update(date.as_bytes());
    let d = h.finalize();
    let mut b = [0u8; 8];
    for (o, i) in b.iter_mut().zip(d.iter()) {
        *o = *i;
    }
    u64::from_be_bytes(b)
}

/// Whether the hash split holds the camera day `camera`, `date` out at fraction `frac` (0..=1):
/// its [`group_hash`] as a fraction of 2^64 is below `frac`. The per-day rule of
/// [`assign_splits`] when no camera or day is named, before its "one group on each side" guard
/// (which looks at every group of an export); the Review queue's held-out steering
/// ([`super::need::Need::heldout_day`]) asks it at [`DEFAULT_HOLDOUT_FRACTION`].
pub fn hash_heldout(camera: &str, date: &str, frac: f64) -> bool {
    #[allow(clippy::cast_precision_loss, reason = "a fraction of 2^64")]
    let x = day_hash(camera, date) as f64 / 18_446_744_073_709_551_616.0;
    x < frac
}

/// The split of every group (see the module doc). Pure and deterministic.
pub fn assign_splits(groups: &BTreeSet<Group>, cfg: &SplitConfig) -> BTreeMap<Group, Split> {
    let explicit = !cfg.holdout_cameras.is_empty() || !cfg.holdout_days.is_empty();
    if explicit {
        return groups
            .iter()
            .map(|g| {
                let val = cfg.holdout_cameras.contains(&g.0) || cfg.holdout_days.contains(&g.1);
                (g.clone(), if val { Split::Val } else { Split::Train })
            })
            .collect();
    }
    let frac = f64::from(cfg.holdout_fraction.clamp(0.0, 1.0));
    let mut out: BTreeMap<Group, Split> = groups
        .iter()
        .map(|g| {
            let val = hash_heldout(&g.0, &g.1, frac);
            (g.clone(), if val { Split::Val } else { Split::Train })
        })
        .collect();
    if groups.len() >= 2 && frac > 0.0 {
        let ranked = || {
            let mut v: Vec<&Group> = groups.iter().collect();
            v.sort_by_key(|g| (group_hash(g), (*g).clone()));
            v
        };
        if !out.values().any(|s| *s == Split::Val)
            && let Some(g) = ranked().first()
        {
            out.insert((*g).clone(), Split::Val);
        }
        if !out.values().any(|s| *s == Split::Train)
            && let Some(g) = ranked().last()
        {
            out.insert((*g).clone(), Split::Train);
        }
    }
    out
}

/// An export folder's name as a time in the process-wide zone ([`export_when_in`]): how the pages
/// name an export.
pub fn export_when(name: &str) -> String {
    export_when_in(crate::clock::zone(), name)
}

/// The export folder `name` (a frame stamp such as `20261106T064704883Z` from before the time
/// zone setting, or `20261106T064704883-0800` since; [`crate::clock::parse_frame_stamp`]) as a
/// time in `zone`; the folder's name for any other.
pub fn export_when_in(zone: crate::clock::Zone, name: &str) -> String {
    crate::clock::parse_frame_stamp(name).map_or_else(|| name.to_string(), |t| zone.display(t))
}

/// The flat file name of a frame in an export: `<scene>.<camera>.<date>.<stem>.jpg` (no
/// component may contain a `.`, so it parses back with [`parse_flat_name`]).
pub fn flat_name(r: &Rel) -> String {
    format!("{}.{}.{}.{}.jpg", r.scene, r.camera, r.date, r.stem)
}

/// The frame of a [`flat_name`].
pub fn parse_flat_name(name: &str) -> Option<Rel> {
    let stem = name.strip_suffix(".jpg")?;
    let parts: Vec<&str> = stem.split('.').collect();
    let [scene, camera, date, stem] = parts.as_slice() else {
        return None;
    };
    layout::parse_rel(&format!("{scene}/{camera}/{date}/{stem}.jpg"))
}

/// One frame of an export.
#[derive(Debug, Clone, PartialEq)]
pub struct ExportFrame {
    pub rel: Rel,
    /// [`flat_name`].
    pub name: String,
    /// The frame's image.
    pub image: PathBuf,
    pub width: u32,
    pub height: u32,
    pub buckets: Vec<Bucket>,
    pub split: Split,
    pub labels: LabelFile,
    /// The export's size floor ([`ExportRequest::size_floor`], set on every frame by the export;
    /// None = off): a training box under it is exported as an ignore region ([`Self::under_floor`]).
    pub floor: Option<SizeFloor>,
}

impl ExportFrame {
    /// The boxes `keep` takes that are not empty once clamped to the frame.
    fn placed(&self, keep: impl Fn(&LabelBox) -> bool) -> Vec<&LabelBox> {
        self.labels
            .boxes
            .iter()
            .filter(|b| {
                let c = clamp_box(b.bbox, self.width, self.height);
                keep(b) && c[2] > c[0] && c[3] > c[1]
            })
            .collect()
    }

    /// A training box (accepted or added, no ignore region already) under the frame's size floor
    /// ([`super::under_floor`]): the export makes it an ignore region, exactly as an unsure box is.
    /// The label file keeps it as it is. Never with the floor off.
    pub fn under_floor(&self, b: &LabelBox) -> bool {
        b.is_training()
            && !b.is_ignore()
            && super::under_floor(&b.bbox, self.width, self.height, self.floor)
    }

    /// Training boxes (unsure ones included: COCO marks them), clamped to the frame, empty ones
    /// and those under the size floor ([`Self::under_floor`]) left out.
    pub fn boxes(&self) -> Vec<&LabelBox> {
        self.placed(|b| b.is_training() && !self.under_floor(b))
    }

    /// Every training box, the size floor regardless (the X-AnyLabeling files: a box left out there
    /// would come back from an import as a rejected box), clamped to the frame, empty ones left out.
    pub fn training_boxes(&self) -> Vec<&LabelBox> {
        self.placed(LabelBox::is_training)
    }

    /// Ignore regions ([`LabelBox::is_ignore`], and the training boxes under the size floor),
    /// clamped to the frame, empty ones left out.
    pub fn ignore_boxes(&self) -> Vec<&LabelBox> {
        self.placed(|b| b.is_ignore() || self.under_floor(b))
    }

    /// The parked spots of a frame whose training boxes all come from one, sorted; empty for any
    /// other frame. A box a reviewer moved or renamed since is the reviewer's box.
    pub fn parked_spots(&self) -> Vec<String> {
        let keys: Option<BTreeSet<String>> = self
            .boxes()
            .into_iter()
            .map(|b| {
                let mark = b.auto.parked.as_ref().filter(|_| {
                    b.reason.as_deref() == Some(spots::PARKED_REASON)
                        && b.orig_bbox.is_none()
                        && b.model_label.is_none()
                })?;
                let [x0, y0, x1, y1] = mark.bbox;
                Some(format!(
                    "{}/{}x{}/{}/{x0:.0},{y0:.0},{x1:.0},{y1:.0}",
                    self.rel.camera, self.width, self.height, b.label
                ))
            })
            .collect();
        keys.map(|k| k.into_iter().collect()).unwrap_or_default()
    }
}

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

/// [`IGNORE_FILE`]: image file name (the [`flat_name`] of `images/<split>/`) -> its ignore regions.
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
    /// The size floor the export applied ([`ExportRequest::size_floor`]); absent when off (and in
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

/// [`FRAMES_FILE`]: image file names ([`flat_name`]), sorted.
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

/// `x` rounded to `d` decimals, as f64 (clean JSON numbers).
fn round_to(x: f64, d: i32) -> f64 {
    let p = 10f64.powi(d);
    (x * p).round() / p
}

/// A frame's YOLO label file: one `class cx cy w h` line per training box, normalised to the
/// frame and clamped to 0..1, 6 decimals; an empty file for a frame without objects. Boxes of a
/// label not in `classes` are an error (the frame must not be exported half-labelled). Unsure
/// (`difficult`) boxes are left out, for [`ignore_file`]; the frame and its other boxes stay.
pub fn yolo_txt(f: &ExportFrame, classes: &[String]) -> Result<String> {
    let mut out = String::new();
    for b in f.boxes().into_iter().filter(|b| !b.difficult) {
        let Some(id) = classes.iter().position(|c| *c == b.label) else {
            bail!(
                "{}: label '{}' is not in the class list",
                f.rel.jpg(),
                b.label
            );
        };
        let [cx, cy, bw, bh] = yolo_numbers(b, f);
        out.push_str(&format!("{id} {cx:.6} {cy:.6} {bw:.6} {bh:.6}\n"));
    }
    Ok(out)
}

/// `[cx, cy, w, h]` of `b`, normalised to the frame and clamped to 0..1, 6 decimals.
fn yolo_numbers(b: &LabelBox, f: &ExportFrame) -> [f64; 4] {
    let (w, h) = (f64::from(f.width.max(1)), f64::from(f.height.max(1)));
    let c = clamp_box(b.bbox, f.width, f.height).map(f64::from);
    let n = |v: f64| round_to(v.clamp(0.0, 1.0), 6);
    [
        n((c[0] + c[2]) / 2.0 / w),
        n((c[1] + c[3]) / 2.0 / h),
        n((c[2] - c[0]) / w),
        n((c[3] - c[1]) / h),
    ]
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

/// COCO instances JSON of `frames` (file names as given): category ids 1..=K in `classes`
/// order, image and annotation ids 1.. in order, `bbox` `[x, y, w, h]` in pixels (2 decimals),
/// `area` = w * h, `iscrowd` 0, `attributes.difficult` on unsure boxes, and on the boxes under a
/// frame's size floor (with `attributes.size_floor`), as on the other ignore regions that are
/// training boxes. A frame without objects is an image without annotations.
pub fn coco_json(frames: &[&ExportFrame], classes: &[String]) -> Result<serde_json::Value> {
    use serde_json::json;
    let mut images = Vec::new();
    let mut anns = Vec::new();
    for (i, f) in frames.iter().enumerate() {
        let image_id = i + 1;
        images.push(json!({
            "id": image_id,
            "file_name": f.name,
            "width": f.width,
            "height": f.height,
        }));
        for b in f.training_boxes() {
            let Some(cat) = classes.iter().position(|c| *c == b.label) else {
                bail!(
                    "{}: label '{}' is not in the class list",
                    f.rel.jpg(),
                    b.label
                );
            };
            let c = clamp_box(b.bbox, f.width, f.height).map(f64::from);
            let (w, h) = (round_to(c[2] - c[0], 2), round_to(c[3] - c[1], 2));
            let mut ann = json!({
                "id": anns.len() + 1,
                "image_id": image_id,
                "category_id": cat + 1,
                "bbox": [round_to(c[0], 2), round_to(c[1], 2), w, h],
                "area": round_to(w * h, 2),
                "iscrowd": 0,
            });
            let attributes = if f.under_floor(b) {
                Some(json!({"difficult": true, "size_floor": true}))
            } else {
                b.difficult.then(|| json!({"difficult": true}))
            };
            if let Some(a) = attributes
                && let Some(o) = ann.as_object_mut()
            {
                o.insert("attributes".into(), a);
            }
            anns.push(ann);
        }
    }
    let categories: Vec<serde_json::Value> = classes
        .iter()
        .enumerate()
        .map(|(i, c)| json!({"id": i + 1, "name": c, "supercategory": "object"}))
        .collect();
    Ok(json!({
        "info": {"description": "Blue Onyx Prism review export", "version": "1"},
        "licenses": [],
        "images": images,
        "annotations": anns,
        "categories": categories,
    }))
}

/// Tags of a frame in the benchmark manifest.
fn tags(f: &ExportFrame) -> Vec<String> {
    let mut t = vec![
        f.rel.scene.clone(),
        format!("camera:{}", f.rel.camera),
        format!("date:{}", f.rel.date),
        format!("split:{}", f.split.as_str()),
    ];
    t.extend(f.buckets.iter().map(|b| format!("bucket:{}", b.as_str())));
    if f.labels.empty_confirmed {
        t.push("hard-negative".into());
    }
    if f.labels.review_pick == Some(ReviewPick::Random) {
        t.push("random".into());
    }
    t
}

/// The benchmark manifest of `frames`: their training boxes as ground truth, scored on
/// `classes` only (predictions of other labels count neither way); ignore regions
/// ([`LabelBox::is_ignore`], also the too-small rejects that are no training box, and the
/// training boxes under the size floor, [`ExportFrame::under_floor`]) are `ignore`.
pub fn benchmark_manifest(frames: &[&ExportFrame], classes: &[String], id: &str) -> Manifest {
    Manifest {
        id: id.to_string(),
        title: format!("Reviewed frames ({id})"),
        description: "Frames collected from your cameras and reviewed on the Review tab.".into(),
        license: "private: your own camera footage, do not share".into(),
        scored_labels: Some(classes.to_vec()),
        images: frames
            .iter()
            .map(|f| ManifestImage {
                file: f.name.clone(),
                url: None,
                sha256: None,
                size: None,
                width: Some(f.width),
                height: Some(f.height),
                tags: tags(f),
                objects: Some(
                    f.placed(|b| b.is_training() || b.is_ignore())
                        .into_iter()
                        .map(|b| ManifestObject {
                            label: b.label.clone(),
                            bbox: clamp_box(b.bbox, f.width, f.height),
                            ignore: b.is_ignore() || f.under_floor(b),
                            crowd: false,
                        })
                        .collect(),
                ),
            })
            .collect(),
        ..Manifest::default()
    }
}

/// Which frames the benchmark set holds. Held-out frames by default: a score on frames a model
/// trained on says little about the frames it will see next.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BenchSplit {
    All,
    Train,
    #[default]
    Val,
}

/// Which reviewed frames an export keeps (see the module doc).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClassFilter {
    /// Keep frames with a training box of one of these classes; empty = every class.
    pub labels: Vec<String>,
    /// Keep frames confirmed empty (hard-negative images).
    pub include_empty: bool,
}

impl Default for ClassFilter {
    fn default() -> Self {
        Self {
            labels: Vec::new(),
            include_empty: true,
        }
    }
}

impl ClassFilter {
    /// Every label must be in `classes` (exports name classes by their id in that list).
    pub fn check(&self, classes: &[String]) -> Result<()> {
        if let Some(l) = self.labels.iter().find(|l| !classes.contains(l)) {
            bail!(
                "labels: '{}' is not in the class list ({}); pick classes from the list, or add \
                 '{}' to the class list on the Dataset tab first",
                l.escape_debug(),
                classes.join(", "),
                l.escape_debug()
            );
        }
        Ok(())
    }

    /// Whether a frame with `labels` is exported: a frame confirmed empty when `include_empty`
    /// is set; any other frame when no class is named, else only with a training box of a
    /// named class.
    pub fn keeps(&self, labels: &LabelFile) -> bool {
        if labels.empty_confirmed {
            return self.include_empty;
        }
        self.labels.is_empty() || labels.training().any(|b| self.labels.contains(&b.label))
    }
}

/// An export request (`POST /v1/review/export`).
#[derive(Debug, Clone, PartialEq)]
pub struct ExportRequest {
    pub formats: Vec<Format>,
    pub out_dir: PathBuf,
    pub split: SplitConfig,
    pub benchmark_split: BenchSplit,
    /// X-AnyLabeling only: also the queue's unreviewed frames, pre-filled and unchecked.
    pub include_unreviewed: bool,
    /// `collect.hidden_classes`: the pre-fill of those unreviewed frames leaves them out
    /// ([`super::prefill`]).
    pub hidden_classes: Vec<String>,
    /// `collect.size_floor`: training boxes under it are exported as ignore regions
    /// ([`ExportFrame::under_floor`]; the X-AnyLabeling files keep them as they are). None = off,
    /// the export as before.
    pub size_floor: Option<SizeFloor>,
    /// The camera days held out for good ([`heldout`]): read, and grown by an export of the
    /// default split. None = the split alone, the list untouched (every export but the Dataset
    /// tab's). Applied by [`run`] / [`run_filtered`] / [`run_filtered_with`], never by
    /// [`run_selected`], whose frames carry their split.
    pub heldout: Option<HeldoutPolicy>,
}

/// The training boxes an export's size floor made ignore regions ([`ExportReport::under_floor`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnderFloor {
    /// Per class, on frames of the `train` split.
    pub train: BTreeMap<String, usize>,
    /// Per class, on held-out (`val`) frames: ignore regions there, detections on them do not
    /// count.
    pub val: BTreeMap<String, usize>,
    /// Frames left with no label but ignore regions because of the floor: a training run leaves
    /// them out, they are no "nothing here" frame.
    pub frames_only: usize,
}

/// What [`run`] wrote.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ExportReport {
    pub out_dir: PathBuf,
    pub formats: Vec<Format>,
    pub frames: usize,
    pub train: usize,
    pub val: usize,
    pub empty_confirmed: usize,
    pub per_class: BTreeMap<String, u64>,
    /// Rejected model / auto boxes listed in `hard_negatives.json` (duplicates and too-small boxes
    /// sit on real objects and are left out, [`LabelFile::hard_negatives`]).
    pub hard_negative_boxes: usize,
    /// Ignore regions listed in [`IGNORE_FILE`].
    pub ignore_boxes: usize,
    /// Groups and their split.
    pub splits: Vec<GroupSplit>,
    /// Format -> path written.
    pub paths: BTreeMap<String, PathBuf>,
    /// `dir:<path>` for `benchmark --dataset` (benchmark format only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub benchmark_dataset: Option<String>,
    /// Unreviewed frames added to the X-AnyLabeling folder.
    pub unreviewed_frames: usize,
    pub warnings: Vec<String>,
    pub classes: Vec<String>,
    /// The class filter applied.
    pub class_filter: ClassFilter,
    /// Reviewed frames the class filter left out.
    pub filtered_out: usize,
    /// Reviewed frames left out because their image or sidecar is gone.
    pub lost_frames: usize,
    /// Folders of the dataset that could not be listed: their frames are not in this export.
    pub unreadable_folders: usize,
    /// The size floor applied ([`ExportRequest::size_floor`]); absent when off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_floor: Option<SizeFloor>,
    /// The training boxes it made ignore regions, per split and class (in `ignore_boxes` too, not
    /// in `per_class`); absent when off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub under_floor: Option<UnderFloor>,
    /// What the export did with the camera days held out for good ([`ExportRequest::heldout`]);
    /// absent without.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heldout: Option<HeldoutReport>,
}

/// One (camera, date) group of an export.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GroupSplit {
    pub camera: String,
    pub date: String,
    pub split: Split,
    pub frames: usize,
}

/// The reviewed frames of `dir` with their split. Frames whose image or sidecar is gone, whose
/// files do not parse, or whose training labels are not all in `classes` are left out with a
/// warning.
pub fn reviewed_frames(
    dir: &Path,
    classes: &[String],
    split: &SplitConfig,
) -> (Vec<ExportFrame>, Vec<String>) {
    let s = reviewed_frames_filtered(dir, classes, split, &ClassFilter::default());
    (s.frames, s.warnings)
}

/// What [`reviewed_frames_filtered`] selected.
#[derive(Debug, Default)]
pub struct Selection {
    pub frames: Vec<ExportFrame>,
    pub warnings: Vec<String>,
    /// [`Self::warnings`] without the sentences of the frames counted in [`Self::pending`],
    /// [`Self::off_class_list`] and [`Self::unreadable_frames`], in the same order: for a reader
    /// that counts those frames apart (the dataset check; the unreadable ones' sentences are
    /// [`Self::unreadable`]).
    pub other_warnings: Vec<String>,
    /// Reviewed frames left out because they still hold a pending box (each named in
    /// [`Self::warnings`]).
    pub pending: usize,
    /// Reviewed frames left out because a training label is not in the class list (each named).
    pub off_class_list: usize,
    /// Reviewed frames left out because their label file or sidecar does not read (each named).
    pub unreadable_frames: usize,
    /// The sentences of [`Self::unreadable_frames`] (`<frame>: <error>; left out`), in
    /// [`Self::warnings`] too.
    pub unreadable: Vec<String>,
    /// Reviewed frames the filter left out.
    pub filtered_out: usize,
    /// [`ExportReport::lost_frames`].
    pub lost_frames: usize,
    /// [`ExportReport::unreadable_folders`].
    pub unreadable_folders: usize,
    /// The label file [`super::revision`] of every selected frame, by its [`flat_name`] (read
    /// with the labels, from the same bytes).
    pub revisions: BTreeMap<String, String>,
    /// Reviewed frames whose label file changed while the walk read them ([`reviewed_snapshot`]
    /// only): left out, never read half-way.
    pub changed: usize,
    /// The [`flat_name`]s of the frames this walk could not judge: changed while read, a label
    /// file or sidecar that does not read, an image or sidecar gone from a frame that may be
    /// reviewed. Whether they are still reviewed is unknown (a reader that compares with an
    /// earlier walk must not take them as gone).
    pub unsure: BTreeSet<String>,
    /// The folders of [`Self::unreadable_folders`]: their frames are unknown too.
    pub unreadable_dirs: Vec<PathBuf>,
}

/// Whether the label file at `path` is, or may be, of a reviewed frame.
fn may_be_reviewed(path: &Path) -> bool {
    super::read(path).map_or(true, |l| l.is_some_and(|l| l.status == Status::Reviewed))
}

/// The warning of `lost`, frames that lost a file.
fn lost_warning(lost: &[String]) -> String {
    let more = lost.len().saturating_sub(super::bulk::LISTED);
    let tail = if more > 0 {
        format!(" and {more} more")
    } else {
        String::new()
    };
    format!(
        "{} reviewed frame(s) left out because the image or sidecar is gone (deleted by hand, or \
         a folder moved?): {}{tail}. Restore the files, or review other frames, for them to count",
        lost.len(),
        lost.iter()
            .take(super::bulk::LISTED)
            .cloned()
            .collect::<Vec<_>>()
            .join(", "),
    )
}

/// What the walk of [`reviewed_frames_filtered`] read of one label file.
enum ReadFrame {
    /// The image or sidecar is gone from a frame that may have been reviewed.
    Lost,
    /// The label file or sidecar does not read: why.
    Failed(String),
    Reviewed(Box<(Frame, LabelFile, Record, String)>),
    /// The label file changed while it was read (its revision before and after the sidecar).
    Changed,
}

/// The reviewed frame of the label file at `path`, with its revision; None when the frame is not
/// reviewed, or is gone and was not. `recheck`: the label file's revision is read again after the
/// sidecar, and a frame whose file changed meanwhile is [`ReadFrame::Changed`].
fn read_reviewed(
    walker: &mut Walker<'_>,
    rel: &str,
    path: &Path,
    recheck: bool,
) -> Option<ReadFrame> {
    let Some(frame) = Frame::resolve_in(walker, rel) else {
        return may_be_reviewed(path).then_some(ReadFrame::Lost);
    };
    let (labels, revision) = match super::read_with_revision(&frame.labels) {
        Ok((Some(l), rev)) if l.status == Status::Reviewed => (l, rev),
        Ok(_) => return None,
        Err(e) => return Some(ReadFrame::Failed(format!("{e:#}"))),
    };
    let rec = match frame.record() {
        Ok(rec) => rec,
        Err(e) => return Some(ReadFrame::Failed(format!("{e:#}"))),
    };
    if recheck && super::revision(&frame.labels).ok().as_ref() != Some(&revision) {
        return Some(ReadFrame::Changed);
    }
    Some(ReadFrame::Reviewed(Box::new((
        frame, labels, rec, revision,
    ))))
}

/// [`reviewed_frames`] that `filter` keeps, split after filtering (so both sides hold kept
/// frames); also how many the filter left out and what could not be looked at.
pub fn reviewed_frames_filtered(
    dir: &Path,
    classes: &[String],
    split: &SplitConfig,
    filter: &ClassFilter,
) -> Selection {
    select_with(dir, classes, split, filter, false, &|_| {}, &|| false)
}

/// [`reviewed_frames_filtered`] for a reader that keeps what it read beside the label files (the
/// benchmark's "Your cameras" set and its ground-truth snapshot, `crate::benchmark::cameras`): each
/// label file's revision is read again after its sidecar, and a frame whose file changed
/// meanwhile (a save during the walk) is left out and counted ([`Selection::changed`]). Reads only:
/// no lock is taken and nothing is written.
pub fn reviewed_snapshot(
    dir: &Path,
    classes: &[String],
    split: &SplitConfig,
    filter: &ClassFilter,
) -> Selection {
    select_with(dir, classes, split, filter, true, &|_| {}, &|| false)
}

/// Label files read between two [`ExportStep::Reading`] reports (the walk's threads share one
/// count), and always the last one.
const READ_REPORT_EVERY: usize = 64;

/// [`reviewed_frames_filtered`], telling `progress` how far the walk is. Once `stop` says yes the
/// walk reads no more label files: the selection is then incomplete, and the caller must ask
/// `stop` again before using it.
fn select_with(
    dir: &Path,
    classes: &[String],
    split: &SplitConfig,
    filter: &ClassFilter,
    recheck: bool,
    progress: ProgressFn<'_>,
    stop: StopFn<'_>,
) -> Selection {
    let mut filtered_out = 0;
    let mut changed = 0;
    let (mut pending, mut off_class_list, mut unreadable_frames) = (0, 0, 0);
    let mut unreadable = Vec::new();
    let mut unsure = BTreeSet::new();
    let flat_of = |rel: &str| layout::parse_rel(rel).map(|r| flat_name(&r));
    let mut revisions = BTreeMap::new();
    // Every warning, and the same without the counted frames' ([`Selection::other_warnings`]).
    let mut warnings = Vec::new();
    let mut other_warnings = Vec::new();
    let mut frames = Vec::new();
    progress(ExportStep::Listing);
    let scan = super::scan_labels(dir);
    let of = scan.files.len();
    progress(ExportStep::Reading { done: 0, of });
    let read_count = std::sync::atomic::AtomicUsize::new(0);
    for folder in &scan.unreadable {
        warnings.push(format!(
            "{} could not be read, so its frames are not in this export; check the folder's \
             permissions and the drive, then export again",
            folder.display()
        ));
    }
    other_warnings.clone_from(&warnings);
    let mut lost: Vec<String> = scan
        .orphans
        .iter()
        .filter(|(_, path)| may_be_reviewed(path))
        .map(|(rel, _)| rel.clone())
        .collect();
    // Read on the walk's threads, judged here in the list's order, so the warnings keep theirs.
    let walker = Walker::new(dir);
    let read = super::queue::over_days(&scan.files, &|day| {
        let mut walker = walker.clone();
        day.iter()
            .filter_map(|(rel, path)| {
                if stop() {
                    return None;
                }
                let read = read_reviewed(&mut walker, rel, path, recheck);
                let done = read_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if done.is_multiple_of(READ_REPORT_EVERY) || done == of {
                    progress(ExportStep::Reading { done, of });
                }
                Some((rel.clone(), read?))
            })
            .collect()
    });
    for (rel, read) in read {
        let (frame, labels, rec, revision) = match read {
            ReadFrame::Lost => {
                lost.push(rel);
                continue;
            }
            ReadFrame::Failed(e) => {
                unsure.extend(flat_of(&rel));
                unreadable_frames += 1;
                let w = format!("{rel}: {}; left out", without_verbatim(&e));
                unreadable.push(w.clone());
                warnings.push(w);
                continue;
            }
            ReadFrame::Changed => {
                unsure.extend(flat_of(&rel));
                changed += 1;
                continue;
            }
            ReadFrame::Reviewed(read) => *read,
        };
        let unknown: BTreeSet<&str> = labels
            .training()
            .filter(|b| !classes.contains(&b.label))
            .map(|b| b.label.as_str())
            .collect();
        if !unknown.is_empty() {
            off_class_list += 1;
            warnings.push(format!(
                "{rel}: label(s) {} are not in the class list; left out (review it again or add \
                 the class)",
                unknown.into_iter().collect::<Vec<_>>().join(", ")
            ));
            continue;
        }
        if labels.boxes.iter().any(|b| b.state == BoxState::Pending) {
            pending += 1;
            warnings.push(format!("{rel}: reviewed but has pending boxes; left out"));
            continue;
        }
        if !filter.keeps(&labels) {
            filtered_out += 1;
            continue;
        }
        revisions.insert(flat_name(&frame.rel), revision);
        frames.push(ExportFrame {
            name: flat_name(&frame.rel),
            rel: frame.rel,
            image: frame.jpg,
            width: rec.width,
            height: rec.height,
            buckets: rec.buckets,
            split: Split::Train,
            labels,
            floor: None,
        });
    }
    let splits = assign_splits(&groups_of(&frames), split);
    set_splits(&mut frames, &splits);
    unsure.extend(lost.iter().filter_map(|rel| flat_of(rel)));
    if !lost.is_empty() {
        let w = lost_warning(&lost);
        other_warnings.push(w.clone());
        warnings.push(w);
    }
    Selection {
        frames,
        warnings,
        other_warnings,
        pending,
        off_class_list,
        unreadable_frames,
        unreadable,
        filtered_out,
        lost_frames: lost.len(),
        unreadable_folders: scan.unreadable.len(),
        revisions,
        changed,
        unsure,
        unreadable_dirs: scan.unreadable,
    }
}

/// `text` with Windows' verbatim path prefixes (`\\?\C:\...`, `\\?\UNC\server\...`) spelled as
/// plain paths: an error names a file by its canonical path, which a reader would not type.
fn without_verbatim(text: &str) -> String {
    text.replace(r"\\?\UNC\", r"\\").replace(r"\\?\", "")
}

/// What a size floor would do to the reviewed frames of a folder ([`floor_counts`]): the numbers of
/// a settings card, before any export.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct FloorCounts {
    /// Reviewed frames an export would hold.
    pub frames: usize,
    /// Their training boxes per class (accepted or added, no ignore region).
    pub boxes: BTreeMap<String, usize>,
    /// Of `boxes`, those under the floor: ignore regions in the next export.
    pub under: BTreeMap<String, usize>,
    /// Frames holding at least one box under the floor.
    pub frames_with: usize,
    /// Of them, frames left with no label but ignore regions (a training run leaves them out).
    pub frames_only: usize,
    /// What the walk could not read ([`reviewed_frames_filtered`]).
    pub warnings: Vec<String>,
}

/// The training boxes of the reviewed frames of `dir` under `floor`, per class, and the frames they
/// are on: what an export with that floor would turn into ignore regions. Reads only (the walk of
/// an export); slow on a large folder, so call it off the async threads (`server::blocking`).
pub fn floor_counts(dir: &Path, classes: &[String], floor: SizeFloor) -> FloorCounts {
    let sel = reviewed_frames_filtered(
        dir,
        classes,
        &SplitConfig::default(),
        &ClassFilter::default(),
    );
    let mut out = FloorCounts {
        frames: sel.frames.len(),
        warnings: sel.warnings,
        ..FloorCounts::default()
    };
    for f in sel.frames {
        let f = ExportFrame {
            floor: Some(floor),
            ..f
        };
        let mut under = 0usize;
        for b in f.placed(|b| b.is_training() && !b.is_ignore()) {
            *out.boxes.entry(b.label.clone()).or_default() += 1;
            if f.under_floor(b) {
                *out.under.entry(b.label.clone()).or_default() += 1;
                under += 1;
            }
        }
        if under > 0 {
            out.frames_with += 1;
            out.frames_only += usize::from(!f.boxes().iter().any(|b| !b.difficult));
        }
    }
    out
}

#[cfg(test)]
thread_local! {
    /// [`write_file`] fails on a file of this name: a full disk at a chosen point of an export.
    static FAIL_WRITE: std::cell::RefCell<Option<std::ffi::OsString>> =
        const { std::cell::RefCell::new(None) };
    /// [`write_file`] panics on a file of this name: a bug in the middle of an export.
    static PANIC_WRITE: std::cell::RefCell<Option<std::ffi::OsString>> =
        const { std::cell::RefCell::new(None) };
}

/// [`crate::fsx::link_or_copy`]: `dst` is a new file of the export, never one already there.
fn link_or_copy(src: &Path, dst: &Path) -> Result<()> {
    crate::fsx::link_or_copy(src, dst)
        .with_context(|| format!("copying {} to {}", src.display(), dst.display()))
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    #[cfg(test)]
    if FAIL_WRITE.with_borrow(|n| path.file_name().is_some_and(|f| Some(f.to_owned()) == *n)) {
        bail!("{}: writing failed (test)", path.display());
    }
    #[cfg(test)]
    if PANIC_WRITE.with_borrow(|n| path.file_name().is_some_and(|f| Some(f.to_owned()) == *n)) {
        panic!("{}: writing panicked (test)", path.display());
    }
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).with_context(|| format!("creating {}", p.display()))?;
    }
    std::fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))
}

fn json_bytes<T: Serialize>(v: &T) -> Result<Vec<u8>> {
    let mut b = serde_json::to_vec_pretty(v)?;
    b.push(b'\n');
    Ok(b)
}

/// `p` with symlinks and `..` resolved through its deepest existing ancestor (the rest of
/// the path appended as given), so a folder that does not exist yet compares too.
fn resolved(p: &Path) -> PathBuf {
    let mut rest = Vec::new();
    let mut cur = p;
    loop {
        if let Ok(c) = std::fs::canonicalize(cur) {
            return rest.iter().rev().fold(c, |acc, n| acc.join(n));
        }
        match (cur.parent(), cur.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_os_string());
                cur = parent;
            }
            _ => return p.to_path_buf(),
        }
    }
}

/// The folder an export to `out` becomes: `out` when it is new or empty, else a new
/// `export-<UTC time>` folder inside it. Never the dataset `dir` or a folder inside it (the export
/// would mix with the frames it reads). Nothing is created.
fn prepare_out(dir: &Path, out: &Path, now: std::time::SystemTime) -> Result<PathBuf> {
    if resolved(out).starts_with(resolved(dir)) {
        let hint = match dir.parent() {
            Some(p) if !p.as_os_str().is_empty() => format!(" (e.g. {})", p.display()),
            _ => String::new(),
        };
        bail!(
            "{} is the dataset folder under review (or inside it); choose a folder outside \
             it{hint}, or leave the field empty for a new one under training/exports",
            out.display()
        );
    }
    match std::fs::read_dir(out).map(|mut rd| rd.next().is_some()) {
        Ok(true) => {
            let t = out.join(format!("export-{}", crate::clock::frame_stamp(now)));
            if t.exists() {
                bail!("{} already exists; export again in a moment", t.display());
            }
            Ok(t)
        }
        Ok(false) => Ok(out.to_path_buf()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(out.to_path_buf()),
        Err(e) => Err(e).with_context(|| format!("reading {}", out.display())),
    }
}

/// How many times publishing an export is tried while Windows refuses it as in use, and how far
/// apart: thousands of new files are scanned by Defender / indexed for a few seconds after they are
/// written, and a folder holding one of them open cannot be renamed meanwhile ("Access is denied",
/// which once failed a dataset check's last fold).
const PUBLISH_ATTEMPTS: u32 = 40;
const PUBLISH_PAUSE: std::time::Duration = std::time::Duration::from_millis(250);

/// `rename` retried for [`PUBLISH_ATTEMPTS`] x [`PUBLISH_PAUSE`] on a Windows sharing violation.
/// Windows also answers "Access is denied" when `to` is taken, which no wait cures: then one try.
fn rename_patiently(from: &Path, to: &Path) -> std::io::Result<()> {
    if std::fs::symlink_metadata(to).is_ok() {
        return std::fs::rename(from, to);
    }
    crate::private_dir::rename_retrying(from, to, PUBLISH_ATTEMPTS, PUBLISH_PAUSE)
}

/// Files published last from an existing folder ([`Staging::publish`]), `classes.txt` and
/// `data.yaml` being what makes a folder look like an export.
const PUBLISHED_LAST: [&str; 3] = ["classes.txt", "data.yaml", "export.json"];

/// Where an export is built until it is whole. A new target is built in a hidden folder beside
/// it, inside a subfolder so that nothing looking for exports one level down can take it for one
/// (a crash leaves it there), and appears by one rename: the sibling is on the target's
/// volume, as the target would have been created in the same parent. An existing empty target may
/// be a mount point, or sit in a parent this service cannot write, and a user's folder keeps its
/// owner and permissions: it is built in a hidden folder inside the target and moved up file by
/// file, the files that make a folder look like an export last.
///
/// The scratch folder is held busy ([`crate::storage::Busy`], its marker beside it) from before it
/// is made until it is dealt with, so a storage sweep after a crash or a kill removes it
/// ([`crate::storage::sweep`]: under `<training dir>/exports` by its name, elsewhere through the
/// record [`crate::storage::sweep::write_export_record`] writes when the caller names a pending
/// folder). Removed, or kept on purpose by a failed publish: the marker goes (a kept export then
/// reads as ended, never swept). A removal that fails keeps the marker, unlocked, for the sweep.
#[derive(Debug)]
struct Staging {
    target: PathBuf,
    /// The folder the export is written to.
    build: PathBuf,
    /// What remains to remove once `build` is published.
    scratch: PathBuf,
    /// `target` is an existing folder ([`Self::publish`] moves the files).
    inside: bool,
    /// Published, kept on purpose by a failed publish, or discarded: the drop leaves it alone.
    settled: std::cell::Cell<bool>,
    /// The hold on `scratch` until it is dealt with ([`Self::release`]).
    busy: std::cell::RefCell<Option<crate::storage::Busy>>,
    /// The record naming `scratch` in the pending folder, when one was written.
    record: Option<PathBuf>,
}

impl Staging {
    /// The staging of `target`, unrecorded (a caller whose scratch folders a sweep finds by
    /// their place: under `<training dir>/exports`, or inside a job's work folder).
    #[cfg(test)]
    fn new(target: &Path) -> Result<Self> {
        Self::recorded(target, None)
    }

    /// The staging of `target`; with `pending`, a record of its scratch folder is written there
    /// first ([`crate::storage::sweep::EXPORTS_PENDING_DIR`]).
    fn recorded(target: &Path, pending: Option<&Path>) -> Result<Self> {
        let id = uuid::Uuid::new_v4().simple();
        let inside = target.is_dir();
        let scratch = if inside {
            target.join(format!(".building-{id}"))
        } else {
            let (Some(parent), Some(name)) = (target.parent(), target.file_name()) else {
                bail!(
                    "{} cannot be created; choose another folder",
                    target.display()
                );
            };
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
            parent.join(format!(".{}.building-{id}", name.to_string_lossy()))
        };
        let build = if inside {
            scratch.clone()
        } else {
            scratch.join("export")
        };
        // Recorded, then held, then made: a crash at any point leaves nothing a sweep cannot
        // tell from a running export.
        let record = pending.and_then(|dir| {
            crate::storage::sweep::write_export_record(dir, &scratch)
                .map_err(|e| {
                    tracing::warn!(
                        "export: could not note {} in {} ({e}); if the service stops during this \
                         export, delete that folder by hand",
                        scratch.display(),
                        dir.display()
                    );
                })
                .ok()
        });
        let staging = Self {
            target: target.to_path_buf(),
            busy: std::cell::RefCell::new(Some(crate::storage::Busy::hold(&scratch))),
            build,
            scratch,
            inside,
            settled: std::cell::Cell::new(false),
            record,
        };
        if let Err(e) = std::fs::create_dir_all(&staging.build) {
            staging.discard();
            return Err(e).with_context(|| format!("creating {}", staging.build.display()));
        }
        Ok(staging)
    }

    /// The scratch folder is dealt with: `gone` (removed, or kept on purpose by a failed
    /// publish) lets its marker and record go; otherwise the marker stays, unlocked, so the next
    /// storage sweep sees a crashed export and removes the folder.
    fn release(&self, gone: bool) {
        let Some(busy) = self.busy.borrow_mut().take() else {
            return;
        };
        if !gone {
            busy.abandon();
            return;
        }
        // A hold dropped while a panic unwinds keeps its marker (the job did not end in order),
        // but this scratch folder is gone: nothing is left for a sweep. Deleted while still
        // locked, as the hold's own drop does.
        if std::thread::panicking()
            && let Err(e) = std::fs::remove_file(busy.marker())
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!("export: removing {}: {e}", busy.marker().display());
        }
        drop(busy);
        if let Some(r) = &self.record
            && let Err(e) = std::fs::remove_file(r)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::debug!("export: removing the record {}: {e}", r.display());
        }
    }

    /// Give up: nothing of the export stays (the dataset is its source).
    fn discard(&self) {
        self.settled.set(true);
        let gone = match std::fs::remove_dir_all(&self.scratch) {
            Ok(()) => true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
            Err(e) => {
                tracing::warn!(
                    "export: could not remove the unfinished {}: {e}; the next storage sweep \
                     removes it",
                    self.scratch.display()
                );
                false
            }
        };
        self.release(gone);
    }

    fn move_up(&self) -> std::io::Result<()> {
        let mut names: Vec<std::ffi::OsString> = std::fs::read_dir(&self.build)?
            .map(|e| e.map(|e| e.file_name()))
            .collect::<std::io::Result<_>>()?;
        let rank = |n: &std::ffi::OsString| {
            PUBLISHED_LAST
                .iter()
                .position(|l| n == l)
                .map_or(0, |at| at + 1)
        };
        names.sort_by_key(rank);
        for name in names {
            rename_patiently(&self.build.join(&name), &self.target.join(&name))?;
        }
        Ok(())
    }

    /// The finished export takes its place. A failure keeps what was built (it is complete, and
    /// its `data.yaml` already names the target) and says where.
    fn publish(&self) -> Result<()> {
        // Whatever happens now, what was built is either in place or kept and named.
        self.settled.set(true);
        let moved = if self.inside {
            self.move_up()
        } else {
            rename_patiently(&self.build, &self.target)
        };
        if moved.is_err() {
            // Kept on purpose: its marker goes, so no sweep ever takes it.
            self.release(true);
        }
        moved.with_context(|| {
            format!(
                "the export is complete in {} but could not be moved to {} (the folder is in use, \
                 or something else was created there meanwhile); move it there by hand, or \
                 export again",
                self.build.display(),
                self.target.display()
            )
        })?;
        let gone = match std::fs::remove_dir_all(&self.scratch) {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!(
                    "export: could not remove the empty {}: {e}; the next storage sweep removes it",
                    self.scratch.display()
                );
                false
            }
        };
        self.release(gone);
        Ok(())
    }
}

/// An export that never got to [`Staging::publish`] or [`Staging::discard`] (a panic, or an
/// early return) goes like a failed one.
impl Drop for Staging {
    fn drop(&mut self) {
        if !self.settled.get() {
            self.discard();
        }
    }
}

/// Export the reviewed frames of the dataset `dir` (see the module doc), every class.
pub fn run(dir: &Path, classes: &[String], req: &ExportRequest) -> Result<ExportReport> {
    run_filtered(dir, classes, req, &ClassFilter::default())
}

/// [`run`] keeping only the frames `filter` keeps ([`ClassFilter::keeps`]; the queue's
/// unreviewed X-AnyLabeling frames by the boxes a save would accept).
pub fn run_filtered(
    dir: &Path,
    classes: &[String],
    req: &ExportRequest,
    filter: &ClassFilter,
) -> Result<ExportReport> {
    run_filtered_with(dir, classes, req, filter, &|_| {})
}

/// Where a running export is ([`run_filtered_with`]): the steps in order. A step without a count
/// is one the export cannot count cheaply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportStep {
    /// Listing the dataset's label files.
    Listing,
    /// `done` of the `of` label files read (to find the reviewed frames).
    Reading { done: usize, of: usize },
    /// Reading the review queue's unreviewed frames (X-AnyLabeling with `include_unreviewed`).
    Queue,
    /// `done` of the `of` files written: every image placed (hard link or copy) and every
    /// per-frame label file (YOLO txt, X-AnyLabeling JSON). The COCO, manifest and list files are
    /// written in this step too, uncounted (one file each).
    Writing { done: usize, of: usize },
    /// Moving the finished export into place ([`Staging::publish`]).
    Publishing,
}

/// What an export tells about its progress: called on the export's thread, and from the walk's
/// threads while label files are read, so it must be `Sync` and cheap.
pub type ProgressFn<'a> = &'a (dyn Fn(ExportStep) + Sync);

/// [`run_filtered`], telling `progress` where it is ([`ExportStep`]).
pub fn run_filtered_with(
    dir: &Path,
    classes: &[String],
    req: &ExportRequest,
    filter: &ClassFilter,
    progress: ProgressFn<'_>,
) -> Result<ExportReport> {
    run_filtered_until(dir, classes, req, filter, progress, &|| false)
}

/// [`run_filtered_with`], asking `stop` between two label files read and two files written: once
/// it says yes the export ends with [`Stopped`] and nothing of it stays (the held-out list is
/// left alone when the stop comes before the split).
pub fn run_filtered_until(
    dir: &Path,
    classes: &[String],
    req: &ExportRequest,
    filter: &ClassFilter,
    progress: ProgressFn<'_>,
    stop: StopFn<'_>,
) -> Result<ExportReport> {
    run_filtered_recorded(dir, classes, req, filter, (progress, stop), None)
}

/// [`run_filtered_until`] (`hooks` = its progress and stop), first writing a record of the
/// export's scratch folder into `pending` when given
/// ([`crate::storage::sweep::EXPORTS_PENDING_DIR`] of the training folder): an export into a
/// folder of the user's choice, which a sweep after a crash finds only through it.
pub fn run_filtered_recorded(
    dir: &Path,
    classes: &[String],
    req: &ExportRequest,
    filter: &ClassFilter,
    hooks: (ProgressFn<'_>, StopFn<'_>),
    pending: Option<&Path>,
) -> Result<ExportReport> {
    let (progress, stop) = hooks;
    check_request(req, filter, classes)?;
    let mut selected = select_with(dir, classes, &req.split, filter, false, progress, stop);
    if stop() {
        return Err(Stopped.into());
    }
    let held = match &req.heldout {
        Some(policy) => Some(frozen_split(dir, &mut selected, &req.split, policy)?),
        None => None,
    };
    run_selected_with(
        dir,
        classes,
        req,
        filter,
        selected,
        held,
        (progress, stop),
        pending,
    )
}

/// The (camera, day) groups of `frames`: the unit a split assigns.
fn groups_of(frames: &[ExportFrame]) -> BTreeSet<Group> {
    frames.iter().map(group_of).collect()
}

/// The group of one frame ([`groups_of`]).
fn group_of(f: &ExportFrame) -> Group {
    (f.rel.camera.clone(), f.rel.date.clone())
}

/// Give each frame its group's split from `splits`; a frame whose group is not there trains.
fn set_splits(frames: &mut [ExportFrame], splits: &BTreeMap<Group, Split>) {
    for f in frames {
        f.split = splits.get(&group_of(f)).copied().unwrap_or(Split::Train);
    }
}

/// Refuse a request that names no format or a filter `classes` cannot satisfy. Called first by
/// [`run_filtered_recorded`], before the walk and before [`heldout::apply`] (which may add days to
/// the held-out list), so a refused request reads and writes nothing, and again by
/// [`run_selected_with`] for callers that selected the frames themselves.
fn check_request(req: &ExportRequest, filter: &ClassFilter, classes: &[String]) -> Result<()> {
    if req.formats.is_empty() {
        bail!("no export format given (yolo, coco, xanylabeling, benchmark)");
    }
    filter.check(classes)
}

/// The split of `selected` by [`heldout::apply`] (the listed days held out, the list grown by an
/// export of the default split): after the walk, under the list's lock for the decision only.
fn frozen_split(
    dir: &Path,
    selected: &mut Selection,
    split: &SplitConfig,
    policy: &HeldoutPolicy,
) -> Result<HeldoutReport> {
    let groups = groups_of(&selected.frames);
    let (splits, report) =
        heldout::apply(dir, &groups, split, policy, std::time::SystemTime::now())?;
    set_splits(&mut selected.frames, &splits);
    if policy.seen.is_none() && heldout::is_default_split(split) {
        selected.warnings.push(
            "the frame lists of past training runs (<training dir>/<run>/data/train.txt, \
             valid.txt) could not all be read, so no camera day was added for a camera with too \
             few held-out days: one of them may have been trained on. Check the training folder, \
             then export again"
                .into(),
        );
    }
    Ok(report)
}

/// [`run_filtered`] of frames selected already ([`reviewed_frames_filtered`]), each with the split
/// it carries: a caller that needs one label snapshot for several exports, or splits of its own
/// (the dataset check, `crate::training::refine`, holds out one fold of camera days per export),
/// selects once and exports a copy each time. `req.split` is not applied here; `filter` is only
/// recorded (and checks the unreviewed X-AnyLabeling frames). Images are hard links (else
/// copies) of the dataset's: nothing here writes to them.
pub fn run_selected(
    dir: &Path,
    classes: &[String],
    req: &ExportRequest,
    filter: &ClassFilter,
    selected: Selection,
) -> Result<ExportReport> {
    run_selected_with(
        dir,
        classes,
        req,
        filter,
        selected,
        None,
        (&|_| {}, &|| false),
        None,
    )
}

/// [`run_selected`], telling `progress` where it is and asking `stop` between two files
/// (`hooks`); `heldout` is what [`frozen_split`] did; `pending` is where the scratch folder is
/// recorded ([`Staging::recorded`]).
#[allow(
    clippy::too_many_arguments,
    reason = "the export's inputs, what the split did, the caller's progress and stop, and where \
              its scratch folder is recorded"
)]
fn run_selected_with(
    dir: &Path,
    classes: &[String],
    req: &ExportRequest,
    filter: &ClassFilter,
    selected: Selection,
    heldout: Option<HeldoutReport>,
    hooks: (ProgressFn<'_>, StopFn<'_>),
    pending: Option<&Path>,
) -> Result<ExportReport> {
    let (progress, stop) = hooks;
    check_request(req, filter, classes)?;
    let mut selected = selected;
    let unreviewed: Vec<(Frame, LabelFile, u32, u32)> =
        if req.include_unreviewed && req.formats.contains(&Format::XAnyLabeling) {
            progress(ExportStep::Queue);
            // A frame sent back to review since the selection read it is exported as selected.
            let taken: BTreeSet<String> = selected.frames.iter().map(|f| f.name.clone()).collect();
            unreviewed_queue_frames(dir, classes, &req.hidden_classes, &mut selected.warnings)
                .into_iter()
                .filter(|(frame, _, _, _)| !taken.contains(&flat_name(&frame.rel)))
                .filter(|(_, labels, _, _)| filter.keeps(&preview(labels)))
                .collect()
        } else {
            Vec::new()
        };
    if selected.frames.is_empty() && unreviewed.is_empty() {
        if selected.lost_frames + selected.unreadable_folders > 0 {
            bail!(
                "nothing could be exported from {}: {}",
                dir.display(),
                selected.warnings.join("; ")
            );
        }
        if selected.filtered_out > 0 {
            bail!(
                "no reviewed frame of {} in {} ({} reviewed frame(s) left out by the class \
                 filter); clear the class filter or review frames of these classes first",
                filter.labels.join(", "),
                dir.display(),
                selected.filtered_out
            );
        }
        bail!(
            "no reviewed frame to export in {}; review frames on the Review tab first (save \
             them as reviewed)",
            dir.display()
        );
    }
    if stop() {
        return Err(Stopped.into());
    }
    let target = prepare_out(dir, &req.out_dir, std::time::SystemTime::now())?;
    let staging = Staging::recorded(&target, pending)?;
    let report = build_export(
        selected,
        &unreviewed,
        classes,
        req,
        filter,
        (&target, &staging.build),
        heldout,
        (progress, stop),
    );
    match report {
        Ok(r) => {
            progress(ExportStep::Publishing);
            staging.publish().map(|()| r)
        }
        Err(e) => {
            staging.discard();
            Err(e)
        }
    }
}

/// Write the export that will be at `out` into the folder `build` ([`Staging`]). Every path a
/// reader of the export sees names `out`.
#[allow(
    clippy::too_many_arguments,
    reason = "the selection, what goes with it, the two folders, the held-out list's report and \
              the progress report"
)]
fn build_export(
    selected: Selection,
    unreviewed: &[(Frame, LabelFile, u32, u32)],
    classes: &[String],
    req: &ExportRequest,
    filter: &ClassFilter,
    (out, build): (&Path, &Path),
    heldout: Option<HeldoutReport>,
    (progress, stop): (ProgressFn<'_>, StopFn<'_>),
) -> Result<ExportReport> {
    let Selection {
        mut frames,
        mut warnings,
        filtered_out,
        lost_frames,
        unreadable_folders,
        ..
    } = selected;
    for f in &mut frames {
        f.floor = req.size_floor;
    }
    let mut r = ExportReport {
        out_dir: out.to_path_buf(),
        formats: req.formats.clone(),
        frames: frames.len(),
        classes: classes.to_vec(),
        unreviewed_frames: unreviewed.len(),
        class_filter: filter.clone(),
        filtered_out,
        lost_frames,
        unreadable_folders,
        size_floor: req.size_floor,
        under_floor: req.size_floor.map(|_| UnderFloor::default()),
        heldout,
        ..ExportReport::default()
    };
    count_frames(&mut r, &frames);
    let writers = formats::plan(req, !frames.is_empty());
    let mut written = Written {
        done: 0,
        of: written_files(&writers, &frames, unreviewed.len(), req.benchmark_split),
        progress,
        stop,
    };
    written.report();
    let dirs = formats::Dirs { out, build };
    for w in writers {
        match w {
            Writer::Images => formats::write_images(dirs, &frames, &mut written)?,
            Writer::Yolo => {
                formats::write_yolo(
                    dirs,
                    &frames,
                    classes,
                    &mut written,
                    (&mut r, &mut warnings),
                )?;
            }
            Writer::Coco => formats::write_coco(dirs, &frames, classes, &mut r)?,
            Writer::XAnyLabeling => {
                formats::write_xany(dirs, (&frames, unreviewed), classes, &mut written, &mut r)?;
            }
            Writer::Benchmark => formats::write_benchmark(
                dirs,
                (&frames, req.benchmark_split),
                classes,
                &mut written,
                (&mut r, &mut warnings),
            )?,
        }
    }
    formats::write_extras(dirs, &frames, req, &mut r)?;
    r.warnings = warnings;
    write_file(&build.join("export.json"), &json_bytes(&r)?)?;
    Ok(r)
}

/// The report's statistics of the exported `frames`: per split, confirmed empty, per class, under
/// the floor (when `r` has one), and the split of every camera day.
fn count_frames(r: &mut ExportReport, frames: &[ExportFrame]) {
    let mut groups: BTreeMap<Group, (Split, usize)> = BTreeMap::new();
    for f in frames {
        match f.split {
            Split::Train => r.train += 1,
            Split::Val => r.val += 1,
        }
        r.empty_confirmed += usize::from(f.labels.empty_confirmed);
        for b in f.boxes() {
            *r.per_class.entry(b.label.clone()).or_default() += 1;
        }
        if let Some(u) = &mut r.under_floor {
            let under = f.placed(|b| f.under_floor(b));
            let side = match f.split {
                Split::Train => &mut u.train,
                Split::Val => &mut u.val,
            };
            for b in &under {
                *side.entry(b.label.clone()).or_default() += 1;
            }
            let labelled = f.boxes().iter().any(|b| !b.difficult);
            u.frames_only += usize::from(!under.is_empty() && !labelled);
        }
        groups
            .entry((f.rel.camera.clone(), f.rel.date.clone()))
            .or_insert((f.split, 0))
            .1 += 1;
    }
    r.splits = groups
        .into_iter()
        .map(|((camera, date), (split, frames))| GroupSplit {
            camera,
            date,
            split,
            frames,
        })
        .collect();
}

/// The files [`build_export`] counts in [`ExportStep::Writing`]: what the `writers` it runs
/// write ([`Writer::files`]).
fn written_files(
    writers: &[Writer],
    frames: &[ExportFrame],
    unreviewed: usize,
    bench: BenchSplit,
) -> usize {
    writers
        .iter()
        .map(|w| w.files(frames, unreviewed, bench))
        .sum()
}

/// The count of [`ExportStep::Writing`], and where the caller's stop is asked.
struct Written<'a> {
    done: usize,
    of: usize,
    progress: ProgressFn<'a>,
    stop: StopFn<'a>,
}

impl Written<'_> {
    fn report(&self) {
        (self.progress)(ExportStep::Writing {
            done: self.done,
            of: self.of,
        });
    }

    /// One more file written; [`Stopped`] when the caller asks to stop.
    fn one(&mut self) -> Result<()> {
        self.done += 1;
        self.report();
        if (self.stop)() {
            return Err(Stopped.into());
        }
        Ok(())
    }
}

/// An unreviewed frame's labels as a save could leave them: pending boxes resolved, training
/// boxes only, without the flagged boxes a reviewer has yet to decide.
fn preview(labels: &LabelFile) -> LabelFile {
    LabelFile {
        boxes: labels
            .boxes
            .iter()
            .filter(|b| !super::needs_decision(b))
            .map(|b| LabelBox {
                state: super::resolve_pending(b),
                ..b.clone()
            })
            .filter(LabelBox::is_training)
            .collect(),
        ..labels.clone()
    }
}

/// The review queue's frames that are not reviewed or skipped, with their labels (saved or
/// pre-filled with the boxes of `classes` not in `hidden`) and size.
fn unreviewed_queue_frames(
    dir: &Path,
    classes: &[String],
    hidden: &[String],
    warnings: &mut Vec<String>,
) -> Vec<(Frame, LabelFile, u32, u32)> {
    let mut out = Vec::new();
    let mut walker = Walker::new(dir);
    for c in super::queue::candidates(dir, super::queue::QueueSource::Queue) {
        let Some(frame) = Frame::resolve_in(&mut walker, &c.rel) else {
            continue;
        };
        let (rec, labels) = match (frame.record(), frame.labels()) {
            (Ok(r), Ok(l)) => (r, l),
            (Err(e), _) | (_, Err(e)) => {
                warnings.push(format!("{}: {e:#}; left out", c.rel));
                continue;
            }
        };
        let labels = match labels {
            Some(l) if l.status != Status::Unreviewed => continue,
            Some(l) => l,
            None => super::prefill(&rec, classes, hidden),
        };
        out.push((frame, labels, rec.width, rec.height));
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
