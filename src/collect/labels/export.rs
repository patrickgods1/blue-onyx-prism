//! Exports of the reviewed frames (`POST /v1/review/export`): YOLO txt (`labels/<split>/*.txt`,
//! `classes.txt`, `data.yaml`), COCO instances JSON (`annotations/instances_<split>.json`),
//! X-AnyLabeling JSON (`xanylabeling/`) and a benchmark `dir:` set (`benchmark/images/` +
//! `benchmark/manifest.json`, tags `<scene>`, `camera:<c>`, `date:<d>`, `split:<s>`,
//! `bucket:<b>` and `hard-negative` for a frame confirmed empty). Only reviewed frames are
//! exported (X-AnyLabeling may add the queue's unreviewed frames, pre-filled, unchecked).
//!
//! Parts: the split into training and held-out frames in [`split`], which frames are exported in
//! [`select`], the files that tell a training run more than the boxes (`ignore.json`, `frames.json`)
//! in [`notes`], the builders and writers of each format in [`formats`], the folder an export is built
//! in until it is whole in [`staging`], its files synced to the disk before that folder takes its place
//! in [`durable`]. The request, the report and the export itself are here.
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
//! Pure builders ([`yolo_txt`], [`coco_json`], [`benchmark_manifest`], [`ignore_file`],
//! [`frame_notes`]) plus
//! [`run`], which exports into an empty or new folder, or a new `export-<UTC time>` folder inside a
//! non-empty one, never into the dataset (images hard-linked, else copied). An export appears
//! whole or not at all, since a part of one reads as a valid folder (its `classes.txt`, without
//! its `ignore.json`, teaches unsure objects as background): see [`Staging`].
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

use super::super::layout::{self, Rel};
use super::super::record::Bucket;
use super::heldout::{self, HeldoutPolicy, HeldoutReport};
use super::{Frame, LabelBox, LabelFile, SizeFloor, clamp_box, spots};
use anyhow::{Context, Result, bail};
use formats::Writer;
use select::{preview, select_with, unreviewed_queue_frames};
use serde::{Deserialize, Serialize};
use split::{groups_of, set_splits};
use staging::{Staging, prepare_out};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

mod durable;
mod formats;
mod notes;
mod select;
mod split;
mod staging;

pub(crate) use durable::sync_tree;
pub use formats::{benchmark_manifest, coco_json, yolo_txt};
pub use notes::{
    FRAMES_FILE, FRAMES_VERSION, FrameNotes, HARD_NEGATIVES_FILE, IGNORE_FILE, IGNORE_VERSION,
    IgnoreBox, IgnoreFile, frame_notes, ignore_file,
};
pub use select::{
    ClassFilter, FloorCounts, Selection, floor_counts, reviewed_frames, reviewed_frames_filtered,
    reviewed_snapshot,
};
pub use split::{
    DEFAULT_HOLDOUT_FRACTION, Group, Split, SplitConfig, assign_splits, group_hash, hash_heldout,
};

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

    /// Every training box, the size floor regardless (the X-AnyLabeling files: an import makes the file
    /// the frame's labels, so a box left out there would be lost), clamped to the frame, empty ones left
    /// out.
    pub fn training_boxes(&self) -> Vec<&LabelBox> {
        self.placed(LabelBox::is_training)
    }

    /// Ignore regions ([`LabelBox::is_ignore`], and the training boxes under the size floor),
    /// clamped to the frame, empty ones left out.
    pub fn ignore_boxes(&self) -> Vec<&LabelBox> {
        self.placed(|b| b.is_ignore() || self.under_floor(b))
    }

    /// The parked spots of a frame whose training boxes all come from one, sorted; empty for any
    /// other frame. A box a reviewer moved or gave another class since
    /// ([`LabelBox::relabelled_from`]) is the reviewer's box.
    pub fn parked_spots(&self) -> Vec<String> {
        let keys: Option<BTreeSet<String>> = self
            .boxes()
            .into_iter()
            .map(|b| {
                let mark = b.auto.parked.as_ref().filter(|_| {
                    b.reason.as_deref() == Some(spots::PARKED_REASON)
                        && b.orig_bbox.is_none()
                        && b.relabelled_from().is_none()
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
    /// ([`super::prefill()`]).
    pub hidden_classes: Vec<String>,
    /// `collect.size_floor`: training boxes under it are exported as ignore regions
    /// ([`ExportFrame::under_floor`]; the X-AnyLabeling files keep them as they are). None = off,
    /// the export as before.
    pub size_floor: Option<SizeFloor>,
    /// The camera days held out for good ([`heldout`]): read, and grown by an export of the
    /// default split that names no class. None = the split alone, the list untouched (every export but the Dataset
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
    /// The finished export to the disk ([`durable::sync_tree`]), then into place
    /// ([`Staging::publish`]).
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
        Some(policy) => Some(frozen_split(
            dir,
            &mut selected,
            &req.split,
            filter,
            policy,
        )?),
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
        true,
    )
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
/// export that may add days ([`heldout::adds_days`]) and could list every folder): after the walk, under
/// the list's lock for the decision only. An export that may not add days counts no listed day
/// without a frame ([`Selection::label_days`]): that is there to keep others from being added in its place.
fn frozen_split(
    dir: &Path,
    selected: &mut Selection,
    split: &SplitConfig,
    filter: &ClassFilter,
    policy: &HeldoutPolicy,
) -> Result<HeldoutReport> {
    let groups = groups_of(&selected.frames);
    let adds_days = heldout::adds_days(split, filter);
    let growth = match &policy.seen {
        // Shown with a class filter only: other split settings report no camera as short.
        _ if !adds_days => heldout::Growth::Nothing(
            "an export with a class filter adds no camera day to those held out for good",
        ),
        _ if selected.unreadable_folders > 0 => heldout::Growth::Nothing(
            "folders of the dataset could not be listed and may hold days of this camera that are held \
             out, so no day was added; export again once they can be read",
        ),
        Some(seen) => heldout::Growth::Unseen(seen),
        None => heldout::Growth::RunsUnread,
    };
    let none = BTreeSet::new();
    let label_days = if adds_days {
        &selected.label_days
    } else {
        &none
    };
    let (splits, report) = heldout::apply(
        dir,
        &groups,
        label_days,
        split,
        growth,
        std::time::SystemTime::now(),
    )?;
    set_splits(&mut selected.frames, &splits);
    if selected.unreadable_folders > 0 && adds_days {
        selected.warnings.push(format!(
            "{} folder(s) of the dataset could not be listed, so no camera day was added to those held \
             out for good: days held out already may be in them. Export again once they can be read",
            selected.unreadable_folders
        ));
    }
    if policy.seen.is_none() && adds_days {
        selected.warnings.push(
            "the list of training runs (<training dir>/runs.json), their frame lists \
             (<run>/data/train.txt, valid.txt) or the exports a queued run will train on could not \
             all be read, so no camera day was added for a camera with too few held-out days: one of \
             them may have been trained on. The log names what could not be read; put that right, \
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
/// copies) of the dataset's: nothing here writes to them. The files are not synced to the disk
/// ([`durable`]): this is for a job's own work folder, which goes after a crash.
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
        false,
    )
}

/// [`run_selected`], telling `progress` where it is and asking `stop` between two files
/// (`hooks`); `heldout` is what [`frozen_split`] did; `pending` is where the scratch folder is
/// recorded ([`Staging::recorded`]); `lasting` syncs the export before and after it takes its place
/// ([`durable`]).
#[allow(
    clippy::too_many_arguments,
    reason = "the export's inputs, what the split did, the caller's progress and stop, where its \
              scratch folder is recorded, and whether it must outlive a power cut"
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
    lasting: bool,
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
    )
    .and_then(|r| {
        progress(ExportStep::Publishing);
        if lasting {
            durable::sync_tree(&staging.build, stop)?;
        }
        Ok(r)
    });
    match report {
        Ok(r) => {
            staging.publish()?;
            if lasting {
                durable::sync_dir(staging.published_in());
            }
            Ok(r)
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
    notes::write_extras(dirs, &frames, req, &mut r)?;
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
