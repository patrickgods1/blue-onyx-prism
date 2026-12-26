//! Dataset assembly: review exports (YOLO layout) plus an optional public subset in, the
//! trainer's input out (docs/training/export.md "Dataset").
//!
//! 1. **Read** ([`read_export`], [`read_public_set`]): class list, frames with their boxes
//!    (normalized YOLO boxes), scene, camera and day. Two export layouts are read:
//!    - the Review tab's export (`src/collect/labels/export.rs`): `images/{train,val}/`,
//!      `labels/{train,val}/`, `classes.txt`, flat names `<scene>.<camera>.<date>.<stem>.jpg`;
//!      its `val` split is already held out by whole camera days, so it becomes the held-out set
//!      (an export with no `val` frame, such as one camera on one day, is held out here instead);
//!    - a flat YOLO folder: `images/` (or the folder itself), `labels/` (or `<stem>.txt` beside
//!      the image), `classes.txt` or `data.yaml`, optional `test.txt` / `heldout.txt` listing
//!      held-out images; scene / camera / date tags from a `manifest.json` (benchmark format) when
//!      there is one.
//!
//!    A missing label file means "no objects" (the Ultralytics convention), except in a review
//!    export, which writes one per image. A file or folder that is there and cannot be read stops
//!    the read and is named, a list of held-out images that is no UTF-8 text too: never taken for
//!    one that is not there. `ignore.json`
//!    ([`IgnoreFile`]) lists real objects not to train on (unsure, too small) and the frames with
//!    nothing but parked-spot boxes; no file = none. `frames.json` ([`FrameNotes`]) names the
//!    frames confirmed empty or accepted in bulk and the Review queue's random picks (held out,
//!    they are scored apart, [`HELDOUT_RANDOM`]), and `hard_negatives.json` the rejected boxes,
//!    whichever formats the export wrote.
//! 2. **Plan** ([`plan`], pure): map the classes onto the run's class list (renames, drops);
//!    drop the copies of a frame that several exports hold (a held-out copy wins); hold out review
//!    frames by whole camera days (unless the exports already did; one camera day: frame by frame,
//!    with a warning; a camera day of [`Options::frozen_heldout`] is held out whatever split an
//!    older export gave it, and so is one the exports disagree about, [`DisputedDay`]) from
//!    **every** review frame, before any filter, so runs with other scene
//!    filters are benchmarked on the same frames ([`Plan::heldout_fingerprint`]); judge the size
//!    floor regions of the train / valid frames again at the run's input ([`restore_floor`]: one
//!    not under the export's floor there is a box again) and compare the exports' floors
//!    ([`floor_warnings`]); then filter the train / valid pool by scene
//!    ([`SceneFilter`]), handle its frames with ignore regions ([`IgnoreMode`]; no trainer here
//!    can leave a region out of its loss: by default a frame with a box of the run's classes
//!    trains with the region as background and a frame of nothing but regions is left out, never
//!    as a negative; [`IgnoreMode::DropFrame`] leaves every such frame out; validation never holds
//!    one, so one on a camera day validated on leaves both sides; the held-out set keeps them, with
//!    the regions `ignore` in its manifest) and, in [`Excluded::DropFrame`] mode, its frames with
//!    boxes of untrained labels; cap the frames with nothing but parked-spot boxes at
//!    [`PARKED_CAP`] per spot (the same crop again and again would dominate training), then, of
//!    the rest, the frames whose every box of the run's classes lies at a static spot (found by
//!    geometry over the train / valid pool's own frames, [`statics`]) at [`Options::static_cap`]
//!    per spot and class, kept across scenes and days ([`over_static_cap`]); held-out frames are
//!    never capped; keep about
//!    `negative_share` frames without objects in training (frames a reviewer confirmed empty or
//!    rejected a box on first), take a
//!    validation split of `val_share` of the review training frames as whole camera days
//!    ([`valid`], never a class's last training box, more days for a class short of its floor of
//!    validation boxes; the positives that leave with a validated
//!    day for their ignore regions no longer count for the negatives, which are trimmed to
//!    match), and repeat the review frames
//!    `oversample` times when public frames are mixed in. Public frames are only ever trained on.
//!    Seeded choices rank a frame by its path relative to its source folder, so the plan is the
//!    same wherever the folders are (reproducible runs). Step 7, opt-in ([`Balance`],
//!    [`balance`]): repeat the training frames
//!    of rare classes / scenes / cameras / camera days (and optionally drop frames of dominant
//!    ones); validation and held-out frames are never balanced.
//! 3. **Write** ([`write`]): `images/` + `labels/` (hard links, else copies; file names by
//!    [`names`], `s<source>-<file name>` cut to 120 bytes in the stem only), `classes.txt`,
//!    `train.txt` / `valid.txt`, `data.yaml` (Ultralytics), `train.coco.json` /
//!    `valid.coco.json` (category ids 0..C-1, for RF-DETR and transformers), the held-out set as
//!    a benchmark `dir:` set (`heldout/`, every scene, tagged by [`heldout_tags`]),
//!    `dataset.json` (what went in, for provenance) and [`IMAGE_SOURCES_FILE`] (the source of
//!    each image in `images/`).
//!
//! [`inventory`] counts the boxes per class and scene of the sources (the class picker).
//!
//! The parts, their items re-exported here for the callers outside:
//! - `read`: step 1;
//! - `plan`: step 2, with `heldout` (the held-out frames), `floor` (the size floors at the run's
//!   input), `caps` (the parked cap and the static cap), [`valid`] (the validation days) and
//!   [`balance`];
//! - `write`: step 3, with `image_files` (links, copies, downscaled images), [`names`] (the file
//!   names), `tags` (the held-out tags) and [`reuse`] (images linked from an identical dataset);
//! - `prepared`: what is read back of a written dataset;
//! - `scope`: the choices [`SceneFilter`], [`Excluded`] and [`IgnoreMode`]; `inventory`: the class
//!   picker's counts.
//!
//! This file has what they share: the frames of a source ([`Source`], [`Frame`]), a run's
//! [`Options`], its [`Plan`] with the [`Stats`], and the keys and ranks of the seeded choices.
//!
//! [`IgnoreFile`]: crate::collect::labels::export::IgnoreFile
//! [`FrameNotes`]: crate::collect::labels::export::FrameNotes
//! [`plan`]: plan()
//! [`restore_floor`]: floor::restore_floor
//! [`floor_warnings`]: floor::floor_warnings
//! [`statics`]: crate::collect::labels::statics
//! [`over_static_cap`]: caps::over_static_cap
//! [`write`]: write()
//! [`inventory`]: inventory()

use crate::collect::labels::SizeFloor;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub mod balance;
mod caps;
mod floor;
mod heldout;
mod image_files;
mod inventory;
pub mod names;
mod plan;
mod prepared;
mod read;
pub mod reuse;
mod scope;
mod tags;
mod valid;
mod write;

pub use balance::{Balance, BalanceAxis, BalanceCounts, BalanceReport};
pub use caps::{StaticCap, static_cap_clause, static_cap_idle_note, static_cap_note};
pub use floor::at_run_input;
pub use image_files::{PREPARED_JPEG_QUALITY, jpeg_without_end, prepare_image, prepared_size};
pub use inventory::{ClassCount, SceneCounts, inventory};
pub use plan::{background_warning, plan};
pub use prepared::{
    IMAGE_SOURCES_FILE, Prepared, SeenSources, SourceSummary, read_heldout_fingerprint,
    read_image_sources, read_prepared, read_summary_sources, seen_sources,
};
pub use read::{MAX_FRAMES, parse_labels, read_classes, read_export, read_public_set};
pub use scope::{Excluded, IgnoreMode, SceneFilter};
pub use tags::{
    CellTag, HELDOUT_ALL, HELDOUT_CAM, HELDOUT_CAMSCENE, HELDOUT_IN_SCOPE, HELDOUT_RANDOM,
    HELDOUT_TAG, cell_tag, heldout_tags, is_cell_tag,
};
pub use valid::{VALID_CLASS_FLOORS, valid_groups_text};
pub use write::{OWN_FRAMES_LICENSE, Reused, Summary, check_empty, write, write_reusing};

/// A box, normalized to the image (YOLO: center, size).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct YoloBox {
    pub class: String,
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

/// Where a source put a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SplitHint {
    /// The source says nothing: the plan decides.
    None,
    Train,
    /// Held out by the source (the review export's `val`, a `test.txt`).
    Heldout,
}

/// One image of a source.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Frame {
    pub image: PathBuf,
    pub boxes: Vec<YoloBox>,
    /// Real objects not to train on (`ignore.json`): not in `boxes`, so the frame trains with them
    /// as background or not at all ([`IgnoreMode`]), never validates, and they are `ignore` when
    /// the frame is benchmarked.
    pub ignore: Vec<YoloBox>,
    /// Indices into `ignore` of the regions the export's size floor made ([`IgnoreBox::size_floor`],
    /// [`Source::size_floor`]): training boxes a run at a larger input may give back
    /// ([`Options::imgsz`]).
    ///
    /// [`IgnoreBox::size_floor`]: crate::collect::labels::export::IgnoreBox::size_floor
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub floor_regions: Vec<usize>,
    /// `day`, `night` or `ir`; None = unknown.
    pub scene: Option<String>,
    pub camera: String,
    /// `YYYY-MM-DD` or `unknown`.
    pub day: String,
    pub split: SplitHint,
    /// Confirmed empty by the reviewer (a hard negative).
    pub hard_negative: bool,
    /// A reviewer rejected a box of a model or labeler here ([`read_rejected`]): a frame the model
    /// is known to get wrong, the most useful kind of negative.
    ///
    /// [`read_rejected`]: read::read_rejected
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub human_rejected: bool,
    /// Accepted in bulk ([`FrameNotes::bulk_accepted`]): nobody looked at this frame on its own.
    ///
    /// [`FrameNotes::bulk_accepted`]: crate::collect::labels::export::FrameNotes::bulk_accepted
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub bulk_accepted: bool,
    /// A random pick of the Review queue ([`FrameNotes::random_pick`]): reviewed because its slot
    /// came up, whatever it shows. Held out, it is also tagged [`HELDOUT_RANDOM`]; never part of
    /// the held-out fingerprint.
    ///
    /// [`FrameNotes::random_pick`]: crate::collect::labels::export::FrameNotes::random_pick
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub random_pick: bool,
    /// `(width, height)` when the source knows it.
    pub size: Option<(u32, u32)>,
    /// The parked spots of a frame with nothing but parked-spot boxes ([`IgnoreFile::parked`]).
    ///
    /// [`IgnoreFile::parked`]: crate::collect::labels::export::IgnoreFile::parked
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub parked: Vec<String>,
}

/// A public dataset mixed in (never held out, never oversampled).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Public {
    pub id: String,
    pub license: String,
}

/// One input of a run.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Source {
    pub dir: PathBuf,
    pub public: Option<Public>,
    pub classes: Vec<String>,
    pub frames: Vec<Frame>,
    /// Problems that did not stop the read ([`source_warnings`]).
    pub warnings: Vec<String>,
    /// The folder says which frames were accepted in bulk ([`FRAMES_FILE`]); exports of older
    /// versions do not.
    ///
    /// [`FRAMES_FILE`]: crate::collect::labels::export::FRAMES_FILE
    pub notes_known: bool,
    /// The size floor the export applied ([`IgnoreFile::size_floor`]); None = none (or not a
    /// review export of this version).
    ///
    /// [`IgnoreFile::size_floor`]: crate::collect::labels::export::IgnoreFile::size_floor
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_floor: Option<SizeFloor>,
}

/// The warnings of the read of `sources`, for the preview and the written dataset alike: a folder
/// ticked twice says its own once.
pub(crate) fn source_warnings(sources: &[Source]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for w in sources.iter().flat_map(|s| &s.warnings) {
        if !out.contains(w) {
            out.push(w.clone());
        }
    }
    out
}

/// Unknown camera / day.
pub const UNKNOWN: &str = "unknown";
const SCENES: [&str; 3] = ["day", "night", "ir"];

/// Most frames with nothing but parked-spot boxes kept per spot, for training and validation.
pub const PARKED_CAP: usize = 20;

fn stem(p: &Path) -> String {
    p.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// One `from=to` class merge (CLI `--rename`, the Train tab's Merge classes): both sides trimmed,
/// `from` not empty, an empty `to` drops the label.
pub(crate) fn parse_rename(s: &str) -> Result<(String, String), String> {
    s.split_once('=')
        .map(|(a, b)| (a.trim().to_string(), b.trim().to_string()))
        .filter(|(a, _)| !a.is_empty())
        .ok_or_else(|| format!("'{s}' is not from=to"))
}

/// How a run assembles its data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Options {
    /// The run's classes in head order; None = every class of the sources (after `rename`), in
    /// first-seen order.
    pub classes: Option<Vec<String>>,
    /// Label renames (`motorbike` -> `motorcycle`); an empty target drops the label.
    #[serde(default)]
    pub rename: BTreeMap<String, String>,
    /// Scenes of the train / valid frames (the held-out frames keep every scene).
    #[serde(default)]
    pub scene: SceneFilter,
    /// What a train / valid frame with a box of an untrained label becomes.
    #[serde(default)]
    pub excluded: Excluded,
    /// What a train / valid frame with ignore regions becomes (`training.ignore`).
    #[serde(default)]
    pub ignore: IgnoreMode,
    pub negative_share: f32,
    pub heldout_share: f32,
    /// Share of the training frames used for validation (checkpoint choice), at least one.
    pub val_share: f32,
    /// Smallest validation split wanted (capped at a quarter of the candidates): a 10% share of a
    /// small pool is too few frames to choose a checkpoint on.
    #[serde(default = "default_min_valid")]
    pub min_valid: usize,
    pub oversample: u32,
    pub seed: u64,
    /// Step 7 (off by default: the plan of older versions).
    #[serde(default, skip_serializing_if = "Balance::is_off")]
    pub balance: Balance,
    /// The static cap (step 5): most train / valid frames kept per static spot of those showing
    /// nothing but objects at static spots ([`statics`]); None or 0 = off.
    ///
    /// [`statics`]: crate::collect::labels::statics
    #[serde(default = "default_static_cap")]
    pub static_cap: Option<usize>,
    /// The run's input size (its recipe's `imgsz`): a size floor region of a train / valid frame is
    /// judged again at it ([`restore_floor`]). None = not known (`train prepare` without a model):
    /// the plan only warns.
    ///
    /// [`restore_floor`]: floor::restore_floor
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imgsz: Option<u32>,
    /// `collect.size_floor` now, to compare each export's floor with ([`floor_warnings`]); None =
    /// no comparison (the floor is off, or a caller that does not say).
    ///
    /// [`floor_warnings`]: floor::floor_warnings
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_floor: Option<SizeFloor>,
    /// The `camera/day` keys of the folder under review's `heldout-days.json`
    /// ([`crate::collect::labels::heldout`]): a review frame of one is held out even when an
    /// older export put it in its train split (step 3). Empty = none listed, or no folder.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub frozen_heldout: BTreeSet<String>,
    /// The short side the train / valid images are written at ([`prepare_image`], the recipe's
    /// `TrainRecipe::prepared_short_side`): a larger one is downscaled, a smaller or equal one
    /// linked as it is. The held-out frames always stay full size (the benchmark scores them like
    /// a camera's). None = every image linked as it is (`train prepare`, which names no model).
    /// Recorded at the top of `dataset.json` ([`Summary::prepared_short_side`]).
    #[serde(default, skip_serializing)]
    pub prepared_short_side: Option<u32>,
}

/// Default `Options.min_valid`.
pub const MIN_VALID: usize = 50;

fn default_min_valid() -> usize {
    MIN_VALID
}

/// Default `Options.static_cap`: [`PARKED_CAP`].
pub fn default_static_cap() -> Option<usize> {
    Some(PARKED_CAP)
}

impl Default for Options {
    fn default() -> Self {
        Self {
            classes: None,
            rename: BTreeMap::new(),
            scene: SceneFilter::ALL_SCENES,
            excluded: Excluded::Background,
            ignore: IgnoreMode::Background,
            negative_share: super::config::DEFAULT_NEGATIVE_SHARE,
            heldout_share: super::config::DEFAULT_HELDOUT_SHARE,
            val_share: 0.1,
            min_valid: MIN_VALID,
            oversample: super::config::DEFAULT_OVERSAMPLE,
            seed: 0,
            balance: Balance::default(),
            static_cap: default_static_cap(),
            imgsz: None,
            size_floor: None,
            frozen_heldout: BTreeSet::new(),
            prepared_short_side: None,
        }
    }
}

/// A frame of a source: `(source index, frame index)`.
pub type FrameRef = (usize, usize);

/// What goes where, and why.
#[derive(Debug, Clone, PartialEq, Serialize, Default)]
pub struct Plan {
    pub classes: Vec<String>,
    /// Training frames and how often each repeats.
    pub train: Vec<(FrameRef, u32)>,
    pub valid: Vec<FrameRef>,
    pub heldout: Vec<FrameRef>,
    /// Hex SHA-256 of the sorted held-out frame keys, a frame's ignore regions part of its key:
    /// runs with the same value were benchmarked on the same frames, scored the same way
    /// (whatever their scene filter). The class list plays no part. A frame without regions keeps
    /// the key it always had, so such a set compares with runs of older versions.
    pub heldout_fingerprint: String,
    pub stats: Stats,
    pub warnings: Vec<String>,
    /// What balancing did (None when off).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub balance: Option<BalanceReport>,
}

/// Counts of a plan.
#[derive(Debug, Clone, PartialEq, Serialize, Default)]
pub struct Stats {
    pub frames_read: usize,
    /// Train / valid frames left out by the scene filter.
    pub scene_filtered: usize,
    /// Train / valid frames left out for a box of an untrained label ([`Excluded::DropFrame`]).
    pub excluded_frames: usize,
    /// Train / valid frames left out for ignore regions ([`Frame::ignore`]): every such frame with
    /// [`IgnoreMode::DropFrame`], else `ignore_only + ignore_valid_day`.
    #[serde(skip_serializing_if = "is_zero")]
    pub ignore_frames: usize,
    /// [`IgnoreMode::Background`]: frames with ignore regions and no box of the run's classes, left
    /// out (neither a positive nor a negative).
    #[serde(skip_serializing_if = "is_zero")]
    pub ignore_only: usize,
    /// [`IgnoreMode::Background`]: frames with ignore regions on camera days validated on, left out
    /// of both (validation cannot ignore a region; the day belongs to validation).
    #[serde(skip_serializing_if = "is_zero")]
    pub ignore_valid_day: usize,
    /// [`IgnoreMode::Background`]: training frames trained with an unlabelled object (their ignore
    /// regions as background), repeats counted once.
    #[serde(skip_serializing_if = "is_zero")]
    pub ignore_kept: usize,
    /// [`IgnoreMode::Background`]: the regions of those frames per class (renamed like the boxes;
    /// a label renamed to nothing keeps its own name: the object is just as real).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub ignore_boxes_background: BTreeMap<String, usize>,
    /// Size floor regions of the train and validation frames that are not under the export's
    /// floor at the run's input ([`Options::imgsz`] above the floor's): given back as boxes of their
    /// label (mapped through the run's classes like any box), per label renamed like the boxes (a
    /// label renamed to nothing keeps its own name).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub floor_restored: BTreeMap<String, usize>,
    /// Of `negatives_dropped`, training negatives left out because positives with ignore regions
    /// left for their validation day ([`Self::ignore_valid_day`]) after the negative target was set
    /// from them: the target counts the positives that train.
    #[serde(skip_serializing_if = "is_zero")]
    pub negatives_trimmed: usize,
    pub negatives_dropped: usize,
    /// Boxes dropped per label not in the class list.
    pub boxes_dropped: BTreeMap<String, usize>,
    /// Training boxes per class (repeats counted once).
    pub train_boxes: BTreeMap<String, usize>,
    pub train_positives: usize,
    pub train_negatives: usize,
    pub public_frames: usize,
    /// `camera/day` groups held out by the plan (empty when the source chose).
    pub heldout_groups: Vec<String>,
    /// `camera/day` groups validated on, each whole and sorted (empty when validation fell back
    /// to the frame split, see [`valid`]).
    pub valid_groups: Vec<String>,
    /// Validation boxes per class of the run (classes without any left out).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub valid_boxes: BTreeMap<String, usize>,
    /// Review frames held out for a camera day of [`Options::frozen_heldout`] that their export
    /// put in its train split (an export older than the day's listing).
    #[serde(skip_serializing_if = "is_zero")]
    pub frozen_moved: usize,
    /// Review frames held out only because their camera day is one of `disputed_days`: their export
    /// does not hold them out.
    #[serde(skip_serializing_if = "is_zero")]
    pub disputed_moved: usize,
    /// The camera days the exports disagree about, sorted by `day`: used for testing only. Without
    /// those of [`Options::frozen_heldout`] (`frozen_moved` counts them).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub disputed_days: Vec<DisputedDay>,
    /// Training frames the balance cap left out ([`Balance::cap_dominant`]).
    #[serde(skip_serializing_if = "is_zero")]
    pub balance_dropped: usize,
    /// Train / valid frames left out over the cap per parked spot ([`PARKED_CAP`]).
    #[serde(skip_serializing_if = "is_zero")]
    pub parked_capped: usize,
    /// Train / valid frames showing nothing but objects at static spots left out over
    /// [`Options::static_cap`] per spot and class.
    #[serde(skip_serializing_if = "is_zero")]
    pub static_capped: usize,
    /// Static spots found in the train / valid pool (0 with the cap off).
    #[serde(skip_serializing_if = "is_zero")]
    pub static_spots: usize,
    /// The (spot, class) quotas with frames showing nothing but static objects, most such frames
    /// first.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub static_caps: Vec<StaticCap>,
    /// Boxes per class (the run's) on the frames the static cap left out: what the warnings of a
    /// class with few or no training boxes name.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub static_capped_boxes: BTreeMap<String, usize>,
    /// Copies of a frame several exports hold, left out ([`frame_identity`]).
    ///
    /// [`frame_identity`]: heldout::frame_identity
    #[serde(skip_serializing_if = "is_zero")]
    pub duplicates_dropped: usize,
    /// Of `train_negatives`, frames a reviewer confirmed empty or rejected a box on.
    #[serde(skip_serializing_if = "is_zero")]
    pub hard_negatives: usize,
}

impl Stats {
    /// Whether the camera day of `f` is one of `disputed_days`.
    fn on_disputed_day(&self, f: &Frame) -> bool {
        !self.disputed_days.is_empty()
            && self
                .disputed_days
                .binary_search_by(|d| d.day.cmp(&group_key(f)))
                .is_ok()
    }

    /// Whether `f` is held out only for its disputed day ([`Self::disputed_moved`]).
    fn moved_by_dispute(&self, f: &Frame) -> bool {
        f.split != SplitHint::Heldout && self.on_disputed_day(f)
    }
}

/// A camera day two exports disagree about ([`disputed_days`]): one holds frames of it out, another
/// has other frames of it for training. Frames of one day are near copies, so a run that trained on
/// some and was tested on the others would score too high.
///
/// [`disputed_days`]: heldout::disputed_days
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DisputedDay {
    /// `camera/day`.
    pub day: String,
    /// The exports that hold frames of it out, as indices into the run's sources (`sources` in
    /// `dataset.json`).
    pub testing_in: Vec<usize>,
    /// The exports with frames of it they have for training (an export can be on both sides).
    pub training_in: Vec<usize>,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// SHA-256 of `seed` and `key` as a number (the first 8 bytes of SHA-256(`seed:key`), big-endian),
/// for deterministic choices: held-out and validation days, balancing, and the dataset check's
/// folds ([`crate::training::refine::folds`]). Pinned by a test: a change reshuffles every split.
pub(crate) fn seeded_rank(seed: u64, key: &str) -> u64 {
    use sha2::Digest;
    let d = sha2::Sha256::digest(format!("{seed}:{key}").as_bytes());
    let mut b = [0u8; 8];
    for (o, i) in b.iter_mut().zip(d.iter()) {
        *o = *i;
    }
    u64::from_be_bytes(b)
}

/// `n x share`, rounded.
fn share_of(n: usize, share: f32) -> usize {
    super::estimate::to_u64(n as f64 * f64::from(share))
        .try_into()
        .unwrap_or(usize::MAX)
}

/// The boxes of `f` in the run's classes (renamed; others dropped and counted).
pub fn mapped_boxes<'a>(
    f: &'a Frame,
    opts: &'a Options,
    classes: &'a [String],
) -> impl Iterator<Item = (usize, &'a YoloBox)> + 'a {
    mapped(&f.boxes, opts, classes)
}

/// `boxes` in the run's classes (renamed; others dropped), with their class index.
fn mapped<'a>(
    boxes: &'a [YoloBox],
    opts: &'a Options,
    classes: &'a [String],
) -> impl Iterator<Item = (usize, &'a YoloBox)> + 'a {
    boxes.iter().filter_map(move |b| {
        let name = opts.rename.get(&b.class).unwrap_or(&b.class);
        classes.iter().position(|c| c == name).map(|i| (i, b))
    })
}

/// The stable identity of a frame for the plan's seeded choices: its image path relative to its
/// source folder, with `/` separators. Never the absolute path: the plan must not change when
/// the export folder moves (or a test runs in a fresh temporary folder), so that a run is
/// reproducible.
fn frame_key(s: &Source, f: &Frame) -> String {
    let rel = f.image.strip_prefix(&s.dir).unwrap_or(&f.image);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// The `camera/day` group of a frame (held-out and validation splits).
fn group_key(f: &Frame) -> String {
    format!("{}/{}", f.camera, f.day)
}

/// Boxes per run class of `f`.
fn class_boxes(f: &Frame, opts: &Options, classes: &[String]) -> Vec<usize> {
    let mut n = vec![0usize; classes.len()];
    for (i, _) in mapped_boxes(f, opts, classes) {
        if let Some(c) = n.get_mut(i) {
            *c += 1;
        }
    }
    n
}

/// The frames of a plan's sources by [`FrameRef`]. [`plan`] builds one over the sources as read
/// (held-out split) and another over the sources at the run's input ([`restore_floor`]), on
/// purpose: every step after the held-out split reads the latter.
///
/// [`plan`]: plan()
/// [`restore_floor`]: floor::restore_floor
#[derive(Debug, Clone, Copy)]
struct Frames<'a> {
    sources: &'a [Source],
}

impl<'a> Frames<'a> {
    fn frame(&self, r: FrameRef) -> Option<&'a Frame> {
        self.sources.get(r.0)?.frames.get(r.1)
    }

    /// [`frame_key`], or empty for a reference to no frame.
    fn key(&self, r: FrameRef) -> String {
        self.sources
            .get(r.0)
            .zip(self.frame(r))
            .map(|(s, f)| frame_key(s, f))
            .unwrap_or_default()
    }

    /// The frame `r`, which a plan must refer to.
    fn planned(&self, r: FrameRef) -> Result<&'a Frame> {
        self.frame(r)
            .ok_or_else(|| anyhow::anyhow!("plan refers to a missing frame {r:?}"))
    }
}

#[cfg(test)]
mod tests;
