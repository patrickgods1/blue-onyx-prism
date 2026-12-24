//! Review labels of a collected frame: `<stem>.labels.json` beside its sidecar (schema
//! [`LABELS_VERSION`], `docs/reference/file-formats.md` "Label file (version 1)"). Pure parts: the pre-fill from the
//! sidecar ([`prefill`]; boxes of unwanted classes, [`wanted_class`], left out), the save-time
//! normalisation ([`normalize`]: clamping, pending boxes
//! resolved, class check) and the merge of later proposals such as auto-labeler boxes
//! ([`merge_proposals`]), whether the auto-labeler's triage alone settles a frame
//! ([`auto_accept_eligible`]), and which boxes a labelers run set aside
//! ([`LabelBox::is_dismissed`]). IO: [`Frame::resolve`], [`Frame::resolve_in`] on a walk (every frame reference goes through
//! [`super::layout::parse_rel`] / [`super::layout::resolve`]), [`read`], [`revision`] and the
//! atomic writes under one process-wide lock ([`write`], [`update`], and [`write_checked`], which replaces
//! a whole file and never loses one it could not read). The
//! review queue is in [`queue`] (its default order, Recommended, in [`recommend`]), with a background index of it for the Review tab in [`index`], the bulk accept and the low-score and unwanted-class rejects in
//! [`bulk`], the YOLO / COCO / benchmark exporters in [`export`] (the camera days held out for good
//! in [`heldout`]), the X-AnyLabeling interop in
//! [`xany`], the repeat detections of fixed cameras (spot matching, per-camera history) in
//! [`repeats`], the rejected and parked spots a labelers run remembers in [`spots`], the duplicate
//! boxes on one object (stacks, overlaps) in [`stacks`], the static spots of fixed cameras (the
//! same object labelled at one place on many frames) in [`statics`], the stored suggestions for
//! overlapping boxes in [`overlaps`] and those of the dataset check in [`refine`]; the images no
//! frame of the layout names (for the Review tab's Rescan folder) in [`strays`]. The cover rule both a
//! missing-label run and the dataset check use ([`covers`], [`unjudged_reject`]) is here.

pub mod bulk;
pub mod export;
pub mod heldout;
pub mod index;
pub mod need;
pub mod overlaps;
pub mod queue;
pub mod recall;
pub mod recommend;
pub mod refine;
pub mod repeats;
pub mod spots;
pub mod stacks;
pub mod statics;
pub mod strays;
pub mod xany;

use super::layout::{self, Rel};
use super::record::Record;
use crate::fsx::{FileLock, LockGuard, Pauses, take_lock};
use crate::sync::LockExt as _;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Version of the label file ([`LabelFile::version`]). Files of a newer version are skipped.
pub const LABELS_VERSION: u32 = 1;
/// Suffix of a label file after the frame's stem (`<stem>.labels.json`).
pub const LABELS_SUFFIX: &str = ".labels.json";
/// [`LabelBox::reason`] of a box rejected by the page's "Reject the rest". It counts for the repeats
/// history and spot memory: in a time-ordered simulation on one camera, leaving it out kept 1.96
/// boxes per frame visible against 1.43, and counting it hid 1 real object of 346.
pub const REST_REASON: &str = "rest_rejected";
/// Most boxes in one label file.
pub const MAX_BOXES: usize = 500;
/// Largest label file read (bytes).
pub const MAX_LABEL_FILE_BYTES: u64 = 512 * 1024;
/// Largest sidecar read (bytes).
pub const MAX_SIDECAR_BYTES: u64 = 4 * 1024 * 1024;
/// Longest box label.
pub const MAX_LABEL_LEN: usize = 64;
/// Smallest box side (pixels) kept at save.
pub const MIN_BOX_PX: f32 = 1.0;
/// IoU at or above which a proposal matches an existing box ([`merge_proposals`]).
pub const MATCH_IOU: f32 = 0.5;
/// IoU at or above which two pre-filled boxes of one label are the same box ([`prefill`]).
pub const DUP_IOU: f32 = 0.95;
/// Longest [`LabelFile::disagreement`] note, in characters ([`normalize`] refuses a longer one).
pub const MAX_DISAGREEMENT_LEN: usize = 500;
/// Most entries of [`AutoInfo::labelers`] ([`normalize`] refuses more).
pub const MAX_LABELERS: usize = 16;

/// Where a frame is in the review.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    /// Not reviewed yet (pre-filled, or proposals merged after a review).
    #[default]
    Unreviewed,
    /// Every box decided; the frame's labels are complete (exported).
    Reviewed,
    /// The reviewer skipped it (never exported).
    Skipped,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Unreviewed => "unreviewed",
            Status::Reviewed => "reviewed",
            Status::Skipped => "skipped",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "unreviewed" => Some(Status::Unreviewed),
            "reviewed" => Some(Status::Reviewed),
            "skipped" => Some(Status::Skipped),
            _ => None,
        }
    }
}

/// Who proposed a box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// The serving model (or its verifier), from the sidecar.
    Model,
    /// The offline auto-labeler (training env), merged through [`merge_proposals`].
    Auto,
    /// Drawn by the reviewer.
    Human,
}

/// The reviewer's decision on a box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BoxState {
    /// Not decided yet (pre-fill, proposals). A reviewed file has none: see [`resolve_pending`].
    Pending,
    /// A real object (model or auto box).
    Accepted,
    /// Wrong: kept as hard-negative evidence, never a training label.
    Rejected,
    /// Drawn by the reviewer (a missed object).
    Added,
}

/// Which part of the sidecar a model box came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    /// The reply's predictions.
    Prediction,
    /// Removed by a rule or the verifier (`reason` says which).
    Suppressed,
    /// Below the request's threshold, within the near-threshold band.
    BelowThreshold,
    /// Found by the frame-mode verifier, matching no other box.
    VerifyFound,
}

/// Why the reviewer rejected a box (the Review tab's reason chips): hard-negative mining keys,
/// kept in `hard_negatives.json`. Separate from [`LabelBox::reason`] (provenance). A value this
/// build does not know (a newer build's reason) loads as [`RejectReason::Other`] and is written
/// back verbatim: a label file never fails to load over it, and a re-save does not lose it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RejectReason {
    /// Nothing there, or not an object of the label.
    FalsePositive,
    /// A second box on an object another box already covers.
    Duplicate,
    /// An insect or a spider web, usually near the IR lights.
    InsectWeb,
    RainSnow,
    /// IR bloom, glare, headlights.
    IrGlare,
    /// A reflection, a poster, a picture of the object.
    Reflection,
    /// A fixed part of the scene (railing, plant, bin).
    StaticObject,
    /// A real object of a class the list does not have.
    OtherObject,
    /// Too small or too far to tell: a real object not worth a label, so an ignore region
    /// ([`LabelBox::is_ignore`]), not a hard negative.
    TooSmall,
    /// A reason this build does not know (kept as written, checked by [`normalize`]).
    Other(String),
}

impl RejectReason {
    const KNOWN: [(&'static str, RejectReason); 9] = [
        ("false_positive", RejectReason::FalsePositive),
        ("duplicate", RejectReason::Duplicate),
        ("insect_web", RejectReason::InsectWeb),
        ("rain_snow", RejectReason::RainSnow),
        ("ir_glare", RejectReason::IrGlare),
        ("reflection", RejectReason::Reflection),
        ("static_object", RejectReason::StaticObject),
        ("other_object", RejectReason::OtherObject),
        ("too_small", RejectReason::TooSmall),
    ];

    pub fn as_str(&self) -> &str {
        match self {
            RejectReason::Other(s) => s,
            known => Self::KNOWN
                .iter()
                .find(|(_, r)| r == known)
                .map_or("", |(s, _)| s),
        }
    }

    pub fn parse(s: &str) -> Self {
        Self::KNOWN
            .iter()
            .find(|(k, _)| *k == s)
            .map_or_else(|| RejectReason::Other(s.to_string()), |(_, r)| r.clone())
    }
}

impl Serialize for RejectReason {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for RejectReason {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        Ok(Self::parse(&String::deserialize(d)?))
    }
}

/// A box of a label file. `bbox` is `[x0, y0, x1, y1]` in pixels of the original frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabelBox {
    pub label: String,
    pub bbox: [f32; 4],
    pub source: Source,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
    pub state: BoxState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<Origin>,
    /// Suppression reason (`night_threshold`, `verify`, ...) or other provenance note.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// The label the model or auto-labeler gave, when the reviewer relabeled the box, or the
    /// model's own spelling when an auto-label run mapped it onto the class list (`motorbike` for
    /// a `motorcycle` box; the Review tab shows "was motorbike").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_label: Option<String>,
    /// The proposed box before the reviewer moved or resized it (set by the Review tab).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orig_bbox: Option<[f32; 4]>,
    /// The reviewer could not tell what the object is (PASCAL VOC `difficult`, Review tab `t`):
    /// an ignore region ([`LabelBox::is_ignore`]), an attribute in COCO. [`normalize`] clears it on
    /// a rejected box.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub difficult: bool,
    /// Why the reviewer rejected the box (optional; absent = a plain false positive).
    /// [`normalize`] clears it unless the box is rejected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reject_reason: Option<RejectReason>,
    /// What the auto-labeler found out about the box (`agree`, `triage`, `vlm`, ...); empty for
    /// other boxes. Flattened: the keys sit on the box itself.
    #[serde(flatten)]
    pub auto: AutoInfo,
}

/// Smallest [`SizeFloor::px`].
pub const MIN_FLOOR_PX: f32 = 1.0;
/// Largest [`SizeFloor::px`].
pub const MAX_FLOOR_PX: f32 = 64.0;
/// Smallest [`SizeFloor::input`].
pub const MIN_FLOOR_INPUT: u32 = 64;
/// Largest [`SizeFloor::input`].
pub const MAX_FLOOR_INPUT: u32 = 4096;

/// The size floor (`collect.size_floor`, [`under_floor`]): an object whose short side, at a model
/// input of `input` pixels, is under `px` pixels is too small for the model family to learn. Measured
/// on 851 reviewed frames with fold models that never saw the camera day, at 384 px: under 8 px
/// such objects were found 6% of the time, 8-12 px 37%, 12-24 px 83%, above that 94%. Applied at
/// export ([`export`]: such a training box is exported as an ignore region) and by the dataset
/// check's judge; an accepted or added label is never rewritten for it, so a floor change is a
/// re-export. The one rule that writes, [`bulk::bulk_resolve_small`], only dismisses *pending
/// proposals* on unreviewed frames ([`bulk::SIZE_FLOOR_REASON`]), and [`bulk::bulk_restore_small`]
/// gives back those a later floor no longer covers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SizeFloor {
    /// Short side in pixels at the model's input under which an object is too small.
    pub px: f32,
    /// The model's input size (the size the user trains at).
    pub input: u32,
}

impl SizeFloor {
    /// A floor that can say anything: a finite `px` above 0 and an `input` above 0 (a config
    /// validated by [`Self::validate`] always is). Any other is off.
    pub fn is_on(&self) -> bool {
        self.px.is_finite() && self.px > 0.0 && self.input > 0
    }

    /// `px` in [`MIN_FLOOR_PX`]..=[`MAX_FLOOR_PX`], `input` in
    /// [`MIN_FLOOR_INPUT`]..=[`MAX_FLOOR_INPUT`]; errors name `key` (`collect.size_floor`).
    pub fn validate(&self, key: &str) -> Result<()> {
        if !(self.px.is_finite() && (MIN_FLOOR_PX..=MAX_FLOOR_PX).contains(&self.px)) {
            bail!(
                "{key}.px: must be between {MIN_FLOOR_PX} and {MAX_FLOOR_PX} pixels (the short \
                 side at model input under which an object is too small), got {}",
                self.px
            );
        }
        if !(MIN_FLOOR_INPUT..=MAX_FLOOR_INPUT).contains(&self.input) {
            bail!(
                "{key}.input: must be between {MIN_FLOOR_INPUT} and {MAX_FLOOR_INPUT} pixels (the \
                 size the model trains at, e.g. 384 or 640), got {}",
                self.input
            );
        }
        Ok(())
    }
}

/// Whether the box `bbox` (`[x0, y0, x1, y1]` in pixels of a `frame_w` x `frame_h` frame) is under
/// the size floor: its short side at the floor's model input, `min(w / W, h / H) * input` of the box
/// clamped to the frame ([`clamp_box`]), is under `px`. Computed in f32 like the page's twin
/// (`underFloor` in `assets/review-rules.js`, parity-tested). Never under: a frame of unknown size
/// (0), a box with a non-finite coordinate or nothing left inside the frame, a floor that is None
/// or off ([`SizeFloor::is_on`]).
pub fn under_floor(bbox: &[f32; 4], frame_w: u32, frame_h: u32, floor: Option<SizeFloor>) -> bool {
    let Some(floor) = floor.filter(SizeFloor::is_on) else {
        return false;
    };
    if frame_w == 0 || frame_h == 0 || !bbox.iter().all(|v| v.is_finite()) {
        return false;
    }
    let c = clamp_box(*bbox, frame_w, frame_h);
    let (bw, bh) = (c[2] - c[0], c[3] - c[1]);
    if !(bw > 0.0 && bh > 0.0) {
        return false;
    }
    let short = (bw / frame_w as f32).min(bh / frame_h as f32) * floor.input as f32;
    short < floor.px
}

/// The auto-labeler's triage of a box ([`crate::training::autolabel`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Triage {
    /// Both labelers agree at a high score and no check objects.
    Accept,
    /// A reviewer should look at it (single labeler, low score, a night person or animal, a VLM
    /// or SigLIP objection).
    Review,
}

/// The VLM crop check of a box.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct VlmCheck {
    /// The checkpoint (`qwen3-vl-2b`).
    pub model: String,
    /// Its one-word answer, normalized (`person`, `vehicle`, `animal`, `statue`, `rock`, `plant`,
    /// `nothing`, or what it said).
    pub answer: String,
    /// The answer that agrees with the box's label (`person`, `vehicle` or `animal`).
    pub expected: String,
    /// `answer == expected`.
    pub ok: bool,
}

/// The auto-labeler's evidence on a box (all optional; empty for model and human boxes, unless a
/// labelers run found one again: then `labelers` alone, a vote for the overlap check's witnesses).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct AutoInfo {
    /// Both labelers (MM-Grounding-DINO and RF-DETR) found the box.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agree: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triage: Option<Triage>,
    /// Why the box goes to review (empty for `accept`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub why: Vec<String>,
    /// Score of each labeler that found it (`gdino`, `rfdetr`, or a trained model's name).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub labelers: std::collections::BTreeMap<String, f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vlm: Option<VlmCheck>,
    /// SigLIP's zero-shot probabilities of the animal classes on the crop (sum 1).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub species_scores: std::collections::BTreeMap<String, f32>,
    /// A class suggestion: the class the auto-labelers give this box, which the box itself
    /// labels otherwise (set on an existing pending box; triage is then `review`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_label: Option<String>,
    /// The auto-labelers' fused score of `auto_label`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_score: Option<f32>,
    /// Likely real ([`crate::training::autolabel::triage::tier`]): a labelers run's box with a high
    /// enough score and a VLM yes. Shown first on the Review tab; `triage` stays `review` (that
    /// enum is strict, a new value would break older builds).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub likely: bool,
    /// A sample of the boxes a run would have dismissed, left pending so that a reviewer's verdict
    /// checks the filter ([`Counts`](queue::Counts) `audit_accepted` / `audit_rejected`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub audit: bool,
    /// A box dismissed at a rejected spot ([`bulk::SPOT_DISMISSED_REASON`]): the frames the reviewer
    /// rejected that spot on. The Review tab's "you rejected this spot N times".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spot_rejections: Option<u32>,
    /// A box a labelers run accepted at a parked spot ([`spots::PARKED_REASON`]): which spot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parked: Option<ParkedMark>,
}

/// The parked spot a box was accepted at ([`AutoInfo::parked`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParkedMark {
    /// [`spots::Parked::from`]: `YYYY-MM-DD`.
    pub since: String,
    /// The spot's own box: the boxes accepted at it differ a little.
    pub bbox: [f32; 4],
}

impl VlmCheck {
    /// A clear no to the yes/no question. A seven-way answer of an older run is neither a yes nor a
    /// no here, and a check that did not run leaves no [`VlmCheck`] at all.
    pub fn says_no(&self) -> bool {
        self.expected == "yes" && !self.ok
    }

    /// A clear yes to the yes/no question.
    pub fn says_yes(&self) -> bool {
        self.expected == "yes" && self.ok
    }
}

impl AutoInfo {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

impl LabelBox {
    /// A training label: accepted or added.
    pub fn is_training(&self) -> bool {
        matches!(self.state, BoxState::Accepted | BoxState::Added)
    }

    /// A real object not to train on, and no negative either: an unsure box, or one rejected as
    /// too small. Its frame leaves training and it is `ignore` in a benchmark set. Read from the
    /// existing fields, so frames reviewed before this rule count without a rewrite.
    pub fn is_ignore(&self) -> bool {
        self.difficult
            || (self.state == BoxState::Rejected
                && self.reject_reason == Some(RejectReason::TooSmall))
    }

    /// Set aside by a labelers run, for its score or for its spot, or by the size floor rule
    /// ([`bulk::is_dismissal`]): rejected, so no label and no live box, but nobody judged it, so no
    /// negative and no decision either. A reviewer's own verdict clears the reason ([`normalize`]).
    pub fn is_dismissed(&self) -> bool {
        self.state == BoxState::Rejected && bulk::is_dismissal(self.reason.as_deref())
    }

    /// The box shows a person's hand on an unreviewed frame: drawn, moved, relabelled, marked
    /// unsure, or accepted or rejected by anything but a machine rule (a labelers run's dismissal
    /// or parked-spot accept, a bulk reject by score, class or as a stacked duplicate). A spot edit
    /// counts: the reviewer chose that spot.
    fn has_human_decision(&self) -> bool {
        if self.source == Source::Human
            || self.orig_bbox.is_some()
            || self.difficult
            || (self.source == Source::Model && self.model_label.is_some())
        {
            return true;
        }
        match self.state {
            BoxState::Pending => false,
            BoxState::Added => true,
            BoxState::Accepted => self.reason.as_deref() != Some(spots::PARKED_REASON),
            BoxState::Rejected => {
                !self.is_dismissed()
                    && self.reject_reason != Some(RejectReason::Duplicate)
                    && !matches!(
                        self.reason.as_deref(),
                        Some(bulk::LOW_SCORE_REASON | bulk::OTHER_CLASS_REASON)
                    )
            }
        }
    }

    /// A dismissal ([`Self::is_dismissed`]) by the size floor rule ([`bulk::resolve_small`],
    /// [`bulk::SIZE_FLOOR_REASON`]): a pending proposal under the floor set aside unseen, which
    /// [`bulk::restore_small`] gives back when the floor no longer covers it. Like every dismissal a
    /// reviewer's own verdict ends the mark ([`normalize`]).
    pub fn is_size_floor_dismissal(&self) -> bool {
        self.is_dismissed() && self.reason.as_deref() == Some(bulk::SIZE_FLOOR_REASON)
    }

    /// A reviewer's verdict on an [`AutoInfo::audit`] box: `Some(true)` real, `Some(false)` not,
    /// None while undecided or when the decision is no verdict on the box: a bulk reject by score
    /// or class, a duplicate (another box stays on the object), too small (real, but no label).
    /// Reject the rest counts as a no: the box was on screen and `Shift+D` is the way to clear
    /// unlikely boxes, so leaving it out would leave the check nearly all accepts.
    pub fn audit_verdict(&self) -> Option<bool> {
        if !self.auto.audit {
            return None;
        }
        match self.state {
            BoxState::Accepted => Some(true),
            BoxState::Rejected
                if !matches!(
                    self.reason.as_deref(),
                    Some(bulk::LOW_SCORE_REASON | bulk::OTHER_CLASS_REASON)
                ) && !matches!(
                    self.reject_reason,
                    Some(RejectReason::Duplicate | RejectReason::TooSmall)
                ) =>
            {
                Some(false)
            }
            _ => None,
        }
    }

    fn proposal(d: &super::record::Det, origin: Origin, reason: Option<String>) -> Self {
        Self {
            label: d.label.clone(),
            bbox: d.bbox,
            source: Source::Model,
            score: Some(d.score),
            state: BoxState::Pending,
            origin: Some(origin),
            reason,
            model_label: None,
            orig_bbox: None,
            difficult: false,
            reject_reason: None,
            auto: AutoInfo::default(),
        }
    }
}

/// The last auto-label run (labelers mode) that looked at a frame, boxes found or not: a later
/// run with the same labelers skips the frame unless asked to label it again, or unless it asks
/// for a class this run did not look for ([`AutoRun::covers`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoRun {
    /// When (UTC, RFC 3339).
    pub at: String,
    /// The labelers (`mm-gdino-tiny + rfdetr-large + ...`).
    pub labeler: String,
    /// The classes the run looked for; empty = the whole class list of the time (files written
    /// before runs could pick classes).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub classes: Vec<String>,
}

impl AutoRun {
    /// Whether this run looked for every class of `classes` (case-insensitive; a run without
    /// a class list covers everything).
    pub fn covers(&self, classes: &[String]) -> bool {
        self.classes.is_empty()
            || classes
                .iter()
                .all(|c| self.classes.iter().any(|r| r.eq_ignore_ascii_case(c)))
    }
}

/// Longest [`AutoRun`] field (each class name of `classes` too).
pub const MAX_AUTO_RUN_LEN: usize = 200;
/// Most classes in [`AutoRun::classes`].
pub const MAX_AUTO_RUN_CLASSES: usize = super::config::MAX_CLASSES;

/// How the Review tab chose the frame a reviewer saved ([`LabelFile::review_pick`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReviewPick {
    /// A random pick ([`recommend::interleave`]): a frame of the fixed pool
    /// ([`recommend::in_pool`]) served in its slot whatever it shows, so results can be checked on
    /// frames nobody chose. The save keeps it only on a pool frame.
    Random,
    /// A value this build does not know (a newer build's): kept and written back as it was
    /// (checked by [`normalize`]), as [`RejectReason::Other`] is, so a save or an X-AnyLabeling
    /// import here does not lose it. Never a random pick.
    Other(String),
}

impl ReviewPick {
    pub fn as_str(&self) -> &str {
        match self {
            ReviewPick::Random => "random",
            ReviewPick::Other(s) => s,
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "random" => ReviewPick::Random,
            other => ReviewPick::Other(other.to_string()),
        }
    }
}

impl Serialize for ReviewPick {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ReviewPick {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        Ok(Self::parse(&String::deserialize(d)?))
    }
}

/// `<stem>.labels.json` (see the module doc).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabelFile {
    #[serde(default = "labels_version")]
    pub version: u32,
    #[serde(default)]
    pub status: Status,
    /// The reviewer confirmed the frame holds no object of any class (a hard negative).
    #[serde(default)]
    pub empty_confirmed: bool,
    #[serde(default)]
    pub boxes: Vec<LabelBox>,
    /// When the frame was reviewed or skipped (UTC, RFC 3339).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reviewed_at: Option<String>,
    /// [`classes_version`] of the class list the review used.
    #[serde(default)]
    pub classes_version: String,
    /// Why the frame went back to review after a re-label (a trained model's boxes disagree with
    /// the reviewed labels, or a labeler found an object they lack); the Review queue lists these
    /// frames first. Cleared when the frame is reviewed or skipped again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disagreement: Option<String>,
    /// The last auto-label run over the frame (round-tripped by the Review tab).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_run: Option<AutoRun>,
    /// Saved by the bulk accept of auto-labels (`POST /v1/review/accept-auto`), not by a
    /// reviewer looking at the frame. [`normalize`] clears it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bulk_accepted: bool,
    /// A spot edit ("reject / accept this spot everywhere", [`repeats`]) changed boxes of this
    /// unreviewed frame: with no pending box left it is a repeat-only frame
    /// ([`repeats::repeats_only`]). [`normalize`] clears it once the frame is reviewed or skipped.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub repeat_spot: bool,
    /// The reviewer saved the frame with stacked or overlapping boxes still on it: they looked and
    /// kept them (two real nested cars). `auto=overlaps` passes the frame over and the bulk reject
    /// leaves it alone ([`stacks`]). The Review tab sets it on a reviewed save; [`merge_proposals`]
    /// clears it when a box is added (the look did not cover that box).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub overlaps_checked: bool,
    /// A rerun's new boxes took [`Self::overlaps_checked`] off this frame
    /// (`autolabel::triage::apply_missing`). [`bulk::restore_reopened`] gives it back once those
    /// boxes are all rejected: what is left is what the reviewer checked. A spot accept of a new box
    /// ends it, and so do a restore and a save ([`normalize`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub checked_before_reopen: bool,
    /// Suggestions for overlapping pairs from the overlap check ([`overlaps`], `train overlaps`), for
    /// a reviewer to confirm: they change no box. Round-tripped by the Review tab and kept by every
    /// edit; one whose boxes moved or went is stale and ignored ([`overlaps::live`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub overlap_suggestions: Vec<overlaps::Suggestion>,
    /// Suggestions of the dataset check ([`refine`], `train refine`): a missing box, a tighter box,
    /// another class, a label to verify, each for a reviewer to confirm or dismiss. Round-tripped
    /// by the Review tab and kept by every edit; a check writes nothing else. One whose box moved
    /// or went is stale and ignored ([`refine::live`]); an answered one stays so a rerun does not
    /// ask again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refine: Vec<refine::Suggestion>,
    /// The Review tab served the frame as a random pick ([`ReviewPick::Random`]) when it was
    /// saved. Kept by every edit; a save body without the key keeps the stored value, and the
    /// route drops `random` from a frame out of the pool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_pick: Option<ReviewPick>,
}

fn labels_version() -> u32 {
    LABELS_VERSION
}

impl LabelFile {
    /// Boxes wait for a reviewer, so retention keeps the frame: an auto-label run takes hours, and
    /// pruning its results before anyone saw them costs more than a folder over its cap (the disk
    /// guard still protects the volume). A file with nothing left to look at ages out.
    pub fn awaits_review(&self) -> bool {
        self.status == Status::Unreviewed && self.boxes.iter().any(|b| b.state == BoxState::Pending)
    }

    /// A person's work is on this file, so retention keeps the frame: it is reviewed or skipped, it
    /// was reviewed before a re-label sent it back, the reviewer confirmed it empty or checked its
    /// overlaps, or a box carries a reviewer's decision ([`LabelBox::has_human_decision`]). What an
    /// auto-label run alone writes (its `auto_run` marker, pending boxes, its dismissals) is not.
    pub fn has_human_decision(&self) -> bool {
        self.status != Status::Unreviewed
            || self.reviewed_at.is_some()
            || self.empty_confirmed
            || self.overlaps_checked
            || self.checked_before_reopen
            || self.boxes.iter().any(LabelBox::has_human_decision)
    }
}

impl Default for LabelFile {
    fn default() -> Self {
        Self {
            version: LABELS_VERSION,
            status: Status::Unreviewed,
            empty_confirmed: false,
            boxes: Vec::new(),
            reviewed_at: None,
            classes_version: String::new(),
            disagreement: None,
            auto_run: None,
            bulk_accepted: false,
            repeat_spot: false,
            overlaps_checked: false,
            checked_before_reopen: false,
            overlap_suggestions: Vec::new(),
            refine: Vec::new(),
            review_pick: None,
        }
    }
}

impl LabelFile {
    /// The training labels (accepted and added boxes).
    pub fn training(&self) -> impl Iterator<Item = &LabelBox> {
        self.boxes.iter().filter(|b| b.is_training())
    }

    /// Rejected model / auto boxes (hard-negative evidence).
    pub fn rejected(&self) -> impl Iterator<Item = &LabelBox> {
        self.boxes
            .iter()
            .filter(|b| b.state == BoxState::Rejected && b.source != Source::Human)
    }

    /// [`Self::rejected`] without the boxes that are no false positive to learn from: duplicates (a
    /// second box on an object), ignore regions (too small) and dismissed boxes
    /// ([`LabelBox::is_dismissed`]: nobody judged them).
    pub fn hard_negatives(&self) -> impl Iterator<Item = &LabelBox> {
        self.rejected().filter(|b| {
            b.reject_reason != Some(RejectReason::Duplicate) && !b.is_ignore() && !b.is_dismissed()
        })
    }
}

/// Short fingerprint of a class list (first 16 hex digits of the SHA-256 of the names joined
/// by `\n`): a label file reviewed with another list shows it.
pub fn classes_version(classes: &[String]) -> String {
    use sha2::Digest;
    let digest = sha2::Sha256::digest(classes.join("\n").as_bytes());
    digest.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

// Box geometry of `[x0, y0, x1, y1]` boxes ([`crate::geom`], one copy for the inference path and
// the labels): `iou` and `inside_share` keep their paths here (the page's twins are parity-tested
// against `labels::iou` / `labels::inside_share`).
pub(crate) use crate::geom::{area, cmp_box, proper_box};
pub use crate::geom::{inside_share, iou};

/// IoU at or above which a box covers a detection of its object ([`covers`]). Lower than
/// [`MATCH_IOU`]: a loosely drawn box still labels the object.
pub const COVER_IOU: f32 = 0.3;
/// Share of a detection inside a box of its object at which that box covers it ([`covers`]).
pub const COVER_INSIDE: f32 = 0.5;

/// Whether the box `b` covers the detection `p`: IoU >= [`COVER_IOU`], or at least
/// [`COVER_INSIDE`] of `p` inside `b`. Only that direction: a small box inside a large detection
/// does not cover it. [`inside_share`] measures the smaller box, which is `p` under the area check;
/// a `p` larger than `b` with that share of it inside `b` has an IoU of at least 1/3 anyway, so the
/// check loses nothing. Boxes only: the caller compares boxes of one object
/// ([`repeats::same_object`]). Used by a missing-label run
/// (`training::autolabel::triage::apply_missing`) and the dataset check ([`refine::live`]).
pub fn covers(b: &[f32; 4], p: &[f32; 4]) -> bool {
    iou(b, p) >= COVER_IOU || (area(p) <= area(b) && inside_share(p, b) >= COVER_INSIDE)
}

/// A rejected box no reviewer judged: a [`bulk::LOW_SCORE_REASON`] bulk reject, a dismissal
/// ([`bulk::is_dismissal`]), or a model hint (suppressed, below threshold, verifier find) the page's
/// save default rejected. A reject reason, a spot edit or a duplicate reject means somebody looked,
/// whatever the box's origin. A spot edit leaves its mark only on a box without a `reason` of its
/// own, so a suppressed hint rejected by one cannot be told from the save default. A real object
/// found later may take such a box's place, so `hard_negatives.json` does not call it a false
/// positive.
pub fn unjudged_reject(b: &LabelBox) -> bool {
    let reason = b.reason.as_deref();
    b.state == BoxState::Rejected
        && b.reject_reason.is_none()
        && !matches!(
            reason,
            Some(repeats::REPEAT_SPOT_REASON | stacks::DUPLICATE_REASON)
        )
        && (reason == Some(bulk::LOW_SCORE_REASON)
            || bulk::is_dismissal(reason)
            || (b.source == Source::Model && b.origin != Some(Origin::Prediction)))
}

/// `b` ordered (`x0 <= x1`, `y0 <= y1`) and clamped to the `w` x `h` frame.
pub fn clamp_box(b: [f32; 4], w: u32, h: u32) -> [f32; 4] {
    let (w, h) = (w as f32, h as f32);
    let (x0, x1) = (b[0].min(b[2]), b[0].max(b[2]));
    let (y0, y1) = (b[1].min(b[3]), b[1].max(b[3]));
    [
        x0.clamp(0.0, w),
        y0.clamp(0.0, h),
        x1.clamp(0.0, w),
        y1.clamp(0.0, h),
    ]
}

fn push_unique(out: &mut Vec<LabelBox>, b: LabelBox, dup_iou: f32) {
    let dup = out
        .iter()
        .any(|o| o.label == b.label && iou(&o.bbox, &b.bbox) >= dup_iou);
    if !dup {
        out.push(b);
    }
}

/// `b` with its label given the class list's spelling ([`map_class`]; the model's own label
/// kept in `model_label` unless only the case differs), or None when it is no wanted class of
/// the list ([`wanted_class`]).
fn on_class_list(mut b: LabelBox, classes: &[String], hidden: &[String]) -> Option<LabelBox> {
    let class = wanted_class(&b.label, classes, hidden)?;
    rename_to_class(&mut b, class);
    Some(b)
}

/// Give `b` the label `class` (the class list's spelling of its label, [`map_class`]), keeping
/// the old label in `model_label` (unless it holds one already, or only the case differs).
pub(crate) fn rename_to_class(b: &mut LabelBox, class: &str) {
    if class == b.label {
        return;
    }
    if b.model_label.is_none() && !class.eq_ignore_ascii_case(b.label.trim()) {
        b.model_label = Some(b.label.chars().take(MAX_LABEL_LEN).collect());
    }
    b.label = class.to_string();
}

/// The class of `classes` a detection `label` is (exact, case-insensitive, then the COCO / VOC
/// aliases): [`crate::model::coco::map_label`].
pub fn map_class<'a>(label: &str, classes: &'a [String]) -> Option<&'a str> {
    crate::model::coco::map_label(label, classes)
}

/// Whether `class` is one of `hidden` (`collect.hidden_classes`; case-insensitive).
pub fn is_hidden(class: &str, hidden: &[String]) -> bool {
    hidden.iter().any(|h| h.eq_ignore_ascii_case(class.trim()))
}

/// The class of `classes` a box `label` is ([`map_class`], against the whole list) unless that
/// class is one of `hidden`. None = an unwanted label: of no class of the list, or of a class the
/// reviewer does not want (`collect.hidden_classes`: hidden from Review, its pending boxes
/// rejected).
pub fn wanted_class<'a>(label: &str, classes: &'a [String], hidden: &[String]) -> Option<&'a str> {
    map_class(label, classes).filter(|c| !is_hidden(c, hidden))
}

/// The unreviewed label file a frame starts with: every box of the sidecar of a wanted class of
/// `classes` (the collector's class list without `hidden`, [`wanted_class`]) as a pending model
/// box, in this order: the reply's predictions (accepted unless rejected), the suppressed boxes
/// with their reason (rejected unless restored: a wrongly suppressed real object is a miss), the
/// below-threshold boxes and the frame-mode verifier's own finds (both rejected unless
/// accepted). Labels are mapped onto the list's spelling ([`map_class`]: a VOC-spelled model's
/// `pottedplant` is `potted plant`, the model's label kept in `model_label`); a box of no class
/// of the list or of a hidden class is left out (the sidecar keeps it). A box of the same
/// (mapped) label at IoU >= [`DUP_IOU`] of an earlier one is left out (a verifier find at >=
/// [`MATCH_IOU`]).
pub fn prefill(rec: &Record, classes: &[String], hidden: &[String]) -> LabelFile {
    let mut boxes = Vec::new();
    let mut push = |b: LabelBox, dup_iou: f32| {
        if let Some(b) = on_class_list(b, classes, hidden) {
            push_unique(&mut boxes, b, dup_iou);
        }
    };
    for d in &rec.predictions {
        push(LabelBox::proposal(d, Origin::Prediction, None), DUP_IOU);
    }
    for s in &rec.suppressed {
        let d = super::record::Det {
            label: s.label.clone(),
            score: s.score,
            bbox: s.bbox,
        };
        push(
            LabelBox::proposal(&d, Origin::Suppressed, Some(s.reason.clone())),
            DUP_IOU,
        );
    }
    for d in &rec.below_threshold {
        push(LabelBox::proposal(d, Origin::BelowThreshold, None), DUP_IOU);
    }
    if let Some(v) = &rec.verify {
        for d in &v.found {
            let reason = Some(format!("verifier {}", v.verifier));
            push(
                LabelBox::proposal(d, Origin::VerifyFound, reason),
                MATCH_IOU,
            );
        }
    }
    for b in &mut boxes {
        b.bbox = clamp_box(b.bbox, rec.width, rec.height);
    }
    LabelFile {
        boxes,
        ..LabelFile::default()
    }
}

/// What a pending box becomes when its frame is saved as reviewed: a human box is added; a
/// prediction or an auto-labeler box is accepted (the reviewer rejects false boxes rather than
/// confirming each true one); a suppressed, below-threshold or verifier-found box is accepted
/// when the auto-labelers confirmed it (`triage: accept`, no class suggestion), else rejected
/// (it was not reported, so restoring it is an explicit decision). The Review tab mirrors
/// this rule.
pub fn resolve_pending(b: &LabelBox) -> BoxState {
    match (b.state, b.source, b.origin) {
        (BoxState::Pending, Source::Human, _) => BoxState::Added,
        (BoxState::Pending, Source::Auto, _) => BoxState::Accepted,
        (BoxState::Pending, Source::Model, Some(Origin::Prediction)) => BoxState::Accepted,
        (BoxState::Pending, Source::Model, _) if auto_accepted(b) => BoxState::Accepted,
        (BoxState::Pending, Source::Model, _) => BoxState::Rejected,
        (s, _, _) => s,
    }
}

/// A pending box a save must not settle: the auto-labelers flagged it (`triage: review`, or they
/// name another class) and [`resolve_pending`] would make it a label. A hint it would reject is no
/// label, so it needs no decision. Twin of the page's `mustDecide`.
pub fn needs_decision(b: &LabelBox) -> bool {
    b.state == BoxState::Pending
        && resolve_pending(b) == BoxState::Accepted
        && b.source != Source::Human
        && (b.auto.triage == Some(Triage::Review)
            || b.auto.auto_label.as_ref().is_some_and(|l| *l != b.label))
}

/// The auto-labelers accept the box as labelled (`triage: accept`, no class suggestion).
fn auto_accepted(b: &LabelBox) -> bool {
    b.auto.triage == Some(Triage::Accept) && b.auto.auto_label.is_none()
}

/// Whether saving `f` as reviewed without looking would only confirm what the auto-labelers
/// already settled: an unreviewed frame, not confirmed empty, without a re-label
/// disagreement, with at least one pending box triaged `accept` (no class suggestion) and every
/// other pending box a model hint the labelers did not confirm (suppressed, below threshold or
/// verifier-found, no auto evidence: rejected on save). Decided boxes do not matter, but a
/// dismissed box ([`LabelBox::is_dismissed`]) keeps the frame out: a saved frame claims it is
/// complete, and 5% of those boxes were real on public sets, so a real object nobody looked at
/// would train as background. Used by the queue's `auto=accept` filter and the bulk accept.
pub fn auto_accept_eligible(f: &LabelFile) -> bool {
    if f.status != Status::Unreviewed
        || f.empty_confirmed
        || f.disagreement.is_some()
        || f.boxes.iter().any(LabelBox::is_dismissed)
    {
        return false;
    }
    let mut any = false;
    for b in f.boxes.iter().filter(|b| b.state == BoxState::Pending) {
        if auto_accepted(b) {
            any = true;
        } else if !(b.source == Source::Model
            && b.origin != Some(Origin::Prediction)
            && b.auto.is_empty())
        {
            return false;
        }
    }
    any
}

fn label_ok(l: &str) -> bool {
    !l.trim().is_empty() && l.chars().count() <= MAX_LABEL_LEN && !l.chars().any(char::is_control)
}

/// Check and complete a label file a client sends for a `w` x `h` frame, at time `now`
/// (RFC 3339):
///
/// - at most [`MAX_BOXES`] boxes; finite coordinates, ordered and clamped to the frame, both
///   sides at least [`MIN_BOX_PX`]; labels of 1 to [`MAX_LABEL_LEN`] characters; scores in 0..=1;
/// - a human box is `added` (a rejected one is dropped: it is simply deleted);
/// - `reviewed`: pending boxes resolved ([`resolve_pending`]), every training label must be in
///   `classes`, and a frame confirmed empty must have none; `reviewed_at` = `now`;
/// - `skipped`: `reviewed_at` = `now`; `unreviewed`: no `reviewed_at`;
/// - `reject_reason` kept on rejected boxes only, `difficult` on the others;
/// - a dismissal ([`bulk::is_dismissal`], the size floor's too) cleared unless the box is rejected
///   with no reason of a reviewer's; [`spots::PARKED_REASON`] and its mark cleared unless the box is
///   accepted;
/// - `orig_bbox` checked and clamped like `bbox`, dropped when equal to it; `model_label` dropped
///   when blank or equal to the label, else bounded like a label; `auto_run` kept (bounded), `overlaps_checked`, `overlap_suggestions` (bounded, [`overlaps::check`]) and
///   `refine` (bounded, [`refine::check`]) kept, `bulk_accepted` and `checked_before_reopen`
///   cleared;
/// - a `review_pick` this build does not know ([`ReviewPick::Other`]) kept, checked like an
///   unknown reject reason;
/// - `version` and `classes_version` set.
pub fn normalize(
    mut f: LabelFile,
    classes: &[String],
    w: u32,
    h: u32,
    now: &str,
) -> Result<LabelFile> {
    if f.version > LABELS_VERSION {
        bail!(
            "label file version {} is newer than this build understands ({LABELS_VERSION}); \
             update Blue Onyx Prism",
            f.version
        );
    }
    if f.boxes.len() > MAX_BOXES {
        bail!("{} boxes; at most {MAX_BOXES} per frame", f.boxes.len());
    }
    if let Some(ReviewPick::Other(p)) = &f.review_pick
        && (p.is_empty() || p.chars().count() > MAX_LABEL_LEN || p.chars().any(char::is_control))
    {
        bail!(
            "the review pick is empty, longer than {MAX_LABEL_LEN} characters or holds control characters"
        );
    }
    let mut boxes = Vec::with_capacity(f.boxes.len());
    for (i, mut b) in std::mem::take(&mut f.boxes).into_iter().enumerate() {
        let n = i + 1;
        if !b.bbox.iter().all(|v| v.is_finite()) {
            bail!("box {n}: the coordinates are not finite numbers");
        }
        if !label_ok(&b.label) {
            bail!(
                "box {n}: '{}' is not a valid label (1 to {MAX_LABEL_LEN} characters)",
                b.label.escape_debug()
            );
        }
        if let Some(s) = b.score
            && !(s.is_finite() && (0.0..=1.0).contains(&s))
        {
            bail!("box {n}: score {s} is not between 0 and 1");
        }
        if b.reason.as_ref().is_some_and(|r| r.chars().count() > 200) {
            bail!("box {n}: the reason is longer than 200 characters");
        }
        if let Some(RejectReason::Other(r)) = &b.reject_reason
            && (r.is_empty()
                || r.chars().count() > MAX_LABEL_LEN
                || r.chars().any(char::is_control))
        {
            bail!(
                "box {n}: the reject reason is empty, longer than {MAX_LABEL_LEN} characters or holds control characters"
            );
        }
        check_auto(&b.auto).with_context(|| format!("box {n}"))?;
        b.bbox = clamp_box(b.bbox, w, h);
        if let Some(o) = b.orig_bbox {
            if !o.iter().all(|v| v.is_finite()) {
                bail!("box {n}: the original coordinates are not finite numbers");
            }
            let o = clamp_box(o, w, h);
            b.orig_bbox = (o != b.bbox).then_some(o);
        }
        if b.bbox[2] - b.bbox[0] < MIN_BOX_PX || b.bbox[3] - b.bbox[1] < MIN_BOX_PX {
            bail!(
                "box {n} ({}): smaller than {MIN_BOX_PX} px inside the {w}x{h} frame",
                b.label
            );
        }
        if b.source == Source::Human {
            match b.state {
                BoxState::Rejected => continue,
                _ => b.state = BoxState::Added,
            }
        } else if b.state == BoxState::Added {
            b.state = BoxState::Accepted;
        }
        // QA-071: a blank model label is none (the page's `dupGroups` reads "" as none, the
        // server's `stacks::rank` as one), and one is bounded like the label it once was.
        if b.model_label
            .as_deref()
            .is_some_and(|m| m.trim().is_empty() || m == b.label)
        {
            b.model_label = None;
        }
        if let Some(m) = &b.model_label
            && (m.chars().count() > MAX_LABEL_LEN || m.chars().any(char::is_control))
        {
            bail!(
                "box {n}: the model label is longer than {MAX_LABEL_LEN} characters or holds control characters"
            );
        }
        boxes.push(b);
    }
    f.boxes = boxes;
    f.version = LABELS_VERSION;
    f.classes_version = classes_version(classes);
    f.bulk_accepted = false;
    f.checked_before_reopen = false;
    overlaps::check(&f.overlap_suggestions)?;
    refine::check(&f.refine)?;
    if let Some(r) = &f.auto_run {
        if [&r.at, &r.labeler]
            .into_iter()
            .chain(&r.classes)
            .any(|s| s.chars().count() > MAX_AUTO_RUN_LEN || s.chars().any(char::is_control))
        {
            bail!(
                "auto_run: a field is longer than {MAX_AUTO_RUN_LEN} characters or holds control \
                 characters"
            );
        }
        if r.classes.len() > MAX_AUTO_RUN_CLASSES {
            bail!(
                "auto_run: {} classes; at most {MAX_AUTO_RUN_CLASSES}",
                r.classes.len()
            );
        }
    }
    match f.status {
        Status::Reviewed => {
            let undecided = f.boxes.iter().filter(|b| needs_decision(b)).count();
            if undecided > 0 {
                bail!(
                    "{undecided} box(es) the auto-labelers flagged still need a decision: accept \
                     or reject them, then save"
                );
            }
            for b in &mut f.boxes {
                b.state = resolve_pending(b);
            }
            let unknown: Vec<&str> = f
                .training()
                .filter(|b| !classes.contains(&b.label))
                .map(|b| b.label.as_str())
                .collect();
            if !unknown.is_empty() {
                bail!(
                    "label(s) {} are not in the class list ({}); relabel or reject those boxes, \
                     or add the class to collect.classes",
                    unknown.join(", "),
                    classes.join(", ")
                );
            }
            let n = f.training().count();
            if f.empty_confirmed && n > 0 {
                bail!(
                    "the frame is marked confirmed empty but has {n} accepted box(es); reject \
                     them or clear 'confirmed empty'"
                );
            }
            f.reviewed_at = Some(now.to_string());
        }
        Status::Skipped => f.reviewed_at = Some(now.to_string()),
        Status::Unreviewed => f.reviewed_at = None,
    }
    // A reject reason belongs to a rejected box only; a rejected box is not "unsure". A reviewer's
    // decision ends a dismissal: then the box is a label, or a negative like any other.
    for b in &mut f.boxes {
        let dismissed = bulk::is_dismissal(b.reason.as_deref());
        // A parked box a reviewer took back is a look like any other: the rule's mark goes.
        if b.state != BoxState::Accepted && b.reason.as_deref() == Some(spots::PARKED_REASON) {
            b.reason = None;
            b.auto.parked = None;
        }
        if b.state == BoxState::Rejected {
            b.difficult = false;
            if dismissed && b.reject_reason.is_some() {
                b.reason = None;
            }
        } else {
            b.reject_reason = None;
            if dismissed || b.reason.as_deref() == Some(REST_REASON) {
                b.reason = None;
            }
        }
    }
    if f.status != Status::Unreviewed {
        f.disagreement = None;
        f.repeat_spot = false;
    }
    if f.disagreement
        .as_ref()
        .is_some_and(|d| d.chars().count() > MAX_DISAGREEMENT_LEN)
    {
        bail!("the disagreement note is longer than {MAX_DISAGREEMENT_LEN} characters");
    }
    Ok(f)
}

/// Bounds of the auto-labeler fields a client sends back (they are only round-tripped).
fn check_auto(a: &AutoInfo) -> Result<()> {
    let short = |s: &str| s.chars().count() <= MAX_LABEL_LEN && !s.chars().any(char::is_control);
    let score_ok = |s: f32| s.is_finite() && (0.0..=1.0).contains(&s);
    if a.why.len() > 16 || a.why.iter().any(|w| w.chars().count() > 200) {
        bail!("too many or too long triage reasons");
    }
    if a.labelers.len() > MAX_LABELERS || a.species_scores.len() > super::config::MAX_CLASSES {
        bail!("too many labeler or species scores");
    }
    for (k, v) in a.labelers.iter().chain(&a.species_scores) {
        if !short(k) || !score_ok(*v) {
            bail!(
                "'{}': not a name with a score between 0 and 1",
                k.escape_debug()
            );
        }
    }
    if let Some(v) = &a.vlm
        && !(short(&v.model) && short(&v.answer) && short(&v.expected))
    {
        bail!("the VLM check has a field longer than {MAX_LABEL_LEN} characters");
    }
    if let Some(l) = &a.auto_label
        && !label_ok(l)
    {
        bail!(
            "auto_label '{}' is not a valid label (1 to {MAX_LABEL_LEN} characters)",
            l.escape_debug()
        );
    }
    if let Some(s) = a.auto_score
        && !score_ok(s)
    {
        bail!("auto_score {s} is not between 0 and 1");
    }
    if let Some(m) = &a.parked
        && !(short(&m.since) && m.bbox.iter().all(|v| v.is_finite()))
    {
        bail!("the parked spot is not a date and a box");
    }
    if a.likely && a.audit {
        bail!(
            "marked both likely and audit: an audit sample is a box scoring too low to be likely; \
             reload the frame and save again"
        );
    }
    Ok(())
}

/// What [`merge_proposals`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MergeReport {
    /// Proposals added as pending boxes.
    pub added: usize,
    /// Proposals already covered by a box.
    pub dropped: usize,
    /// The file went back to `unreviewed`.
    pub reopened: bool,
}

/// Merge boxes proposed after the pre-fill (the auto-labeler's `source: auto` boxes, a newer
/// model's detections) into `f`. Rule, per proposal, against the existing box of highest IoU
/// at or above [`MATCH_IOU`] (any label):
///
/// - no such box: the proposal is added as `pending`;
/// - same label: dropped; the existing box and any decision on it win (a rejected box stays
///   rejected, a pending one keeps its state);
/// - another label on a decided box (accepted, added or rejected): added as `pending`, a
///   disagreement for the reviewer; on a pending box: dropped.
///
/// A reviewed (or skipped) file that gains a box goes back to `unreviewed`, keeping its other
/// decisions, and a gained box ends [`LabelFile::overlaps_checked`] (a stored suggestion stays: its
/// boxes are still there). Proposals are stored with state `pending` whatever they carry.
pub fn merge_proposals(f: &mut LabelFile, proposals: Vec<LabelBox>) -> MergeReport {
    let mut r = MergeReport::default();
    let existing = f.boxes.len();
    for mut p in proposals {
        p.state = BoxState::Pending;
        let best = f
            .boxes
            .iter()
            .take(existing)
            .map(|b| (iou(&b.bbox, &p.bbox), b))
            .filter(|(v, _)| *v >= MATCH_IOU)
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, b)| b);
        let add = match best {
            None => true,
            Some(b) if b.label == p.label => false,
            Some(b) => b.state != BoxState::Pending,
        };
        let dup_of_added = f
            .boxes
            .iter()
            .skip(existing)
            .any(|b| b.label == p.label && iou(&b.bbox, &p.bbox) >= MATCH_IOU);
        if add && !dup_of_added {
            f.boxes.push(p);
            r.added += 1;
        } else {
            r.dropped += 1;
        }
    }
    if r.added > 0 {
        f.overlaps_checked = false;
    }
    if r.added > 0 && f.status != Status::Unreviewed {
        f.status = Status::Unreviewed;
        r.reopened = true;
    }
    r
}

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
        if rec.version > super::record::RECORD_VERSION {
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

/// Read at most `max` bytes of `path` (an error when it is larger).
pub fn read_capped(path: &Path, max: u64) -> Result<Vec<u8>> {
    let f = std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
    let mut buf = Vec::new();
    f.take(max.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("reading {}", path.display()))?;
    if buf.len() as u64 > max {
        bail!("{} is larger than {max} bytes", path.display());
    }
    Ok(buf)
}

/// The bytes of the label file at `path` ([`read_regular`]).
fn read_bytes(path: &Path) -> Result<Option<Vec<u8>>> {
    read_regular(path, MAX_LABEL_FILE_BYTES)
}

/// At most `max` bytes of the regular file at `path` (None when it does not exist; an error when it
/// is larger or something else, as a symlink, which is not followed).
fn read_regular(path: &Path, max: u64) -> Result<Option<Vec<u8>>> {
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        Ok(m) if !m.file_type().is_file() => bail!("{} is not a regular file", path.display()),
        Ok(_) => {}
    }
    match read_capped(path, max) {
        Err(e)
            if e.downcast_ref::<std::io::Error>()
                .is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound) =>
        {
            Ok(None)
        }
        r => r.map(Some),
    }
}

/// The revision of file bytes (`""` = no file): the first 16 hex digits of their SHA-256.
fn revision_of(bytes: Option<&[u8]>) -> String {
    use sha2::Digest;
    bytes.map_or_else(String::new, |b| {
        sha2::Sha256::digest(b)
            .iter()
            .take(8)
            .map(|x| format!("{x:02x}"))
            .collect()
    })
}

/// The revision of the label file at `path`: `""` when it does not exist, else the first 16
/// hex digits of the SHA-256 of its bytes. A client sends it back with a save
/// ([`write_checked`]) so a frame changed meanwhile is not overwritten.
pub fn revision(path: &Path) -> Result<String> {
    Ok(revision_of(read_bytes(path)?.as_deref()))
}

/// The label file at `path` and its [`revision`], from one read.
pub fn read_with_revision(path: &Path) -> Result<(Option<LabelFile>, String)> {
    let bytes = read_bytes(path)?;
    let rev = revision_of(bytes.as_deref());
    match bytes {
        None => Ok((None, rev)),
        Some(b) => Ok((Some(parse(path, &b)?), rev)),
    }
}

/// The label file at `path`: None when it does not exist; an error when it does not parse or
/// is of a newer version.
pub fn read(path: &Path) -> Result<Option<LabelFile>> {
    match read_bytes(path)? {
        None => Ok(None),
        Some(b) => parse(path, &b).map(Some),
    }
}

/// Why the bytes of a label file are no [`LabelFile`] of this build.
#[derive(Debug)]
enum Unparsed {
    /// Its `version` (this text) is newer than [`LABELS_VERSION`]: the file is whole, whatever the
    /// shape of the rest, and an updated build reads it.
    Newer(String),
    /// Anything else that does not parse.
    Damaged(serde_json::Error),
}

impl Unparsed {
    /// The error of a reader of `path`.
    fn at(self, path: &Path) -> anyhow::Error {
        match self {
            Self::Newer(v) => anyhow::anyhow!(
                "{}: label file version {v} is newer than this build understands",
                path.display()
            ),
            Self::Damaged(e) => {
                anyhow::Error::new(e).context(format!("parsing {}", path.display()))
            }
        }
    }
}

/// The version of a label file that does not parse as this build's, when it is a newer one: the
/// shape of the rest may have changed, so only `version` is looked at.
fn newer_version(bytes: &[u8]) -> Option<String> {
    #[derive(Deserialize)]
    struct Head {
        version: serde_json::Number,
    }
    let v = serde_json::from_slice::<Head>(bytes).ok()?.version;
    v.as_f64()
        .is_some_and(|n| n > f64::from(LABELS_VERSION))
        .then(|| v.to_string())
}

/// The label file in `bytes`. The version decides before anything else does: a file of a newer
/// version is [`Unparsed::Newer`] even when the rest does not parse here (`version` alone is read
/// only then, so a good file is parsed once). Stored overlap suggestions are brought within their
/// bounds ([`overlaps::shorten`]), so a frame that holds a longer one can be saved.
fn parse_bytes(bytes: &[u8]) -> Result<LabelFile, Unparsed> {
    let mut f: LabelFile = serde_json::from_slice(bytes)
        .map_err(|e| newer_version(bytes).map_or_else(|| Unparsed::Damaged(e), Unparsed::Newer))?;
    if f.version > LABELS_VERSION {
        return Err(Unparsed::Newer(f.version.to_string()));
    }
    overlaps::shorten(&mut f.overlap_suggestions);
    Ok(f)
}

fn parse(path: &Path, bytes: &[u8]) -> Result<LabelFile> {
    parse_bytes(bytes).map_err(|e| e.at(path))
}

/// Serializes label writes within the process (a save, an import and an auto-label run of the
/// same frame). Not reentrant: only [`write_lock`] takes it.
static WRITE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The folder lock of a dataset, a zero-byte file never deleted: at the dataset's root, so day
/// folders keep emptying for retention.
pub(crate) const LOCK_FILE: &str = ".labels.lock";
/// Longest wait for the folder lock. A write holds it for milliseconds, on Windows up to a second (it
/// retries while another program holds the file), but a bulk job in another process takes it again at
/// once, and a flush can take tens of milliseconds, so a waiter can miss many turns. Running out
/// means a stopped process: that one write goes on, saving winning over waiting, and the next one
/// waits again.
const LOCK_WAIT: Duration = Duration::from_secs(30);
/// How long a folder whose lock cannot work (it will not open or lock) goes without one before it
/// is tried again by a save. A lock that is merely held never gets this pause: every write tries it
/// again, or the next write would race the holder, with its work lost. Nor does a delete, which must
/// not go past a holder on the word of an earlier failure ([`unless_protected`]).
const LOCK_RETRY: Duration = Duration::from_secs(60);
/// Wait for a lock that outlasted [`LOCK_WAIT`] until it is next taken: writes still respect it
/// the moment it frees, without each costing the long wait while a process stays stopped.
const HELD_WAIT: Duration = Duration::from_secs(1);
/// Longest pause between tries of a held lock: short, to catch the moment a busy holder lets go.
const LOCK_POLL: Duration = Duration::from_millis(1);
/// Longest wait of [`unless_protected`]: retention is a chore, tried again at its next pass, and the
/// saves of this process wait behind it ([`WRITE_LOCK`]). Shorter in tests, where every label write of
/// every test waits behind it.
pub(crate) const DELETE_LOCK_WAIT: Duration =
    Duration::from_millis(if cfg!(test) { 200 } else { 2000 });

/// Locks that outlasted a wait, until they are next taken: see [`HELD_WAIT`].
static LONG_HELD: std::sync::Mutex<std::collections::BTreeSet<PathBuf>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Folders whose lock failed, with when: see [`LOCK_RETRY`]. A folder is listed from its first
/// failure until a lock works there again, so it warns once.
static NO_FOLDER_LOCK: std::sync::Mutex<BTreeMap<PathBuf, Instant>> =
    std::sync::Mutex::new(BTreeMap::new());

/// What [`write_lock`] holds, released on drop.
struct WriteGuard {
    /// Before `_process`: the folder lock goes first.
    _folder: Option<LockGuard>,
    _process: std::sync::MutexGuard<'static, ()>,
}

/// The dataset folder's [`LOCK_FILE`] for the label file at `path`; beside it when `path` is not
/// in the layout (`<dir>/<scene>/<camera>/<date>/<file>`).
fn lock_path(path: &Path) -> PathBuf {
    let mut up = path.ancestors().skip(3);
    let root = up
        .next()
        .and_then(Path::file_name)
        .and_then(|n| n.to_str())
        .filter(|n| layout::SCENES.contains(n))
        .and_then(|_| up.next())
        .or_else(|| path.parent())
        .unwrap_or(Path::new("."));
    root.join(LOCK_FILE)
}

/// Remember that `lock` failed; true the first time since a lock last worked there.
fn folder_lock_failed(lock: &Path) -> bool {
    let mut failed = NO_FOLDER_LOCK.lock_recover();
    failed.insert(lock.to_path_buf(), Instant::now()).is_none()
}

/// Going on without the lock of `lock`: one warning per folder.
fn without_folder_lock(lock: &Path, why: &str) {
    if folder_lock_failed(lock) {
        tracing::warn!(
            "label files: {why}, so {} locks nothing for now (a network share or read-only \
             folder, or a stopped process). Saves go on under this process's own lock; a \
             `blue-onyx-prism train` command writing this folder at the same moment could \
             overwrite one. Avoid running both, or move the folder to a local disk.",
            lock.display()
        );
    }
}

/// What [`take_folder_lock`] got.
enum FolderLock {
    Held(LockGuard),
    /// It cannot work here.
    Without,
    /// The dataset folder is not there: a write itself says so.
    Away,
    /// Another process kept it for the whole wait, or `keep_waiting` said stop.
    Busy,
}

/// The folder lock `lock`, waiting at most `wait` and while `keep_waiting` says yes. One that
/// cannot work is remembered ([`NO_FOLDER_LOCK`]).
fn take_folder_lock(lock: &Path, wait: Duration, keep_waiting: impl FnMut() -> bool) -> FolderLock {
    let pauses = Pauses::doubling(Duration::from_micros(100), LOCK_POLL);
    match take_lock(lock, wait, pauses, keep_waiting) {
        FileLock::Held(guard) => {
            LONG_HELD.lock_recover().remove(lock);
            NO_FOLDER_LOCK.lock_recover().remove(lock);
            FolderLock::Held(guard)
        }
        FileLock::Busy => FolderLock::Busy,
        FileLock::Broken(why) if why.no_folder() => FolderLock::Away,
        FileLock::Broken(why) => {
            without_folder_lock(lock, &format!("it {why}"));
            FolderLock::Without
        }
    }
}

/// The lock of the folder of the label file at `path` for a write, waiting at most `wait`, or None
/// to go on without it: another process writes the same files (`train autolabel` from the command
/// line), but a lock that fails or never comes must not stop a save. One that failed is left untried
/// for [`LOCK_RETRY`].
fn folder_lock(path: &Path, wait: Duration) -> Option<LockGuard> {
    let lock = lock_path(path);
    let failed = NO_FOLDER_LOCK.lock_recover().get(&lock).copied();
    if failed.is_some_and(|t| t.elapsed() < LOCK_RETRY) {
        return None;
    }
    let long_held = || LONG_HELD.lock_recover();
    let wait = if long_held().contains(&lock) {
        wait.min(HELD_WAIT)
    } else {
        wait
    };
    match take_folder_lock(&lock, wait, || true) {
        FolderLock::Held(guard) => Some(guard),
        FolderLock::Without | FolderLock::Away => None,
        FolderLock::Busy => {
            long_held().insert(lock.clone());
            tracing::warn!(
                "{} stayed held for {wait:?}, so this one label write goes on without it: \
                 another process may have stopped while writing. If it is running, its \
                 change to the same frame could be overwritten",
                lock.display()
            );
            None
        }
    }
}

/// The label write lock for the file at `path`: [`WRITE_LOCK`], then the lock of its dataset
/// folder. Held around one read-modify-rename only, never across a job.
fn write_lock(path: &Path) -> WriteGuard {
    let process = WRITE_LOCK.lock_recover();
    WriteGuard {
        _folder: folder_lock(path, LOCK_WAIT),
        _process: process,
    }
}

/// Write `f` to `path` atomically; the caller holds [`write_lock`].
fn write_locked(path: &Path, f: &LabelFile) -> Result<()> {
    let mut text = serde_json::to_vec_pretty(f)?;
    text.push(b'\n');
    let r =
        layout::write_atomic(path, &text).with_context(|| format!("writing {}", path.display()));
    repeats::written(path);
    index::written(path);
    r
}

/// Write `f` to `path` atomically (temporary file + rename).
pub fn write(path: &Path, f: &LabelFile) -> Result<()> {
    let _held = write_lock(path);
    write_locked(path, f)
}

/// Read-modify-write of the label file at `path` under the write lock: `f` gets the current
/// file (None when there is none) and returns the file to write (None = leave it). Returns
/// whether it wrote; a file that does not read is an error and stays as it is. `f` holds up every
/// writer of the folder, other processes too: keep it short.
pub fn update(
    path: &Path,
    f: impl FnOnce(Option<LabelFile>) -> Result<Option<LabelFile>>,
) -> Result<bool> {
    let _held = write_lock(path);
    match f(read(path)?)? {
        Some(new) => write_locked(path, &new).map(|()| true),
        None => Ok(false),
    }
}

/// What [`write_checked`] wrote.
#[derive(Debug)]
pub struct Checked {
    pub file: LabelFile,
    /// Where the bytes of the file it replaced are kept, when those did not parse.
    pub aside: Option<PathBuf>,
}

/// Why [`write_checked`] did not write. The label file is as it was in every case.
#[derive(Debug)]
pub enum NotWritten {
    /// The new file was refused by the caller's check.
    Invalid(anyhow::Error),
    /// The stored file is no longer at the expected revision (this is the current one).
    Conflict(String),
    /// The stored file could not be read, which says nothing about what is in it.
    Unreadable(anyhow::Error),
    /// The stored file is of a newer version: not damaged, only unknown to this build.
    Newer(anyhow::Error),
    /// The stored file does not parse and no copy of it could be kept.
    NotSetAside(anyhow::Error),
    /// The write failed.
    Failed(anyhow::Error),
}

/// Tag of a damaged label file set aside: `<stem>.labels.json.corrupt-<YYYYmmdd-HHMMSS>`
/// ([`crate::json_aside`]). The name ends in none of the suffixes a dataset walk takes, so an
/// aside is no label file, goes into no export and is deleted by nothing.
const ASIDE_TAG: &str = "corrupt";

/// Replace the whole label file at `path` (a review save) under the write lock: `check` gets the
/// stored file (None when there is none, or none that reads) and returns the file to write. With
/// `expected` (the [`revision`] the client read; `""` = there was no file) only a file still at
/// that revision is replaced.
///
/// A stored file is never lost: one that cannot be read or is of a newer version refuses the
/// write, and one that does not parse is copied aside first ([`crate::json_aside::keep_copy`]: a
/// copy, so that a write that then fails leaves the frame as it was). `check` runs before all of
/// that, so a file it refuses changes nothing on the disk.
pub fn write_checked(
    path: &Path,
    expected: Option<&str>,
    check: impl FnOnce(Option<&LabelFile>) -> Result<LabelFile>,
) -> Result<Checked, NotWritten> {
    write_checked_with(path, expected, check, &|path, bytes| {
        crate::json_aside::keep_copy(path, bytes, ASIDE_TAG).map(|(aside, _)| aside)
    })
}

/// [`write_checked`] with the step that keeps a damaged file's bytes given (tests make it fail).
fn write_checked_with(
    path: &Path,
    expected: Option<&str>,
    check: impl FnOnce(Option<&LabelFile>) -> Result<LabelFile>,
    keep: &dyn Fn(&Path, &[u8]) -> std::io::Result<PathBuf>,
) -> Result<Checked, NotWritten> {
    let _held = write_lock(path);
    let bytes = read_regular_retrying(path, MAX_LABEL_FILE_BYTES);
    let stored = match &bytes {
        Ok(Some(b)) => Some(parse_bytes(b)),
        _ => None,
    };
    let file = check(stored.as_ref().and_then(|s| s.as_ref().ok())).map_err(NotWritten::Invalid)?;
    let bytes = bytes.map_err(NotWritten::Unreadable)?;
    let current = revision_of(bytes.as_deref());
    if expected.is_some_and(|e| e != current) {
        return Err(NotWritten::Conflict(current));
    }
    let aside = match (stored, bytes) {
        (Some(Err(e @ Unparsed::Newer(_))), _) => return Err(NotWritten::Newer(e.at(path))),
        (Some(Err(e @ Unparsed::Damaged(_))), Some(b)) => {
            let e = e.at(path);
            let aside = keep(path, &b).map_err(|io| {
                NotWritten::NotSetAside(
                    anyhow::Error::new(io).context(format!("{e:#}; keeping a copy of it failed")),
                )
            })?;
            tracing::warn!(
                "a save replaces a damaged label file ({e:#}); what was in it is kept as {}",
                aside.display()
            );
            Some(aside)
        }
        _ => None,
    };
    write_locked(path, &file).map_err(NotWritten::Failed)?;
    Ok(Checked { file, aside })
}

/// [`read_regular`], tried again as [`crate::json_aside::read_retrying`] does while the system
/// refuses the read (antivirus or a backup can hold a file for a moment).
fn read_regular_retrying(path: &Path, max: u64) -> Result<Option<Vec<u8>>> {
    use crate::json_aside::{READ_RETRY, READ_TRIES};
    for _ in 1..READ_TRIES {
        match read_regular(path, max) {
            Err(e) if e.downcast_ref::<std::io::Error>().is_some() => {
                std::thread::sleep(READ_RETRY);
            }
            r => return r,
        }
    }
    read_regular(path, max)
}

/// The label file of the frame image `jpg` (`<stem>.jpg` -> `<stem>.labels.json`).
pub fn path_of_frame(jpg: &Path) -> PathBuf {
    jpg.with_extension(LABELS_SUFFIX.trim_start_matches('.'))
}

/// True when retention must keep the frame of the label file at `path`: it holds a human decision
/// ([`LabelFile::has_human_decision`]), boxes await a reviewer ([`LabelFile::awaits_review`]), or it
/// cannot be read (it may hold either).
pub fn is_protected(path: &Path) -> bool {
    keeps_frame(read(path))
}

/// [`is_protected`] of a label file as [`read`].
fn keeps_frame(label_file: Result<Option<LabelFile>>) -> bool {
    match label_file {
        Ok(None) => false,
        Ok(Some(f)) => f.has_human_decision() || f.awaits_review(),
        Err(e) => {
            tracing::debug!("retention: keeping the frame of an unreadable label file: {e:#}");
            true
        }
    }
}

/// What [`unless_protected`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Removal<T> {
    /// `delete` ran: its answer.
    Done(T),
    /// The label file must stay, and its frame with it.
    Protected,
    /// The dataset folder is not there, or no label file was found in a day folder that cannot be
    /// looked at: nothing is known of the frame.
    Away,
    /// Another process held the folder lock for the whole wait, or this thread was asked to stop.
    Busy,
}

/// Run `delete` under the write lock unless the label file at `path` is protected
/// ([`is_protected`]), so a save cannot land between the check and the delete. "No label file"
/// counts only in a folder that can be looked at, asked in the order of [`layout::file_gone`], which
/// says why.
///
/// A held folder lock is waited for up to [`DELETE_LOCK_WAIT`] (less when the collector thread
/// running this is asked to stop, [`super::stop_requested`]), then nothing is deleted. A save goes
/// on without it, a delete must not: the holder may be writing a person's work on this very frame.
/// It leaves no mark in [`LONG_HELD`]: so short a wait says nothing about a stopped holder, and
/// would cut the next save's own wait down to [`HELD_WAIT`]. Where locks cannot work, the write lock
/// of this process is enough, or such a dataset would never be cleaned; each delete finds that out
/// for itself, never from an earlier failure ([`LOCK_RETRY`]).
pub fn unless_protected<T>(path: &Path, delete: impl FnOnce() -> T) -> Removal<T> {
    // Dropped in reverse: the folder lock goes first.
    let _process = WRITE_LOCK.lock_recover();
    let keep_waiting = || !super::stop_requested();
    let _folder = match take_folder_lock(&lock_path(path), DELETE_LOCK_WAIT, keep_waiting) {
        FolderLock::Held(guard) => Some(guard),
        FolderLock::Without => None,
        FolderLock::Away => return Removal::Away,
        FolderLock::Busy => return Removal::Busy,
    };
    let mut label_file = read(path);
    if matches!(label_file, Ok(None)) {
        if !path.parent().is_some_and(Path::is_dir) {
            return Removal::Away;
        }
        label_file = read(path);
    }
    if keeps_frame(label_file) {
        return Removal::Protected;
    }
    let out = delete();
    repeats::written(path);
    index::written(path);
    Removal::Done(out)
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
    /// Scene, camera and day folders that exist but could not be listed: their frames are in
    /// neither list.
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
        let rd = match std::fs::read_dir(&day) {
            Ok(rd) => rd,
            Err(e) => {
                if e.kind() != std::io::ErrorKind::NotFound {
                    out.unreadable.push(day);
                }
                continue;
            }
        };
        // The listing says what is a regular file, so a frame costs no look of its own.
        let (mut names, mut images) = (Vec::new(), HashSet::new());
        for name in rd
            .flatten()
            .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
            .filter_map(|e| e.file_name().to_str().map(str::to_string))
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
            if images.contains(&image) || day.join(image).is_file() {
                out.files.push((rel, day.join(n)));
            } else {
                out.orphans.push((rel, day.join(n)));
            }
        }
    }
    out
}

#[cfg(test)]
pub(crate) mod tests_support;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
