//! What a label file holds: [`LabelFile`] with its boxes ([`LabelBox`]) and what they say (who
//! proposed a box, the decision on it, the auto-labelers' evidence), the limits of its fields, and the
//! rules that read a box alone: which boxes are labels, ignore regions, hard negatives or set aside
//! ([`LabelBox::is_dismissed`]), the size floor ([`under_floor`]) and the cover rule ([`covers`]).
//!
//! The order of the fields of [`LabelFile`] and [`LabelBox`] is the order they are stored in: another
//! one gives the same labels new bytes, and so a new [`super::revision`].

use super::{area, inside_share, iou};
use super::{bulk, overlaps, refine, repeats, spots, stacks};
use crate::model::coco::same_class;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// Version of the label file ([`LabelFile::version`]). Files of a newer version are skipped.
pub const LABELS_VERSION: u32 = 1;
/// [`LabelBox::reason`] of a box rejected by the page's "Reject the rest". It counts for the repeats
/// history and spot memory: in a time-ordered simulation on one camera, leaving it out kept 1.96
/// boxes per frame visible against 1.43, and counting it hid 1 real object of 346.
pub const REST_REASON: &str = "rest_rejected";
/// Most boxes in one label file.
pub const MAX_BOXES: usize = 500;
/// Longest box label.
pub const MAX_LABEL_LEN: usize = 64;
/// Smallest box side (pixels) kept at save.
pub const MIN_BOX_PX: f32 = 1.0;
/// IoU at or above which a proposal matches an existing box ([`super::merge_proposals`]).
pub const MATCH_IOU: f32 = 0.5;
/// IoU at or above which two pre-filled boxes of one label are the same box ([`super::prefill()`]).
pub const DUP_IOU: f32 = 0.95;
/// Longest [`LabelFile::disagreement`] note, in characters ([`super::normalize()`] refuses a longer one).
pub const MAX_DISAGREEMENT_LEN: usize = 500;
/// Most entries of [`AutoInfo::labelers`] ([`super::normalize()`] refuses more).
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
    /// The offline auto-labeler (training env), merged through [`super::merge_proposals`].
    Auto,
    /// Drawn by the reviewer.
    Human,
}

/// The reviewer's decision on a box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BoxState {
    /// Not decided yet (pre-fill, proposals). A reviewed file has none: see [`super::resolve_pending`].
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
    /// A reason this build does not know (kept as written, checked by [`super::normalize()`]).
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
    /// an ignore region ([`LabelBox::is_ignore`]), an attribute in COCO. [`super::normalize()`] clears it on
    /// a rejected box.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub difficult: bool,
    /// Why the reviewer rejected the box (optional; absent = a plain false positive).
    /// [`super::normalize()`] clears it unless the box is rejected.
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
/// export ([`super::export`]: such a training box is exported as an ignore region) and by the dataset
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
    /// checks the filter ([`Counts`](super::queue::Counts) `audit_accepted` / `audit_rejected`).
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

    /// The class the model gave, when a person gave the box another one (by hand or by accepting a
    /// suggestion). None without a [`Self::model_label`], with a blank one, and for another
    /// spelling of the same class ([`same_class`]: the pre-fill's or a run's `motorbike` to
    /// `motorcycle`), which nobody decided. With a class list that holds both spellings, a person's
    /// change between them reads as a respelling too. Not what deletion asks:
    /// [`Self::has_human_decision`] takes a blank name for another class.
    pub fn relabelled_from(&self) -> Option<&str> {
        let m = self.model_label.as_deref()?.trim();
        (!m.is_empty() && !same_class(m, self.label.trim())).then_some(m)
    }

    /// Set aside by a labelers run, for its score or for its spot, or by the size floor rule
    /// ([`bulk::is_dismissal`]): rejected, so no label and no live box, but nobody judged it, so no
    /// negative and no decision either. A reviewer's own verdict clears the reason ([`super::normalize()`]).
    pub fn is_dismissed(&self) -> bool {
        self.state == BoxState::Rejected && bulk::is_dismissal(self.reason.as_deref())
    }

    /// The box shows a person's hand on an unreviewed frame: drawn, moved, a model's box relabelled to
    /// another class, marked unsure, or accepted or rejected by anything but a machine rule (a labelers
    /// run's dismissal or parked-spot accept, a bulk reject by score, class or as a stacked duplicate).
    /// A spot edit counts: the reviewer chose that spot. Another spelling of the same class
    /// ([`same_class`]: the pre-fill's or a run's `motorbike` to `motorcycle`) says nothing either way.
    /// Retention deletes by this answer, so on a model's box any `model_label` not known to be its
    /// class, a blank one too, counts as another class. On an auto-labeler's box `model_label` is not
    /// asked.
    pub(crate) fn has_human_decision(&self) -> bool {
        let other_class = self
            .model_label
            .as_deref()
            .is_some_and(|m| !same_class(m.trim(), &self.label));
        if self.source == Source::Human
            || self.orig_bbox.is_some()
            || self.difficult
            || (self.source == Source::Model && other_class)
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
    /// reviewer's own verdict ends the mark ([`super::normalize()`]).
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

    pub(super) fn proposal(
        d: &super::super::record::Det,
        origin: Origin,
        reason: Option<String>,
    ) -> Self {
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
pub const MAX_AUTO_RUN_CLASSES: usize = super::super::config::MAX_CLASSES;

/// How the Review tab chose the frame a reviewer saved ([`LabelFile::review_pick`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReviewPick {
    /// A random pick ([`super::recommend::interleave`]): a frame of the fixed pool
    /// ([`super::recommend::in_pool`]) served in its slot whatever it shows, so results can be checked on
    /// frames nobody chose. The save keeps it only on a pool frame.
    Random,
    /// A value this build does not know (a newer build's): kept and written back as it was
    /// (checked by [`super::normalize()`]), as [`RejectReason::Other`] is, so a save or an X-AnyLabeling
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
    /// [`super::classes_version`] of the class list the review used.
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
    /// reviewer looking at the frame. [`super::normalize()`] clears it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bulk_accepted: bool,
    /// A spot edit ("reject / accept this spot everywhere", [`repeats`]) changed boxes of this
    /// unreviewed frame: with no pending box left it is a repeat-only frame
    /// ([`repeats::repeats_only`]). [`super::normalize()`] clears it once the frame is reviewed or skipped.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub repeat_spot: bool,
    /// The reviewer saved the frame with stacked or overlapping boxes still on it: they looked and
    /// kept them (two real nested cars). `auto=overlaps` passes the frame over and the bulk reject
    /// leaves it alone ([`stacks`]). The Review tab sets it on a reviewed save; [`super::merge_proposals`]
    /// clears it when a box is added (the look did not cover that box).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub overlaps_checked: bool,
    /// A rerun's new boxes took [`Self::overlaps_checked`] off this frame
    /// (`autolabel::triage::apply_missing`). [`bulk::restore_reopened`] gives it back once those
    /// boxes are all rejected: what is left is what the reviewer checked. A spot accept of a new box
    /// ends it, and so do a restore and a save ([`super::normalize()`]).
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
