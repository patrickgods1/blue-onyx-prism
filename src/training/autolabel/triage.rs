//! The service's half of auto-labelling (pure): the proposals `scripts/autolabel.py` returns
//! ([`FrameProposals`]), the triage rule ([`triage`]), proposals to pending `source: auto` label
//! boxes ([`to_boxes`], labels mapped onto the class list's spelling by [`map_label`]) and their
//! merge into a label file ([`apply`]: evidence on boxes it confirms, class suggestions on
//! pending boxes it labels otherwise, then [`labels::merge_proposals`]); and for runs with a model
//! ([`model_boxes`], [`model_triage`]: `review`, or `accept` at a pre-accept score), the
//! disagreement of its detections with the reviewed labels ([`disagreement`]); and for a
//! `missing_only` run, the objects a reviewed frame has no box for ([`apply_missing`], which
//! bypasses [`apply`] and [`labels::merge_proposals`] on purpose). A labelers run writes through
//! [`apply_labelers`]: what a frame takes depends on its status when the file is written, a
//! reviewed frame only takes the confident new objects past its gate ([`gate_drop`]), and every
//! frame takes the labelers' votes on boxes they found again ([`vote`]). A run with a model votes
//! the same way ([`apply_relabel`]); a `missing_only` run does not. On a frame no reviewer has
//! decided, [`tier`] sorts a labelers run's new boxes into dismissed, likely and the rest, then
//! [`apply_spots`] applies what the reviewer taught about fixed places of the camera
//! ([`labels::spots`]): rejected spots hide boxes, parked spots accept them.
//!
//! This file has the scores and limits of all of it and what a labelers run writes: the gate, the
//! tiers, the spots and [`apply_labelers`]. The parts:
//! - `propose`: a line of the script, its triage, and the boxes made of it;
//! - `merge`: [`apply`], the votes, and dismissed boxes a run finds again, for both kinds of runs;
//! - `model`: a model's detections: their boxes, the disagreement and [`apply_relabel`];
//! - `missing`: [`apply_missing`] and the frames it may look at.

use super::MISSING_THRESHOLD;
use super::night::MDV6_KEY;
use crate::collect::labels::repeats::same_object;
use crate::collect::labels::spots::{CameraMemory, PARKED_REASON};
use crate::collect::labels::{
    self, BoxState, LabelBox, LabelFile, MATCH_IOU, ParkedMark, Source, Status, Triage, VlmCheck,
    iou,
};
// What the tests take through `use super::*` since the cover rule moved to the labels module.
#[cfg(test)]
use crate::collect::labels::{inside_share, stacks::DUPLICATE_REASON};
pub use crate::model::coco::map_label;
use crate::resources::catalog::SAM3_KEY;

mod merge;
mod missing;
mod model;
mod propose;

pub use merge::{ApplyReport, FloorAt, apply};
use merge::{undismiss_found, vote};
use missing::unjudged_reject;
pub use missing::{MissingReport, apply_missing, missing_scope, unreviewed_scope};
pub use model::{
    Det, ModelRun, RelabelReport, apply_relabel, apply_relabel_at, disagreement, model_boxes,
    model_triage,
};
use propose::siglip_objection;
pub use propose::{
    Boxes, ENHANCED_ONLY_WHY, ENHANCED_RAISED_WHY, FrameProposals, MdCounts, Proposal, VlmOut,
    enhanced_evidence, mdv6_only, night_review, to_boxes, to_boxes_counted, triage,
};

/// Fused score at or above which a box both labelers found is accepted.
pub const ACCEPT_SCORE: f32 = 0.6;
/// `missing_only`: IoU at or above which a training or pending box of the same object covers a
/// detection ([`apply_missing`]). Lower than [`MATCH_IOU`]: a loosely drawn box still labels the
/// object. The cover rule's own ([`labels::COVER_IOU`]).
pub const MISSING_IOU: f32 = labels::COVER_IOU;
/// `missing_only`: share of a detection inside a training or pending box of the same object at
/// which that box covers it ([`apply_missing`]). The cover rule's own ([`labels::COVER_INSIDE`]).
pub const MISSING_INSIDE: f32 = labels::COVER_INSIDE;

// The tiers of a labelers run's boxes ([`tier`]), measured in `docs/training/autolabel.md`
// "Measuring auto-label". Change them only after running `scripts/research/eval_autolabel.py`.

/// Fused score below which a box is dismissed: 5% real on public sets, 0% on a fixed camera.
pub const DISMISS_SCORE: f32 = 0.15;
/// Fused score from which a box with a VLM yes is likely real: 77% / 96% real.
pub const LIKELY_SCORE: f32 = 0.25;
/// Classes never dismissed: 10.7% of real trucks scored below [`DISMISS_SCORE`].
pub const NEVER_DISMISSED: [&str; 1] = ["truck"];
/// One box in this many that would be dismissed stays visible, so that the filter can be checked
/// (about 2%).
pub const AUDIT_ONE_IN: u32 = 50;
/// The reason an audit sample shows on the Review tab.
pub const AUDIT_WHY: &str = "audit sample: normally hidden";
/// Fused score from which a box stays visible at a rejected spot, whatever the spot's record:
/// a real object at a bad spot on an unlucky frame.
pub const SPOT_KEEP_SCORE: f32 = 0.5;
/// The reason a box at a parked spot stays flagged: the VLM said no, so the object may have left.
pub const PARKED_GONE_WHY: &str =
    "at a parked spot, but the VLM sees nothing there: it may have left";

/// Why a proposal may not reopen a reviewed frame ([`gate_drop`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateDrop {
    /// The labelers do not agree and no labeler reached [`MISSING_THRESHOLD`].
    LowScore,
    /// The VLM said no, or SigLIP ranks another species first.
    Objected,
    /// It sits on a decided box of another object.
    OtherObject,
    /// It sits on a rejected box of the object that no reviewer judged ([`unjudged_reject`]).
    OnReject,
    /// One labeler found it and the VLM did not say yes (it did not run or skipped the box).
    Unchecked,
}

/// The proposals the gate of a reviewed frame left out, per reason (each one counted once, at the
/// first reason that applies, in this order).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GateReport {
    /// The labelers do not agree and no labeler reached [`MISSING_THRESHOLD`].
    pub low_score: usize,
    /// The VLM said no, or SigLIP ranks another species first.
    pub objected: usize,
    /// On a decided box of another object at IoU >= [`MATCH_IOU`].
    pub other_object: usize,
    /// On a rejected box of the object no reviewer judged, at IoU >= [`MATCH_IOU`].
    pub on_reject: usize,
    /// One labeler found it and the VLM did not say yes. Like the other reasons this comes before
    /// [`apply_missing`], so it also counts a box that only repeats one already on the frame.
    pub unchecked: usize,
}

impl GateReport {
    pub fn total(&self) -> usize {
        self.low_score + self.objected + self.other_object + self.on_reject + self.unchecked
    }
}

/// What [`apply_labelers`] did. `apply` is the unreviewed path's, `gate` and `missing` the reviewed
/// path's.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LabelersReport {
    pub apply: ApplyReport,
    pub gate: GateReport,
    pub missing: MissingReport,
    /// Existing boxes that gained a labeler ([`vote`]).
    pub votes: usize,
    /// Proposals a skipped or confirmed-empty frame took no box for.
    pub closed: usize,
    /// New boxes dismissed ([`Tier::Dismissed`]).
    pub dismissed: usize,
    /// New boxes kept visible to check the dismissals ([`Tier::Audit`]).
    pub audit: usize,
    /// New boxes likely real ([`Tier::Likely`]).
    pub likely: usize,
    /// New boxes dismissed at a rejected spot ([`apply_spots`]).
    pub spot_dismissed: usize,
    /// Pending boxes accepted at a parked spot ([`apply_spots`]).
    pub parked_accepted: usize,
    /// Of `parked_accepted`, boxes this run added.
    pub parked_new: usize,
}

impl LabelersReport {
    /// The boxes changed for a reviewer: the frame is queued for review. A vote is no such change.
    pub fn for_review(&self) -> bool {
        self.apply.for_review() || self.missing.candidates() > 0
    }
}

/// How [`apply_labelers`] treats a frame, from its status now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LabelersPath {
    /// No review so far: [`apply`].
    Merge,
    /// A reviewer's labels: the gate, then [`apply_missing`].
    Gated,
    /// Decided as a whole (skipped, or confirmed empty on any status: a save refuses a training
    /// box there): no box comes in.
    Closed,
}

/// A frame a re-label sent back ([`LabelFile::disagreement`]) still holds a reviewer's decisions, so
/// it takes the reviewed path too: the default `status=unreviewed` selects it, and [`apply`] would
/// write on those decisions and add every proposal.
fn labelers_path(f: &LabelFile) -> LabelersPath {
    let reviewed = f.status == Status::Reviewed
        || (f.status == Status::Unreviewed && f.disagreement.is_some());
    if f.status == Status::Skipped || f.empty_confirmed {
        LabelersPath::Closed
    } else if reviewed {
        LabelersPath::Gated
    } else {
        LabelersPath::Merge
    }
}

/// Why the proposal `p` may not reopen the reviewed frame `f` (None: it may). It passes when the
/// labelers agree or its best source score reaches [`MISSING_THRESHOLD`] (the source's, because the
/// fused score halves a box one labeler found), no check objects, it sits on no decided box of
/// another object ([`apply_missing`] compares boxes of one object only, so a `dog` on an accepted
/// `cat` would pass it) and on no [`unjudged_reject`] (which [`apply_missing`] would overwrite: on a
/// labelers run a rejected box never changes, `--missing-only` is the run that may replace one), and
/// a box only one labeler found has a VLM yes. A check that did not run or gave no clear answer is
/// no evidence: `--vlm off`, a box under `--vlm-min-score` and an unclear reply (`vlm_skipped`, which
/// no field here reads) all leave `vlm` empty, and such a lone box cannot reopen a frame at any score.
fn gate_drop(f: &LabelFile, p: &LabelBox) -> Option<GateDrop> {
    let lone = p.auto.agree != Some(true);
    let best = p.auto.labelers.values().copied().fold(0.0, f32::max);
    if lone && best < MISSING_THRESHOLD {
        return Some(GateDrop::LowScore);
    }
    if p.auto.vlm.as_ref().is_some_and(|v| !v.ok)
        || siglip_objection(&p.label, &p.auto.species_scores).is_some()
    {
        return Some(GateDrop::Objected);
    }
    let here = |b: &LabelBox| iou(&b.bbox, &p.bbox) >= MATCH_IOU;
    let other_object = |b: &LabelBox| !same_object(&b.label, &p.label);
    // A dismissed box is no decision: nobody said what is there.
    if f.boxes
        .iter()
        .any(|b| b.state != BoxState::Pending && !b.is_dismissed() && other_object(b) && here(b))
    {
        return Some(GateDrop::OtherObject);
    }
    if f.boxes
        .iter()
        .any(|b| !other_object(b) && unjudged_reject(b) && here(b))
    {
        return Some(GateDrop::OnReject);
    }
    if lone && !p.auto.vlm.as_ref().is_some_and(|v| v.ok) {
        return Some(GateDrop::Unchecked);
    }
    None
}

/// The reason a box past the gate carries on the Review tab.
fn gate_reason(p: &LabelBox) -> String {
    let best = p.auto.labelers.iter().max_by(|a, b| a.1.total_cmp(b.1));
    match best {
        Some((k, s)) if p.auto.agree != Some(true) => {
            format!("new on a reviewed frame: {k} at {s:.2}")
        }
        _ => "new on a reviewed frame: the labelers agree".to_string(),
    }
}

/// How much a reviewer should trust a new box of a labelers run ([`tier`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// Too unlikely to show: rejected with [`labels::bulk::DISMISSED_REASON`], recoverable on the
    /// Review tab.
    Dismissed,
    /// Would be dismissed, but [`audit_sample`] keeps it visible to check the filter.
    Audit,
    /// Shown first ([`labels::AutoInfo::likely`]).
    Likely,
    /// Everything else: visible, shown after the likely boxes.
    Unlikely,
}

/// Whether a box is among the [`AUDIT_ONE_IN`] kept back from dismissal: a hash of its frame, label
/// and whole-pixel box, so a rerun gives the same box the same answer.
pub fn audit_sample(frame: &str, label: &str, bbox: &[f32; 4]) -> bool {
    use sha2::Digest;
    let [x0, y0, x1, y1] = bbox;
    let key = format!("{frame}\n{label}\n{x0:.0},{y0:.0},{x1:.0},{y1:.0}");
    let digest = sha2::Sha256::digest(key.as_bytes());
    let n = digest
        .iter()
        .take(4)
        .fold(0u32, |n, b| (n << 8) | u32::from(*b));
    n % AUDIT_ONE_IN == 0
}

/// A pending auto box with no sign of a reviewer.
fn untouched(b: &LabelBox) -> bool {
    b.state == BoxState::Pending
        && b.source == Source::Auto
        && b.orig_bbox.is_none()
        && !b.difficult
        && b.reject_reason.is_none()
}

fn found_by_sam3(b: &LabelBox) -> bool {
    b.auto.labelers.contains_key(SAM3_KEY)
}

/// [`LIKELY_SCORE`] and a yes to the yes/no question.
fn is_likely(b: &LabelBox, score: f32) -> bool {
    score >= LIKELY_SCORE && b.auto.vlm.as_ref().is_some_and(VlmCheck::says_yes)
}

/// The [`Tier`] of `b`, a box of a labelers run on `frame` (thresholds and their measured reasons
/// above [`DISMISS_SCORE`]). Only a pending auto box with no sign of a reviewer gets a tier other
/// than [`Tier::Unlikely`].
///
/// - Likely: fused score >= [`LIKELY_SCORE`] and a yes to the yes/no question. An older run's
///   seven-way VLM answer is never one.
/// - Dismissed: fused score < [`DISMISS_SCORE`], not triaged `accept`, not of a class in
///   [`NEVER_DISMISSED`], not found by SAM 3, not found or voted for by MegaDetector (its score is
///   its own, and its vote is evidence the fused score does not hold), no [`enhanced_evidence`]
///   (scores of the enhanced copy were never measured), and `sam3_run` false (the thresholds were
///   measured on MM-Grounding-DINO + RF-DETR on original frames). Only the score decides: a VLM no never hides a box, 40% of
///   those were real on public sets. A class only one labeler can report is not halved by the
///   fusion, so it stays at or above that labeler's threshold (0.2 for MM-Grounding-DINO).
pub fn tier(b: &LabelBox, frame: &str, sam3_run: bool) -> Tier {
    let Some(score) = b.score.filter(|_| untouched(b)) else {
        return Tier::Unlikely;
    };
    if is_likely(b, score) {
        return Tier::Likely;
    }
    let protected = sam3_run
        || found_by_sam3(b)
        || b.auto.labelers.contains_key(MDV6_KEY)
        || enhanced_evidence(b)
        || b.auto.triage == Some(Triage::Accept)
        || NEVER_DISMISSED
            .iter()
            .any(|c| c.eq_ignore_ascii_case(b.label.trim()));
    if score >= DISMISS_SCORE || protected {
        Tier::Unlikely
    } else if audit_sample(frame, &b.label, &b.bbox) {
        Tier::Audit
    } else {
        Tier::Dismissed
    }
}

/// Give the boxes of `f` from index `from` on their [`tier`], counted in `r`.
fn apply_tiers(f: &mut LabelFile, from: usize, frame: &str, name: &str, r: &mut LabelersReport) {
    for b in f.boxes.iter_mut().skip(from) {
        match tier(b, frame, name == SAM3_KEY) {
            Tier::Dismissed => {
                b.state = BoxState::Rejected;
                b.reason = Some(labels::bulk::DISMISSED_REASON.into());
                r.dismissed += 1;
            }
            Tier::Audit => {
                b.auto.audit = true;
                b.auto.why.push(AUDIT_WHY.to_string());
                r.audit += 1;
            }
            Tier::Likely => {
                b.auto.likely = true;
                r.likely += 1;
            }
            Tier::Unlikely => {}
        }
    }
}

/// The spots of a frame's camera for a run ([`labels::spots::Snapshot`]).
#[derive(Debug, Clone, Copy)]
pub struct FrameSpots<'a> {
    pub memory: &'a CameraMemory,
    pub width: u32,
    pub height: u32,
}

/// Whether `b`, a new box at a rejected spot, stays visible at fused score `score`. The truck
/// exception of [`tier`] is not here: that one is about the score, a spot rests on a reviewer's
/// own look.
fn spot_keeps(b: &LabelBox, score: f32) -> bool {
    score >= SPOT_KEEP_SCORE || is_likely(b, score) || b.auto.triage == Some(Triage::Accept)
}

/// What the reviewer taught about the camera's places, on the boxes of `f` after [`apply_tiers`].
/// Not on a SAM 3 run or a box SAM 3 found: its boxes never get past a reviewer unseen.
///
/// - Parked spot ([`CameraMemory::parked_at`]: the exact label, IoU >= 0.8), any pending auto box
///   with no sign of a reviewer and no class suggestion, an [`AUDIT_ONE_IN`] sample and a box only
///   MegaDetector found ([`mdv6_only`], never accepted on its word) and one with
///   [`enhanced_evidence`] excepted:
///   accepted, [`PARKED_REASON`], so it leaves the frame's undecided count. The frame stays
///   unreviewed and is marked [`LabelFile::repeat_spot`]. A VLM no in the yes/no contract leaves it
///   pending and flagged instead: the car may have left.
/// - Rejected spot ([`CameraMemory::rejections_at`]), only the boxes this run added (from index
///   `from` on) and not near a parked spot: dismissed with
///   [`labels::bulk::SPOT_DISMISSED_REASON`], unless [`spot_keeps`]; an [`audit_sample`] stays
///   visible as [`Tier::Audit`] does.
fn apply_spots(
    f: &mut LabelFile,
    from: usize,
    frame: &str,
    name: &str,
    spots: FrameSpots<'_>,
    r: &mut LabelersReport,
) {
    if name == SAM3_KEY {
        return;
    }
    let FrameSpots {
        memory,
        width,
        height,
    } = spots;
    let before = r.parked_accepted;
    for (i, b) in f.boxes.iter_mut().enumerate() {
        if !untouched(b) || found_by_sam3(b) || b.auto.audit {
            continue;
        }
        if let Some(p) = memory.parked_at(b, width, height) {
            if mdv6_only(&b.auto.labelers) || enhanced_evidence(b) {
                continue;
            }
            if b.auto.vlm.as_ref().is_some_and(VlmCheck::says_no) {
                b.auto.triage = Some(Triage::Review);
                if !b.auto.why.iter().any(|w| w == PARKED_GONE_WHY) {
                    b.auto.why.push(PARKED_GONE_WHY.to_string());
                }
            } else if b.auto.auto_label.as_ref().is_none_or(|l| *l == b.label) {
                b.state = BoxState::Accepted;
                b.reason = Some(PARKED_REASON.to_string());
                b.auto.parked = Some(ParkedMark {
                    since: p.from.clone(),
                    bbox: p.bbox,
                });
                r.parked_accepted += 1;
                r.parked_new += usize::from(i >= from);
            }
            continue;
        }
        let Some(score) = b.score.filter(|_| i >= from) else {
            continue;
        };
        let n = memory.rejections_at(b, frame, width, height);
        if n == 0 || spot_keeps(b, score) || memory.parked_near(b, width, height) {
            continue;
        }
        if audit_sample(frame, &b.label, &b.bbox) {
            b.auto.audit = true;
            b.auto.why.push(AUDIT_WHY.to_string());
            r.audit += 1;
        } else {
            b.state = BoxState::Rejected;
            b.reason = Some(labels::bulk::SPOT_DISMISSED_REASON.into());
            b.auto.spot_rejections = u32::try_from(n).ok();
            r.spot_dismissed += 1;
        }
    }
    if r.parked_accepted > before {
        f.repeat_spot = true;
        // The look that flag remembers did not cover this box.
        f.checked_before_reopen = false;
    }
}

/// Merge the proposals of a labelers run into `f`, by the frame's status now (the caller holds the
/// write lock, so a frame reviewed while the run looked at it counts as reviewed):
///
/// | Frame | Result |
/// |---|---|
/// | Unreviewed, not sent back | [`apply`], then votes, then the new boxes' [`tier`], then `spots` ([`apply_spots`]) |
/// | Reviewed, or sent back by a re-label | votes, the gate ([`gate_drop`]), then [`apply_missing`] |
/// | Confirmed empty, any status | votes: a save refuses a training box on such a frame |
/// | Skipped | votes: a skipped frame must not come back and reach an export by a bulk accept |
///
/// On those last three rows accepted and rejected boxes keep everything but what a vote adds to
/// `labelers`. A box past the gate gets a reason and triage `review`; a frame that gains one goes
/// back to `unreviewed` with a `disagreement` note naming `name` (one short name, `sam3`, not the
/// run's joined list) and loses [`LabelFile::bulk_accepted`]: a reviewer has to look at it now.
/// `frame` (`<scene>/<camera>/<date>/<stem>.jpg`) seeds the [`audit_sample`]. `spots` is None for a
/// camera without a snapshot.
pub fn apply_labelers(
    f: &mut LabelFile,
    boxes: Vec<LabelBox>,
    name: &str,
    frame: &str,
    spots: Option<FrameSpots<'_>>,
) -> LabelersReport {
    apply_labelers_at(f, boxes, name, frame, spots, None)
}

/// [`apply_labelers`] knowing the size floor on this frame (`floor`; None = not known): a size
/// floor dismissal comes back only for a find the floor does not cover ([`undismiss_found`]).
pub fn apply_labelers_at(
    f: &mut LabelFile,
    boxes: Vec<LabelBox>,
    name: &str,
    frame: &str,
    spots: Option<FrameSpots<'_>>,
    floor: Option<FloorAt>,
) -> LabelersReport {
    let mut r = LabelersReport::default();
    let path = labelers_path(f);
    if path == LabelersPath::Merge {
        undismiss_found(f, &boxes, floor);
    }
    let existing = f.boxes.len();
    match path {
        LabelersPath::Merge => {
            // After `apply`: a vote on a box without evidence would stop it taking the proposal's.
            r.apply = apply(f, boxes.clone());
            r.votes = vote(f, &boxes, existing);
            // Only the boxes this run added: a stored box is never tiered again.
            apply_tiers(f, existing, frame, name, &mut r);
            if let Some(spots) = spots {
                apply_spots(f, existing, frame, name, spots, &mut r);
            }
        }
        LabelersPath::Closed => {
            r.votes = vote(f, &boxes, existing);
            r.closed = boxes.len();
        }
        LabelersPath::Gated => {
            r.votes = vote(f, &boxes, existing);
            let mut passed = Vec::with_capacity(boxes.len());
            for mut p in boxes {
                match gate_drop(f, &p) {
                    Some(GateDrop::LowScore) => r.gate.low_score += 1,
                    Some(GateDrop::Objected) => r.gate.objected += 1,
                    Some(GateDrop::OtherObject) => r.gate.other_object += 1,
                    Some(GateDrop::OnReject) => r.gate.on_reject += 1,
                    Some(GateDrop::Unchecked) => r.gate.unchecked += 1,
                    None => {
                        p.auto.why.push(gate_reason(&p));
                        passed.push(p);
                    }
                }
            }
            r.missing = apply_missing(f, passed, name);
            if r.missing.candidates() > 0 {
                f.bulk_accepted = false;
            }
        }
    }
    r
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
