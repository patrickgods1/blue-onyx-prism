//! What a labelers run and a run with a model share when they write a label file: the merge of
//! proposals ([`apply`]), the votes on boxes found again ([`vote`]), and the dismissed boxes a new
//! find brings back ([`undismiss_found`]).

use crate::collect::labels::repeats::same_object;
use crate::collect::labels::stacks::STACK_IOU;
use crate::collect::labels::{
    self, BoxState, LabelBox, LabelFile, MATCH_IOU, MergeReport, Triage, iou, merge_proposals,
};

/// What [`apply`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApplyReport {
    pub merge: MergeReport,
    /// Existing boxes of the proposal's label that got its evidence.
    pub annotated: usize,
    /// Pending boxes of another label that got the proposal's class as a suggestion.
    pub class_suggestions: usize,
    /// Proposals [`merge_proposals`] would have added with no room left in the file
    /// ([`labels::MAX_BOXES`], the most a Review save takes): left out, the last first.
    pub full: usize,
}

impl ApplyReport {
    /// The boxes changed for a reviewer (a box added, evidence on a box, a class suggestion): the
    /// frame is queued for review. A vote is no such change.
    pub fn for_review(&self) -> bool {
        self.merge.added > 0 || self.annotated > 0 || self.class_suggestions > 0
    }
}

/// Merge `boxes` into `f`. Per proposal, against the existing (pre-merge) boxes at IoU >=
/// [`MATCH_IOU`]:
///
/// - the best one of the same label without auto-labeler evidence gets the proposal's (its
///   state and decision unchanged: a model box the VLM calls a rock shows that on the Review
///   page); [`merge_proposals`] then drops the proposal;
/// - when no box of the same label matches and the best box is a pending one of another label
///   without evidence, it gets the proposal's evidence as a class suggestion (`auto_label`,
///   `auto_score`, triage `review`, a reason) and the proposal is dropped (no duplicate box);
/// - everything else goes to [`merge_proposals`] by its rule, up to [`labels::MAX_BOXES`] boxes in
///   the file (QA-110: one over it fails every later Review save); the proposals it would add past
///   that are left out and counted ([`ApplyReport::full`]). Evidence and suggestions on existing
///   boxes are applied either way.
pub fn apply(f: &mut LabelFile, boxes: Vec<LabelBox>) -> ApplyReport {
    /// Index of the existing box (the first `existing`) of highest IoU >= [`MATCH_IOU`] with
    /// `p` among those `keep` accepts.
    fn best(
        f: &LabelFile,
        existing: usize,
        p: &LabelBox,
        keep: impl Fn(&LabelBox) -> bool,
    ) -> Option<usize> {
        f.boxes
            .iter()
            .take(existing)
            .enumerate()
            .map(|(i, b)| (i, iou(&b.bbox, &p.bbox), b))
            .filter(|(_, v, b)| *v >= MATCH_IOU && keep(b))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _, _)| i)
    }
    let existing = f.boxes.len();
    let mut r = ApplyReport::default();
    let mut rest = Vec::with_capacity(boxes.len());
    for p in boxes {
        let same_label = |b: &LabelBox| b.label == p.label;
        if let Some(i) = best(f, existing, &p, |b| same_label(b) && b.auto.is_empty())
            && let Some(b) = f.boxes.get_mut(i)
        {
            b.auto = p.auto.clone();
            r.annotated += 1;
            rest.push(p);
            continue;
        }
        let suggest = if best(f, existing, &p, same_label).is_none() {
            best(f, existing, &p, |_| true).filter(|i| {
                f.boxes
                    .get(*i)
                    .is_some_and(|b| b.state == BoxState::Pending && b.auto.is_empty())
            })
        } else {
            None
        };
        if let Some(b) = suggest.and_then(|i| f.boxes.get_mut(i)) {
            let mut auto = p.auto.clone();
            auto.triage = Some(Triage::Review);
            let score = p.score.map(|s| format!(" ({s:.2})")).unwrap_or_default();
            auto.why.push(format!(
                "the auto-labelers say {}{score}; the box says {}",
                p.label, b.label
            ));
            auto.auto_label = Some(p.label.clone());
            auto.auto_score = p.score;
            b.auto = auto;
            r.class_suggestions += 1;
            continue;
        }
        rest.push(p);
    }
    if existing + rest.len() <= labels::MAX_BOXES {
        r.merge = merge_proposals(f, rest);
        return r;
    }
    // Which proposals the merge adds depends only on the existing boxes and the proposals added
    // before it, so merging just the first ones it adds adds exactly those.
    let mut trial = f.clone();
    let all = merge_proposals(&mut trial, rest);
    let room = labels::MAX_BOXES.saturating_sub(existing);
    let kept: Vec<LabelBox> = trial
        .boxes
        .drain(existing.min(trial.boxes.len())..)
        .take(room)
        .collect();
    r.full = all.added.saturating_sub(kept.len());
    r.merge = merge_proposals(f, kept);
    r.merge.dropped += all.dropped;
    r
}

/// Record the labelers of `proposals` on the box each one found again, among the first `existing`
/// boxes of `f`: its best match of the same object ([`same_object`]) at IoU >= [`STACK_IOU`], any
/// state. Only keys are added to `labelers`, a stored score stays, and nothing else of the box
/// changes. A pending box without evidence gets no vote: having none is what lets [`apply`] annotate
/// it and [`labels::auto_accept_eligible`] pass it, so a vote would change how it is triaged. Stops
/// at [`labels::MAX_LABELERS`] and skips a name over [`labels::MAX_LABEL_LEN`] (a model's file name
/// can be), past either of which a save fails. Returns the boxes that gained a labeler.
pub(super) fn vote(f: &mut LabelFile, proposals: &[LabelBox], existing: usize) -> usize {
    let mut gained = 0;
    for p in proposals {
        let best = f
            .boxes
            .iter()
            .take(existing)
            .enumerate()
            .filter(|(_, b)| same_object(&b.label, &p.label))
            .map(|(i, b)| (i, iou(&b.bbox, &p.bbox)))
            .filter(|(_, v)| *v >= STACK_IOU)
            .max_by(|a, b| a.1.total_cmp(&b.1));
        let Some(b) = best.and_then(|(i, _)| f.boxes.get_mut(i)) else {
            continue;
        };
        if b.state == BoxState::Pending && b.auto.is_empty() {
            continue;
        }
        let before = b.auto.labelers.len();
        for (k, s) in &p.auto.labelers {
            let short = k.chars().count() <= labels::MAX_LABEL_LEN;
            if short && b.auto.labelers.len() < labels::MAX_LABELERS {
                b.auto.labelers.entry(k.clone()).or_insert(*s);
            }
        }
        gained += usize::from(b.auto.labelers.len() > before);
    }
    gained
}

/// The size floor now and the frame's size, for a size floor dismissal a run finds again
/// ([`undismiss_found`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloorAt {
    /// `collect.size_floor` (None = off).
    pub floor: Option<labels::SizeFloor>,
    pub width: u32,
    pub height: u32,
}

/// Take away the dismissed boxes of `f` that one of `proposals` found again, same label at IoU >=
/// [`MATCH_IOU`]: nobody decided on them, so [`merge_proposals`] must not drop the proposal as
/// covered. It comes back as new, and a labelers run tiers it afresh: the same box scores the same
/// and is dismissed again, a stronger find or SAM 3's stays visible. A size floor dismissal
/// ([`LabelBox::is_size_floor_dismissal`]) is about size, not score: it goes only for a find that
/// `floor` (the floor now on this frame) does not cover, and never when `floor` is None (not
/// known); otherwise it stays and covers the find, which [`merge_proposals`] then drops.
pub(super) fn undismiss_found(f: &mut LabelFile, proposals: &[LabelBox], floor: Option<FloorAt>) {
    let brings_back = |b: &LabelBox, p: &LabelBox| {
        !b.is_size_floor_dismissal()
            || floor.is_some_and(|at| !labels::under_floor(&p.bbox, at.width, at.height, at.floor))
    };
    f.boxes.retain(|b| {
        !b.is_dismissed()
            || !proposals.iter().any(|p| {
                p.label == b.label && iou(&b.bbox, &p.bbox) >= MATCH_IOU && brings_back(b, p)
            })
    });
}
