//! The objects a frame has no box for ([`apply_missing`]): what a `missing_only` run writes, and
//! what a labelers run may add to a reviewed frame. Also the frames a `missing_only` run may look
//! at ([`missing_scope`], [`unreviewed_scope`]).

use crate::collect::labels::repeats::same_object;
use crate::collect::labels::{self, BoxState, LabelBox, LabelFile, MATCH_IOU, Status, Triage, iou};
use std::collections::BTreeSet;

/// Whether a `missing_only` run may look at `f`: a reviewed frame, or an unreviewed one that a
/// re-label sent back (`disagreement`, so a second model can add to the first one's proposals). A
/// frame confirmed empty is left out: accepting a box there would fail [`labels::normalize()`].
pub fn missing_scope(f: &LabelFile) -> bool {
    !f.empty_confirmed
        && (f.status == Status::Reviewed
            || (f.status == Status::Unreviewed && f.disagreement.is_some()))
}

/// Whether a `missing_only` run with [`super::super::AutolabelRequest::missing_unreviewed`] labels
/// `f` as a labeler ([`apply_relabel_at`](super::apply_relabel_at), with no marker): a frame
/// without a label file, or one nobody reviewed, skipped, confirmed empty or sent back
/// ([`missing_scope`] takes those sent back).
pub fn unreviewed_scope(f: Option<&LabelFile>) -> bool {
    f.is_none_or(|f| {
        f.status == Status::Unreviewed && f.disagreement.is_none() && !f.empty_confirmed
    })
}

/// What [`apply_missing`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MissingReport {
    /// New pending boxes.
    pub added: usize,
    /// Pending boxes that took the place of an automatic reject.
    pub overwritten: usize,
    /// Detections a training box, a pending box or a box of this run already covers.
    pub covered: usize,
    /// Detections on a box a reviewer rejected.
    pub judged: usize,
    /// Detections with no room left in the file ([`labels::MAX_BOXES`]).
    pub full: usize,
}

impl MissingReport {
    /// The boxes the reviewer has to look at because of this run.
    pub fn candidates(&self) -> usize {
        self.added + self.overwritten
    }
}

/// Whether `b` covers the detection `p`: the labels module's cover rule ([`labels::covers`]: IoU >=
/// [`MISSING_IOU`](super::MISSING_IOU), or at least [`MISSING_INSIDE`](super::MISSING_INSIDE) of
/// `p` inside `b`), the one definition the dataset check shares.
fn covers(b: &LabelBox, p: &LabelBox) -> bool {
    labels::covers(&b.bbox, &p.bbox)
}

/// A rejected box no reviewer judged ([`labels::unjudged_reject`], the one definition the dataset
/// check shares): a low-score bulk reject, a dismissal, or a model hint the page's save default
/// rejected.
pub(super) fn unjudged_reject(b: &LabelBox) -> bool {
    labels::unjudged_reject(b)
}

/// The note of a frame with `f`'s pending proposals: who proposed them and how many, within
/// [`labels::MAX_DISAGREEMENT_LEN`] characters (names past that are counted, not listed).
fn missing_note(f: &LabelFile, model: &str) -> String {
    let pending: Vec<&LabelBox> = f
        .boxes
        .iter()
        .filter(|b| b.state == BoxState::Pending && !b.auto.labelers.is_empty())
        .collect();
    let mut names: BTreeSet<&str> = pending
        .iter()
        .flat_map(|b| b.auto.labelers.keys().map(String::as_str))
        .collect();
    names.insert(model);
    let n = pending.len();
    let tail = format!(": {n} new box{}", if n == 1 { "" } else { "es" });
    // Room for the prefix, the tail and " and 999 more".
    let room = labels::MAX_DISAGREEMENT_LEN
        .saturating_sub("re-label by ".len() + tail.len() + " and 999 more".len());
    let mut listed = String::new();
    let mut left = names.len();
    for name in names {
        let extra = name.chars().count() + if listed.is_empty() { 0 } else { 2 };
        if listed.chars().count() + extra > room {
            break;
        }
        if !listed.is_empty() {
            listed.push_str(", ");
        }
        listed.push_str(name);
        left -= 1;
    }
    match (listed.is_empty(), left) {
        (true, _) => format!("re-label by {left} model(s){tail}"),
        (false, 0) => format!("re-label by {listed}{tail}"),
        (false, _) => format!("re-label by {listed} and {left} more{tail}"),
    }
}

/// Propose the objects `f` has no box for: `boxes` are `model`'s
/// [`model_boxes`](super::model_boxes), taken highest score first. Does nothing outside
/// [`missing_scope`]. Per box, against the boxes of the same object ([`same_object`], so a car on a
/// labelled truck is no new object):
///
/// - a training box, a pending box or a box added by this call that [`covers`] it: dropped;
/// - a rejected box at IoU >= [`MATCH_IOU`] that a reviewer judged (anything but
///   [`unjudged_reject`]): dropped, whatever else matches;
/// - an [`unjudged_reject`] at that IoU: the box takes its place (the closest one; any others
///   there are removed), so `hard_negatives.json` does not call a real object a false positive;
/// - else it is added.
///
/// Boxes are `pending`, triaged `review`; existing boxes get no evidence and no class suggestion.
/// A frame that gains a box goes back to `unreviewed` with a `disagreement` note naming the
/// labelers of its pending boxes, and loses [`LabelFile::overlaps_checked`] (the reviewer's look
/// did not cover this box), remembered in [`LabelFile::checked_before_reopen`] for a restore. A
/// frame that gains none is left exactly as it was.
pub fn apply_missing(f: &mut LabelFile, mut boxes: Vec<LabelBox>, model: &str) -> MissingReport {
    let mut r = MissingReport::default();
    if !missing_scope(f) {
        return r;
    }
    boxes.sort_by(|a, b| b.score.unwrap_or(0.0).total_cmp(&a.score.unwrap_or(0.0)));
    for mut p in boxes {
        let same = |b: &&LabelBox| same_object(&b.label, &p.label);
        if f.boxes
            .iter()
            .filter(same)
            .filter(|b| b.is_training() || b.state == BoxState::Pending)
            .any(|b| covers(b, &p))
        {
            r.covered += 1;
            continue;
        }
        // The same-object rejects at this place, closest first.
        let mut rejects: Vec<(usize, f32, bool)> = f
            .boxes
            .iter()
            .enumerate()
            .filter(|(_, b)| same(b) && b.state == BoxState::Rejected)
            .map(|(i, b)| (i, iou(&b.bbox, &p.bbox), unjudged_reject(b)))
            .filter(|x| x.1 >= MATCH_IOU)
            .collect();
        if rejects.iter().any(|x| !x.2) {
            r.judged += 1;
            continue;
        }
        rejects.sort_by(|a, b| b.1.total_cmp(&a.1));
        let closest = rejects.first().map(|x| x.0);
        if closest.is_none() && f.boxes.len() >= labels::MAX_BOXES {
            r.full += 1;
            continue;
        }
        p.state = BoxState::Pending;
        p.auto.triage = Some(Triage::Review);
        match closest.and_then(|i| f.boxes.get_mut(i)) {
            Some(slot) => {
                *slot = p;
                r.overwritten += 1;
            }
            None => {
                f.boxes.push(p);
                r.added += 1;
            }
        }
        let gone: BTreeSet<usize> = rejects.iter().skip(1).map(|x| x.0).collect();
        if !gone.is_empty() {
            let mut i = 0;
            f.boxes.retain(|_| {
                i += 1;
                !gone.contains(&(i - 1))
            });
        }
    }
    if r.candidates() > 0 {
        f.status = Status::Unreviewed;
        f.disagreement = Some(missing_note(f, model));
        f.checked_before_reopen |= f.overlaps_checked;
        f.overlaps_checked = false;
    }
    r
}
