//! The object classes of one frame: those its label file or its reply names ([`frame_labels`]), how
//! sure the frame is of each ([`frame_confidence`]), and those a model proposed and a reviewer
//! judged ([`proposed_labels`]).

use super::super::super::record::Record;
use super::super::{BoxState, LabelFile};
use std::collections::{BTreeMap, BTreeSet};

/// The labels of the boxes of `l` that are not rejected.
pub(super) fn file_labels(l: &LabelFile) -> BTreeSet<String> {
    l.boxes
        .iter()
        .filter(|b| b.state != super::super::BoxState::Rejected)
        .map(|b| b.label.clone())
        .collect()
}

/// The label a model or auto-labeler proposed with `b`, when a reviewer judged it: an accepted
/// or rejected model or auto box, its `model_label` when the reviewer relabelled it to another class
/// (a truck proposal kept as a car was no truck). None for a box drawn by hand, one still pending,
/// a reject nobody judged ([`super::super::unjudged_reject`]: a dismissal, a bulk reject by score, a model
/// hint the page's save default rejected), an accept nobody judged (a labelers run's parked-spot
/// accept, [`super::super::spots::PARKED_REASON`]), a duplicate (a second box on an object says nothing
/// about the class) and an ignore region ([`super::super::LabelBox::is_ignore`]).
fn proposed_label(b: &super::super::LabelBox) -> Option<&str> {
    let decided = matches!(b.state, BoxState::Accepted | BoxState::Rejected);
    let duplicate = b.reject_reason == Some(super::super::RejectReason::Duplicate)
        || b.reason.as_deref() == Some(super::super::stacks::DUPLICATE_REASON);
    let parked = b.state == BoxState::Accepted
        && b.reason.as_deref() == Some(super::super::spots::PARKED_REASON);
    if b.source == super::super::Source::Human
        || !decided
        || duplicate
        || parked
        || b.is_ignore()
        || super::super::bulk::is_dismissal(b.reason.as_deref())
        || super::super::unjudged_reject(b)
    {
        return None;
    }
    Some(match b.model_label.as_deref() {
        Some(m) if !crate::model::coco::same_class(m, &b.label) => m,
        _ => b.label.as_str(),
    })
}

/// The labels models and auto-labelers proposed on `l` and a reviewer judged
/// ([`proposed_label`]), as written: [`super::Filters::wanted_of`] makes them the wanted classes
/// [`super::BalanceTally::precision`] counts by.
pub(in crate::collect::labels) fn proposed_labels(l: &LabelFile) -> BTreeSet<&str> {
    l.boxes.iter().filter_map(proposed_label).collect()
}

/// A score in 0..=1 as hundredths, 0..=100.
fn hundredths(score: f32) -> u8 {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to 0..=1, so 0..=100"
    )]
    let h = (score.clamp(0.0, 1.0) * 100.0).round() as u8;
    h
}

pub(super) fn keep_best(of: &mut BTreeMap<String, u8>, label: &str, sure: u8) {
    let best = of.entry(label.to_string()).or_insert(0);
    *best = (*best).max(sure);
}

/// How sure the label file `l` is of each of its classes ([`file_labels`]), in hundredths: the
/// best of the boxes that are not rejected, a pending box by its score, a decided one (accepted,
/// added) or a pending one with no score counting 100.
pub(in crate::collect::labels) fn file_confidence(l: &LabelFile) -> BTreeMap<String, u8> {
    let mut of = BTreeMap::new();
    for b in l.boxes.iter().filter(|b| b.state != BoxState::Rejected) {
        let sure = match b.state {
            BoxState::Pending => b.score.map_or(100, hundredths),
            _ => 100,
        };
        keep_best(&mut of, &b.label, sure);
    }
    of
}

/// How sure the reply of `rec` is of each class of its `predictions`, in hundredths (the best
/// score of each).
pub(in crate::collect::labels) fn reply_confidence(rec: &Record) -> BTreeMap<String, u8> {
    let mut of = BTreeMap::new();
    for d in &rec.predictions {
        keep_best(&mut of, &d.label, hundredths(d.score));
    }
    of
}

/// [`frame_labels`] with how sure the frame is of each: [`file_confidence`], else
/// [`reply_confidence`]. What `balance=` weighs a class's need by.
pub(super) fn frame_confidence(rec: &Record, labels: Option<&LabelFile>) -> BTreeMap<String, u8> {
    match labels {
        Some(l) => file_confidence(l),
        None => reply_confidence(rec),
    }
}

/// The object classes of a frame: with a label file, the labels of its boxes that are not
/// rejected (accepted, added and still pending ones); without one, the labels of the reply's
/// `predictions`.
pub fn frame_labels(rec: &Record, labels: Option<&LabelFile>) -> BTreeSet<String> {
    match labels {
        Some(l) => file_labels(l),
        None => rec.predictions.iter().map(|d| d.label.clone()).collect(),
    }
}
