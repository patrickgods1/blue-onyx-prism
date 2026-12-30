//! Several boxes on one object. Pure parts of one frame's boxes: [`stacks`] (near-identical boxes,
//! IoU >= [`STACK_IOU`], safe to resolve by rule: a keeper stays, [`drops`] go) and [`overlaps`]
//! (nested or partly overlapping pairs outside a stack, IoU >= [`OVERLAP_IOU`] or the smaller box
//! at least [`NESTED_SHARE`] inside the larger: often a fragment of a good box, as often a junk box
//! around the real one, so neither size nor score decides and these go to a reviewer, never a bulk
//! edit). The edits: [`reject_stacked`] (the bulk reject, [`super::bulk::bulk_reject_stacked`])
//! and [`reject_pending_stacked`] (a save must not accept new duplicates). [`needs_look`] is the
//! queue's `auto=overlaps` test. A box rejected here carries [`RejectReason::Duplicate`]: it sits on
//! a real object, so it is neither a hard negative ([`LabelFile::hard_negatives`]) nor a decision
//! about the spot ([`super::repeats`]).
//!
//! Twin of the Review tab's `dupGroups`, `rank` and `dupDrops` (`assets/review-rules.js`): keep the
//! thresholds, the keeper rank and the tie break in step (`tests/it/js_rules.rs` runs both on generated
//! frames). Three differences: a box of no listed class that is not rejected counts as unwanted
//! here, while the page keeps it (it shows such a box: a save refuses it until it is relabelled); an
//! alias of a hidden class is unwanted here, while the page, whose `isUnwanted` knows no aliases, keeps
//! it; and this file computes in f32 and the page in f64, so an IoU or share that sits on a threshold to
//! within rounding (104.3 over 149 px, exactly 0.7 in the file's decimals) can fall on either side.

use super::bulk::Wanted;
use super::repeats::same_object;
use super::{BoxState, LabelBox, LabelFile, RejectReason, Source, Status};
use std::collections::BTreeMap;

/// IoU at or above which two boxes of one object are a stack (`dupGroups` on the page).
pub const STACK_IOU: f32 = 0.7;
/// IoU at or above which two boxes of one object, not stacked, need a reviewer.
pub const OVERLAP_IOU: f32 = super::MATCH_IOU;
/// Share of the smaller box inside the larger ([`super::inside_share`]) at or above which two
/// boxes of one object, not stacked, need a reviewer.
pub const NESTED_SHARE: f32 = 0.8;
/// The provenance (`reason`) a duplicate reject gives a box that had none.
pub const DUPLICATE_REASON: &str = "duplicate";

/// Boxes of one object (indices into the frame's boxes, ascending; at least 2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stack {
    pub members: Vec<usize>,
    /// The member that stays ([`rank`]; the first of equals).
    pub keeper: usize,
}

/// Whether `b` takes part: not rejected and, with a class list, not unwanted.
fn live(b: &LabelBox, wanted: Option<&Wanted<'_>>) -> bool {
    b.state != BoxState::Rejected && wanted.is_none_or(|w| w.class_of(&b.label).is_some())
}

/// The keeper order of a stack (the page's `rank`), highest first: drawn, reviewer-edited
/// (accepted and moved or relabelled to another class, [`LabelBox::relabelled_from`]), other accepted,
/// pending, then a pending hint saving would reject ([`super::resolve_pending`]: were it the keeper,
/// saving would leave the object with no box at all); within a tier by score.
fn rank(b: &LabelBox) -> (u8, f32) {
    let tier = match b.state {
        BoxState::Added => 4,
        BoxState::Accepted if b.orig_bbox.is_some() || b.relabelled_from().is_some() => 3,
        BoxState::Accepted => 2,
        _ if super::resolve_pending(b) == BoxState::Rejected => 0,
        _ => 1,
    };
    (tier, b.score.unwrap_or(0.0))
}

/// The root of `x` in the disjoint sets of `parent`.
fn root(parent: &[usize], mut x: usize) -> usize {
    while let Some(&p) = parent.get(x)
        && p != x
    {
        x = p;
    }
    x
}

/// [`stacks`], with a class list or without one (every label wanted).
pub(super) fn groups(boxes: &[LabelBox], wanted: Option<&Wanted<'_>>) -> Vec<Stack> {
    let items: Vec<(usize, &LabelBox)> = boxes
        .iter()
        .enumerate()
        .filter(|(_, b)| live(b, wanted))
        .collect();
    let mut parent: Vec<usize> = (0..boxes.len()).collect();
    for (n, (i, a)) in items.iter().enumerate() {
        for (j, b) in items.iter().skip(n + 1) {
            if same_object(&a.label, &b.label) && super::iou(&a.bbox, &b.bbox) >= STACK_IOU {
                let (ri, rj) = (root(&parent, *i), root(&parent, *j));
                if let Some(p) = parent.get_mut(rj) {
                    *p = ri;
                }
            }
        }
    }
    let mut by_root: BTreeMap<usize, Vec<(usize, &LabelBox)>> = BTreeMap::new();
    for (i, b) in items {
        by_root.entry(root(&parent, i)).or_default().push((i, b));
    }
    by_root
        .into_values()
        .filter(|m| m.len() >= 2)
        .filter_map(|m| {
            let keeper = m
                .iter()
                .copied()
                .reduce(|a, k| if rank(k.1) > rank(a.1) { k } else { a })?
                .0;
            Some(Stack {
                members: m.into_iter().map(|(i, _)| i).collect(),
                keeper,
            })
        })
        .collect()
}

/// The stacks of `boxes`: boxes that are neither rejected nor unwanted, of one object
/// ([`same_object`]), joined at IoU >= [`STACK_IOU`] (transitively: a chain is one stack).
pub fn stacks(boxes: &[LabelBox], wanted: &Wanted<'_>) -> Vec<Stack> {
    groups(boxes, Some(wanted))
}

/// [`overlaps`], with a class list or without one (every label wanted).
pub(super) fn overlap_pairs(
    boxes: &[LabelBox],
    wanted: Option<&Wanted<'_>>,
) -> Vec<(usize, usize)> {
    let stacked = groups(boxes, wanted);
    let stack_of = |i: usize| stacked.iter().position(|s| s.members.contains(&i));
    let items: Vec<(usize, &LabelBox)> = boxes
        .iter()
        .enumerate()
        .filter(|(_, b)| live(b, wanted))
        .collect();
    let mut out = Vec::new();
    for (n, (i, a)) in items.iter().enumerate() {
        for (j, b) in items.iter().skip(n + 1) {
            let one_stack = stack_of(*i).is_some() && stack_of(*i) == stack_of(*j);
            if !one_stack
                && same_object(&a.label, &b.label)
                && (super::iou(&a.bbox, &b.bbox) >= OVERLAP_IOU
                    || super::inside_share(&a.bbox, &b.bbox) >= NESTED_SHARE)
            {
                out.push((*i, *j));
            }
        }
    }
    out
}

/// Pairs (lower index first) of boxes of one object, neither rejected nor unwanted and not in one
/// stack, at IoU >= [`OVERLAP_IOU`] or with the smaller box >= [`NESTED_SHARE`] inside the larger.
/// A reviewer decides these: size and score do not tell a fragment from a junk box.
pub fn overlaps(boxes: &[LabelBox], wanted: &Wanted<'_>) -> Vec<(usize, usize)> {
    overlap_pairs(boxes, Some(wanted))
}

/// The members of `stacks` a rule may reject: not the keeper and not drawn by the reviewer (a
/// human box stays even when it is not the keeper), ascending per stack.
pub fn drops(stacks: &[Stack], boxes: &[LabelBox]) -> Vec<usize> {
    stacks
        .iter()
        .flat_map(|s| {
            s.members
                .iter()
                .copied()
                .filter(|&k| k != s.keeper)
                .filter(|&k| boxes.get(k).is_some_and(|b| b.source != Source::Human))
        })
        .collect()
}

/// Whether `f` belongs in `auto=overlaps`: it holds a stack or an overlap and no reviewer looked
/// at them ([`LabelFile::overlaps_checked`]). `wanted` None: every label is wanted.
pub fn needs_look(f: &LabelFile, wanted: Option<&Wanted<'_>>) -> bool {
    !f.overlaps_checked
        && (!groups(&f.boxes, wanted).is_empty() || !overlap_pairs(&f.boxes, wanted).is_empty())
}

/// Reject `b` as a duplicate, keeping its provenance (`reason`, [`DUPLICATE_REASON`] if none). A
/// parked accept taken back loses the rule's mark, as at a save (`markDuplicate` on the page).
pub(super) fn mark(b: &mut LabelBox) {
    b.state = BoxState::Rejected;
    b.reject_reason = Some(RejectReason::Duplicate);
    b.difficult = false;
    if b.reason.as_deref() == Some(super::spots::PARKED_REASON) {
        b.reason = None;
        b.auto.parked = None;
    }
    if b.reason.is_none() {
        b.reason = Some(DUPLICATE_REASON.into());
    }
}

fn mark_all(f: &mut LabelFile, which: &[usize]) -> usize {
    for &i in which {
        if let Some(b) = f.boxes.get_mut(i) {
            mark(b);
        }
    }
    which.len()
}

/// The boxes [`reject_stacked`] takes: the [`drops`] of a reviewed or unreviewed frame no reviewer
/// kept them on ([`LabelFile::overlaps_checked`], or [`LabelFile::checked_before_reopen`] while a
/// rerun has the frame open). A skipped frame is never exported.
fn stacked(f: &LabelFile, wanted: &Wanted<'_>) -> Vec<usize> {
    if f.status == Status::Skipped || f.overlaps_checked || f.checked_before_reopen {
        return Vec::new();
    }
    drops(&stacks(&f.boxes, wanted), &f.boxes)
}

/// How many boxes [`reject_stacked`] would reject.
pub fn count_stacked(f: &LabelFile, wanted: &Wanted<'_>) -> usize {
    stacked(f, wanted).len()
}

/// Reject the duplicates of the stacks of `f` (accepted ones too; never a human box or a frame a
/// reviewer checked), the frame's status unchanged. Returns the boxes rejected.
pub fn reject_stacked(f: &mut LabelFile, wanted: &Wanted<'_>) -> usize {
    let which = stacked(f, wanted);
    mark_all(f, &which)
}

/// Reject only the pending [`drops`] of `f`: what a save would otherwise accept as new duplicates.
/// A box a reviewer accepted stays. Returns the boxes rejected.
pub fn reject_pending_stacked(f: &mut LabelFile, wanted: &Wanted<'_>) -> usize {
    let which: Vec<usize> = drops(&stacks(&f.boxes, wanted), &f.boxes)
        .into_iter()
        .filter(|&i| f.boxes.get(i).is_some_and(|b| b.state == BoxState::Pending))
        .collect();
    mark_all(f, &which)
}

/// Whether `f` would still need a reviewer after [`reject_stacked`] ([`needs_look`] of the frame
/// without its duplicates: dropping a box can end an overlap it was part of, or leave two boxes a
/// chain had joined as an overlap).
pub fn needs_look_after(f: &LabelFile, wanted: &Wanted<'_>) -> bool {
    let mut simulated = f.clone();
    reject_stacked(&mut simulated, wanted);
    needs_look(&simulated, Some(wanted))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
