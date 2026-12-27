//! Suggestions of the dataset check (`train refine`, a cross-check by fold models that never saw
//! the frame), stored on the label file ([`LabelFile::refine`]) for a reviewer to confirm. Pure. A
//! check writes suggestions only ([`apply`] touches nothing but [`LabelFile::refine`]); a box
//! changes when a reviewer accepts one ([`accept`]), and a dismissal ([`dismiss`]) is remembered so
//! a rerun does not ask again.
//!
//! The kinds ([`Kind`]):
//!
//! - **add**: an object no box labels (`bbox`, `label`). Live while no box of its object that is
//!   not rejected, and no ignore box ([`LabelBox::is_ignore`]), covers the place ([`super::covers`])
//!   and no judged reject of its object lies on it at IoU >= [`MATCH_IOU`]. Unjudged rejects there
//!   ([`super::unjudged_reject`]) are replaced on accept ([`Live::replaces`]), so
//!   `hard_negatives.json` never calls the real object a false positive.
//! - **tighten**: a closer box (`bbox`) for a training box (`target`) no reviewer drew or moved.
//! - **relabel**: another class (`label`) for a training box no reviewer drew or relabelled
//!   ([`LabelBox::relabelled_from`]: another spelling of its class is no relabel); never between two
//!   vehicle classes ([`same_object`]), which name one object.
//! - **verify**: a training box no model found; accepting keeps the label ([`Answer::Kept`]).
//!
//! The target of `tighten`, `relabel` and `verify` is never an ignore region
//! ([`LabelBox::is_ignore`]): a box marked unsure (or rejected as too small) is no training box
//! for the check ([`crate::training::refine::judge`] never judges one), so marking it ends the
//! suggestion like any other edit of the box.
//!
//! **Keys.** `target` names an existing box by its exact `bbox`, and by its label too when
//! `target_label` is set (two boxes of different objects can share a `bbox`). A suggestion whose box
//! moved, went or changed so the rule above no longer holds is stale and ignored ([`live`]), never
//! an error. An answered suggestion ([`Suggestion::answer`]) is never live again; one whose box is
//! gone is dropped by the next check ([`apply`]); a kind or an answer this build does not know (a
//! newer build's) loads as `Unknown`, is never live, and stays in the file. A frame holds at most
//! [`MAX_SUGGESTIONS`], strongest first ([`strength`]).
//!
//! Twins: the Review tab's `liveRefine`, `acceptRefine` and `dismissRefine`
//! (`assets/review-rules.js`) state [`live`], [`accept`] and [`dismiss`] in JavaScript, and
//! [`live_json`] key for key; `tests/it/js_rules.rs` checks them against each other, so a
//! change here is made there too.

use super::bulk::Wanted;
use super::repeats::same_object;
use super::stacks;
use super::{
    BoxState, LabelBox, LabelFile, MATCH_IOU, MAX_BOXES, Source, Status, cmp_box, covers, iou,
    proper_box, rename_to_class, unjudged_reject,
};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BTreeSet;

/// Most suggestions of one frame (like [`super::overlaps::MAX_SUGGESTIONS`]).
pub const MAX_SUGGESTIONS: usize = 64;
/// Longest [`Suggestion::why`], in characters.
pub const MAX_WHY_LEN: usize = 300;
/// IoU at or above which two `add` suggestions of one object are the same place ([`apply`]).
pub const ADD_SAME_IOU: f32 = 0.5;
/// Longest [`Suggestion::spot`], in bytes.
pub const MAX_SPOT_LEN: usize = 200;
/// Longest [`Suggestion::run`], in bytes.
pub const MAX_RUN_LEN: usize = 64;
/// The `reason` of a box an accepted `add` made ([`accept`]).
pub const REFINE_REASON: &str = "refine";

/// What a suggestion proposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// A box for an object no box labels.
    Add,
    /// A closer box for a training box.
    Tighten,
    /// Another class for a training box.
    Relabel,
    /// A training box no model found: a reviewer should look.
    Verify,
    /// A kind this build does not know (a newer build's): never live, kept in the file (written
    /// back as `unknown`).
    #[serde(other)]
    Unknown,
}

impl Kind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Kind::Add => "add",
            Kind::Tighten => "tighten",
            Kind::Relabel => "relabel",
            Kind::Verify => "verify",
            Kind::Unknown => "unknown",
        }
    }

    /// The band of [`strength`]: what costs a model most per error first. A wrong class, then a
    /// missing object, then a label no model found, then a loose box.
    const fn band(self) -> u32 {
        match self {
            Kind::Relabel => 4,
            Kind::Add => 3,
            Kind::Verify => 2,
            Kind::Tighten => 1,
            Kind::Unknown => 0,
        }
    }
}

/// A reviewer's answer to a suggestion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Answer {
    /// A `verify` the reviewer confirmed: the label stays.
    Kept,
    /// The reviewer said no: not asked again.
    Dismissed,
    /// An answer this build does not know (a newer build's): answered all the same (written back
    /// as `unknown`).
    #[serde(other)]
    Unknown,
}

/// A suggestion of the dataset check (see the module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Suggestion {
    pub kind: Kind,
    /// The existing box (`tighten`, `relabel`, `verify`), by its exact `bbox`: the key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<[f32; 4]>,
    /// The label of the box `target` names, as it was when the check wrote it (trimmed,
    /// case-insensitive): with it the key is the `bbox` and the label, so of two boxes of
    /// different objects at the very same place the suggestion names the right one. None (files
    /// of the first checks): the `bbox` alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_label: Option<String>,
    /// The proposed box (`add`, `tighten`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[f32; 4]>,
    /// `add`: the class; `relabel`: the new class.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// The checking model's score, 0..=1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
    /// The evidence, in plain words, shown to the reviewer.
    #[serde(default)]
    pub why: String,
    /// The static spot it belongs to, for grouping (opaque here).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spot: Option<String>,
    /// The reviewer's answer: an answered suggestion is never live again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer: Option<Answer>,
    /// Id of the check that wrote it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub run: String,
}

impl Suggestion {
    /// The reviewer answered it ([`Answer`], an unknown answer too).
    pub fn answered(&self) -> bool {
        self.answer.is_some()
    }
}

/// A suggestion that still applies.
#[derive(Debug, Clone, PartialEq)]
pub struct Live<'a> {
    /// Its index in [`LabelFile::refine`].
    pub index: usize,
    pub suggestion: &'a Suggestion,
    /// The box `target` names (`tighten`, `relabel`, `verify`), an index into the frame's boxes.
    pub target: Option<usize>,
    /// `add`: the unjudged rejects of its object at IoU >= [`MATCH_IOU`], closest first (then by
    /// index); accepting puts the new box in the first one's place and removes the others.
    pub replaces: Vec<usize>,
}

/// The class `label` names: with a class list, the list's spelling of a wanted class (None for an
/// unwanted label); without one, the label itself (None when blank).
fn class_of(label: &str, wanted: Option<&Wanted<'_>>) -> Option<String> {
    match wanted {
        Some(w) => w.class_of(label).map(str::to_string),
        None => {
            let t = label.trim();
            (!t.is_empty()).then(|| t.to_string())
        }
    }
}

/// The class of `b` as [`class_of`] names it, its own label when that is unwanted.
fn box_class(b: &LabelBox, wanted: Option<&Wanted<'_>>) -> String {
    class_of(&b.label, wanted).unwrap_or_else(|| b.label.trim().to_string())
}

/// Two class names of one object ([`same_object`], case-insensitive).
fn one_object(a: &str, b: &str) -> bool {
    same_object(
        &a.trim().to_ascii_lowercase(),
        &b.trim().to_ascii_lowercase(),
    )
}

/// Two labels written alike: trimmed, case-insensitive.
fn same_label(a: &str, b: &str) -> bool {
    a.trim().eq_ignore_ascii_case(b.trim())
}

/// Whether `b` is the box `s` names: its exact `bbox`, and its label when `s` has one
/// ([`Suggestion::target_label`]). False without a `target`.
fn names(s: &Suggestion, b: &LabelBox) -> bool {
    s.target.is_some_and(|t| b.bbox == t)
        && s.target_label
            .as_deref()
            .is_none_or(|l| same_label(&b.label, l))
}

/// The first box `s` names ([`names`]) that is a training box, no ignore region
/// ([`LabelBox::is_ignore`]: an unsure box, which the check never judges), no reviewer drew and
/// that `ok` takes.
fn target_box(f: &LabelFile, s: &Suggestion, ok: impl Fn(&LabelBox) -> bool) -> Option<usize> {
    f.boxes.iter().position(|b| {
        names(s, b) && b.is_training() && !b.is_ignore() && b.source != Source::Human && ok(b)
    })
}

/// The kinds that name an existing box by `target`.
const fn has_target(k: Kind) -> bool {
    matches!(k, Kind::Tighten | Kind::Relabel | Kind::Verify)
}

/// Where an `add` goes: None when it is not live, else the rejects it replaces ([`Live::replaces`]).
fn add_place(f: &LabelFile, s: &Suggestion, wanted: Option<&Wanted<'_>>) -> Option<Vec<usize>> {
    let bbox = s.bbox.filter(proper_box)?;
    let class = class_of(s.label.as_deref()?, wanted)?;
    let mut replaces: Vec<(usize, f32)> = Vec::new();
    for (i, b) in f.boxes.iter().enumerate() {
        if !one_object(&box_class(b, wanted), &class) {
            continue;
        }
        if b.state != BoxState::Rejected || b.is_ignore() {
            if covers(&b.bbox, &bbox) {
                return None;
            }
            continue;
        }
        let v = iou(&b.bbox, &bbox);
        if v >= MATCH_IOU {
            if !unjudged_reject(b) {
                return None;
            }
            replaces.push((i, v));
        }
    }
    if replaces.is_empty() && f.boxes.len() >= MAX_BOXES {
        return None;
    }
    replaces.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    Some(replaces.into_iter().map(|(i, _)| i).collect())
}

/// `s` on `f` now: None when it is not live, else ([`Live::target`], [`Live::replaces`]).
fn place(
    f: &LabelFile,
    s: &Suggestion,
    wanted: Option<&Wanted<'_>>,
) -> Option<(Option<usize>, Vec<usize>)> {
    if s.answered() {
        return None;
    }
    match s.kind {
        Kind::Add => add_place(f, s, wanted).map(|r| (None, r)),
        Kind::Tighten => {
            let bbox = s.bbox.filter(proper_box)?;
            target_box(f, s, |b| b.orig_bbox.is_none() && b.bbox != bbox).map(|t| (Some(t), vec![]))
        }
        Kind::Relabel => {
            let to = class_of(s.label.as_deref()?, wanted)?;
            target_box(f, s, |b| {
                b.relabelled_from().is_none() && !one_object(&box_class(b, wanted), &to)
            })
            .map(|t| (Some(t), vec![]))
        }
        Kind::Verify => target_box(f, s, |b| b.orig_bbox.is_none()).map(|t| (Some(t), vec![])),
        Kind::Unknown => None,
    }
}

/// The suggestions of `f` a reviewer can act on (see the module docs): none on a skipped frame,
/// never an answered one or one of an unknown kind. `wanted` None: every label wanted, compared as
/// written (trimmed, case-insensitive). Computed at read time, never an error.
pub fn live<'a>(f: &'a LabelFile, wanted: Option<&Wanted<'_>>) -> Vec<Live<'a>> {
    if f.status == Status::Skipped || f.refine.is_empty() {
        return Vec::new();
    }
    f.refine
        .iter()
        .enumerate()
        .filter_map(|(index, s)| {
            let (target, replaces) = place(f, s, wanted)?;
            Some(Live {
                index,
                suggestion: s,
                target,
                replaces,
            })
        })
        .collect()
}

/// [`live`] as `refine_live` of `GET /v1/review/labels` serves it, one object per suggestion:
/// `index` (into [`LabelFile::refine`]), the suggestion's own fields (`kind`, `target`,
/// `target_label`, `bbox`, `label`, `score`, `why`, `spot`, `run`; absent ones null),
/// `target_box` (the box `target` names, null for an add) and `replaces` (the unjudged rejects an
/// add takes the place of), indices into the frame's boxes. The page's `liveRefine`
/// (`assets/review-rules.js`) answers the same for the same file (`tests/it/js_rules.rs`).
pub fn live_json(f: &LabelFile, wanted: Option<&Wanted<'_>>) -> Vec<serde_json::Value> {
    live(f, wanted)
        .iter()
        .map(|l| {
            let s = l.suggestion;
            serde_json::json!({
                "index": l.index,
                "kind": s.kind.as_str(),
                "target": s.target,
                "target_label": s.target_label,
                "bbox": s.bbox,
                "label": s.label,
                "score": s.score,
                "why": s.why,
                "spot": s.spot,
                "run": s.run,
                "target_box": l.target,
                "replaces": l.replaces,
            })
        })
        .collect()
}

/// How strong a suggestion is, higher first; 0 for an answered one or one of an unknown kind. The
/// band by kind (relabel 4, add 3, verify 2, tighten 1), then the score:
/// `band * 1000 + round(score * 999)`.
pub fn strength(s: &Suggestion) -> u32 {
    let band = s.kind.band();
    if band == 0 || s.answered() {
        return 0;
    }
    let score = s
        .score
        .filter(|v| v.is_finite())
        .map_or(0.0, |v| (f64::from(v).clamp(0.0, 1.0) * 999.0).round());
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a whole number in 0..=999"
    )]
    let score = score as u32;
    band * 1000 + score
}

/// The strength of the strongest [`live`] suggestion of `f`, 0 for none.
pub fn frame_strength(f: &LabelFile, wanted: Option<&Wanted<'_>>) -> u32 {
    live(f, wanted)
        .iter()
        .map(|l| strength(l.suggestion))
        .max()
        .unwrap_or(0)
}

/// How many suggestions of `f` are [`live`].
pub fn open_count(f: &LabelFile, wanted: Option<&Wanted<'_>>) -> u32 {
    u32::try_from(live(f, wanted).len()).unwrap_or(u32::MAX)
}

/// Whether the box at `at` is in a stack or an open pair of `f` ([`stacks`]): a reviewer's earlier
/// look at the frame's overlaps did not cover it. `wanted` None: every label wanted.
fn in_open_pair(f: &LabelFile, at: usize, wanted: Option<&Wanted<'_>>) -> bool {
    stacks::groups(&f.boxes, wanted)
        .iter()
        .any(|s| s.members.contains(&at))
        || stacks::overlap_pairs(&f.boxes, wanted)
            .iter()
            .any(|&(i, j)| i == at || j == at)
}

/// What the reviewer's yes does to suggestion `index` of `f`; false, changing nothing, when it is
/// not [`live`]:
///
/// - add: a new `source: auto` box, accepted, with the suggestion's class (the list's spelling),
///   box and score and `reason` [`REFINE_REASON`], in the place of the first of [`Live::replaces`]
///   (the others removed, the other boxes in their order) or at the end; the frame is no longer
///   confirmed empty, and [`LabelFile::overlaps_checked`] ends when the new box is in a stack or an
///   open pair; the suggestion goes;
/// - tighten: `orig_bbox` keeps the old box (unless set), `bbox` becomes the proposal (clamping is
///   the caller's: no frame size here); `overlaps_checked` ends when the box is now in a stack or
///   an open pair; the suggestion goes;
/// - relabel: the new class, the old label kept in `model_label`; `overlaps_checked` ends as for
///   a tighten; the suggestion goes;
/// - verify: answered [`Answer::Kept`] and kept, so a rerun does not ask again.
pub fn accept(f: &mut LabelFile, index: usize, wanted: Option<&Wanted<'_>>) -> bool {
    let Some((target, replaces, s)) = live(f, wanted)
        .into_iter()
        .find(|l| l.index == index)
        .map(|l| (l.target, l.replaces, l.suggestion.clone()))
    else {
        return false;
    };
    match s.kind {
        Kind::Add => {
            let (Some(bbox), Some(label)) = (s.bbox, s.label.as_deref()) else {
                return false;
            };
            let Some(class) = class_of(label, wanted) else {
                return false;
            };
            let new = LabelBox {
                label: class,
                bbox,
                source: Source::Auto,
                score: s.score,
                state: BoxState::Accepted,
                origin: None,
                reason: Some(REFINE_REASON.to_string()),
                model_label: None,
                orig_bbox: None,
                difficult: false,
                reject_reason: None,
                auto: super::AutoInfo::default(),
            };
            let mut at = match replaces
                .first()
                .and_then(|&i| f.boxes.get_mut(i).map(|b| (i, b)))
            {
                Some((i, slot)) => {
                    *slot = new;
                    i
                }
                None => {
                    f.boxes.push(new);
                    f.boxes.len() - 1
                }
            };
            let gone: BTreeSet<usize> = replaces.iter().skip(1).copied().collect();
            if !gone.is_empty() {
                let mut i = 0;
                f.boxes.retain(|_| {
                    i += 1;
                    !gone.contains(&(i - 1))
                });
                let before = gone.iter().filter(|&&g| g < at).count();
                at -= before;
            }
            f.empty_confirmed = false;
            if f.overlaps_checked && in_open_pair(f, at, wanted) {
                f.overlaps_checked = false;
            }
        }
        Kind::Tighten => {
            let (Some(bbox), Some(t)) = (s.bbox, target) else {
                return false;
            };
            let Some(b) = f.boxes.get_mut(t) else {
                return false;
            };
            if b.orig_bbox.is_none() {
                b.orig_bbox = Some(b.bbox);
            }
            b.bbox = bbox;
            // The new box may now overlap another nobody looked at.
            if f.overlaps_checked && in_open_pair(f, t, wanted) {
                f.overlaps_checked = false;
            }
        }
        Kind::Relabel => {
            let Some(to) = s.label.as_deref().and_then(|l| class_of(l, wanted)) else {
                return false;
            };
            let Some(t) = target else {
                return false;
            };
            let Some(b) = f.boxes.get_mut(t) else {
                return false;
            };
            rename_to_class(b, &to);
            // Of another object now: it may stack with a box of that object.
            if f.overlaps_checked && in_open_pair(f, t, wanted) {
                f.overlaps_checked = false;
            }
        }
        Kind::Verify => {
            return match f.refine.get_mut(index) {
                Some(x) => {
                    x.answer = Some(Answer::Kept);
                    true
                }
                None => false,
            };
        }
        Kind::Unknown => return false,
    }
    if index < f.refine.len() {
        f.refine.remove(index);
    }
    true
}

/// The reviewer's no to suggestion `index`: answered [`Answer::Dismissed`], so a rerun does not ask
/// again. Never changes a box. False when there is no such suggestion or it is answered already.
pub fn dismiss(f: &mut LabelFile, index: usize) -> bool {
    match f.refine.get_mut(index) {
        Some(s) if !s.answered() => {
            s.answer = Some(Answer::Dismissed);
            true
        }
        _ => false,
    }
}

/// What [`apply`] did to a frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Applied {
    /// Found suggestions the file did not hold before (ignoring `run`), written now.
    pub written: usize,
    /// Answered suggestions in the file after the call.
    pub kept_answers: usize,
    /// Found suggestions not written: of a kind outside `kinds`, carrying an answer, the same as an
    /// answered one, a weaker copy of another found one, or past [`MAX_SUGGESTIONS`].
    pub dropped: usize,
    /// Suggestions the file held that went: unanswered ones of `kinds` not found again (ignoring
    /// `run`), answered ones of `kinds` whose box is gone, or past [`MAX_SUGGESTIONS`].
    pub removed: usize,
}

impl Applied {
    /// Whether the frame's suggestions changed: only then is it written.
    pub fn changed(&self) -> bool {
        self.written + self.removed > 0
    }
}

/// Two suggestions of one finding: the same kind and the same exact `target`, and the same
/// `target_label` when both have one (a suggestion without one, of the first checks, names the
/// place alone); for `add`, boxes of one object ([`same_object`]) at IoU >= [`ADD_SAME_IOU`].
pub fn same_finding(a: &Suggestion, b: &Suggestion) -> bool {
    if a.kind != b.kind {
        return false;
    }
    match a.kind {
        Kind::Add => match (a.bbox, b.bbox, a.label.as_deref(), b.label.as_deref()) {
            (Some(x), Some(y), Some(l), Some(m)) => one_object(l, m) && iou(&x, &y) >= ADD_SAME_IOU,
            _ => false,
        },
        _ => {
            a.target.is_some()
                && a.target == b.target
                && match (a.target_label.as_deref(), b.target_label.as_deref()) {
                    (Some(x), Some(y)) => same_label(x, y),
                    _ => true,
                }
        }
    }
}

/// Equal but for `run`; numbers by their bits, so a value equals itself whatever it is.
fn same_but_run(a: &Suggestion, b: &Suggestion) -> bool {
    let bits = |v: &Option<[f32; 4]>| v.map(|x| x.map(f32::to_bits));
    a.kind == b.kind
        && bits(&a.target) == bits(&b.target)
        && a.target_label == b.target_label
        && bits(&a.bbox) == bits(&b.bbox)
        && a.label == b.label
        && a.score.map(f32::to_bits) == b.score.map(f32::to_bits)
        && a.why == b.why
        && a.spot == b.spot
        && a.answer == b.answer
}

fn score_of(s: &Suggestion) -> f32 {
    s.score.filter(|v| v.is_finite()).unwrap_or(0.0)
}

/// [`cmp_box`] of two optional boxes, no box first.
fn cmp_opt_box(a: &Option<[f32; 4]>, b: &Option<[f32; 4]>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(x), Some(y)) => cmp_box(x, y),
    }
}

/// The file's order: strongest first, then by content (so a rerun that finds the same things in
/// another order writes the same list).
fn order(a: &Suggestion, b: &Suggestion) -> Ordering {
    strength(b)
        .cmp(&strength(a))
        .then_with(|| a.answered().cmp(&b.answered()))
        .then_with(|| a.kind.cmp(&b.kind))
        .then_with(|| cmp_opt_box(&a.target, &b.target))
        .then_with(|| a.target_label.cmp(&b.target_label))
        .then_with(|| cmp_opt_box(&a.bbox, &b.bbox))
        .then_with(|| a.label.cmp(&b.label))
        .then_with(|| a.answer.cmp(&b.answer))
        .then_with(|| a.spot.cmp(&b.spot))
        .then_with(|| a.why.cmp(&b.why))
        .then_with(|| a.run.cmp(&b.run))
}

/// Write what a check found on `f` (run under the label write lock: a reviewer may be working on
/// the frame), and nothing else: only [`LabelFile::refine`] changes. The unanswered suggestions of
/// `kinds` are replaced by `found`; answered suggestions and those of other kinds stay. A found
/// suggestion is dropped when it is of a kind outside `kinds`, carries an answer (only a reviewer
/// answers), is the same finding as an answered one
/// ([`same_finding`]: the reviewer answered it), the same as a stronger found one, or outside the
/// bounds a save checks ([`check`]: so a check never writes a file a Review save would refuse). An
/// answered suggestion of `kinds` whose `target` box is gone (moved, relabelled away, deleted) goes:
/// it can never be live again and would only take room; an answered `add` stays, it is what keeps
/// the question from being asked again. The list is sorted strongest first and holds at most
/// [`MAX_SUGGESTIONS`]: over it, found suggestions go, the weakest first, never one the call keeps
/// (an answered one, or one of a kind outside `kinds`, which another write owns: the closer look's
/// `tighten` write never pushes out a fold's `verify`, nor a fold's write an open `tighten`); only
/// a file already over the cap loses kept ones, answered ones last. When the result equals the old list ignoring
/// `run` (in any order), the file is left exactly as it was and [`Applied::changed`] is false: a
/// rerun that finds the same things writes nothing, and an open Review page keeps its revision.
pub fn apply(f: &mut LabelFile, found: Vec<Suggestion>, kinds: &[Kind]) -> Applied {
    let mut done = Applied::default();
    let target_gone = |s: &Suggestion| {
        s.answered()
            && has_target(s.kind)
            && kinds.contains(&s.kind)
            && !f.boxes.iter().any(|b| names(s, b))
    };
    let kept: Vec<Suggestion> = f
        .refine
        .iter()
        .filter(|s| (s.answered() || !kinds.contains(&s.kind)) && !target_gone(s))
        .cloned()
        .collect();
    let mut found = found;
    found.sort_by(|a, b| score_of(b).total_cmp(&score_of(a)));
    let mut fresh: Vec<Suggestion> = Vec::new();
    for s in found {
        if !kinds.contains(&s.kind)
            || s.answered()
            || check_one(0, &s).is_err()
            || kept.iter().any(|k| k.answered() && same_finding(k, &s))
            || fresh.iter().any(|k| same_finding(k, &s))
        {
            done.dropped += 1;
            continue;
        }
        fresh.push(s);
    }
    // Over the cap, a write gives up its own fresh suggestions first, the weakest first: what it
    // kept (other kinds, which another write owns, and answers) is never pushed out by it.
    let mut kept = kept;
    if kept.len() + fresh.len() > MAX_SUGGESTIONS {
        fresh.sort_by(order);
        let room = MAX_SUGGESTIONS.saturating_sub(kept.len());
        done.dropped += fresh.len().saturating_sub(room);
        fresh.truncate(room);
        // A file already over the cap (no check writes one): answers first, then the strongest.
        if kept.len() > MAX_SUGGESTIONS {
            kept.sort_by(|a, b| b.answered().cmp(&a.answered()).then_with(|| order(a, b)));
            kept.truncate(MAX_SUGGESTIONS);
        }
    }
    let mut list: Vec<Suggestion> = kept.into_iter().chain(fresh).collect();
    list.sort_by(order);
    let mut old: Vec<&Suggestion> = f.refine.iter().collect();
    for s in &list {
        match old.iter().position(|o| same_but_run(o, s)) {
            Some(p) => {
                old.swap_remove(p);
            }
            None => done.written += 1,
        }
    }
    done.removed = old.len();
    done.kept_answers = list.iter().filter(|s| s.answered()).count();
    if done.changed() {
        f.refine = list;
    }
    done
}

/// Bounds of the suggestions a client sends back (they are only round-tripped): [`super::normalize()`].
pub fn check(list: &[Suggestion]) -> Result<()> {
    if list.len() > MAX_SUGGESTIONS {
        bail!(
            "{} refine suggestions; at most {MAX_SUGGESTIONS} per frame",
            list.len()
        );
    }
    for (i, s) in list.iter().enumerate() {
        check_one(i + 1, s)?;
    }
    Ok(())
}

/// The bounds of [`check`] on one suggestion, the `n`-th of its list (1-based, for the message).
fn check_one(n: usize, s: &Suggestion) -> Result<()> {
    let text_ok = |t: &str, max: usize| t.len() <= max && !t.chars().any(char::is_control);
    if !s
        .target
        .iter()
        .chain(&s.bbox)
        .flatten()
        .all(|v| v.is_finite())
    {
        bail!("refine suggestion {n}: the coordinates are not finite numbers");
    }
    if s.why.chars().count() > MAX_WHY_LEN || s.why.chars().any(char::is_control) {
        bail!(
            "refine suggestion {n}: the reason is longer than {MAX_WHY_LEN} characters or holds \
             control characters"
        );
    }
    for l in s.label.iter().chain(&s.target_label) {
        if !super::label_ok(l) {
            bail!(
                "refine suggestion {n}: '{}' is not a valid label (1 to {} characters)",
                l.escape_debug(),
                super::MAX_LABEL_LEN
            );
        }
    }
    if let Some(v) = s.score
        && !(v.is_finite() && (0.0..=1.0).contains(&v))
    {
        bail!("refine suggestion {n}: score {v} is not between 0 and 1");
    }
    if s.spot.as_deref().is_some_and(|t| !text_ok(t, MAX_SPOT_LEN)) {
        bail!(
            "refine suggestion {n}: the spot is longer than {MAX_SPOT_LEN} bytes or holds control \
             characters"
        );
    }
    if !text_ok(&s.run, MAX_RUN_LEN) {
        bail!(
            "refine suggestion {n}: the run id is longer than {MAX_RUN_LEN} bytes or holds control \
             characters"
        );
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
