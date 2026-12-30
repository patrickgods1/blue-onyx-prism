//! Suggestions for overlapping boxes ([`stacks::overlaps`]: nested or partly overlapping pairs no
//! rule may settle). Pure. A blind human test failed the automatic rule (13 of 99 drops removed a
//! real object) while it named the right box on 86 of 99, so a suggestion is only that: nothing here
//! changes a box's state, a frame's status, `reviewed_at` or `overlaps_checked`. [`apply`] only
//! writes [`LabelFile::overlap_suggestions`]; a box changes when a reviewer accepts a suggestion on
//! the Review tab.
//!
//! The signals, ported from the research script that reproduced the measured numbers (it is not in
//! the repository or its history, so `tests/data/overlaps_parity.json`, which holds its answers on
//! synthetic pairs, is frozen and cannot be regenerated: a difference is a change in this code,
//! never a reason to edit the fixture):
//!
//! - [`witnesses`]: the independent detectors that found a box, counted once each;
//! - the zoom check: RF-DETR L on a crop of the pair's union, matched one-to-one to the two boxes by
//!   [`match_zoom`], in frame coordinates ([`ZOOM_MATCH_IOU`], [`ZOOM_SCORE`]).
//!
//! [`suggest`] combines them. The research table, then the fallback the assist mode adds:
//!
//! | Zoom sees | Witnesses | Suggestion |
//! |---|---|---|
//! | both boxes | any | [`Verdict::TwoObjects`] |
//! | only X | X has more, or a tie | drop the other |
//! | only X | the other has more | [`Verdict::Unclear`] |
//! | neither, or it cannot look | one box has more | drop the other, `low_confidence` |
//! | neither, or it cannot look | a tie | [`Verdict::Unclear`] |
//!
//! "It cannot look": a class outside RF-DETR's label space ([`no_zoom`]) or an unreadable frame.
//! [`Verdict::Unclear`] records that a pair was looked at, so a rerun resumes after it; the page
//! shows nothing for it.
//!
//! **Guards** ([`guarded`]): a drop never takes a drawn box, a box a reviewer moved (`orig_bbox`) or
//! one a reviewer relabelled; such a pair is [`Verdict::Unclear`]. `model_label` alone is not a
//! reviewer's mark: an auto-label run and the pre-fill also set it when they map a spelling onto the
//! class list (`motorbike` on a `motorcycle` box, the guard the research report found firing wrongly).
//! A label that names the box's own class under another spelling ([`super::map_class`]) therefore does
//! not guard; one of another class (`truck` on a `car` box), or of no class of the list, does.
//!
//! **Keys.** A suggestion names its two boxes by `bbox`. A suggestion whose boxes moved or went, or
//! whose pair stopped being open, is stale and ignored ([`live`]), never an error. A frame holds at
//! most [`MAX_SUGGESTIONS`], strongest first ([`strength`]).
//!
//! Twin of the Review tab's `liveSuggestions` and `acceptOverlap` (`assets/review-rules.js`), which
//! [`live`] and [`accept`] state as Rust: keep them in step (`tests/it/js_rules.rs` runs both on
//! generated frames). The page cannot call [`super::map_class`],
//! so `GET /v1/review/labels` names the live suggestions with their boxes (`overlap_live_boxes`:
//! [`Live::index`], [`Live::a`], [`Live::b`] in the file as served) and the page only adds what
//! changes while the frame is open (a move, a relabel, a rejected box). Where two boxes share a
//! position and [`live`] passes over the first for a relabel, the page therefore takes the second too
//! (RR-T9). It holds a suggestion to those boxes: where an edit on the page ends that pair, a twin at
//! the same key is offered only once the frame is loaded again, where [`live`] on the edited file
//! would take the twin at once. An older server's `overlap_live` names only the suggestion; with it
//! the page takes the first pair at the key.

use super::bulk::Wanted;
use super::repeats::same_object;
use super::stacks::{self, STACK_IOU};
use super::{BoxState, LabelBox, LabelFile, Source, Status};
use crate::training::autolabel::catalog::coco_class;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// The zoom's detection must overlap a box this much to have seen it (the measured operating point).
pub const ZOOM_MATCH_IOU: f64 = 0.6;
/// Lowest zoom detection score that counts as seeing a box (the measured operating point).
pub const ZOOM_SCORE: f64 = 0.5;
/// Lowest detection score the zoom check keeps: under [`ZOOM_SCORE`] a detection cannot see a box,
/// but it still fills `other_score`.
pub const ZOOM_FLOOR: f64 = 0.1;
/// Crop padding, a share of the union's size on every side.
pub const ZOOM_PAD: f64 = 0.2;
/// An `other_score` at or above this is the weak band: 6 of 17 such drops removed a real object.
pub const WEAK_OTHER_SCORE: f64 = 0.3;
/// Lower edges of the `other_score` bands of a strong drop, weakest detection first (judged failures:
/// none 2 of 31, under 0.2 3 of 35, under 0.3 2 of 17).
const OTHER_BANDS: [f64; 2] = [0.1, 0.2];
/// Most suggestions of one frame (the most open pairs measured on one frame is 29).
pub const MAX_SUGGESTIONS: usize = 64;
/// Longest [`Suggestion::why`], in characters.
pub const MAX_WHY_LEN: usize = 300;

/// `why` in at most [`MAX_WHY_LEN`] characters: a longer one ends after its last whole word that
/// fits (in the middle of a word only when that one is very long), with an ellipsis.
fn fit_why(why: &mut String) {
    if why.chars().count() <= MAX_WHY_LEN {
        return;
    }
    let mut head: String = why.chars().take(MAX_WHY_LEN - 1).collect();
    if let Some((words, last)) = head.rsplit_once(char::is_whitespace)
        && last.chars().count() < MAX_WHY_LEN / 2
    {
        head = words.trim_end_matches([' ', ',', ';', ':']).to_string();
    }
    head.push('\u{2026}');
    *why = head;
}

/// Bring the reasons of stored suggestions within [`MAX_WHY_LEN`]. The Review tab sends a frame's
/// suggestions back as it was served them, so a longer stored one would make every save of the
/// frame fail [`check`].
pub(super) fn shorten(list: &mut [Suggestion]) {
    for s in list {
        fit_why(&mut s.why);
    }
}

/// What a suggestion proposes for its pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Reject box `a` as a duplicate of box `b`.
    DropA,
    /// Reject box `b` as a duplicate of box `a`.
    DropB,
    /// One real object each: keep both.
    TwoObjects,
    /// Looked at, no suggestion: the reviewer's call.
    Unclear,
    /// A verdict this build does not know (a newer build's): ignored, the file still loads.
    #[serde(other)]
    Unknown,
}

/// A suggestion for one open pair (see the module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Suggestion {
    /// The two boxes, lower bbox first: the key.
    pub a: [f32; 4],
    pub b: [f32; 4],
    pub verdict: Verdict,
    /// Why, in plain words.
    #[serde(default)]
    pub why: String,
    /// A drop: the zoom's score on the kept box. Two objects: its score on box `a`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kept_score: Option<f32>,
    /// A drop: the best other detection on the dropped box, 0 if none. Two objects: the zoom's score
    /// on box `b`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub other_score: Option<f32>,
    /// The witnesses alone: the zoom gave no answer.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub low_confidence: bool,
    /// A drop with `other_score` at or above [`WEAK_OTHER_SCORE`]: the page warns.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub weak: bool,
}

/// One box of a pair as [`suggest`] sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct Side {
    pub bbox: [f32; 4],
    /// The list's spelling of its label.
    pub class: String,
    /// A drop may not take it ([`guarded`]).
    pub guarded: bool,
}

/// An open pair, lower bbox first (`a`).
#[derive(Debug, Clone, PartialEq)]
pub struct Pair {
    pub a: Side,
    pub b: Side,
}

impl Pair {
    /// The box the zoom crops around.
    pub fn union(&self) -> [f32; 4] {
        let (a, b) = (&self.a.bbox, &self.b.bbox);
        [
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[2].max(b[2]),
            a[3].max(b[3]),
        ]
    }

    fn is(&self, s: &Suggestion) -> bool {
        self.a.bbox == s.a && self.b.bbox == s.b
    }
}

/// An open pair of a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Open {
    pub pair: Pair,
    /// [`witnesses`] of `a` and `b`.
    pub witnesses: [Vec<String>; 2],
}

/// A detection of the zoom check, in frame coordinates.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Det {
    pub label: String,
    pub bbox: [f64; 4],
    pub score: f64,
}

/// What the zoom check has for a pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Zoom<'a> {
    /// It could not look: a class outside its label space, an unreadable frame.
    Unavailable,
    /// Its detections on the pair's crop.
    Looked(&'a [Det]),
}

/// A box coordinate as the label file holds it: the decimal text f32 shortest formatting writes, read
/// as f64. That is what the script and the research reference compare, so a threshold falls alike.
fn wide(b: &[f32; 4]) -> [f64; 4] {
    b.map(|v| v.to_string().parse().unwrap_or_else(|_| f64::from(v)))
}

/// Intersection over union in f64 (the script's `iou`): 0 when the boxes do not overlap.
fn iou64(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let iw = a[2].min(b[2]) - a[0].max(b[0]);
    let ih = a[3].min(b[3]) - a[1].max(b[1]);
    if iw <= 0.0 || ih <= 0.0 {
        return 0.0;
    }
    let inter = iw * ih;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// The independent detectors that found box `i`: over the frame's boxes in any state, box `i` and
/// those of one object at IoU >= [`STACK_IOU`], the keys of `labelers`, plus `serving` for a
/// `source: model` box. Sorted, each once.
pub fn witnesses(boxes: &[LabelBox], i: usize) -> Vec<String> {
    let Some(b) = boxes.get(i) else {
        return Vec::new();
    };
    let mut out = BTreeSet::new();
    for (k, o) in boxes.iter().enumerate() {
        if k == i || (same_object(&b.label, &o.label) && super::iou(&b.bbox, &o.bbox) >= STACK_IOU)
        {
            out.extend(o.auto.labelers.keys().cloned());
            if o.source == Source::Model {
                out.insert("serving".to_string());
            }
        }
    }
    out.into_iter().collect()
}

/// A reviewer changed the class of `b`: `model_label` names another class than the box's own, or no
/// class of `classes` (see the module docs on a mapped spelling).
fn reviewer_relabelled(b: &LabelBox, classes: &[String]) -> bool {
    b.model_label.as_deref().is_some_and(|m| {
        !super::map_class(m, classes).is_some_and(|c| c.eq_ignore_ascii_case(b.label.trim()))
    })
}

/// Whether a drop may not take `b`: drawn, moved by a reviewer, or relabelled by one.
pub fn guarded(b: &LabelBox, classes: &[String]) -> bool {
    b.source == Source::Human || b.orig_bbox.is_some() || reviewer_relabelled(b, classes)
}

/// `true` when `x` comes before `y` by bbox, so a pair has one order whatever the file's.
fn before(x: &LabelBox, y: &LabelBox) -> bool {
    super::cmp_box(&x.bbox, &y.bbox).is_le()
}

/// The open pairs of `f` ([`stacks::overlaps`]), each lower bbox first with its witnesses.
pub fn open_pairs(f: &LabelFile, wanted: &Wanted<'_>) -> Vec<Open> {
    let side = |b: &LabelBox| Side {
        bbox: b.bbox,
        class: wanted.class_of(&b.label).unwrap_or(&b.label).to_string(),
        guarded: guarded(b, wanted.classes),
    };
    stacks::overlaps(&f.boxes, wanted)
        .into_iter()
        .filter_map(|(i, j)| {
            let (x, y) = (f.boxes.get(i)?, f.boxes.get(j)?);
            let (ia, ib) = if before(x, y) { (i, j) } else { (j, i) };
            Some(Open {
                pair: Pair {
                    a: side(f.boxes.get(ia)?),
                    b: side(f.boxes.get(ib)?),
                },
                witnesses: [witnesses(&f.boxes, ia), witnesses(&f.boxes, ib)],
            })
        })
        .collect()
}

/// Whether RF-DETR's label space lacks one of the pair's classes: it cannot look.
pub fn no_zoom(pair: &Pair) -> bool {
    coco_class(&pair.a.class).is_none() || coco_class(&pair.b.class).is_none()
}

/// Which detection of `dets` saw each box of the pair: `[a, b]`, indices into `dets`. One detection
/// per box, of one object, score at least `threshold`, IoU at least `min_iou`, best IoU first; a tie of
/// IoU goes to the higher score, then the earlier detection, then box A.
pub fn match_zoom(dets: &[Det], pair: &Pair, min_iou: f64, threshold: f64) -> [Option<usize>; 2] {
    let boxes = [wide(&pair.a.bbox), wide(&pair.b.bbox)];
    let classes = [&pair.a.class, &pair.b.class];
    let mut cand = Vec::new();
    for (i, d) in dets.iter().enumerate() {
        if d.score < threshold {
            continue;
        }
        for side in 0..2 {
            let (Some(class), Some(bbox)) = (classes.get(side), boxes.get(side)) else {
                continue;
            };
            if same_object(&d.label, class) {
                let v = iou64(&d.bbox, bbox);
                if v >= min_iou {
                    cand.push((v, d.score, i, side));
                }
            }
        }
    }
    cand.sort_by(|x, y| {
        y.0.total_cmp(&x.0)
            .then(y.1.total_cmp(&x.1))
            .then(x.2.cmp(&y.2))
            .then(x.3.cmp(&y.3))
    });
    let mut got = [None, None];
    let mut used = Vec::new();
    for (_, _, i, side) in cand {
        if let Some(slot) = got.get_mut(side)
            && slot.is_none()
            && !used.contains(&i)
        {
            *slot = Some(i);
            used.push(i);
        }
    }
    got
}

/// The best saved detection on the dropped box other than the kept box's, 0 if none: it splits the
/// drops into "the zoom saw nothing there" and "the zoom saw something weak there".
pub fn other_score(dets: &[Det], kept: usize, dropped: &Side, min_iou: f64) -> f64 {
    let bbox = wide(&dropped.bbox);
    dets.iter()
        .enumerate()
        .filter(|(i, d)| {
            *i != kept && same_object(&d.label, &dropped.class) && iou64(&d.bbox, &bbox) >= min_iou
        })
        .map(|(_, d)| d.score)
        .fold(0.0, f64::max)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "a score in 0..=1 stored as f32"
)]
fn score32(v: f64) -> f32 {
    v.clamp(0.0, 1.0) as f32
}

/// "3 detectors (gdino, rfdetr, serving)".
fn found_by(w: &[String]) -> String {
    match w.len() {
        0 => "no detector".to_string(),
        1 => format!("1 detector ({})", w.join(", ")),
        n => format!("{n} detectors ({})", w.join(", ")),
    }
}

/// The suggestion for `pair` (see the module docs' table). `witnesses`: of `a` and `b`.
pub fn suggest(pair: &Pair, witnesses: &[Vec<String>; 2], zoom: &Zoom<'_>) -> Suggestion {
    let [wa, wb] = witnesses;
    let base = |verdict: Verdict, mut why: String| {
        fit_why(&mut why);
        Suggestion {
            a: pair.a.bbox,
            b: pair.b.bbox,
            verdict,
            why,
            kept_score: None,
            other_score: None,
            low_confidence: false,
            weak: false,
        }
    };
    let drop_of = |drop_a: bool| {
        if drop_a {
            Verdict::DropA
        } else {
            Verdict::DropB
        }
    };
    let from_witnesses = |no_look: &str| {
        if wa.len() == wb.len() {
            return base(
                Verdict::Unclear,
                format!("{no_look}, and {} found each box", found_by(wa)),
            );
        }
        let drop_a = wa.len() < wb.len();
        let (kept, dropped, side) = if drop_a {
            (wb, wa, &pair.a)
        } else {
            (wa, wb, &pair.b)
        };
        if side.guarded {
            return base(
                Verdict::Unclear,
                format!("{no_look}, and the box with fewer detectors was set by a reviewer"),
            );
        }
        Suggestion {
            low_confidence: true,
            ..base(
                drop_of(drop_a),
                format!(
                    "{no_look}: {} found the kept box, {} found the dropped one",
                    found_by(kept),
                    found_by(dropped)
                ),
            )
        }
    };
    let dets = match zoom {
        Zoom::Unavailable => return from_witnesses("The closer look could not run on this pair"),
        Zoom::Looked(d) => *d,
    };
    let score_of = |i: usize| dets.get(i).map_or(0.0, |d| d.score);
    match match_zoom(dets, pair, ZOOM_MATCH_IOU, ZOOM_SCORE) {
        [Some(x), Some(y)] => {
            let (sx, sy) = (score_of(x), score_of(y));
            Suggestion {
                kept_score: Some(score32(sx)),
                other_score: Some(score32(sy)),
                ..base(
                    Verdict::TwoObjects,
                    format!("A closer look found each box on its own ({sx:.2} and {sy:.2})"),
                )
            }
        }
        [None, None] => from_witnesses("A closer look found neither box"),
        [a_seen, b_seen] => {
            let drop_a = a_seen.is_none();
            let (kept, dropped, side) = if drop_a {
                (wb, wa, &pair.a)
            } else {
                (wa, wb, &pair.b)
            };
            if dropped.len() > kept.len() {
                return base(
                    Verdict::Unclear,
                    format!(
                        "A closer look found only one box, but {} found the other against {}",
                        found_by(dropped),
                        found_by(kept)
                    ),
                );
            }
            if side.guarded {
                return base(
                    Verdict::Unclear,
                    "A closer look found only one box, but a reviewer set the other".to_string(),
                );
            }
            let kept_det = a_seen.or(b_seen).unwrap_or_default();
            let other = other_score(dets, kept_det, side, ZOOM_MATCH_IOU);
            let score = score_of(kept_det);
            let mut why = format!(
                "A closer look found only the kept box ({score:.2}): {} found it, {} found the \
                 dropped one",
                found_by(kept),
                found_by(dropped)
            );
            if other > 0.0 {
                why.push_str(&format!(
                    "; something weak ({other:.2}) was seen on the dropped box"
                ));
            }
            Suggestion {
                kept_score: Some(score32(score)),
                other_score: Some(score32(other)),
                weak: other >= WEAK_OTHER_SCORE,
                ..base(drop_of(drop_a), why)
            }
        }
    }
}

/// How strong a suggestion is, higher first; 0 for one that proposes nothing. Bands from the judged
/// sample: strong drops by their `other_score`, then two objects (9 of 45 wrong), then the weak band
/// (6 of 17 wrong), then the witnesses alone (not judged); within a band the higher zoom score.
pub fn strength(s: &Suggestion) -> u32 {
    let other = f64::from(s.other_score.unwrap_or(0.0));
    let band = match s.verdict {
        Verdict::Unclear | Verdict::Unknown => return 0,
        Verdict::TwoObjects => 4,
        Verdict::DropA | Verdict::DropB if s.low_confidence => 2,
        Verdict::DropA | Verdict::DropB if s.weak => 3,
        Verdict::DropA | Verdict::DropB => 7 - OTHER_BANDS.iter().filter(|b| other >= **b).count(),
    };
    let score = (f64::from(s.kept_score.unwrap_or(0.0)).clamp(0.0, 1.0) * 999.0).round();
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a band under 8 and a whole number in 0..=999"
    )]
    let v = band as u32 * 1000 + score as u32;
    v
}

/// A suggestion that still applies, with its boxes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Live<'a> {
    /// Its index in [`LabelFile::overlap_suggestions`].
    pub index: usize,
    pub suggestion: &'a Suggestion,
    /// The boxes `a` and `b` name, indices into the frame's boxes.
    pub a: usize,
    pub b: usize,
}

/// The suggestions of `f` a reviewer can act on: of a frame not skipped and not checked by a reviewer,
/// proposing something, whose pair is still open under its two bboxes, and whose dropped box is not
/// [`guarded`] (it may have been edited since the job). Two boxes at one position (a car and a truck)
/// make one key: the first pair that qualifies. `wanted` None: every label wanted, no class list to
/// tell a mapped spelling from a relabel, so every `model_label` guards.
pub fn live<'a>(f: &'a LabelFile, wanted: Option<&Wanted<'_>>) -> Vec<Live<'a>> {
    if f.status == Status::Skipped || f.overlaps_checked || f.overlap_suggestions.is_empty() {
        return Vec::new();
    }
    let classes = wanted.map_or(&[][..], |w| w.classes);
    let pairs = stacks::overlap_pairs(&f.boxes, wanted);
    let mut out = Vec::new();
    for (index, s) in f.overlap_suggestions.iter().enumerate() {
        if strength(s) == 0 {
            continue;
        }
        let found = pairs.iter().find_map(|&(i, j)| {
            let (x, y) = (f.boxes.get(i)?, f.boxes.get(j)?);
            let (a, b) = if x.bbox == s.a && y.bbox == s.b {
                (i, j)
            } else if y.bbox == s.a && x.bbox == s.b {
                (j, i)
            } else {
                return None;
            };
            let dropped = match s.verdict {
                Verdict::DropA => Some(f.boxes.get(a)?),
                Verdict::DropB => Some(f.boxes.get(b)?),
                _ => None,
            };
            (!dropped.is_some_and(|d| guarded(d, classes))).then_some((a, b))
        });
        if let Some((a, b)) = found {
            out.push(Live {
                index,
                suggestion: s,
                a,
                b,
            });
        }
    }
    out
}

/// The strength of the strongest [`live`] suggestion of `f`, 0 for none: `auto=overlaps` lists
/// the frames in this order.
pub fn frame_strength(f: &LabelFile, wanted: Option<&Wanted<'_>>) -> u32 {
    live(f, wanted)
        .iter()
        .map(|l| strength(l.suggestion))
        .max()
        .unwrap_or(0)
}

/// Whether `f` already holds a suggestion, of any verdict, for `pair`: the job leaves it alone.
pub fn answered(f: &LabelFile, pair: &Pair) -> bool {
    f.overlap_suggestions.iter().any(|s| pair.is(s))
}

/// What [`apply`] did to a frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Applied {
    /// Suggestions proposing a drop, written now.
    pub drops: usize,
    /// Of those, in the weak band.
    pub weak: usize,
    /// Of those, from the witnesses alone.
    pub low_confidence: usize,
    /// Two-object suggestions written now.
    pub two_objects: usize,
    /// Pairs recorded as unclear now.
    pub unclear: usize,
    /// Open pairs with no zoom result: selected but not finished, or moved since.
    pub no_result: usize,
}

impl Applied {
    /// Whether the frame gained or changed a suggestion: only then is it written.
    pub fn changed(&self) -> bool {
        self.drops + self.two_objects + self.unclear > 0
    }
}

/// Write the suggestions of `f`'s open pairs as they stand now (run under the label write lock: a
/// reviewer may be working on the frame), and nothing else: boxes, status, `reviewed_at` and
/// `overlaps_checked` are not touched. `zoom_of` gives the job's answer for a pair of exactly these
/// two boxes, None when there is none: the pair is passed over (a box moved under the job, or its
/// crop did not finish), as is one that stopped being open. A skipped frame and one a reviewer
/// checked are left alone. A pair already answered stays unless `again`.
/// When something new is written, stale suggestions go too and the list is sorted strongest first,
/// at most [`MAX_SUGGESTIONS`]; the counts are of the new suggestions that made it into the list,
/// and a run none of whose new suggestions fit leaves `f` as it was.
pub fn apply<'z>(
    f: &mut LabelFile,
    wanted: &Wanted<'_>,
    again: bool,
    zoom_of: &dyn Fn(&Pair) -> Option<Zoom<'z>>,
) -> Applied {
    let mut done = Applied::default();
    if f.status == Status::Skipped || f.overlaps_checked {
        return done;
    }
    let opens = open_pairs(f, wanted);
    let mut fresh: Vec<Suggestion> = Vec::new();
    let mut list: Vec<Suggestion> = f
        .overlap_suggestions
        .iter()
        .filter(|s| opens.iter().any(|o| o.pair.is(s)))
        .cloned()
        .collect();
    for o in &opens {
        if fresh.iter().any(|s| o.pair.is(s)) || (!again && list.iter().any(|s| o.pair.is(s))) {
            continue;
        }
        let Some(zoom) = zoom_of(&o.pair) else {
            done.no_result += 1;
            continue;
        };
        let s = suggest(&o.pair, &o.witnesses, &zoom);
        if !list.contains(&s) {
            fresh.push(s);
        }
    }
    if fresh.is_empty() {
        return done;
    }
    list.retain(|s| !fresh.iter().any(|n| n.a == s.a && n.b == s.b));
    list.extend(fresh.iter().cloned());
    list.sort_by_key(|s| std::cmp::Reverse(strength(s)));
    list.truncate(MAX_SUGGESTIONS);
    // QA-070: only what reaches the file counts. When no new suggestion survived the bound (each
    // one weaker than every kept one), the file stays as it is: rewriting the same list, or one
    // only short of stale entries, is no answer.
    let mut kept = 0;
    for s in list.iter().filter(|s| fresh.contains(s)) {
        kept += 1;
        match s.verdict {
            Verdict::DropA | Verdict::DropB => {
                done.drops += 1;
                done.weak += usize::from(s.weak);
                done.low_confidence += usize::from(s.low_confidence);
            }
            Verdict::TwoObjects => done.two_objects += 1,
            Verdict::Unclear | Verdict::Unknown => done.unclear += 1,
        }
    }
    if kept == 0 || list == f.overlap_suggestions {
        return Applied {
            no_result: done.no_result,
            ..Applied::default()
        };
    }
    f.overlap_suggestions = list;
    done
}

/// A pending hint [`super::resolve_pending`] would reject, accepted: a save cannot take it.
fn promote(b: &mut LabelBox) {
    if b.state == BoxState::Pending && super::resolve_pending(b) == BoxState::Rejected {
        b.state = BoxState::Accepted;
    }
}

/// What the reviewer's key does (the page's `acceptOverlap`, which is the code that runs: this is
/// its statement in Rust, tested against [`super::resolve_pending`] and [`super::normalize()`]): a drop
/// rejects the box as [`super::RejectReason::Duplicate`] and promotes a hint keeper, which a save would
/// otherwise reject, leaving the object with no box; two objects promotes both. Either way the frame
/// is no longer confirmed empty. Returns false, changing nothing, when `s` is not [`live`].
pub fn accept(f: &mut LabelFile, s: &Suggestion, wanted: &Wanted<'_>) -> bool {
    let Some((a, b)) = live(f, Some(wanted))
        .iter()
        .find(|l| l.suggestion == s)
        .map(|l| (l.a, l.b))
    else {
        return false;
    };
    let (keep, drop) = match s.verdict {
        Verdict::DropA => (vec![b], Some(a)),
        Verdict::DropB => (vec![a], Some(b)),
        _ => (vec![a, b], None),
    };
    for k in keep {
        if let Some(x) = f.boxes.get_mut(k) {
            promote(x);
        }
    }
    if let Some(x) = drop.and_then(|d| f.boxes.get_mut(d)) {
        stacks::mark(x);
    }
    f.empty_confirmed = false;
    true
}

/// Bounds of the suggestions a client sends back (they are only round-tripped): [`super::normalize()`].
pub fn check(list: &[Suggestion]) -> Result<()> {
    if list.len() > MAX_SUGGESTIONS {
        bail!(
            "{} overlap suggestions; at most {MAX_SUGGESTIONS} per frame",
            list.len()
        );
    }
    let score_ok = |s: Option<f32>| s.is_none_or(|v| v.is_finite() && (0.0..=1.0).contains(&v));
    for (i, s) in list.iter().enumerate() {
        let n = i + 1;
        if !s.a.iter().chain(&s.b).all(|v| v.is_finite()) {
            bail!("overlap suggestion {n}: the coordinates are not finite numbers");
        }
        if s.why.chars().count() > MAX_WHY_LEN || s.why.chars().any(char::is_control) {
            bail!(
                "overlap suggestion {n}: the reason is longer than {MAX_WHY_LEN} characters or \
                 holds control characters"
            );
        }
        if !score_ok(s.kept_score) || !score_ok(s.other_score) {
            bail!("overlap suggestion {n}: a score is not between 0 and 1");
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
