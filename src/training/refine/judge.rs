//! The judge of the dataset check: one reviewed frame's label file against what a fold model that
//! never saw its camera day detected there ([`judge`]). Pure. It proposes suggestions only
//! ([`crate::collect::labels::refine`]) and returns what the report counts (loose labels, which
//! training boxes the model found).
//!
//! The rules, in order (every constant below with its reason):
//!
//! 1. Candidates: detections of wanted classes at [`MATCH_MIN_SCORE`] or more, and the frame's
//!    training boxes that are no ignore region.
//! 2. One-to-one matching of same-object pairs ([`same_object`]) at IoU >= [`LOOSE_IOU_MIN`], best
//!    IoU first. Without it a loose label (IoU 0.1-0.3 to its detection) would yield an `add` on top
//!    of the object plus a `verify` on the label.
//! 3. A matched pair at IoU >= [`GOOD_IOU`], or on a box a reviewer drew, moved or relabelled
//!    ([`LabelBox::relabelled_from`]: another spelling of its class is no relabel): fine.
//!    Below: `loose`, counted for the report. A loose pair whose detection scores
//!    [`TIGHTEN_FOLD_SCORE`] or more, on a label of a wanted class RF-DETR L can see
//!    ([`coco_class`]) that is not too small (the floor of rule 4), is a candidate for a closer
//!    look ([`Judged::candidates`], [`Loose`]): the zoom stage of the check
//!    ([`super::tighten`]) runs RF-DETR L on a crop of the pair, and [`tighten_verdict`] decides
//!    from both looks whether a better-fitting box is proposed (`tighten`). A fold model's box
//!    alone never overrules a label: fold models are short-trained at a small input size.
//! 4. `add`: an unmatched detection at [`ADD_SCORE`] or more, at least [`FLOOR_PX`] on its short side
//!    at model input, that no box of its object that is not rejected and no ignore box covers
//!    ([`covers`]), and no judged reject of its object lies on at IoU >= [`REJECT_BLOCK_IOU`].
//!    **At a static spot** ([`spot_of`]: the detection lies at a spot of the check's table,
//!    [`statics::Table::spot_at`], that is still a spot without the frame's camera-day,
//!    [`statics::Spot::holds_without`]; people and animals form no spot,
//!    [`statics::may_be_static`]) the score may be as low as [`ADD_SCORE_AT_SPOT`]; such an
//!    add carries the spot's id ([`Suggestion::spot`], the check's evidence: the Static objects
//!    card places it by geometry), its own class from [`ADD_SCORE`] up and the spot's most common
//!    label (through the class list) below, and says where its evidence comes from. Measured on kept fold detections of 851
//!    frames: an uncovered detection at a place labelled on 10 or more other frames of its camera
//!    is real about 90% of the time down to 0.3, while elsewhere detections at 0.3-0.5 are almost
//!    all false. The evidence leaves out the frame's camera-day, not the frame's whole fold: it is
//!    the reviewer's labels, which the fold model's blindness does not concern (it never saw
//!    those frames either way), and other days of the fold are other looks at the place; only
//!    frames of the same day are near copies of this one.
//! 5. `verify`: an unmatched training box no reviewer drew or moved, with no same-object detection
//!    (at [`MATCH_MIN_SCORE`] or more, as every candidate) at IoU >= [`VERIFY_IOU`], of a class
//!    with [`MIN_CLASS_BOXES`] boxes or more in what the fold model trained on, at least
//!    [`FLOOR_PX`] on its short side at model input.
//! 6. `relabel`: a training box no reviewer drew or relabelled (as in rule 3), on which a detection
//!    of another object (not [`same_object`]) at [`RELABEL_SCORE`] or more lies at IoU >= [`RELABEL_IOU`], and
//!    no same-object detection at [`RELABEL_BLOCK_SCORE`] or more at IoU >= [`VERIFY_IOU`]. Such a
//!    box gets no `verify` (the relabel says more), and the detection no `add` of its own (it is the
//!    evidence of the relabel, not a second object). A detection matched in step 2 is never relabel
//!    evidence: its own box explains it.
//! 7. Only what [`refine::live`] shows is returned, so the judge never stores a suggestion a
//!    reviewer would not see. Only reviewed frames are judged (a confirmed-empty one can get an
//!    `add`); skipped and unreviewed frames get nothing.
//!
//! "Short side at model input" is `min(w / W, h / H) * imgsz` ([`short_px`]), the plan's measure of
//! too small. With `collect.size_floor` set ([`Context::floor`]) that rule applies too
//! ([`under_floor`], at the floor's own input size, as the export and the Review page apply it):
//! "at least [`FLOOR_PX`]" above reads "at least [`FLOOR_PX`] and not under the floor", and a
//! training box under the floor is an ignore region of the export, so the check treats it as one:
//! no candidate in steps 2-6 (no verify, no relabel, no loose count, out of the recall but for its
//! size table, where it counts with [`BoxFact::under_floor`]), while it still covers detections of
//! its object in step 4 (no add lands on it). The fold models themselves train on every label
//! (their exports apply no floor), so the size table measures what the recipe can find.
//!
//! **A quick check** ([`Context::model`], [`super::quick`]) applies the same rules with a model the
//! user trained instead of a fold model, on frames it never trained or validated on: `imgsz` is its
//! input size, `class_boxes` what its run trained on, and a wanted class it does not have
//! ([`ModelJudge::classes`]) gets no `verify` (step 5), its labels are no `relabel` target (step 6)
//! and stay out of the recall (its detections of other classes cannot say the label is wrong; its
//! silence is no miss), and such a label covers a detection of any class in step 4 at IoU >=
//! [`UNKNOWN_CLASS_COVER_IOU`] (the model names the object it cannot name by another class: no
//! second box on it; a smaller object inside or beside the box is still an add). Every `why`
//! names the model instead of "a model that never saw this camera-day": it may well have trained
//! on other frames of that camera-day.

use crate::collect::labels::bulk::Wanted;
use crate::collect::labels::overlaps::Det as ZoomDet;
use crate::collect::labels::refine::{self, Kind, Suggestion};
use crate::collect::labels::repeats::same_object;
use crate::collect::labels::statics::{self, Spot};
use crate::collect::labels::{
    BoxState, LabelBox, LabelFile, SizeFloor, Source, Status, clamp_box, covers, inside_share, iou,
    stacks, under_floor,
};
use crate::geom::{area, proper_box};
use crate::model::coco::coco_class;
use crate::training::autolabel::triage::Det;
use crate::training::overlaps::zoom::CropPlace;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Detections below this score are not used at all (no candidate, no pair, not "seen"; the fold
/// models are run with it as their threshold). Measured: under 0.15 a fold model's guesses overlap
/// nearly every label, which silenced `verify` (2 of 2,755 training boxes on the first real run, at
/// 0.05, although the fold models missed 304 at 0.3). Labels whose best same-object detection
/// scores under 0.15 were about half label problems on a by-hand check; those at 0.15-0.3 almost
/// all real, dim objects.
pub const MATCH_MIN_SCORE: f32 = 0.15;
/// IoU from which a detection and a training box of one object are a pair: a loose label still
/// overlaps its object this much.
pub const LOOSE_IOU_MIN: f32 = 0.1;
/// IoU from which a matched pair is a good label; below it the label is `loose`.
pub const GOOD_IOU: f32 = 0.75;
/// Score from which an unmatched detection is proposed as a missing box: below it fold models
/// guess too often for a reviewer's time.
pub const ADD_SCORE: f32 = 0.5;
/// IoU from which a label of a wanted class a quick check's model does not have explains a
/// detection of another class (rule 4): the model names that box's object by a class it has, so the
/// detection is about the same box; a person standing in front of a labelled truck is not.
pub const UNKNOWN_CLASS_COVER_IOU: f32 = 0.5;
/// Score from which an unmatched detection at a static spot is proposed as a missing box (rule 4):
/// labels at the place on other days make a weaker find worth a look.
pub const ADD_SCORE_AT_SPOT: f32 = 0.3;
/// Short side at model input (pixels) under which neither an `add` nor a `verify` is proposed:
/// RF-DETR cannot see below about one 10-12 px patch.
pub const FLOOR_PX: f32 = 10.0;
/// IoU from which a same-object detection counts as having found a training box (no `verify`).
pub const VERIFY_IOU: f32 = 0.3;
/// Boxes of a class the fold model trained on from which it is expected to find the class at all:
/// rarer classes would make every box a `verify` (counted per fold: a dominant camera day held out
/// can leave its fold model few boxes of a class the whole selection has many of).
pub const MIN_CLASS_BOXES: usize = 50;
/// IoU from which another object's detection lies on a training box (`relabel`).
pub const RELABEL_IOU: f32 = 0.7;
/// Score from which another object's detection is evidence for a `relabel`.
pub const RELABEL_SCORE: f32 = 0.8;
/// A same-object detection at this score on the box means the model sees the labelled class too:
/// no `relabel`.
pub const RELABEL_BLOCK_SCORE: f32 = 0.3;
/// IoU from which a judged reject of its object blocks an `add` (the place a reviewer said no to;
/// [`crate::collect::labels::MATCH_IOU`]).
pub const REJECT_BLOCK_IOU: f32 = crate::collect::labels::MATCH_IOU;
/// Score from which a detection "finds" a training box in the report's recall: a production-like
/// threshold.
pub const FOUND_SCORE: f32 = 0.3;
/// IoU from which a detection finds a training box in the report's recall (the benchmark's AP50).
pub const FOUND_IOU: f32 = 0.5;
/// Score from which a fold model's detection of a loose label makes the pair a candidate for the
/// closer look ([`Loose`]): weaker finds are too often a short-trained model's guess to spend a
/// crop on (the same cut-off as an `add`, [`ADD_SCORE`]).
pub const TIGHTEN_FOLD_SCORE: f32 = 0.5;
/// Score from which a detection of the closer look counts as a box at all: the overlap check's
/// measured operating point ([`crate::collect::labels::overlaps::ZOOM_SCORE`]), same model, same
/// crops.
pub const TIGHTEN_ZOOM_SCORE: f32 = 0.5;
/// IoU from which the closer look's box agrees with the fold model's: the overlap check's match IoU
/// ([`crate::collect::labels::overlaps::ZOOM_MATCH_IOU`]). Two independent looks that agree with
/// each other and not with the label outvote it; one look alone does not.
pub const TIGHTEN_AGREE_IOU: f32 = 0.6;
/// Share of a second detection of the closer look (of the label's object, not `Z` again) inside the
/// label from which the label spans that object too ([`NoTighten::SpansTwo`]): the overlap check's
/// share for a box nested in another ([`stacks::NESTED_SHARE`], 0.8). Moving such a label onto `Z`
/// would leave the other object unlabelled.
pub const TIGHTEN_SPAN_INSIDE: f32 = stacks::NESTED_SHARE;
/// Pixels within which an edge of `Z` lies on an edge of its crop ([`NoTighten::CropEdge`]): the
/// script's boxes are kept to 0.1 px and its crops are whole pixels, so an object cut by the crop
/// ends there exactly, give or take the model's last pixel.
pub const TIGHTEN_EDGE_PX: f32 = 1.0;

/// One frame to judge.
#[derive(Debug, Clone, Copy)]
pub struct FrameInput<'a> {
    pub file: &'a LabelFile,
    /// The frame's size (its sidecar).
    pub width: u32,
    pub height: u32,
    /// The fold model's detections on it.
    pub dets: &'a [Det],
    /// Its camera and day (`YYYY-MM-DD`): the static spots it may use ([`spot_of`]).
    pub camera: &'a str,
    pub day: &'a str,
}

/// The model of a quick check ([`super::quick`]) as the judge needs it: its name for the `why` of
/// its suggestions and the wanted classes it has.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelJudge {
    /// The configured model's name.
    pub name: String,
    /// Its classes in the class list's spelling ([`Wanted::class_of`] of each), hidden ones too.
    /// A wanted class it does not have: its labels get no `verify` and no `relabel` (the model
    /// cannot see the class, so its silence or another class's detection on such a label says
    /// nothing about it), and are not in the recall.
    pub classes: std::collections::BTreeSet<String>,
}

/// What every frame of a check shares.
#[derive(Debug, Clone, Copy)]
pub struct Context<'a> {
    pub wanted: &'a Wanted<'a>,
    /// The fold models' input size; a quick check's model's own.
    pub imgsz: u32,
    /// Training boxes per class (the list's spelling) of the frames the fold model trained on
    /// (the selection without the fold's frames: [`super::class_boxes`]), ignore regions left out;
    /// for a quick check, what its model's run trained on (its `dataset.json`).
    pub class_boxes: &'a BTreeMap<String, usize>,
    /// The check's id ([`Suggestion::run`]).
    pub run: &'a str,
    /// The static spots of the check's selection ([`super::Selected::spots`]); None: no spot rule.
    pub spots: Option<&'a statics::Table>,
    /// `collect.size_floor`: when set, a training box under it ([`under_floor`], as the export and
    /// the Review page apply it) is an ignore region here, and nothing under it is suggested; the
    /// noise rule of [`FLOOR_PX`] at `imgsz` holds as well (see [`judge`]).
    pub floor: Option<SizeFloor>,
    /// A quick check's model; None: the fold models (each never saw the frame's camera-day).
    pub model: Option<&'a ModelJudge>,
}

impl Context<'_> {
    /// Who looked, as the `why` of a suggestion starts: `a model that never saw this camera-day`,
    /// or `<model> (never trained on this frame)`.
    fn who(&self) -> String {
        match self.model {
            None => "a model that never saw this camera-day".into(),
            Some(m) => format!("{} (never trained on this frame)", m.name),
        }
    }

    /// Whether the judging model has `class` (a wanted class): fold models have every one.
    fn knows(&self, class: &str) -> bool {
        self.model.is_none_or(|m| m.classes.contains(class))
    }
}

/// A training box as the report's recall counts it.
#[derive(Debug, Clone, PartialEq)]
pub struct BoxFact {
    /// The class (the list's spelling).
    pub class: String,
    /// Short side at model input ([`short_px`]).
    pub short_px: f32,
    /// A same-object detection at [`FOUND_SCORE`] found it at IoU >= [`FOUND_IOU`] (one to one).
    pub found: bool,
    /// It lies at a static spot that holds without the frame's camera-day ([`spot_of`]).
    pub at_spot: bool,
    /// Under the configured size floor ([`Context::floor`]): an ignore region for the check, so
    /// only the recall by size counts it (that table is what the floor is chosen from).
    pub under_floor: bool,
}

/// The static spot of `ctx` a box of `label` at `bbox` (pixels of `frame`) lies at, when that spot
/// is still one without the frame's camera-day ([`statics::Spot::holds_without`]: one day's
/// frames are near copies, so a spot that day alone makes is no evidence for its frames). None
/// without a spot table, for a frame of unknown size, or at no such spot.
pub fn spot_of<'c>(
    ctx: &Context<'c>,
    frame: &FrameInput<'_>,
    label: &str,
    bbox: &[f32; 4],
) -> Option<&'c Spot> {
    let table = ctx.spots?;
    let nb = statics::normalised(bbox, frame.width, frame.height)?;
    table
        .spot_at(frame.camera, label, &nb)
        .filter(|s| s.holds_without(frame.day))
}

/// What [`judge`] made of a frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Judged {
    /// The suggestions, every one [`refine::live`] on the file.
    pub suggestions: Vec<Suggestion>,
    /// Matched pairs below [`GOOD_IOU`] on boxes no reviewer drew, moved or relabelled.
    pub loose: usize,
    /// Of those, the candidates for the closer look (rule 3).
    pub candidates: Vec<Loose>,
    /// The frame's training boxes of wanted classes, for the recall.
    pub boxes: Vec<BoxFact>,
}

/// A loose label worth a closer look (rule 3): the label box `L` and the fold model's detection
/// `D` of the same object. The zoom stage crops their union ([`Loose::union`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Loose {
    /// The label box `L`, exactly as in the file (the key of a `tighten`).
    pub target: [f32; 4],
    /// Its label as written ([`Suggestion::target_label`]).
    pub target_label: String,
    /// Its class (the list's spelling).
    pub class: String,
    /// The fold model's detection `D`, clamped to the frame.
    pub det: [f32; 4],
    /// `D`'s score.
    pub det_score: f32,
}

impl Loose {
    /// The union of `L` and `D`: the crop the closer look pads and runs on.
    pub fn union(&self) -> [f32; 4] {
        let (l, d) = (self.target, self.det);
        [
            l[0].min(d[0]),
            l[1].min(d[1]),
            l[2].max(d[2]),
            l[3].max(d[3]),
        ]
    }

    /// Whether `other` is this pair (exact boxes, the label alike): a candidate of a judgement
    /// made again under the label write lock finds the closer look made for it.
    pub fn same_pair(&self, other: &Loose) -> bool {
        let bits = |b: &[f32; 4]| b.map(f32::to_bits);
        bits(&self.target) == bits(&other.target)
            && bits(&self.det) == bits(&other.det)
            && self
                .target_label
                .trim()
                .eq_ignore_ascii_case(other.target_label.trim())
    }
}

/// The short side of `b` at model input: `min(w / W, h / H) * imgsz`. Infinite for a frame of
/// unknown size (no floor applies there).
pub fn short_px(b: &[f32; 4], width: u32, height: u32, imgsz: u32) -> f32 {
    if width == 0 || height == 0 {
        return f32::INFINITY;
    }
    let w = (b[2] - b[0]).max(0.0) / width as f32;
    let h = (b[3] - b[1]).max(0.0) / height as f32;
    w.min(h) * imgsz as f32
}

/// The object key of a label: the wanted class's spelling, else the label, lower case (for
/// [`same_object`]).
fn key_of(label: &str, wanted: &Wanted<'_>) -> String {
    wanted
        .class_of(label)
        .unwrap_or(label)
        .trim()
        .to_ascii_lowercase()
}

/// A detection of a wanted class.
#[derive(Debug)]
struct D {
    class: String,
    key: String,
    bbox: [f32; 4],
    score: f32,
}

/// A training box that is no ignore region.
#[derive(Debug)]
struct T<'a> {
    b: &'a LabelBox,
    /// Its wanted class (the list's spelling); None for an unwanted label.
    class: Option<String>,
    key: String,
}

/// Per training box: its matched detection and their IoU.
type ByBox = Vec<Option<(usize, f32)>>;
/// Per detection: its matched training box.
type ByDet = Vec<Option<usize>>;

/// Greedy one-to-one matching of same-object pairs of `dets` and `train` at IoU >= `min_iou`
/// (detections at `min_score` or more), best IoU first: `(box -> (detection, IoU), detection ->
/// box)`.
fn matching(dets: &[D], train: &[T<'_>], min_iou: f32, min_score: f32) -> (ByBox, ByDet) {
    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for (di, d) in dets.iter().enumerate() {
        if d.score < min_score {
            continue;
        }
        for (ti, t) in train.iter().enumerate() {
            if !same_object(&d.key, &t.key) {
                continue;
            }
            let v = iou(&d.bbox, &t.b.bbox);
            if v >= min_iou {
                pairs.push((v, di, ti));
            }
        }
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut by_box = vec![None; train.len()];
    let mut by_det = vec![None; dets.len()];
    for (v, di, ti) in pairs {
        if by_det.get(di).copied().flatten().is_some()
            || by_box.get(ti).copied().flatten().is_some()
        {
            continue;
        }
        if let (Some(d), Some(t)) = (by_det.get_mut(di), by_box.get_mut(ti)) {
            *d = Some(ti);
            *t = Some((di, v));
        }
    }
    (by_box, by_det)
}

/// A box a reviewer drew, moved or gave another class: never loose, never refitted.
fn reviewers(b: &LabelBox) -> bool {
    b.source == Source::Human || b.orig_bbox.is_some() || b.relabelled_from().is_some()
}

fn suggestion(kind: Kind, run: &str, why: String) -> Suggestion {
    Suggestion {
        kind,
        target: None,
        target_label: None,
        bbox: None,
        label: None,
        score: None,
        why,
        spot: None,
        answer: None,
        run: run.to_string(),
    }
}

/// Judge one frame (see the module docs).
pub fn judge(frame: &FrameInput<'_>, ctx: &Context<'_>) -> Judged {
    let f = frame.file;
    let mut out = Judged::default();
    if f.status != Status::Reviewed {
        return out;
    }
    let wanted = ctx.wanted;
    let size = |b: &[f32; 4]| short_px(b, frame.width, frame.height, ctx.imgsz);
    // A training box under the configured size floor (the export's rule) is an ignore region of
    // the export: not judged.
    let floor = ctx.floor.filter(SizeFloor::is_on);
    let under = |b: &[f32; 4]| under_floor(b, frame.width, frame.height, floor);
    let ignored = |b: &LabelBox| under(&b.bbox);
    // Too small to suggest anything about: under that floor, or under FLOOR_PX at the fold
    // models' input, whichever is larger (a permissive floor does not let through what the fold
    // models cannot see).
    let small = |b: &[f32; 4]| under(b) || size(b) < FLOOR_PX;
    // 1. Candidates: scores within 0..=1 and boxes within the frame (a model's raw output can
    // stray past either, and a suggestion must stay within what a save accepts).
    let dets: Vec<D> = frame
        .dets
        .iter()
        .filter(|d| d.score.is_finite() && d.score >= MATCH_MIN_SCORE && proper_box(&d.bbox))
        .filter_map(|d| {
            let class = wanted.class_of(&d.label)?;
            let bbox = if frame.width > 0 && frame.height > 0 {
                clamp_box(d.bbox, frame.width, frame.height)
            } else {
                d.bbox
            };
            proper_box(&bbox).then(|| D {
                class: class.to_string(),
                key: class.trim().to_ascii_lowercase(),
                bbox,
                score: d.score.clamp(0.0, 1.0),
            })
        })
        .collect();
    let all_train: Vec<T<'_>> = f
        .boxes
        .iter()
        .filter(|b| b.is_training() && !b.is_ignore() && proper_box(&b.bbox))
        .map(|b| T {
            b,
            class: wanted.class_of(&b.label).map(str::to_string),
            key: key_of(&b.label, wanted),
        })
        .collect();
    // The report's recall: its own matching at a production-like score, over every training box
    // (the recall by size is what a floor is chosen from; the others leave out those under it).
    let (found, _) = matching(&dets, &all_train, FOUND_IOU, FOUND_SCORE);
    for (t, hit) in all_train.iter().zip(&found) {
        // A class the quick check's model does not have is no miss of it.
        if let Some(class) = t.class.as_ref().filter(|c| ctx.knows(c)) {
            out.boxes.push(BoxFact {
                class: class.clone(),
                short_px: size(&t.b.bbox),
                found: hit.is_some(),
                at_spot: spot_of(ctx, frame, class, &t.b.bbox).is_some(),
                under_floor: ignored(t.b),
            });
        }
    }
    let train: Vec<T<'_>> = all_train.into_iter().filter(|t| !ignored(t.b)).collect();
    // 2. Pairs.
    let (by_box, by_det) = matching(&dets, &train, LOOSE_IOU_MIN, MATCH_MIN_SCORE);
    let mut found_list: Vec<Suggestion> = Vec::new();
    let mut evidence = vec![false; dets.len()];
    let mut relabelled = vec![false; train.len()];
    // 3. Loose labels, and the candidates for a closer look among them.
    for (t, m) in train.iter().zip(&by_box) {
        if let Some((di, v)) = m
            && *v < GOOD_IOU
            && !reviewers(t.b)
        {
            out.loose += 1;
            if let (Some(class), Some(d)) = (&t.class, dets.get(*di))
                && d.score >= TIGHTEN_FOLD_SCORE
                && !small(&t.b.bbox)
                && coco_class(class).is_some()
            {
                out.candidates.push(Loose {
                    target: t.b.bbox,
                    target_label: t.b.label.clone(),
                    class: class.clone(),
                    det: d.bbox,
                    det_score: d.score,
                });
            }
        }
    }
    // 6. Another class (before the adds: its detection is no add).
    for (ti, t) in train.iter().enumerate() {
        let Some(class) = &t.class else { continue };
        // A model without the label's class cannot say it is another one.
        if t.b.source == Source::Human || t.b.relabelled_from().is_some() || !ctx.knows(class) {
            continue;
        }
        let sees_it = dets.iter().any(|d| {
            same_object(&d.key, &t.key)
                && d.score >= RELABEL_BLOCK_SCORE
                && iou(&d.bbox, &t.b.bbox) >= VERIFY_IOU
        });
        if sees_it {
            continue;
        }
        let best = dets
            .iter()
            .enumerate()
            .filter(|(di, d)| {
                by_det.get(*di).copied().flatten().is_none()
                    && !same_object(&d.key, &t.key)
                    && d.score >= RELABEL_SCORE
                    && iou(&d.bbox, &t.b.bbox) >= RELABEL_IOU
            })
            .max_by(|a, b| a.1.score.total_cmp(&b.1.score).then(b.0.cmp(&a.0)));
        if let Some((di, d)) = best {
            if let Some(e) = evidence.get_mut(di) {
                *e = true;
            }
            if let Some(r) = relabelled.get_mut(ti) {
                *r = true;
            }
            found_list.push(Suggestion {
                target: Some(t.b.bbox),
                target_label: Some(t.b.label.clone()),
                label: Some(d.class.clone()),
                score: Some(d.score),
                ..suggestion(
                    Kind::Relabel,
                    ctx.run,
                    format!(
                        "{} sees a {} here, score {:.2}, and no {class}",
                        ctx.who(),
                        d.class,
                        d.score
                    ),
                )
            });
        }
    }
    // 4. Missing boxes (from a lower score at a static spot).
    for (di, d) in dets.iter().enumerate() {
        if by_det.get(di).copied().flatten().is_some()
            || evidence.get(di).copied().unwrap_or(false)
            || d.score < ADD_SCORE_AT_SPOT.min(ADD_SCORE)
            || small(&d.bbox)
        {
            continue;
        }
        let spot = spot_of(ctx, frame, &d.class, &d.bbox);
        if spot.is_none() && d.score < ADD_SCORE {
            continue;
        }
        let covered = f.boxes.iter().any(|b| {
            (b.state != BoxState::Rejected || b.is_ignore())
                && ((same_object(&key_of(&b.label, wanted), &d.key) && covers(&b.bbox, &d.bbox))
                    // A quick check's model calls an object of a class it does not have by
                    // another name: a label of such a class explains a detection on that same
                    // box, never a smaller object in or beside it.
                    || (wanted.class_of(&b.label).is_some_and(|c| !ctx.knows(c))
                        && iou(&b.bbox, &d.bbox) >= UNKNOWN_CLASS_COVER_IOU))
        });
        let blocked = f.boxes.iter().any(|b| {
            b.state == BoxState::Rejected
                && !b.is_ignore()
                && !crate::collect::labels::unjudged_reject(b)
                && same_object(&key_of(&b.label, wanted), &d.key)
                && iou(&b.bbox, &d.bbox) >= REJECT_BLOCK_IOU
        });
        if covered || blocked {
            continue;
        }
        let (label, why, spot_id) = match spot {
            Some(s) => {
                // A weak find takes the spot's own label (a truck found at 0.4 where a car is
                // labelled is that car); a confident one keeps its class (a clear truck at a
                // car's place is a truck: another vehicle parked there).
                let at_spot = wanted.class_of(&s.label).unwrap_or(&d.class);
                let label = if d.score >= ADD_SCORE {
                    d.class.clone()
                } else {
                    at_spot.to_string()
                };
                let found = if label == at_spot {
                    "one".to_string()
                } else {
                    format!("a {label}")
                };
                let why = format!(
                    "a {at_spot} is labelled at this place on {} other frames of this camera; {} \
                     found {found} here, score {:.2}",
                    s.frames_without(frame.day),
                    ctx.who(),
                    d.score
                );
                (label, why, Some(s.id.clone()))
            }
            None => (
                d.class.clone(),
                format!(
                    "{} found a {} here, score {:.2}",
                    ctx.who(),
                    d.class,
                    d.score
                ),
                None,
            ),
        };
        found_list.push(Suggestion {
            bbox: Some(d.bbox),
            label: Some(label),
            score: Some(d.score),
            spot: spot_id,
            ..suggestion(Kind::Add, ctx.run, why)
        });
    }
    // 5. Labels no model found.
    for (ti, t) in train.iter().enumerate() {
        let Some(class) = &t.class else { continue };
        if by_box.get(ti).copied().flatten().is_some()
            || relabelled.get(ti).copied().unwrap_or(false)
            || t.b.source == Source::Human
            || t.b.orig_bbox.is_some()
            || !ctx.knows(class)
            || ctx.class_boxes.get(class).copied().unwrap_or(0) < MIN_CLASS_BOXES
            || small(&t.b.bbox)
        {
            continue;
        }
        let seen = dets
            .iter()
            .any(|d| same_object(&d.key, &t.key) && iou(&d.bbox, &t.b.bbox) >= VERIFY_IOU);
        if seen {
            continue;
        }
        let why = match ctx.model {
            None => format!("no model that never saw this camera-day found this {class}"),
            Some(_) => format!("{} did not find this {class}", ctx.who()),
        };
        found_list.push(Suggestion {
            target: Some(t.b.bbox),
            target_label: Some(t.b.label.clone()),
            ..suggestion(Kind::Verify, ctx.run, why)
        });
    }
    // 7. Only what a reviewer would see.
    let mut probe = f.clone();
    probe.refine = found_list;
    let live: Vec<usize> = refine::live(&probe, Some(wanted))
        .iter()
        .map(|l| l.index)
        .collect();
    out.suggestions = probe
        .refine
        .into_iter()
        .enumerate()
        .filter(|(i, _)| live.contains(i))
        .map(|(_, s)| s)
        .collect();
    out
}

/// The closer look's answer for one candidate: RF-DETR L's detections on the padded crop of the
/// pair, in frame coordinates, and where that crop lay (the script's own line; None when it does
/// not say, which [`NoTighten::CropEdge`] then cannot judge).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Look {
    pub dets: Vec<ZoomDet>,
    pub place: Option<CropPlace>,
}

/// Why the closer look's answer for a candidate proposes nothing ([`tighten_verdict`]), in the
/// order the rules are asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NoTighten {
    /// No box of the object agrees with the fold model's (none at all, or (a) fails).
    NoAgree,
    /// (b) `Z` fits the label: the fold model was imprecise, the label is fine.
    LabelFine,
    /// (e) Another box of the closer look fits the label: it found the label's object as labelled.
    LabelFound,
    /// (f) The label spans a second object the closer look tells apart.
    SpansTwo,
    /// (c) `Z` is too small to propose.
    Small,
    /// (g) `Z` ends on an edge of its crop inside the frame: the object goes on past it.
    CropEdge,
    /// (d) `Z` is the neighbour's box.
    Neighbour,
    /// The label is no candidate any more (changed, a reviewer's, too small), or the proposal
    /// would not be live.
    Other,
}

impl NoTighten {
    /// One word for it (the replay's tally).
    pub const fn as_str(self) -> &'static str {
        match self {
            NoTighten::NoAgree => "no_agree",
            NoTighten::LabelFine => "label_fine",
            NoTighten::LabelFound => "label_found",
            NoTighten::SpansTwo => "spans_two",
            NoTighten::Small => "small",
            NoTighten::CropEdge => "crop_edge",
            NoTighten::Neighbour => "neighbour",
            NoTighten::Other => "other",
        }
    }
}

/// Whether `z` ends within [`TIGHTEN_EDGE_PX`] of an edge of the crop at `place` that is not the
/// image's own edge: the object was cut there. False without a place.
fn cut_by_crop(z: &[f32; 4], place: Option<CropPlace>) -> bool {
    let Some(p) = place else {
        return false;
    };
    #[allow(clippy::cast_possible_truncation, reason = "pixels")]
    let c = p.crop.map(|v| v as f32);
    #[allow(clippy::cast_precision_loss, reason = "pixels")]
    let (w, h) = (p.size[0] as f32, p.size[1] as f32);
    let e = TIGHTEN_EDGE_PX;
    (c[0] > 0.0 && z[0] <= c[0] + e)
        || (c[1] > 0.0 && z[1] <= c[1] + e)
        || (c[2] < w && z[2] >= c[2] - e)
        || (c[3] < h && z[3] >= c[3] - e)
}

/// The `tighten` the closer look supports for candidate `c` (a [`Loose`] pair of `frame`, whose
/// file is the label file as it is now), from `look` ([`Look`]), or why none. Pure. The closer
/// look's boxes of the object are its detections of the same object ([`same_object`]) at
/// [`TIGHTEN_ZOOM_SCORE`] or more, clamped to the frame; `Z` is the one with the best IoU to the
/// fold model's `D` (ties: the higher score, then the earlier detection). A `tighten` to `Z` (score
/// `Z`'s) only when:
///
/// - (a) `Z` agrees with the fold model: IoU(`Z`, `D`) >= [`TIGHTEN_AGREE_IOU`];
/// - (b) the label is loose against `Z` too: IoU(`L`, `Z`) < [`GOOD_IOU`] (else the label was fine
///   and the fold model imprecise);
/// - (e) no box of the closer look fits the label: none at IoU(`L`, box) >= [`GOOD_IOU`] (it found
///   the label's object as labelled; `D` and `Z` are then another object, say a car parked behind
///   the labelled one that the fold model missed);
/// - (f) the label spans no second object the closer look tells apart: no other box of the closer
///   look, not `Z` again (IoU with `Z` under [`TIGHTEN_AGREE_IOU`] and not nested in it or around
///   it, [`TIGHTEN_SPAN_INSIDE`]), lies [`TIGHTEN_SPAN_INSIDE`] or more inside `L` (and is no larger
///   than `L`) without another box of the object on the frame covering it ([`covers`]): moving
///   the label onto `Z` would leave that object unlabelled;
/// - (c) `Z` is a proper box on the frame, not under the size floor nor [`FLOOR_PX`] at the fold
///   models' input (rule 4's floor);
/// - (g) `Z` was not cut by its crop: no edge of `Z` within [`TIGHTEN_EDGE_PX`] of an edge of the
///   crop that is not the image's edge (the object goes on past the padded union; the script
///   keeps its boxes to the crop);
/// - (d) `Z` is not another object's box: no other training box or ignore region of the object on
///   the frame overlaps `Z` more than `L` does (the two looks found the neighbour);
///
/// and the label is still a candidate: a training box of the frame, reviewed, no reviewer's box,
/// not under the floor, and the suggestion is [`refine::live`] ([`NoTighten::Other`] otherwise).
pub fn tighten_verdict(
    frame: &FrameInput<'_>,
    c: &Loose,
    look: &Look,
    ctx: &Context<'_>,
) -> Result<Suggestion, NoTighten> {
    let f = frame.file;
    if f.status != Status::Reviewed || !proper_box(&c.target) || !proper_box(&c.det) {
        return Err(NoTighten::Other);
    }
    let wanted = ctx.wanted;
    let (w, h) = (frame.width, frame.height);
    let floor = ctx.floor.filter(SizeFloor::is_on);
    let small =
        |b: &[f32; 4]| under_floor(b, w, h, floor) || short_px(b, w, h, ctx.imgsz) < FLOOR_PX;
    let key = key_of(&c.class, wanted);
    // The label: still a training box no reviewer touched, and big enough to judge.
    let at = f
        .boxes
        .iter()
        .position(|b| {
            b.bbox == c.target
                && b.label.trim().eq_ignore_ascii_case(c.target_label.trim())
                && b.is_training()
                && !b.is_ignore()
        })
        .ok_or(NoTighten::Other)?;
    let l = f.boxes.get(at).ok_or(NoTighten::Other)?;
    if reviewers(l) || small(&l.bbox) {
        return Err(NoTighten::Other);
    }
    let fit = |b: [f32; 4]| {
        if w > 0 && h > 0 {
            clamp_box(b, w, h)
        } else {
            b
        }
    };
    // The closer look's boxes of the object.
    let seen: Vec<(usize, [f32; 4], f32)> = look
        .dets
        .iter()
        .enumerate()
        .filter_map(|(i, d)| {
            #[allow(clippy::cast_possible_truncation, reason = "a score and pixels")]
            let (score, bbox) = (d.score as f32, d.bbox.map(|v| v as f32));
            if !(score.is_finite() && score >= TIGHTEN_ZOOM_SCORE && proper_box(&bbox)) {
                return None;
            }
            if !same_object(&key_of(&d.label, wanted), &key) {
                return None;
            }
            let b = fit(bbox);
            proper_box(&b).then_some((i, b, score.min(1.0)))
        })
        .collect();
    let (zi, z, z_score) = seen
        .iter()
        .copied()
        .max_by(|a, b| {
            iou(&a.1, &c.det)
                .total_cmp(&iou(&b.1, &c.det))
                .then(a.2.total_cmp(&b.2))
                .then(b.0.cmp(&a.0))
        })
        .ok_or(NoTighten::NoAgree)?;
    // (a) Two looks agree ...
    if iou(&z, &c.det) < TIGHTEN_AGREE_IOU {
        return Err(NoTighten::NoAgree);
    }
    // (b) ... and not with the label.
    let lz = iou(&c.target, &z);
    if lz >= GOOD_IOU {
        return Err(NoTighten::LabelFine);
    }
    // (e) The closer look found the label's object as labelled: D and Z are another object.
    if seen.iter().any(|(_, b, _)| iou(&c.target, b) >= GOOD_IOU) {
        return Err(NoTighten::LabelFound);
    }
    // (f) The label spans a second object that no other box labels.
    let labelled_elsewhere = |b: &[f32; 4]| {
        f.boxes.iter().enumerate().any(|(i, x)| {
            i != at
                && (x.is_training() || x.is_ignore())
                && same_object(&key_of(&x.label, wanted), &key)
                && covers(&x.bbox, b)
        })
    };
    let second = seen.iter().any(|(i, b, _)| {
        *i != zi
            && iou(b, &z) < TIGHTEN_AGREE_IOU
            && inside_share(b, &z) < TIGHTEN_SPAN_INSIDE
            && area(b) <= area(&c.target)
            && inside_share(b, &c.target) >= TIGHTEN_SPAN_INSIDE
            && !labelled_elsewhere(b)
    });
    if second {
        return Err(NoTighten::SpansTwo);
    }
    // (c) A box worth proposing.
    if small(&z) {
        return Err(NoTighten::Small);
    }
    // (g) Not an object cut by its crop.
    if cut_by_crop(&z, look.place) {
        return Err(NoTighten::CropEdge);
    }
    // (d) Not the neighbour's box.
    let neighbour = f.boxes.iter().enumerate().any(|(i, b)| {
        i != at
            && (b.is_training() || b.is_ignore())
            && same_object(&key_of(&b.label, wanted), &key)
            && iou(&b.bbox, &z) > lz
    });
    if neighbour {
        return Err(NoTighten::Neighbour);
    }
    let s = Suggestion {
        target: Some(c.target),
        target_label: Some(c.target_label.clone()),
        bbox: Some(z),
        score: Some(z_score),
        ..suggestion(
            Kind::Tighten,
            ctx.run,
            format!(
                "{} (score {:.2}) and a closer look by a larger model (score {z_score:.2}) both \
                 put this {} here; the label overlaps that box at IoU {lz:.2}",
                match ctx.model {
                    None => "a model that never saw this camera-day".to_string(),
                    Some(m) => format!("{}, which never trained on this frame", m.name),
                },
                c.det_score,
                c.class
            ),
        )
    };
    let mut probe = f.clone();
    probe.refine = vec![s.clone()];
    if refine::live(&probe, Some(wanted)).is_empty() {
        return Err(NoTighten::Other);
    }
    Ok(s)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
