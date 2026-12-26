//! The service's half of auto-labelling (pure): the proposals `scripts/autolabel.py` returns
//! ([`FrameProposals`]), the triage rule ([`triage`]), proposals to pending `source: auto` label
//! boxes ([`to_boxes`], labels mapped onto the class list's spelling by [`map_label`]) and their
//! merge into a label file ([`apply`]: evidence on boxes it confirms, class suggestions on
//! pending boxes it labels otherwise, then [`merge_proposals`]); and for runs with a model
//! ([`model_boxes`], [`model_triage`]: `review`, or `accept` at a pre-accept score), the
//! disagreement of its detections with the reviewed labels ([`disagreement`]); and for a
//! `missing_only` run, the objects a reviewed frame has no box for ([`apply_missing`], which
//! bypasses [`apply`] and [`merge_proposals`] on purpose). A labelers run writes through
//! [`apply_labelers`]: what a frame takes depends on its status when the file is written, a
//! reviewed frame only takes the confident new objects past its gate ([`gate_drop`]), and every
//! frame takes the labelers' votes on boxes they found again ([`vote`]). A run with a model votes
//! the same way ([`apply_relabel`]); a `missing_only` run does not. On a frame no reviewer has
//! decided, [`tier`] sorts a labelers run's new boxes into dismissed, likely and the rest, then
//! [`apply_spots`] applies what the reviewer taught about fixed places of the camera
//! ([`labels::spots`]): rejected spots hide boxes, parked spots accept them.

use super::{Category, MISSING_THRESHOLD};
use crate::collect::labels::repeats::same_object;
use crate::collect::labels::spots::{CameraMemory, PARKED_REASON};
use crate::collect::labels::stacks::STACK_IOU;
use crate::collect::labels::{
    self, AutoInfo, BoxState, LabelBox, LabelFile, MATCH_IOU, MergeReport, ParkedMark, Source,
    Status, Triage, VlmCheck, iou, merge_proposals,
};
// What the tests take through `use super::*` since the cover rule moved to the labels module.
use super::night::MDV6_KEY;
#[cfg(test)]
use crate::collect::labels::{inside_share, stacks::DUPLICATE_REASON};
pub use crate::model::coco::map_label;
use crate::model::coco::same_class;
use crate::resources::catalog::SAM3_KEY;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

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

/// The VLM check of a box, as the script reports it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct VlmOut {
    #[serde(default)]
    pub model: String,
    pub answer: String,
    pub expected: String,
    pub ok: bool,
}

/// One fused box of the script.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Proposal {
    pub label: String,
    pub bbox: [f32; 4],
    pub score: f32,
    /// Best score per labeler (`gdino` or `sam3`, `rfdetr`).
    #[serde(default)]
    pub sources: BTreeMap<String, f32>,
    #[serde(default)]
    pub agree: bool,
    #[serde(default)]
    pub vlm: Option<VlmOut>,
    #[serde(default)]
    pub species_scores: BTreeMap<String, f32>,
    /// A MegaDetector `animal` box SigLIP 2 could not name (its top species below 0.5): the label is
    /// that best guess ("animal?" in its reasons, always reviewed).
    #[serde(default)]
    pub animal_guess: bool,
    /// The views of a night frame that found it (`original`, `enhanced`; empty: one view only,
    /// [`super::night`]).
    #[serde(default)]
    pub views: Vec<String>,
    /// Its score came from the enhanced copy (it beat the original's for the same object).
    #[serde(default)]
    pub enhanced_raised: bool,
}

/// The reason of a box only the enhanced night copy found ([`Proposal::views`]). Stored in the box's
/// `why`, which a review keeps, so the verdicts on such boxes can be counted later.
pub const ENHANCED_ONLY_WHY: &str = "found on the enhanced night copy only: always reviewed";
/// The reason of a box whose score came from the enhanced night copy ([`Proposal::enhanced_raised`]).
pub const ENHANCED_RAISED_WHY: &str =
    "its score came from the enhanced night copy: always reviewed";

/// Whether a proposal's `views` are the enhanced copy alone.
fn enhanced_only(views: &[String]) -> bool {
    !views.is_empty() && views.iter().all(|v| v == "enhanced")
}

/// Whether a stored box got its place or score from the enhanced copy (its reasons say so): never
/// dismissed for its score, never accepted at a parked spot.
pub fn enhanced_evidence(b: &LabelBox) -> bool {
    b.auto
        .why
        .iter()
        .any(|w| w == ENHANCED_ONLY_WHY || w == ENHANCED_RAISED_WHY)
}

/// What MegaDetector did on one frame (`md_merge`'s counts).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
pub struct MdCounts {
    #[serde(default)]
    pub votes: usize,
    #[serde(default)]
    pub added: usize,
    #[serde(default)]
    pub dropped: usize,
    #[serde(default)]
    pub guesses: usize,
}

/// One output line of the script.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct FrameProposals {
    pub frame: String,
    #[serde(default)]
    pub boxes: Vec<Proposal>,
    /// Whether the labelers also looked at an enhanced copy ([`super::night`]); written on every
    /// line by the script since that option, None on a line of an older script.
    #[serde(default)]
    pub enhanced: Option<bool>,
    /// Per labeler, boxes only the enhanced copy found.
    #[serde(default)]
    pub enhanced_boxes: BTreeMap<String, usize>,
    /// MegaDetector ran on this frame.
    #[serde(default)]
    pub mdv6: Option<MdCounts>,
}

/// Whether only MegaDetector found `sources` (a proposal's, a box's `labelers`): such a box never
/// triages `accept`, is never dismissed for its score and never accepted at a parked spot
/// ([`super::night`]).
pub fn mdv6_only<V>(sources: &BTreeMap<String, V>) -> bool {
    sources.contains_key(MDV6_KEY) && sources.len() == 1
}

/// The triage of a proposal on a `scene` frame: `accept` only when both labelers agree, the
/// fused score is at least `accept_score`, it is not a person or an animal at night (`night` /
/// `ir`), the VLM did not object, SigLIP ranks the box's own species first, SAM 3 did not find
/// it, MegaDetector is not its only finder and the enhanced night copy neither found it alone nor
/// gave it its score ([`ACCEPT_SCORE`] was tuned on MM-Grounding-DINO + RF-DETR on original frames,
/// and a bulk accept reaches the exports); else `review` with the reasons. A MegaDetector vote on a
/// box never moves it toward `accept`: it is not one of the two labelers `agree` is about.
pub fn triage(p: &Proposal, scene: &str, accept_score: f32) -> (Triage, Vec<String>) {
    let mut why = Vec::new();
    if mdv6_only(&p.sources) {
        why.push("found by MegaDetector only: always reviewed".to_string());
    } else if !p.agree {
        let who: Vec<&str> = p
            .sources
            .keys()
            .map(String::as_str)
            .filter(|k| *k != MDV6_KEY)
            .collect();
        why.push(format!(
            "found by {} only",
            if who.is_empty() {
                "one labeler".to_string()
            } else {
                who.join(", ")
            }
        ));
    }
    if p.score < accept_score {
        why.push(format!("score {:.2} below {accept_score:.2}", p.score));
    }
    if p.sources.contains_key(SAM3_KEY) {
        why.push("found by SAM 3: always reviewed".to_string());
    }
    if enhanced_only(&p.views) {
        why.push(ENHANCED_ONLY_WHY.to_string());
    } else if p.enhanced_raised {
        why.push(ENHANCED_RAISED_WHY.to_string());
    }
    if p.animal_guess {
        why.push(match p.species_scores.get(&p.label) {
            Some(s) => format!(
                "animal? MegaDetector found an animal; SigLIP's best guess is {} ({s:.2})",
                p.label
            ),
            None => format!(
                "animal? MegaDetector found an animal; {} is this run's only animal class, \
                 nothing ranked the species",
                p.label
            ),
        });
    }
    if let Some(n) = night_review(&p.label, scene) {
        why.push(n.to_string());
    }
    if let Some(v) = &p.vlm
        && !v.ok
    {
        why.push(vlm_objection(p, v));
    }
    if let Some((top, s)) = siglip_objection(&p.label, &p.species_scores) {
        why.push(format!("SigLIP ranks {top} first ({s:.2})"));
    }
    if why.is_empty() {
        (Triage::Accept, why)
    } else {
        (Triage::Review, why)
    }
}

/// A VLM "no" as a reason. `expected: "yes"` marks the yes/no question; label files of older runs
/// hold the seven-way answer (`plant`, expected `person`), which the Review tab still shows.
fn vlm_objection(p: &Proposal, v: &VlmOut) -> String {
    let who = if v.model.is_empty() {
        "the VLM"
    } else {
        &v.model
    };
    if v.expected == "yes" {
        return format!("{who} sees no {}", p.label);
    }
    let answer = if v.answer.is_empty() {
        "nothing"
    } else {
        &v.answer
    };
    format!("{who} says {answer} (expected {})", v.expected)
}

/// The species SigLIP ranks first when that is not `label`: an objection to the box's class.
fn siglip_objection<'a>(
    label: &str,
    scores: &'a BTreeMap<String, f32>,
) -> Option<(&'a String, &'a f32)> {
    scores
        .iter()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .filter(|(k, _)| !k.eq_ignore_ascii_case(label))
}

/// Why a `label` box on a `scene` frame is always reviewed: a person or an animal at night
/// (`night` / `ir`). The labelers' [`triage`] and a model's [`model_triage`] share the rule.
pub fn night_review(label: &str, scene: &str) -> Option<&'static str> {
    if !crate::image_stats::Scene::parse(scene).is_some_and(crate::image_stats::Scene::is_night) {
        return None;
    }
    match Category::of(label) {
        Category::Person => Some("a person at night: always reviewed"),
        Category::Animal => Some("an animal at night: always reviewed"),
        _ => None,
    }
}

fn round(v: f32, scale: f32) -> f32 {
    (v * scale).round() / scale
}

/// [`to_boxes`] with what it left out and renamed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Boxes {
    pub boxes: Vec<LabelBox>,
    /// Proposals whose label is no class of the run, also after [`map_label`].
    pub other_class: usize,
    /// Labels given the class list's spelling: model label -> class (`motorbike` ->
    /// `motorcycle`); a case-only change is not listed.
    pub renamed: BTreeMap<String, String>,
}

/// The pending `source: auto` boxes of `proposals` for a `w` x `h` frame of `scene`. Each label
/// is mapped onto `classes` ([`map_label`]; the original kept in `model_label` when it is not
/// just another case): labels outside `classes` and boxes smaller than [`labels::MIN_BOX_PX`]
/// after clamping are left out; coordinates rounded to 0.1 px, scores to 4 decimals.
pub fn to_boxes(
    proposals: &[Proposal],
    classes: &[String],
    scene: &str,
    w: u32,
    h: u32,
    accept_score: f32,
) -> Vec<LabelBox> {
    to_boxes_counted(proposals, classes, scene, w, h, accept_score).boxes
}

/// [`to_boxes`], counting the proposals of other classes and the renamed labels.
pub fn to_boxes_counted(
    proposals: &[Proposal],
    classes: &[String],
    scene: &str,
    w: u32,
    h: u32,
    accept_score: f32,
) -> Boxes {
    let mut out = Boxes::default();
    for p in proposals {
        if !(p.bbox.iter().all(|v| v.is_finite()) && p.score.is_finite()) {
            continue;
        }
        let Some(class) = map_label(&p.label, classes) else {
            out.other_class += 1;
            continue;
        };
        let model_label = (!class.eq_ignore_ascii_case(p.label.trim())).then(|| {
            p.label
                .chars()
                .take(labels::MAX_LABEL_LEN)
                .collect::<String>()
        });
        let mapped;
        let p = if class == p.label {
            p
        } else {
            mapped = Proposal {
                label: class.to_string(),
                ..p.clone()
            };
            &mapped
        };
        if let Some(b) = proposal_box(p, scene, w, h, accept_score) {
            if let Some(m) = &model_label {
                out.renamed.insert(m.clone(), class.to_string());
            }
            out.boxes.push(LabelBox { model_label, ..b });
        }
    }
    out
}

/// The box of one proposal whose label is a class of the run (None: too small).
fn proposal_box(p: &Proposal, scene: &str, w: u32, h: u32, accept_score: f32) -> Option<LabelBox> {
    let b = labels::clamp_box(p.bbox, w, h).map(|v| round(v, 10.0));
    if b[2] - b[0] < labels::MIN_BOX_PX || b[3] - b[1] < labels::MIN_BOX_PX {
        return None;
    }
    let (t, why) = triage(p, scene, accept_score);
    let labelers: BTreeMap<String, f32> = p
        .sources
        .iter()
        .filter(|(_, s)| s.is_finite())
        .map(|(k, s)| (k.clone(), round(s.clamp(0.0, 1.0), 1e4)))
        .collect();
    Some(LabelBox {
        label: p.label.clone(),
        bbox: b,
        source: Source::Auto,
        score: Some(round(p.score.clamp(0.0, 1.0), 1e4)),
        state: BoxState::Pending,
        origin: None,
        reason: Some(format!(
            "auto: {}",
            labelers.keys().cloned().collect::<Vec<_>>().join(" + ")
        )),
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: AutoInfo {
            agree: Some(p.agree),
            triage: Some(t),
            why,
            labelers,
            vlm: p.vlm.as_ref().map(|v| VlmCheck {
                model: v.model.chars().take(labels::MAX_LABEL_LEN).collect(),
                answer: v.answer.chars().take(labels::MAX_LABEL_LEN).collect(),
                expected: v.expected.chars().take(labels::MAX_LABEL_LEN).collect(),
                ok: v.ok,
            }),
            species_scores: p
                .species_scores
                .iter()
                .filter(|(_, s)| s.is_finite())
                .map(|(k, s)| (k.clone(), round(s.clamp(0.0, 1.0), 1e4)))
                .collect(),
            auto_label: None,
            auto_score: None,
            likely: false,
            audit: false,
            spot_rejections: None,
            parked: None,
        },
    })
}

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

/// One detection of a trained model.
#[derive(Debug, Clone, PartialEq)]
pub struct Det {
    pub label: String,
    pub score: f32,
    pub bbox: [f32; 4],
}

/// How a model's detections disagree with a reviewed label file, over the run's `classes` only:
/// each detection is mapped onto `classes` ([`map_label`]); one of them matching no training box
/// (accepted or added, any class) at IoU >= [`MATCH_IOU`] is new, one whose best match has
/// another label is a class change, a training box of one of them no detection matches is
/// missed. Detections and training boxes of other classes are no disagreement: a run for a few
/// classes does not flag what it did not look for. None when the file is not reviewed (there is
/// nothing to disagree with) or everything matches.
pub fn disagreement(
    previous: &LabelFile,
    dets: &[Det],
    model: &str,
    classes: &[String],
) -> Option<String> {
    if previous.status != Status::Reviewed {
        return None;
    }
    let in_run = |l: &str| classes.iter().any(|c| c.eq_ignore_ascii_case(l));
    let train: Vec<&LabelBox> = previous.training().collect();
    let dets: Vec<(&str, &Det)> = dets
        .iter()
        .filter_map(|d| map_label(&d.label, classes).map(|c| (c, d)))
        .collect();
    let (mut new, mut changed) = (0usize, 0usize);
    for (label, d) in &dets {
        let best = train
            .iter()
            .map(|b| (iou(&b.bbox, &d.bbox), *b))
            .filter(|(v, _)| *v >= MATCH_IOU)
            .max_by(|a, b| a.0.total_cmp(&b.0));
        match best {
            None => new += 1,
            Some((_, b)) if !same_class(&b.label, label) => changed += 1,
            Some(_) => {}
        }
    }
    let missed = train
        .iter()
        .filter(|b| in_run(&b.label))
        .filter(|b| !dets.iter().any(|(_, d)| iou(&b.bbox, &d.bbox) >= MATCH_IOU))
        .count();
    if new + changed + missed == 0 {
        return None;
    }
    let mut parts = Vec::new();
    if new > 0 {
        parts.push(format!("{new} new box{}", if new == 1 { "" } else { "es" }));
    }
    if missed > 0 {
        parts.push(format!("{missed} missed"));
    }
    if changed > 0 {
        parts.push(format!(
            "{changed} class change{}",
            if changed == 1 { "" } else { "s" }
        ));
    }
    Some(format!("re-label by {model}: {}", parts.join(", ")))
}

/// A run with a model ([`model_boxes`]).
#[derive(Debug, Clone, Copy)]
pub struct ModelRun<'a> {
    /// The model's name (the boxes' labeler, the reasons).
    pub model: &'a str,
    /// The run's classes.
    pub classes: &'a [String],
    /// The frame's scene (`day` | `night` | `ir`).
    pub scene: &'a str,
    /// Pre-accept: boxes at or above this score are triaged `accept` (None: every box `review`).
    pub accept_score: Option<f32>,
}

/// The triage of a model's `label` box at `score`: `review` ("re-label by <model>") unless the
/// run pre-accepts at `accept_score` and the score reaches it ("model <name> at 0.87 >= 0.80");
/// a person or an animal at night is always reviewed ([`night_review`], as for the labelers).
pub fn model_triage(label: &str, score: f32, run: &ModelRun<'_>) -> (Triage, Vec<String>) {
    let base = format!("re-label by {}", run.model);
    let Some(min) = run.accept_score else {
        return (Triage::Review, vec![base]);
    };
    if let Some(n) = night_review(label, run.scene) {
        return (Triage::Review, vec![base, n.to_string()]);
    }
    if score >= min {
        (
            Triage::Accept,
            vec![format!("model {} at {score:.2} >= {min:.2}", run.model)],
        )
    } else {
        (
            Triage::Review,
            vec![base, format!("score {score:.2} below {min:.2}")],
        )
    }
}

/// The pending auto boxes of a model's detections on a `w` x `h` frame: labels mapped onto the
/// run's classes ([`to_boxes_counted`]), triaged by [`model_triage`] (a model is checked against
/// the reviewer, unless the run pre-accepts its sure boxes).
pub fn model_boxes(dets: &[Det], run: &ModelRun<'_>, w: u32, h: u32) -> Boxes {
    let props: Vec<Proposal> = dets
        .iter()
        .map(|d| Proposal {
            label: d.label.clone(),
            bbox: d.bbox,
            score: d.score,
            sources: [(run.model.to_string(), d.score)].into(),
            agree: false,
            vlm: None,
            species_scores: BTreeMap::new(),
            animal_guess: false,
            views: Vec::new(),
            enhanced_raised: false,
        })
        .collect();
    let mut out = to_boxes_counted(&props, run.classes, run.scene, w, h, ACCEPT_SCORE);
    for b in &mut out.boxes {
        let (t, why) = model_triage(&b.label, b.score.unwrap_or(0.0), run);
        b.auto.agree = None;
        b.auto.triage = Some(t);
        b.auto.why = why;
        b.reason = Some(format!("model {}", run.model));
    }
    out
}

/// What [`apply_relabel`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RelabelReport {
    pub apply: ApplyReport,
    /// Existing boxes that gained the model as a labeler ([`vote`]). A vote changes nothing a
    /// reviewer has to look at, so it queues no frame.
    pub votes: usize,
    /// Detections left out because the frame is closed ([`LabelersPath::Closed`]).
    pub closed: usize,
    /// The note of a frame that went back to `unreviewed` ([`disagreement`]).
    pub disagreement: Option<String>,
}

/// Apply a model's detections to a frame's label file: the disagreement note (reviewed files
/// only; the file goes back to `unreviewed`), `boxes` (its [`model_boxes`]) merged by [`apply`],
/// and the model's votes on the boxes it found again ([`vote`]), so its name survives a proposal
/// the merge drops. The votes come after [`apply`], as on [`apply_labelers`]' unreviewed path: a
/// vote on a box without evidence would stop it taking the proposal's. A skipped or confirmed-empty
/// frame ([`LabelersPath::Closed`]) takes the votes and nothing else, as on [`apply_labelers`]: a
/// box there would send it back to `unreviewed`, out of the exports, and lose its hard negative.
pub fn apply_relabel(
    f: &mut LabelFile,
    dets: &[Det],
    boxes: Vec<LabelBox>,
    model: &str,
    classes: &[String],
) -> RelabelReport {
    apply_relabel_at(f, dets, boxes, model, classes, None)
}

/// [`apply_relabel`] knowing the size floor on this frame (`floor`; None = not known), as
/// [`apply_labelers_at`].
pub fn apply_relabel_at(
    f: &mut LabelFile,
    dets: &[Det],
    boxes: Vec<LabelBox>,
    model: &str,
    classes: &[String],
    floor: Option<FloorAt>,
) -> RelabelReport {
    if labelers_path(f) == LabelersPath::Closed {
        let votes = vote(f, &boxes, f.boxes.len());
        return RelabelReport {
            votes,
            closed: boxes.len(),
            ..RelabelReport::default()
        };
    }
    let why = disagreement(f, dets, model, classes);
    undismiss_found(f, &boxes, floor);
    let existing = f.boxes.len();
    let merged = apply(f, boxes.clone());
    let votes = vote(f, &boxes, existing);
    if let Some(w) = &why {
        f.status = Status::Unreviewed;
        f.disagreement = Some(w.clone());
    }
    RelabelReport {
        apply: merged,
        votes,
        closed: 0,
        disagreement: why,
    }
}

/// Whether a `missing_only` run may look at `f`: a reviewed frame, or an unreviewed one that a
/// re-label sent back (`disagreement`, so a second model can add to the first one's proposals). A
/// frame confirmed empty is left out: accepting a box there would fail [`labels::normalize()`].
pub fn missing_scope(f: &LabelFile) -> bool {
    !f.empty_confirmed
        && (f.status == Status::Reviewed
            || (f.status == Status::Unreviewed && f.disagreement.is_some()))
}

/// Whether a `missing_only` run with [`super::AutolabelRequest::missing_unreviewed`] labels `f` as
/// a labeler ([`apply_relabel_at`], with no marker): a frame without a label file, or one nobody
/// reviewed, skipped, confirmed empty or sent back ([`missing_scope`] takes those sent back).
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
/// [`MISSING_IOU`], or at least [`MISSING_INSIDE`] of `p` inside `b`), the one definition the
/// dataset check shares.
fn covers(b: &LabelBox, p: &LabelBox) -> bool {
    labels::covers(&b.bbox, &p.bbox)
}

/// A rejected box no reviewer judged ([`labels::unjudged_reject`], the one definition the dataset
/// check shares): a low-score bulk reject, a dismissal, or a model hint the page's save default
/// rejected.
fn unjudged_reject(b: &LabelBox) -> bool {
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

/// Propose the objects `f` has no box for: `boxes` are `model`'s [`model_boxes`], taken highest
/// score first. Does nothing outside [`missing_scope`]. Per box, against the boxes of the same
/// object ([`same_object`], so a car on a labelled truck is no new object):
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

/// Record the labelers of `proposals` on the box each one found again, among the first `existing`
/// boxes of `f`: its best match of the same object ([`same_object`]) at IoU >= [`STACK_IOU`], any
/// state. Only keys are added to `labelers`, a stored score stays, and nothing else of the box
/// changes. A pending box without evidence gets no vote: having none is what lets [`apply`] annotate
/// it and [`labels::auto_accept_eligible`] pass it, so a vote would change how it is triaged. Stops
/// at [`labels::MAX_LABELERS`] and skips a name over [`labels::MAX_LABEL_LEN`] (a model's file name
/// can be), past either of which a save fails. Returns the boxes that gained a labeler.
fn vote(f: &mut LabelFile, proposals: &[LabelBox], existing: usize) -> usize {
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

/// How much a reviewer should trust a new box of a labelers run ([`tier`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// Too unlikely to show: rejected with [`labels::bulk::DISMISSED_REASON`], recoverable on the
    /// Review tab.
    Dismissed,
    /// Would be dismissed, but [`audit_sample`] keeps it visible to check the filter.
    Audit,
    /// Shown first ([`AutoInfo::likely`]).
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
fn undismiss_found(f: &mut LabelFile, proposals: &[LabelBox], floor: Option<FloorAt>) {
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
