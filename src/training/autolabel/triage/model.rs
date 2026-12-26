//! The detections of a run with a model: the boxes made of them ([`model_boxes`], triaged by
//! [`model_triage`]), their disagreement with reviewed labels ([`disagreement`]) and what they
//! change in a label file ([`apply_relabel`]).

use super::merge::{ApplyReport, FloorAt, apply, undismiss_found, vote};
use super::propose::{Boxes, Proposal, night_review, to_boxes_counted};
use super::{ACCEPT_SCORE, LabelersPath, labelers_path, map_label};
use crate::collect::labels::{
    BoxState, LabelBox, LabelFile, MATCH_IOU, REST_REASON, RejectReason, Status, Triage,
    best_match, bulk, iou, unjudged_reject,
};
use crate::model::coco::same_class;
use std::collections::BTreeMap;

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
/// missed. A detection on a box of its label that a person rejected is neither new nor a class change:
/// [`apply`] drops its proposal, so there would be nothing to look at ([`on_persons_reject`]). It still
/// counts as a match of a training box there. Detections and training boxes of other classes are no
/// disagreement: a run for a few classes does not flag what it did not look for. None when the file is
/// not reviewed (there is nothing to disagree with) or everything matches.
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
        if on_persons_reject(previous, label, &d.bbox) {
            continue;
        }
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

/// Whether the merge holds a `label` proposal at `bbox` against a box of that label that a person
/// rejected ([`best_match`], as [`merge_proposals`](crate::collect::labels::merge_proposals) does), and
/// so drops it. A person's: [`LabelBox::has_human_decision`], which also says yes to these, and no person
/// said of them that there is no such object:
///
/// - a box a person drew, moved or relabelled that then went with its class
///   ([`bulk::OTHER_CLASS_REASON`]) or as a duplicate;
/// - a reject nobody judged ([`unjudged_reject`]), such as a model hint the save default rejected. A hint
///   a person rejected by itself without a reason is stored the same, so it counts as one too. One rejected
///   with "Reject the rest" is not: [`REST_REASON`] says that a person pressed it.
fn on_persons_reject(f: &LabelFile, label: &str, bbox: &[f32; 4]) -> bool {
    best_match(f.boxes.iter(), bbox).is_some_and(|b| {
        b.state == BoxState::Rejected
            && b.label == label
            && b.has_human_decision()
            && b.reason.as_deref() != Some(bulk::OTHER_CLASS_REASON)
            && b.reject_reason != Some(RejectReason::Duplicate)
            && (b.reason.as_deref() == Some(REST_REASON) || !unjudged_reject(b))
    })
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
/// the merge drops. The votes come after [`apply`], as on
/// [`apply_labelers`](super::apply_labelers)' unreviewed path: a vote on a box without evidence
/// would stop it taking the proposal's. A skipped or confirmed-empty frame
/// ([`LabelersPath::Closed`]) takes the votes and nothing else, as on
/// [`apply_labelers`](super::apply_labelers): a box there would send it back to `unreviewed`, out
/// of the exports, and lose its hard negative.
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
/// [`apply_labelers_at`](super::apply_labelers_at).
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
    // Before the dismissed boxes it found again go: a find on one is new, also beside a person's reject.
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
