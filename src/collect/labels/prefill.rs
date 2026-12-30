//! The boxes a label file gets from a machine: the pre-fill from the sidecar ([`prefill()`]; boxes of
//! unwanted classes, [`wanted_class`], left out) and the merge of later proposals such as auto-labeler
//! boxes ([`merge_proposals`]). Also how a label is matched to the class list ([`map_class`],
//! [`is_hidden`]) and the list's fingerprint ([`classes_version`]). Pure.

use super::super::record::Record;
use super::{
    BoxState, DUP_IOU, LabelBox, LabelFile, MATCH_IOU, MAX_LABEL_LEN, Origin, Status, clamp_box,
    iou,
};

/// Short fingerprint of a class list (first 16 hex digits of the SHA-256 of the names joined
/// by `\n`): a label file reviewed with another list shows it.
pub fn classes_version(classes: &[String]) -> String {
    use sha2::Digest;
    let digest = sha2::Sha256::digest(classes.join("\n").as_bytes());
    digest.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

fn push_unique(out: &mut Vec<LabelBox>, b: LabelBox, dup_iou: f32) {
    let dup = out
        .iter()
        .any(|o| o.label == b.label && iou(&o.bbox, &b.bbox) >= dup_iou);
    if !dup {
        out.push(b);
    }
}

/// `b` with its label given the class list's spelling ([`map_class`]; the model's own label
/// kept in `model_label` unless only the case differs), or None when it is no wanted class of
/// the list ([`wanted_class`]).
fn on_class_list(mut b: LabelBox, classes: &[String], hidden: &[String]) -> Option<LabelBox> {
    let class = wanted_class(&b.label, classes, hidden)?;
    rename_to_class(&mut b, class);
    Some(b)
}

/// Give `b` the label `class` (the class list's spelling of its label, [`map_class`]), keeping
/// the old label in `model_label` (unless it holds one already, or only the case differs).
pub(crate) fn rename_to_class(b: &mut LabelBox, class: &str) {
    if class == b.label {
        return;
    }
    if b.model_label.is_none() && !class.eq_ignore_ascii_case(b.label.trim()) {
        b.model_label = Some(b.label.chars().take(MAX_LABEL_LEN).collect());
    }
    b.label = class.to_string();
}

/// The class of `classes` a detection `label` is (exact, case-insensitive, then the COCO / VOC
/// aliases): [`crate::model::coco::map_label`].
pub fn map_class<'a>(label: &str, classes: &'a [String]) -> Option<&'a str> {
    crate::model::coco::map_label(label, classes)
}

/// Whether `class` is one of `hidden` (`collect.hidden_classes`; case-insensitive).
pub fn is_hidden(class: &str, hidden: &[String]) -> bool {
    hidden.iter().any(|h| h.eq_ignore_ascii_case(class.trim()))
}

/// The class of `classes` a box `label` is ([`map_class`], against the whole list) unless that
/// class is one of `hidden`. None = an unwanted label: of no class of the list, or of a class the
/// reviewer does not want (`collect.hidden_classes`: hidden from Review, its pending boxes
/// rejected).
pub fn wanted_class<'a>(label: &str, classes: &'a [String], hidden: &[String]) -> Option<&'a str> {
    map_class(label, classes).filter(|c| !is_hidden(c, hidden))
}

/// The unreviewed label file a frame starts with: every box of the sidecar of a wanted class of
/// `classes` (the collector's class list without `hidden`, [`wanted_class`]) as a pending model
/// box, in this order: the reply's predictions (accepted unless rejected), the suppressed boxes
/// with their reason (rejected unless restored: a wrongly suppressed real object is a miss), the
/// below-threshold boxes and the frame-mode verifier's own finds (both rejected unless
/// accepted). Labels are mapped onto the list's spelling ([`map_class`]: a VOC-spelled model's
/// `pottedplant` is `potted plant`, the model's label kept in `model_label`); a box of no class
/// of the list or of a hidden class is left out (the sidecar keeps it). A box of the same
/// (mapped) label at IoU >= [`DUP_IOU`] of an earlier one is left out (a verifier find at >=
/// [`MATCH_IOU`]).
pub fn prefill(rec: &Record, classes: &[String], hidden: &[String]) -> LabelFile {
    let mut boxes = Vec::new();
    let mut push = |b: LabelBox, dup_iou: f32| {
        if let Some(b) = on_class_list(b, classes, hidden) {
            push_unique(&mut boxes, b, dup_iou);
        }
    };
    for d in &rec.predictions {
        push(LabelBox::proposal(d, Origin::Prediction, None), DUP_IOU);
    }
    for s in &rec.suppressed {
        let d = super::super::record::Det {
            label: s.label.clone(),
            score: s.score,
            bbox: s.bbox,
        };
        push(
            LabelBox::proposal(&d, Origin::Suppressed, Some(s.reason.clone())),
            DUP_IOU,
        );
    }
    for d in &rec.below_threshold {
        push(LabelBox::proposal(d, Origin::BelowThreshold, None), DUP_IOU);
    }
    if let Some(v) = &rec.verify {
        for d in &v.found {
            let reason = Some(format!("verifier {}", v.verifier));
            push(
                LabelBox::proposal(d, Origin::VerifyFound, reason),
                MATCH_IOU,
            );
        }
    }
    for b in &mut boxes {
        b.bbox = clamp_box(b.bbox, rec.width, rec.height);
    }
    LabelFile {
        boxes,
        ..LabelFile::default()
    }
}

/// What [`merge_proposals`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MergeReport {
    /// Proposals added as pending boxes.
    pub added: usize,
    /// Proposals already covered by a box.
    pub dropped: usize,
    /// The file went back to `unreviewed`.
    pub reopened: bool,
}

/// The box of `boxes` of highest IoU with `bbox`, at or above [`MATCH_IOU`], whatever its label and state
/// (the last one of equals): the box [`merge_proposals`] holds a proposal against.
pub(crate) fn best_match<'a>(
    boxes: impl Iterator<Item = &'a LabelBox>,
    bbox: &[f32; 4],
) -> Option<&'a LabelBox> {
    boxes
        .map(|b| (iou(&b.bbox, bbox), b))
        .filter(|(v, _)| *v >= MATCH_IOU)
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, b)| b)
}

/// Merge boxes proposed after the pre-fill (the auto-labeler's `source: auto` boxes, a newer
/// model's detections) into `f`. Rule, per proposal, against the existing box of highest IoU
/// at or above [`MATCH_IOU`] (any label, [`best_match`]):
///
/// - no such box: the proposal is added as `pending`;
/// - same label: dropped; the existing box and any decision on it win (a rejected box stays
///   rejected, a pending one keeps its state);
/// - another label on a decided box (accepted, added or rejected): added as `pending`, a
///   disagreement for the reviewer; on a pending box: dropped.
///
/// A reviewed (or skipped) file that gains a box goes back to `unreviewed`, keeping its other
/// decisions, and a gained box ends [`LabelFile::overlaps_checked`] (a stored suggestion stays: its
/// boxes are still there). Proposals are stored with state `pending` whatever they carry.
pub fn merge_proposals(f: &mut LabelFile, proposals: Vec<LabelBox>) -> MergeReport {
    let mut r = MergeReport::default();
    let existing = f.boxes.len();
    for mut p in proposals {
        p.state = BoxState::Pending;
        let add = match best_match(f.boxes.iter().take(existing), &p.bbox) {
            None => true,
            Some(b) if b.label == p.label => false,
            Some(b) => b.state != BoxState::Pending,
        };
        let dup_of_added = f
            .boxes
            .iter()
            .skip(existing)
            .any(|b| b.label == p.label && iou(&b.bbox, &p.bbox) >= MATCH_IOU);
        if add && !dup_of_added {
            f.boxes.push(p);
            r.added += 1;
        } else {
            r.dropped += 1;
        }
    }
    if r.added > 0 {
        f.overlaps_checked = false;
    }
    if r.added > 0 && f.status != Status::Unreviewed {
        f.status = Status::Unreviewed;
        r.reopened = true;
    }
    r
}
