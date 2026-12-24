//! What a save makes of a label file a client sends ([`normalize()`]: clamping, pending boxes resolved,
//! class check, bounds of every field), what becomes of a box left pending ([`resolve_pending`],
//! [`needs_decision`]), and whether the auto-labeler's triage alone settles a frame
//! ([`auto_accept_eligible`]). Pure.

use super::{
    AutoInfo, BoxState, LABELS_VERSION, LabelBox, LabelFile, MAX_AUTO_RUN_CLASSES,
    MAX_AUTO_RUN_LEN, MAX_BOXES, MAX_DISAGREEMENT_LEN, MAX_LABEL_LEN, MAX_LABELERS, MIN_BOX_PX,
    Origin, REST_REASON, RejectReason, ReviewPick, Source, Status, Triage, clamp_box,
    classes_version,
};
use super::{bulk, overlaps, refine, spots};
use crate::model::coco::same_class;
use anyhow::{Context, Result, bail};

/// What a pending box becomes when its frame is saved as reviewed: a human box is added; a
/// prediction or an auto-labeler box is accepted (the reviewer rejects false boxes rather than
/// confirming each true one); a suppressed, below-threshold or verifier-found box is accepted
/// when the auto-labelers confirmed it (`triage: accept`, no class suggestion), else rejected
/// (it was not reported, so restoring it is an explicit decision). The Review tab mirrors
/// this rule.
pub fn resolve_pending(b: &LabelBox) -> BoxState {
    match (b.state, b.source, b.origin) {
        (BoxState::Pending, Source::Human, _) => BoxState::Added,
        (BoxState::Pending, Source::Auto, _) => BoxState::Accepted,
        (BoxState::Pending, Source::Model, Some(Origin::Prediction)) => BoxState::Accepted,
        (BoxState::Pending, Source::Model, _) if auto_accepted(b) => BoxState::Accepted,
        (BoxState::Pending, Source::Model, _) => BoxState::Rejected,
        (s, _, _) => s,
    }
}

/// A pending box a save must not settle: the auto-labelers flagged it (`triage: review`, or they
/// name another class) and [`resolve_pending`] would make it a label. A hint it would reject is no
/// label, so it needs no decision. Twin of the page's `mustDecide`.
pub fn needs_decision(b: &LabelBox) -> bool {
    b.state == BoxState::Pending
        && resolve_pending(b) == BoxState::Accepted
        && b.source != Source::Human
        && (b.auto.triage == Some(Triage::Review)
            || b.auto.auto_label.as_ref().is_some_and(|l| *l != b.label))
}

/// The auto-labelers accept the box as labelled (`triage: accept`, no class suggestion).
fn auto_accepted(b: &LabelBox) -> bool {
    b.auto.triage == Some(Triage::Accept) && b.auto.auto_label.is_none()
}

/// Whether saving `f` as reviewed without looking would only confirm what the auto-labelers
/// already settled: an unreviewed frame, not confirmed empty, without a re-label
/// disagreement, with at least one pending box triaged `accept` (no class suggestion) and every
/// other pending box a model hint the labelers did not confirm (suppressed, below threshold or
/// verifier-found, no auto evidence: rejected on save). Decided boxes do not matter, but a
/// dismissed box ([`LabelBox::is_dismissed`]) keeps the frame out: a saved frame claims it is
/// complete, and 5% of those boxes were real on public sets, so a real object nobody looked at
/// would train as background. Used by the queue's `auto=accept` filter and the bulk accept.
pub fn auto_accept_eligible(f: &LabelFile) -> bool {
    if f.status != Status::Unreviewed
        || f.empty_confirmed
        || f.disagreement.is_some()
        || f.boxes.iter().any(LabelBox::is_dismissed)
    {
        return false;
    }
    let mut any = false;
    for b in f.boxes.iter().filter(|b| b.state == BoxState::Pending) {
        if auto_accepted(b) {
            any = true;
        } else if !(b.source == Source::Model
            && b.origin != Some(Origin::Prediction)
            && b.auto.is_empty())
        {
            return false;
        }
    }
    any
}

fn under_min(b: &[f32; 4]) -> bool {
    b[2] - b[0] < MIN_BOX_PX || b[3] - b[1] < MIN_BOX_PX
}

/// Whether a save of a `w` x `h` frame leaves `b` out: under [`MIN_BOX_PX`] inside it, and no person
/// drew it, moved it or gave it another class. A class name only brought to the class list's spelling
/// (the pre-fill's `motorbike` to `motorcycle`) is no person's, and neither is a decision on a box as
/// proposed.
pub(super) fn is_model_sliver(b: &LabelBox, w: u32, h: u32) -> bool {
    let bbox = clamp_box(b.bbox, w, h);
    let moved = b.orig_bbox.is_some_and(|o| clamp_box(o, w, h) != bbox);
    let relabelled = b
        .model_label
        .as_deref()
        .map(str::trim)
        .is_some_and(|m| !m.is_empty() && !same_class(m, &b.label));
    under_min(&bbox) && b.source != Source::Human && !moved && !relabelled
}

pub(super) fn label_ok(l: &str) -> bool {
    !l.trim().is_empty() && l.chars().count() <= MAX_LABEL_LEN && !l.chars().any(char::is_control)
}

/// Check and complete a label file a client sends for a `w` x `h` frame, at time `now`
/// (RFC 3339):
///
/// - at most [`MAX_BOXES`] boxes; finite coordinates, ordered and clamped to the frame, both
///   sides at least [`MIN_BOX_PX`]: a smaller box a person drew, moved or relabelled is refused, any
///   other (a sliver a model left at the picture's edge) is left out, whatever its state, since
///   nobody can see it to decide it; labels of 1 to [`MAX_LABEL_LEN`] characters; scores in 0..=1;
/// - a human box is `added` (a rejected one is dropped: it is simply deleted);
/// - `reviewed`: pending boxes resolved ([`resolve_pending`]), every training label must be in
///   `classes`, and a frame confirmed empty must have none; `reviewed_at` = `now`;
/// - `skipped`: `reviewed_at` = `now`; `unreviewed`: no `reviewed_at`;
/// - `reject_reason` kept on rejected boxes only, `difficult` on the others;
/// - a dismissal ([`bulk::is_dismissal`], the size floor's too) cleared unless the box is rejected
///   with no reason of a reviewer's; [`spots::PARKED_REASON`] and its mark cleared unless the box is
///   accepted;
/// - `orig_bbox` checked and clamped like `bbox`, dropped when equal to it; `model_label` dropped
///   when blank or equal to the label, else bounded like a label; `auto_run` kept (bounded), `overlaps_checked`, `overlap_suggestions` (bounded, [`overlaps::check`]) and
///   `refine` (bounded, [`refine::check`]) kept, `bulk_accepted` and `checked_before_reopen`
///   cleared;
/// - a `review_pick` this build does not know ([`ReviewPick::Other`]) kept, checked like an
///   unknown reject reason;
/// - `version` and `classes_version` set.
pub fn normalize(
    mut f: LabelFile,
    classes: &[String],
    w: u32,
    h: u32,
    now: &str,
) -> Result<LabelFile> {
    if f.version > LABELS_VERSION {
        bail!(
            "label file version {} is newer than this build understands ({LABELS_VERSION}); \
             update Blue Onyx Prism",
            f.version
        );
    }
    if f.boxes.len() > MAX_BOXES {
        bail!("{} boxes; at most {MAX_BOXES} per frame", f.boxes.len());
    }
    if let Some(ReviewPick::Other(p)) = &f.review_pick
        && (p.is_empty() || p.chars().count() > MAX_LABEL_LEN || p.chars().any(char::is_control))
    {
        bail!(
            "the review pick is empty, longer than {MAX_LABEL_LEN} characters or holds control characters"
        );
    }
    let mut boxes = Vec::with_capacity(f.boxes.len());
    for (i, mut b) in std::mem::take(&mut f.boxes).into_iter().enumerate() {
        let n = i + 1;
        if !b.bbox.iter().all(|v| v.is_finite()) {
            bail!("box {n}: the coordinates are not finite numbers");
        }
        if !label_ok(&b.label) {
            bail!(
                "box {n}: '{}' is not a valid label (1 to {MAX_LABEL_LEN} characters)",
                b.label.escape_debug()
            );
        }
        if let Some(s) = b.score
            && !(s.is_finite() && (0.0..=1.0).contains(&s))
        {
            bail!("box {n}: score {s} is not between 0 and 1");
        }
        if b.reason.as_ref().is_some_and(|r| r.chars().count() > 200) {
            bail!("box {n}: the reason is longer than 200 characters");
        }
        if let Some(RejectReason::Other(r)) = &b.reject_reason
            && (r.is_empty()
                || r.chars().count() > MAX_LABEL_LEN
                || r.chars().any(char::is_control))
        {
            bail!(
                "box {n}: the reject reason is empty, longer than {MAX_LABEL_LEN} characters or holds control characters"
            );
        }
        check_auto(&b.auto).with_context(|| format!("box {n}"))?;
        b.bbox = clamp_box(b.bbox, w, h);
        if let Some(o) = b.orig_bbox {
            if !o.iter().all(|v| v.is_finite()) {
                bail!("box {n}: the original coordinates are not finite numbers");
            }
            let o = clamp_box(o, w, h);
            b.orig_bbox = (o != b.bbox).then_some(o);
        }
        if is_model_sliver(&b, w, h) {
            continue;
        }
        if under_min(&b.bbox) {
            bail!(
                "box {n} ({}): smaller than {MIN_BOX_PX} px inside the {w}x{h} frame",
                b.label
            );
        }
        if b.source == Source::Human {
            match b.state {
                BoxState::Rejected => continue,
                _ => b.state = BoxState::Added,
            }
        } else if b.state == BoxState::Added {
            b.state = BoxState::Accepted;
        }
        // QA-071: a blank model label is none (the page's `dupGroups` reads "" as none, the
        // server's `stacks::rank` as one), and one is bounded like the label it once was.
        if b.model_label
            .as_deref()
            .is_some_and(|m| m.trim().is_empty() || m == b.label)
        {
            b.model_label = None;
        }
        if let Some(m) = &b.model_label
            && (m.chars().count() > MAX_LABEL_LEN || m.chars().any(char::is_control))
        {
            bail!(
                "box {n}: the model label is longer than {MAX_LABEL_LEN} characters or holds control characters"
            );
        }
        boxes.push(b);
    }
    f.boxes = boxes;
    f.version = LABELS_VERSION;
    f.classes_version = classes_version(classes);
    f.bulk_accepted = false;
    f.checked_before_reopen = false;
    overlaps::check(&f.overlap_suggestions)?;
    refine::check(&f.refine)?;
    if let Some(r) = &f.auto_run {
        if [&r.at, &r.labeler]
            .into_iter()
            .chain(&r.classes)
            .any(|s| s.chars().count() > MAX_AUTO_RUN_LEN || s.chars().any(char::is_control))
        {
            bail!(
                "auto_run: a field is longer than {MAX_AUTO_RUN_LEN} characters or holds control \
                 characters"
            );
        }
        if r.classes.len() > MAX_AUTO_RUN_CLASSES {
            bail!(
                "auto_run: {} classes; at most {MAX_AUTO_RUN_CLASSES}",
                r.classes.len()
            );
        }
    }
    match f.status {
        Status::Reviewed => {
            let undecided = f.boxes.iter().filter(|b| needs_decision(b)).count();
            if undecided > 0 {
                bail!(
                    "{undecided} box(es) the auto-labelers flagged still need a decision: accept \
                     or reject them, then save"
                );
            }
            for b in &mut f.boxes {
                b.state = resolve_pending(b);
            }
            let unknown: Vec<&str> = f
                .training()
                .filter(|b| !classes.contains(&b.label))
                .map(|b| b.label.as_str())
                .collect();
            if !unknown.is_empty() {
                bail!(
                    "label(s) {} are not in the class list ({}); relabel or reject those boxes, \
                     or add the class to collect.classes",
                    unknown.join(", "),
                    classes.join(", ")
                );
            }
            let n = f.training().count();
            if f.empty_confirmed && n > 0 {
                bail!(
                    "the frame is marked confirmed empty but has {n} accepted box(es); reject \
                     them or clear 'confirmed empty'"
                );
            }
            f.reviewed_at = Some(now.to_string());
        }
        Status::Skipped => f.reviewed_at = Some(now.to_string()),
        Status::Unreviewed => f.reviewed_at = None,
    }
    // A reject reason belongs to a rejected box only; a rejected box is not "unsure". A reviewer's
    // decision ends a dismissal: then the box is a label, or a negative like any other.
    for b in &mut f.boxes {
        let dismissed = bulk::is_dismissal(b.reason.as_deref());
        // A parked box a reviewer took back is a look like any other: the rule's mark goes.
        if b.state != BoxState::Accepted && b.reason.as_deref() == Some(spots::PARKED_REASON) {
            b.reason = None;
            b.auto.parked = None;
        }
        if b.state == BoxState::Rejected {
            b.difficult = false;
            if dismissed && b.reject_reason.is_some() {
                b.reason = None;
            }
        } else {
            b.reject_reason = None;
            if dismissed || b.reason.as_deref() == Some(REST_REASON) {
                b.reason = None;
            }
        }
    }
    if f.status != Status::Unreviewed {
        f.disagreement = None;
        f.repeat_spot = false;
    }
    if f.disagreement
        .as_ref()
        .is_some_and(|d| d.chars().count() > MAX_DISAGREEMENT_LEN)
    {
        bail!("the disagreement note is longer than {MAX_DISAGREEMENT_LEN} characters");
    }
    Ok(f)
}

/// Bounds of the auto-labeler fields a client sends back (they are only round-tripped).
fn check_auto(a: &AutoInfo) -> Result<()> {
    let short = |s: &str| s.chars().count() <= MAX_LABEL_LEN && !s.chars().any(char::is_control);
    let score_ok = |s: f32| s.is_finite() && (0.0..=1.0).contains(&s);
    if a.why.len() > 16 || a.why.iter().any(|w| w.chars().count() > 200) {
        bail!("too many or too long triage reasons");
    }
    if a.labelers.len() > MAX_LABELERS || a.species_scores.len() > super::super::config::MAX_CLASSES
    {
        bail!("too many labeler or species scores");
    }
    for (k, v) in a.labelers.iter().chain(&a.species_scores) {
        if !short(k) || !score_ok(*v) {
            bail!(
                "'{}': not a name with a score between 0 and 1",
                k.escape_debug()
            );
        }
    }
    if let Some(v) = &a.vlm
        && !(short(&v.model) && short(&v.answer) && short(&v.expected))
    {
        bail!("the VLM check has a field longer than {MAX_LABEL_LEN} characters");
    }
    if let Some(l) = &a.auto_label
        && !label_ok(l)
    {
        bail!(
            "auto_label '{}' is not a valid label (1 to {MAX_LABEL_LEN} characters)",
            l.escape_debug()
        );
    }
    if let Some(s) = a.auto_score
        && !score_ok(s)
    {
        bail!("auto_score {s} is not between 0 and 1");
    }
    if let Some(m) = &a.parked
        && !(short(&m.since) && m.bbox.iter().all(|v| v.is_finite()))
    {
        bail!("the parked spot is not a date and a box");
    }
    if a.likely && a.audit {
        bail!(
            "marked both likely and audit: an audit sample is a box scoring too low to be likely; \
             reload the frame and save again"
        );
    }
    Ok(())
}
