//! Bulk edits of the label files a Review queue selects: [`bulk_accept`] saves the frames the
//! auto-labelers' triage alone settles as reviewed (`POST /v1/review/accept-auto`, the
//! auto-label chain's accept step), [`bulk_reject_below`] rejects the pending auto boxes scoring
//! below a minimum on unreviewed frames (`reason: low_score`; the reject-low route and the
//! chain's reject step), [`bulk_reject_other_class`] rejects the pending model and auto boxes
//! of unwanted classes ([`Wanted`]: not in the class list, or in `collect.hidden_classes`) on
//! unreviewed frames (`reason: other_class`; an alias such as `pottedplant` is renamed to the
//! list's spelling instead; `POST /v1/review/reject-other-class`), [`bulk_reject_unwanted`]
//! does the same over every label file of the folder (after a class list change) or, with
//! [`Scope::Reviewed`], rejects the training boxes of unwanted classes on reviewed frames
//! (`POST /v1/review/reject-unwanted-reviewed`; [`reviewed_with_unwanted`] counts them),
//! [`bulk_spot`] rejects or accepts the boxes at one spot of one camera on its unreviewed frames
//! ("this spot everywhere", [`super::repeats`]), [`bulk_accept_repeats`] saves the frames such
//! edits settled (`POST /v1/review/reject-spot`, `accept-spot`, `accept-repeats`),
//! [`bulk_reject_stacked`] rejects the duplicates of stacked boxes on reviewed and unreviewed
//! frames (`reason: duplicate`, [`super::stacks`]; `POST /v1/review/reject-stacked`) and
//! [`bulk_restore_reopened`] puts frames a re-label reopened back to reviewed once nothing on them
//! is pending (`POST /v1/review/restore-reopened`), [`bulk_resolve_small`] dismisses the pending
//! model and auto boxes under the size floor on unreviewed frames (`reason: size_floor`, a
//! dismissal, [`resolve_small`]) and [`bulk_restore_small`] gives back those the floor no longer
//! covers (`POST /v1/refine/resolve-small`). Each frame is re-checked under the label write
//! lock ([`super::update`]); counts are exact, frame lists capped at [`LISTED`].

use super::super::layout::Walker;
use super::queue::{self, AutoFilter, Filters, StatusFilter};
use super::{BoxState, Frame, LabelFile, Source, Status, stacks};
use serde::Serialize;
use std::path::Path;

/// Most frame names listed in a [`BulkOutcome`].
pub const LISTED: usize = 20;

/// The first [`LISTED`] of `names`, then how many more there are: `a, b and 3 more`.
pub(super) fn first_names(names: &[String]) -> String {
    let listed: Vec<&str> = names.iter().take(LISTED).map(String::as_str).collect();
    let tail = match names.len().saturating_sub(LISTED) {
        0 => String::new(),
        more => format!(" and {more} more"),
    };
    format!("{}{tail}", listed.join(", "))
}

/// The reason a box rejected by [`reject_low`] carries.
pub const LOW_SCORE_REASON: &str = "low_score";

/// The reason of a box a labelers run dismissed for its score
/// ([`crate::training::autolabel::triage::tier`], [`super::LabelBox::is_dismissed`]). Rejected like
/// [`LOW_SCORE_REASON`], which keeps it out of every reader of live boxes, but no reviewer's
/// decision: no hard negative, not in the repeats history, and a rerun may replace it.
pub const DISMISSED_REASON: &str = "auto_dismissed";

/// The reason of a box a labelers run dismissed because a reviewer rejected that spot of the
/// camera again and again ([`super::spots`]). Every reader treats it as [`DISMISSED_REASON`]
/// through [`is_dismissal`]; only the Review tab's wording differs.
pub const SPOT_DISMISSED_REASON: &str = "spot_dismissed";

/// The reason of a pending proposal the size floor rule set aside ([`resolve_small`],
/// [`super::LabelBox::is_size_floor_dismissal`]): a dismissal like [`DISMISSED_REASON`], so every
/// reader treats it as one (no ignore region, no reviewer's decision, no hard negative, not in the
/// repeats history, hidden on the Review tab until `i`); [`bulk_restore_small`] puts it back to
/// pending once the floor no longer covers it.
pub const SIZE_FLOOR_REASON: &str = "size_floor";

/// Whether `reason` marks a dismissal ([`DISMISSED_REASON`], [`SPOT_DISMISSED_REASON`],
/// [`SIZE_FLOOR_REASON`]): the one place that lists them, so they cannot drift apart. Twin of the
/// page's `isDismissal`.
pub fn is_dismissal(reason: Option<&str>) -> bool {
    matches!(
        reason,
        Some(DISMISSED_REASON | SPOT_DISMISSED_REASON | SIZE_FLOOR_REASON)
    )
}

/// The reason a box rejected by [`reject_other_class`] carries.
pub const OTHER_CLASS_REASON: &str = "other_class";

/// What an edit changed on one frame (or, counted, would change).
#[derive(Debug, Default, Clone, Copy)]
struct Edited {
    /// Boxes changed, the renamed ones left out.
    boxes: usize,
    renamed: usize,
    /// Of `boxes`, those drawn by hand ([`BulkOutcome::drawn`]).
    drawn: usize,
}

impl From<(usize, usize)> for Edited {
    /// (boxes changed, boxes renamed).
    fn from((boxes, renamed): (usize, usize)) -> Self {
        Self {
            boxes,
            renamed,
            drawn: 0,
        }
    }
}

impl Edited {
    fn any(self) -> bool {
        self.boxes + self.renamed > 0
    }
}

/// What a bulk edit did (or, in a dry run, would do).
#[derive(Debug, Default, Clone, Serialize)]
pub struct BulkOutcome {
    /// Frames the edit applies to (all of them, also past the limit).
    pub eligible: usize,
    /// Boxes changed (a dry run of [`bulk_reject_below`] / [`bulk_reject_other_class`]: the
    /// boxes of every eligible frame).
    pub boxes: usize,
    /// Of `boxes`, those [`bulk_reject_other_class`] renamed to the class list's spelling rather
    /// than rejected (left out of the JSON when 0).
    #[serde(skip_serializing_if = "is_zero")]
    pub relabelled: usize,
    /// Of `boxes`, those a reviewer drew by hand ([`Scope::Reviewed`] only): the frame's next save
    /// drops them ([`super::normalize()`]). Left out of the JSON when 0.
    #[serde(skip_serializing_if = "is_zero")]
    pub drawn: usize,
    /// [`bulk_accept`] only: the pending boxes rejected, not accepted (`boxes` counts the accepted
    /// ones). Left out of the JSON when 0.
    #[serde(skip_serializing_if = "is_zero")]
    pub rejected: usize,
    /// A dry run of [`bulk_accept`]: the frames the run would save. Left out of the
    /// JSON when 0.
    #[serde(skip_serializing_if = "is_zero")]
    pub would_accept: usize,
    /// [`bulk_accept`] only: the frames looked at that hold nothing it may accept, left as they are
    /// (they do not use up the limit). Left out of the JSON when 0.
    #[serde(skip_serializing_if = "is_zero")]
    pub left: usize,
    /// [`bulk_accept`] only: the eligible frames past the limit, from the next one another run would
    /// accept; 0 when it would accept none. Left out of the JSON when 0.
    #[serde(skip_serializing_if = "is_zero")]
    pub more: usize,
    /// The first frames changed (a dry run: the first eligible frames), at most [`LISTED`].
    pub done: Vec<String>,
    /// Frames changed (0 in a dry run).
    pub done_count: usize,
    /// The first frames not changed, `<frame>: <why>`, at most [`LISTED`] (a dry run of
    /// [`bulk_accept`]: those that would fail).
    pub failed: Vec<String>,
    pub failed_count: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl BulkOutcome {
    fn done(&mut self, rel: &str) {
        self.done_count += 1;
        if self.done.len() < LISTED {
            self.done.push(rel.to_string());
        }
    }

    /// Add one frame's boxes.
    fn add(&mut self, e: Edited) {
        self.boxes += e.boxes + e.renamed;
        self.relabelled += e.renamed;
        self.drawn += e.drawn;
    }

    /// The sentence for the frames `left` (only when there are any).
    pub fn left_line(&self) -> String {
        format!(
            "{} frame(s) cannot be accepted in bulk and are left for you to review.",
            self.left
        )
    }

    fn failed(&mut self, rel: &str, why: &str) {
        self.failed_count += 1;
        if self.failed.len() < LISTED {
            self.failed.push(format!("{rel}: {why}"));
        }
    }
}

/// Whether `b` is a box [`reject_low`] rejects at `min_score`: a pending auto-labeler box
/// scoring below it (a box without a score is left alone).
fn is_low(b: &super::LabelBox, min_score: f32) -> bool {
    b.source == Source::Auto
        && b.state == BoxState::Pending
        && !b.auto.audit
        && b.score.is_some_and(|s| s < min_score)
}

/// Reject the pending auto-labeler boxes of `f` scoring below `min_score` (`reason:
/// low_score`, kept as hard-negative evidence), never an audit sample (it exists to be looked at);
/// only on an unreviewed frame. The frame's status
/// is unchanged. Returns the boxes rejected.
pub fn reject_low(f: &mut LabelFile, min_score: f32) -> usize {
    if f.status != Status::Unreviewed {
        return 0;
    }
    let mut n = 0;
    for b in f.boxes.iter_mut().filter(|b| is_low(b, min_score)) {
        b.state = BoxState::Rejected;
        b.reason = Some(LOW_SCORE_REASON.into());
        n += 1;
    }
    n
}

/// The boxes [`reject_low`] would reject.
fn count_low(f: &LabelFile, min_score: f32) -> usize {
    if f.status != Status::Unreviewed {
        return 0;
    }
    f.boxes.iter().filter(|b| is_low(b, min_score)).count()
}

/// Reject the low-scoring pending auto boxes ([`reject_low`]) of the unreviewed frames of `dir`
/// that `filters` (status forced to unreviewed) and `keep` (the frame's
/// `<scene>/<camera>/<date>/<stem>.jpg`) select, at most `limit` frames in queue order.
/// `dry_run` only counts. A frame that changed meanwhile (reviewed) is passed over.
pub fn bulk_reject_below(
    dir: &Path,
    filters: &Filters,
    min_score: f32,
    limit: usize,
    dry_run: bool,
    keep: &dyn Fn(&str) -> bool,
) -> BulkOutcome {
    edit_unreviewed(
        dir,
        filters,
        limit,
        dry_run,
        keep,
        &|l| (count_low(l, min_score), 0),
        &|l| (reject_low(l, min_score), 0),
    )
}

/// Whether `b` is a box [`resolve_small`] dismisses on a `w` x `h` frame: a pending model or
/// auto-labeler box under `floor` ([`super::under_floor`]) that shows no person's hand (drawn, moved,
/// relabelled, marked unsure: [`super::LabelBox::has_human_decision`]) and is no audit sample (it
/// exists to be looked at, as for [`reject_low`]).
fn is_small(b: &super::LabelBox, w: u32, h: u32, floor: super::SizeFloor) -> bool {
    b.state == BoxState::Pending
        && b.source != Source::Human
        && !b.auto.audit
        && !b.has_human_decision()
        && super::under_floor(&b.bbox, w, h, Some(floor))
}

/// On an unreviewed frame (`w` x `h`, from its sidecar), the pending model and auto-labeler boxes
/// under `floor` ([`is_small`]) dismissed: `state: rejected`, `reason: size_floor`, no
/// `reject_reason` ([`SIZE_FLOOR_REASON`]). Nobody looked at such a proposal, so it is neither a
/// real object (no ignore region) nor a false positive (no hard negative), and no person's decision;
/// [`bulk_restore_small`] undoes it. Reviewed and skipped frames are untouched; the frame's status is
/// unchanged. Returns the boxes dismissed.
pub fn resolve_small(f: &mut LabelFile, w: u32, h: u32, floor: super::SizeFloor) -> usize {
    if f.status != Status::Unreviewed {
        return 0;
    }
    let mut n = 0;
    for b in f.boxes.iter_mut().filter(|b| is_small(b, w, h, floor)) {
        b.state = BoxState::Rejected;
        b.reject_reason = None;
        b.reason = Some(SIZE_FLOOR_REASON.into());
        n += 1;
    }
    n
}

/// Whether `b` is a box [`restore_small`] gives back on a `w` x `h` frame: a size floor dismissal
/// ([`super::LabelBox::is_size_floor_dismissal`]) that `floor` (the floor now; None = off) no longer
/// covers.
fn is_restorable(b: &super::LabelBox, w: u32, h: u32, floor: Option<super::SizeFloor>) -> bool {
    b.is_size_floor_dismissal() && !super::under_floor(&b.bbox, w, h, floor)
}

/// On an unreviewed frame (`w` x `h`), the size floor dismissals that `floor` (None = off) no longer
/// covers ([`is_restorable`]) back to pending, their reason gone: the floor was lowered or turned
/// off since [`resolve_small`] set them aside. Reviewed and skipped frames are untouched (a
/// reviewed frame holds no pending box); the frame's status is unchanged. Returns the boxes
/// restored.
pub fn restore_small(f: &mut LabelFile, w: u32, h: u32, floor: Option<super::SizeFloor>) -> usize {
    if f.status != Status::Unreviewed {
        return 0;
    }
    let mut n = 0;
    for b in f.boxes.iter_mut().filter(|b| is_restorable(b, w, h, floor)) {
        b.state = BoxState::Pending;
        b.reason = None;
        n += 1;
    }
    n
}

/// The boxes [`restore_small`] would give back.
fn count_restorable(f: &LabelFile, w: u32, h: u32, floor: Option<super::SizeFloor>) -> usize {
    if f.status != Status::Unreviewed {
        return 0;
    }
    f.boxes
        .iter()
        .filter(|b| is_restorable(b, w, h, floor))
        .count()
}

/// The boxes [`resolve_small`] would dismiss.
fn count_small(f: &LabelFile, w: u32, h: u32, floor: super::SizeFloor) -> usize {
    if f.status != Status::Unreviewed {
        return 0;
    }
    f.boxes.iter().filter(|b| is_small(b, w, h, floor)).count()
}

/// [`resolve_small`] on the unreviewed frames of `dir` that `filters` select (status forced to
/// unreviewed; queue order), at most `limit` frames. A frame without a label file is pre-filled
/// from its sidecar ([`super::prefill()`]) when `filters.wanted` names the class list, else passed
/// over. The frame size is its sidecar's. `dry_run` only counts: its `boxes` (every eligible frame)
/// is what a run with a `limit` of at least `eligible` changes. Each frame is edited again under
/// the write lock ([`super::update`]); one that changed meanwhile (reviewed) is passed over.
pub fn bulk_resolve_small(
    dir: &Path,
    filters: &Filters,
    floor: super::SizeFloor,
    dry_run: bool,
    limit: usize,
) -> BulkOutcome {
    edit_small(
        dir,
        filters,
        dry_run,
        limit,
        &|l, w, h| count_small(l, w, h, floor),
        &|l, w, h| resolve_small(l, w, h, floor),
    )
}

/// [`restore_small`] on the unreviewed frames of `dir` that `filters` select (status forced to
/// unreviewed; queue order), at most `limit` frames: the size floor dismissals that `floor` (the
/// floor now; None = off, so every one) no longer covers go back to pending. `dry_run` only
/// counts, exactly as [`bulk_resolve_small`]'s does. A frame never opened holds none.
pub fn bulk_restore_small(
    dir: &Path,
    filters: &Filters,
    floor: Option<super::SizeFloor>,
    dry_run: bool,
    limit: usize,
) -> BulkOutcome {
    let mut f = filters.clone();
    // A frame without a label file holds no dismissal: no pre-fill.
    f.wanted = None;
    edit_small(
        dir,
        &f,
        dry_run,
        limit,
        &|l, w, h| count_restorable(l, w, h, floor),
        &|l, w, h| restore_small(l, w, h, floor),
    )
}

/// What [`bulk_resolve_small`] and [`bulk_restore_small`] share: the unreviewed frames of `dir` that
/// `filters` select, `count` boxes per frame (its label file, or the pre-fill of a frame never
/// opened when `filters.wanted` names the class list) on the frame's size, then `apply` under the
/// write lock on at most `limit` of them; `dry_run` stops after counting.
fn edit_small(
    dir: &Path,
    filters: &Filters,
    dry_run: bool,
    limit: usize,
    count: &dyn Fn(&LabelFile, u32, u32) -> usize,
    apply: &dyn Fn(&mut LabelFile, u32, u32) -> usize,
) -> BulkOutcome {
    let mut f = filters.clone();
    f.status = StatusFilter::Is(Status::Unreviewed);
    let built = queue::build(dir, &f);
    let fresh = |rec: &super::super::record::Record| -> Option<LabelFile> {
        let (classes, hidden) = filters.wanted.as_ref()?;
        Some(super::prefill(rec, classes, hidden))
    };
    // (frame, boxes, frame size)
    let mut eligible: Vec<(String, usize, (u32, u32))> = Vec::new();
    let mut walker = Walker::new(dir);
    for item in built.items {
        let Some(fr) = Frame::resolve_in(&mut walker, &item.frame) else {
            continue;
        };
        let Ok(rec) = fr.record() else { continue };
        let labels = match fr.labels() {
            Ok(Some(l)) => Some(l),
            Ok(None) => fresh(&rec),
            Err(_) => None,
        };
        let n = labels.map_or(0, |l| count(&l, rec.width, rec.height));
        if n > 0 {
            eligible.push((item.frame, n, (rec.width, rec.height)));
        }
    }
    let mut out = BulkOutcome {
        eligible: eligible.len(),
        ..BulkOutcome::default()
    };
    if dry_run {
        out.boxes = eligible.iter().map(|(_, n, _)| n).sum();
        out.done = eligible
            .iter()
            .take(LISTED)
            .map(|(r, _, _)| r.clone())
            .collect();
        return out;
    }
    for (rel, _, (w, h)) in eligible.into_iter().take(limit) {
        let rel = rel.as_str();
        let Some(frame) = Frame::resolve_in(&mut walker, rel) else {
            out.failed(rel, "the frame is gone");
            continue;
        };
        let mut n = 0;
        let r = super::update(&frame.labels, |cur| {
            let Some(mut l) = cur.or_else(|| frame.record().ok().and_then(|rec| fresh(&rec)))
            else {
                return Ok(None);
            };
            n = apply(&mut l, w, h);
            Ok((n > 0).then_some(l))
        });
        match r {
            Ok(true) => {
                out.boxes += n;
                out.done(rel);
            }
            Ok(false) => {}
            Err(e) => out.failed(rel, &format!("{e:#}")),
        }
    }
    out
}

/// The classes the reviewer wants: `classes` (`collect.classes`) without `hidden`
/// (`collect.hidden_classes`). A label of no wanted class ([`super::wanted_class`]) is unwanted.
#[derive(Debug, Clone, Copy)]
pub struct Wanted<'a> {
    pub classes: &'a [String],
    pub hidden: &'a [String],
}

impl<'a> Wanted<'a> {
    /// The wanted class `label` is (the list's spelling), None when it is unwanted.
    pub fn class_of(&self, label: &str) -> Option<&'a str> {
        super::wanted_class(label, self.classes, self.hidden)
    }
}

/// Which boxes an unwanted-class reject looks at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pick {
    /// Pending model and auto-labeler boxes (proposals nobody decided yet).
    Proposals,
    /// Training boxes (accepted or added, any source).
    Training,
}

/// What an unwanted-class reject does to `b`: None = nothing (not a box of `pick`, or of a
/// wanted class in the list's spelling); `Some(Some(class))` = renamed to `class` (proposals
/// only: the list's spelling of an alias, [`super::map_class`]); `Some(None)` = rejected.
fn unwanted_action<'a>(
    b: &super::LabelBox,
    wanted: &Wanted<'a>,
    pick: Pick,
) -> Option<Option<&'a str>> {
    let picked = match pick {
        Pick::Proposals => b.state == BoxState::Pending && b.source != Source::Human,
        Pick::Training => b.is_training(),
    };
    if !picked {
        return None;
    }
    match wanted.class_of(&b.label) {
        Some(c) if c == b.label => None,
        Some(c) if pick == Pick::Proposals => Some(Some(c)),
        Some(_) => None,
        None => Some(None),
    }
}

/// The training boxes of `f` of an unwanted class (what [`reject_unwanted_reviewed`] rejects) that a
/// reviewer drew by hand.
fn count_drawn_unwanted(f: &LabelFile, wanted: &Wanted<'_>) -> usize {
    f.boxes
        .iter()
        .filter(|b| b.source == Source::Human)
        .filter(|b| unwanted_action(b, wanted, Pick::Training) == Some(None))
        .count()
}

/// Apply [`unwanted_action`] to the boxes of `f`: (rejected, renamed).
fn apply_unwanted(f: &mut LabelFile, wanted: &Wanted<'_>, pick: Pick) -> (usize, usize) {
    let (mut rejected, mut renamed) = (0, 0);
    for b in &mut f.boxes {
        match unwanted_action(b, wanted, pick) {
            None => {}
            Some(Some(class)) => {
                super::rename_to_class(b, class);
                renamed += 1;
            }
            Some(None) => {
                b.state = BoxState::Rejected;
                b.reason = Some(OTHER_CLASS_REASON.into());
                rejected += 1;
            }
        }
    }
    (rejected, renamed)
}

/// What [`apply_unwanted`] would do: (rejected, renamed).
fn count_unwanted(f: &LabelFile, wanted: &Wanted<'_>, pick: Pick) -> (usize, usize) {
    f.boxes
        .iter()
        .filter_map(|b| unwanted_action(b, wanted, pick))
        .fold((0, 0), |(r, n), a| match a {
            Some(_) => (r, n + 1),
            None => (r + 1, n),
        })
}

/// The pending model and auto-labeler boxes of `f` of an unwanted class rejected (`reason:
/// other_class`), those of a wanted class under another spelling renamed, whatever the frame's
/// status (a save of the Review tab, which does not show them, and the auto-label run's writes).
/// Returns (rejected, renamed).
pub fn reject_unwanted_proposals(f: &mut LabelFile, wanted: &Wanted<'_>) -> (usize, usize) {
    apply_unwanted(f, wanted, Pick::Proposals)
}

/// On an unreviewed frame, the pending model boxes (the serving model's, from the sidecar) and
/// auto-labeler boxes whose label is no wanted class ([`Wanted`]: not in the class list, or a
/// hidden class) rejected with `reason: other_class` (kept as evidence; a save would otherwise
/// accept a box the reviewer cannot see or does not want), those of a wanted class under another
/// spelling ([`super::map_class`]: `pottedplant` -> `potted plant`, the old label kept in
/// `model_label` unless only the case differs) renamed instead. Human boxes, decided boxes and
/// reviewed or skipped frames are untouched; the frame's status is unchanged. Returns
/// (rejected, renamed).
pub fn reject_other_class(f: &mut LabelFile, wanted: &Wanted<'_>) -> (usize, usize) {
    if f.status != Status::Unreviewed {
        return (0, 0);
    }
    apply_unwanted(f, wanted, Pick::Proposals)
}

/// What [`reject_other_class`] would do: (rejected, renamed).
fn count_other_class(f: &LabelFile, wanted: &Wanted<'_>) -> (usize, usize) {
    if f.status != Status::Unreviewed {
        return (0, 0);
    }
    count_unwanted(f, wanted, Pick::Proposals)
}

/// On a reviewed frame, the training boxes (accepted or added, any source) of an unwanted class
/// rejected with `reason: other_class`; the frame stays reviewed and its remaining training
/// boxes are all of wanted classes, so it still passes [`super::normalize()`] (a rejected human
/// box is dropped at the next save). Other frames are untouched. Returns the boxes rejected.
pub fn reject_unwanted_reviewed(f: &mut LabelFile, wanted: &Wanted<'_>) -> usize {
    if f.status != Status::Reviewed {
        return 0;
    }
    apply_unwanted(f, wanted, Pick::Training).0
}

/// The training boxes [`reject_unwanted_reviewed`] would reject.
fn count_unwanted_reviewed(f: &LabelFile, wanted: &Wanted<'_>) -> usize {
    if f.status != Status::Reviewed {
        return 0;
    }
    count_unwanted(f, wanted, Pick::Training).0
}

/// [`reject_other_class`] on the unreviewed frames of `dir` that `filters` (status forced to
/// unreviewed) and `keep` select, at most `limit` frames in queue order; `boxes` counts the
/// boxes rejected or renamed, `relabelled` the renamed ones. `dry_run` only counts. A frame
/// that changed meanwhile (reviewed) is passed over.
pub fn bulk_reject_other_class(
    dir: &Path,
    filters: &Filters,
    wanted: &Wanted<'_>,
    limit: usize,
    dry_run: bool,
    keep: &dyn Fn(&str) -> bool,
) -> BulkOutcome {
    edit_unreviewed(
        dir,
        filters,
        limit,
        dry_run,
        keep,
        &|l| count_other_class(l, wanted),
        &|l| reject_other_class(l, wanted),
    )
}

/// Which label files [`bulk_reject_unwanted`] edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// Unreviewed frames: their pending model and auto boxes ([`reject_other_class`]).
    Unreviewed,
    /// Reviewed frames: their training boxes ([`reject_unwanted_reviewed`]).
    Reviewed,
}

/// The unwanted-class reject of `scope` over every label file of `dir` ([`super::label_files`],
/// queued or not; a frame without a label file is pre-filled without unwanted boxes anyway), at
/// most `limit` frames. `dry_run` only counts. Each frame is edited again under the write lock.
pub fn bulk_reject_unwanted(
    dir: &Path,
    wanted: &Wanted<'_>,
    scope: Scope,
    limit: usize,
    dry_run: bool,
) -> BulkOutcome {
    let count = |l: &LabelFile| match scope {
        Scope::Unreviewed => count_other_class(l, wanted).into(),
        Scope::Reviewed => Edited {
            boxes: count_unwanted_reviewed(l, wanted),
            renamed: 0,
            drawn: count_drawn_unwanted(l, wanted),
        },
    };
    let edit = |l: &mut LabelFile| match scope {
        Scope::Unreviewed => reject_other_class(l, wanted).into(),
        Scope::Reviewed => {
            let drawn = count_drawn_unwanted(l, wanted);
            Edited {
                boxes: reject_unwanted_reviewed(l, wanted),
                renamed: 0,
                drawn,
            }
        }
    };
    let files = super::label_files(dir);
    let eligible = queue::over_days(&files, &|day| {
        day.iter()
            .filter_map(|(rel, path)| {
                let n = super::read(path)
                    .ok()
                    .flatten()
                    .map_or(Edited::default(), |l| count(&l));
                n.any().then(|| (rel.clone(), n))
            })
            .collect()
    });
    edit_listed(dir, eligible, limit, dry_run, &|_| None, &edit)
}

/// Reviewed frames holding training boxes of unwanted classes ([`reviewed_with_unwanted`]).
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct ReviewedUnwanted {
    pub frames: usize,
    pub boxes: usize,
    /// Of `boxes`, those a reviewer drew by hand: rejected, they are gone at the frame's next save
    /// ([`super::normalize()`]); the others stay as rejected boxes.
    pub drawn: usize,
    /// Their labels, sorted.
    pub classes: Vec<String>,
}

/// The reviewed frames of `dir` whose training boxes include some of an unwanted class (what
/// [`bulk_reject_unwanted`] with [`Scope::Reviewed`] would reject), with the boxes and labels.
pub fn reviewed_with_unwanted(dir: &Path, wanted: &Wanted<'_>) -> ReviewedUnwanted {
    let mut out = ReviewedUnwanted::default();
    let mut labels = std::collections::BTreeSet::new();
    let files = super::label_files(dir);
    // The unwanted labels of each reviewed frame with some.
    let frames = queue::over_days(&files, &|day| {
        day.iter()
            .filter_map(|(_, path)| {
                let l = super::read(path).ok().flatten()?;
                if l.status != Status::Reviewed {
                    return None;
                }
                let found: Vec<String> = l
                    .boxes
                    .iter()
                    .filter(|b| unwanted_action(b, wanted, Pick::Training) == Some(None))
                    .map(|b| b.label.clone())
                    .collect();
                (!found.is_empty()).then(|| (found, count_drawn_unwanted(&l, wanted)))
            })
            .collect()
    });
    for (found, drawn) in frames {
        out.frames += 1;
        out.boxes += found.len();
        out.drawn += drawn;
        labels.extend(found);
    }
    out.classes = labels.into_iter().collect();
    out
}

/// What [`bulk_reject_stacked`] did.
#[derive(Debug, Default, Clone)]
pub struct StackedOutcome {
    pub outcome: BulkOutcome,
    /// Frames (reviewed or unreviewed, of the same filters) that still need a reviewer once the
    /// duplicates are gone ([`stacks::needs_look_after`], the test of `auto=overlaps`); frames past
    /// the limit are counted as if done, so a dry run and the run answer the same.
    pub overlaps_left: usize,
    /// Of [`Self::overlaps_left`], the reviewed frames: the ones an export would train on.
    pub overlaps_left_reviewed: usize,
}

/// Reject the duplicates of stacked boxes ([`stacks::reject_stacked`]) on the reviewed and
/// unreviewed frames of `dir`, at most `limit` frames. Walks the label files ([`queue::labelled`]):
/// `filters` narrows by bucket, scene, camera and class, its `source`, `status` and `auto` are not
/// used (a reviewed frame need not be in the review queue). A frame without a label file is
/// passed over. The frame's status, `reviewed_at` and other boxes are unchanged. `dry_run` only
/// counts.
pub fn bulk_reject_stacked(
    dir: &Path,
    filters: &Filters,
    wanted: &Wanted<'_>,
    limit: usize,
    dry_run: bool,
    keep: &dyn Fn(&str) -> bool,
) -> StackedOutcome {
    let mut eligible = Vec::new();
    let (mut overlaps_left, mut overlaps_left_reviewed) = (0, 0);
    // The walk only reads; the edits below come after it, on this thread.
    let looked = queue::labelled_map(dir, filters, keep, &|rel, l| {
        (l.status != Status::Skipped).then(|| {
            let needs_look = stacks::needs_look_after(&l, wanted);
            let n = stacks::count_stacked(&l, wanted);
            (rel.to_string(), n, needs_look, l.status == Status::Reviewed)
        })
    });
    for (rel, n, needs_look, reviewed) in looked {
        if needs_look {
            overlaps_left += 1;
            overlaps_left_reviewed += usize::from(reviewed);
        }
        if n > 0 {
            eligible.push((rel, (n, 0).into()));
        }
    }
    let outcome = edit_listed(dir, eligible, limit, dry_run, &|_| None, &|l| {
        (stacks::reject_stacked(l, wanted), 0).into()
    });
    StackedOutcome {
        outcome,
        overlaps_left,
        overlaps_left_reviewed,
    }
}

/// Whether a re-label's reopening of `f` can be undone: it went back to review
/// ([`LabelFile::disagreement`]) from a review ([`LabelFile::reviewed_at`], which a save as
/// unreviewed clears) and nothing on it waits for a decision. A frame confirmed empty that has
/// gained a training box is left out: a save refuses that frame.
pub fn restorable(f: &LabelFile) -> bool {
    f.status == Status::Unreviewed
        && f.disagreement.is_some()
        && f.reviewed_at.is_some()
        && !f.boxes.iter().any(|b| b.state == BoxState::Pending)
        && !(f.empty_confirmed && f.training().next().is_some())
}

/// Put a [`restorable`] frame back to reviewed, its boxes and `reviewed_at` as they are, and clear
/// the note (and a spot edit's mark, as a save does). [`LabelFile::overlaps_checked`] comes back
/// from [`LabelFile::checked_before_reopen`]: nothing is pending and no new box was accepted (a spot
/// accept ends the mark, a save ends the reopening), so the frame's live boxes are the ones the
/// reviewer checked. Returns 1 when it did, else 0.
pub fn restore_reopened(f: &mut LabelFile) -> usize {
    if !restorable(f) {
        return 0;
    }
    f.status = Status::Reviewed;
    f.disagreement = None;
    f.repeat_spot = false;
    f.overlaps_checked |= std::mem::take(&mut f.checked_before_reopen);
    1
}

/// [`restore_reopened`] on the unreviewed frames of `dir` that `filters` (status forced to
/// unreviewed) and `keep` select, at most `limit` in queue order; `boxes` counts frames here.
/// `dry_run` only counts. Without it, a frame whose proposals were all rejected (by Reject auto
/// boxes below, say) would stay out of the exports. A frame that gained a pending box meanwhile
/// is passed over.
pub fn bulk_restore_reopened(
    dir: &Path,
    filters: &Filters,
    limit: usize,
    dry_run: bool,
    keep: &dyn Fn(&str) -> bool,
) -> BulkOutcome {
    edit_unreviewed(
        dir,
        filters,
        limit,
        dry_run,
        keep,
        &|l| (usize::from(restorable(l)), 0),
        &|l| (restore_reopened(l), 0),
    )
}

/// The shared run of the box edits of unreviewed frames: `count` and `edit` return (boxes
/// rejected, boxes renamed); only frames `count` finds something on are eligible, and each
/// is edited again under the write lock ([`super::update`]).
fn edit_unreviewed(
    dir: &Path,
    filters: &Filters,
    limit: usize,
    dry_run: bool,
    keep: &dyn Fn(&str) -> bool,
    count: &dyn Fn(&LabelFile) -> (usize, usize),
    edit: &dyn Fn(&mut LabelFile) -> (usize, usize),
) -> BulkOutcome {
    let mut f = filters.clone();
    f.status = StatusFilter::Is(Status::Unreviewed);
    let built = queue::build(dir, &f);
    let mut eligible = Vec::new();
    let mut walker = Walker::new(dir);
    for item in built.items.into_iter().filter(|i| keep(&i.frame)) {
        let n: Edited = Frame::resolve_in(&mut walker, &item.frame)
            .and_then(|fr| fr.labels().ok().flatten())
            .map_or((0, 0), |l| count(&l))
            .into();
        if n.any() {
            eligible.push((item.frame, n));
        }
    }
    edit_listed(dir, eligible, limit, dry_run, &|_| None, &|l| {
        edit(l).into()
    })
}

/// Edit the frames `eligible` lists (rel, the boxes as counted), at most `limit`, each re-checked under the write lock ([`super::update`]); a frame without a label
/// file is edited from `fresh` (None: passed over). `dry_run` only sums the counts.
fn edit_listed(
    dir: &Path,
    eligible: Vec<(String, Edited)>,
    limit: usize,
    dry_run: bool,
    fresh: &dyn Fn(&Frame) -> Option<LabelFile>,
    edit: &dyn Fn(&mut LabelFile) -> Edited,
) -> BulkOutcome {
    let mut out = BulkOutcome {
        eligible: eligible.len(),
        ..BulkOutcome::default()
    };
    if dry_run {
        for (rel, n) in &eligible {
            out.add(*n);
            if out.done.len() < LISTED {
                out.done.push(rel.clone());
            }
        }
        return out;
    }
    let mut walker = Walker::new(dir);
    for (rel, _) in eligible.into_iter().take(limit) {
        let rel = rel.as_str();
        let Some(frame) = Frame::resolve_in(&mut walker, rel) else {
            out.failed(rel, "the frame is gone");
            continue;
        };
        let mut n = Edited::default();
        let r = super::update(&frame.labels, |cur| {
            let Some(mut l) = cur.or_else(|| fresh(&frame)) else {
                return Ok(None);
            };
            n = edit(&mut l);
            Ok(n.any().then_some(l))
        });
        match r {
            Ok(true) => {
                out.add(n);
                out.done(rel);
            }
            Ok(false) => {}
            Err(e) => out.failed(rel, &format!("{e:#}")),
        }
    }
    out
}

/// What accepting one frame does ([`accept_edit`]).
#[derive(Debug)]
struct Accept {
    /// The label file to write.
    file: LabelFile,
    /// The boxes accepted.
    accepted: usize,
    /// The pending boxes rejected: of unwanted classes, stacked on a better box, and hints the
    /// auto-labelers did not confirm.
    rejected: usize,
}

/// Accept the label file `cur` of a frame (`rec`, its sidecar): its pending boxes of unwanted
/// classes rejected first ([`reject_other_class`]: a bulk accept must not turn them into labels),
/// then saved as reviewed ([`super::normalize()`]) with `bulk_accepted`; a pending box stacked on a
/// better one is rejected as a duplicate rather than accepted
/// ([`stacks::reject_pending_stacked`]). `Ok(None)` when it is not eligible (any more), or the
/// rejects leave nothing wanted to accept: such a frame is left for the person as it is, its unwanted
/// boxes to *Reject boxes of unwanted classes* ([`bulk_reject_unwanted`]). The run ([`accept_frame`])
/// and its dry run both count here.
fn accept_edit(
    cur: Option<LabelFile>,
    rec: &super::super::record::Record,
    wanted: &Wanted<'_>,
    now: &str,
) -> anyhow::Result<Option<Accept>> {
    let Some(mut f) = cur.filter(super::auto_accept_eligible) else {
        return Ok(None);
    };
    let (mut rejected, _) = reject_other_class(&mut f, wanted);
    if !super::auto_accept_eligible(&f) {
        return Ok(None);
    }
    rejected += stacks::reject_pending_stacked(&mut f, wanted);
    let becomes = |state: BoxState| {
        f.boxes
            .iter()
            .filter(|b| b.state == BoxState::Pending && super::resolve_pending(b) == state)
            .count()
    };
    let accepted = becomes(BoxState::Accepted);
    rejected += becomes(BoxState::Rejected);
    f.status = Status::Reviewed;
    let mut file = super::normalize(f, wanted.classes, rec.width, rec.height, now)?;
    file.bulk_accepted = true;
    Ok(Some(Accept {
        file,
        accepted,
        rejected,
    }))
}

/// Accept one frame the queue listed as eligible: [`accept_edit`] of its label file as it is now,
/// under the write lock (it may have changed since). Returns the boxes accepted and the pending
/// boxes rejected; None: nothing was accepted, and nothing written.
fn accept_frame(
    dir: &Path,
    rel: &str,
    wanted: &Wanted<'_>,
    now: &str,
) -> anyhow::Result<Option<(usize, usize)>> {
    let frame = Frame::resolve(dir, rel).ok_or_else(|| anyhow::anyhow!("the frame is gone"))?;
    let rec = frame.record()?;
    let mut done = None;
    super::update(&frame.labels, |cur| {
        Ok(accept_edit(cur, &rec, wanted, now)?.map(|a| {
            done = Some((a.accepted, a.rejected));
            a.file
        }))
    })?;
    Ok(done)
}

/// Accept one eligible frame (tests; [`bulk_accept`]'s save of one frame); `Ok(false)` when it is
/// not eligible (any more). Hidden classes are not applied: their pending boxes would be accepted.
/// A production caller must take a [`Wanted`] (with the live hidden classes) instead.
#[cfg(test)]
pub fn accept_one(dir: &Path, rel: &str, classes: &[String], now: &str) -> anyhow::Result<bool> {
    let wanted = Wanted {
        classes,
        hidden: &[],
    };
    accept_frame(dir, rel, &wanted, now).map(|done| done.is_some())
}

/// The frames of `dir` that `filters`, with the status forced to unreviewed and `auto` to `auto`,
/// and then `keep` select, in queue order ([`queue::build`]): what a bulk accept may save.
fn eligible_unreviewed(
    dir: &Path,
    filters: &Filters,
    auto: AutoFilter,
    keep: &dyn Fn(&str) -> bool,
) -> Vec<String> {
    let mut f = filters.clone();
    f.status = StatusFilter::Is(Status::Unreviewed);
    f.auto = Some(auto);
    queue::build(dir, &f)
        .items
        .into_iter()
        .map(|i| i.frame)
        .filter(|r| keep(r))
        .collect()
}

/// The outcome a bulk accept starts from: `eligible` counted and, for a dry run, the first
/// [`LISTED`] of them named as `done` (a dry run's whole answer).
fn listed(eligible: &[String], dry_run: bool) -> BulkOutcome {
    let mut out = BulkOutcome {
        eligible: eligible.len(),
        ..BulkOutcome::default()
    };
    if dry_run {
        out.done = eligible.iter().take(LISTED).cloned().collect();
    }
    out
}

/// Save the unreviewed frames of `dir` whose auto-label triage alone settles them
/// ([`super::auto_accept_eligible`]; `filters` with status and `auto` forced to unreviewed /
/// accept) and that `keep` selects as reviewed with `bulk_accepted`, in queue order until `limit` are
/// saved (or failed), the labels checked against `classes` at time `now`. Pending boxes of classes that map
/// to none of `classes`, or of the hidden classes `filters.wanted` names (the caller's live
/// `collect.hidden_classes`), are rejected, not accepted ([`accept_edit`]); a frame with nothing
/// else to accept is not written, only counted (`left`): it takes no place of the limit, or such frames
/// at the head of the queue would hold up all behind them. `dry_run` only counts, by the code that
/// accepts: the frames it would save (`would_accept`), and on those the boxes accepted (`boxes`) and
/// the pending boxes rejected.
pub fn bulk_accept(
    dir: &Path,
    filters: &Filters,
    classes: &[String],
    limit: usize,
    now: &str,
    dry_run: bool,
    keep: &dyn Fn(&str) -> bool,
) -> BulkOutcome {
    let eligible = eligible_unreviewed(dir, filters, AutoFilter::Accept, keep);
    let mut out = listed(&eligible, dry_run);
    let wanted = Wanted {
        classes,
        hidden: filters
            .wanted
            .as_ref()
            .map_or(&[], |(_, hidden)| hidden.as_slice()),
    };
    let mut walker = Walker::new(dir);
    let mut look = |rel: &str| {
        let frame = Frame::resolve_in(&mut walker, rel)
            .ok_or_else(|| anyhow::anyhow!("the frame is gone"))?;
        let a = accept_edit(frame.labels()?, &frame.record()?, &wanted, now)?;
        anyhow::Ok(a.map(|a| (a.accepted, a.rejected)))
    };
    // Frames that fail, also past the limit: they stay at the head of the queue, where `limit` of them
    // end this run or the next one.
    let mut bad = 0;
    for (i, rel) in eligible.iter().enumerate() {
        if bad >= limit {
            break;
        }
        let full = out.would_accept + out.done_count + out.failed_count >= limit;
        let r = if dry_run || full {
            look(rel)
        } else {
            accept_frame(dir, rel, &wanted, now)
        };
        match r {
            Ok(None) => out.left += 1,
            // Past the limit only the next frame another run would accept is looked for.
            Ok(Some(_)) if full => {
                out.more = eligible.len() - i;
                break;
            }
            Err(_) if full => {
                bad += 1;
                out.left += 1;
            }
            Ok(Some((accepted, rejected))) => {
                out.boxes += accepted;
                out.rejected += rejected;
                if dry_run {
                    out.would_accept += 1;
                } else {
                    out.done(rel);
                }
            }
            Err(e) => {
                bad += 1;
                out.failed(rel, &format!("{e:#}"));
            }
        }
    }
    out
}

/// Apply `verdict` at `spot` ([`super::repeats::Spot`]) on the unreviewed frames of
/// `spot.camera` in `dir` that `filters` (camera and status forced) and `keep` select: every
/// pending model / auto box of the object there is rejected or accepted, the frame marked
/// ([`LabelFile::repeat_spot`]). A frame without a label file (never opened) is taken as the page
/// shows it, pre-filled from its sidecar with `classes` / `hidden` ([`super::prefill()`]). Frames of
/// another size than the spot's are passed over; at most `limit` frames in queue order. `dry_run`
/// only counts.
#[allow(clippy::too_many_arguments)]
pub fn bulk_spot(
    dir: &Path,
    filters: &Filters,
    classes: &[String],
    hidden: &[String],
    spot: &super::repeats::Spot,
    verdict: &super::repeats::Verdict,
    limit: usize,
    dry_run: bool,
    keep: &dyn Fn(&str) -> bool,
) -> BulkOutcome {
    let mut f = filters.clone();
    f.status = StatusFilter::Is(Status::Unreviewed);
    f.camera = Some(spot.camera.clone());
    let built = queue::build(dir, &f);
    let fresh = |frame: &Frame| {
        let rec = frame.record().ok()?;
        Some(super::prefill(&rec, classes, hidden))
    };
    let mut eligible = Vec::new();
    let mut walker = Walker::new(dir);
    for item in built.items.into_iter().filter(|i| keep(&i.frame)) {
        let Some(frame) = Frame::resolve_in(&mut walker, &item.frame) else {
            continue;
        };
        let Ok(rec) = frame.record() else {
            continue;
        };
        if (rec.width, rec.height) != (spot.width, spot.height) {
            continue;
        }
        let l = match frame.labels() {
            Ok(Some(l)) => l,
            Ok(None) => super::prefill(&rec, classes, hidden),
            Err(_) => continue,
        };
        let n = spot.count(&l, verdict);
        if n > 0 {
            eligible.push((item.frame, (n, 0).into()));
        }
    }
    edit_listed(dir, eligible, limit, dry_run, &fresh, &|l| {
        (spot.apply(l, verdict), 0).into()
    })
}

/// Save the repeat-only frames ([`super::repeats::repeats_only`]: spot edits settled every box,
/// none pending) that `filters` (status and `auto` forced) and `keep` select as reviewed with
/// `bulk_accepted`, at most `limit` in queue order, checked against `classes` at time `now`. A
/// frame is re-checked under the write lock: one with a pending box is never saved.
pub fn bulk_accept_repeats(
    dir: &Path,
    filters: &Filters,
    classes: &[String],
    limit: usize,
    now: &str,
    dry_run: bool,
    keep: &dyn Fn(&str) -> bool,
) -> BulkOutcome {
    let eligible = eligible_unreviewed(dir, filters, AutoFilter::Repeats, keep);
    let mut out = listed(&eligible, dry_run);
    if dry_run {
        return out;
    }
    for rel in eligible.iter().take(limit) {
        let saved = Frame::resolve(dir, rel)
            .ok_or_else(|| anyhow::anyhow!("the frame is gone"))
            .and_then(|frame| {
                let rec = frame.record()?;
                super::update(&frame.labels, |cur| {
                    let Some(mut l) = cur.filter(super::repeats::repeats_only) else {
                        return Ok(None);
                    };
                    l.status = Status::Reviewed;
                    // A repeat-only frame holds no box a reviewer did not settle, so a check
                    // from before a rerun reopened it still stands; `normalize` ends the memory.
                    let checked = l.checked_before_reopen;
                    let mut n = super::normalize(l, classes, rec.width, rec.height, now)?;
                    n.bulk_accepted = true;
                    n.overlaps_checked |= checked;
                    Ok(Some(n))
                })
            });
        match saved {
            Ok(true) => out.done(rel),
            Ok(false) => out.failed(
                rel,
                "it changed since the list was built and needs a look; review it by hand",
            ),
            Err(e) => out.failed(rel, &format!("{e:#}")),
        }
    }
    out
}

/// Frames on disk for the bulk-edit tests (also [`crate::training::finish`]'s).
#[cfg(test)]
#[allow(clippy::unwrap_used)]
pub(crate) mod test_support {
    use super::super::{AutoInfo, LabelBox, LabelFile, Source, Triage};
    use super::BoxState;
    use std::path::Path;

    /// A pending auto box of `label` at `score` triaged `triage`.
    pub(crate) fn auto_box(label: &str, score: f32, triage: Triage) -> LabelBox {
        LabelBox {
            label: label.into(),
            bbox: [2.0, 2.0, 30.0, 40.0],
            source: Source::Auto,
            score: Some(score),
            state: BoxState::Pending,
            origin: None,
            reason: None,
            model_label: None,
            orig_bbox: None,
            difficult: false,
            reject_reason: None,
            auto: AutoInfo {
                triage: Some(triage),
                ..AutoInfo::default()
            },
        }
    }

    /// Write frame `ir/cam/2026-10-21/<stem>.jpg` of `dir` (64 x 48, sidecar `source`, queued for
    /// review) with an unreviewed label file of `boxes`; returns its rel.
    pub(crate) fn put_frame(
        dir: &Path,
        stem: &str,
        source: Option<&str>,
        boxes: Vec<LabelBox>,
    ) -> String {
        put_frame_at(dir, "cam", stem, (64, 48), source, boxes)
    }

    /// [`put_frame`] of camera `camera` with a `w` x `h` frame.
    pub(crate) fn put_frame_at(
        dir: &Path,
        camera: &str,
        stem: &str,
        (w, h): (u32, u32),
        source: Option<&str>,
        boxes: Vec<LabelBox>,
    ) -> String {
        let day = dir.join("ir").join(camera).join("2026-10-21");
        std::fs::create_dir_all(&day).unwrap();
        image::RgbImage::from_pixel(w, h, image::Rgb([90, 90, 90]))
            .save(day.join(format!("{stem}.jpg")))
            .unwrap();
        let mut r = crate::collect::record::empty_record();
        r.id = stem.into();
        r.scene = "ir".into();
        r.camera = camera.into();
        r.timestamp = "2026-10-21T01:02:03.004Z".into();
        r.width = w;
        r.height = h;
        r.source = source.map(str::to_string);
        std::fs::write(
            day.join(format!("{stem}.json")),
            serde_json::to_vec(&r).unwrap(),
        )
        .unwrap();
        let rel = format!("ir/{camera}/2026-10-21/{stem}.jpg");
        crate::collect::layout::append_review(dir, std::slice::from_ref(&rel)).unwrap();
        let f = LabelFile {
            boxes,
            ..LabelFile::default()
        };
        let frame = super::Frame::resolve(dir, &rel).unwrap();
        super::super::write(&frame.labels, &f).unwrap();
        rel
    }

    /// The label file of `rel`.
    pub(crate) fn labels_of(dir: &Path, rel: &str) -> LabelFile {
        super::Frame::resolve(dir, rel)
            .unwrap()
            .labels()
            .unwrap()
            .unwrap()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
