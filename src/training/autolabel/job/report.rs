//! What a run counts ([`AutolabelReport`], its record's result) and the texts made of it.

use super::AutolabelJob;
use crate::collect::layout::Queued;
use crate::training::autolabel::triage::{self, FrameProposals};
use anyhow::Result;
use serde::Serialize;
use std::collections::BTreeMap;

/// What an outcome's text says of labelled frames that were gone when they were to be queued.
pub(super) fn gone_note(queued: &Queued) -> String {
    queued
        .gone_text()
        .map(|gone| format!("; {gone}"))
        .unwrap_or_default()
}

/// The warning of a run's summary when it reopened frames: the review queue gets them back, the
/// export takes reviewed frames only.
pub(in crate::training::autolabel) const REOPENED_WARNING: &str = "reopened frames leave exports until you save them \
                                           again on the Review tab";

/// Failed writes named one by one in [`AutolabelReport::warnings`]; a full disk fails them all.
const MAX_WRITE_WARNINGS: usize = 20;

/// The report of a finished run.
#[derive(Debug, Clone, Default, Serialize)]
pub struct AutolabelReport {
    pub frames: usize,
    /// Frames with at least one proposal.
    pub with_boxes: usize,
    pub proposals: usize,
    pub accept: usize,
    pub review: usize,
    /// Pending boxes added to label files that were written.
    pub added: usize,
    /// Proposals an existing box already covered, or that found the file full
    /// ([`crate::collect::labels::MAX_BOXES`]).
    pub dropped: usize,
    /// Existing boxes that got the auto-labeler's evidence.
    pub annotated: usize,
    /// Pending boxes of another class that got the labelers' class as a suggestion.
    pub class_suggestions: usize,
    /// Matching frames left out: these labelers looked at them already (`again=1` to redo).
    pub skipped_done: usize,
    /// Reviewed or skipped frames that went back to review.
    pub reopened: usize,
    /// A `missing_only` run
    /// ([`AutolabelRequest::missing_only`](super::AutolabelRequest::missing_only)).
    pub missing_only: bool,
    /// `missing_only`: boxes proposed as objects without a label (`added` + `overwritten`).
    pub candidates: usize,
    /// `missing_only`: of those, boxes that took the place of an automatic reject.
    pub overwritten: usize,
    /// Reviewed frames: detections on a box a reviewer rejected (also in `dropped`).
    pub dropped_judged: usize,
    /// `missing_only`: frames left out because the model trained on them.
    pub skipped_trained: usize,
    /// Self-training: frames whose reviewed labels the model disagrees with.
    pub disagreements: usize,
    /// Boxes per class (the class list's spelling).
    pub by_label: BTreeMap<String, usize>,
    /// Proposals of a label that is no class of the run, also after mapping the spelling.
    pub dropped_other_class: usize,
    /// Labels given the class list's spelling: model label -> class (`motorbike` ->
    /// `motorcycle`).
    pub renamed: BTreeMap<String, String>,
    /// The VLM said "no" on these boxes.
    pub vlm_objections: usize,
    pub labeler: String,
    /// The device that ran (a model: its canonical spec; the labelers: the training device).
    pub device: Option<String>,
    /// A run with a model: the device it asked for (the run's `device`, else the model's).
    pub requested_device: Option<String>,
    /// A run with a model: its id and what the install and config stages did.
    pub model: Option<String>,
    pub installed: Option<String>,
    pub config_entry: Option<String>,
    pub seconds: f64,
    /// The first changed frames (`<scene>/<camera>/<date>/<stem>.jpg`).
    pub sample: Vec<String>,
    pub warnings: Vec<String>,
    /// Stopped by Cancel while labelling (`keep_on_cancel`): only `frames_done` of
    /// `frames_total` frames were labelled and written.
    pub cancelled: bool,
    pub frames_done: usize,
    pub frames_total: usize,
    /// Existing boxes that gained a labeler ([`triage::apply_labelers`],
    /// [`triage::apply_relabel`]), for the overlap check's witnesses and `auto=both`.
    pub votes: usize,
    /// A SAM 3 run: its threshold
    /// ([`AutolabelRequest::sam3_threshold`](super::AutolabelRequest::sam3_threshold)).
    pub sam3_threshold: Option<f32>,
    /// Reviewed frames: proposals left out, the labelers not agreeing and none confident.
    pub filtered_low_score: usize,
    /// Reviewed frames: proposals left out on a VLM or SigLIP objection.
    pub filtered_objected: usize,
    /// Reviewed frames: proposals left out on a decided box of another object.
    pub filtered_other_object: usize,
    /// Reviewed frames: proposals left out on a rejected box no reviewer judged (which stays).
    pub filtered_on_reject: usize,
    /// Reviewed frames: proposals only one labeler found and the VLM did not say yes to.
    pub filtered_unchecked: usize,
    /// Proposals left out on skipped and confirmed-empty frames, which take no box.
    pub filtered_closed: usize,
    /// New boxes dismissed for their score ([`triage::Tier::Dismissed`]); left out of `added`.
    pub dismissed: usize,
    /// Boxes that would have been dismissed, left visible to check the filter.
    pub audit: usize,
    /// New boxes likely real ([`triage::Tier::Likely`]).
    pub likely: usize,
    /// New boxes dismissed at a spot the reviewer rejected; left out of `added`.
    pub spot_dismissed: usize,
    /// Boxes accepted at a parked spot the reviewer marked; new ones are left out of `added`.
    pub parked_accepted: usize,
    /// Label files written.
    pub frames_saved: usize,
    /// Label files that could not be written: those frames have no marker and count in nothing
    /// above but the proposals.
    pub frames_failed: usize,
    /// The first of those failures.
    pub first_write_error: Option<String>,
    /// A labelers run: each labeler's per-frame time (the script's `ms`, [`labeler_ms`]), kept
    /// here because `work` (with `proposals.jsonl`) is removed after a run. Missing in records of
    /// older runs and of model runs (task results are read as JSON, so they still load).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub labeler_ms: BTreeMap<String, LabelerMs>,
    /// A labelers run: the enhancement of night and IR frames
    /// ([`AutolabelRequest::night_enhance`](super::AutolabelRequest::night_enhance), e.g. `clahe`;
    /// None = off), recorded so that runs compare.
    pub night_enhance: Option<String>,
    /// A labelers run with MegaDetector: its model
    /// ([`night::MDV6_MODEL`](crate::training::autolabel::night::MDV6_MODEL)) and threshold.
    pub mdv6: Option<String>,
    /// Night and IR frames the labelers also looked at enhanced.
    pub frames_enhanced: usize,
    /// Per labeler, boxes only the enhanced copy found (after the union with the original's).
    pub enhanced_boxes: BTreeMap<String, usize>,
    /// MegaDetector: votes on the other labelers' boxes, boxes of its own, of those animals it
    /// could not name ("animal?"), and vehicle boxes with no class and nothing to vote on.
    pub mdv6_votes: usize,
    pub mdv6_added: usize,
    pub mdv6_guesses: usize,
    pub mdv6_dropped: usize,
    /// A `missing_only` run on unreviewed frames
    /// ([`AutolabelRequest::missing_unreviewed`](super::AutolabelRequest::missing_unreviewed)): the
    /// unreviewed frames it labelled and the boxes it added there (also in `added`).
    pub unreviewed_frames: usize,
    pub unreviewed_added: usize,
    /// A `missing_only` run: the frames it took of each kind, the reviewed and sent-back ones (up to
    /// `limit`) and the unreviewed ones after them (up to `missing_unreviewed_limit`).
    pub taken_reviewed: usize,
    pub taken_unreviewed: usize,
    /// Frames of a run that was not cancelled that got no result, and so no marker: their image is
    /// gone or cannot be read, or the labelers' line for them does not parse.
    pub frames_no_result: usize,
}

/// One labeler's per-frame time over a run, in milliseconds (nearest-rank percentiles, as the
/// benchmark's `p50`, [`crate::benchmark::percentile`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, serde::Deserialize)]
pub struct LabelerMs {
    pub median: f64,
    pub p90: f64,
    /// Frames it ran on (the VLM and SigLIP only run on some: frames with a box to check).
    pub frames: usize,
}

/// The per-labeler [`LabelerMs`] of a `proposals.jsonl` (`"ms": {"gdino": 412, ...}` per
/// frame), read lossy per line: a line that does not parse, a missing `ms` and a value that is
/// no finite non-negative number are left out.
pub fn labeler_ms(text: &str) -> BTreeMap<String, LabelerMs> {
    let mut per: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for line in text.lines() {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let Some(ms) = v.get("ms").and_then(serde_json::Value::as_object) else {
            continue;
        };
        for (k, v) in ms {
            if let Some(x) = v.as_f64().filter(|x| x.is_finite() && *x >= 0.0) {
                per.entry(k.clone()).or_default().push(x);
            }
        }
    }
    per.into_iter()
        .map(|(k, mut v)| {
            v.sort_by(f64::total_cmp);
            let t = LabelerMs {
                median: crate::benchmark::percentile(&v, 50.0),
                p90: crate::benchmark::percentile(&v, 90.0),
                frames: v.len(),
            };
            (k, t)
        })
        .collect()
}

impl AutolabelReport {
    /// Add what the night extras did on one frame of a labelers run.
    pub(super) fn count_night(&mut self, fp: &FrameProposals) {
        if fp.enhanced == Some(true) {
            self.frames_enhanced += 1;
            for (k, n) in &fp.enhanced_boxes {
                *self.enhanced_boxes.entry(k.clone()).or_default() += n;
            }
        }
        if let Some(m) = &fp.mdv6 {
            self.mdv6_votes += m.votes;
            self.mdv6_added += m.added;
            self.mdv6_guesses += m.guesses;
            self.mdv6_dropped += m.dropped;
        }
    }

    /// The night extras of a labelers run, for its summary (empty when none ran).
    fn night_notes(&self) -> String {
        let mut s = String::new();
        if self.frames_enhanced > 0 {
            let found: usize = self.enhanced_boxes.values().sum();
            s.push_str(&format!(
                "; {} night or IR frames also labelled on a copy enhanced by {} ({found} boxes only \
                 the copy found)",
                self.frames_enhanced,
                self.night_enhance.as_deref().unwrap_or("?")
            ));
        }
        if self.mdv6.is_some() && self.mdv6_votes + self.mdv6_added > 0 {
            s.push_str(&format!(
                "; MegaDetector: {} votes on the other labelers' boxes, {} boxes of its own ({} \
                 animals SigLIP 2 could not name, marked animal?), never accepted without you",
                self.mdv6_votes, self.mdv6_added, self.mdv6_guesses
            ));
        }
        s
    }

    /// Add what one frame of a labelers run did.
    pub(super) fn count_labelers(&mut self, a: &triage::LabelersReport) {
        self.added += a
            .apply
            .merge
            .added
            .saturating_sub(a.dismissed + a.spot_dismissed + a.parked_new)
            + a.missing.candidates();
        self.dropped += a.apply.merge.dropped
            + a.apply.full
            + a.missing.covered
            + a.missing.judged
            + a.missing.full;
        self.dropped_judged += a.missing.judged;
        self.annotated += a.apply.annotated;
        self.class_suggestions += a.apply.class_suggestions;
        self.votes += a.votes;
        self.filtered_low_score += a.gate.low_score;
        self.filtered_objected += a.gate.objected;
        self.filtered_other_object += a.gate.other_object;
        self.filtered_on_reject += a.gate.on_reject;
        self.filtered_unchecked += a.gate.unchecked;
        self.filtered_closed += a.closed;
        self.dismissed += a.dismissed;
        self.audit += a.audit;
        self.likely += a.likely;
        self.spot_dismissed += a.spot_dismissed;
        self.parked_accepted += a.parked_accepted;
    }

    /// Note the outcome of [`AutolabelJob::write_frame`] for `rel`; true when the frame went
    /// through, written or left as it was (only then does the caller count what it did).
    pub(super) fn count_write(&mut self, rel: &str, res: Result<bool>) -> bool {
        match res {
            Ok(written) => {
                self.frames_saved += usize::from(written);
                true
            }
            Err(e) => {
                let text = format!("{rel}: {e:#}");
                self.frames_failed += 1;
                if self.frames_failed <= MAX_WRITE_WARNINGS {
                    tracing::warn!("{text}");
                    self.warnings.push(text.clone());
                }
                self.first_write_error.get_or_insert(text);
                false
            }
        }
    }

    /// Add what one frame of a run with a model did.
    pub(super) fn count_relabel(&mut self, t: &triage::RelabelReport) {
        self.added += t.apply.merge.added;
        self.dropped += t.apply.merge.dropped + t.apply.full;
        self.annotated += t.apply.annotated;
        self.class_suggestions += t.apply.class_suggestions;
        self.votes += t.votes;
        self.filtered_closed += t.closed;
        self.disagreements += usize::from(t.disagreement.is_some());
    }

    /// The reviewed frames this run reopened, for an error's text (empty when none).
    pub(super) fn reopened_note(&self) -> String {
        if self.reopened == 0 {
            return String::new();
        }
        let s = if self.reopened == 1 { "" } else { "s" };
        format!("; {} frame{s} reopened: {REOPENED_WARNING}", self.reopened)
    }

    /// The votes of a labelers or model run, for its summary (empty when it cast none).
    pub(super) fn votes_note(&self) -> String {
        if self.votes == 0 {
            return String::new();
        }
        format!(
            "; {} existing boxes gained a labeler's vote: the overlap check counts it for new \
             pairs, and pairs it already answered need Ask again in Suggest overlaps",
            self.votes
        )
    }

    /// A labelers run's per-frame times, SAM 3 threshold and what it did to frames with a
    /// reviewer's decisions, for its summary (empty when none applies).
    pub(super) fn labelers_notes(&self) -> String {
        let mut s = self.night_notes();
        if !self.labeler_ms.is_empty() {
            let each: Vec<String> = self
                .labeler_ms
                .iter()
                .map(|(k, t)| format!("{k} {:.0} / {:.0}", t.median, t.p90))
                .collect();
            s.push_str(&format!(
                "; time per frame (median / p90 ms): {}",
                each.join(", ")
            ));
        }
        if let Some(t) = self.sam3_threshold {
            s.push_str(&format!("; SAM 3 threshold {t}"));
        }
        let filtered = self.filtered_low_score
            + self.filtered_objected
            + self.filtered_other_object
            + self.filtered_on_reject
            + self.filtered_unchecked
            + self.filtered_closed;
        if filtered > 0 {
            s.push_str(&format!(
                "; {filtered} proposals left out to protect reviewed frames ({} not confident, {} \
                 objected to by the VLM or SigLIP, {} on a decided box of another class, {} on a \
                 rejected box, {} found by one labeler with no VLM yes, {} on skipped or \
                 confirmed-empty frames)",
                self.filtered_low_score,
                self.filtered_objected,
                self.filtered_other_object,
                self.filtered_on_reject,
                self.filtered_unchecked,
                self.filtered_closed
            ));
        }
        if self.likely > 0 {
            s.push_str(&format!(
                "; {} boxes likely real (the Review queue and box list show them first)",
                self.likely
            ));
        }
        if self.dismissed + self.audit > 0 {
            s.push_str(&format!(
                "; {} boxes below score {} hidden, {} more kept visible as a check of that filter \
                 (hidden boxes stay in the label files: Show hidden on the Review tab brings \
                 them back)",
                self.dismissed,
                triage::DISMISS_SCORE,
                self.audit
            ));
        }
        if self.spot_dismissed > 0 {
            s.push_str(&format!(
                "; {} boxes hidden at spots you rejected (Show hidden on the Review tab brings \
                 them back)",
                self.spot_dismissed
            ));
        }
        if self.parked_accepted > 0 {
            s.push_str(&format!(
                "; {} boxes accepted at parked spots (their frames stay unreviewed)",
                self.parked_accepted
            ));
        }
        if self.reopened > 0 {
            s.push_str(&format!(
                "; {} frames reopened; {REOPENED_WARNING}, and Restore reopened frames on that \
                 page puts back the ones with nothing left pending",
                self.reopened
            ));
        }
        s.push_str(&self.votes_note());
        s
    }
}

/// What a run says of the frames `without` a result, of its `total`
/// ([`AutolabelReport::frames_no_result`]).
pub(super) fn no_result_text(without: &[String], total: usize) -> String {
    let n = without.len();
    let first = without.first().map_or("", String::as_str);
    let what = if total == 1 {
        format!("the only frame got no result ({first})")
    } else if n == total {
        format!("none of the {total} frames got a result (first: {first})")
    } else if n == 1 {
        format!("1 of {total} frames got no result and was left as it was ({first})")
    } else {
        format!("{n} of {total} frames got no result and were left as they were (first: {first})")
    };
    format!("{what}; the log says why, for example an image that is gone or cannot be read")
}

impl AutolabelJob {
    /// What to say when the folder under review went while the label files were written: its own
    /// sentence, the frames saved before (nothing queues those), where the proposals are kept, and to
    /// run again. None when every frame was saved or the folder is there.
    pub(super) fn folder_went(&self, rep: &AutolabelReport) -> Option<String> {
        if rep.frames_failed == 0 {
            return None;
        }
        let mut s = self.check_folder().err()?.to_string();
        if rep.frames_saved > 0 {
            let (n, them) = match rep.frames_saved {
                1 => ("1 frame was".to_string(), "it"),
                n => (format!("{n} frames were"), "them"),
            };
            s.push_str(&format!(
                " {n} labelled and saved before it went, but not queued for review: find {them} with \
                 the frame filters on the Review tab"
            ));
            s.push_str(&rep.reopened_note());
            s.push('.');
        }
        let kept = self.proposals_file();
        if kept.is_file() {
            s.push_str(&format!(" The proposals are kept in {}.", kept.display()));
        }
        s.push_str(" Once the folder is back, run the same auto-label again");
        s.push_str(self.only_the_rest());
        s.push('.');
        Some(s)
    }

    /// The end of the advice to run again after frames that could not be saved. With `again=1` or for
    /// missed labels no marker is skipped (and without `again=1` an older run's markers are, on the frames
    /// not saved too).
    fn only_the_rest(&self) -> &'static str {
        if self.request.frames.again() || self.request.missing_only {
            ": it looks at all of its frames again"
        } else {
            ": it labels only the frames not saved"
        }
    }

    /// What became of the frames [`AutolabelReport::count_write`] could not save and what to do
    /// about them, for the end of an outcome's text (empty when every frame was saved). A run with
    /// a model has no proposals file: those frames have no marker, so the same run looks at them
    /// again.
    pub(super) fn write_note(&self, rep: &AutolabelReport) -> String {
        if rep.frames_failed == 0 {
            return String::new();
        }
        let first = rep.first_write_error.as_deref().unwrap_or("unknown");
        let mut s = if rep.frames_saved == 0 {
            format!(
                "; no label file could be written ({} tried, first: {first})",
                rep.frames_failed
            )
        } else {
            format!(
                "; {} of {} label files could not be written (first: {first})",
                rep.frames_failed,
                rep.frames_failed + rep.frames_saved
            )
        };
        let kept = self.proposals_file();
        if kept.is_file() {
            s.push_str(&format!("; their proposals are kept in {}", kept.display()));
        }
        s.push_str(
            "; free disk space or fix the permissions of the dataset folder, then run the same \
             auto-label again",
        );
        s.push_str(self.only_the_rest());
        s
    }
}

#[cfg(test)]
mod tests;
