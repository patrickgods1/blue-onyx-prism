//! The auto-label stage machine ([`AutolabelJob`], run on the training queue as a [`Task`]):
//! select the frames (the Review queue's order and filters) -> set up the training environment
//! -> download the labelers (MM-Grounding-DINO, RF-DETR L, Qwen3-VL, SigLIP 2; SHA-256 pinned) ->
//! label (`scripts/autolabel.py`, `@autolabel` events, proposals as JSONL) -> triage and merge
//! into the label files (here, [`super::triage`]; every labelled frame gets an `auto_run`
//! marker, so a later run of the same labelers skips it unless `again=1`) and queue the changed
//! frames for review (stages 2 to 5: `AutolabelJob::run_labelers`). With
//! `with_model` the stages are [`MODEL_STAGES`]: select the frames -> install the model (a
//! catalog model not on disk yet: downloaded, or exported with the export toolchain) -> add it
//! to the config disabled (a local or catalog model, through the [`ConfigWriter`]) -> label with
//! the service's own pipeline ([`super::relabel`]) -> map, triage and merge
//! ([`triage::model_boxes`], [`triage::apply_relabel`], which also records the model as a labeler
//! on the boxes it found again; `AutolabelJob::run_model`); every frame it looked at gets the
//! `model:<name>@<device>` marker. A `missing_only` run differs in two places: stage 1 keeps the
//! frames of [`triage::missing_scope`] the model did not train on ([`super::trained_frames`]) and
//! stage 5 writes [`triage::apply_missing`] to the frames that gain a box, and nothing else: no
//! marker (it is one slot, and every reviewed frame holds the labelers'; several models run in
//! turn, and a rerun re-detects and relies on the pending boxes to add nothing twice). With
//! `missing_unreviewed` it also takes unreviewed frames the model never trained or validated on,
//! after the reviewed ones (which keep `limit`) and up to their own cap, and labels them as one
//! more labeler ([`triage::apply_relabel_at`], no marker); the write checks the model's frames
//! again, so a frame reopened while the model ran cannot slip in. A labelers run writes the night
//! extras into a frame's marker as the script reports it ran them ([`night::done_labeler`]).
//!
//! A cancel while labelling with [`AutolabelRequest::keep_on_cancel`] (the default) is not a
//! failure: the frames finished so far (the script's flushed `proposals.jsonl`, the model's
//! finished frames) go through the same triage and write stage, markers included, and the run
//! returns `Ok` with a "stopped by Cancel" summary; a rerun skips them by their marker. A labelers
//! run that fails writes its finished frames the same way, then still fails, saying how many it
//! saved ([`AutolabelJob::failed_run`]). A labelers run writes through
//! [`triage::apply_labelers`], decided per frame under the label write lock, so reviewed frames
//! only reopen for confident new objects and their decided boxes change by nothing but votes.
//!
//! A label file that cannot be written (a full disk, a lost permission) does not stop the run: the
//! frame gets no marker, its boxes are not counted, and the run's outcome says how many were lost
//! and why ([`AutolabelJob::write_note`]). `work`, which holds the only copy of those proposals,
//! then stays, and a run that saved no frame at all fails.
//!
//! `work` is held busy while the run runs ([`crate::storage::Busy`]) and removed at its end unless
//! kept ([`remove_work`]: the proposals first, so a folder left to the storage sweep is never
//! written twice). After a crash the sweep writes the finished proposals ([`recover_crashed`]; not
//! while the folder under review is unavailable, or empty as an unmounted drive's mount point is) and
//! renames them to [`APPLIED_FILE`] before the folder goes. While some frames fail, the folder stays with
//! the proposals of those alone.
//!
//! [`AutolabelJob::preview`] is stage 1 alone: the same walk ([`AutolabelJob::select`]), written
//! nowhere, for the pages' Preview and `train autolabel --dry-run`.

use super::models::{self, ConfigWriter, Install, ModelPlan, Target};
use super::preview::{AutolabelPreview, Counts, StatusSplit};
use super::relabel::{Detector, Image};
use super::triage::{self, FrameProposals};
use super::{AutolabelRequest, Category, night};
use crate::collect::config::{Absent, review_folder_problem};
use crate::collect::labels::{self, Frame, LabelFile, Status, Triage, queue, spots};
use crate::collect::layout::{self, Queued, append_review};
use crate::config::{Config, ModelConfig};
use crate::resources::catalog::{self, Platform, Resource, ResourceKind};
use crate::resources::export::train::TrainPaths;
use crate::training::capability::Accelerator;
use crate::training::pyenv::{self, check, is_cancel, stage};
use crate::training::task::{Task, TaskContext, TaskKind, TaskOutcome, TaskRecord, TaskReport};
use anyhow::{Context, Result, anyhow, bail};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// Stages of a run.
pub const STAGES: [&str; 5] = [
    "selecting frames",
    "setting up the training environment",
    "downloading the labelers",
    "labelling",
    "writing labels",
];

fn mb(b: u64) -> String {
    format!("{:.1}", b as f64 / 1e6)
}

/// Stages of a run with a model.
pub const MODEL_STAGES: [&str; 5] = [
    "selecting frames",
    "installing the model",
    "adding the model to the config",
    "labelling",
    "writing labels",
];

/// What an outcome's text says of labelled frames that were gone when they were to be queued.
fn gone_note(queued: &Queued) -> String {
    queued
        .gone_text()
        .map(|gone| format!("; {gone}"))
        .unwrap_or_default()
}

fn cancelled(cancel: &AtomicBool) -> bool {
    cancel.load(std::sync::atomic::Ordering::Relaxed)
}

/// The labelers' proposals in `work`, one flushed JSONL line per finished frame.
pub const PROPOSALS_FILE: &str = "proposals.jsonl";
/// [`PROPOSALS_FILE`] once a crashed run's recovery wrote all of them ([`recover_crashed`]).
pub const APPLIED_FILE: &str = "proposals.jsonl.applied";
/// The selected frames in `work` (`frame`, `path`, `width`, `height`, `scene` per line).
pub const FRAMES_FILE: &str = "frames.jsonl";
/// What the run is ([`WorkRecord`]), in `work` beside the proposals.
pub const JOB_FILE: &str = "job.json";
const WORK_RECORD_VERSION: u32 = 1;

/// The part of a labelers run that writing its proposals needs, kept in `work` so a sweep can do
/// it after a crash ([`recover_crashed`]).
#[derive(Debug, Clone, Serialize, serde::Deserialize)]
struct WorkRecord {
    version: u32,
    id: String,
    request: AutolabelRequest,
    dataset_dir: PathBuf,
    classes: Vec<String>,
    /// [`AutolabelJob::labeler`], the frames' marker.
    labeler: String,
}

/// A line of [`FRAMES_FILE`].
#[derive(Debug, serde::Deserialize)]
struct FrameLine {
    frame: String,
    path: PathBuf,
    width: u32,
    height: u32,
    scene: String,
}

/// What [`AutolabelJob::write_proposals`] did.
struct Covered {
    /// Frames the proposals covered.
    frames: usize,
    /// Those of them whose label file has the proposals now.
    labelled: Vec<String>,
    /// Those that could not be used or written.
    failed: BTreeSet<String>,
}

/// What [`recover_crashed`] wrote.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Recovered {
    /// Label files written.
    pub frames_saved: usize,
    /// Frames that could not be used or whose label file could not be written (the folder must
    /// stay).
    pub frames_failed: usize,
    pub first_error: Option<String>,
    /// Frames queued for review.
    pub queued: usize,
    /// Selected frames that are gone since (deleted by retention or by hand): nothing to write, or
    /// written and then not queued.
    pub gone: usize,
}

/// A planned run ([`super::plan_autolabel`]).
#[derive(Clone)]
pub struct AutolabelJob {
    pub id: String,
    pub request: AutolabelRequest,
    pub dataset_dir: PathBuf,
    /// What it means when that folder is not there.
    pub dataset_absent: Absent,
    pub classes: Vec<String>,
    /// Prompt phrases per class.
    pub synonyms: BTreeMap<String, Vec<String>>,
    pub paths: TrainPaths,
    pub platform: Platform,
    pub accelerator: Option<Accelerator>,
    pub timeout: Duration,
    /// `<training dir>/autolabel/<id>`: the frame list and the proposals (deleted at the end,
    /// unless a frame could not be saved).
    pub work: PathBuf,
    pub config: Box<Config>,
    /// The resolved `with_model` ([`models::resolve`]).
    pub model: Option<ModelPlan>,
    /// Detector of `with_model` runs (None: [`super::relabel::LocalDetector`] on the config).
    pub detector: Option<Arc<dyn Detector>>,
    /// Saves the config entry of a local or catalog model (None: the run uses the entry without
    /// saving it, with a warning).
    pub config_writer: Option<Arc<dyn ConfigWriter>>,
    /// The import this run follows ([`super::follow_import`]): it labels that import's frames
    /// once the import is done, and is not run when it failed, was cancelled or wrote no frame.
    pub after: Option<String>,
    /// Steps after a finished run ([`crate::training::finish`]).
    pub finish: Option<crate::training::finish::Finish>,
    /// The memory commit a job can take now ([`crate::training::commit::now`]; tests fake it),
    /// checked before a labelers run's first Python process ([`super::memory::commit_need`]).
    pub headroom: fn() -> Option<crate::training::commit::Headroom>,
}

impl std::fmt::Debug for AutolabelJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AutolabelJob")
            .field("id", &self.id)
            .field("request", &self.request)
            .field("dataset_dir", &self.dataset_dir)
            .field("after", &self.after)
            .field("finish", &self.finish)
            .finish_non_exhaustive()
    }
}

/// The warning of a run's summary when it reopened frames: the review queue gets them back, the
/// export takes reviewed frames only.
pub(super) const REOPENED_WARNING: &str = "reopened frames leave exports until you save them \
                                           again on the Review tab";

/// A selected frame.
#[derive(Debug, Clone)]
struct Selected {
    rel: String,
    jpg: PathBuf,
    scene: String,
    width: u32,
    height: u32,
}

/// What [`AutolabelJob::select`] found.
#[derive(Debug, Default)]
struct Selection {
    /// The frames to label: the first `limit` of those not left out, in queue order.
    frames: Vec<Selected>,
    /// Frames matching the filter, left out or not.
    matched: StatusSplit,
    /// [`Self::frames`] by status.
    taken: StatusSplit,
    /// Of [`Self::frames`], night and IR ones ([`super::night::is_night`]).
    taken_night: usize,
    /// Of [`Self::frames`], the unreviewed ones of a `missing_only` run (last in the list).
    taken_unreviewed: usize,
    /// The frames the model of a `missing_only` run trained and validated on, for the write stage's
    /// own check ([`AutolabelJob::run_model`]).
    seen: Option<super::Seen>,
    /// Left out by the marker.
    skipped_done: usize,
    /// Left out because the model trained on them.
    skipped_trained: usize,
    /// Frames the queue could not read.
    unreadable: u64,
}

/// Failed writes named one by one in [`AutolabelReport::warnings`]; a full disk fails them all.
const MAX_WRITE_WARNINGS: usize = 20;

/// What [`AutolabelJob::write_frame`] does with a frame's updated label file.
#[derive(Debug, Clone, Copy, Default)]
struct FrameWrite {
    /// Write it.
    write: bool,
    /// The boxes changed: queue the frame for review.
    queue: bool,
}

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
    /// A `missing_only` run ([`AutolabelRequest::missing_only`]).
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
    /// A SAM 3 run: its threshold ([`AutolabelRequest::sam3_threshold`]).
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
    /// A labelers run: the enhancement of night and IR frames ([`AutolabelRequest::night_enhance`],
    /// e.g. `clahe`; None = off), recorded so that runs compare.
    pub night_enhance: Option<String>,
    /// A labelers run with MegaDetector: its model ([`night::MDV6_MODEL`]) and threshold.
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
    /// A `missing_only` run on unreviewed frames ([`AutolabelRequest::missing_unreviewed`]): the
    /// unreviewed frames it labelled and the boxes it added there (also in `added`).
    pub unreviewed_frames: usize,
    pub unreviewed_added: usize,
    /// A `missing_only` run: the frames it took of each kind, the reviewed and sent-back ones (up to
    /// `limit`) and the unreviewed ones after them (up to `missing_unreviewed_limit`).
    pub taken_reviewed: usize,
    pub taken_unreviewed: usize,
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
    fn count_night(&mut self, fp: &FrameProposals) {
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
    fn count_labelers(&mut self, a: &triage::LabelersReport) {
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
    fn count_write(&mut self, rel: &str, res: Result<bool>) -> bool {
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
    fn count_relabel(&mut self, t: &triage::RelabelReport) {
        self.added += t.apply.merge.added;
        self.dropped += t.apply.merge.dropped + t.apply.full;
        self.annotated += t.apply.annotated;
        self.class_suggestions += t.apply.class_suggestions;
        self.votes += t.votes;
        self.filtered_closed += t.closed;
        self.disagreements += usize::from(t.disagreement.is_some());
    }

    /// The votes of a labelers or model run, for its summary (empty when it cast none).
    fn votes_note(&self) -> String {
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
    fn labelers_notes(&self) -> String {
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

impl AutolabelJob {
    fn stage_names(&self) -> &'static [&'static str; 5] {
        if self.model.is_some() {
            &MODEL_STAGES
        } else {
            &STAGES
        }
    }

    fn step(&self, report: &mut dyn FnMut(TaskReport<'_>), n: usize, pct: u8, detail: &str) {
        let names = self.stage_names();
        let name = names.get(n.saturating_sub(1)).copied().unwrap_or("");
        stage(report, name, n, names.len(), pct, detail);
    }

    /// The labelers of a labelers-mode run (`mm-gdino-tiny + rfdetr-large + ...`), as recorded
    /// in the report and the frames' `auto_run`. SAM 3 has its own key, so frames only
    /// MM-Grounding-DINO looked at are labelled again by it.
    fn labeler(&self) -> String {
        let r = &self.request;
        [
            r.gdino.map(|g| g.key().to_string()),
            r.sam3.then(|| catalog::SAM3_KEY.to_string()),
            r.rfdetr.then(|| "rfdetr-large".to_string()),
            r.vlm.map(|v| v.key().to_string()),
            r.siglip.then(|| "siglip2-base".to_string()),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" + ")
    }

    /// The size floor now (`collect.size_floor`) and a `width` x `height` frame's size, for the
    /// triage of a frame's boxes ([`triage::FloorAt`]).
    fn floor_at(&self, width: u32, height: u32) -> Option<triage::FloorAt> {
        Some(triage::FloorAt {
            floor: self.config.collect.size_floor,
            width,
            height,
        })
    }

    /// One short name of the run's boxes (`sam3`), for the note of a frame it reopens: the keys
    /// its boxes carry in `labelers`, not [`Self::labeler`]'s list of checkpoints.
    fn short_labeler(&self) -> &'static str {
        let r = &self.request;
        if r.sam3 {
            catalog::SAM3_KEY
        } else if r.gdino.is_some() {
            "gdino"
        } else {
            "rfdetr"
        }
    }

    /// The proposals of a labelers run, flushed by the script frame by frame.
    fn proposals_file(&self) -> PathBuf {
        self.work.join(PROPOSALS_FILE)
    }

    /// What became of the frames [`AutolabelReport::count_write`] could not save and what to do
    /// about them, for the end of an outcome's text (empty when every frame was saved). A run with
    /// a model has no proposals file: those frames have no marker, so the same run looks at them
    /// again.
    fn write_note(&self, rep: &AutolabelReport) -> String {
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
        s.push_str(if self.request.frames.again() {
            " without again=1: it labels only the frames not saved"
        } else {
            ": it labels only the frames not saved"
        });
        s
    }

    /// The error of a run that failed after [`AutolabelReport::frames_saved`] frames went through
    /// the write stage: those are queued for review like a finished run's, and the message says
    /// what is on disk.
    fn failed_run(
        &self,
        e: anyhow::Error,
        total: usize,
        rep: &AutolabelReport,
        changed: &[String],
    ) -> anyhow::Error {
        for w in &rep.warnings {
            tracing::warn!("{w}");
        }
        let saved = rep.frames_saved;
        if saved == 0 {
            return e.context(format!("the auto-labeler failed{}", self.write_note(rep)));
        }
        let queued = append_review(&self.dataset_dir, changed);
        let mut msg = format!(
            "the auto-labeler failed after {saved} of {total} frames; those {saved} were saved \
             ({} queued for review) and ",
            queued.as_ref().map_or(0, Queued::queued)
        );
        msg.push_str(if self.request.frames.again() {
            "a run without again=1 skips them"
        } else {
            "running the same auto-label again labels only the rest"
        });
        match queued {
            Ok(q) => msg.push_str(&gone_note(&q)),
            Err(q) => msg.push_str(&format!(
                "; queueing them for review failed too ({q:#}), so find them with the frame \
                 filters on the Review tab"
            )),
        }
        if rep.reopened > 0 {
            msg.push_str(&format!(
                "; {} frames reopened: {REOPENED_WARNING}",
                rep.reopened
            ));
        }
        msg.push_str(&self.write_note(rep));
        e.context(msg)
    }

    /// The labeler of this run, as the frames' marker holds it.
    fn run_labeler(&self) -> String {
        match &self.model {
            Some(m) => m.labeler(),
            None => self.labeler(),
        }
    }

    /// Fails when the folder this run labels is missing ([`review_folder_problem`]): its drive is
    /// gone, which must not read as "no frame matches".
    pub(super) fn check_folder(&self) -> Result<()> {
        match review_folder_problem(&self.dataset_dir, self.dataset_absent) {
            Some(p) => bail!("{p}"),
            None => Ok(()),
        }
    }

    /// Stage 1: the frames of this run; notes about a model's training record go to `warnings`. The
    /// run and [`Self::preview`] both come here.
    fn select_for_run(&self, warnings: &mut Vec<String>) -> Result<Selection> {
        self.check_folder()?;
        let r = &self.request;
        let seen = match &self.model {
            Some(plan) if r.missing_only => Some(self.seen(plan, warnings)?),
            _ => None,
        };
        let mut sel = self.select(!r.frames.again() && !r.missing_only, seen.as_ref())?;
        sel.seen = seen;
        Ok(sel)
    }

    /// The marker of a frame of `scene` this run writes and skips by: the model's, else the
    /// labelers' with the night extras on night and IR frames ([`night::frame_labeler`]).
    fn marker_for(&self, scene: &str) -> String {
        match &self.model {
            Some(m) => m.labeler(),
            None => night::frame_labeler(&self.labeler(), &self.request, scene),
        }
    }

    /// Every frame of the filter, in queue order, with the filter's `wanted` set as the Review tab
    /// sets it, so `auto=overlaps` selects the same frames here and there. With `skip_done`
    /// (without `again=1`, not `missing_only`) frames are left out whose marker is this run's for
    /// their scene ([`Self::marker_for`]) and covers every class of this run
    /// ([`labels::AutoRun::covers`]; a run for a class it did not look for labels the frame again).
    /// With `seen` (a `missing_only` run) only frames of [`triage::missing_scope`] count, and with
    /// [`super::AutolabelRequest::missing_unreviewed`] those of [`triage::unreviewed_scope`] too;
    /// frames the model trained on are left out, and of the unreviewed ones also those it
    /// validated on. `limit` then counts the reviewed and sent-back frames alone, as before the
    /// unreviewed ones were in scope; those come after them, up to
    /// [`super::AutolabelRequest::missing_unreviewed_limit`]. A marker with more night extras than
    /// this run's covers it ([`night::marker_covers`]). The whole list is walked past `limit`, so the
    /// counts are of the whole filter, not of the frames before the limit was reached.
    fn select(&self, skip_done: bool, seen: Option<&super::Seen>) -> Result<Selection> {
        let f = &self.request.frames;
        let collect = &self.config.collect;
        let mut filters = f.filters()?;
        filters.wanted = Some((collect.classes.clone(), collect.hidden_classes.clone()));
        let built = queue::build(&self.dataset_dir, &filters);
        let mut out = Selection {
            unreadable: built.unreadable,
            ..Selection::default()
        };
        // A `missing_only` run's unreviewed frames, after the others.
        let mut unreviewed_frames = Vec::new();
        for item in built.items {
            let Some(frame) = Frame::resolve(&self.dataset_dir, &item.frame) else {
                continue;
            };
            let Ok(rec) = frame.record() else { continue };
            if !f.accepts_source(rec.source.as_deref()) {
                continue;
            }
            let file = frame.labels().ok().flatten();
            let unreviewed = seen.is_some()
                && self.request.missing_unreviewed
                && triage::unreviewed_scope(file.as_ref());
            if seen.is_some() && !file.as_ref().is_some_and(triage::missing_scope) && !unreviewed {
                continue;
            }
            out.matched.add(item.status);
            if skip_done
                && file.and_then(|x| x.auto_run).is_some_and(|r| {
                    night::marker_covers(&r.labeler, &self.marker_for(&rec.scene))
                        && r.covers(&self.classes)
                })
            {
                out.skipped_done += 1;
                continue;
            }
            if seen.is_some_and(|s| {
                s.train.contains(&item.frame) || (unreviewed && s.valid.contains(&item.frame))
            }) {
                out.skipped_trained += 1;
                continue;
            }
            let full = if unreviewed {
                unreviewed_frames.len() >= self.request.missing_unreviewed_limit
            } else {
                out.frames.len() >= f.limit
            };
            if full {
                continue;
            }
            out.taken.add(item.status);
            out.taken_night += usize::from(night::is_night(&rec.scene));
            let sel = Selected {
                rel: item.frame,
                jpg: frame.jpg,
                scene: rec.scene,
                width: rec.width,
                height: rec.height,
            };
            if unreviewed {
                unreviewed_frames.push(sel);
            } else {
                out.frames.push(sel);
            }
        }
        out.taken_unreviewed = unreviewed_frames.len();
        out.frames.extend(unreviewed_frames);
        Ok(out)
    }

    /// The distinct prompt phrases of the run: the keys of `scripts/autolabel.py`'s
    /// `phrase_to_class`, which folds case and spaces and runs one prompt per key.
    fn phrases(&self) -> usize {
        self.classes
            .iter()
            .filter_map(|c| self.synonyms.get(c))
            .flatten()
            .map(|p| {
                p.split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_lowercase()
            })
            .collect::<BTreeSet<_>>()
            .len()
    }

    /// What this run would do, without doing any of it: stage 1, written nowhere. The frames can
    /// change before a real run; on the same folder its stage 1 finds exactly these.
    pub fn preview(&self) -> Result<AutolabelPreview> {
        let labeler = self.run_labeler();
        let mut notes = Vec::new();
        let sel = self.select_for_run(&mut notes)?;
        let counts = Counts {
            matched: sel.matched,
            taken: sel.taken,
            taken_night: sel.taken_night,
            taken_unreviewed: sel.taken_unreviewed,
            skipped_done: sel.skipped_done,
            skipped_trained: sel.skipped_trained,
            unreadable: sel.unreadable,
        };
        Ok(AutolabelPreview::new(
            &self.request,
            self.dataset_dir.display().to_string(),
            labeler,
            self.phrases(),
            &counts,
            sel.frames.into_iter().map(|s| s.rel).collect(),
            notes,
        ))
    }

    /// The frames a `missing_only` run leaves out ([`super::seen_frames`]; stage 1 comes before
    /// the stage that adds a local model to the config, so its entry is made up here).
    fn seen(&self, plan: &ModelPlan, warnings: &mut Vec<String>) -> Result<super::Seen> {
        let entry = match &plan.target {
            Target::Config { .. } => models::entry_of(&self.config, plan).cloned(),
            Target::Local { path, .. } => Some(ModelConfig {
                name: Some(plan.name.clone()),
                path: path.clone(),
                ..ModelConfig::default()
            }),
            Target::Catalog { .. } => None,
        };
        match entry {
            Some(m) => super::seen_frames(&self.config, &m, warnings),
            None => {
                warnings.push(super::no_training_record(&plan.name));
                Ok(super::Seen::default())
            }
        }
    }

    /// Update one frame's label file (the pre-fill when it has none) under the label write lock
    /// ([`labels::update`]): `update` returns whether to write it and whether the frame changed
    /// for the reviewer (then it is queued for review). Returns whether it wrote. `update` runs
    /// before the write: the caller counts what it did only on `Ok`.
    fn write_frame(
        &self,
        sel: &Selected,
        rep: &mut AutolabelReport,
        changed: &mut Vec<String>,
        update: impl FnOnce(&mut LabelFile) -> FrameWrite,
    ) -> Result<bool> {
        let frame = Frame::resolve(&self.dataset_dir, &sel.rel).ok_or_else(|| {
            anyhow!(if layout::frame_gone(&self.dataset_dir, &sel.rel) {
                "its image or sidecar is gone"
            } else {
                "its image, sidecar or label file cannot be looked at, or is no regular file"
            })
        })?;
        let rec = frame.record()?;
        let mut outcome = FrameWrite::default();
        let mut reopened = false;
        let collect = &self.config.collect;
        let wanted = labels::bulk::Wanted {
            classes: &collect.classes,
            hidden: &collect.hidden_classes,
        };
        let written = labels::update(&frame.labels, |cur| {
            // The pre-fill keeps the whole collect class list (without the hidden classes), not
            // only this run's classes.
            let mut file = cur.unwrap_or_else(|| {
                labels::prefill(&rec, &collect.classes, &collect.hidden_classes)
            });
            let before = file.status;
            outcome = update(&mut file);
            if outcome.write {
                // Pending boxes of unwanted classes (an older pre-fill, a class hidden since):
                // rejected, as the Review tab's class change does.
                labels::bulk::reject_unwanted_proposals(&mut file, &wanted);
            }
            reopened = before != file.status && file.status == labels::Status::Unreviewed;
            Ok(outcome.write.then_some(file))
        })?;
        if written {
            rep.reopened += usize::from(reopened);
            if outcome.queue {
                changed.push(sel.rel.clone());
            }
        }
        Ok(written)
    }

    /// Stage 5 of a labelers run: triage and merge each line of `text` (the script's
    /// `proposals.jsonl`) into its frame's label file, with the marker. `partial`: the script was
    /// stopped, so a last line that does not parse is the one it was writing. The run and
    /// [`recover_crashed`] both come here.
    #[allow(clippy::too_many_arguments)]
    fn write_proposals(
        &self,
        frames: &[Selected],
        text: &str,
        partial: bool,
        labeler: &str,
        spot_memory: &spots::Snapshot,
        rep: &mut AutolabelReport,
        changed: &mut Vec<String>,
        report: &mut dyn FnMut(TaskReport<'_>),
    ) -> Covered {
        let r = &self.request;
        let mut labelled = Vec::new();
        let mut failed = BTreeSet::new();
        let by_rel: BTreeMap<&str, &Selected> =
            frames.iter().map(|f| (f.rel.as_str(), f)).collect();
        let mut done: BTreeSet<&str> = BTreeSet::new();
        let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
        for (i, line) in lines.iter().enumerate() {
            if i % 10 == 0 {
                let pct = u8::try_from(i * 100 / lines.len().max(1)).unwrap_or(100);
                self.step(report, 5, pct, &format!("{i} of {}", lines.len()));
            }
            let fp: FrameProposals = match serde_json::from_str(line) {
                Ok(x) => x,
                // The line the killed script was writing.
                Err(_) if partial && i + 1 == lines.len() => continue,
                Err(e) => {
                    rep.warnings
                        .push(format!("a proposals line does not parse: {e}"));
                    continue;
                }
            };
            let Some(sel) = by_rel.get(fp.frame.as_str()) else {
                rep.warnings
                    .push(format!("{}: not a selected frame; ignored", fp.frame));
                continue;
            };
            done.insert(sel.rel.as_str());
            let out = triage::to_boxes_counted(
                &fp.boxes,
                &self.classes,
                &sel.scene,
                sel.width,
                sel.height,
                r.accept_score,
            );
            rep.dropped_other_class += out.other_class;
            rep.renamed.extend(out.renamed);
            let boxes = out.boxes;
            if !boxes.is_empty() {
                rep.with_boxes += 1;
            }
            rep.proposals += boxes.len();
            for b in &boxes {
                *rep.by_label.entry(b.label.clone()).or_default() += 1;
                match b.auto.triage {
                    Some(Triage::Accept) => rep.accept += 1,
                    _ => rep.review += 1,
                }
                if b.auto.vlm.as_ref().is_some_and(|v| !v.ok) {
                    rep.vlm_objections += 1;
                }
            }
            rep.count_night(&fp);
            // Every frame the labelers returned gets the marker, boxes or not: with the night
            // extras on night and IR frames.
            let marker = labels::AutoRun {
                at: crate::collect::utc_rfc3339(std::time::SystemTime::now()),
                labeler: night::done_labeler(
                    labeler,
                    r,
                    &sel.scene,
                    fp.enhanced,
                    fp.mdv6.is_some(),
                ),
                classes: self.classes.clone(),
            };
            // Decided from the file as it is now: a reviewer may have got to the frame since
            // it was selected.
            let mut applied = None;
            let res = self.write_frame(sel, rep, changed, |file| {
                file.auto_run = Some(marker);
                let memory = spot_memory.of(&sel.rel).map(|memory| triage::FrameSpots {
                    memory,
                    width: sel.width,
                    height: sel.height,
                });
                let floor = self.floor_at(sel.width, sel.height);
                let a = triage::apply_labelers_at(
                    file,
                    boxes,
                    self.short_labeler(),
                    &sel.rel,
                    memory,
                    floor,
                );
                let write = FrameWrite {
                    write: true,
                    queue: a.for_review(),
                };
                applied = Some(a);
                write
            });
            if rep.count_write(&sel.rel, res) {
                labelled.push(sel.rel.clone());
                if let Some(a) = applied {
                    rep.count_labelers(&a);
                }
            } else {
                failed.insert(sel.rel.clone());
            }
        }
        Covered {
            frames: done.len(),
            labelled,
            failed,
        }
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one linear stage machine reads best in one place"
    )]
    fn stages(
        &self,
        ctx: TaskContext<'_>,
        report: &mut dyn FnMut(TaskReport<'_>),
        cancel: &AtomicBool,
        keep_work: &mut bool,
    ) -> Result<TaskOutcome> {
        let started = Instant::now();
        let r = &self.request;
        let mut rep = AutolabelReport::default();

        // 1. Frames.
        self.step(report, 1, 0, &r.frames.describe());
        let labeler = self.run_labeler();
        rep.missing_only = r.missing_only;
        let selection = self.select_for_run(&mut rep.warnings)?;
        for w in &rep.warnings {
            tracing::warn!("{w}");
        }
        if let Some(a) = &self.accelerator {
            for w in super::gpu_notes(r, &self.classes, a) {
                tracing::warn!("auto-label: {w}");
                rep.warnings.push(w);
            }
        }
        let training_notes = rep.warnings.clone();
        let Selection {
            frames,
            skipped_done: skipped,
            skipped_trained,
            taken_unreviewed,
            seen,
            ..
        } = selection;
        rep.skipped_done = skipped;
        rep.skipped_trained = skipped_trained;
        if r.missing_only {
            rep.taken_unreviewed = taken_unreviewed;
            rep.taken_reviewed = frames.len() - taken_unreviewed;
        }
        if frames.is_empty() && r.missing_only {
            bail!(
                "no frame to check for missing labels in {}: {skipped_trained} reviewed frame(s) \
                 matching {} were left out because {labeler} trained on them, and frames not \
                 reviewed or confirmed empty never count; review more frames, or use a model that \
                 did not train on these",
                self.dataset_dir.display(),
                r.frames.describe()
            );
        }
        if frames.is_empty() && skipped > 0 {
            bail!(
                "all {skipped} frame(s) matching {} were auto-labelled by {labeler} for these \
                 classes already; add again=1 to the frame filter (Review tab: tick \"Label \
                 again\") to label them again",
                r.frames.describe()
            );
        }
        if frames.is_empty() {
            if let Some(why) = layout::queue_unread(&self.dataset_dir) {
                bail!(
                    "the review queue could not be read ({why}), so nobody knows whether a frame \
                     matches {}; run it again once the file can be read",
                    r.frames.describe()
                );
            }
            bail!(
                "no frame matches {} in {}; import footage or send frames to review first",
                r.frames.describe(),
                self.dataset_dir.display()
            );
        }
        rep.frames = frames.len();
        self.step(report, 1, 100, &format!("{} frames", frames.len()));
        check(cancel)?;
        // Before the labelers' first Python process (a run with a model labels in this process).
        if let Some(need) = super::memory::commit_need(r, &self.classes) {
            crate::training::commit::gate_task(
                &need,
                (self.headroom)().as_ref(),
                r.ignore_memory_check,
                report,
            )?;
        }
        let _lock =
            crate::resources::export::train::TrainLock::try_acquire(&self.paths.train_lock_file())?;
        let mut changed: Vec<String> = Vec::new();
        // `stopped`: a cancel while labelling with `keep_on_cancel`; the run wrote the
        // `frames_done` frames finished so far.
        let (stopped, frames_done) = if let Some(plan) = &self.model {
            self.run_model(
                plan,
                &frames,
                &labeler,
                seen.as_ref(),
                ctx,
                report,
                cancel,
                &mut rep,
                &mut changed,
            )?
        } else {
            self.run_labelers(
                &frames,
                &labeler,
                ctx,
                report,
                cancel,
                &mut rep,
                &mut changed,
                keep_work,
            )?
        };
        if stopped && frames_done == 0 {
            // Nothing finished: a plain cancel.
            return Err(anyhow!(crate::resources::export::Cancelled));
        }
        rep.cancelled = stopped;
        rep.frames_total = frames.len();
        rep.frames_done = frames_done;
        rep.frames = frames_done;
        *keep_work = rep.frames_failed > 0;
        // A Cancel keeps its outcome: the record of a cancelled task takes no error, and this says
        // what happened to the frames.
        if rep.frames_failed > 0 && rep.frames_saved == 0 && !stopped {
            bail!("{}", self.write_note(&rep).trim_start_matches("; "));
        }
        let queued = append_review(&self.dataset_dir, &changed)
            .context("queueing the labelled frames for review")?;
        rep.sample = changed
            .iter()
            .filter(|rel| !queued.gone.contains(rel))
            .take(20)
            .cloned()
            .collect();
        rep.seconds = (started.elapsed().as_secs_f64() * 10.0).round() / 10.0;
        // The work folder goes in `run`, with the hold on it ([`remove_work`]).
        self.step(report, 5, 100, &format!("{} frames changed", changed.len()));
        let summary = if r.missing_only {
            let mut s = if stopped {
                format!(
                    "stopped by Cancel after {} of {} frames; ",
                    frames_done,
                    frames.len()
                )
            } else {
                String::new()
            };
            s.push_str(&format!(
                "{} frames checked for missing labels by {} on {} ({} reviewed or sent back, {} \
                 unreviewed): {} detections, {} candidate boxes ({} replace automatic rejects), {} \
                 frames reopened; {} detections matched existing boxes, {} of them boxes you \
                 rejected; {} frames left out because the model trained on them",
                rep.frames,
                self.model.as_ref().map_or("?", |m| m.name.as_str()),
                rep.device.as_deref().unwrap_or("?"),
                rep.taken_reviewed,
                rep.taken_unreviewed,
                rep.proposals,
                rep.candidates,
                rep.overwritten,
                rep.reopened,
                rep.dropped,
                rep.dropped_judged,
                rep.skipped_trained
            ));
            if rep.reopened > 0 {
                s.push_str("; ");
                s.push_str(REOPENED_WARNING);
            }
            if rep.unreviewed_frames > 0 {
                s.push_str(&format!(
                    "; on {} unreviewed frames it never trained or validated on, as a labeler: \
                     {} new pending boxes, {} existing boxes gained its vote",
                    rep.unreviewed_frames, rep.unreviewed_added, rep.votes
                ));
            }
            if stopped {
                s.push_str("; run it again to check the rest (it looks at every frame again)");
            }
            for w in &training_notes {
                s.push_str("; ");
                s.push_str(w);
            }
            s
        } else if stopped {
            let n = crate::training::text::thousands;
            format!(
                "stopped by Cancel after {} of {} frames; those {} were saved for review ({} \
                 boxes: {} accept, {} review; {} added to label files; {} frames queued for \
                 review); run the same auto-label again to label the rest (it skips the frames \
                 done)",
                n(frames_done),
                n(frames.len()),
                n(rep.frames_saved),
                n(rep.proposals),
                n(rep.accept),
                n(rep.review),
                n(rep.added),
                n(queued.queued())
            )
        } else if let Some(plan) = &self.model {
            let mut s = format!(
                "{} frames labelled by {} on {}: {} boxes ({} accept, {} review), {} added to \
                 label files, {} matched existing boxes; {} frames disagree with their reviewed \
                 labels; {} frames queued for review",
                rep.frames,
                plan.name,
                rep.device.as_deref().unwrap_or(&plan.device),
                rep.proposals,
                rep.accept,
                rep.review,
                rep.added,
                rep.dropped,
                rep.disagreements,
                queued.queued()
            );
            if rep.dropped_other_class > 0 {
                s.push_str(&format!(
                    "; {} detections of classes outside this run left out",
                    rep.dropped_other_class
                ));
            }
            if rep.filtered_closed > 0 {
                s.push_str(&format!(
                    "; {} detections left out on skipped or confirmed-empty frames",
                    rep.filtered_closed
                ));
            }
            if rep.skipped_done > 0 {
                s.push_str(&format!(
                    "; {} frames skipped (labelled by this model on this device before; again=1 \
                     to redo)",
                    rep.skipped_done
                ));
            }
            s
        } else {
            let mut s = format!(
                "{} frames labelled ({}): {} boxes ({} accept, {} review), {} added to label \
                 files, {} matched existing boxes, {} class suggestions on existing boxes; {} \
                 frames queued for review",
                rep.frames,
                rep.labeler,
                rep.proposals,
                rep.accept,
                rep.review,
                rep.added,
                rep.dropped,
                rep.class_suggestions,
                queued.queued()
            );
            if rep.skipped_done > 0 {
                s.push_str(&format!(
                    "; {} frames skipped (labelled by these labelers before; again=1 to redo)",
                    rep.skipped_done
                ));
            }
            s
        };
        let summary = if self.model.is_none() {
            summary + &rep.labelers_notes()
        } else {
            summary + &rep.votes_note()
        } + &gone_note(&queued)
            + &self.write_note(&rep);
        Ok(TaskOutcome {
            summary,
            result: serde_json::to_value(&rep)?,
        })
    }
}

impl AutolabelJob {
    /// Stages 2 to 5 of a labelers run (no model): the environment, the weights, the script
    /// (`scripts/autolabel.py`) over `frames`, then the triage and the writes of its proposals;
    /// returns whether a cancel stopped the labelling (`keep_on_cancel`) and the frames labelled.
    /// `keep_work` is set when the work folder must stay (proposals that could not be read or
    /// written).
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "the stage machine's state, passed down once; one linear run of the script"
    )]
    fn run_labelers(
        &self,
        frames: &[Selected],
        labeler: &str,
        ctx: TaskContext<'_>,
        report: &mut dyn FnMut(TaskReport<'_>),
        cancel: &AtomicBool,
        rep: &mut AutolabelReport,
        changed: &mut Vec<String>,
        keep_work: &mut bool,
    ) -> Result<(bool, usize)> {
        let r = &self.request;
        rep.labeler = labeler.to_string();
        rep.sam3_threshold = r.sam3.then_some(r.sam3_threshold);
        rep.night_enhance = night::enhancement(r).map(|p| p.to_string());
        rep.mdv6 = r
            .mdv6
            .then(|| format!("{} at {}", night::MDV6_MODEL, r.mdv6_threshold));
        // Read once: every label this run writes would drop a per-frame look's cache. Not for
        // SAM 3: its boxes are always reviewed.
        let spot_memory = if r.sam3 {
            spots::Snapshot::default()
        } else {
            spots::Snapshot::take(&self.dataset_dir, frames.iter().map(|f| f.rel.as_str()))
        };
        for w in &spot_memory.warnings {
            tracing::warn!("{w}");
        }
        rep.warnings.extend(spot_memory.warnings.iter().cloned());
        // 2. Environment.
        let accel = self
            .accelerator
            .as_ref()
            .ok_or_else(|| anyhow!("the auto-labelers need an NVIDIA GPU or Apple silicon"))?;
        rep.device = Some(accel.device_arg());
        pyenv::setup(
            &self.paths,
            self.platform,
            accel,
            ctx.runner,
            ctx.fetcher,
            report,
            (STAGES[1], 2, STAGES.len()),
            cancel,
        )?;
        let (_, script) = crate::resources::export::train::write_task_scripts(&self.paths)?;
        // The script's own tests of its fusion code, and the imports.
        self.step(report, 2, 95, "checking the auto-labeler");
        pyenv::self_check(
            ctx.runner,
            &self.paths,
            self.platform,
            &script,
            report,
            cancel,
        )?;
        check(cancel)?;
        // 3. Weights.
        let res: Vec<&'static Resource> = r.resources();
        let list: Vec<(&'static Resource, PathBuf)> = res
            .iter()
            .map(|x| (*x, pyenv::weights_dir(&self.paths, x)))
            .collect();
        pyenv::check_large(&list, r.allow_large)?;
        pyenv::fetch_missing(
            ctx.fetcher,
            &list,
            report,
            (STAGES[2], 3, STAGES.len()),
            cancel,
        )?;
        check(cancel)?;
        // 4. Label.
        std::fs::create_dir_all(&self.work)
            .with_context(|| format!("creating {}", self.work.display()))?;
        // What a sweep needs to write these proposals if this process dies
        // ([`recover_crashed`]).
        let job_file = self.work.join(JOB_FILE);
        std::fs::write(
            &job_file,
            serde_json::to_vec(&WorkRecord {
                version: WORK_RECORD_VERSION,
                id: self.id.clone(),
                request: self.request.clone(),
                dataset_dir: self.dataset_dir.clone(),
                classes: self.classes.clone(),
                labeler: labeler.to_string(),
            })?,
        )
        .with_context(|| format!("writing {}", job_file.display()))?;
        let list_path = self.work.join(FRAMES_FILE);
        let mut text = String::new();
        for f in frames {
            text.push_str(&serde_json::to_string(&serde_json::json!({
                "frame": f.rel, "path": f.jpg, "width": f.width, "height": f.height,
                "scene": f.scene,
            }))?);
            text.push('\n');
        }
        std::fs::write(&list_path, text)?;
        let syn = self.work.join("synonyms.json");
        std::fs::write(&syn, serde_json::to_vec(&self.synonyms)?)?;
        let cats: BTreeMap<&str, Category> = self
            .classes
            .iter()
            .map(|c| (c.as_str(), Category::of(c)))
            .collect();
        let cat_path = self.work.join("categories.json");
        std::fs::write(&cat_path, serde_json::to_vec(&cats)?)?;
        let out = self.proposals_file();
        let dir_of = |key: &str| -> Result<OsString> {
            let r = list
                .iter()
                .find(|(x, _)| x.id.ends_with(key))
                .ok_or_else(|| anyhow!("internal: {key} not planned"))?;
            Ok(r.1.clone().into_os_string())
        };
        let mut args: Vec<OsString> = vec![
            script.into_os_string(),
            "--frames".into(),
            list_path.into_os_string(),
            "--out".into(),
            out.clone().into_os_string(),
            "--classes".into(),
            serde_json::to_string(&self.classes)?.into(),
            "--synonyms".into(),
            syn.into_os_string(),
            "--categories".into(),
            cat_path.into_os_string(),
            "--device".into(),
            accel.device_arg().into(),
            "--gdino-threshold".into(),
            r.gdino_threshold.to_string().into(),
            "--rfdetr-threshold".into(),
            r.rfdetr_threshold.to_string().into(),
        ];
        if let Some(g) = r.gdino {
            args.push("--gdino".into());
            args.push(dir_of(g.key())?);
        }
        if r.sam3 {
            args.push("--sam3".into());
            args.push(dir_of(catalog::SAM3_KEY)?);
            args.push("--sam3-threshold".into());
            args.push(r.sam3_threshold.to_string().into());
        }
        if r.rfdetr {
            let rf = list
                .iter()
                .find(|(x, _)| x.id == "train-base:rfdetr-large")
                .ok_or_else(|| anyhow!("internal: RF-DETR L not planned"))?;
            let file =
                rf.0.parts
                    .first()
                    .ok_or_else(|| anyhow!("RF-DETR L has no file"))?
                    .file_name;
            args.push("--rfdetr".into());
            args.push(rf.1.join(file).into_os_string());
        }
        if let Some(v) = r.vlm {
            args.push("--vlm".into());
            args.push(dir_of(v.key())?);
            args.push("--vlm-name".into());
            args.push(v.key().into());
            let batch = if r.vlm_batch { super::VLM_BATCH } else { 1 };
            args.push("--vlm-batch".into());
            args.push(batch.to_string().into());
            if let Some(m) = r.vlm_min_score {
                args.push("--vlm-min-score".into());
                args.push(m.to_string().into());
                args.push("--vlm-sample".into());
                args.push(super::VLM_SAMPLE.to_string().into());
            }
        }
        if r.prefetch {
            args.push("--prefetch".into());
        }
        if r.siglip {
            args.push("--siglip".into());
            args.push(dir_of("siglip2-base")?);
        }
        if let Some(p) = night::enhancement(r) {
            args.push("--night-enhance".into());
            args.push(p.to_string().into());
        }
        if r.mdv6 {
            let (res, dir) = list
                .iter()
                .find(|(x, _)| x.model_name() == Some(night::MDV6_MODEL))
                .ok_or_else(|| anyhow!("internal: MegaDetector not planned"))?;
            let file = res
                .parts
                .first()
                .ok_or_else(|| anyhow!("MegaDetector has no file"))?
                .file_name;
            args.push("--mdv6".into());
            args.push(dir.join(file).into_os_string());
            args.push("--mdv6-threshold".into());
            args.push(r.mdv6_threshold.to_string().into());
        }
        let total = frames.len();
        let mut done_ev = None;
        let labelled = pyenv::run_script(
            ctx.runner,
            &self.paths,
            self.platform,
            &self.work,
            self.timeout,
            args,
            "autolabel",
            &mut |ev, report| match ev.get("event").and_then(serde_json::Value::as_str) {
                Some("frame") => {
                    let i = ev
                        .get("index")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0);
                    let pct = u8::try_from(i * 100 / u64::try_from(total.max(1)).unwrap_or(1))
                        .unwrap_or(100);
                    stage(
                        report,
                        STAGES[3],
                        4,
                        STAGES.len(),
                        pct.min(99),
                        &format!("{i} of {total} frames"),
                    );
                }
                Some("model") => stage(
                    report,
                    STAGES[3],
                    4,
                    STAGES.len(),
                    0,
                    &format!(
                        "loaded {}",
                        ev.get("name")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("?")
                    ),
                ),
                Some("done") => done_ev = Some(ev.clone()),
                _ => {}
            },
            report,
            cancel,
        );
        // A cancel kills the script; with `keep_on_cancel` the frames it finished (it
        // flushes `proposals.jsonl` after each) are written below like a finished run's. So
        // are they when it failed, whatever `keep_on_cancel` says: that option is the user's
        // choice about their own Cancel, and nobody chose to lose hours of labelling to a
        // crash. The run is still a failure ([`failed_run`]).
        let (stopped, failure) = match labelled {
            Err(e) if r.keep_on_cancel && is_cancel(&e) => (true, None),
            Err(e) if is_cancel(&e) || (!r.keep_on_cancel && cancelled(cancel)) => {
                return Err(e.context("the auto-labeler failed"));
            }
            Err(e) => (false, Some(e)),
            Ok(()) if r.keep_on_cancel && cancelled(cancel) => (true, None),
            Ok(()) if done_ev.is_none() && !cancelled(cancel) => (
                false,
                Some(anyhow!(
                    "it finished without its summary; the script is damaged"
                )),
            ),
            Ok(()) => (false, None),
        };
        if !stopped && failure.is_none() {
            check(cancel)?;
        }
        // 5. Triage and write (no cancel checks: a stopped run writes what it has).
        let partial = stopped || failure.is_some();
        let text = match std::fs::read_to_string(&out) {
            Ok(t) => t,
            Err(e) => {
                let missing = e.kind() == std::io::ErrorKind::NotFound;
                // Something is there and it could not be read: not this code's to delete.
                *keep_work = !missing;
                match failure {
                    Some(f) => return Err(f.context("the auto-labeler failed")),
                    None if stopped && missing => String::new(),
                    None => {
                        return Err(e).with_context(|| format!("reading {}", out.display()));
                    }
                }
            }
        };
        rep.labeler_ms = labeler_ms(&text);
        let covered = self.write_proposals(
            frames,
            &text,
            partial,
            labeler,
            &spot_memory,
            rep,
            changed,
            report,
        );
        if let Some(e) = failure {
            *keep_work = rep.frames_failed > 0;
            return Err(self.failed_run(e, frames.len(), rep, changed));
        }
        Ok((stopped, covered.frames))
    }

    /// Stages 2 to 5 of a run with a model; returns whether a cancel stopped the labelling
    /// (`keep_on_cancel`) and the frames labelled.
    #[allow(
        clippy::too_many_arguments,
        reason = "the stage machine's state, passed down once"
    )]
    fn run_model(
        &self,
        plan: &ModelPlan,
        frames: &[Selected],
        labeler: &str,
        seen: Option<&super::Seen>,
        ctx: TaskContext<'_>,
        report: &mut dyn FnMut(TaskReport<'_>),
        cancel: &AtomicBool,
        rep: &mut AutolabelReport,
        changed: &mut Vec<String>,
    ) -> Result<(bool, usize)> {
        let r = &self.request;
        rep.labeler = labeler.to_string();
        rep.model = Some(plan.id.clone());
        rep.requested_device = Some(plan.device.clone());
        // 2. Install.
        match (plan.install, plan.resource()) {
            (Some(how), Some(res)) => {
                let msg = self.install(res, how, ctx, report, cancel)?;
                self.step(report, 2, 100, &msg);
                rep.installed = Some(msg);
            }
            _ => self.step(report, 2, 100, "installed"),
        }
        check(cancel)?;
        // 3. Config entry.
        let (config, entry) = self.config_entry(plan, rep)?;
        self.step(
            report,
            3,
            100,
            rep.config_entry.as_deref().unwrap_or("in the config"),
        );
        check(cancel)?;
        // 4. Label.
        let device_text = r.device.as_deref().unwrap_or(&plan.device);
        self.step(
            report,
            4,
            0,
            &format!(
                "running {} on {} frames ({device_text})",
                plan.name,
                frames.len()
            ),
        );
        let images: Vec<Image> = frames
            .iter()
            .map(|f| Image {
                frame: f.rel.clone(),
                path: f.jpg.clone(),
                width: f.width,
                height: f.height,
            })
            .collect();
        let local;
        let det: &dyn Detector = match &self.detector {
            Some(d) => d.as_ref(),
            None => {
                local = super::relabel::LocalDetector {
                    config: config.clone(),
                    runtimes: None,
                    no_cache: false,
                };
                &local
            }
        };
        let dets = det
            .detect(
                &config,
                &entry,
                r.device.as_deref(),
                &images,
                r.threshold,
                cancel,
            )
            .map_err(|e| {
                if entry.family == crate::model::ModelFamilyKind::Auto
                    && e.downcast_ref::<crate::resources::export::Cancelled>()
                        .is_none()
                {
                    e.context(format!(
                        "{} has family auto (detected from its outputs); if that is what \
                         failed, set its family on the Config page (Models card) and run again",
                        plan.name
                    ))
                } else {
                    e
                }
            })?;
        if !dets.device.is_empty() {
            rep.device = Some(dets.device.clone());
        }
        // A cancel with `keep_on_cancel`: the frames the model finished are written below
        // (no cancel checks there), the others are left as they are.
        let stopped = r.keep_on_cancel && (dets.cancelled || cancelled(cancel));
        if dets.cancelled && !stopped {
            return Err(anyhow!(crate::resources::export::Cancelled));
        }
        let todo: Vec<&Selected> = frames
            .iter()
            .filter(|f| !dets.cancelled || dets.frames.contains_key(&f.rel))
            .collect();
        self.step(report, 4, 100, &format!("{}: done", plan.name));
        if !stopped {
            check(cancel)?;
        }
        // 5. Map, triage, merge; every frame gets the marker.
        for (i, f) in todo.iter().copied().enumerate() {
            if i % 10 == 0 {
                let pct = u8::try_from(i * 100 / todo.len().max(1)).unwrap_or(100);
                self.step(report, 5, pct, &format!("{i} of {}", todo.len()));
            }
            let d = dets.frames.get(&f.rel).cloned().unwrap_or_default();
            let run = triage::ModelRun {
                model: &plan.name,
                classes: &self.classes,
                scene: &f.scene,
                accept_score: r.model_accept_score,
            };
            let out = triage::model_boxes(&d, &run, f.width, f.height);
            rep.dropped_other_class += out.other_class;
            rep.renamed.extend(out.renamed);
            if !out.boxes.is_empty() {
                rep.with_boxes += 1;
            }
            rep.proposals += out.boxes.len();
            for b in &out.boxes {
                *rep.by_label.entry(b.label.clone()).or_default() += 1;
                match b.auto.triage {
                    Some(Triage::Accept) => rep.accept += 1,
                    _ => rep.review += 1,
                }
            }
            if r.missing_only {
                // The scope is checked again under the write lock: the reviewer may have changed
                // the frame while the model ran. A reviewed (or sent back) frame takes
                // [`triage::apply_missing`]; an unreviewed one, with `missing_unreviewed`, the
                // model as a labeler (its boxes and votes, no marker); anything else nothing.
                let mut applied = None;
                let mut as_labeler = None;
                let floor = self.floor_at(f.width, f.height);
                let res = self.write_frame(f, rep, changed, |file| {
                    if triage::missing_scope(file) {
                        let m = triage::apply_missing(file, out.boxes, &plan.name);
                        applied = Some(m);
                        let gained = m.candidates() > 0;
                        return FrameWrite {
                            write: gained,
                            queue: gained,
                        };
                    }
                    // Checked again here, not only at selection: a reviewed frame the model
                    // validated on, reopened while it ran, must not take the unreviewed path.
                    let saw =
                        seen.is_some_and(|s| s.train.contains(&f.rel) || s.valid.contains(&f.rel));
                    if saw || !(r.missing_unreviewed && triage::unreviewed_scope(Some(file))) {
                        return FrameWrite::default();
                    }
                    let t = triage::apply_relabel_at(
                        file,
                        &d,
                        out.boxes,
                        &plan.name,
                        &self.classes,
                        floor,
                    );
                    let a = &t.apply;
                    let queue = a.for_review();
                    let write = FrameWrite {
                        write: queue || t.votes > 0,
                        queue,
                    };
                    as_labeler = Some(t);
                    write
                });
                if rep.count_write(&f.rel, res) {
                    if let Some(m) = applied {
                        rep.added += m.added;
                        rep.overwritten += m.overwritten;
                        rep.candidates += m.candidates();
                        rep.dropped += m.covered + m.judged + m.full;
                        rep.dropped_judged += m.judged;
                    }
                    if let Some(t) = as_labeler {
                        rep.unreviewed_frames += 1;
                        rep.unreviewed_added += t.apply.merge.added;
                        rep.count_relabel(&t);
                    }
                }
                continue;
            }
            let marker = labels::AutoRun {
                at: crate::collect::utc_rfc3339(std::time::SystemTime::now()),
                labeler: labeler.to_string(),
                classes: self.classes.clone(),
            };
            let mut applied = None;
            let res = self.write_frame(f, rep, changed, |file| {
                file.auto_run = Some(marker);
                let floor = self.floor_at(f.width, f.height);
                let t =
                    triage::apply_relabel_at(file, &d, out.boxes, &plan.name, &self.classes, floor);
                let a = &t.apply;
                let write = FrameWrite {
                    write: true,
                    // A vote is no change for a reviewer: it does not queue the frame.
                    queue: a.for_review() || t.disagreement.is_some(),
                };
                applied = Some(t);
                write
            });
            if rep.count_write(&f.rel, res)
                && let Some(t) = applied
            {
                rep.count_relabel(&t);
            }
        }
        Ok((stopped, todo.len()))
    }

    /// Download or export catalog model `res` into the models folder (stage 2); the export
    /// toolchain's own stages show as the detail.
    fn install(
        &self,
        res: &'static Resource,
        how: Install,
        ctx: TaskContext<'_>,
        report: &mut dyn FnMut(TaskReport<'_>),
        cancel: &AtomicBool,
    ) -> Result<String> {
        let config = &self.config;
        if models::catalog_installed(config, res) {
            return Ok(format!("{} is installed", res.title));
        }
        match how {
            Install::Download => {
                let dir = crate::resources::status::target_dir(config, res);
                self.step(report, 2, 0, &format!("downloading {}", res.describe()));
                let mut last = 255u8;
                ctx.fetcher
                    .fetch(
                        res,
                        &dir,
                        &mut |bytes, total| {
                            let pct = u8::try_from(bytes.saturating_mul(100) / total.max(1))
                                .unwrap_or(100)
                                .min(99);
                            if pct != last {
                                last = pct;
                                self.step(
                                    report,
                                    2,
                                    pct,
                                    &format!(
                                        "downloading {}: {} of {} MB",
                                        res.title,
                                        mb(bytes),
                                        mb(total)
                                    ),
                                );
                            }
                        },
                        cancel,
                    )
                    .with_context(|| format!("downloading {}", res.title))?;
                if !models::catalog_installed(config, res) {
                    bail!(
                        "{} was downloaded but its files are not in {}; check the Resources \
                         card",
                        res.title,
                        dir.display()
                    );
                }
                Ok(format!(
                    "downloaded {} into {}",
                    res.describe(),
                    dir.display()
                ))
            }
            Install::Export => {
                if res.kind != ResourceKind::ExportModel {
                    bail!("internal: {} is not exported", res.id);
                }
                let mut job = crate::resources::export::ExportJob::new(
                    res,
                    crate::resources::export::Paths::for_config(config),
                );
                job.platform = self.platform;
                let name = res.model_name().unwrap_or(res.id);
                let mut on = |p: crate::resources::export::Progress<'_>| match p {
                    crate::resources::export::Progress::Stage {
                        stage: st,
                        percent,
                        detail,
                    } => self.step(
                        report,
                        2,
                        st.overall(percent).min(99),
                        &format!(
                            "exporting {name}: {} ({}/{}){}",
                            st.label(),
                            st.number(),
                            crate::resources::export::Stage::ALL.len(),
                            if detail.is_empty() {
                                String::new()
                            } else {
                                format!(": {detail}")
                            }
                        ),
                    ),
                    crate::resources::export::Progress::Line { line, .. } => {
                        report(TaskReport::Line(line));
                    }
                };
                let out = crate::resources::export::run_export(
                    &job,
                    ctx.runner,
                    ctx.fetcher,
                    &mut on,
                    cancel,
                )
                .map_err(|e| {
                    if e.cancelled {
                        anyhow!(crate::resources::export::Cancelled)
                    } else {
                        anyhow!(
                            "export of {name} failed{}: {}",
                            e.stage
                                .map(|s| format!(" while {}", s.label()))
                                .unwrap_or_default(),
                            e.message
                        )
                    }
                })?;
                Ok(format!(
                    "exported {name} ({}) to {}",
                    res.license,
                    out.onnx.display()
                ))
            }
        }
    }

    /// The config and entry the run uses (stage 3): a configured model's, else the model added
    /// disabled through the writer (without one, to this run's copy only).
    fn config_entry(
        &self,
        plan: &ModelPlan,
        rep: &mut AutolabelReport,
    ) -> Result<(Config, ModelConfig)> {
        let config = match &plan.target {
            Target::Config { .. } => (*self.config).clone(),
            Target::Local { .. } | Target::Catalog { .. } => {
                let mut msg = String::new();
                let mut edit = |c: &mut Config| -> Result<()> {
                    msg = models::add_disabled(c, plan)?;
                    Ok(())
                };
                match &self.config_writer {
                    Some(w) => {
                        let (c, saved) = w.update(&mut edit)?;
                        rep.config_entry = Some(format!("{msg}; {saved}"));
                        c
                    }
                    None => {
                        let mut c = (*self.config).clone();
                        edit(&mut c)?;
                        rep.warnings.push(format!(
                            "{} was not saved to the config file (this run only)",
                            plan.name
                        ));
                        rep.config_entry = Some(msg);
                        c
                    }
                }
            }
        };
        let entry = models::entry_of(&config, plan).cloned().ok_or_else(|| {
            anyhow!(
                "{} is not in the config (any more); choose the model again on the Auto-label \
                 tab",
                plan.name
            )
        })?;
        Ok((config, entry))
    }
}

impl Task for AutolabelJob {
    fn id(&self) -> &str {
        &self.id
    }
    fn kind(&self) -> TaskKind {
        TaskKind::Autolabel
    }
    fn uses(&self) -> Vec<String> {
        if self.request.sam3 {
            vec![catalog::SAM3_ID.to_string()]
        } else {
            Vec::new()
        }
    }
    fn title(&self) -> String {
        // A run after an import names it instead of its frame filter.
        let frames = match &self.after {
            Some(id) => format!("import {id}"),
            None => self.request.frames.describe(),
        };
        match (&self.model, &self.after) {
            (Some(m), _) if self.request.missing_only => {
                format!(
                    "find missing labels with {} on {} ({frames})",
                    m.name, m.device
                )
            }
            (Some(m), _) => format!("label with {} on {} ({frames})", m.name, m.device),
            (None, Some(_)) => match (&self.request.gpu, &self.accelerator) {
                (Some(_), Some(a)) => {
                    format!("auto-label of {frames} on {}", a.device_arg())
                }
                _ => format!("auto-label of {frames}"),
            },
            // A chosen GPU is named (the automatic pick is the page's "PyTorch on ...").
            (None, None) => match (&self.request.gpu, &self.accelerator) {
                (Some(_), Some(a)) => format!("auto-label on {} ({frames})", a.device_arg()),
                _ => format!("auto-label ({frames})"),
            },
        }
    }
    fn steps(&self) -> usize {
        self.stage_names().len()
    }
    fn run(
        &self,
        ctx: TaskContext<'_>,
        report: &mut dyn FnMut(TaskReport<'_>),
        cancel: &AtomicBool,
    ) -> Result<TaskOutcome> {
        // Until this returns, a storage sweep leaves `work` alone; after a crash it writes the
        // finished proposals and removes it ([`crate::storage::sweep`]).
        let busy = crate::storage::Busy::hold(&self.work);
        let mut keep_work = false;
        let mut overridden = false;
        let r = self.stages(
            ctx,
            &mut |p| {
                crate::training::commit::watch(&p, &mut overridden);
                report(p);
            },
            cancel,
            &mut keep_work,
        );
        if keep_work {
            drop(busy);
        } else {
            remove_work(busy, &self.work);
        }
        let mut out = crate::training::commit::noted(r, overridden)?;
        if let Some(fin) = self.finish.as_ref().filter(|f| !f.is_empty())
            && !cancelled(cancel)
            && out.result.get("cancelled") != Some(&serde_json::Value::Bool(true))
        {
            let scope = self.request.frames.import().filter(|i| *i != "any");
            let collect = &self.config.collect;
            let lines = fin.apply(
                &self.dataset_dir,
                scope,
                &collect.classes,
                &collect.hidden_classes,
            );
            crate::training::finish::append(&mut out, lines);
        }
        Ok(out)
    }
    fn after(&self) -> Option<&str> {
        self.after.as_deref()
    }
    fn skip_reason(&self, dep: &TaskRecord) -> Option<String> {
        crate::training::task::default_skip_reason(dep).or_else(|| {
            let frames = dep.result.as_ref().and_then(|r| r.get("frames"));
            (frames.and_then(serde_json::Value::as_u64) == Some(0))
                .then(|| super::NO_NEW_FRAMES.to_string())
        })
    }
}

/// Remove the work folder `work` of a run that ended, `busy` its hold. Its proposals go first: once
/// they are gone, a folder that cannot be removed (a file still open) keeps its marker, unlocked,
/// and the next storage sweep only removes it ([`crate::storage::Busy::finish_removing`]). While
/// they cannot be removed, that sweep would write them again (they were written already, or the run
/// chose to drop them), so the folder then ends as before: marker deleted, the folder listed
/// as kept on the Storage card until it is removed by hand.
fn remove_work(busy: crate::storage::Busy, work: &std::path::Path) {
    let proposals = work.join(PROPOSALS_FILE);
    match std::fs::remove_file(&proposals) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            tracing::warn!(
                "auto-label: could not remove {} ({e}); its work folder stays until it is \
                 removed by hand (the storage sweep would write these proposals again)",
                proposals.display()
            );
            if let Err(e) = crate::resources::manager::remove_any(work) {
                tracing::warn!("auto-label: {e:#}");
            }
            drop(busy);
            return;
        }
    }
    busy.finish_removing();
}

/// Whether a labelers run left something for a reviewer on the frame of `file`: it is unreviewed, with
/// a box a labeler found or confirmed that no person decided. One a rule accepted or dismissed counts
/// (a parked car, a low score), as a run queues those frames too ([`triage::LabelersReport::for_review`]).
/// It is read from the file alone, so it holds whichever call wrote it.
fn has_undecided_find(file: &LabelFile) -> bool {
    let undecided = |b: &labels::LabelBox| !b.auto.is_empty() && !b.has_human_decision();
    file.status == Status::Unreviewed && file.boxes.iter().any(undecided)
}

/// The frame of a line of [`PROPOSALS_FILE`], when it parses.
fn proposal_frame(line: &str) -> Option<String> {
    serde_json::from_str::<FrameProposals>(line)
        .ok()
        .map(|p| p.frame)
}

/// The lines of `text` ([`PROPOSALS_FILE`]) of the frames `rels`.
fn lines_for(text: &str, rels: &BTreeSet<String>) -> String {
    text.lines()
        .filter(|line| proposal_frame(line).is_some_and(|f| rels.contains(&f)))
        .map(|line| format!("{line}\n"))
        .collect()
}

/// Write the finished proposals of the labelers run whose process died, from its `work` folder:
/// the frames' label files get them through the run's own write stage, markers included, as a
/// Cancel does. The config gives the current class lists (the run's own classes are in the record).
///
/// Queued for review is then every frame written with a find for a reviewer ([`has_undecided_find`]),
/// not only those this call changed: the crashed run, or a recovery that could not queue, may have
/// written a frame before. One a person reviewed meanwhile is not queued.
///
/// Frames certainly gone since ([`layout::frame_gone`]) are counted, not failed; any other frame that
/// cannot be used is a failed one, and so is one that a damaged [`FRAMES_FILE`] lost. Err when the
/// folder holds no readable record, proposals or list of frames, or the folder under review is not
/// available or holds no scene folder (an unmounted drive or share, whose empty mount point may be
/// there, would otherwise read as every frame gone). The sweep keeps the folder then, as with a failed
/// frame.
///
/// No frame is written again once it is written and queued, whatever a person or a newer run saved on
/// it since: the proposals are renamed to [`APPLIED_FILE`], or, while some frames failed, replaced by
/// the lines of those.
pub fn recover_crashed(work: &std::path::Path, config: &Config) -> Result<Recovered> {
    if !work.join(PROPOSALS_FILE).exists() && work.join(APPLIED_FILE).is_file() {
        return Ok(Recovered::default());
    }
    let job_file = work.join(JOB_FILE);
    let rec: WorkRecord = serde_json::from_slice(
        &std::fs::read(&job_file).with_context(|| format!("reading {}", job_file.display()))?,
    )
    .with_context(|| format!("reading {}", job_file.display()))?;
    if rec.version != WORK_RECORD_VERSION {
        bail!(
            "{} is of another version ({}); delete the folder by hand",
            job_file.display(),
            rec.version
        );
    }
    // The run labelled frames in it: not there is missing, whatever the config says of it now.
    if let Some(why) = review_folder_problem(&rec.dataset_dir, Absent::Never) {
        bail!("{why}");
    }
    let frames_file = work.join(FRAMES_FILE);
    let list = layout::read_lines::<FrameLine>(&frames_file);
    if let Some(e) = list.failed {
        bail!("reading {e}");
    }
    let proposals = work.join(PROPOSALS_FILE);
    let text = std::fs::read_to_string(&proposals)
        .with_context(|| format!("reading {}", proposals.display()))?;
    if !text.trim().is_empty() && list.lines.is_empty() {
        bail!(
            "{}, the list of its frames, is missing or empty, or has no readable line",
            frames_file.display()
        );
    }
    let listed: BTreeSet<String> = list.lines.iter().map(|f| f.frame.clone()).collect();
    let mut out = Recovered::default();
    let frames: Vec<Selected> = list
        .lines
        .into_iter()
        .filter(|f| {
            let gone = layout::frame_gone(&rec.dataset_dir, &f.frame);
            out.gone += usize::from(gone);
            !gone
        })
        .map(|f| Selected {
            rel: f.frame,
            jpg: f.path,
            scene: f.scene,
            width: f.width,
            height: f.height,
        })
        .collect();
    // After the look at the frames: the drive may have gone in between.
    let scenes = layout::SCENES;
    if out.gone > 0 && !scenes.iter().any(|s| rec.dataset_dir.join(s).is_dir()) {
        bail!(
            "{} holds no scene folder ({}): the drive it is on may not be mounted",
            rec.dataset_dir.display(),
            scenes.join(", ")
        );
    }
    let job = AutolabelJob {
        id: rec.id,
        synonyms: BTreeMap::new(),
        paths: TrainPaths::for_config(config),
        platform: Platform::current(),
        accelerator: None,
        timeout: Duration::ZERO,
        work: work.to_path_buf(),
        config: Box::new(config.clone()),
        model: None,
        detector: None,
        config_writer: None,
        after: None,
        finish: None,
        headroom: crate::training::commit::now,
        request: rec.request,
        dataset_dir: rec.dataset_dir,
        dataset_absent: Absent::Never,
        classes: rec.classes,
    };
    let spot_memory = if job.request.sam3 {
        spots::Snapshot::default()
    } else {
        spots::Snapshot::take(&job.dataset_dir, frames.iter().map(|f| f.rel.as_str()))
    };
    let mut rep = AutolabelReport::default();
    let mut covered = job.write_proposals(
        &frames,
        &text,
        true,
        &rec.labeler,
        &spot_memory,
        &mut rep,
        &mut Vec::new(),
        &mut |_| {},
    );
    // Without their size and scene they cannot be triaged.
    for frame in text.lines().filter_map(proposal_frame) {
        if !listed.contains(&frame) && covered.failed.insert(frame.clone()) {
            let why = anyhow!(
                "is not in {}, which is damaged or cut short",
                frames_file.display()
            );
            rep.count_write(&frame, Err(why));
        }
    }
    let mut waiting = Vec::new();
    for rel in covered.labelled {
        let read = Frame::resolve(&job.dataset_dir, &rel).map(|f| f.labels());
        match read {
            Some(Ok(file)) if !file.as_ref().is_some_and(has_undecided_find) => {}
            Some(Err(e)) => {
                rep.count_write(&rel, Err(e.context("read again to queue it")));
                covered.failed.insert(rel);
            }
            // Deleted since it was written, or cannot be used: `append_review` tells which.
            Some(Ok(_)) | None => waiting.push(rel),
        }
    }
    out.frames_saved = rep.frames_saved;
    out.frames_failed = rep.frames_failed;
    out.first_error = rep.first_write_error;
    let queued = append_review(&job.dataset_dir, &waiting)
        .context("queueing the labelled frames for review")?;
    out.queued = queued.added;
    out.gone += queued.gone.len();
    let marked = if covered.failed.is_empty() {
        std::fs::rename(&proposals, work.join(APPLIED_FILE))
    } else {
        crate::fsx::write_atomic(&proposals, lines_for(&text, &covered.failed).as_bytes())
    };
    if let Err(e) = marked {
        tracing::warn!(
            "auto-label: wrote the proposals of {} but could not mark them written ({e}); if its \
             folder stays, the next storage sweep writes them again",
            work.display()
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
