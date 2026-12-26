//! The auto-label stage machine ([`AutolabelJob`], run on the training queue as a [`Task`]):
//! select the frames (the Review queue's order and filters) -> set up the training environment
//! -> download the labelers (MM-Grounding-DINO, RF-DETR L, Qwen3-VL, SigLIP 2; SHA-256 pinned) ->
//! label (`scripts/autolabel.py`, `@autolabel` events, proposals as JSONL) -> triage and merge
//! into the label files (`write` and `model`, with [`super::triage`]; every labelled frame gets an `auto_run`
//! marker, so a later run of the same labelers skips it unless `again=1`) and queue the changed
//! frames for review (stages 2 to 5: `AutolabelJob::run_labelers`). With
//! `with_model` the stages are [`MODEL_STAGES`]: select the frames -> install the model (a
//! catalog model not on disk yet: downloaded, or exported with the export toolchain) -> add it
//! to the config disabled (a local or catalog model, through the [`ConfigWriter`]) -> label with
//! the service's own pipeline ([`super::relabel`]) -> map, triage and merge
//! ([`super::triage::model_boxes`], [`super::triage::apply_relabel`], which also records the model
//! as a labeler on the boxes it found again; `AutolabelJob::run_model`); every frame it looked at
//! gets the `model:<name>@<device>` marker. A `missing_only` run differs in two places: stage 1
//! keeps the frames of [`super::triage::missing_scope`] the model did not train on
//! ([`super::trained_frames`]) and stage 5 writes [`super::triage::apply_missing`] to the frames
//! that gain a box, and nothing else: no marker (it is one slot, and every reviewed frame holds the
//! labelers'; several models run in turn, and a rerun re-detects and relies on the pending boxes to
//! add nothing twice). With `missing_unreviewed` it also takes unreviewed frames the model never
//! trained or validated on, after the reviewed ones (which keep `limit`) and up to their own cap,
//! and labels them as one more labeler ([`super::triage::apply_relabel_at`], no marker); the write
//! checks the model's frames again, so a frame reopened while the model ran cannot slip in. A
//! labelers run writes the night extras into a frame's marker as the script reports it ran them
//! ([`super::night::done_labeler`]).
//!
//! A cancel while labelling with [`AutolabelRequest::keep_on_cancel`] (the default) is not a
//! failure: the frames finished so far (the script's flushed `proposals.jsonl`, the model's
//! finished frames) go through the same triage and write stage, markers included, and the run
//! returns `Ok` with a "stopped after" summary (the service's stop comes the same way, so the text
//! names no cause); a rerun skips them by their marker. A labelers
//! run that fails writes its finished frames the same way, then still fails, saying how many it
//! saved ([`AutolabelJob::failed_run`]). A labelers run writes through
//! [`super::triage::apply_labelers`], decided per frame under the label write lock, so reviewed
//! frames only reopen for confident new objects and their decided boxes change by nothing but
//! votes.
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
//!
//! This file has the job, its stages in order (`AutolabelJob::stages`, with the summary) and the
//! end of its work folder. The parts:
//! - `select`: stage 1, the frames of a run, and the preview;
//! - `labelers`: stages 2 to 5 of a labelers run;
//! - `model`: stages 2 to 5 of a run with a model;
//! - `write`: one frame's label file, and the proposals of a labelers run into theirs;
//! - `report`: what a run counts ([`AutolabelReport`]) and the texts made of it;
//! - `recover`: the proposals of a run whose process died ([`recover_crashed`]).

use super::AutolabelRequest;
use super::models::{ConfigWriter, ModelPlan};
use super::relabel::Detector;
use crate::collect::config::Absent;
use crate::collect::layout::{self, append_review};
use crate::config::Config;
use crate::resources::catalog::{self, Platform};
use crate::resources::export::train::TrainPaths;
use crate::training::capability::Accelerator;
use crate::training::pyenv::{check, stage};
use crate::training::task::{Task, TaskContext, TaskKind, TaskOutcome, TaskRecord, TaskReport};
use anyhow::{Result, anyhow, bail};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

mod labelers;
mod model;
mod recover;
mod report;
mod select;
mod write;

pub use recover::{Recovered, recover_crashed};
pub(super) use report::REOPENED_WARNING;
pub use report::{AutolabelReport, LabelerMs, labeler_ms};
use report::{gone_note, no_result_text};
use select::Selection;

/// Stages of a run.
pub const STAGES: [&str; 5] = [
    "selecting frames",
    "setting up the training environment",
    "downloading the labelers",
    "labelling",
    "writing labels",
];

/// Stages of a run with a model.
pub const MODEL_STAGES: [&str; 5] = [
    "selecting frames",
    "installing the model",
    "adding the model to the config",
    "labelling",
    "writing labels",
];

fn cancelled(cancel: &AtomicBool) -> bool {
    cancel.load(std::sync::atomic::Ordering::Relaxed)
}

/// The labelers' proposals in `work`, one flushed JSONL line per finished frame.
pub const PROPOSALS_FILE: &str = "proposals.jsonl";
/// [`PROPOSALS_FILE`] once a crashed run's recovery wrote all of them ([`recover_crashed`]).
pub const APPLIED_FILE: &str = "proposals.jsonl.applied";
/// The selected frames in `work` (`frame`, `path`, `width`, `height`, `scene` per line).
pub const FRAMES_FILE: &str = "frames.jsonl";
/// What the run is ([`WorkRecord`](recover::WorkRecord)), in `work` beside the proposals.
pub const JOB_FILE: &str = "job.json";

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
    /// The resolved `with_model` ([`super::models::resolve`]).
    pub model: Option<ModelPlan>,
    /// Detector of `with_model` runs (None: [`super::relabel::LocalDetector`] on the config).
    pub detector: Option<Arc<dyn Detector>>,
    /// Saves the config entry of a local or catalog model (None: the run uses the entry without
    /// saving it, with a warning).
    pub config_writer: Option<Arc<dyn ConfigWriter>>,
    /// The import this run follows ([`super::plan::follow_import`]): it labels that import's frames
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

    /// The labeler of this run, as the frames' marker holds it.
    fn run_labeler(&self) -> String {
        match &self.model {
            Some(m) => m.labeler(),
            None => self.labeler(),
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
            unreadable,
            ..
        } = selection;
        // Not in `training_notes`: the summary's end says it, whatever the run.
        let unread = super::preview::unread_text(unreadable);
        if let Some(w) = &unread {
            tracing::warn!("auto-label: {w}");
            rep.warnings.push(w.clone());
        }
        let unread = unread.map(|w| format!("; {w}")).unwrap_or_default();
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
                 did not train on these{unread}",
                self.dataset_dir.display(),
                r.frames.describe()
            );
        }
        if frames.is_empty() && skipped > 0 {
            bail!(
                "all {skipped} frame(s) matching {} were auto-labelled by {labeler} for these \
                 classes already; add again=1 to the frame filter (Review tab: tick \"Label \
                 again\") to label them again{unread}",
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
                "no frame matches {} in {}; import footage or send frames to review first{unread}",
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
        // `stopped`: a cancel while labelling with `keep_on_cancel`; the run wrote the frames
        // finished so far, all but those `without` a result.
        let (stopped, without) = if let Some(plan) = &self.model {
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
        let frames_done = frames.len() - without.len();
        if stopped && frames_done == 0 {
            // Nothing finished: a plain cancel.
            return Err(anyhow!(crate::resources::export::Cancelled));
        }
        if frames_done == 0 {
            // Every image gone at once is most likely the drive: that sentence says what to do.
            self.check_folder()?;
            bail!("{}", no_result_text(&without, frames.len()));
        }
        // A stopped run counts what it did not get to in its own words.
        rep.frames_no_result = if stopped { 0 } else { without.len() };
        let no_result = if rep.frames_no_result > 0 {
            let text = no_result_text(&without, frames.len());
            self.say(&text, &mut rep, report);
            format!("; {text}")
        } else {
            String::new()
        };
        rep.cancelled = stopped;
        rep.frames_total = frames.len();
        rep.frames_done = frames_done;
        rep.frames = frames_done;
        *keep_work = rep.frames_failed > 0;
        // A Cancel keeps its outcome: the record of a cancelled task takes no error, and this says
        // what happened to the frames.
        if rep.frames_failed > 0 && !stopped {
            if let Some(why) = self.folder_went(&rep) {
                bail!("{why}");
            }
            if rep.frames_saved == 0 {
                bail!("{}", self.write_note(&rep).trim_start_matches("; "));
            }
        }
        let (queued, not_queued) = match append_review(&self.dataset_dir, &changed) {
            Ok(q) => (q, String::new()),
            Err(e) => {
                let (what, them) = match rep.frames_saved {
                    1 => ("1 frame was".to_string(), "it"),
                    n => (format!("{n} frames were"), "them"),
                };
                let why = format!(
                    "{what} labelled and saved, but queueing {them} for review failed: find {them} \
                     with the frame filters on the Review tab"
                );
                // A cancelled task's record takes no error: its summary says it.
                if !stopped && !cancelled(cancel) {
                    let more = rep.reopened_note() + &self.write_note(&rep);
                    return Err(e.context(format!("{why}{more}")));
                }
                let text = format!("{why} ({e:#})");
                self.say(&text, &mut rep, report);
                (layout::Queued::default(), format!("; {text}"))
            }
        };
        rep.sample = changed
            .iter()
            .filter(|rel| !queued.gone.contains(rel))
            .take(20)
            .cloned()
            .collect();
        rep.seconds = (started.elapsed().as_secs_f64() * 10.0).round() / 10.0;
        // The work folder goes in `run`, with the hold on it ([`remove_work`]).
        self.step(report, 5, 100, &format!("{} frames changed", changed.len()));
        // The folder can only be gone here after a Cancel.
        let went = self.folder_went(&rep);
        // After a failed write its own text says to run again.
        let run_again = stopped && rep.frames_failed == 0;
        let summary = if r.missing_only {
            // The kinds of the frames checked: those with a result (the reviewed ones come first).
            let without: BTreeSet<&str> = without.iter().map(String::as_str).collect();
            let unreviewed = frames
                .iter()
                .skip(rep.taken_reviewed)
                .filter(|f| !without.contains(f.rel.as_str()))
                .count();
            let mut s = if stopped {
                format!("stopped after {} of {} frames; ", frames_done, frames.len())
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
                rep.frames - unreviewed,
                unreviewed,
                rep.proposals,
                rep.candidates,
                rep.overwritten,
                rep.reopened,
                rep.dropped,
                rep.dropped_judged,
                rep.skipped_trained
            ));
            // `went` says it too.
            if rep.reopened > 0 && went.is_none() {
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
            if run_again {
                s.push_str("; run it again to check the rest (it looks at every frame again)");
            }
            for w in &training_notes {
                s.push_str("; ");
                s.push_str(w);
            }
            s
        } else if stopped {
            let n = crate::training::text::thousands;
            let mut s = format!(
                "stopped after {} of {} frames; those {} were saved for review ({} \
                 boxes: {} accept, {} review; {} added to label files; {} frames queued for \
                 review)",
                n(frames_done),
                n(frames.len()),
                n(rep.frames_saved),
                n(rep.proposals),
                n(rep.accept),
                n(rep.review),
                n(rep.added),
                n(queued.queued())
            );
            if run_again {
                s.push_str("; run the same auto-label again to label the rest");
                s.push_str(self.what_again_does());
            }
            s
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
        } + &no_result
            + &unread
            + &gone_note(&queued)
            + &match went {
                Some(why) => format!(". {why}"),
                None => not_queued + &self.write_note(&rep),
            };
        Ok(TaskOutcome {
            summary,
            result: serde_json::to_value(&rep)?,
        })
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
        let r = crate::training::commit::noting(report, |report| {
            self.stages(ctx, report, cancel, &mut keep_work)
        });
        if keep_work {
            drop(busy);
        } else {
            remove_work(busy, &self.work);
        }
        let mut out = r?;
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

#[cfg(test)]
mod tests;
