//! The proposals of a labelers run whose process died ([`recover_crashed`], called by the storage
//! sweep), and the record of the run in its work folder that makes this possible ([`WorkRecord`]).

use super::select::Selected;
use super::{APPLIED_FILE, AutolabelJob, AutolabelReport, FRAMES_FILE, JOB_FILE, PROPOSALS_FILE};
use crate::collect::config::{Absent, review_folder_problem};
use crate::collect::labels::{self, Frame, LabelFile, Status, spots};
use crate::collect::layout::{self, append_review};
use crate::config::Config;
use crate::resources::catalog::Platform;
use crate::resources::export::train::TrainPaths;
use crate::training::autolabel::AutolabelRequest;
use crate::training::autolabel::triage::FrameProposals;
use anyhow::{Context, Result, anyhow, bail};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Duration;

pub(super) const WORK_RECORD_VERSION: u32 = 1;

/// The part of a labelers run that writing its proposals needs, kept in `work` so a sweep can do
/// it after a crash ([`recover_crashed`]).
#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub(super) struct WorkRecord {
    pub(super) version: u32,
    pub(super) id: String,
    pub(super) request: AutolabelRequest,
    pub(super) dataset_dir: PathBuf,
    pub(super) classes: Vec<String>,
    /// [`AutolabelJob::labeler`], the frames' marker.
    pub(super) labeler: String,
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

/// Whether a labelers run left something for a reviewer on the frame of `file`: it is unreviewed, with
/// a box a labeler found or confirmed that no person decided. One a rule accepted or dismissed counts
/// (a parked car, a low score), as a run queues those frames too
/// ([`crate::training::autolabel::triage::LabelersReport::for_review`]). It is read from the file
/// alone, so it holds whichever call wrote it.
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
        crate::fsx::rename_waiting(&proposals, &work.join(APPLIED_FILE))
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
