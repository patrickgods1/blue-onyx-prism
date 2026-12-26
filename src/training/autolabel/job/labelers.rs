//! Stages 2 to 5 of a labelers run ([`AutolabelJob::run_labelers`]): the training environment, the
//! weights, and `scripts/autolabel.py` over the frames with its options and events; its proposals
//! are written by [`AutolabelJob::write_proposals`]. A run that fails queues the frames it saved
//! ([`AutolabelJob::failed_run`]).

use super::recover::{WORK_RECORD_VERSION, WorkRecord};
use super::report::gone_note;
use super::select::Selected;
use super::{AutolabelJob, AutolabelReport, FRAMES_FILE, JOB_FILE, STAGES, cancelled, labeler_ms};
use crate::collect::labels::spots;
use crate::collect::layout::{Queued, append_review};
use crate::resources::catalog::{self, Resource};
use crate::training::autolabel::{Category, night};
use crate::training::pyenv::{self, check, is_cancel, stage};
use crate::training::task::{TaskContext, TaskReport};
use anyhow::{Context, Result, anyhow};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

impl AutolabelJob {
    /// Stages 2 to 5 of a labelers run (no model): the environment, the weights, the script
    /// (`scripts/autolabel.py`) over `frames`, then the triage and the writes of its proposals;
    /// returns whether a cancel stopped the labelling (`keep_on_cancel`) and the frames without a
    /// result.
    /// `keep_work` is set when the work folder must stay (proposals that could not be read or
    /// written).
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "the stage machine's state, passed down once; one linear run of the script"
    )]
    pub(super) fn run_labelers(
        &self,
        frames: &[Selected],
        labeler: &str,
        ctx: TaskContext<'_>,
        report: &mut dyn FnMut(TaskReport<'_>),
        cancel: &AtomicBool,
        rep: &mut AutolabelReport,
        changed: &mut Vec<String>,
        keep_work: &mut bool,
    ) -> Result<(bool, Vec<String>)> {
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
            let batch = if r.vlm_batch {
                super::super::VLM_BATCH
            } else {
                1
            };
            args.push("--vlm-batch".into());
            args.push(batch.to_string().into());
            if let Some(m) = r.vlm_min_score {
                args.push("--vlm-min-score".into());
                args.push(m.to_string().into());
                args.push("--vlm-sample".into());
                args.push(super::super::VLM_SAMPLE.to_string().into());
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
        Ok((stopped, covered.without))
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
        if let Some(why) = self.folder_went(rep) {
            let why = why.trim_end_matches('.');
            return e.context(format!("the auto-labeler failed. {why}"));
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
        msg.push_str(&rep.reopened_note());
        msg.push_str(&self.write_note(rep));
        e.context(msg)
    }
}
