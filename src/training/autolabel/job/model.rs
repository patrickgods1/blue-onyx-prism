//! Stages 2 to 5 of a run with a model ([`AutolabelJob::run_model`]): install it, add it to the
//! config, detect with the service's own pipeline, and triage and write what it found.

use super::select::Selected;
use super::write::FrameWrite;
use super::{AutolabelJob, AutolabelReport, cancelled};
use crate::collect::labels::{self, Triage};
use crate::config::{Config, ModelConfig};
use crate::resources::catalog::{Resource, ResourceKind};
use crate::training::autolabel::models::{self, Install, ModelPlan, Target};
use crate::training::autolabel::relabel::{Detector, Image, readable, skipping_unreadable};
use crate::training::autolabel::triage;
use crate::training::pyenv::check;
use crate::training::task::{TaskContext, TaskReport};
use anyhow::{Context, Result, anyhow, bail};
use std::sync::atomic::AtomicBool;

fn mb(b: u64) -> String {
    format!("{:.1}", b as f64 / 1e6)
}

impl AutolabelJob {
    /// Stages 2 to 5 of a run with a model; returns whether a cancel stopped the labelling
    /// (`keep_on_cancel`) and the frames without a result.
    #[allow(
        clippy::too_many_arguments,
        reason = "the stage machine's state, passed down once"
    )]
    pub(super) fn run_model(
        &self,
        plan: &ModelPlan,
        frames: &[Selected],
        labeler: &str,
        seen: Option<&super::super::Seen>,
        ctx: TaskContext<'_>,
        report: &mut dyn FnMut(TaskReport<'_>),
        cancel: &AtomicBool,
        rep: &mut AutolabelReport,
        changed: &mut Vec<String>,
    ) -> Result<(bool, Vec<String>)> {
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
                local = super::super::relabel::LocalDetector {
                    config: config.clone(),
                    runtimes: None,
                    no_cache: false,
                };
                &local
            }
        };
        let mut detect = |imgs: &[Image]| {
            det.detect(
                &config,
                &entry,
                r.device.as_deref(),
                imgs,
                r.threshold,
                cancel,
            )
        };
        // Once the folder under review is gone, every image is: none is read any more.
        let folder_gone = std::cell::Cell::new(false);
        let look = |i: &Image| {
            if folder_gone.get() {
                bail!("the folder under review is not available");
            }
            readable(i).inspect_err(|_| folder_gone.set(self.check_folder().is_err()))
        };
        let mut log = |l: &str| {
            let l = format!("auto-label: {l}");
            tracing::warn!("{l}");
            report(TaskReport::Line(&l));
        };
        let dets =
            skipping_unreadable(&images, &mut detect, &look, &mut log, cancel).map_err(|e| {
                if entry.family == crate::model::ModelFamilyKind::Auto
                    && e.downcast_ref::<crate::resources::export::Cancelled>()
                        .is_none()
                {
                    e.context(format!(
                        "{} has family auto (detected when it loads); if that is what \
                         failed, set its family on the Config page (Models card) and run again",
                        plan.name
                    ))
                } else {
                    e
                }
            })?;
        if folder_gone.get() {
            self.check_folder()?;
        }
        if !dets.device.is_empty() {
            rep.device = Some(dets.device.clone());
        }
        // A cancel with `keep_on_cancel`: the frames the model finished are written below
        // (no cancel checks there), the others are left as they are. So is, in every run, a frame
        // without a result (its image is gone or cannot be read): "nothing found" would mark it as
        // looked at.
        let stopped = r.keep_on_cancel && (dets.cancelled || cancelled(cancel));
        if dets.cancelled && !stopped {
            return Err(anyhow!(crate::resources::export::Cancelled));
        }
        let todo: Vec<&Selected> = frames
            .iter()
            .filter(|f| dets.frames.contains_key(&f.rel))
            .collect();
        self.step(report, 4, 100, &format!("{}: done", plan.name));
        if !stopped {
            check(cancel)?;
        }
        // 5. Map, triage, merge; every frame with a result gets the marker.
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
        let without = frames
            .iter()
            .filter(|f| !dets.frames.contains_key(&f.rel))
            .map(|f| f.rel.clone())
            .collect();
        Ok((stopped, without))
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
