//! The stages of a quick check ([`RefineJob::stages_quick`]): one pass of a trained model instead
//! of the folds, with the write, look and report steps of [`super`], whose docs say what each does.

use super::super::judge::{self, Context};
use super::super::predict::FoldModel;
use super::super::quick::{self, Quick};
use super::super::report::{Mode, RefineReport};
use super::acc::Acc;
use super::words::{Who, looked_text};
use super::{RefineJob, SELECTING};
use crate::collect::labels::export::ExportFrame;
use crate::resources::export::Cancelled;
use crate::resources::export::train::TrainLock;
use crate::training::autolabel::relabel::{Detections, Image};
use crate::training::pyenv::{self, check};
use crate::training::task::{Task, TaskContext, TaskOutcome, TaskReport};
use anyhow::{Context as _, Result, anyhow, bail};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

impl RefineJob {
    /// The report of a quick check by `q`'s model (what it saw: `seen`) over `qs` before its pass.
    fn quick_report(
        &self,
        q: &Quick,
        seen: &quick::Seen,
        qs: &quick::QuickSelected,
    ) -> RefineReport {
        let recipe = seen.located.as_ref().map_or_else(
            || super::super::report::RecipeInfo {
                model: String::new(),
                imgsz: q.imgsz,
                epochs: 0,
                batch: 0,
                from: self.recipe_from.clone(),
            },
            quick::recipe_info,
        );
        let mut rep = RefineReport::new(&self.id, 0, recipe);
        rep.mode = Mode::Model;
        let wanted = self.wanted();
        let missing = quick::classes_missing(&q.judge, &wanted);
        let name = &q.judge.name;
        rep.model = Some(quick::model_info(seen, qs, missing.clone()));
        rep.tighten = self.tighten();
        rep.size_floor = self.config.collect.size_floor;
        rep.camera_days = qs.s.groups.len();
        rep.frames_selected = qs.s.frames.len();
        rep.static_spots = qs.s.spots.len();
        rep.left_out = qs.s.left_out.clone();
        rep.warnings.clone_from(&qs.s.warnings);
        if qs.same_day > 0 {
            rep.warnings.push(quick::same_day_warning(
                qs.same_day,
                qs.s.frames.len(),
                name,
            ));
        }
        if !missing.is_empty() {
            rep.warnings
                .push(quick::missing_classes_warning(name, &missing));
        }
        if let Some(l) = &seen.located {
            if seen.train_boxes.is_none() {
                rep.warnings.push(quick::no_counts_warning(l));
            }
            if !seen.by_source {
                rep.warnings.push(quick::by_name_note(l));
            }
            if seen.odd_names > 0 {
                rep.warnings
                    .push(quick::odd_names_warning(seen.odd_names, seen.listed(), l));
            }
        }
        if let Some(w) = &q.weights_warning {
            rep.warnings.push(w.clone());
        }
        rep
    }

    /// The quick check's stages (see the module docs): select, the model's pass with the judge and
    /// the writes, the closer look (when on), the report.
    pub(super) fn stages_quick(
        &self,
        q: &Quick,
        ctx: TaskContext<'_>,
        report: &mut dyn FnMut(TaskReport<'_>),
        cancel: &AtomicBool,
    ) -> Result<TaskOutcome> {
        let started = Instant::now();
        let look = self.tighten();
        let steps = self.steps();
        let name = q.judge.name.clone();
        let n = crate::training::text::thousands;
        // 1. One label snapshot.
        pyenv::stage(
            report,
            SELECTING,
            1,
            steps,
            0,
            &self.request.frames.describe(),
        );
        // The run folder read next can be on the same drive.
        if let Some(why) = self.config.collect.review_folder_problem(&self.dataset_dir) {
            bail!("{why}");
        }
        // What the model saw, read again: its run folder may have gone since it was planned.
        let seen = quick::seen_of(&self.config, &q.entry)?;
        let qs = quick::select(
            &self.dataset_dir,
            &self.classes,
            &self.hidden,
            &self.request.frames,
            &seen,
        );
        // After the walk: a folder that went during it is no dataset without frames.
        if let Some(why) = self.config.collect.review_folder_problem(&self.dataset_dir) {
            bail!("{why}");
        }
        if let Some(why) = &qs.s.refused {
            bail!("{why}");
        }
        // The GPU (or the device the model runs on) is this check's until its last write.
        let lock = TrainLock::try_acquire(&self.lock_file())?;
        let mut acc = Acc::new(self.quick_report(q, &seen, &qs));
        pyenv::stage(
            report,
            SELECTING,
            1,
            steps,
            100,
            &format!(
                "{} frames {name} never saw on {} camera days; {} it trained on and {} it \
                 validated on left out",
                n(qs.s.frames.len()),
                qs.s.groups.len(),
                n(qs.trained_on),
                n(qs.validated_on)
            ),
        );
        check(cancel)?;
        // 2. The model's pass, then the judge and the writes (no cancel checks there: the pass is
        // written whole).
        let stage = format!("checking with {name}");
        let frames: Vec<&ExportFrame> = qs.s.frames.iter().filter(|f| self.present(f)).collect();
        let gone = qs.s.frames.len() - frames.len();
        if gone > 0
            && let Some(why) = self.config.collect.review_folder_problem(&self.dataset_dir)
        {
            bail!("{why}");
        }
        if gone > 0 {
            acc.rep.warnings.push(format!(
                "{gone} selected frame(s) are gone (deleted or moved since the check started) and \
                 were not checked"
            ));
        }
        pyenv::stage(
            report,
            &stage,
            2,
            steps,
            0,
            &format!("running {name} on {} frames", n(frames.len())),
        );
        let images: Vec<Image> = frames
            .iter()
            .map(|f| Image {
                frame: f.rel.jpg(),
                path: f.image.clone(),
                width: f.width,
                height: f.height,
            })
            .collect();
        let onnx = self.config.data_path(&q.entry.path);
        let model = FoldModel {
            name: name.clone(),
            yaml: q
                .entry
                .classes
                .as_ref()
                .map_or_else(|| onnx.with_extension("yaml"), |c| self.config.data_path(c)),
            onnx,
            family: q.entry.family,
            classes: seen
                .located
                .as_ref()
                .map(|l| l.classes.clone())
                .unwrap_or_default(),
            entry: Some(quick::predict_entry(&q.entry)),
        };
        let predictor = self.predictor();
        let t0 = Instant::now();
        let found = if images.is_empty() {
            Detections::default()
        } else {
            predictor
                .predict(&model, &images, judge::MATCH_MIN_SCORE, cancel)
                .with_context(|| format!("running {name} on the frames it never saw"))?
        };
        if found.cancelled || cancel.load(Ordering::Relaxed) {
            return Err(anyhow!(Cancelled));
        }
        acc.note_predict(found.frames.len(), t0.elapsed().as_secs_f64(), found.load_s);
        if let Some(m) = acc.rep.model.as_mut() {
            m.device.clone_from(&found.device);
        }
        let wanted = self.wanted();
        let jctx = Context {
            wanted: &wanted,
            imgsz: q.imgsz,
            class_boxes: &qs.s.class_boxes,
            run: &self.id,
            spots: Some(&qs.s.spots),
            floor: self.config.collect.size_floor,
            model: Some(&q.judge),
        };
        let who = Who::Model(&name);
        let w = self.write_into(who, &frames, &found, &jctx, &mut acc, &mut |d, total| {
            let pct = 50 + d * 50 / total.max(1);
            pyenv::stage(
                report,
                &stage,
                2,
                steps,
                u8::try_from(pct).unwrap_or(99),
                &format!("writing suggestions: {d} of {total} frames"),
            );
        })?;
        self.keep_loose(who, &w, &mut acc);
        pyenv::stage(
            report,
            &stage,
            2,
            steps,
            100,
            &format!("{} frames checked, {} changed", w.checked, w.frames),
        );
        // 3. The closer look, still under the training lock.
        let zoom = look.then(|| self.run_look(ctx, report, (3, steps), cancel, &mut acc));
        drop(lock);
        // 4. The report.
        let end = self.finish_report(acc, zoom.as_ref(), (false, None), steps, report);
        let rep = &end.rep;
        let f = &rep.found;
        let zoom_cancelled = zoom.as_ref().is_some_and(|z| z.cancelled);
        let mut summary = if zoom_cancelled {
            format!(
                "stopped by Cancel during the closer look at loose labels, after {} of {} crops; \
                 what finished was saved; ",
                n(rep.zoomed),
                n(rep.tighten_candidates)
            )
        } else {
            String::new()
        };
        let (at_spots, better) = end.found_parts(look);
        summary.push_str(&format!(
            "{} frames {name} never saw checked ({} it trained on and {} it validated on left \
             out); suggested: {} missing boxes{at_spots}, {} labels to verify, {} other \
             classes{better} ({} of these suggestions new since the last check, on {} frames \
             written); {} loose labels counted{}. No box was changed: confirm the suggestions on \
             the Review tab",
            n(rep.frames_checked),
            n(qs.trained_on),
            n(qs.validated_on),
            n(f.add),
            n(f.verify),
            n(f.relabel),
            n(rep.written.total()),
            n(rep.frames_written),
            n(rep.loose),
            looked_text(zoom.as_ref(), rep),
        ));
        summary.push_str(&end.summary_end());
        let result = end.result(started);
        Ok(TaskOutcome {
            summary,
            result: serde_json::to_value(&result)?,
        })
    }
}
