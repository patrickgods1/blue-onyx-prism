//! Stage 1 of a run: the frames it labels ([`AutolabelJob::select`]: the Review queue's walk, less
//! the frames this run's marker covers and those the model trained on), and the preview, which is
//! that stage alone.

use super::AutolabelJob;
use crate::collect::config::review_folder_problem;
use crate::collect::labels::{Frame, queue};
use crate::config::ModelConfig;
use crate::training::autolabel::models::{self, ModelPlan, Target};
use crate::training::autolabel::preview::{AutolabelPreview, Counts, StatusSplit};
use crate::training::autolabel::{night, triage};
use anyhow::{Result, bail};
use std::collections::BTreeSet;
use std::path::PathBuf;

/// A selected frame.
#[derive(Debug, Clone)]
pub(super) struct Selected {
    pub(super) rel: String,
    pub(super) jpg: PathBuf,
    pub(super) scene: String,
    pub(super) width: u32,
    pub(super) height: u32,
}

/// What [`AutolabelJob::select`] found.
#[derive(Debug, Default)]
pub(super) struct Selection {
    /// The frames to label: the first `limit` of those not left out, in queue order.
    pub(super) frames: Vec<Selected>,
    /// Frames matching the filter, left out or not.
    matched: StatusSplit,
    /// [`Self::frames`] by status.
    taken: StatusSplit,
    /// Of [`Self::frames`], night and IR ones ([`super::super::night::is_night`]).
    taken_night: usize,
    /// Of [`Self::frames`], the unreviewed ones of a `missing_only` run (last in the list).
    pub(super) taken_unreviewed: usize,
    /// The frames the model of a `missing_only` run trained and validated on, for the write stage's
    /// own check ([`AutolabelJob::run_model`]).
    pub(super) seen: Option<super::super::Seen>,
    /// Unreviewed frames of a `missing_only` run past their own cap.
    over_unreviewed_limit: usize,
    /// Left out by the marker.
    pub(super) skipped_done: usize,
    /// Left out because the model trained on them.
    pub(super) skipped_trained: usize,
    /// Files and folders the queue could not read ([`queue::Queue::unreadable`]).
    pub(super) unreadable: u64,
}

impl AutolabelJob {
    /// Fails when the folder this run labels is missing ([`review_folder_problem`]): its drive is
    /// gone, which must not read as "no frame matches".
    pub(in crate::training::autolabel) fn check_folder(&self) -> Result<()> {
        match review_folder_problem(&self.dataset_dir, self.dataset_absent) {
            Some(p) => bail!("{p}"),
            None => Ok(()),
        }
    }

    /// Stage 1: the frames of this run; notes about a model's training record go to `warnings`. The
    /// run and [`Self::preview`] both come here.
    pub(super) fn select_for_run(&self, warnings: &mut Vec<String>) -> Result<Selection> {
        let r = &self.request;
        let seen = match &self.model {
            Some(plan) if r.missing_only => Some(self.seen(plan, warnings)?),
            _ => None,
        };
        let mut sel = self.select(!r.frames.again() && !r.missing_only, seen.as_ref())?;
        sel.seen = seen;
        // After the walk: the folder may have gone during it.
        self.check_folder()?;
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
    /// ([`crate::collect::labels::AutoRun::covers`]; a run for a class it did not look for labels
    /// the frame again). With `seen` (a `missing_only` run) only frames of
    /// [`triage::missing_scope`] count, and with
    /// [`super::super::AutolabelRequest::missing_unreviewed`] those of
    /// [`triage::unreviewed_scope`] too; frames the model trained on are left out, and of the
    /// unreviewed ones also those it validated on. `limit` then counts the reviewed and sent-back
    /// frames alone, as before the unreviewed ones were in scope; those come after them, up to
    /// [`super::super::AutolabelRequest::missing_unreviewed_limit`]. A marker with more night
    /// extras than this run's covers it ([`night::marker_covers`]). The whole list is walked past
    /// `limit`, so the counts are of the whole filter, not of the frames before the limit was
    /// reached.
    pub(super) fn select(
        &self,
        skip_done: bool,
        seen: Option<&super::super::Seen>,
    ) -> Result<Selection> {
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
                out.over_unreviewed_limit += usize::from(unreviewed);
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
            over_unreviewed_limit: sel.over_unreviewed_limit,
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

    /// The frames a `missing_only` run leaves out ([`super::super::seen_frames`]; stage 1 comes
    /// before the stage that adds a local model to the config, so its entry is made up here).
    fn seen(&self, plan: &ModelPlan, warnings: &mut Vec<String>) -> Result<super::super::Seen> {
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
            Some(m) => super::super::seen_frames(&self.config, &m, warnings),
            None => {
                warnings.push(super::super::no_training_record(&plan.name));
                Ok(super::super::Seen::default())
            }
        }
    }
}
