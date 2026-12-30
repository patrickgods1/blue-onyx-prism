//! Writing what a run found: one frame's label file ([`AutolabelJob::write_frame`], for both kinds
//! of runs), and the proposals of a labelers run into theirs ([`AutolabelJob::write_proposals`],
//! which the recovery of a crashed run uses too).

use super::select::Selected;
use super::{AutolabelJob, AutolabelReport};
use crate::collect::labels::{self, Frame, LabelFile, Triage, spots};
use crate::collect::layout;
use crate::training::autolabel::night;
use crate::training::autolabel::triage::{self, FrameProposals};
use crate::training::task::TaskReport;
use anyhow::{Result, anyhow};
use std::collections::{BTreeMap, BTreeSet};

/// What [`AutolabelJob::write_proposals`] did.
pub(super) struct Covered {
    /// The selected frames without proposals.
    pub(super) without: Vec<String>,
    /// The others whose label file has the proposals now.
    pub(super) labelled: Vec<String>,
    /// Those of the others that could not be used or written.
    pub(super) failed: BTreeSet<String>,
}

/// What [`AutolabelJob::write_frame`] does with a frame's updated label file.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct FrameWrite {
    /// Write it.
    pub(super) write: bool,
    /// The boxes changed: queue the frame for review.
    pub(super) queue: bool,
}

impl AutolabelJob {
    /// The size floor now (`collect.size_floor`) and a `width` x `height` frame's size, for the
    /// triage of a frame's boxes ([`triage::FloorAt`]).
    pub(super) fn floor_at(&self, width: u32, height: u32) -> Option<triage::FloorAt> {
        Some(triage::FloorAt {
            floor: self.config.collect.size_floor,
            width,
            height,
        })
    }

    /// Update one frame's label file (the pre-fill when it has none) under the label write lock
    /// ([`labels::update`]): `update` returns whether to write it and whether the frame changed
    /// for the reviewer (then it is queued for review). Returns whether it wrote. `update` runs
    /// before the write: the caller counts what it did only on `Ok`.
    pub(super) fn write_frame(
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

    /// A warning `text` of the run, in both logs too.
    pub(super) fn say(
        &self,
        text: &str,
        rep: &mut AutolabelReport,
        report: &mut dyn FnMut(TaskReport<'_>),
    ) {
        tracing::warn!("auto-label {}: {text}", self.id);
        report(TaskReport::Line(text));
        rep.warnings.push(text.to_string());
    }

    /// Stage 5 of a labelers run: triage and merge each line of `text` (the script's
    /// `proposals.jsonl`) into its frame's label file, with the marker. `partial`: the script was
    /// stopped, so a last line that does not parse is the one it was writing. The run and
    /// [`recover_crashed`](super::recover_crashed) both come here.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_proposals(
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
                    let text = format!("a proposals line does not parse: {e}");
                    self.say(&text, rep, report);
                    continue;
                }
            };
            let Some(sel) = by_rel.get(fp.frame.as_str()) else {
                let text = format!("{}: not a selected frame; its line is ignored", fp.frame);
                self.say(&text, rep, report);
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
            without: frames
                .iter()
                .filter(|f| !done.contains(f.rel.as_str()))
                .map(|f| f.rel.clone())
                .collect(),
            labelled,
            failed,
        }
    }
}
