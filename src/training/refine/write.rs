//! A fold's suggestions into the label files. Through [`labels::update`] and judged afresh under its
//! lock ([`judge::judge`] on the file as it is now): a reviewer may have saved the frame since the
//! selection, so their boxes and status decide, and a frame no longer reviewed gets nothing. Only
//! [`crate::collect::labels::LabelFile::refine`] changes ([`refine::apply`] of the kinds this check
//! makes), and a frame whose suggestions are the same as before is not written (its revision stays,
//! so an open Review page can still save).

use super::judge::{self, Context, FrameInput};
use super::report::{KindCounts, RecallTally};
use super::tighten::{FrameCandidates, Looked, SavedDet};
use crate::collect::labels::export::ExportFrame;
use crate::collect::labels::refine::{self, Kind, Suggestion};
use crate::collect::labels::{self, Frame, LabelFile, iou};
use crate::geom::area;
use crate::training::autolabel::relabel::Detections;
use crate::training::autolabel::triage::Det;
use anyhow::{Result, anyhow};
use std::path::Path;

/// The kinds a fold writes (and replaces when not found again). `tighten` is the zoom stage's
/// ([`TIGHTEN_KINDS`], [`write_tighten`]) and a fold leaves it alone.
pub const KINDS: [Kind; 3] = [Kind::Add, Kind::Verify, Kind::Relabel];
/// The kinds the zoom stage writes, on the frames it looked at only.
pub const TIGHTEN_KINDS: [Kind; 1] = [Kind::Tighten];

/// What writing one fold did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Written {
    /// Frames judged (reviewed when written).
    pub checked: usize,
    /// Frames whose label file changed.
    pub frames: usize,
    /// Suggestions written now, per kind.
    pub written: KindCounts,
    /// Suggestions found and kept on the files, per kind: the judged ones [`refine::apply`] did
    /// not drop (a weaker copy of one finding, the same finding as an answered one, past the
    /// file's limit), whether new or the same as before.
    pub found: KindCounts,
    /// Of `found.add`, those at a static spot ([`Suggestion::spot`]).
    pub add_at_spots: usize,
    /// Loose labels.
    pub loose: usize,
    /// The first frames written (`<scene>/<camera>/<date>/<stem>.jpg`).
    pub sample: Vec<String>,
    /// Frames with a result from the fold model that were judged and written, or tried to be.
    pub attempted: usize,
    /// Of those, frames whose write failed.
    pub failed: usize,
    /// The first [`MAX_FAILURES`] of those failures, `<rel>: <why>`.
    pub failures: Vec<String>,
    /// Frames without a result from the fold model (it could not read them): not judged.
    pub missing: usize,
    /// Every frame whose label file changed (`<scene>/<camera>/<date>/<stem>.jpg`): a frame the
    /// zoom stage writes again counts once in the report.
    pub changed: Vec<String>,
    /// The judged frames with loose labels worth a closer look ([`judge::Judged::candidates`]).
    pub candidates: Vec<FrameCandidates>,
}

/// Most failure messages one fold keeps ([`Written::failures`]); the job keeps as many over the
/// whole check and counts the rest.
pub const MAX_FAILURES: usize = 20;

impl Written {
    /// Every frame with a result failed to write: nothing of the fold was saved.
    pub fn all_failed(&self) -> bool {
        self.attempted > 0 && self.failed == self.attempted
    }
}

fn bump(c: &mut KindCounts, kind: Kind) {
    match kind {
        Kind::Add => c.add += 1,
        Kind::Verify => c.verify += 1,
        Kind::Relabel => c.relabel += 1,
        Kind::Tighten => c.tighten += 1,
        Kind::Unknown => {}
    }
}

/// `s` without its run id, to compare a suggestion across runs.
fn without_run(s: &Suggestion) -> Suggestion {
    Suggestion {
        run: String::new(),
        ..s.clone()
    }
}

/// The suggestions of `after` that `before` did not hold (ignoring `run`), per kind.
fn new_ones(before: &[Suggestion], after: &[Suggestion]) -> KindCounts {
    let mut old: Vec<Suggestion> = before.iter().map(without_run).collect();
    let mut c = KindCounts::default();
    for s in after {
        let s = without_run(s);
        match old.iter().position(|o| *o == s) {
            Some(p) => {
                old.swap_remove(p);
            }
            None => bump(&mut c, s.kind),
        }
    }
    c
}

/// Judge and write one frame; whether its file changed.
fn write_frame(
    dir: &Path,
    f: &ExportFrame,
    dets: &[crate::training::autolabel::triage::Det],
    ctx: &Context<'_>,
    tally: &mut RecallTally,
    out: &mut Written,
) -> Result<bool> {
    let rel = f.rel.jpg();
    let frame = Frame::resolve(dir, &rel).ok_or_else(|| {
        anyhow!("the frame is gone (deleted or moved during the check); nothing was written for it")
    })?;
    let mut judged = None;
    let mut written = KindCounts::default();
    // The unanswered suggestions of this check's kinds on the file after `apply`: what it kept of
    // the judged ones (an unchanged file holds the same list, ignoring `run`).
    let mut kept: Vec<(Kind, bool)> = Vec::new();
    let changed = labels::update(&frame.labels, |cur| {
        let Some(mut file): Option<LabelFile> = cur else {
            return Ok(None);
        };
        // Saved back to unreviewed or skipped since the selection: not checked.
        if file.status != labels::Status::Reviewed {
            return Ok(None);
        }
        let j = judge::judge(
            &FrameInput {
                file: &file,
                width: f.width,
                height: f.height,
                dets,
                camera: &f.rel.camera,
                day: &f.rel.date,
            },
            ctx,
        );
        let before = file.refine.clone();
        let applied = refine::apply(&mut file, j.suggestions.clone(), &KINDS);
        written = new_ones(&before, &file.refine);
        kept = file
            .refine
            .iter()
            .filter(|s| !s.answered() && KINDS.contains(&s.kind))
            .map(|s| (s.kind, s.spot.is_some()))
            .collect();
        judged = Some(j);
        Ok(applied.changed().then_some(file))
    })?;
    if let Some(j) = judged {
        out.checked += 1;
        out.loose += j.loose;
        for (kind, at_spot) in kept {
            bump(&mut out.found, kind);
            out.add_at_spots += usize::from(kind == Kind::Add && at_spot);
        }
        out.written.add += written.add;
        out.written.verify += written.verify;
        out.written.relabel += written.relabel;
        tally.add(&f.rel.camera, &f.rel.scene, &j.boxes);
        if !j.candidates.is_empty() {
            out.candidates.push(FrameCandidates {
                rel: f.rel.jpg(),
                image: f.image.clone(),
                width: f.width,
                height: f.height,
                camera: f.rel.camera.clone(),
                day: f.rel.date.clone(),
                dets: dets.iter().map(SavedDet::from).collect(),
                loose: j.candidates,
            });
        }
    }
    Ok(changed)
}

/// Write the suggestions of a fold's `frames` from `found` (the fold model's detections; a frame
/// without a result is passed over and counted in [`Written::missing`], never judged as "nothing
/// found"), counting the recall into `tally`, calling `progress(done, total)` now and then. A frame
/// that fails is counted ([`Written::failed`], the first [`MAX_FAILURES`] messages kept): the
/// others go on.
pub fn write_fold(
    dir: &Path,
    frames: &[&ExportFrame],
    found: &Detections,
    ctx: &Context<'_>,
    tally: &mut RecallTally,
    progress: &mut dyn FnMut(usize, usize),
) -> Written {
    let mut out = Written::default();
    for (i, f) in frames.iter().enumerate() {
        if i % 25 == 0 {
            progress(i, frames.len());
        }
        let rel = f.rel.jpg();
        let Some(dets) = found.frames.get(&rel) else {
            out.missing += 1;
            continue;
        };
        out.attempted += 1;
        match write_frame(dir, f, dets, ctx, tally, &mut out) {
            Ok(true) => {
                out.frames += 1;
                if out.sample.len() < 20 {
                    out.sample.push(rel.clone());
                }
                out.changed.push(rel);
            }
            Ok(false) => {}
            Err(e) => {
                out.failed += 1;
                if out.failures.len() < MAX_FAILURES {
                    out.failures.push(format!("{rel}: {e:#}"));
                }
            }
        }
    }
    out
}

/// What [`write_tighten`] did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tightened {
    /// Frames whose label file changed.
    pub changed: Vec<String>,
    /// `tighten` suggestions written now (new since the file's last).
    pub written: usize,
    /// This look's proposals that [`refine::apply`] kept (new, or the same as an open one already
    /// there); never an earlier check's open `tighten` the write left alone.
    pub found: usize,
    /// Of those, per suggestion: IoU(`L`, `Z`) and `Z`'s area over `L`'s.
    pub shapes: Vec<(f32, f32)>,
    /// Per answered candidate that got no proposal: the frame, the candidate and why
    /// ([`judge::NoTighten`]).
    pub reasons: Vec<(String, judge::Loose, judge::NoTighten)>,
    /// Frames whose write failed, the first [`MAX_FAILURES`] reasons.
    pub failed: usize,
    pub failures: Vec<String>,
}

/// `a` and `b` name the same label: exact box, label alike.
fn same_target(a: Option<[f32; 4]>, label: Option<&str>, c: &judge::Loose) -> bool {
    a.map(|t| t.map(f32::to_bits)) == Some(c.target.map(f32::to_bits))
        && label.is_none_or(|l| l.trim().eq_ignore_ascii_case(c.target_label.trim()))
}

/// Write the `tighten` suggestions the closer look supports on the frames it answered (`looked`),
/// each judged afresh under the label write lock ([`labels::update`]): a frame no longer reviewed
/// gets nothing; its candidates are found again from the fold model's detections on the file as
/// it is now ([`judge::judge`], `ctx`), and each one the look answered is decided by
/// [`judge::tighten_verdict`]. Only `tighten` changes ([`refine::apply`] of [`TIGHTEN_KINDS`]),
/// and only on the labels the look answered: the open `tighten` of such a label is replaced by
/// what the answer supports (or goes, when it supports nothing); an open one on any other label
/// (no candidate now, its crop unanswered, left out of the look) is kept as it is, answered ones
/// stay, and an unchanged result leaves the file untouched. `progress(done, total)` now and then.
pub fn write_tighten(
    dir: &Path,
    looked: &[Looked<'_>],
    ctx: &Context<'_>,
    progress: &mut dyn FnMut(usize, usize),
) -> Tightened {
    let mut out = Tightened::default();
    for (i, l) in looked.iter().enumerate() {
        if i % 25 == 0 {
            progress(i, looked.len());
        }
        let f = l.frame;
        let dets: Vec<Det> = f.dets.iter().map(Det::from).collect();
        let mut kept: Vec<(f32, f32)> = Vec::new();
        let mut reasons: Vec<(judge::Loose, judge::NoTighten)> = Vec::new();
        let mut written = 0;
        let r = Frame::resolve(dir, &f.rel)
            .ok_or_else(|| {
                anyhow!(
                    "the frame is gone (deleted or moved during the check); nothing was written"
                )
            })
            .and_then(|frame| {
                labels::update(&frame.labels, |cur| {
                    let Some(mut file): Option<LabelFile> = cur else {
                        return Ok(None);
                    };
                    if file.status != labels::Status::Reviewed {
                        return Ok(None);
                    }
                    let input = FrameInput {
                        file: &file,
                        width: f.width,
                        height: f.height,
                        dets: &dets,
                        camera: &f.camera,
                        day: &f.day,
                    };
                    // This look's proposals, and the labels it answered (whose open `tighten`
                    // the proposals replace).
                    let mut proposed: Vec<Suggestion> = Vec::new();
                    let mut answered: Vec<judge::Loose> = Vec::new();
                    reasons.clear();
                    for c in judge::judge(&input, ctx).candidates {
                        if let Some((_, look)) = l.answers.iter().find(|(a, _)| a.same_pair(&c)) {
                            match judge::tighten_verdict(&input, &c, look, ctx) {
                                Ok(s) => proposed.push(s),
                                Err(why) => reasons.push((c.clone(), why)),
                            }
                            answered.push(c);
                        }
                    }
                    // Every other label keeps its open `tighten` as it is.
                    let mut found = proposed.clone();
                    found.extend(
                        file.refine
                            .iter()
                            .filter(|s| {
                                s.kind == Kind::Tighten
                                    && !s.answered()
                                    && !answered.iter().any(|c| {
                                        same_target(s.target, s.target_label.as_deref(), c)
                                    })
                            })
                            .cloned(),
                    );
                    let before = file.refine.clone();
                    let applied = refine::apply(&mut file, found, &TIGHTEN_KINDS);
                    written = new_ones(&before, &file.refine).tighten;
                    // What this look found: its proposals that `apply` kept (an identical open
                    // one already there counts; the earlier ones carried over do not).
                    let mine: Vec<Suggestion> = proposed.iter().map(without_run).collect();
                    kept = file
                        .refine
                        .iter()
                        .filter(|s| mine.contains(&without_run(s)))
                        .filter_map(|s| {
                            let (t, z) = (s.target?, s.bbox?);
                            let a = area(&t);
                            Some((iou(&t, &z), if a > 0.0 { area(&z) / a } else { 0.0 }))
                        })
                        .collect();
                    Ok(applied.changed().then_some(file))
                })
            });
        match r {
            Ok(changed) => {
                out.written += written;
                out.found += kept.len();
                out.shapes.extend(kept);
                out.reasons
                    .extend(reasons.into_iter().map(|(c, why)| (f.rel.clone(), c, why)));
                if changed {
                    out.changed.push(f.rel.clone());
                }
            }
            Err(e) => {
                out.failed += 1;
                if out.failures.len() < MAX_FAILURES {
                    out.failures.push(format!("{}: {e:#}", f.rel));
                }
            }
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
