//! Which frames an export holds: the walk over the label files that finds the reviewed frames
//! ([`reviewed_frames_filtered`], [`reviewed_snapshot`]), what a size floor would do to them
//! ([`floor_counts`]), and the review queue's unreviewed frames for the X-AnyLabeling folder.
//!
//! Class filter ([`ClassFilter`]): with `labels`, only frames with a training box of one of
//! them are exported (other-class boxes in a kept frame stay labelled, class ids still follow
//! the class list); frames confirmed empty are exported while `include_empty` is set (default).
//! Applied before the split, recorded in `export.json`.
//!
//! A reviewed frame that lost its image or sidecar and a folder that cannot be listed cannot be
//! exported; the report counts them (`lost_frames`, `unreadable_folders`) and warns.

use super::split::{Group, Split, SplitConfig, assign_splits, groups_of, set_splits};
use super::{ExportFrame, ExportStep, ProgressFn, StopFn, flat_name};
use crate::collect::labels::scan::Unseen;
use crate::collect::labels::{BoxState, Frame, LabelBox, LabelFile, SizeFloor, Status};
use crate::collect::layout::{self, Walker};
use crate::collect::record::Record;
use anyhow::{Result, bail};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Which reviewed frames an export keeps (see the module doc).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClassFilter {
    /// Keep frames with a training box of one of these classes; empty = every class.
    pub labels: Vec<String>,
    /// Keep frames confirmed empty (hard-negative images).
    pub include_empty: bool,
}

impl Default for ClassFilter {
    fn default() -> Self {
        Self {
            labels: Vec::new(),
            include_empty: true,
        }
    }
}

impl ClassFilter {
    /// Every label must be in `classes` (exports name classes by their id in that list).
    pub fn check(&self, classes: &[String]) -> Result<()> {
        if let Some(l) = self.labels.iter().find(|l| !classes.contains(l)) {
            bail!(
                "labels: '{}' is not in the class list ({}); pick classes from the list, or add \
                 '{}' to the class list on the Dataset tab first",
                l.escape_debug(),
                classes.join(", "),
                l.escape_debug()
            );
        }
        Ok(())
    }

    /// Whether a frame with `labels` is exported: a frame confirmed empty when `include_empty`
    /// is set; any other frame when no class is named, else only with a training box of a
    /// named class.
    pub fn keeps(&self, labels: &LabelFile) -> bool {
        if labels.empty_confirmed {
            return self.include_empty;
        }
        self.labels.is_empty() || labels.training().any(|b| self.labels.contains(&b.label))
    }
}

/// The reviewed frames of `dir` with their split. Frames whose image or sidecar is gone, whose
/// files do not parse, or whose training labels are not all in `classes` are left out with a
/// warning.
pub fn reviewed_frames(
    dir: &Path,
    classes: &[String],
    split: &SplitConfig,
) -> (Vec<ExportFrame>, Vec<String>) {
    let s = reviewed_frames_filtered(dir, classes, split, &ClassFilter::default());
    (s.frames, s.warnings)
}

/// What [`reviewed_frames_filtered`] selected.
#[derive(Debug, Default)]
pub struct Selection {
    pub frames: Vec<ExportFrame>,
    pub warnings: Vec<String>,
    /// [`Self::warnings`] without the sentences of the frames counted in [`Self::pending`],
    /// [`Self::off_class_list`] and [`Self::unreadable_frames`], in the same order: for a reader
    /// that counts those frames apart (the dataset check; the unreadable ones' sentences are
    /// [`Self::unreadable`]).
    pub other_warnings: Vec<String>,
    /// Reviewed frames left out because they still hold a pending box (each named in
    /// [`Self::warnings`]).
    pub pending: usize,
    /// Reviewed frames left out because a training label is not in the class list (each named).
    pub off_class_list: usize,
    /// Reviewed frames left out because their label file or sidecar does not read (each named).
    pub unreadable_frames: usize,
    /// The sentences of [`Self::unreadable_frames`] (`<frame>: <error>; left out`), in
    /// [`Self::warnings`] too.
    pub unreadable: Vec<String>,
    /// Reviewed frames the filter left out.
    pub filtered_out: usize,
    /// [`super::ExportReport::lost_frames`].
    pub lost_frames: usize,
    /// Of them, those that could not be looked at (`labels::scan::Unseen`): not known to be gone.
    pub unseen_frames: usize,
    /// [`super::ExportReport::unreadable_folders`].
    pub unreadable_folders: usize,
    /// The label file [`super::super::revision`] of every selected frame, by its [`flat_name`] (read
    /// with the labels, from the same bytes).
    pub revisions: BTreeMap<String, String>,
    /// Reviewed frames whose label file changed while the walk read them ([`reviewed_snapshot`]
    /// only): left out, never read half-way.
    pub changed: usize,
    /// The [`flat_name`]s of the frames this walk could not judge: changed while read, a label
    /// file or sidecar that does not read, an image or sidecar gone from a frame that may be
    /// reviewed. Whether they are still reviewed is unknown (a reader that compares with an
    /// earlier walk must not take them as gone).
    pub unsure: BTreeSet<String>,
    /// The folders of [`Self::unreadable_folders`]: their frames are unknown too.
    pub unreadable_dirs: Vec<PathBuf>,
    /// The camera days with a label file that gave no frame now and may give one again: it, its sidecar or
    /// its image could not be read, it changed meanwhile, its class is not in the class list, it holds a
    /// pending box, or it waits for review. Not for a skipped frame, one whose image or sidecar is gone,
    /// or a day the class filter left a frame out of. A listed one counts as held out without a frame
    /// (`super::super::heldout::decide`).
    pub label_days: BTreeSet<Group>,
}

/// Whether the label file at `path` is, or may be, of a reviewed frame.
fn may_be_reviewed(path: &Path) -> bool {
    super::super::read(path).map_or(true, |l| l.is_some_and(|l| l.status == Status::Reviewed))
}

/// The warning of `lost`, frames that lost a file.
fn lost_warning(lost: &[String]) -> String {
    format!(
        "{} reviewed frame(s) left out because the image or sidecar is gone (deleted by hand, or \
         a folder moved?): {}. Restore the files, or review other frames, for them to count",
        lost.len(),
        super::super::bulk::first_names(lost),
    )
}

/// What the walk of [`reviewed_frames_filtered`] read of one label file.
enum ReadFrame {
    /// The image or sidecar is gone from a frame that may have been reviewed.
    Lost,
    /// The label file or sidecar does not read: why.
    Failed(String),
    Reviewed(Box<(Frame, LabelFile, Record, String)>),
    /// The label file changed while it was read (its revision before and after the sidecar).
    Changed,
    /// It waits for review, or was sent back to it.
    Unreviewed,
}

/// The reviewed frame of the label file at `path`, with its revision; None when the frame is skipped, or
/// is gone and was not reviewed. `recheck`: the label file's revision is read again after the
/// sidecar, and a frame whose file changed meanwhile is [`ReadFrame::Changed`].
fn read_reviewed(
    walker: &mut Walker<'_>,
    rel: &str,
    path: &Path,
    recheck: bool,
) -> Option<ReadFrame> {
    let Some(frame) = Frame::resolve_in(walker, rel) else {
        return may_be_reviewed(path).then_some(ReadFrame::Lost);
    };
    let (labels, revision) = match super::super::read_with_revision(&frame.labels) {
        Ok((Some(l), rev)) if l.status == Status::Reviewed => (l, rev),
        Ok((Some(l), _)) if l.status == Status::Unreviewed => return Some(ReadFrame::Unreviewed),
        Ok(_) => return None,
        Err(e) => return Some(ReadFrame::Failed(format!("{e:#}"))),
    };
    let rec = match frame.record() {
        Ok(rec) => rec,
        Err(e) => return Some(ReadFrame::Failed(format!("{e:#}"))),
    };
    if recheck && super::super::revision(&frame.labels).ok().as_ref() != Some(&revision) {
        return Some(ReadFrame::Changed);
    }
    Some(ReadFrame::Reviewed(Box::new((
        frame, labels, rec, revision,
    ))))
}

/// [`reviewed_frames`] that `filter` keeps, split after filtering (so both sides hold kept
/// frames); also how many the filter left out and what could not be looked at.
pub fn reviewed_frames_filtered(
    dir: &Path,
    classes: &[String],
    split: &SplitConfig,
    filter: &ClassFilter,
) -> Selection {
    select_with(dir, classes, split, filter, false, &|_| {}, &|| false)
}

/// [`reviewed_frames_filtered`] for a reader that keeps what it read beside the label files (the
/// benchmark's "Your cameras" set and its ground-truth snapshot, `crate::benchmark::cameras`): each
/// label file's revision is read again after its sidecar, and a frame whose file changed
/// meanwhile (a save during the walk) is left out and counted ([`Selection::changed`]). Reads only:
/// no lock is taken and nothing is written.
pub fn reviewed_snapshot(
    dir: &Path,
    classes: &[String],
    split: &SplitConfig,
    filter: &ClassFilter,
) -> Selection {
    select_with(dir, classes, split, filter, true, &|_| {}, &|| false)
}

/// Label files read between two [`ExportStep::Reading`] reports (the walk's threads share one
/// count), and always the last one.
const READ_REPORT_EVERY: usize = 64;

/// [`reviewed_frames_filtered`], telling `progress` how far the walk is. Once `stop` says yes the
/// walk reads no more label files: the selection is then incomplete, and the caller must ask
/// `stop` again before using it.
pub(super) fn select_with(
    dir: &Path,
    classes: &[String],
    split: &SplitConfig,
    filter: &ClassFilter,
    recheck: bool,
    progress: ProgressFn<'_>,
    stop: StopFn<'_>,
) -> Selection {
    let mut filtered_out = 0;
    let mut changed = 0;
    let (mut pending, mut off_class_list, mut unreadable_frames) = (0, 0, 0);
    let (mut unseen, mut unseen_frames) = (Unseen::new(dir), 0);
    let mut unreadable = Vec::new();
    let mut unsure = BTreeSet::new();
    let flat_of = |rel: &str| layout::parse_rel(rel).map(|r| flat_name(&r));
    let mut revisions = BTreeMap::new();
    // Every warning, and the same without the counted frames' ([`Selection::other_warnings`]).
    let mut warnings = Vec::new();
    let mut other_warnings = Vec::new();
    let mut frames = Vec::new();
    progress(ExportStep::Listing);
    let scan = super::super::scan_labels(dir);
    let of = scan.files.len();
    progress(ExportStep::Reading { done: 0, of });
    let read_count = std::sync::atomic::AtomicUsize::new(0);
    for folder in &scan.unreadable {
        warnings.push(format!(
            "{} could not be read, or not to its end, so some or all of its frames are not in this \
             export; check the folder's permissions and the drive, then export again",
            folder.display()
        ));
    }
    other_warnings.clone_from(&warnings);
    let mut lost: Vec<String> = scan
        .orphans
        .iter()
        .filter(|(_, path)| may_be_reviewed(path))
        .map(|(rel, _)| rel.clone())
        .collect();
    // [`Selection::label_days`], and the days the filter left a frame out of.
    let (mut label_days, mut filtered_days) = (BTreeSet::new(), BTreeSet::new());
    let day_of = |rel: &str| layout::parse_rel(rel).map(|r| (r.camera, r.date));
    // Read on the walk's threads, judged here in the list's order, so the warnings keep theirs.
    let walker = Walker::new(dir);
    let read = super::super::queue::over_days(&scan.files, &|day| {
        let mut walker = walker.clone();
        day.iter()
            .filter_map(|(rel, path)| {
                if stop() {
                    return None;
                }
                let read = read_reviewed(&mut walker, rel, path, recheck);
                let done = read_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if done.is_multiple_of(READ_REPORT_EVERY) || done == of {
                    progress(ExportStep::Reading { done, of });
                }
                Some((rel.clone(), read?))
            })
            .collect()
    });
    for (rel, read) in read {
        let (frame, labels, rec, revision) = match read {
            ReadFrame::Lost => {
                if unseen.frame(&rel) {
                    unseen_frames += 1;
                    label_days.extend(day_of(&rel));
                }
                lost.push(rel);
                continue;
            }
            ReadFrame::Failed(e) => {
                unsure.extend(flat_of(&rel));
                label_days.extend(day_of(&rel));
                unreadable_frames += 1;
                let w = format!("{rel}: {}; left out", without_verbatim(&e));
                unreadable.push(w.clone());
                warnings.push(w);
                continue;
            }
            ReadFrame::Changed => {
                unsure.extend(flat_of(&rel));
                label_days.extend(day_of(&rel));
                changed += 1;
                continue;
            }
            ReadFrame::Unreviewed => {
                label_days.extend(day_of(&rel));
                continue;
            }
            ReadFrame::Reviewed(read) => *read,
        };
        let unknown: BTreeSet<&str> = labels
            .training()
            .filter(|b| !classes.contains(&b.label))
            .map(|b| b.label.as_str())
            .collect();
        if !unknown.is_empty() {
            off_class_list += 1;
            label_days.extend(day_of(&rel));
            warnings.push(format!(
                "{rel}: label(s) {} are not in the class list; left out (review it again or add \
                 the class)",
                unknown.into_iter().collect::<Vec<_>>().join(", ")
            ));
            continue;
        }
        if labels.boxes.iter().any(|b| b.state == BoxState::Pending) {
            pending += 1;
            label_days.extend(day_of(&rel));
            warnings.push(format!("{rel}: reviewed but has pending boxes; left out"));
            continue;
        }
        if !filter.keeps(&labels) {
            filtered_out += 1;
            filtered_days.insert((frame.rel.camera, frame.rel.date));
            continue;
        }
        revisions.insert(flat_name(&frame.rel), revision);
        frames.push(ExportFrame {
            name: flat_name(&frame.rel),
            rel: frame.rel,
            image: frame.jpg,
            width: rec.width,
            height: rec.height,
            buckets: rec.buckets,
            split: Split::Train,
            labels,
            floor: None,
        });
    }
    label_days.retain(|d| !filtered_days.contains(d));
    let splits = assign_splits(&groups_of(&frames), split);
    set_splits(&mut frames, &splits);
    unsure.extend(lost.iter().filter_map(|rel| flat_of(rel)));
    if !lost.is_empty() {
        let w = lost_warning(&lost);
        other_warnings.push(w.clone());
        warnings.push(w);
    }
    Selection {
        frames,
        warnings,
        other_warnings,
        pending,
        off_class_list,
        unreadable_frames,
        unreadable,
        filtered_out,
        lost_frames: lost.len(),
        unseen_frames,
        unreadable_folders: scan.unreadable.len(),
        revisions,
        changed,
        unsure,
        unreadable_dirs: scan.unreadable,
        label_days,
    }
}

/// `text` with Windows' verbatim path prefixes (`\\?\C:\...`, `\\?\UNC\server\...`) spelled as
/// plain paths: an error names a file by its canonical path, which a reader would not type.
fn without_verbatim(text: &str) -> String {
    text.replace(r"\\?\UNC\", r"\\").replace(r"\\?\", "")
}

/// What a size floor would do to the reviewed frames of a folder ([`floor_counts`]): the numbers of
/// a settings card, before any export.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct FloorCounts {
    /// Reviewed frames an export would hold.
    pub frames: usize,
    /// Their training boxes per class (accepted or added, no ignore region).
    pub boxes: BTreeMap<String, usize>,
    /// Of `boxes`, those under the floor: ignore regions in the next export.
    pub under: BTreeMap<String, usize>,
    /// Frames holding at least one box under the floor.
    pub frames_with: usize,
    /// Of them, frames left with no label but ignore regions (a training run leaves them out).
    pub frames_only: usize,
    /// What the walk could not read ([`reviewed_frames_filtered`]).
    pub warnings: Vec<String>,
}

/// The training boxes of the reviewed frames of `dir` under `floor`, per class, and the frames they
/// are on: what an export with that floor would turn into ignore regions. Reads only (the walk of
/// an export); slow on a large folder, so call it off the async threads (`server::blocking`).
pub fn floor_counts(dir: &Path, classes: &[String], floor: SizeFloor) -> FloorCounts {
    let sel = reviewed_frames_filtered(
        dir,
        classes,
        &SplitConfig::default(),
        &ClassFilter::default(),
    );
    let mut out = FloorCounts {
        frames: sel.frames.len(),
        warnings: sel.warnings,
        ..FloorCounts::default()
    };
    for f in sel.frames {
        let f = ExportFrame {
            floor: Some(floor),
            ..f
        };
        let mut under = 0usize;
        for b in f.placed(|b| b.is_training() && !b.is_ignore()) {
            *out.boxes.entry(b.label.clone()).or_default() += 1;
            if f.under_floor(b) {
                *out.under.entry(b.label.clone()).or_default() += 1;
                under += 1;
            }
        }
        if under > 0 {
            out.frames_with += 1;
            out.frames_only += usize::from(!f.boxes().iter().any(|b| !b.difficult));
        }
    }
    out
}

/// An unreviewed frame's labels as a save could leave them: pending boxes resolved, training
/// boxes only, without the flagged boxes a reviewer has yet to decide.
pub(super) fn preview(labels: &LabelFile) -> LabelFile {
    LabelFile {
        boxes: labels
            .boxes
            .iter()
            .filter(|b| !super::super::needs_decision(b))
            .map(|b| LabelBox {
                state: super::super::resolve_pending(b),
                ..b.clone()
            })
            .filter(LabelBox::is_training)
            .collect(),
        ..labels.clone()
    }
}

/// The review queue's frames that are not reviewed or skipped, with their labels (saved or
/// pre-filled with the boxes of `classes` not in `hidden`) and size.
pub(super) fn unreviewed_queue_frames(
    dir: &Path,
    classes: &[String],
    hidden: &[String],
    warnings: &mut Vec<String>,
) -> Vec<(Frame, LabelFile, u32, u32)> {
    let mut out = Vec::new();
    let mut walker = Walker::new(dir);
    let (queued, unread) =
        super::super::queue::candidates_checked(dir, super::super::queue::QueueSource::Queue);
    warnings.extend(unread.into_iter().map(|why| {
        format!(
            "{}: the review queue could not be read, so its frames are not in this export; export \
             again once it can be",
            without_verbatim(&why)
        )
    }));
    for c in queued {
        let Some(frame) = Frame::resolve_in(&mut walker, &c.rel) else {
            continue;
        };
        let (rec, labels) = match (frame.record(), frame.labels()) {
            (Ok(r), Ok(l)) => (r, l),
            (Err(e), _) | (_, Err(e)) => {
                warnings.push(format!("{}: {e:#}; left out", c.rel));
                continue;
            }
        };
        let labels = match labels {
            Some(l) if l.status != Status::Unreviewed => continue,
            Some(l) => l,
            None => super::super::prefill(&rec, classes, hidden),
        };
        out.push((frame, labels, rec.width, rec.height));
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
