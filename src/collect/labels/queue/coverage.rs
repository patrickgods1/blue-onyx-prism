//! Where a folder's review stands ([`Tally`]): frames reviewed and to review, boxes waiting, and the
//! training boxes per class, scene and camera ([`ClassCoverage`]). One walk over every frame that
//! reads the label files, never the sidecars.

use super::super::super::layout::Walker;
use super::super::scan::Unseen;
use super::super::{BoxState, Frame, LabelFile, Status};
use super::filters::{AutoFilter, QueueSource};
use super::walk::{Candidate, by_day, candidates_checked};
use crate::parallel;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Reviewed boxes of one class ([`Tally::coverage`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ClassCoverage {
    pub boxes: u64,
    /// scene -> boxes.
    pub by_scene: BTreeMap<String, u64>,
    /// camera -> boxes.
    pub by_camera: BTreeMap<String, u64>,
}

/// Where a folder's review stands, in one walk over its frames ([`tally`]): what the Train area's
/// status strip and the Dataset tab's coverage table show.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Tally {
    /// Every frame of the review queue and the index files that still exists.
    pub frames: u64,
    pub reviewed: u64,
    pub skipped: u64,
    /// Frames not reviewed or skipped yet.
    pub to_review: u64,
    /// Those of them in `review-queue.jsonl`, what the Review tab shows by default.
    pub queued_to_review: u64,
    /// Pending boxes on the frames to review. Boxes only a sidecar proposes (a frame with no
    /// label file) are not counted: reading every sidecar is what this walk avoids.
    pub pending_boxes: u64,
    /// Frames to review with no label file (only their sidecar's predictions): while this is above
    /// 0, `pending_boxes` undercounts the boxes to review.
    pub unfiled_to_review: u64,
    /// Of `pending_boxes`, those on frames of `review-queue.jsonl` (the Review list): what the
    /// Train area calls the boxes to review.
    pub queued_pending_boxes: u64,
    /// Of `unfiled_to_review`, frames of `review-queue.jsonl`.
    pub queued_unfiled: u64,
    /// Frames to review that no auto-label run has looked at ([`AutoFilter::Never`]).
    pub never_auto_labelled: u64,
    /// Training boxes of reviewed frames, per label as written (the export's rule: accepted and
    /// added boxes, unsure ones left out, [`super::super::LabelBox::is_ignore`]); a page maps the labels through
    /// the wanted classes before it shows them (aliases merged, unwanted classes out).
    pub coverage: BTreeMap<String, ClassCoverage>,
    /// Frames left out: unreadable label file, or the frame could not be looked at (`Unseen`); and 1
    /// for each file or folder that could not be read and may list more ([`candidates_checked`]).
    pub unreadable: u64,
    /// The (camera, date) of every reviewed frame, from its path (`<scene>/<camera>/<date>/...`,
    /// as the exports and the dataset check group frames): one camera's day in two scene folders
    /// is one. Sent as its count, [`Tally::reviewed_camera_days`].
    #[serde(skip)]
    pub reviewed_days: BTreeSet<(String, String)>,
}

impl ClassCoverage {
    fn merge(&mut self, other: Self) {
        let Self {
            boxes,
            by_scene,
            by_camera,
        } = other;
        self.boxes += boxes;
        for (scene, n) in by_scene {
            *self.by_scene.entry(scene).or_default() += n;
        }
        for (camera, n) in by_camera {
            *self.by_camera.entry(camera).or_default() += n;
        }
    }
}

impl Tally {
    /// Add the counts of another part of the walk.
    pub(super) fn merge(&mut self, other: Self) {
        let Self {
            frames,
            reviewed,
            skipped,
            to_review,
            queued_to_review,
            pending_boxes,
            unfiled_to_review,
            queued_pending_boxes,
            queued_unfiled,
            never_auto_labelled,
            coverage,
            unreadable,
            reviewed_days,
        } = other;
        self.frames += frames;
        self.reviewed += reviewed;
        self.skipped += skipped;
        self.to_review += to_review;
        self.queued_to_review += queued_to_review;
        self.pending_boxes += pending_boxes;
        self.unfiled_to_review += unfiled_to_review;
        self.queued_pending_boxes += queued_pending_boxes;
        self.queued_unfiled += queued_unfiled;
        self.never_auto_labelled += never_auto_labelled;
        for (class, row) in coverage {
            self.coverage.entry(class).or_default().merge(row);
        }
        self.unreadable += unreadable;
        self.reviewed_days.extend(reviewed_days);
    }

    /// Distinct (camera, date) among the reviewed frames: the dataset check's groups.
    pub fn reviewed_camera_days(&self) -> u64 {
        self.reviewed_days.len() as u64
    }

    pub(super) fn add(&mut self, c: &Candidate, labels: Option<&LabelFile>) {
        self.frames += 1;
        match labels.map(|l| l.status) {
            Some(Status::Reviewed) => {
                self.reviewed += 1;
                if let Some(day) = camera_day(&c.rel) {
                    self.reviewed_days.insert(day);
                }
            }
            Some(Status::Skipped) => self.skipped += 1,
            _ => {
                self.to_review += 1;
                self.queued_to_review += u64::from(c.queued);
                self.never_auto_labelled += u64::from(AutoFilter::Never.matches(labels));
                match labels {
                    Some(l) => {
                        let n = l
                            .boxes
                            .iter()
                            .filter(|b| b.state == BoxState::Pending)
                            .count() as u64;
                        self.pending_boxes += n;
                        if c.queued {
                            self.queued_pending_boxes += n;
                        }
                    }
                    None => {
                        self.unfiled_to_review += 1;
                        self.queued_unfiled += u64::from(c.queued);
                    }
                }
            }
        }
        if let Some(l) = labels.filter(|l| l.status == Status::Reviewed) {
            for b in l.training().filter(|b| !b.is_ignore()) {
                let row = self.coverage.entry(b.label.clone()).or_default();
                row.boxes += 1;
                *row.by_scene.entry(c.scene.clone()).or_default() += 1;
                *row.by_camera.entry(c.camera.clone()).or_default() += 1;
            }
        }
    }
}

/// The (camera, date) of frame `rel` (`<scene>/<camera>/<date>/<stem>.jpg`); None for another
/// shape.
pub(super) fn camera_day(rel: &str) -> Option<(String, String)> {
    let mut parts = rel.split('/');
    let (_scene, camera, date, _file) =
        (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
    (parts.next().is_none() && !camera.is_empty() && !date.is_empty())
        .then(|| (camera.to_string(), date.to_string()))
}

/// The [`Tally`] of `dir`. Reads the label files, never the sidecars, so it costs about one small
/// file per frame; a caller on a request path keeps the answer ([`crate::server`]'s Train area
/// does).
pub fn tally(dir: &Path) -> Tally {
    tally_on(dir, None)
}

/// [`tally`] on `threads` threads (None: as many as a walk of that size takes).
pub(super) fn tally_on(dir: &Path, threads: Option<usize>) -> Tally {
    let (all, unread) = candidates_checked(dir, QueueSource::All);
    let threads = threads.unwrap_or_else(|| parallel::walk_threads_over(all.len()));
    let days = by_day(all);
    let walker = Walker::new(dir);
    let parts = parallel::map_all_at(days.len(), threads, parallel::Spawned::Background, &|i| {
        let mut walker = walker.clone();
        let mut t = Tally::default();
        let mut unseen = Unseen::new(dir);
        for c in days.get(i).map_or(&[][..], Vec::as_slice) {
            let Some(frame) = Frame::resolve_in(&mut walker, &c.rel) else {
                t.unreadable += u64::from(unseen.frame(&c.rel));
                continue;
            };
            match frame.labels() {
                Ok(labels) => t.add(c, labels.as_ref()),
                Err(_) => t.unreadable += 1,
            }
        }
        t
    });
    let mut t = Tally {
        unreadable: unread.len() as u64,
        ..Tally::default()
    };
    for part in parts {
        t.merge(part);
    }
    t
}
