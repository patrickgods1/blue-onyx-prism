//! Walks over label files whichever queue their frames are in: the files the filters select
//! ([`labelled`], [`labelled_map`], [`labelled_map_checked`]), a list of files by day folder
//! ([`over_days`]) and the parked-spot observations of the reviewed frames ([`reviewed_obs`]).

use super::super::super::layout::{self, Walker};
use super::super::bulk::Wanted;
use super::super::need;
use super::super::scan::Unseen;
use super::super::{Frame, LabelFile, Status};
use super::filters::Filters;
use super::frame_classes::file_labels;
use super::walk::{Candidate, by_day, day_of};
use crate::parallel;
use std::path::{Path, PathBuf};

/// The parked-spot observations of the reviewed frames among `all` (the candidates of `dir`), by
/// the export's rules ([`need::spot_obs`]: the one way the review index makes them too,
/// [`super::super::index::reviewed_obs`]), in frame order. Reads the label file of every frame and the
/// sidecar of reviewed ones with a training box (their size).
pub fn reviewed_obs(
    dir: &Path,
    all: Vec<Candidate>,
    wanted: &Wanted<'_>,
) -> Vec<super::super::statics::Obs> {
    let threads = parallel::walk_threads_over(all.len());
    let days = by_day(all);
    let walker = Walker::new(dir);
    let parts = parallel::map_all_at(days.len(), threads, parallel::Spawned::Background, &|i| {
        let mut walker = walker.clone();
        let mut out = Vec::new();
        for c in days.get(i).map_or(&[][..], Vec::as_slice) {
            let Some(frame) = Frame::resolve_in(&mut walker, &c.rel) else {
                continue;
            };
            let Ok(Some(labels)) = frame.labels() else {
                continue;
            };
            if labels.status != Status::Reviewed {
                continue;
            }
            let boxes = need::of_file(&labels, Some(wanted));
            if !boxes.iter().any(|b| b.has(need::TRAINING)) {
                continue;
            }
            let Ok(rec) = frame.record() else {
                continue;
            };
            out.push((c.rel.clone(), rec.width, rec.height, boxes));
        }
        out
    });
    let mut frames: Vec<_> = parts.into_iter().flatten().collect();
    frames.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    frames
        .iter()
        .flat_map(|(rel, w, h, boxes)| need::spot_obs(rel, *w, *h, boxes, wanted.classes))
        .collect()
}

/// A label file with its frame, as [`super::super::label_files`] lists it.
type Listed = (String, PathBuf);

/// `each` on the runs of one day folder in `files` (a list in [`super::super::label_files`]'s order), on
/// the threads a walk of that size takes; the results in `files`' order. For read walks only: label
/// writes stay on one thread.
pub(in crate::collect::labels) fn over_days<T: Send>(
    files: &[Listed],
    each: &(dyn Fn(&[Listed]) -> Vec<T> + Sync),
) -> Vec<T> {
    over_days_on(files, parallel::walk_threads_over(files.len()), each)
}

pub(super) fn over_days_on<T: Send>(
    files: &[Listed],
    threads: usize,
    each: &(dyn Fn(&[Listed]) -> Vec<T> + Sync),
) -> Vec<T> {
    let days: Vec<&[Listed]> = files
        .chunk_by(|a, b| day_of(&a.0) == day_of(&b.0))
        .collect();
    let parts = parallel::map_all_at(days.len(), threads, parallel::Spawned::Background, &|i| {
        days.get(i).map_or_else(Vec::new, |day| each(day))
    });
    parts.into_iter().flatten().collect()
}

/// Whether [`labelled`] goes on to read the file of `rel`: what its name alone says.
fn name_passes(rel: &str, f: &Filters, keep: &dyn Fn(&str) -> bool) -> bool {
    layout::parse_rel(rel).is_some_and(|r| {
        keep(rel)
            && !f.scene.as_ref().is_some_and(|s| *s != r.scene)
            && !f.camera.as_ref().is_some_and(|c| *c != r.camera)
            && f.range.may_hold_folder(&r.date)
    })
}

/// The label file at `path` of frame `rel`, when the frame's files and the bucket, time and class
/// filters of `f` let it through; an error for a label file, or a sidecar the filters need, that does
/// not read, and for a frame that could not be looked at ([`Unseen`]).
fn read_passing(
    walker: &mut Walker<'_>,
    unseen: &mut Unseen<'_>,
    f: &Filters,
    rel: &str,
    path: &Path,
) -> anyhow::Result<Option<LabelFile>> {
    let Some(frame) = Frame::resolve_in(walker, rel) else {
        anyhow::ensure!(!unseen.frame(rel), "{rel} could not be looked at");
        return Ok(None);
    };
    // The buckets a review line or an index line carries and the frame's time: the sidecar's.
    if f.bucket.is_some() || !f.range.is_any() {
        let rec = frame.record()?;
        if f.bucket.is_some_and(|b| !rec.buckets.contains(&b)) || !f.range.keeps(&rec.timestamp) {
            return Ok(None);
        }
    }
    let Some(l) = super::super::read(path)? else {
        return Ok(None);
    };
    if !f.label.is_empty() {
        let classes = file_labels(&l);
        if !f.label.iter().any(|c| classes.contains(c)) {
            return Ok(None);
        }
    }
    Ok(Some(l))
}

/// The label files of `dir` ([`super::super::label_files`], in its order) that the bucket, scene, camera,
/// time and class filters of `f` and `keep` select, read one at a time, so a caller may write between
/// them. For edits of already labelled frames, reviewed ones too: [`super::build`] only reaches what
/// `f.source` draws from (by default `review-queue.jsonl`, which a frame reviewed under "all
/// collected" is not in), so `source` is not used here, nor are `status` and `auto`. A frame whose
/// image, sidecar or label file does not read is left out.
pub fn labelled<'a>(
    dir: &'a Path,
    f: &'a Filters,
    keep: &'a dyn Fn(&str) -> bool,
) -> impl Iterator<Item = (String, LabelFile)> + 'a {
    let (mut walker, mut unseen) = (Walker::new(dir), Unseen::new(dir));
    super::super::label_files(dir)
        .into_iter()
        .filter_map(move |(rel, path)| {
            if !name_passes(&rel, f, keep) {
                return None;
            }
            let l = read_passing(&mut walker, &mut unseen, f, &rel, &path).ok()??;
            Some((rel, l))
        })
}

/// What `each` makes of the files [`labelled`] selects, in the same order, on the threads a walk
/// of that size takes: for a walk that only reads and acts afterwards. `keep` runs on this thread. What
/// does not read is left out without a word: a caller with a place to say so asks
/// [`labelled_map_checked`].
pub fn labelled_map<T: Send>(
    dir: &Path,
    f: &Filters,
    keep: &dyn Fn(&str) -> bool,
    each: &(dyn Fn(&str, LabelFile) -> Option<T> + Sync),
) -> Vec<T> {
    labelled_map_checked(dir, f, keep, each).0
}

/// [`labelled_map`], and how many files and folders could not be read: the label files (and the sidecars
/// the filters need) of the frames `f` and `keep` let through by name, and every scene, camera and day
/// folder that was not listed, or not to its end ([`super::super::LabelScan::unreadable`]), whose
/// frames nobody knows: such a folder counts whatever `f` and `keep` ask for. So does the label file of a
/// frame that could not be looked at (`Unseen`), when they let its name through. A frame that is
/// gone, or whose files are symlinks, is not one of them.
pub fn labelled_map_checked<T: Send>(
    dir: &Path,
    f: &Filters,
    keep: &dyn Fn(&str) -> bool,
    each: &(dyn Fn(&str, LabelFile) -> Option<T> + Sync),
) -> (Vec<T>, u64) {
    let scan = super::super::scan_labels(dir);
    let mut files = scan.files;
    files.retain(|(rel, _)| name_passes(rel, f, keep));
    let walker = Walker::new(dir);
    // None: the frame's file did not read.
    let made: Vec<Option<T>> = over_days(&files, &|day| {
        let mut walker = walker.clone();
        let mut unseen = Unseen::new(dir);
        day.iter()
            .filter_map(
                |(rel, path)| match read_passing(&mut walker, &mut unseen, f, rel, path) {
                    Ok(l) => each(rel, l?).map(Some),
                    Err(_) => Some(None),
                },
            )
            .collect()
    });
    let unread = scan.unreadable.len() + made.iter().filter(|m| m.is_none()).count();
    (made.into_iter().flatten().collect(), unread as u64)
}
