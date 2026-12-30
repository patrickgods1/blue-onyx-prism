//! How every bulk edit goes over the frames of a folder: find, limit, edit.
//!
//! 1. **Find** the frames it has something to do on, on the walk's threads, each label file read once:
//!    the unreviewed frames a Review queue lists, in queue order ([`find_unreviewed`]), or every
//!    label file, in the order of the folders ([`queue::over_days`], [`queue::labelled_map`]).
//! 2. A dry run answers with what the find counted on all of them; a run takes the first `limit`.
//! 3. **Edit** those one at a time on the calling thread, each read again and written under the label
//!    write lock ([`super::super::update`]), so a frame changed since the find gets what fits it now.
//!
//! [`edit_found`] is steps 2 and 3. [`super::bulk_accept`] has a limit rule of its own, for the dry run
//! too, and calls [`edit_frame`] for each frame.

use super::super::super::layout::Walker;
use super::super::super::record::Record;
use super::super::queue::{self, Filters, StatusFilter};
use super::super::{Frame, LabelFile, Status};
use super::{BulkOutcome, Edited, LISTED};
use std::path::Path;

/// The width and height of a frame, from its sidecar.
pub(super) type Size = (u32, u32);

/// A frame an edit has something to do on: its path, what the find counted on it, and what else the
/// edit needs of the find (its [`Size`], say; `()` for nothing).
pub(super) type Found<K> = (String, (Edited, K));

/// The label file to write and what was changed on it; None: nothing to do, nothing is written.
pub(super) type Change = anyhow::Result<Option<(LabelFile, Edited)>>;

/// What `look` finds on the unreviewed frames of `dir` that `filters` (status forced) and `keep`
/// select, in queue order. `look` gets a frame's sidecar and label file (None: never opened) on a
/// thread of the walk; `keep` runs on this thread and is asked only about frames `look` found
/// something on.
pub(super) fn find_unreviewed<T: Send>(
    dir: &Path,
    filters: &Filters,
    keep: &dyn Fn(&str) -> bool,
    look: &(dyn Fn(&Record, Option<&LabelFile>) -> Option<T> + Sync),
) -> Vec<(String, T)> {
    let mut f = filters.clone();
    f.status = StatusFilter::Is(Status::Unreviewed);
    let mut found = queue::listed_map(dir, &f, look);
    found.retain(|(rel, _)| keep(rel));
    found
}

/// The outcome a run starts from: the frames `found` counted and, for a dry run, the first
/// [`LISTED`] of them named as `done`.
pub(super) fn listed<T>(found: &[(String, T)], dry_run: bool) -> BulkOutcome {
    let mut out = BulkOutcome {
        eligible: found.len(),
        ..BulkOutcome::default()
    };
    if dry_run {
        out.done = found.iter().take(LISTED).map(|(r, _)| r.clone()).collect();
    }
    out
}

/// `edit` the first `limit` frames of `found` ([`edit_frame`]); `dry_run` only adds up what the find
/// counted on all of them. A frame `edit` finds nothing on any more is passed over, or failed with the
/// words of `unchanged`.
pub(super) fn edit_found<K>(
    dir: &Path,
    found: &[Found<K>],
    limit: usize,
    dry_run: bool,
    unchanged: Option<&str>,
    edit: &dyn Fn(Option<LabelFile>, &Frame, &K) -> Change,
) -> BulkOutcome {
    let mut out = listed(found, dry_run);
    if dry_run {
        for (_, (n, _)) in found {
            out.add(*n);
        }
        return out;
    }
    let mut walker = Walker::new(dir);
    for (rel, (_, known)) in found.iter().take(limit) {
        match edit_frame(&mut walker, rel, |cur, frame| edit(cur, frame, known)) {
            Ok(Some(n)) => {
                out.add(n);
                out.done(rel);
            }
            Ok(None) => {
                if let Some(why) = unchanged {
                    out.failed(rel, why);
                }
            }
            Err(e) => out.failed(rel, &format!("{e:#}")),
        }
    }
    out
}

/// `edit` the label file of `rel` as it is now (None: it has none), under the write lock
/// ([`super::super::update`]). Returns what was changed; None: nothing, and nothing was written.
pub(super) fn edit_frame(
    walker: &mut Walker<'_>,
    rel: &str,
    edit: impl FnOnce(Option<LabelFile>, &Frame) -> Change,
) -> anyhow::Result<Option<Edited>> {
    let frame =
        Frame::resolve_in(walker, rel).ok_or_else(|| anyhow::anyhow!("the frame is gone"))?;
    let mut done = None;
    super::super::update(&frame.labels, |cur| {
        Ok(edit(cur, &frame)?.map(|(file, n)| {
            done = Some(n);
            file
        }))
    })?;
    Ok(done)
}

/// The [`Change`] of an edit that works on the boxes of `cur` in place.
pub(super) fn change(
    cur: Option<LabelFile>,
    edit: impl FnOnce(&mut LabelFile) -> Edited,
) -> Change {
    let Some(mut file) = cur else {
        return Ok(None);
    };
    let n = edit(&mut file);
    Ok(n.any().then_some((file, n)))
}
