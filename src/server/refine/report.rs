//! The dataset check's reports as the server reads them: the full check's ([`read_report`]), the
//! quick check's ([`read_quick_report`]), the one the recall tables are drawn from
//! ([`recall_report`]), and how many frames the newer one judged ([`check_covered`], read again only
//! when a report file changed). Reads only; the check writes them ([`report`]).

use crate::sync::LockExt;
use crate::training::refine::report::{self, RefineReport};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::time::SystemTime;

/// The full check's report in `dir` and what is wrong with it: `(None, None)` when there is none
/// (never an error), `(None, Some(why))` when it does not read or is a later build's.
pub(super) fn read_report(dir: &Path) -> (Option<RefineReport>, Option<String>) {
    report::read(&report::report_path(dir))
}

/// The quick check's report in `dir` (`refine/report-quick.json`), as [`read_report`] reads.
pub(super) fn read_quick_report(dir: &Path) -> (Option<RefineReport>, Option<String>) {
    report::read(&report::quick_report_path(dir))
}

/// The report the recall tables are drawn from (the Coverage and Too small cards, the coverage
/// route's recall columns, the floor's suggested input): the full check's when one reads, else the
/// quick check's; each says which it is by its `mode`.
pub(in crate::server) fn recall_report(dir: &Path) -> Option<RefineReport> {
    read_report(dir).0.or_else(|| read_quick_report(dir).0)
}

/// The frames the last check of `dir` judged (`frames_checked` of the newer of the full and the
/// quick check's reports, by `created`, as the Findings card picks it: `RefineFloor.reports`); None
/// when neither reads. Judged, not selected: a quick check judges only the frames its model never
/// saw, and a cancelled or failed full check only its finished folds' frames. Read again only when
/// either file changed ([`COVERED`]): the strip asks on every poll.
pub(in crate::server) fn check_covered(dir: &Path) -> Option<u64> {
    check_covered_in(&COVERED, dir, &|p| report::read(p).0)
}

/// A report file as [`COVERED`] keys it: not there, or its length and modification time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FileStamp {
    Missing,
    File(u64, SystemTime),
}

/// The stamp of `path`; None when it cannot be told (then nothing is kept). Stricter than
/// [`crate::benchmark::search::file_stamp`], where an unreadable file is a missing one: a report
/// that cannot be stamped is read again at every ask, never answered from an old read.
fn file_stamp(path: &Path) -> Option<FileStamp> {
    match std::fs::metadata(path) {
        Ok(m) => Some(FileStamp::File(m.len(), m.modified().ok()?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(FileStamp::Missing),
        Err(_) => None,
    }
}

/// [`check_covered`]'s answer per review folder, with the stamps of the two reports it was read
/// from (full, quick).
type CoveredCache = Mutex<BTreeMap<std::path::PathBuf, ([FileStamp; 2], Option<u64>)>>;

/// The process's [`check_covered`] answers.
static COVERED: CoveredCache = Mutex::new(BTreeMap::new());
/// Most folders whose answer is kept.
const COVERED_KEEP: usize = 8;

/// [`check_covered`] with its cache and its reader (`read`: the report at a path, None when it is
/// not there, damaged or newer): stamps first, then the reads, so a file changed between the two is
/// kept under its older stamp and read again next time.
fn check_covered_in(
    cache: &CoveredCache,
    dir: &Path,
    read: &dyn Fn(&Path) -> Option<RefineReport>,
) -> Option<u64> {
    let paths = [report::report_path(dir), report::quick_report_path(dir)];
    let stamps = match (file_stamp(&paths[0]), file_stamp(&paths[1])) {
        (Some(f), Some(q)) => Some([f, q]),
        _ => None,
    };
    if let Some(st) = stamps
        && let Some((_, frames)) = cache.lock_recover().get(dir).filter(|(k, _)| *k == st)
    {
        return *frames;
    }
    let newer = match (read(&paths[0]), read(&paths[1])) {
        (Some(f), Some(q)) => Some(if q.created > f.created { q } else { f }),
        (Some(r), None) | (None, Some(r)) => Some(r),
        (None, None) => None,
    };
    let frames = newer.map(|r| r.frames_checked as u64);
    if let Some(st) = stamps {
        let mut kept = cache.lock_recover();
        if kept.len() >= COVERED_KEEP && !kept.contains_key(dir) {
            kept.clear();
        }
        kept.insert(dir.to_path_buf(), (st, frames));
    }
    frames
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
