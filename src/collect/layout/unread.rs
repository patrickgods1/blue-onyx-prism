//! The reads of the dataset folder that say when they failed: a folder's entries ([`list`]), a day's
//! index ([`index_lines`]) and the review queue ([`queue_lines`]). So a caller can tell what it could
//! not read from what is empty, and the log tells of each such file or folder once, not at every read,
//! until it reads again ([`note`]).

use super::lines::{JsonLines, try_lines};
use super::review_queue::ReviewLine;
use super::{file_gone, index_root};
use crate::collect::record::IndexLine;
use crate::sync::LockExt as _;
use serde::de::DeserializeOwned;
use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fs::FileType;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The files and folders the log told of, until they read again.
static UNREAD: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());

/// `path` was read, or could not be (`failed`: why): a warning the first time in a row. True when it
/// warned.
fn note(path: &Path, failed: Option<&str>) -> bool {
    let mut told = UNREAD.lock_recover();
    let Some(why) = failed else {
        told.remove(path);
        return false;
    };
    let first = told.insert(path.to_path_buf());
    drop(told);
    if first {
        tracing::warn!(
            "{why}: the frames it lists or holds are left out of lists and counts until it can be \
             read again. Another program may be using it, the drive may be away, or this account may \
             not be allowed to read it"
        );
    }
    first
}

/// The lines of `path`. Not found is an empty file only when it is `gone`, else one that could not be
/// read: Windows answers "not found" for every file of a share or drive that is away.
fn lines_of<T: DeserializeOwned>(path: &Path, gone: impl Fn() -> bool) -> JsonLines<T> {
    let not_found = |r: &std::io::Result<JsonLines<T>>| {
        r.as_ref().is_err_and(|e| e.kind() == ErrorKind::NotFound)
    };
    let mut read = try_lines(path);
    if not_found(&read) {
        if gone() {
            read = Ok(JsonLines::default());
        } else {
            // Made in between, or the folder is back.
            read = try_lines(path);
        }
    }
    let read = read.unwrap_or_else(|e| JsonLines::unread(path, &e));
    note(path, read.failed.as_deref());
    read
}

/// The lines of the day index `path`, and why it could not be read ([`JsonLines::failed`]). It is
/// empty when it is gone from its day folder, or that folder from the dataset ([`file_gone`]).
pub(crate) fn index_lines(path: &Path) -> JsonLines<IndexLine> {
    let day = path.parent().unwrap_or(path);
    lines_of(path, || {
        file_gone(path, day) || file_gone(day, index_root(day))
    })
}

/// The lines of the review queue `path`, and why it could not be read ([`JsonLines::failed`]). It is
/// empty when it is gone from the dataset folder ([`file_gone`]); a dataset folder that is not there
/// yet is the caller's to know ([`super::queue_unread`]).
pub(crate) fn queue_lines(path: &Path) -> JsonLines<ReviewLine> {
    lines_of(path, || file_gone(path, path.parent().unwrap_or(path)))
}

/// What [`list`] found in a folder.
#[derive(Debug, Default)]
pub(crate) struct Listing {
    /// Its entries, those read before a failure too, in the disk's order.
    pub entries: Vec<(OsString, FileType)>,
    /// It is there and could not be listed, or not to its end: entries may be missing.
    pub failed: bool,
}

/// The entries of `folder`, a folder of the dataset `dir`. One that is gone ([`file_gone`]) has none;
/// "not found" while `dir` cannot be looked at is a failure like any other.
///
/// The listing ends at the first error of the listing itself: what comes after it is not known, and
/// Windows can answer the same error for ever. An entry whose type cannot be told is left out, the
/// others are read, and the listing counts as failed too.
pub(crate) fn list(folder: &Path, dir: &Path) -> Listing {
    let mut out = Listing::default();
    let mut failed = None;
    match std::fs::read_dir(folder) {
        Ok(entries) => {
            for entry in entries {
                #[cfg(test)]
                let entry = broken_at(folder, out.entries.len()).map_or(entry, Err);
                match entry {
                    Ok(e) => match e.file_type() {
                        Ok(t) => out.entries.push((e.file_name(), t)),
                        // Deleted since it was listed.
                        Err(e) if e.kind() == ErrorKind::NotFound => {}
                        Err(e) => failed = Some(e),
                    },
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound && file_gone(folder, dir) => {}
        Err(e) => failed = Some(e),
    }
    out.failed = failed.is_some();
    let why = failed.map(|e| format!("{}: {e}", folder.display()));
    note(folder, why.as_deref());
    out
}

/// Folders whose listing breaks off, and after how many entries ([`break_off`]).
#[cfg(test)]
static BROKEN: Mutex<Vec<(PathBuf, usize)>> = Mutex::new(Vec::new());

/// The error a test wants from the listing of `folder` once `read` entries are in.
#[cfg(test)]
pub(crate) fn broken_at(folder: &Path, read: usize) -> Option<std::io::Error> {
    let broken = BROKEN.lock_recover();
    let here = broken
        .iter()
        .any(|(p, after)| p == folder && read >= *after);
    here.then(|| std::io::Error::other("a test broke it off"))
}

/// The listing of a folder breaks off until this is dropped ([`break_off`]).
#[cfg(test)]
pub(crate) struct BrokenOff(PathBuf);

#[cfg(test)]
impl Drop for BrokenOff {
    fn drop(&mut self) {
        BROKEN.lock_recover().retain(|(p, _)| *p != self.0);
    }
}

/// Let the listing of `folder` fail after `after` entries, as a share that drops does. Tests only.
#[cfg(test)]
pub(crate) fn break_off(folder: &Path, after: usize) -> BrokenOff {
    BROKEN.lock_recover().push((folder.to_path_buf(), after));
    BrokenOff(folder.to_path_buf())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_log_tells_of_an_unreadable_file_once_until_it_reads_again() {
        let dir = crate::test_dirs::TempDir::new("unread-note");
        let path = dir.join("index.jsonl");
        assert!(note(&path, Some("held")));
        assert!(!note(&path, Some("held")), "not at every read");
        assert!(!note(&path, None));
        assert!(note(&path, Some("held")), "a new failure is told again");
        note(&path, None);
    }

    #[test]
    fn a_listing_that_breaks_off_says_so_and_keeps_what_it_read() {
        let tmp = crate::test_dirs::TempDir::new("unread-list");
        let dir = tmp.join("day");
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..5 {
            std::fs::write(dir.join(format!("f{i}")), b"x").unwrap();
        }
        let whole = list(&dir, &tmp);
        assert_eq!((whole.entries.len(), whole.failed), (5, false));
        let broken = break_off(&dir, 2);
        let part = list(&dir, &tmp);
        assert_eq!((part.entries.len(), part.failed), (2, true));
        drop(broken);
        assert!(!list(&dir, &tmp).failed);
        // Gone, with the dataset folder there: nothing in it. With that away too, nobody knows.
        let gone = list(&tmp.join("no-such-day"), &tmp);
        assert_eq!((gone.entries.len(), gone.failed), (0, false));
        let away = tmp.join("away");
        assert!(list(&away.join("day"), &away).failed);
    }

    /// "Not found" says that a file is not there only while its folder can be looked at.
    #[test]
    fn a_file_not_found_in_a_folder_that_is_away_is_unread() {
        let tmp = crate::test_dirs::TempDir::new("unread-away");
        let day = tmp.join("day/drive/2026-12-01");
        std::fs::create_dir_all(&day).unwrap();
        let index = |day: &Path| index_lines(&day.join("index.jsonl"));
        assert_eq!((index(&day).failed, index(&day).lines.len()), (None, 0));
        // A day deleted since it was listed: gone, as `list` has it.
        assert_eq!(index(&tmp.join("day/drive/2026-12-02")).failed, None);
        let queue = |dir: &Path| queue_lines(&dir.join("review-queue.jsonl"));
        assert_eq!(queue(&tmp).failed, None);
        let away = tmp.join("away");
        assert!(index(&away.join("day/drive/2026-12-01")).failed.is_some());
        let q = queue(&away);
        assert!(q.failed.is_some());
        assert_eq!(q.left_out(), 1);
    }
}
