//! When a day folder changed, asked without reading it: the stamp two caches compare
//! ([`DayStamp`]: retention's [`crate::retention::DayCache`] and the review index), and the lengths of
//! the index files ([`IndexLengths`]), by which the collector notices frames another process added.

use super::index::INDEX_FILE;
use super::names::day_dirs_checked;
use crate::collect::record::IndexLine;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// A folder or file whose time is this close to the look (or later than it) may still change within
/// that time unseen (file times are coarse), so a stamp with such a time is not relied on.
const RACY_WINDOW: Duration = Duration::from_secs(2);

/// Whether something of the time `time` may still change unseen after a look at `now`
/// ([`RACY_WINDOW`]); so does one without a time.
fn racy(time: Option<SystemTime>, now: SystemTime) -> bool {
    time.is_none_or(|t| now.duration_since(t).map_or(true, |age| age < RACY_WINDOW))
}

/// A file as a stat sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FileStat {
    pub len: u64,
    pub modified: Option<SystemTime>,
}

impl FileStat {
    /// None when it cannot be looked at (not there, most of all).
    pub(crate) fn of(path: &Path) -> Option<Self> {
        let m = std::fs::metadata(path).ok()?;
        Some(Self {
            len: m.len(),
            modified: m.modified().ok(),
        })
    }

    /// Whether it may still change unseen after this look at `now` ([`RACY_WINDOW`]).
    pub(crate) fn racy(&self, now: SystemTime) -> bool {
        racy(self.modified, now)
    }
}

/// How a day folder looked: its own modified time and its `index.jsonl`'s length and modified time.
/// Every change a walk could see moves one of them: frames, sidecars, label files and temporary files
/// are created, renamed into place or removed in the folder (each moves the folder's time), and
/// index lines are appended (length and time).
///
/// Take it before the folder is read, so that a change in between shows at the next look.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DayStamp {
    /// None when the folder cannot be looked at.
    folder: Option<SystemTime>,
    index: Option<FileStat>,
    /// Changed so close to the look that a later change may not show.
    pub racy: bool,
}

impl DayStamp {
    /// The stamp of `day` at `now`.
    pub(crate) fn of(day: &Path, now: SystemTime) -> Self {
        let folder = std::fs::metadata(day).ok().and_then(|m| m.modified().ok());
        let index = FileStat::of(&day.join(INDEX_FILE));
        Self {
            folder,
            index,
            racy: racy(folder, now) || index.is_some_and(|i| i.racy(now)),
        }
    }

    /// Whether the folder must be read again, this being how it looks now and `old` how it looked
    /// when it was read (the review index's rule).
    pub(crate) fn changed_from(&self, old: &Self) -> bool {
        old.racy || self.folder != old.folder || self.index != old.index
    }

    /// The stamp when it can be relied on: None for a day that is too fresh ([`RACY_WINDOW`]) or
    /// cannot be looked at. The day cache's rule: it keeps only such days, and takes one only when it
    /// looks the same and can be relied on now too.
    pub(crate) fn settled(self) -> Option<Self> {
        (!self.racy).then_some(self)
    }
}

/// How long the `index.jsonl` of each day folder is: what the collector's summary was read from.
///
/// Lines are only ever appended, except by retention, which runs on the collector thread and is
/// followed by a new scan. So a length that is not the known one means lines of another writer (an
/// import, `repair-index`), and the length alone says it: no time is compared, so a file system that
/// rounds times or moves them late brings no scan on, and a label file saved in the folder is no
/// change. An index that is not there and an empty one are alike: no frame.
#[derive(Debug, Clone, Default)]
pub(crate) struct IndexLengths {
    days: HashMap<PathBuf, u64>,
    /// Folders or files that could not be looked at are not in `days`, or the look was cut short:
    /// one that is not there may still be on disk.
    partial: bool,
}

impl IndexLengths {
    /// The lengths under the dataset folder `dir` now: one stat for each day folder, none of their
    /// files read. Take them before the indexes are read, so that a line written in between shows
    /// later. Ends early when the collector thread it runs on is asked to stop.
    pub(crate) fn of(dir: &Path) -> Self {
        let (days, unreadable) = day_dirs_checked(dir);
        let mut out = Self {
            partial: !unreadable.is_empty(),
            ..Self::default()
        };
        for day in days {
            if super::super::stop_requested() {
                out.partial = true;
                return out;
            }
            match std::fs::metadata(day.join(INDEX_FILE)) {
                Ok(m) if m.len() > 0 => {
                    out.days.insert(day, m.len());
                }
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(_) => out.partial = true,
            }
        }
        // Windows answers "not found" for everything on a share that is itself gone.
        out.partial |= !dir.is_dir();
        out
    }

    /// The collector appended `line` to the index of `day`: that much longer it is, whatever another
    /// writer appended meanwhile. Nothing is looked at, or such a line would be taken for known.
    pub(crate) fn appended(&mut self, day: &Path, line: &IndexLine) {
        // As `append_index` writes it, with its newline.
        let len = serde_json::to_string(line).map_or(0, |s| s.len() as u64 + 1);
        *self.days.entry(day.to_path_buf()).or_default() += len;
    }

    /// Whether an index changed by another hand, these being the lengths now and `known` those the
    /// summary stands for. A day that could not be looked at says nothing.
    pub(crate) fn changed_from(&self, known: &Self) -> bool {
        self.days
            .iter()
            .any(|(day, len)| known.days.get(day) != Some(len))
            || (!self.partial && known.days.keys().any(|day| !self.days.contains_key(day)))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
