//! What the dataset folder holds, for the Collect tab: the summary rebuilt from the index files
//! ([`Summary::scan`]) and kept current by the collector ([`Summary::add`]).

use super::index::INDEX_FILE;
use super::names::{day_dirs_checked, parse_rel, resolve};
use super::unread::index_lines;
use crate::collect::record::{Bucket, IndexLine};
use crate::sync::LockExt as _;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Newest frames per bucket kept in the [`Summary`] (thumbnails).
pub const NEWEST_PER_BUCKET: usize = 8;
/// Key of [`Summary::by_label`] for a frame whose reply had no detection.
pub const NO_DETECTION: &str = "(none)";

/// A frame the Collect tab shows.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FrameRef {
    /// `<scene>/<camera>/<date>/<stem>.jpg`.
    pub rel: String,
    pub timestamp: String,
    pub scene: String,
    pub camera: String,
    pub model: String,
    pub labels: Vec<String>,
    pub buckets: Vec<Bucket>,
}

impl FrameRef {
    pub fn of(line: &IndexLine, date: &str) -> Self {
        Self {
            rel: line.rel(date),
            timestamp: line.timestamp.clone(),
            scene: line.scene.clone(),
            camera: line.camera.clone(),
            model: line.model.clone(),
            labels: line.labels.clone(),
            buckets: line.buckets.clone(),
        }
    }
}

/// Per-camera totals.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct CameraTotals {
    pub frames: u64,
    pub bytes: u64,
    /// Timestamp of the newest frame.
    pub newest: String,
}

/// What the dataset folder holds (from the index files; the collector keeps it current).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Summary {
    pub frames: u64,
    /// Image + sidecar bytes of every indexed frame.
    pub bytes: u64,
    /// scene -> bucket -> frames (a frame counts once in each of its buckets).
    pub by_scene: BTreeMap<String, BTreeMap<Bucket, u64>>,
    pub by_camera: BTreeMap<String, CameraTotals>,
    /// label -> scene -> frames: the reply's prediction labels at collection time (a frame
    /// counts once per distinct label; a frame with none under [`NO_DETECTION`]).
    pub by_label: BTreeMap<String, BTreeMap<String, u64>>,
    /// Newest frames per bucket, newest first.
    pub newest: BTreeMap<Bucket, VecDeque<FrameRef>>,
    /// What a scan could not read, so frames it does not count: index lines, and 1 for each index
    /// file and each folder that could not be read at all.
    #[serde(skip_serializing_if = "is_zero")]
    pub damaged_lines: u64,
}

/// A [`Summary`] and what it was read from.
#[derive(Debug, Default)]
pub(crate) struct Scan {
    pub summary: Summary,
    /// The day folders it got to, and how many bytes of each index it read: 0 when that was not
    /// found, None when it could not be read.
    pub days: BTreeMap<PathBuf, Option<u64>>,
}

/// The number of damaged index lines the log last told of, per dataset folder.
static DAMAGED: Mutex<BTreeMap<PathBuf, u64>> = Mutex::new(BTreeMap::new());

/// A scan of `dir` found `lines` damaged lines: whether the log should say so, which is when their
/// number changed. The same folder is scanned again and again: while another process writes there, and
/// for each page that asks of a folder the collector does not have in use.
fn tell_damaged(dir: &Path, lines: u64) -> bool {
    let mut told = DAMAGED.lock_recover();
    if lines == 0 {
        told.remove(dir);
        return false;
    }
    told.insert(dir.to_path_buf(), lines) != Some(lines)
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

impl Summary {
    /// Count one indexed frame of day folder `date`.
    pub fn add(&mut self, line: &IndexLine, date: &str) {
        self.frames += 1;
        self.bytes = self.bytes.saturating_add(line.bytes);
        let scene = self.by_scene.entry(line.scene.clone()).or_default();
        for b in &line.buckets {
            *scene.entry(*b).or_default() += 1;
        }
        let cam = self.by_camera.entry(line.camera.clone()).or_default();
        cam.frames += 1;
        cam.bytes = cam.bytes.saturating_add(line.bytes);
        if line.timestamp > cam.newest {
            cam.newest = line.timestamp.clone();
        }
        let labels: BTreeSet<&str> = line.labels.iter().map(String::as_str).collect();
        let labels = if labels.is_empty() {
            BTreeSet::from([NO_DETECTION])
        } else {
            labels
        };
        for l in labels {
            *self
                .by_label
                .entry(l.to_string())
                .or_default()
                .entry(line.scene.clone())
                .or_default() += 1;
        }
        let f = FrameRef::of(line, date);
        for b in &line.buckets {
            let list = self.newest.entry(*b).or_default();
            let at = list
                .iter()
                .position(|x| x.timestamp < f.timestamp)
                .unwrap_or(list.len());
            if at < NEWEST_PER_BUCKET {
                list.insert(at, f.clone());
                list.truncate(NEWEST_PER_BUCKET);
            }
        }
    }

    /// Frames of `scene` in `bucket`.
    pub fn count(&self, scene: &str, bucket: Bucket) -> u64 {
        self.by_scene
            .get(scene)
            .and_then(|m| m.get(&bucket))
            .copied()
            .unwrap_or(0)
    }

    /// Rebuild from every `<scene>/<camera>/<date>/index.jsonl` under `dir` (a missing folder
    /// is an empty dataset). Lines that do not parse, or name no place a frame can be in (a damaged
    /// camera or scene), are skipped and counted ([`Self::damaged_lines`]), as is an index file or a
    /// folder that cannot be read; the newest frames listed must still have their image.
    pub fn scan(dir: &Path) -> Self {
        Self::scan_checked(dir).summary
    }

    /// [`Self::scan`], and what it read of each day. It ends between two days when the collector
    /// thread it runs on is asked to stop ([`crate::collect::stop_requested`]); its half answer is of
    /// no use then.
    pub(crate) fn scan_checked(dir: &Path) -> Scan {
        Self::scan_days(dir, day_dirs_checked(dir))
    }

    /// [`Self::scan_checked`] of the `(day folders, folders not listed)` of [`day_dirs_checked`].
    pub(super) fn scan_days(dir: &Path, (days, unlisted): (Vec<PathBuf>, Vec<PathBuf>)) -> Scan {
        let mut out = Scan::default();
        let s = &mut out.summary;
        for day in days {
            if crate::collect::stop_requested() {
                return out;
            }
            let date = day
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_string();
            let index = index_lines(&day.join(INDEX_FILE));
            s.damaged_lines += index.damaged as u64;
            for line in index.lines {
                if parse_rel(&line.rel(&date)).is_some() {
                    s.add(&line, &date);
                } else {
                    s.damaged_lines += 1;
                }
            }
            out.days
                .insert(day, index.failed.is_none().then_some(index.bytes));
        }
        for list in s.newest.values_mut() {
            list.retain(|f| resolve(dir, &f.rel, "jpg").is_some());
        }
        if tell_damaged(dir, s.damaged_lines) {
            tracing::warn!(
                "{}: {} index line(s) could not be read (a crash or a full disk while writing?) \
                 and are skipped; those frames stay on disk but are not counted",
                dir.display(),
                s.damaged_lines
            );
        }
        // The log names these itself ([`index_lines`], [`super::list`]).
        let unread = out.days.values().filter(|read| read.is_none()).count();
        s.damaged_lines += (unlisted.len() + unread) as u64;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// B4: the same damaged lines are told once, not at every scan; more or fewer are told again.
    #[test]
    fn damaged_lines_are_told_when_their_number_changes() {
        let (a, b) = (
            Path::new("no-such-dataset-a"),
            Path::new("no-such-dataset-b"),
        );
        let told: Vec<bool> = [2, 2, 3, 3, 1, 0, 0, 1]
            .into_iter()
            .map(|n| tell_damaged(a, n))
            .collect();
        assert_eq!(told, [true, false, true, false, true, false, false, true]);
        assert!(tell_damaged(b, 1), "each folder on its own");
    }
}
