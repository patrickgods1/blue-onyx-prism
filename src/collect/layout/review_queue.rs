//! The review queue, `<dir>/review-queue.jsonl`: [`append_review`] queues frames, [`compact_review`]
//! drops its duplicate and dangling lines, both under the queue's cross-process lock
//! [`QUEUE_LOCK_FILE`].

use super::index::INDEX_FILE;
use super::lines::{append_line, write_atomic};
use super::names::{day_dirs, parse_rel, resolve};
use super::unread::{index_lines, queue_lines};
use super::{FolderLock, file_gone, folder_lock};
use crate::collect::record::{Bucket, Record};
use crate::fsx::FileLock;
use crate::sync::LockExt as _;
use anyhow::{Context, Result, bail};
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Duration;

/// The review queue the review page consumes.
pub const REVIEW_QUEUE_FILE: &str = "review-queue.jsonl";
/// Version of a review-queue line.
pub const REVIEW_VERSION: u32 = 1;

/// One line of `review-queue.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, serde::Deserialize)]
pub struct ReviewLine {
    pub version: u32,
    /// The frame's image, relative to the dataset folder.
    pub frame: String,
    /// Its sidecar.
    pub sidecar: String,
    pub id: String,
    pub buckets: Vec<Bucket>,
    pub scene: String,
    pub camera: String,
    /// When it was queued (UTC, RFC 3339).
    pub queued_at: String,
}

/// Serializes the writers of the review queue ([`append_review`], [`compact_review`]) within the
/// process. Taken before [`QUEUE_LOCK_FILE`].
static REVIEW_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The review queue's cross-process lock at the dataset's root (zero bytes, never deleted): a
/// `blue-onyx-prism train` command and the service append to the same queue, and a compaction
/// rewrites it.
pub const QUEUE_LOCK_FILE: &str = ".review-queue.lock";
/// Longest wait of an append for the queue lock. Writers hold it for milliseconds, on Windows up to
/// a second (a rewrite retries while another program holds the file); running out means a stopped
/// process, and the append goes on (queueing wins over waiting).
const QUEUE_LOCK_WAIT: Duration = Duration::from_secs(10);
/// Longest wait of a compaction for the queue lock: it is a chore, tried again at the next sweep.
const COMPACT_LOCK_WAIT: Duration = Duration::from_secs(2);

/// The queue lock of the dataset `dir`: this process's mutex, then [`QUEUE_LOCK_FILE`], waiting at
/// most `wait` for it.
fn queue_lock(dir: &Path, wait: Duration) -> FolderLock {
    let process = REVIEW_LOCK.lock_recover();
    folder_lock(&dir.join(QUEUE_LOCK_FILE), process, wait, || true)
}

/// What [`append_review`] did with the frames it was given.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Queued {
    /// Frames added to the queue.
    pub added: usize,
    /// Frames it had already, and those named twice.
    pub already: usize,
    /// Frames that are gone (image or sidecar deleted meanwhile, by retention or a person), as named.
    pub gone: Vec<String>,
}

impl Queued {
    /// Frames of the batch that are in the queue now.
    pub fn queued(&self) -> usize {
        self.added + self.already
    }

    /// Most names [`Self::gone_text`] gives.
    const NAMED: usize = 5;

    /// The gone frames for a person, the first few by name; None when none is.
    pub fn gone_text(&self) -> Option<String> {
        let n = self.gone.len();
        (n > 0).then(|| {
            let named: Vec<&str> = self
                .gone
                .iter()
                .take(Self::NAMED)
                .map(String::as_str)
                .collect();
            format!(
                "{n} frame(s) are gone (deleted meanwhile, by retention or by hand) and were not \
                 queued: {}{}",
                named.join(", "),
                if n > Self::NAMED {
                    format!(" and {} more", n - Self::NAMED)
                } else {
                    String::new()
                }
            )
        })
    }
}

#[cfg(test)]
thread_local! {
    /// [`before_queueing`].
    static BEFORE_QUEUEING: std::cell::Cell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::Cell::new(None) };
}

/// Run `hook` at this thread's next [`append_review`], before it looks at a frame (a frame deleted
/// since a job wrote it). Tests only.
#[cfg(test)]
pub(crate) fn before_queueing(hook: impl FnOnce() + 'static) {
    BEFORE_QUEUEING.set(Some(Box::new(hook)));
}

/// Queue the frames `rels` (image paths relative to `dir`) for review; those already queued are
/// skipped, and those that are gone ([`file_gone`]) skipped and named, so one frame deleted meanwhile
/// does not keep the others out. An error, with nothing queued: a path that is no frame's, and a frame
/// that is there or may be there but cannot be used (its file cannot be looked at, a damaged sidecar).
/// With the dataset folder away nothing counts as gone, so that is an error too. An error writing the
/// queue may come after some of the lines: queueing the same frames again adds only the others.
pub fn append_review(dir: &Path, rels: &[String]) -> Result<Queued> {
    #[cfg(test)]
    if let Some(hook) = BEFORE_QUEUEING.take() {
        hook();
    }
    let mut parsed = Vec::with_capacity(rels.len());
    for rel in rels {
        let Some(r) = parse_rel(rel).filter(|_| rel.ends_with(".jpg")) else {
            bail!("'{rel}' is not a frame of the dataset");
        };
        parsed.push(r);
    }
    let mut out = Queued::default();
    let mut lines = Vec::new();
    for r in parsed {
        let gone = |ext: &str| file_gone(&r.to_path(dir, ext), dir);
        if resolve(dir, &r.jpg(), "jpg").is_none() {
            if gone("jpg") {
                out.gone.push(r.jpg());
                continue;
            }
            bail!(
                "{}: the image cannot be used (it cannot be looked at, or is no regular file)",
                r.jpg()
            );
        }
        let sidecar = r.to_path(dir, "json");
        let read = match resolve(dir, &r.json(), "json") {
            Some(path) => std::fs::read(path),
            None => Err(std::io::Error::other(
                "it cannot be looked at, or is no regular file",
            )),
        };
        let bytes = match read {
            Ok(bytes) => bytes,
            Err(_) if gone("json") => {
                out.gone.push(r.jpg());
                continue;
            }
            Err(e) => return Err(e).with_context(|| format!("reading {}", sidecar.display())),
        };
        let rec: Record = serde_json::from_slice(&bytes)
            .with_context(|| format!("reading {}", sidecar.display()))?;
        lines.push(ReviewLine {
            version: REVIEW_VERSION,
            frame: r.jpg(),
            sidecar: r.json(),
            id: rec.id,
            buckets: rec.buckets,
            scene: r.scene.clone(),
            camera: r.camera.clone(),
            queued_at: super::super::utc_rfc3339(std::time::SystemTime::now()),
        });
    }
    if lines.is_empty() {
        return Ok(out);
    }
    let lock = queue_lock(dir, QUEUE_LOCK_WAIT);
    if !matches!(lock.file, FileLock::Held(_)) {
        tracing::debug!(
            "{}: queueing without the folder lock (it could not be had)",
            dir.join(QUEUE_LOCK_FILE).display()
        );
    }
    let of = lines.len();
    out.added = append_review_lines(dir, lines)?;
    out.already = of - out.added;
    drop(lock);
    if out.added > 0 {
        super::super::labels::index::queue_written(dir);
    }
    Ok(out)
}

/// The append of [`append_review`], under the caller's [`queue_lock`]. A queue that cannot be read
/// gets the lines all the same: a frame it had is then in it twice, which [`compact_review`] puts
/// right, while a frame left out would never be reviewed.
fn append_review_lines(dir: &Path, lines: Vec<ReviewLine>) -> Result<usize> {
    let path = dir.join(REVIEW_QUEUE_FILE);
    let queued: BTreeSet<String> = read_review(&path).into_iter().map(|l| l.frame).collect();
    let mut added = 0;
    let mut seen = BTreeSet::new();
    for l in lines {
        if queued.contains(&l.frame) || !seen.insert(l.frame.clone()) {
            continue;
        }
        append_line(&path, &serde_json::to_string(&l)?)
            .with_context(|| format!("writing {}", path.display()))?;
        added += 1;
    }
    Ok(added)
}

/// What [`compact_review`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Compacted {
    /// Lines kept (damaged ones among them, byte for byte).
    pub kept: usize,
    /// Later lines of a frame queued already.
    pub duplicates: usize,
    /// Lines of a frame whose image is gone.
    pub gone: usize,
}

impl Compacted {
    pub fn dropped(&self) -> usize {
        self.duplicates + self.gone
    }
}

/// Rewrite `dir`'s review queue without duplicate lines (the first of a frame stays) and lines of
/// frames whose image is gone, under the queue lock, so no append of this or another process is
/// lost. A line that does not parse is kept as it is (a person may still read it). Ok(None): no
/// queue, or the lock could not be had (then nothing is written; the next sweep tries again).
pub fn compact_review(dir: &Path) -> Result<Option<Compacted>> {
    if !dir.join(REVIEW_QUEUE_FILE).is_file() {
        return Ok(None);
    }
    let lock = queue_lock(dir, COMPACT_LOCK_WAIT);
    if !matches!(lock.file, FileLock::Held(_)) {
        return Ok(None);
    }
    let done = compact_locked(dir)?;
    drop(lock);
    if done.is_some_and(|c| c.dropped() > 0) {
        super::super::labels::index::queue_written(dir);
    }
    Ok(done)
}

/// [`compact_review`] under the caller's lock.
fn compact_locked(dir: &Path) -> Result<Option<Compacted>> {
    let path = dir.join(REVIEW_QUEUE_FILE);
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let mut out = Compacted::default();
    let mut seen = BTreeSet::new();
    let mut text: Vec<u8> = Vec::with_capacity(bytes.len());
    for raw in bytes.split(|b| *b == b'\n') {
        if String::from_utf8_lossy(raw).trim().is_empty() {
            continue;
        }
        let line = serde_json::from_str::<ReviewLine>(&String::from_utf8_lossy(raw)).ok();
        if let Some(l) = &line {
            if !seen.insert(l.frame.clone()) {
                out.duplicates += 1;
                continue;
            }
            // An emptied day folder goes with its last frame, so the dataset folder is asked.
            if parse_rel(&l.frame).is_some_and(|r| file_gone(&r.to_path(dir, "jpg"), dir)) {
                out.gone += 1;
                continue;
            }
        }
        out.kept += 1;
        text.extend_from_slice(raw);
        text.push(b'\n');
    }
    if out.dropped() > 0 {
        write_atomic(&path, &text).with_context(|| format!("rewriting {}", path.display()))?;
    }
    Ok(Some(out))
}

/// Whether the dataset folder `dir` is not there: an empty dataset, as [`super::day_dirs_checked`] has
/// it, whose queue is no file that could not be read. One that should be there is known before
/// ([`crate::collect::CollectSettings::folder_problem`]).
fn no_dataset(dir: &Path) -> bool {
    crate::collect::config::nothing_at(dir)
}

/// The parsable lines of the review queue (none when it is missing or cannot be read: a caller to
/// whom that is not the same asks [`queue_lines`]).
pub fn read_review(path: &Path) -> Vec<ReviewLine> {
    if path.parent().is_some_and(no_dataset) {
        return Vec::new();
    }
    queue_lines(path).lines
}

/// Why the review queue of the dataset folder `dir` cannot be read; None when it can.
pub(crate) fn queue_unread(dir: &Path) -> Option<String> {
    if no_dataset(dir) {
        return None;
    }
    queue_lines(&dir.join(REVIEW_QUEUE_FILE)).failed
}

/// Lines of `dir`'s review queue that could not be read (with `all_days`, of its index files too):
/// frames the queue cannot list. Lines that parse but name no place a frame can be in are not among
/// them ([`super::Summary::scan`] counts those too). A file or folder that cannot be read at all is
/// counted by the walk that wanted its frames ([`super::super::labels::queue::candidates_checked`],
/// [`super::super::labels::queue::Queue::unreadable`]), so not here as well.
pub fn damaged_lines(dir: &Path, all_days: bool) -> u64 {
    if no_dataset(dir) {
        return 0;
    }
    let queue = queue_lines(&dir.join(REVIEW_QUEUE_FILE)).damaged as u64;
    if !all_days {
        return queue;
    }
    day_dirs(dir).iter().fold(queue, |n, day| {
        n + index_lines(&day.join(INDEX_FILE)).damaged as u64
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
