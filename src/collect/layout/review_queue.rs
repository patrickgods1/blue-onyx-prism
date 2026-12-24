//! The review queue, `<dir>/review-queue.jsonl`: [`append_review`] queues frames, [`compact_review`]
//! drops its duplicate and dangling lines, both under the queue's cross-process lock
//! [`QUEUE_LOCK_FILE`].

use super::index::INDEX_FILE;
use super::lines::{append_line, read_lines, write_atomic};
use super::names::{day_dirs, parse_rel, resolve};
use super::{FolderLock, file_gone, folder_lock};
use crate::collect::record::{Bucket, IndexLine, Record};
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

/// Queue the frames `rels` (image paths relative to `dir`) for review: every one must parse
/// and exist with its sidecar; frames already queued are skipped. Returns how many were added.
pub fn append_review(dir: &Path, rels: &[String]) -> Result<usize> {
    let mut lines = Vec::new();
    for rel in rels {
        let Some(r) = parse_rel(rel).filter(|_| rel.ends_with(".jpg")) else {
            bail!("'{rel}' is not a frame of the dataset");
        };
        if resolve(dir, &r.jpg(), "jpg").is_none() {
            bail!("{}: the frame is gone (deleted by retention?)", r.jpg());
        }
        let Some(sidecar) = resolve(dir, &r.json(), "json") else {
            bail!("{}: the sidecar is missing", r.json());
        };
        let rec: Record = serde_json::from_slice(&std::fs::read(&sidecar)?)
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
        return Ok(0);
    }
    let lock = queue_lock(dir, QUEUE_LOCK_WAIT);
    if !matches!(lock.file, FileLock::Held(_)) {
        tracing::debug!(
            "{}: queueing without the folder lock (it could not be had)",
            dir.join(QUEUE_LOCK_FILE).display()
        );
    }
    let added = append_review_lines(dir, lines)?;
    drop(lock);
    if added > 0 {
        super::super::labels::index::queue_written(dir);
    }
    Ok(added)
}

/// The append of [`append_review`], under the caller's [`queue_lock`].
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

/// The parsable lines of the review queue.
pub fn read_review(path: &Path) -> Vec<ReviewLine> {
    read_lines(path).lines
}

/// Lines of `dir`'s review queue that could not be read (with `all_days`, of its index files too):
/// frames the queue cannot list. Lines that parse but name no place a frame can be in are not among
/// them ([`super::Summary::scan`] counts those too).
pub fn damaged_lines(dir: &Path, all_days: bool) -> u64 {
    let queue = read_lines::<ReviewLine>(&dir.join(REVIEW_QUEUE_FILE)).damaged as u64;
    if !all_days {
        return queue;
    }
    day_dirs(dir).iter().fold(queue, |n, day| {
        n + read_lines::<IndexLine>(&day.join(INDEX_FILE)).damaged as u64
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
