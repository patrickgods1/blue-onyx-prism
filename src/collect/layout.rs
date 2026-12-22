//! On-disk layout of the dataset folder (`docs/reference/file-formats.md`):
//! `<dir>/<scene>/<camera>/<YYYY-MM-DD>/<ts>_<request_id>.{jpg,json}`, one `index.jsonl` per day
//! folder, and `<dir>/review-queue.jsonl`. A new frame's day folder ([`day_folder`]) and `<ts>`
//! ([`crate::clock::Zone::frame_stamp`], `20261116T140211583-0800`) are in the configured
//! `timezone`; frames written before that key have UTC folders and `...Z` stems, and both read
//! alike ([`crate::clock::parse_frame_stamp`]). Names, the relative-path check every served or
//! queued path goes through ([`parse_rel`], [`resolve`], and [`Walker`] for a walk over many
//! frames), the summary rebuilt from the index files ([`Summary::scan`]) and the review queue
//! ([`append_review`]; [`compact_review`] drops its duplicate and dangling lines, both under the
//! queue's cross-process lock [`QUEUE_LOCK_FILE`]).
//!
//! The JSONL files survive a crash or a full disk: [`append_line`] ends a torn last line before
//! writing, and [`read_lines`] costs a damaged line only that line, and counts it.
//!
//! A frame (image, sidecar, index line, all or nothing) is written by [`write_frame`], the one
//! writer the collector and the import share. Every writer of a day's `index.jsonl` (the frame
//! writer's [`append_index`], retention's [`rewrite_index`] and its removal of emptied folders)
//! holds the dataset's cross-process [`INDEX_LOCK_FILE`]; the frame files themselves go in through
//! [`write_in_day`], which survives retention removing a just-created, still empty day folder.

use super::record::{Bucket, IndexLine, Record};
use crate::sync::LockExt as _;
use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Index file of a day folder.
pub const INDEX_FILE: &str = "index.jsonl";
/// The review queue the review page consumes.
pub const REVIEW_QUEUE_FILE: &str = "review-queue.jsonl";
/// Version of a review-queue line.
pub const REVIEW_VERSION: u32 = 1;
/// Scene folders: [`Scene::ALL`](crate::image_stats::Scene::ALL) spelled (`day`, `night`, `ir`).
pub const SCENES: [&str; 3] = [
    crate::image_stats::Scene::Day.as_str(),
    crate::image_stats::Scene::Night.as_str(),
    crate::image_stats::Scene::Ir.as_str(),
];
/// Newest frames per bucket kept in the [`Summary`] (thumbnails).
pub const NEWEST_PER_BUCKET: usize = 8;
/// Key of [`Summary::by_label`] for a frame whose reply had no detection.
pub const NO_DETECTION: &str = "(none)";
/// Longest camera folder name.
const MAX_CAMERA_LEN: usize = 64;
/// Longest request id in a file name.
const MAX_ID_LEN: usize = 32;

/// The camera folder of a request: the camera part of `camera_key` (`<model>|cam:<camera>`),
/// else `frame-<w>x<h>`; lowercase ASCII letters, digits, `-` and `_` only. A Windows device name
/// (`aux`, `con`, `nul`, `prn`, `com1`-style, [`crate::fsx::is_windows_reserved`]) gets a `_`
/// (`aux_`) on every OS, since Windows cannot create such a folder and datasets get copied there
/// (QA-059); a camera folder `aux` written before on Linux / macOS stays readable ([`camera_ok`],
/// [`parse_rel`]), and that camera's new frames go to `aux_`.
pub fn camera_dir(camera_key: &str, w: u32, h: u32) -> String {
    let raw = match camera_key.split_once("|cam:") {
        Some((_, cam)) => cam.to_string(),
        None => format!("frame-{w}x{h}"),
    };
    let mut s: String = raw
        .chars()
        .map(|c| {
            let c = c.to_ascii_lowercase();
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(MAX_CAMERA_LEN)
        .collect();
    if s.trim_matches('_').is_empty() {
        s = format!("frame-{w}x{h}");
    }
    // Never at the length limit: a reserved name has at most 4 characters.
    if crate::fsx::is_windows_reserved(&s) {
        s.push('_');
    }
    s
}

/// A request id safe for a file name (`[A-Za-z0-9_-]`, at most 32 characters).
pub fn safe_id(id: &str) -> String {
    let s: String = id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(MAX_ID_LEN)
        .collect();
    if s.is_empty() { "req".into() } else { s }
}

/// The day folder (`YYYY-MM-DD`) of a frame taken at `t`: its date in `zone`, the same date as
/// the first 8 digits of its stem ([`crate::clock::Zone::frame_stamp`]). The collector and the
/// import both name folders through this.
pub fn day_folder(zone: crate::clock::Zone, t: impl Into<chrono::DateTime<chrono::Utc>>) -> String {
    zone.day(t).format("%Y-%m-%d").to_string()
}

/// A frame's path relative to the dataset folder, checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rel {
    pub scene: String,
    pub camera: String,
    pub date: String,
    /// File stem (`<ts>_<request_id>`).
    pub stem: String,
}

impl Rel {
    pub fn day_dir(&self) -> String {
        format!("{}/{}/{}", self.scene, self.camera, self.date)
    }
    pub fn jpg(&self) -> String {
        format!("{}/{}.jpg", self.day_dir(), self.stem)
    }
    pub fn json(&self) -> String {
        format!("{}/{}.json", self.day_dir(), self.stem)
    }
    pub fn to_path(&self, dir: &Path, ext: &str) -> PathBuf {
        dir.join(&self.scene)
            .join(&self.camera)
            .join(&self.date)
            .join(format!("{}.{ext}", self.stem))
    }
}

fn name_ok(s: &str, max: usize) -> bool {
    !s.is_empty()
        && s.len() <= max
        && s.chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
}

/// Whether `s` can be a camera folder ([`camera_dir`]'s alphabet and length).
pub fn camera_ok(s: &str) -> bool {
    name_ok(s, MAX_CAMERA_LEN)
}

/// Whether `s` has a day folder's shape, `YYYY-MM-DD` (digits and dashes only; no calendar check).
pub(crate) fn date_ok(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 10
        && b.iter().enumerate().all(|(i, c)| match i {
            4 | 7 => *c == b'-',
            _ => c.is_ascii_digit(),
        })
}

fn stem_ok(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Whether the file `name` is one another OS leaves in a folder copied from it: a macOS
/// AppleDouble file (`._<name>`, written beside every file copied to exFAT, FAT or SMB) or
/// `.DS_Store`. Never a frame, sidecar or label file whatever its extension: folder scans of the
/// dataset skip it (no stray, no damaged label file, no frame to prune) and nothing deletes it,
/// since it is not ours. Such names already fail [`parse_rel`] (a stem has no `.`).
pub fn is_os_metadata(name: &str) -> bool {
    name.starts_with("._") || name == ".DS_Store"
}

/// Whether `stem` is a frame's file stem the collector or an import writes: the layout's alphabet
/// and length, starting with a frame stamp ([`crate::clock::parse_frame_stamp`]; both zones'
/// shapes). Retention removes an orphan `<stem>.json` only under such a name.
pub fn is_frame_stem(stem: &str) -> bool {
    stem_ok(stem) && crate::clock::parse_frame_stamp(stem).is_some()
}

/// Parse `<scene>/<camera>/<YYYY-MM-DD>/<stem>.jpg` (or `.json`): exactly four components of
/// the allowed characters, a known scene, no `.`/`..`, no separators other than `/`. Anything
/// else is None, so a path from a client can never leave the dataset folder.
pub fn parse_rel(rel: &str) -> Option<Rel> {
    if rel.contains('\\') || rel.contains('\0') {
        return None;
    }
    let parts: Vec<&str> = rel.split('/').collect();
    let [scene, camera, date, file] = parts.as_slice() else {
        return None;
    };
    let stem = file
        .strip_suffix(".jpg")
        .or_else(|| file.strip_suffix(".json"))?;
    (SCENES.contains(scene) && name_ok(camera, MAX_CAMERA_LEN) && date_ok(date) && stem_ok(stem))
        .then(|| Rel {
            scene: (*scene).to_string(),
            camera: (*camera).to_string(),
            date: (*date).to_string(),
            stem: stem.to_string(),
        })
}

/// The file `rel` names under `dir` (`ext` = `jpg` or `json`), only when it parses, exists as
/// a regular file (not a symlink) and its canonical path is inside the canonical `dir`.
pub fn resolve(dir: &Path, rel: &str, ext: &str) -> Option<PathBuf> {
    let r = parse_rel(rel)?;
    let p = r.to_path(dir, ext);
    let meta = std::fs::symlink_metadata(&p).ok()?;
    if !meta.file_type().is_file() {
        return None;
    }
    let (root, real) = (dir.canonicalize().ok()?, p.canonicalize().ok()?);
    real.starts_with(&root).then_some(real)
}

/// [`resolve`] for one walk over many frames: the same answers, with the root canonicalized once
/// and each `<scene>/<camera>/<date>` folder once, then per file only a look at the leaf
/// (`symlink_metadata`: a regular file, no symlink). The real path is the canonical day folder
/// plus the leaf's name, which is what canonicalizing a regular file's path gives.
///
/// A day folder is checked once: one that is missing, or that a symlink takes outside the root,
/// refuses all its frames for one failed call; one a symlink keeps inside the root works, as in
/// [`resolve`]. Scope it to a walk, not longer: the answers are as of the first look. [`Clone`] it
/// for the threads of a walk, so the root is not looked at again.
#[derive(Debug, Clone)]
pub struct Walker<'a> {
    dir: &'a Path,
    /// The canonical root, None when `dir` has none (then nothing resolves).
    root: Option<PathBuf>,
    /// `<scene>/<camera>/<date>` -> its canonical folder, None when it refuses.
    days: HashMap<String, Option<PathBuf>>,
    /// Day folders looked at on disk.
    #[cfg(test)]
    day_lookups: usize,
}

impl<'a> Walker<'a> {
    pub fn new(dir: &'a Path) -> Self {
        Self {
            dir,
            root: dir.canonicalize().ok(),
            days: HashMap::new(),
            #[cfg(test)]
            day_lookups: 0,
        }
    }

    /// The canonical folder of `r`'s day, when it is inside the root.
    fn day(&mut self, r: &Rel) -> Option<&Path> {
        let root = self.root.as_ref()?;
        let dir = self.dir;
        #[cfg(test)]
        let lookups = &mut self.day_lookups;
        self.days
            .entry(r.day_dir())
            .or_insert_with(|| {
                #[cfg(test)]
                {
                    *lookups += 1;
                }
                let day = dir.join(&r.scene).join(&r.camera).join(&r.date);
                let real = day.canonicalize().ok()?;
                real.starts_with(root).then_some(real)
            })
            .as_deref()
    }

    /// The file of `r` with extension `ext`: [`resolve`] of an already parsed path.
    pub fn file(&mut self, r: &Rel, ext: &str) -> Option<PathBuf> {
        let p = self.day(r)?.join(format!("{}.{ext}", r.stem));
        let meta = std::fs::symlink_metadata(&p).ok()?;
        meta.file_type().is_file().then_some(p)
    }

    /// [`resolve`].
    pub fn resolve(&mut self, rel: &str, ext: &str) -> Option<PathBuf> {
        self.file(&parse_rel(rel)?, ext)
    }
}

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
    /// Index lines a scan could not read ([`read_lines`]): frames it does not count.
    #[serde(skip_serializing_if = "is_zero")]
    pub damaged_lines: u64,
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
    /// is an empty dataset). Lines that do not parse are skipped and counted
    /// ([`Self::damaged_lines`]); the newest frames listed must still have their image.
    pub fn scan(dir: &Path) -> Self {
        let mut s = Self::default();
        for day in day_dirs(dir) {
            let date = day
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_string();
            let index = read_lines::<IndexLine>(&day.join(INDEX_FILE));
            s.damaged_lines += index.damaged as u64;
            for line in index.lines {
                s.add(&line, &date);
            }
        }
        for list in s.newest.values_mut() {
            list.retain(|f| resolve(dir, &f.rel, "jpg").is_some());
        }
        if s.damaged_lines > 0 {
            tracing::warn!(
                "{}: {} index line(s) could not be read (a crash or a full disk while writing?) \
                 and are skipped; those frames stay on disk but are not counted",
                dir.display(),
                s.damaged_lines
            );
        }
        s
    }
}

/// Subfolders of `p` that are real directories (symlinks skipped), sorted; `p` itself in
/// `unreadable` when it exists and cannot be listed.
fn subdirs(p: &Path, unreadable: &mut Vec<PathBuf>) -> Vec<PathBuf> {
    let rd = match std::fs::read_dir(p) {
        Ok(rd) => rd,
        Err(e) => {
            if e.kind() != std::io::ErrorKind::NotFound {
                unreadable.push(p.to_path_buf());
            }
            return Vec::new();
        }
    };
    let mut out: Vec<PathBuf> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path())
        .collect();
    out.sort();
    out
}

/// Every `<dir>/<scene>/<camera>/<date>` folder with valid names, oldest date first.
pub fn day_dirs(dir: &Path) -> Vec<PathBuf> {
    day_dirs_checked(dir).0
}

/// [`day_dirs`], and the scene and camera folders it could not list, so a caller that must not
/// shrink silently can say so.
pub fn day_dirs_checked(dir: &Path) -> (Vec<PathBuf>, Vec<PathBuf>) {
    days_of(dir, None)
}

/// [`day_dirs_checked`] of one camera: what filtering its answer by camera folder gives, without
/// listing the other cameras. The camera folders are listed, never joined from `camera`: a name
/// from a client reaches no path, and a symlinked camera folder is skipped like any other.
pub fn camera_day_dirs(dir: &Path, camera: &str) -> (Vec<PathBuf>, Vec<PathBuf>) {
    days_of(dir, Some(camera))
}

fn days_of(dir: &Path, only: Option<&str>) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let mut out = Vec::new();
    let mut unreadable = Vec::new();
    for scene in SCENES {
        for cam in subdirs(&dir.join(scene), &mut unreadable) {
            let cam_ok = cam
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| name_ok(n, MAX_CAMERA_LEN) && only.is_none_or(|c| c == n));
            if !cam_ok {
                continue;
            }
            for day in subdirs(&cam, &mut unreadable) {
                if day
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(date_ok)
                {
                    out.push(day);
                }
            }
        }
    }
    out.sort_by(|a, b| a.file_name().cmp(&b.file_name()).then_with(|| a.cmp(b)));
    (out, unreadable)
}

/// What a JSONL file holds: the lines that parse, and how many did not.
#[derive(Debug, Clone, PartialEq)]
pub struct JsonLines<T> {
    pub lines: Vec<T>,
    /// Lines that do not parse (torn by a crash, a damaged byte, an unknown format).
    pub damaged: usize,
    /// Why the file could not be read at all (a missing file is no failure: nothing in it).
    pub failed: Option<String>,
}

/// The lines of the JSONL file `path`. Bytes are split on newlines and decoded lossily, so a
/// damaged byte costs its own line, not the file; blank lines are not lines.
pub fn read_lines<T: DeserializeOwned>(path: &Path) -> JsonLines<T> {
    let mut out = JsonLines {
        lines: Vec::new(),
        damaged: 0,
        failed: None,
    };
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            if e.kind() != std::io::ErrorKind::NotFound {
                out.failed = Some(format!("{}: {e}", path.display()));
            }
            return out;
        }
    };
    for line in bytes.split(|b| *b == b'\n') {
        let text = String::from_utf8_lossy(line);
        if text.trim().is_empty() {
            continue;
        }
        match serde_json::from_str(&text) {
            Ok(v) => out.lines.push(v),
            Err(_) => out.damaged += 1,
        }
    }
    out
}

/// The parsable lines of an index file (none when it is missing or cannot be read).
pub fn read_index(path: &Path) -> Vec<IndexLine> {
    read_lines(path).lines
}

/// Rewrite `day`'s index without the frames whose image is gone (after retention), atomically,
/// under [`INDEX_LOCK_FILE`] ([`lock_index`]: an error when another holds it too long). Returns
/// the lines kept.
pub fn rewrite_index(day: &Path) -> Result<usize> {
    let lock = lock_index(day)?;
    rewrite_index_locked(day, &lock)
}

/// [`rewrite_index`] under the caller's [`lock_index`] of the same dataset (retention holds it
/// on through the removal of emptied folders).
pub fn rewrite_index_locked(day: &Path, _lock: &IndexLock) -> Result<usize> {
    let path = day.join(INDEX_FILE);
    let index = read_lines::<IndexLine>(&path);
    // Rewriting from an index that could not be read would drop every frame's line.
    if let Some(e) = index.failed {
        bail!("reading {e}");
    }
    let lines = index.lines;
    let kept: Vec<&IndexLine> = lines
        .iter()
        .filter(|l| day.join(format!("{}.jpg", l.id)).is_file())
        .collect();
    if kept.len() == lines.len() && path.exists() {
        return Ok(kept.len());
    }
    if kept.is_empty() {
        match std::fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("removing {}", path.display())),
        }
        super::labels::index::day_written(day);
        return Ok(0);
    }
    let mut text = String::new();
    for l in &kept {
        text.push_str(&serde_json::to_string(l)?);
        text.push('\n');
    }
    write_atomic(&path, text.as_bytes())?;
    super::labels::index::day_written(day);
    Ok(kept.len())
}

/// Write `bytes` to `path` through a temporary file in the same folder and a rename, so a
/// reader never sees a half-written file ([`crate::fsx::write_atomic`]: `.<name>.<uuid>.tmp`,
/// synced, the target's permissions kept). The folder must exist.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    crate::fsx::write_atomic(path, bytes)
}

/// Whether the file `f` is empty or ends in a newline (a crash or a full disk mid-append leaves
/// it without one).
fn ends_a_line(f: &mut std::fs::File) -> std::io::Result<bool> {
    if f.metadata()?.len() == 0 {
        return Ok(true);
    }
    f.seek(SeekFrom::End(-1))?;
    let mut last = [0u8; 1];
    f.read_exact(&mut last)?;
    Ok(last == *b"\n")
}

/// Append one line (with its newline) to `path` in a single write, so concurrent appenders do not
/// interleave. After a torn last line the write starts with a newline: the torn line stays a bad
/// line of its own and this one is whole.
pub fn append_line(path: &Path, line: &str) -> std::io::Result<()> {
    append_lines(path, &[line], false)
}

/// [`append_line`] for several lines: all of them (each with its newline) in a single write, under
/// the same torn-tail rule; `sync` flushes the file's data to disk before returning. No lines, no
/// write (the file is still created).
pub fn append_lines<S: AsRef<str>>(path: &Path, lines: &[S], sync: bool) -> std::io::Result<()> {
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .open(path)?;
    if lines.is_empty() {
        return Ok(());
    }
    let len: usize = lines.iter().map(|l| l.as_ref().len() + 1).sum();
    let mut buf = Vec::with_capacity(len + 1);
    if !ends_a_line(&mut f)? {
        buf.push(b'\n');
    }
    for line in lines {
        buf.extend_from_slice(line.as_ref().as_bytes());
        buf.push(b'\n');
    }
    f.write_all(&buf)?;
    if sync {
        f.sync_data()?;
    }
    Ok(())
}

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
/// Longest wait of an append for the queue lock. Writers hold it for milliseconds; running out
/// means a stopped process, and the append goes on (queueing wins over waiting).
const QUEUE_LOCK_WAIT: std::time::Duration = std::time::Duration::from_secs(10);
/// Longest wait of a compaction for the queue lock: it is a chore, tried again at the next sweep.
const COMPACT_LOCK_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// What [`folder_lock`] holds: the folder lock (None when it could not be had), then this
/// process's mutex.
#[derive(Debug)]
struct FolderLock {
    folder: Option<std::fs::File>,
    /// The lock was held by someone else for the whole wait, or the wait was stopped (as opposed
    /// to a lock that cannot work here: a network share, a read-only folder).
    busy: bool,
    _process: Option<std::sync::MutexGuard<'static, ()>>,
}

impl Drop for FolderLock {
    fn drop(&mut self) {
        // Explicitly, before the process mutex: a child spawned right now shares this open file
        // until it execs, and closing alone would leave the lock held for that moment.
        if let Some(f) = &self.folder {
            let _ = fs4::FileExt::unlock(f);
        }
    }
}

/// The zero-byte lock file `path` (created, never deleted), exclusively, after `mutex` (unless
/// `process` is false, which only the tests use, to act as another process). A held lock is
/// waited for at most `wait`, polling every 2 ms, and while `keep_waiting` says yes. A lock file
/// another account made is locked through a read handle.
fn folder_lock(
    path: &Path,
    mutex: &'static std::sync::Mutex<()>,
    wait: std::time::Duration,
    process: bool,
    keep_waiting: impl FnMut() -> bool,
) -> FolderLock {
    let held = process.then(|| mutex.lock_recover());
    let file = match std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
    {
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            std::fs::File::open(path).map_err(|_| e)
        }
        r => r,
    };
    let (folder, busy) = match file {
        Ok(f) => {
            let waited = crate::fsx::lock_wait_with(
                &f,
                crate::fsx::LockKind::Exclusive,
                crate::fsx::deadline_after(wait),
                crate::fsx::Pauses::fixed(std::time::Duration::from_millis(2)),
                keep_waiting,
            );
            match waited {
                Ok(crate::fsx::Waited::Held) => (Some(f), false),
                Ok(crate::fsx::Waited::TimedOut | crate::fsx::Waited::Stopped) => {
                    tracing::debug!("{}: still locked after {wait:?}", path.display());
                    (None, true)
                }
                Err(e) => {
                    tracing::debug!("{}: {e}", path.display());
                    (None, false)
                }
            }
        }
        Err(e) => {
            tracing::debug!("{}: {e}", path.display());
            (None, false)
        }
    };
    FolderLock {
        folder,
        busy,
        _process: held,
    }
}

/// The queue lock of the dataset `dir`: this process's mutex (unless `process` is false, which
/// only the tests use, to act as another process), then [`QUEUE_LOCK_FILE`], waiting at most
/// `wait` for it.
fn queue_lock(dir: &Path, wait: std::time::Duration, process: bool) -> FolderLock {
    folder_lock(
        &dir.join(QUEUE_LOCK_FILE),
        &REVIEW_LOCK,
        wait,
        process,
        || true,
    )
}

/// Serializes the writers of the day folders' `index.jsonl` within the process. Taken before
/// [`INDEX_LOCK_FILE`].
static INDEX_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The cross-process lock of every day folder's `index.jsonl` at the dataset's root (zero bytes,
/// never deleted; audit 2026-11 phase 2). Its writers: the collector's and the import's appends
/// ([`append_index`]: the import runs on a job thread of the service or in a `blue-onyx-prism
/// train import` process) and retention's rewrite ([`rewrite_index`]), which also removes the
/// emptied day, camera and scene folders under it. Without it a rewrite that read the index
/// before an import's append and renamed its copy after would drop the imported frame's line,
/// hiding the frame from the Collect tab and the review walk.
pub const INDEX_LOCK_FILE: &str = ".index.lock";
/// Longest wait for [`INDEX_LOCK_FILE`]. Holders keep it for one append or one day's rewrite
/// (milliseconds); running out means a stopped process. An append then goes on without it
/// (saving a frame wins over waiting), a rewrite is left for the next retention pass.
pub const INDEX_LOCK_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// The folder [`INDEX_LOCK_FILE`] of the day folder `day` lives in: the dataset root
/// (`<root>/<scene>/<camera>/<date>`), or `day` itself when it is not in the layout.
fn index_root(day: &Path) -> &Path {
    let mut up = day.ancestors().skip(2);
    up.next()
        .and_then(Path::file_name)
        .and_then(|n| n.to_str())
        .filter(|n| SCENES.contains(n))
        .and_then(|_| up.next())
        .unwrap_or(day)
}

/// [`INDEX_LOCK_FILE`] held for a rewrite of a day's index ([`lock_index`]), released on drop.
#[derive(Debug)]
pub struct IndexLock {
    _held: FolderLock,
}

/// The index lock of the dataset holding the day folder `day`, for a writer that must not go on
/// while another holds it ([`rewrite_index`], and retention around its folder removal). Waits at
/// most [`INDEX_LOCK_WAIT`], and stops waiting when the collector thread running it is asked to
/// stop ([`super::stop_requested`]); either is an error (try again later). Where a lock cannot
/// work at all (some network shares) it goes on under this process's own lock.
pub fn lock_index(day: &Path) -> Result<IndexLock> {
    lock_index_with(day, true)
}

fn lock_index_with(day: &Path, process: bool) -> Result<IndexLock> {
    let path = index_root(day).join(INDEX_LOCK_FILE);
    let held = folder_lock(&path, &INDEX_LOCK, INDEX_LOCK_WAIT, process, || {
        !super::stop_requested()
    });
    if held.busy {
        bail!(
            "{} is held by another process (an import writing frames?) or the service is \
             stopping; the index of {} is left as it is and the next retention pass tries again",
            path.display(),
            day.display()
        );
    }
    Ok(IndexLock { _held: held })
}

/// Append `line` to the index of the day folder `day` under [`INDEX_LOCK_FILE`] (the one way a
/// frame is listed: the collector and the import call it after the frame's image and sidecar
/// are in). A lock still held after [`INDEX_LOCK_WAIT`], or one that cannot work, does not stop
/// the append.
pub fn append_index(day: &Path, line: &IndexLine) -> std::io::Result<()> {
    append_index_with(day, line, true)
}

fn append_index_with(day: &Path, line: &IndexLine, process: bool) -> std::io::Result<()> {
    let text = serde_json::to_string(line).map_err(std::io::Error::other)?;
    let path = index_root(day).join(INDEX_LOCK_FILE);
    let held = folder_lock(&path, &INDEX_LOCK, INDEX_LOCK_WAIT, process, || true);
    if held.folder.is_none() {
        tracing::debug!(
            "{}: appending without the folder lock (it could not be had)",
            path.display()
        );
    }
    let out = append_line(&day.join(INDEX_FILE), &text);
    drop(held);
    out
}

/// Make the folder `dir` in a parent that is there. One that exists is success.
///
/// The only way a dataset folder and the folders in it are made: `create_dir_all` would make the
/// whole path again when the drive it is on is not connected, and frames would then go to the system
/// disk (P1). The dataset folder itself goes through [`super::config::make_dataset_folder`].
pub fn create_folder(dir: &Path) -> std::io::Result<()> {
    match std::fs::create_dir(dir) {
        Err(_) if dir.is_dir() => Ok(()),
        r => r,
    }
}

/// Make the day folder `day` (`<dataset>/<scene>/<camera>/<date>`) one level at a time, from the
/// dataset folder down ([`super::config::make_dataset_folder`], then [`create_below`]): with the
/// dataset's drive gone it fails with `NotFound` and makes nothing.
pub fn create_day(day: &Path) -> std::io::Result<()> {
    super::config::make_dataset_folder(index_root(day))?;
    create_below(day)
}

/// The levels of the day folder `day` below its dataset folder, each through [`create_folder`].
/// Retention removes an emptied day, camera and scene folder, and can take one of them between two
/// levels here, so a level that vanished is made once more; the dataset folder never is.
fn create_below(day: &Path) -> std::io::Result<()> {
    let root = index_root(day);
    let levels: Vec<&Path> = day.ancestors().take_while(|p| *p != root).collect();
    let make = || levels.iter().rev().try_for_each(|p| create_folder(p));
    match make() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && root.is_dir() => make(),
        r => r,
    }
}

/// Write `bytes` to `path`, a file of the day folder `day` the caller has just created, through
/// [`write_atomic`]; when the folder is gone, create it once more ([`create_below`]: a dataset folder
/// that went too is its drive, and stays gone) and write again. Retention
/// removes an empty day folder (left by an interrupted write, or emptied by the caps) under
/// [`INDEX_LOCK_FILE`], and a writer's [`create_day`] can land just before that removal. A
/// writer does not hold the lock from its [`create_day`] to its index append instead: an import
/// decodes and re-encodes images in between, and the collector thread would wait behind it for
/// every frame Blue Iris sends. Once the image is in, the folder is not empty and `remove_dir`
/// cannot take it, so the only window is up to the first write, and one retry covers it (another
/// removal needs another retention pass).
pub fn write_in_day(day: &Path, path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    match write_atomic(path, bytes) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && !day.is_dir() => {
            create_below(day)?;
            write_atomic(path, bytes)
        }
        r => r,
    }
}

/// Quality of the JPEG a frame that is not one is re-encoded to ([`write_frame`]).
pub const REENCODE_QUALITY: u8 = 92;

/// The steps of [`write_frame`] that touch the disk, in their order (what an
/// [`FrameWriteError::Io`] failed at).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameStep {
    /// Creating the day folder.
    Folder,
    /// Writing `<stem>.jpg`.
    Image,
    /// Writing `<stem>.json`.
    Sidecar,
    /// Appending the index line ([`append_index`]).
    Index,
}

/// Why [`write_frame`] wrote no frame. Nothing of the frame is left (the day folder it made may
/// stay, empty, for retention to remove).
#[derive(Debug)]
pub enum FrameWriteError {
    /// The image is not a JPEG and does not decode.
    Decode(anyhow::Error),
    /// The decoded image or the record could not be encoded (the JPEG, the sidecar's JSON).
    Encode(anyhow::Error),
    /// A file operation failed at `step`.
    Io {
        step: FrameStep,
        error: std::io::Error,
    },
}

impl std::fmt::Display for FrameWriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(e) | Self::Encode(e) => write!(f, "{e}"),
            Self::Io { error, .. } => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for FrameWriteError {}

/// Write one frame into its day folder `day` as `<stem>.jpg`, `<stem>.json` and an index line,
/// the one writer of the on-disk frame contract (`docs/reference/file-formats.md`; the collector's
/// [`super::store`] and the import's [`crate::training::import::write`] call it). `image` is kept
/// as it is when it is a JPEG (starts with `FF D8`), else decoded and re-encoded at
/// [`REENCODE_QUALITY`]; that happens before the day folder is made, so an image that does not
/// decode leaves no folder. `record.id` becomes `stem` and `record.image` the written image; the
/// sidecar is `record` as pretty JSON. The image goes in first ([`write_in_day`]), then the sidecar
/// (each atomic), then the line ([`append_index`], under the dataset's index lock): a sidecar
/// always has its image, and a frame is complete or absent, as a failed sidecar write removes the
/// image and a failed append both. Returns the index line and the frame's bytes on disk (image +
/// sidecar, the line's `bytes`).
pub fn write_frame(
    day: &Path,
    stem: &str,
    image: &[u8],
    record: &mut Record,
) -> Result<(IndexLine, u64), FrameWriteError> {
    let (bytes, original) = if image.starts_with(&[0xFF, 0xD8]) {
        (std::borrow::Cow::Borrowed(image), true)
    } else {
        let img = crate::image::decode(image).map_err(FrameWriteError::Decode)?;
        let jpeg =
            crate::image::encode_jpeg(&img, REENCODE_QUALITY).map_err(FrameWriteError::Encode)?;
        (std::borrow::Cow::Owned(jpeg), false)
    };
    let io = |step: FrameStep| move |error: std::io::Error| FrameWriteError::Io { step, error };
    record.id = stem.to_string();
    record.image = super::record::ImageInfo {
        file: format!("{stem}.jpg"),
        bytes: bytes.len() as u64,
        original,
    };
    let json = serde_json::to_vec_pretty(&*record)
        .map_err(|e| FrameWriteError::Encode(anyhow::Error::from(e)))?;
    create_day(day).map_err(io(FrameStep::Folder))?;
    let jpg = day.join(format!("{stem}.jpg"));
    fault(FrameStep::Image)
        .and_then(|()| write_in_day(day, &jpg, &bytes))
        .map_err(io(FrameStep::Image))?;
    let side = day.join(format!("{stem}.json"));
    if let Err(e) = fault(FrameStep::Sidecar).and_then(|()| write_atomic(&side, &json)) {
        let _ = std::fs::remove_file(&jpg);
        return Err(io(FrameStep::Sidecar)(e));
    }
    let total = (bytes.len() + json.len()) as u64;
    let line = IndexLine::of(record, total);
    if let Err(e) = fault(FrameStep::Index).and_then(|()| append_index(day, &line)) {
        // Audit 2026-11 (QA-054): no index line, no frame. Left behind, it would be counted by
        // retention and listed as a stray, yet missing from the summary and the review queue.
        let _ = std::fs::remove_file(&side);
        let _ = std::fs::remove_file(&jpg);
        return Err(io(FrameStep::Index)(e));
    }
    Ok((line, total))
}

#[cfg(test)]
thread_local! {
    /// The step [`write_frame`] fails at on this thread, with this error kind (tests).
    static FRAME_FAULT: std::cell::Cell<Option<(FrameStep, std::io::ErrorKind)>> =
        const { std::cell::Cell::new(None) };
}

/// Make [`write_frame`] on this thread fail at a step, before doing it (`None`: never). Tests
/// only.
#[cfg(test)]
pub(crate) fn fail_frames_at(fault: Option<(FrameStep, std::io::ErrorKind)>) {
    FRAME_FAULT.with(|f| f.set(fault));
}

/// The error [`fail_frames_at`] asked for at `step`; always Ok outside the tests.
#[allow(
    clippy::unnecessary_wraps,
    reason = "the test fault seam: an error only under cfg(test)"
)]
fn fault(step: FrameStep) -> std::io::Result<()> {
    #[cfg(test)]
    if let Some((at, kind)) = FRAME_FAULT.with(std::cell::Cell::get)
        && at == step
    {
        return Err(std::io::Error::from(kind));
    }
    let _ = step;
    Ok(())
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
            queued_at: super::utc_rfc3339(std::time::SystemTime::now()),
        });
    }
    if lines.is_empty() {
        return Ok(0);
    }
    let lock = queue_lock(dir, QUEUE_LOCK_WAIT, true);
    if lock.folder.is_none() {
        tracing::debug!(
            "{}: queueing without the folder lock (it could not be had)",
            dir.join(QUEUE_LOCK_FILE).display()
        );
    }
    let added = append_review_lines(dir, lines)?;
    drop(lock);
    if added > 0 {
        super::labels::index::queue_written(dir);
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
    let lock = queue_lock(dir, COMPACT_LOCK_WAIT, true);
    if lock.folder.is_none() {
        return Ok(None);
    }
    let done = compact_locked(dir)?;
    drop(lock);
    if done.is_some_and(|c| c.dropped() > 0) {
        super::labels::index::queue_written(dir);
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
            let gone = parse_rel(&l.frame).is_some_and(|r| {
                std::fs::symlink_metadata(r.to_path(dir, "jpg"))
                    .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
            });
            if gone {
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
/// frames the queue cannot list.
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
mod tests {
    use super::*;

    /// A 16x8 JPEG.
    fn small_jpeg() -> Vec<u8> {
        let img = crate::image::RgbImage {
            width: 16,
            height: 8,
            rgb: (0..16 * 8 * 3).map(|i| (i % 251) as u8).collect(),
        };
        crate::image::encode_jpeg(&img, 90).unwrap()
    }

    fn frame_record() -> Record {
        Record {
            camera: "cam".into(),
            scene: "day".into(),
            ..super::super::record::empty_record()
        }
    }

    /// The file names in `day`, sorted (none when it is missing).
    fn names_in(day: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(day)
            .map(|r| {
                r.flatten()
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        names
    }

    /// A dataset copied from a Mac to exFAT holds a `._<name>` AppleDouble file beside every file
    /// (and `.DS_Store`). They are no frames, strays, label files or prunable images: nothing
    /// lists, reads or deletes them, and a frame beside them is handled as before.
    #[test]
    fn files_another_os_left_are_skipped_and_kept() {
        assert!(is_os_metadata("._20261124T000000000Z_a.labels.json"));
        assert!(is_os_metadata(".DS_Store"));
        assert!(!is_os_metadata("20261124T000000000Z_a.jpg"));
        assert!(!is_os_metadata(".index.lock"));

        let root = crate::test_dirs::TempDir::new("os-metadata");
        let day = root.join("day/cam/2026-11-24");
        let stem = "20261124T000000000Z_a";
        write_frame(&day, stem, &small_jpeg(), &mut frame_record()).unwrap();
        // AppleDouble header (magic 00 05 16 07, version 2): no JPEG, no JSON.
        let apple_double = [0u8, 5, 22, 7, 0, 2, 0, 0, 0, 0, 0, 0];
        let foreign = [
            format!("._{stem}.jpg"),
            format!("._{stem}.json"),
            format!("._{stem}.labels.json"),
            // An AppleDouble jpg with no label file beside it: once counted as a prunable frame.
            "._20261124T000001000Z_b.jpg".to_string(),
            ".DS_Store".to_string(),
        ];
        for name in &foreign {
            std::fs::write(day.join(name), apple_double).unwrap();
        }
        std::fs::write(root.join("day/._cam"), apple_double).unwrap();
        std::fs::write(root.join(".DS_Store"), apple_double).unwrap();

        let strays = crate::collect::labels::strays::find(&root);
        assert_eq!((strays.count, strays.unlisted), (0, 0), "{strays:?}");
        let scan = crate::collect::labels::scan_labels(&root);
        assert!(scan.files.is_empty() && scan.orphans.is_empty(), "{scan:?}");
        let usage = crate::retention::dataset_usage(&root);
        assert_eq!(usage.protected_frames, 0, "{usage:?}");
        let frame_bytes = std::fs::metadata(day.join(format!("{stem}.jpg")))
            .unwrap()
            .len()
            + std::fs::metadata(day.join(format!("{stem}.json")))
                .unwrap()
                .len();
        assert_eq!(usage.prunable_bytes, frame_bytes, "{usage:?}");

        // A prune down to nothing deletes the frame and none of the other OS's files.
        crate::retention::prune_dataset(&root, 0, 1).unwrap();
        assert!(!day.join(format!("{stem}.jpg")).exists());
        for name in &foreign {
            assert!(day.join(name).is_file(), "{name} kept");
        }
        assert!(root.join("day/._cam").is_file());
        assert!(root.join(".DS_Store").is_file());
    }

    /// Audit 2026-11 phase 9 (Q:collect-7): the shared writer keeps a JPEG as it is, names the
    /// record after the stem, and lists the frame under the dataset's index lock.
    #[test]
    fn a_frame_is_its_image_its_sidecar_and_an_index_line() {
        let root = crate::test_dirs::TempDir::new("write-frame");
        let day = root.join("day/cam/2026-11-24");
        let jpeg = small_jpeg();
        let mut rec = frame_record();
        let (line, total) = write_frame(&day, "s1", &jpeg, &mut rec).unwrap();
        assert_eq!(rec.id, "s1");
        assert_eq!(
            rec.image,
            super::super::record::ImageInfo {
                file: "s1.jpg".into(),
                bytes: jpeg.len() as u64,
                original: true,
            }
        );
        assert_eq!(std::fs::read(day.join("s1.jpg")).unwrap(), jpeg);
        let side = std::fs::read(day.join("s1.json")).unwrap();
        assert_eq!(side, serde_json::to_vec_pretty(&rec).unwrap());
        assert_eq!(total, (jpeg.len() + side.len()) as u64);
        assert_eq!(line, IndexLine::of(&rec, total));
        assert_eq!(read_index(&day.join(INDEX_FILE)), [line]);
        assert!(root.join(INDEX_LOCK_FILE).is_file(), "the index lock");
        assert_eq!(names_in(&day), ["index.jsonl", "s1.jpg", "s1.json"]);
    }

    #[test]
    fn another_image_is_reencoded_and_one_that_does_not_decode_leaves_no_folder() {
        let root = crate::test_dirs::TempDir::new("write-frame-png");
        let day = root.join("day/cam/2026-11-24");
        let img = crate::image::decode(&small_jpeg()).unwrap();
        let mut png = Vec::new();
        image::write_buffer_with_format(
            &mut std::io::Cursor::new(&mut png),
            &img.rgb,
            img.width,
            img.height,
            image::ExtendedColorType::Rgb8,
            image::ImageFormat::Png,
        )
        .unwrap();
        let mut rec = frame_record();
        write_frame(&day, "p", &png, &mut rec).unwrap();
        let jpg = std::fs::read(day.join("p.jpg")).unwrap();
        assert_eq!(
            jpg,
            crate::image::encode_jpeg(&img, REENCODE_QUALITY).unwrap()
        );
        assert!(!rec.image.original);
        assert_eq!(rec.image.bytes, jpg.len() as u64);
        let other = root.join("night/cam/2026-11-24");
        let e = write_frame(&other, "x", b"not an image", &mut frame_record()).unwrap_err();
        assert!(matches!(e, FrameWriteError::Decode(_)), "{e:?}");
        assert!(
            !other.exists(),
            "no folder for a frame that does not decode"
        );
    }

    /// Audit 2026-11 phase 9 (Q:collect-7): whichever write fails, the image, the sidecar or the
    /// index line, nothing of the frame is left (and the day's other frames stay as they were).
    #[test]
    fn a_failed_write_leaves_no_part_of_the_frame() {
        let jpeg = small_jpeg();
        for step in [FrameStep::Image, FrameStep::Sidecar, FrameStep::Index] {
            let root = crate::test_dirs::TempDir::new("write-frame-fault");
            let day = root.join("day/cam/2026-11-24");
            write_frame(&day, "before", &jpeg, &mut frame_record()).unwrap();
            fail_frames_at(Some((step, std::io::ErrorKind::StorageFull)));
            let out = write_frame(&day, "s1", &jpeg, &mut frame_record());
            fail_frames_at(None);
            match out {
                Err(FrameWriteError::Io { step: at, error }) => {
                    assert_eq!(at, step);
                    assert_eq!(error.kind(), std::io::ErrorKind::StorageFull);
                }
                other => panic!("{step:?}: {other:?}"),
            }
            assert_eq!(
                names_in(&day),
                ["before.jpg", "before.json", "index.jsonl"],
                "{step:?}"
            );
            assert_eq!(read_index(&day.join(INDEX_FILE)).len(), 1, "{step:?}");
        }
    }

    #[test]
    fn camera_folder_names() {
        assert_eq!(camera_dir("m|cam:driveway", 10, 10), "driveway");
        assert_eq!(camera_dir("m|cam:Back Yard/../x", 10, 10), "back_yard____x");
        assert_eq!(camera_dir("m|640x480", 640, 480), "frame-640x480");
        assert_eq!(camera_dir("m|cam:...", 4, 3), "frame-4x3");
        assert_eq!(
            camera_dir(&format!("m|cam:{}", "a".repeat(100)), 1, 1).len(),
            64
        );
        assert_eq!(safe_id("ab/../c d"), "abcd");
        assert_eq!(safe_id("../"), "req");
    }

    // QA-059 / QA-186: a Windows device name never becomes a camera folder, on any OS; folders
    // written under such a name before still read.
    #[test]
    fn camera_folders_are_never_windows_device_names() {
        for n in ["AUX", "con", "Nul", "PRN", "com1", "LPT9"] {
            let d = camera_dir(&format!("m|cam:{n}"), 1, 1);
            assert!(!crate::fsx::is_windows_reserved(&d), "{d}");
            assert!(camera_ok(&d), "{d}");
            assert_eq!(d, format!("{}_", n.to_ascii_lowercase()));
        }
        assert_eq!(camera_dir("m|cam:AUX", 1, 1), "aux_");
        assert_eq!(camera_dir("m|cam:console", 1, 1), "console");
        assert_eq!(camera_dir("m|cam:com10", 1, 1), "com10");
        assert!(camera_ok("aux"));
        assert!(parse_rel("day/aux/2026-01-01/x.jpg").is_some());
    }

    #[test]
    fn relative_paths_are_strict() {
        let ok = "ir/driveway/2026-10-22/20261022T010203004Z_abcd1234.jpg";
        let r = parse_rel(ok).unwrap();
        assert_eq!(r.jpg(), ok);
        assert_eq!(r.json(), ok.replace(".jpg", ".json"));
        for bad in [
            "",
            "ir/driveway/2026-10-22",
            "dusk/driveway/2026-10-22/a.jpg",
            "ir/../2026-10-22/a.jpg",
            "ir/driveway/../a.jpg",
            "ir/driveway/2026-10-22/../../../etc/passwd",
            "ir/drive way/2026-10-22/a.jpg",
            "ir/Driveway/2026-10-22/a.jpg",
            "ir/driveway/2026-1-22/a.jpg",
            "ir/driveway/2026-10-22/a.png",
            "ir/driveway/2026-10-22/.jpg",
            "ir/driveway/2026-10-22/a.b.jpg",
            "/ir/driveway/2026-10-22/a.jpg",
            "ir\\driveway\\2026-10-22\\a.jpg",
            "ir/driveway/2026-10-22/sub/a.jpg",
            "ir/driveway/2026-10-22/a.jpg\0",
        ] {
            assert!(parse_rel(bad).is_none(), "{bad:?} accepted");
        }
    }

    #[test]
    fn stems_of_every_zone_are_valid_paths() {
        let at = |s: &str| chrono::DateTime::parse_from_rfc3339(s).unwrap().to_utc();
        let zone = |s: &str| s.parse::<crate::clock::Zone>().unwrap();
        // The new stems, with the longest request id, and the old UTC one.
        let id = "x".repeat(MAX_ID_LEN);
        for ok in [
            format!("day/cam/2026-11-16/20261116T140211583-0800_{id}.jpg"),
            format!("day/cam/2026-11-17/20261117T033211583p0530_{id}.json"),
            "day/cam/2026-11-16/20261116T220211583Z_abc.jpg".to_string(),
            "day/cam/2026-11-16/20261116T140211583-0800_imp-abcd1234-00001.jpg".to_string(),
        ] {
            let r = parse_rel(&ok).unwrap_or_else(|| panic!("{ok} refused"));
            assert!(crate::clock::parse_frame_stamp(&r.stem).is_some(), "{ok}");
        }
        // `+` is never written; a path holding one is refused.
        assert!(parse_rel("day/cam/2026-11-17/20261117T033211583+0530_a.jpg").is_none());
        // The folder is the stem's date, in every zone, across midnight edges.
        let instants = [
            "2026-11-17T07:59:59.999Z",
            "2026-11-17T08:00:00.000Z",
            "2026-11-16T18:29:59.999Z",
            "2026-11-16T18:30:00.000Z",
            "2026-11-16T23:59:59.999Z",
            "2026-03-08T10:00:00.000Z",
            "2026-11-01T08:30:00.000Z",
        ];
        for z in [
            "utc",
            "local",
            "America/Los_Angeles",
            "Asia/Kolkata",
            "+14:00",
            "-12:00",
        ] {
            for i in instants {
                let (z, t) = (zone(z), at(i));
                let date = day_folder(z, t);
                let stem = format!("{}_{}", z.frame_stamp(t), safe_id("req-1"));
                let rel = format!("night/cam/{date}/{stem}.jpg");
                let r = parse_rel(&rel).unwrap_or_else(|| panic!("{rel} refused"));
                assert_eq!(
                    Some(r.date.replace('-', "").as_str()),
                    r.stem.get(..8),
                    "{rel}"
                );
                assert_eq!(crate::clock::parse_frame_stamp(&r.stem), Some(t), "{rel}");
            }
        }
        let la = zone("America/Los_Angeles");
        assert_eq!(day_folder(la, at("2026-11-17T07:59:59.999Z")), "2026-11-16");
        assert_eq!(day_folder(la, at("2026-11-17T08:00:00Z")), "2026-11-17");
        assert_eq!(
            day_folder(crate::clock::Zone::Utc, at("2026-11-17T07:59:59Z")),
            "2026-11-17"
        );
    }

    #[test]
    fn index_lines_round_trip_through_the_summary() {
        let line = |id: &str, ts: &str, b: Vec<Bucket>| IndexLine {
            id: id.into(),
            timestamp: ts.into(),
            scene: "ir".into(),
            camera: "cam".into(),
            model: "m".into(),
            buckets: b,
            labels: vec!["person".into()],
            bytes: 100,
        };
        let mut s = Summary::default();
        for i in 0..10 {
            s.add(
                &line(
                    &format!("f{i}"),
                    &format!("2026-10-22T00:00:0{i}Z"),
                    vec![Bucket::Positive, Bucket::Suppressed],
                ),
                "2026-10-22",
            );
        }
        assert_eq!(s.frames, 10);
        assert_eq!(s.bytes, 1000);
        assert_eq!(s.count("ir", Bucket::Positive), 10);
        assert_eq!(s.count("day", Bucket::Positive), 0);
        let newest = &s.newest[&Bucket::Suppressed];
        assert_eq!(newest.len(), NEWEST_PER_BUCKET);
        assert_eq!(newest[0].rel, "ir/cam/2026-10-22/f9.jpg");
        assert_eq!(s.by_camera["cam"].newest, "2026-10-22T00:00:09Z");
        assert_eq!(s.by_label["person"]["ir"], 10);
    }

    fn index_line(id: &str, scene: &str, labels: &[&str]) -> IndexLine {
        IndexLine {
            id: id.into(),
            timestamp: "2026-10-22T00:00:00Z".into(),
            scene: scene.into(),
            camera: "cam".into(),
            model: "m".into(),
            buckets: vec![Bucket::Positive],
            labels: labels.iter().map(|l| l.to_string()).collect(),
            bytes: 10,
        }
    }

    #[test]
    fn labels_count_once_per_frame_and_empty_frames_count_as_none() {
        let mut s = Summary::default();
        s.add(
            &index_line("a", "day", &["person", "person", "car"]),
            "2026-10-22",
        );
        s.add(&index_line("b", "night", &["person"]), "2026-10-22");
        s.add(&index_line("c", "ir", &[]), "2026-10-22");
        assert_eq!(
            s.by_label["person"]["day"], 1,
            "deduplicated within a frame"
        );
        assert_eq!(s.by_label["person"]["night"], 1);
        assert_eq!(s.by_label["car"]["day"], 1);
        assert_eq!(s.by_label[NO_DETECTION]["ir"], 1);
        assert_eq!(s.by_label.len(), 3);
    }

    #[test]
    fn scan_rebuilds_the_label_counts_from_the_index() {
        let dir = std::env::temp_dir().join(format!("bop-layout-{}", uuid::Uuid::new_v4()));
        let day = dir.join("night/cam/2026-10-22");
        std::fs::create_dir_all(&day).unwrap();
        for l in [
            index_line("a", "night", &["dog", "dog"]),
            index_line("b", "night", &[]),
        ] {
            append_line(&day.join(INDEX_FILE), &serde_json::to_string(&l).unwrap()).unwrap();
        }
        let s = Summary::scan(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(s.frames, 2);
        assert_eq!(s.by_label["dog"]["night"], 1);
        assert_eq!(s.by_label[NO_DETECTION]["night"], 1);
    }

    fn tmp(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bop-layout-{tag}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn review_line(frame: &str) -> ReviewLine {
        ReviewLine {
            version: REVIEW_VERSION,
            frame: frame.into(),
            sidecar: frame.replace(".jpg", ".json"),
            id: "x".into(),
            buckets: vec![Bucket::Positive],
            scene: "ir".into(),
            camera: "cam".into(),
            queued_at: "2026-10-22T00:00:00Z".into(),
        }
    }

    /// An image for each of `frames` (`<scene>/<camera>/<date>/<stem>.jpg`).
    fn images(dir: &Path, frames: &[String]) {
        for f in frames {
            let p = dir.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"x").unwrap();
        }
    }

    fn frame(i: usize) -> String {
        format!("ir/c/2026-10-22/20261022T000000000Z_f{i}.jpg")
    }

    #[test]
    fn compaction_drops_duplicates_and_gone_frames_and_keeps_the_rest_in_order() {
        let dir = tmp("compact");
        let (a, b, gone) = (frame(1), frame(2), frame(3));
        images(&dir, &[a.clone(), b.clone()]);
        let queue = dir.join(REVIEW_QUEUE_FILE);
        let line = |f: &str| serde_json::to_string(&review_line(f)).unwrap();
        let mut text = String::new();
        for l in [
            line(&b),
            line(&a),
            line(&gone),
            line(&b),
            "{damaged".into(),
            line(&a),
        ] {
            text.push_str(&l);
            text.push('\n');
        }
        std::fs::write(&queue, &text).unwrap();
        let c = compact_review(&dir).unwrap().unwrap();
        assert_eq!(
            c,
            Compacted {
                kept: 3,
                duplicates: 2,
                gone: 1
            }
        );
        let frames: Vec<String> = read_review(&queue).into_iter().map(|l| l.frame).collect();
        assert_eq!(
            frames,
            [b.clone(), a.clone()],
            "first line of each frame, in order"
        );
        assert_eq!(
            read_lines::<ReviewLine>(&queue).damaged,
            1,
            "a damaged line is kept"
        );
        // Nothing left to drop: the file is not rewritten.
        let before = std::fs::read(&queue).unwrap();
        assert_eq!(compact_review(&dir).unwrap().unwrap().dropped(), 0);
        assert_eq!(std::fs::read(&queue).unwrap(), before);
        // No queue: nothing to do. A queue whose lock another process holds: left alone.
        assert_eq!(compact_review(&tmp("none")).unwrap(), None);
        std::fs::write(&queue, format!("{}\n{}\n", line(&a), line(&a))).unwrap();
        let other = queue_lock(&dir, std::time::Duration::ZERO, false);
        assert!(other.folder.is_some());
        let started = std::time::Instant::now();
        assert_eq!(compact_review(&dir).unwrap(), None);
        assert!(started.elapsed() >= COMPACT_LOCK_WAIT);
        drop(other);
        assert_eq!(compact_review(&dir).unwrap().unwrap().duplicates, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_append_of_another_process_during_compaction_is_never_lost() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        /// Set when the appender's thread ends, a panic included, so the compactor stops waiting.
        struct Ended<'a>(&'a AtomicBool);
        impl Drop for Ended<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        // The writers take turns: after each compaction the compactor waits for the appender's
        // next line. Without it the compactor took the lock again within microseconds, 600 times
        // in a row, and the appender, which polls every 2 ms, could wait out its whole
        // QUEUE_LOCK_WAIT on a slow Windows runner (CI, 2026-12-17). A service compacts once a
        // sweep, never back to back. Each append still waits through a compaction.
        let appended = AtomicUsize::new(0);
        let ended = AtomicBool::new(false);
        let dir = tmp("two-writers");
        const N: usize = 300;
        let frames: Vec<String> = (0..N).map(frame).collect();
        images(&dir, &frames);
        let queue = dir.join(REVIEW_QUEUE_FILE);
        std::thread::scope(|s| {
            // "Another process": the folder lock only, never this process's mutex.
            s.spawn(|| {
                let _ended = Ended(&ended);
                for (i, f) in frames.iter().enumerate() {
                    let started = std::time::Instant::now();
                    let lock = queue_lock(&dir, QUEUE_LOCK_WAIT, false);
                    assert!(
                        lock.folder.is_some(),
                        "append {i}: no lock after {:?} (busy: {})",
                        started.elapsed(),
                        lock.busy
                    );
                    append_review_lines(&dir, vec![review_line(f)]).unwrap();
                    appended.fetch_add(1, Ordering::SeqCst);
                }
            });
            s.spawn(|| {
                for i in 0..N {
                    // A line of a frame that is gone, so every compaction rewrites the file.
                    {
                        let _l = queue_lock(&dir, QUEUE_LOCK_WAIT, true);
                        let gone = format!("ir/c/2026-10-23/20261023T000000000Z_g{i}.jpg");
                        append_line(&queue, &serde_json::to_string(&review_line(&gone)).unwrap())
                            .unwrap();
                    }
                    let before = appended.load(Ordering::SeqCst);
                    compact_review(&dir).unwrap();
                    while appended.load(Ordering::SeqCst) == before && !ended.load(Ordering::SeqCst)
                    {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                }
            });
        });
        compact_review(&dir).unwrap();
        let mut got: Vec<String> = read_review(&queue).into_iter().map(|l| l.frame).collect();
        got.sort();
        let mut want = frames.clone();
        want.sort();
        assert_eq!(got.len(), N, "every appended frame is still queued");
        assert_eq!(got, want);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_torn_last_line_does_not_swallow_the_next_good_one() {
        let dir = tmp("torn");
        // An index: crash or ENOSPC mid-append left half a line and no newline.
        let index = dir.join(INDEX_FILE);
        let good = serde_json::to_string(&index_line("a", "ir", &[])).unwrap();
        std::fs::write(&index, format!("{good}\n{{\"id\":\"tor")).unwrap();
        let next = serde_json::to_string(&index_line("b", "ir", &[])).unwrap();
        append_line(&index, &next).unwrap();
        let ids: Vec<String> = read_index(&index).into_iter().map(|l| l.id).collect();
        assert_eq!(ids, ["a", "b"]);
        // The review queue the same way.
        let queue = dir.join(REVIEW_QUEUE_FILE);
        let good = serde_json::to_string(&review_line("ir/c/2026-10-22/a.jpg")).unwrap();
        std::fs::write(&queue, format!("{good}\n{{\"version\":1,\"fr")).unwrap();
        let next = serde_json::to_string(&review_line("ir/c/2026-10-22/b.jpg")).unwrap();
        append_line(&queue, &next).unwrap();
        let frames: Vec<String> = read_review(&queue).into_iter().map(|l| l.frame).collect();
        assert_eq!(frames, ["ir/c/2026-10-22/a.jpg", "ir/c/2026-10-22/b.jpg"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn one_invalid_byte_costs_only_its_line() {
        let dir = tmp("utf8");
        let index = dir.join(INDEX_FILE);
        let mut bytes = Vec::new();
        for id in ["a", "b"] {
            bytes.extend_from_slice(
                serde_json::to_string(&index_line(id, "ir", &[]))
                    .unwrap()
                    .as_bytes(),
            );
            bytes.push(b'\n');
            bytes.extend_from_slice(b"\xff\xfe not json\n");
        }
        std::fs::write(&index, &bytes).unwrap();
        assert_eq!(read_index(&index).len(), 2);
        let read = read_lines::<IndexLine>(&index);
        assert_eq!((read.lines.len(), read.damaged), (2, 2));
        assert_eq!(read.failed, None);
        let queue = dir.join(REVIEW_QUEUE_FILE);
        let mut bytes = serde_json::to_vec(&review_line("ir/c/2026-10-22/a.jpg")).unwrap();
        bytes.extend_from_slice(b"\n\xff\n");
        std::fs::write(&queue, &bytes).unwrap();
        assert_eq!(read_review(&queue).len(), 1);
        assert_eq!(read_lines::<ReviewLine>(&queue).damaged, 1);
        // Damage inside a string is kept, replaced: the line still names its frame.
        let line = serde_json::to_string(&review_line("ir/c/2026-10-22/a.jpg")).unwrap();
        let bytes = line.replace("\"x\"", "\"\u{1}\"").into_bytes();
        let at = bytes.iter().position(|b| *b == 1).unwrap();
        let mut damaged = bytes.clone();
        damaged[at] = 0xff;
        std::fs::write(&queue, &damaged).unwrap();
        let read = read_lines::<ReviewLine>(&queue);
        assert_eq!((read.lines.len(), read.damaged), (1, 0));
        assert_eq!(read.lines[0].id, "\u{fffd}");
        // A missing file is empty, with nothing to report.
        let none = read_lines::<ReviewLine>(&dir.join("none.jsonl"));
        assert_eq!((none.lines.len(), none.damaged, none.failed), (0, 0, None));
        // A file that cannot be read is said to be so.
        let folder = read_lines::<ReviewLine>(&dir);
        assert!(folder.failed.is_some());
        assert!(
            rewrite_index(&dir.join("x")).is_ok(),
            "no index, nothing to do"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_scan_counts_the_lines_it_could_not_read() {
        let dir = tmp("scan");
        let day = dir.join("night/cam/2026-10-22");
        std::fs::create_dir_all(&day).unwrap();
        let mut bytes = serde_json::to_vec(&index_line("a", "night", &[])).unwrap();
        bytes.extend_from_slice(b"\n\xff\xfe\n{\"id\":\"torn");
        std::fs::write(day.join(INDEX_FILE), &bytes).unwrap();
        let s = Summary::scan(&dir);
        assert_eq!((s.frames, s.damaged_lines), (1, 2));
        assert_eq!(
            serde_json::to_value(&s).unwrap()["damaged_lines"],
            serde_json::json!(2)
        );
        assert!(
            serde_json::to_value(Summary::default()).unwrap()["damaged_lines"].is_null(),
            "an intact dataset's summary is unchanged"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn an_unreadable_index_is_not_rewritten_as_empty() {
        use std::os::unix::fs::PermissionsExt;
        let day = tmp("eacces");
        let index = day.join(INDEX_FILE);
        append_line(
            &index,
            &serde_json::to_string(&index_line("a", "ir", &[])).unwrap(),
        )
        .unwrap();
        std::fs::set_permissions(&index, std::fs::Permissions::from_mode(0o000)).unwrap();
        if std::fs::read(&index).is_err() {
            assert!(rewrite_index(&day).is_err());
            assert!(index.exists(), "kept");
        }
        let _ = std::fs::remove_dir_all(&day);
    }

    #[test]
    fn appending_to_an_empty_file_or_after_a_newline_adds_no_blank_line() {
        let dir = tmp("plain");
        let p = dir.join("x.jsonl");
        append_line(&p, "1").unwrap();
        append_line(&p, "2").unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"1\n2\n");
        // A torn tail gets its newline in the same write.
        std::fs::write(&p, b"1\n2").unwrap();
        append_line(&p, "3").unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"1\n2\n3\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_damaged_index_is_not_deleted_as_empty() {
        let day = tmp("rewrite");
        std::fs::write(day.join("a.jpg"), b"x").unwrap();
        let mut bytes = serde_json::to_vec(&index_line("a", "ir", &[])).unwrap();
        bytes.extend_from_slice(b"\n\xff\n");
        std::fs::write(day.join(INDEX_FILE), &bytes).unwrap();
        assert_eq!(rewrite_index(&day).unwrap(), 1);
        assert_eq!(read_index(&day.join(INDEX_FILE)).len(), 1);
        let _ = std::fs::remove_dir_all(&day);
    }

    #[test]
    fn a_walker_looks_at_a_day_folder_once() {
        let dir = tmp("walker-days");
        let rel = |date: &str, stem: &str| format!("ir/cam/{date}/{stem}.jpg");
        let day = dir.join("ir/cam/2026-10-22");
        std::fs::create_dir_all(&day).unwrap();
        for stem in ["a", "b"] {
            std::fs::write(day.join(format!("{stem}.jpg")), b"x").unwrap();
        }
        let mut w = Walker::new(&dir);
        assert!(w.resolve(&rel("2026-10-22", "a"), "jpg").is_some());
        assert!(w.resolve(&rel("2026-10-22", "b"), "jpg").is_some());
        assert!(w.resolve(&rel("2026-10-22", "gone"), "jpg").is_none());
        assert_eq!(w.day_lookups, 1, "a folder that is there");
        // A folder that is not there costs one failed look, not one per frame.
        let mut w = Walker::new(&dir);
        for i in 0..50 {
            assert!(
                w.resolve(&rel("2026-10-23", &format!("f{i}")), "jpg")
                    .is_none()
            );
        }
        assert_eq!(w.day_lookups, 1, "a folder that is gone");
        // The threads of a walk share what the root cost; each keeps its own days.
        let clone = w.clone();
        assert_eq!(clone.root, w.root);
        assert!(w.resolve(&rel("2026-10-22", "a"), "jpg").is_some());
        assert_eq!(w.day_lookups, 2, "another folder");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The dataset's index lock as another process holds it: a handle of its own, no mutex.
    fn hold_index_lock(dir: &Path) -> std::fs::File {
        let f = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(dir.join(INDEX_LOCK_FILE))
            .unwrap();
        fs4::FileExt::try_lock(&f).unwrap();
        f
    }

    /// Wait (bounded) for `t` to end, then its answer.
    fn finished<T>(t: std::thread::JoinHandle<T>) -> T {
        t.join().unwrap()
    }

    /// Audit 2026-11 phase 2 (Q:collect-1): a rewrite that read the index before an import's
    /// append and renamed its copy after would lose the imported frame's line. The rewrite waits
    /// for the index lock the import holds, then keeps the line.
    #[test]
    fn an_import_append_during_a_rewrite_is_never_lost() {
        let dir = tmp("index-lock-rewrite");
        let day = dir.join("ir/cam/2026-10-22");
        std::fs::create_dir_all(&day).unwrap();
        std::fs::write(day.join("kept.jpg"), b"x").unwrap();
        for id in ["kept", "deleted"] {
            append_line(
                &day.join(INDEX_FILE),
                &serde_json::to_string(&index_line(id, "ir", &[])).unwrap(),
            )
            .unwrap();
        }
        // "The import" holds the lock while it writes its frame and appends the line.
        let held = hold_index_lock(&dir);
        let rewrite = {
            let day = day.clone();
            std::thread::spawn(move || rewrite_index(&day))
        };
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(
            !rewrite.is_finished(),
            "the rewrite waits for the index lock"
        );
        std::fs::write(day.join("imported.jpg"), b"x").unwrap();
        append_line(
            &day.join(INDEX_FILE),
            &serde_json::to_string(&index_line("imported", "ir", &[])).unwrap(),
        )
        .unwrap();
        fs4::FileExt::unlock(&held).unwrap();
        assert_eq!(finished(rewrite).unwrap(), 2);
        let ids: Vec<String> = read_index(&day.join(INDEX_FILE))
            .into_iter()
            .map(|l| l.id)
            .collect();
        assert_eq!(ids, ["kept", "imported"]);
        assert!(dir.join(INDEX_LOCK_FILE).is_file(), "the lock file stays");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_index_append_waits_for_the_lock_and_lands_after_it() {
        let dir = tmp("index-lock-append");
        let day = dir.join("night/cam/2026-10-22");
        std::fs::create_dir_all(&day).unwrap();
        let held = hold_index_lock(&dir);
        let append = {
            let day = day.clone();
            std::thread::spawn(move || append_index(&day, &index_line("a", "night", &["dog"])))
        };
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!append.is_finished(), "the append waits for the index lock");
        assert!(read_index(&day.join(INDEX_FILE)).is_empty());
        fs4::FileExt::unlock(&held).unwrap();
        finished(append).unwrap();
        let read = read_index(&day.join(INDEX_FILE));
        assert_eq!(read.len(), 1);
        assert_eq!(read[0].labels, ["dog"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_index_lock_lives_at_the_dataset_root() {
        let root = Path::new("data");
        let day = root.join("ir").join("cam").join("2026-10-22");
        assert_eq!(index_root(&day), root);
        // Not in the layout: beside the index itself.
        let other = root.join("photos").join("cam").join("2026-10-22");
        assert_eq!(index_root(&other), other.as_path());
        assert_eq!(index_root(Path::new("x")), Path::new("x"));
    }

    #[test]
    fn a_day_folder_removed_before_the_first_write_is_made_again() {
        let dir = tmp("write-in-day");
        let day = dir.join("day/cam/2026-10-22");
        std::fs::create_dir_all(&day).unwrap();
        // Retention removed it, still empty, between `create_day` and the image.
        std::fs::remove_dir(&day).unwrap();
        std::fs::remove_dir(day.parent().unwrap()).unwrap();
        let jpg = day.join("a.jpg");
        write_in_day(&day, &jpg, b"img").unwrap();
        assert_eq!(std::fs::read(&jpg).unwrap(), b"img");
        // A folder that is there and another error stay errors.
        let file_as_day = day.join("a.jpg");
        assert!(write_in_day(&file_as_day, &file_as_day.join("b.jpg"), b"x").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// P1: a frame write makes the dataset folder only inside a folder that is there. With
    /// its drive gone it fails and nothing is made, the retry of [`write_in_day`] included.
    #[test]
    fn a_frame_write_never_makes_the_folder_of_a_drive_that_is_gone() {
        let dir = tmp("gone-drive");
        let drive = dir.join("drive");
        let day = drive.join("dataset/ir/cam/2026-10-22");
        let jpeg = [0xFF, 0xD8, 0xFF, 0xD9];
        let mut rec = crate::collect::record::empty_record();
        let e = write_frame(&day, "a", &jpeg, &mut rec).unwrap_err();
        assert!(
            matches!(&e, FrameWriteError::Io { step: FrameStep::Folder, error }
                if error.kind() == std::io::ErrorKind::NotFound),
            "{e:?}"
        );
        assert!(write_in_day(&day, &day.join("a.jpg"), b"img").is_err());
        assert!(!drive.exists());
        // The drive is there: its dataset folder is made on the first frame.
        std::fs::create_dir(&drive).unwrap();
        write_frame(&day, "a", &jpeg, &mut rec).unwrap();
        assert!(day.join("a.jpg").is_file());
        // Retention took the emptied day, camera and scene folders before a write: made again.
        std::fs::remove_dir_all(drive.join("dataset/ir")).unwrap();
        write_in_day(&day, &day.join("a.jpg"), b"img").unwrap();
        assert!(day.join("a.jpg").is_file());
        // The dataset folder went between the day folder and the image: the retry makes the levels
        // below it only.
        std::fs::remove_dir_all(drive.join("dataset")).unwrap();
        assert!(write_in_day(&day, &day.join("a.jpg"), b"img").is_err());
        assert!(!drive.join("dataset").exists());
        // Gone again between two writes.
        std::fs::remove_dir_all(&drive).unwrap();
        assert!(write_frame(&day, "b", &jpeg, &mut rec).is_err());
        assert!(!drive.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frame_stems_are_the_written_ones() {
        let zone = crate::clock::Zone::Utc;
        let t = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_790_000_000);
        let collector = format!("{}_{}", zone.frame_stamp(t), safe_id("req-1"));
        assert!(is_frame_stem(&collector), "{collector}");
        assert!(is_frame_stem("20261116T140211583-0800_abc"));
        assert!(is_frame_stem("20261022T120000000Z_imp-ab12-00001"));
        for no in [
            "",
            "notes",
            "a.labels",
            "20261022T120000000Z_a.b",
            "2026-10-22",
        ] {
            assert!(!is_frame_stem(no), "{no}");
        }
    }
}
