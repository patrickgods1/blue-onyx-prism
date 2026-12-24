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
//! writing, [`read_lines`] costs a damaged line only that line, and counts it, and the rewrites
//! ([`rewrite_index`], [`compact_review`]) keep every line they cannot read as it is.
//!
//! A frame (image, sidecar, index line, all or nothing) is written by [`write_frame`], the one
//! writer the collector and the import share. Every writer of a day's `index.jsonl` (the frame
//! writer's [`append_index`], retention's [`rewrite_index`] and its removal of emptied folders)
//! holds the dataset's cross-process [`INDEX_LOCK_FILE`]; the frame files themselves go in through
//! [`write_in_day`], which survives retention removing a just-created, still empty day folder.

use super::record::{Bucket, IndexLine, Record};
use crate::fsx::{FileLock, Pauses, take_lock};
use crate::sync::LockExt as _;
use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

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
    /// is an empty dataset). Lines that do not parse, or name no place a frame can be in (a damaged
    /// camera or scene), are skipped and counted ([`Self::damaged_lines`]); the newest frames listed
    /// must still have their image.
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
                if parse_rel(&line.rel(&date)).is_some() {
                    s.add(&line, &date);
                } else {
                    s.damaged_lines += 1;
                }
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

/// The frame stem the index line `line` names: its `id`, read alone, so a line of a newer version
/// names its frame too. None when it names none: no JSON, no `id`, or one that is no stem (a
/// damaged byte).
pub(crate) fn line_frame(line: &[u8]) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct Named {
        id: String,
    }
    // Decoded as [`read_lines`] does, so both take the same lines for damaged.
    let named: Named = serde_json::from_str(&String::from_utf8_lossy(line)).ok()?;
    stem_ok(&named.id).then_some(named.id)
}

/// The frame stems the index of `day` names ([`line_frame`]), none when it has no index. Err: it
/// could not be read, so nothing is known of its frames.
pub(crate) fn index_stems(day: &Path) -> std::io::Result<HashSet<String>> {
    match std::fs::read(day.join(INDEX_FILE)) {
        Ok(bytes) => Ok(bytes
            .split(|b| *b == b'\n')
            .filter_map(line_frame)
            .collect()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(HashSet::new()),
        Err(e) => Err(e),
    }
}

/// Whether the dataset's file `path` is gone: nothing is there, not even a dangling link, while
/// `folder`, which it is in at some depth, can be looked at. "Not found" alone does not say so:
/// Windows answers that for every file of a share or drive that is itself gone. Any other error (a
/// share that timed out, a folder without rights) never does.
///
/// `folder` is the day folder where that must be there. A frame of the review queue may have lost
/// its day folder too, so there it is the dataset folder.
pub(crate) fn file_gone(path: &Path, folder: &Path) -> bool {
    // Asked again once the folder answered: a share that came back in between would vouch for a "not
    // found" from while it was away.
    let nothing = || super::config::nothing_at(path);
    nothing() && folder.is_dir() && nothing()
}

/// Whether `day` holds an image, whoever put it there; yes when its listing fails.
fn holds_an_image(day: &Path) -> bool {
    let image = |name: &str| name.ends_with(".jpg") && !is_os_metadata(name);
    std::fs::read_dir(day).map_or(true, |mut entries| {
        entries.any(|e| e.map_or(true, |e| image(&e.file_name().to_string_lossy())))
    })
}

/// Take the lines of frames whose image is gone ([`file_gone`]) out of `day`'s index (after
/// retention), atomically, under [`INDEX_LOCK_FILE`] ([`lock_index`]: an error when another holds
/// it too long). Returns how many of the lines left name a frame.
///
/// Every other line is kept byte for byte: fields this build does not know, a newer version's line,
/// and a damaged one, also one cut off by a crash. Once the next append has ended it with a newline,
/// nothing tells that one from other damage, and it is the only trace of a frame without a line.
///
/// Lines that name no frame ([`line_frame`]) may be about any image of the folder, so they stay
/// while it holds one. An index whose lines name no frame, in a folder without an image, is
/// deleted, as is one with no line at all: the emptied day folder can then go.
pub fn rewrite_index(day: &Path) -> Result<usize> {
    let lock = lock_index(day)?;
    rewrite_index_locked(day, &lock)
}

/// [`rewrite_index`] under the caller's [`lock_index`] of the same dataset (retention holds it
/// on through the removal of emptied folders).
pub fn rewrite_index_locked(day: &Path, _lock: &IndexLock) -> Result<usize> {
    let path = day.join(INDEX_FILE);
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        // Nothing to take out, and nothing to delete: a share that is back by now has its index.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            super::labels::index::day_written(day);
            return Ok(0);
        }
        // Rewriting from an index that could not be read would drop every frame's line.
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let mut text: Vec<u8> = Vec::with_capacity(bytes.len());
    let (mut named, mut gone) = (0, 0);
    for line in bytes.split(|b| *b == b'\n') {
        if line.trim_ascii().is_empty() {
            continue;
        }
        if let Some(stem) = line_frame(line) {
            if file_gone(&day.join(format!("{stem}.jpg")), day) {
                gone += 1;
                continue;
            }
            named += 1;
        }
        text.extend_from_slice(line);
        text.push(b'\n');
    }
    if text.is_empty() || (named == 0 && !holds_an_image(day)) {
        match std::fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("removing {}", path.display())),
        }
    } else if gone > 0 {
        write_atomic(&path, &text)?;
    } else {
        return Ok(named);
    }
    super::labels::index::day_written(day);
    Ok(named)
}

/// Write `bytes` to `path` through a temporary file in the same folder and a rename, so a
/// reader never sees a half-written file ([`crate::fsx::write_atomic`]: `.<name>.<uuid>.tmp`,
/// synced, the target's permissions kept). The folder must exist.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    crate::fsx::write_atomic_with(path, bytes, &write_options(path)).map_err(std::io::Error::from)
}

/// The options of [`write_atomic`]: a file of a day folder counts its waits in vain with its whole
/// dataset, since a job goes through the days in any order.
fn write_options(path: &Path) -> crate::fsx::Options<'_> {
    crate::fsx::Options {
        place: path.parent().map(index_root),
        ..crate::fsx::Options::default()
    }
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
/// Longest wait of an append for the queue lock. Writers hold it for milliseconds, on Windows up to
/// a second (a rewrite retries while another program holds the file); running out means a stopped
/// process, and the append goes on (queueing wins over waiting).
const QUEUE_LOCK_WAIT: Duration = Duration::from_secs(10);
/// Longest wait of a compaction for the queue lock: it is a chore, tried again at the next sweep.
const COMPACT_LOCK_WAIT: Duration = Duration::from_secs(2);

/// What [`folder_lock`] holds, released on drop.
#[derive(Debug)]
struct FolderLock {
    /// Before `_process`: the lock file goes first.
    file: FileLock,
    _process: std::sync::MutexGuard<'static, ()>,
}

/// The lock file `path` ([`take_lock`]) for the holder of `process`, this process's mutex of its
/// writers. A held lock is waited for at most `wait`, polling every 2 ms, and while `keep_waiting`
/// says yes. The caller decides what a lock it did not get means.
fn folder_lock(
    path: &Path,
    process: std::sync::MutexGuard<'static, ()>,
    wait: Duration,
    keep_waiting: impl FnMut() -> bool,
) -> FolderLock {
    let pauses = Pauses::fixed(Duration::from_millis(2));
    let file = take_lock(path, wait, pauses, keep_waiting);
    match &file {
        FileLock::Held(_) => {}
        FileLock::Busy => tracing::debug!("{}: still locked after {wait:?}", path.display()),
        FileLock::Broken(why) => tracing::debug!("{} {why}", path.display()),
    }
    FolderLock {
        file,
        _process: process,
    }
}

/// The queue lock of the dataset `dir`: this process's mutex, then [`QUEUE_LOCK_FILE`], waiting at
/// most `wait` for it.
fn queue_lock(dir: &Path, wait: Duration) -> FolderLock {
    let process = REVIEW_LOCK.lock_recover();
    folder_lock(&dir.join(QUEUE_LOCK_FILE), process, wait, || true)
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
/// (milliseconds, on Windows up to a second: a rewrite retries while another program holds the
/// file); running out means a stopped process. An append then goes on without it (saving a frame
/// wins over waiting), a rewrite is left for the next retention pass.
pub const INDEX_LOCK_WAIT: Duration = Duration::from_secs(10);
/// The wait for a lock that outlasted an append's [`INDEX_LOCK_WAIT`], until it is next taken:
/// everyone still respects it the moment it frees, and the collector's queue does not fill up
/// behind an append or a retention pass.
const INDEX_HELD_WAIT: Duration = Duration::from_secs(1);

/// Index locks that outlasted an append's wait, until they are next taken: see [`INDEX_HELD_WAIT`].
static INDEX_LONG_HELD: std::sync::Mutex<BTreeSet<PathBuf>> =
    std::sync::Mutex::new(BTreeSet::new());

#[cfg(test)]
thread_local! {
    /// [`INDEX_LOCK_WAIT`] on this thread (tests of a lock that stays held: the wait holds up every
    /// index writer of the process).
    static INDEX_WAIT: std::cell::Cell<Duration> = const { std::cell::Cell::new(INDEX_LOCK_WAIT) };
}

/// Wait only this long for a held index lock on this thread. Tests only.
#[cfg(test)]
pub(crate) fn wait_for_index(wait: Duration) {
    INDEX_WAIT.with(|w| w.set(wait));
}

/// The wait for the index lock `path`: [`INDEX_LOCK_WAIT`] (or what a test asked for), or
/// [`INDEX_HELD_WAIT`] while it is in [`INDEX_LONG_HELD`].
fn index_wait(path: &Path) -> Duration {
    if INDEX_LONG_HELD.lock_recover().contains(path) {
        return INDEX_HELD_WAIT;
    }
    #[cfg(test)]
    return INDEX_WAIT.with(std::cell::Cell::get);
    #[cfg(not(test))]
    INDEX_LOCK_WAIT
}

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

/// Why [`lock_index`] gave no lock: the index is left as it is.
#[derive(Debug, thiserror::Error)]
pub enum NoIndexLock {
    #[error(
        "{} is held by another process (an import writing frames?) or the service is stopping; the \
         index of {} is left as it is and the next retention pass tries again",
        lock.display(),
        day.display()
    )]
    Held { lock: PathBuf, day: PathBuf },
    #[error(
        "the dataset folder of {} is not there; the index is left as it is",
        day.display()
    )]
    Away { day: PathBuf },
}

/// The index lock of the dataset holding the day folder `day`, for a writer that must not go on
/// while another holds it ([`rewrite_index`], and retention around its folder removal). Waits at
/// most [`INDEX_LOCK_WAIT`] ([`INDEX_HELD_WAIT`] once an append waited that long in vain; this one
/// leaves no such mark), and stops waiting when the collector thread running it is asked to
/// stop ([`super::stop_requested`]); either is an error (try again later), as is a dataset folder that
/// is not there. Where a lock cannot work at all (some network shares) it goes on under this
/// process's own lock.
pub fn lock_index(day: &Path) -> Result<IndexLock, NoIndexLock> {
    let path = index_root(day).join(INDEX_LOCK_FILE);
    let process = INDEX_LOCK.lock_recover();
    let held = folder_lock(&path, process, index_wait(&path), || {
        !super::stop_requested()
    });
    let day = day.to_path_buf();
    match &held.file {
        FileLock::Held(_) => {
            INDEX_LONG_HELD.lock_recover().remove(&path);
        }
        FileLock::Busy => return Err(NoIndexLock::Held { lock: path, day }),
        FileLock::Broken(why) if why.no_folder() => return Err(NoIndexLock::Away { day }),
        FileLock::Broken(_) => {}
    }
    Ok(IndexLock { _held: held })
}

/// Append `line` to the index of the day folder `day` under [`INDEX_LOCK_FILE`] (the one way a
/// frame is listed: the collector and the import call it after the frame's image and sidecar
/// are in). A lock that cannot work does not stop the append, nor does one still held after
/// [`INDEX_LOCK_WAIT`]: that is warned about once, and until the lock is taken again each append
/// waits only [`INDEX_HELD_WAIT`].
pub fn append_index(day: &Path, line: &IndexLine) -> std::io::Result<()> {
    let text = serde_json::to_string(line).map_err(std::io::Error::other)?;
    let path = index_root(day).join(INDEX_LOCK_FILE);
    let process = INDEX_LOCK.lock_recover();
    let long_held = || INDEX_LONG_HELD.lock_recover();
    let wait = index_wait(&path);
    let held = folder_lock(&path, process, wait, || true);
    match &held.file {
        FileLock::Held(_) => {
            long_held().remove(&path);
        }
        FileLock::Busy => {
            if long_held().insert(path.clone()) {
                tracing::warn!(
                    "{} stayed held for {wait:?}, so frames are listed without it until it is \
                     free: another process may have stopped while writing. If it is running, a \
                     frame's index line could be lost (`blue-onyx-prism repair-index` writes it \
                     again)",
                    path.display()
                );
            }
        }
        FileLock::Broken(_) => tracing::debug!(
            "{}: appending without the folder lock (it could not be had)",
            path.display()
        ),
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
    let lock = queue_lock(dir, COMPACT_LOCK_WAIT);
    if !matches!(lock.file, FileLock::Held(_)) {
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
/// them ([`Summary::scan`] counts those too).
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
