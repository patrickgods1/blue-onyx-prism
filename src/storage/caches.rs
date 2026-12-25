//! The model caches under `cache_dir`: OpenVINO's compiled blobs (`openvino-<device>-<prec>/`),
//! ONNX Runtime's CoreML models and graph rewrites (`coreml/`) and TensorRT engines (`tensorrt/`).
//! Everything here is rebuilt by the next load (slower once), so the sweep may delete it.
//!
//! - [`touch`]: a backend loading from a cache folder records the use in `<folder>/.last-used`
//!   (unix seconds), written at most once a day per folder, and the folder counts as in use by this
//!   process until it exits ([`in_use`]).
//! - [`sweep_unused`]: a folder not used for [`UNUSED_DAYS`] goes. A folder with no marker yet
//!   (made before markers existed) gets one, starting its clock: nothing is deleted on a guess.
//! - Per-model subfolders ([`model_cache_dir`]): OpenVINO and TensorRT compile each model into
//!   `openvino-<device>-<prec>/<stem>-<key16>/` and `tensorrt/<stem>-<key16>/`, with a
//!   [`MODEL_FILE`] naming the model's canonical path (as ONNX Runtime does in its CoreML
//!   folders). `key16` ([`model_key`]) is the first 16 hex digits of SHA-256 over the canonical
//!   path, the file size and its modification time in nanoseconds: cheap, and new on every
//!   re-export or retrain at the same path, so a TensorRT engine (keyed by ONNX Runtime on the
//!   file name and graph names, not the weights) of an earlier file is never reused. Each
//!   subfolder has its own `.last-used`; the folder above keeps its marker too.
//! - [`sweep_compiled`]: in every `openvino-*` folder and `tensorrt/`, even while the folder is in
//!   use, removes a subfolder whose model file is gone, whose model file changed since (its key is
//!   not the file's key now), or that was not used for [`UNUSED_DAYS`] by its own marker. Never one
//!   this process compiled into ([`in_use`]: Windows keeps OpenVINO's blob mapped), never one
//!   without a [`MODEL_FILE`] (no guess) except an empty one a crash left (an hour old), and a
//!   model file that is not configured but still on disk (a benchmark candidate, a run's model)
//!   is not gone. Compiled files these folders held directly before the subfolders (OpenVINO
//!   `<digits>.blob` / `.cl_cache`, TensorRT `TensorrtExecutionProvider_*.engine` / `.profile` /
//!   `.timing`) are removed by exact name once a day old (nothing writes there any more; the age
//!   spares an older binary still running). [`compiled_entries`] reports the same per subfolder.
//! - [`sweep_coreml`]: entries of `coreml/` whose model is gone: a rewrite
//!   `<stem>-<sha16>-v<N>.onnx` of an older rewriter or of no model file there is now, and
//!   ONNX Runtime's compiled model folders whose `model.txt` names a file that no longer exists or
//!   that a newer folder of the same file replaced (a re-export gets a new `COREML_CACHE_KEY`).

use super::Removed;
use crate::sync::LockExt;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The last-use marker of a cache folder.
pub const LAST_USED_FILE: &str = ".last-used";
/// A cache folder unused this long is deleted.
pub const UNUSED_DAYS: u64 = 60;
const DAY: Duration = Duration::from_secs(24 * 60 * 60);
/// A `.tmp` file of an interrupted rewrite older than this is a leftover (also an empty
/// per-model subfolder and its `model.txt` temporary file).
const TMP_AGE: Duration = Duration::from_secs(60 * 60);
/// A compiled file of the flat layout (before per-model subfolders) untouched this long goes: an
/// older binary still running may write one for a while.
const LEGACY_AGE: Duration = DAY;
/// The file in a per-model cache subfolder naming the model file it was compiled from (the name
/// ONNX Runtime's CoreML cache uses).
pub const MODEL_FILE: &str = "model.txt";
/// The longest model-name part of a per-model subfolder name (the key follows it).
const MAX_STEM: usize = 40;

/// Cache folders this process loaded from, with when their marker was last written or found fresh.
static TOUCHED: Mutex<BTreeMap<PathBuf, SystemTime>> = Mutex::new(BTreeMap::new());

/// The key of `dir` in [`TOUCHED`]: canonical when it exists, so `cache/x` and `./cache/x` agree.
fn key(dir: &Path) -> PathBuf {
    dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf())
}

/// Record that a backend loads from the cache folder `dir` now. Cheap: at most one marker write a
/// day per folder, nothing else on disk; a failed write is logged at debug and changes nothing.
pub fn touch(dir: &Path) {
    let now = SystemTime::now();
    let k = key(dir);
    let mut touched = TOUCHED.lock_recover();
    if touched.get(&k).is_some_and(|at| age(now, *at) < DAY) {
        return;
    }
    let at = match last_used(dir).filter(|at| age(now, *at) < DAY) {
        Some(fresh) => fresh,
        None => {
            if let Err(e) = write_marker(dir, now) {
                tracing::debug!("cache {}: recording its use: {e}", dir.display());
            }
            now
        }
    };
    touched.insert(k, at);
}

/// Whether this process loaded from `dir` (see [`touch`]).
pub fn in_use(dir: &Path) -> bool {
    TOUCHED.lock_recover().contains_key(&key(dir))
}

fn write_marker(dir: &Path, at: SystemTime) -> std::io::Result<()> {
    let secs = at.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    std::fs::write(dir.join(LAST_USED_FILE), format!("{secs}\n"))
}

/// When `dir` was last used: its marker's time, else the marker file's modification time; None
/// without a marker.
pub fn last_used(dir: &Path) -> Option<SystemTime> {
    let path = dir.join(LAST_USED_FILE);
    let text = std::fs::read_to_string(&path).ok()?;
    match text.trim().parse::<u64>() {
        Ok(secs) => UNIX_EPOCH.checked_add(Duration::from_secs(secs)),
        Err(_) => std::fs::metadata(&path).and_then(|m| m.modified()).ok(),
    }
}

/// `now - at`, zero when `at` is in the future (a clock change).
fn age(now: SystemTime, at: SystemTime) -> Duration {
    now.duration_since(at).unwrap_or_default()
}

/// Whether `name` is a cache folder this program makes (anything else under `cache_dir` is left
/// alone: the setting may name a folder that holds other files).
pub fn is_cache_name(name: &str) -> bool {
    name == "coreml" || name == "tensorrt" || name.starts_with("openvino-")
}

/// The cache folders under `root`, by name.
pub fn cache_dirs(root: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter(|e| e.file_name().to_str().is_some_and(is_cache_name))
        .map(|e| e.path())
        .collect();
    out.sort();
    out
}

/// Whether a folder last used at `last` (None: no marker) is unused at `now`.
pub fn is_unused(last: Option<SystemTime>, now: SystemTime) -> bool {
    last.is_some_and(|at| age(now, at) >= DAY * u32::try_from(UNUSED_DAYS).unwrap_or(60))
}

/// Delete the cache folders under `root` not used for [`UNUSED_DAYS`]. A folder this process uses
/// has its marker refreshed instead; one with no marker gets one.
pub fn sweep_unused(root: &Path, now: SystemTime, out: &mut Vec<Removed>) {
    for dir in cache_dirs(root) {
        if in_use(&dir) {
            touch(&dir);
            continue;
        }
        let last = last_used(&dir);
        if last.is_none() {
            if let Err(e) = write_marker(&dir, now) {
                tracing::debug!("cache {}: starting its clock: {e}", dir.display());
            }
            continue;
        }
        if is_unused(last, now) {
            let days = last.map_or(0, |at| age(now, at).as_secs() / DAY.as_secs());
            super::remove_counted(&dir, &format!("cache not used for {days} days"), out);
        }
    }
}

/// A rewrite file name `<stem>-<sha16>-v<N>.onnx`: (stem, sha16, N).
pub fn parse_rewrite_name(name: &str) -> Option<(&str, &str, u32)> {
    let base = name.strip_suffix(".onnx")?;
    let (rest, ver) = base.rsplit_once("-v")?;
    let ver: u32 = ver.parse().ok()?;
    let (stem, sha) = rest.rsplit_once('-')?;
    let hex = sha.len() == 16 && sha.bytes().all(|b| b.is_ascii_hexdigit());
    (hex && !stem.is_empty()).then_some((stem, sha, ver))
}

/// Why the rewrite `name` is an orphan, or None to keep it. `sources` are the model files there
/// are now; `sha16` gives the first 16 hex digits of a file's SHA-256 (None: unreadable, then the
/// rewrite is kept).
pub fn rewrite_orphan(
    name: &str,
    sources: &[PathBuf],
    version: u32,
    sha16: &mut dyn FnMut(&Path) -> Option<String>,
) -> Option<String> {
    let (stem, sha, ver) = parse_rewrite_name(name)?;
    if ver != version {
        return Some(format!(
            "CoreML rewrite of an older rewriter (v{ver}, now v{version})"
        ));
    }
    let same_stem: Vec<&PathBuf> = sources
        .iter()
        .filter(|p| p.file_stem().and_then(|s| s.to_str()) == Some(stem))
        .collect();
    if same_stem.is_empty() {
        return Some(format!("CoreML rewrite of {stem}.onnx, which is gone"));
    }
    let mut unreadable = false;
    for p in same_stem {
        match sha16(p) {
            Some(h) if h.eq_ignore_ascii_case(sha) => return None,
            Some(_) => {}
            None => unreadable = true,
        }
    }
    (!unreadable).then(|| format!("CoreML rewrite of an earlier {stem}.onnx (the file changed)"))
}

/// An ONNX Runtime CoreML cache folder: its `model.txt` names the model it was compiled from.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledEntry {
    pub dir: PathBuf,
    pub model: PathBuf,
    pub modified: SystemTime,
}

/// Which compiled entries to delete, with why: those whose model file is gone (`exists`), and of
/// several for one file all but the newest. `kind` names them in the reason ("CoreML").
pub fn compiled_orphans(
    entries: &[CompiledEntry],
    exists: &dyn Fn(&Path) -> bool,
    kind: &str,
) -> Vec<(PathBuf, String)> {
    let mut out = Vec::new();
    let mut by_model: BTreeMap<&Path, Vec<&CompiledEntry>> = BTreeMap::new();
    for e in entries {
        if exists(&e.model) {
            by_model.entry(&e.model).or_default().push(e);
        } else {
            out.push((
                e.dir.clone(),
                format!(
                    "compiled {kind} model of {}, which is gone",
                    e.model.display()
                ),
            ));
        }
    }
    for (model, mut list) in by_model {
        list.sort_by(|a, b| b.modified.cmp(&a.modified).then_with(|| a.dir.cmp(&b.dir)));
        for old in list.iter().skip(1) {
            out.push((
                old.dir.clone(),
                format!(
                    "compiled {kind} model of an earlier {} (a newer one replaced it)",
                    model.display()
                ),
            ));
        }
    }
    out
}

/// The first 16 hex digits of `path`'s SHA-256, None when it cannot be read or is larger than the
/// rewriter reads.
fn file_sha16(path: &Path) -> Option<String> {
    use sha2::Digest;
    use std::io::Read;
    let f = std::fs::File::open(path).ok()?;
    if f.metadata().ok()?.len() > crate::backend::onnx_rewrite::MAX_REWRITE_BYTES {
        return None;
    }
    let mut r = std::io::BufReader::new(f);
    let mut h = sha2::Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = r.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        h.update(buf.get(..n)?);
    }
    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    hex.get(..16).map(str::to_string)
}

/// Delete the orphans of the `coreml` cache folder `dir` (see the module docs). `sources` are the
/// model files there are now (the models folder and the config's model paths).
pub fn sweep_coreml(dir: &Path, sources: &[PathBuf], now: SystemTime, out: &mut Vec<Removed>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut hashes: BTreeMap<PathBuf, Option<String>> = BTreeMap::new();
    let mut sha16 = |p: &Path| {
        hashes
            .entry(p.to_path_buf())
            .or_insert_with(|| file_sha16(p))
            .clone()
    };
    let mut compiled = Vec::new();
    let mut rewrites_removed = BTreeSet::new();
    for e in rd.flatten() {
        let path = e.path();
        let Some(name) = e.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let Ok(md) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if md.is_file() {
            if name.starts_with('.') && name.contains(".tmp-") {
                if md.modified().is_ok_and(|m| age(now, m) >= TMP_AGE) {
                    super::remove_counted(&path, "unfinished CoreML rewrite", out);
                }
                continue;
            }
            let version = crate::backend::onnx_rewrite::REWRITER_VERSION;
            if let Some(why) = rewrite_orphan(&name, sources, version, &mut sha16) {
                super::remove_counted(&path, &why, out);
                rewrites_removed.insert(path);
            }
        } else if md.is_dir()
            && let Ok(text) = std::fs::read_to_string(path.join("model.txt"))
        {
            let model = PathBuf::from(text.lines().next().unwrap_or_default().trim());
            if model.is_absolute() {
                compiled.push(CompiledEntry {
                    dir: path,
                    model,
                    modified: md.modified().unwrap_or(UNIX_EPOCH),
                });
            }
        }
    }
    // A compiled model of a rewrite deleted just now goes with it.
    let exists = |p: &Path| !rewrites_removed.contains(p) && std::fs::symlink_metadata(p).is_ok();
    for (path, why) in compiled_orphans(&compiled, &exists, "CoreML") {
        super::remove_counted(&path, &why, out);
    }
}

/// What a cache folder holds, for the Storage card.
#[derive(Debug, Clone, serde::Serialize)]
pub struct CacheInfo {
    pub name: String,
    pub path: PathBuf,
    pub bytes: u64,
    /// Unix seconds of the last use, when recorded.
    pub last_used: Option<u64>,
    /// Loaded from by this process.
    pub in_use: bool,
}

/// The cache folders under `root` with their sizes.
pub fn infos(root: &Path) -> Vec<CacheInfo> {
    cache_dirs(root)
        .into_iter()
        .map(|dir| CacheInfo {
            name: dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            bytes: crate::training::retry::disk_use(&dir),
            last_used: last_used(&dir)
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs()),
            in_use: in_use(&dir),
            path: dir,
        })
        .collect()
}

/// One compiled model's entry in a per-model cache subfolder (OpenVINO `openvino-<dev>-<prec>/`,
/// TensorRT `tensorrt/`; also ONNX Runtime's CoreML folders in `coreml/`): the Storage card
/// lists them under their folder, report-only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledUse {
    /// The entry (a subfolder of the cache folder).
    pub path: PathBuf,
    /// The model file it was compiled from, when recorded.
    pub model: Option<PathBuf>,
    pub bytes: u64,
    /// The model file is gone or a newer entry of the same file replaced it (the sweep removes it).
    pub superseded: bool,
}

// ---- per-model subfolders ---------------------------------------------------------------------

/// The key of a model file: the first 16 hex digits of SHA-256 over its canonical path, its size
/// and its modification time (nanoseconds since 1970; 0 before). Pure. A re-export or retrain at
/// the same path changes the time (and mostly the size), so it gets a new key.
pub fn model_key(canonical: &Path, size: u64, modified: SystemTime) -> String {
    use sha2::Digest;
    let nanos = modified
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut h = sha2::Sha256::new();
    h.update(canonical.as_os_str().as_encoded_bytes());
    h.update([0u8]);
    h.update(size.to_le_bytes());
    h.update(nanos.to_le_bytes());
    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    hex.get(..16).map(str::to_string).unwrap_or(hex)
}

/// The per-model subfolder name `<stem>-<key>` for `model` (pure): the file stem with every
/// character but ASCII letters, digits, `-` and `_` replaced by `_` (no dot, so no Windows
/// device name such as `CON.x`), cut to [`MAX_STEM`]; `model` when nothing is left.
pub fn model_dir_name(model: &Path, key: &str) -> String {
    let stem: String = model
        .file_stem()
        .map(|s| s.to_string_lossy())
        .unwrap_or_default()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(MAX_STEM)
        .collect();
    let stem = if stem.is_empty() {
        "model".into()
    } else {
        stem
    };
    format!("{stem}-{key}")
}

/// A per-model subfolder name `<stem>-<key16>` (16 lowercase hex digits): (stem, key).
pub fn parse_model_dir_name(name: &str) -> Option<(&str, &str)> {
    let (stem, key) = name.rsplit_once('-')?;
    let hex = key.len() == 16
        && key
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    (hex && !stem.is_empty()).then_some((stem, key))
}

/// The model file at `model` as it is now: its canonical path and [`model_key`]. None when it
/// cannot be read or its path is not valid UTF-8 (the caches take UTF-8 paths only).
pub fn model_identity(model: &Path) -> Option<(PathBuf, String)> {
    let canonical = model.canonicalize().ok()?;
    canonical.to_str()?;
    let md = std::fs::metadata(&canonical).ok()?;
    if !md.is_file() {
        return None;
    }
    let key = model_key(&canonical, md.len(), md.modified().ok()?);
    Some((canonical, key))
}

/// The per-model subfolder of the cache folder `folder` for the model file `model`
/// (`<folder>/<stem>-<key16>`, see the module docs): created, its [`MODEL_FILE`] written when it
/// does not already name the model (atomically), and both it and `folder` recorded as used
/// ([`touch`]). An error when the model cannot be read or the folder written: the caller then
/// compiles without a cache.
pub fn model_cache_dir(folder: &Path, model: &Path) -> std::io::Result<PathBuf> {
    let (canonical, key) = model_identity(model).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "model file {} cannot be read or its path is not UTF-8",
                model.display()
            ),
        )
    })?;
    let sub = folder.join(model_dir_name(model, &key));
    std::fs::create_dir_all(&sub)?;
    let text = format!("{}\n", canonical.display());
    let record = sub.join(MODEL_FILE);
    if std::fs::read_to_string(&record).ok().as_deref() != Some(text.as_str()) {
        crate::fsx::write_atomic(&record, text.as_bytes())?;
    }
    touch(&sub);
    touch(folder);
    Ok(sub)
}

/// Whether the cache folder named `name` holds per-model subfolders keyed by [`model_key`].
fn is_keyed_folder(name: &str) -> bool {
    name == "tensorrt" || name.starts_with("openvino-")
}

/// Whether `file` is a compiled file the cache folder named `folder` held directly before the
/// per-model subfolders (exact shapes only): OpenVINO `<digits>.blob` / `<digits>.cl_cache`,
/// ONNX Runtime TensorRT `TensorrtExecutionProvider_*.engine` / `.profile` / `.timing`.
pub fn is_flat_compiled(folder: &str, file: &str) -> bool {
    if folder.starts_with("openvino-") {
        let digits = |h: &str| !h.is_empty() && h.bytes().all(|b| b.is_ascii_digit());
        file.strip_suffix(".blob").is_some_and(digits)
            || file.strip_suffix(".cl_cache").is_some_and(digits)
    } else if folder == "tensorrt" {
        file.strip_prefix("TensorrtExecutionProvider_")
            .is_some_and(|rest| {
                [".engine", ".profile", ".timing"]
                    .iter()
                    .any(|ext| rest.len() > ext.len() && rest.ends_with(ext))
            })
    } else {
        false
    }
}

/// What the sweep does with one entry of a cache folder.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Fate {
    Keep,
    /// Its model file is gone or changed: provably never read again.
    Superseded(String),
    /// Unused for [`UNUSED_DAYS`].
    Expired(String),
    /// A crash leftover or a flat-layout file.
    Leftover(String),
}

/// One entry of a cache folder, judged.
#[derive(Debug, Clone)]
struct Judged {
    path: PathBuf,
    /// A subfolder (else a file).
    dir: bool,
    model: Option<PathBuf>,
    /// The subfolder has a [`MODEL_FILE`] but no `.last-used` yet.
    unmarked: bool,
    fate: Fate,
}

/// The model a compiled subfolder names in its [`MODEL_FILE`] (first line, absolute only).
fn recorded_model(dir: &Path) -> Option<PathBuf> {
    let text = std::fs::read_to_string(dir.join(MODEL_FILE)).ok()?;
    let model = PathBuf::from(text.lines().next().unwrap_or_default().trim());
    model.is_absolute().then_some(model)
}

/// Whether the subfolder `dir` holds nothing but [`crate::fsx`] temporary files (a crash between
/// creating it and writing its [`MODEL_FILE`]).
fn holds_nothing(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|rd| {
        rd.flatten().all(|e| {
            e.file_type().is_ok_and(|t| t.is_file())
                && e.file_name().to_str().is_some_and(crate::fsx::is_temp_name)
        })
    })
}

/// Judge every entry of the cache folder `folder` at `now` (see the module docs). Reads only.
fn judge(folder: &Path, now: SystemTime) -> Vec<Judged> {
    let name = folder
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_string();
    let keyed = is_keyed_folder(&name);
    let Ok(rd) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for e in rd.flatten() {
        let path = e.path();
        let Some(entry) = e.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let Ok(md) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        let modified = md.modified().unwrap_or(now);
        if md.is_file() {
            if keyed && is_flat_compiled(&name, &entry) && age(now, modified) >= LEGACY_AGE {
                out.push(Judged {
                    path,
                    dir: false,
                    model: None,
                    unmarked: false,
                    fate: Fate::Leftover(
                        "compiled model of the flat cache layout (models now compile into \
                         per-model folders)"
                            .into(),
                    ),
                });
            }
            continue;
        }
        if !md.is_dir() {
            continue;
        }
        let model = recorded_model(&path);
        let mut judged = Judged {
            path,
            dir: true,
            model: model.clone(),
            unmarked: false,
            fate: Fate::Keep,
        };
        match model {
            None => {
                if keyed && age(now, modified) >= TMP_AGE && holds_nothing(&judged.path) {
                    judged.fate =
                        Fate::Leftover("empty per-model cache folder a crash left".into());
                }
            }
            Some(model) if keyed => {
                let last = last_used(&judged.path);
                judged.unmarked = last.is_none();
                if std::fs::symlink_metadata(&model).is_err() {
                    judged.fate = Fate::Superseded(format!(
                        "compiled model of {}, which is gone",
                        model.display()
                    ));
                } else if let Some((_, key)) = parse_model_dir_name(&entry)
                    && let Some((_, now_key)) = model_identity(&model)
                    && now_key != key
                {
                    judged.fate = Fate::Superseded(format!(
                        "compiled model of an earlier {} (the file changed since)",
                        model.display()
                    ));
                } else if is_unused(last, now) && age(now, modified) >= DAY {
                    let days = last.map_or(0, |at| age(now, at).as_secs() / DAY.as_secs());
                    judged.fate = Fate::Expired(format!(
                        "compiled model of {} not used for {days} days",
                        model.display()
                    ));
                }
            }
            // ONNX Runtime's CoreML folders: `compiled_orphans` below.
            Some(_) => {}
        }
        out.push(judged);
    }
    if !keyed {
        let entries: Vec<CompiledEntry> = out
            .iter()
            .filter_map(|j| {
                let model = j.model.clone()?;
                let modified = std::fs::symlink_metadata(&j.path)
                    .and_then(|m| m.modified())
                    .unwrap_or(UNIX_EPOCH);
                Some(CompiledEntry {
                    dir: j.path.clone(),
                    model,
                    modified,
                })
            })
            .collect();
        let exists = |p: &Path| std::fs::symlink_metadata(p).is_ok();
        for (path, why) in compiled_orphans(&entries, &exists, "CoreML") {
            if let Some(j) = out.iter_mut().find(|j| j.path == path) {
                j.fate = Fate::Superseded(why);
            }
        }
    }
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

/// The per-model entries of the cache folder `dir` (OpenVINO `openvino-*`, `tensorrt`, or
/// `coreml`'s compiled folders), by path, with their size and whether the sweep removes them as
/// superseded (model file gone or changed; in `coreml/`, gone or replaced by a newer folder).
/// Empty for a folder without subfolders. Reads only.
pub fn compiled_entries(dir: &Path) -> Vec<CompiledUse> {
    judge(dir, SystemTime::now())
        .into_iter()
        .filter(|j| j.dir)
        .map(|j| CompiledUse {
            bytes: crate::training::retry::disk_use(&j.path),
            superseded: matches!(j.fate, Fate::Superseded(_)),
            model: j.model,
            path: j.path,
        })
        .collect()
}

/// Remove what is provably superseded or unused in the OpenVINO and TensorRT cache folders under
/// `root`, even while a folder is in use (see the module docs): per-model subfolders whose model
/// file is gone or changed, or unused for [`UNUSED_DAYS`] by their own marker; empty ones a crash
/// left; flat-layout compiled files a day old. A subfolder this process compiled into is never
/// removed (its marker is refreshed instead); one with a [`MODEL_FILE`] but no marker gets one.
///
/// `sources` (the configured model files) is not needed: a model file that exists is never
/// "gone", configured or not (benchmark candidates and run models compile too).
pub fn sweep_compiled(root: &Path, sources: &[PathBuf], now: SystemTime, out: &mut Vec<Removed>) {
    let _ = sources;
    for folder in cache_dirs(root) {
        let keyed = folder
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(is_keyed_folder);
        if !keyed {
            continue;
        }
        for j in judge(&folder, now) {
            if j.dir && in_use(&j.path) {
                touch(&j.path);
                continue;
            }
            match &j.fate {
                Fate::Keep => {
                    if j.unmarked
                        && let Err(e) = write_marker(&j.path, now)
                    {
                        tracing::debug!("cache {}: starting its clock: {e}", j.path.display());
                    }
                }
                Fate::Superseded(why) | Fate::Expired(why) | Fate::Leftover(why) => {
                    super::remove_counted(&j.path, why, out);
                }
            }
        }
    }
}

/// Empty the cache folder `dir` (it stays, with its marker): every entry is rebuilt by the next
/// load. Loaded models keep running. Returns what could not be removed, each logged (`dir` when it
/// cannot be listed).
pub fn clear(dir: &Path, out: &mut Vec<Removed>) -> Vec<PathBuf> {
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(e) => {
            tracing::warn!("storage: could not list {} to clear it: {e}", dir.display());
            return vec![dir.to_path_buf()];
        }
    };
    let mut stayed = Vec::new();
    for e in rd.flatten() {
        if e.file_name() == LAST_USED_FILE {
            continue;
        }
        let path = e.path();
        if !super::remove_counted(&path, "cleared from the Storage card", out) {
            stayed.push(path);
        }
    }
    stayed
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
