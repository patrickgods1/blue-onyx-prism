//! Download manager (docs/history/PLAN.md, "Download manager"): one worker thread, a queue, one download
//! at a time, with shared progress.
//!
//! For each [`Job`]:
//! 1. Skip when the target already holds a matching [`Manifest`] (`.installed.json`) and every
//!    file it lists is there at the size it was installed with ([`install_damage`]): a check by
//!    size, not a hash of gigabytes, so a removed or cut library is downloaded again.
//! 2. Take the cross-process lock `<root>/.downloads.lock` (`File::try_lock`, an OS-level lock
//!    that is released when the process dies), so the CLI and the service never download at the
//!    same time. Re-check step 1 once it is held.
//! 3. Stream each part over HTTPS to `<file>.partial` (archives under `<root>/.downloads/`,
//!    model files next to their destination), resuming with `Range` when the server allows it.
//! 4. Check the exact size and the pinned SHA-256. A mismatch deletes the file and fails the job
//!    with "hash mismatch" (not retried automatically).
//! 5. Archives: extract the whitelisted entries ([`super::extract`]) into a staging directory
//!    next to the target, write the manifest there, then rename it into place (an earlier install
//!    is replaced as a whole only when the folder is that install alone, [`exclusively_ours`];
//!    otherwise, as in a user's `--dir`, the files are merged in and the user's stay). Model files
//!    are renamed into place once all are there, and never over a file that is not ours: then the
//!    job fails before it fetches anything. An update of a runtime that a process has loaded is kept
//!    beside it instead and swapped in by the next process that loads it (`in_use`).
//! 6. Optionally mark an ONNX Runtime flavor active (`onnxruntime/active.txt`).
//!
//! What an interrupted install leaves (`.partial` files, staging and set-aside folders, verified
//! archives nothing needs any more) is cleaned by `leftovers` under the same lock: when the download
//! thread starts, and from the storage sweep at startup and once a day ([`sweep_stale`]).
//!
//! Failures are retried with a 30 s -> 5 min exponential backoff ([`backoff`]) when
//! [`ManagerOptions::retry`] is set (the service); the CLI fails fast. Retries are bounded by
//! [`ManagerOptions::max_attempts`] (the service uses [`SERVICE_MAX_ATTEMPTS`], 12 attempts over
//! about 43 minutes): after the last one the job is `Failed { retry_at: None }` with the manual
//! `fetch` command in its message, and a blocked model fails instead of waiting forever. Queuing
//! the job again (the Download button of the Config page, a config save, a restart) starts a
//! fresh series of attempts.
//!
//! If the worker thread cannot start its runtime or HTTP client, or panics, every job it will
//! never run is marked `Failed { retry_at: None }` and later [`Manager::enqueue`] calls fail at
//! once ([`Manager::is_alive`]), so nothing waits on a dead queue. [`Manager::shutdown`] sets the
//! stop flag, which the download, hash and extraction loops check, and joins the worker for at
//! most `SHUTDOWN_JOIN` before leaving it to finish in the background
//! ([`Manager::shutdown_by`] takes the caller's deadline instead).
//!
//! **Cancelling one job** (audit 2026-11, RA resources-4): [`Manager::cancel`] ends a queued,
//! retrying or running job as `Failed { retry_at: None, error: "cancelled" }` (the running one
//! stops at its next chunk, hash step or extraction entry; its `.partial` is kept, so a later
//! attempt resumes). Queuing the key again starts it afresh. A job queued for one waiter
//! ([`Manager::enqueue_waiting`], the export and training fetches) is cancelled by
//! [`Waiter::give_up`] only when no other waiter and no plain [`Manager::enqueue`] (a Download
//! button, the service's provisioning, which keep it wanted until it ends) wants it.
//!
//! Every state change is
//! published in [`Status`] (shared, for `/stats` and `/v1/resources`), through the optional
//! [`ManagerOptions::on_progress`] hook (CLI progress bars) and, for terminal states, as an
//! [`Event`] to every [`Manager::subscribe`]r (the registry in phase 7.3).
//!
//! # Trust model
//!
//! Everything downloadable is pinned in `super::catalog` (reviewed commits only): an `https://`
//! URL, the exact size and the SHA-256 of every file. The client refuses any other scheme for
//! the first URL and for every redirect hop (at most `MAX_REDIRECTS`); `http://` to the
//! loopback address is accepted only in the crate's own test build, for the local fixture
//! server. A response is failed, permanently, as soon as its `Content-Length` / `Content-Range`
//! or the running byte count disagrees with the pinned size, so a swapped file never costs more
//! than one attempt; a resumed download (`Range`) is hashed as a whole file again. A size or
//! hash mismatch deletes the file and is not retried automatically. Nothing downloaded is
//! executed by this module: archives go through the whitelist in [`super::extract`] into a
//! staging directory that is swapped into place only after every entry passed; model files are
//! read by the inference runtimes.
//!
//! # Gated resources
//!
//! A resource in [`super::catalog::GATED`] sends the current token ([`HfAuth`], read again for every
//! attempt, so a login counts without a restart) to the Hugging Face host and to nothing else:
//! reqwest strips the header from a redirect to another host, such as the CDN. A 401 or 403 from
//! that host, or with `X-Error-Code: GatedRepo`, is [`GatedRefused`]: not retried, since only the
//! user can change it. A 403 from the CDN stays an ordinary failure. Signed CDN URLs carry a
//! credential, so errors are stripped of their URL (`reqwest::Error::without_url`) and name the
//! pinned URL instead.

use super::catalog::{ArchiveKind, Gated, Layout, Resource, ResourceKind};
use super::extract::{self, Target};
use super::hf_token::{self, HfToken, Refusal, TokenSource};
use crate::sync::LockExt;
use anyhow::{Context, Result, anyhow, bail};
use crossbeam_channel::{Receiver, Sender};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime};

/// Manifest written into a completed install directory.
pub const MANIFEST_FILE: &str = ".installed.json";
/// Cross-process download lock, under the download root.
pub(crate) const LOCK_FILE: &str = ".downloads.lock";
/// Partial and verified archive downloads, under the download root.
pub(crate) const DOWNLOADS_DIR: &str = ".downloads";

/// First retry delay.
pub(crate) const BACKOFF_MIN: Duration = Duration::from_secs(30);
/// Longest retry delay.
pub(crate) const BACKOFF_MAX: Duration = Duration::from_secs(300);

/// Attempts per job in the service before it gives up (30 + 60 + 120 + 240 + 7 x 300 s of
/// backoff between them: about 43 minutes).
pub const SERVICE_MAX_ATTEMPTS: u32 = 12;
/// How long [`Manager::shutdown`] waits for the worker before detaching it.
pub(crate) const SHUTDOWN_JOIN: Duration = Duration::from_secs(5);

/// Command that downloads `res` by hand (with `--allow-large` when it needs it).
pub fn fetch_command(res: &Resource) -> String {
    format!(
        "blue-onyx-prism fetch --resource {}{}",
        res.id,
        if res.is_large() { " --allow-large" } else { "" }
    )
}

/// Delay before retry number `attempt` (1-based): 30 s, 60 s, 120 s, 240 s, then 300 s.
pub fn backoff(attempt: u32) -> Duration {
    let shift = attempt.saturating_sub(1).min(16);
    BACKOFF_MIN
        .checked_mul(1u32 << shift)
        .unwrap_or(BACKOFF_MAX)
        .min(BACKOFF_MAX)
}

// ---------------------------------------------------------------------------------------------
// Manifest
// ---------------------------------------------------------------------------------------------

/// `.installed.json`: what was installed into a directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub id: String,
    pub version: String,
    /// SHA-256 of every downloaded part, in catalog order (empty for local archives).
    pub sha256: Vec<String>,
    /// Installed files, relative to the directory.
    pub files: Vec<String>,
}

/// Manifest location for `resource` installed in `dir`: `<dir>/.installed.json` for runtimes
/// (their directory is exclusive), `<dir>/.<model>.installed.json` for model files (a models
/// directory holds many).
pub fn manifest_path(resource: &Resource, dir: &Path) -> PathBuf {
    match resource.model_name() {
        Some(name) => dir.join(format!(".{name}{MANIFEST_FILE}")),
        None => dir.join(MANIFEST_FILE),
    }
}

/// Read a manifest file; None when absent or unreadable.
pub fn read_manifest(path: &Path) -> Option<Manifest> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// The manifest file as [`write_manifest`] writes it: a [`Manifest`] plus the size of every
/// installed file and the merge flag. Apart so they stay this module's detail; absent in older
/// files.
#[derive(Serialize)]
struct WrittenManifest<'a> {
    #[serde(flatten)]
    manifest: &'a Manifest,
    sizes: BTreeMap<&'a str, u64>,
    /// The install was merged file by file into a directory that was there before
    /// ([`mark_merged`]): that directory is never ours to replace ([`exclusively_ours`]).
    /// Written only when true.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    merged: bool,
}

/// The merge flag of a manifest ([`WrittenManifest::merged`]); absent = false.
#[derive(Deserialize)]
struct MergedFlag {
    #[serde(default)]
    merged: bool,
}

/// Top-level names that do not make a directory anyone else's: folder metadata the file managers
/// write (Finder, Explorer) and Python's bytecode cache. All rebuilt on demand, so replacing the
/// directory loses nothing a user made. Compared ASCII case-insensitively.
const REBUILDABLE_NAMES: &[&str] = &[".DS_Store", "Thumbs.db", "desktop.ini", "__pycache__"];

/// The file sizes of a manifest ([`WrittenManifest`]).
#[derive(Deserialize)]
struct RecordedSizes {
    #[serde(default)]
    sizes: BTreeMap<String, u64>,
}

/// Write `m` for the files as they are in `dir`, with their sizes.
fn write_manifest(path: &Path, m: &Manifest, dir: &Path) -> Result<()> {
    write_manifest_as(path, m, dir, false)
}

/// Mark the install in `dir` (its `.installed.json`) as merged into a directory that already held
/// other files ([`WrittenManifest::merged`]). Called on the staging directory right before the
/// merge, so the flag arrives with the files. Nothing when `dir` has no readable manifest.
fn mark_merged(dir: &Path) -> Result<()> {
    let path = dir.join(MANIFEST_FILE);
    match read_manifest(&path) {
        Some(m) => write_manifest_as(&path, &m, dir, true),
        None => Ok(()),
    }
}

/// The manifest at `path` says its install was merged ([`mark_merged`]).
fn is_merged(path: &Path) -> bool {
    std::fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice::<MergedFlag>(&b).ok())
        .is_some_and(|f| f.merged)
}

/// `dir` holds our install of resource `id` and nothing else, so replacing the whole directory
/// (rename aside, rename the new one in, delete the old) loses nothing (audit 2026-11, QA-025).
/// True only when its `.installed.json` names `id`, does not say the install was merged into a
/// directory that was there before ([`mark_merged`]: a user `--dir` / `--dest`, a legacy flat
/// `onnxruntime/`), and every top-level entry is the manifest (or its temp file), the first
/// component of a file the manifest lists, the `.partial` of a listed file, or one of
/// [`REBUILDABLE_NAMES`]. The content check covers manifests written before the flag. An
/// unreadable directory is not proven ours. Only the top level is looked at: one `read_dir`,
/// cheap enough for every Resources card.
pub fn exclusively_ours(dir: &Path, id: &str) -> bool {
    let path = dir.join(MANIFEST_FILE);
    let Some(m) = read_manifest(&path).filter(|m| m.id == id) else {
        return false;
    };
    if is_merged(&path) {
        return false;
    }
    let listed: HashSet<&std::ffi::OsStr> = m
        .files
        .iter()
        .filter_map(|f| match Path::new(f).components().next() {
            Some(std::path::Component::Normal(first)) => Some(first),
            _ => None,
        })
        .collect();
    let temp = format!("{MANIFEST_FILE}.tmp");
    let Ok(mut rd) = std::fs::read_dir(dir) else {
        return false;
    };
    rd.all(|e| {
        let Ok(e) = e else {
            return false;
        };
        let name = e.file_name();
        let text = name.to_string_lossy();
        text == MANIFEST_FILE
            || text == temp.as_str()
            || listed.contains(name.as_os_str())
            || text
                .strip_suffix(".partial")
                .is_some_and(|f| listed.contains(std::ffi::OsStr::new(f)))
            || REBUILDABLE_NAMES
                .iter()
                .any(|n| n.eq_ignore_ascii_case(&text))
    })
}

/// [`write_manifest`] with the merge flag.
fn write_manifest_as(path: &Path, m: &Manifest, dir: &Path, merged: bool) -> Result<()> {
    let sizes = m
        .files
        .iter()
        .filter_map(|f| {
            let meta = std::fs::metadata(dir.join(f)).ok()?;
            meta.is_file().then_some((f.as_str(), meta.len()))
        })
        .collect();
    let written = WrittenManifest {
        manifest: m,
        sizes,
        merged,
    };
    let tmp = path.with_extension("json.tmp");
    let bytes = serde_json::to_vec_pretty(&written)?;
    crate::private_dir::nofollow::create_new(&tmp)
        .and_then(|mut f| f.write_all(&bytes))
        .with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("writing {}", path.display()))
}

/// What is wrong with the install of the manifest at `manifest` in `dir`: the first listed file
/// that is gone, or that has another size than the one recorded, in words; None when nothing is
/// (also without a readable manifest, and for a manifest that lists no files). Only sizes: one
/// `stat` per file, cheap enough for every status page. An older manifest has no sizes, so its
/// files only have to exist.
pub fn install_damage(manifest: &Path, dir: &Path) -> Option<String> {
    let bytes = std::fs::read(manifest).ok()?;
    let m: Manifest = serde_json::from_slice(&bytes).ok()?;
    let sizes = serde_json::from_slice::<RecordedSizes>(&bytes)
        .map(|r| r.sizes)
        .unwrap_or_default();
    m.files.iter().find_map(|f| {
        // Follows a link: one whose target went is as useless as a file that went.
        let Ok(meta) = std::fs::metadata(dir.join(f)) else {
            return Some(format!("{f} is missing"));
        };
        let want = sizes.get(f).copied()?;
        (meta.is_file() && meta.len() != want)
            .then(|| format!("{f} has {} bytes, {want} bytes were installed", meta.len()))
    })
}

/// The version of the model `res` that `file`, its model file in `dir`, was downloaded as: our
/// manifest names it and `file` has the size it records, or the pinned one (an update a crash cut
/// off before it wrote the manifest). None for any other file: it is the user's own, such as a
/// model they trained and saved under that name. So is one whose manifest has no sizes (written
/// before 0.3.0): nothing tells the two apart without hashing. Two `stat`s and a small read.
pub(crate) fn downloaded_version(res: &Resource, dir: &Path, file: &Path) -> Option<String> {
    let part = res.parts.first()?;
    let len = std::fs::metadata(file).ok()?.len();
    let bytes = std::fs::read(manifest_path(res, dir)).ok()?;
    let m: Manifest = serde_json::from_slice(&bytes).ok()?;
    let sizes = serde_json::from_slice::<RecordedSizes>(&bytes).ok()?.sizes;
    (m.id == res.id && (len == part.size || sizes.get(part.file_name) == Some(&len)))
        .then_some(m.version)
}

/// Whether `file` in `dir`, under the name of the model `res`, is the user's own: not empty, not of
/// the pinned size and not downloaded by us ([`downloaded_version`]). A cut download looks the same.
pub(crate) fn is_own_model(res: &Resource, dir: &Path, file: &Path) -> bool {
    std::fs::metadata(file).is_ok_and(|m| {
        m.is_file() && m.len() > 0 && res.parts.first().is_some_and(|p| m.len() != p.size)
    }) && downloaded_version(res, dir, file).is_none()
}

/// What is said when `file` keeps a model from being downloaded. `class_file`: the download brings a
/// class file too.
pub(crate) fn not_ours_text(file: &Path, class_file: bool) -> String {
    format!(
        "{} is not the catalog's file, so the download stopped. {}",
        file.display(),
        not_ours_advice(file, class_file)
    )
}

/// What to do about `file` ([`not_ours_text`]): it and the files of its name that belong to it.
pub(crate) fn not_ours_advice(file: &Path, class_file: bool) -> String {
    let name = file.file_name().unwrap_or_default().to_string_lossy();
    let stem = name
        .strip_suffix(".provenance.json")
        .or_else(|| name.rsplit_once('.').map(|(s, _)| s))
        .unwrap_or(&name);
    let there = |ext: &&str| {
        file.with_file_name(format!("{stem}.{ext}"))
            .symlink_metadata()
            .is_ok()
    };
    if !there(&"onnx") && !there(&"xml") {
        let class_file = if name.ends_with(".yaml") {
            " To go on using your class file, enter its new name as the classes file of the model."
        } else {
            ""
        };
        return format!("Rename or delete {name}, then download again.{class_file}");
    }
    // An OpenVINO model of the name uses the class file too.
    let (exts, copy): (&[&str], bool) = match (there(&"xml"), class_file) {
        (false, _) => (&["onnx", "yaml", "provenance.json"], false),
        (true, true) => (&["onnx", "xml", "bin", "yaml", "provenance.json"], false),
        (true, false) => (&["onnx", "provenance.json"], there(&"yaml")),
    };
    let files: Vec<String> = exts
        .iter()
        .filter(|e| there(e))
        .map(|e| format!("{stem}.{e}"))
        .collect();
    let copy = if copy {
        format!(" Copy {stem}.yaml to that name: {stem}.xml uses it too.")
    } else {
        String::new()
    };
    format!(
        "If you made or changed it, rename these files to one new name and change the config entry \
         that uses them: {}.{copy} If it is a damaged download, delete it and download again.",
        files.join(", ")
    )
}

/// `resource` (this version) is installed in `dir` according to its manifest and every file the
/// manifest lists is intact ([`install_damage`]); for models every file of the catalog must also
/// still exist.
pub fn is_installed(resource: &Resource, dir: &Path) -> bool {
    let path = manifest_path(resource, dir);
    let Some(m) = read_manifest(&path) else {
        return false;
    };
    m.id == resource.id
        && m.version == resource.version
        && (!resource.kind.is_plain_files()
            || resource
                .parts
                .iter()
                .all(|p| dir.join(p.file_name).is_file()))
        && install_damage(&path, dir).is_none()
}

// ---------------------------------------------------------------------------------------------
// Lock
// ---------------------------------------------------------------------------------------------

/// Exclusive cross-process download lock (`<root>/.downloads.lock`). Released on drop (and by
/// the OS when the process exits).
#[derive(Debug)]
pub(crate) struct DownloadLock {
    _file: std::fs::File,
}

impl DownloadLock {
    /// Take the lock if it is free; None when another process (or handle) holds it after
    /// [`crate::resources::export::train::LOCK_GRACE`] of retries. A child process spawned at the
    /// moment a lock file is open shares that open file until it execs, so a lock just released
    /// can look held for a moment (the same grace as `TrainLock`); a real holder keeps it for the
    /// whole download.
    pub fn try_acquire(root: &Path) -> Result<Option<Self>> {
        std::fs::create_dir_all(root).with_context(|| format!("creating {}", root.display()))?;
        let path = root.join(LOCK_FILE);
        let mut file = crate::private_dir::nofollow::open_or_create(&path)
            .with_context(|| format!("opening {}", path.display()))?;
        let waited = crate::fsx::lock_wait_with(
            &file,
            crate::fsx::LockKind::Exclusive,
            crate::fsx::deadline_after(crate::resources::export::train::LOCK_GRACE),
            crate::fsx::Pauses::fixed(Duration::from_millis(20)),
            || true,
        )
        .with_context(|| format!("locking {}", path.display()))?;
        match waited {
            crate::fsx::Waited::Held => {
                // For humans looking at a stuck lock; the OS lock is what counts.
                let _ = file.set_len(0);
                let _ = writeln!(file, "{}", std::process::id());
                Ok(Some(Self { _file: file }))
            }
            crate::fsx::Waited::TimedOut | crate::fsx::Waited::Stopped => Ok(None),
        }
    }

    /// Take the lock, polling for up to `wait` (forever when None) unless `stop` is set.
    pub fn acquire(root: &Path, wait: Option<Duration>, stop: &AtomicBool) -> Result<Self> {
        let started = Instant::now();
        let mut logged = false;
        loop {
            if let Some(l) = Self::try_acquire(root)? {
                return Ok(l);
            }
            if !logged {
                tracing::info!(
                    "another process is downloading ({}); waiting",
                    root.join(LOCK_FILE).display()
                );
                logged = true;
            }
            if stop.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
            if wait.is_some_and(|w| started.elapsed() >= w) {
                return Err(anyhow!(LockBusy));
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }
}

/// The download lock is held by another process.
#[derive(Debug, thiserror::Error)]
#[error("another process holds the download lock")]
pub(crate) struct LockBusy;

/// A downloaded file does not match its pinned hash (not retried automatically).
#[derive(Debug, thiserror::Error)]
#[error(
    "hash mismatch for {file}: expected sha256 {expected}, got {actual}; the file was deleted. \
     The server sent other bytes than the pinned release (a re-uploaded file, a proxy or \
     antivirus rewriting downloads, or tampering); try again later, and report it if it persists"
)]
pub(crate) struct HashMismatch {
    pub file: String,
    pub expected: String,
    pub actual: String,
}

/// The server offers a file of another size than the pinned one (not retried automatically):
/// the pin is stale or the URL was swapped; retrying would only download it again.
#[derive(Debug, thiserror::Error)]
#[error(
    "size mismatch for {file}: the server offers {offered} bytes, pinned {expected}. The release \
     file changed upstream or a proxy serves another file; try again later, and report it if it \
     persists"
)]
pub(crate) struct SizeMismatch {
    pub file: String,
    pub expected: u64,
    /// What the server offered, or `>expected` when the body simply kept coming.
    pub offered: String,
}

/// A gated repo refused the download (not retried automatically): only a login or the repo's
/// owner can change that. The text never holds the token.
#[derive(Debug, thiserror::Error)]
#[error("{file}: {}", hf_token::refusal_message(*refusal, gated, *token))]
pub(crate) struct GatedRefused {
    pub file: String,
    pub refusal: Refusal,
    pub gated: &'static Gated,
    /// Where the token that was sent came from.
    pub token: Option<TokenSource>,
}

/// A file that is not ours is where a model would go (not retried automatically). Holds
/// [`not_ours_text`].
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
struct NotOurs(String);

/// Retry this error later? Hash and size mismatches, refused URLs, a gated repo's refusal and a file
/// in the way ([`NotOurs`]) are permanent.
fn retryable(e: &anyhow::Error) -> bool {
    !(e.downcast_ref::<HashMismatch>().is_some()
        || e.downcast_ref::<SizeMismatch>().is_some()
        || e.downcast_ref::<UrlRefused>().is_some()
        || e.downcast_ref::<GatedRefused>().is_some()
        || e.downcast_ref::<NotOurs>().is_some()
        || e.chain().any(|c| {
            c.downcast_ref::<reqwest::Error>()
                .is_some_and(|r| r.is_redirect())
        }))
}

#[derive(Debug, thiserror::Error)]
#[error(
    "refusing to download {0}: only https URLs are allowed; the pinned URL or a redirect left \
     https (a changed server or an intercepting proxy); update Blue Onyx Prism or report it"
)]
struct UrlRefused(String);

/// Most redirect hops followed for one download (GitHub and Hugging Face use one or two).
pub(crate) const MAX_REDIRECTS: usize = 5;

// ---------------------------------------------------------------------------------------------
// Jobs, status, events
// ---------------------------------------------------------------------------------------------

/// One resource to install.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Job {
    pub resource: &'static Resource,
    /// Install directory (runtimes: exclusive directory; models: the models directory).
    pub target: PathBuf,
    /// After installing an ONNX Runtime flavor, make it the active one (`active.txt` in the
    /// target's parent directory).
    pub activate_ort: bool,
    /// Install from these local archives (one per part) instead of downloading; no hash check.
    pub local_archives: Option<Vec<PathBuf>>,
    /// Version recorded in `VERSION` and the manifest (default: the resource's).
    pub version: Option<String>,
    /// Keep downloaded archives in `<root>/.downloads` after installing.
    pub keep_downloads: bool,
}

impl Job {
    /// Install `resource` into `<root>/<resource.dest>`.
    pub fn new(resource: &'static Resource, root: &Path) -> Self {
        Self::into_dir(resource, root.join(resource.dest))
    }

    /// Install `resource` into `dir` (models: the directory the files go in).
    pub fn into_dir(resource: &'static Resource, dir: PathBuf) -> Self {
        Self {
            resource,
            target: dir,
            activate_ort: false,
            local_archives: None,
            version: None,
            keep_downloads: false,
        }
    }

    /// Queue key: resource id and target directory.
    pub fn key(&self) -> String {
        format!("{}@{}", self.resource.id, self.target.display())
    }

    fn version(&self) -> &str {
        self.version.as_deref().unwrap_or(self.resource.version)
    }
}

/// Where a job is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum State {
    Queued,
    /// `bytes` of `total` (all parts) downloaded.
    Downloading {
        bytes: u64,
        total: u64,
    },
    Verifying,
    Extracting,
    Installed,
    /// `retry_at` (Unix seconds) is set when an automatic retry is scheduled.
    Failed {
        error: String,
        retry_at: Option<u64>,
        attempts: u32,
    },
}

impl State {
    /// Installed, or failed without a scheduled retry.
    pub fn is_final(&self) -> bool {
        matches!(
            self,
            State::Installed | State::Failed { retry_at: None, .. }
        )
    }

    /// "downloading 42% (35/83 MB)", "installed", ...
    pub fn describe(&self) -> String {
        match self {
            State::Queued => "queued".to_string(),
            State::Downloading { bytes, total } => {
                format!("downloading {}", downloading_text(*bytes, *total))
            }
            State::Verifying => "verifying".to_string(),
            State::Extracting => "extracting".to_string(),
            State::Installed => "installed".to_string(),
            State::Failed {
                error, retry_at, ..
            } => match retry_in(*retry_at) {
                Some(s) => format!("failed: {error} (retrying in {s} s)"),
                None => format!("failed: {error}"),
            },
        }
    }
}

/// "42% (35/83 MB)": `bytes` of `total` as [`percent`] and whole megabytes (the total rounded up).
fn downloading_text(bytes: u64, total: u64) -> String {
    format!(
        "{}% ({}/{} MB)",
        percent(bytes, total),
        bytes / 1_000_000,
        total.div_ceil(1_000_000)
    )
}

/// Seconds until the retry at `retry_at` (Unix seconds); None without one, or once it is due.
pub(crate) fn retry_in(retry_at: Option<u64>) -> Option<u64> {
    retry_in_at(retry_at, unix_now())
}

/// [`retry_in`] at `now` (Unix seconds).
fn retry_in_at(retry_at: Option<u64>, now: u64) -> Option<u64> {
    retry_at.and_then(|t| t.checked_sub(now)).filter(|s| *s > 0)
}

impl State {
    /// Model-state text naming the resource: "downloading OpenVINO runtime 42% (18/44 MB)",
    /// "download of OpenVINO runtime failed; retrying in 60 s", ... The open `/v1/status` shows
    /// it while the model waits, so a try that is repeated gives no error (the log and
    /// [`Self::describe`] do); a final failure, which open routes never show, does.
    pub fn describe_for(&self, title: &str) -> String {
        match self {
            State::Queued => format!("waiting to download {title}"),
            State::Downloading { bytes, total } => {
                format!("downloading {title} {}", downloading_text(*bytes, *total))
            }
            State::Verifying => format!("verifying {title}"),
            State::Extracting => format!("installing {title}"),
            State::Installed => format!("{title} installed"),
            State::Failed {
                error,
                retry_at: None,
                ..
            } => format!("download of {title} failed: {error}"),
            State::Failed { retry_at, .. } => match retry_in(*retry_at) {
                Some(s) => format!("download of {title} failed; retrying in {s} s"),
                None => format!("download of {title} failed; retrying"),
            },
        }
    }
}

/// Shared status of one job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Status {
    /// Queue key ([`Job::key`]).
    pub key: String,
    pub id: &'static str,
    pub title: &'static str,
    pub size: u64,
    pub target: PathBuf,
    #[serde(flatten)]
    pub state: State,
}

/// Terminal outcomes, sent to subscribers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    Installed {
        key: String,
        id: &'static str,
        target: PathBuf,
    },
    Failed {
        key: String,
        id: &'static str,
        error: String,
        /// When the next automatic attempt happens (None = no retry).
        retry_at: Option<SystemTime>,
    },
}

/// Who hears of terminal events: a list of its own, so that a listener can be on it before there
/// is a manager (`provision::Provisioner` owns the service's).
#[derive(Debug, Clone, Default)]
pub struct Subscribers(Arc<Mutex<Vec<Sender<Event>>>>);

impl Subscribers {
    /// Terminal events from now on (installed / failed), until the [`Subscription`] is dropped.
    pub fn subscribe(&self) -> Subscription {
        let (tx, events) = crossbeam_channel::unbounded();
        self.0.lock_recover().push(tx.clone());
        Subscription {
            events,
            tx,
            list: self.clone(),
        }
    }

    pub(crate) fn emit(&self, ev: &Event) {
        for s in self.0.lock_recover().iter() {
            // Cannot fail: a listener keeps its receiver until it has left the list.
            let _ = s.send(ev.clone());
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.0.lock_recover().len()
    }
}

/// A place on a list of [`Subscribers`], given up on drop: a download may be far off, so nothing
/// else would take the listeners of past generations off the list.
#[derive(Debug)]
pub struct Subscription {
    events: Receiver<Event>,
    tx: Sender<Event>,
    list: Subscribers,
}

impl std::ops::Deref for Subscription {
    type Target = Receiver<Event>;

    fn deref(&self) -> &Receiver<Event> {
        &self.events
    }
}

impl Drop for Subscription {
    fn drop(&mut self) {
        let mut listeners = self.list.0.lock_recover();
        listeners.retain(|s| !s.same_channel(&self.tx));
    }
}

/// Progress hook: called on every state change (downloads at most every 100 ms).
pub(crate) type ProgressFn = Arc<dyn Fn(&Status) + Send + Sync>;

/// How gated downloads sign in.
#[derive(Clone)]
pub struct HfAuth {
    /// The only host that gets the token (tests: the loopback fixture).
    pub host: String,
    /// The token now; called for every attempt.
    pub token: Arc<dyn Fn() -> Option<HfToken> + Send + Sync>,
}

impl std::fmt::Debug for HfAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfAuth")
            .field("host", &self.host)
            .finish_non_exhaustive()
    }
}

impl HfAuth {
    /// [`hf_token::lookup`] under the download root.
    fn for_root(root: PathBuf) -> Self {
        Self {
            host: hf_token::HF_HOST.to_string(),
            token: Arc::new(move || hf_token::lookup(&root).token().cloned()),
        }
    }
}

/// Manager settings.
#[derive(Clone)]
pub struct ManagerOptions {
    /// Download root: holds the lock file and `.downloads/`.
    pub root: PathBuf,
    /// Retry failed jobs with [`backoff`] (the service); the CLI fails fast.
    pub retry: bool,
    /// How long to wait for another process's lock before failing the attempt (None = wait).
    pub lock_wait: Option<Duration>,
    pub on_progress: Option<ProgressFn>,
    /// Retry schedule (tests shorten it).
    pub backoff: fn(u32) -> Duration,
    /// With `retry`: give up after this many attempts of one job (None = retry forever). The
    /// service uses [`SERVICE_MAX_ATTEMPTS`].
    pub max_attempts: Option<u32>,
    /// Sign-in of gated resources.
    pub hf: HfAuth,
    /// Who hears of terminal events (a list of this manager's own unless given one).
    pub subscribers: Subscribers,
}

impl ManagerOptions {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        Self {
            hf: HfAuth::for_root(root.clone()),
            root,
            retry: false,
            lock_wait: None,
            on_progress: None,
            backoff,
            max_attempts: None,
            subscribers: Subscribers::default(),
        }
    }
}

impl std::fmt::Debug for ManagerOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ManagerOptions")
            .field("root", &self.root)
            .field("retry", &self.retry)
            .field("lock_wait", &self.lock_wait)
            .field("max_attempts", &self.max_attempts)
            .finish_non_exhaustive()
    }
}

struct Shared {
    opts: ManagerOptions,
    statuses: Mutex<BTreeMap<String, Status>>,
    changed: Condvar,
    stop: AtomicBool,
    /// Set by [`Manager::shutdown`] and by a [`Manager::cancel`] of the running job; the running
    /// job's download, hash and extraction loops check it (reset when the next job starts).
    abort: AtomicBool,
    /// Cancelled keys and the running one (one lock, so a cancel and the worker's pickup of the
    /// same key cannot miss each other).
    cancels: Mutex<Cancels>,
    /// Who wants each key ([`Interest`]).
    interest: Mutex<HashMap<String, Interest>>,
    /// The worker thread has exited (stopped, or died: see `dead_reason`).
    dead: AtomicBool,
    /// Why the worker died (None after a normal stop).
    dead_reason: Mutex<Option<String>>,
}

/// See [`Shared::cancels`].
#[derive(Debug, Default)]
struct Cancels {
    keys: HashSet<String>,
    running: Option<String>,
}

/// Who wants a key: `pinned` by a plain [`Manager::enqueue`] until the job ends, plus the
/// [`Waiter`]s of [`Manager::enqueue_waiting`].
#[derive(Debug, Default, Clone, Copy)]
struct Interest {
    pinned: bool,
    waiters: usize,
}

/// The error text of a cancelled job.
pub const CANCELLED: &str = "cancelled";

impl Shared {
    fn set(&self, job: &Job, state: State) {
        let status = Status {
            key: job.key(),
            id: job.resource.id,
            title: job.resource.title,
            size: job.resource.size(),
            target: job.target.clone(),
            state,
        };
        self.publish(status);
    }

    /// Store `status`, tell the hook and the waiters; a final state ends the key's pin.
    fn publish(&self, status: Status) {
        if let Some(hook) = &self.opts.on_progress {
            hook(&status);
        }
        if status.state.is_final() {
            let mut interest = self.interest.lock_recover();
            if let Some(i) = interest.get_mut(&status.key) {
                i.pinned = false;
                if i.waiters == 0 {
                    interest.remove(&status.key);
                }
            }
        }
        let mut map = self.statuses.lock_recover();
        map.insert(status.key.clone(), status);
        drop(map);
        self.changed.notify_all();
    }

    /// The key was cancelled since it was last queued.
    fn is_cancelled(&self, key: &str) -> bool {
        self.cancels.lock_recover().keys.contains(key)
    }

    /// Cancel `key` (see [`Manager::cancel`]).
    fn cancel(&self, key: &str) -> bool {
        let mut cancels = self.cancels.lock_recover();
        let Some(st) = self.statuses.lock_recover().get(key).cloned() else {
            return false;
        };
        if st.state.is_final() {
            return false;
        }
        cancels.keys.insert(key.to_string());
        if cancels.running.as_deref() == Some(key) {
            // The worker marks it cancelled when the job returns.
            self.abort.store(true, Ordering::SeqCst);
        } else {
            let attempts = match st.state {
                State::Failed { attempts, .. } => attempts,
                _ => 0,
            };
            drop(cancels);
            self.publish(Status {
                state: State::Failed {
                    error: CANCELLED.to_string(),
                    retry_at: None,
                    attempts,
                },
                ..st.clone()
            });
            self.emit(Event::Failed {
                key: st.key,
                id: st.id,
                error: CANCELLED.to_string(),
                retry_at: None,
            });
        }
        tracing::info!("download of {} cancelled", st.id);
        true
    }

    /// Start the worker's stop: no new job, the running one abandoned.
    fn request_stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.abort.store(true, Ordering::SeqCst);
    }

    fn state(&self, key: &str) -> Option<State> {
        let map = self.statuses.lock_recover();
        map.get(key).map(|s| s.state.clone())
    }

    fn emit(&self, ev: Event) {
        self.opts.subscribers.emit(&ev);
    }

    /// Mark `job` failed for good (no retry) and tell the subscribers.
    fn fail(&self, job: &Job, error: String, attempts: u32) {
        crate::metrics::DOWNLOADS
            .failures
            .fetch_add(1, Ordering::Relaxed);
        self.set(
            job,
            State::Failed {
                error: error.clone(),
                retry_at: None,
                attempts,
            },
        );
        self.emit(Event::Failed {
            key: job.key(),
            id: job.resource.id,
            error,
            retry_at: None,
        });
    }

    /// Text for jobs the dead worker will never run.
    fn worker_gone_message(&self) -> String {
        let reason = self.dead_reason.lock_recover().clone();
        match reason {
            Some(r) => format!(
                "the download worker stopped ({r}); this is usually a missing TLS certificate \
                 store or an exhausted thread/file limit; restart the service (or rerun the \
                 command) after fixing it"
            ),
            None => "the download manager was stopped before this download finished; start it \
                     again (restart the service or rerun the command)"
                .to_string(),
        }
    }

    /// Fail every job that is not final (the worker is gone and will never finish them).
    fn fail_unfinished(&self) {
        let error = self.worker_gone_message();
        let pending: Vec<Status> = {
            let map = self.statuses.lock_recover();
            map.values()
                .filter(|s| !s.state.is_final())
                .cloned()
                .collect()
        };
        for st in pending {
            let attempts = match st.state {
                State::Failed { attempts, .. } => attempts,
                _ => 0,
            };
            crate::metrics::DOWNLOADS
                .failures
                .fetch_add(1, Ordering::Relaxed);
            let state = State::Failed {
                error: error.clone(),
                retry_at: None,
                attempts,
            };
            if let Some(hook) = &self.opts.on_progress {
                hook(&Status {
                    state: state.clone(),
                    ..st.clone()
                });
            }
            self.statuses.lock_recover().insert(
                st.key.clone(),
                Status {
                    state,
                    ..st.clone()
                },
            );
            self.emit(Event::Failed {
                key: st.key.clone(),
                id: st.id,
                error: error.clone(),
                retry_at: None,
            });
        }
        self.changed.notify_all();
    }
}

/// Runs when the worker thread exits, normally or by panic: marks the manager dead and, unless
/// it was stopped on purpose, fails every job it will never run (RS-04).
struct WorkerExit<'a>(&'a Shared);

impl Drop for WorkerExit<'_> {
    fn drop(&mut self) {
        let shared = self.0;
        let stopping = shared.stop.load(Ordering::SeqCst);
        if std::thread::panicking() {
            let mut reason = shared.dead_reason.lock_recover();
            reason.get_or_insert_with(|| "the worker thread panicked".to_string());
        }
        shared.dead.store(true, Ordering::SeqCst);
        if !stopping {
            tracing::error!("download manager: {}", shared.worker_gone_message());
            shared.fail_unfinished();
        } else {
            shared.changed.notify_all();
        }
    }
}

enum Msg {
    Job(Box<Job>),
    Stop,
}

/// The download manager. Cheap to share behind an `Arc`; dropping it stops the worker (an
/// unfinished download keeps its `.partial` file for the next start).
pub struct Manager {
    shared: Arc<Shared>,
    tx: Sender<Msg>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl std::fmt::Debug for Manager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Manager")
            .field("root", &self.shared.opts.root)
            .finish_non_exhaustive()
    }
}

/// `done` of `total` as a percent in 0..=100 (0 when `total` is 0).
pub fn percent(done: u64, total: u64) -> u8 {
    let p = (u128::from(done.min(total)) * 100)
        .checked_div(u128::from(total))
        .unwrap_or(0);
    u8::try_from(p).unwrap_or(100)
}

impl Manager {
    /// Start the worker thread.
    #[allow(
        clippy::expect_used,
        reason = "invariant: the OS can create one more thread at startup; without it the \
                  process cannot work at all, so failing to spawn is a controlled abort"
    )]
    pub fn start(opts: ManagerOptions) -> Self {
        let shared = Arc::new(Shared {
            opts,
            statuses: Mutex::new(BTreeMap::new()),
            changed: Condvar::new(),
            stop: AtomicBool::new(false),
            abort: AtomicBool::new(false),
            cancels: Mutex::new(Cancels::default()),
            interest: Mutex::new(HashMap::new()),
            dead: AtomicBool::new(false),
            dead_reason: Mutex::new(None),
        });
        let (tx, rx) = crossbeam_channel::unbounded();
        let worker = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("downloads".into())
            .spawn(move || worker_loop(&worker, &rx))
            .expect("spawning the download thread (OS thread limit or out of memory)");
        Self {
            shared,
            tx,
            thread: Mutex::new(Some(thread)),
        }
    }

    /// Queue `job` unless the same key is already queued, running or installed (and still is:
    /// an install that lost a file is queued again). Returns the key. The key stays wanted until
    /// the job ends: a [`Waiter::give_up`] does not cancel it meanwhile.
    pub fn enqueue(&self, job: Job) -> String {
        self.shared
            .interest
            .lock_recover()
            .entry(job.key())
            .or_default()
            .pinned = true;
        self.enqueue_inner(job)
    }

    /// [`Self::enqueue`] for one waiter that may give up ([`Waiter::give_up`] cancels the job when
    /// nobody else wants it). Dropping the waiter without giving up leaves the job alone.
    pub fn enqueue_waiting(&self, job: Job) -> Waiter {
        let key = job.key();
        self.shared
            .interest
            .lock_recover()
            .entry(key.clone())
            .or_default()
            .waiters += 1;
        self.enqueue_inner(job);
        Waiter {
            shared: Arc::clone(&self.shared),
            key,
            released: false,
        }
    }

    /// Cancel `key`: a queued or retrying job ends at once, the running one at its next stop
    /// check, as `Failed { retry_at: None, error: "cancelled" }` (its `.partial` is kept for a
    /// later attempt). Returns whether there was an unfinished job to cancel.
    pub fn cancel(&self, key: &str) -> bool {
        self.shared.cancel(key)
    }

    fn enqueue_inner(&self, job: Job) -> String {
        let key = job.key();
        let busy = match self.shared.state(&key) {
            Some(
                State::Queued | State::Downloading { .. } | State::Verifying | State::Extracting,
            ) => true,
            Some(State::Installed) => {
                job.local_archives.is_some() || is_installed(job.resource, &job.target)
            }
            _ => false,
        };
        if !busy {
            // A fresh request: an earlier cancel of the key no longer applies.
            self.shared.cancels.lock_recover().keys.remove(&key);
            self.shared.set(&job, State::Queued);
            let sent = self.tx.send(Msg::Job(Box::new(job.clone()))).is_ok();
            // Checked after the status is Queued: a worker dying concurrently either sees
            // the Queued status in `fail_unfinished`, or has already set `dead` (SeqCst).
            if !sent || self.shared.dead.load(Ordering::SeqCst) {
                let error = self.shared.worker_gone_message();
                tracing::warn!("download of {} not started: {error}", job.resource.id);
                self.shared.fail(&job, error, 0);
            }
        }
        key
    }

    /// The worker thread still runs (false after [`Self::shutdown`] or when it died).
    pub fn is_alive(&self) -> bool {
        !self.shared.dead.load(Ordering::SeqCst)
    }

    pub fn status(&self, key: &str) -> Option<Status> {
        let map = self.shared.statuses.lock_recover();
        map.get(key).cloned()
    }

    /// Drop the remembered status of `key` (after its files were removed), so it can be
    /// queued again. Queued or running jobs are kept.
    pub fn forget(&self, key: &str) {
        let mut map = self.shared.statuses.lock_recover();
        if map.get(key).is_some_and(|s| s.state.is_final()) {
            map.remove(key);
        }
    }

    /// Every job seen so far.
    pub fn statuses(&self) -> Vec<Status> {
        let map = self.shared.statuses.lock_recover();
        map.values().cloned().collect()
    }

    /// Terminal events from now on (installed / failed).
    pub fn subscribe(&self) -> Subscription {
        self.shared.opts.subscribers.subscribe()
    }

    /// Block until every key is final ([`State::is_final`]) or `timeout` passes. Returns the
    /// statuses of `keys`.
    pub fn wait(&self, keys: &[String], timeout: Option<Duration>) -> Vec<Status> {
        let deadline = timeout.map(|t| Instant::now() + t);
        let mut map = self.shared.statuses.lock_recover();
        loop {
            let done = keys
                .iter()
                .all(|k| map.get(k).is_some_and(|s| s.state.is_final()));
            if done || self.shared.dead.load(Ordering::SeqCst) {
                break;
            }
            let wait = match deadline {
                Some(d) => match d.checked_duration_since(Instant::now()) {
                    Some(left) => left,
                    None => break,
                },
                None => Duration::from_secs(1),
            };
            map = self
                .shared
                .changed
                .wait_timeout(map, wait)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        keys.iter().filter_map(|k| map.get(k).cloned()).collect()
    }

    /// Stop the worker (the current download is abandoned, its `.partial` kept) and join it
    /// for at most `SHUTDOWN_JOIN`; a worker still busy after that (a hash or an extraction
    /// between two stop checks, a stalled read) is detached and logged.
    pub fn shutdown(&self) {
        self.shutdown_by(Instant::now() + SHUTDOWN_JOIN);
    }

    /// Ask the worker to stop without waiting (the running download is abandoned at its next
    /// stop check). [`Self::shutdown_by`] then joins it.
    pub fn request_stop(&self) {
        self.shared.request_stop();
        let _ = self.tx.send(Msg::Stop);
    }

    /// [`Self::shutdown`] joining the worker until `deadline` at most (never past
    /// `SHUTDOWN_JOIN` from now). Idempotent.
    pub fn shutdown_by(&self, deadline: Instant) {
        self.request_stop();
        let handle = self.thread.lock_recover().take();
        if let Some(h) = handle {
            let until = deadline.min(Instant::now() + SHUTDOWN_JOIN);
            while !h.is_finished() && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(20));
            }
            if h.is_finished() {
                let _ = h.join();
            } else {
                tracing::warn!(
                    "download worker still busy after the stop request; leaving it to finish \
                     in the background (an unfinished download resumes on the next start)"
                );
            }
        }
    }
}

impl Drop for Manager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// One waiter's interest in a key queued by [`Manager::enqueue_waiting`]. Dropping it only ends
/// the interest; [`Self::give_up`] also cancels the job when nobody else wants it.
#[derive(Debug)]
pub struct Waiter {
    shared: Arc<Shared>,
    key: String,
    released: bool,
}

impl std::fmt::Debug for Shared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shared")
            .field("root", &self.opts.root)
            .finish_non_exhaustive()
    }
}

impl Waiter {
    /// The job's key.
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Stop waiting and cancel the job ([`Manager::cancel`]) unless another waiter or a plain
    /// enqueue still wants it. Returns whether it was cancelled.
    pub fn give_up(mut self) -> bool {
        let last = self.release();
        last && self.shared.cancel(&self.key)
    }

    /// End this interest; true when nobody wants the key any more.
    fn release(&mut self) -> bool {
        if self.released {
            return false;
        }
        self.released = true;
        let mut interest = self.shared.interest.lock_recover();
        let Some(i) = interest.get_mut(&self.key) else {
            return true;
        };
        i.waiters = i.waiters.saturating_sub(1);
        let last = i.waiters == 0 && !i.pinned;
        if i.waiters == 0 && !i.pinned {
            interest.remove(&self.key);
        }
        last
    }
}

impl Drop for Waiter {
    fn drop(&mut self) {
        self.release();
    }
}

/// Jobs for `needs` of a resolution: runtimes into `<root>/<dest>`, models into their
/// configured directory (relative ones under `root`, the config's data root). The wanted ORT flavor is marked active
/// once installed (see [`super::resolve::Resolution::ort_activation`]).
pub fn jobs_for(
    resolution: &super::resolve::Resolution,
    needs: &[super::resolve::Need],
    root: &Path,
) -> Vec<Job> {
    needs
        .iter()
        .map(|n| {
            let mut job = match &n.model_dir {
                // Relative model dirs live under the data root (`download_dir`, else the exe dir).
                Some(dir) if dir.is_absolute() => Job::into_dir(n.resource, dir.clone()),
                Some(dir) => Job::into_dir(n.resource, root.join(dir)),
                None => Job::new(n.resource, root),
            };
            job.activate_ort =
                n.resource.flavor().is_some() && n.resource.flavor() == resolution.ort_activation();
            job
        })
        .collect()
}

/// Mark the resolution's wanted ORT flavor active when it is already installed under `root`
/// (no download needed): its manifest names it and its files are intact ([`install_damage`]; a
/// damaged flavor is downloaded again, never marked active). Returns the flavor marked.
pub fn apply_ort_activation(
    resolution: &super::resolve::Resolution,
    root: &Path,
) -> Result<Option<super::catalog::Flavor>> {
    let Some(f) = resolution.ort_activation() else {
        return Ok(None);
    };
    let dir = root.join(f.dest());
    let manifest = dir.join(MANIFEST_FILE);
    if read_manifest(&manifest).is_some_and(|m| m.id == f.resource_id())
        && install_damage(&manifest, &dir).is_none()
    {
        let ort_root = root.join(crate::backend::libs::ORT_DIR_NAME);
        crate::backend::libs::write_active_flavor(&ort_root, f.as_str())
            .with_context(|| format!("marking {f} active in {}", ort_root.display()))?;
        return Ok(Some(f));
    }
    Ok(None)
}

/// [`install_each`], an error when any job is not installed.
pub fn install_all(opts: ManagerOptions, jobs: Vec<Job>) -> Result<Vec<Status>> {
    let (statuses, end) = install_each(opts, jobs);
    end.map(|()| statuses)
}

/// Install `jobs` now (CLI): one manager, no retries, wait for all. What became of each, and an
/// error that lists every job that is not installed (`not_installed`), for the caller to return when
/// it is done with the others.
pub fn install_each(opts: ManagerOptions, jobs: Vec<Job>) -> (Vec<Status>, Result<()>) {
    let manager = Manager::start(ManagerOptions {
        retry: false,
        ..opts
    });
    let keys: Vec<String> = jobs.into_iter().map(|j| manager.enqueue(j)).collect();
    let statuses = manager.wait(&keys, None);
    manager.shutdown();
    let failed = not_installed(&keys, &statuses);
    let end = if failed.is_empty() {
        Ok(())
    } else {
        Err(anyhow!(
            "{} (after a network error, check the connection and the proxy; then run the command \
             again: interrupted downloads resume)",
            failed.join("; ")
        ))
    };
    (statuses, end)
}

/// One line per key of `keys` that `statuses` (a [`Manager::wait`]) does not show installed:
/// failed, still queued or downloading (a wait ends early when the worker dies, before its jobs
/// are marked failed), or missing. Only "installed" is success (QA-080: a worker that died could
/// otherwise make a `fetch` report success with nothing installed).
fn not_installed(keys: &[String], statuses: &[Status]) -> Vec<String> {
    keys.iter()
        .filter_map(|k| match statuses.iter().find(|s| &s.key == k) {
            None => Some(format!(
                "{k}: never started (the download worker stopped; see the log)"
            )),
            Some(s) => match &s.state {
                State::Installed => None,
                State::Failed { error, .. } => Some(format!("{}: {error}", s.id)),
                other => Some(format!(
                    "{}: {} when the download worker stopped (see the log)",
                    s.id,
                    other.describe()
                )),
            },
        })
        .collect()
}

mod in_use;
mod leftovers;
mod progress;
mod worker;

#[cfg(test)]
pub(crate) use in_use::{Placed, place};
pub(crate) use in_use::{apply_pending, next_start, to_use, waits_for_next_start};
pub use in_use::{before_load, pending_dir, staged_version};
pub(crate) use leftovers::{recover_missing, runtime_targets, set_aside_name, sweep_stale};
pub use progress::*;
pub use worker::*;

#[cfg(test)]
mod not_installed_tests {
    use super::*;

    fn status(key: &str, id: &'static str, state: State) -> Status {
        Status {
            key: key.into(),
            id,
            title: id,
            size: 0,
            target: PathBuf::from("t"),
            state,
        }
    }

    /// QA-080: a wait that ended because the worker died returns jobs still queued or
    /// downloading (and none for a key it never saw); `install_all` fails on each of them, not
    /// only on the ones marked failed.
    #[test]
    fn a_job_the_worker_did_not_finish_is_a_failure() {
        let keys: Vec<String> = ["a@t", "b@t", "c@t", "d@t"].map(String::from).to_vec();
        let statuses = vec![
            status("a@t", "a", State::Installed),
            status(
                "b@t",
                "b",
                State::Downloading {
                    bytes: 5_000_000,
                    total: 10_000_000,
                },
            ),
            status(
                "c@t",
                "c",
                State::Failed {
                    error: "HTTP 404".into(),
                    retry_at: None,
                    attempts: 1,
                },
            ),
        ];
        let failed = not_installed(&keys, &statuses);
        assert_eq!(failed.len(), 3, "{failed:?}");
        assert!(failed[0].starts_with("b: downloading 50%"), "{failed:?}");
        assert_eq!(failed[1], "c: HTTP 404");
        assert!(failed[2].starts_with("d@t: never started"), "{failed:?}");
        let done = vec![status("a@t", "a", State::Installed)];
        assert!(not_installed(&keys[..1], &done).is_empty());
    }
}

/// The texts of a download's state: [`State::describe`] (resource rows), [`State::describe_for`]
/// (model states) and [`retry_in`], which both describes and the resource rows share.
#[cfg(test)]
mod describe_tests {
    use super::*;

    fn failed(retry_at: Option<u64>) -> State {
        State::Failed {
            error: "HTTP 404".into(),
            retry_at,
            attempts: 2,
        }
    }

    #[test]
    fn every_state_reads_the_same_in_both_texts() {
        let dl = State::Downloading {
            bytes: 18_500_000,
            total: 44_000_001,
        };
        assert_eq!(dl.describe(), "downloading 42% (18/45 MB)");
        assert_eq!(
            dl.describe_for("OpenVINO runtime"),
            "downloading OpenVINO runtime 42% (18/45 MB)"
        );
        let empty = State::Downloading { bytes: 0, total: 0 };
        assert_eq!(empty.describe(), "downloading 0% (0/0 MB)");
        let t = "OpenVINO runtime";
        let cases = [
            (
                State::Queued,
                "queued",
                "waiting to download OpenVINO runtime",
            ),
            (State::Verifying, "verifying", "verifying OpenVINO runtime"),
            (
                State::Extracting,
                "extracting",
                "installing OpenVINO runtime",
            ),
            (State::Installed, "installed", "OpenVINO runtime installed"),
            (
                failed(None),
                "failed: HTTP 404",
                "download of OpenVINO runtime failed: HTTP 404",
            ),
            // A retry that is due (or past) has no countdown, in either text.
            (
                failed(Some(1)),
                "failed: HTTP 404",
                "download of OpenVINO runtime failed; retrying",
            ),
        ];
        for (state, plain, named) in cases {
            assert_eq!(state.describe(), plain, "{state:?}");
            assert_eq!(state.describe_for(t), named, "{state:?}");
        }
        let later = failed(Some(unix_now() + 3600));
        let text = later.describe();
        assert!(
            text.starts_with("failed: HTTP 404 (retrying in 3"),
            "{text}"
        );
        assert!(text.ends_with(" s)"), "{text}");
        let text = later.describe_for(t);
        assert!(
            text.starts_with("download of OpenVINO runtime failed; retrying in 3"),
            "{text}"
        );
    }

    #[test]
    fn a_retry_counts_down_and_is_gone_once_due() {
        assert_eq!(retry_in_at(Some(100), 40), Some(60));
        assert_eq!(retry_in_at(Some(100), 99), Some(1));
        assert_eq!(retry_in_at(Some(100), 100), None);
        assert_eq!(retry_in_at(Some(5), 100), None);
        assert_eq!(retry_in_at(None, 100), None);
    }

    /// Percent through [`percent`]: never above 100, even for a server that sent more than it
    /// announced.
    #[test]
    fn the_download_text_caps_at_one_hundred_percent() {
        assert_eq!(downloading_text(2_000_000, 1_000_000), "100% (2/1 MB)");
        assert_eq!(downloading_text(999_999, 1_000_000), "99% (0/1 MB)");
    }
}
