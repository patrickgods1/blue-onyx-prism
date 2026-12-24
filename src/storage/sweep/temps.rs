//! The leftovers that carry no job's marker: temporary files of atomic writes and hard-link probes
//! (matched by exact name, at least [`TEMP_MIN_AGE`] old), the cache folders
//! ([`super::super::caches`] decides which), and `tools/uv-cache` (at least [`UV_CACHE_MIN_AGE`]
//! old, removed only under the model export's lock, [`try_export_lock`]).

use super::super::{Removed, caches, remove_counted};
use super::Settings;
use std::path::Path;
use std::time::{Duration, SystemTime};

/// Name prefix of the hard-link probe files ([`crate::training::preflight`], the dataset check's
/// placement): made in folders the sweep owns, so one a crash left is removed after
/// [`TEMP_MIN_AGE`].
pub const LINK_PROBE_PREFIX: &str = ".bop-link-probe-";

/// How old a temporary file must be before [`sweep_temp_files`] removes it: an atomic write lives
/// for milliseconds, so one this old was left by a crash, a kill or a full disk.
pub const TEMP_MIN_AGE: Duration = Duration::from_secs(60 * 60);

/// Whether `name` in one of [`Settings::temp_dirs`] is a temporary file of an atomic write:
/// the [`crate::fsx::is_temp_name`] shape, or one of the `legacy` fixed names.
pub fn is_leftover_temp(name: &str, legacy: &[String]) -> bool {
    crate::fsx::is_temp_name(name) || legacy.iter().any(|l| l == name)
}

/// Remove the temporary files of atomic writes that a crash, a kill or a full disk left in
/// [`Settings::temp_dirs`]: regular files only, of the exact shapes [`is_leftover_temp`]
/// accepts, last modified at least [`TEMP_MIN_AGE`] before `now` (a write in progress is never
/// that old).
pub fn sweep_temp_files(s: &Settings, now: SystemTime, out: &mut Vec<Removed>) {
    temp_files_until(s, now, out, &|| false);
}

/// [`sweep_temp_files`], asking `stop` before each file.
pub(super) fn temp_files_until(
    s: &Settings,
    now: SystemTime,
    out: &mut Vec<Removed>,
    stop: &dyn Fn() -> bool,
) {
    let legacy = s.legacy_temp_names();
    for dir in s.temp_dirs() {
        let done = old_files_in(
            &dir,
            now,
            &|name| is_leftover_temp(name, &legacy),
            "temporary file of a write a crash cut off",
            out,
            stop,
        );
        if !done {
            return;
        }
    }
}

/// Whether `name` is a hard-link probe's ([`LINK_PROBE_PREFIX`] and something after it).
pub fn is_link_probe(name: &str) -> bool {
    name.len() > LINK_PROBE_PREFIX.len() && name.starts_with(LINK_PROBE_PREFIX)
}

/// Remove the hard-link probes a crash left between their link and unlink in
/// [`Settings::link_probe_dirs`]: regular files named [`is_link_probe`], at least
/// [`TEMP_MIN_AGE`] old (a probe lives for microseconds). A probe is a second name of a frame:
/// removing it frees nothing but lets the frame's own deletion free its bytes.
pub fn sweep_link_probes(s: &Settings, now: SystemTime, out: &mut Vec<Removed>) {
    link_probes_until(s, now, out, &|| false);
}

/// [`sweep_link_probes`], asking `stop` before each file.
pub(super) fn link_probes_until(
    s: &Settings,
    now: SystemTime,
    out: &mut Vec<Removed>,
    stop: &dyn Fn() -> bool,
) {
    for dir in s.link_probe_dirs() {
        let done = old_files_in(
            &dir,
            now,
            &is_link_probe,
            "hard-link probe a crash left (a second name of a frame)",
            out,
            stop,
        );
        if !done {
            return;
        }
    }
}

/// Whether `p` was last modified at least [`TEMP_MIN_AGE`] before `now` (False when unknown).
pub(super) fn old_enough(p: &Path, now: SystemTime) -> bool {
    std::fs::symlink_metadata(p)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|m| now.duration_since(m).ok())
        .is_some_and(|age| age >= TEMP_MIN_AGE)
}

/// Remove the regular files directly in `dir` (never a folder or a link's target) whose name
/// `wanted` accepts and that are at least [`TEMP_MIN_AGE`] old. False when `stop` ended it.
fn old_files_in(
    dir: &Path,
    now: SystemTime,
    wanted: &dyn Fn(&str) -> bool,
    why: &str,
    out: &mut Vec<Removed>,
    stop: &dyn Fn() -> bool,
) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return true;
    };
    for e in rd.flatten() {
        if stop() {
            return false;
        }
        if !e.file_name().to_str().is_some_and(wanted) {
            continue;
        }
        let p = e.path();
        let is_file = std::fs::symlink_metadata(&p).is_ok_and(|m| m.is_file());
        if is_file && old_enough(&p, now) {
            remove_counted(&p, why, out);
        }
    }
    true
}

/// Unused cache folders and the CoreML orphans.
pub fn sweep_caches(s: &Settings, now: SystemTime, out: &mut Vec<Removed>) {
    sweep_caches_until(s, now, out, &|| false);
}

/// [`sweep_caches`], asking `stop` between its two steps.
pub(super) fn sweep_caches_until(
    s: &Settings,
    now: SystemTime,
    out: &mut Vec<Removed>,
    stop: &dyn Fn() -> bool,
) {
    let Some(root) = s.cache_root() else { return };
    caches::sweep_unused(&root, now, out);
    if !stop() {
        caches::sweep_compiled(&root, &s.model_files(), now, out);
    }
    let coreml = root.join("coreml");
    if coreml.is_dir() && !stop() {
        caches::sweep_coreml(&coreml, &s.model_files(), now, out);
    }
}

/// How long `tools/uv-cache` stays after its newest top-level entry last changed before the
/// sweep removes it: a retry of a failed setup within a day resumes from the wheels it holds.
pub const UV_CACHE_MIN_AGE: Duration = Duration::from_secs(24 * 60 * 60);

/// `tools/.model-export.lock` held by this process for a removal under `tools/`: unlocked when
/// dropped (a child forked by another thread may share the descriptor until it execs, so closing
/// alone could leave the lock held for that moment).
pub(in crate::storage) struct ExportLockHeld(std::fs::File);

impl Drop for ExportLockHeld {
    fn drop(&mut self) {
        let _ = fs4::FileExt::unlock(&self.0);
    }
}

/// Take the export lock of `paths` (in an existing `tools/` folder; the lock file is created
/// there like the export creates it, never deleted) without waiting past `grace` (a lock dropped
/// a moment ago may still look held, [`crate::resources::export::train::LOCK_GRACE`]). None while
/// an export or a training environment setup holds it, or when there is no `tools/` folder.
///
/// Only this lock, not `tools/.train.lock`: every uv run holds the export lock (an export's
/// stages and a training setup's `prepare_env`), while a training
/// run, which never runs uv, takes the training lock without waiting and would fail if a sweep
/// held it during a long removal.
pub(in crate::storage) fn try_export_lock(
    paths: &crate::resources::export::Paths,
    grace: Duration,
) -> std::io::Result<Option<ExportLockHeld>> {
    if !paths.tools.is_dir() {
        return Ok(None);
    }
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(paths.lock_file())?;
    let waited = crate::fsx::lock_wait_with(
        &file,
        crate::fsx::LockKind::Exclusive,
        crate::fsx::deadline_after(grace),
        crate::fsx::Pauses::fixed(Duration::from_millis(20)),
        || true,
    )?;
    Ok((waited == crate::fsx::Waited::Held).then_some(ExportLockHeld(file)))
}

/// The newest modification time of `dir` and its top-level entries (None when `dir` is missing).
fn newest_top_level(dir: &Path) -> Option<SystemTime> {
    let own = std::fs::symlink_metadata(dir).ok()?.modified().ok();
    let entries = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| std::fs::symlink_metadata(e.path()).ok()?.modified().ok());
    own.into_iter().chain(entries).max()
}

/// Why the uv cache was not removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UvCacheKept {
    /// There is none.
    Missing,
    /// Changed less than the minimum age ago.
    Fresh,
    /// An export or a training environment setup holds the export lock (its uv may be filling
    /// the cache), with the message to show.
    Busy(String),
    /// The removal failed (logged by [`super::super::remove_counted`]).
    Failed,
}

/// Remove `tools/uv-cache` of `paths` when it is at least `min_age` old by
/// [`newest_top_level`] (None = whatever its age, the Storage card's Clear) and the export lock
/// is free ([`try_export_lock`]); recorded in `out`.
pub fn remove_uv_cache(
    paths: &crate::resources::export::Paths,
    min_age: Option<Duration>,
    now: SystemTime,
    why: &str,
    out: &mut Vec<Removed>,
) -> Result<(), UvCacheKept> {
    let dir = &paths.uv_cache;
    if !std::fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        return Err(UvCacheKept::Missing);
    }
    if let Some(min) = min_age {
        let old = newest_top_level(dir)
            .and_then(|t| now.duration_since(t).ok())
            .is_some_and(|age| age >= min);
        if !old {
            return Err(UvCacheKept::Fresh);
        }
    }
    let busy = || {
        UvCacheKept::Busy(format!(
            "an export or a training environment setup is running (in this service or a \
             `blue-onyx-prism fetch` / `train` command) and holds {}; its uv may be using {}. \
             Wait for it to finish, then clear again",
            paths.lock_file().display(),
            dir.display()
        ))
    };
    let _held = match try_export_lock(paths, crate::resources::export::train::LOCK_GRACE) {
        Ok(Some(h)) => h,
        Ok(None) => return Err(busy()),
        Err(e) => {
            tracing::debug!("storage: locking {}: {e}", paths.lock_file().display());
            return Err(busy());
        }
    };
    if remove_counted(dir, why, out) {
        Ok(())
    } else {
        Err(UvCacheKept::Failed)
    }
}

/// The sweep's step for `tools/uv-cache` (see the docs of [`super`]): removed once
/// [`UV_CACHE_MIN_AGE`] old while no export or training setup holds the export lock.
pub fn sweep_uv_cache(s: &Settings, now: SystemTime, out: &mut Vec<Removed>) {
    let paths = crate::resources::export::Paths::for_config(s.config());
    if let Err(UvCacheKept::Busy(why)) = remove_uv_cache(
        &paths,
        Some(UV_CACHE_MIN_AGE),
        now,
        "uv package cache a failed or cancelled environment setup left (rebuildable)",
        out,
    ) {
        tracing::debug!("storage: kept the uv cache for now: {why}");
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
