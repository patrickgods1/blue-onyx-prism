//! Download leftovers (audit 2026-11, phase 2): what an interrupted install left beside the places
//! downloads write, removed, or put back, only while this process holds the download lock
//! (`<root>/.downloads.lock`), so nothing another process is installing is touched. Runs from the
//! storage sweep (startup and daily, [`sweep_stale`]) and when a download thread starts
//! ([`clean`]); skipped (debug log) while another process downloads.
//!
//! Where it looks (never the whole data root, so dataset day folders are never listed):
//! `<root>/.downloads`, the folder of every catalog destination and its parent, one level below
//! each destination (`tools/export-weights/<name>/`, `bench/<set>/`, ...), and the configured
//! model folders (`models_dir` and every model entry's folder, which may lie outside the root).
//! Every name is tested before anything is read about the entry.
//!
//! What it does, by exact name shape:
//! - `<file>.partial` files untouched for [`STALE_PARTIAL_AGE`]: a download nobody resumed.
//! - `.<name>.staging` folders untouched for [`STALE_STAGING_AGE`]: an extraction that stopped.
//!   Only that shape: `.<name>.train-staging` (a training run), `.<name>.export-staging` (a model
//!   export), `.<name>.in-use` and `.<name>.pending` (a staged update, see `in_use`) never match.
//! - `.<name>.old-<pid>` folders (an install set aside by `swap_owned`, whose rename keeps the old
//!   folder's own time, so no age test means anything here), of another process, and while no
//!   swap can run (`in_use::ExclusiveUse`, the lock `apply_staged` swaps under, is free, or this
//!   process has `<name>` loaded, whose shared lock keeps every swap out): deleted when `<name>` holds an intact install (the swap finished); when `<name>` is missing
//!   (a crash between the swap's two renames), the complete update beside it (`.<name>.pending`,
//!   else `.<name>.staging`, the catalog's version first) is moved in, else the set-aside install
//!   is renamed back. Never both copies lost (RA resources-10).
//! - Manifest temps (`.installed.json.tmp`, `.<model>.installed.json.tmp`) of a manifest write
//!   that a crash cut off, after [`STALE_STAGING_AGE`]; an exported model's temp is the export's
//!   (`export::sweep_leftovers`).
//! - In `.downloads/`, verified archives (kept after a failed extraction) untouched for
//!   [`STALE_PARTIAL_AGE`] whose resource is installed at that version or that no current catalog
//!   part names (an old pin). An archive kept on purpose (`keep_downloads`, `setup-* --keep-archive`)
//!   has a [`KEEP_SUFFIX`] marker beside it and stays.

use super::in_use::{ExclusiveUse, loaded_here, lock_path, pending_dir};
use super::*;
use crate::resources::catalog;
use crate::storage::{Removed, remove_counted};

/// `.partial` files not touched for this long are leftovers of a download nobody resumed.
pub(crate) const STALE_PARTIAL_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);
/// Staging directories (`.<name>.staging`) and manifest temps not touched for this long belong to
/// an interrupted install (a live one holds the download lock, which the cleanup takes first; the
/// age is a second guard for a process using another download root).
pub(crate) const STALE_STAGING_AGE: Duration = Duration::from_secs(60 * 60);
/// Suffix of the marker beside an archive in `.downloads/` kept on purpose (`keep_downloads`).
pub(crate) const KEEP_SUFFIX: &str = ".keep";
/// How deep below a destination the cleanup looks (`<dest>/<name>/x.partial`).
const DEST_DEPTH: usize = 1;

/// `.<stem>.staging` (non-empty stem): an install's extraction folder.
pub(super) fn staging_stem(name: &str) -> Option<&str> {
    name.strip_prefix('.')?
        .strip_suffix(".staging")
        .filter(|s| !s.is_empty())
}

/// `<parent>/.<name>.<what>` beside `target` (same volume, so renames are atomic; nothing is
/// created). None when `target` has no file name.
pub(super) fn sibling(target: &Path, what: &str) -> Option<PathBuf> {
    let name = target.file_name()?.to_string_lossy();
    Some(target.with_file_name(format!(".{name}.{what}")))
}

/// `<parent>/.<name>.old-<pid>`: where this process sets `target` aside before it renames the
/// replacement in ([`set_aside_name`] reads the name).
pub(crate) fn set_aside_path(target: &Path) -> Option<PathBuf> {
    sibling(target, &format!("old-{}", std::process::id()))
}

/// `.<stem>.old-<pid>` (non-empty stem, all-digit pid): something an install set aside
/// ([`set_aside_path`]: `swap_owned` folders, the export's `InstallTx` files).
pub(crate) fn set_aside_name(name: &str) -> Option<(&str, u32)> {
    let (stem, pid) = name.strip_prefix('.')?.rsplit_once(".old-")?;
    if stem.is_empty() || pid.is_empty() || !pid.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((stem, pid.parse().ok()?))
}

/// The temp of a manifest write (`.installed.json.tmp`: Some(""), `.<model>.installed.json.tmp`:
/// Some(model)).
pub(crate) fn manifest_temp_of(name: &str) -> Option<&str> {
    let rest = name.strip_suffix(".installed.json.tmp")?;
    if rest.is_empty() {
        return Some("");
    }
    rest.strip_prefix('.').filter(|s| !s.is_empty())
}

/// The marker that keeps `archive` in `.downloads/` ([`KEEP_SUFFIX`]).
pub(super) fn keep_marker(archive: &Path) -> PathBuf {
    let mut name = archive.file_name().unwrap_or_default().to_os_string();
    name.push(KEEP_SUFFIX);
    archive.with_file_name(name)
}

/// Write the marker at `keep` ([`keep_marker`]), an empty file of our own.
pub(super) fn write_keep_marker(keep: &Path) -> std::io::Result<()> {
    crate::private_dir::nofollow::create_new(keep).map(drop)
}

/// The storage sweep's part: [`clean`] of `config`'s data root, with the model folders of the
/// config (`models_dir` and every entry's folder) as extra places to look.
pub(crate) fn sweep_stale(
    config: &crate::config::Config,
    out: &mut Vec<Removed>,
    stop: &dyn Fn() -> bool,
) {
    let mut models = vec![config.data_path(&config.models_dir)];
    models.extend(
        config
            .models
            .iter()
            .filter_map(|m| config.data_path(&m.path).parent().map(Path::to_path_buf)),
    );
    clean(&config.data_root(), &models, SystemTime::now(), out, stop);
}

/// Clean the download leftovers of `root` and `models_dirs` (see the module docs), asking `stop`
/// between items. False (nothing looked at) when another process holds the download lock or the
/// root does not exist.
pub(crate) fn clean(
    root: &Path,
    models_dirs: &[PathBuf],
    now: SystemTime,
    out: &mut Vec<Removed>,
    stop: &dyn Fn() -> bool,
) -> bool {
    if !root.is_dir() {
        return false;
    }
    let _lock = match DownloadLock::try_acquire(root) {
        Ok(Some(l)) => l,
        Ok(None) => {
            tracing::debug!(
                "download cleanup skipped: another process holds {} (it is downloading); the \
                 next sweep tries again",
                root.join(LOCK_FILE).display()
            );
            return false;
        }
        Err(e) => {
            tracing::debug!("download cleanup skipped: {e:#}");
            return false;
        }
    };
    let before = out.len();
    let export_names: Vec<&'static str> = catalog::EXPORT_MODELS
        .iter()
        .filter_map(Resource::model_name)
        .collect();
    let mut walk = Walk {
        now,
        stop,
        seen: HashSet::new(),
        export_names,
    };
    for (dir, depth) in places(root, models_dirs) {
        if stop() {
            break;
        }
        walk.dir(&dir, 0, depth, out);
    }
    if !stop() {
        superseded_archives(root, now, out, stop);
    }
    let removed = out.len().saturating_sub(before);
    if removed > 0 {
        tracing::info!(
            "download cleanup: removed {removed} leftover(s) of interrupted downloads under {}",
            root.display()
        );
    }
    true
}

/// Every resource whose download may leave something behind (the catalog of every platform, the
/// training and auto-label weights, the import datasets).
fn resources() -> impl Iterator<Item = &'static Resource> {
    catalog::all()
        .chain(catalog::TRAIN_BASE_WEIGHTS)
        .chain(catalog::AUTOLABEL_WEIGHTS)
        .chain(catalog::IMPORT_DATASETS)
        .chain(catalog::lila_night())
}

/// The folders to look in, with how deep below each (see the module docs).
fn places(root: &Path, models_dirs: &[PathBuf]) -> Vec<(PathBuf, usize)> {
    let mut v: BTreeMap<PathBuf, usize> = BTreeMap::new();
    let mut add = |p: PathBuf, depth: usize| {
        let e = v.entry(p).or_insert(depth);
        *e = (*e).max(depth);
    };
    add(root.to_path_buf(), 0);
    add(root.join(DOWNLOADS_DIR), 0);
    for r in resources() {
        let dest = root.join(r.dest);
        if let Some(parent) = dest.parent() {
            add(parent.to_path_buf(), 0);
        }
        add(dest, DEST_DEPTH);
    }
    add(
        root.join(crate::resources::export::TOOLS_DIR)
            .join("export-weights"),
        DEST_DEPTH,
    );
    for m in models_dirs {
        add(m.clone(), 0);
    }
    v.into_iter().collect()
}

struct Walk<'a> {
    now: SystemTime,
    stop: &'a dyn Fn() -> bool,
    /// Folders listed already (a destination inside another one's reach).
    seen: HashSet<PathBuf>,
    /// Exported models' names: their manifest temps are the export's.
    export_names: Vec<&'static str>,
}

impl Walk<'_> {
    fn dir(&mut self, dir: &Path, depth: usize, max: usize, out: &mut Vec<Removed>) {
        if !self.seen.insert(dir.to_path_buf()) {
            return;
        }
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for ent in rd.flatten() {
            if (self.stop)() {
                return;
            }
            let name = ent.file_name();
            let Some(name) = name.to_str() else { continue };
            // The name first: only a name of ours costs a look at the entry.
            let partial = name.len() > ".partial".len() && name.ends_with(".partial");
            let temp = manifest_temp_of(name).filter(|m| !self.export_names.contains(m));
            let staging = staging_stem(name).is_some();
            let aside = set_aside_name(name);
            let deeper = depth < max && !name.starts_with('.');
            if !(partial || temp.is_some() || staging || aside.is_some() || deeper) {
                continue;
            }
            let Ok(ft) = ent.file_type() else { continue };
            let path = ent.path();
            if ft.is_file() {
                if partial && older(&path, self.now, STALE_PARTIAL_AGE) {
                    remove_counted(&path, "partial download nobody resumed for a week", out);
                } else if temp.is_some() && older(&path, self.now, STALE_STAGING_AGE) {
                    remove_counted(&path, "manifest temp of an install a crash cut off", out);
                }
            } else if ft.is_dir() {
                if staging {
                    if older(&path, self.now, STALE_STAGING_AGE) {
                        remove_counted(&path, "extraction folder of an interrupted install", out);
                    }
                } else if let Some((stem, pid)) = aside {
                    settle_set_aside(&path, stem, pid, out);
                } else if deeper {
                    self.dir(&path, depth + 1, max, out);
                }
            }
        }
    }
}

/// Last modified at least `age` before `now` (false when unknown).
fn older(p: &Path, now: SystemTime, age: Duration) -> bool {
    std::fs::symlink_metadata(p)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|m| now.duration_since(m).ok())
        .is_some_and(|d| d >= age)
}

/// The manifest of the install in `dir`, when the files it lists are intact.
fn intact(dir: &Path) -> Option<Manifest> {
    let path = dir.join(MANIFEST_FILE);
    read_manifest(&path).filter(|_| install_damage(&path, dir).is_none())
}

/// Deal with the set-aside install `old` (`.<stem>.old-<pid>`) of `<parent>/<stem>`; the caller
/// holds the download lock (see the module docs). Nothing in a run whose folders are checked
/// (S1d, an elevated command: `recover_missing`, the manager's and the sweep's `clean`): the
/// folder above may let others plant one after the preflight; the next ordinary start settles it.
fn settle_set_aside(old: &Path, stem: &str, pid: u32, out: &mut Vec<Removed>) {
    if pid == std::process::id() || crate::backend::load_guard::checks_folders() {
        return;
    }
    let target = old.with_file_name(stem);
    // A runtime that another process loads is swapped under its in-use lock, without the download
    // lock (`in_use::apply_staged`): that lock too. No lock file = never loaded, never swapped so.
    // Loaded by this process (its shared lock is held): no swap can run either.
    let here = loaded_here(&target);
    let _exclusive = if !here && lock_path(&target).is_some_and(|p| p.exists()) {
        match ExclusiveUse::try_take(&target) {
            Ok(Some(x)) => Some(x),
            Ok(None) => {
                tracing::debug!(
                    "{}: {} is in use by a running process; left for a later sweep",
                    old.display(),
                    target.display()
                );
                return;
            }
            Err(e) => {
                tracing::debug!("{}: no in-use lock: {e}", target.display());
                return;
            }
        }
    } else {
        None
    };
    if std::fs::symlink_metadata(&target).is_ok() {
        if intact(&target).is_some() {
            remove_counted(
                old,
                "previous install an update set aside; the update is in place",
                out,
            );
        } else {
            tracing::info!(
                "keeping {}: {} has no intact install of ours beside it, so it is not provably \
                 superseded; delete it by hand once {} works",
                old.display(),
                target.display(),
                target.display()
            );
        }
        return;
    }
    restore(old, &target, out);
}

/// `<target>` is missing and `old` holds what was there before a swap that a crash cut between
/// its two renames: move the complete update in, else `old` back (see the module docs).
fn restore(old: &Path, target: &Path, out: &mut Vec<Removed>) {
    let previous = intact(old);
    let current_version = |id: &str| resources().find(|r| r.id == id).map(|r| r.version);
    let update = [pending_dir(target), sibling(target, "staging")]
        .into_iter()
        .flatten()
        .filter_map(|d| intact(&d).map(|m| (d, m)))
        .filter(|(_, m)| previous.as_ref().is_none_or(|p| p.id == m.id))
        .min_by_key(|(_, m)| current_version(&m.id) != Some(m.version.as_str()));
    if let Some((dir, m)) = update {
        match crate::fsx::rename_waiting(&dir, target) {
            Ok(()) => {
                tracing::warn!(
                    "{} {} was being swapped in when the process stopped; finished the swap \
                     from {}",
                    m.id,
                    m.version,
                    dir.display()
                );
                remove_counted(
                    old,
                    "previous install set aside by an update that a crash cut off; the update \
                     is in place now",
                    out,
                );
            }
            Err(e) => tracing::warn!(
                "{} is missing after an interrupted update and moving {} there failed: {e}; the \
                 next sweep tries again (or rename it by hand)",
                target.display(),
                dir.display()
            ),
        }
        return;
    }
    let Some(m) = previous else {
        tracing::info!(
            "keeping {}: {} is missing, but it holds no intact install to put back; delete it by \
             hand if it is not needed",
            old.display(),
            target.display()
        );
        return;
    };
    match crate::fsx::rename_waiting(old, target) {
        Ok(()) => tracing::warn!(
            "{} was missing after an update that a crash cut off; restored {} {} from {}",
            target.display(),
            m.id,
            m.version,
            old.display()
        ),
        Err(e) => tracing::warn!(
            "{} is missing after an interrupted update and restoring it from {} failed: {e}; \
             the next sweep tries again (or rename it back by hand)",
            target.display(),
            old.display()
        ),
    }
}

/// Restore a runtime install that is missing after a swap a crash cut between its two renames
/// (RA resources-10; see the module docs): `target` is `<root>/<dest>` of a runtime. Takes the
/// download lock (skipped while another process holds it). True when `target` exists afterwards.
/// A run whose folders are checked (S1d, elevated) returns before it takes the lock, makes `root`
/// or writes anything: `root` may come from a manifest the service's account can plant
/// (`in_use`), and the next ordinary start settles the set-aside install.
pub(crate) fn recover_missing(root: &Path, target: &Path) -> bool {
    if std::fs::symlink_metadata(target).is_ok() {
        return true;
    }
    if crate::backend::load_guard::checks_folders() {
        return false;
    }
    let Some(parent) = target.parent() else {
        return false;
    };
    let Some(name) = target.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let Ok(rd) = std::fs::read_dir(parent) else {
        return false;
    };
    let mut aside: Vec<(PathBuf, u32)> = rd
        .flatten()
        .filter_map(|e| {
            let n = e.file_name();
            let (stem, pid) = set_aside_name(n.to_str()?)?;
            (stem == name && e.file_type().is_ok_and(|t| t.is_dir())).then(|| (e.path(), pid))
        })
        .collect();
    if aside.is_empty() {
        return false;
    }
    if !root.is_dir() {
        return false;
    }
    let Ok(Some(_lock)) = DownloadLock::try_acquire(root) else {
        tracing::debug!(
            "{} is missing beside a set-aside install; another process downloads, left for later",
            target.display()
        );
        return false;
    };
    // Newest last: the most recent swap is the one that was cut.
    aside.sort_by_key(|(p, _)| std::fs::symlink_metadata(p).and_then(|m| m.modified()).ok());
    let mut out = Vec::new();
    for (old, pid) in aside.into_iter().rev() {
        settle_set_aside(&old, name, pid, &mut out);
        if std::fs::symlink_metadata(target).is_ok() {
            return true;
        }
    }
    false
}

/// The runtime install folders under `root` this program downloads into (OpenVINO, each ONNX
/// Runtime flavor, the CUDA libraries).
pub(crate) fn runtime_targets(root: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = resources()
        .filter(|r| r.kind.is_runtime())
        .map(|r| root.join(r.dest))
        .collect();
    v.sort();
    v.dedup();
    v
}

/// The download root of the runtime install `target` of resource `id` (`target` minus the
/// resource's destination), when `target` is where the catalog puts it.
pub(super) fn root_of(target: &Path, id: &str) -> Option<PathBuf> {
    let dest = Path::new(resources().find(|r| r.id == id)?.dest);
    if !target.ends_with(dest) {
        return None;
    }
    target
        .ancestors()
        .nth(dest.components().count())
        .map(Path::to_path_buf)
}

/// The verified archives in `<root>/.downloads` that nothing needs any more (see the module docs).
fn superseded_archives(
    root: &Path,
    now: SystemTime,
    out: &mut Vec<Removed>,
    stop: &dyn Fn() -> bool,
) {
    let dir = root.join(DOWNLOADS_DIR);
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return;
    };
    for ent in rd.flatten() {
        if stop() {
            return;
        }
        let name = ent.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.ends_with(".partial") || name.starts_with('.') {
            continue;
        }
        let path = ent.path();
        if !ent.file_type().is_ok_and(|t| t.is_file()) {
            continue;
        }
        if let Some(archive) = name.strip_suffix(KEEP_SUFFIX) {
            // A marker whose archive went (deleted by hand): nothing left to keep.
            if !archive.is_empty() && std::fs::symlink_metadata(dir.join(archive)).is_err() {
                let _ = std::fs::remove_file(&path);
            }
            continue;
        }
        if keep_marker(&path).exists() || !older(&path, now, STALE_PARTIAL_AGE) {
            continue;
        }
        let owners: Vec<&'static Resource> = resources()
            .filter(|r| r.parts.iter().any(|p| p.file_name == name))
            .collect();
        if owners.is_empty() {
            remove_counted(
                &path,
                "downloaded archive of a version no current release pins",
                out,
            );
        } else if owners.iter().any(|r| is_installed(r, &root.join(r.dest))) {
            remove_counted(
                &path,
                "downloaded archive of a version that is installed already",
                out,
            );
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
