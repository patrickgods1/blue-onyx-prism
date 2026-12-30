//! Model-export leftovers swept by the storage sweep (audit 2026-11, phase 2, RA resources-2):
//! what a crashed or killed export left in the models folder and under `tools/`.
//!
//! - `.<name>.export-staging` folders: an export holds its staging folder busy
//!   ([`crate::storage::busy`]) for its whole run, so one whose marker is unlocked belongs to a
//!   crashed export and is removed. One without a marker (an export of a version before the
//!   markers, or one whose own removal failed) is removed only while this sweep holds the export
//!   lock: every export, of any version, holds that lock from before it creates its staging
//!   folder to after it removes it, so with the lock in hand no export is running.
//! - With the export lock held (`tools/.model-export.lock`, without waiting; a training
//!   environment setup holds it too, and the sweep then skips this part):
//!   - every folder in `tools/export-work/` (an export's intermediate files; the script file
//!     there is rewritten by each run and stays);
//!   - `.<file>.old-<pid>` files of another process beside an exported model's `.onnx` / `.yaml`
//!     (set aside by the install step): deleted when `<file>` is there (the install got that
//!     far), renamed back when it is missing (a crash between the two renames);
//!   - an exported model's manifest temp (`.<name>.installed.json.tmp`).
//!
//! Without `tools/` no export can run (it creates `tools/` before taking the lock), and the lock
//! file is not created by the sweep: only the busy-marker part runs then.

use super::{ExportLock, Paths};
use crate::resources::{catalog, manager};
use crate::storage::busy::{self, State};
use crate::storage::{Removed, remove_counted};
use std::path::{Path, PathBuf};

/// `.<stem>.export-staging` (non-empty stem): a model export's staging folder ([`Paths::staging`]).
pub(crate) fn export_staging_stem(name: &str) -> Option<&str> {
    name.strip_prefix('.')?
        .strip_suffix(".export-staging")
        .filter(|s| !s.is_empty())
}

/// Remove what crashed or killed model exports left behind, asking `stop` between items.
pub(crate) fn sweep_leftovers(
    config: &crate::config::Config,
    out: &mut Vec<Removed>,
    stop: &dyn Fn() -> bool,
) {
    sweep_paths(&Paths::for_config(config), out, stop);
}

/// [`sweep_leftovers`] for `p`.
pub(super) fn sweep_paths(p: &Paths, out: &mut Vec<Removed>, stop: &dyn Fn() -> bool) {
    let lock = if p.tools.is_dir() {
        match ExportLock::try_acquire(&p.lock_file()) {
            Ok(l) => l,
            Err(e) => {
                tracing::debug!("{}: {e}", p.lock_file().display());
                None
            }
        }
    } else {
        None
    };
    if lock.is_none() {
        tracing::debug!(
            "model export cleanup: the export lock is held or there is no toolchain; only \
             crashed exports' staging folders are looked at"
        );
    }
    let locked = lock.is_some();
    staging(&p.models, locked, out, stop);
    if locked && !stop() {
        set_aside_and_temps(&p.models, out, stop);
    }
    if locked && !stop() {
        work(&p.work, out, stop);
    }
}

/// The export staging folders of `models` (see the module docs).
fn staging(models: &Path, locked: bool, out: &mut Vec<Removed>, stop: &dyn Fn() -> bool) {
    let Ok(rd) = std::fs::read_dir(models) else {
        return;
    };
    let mut targets: Vec<PathBuf> = Vec::new();
    for e in rd.flatten() {
        let Some(name) = e.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let path = e.path();
        if export_staging_stem(&name).is_some() && e.file_type().is_ok_and(|t| t.is_dir()) {
            targets.push(path);
        } else if let Some(t) = busy::target_of(&path)
            && t.file_name()
                .and_then(|n| n.to_str())
                .and_then(export_staging_stem)
                .is_some()
        {
            // A marker whose folder is gone (a crash after the removal): the marker goes.
            targets.push(t);
        }
    }
    targets.sort();
    targets.dedup();
    for t in targets {
        if stop() {
            return;
        }
        match busy::probe(&t) {
            State::Live => {}
            State::Ended => {
                if locked && t.exists() {
                    remove_counted(
                        &t,
                        "staging folder of a model export that stopped without removing it",
                        out,
                    );
                }
            }
            State::Crashed(claim) => {
                if !t.exists()
                    || remove_counted(&t, "staging folder of a model export that crashed", out)
                {
                    claim.finish();
                }
            }
        }
    }
}

/// The set-aside output files and manifest temps of exports in `models` (the caller holds the
/// export lock).
fn set_aside_and_temps(models: &Path, out: &mut Vec<Removed>, stop: &dyn Fn() -> bool) {
    let mut outputs: Vec<String> = Vec::new();
    let mut temps: Vec<PathBuf> = Vec::new();
    for res in catalog::EXPORT_MODELS {
        if let Some((onnx, yaml)) = catalog::export_files(res) {
            outputs.push(onnx);
            outputs.push(yaml);
        }
        temps.push(manager::manifest_path(res, models).with_extension("json.tmp"));
    }
    let Ok(rd) = std::fs::read_dir(models) else {
        return;
    };
    for e in rd.flatten() {
        if stop() {
            return;
        }
        let name = e.file_name();
        let Some(name) = name.to_str() else { continue };
        let path = e.path();
        let is_file = || e.file_type().is_ok_and(|t| t.is_file());
        if let Some((file, pid)) = manager::set_aside_name(name)
            && pid != std::process::id()
            && outputs.iter().any(|o| o == file)
            && is_file()
        {
            let target = models.join(file);
            if std::fs::symlink_metadata(&target).is_ok() {
                remove_counted(
                    &path,
                    "previous exported model file set aside by an install a crash cut off; the \
                     new one is in place",
                    out,
                );
            } else {
                match crate::fsx::rename_waiting(&path, &target) {
                    Ok(()) => tracing::warn!(
                        "{} was missing after an export's install that a crash cut off; restored \
                         it from {}",
                        target.display(),
                        path.display()
                    ),
                    Err(e) => tracing::warn!(
                        "{} is missing after an interrupted export install and restoring it \
                         from {} failed: {e}; the next sweep tries again (or rename it back by \
                         hand)",
                        target.display(),
                        path.display()
                    ),
                }
            }
        } else if temps.contains(&path) && is_file() {
            remove_counted(
                &path,
                "manifest temp of a model export's install a crash cut off",
                out,
            );
        }
    }
}

/// The work folders in `work` (`tools/export-work/<name>`; the caller holds the export lock).
fn work(work: &Path, out: &mut Vec<Removed>, stop: &dyn Fn() -> bool) {
    let Ok(rd) = std::fs::read_dir(work) else {
        return;
    };
    for e in rd.flatten() {
        if stop() {
            return;
        }
        if e.file_type().is_ok_and(|t| t.is_dir()) {
            remove_counted(
                &e.path(),
                "work folder of a model export that a crash or kill interrupted",
                out,
            );
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
