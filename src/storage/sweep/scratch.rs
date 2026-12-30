//! The folders a training run or a review export builds in, and the removal of those a crash left:
//! the `.<name>.train-staging` folders, and the exports' `.building-<32 hex>` scratch folders with
//! the records that name them ([`EXPORTS_PENDING_DIR`]). The names are matched exactly here;
//! [`super::super::busy`] says whether the job is running, over or crashed.

use super::super::busy::{self, State};
use super::super::{Removed, remove_counted};
use super::Settings;
use super::temps::old_enough;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// The folder of the training folder that holds one record per review export being built
/// ([`write_export_record`]): `<32 hex>.txt`, naming the export's scratch folder, written before
/// the folder is made and removed once it is dealt with. A sweep after a crash finds the scratch
/// folder of an export into a folder of the user's choice through it (one under
/// `<training dir>/exports` is found by its name too).
pub const EXPORTS_PENDING_DIR: &str = "exports-pending";

/// Whether `name` is a training run's staging folder (`.<name>.train-staging`).
pub fn is_staging_name(name: &str) -> bool {
    name.len() > ".train-staging".len() + 1
        && name.starts_with('.')
        && name.ends_with(".train-staging")
}

/// The staging folders under `models_dir` no running training holds (a staging folder outlives
/// its run only after a crash or a failed cleanup: nothing keeps one on purpose).
pub fn leftover_staging(models_dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(models_dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter(|e| e.file_name().to_str().is_some_and(is_staging_name))
        .map(|e| e.path())
        .filter(|p| !matches!(busy::probe(p), State::Live))
        .collect();
    out.sort();
    out
}

/// Remove the leftover staging folders of `models_dir` and the markers of crashed runs.
pub fn sweep_staging(models_dir: &Path, out: &mut Vec<Removed>) {
    staging_until(models_dir, out, &|| false);
}

/// [`sweep_staging`], asking `stop` before each folder.
pub(super) fn staging_until(models_dir: &Path, out: &mut Vec<Removed>, stop: &dyn Fn() -> bool) {
    let Ok(rd) = std::fs::read_dir(models_dir) else {
        return;
    };
    let mut targets: Vec<PathBuf> = Vec::new();
    for e in rd.flatten() {
        let Some(name) = e.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let path = e.path();
        if is_staging_name(&name) && e.file_type().is_ok_and(|t| t.is_dir()) {
            targets.push(path);
        } else if let Some(t) = busy::target_of(&path)
            && t.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(is_staging_name)
        {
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
                if t.exists() {
                    remove_counted(&t, "staging folder of an interrupted training run", out);
                }
            }
            State::Crashed(claim) => {
                if !t.exists()
                    || remove_counted(&t, "staging folder of a training run that crashed", out)
                {
                    claim.finish();
                }
            }
        }
    }
}

/// [`leftover_staging`] of every [`Settings::staging_dirs`] entry.
pub fn leftover_staging_all(s: &Settings) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = s
        .staging_dirs()
        .iter()
        .flat_map(|d| leftover_staging(d))
        .collect();
    out.sort();
    out.dedup();
    out
}

/// The 32 hex digits of a review export's scratch folder name (`.building-<id>` inside an
/// existing target, `.<target name>.building-<id>` beside a new one), None for any other name.
fn building_id(name: &str) -> Option<&str> {
    let (head, id) = name.rsplit_once(".building-")?;
    let hex = id.len() == 32
        && id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    let head_ok = head.is_empty() || (head.len() > 1 && head.starts_with('.'));
    (hex && head_ok).then_some(id)
}

/// Whether `name` is a review export's scratch folder
/// ([`crate::collect::labels::export`]'s staging): `.building-<32 hex>` or
/// `.<name>.building-<32 hex>`, nothing else.
pub fn is_building_name(name: &str) -> bool {
    building_id(name).is_some()
}

/// Write the record of the export scratch folder `scratch` into `pending_dir`
/// ([`EXPORTS_PENDING_DIR`]) before the folder is made; the export removes it once the folder is
/// dealt with. Its path, or why it could not be written (`scratch` must have an
/// [`is_building_name`] name).
pub fn write_export_record(pending_dir: &Path, scratch: &Path) -> std::io::Result<PathBuf> {
    let id = scratch
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(building_id)
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{} is no export scratch folder", scratch.display()),
            )
        })?;
    let record = pending_dir.join(format!("{id}.txt"));
    let abs = std::path::absolute(scratch)?;
    let opts = crate::fsx::Options {
        create_parent: true,
        ..Default::default()
    };
    crate::fsx::write_atomic_with(&record, abs.to_string_lossy().as_bytes(), &opts)
        .map_err(std::io::Error::from)?;
    Ok(record)
}

/// One record of [`EXPORTS_PENDING_DIR`]: the file, and the scratch folder it names when it names
/// one that can only be that export's (an absolute path whose name is a scratch folder's with the
/// record's id; anything else in the file is ignored, so a sweep never removes a folder a stray
/// file names).
struct ExportRecord {
    file: PathBuf,
    scratch: Option<PathBuf>,
}

fn export_records(pending_dir: &Path) -> Vec<ExportRecord> {
    let Ok(rd) = std::fs::read_dir(pending_dir) else {
        return Vec::new();
    };
    let mut out: Vec<ExportRecord> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_string();
            let id = name.strip_suffix(".txt").filter(|id| {
                id.len() == 32
                    && id
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            })?;
            let scratch = std::fs::read_to_string(e.path())
                .ok()
                .map(|t| PathBuf::from(t.trim()))
                .filter(|p| {
                    p.is_absolute()
                        && p.file_name().and_then(|n| n.to_str()).and_then(building_id) == Some(id)
                });
            Some(ExportRecord {
                file: e.path(),
                scratch,
            })
        })
        .collect();
    out.sort_by(|a, b| a.file.cmp(&b.file));
    out
}

/// The scratch folders (and the markers of scratch folders) directly in `dir`.
fn scratch_in(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let path = e.path();
        let Ok(kind) = e.file_type() else { continue };
        if kind.is_dir() && e.file_name().to_str().is_some_and(is_building_name) {
            out.push(path);
        } else if kind.is_file()
            && let Some(t) = busy::target_of(&path)
            && t.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(is_building_name)
        {
            out.push(t);
        }
    }
}

/// The scratch folders under `<training dir>/exports`: in it and in each of its first-level
/// folders (an export into an existing folder builds inside it), never deeper or through a link.
fn scratch_under_exports(training_dir: &Path) -> Vec<PathBuf> {
    let exports = training_dir.join("exports");
    let mut out = Vec::new();
    scratch_in(&exports, &mut out);
    if let Ok(rd) = std::fs::read_dir(&exports) {
        for e in rd.flatten() {
            let named_scratch = e.file_name().to_str().is_some_and(is_building_name);
            if e.file_type().is_ok_and(|t| t.is_dir()) && !named_scratch {
                scratch_in(&e.path(), &mut out);
            }
        }
    }
    out
}

/// A review export's scratch folder no running export holds ([`export_scratch`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ExportScratch {
    pub path: PathBuf,
    /// Its export crashed (the sweep removes it); else there is no marker: an older version's,
    /// or a finished export whose final move failed, kept on purpose (only listed).
    pub crashed: bool,
}

/// The scratch folders of review exports that exist and that no running export holds: under
/// `<training dir>/exports` and those the [`EXPORTS_PENDING_DIR`] records name.
pub fn export_scratch(s: &Settings) -> Vec<ExportScratch> {
    let training = s.training_dir();
    let mut paths = scratch_under_exports(&training);
    paths.extend(
        export_records(&training.join(EXPORTS_PENDING_DIR))
            .into_iter()
            .filter_map(|r| r.scratch),
    );
    paths.sort();
    paths.dedup();
    paths
        .into_iter()
        .filter(|p| p.is_dir())
        .filter_map(|path| match busy::probe(&path) {
            State::Live => None,
            State::Ended => Some(ExportScratch {
                path,
                crashed: false,
            }),
            // Probed without keeping the claim: the sweep claims it again.
            State::Crashed(_) => Some(ExportScratch {
                path,
                crashed: true,
            }),
        })
        .collect()
}

/// Remove the scratch folders of review exports that crashed (and their markers), then the
/// [`EXPORTS_PENDING_DIR`] records nothing needs any more.
pub fn sweep_export_scratch(s: &Settings, now: SystemTime, out: &mut Vec<Removed>) {
    export_scratch_until(s, now, out, &|| false);
}

/// [`sweep_export_scratch`], asking `stop` before each folder and record.
pub(super) fn export_scratch_until(
    s: &Settings,
    now: SystemTime,
    out: &mut Vec<Removed>,
    stop: &dyn Fn() -> bool,
) {
    let training = s.training_dir();
    let records = export_records(&training.join(EXPORTS_PENDING_DIR));
    let mut targets = scratch_under_exports(&training);
    targets.extend(records.iter().filter_map(|r| r.scratch.clone()));
    targets.sort();
    targets.dedup();
    let mut removed: Vec<PathBuf> = Vec::new();
    for t in targets {
        if stop() {
            return;
        }
        // Only a crash is provably orphan: a folder with no marker may be a finished export
        // kept on purpose, or an older version's (listed on the Storage card, never removed).
        if let State::Crashed(claim) = busy::probe(&t)
            && (!t.exists()
                || remove_counted(&t, "unfinished review export a crash or stop cut off", out))
        {
            claim.finish();
            removed.push(t);
        }
    }
    for r in records {
        if stop() {
            return;
        }
        // A record goes once its folder is dealt with: removed now, or ended (no marker) for at
        // least TEMP_MIN_AGE, which a record made just before its export's marker never is.
        let done = match &r.scratch {
            Some(t) if removed.contains(t) => true,
            Some(t) => matches!(busy::probe(t), State::Ended) && old_enough(&r.file, now),
            None => old_enough(&r.file, now),
        };
        if done
            && let Err(e) = std::fs::remove_file(&r.file)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::debug!(
                "storage: removing the export record {}: {e}",
                r.file.display()
            );
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
