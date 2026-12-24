//! The saved-image folder (`save_image_path`): which files in it are the image writer's
//! ([`saved_images`]), their prune ([`prune_saved_images`]), and the folders retention leaves
//! unpruned ([`refused_folder`]).

use super::{BYTES_PER_MB, Entry, PruneReport, SECS_PER_DAY, plan_prune};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};
use tokio_util::sync::CancellationToken;

/// The end of the annotated image's name the saved-image writer gives it, `<stem>_od.jpg`
/// ([`crate::image::save_annotated`]); its reference copy (`save_ref_image`) is `<stem>.jpg`.
/// The pruner deletes only those two ([`saved_images`]): any other file in the folder stays.
pub const ANNOTATED_SUFFIX: &str = "_od.jpg";
/// The reference copy's extension, as the writer spells it.
const REFERENCE_EXT: &str = ".jpg";

/// The saved images of the writer directly in `dir` ([`ANNOTATED_SUFFIX`]): one entry per
/// annotated image `<stem>_od.jpg`, with its time and the size of it plus its reference copy
/// `<stem>.jpg` when that exists (the two go together, so a reference never outlives its
/// annotated image and is never left unowned), and the reference of each entry that has one.
/// Regular files only (a symlink is never followed or listed), named exactly as the writer names
/// them; every other file (a `.png`, a `.jpg` with no `_od.jpg` beside it, anything the user put
/// there, and macOS's `._*` / `.DS_Store` metadata files even when named like the writer's,
/// [`crate::collect::layout::is_os_metadata`]) is not listed, so retention never deletes it. A
/// missing folder lists nothing.
pub fn saved_images(
    dir: &Path,
) -> Result<(Vec<Entry>, std::collections::HashMap<PathBuf, PathBuf>)> {
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok((Vec::new(), std::collections::HashMap::new()));
        }
        Err(e) => return Err(e).with_context(|| format!("listing {}", dir.display())),
    };
    // Regular files by name, with their time and size. `DirEntry::file_type` / `metadata` do
    // not follow symlinks.
    let mut files: std::collections::BTreeMap<String, (SystemTime, u64)> =
        std::collections::BTreeMap::new();
    for ent in rd.flatten() {
        let Ok(ft) = ent.file_type() else { continue };
        if !ft.is_file() {
            continue;
        }
        let Some(name) = ent.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if !name.ends_with(REFERENCE_EXT) || crate::collect::layout::is_os_metadata(&name) {
            continue;
        }
        let Ok(meta) = ent.metadata() else { continue };
        let Ok(modified) = meta.modified() else {
            continue;
        };
        files.insert(name, (modified, meta.len()));
    }
    // The references first: a `<stem>.jpg` beside `<stem>_od.jpg` belongs to that one, even when
    // its own name ends in `_od.jpg` (an upload named `x_od.jpg` makes `x_od_od.jpg` and
    // `x_od.jpg`).
    let reference_of = |od: &str| {
        od.strip_suffix(ANNOTATED_SUFFIX)
            .map(|stem| format!("{stem}{REFERENCE_EXT}"))
    };
    let references: std::collections::HashSet<String> = files
        .keys()
        .filter_map(|n| reference_of(n))
        .filter(|r| files.contains_key(r))
        .collect();
    let mut entries = Vec::new();
    let mut pairs = std::collections::HashMap::new();
    for (name, (modified, len)) in &files {
        if !name.ends_with(ANNOTATED_SUFFIX) || references.contains(name) {
            continue;
        }
        let path = dir.join(name);
        let mut bytes = *len;
        if let Some(r) = reference_of(name)
            && let Some((_, rlen)) = files.get(&r)
        {
            bytes = bytes.saturating_add(*rlen);
            pairs.insert(path.clone(), dir.join(r));
        }
        entries.push((path, *modified, bytes));
    }
    Ok((entries, pairs))
}

/// Delete the oldest saved images of the writer directly in `dir` ([`saved_images`]: each
/// `<stem>_od.jpg` with its `<stem>.jpg`; no recursion, symlinks and every other file never
/// touched) until none is older than `max_age_days` and their total is at most `max_mb`. 0
/// disables a limit. A missing folder is not an error. `stop` is checked between two deletions:
/// once it is cancelled the pass ends with [`PruneReport::stopped`] (the service's stop joins the
/// sweeper thread running it), and the next pass goes on. The counts are of saved images (an
/// annotated image and its reference count once).
pub fn prune_saved_images(
    dir: &Path,
    max_age_days: u32,
    max_mb: u64,
    stop: &CancellationToken,
) -> Result<PruneReport> {
    let (entries, pairs) = saved_images(dir)?;
    let age =
        (max_age_days > 0).then(|| Duration::from_secs(u64::from(max_age_days) * SECS_PER_DAY));
    let cap = (max_mb > 0).then(|| max_mb.saturating_mul(BYTES_PER_MB));
    // The reference first: a stop or a failure between the two leaves the annotated image,
    // which still owns nothing and is pruned at the next pass.
    let report = delete_planned(&entries, SystemTime::now(), age, cap, stop, &mut |p| {
        if let Some(r) = pairs.get(p) {
            match std::fs::remove_file(r) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
                _ => {}
            }
        }
        std::fs::remove_file(p)
    });
    if report.deleted > 0 || report.failed > 0 || report.stopped {
        tracing::info!(
            "saved images in {}: deleted {} file(s) ({} MB), {} failed, {} left{}",
            dir.display(),
            report.deleted,
            report.freed_bytes / BYTES_PER_MB,
            report.failed,
            report.remaining,
            if report.stopped {
                "; stopped early because the service is stopping, the next pass goes on"
            } else {
                ""
            }
        );
    }
    Ok(report)
}

/// [`prune_saved_images`]'s plan and deletions over `entries`, each doomed file removed with
/// `remove` and its size read from its entry; `stop` is checked before each removal. A file
/// already gone (`NotFound`: the image-save thread and the sweeper both prune the folder, and the
/// other got there first) is neither deleted nor failed here; it only leaves the remaining count.
fn delete_planned(
    entries: &[(PathBuf, SystemTime, u64)],
    now: SystemTime,
    max_age: Option<Duration>,
    max_bytes: Option<u64>,
    stop: &CancellationToken,
    remove: &mut dyn FnMut(&Path) -> std::io::Result<()>,
) -> PruneReport {
    let mut report = PruneReport {
        remaining: entries.len(),
        remaining_bytes: entries.iter().map(|e| e.2).fold(0, u64::saturating_add),
        ..PruneReport::default()
    };
    for (path, _, size) in plan_prune(entries, now, max_age, max_bytes) {
        if stop.is_cancelled() {
            report.stopped = true;
            break;
        }
        match remove(path) {
            Ok(()) => {
                report.deleted += 1;
                report.freed_bytes = report.freed_bytes.saturating_add(*size);
                report.remaining = report.remaining.saturating_sub(1);
                report.remaining_bytes = report.remaining_bytes.saturating_sub(*size);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                report.remaining = report.remaining.saturating_sub(1);
                report.remaining_bytes = report.remaining_bytes.saturating_sub(*size);
            }
            Err(e) => {
                report.failed += 1;
                tracing::debug!("retention: removing {}: {e}", path.display());
            }
        }
    }
    report
}

/// Folder settings the sweeper already warned about ([`refused_folder`]), once per process.
static REFUSED_WARNED: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());

/// Whether retention (the sweeper and the image writer's own prune, `worker/save.rs`) leaves the
/// saved-image folder `dir` of setting `key` unpruned: it is, holds or lies
/// inside a protected folder of the data root ([`crate::config::protected_conflict`]; a config
/// file can hold such a value, the web UI refuses it). Warned once per folder and process.
pub(crate) fn refused_folder(key: &str, dir: &Path, data_root: &Path) -> bool {
    use crate::sync::LockExt as _;
    let Some(p) = crate::config::protected_conflict(dir, data_root) else {
        return false;
    };
    let mut warned = REFUSED_WARNED.lock_recover();
    if !warned.iter().any(|w| w == dir) {
        warned.push(dir.to_path_buf());
        tracing::warn!(
            "{key} {} is, holds or lies inside {}: retention prunes nothing there; set {key} to \
             a folder of its own",
            dir.display(),
            p.display()
        );
    }
    true
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
