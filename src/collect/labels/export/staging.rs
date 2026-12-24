//! Where an export is built and how it appears: the folder it becomes ([`prepare_out`]), the hidden
//! folder it is written to meanwhile, held busy for the storage sweep, and the rename that publishes
//! it ([`Staging`]).

use super::durable::sync_dir;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

/// `p` with symlinks and `..` resolved through its deepest existing ancestor (the rest of
/// the path appended as given), so a folder that does not exist yet compares too.
fn resolved(p: &Path) -> PathBuf {
    let mut rest = Vec::new();
    let mut cur = p;
    loop {
        if let Ok(c) = std::fs::canonicalize(cur) {
            return rest.iter().rev().fold(c, |acc, n| acc.join(n));
        }
        match (cur.parent(), cur.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_os_string());
                cur = parent;
            }
            _ => return p.to_path_buf(),
        }
    }
}

/// The folder an export to `out` becomes: `out` when it is new or empty, else a new
/// `export-<UTC time>` folder inside it. Never the dataset `dir` or a folder inside it (the export
/// would mix with the frames it reads). Nothing is created.
pub(super) fn prepare_out(dir: &Path, out: &Path, now: std::time::SystemTime) -> Result<PathBuf> {
    if resolved(out).starts_with(resolved(dir)) {
        let hint = match dir.parent() {
            Some(p) if !p.as_os_str().is_empty() => format!(" (e.g. {})", p.display()),
            _ => String::new(),
        };
        bail!(
            "{} is the dataset folder under review (or inside it); choose a folder outside \
             it{hint}, or leave the field empty for a new one under training/exports",
            out.display()
        );
    }
    match std::fs::read_dir(out).map(|mut rd| rd.next().is_some()) {
        Ok(true) => {
            let t = out.join(format!("export-{}", crate::clock::frame_stamp(now)));
            if t.exists() {
                bail!("{} already exists; export again in a moment", t.display());
            }
            Ok(t)
        }
        Ok(false) => Ok(out.to_path_buf()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(out.to_path_buf()),
        Err(e) => Err(e).with_context(|| format!("reading {}", out.display())),
    }
}

/// How many times publishing an export is tried while Windows refuses it as in use, and how far
/// apart: thousands of new files are scanned by Defender / indexed for a few seconds after they are
/// written, and a folder holding one of them open cannot be renamed meanwhile ("Access is denied",
/// which once failed a dataset check's last fold).
const PUBLISH_ATTEMPTS: u32 = 40;
const PUBLISH_PAUSE: std::time::Duration = std::time::Duration::from_millis(250);

/// `rename` retried for [`PUBLISH_ATTEMPTS`] x [`PUBLISH_PAUSE`] on a Windows sharing violation.
/// Windows also answers "Access is denied" when `to` is taken, which no wait cures: then one try.
fn rename_patiently(from: &Path, to: &Path) -> std::io::Result<()> {
    if std::fs::symlink_metadata(to).is_ok() {
        return std::fs::rename(from, to);
    }
    crate::private_dir::rename_retrying(from, to, PUBLISH_ATTEMPTS, PUBLISH_PAUSE)
}

/// Files published last from an existing folder ([`Staging::publish`]), `classes.txt` and
/// `data.yaml` being what makes a folder look like an export.
const PUBLISHED_LAST: [&str; 3] = ["classes.txt", "data.yaml", "export.json"];

/// Where an export is built until it is whole. A new target is built in a hidden folder beside
/// it, inside a subfolder so that nothing looking for exports one level down can take it for one
/// (a crash leaves it there), and appears by one rename: the sibling is on the target's
/// volume, as the target would have been created in the same parent. An existing empty target may
/// be a mount point, or sit in a parent this service cannot write, and a user's folder keeps its
/// owner and permissions: it is built in a hidden folder inside the target and moved up file by
/// file, the files that make a folder look like an export last.
///
/// The scratch folder is held busy ([`crate::storage::Busy`], its marker beside it) from before it
/// is made until it is dealt with, so a storage sweep after a crash or a kill removes it
/// ([`crate::storage::sweep`]: under `<training dir>/exports` by its name, elsewhere through the
/// record [`crate::storage::sweep::write_export_record`] writes when the caller names a pending
/// folder). Removed, or kept on purpose by a failed publish: the marker goes (a kept export then
/// reads as ended, never swept). A removal that fails keeps the marker, unlocked, for the sweep.
#[derive(Debug)]
pub(super) struct Staging {
    target: PathBuf,
    /// The folder the export is written to.
    pub(super) build: PathBuf,
    /// What remains to remove once `build` is published.
    scratch: PathBuf,
    /// `target` is an existing folder ([`Self::publish`] moves the files).
    inside: bool,
    /// Published, kept on purpose by a failed publish, or discarded: the drop leaves it alone.
    settled: std::cell::Cell<bool>,
    /// The hold on `scratch` until it is dealt with ([`Self::release`]).
    busy: std::cell::RefCell<Option<crate::storage::Busy>>,
    /// The record naming `scratch` in the pending folder, when one was written.
    record: Option<PathBuf>,
}

impl Staging {
    /// The staging of `target`, unrecorded (a caller whose scratch folders a sweep finds by
    /// their place: under `<training dir>/exports`, or inside a job's work folder).
    #[cfg(test)]
    fn new(target: &Path) -> Result<Self> {
        Self::recorded(target, None)
    }

    /// The staging of `target`; with `pending`, a record of its scratch folder is written there
    /// first ([`crate::storage::sweep::EXPORTS_PENDING_DIR`]).
    pub(super) fn recorded(target: &Path, pending: Option<&Path>) -> Result<Self> {
        let id = uuid::Uuid::new_v4().simple();
        let inside = target.is_dir();
        let scratch = if inside {
            target.join(format!(".building-{id}"))
        } else {
            let (Some(parent), Some(name)) = (target.parent(), target.file_name()) else {
                bail!(
                    "{} cannot be created; choose another folder",
                    target.display()
                );
            };
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
            parent.join(format!(".{}.building-{id}", name.to_string_lossy()))
        };
        let build = if inside {
            scratch.clone()
        } else {
            scratch.join("export")
        };
        // Recorded, then held, then made: a crash at any point leaves nothing a sweep cannot
        // tell from a running export.
        let record = pending.and_then(|dir| {
            crate::storage::sweep::write_export_record(dir, &scratch)
                .map_err(|e| {
                    tracing::warn!(
                        "export: could not note {} in {} ({e}); if the service stops during this \
                         export, delete that folder by hand",
                        scratch.display(),
                        dir.display()
                    );
                })
                .ok()
        });
        let staging = Self {
            target: target.to_path_buf(),
            busy: std::cell::RefCell::new(Some(crate::storage::Busy::hold(&scratch))),
            build,
            scratch,
            inside,
            settled: std::cell::Cell::new(false),
            record,
        };
        if let Err(e) = std::fs::create_dir_all(&staging.build) {
            staging.discard();
            return Err(e).with_context(|| format!("creating {}", staging.build.display()));
        }
        Ok(staging)
    }

    /// The scratch folder is dealt with: `gone` (removed, or kept on purpose by a failed
    /// publish) lets its marker and record go; otherwise the marker stays, unlocked, so the next
    /// storage sweep sees a crashed export and removes the folder.
    fn release(&self, gone: bool) {
        let Some(busy) = self.busy.borrow_mut().take() else {
            return;
        };
        if !gone {
            busy.abandon();
            return;
        }
        // A hold dropped while a panic unwinds keeps its marker (the job did not end in order),
        // but this scratch folder is gone: nothing is left for a sweep. Deleted while still
        // locked, as the hold's own drop does.
        if std::thread::panicking()
            && let Err(e) = std::fs::remove_file(busy.marker())
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!("export: removing {}: {e}", busy.marker().display());
        }
        drop(busy);
        if let Some(r) = &self.record
            && let Err(e) = std::fs::remove_file(r)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::debug!("export: removing the record {}: {e}", r.display());
        }
    }

    /// Give up: nothing of the export stays (the dataset is its source).
    pub(super) fn discard(&self) {
        self.settled.set(true);
        let gone = match std::fs::remove_dir_all(&self.scratch) {
            Ok(()) => true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
            Err(e) => {
                tracing::warn!(
                    "export: could not remove the unfinished {}: {e}; the next storage sweep \
                     removes it",
                    self.scratch.display()
                );
                false
            }
        };
        self.release(gone);
    }

    fn move_up(&self) -> std::io::Result<()> {
        let mut names: Vec<std::ffi::OsString> = std::fs::read_dir(&self.build)?
            .map(|e| e.map(|e| e.file_name()))
            .collect::<std::io::Result<_>>()?;
        let rank = |n: &std::ffi::OsString| {
            PUBLISHED_LAST
                .iter()
                .position(|l| n == l)
                .map_or(0, |at| at + 1)
        };
        names.sort_by_key(rank);
        let mut rest = true;
        for name in names {
            // What makes the folder look like an export only once the rest is there for good.
            if rest && rank(&name) > 0 {
                rest = false;
                sync_dir(&self.target);
            }
            rename_patiently(&self.build.join(&name), &self.target.join(&name))?;
        }
        Ok(())
    }

    /// The folder a publish puts new names in: the target when it was there before, else its parent.
    pub(super) fn published_in(&self) -> &Path {
        match self.target.parent() {
            Some(parent) if !self.inside => parent,
            _ => &self.target,
        }
    }

    /// The finished export, synced before ([`super::durable::sync_tree`]), takes its place. A failure
    /// keeps what was built (it is complete, and its `data.yaml` already names the target) and says
    /// where.
    pub(super) fn publish(&self) -> Result<()> {
        // Whatever happens now, what was built is either in place or kept and named.
        self.settled.set(true);
        let moved = if self.inside {
            self.move_up()
        } else {
            rename_patiently(&self.build, &self.target)
        };
        if moved.is_err() {
            // Kept on purpose: its marker goes, so no sweep ever takes it.
            self.release(true);
        }
        moved.with_context(|| {
            format!(
                "the export is complete in {} but could not be moved to {} (the folder is in use, \
                 or something else was created there meanwhile); move it there by hand, or \
                 export again",
                self.build.display(),
                self.target.display()
            )
        })?;
        let gone = match std::fs::remove_dir_all(&self.scratch) {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!(
                    "export: could not remove the empty {}: {e}; the next storage sweep removes it",
                    self.scratch.display()
                );
                false
            }
        };
        self.release(gone);
        Ok(())
    }
}

/// An export that never got to [`Staging::publish`] or [`Staging::discard`] (a panic, or an
/// early return) goes like a failed one.
impl Drop for Staging {
    fn drop(&mut self) {
        if !self.settled.get() {
            self.discard();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
