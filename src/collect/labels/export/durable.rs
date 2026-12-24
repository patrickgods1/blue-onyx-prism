//! Puts a built export on the disk before it takes its place ([`sync_tree`]).
//!
//! A rename can reach the disk before the bytes of the files it moves. After a power cut the export
//! then stands under its name with empty files, and an empty label file reads as "nothing here":
//! a training run would learn the frame's objects as background.
//!
//! Every file the export wrote is synced, several at a time, then every folder, the innermost first.
//! A hard-linked image has its bytes on the disk since the dataset wrote it
//! ([`crate::fsx::write_atomic`]), so only its name is new, which is its folder's; it is never opened
//! for writing. A copied one is synced like the other files.

use super::{StopFn, Stopped};
use crate::parallel::{self, Spawned};
use anyhow::{Context, Result};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Whether `e` says that this file or file system cannot be synced, not that a write failed: some
/// network shares and FUSE mounts. The export is then as good as the folder allows.
fn cannot_sync(e: &io::Error) -> bool {
    /// "Not supported" by its two names; std has a kind for one of them only.
    #[cfg(unix)]
    const CODES: [i32; 2] = [libc::ENOTSUP, libc::EOPNOTSUPP];
    /// `ERROR_INVALID_FUNCTION` and `ERROR_NOT_SUPPORTED`, a share's answers to a flush.
    #[cfg(windows)]
    const CODES: [i32; 2] = [1, 50];
    matches!(
        e.kind(),
        io::ErrorKind::Unsupported | io::ErrorKind::InvalidInput
    ) || e.raw_os_error().is_some_and(|c| CODES.contains(&c))
}

/// The file's bytes to the disk. macOS: to the drive, whose own cache the folders' sync empties
/// afterwards; asking for that at every file takes too long beside the export itself.
#[cfg(target_os = "macos")]
fn sync_file(path: &Path) -> io::Result<()> {
    let f = std::fs::File::open(path)?;
    Ok(rustix::io::retry_on_intr(|| rustix::fs::fsync(&f))?)
}

/// The file's bytes to the disk. Opened for reading, which also a copy of a read-only image allows.
#[cfg(not(any(target_os = "macos", windows)))]
fn sync_file(path: &Path) -> io::Result<()> {
    std::fs::File::open(path)?.sync_all()
}

/// The file's bytes to the disk. Windows flushes only a file open for writing, which a read-only one
/// (a copied image keeps that) never is. Tried again while a virus scanner holds the new file.
#[cfg(windows)]
fn sync_file(path: &Path) -> io::Result<()> {
    if std::fs::metadata(path)?.permissions().readonly() {
        return Err(io::ErrorKind::Unsupported.into());
    }
    let mut left = crate::fsx::RENAME_ATTEMPTS;
    loop {
        match std::fs::OpenOptions::new().write(true).open(path) {
            Ok(f) => return f.sync_all(),
            Err(e) if left > 1 && crate::fsx::is_sharing_violation(&e) => {
                left -= 1;
                std::thread::sleep(crate::fsx::RENAME_PAUSE);
            }
            Err(e) => return Err(e),
        }
    }
}

/// The files of `build` to sync, and its folders, `build` first and each before what is in it.
fn listed(build: &Path) -> io::Result<(Vec<PathBuf>, Vec<PathBuf>)> {
    let (mut files, mut dirs) = (Vec::new(), vec![build.to_path_buf()]);
    let mut at = 0;
    while let Some(dir) = dirs.get(at).cloned() {
        at += 1;
        for e in std::fs::read_dir(&dir)? {
            let e = e?;
            let md = e.metadata()?;
            if md.is_dir() {
                dirs.push(e.path());
            } else if md.is_file() {
                let path = e.path();
                let linked = crate::training::retry::link_id(&path, &md);
                if linked.is_none_or(|l| l.links < 2) {
                    files.push(path);
                }
            }
        }
    }
    Ok((files, dirs))
}

/// Everything the export wrote into `build` to the disk (see the module docs). An error is a file
/// that could not be written after all (a full disk, a failing drive): the export is no good.
/// `stop` is asked between two files ([`Stopped`]).
pub(super) fn sync_tree(build: &Path, stop: StopFn<'_>) -> Result<()> {
    let (files, dirs) = listed(build).with_context(|| format!("reading {}", build.display()))?;
    let ended = AtomicBool::new(false);
    let unsynced = AtomicUsize::new(0);
    let one = |path: &PathBuf| -> Result<()> {
        if ended.load(Ordering::Relaxed) {
            return Ok(());
        }
        if stop() {
            return Err(Stopped.into());
        }
        #[cfg(test)]
        let synced = tests::seen(path).and_then(|()| sync_file(path));
        #[cfg(not(test))]
        let synced = sync_file(path);
        match synced {
            Err(e) if cannot_sync(&e) || crate::fsx::is_sharing_violation(&e) => {
                unsynced.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            r => r.with_context(|| format!("writing {} to the disk", path.display())),
        }
    };
    let threads = parallel::walk_threads_over(files.len());
    parallel::map_all_at(files.len(), threads, Spawned::Background, &|i| {
        let r = files.get(i).map_or(Ok(()), one);
        if r.is_err() {
            ended.store(true, Ordering::Relaxed);
        }
        r
    })
    .into_iter()
    .collect::<Result<()>>()?;
    let unsynced = unsynced.into_inner();
    if unsynced > 0 {
        tracing::warn!(
            "export: {unsynced} of {} file(s) in {} could not be flushed to the disk; if the power \
             fails in the next minute, export again",
            files.len(),
            build.display()
        );
    }
    for dir in dirs.iter().rev() {
        sync_dir(dir);
    }
    Ok(())
}

/// [`crate::fsx::sync_dir`]: the names in `dir` to the disk.
pub(super) fn sync_dir(dir: &Path) {
    #[cfg(test)]
    let _ = tests::seen(dir);
    crate::fsx::sync_dir(dir);
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
