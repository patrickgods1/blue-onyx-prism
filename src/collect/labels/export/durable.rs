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
//!
//! The dataset of `train prepare` is put on the disk the same way ([`crate::training::dataset::write()`]).

use super::{StopFn, Stopped};
use crate::fsx::{cannot_sync, sync_file};
use crate::parallel::{self, Spawned};
use anyhow::{Context, Result};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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

/// Everything written into the folder `build` to the disk (see the module docs). An error is a file
/// that could not be written after all (a full disk, a failing drive): the folder is no good.
/// `stop` is asked between two files ([`Stopped`]).
pub(crate) fn sync_tree(build: &Path, stop: StopFn<'_>) -> Result<()> {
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
            "{unsynced} of {} file(s) in {} could not be flushed to the disk; if the power fails in \
             the next minute, make this folder again",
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
