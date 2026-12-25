//! What deleting a run's folder frees, for the pages that list many runs. [`disk_use`] reads every
//! file of a run, and a finished run keeps its whole dataset, so 50 runs take about a second on a
//! fast disk. [`SizeCache`] keeps what was measured, and [`PageSizes`] ends one page's measuring after
//! [`PAGE_BUDGET`]: the other runs have no size on that page, and later views measure them.
//!
//! A size is a label. Remove measures again, and what it deletes never depends on this. A kept size
//! goes stale in four ways:
//! - the run itself ran again (Retry export): it counts only for the state and end it was measured at;
//! - this process deleted files that runs may share as hard links, or gave a run links to an earlier
//!   run's images: [`forget`], called by [`super::delete_run_files`],
//!   [`crate::storage::remove_counted`] (the Storage card's Clear, a removed export, the daily sweep)
//!   and the queue once a run's dataset is prepared, or a run failed or was cancelled;
//! - anything else changed the files (another process, a frame deleted from the dataset, a person):
//!   [`KEEP`];
//! - the folder is gone: the page looks for it on every view, before it asks here.
//!
//! [`disk_use`]: super::disk_use

use super::{freed, read_files, work_dir};
use crate::sync::LockExt;
use crate::training::service::{RunRecord, RunState};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// How long a measured size is shown.
const KEEP: Duration = Duration::from_secs(10 * 60);

/// How long one page view measures. A walk that has begun is finished, so each view walks at least one
/// folder more, however slow the disk is.
const PAGE_BUDGET: Duration = Duration::from_millis(300);

/// What deleting a run's folder frees.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RunSize {
    pub(crate) total: u64,
    /// What deleting its `work` alone frees (the checkpoints).
    pub(crate) work: u64,
}

/// A measured size and what it was measured for.
struct Measured {
    state: RunState,
    finished: Option<String>,
    at: Instant,
    /// None: a part of the folder could not be read. Kept as a size is, or every view would walk this
    /// run first and might have no time left for the others.
    size: Option<RunSize>,
}

/// [`SizeCache`]'s content; `epoch` counts the [`SizeCache::forget`] calls.
struct Kept {
    epoch: u64,
    runs: BTreeMap<PathBuf, Measured>,
}

/// Measured sizes by run folder. Its lock is never held during a walk.
pub(crate) struct SizeCache {
    kept: Mutex<Kept>,
    /// The walks made for it.
    #[cfg(test)]
    pub(crate) walks: std::sync::atomic::AtomicUsize,
}

/// The process's sizes.
static SIZES: SizeCache = SizeCache::new();

/// Drop every size of the process: files that runs may share were deleted or linked.
pub(crate) fn forget() {
    SIZES.forget();
}

impl SizeCache {
    pub(crate) const fn new() -> Self {
        Self {
            kept: Mutex::new(Kept {
                epoch: 0,
                runs: BTreeMap::new(),
            }),
            #[cfg(test)]
            walks: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// What the last walk of `r` found, kept at `now`; else the epoch a walk for it starts in
    /// ([`Self::keep`]).
    fn get(&self, r: &RunRecord, now: Instant) -> Result<Option<RunSize>, u64> {
        let kept = self.kept.lock_recover();
        kept.runs
            .get(&r.run_dir)
            .filter(|m| m.state == r.state && m.finished == r.finished)
            .filter(|m| now.saturating_duration_since(m.at) < KEEP)
            .map(|m| m.size)
            .ok_or(kept.epoch)
    }

    /// Keep the `size` of `r`, whose walk started at `at` in `epoch`. Not after a [`Self::forget`]
    /// since then: the walk may have read files that are gone.
    fn keep(&self, r: &RunRecord, size: Option<RunSize>, at: Instant, epoch: u64) {
        let mut kept = self.kept.lock_recover();
        if kept.epoch != epoch {
            return;
        }
        kept.runs
            .retain(|_, m| at.saturating_duration_since(m.at) < KEEP);
        kept.runs.insert(
            r.run_dir.clone(),
            Measured {
                state: r.state,
                finished: r.finished.clone(),
                at,
                size,
            },
        );
    }

    pub(crate) fn forget(&self) {
        let mut kept = self.kept.lock_recover();
        kept.epoch = kept.epoch.wrapping_add(1);
        kept.runs.clear();
    }
}

/// The sizes one page view shows.
pub(crate) struct PageSizes<'a> {
    cache: &'a SizeCache,
    /// What is left of the view's time for walks.
    left: Cell<Duration>,
}

impl PageSizes<'static> {
    /// The process's sizes, with [`PAGE_BUDGET`] for new ones.
    pub(crate) fn for_page() -> Self {
        Self::of_cache(&SIZES, PAGE_BUDGET)
    }
}

impl<'a> PageSizes<'a> {
    pub(crate) fn of_cache(cache: &'a SizeCache, budget: Duration) -> Self {
        Self {
            cache,
            left: Cell::new(budget),
        }
    }

    /// The size of `r`: kept, or measured now while the view has time left. None: not known, because
    /// the time is used up or a part of the folder could not be read.
    pub(crate) fn of(&self, r: &RunRecord) -> Option<RunSize> {
        let start = Instant::now();
        let epoch = match self.cache.get(r, start) {
            Ok(size) => return size,
            Err(epoch) => epoch,
        };
        let left = self.left.get();
        if left.is_zero() {
            return None;
        }
        #[cfg(test)]
        self.cache
            .walks
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let size = measure(&r.run_dir);
        self.left.set(left.saturating_sub(start.elapsed()));
        self.cache.keep(r, size, start, epoch);
        size
    }
}

/// The size of `run_dir`, each file read once. None when a part of it could not be read.
fn measure(run_dir: &Path) -> Option<RunSize> {
    let work = work_dir(run_dir);
    let mut files = Vec::new();
    let mut whole = read_files(run_dir, &|p: &Path| p == work, &mut |id, len| {
        files.push((id, len));
    });
    let checkpoints = files.len();
    match std::fs::symlink_metadata(&work) {
        Ok(m) if m.is_dir() => {
            whole &= read_files(&work, &|_| false, &mut |id, len| files.push((id, len)));
        }
        Ok(_) => {}
        // A run that made its model has none.
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(_) => whole = false,
    }
    whole.then(|| RunSize {
        total: freed(files.iter().copied()),
        work: freed(files.iter().skip(checkpoints).copied()),
    })
}

#[cfg(test)]
mod tests;
