//! The sweeper: the background thread that prunes the saved images, asks the collector to prune the
//! dataset and runs the storage sweep ([`spawn_sweeper`]), the free-space check with its warning
//! ([`free_space_warning`]), and the bounded join of a stopping thread ([`join_within`]).

use super::{BYTES_PER_MB, prune_saved_images, refused_folder};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// Free space under the data root below which the sweeper warns, in MB.
pub const MIN_FREE_MB: u64 = 1024;
/// Time between sweeps.
pub const SWEEP_INTERVAL: Duration = Duration::from_secs(10 * 60);
/// Delay before the first sweep after startup.
pub const FIRST_SWEEP_DELAY: Duration = Duration::from_secs(30);
/// A persisting low-space condition is logged at most this often.
pub const FREE_SPACE_WARN_INTERVAL: Duration = Duration::from_secs(60 * 60);

/// A warning text when the file system holding `data_root` has less than `min_free_mb` MB
/// available. None when there is enough, or when the space cannot be determined.
pub fn free_space_warning(data_root: &Path, min_free_mb: u64) -> Option<String> {
    low_space_message(data_root, free_bytes(data_root)?, min_free_mb)
}

/// Bytes available to this process on the file system holding `path`, None when unknown. The path
/// may not exist yet: the nearest existing ancestor is asked.
pub fn free_bytes(path: &Path) -> Option<u64> {
    // `./`: above a relative path (a `--dir`) that is not there yet is the current folder.
    let path = Path::new(".").join(path);
    let probe = path.ancestors().find(|p| p.exists())?;
    // Some network and FUSE file systems answer 0 of 0 bytes: that says nothing, not "full".
    fs4::statvfs(probe)
        .ok()
        .filter(|s| s.total_space() > 0)
        .map(|s| s.available_space())
}

/// The low-space warning for `free_bytes` under `data_root`, None at or above `min_free_mb`.
pub fn low_space_message(data_root: &Path, free_bytes: u64, min_free_mb: u64) -> Option<String> {
    (free_bytes < min_free_mb.saturating_mul(BYTES_PER_MB)).then(|| {
        format!(
            "low disk space under {}: {} MB free (threshold {} MB); saved images, logs, caches and downloads may fail",
            data_root.display(),
            free_bytes / BYTES_PER_MB,
            min_free_mb
        )
    })
}

/// What the sweeper does on one tick, resolved from the current config.
#[derive(Debug, Clone)]
pub struct SweeperConfig {
    /// Saved-image folder (`save_image_path`); None = no pruning.
    pub save_image_dir: Option<PathBuf>,
    /// `save_image_max_age_days` (0 = unlimited).
    pub max_age_days: u32,
    /// `save_image_max_mb` (0 = unlimited).
    pub max_mb: u64,
    /// Directory whose free space is watched.
    pub data_root: PathBuf,
    /// Warn below this many MB free (normally [`MIN_FREE_MB`]).
    pub min_free_mb: u64,
    /// The dataset collector's settings (`collect`): every tick asks the collector thread to
    /// apply the caps when the folder exists, whether collection is on or not; it walks the folder
    /// only when a cap may have work ([`crate::collect::store::Store::prune_if_due`]).
    pub dataset: Option<crate::collect::CollectSettings>,
    /// The storage sweep ([`crate::storage::sweep`]): on the first tick, then once every
    /// [`crate::storage::sweep::INTERVAL`]. None = never.
    pub storage: Option<crate::storage::Settings>,
}

/// True when a low-space warning may be logged now (never yet, or the last is old enough).
fn may_warn(last: Option<Instant>, now: Instant) -> bool {
    last.is_none_or(|t| now.saturating_duration_since(t) >= FREE_SPACE_WARN_INTERVAL)
}

/// Whether the storage sweep is due: never run yet, or [`crate::storage::sweep::INTERVAL`] ago.
fn storage_due(last: Option<Instant>, now: Instant) -> bool {
    last.is_none_or(|t| now.saturating_duration_since(t) >= crate::storage::sweep::INTERVAL)
}

/// One sweep: prune the saved images, then check free space (`last_warn` throttles the log),
/// then the storage sweep when it is due (`last_storage`), which checks `shutdown` between items.
fn sweep(
    cfg: &SweeperConfig,
    last_warn: &mut Option<Instant>,
    last_storage: &mut Option<Instant>,
    shutdown: &CancellationToken,
) {
    if let Some(dir) = &cfg.save_image_dir
        && !refused_folder("save_image_path", dir, &cfg.data_root)
        && let Err(e) = prune_saved_images(dir, cfg.max_age_days, cfg.max_mb, shutdown)
    {
        tracing::warn!("saved-image retention: {e:#}");
    }
    if shutdown.is_cancelled() {
        return;
    }
    // The dataset prune deletes only frames inside the collector's day folders, so a
    // `collect.dir` the web UI would refuse is still pruned (the start warning names it).
    if let Some(ds) = &cfg.dataset {
        crate::collect::global().request_prune(ds.clone());
    }
    match free_space_warning(&cfg.data_root, cfg.min_free_mb) {
        Some(msg) => {
            let now = Instant::now();
            if may_warn(*last_warn, now) {
                tracing::warn!("{msg}");
                *last_warn = Some(now);
            }
        }
        None => *last_warn = None,
    }
    if let Some(st) = &cfg.storage {
        let now = Instant::now();
        if storage_due(*last_storage, now) {
            *last_storage = Some(now);
            crate::storage::sweep::run(st, shutdown);
        }
    }
}

/// Run [`prune_saved_images`] and the free-space check every [`SWEEP_INTERVAL`] (first after
/// [`FIRST_SWEEP_DELAY`]), and the storage sweep once a day, until `shutdown`. `settings` is called on every tick, so config
/// changes apply at once. Between ticks the thread is parked ([`crate::sync::nap`]), so it wakes
/// once per interval. The thread runs below normal priority
/// ([`crate::backend::priority::lower_this_thread`]). Once `shutdown` is cancelled the thread
/// ends within one item of the storage sweep or one saved-image prune; join it with
/// [`join_within`].
#[allow(
    clippy::expect_used,
    reason = "the OS can create one more thread; without it the sweeper cannot exist, and it \
              is a best-effort helper, so a failure to spawn aborts startup loudly"
)]
pub fn spawn_sweeper(
    settings: Arc<dyn Fn() -> SweeperConfig + Send + Sync>,
    shutdown: CancellationToken,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("retention".into())
        .spawn(move || {
            crate::backend::priority::lower_this_thread(
                crate::backend::priority::ThreadRole::Background,
            );
            let mut last_warn = None;
            let mut last_storage = None;
            let mut delay = FIRST_SWEEP_DELAY;
            // `nap` parks the thread for the whole interval (no wake-up in between) and returns
            // false at once when `shutdown` or a parent token is cancelled.
            while crate::sync::nap(delay, &shutdown) && !shutdown.is_cancelled() {
                sweep(&settings(), &mut last_warn, &mut last_storage, &shutdown);
                delay = SWEEP_INTERVAL;
            }
        })
        .expect("spawning the retention thread (OS thread limit or out of memory)")
}

/// Join `handle` if its thread ends by `deadline` (polled every 10 ms; std has no timed join).
/// Err(handle) when it is still running then: the caller warns and leaves it (detached when the
/// handle drops). A thread that panicked counts as ended, with a warning naming `what`.
pub fn join_within(
    handle: std::thread::JoinHandle<()>,
    deadline: Instant,
    what: &str,
) -> std::result::Result<(), std::thread::JoinHandle<()>> {
    while !handle.is_finished() {
        if Instant::now() >= deadline {
            return Err(handle);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    if handle.join().is_err() {
        tracing::warn!("the {what} thread panicked while stopping");
    }
    Ok(())
}

#[cfg(test)]
mod tests;
