//! The cross-process download lock ([`DownloadLock`]): the CLI and the service never download at the
//! same time.

use super::*;

/// Cross-process download lock, under the download root.
pub(crate) const LOCK_FILE: &str = ".downloads.lock";

/// Exclusive cross-process download lock (`<root>/.downloads.lock`). Released on drop (and by
/// the OS when the process exits).
#[derive(Debug)]
pub(crate) struct DownloadLock {
    _file: std::fs::File,
}

impl DownloadLock {
    /// Take the lock if it is free; None when another process (or handle) holds it after
    /// [`crate::resources::export::train::LOCK_GRACE`] of retries. A child process spawned at the
    /// moment a lock file is open shares that open file until it execs, so a lock just released
    /// can look held for a moment (the same grace as `TrainLock`); a real holder keeps it for the
    /// whole download.
    pub fn try_acquire(root: &Path) -> Result<Option<Self>> {
        std::fs::create_dir_all(root).with_context(|| format!("creating {}", root.display()))?;
        let path = root.join(LOCK_FILE);
        let mut file = crate::private_dir::nofollow::open_or_create(&path)
            .with_context(|| format!("opening {}", path.display()))?;
        let waited = crate::fsx::lock_wait_with(
            &file,
            crate::fsx::LockKind::Exclusive,
            crate::fsx::deadline_after(crate::resources::export::train::LOCK_GRACE),
            crate::fsx::Pauses::fixed(Duration::from_millis(20)),
            || true,
        )
        .with_context(|| format!("locking {}", path.display()))?;
        match waited {
            crate::fsx::Waited::Held => {
                // For humans looking at a stuck lock; the OS lock is what counts.
                let _ = file.set_len(0);
                let _ = writeln!(file, "{}", std::process::id());
                Ok(Some(Self { _file: file }))
            }
            crate::fsx::Waited::TimedOut | crate::fsx::Waited::Stopped => Ok(None),
        }
    }

    /// Take the lock, polling for up to `wait` (forever when None) unless `stop` is set.
    pub fn acquire(root: &Path, wait: Option<Duration>, stop: &AtomicBool) -> Result<Self> {
        let started = Instant::now();
        let mut logged = false;
        loop {
            if let Some(l) = Self::try_acquire(root)? {
                return Ok(l);
            }
            if !logged {
                tracing::info!(
                    "another process is downloading ({}); waiting",
                    root.join(LOCK_FILE).display()
                );
                logged = true;
            }
            if stop.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
            if wait.is_some_and(|w| started.elapsed() >= w) {
                return Err(anyhow!(LockBusy));
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }
}

/// The download lock is held by another process.
#[derive(Debug, thiserror::Error)]
#[error("another process holds the download lock")]
pub(crate) struct LockBusy;
