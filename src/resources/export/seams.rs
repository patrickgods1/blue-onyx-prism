//! The download seam of the export stage machine: [`Fetcher`], and the real [`ManagerFetcher`]
//! (verified downloads through the download manager, a cancel stopping the download itself).
//! Tests swap it for the fake in `super::fake`. The other seam, [`CommandRunner`] (child
//! processes), is in `super::runner`.

use super::*;

/// Installs a verified resource (the real one goes through the download manager).
pub trait Fetcher: Send + Sync {
    /// Install `res` into `dir` (archives extracted, plain files placed), reporting
    /// `(bytes, total)`. Returns when installed; fails on a download error or `cancel`.
    fn fetch(
        &self,
        res: &'static Resource,
        dir: &Path,
        progress: &mut dyn FnMut(u64, u64),
        cancel: &AtomicBool,
    ) -> Result<()>;
}

/// Verified downloads through the shared [`Manager`] (same queue, lock, resume and SHA-256 checks
/// as every other download).
///
/// A cancel stops the download, not just the wait (RA resources-4): the job is queued as one
/// waiter's ([`Manager::enqueue_waiting`]) and [`manager::Waiter::give_up`] cancels it unless a
/// Download button, the service's provisioning or another fetch still wants it. A failed attempt
/// that the manager retries (`Failed { retry_at: Some(..) }`, the service) is waited out, still
/// honouring the cancel; only a final failure fails the fetch.
#[derive(Debug)]
pub struct ManagerFetcher {
    manager: Arc<Manager>,
}

impl ManagerFetcher {
    pub fn new(manager: Arc<Manager>) -> Self {
        Self { manager }
    }
}

impl Fetcher for ManagerFetcher {
    fn fetch(
        &self,
        res: &'static Resource,
        dir: &Path,
        progress: &mut dyn FnMut(u64, u64),
        cancel: &AtomicBool,
    ) -> Result<()> {
        let job = Job::into_dir(res, dir.to_path_buf());
        let key = job.key();
        // A remembered "installed" from before a removal would make enqueue a no-op.
        self.manager.forget(&key);
        let waiter = self.manager.enqueue_waiting(job);
        let mut told_retry: Option<u32> = None;
        loop {
            if cancel.load(Ordering::Relaxed) {
                if waiter.give_up() {
                    tracing::info!("stopped the download of {}", res.title);
                }
                return Err(anyhow!(Cancelled));
            }
            match self.manager.status(&key).map(|s| s.state) {
                Some(DownloadState::Installed) => return Ok(()),
                Some(DownloadState::Failed {
                    error,
                    retry_at: None,
                    ..
                }) => {
                    bail!("download of {} failed: {error}", res.title)
                }
                // Not final (QA-037): the manager tries again after its backoff; keep waiting.
                Some(
                    state @ DownloadState::Failed {
                        retry_at: Some(_),
                        attempts,
                        ..
                    },
                ) => {
                    if told_retry != Some(attempts) {
                        told_retry = Some(attempts);
                        // "download of X failed; retrying in N s", the model-state text.
                        tracing::info!("{} (cancel to stop it)", state.describe_for(res.title));
                    }
                }
                Some(DownloadState::Downloading { bytes, total }) if self.manager.is_alive() => {
                    progress(bytes, total)
                }
                _ if !self.manager.is_alive() => bail!(
                    "download of {} was not started: the download manager is not running; \
                     start the export or job again",
                    res.title
                ),
                _ => {}
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }
}

/// [`ManagerFetcher`] on a real download manager and a loopback server.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod fetcher_tests;
