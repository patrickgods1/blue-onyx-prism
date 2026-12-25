//! The download worker: `worker_loop` (queue, backoff, bounded retries, panic containment). Nothing
//! downloaded is executed here.
//!
//! Its parts:
//! - `http`: the HTTPS-only client, the download of one part to its `.partial`, and which errors are
//!   retried;
//! - `hash`: the SHA-256 helpers and the check of a finished download;
//! - `space`: the free disk space a download and its unpacking need;
//! - `install`: one job from the download to its place (download, verify, extract, swap in), which
//!   stops at a model file that is not ours.
//!
//! The cleanup of what interrupted installs leave is `super::leftovers`.

use super::*;

mod hash;
mod http;
mod install;
mod space;

pub use hash::*;
pub use http::*;
pub(crate) use install::*;
pub(crate) use space::*;

/// Now, in whole seconds since the Unix epoch (0 before it).
pub(crate) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub(super) fn worker_loop(shared: &Shared, rx: &Receiver<Msg>) {
    let _exit = WorkerExit(shared);
    // What interrupted installs left, before the first job (on this thread: a caller that starts
    // the manager under a lock does not wait for it). Skipped while another process downloads.
    super::leftovers::clean(
        &shared.opts.root,
        &[],
        SystemTime::now(),
        &mut Vec::new(),
        &|| shared.stop.load(Ordering::Relaxed),
    );
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            *shared.dead_reason.lock_recover() = Some(format!("creating its async runtime: {e}"));
            return;
        }
    };
    let client = match http_client() {
        Ok(c) => c,
        Err(e) => {
            *shared.dead_reason.lock_recover() = Some(format!("{e:#}"));
            return;
        }
    };
    let mut queue: VecDeque<(Job, u32)> = VecDeque::new();
    // (due, job, attempts so far)
    let mut retries: Vec<(Instant, Job, u32)> = Vec::new();
    loop {
        // Collect messages; block only when nothing is runnable.
        let msg = if queue.is_empty() {
            let next_due = retries.iter().map(|(d, _, _)| *d).min();
            match next_due {
                Some(d) => rx
                    .recv_timeout(d.saturating_duration_since(Instant::now()))
                    .ok(),
                None => rx.recv().ok().or(Some(Msg::Stop)),
            }
        } else {
            rx.try_recv().ok()
        };
        match msg {
            Some(Msg::Stop) => return,
            Some(Msg::Job(job)) => {
                let key = job.key();
                retries.retain(|(_, j, _)| j.key() != key);
                if !queue.iter().any(|(j, _)| j.key() == key) {
                    queue.push_back((*job, 0));
                }
                continue;
            }
            None => {}
        }
        if shared.stop.load(Ordering::Relaxed) {
            return;
        }
        let now = Instant::now();
        let (due, later): (Vec<_>, Vec<_>) = retries.drain(..).partition(|(d, _, _)| *d <= now);
        retries = later;
        for (_, job, attempts) in due {
            // One lock until it is queued: a retry that was cancelled while it waited stays cancelled, and a
            // cancel that comes now finds it queued.
            let cancels = shared.cancels.lock_recover();
            if cancels.keys.contains(&job.key()) {
                continue;
            }
            shared.set(&job, State::Queued);
            drop(cancels);
            queue.push_back((job, attempts));
        }
        let Some((job, attempts)) = queue.pop_front() else {
            continue;
        };
        #[cfg(test)]
        if job.resource.id == TEST_PANIC_ID {
            panic!("test: download worker panics");
        }
        let key = job.key();
        {
            let mut cancels = shared.cancels.lock_recover();
            if cancels.keys.contains(&key) {
                // Cancelled while queued: its status says so already.
                continue;
            }
            cancels.running = Some(key.clone());
            shared.abort.store(false, Ordering::SeqCst);
            if shared.stop.load(Ordering::SeqCst) {
                shared.abort.store(true, Ordering::SeqCst);
            }
        }
        let result = run_job(shared, &client, &rt, &job);
        // One lock until its state says so: a download asked for meanwhile is either `again` or finds this
        // one ended.
        let mut cancels = shared.cancels.lock_recover();
        cancels.running = None;
        let again = cancels.again.take();
        if cancels.keys.contains(&key) && result.is_err() && !shared.stop.load(Ordering::Relaxed) {
            let asked_again = again.is_some();
            if let Some(again) = again {
                // Never shown as failed: whoever asked again waits for this one.
                cancels.keys.remove(&key);
                shared.set(&again, State::Queued);
                queue.push_back((again, 0));
            } else {
                shared.set(
                    &job,
                    State::Failed {
                        error: CANCELLED.to_string(),
                        retry_at: None,
                        attempts,
                    },
                );
            }
            drop(cancels);
            tracing::info!("download of {} stopped: cancelled", job.resource.id);
            if asked_again {
                continue;
            }
            shared.emit(Event::Failed {
                key,
                id: job.resource.id,
                error: CANCELLED.to_string(),
                retry_at: None,
            });
            continue;
        }
        match result {
            Ok(()) => {
                shared.set(&job, State::Installed);
                drop(cancels);
                shared.emit(Event::Installed {
                    key: job.key(),
                    id: job.resource.id,
                    target: job.target.clone(),
                });
            }
            Err(e) => {
                if shared.stop.load(Ordering::Relaxed) {
                    return;
                }
                let attempts = attempts + 1;
                crate::metrics::DOWNLOADS
                    .failures
                    .fetch_add(1, Ordering::Relaxed);
                let mut error = format!("{e:#}");
                let retryable = retryable(&e);
                let exhausted = shared.opts.max_attempts.is_some_and(|max| attempts >= max);
                let retry = shared.opts.retry && retryable && !exhausted;
                if shared.opts.retry && retryable && exhausted {
                    error = format!(
                        "{error} (gave up after {attempts} attempts; {}{})",
                        network_advice(&e),
                        retry_advice(job.resource)
                    );
                }
                let delay = (shared.opts.backoff)(attempts);
                let retry_at = retry.then(|| SystemTime::now() + delay);
                shared.set(
                    &job,
                    State::Failed {
                        error: error.clone(),
                        retry_at: retry_at.map(|t| {
                            t.duration_since(SystemTime::UNIX_EPOCH)
                                .map_or(0, |d| d.as_secs())
                        }),
                        attempts,
                    },
                );
                drop(cancels);
                tracing::warn!(
                    "download of {} failed (attempt {attempts}): {error}{}",
                    job.resource.id,
                    if retry {
                        format!("; retrying in {} s", delay.as_secs())
                    } else {
                        String::new()
                    }
                );
                shared.emit(Event::Failed {
                    key: job.key(),
                    id: job.resource.id,
                    error,
                    retry_at,
                });
                if retry {
                    retries.push((Instant::now() + delay, job, attempts));
                }
            }
        }
    }
}

/// What to check before trying again: nothing on the network when a file operation here failed.
fn network_advice(e: &anyhow::Error) -> &'static str {
    let network = e.chain().any(|c| c.is::<reqwest::Error>());
    if !network && e.chain().any(|c| c.is::<std::io::Error>()) {
        ""
    } else {
        "check the network connection, proxy and firewall, then "
    }
}

/// How to start a download again by hand. Only what [`crate::resources::catalog::find`] resolves
/// has a Download button and a `fetch` command; the training pins (`autolabel:*`, `train-base:*`)
/// come back with the job that needs them, and so do the weights and the tools of an export.
fn retry_advice(res: &Resource) -> String {
    let here = crate::resources::catalog::Platform::current();
    match crate::resources::catalog::find(res.id, here.os, here.arch) {
        Some(r) if !matches!(r.kind, ResourceKind::ExportModel | ResourceKind::Tool) => format!(
            "press Download on the Config page or run `{}`",
            fetch_command(res)
        ),
        _ => "start again what asked for this download".to_string(),
    }
}

/// Resource id whose job panics the worker (tests of RS-04 only).
#[cfg(test)]
const TEST_PANIC_ID: &str = "model:test-worker-panic";

#[cfg(test)]
mod tests;
