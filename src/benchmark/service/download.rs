//! The built-in image sets a run downloads before it starts ([`download_datasets`]): queued on the
//! download manager, then waited for with a limit on every kind of standstill ([`DownloadWait`]).

use super::{ProgressView, RunContext, RunHandle};
use anyhow::Result;
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Queue the missing built-in datasets on the download manager and wait for them (progress in
/// the run's status). Returns warnings for sets that could not be downloaded.
pub(super) fn download_datasets(
    ctx: &RunContext,
    ids: &[String],
    h: &RunHandle,
) -> Result<Vec<String>> {
    let mut warnings = Vec::new();
    let Some(rctx) = &ctx.resources else {
        warnings.push(format!(
            "datasets {} are not downloaded and this server has no download manager \
             (run `blue-onyx-prism fetch --resource bench:<id>`)",
            ids.join(", ")
        ));
        return Ok(warnings);
    };
    let mut keys: Vec<(String, String)> = Vec::new();
    for id in ids {
        let rid = format!("{}{id}", crate::resources::catalog::BENCH_ID_PREFIX);
        match crate::resources::actions::download(rctx, &ctx.config, &rid, false) {
            Ok(msg) => {
                tracing::info!("benchmark: {msg}");
                if let Some(r) = crate::resources::catalog::bench_set(id) {
                    let dir = crate::resources::status::target_dir(&ctx.config, r);
                    keys.push((id.clone(), crate::resources::Job::into_dir(r, dir).key()));
                }
            }
            Err(e) => warnings.push(format!("dataset {id}: {e}")),
        }
    }
    let manager = rctx.provisioner.manager_for(&ctx.config);
    let mut wait = DownloadWait::new(Instant::now(), keys);
    loop {
        if h.is_cancelled() {
            return Err(super::super::Cancelled.into());
        }
        let step = wait.step(Instant::now(), |key| manager.status(key).map(|s| s.state));
        warnings.extend(step.warnings);
        if step.waiting.is_empty() {
            break;
        }
        let pct = if step.total > 0 {
            step.bytes as f64 * 100.0 / step.total as f64
        } else {
            0.0
        };
        h.set_progress(ProgressView {
            stage: "download".into(),
            percent: 0.0,
            text: format!(
                "downloading datasets {} ({pct:.0}%)",
                step.waiting.join(", ")
            ),
            ..Default::default()
        });
        std::thread::sleep(Duration::from_millis(250));
    }
    Ok(warnings)
}

/// How long the dataset downloads may make no progress at all (no state or byte count
/// changes) before the run goes on without the remaining sets (BM-06).
const DOWNLOAD_STALL: Duration = Duration::from_secs(5 * 60);
/// How long the download manager may not know a queued dataset before it counts as failed
/// (the key never appeared: a key mismatch, or the job was dropped).
const DOWNLOAD_UNKNOWN_GRACE: Duration = Duration::from_secs(15);

/// The wait for queued dataset downloads, as a pure state machine over the manager's job
/// states (tested without a manager): a set ends installed, failed (a warning), unknown to
/// the manager past [`DOWNLOAD_UNKNOWN_GRACE`] (a warning), or, when nothing moved for
/// [`DOWNLOAD_STALL`], every remaining set becomes a warning.
struct DownloadWait {
    /// (dataset id, manager key) still waited for.
    keys: Vec<(String, String)>,
    last_change: Instant,
    /// The states last seen (the stall detector compares these).
    last_seen: Vec<(String, Option<crate::resources::State>)>,
    /// Since when each id has had no state in the manager.
    unknown_since: HashMap<String, Instant>,
    stall: Duration,
    unknown_grace: Duration,
}

/// One look at the downloads.
#[derive(Debug, Default)]
struct WaitStep {
    /// Ids still downloading (empty: the wait is over).
    waiting: Vec<String>,
    /// New warnings (each set's failure is reported once).
    warnings: Vec<String>,
    bytes: u64,
    total: u64,
}

impl DownloadWait {
    fn new(now: Instant, keys: Vec<(String, String)>) -> Self {
        Self {
            keys,
            last_change: now,
            last_seen: Vec::new(),
            unknown_since: HashMap::new(),
            stall: DOWNLOAD_STALL,
            unknown_grace: DOWNLOAD_UNKNOWN_GRACE,
        }
    }

    fn step(
        &mut self,
        now: Instant,
        status: impl Fn(&str) -> Option<crate::resources::State>,
    ) -> WaitStep {
        use crate::resources::State;
        let mut step = WaitStep::default();
        let mut seen = Vec::new();
        for (id, key) in &self.keys {
            let state = status(key);
            seen.push((id.clone(), state.clone()));
            match state {
                Some(State::Installed) => {}
                Some(State::Failed { error, .. }) => step.warnings.push(format!(
                    "Dataset {id} could not be downloaded: {error}. The benchmark ran without \
                     it; check the network or the Resources page and run it again."
                )),
                None => {
                    let since = *self.unknown_since.entry(id.clone()).or_insert(now);
                    if now.duration_since(since) >= self.unknown_grace {
                        step.warnings.push(format!(
                            "Dataset {id} was queued for download but the download manager \
                             does not know it. The benchmark ran without it; download it from \
                             the Resources page (or `blue-onyx-prism fetch --resource \
                             bench:{id}`) and run it again."
                        ));
                    } else {
                        step.waiting.push(id.clone());
                    }
                }
                Some(other) => {
                    self.unknown_since.remove(id);
                    if let State::Downloading { bytes, total } = other {
                        step.bytes += bytes;
                        step.total += total;
                    }
                    step.waiting.push(id.clone());
                }
            }
        }
        if seen != self.last_seen {
            self.last_seen = seen;
            self.last_change = now;
        } else if !step.waiting.is_empty() && now.duration_since(self.last_change) >= self.stall {
            for id in std::mem::take(&mut step.waiting) {
                step.warnings.push(format!(
                    "Dataset {id} made no download progress for {} minutes. The download is \
                     stalled or waits behind another large download, so the benchmark ran \
                     without it; check the Resources page and run it again once it is \
                     installed.",
                    self.stall.as_secs() / 60
                ));
            }
        }
        // Finished and failed sets are reported once and dropped from the wait.
        self.keys.retain(|(id, _)| step.waiting.contains(id));
        step
    }
}

#[cfg(test)]
mod tests;
