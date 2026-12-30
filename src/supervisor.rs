//! Automatic recovery of models that failed while serving.
//!
//! A model whose inference got stuck or whose runtime session died is marked `Failed` by its
//! worker ([`crate::worker`], `collect_watched` / [`crate::backend::SessionDead`]). Without
//! this module it stayed that way until an operator saved the config or restarted the service,
//! which is how the upstream blue-onyx service "stopped detecting" after days of uptime. Each
//! generation runs one supervisor thread ([`spawn`]) that polls the workers and reloads such a
//! model through [`ModelRegistry::recover_model`] (a fresh worker on the model's planned
//! devices; the stuck thread is left behind, see `registry::retire::retire_worker`).
//!
//! The reload waits for a backoff that doubles with every consecutive failure, from
//! [`FIRST_DELAY`] to at most [`MAX_DELAY`], and the count resets once the model has served for
//! [`STABLE`]. A device that hangs is not loaded on again while it does: the reload's candidate
//! walk skips it (the worker's), so the model lands on the next one, CPU last.
//! An automatic reload that loads on no device goes on the same schedule: the device may come
//! back, and the model has shown it can load. Other models that failed to *load* are not retried
//! here: their file, family or runtime needs fixing, and the resource watcher reloads them when
//! a download lands. A config change wins over all of this: it uses the current config, it is
//! not an automatic reload, and a disabled model leaves the list.
//!
//! The second duty: a model serving on a fallback because a better candidate had no memory or
//! lost its device ([`crate::backend::plan::Better`]) gets that candidate tried again with a long
//! backoff ([`UPGRADE_FIRST_DELAY`] to [`UPGRADE_MAX_DELAY`]; each try costs a compile), beside
//! the worker serving, which it replaces only if it loads. No try starts during a benchmark or
//! while the training queue is busy (`server::training_queue_busy`).
//! Tries of a device that hangs are held (`crate::worker::hung_device`, audit 2026-11 RA-082):
//! a call into it has not returned or a reaper still waits on it, and each try would leave one
//! more backend that cannot be freed. The model stays where it serves and the schedule keeps its
//! place; tries resume once the device answers. One that never does is tried again only after a
//! restart of the service.
//!
//! The decision logic is the pure [`Recovery`] and [`Upgrades`]; the thread only feeds them the
//! workers' states.
//!
//! [`ModelRegistry::recover_model`]: crate::registry::ModelRegistry::recover_model

use crate::backend::plan::Better;
use crate::server::AppState;
use crate::startup::ModelState;
use crate::sync::LockExt;
use crate::worker::WorkerHandle;
use std::collections::{HashMap, HashSet};
use std::sync::Weak;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};

/// Delay before the first automatic reload of a model that failed while serving.
pub const FIRST_DELAY: Duration = Duration::from_secs(10);
/// Longest delay between two automatic reloads of the same model.
pub const MAX_DELAY: Duration = Duration::from_secs(60 * 60);
/// A model that has served this long since its last automatic reload starts over at
/// [`FIRST_DELAY`] when it fails again.
pub const STABLE: Duration = Duration::from_secs(10 * 60);
/// Delay before the first new try of a better device that had no memory or was lost. Long:
/// memory held by something else rarely frees within minutes, and each try costs a compile.
pub const UPGRADE_FIRST_DELAY: Duration = Duration::from_secs(5 * 60);
/// Longest delay between two tries of a better device.
pub const UPGRADE_MAX_DELAY: Duration = Duration::from_secs(60 * 60);
/// How often the supervisor looks at the workers.
const POLL: Duration = Duration::from_millis(500);

/// What the supervisor needs to know about a worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Serving.
    Ready,
    /// Marked `Failed` after it had loaded (a stuck inference or a dead session), or its
    /// worker thread panicked (while loading too).
    Stuck,
    /// An automatic reload that loaded on no device: the model is still down.
    ReloadFailed,
    /// Loading, or failed to load (not the supervisor's business).
    Other,
}

impl Status {
    /// The status of `w` now.
    pub fn of(w: &WorkerHandle) -> Self {
        match w.state.get() {
            ModelState::Ready => Status::Ready,
            ModelState::Failed(_) if w.is_stuck() => Status::Stuck,
            ModelState::Failed(_) if w.is_recovery() => Status::ReloadFailed,
            _ => Status::Other,
        }
    }
}

/// One model's reload history.
#[derive(Debug, Clone, Copy)]
struct Attempts {
    /// Automatic reloads done so far in this failure streak.
    count: u32,
    /// Earliest time of the next reload.
    next: Instant,
    /// When the last reload was done (`None`: the model is waiting for its first one).
    last_reload: Option<Instant>,
}

/// A reload the supervisor decided on (see [`Recovery::due`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reload {
    pub name: String,
    /// 1 for the first automatic reload of this failure streak.
    pub attempt: u32,
    /// Delay before the next reload, should the model fail again.
    pub next_delay: Duration,
}

/// The delay before try number `attempt` (1-based; 0 counts as 1) of a doubling backoff:
/// `first` doubled per earlier try, at most `max` (the doublings stop at 16, so no shift or
/// multiplication overflows).
fn doubling(first: Duration, max: Duration, attempt: u32) -> Duration {
    let doublings = attempt.saturating_sub(1).min(16);
    first.checked_mul(1u32 << doublings).unwrap_or(max).min(max)
}

/// The pure reload schedule: feed it every worker's [`Status`] and it says which models to
/// reload now.
#[derive(Debug, Default)]
pub struct Recovery {
    models: HashMap<String, Attempts>,
}

impl Recovery {
    /// The delay before automatic reload number `attempt` (1-based): [`FIRST_DELAY`] doubled
    /// per earlier attempt, at most [`MAX_DELAY`].
    pub fn delay(attempt: u32) -> Duration {
        doubling(FIRST_DELAY, MAX_DELAY, attempt)
    }

    /// Update the schedule with the workers' states at `now` and return the models to reload
    /// now, in the order given. Models no longer listed are forgotten.
    pub fn due<'a>(
        &mut self,
        now: Instant,
        workers: impl IntoIterator<Item = (&'a str, Status)>,
    ) -> Vec<Reload> {
        let mut seen: Vec<&str> = Vec::new();
        let mut out = Vec::new();
        for (name, status) in workers {
            seen.push(name);
            match status {
                Status::Stuck | Status::ReloadFailed => {
                    let a = self.models.entry(name.to_string()).or_insert(Attempts {
                        count: 0,
                        next: now + Self::delay(1),
                        last_reload: None,
                    });
                    if now < a.next {
                        continue;
                    }
                    a.count = a.count.saturating_add(1);
                    a.last_reload = Some(now);
                    let next_delay = Self::delay(a.count.saturating_add(1));
                    a.next = now + next_delay;
                    out.push(Reload {
                        name: name.to_string(),
                        attempt: a.count,
                        next_delay,
                    });
                }
                Status::Ready => {
                    let stable = self.models.get(name).is_some_and(|a| {
                        a.last_reload
                            .is_some_and(|t| now.saturating_duration_since(t) >= STABLE)
                    });
                    if stable {
                        self.models.remove(name);
                    }
                }
                Status::Other => {}
            }
        }
        self.models.retain(|n, _| seen.contains(&n.as_str()));
        out
    }

    /// Models with a reload history (for tests and diagnostics).
    pub fn tracked(&self) -> usize {
        self.models.len()
    }
}

/// One model's tries of its better device.
#[derive(Debug, Clone, Copy)]
struct Tries {
    /// The device being tried (another one starts over).
    device: crate::backend::spec::Device,
    /// Tries done so far.
    count: u32,
    /// Earliest time of the next try.
    next: Instant,
}

/// A new try of a better device the supervisor decided on (see [`Upgrades::due`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Upgrade {
    pub name: String,
    pub better: Better,
    /// 1 for the first try.
    pub attempt: u32,
    /// Delay before the next try, should this one fail.
    pub next_delay: Duration,
}

/// The pure schedule of [`Upgrade`]s: feed it the serving models that have a better device, and
/// it says which to try now.
#[derive(Debug, Default)]
pub struct Upgrades {
    models: HashMap<String, Tries>,
}

impl Upgrades {
    /// The delay before try number `attempt` (1-based): [`UPGRADE_FIRST_DELAY`] doubled per
    /// earlier try, at most [`UPGRADE_MAX_DELAY`].
    pub fn delay(attempt: u32) -> Duration {
        doubling(UPGRADE_FIRST_DELAY, UPGRADE_MAX_DELAY, attempt)
    }

    /// Update the schedule at `now` with the models listed and return those to try now, in the
    /// order given. A model no longer listed (it moved, stopped, or tries ended) is forgotten;
    /// one listed with its `trying` flag set has a try under way, which keeps its place in the
    /// schedule. While `busy` (a GPU job runs) nothing starts and the time still passes.
    pub fn due<'a>(
        &mut self,
        now: Instant,
        models: impl IntoIterator<Item = (&'a str, &'a Better, bool)>,
        busy: bool,
    ) -> Vec<Upgrade> {
        let mut seen: Vec<&str> = Vec::new();
        let mut out = Vec::new();
        for (name, better, trying) in models {
            seen.push(name);
            let device = better.candidate.device;
            let a = self.models.entry(name.to_string()).or_insert(Tries {
                device,
                count: 0,
                next: now + Self::delay(1),
            });
            if a.device != device {
                *a = Tries {
                    device,
                    count: 0,
                    next: now + Self::delay(1),
                };
            }
            if busy || trying || now < a.next {
                continue;
            }
            a.count = a.count.saturating_add(1);
            let next_delay = Self::delay(a.count.saturating_add(1));
            a.next = now + next_delay;
            out.push(Upgrade {
                name: name.to_string(),
                better: better.clone(),
                attempt: a.count,
                next_delay,
            });
        }
        self.models.retain(|n, _| seen.contains(&n.as_str()));
        out
    }

    /// Models on the schedule (for tests and diagnostics).
    pub fn tracked(&self) -> usize {
        self.models.len()
    }
}

/// Which models' better-device tries are held because that device hangs (see the module docs), so
/// the hold and its end are each logged once.
#[derive(Debug, Default)]
pub(crate) struct Holds {
    held: HashSet<String>,
}

/// What [`Holds::note`] logged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HoldChange {
    Held,
    Released,
}

impl Holds {
    /// Record whether `name`'s try of `better` is held now (`hung`: why). Logs and returns the
    /// change, if any.
    pub(crate) fn note(
        &mut self,
        name: &str,
        better: &Better,
        hung: Option<&crate::worker::Hung>,
    ) -> Option<HoldChange> {
        let device = better.candidate.device;
        match hung {
            Some(h) if self.held.insert(name.to_string()) => {
                warn!(
                    model = %name,
                    device = %device,
                    "not trying the better device again: {h}; the model keeps serving where it \
                     is"
                );
                Some(HoldChange::Held)
            }
            None if self.held.remove(name) => {
                info!(
                    model = %name,
                    device = %device,
                    "the better device may be tried again; its tries resume"
                );
                Some(HoldChange::Released)
            }
            _ => None,
        }
    }

    /// Forget models no longer listed with a better device.
    pub(crate) fn forget_others<'a>(&mut self, listed: impl IntoIterator<Item = &'a str>) {
        let listed: HashSet<&str> = listed.into_iter().collect();
        self.held.retain(|n| listed.contains(n.as_str()));
    }

    /// Models whose tries are held (tests).
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.held.len()
    }
}

/// Start the supervisor thread of a generation: it polls the generation's workers until
/// `generation` is cancelled (or the state is gone), reloads models that failed while serving on
/// the schedule of [`Recovery`], and tries better devices on the schedule of [`Upgrades`].
pub fn spawn(state: Weak<AppState>, generation: CancellationToken) -> Option<JoinHandle<()>> {
    std::thread::Builder::new()
        .name("supervisor".into())
        .spawn(move || {
            let mut recovery = Recovery::default();
            let mut upgrades = Upgrades::default();
            let mut holds = Holds::default();
            loop {
                if generation.is_cancelled() {
                    return;
                }
                std::thread::sleep(POLL);
                if generation.is_cancelled() {
                    return;
                }
                let Some(state) = state.upgrade() else {
                    return;
                };
                let workers = state.registry.workers();
                let mut statuses: Vec<(String, Status)> = Vec::new();
                let mut better: Vec<(String, Better, bool)> = Vec::new();
                for w in &workers {
                    let status = Status::of(w);
                    let replacing = state.registry.is_replacing(&w.name);
                    if status == Status::Ready
                        && let Some(b) = w.better()
                    {
                        let hung = crate::worker::hung_device(&b.candidate.device);
                        holds.note(&w.name, &b, hung.as_ref());
                        // A held try keeps its place in the schedule, like one under way.
                        better.push((w.name.clone(), b, replacing || hung.is_some()));
                    }
                    // A model with a replacement on the way waits for its outcome.
                    let status = if replacing { Status::Other } else { status };
                    statuses.push((w.name.clone(), status));
                }
                drop(workers);
                holds.forget_others(better.iter().map(|(n, _, _)| n.as_str()));
                let now = Instant::now();
                let due = recovery.due(now, statuses.iter().map(|(n, s)| (n.as_str(), *s)));
                for r in due {
                    recover(&state, &r);
                }
                let tries = upgrades.due(
                    now,
                    better.iter().map(|(n, b, t)| (n.as_str(), b, *t)),
                    state.benchmark.is_running() || crate::server::training_queue_busy(),
                );
                for u in tries {
                    try_better(&state, &u);
                }
            }
        })
        .map_err(|e| warn!("could not spawn the model supervisor: {e}"))
        .ok()
}

/// Do the automatic reload `r`.
fn recover(state: &AppState, r: &Reload) {
    let why = state
        .registry
        .by_name(&r.name)
        .and_then(|w| match w.state.get() {
            ModelState::Failed(m) => Some(m),
            _ => None,
        })
        .unwrap_or_default();
    error!(
        model = %r.name,
        attempt = r.attempt,
        next_retry_secs = r.next_delay.as_secs(),
        "model failed while serving ({why}); reloading it automatically"
    );
    // Under the lock of config changes, so this cannot act on a config one is replacing.
    let done = {
        let _one = state.apply_lock.lock_recover();
        state.registry.recover_model(&r.name, &state.running())
    };
    match done {
        Ok(_) => info!(model = %r.name, "automatic reload started"),
        Err(e) => warn!(
            model = %r.name,
            "automatic reload did not start: {e:#}; next try in {} s",
            r.next_delay.as_secs()
        ),
    }
}

/// Start the try `u` of a better device.
fn try_better(state: &AppState, u: &Upgrade) {
    let device = u.better.candidate.device;
    info!(
        model = %u.name,
        device = %device,
        attempt = u.attempt,
        next_retry_secs = u.next_delay.as_secs(),
        "trying the better device again ({}), beside the worker serving",
        u.better.reason
    );
    let started = {
        let _one = state.apply_lock.lock_recover();
        state
            .registry
            .retry_better(&u.name, &state.running(), &u.better)
    };
    if let Err(e) = started {
        warn!(model = %u.name, device = %device, "could not try the better device: {e:#}");
    }
}

#[cfg(test)]
mod tests;
