//! Replacing, starting or stopping one model's worker without touching the others: a config
//! change ([`ModelRegistry::reload_model`]), the supervisor's reload and its tries of a better
//! device, and room for the next generation ([`ModelRegistry::yield_model`]). Which
//! worker serves meanwhile, and when the new one takes over, is in [`super`], "Replacing a model
//! that serves".

use super::retire::{OpensGate, Stop};
use super::slots::{Replacement, WorkerSlot};
use super::start::{SpawnOptions, Spawner, preprocess_threads};
use super::{
    ModelPlan, ModelRegistry, PlanOutcome, Served, normalize_name, plan, plan_model, validate_names,
};
use crate::backend::Runtimes;
use crate::backend::plan::Better;
use crate::config::Config;
use crate::resources::provision::Provision;
use crate::startup::ModelState;
use crate::sync::LockExt;
use crate::worker::{GateWait, LoadGate, MakeRoom, WorkerHandle};
use anyhow::{Result, bail};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

/// The model a reload is about.
#[derive(Clone, Copy)]
pub(super) struct ModelAt<'a> {
    pub(super) sp: &'a Spawner,
    pub(super) config: &'a Config,
    /// Its normalized name.
    pub(super) key: &'a str,
}

/// What [`ModelRegistry::reload_model`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reload {
    /// A new worker was spawned (replacing the old one, if any); the text names where it is
    /// headed ("OpenVINO CPU", "auto").
    Spawned {
        name: String,
        device: String,
        /// An old worker was replaced (false: the model was not served before).
        replaced: bool,
    },
    /// The model is no longer served (disabled or removed); its worker stops once its requests
    /// are answered.
    Stopped { name: String },
    /// Not served before and not enabled now: nothing to do.
    Unchanged { name: String },
}

impl Reload {
    /// "reloading IPcam-general on OpenVINO CPU", "loading x on auto", "stopping yolo26s".
    pub fn describe(&self) -> String {
        match self {
            Reload::Spawned {
                name,
                device,
                replaced: true,
            } => format!("reloading {name} on {device}"),
            Reload::Spawned { name, device, .. } => format!("loading {name} on {device}"),
            Reload::Stopped { name } => format!("stopping {name}"),
            Reload::Unchanged { name } => format!("{name} unchanged"),
        }
    }
}

/// The spec, label and planned devices helpers need the runtimes lock; a reload must not wait
/// behind a model that is compiling, so it only tries.
pub(super) fn try_lock_runtimes(
    rt: &Mutex<Runtimes>,
) -> Option<std::sync::MutexGuard<'_, Runtimes>> {
    rt.try_lock_recover()
}

/// How long a reload waits for the runtimes lock before planning without it (PL-11): a model
/// compiling on another worker holds the lock for the whole compile (minutes on a first GPU
/// compile), and the config-save path must not wait for that.
pub const RELOAD_LOCK_WAIT: Duration = Duration::from_secs(2);

/// [`try_lock_runtimes`], retried for at most `wait` (None: still busy).
pub(super) fn lock_runtimes_within(
    rt: &Mutex<Runtimes>,
    wait: Duration,
) -> Option<std::sync::MutexGuard<'_, Runtimes>> {
    try_lock_within(rt, wait)
}

/// Try to lock `m` for at most `wait`, polling (std has no timed mutex lock).
fn try_lock_within<T>(m: &Mutex<T>, wait: Duration) -> Option<std::sync::MutexGuard<'_, T>> {
    let deadline = Instant::now() + wait;
    loop {
        if let Some(g) = m.try_lock_recover() {
            return Some(g);
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Longest a `swap-{name}` thread sleeps on its replacement's [`LoadGate`] before it looks
/// again whether the replacement is still pending (a `make_room` may have put it in place
/// already, with no cancel). The gate's opening and a cancel wake it at once, so this only
/// bounds how long a thread outlives a replacement that left pending that way.
const SWAP_RECHECK: Duration = Duration::from_secs(1);

/// How often a `swap-{name}` thread looks at a replacement whose gate is open while it is still
/// `Initializing`: it waits for a download (the gate opens before that wait) or compiles after
/// one. The worker's own download poll ([`crate::worker`]'s 250 ms `POLL`).
const SWAP_DOWNLOAD_POLL: Duration = Duration::from_millis(250);

/// How a `swap-{name}` wait ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SwapEnd {
    Ready,
    Failed,
    /// Cancelled, or no longer the pending replacement.
    Gone,
}

/// The `swap-{name}` thread's wait for its replacement: until it is `Ready` or `Failed`, its
/// token is cancelled, or `pending` says it is no longer the pending replacement. It sleeps on
/// the replacement's [`LoadGate`] (which opens right after the load, the state already set)
/// for at most `recheck` at a time, and looks every `download_poll` while the gate is open and
/// the model still `Initializing` (a download wait). Returns the end and how many times it
/// looked at the state (tests check the wait does not spin).
fn await_replacement(
    state: &crate::startup::StateHandle,
    gate: &LoadGate,
    stop: &CancellationToken,
    pending: impl Fn() -> bool,
    recheck: Duration,
    download_poll: Duration,
) -> (SwapEnd, u32) {
    let mut looks = 0u32;
    loop {
        looks = looks.saturating_add(1);
        if stop.is_cancelled() || !pending() {
            return (SwapEnd::Gone, looks);
        }
        match state.get() {
            ModelState::Ready => return (SwapEnd::Ready, looks),
            ModelState::Failed(_) => return (SwapEnd::Failed, looks),
            ModelState::Initializing if gate.is_open() => {
                if !crate::sync::nap(download_poll, stop) {
                    return (SwapEnd::Gone, looks);
                }
            }
            ModelState::Initializing => {
                if gate.wait_timeout(stop, recheck) == GateWait::Cancelled {
                    return (SwapEnd::Gone, looks);
                }
            }
        }
    }
}

impl Served {
    fn is_pending(&self, key: &str, id: u64) -> bool {
        self.read().pending.get(key).is_some_and(|r| r.id == id)
    }

    /// A replacement's first candidate has no memory beside the worker it replaces: put it in
    /// that worker's place and retire that worker. True when there was one to retire.
    fn make_room(&self, key: &str, id: u64) -> bool {
        let old = {
            let mut s = self.write();
            if s.pending.get(key).is_none_or(|r| r.id != id) {
                return false;
            }
            let Some(r) = s.pending.remove(key) else {
                return false;
            };
            // QA-119: a replacement loaded beside the old worker left the stats alone, and the
            // swap thread that would hand them over sees it taken over and returns. It now loads
            // from scratch: its requested device, no execution provider yet (leaf locks).
            r.slot.handle.metrics.begin_load(r.requested);
            s.install(key, r.slot)
        };
        let Some(old) = old else {
            return false;
        };
        self.retire_for_room(old);
        true
    }

    /// A background replacement finished loading (`failed`: on no device). It takes over,
    /// unless it was a retry of a better device that failed: the current worker is then
    /// untouched, and tries stop when the failure will not pass.
    fn finish_replacement(&self, key: &str, id: u64, failed: bool) {
        let mut s = self.write();
        if s.pending.get(key).is_none_or(|r| r.id != id) {
            return;
        }
        let Some(r) = s.pending.remove(key) else {
            return;
        };
        let name = r.slot.handle.name.clone();
        if failed && r.upgrade {
            let current = s.current(key).map(|w| w.handle.clone());
            // The verdict lands under the lock that removed the try: whoever sees the try over
            // (`is_replacing` false) sees its outcome too. `better` is a leaf mutex.
            let still = r.slot.handle.better();
            if still.is_none()
                && let Some(c) = &current
            {
                c.clear_better();
            }
            drop(s);
            match (still, current) {
                (Some(b), _) => {
                    info!(
                        model = %name,
                        device = %b.candidate.device,
                        "the better device still fails ({}); staying where it serves",
                        b.reason
                    );
                }
                (None, Some(_)) => {
                    let text = r.slot.handle.state.describe();
                    info!(
                        model = %name,
                        "the better device failed for a reason that will not pass ({text}); not \
                         trying it again"
                    );
                }
                (None, None) => {}
            }
            self.retire(r.slot, Stop::at_once());
            return;
        }
        // A replacement loaded beside the old worker left the stats alone; they are its now.
        if failed {
            r.slot.handle.metrics.begin_load(r.requested);
        } else {
            r.slot.handle.metrics.set_requested_device(r.requested);
        }
        let device = r.slot.handle.loaded_device();
        let upgrade = r.upgrade;
        let old = s.install(key, r.slot);
        drop(s);
        match (upgrade, device) {
            (true, Some(device)) => {
                warn!(model = %name, device = %device, "model moved back to its better device");
            }
            (false, Some(device)) => {
                info!(model = %name, device = %device, "replacement ready; it serves from now on");
            }
            (_, None) => warn!(
                model = %name,
                "the replacement failed to load; it takes over so its error shows"
            ),
        }
        if let Some(old) = old {
            let how = Stop::draining(&old.handle);
            self.retire(old, how);
        }
    }

    /// Start the `swap-{name}` thread of the replacement `handle` of `key`.
    fn watch_replacement(
        self: &Arc<Self>,
        key: String,
        id: u64,
        handle: Arc<WorkerHandle>,
        stop: CancellationToken,
    ) {
        let served = self.clone();
        let spawned = std::thread::Builder::new()
            .name(format!("swap-{}", handle.name))
            .spawn({
                let key = key.clone();
                move || {
                    let (end, _) = await_replacement(
                        &handle.state,
                        &handle.load_gate(),
                        &stop,
                        || served.is_pending(&key, id),
                        SWAP_RECHECK,
                        SWAP_DOWNLOAD_POLL,
                    );
                    match end {
                        SwapEnd::Ready => served.finish_replacement(&key, id, false),
                        SwapEnd::Failed => served.finish_replacement(&key, id, true),
                        SwapEnd::Gone => {}
                    }
                }
            });
        match spawned {
            Ok(thread) => self.keep_thread(Some(thread)),
            Err(e) => {
                warn!(model = %key, "could not spawn a thread to swap a reloaded model: {e}");
                self.finish_replacement(&key, id, false);
            }
        }
    }
}

impl ModelRegistry {
    /// Reload model `name` from `config` without touching the others: a model that serves gets
    /// a new worker in the background and the old one keeps answering until that is Ready (see
    /// the module docs); a model that does not serve is replaced at once, with its old worker
    /// retired first; a model that is enabled but not served is spawned; a served model that is
    /// disabled or gone from `config` is stopped. The new worker loads right away (no startup
    /// [`LoadGate`]), through this generation's runtimes and prep pool; `provision` is the plan
    /// for downloads it may wait for. Runtime-level settings come from `config` as given (the
    /// caller keeps the running ones; see `config_merge::runtime_overlay`). Errors for
    /// registries built from handles.
    pub fn reload_model(
        &self,
        name: &str,
        config: &Config,
        provision: Option<&Provision>,
    ) -> Result<Reload> {
        self.reload(name, config, provision, false)
    }

    /// [`Self::reload_model`] for the [`crate::supervisor`]: the worker counts as an automatic
    /// reload, so that it failing to load is retried. A reload by anyone else (a saved config)
    /// ends that: its failure is a config's, not a fault's.
    pub fn recover_model(&self, name: &str, config: &Config) -> Result<Reload> {
        self.reload(name, config, None, true)
    }

    fn reload(
        &self,
        name: &str,
        config: &Config,
        provision: Option<&Provision>,
        recovery: bool,
    ) -> Result<Reload> {
        let Some(sp) = &self.spawner else {
            bail!("this registry cannot reload models");
        };
        let _one = sp.reload.lock_recover();
        validate_names(config)?;
        let key = normalize_name(name);
        let Some(m) = config.model(name).filter(|m| m.enabled) else {
            let (old, stale) = {
                let mut s = self.write();
                let stale = s.pending.remove(&key);
                let idx = s
                    .by_name
                    .get(&key)
                    .copied()
                    .filter(|&i| i < s.workers.len());
                let old = idx.map(|i| {
                    let old = s.workers.remove(i);
                    s.reindex(config);
                    old
                });
                (old, stale)
            };
            self.discard(stale);
            let Some(old) = old else {
                return Ok(Reload::Unchanged {
                    name: name.to_string(),
                });
            };
            let name = old.handle.name.clone();
            info!(model = %name, "model disabled; stopping its worker");
            let how = Stop::draining(&old.handle);
            self.served.retire(old, how);
            return Ok(Reload::Stopped { name });
        };

        let plan = plan_model(
            config,
            m,
            &plan::LockedRuntimes(&sp.runtimes, sp.loaded),
            provision,
            sp.best_cpu,
        );
        let current = self.read().current(&key).map(|w| w.handle.clone());
        let replaced = current.is_some();
        let serving = current
            .as_ref()
            .is_some_and(|h| h.state.is_ready() && !h.is_stuck());
        let recovering_from = current
            .as_ref()
            .filter(|_| !serving)
            .and_then(|h| h.device_before_fault());
        drop(current);
        let background = serving && !plan.lazy && plan.outcome == PlanOutcome::Spawn;
        let at = ModelAt {
            sp,
            config,
            key: &key,
        };
        let (new_name, device_text) = if background {
            let id = self.served.next_id.fetch_add(1, Ordering::Relaxed);
            let room = {
                let (served, key) = (self.served.clone(), key.clone());
                MakeRoom::new(move || served.make_room(&key, id))
            };
            let options = SpawnOptions {
                make_room: Some(room),
                recovery,
                beside: true,
                ..SpawnOptions::default()
            };
            self.spawn_replacement(at, plan, options, id, false)
        } else {
            let options = SpawnOptions {
                recovery,
                recovering_from,
                ..SpawnOptions::default()
            };
            self.replace_at_once(at, plan, options, serving)
        };
        match (replaced, background) {
            (true, true) => {
                info!(
                    model = %new_name,
                    device = %device_text,
                    "reloading model; the current worker serves until the new one is ready"
                );
            }
            (true, false) => info!(model = %new_name, device = %device_text, "reloading model"),
            (false, _) => info!(model = %new_name, device = %device_text, "model enabled; loading"),
        }
        // The decode + preprocess pool is sized once per generation.
        if config.preprocess_threads == 0
            && let Some(planned) = sp.planned_devices(config)
        {
            let want = preprocess_threads(config, &sp.profile, &planned);
            if want != sp.prep_threads {
                info!(
                    threads = sp.prep_threads,
                    wanted = want,
                    "the models' devices now call for another preprocess pool size; it keeps \
                     its size until the server restarts"
                );
            }
        }
        Ok(Reload::Spawned {
            name: new_name,
            device: device_text,
            replaced,
        })
    }

    /// Stop a replacement that will not take over (`Reload` of the same model, disabled).
    fn discard(&self, stale: Option<Replacement>) {
        if let Some(r) = stale {
            info!(model = %r.slot.handle.name, "dropping the reload that was loading");
            self.served.retire(r.slot, Stop::at_once());
        }
    }

    /// Spawn a replacement beside the worker serving the model. Returns its name and where it
    /// is headed.
    fn spawn_replacement(
        &self,
        at: ModelAt<'_>,
        plan: ModelPlan,
        options: SpawnOptions,
        id: u64,
        upgrade: bool,
    ) -> (String, String) {
        let ModelAt { sp, config, key } = at;
        let requested = plan.load.requested.clone();
        let stop = sp.shutdown.child_token();
        let (handle, stale) = {
            // Spawned under the lock: its first candidate may ask for room at once, and that
            // needs it recorded.
            let mut s = self.write();
            let stale = s.pending.remove(key);
            let mut handle = sp.spawn_model(config, plan, options, stop.clone());
            let join = handle.join.take();
            let handle = Arc::new(handle);
            let slot = WorkerSlot {
                handle: handle.clone(),
                stop: stop.clone(),
                join,
            };
            s.pending.insert(
                key.to_string(),
                Replacement {
                    slot,
                    id,
                    requested,
                    upgrade,
                },
            );
            s.reindex(config);
            (handle, stale)
        };
        self.discard(stale);
        let text = (handle.name.clone(), handle.planned_device_text());
        self.served
            .watch_replacement(key.to_string(), id, handle, stop);
        text
    }

    /// Put a new worker in the model's place now. The old one, when it `served`, finishes its
    /// requests; else it has nothing worth keeping and the new one waits until it is gone (at
    /// most [`FREE_WAIT`]), so a dead device is not held while the new one loads.
    ///
    /// [`FREE_WAIT`]: super::FREE_WAIT
    pub(super) fn replace_at_once(
        &self,
        at: ModelAt<'_>,
        plan: ModelPlan,
        options: SpawnOptions,
        served: bool,
    ) -> (String, String) {
        let ModelAt { sp, config, key } = at;
        let exists = self.read().by_name.contains_key(key);
        let freed = (exists && !served).then(LoadGate::new);
        let stop = sp.shutdown.child_token();
        let options = SpawnOptions {
            after: freed.clone(),
            ..options
        };
        let mut handle = sp.spawn_model(config, plan, options, stop.clone());
        let join = handle.join.take();
        let text = (handle.name.clone(), handle.planned_device_text());
        let slot = WorkerSlot {
            handle: Arc::new(handle),
            stop,
            join,
        };
        let (old, stale) = {
            let mut s = self.write();
            let stale = s.pending.remove(key);
            // `install` counts the reload; `reindex` puts the worker in its config place.
            let old = s.install(key, slot);
            s.reindex(config);
            // Decided from the worker actually removed (QA-122): a background replacement may
            // have taken over, Ready, since the caller looked.
            let old = old.map(|o| {
                let serves = o.handle.state.is_ready() && !o.handle.is_stuck();
                (o, serves)
            });
            (old, stale)
        };
        self.discard(stale);
        // The new worker waits on this gate, so it opens whatever happens here.
        let mut opens = OpensGate(freed);
        if let Some((old, serves)) = old {
            let how = Stop::replaced(&old.handle, serves, opens.0.take());
            self.served.retire(old, how);
        }
        text
    }

    /// Try `better` again for `name`, beside the worker serving it: a replacement on that device
    /// only, which takes over if it loads; else nothing changes. True when one started (not
    /// while another reload of the model is under way, the model does not serve, or that device
    /// hangs, `crate::worker::hung_device`).
    pub fn retry_better(&self, name: &str, config: &Config, better: &Better) -> Result<bool> {
        let Some(sp) = &self.spawner else {
            bail!("this registry cannot reload models");
        };
        let _one = sp.reload.lock_recover();
        // The supervisor holds tries of a hung device already; this keeps any other caller from
        // compiling there while it hangs (RA-082).
        #[cfg(not(test))]
        let hung = crate::worker::hung_device(&better.candidate.device);
        #[cfg(test)]
        let hung = sp.faults.hung(&better.candidate.device);
        if let Some(hung) = hung {
            info!(model = %name, "not trying the better device: {hung}");
            return Ok(false);
        }
        let key = normalize_name(name);
        let Some(m) = config.models.iter().find(|m| m.enabled && m.key() == key) else {
            return Ok(false);
        };
        {
            let s = self.read();
            let serving = s
                .current(&key)
                .is_some_and(|w| w.handle.state.is_ready() && !w.handle.is_stuck());
            if !serving || s.pending.contains_key(&key) {
                return Ok(false);
            }
        }
        let mut plan = plan_model(
            config,
            m,
            &plan::LockedRuntimes(&sp.runtimes, sp.loaded),
            None,
            sp.best_cpu,
        );
        if plan.outcome != PlanOutcome::Spawn || plan.wait.is_some() {
            return Ok(false);
        }
        plan.lazy = false;
        let id = self.served.next_id.fetch_add(1, Ordering::Relaxed);
        let options = SpawnOptions {
            only: Some(better.candidate.clone()),
            beside: true,
            ..SpawnOptions::default()
        };
        let at = ModelAt {
            sp,
            config,
            key: &key,
        };
        self.spawn_replacement(at, plan, options, id, true);
        Ok(true)
    }

    /// A worker of the next generation has no memory beside this generation's copy of `name`,
    /// which still serves: give it up. Requests are answered "initializing" until the next
    /// generation takes over. Waits at most [`FREE_WAIT`]; true when it had a copy to give up.
    ///
    /// [`FREE_WAIT`]: super::FREE_WAIT
    pub fn yield_model(&self, name: &str) -> bool {
        let key = normalize_name(name);
        let (old, stale) = {
            let mut s = self.write();
            let Some(i) = s.by_name.get(&key).copied() else {
                return false;
            };
            let Some(slot) = s.workers.get_mut(i) else {
                return false;
            };
            if !slot.handle.state.is_ready() {
                return false;
            }
            let handle = WorkerHandle::placeholder(
                slot.handle.name.clone(),
                "the new generation is taking over",
                slot.handle.metrics.clone(),
            );
            let old = std::mem::replace(
                slot,
                WorkerSlot {
                    handle: Arc::new(handle),
                    stop: CancellationToken::new(),
                    join: None,
                },
            );
            let stale = s.pending.remove(&key);
            s.rebuild_names();
            (old, stale)
        };
        self.discard(stale);
        self.served.retire_for_room(old);
        true
    }
}

#[cfg(test)]
mod tests;
