//! Loads every enabled model through the shared [`Runtimes`] (one OpenVINO `Core`, one ONNX
//! Runtime library) and owns their worker threads.
//! Disabled models (`enabled: false`) stay in the config but get no worker and are not served.
//!
//! Workers are spawned in config order; each waits for its predecessor's [`LoadGate`] before
//! locking the core, so compile order is deterministic and only one model compiles at a time.
//!
//! Config changes apply per model (docs/REVIEW_PLAN.md, phase 3): [`ModelRegistry::apply_live`]
//! swaps the per-request settings of every worker, [`ModelRegistry::reload_model`] replaces,
//! starts or stops one model's worker without touching the others (no `LoadGate`: a reload
//! compiles as soon as the runtimes lock is free). The decode + preprocess pool and the runtimes
//! belong to the generation: a reload uses them as they are.
//!
//! Replacing a model that serves: the replacement loads in the background and takes over when
//! it is Ready, so requests never see "initializing" for a config change. It is held in
//! [`Slots::pending`] and swapped in under the slots lock by a `swap-{name}` thread (asleep on
//! the replacement's [`LoadGate`] until the load ends, so a long compile costs no wake-ups).
//! When its first candidate has no memory beside the old worker, the worker asks for room
//! ([`crate::worker::MakeRoom`]): the old one retires and the replacement takes its place at
//! once, a gap of "initializing" answers that is logged. No VRAM is estimated up front. A model
//! that does not serve (failed, stuck, still loading) has nothing worth keeping: its worker
//! retires first and the replacement loads once that freed the device, at most [`FREE_WAIT`]
//! later, so a dead device is not held while the reload runs.
//!
//! Stopping is bounded: [`ModelRegistry::shutdown`] cancels every worker's token before the
//! first join and waits for all of them against one deadline ([`RETIRE_JOIN`]), and a
//! `stop-{name}` helper waits at most that long for its worker. A worker still inside a compile
//! (which cannot be interrupted) is left behind, logged; it exits once the compile returns.
//!
//! Its parts:
//! - `plan`: where each enabled model is headed and whether it can be spawned (no threads);
//! - `start`: a generation's registry: loading the runtimes, the first workers, `Spawner`;
//! - `slots`: the served models and the replacements loading beside them ([`Slots`]);
//! - `reload`: replacing, starting or stopping one model's worker, and the swap;
//! - `retire`: stopping workers, one that left the registry or all of them.
//!
//! This file has the registry itself, what is asked of it, and the live settings.
//!
//! [`LoadGate`]: crate::worker::LoadGate

use crate::backend::{LoadRequest, Runtimes};
use crate::config::{Config, ModelConfig};
use crate::metrics::ModelGauges;
use crate::profile::Profile;
use crate::resources::provision::Provision;
use crate::sync::RwLockExt;
use crate::worker::{LiveSettings, Peers, WorkerHandle};
use anyhow::{Result, bail};
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::info;

mod plan;
mod reload;
#[cfg(test)]
mod reload_tests;
mod retire;
mod slots;
mod start;

pub use crate::backend::RuntimeInfo;
pub use crate::model::name::normalize_name;
pub use plan::{ModelPlan, PlanOutcome, PlanRuntimes, plan_model, plan_models};
pub use reload::{RELOAD_LOCK_WAIT, Reload};
pub use retire::{FREE_WAIT, RETIRE_JOIN, Stopped};
use slots::{Slots, WorkerSlot, default_by_name};
use start::Spawner;
pub use start::{LoadedRuntimes, NoRuntime, StartupDevices, preprocess_threads};

/// Build the per-model `LoadRequest` (the device spec comes from `Config::device_spec_for`).
pub fn load_request(config: &Config, m: &ModelConfig, path: PathBuf) -> LoadRequest {
    LoadRequest {
        path,
        requested: config.device_for(m),
        gpu_precision: m.gpu_precision.clone(),
        no_cache: false,
    }
}

/// What [`ModelRegistry::apply_live`] changed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LiveApplied {
    /// Served models whose live settings changed.
    pub models: Vec<String>,
    /// The default model changed (to `default_model`; None: nothing is served).
    pub default_changed: bool,
    pub default_model: Option<String>,
}

/// The served models and what goes with them, shared with the threads that finish a background
/// reload.
#[derive(Default)]
struct Served {
    slots: RwLock<Slots>,
    /// The `stop-{name}` helper threads of workers removed by a disable or reload
    /// ([`retire_worker`]) and the `swap-{name}` threads of replacements; pruned of finished
    /// ones on each retire, joined by [`ModelRegistry::shutdown`].
    ///
    /// [`retire_worker`]: retire::retire_worker
    retiring: Mutex<Vec<JoinHandle<()>>>,
    /// Source of [`Replacement::id`](slots::Replacement::id).
    next_id: AtomicU64,
}

pub struct ModelRegistry {
    served: Arc<Served>,
    pub runtime_info: RuntimeInfo,
    /// None for registries built from handles (they cannot spawn workers).
    spawner: Option<Spawner>,
}

impl std::fmt::Debug for ModelRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let models: Vec<String> = self
            .served
            .slots
            .read()
            .map(|s| s.workers.iter().map(|w| w.handle.name.clone()).collect())
            .unwrap_or_default();
        f.debug_struct("ModelRegistry")
            .field("models", &models)
            .field("runtime_info", &self.runtime_info)
            .field("can_reload", &self.spawner.is_some())
            .finish_non_exhaustive()
    }
}

impl Served {
    fn read(&self) -> std::sync::RwLockReadGuard<'_, Slots> {
        self.slots.read_recover()
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Slots> {
        self.slots.write_recover()
    }
}

impl ModelRegistry {
    /// Registry over already constructed handles (no OpenVINO involved). Used by tests that
    /// exercise the HTTP layer with e.g. [`WorkerHandle::failed`] handles. It cannot reload.
    pub fn from_handles(
        workers: Vec<WorkerHandle>,
        default_idx: Option<usize>,
        runtime_info: RuntimeInfo,
    ) -> Self {
        let workers = workers
            .into_iter()
            .map(|mut h| {
                let join = h.join.take();
                WorkerSlot {
                    handle: Arc::new(h),
                    stop: CancellationToken::new(),
                    join,
                }
            })
            .collect();
        Self {
            served: Arc::new(Served {
                slots: RwLock::new(Slots::from_slots(workers, default_idx, Peers::new())),
                ..Served::default()
            }),
            runtime_info,
            spawner: None,
        }
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Slots> {
        self.served.read()
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Slots> {
        self.served.write()
    }

    /// The shared runtimes (None for registries built with [`Self::from_handles`]). Lock briefly:
    /// workers hold the lock while compiling.
    pub fn runtimes(&self) -> Option<&Arc<Mutex<Runtimes>>> {
        self.spawner.as_ref().map(|s| &s.runtimes)
    }

    /// See [`LoadedRuntimes`] (nothing for registries built with [`Self::from_handles`]).
    pub fn loaded_runtimes(&self) -> LoadedRuntimes {
        self.spawner.as_ref().map(|s| s.loaded).unwrap_or_default()
    }

    /// See [`StartupDevices`] (None for registries built with [`Self::from_handles`]). Never
    /// waits: use it when [`Self::runtimes`] is busy.
    pub fn startup_devices(&self) -> Option<&StartupDevices> {
        self.spawner.as_ref().map(|s| &s.startup)
    }

    /// The hardware profile of this generation and its decode + preprocess thread count (None
    /// for registries built with [`Self::from_handles`]). Reloads keep the pool size.
    pub fn profile(&self) -> Option<(&Profile, usize)> {
        self.spawner.as_ref().map(|s| (&s.profile, s.prep_threads))
    }

    /// The provisioning plan made by the latest reload that involved downloads (None: the
    /// generation's own plan is current).
    pub fn latest_provision(&self) -> Option<Arc<Provision>> {
        let s = self.spawner.as_ref()?;
        s.provision.read_recover().clone()
    }

    /// Record the plan reloads are made with (see [`Self::latest_provision`]).
    pub fn set_provision(&self, provision: Arc<Provision>) {
        if let Some(s) = &self.spawner {
            *s.provision.write_recover() = Some(provision);
        }
    }

    /// True when the registry can spawn workers (not built from handles).
    pub fn can_reload(&self) -> bool {
        self.spawner.is_some()
    }

    /// Live per-model gauges (state, device, queue) for `/prometheus`, in config order.
    pub fn gauges(&self) -> Vec<ModelGauges> {
        self.read()
            .workers
            .iter()
            .map(|w| w.handle.gauges())
            .collect()
    }

    /// The model serving `/v1/vision/detection`.
    pub fn default_model(&self) -> Option<Arc<WorkerHandle>> {
        let s = self.read();
        s.default_idx
            .and_then(|i| s.workers.get(i))
            .map(|w| w.handle.clone())
    }

    /// The directory of served workers the workers forward through (night model switch).
    pub fn peers(&self) -> Peers {
        self.read().peers.clone()
    }

    /// Case-insensitive lookup; a trailing `.onnx` / `.xml` is ignored.
    pub fn by_name(&self, name: &str) -> Option<Arc<WorkerHandle>> {
        let s = self.read();
        s.by_name
            .get(&normalize_name(name))
            .and_then(|&i| s.workers.get(i))
            .map(|w| w.handle.clone())
    }

    /// Names of the served (enabled) models in config order.
    pub fn names(&self) -> Vec<String> {
        self.read()
            .workers
            .iter()
            .map(|w| w.handle.name.clone())
            .collect()
    }

    /// The served models' handles in config order (a snapshot: a reload replaces handles).
    pub fn workers(&self) -> Vec<Arc<WorkerHandle>> {
        self.read()
            .workers
            .iter()
            .map(|w| w.handle.clone())
            .collect()
    }

    /// How often `name` was reloaded in this generation.
    pub fn reloads(&self, name: &str) -> u64 {
        self.read()
            .reloads
            .get(&normalize_name(name))
            .copied()
            .unwrap_or(0)
    }

    /// True while a replacement of `name` loads in the background.
    pub fn is_replacing(&self, name: &str) -> bool {
        self.read().pending.contains_key(&normalize_name(name))
    }

    /// Apply the live part of `config` without reloading anything: every served model's
    /// [`LiveSettings`] (threshold, NMS IoU, object filter, request timeout, image saving) and
    /// the default model. Models of `config` that are not served (disabled, or not loaded yet)
    /// are skipped. Returns what changed.
    pub fn apply_live(&self, config: &Config) -> LiveApplied {
        let mut out = LiveApplied::default();
        let mut s = self.write();
        for w in &s.workers {
            let Some(m) = config.model(&w.handle.name) else {
                continue;
            };
            if w.handle.set_live(LiveSettings::for_model(config, m)) {
                out.models.push(w.handle.name.clone());
            }
        }
        // A replacement takes over later, with what applies then.
        for (key, r) in &s.pending {
            if let Some(m) = config.models.iter().find(|m| m.key() == *key) {
                r.slot.handle.set_live(LiveSettings::for_model(config, m));
            }
        }
        let new = default_by_name(config, &s.by_name, s.workers.len());
        if s.default_idx != new {
            s.default_idx = new;
            out.default_model = new
                .and_then(|i| s.workers.get(i))
                .map(|w| w.handle.name.clone());
            out.default_changed = true;
            info!(
                model = out.default_model.as_deref().unwrap_or("none"),
                "default model for /v1/vision/detection changed"
            );
        }
        if !out.models.is_empty() {
            info!(models = ?out.models, "live settings applied");
        }
        out
    }
}

/// Names of all entries (enabled or not) must be distinct after normalization.
fn validate_names(config: &Config) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    for m in &config.models {
        let key = m.key();
        if !seen.insert(key.clone()) {
            bail!(
                "duplicate model name '{key}' in the config: two entries have the same `name` or \
                 file stem; set a distinct `name` for each entry"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
