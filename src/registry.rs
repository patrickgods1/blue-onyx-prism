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

use crate::backend::Candidate;
use crate::backend::plan::Better;
use crate::backend::{CoreOptions, DeviceSpec, LoadRequest, OrtOptions, Runtimes};
use crate::config::{Config, ModelConfig};
use crate::metrics::{Metrics, ModelGauges};
use crate::profile::Profile;
use crate::resources::provision::Provision;
use crate::startup::ModelState;
use crate::sync::{LockExt, RwLockExt};
use crate::worker::{
    GateWait, LiveSettings, LoadGate, MakeRoom, Peers, WorkerConfig, WorkerHandle,
    spawn_worker_after,
};
use anyhow::{Result, bail};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};

mod plan;
#[cfg(test)]
mod reload_tests;

pub use crate::backend::RuntimeInfo;
pub use crate::model::name::normalize_name;
pub use plan::{ModelPlan, PlanOutcome, PlanRuntimes, plan_model, plan_models};

/// Build the per-model `LoadRequest` (the device spec comes from `Config::device_spec_for`).
pub fn load_request(config: &Config, m: &ModelConfig, path: PathBuf) -> LoadRequest {
    LoadRequest {
        path,
        requested: config.device_for(m),
        gpu_precision: m.gpu_precision.clone(),
        no_cache: false,
    }
}

/// Index into the enabled models of the model serving `/v1/vision/detection`: `default_model`
/// matched with the same normalization as `/v1/vision/custom/{model}` (case-insensitive,
/// `.onnx`/`.xml` ignored), else the first enabled model. None when no model is enabled.
fn resolve_default(config: &Config) -> Option<usize> {
    let idx = config.effective_default_index()?;
    if let Some(name) = config
        .default_model
        .as_deref()
        .filter(|n| !n.trim().is_empty())
    {
        match config.default_model_index() {
            None => warn!(
                "default_model '{name}' matches no configured model, so the first enabled model \
                 serves /v1/vision/detection; the name may be misspelled or the model removed; \
                 set default_model to one of the model names on the Config page"
            ),
            Some(i) if !config.models.get(i).is_some_and(|m| m.enabled) => warn!(
                "default_model '{name}' is disabled, so the first enabled model serves \
                 /v1/vision/detection; enable it or pick another default model on the Config page"
            ),
            Some(_) => {}
        }
    }
    Some(config.models.iter().take(idx).filter(|m| m.enabled).count())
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

/// The served model (index into the workers, looked up by normalized name in `by_name`) that
/// `config` makes the default: its effective default when that model is served, else the
/// first served model.
fn default_by_name(
    config: &Config,
    by_name: &HashMap<String, usize>,
    served: usize,
) -> Option<usize> {
    config
        .effective_default_index()
        .and_then(|i| config.models.get(i))
        .and_then(|m| by_name.get(&m.key()).copied())
        .or((served > 0).then_some(0))
}

/// Decode + preprocess threads of a generation: the configured `preprocess_threads` (at most
/// [`crate::profile::MAX_PREPROCESS_THREADS_SETTING`], warned about once above it), else the
/// profile's, capped when every model is headed for a CPU device (`planned`: the first runnable
/// device of each model, None when nothing can run).
pub fn preprocess_threads(
    config: &Config,
    profile: &Profile,
    planned: &[Option<crate::backend::spec::Device>],
) -> usize {
    if config.preprocess_threads > 0 {
        let cap = crate::profile::MAX_PREPROCESS_THREADS_SETTING;
        if config.preprocess_threads > cap {
            crate::profile::warn_capped("", "preprocess_threads", config.preprocess_threads, cap);
        }
        return config.preprocess_threads.min(cap);
    }
    let mut known = planned.iter().flatten().peekable();
    let all_cpu =
        known.peek().is_some() && known.all(|d| d.target == crate::backend::spec::Target::Cpu);
    profile.preprocess_threads_for(all_cpu)
}

/// One served model: its handle (shared with the HTTP handlers that are using it), its own stop
/// token (a child of the generation's worker token) and its thread.
struct WorkerSlot {
    handle: Arc<WorkerHandle>,
    stop: CancellationToken,
    join: Option<JoinHandle<()>>,
}

/// A worker loading in the background while the model's current worker serves.
struct Replacement {
    slot: WorkerSlot,
    /// Tells this replacement from a later one of the same model.
    id: u64,
    /// `LoadRequest::requested`, for the metrics when a failed replacement takes over.
    requested: String,
    /// Another try of a better device ([`ModelRegistry::retry_better`]): it takes over only if
    /// it loads. A config reload takes over either way: its failure is the model's new state.
    upgrade: bool,
}

/// The served models. `by_name` and the default index always match `workers` (they change
/// together under one lock).
#[derive(Default)]
struct Slots {
    workers: Vec<WorkerSlot>,
    /// Lowercase name -> index into `workers`.
    by_name: HashMap<String, usize>,
    default_idx: Option<usize>,
    /// Normalized name -> reloads of that model in this generation.
    reloads: HashMap<String, u64>,
    /// What the workers see of each other (night model switch); republished with `by_name`.
    peers: Peers,
    /// Normalized name -> the replacement loading in the background, not served yet.
    pending: HashMap<String, Replacement>,
}

impl Slots {
    fn from_slots(workers: Vec<WorkerSlot>, default_idx: Option<usize>, peers: Peers) -> Self {
        let mut s = Self {
            workers,
            peers,
            ..Self::default()
        };
        s.rebuild_names();
        s.default_idx = default_idx.filter(|&i| i < s.workers.len());
        s
    }

    fn rebuild_names(&mut self) {
        self.by_name = self
            .workers
            .iter()
            .enumerate()
            .map(|(i, w)| (normalize_name(&w.handle.name), i))
            .collect();
        self.peers.publish(self.workers.iter().map(|w| &w.handle));
    }

    /// Put the workers in `config` order (models it does not list keep their order at the end),
    /// rebuild the name map and resolve the default model.
    fn reindex(&mut self, config: &Config) {
        let pos = |name: &str| config.model_index(name).unwrap_or(usize::MAX);
        self.workers.sort_by_key(|w| pos(&w.handle.name));
        self.rebuild_names();
        self.default_idx = default_by_name(config, &self.by_name, self.workers.len());
    }

    /// The worker serving `key` now.
    fn current(&self, key: &str) -> Option<&WorkerSlot> {
        self.by_name.get(key).and_then(|&i| self.workers.get(i))
    }

    /// Put `slot` in the place of the worker serving `key` (the order and the default stay) and
    /// return that worker. The weak handles are republished under the caller's lock.
    fn install(&mut self, key: &str, slot: WorkerSlot) -> Option<WorkerSlot> {
        let at = self.by_name.get(key).copied();
        let old = match at.and_then(|i| self.workers.get_mut(i)) {
            Some(w) => Some(std::mem::replace(w, slot)),
            None => {
                self.workers.push(slot);
                None
            }
        };
        *self.reloads.entry(key.to_string()).or_default() += u64::from(old.is_some());
        self.rebuild_names();
        old
    }
}

/// What a registry's start does when no runtime loads and none is missing for a model
/// ([`Provision::has_needs`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoRuntime {
    /// It fails: the caller has a config to go back to that runs on one, or nothing to do without.
    Fails,
    /// It fails when a library is there that does not load or was refused. With no library at all it
    /// goes on: another try would find nothing either. For the first start of a process, and for a
    /// restart of a server that runs without a runtime, which has nothing to lose.
    GoesOnIfNoneIsThere,
    /// It goes on: the server would end otherwise.
    GoesOn,
}

/// Which runtime libraries a registry loaded. Known before any worker takes the runtimes lock,
/// so asking never waits for a compile.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoadedRuntimes {
    pub openvino: bool,
    /// The ONNX Runtime flavor (fixed for the process once loaded).
    pub ort: Option<crate::resources::catalog::Flavor>,
}

impl LoadedRuntimes {
    fn of(rt: &Runtimes) -> Self {
        let ort = &rt.probe().ort;
        Self {
            openvino: rt.openvino().is_some(),
            ort: ort.is_available().then(|| {
                ort.flavor
                    .as_deref()
                    .and_then(crate::resources::catalog::Flavor::parse)
                    .unwrap_or(crate::resources::catalog::Flavor::Cpu)
            }),
        }
    }
}

/// The devices a generation started with: the hardware, what each runtime offered and the
/// loaded ONNX Runtime version, captured before any worker can take the runtimes lock. None of
/// it changes while the generation lives (a new runtime starts a new generation), so pages asked
/// while a worker compiles (it holds the lock) answer from it instead of guessing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StartupDevices {
    pub hardware: crate::backend::HardwareInfo,
    pub probe: crate::backend::select::RuntimeProbe,
    /// The loaded library's version ("1.24.4"); None when ONNX Runtime is not loaded.
    pub onnxruntime_version: Option<String>,
}

impl StartupDevices {
    pub fn of(rt: &Runtimes) -> Self {
        Self {
            hardware: rt.hardware().clone(),
            probe: rt.probe().clone(),
            onnxruntime_version: rt.onnxruntime_version(),
        }
    }
}

/// What a registry started from a config needs to spawn (and respawn) workers.
struct Spawner {
    runtimes: Arc<Mutex<Runtimes>>,
    metrics: Arc<Metrics>,
    /// The generation's worker token (each worker gets a child of it).
    shutdown: CancellationToken,
    profile: Profile,
    /// The generation's decode + preprocess pool (shared by every worker, reloads included).
    prep: Arc<crate::prep::PrepPool>,
    /// The generation's worker directory (shared with [`Slots::peers`]).
    peers: Peers,
    prep_threads: usize,
    best_cpu: DeviceSpec,
    can_use_gpu: bool,
    /// The provisioning plan made for the latest reload (None: the generation's plan holds).
    provision: RwLock<Option<Arc<Provision>>>,
    /// One reload at a time.
    reload: Mutex<()>,
    /// The generation this one replaces, which still serves while this one loads: a first
    /// candidate with no memory beside it asks it for room ([`ModelRegistry::yield_model`]).
    previous: Option<Weak<ModelRegistry>>,
    loaded: LoadedRuntimes,
    /// See [`StartupDevices`].
    startup: StartupDevices,
    /// What tests make go wrong in this registry's workers.
    #[cfg(test)]
    faults: crate::worker::TestFaults,
}

/// The model a reload is about.
#[derive(Clone, Copy)]
struct ModelAt<'a> {
    sp: &'a Spawner,
    config: &'a Config,
    /// Its normalized name.
    key: &'a str,
}

/// How to start a worker, beyond its plan.
#[derive(Default)]
struct SpawnOptions {
    /// The [`LoadGate`] to wait for before loading (startup order; a reload that waits for the
    /// old worker to free its device).
    after: Option<LoadGate>,
    /// See [`WorkerConfig::only`].
    only: Option<Candidate>,
    /// See [`WorkerConfig::make_room`].
    make_room: Option<MakeRoom>,
    /// See [`WorkerConfig::recovering_from`].
    recovering_from: Option<String>,
    /// An automatic reload ([`WorkerHandle::is_recovery`]).
    recovery: bool,
    /// A worker that loads beside the one serving: the model's metrics keep showing that one.
    beside: bool,
}

/// The served models and what goes with them, shared with the threads that finish a background
/// reload.
#[derive(Default)]
struct Served {
    slots: RwLock<Slots>,
    /// The `stop-{name}` helper threads of workers removed by a disable or reload
    /// ([`retire_worker`]) and the `swap-{name}` threads of replacements; pruned of finished
    /// ones on each retire, joined by [`ModelRegistry::shutdown`].
    retiring: Mutex<Vec<JoinHandle<()>>>,
    /// Source of [`Replacement::id`].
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
fn try_lock_runtimes(rt: &Mutex<Runtimes>) -> Option<std::sync::MutexGuard<'_, Runtimes>> {
    rt.try_lock_recover()
}

/// How long a reload waits for the runtimes lock before planning without it (PL-11): a model
/// compiling on another worker holds the lock for the whole compile (minutes on a first GPU
/// compile), and the config-save path must not wait for that.
pub const RELOAD_LOCK_WAIT: Duration = Duration::from_secs(2);

/// [`try_lock_runtimes`], retried for at most `wait` (None: still busy).
fn lock_runtimes_within(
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

impl Spawner {
    /// Spawn the worker of a planned model (or a `Failed` handle when the plan failed: missing
    /// file, pending export, bad classes, downloads that must be fetched by hand); `stop` is its
    /// own token. The returned handle owns the thread's join handle (`join`), None for a failed
    /// handle.
    fn spawn_model(
        &self,
        config: &Config,
        plan: ModelPlan,
        options: SpawnOptions,
        stop: CancellationToken,
    ) -> WorkerHandle {
        let SpawnOptions {
            after,
            only,
            make_room,
            recovering_from,
            recovery,
            beside,
        } = options;
        let ModelPlan {
            name,
            device,
            load,
            classes,
            live,
            lazy,
            wait,
            model,
            planned,
            outcome,
            ..
        } = plan;
        // Counters live for the whole process; the device/provider restart on each load.
        let mm = self.metrics.model(&name);
        if !beside {
            mm.begin_load(load.requested.clone());
        }
        if let PlanOutcome::Failed(msg) = outcome {
            warn!(model = %name, "{msg}");
            let mut handle = WorkerHandle::failed(name, msg, mm);
            handle.set_history(recovery, recovering_from);
            return handle;
        }

        let concurrency =
            crate::worker::Concurrency::for_model(self.profile.clone(), config, &model);
        // Once per model and value, not per load (QA-120).
        concurrency.overrides.warn_if_capped(&name);
        let cfg = WorkerConfig {
            name,
            device,
            load,
            classes,
            live: live.shared(),
            queue_size: config.worker_queue_size,
            lazy,
            can_use_gpu: self.can_use_gpu,
            concurrency: Some(concurrency),
            model,
            wait,
            prep: Some(self.prep.clone()),
            peers: self.peers.clone(),
            only,
            make_room,
            recovering_from: recovering_from.clone(),
            #[cfg(test)]
            faults: self.faults.clone(),
        };
        let mut handle = spawn_worker_after(self.runtimes.clone(), cfg, mm, stop, after);
        handle.set_planned(device, planned.map(|(_, label)| label));
        handle.set_history(recovery, recovering_from);
        handle
    }

    /// Where each enabled model of `config` is headed (its first runnable load candidate);
    /// None when the runtimes are busy compiling.
    fn planned_devices(
        &self,
        config: &Config,
    ) -> Option<Vec<Option<crate::backend::spec::Device>>> {
        let rt = try_lock_runtimes(&self.runtimes)?;
        Some(
            config
                .enabled_models()
                .map(|m| {
                    let device = if config.force_cpu {
                        self.best_cpu
                    } else {
                        config.device_spec_for(m).ok()?
                    };
                    rt.first_runnable(&device, &config.data_path(&m.path))
                        .map(|(d, _)| d)
                })
                .collect(),
        )
    }
}

/// Longest a reload holds up for a retired worker to free its device before it loads anyway.
pub const FREE_WAIT: Duration = Duration::from_secs(2);

/// Of [`FREE_WAIT`], how long the requests of a worker retired for its memory may finish.
const FREE_DRAIN: Duration = Duration::from_millis(1500);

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

/// Longest [`ModelRegistry::shutdown`] waits for its threads, all of them together (one deadline
/// shared by every worker and helper, after every worker's token is cancelled), and longest a
/// `stop-{name}` helper waits for its worker once it is cancelled and settled. A cancelled worker
/// sees its token within a quarter second (its poll), then frees its engine: ONNX Runtime waits
/// up to its `ABORT_TIMEOUT` (10 s) for an inference in flight, so this is that plus a margin. A worker still inside a compile (which cannot be interrupted) is left behind
/// at the deadline, logged with what it was doing: it holds only shared handles and a cancelled
/// token, and exits on its own once the compile returns. The whole process stop budgets this
/// (`runner`).
pub const RETIRE_JOIN: Duration = Duration::from_secs(15);

#[cfg(feature = "onnxruntime")]
const _: () = assert!(RETIRE_JOIN.as_secs() > crate::backend::ort::ABORT_TIMEOUT.as_secs());

/// How [`retire_worker`] stops a worker.
struct Stop {
    /// How long its requests may finish before its token is cancelled.
    drain: Duration,
    /// How long after the cancel to wait for the worker to free its device.
    settle: Duration,
    /// Opened once it is free, or those waits ran out.
    freed: Option<LoadGate>,
    /// How long after that to wait for its thread before leaving it behind ([`RETIRE_JOIN`]).
    join: Duration,
}

impl Stop {
    /// How [`ModelRegistry::replace_at_once`] stops the worker it took out of the slot, whose
    /// replacement waits on `gate` (when there is one): a worker that `serves` (Ready, not
    /// stuck) finishes its requests and the replacement need not wait for it (`gate` opens now);
    /// a failed or stuck one stops first ([`Self::first`]).
    fn replaced(old: &WorkerHandle, serves: bool, gate: Option<LoadGate>) -> Self {
        match gate {
            Some(gate) if !serves => Self::first(gate),
            Some(gate) => {
                gate.open();
                Self::draining(old)
            }
            None => Self::draining(old),
        }
    }

    /// A worker that served: its requests finish (the handle's sender goes away with the last
    /// HTTP handler that uses it, and the worker exits once its channel is empty), at most the
    /// request timeout plus a second.
    fn draining(handle: &WorkerHandle) -> Self {
        Self {
            drain: handle
                .request_timeout()
                .saturating_add(Duration::from_secs(1)),
            settle: Duration::ZERO,
            freed: None,
            join: RETIRE_JOIN,
        }
    }

    /// A worker nothing waits for: never served, or failed.
    fn at_once() -> Self {
        Self {
            drain: Duration::ZERO,
            settle: Duration::ZERO,
            freed: None,
            join: RETIRE_JOIN,
        }
    }

    /// A failed or stuck worker whose replacement waits on `freed`.
    fn first(freed: LoadGate) -> Self {
        Self {
            drain: Duration::ZERO,
            settle: FREE_WAIT,
            freed: Some(freed),
            join: RETIRE_JOIN,
        }
    }

    /// A serving worker whose memory is needed now.
    fn for_room(freed: LoadGate) -> Self {
        Self {
            drain: FREE_DRAIN,
            settle: FREE_WAIT.saturating_sub(FREE_DRAIN),
            freed: Some(freed),
            join: RETIRE_JOIN,
        }
    }
}

/// Opens its gate when dropped, so a reload cannot wait on it for ever whatever happens to the
/// thread that holds it.
struct OpensGate(Option<LoadGate>);

impl Drop for OpensGate {
    fn drop(&mut self) {
        if let Some(g) = &self.0 {
            g.open();
        }
    }
}

/// Wait until `join`'s thread ended, at most until `deadline`, looking every
/// [`crate::worker::JOIN_POLL`].
fn wait_finished(join: &JoinHandle<()>, deadline: Instant) {
    while !join.is_finished() && Instant::now() < deadline {
        std::thread::sleep(crate::worker::JOIN_POLL);
    }
}

/// What [`ModelRegistry::shutdown_by`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Stopped {
    /// Worker threads that ended and were joined.
    pub joined: usize,
    /// Workers left behind: still running at the deadline (a compile in progress) or stuck in
    /// an inference. Their threads end on their own.
    pub left: Vec<String>,
    /// `stop-{name}` / `swap-{name}` helper threads still running at the deadline.
    pub helpers_left: usize,
    /// See [`crate::worker::save::Flushed`].
    pub saves: Option<crate::worker::save::Flushed>,
}

/// Starts a helper thread (`Builder::spawn`; tests make it fail).
type SpawnHelper =
    fn(std::thread::Builder, Box<dyn FnOnce() + Send>) -> std::io::Result<JoinHandle<()>>;

/// Stop a worker that left the registry without blocking the caller, on a helper thread: as
/// `how` says, then cancel its token and join it (at most [`RETIRE_JOIN`] after the cancel and
/// settle). Returns the helper thread (None: the worker had no thread, or the helper could not
/// be spawned; its token is cancelled either way).
fn retire_worker(slot: WorkerSlot, how: Stop) -> Option<JoinHandle<()>> {
    retire_worker_with(slot, how, |b, f| b.spawn(f))
}

/// [`retire_worker`], starting its helper with `spawn`.
fn retire_worker_with(slot: WorkerSlot, how: Stop, spawn: SpawnHelper) -> Option<JoinHandle<()>> {
    let WorkerSlot { handle, stop, join } = slot;
    let Stop {
        drain,
        settle,
        freed,
        join: join_wait,
    } = how;
    let freed = OpensGate(freed);
    let name = handle.name.clone();
    let stuck = handle.stuck_flag();
    let state = handle.state.clone();
    drop(handle);
    let Some(join) = join else {
        stop.cancel();
        return None;
    };
    // The closure owns `stop`: a helper that cannot start drops it uncancelled.
    let cancel_on_fail = stop.clone();
    let builder = std::thread::Builder::new().name(format!("stop-{name}"));
    let spawned = spawn(
        builder,
        Box::new(move || {
            wait_finished(&join, Instant::now() + drain);
            stop.cancel();
            let settled = Instant::now() + settle;
            wait_finished(&join, settled);
            if freed.0.is_some() {
                // A stuck worker handed its engine to a reaper instead of freeing it.
                crate::worker::wait_for_reapers(settled.saturating_duration_since(Instant::now()));
            }
            drop(freed);
            if stuck.load(std::sync::atomic::Ordering::Acquire) && !join.is_finished() {
                // Blocked in the runtime for good: joining would hang this thread and, through
                // `ModelRegistry::shutdown`, the next generation swap or the exit.
                warn!(
                    model = %name,
                    "previous worker is stuck in an inference; leaving its thread behind"
                );
                return;
            }
            // Cancelled: it leaves at its next check, unless a compile is in progress.
            wait_finished(&join, Instant::now() + join_wait);
            if !join.is_finished() {
                warn!(
                    model = %name,
                    "previous worker is still running ({}) {} s after it was stopped, probably \
                     inside a compile, which cannot be interrupted; leaving its thread behind, \
                     it exits once the compile returns",
                    state.describe(),
                    join_wait.as_secs()
                );
                return;
            }
            if join.join().is_err() {
                error!(model = %name, "worker thread panicked");
            } else {
                info!(model = %name, "previous worker stopped");
            }
            // Its engine, requests and buffers are freed now (a reload, a replacement taking
            // over, a retire for room, a disable): give that memory back (RA-102). Never
            // under the slots lock: this helper holds none.
            crate::backend::memory::trim_soon("previous worker stopped");
        }),
    );
    match spawned {
        Ok(helper) => Some(helper),
        Err(e) => {
            // The thread still stops (its token is cancelled); it is just not joined.
            cancel_on_fail.cancel();
            warn!(
                "could not spawn a thread to stop a worker ({e}); it was stopped at once and is \
                 not joined; the system is out of threads or memory"
            );
            None
        }
    }
}

impl Served {
    fn read(&self) -> std::sync::RwLockReadGuard<'_, Slots> {
        self.slots.read_recover()
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Slots> {
        self.slots.write_recover()
    }

    /// Keep a helper thread for [`ModelRegistry::shutdown`], dropping the finished ones.
    fn keep_thread(&self, helper: Option<JoinHandle<()>>) {
        let mut retiring = self.retiring.lock_recover();
        retiring.retain(|h| !h.is_finished());
        retiring.extend(helper);
    }

    /// Stop a worker that left the registry without waiting for it ([`retire_worker`]).
    fn retire(&self, slot: WorkerSlot, how: Stop) {
        self.keep_thread(retire_worker(slot, how));
    }

    /// Stop a serving worker because its memory is needed now, and wait until it is free or
    /// [`FREE_WAIT`] ran out.
    fn retire_for_room(&self, slot: WorkerSlot) {
        let freed = LoadGate::new();
        self.retire(slot, Stop::for_room(freed.clone()));
        // Opens within `FREE_WAIT` (see `OpensGate`).
        freed.wait(&CancellationToken::new());
    }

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
    /// Create the `Core` and spawn one worker per enabled model. Returns as soon as the
    /// workers are spawned; models compile in the background (see `WorkerHandle::state`).
    /// An empty `models` list is an error; models that are all disabled give an empty registry
    /// (the web UI stays up so a model can be enabled).
    pub fn start(
        config: &Config,
        metrics: &Arc<Metrics>,
        shutdown: CancellationToken,
    ) -> Result<Self> {
        Self::start_with(config, metrics, shutdown, None)
    }

    /// [`Self::start`] for a generation planned by the [`Provisioner`]
    /// (`crate::resources::provision`): a model blocked on a download either loads on what is
    /// runnable now (its file is there and only a runtime is missing) or waits with progress in
    /// its state; with `auto_download: false` it is `Failed` with the command to run. Missing
    /// runtimes are not fatal while something is being provisioned.
    ///
    /// [`Provisioner`]: crate::resources::provision::Provisioner
    pub fn start_with(
        config: &Config,
        metrics: &Arc<Metrics>,
        shutdown: CancellationToken,
        provision: Option<&Provision>,
    ) -> Result<Self> {
        Self::start_with_benchmark(config, metrics, shutdown, provision, None)
    }

    /// [`Self::start_with`], ordering each `auto` model's devices by the benchmark results at
    /// `benchmark` (`benchmark.json` beside the config, read once per registry): the measured
    /// devices fastest first, then the rest of the static ranking (see
    /// `Selection::apply_measured_order`). A missing or unreadable file changes nothing.
    pub fn start_with_benchmark(
        config: &Config,
        metrics: &Arc<Metrics>,
        shutdown: CancellationToken,
        provision: Option<&Provision>,
        benchmark: Option<&Path>,
    ) -> Result<Self> {
        Self::start_replacing(
            config,
            metrics,
            shutdown,
            provision,
            benchmark,
            None,
            NoRuntime::Fails,
        )
    }

    /// [`Self::start_with_benchmark`] for a generation that replaces `previous`, which keeps
    /// serving while this one loads: a model's first candidate that has no memory beside the
    /// old copy asks `previous` to give it up ([`Self::yield_model`]).
    ///
    /// `no_runtime`: whether it starts also when no runtime loads (every model then fails with the
    /// reason, and the pages say what to correct).
    pub fn start_replacing(
        config: &Config,
        metrics: &Arc<Metrics>,
        shutdown: CancellationToken,
        provision: Option<&Provision>,
        benchmark: Option<&Path>,
        previous: Option<Weak<ModelRegistry>>,
        no_runtime: NoRuntime,
    ) -> Result<Self> {
        if config.models.is_empty() {
            bail!(
                "no models configured: pass `--model <path> [--family yolo5|yolo8|yolo26|rtdetr]`, \
                 add entries to `models` in the config file, or fetch one with \
                 `blue-onyx-prism download-models --name IPcam-general`"
            );
        }
        validate_names(config)?;
        let enabled: Vec<&ModelConfig> = config.enabled_models().collect();
        let disabled = config.models.len() - enabled.len();
        if enabled.is_empty() {
            warn!(
                "all {disabled} configured models are disabled; nothing will be served until one \
                 is enabled on the Config page (or with `\"enabled\": true` in the config file)"
            );
        } else if disabled > 0 {
            info!(disabled, "skipping disabled models");
        }

        let opts = CoreOptions {
            cache_dir: config.cache_dir_path(),
            intra_threads: config.intra_threads,
            openvino_dir: config.openvino_dir_effective(),
        };
        let ort_opts: OrtOptions = config.ort_options();
        let mut runtimes = Runtimes::new_with(&opts, &ort_opts);
        if let Some(path) = benchmark {
            let results = crate::benchmark::BenchmarkResults::load_or_warn(path);
            let orders = crate::benchmark::auto_orders(
                results.as_ref(),
                config,
                enabled.iter().copied(),
                runtimes.hardware(),
            );
            runtimes.set_measured_orders(orders);
        }
        if let Err(e) = runtimes.require_any() {
            if provision.is_some_and(Provision::has_needs) {
                // Fresh install: the runtimes are being downloaded (or must be fetched); serve
                // HTTP with the models waiting / failed instead of exiting.
                warn!("{e:#} (the missing runtime is being provisioned)");
            } else if no_runtime == NoRuntime::GoesOn
                || (no_runtime == NoRuntime::GoesOnIfNoneIsThere && !runtimes.library_found())
            {
                warn!("{e:#}; going on without a runtime: no model runs until one loads");
            } else {
                return Err(e);
            }
        }
        let runtime_info = runtimes.info();
        if runtimes.openvino().is_some() {
            info!(
                version = %runtime_info.openvino_version,
                devices = ?runtime_info.available_devices,
                cache_dir = ?opts.cache_dir,
                "OpenVINO core ready"
            );
        } else {
            warn!(
                "OpenVINO unavailable: {}",
                runtimes.openvino_error().unwrap_or("not initialized")
            );
        }
        match runtimes.onnxruntime_version() {
            Some(v) => info!(version = %v, "ONNX Runtime ready"),
            None => info!(
                "ONNX Runtime unavailable: {}",
                runtimes.onnxruntime_error().unwrap_or("not initialized")
            ),
        }
        let selection = runtimes.selection(None);
        info!(
            auto = %crate::backend::select::format_auto(&selection),
            can_use_gpu = runtime_info.has_gpu,
            "device options probed"
        );
        let best_cpu = runtimes.best_cpu();
        for m in &enabled {
            let path = config.data_path(&m.path);
            if runtimes.measured_orders().contains_key(&path)
                && matches!(config.device_spec_for(m), Ok(DeviceSpec::Auto))
                && !config.force_cpu
            {
                let sel = runtimes.selection(Some(&path));
                info!(
                    model = %m.effective_name(),
                    auto = %crate::backend::select::format_auto(&sel),
                    "device order from benchmark results"
                );
            }
        }
        // Where each enabled model is headed and whether it can be spawned, decided before the
        // workers can hold the runtimes lock.
        let plans = plan_models(config, &runtimes, provision, best_cpu)?;
        let profile = config.profile();
        let planned_devices: Vec<_> = plans
            .iter()
            .map(|p| p.planned.as_ref().map(|(d, _)| *d))
            .collect();
        let prep_threads = preprocess_threads(config, &profile, &planned_devices);
        info!(
            profile = %profile.summary(prep_threads),
            "hardware profile"
        );
        let loaded = LoadedRuntimes::of(&runtimes);
        let startup = StartupDevices::of(&runtimes);
        let spawner = Spawner {
            runtimes: Arc::new(Mutex::new(runtimes)),
            metrics: metrics.clone(),
            shutdown,
            profile,
            prep: crate::prep::PrepPool::new(prep_threads),
            peers: Peers::new(),
            prep_threads,
            best_cpu,
            can_use_gpu: runtime_info.has_gpu,
            provision: RwLock::new(None),
            reload: Mutex::new(()),
            previous,
            loaded,
            startup,
            #[cfg(test)]
            faults: crate::worker::TestFaults::default(),
        };
        Ok(Self::with_spawner(config, spawner, plans, runtime_info))
    }

    /// Spawn the workers of `plans` in config order and build the registry over them.
    fn with_spawner(
        config: &Config,
        spawner: Spawner,
        plans: Vec<ModelPlan>,
        runtime_info: RuntimeInfo,
    ) -> Self {
        let mut workers = Vec::with_capacity(plans.len());
        // Startup order: each spawned worker waits for the previous one's gate.
        let mut prev: Option<LoadGate> = None;
        for plan in plans {
            let stop = spawner.shutdown.child_token();
            let make_room = spawner.previous.clone().map(|previous| {
                let name = plan.name.clone();
                MakeRoom::new(move || previous.upgrade().is_some_and(|r| r.yield_model(&name)))
            });
            let options = SpawnOptions {
                after: prev.clone(),
                make_room,
                ..SpawnOptions::default()
            };
            let mut handle = spawner.spawn_model(config, plan, options, stop.clone());
            let join = handle.join.take();
            if join.is_some() {
                prev = Some(handle.load_gate());
            }
            workers.push(WorkerSlot {
                handle: Arc::new(handle),
                stop,
                join,
            });
        }

        let default_idx = resolve_default(config);
        if let Some(w) = default_idx.and_then(|i| workers.get(i)) {
            info!(model = %w.handle.name, "default model for /v1/vision/detection");
        }

        let slots = Slots::from_slots(workers, default_idx, spawner.peers.clone());
        // Startup counts the enabled models before the default; every later change looks the
        // default up by name. They agree while the workers are the enabled models in config
        // order, one per plan (`plan_models`), failed ones included (QA-278).
        debug_assert_eq!(
            slots.default_idx,
            default_by_name(config, &slots.by_name, slots.workers.len()),
            "the startup default and the by-name default disagree"
        );
        Self {
            served: Arc::new(Served {
                slots: RwLock::new(slots),
                ..Served::default()
            }),
            runtime_info,
            spawner: Some(spawner),
        }
    }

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

    /// A registry with no models over `runtimes`, which reports `startup` as its startup devices
    /// (tests of pages asked while a worker holds the runtimes lock).
    #[cfg(test)]
    pub(crate) fn idle_for_test(runtimes: Runtimes, startup: StartupDevices) -> Self {
        let config = Config::default();
        let spawner = Self::spawner_for_test(&config, runtimes, startup, CancellationToken::new());
        Self::with_spawner(&config, spawner, Vec::new(), RuntimeInfo::default())
    }

    /// The registry of `config` as [`Self::start_with`] plans it, on the fake runtime, where every
    /// model loads as `openvino:cpu`; it reports `loaded` as its runtimes (tests of what starts and
    /// replaces whole generations).
    #[cfg(test)]
    pub(crate) fn fake_for_test(
        config: &Config,
        provision: Option<&Provision>,
        shutdown: CancellationToken,
        loaded: LoadedRuntimes,
    ) -> Self {
        let mut runtimes = Runtimes::fake(crate::backend::fake::FakeScript::new(1, (64, 64)));
        let mut info = RuntimeInfo::default();
        if loaded.openvino {
            runtimes = runtimes.with_openvino_cpu();
            info.available_devices = vec!["CPU".into()];
        }
        let startup = StartupDevices::of(&runtimes);
        let spawner = Spawner {
            loaded,
            ..Self::spawner_for_test(config, runtimes, startup, shutdown)
        };
        let runtimes = plan::LockedRuntimes(&spawner.runtimes, loaded);
        let plans = plan_models(config, &runtimes, provision, DeviceSpec::OPENVINO_CPU).unwrap();
        Self::with_spawner(config, spawner, plans, info)
    }

    #[cfg(test)]
    fn spawner_for_test(
        config: &Config,
        runtimes: Runtimes,
        startup: StartupDevices,
        shutdown: CancellationToken,
    ) -> Spawner {
        Spawner {
            runtimes: Arc::new(Mutex::new(runtimes)),
            metrics: Arc::new(Metrics::new("0")),
            shutdown,
            profile: config.profile(),
            prep: crate::prep::PrepPool::new(1),
            peers: Peers::new(),
            prep_threads: 1,
            best_cpu: DeviceSpec::Auto,
            can_use_gpu: false,
            provision: RwLock::new(None),
            reload: Mutex::new(()),
            previous: None,
            loaded: LoadedRuntimes::default(),
            startup,
            faults: crate::worker::TestFaults::default(),
        }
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
    fn replace_at_once(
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

    /// Stop every worker and join the threads (the registry is left empty, so a straggling
    /// request of a retired generation gets "no model"), within [`RETIRE_JOIN`] in all: see
    /// [`Self::shutdown_by`].
    pub fn shutdown(&self) {
        self.shutdown_by(Instant::now() + RETIRE_JOIN);
    }

    /// Stop every worker, then join the threads until `deadline` and leave the rest behind.
    ///
    /// Every worker's token is cancelled before the first join, so they all stop at once and
    /// the whole stop takes about the slowest one, never their sum: a cancelled worker answers
    /// what it holds ("shutting down") and exits, a loading one at its next check (between
    /// candidates, waiting for the runtimes lock, after the compile, during the warm-up). One
    /// that is still running at `deadline` (inside a compile, which cannot be interrupted) or is
    /// stuck in an inference is logged with what it was doing and left behind: its thread holds
    /// only shared handles and ends on its own. Then the helper threads stopping retired workers
    /// get what is left of the same deadline, and the image saver writes its queue
    /// ([`crate::worker::save::flush`]). Cancel the generation's token first for a prompt exit
    /// (it also cuts short the drain of workers retired by a reload).
    pub fn shutdown_by(&self, deadline: Instant) -> Stopped {
        // Taken out of the registry (not consumed): a handler of a retired generation may still
        // hold an `Arc` of it while its connection winds down; it then sees no models.
        let mut slots = {
            let mut s = self.write();
            s.peers.clear();
            std::mem::take(&mut *s)
        };
        // Replacements served nothing yet.
        let replacements = std::mem::take(&mut slots.pending);
        slots
            .workers
            .extend(replacements.into_values().map(|r| r.slot));
        // Every token first: the workers stop in parallel.
        for slot in &slots.workers {
            slot.stop.cancel();
        }
        let mut report = Stopped::default();
        for WorkerSlot { handle, join, .. } in slots.workers {
            let name = handle.name.clone();
            let state = handle.state.clone();
            let stuck = handle.is_stuck();
            // The sender goes with the last handle (an HTTP handler may hold one a bit longer).
            drop(handle);
            let Some(j) = join else {
                continue;
            };
            if stuck && !j.is_finished() {
                // Its thread may never return from the runtime: do not wait for it.
                warn!(model = %name, "worker is stuck in an inference; not waiting for it");
                report.left.push(name);
                continue;
            }
            wait_finished(&j, deadline);
            if !j.is_finished() {
                warn!(
                    model = %name,
                    "worker did not stop in time ({}), probably inside a compile, which cannot \
                     be interrupted; leaving its thread behind, it exits once the compile returns",
                    state.describe()
                );
                report.left.push(name);
                continue;
            }
            if j.join().is_err() {
                error!(model = %name, "worker thread panicked");
            }
            report.joined += 1;
            info!(model = %name, "worker stopped");
        }
        // A `swap-{name}` thread that was finishing a swap may add a helper of its own.
        loop {
            let retiring = std::mem::take(&mut *self.served.retiring.lock_recover());
            if retiring.is_empty() {
                break;
            }
            for helper in retiring {
                wait_finished(&helper, deadline);
                if !helper.is_finished() {
                    report.helpers_left += 1;
                    continue;
                }
                if helper.join().is_err() {
                    error!("thread stopping a retired worker panicked");
                }
            }
        }
        if report.helpers_left > 0 {
            warn!(
                threads = report.helpers_left,
                "threads stopping retired workers did not end in time; leaving them behind"
            );
        }
        // The workers are gone, so their last saves are queued.
        report.saves = Some(crate::worker::save::flush(deadline));
        report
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
mod tests {
    use super::*;

    #[test]
    fn bounded_lock_wait_gives_up_on_a_busy_lock() {
        let m = Arc::new(Mutex::new(1u32));
        assert_eq!(
            try_lock_within(&m, Duration::from_millis(10)).map(|g| *g),
            Some(1)
        );
        // Held for the whole wait (a compiling model): give up after about `wait`.
        let held = m.lock().unwrap();
        let t = Instant::now();
        assert!(try_lock_within(&m, Duration::from_millis(100)).is_none());
        let waited = t.elapsed();
        assert!(waited >= Duration::from_millis(100), "{waited:?}");
        assert!(waited < Duration::from_secs(2), "{waited:?}");
        drop(held);
        // Released during the wait: taken.
        let m2 = m.clone();
        let g = m.lock().unwrap();
        let h =
            std::thread::spawn(move || try_lock_within(&m2, Duration::from_secs(5)).map(|g| *g));
        std::thread::sleep(Duration::from_millis(50));
        drop(g);
        assert_eq!(h.join().unwrap(), Some(1));
        assert_eq!(RELOAD_LOCK_WAIT, Duration::from_secs(2));
    }

    /// The `swap-{name}` wait sleeps on the gate: a replacement that stays `Initializing` is
    /// looked at about once per recheck (the old 50 ms poll looked ~10 times in 500 ms), a
    /// cancel ends the wait at once, and a replacement that turns Ready ends it at once.
    #[test]
    fn swap_wait_sleeps_on_the_gate_and_ends_at_once() {
        use crate::startup::StateHandle;
        let wait = |state: StateHandle, gate: LoadGate, stop: CancellationToken| {
            std::thread::spawn(move || {
                await_replacement(
                    &state,
                    &gate,
                    &stop,
                    || true,
                    Duration::from_secs(60),
                    Duration::from_millis(250),
                )
            })
        };
        let until_done = |h: &std::thread::JoinHandle<(SwapEnd, u32)>, what: &str| {
            let t = Instant::now();
            while !h.is_finished() {
                assert!(t.elapsed() < Duration::from_secs(1), "{what}");
                std::thread::sleep(Duration::from_millis(5));
            }
        };

        // Stays Initializing: one look, then asleep until the cancel.
        let (state, gate, stop) = (
            StateHandle::new(),
            LoadGate::new(),
            CancellationToken::new(),
        );
        let h = wait(state.clone(), gate.clone(), stop.child_token());
        std::thread::sleep(Duration::from_millis(500));
        assert!(!h.is_finished());
        stop.cancel();
        until_done(&h, "a cancel did not end the wait within 1 s");
        let (end, looks) = h.join().unwrap();
        assert_eq!(end, SwapEnd::Gone);
        assert!(looks <= 2, "{looks} looks in 500 ms while Initializing");

        // Turns Ready (the state is set before the gate opens): taken over at once.
        let (state, gate, stop) = (
            StateHandle::new(),
            LoadGate::new(),
            CancellationToken::new(),
        );
        let h = wait(state.clone(), gate.clone(), stop.clone());
        std::thread::sleep(Duration::from_millis(50));
        state.set(ModelState::Ready);
        gate.open();
        until_done(&h, "a Ready replacement was not taken within 1 s");
        assert_eq!(h.join().unwrap().0, SwapEnd::Ready);

        // Failed works the same way.
        let (state, gate, stop) = (
            StateHandle::new(),
            LoadGate::new(),
            CancellationToken::new(),
        );
        let h = wait(state.clone(), gate.clone(), stop.clone());
        state.set(ModelState::Failed("no device".into()));
        gate.open();
        until_done(&h, "a Failed replacement was not seen within 1 s");
        assert_eq!(h.join().unwrap().0, SwapEnd::Failed);

        // Waiting for a download (gate open, still Initializing): looks at the slower poll,
        // then takes over once it is Ready.
        let (state, gate, stop) = (
            StateHandle::new(),
            LoadGate::new(),
            CancellationToken::new(),
        );
        gate.open();
        state.set_waiting_for_download("downloading 42%");
        let h = wait(state.clone(), gate.clone(), stop.clone());
        std::thread::sleep(Duration::from_millis(600));
        state.set(ModelState::Ready);
        let t = Instant::now();
        while !h.is_finished() {
            assert!(
                t.elapsed() < Duration::from_secs(2),
                "not taken after the download"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        let (end, looks) = h.join().unwrap();
        assert_eq!(end, SwapEnd::Ready);
        assert!(looks <= 5, "{looks} looks in ~600 ms of a download wait");

        // No longer pending (put in place by make_room): ends at the next recheck.
        let (state, gate) = (StateHandle::new(), LoadGate::new());
        let pending = std::sync::atomic::AtomicBool::new(true);
        std::thread::scope(|sc| {
            let h = sc.spawn(|| {
                await_replacement(
                    &state,
                    &gate,
                    &CancellationToken::new(),
                    || pending.load(std::sync::atomic::Ordering::SeqCst),
                    Duration::from_millis(100),
                    Duration::from_millis(250),
                )
            });
            pending.store(false, std::sync::atomic::Ordering::SeqCst);
            assert_eq!(h.join().unwrap().0, SwapEnd::Gone);
        });
    }

    /// A slot whose "worker" thread runs until its token is cancelled, or for `ignore` when it
    /// ignores the token (a compile that cannot be interrupted).
    fn slot_of(name: &str, ignore: Option<Duration>) -> WorkerSlot {
        let stop = CancellationToken::new();
        let seen = stop.clone();
        let join = std::thread::spawn(move || match ignore {
            Some(d) => std::thread::sleep(d),
            None => {
                while !seen.is_cancelled() {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        });
        let metrics = Arc::new(crate::metrics::ModelMetrics::new(name, "auto", ""));
        WorkerSlot {
            handle: Arc::new(WorkerHandle::failed(name, "test", metrics)),
            stop,
            join: Some(join),
        }
    }

    /// RA-038: a helper that cannot be started still cancels the worker's token, as its comment
    /// always claimed (before, the token was dropped uncancelled with the closure).
    #[test]
    fn a_retire_whose_helper_cannot_start_still_stops_the_worker() {
        let slot = slot_of("m", None);
        let stop = slot.stop.clone();
        let helper = retire_worker_with(slot, Stop::at_once(), |_, _| {
            Err(std::io::Error::other("no more threads"))
        });
        assert!(helper.is_none());
        assert!(stop.is_cancelled());
    }

    /// RA-016: the `stop-{name}` helper leaves a worker that does not end after its cancel
    /// (inside a compile) behind after its join wait, instead of blocking in `join` (and with
    /// it `ModelRegistry::shutdown`).
    #[test]
    fn a_retire_helper_leaves_a_worker_that_does_not_stop() {
        let slot = slot_of("m", Some(Duration::from_secs(5)));
        let how = Stop {
            join: Duration::from_millis(200),
            ..Stop::at_once()
        };
        let t = Instant::now();
        let helper = retire_worker(slot, how).unwrap();
        helper.join().unwrap();
        let took = t.elapsed();
        assert!(took >= Duration::from_millis(200), "{took:?}");
        assert!(took < Duration::from_secs(4), "{took:?}");
        // A worker that does stop is joined.
        let slot = slot_of("n", None);
        let helper = retire_worker(slot, Stop::at_once()).unwrap();
        let t = Instant::now();
        helper.join().unwrap();
        assert!(t.elapsed() < Duration::from_secs(4));
    }

    /// `shutdown_by` over hand-built slots: the ones that stop are joined, the others left
    /// behind at the shared deadline, and an empty registry has nothing to wait for.
    #[test]
    fn shutdown_by_joins_what_stops_and_leaves_the_rest() {
        let reg = ModelRegistry::from_handles(Vec::new(), None, RuntimeInfo::default());
        {
            let mut s = reg.write();
            s.workers = vec![
                slot_of("slow1", Some(Duration::from_secs(5))),
                slot_of("quick", None),
                slot_of("slow2", Some(Duration::from_secs(5))),
            ];
            s.rebuild_names();
        }
        let t = Instant::now();
        let stopped = reg.shutdown_by(Instant::now() + Duration::from_millis(300));
        let took = t.elapsed();
        assert_eq!(stopped.joined, 1, "{stopped:?}");
        assert_eq!(stopped.left, ["slow1", "slow2"], "{stopped:?}");
        assert!(took < Duration::from_secs(2), "{took:?}");
        assert!(reg.names().is_empty());
        let again = reg.shutdown_by(Instant::now());
        assert_eq!(again.joined, 0);
        assert!(again.left.is_empty());
    }

    #[test]
    fn name_normalization() {
        assert_eq!(normalize_name("IPcam-General"), "ipcam-general");
        assert_eq!(normalize_name("IPcam-general.onnx"), "ipcam-general");
        assert_eq!(normalize_name("yolo26s.XML"), "yolo26s");
        assert_eq!(normalize_name(".onnx"), ".onnx");
        assert_eq!(normalize_name(" a.b "), "a.b");
    }

    #[test]
    fn load_request_fallback_rules() {
        use crate::backend::plan_candidates;
        let gpu = ["CPU".to_string(), "GPU".to_string()];
        let plan = |c: &Config, m: &ModelConfig| -> Vec<String> {
            plan_candidates(&c.device_spec_for(m).unwrap(), &gpu)
                .iter()
                .map(|c| c.device.to_string())
                .collect()
        };
        let mut c = Config {
            device: "GPU".into(),
            ..Config::default()
        };
        let m = ModelConfig::default();
        let r = load_request(&c, &m, "m.xml".into());
        assert_eq!(r.requested, "GPU");
        assert_eq!(plan(&c, &m), ["openvino:gpu", "openvino:cpu"]);
        c.force_cpu = true;
        let r = load_request(&c, &m, "m.xml".into());
        assert_eq!(r.requested, "CPU");
        assert_eq!(plan(&c, &m), ["openvino:cpu"]);
    }

    #[test]
    fn empty_config_is_an_error() {
        let c = Config::default();
        let m = Arc::new(Metrics::new("0"));
        let err = ModelRegistry::start(&c, &m, CancellationToken::new()).expect_err("must fail");
        assert!(format!("{err:#}").contains("--model"));
    }

    #[test]
    fn duplicate_names_rejected() {
        let mut c = Config::default();
        for p in ["a/x.onnx", "b/X.xml"] {
            c.models.push(ModelConfig {
                path: p.into(),
                ..Default::default()
            });
        }
        let m = Arc::new(Metrics::new("0"));
        let err = ModelRegistry::start(&c, &m, CancellationToken::new()).expect_err("must fail");
        assert!(format!("{err:#}").contains("duplicate"));
    }

    #[test]
    fn default_model_resolution() {
        let mut c = Config::default();
        for p in ["models/yolo26s.xml", "models/IPcam-general.onnx"] {
            c.models.push(ModelConfig {
                path: p.into(),
                ..Default::default()
            });
        }
        assert_eq!(resolve_default(&c), Some(0));
        for name in ["IPcam-general", "ipcam-GENERAL.onnx", " ipcam-general "] {
            c.default_model = Some(name.into());
            assert_eq!(resolve_default(&c), Some(1), "{name}");
        }
        c.default_model = Some("yolo26s.XML".into());
        assert_eq!(resolve_default(&c), Some(0));
        c.default_model = Some("nope".into());
        assert_eq!(resolve_default(&c), Some(0));
        c.default_model = Some(String::new());
        assert_eq!(resolve_default(&c), Some(0));
        c.models.clear();
        assert_eq!(resolve_default(&c), None);
    }

    #[test]
    fn default_model_resolution_over_enabled_models() {
        let mut c = Config::default();
        for (p, enabled) in [("a.onnx", false), ("b.onnx", true), ("c.onnx", true)] {
            c.models.push(ModelConfig {
                path: p.into(),
                enabled,
                ..Default::default()
            });
        }
        // Indices are into the enabled models (= the workers): b -> 0, c -> 1.
        assert_eq!(resolve_default(&c), Some(0));
        c.default_model = Some("c".into());
        assert_eq!(resolve_default(&c), Some(1));
        // Default names a disabled model: first enabled one.
        c.default_model = Some("a".into());
        assert_eq!(resolve_default(&c), Some(0));
        for m in &mut c.models {
            m.enabled = false;
        }
        assert_eq!(resolve_default(&c), None);
    }

    /// Startup's default (enabled models counted before it) equals the by-name one every later
    /// change uses, with disabled entries before the default (QA-278).
    #[test]
    fn startup_and_by_name_defaults_agree_with_disabled_entries_first() {
        let mut c = Config::default();
        for (p, enabled) in [
            ("a.onnx", false),
            ("b.onnx", false),
            ("c.onnx", true),
            ("d.onnx", false),
            ("e.onnx", true),
        ] {
            c.models.push(ModelConfig {
                path: p.into(),
                enabled,
                ..Default::default()
            });
        }
        // The workers are the enabled models in config order, as `plan_models` makes them.
        let by_name: HashMap<String, usize> = c
            .enabled_models()
            .enumerate()
            .map(|(i, m)| (m.key(), i))
            .collect();
        for default in [
            None,
            Some("a"),
            Some("C"),
            Some("d"),
            Some("e.onnx"),
            Some("nope"),
        ] {
            c.default_model = default.map(str::to_string);
            assert_eq!(
                resolve_default(&c),
                default_by_name(&c, &by_name, by_name.len()),
                "{default:?}"
            );
        }
        c.default_model = Some("e".into());
        assert_eq!(resolve_default(&c), Some(1));
    }

    #[test]
    fn all_disabled_still_validates_names() {
        let mut c = Config::default();
        for p in ["a/x.onnx", "b/X.xml"] {
            c.models.push(ModelConfig {
                path: p.into(),
                enabled: false,
                ..Default::default()
            });
        }
        let m = Arc::new(Metrics::new("0"));
        let err = ModelRegistry::start(&c, &m, CancellationToken::new()).expect_err("must fail");
        assert!(format!("{err:#}").contains("duplicate"));
    }

    #[test]
    fn pool_size_from_profile_and_planned_devices() {
        use crate::backend::spec::{Device, Runtime, Target};
        use crate::backend::{GpuAdapter, GpuVendor, HardwareInfo};
        use crate::profile::{Facts, classify};
        let hw = HardwareInfo::new(
            "windows",
            "x86_64",
            vec![GpuAdapter {
                vendor: GpuVendor::Intel,
                name: "Intel(R) UHD Graphics 630".into(),
                vram_mb: 0,
                index: 0,
                discrete: false,
                cuda: None,
            }],
        );
        let profile = classify(&Facts::from_hardware(6, Some(16.0), &hw));
        let cpu = Device::new(Runtime::OpenVino, Target::Cpu, None).unwrap();
        let ort_cpu = Device::new(Runtime::Ort, Target::Cpu, None).unwrap();
        let gpu = Device::new(Runtime::OpenVino, Target::Gpu, None).unwrap();
        let mut c = Config::default();
        assert_eq!(preprocess_threads(&c, &profile, &[]), 3);
        assert_eq!(preprocess_threads(&c, &profile, &[Some(gpu), Some(cpu)]), 3);
        assert_eq!(
            preprocess_threads(&c, &profile, &[Some(cpu), Some(ort_cpu), None]),
            2,
            "every model on a CPU device"
        );
        assert_eq!(preprocess_threads(&c, &profile, &[None]), 3);
        c.preprocess_threads = 6;
        assert_eq!(preprocess_threads(&c, &profile, &[Some(cpu)]), 6);
        // QA-120: accepted up to 256, applied up to the cap (with a warning, once).
        c.preprocess_threads = 200;
        let cap = crate::profile::MAX_PREPROCESS_THREADS_SETTING;
        assert_eq!(preprocess_threads(&c, &profile, &[Some(gpu)]), cap);
        assert!(
            !crate::profile::warn_capped("", "preprocess_threads", 200, cap),
            "the call above warned"
        );
    }

    #[test]
    fn apply_live_swaps_settings_and_default() {
        let metrics = Metrics::new("0");
        let workers = ["a", "b"]
            .iter()
            .map(|n| WorkerHandle::failed(*n, "test", metrics.model(n)))
            .collect();
        let reg = ModelRegistry::from_handles(workers, Some(0), RuntimeInfo::default());
        let mut c = Config::default();
        for n in ["a", "b", "off"] {
            c.models.push(ModelConfig {
                name: Some(n.into()),
                path: format!("{n}.onnx").into(),
                enabled: n != "off",
                ..Default::default()
            });
        }
        // Defaults everywhere: nothing changes.
        assert_eq!(reg.apply_live(&c), LiveApplied::default());
        c.confidence_threshold = 0.3;
        c.models[1].confidence_threshold = Some(0.8);
        c.models[1].object_filter = Some(vec!["person".into()]);
        c.request_timeout_secs = 3;
        c.default_model = Some("B".into());
        let applied = reg.apply_live(&c);
        assert_eq!(applied.models, ["a", "b"]);
        assert!(applied.default_changed);
        assert_eq!(reg.default_model().unwrap().name, "b");
        let a = reg.by_name("a").unwrap();
        assert_eq!(a.live().confidence_threshold, 0.3);
        assert_eq!(a.request_timeout(), Duration::from_secs(3));
        let b = reg.by_name("b").unwrap().live();
        assert_eq!(b.confidence_threshold, 0.8);
        assert_eq!(b.object_filter, ["person"]);
        // Idempotent.
        assert_eq!(reg.apply_live(&c), LiveApplied::default());
        // A device profile is live too: swapped in, no reload.
        c.models[0]
            .device_thresholds
            .insert("openvino:gpu".into(), 0.25);
        let applied = reg.apply_live(&c);
        assert_eq!(applied.models, ["a"]);
        assert!(!applied.default_changed);
        assert_eq!(reg.reloads("a"), 0);
        let a = reg.by_name("a").unwrap();
        assert_eq!(a.live().confidence_threshold, 0.3);
        assert_eq!(
            a.live().threshold_for("openvino:gpu.0"),
            (
                0.25,
                crate::config::ThresholdSource::Device("openvino:gpu".into())
            )
        );
        // Not loaded: the fallback.
        assert_eq!(
            a.effective_threshold(),
            (0.3, crate::config::ThresholdSource::Global)
        );
        *a.device.write().unwrap() = Some(crate::backend::DeviceInfo {
            spec: "openvino:gpu".into(),
            ..Default::default()
        });
        assert_eq!(a.effective_threshold().0, 0.25);
        c.models[0]
            .device_thresholds
            .insert("openvino:gpu".into(), 0.2);
        assert_eq!(reg.apply_live(&c).models, ["a"]);
        assert_eq!(a.effective_threshold().0, 0.2);
        assert_eq!(reg.apply_live(&c), LiveApplied::default());
        // A default that is not served falls back to the first served model.
        c.default_model = Some("off".into());
        assert!(reg.apply_live(&c).default_changed);
        assert_eq!(reg.default_model().unwrap().name, "a");
    }

    #[test]
    fn registries_from_handles_cannot_reload() {
        let metrics = Metrics::new("0");
        let reg = ModelRegistry::from_handles(
            vec![WorkerHandle::failed("a", "test", metrics.model("a"))],
            Some(0),
            RuntimeInfo::default(),
        );
        assert!(!reg.can_reload());
        let c = Config::default();
        assert!(reg.reload_model("a", &c, None).is_err());
        assert_eq!(reg.reloads("a"), 0);
        assert_eq!(reg.names(), ["a"]);
    }

    #[test]
    fn peers_follow_the_served_workers() {
        let metrics = Metrics::new("0");
        let reg = ModelRegistry::from_handles(
            vec![
                WorkerHandle::failed("Day", "test", metrics.model("Day")),
                WorkerHandle::failed("night", "test", metrics.model("night")),
            ],
            Some(0),
            RuntimeInfo::default(),
        );
        let peers = reg.peers();
        assert_eq!(peers.get("NIGHT.onnx").unwrap().name, "night");
        assert_eq!(peers.get("day").unwrap().name, "Day");
        assert!(peers.get("other").is_none());
        // A worker taken out of the registry drops out of the directory with its last handle.
        let night = {
            let mut s = reg.write();
            let i = s.by_name["night"];
            let slot = s.workers.remove(i);
            s.rebuild_names();
            slot
        };
        assert!(peers.get("night").is_none());
        drop(night);
        reg.shutdown();
        assert!(peers.get("day").is_none(), "cleared at shutdown");
    }

    #[test]
    fn shutdown_joins_retired_workers() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let metrics = Metrics::new("0");
        let reg = ModelRegistry::from_handles(Vec::new(), None, RuntimeInfo::default());
        let generation = CancellationToken::new();
        let stopped = Arc::new(AtomicBool::new(false));
        // A worker that only exits once its token is cancelled (its sender is still held).
        let stop = generation.child_token();
        let (token, flag) = (stop.clone(), stopped.clone());
        let join = std::thread::spawn(move || {
            while !token.is_cancelled() {
                std::thread::sleep(Duration::from_millis(5));
            }
            std::thread::sleep(Duration::from_millis(50));
            flag.store(true, Ordering::SeqCst);
        });
        let slot = WorkerSlot {
            handle: Arc::new(WorkerHandle::failed("a", "test", metrics.model("a"))),
            stop,
            join: Some(join),
        };
        let how = Stop::draining(&slot.handle);
        reg.served.retire(slot, how);
        // A handle without a thread is cancelled in place; no helper is kept.
        let b_stop = generation.child_token();
        let slot = WorkerSlot {
            handle: Arc::new(WorkerHandle::failed("b", "test", metrics.model("b"))),
            stop: b_stop.clone(),
            join: None,
        };
        let how = Stop::draining(&slot.handle);
        reg.served.retire(slot, how);
        assert!(b_stop.is_cancelled());
        assert_eq!(reg.served.retiring.lock_recover().len(), 1);
        assert!(!stopped.load(Ordering::SeqCst));
        // Cancelling the generation token first (as the runner does) cuts the drain short; the
        // helper then joins the worker, and shutdown joins the helper.
        let t = Instant::now();
        generation.cancel();
        reg.shutdown();
        assert!(
            stopped.load(Ordering::SeqCst),
            "shutdown returned before the worker"
        );
        assert!(t.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn reload_texts() {
        let r = Reload::Spawned {
            name: "m".into(),
            device: "OpenVINO CPU".into(),
            replaced: true,
        };
        assert_eq!(r.describe(), "reloading m on OpenVINO CPU");
        let r = Reload::Spawned {
            name: "m".into(),
            device: "auto".into(),
            replaced: false,
        };
        assert_eq!(r.describe(), "loading m on auto");
        assert_eq!(
            Reload::Stopped { name: "m".into() }.describe(),
            "stopping m"
        );
    }
}
