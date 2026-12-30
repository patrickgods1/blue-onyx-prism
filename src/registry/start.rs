//! Starting a generation's registry: loading the runtimes and what to do when none loads
//! ([`NoRuntime`]), the default model, the size of the decode + preprocess pool, and the first
//! worker of every enabled model in config order. [`Spawner`] keeps what a later reload needs to
//! start a worker the same way.

#[cfg(test)]
use super::plan;
use super::plan::try_lock_runtimes;
use super::slots::{Slots, WorkerSlot, default_by_name};
use super::{
    ModelPlan, ModelRegistry, PlanOutcome, RuntimeInfo, Served, plan_models, validate_names,
};
use crate::backend::{Candidate, CoreOptions, DeviceSpec, OrtOptions, Runtimes};
use crate::config::{Config, ModelConfig};
use crate::metrics::Metrics;
use crate::profile::Profile;
use crate::resources::provision::Provision;
use crate::worker::{LoadGate, MakeRoom, Peers, WorkerConfig, WorkerHandle, spawn_worker_after};
use anyhow::{Result, bail};
use std::path::Path;
use std::sync::{Arc, Mutex, RwLock, Weak};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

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
pub(super) struct Spawner {
    pub(super) runtimes: Arc<Mutex<Runtimes>>,
    pub(super) metrics: Arc<Metrics>,
    /// The generation's worker token (each worker gets a child of it).
    pub(super) shutdown: CancellationToken,
    pub(super) profile: Profile,
    /// The generation's decode + preprocess pool (shared by every worker, reloads included).
    pub(super) prep: Arc<crate::prep::PrepPool>,
    /// The generation's worker directory (shared with [`Slots::peers`]).
    pub(super) peers: Peers,
    pub(super) prep_threads: usize,
    pub(super) best_cpu: DeviceSpec,
    pub(super) can_use_gpu: bool,
    /// The provisioning plan made for the latest reload (None: the generation's plan holds).
    pub(super) provision: RwLock<Option<Arc<Provision>>>,
    /// One reload at a time.
    pub(super) reload: Mutex<()>,
    /// The generation this one replaces, which still serves while this one loads: a first
    /// candidate with no memory beside it asks it for room ([`ModelRegistry::yield_model`]).
    pub(super) previous: Option<Weak<ModelRegistry>>,
    pub(super) loaded: LoadedRuntimes,
    /// See [`StartupDevices`].
    pub(super) startup: StartupDevices,
    /// What tests make go wrong in this registry's workers.
    #[cfg(test)]
    pub(super) faults: crate::worker::TestFaults,
}

/// How to start a worker, beyond its plan.
#[derive(Default)]
pub(super) struct SpawnOptions {
    /// The [`LoadGate`] to wait for before loading (startup order; a reload that waits for the
    /// old worker to free its device).
    pub(super) after: Option<LoadGate>,
    /// See [`WorkerConfig::only`].
    pub(super) only: Option<Candidate>,
    /// See [`WorkerConfig::make_room`].
    pub(super) make_room: Option<MakeRoom>,
    /// See [`WorkerConfig::recovering_from`].
    pub(super) recovering_from: Option<String>,
    /// An automatic reload ([`WorkerHandle::is_recovery`]).
    pub(super) recovery: bool,
    /// A worker that loads beside the one serving: the model's metrics keep showing that one.
    pub(super) beside: bool,
}

impl Spawner {
    /// Spawn the worker of a planned model (or a `Failed` handle when the plan failed: missing
    /// file, pending export, bad classes, downloads that must be fetched by hand); `stop` is its
    /// own token. The returned handle owns the thread's join handle (`join`), None for a failed
    /// handle.
    pub(super) fn spawn_model(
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
    pub(super) fn planned_devices(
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
    /// devices in their order (`benchmark::speed_order`), then the rest of the static ranking (see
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
    pub(super) fn with_spawner(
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
}

#[cfg(test)]
mod tests;
