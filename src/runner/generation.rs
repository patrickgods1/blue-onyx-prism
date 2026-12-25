//! One generation of the server: what lives for the whole run and builds generations ([`Process`]), a
//! generation not serving yet ([`Built`]), one that is or was current with how it is retired
//! ([`Generation`]), and the wait before a new one takes over ([`wait_for_takeover`]).

#[cfg(test)]
use super::runtime_tests;
use super::stop;
use super::watcher::spawn_watcher;
use crate::cli::LogReloadHandle;
use crate::config::Config;
use crate::metrics::Metrics;
use crate::registry::{ModelRegistry, NoRuntime};
use crate::resources::provision::{Provision, Provisioner};
use crate::server::{self, AppState};
use anyhow::Result;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

/// How long a retired generation's in-flight requests may take before its workers are stopped.
pub(super) const DRAIN: Duration = Duration::from_secs(5);

/// How long a restart waits for the benchmark it cancelled (a compile cannot be interrupted).
const RESTART_BENCHMARK_WAIT: Duration = Duration::from_secs(30);

/// How long a new generation may load while the old one serves before it takes over anyway (the
/// time after which a compile counts as slow: a model that never finishes must not hold config
/// changes off the running service for ever).
pub(super) const TAKEOVER_WAIT: Duration = Duration::from_secs(5 * 60);

/// How often the takeover looks at the new generation's models.
const TAKEOVER_POLL: Duration = Duration::from_millis(100);

/// True when the next generation can take over from one serving the `serving` models (by
/// normalized name): none of those is still loading (`loading`, same names). A model that
/// failed there takes over as failed, as it would have without the wait, and a model the old
/// generation does not serve has nothing to protect.
fn takeover_ready(serving: &[String], loading: &[String]) -> bool {
    !loading.iter().any(|m| serving.contains(m))
}

/// A restart: let `old` serve until `next` has loaded the models `old` serves, at most `limit`.
/// Returns early when `generation` is cancelled (a shutdown, or a runtime installed meanwhile:
/// the restart that follows waits again).
pub(super) fn wait_for_takeover(
    old: &ModelRegistry,
    next: &ModelRegistry,
    generation: &CancellationToken,
    limit: Duration,
) {
    let names = |r: &ModelRegistry, keep: &dyn Fn(&crate::worker::WorkerHandle) -> bool| {
        r.workers()
            .iter()
            .filter(|w| keep(w))
            .map(|w| crate::registry::normalize_name(&w.name))
            .collect::<Vec<_>>()
    };
    let started = Instant::now();
    while !generation.is_cancelled() {
        let serving = names(old, &|w| w.state.is_ready());
        let loading = names(next, &|w| {
            w.state.get() == crate::startup::ModelState::Initializing
                && !w.accepts_while_initializing()
        });
        if takeover_ready(&serving, &loading) {
            return;
        }
        if started.elapsed() >= limit {
            warn!(
                models = ?loading,
                "still loading after {} s; the new generation takes over anyway, so these are \
                 answered \"initializing\" until they are ready",
                limit.as_secs()
            );
            return;
        }
        std::thread::sleep(TAKEOVER_POLL);
    }
}

/// A generation that is (or was) current: what has to be stopped once it is replaced.
pub(super) struct Generation {
    pub(super) state: Arc<AppState>,
    pub(super) registry: Arc<ModelRegistry>,
    workers: CancellationToken,
    pub(super) watcher: Option<std::thread::JoinHandle<()>>,
    /// Reloads models that fail while serving ([`crate::supervisor`]).
    supervisor: Option<std::thread::JoinHandle<()>>,
    /// Applies config file edits made on disk ([`crate::config_store::spawn_disk_watch`]).
    pub(super) disk_watch: Option<std::thread::JoinHandle<()>>,
}

impl Generation {
    /// Stop a generation that is no longer current: wait until its in-flight requests let go of
    /// its state (at most `drain`), then stop its workers, watcher and supervisor.
    pub(super) fn retire(self, drain: Duration) {
        let Generation {
            state,
            registry,
            workers,
            watcher,
            supervisor,
            disk_watch,
        } = self;
        state.restart.cancel();
        let deadline = Instant::now() + drain;
        while Arc::strong_count(&state) > 1 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        if Arc::strong_count(&state) > 1 {
            warn!(
                "requests of the previous generation still running after {} s; stopping its workers",
                drain.as_secs()
            );
        }
        drop(state);
        workers.cancel();
        if let Some(w) = watcher
            && w.join().is_err()
        {
            warn!("resource watcher panicked");
        }
        if let Some(s) = supervisor
            && s.join().is_err()
        {
            warn!("model supervisor panicked");
        }
        if let Some(d) = disk_watch
            && d.join().is_err()
        {
            warn!("config file watch panicked");
        }
        // Shut down in place even when a connection task still holds the generation's state
        // (axum drops a connection's router clone after signalling the server future, see
        // `SHUTDOWN_LINGER`): the workers are always joined.
        if Arc::strong_count(&registry) > 1 {
            debug!(
                "registry still referenced by a winding-down request; shutting it down in place"
            );
        }
        registry.shutdown();
        drop(registry);
        // The generation's workers, prep pool and (once the last holder lets go) runtimes are
        // freed: give that memory back (RA-077).
        crate::backend::memory::trim_soon("previous generation retired");
    }
}

/// A generation [`Process::build_generation`] made, not serving yet.
pub(super) struct Built {
    /// Cancelled by `POST /config/restart` or for an installed runtime
    /// ([`AppState::restart_for_runtime`]): the loop builds the next one.
    pub(super) generation: CancellationToken,
    /// The ONNX Runtime flavor the process has loaded (fixed once an earlier generation loaded
    /// one; else this one's).
    pub(super) loaded_ort: Option<crate::resources::catalog::Flavor>,
    /// Its state, registry, workers, watcher and supervisor. No disk watch yet: that starts once
    /// the store has adopted this generation's config.
    pub(super) next: Generation,
}

/// What lives for the whole run (every generation shares it).
pub(super) struct Process {
    log: LogReloadHandle,
    pub(super) provisioner: Arc<Provisioner>,
    /// The address bound at process start (a changed port or address shows as pending until
    /// the process restarts).
    bound_address: std::net::IpAddr,
    bound_port: u16,
    /// The HTTPS listener's settings at process start (`https_port`, `tls_cert_path`,
    /// `tls_key_path`): like the port, a change is pending until the process restarts.
    https: (u16, Option<PathBuf>, Option<PathBuf>),
    /// `log_path` and `log_format` at process start: the log file is opened once.
    log_file: (Option<PathBuf>, crate::config::LogFormat),
    /// `openvino_dir` and `onnxruntime_dir` of the generation from which on the process is tied to
    /// that folder (empty: not yet), so they stay ([`Process::in_force`]).
    openvino_dir: OnceLock<Option<PathBuf>>,
    onnxruntime_dir: OnceLock<Option<PathBuf>>,
    /// What every generation's [`AppState`] shares ([`server::ProcessParts`]): the run's start,
    /// the config path, the log handle, the process-lifetime metrics (counters and histograms
    /// survive generation restarts), the live config store (revision, change log; a restart that
    /// reloads the file, or restores the previous config, adopts it as a logged change), one
    /// benchmark runner (its last results survive a restart), the running exports and imports
    /// of the Jobs tab, wrong API tokens, passwords and setup codes per peer with the hashing
    /// permits (a restart forgives none), and the accounts, sessions and device cookies (a
    /// restart signs nobody out).
    pub(super) parts: server::ProcessParts,
}

impl Process {
    /// What the run shares, for `config` and the listener bound at `bound_port`: the config
    /// store, the benchmark runner, the sign-in state (accounts loaded from `config`'s data root,
    /// read here) and the metrics. `started` is the run's start.
    pub(super) fn new(
        config: &Config,
        config_path: PathBuf,
        log: LogReloadHandle,
        provisioner: Arc<Provisioner>,
        started: Instant,
        bound_port: u16,
    ) -> Self {
        let config_store = Arc::new(crate::config_store::ConfigStore::new(
            config.clone(),
            config_path.clone(),
        ));
        let benchmark = crate::benchmark::service::BenchmarkService::new();
        let auth = Arc::new(crate::accounts::Auth::load(
            &config.data_root(),
            crate::accounts::now(),
        ));
        Self {
            bound_address: config.bind_address,
            bound_port,
            https: (
                config.https_port,
                config.tls_cert_path.clone(),
                config.tls_key_path.clone(),
            ),
            log_file: (config.log_path.clone(), config.log_format),
            openvino_dir: OnceLock::new(),
            onnxruntime_dir: OnceLock::new(),
            parts: server::ProcessParts {
                metrics: Arc::new(Metrics::new(crate::VERSION)),
                config: config_store,
                config_path,
                started,
                log_reload: Some(log.clone()),
                benchmark,
                side_jobs: Arc::default(),
                admin_failures: Arc::new(std::sync::Mutex::new(
                    crate::server::FailureLimit::per_address(),
                )),
                login: Arc::default(),
                auth,
                network: server::network_state(),
            },
            log,
            provisioner,
        }
    }

    /// Start the registry of a generation (models compile in the background).
    fn start_registry(
        &self,
        config: &Config,
        workers: &CancellationToken,
        provision: &Arc<Provision>,
        previous: Option<std::sync::Weak<ModelRegistry>>,
        no_runtime: NoRuntime,
    ) -> Result<ModelRegistry> {
        #[cfg(test)]
        if let Some(fake) =
            runtime_tests::fake_registry(self, config, workers, provision, no_runtime)
        {
            return Ok(fake);
        }
        ModelRegistry::start_replacing(
            config,
            &self.parts.metrics,
            workers.clone(),
            Some(provision),
            Some(&crate::benchmark::results_path(&self.parts.config_path)),
            previous,
            no_runtime,
        )
    }

    /// Build a generation for `config`, in this order: the decode ceiling, the data root the
    /// stop timeline sweeps, the generation and worker tokens, the provisioning plan, the
    /// registry (models compile in the background), its `AppState`, the data-root warning, the
    /// API token, the resource watcher and the model supervisor. `serving` is the registry of
    /// the generation it replaces; `loaded_ort` the flavor an earlier generation loaded.
    /// `no_runtime`: whether it starts also when no runtime loads. An error: the registry did not
    /// start (no thread was spawned; the caller decides what next).
    pub(super) fn build_generation(
        &self,
        config: &Config,
        shutdown: &CancellationToken,
        serving: Option<std::sync::Weak<ModelRegistry>>,
        loaded_ort: Option<crate::resources::catalog::Flavor>,
        no_runtime: NoRuntime,
    ) -> Result<Built> {
        // The decode ceiling follows the generation's config (and every later config change,
        // see `ConfigStore`).
        crate::image::set_max_pixels(config.max_image_pixels);
        stop::remember_data_root(&config.data_root());
        let generation = shutdown.child_token();
        let workers = shutdown.child_token();
        // Before the plan is made: a download that ends right after it is heard of.
        let events = self.provisioner.subscribe();
        let provision = Arc::new(self.provisioner.start_generation(config, loaded_ort));
        for text in &provision.folder_warnings {
            warn!("{text}");
        }
        let registry =
            Arc::new(self.start_registry(config, &workers, &provision, serving, no_runtime)?);
        info!(models = ?registry.names(), "models registered (compiling in the background)");
        let loaded_ort = loaded_ort.or_else(|| registry.loaded_runtimes().ort);
        let state = self.state_for(
            config,
            &registry,
            &provision,
            &generation,
            shutdown,
            loaded_ort,
        );
        self.note_data_root(config);
        // The token of the data root the process started with: the one the service checks.
        crate::admin_token::ensure_for(&Config {
            download_dir: Some(self.parts.auth.data_root().to_path_buf()),
            ..config.clone()
        });
        let watcher = spawn_watcher(
            events,
            provision,
            Arc::downgrade(&state),
            generation.clone(),
        );
        let supervisor = crate::supervisor::spawn(Arc::downgrade(&state), generation.clone());
        Ok(Built {
            generation,
            loaded_ort,
            next: Generation {
                state,
                registry,
                workers,
                watcher,
                supervisor,
                disk_watch: None,
            },
        })
    }

    /// A restart: a benchmark still running uses the runtimes of the generation that is ending,
    /// so stop it and wait (up to `RESTART_BENCHMARK_WAIT`). A stop of the run does not come
    /// here: its timeline cancels the benchmark at t0 and waits later ([`stop`]).
    pub(super) fn stop_benchmark(&self) {
        if self.parts.benchmark.cancel() {
            info!("benchmark cancelled by the restart");
            if !self.parts.benchmark.wait_idle(RESTART_BENCHMARK_WAIT) {
                warn!(
                    "{}",
                    stop::abandoned_benchmark(
                        self.parts.benchmark.running().as_ref(),
                        RESTART_BENCHMARK_WAIT
                    )
                );
            }
        }
    }

    /// What runs in a generation of `config`: `config`, but every setting only a process restart
    /// applies ([`crate::config_merge::PROCESS_GLOBALS`]) as this process has it, so that a changed
    /// one stays pending until then. A runtime's folder is one of those only once the process is
    /// tied to it: `openvino_fixed` ([`crate::backend::libs::openvino_folder_fixed`]) and
    /// `ort_held` ([`crate::backend::held_onnxruntime`]). Until then each generation looks in
    /// `config`'s.
    fn in_force(&self, config: &Config, openvino_fixed: bool, ort_held: bool) -> Config {
        let mut running = config.clone();
        running.normalize();
        running.port = self.bound_port;
        running.bind_address = self.bound_address;
        (
            running.https_port,
            running.tls_cert_path,
            running.tls_key_path,
        ) = self.https.clone();
        (running.log_path, running.log_format) = self.log_file.clone();
        let keep = |tied: bool, first: &OnceLock<Option<PathBuf>>, dir: &mut Option<PathBuf>| {
            if tied {
                first.get_or_init(|| dir.clone());
            }
            if let Some(kept) = first.get() {
                dir.clone_from(kept);
            }
        };
        keep(
            openvino_fixed,
            &self.openvino_dir,
            &mut running.openvino_dir,
        );
        keep(
            ort_held,
            &self.onnxruntime_dir,
            &mut running.onnxruntime_dir,
        );
        running
    }

    /// The `AppState` of a generation running `config` on `registry`.
    fn state_for(
        &self,
        config: &Config,
        registry: &Arc<ModelRegistry>,
        provision: &Arc<Provision>,
        generation: &CancellationToken,
        shutdown: &CancellationToken,
        loaded_ort: Option<crate::resources::catalog::Flavor>,
    ) -> Arc<AppState> {
        let openvino_fixed = crate::backend::libs::openvino_folder_fixed();
        let ort_held = crate::backend::held_onnxruntime().is_some();
        let running = self.in_force(config, openvino_fixed, ort_held);
        let resources = crate::resources::status::ResourcesCtx {
            provisioner: self.provisioner.clone(),
            provision: provision.clone(),
            openvino_loaded: registry.loaded_runtimes().openvino,
            ort_loaded: loaded_ort,
        };
        Arc::new(AppState::assemble(
            &self.parts,
            registry.clone(),
            running,
            generation.clone(),
            shutdown.clone(),
            Some(resources),
        ))
    }

    /// Warn once when `config` names another data root than the one the accounts, sessions,
    /// setup code and API token were loaded from: those stay where they are until the process
    /// restarts (a generation restart does not move them).
    fn note_data_root(&self, config: &Config) {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let now = config.data_root();
        if now != self.parts.auth.data_root() && !WARNED.swap(true, Ordering::Relaxed) {
            warn!(
                accounts = %self.parts.auth.data_root().display(),
                download_dir = %now.display(),
                "download_dir changed: the web UI accounts, sessions and API token stay in the old \
                 data root until the process restarts (restart the service or the program, after \
                 moving its auth folder there if you want to keep them)"
            );
        }
    }

    /// The config of the next generation after `POST /config/restart`: the config file again, or
    /// `current` when it cannot be used. Without any model it gets the default one, in memory only, as
    /// wherever the store reads the file. Applies a changed log level and warns about the settings that
    /// wait for a process restart.
    pub(super) fn reload_config(&self, current: &Config) -> Config {
        info!(config = %self.parts.config_path.display(), "restarting: reloading the config file");
        let mut next = match Config::load(&self.parts.config_path) {
            Ok(c) => c,
            Err(e) => {
                warn!("{e:#}; keeping the running config until the file is fixed");
                current.clone()
            }
        };
        next.seed_default_model();
        // Not the running config's: the disk watch may have read the file already, and it leaves the
        // level to this. So does a restart that failed.
        if next.log_level != self.log.level()
            && let Err(e) = self.log.set_level(next.log_level)
        {
            warn!("{e:#}");
        }
        if next.timezone != current.timezone {
            crate::clock::change(next.timezone);
        }
        // A runtime folder counts once this process is tied to one: `false` records none here.
        let running = self.in_force(&next, false, false);
        let waiting = crate::config_merge::pending(&running, &next).process;
        if !waiting.is_empty() {
            warn!(
                "Restart server does not apply these settings, only a restart of the service or \
                 the program does: {}",
                waiting.join("; ")
            );
        }
        next
    }
}

#[cfg(test)]
mod tests;
