//! The server run loop shared by the CLI binary and the Windows service.
//!
//! One *generation* is one [`ModelRegistry`] plus its [`AppState`]. `POST /config/restart` cancels
//! the generation token: the loop reloads the config file, applies a changed log level, and starts
//! the next generation. If the new config fails to start, the previous one is restored. That one
//! starts also when no runtime loads, and the first generation of a process when there is none at
//! all: the pages stay up and say why no model runs. Cancelling the `shutdown` token (Ctrl-C/SIGTERM
//! in the CLI, Stop in the service) ends the loop.
//!
//! On-demand resources (phase 7.3): before each generation the [`Provisioner`] (which owns the
//! download manager for the whole run) works out what the config is missing and queues it.
//! When a runtime the generation can use gets installed, a watcher thread (one in every
//! generation, also in one that needs nothing) restarts the generation the same way
//! `/config/restart` does, but starts from the live in-memory config (runtime libraries load once
//! per generation); an installed model file reloads only the models that failed without it. A
//! config change that puts a model on a runtime installed since the generation started asks for
//! the same restart ([`crate::resources::provision::runtime_to_load`]).
//!
//! The HTTP listener is bound once per run and serves [`server::Shared`]: a restart builds the
//! next generation while the old one keeps answering, swaps it in once its models are ready (at
//! most after `TAKEOVER_WAIT`), and stops the old workers once its in-flight requests have
//! finished (at most `DRAIN`). So requests do not see "initializing" for a restart, except a
//! model whose new copy had no memory beside the old one: the old copy goes first
//! (`ModelRegistry::yield_model`).
//!
//! # Stopping
//!
//! One timeline ([`stop`], audit 2026-11 RA-009) starts at the first stop request, t0 (Ctrl-C,
//! SIGTERM, the service's Stop / Preshutdown, a 131 restart of the service, or the run ending on
//! an error). Every step is measured from t0, never from the end of the step before it, so the
//! waits overlap instead of adding up:
//!
//! | Step | What | Bound (from t0) |
//! |---|---|---|
//! | 0 | `shutdown` cancelled: accept loops stop, graceful HTTP close starts, workers, watcher, supervisor, sweeper and session flusher see it | at once |
//! | 1 | benchmark cancelled (no wait); training queue, model export + downloads, collector told to stop for exit, each on its own thread | signalled at once, done by [`JOBS_STOP`] (15 s) |
//! | 2 | HTTP stop: in-flight requests finish, then open connections are closed ([`server::SERVER_STOP_BOUND`], 11 s) | [`SERVER_STOP_TIMEOUT`] (12 s) |
//! | 3 | benchmark thread idle, else abandoned (warned, breadcrumb kept) | [`BENCHMARK_STOP`] (15 s) |
//! | 4 | step-1 threads joined, else abandoned (warned) | [`JOBS_STOP`] + [`JOIN_SLACK`] (16 s) |
//! | 5 | forced sessions flush | ms |
//! | 6 | last generation retired: linger ([`SHUTDOWN_LINGER`], 1 s), its helper threads (about 3 s), `ModelRegistry::shutdown` (bounded by the registry, budgeted [`REGISTRY_STOP`], 20 s) | about 40 s |
//! | 7 | run's threads (retention sweeper, session flusher) and the provisioner dropped | bounded by their owners |
//! | 8 | binary: `Runtime::shutdown_timeout` ([`RUNTIME_SHUTDOWN_GRACE`], 5 s), then the file log flushed (`cli::flush_logs`, about 1 s) | about 47 s |
//! | - | hard bound: [`SHUTDOWN_DEADLINE`] (60 s); the CLI exits 1, the service reports Stopped; both first kill this process's recorded child trees and flush the log ([`stop::before_forced_exit`]) | 60 s |
//!
//! Service managers wait longer than the hard bound, so the app's own end always runs:
//! [`SERVICE_MANAGER_STOP`] (75 s) is systemd's `TimeoutStopSec`, launchd's `ExitTimeOut`, Docker
//! compose's `stop_grace_period` and the Windows preshutdown timeout; `service stop|restart`
//! waits [`SERVICE_CTL_STOP_WAIT`] (85 s). A test reads the deploy files and checks them.

use crate::cli::LogReloadHandle;
use crate::config::Config;
use crate::config_store::Restarted;
use crate::metrics::Metrics;
use crate::registry::{LoadedRuntimes, ModelRegistry, NoRuntime};
use crate::resources::catalog::{self, Platform};
use crate::resources::manager::{Subscription, waits_for_next_start};
use crate::resources::provision::{Provision, ProvisionOptions, Provisioner};
use crate::server::{self, AppState};
use crate::sync::LockExt;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};

/// Error for a config without models (the server has nothing to serve). The binaries give
/// such a config the default model first (`cli::seed_default_model`), so this only fires for
/// library callers.
pub fn ensure_models(config: &Config, config_path: &std::path::Path) -> Result<()> {
    if config.models.is_empty() {
        anyhow::bail!(
            "no models configured in {}, so there is nothing to serve. Add one with \
             `blue-onyx-prism add-model --path <file>`, start with `--model <path/to/model.onnx> \
             --family yolo5`, or fetch the default with `blue-onyx-prism download-models --name \
             IPcam-general --add-to-config`",
            config_path.display()
        );
    }
    Ok(())
}

mod stop;
pub use stop::{before_forced_exit, kill_own_children};

/// How long after the stop request (t0) the runner waits for the HTTP server task: the server
/// closes its connections within [`server::SERVER_STOP_BOUND`] of t0 (requests finish, then the
/// connections still open are dropped), plus a second of margin; past it the task is aborted.
pub const SERVER_STOP_TIMEOUT: Duration =
    server::SERVER_STOP_BOUND.saturating_add(Duration::from_secs(1));

/// The deadline (from t0) of the step-1 stops: the training queue, model export and downloads,
/// and the collector (see the module docs).
pub const JOBS_STOP: Duration = Duration::from_secs(15);

/// How long (from t0) a cancelled benchmark may take to end before its thread is abandoned (a
/// model compile cannot be interrupted).
pub const BENCHMARK_STOP: Duration = Duration::from_secs(15);

/// How long past [`JOBS_STOP`] the runner waits for a step-1 thread before going on without it.
pub const JOIN_SLACK: Duration = Duration::from_secs(1);

/// What the stop budgets for `ModelRegistry::shutdown` (the registry bounds its own joins).
pub const REGISTRY_STOP: Duration = Duration::from_secs(20);

/// How long `Runtime::shutdown_timeout` waits for blocking tasks when a binary exits.
pub const RUNTIME_SHUTDOWN_GRACE: Duration = Duration::from_secs(5);

/// Upper bound of a whole shutdown (CLI hard deadline; the Windows service stops waiting and
/// reports Stopped after it).
pub const SHUTDOWN_DEADLINE: Duration = Duration::from_secs(60);

/// How long a service manager lets the process stop before it kills it: systemd
/// `TimeoutStopSec`, launchd `ExitTimeOut`, compose `stop_grace_period`, the Windows service's
/// preshutdown timeout. Above [`SHUTDOWN_DEADLINE`], so the app's own bounded end (and its log
/// line naming what was stuck) always runs first.
pub const SERVICE_MANAGER_STOP: Duration = Duration::from_secs(75);

/// How long `service stop|restart` waits for the service to stop: above
/// [`SERVICE_MANAGER_STOP`] (launchd's `bootout` returns before the process exits).
pub const SERVICE_CTL_STOP_WAIT: Duration = Duration::from_secs(85);

/// How long `service start|restart` waits for the service to run: the Windows service stays
/// StartPending until its port is bound, at most [`BIND_GIVE_UP`].
pub const SERVICE_CTL_START_WAIT: Duration = Duration::from_secs(75);

// The table in the module docs: the normal stop ends well inside the hard bound, and every
// service-manager wait is longer than it.
const _: () = {
    let steps = JOBS_STOP.as_secs()
        + JOIN_SLACK.as_secs()
        + SHUTDOWN_LINGER.as_secs()
        + 3
        + REGISTRY_STOP.as_secs()
        + RUNTIME_SHUTDOWN_GRACE.as_secs()
        + 1;
    assert!(steps < SHUTDOWN_DEADLINE.as_secs());
    assert!(SERVER_STOP_TIMEOUT.as_secs() <= JOBS_STOP.as_secs());
    assert!(BENCHMARK_STOP.as_secs() <= JOBS_STOP.as_secs() + JOIN_SLACK.as_secs());
    assert!(SERVICE_MANAGER_STOP.as_secs() >= SHUTDOWN_DEADLINE.as_secs() + 15);
    assert!(SERVICE_CTL_STOP_WAIT.as_secs() >= SERVICE_MANAGER_STOP.as_secs() + 10);
    assert!(SERVICE_CTL_START_WAIT.as_secs() >= BIND_GIVE_UP.as_secs() + 15);
    // The registry bounds its own shutdown by one join deadline; the budget must cover it.
    assert!(crate::registry::RETIRE_JOIN.as_secs() <= REGISTRY_STOP.as_secs());
};

/// How long dropping the retention sweeper waits for its thread: the storage sweep stops
/// between two items, so only the item in hand is left to finish.
const SWEEPER_JOIN: Duration = Duration::from_secs(2);

/// Build the tokio runtime the server runs on: two worker threads (handlers are short; the point
/// is that one slow handler cannot stall the detection routes) plus the blocking pool that
/// `server::blocking` work runs on.
pub fn build_runtime() -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("building tokio runtime")
}

/// Run the server until `shutdown` is cancelled, on a runtime built for this call.
/// See [`run_server_on`].
pub fn run_server(
    config: Config,
    config_path: PathBuf,
    log: LogReloadHandle,
    shutdown: CancellationToken,
) -> Result<()> {
    let rt = build_runtime()?;
    let result = run_server_on(&rt, config, config_path, log, shutdown);
    rt.shutdown_timeout(RUNTIME_SHUTDOWN_GRACE);
    result
}

/// Run registry + HTTP server generations on `rt` until `shutdown` is cancelled (returns the
/// last server result, normally `Ok`). Returns an error when the first generation cannot start
/// (no models, OpenVINO init failure, port in use) and there is no previous config to restore.
pub fn run_server_on(
    rt: &tokio::runtime::Runtime,
    config: Config,
    config_path: PathBuf,
    log: LogReloadHandle,
    shutdown: CancellationToken,
) -> Result<()> {
    let provisioner = provisioner_for(&config_path);
    run_server_with(rt, config, config_path, log, shutdown, provisioner)
}

/// How long a retired generation's in-flight requests may take before its workers are stopped.
const DRAIN: Duration = Duration::from_secs(5);

/// How long a restart waits for the benchmark it cancelled (a compile cannot be interrupted).
const RESTART_BENCHMARK_WAIT: Duration = Duration::from_secs(30);

/// How long a new generation may load while the old one serves before it takes over anyway (the
/// time after which a compile counts as slow: a model that never finishes must not hold config
/// changes off the running service for ever).
const TAKEOVER_WAIT: Duration = Duration::from_secs(5 * 60);

/// How often the takeover looks at the new generation's models.
const TAKEOVER_POLL: Duration = Duration::from_millis(100);

/// True when the next generation can take over from one serving the `serving` models (by
/// normalized name): none of those is still loading (`loading`, same names). A model that
/// failed there takes over as failed, as it would have without the wait, and a model the old
/// generation does not serve has nothing to protect.
fn takeover_ready(serving: &[String], loading: &[String]) -> bool {
    !loading.iter().any(|m| serving.contains(m))
}

/// How long shutdown waits for the HTTP side to let go of the last generation's state after
/// the server task has returned. The server's accept loops wait for their connection tasks
/// (closing the ones still open after the grace), so normally nothing holds the state any more
/// and the wait ends at once; a request whose handler runs on the blocking pool keeps its own
/// copy until that closure returns, which the linger bounds.
const SHUTDOWN_LINGER: Duration = Duration::from_secs(1);

/// A restart: let `old` serve until `next` has loaded the models `old` serves, at most `limit`.
/// Returns early when `generation` is cancelled (a shutdown, or a runtime installed meanwhile:
/// the restart that follows waits again).
fn wait_for_takeover(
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
struct Generation {
    state: Arc<AppState>,
    registry: Arc<ModelRegistry>,
    workers: CancellationToken,
    watcher: Option<std::thread::JoinHandle<()>>,
    /// Reloads models that fail while serving ([`crate::supervisor`]).
    supervisor: Option<std::thread::JoinHandle<()>>,
    /// Applies config file edits made on disk ([`crate::config_store::spawn_disk_watch`]).
    disk_watch: Option<std::thread::JoinHandle<()>>,
}

impl Generation {
    /// Stop a generation that is no longer current: wait until its in-flight requests let go of
    /// its state (at most `drain`), then stop its workers, watcher and supervisor.
    fn retire(self, drain: Duration) {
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
struct Built {
    /// Cancelled by `POST /config/restart` or for an installed runtime
    /// ([`AppState::restart_for_runtime`]): the loop builds the next one.
    generation: CancellationToken,
    /// The ONNX Runtime flavor the process has loaded (fixed once an earlier generation loaded
    /// one; else this one's).
    loaded_ort: Option<crate::resources::catalog::Flavor>,
    /// Its state, registry, workers, watcher and supervisor. No disk watch yet: that starts once
    /// the store has adopted this generation's config.
    next: Generation,
}

/// The sessions' flusher ([`crate::accounts::Auth::spawn_flusher`]) of one run: cancelled and
/// joined on drop, which makes it write once more, forced (a graceful shutdown keeps every
/// session as it was). Without the thread (the OS refused one), the drop still flushes.
struct AuthFlusher {
    auth: Arc<crate::accounts::Auth>,
    stop: CancellationToken,
    join: Option<std::thread::JoinHandle<()>>,
}

impl AuthFlusher {
    fn spawn(auth: &Arc<crate::accounts::Auth>, shutdown: &CancellationToken) -> Self {
        let stop = shutdown.child_token();
        let join = auth
            .spawn_flusher(stop.clone())
            .map_err(|e| {
                warn!(
                    "could not start the sessions' flusher ({e}); sessions are saved at sign-in, \
                     sign-out and shutdown only"
                );
            })
            .ok();
        Self {
            auth: auth.clone(),
            stop,
            join,
        }
    }
}

impl Drop for AuthFlusher {
    fn drop(&mut self) {
        self.stop.cancel();
        match self.join.take() {
            Some(j) => {
                if j.join().is_err() {
                    warn!("sessions' flusher panicked");
                    self.auth.flush(crate::accounts::now(), true);
                }
            }
            None => self.auth.flush(crate::accounts::now(), true),
        }
    }
}

/// At process start: the one-time rotation of the API token after an upgrade from the retired
/// `allow_remote_admin` ([`crate::admin_token::rotate_once_after_remote_admin`]), and while no web
/// UI account exists, the setup code and where to use it (the code itself is never logged).
fn prepare_sign_in(config: &Config, config_path: &std::path::Path) {
    match crate::admin_token::rotate_once_after_remote_admin(config) {
        Ok(true) => warn!(
            "allow_remote_admin was on, so the API token travelled in a cookie over plain HTTP: it \
             was replaced by a new one, once. Scripts and Prometheus that use it must read the new \
             one with: {}",
            crate::admin_token::read_command(config_path).command
        ),
        Ok(false) => {}
        Err(e) => warn!(
            "the API token could not be rotated after the upgrade from allow_remote_admin \
             ({e:#}); rotate it by hand with `blue-onyx-prism admin-token --rotate`"
        ),
    }
    use crate::accounts::setup::{Ensured, ensure_code};
    let code = crate::cli::shown::shown_for(config_path, "setup-code");
    match ensure_code(&config.data_root()) {
        Ok(Ensured::Created(_) | Ensured::Existing(_)) => warn!(
            "no web UI accounts yet: open https://localhost:{}/setup (or this server's address from \
             another computer of the local network). It asks for the setup code, which this command \
             prints: `{}`. {}",
            config.https_port, code.command, code.note
        ),
        Ok(Ensured::AccountsExist) => {}
        Err(e) => warn!(
            "web UI sign-in is closed: {e:#}. Detection is not affected; fix the accounts file \
             (or restore it from a backup) and nobody needs to restart"
        ),
    }
}

/// The retention sweeper thread ([`crate::retention::spawn_sweeper`]) of one run: cancelled and
/// joined on drop, so a server that stops for any reason takes it along.
struct Sweeper {
    stop: CancellationToken,
    join: Option<std::thread::JoinHandle<()>>,
}

impl Sweeper {
    fn spawn(store: Arc<crate::config_store::ConfigStore>, shutdown: &CancellationToken) -> Self {
        let stop = shutdown.child_token();
        let join = crate::retention::spawn_sweeper(
            Arc::new(move || {
                let (_, c) = store.snapshot();
                crate::retention::SweeperConfig {
                    save_image_dir: c.save_image_path.as_deref().map(crate::resolve_path),
                    max_age_days: c.save_image_max_age_days,
                    max_mb: c.save_image_max_mb,
                    data_root: c.data_root(),
                    min_free_mb: crate::retention::MIN_FREE_MB,
                    dataset: Some(crate::collect::CollectSettings::for_config(&c)),
                    storage: Some(
                        crate::storage::Settings::for_config(&c).with_config_path(store.path()),
                    ),
                }
            }),
            stop.clone(),
        );
        Self {
            stop,
            join: Some(join),
        }
    }
}

impl Drop for Sweeper {
    fn drop(&mut self) {
        self.stop.cancel();
        if let Some(j) = self.join.take() {
            // Past the deadline the thread is left to finish its item (logged by join_within).
            let _ = crate::retention::join_within(j, Instant::now() + SWEEPER_JOIN, "retention");
        }
    }
}

/// What lives for the whole run (every generation shares it).
struct Process {
    log: LogReloadHandle,
    provisioner: Arc<Provisioner>,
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
    parts: server::ProcessParts,
}

impl Process {
    /// What the run shares, for `config` and the listener bound at `bound_port`: the config
    /// store, the benchmark runner, the sign-in state (accounts loaded from `config`'s data root,
    /// read here) and the metrics. `started` is the run's start.
    fn new(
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
    fn build_generation(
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
        let provision = Arc::new(self.provisioner.prepare(config, loaded_ort));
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
    fn stop_benchmark(&self) {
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
    fn reload_config(&self, current: &Config) -> Config {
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

/// The HTTP side of a run: the listener (until the server starts), the server task, the
/// swappable current state, and the generation being replaced.
struct Run<'r> {
    rt: &'r tokio::runtime::Runtime,
    /// Bound once; taken when the server starts (it survives generation restarts).
    listeners: Option<server::Listeners>,
    /// Stops the HTTP server: on `shutdown`, or when the loop gives up.
    server_stop: CancellationToken,
    server_task: Option<tokio::task::JoinHandle<Result<()>>>,
    shared: Option<server::Shared>,
    /// The generation being replaced (still current until the next one is swapped in), or, on
    /// the way out, the last one.
    old: Option<Generation>,
    /// A next generation the stop request came in while it loaded: it never served, and is
    /// retired beside `old` on the way out.
    abandoned: Option<Generation>,
}

impl Run<'_> {
    /// Make `state` current: swap it into the running server, or start the server with it.
    /// Errors only when the server has to start and the listener was already used (it is
    /// taken once, by the first generation).
    fn serve(&mut self, state: Arc<AppState>) -> Result<()> {
        match &self.shared {
            Some(sh) => {
                drop(sh.swap(state));
                info!("new generation is serving");
            }
            None => {
                let sh = server::Shared::new(state);
                let listeners = self
                    .listeners
                    .take()
                    .context("the HTTP listener was already used")?;
                server::begin_training(&sh);
                self.server_task = Some(self.rt.spawn(server::serve_on(
                    listeners,
                    sh.clone(),
                    self.server_stop.clone(),
                )));
                self.shared = Some(sh);
            }
        }
        Ok(())
    }

    /// The replaced generation: in-flight requests finish (up to `DRAIN`), then its workers
    /// stop.
    fn retire_old(&mut self) {
        if let Some(g) = self.old.take() {
            g.retire(DRAIN);
        }
    }

    /// Serve until a restart (None: `generation` was cancelled) or the server task ending
    /// (Some: its result; the task is gone afterwards).
    fn serve_until_event(&mut self, generation: &CancellationToken) -> Option<Result<()>> {
        let Some(task) = self.server_task.as_mut() else {
            return Some(Err(anyhow::anyhow!("the HTTP server is not running")));
        };
        let ended = self.rt.block_on(async {
            tokio::select! {
                biased;
                _ = generation.cancelled() => None,
                r = task => Some(r.unwrap_or_else(|e| Err(anyhow::anyhow!("HTTP server task: {e}")))),
            }
        });
        if ended.is_some() {
            // A finished `JoinHandle` must not be awaited again.
            self.server_task = None;
        }
        ended
    }

    /// Stop the run along `stop`'s timeline (started now unless the stop request started it):
    /// the HTTP server, then the last generation. Returns `result` (and a failure of the server
    /// task).
    fn finish(self, result: Result<()>, stop: &stop::Timeline) -> Result<()> {
        let Run {
            rt,
            server_stop,
            server_task,
            shared,
            old,
            abandoned,
            ..
        } = self;
        stop.begin();
        server_stop.cancel();
        let mut served = None;
        let report = stop.finish(
            |deadline| {
                served = server_task.map(|t| {
                    stop_server(rt, t, deadline.saturating_duration_since(Instant::now()))
                });
                // The server (and its router) is gone, its connections closed: this was the last
                // long-lived other holder of the state.
                drop(shared);
            },
            || {
                // Side by side: each registry bounds its own shutdown.
                std::thread::scope(|s| {
                    if let Some(a) = abandoned {
                        s.spawn(move || a.retire(Duration::ZERO));
                    }
                    if let Some(g) = old {
                        g.retire(SHUTDOWN_LINGER);
                    }
                });
            },
        );
        info!(
            took_ms = report.took.as_millis(),
            "stopped the server and the models"
        );
        result.and(served.unwrap_or(Ok(())))
    }
}

/// Wait for the stopped server task, at most `timeout` (CO-12: a slow client must not hold
/// the shutdown). The server closes its own connections within [`server::SERVER_STOP_BOUND`];
/// a task still running after `timeout` is aborted (what it still holds is dropped).
fn stop_server(
    rt: &tokio::runtime::Runtime,
    mut task: tokio::task::JoinHandle<Result<()>>,
    timeout: Duration,
) -> Result<()> {
    rt.block_on(async {
        match tokio::time::timeout(timeout, &mut task).await {
            Ok(r) => r.unwrap_or_else(|e| Err(anyhow::anyhow!("HTTP server task: {e}"))),
            Err(_) => {
                warn!(
                    "the HTTP server did not stop within {:.1} s; aborting it",
                    timeout.as_secs_f32()
                );
                task.abort();
                Ok(())
            }
        }
    })
}

/// [`run_server_on`] with a given [`Provisioner`] (tests inject catalog entries through it).
pub fn run_server_with(
    rt: &tokio::runtime::Runtime,
    config: Config,
    config_path: PathBuf,
    log: LogReloadHandle,
    shutdown: CancellationToken,
    provisioner: Provisioner,
) -> Result<()> {
    run_server_inner(rt, config, config_path, log, shutdown, provisioner, None)
}

/// [`run_server_on`] that calls `on_bound` with the port once the HTTP listener is bound (the
/// Windows service reports Running then, not before). A bind failure is a [`BindFailed`].
pub fn run_server_notifying(
    rt: &tokio::runtime::Runtime,
    config: Config,
    config_path: PathBuf,
    log: LogReloadHandle,
    shutdown: CancellationToken,
    on_bound: Box<dyn FnOnce(u16) + Send>,
) -> Result<()> {
    let provisioner = provisioner_for(&config_path);
    run_server_inner(
        rt,
        config,
        config_path,
        log,
        shutdown,
        provisioner,
        Some(on_bound),
    )
}

/// The downloads of the service that serves the config file at `config`.
fn provisioner_for(config: &Path) -> Provisioner {
    Provisioner::with_options(ProvisionOptions::for_config(config))
}

/// The HTTP listener could not be bound, so no generation started. Typed so the Windows service
/// tells it from other startup failures (`anyhow::Error::downcast_ref::<BindFailed>()`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindFailed {
    pub address: std::net::IpAddr,
    pub port: u16,
    /// What failed, what holds the port ([`crate::port_holder`]) and what to do.
    pub message: String,
}

impl std::fmt::Display for BindFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BindFailed {}

impl BindFailed {
    /// The failure to bind `address:port` (`error`), with the holder `holder` found for it.
    pub fn new(
        address: std::net::IpAddr,
        port: u16,
        error: &anyhow::Error,
        holder: Option<&crate::port_holder::Lookup>,
        config_path: &std::path::Path,
    ) -> Self {
        let held = holder
            .map(|h| format!("; {}", h.describe(port)))
            .unwrap_or_default();
        Self {
            address,
            port,
            message: format!(
                "{error:#}{held}. Stop the program that holds the port, or set another `port` in \
                 {} and start again",
                config_path.display()
            ),
        }
    }
}

/// How long the Windows service keeps retrying a port it cannot bind before it stops with an
/// error, so the service's failure actions (restart, alert) apply instead of a service that
/// reports Running with no HTTP server.
pub const BIND_GIVE_UP: Duration = Duration::from_secs(60);

/// The service's count of bind failures in a row: [`BindRetry::failed`] says when to give up
/// (binds failing for [`BIND_GIVE_UP`] with no success between). Other failures (a config
/// that cannot be read, a model registry that does not start) neither count nor reset it.
#[derive(Debug, Clone)]
pub struct BindRetry {
    first_failure: Option<Instant>,
    limit: Duration,
}

impl BindRetry {
    pub fn new(limit: Duration) -> Self {
        Self {
            first_failure: None,
            limit,
        }
    }

    /// A bind failed at `now`: true once binds have failed for at least the limit.
    pub fn failed(&mut self, now: Instant) -> bool {
        let first = *self.first_failure.get_or_insert(now);
        now.saturating_duration_since(first) >= self.limit
    }

    /// The listener is bound: the next failure starts a new count.
    pub fn bound(&mut self) {
        self.first_failure = None;
    }

    /// How long binds have been failing at `now` (zero when the last one succeeded).
    pub fn failing_for(&self, now: Instant) -> Duration {
        self.first_failure
            .map_or(Duration::ZERO, |f| now.saturating_duration_since(f))
    }
}

/// Bind the HTTP listener, once per process (it survives generation restarts; a port change in
/// the config applies when the process restarts), then report it bound: `on_bound`, systemd's
/// `READY=1`, and the watchdog. A bind failure is a [`BindFailed`] naming what holds the port;
/// nothing is reported then.
///
/// HTTPS starts with the server (`serve_on`) and never holds HTTP up: a port it cannot bind, or a
/// certificate that does not load, is logged and retried in the background.
fn start_listener(
    rt: &tokio::runtime::Runtime,
    config: &Config,
    config_path: &std::path::Path,
    on_bound: Option<Box<dyn FnOnce(u16) + Send>>,
    shutdown: &CancellationToken,
) -> Result<server::Listeners> {
    let listeners = match rt.block_on(server::bind(config.bind_address, config.port)) {
        Ok(l) => l.with_https(server::HttpsPlan::of(config)),
        Err(e) => {
            let holder = (config.port != 0).then(|| crate::port_holder::lookup(config.port));
            return Err(BindFailed::new(
                config.bind_address,
                config.port,
                &e,
                holder.as_ref(),
                config_path,
            )
            .into());
        }
    };
    if let Some(f) = on_bound {
        f(listeners.port());
    }
    // systemd `Type=notify`: the listener is up (models compile in the background; `/v1/status`
    // reports readiness). The watchdog pings while the listener accepts connections, so a hung
    // process is restarted but a model that compiles for minutes is not.
    crate::sdnotify::notify("READY=1");
    let port = listeners.port();
    let ip = watchdog_ip(config.bind_address);
    crate::sdnotify::spawn_watchdog(
        move || {
            std::net::TcpStream::connect_timeout(
                &std::net::SocketAddr::new(ip, port),
                Duration::from_secs(5),
            )
            .is_ok()
        },
        shutdown.clone(),
    );
    Ok(listeners)
}

/// The address the watchdog connects to for a listener bound to `bind`: the loopback address of
/// the same family for an unspecified (all-interfaces) one, else `bind` itself.
fn watchdog_ip(bind: std::net::IpAddr) -> std::net::IpAddr {
    match bind {
        std::net::IpAddr::V4(a) if a.is_unspecified() => std::net::IpAddr::from([127, 0, 0, 1]),
        std::net::IpAddr::V6(a) if a.is_unspecified() => {
            std::net::IpAddr::from(std::net::Ipv6Addr::LOCALHOST)
        }
        other => other,
    }
}

fn run_server_inner(
    rt: &tokio::runtime::Runtime,
    mut config: Config,
    config_path: PathBuf,
    log: LogReloadHandle,
    shutdown: CancellationToken,
    provisioner: Provisioner,
    on_bound: Option<Box<dyn FnOnce(u16) + Send>>,
) -> Result<()> {
    // The first read of the network adapters can take seconds (netdev's SendARP on Windows):
    // started now, waited for only when the router's state is made.
    server::start_network();
    let provisioner = Arc::new(provisioner);
    ensure_models(&config, &config_path)?;
    let started = Instant::now();
    // Children an earlier, dead process left (`.children.json`): ended before anything here
    // trusts a job's lock or busy marker, in particular before the retention sweeper below
    // starts its storage sweep.
    stop::remember_data_root(&config.data_root());
    stop::sweep_orphans_once(&config.data_root());
    let listeners = start_listener(rt, &config, &config_path, on_bound, &shutdown)?;
    let process = Process::new(
        &config,
        config_path,
        log,
        provisioner,
        started,
        listeners.port(),
    );
    // A benchmark the machine died in names its last device at start, not at the next page view.
    process
        .parts
        .benchmark
        .claim_breadcrumb(&config.data_root());
    // The one stop timeline of this run: started by the stop request itself, wherever the loop
    // below is then, and finished by `Run::finish`.
    let timeline = stop::Timeline::new(Arc::new(stop::ProcessTargets {
        provisioner: process.provisioner.clone(),
        benchmark: process.parts.benchmark.clone(),
        auth: process.parts.auth.clone(),
    }));
    stop::arm(rt, &timeline, &shutdown);
    // Disk retention (saved images, free-space warning): one sweeper per process, reading the
    // current settings on every tick; stopped and joined when this function returns.
    let _sweeper = Sweeper::spawn(process.parts.config.clone(), &shutdown);
    // Sessions' lazy writes, and a forced one when this function returns (after `run` below
    // stopped the server, since locals drop in reverse order).
    let _auth_flush = AuthFlusher::spawn(&process.parts.auth, &shutdown);
    prepare_sign_in(&config, &process.parts.config_path);
    let mut run = Run {
        rt,
        listeners: Some(listeners),
        server_stop: shutdown.child_token(),
        server_task: None,
        shared: None,
        old: None,
        abandoned: None,
    };
    // Config to fall back to when a restart with the edited config fails to start.
    let mut previous: Option<Config> = None;
    // ONNX Runtime flavor loaded by an earlier generation (fixed for the process).
    let mut loaded_ort: Option<crate::resources::catalog::Flavor> = None;
    let mut adopt: Option<Restarted> = None;
    // The store revision `config` was read at: a config saved while the next generation is being
    // built is newer, and wins over `config` (see `ConfigStore::adopt`).
    let mut based_on = process.parts.config.revision();
    let mut first = true;
    // Why the generation that is being built was asked for: a runtime was installed.
    let mut for_runtime = false;
    loop {
        if !first {
            process
                .parts
                .metrics
                .restarts
                .fetch_add(1, Ordering::Relaxed);
        }
        // One generation = one registry + one `AppState`, served through `shared`.
        // `POST /config/restart` (or an installed runtime) cancels the generation token; the
        // next generation is built while the old one keeps answering, then swapped in, and the
        // old workers stop once its requests have drained. Cancelling `shutdown` stops all.
        let serving = run.old.as_ref().map(|g| Arc::downgrade(&g.registry));
        // Every restart sets the config to go back to, and a failure takes it: a later generation
        // without one restores, and the server that serves must not end. The first one ends the
        // process when a runtime is there but does not load, and who started it tries again: the
        // cause may pass (a file that is locked, memory that is short while the machine starts).
        // Where the server runs without a runtime, a new config without one is no step back.
        let runs_one = |g: &Generation| g.registry.loaded_runtimes() != LoadedRuntimes::default();
        let no_runtime = match &previous {
            Some(_) if run.old.as_ref().is_some_and(runs_one) => NoRuntime::Fails,
            None if !first => NoRuntime::GoesOn,
            _ => NoRuntime::GoesOnIfNoneIsThere,
        };
        let built =
            match process.build_generation(&config, &shutdown, serving, loaded_ort, no_runtime) {
                Ok(b) => b,
                Err(e) => match previous.take() {
                    Some(prev) => {
                        // The previous generation (if any) stays current meanwhile.
                        let why = if for_runtime {
                            "to load an installed runtime"
                        } else {
                            "with the new config"
                        };
                        error!("restart {why} failed: {e:#}; restoring the previous config");
                        let failed = std::mem::replace(&mut config, prev);
                        // Nobody asked a restart for a runtime to change the config, so the saved one
                        // stays: the apply below brings what it can to the generation.
                        adopt = (!for_runtime).then(|| Restarted::Restored(Box::new(failed)));
                        continue;
                    }
                    None => return run.finish(Err(e), &timeline),
                },
            };
        let Built {
            generation,
            loaded_ort: now_loaded,
            next: mut current,
        } = built;
        loaded_ort = now_loaded;
        if no_runtime == NoRuntime::GoesOn
            && current.registry.loaded_runtimes() == LoadedRuntimes::default()
        {
            // No runtime for the previous config either: the new one was not to blame, and stays.
            adopt = None;
        }
        // The store's generation (and adopted config) changes together with the swap, so pages
        // waiting for the restart see the new generation's models.
        let restarted = !first;
        if restarted {
            // The old generation serves meanwhile and takes every save: what lands during the
            // wait reaches this one through the apply below, a disabled model included.
            if let Some(old) = &run.old {
                wait_for_takeover(&old.registry, &current.registry, &generation, TAKEOVER_WAIT);
            }
            if shutdown.is_cancelled() {
                // The stop came while this generation loaded: it never serves.
                run.abandoned = Some(current);
                let r = run.finish(Ok(()), &timeline);
                info!("bye");
                return r;
            }
            // One started during the wait runs on the generation that is leaving.
            process.stop_benchmark();
        }
        // Applies the config file when it is edited on disk, with no page open. Not before the
        // store has adopted this generation's config: a sync would apply the old one to it.
        current.disk_watch = {
            let weak = Arc::downgrade(&current.state);
            crate::config_store::spawn_disk_watch(
                crate::config_store::DISK_POLL,
                generation.clone(),
                move || {
                    weak.upgrade()
                        .map(|state| server::sync_config(&state))
                        .is_some()
                },
            )
        };
        if restarted {
            process
                .parts
                .config
                .adopt(adopt.map(|how| (config.clone(), how)), based_on);
            // A config saved while this generation was built went to the previous one: apply it
            // here too before serving, so a model switched off meanwhile never answers again.
            server::apply_config(&current.state);
        }
        first = false;
        adopt = None;
        if let Err(e) = run.serve(current.state.clone()) {
            run.retire_old();
            run.old = Some(current);
            return run.finish(Err(e), &timeline);
        }
        run.retire_old();
        if restarted {
            // Saves that reached the previous generation while it drained (after the apply
            // above): the previous generation is gone now, so this is the last one to catch.
            server::apply_config(&current.state);
        }

        // Serve until a restart, a shutdown, or the server failing.
        let server_ended = run.serve_until_event(&generation);
        // Set before the cancel that ended the wait.
        for_runtime = current.state.runtime_restart.load(Ordering::SeqCst);
        // From here on `current` is the generation to retire (by the next one, or on the way
        // out).
        run.old = Some(current);
        if let Some(r) = server_ended {
            if shutdown.is_cancelled() {
                let r = run.finish(r, &timeline);
                info!("bye");
                return r;
            }
            // The listener is gone: nothing left to serve on.
            let r = r.and(Err(anyhow::anyhow!("HTTP server stopped unexpectedly")));
            return run.finish(r, &timeline);
        }
        // A stop: the timeline cancelled the benchmark at t0 and waits for it later, after the
        // HTTP stop (never the restart's long wait first).
        if shutdown.is_cancelled() {
            let r = run.finish(Ok(()), &timeline);
            info!("bye");
            return r;
        }
        process.stop_benchmark();

        if let Some(leaving) = &run.old {
            let (revision, live, running) = saved_and_running(&leaving.state);
            based_on = revision;
            config = if for_runtime {
                info!("restarting the registry to load an installed runtime");
                live
            } else {
                adopt = Some(Restarted::Reloaded);
                process.reload_config(&live)
            };
            let mut fallback = crate::config_merge::restart_fallback(&running, &config);
            // It has to start: without any model it would not, and the process would end.
            fallback.seed_default_model();
            previous = Some(fallback);
        }
    }
}

/// The live config with its revision, and the one `state` runs: to build the next generation from,
/// and to go back to. Never the config the generation started with: that one lacks every change
/// applied since (a model disabled with Save would be served again), and once the store has it, the
/// next save writes it over the file.
///
/// Read between two saves, so what a save applied is in both. Not so for the two writers that save
/// without applying (the log level, an exported model added to the config): until the disk watch
/// applies it (about 2 s), the first config has a change that the second lacks. An edit of the file
/// is normally in neither: whatever reads it applies it right after.
fn saved_and_running(state: &AppState) -> (u64, Config, Arc<Config>) {
    let _one = state.apply_lock.lock_recover();
    let (revision, live) = state.config.snapshot();
    (revision, live, state.running())
}

/// A cancellation token a thread can wait on together with a crossbeam channel
/// ([`Self::recv`]): the token's cancel wakes the waiting thread through a waker that sends on a
/// channel of its own, so the wait needs no runtime and no timeout to notice the cancel (a
/// parent token's cancel counts too).
struct CancelSignal {
    cancelled: std::pin::Pin<Box<tokio_util::sync::WaitForCancellationFutureOwned>>,
    waker: std::task::Waker,
    woke: crossbeam_channel::Receiver<()>,
}

/// The waker of a [`CancelSignal`]: one pending wake is enough (a full channel already holds
/// one).
struct SendOnWake(crossbeam_channel::Sender<()>);

impl std::task::Wake for SendOnWake {
    fn wake(self: Arc<Self>) {
        let _ = self.0.try_send(());
    }

    fn wake_by_ref(self: &Arc<Self>) {
        let _ = self.0.try_send(());
    }
}

impl CancelSignal {
    fn new(token: CancellationToken) -> Self {
        let (tx, woke) = crossbeam_channel::bounded(1);
        Self {
            cancelled: Box::pin(token.cancelled_owned()),
            waker: std::task::Waker::from(Arc::new(SendOnWake(tx))),
            woke,
        }
    }

    /// True once the token is cancelled; otherwise the next cancel wakes [`Self::recv`].
    fn is_cancelled(&mut self) -> bool {
        let mut cx = std::task::Context::from_waker(&self.waker);
        self.cancelled.as_mut().poll(&mut cx).is_ready()
    }

    /// The next message of `rx`; None once the token is cancelled or `rx` is disconnected.
    fn recv<T>(&mut self, rx: &crossbeam_channel::Receiver<T>) -> Option<T> {
        loop {
            if self.is_cancelled() {
                return None;
            }
            crossbeam_channel::select! {
                recv(rx) -> msg => return msg.ok(),
                // The waker fired: look at the token again.
                recv(self.woke) -> _ => {}
            }
        }
    }
}

/// Watch the run's downloads during one generation and log every outcome. When a model file
/// is installed, the models of this generation that failed for want of it reload on their own
/// (per-model reload, [`server::reload_models`]); models waiting for it load by themselves.
/// When a runtime that this generation can use is installed, the generation restarts
/// ([`AppState::restart_for_runtime`]): runtime libraries are loaded once per generation, when
/// its `Runtimes` is built. The plan of the latest per-model reload (if any) supersedes
/// `provision`. A large runtime that the plan only offers and a person fetched counts too, once all
/// that its model needs is there ([`Provision::restart_for`]).
///
/// It runs in every generation, also in one that needs nothing: a device change or a Download
/// button can start the first download at any time. It acts on `events` only (subscribed to
/// before `provision` was made), never on what it finds installed: one download, one restart at
/// most. A runtime that got installed before any model needed it is noted (`AppState::landed`) for
/// the config change that needs it ([`crate::resources::provision::runtime_to_load`]).
///
/// None when the thread could not be started (warned): then a finished download restarts nothing; a
/// restart by hand or a config change that needs the runtime loads it.
fn spawn_watcher(
    events: Subscription,
    provision: Arc<Provision>,
    state: std::sync::Weak<AppState>,
    generation: CancellationToken,
) -> Option<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name("resources".into())
        .spawn(move || {
            // Blocks on the next event or the generation's cancel: no wake-up in between.
            let mut stop = CancelSignal::new(generation.clone());
            loop {
                let Some(ev) = stop.recv(&events) else {
                    return;
                };
                let text = crate::resources::provision::describe_event(&ev);
                let crate::resources::manager::Event::Installed { id, target, .. } = ev else {
                    warn!("{text}");
                    continue;
                };
                info!("{text}");
                // The installed copy is in use, so no generation of this process could load the new
                // one: the next would need it again, hear at once that it is there, and restart too.
                let here = Platform::current();
                let known = catalog::find(id, here.os, here.arch);
                if known.is_some_and(|r| waits_for_next_start(r, &target)) {
                    info!(
                        resource = id,
                        "the old copy is still in place; {} to use the new one",
                        crate::resources::manager::next_start()
                    );
                    continue;
                }
                let Some(state) = state.upgrade() else {
                    return;
                };
                let registry = &state.registry;
                // A config change that queued this download may not have recorded its plan yet.
                let Some(applying) = wait_for_apply(&state, &generation) else {
                    return;
                };
                let plan = registry
                    .latest_provision()
                    .unwrap_or_else(|| provision.clone());
                // Before the next config change, which may be the one that needs it.
                state.landed.lock_recover().insert(id);
                drop(applying);
                let r = &plan.resolution;
                let listed = r.needs.iter().chain(&r.optional).map(|n| n.resource);
                let Some(res) = listed
                    .chain(known.filter(|r| r.kind.is_runtime()))
                    .find(|r| r.id == id)
                else {
                    continue;
                };
                if res.kind.is_model() {
                    // Failed models that wanted this file (e.g. fetched by hand with
                    // `auto_download` off): reload just them.
                    let failed: Vec<String> = registry
                        .workers()
                        .iter()
                        .filter(|w| matches!(w.state.get(), crate::startup::ModelState::Failed(_)))
                        .filter(|w| plan.blocks(&w.name).iter().any(|b| b.resource.id == id))
                        .map(|w| w.name.clone())
                        .collect();
                    if !failed.is_empty() {
                        info!(resource = id, models = ?failed, "model file installed; reloading");
                        server::reload_models(&state, &failed);
                    }
                    continue;
                }
                // Models not served on their planned device yet: waiting, failed, or loaded on
                // an interim device while their runtime downloaded.
                let not_ready: Vec<String> = registry
                    .workers()
                    .iter()
                    .filter(|w| !w.state.is_ready() || plan.is_blocked_on_runtime(&w.name))
                    .map(|w| w.name.clone())
                    .collect();
                let running = state.running();
                let root = running.data_root();
                let installed = crate::resources::resolve::detect_installed(&running, &root, None);
                let loaded = state.resources.as_ref().map(|ctx| ctx.loaded());
                let loaded = loaded.unwrap_or_default();
                match plan.restart_for(res, &not_ready, loaded, |id| installed.has(id)) {
                    Ok(()) => {
                        info!(
                            resource = id,
                            "runtime installed; the server restarts to load it"
                        );
                        state.restart_for_runtime();
                        return;
                    }
                    Err(why) => info!(resource = id, "not loaded now: {why}"),
                }
            }
        })
        .map_err(|e| warn!("could not spawn the resource watcher: {e}"))
        .ok()
}

/// `apply_lock` of `state`, or None as soon as `generation` is cancelled: whoever retires the
/// generation joins the watcher, and must not wait for a config change as well. Almost never
/// held; a change that holds it is done within seconds.
fn wait_for_apply<'a>(
    state: &'a AppState,
    generation: &CancellationToken,
) -> Option<std::sync::MutexGuard<'a, ()>> {
    loop {
        if generation.is_cancelled() {
            return None;
        }
        if let Some(held) = state.apply_lock.try_lock_recover() {
            return Some(held);
        }
        crate::sync::nap(Duration::from_millis(20), generation);
    }
}

#[cfg(test)]
mod runtime_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use std::sync::atomic::AtomicBool;

    /// The watchdog reaches an all-interfaces listener over loopback of the same family, and a
    /// listener bound to one address at that address.
    #[test]
    fn watchdog_connects_to_loopback_for_an_unspecified_bind() {
        use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
        let v4 = |s: &str| s.parse::<IpAddr>().unwrap();
        assert_eq!(
            watchdog_ip(IpAddr::V4(Ipv4Addr::UNSPECIFIED)),
            IpAddr::V4(Ipv4Addr::LOCALHOST)
        );
        assert_eq!(
            watchdog_ip(IpAddr::V6(Ipv6Addr::UNSPECIFIED)),
            IpAddr::V6(Ipv6Addr::LOCALHOST)
        );
        assert_eq!(watchdog_ip(v4("192.168.1.20")), v4("192.168.1.20"));
        assert_eq!(watchdog_ip(v4("fe80::1")), v4("fe80::1"));
        assert_eq!(watchdog_ip(v4("127.0.0.1")), v4("127.0.0.1"));
    }

    #[test]
    fn takeover_waits_only_for_models_the_old_generation_serves() {
        let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(takeover_ready(&names(&["a", "b"]), &[]));
        assert!(!takeover_ready(&names(&["a", "b"]), &names(&["b"])));
        // New in this generation, or failed in the old one: nothing is served to protect.
        assert!(takeover_ready(&names(&["a"]), &names(&["b"])));
        assert!(takeover_ready(&[], &names(&["a"])));
    }

    /// *Restart server* builds a new generation, which leaves what only a process restart applies
    /// as it was: each such setting ([`crate::config_merge::PROCESS_GLOBALS`]) stays pending. The
    /// folder of a runtime does so only once the process is tied to it.
    #[test]
    fn a_server_restart_keeps_what_only_a_process_restart_applies() {
        use crate::config_merge::{PROCESS_GLOBALS, flatten_all, pending_when};
        let dir = crate::test_dirs::TempDir::new("runner-in-force");
        let start = Config {
            download_dir: Some(dir.to_path_buf()),
            ..Config::default()
        };
        let process = || {
            Process::new(
                &start,
                dir.join("config.json"),
                LogReloadHandle::detached(crate::config::LogLevel::Info),
                Arc::new(Provisioner::new()),
                Instant::now(),
                start.port,
            )
        };
        let edited = Config {
            port: start.port + 100,
            bind_address: std::net::Ipv4Addr::LOCALHOST.into(),
            https_port: start.https_port + 100,
            tls_cert_path: Some("cert.pem".into()),
            tls_key_path: Some("key.pem".into()),
            log_path: Some("logs-elsewhere".into()),
            log_format: crate::config::LogFormat::Json,
            openvino_dir: Some("openvino-elsewhere".into()),
            onnxruntime_dir: Some("onnxruntime-elsewhere".into()),
            ..start.clone()
        };
        let (was, now) = (flatten_all(&start), flatten_all(&edited));
        for k in PROCESS_GLOBALS {
            assert_ne!(was.get(*k), now.get(*k), "change {k} above");
        }
        // The keys whose old value still runs once `edited` was taken over by a restart.
        let kept = |running: &Config| {
            let p = pending_when(running, &edited, |_| true);
            assert!(p.global.is_empty() && p.models.is_empty(), "{p:?}");
            let runs = flatten_all(running);
            let kept: Vec<&str> = PROCESS_GLOBALS
                .iter()
                .copied()
                .filter(|k| runs.get(*k) == was.get(*k))
                .collect();
            assert_eq!(p.process.len(), kept.len(), "{p:?}");
            kept
        };
        let folders = ["openvino_dir", "onnxruntime_dir"];

        // Tied to both folders from the start: nothing of it is applied, at every restart.
        let p = process();
        assert_eq!(p.in_force(&start, true, true).log_path, None);
        for _ in 0..2 {
            assert_eq!(kept(&p.in_force(&edited, true, true)), PROCESS_GLOBALS);
        }
        // Also in a generation that uses neither runtime.
        assert_eq!(kept(&p.in_force(&edited, false, false)), PROCESS_GLOBALS);

        // Tied to none so far: the restart looks in the new folders.
        let p = process();
        p.in_force(&start, false, false);
        let mut others = PROCESS_GLOBALS.to_vec();
        others.retain(|k| !folders.contains(k));
        assert_eq!(kept(&p.in_force(&edited, false, false)), others);
        assert_eq!(kept(&p.in_force(&edited, true, true)), others);
        // And from then on those are the ones that stay.
        let back = p.in_force(&start, true, true);
        assert_eq!(back.openvino_dir, edited.openvino_dir);
        assert_eq!(back.onnxruntime_dir, edited.onnxruntime_dir);
    }

    /// A library that was loaded stays for the life of the process, also when no OpenVINO core
    /// came of it (too old, say): a changed `openvino_dir` then waits for a process restart.
    #[test]
    fn a_library_without_a_core_keeps_its_folder() {
        if !crate::test_dirs::in_own_process(
            "runner::tests::a_library_without_a_core_keeps_its_folder",
        ) {
            return;
        }
        let dir = crate::test_dirs::TempDir::new("runner-openvino-kept");
        let start = Config {
            download_dir: Some(dir.to_path_buf()),
            auto_download: false,
            openvino_dir: Some("openvino-first".into()),
            ..Config::default()
        };
        let process = Process::new(
            &start,
            dir.join("config.json"),
            LogReloadHandle::detached(crate::config::LogLevel::Info),
            Arc::new(Provisioner::new()),
            Instant::now(),
            start.port,
        );
        let registry = Arc::new(registry_of(&[]));
        let runs = |config: &Config| {
            let provision = Arc::new(process.provisioner.prepare(config, None));
            let token = CancellationToken::new();
            let state = process.state_for(config, &registry, &provision, &token, &token, None);
            state.running().openvino_dir.clone()
        };
        let edited = Config {
            openvino_dir: Some("openvino-elsewhere".into()),
            ..start.clone()
        };
        let waits = || crate::config_merge::pending(&start, &edited);
        assert!(waits().process.is_empty() && waits().server_restart_helps());
        crate::test_dirs::hold_a_library();
        assert_eq!(runs(&start), start.openvino_dir);
        assert_eq!(runs(&edited), start.openvino_dir);
        assert_eq!(waits().process.len(), 1);
        assert!(!waits().server_restart_helps());
    }

    fn registry_of(models: &[(&str, crate::startup::ModelState)]) -> ModelRegistry {
        let metrics = Metrics::new("0");
        let workers = models
            .iter()
            .map(|(n, state)| {
                let h = crate::worker::WorkerHandle::failed(*n, "test", metrics.model(n));
                h.state.set(state.clone());
                h
            })
            .collect();
        ModelRegistry::from_handles(workers, Some(0), Default::default())
    }

    #[test]
    fn takeover_waits_for_the_models_then_gives_up_at_its_limit() {
        use crate::startup::ModelState::{Initializing, Ready};
        let long = Duration::from_secs(600);
        let old = registry_of(&[("a", Ready)]);
        let new = registry_of(&[("a", Initializing)]);
        let token = CancellationToken::new();

        // Bounded: a model that never loads does not hold the swap.
        wait_for_takeover(&old, &new, &token, Duration::from_millis(50));

        // Ends once the model loaded.
        let (new_a, token2) = (new.by_name("a").unwrap(), token.clone());
        std::thread::scope(|s| {
            let waiting = s.spawn(|| wait_for_takeover(&old, &new, &token2, long));
            std::thread::sleep(TAKEOVER_POLL);
            assert!(!waiting.is_finished());
            new_a.state.set(Ready);
            waiting.join().unwrap();
        });

        // Ends on a cancel (a shutdown).
        new_a.state.set(Initializing);
        std::thread::scope(|s| {
            let waiting = s.spawn(|| wait_for_takeover(&old, &new, &token, long));
            token.cancel();
            waiting.join().unwrap();
        });
        // Nothing serves in the old generation: no wait at all.
        let dead = registry_of(&[("a", crate::startup::ModelState::Failed("x".into()))]);
        wait_for_takeover(&dead, &new, &CancellationToken::new(), long);
    }

    /// A port in use fails the start with a typed [`BindFailed`] that names the address and
    /// what holds the port (this test process, where the OS tools can see it), and `on_bound`
    /// is not called.
    #[test]
    fn a_port_in_use_is_a_typed_bind_failure() {
        let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = taken.local_addr().unwrap().port();
        let config = Config {
            bind_address: [127, 0, 0, 1].into(),
            port,
            models: vec![ModelConfig {
                name: Some("m".into()),
                path: "models/m.onnx".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let rt = build_runtime().unwrap();
        let called = Arc::new(AtomicBool::new(false));
        let flag = called.clone();
        let err = run_server_notifying(
            &rt,
            config,
            PathBuf::from("/x/cfg.json"),
            crate::cli::LogReloadHandle::detached(crate::config::LogLevel::Info),
            CancellationToken::new(),
            Box::new(move |_| flag.store(true, Ordering::SeqCst)),
        )
        .unwrap_err();
        assert!(!called.load(Ordering::SeqCst));
        let bind = err
            .downcast_ref::<BindFailed>()
            .expect("typed bind failure");
        assert_eq!((bind.address, bind.port), ([127, 0, 0, 1].into(), port));
        let msg = format!("{err:#}");
        assert!(msg.contains(&format!("binding 127.0.0.1:{port}")), "{msg}");
        assert!(msg.contains(&format!("port {port}")), "{msg}");
        assert!(msg.contains("set another `port` in /x/cfg.json"), "{msg}");
        if msg.contains("is held by") {
            assert!(
                msg.contains(&format!("PID {}", std::process::id())),
                "{msg}"
            );
        }
        rt.shutdown_timeout(RUNTIME_SHUTDOWN_GRACE);
    }

    #[test]
    fn bind_retry_gives_up_after_its_limit_and_resets_on_a_bind() {
        let t0 = Instant::now();
        let s = |n| t0 + Duration::from_secs(n);
        let mut r = BindRetry::new(BIND_GIVE_UP);
        assert_eq!(r.failing_for(t0), Duration::ZERO);
        assert!(!r.failed(s(0)));
        assert!(!r.failed(s(30)));
        assert!(!r.failed(s(59)));
        assert_eq!(r.failing_for(s(59)), Duration::from_secs(59));
        assert!(r.failed(s(60)));
        // A successful bind (e.g. a restart in between) starts a new count.
        r.bound();
        assert!(!r.failed(s(100)));
        assert!(!r.failed(s(159)));
        assert!(r.failed(s(160)));
    }

    #[test]
    fn stop_server_is_bounded() {
        let rt = build_runtime().unwrap();
        // A server task stuck on a slow client.
        let stuck = rt.spawn(async {
            std::future::pending::<()>().await;
            Ok(())
        });
        let t = Instant::now();
        assert!(stop_server(&rt, stuck, Duration::from_millis(100)).is_ok());
        assert!(t.elapsed() < Duration::from_secs(5));
        // A task that ends in time reports its result.
        let done = rt.spawn(async { Err(anyhow::anyhow!("bind failed")) });
        let err = stop_server(&rt, done, Duration::from_secs(5)).unwrap_err();
        assert!(err.to_string().contains("bind failed"));
        rt.shutdown_timeout(RUNTIME_SHUTDOWN_GRACE);
    }

    /// The resources watcher's wait: an event arrives as soon as it is sent; a cancel (of the
    /// token or a parent) ends a wait with no event within a second, with the channel still
    /// open; a disconnected channel ends it too.
    #[test]
    fn cancel_signal_wakes_a_channel_wait() {
        let (tx, rx) = crossbeam_channel::unbounded::<u32>();
        let parent = CancellationToken::new();
        let mut stop = CancelSignal::new(parent.child_token());
        tx.send(7).unwrap();
        assert_eq!(stop.recv(&rx), Some(7));

        let h = std::thread::spawn(move || {
            let got = stop.recv(&rx);
            (got, rx)
        });
        std::thread::sleep(Duration::from_millis(50));
        assert!(!h.is_finished(), "returned with no event and no cancel");
        let t = Instant::now();
        parent.cancel();
        while !h.is_finished() {
            assert!(
                t.elapsed() < Duration::from_secs(1),
                "the cancel did not wake the wait"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        let (got, _rx) = h.join().unwrap();
        assert_eq!(got, None);
        drop(tx);

        let (tx, rx) = crossbeam_channel::unbounded::<u32>();
        drop(tx);
        assert_eq!(CancelSignal::new(CancellationToken::new()).recv(&rx), None);
    }
}
