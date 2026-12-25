//! The server run loop shared by the CLI binary and the Windows service.
//!
//! One *generation* is one [`ModelRegistry`](crate::registry::ModelRegistry) plus its [`AppState`].
//! `POST /config/restart` cancels the generation token: the loop reloads the config file and starts
//! the next generation. If the new config fails to start, the previous one is restored. That one
//! starts also when no runtime loads, and the first generation of a process when there is none at
//! all: the pages stay up and say why no model runs. Cancelling the `shutdown` token
//! (Ctrl-C/SIGTERM in the CLI, Stop in the service) ends the loop.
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
//! # Parts
//!
//! This file has the loop itself (`run_server_inner`), its entry points, the current HTTP side
//! (`Run`) and the stop's constants. Beside it:
//!
//! - [`generation`]: what the run shares, building one generation, the takeover and retiring the old one;
//! - [`listener`]: binding the port, the typed bind failure and its retry count, stopping the server;
//! - [`watcher`]: the thread that hears of finished downloads, one in every generation;
//! - [`background`]: the retention sweeper, the sessions' flusher and the sign-in's step at start;
//! - [`stop`]: the stop timeline and the forced exits.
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
use crate::registry::{LoadedRuntimes, NoRuntime};
use crate::resources::provision::{ProvisionOptions, Provisioner};
use crate::server::{self, AppState};
use crate::sync::LockExt;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};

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

mod background;
mod generation;
mod listener;
mod stop;
mod watcher;
use background::{AuthFlusher, Sweeper, prepare_sign_in};
use generation::{Built, DRAIN, Generation, Process, TAKEOVER_WAIT, wait_for_takeover};
pub use listener::{BIND_GIVE_UP, BindFailed, BindRetry};
use listener::{start_listener, stop_server};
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

/// The config a run starts with.
#[derive(Debug, Clone)]
pub struct StartConfig {
    pub config: Config,
    /// The one-off flags of the command line ([`crate::cli::Cli::one_off_flags`]), on in `config` too:
    /// they stay on through every restart of the server and every edit of the file, until the process
    /// ends or a page switches them off.
    pub typed: [bool; 2],
}

/// Nothing was typed: the service, and library callers.
impl From<Config> for StartConfig {
    fn from(config: Config) -> Self {
        Self {
            config,
            typed: [false; 2],
        }
    }
}

/// What belongs to the OS process, whatever run it is in: made once, beside the log. The Windows
/// service hands a copy to every run of its loop, so what only a new process applies stays pending
/// there too.
#[derive(Debug, Clone)]
pub struct OsProcess {
    log: LogReloadHandle,
    /// `openvino_dir` and `onnxruntime_dir` of the config from which on the process is tied to
    /// that folder (empty: not yet), so they stay ([`Process::in_force`]).
    openvino_dir: Arc<OnceLock<Option<PathBuf>>>,
    onnxruntime_dir: Arc<OnceLock<Option<PathBuf>>>,
}

impl From<LogReloadHandle> for OsProcess {
    fn from(log: LogReloadHandle) -> Self {
        Self {
            log,
            openvino_dir: Arc::default(),
            onnxruntime_dir: Arc::default(),
        }
    }
}

impl OsProcess {
    /// Where the process is tied to a runtime's folder by now and none is noted, note the one of
    /// `config` (None: no config was read, so the default folder).
    pub fn note_folders(&self, config: Option<&Config>) {
        let openvino_fixed = crate::backend::libs::openvino_folder_fixed();
        let ort_held = crate::backend::held_onnxruntime().is_some();
        self.note(config, openvino_fixed, ort_held);
    }

    fn note(&self, config: Option<&Config>, openvino_fixed: bool, ort_held: bool) {
        if openvino_fixed {
            self.openvino_dir
                .get_or_init(|| config.and_then(|c| c.openvino_dir.clone()));
        }
        if ort_held {
            self.onnxruntime_dir
                .get_or_init(|| config.and_then(|c| c.onnxruntime_dir.clone()));
        }
    }
}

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

/// Run registry + HTTP server generations on `rt` until `shutdown` is cancelled (returns the
/// last server result, normally `Ok`). Returns an error when the first generation cannot start
/// (no models, OpenVINO init failure, port in use) and there is no previous config to restore.
pub fn run_server_on(
    rt: &tokio::runtime::Runtime,
    config: impl Into<StartConfig>,
    config_path: PathBuf,
    os: impl Into<OsProcess>,
    shutdown: CancellationToken,
) -> Result<()> {
    let provisioner = provisioner_for(&config_path);
    run_server_with(rt, config, config_path, os, shutdown, provisioner)
}

/// How long shutdown waits for the HTTP side to let go of the last generation's state after
/// the server task has returned. The server's accept loops wait for their connection tasks
/// (closing the ones still open after the grace), so normally nothing holds the state any more
/// and the wait ends at once; a request whose handler runs on the blocking pool keeps its own
/// copy until that closure returns, which the linger bounds.
const SHUTDOWN_LINGER: Duration = Duration::from_secs(1);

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

/// [`run_server_on`] with a given [`Provisioner`] (tests inject catalog entries through it).
pub fn run_server_with(
    rt: &tokio::runtime::Runtime,
    config: impl Into<StartConfig>,
    config_path: PathBuf,
    os: impl Into<OsProcess>,
    shutdown: CancellationToken,
    provisioner: Provisioner,
) -> Result<()> {
    let (start, os) = (config.into(), os.into());
    run_server_inner(rt, start, config_path, os, shutdown, provisioner, None)
}

/// [`run_server_on`] that calls `on_bound` with the port once the HTTP listener is bound (the
/// Windows service reports Running then, not before). A bind failure is a [`BindFailed`].
pub fn run_server_notifying(
    rt: &tokio::runtime::Runtime,
    config: Config,
    config_path: PathBuf,
    os: impl Into<OsProcess>,
    shutdown: CancellationToken,
    on_bound: Box<dyn FnOnce(u16) + Send>,
) -> Result<()> {
    let provisioner = provisioner_for(&config_path);
    run_server_inner(
        rt,
        config.into(),
        config_path,
        os.into(),
        shutdown,
        provisioner,
        Some(on_bound),
    )
}

/// The downloads of the service that serves the config file at `config`.
fn provisioner_for(config: &Path) -> Provisioner {
    Provisioner::with_options(ProvisionOptions::for_config(config))
}

fn run_server_inner(
    rt: &tokio::runtime::Runtime,
    start: StartConfig,
    config_path: PathBuf,
    os: OsProcess,
    shutdown: CancellationToken,
    provisioner: Provisioner,
    on_bound: Option<Box<dyn FnOnce(u16) + Send>>,
) -> Result<()> {
    // The first read of the network adapters can take seconds (netdev's SendARP on Windows):
    // started now, waited for only when the router's state is made.
    server::start_network();
    let StartConfig { mut config, typed } = start;
    // A later run of the service goes on with the log of the one before. Before anything can fail:
    // a level set to look into a failing start counts.
    crate::clock::change(config.timezone);
    if let Err(e) = os.log.set_level(config.log_level) {
        warn!("{e:#}");
    }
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
        typed,
        config_path,
        os,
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
                        adopt = (!for_runtime).then(|| {
                            // Said now: a page that asks while the previous config loads makes the
                            // server read the file.
                            if failed != config {
                                process.parts.config.restart_failed(Some(&failed));
                            }
                            Restarted::Restored(Box::new(failed))
                        });
                        continue;
                    }
                    None => {
                        // A library it loaded stays, also in the run the service starts next.
                        process.os.note_folders(Some(&config));
                        return run.finish(Err(e), &timeline);
                    }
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
            if adopt.take().is_some() {
                process.parts.config.restart_failed(None);
            }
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
        if restarted {
            process
                .parts
                .config
                .adopt(adopt.map(|how| (config.clone(), how)), based_on);
            // A config saved while this generation was built went to the previous one: apply it
            // here too before serving, so a model switched off meanwhile never answers again. The
            // log level and the time zone of the adopted config apply here as well.
            server::apply_config(&current.state);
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
                live.clone()
            } else {
                adopt = Some(Restarted::Reloaded);
                process.reload_config(&live)
            };
            let mut fallback = crate::config_merge::restart_fallback(&running, &live, &config);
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
/// applies it (about 2 s), the first config has a change that the second lacks
/// ([`crate::config_merge::restart_fallback`] takes every setting that needs no restart from the
/// first). An edit of the file is normally in neither: whatever reads it applies it right after.
fn saved_and_running(state: &AppState) -> (u64, Config, Arc<Config>) {
    let _one = state.apply_lock.lock_recover();
    let (revision, live) = state.config.snapshot();
    (revision, live, state.running())
}

#[cfg(test)]
mod runtime_tests;
