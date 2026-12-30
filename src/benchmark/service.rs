//! The server's benchmark runner: one run at a time on a background `std::thread`, with
//! progress, ETA, partial results and cancellation, polled by the web UI through
//! `GET /v1/benchmark`.
//!
//! A run: resolve the datasets (downloading missing built-in sets first when
//! `benchmark.auto_download_datasets` is on), compute pseudo ground truth for datasets without
//! ground truth (reference model on a CPU device, or on one of the chosen devices when the run
//! limits them), then sweep every model over the chosen devices (none chosen: each model on the
//! device it runs on), and merge the results into `benchmark.json`.
//!
//! Before each device starts the run writes a [`breadcrumb`]; a file left from a run that never
//! ended is logged at the next start and shown once on the Benchmark page.
//!
//! Each run has an id ([`BenchmarkService::start_run`] / [`BenchmarkService::start_job_run`]): a
//! caller that waits on its own run (a training run's benchmark stage) reads and cancels it by id
//! ([`BenchmarkService::status_of`], [`BenchmarkService::cancel_run`]), so a run the Benchmark page
//! starts right after it is neither read nor stopped.
//!
//! The run uses the registry's shared [`Runtimes`] when there is one (same OpenVINO `Core`,
//! same ONNX Runtime library: a process can load only one ONNX Runtime flavor), compiling under
//! its lock like the workers do and running inference on the benchmark thread. Without shared
//! runtimes (registries built from handles, in tests) it initializes its own.
//!
//! The service lives for the whole process (across registry generations); the runner cancels a
//! running benchmark when a generation stops, and at the process's stop calls
//! [`BenchmarkService::stop_for_exit`]: a run that ends within the stop's time leaves no
//! breadcrumb; one still busy (a compile cannot be interrupted) keeps it, marked as stopped by the
//! service ([`breadcrumb::Trail::mark_stopped`]).
//!
//! Its parts:
//! - `request`: what to benchmark ([`RunRequest`]), from the config's defaults and the page's form;
//! - `run`: the run itself ([`run`]) from its datasets to the save of each model;
//! - `download`: the wait for the built-in sets a run downloads first;
//! - [`breadcrumb`]: the note of what a run was about to use.
//!
//! This file has the runner ([`BenchmarkService`]): its state, start, cancel and stop, what a run
//! needs from the server ([`RunContext`]) and what it reports through its [`RunHandle`].
//!
//! [`run`]: run()

use super::{ModelResult, is_cancelled};
use crate::backend::Runtimes;
use crate::config::Config;
use crate::sync::LockExt;
use anyhow::Result;
use serde::Serialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

pub mod breadcrumb;
mod download;
mod request;
mod run;

pub use request::{
    MAX_IMAGES_PER_RUN, MAX_REPEAT, MAX_WARMUP, RunRequest, parse_accuracy_weight, parse_devices,
};
pub(crate) use run::{cap_images, run_runtimes};
pub use run::{default_models, run};

/// Said wherever a run is about to use more than one GPU. What docs/training/train.md "Install, register and benchmark" records, and no
/// more: no cause was ever found.
pub const SEVERAL_GPUS_WARNING: &str = "A benchmark across several GPUs has hung a machine: a \
     GTX 1070 Ti + UHD 630 box froze within seconds of a sweep of its devices, twice, and the \
     cause was never found. Run one GPU at a time unless a hard reset of this machine is \
     acceptable.";

/// State of the latest run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum RunState {
    Idle,
    Running,
    Done,
    Cancelled,
    Failed,
}

/// Live progress of a run.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProgressView {
    /// `download`, `pseudo-gt` or `benchmark`.
    pub stage: String,
    pub model: String,
    /// 1-based.
    pub model_index: usize,
    pub model_count: usize,
    pub device: String,
    /// `loading`, `warmup`, `timing`.
    pub phase: String,
    /// Iterations done / total in this phase.
    pub done: usize,
    pub total: usize,
    /// Image being processed.
    pub image: String,
    /// Device runs finished in the whole request (all models).
    pub runs_done: usize,
    pub runs_total: usize,
    /// Overall progress, 0..100.
    pub percent: f64,
    /// Estimated seconds left.
    pub eta_secs: Option<f64>,
    /// Free text ("downloading coco-cctv 42%").
    pub text: String,
    /// The process priority of the device running ("below normal priority (CPU device)");
    /// empty when not set (`benchmark.low_priority`, CPU devices only).
    pub priority: String,
}

/// Snapshot for `GET /v1/benchmark`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    pub state: RunState,
    pub running: bool,
    pub request: Option<RunRequest>,
    pub progress: Option<ProgressView>,
    /// Results of this run so far (finished models plus the one in progress).
    pub models: Vec<ModelResult>,
    pub message: Option<String>,
    pub error: Option<String>,
    /// Problems that did not stop the run (datasets skipped, pseudo ground truth failed).
    pub warnings: Vec<String>,
    pub started_at: Option<String>,
    pub finished_at: Option<String>,
}

/// A run in progress, briefly ([`BenchmarkService::running`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Running {
    /// The request's models; empty = the enabled models.
    pub models: Vec<String>,
    /// None until the run reports.
    pub progress: Option<ProgressView>,
    /// When the run started.
    pub started: Option<Instant>,
}

/// Why a start did not start a run.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StartError {
    /// A run is in progress (a route answers 409).
    #[error("a benchmark is already running")]
    Busy,
    /// The run's thread could not be created (the system is out of threads or memory); the
    /// run is recorded Failed and finished with this reason (QA-047; a route answers 500).
    #[error(
        "could not start the benchmark thread ({0}); the system may be short of memory or \
         threads: close other programs and start the benchmark again"
    )]
    Spawn(String),
}

#[derive(Debug)]
struct Inner {
    state: RunState,
    request: Option<RunRequest>,
    progress: Option<ProgressView>,
    done: Vec<ModelResult>,
    current: Option<ModelResult>,
    message: Option<String>,
    error: Option<String>,
    warnings: Vec<String>,
    started_at: Option<String>,
    /// `started_at` on the monotonic clock, for an elapsed time.
    started: Option<Instant>,
    finished_at: Option<String>,
    /// Bumped per run, so a finished thread of an old run cannot overwrite a newer one.
    run_id: u64,
    /// The breadcrumb of a run that never ended, until the page shows it.
    interrupted: Option<breadcrumb::Left>,
}

/// The process-wide benchmark runner.
#[derive(Debug)]
pub struct BenchmarkService {
    inner: Mutex<Inner>,
    cancel: AtomicBool,
    /// The running run's breadcrumb ([`RunHandle::trail`]), for [`Self::stop_for_exit`]; weak, so
    /// it goes with the run.
    trail: Mutex<std::sync::Weak<breadcrumb::Trail>>,
}

fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

impl BenchmarkService {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(Inner {
                state: RunState::Idle,
                request: None,
                progress: None,
                done: Vec::new(),
                current: None,
                message: None,
                error: None,
                warnings: Vec::new(),
                started_at: None,
                started: None,
                finished_at: None,
                run_id: 0,
                interrupted: None,
            }),
            cancel: AtomicBool::new(false),
            trail: Mutex::new(std::sync::Weak::new()),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock_recover()
    }

    pub fn status(&self) -> Status {
        Self::status_in(&self.lock())
    }

    /// [`Self::status`] of the run [`Self::start_job_run`] / [`Self::start_run`] answered `id`
    /// for, while it is the latest one (running or ended); None once another run started (its
    /// results are then in `benchmark.json`, not here). A caller that waits on its own run
    /// (training's benchmark stage) never reads a later run's results this way.
    pub fn status_of(&self, id: u64) -> Option<Status> {
        let g = self.lock();
        (g.run_id == id).then(|| Self::status_in(&g))
    }

    /// Whether the run `id` is the one in progress (cheap: no results cloned).
    pub fn is_run_running(&self, id: u64) -> bool {
        let g = self.lock();
        g.run_id == id && g.state == RunState::Running
    }

    /// [`Self::cancel`] of the run `id` only: a later run (started from the Benchmark page right
    /// after it ended) is never stopped by it. Returns whether `id` was running.
    pub fn cancel_run(&self, id: u64) -> bool {
        // Under the state lock, as `cancel`.
        let g = self.lock();
        let running = g.run_id == id && g.state == RunState::Running;
        if running {
            self.cancel.store(true, Ordering::SeqCst);
        }
        running
    }

    fn status_in(g: &Inner) -> Status {
        let mut models = g.done.clone();
        models.extend(g.current.clone());
        Status {
            state: g.state,
            running: g.state == RunState::Running,
            request: g.request.clone(),
            progress: g.progress.clone(),
            models,
            message: g.message.clone(),
            error: g.error.clone(),
            warnings: g.warnings.clone(),
            started_at: g.started_at.clone(),
            finished_at: g.finished_at.clone(),
        }
    }

    pub fn is_running(&self) -> bool {
        self.lock().state == RunState::Running
    }

    /// The running run's models, progress and start, without its results ([`Self::status`]
    /// clones them): what the Jobs tab of the Train area lists, every few seconds. None when no
    /// run is in progress.
    pub fn running(&self) -> Option<Running> {
        let g = self.lock();
        (g.state == RunState::Running).then(|| Running {
            models: g
                .request
                .as_ref()
                .map(|r| r.models.clone())
                .unwrap_or_default(),
            progress: g.progress.clone(),
            started: g.started,
        })
    }

    /// Ask a running benchmark to stop (it stops at the next iteration, device or dataset
    /// download check; a model compile in progress is not interruptible, so a cancel issued
    /// during it takes effect when that compile ends). Returns whether one was running.
    pub fn cancel(&self) -> bool {
        // Under the state lock, so a cancel can not land between `start_job`'s reset of the
        // flag and its state change (BM-05): either it sees no run, or the run sees it.
        let g = self.lock();
        let running = g.state == RunState::Running;
        if running {
            self.cancel.store(true, Ordering::SeqCst);
        }
        running
    }

    /// Start `job` on a new thread unless a run is in progress ([`StartError::Busy`]). `job`
    /// returns the final message (an error ending in [`super::Cancelled`] marks the run
    /// cancelled). A thread that cannot be created is [`StartError::Spawn`], with the run
    /// recorded Failed and finished.
    pub fn start_job<F>(self: &Arc<Self>, request: RunRequest, job: F) -> Result<(), StartError>
    where
        F: FnOnce(&RunHandle) -> Result<String> + Send + 'static,
    {
        self.start_job_run(request, job).map(|_| ())
    }

    /// [`Self::start_job`] answering the run's id, for [`Self::status_of`],
    /// [`Self::is_run_running`] and [`Self::cancel_run`].
    pub fn start_job_run<F>(
        self: &Arc<Self>,
        request: RunRequest,
        job: F,
    ) -> Result<u64, StartError>
    where
        F: FnOnce(&RunHandle) -> Result<String> + Send + 'static,
    {
        let run_id = {
            let mut g = self.lock();
            if g.state == RunState::Running {
                return Err(StartError::Busy);
            }
            // Reset before the state says Running, inside the lock `cancel` takes (BM-05).
            self.cancel.store(false, Ordering::SeqCst);
            g.run_id += 1;
            g.state = RunState::Running;
            g.request = Some(request);
            g.progress = None;
            g.done.clear();
            g.current = None;
            g.message = None;
            g.error = None;
            g.warnings.clear();
            g.started_at = Some(now());
            g.started = Some(Instant::now());
            g.finished_at = None;
            g.run_id
        };
        let me = self.clone();
        let spawned = std::thread::Builder::new()
            .name("benchmark".into())
            .spawn(move || {
                let handle = RunHandle {
                    svc: me.clone(),
                    run_id,
                };
                // The process priority is switched per device inside the job (`ServiceRun`'s
                // `DevicePriority`, restored when it drops, also on a panic).
                let outcome =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(&handle)));
                // The run's frames, result trees and caches are freed: give the heap back (RA-087).
                crate::backend::memory::trim_soon("benchmark run");
                let mut g = me.lock();
                if g.run_id != run_id {
                    return;
                }
                g.finished_at = Some(now());
                g.progress = None;
                match outcome {
                    Ok(Ok(msg)) => {
                        tracing::info!("benchmark finished: {msg}");
                        g.state = RunState::Done;
                        g.message = Some(msg);
                    }
                    Ok(Err(e)) if is_cancelled(&e) => {
                        let text = format!("{e:#}");
                        if says_more_than_cancelled(&text) {
                            tracing::warn!("{text}");
                        } else {
                            tracing::info!("{text}");
                        }
                        g.state = RunState::Cancelled;
                        g.message = Some(text);
                    }
                    Ok(Err(e)) => {
                        tracing::warn!("benchmark failed: {e:#}");
                        g.state = RunState::Failed;
                        g.error = Some(format!("{e:#}"));
                    }
                    Err(_) => {
                        tracing::error!("benchmark thread panicked");
                        g.state = RunState::Failed;
                        g.error = Some("the benchmark thread panicked (see the log)".into());
                    }
                }
            });
        if let Err(e) = spawned {
            // QA-047: the run never started: recorded Failed and finished, and the caller is told.
            let e = StartError::Spawn(e.to_string());
            tracing::error!("{e}");
            let mut g = self.lock();
            if g.run_id == run_id {
                g.state = RunState::Failed;
                g.error = Some(e.to_string());
                g.finished_at = Some(now());
                g.progress = None;
            }
            return Err(e);
        }
        Ok(run_id)
    }

    /// Look for a breadcrumb left by a run that never ended ([`breadcrumb`]) and log it at warn,
    /// once; [`Self::take_interrupted`] shows it. For the service's start, and repeated before a
    /// new run can overwrite the file. A run of this process is alive, so its file is not looked
    /// at, and one of another process holds the file's lock.
    pub fn claim_breadcrumb(&self, data_root: &std::path::Path) {
        if self.is_running() {
            return;
        }
        let Some(left) = breadcrumb::left_behind(data_root) else {
            return;
        };
        let mut g = self.lock();
        if g.interrupted.as_ref() != Some(&left) {
            tracing::warn!("{}", left.message());
            g.interrupted = Some(left);
        }
    }

    /// The note of a run that never ended, the one time it is asked for: the file goes with it.
    pub fn take_interrupted(&self, data_root: &std::path::Path) -> Option<String> {
        self.claim_breadcrumb(data_root);
        let left = self.lock().interrupted.take()?;
        if !self.is_running() {
            breadcrumb::clear(data_root);
        }
        Some(left.message())
    }

    /// Start a real benchmark of `request` (see [`run`]).
    pub fn start(self: &Arc<Self>, ctx: RunContext, request: RunRequest) -> Result<(), StartError> {
        self.start_run(ctx, request).map(|_| ())
    }

    /// [`Self::start`] answering the run's id ([`Self::start_job_run`]).
    pub fn start_run(
        self: &Arc<Self>,
        ctx: RunContext,
        request: RunRequest,
    ) -> Result<u64, StartError> {
        self.claim_breadcrumb(&ctx.config.data_root());
        let req = request.clone();
        self.start_job_run(request, move |h| run(&ctx, &req, h))
    }

    /// The process is stopping: cancel a running benchmark and wait for it until `deadline`.
    /// True when no run is left. A run still busy then (a compile cannot be interrupted; a device
    /// may hang) is left behind with a warning, and its breadcrumb records the stop
    /// ([`breadcrumb::Trail::mark_stopped`]) so the next start says the service stopped while that
    /// device was busy, never that nothing happened. One that ends in time removes its breadcrumb
    /// as usual.
    pub fn stop_for_exit(&self, deadline: Instant) -> bool {
        if !self.cancel() {
            return true;
        }
        let started = Instant::now();
        if self.wait_idle(deadline.saturating_duration_since(started)) {
            tracing::info!("benchmark cancelled by the stop");
            return true;
        }
        let waited = started.elapsed().as_secs();
        let trail = self.trail.lock_recover().upgrade();
        match trail.as_deref().and_then(breadcrumb::Trail::mark_stopped) {
            Some((device, model, busy)) => tracing::warn!(
                "benchmark thread abandoned on {device} ({model}) after waiting {waited} s for it \
                 to stop: still compiling or hung ({busy} s on that step); its breadcrumb is kept \
                 and says so at the next start"
            ),
            None => tracing::warn!(
                "benchmark thread abandoned after waiting {waited} s for it to stop (it was not \
                 on a device)"
            ),
        }
        false
    }

    /// Wait until no run is in progress (tests, shutdown). Returns false on timeout.
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        while self.is_running() {
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        true
    }
}

/// Whether the message of a cancelled run holds more than the cancel itself, such as a finished
/// model that was not saved.
pub(crate) fn says_more_than_cancelled(message: &str) -> bool {
    message != super::Cancelled.to_string()
}

/// The running job's view of the service.
pub struct RunHandle {
    svc: Arc<BenchmarkService>,
    run_id: u64,
}

impl std::fmt::Debug for RunHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunHandle")
            .field("run_id", &self.run_id)
            .finish_non_exhaustive()
    }
}

impl RunHandle {
    pub fn cancel_flag(&self) -> &AtomicBool {
        &self.svc.cancel
    }

    pub fn is_cancelled(&self) -> bool {
        self.svc.cancel.load(Ordering::Relaxed)
    }

    /// This run's breadcrumb under `data_root`, known to [`BenchmarkService::stop_for_exit`]
    /// while the run holds it.
    pub(crate) fn trail(&self, data_root: &std::path::Path) -> Arc<breadcrumb::Trail> {
        let trail = Arc::new(breadcrumb::Trail::new(data_root));
        *self.svc.trail.lock_recover() = Arc::downgrade(&trail);
        trail
    }

    fn with<R>(&self, f: impl FnOnce(&mut Inner) -> R) -> Option<R> {
        let mut g = self.svc.lock();
        (g.run_id == self.run_id).then(|| f(&mut g))
    }

    pub fn set_progress(&self, p: ProgressView) {
        self.with(|g| g.progress = Some(p));
    }

    /// The model in progress (partial device list).
    pub fn set_current(&self, m: ModelResult) {
        self.with(|g| g.current = Some(m));
    }

    pub fn warn(&self, w: String) {
        tracing::warn!("benchmark: {w}");
        self.with(|g| g.warnings.push(w));
    }

    /// A finished model.
    pub fn push_done(&self, m: ModelResult) {
        self.with(|g| {
            g.current = None;
            g.done.push(m);
        });
    }
}

/// Everything a run needs from the server.
pub struct RunContext {
    /// The in-memory config (models, thresholds, cache dir, data root).
    pub config: Config,
    /// Where results are merged and saved (`results_path(config_path)`).
    pub results_path: PathBuf,
    /// The registry's runtimes; None = initialize dedicated ones.
    pub runtimes: Option<Arc<Mutex<Runtimes>>>,
    /// Normalized model name -> device spec the model is loaded on now.
    pub loaded: HashMap<String, String>,
    /// Download manager access (auto-download of built-in datasets).
    pub resources: Option<crate::resources::status::ResourcesCtx>,
    /// The serving registry's hardware profile: models compile with their worker's tuning
    /// (B4). None = this machine's profile under the config's `hardware_profile`.
    pub profile: Option<crate::profile::Profile>,
    /// The service's metrics: the live detection requests answered during each device's timed
    /// phase are recorded ([`super::RunResult::live_requests`]). None outside a server.
    pub metrics: Option<Arc<crate::metrics::Metrics>>,
}

impl std::fmt::Debug for RunContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunContext")
            .field("results_path", &self.results_path)
            .field("runtimes", &self.runtimes.is_some())
            .field("loaded", &self.loaded)
            .field("resources", &self.resources.is_some())
            .field("profile", &self.profile.is_some())
            .field("metrics", &self.metrics.is_some())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests;
