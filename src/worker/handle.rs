//! A worker seen from outside: starting its thread ([`spawn_worker_after`]) and the
//! [`WorkerHandle`] the registry and the HTTP layer hold: its queue, state and device, the lazy
//! load, the live settings, and waiting for the thread to end. Also the texts for a model that is
//! loading or failed, and the warning about an object filter that names no class of the model.

use super::run::WorkerCtx;
use super::{LiveSettings, LoadGate, MAX_AUTO_QUEUE, MAX_QUEUE_SIZE, WorkItem, WorkerConfig};
use crate::backend::plan::Better;
use crate::backend::{DeviceInfo, DeviceSpec, Runtimes};
use crate::config::ThresholdSource;
use crate::metrics::{ModelGauges, ModelMetrics, ModelStateLabel};
use crate::startup::{ModelState, StateHandle};
use crate::sync::{LockExt, RwLockExt};
use arc_swap::ArcSwap;
use crossbeam_channel::Sender;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use tracing::{error, warn};

/// HTTP-side handle to a worker thread.
#[derive(Debug)]
pub struct WorkerHandle {
    pub name: String,
    pub sender: Sender<WorkItem>,
    pub state: StateHandle,
    pub metrics: Arc<ModelMetrics>,
    pub device: Arc<RwLock<Option<DeviceInfo>>>,
    pub join: Option<JoinHandle<()>>,
    /// Model compiles on first request (state stays `Initializing` until then).
    pub lazy: bool,
    /// The device spec the registry resolved for this model (`force_cpu` and `auto` applied
    /// as configured; None for handles that never got that far).
    pub planned: Option<DeviceSpec>,
    /// Display label of the device the model is headed for (the first runnable load candidate,
    /// e.g. "ONNX Runtime CoreML"); set by the registry. Shown as `"<label> (loading)"` until the
    /// model has loaded.
    pub planned_label: Option<String>,
    pub(super) soft_capacity: Arc<AtomicUsize>,
    gate: LoadGate,
    load_started: Arc<AtomicBool>,
    live: Arc<ArcSwap<LiveSettings>>,
    /// Set while an inference is stuck (see [`stuck_message`]); the thread may never return.
    stuck: Arc<AtomicBool>,
    /// The model's class names (empty while unknown: a model waiting for its download), so a
    /// live object filter can be checked against them.
    classes: Vec<String>,
    /// A better device than the one the model loaded on, worth another try (set by the worker
    /// when it loads, see [`Better`]).
    better: Arc<Mutex<Option<Better>>>,
    /// This worker is an automatic reload ([`crate::supervisor`]): its failure to load means the
    /// model is still down, unlike the failed load of a config change.
    recovery: bool,
    /// See [`WorkerConfig::recovering_from`].
    recovering_from: Option<String>,
}

/// The labels of `filter` that name no class of `classes` (case-insensitive); empty when
/// `classes` is unknown. A filter made only of such labels answers "0 objects" to every
/// request, so the caller warns about them.
pub fn unknown_filter_labels(filter: &[String], classes: &[String]) -> Vec<String> {
    if classes.is_empty() {
        return Vec::new();
    }
    filter
        .iter()
        .filter(|f| !classes.iter().any(|c| c.eq_ignore_ascii_case(f)))
        .cloned()
        .collect()
}

/// Warn when `filter` holds labels that are not among `classes` (see
/// [`unknown_filter_labels`]).
pub(crate) fn warn_unknown_filter(name: &str, filter: &[String], classes: &[String]) {
    let unknown = unknown_filter_labels(filter, classes);
    if unknown.is_empty() {
        return;
    }
    if unknown.len() == filter.len() {
        warn!(
            model = %name,
            labels = ?unknown,
            classes = ?classes,
            "object_filter names no class of this model: every request will answer 0 objects; \
             fix the labels (the model's class names are listed) or clear the filter"
        );
    } else {
        warn!(
            model = %name,
            labels = ?unknown,
            "object_filter has labels that are not classes of this model; they never match"
        );
    }
}

impl WorkerHandle {
    /// A handle for a model that could not even be set up (missing file, bad classes file).
    /// It is `Failed` from the start and has no thread.
    pub fn failed(
        name: impl Into<String>,
        msg: impl Into<String>,
        metrics: Arc<ModelMetrics>,
    ) -> Self {
        let (sender, _rx) = crossbeam_channel::bounded(1);
        let state = StateHandle::new();
        state.set(ModelState::Failed(msg.into()));
        let gate = LoadGate::new();
        gate.open();
        Self {
            name: name.into(),
            sender,
            state,
            metrics,
            device: Arc::new(RwLock::new(None)),
            join: None,
            lazy: false,
            planned: None,
            planned_label: None,
            soft_capacity: Arc::new(AtomicUsize::new(0)),
            gate,
            load_started: Arc::new(AtomicBool::new(true)),
            live: LiveSettings::default().shared(),
            stuck: Arc::new(AtomicBool::new(false)),
            classes: Vec::new(),
            better: Arc::default(),
            recovery: false,
            recovering_from: None,
        }
    }

    /// A handle with no thread that stands in for a model whose worker just left: `Initializing`
    /// with `detail`, so requests get the usual immediate answer.
    pub fn placeholder(
        name: impl Into<String>,
        detail: impl Into<String>,
        metrics: Arc<ModelMetrics>,
    ) -> Self {
        let h = Self::failed(name, "", metrics);
        h.state.set_initializing(detail);
        h
    }

    /// The canonical device of the loaded model (None before it has loaded).
    pub fn loaded_device(&self) -> Option<String> {
        self.device.read_recover().as_ref().map(|d| d.spec.clone())
    }

    /// The device a reload of this model after a fault should be compared with: the one it
    /// runs on, else the one an earlier reload was recovering.
    pub fn device_before_fault(&self) -> Option<String> {
        self.loaded_device()
            .or_else(|| self.recovering_from.clone())
    }

    /// See [`Better`]: a candidate worth another try.
    pub fn better(&self) -> Option<Better> {
        self.better.lock_recover().clone()
    }

    /// [`Self::better`] as a load records it.
    #[cfg(test)]
    pub(crate) fn set_better(&self, better: Better) {
        *self.better.lock_recover() = Some(better);
    }

    /// Stop trying the better device (a later try failed for a reason that will not pass).
    pub fn clear_better(&self) {
        *self.better.lock_recover() = None;
    }

    /// True for a worker started by an automatic reload ([`crate::supervisor`]).
    pub fn is_recovery(&self) -> bool {
        self.recovery
    }

    /// Record how this worker came about: an automatic reload or not, and the device the model
    /// ran on before the fault it is reloaded after.
    pub fn set_history(&mut self, recovery: bool, recovering_from: Option<String>) {
        self.recovery = recovery;
        self.recovering_from = recovering_from;
    }

    /// True while the model's inference is stuck (the state is `Failed` with
    /// `stuck_message`): its thread may be blocked in the runtime for good, so it must not be
    /// joined.
    pub fn is_stuck(&self) -> bool {
        self.stuck.load(Ordering::Acquire)
    }

    /// The flag behind [`Self::is_stuck`], for code that outlives the handle.
    pub fn stuck_flag(&self) -> Arc<AtomicBool> {
        self.stuck.clone()
    }

    /// How long a request may wait in the queue plus processing (`request_timeout_secs`, live);
    /// the server waits this plus a short grace for the worker's reply.
    pub fn request_timeout(&self) -> Duration {
        self.live.load().request_timeout
    }

    /// The live settings in effect now (see [`LiveSettings`]).
    pub fn live(&self) -> Arc<LiveSettings> {
        self.live.load_full()
    }

    /// The threshold this model runs with now and where it comes from: the profile for the
    /// device it loaded on (`DeviceInfo.spec`, so `auto` and a fallback count as the device
    /// that actually loaded), else the fallback (also before the model has loaded).
    pub fn effective_threshold(&self) -> (f32, ThresholdSource) {
        let live = self.live.load();
        let spec = self.device.read_recover().as_ref().map(|d| d.spec.clone());
        match spec {
            Some(spec) => live.threshold_for(&spec),
            None => (live.confidence_threshold, live.fallback_source.clone()),
        }
    }

    /// Swap in new live settings; requests that arrive from now on use them. True when they
    /// differ from the previous ones.
    pub fn set_live(&self, settings: LiveSettings) -> bool {
        let new = Arc::new(settings);
        let old = self.live.swap(new.clone());
        if old.object_filter != new.object_filter {
            warn_unknown_filter(&self.name, &new.object_filter, &self.classes);
        }
        *old != *new
    }

    /// Ask a lazy model that has not started compiling to compile now. Only the first call
    /// sends [`WorkItem::Load`] (compare-and-swap on `load_started`); returns true when this call
    /// sent it. Never blocks: when the message cannot be queued the flag is reset so a later
    /// request tries again.
    pub fn trigger_load(&self) -> bool {
        if !self.lazy
            || self
                .load_started
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return false;
        }
        match self.sender.try_send(WorkItem::Load) {
            Ok(()) => true,
            Err(e) => {
                warn!(model = %self.name, "could not start the lazy load: {e}");
                if matches!(e, crossbeam_channel::TrySendError::Full(_)) {
                    self.load_started.store(false, Ordering::Release);
                }
                false
            }
        }
    }

    /// True when the queue holds at least the (soft) capacity computed after warm-up.
    pub fn is_full(&self) -> bool {
        self.sender.is_full() || self.sender.len() >= self.soft_capacity.load(Ordering::Relaxed)
    }

    /// Effective queue depth limit.
    pub fn queue_capacity(&self) -> usize {
        self.soft_capacity.load(Ordering::Relaxed)
    }

    /// Opens once this worker has finished its startup work (loaded, failed, or deferred as lazy).
    pub fn load_gate(&self) -> LoadGate {
        self.gate.clone()
    }

    /// True for a lazy model that has not started compiling (the server triggers its load with
    /// [`Self::trigger_load`] on the first request).
    pub fn accepts_while_initializing(&self) -> bool {
        self.lazy && !self.load_started.load(Ordering::Acquire)
    }

    /// Lifecycle state for metrics: a lazy model that has not started compiling is `Lazy`.
    pub fn state_label(&self) -> ModelStateLabel {
        match self.state.get() {
            ModelState::Ready => ModelStateLabel::Ready,
            ModelState::Failed(_) => ModelStateLabel::Failed,
            ModelState::Initializing if self.accepts_while_initializing() => ModelStateLabel::Lazy,
            ModelState::Initializing => ModelStateLabel::Initializing,
        }
    }

    /// Snapshot of the live per-model values exported to Prometheus.
    pub fn gauges(&self) -> ModelGauges {
        ModelGauges {
            name: self.name.clone(),
            device: self.metrics.device(),
            provider: self.metrics.execution_provider(),
            state: self.state_label(),
            queue_length: self.sender.len(),
            queue_capacity: self.queue_capacity(),
        }
    }

    /// Execution provider string of the loaded model; before that, where it is headed:
    /// `"<planned label> (loading)"` ("not loaded" for a model that failed before planning).
    pub fn execution_provider(&self) -> String {
        if let Some(p) = loaded_provider(&self.device) {
            return p;
        }
        let failed = matches!(self.state.get(), ModelState::Failed(_));
        match (&self.planned_label, &self.planned) {
            (Some(l), _) if failed => format!("{l} (not loaded)"),
            (Some(l), _) => format!("{l} (loading)"),
            (None, Some(s)) if failed => format!("{} (not loaded)", planned_spec_label(s)),
            (None, Some(s)) => format!("{} (loading)", planned_spec_label(s)),
            (None, None) => "not loaded".to_string(),
        }
    }

    /// The device as the pages write it (Home, Stats): the spec with its index
    /// ([`DeviceInfo::shown_spec`]) and under it the adapter's name ([`DeviceInfo::shown_name`]);
    /// while it is not loaded, the spec it is headed for (else the configured device's, else
    /// `auto`) and "loading", "loads on first request" (a lazy model not asked for yet, as Home
    /// and Stats say) or "not loaded".
    pub fn device_lines(&self) -> (String, String) {
        if let Some(d) = self.device.read_recover().as_ref() {
            return (d.shown_spec(), d.shown_name());
        }
        let failed = matches!(self.state.get(), ModelState::Failed(_));
        // The configured device in the same written form (legacy `CPU` is `openvino:cpu`).
        let headed = self
            .planned
            .or_else(|| crate::backend::spec::parse(&self.metrics.requested_device()).ok())
            .map_or_else(
                || "auto".to_string(),
                |s| s.with_default_index(0).to_string(),
            );
        let state = if failed {
            "not loaded"
        } else if self.accepts_while_initializing() {
            "loads on first request"
        } else {
            "loading"
        };
        (headed, state.to_string())
    }

    /// Where the model is headed, for messages: the planned label, else the planned spec,
    /// else "its device".
    pub fn planned_device_text(&self) -> String {
        match (&self.planned_label, &self.planned) {
            (Some(l), _) => l.clone(),
            (None, Some(s)) => planned_spec_label(s),
            (None, None) => "its device".to_string(),
        }
    }

    /// Record where the model is headed (see [`Self::planned_label`]).
    pub fn set_planned(&mut self, spec: DeviceSpec, label: Option<String>) {
        self.planned = Some(spec);
        self.planned_label = label;
    }

    /// Wait for the thread to exit (drop the sender first so it can see the disconnect).
    pub fn join(mut self) {
        let join = self.join.take();
        drop(self);
        if let Some(j) = join
            && j.join().is_err()
        {
            error!("worker thread panicked");
        }
    }

    /// [`Self::join`] with a deadline (the sender is dropped first, as there): waits while the
    /// thread runs, looking every [`JOIN_POLL`], until `deadline`; a thread whose inference is
    /// stuck ([`Self::is_stuck`], seen while waiting) or that is still running at `deadline` is
    /// left behind (detached: it ends on its own, dropping what it holds), as
    /// `registry::retire::retire_worker` does for a worker leaving the registry.
    pub fn join_within(mut self, deadline: Instant) -> Joined {
        let join = self.join.take();
        let stuck = self.stuck.clone();
        drop(self);
        let Some(j) = join else {
            return Joined::Ended;
        };
        while !j.is_finished() {
            if stuck.load(Ordering::Acquire) {
                return Joined::Stuck;
            }
            if Instant::now() >= deadline {
                return Joined::Running;
            }
            std::thread::sleep(JOIN_POLL);
        }
        if j.join().is_err() {
            error!("worker thread panicked");
        }
        Joined::Ended
    }
}

/// How often [`WorkerHandle::join_within`] looks at its thread.
pub const JOIN_POLL: Duration = Duration::from_millis(20);

/// How [`WorkerHandle::join_within`] ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Joined {
    /// The thread ended and was joined (or there was none).
    Ended,
    /// Its inference is stuck: the thread was left behind.
    Stuck,
    /// Still running at the deadline: left behind.
    Running,
}

/// Prefix of the state detail while a candidate compiles ("compiling on openvino:gpu").
pub const COMPILING_ON: &str = "compiling on";

/// "Model 'x' is initializing (compiling on openvino:gpu)" (detail omitted when unknown).
pub fn initializing_message(name: &str, detail: Option<&str>) -> String {
    match detail {
        Some(d) => format!("Model '{name}' is initializing ({d})"),
        None => format!("Model '{name}' is initializing"),
    }
}

/// The answer texts of a model that cannot serve, why included and as an open route gives it
/// ([`crate::api::VisionDetectionResponse::public`]).
pub(crate) struct FailedText {
    pub(crate) full: String,
    pub(crate) public: String,
}

/// [`FailedText`] of model `name`, `Failed` with `reason`: "failed to load", or "is unavailable"
/// after its inferences got `stuck`, which is no load failure.
pub(crate) fn failed_text(name: &str, stuck: bool, reason: &str) -> FailedText {
    let what = if stuck {
        "is unavailable"
    } else {
        "failed to load"
    };
    FailedText {
        full: format!("Model '{name}' {what}: {reason}"),
        public: format!(
            "Model '{name}' {what}; the server's log and its Home page (signed in) say why"
        ),
    }
}

/// Generic display text for a device spec when no option label is known: "ONNX Runtime CoreML",
/// "OpenVINO GPU.1", "auto".
pub(crate) fn planned_spec_label(spec: &DeviceSpec) -> String {
    match spec.device() {
        None => "auto".to_string(),
        Some(d) => {
            let mut s = format!("{} {}", d.runtime.display_name(), d.target.display_name());
            if let Some(i) = d.index {
                s.push_str(&format!(".{i}"));
            }
            s
        }
    }
}

/// Spawn a worker that starts loading immediately.
pub fn spawn_worker(
    runtimes: Arc<Mutex<Runtimes>>,
    cfg: WorkerConfig,
    metrics: Arc<ModelMetrics>,
    shutdown: CancellationToken,
) -> WorkerHandle {
    spawn_worker_after(runtimes, cfg, metrics, shutdown, None)
}

/// Spawn a worker that waits for `after` to open before touching the runtimes, so models
/// compile in a deterministic order.
///
/// A lazy worker does not take part in the startup order: it starts serving its channel at once
/// (so its first request compiles it as soon as the runtimes mutex is free, without waiting for
/// every earlier model) and its handle's [`WorkerHandle::load_gate`] simply forwards `after`, so
/// the next model in the config still waits for the previous non-lazy one.
pub fn spawn_worker_after(
    runtimes: Arc<Mutex<Runtimes>>,
    cfg: WorkerConfig,
    metrics: Arc<ModelMetrics>,
    shutdown: CancellationToken,
    after: Option<LoadGate>,
) -> WorkerHandle {
    let hard_cap = if cfg.queue_size > 0 {
        let clamped = cfg.queue_size.clamp(1, MAX_QUEUE_SIZE);
        if clamped != cfg.queue_size {
            warn!(
                model = %cfg.name,
                requested = cfg.queue_size,
                applied = clamped,
                "worker_queue_size is above the maximum; clamped"
            );
        }
        clamped
    } else {
        MAX_AUTO_QUEUE
    };
    let (sender, receiver) = crossbeam_channel::bounded::<WorkItem>(hard_cap);
    let state = StateHandle::new();
    let device = Arc::new(RwLock::new(None));
    let soft_capacity = Arc::new(AtomicUsize::new(hard_cap));
    let gate = LoadGate::new();
    let handle_gate = if cfg.lazy {
        after.clone().unwrap_or_else(|| {
            let g = LoadGate::new();
            g.open();
            g
        })
    } else {
        gate.clone()
    };
    let after = if cfg.lazy { None } else { after };
    let load_started = Arc::new(AtomicBool::new(false));
    let stuck = Arc::new(AtomicBool::new(false));
    let better: Arc<Mutex<Option<Better>>> = Arc::default();

    let ctx = WorkerCtx {
        runtimes,
        cfg: cfg.clone(),
        metrics: metrics.clone(),
        state: state.clone(),
        device: device.clone(),
        soft_capacity: soft_capacity.clone(),
        gate: gate.clone(),
        load_started: load_started.clone(),
        stuck: stuck.clone(),
        better: better.clone(),
        shutdown,
        consecutive_errors: std::cell::Cell::new(0),
        consecutive_degenerate: std::cell::Cell::new(0),
        static_memory: std::cell::RefCell::new(crate::static_memory::StaticMemory::new()),
        verify_lane: std::cell::RefCell::new(None),
    };
    let name = cfg.name.clone();
    let join = std::thread::Builder::new()
        .name(format!("worker-{name}"))
        .spawn(move || ctx.run_contained(receiver, after));
    let join = match join {
        Ok(j) => Some(j),
        Err(e) => {
            let msg = format!(
                "could not start the model's worker thread ({e}); the system is out of threads or \
                 memory; free resources or restart the service"
            );
            error!(model = %name, "{msg}");
            state.set(ModelState::Failed(msg));
            gate.open();
            None
        }
    };
    WorkerHandle {
        name,
        sender,
        state,
        metrics,
        device,
        join,
        lazy: cfg.lazy,
        planned: Some(cfg.device),
        planned_label: None,
        soft_capacity,
        gate: handle_gate,
        load_started,
        live: cfg.live.clone(),
        stuck,
        classes: cfg.classes,
        better,
        recovery: false,
        recovering_from: cfg.recovering_from,
    }
}

/// Execution provider string of the device the model loaded on (None before it has loaded).
/// `device` is the slot shared by [`WorkerHandle`] and the worker.
pub(super) fn loaded_provider(device: &RwLock<Option<DeviceInfo>>) -> Option<String> {
    device
        .read_recover()
        .as_ref()
        .map(DeviceInfo::execution_provider)
}

#[cfg(test)]
mod tests;
