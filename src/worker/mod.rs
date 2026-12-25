//! Per-model inference thread.
//!
//! Each configured model gets one OS thread that owns its
//! [`Backend`](crate::backend::Backend) (the infer requests / sessions are created on that
//! thread) and receives work over a bounded crossbeam channel. Loading walks the device
//! candidates of the model's [`DeviceSpec`] (e.g. GPU, then CPU): a candidate is accepted only
//! once it compiles, creates its requests and passes the warm-up inference. The channel is
//! created before the model is compiled so the HTTP layer can route to it immediately; the
//! effective queue depth is a "soft capacity" computed after the warm-up inference
//! (`request_timeout / warmup_ms`, clamped to 1..=64) and checked by the server through
//! [`WorkerHandle::is_full`]. Flow modeled on blue-onyx `worker.rs` (MIT).
//!
//! The worker is pipelined (docs/REVIEW_PLAN.md, phase 2): decode + preprocess run on the
//! registry's shared [`PrepPool`], and up to
//! [`Backend::slots`](crate::backend::Backend::slots) inferences run at once (the hardware
//! profile decides how many per device, see [`crate::profile`]). The loop is a small state
//! machine that waits with `crossbeam_channel::Select` on the work channel, the prep reply of
//! the oldest request and the backend's completions (plus a tick for the shutdown token), so it
//! neither spins nor sleeps while work is ready. Requests leave preprocessing and are answered
//! in arrival order (FIFO per model); a request that fails before inference (bad image,
//! timeout) is answered in its turn without disturbing the slots. Postprocessing stays
//! on this thread.
//!
//! Its parts:
//! - `handle`: the [`WorkerHandle`] the registry and the HTTP layer hold, starting the thread
//!   behind it, and the texts for a model that does not serve;
//! - `live`: the settings a config change swaps in without a reload ([`LiveSettings`]), thresholds
//!   included;
//! - `gate`: the [`LoadGate`] that makes models compile in config order;
//! - `run`: the thread's load + run loop, `pipeline` the request bookkeeping it drives;
//! - `verify`: the lane that finishes requests with verifier candidates;
//! - `watch`: the stuck-inference and slow-compile watchdogs, `reap` the threads that free a
//!   backend a worker has given up on (and which devices hang);
//! - `save`: the annotated-image writer (`save_image_path`, after the reply), `collect` the
//!   worker's side of the dataset collector, `frames` the byte budget of the frames kept for
//!   later work.
//!
//! This file holds what goes over a worker's channel ([`WorkItem`], [`Decoded`], [`Reply`]), the
//! directory of the workers that can be handed a request ([`Peers`]), what a worker is given
//! ([`WorkerConfig`]), its tuning per device ([`device_tuning`]) and what its parts share.

use crate::api::{VisionDetectionRequest, VisionDetectionResponse};
use crate::backend::{Candidate, DeviceSpec, LoadRequest, Runtimes};
use crate::config::{Config, ModelConfig};
use crate::model::name::normalize_name;
use crate::prep::PrepPool;
use crate::profile::{Overrides, Profile};
use crate::startup::ModelState;
use crate::sync::{LockExt, RwLockExt};
use arc_swap::ArcSwap;
use crossbeam_channel::Sender;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

mod collect;
pub(crate) mod frames;
mod gate;
mod handle;
mod live;
mod pipeline;
mod reap;
mod run;
#[cfg(test)]
mod run_tests;
pub(crate) mod save;
mod verify;
mod watch;

pub use gate::{GateWait, LoadGate};
use handle::loaded_provider;
pub use handle::{
    COMPILING_ON, JOIN_POLL, Joined, WorkerHandle, initializing_message, spawn_worker,
    spawn_worker_after, unknown_filter_labels,
};
pub(crate) use handle::{failed_text, warn_unknown_filter};
pub(crate) use live::effective_threshold;
pub use live::{LiveSettings, filter_rules, served_threshold, verify_settings};
pub(crate) use reap::{Hung, Reapers, hung_device, reapers, wait_for_reapers};

/// A message for a worker thread.
#[derive(Debug)]
pub enum WorkItem {
    /// A queued detection request: the request, where to send the reply, and when it arrived.
    Detect(
        VisionDetectionRequest,
        tokio::sync::oneshot::Sender<VisionDetectionResponse>,
        Instant,
    ),
    /// [`WorkItem::Detect`] with a request id chosen by the caller (see [`new_request_id`]),
    /// so the server can return the same id in a response header; `Detect` gets one generated
    /// by the worker.
    DetectWithId(
        VisionDetectionRequest,
        tokio::sync::oneshot::Sender<VisionDetectionResponse>,
        Instant,
        String,
    ),
    /// A request whose image another worker already decoded (see [`Decoded`]): it skips
    /// decode and is never forwarded again.
    DetectDecoded(Box<Decoded>),
    /// Compile a lazy model now (sent once by [`WorkerHandle::trigger_load`]).
    Load,
}

/// Where a worker sends the answer of a request.
#[derive(Debug)]
pub enum Reply {
    /// Straight to the HTTP handler waiting for it.
    Client(tokio::sync::oneshot::Sender<VisionDetectionResponse>),
    /// To another worker thread (e.g. a cascade that merges a verifier's answer into its own):
    /// a crossbeam channel it can `Select` on.
    Worker(Sender<VisionDetectionResponse>),
}

impl Reply {
    /// Send `resp`; false when the receiver is gone (the client went away).
    pub fn send(self, resp: VisionDetectionResponse) -> bool {
        match self {
            Reply::Client(tx) => tx.send(resp).is_ok(),
            Reply::Worker(tx) => tx.try_send(resp).is_ok(),
        }
    }
}

impl From<tokio::sync::oneshot::Sender<VisionDetectionResponse>> for Reply {
    fn from(tx: tokio::sync::oneshot::Sender<VisionDetectionResponse>) -> Self {
        Reply::Client(tx)
    }
}

/// A request handed from one worker to another with its image already decoded: the night
/// model switch (an IR / dark frame goes to the model's `night_model`) and the crops (or frame)
/// sent to a verifier model ([`Purpose`]). The receiving worker preprocesses `img` for its own
/// model, runs it with its own live settings and the scene of `stats`, and answers `reply` in
/// its own request order. Never forwarded again.
#[derive(Debug)]
pub struct Decoded {
    /// The frame, charged to the frame budget while it waits ([`frames`]): the night model's
    /// queue is bounded in bytes by it.
    pub img: frames::Kept,
    /// Scene statistics of `img` (computed by the sender at decode).
    pub stats: crate::image_stats::ImageStats,
    pub image_name: String,
    pub min_confidence: f32,
    /// The request id of the original request (same id in both workers' log lines).
    pub request_id: String,
    /// When the original request arrived (round-trip and queue times count from here).
    pub enqueued: Instant,
    /// The original request's timeout budget: the receiver drops it after
    /// `min(deadline, enqueued + its own request timeout)`.
    pub deadline: Instant,
    /// Time the sender already spent decoding (part of `processMs`).
    pub decode: Duration,
    pub reply: Reply,
    /// Name of the forwarding model (for the log).
    pub from: String,
    pub purpose: Purpose,
    /// The request's encoded image as uploaded (for the dataset collector; None: not kept).
    pub original: Option<bytes::Bytes>,
    /// The request's encoded image for `save_ref_image` (None: not kept; the reference copy
    /// is then encoded from `img`).
    pub upload: Option<bytes::Bytes>,
    /// The original request's client address (see `pipeline::Meta::peer`; None for a verifier
    /// crop).
    pub peer: Option<std::net::IpAddr>,
}

/// Why a [`Decoded`] request was handed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    /// The night model switch: the receiver answers the client like the sender would (its own
    /// threshold, night rules, object filter, image saving and verifier).
    NightModel,
    /// A verifier-cascade check ([`crate::verify`]): the receiver reports its raw detections
    /// at `min_confidence` (no night rules, static memory, object filter, image saving or
    /// verifier of its own), in the coordinates of `img`.
    Verify,
}

/// The served workers of a registry generation by normalized name, for workers that forward
/// requests to other workers ([`Decoded`]). Holds weak references: a retired or reloaded worker
/// drops out as soon as the registry lets go of it, and a lookup never keeps one alive. The
/// registry republishes it whenever its set of workers changes.
#[derive(Debug, Clone, Default)]
pub struct Peers(Arc<RwLock<std::collections::HashMap<String, std::sync::Weak<WorkerHandle>>>>);

impl Peers {
    pub fn new() -> Self {
        Self::default()
    }

    /// The served worker named `name` (case-insensitive, `.onnx` / `.xml` ignored).
    pub fn get(&self, name: &str) -> Option<Arc<WorkerHandle>> {
        self.0
            .read_recover()
            .get(&normalize_name(name))
            .and_then(std::sync::Weak::upgrade)
    }

    /// Replace the directory with `handles`.
    pub fn publish<'a>(&self, handles: impl IntoIterator<Item = &'a Arc<WorkerHandle>>) {
        let map = handles
            .into_iter()
            .map(|h| (normalize_name(&h.name), Arc::downgrade(h)))
            .collect();
        *self.0.write_recover() = map;
    }

    /// Empty the directory (registry shutdown).
    pub fn clear(&self) {
        self.0.write_recover().clear();
    }

    /// The served worker named `name` when a request can be handed to it now, for a worker
    /// named `own` (the night model switch and the verify lane share this rule): never `own`
    /// itself; a peer that is not Ready misses (and a lazy one is asked to compile, see
    /// [`WorkerHandle::trigger_load`]); a full queue misses.
    pub(crate) fn ready(&self, name: &str, own: &str) -> Result<Arc<WorkerHandle>, PeerMiss> {
        let h = self
            .get(name)
            .filter(|h| normalize_name(&h.name) != normalize_name(own))
            .ok_or(PeerMiss::Unknown)?;
        if h.state.get() != ModelState::Ready {
            h.trigger_load();
            return Err(PeerMiss::NotReady);
        }
        if h.is_full() {
            return Err(PeerMiss::QueueFull);
        }
        Ok(h)
    }
}

/// Why [`Peers::ready`] found no worker to hand a request to; each caller maps it to its own
/// reason (the night switch's `RouteFallback`, the verify lane's failure).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PeerMiss {
    /// Not served (unknown name, disabled, removed), or the asking worker itself.
    Unknown,
    /// Compiling, lazy and not loaded yet, or failed.
    NotReady,
    /// Its queue is full.
    QueueFull,
}

/// A short request id for the per-request log line (8 hex digits, random).
pub fn new_request_id() -> String {
    let mut id = uuid::Uuid::new_v4().simple().to_string();
    id.truncate(8);
    id
}

/// Hard capacity of the channel when the queue is auto-sized.
pub(crate) const MAX_AUTO_QUEUE: usize = 64;

/// Largest `worker_queue_size` accepted (config validation) and applied at spawn; the bounded
/// channel allocates every slot up front.
pub const MAX_QUEUE_SIZE: usize = 1024;

/// How often a blocked worker re-checks the shutdown token.
const POLL: Duration = Duration::from_millis(250);

/// How often [`lock_unless_cancelled`] tries the lock again.
const LOCK_POLL: Duration = Duration::from_millis(20);

/// Least time between two starts of a helper thread (a model's verify lane, the image writer of
/// [`save`]), whether the last one failed or its thread ended: a thread that panics may do so at
/// every request. Short in tests.
const SPAWN_BACKOFF: Duration = if cfg!(test) {
    Duration::from_millis(500)
} else {
    Duration::from_secs(10)
};

/// Lock `m`, giving up once `stop` is cancelled (None). std has no timed or cancellable
/// mutex lock, so a held lock is tried again every [`LOCK_POLL`]: a worker queued behind
/// another model's compile (the runtimes lock is held for the whole compile, minutes on a first
/// GPU compile) can still leave when it is stopped. A free lock is taken even when `stop` is
/// cancelled; the caller checks the token again before it starts work under the lock.
pub(crate) fn lock_unless_cancelled<'a, T>(
    m: &'a Mutex<T>,
    stop: &CancellationToken,
) -> Option<std::sync::MutexGuard<'a, T>> {
    loop {
        if let Some(g) = m.try_lock_recover() {
            return Some(g);
        }
        if stop.is_cancelled() {
            return None;
        }
        std::thread::sleep(LOCK_POLL);
    }
}

/// Everything a worker needs to load and run one model. Paths are already resolved.
#[derive(Debug, Clone)]
pub struct WorkerConfig {
    pub name: String,
    pub model: ModelConfig,
    /// Where to run; expanded into candidates by `Runtimes::plan`.
    pub device: DeviceSpec,
    pub load: LoadRequest,
    pub classes: Vec<String>,
    /// Settings applied without a reload (threshold, filter, timeout, image saving); the
    /// registry swaps them when the config changes and the worker reads them per request.
    pub live: Arc<ArcSwap<LiveSettings>>,
    /// 0 = auto-size from the warm-up inference time.
    pub queue_size: usize,
    /// Compile on the first request instead of at startup.
    pub lazy: bool,
    /// Reported as `canUseGPU` (some GPU-class device option of any runtime can run).
    pub can_use_gpu: bool,
    /// Downloads to wait for before loading (phase 7.3); progress goes into the model state.
    /// `classes` is empty then and read from disk once the files are there.
    pub wait: Option<crate::resources::provision::Wait>,
    /// Hardware profile and explicit settings that decide the compile hint and the number of
    /// inferences in flight per device; None = one at a time with the latency hint.
    pub concurrency: Option<Concurrency>,
    /// The generation's decode + preprocess pool (None: the worker starts a one-thread pool).
    pub prep: Option<Arc<PrepPool>>,
    /// The generation's other workers, for the night model switch (empty: never forwards).
    pub peers: Peers,
    /// Try only this candidate, with no fallback (another try of a better device: the worker
    /// serving meanwhile stays unless this one loads). None: the plan for `device`.
    pub only: Option<Candidate>,
    /// Asked once when the first candidate fails for lack of memory: free what the model's
    /// other copy holds, then the candidate is tried again.
    pub make_room: Option<MakeRoom>,
    /// The canonical device this model ran on before the fault it is reloaded after.
    pub recovering_from: Option<String>,
    /// Faults a test injects where the fake runtime cannot produce them.
    #[cfg(test)]
    pub(crate) faults: TestFaults,
}

/// Frees the memory of the copy of a model that serves while a replacement loads; true when
/// there was one, so another try can help. Blocks the caller for a bounded time.
#[derive(Clone)]
pub struct MakeRoom(Arc<dyn Fn() -> bool + Send + Sync>);

impl MakeRoom {
    pub fn new(f: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        Self(Arc::new(f))
    }
}

impl std::fmt::Debug for MakeRoom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MakeRoom")
    }
}

/// Runs before a candidate compiles; an error is that candidate's failure.
#[cfg(test)]
pub(crate) type LoadFault = Arc<dyn Fn(&Candidate) -> anyhow::Result<()> + Send + Sync>;

/// What a test makes go wrong in a worker ([`WorkerConfig::faults`]). The fake runtime plays
/// inferences only; these reach the paths around them.
#[cfg(test)]
#[derive(Clone, Default)]
pub(crate) struct TestFaults {
    /// Runs before each `submit`; an error takes the place of the backend's answer.
    pub(crate) submit: Option<Arc<dyn Fn() -> anyhow::Result<()> + Send + Sync>>,
    /// The candidates to walk instead of the fake's single one.
    pub(crate) candidates: Option<Vec<Candidate>>,
    /// Instead of [`crate::backend::hang::WARM_UP_LIMIT`].
    pub(crate) warmup_timeout: Option<Duration>,
    /// See [`LoadFault`].
    pub(crate) load: Option<LoadFault>,
    /// Runs right after a candidate's compile returned (still under the runtimes lock): a
    /// cancel here is one that arrived during a compile, which cannot be interrupted.
    pub(crate) compiled: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Runs on the verify lane's thread for each request handed to it: a panic here ends the lane.
    pub(crate) verify: Option<Arc<dyn Fn() + Send + Sync>>,
    /// The image saver to use instead of the process-wide one (e.g. one without a thread, so
    /// a test sees what is queued).
    pub(crate) saver: Option<Arc<save::Saver>>,
    /// The reapers this worker hands backends to and, with their hang marks, whose devices its
    /// candidate walk skips, instead of the process's (a test's own, so its hangs never reach
    /// other tests).
    pub(crate) reapers: Option<&'static reap::Reapers>,
    /// The budget kept frames are charged to instead of [`frames::FRAMES`] (a test's own).
    pub(crate) frames: Option<&'static crate::server::body_budget::UploadBudget>,
}

#[cfg(test)]
impl TestFaults {
    /// [`hung_device`] on this test's reapers and marks, else the process's.
    pub(crate) fn hung(&self, device: &crate::backend::spec::Device) -> Option<Hung> {
        match self.reapers {
            Some(r) => r.hung(device, Instant::now()),
            None => hung_device(device),
        }
    }
}

#[cfg(test)]
impl std::fmt::Debug for TestFaults {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TestFaults")
    }
}

/// What decides a model's concurrency on the device it loads on.
#[derive(Debug, Clone)]
pub struct Concurrency {
    pub profile: Profile,
    pub overrides: Overrides,
}

impl Concurrency {
    /// The concurrency of config model `m` under `profile`: the profile with the config's
    /// explicit values ([`Config::concurrency_overrides`]), what the registry gives each worker.
    pub fn for_model(profile: Profile, config: &Config, m: &ModelConfig) -> Self {
        Self {
            profile,
            overrides: config.concurrency_overrides(m),
        }
    }
}

/// The compile hint, in-flight count and ONNX Runtime sessions a model gets on `device`: the
/// hardware profile's tuning for the device's class with the config's overrides
/// ([`Profile::tuning_with`]), serial ([`crate::profile::DeviceTuning::SERIAL`]) without a
/// profile. The one rule for the worker and the benchmark: OpenVINO's `PERFORMANCE_HINT` is
/// part of its compile-cache key, so a benchmark compiled any other way would measure (and
/// cache) another compiled model than the one serving.
pub fn device_tuning(
    concurrency: Option<&Concurrency>,
    rt: &Runtimes,
    device: &crate::backend::spec::Device,
) -> crate::profile::DeviceTuning {
    match concurrency {
        Some(c) => c.profile.tuning_with(rt.device_class(device), c.overrides),
        None => crate::profile::DeviceTuning::SERIAL,
    }
}

/// `clamp(timeout_ms / max(warmup_ms, 1), 1, 64)`.
pub(crate) fn auto_queue_size(request_timeout: Duration, warmup_ms: u64) -> usize {
    let t = millis_u64(request_timeout);
    let n = (t / warmup_ms.max(1)).clamp(1, MAX_AUTO_QUEUE as u64);
    usize::try_from(n).unwrap_or(MAX_AUTO_QUEUE)
}

/// Target of the trace events that record request order (`accepted` / `replied`, field
/// `image`); `tests/pipeline.rs` checks FIFO order with them.
pub const ORDER_TARGET: &str = "blue_onyx_prism::worker::order";

/// Elapsed milliseconds as the API's i32 (saturating).
fn ms(d: Duration) -> i32 {
    i32::try_from(d.as_millis()).unwrap_or(i32::MAX)
}

/// Milliseconds as u64 (saturating; a `Duration` can exceed u64 milliseconds).
fn millis_u64(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests;
