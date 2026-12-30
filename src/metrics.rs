//! Request/latency counters.
//!
//! Its parts:
//! - `admission`: the slots of the detection requests in flight and of the uploads being read, the
//!   fair share between clients ([`fair_share_allows`]), and the permits that give a slot back;
//! - `prometheus`: the Prometheus text of `/prometheus` ([`render_prometheus`]) and the process
//!   readings in it ([`ProcessStats`]).
//!
//! This file has the counters themselves ([`Metrics`], [`ModelMetrics`], [`Histogram`]) and the
//! reasons they are counted under.

use crate::model::filters::{SuppressCounts, SuppressReason};
use crate::sync::RwLockExt;
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

mod admission;
mod prometheus;

pub use admission::{
    BodyReadPermit, CONTENTION_WINDOW, InflightPermit, Refused, fair_share_allows, peer_group,
};
use admission::{InflightPeers, Waiting};
pub use prometheus::{ProcessStats, render_prometheus};

/// Upper bounds (ms, inclusive) of the histogram buckets; the last bucket is `+Inf`.
pub const BUCKET_BOUNDS_MS: [u64; 12] = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000];
const BUCKETS: usize = BUCKET_BOUNDS_MS.len() + 1;

/// Lock-free latency histogram in milliseconds. Buckets are stored non-cumulatively (one
/// `fetch_add` per sample); the Prometheus rendering accumulates them. `min`/`max` feed the
/// Stats page.
#[derive(Debug)]
pub struct Histogram {
    buckets: [AtomicU64; BUCKETS],
    count: AtomicU64,
    sum: AtomicU64,
    min: AtomicU64,
    max: AtomicU64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self::new()
    }
}

impl Histogram {
    pub fn new() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            count: AtomicU64::new(0),
            sum: AtomicU64::new(0),
            min: AtomicU64::new(u64::MAX),
            max: AtomicU64::new(0),
        }
    }

    /// Index of the first bucket whose bound is `>= ms` (the last one is `+Inf`).
    fn bucket_index(ms: u64) -> usize {
        BUCKET_BOUNDS_MS
            .iter()
            .position(|&b| ms <= b)
            .unwrap_or(BUCKETS - 1)
    }

    pub fn record(&self, ms: u64) {
        if let Some(b) = self.buckets.get(Self::bucket_index(ms)) {
            b.fetch_add(1, Ordering::Relaxed);
        }
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum.fetch_add(ms, Ordering::Relaxed);
        self.min.fetch_min(ms, Ordering::Relaxed);
        self.max.fetch_max(ms, Ordering::Relaxed);
    }

    pub fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    pub fn sum(&self) -> u64 {
        self.sum.load(Ordering::Relaxed)
    }

    /// Samples in each bucket (not cumulative), `BUCKET_BOUNDS_MS` order then `+Inf`.
    pub fn bucket_counts(&self) -> [u64; BUCKETS] {
        let mut out = [0; BUCKETS];
        for (o, b) in out.iter_mut().zip(&self.buckets) {
            *o = b.load(Ordering::Relaxed);
        }
        out
    }

    /// Average in ms (0.0 when nothing was recorded).
    pub fn avg(&self) -> f64 {
        let c = self.count();
        if c == 0 {
            0.0
        } else {
            self.sum() as f64 / c as f64
        }
    }

    /// Minimum in ms (0 when nothing was recorded).
    pub fn min(&self) -> u64 {
        if self.count() == 0 {
            0
        } else {
            self.min.load(Ordering::Relaxed)
        }
    }

    pub fn max(&self) -> u64 {
        self.max.load(Ordering::Relaxed)
    }
}

/// Process-wide download counters (bytes received and failed jobs), incremented by the
/// resources manager and rendered by [`render_prometheus`].
#[derive(Debug, Default)]
pub struct DownloadCounters {
    pub bytes: AtomicU64,
    pub failures: AtomicU64,
}

pub static DOWNLOADS: DownloadCounters = DownloadCounters {
    bytes: AtomicU64::new(0),
    failures: AtomicU64::new(0),
};

/// Why a detection request was rejected before inference (`requests_rejected_total{reason}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectReason {
    /// The server-wide in-flight cap was reached (503).
    Overloaded,
    /// The upload exceeded the body limit.
    BodyTooLarge,
    /// The image could not be decoded or was rejected by its size (counted per model by the
    /// worker, see [`ModelMetrics::record_decode_error`]).
    DecodeError,
    /// Not a multipart body, no `image` field, a malformed upload.
    BadRequest,
    /// One peer already had its limit of uploads still being read (503). Counted apart from
    /// [`RejectReason::Overloaded`]: this one points at a stalled or very slow sender, that one
    /// at more frames than the models can serve.
    PeerBodyReads,
    /// The upload was not received within the read deadline.
    BodyTimeout,
    /// The uploads in flight across all requests would pass their byte budget (503,
    /// `server::body_budget`): many large frames at once, not one slow sender.
    UploadBudget,
    /// `/v1/vision/custom/<model>` named no enabled model (a camera still calling a model that
    /// was removed, renamed or disabled).
    UnknownModel,
    /// Two or more addresses contended for the in-flight or read slots and this one already held
    /// its share ([`fair_share_allows`], 503). A lone Blue Iris is never refused for it.
    FairShare,
}

impl RejectReason {
    pub const ALL: [RejectReason; 9] = [
        RejectReason::Overloaded,
        RejectReason::BodyTooLarge,
        RejectReason::DecodeError,
        RejectReason::BadRequest,
        RejectReason::PeerBodyReads,
        RejectReason::BodyTimeout,
        RejectReason::UploadBudget,
        RejectReason::UnknownModel,
        RejectReason::FairShare,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            RejectReason::Overloaded => "overloaded",
            RejectReason::BodyTooLarge => "body_too_large",
            RejectReason::DecodeError => "decode_error",
            RejectReason::BadRequest => "bad_request",
            RejectReason::PeerBodyReads => "peer_body_reads",
            RejectReason::BodyTimeout => "body_timeout",
            RejectReason::UploadBudget => "upload_budget",
            RejectReason::UnknownModel => "unknown_model",
            RejectReason::FairShare => "fair_share",
        }
    }

    /// What the reason means, in the `requests_rejected_total` HELP text.
    pub fn help(self) -> &'static str {
        match self {
            RejectReason::Overloaded => "the server-wide in-flight cap was reached",
            RejectReason::BodyTooLarge => "the upload exceeded the body limit",
            RejectReason::DecodeError => "the image could not be decoded",
            RejectReason::BadRequest => "no usable multipart image upload",
            RejectReason::PeerBodyReads => {
                "one client had too many uploads still being read, a stalled or very slow sender"
            }
            RejectReason::BodyTimeout => "the upload was not received in time",
            RejectReason::UploadBudget => "the uploads in flight held the most memory allowed",
            RejectReason::UnknownModel => "the request named no enabled model",
            RejectReason::FairShare => {
                "several clients contended for the slots and this one already held its share"
            }
        }
    }
}

/// Why a request was not served by inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropReason {
    QueueFull,
    Timeout,
    /// Answered at once because the model was still compiling.
    Initializing,
    /// The model failed to load.
    Failed,
    /// The worker thread is gone or dropped the request without replying.
    WorkerGone,
}

impl DropReason {
    pub const ALL: [DropReason; 5] = [
        DropReason::QueueFull,
        DropReason::Timeout,
        DropReason::Initializing,
        DropReason::Failed,
        DropReason::WorkerGone,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            DropReason::QueueFull => "queue_full",
            DropReason::Timeout => "timeout",
            DropReason::Initializing => "initializing",
            DropReason::Failed => "failed",
            DropReason::WorkerGone => "worker_gone",
        }
    }
}

/// Why a night / IR frame was not routed to the model's `night_model` and ran on the model
/// itself (`night_model_fallback_total{reason}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteFallback {
    /// The night model is not served (unknown name, disabled, removed, or the model itself).
    Unknown,
    /// It is still compiling, lazy and not loaded yet, or failed.
    NotReady,
    /// Its queue is full.
    QueueFull,
    /// Its worker stopped (a reload replaced it between lookup and send).
    Stopped,
}

impl RouteFallback {
    pub const ALL: [RouteFallback; 4] = [
        RouteFallback::Unknown,
        RouteFallback::NotReady,
        RouteFallback::QueueFull,
        RouteFallback::Stopped,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            RouteFallback::Unknown => "unknown",
            RouteFallback::NotReady => "not_ready",
            RouteFallback::QueueFull => "queue_full",
            RouteFallback::Stopped => "stopped",
        }
    }
}

/// Per-model counters plus the device/provider strings, which start as the configured device
/// and an empty provider and are updated by the worker once the model has been compiled.
#[derive(Debug)]
pub struct ModelMetrics {
    pub name: String,
    /// Device requested in the config (`GPU`, `GPU.1`, `CPU`); refreshed on every (re)load.
    requested_device: RwLock<String>,
    device: RwLock<String>,
    execution_provider: RwLock<String>,
    pub requests: AtomicU64,
    dropped: [AtomicU64; DropReason::ALL.len()],
    /// Requests whose image failed to decode (or was rejected by its size) before inference.
    decode_errors: AtomicU64,
    /// Detections removed by the night / IR rules and the static-box memory, per
    /// [`SuppressReason`] (`detections_suppressed_total{reason}`).
    suppressed: [AtomicU64; SuppressReason::ALL.len()],
    /// Night / IR frames forwarded to this model's `night_model` (`night_model_routed_total`).
    night_routed: AtomicU64,
    /// Night / IR frames that ran here instead, per [`RouteFallback`].
    night_fallback: [AtomicU64; RouteFallback::ALL.len()],
    /// Throttle of the "night model unavailable" warning.
    pub night_fallback_log: LogThrottle,
    /// Verifier-cascade candidates per [`crate::verify::Outcome`] (`verify_total{outcome}`).
    verify: [AtomicU64; crate::verify::Outcome::ALL.len()],
    /// Throttle of the "verifier unavailable / late" warning.
    pub verify_log: LogThrottle,
    pub inference_ms: Histogram,
    pub process_ms: Histogram,
    pub round_trip_ms: Histogram,
    /// Throttle of the "worker queue is full" warning (one line per
    /// [`LOG_THROTTLE_INTERVAL`] instead of one per rejected request; the service writes
    /// warnings to the Windows event log).
    pub queue_full_log: LogThrottle,
    /// Throttle of the "dropping request that waited longer than the request timeout" warning
    /// on the worker thread (a slowed device drops at the camera rate; `dropped_total{reason=
    /// "timeout"}` keeps the exact count).
    pub timeout_log: LogThrottle,
    /// Throttle of the "worker dropped the request" / "timed out waiting for the worker"
    /// warnings of the HTTP side (`server::detect`).
    pub worker_gone_log: LogThrottle,
    /// Throttle of the bad or oversized image warning (one camera sending broken frames would
    /// otherwise log one line per frame; `decode_error` rejections keep the exact count).
    pub decode_error_log: LogThrottle,
    /// Clock of [`Self::now_ms`].
    started: Instant,
}

impl ModelMetrics {
    pub fn new(
        name: impl Into<String>,
        device: impl Into<String>,
        execution_provider: impl Into<String>,
    ) -> Self {
        let device = device.into();
        Self {
            name: name.into(),
            requested_device: RwLock::new(device.clone()),
            device: RwLock::new(device),
            execution_provider: RwLock::new(execution_provider.into()),
            requests: AtomicU64::new(0),
            dropped: std::array::from_fn(|_| AtomicU64::new(0)),
            decode_errors: AtomicU64::new(0),
            suppressed: std::array::from_fn(|_| AtomicU64::new(0)),
            night_routed: AtomicU64::new(0),
            night_fallback: std::array::from_fn(|_| AtomicU64::new(0)),
            night_fallback_log: LogThrottle::default(),
            verify: std::array::from_fn(|_| AtomicU64::new(0)),
            verify_log: LogThrottle::default(),
            inference_ms: Histogram::new(),
            process_ms: Histogram::new(),
            round_trip_ms: Histogram::new(),
            queue_full_log: LogThrottle::default(),
            timeout_log: LogThrottle::default(),
            worker_gone_log: LogThrottle::default(),
            decode_error_log: LogThrottle::default(),
            started: Instant::now(),
        }
    }

    /// Milliseconds since these metrics were created (the clock of [`LogThrottle::allow`]).
    pub fn now_ms(&self) -> u64 {
        u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Count one request that was not served by inference.
    pub fn record_drop(&self, reason: DropReason) {
        if let Some(d) = self.dropped.get(reason as usize) {
            d.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn dropped(&self, reason: DropReason) -> u64 {
        self.dropped
            .get(reason as usize)
            .map_or(0, |d| d.load(Ordering::Relaxed))
    }

    /// Count one request whose image could not be decoded (called by the worker's prep
    /// stage); rendered as `requests_rejected_total{reason="decode_error"}`, summed over models.
    pub fn record_decode_error(&self) {
        self.decode_errors.fetch_add(1, Ordering::Relaxed);
    }

    /// Add one request's suppressed detections.
    pub fn record_suppressed(&self, counts: &SuppressCounts) {
        for (r, n) in counts.nonzero() {
            if let Some(c) = self.suppressed.get(r as usize) {
                c.fetch_add(u64::from(n), Ordering::Relaxed);
            }
        }
    }

    /// Detections removed for `reason` so far.
    pub fn suppressed(&self, reason: SuppressReason) -> u64 {
        self.suppressed
            .get(reason as usize)
            .map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Add one request's verifier-cascade outcomes.
    pub fn record_verify(&self, counts: &crate::verify::Counts) {
        for (i, o) in crate::verify::Outcome::ALL.into_iter().enumerate() {
            if let Some(c) = self.verify.get(i) {
                c.fetch_add(u64::from(counts.get(o)), Ordering::Relaxed);
            }
        }
    }

    /// Verifier-cascade candidates with outcome `o` so far.
    pub fn verified(&self, o: crate::verify::Outcome) -> u64 {
        crate::verify::Outcome::ALL
            .iter()
            .position(|x| *x == o)
            .and_then(|i| self.verify.get(i))
            .map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Count one night / IR frame forwarded to the night model.
    pub fn record_night_routed(&self) {
        self.night_routed.fetch_add(1, Ordering::Relaxed);
    }

    /// Night / IR frames forwarded to the night model so far.
    pub fn night_routed(&self) -> u64 {
        self.night_routed.load(Ordering::Relaxed)
    }

    /// Count one night / IR frame that ran on this model instead of its night model.
    pub fn record_night_fallback(&self, reason: RouteFallback) {
        if let Some(c) = self.night_fallback.get(reason as usize) {
            c.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Night-model fallbacks for `reason` so far.
    pub fn night_fallback(&self, reason: RouteFallback) -> u64 {
        self.night_fallback
            .get(reason as usize)
            .map_or(0, |c| c.load(Ordering::Relaxed))
    }

    pub fn decode_errors(&self) -> u64 {
        self.decode_errors.load(Ordering::Relaxed)
    }

    /// Drops that count as failures (everything except answers while initializing).
    pub fn dropped_failures(&self) -> u64 {
        DropReason::ALL
            .iter()
            .filter(|r| **r != DropReason::Initializing)
            .map(|r| self.dropped(*r))
            .sum()
    }

    /// Device requested in the config.
    pub fn requested_device(&self) -> String {
        read_string(&self.requested_device)
    }

    /// A (re)load starts: the counters stay, the device/provider restart from the request.
    pub fn begin_load(&self, requested_device: impl Into<String>) {
        let d = requested_device.into();
        write_string(&self.requested_device, d.clone());
        write_string(&self.device, d);
        write_string(&self.execution_provider, String::new());
    }

    /// The device asked for, when a replacement takes over: it set the rest as it loaded.
    pub fn set_requested_device(&self, requested_device: impl Into<String>) {
        write_string(&self.requested_device, requested_device.into());
    }

    /// Device the model actually runs on (the requested device until it is loaded).
    pub fn device(&self) -> String {
        read_string(&self.device)
    }

    /// `executionProvider` string of the loaded model (empty until it is loaded).
    pub fn execution_provider(&self) -> String {
        read_string(&self.execution_provider)
    }

    /// Record where the model ended up after compilation (called by the worker).
    pub fn set_loaded(&self, device: impl Into<String>, execution_provider: impl Into<String>) {
        write_string(&self.device, device.into());
        write_string(&self.execution_provider, execution_provider.into());
    }
}

fn read_string(l: &RwLock<String>) -> String {
    l.read_recover().clone()
}

fn write_string(l: &RwLock<String>, v: String) {
    *l.write_recover() = v;
}

/// Lifecycle state of a model as exported to Prometheus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelStateLabel {
    /// Compiling (or waiting for its turn to compile).
    Initializing,
    Ready,
    Failed,
    /// `lazy: true` and not requested yet.
    Lazy,
}

impl ModelStateLabel {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelStateLabel::Initializing => "initializing",
            ModelStateLabel::Ready => "ready",
            ModelStateLabel::Failed => "failed",
            ModelStateLabel::Lazy => "lazy",
        }
    }
}

/// Point-in-time per-model values that live outside [`ModelMetrics`] (worker state, queue).
/// Built by the registry for each `/prometheus` scrape.
#[derive(Debug, Clone)]
pub struct ModelGauges {
    pub name: String,
    pub device: String,
    pub provider: String,
    pub state: ModelStateLabel,
    pub queue_length: usize,
    pub queue_capacity: usize,
}

#[derive(Debug)]
pub struct Metrics {
    pub started: Instant,
    pub version: String,
    /// Every model seen since the process started (removed models keep their series).
    pub models: RwLock<Vec<Arc<ModelMetrics>>>,
    /// Registry generations started after the first one.
    pub restarts: AtomicU64,
    /// Rejected detection requests per [`RejectReason`] (`reason as usize`; read with
    /// [`Metrics::rejected`], counted with [`Metrics::record_rejected`]). The
    /// [`RejectReason::DecodeError`] slot stays 0: decode errors are counted per model.
    rejected: [AtomicU64; RejectReason::ALL.len()],
    /// Fixed server-wide in-flight cap for detection requests; 0 (the default) derives it from
    /// the models' queue capacities on every request (see `server::detect::max_inflight`).
    pub inflight_limit: AtomicUsize,
    /// Rate limit of the "server is overloaded" warning.
    pub overload_log: LogThrottle,
    /// Rate limit of the "one client holds too many uploads" warning.
    pub peer_reads_log: LogThrottle,
    /// Rate limit of the "request for unknown model" warning: one for every name, since the
    /// names are the client's text (a map keyed by them would grow without bound).
    pub unknown_model_log: LogThrottle,
    /// Detection requests being handled now, process-wide (every generation counts: an
    /// in-flight request of an old generation still holds its upload in memory).
    inflight: AtomicUsize,
    /// Uploads still being read, per peer. An entry exists only while its count is above zero, and
    /// a peer's [`BodyReadPermit`] only under an [`InflightPermit`], so the map never holds more
    /// peers than the in-flight cap allows requests, besides the keys of the two drain pools
    /// (`server::detect::upload`).
    body_reads: Mutex<HashMap<IpAddr, usize>>,
    /// Clients ([`peer_group`]) refused an upload read lately, for the read pool's fair share.
    read_waiting: Mutex<Waiting>,
    /// Detection requests in flight per client ([`peer_group`]) and the clients refused lately,
    /// for the fair share ([`fair_share_allows`]).
    inflight_peers: Mutex<InflightPeers>,
}

/// Smallest gap between two warnings of the same rate-limited kind.
pub const LOG_THROTTLE_INTERVAL: Duration = crate::logthrottle::DEFAULT_EVERY;

/// Lets a repeated warning through at most once per [`LOG_THROTTLE_INTERVAL`] (its `Default`)
/// and counts the ones it held back, so a flood (e.g. every rejected request under overload)
/// logs one line per interval instead of one per event. The crate's one throttle,
/// [`crate::logthrottle::Throttle`].
pub type LogThrottle = crate::logthrottle::Throttle;

impl Metrics {
    pub fn new(version: impl Into<String>) -> Self {
        Self {
            started: Instant::now(),
            version: version.into(),
            models: RwLock::new(Vec::new()),
            restarts: AtomicU64::new(0),
            rejected: std::array::from_fn(|_| AtomicU64::new(0)),
            inflight_limit: AtomicUsize::new(0),
            overload_log: LogThrottle::default(),
            peer_reads_log: LogThrottle::default(),
            unknown_model_log: LogThrottle::default(),
            inflight: AtomicUsize::new(0),
            body_reads: Mutex::new(HashMap::new()),
            read_waiting: Mutex::new(Waiting::default()),
            inflight_peers: Mutex::new(InflightPeers::default()),
        }
    }

    /// Count one rejected detection request ([`RejectReason::DecodeError`] is counted per
    /// model instead, see [`ModelMetrics::record_decode_error`]; recording it here is a no-op).
    pub fn record_rejected(&self, reason: RejectReason) {
        if reason == RejectReason::DecodeError {
            return;
        }
        if let Some(c) = self.rejected.get(reason as usize) {
            c.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Rejected detection requests for `reason` (decode errors summed over every model).
    pub fn rejected(&self, reason: RejectReason) -> u64 {
        if reason == RejectReason::DecodeError {
            return self
                .models
                .read_recover()
                .iter()
                .map(|m| m.decode_errors())
                .sum();
        }
        self.rejected
            .get(reason as usize)
            .map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Detection requests received so far over every model (`requests_total` summed): what a
    /// benchmark records as the live load it ran beside.
    pub fn detection_requests(&self) -> u64 {
        self.models
            .read_recover()
            .iter()
            .map(|m| m.requests.load(Ordering::Relaxed))
            .sum()
    }

    /// Milliseconds since the process started (the clock of [`LogThrottle::allow`]).
    pub fn now_ms(&self) -> u64 {
        u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// The entry for `name` (keyed by [`crate::registry::normalize_name`]), created on first use
    /// so counters survive registry restarts.
    pub fn model(&self, name: &str) -> Arc<ModelMetrics> {
        let key = crate::registry::normalize_name(name);
        let mut g = self.models.write_recover();
        if let Some(m) = g
            .iter()
            .find(|m| crate::registry::normalize_name(&m.name) == key)
        {
            return m.clone();
        }
        let m = Arc::new(ModelMetrics::new(name, "", ""));
        g.push(m.clone());
        m
    }

    pub fn uptime(&self) -> Duration {
        self.started.elapsed()
    }
}

#[cfg(test)]
mod tests;
