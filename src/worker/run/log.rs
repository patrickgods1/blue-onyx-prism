//! What the run loop writes to the log, and its texts: the one "detection done" line per request
//! ([`DoneLine`], with the threshold's source and the summaries of what was found and suppressed),
//! the throttled warnings for queue timeouts and bad images, why a night / IR frame stayed on this
//! model, and the `Failed` text of a model that could not be loaded.

use super::super::pipeline::InFlight;
use super::super::{effective_threshold, millis_u64};
use crate::image_stats::Scene;
use crate::metrics::{ModelMetrics, RouteFallback};
use crate::model::filters::SuppressCounts;
use std::time::{Duration, Instant};
use tracing::{debug, warn};

/// The queue-timeout drop warning of [`super::WorkerCtx::timed_out`] at `now_ms` (on
/// [`ModelMetrics::now_ms`]), throttled by `metrics.timeout_log`: a slowed device drops at the
/// camera rate, and each line costs the worker thread (the Event Log write in the service) while
/// it is already behind. `Some(held back)` when it logged.
pub(super) fn warn_timed_out(
    metrics: &ModelMetrics,
    now_ms: u64,
    model: &str,
    request_id: &str,
    waited: Duration,
    timeout: Duration,
) -> Option<u64> {
    let held_back = metrics.timeout_log.allow(now_ms)?;
    warn!(
        model = %model,
        request_id = %request_id,
        waited_ms = millis_u64(waited),
        timeout_ms = millis_u64(timeout),
        similar_since_last_warning = held_back,
        "dropping request that waited longer than the request timeout (server overloaded): the \
         model serves slower than images arrive; lower the cameras' trigger rate or use a faster \
         device or model"
    );
    Some(held_back)
}

/// The bad-image warning of [`super::WorkerCtx::decode_failure`] at `now_ms`, throttled by
/// `metrics.decode_error_log`, with the request id and image name of the request that gets
/// through (`(request id, image name)`). `Some(held back)` when it logged.
pub(super) fn warn_decode_failure(
    metrics: &ModelMetrics,
    now_ms: u64,
    model: &str,
    (request_id, image): (&str, &str),
    e: &anyhow::Error,
) -> Option<u64> {
    let held_back = metrics.decode_error_log.allow(now_ms)?;
    warn!(
        model = %model,
        request_id = %request_id,
        image = %image,
        similar_since_last_warning = held_back,
        "detection failed: {e:#}"
    );
    Some(held_back)
}

/// [`effective_threshold`] of `min_confidence` over `configured`, labelled `source` unless the
/// request's value is what changed it ("request").
pub(super) fn threshold_with_source(
    min_confidence: f32,
    configured: f32,
    source: &crate::config::ThresholdSource,
) -> (f32, String) {
    let threshold = effective_threshold(min_confidence, configured);
    let label = if threshold == effective_threshold(0.0, configured) {
        source.label()
    } else {
        "request".to_string()
    };
    (threshold, label)
}

/// The one debug line per detection ("detection done"), built in `finish` and written there or,
/// for a verified request, by the verify lane with the verifier's outcome.
#[derive(Debug)]
pub(in crate::worker) struct DoneLine {
    pub(super) model: String,
    pub(super) device: String,
    pub(super) request_id: String,
    pub(super) routed_from: Option<String>,
    pub(super) verify_crop: bool,
    pub(super) image: String,
    pub(super) size: String,
    pub(super) scene: Scene,
    pub(super) luma: f64,
    pub(super) chroma: f64,
    pub(super) suppressed: String,
    /// The confidence threshold this request ran with.
    pub(super) threshold: f32,
    /// Where it came from: "profile for <device>", "model", "global" or "request"
    /// (`min_confidence`).
    pub(super) threshold_source: String,
    pub(super) slot: usize,
    pub(super) queue_ms: u64,
    pub(super) decode_ms: f64,
    pub(super) preprocess_ms: f64,
    pub(super) inference_ms: f64,
    pub(super) postprocess_ms: f64,
    /// Decode + preprocess + inference + postprocess (the verifier's time is added by the lane).
    pub(in crate::worker) process: Duration,
    pub(super) enqueued: Instant,
}

/// The verifier part of a [`DoneLine`].
#[derive(Debug)]
pub(in crate::worker) struct VerifyLog {
    pub(in crate::worker) verifier: String,
    pub(in crate::worker) ms: f64,
    /// "kept 1, rejected 2" (and the failure, e.g. "unverified 1 (timeout)").
    pub(in crate::worker) outcome: String,
}

impl DoneLine {
    /// The line of request `f`, answered by `model` on `device` from `slot`, with the threshold
    /// it ran with and the times of its stages.
    #[allow(
        clippy::too_many_arguments,
        reason = "a constructor: each argument is one of the line's sources, named"
    )]
    pub(super) fn new(
        model: &str,
        device: &str,
        f: &InFlight,
        slot: usize,
        threshold: f32,
        threshold_source: String,
        suppressed: &SuppressCounts,
        infer_d: Duration,
        post_d: Duration,
    ) -> Self {
        Self {
            model: model.to_string(),
            device: device.to_string(),
            request_id: f.meta.request_id.clone(),
            routed_from: f.meta.routed_from.clone(),
            verify_crop: f.meta.verify_crop,
            image: f.meta.image_name.clone(),
            size: format!("{}x{}", f.ctx.orig_w, f.ctx.orig_h),
            scene: f.stats.scene(),
            luma: f64::from(f.stats.mean_luma),
            chroma: f64::from(f.stats.chroma_spread.min(f.stats.tint_spread)),
            suppressed: suppressed_summary(suppressed),
            threshold,
            threshold_source,
            slot,
            queue_ms: millis_u64(f.submitted.saturating_duration_since(f.meta.enqueued)),
            decode_ms: f.decode.as_secs_f64() * 1e3,
            preprocess_ms: f.preprocess.as_secs_f64() * 1e3,
            inference_ms: infer_d.as_secs_f64() * 1e3,
            postprocess_ms: post_d.as_secs_f64() * 1e3,
            process: f.decode + f.preprocess + infer_d + post_d,
            enqueued: f.meta.enqueued,
        }
    }

    pub(in crate::worker) fn emit(
        &self,
        predictions: &[crate::api::Prediction],
        verify: Option<&VerifyLog>,
    ) {
        let process = self.process.as_secs_f64() * 1e3 + verify.map_or(0.0, |v| v.ms);
        debug!(
            model = %self.model,
            device = %self.device,
            request_id = %self.request_id,
            routed_from = self.routed_from.as_deref(),
            verify_crop = self.verify_crop.then_some(true),
            image = %self.image,
            size = %self.size,
            scene = %self.scene,
            luma = self.luma,
            chroma = self.chroma,
            count = predictions.len(),
            suppressed = %self.suppressed,
            threshold = crate::config::round_threshold_f64(self.threshold),
            threshold_source = %self.threshold_source,
            detections = %detections_summary(predictions),
            verifier = verify.map(|v| v.verifier.as_str()),
            verify = verify.map(|v| v.outcome.as_str()),
            verify_ms = verify.map(|v| v.ms),
            slot = self.slot,
            queue_ms = self.queue_ms,
            decode_ms = self.decode_ms,
            preprocess_ms = self.preprocess_ms,
            inference_ms = self.inference_ms,
            postprocess_ms = self.postprocess_ms,
            process_ms = process,
            round_trip_ms = self.enqueued.elapsed().as_secs_f64() * 1e3,
            "detection done"
        );
    }
}

impl From<super::super::PeerMiss> for RouteFallback {
    fn from(m: super::super::PeerMiss) -> Self {
        match m {
            super::super::PeerMiss::Unknown => RouteFallback::Unknown,
            super::super::PeerMiss::NotReady => RouteFallback::NotReady,
            super::super::PeerMiss::QueueFull => RouteFallback::QueueFull,
        }
    }
}

/// "not served", "not ready", ... for the fallback warning.
pub(super) fn fallback_text(reason: RouteFallback) -> &'static str {
    match reason {
        RouteFallback::Unknown => "not served (unknown name, disabled or removed)",
        RouteFallback::NotReady => "not ready (loading, lazy or failed)",
        RouteFallback::QueueFull => "busy (its queue is full)",
        RouteFallback::Stopped => "stopping (being reloaded)",
    }
}

/// What a detection found, for the log: `person 66%, car 91%` (response order), empty for none.
fn detections_summary(predictions: &[crate::api::Prediction]) -> String {
    predictions
        .iter()
        .map(|p| format!("{} {:.0}%", p.label, p.confidence * 100.0))
        .collect::<Vec<_>>()
        .join(", ")
}

/// "night_threshold 2, static 1" (empty when nothing was suppressed), for the request log.
fn suppressed_summary(c: &SuppressCounts) -> String {
    c.nonzero()
        .map(|(r, n)| format!("{} {n}", r.as_str()))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The `Failed` text of a model that could not be loaded on any of its devices.
pub(super) fn load_failure_message(e: &anyhow::Error) -> String {
    format!(
        "{e:#}; the model file may be damaged, of another family than configured, or need a \
         runtime that is not installed; check the log for each device's error, then fix \
         `family` / `device` or download the model again and save the config to reload it"
    )
}

#[cfg(test)]
mod tests;
