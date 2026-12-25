//! From a work item to a request of the pipeline: a lazy load, the bookkeeping of a request
//! ([`Meta`]), its job for the prep pool, and what comes back from it. A night / IR frame goes on
//! to the model's `night_model` from here ([`WorkerCtx::route`]), or stays when that model cannot
//! take it. A request that waited longer than its timeout is dropped ([`WorkerCtx::timed_out`]).

use super::super::pipeline::{Job, Meta, Pipeline, Stage};
use super::super::{
    Decoded, ORDER_TARGET, Purpose, Reply, WorkItem, WorkerHandle, initializing_message,
    loaded_provider, millis_u64, new_request_id,
};
use super::log::{fallback_text, warn_decode_failure, warn_timed_out};
use super::{Engine, WorkerCtx};
use crate::api::VisionDetectionResponse;
use crate::image_stats::Scene;
use crate::metrics::{DropReason, RouteFallback};
use crate::prep::{PrepInput, PrepJob, PrepPool, Prepared};
use crate::startup::ModelState;
use anyhow::Result;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{debug, trace, warn};

impl WorkerCtx {
    /// Handle one work item: a lazy load, or a detection request that enters the pipeline (or
    /// is answered at once when the model is not loaded).
    pub(super) fn accept(
        &self,
        item: WorkItem,
        engine: &mut Option<Engine>,
        p: &mut Pipeline,
        prep: &PrepPool,
    ) {
        let name = &self.cfg.name;
        let (meta, input) = match item {
            WorkItem::Load => {
                if engine.is_none() && !matches!(self.state.get(), ModelState::Failed(_)) {
                    // Lazy model: compile now; requests meanwhile are answered
                    // "initializing" by the server.
                    *engine = self.try_load();
                    if let Some(e) = engine.as_ref() {
                        p.resize(e.backend.slots());
                    }
                }
                return;
            }
            WorkItem::Detect(req, reply, enqueued) => {
                self.intake(req, Reply::Client(reply), enqueued, new_request_id())
            }
            WorkItem::DetectWithId(req, reply, enqueued, id) => {
                self.intake(req, Reply::Client(reply), enqueued, id)
            }
            WorkItem::DetectDecoded(d) => self.intake_decoded(*d),
        };
        let Some(eng) = engine.as_ref() else {
            // Only reachable for a lazy model (between the server's trigger and the state
            // update) or after a failed load: answer at once, never block.
            let (reason, (msg, public)) = match self.state.get() {
                ModelState::Failed(_) => (DropReason::Failed, self.unavailable_message()),
                _ => (
                    DropReason::Initializing,
                    (
                        initializing_message(name, self.state.detail().as_deref()),
                        None,
                    ),
                ),
            };
            self.metrics.record_drop(reason);
            let _ = meta.reply.send(VisionDetectionResponse {
                dropped: Some(reason),
                public,
                ..self.error_response(msg, 0, 0)
            });
            return;
        };
        trace!(
            target: ORDER_TARGET,
            model = %name,
            image = %meta.image_name,
            request_id = %meta.request_id,
            "accepted"
        );
        let (input, keep_image) = match input {
            // The decoded frame is forwarded when the night model takes it, and cropped for
            // the verifier.
            Input::Bytes(b) => (
                PrepInput::Encoded(b),
                meta.live.save_image_path.is_some() || may_route(&meta) || may_verify(&meta),
            ),
            // A forwarded frame: prepared on the pool like an upload, with this model's own
            // modes for the sender's scene statistics (its original frame, never the sender's
            // enhanced copy).
            Input::Decoded { img, stats, decode } => (
                PrepInput::Decoded { img, stats, decode },
                (meta.live.save_image_path.is_some() && !meta.verify_crop) || may_verify(&meta),
            ),
        };
        let stage = if let Some(resp) = self.timed_out(&meta) {
            Stage::Answer(resp)
        } else {
            let (tx, rx) = crossbeam_channel::bounded(1);
            let job = PrepJob {
                input,
                spec: eng.spec,
                keep: keep_image.then_some(self.frames()),
                preprocess: meta.live.preprocess,
                reply: tx,
            };
            match prep.submit(job) {
                Ok(()) => Stage::Prep(rx),
                Err(e) => Stage::Answer(self.failure(&meta, &eng.provider, &e)),
            }
        };
        p.pending.push_back(Job { meta, stage });
    }

    /// The bookkeeping of a request from the HTTP layer (live settings as of now).
    fn intake(
        &self,
        req: crate::api::VisionDetectionRequest,
        reply: Reply,
        enqueued: Instant,
        request_id: String,
    ) -> (Meta, Input) {
        let live = self.cfg.live.load_full();
        let original = (live.collect.enabled && !req.no_collect).then(|| req.image_data.clone());
        // The reference copy of `save_ref_image` is the upload itself (see `save`).
        let upload =
            (live.save_ref_image && live.save_image_path.is_some()).then(|| req.image_data.clone());
        let meta = Meta {
            reply,
            enqueued,
            image_name: req.image_name,
            min_confidence: req.min_confidence,
            live,
            request_id,
            budget: None,
            forwardable: true,
            routed_from: None,
            verify_crop: false,
            original,
            upload,
            peer: req.peer,
        };
        (meta, Input::Bytes(req.image_data))
    }

    /// The bookkeeping of a request another worker forwarded with its decoded image: this
    /// model's live settings, the sender's deadline, never forwarded again.
    fn intake_decoded(&self, d: Decoded) -> (Meta, Input) {
        let Decoded {
            img,
            stats,
            image_name,
            min_confidence,
            request_id,
            enqueued,
            deadline,
            decode,
            reply,
            from,
            purpose,
            original,
            upload,
            peer,
        } = d;
        let meta = Meta {
            reply,
            enqueued,
            image_name,
            min_confidence,
            live: self.cfg.live.load_full(),
            request_id,
            budget: Some(deadline.saturating_duration_since(enqueued)),
            forwardable: false,
            routed_from: Some(from),
            verify_crop: purpose == Purpose::Verify,
            original: original.filter(|_| purpose == Purpose::NightModel),
            upload: upload.filter(|_| purpose == Purpose::NightModel),
            peer,
        };
        (meta, Input::Decoded { img, stats, decode })
    }

    /// Night model switch for the request at the head of `pending` (decoded, a night / IR
    /// frame, `night_model` set, not tried before): hand its decoded image to the night model's
    /// worker when that one is ready and has room. None: forwarded (the night worker answers
    /// it); `Some(job)`: run it here (a fallback is counted and warned about, throttled). Never
    /// blocks: the send is a `try_send`, so two workers can never wait on each other.
    pub(super) fn route(&self, mut job: Job) -> Option<Job> {
        job.meta.forwardable = false;
        let Some(night) = job.meta.live.night_model.clone() else {
            return Some(job);
        };
        let Job { meta, stage } = job;
        let mut prepared = match stage {
            Stage::Ready(p) => p,
            stage => return Some(Job { meta, stage }),
        };
        let scene = prepared.stats.scene();
        let late = meta.enqueued.elapsed() > meta.timeout();
        let img = match prepared.img.take() {
            // Day frame, or already too late (answered as a drop in its turn).
            Some(img) if scene != Scene::Day && !late => img,
            img => {
                // Kept for routing only: drop it unless this model saves or verifies.
                prepared.img =
                    img.filter(|_| meta.live.save_image_path.is_some() || may_verify(&meta));
                return Some(Job {
                    meta,
                    stage: Stage::Ready(prepared),
                });
            }
        };
        let target = match self.night_target(&night) {
            Ok(h) => h,
            Err(reason) => {
                return Some(self.fall_back(meta, prepared, img, &night, reason));
            }
        };
        let log_id = meta.request_id.clone();
        let log_image = meta.image_name.clone();
        let deadline = meta.enqueued + meta.timeout();
        let Meta {
            reply,
            enqueued,
            image_name,
            min_confidence,
            live,
            request_id,
            budget,
            original,
            upload,
            peer,
            ..
        } = meta;
        let decoded = Decoded {
            img,
            stats: prepared.stats,
            image_name,
            min_confidence,
            request_id,
            enqueued,
            deadline,
            decode: prepared.decode,
            reply,
            from: self.cfg.name.clone(),
            purpose: Purpose::NightModel,
            original,
            upload,
            peer,
        };
        let (back, reason) = match target
            .sender
            .try_send(WorkItem::DetectDecoded(Box::new(decoded)))
        {
            Ok(()) => {
                self.metrics.record_night_routed();
                // The primary's line of this request; the night model logs its own
                // "detection done" with the same request id.
                debug!(
                    model = %self.cfg.name,
                    routed_to = %target.name,
                    request_id = %log_id,
                    image = %log_image,
                    scene = %scene,
                    luma = f64::from(prepared.stats.mean_luma),
                    chroma = f64::from(prepared.stats.chroma_spread.min(prepared.stats.tint_spread)),
                    elapsed_ms = millis_u64(enqueued.elapsed()),
                    decode_ms = prepared.decode.as_secs_f64() * 1e3,
                    "detection routed to the night model"
                );
                return None;
            }
            Err(crossbeam_channel::TrySendError::Full(i)) => (i, RouteFallback::QueueFull),
            Err(crossbeam_channel::TrySendError::Disconnected(i)) => (i, RouteFallback::Stopped),
        };
        let WorkItem::DetectDecoded(d) = back else {
            // Not reachable (the item sent is the item returned); nothing to answer then.
            return None;
        };
        let d = *d;
        let meta = Meta {
            reply: d.reply,
            enqueued: d.enqueued,
            image_name: d.image_name,
            min_confidence: d.min_confidence,
            live,
            request_id: d.request_id,
            budget,
            forwardable: false,
            routed_from: None,
            verify_crop: false,
            original: d.original,
            upload: d.upload,
            peer: d.peer,
        };
        Some(self.fall_back(meta, prepared, d.img, &night, reason))
    }

    /// The served, ready worker of `night` with room for one more request, or why not (a lazy
    /// night model is asked to compile).
    fn night_target(&self, night: &str) -> std::result::Result<Arc<WorkerHandle>, RouteFallback> {
        Ok(self.cfg.peers.ready(night, &self.cfg.name)?)
    }

    /// Run a night / IR frame here after all: count and warn (throttled), and put the decoded
    /// image back when this model saves images.
    fn fall_back(
        &self,
        meta: Meta,
        mut prepared: Prepared,
        img: super::super::frames::Kept,
        night: &str,
        reason: RouteFallback,
    ) -> Job {
        self.metrics.record_night_fallback(reason);
        if let Some(held_back) = self.metrics.night_fallback_log.allow(self.metrics.now_ms()) {
            warn!(
                model = %self.cfg.name,
                night_model = %night,
                reason = reason.as_str(),
                request_id = %meta.request_id,
                similar_since_last_warning = held_back,
                "night / IR frame runs on this model: its night_model is {}; check that model \
                 on the Models card (enabled, loaded) or clear night_model",
                fallback_text(reason)
            );
        }
        if meta.live.save_image_path.is_some() || may_verify(&meta) {
            prepared.img = Some(img);
        }
        Job {
            meta,
            stage: Stage::Ready(prepared),
        }
    }

    /// The drop answer when `meta` waited longer than the request timeout.
    pub(super) fn timed_out(&self, meta: &Meta) -> Option<VisionDetectionResponse> {
        let waited = meta.enqueued.elapsed();
        let timeout = meta.timeout();
        if waited <= timeout {
            return None;
        }
        self.metrics.record_drop(DropReason::Timeout);
        warn_timed_out(
            &self.metrics,
            self.metrics.now_ms(),
            &self.cfg.name,
            &meta.request_id,
            waited,
            timeout,
        );
        Some(VisionDetectionResponse {
            dropped: Some(DropReason::Timeout),
            ..self.error_response(
                format!(
                    "Request dropped: waited {} ms in queue (timeout {} ms)",
                    waited.as_millis(),
                    timeout.as_millis()
                ),
                0,
                0,
            )
        })
    }

    /// [`Self::failure`] for an image that could not be decoded or was refused by its size:
    /// counted, and warned at most once per [`crate::metrics::LOG_THROTTLE_INTERVAL`] (bad input
    /// never marks the model broken, so nothing else stops a camera that sends broken frames
    /// from logging one line per frame). The line that gets through keeps the request id and the
    /// image name, so the camera can still be found. The reason is about the client's own image,
    /// so open routes give it.
    fn decode_failure(
        &self,
        meta: &Meta,
        provider: &str,
        e: &anyhow::Error,
    ) -> VisionDetectionResponse {
        self.metrics.record_decode_error();
        warn_decode_failure(
            &self.metrics,
            self.metrics.now_ms(),
            &self.cfg.name,
            (&meta.request_id, &meta.image_name),
            e,
        );
        self.failure_answer(provider, e)
    }

    /// The stage of a request whose prep reply arrived.
    pub(super) fn prep_stage(
        &self,
        r: Result<Result<Prepared>, crossbeam_channel::RecvError>,
        meta: &Meta,
    ) -> Stage {
        let provider = loaded_provider(&self.device).unwrap_or_default();
        match r {
            Ok(Ok(prepared)) => {
                if prepared.not_kept && frame_needed(meta, prepared.stats.scene()) {
                    super::super::frames::note_not_kept(
                        &self.cfg.name,
                        &meta.request_id,
                        self.frames(),
                    );
                }
                Stage::Ready(prepared)
            }
            Ok(Err(e)) => Stage::Answer(self.decode_failure(meta, &provider, &e)),
            Err(_) => Stage::Answer(self.failure(
                meta,
                &provider,
                &anyhow::anyhow!("the preprocessing thread stopped"),
            )),
        }
    }
}

/// What a request brings: the encoded image (HTTP), or a frame another worker decoded.
enum Input {
    Bytes(bytes::Bytes),
    Decoded {
        img: super::super::frames::Kept,
        stats: crate::image_stats::ImageStats,
        decode: Duration,
    },
}

/// Whether the decoded frame of `meta`, of `scene`, was needed after preprocessing: to save the
/// image, for the verifier, or for the night model (a night / IR frame only; a day frame is kept
/// for routing only until its scene is known).
fn frame_needed(meta: &Meta, scene: Scene) -> bool {
    (meta.live.save_image_path.is_some() && !meta.verify_crop)
        || may_verify(meta)
        || (scene != Scene::Day && may_route(meta))
}

/// True while `meta` may still go to the model's night model (it has one, the request came
/// from the HTTP layer and was not tried yet).
pub(super) fn may_route(meta: &Meta) -> bool {
    meta.forwardable && meta.live.night_model.is_some()
}

/// True when `meta`'s answer may go through the verifier cascade (`verify` is set and it is
/// not itself a verifier check); whether it does depends on the scene and the candidates.
pub(super) fn may_verify(meta: &Meta) -> bool {
    !meta.verify_crop && meta.live.verify.is_some()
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
