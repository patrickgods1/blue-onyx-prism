//! From a finished inference to the answer ([`WorkerCtx::finish`]): collect, postprocess at the
//! request's threshold, the night / IR filters and the static memory, then the reply, and after it
//! the collector and the image saver. A request with verifier candidates goes to the verify lane
//! instead ([`WorkerCtx::hand_off`]), which is started on first use and, after a failed start,
//! tried again only after [`VERIFY_SPAWN_BACKOFF`].

use super::super::pipeline::InFlight;
use super::super::save::{self, After, SaveJob};
use super::super::verify::{Lane, LaneCtx, Pending};
use super::super::watch::collect_watched;
use super::super::{millis_u64, ms};
use super::intake::may_verify;
use super::log::{DoneLine, threshold_with_source};
use super::{Engine, WorkerCtx, outputs_degenerate};
use crate::api::VisionDetectionResponse;
use crate::image_stats::Scene;
use crate::model::PostParams;
use crate::model::filters::{SuppressCounts, SuppressReason};
use anyhow::Result;
use std::cell::RefCell;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::warn;

impl WorkerCtx {
    /// The night / IR rules ([`crate::model::filters::apply`]), then the static-box memory, on
    /// one request's detections; adds what each removed to `counts`, and the removed boxes
    /// with their reasons to `removed` when given (dataset collector).
    fn filter_detections(
        &self,
        dets: Vec<crate::model::Detection>,
        f: &InFlight,
        scene: Scene,
        live: &super::super::LiveSettings,
        counts: &mut SuppressCounts,
        mut removed: Option<&mut Vec<(crate::model::Detection, SuppressReason)>>,
    ) -> Vec<crate::model::Detection> {
        let (w, h) = (f.ctx.orig_w, f.ctx.orig_h);
        let (dets, c) = crate::model::filters::apply_recording(
            dets,
            &self.cfg.classes,
            w,
            h,
            scene,
            &live.filters,
            removed.as_deref_mut(),
        );
        *counts = c;
        let st = &live.static_suppression;
        let mut memory = self.static_memory.borrow_mut();
        if !st.enabled && memory.keys() == 0 {
            return dets;
        }
        let key = crate::static_memory::memory_key(
            &crate::static_memory::camera_key(&self.cfg.name, &f.meta.image_name, w, h),
            f.meta.peer,
        );
        let before = removed.as_ref().map(|_| dets.clone());
        let (dets, n) = memory.apply(&key, dets, &self.cfg.classes, st, Instant::now());
        counts.add(SuppressReason::Static, n);
        if let (Some(v), Some(before)) = (removed, before)
            && n > 0
        {
            v.extend(super::super::collect::removed_by_static(&before, &dets));
        }
        dets
    }

    /// Collect `slot`'s finished inference, postprocess on this thread and reply. A request
    /// with verifier candidates is handed to the verify lane instead ([`super::super::verify`]),
    /// which replies once the verifier answered (or the request's deadline passed): this
    /// thread never waits for another model.
    ///
    /// Stages, in this order: threshold, collector record, collect, postprocess (+ filters),
    /// health, the done line, then the response: handed to the verify lane (which replies),
    /// or replied here, then the collector and the image saver get the frame.
    pub(super) fn finish(&self, eng: &mut Engine, slot: usize, f: InFlight) {
        let name = &self.cfg.name;
        let infer_d = f
            .done
            .unwrap_or_else(Instant::now)
            .saturating_duration_since(f.submitted);
        let t = Instant::now();
        let live = f.meta.live.clone();
        let (threshold, threshold_source) = request_threshold(&eng.device, &f);
        // Dataset collector: the record of this request (None: collection off). With the
        // `near_threshold` bucket on, postprocessing runs `margin` below the threshold and the
        // boxes under it are only recorded: greedy NMS and its caps keep the highest scores,
        // so the boxes at or above the threshold are exactly those of a run at the threshold.
        let near_margin = live
            .collect
            .wants_below_threshold()
            .then(|| live.collect.buckets.near_margin());
        let mut collect_job = super::super::collect::Job::start(
            &f.meta,
            &crate::collect::DraftInput {
                model: name,
                device: &eng.device,
                request_id: &f.meta.request_id,
                routed_from: f.meta.routed_from.as_deref(),
                image_name: &f.meta.image_name,
                stats: f.stats,
                width: f.ctx.orig_w,
                height: f.ctx.orig_h,
                threshold,
                near_margin,
                peer: f.meta.peer,
            },
        );
        let params = PostParams {
            confidence_threshold: post_threshold(
                threshold,
                near_margin.filter(|_| collect_job.is_some()),
            ),
            nms_iou: live.nms_iou,
        };
        let collected = self.collect_outputs(eng, slot, &f);
        let Post {
            result,
            degenerate,
            suppressed,
        } = self.postprocess(
            eng,
            slot,
            &f,
            collected,
            &params,
            threshold,
            collect_job.as_mut(),
        );
        self.metrics.record_suppressed(&suppressed);
        self.note_health(eng, result.as_ref().err(), degenerate);
        let post_d = t.elapsed();
        let line = DoneLine::new(
            name,
            &eng.device,
            &f,
            slot,
            threshold,
            threshold_source,
            &suppressed,
            infer_d,
            post_d,
        );
        let process_d = line.process;
        let (scene, crop) = (line.scene, line.verify_crop);
        let InFlight {
            meta,
            img,
            ctx,
            stats,
            ..
        } = f;
        // The annotated image, drawn, encoded and written after the reply ([`save`]).
        let mut save_job = None;
        let resp = match result {
            Ok(predictions) => {
                self.metrics.inference_ms.record(millis_u64(infer_d));
                let resp = self.success_response(eng, predictions, infer_d, process_d);
                let plan = match (&live.verify, may_verify(&meta)) {
                    (Some(cfg), true) => {
                        crate::verify::plan(&resp.predictions, ctx.orig_w, ctx.orig_h, scene, cfg)
                    }
                    _ => crate::verify::Plan::default(),
                };
                if !plan.is_empty() {
                    let deadline = meta.enqueued + meta.timeout();
                    let pending = Box::new(Pending {
                        reply: meta.reply,
                        resp,
                        img,
                        stats,
                        plan,
                        live,
                        request_id: meta.request_id,
                        image_name: meta.image_name,
                        enqueued: meta.enqueued,
                        deadline,
                        handed_off: Instant::now(),
                        line,
                        collect: collect_job.take(),
                        upload: meta.upload,
                    });
                    self.hand_off(pending);
                    return;
                }
                self.metrics.process_ms.record(millis_u64(process_d));
                line.emit(&resp.predictions, None);
                if !crop {
                    save_job = SaveJob::for_answer(
                        name,
                        &live,
                        &meta.image_name,
                        img,
                        &resp.predictions,
                        meta.upload.as_ref(),
                    );
                }
                resp
            }
            Err(e) => {
                collect_job = None;
                warn!(
                    model = %name,
                    device = %eng.device,
                    request_id = %meta.request_id,
                    image = %meta.image_name,
                    inference_ms = infer_d.as_secs_f64() * 1e3,
                    process_ms = process_d.as_secs_f64() * 1e3,
                    round_trip_ms = meta.enqueued.elapsed().as_secs_f64() * 1e3,
                    "detection failed: {e:#}"
                );
                let mut r = self.error_response(format!("{e:#}"), ms(infer_d), ms(process_d));
                r.executionProvider = eng.provider.clone();
                r.public = Some(self.public_failure());
                r
            }
        };
        // The collector and the image saver get the frame after the reply went out (each a
        // `try_send`, never waits).
        let after = After {
            collect: collect_job.map(|job| (job, resp.predictions.clone())),
            save: save_job,
        };
        self.reply(meta, resp);
        after.run(self.saver().as_deref());
    }

    /// `slot`'s finished outputs: under the stuck watchdog (the request's timeout) when no
    /// completion arrived in time ([`InFlight::overdue`]). A dead session marks the model.
    fn collect_outputs(
        &self,
        eng: &mut Engine,
        slot: usize,
        f: &InFlight,
    ) -> Result<Vec<crate::model::NamedOutput>> {
        let collected = if f.overdue {
            let watch = self.stuck_watch(eng);
            let limit = f.meta.timeout();
            collect_watched(&watch, limit, || eng.backend.collect(slot))
        } else {
            eng.backend.collect(slot)
        };
        if let Err(e) = &collected {
            self.mark_if_dead(eng, f.submitted, e);
        }
        collected
    }

    /// The family's postprocess of `collected` at `params` (the slot's buffers go back to the
    /// backend), then the request's predictions: a verifier check's raw detections in the crop
    /// (see `Purpose::Verify`), else the night / IR rules, the static memory and the object
    /// filter. With `collect_job`, the boxes under `threshold` and the ones the filters removed
    /// go to its record.
    #[allow(
        clippy::too_many_arguments,
        reason = "one stage of `finish`: each argument is one of its inputs, named"
    )]
    fn postprocess(
        &self,
        eng: &mut Engine,
        slot: usize,
        f: &InFlight,
        collected: Result<Vec<crate::model::NamedOutput>>,
        params: &PostParams,
        threshold: f32,
        collect_job: Option<&mut super::super::collect::Job>,
    ) -> Post {
        let live = &f.meta.live;
        let scene = f.stats.scene();
        let mut degenerate = false;
        let mut suppressed = SuppressCounts::default();
        let result = collected.and_then(|outs| {
            degenerate = outputs_degenerate(&outs);
            let dets = eng.family.postprocess(&outs, &f.ctx, params);
            eng.backend.recycle(slot, outs);
            let dets = dets?;
            if f.meta.verify_crop {
                // A verifier check: the raw detections in the crop (see `Purpose::Verify`).
                return Ok(crate::model::to_predictions(
                    &dets,
                    &f.ctx,
                    &self.cfg.classes,
                    None,
                ));
            }
            let dets = match collect_job {
                Some(job) => {
                    let (raw, below): (Vec<_>, Vec<_>) =
                        dets.into_iter().partition(|d| d.score >= threshold);
                    let mut removed = Vec::new();
                    let kept = self.filter_detections(
                        raw.clone(),
                        f,
                        scene,
                        live,
                        &mut suppressed,
                        Some(&mut removed),
                    );
                    job.draft
                        .set_detections(&raw, &below, &removed, &self.cfg.classes);
                    kept
                }
                None => self.filter_detections(dets, f, scene, live, &mut suppressed, None),
            };
            let filter = (!live.object_filter.is_empty()).then_some(live.object_filter.as_slice());
            Ok(crate::model::to_predictions(
                &dets,
                &f.ctx,
                &self.cfg.classes,
                filter,
            ))
        });
        Post {
            result,
            degenerate,
            suppressed,
        }
    }

    /// The answer to a request that found `predictions`.
    fn success_response(
        &self,
        eng: &Engine,
        predictions: Vec<crate::api::Prediction>,
        infer_d: Duration,
        process_d: Duration,
    ) -> VisionDetectionResponse {
        VisionDetectionResponse {
            success: true,
            message: format!("Found {} objects", predictions.len()),
            error: None,
            count: i32::try_from(predictions.len()).unwrap_or(i32::MAX),
            predictions,
            command: "detect".into(),
            moduleId: crate::MODULE_ID.to_string(),
            executionProvider: eng.provider.clone(),
            canUseGPU: self.cfg.can_use_gpu,
            inferenceMs: ms(infer_d),
            processMs: ms(process_d),
            analysisRoundTripMs: 0,
            dropped: None,
            public: None,
        }
    }

    /// The budget this worker's kept frames are charged to: a test's
    /// ([`super::super::TestFaults::frames`]), else [`super::super::frames::FRAMES`].
    #[cfg(test)]
    pub(super) fn frames(&self) -> &'static crate::server::body_budget::UploadBudget {
        self.cfg
            .faults
            .frames
            .unwrap_or(&super::super::frames::FRAMES)
    }

    /// The budget this worker's kept frames are charged to: [`super::super::frames::FRAMES`].
    #[cfg(not(test))]
    #[allow(
        clippy::unused_self,
        reason = "the test build reads the worker's faults"
    )]
    pub(super) fn frames(&self) -> &'static crate::server::body_budget::UploadBudget {
        &super::super::frames::FRAMES
    }

    /// The image saver of this worker: a test's ([`super::super::TestFaults::saver`]), else None (the
    /// process-wide one).
    #[cfg(test)]
    fn saver(&self) -> Option<Arc<save::Saver>> {
        self.cfg.faults.saver.clone()
    }

    /// The image saver of this worker: None, the process-wide one.
    #[cfg(not(test))]
    #[allow(
        clippy::unused_self,
        reason = "the test build reads the worker's faults"
    )]
    fn saver(&self) -> Option<Arc<save::Saver>> {
        None
    }

    /// Give a request with verifier candidates to the verify lane (started on first use). If
    /// the lane cannot run, the request is answered here with its candidates unverified.
    fn hand_off(&self, pending: Box<Pending>) {
        let mut lane = self.verify_lane.borrow_mut();
        let now = Instant::now();
        if lane.is_none() && VERIFY_SPAWN.with_borrow_mut(|b| b.may_try(now)) {
            match Lane::spawn(self.lane_ctx()) {
                Ok(l) => {
                    *lane = Some(l);
                    VERIFY_SPAWN.with_borrow_mut(SpawnBackoff::started);
                }
                Err(e) => {
                    let skipped = VERIFY_SPAWN.with_borrow_mut(|b| b.failed(now));
                    warn!(
                        model = %self.cfg.name,
                        similar_since_last_warning = skipped,
                        "could not start the verifier thread ({e}); answering unverified and \
                         trying again in {} s; the system is out of threads or memory",
                        VERIFY_SPAWN_BACKOFF.as_secs()
                    );
                }
            }
        }
        let pending = match lane.as_ref() {
            Some(l) => match l.submit(pending) {
                Ok(()) => return,
                Err(p) => p,
            },
            None => pending,
        };
        super::super::verify::complete_unverified(
            &self.lane_ctx(),
            pending,
            super::super::verify::Failure::Stopped,
        );
    }

    /// What the verify lane needs of this worker.
    fn lane_ctx(&self) -> LaneCtx {
        LaneCtx {
            name: self.cfg.name.clone(),
            metrics: self.metrics.clone(),
            peers: self.cfg.peers.clone(),
            saver: self.saver(),
            frames: self.frames(),
        }
    }
}

/// Least time between two tries to start a worker's verify lane after one failed: a failed
/// start means the system is out of threads or memory, and trying (and warning) on every
/// verified request would only add load on the worker thread.
const VERIFY_SPAWN_BACKOFF: Duration = Duration::from_secs(10);

/// When a worker may try to start its verify lane again after a failed start, and how many
/// requests went unverified without a try meanwhile (reported by the next failure's warning).
#[derive(Debug, Default)]
struct SpawnBackoff {
    /// No try before this (None: try now).
    next: Option<Instant>,
    skipped: u64,
}

impl SpawnBackoff {
    const fn new() -> Self {
        Self {
            next: None,
            skipped: 0,
        }
    }

    /// Whether a start may be tried at `now` (a refusal is counted).
    fn may_try(&mut self, now: Instant) -> bool {
        if self.next.is_some_and(|n| now < n) {
            self.skipped = self.skipped.saturating_add(1);
            return false;
        }
        true
    }

    /// The try at `now` failed: none again for [`VERIFY_SPAWN_BACKOFF`]. The requests skipped
    /// since the last failure.
    fn failed(&mut self, now: Instant) -> u64 {
        self.next = now.checked_add(VERIFY_SPAWN_BACKOFF);
        std::mem::take(&mut self.skipped)
    }

    /// A start succeeded: forget earlier failures.
    fn started(&mut self) {
        *self = Self::new();
    }
}

thread_local! {
    /// The verify lane's start backoff of the worker on this thread. Per thread because the lane
    /// slot ([`WorkerCtx::verify_lane`]) is: one worker thread per model, and a reload starts a
    /// new thread with a fresh backoff.
    static VERIFY_SPAWN: RefCell<SpawnBackoff> = const { RefCell::new(SpawnBackoff::new()) };
}

/// Request `f`'s confidence threshold on `device` (the one the model loaded on) and where it
/// came from, for the done line: the profile for that device (`auto` and a fallback included),
/// else the model's / global value, or on a night / IR frame the model's `night_threshold`; a
/// request's `min_confidence` wins over all of them.
fn request_threshold(device: &str, f: &InFlight) -> (f32, String) {
    let (configured, source) = f.meta.live.threshold_for_scene(device, f.stats.scene());
    threshold_with_source(f.min_confidence(), configured, &source)
}

/// The confidence threshold postprocessing runs at: `threshold`, or `below` under it (never
/// under [`crate::model::nms::MIN_CONFIDENCE_FLOOR`]) while the collector records the boxes
/// just below the threshold (`near_threshold` bucket).
fn post_threshold(threshold: f32, below: Option<f32>) -> f32 {
    match below {
        Some(m) => (threshold - m).max(crate::model::nms::MIN_CONFIDENCE_FLOOR),
        None => threshold,
    }
}

/// What postprocessing one request gave ([`WorkerCtx::postprocess`]).
#[derive(Debug)]
struct Post {
    /// The predictions to answer with, or why there are none.
    result: Result<Vec<crate::api::Prediction>>,
    /// No output held a finite non-zero value ([`outputs_degenerate`]; health).
    degenerate: bool,
    /// What the night / IR rules and the static memory removed.
    suppressed: SuppressCounts,
}

#[cfg(test)]
mod tests;
