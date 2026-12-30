//! The worker thread's run loop ([`WorkerCtx::run`]): load (compile + warm-up on each device
//! candidate), then a `Select`-driven state machine over the work channel, the prep reply of the
//! oldest request and the backend's completions. Invariants: requests are answered in arrival
//! order; nothing is left in flight when the loop ends (shutdown aborts, then answers every
//! queued request); postprocessing runs on this thread. Decode and preprocessing (forwarded
//! frames included) run on the prep pool, the annotated-image save on the `image-save` thread
//! after the reply ([`super::save`]).
//!
//! Stop: the worker's token is checked by the load too ([`load::LoadStopped`]): between candidates,
//! before asking the serving copy for room, while waiting for the runtimes lock, after the
//! compile and in slices during the warm-up. A compile in progress cannot be interrupted; its
//! result is dropped unused. A panic anywhere on the thread is contained
//! ([`WorkerCtx::run_contained`]): the model becomes `Failed` (the supervisor reloads it) and its
//! load gate opens, so the models after it still load.
//!
//! Its parts:
//! - `log`: the "detection done" line ([`DoneLine`]), the throttled warnings, the failure texts;
//! - `load`: the wait for downloads, the walk over the device candidates, compile and warm-up;
//! - `intake`: a work item becomes a request of the pipeline, or goes on to the night model;
//! - `slots`: requests into free inference slots, replies in order, the model's health and what
//!   counts against it;
//! - `finish`: the threshold of a request; its finished inference becomes the answer, or goes to
//!   the verify lane.
//!
//! This file holds the loop itself, what the parts share ([`WorkerCtx`], [`Engine`],
//! [`Abandoned`], the reapers, the frame budget) and the answers to requests that get no result.

use super::pipeline::{Done, Job, Meta, Pipeline, Stage};
use super::reap::Reapers;
use super::verify::Lane;
use super::{
    LoadGate, ORDER_TARGET, POLL, Reply, WorkItem, WorkerConfig, failed_text, loaded_provider,
};
use crate::api::VisionDetectionResponse;
use crate::backend::hang::BLOCKED_AFTER;
use crate::backend::plan::Better;
use crate::backend::{Backend, Completion, DeviceInfo, Runtimes};
use crate::metrics::ModelMetrics;
use crate::model::Family;
use crate::prep::{PrepPool, PrepSpec, Prepared};
use crate::startup::{ModelState, StateHandle};
use crate::static_memory::StaticMemory;
use anyhow::Result;
use crossbeam_channel::{Receiver, Select, TryRecvError};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, trace, warn};

mod finish;
mod intake;
mod load;
mod log;
mod slots;

use intake::may_route;
pub(super) use log::{DoneLine, VerifyLog};
#[cfg(test)]
pub(super) use slots::session_dead;

/// Model state owned by the worker thread after a successful load.
struct Engine {
    backend: Backend,
    family: Box<dyn Family>,
    /// Geometry the prep pool preprocesses this model's images for.
    spec: PrepSpec,
    /// This model's use of its tensor length in the shared prep pool: when the last engine of
    /// that length drops, the pool frees those buffers ([`crate::prep::TensorPool::hold_length`]).
    _tensors: Option<crate::prep::LengthHold>,
    provider: String,
    /// Canonical spec of the device it loaded on ("openvino:gpu"), for logs.
    device: String,
}

/// A backend given up on: stops what still runs on it, then frees it. Both wait for the device,
/// so this goes to a reaper thread ([`Reapers::hand_off`]), never dropped on a worker thread.
struct Abandoned(Backend);

impl Drop for Abandoned {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// What woke the worker.
enum Event {
    Work(Result<WorkItem, crossbeam_channel::RecvError>),
    Prep(Result<Result<Prepared>, crossbeam_channel::RecvError>),
    Done(Result<Completion, crossbeam_channel::RecvError>),
    Tick,
}

pub(super) struct WorkerCtx {
    pub(super) runtimes: Arc<Mutex<Runtimes>>,
    pub(super) cfg: WorkerConfig,
    pub(super) metrics: Arc<ModelMetrics>,
    pub(super) state: StateHandle,
    pub(super) device: Arc<RwLock<Option<DeviceInfo>>>,
    pub(super) soft_capacity: Arc<AtomicUsize>,
    pub(super) gate: LoadGate,
    pub(super) load_started: Arc<AtomicBool>,
    /// Shared with [`super::WorkerHandle::is_stuck`].
    pub(super) stuck: Arc<AtomicBool>,
    /// Shared with [`super::WorkerHandle::better`].
    pub(super) better: Arc<Mutex<Option<Better>>>,
    pub(super) shutdown: CancellationToken,
    /// Inferences in a row that returned an error (see [`MAX_CONSECUTIVE_ERRORS`]).
    pub(super) consecutive_errors: Cell<u32>,
    /// Inferences in a row whose outputs were degenerate (see [`slots::outputs_degenerate`]).
    pub(super) consecutive_degenerate: Cell<u32>,
    /// Static-box memory of this model (kept across live-settings swaps; a reload starts a new
    /// worker and so an empty memory).
    pub(super) static_memory: RefCell<StaticMemory>,
    /// The verifier-cascade continuation thread (started on the first verification; see
    /// [`super::verify`]).
    pub(super) verify_lane: RefCell<Option<Lane>>,
}

/// Inference errors in a row after which the model counts as broken (a reset GPU makes every
/// later `run` fail with the same CUDA / DirectML error; a single failure is per request).
pub(crate) const MAX_CONSECUTIVE_ERRORS: u32 = 5;
/// Inferences in a row with [`slots::outputs_degenerate`] outputs after which the model counts as
/// broken (a reset device can hand back unwritten buffers without an error: "no objects"
/// forever). Camera frames never produce that many all-zero raw outputs in a row.
pub(crate) const MAX_CONSECUTIVE_DEGENERATE: u32 = 25;

/// Opens the worker's [`LoadGate`] whatever happens to its thread, and turns a panic into a
/// `Failed` model ([`WorkerCtx::run_contained`]). Without it a panic while loading left the gate
/// closed, so every later model in config order waited for ever, and a panic while serving left
/// the model `Ready` with no thread behind its channel.
struct Contained {
    name: String,
    gate: LoadGate,
    state: StateHandle,
    stuck: Arc<AtomicBool>,
}

impl Contained {
    /// The thread panicked with `message`: `Failed`, and marked stuck so the supervisor reloads
    /// the model on its backoff (`supervisor::Status::Stuck`); its thread has ended, so the
    /// registry's joins of a stuck worker return at once.
    fn crashed(&self, message: &str) {
        let msg = format!(
            "worker thread panicked: {message}; this is a bug (the panic and its location are \
             in the log); the model is reloaded automatically, please report the log"
        );
        error!(model = %self.name, "{msg}");
        self.stuck.store(true, Ordering::Release);
        self.state.set(ModelState::Failed(msg));
    }
}

impl Drop for Contained {
    fn drop(&mut self) {
        if std::thread::panicking() {
            // Only reachable when the panic escaped `catch_unwind` (a panicking payload drop).
            self.crashed("a panic while unwinding");
        }
        self.gate.open();
    }
}

/// The text of a panic payload (`panic!` gives a `&str` or a `String`).
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    crate::panic::payload_message(payload).to_string()
}

impl WorkerCtx {
    /// [`Self::run`] with its panics contained: the model becomes `Failed` (and is reloaded by
    /// the supervisor) and its [`LoadGate`] opens, so the models after it still load.
    ///
    /// `AssertUnwindSafe` holds because nothing the closure owns is used after a panic: the
    /// context, the receiver and the engine drop while unwinding (aborting what is in flight,
    /// dropping the replies, so their clients get an error at once). What other threads see
    /// afterwards is only the state, the stuck flag and the gate, set here, plus metrics
    /// (atomics) and locks that every reader takes with poison recovery (`crate::sync`).
    pub(super) fn run_contained(self, rx: Receiver<WorkItem>, after: Option<LoadGate>) {
        let guard = Contained {
            name: self.cfg.name.clone(),
            gate: self.gate.clone(),
            state: self.state.clone(),
            stuck: self.stuck.clone(),
        };
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            self.run(rx, after);
        }));
        if let Err(payload) = ran {
            guard.crashed(&panic_text(payload.as_ref()));
        }
    }

    pub(super) fn run(mut self, rx: Receiver<WorkItem>, after: Option<LoadGate>) {
        let name = self.cfg.name.clone();
        if let Some(wait) = self.cfg.wait.take() {
            // Do not hold up the models after this one while downloading.
            self.gate.open();
            if !self.wait_for_downloads(&wait) {
                return;
            }
            if self.cfg.classes.is_empty() {
                let classes = self.cfg.model.classes.clone();
                match crate::model::classes::resolve_class_names(
                    &self.cfg.model.path,
                    classes.as_deref(),
                ) {
                    Ok(c) => self.cfg.classes = c,
                    Err(e) => {
                        let msg = format!(
                            "{e:#}; the classes file is missing or not a YOLO-style `names:` \
                             list or map; fix or remove `classes` for this model and save the \
                             config"
                        );
                        error!(model = %name, "{msg}");
                        self.state.set(ModelState::Failed(msg));
                        return;
                    }
                }
            }
        } else if let Some(prev) = after
            && !prev.wait(&self.shutdown)
        {
            self.gate.open();
            return;
        }

        let mut engine: Option<Engine> = None;
        if self.cfg.lazy {
            info!(model = %name, "lazy model: compiling on first request");
            self.gate.open();
        } else {
            engine = self.try_load();
            self.gate.open();
        }

        let prep = self.cfg.prep.clone().unwrap_or_else(|| PrepPool::new(1));
        let mut p = Pipeline::default();
        if let Some(e) = &engine {
            p.resize(e.backend.slots());
        }
        let tick = crossbeam_channel::tick(POLL);
        let mut closed = false;
        loop {
            if self.shutdown.is_cancelled() {
                break;
            }
            // Everything that can happen without waiting.
            loop {
                let mut progressed = false;
                if let Some(eng) = engine.as_mut() {
                    while let Ok(c) = eng.backend.completions().try_recv() {
                        progressed |= p.complete(c);
                    }
                    progressed |= self.reply_front(eng, &mut p);
                    progressed |= self.fill_slots(eng, &mut p);
                }
                if engine.is_some() && self.stuck.load(Ordering::Acquire) {
                    // The stuck inference came back with an error (or the session died): stop
                    // using the engine; requests are answered with the Failed state from now on.
                    // It goes now, not when this thread exits: a dead device must not be held
                    // while the replacement loads (D3D12 shares one device per adapter, CUDA
                    // keeps its context), and freeing it waits for what is still in flight.
                    self.abandon(engine.take(), &p);
                    self.fail_pipeline(&mut p);
                    progressed = true;
                }
                while !closed && self.has_room(engine.as_ref(), &p, &prep) {
                    match rx.try_recv() {
                        Ok(item) => {
                            self.accept(item, &mut engine, &mut p, &prep);
                            progressed = true;
                        }
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => closed = true,
                    }
                }
                if !progressed || self.shutdown.is_cancelled() {
                    break;
                }
            }
            if self.shutdown.is_cancelled() || (closed && p.is_empty()) {
                break;
            }

            // Wait for whatever can move the pipeline next.
            let event = {
                let mut sel = Select::new();
                let i_work =
                    (!closed && self.has_room(engine.as_ref(), &p, &prep)).then(|| sel.recv(&rx));
                // The head's prep reply is awaited while a slot is free, or (no slot free) when
                // it may be forwarded to the night model, which needs no slot here.
                let head_prep = match p.pending.front() {
                    Some(Job {
                        stage: Stage::Prep(r),
                        meta,
                    }) if p.slots.iter().any(Option::is_none) || may_route(meta) => Some(r),
                    _ => None,
                };
                let i_prep = head_prep.map(|r| sel.recv(r));
                let done_rx = engine.as_ref().map(|e| e.backend.completions());
                let i_done = done_rx.filter(|_| p.busy()).map(|r| sel.recv(r));
                let i_tick = sel.recv(&tick);
                let op = sel.select();
                let i = op.index();
                if Some(i) == i_work {
                    Event::Work(op.recv(&rx))
                } else if Some(i) == i_prep
                    && let Some(r) = head_prep
                {
                    Event::Prep(op.recv(r))
                } else if Some(i) == i_done
                    && let Some(r) = done_rx
                {
                    Event::Done(op.recv(r))
                } else {
                    debug_assert_eq!(i, i_tick);
                    let _ = op.recv(&tick);
                    Event::Tick
                }
            };
            match event {
                Event::Work(Ok(item)) => self.accept(item, &mut engine, &mut p, &prep),
                Event::Work(Err(_)) => closed = true,
                Event::Prep(r) => {
                    if let Some(job) = p.pending.front_mut() {
                        job.stage = self.prep_stage(r, &job.meta);
                    }
                }
                Event::Done(Ok(c)) => {
                    p.complete(c);
                }
                Event::Done(Err(_)) => {}
                Event::Tick => self.unstick(&mut p),
            }
        }
        // Lives until the engine is freed: see below.
        let call = Arc::new(());
        if self.stuck.load(Ordering::Acquire) {
            // Stopping these inferences waits for the device that hung.
            self.abandon(engine.take(), &p);
        } else if let Some(eng) = engine.as_mut()
            && p.busy()
        {
            // Never leave an inference running past the worker (shutdown). On a device that
            // does not answer this can block for good, before the watchdog of a collect ever
            // looked: marked, so the device is not tried again meanwhile. No reaper: whoever
            // stopped the worker waits for a device that does answer.
            let since = p.oldest_running().unwrap_or_else(Instant::now);
            let alive = Arc::downgrade(&call);
            let hangs = self.reapers().hangs();
            hangs.mark(&eng.device, since, since + BLOCKED_AFTER, alive);
            eng.backend.abort();
        }
        self.answer_remaining(p, &rx);
        // Answers the verifications still waiting (unverified) and joins the lane thread.
        drop(self.verify_lane.borrow_mut().take());
        // Before the mark ends: an ONNX Runtime backend whose session still hangs marks the device
        // itself, but only once it has given that session up.
        drop(engine);
        drop(call);
        info!(model = %name, "worker exiting");
    }

    /// Hand `engine` to a reaper thread (see [`Abandoned`]). `p` holds what may still run on it:
    /// the device has not answered since the oldest of those started.
    fn abandon(&self, engine: Option<Engine>, p: &Pipeline) {
        if let Some(e) = engine {
            let since = p.oldest_running().unwrap_or_else(Instant::now);
            self.reapers().hand_off(
                &self.cfg.name,
                &e.device,
                since,
                since + BLOCKED_AFTER,
                Abandoned(e.backend),
            );
        }
    }

    /// The process's reapers and hang marks (a test's own, [`super::TestFaults::reapers`]).
    fn reapers(&self) -> &'static Reapers {
        #[cfg(test)]
        if let Some(r) = self.cfg.faults.reapers {
            return r;
        }
        super::reap::reapers()
    }

    /// The budget this worker's kept frames are charged to: a test's
    /// ([`super::TestFaults::frames`]), else [`super::frames::FRAMES`].
    #[cfg(test)]
    fn frames(&self) -> &'static crate::server::body_budget::UploadBudget {
        self.cfg.faults.frames.unwrap_or(&super::frames::FRAMES)
    }

    /// The budget this worker's kept frames are charged to: [`super::frames::FRAMES`].
    #[cfg(not(test))]
    #[allow(
        clippy::unused_self,
        reason = "the test build reads the worker's faults"
    )]
    fn frames(&self) -> &'static crate::server::body_budget::UploadBudget {
        &super::frames::FRAMES
    }

    /// Shutdown: answer every request still in the pipeline or queued in the channel at once
    /// (instead of letting its HTTP handler wait for the request timeout).
    fn answer_remaining(&self, p: Pipeline, rx: &Receiver<WorkItem>) {
        let msg = format!("Model '{}' is shutting down", self.cfg.name);
        self.answer_all(p, &msg, None);
        while let Ok(item) = rx.try_recv() {
            let reply = match item {
                WorkItem::Detect(_, reply, _) | WorkItem::DetectWithId(_, reply, _, _) => {
                    Reply::Client(reply)
                }
                WorkItem::DetectDecoded(d) => d.reply,
                WorkItem::Load => continue,
            };
            let _ = reply.send(self.error_response(msg.clone(), 0, 0));
        }
    }

    /// Answer every request in the pipeline with `msg` at once (`public`: what an open route
    /// says instead).
    fn answer_all(&self, p: Pipeline, msg: &str, public: Option<&str>) {
        let mut metas: Vec<Meta> = Vec::new();
        for d in p.order {
            match d {
                Done::Slot(_) => {}
                Done::Answer(a) => metas.push(a.0),
            }
        }
        metas.extend(p.slots.into_iter().flatten().map(|f| f.meta));
        metas.extend(p.pending.into_iter().map(|j| j.meta));
        for m in metas {
            let _ = m.reply.send(VisionDetectionResponse {
                public: public.map(str::to_string),
                ..self.error_response(msg.to_string(), 0, 0)
            });
        }
    }

    /// The engine was parked as stuck: answer the requests in the pipeline with the model's
    /// `Failed` text now instead of letting them time out.
    fn fail_pipeline(&self, p: &mut Pipeline) {
        let (msg, public) = self.unavailable_message();
        self.answer_all(std::mem::take(p), &msg, public.as_deref());
    }

    /// The answer of a failed model ([`failed_text`]) and what an open route says instead (None:
    /// the same).
    fn unavailable_message(&self) -> (String, Option<String>) {
        let name = &self.cfg.name;
        match self.state.get() {
            ModelState::Failed(msg) => {
                let text = failed_text(name, self.stuck.load(Ordering::Acquire), &msg);
                (text.full, Some(text.public))
            }
            _ => (format!("Model '{name}' is unavailable"), None),
        }
    }

    /// Another request may enter preprocessing: always while not loaded (answered at once),
    /// else while fewer than slots + pool threads (at most 4) wait.
    fn has_room(&self, engine: Option<&Engine>, p: &Pipeline, prep: &PrepPool) -> bool {
        match engine {
            None => true,
            Some(_) => p.pending.len() < p.slots.len() + prep.threads().clamp(1, 4),
        }
    }

    /// The error answer for a request that failed before inference for a reason of the server's
    /// own (no preprocessing thread); open routes do not give the reason.
    fn failure(&self, meta: &Meta, provider: &str, e: &anyhow::Error) -> VisionDetectionResponse {
        warn!(
            model = %self.cfg.name,
            request_id = %meta.request_id,
            image = %meta.image_name,
            "detection failed: {e:#}"
        );
        VisionDetectionResponse {
            public: Some(self.public_failure()),
            ..self.failure_answer(provider, e)
        }
    }

    /// What an open route says of a request that failed here for an internal reason.
    fn public_failure(&self) -> String {
        format!(
            "Detection failed on model '{}'; the server's log says why",
            self.cfg.name
        )
    }

    /// The answer of [`Self::failure`] and [`Self::decode_failure`].
    fn failure_answer(&self, provider: &str, e: &anyhow::Error) -> VisionDetectionResponse {
        let mut r = self.error_response(format!("{e:#}"), 0, 0);
        r.executionProvider = provider.to_string();
        r
    }

    fn reply(&self, meta: Meta, resp: VisionDetectionResponse) {
        send_reply(&self.cfg.name, &meta.image_name, meta.reply, resp);
    }

    fn error_response(
        &self,
        msg: String,
        inference_ms: i32,
        process_ms: i32,
    ) -> VisionDetectionResponse {
        let provider = loaded_provider(&self.device).unwrap_or_default();
        VisionDetectionResponse {
            command: "detect".into(),
            executionProvider: provider,
            canUseGPU: self.cfg.can_use_gpu,
            inferenceMs: inference_ms,
            processMs: process_ms,
            ..VisionDetectionResponse::error(msg)
        }
    }
}

/// Answer `reply` with `resp` for the request of `image_name` (model `model`): the
/// [`ORDER_TARGET`] "replied" trace (`tests/pipeline.rs` checks FIFO order with it), then the
/// send; a client that went away is only logged at debug level. The worker and its verify lane
/// both answer through here.
pub(super) fn send_reply(
    model: &str,
    image_name: &str,
    reply: Reply,
    resp: VisionDetectionResponse,
) {
    trace!(
        target: ORDER_TARGET,
        model = %model,
        image = %image_name,
        success = resp.success,
        "replied"
    );
    if !reply.send(resp) {
        debug!(model = %model, "client went away before the response was sent");
    }
}

#[cfg(test)]
mod tests;
