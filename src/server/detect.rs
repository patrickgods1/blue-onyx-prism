//! Detection endpoints: dispatch to the model workers and `custom/list`.
//!
//! Its parts:
//! - `upload`: a detection upload ([`Upload`]) read within its limits: the multipart parser, the
//!   bytes charged to the upload budget, and the discarding of a body nobody uses;
//! - `admit`: whether a request may start, under the in-flight cap ([`max_inflight`]), the fair
//!   share and its client's read limit, and the 503 of a refused one.
//!
//! This file has the handlers, what an admitted request goes through ([`dispatch`]), and the
//! size and time limits of an upload.

use super::AppState;
use crate::api::{VisionCustomListResponse, VisionDetectionRequest, VisionDetectionResponse};
use crate::metrics::{DropReason, Metrics, RejectReason};
use crate::startup::ModelState;
use crate::worker::WorkerHandle;
use axum::Json;
use axum::extract::rejection::PathRejection;
use axum::extract::{Path, State};
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use crossbeam_channel::TrySendError;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

mod admit;
mod upload;

#[cfg(test)]
pub(crate) use admit::BODY_READS_PER_PEER;
pub(super) use admit::max_inflight;
use admit::{admit, after_drain};
#[cfg(test)]
pub(crate) use upload::DISCARD_LIMIT;
use upload::discard_body;
pub(crate) use upload::drain_refused;
pub(super) use upload::{BodyError, Upload, parse_detection_body};

/// Maximum accepted request body (multipart image upload).
///
/// Worst-case memory of the detection routes: every admitted request may hold one full body, so
/// uploads would take `max_inflight × BODY_LIMIT` (see [`max_inflight`]; e.g. 64 × 32 MiB = 2 GiB
/// with the default cap, more with many models); the upload budget
/// ([`body_budget::UPLOAD_BUDGET`](super::body_budget::UPLOAD_BUDGET), 1 GiB, M7) caps the bytes
/// they hold together, plus, per preprocessing thread, one decoded frame of up to `max_image_pixels
/// × 3` bytes (RGB8) and its resized input tensor. Requests beyond the cap hold no in-flight slot:
/// their 503 waits only for a bounded discard that buffers nothing
/// ([`OVERLOAD_DRAINS`](upload::OVERLOAD_DRAINS)).
pub(crate) const BODY_LIMIT: usize = 32 * 1024 * 1024;

/// Added to the worker's request timeout while a handler waits for its reply, so the worker's
/// own "waited longer than the timeout" answer wins the race and reaches the client.
pub(crate) const RESPONSE_GRACE: Duration = Duration::from_millis(500);

/// Longest a detection request may take to deliver its multipart body; a slower (or stalled)
/// upload is answered with an error and its connection closed, releasing its in-flight slot.
///
/// A camera frame on a LAN arrives in milliseconds to a second. Every request holds one slot of
/// the in-flight cap while it reads, so this is how long a client that sends nothing can keep a
/// slot from a real camera: long enough for a loaded Wi-Fi link, short enough that a stalled
/// upload gives its slot back soon. It bounds the whole read, not the gap between chunks, or one
/// byte a second would never expire.
pub(crate) const MULTIPART_READ_TIMEOUT: Duration = Duration::from_secs(10);

/// Response header carrying the id of a detection request: the id the worker puts in its
/// per-request log line ([`crate::worker::WorkItem::DetectWithId`]) and the handler in its
/// debug line.
pub(crate) const REQUEST_ID_HEADER: &str = "x-request-id";

pub(super) use crate::worker::new_request_id;

/// `resp` with the [`REQUEST_ID_HEADER`] set to `id`.
fn with_request_id(mut resp: Response, id: &str) -> Response {
    if let Ok(v) = HeaderValue::from_str(id) {
        resp.headers_mut().insert(REQUEST_ID_HEADER, v);
    }
    resp
}

// ---------------------------------------------------------------------------------------------
// Detection endpoints

/// Header of a Test page upload through the API routes (`assets/test.js`): the image is no
/// camera's frame, so the request stays out of the dataset and its counts. Only an opt-out: a
/// client that sends it just leaves its own frames uncollected.
pub(super) const NO_COLLECT_HEADER: &str = "x-prism-no-collect";

fn no_collect(headers: &axum::http::HeaderMap) -> bool {
    headers.contains_key(NO_COLLECT_HEADER)
}

/// Who reads a detection answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Audience {
    /// Anyone the open routes serve: no internal reasons
    /// ([`VisionDetectionResponse::for_open_route`]).
    Open,
    /// A signed-in user or the API token (`/v1/test/detect`): the full text.
    SignedIn,
}

impl Audience {
    fn shown(self, resp: VisionDetectionResponse) -> VisionDetectionResponse {
        match self {
            Self::Open => resp.for_open_route(),
            Self::SignedIn => resp,
        }
    }
}

/// `POST /v1/vision/detection`, an open route.
pub(super) async fn detection_default(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    upload: Upload,
) -> Response {
    detect_default_for(Audience::Open, state, headers, upload).await
}

/// `POST /v1/vision/custom/{model}`, an open route.
pub(super) async fn detection_custom(
    State(state): State<Arc<AppState>>,
    model: Result<Path<String>, PathRejection>,
    headers: axum::http::HeaderMap,
    upload: Upload,
) -> Response {
    let model = match model {
        Ok(Path(m)) => m,
        Err(e) => {
            let why = "The model name in the URL is not valid UTF-8 text; check the model name in \
                       Blue Iris against /v1/vision/custom/list.";
            return unreadable_model(&state, upload, e.status(), why).await;
        }
    };
    detect_custom_for(Audience::Open, state, model, headers, upload).await
}

/// The answer to a detection request whose model name cannot be read, in the shape every detection
/// answer has. The request takes no in-flight slot; its upload is discarded first as a gate's refusal
/// does it ([`drain_refused`]), so that the client reads the answer rather than a reset.
pub(super) async fn unreadable_model(
    state: &AppState,
    upload: Upload,
    status: StatusCode,
    message: impl Into<String>,
) -> Response {
    drain_refused(&state.metrics, upload.request).await;
    let mut r = VisionDetectionResponse::error(message);
    r.command = "custom".into();
    with_request_id((status, Json(r)).into_response(), &new_request_id())
}

/// A detection on the default model, answered for `audience`.
pub(super) async fn detect_default_for(
    audience: Audience,
    state: Arc<AppState>,
    headers: axum::http::HeaderMap,
    mut upload: Upload,
) -> Response {
    let start = Instant::now();
    let id = new_request_id();
    // The permit covers the whole request: body read, queue wait and the worker's reply.
    let _permit = match admit(&state, "detect", &mut upload) {
        Ok(p) => p,
        Err(resp) => return after_drain(&state, upload, *resp, &id).await,
    };
    let Some(handle) = state.registry.default_model() else {
        discard_body(upload).await;
        let resp = Json(VisionDetectionResponse::error(
            "No default model: every model is disabled or none is configured; enable a model \
             on the Config page.",
        ));
        return with_request_id(resp.into_response(), &id);
    };
    let skip = no_collect(&headers);
    let (status, resp) = detect_on(&state, &handle, upload, start, "detect", &id, skip).await;
    with_request_id((status, Json(audience.shown(resp))).into_response(), &id)
}

/// A detection on `model`, answered for `audience`.
pub(super) async fn detect_custom_for(
    audience: Audience,
    state: Arc<AppState>,
    model: String,
    headers: axum::http::HeaderMap,
    mut upload: Upload,
) -> Response {
    let start = Instant::now();
    let id = new_request_id();
    let _permit = match admit(&state, "custom", &mut upload) {
        Ok(p) => p,
        Err(resp) => return after_drain(&state, upload, *resp, &id).await,
    };
    let Some(handle) = state.registry.by_name(&model) else {
        discard_body(upload).await;
        note_unknown_model(&state.metrics, state.metrics.now_ms(), &model, &id);
        let mut r = VisionDetectionResponse::error(format!(
            "Unknown model '{model}': it is not configured or not enabled; check the model \
             name in Blue Iris against /v1/vision/custom/list."
        ));
        r.command = "custom".into();
        return with_request_id(Json(r).into_response(), &id);
    };
    let skip = no_collect(&headers);
    let (status, resp) = detect_on(&state, &handle, upload, start, "custom", &id, skip).await;
    with_request_id((status, Json(audience.shown(resp))).into_response(), &id)
}

/// Parse the upload, counting a rejection.
async fn parse_counted(
    state: &AppState,
    upload: Upload,
    no_collect: bool,
) -> Result<VisionDetectionRequest, BodyError> {
    let peer = upload.peer;
    match parse_detection_body(upload).await {
        Ok((r, _)) => Ok(VisionDetectionRequest {
            no_collect,
            peer,
            ..r
        }),
        Err(e) => {
            e.record(state);
            Err(e)
        }
    }
}

/// A detection on `handle` and the answer's status (503 for an upload the budget refused, else
/// 200). When the model cannot take it now (compiling, failed, queue full) the answer is known
/// before the upload is needed: the body is discarded (bounded, see [`discard_body`]) instead of
/// buffered, and the request answered at once.
async fn detect_on(
    state: &AppState,
    handle: &WorkerHandle,
    upload: Upload,
    start: Instant,
    command: &str,
    request_id: &str,
    no_collect: bool,
) -> (StatusCode, VisionDetectionResponse) {
    // Counted here, not per inference: a failed model must not look like a silent Blue Iris.
    if !no_collect {
        crate::collect::metrics::METRICS.record_request();
    }
    if !matches!(handle.state.get(), ModelState::Ready) || handle.is_full() {
        handle.metrics.requests.fetch_add(1, Ordering::Relaxed);
        if let Some(early) = answer_without_inference(handle) {
            discard_body(upload).await;
            let resp = finish(state, handle, early, start, command, request_id);
            return (StatusCode::OK, resp);
        }
        // It became ready (or got room) meanwhile: serve it normally (the request is
        // already counted). An upload that does not parse is no request on the Ready path
        // ([`dispatch`] counts after the parse), so it is not one here either (QA-097).
        let (status, resp) = match parse_counted(state, upload, no_collect).await {
            Ok(r) => (
                StatusCode::OK,
                send_to_worker(handle, r, start, request_id).await,
            ),
            Err(e) => {
                handle.metrics.requests.fetch_sub(1, Ordering::Relaxed);
                (e.status, VisionDetectionResponse::error(e.message))
            }
        };
        return (
            status,
            finish(state, handle, resp, start, command, request_id),
        );
    }
    let (status, req) = match parse_counted(state, upload, no_collect).await {
        Ok(r) => (StatusCode::OK, Ok(r)),
        Err(e) => (e.status, Err(e.message)),
    };
    let resp = run_detection(state, handle, req, start, command, request_id).await;
    (status, resp)
}

/// Count a request for no enabled model and warn at most once per
/// [`crate::metrics::LOG_THROTTLE_INTERVAL`] at `now_ms` (on [`Metrics::now_ms`]): a camera
/// still calling a removed, renamed or disabled model sends one per frame. One throttle for
/// every name (the names are the client's text); the line that gets through names the latest
/// one, shortened and debug-escaped. True when this call logged.
fn note_unknown_model(metrics: &Metrics, now_ms: u64, model: &str, request_id: &str) -> bool {
    metrics.record_rejected(RejectReason::UnknownModel);
    let Some(held_back) = metrics.unknown_model_log.allow(now_ms) else {
        return false;
    };
    warn!(
        model = ?short(model),
        request_id = %request_id,
        similar_since_last_warning = held_back,
        "request for unknown model: it is not configured or not enabled; check the model name \
         in Blue Iris against /v1/vision/custom/list"
    );
    true
}

/// Longest client-chosen name written to the log.
const LOG_NAME_CHARS: usize = 64;

/// `s` cut to [`LOG_NAME_CHARS`] characters (with an ellipsis) for the log.
fn short(s: &str) -> String {
    let mut it = s.chars();
    let head: String = it.by_ref().take(LOG_NAME_CHARS).collect();
    if it.next().is_some() {
        format!("{head}\u{2026}")
    } else {
        head
    }
}

pub(super) async fn run_detection(
    state: &AppState,
    handle: &WorkerHandle,
    req: Result<VisionDetectionRequest, String>,
    start: Instant,
    command: &str,
    request_id: &str,
) -> VisionDetectionResponse {
    let resp = dispatch(handle, req, start, request_id).await;
    finish(state, handle, resp, start, command, request_id)
}

/// Stamp the command, round trip and GPU flag on `resp` (and record the round trip of a
/// successful detection); logs one debug line with the request id, model and timings.
fn finish(
    state: &AppState,
    handle: &WorkerHandle,
    mut resp: VisionDetectionResponse,
    start: Instant,
    command: &str,
    request_id: &str,
) -> VisionDetectionResponse {
    resp.command = command.to_string();
    resp.analysisRoundTripMs = i32::try_from(start.elapsed().as_millis()).unwrap_or(i32::MAX);
    if resp.success {
        handle
            .metrics
            .round_trip_ms
            .record(u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX));
    }
    resp.canUseGPU = state.registry.runtime_info.has_gpu;
    debug!(
        request_id,
        model = %handle.name,
        command,
        success = resp.success,
        count = resp.count,
        inference_ms = resp.inferenceMs,
        process_ms = resp.processMs,
        round_trip_ms = resp.analysisRoundTripMs,
        "detection answered"
    );
    resp
}

/// Count `req` on `handle`, answer it at once when the model cannot take it (compiling, failed,
/// queue full), else queue it on the worker and wait for the reply: what a detection request
/// goes through once its body is read. Also the benchmark's burst test's path
/// ([`crate::benchmark::burst`]), so a burst meets the same queue rules as Blue Iris.
pub(crate) async fn dispatch(
    handle: &WorkerHandle,
    req: Result<VisionDetectionRequest, String>,
    start: Instant,
    request_id: &str,
) -> VisionDetectionResponse {
    let req = match req {
        Ok(r) => r,
        Err(e) => return VisionDetectionResponse::error(e),
    };
    handle.metrics.requests.fetch_add(1, Ordering::Relaxed);
    if let Some(r) = answer_without_inference(handle) {
        return r;
    }
    send_to_worker(handle, req, start, request_id).await
}

/// The immediate answer (and its drop metric) when `handle` cannot take a request now: a
/// compiling model (a lazy one starts compiling), a failed one, or a full queue. `None` when
/// the request can be queued.
fn answer_without_inference(handle: &WorkerHandle) -> Option<VisionDetectionResponse> {
    let name = &handle.name;
    match handle.state.get() {
        ModelState::Ready => {}
        ModelState::Initializing => {
            // Never queued: a lazy model's first request starts its compile and every request
            // until it is ready is answered at once.
            if handle.trigger_load() {
                info!(model = %name, "first request: compiling lazy model");
            }
            // The worker names the candidate it compiles on; until it got that far, a lazy
            // model is headed for its planned device.
            let detail = handle.state.detail().or_else(|| {
                handle.lazy.then(|| {
                    format!(
                        "{} {}",
                        crate::worker::COMPILING_ON,
                        handle.planned_device_text()
                    )
                })
            });
            handle.metrics.record_drop(DropReason::Initializing);
            return Some(refused(
                DropReason::Initializing,
                crate::worker::initializing_message(name, detail.as_deref()),
            ));
        }
        ModelState::Failed(m) => {
            handle.metrics.record_drop(DropReason::Failed);
            // A stuck inference (worker::collect_watched) is reported with the worker's own
            // wording, not as a load failure.
            let text = crate::worker::failed_text(name, handle.is_stuck(), &m);
            return Some(VisionDetectionResponse {
                public: Some(text.public),
                ..refused(DropReason::Failed, text.full)
            });
        }
    }
    if handle.is_full() {
        // Throttled: under a sustained overload this would otherwise log (and, in the
        // service, write to the event log) one line per rejected request.
        if let Some(held_back) = handle.metrics.queue_full_log.allow(handle.metrics.now_ms()) {
            warn!(
                model = %name,
                queue = handle.queue_capacity(),
                similar_since_last_warning = held_back,
                "worker queue is full, server is overloaded; rejecting request"
            );
        }
        handle.metrics.record_drop(DropReason::QueueFull);
        return Some(refused(DropReason::QueueFull, "Worker queue is full"));
    }
    None
}

/// The error answer of a request refused for `reason`, the reason carried in
/// [`VisionDetectionResponse::dropped`] (never serialized: Blue Iris gets the same JSON) so
/// in-process callers (the benchmark's burst test, the verify lane) classify it without reading
/// the message.
fn refused(reason: DropReason, msg: impl Into<String>) -> VisionDetectionResponse {
    VisionDetectionResponse {
        dropped: Some(reason),
        ..VisionDetectionResponse::error(msg)
    }
}

/// Queue `req` on the worker and wait for its reply (request timeout plus [`RESPONSE_GRACE`]).
async fn send_to_worker(
    handle: &WorkerHandle,
    req: VisionDetectionRequest,
    start: Instant,
    request_id: &str,
) -> VisionDetectionResponse {
    let name = &handle.name;
    let (tx, rx) = tokio::sync::oneshot::channel();
    match handle
        .sender
        .try_send(crate::worker::WorkItem::DetectWithId(
            req,
            tx,
            start,
            request_id.to_string(),
        )) {
        Ok(()) => {}
        Err(TrySendError::Full(_)) => {
            handle.metrics.record_drop(DropReason::QueueFull);
            return refused(DropReason::QueueFull, "Worker queue is full");
        }
        Err(TrySendError::Disconnected(_)) => {
            handle.metrics.record_drop(DropReason::WorkerGone);
            return refused(
                DropReason::WorkerGone,
                format!("Model '{name}' worker is not running"),
            );
        }
    }

    match tokio::time::timeout(handle.request_timeout() + RESPONSE_GRACE, rx).await {
        Ok(Ok(r)) => r,
        Ok(Err(_)) => {
            // Throttled: a worker that ends drops every request still queued on it.
            if let Some(held_back) = handle
                .metrics
                .worker_gone_log
                .allow(handle.metrics.now_ms())
            {
                warn!(
                    model = %name,
                    similar_since_last_warning = held_back,
                    "worker dropped the request without replying"
                );
            }
            handle.metrics.record_drop(DropReason::WorkerGone);
            refused(DropReason::WorkerGone, "Worker dropped the request")
        }
        Err(_) => {
            // Throttled like the line above: a hung inference times out every queued request.
            if let Some(held_back) = handle
                .metrics
                .worker_gone_log
                .allow(handle.metrics.now_ms())
            {
                warn!(
                    model = %name,
                    similar_since_last_warning = held_back,
                    "timed out waiting for the worker"
                );
            }
            handle.metrics.record_drop(DropReason::Timeout);
            refused(DropReason::Timeout, "Operation timed out")
        }
    }
}

pub(super) async fn custom_list(
    State(state): State<Arc<AppState>>,
) -> Json<VisionCustomListResponse> {
    let reg = &state.registry;
    Json(VisionCustomListResponse {
        success: true,
        models: reg.names(),
        moduleId: crate::MODULE_ID.to_string(),
        moduleName: crate::MODULE_NAME.to_string(),
        command: "list".to_string(),
        statusData: None,
        inferenceDevice: reg
            .default_model()
            .map(|w| w.execution_provider())
            .unwrap_or_default(),
        analysisRoundTripMs: 0,
        processedBy: crate::PROCESSED_BY.to_string(),
        timestampUTC: chrono::Utc::now().to_rfc3339(),
    })
}

#[cfg(test)]
mod tests;
