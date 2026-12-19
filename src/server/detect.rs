//! Detection endpoints: multipart parsing, dispatch to the model workers, `custom/list`.

use super::AppState;
use super::body_budget::{self, UploadBudget};
use crate::api::{VisionCustomListResponse, VisionDetectionRequest, VisionDetectionResponse};
use crate::metrics::{BodyReadPermit, DropReason, InflightPermit, Metrics, Refused, RejectReason};
use crate::startup::ModelState;
use crate::worker::WorkerHandle;
use axum::Json;
use axum::body::Body;
use axum::extract::multipart::{MultipartError, MultipartRejection};
use axum::extract::{ConnectInfo, FromRequest, Multipart, Path, Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use bytes::BytesMut;
use crossbeam_channel::TrySendError;
use futures_util::StreamExt;
use std::collections::HashMap;
use std::convert::Infallible;
use std::net::{IpAddr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

/// Maximum accepted request body (multipart image upload).
///
/// Worst-case memory of the detection routes: every admitted request may hold one full body,
/// so uploads would take `max_inflight × BODY_LIMIT` (see [`max_inflight`]; e.g. 64 × 32 MiB
/// = 2 GiB with the default cap, more with many models); the upload budget
/// ([`body_budget::UPLOAD_BUDGET`], 1 GiB, M7) caps the bytes they hold together, plus, per
/// preprocessing thread, one decoded frame of up to `max_image_pixels × 3` bytes (RGB8) and its
/// resized input tensor. Requests beyond the cap hold no in-flight slot: their 503 waits only for
/// a bounded discard that buffers nothing ([`OVERLOAD_DRAINS`]).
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

/// Uploads one peer may have being read at once, whatever the in-flight cap. Blue Iris is one
/// address sending every camera's frames, so this has to cover a burst of many cameras firing
/// together; a real read is over in milliseconds, so only stalled or very slow senders stay
/// here for long. It caps reads, never a client's requests in flight: a frame queued or being
/// inferred holds no read slot.
pub(crate) const BODY_READS_PER_PEER: usize = 32;

/// Server-wide in-flight cap used when the models report no queue capacity (none loaded yet,
/// all failed): requests answered without inference still hold their upload while it is read.
pub(crate) const DEFAULT_MAX_INFLIGHT: usize = 64;

/// Added to the sum of the models' queue capacities to form the in-flight cap: requests being
/// inferred (out of the queue), waiting for an early answer, or reading their body.
pub(crate) const INFLIGHT_MARGIN: usize = 16;

/// Most of an unwanted body (a request answered before its upload is needed: unknown model,
/// failed or compiling model, full queue) read and thrown away, chunk by chunk (nothing is
/// buffered, so this costs bandwidth, not memory). It equals [`BODY_LIMIT`] on purpose: a body
/// left unread makes hyper close the connection after the answer, and closing a socket with
/// unread upload data can reset it before the client reads the answer; a pooling client (Blue
/// Iris, reqwest) then also fails its next request on that connection.
pub(crate) const DISCARD_LIMIT: usize = BODY_LIMIT;

/// Longest spent discarding an unwanted body (see [`DISCARD_LIMIT`]); after it the body is left
/// unread and the connection closes.
pub(crate) const DISCARD_TIMEOUT: Duration = MULTIPART_READ_TIMEOUT;

/// Overload answers that may be waiting for their upload to be discarded, server-wide. A 503 is
/// worth an upload's bytes only because of what a closed socket costs (see [`DISCARD_LIMIT`]), so
/// this is small: a real upload is thrown away in milliseconds, and a burst over the cap still
/// fits through a few slots. Past it the 503 goes out at once and the connection closes, which is
/// no worse than without a drain, so a client that stalls in all of them holds at most this many
/// sockets for [`DISCARD_TIMEOUT`] and takes nothing from anyone else: a drain holds no in-flight
/// slot and no read slot of a real peer.
pub(crate) const OVERLOAD_DRAINS: usize = 8;

/// Key of [`OVERLOAD_DRAINS`] in the metrics' count of uploads being read: `::` is no address a
/// TCP peer can have, so no client shares it.
const DRAIN_POOL: IpAddr = IpAddr::V6(Ipv6Addr::UNSPECIFIED);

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

/// Why a detection body could not be used: the answer text and the metric reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BodyError {
    pub(super) reason: RejectReason,
    pub(super) message: String,
    /// The answer's status: 503 when the server-wide upload budget was full
    /// ([`body_budget`]), else 200 with the error in the body (CodeProject.AI's shape).
    pub(super) status: StatusCode,
}

impl BodyError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            reason: RejectReason::BadRequest,
            message: message.into(),
            status: StatusCode::OK,
        }
    }

    /// The upload budget had no room for the next chunk of `budget`.
    fn over_budget(budget: &UploadBudget) -> Self {
        Self {
            reason: body_budget::REJECT_REASON,
            message: budget_message(budget),
            status: StatusCode::SERVICE_UNAVAILABLE,
        }
    }

    /// From a multipart read error: too large (the body limit) or malformed.
    fn from_multipart(e: &MultipartError, what: &str) -> Self {
        if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
            Self {
                reason: RejectReason::BodyTooLarge,
                message: format!(
                    "The upload is larger than the {} MiB limit; send a smaller image \
                     (e.g. a JPEG of the camera frame).",
                    BODY_LIMIT / (1024 * 1024)
                ),
                status: StatusCode::OK,
            }
        } else {
            Self::bad_request(format!(
                "{what}: {}; the upload was cut off or is not valid multipart/form-data, \
                 resend the image as the multipart field 'image'.",
                e.body_text()
            ))
        }
    }

    /// Count this rejection in the server metrics.
    pub(super) fn record(&self, state: &AppState) {
        if self.status == StatusCode::SERVICE_UNAVAILABLE {
            note_over_budget(&state.metrics, &body_budget::UPLOADS);
        } else {
            state.metrics.record_rejected(self.reason);
        }
    }
}

/// The answer text of a request refused by the upload budget.
fn budget_message(budget: &UploadBudget) -> String {
    format!(
        "Server is overloaded: uploads being handled already hold {} MiB of memory, the limit; \
         clients send more or larger images than the models can serve, so retry later or send \
         smaller images.",
        budget.limit() / (1024 * 1024)
    )
}

/// A detection upload, not touched yet: the request is kept whole so a body nobody needs can be
/// discarded byte by byte, whatever it holds (SV-13: a body left unread makes hyper close the
/// connection, and a pooling client then fails its next request on it).
pub(super) struct Upload {
    request: Request,
    /// Who sends it (`serve_on` adds the address to every request).
    peer: Option<IpAddr>,
    /// The peer's read slot ([`admit`]): lives as long as the upload, so it goes back the moment
    /// the body is read or given up on, while the in-flight permit stays with the request.
    read_slot: Option<BodyReadPermit>,
    /// The budget its bytes are charged to ([`body_budget::UPLOADS`]; tests give their own).
    budget: &'static UploadBudget,
    /// The server's metrics, set by [`admit`]: an upload refused by the budget part way is
    /// discarded under one of the [`OVERLOAD_DRAINS`] slots, like a refusal at admission.
    drains: Option<Arc<Metrics>>,
}

struct NotMultipart {
    rejection: MultipartRejection,
    body: Body,
}

impl<S: Send + Sync> FromRequest<S> for Upload {
    type Rejection = Infallible;

    async fn from_request(req: Request, _: &S) -> Result<Self, Self::Rejection> {
        let peer = req
            .extensions()
            .get::<ConnectInfo<SocketAddr>>()
            .map(|c| c.0.ip());
        Ok(Self {
            request: req,
            peer,
            read_slot: None,
            budget: &body_budget::UPLOADS,
            drains: None,
        })
    }
}

/// The multipart stream of `req`, or (not multipart/form-data) the rejection and the unread body,
/// kept so it can be discarded before the answer. Every byte the parser receives is charged to
/// `wire` first ([`Wire`]).
async fn multipart_stream(req: Request, wire: &Arc<Wire>) -> Result<Multipart, NotMultipart> {
    let (parts, body) = req.into_parts();
    // `Multipart` rejects only on the content type: probe it on a body-less request so a
    // rejected body stays here to be drained.
    let mut probe = Request::new(Body::empty());
    if let Some(ct) = parts.headers.get(header::CONTENT_TYPE) {
        probe.headers_mut().insert(header::CONTENT_TYPE, ct.clone());
    }
    if let Err(rejection) = Multipart::from_request(probe, &()).await {
        return Err(NotMultipart { rejection, body });
    }
    let body = Body::from_stream(charged_stream(body, wire.clone()));
    Multipart::from_request(Request::from_parts(parts, body), &())
        .await
        .map_err(|rejection| NotMultipart {
            rejection,
            body: Body::empty(),
        })
}

/// `body`'s chunks, each charged to `wire` before the parser gets it. A chunk the budget has no
/// room for is not passed on: the rest of the body is read and dropped (at most [`DISCARD_LIMIT`]
/// bytes, nothing buffered) when one of the [`OVERLOAD_DRAINS`] slots is free, so the connection
/// stays usable, and the stream then ends with [`OverBudget`]; with every drain slot taken it ends
/// at once (hyper closes the connection after the answer). The caller's read deadline bounds the
/// drain.
fn charged_stream(
    body: Body,
    wire: Arc<Wire>,
) -> impl futures_util::Stream<Item = Result<bytes::Bytes, axum::Error>> + Send {
    futures_util::stream::unfold(
        (body.into_data_stream(), wire, false),
        |(mut inner, wire, done)| async move {
            if done {
                return None;
            }
            match inner.next().await? {
                Err(e) => Some((Err(e), (inner, wire, true))),
                Ok(chunk) if wire.take(chunk.len()) => Some((Ok(chunk), (inner, wire, false))),
                Ok(_) => {
                    let slot = wire
                        .drains
                        .as_ref()
                        .and_then(|m| m.try_begin_body_read(DRAIN_POOL, OVERLOAD_DRAINS));
                    if let Some(_slot) = slot {
                        let mut seen = 0usize;
                        while let Some(Ok(c)) = inner.next().await {
                            seen = seen.saturating_add(c.len());
                            if seen > DISCARD_LIMIT {
                                break;
                            }
                        }
                    }
                    Some((Err(axum::Error::new(OverBudget)), (inner, wire, true)))
                }
            }
        },
    )
}

/// The error the charged body stream ends with when [`Wire`]'s budget has no room for a chunk.
#[derive(Debug)]
struct OverBudget;

impl std::fmt::Display for OverBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the upload budget is full")
    }
}

impl std::error::Error for OverBudget {}

/// The bytes the multipart parser holds that no field has handed out yet: a part's headers (held
/// until their blank line arrives, up to the body limit, so a client could park megabytes there
/// outside the image's charge), the boundaries, and data not read yet. Every chunk of the body is
/// charged here as it enters the parser ([`multipart_stream`]); a field chunk read out moves its
/// bytes to the image's charge ([`read_charged`]) or gives them back (text and skipped fields,
/// [`Wire::release`]). What is left (headers, boundaries) goes back when the parser drops. A chunk
/// the budget has no room for ends the body with [`OverBudget`] and marks the wire refused, so the
/// parser's error becomes the budget's 503 ([`Wire::error`]).
struct Wire {
    charge: std::sync::Mutex<body_budget::Charge>,
    refused: std::sync::atomic::AtomicBool,
    /// The server's metrics, whose [`OVERLOAD_DRAINS`] slots a refused body is drained under
    /// ([`charged_stream`]; None: never drained).
    drains: Option<Arc<Metrics>>,
    /// Set while the rest of a refused upload is thrown away: its chunks are dropped as they are
    /// read, so they are let through uncharged ([`discard_rest`]).
    discarding: std::sync::atomic::AtomicBool,
}

impl Wire {
    fn new(budget: &'static UploadBudget, drains: Option<Arc<Metrics>>) -> Arc<Self> {
        Arc::new(Self {
            charge: std::sync::Mutex::new(budget.charge()),
            refused: std::sync::atomic::AtomicBool::new(false),
            drains,
            discarding: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Charge `n` bytes entering the parser; false (and marked refused) when they do not fit.
    fn take(&self, n: usize) -> bool {
        use crate::sync::LockExt as _;
        if self.discarding.load(Ordering::Acquire) || self.charge.lock_recover().add(n) {
            return true;
        }
        self.refused.store(true, Ordering::Release);
        false
    }

    /// `n` bytes of a field were read out of the parser and are dropped (or charged elsewhere):
    /// give them back.
    fn release(&self, n: usize) {
        use crate::sync::LockExt as _;
        self.charge.lock_recover().release(n);
    }

    /// Move up to `n` of the parser's charged bytes into `to` (no budget change); how many moved.
    fn move_into(&self, to: &mut body_budget::Charge, n: usize) -> usize {
        use crate::sync::LockExt as _;
        self.charge.lock_recover().move_into(to, n)
    }

    /// Whether the budget refused a chunk of this body.
    fn refused(&self) -> bool {
        self.refused.load(Ordering::Acquire)
    }

    /// The [`BodyError`] of a multipart read error: the budget's 503 when this wire refused a
    /// chunk (counted in `budget`'s own count), else [`BodyError::from_multipart`].
    fn error(&self, e: &MultipartError, what: &str, budget: &UploadBudget) -> BodyError {
        if self.refused() {
            budget.note_rejected();
            BodyError::over_budget(budget)
        } else {
            BodyError::from_multipart(e, what)
        }
    }
}

/// The server-wide cap on detection requests in flight: a fixed `Metrics::inflight_limit` when
/// set (tests), else the sum of the models' queue capacities plus [`INFLIGHT_MARGIN`], or
/// [`DEFAULT_MAX_INFLIGHT`] when that sum is 0. Read per request, so it follows reloads and the
/// queue sizing done after warm-up.
pub(super) fn max_inflight(state: &AppState) -> usize {
    let fixed = state.metrics.inflight_limit.load(Ordering::Relaxed);
    if fixed > 0 {
        return fixed;
    }
    let queued: usize = state
        .registry
        .workers()
        .iter()
        .map(|w| w.queue_capacity())
        .fold(0, usize::saturating_add);
    if queued == 0 {
        DEFAULT_MAX_INFLIGHT
    } else {
        queued.saturating_add(INFLIGHT_MARGIN)
    }
}

/// Uploads one peer may have being read under an in-flight cap of `cap`: [`BODY_READS_PER_PEER`],
/// but at most three quarters of the cap. The cap is 16 plus the models' queue room, so it sits
/// below the fixed limit on a slow CPU model; without this, one stalled client could fill it
/// alone for the whole read deadline. A burst that reaches this share of so small a cap
/// overflows the queues anyway.
fn peer_read_limit(cap: usize) -> usize {
    BODY_READS_PER_PEER.min(cap - cap / 4)
}

/// The 503 of a detection request refused without using its body.
fn overloaded(command: &str, text: String) -> Box<Response> {
    let mut r = VisionDetectionResponse::error(text);
    r.command = command.to_string();
    Box::new((StatusCode::SERVICE_UNAVAILABLE, Json(r)).into_response())
}

/// Rate limit of the warning of a request refused its fair share of the detection slots (its
/// own: a busy second client repeats it per request).
static SLOT_SHARE_WARNS: crate::logthrottle::Throttle =
    crate::logthrottle::Throttle::new(crate::logthrottle::DEFAULT_EVERY);

/// Rate limit of the warning of a request refused its fair share of the upload reads (its own,
/// apart from [`SLOT_SHARE_WARNS`]: a different cause, slow senders).
static READ_SHARE_WARNS: crate::logthrottle::Throttle =
    crate::logthrottle::Throttle::new(crate::logthrottle::DEFAULT_EVERY);

/// The 503 of a request refused its fair share of `what` (`metrics::fair_share_allows`):
/// counted as `RejectReason::FairShare`, warned through `warns`.
fn fair_share_refusal(
    state: &AppState,
    command: &str,
    peer: Option<IpAddr>,
    what: &str,
    warns: &crate::logthrottle::Throttle,
) -> Box<Response> {
    state.metrics.record_rejected(RejectReason::FairShare);
    if let Some(held_back) = warns.allow(crate::logthrottle::process_ms()) {
        let peer = peer
            .map(|p| p.to_canonical().to_string())
            .unwrap_or_default();
        warn!(
            %peer,
            what,
            similar_since_last_warning = held_back,
            "several clients send detection requests at once and this one already holds its \
             share of the {what}; answering 503 so the others get theirs (a lone client is never \
             limited this way)"
        );
    }
    overloaded(
        command,
        format!(
            "Server is busy with several clients and this one already holds its share of the \
             {what}; retry later or lower the trigger rate."
        ),
    )
}

/// Admit a detection request under [`max_inflight`], or the 503 answer for an overloaded
/// server (counted as `RejectReason::Overloaded`, warned about at most once per 10 s).
///
/// While two or more addresses contend for the slots, each gets its fair share
/// (`metrics::fair_share_allows`; a lone Blue Iris keeps every slot): a peer past it gets 503
/// (`RejectReason::FairShare`). An admitted upload also takes one of its peer's read slots (no
/// peer address, which the server always adds, means no slot). A peer with [`peer_read_limit`]
/// uploads still being read gets the same 503 (counted as `RejectReason::PeerBodyReads`), and
/// one past its share of the reads while other peers' uploads are being read too,
/// `RejectReason::FairShare`. Taken here, not in the parser, because a body that is only
/// discarded holds its in-flight slot just the same; the 503 leaves `upload` untouched for the
/// caller.
fn admit(
    state: &AppState,
    command: &str,
    upload: &mut Upload,
) -> Result<InflightPermit, Box<Response>> {
    let limit = max_inflight(state);
    let permit = match state.metrics.try_begin_detection_from(upload.peer, limit) {
        Ok(p) => p,
        Err(Refused::FairShare) => {
            return Err(fair_share_refusal(
                state,
                command,
                upload.peer,
                "detection slots",
                &SLOT_SHARE_WARNS,
            ));
        }
        Err(Refused::Full) => {
            state.metrics.record_rejected(RejectReason::Overloaded);
            if let Some(held_back) = state.metrics.overload_log.allow(state.metrics.now_ms()) {
                warn!(
                    limit,
                    similar_since_last_warning = held_back,
                    "server is overloaded: too many detection requests in flight; answering 503"
                );
            }
            return Err(overloaded(
                command,
                format!(
                    "Server is overloaded ({limit} detection requests in flight); more cameras \
                     send images than the models can serve, so retry later or lower the trigger \
                     rate."
                ),
            ));
        }
    };
    // A body whose declared length does not fit is refused before any of it is read. Past
    // BODY_LIMIT it is refused as too large by the read instead, which never charges more.
    if let Some(n) = declared_length(&upload.request).filter(|&n| n <= BODY_LIMIT as u64)
        && !upload
            .budget
            .has_room(usize::try_from(n).unwrap_or(usize::MAX))
    {
        upload.budget.note_rejected();
        note_over_budget(&state.metrics, upload.budget);
        return Err(overloaded(command, budget_message(upload.budget)));
    }
    upload.drains = Some(state.metrics.clone());
    let Some(peer) = upload.peer else {
        return Ok(permit);
    };
    let reads = peer_read_limit(limit);
    let slot = match state.metrics.try_begin_peer_read(peer, reads, limit) {
        Ok(slot) => slot,
        Err(Refused::FairShare) => {
            return Err(fair_share_refusal(
                state,
                command,
                Some(peer),
                "upload reads",
                &READ_SHARE_WARNS,
            ));
        }
        Err(Refused::Full) => {
            state.metrics.record_rejected(RejectReason::PeerBodyReads);
            if let Some(held_back) = state.metrics.peer_reads_log.allow(state.metrics.now_ms()) {
                warn!(
                    %peer,
                    limit = reads,
                    similar_since_last_warning = held_back,
                    "one client has too many uploads still being read: it stalled or sends very \
                     slowly; answering 503"
                );
            }
            return Err(overloaded(
                command,
                format!(
                    "Server is overloaded ({reads} uploads from this client are still being \
                     read); the client stalled or the network is too slow, so check the \
                     connection and retry."
                ),
            ));
        }
    };
    upload.read_slot = Some(slot);
    Ok(permit)
}

/// Count a request refused by the upload budget in `requests_rejected_total` and warn (at most
/// once per 10 s, with the in-flight cap's warnings).
fn note_over_budget(metrics: &Metrics, budget: &UploadBudget) {
    metrics.record_rejected(body_budget::REJECT_REASON);
    if let Some(held_back) = metrics.overload_log.allow(metrics.now_ms()) {
        warn!(
            limit_mib = budget.limit() / (1024 * 1024),
            held_mib = budget.used() / (1024 * 1024),
            similar_since_last_warning = held_back,
            "server is overloaded: uploads being handled hold the most memory allowed; \
             answering 503"
        );
    }
}

/// The `Content-Length` of `req`, when it declares a valid one.
fn declared_length(req: &Request) -> Option<u64> {
    req.headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
}

/// Read and throw away the start of a body that will not be used: at most [`DISCARD_LIMIT`]
/// bytes within [`DISCARD_TIMEOUT`]. A body that ends within both leaves the connection
/// reusable; otherwise hyper closes it after the answer (it drains only what is buffered).
async fn discard_body(upload: Upload) {
    discard_body_within(upload, DISCARD_TIMEOUT).await;
}

/// [`discard_body`] with an explicit time limit.
async fn discard_body_within(upload: Upload, limit: Duration) {
    let Upload {
        request,
        read_slot: _read_slot,
        ..
    } = upload;
    discard_raw_within(request.into_body(), limit).await;
}

/// The answer to a request refused by [`admit`], after its upload was discarded when that is
/// allowed: not past [`DISCARD_LIMIT`] (a declared length over it can never end within the
/// limit), and not past [`OVERLOAD_DRAINS`] waiting at once. Otherwise the answer goes out now
/// and hyper closes the connection. The caller's in-flight permit is long gone: only the drain
/// slot is held meanwhile.
async fn after_drain(state: &AppState, upload: Upload, resp: Response, id: &str) -> Response {
    let Upload {
        request,
        read_slot: _read_slot,
        ..
    } = upload;
    drain_refused(&state.metrics, request).await;
    with_request_id(resp, id)
}

/// Discard the body of a refused detection request when that is allowed (the rule of
/// [`after_drain`]): its declared length within [`DISCARD_LIMIT`] and one of the
/// [`OVERLOAD_DRAINS`] slots free, read within [`DISCARD_TIMEOUT`]. Then the client sees the
/// refusal on a connection that stays usable instead of a reset; otherwise the answer goes out
/// at once and hyper closes the connection. For every refusal of an upload the handlers do not
/// read (the plain port's `Authorization` refusal, other gates in front of the detection API).
pub(crate) async fn drain_refused(metrics: &Arc<Metrics>, request: Request) {
    let declared = declared_length(&request);
    if declared.is_none_or(|n| n <= DISCARD_LIMIT as u64)
        && let Some(_slot) = metrics.try_begin_body_read(DRAIN_POOL, OVERLOAD_DRAINS)
    {
        discard_raw_within(request.into_body(), DISCARD_TIMEOUT).await;
    }
}

/// Read and drop a raw body: at most [`DISCARD_LIMIT`] bytes within `limit`.
pub(crate) async fn discard_raw_within(body: Body, limit: Duration) {
    let drain = async move {
        let mut stream = body.into_data_stream();
        let mut seen = 0usize;
        while let Some(Ok(chunk)) = stream.next().await {
            seen = seen.saturating_add(chunk.len());
            if seen > DISCARD_LIMIT {
                return;
            }
        }
    };
    let _ = tokio::time::timeout(limit, drain).await;
}

// ---------------------------------------------------------------------------------------------
// Detection endpoints

/// The most a declared `Content-Length` reserves ahead of the bytes arriving. The length is the
/// client's word: uncapped, one address's [`BODY_READS_PER_PEER`] reads declaring
/// [`BODY_LIMIT`] each would allocate the whole upload budget (1 GiB) before sending a byte.
/// 4 MiB covers a camera JPEG (2688x1520 is about 0.3-1.5 MB); a larger image grows its buffer
/// past the reservation as its chunks arrive, as every image did before.
const UPLOAD_RESERVE_CAP: usize = 4 * 1024 * 1024;

/// Bytes to reserve for the image field from the request's declared `Content-Length` (the whole
/// multipart body: the image plus a few hundred bytes of headers), at most
/// [`UPLOAD_RESERVE_CAP`]. A length past [`BODY_LIMIT`] (refused by the read anyway) or none
/// reserves nothing. Pure.
fn upload_reserve(declared: Option<u64>) -> usize {
    declared
        .filter(|&n| n <= BODY_LIMIT as u64)
        .and_then(|n| usize::try_from(n).ok())
        .map_or(0, |n| n.min(UPLOAD_RESERVE_CAP))
}

/// An empty buffer for a field, with room for `reserve` bytes when `charge` can take them now:
/// the reservation is charged up front, so a declared length never allocates past the upload
/// budget. Otherwise (no room, or nothing to reserve) the buffer grows as chunks arrive.
fn reserved_buffer(charge: &mut body_budget::Charge, reserve: usize) -> BytesMut {
    if reserve > 0 && charge.add(reserve) {
        BytesMut::with_capacity(reserve)
    } else {
        BytesMut::new()
    }
}

/// Read one field whole into a buffer charged to a new charge of `budget` for its capacity, what
/// it really allocated (beyond what `reserve`, a [`reserved_buffer`], charged up front: one
/// allocation for the image instead of a buffer that doubles as it grows). A buffer that has to
/// grow is charged for its new capacity before it allocates; each chunk's bytes move over from
/// the parser's charge (`wire`), so nothing is counted twice. `Err(None)`: the budget had no room
/// (the rest of the field is left unread).
async fn read_charged(
    field: &mut axum::extract::multipart::Field<'_>,
    wire: &Wire,
    budget: &'static UploadBudget,
    reserve: usize,
) -> Result<(BytesMut, body_budget::Charge), Option<MultipartError>> {
    let mut charge = budget.charge();
    let mut buf = reserved_buffer(&mut charge, reserve);
    while let Some(chunk) = field.chunk().await.map_err(Some)? {
        let n = chunk.len();
        let need = buf.len().saturating_add(n);
        // What `BytesMut` grows to: at least double (Vec's amortized growth).
        let target = if need > buf.capacity() {
            need.max(buf.capacity().saturating_mul(2))
        } else {
            buf.capacity()
        };
        let more = target.saturating_sub(charge.held());
        let moved = wire.move_into(&mut charge, n.min(more));
        wire.release(n - moved);
        if more > moved && !charge.add(more - moved) {
            return Err(None);
        }
        if target > buf.capacity() {
            buf.reserve(target - buf.len());
        }
        buf.extend_from_slice(&chunk);
        // The allocator may have given more than asked: the charge follows the real capacity.
        let real = buf.capacity().saturating_sub(charge.held());
        if real > 0 && !charge.add(real) {
            return Err(None);
        }
    }
    Ok((buf, charge))
}

/// The text fields [`read_multipart`] keeps (the image aside): `min_confidence` (Blue Iris, the
/// Test page) and `model` (the Test page). Any other field (CodeProject.AI clients send e.g.
/// `typ` or `api_key`) is read and dropped chunk by chunk, never buffered (RA-097).
const KEPT_FIELDS: [&str; 2] = ["min_confidence", "model"];

/// Longest kept text field, in bytes: a confidence or a model name is a few dozen bytes, so 4 KiB
/// leaves room for any real value while a client cannot park megabytes outside the upload budget.
pub(crate) const MAX_TEXT_FIELD: usize = 4096;

/// Most parts one detection body may have: a real client sends the image and up to a handful of
/// text fields; past this the body is refused before more names are parsed (a body of 400k tiny
/// fields costs CPU even when nothing is kept).
pub(crate) const MAX_FIELDS: usize = 32;

/// A kept text field read whole; `Ok(None)` once it passed [`MAX_TEXT_FIELD`] (the rest unread).
/// Its bytes go back to `wire` as they are read (at most 2 x [`MAX_TEXT_FIELD`] are kept).
async fn read_text(
    field: &mut axum::extract::multipart::Field<'_>,
    wire: &Wire,
) -> Result<Option<Vec<u8>>, MultipartError> {
    let mut buf = Vec::new();
    while let Some(chunk) = field.chunk().await? {
        wire.release(chunk.len());
        if buf.len().saturating_add(chunk.len()) > MAX_TEXT_FIELD {
            return Ok(None);
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(Some(buf))
}

/// A field nobody reads, read to its end and dropped chunk by chunk (nothing buffered; each
/// chunk's bytes go back to `wire`); the body limit bounds its size, the caller's deadline its
/// time.
async fn skip_field(
    field: &mut axum::extract::multipart::Field<'_>,
    wire: &Wire,
) -> Result<(), MultipartError> {
    while let Some(chunk) = field.chunk().await? {
        wire.release(chunk.len());
    }
    Ok(())
}

/// The rest of a multipart body refused part way, read and thrown away (nothing buffered): what
/// is left of `field`, then every other field, at most [`DISCARD_LIMIT`] bytes in all. The
/// caller's time limit bounds it. The caller set the wire discarding (nothing more is charged).
async fn discard_rest(mut field: axum::extract::multipart::Field<'_>) -> Option<()> {
    let mut seen = 0usize;
    while let Ok(Some(chunk)) = field.chunk().await {
        seen = seen.saturating_add(chunk.len());
        if seen > DISCARD_LIMIT {
            return None;
        }
    }
    Some(())
}

/// Parse the multipart body: `image` (required), `min_confidence` (parse errors become 0.0)
/// and `model` (the Test page), the text ones returned in the map ([`KEPT_FIELDS`]). Other
/// fields are read and dropped ([`skip_field`]). A kept field over [`MAX_TEXT_FIELD`] bytes, or
/// a body of more than [`MAX_FIELDS`] parts, is a bad request (RA-097).
///
/// The image's bytes are charged to `budget` as they arrive and keep their charge
/// ([`body_budget::charged_bytes`]); kept text fields (at most 2 × [`MAX_TEXT_FIELD`]) and
/// skipped chunks are not charged. A chunk the
/// budget has no room for ends the read with a 503 [`BodyError`]; the rest of the body is then
/// discarded when one of the [`OVERLOAD_DRAINS`] slots of `drains` is free (else the connection
/// closes after the answer), within the caller's read deadline. Unlike a refusal at admission the
/// request still holds its in-flight permit and read slot meanwhile: at most [`OVERLOAD_DRAINS`]
/// of them, for at most [`MULTIPART_READ_TIMEOUT`].
async fn read_multipart(
    mut multipart: Multipart,
    wire: &Wire,
    budget: &'static UploadBudget,
    drains: Option<&Arc<Metrics>>,
    declared: Option<u64>,
) -> Result<(VisionDetectionRequest, HashMap<String, String>), BodyError> {
    let mut req = VisionDetectionRequest::default();
    // Reserved for the first image field only.
    let mut reserve = upload_reserve(declared);
    let mut fields = HashMap::new();
    let mut got_image = false;
    let mut parts = 0usize;
    loop {
        let mut field = match multipart.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => return Err(wire.error(&e, "Invalid multipart body", budget)),
        };
        parts += 1;
        if parts > MAX_FIELDS {
            return Err(BodyError::bad_request(format!(
                "The upload has more than {MAX_FIELDS} multipart fields; a detection request \
                 needs only 'image' and optionally 'min_confidence', so the client is sending \
                 something else: send just those fields."
            )));
        }
        let name = field.name().map(str::to_string);
        match name.as_deref() {
            Some("image") => {}
            Some(n) if KEPT_FIELDS.contains(&n) => {
                let text = match read_text(&mut field, wire).await {
                    Ok(Some(t)) => t,
                    Ok(None) => {
                        return Err(BodyError::bad_request(format!(
                            "The multipart field '{n}' is longer than {MAX_TEXT_FIELD} bytes; \
                             it holds a short value (a confidence such as 0.4 or a model name), \
                             so the client put something else in it: send a short value."
                        )));
                    }
                    Err(e) => return Err(wire.error(&e, "Invalid multipart body", budget)),
                };
                let text = String::from_utf8(text).unwrap_or_default();
                if n == "min_confidence" {
                    req.min_confidence = text.trim().parse::<f32>().unwrap_or(0.0);
                    fields.insert(n.to_string(), text.trim().to_string());
                } else {
                    fields.insert(n.to_string(), text);
                }
                continue;
            }
            _ => {
                if let Err(e) = skip_field(&mut field, wire).await {
                    return Err(wire.error(&e, "Invalid multipart body", budget));
                }
                continue;
            }
        }
        let what = "Reading the image field failed";
        let field_reserve = std::mem::take(&mut reserve);
        let (buf, charge) = match read_charged(&mut field, wire, budget, field_reserve).await {
            Ok(v) => v,
            Err(Some(e)) => return Err(wire.error(&e, what, budget)),
            Err(None) => {
                budget.note_rejected();
                // What the parser still holds goes back, and what it reads from here on is
                // dropped as it comes: nothing more is charged.
                wire.discarding.store(true, Ordering::Release);
                wire.release(usize::MAX);
                let slot = drains.and_then(|m| m.try_begin_body_read(DRAIN_POOL, OVERLOAD_DRAINS));
                if let Some(_slot) = slot
                    && discard_rest(field).await.is_some()
                {
                    while let Ok(Some(f)) = multipart.next_field().await {
                        if discard_rest(f).await.is_none() {
                            break;
                        }
                    }
                }
                return Err(BodyError::over_budget(budget));
            }
        };
        if let Some(n) = field.file_name() {
            req.image_name = crate::text::cap_name(n).to_string();
        }
        req.image_data = body_budget::charged_bytes(buf, charge);
        got_image = true;
    }
    if !got_image || req.image_data.is_empty() {
        return Err(BodyError::bad_request(
            "No image provided: the upload has no (or an empty) multipart field 'image'; \
             send the picture in a form field named 'image'.",
        ));
    }
    Ok((req, fields))
}

/// Parse a detection upload within [`MULTIPART_READ_TIMEOUT`]. The image field is read into
/// one `Bytes` (`Field::bytes`) that moves on to the worker without another copy.
/// A body that is not multipart/form-data is discarded (bounded, see [`discard_body`]) before
/// the error is returned, so the connection stays usable (SV-13).
pub(super) async fn parse_detection_body(
    upload: Upload,
) -> Result<(VisionDetectionRequest, HashMap<String, String>), BodyError> {
    parse_body_within(upload, MULTIPART_READ_TIMEOUT).await
}

/// [`parse_detection_body`] with an explicit time limit.
async fn parse_body_within(
    upload: Upload,
    limit: Duration,
) -> Result<(VisionDetectionRequest, HashMap<String, String>), BodyError> {
    let Upload {
        request,
        read_slot: _read_slot,
        budget,
        drains,
        ..
    } = upload;
    let declared = declared_length(&request);
    let wire = Wire::new(budget, drains.clone());
    match multipart_stream(request, &wire).await {
        Ok(mp) => {
            let read = read_multipart(mp, &wire, budget, drains.as_ref(), declared);
            tokio::time::timeout(limit, read).await.unwrap_or_else(|_| {
                Err(BodyError {
                    reason: RejectReason::BodyTimeout,
                    message: format!(
                        "Request body not received within {} s; the client stalled or the \
                             network is too slow, so retry the request.",
                        limit.as_secs()
                    ),
                    status: StatusCode::OK,
                })
            })
        }
        Err(NotMultipart { rejection, body }) => {
            discard_raw_within(body, limit.min(DISCARD_TIMEOUT)).await;
            Err(BodyError::bad_request(format!(
                "Expected a multipart/form-data body ({}); the image was probably posted raw, \
                 so send it as the multipart form field 'image'.",
                rejection.body_text()
            )))
        }
    }
}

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
    Path(model): Path<String>,
    headers: axum::http::HeaderMap,
    upload: Upload,
) -> Response {
    detect_custom_for(Audience::Open, state, model, headers, upload).await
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
mod tests {
    use super::*;
    use crate::server::test_util::*;
    use axum::body::Bytes;

    const IMAGE_HEAD: &str = "--XBOUNDARYX\r\nContent-Disposition: form-data; name=\"image\"; \
                              filename=\"t.jpg\"\r\nContent-Type: image/jpeg\r\n\r\nxx";

    /// Two LAN clients (`Blue Iris`, or a stalled sender) in the routing tests.
    const PEER_A: &str = "10.0.0.7:50000";
    const PEER_B: &str = "10.0.0.8:50000";

    /// A detection upload to `uri` as Blue Iris sends it, on the plain port.
    fn blue_iris(uri: &str, image: &[u8]) -> Request {
        let mut req = multipart(&[("image", image)]);
        *req.uri_mut() = uri.parse().unwrap();
        plain(req)
    }

    /// The JSON answer to `req`, checked to have CodeProject.AI's keys and no others, and the
    /// same text in `message` and `error`.
    async fn refused_json(state: &Arc<AppState>, req: Request) -> serde_json::Value {
        let (_, _, b) = call(state, req).await;
        let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
        let mut keys: Vec<&str> = j.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        let want = "analysisRoundTripMs canUseGPU command count error executionProvider \
                    inferenceMs message moduleId predictions processMs success";
        assert_eq!(keys.join(" "), want, "{j}");
        assert_eq!(j["success"], false, "{j}");
        assert_eq!(j["message"], j["error"], "{j}");
        j
    }

    /// Why a model did not load is for signed-in users and the log: the open routes name the
    /// model and say where to look.
    #[tokio::test]
    async fn open_routes_do_not_say_why_a_model_failed() {
        let state = test_state();
        for uri in ["/v1/vision/detection", "/v1/vision/custom/ipcam-general"] {
            for tls in [false, true] {
                let mut req = blue_iris(uri, b"x");
                if tls {
                    req.extensions_mut().insert(crate::server::Transport::Tls);
                }
                let j = refused_json(&state, req).await;
                let text = j["message"].as_str().unwrap();
                assert!(!j.to_string().contains("x.onnx"), "{uri}: {j}");
                assert!(text.contains("'ipcam-general' failed to load"), "{text}");
                assert!(text.contains("log"), "{text}");
            }
        }
        let mut req = multipart(&[("image", b"x")]);
        *req.uri_mut() = "/v1/test/detect".parse().unwrap();
        let j = refused_json(&state, req).await;
        let text = j["message"].as_str().unwrap();
        assert!(text.contains("model file not found: x.onnx"), "{text}");
    }

    /// A state serving one model, `fake`, on the scripted runtime.
    fn fake_state(
        script: &crate::backend::fake::FakeScript,
    ) -> (Arc<AppState>, tokio_util::sync::CancellationToken) {
        use crate::backend::{DeviceSpec, LoadRequest, Runtimes};
        use crate::worker::{LiveSettings, Peers, TestFaults, WorkerConfig, spawn_worker};
        let path = std::path::PathBuf::from("fake.onnx");
        let cfg = WorkerConfig {
            name: "fake".into(),
            model: crate::config::ModelConfig {
                path: path.clone(),
                family: crate::model::ModelFamilyKind::Yolo26,
                ..Default::default()
            },
            device: DeviceSpec::Auto,
            load: LoadRequest {
                path,
                requested: "auto".into(),
                gpu_precision: None,
                no_cache: false,
            },
            classes: vec!["person".into()],
            live: LiveSettings::default().shared(),
            queue_size: 8,
            lazy: false,
            can_use_gpu: false,
            wait: None,
            concurrency: None,
            prep: Some(crate::prep::PrepPool::new(1)),
            peers: Peers::new(),
            only: None,
            make_room: None,
            recovering_from: None,
            faults: TestFaults::default(),
        };
        let stop = tokio_util::sync::CancellationToken::new();
        let metrics = Arc::new(crate::metrics::ModelMetrics::new("fake", "auto", ""));
        let runtimes = Arc::new(std::sync::Mutex::new(Runtimes::fake(script.clone())));
        let handle = spawn_worker(runtimes, cfg, metrics, stop.clone());
        let registry = crate::registry::ModelRegistry::from_handles(
            vec![handle],
            Some(0),
            crate::registry::RuntimeInfo::default(),
        );
        let mut state = test_state();
        Arc::get_mut(&mut state).unwrap().registry = Arc::new(registry);
        (state, stop)
    }

    /// The runtime's error of a failed inference stays off the open routes, also once the
    /// failures have marked the model broken; a picture that cannot be read is the client's own
    /// and says so; the signed-in route keeps the runtime's text.
    #[tokio::test(flavor = "multi_thread")]
    async fn open_routes_do_not_show_the_runtimes_error() {
        use crate::backend::fake::{FakeScript, Step};
        const RAW: &str = "CUDA failure 700 in /opt/private/lib.so";
        let script = FakeScript::new(1, (64, 64));
        let (state, stop) = fake_state(&script);
        let handle = state.registry.default_model().unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        while handle.state.get() != ModelState::Ready {
            assert!(Instant::now() < deadline, "the model did not load");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let gray = crate::image::RgbImage {
            width: 64,
            height: 48,
            rgb: vec![90; 64 * 48 * 3],
        };
        let jpeg = crate::image::encode_jpeg(&gray, 90).unwrap();
        let open = "/v1/vision/detection";

        let j = refused_json(&state, blue_iris(open, b"not a jpeg")).await;
        let text = j["message"].as_str().unwrap();
        assert!(text.contains("unrecognized image format"), "{text}");

        script.push(std::iter::repeat_n(Step::Fail(RAW.into()), 5));
        let mut signed_in = multipart(&[("image", &jpeg)]);
        *signed_in.uri_mut() = "/v1/test/detect".parse().unwrap();
        let j = refused_json(&state, signed_in).await;
        assert!(j["message"].as_str().unwrap().contains(RAW), "{j}");
        // The fifth failure marks the model broken, with the runtime's text in its state.
        for uri in [open, "/v1/vision/custom/fake", open, open, open, open] {
            let j = refused_json(&state, blue_iris(uri, &jpeg)).await;
            assert!(!j.to_string().contains("CUDA"), "{uri}: {j}");
            let text = j["message"].as_str().unwrap();
            assert!(text.contains("'fake'") && text.contains("log"), "{text}");
        }
        assert!(matches!(handle.state.get(), ModelState::Failed(m) if m.contains(RAW)));
        stop.cancel();
    }

    /// A multipart upload to `uri` that sends the start of its image and then stalls forever.
    fn stalled(uri: &str) -> Request {
        let head = futures_util::stream::once(async {
            Ok::<_, std::io::Error>(Bytes::from_static(IMAGE_HEAD.as_bytes()))
        });
        let body = Body::from_stream(head.chain(futures_util::stream::pending()));
        Request::post(uri)
            .header(
                header::CONTENT_TYPE,
                "multipart/form-data; boundary=XBOUNDARYX",
            )
            .body(body)
            .unwrap()
    }

    /// A whole small multipart upload to `uri`: a rejection of it waits for nothing.
    fn complete(uri: &str) -> Request {
        Request::post(uri)
            .header(header::CONTENT_TYPE, MP)
            .body(Body::from(image_body(b"jpeg")))
            .unwrap()
    }

    /// Every [`OVERLOAD_DRAINS`] slot, held: refusals go out at once, as without a drain.
    fn all_drains(state: &Arc<AppState>) -> Vec<BodyReadPermit> {
        (0..OVERLOAD_DRAINS)
            .map(|_| {
                state
                    .metrics
                    .try_begin_body_read(DRAIN_POOL, OVERLOAD_DRAINS)
                    .unwrap()
            })
            .collect()
    }

    async fn multipart_of(req: Request) -> Upload {
        match Upload::from_request(req, &()).await {
            Ok(u) => u,
            Err(never) => match never {},
        }
    }

    /// A body of `chunks` that sets the returned flag once it has been read to its end.
    fn tracked_body(chunks: Vec<Bytes>) -> (Body, Arc<std::sync::atomic::AtomicBool>) {
        let consumed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = consumed.clone();
        let stream = futures_util::stream::iter(chunks.into_iter().map(Ok::<_, std::io::Error>))
            .chain(futures_util::stream::poll_fn(move |_| {
                flag.store(true, Ordering::SeqCst);
                std::task::Poll::Ready(None)
            }));
        (Body::from_stream(stream), consumed)
    }

    /// SV-13: a raw (not multipart) image post is read to its end before the error answer, so
    /// a keep-alive connection survives; the rejection is counted as `bad_request`.
    #[tokio::test]
    async fn raw_image_post_is_drained_and_counted() {
        let (body, consumed) = tracked_body(vec![Bytes::from_static(b"\xFF\xD8 raw jpeg")]);
        let req = Request::post("/")
            .header(header::CONTENT_TYPE, "image/jpeg")
            .body(body)
            .unwrap();
        let err = parse_detection_body(multipart_of(req).await)
            .await
            .unwrap_err();
        assert!(consumed.load(Ordering::SeqCst), "body drained");
        assert_eq!(err.reason, RejectReason::BadRequest);
        assert!(
            err.message
                .starts_with("Expected a multipart/form-data body"),
            "{}",
            err.message
        );
        assert!(err.message.contains("field 'image'"), "{}", err.message);

        // Through the router: a model that cannot take the request (unknown name, failed
        // model) discards the raw body as well, and the answer carries a request id.
        let state = test_state();
        for uri in ["/v1/vision/custom/nope", "/v1/vision/detection"] {
            let (body, consumed) = tracked_body(vec![Bytes::from_static(b"raw")]);
            let req = Request::post(uri)
                .header(header::CONTENT_TYPE, "image/jpeg")
                .body(body)
                .unwrap();
            let (status, headers, _) = call(&state, req).await;
            assert_eq!(status, StatusCode::OK);
            assert!(consumed.load(Ordering::SeqCst), "{uri}: body drained");
            let id = headers[REQUEST_ID_HEADER].to_str().unwrap();
            assert!(
                !id.is_empty() && id.chars().all(|c| c.is_ascii_hexdigit()),
                "{id}"
            );
        }
    }

    /// An upload over the body limit is counted as `body_too_large` (the extractor's default
    /// limit of 2 MB applies here, without the router's `DefaultBodyLimit` layer).
    #[tokio::test]
    async fn oversized_upload_is_body_too_large() {
        let mut body = IMAGE_HEAD.as_bytes().to_vec();
        body.resize(body.len() + 3 * 1024 * 1024, b'x');
        body.extend_from_slice(b"\r\n--XBOUNDARYX--\r\n");
        let req = Request::post("/")
            .header(
                header::CONTENT_TYPE,
                "multipart/form-data; boundary=XBOUNDARYX",
            )
            .body(Body::from(body))
            .unwrap();
        let err = parse_detection_body(multipart_of(req).await)
            .await
            .unwrap_err();
        assert_eq!(err.reason, RejectReason::BodyTooLarge, "{}", err.message);
        assert!(err.message.contains("MiB limit"), "{}", err.message);

        let state = test_state();
        err.record(&state);
        BodyError::bad_request("x").record(&state);
        let text = crate::metrics::render_prometheus(&state.metrics, &[]);
        assert!(
            text.contains("blue_onyx_prism_requests_rejected_total{reason=\"body_too_large\"} 1")
        );
        assert!(text.contains("blue_onyx_prism_requests_rejected_total{reason=\"bad_request\"} 1"));
    }

    /// A multipart body without an `image` field is a `bad_request`.
    #[tokio::test]
    async fn missing_image_is_bad_request() {
        let body = "--XBOUNDARYX\r\nContent-Disposition: form-data; name=\"min_confidence\"\r\n\r\n0.4\r\n--XBOUNDARYX--\r\n";
        let req = Request::post("/")
            .header(
                header::CONTENT_TYPE,
                "multipart/form-data; boundary=XBOUNDARYX",
            )
            .body(Body::from(body))
            .unwrap();
        let err = parse_detection_body(multipart_of(req).await)
            .await
            .unwrap_err();
        assert_eq!(err.reason, RejectReason::BadRequest);
        assert!(
            err.message.starts_with("No image provided"),
            "{}",
            err.message
        );
    }

    /// Longest the tests wait for something that takes moments: a limit for a test that would
    /// otherwise hang, not a speed claim (CI runners stall for seconds).
    const PATIENCE: Duration = Duration::from_secs(30);

    async fn wait_inflight(state: &AppState, n: usize) {
        let until = Instant::now() + PATIENCE;
        while state.metrics.inflight() != n {
            assert!(
                Instant::now() < until,
                "in-flight count stayed {} (want {n})",
                state.metrics.inflight()
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// SV-04: with the cap at 2 and two requests holding their slots (their uploads stall),
    /// further detection requests are answered 503 at once and counted. Every drain slot is
    /// taken, so these stalled uploads are not waited for.
    #[tokio::test]
    async fn requests_beyond_the_inflight_cap_get_503() {
        let state = test_state();
        let _drains = all_drains(&state);
        state.metrics.inflight_limit.store(2, Ordering::Relaxed);
        assert_eq!(max_inflight(&state), 2);
        let held: Vec<_> = ["/v1/vision/detection", "/v1/vision/custom/ipcam-general"]
            .into_iter()
            .map(|uri| {
                let st = state.clone();
                tokio::spawn(async move { call(&st, stalled(uri)).await })
            })
            .collect();
        wait_inflight(&state, 2).await;

        let started = Instant::now();
        let (a, b) = tokio::join!(
            call(&state, stalled("/v1/vision/detection")),
            call(&state, stalled("/v1/vision/custom/ipcam-general")),
        );
        // Their uploads never end: an answer that waited for them comes at the deadline.
        assert!(started.elapsed() < DISCARD_TIMEOUT, "answered at once");
        for ((status, _, body), command) in [(a, "detect"), (b, "custom")] {
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            let r: VisionDetectionResponse = serde_json::from_slice(&body).unwrap();
            assert!(!r.success);
            assert!(r.error.as_deref().unwrap().contains("overloaded"), "{r:?}");
            assert_eq!(r.command, command);
        }
        assert_eq!(state.metrics.rejected(RejectReason::Overloaded), 2);
        assert!(
            held.iter().all(|h| !h.is_finished()),
            "the first two still wait"
        );
        let text = crate::metrics::render_prometheus(&state.metrics, &[]);
        assert!(text.contains("blue_onyx_prism_requests_rejected_total{reason=\"overloaded\"} 2"));

        // Dropping a request (client gone) releases its slot.
        for h in held {
            h.abort();
        }
        wait_inflight(&state, 0).await;
    }

    #[test]
    fn inflight_cap_defaults() {
        // Both test models failed: no queue capacity, so the fallback applies.
        let state = test_state();
        assert_eq!(max_inflight(&state), DEFAULT_MAX_INFLIGHT);
        state.metrics.inflight_limit.store(7, Ordering::Relaxed);
        assert_eq!(max_inflight(&state), 7);
        const { assert!(DISCARD_LIMIT >= BODY_LIMIT) };
        assert_eq!(MULTIPART_READ_TIMEOUT, Duration::from_secs(10));
    }

    /// A stalled upload is answered after [`MULTIPART_READ_TIMEOUT`] instead of holding its
    /// slot forever, and gives its read slot back when it is.
    #[tokio::test]
    async fn stalled_upload_times_out() {
        let state = test_state();
        let mut mp = multipart_of(from_peer(stalled("/v1/vision/detection"), PEER_A)).await;
        let permit = admit(&state, "detect", &mut mp).unwrap();
        assert_eq!(state.metrics.body_reads(), 1);
        let limit = Duration::from_millis(1500);
        let started = Instant::now();
        let err = parse_body_within(mp, limit).await.unwrap_err();
        assert_eq!(err.reason, RejectReason::BodyTimeout);
        assert!(
            err.message
                .starts_with("Request body not received within 1 s"),
            "{}",
            err.message
        );
        assert!(started.elapsed() >= limit);
        assert_eq!(state.metrics.body_reads(), 0, "the read slot is back");
        err.record(&state);
        let text = crate::metrics::render_prometheus(&state.metrics, &[]);
        assert!(
            text.contains("blue_onyx_prism_requests_rejected_total{reason=\"body_timeout\"} 1")
        );
        drop(permit);
        assert_eq!(state.metrics.inflight(), 0);
    }

    /// The real deadline through the real route: an upload that never ends, here on a model
    /// that cannot take it (the attacker's cheapest route: nothing needs a ready model), is
    /// answered at [`MULTIPART_READ_TIMEOUT`] and frees both its slots.
    #[tokio::test]
    async fn a_stalled_body_frees_its_permit_at_the_deadline() {
        let state = test_state();
        let started = Instant::now();
        let (a, b) = tokio::join!(
            call(&state, from_peer(stalled("/v1/vision/detection"), PEER_A)),
            call(&state, from_peer(stalled("/v1/vision/custom/nope"), PEER_A)),
        );
        let waited = started.elapsed();
        assert!(
            waited >= MULTIPART_READ_TIMEOUT && waited < MULTIPART_READ_TIMEOUT + PATIENCE,
            "{waited:?}"
        );
        for (status, _, body) in [a, b] {
            assert_eq!(status, StatusCode::OK);
            let r: VisionDetectionResponse = serde_json::from_slice(&body).unwrap();
            assert!(!r.success, "{r:?}");
        }
        assert_eq!(state.metrics.inflight(), 0);
        assert_eq!(state.metrics.body_read_peers(), 0);
    }

    async fn wait_body_reads(state: &AppState, n: usize) {
        let until = Instant::now() + PATIENCE;
        while state.metrics.body_reads() != n {
            assert!(
                Instant::now() < until,
                "uploads being read stayed {} (want {n})",
                state.metrics.body_reads()
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// `n` uploads from `peer` that stall, each on its own task.
    fn stalled_from(
        state: &Arc<AppState>,
        peer: &'static str,
        n: usize,
    ) -> Vec<tokio::task::JoinHandle<(StatusCode, axum::http::HeaderMap, Vec<u8>)>> {
        (0..n)
            .map(|_| {
                let st = state.clone();
                tokio::spawn(async move {
                    call(&st, from_peer(stalled("/v1/vision/detection"), peer)).await
                })
            })
            .collect()
    }

    /// One stalled client takes its limit and no more: its next upload is answered 503 at once,
    /// counted apart from the in-flight cap, and another client still gets in.
    #[tokio::test]
    async fn one_peer_over_the_read_limit_gets_503_and_another_still_gets_in() {
        let state = test_state();
        let held = stalled_from(&state, PEER_A, BODY_READS_PER_PEER);
        wait_body_reads(&state, BODY_READS_PER_PEER).await;

        let started = Instant::now();
        let (status, _, body) =
            call(&state, from_peer(complete("/v1/vision/detection"), PEER_A)).await;
        // The stalled uploads it is refused for end at this deadline, not before.
        assert!(
            started.elapsed() < MULTIPART_READ_TIMEOUT,
            "answered at once"
        );
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        let r: VisionDetectionResponse = serde_json::from_slice(&body).unwrap();
        assert!(r.error.as_deref().unwrap().contains("overloaded"), "{r:?}");
        assert_eq!(state.metrics.rejected(RejectReason::PeerBodyReads), 1);
        assert_eq!(state.metrics.rejected(RejectReason::Overloaded), 0);
        assert_eq!(
            state.metrics.inflight(),
            BODY_READS_PER_PEER,
            "its slot went back"
        );

        // The same address through a dual-stack socket is the same client.
        let (status, _, _) = call(
            &state,
            from_peer(complete("/v1/vision/detection"), "[::ffff:10.0.0.7]:50000"),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

        let other = stalled_from(&state, PEER_B, 2);
        wait_body_reads(&state, BODY_READS_PER_PEER + 2).await;
        assert_eq!(state.metrics.body_read_peers(), 2);
        assert_eq!(state.metrics.inflight(), BODY_READS_PER_PEER + 2);
        let text = crate::metrics::render_prometheus(&state.metrics, &[]);
        assert!(
            text.contains("blue_onyx_prism_requests_rejected_total{reason=\"peer_body_reads\"} 2")
        );

        for t in held.into_iter().chain(other) {
            t.abort();
        }
        wait_inflight(&state, 0).await;
        assert_eq!(state.metrics.body_read_peers(), 0, "no entry stays behind");
    }

    /// A many-camera burst from one Blue Iris: [`BODY_READS_PER_PEER`] uploads being read at
    /// the same moment (each body waits until all of them are in) all get through.
    #[tokio::test]
    async fn a_burst_of_the_limit_from_one_peer_all_get_in() {
        let state = test_state();
        let everyone = Arc::new(tokio::sync::Barrier::new(BODY_READS_PER_PEER));
        let tasks: Vec<_> = (0..BODY_READS_PER_PEER)
            .map(|_| {
                let st = state.clone();
                let everyone = everyone.clone();
                tokio::spawn(async move {
                    let tail = futures_util::stream::once(async move {
                        everyone.wait().await;
                        Ok::<_, std::io::Error>(Bytes::from_static(b"\r\n--XBOUNDARYX--\r\n"))
                    });
                    let head = futures_util::stream::once(async {
                        Ok::<_, std::io::Error>(Bytes::from_static(IMAGE_HEAD.as_bytes()))
                    });
                    let req = Request::post("/v1/vision/detection")
                        .header(header::CONTENT_TYPE, MP)
                        .body(Body::from_stream(head.chain(tail)))
                        .unwrap();
                    call(&st, from_peer(req, PEER_A)).await
                })
            })
            .collect();
        for t in tasks {
            let (status, _, body) = tokio::time::timeout(PATIENCE, t)
                .await
                .expect("every upload of the burst is read")
                .unwrap();
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        }
        for reason in [RejectReason::PeerBodyReads, RejectReason::Overloaded] {
            assert_eq!(state.metrics.rejected(reason), 0);
        }
        assert_eq!(state.metrics.inflight(), 0);
        assert_eq!(state.metrics.body_read_peers(), 0);
    }

    /// The reason the limit counts reads: a busy Blue Iris with more frames in flight than the
    /// limit, all read and waiting for a model, is not throttled. Only a body still arriving
    /// holds a read slot.
    #[tokio::test]
    async fn frames_past_the_read_stage_hold_no_read_slot() {
        let state = test_state();
        let mut in_flight = Vec::new();
        for _ in 0..BODY_READS_PER_PEER * 3 / 2 {
            let req = Request::post("/")
                .header(header::CONTENT_TYPE, MP)
                .body(Body::from(image_body(b"jpeg")))
                .unwrap();
            let mut upload = multipart_of(from_peer(req, PEER_A)).await;
            in_flight.push(admit(&state, "detect", &mut upload).unwrap());
            assert_eq!(state.metrics.body_reads(), 1);
            let (r, _) = parse_detection_body(upload).await.unwrap();
            assert_eq!(&r.image_data[..], b"jpeg");
            assert_eq!(state.metrics.body_reads(), 0, "read, so its slot is back");
        }
        assert_eq!(state.metrics.inflight(), BODY_READS_PER_PEER * 3 / 2);
        assert_eq!(state.metrics.rejected(RejectReason::PeerBodyReads), 0);
    }

    /// S2b (c): the handlers admit through the fair share. Under a cap of 4, A holds 3 and B 1,
    /// and B asks for one more (refused: the cap is full). When one of A's requests ends, A's
    /// next request is refused for its share (503 `fair_share`, the answer's usual shape)
    /// although a slot is free, and B, below its share, gets that slot.
    #[tokio::test]
    async fn the_handlers_admit_by_the_fair_share() {
        let state = test_state();
        state.metrics.inflight_limit.store(4, Ordering::Relaxed);
        let mut a = stalled_from(&state, PEER_A, 3);
        wait_body_reads(&state, 3).await;
        let b = stalled_from(&state, PEER_B, 1);
        wait_body_reads(&state, 4).await;
        let (status, _, _) =
            call(&state, from_peer(complete("/v1/vision/detection"), PEER_B)).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(state.metrics.rejected(RejectReason::Overloaded), 1);
        a.pop().unwrap().abort();
        wait_inflight(&state, 3).await;
        let (status, _, body) =
            call(&state, from_peer(complete("/v1/vision/detection"), PEER_A)).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        let r: VisionDetectionResponse = serde_json::from_slice(&body).unwrap();
        assert!(!r.success);
        assert!(r.error.as_deref().unwrap().contains("its share"), "{r:?}");
        assert_eq!(state.metrics.rejected(RejectReason::FairShare), 1);
        assert_eq!(state.metrics.rejected(RejectReason::Overloaded), 1);
        assert_eq!(state.metrics.inflight(), 3, "its slot went back");
        let b2 = stalled_from(&state, PEER_B, 1);
        wait_body_reads(&state, 4).await;
        for t in a.into_iter().chain(b).chain(b2) {
            t.abort();
        }
        wait_inflight(&state, 0).await;
    }

    /// The read limit under a small in-flight cap: one client cannot fill the cap on its own.
    #[tokio::test]
    async fn the_read_limit_leaves_room_under_a_small_cap() {
        assert_eq!(peer_read_limit(DEFAULT_MAX_INFLIGHT), BODY_READS_PER_PEER);
        assert_eq!(peer_read_limit(1024), BODY_READS_PER_PEER);
        assert_eq!(peer_read_limit(BODY_READS_PER_PEER), 24);
        // One slow model, queue of 1 to 3.
        assert_eq!(peer_read_limit(INFLIGHT_MARGIN + 1), 13);
        assert_eq!(peer_read_limit(INFLIGHT_MARGIN + 3), 15);
        for cap in 0..4 {
            assert_eq!(
                peer_read_limit(cap),
                cap,
                "a tiny fixed cap keeps its meaning"
            );
        }

        let state = test_state();
        state.metrics.inflight_limit.store(8, Ordering::Relaxed);
        let held = stalled_from(&state, PEER_A, 6);
        wait_body_reads(&state, 6).await;
        let (status, _, _) =
            call(&state, from_peer(complete("/v1/vision/detection"), PEER_A)).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(state.metrics.rejected(RejectReason::PeerBodyReads), 1);
        let other = stalled_from(&state, PEER_B, 2);
        wait_body_reads(&state, 8).await;
        for t in held.into_iter().chain(other) {
            t.abort();
        }
        wait_inflight(&state, 0).await;
    }

    /// Every overload answer is the same document, down to the field order, as a body any
    /// other detection answer has: only the text differs. Blue Iris parses these.
    #[tokio::test]
    async fn overload_answers_keep_the_response_shape() {
        const FIELDS: [&str; 12] = [
            "success",
            "message",
            "error",
            "predictions",
            "count",
            "command",
            "moduleId",
            "executionProvider",
            "canUseGPU",
            "inferenceMs",
            "processMs",
            "analysisRoundTripMs",
        ];
        let state = test_state();
        state.metrics.inflight_limit.store(4, Ordering::Relaxed);
        let held = stalled_from(&state, PEER_A, 3);
        wait_body_reads(&state, 3).await;
        let peer = call(
            &state,
            from_peer(complete("/v1/vision/custom/ipcam-general"), PEER_A),
        )
        .await;
        let last = stalled_from(&state, PEER_B, 1);
        wait_inflight(&state, 4).await;
        let cap = call(
            &state,
            from_peer(complete("/v1/vision/custom/ipcam-general"), PEER_B),
        )
        .await;
        assert_eq!(state.metrics.rejected(RejectReason::PeerBodyReads), 1);
        assert_eq!(state.metrics.rejected(RejectReason::Overloaded), 1);

        let mut seen = Vec::new();
        for (status, headers, body) in [peer, cap] {
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(headers[header::CONTENT_TYPE], "application/json");
            assert!(headers.contains_key(REQUEST_ID_HEADER));
            let text = String::from_utf8(body).unwrap();
            let mut at = 0;
            for f in FIELDS {
                let found = text[at..].find(&format!("\"{f}\":")).expect(f);
                at += found + 1;
            }
            let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
            assert_eq!(v.as_object().unwrap().len(), FIELDS.len(), "{v}");
            assert_eq!(v["success"], false);
            assert_eq!(v["command"], "custom");
            assert_eq!(v["error"], v["message"]);
            assert!(v["message"].as_str().unwrap().contains("overloaded"), "{v}");
            v["message"] = "".into();
            v["error"] = "".into();
            seen.push(v);
        }
        assert_eq!(seen[0], seen[1], "only the text differs");

        for t in held.into_iter().chain(last) {
            t.abort();
        }
        wait_inflight(&state, 0).await;
    }

    /// No peer address (never from the server, which adds it to every request) is no limit.
    #[tokio::test]
    async fn an_upload_without_a_peer_takes_no_read_slot() {
        let state = test_state();
        let mut upload = multipart_of(stalled("/v1/vision/detection")).await;
        let permit = admit(&state, "detect", &mut upload).unwrap();
        assert_eq!(state.metrics.inflight(), 1);
        assert_eq!(state.metrics.body_read_peers(), 0);
        drop(permit);
    }

    /// Discarding an unwanted body is bounded in time too.
    #[tokio::test]
    async fn discarding_a_stalled_body_is_bounded() {
        let mp = multipart_of(stalled("/v1/vision/detection")).await;
        let limit = Duration::from_millis(200);
        let started = Instant::now();
        discard_body_within(mp, limit).await;
        let waited = started.elapsed();
        assert!(waited >= limit && waited < limit + PATIENCE, "{waited:?}");
    }

    /// A complete small body is discarded to its end (the request stream is fully consumed).
    #[tokio::test]
    async fn discard_reads_a_complete_body() {
        let consumed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = consumed.clone();
        let chunks = futures_util::stream::iter([
            Ok::<_, std::io::Error>(Bytes::from_static(IMAGE_HEAD.as_bytes())),
            Ok(Bytes::from_static(b"\r\n--XBOUNDARYX--\r\n")),
        ])
        .chain(futures_util::stream::poll_fn(move |_| {
            flag.store(true, Ordering::SeqCst);
            std::task::Poll::Ready(None)
        }));
        let req = Request::post("/")
            .header(
                header::CONTENT_TYPE,
                "multipart/form-data; boundary=XBOUNDARYX",
            )
            .body(Body::from_stream(chunks))
            .unwrap();
        discard_body(multipart_of(req).await).await;
        assert!(consumed.load(Ordering::SeqCst));
    }

    #[test]
    fn the_test_page_script_sends_the_no_collect_header() {
        // Read at run time: `include_str!` would rebuild this test binary on a page edit.
        let script =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/test.js"))
                .unwrap();
        assert!(
            script.contains(&format!("\"{NO_COLLECT_HEADER}\": \"1\"")),
            "assets/test.js must send {NO_COLLECT_HEADER}"
        );
        let mut h = axum::http::HeaderMap::new();
        assert!(!no_collect(&h));
        h.insert(NO_COLLECT_HEADER, "1".parse().unwrap());
        assert!(no_collect(&h));
    }

    /// What the detection parser made of one body: the image size or the rejection.
    #[derive(Debug, PartialEq)]
    enum Parsed {
        Image(usize),
        Rejected(RejectReason),
    }

    /// Answers like the detection API does for a parse error (`VisionDetectionResponse::error`,
    /// 200, `success: false`), plus the reject reason; `{"success": true, "bytes": n}` otherwise.
    async fn parse_only(upload: Upload) -> Response {
        match parse_detection_body(upload).await {
            Ok((r, _)) => Json(serde_json::json!({ "success": true, "bytes": r.image_data.len() }))
                .into_response(),
            Err(e) => {
                let mut v = serde_json::to_value(VisionDetectionResponse::error(e.message))
                    .expect("response serializes");
                v["reason"] = e.reason.as_str().into();
                Json(v).into_response()
            }
        }
    }

    /// Run `body` (with content type `ct`) through the real `Upload` extractor and
    /// [`parse_detection_body`] behind the router's body limit, and check the answer is JSON:
    /// either an accepted non-empty image or `success: false` with a message.
    async fn parse_via_router(ct: &str, body: Vec<u8>) -> Parsed {
        let app = axum::Router::new()
            .route("/p", axum::routing::post(parse_only))
            .layer(axum::extract::DefaultBodyLimit::max(BODY_LIMIT));
        let req = Request::post("/p")
            .header(header::CONTENT_TYPE, ct)
            .body(Body::from(body))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).expect("a JSON answer");
        if v["success"] == true {
            let n = v["bytes"].as_u64().unwrap() as usize;
            assert!(n > 0, "an accepted upload has an image");
            return Parsed::Image(n);
        }
        assert_eq!(v["success"], false, "{v}");
        assert!(!v["message"].as_str().unwrap().is_empty(), "{v}");
        assert_eq!(v["error"], v["message"], "{v}");
        match v["reason"].as_str().unwrap() {
            "bad_request" => Parsed::Rejected(RejectReason::BadRequest),
            "body_too_large" => Parsed::Rejected(RejectReason::BodyTooLarge),
            other => panic!("unexpected reject reason {other}"),
        }
    }

    /// The same body through the real detection route of a model that cannot take it (the
    /// body is discarded, not parsed): always a JSON `success: false` answer, never a panic.
    async fn discard_via_api(state: &Arc<AppState>, ct: &str, body: Vec<u8>) {
        let req = Request::post("/v1/vision/custom/ipcam-general")
            .header(header::CONTENT_TYPE, ct)
            .body(Body::from(body))
            .unwrap();
        let (status, _, body) = call(state, req).await;
        assert_eq!(status, StatusCode::OK);
        let r: VisionDetectionResponse = serde_json::from_slice(&body).unwrap();
        assert!(!r.success);
    }

    const MP: &str = "multipart/form-data; boundary=XBOUNDARYX";

    /// One `image` part with `data`, then the closing boundary.
    fn image_body(data: &[u8]) -> Vec<u8> {
        let mut b = IMAGE_HEAD.as_bytes()[..IMAGE_HEAD.len() - 2].to_vec();
        b.extend_from_slice(data);
        b.extend_from_slice(b"\r\n--XBOUNDARYX--\r\n");
        b
    }

    /// Crafted malformed multipart bodies: each is answered (JSON, accepted or `success:
    /// false`) without a panic, both by the parser and by the discard path of the API.
    #[tokio::test]
    async fn multipart_parser_survives_crafted_bodies() {
        use Parsed::*;
        use RejectReason::*;
        let part = |headers: &str, data: &str| {
            format!("--XBOUNDARYX\r\n{headers}\r\n\r\n{data}\r\n").into_bytes()
        };
        let img_hdr = "Content-Disposition: form-data; name=\"image\"; filename=\"a.jpg\"";
        let mut cases: Vec<(&str, Vec<u8>, Option<Parsed>)> = vec![
            ("empty body", Vec::new(), Some(Rejected(BadRequest))),
            ("well formed", image_body(b"jpeg"), Some(Image(4))),
            (
                "missing final boundary",
                [IMAGE_HEAD.as_bytes(), b"\r\n"].concat(),
                Some(Rejected(BadRequest)),
            ),
            (
                "boundary never appears",
                b"just some bytes\r\nwithout any boundary".to_vec(),
                Some(Rejected(BadRequest)),
            ),
            (
                "closing boundary with trailing junk",
                [image_body(b"jpeg"), b"\x00\xFFjunk after the end".to_vec()].concat(),
                None,
            ),
            (
                "boundary with trailing junk on its line",
                b"--XBOUNDARYXjunk\r\nContent-Disposition: form-data; name=\"image\"\r\n\r\nx\r\n--XBOUNDARYX--\r\n".to_vec(),
                None,
            ),
            (
                "part with no headers",
                b"--XBOUNDARYX\r\n\r\ndata\r\n--XBOUNDARYX--\r\n".to_vec(),
                Some(Rejected(BadRequest)),
            ),
            (
                "header line over 8 KiB",
                [
                    part(&format!("{img_hdr}\r\nX-Long: {}", "a".repeat(9 * 1024)), "x"),
                    b"--XBOUNDARYX--\r\n".to_vec(),
                ]
                .concat(),
                None,
            ),
            (
                "nested multipart part",
                [
                    part(
                        "Content-Disposition: form-data; name=\"inner\"\r\n\
                         Content-Type: multipart/mixed; boundary=INNER",
                        "--INNER\r\nContent-Type: text/plain\r\n\r\nhi\r\n--INNER--",
                    ),
                    part(img_hdr, "jpeg"),
                    b"--XBOUNDARYX--\r\n".to_vec(),
                ]
                .concat(),
                Some(Image(4)),
            ),
            (
                "LF-only line endings",
                b"--XBOUNDARYX\nContent-Disposition: form-data; name=\"image\"; filename=\"a.jpg\"\n\njpeg\n--XBOUNDARYX--\n".to_vec(),
                None,
            ),
            (
                "non-UTF-8 field name",
                [
                    b"--XBOUNDARYX\r\nContent-Disposition: form-data; name=\"\xFF\xFE\x80\"\r\n\r\nv\r\n".to_vec(),
                    part(img_hdr, "jpeg"),
                    b"--XBOUNDARYX--\r\n".to_vec(),
                ]
                .concat(),
                None,
            ),
            (
                "duplicated image fields (the last one wins)",
                [
                    part(img_hdr, "first"),
                    part(img_hdr, "second!"),
                    b"--XBOUNDARYX--\r\n".to_vec(),
                ]
                .concat(),
                Some(Image(7)),
            ),
            (
                "empty image field",
                [part(img_hdr, ""), b"--XBOUNDARYX--\r\n".to_vec()].concat(),
                Some(Rejected(BadRequest)),
            ),
        ];
        let mut many = Vec::new();
        for _ in 0..10_000 {
            many.extend_from_slice(b"--XBOUNDARYX\r\n\r\n\r\n");
        }
        many.extend_from_slice(b"--XBOUNDARYX--\r\n");
        cases.push(("10k empty parts", many, Some(Rejected(BadRequest))));

        let state = test_state();
        for (what, body, want) in cases {
            let got = parse_via_router(MP, body.clone()).await;
            if let Some(want) = want {
                assert_eq!(got, want, "{what}");
            }
            discard_via_api(&state, MP, body).await;
        }
        // A content type without a boundary, and a multipart type that is not form-data.
        for ct in [
            "multipart/form-data",
            "multipart/mixed; boundary=XBOUNDARYX",
        ] {
            let got = parse_via_router(ct, image_body(b"jpeg")).await;
            assert_eq!(got, Rejected(BadRequest), "{ct}");
            discard_via_api(&state, ct, image_body(b"jpeg")).await;
        }
    }

    /// A body of exactly [`BODY_LIMIT`] bytes is accepted; one byte more is `body_too_large`.
    #[tokio::test]
    async fn multipart_body_at_the_limit_and_one_byte_over() {
        let overhead = image_body(b"").len();
        let at = image_body(&vec![b'x'; BODY_LIMIT - overhead]);
        assert_eq!(at.len(), BODY_LIMIT);
        assert_eq!(
            parse_via_router(MP, at).await,
            Parsed::Image(BODY_LIMIT - overhead)
        );
        let over = image_body(&vec![b'x'; BODY_LIMIT - overhead + 1]);
        assert_eq!(over.len(), BODY_LIMIT + 1);
        assert_eq!(
            parse_via_router(MP, over).await,
            Parsed::Rejected(RejectReason::BodyTooLarge)
        );
    }

    /// Deterministic byte soup (seeded xorshift, 200 bodies of 0..4 KiB, some framed by the
    /// boundary): the parser and the API's discard path answer every one without a panic.
    #[tokio::test]
    async fn multipart_parser_survives_random_bodies() {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        // Fragments that make the soup look like multipart now and then.
        const PIECES: [&[u8]; 8] = [
            b"--XBOUNDARYX",
            b"--XBOUNDARYX--",
            b"\r\n",
            b"\n",
            b"Content-Disposition: form-data; name=\"image\"; filename=\"a.jpg\"",
            b"Content-Disposition: form-data; name=\"min_confidence\"",
            b"\r\n\r\n",
            b"Content-Type: multipart/mixed; boundary=XBOUNDARYX",
        ];
        let state = test_state();
        for i in 0..200 {
            let len = (next() % 4096) as usize;
            let mut body = Vec::with_capacity(len + 64);
            while body.len() < len {
                let r = next();
                if r % 4 == 0 {
                    body.extend_from_slice(PIECES[(r >> 8) as usize % PIECES.len()]);
                } else {
                    body.push((r >> 16) as u8);
                }
            }
            body.truncate(len);
            if i % 3 == 0 {
                body.splice(0..0, b"--XBOUNDARYX\r\n".iter().copied());
            }
            let _ = parse_via_router(MP, body.clone()).await;
            discard_via_api(&state, MP, body).await;
        }
    }

    /// The in-flight cap under a burst: `limit + 8` concurrent requests whose uploads stall;
    /// exactly `limit` hold a slot and the 8 others are answered 503 quickly and counted.
    #[tokio::test]
    async fn burst_over_the_inflight_cap_is_rejected_fast() {
        const LIMIT: usize = 2;
        let state = test_state();
        let _drains = all_drains(&state);
        state.metrics.inflight_limit.store(LIMIT, Ordering::Relaxed);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let tasks: Vec<_> = (0..LIMIT + 8)
            .map(|i| {
                let st = state.clone();
                let tx = tx.clone();
                let uri = if i % 2 == 0 {
                    "/v1/vision/detection"
                } else {
                    "/v1/vision/custom/ipcam-general"
                };
                tokio::spawn(async move {
                    let started = Instant::now();
                    let (status, _, body) = call(&st, stalled(uri)).await;
                    let _ = tx.send((status, body, started.elapsed()));
                })
            })
            .collect();
        drop(tx);
        for _ in 0..8 {
            let (status, body, took) = tokio::time::timeout(PATIENCE, rx.recv())
                .await
                .expect("8 requests are rejected without waiting for their upload")
                .unwrap();
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            let r: VisionDetectionResponse = serde_json::from_slice(&body).unwrap();
            assert!(!r.success);
            assert!(r.error.as_deref().unwrap().contains("overloaded"), "{r:?}");
            // The rejection does no I/O (see the direct test); the admitted requests are only
            // answered at this deadline.
            assert!(took < MULTIPART_READ_TIMEOUT, "{took:?}");
        }
        wait_inflight(&state, LIMIT).await;
        assert_eq!(state.metrics.rejected(RejectReason::Overloaded), 8);
        let text = crate::metrics::render_prometheus(&state.metrics, &[]);
        assert!(text.contains("blue_onyx_prism_requests_rejected_total{reason=\"overloaded\"} 8"));
        assert!(rx.try_recv().is_err(), "the admitted requests still wait");
        for t in tasks {
            t.abort();
        }
        wait_inflight(&state, 0).await;
    }

    /// R5's bound: a stalling client fills [`OVERLOAD_DRAINS`] and no more. Past that a refusal
    /// is answered at once with its body untouched, a drain holds no in-flight slot, and every
    /// drain ends at the deadline with its slot back.
    #[tokio::test]
    async fn stalled_refusals_fill_the_drain_slots_and_no_more() {
        let state = test_state();
        state.metrics.inflight_limit.store(1, Ordering::Relaxed);
        let held = state.metrics.try_begin_detection(1).unwrap();
        let started = Instant::now();
        let drains = stalled_from(&state, PEER_A, OVERLOAD_DRAINS);
        wait_body_reads(&state, OVERLOAD_DRAINS).await;
        assert_eq!(state.metrics.body_read_peers(), 1, "one pool for everyone");
        assert_eq!(state.metrics.inflight(), 1, "drains take no in-flight slot");

        let quick = Instant::now();
        let (status, _, _) = call(&state, from_peer(stalled("/v1/vision/detection"), PEER_B)).await;
        assert!(quick.elapsed() < DISCARD_TIMEOUT, "not waited for");
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

        for d in drains {
            let (status, headers, body) = d.await.unwrap();
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            assert!(headers.contains_key(REQUEST_ID_HEADER));
            let r: VisionDetectionResponse = serde_json::from_slice(&body).unwrap();
            assert!(r.error.as_deref().unwrap().contains("overloaded"), "{r:?}");
        }
        let waited = started.elapsed();
        assert!(
            waited >= DISCARD_TIMEOUT && waited < DISCARD_TIMEOUT + PATIENCE,
            "{waited:?}"
        );
        assert_eq!(state.metrics.body_reads(), 0);
        assert_eq!(state.metrics.body_read_peers(), 0);
        assert_eq!(
            state.metrics.rejected(RejectReason::Overloaded),
            OVERLOAD_DRAINS as u64 + 1
        );
        drop(held);
    }

    /// A body that declares more than [`DISCARD_LIMIT`] can never end within it: the refusal is
    /// answered at once, with no drain slot taken, and hyper closes the connection.
    #[tokio::test]
    async fn a_refused_upload_over_the_limit_is_not_read() {
        let state = test_state();
        state.metrics.inflight_limit.store(1, Ordering::Relaxed);
        let held = state.metrics.try_begin_detection(1).unwrap();
        let mut req = stalled("/v1/vision/detection");
        req.headers_mut().insert(
            header::CONTENT_LENGTH,
            HeaderValue::from(DISCARD_LIMIT as u64 + 1),
        );
        let started = Instant::now();
        let (status, _, _) = call(&state, req).await;
        assert!(started.elapsed() < DISCARD_TIMEOUT, "not waited for");
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

        // Without a declared length the byte count stops it, the end never reached.
        let chunk = Bytes::from(vec![0u8; 1024 * 1024]);
        let (body, reached_the_end) = tracked_body(vec![chunk; DISCARD_LIMIT / (1024 * 1024) + 2]);
        let req = Request::post("/v1/vision/detection")
            .header(header::CONTENT_TYPE, MP)
            .body(body)
            .unwrap();
        let (status, _, _) = call(&state, req).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(!reached_the_end.load(Ordering::SeqCst));
        assert_eq!(state.metrics.body_reads(), 0);
        drop(held);
    }

    /// Not even multipart: a refused raw post is discarded the same way, and a discard does not
    /// stop at a part it cannot parse (the bytes after it would close the connection).
    #[tokio::test]
    async fn a_refused_body_is_discarded_whatever_it_holds() {
        let state = test_state();
        state.metrics.inflight_limit.store(1, Ordering::Relaxed);
        let held = state.metrics.try_begin_detection(1).unwrap();
        for ct in ["image/jpeg", MP] {
            let garbage = Bytes::from_static(b"--XBOUNDARYX\r\nno header end, then bytes");
            let (body, consumed) = tracked_body(vec![garbage.clone(), garbage]);
            let req = Request::post("/v1/vision/custom/ipcam-general")
                .header(header::CONTENT_TYPE, ct)
                .body(body)
                .unwrap();
            let (status, _, _) = call(&state, req).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{ct}");
            assert!(consumed.load(Ordering::SeqCst), "{ct}: read to its end");
        }
        drop(held);
    }

    /// A complete HTTP/1.1 answer from `s`: status and body (by `Content-Length`).
    async fn read_answer(s: &mut tokio::net::TcpStream) -> std::io::Result<(u16, Vec<u8>)> {
        use tokio::io::AsyncReadExt;
        let mut got = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            if let Some(end) = got.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&got[..end]).to_ascii_lowercase();
                let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
                let len: usize = head
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .unwrap()
                    .trim()
                    .parse()
                    .unwrap();
                if got.len() >= end + 4 + len {
                    return Ok((status, got[end + 4..end + 4 + len].to_vec()));
                }
            }
            match s.read(&mut chunk).await? {
                0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                n => got.extend_from_slice(&chunk[..n]),
            }
        }
    }

    /// R5, on a real socket: a client that sends its whole upload to an overloaded server reads
    /// the full 503, and the same keep-alive connection serves its next request. One rejection
    /// costs one frame, not two.
    #[tokio::test]
    async fn an_overload_503_leaves_the_connection_usable() {
        use tokio::io::AsyncWriteExt;
        const UPLOADS: usize = 3;
        let state = test_state();
        state.metrics.inflight_limit.store(1, Ordering::Relaxed);
        let held = state.metrics.try_begin_detection(1).unwrap();
        let listeners = crate::server::bind([127, 0, 0, 1].into(), 0).await.unwrap();
        let port = listeners.v4.local_addr().unwrap().port();
        let token = tokio_util::sync::CancellationToken::new();
        let server = tokio::spawn(crate::server::serve_on(
            listeners,
            state.clone().into(),
            token.clone(),
        ));

        let body = image_body(&vec![b'x'; 4 * 1024 * 1024]);
        let head = format!(
            "POST /v1/vision/detection HTTP/1.1\r\nHost: localhost\r\nContent-Type: {MP}\r\n\
             Content-Length: {}\r\n\r\n",
            body.len()
        );
        let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();
        for _ in 0..UPLOADS {
            s.write_all(head.as_bytes()).await.unwrap();
            s.write_all(&body).await.expect("the upload is read");
            let (status, answer) = read_answer(&mut s).await.expect("the answer arrives whole");
            assert_eq!(status, 503);
            let r: VisionDetectionResponse = serde_json::from_slice(&answer).unwrap();
            assert!(r.error.as_deref().unwrap().contains("overloaded"), "{r:?}");
        }
        assert_eq!(
            state.metrics.rejected(RejectReason::Overloaded),
            UPLOADS as u64
        );

        // The room is back: the very same connection is served normally.
        drop(held);
        s.write_all(head.as_bytes()).await.unwrap();
        s.write_all(&body).await.unwrap();
        let (status, answer) = read_answer(&mut s)
            .await
            .expect("served on the same socket");
        assert_eq!(status, 200);
        let r: VisionDetectionResponse = serde_json::from_slice(&answer).unwrap();
        assert!(
            !r.success && r.error.is_some(),
            "the test model failed: {r:?}"
        );
        assert_eq!(state.metrics.body_read_peers(), 0);

        token.cancel();
        drop(s);
        let _ = tokio::time::timeout(Duration::from_secs(20), server).await;
    }

    /// An upload of `image` (one chunk per entry of `chunks`) with a `min_confidence` part
    /// before it, with no declared length.
    fn chunked_upload(chunks: &[&[u8]]) -> (Body, Arc<std::sync::atomic::AtomicBool>) {
        let mut parts = vec![Bytes::from(
            "--XBOUNDARYX\r\nContent-Disposition: form-data; name=\"min_confidence\"\r\n\r\n0.4\r\n",
        )];
        parts.push(Bytes::from(&IMAGE_HEAD.as_bytes()[..IMAGE_HEAD.len() - 2]));
        parts.extend(chunks.iter().map(|c| Bytes::copy_from_slice(c)));
        parts.push(Bytes::from_static(b"\r\n--XBOUNDARYX--\r\n"));
        tracked_body(parts)
    }

    /// [`chunked_upload`]'s body delivered one chunk per poll (the parser sees each chunk on its
    /// own instead of everything at once).
    fn trickled(chunks: &[&[u8]]) -> Body {
        let mut parts = vec![Bytes::from(
            "--XBOUNDARYX\r\nContent-Disposition: form-data; name=\"min_confidence\"\r\n\r\n0.4\r\n",
        )];
        parts.push(Bytes::from(&IMAGE_HEAD.as_bytes()[..IMAGE_HEAD.len() - 2]));
        parts.extend(chunks.iter().map(|c| Bytes::copy_from_slice(c)));
        parts.push(Bytes::from_static(b"\r\n--XBOUNDARYX--\r\n"));
        Body::from_stream(futures_util::stream::iter(parts).then(|c| async move {
            tokio::task::yield_now().await;
            Ok::<_, std::io::Error>(c)
        }))
    }

    /// `req` with the router's body limit ([`BODY_LIMIT`]) as the router's layer sets it (without
    /// it the multipart extractor falls back to axum's 2 MB default).
    async fn with_body_limit(req: Request) -> Request {
        use tower::{Layer, ServiceExt};
        let svc = axum::extract::DefaultBodyLimit::max(BODY_LIMIT).layer(tower::service_fn(
            |req: Request| async move { Ok::<_, Infallible>(req) },
        ));
        svc.oneshot(req)
            .await
            .unwrap_or_else(|never| match never {})
    }

    fn post(body: Body) -> Request {
        Request::post("/")
            .header(header::CONTENT_TYPE, MP)
            .body(body)
            .unwrap()
    }

    /// The declared `Content-Length` reserves the image buffer, charged up front; a length past
    /// the budget or [`BODY_LIMIT`] (a lie, or simply too big) allocates nothing ahead.
    #[tokio::test]
    async fn content_length_reserves_within_the_limits() {
        assert_eq!(upload_reserve(None), 0);
        assert_eq!(upload_reserve(Some(0)), 0);
        assert_eq!(upload_reserve(Some(300_000)), 300_000);
        assert_eq!(
            upload_reserve(Some(UPLOAD_RESERVE_CAP as u64)),
            UPLOAD_RESERVE_CAP
        );
        // A lying or huge length reserves at most the cap: one address cannot allocate the
        // budget with headers alone.
        assert_eq!(upload_reserve(Some(BODY_LIMIT as u64)), UPLOAD_RESERVE_CAP);
        const { assert!(BODY_READS_PER_PEER * UPLOAD_RESERVE_CAP <= body_budget::UPLOAD_BUDGET / 4) };
        assert_eq!(upload_reserve(Some(BODY_LIMIT as u64 + 1)), 0);
        assert_eq!(upload_reserve(Some(u64::MAX)), 0);

        let budget = body_budget::leaked(1 << 20);
        let mut charge = budget.charge();
        let buf = reserved_buffer(&mut charge, 4096);
        assert!(buf.capacity() >= 4096);
        assert_eq!(
            (charge.held(), budget.used()),
            (4096, 4096),
            "charged up front"
        );
        drop(charge);
        let mut charge = budget.charge();
        let buf = reserved_buffer(&mut charge, BODY_LIMIT);
        assert_eq!(buf.capacity(), 0, "no room in the budget: nothing reserved");
        assert_eq!((charge.held(), budget.used()), (0, 0));
        drop(charge);

        // End to end: an honest length holds its reservation while the image lives; the image
        // is the same bytes either way.
        let image = vec![5u8; 5000];
        let body = image_body(&image);
        let declared = body.len();
        let req = Request::post("/")
            .header(header::CONTENT_TYPE, MP)
            .header(header::CONTENT_LENGTH, declared)
            .body(Body::from(body))
            .unwrap();
        let mut upload = multipart_of(req).await;
        upload.budget = budget;
        let (req, _) = parse_detection_body(upload).await.unwrap();
        assert_eq!(req.image_data, image);
        assert_eq!(budget.used(), declared, "the reservation, charged");
        drop(req);
        assert_eq!(budget.used(), 0);

        // A length larger than the budget (a lying client): read as before, chunk by chunk.
        let small = body_budget::leaked(64 << 10);
        let req = Request::post("/")
            .header(header::CONTENT_TYPE, MP)
            .header(header::CONTENT_LENGTH, BODY_LIMIT)
            .body(Body::from(image_body(&image)))
            .unwrap();
        let mut upload = multipart_of(req).await;
        upload.budget = small;
        let (req, _) = parse_detection_body(upload).await.unwrap();
        assert_eq!(req.image_data, image);
        assert_eq!(small.used(), image.len(), "the image only");
        drop(req);
        assert_eq!(small.used(), 0);
    }

    /// M7: the image's bytes stay charged while any clone of them lives (the worker, the
    /// collector), a text part's only while it is read.
    #[tokio::test]
    async fn upload_bytes_are_charged_while_the_image_lives() {
        let budget = body_budget::leaked(1 << 20);
        let (body, _) = chunked_upload(&[&[7u8; 3000], &[8u8; 2000]]);
        let mut upload = multipart_of(post(body)).await;
        upload.budget = budget;
        let (req, fields) = parse_detection_body(upload).await.unwrap();
        assert_eq!(fields["min_confidence"], "0.4");
        assert_eq!(req.image_data.len(), 5000);
        // The image's buffer only, for its capacity (at most double what it holds).
        let used = budget.used();
        assert!((5000..=10_000).contains(&used), "{used}");
        let kept = req.image_data.clone();
        drop(req);
        assert_eq!(budget.used(), used);
        drop(kept);
        assert_eq!(budget.used(), 0);
        assert_eq!(budget.rejected(), 0);
    }

    /// A multipart body of `parts` (name, data) and then the image `data`.
    fn fields_then_image(parts: &[(&str, Vec<u8>)], image: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        for (name, data) in parts {
            b.extend_from_slice(
                format!("--XBOUNDARYX\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n")
                    .as_bytes(),
            );
            b.extend_from_slice(data);
            b.extend_from_slice(b"\r\n");
        }
        b.extend_from_slice(&image_body(image));
        b
    }

    async fn parse_fields(
        body: Vec<u8>,
        budget: &'static UploadBudget,
    ) -> Result<(VisionDetectionRequest, HashMap<String, String>), BodyError> {
        let mut upload = multipart_of(post(Body::from(body))).await;
        upload.budget = budget;
        parse_detection_body(upload).await
    }

    /// [`parse_fields`] with the body arriving in 16 KiB chunks, as from a socket (S2b: every
    /// chunk is charged while the parser holds it, so one 1 MiB chunk is 1 MiB held).
    async fn parse_fields_trickled(
        body: Vec<u8>,
        budget: &'static UploadBudget,
    ) -> Result<(VisionDetectionRequest, HashMap<String, String>), BodyError> {
        let chunks: Vec<Bytes> = body.chunks(16 << 10).map(Bytes::copy_from_slice).collect();
        let body = Body::from_stream(futures_util::stream::iter(chunks).then(|c| async move {
            tokio::task::yield_now().await;
            Ok::<_, std::io::Error>(c)
        }));
        let mut upload = multipart_of(post(body)).await;
        upload.budget = budget;
        parse_detection_body(upload).await
    }

    /// RA-097: what Blue Iris and CodeProject.AI clients send is accepted; only `model` and
    /// `min_confidence` are kept, other fields (a 1 MiB one included) are dropped without being
    /// buffered, their chunks given back as they are read (S2b: charged only while the parser
    /// holds them).
    #[tokio::test]
    async fn unread_fields_are_dropped_and_client_fields_accepted() {
        // A quarter of the dropped field: the parser reads a few chunks ahead (one more per poll,
        // charged while it holds them), never the field whole.
        let budget = body_budget::leaked(256 << 10);
        let body = fields_then_image(
            &[
                ("typ", b"person".to_vec()),
                ("api_key", b"abc123".to_vec()),
                ("blob", vec![b'z'; 1 << 20]),
                ("min_confidence", b" 0.4 ".to_vec()),
                ("model", b"ipcam-general".to_vec()),
            ],
            b"jpeg",
        );
        let (req, fields) = parse_fields_trickled(body, budget).await.unwrap();
        assert_eq!(req.image_data.as_ref(), b"jpeg");
        assert_eq!(req.min_confidence, 0.4);
        let mut names: Vec<&str> = fields.keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(names, ["min_confidence", "model"]);
        assert_eq!(fields["model"], "ipcam-general");
        assert_eq!(
            budget.rejected(),
            0,
            "the dropped field was never held whole"
        );
        drop(req);
        assert_eq!(budget.used(), 0);
    }

    /// RA-097: a kept text field over [`MAX_TEXT_FIELD`] and a body of more than [`MAX_FIELDS`]
    /// parts are bad requests that say what to send; at the limits they are fine.
    #[tokio::test]
    async fn oversized_kept_fields_and_too_many_parts_are_refused() {
        let budget = body_budget::leaked(1 << 20);
        for name in ["model", "min_confidence"] {
            let at = fields_then_image(&[(name, vec![b'1'; MAX_TEXT_FIELD])], b"jpeg");
            assert!(
                parse_fields(at, budget).await.is_ok(),
                "{name} at the limit"
            );
            let over = fields_then_image(&[(name, vec![b'1'; MAX_TEXT_FIELD + 1])], b"jpeg");
            let e = parse_fields(over, budget).await.unwrap_err();
            assert_eq!(e.reason, RejectReason::BadRequest);
            assert_eq!(e.status, StatusCode::OK);
            assert!(e.message.contains(&format!("'{name}'")), "{}", e.message);
            assert!(e.message.contains("send a short value"), "{}", e.message);
        }
        let parts =
            |n: usize| -> Vec<(&str, Vec<u8>)> { (0..n).map(|_| ("typ", b"x".to_vec())).collect() };
        let ok = fields_then_image(&parts(MAX_FIELDS - 1), b"jpeg");
        assert!(parse_fields(ok, budget).await.is_ok(), "{MAX_FIELDS} parts");
        let many = fields_then_image(&parts(MAX_FIELDS), b"jpeg");
        let e = parse_fields(many, budget).await.unwrap_err();
        assert_eq!(e.reason, RejectReason::BadRequest);
        assert!(
            e.message.contains("more than 32 multipart fields"),
            "{}",
            e.message
        );
        assert_eq!(budget.used(), 0);
    }

    /// M7: a read past the budget is a 503 counted apart, its bytes go back, and the rest of the
    /// upload is discarded so the connection stays usable.
    #[tokio::test]
    async fn an_upload_past_the_budget_is_refused_and_drained() {
        let state = test_state();
        let budget = body_budget::leaked(4096);
        let (body, consumed) = chunked_upload(&[&[1u8; 3000], &[2u8; 3000], &[3u8; 3000]]);
        let mut upload = multipart_of(from_peer(post(body), PEER_A)).await;
        upload.budget = budget;
        let _permit = admit(&state, "detect", &mut upload).unwrap();
        let err = parse_detection_body(upload).await.unwrap_err();
        assert_eq!(err.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(err.reason, body_budget::REJECT_REASON);
        assert!(err.message.contains("overloaded"), "{}", err.message);
        assert_eq!(budget.used(), 0, "nothing stays charged");
        assert_eq!(budget.rejected(), 1);
        assert!(
            consumed.load(Ordering::SeqCst),
            "the rest was read and dropped"
        );
        assert_eq!(
            state.metrics.body_reads(),
            0,
            "drain and read slots are back"
        );
        err.record(&state);
        assert_eq!(state.metrics.rejected(body_budget::REJECT_REASON), 1);

        // Every drain slot held: refused just the same, at once: the rest (which never ends
        // here) is not waited for.
        let _drains = all_drains(&state);
        let head = Bytes::from(&IMAGE_HEAD.as_bytes()[..IMAGE_HEAD.len() - 2]);
        let stream = futures_util::stream::iter([
            Ok::<_, std::io::Error>(head),
            Ok(Bytes::from(vec![1u8; 5000])),
        ])
        .chain(futures_util::stream::pending());
        let mut upload = multipart_of(from_peer(post(Body::from_stream(stream)), PEER_A)).await;
        upload.budget = budget;
        let _permit = admit(&state, "detect", &mut upload).unwrap();
        let started = Instant::now();
        let err = parse_detection_body(upload).await.unwrap_err();
        assert!(started.elapsed() < MULTIPART_READ_TIMEOUT, "not drained");
        assert_eq!(err.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(budget.used(), 0);
        assert_eq!(budget.rejected(), 2);
    }

    /// M7: a declared length that does not fit is refused at admission, before any read, with
    /// the overload answer (and its drain).
    #[tokio::test]
    async fn a_declared_length_past_the_budget_is_refused_at_admission() {
        let state = test_state();
        let budget = body_budget::leaked(100);
        let body = image_body(&[0u8; 500]);
        let req = Request::post("/")
            .header(header::CONTENT_TYPE, MP)
            .header(header::CONTENT_LENGTH, body.len())
            .body(Body::from(body))
            .unwrap();
        let mut upload = multipart_of(from_peer(req, PEER_A)).await;
        upload.budget = budget;
        let resp = admit(&state, "custom", &mut upload).unwrap_err();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(budget.rejected(), 1);
        assert_eq!(state.metrics.rejected(body_budget::REJECT_REASON), 1);
        assert_eq!(state.metrics.inflight(), 0, "its permit went back");
        assert_eq!(state.metrics.body_reads(), 0, "no read slot taken");
        // Past BODY_LIMIT a length is the too-large answer's business, not the budget's.
        let req = Request::post("/")
            .header(header::CONTENT_TYPE, MP)
            .header(header::CONTENT_LENGTH, BODY_LIMIT + 1)
            .body(Body::empty())
            .unwrap();
        let mut upload = multipart_of(from_peer(req, PEER_A)).await;
        upload.budget = budget;
        assert!(admit(&state, "detect", &mut upload).is_ok());
    }

    /// S2b: a part's headers are held by the multipart parser until their blank line arrives, so
    /// a client could park up to the body limit there, outside the image's charge. Every byte
    /// the parser receives is charged as it arrives: a 30 MB part header trickled in 64 KiB
    /// chunks is charged while it is read and refused (503, counted as `upload_budget`) once the
    /// budget is full; its bytes go back.
    #[tokio::test]
    async fn a_trickled_huge_part_header_is_charged_and_refused() {
        let budget = body_budget::leaked(8 << 20);
        let seen = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let peak = seen.clone();
        let head = Bytes::from_static(
            b"--XBOUNDARYX\r\nContent-Disposition: form-data; name=\"image\"; \
              filename=\"t.jpg\"\r\nX-Pad: ",
        );
        let pad = (0..480).map(|_| Bytes::from(vec![b'a'; 64 << 10]));
        let tail = Bytes::from_static(b"\r\n\r\njpeg\r\n--XBOUNDARYX--\r\n");
        let chunks: Vec<Bytes> = std::iter::once(head).chain(pad).chain([tail]).collect();
        let stream = futures_util::stream::iter(chunks).then(move |c| {
            peak.fetch_max(budget.used(), Ordering::SeqCst);
            async move {
                tokio::task::yield_now().await;
                Ok::<_, std::io::Error>(c)
            }
        });
        let req = with_body_limit(post(Body::from_stream(stream))).await;
        let mut upload = multipart_of(req).await;
        upload.budget = budget;
        let err = parse_detection_body(upload).await.unwrap_err();
        assert_eq!(
            err.status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{}",
            err.message
        );
        assert_eq!(err.reason, body_budget::REJECT_REASON);
        assert!(
            seen.load(Ordering::SeqCst) >= 6 << 20,
            "the header was charged while it arrived: peak {}",
            seen.load(Ordering::SeqCst)
        );
        assert_eq!(budget.used(), 0, "given back");
        assert_eq!(budget.rejected(), 1);
    }

    /// S2b: the image buffer is charged for what it allocated, not only for the bytes in it: many
    /// small chunks grow it past its length, and the charge covers its capacity; the parser's
    /// own charge for those bytes went back, so nothing is counted twice.
    #[tokio::test]
    async fn the_image_charge_covers_the_buffer_capacity() {
        let budget = body_budget::leaked(1 << 20);
        let chunk = [7u8; 1000];
        let chunks: Vec<&[u8]> = std::iter::repeat_n(&chunk[..], 37).collect();
        let mut upload = multipart_of(post(trickled(&chunks))).await;
        upload.budget = budget;
        let (req, _) = parse_detection_body(upload).await.unwrap();
        assert_eq!(req.image_data.len(), 37_000);
        let used = budget.used();
        assert!(used >= 37_000, "{used}");
        assert!(used <= 2 * 37_000, "{used}: charged once, not twice");
        drop(req);
        assert_eq!(budget.used(), 0);
        // The charge is the capacity read_charged reports.
        let req = post(trickled(&chunks));
        let wire = Wire::new(budget, None);
        let mp = multipart_stream(req, &wire).await.ok().unwrap();
        let mut fields = mp;
        let mut field = loop {
            let f = fields.next_field().await.unwrap().unwrap();
            if f.name() == Some("image") {
                break f;
            }
        };
        let (buf, charge) = read_charged(&mut field, &wire, budget, 0).await.unwrap();
        assert!(
            charge.held() >= buf.capacity(),
            "{} < {}",
            charge.held(),
            buf.capacity()
        );
        assert!(buf.capacity() > buf.len(), "grew past its length");
    }

    /// M7: a client hang-up and a stalled read give their bytes back.
    #[tokio::test]
    async fn a_hang_up_or_a_stall_mid_read_gives_the_bytes_back() {
        let budget = body_budget::leaked(1 << 20);
        let head = Bytes::from(&IMAGE_HEAD.as_bytes()[..IMAGE_HEAD.len() - 2]);
        let stream = futures_util::stream::iter([
            Ok(head.clone()),
            Ok(Bytes::from(vec![9u8; 4000])),
            Err(std::io::Error::from(std::io::ErrorKind::ConnectionReset)),
        ]);
        let mut upload = multipart_of(post(Body::from_stream(stream))).await;
        upload.budget = budget;
        let err = parse_detection_body(upload).await.unwrap_err();
        assert_eq!(err.status, StatusCode::OK);
        assert_eq!(budget.used(), 0);

        let stream = futures_util::stream::iter([
            Ok::<_, std::io::Error>(head),
            Ok(Bytes::from(vec![9u8; 4000])),
        ])
        .chain(futures_util::stream::pending());
        let mut upload = multipart_of(post(Body::from_stream(stream))).await;
        upload.budget = budget;
        let err = parse_body_within(upload, Duration::from_millis(200))
            .await
            .unwrap_err();
        assert_eq!(err.reason, RejectReason::BodyTimeout);
        assert_eq!(budget.used(), 0);
    }

    /// A normal load never comes near the budget: many uploads of the largest size fit at once,
    /// and a Blue Iris frame is a few hundred kB, a hundredth of that.
    #[test]
    fn the_budget_holds_many_largest_uploads() {
        const { assert!(body_budget::UPLOAD_BUDGET / BODY_LIMIT >= 32) };
        assert!(body_budget::UPLOADS.limit() == body_budget::UPLOAD_BUDGET);
    }

    /// M2: the upload name is cut at the request edge.
    #[tokio::test]
    async fn a_long_image_name_is_cut_at_the_request_edge() {
        let name = "Ü".repeat(300);
        let body = format!(
            "--XBOUNDARYX\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n\r\njpeg\r\n--XBOUNDARYX--\r\n"
        );
        let (req, _) = parse_detection_body(multipart_of(post(Body::from(body))).await)
            .await
            .unwrap();
        assert!(req.image_name.len() <= crate::text::MAX_NAME_BYTES);
        assert!(req.image_name.len() >= crate::text::MAX_NAME_BYTES - 1);
        assert!(name.starts_with(&req.image_name));
    }

    /// The admission guard itself: with every slot held, each further `admit` answers the
    /// overloaded 503 and counts it. It is a plain function, so it cannot wait for a slot: the
    /// slots are still held when it returns.
    #[tokio::test]
    async fn admit_rejects_at_once_when_every_slot_is_held() {
        let state = test_state();
        state.metrics.inflight_limit.store(3, Ordering::Relaxed);
        let mut upload = multipart_of(from_peer(stalled("/"), PEER_A)).await;
        let held: Vec<_> = (0..3)
            .map(|_| admit(&state, "detect", &mut upload).unwrap())
            .collect();
        upload.read_slot = None;
        for n in 1..=8u64 {
            let resp = admit(&state, "custom", &mut upload).unwrap_err();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(state.metrics.rejected(RejectReason::Overloaded), n);
            assert_eq!(state.metrics.inflight(), 3);
            let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap();
            let r: VisionDetectionResponse = serde_json::from_slice(&body).unwrap();
            assert!(!r.success && r.command == "custom", "{r:?}");
        }
        drop(held);
        assert_eq!(state.metrics.inflight(), 0);
        assert!(admit(&state, "detect", &mut upload).is_ok());
    }

    /// RA-108: a camera calling a removed model at frame rate logs one line per interval, with
    /// the count held back and the latest (shortened) name, and counts every request.
    #[test]
    fn unknown_model_requests_log_once_per_interval() {
        use tracing_subscriber::layer::SubscriberExt as _;
        let metrics = Metrics::new("0");
        let every = u64::try_from(crate::metrics::LOG_THROTTLE_INTERVAL.as_millis()).unwrap();
        let buf = crate::logbuf::LogBuffer::new(100);
        let sub = tracing_subscriber::registry().with(buf.clone());
        let long = "x".repeat(10_000);
        let logged: Vec<bool> = tracing::subscriber::with_default(sub, || {
            tracing::callsite::rebuild_interest_cache();
            let mut logged = Vec::new();
            for i in 0..50u64 {
                logged.push(note_unknown_model(&metrics, 1_000 + i, "old-cam", "r1"));
            }
            logged.push(note_unknown_model(&metrics, 1_000 + every, &long, "r2"));
            logged
        });
        assert_eq!(logged.iter().filter(|l| **l).count(), 2, "{logged:?}");
        assert!(logged[0] && logged[50]);
        assert_eq!(metrics.rejected(RejectReason::UnknownModel), 51);
        let lines: Vec<String> = buf
            .since(0, None, 100)
            .entries
            .into_iter()
            .map(|e| e.message)
            .filter(|m| m.contains("unknown model"))
            .collect();
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(
            lines[0].contains("similar_since_last_warning=0"),
            "{}",
            lines[0]
        );
        assert!(
            lines[1].contains("similar_since_last_warning=49"),
            "{}",
            lines[1]
        );
        assert!(lines[1].contains("request_id=r2"), "{}", lines[1]);
        assert!(
            lines[1].len() < 600,
            "the client's name is shortened: {}",
            lines[1]
        );
    }
}
