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
mod tests;
