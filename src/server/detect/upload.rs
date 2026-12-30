//! A detection upload ([`Upload`]) from the first byte to the parsed request: the multipart parser
//! ([`parse_detection_body`]), every byte charged to the upload budget ([`body_budget`]), and the
//! bounded discarding of a body nobody uses ([`discard_body`], [`drain_refused`]), so that the
//! client reads its answer on a connection that stays usable.

use super::{BODY_LIMIT, MULTIPART_READ_TIMEOUT};
use crate::api::VisionDetectionRequest;
use crate::metrics::{BodyReadPermit, Metrics, RejectReason};
use crate::server::AppState;
use crate::server::body_budget::{self, UploadBudget};
use axum::body::Body;
use axum::extract::multipart::{MultipartError, MultipartRejection};
use axum::extract::{ConnectInfo, FromRequest, Multipart, Request};
use axum::http::{StatusCode, header};
use bytes::BytesMut;
use futures_util::StreamExt;
use std::collections::HashMap;
use std::convert::Infallible;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tracing::warn;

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

/// Overload answers that may be waiting for their upload to be discarded, server-wide (refused
/// clients have slots of their own, [`REFUSED_DRAINS`]). A 503 is worth an upload's bytes only
/// because of what a closed socket costs (see [`DISCARD_LIMIT`]), so this is small: a real upload
/// is thrown away in milliseconds, and a burst over the cap still fits through a few slots. Past it
/// the 503 goes out at once and the connection closes, which is no worse than without a drain, so a
/// client that stalls in all of them holds at most this many sockets for [`DISCARD_TIMEOUT`] and
/// takes nothing from anyone else: a drain holds no in-flight slot and no read slot of a real peer.
pub(crate) const OVERLOAD_DRAINS: usize = 8;

/// Key of [`OVERLOAD_DRAINS`] in the metrics' count of uploads being read: `::` is no address a
/// TCP peer can have, so no client shares it.
pub(super) const DRAIN_POOL: IpAddr = IpAddr::V6(Ipv6Addr::UNSPECIFIED);

/// Uploads of clients the gates refuse ([`drain_refused`]) that may be discarded at once,
/// server-wide. Apart from [`OVERLOAD_DRAINS`], so hosts that may not use the detection API cannot
/// take the slots that keep an allowed Blue Iris's connection usable after a 503. Past it the
/// refusal goes out at once and the connection closes.
pub(super) const REFUSED_DRAINS: usize = 8;

/// Key of [`REFUSED_DRAINS`], as [`DRAIN_POOL`] is of [`OVERLOAD_DRAINS`]. It has to be an
/// unspecified address: `Metrics::try_begin_peer_read` takes any other for a client and would cut
/// the others' share of the reads.
const REFUSED_POOL: IpAddr = IpAddr::V4(Ipv4Addr::UNSPECIFIED);

/// Why a detection body could not be used: the answer text and the metric reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::server) struct BodyError {
    pub(in crate::server) reason: RejectReason,
    pub(in crate::server) message: String,
    /// The answer's status: 503 when the server-wide upload budget was full
    /// ([`body_budget`]), else 200 with the error in the body (CodeProject.AI's shape).
    pub(in crate::server) status: StatusCode,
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
    pub(in crate::server) fn record(&self, state: &AppState) {
        if self.status == StatusCode::SERVICE_UNAVAILABLE {
            note_over_budget(&state.metrics, &body_budget::UPLOADS);
        } else {
            state.metrics.record_rejected(self.reason);
        }
    }
}

/// The answer text of a request refused by the upload budget.
pub(super) fn budget_message(budget: &UploadBudget) -> String {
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
pub(in crate::server) struct Upload {
    pub(super) request: Request,
    /// Who sends it (`serve_on` adds the address to every request).
    pub(super) peer: Option<IpAddr>,
    /// The peer's read slot ([`admit`](super::admit::admit)): lives as long as the upload, so it
    /// goes back the moment the body is read or given up on, while the in-flight permit stays with
    /// the request.
    pub(super) read_slot: Option<BodyReadPermit>,
    /// The budget its bytes are charged to ([`body_budget::UPLOADS`]; tests give their own).
    pub(super) budget: &'static UploadBudget,
    /// The server's metrics, set by [`admit`](super::admit::admit): an upload refused by the budget
    /// part way is discarded under one of the [`OVERLOAD_DRAINS`] slots, like a refusal at
    /// admission.
    pub(super) drains: Option<Arc<Metrics>>,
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

/// Count a request refused by the upload budget in `requests_rejected_total` and warn (at most
/// once per 10 s, with the in-flight cap's warnings).
pub(super) fn note_over_budget(metrics: &Metrics, budget: &UploadBudget) {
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
pub(super) fn declared_length(req: &Request) -> Option<u64> {
    req.headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
}

/// Read and throw away the start of a body that will not be used: at most [`DISCARD_LIMIT`]
/// bytes within [`DISCARD_TIMEOUT`]. A body that ends within both leaves the connection
/// reusable; otherwise hyper closes it after the answer (it drains only what is buffered).
pub(super) async fn discard_body(upload: Upload) {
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

/// Discard the body of a detection request refused before admission, by a gate in front of the
/// detection API (the plain port's `Authorization` refusal, `detection_clients`) or because its model
/// name cannot be read, under one of the [`REFUSED_DRAINS`] slots ([`drain`]).
pub(crate) async fn drain_refused(metrics: &Arc<Metrics>, request: Request) {
    drain(metrics, request, REFUSED_POOL, REFUSED_DRAINS).await;
}

/// Discard the body of a request answered 503 at admission
/// ([`after_drain`](super::admit::after_drain)), under one of the [`OVERLOAD_DRAINS`] slots
/// ([`drain`]).
pub(super) async fn drain_overload(metrics: &Arc<Metrics>, request: Request) {
    drain(metrics, request, DRAIN_POOL, OVERLOAD_DRAINS).await;
}

/// Discard the body of a refused request when that is allowed: its declared length within
/// [`DISCARD_LIMIT`] and one of the `slots` of `pool` free, read within [`DISCARD_TIMEOUT`]. Then
/// the client sees the refusal on a connection that stays usable instead of a reset; otherwise the
/// answer goes out at once and hyper closes the connection.
async fn drain(metrics: &Arc<Metrics>, request: Request, pool: IpAddr, slots: usize) {
    let declared = declared_length(&request);
    if declared.is_none_or(|n| n <= DISCARD_LIMIT as u64)
        && let Some(_slot) = metrics.try_begin_body_read(pool, slots)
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

/// The most a declared `Content-Length` reserves ahead of the bytes arriving. The length is the
/// client's word: uncapped, one address's
/// [`BODY_READS_PER_PEER`](super::admit::BODY_READS_PER_PEER) reads declaring [`BODY_LIMIT`] each
/// would allocate the whole upload budget (1 GiB) before sending a byte. 4 MiB covers a camera JPEG
/// (2688x1520 is about 0.3-1.5 MB); a larger image grows its buffer past the reservation as its
/// chunks arrive, as every image did before.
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
/// closes after the answer), within the caller's read deadline; the answer stays the 503 when that
/// runs out ([`parse_body_within`]). Unlike a refusal at admission the request still holds its
/// in-flight permit and read slot meanwhile: at most [`OVERLOAD_DRAINS`] of them, for at most
/// [`MULTIPART_READ_TIMEOUT`].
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

/// Parse a detection upload within [`MULTIPART_READ_TIMEOUT`]. The image field is read into one
/// buffer ([`read_charged`]) that moves on to the worker without another copy.
/// A body that is not multipart/form-data is discarded (bounded, see [`discard_body`]) before
/// the error is returned, so the connection stays usable (SV-13).
pub(in crate::server) async fn parse_detection_body(
    upload: Upload,
) -> Result<(VisionDetectionRequest, HashMap<String, String>), BodyError> {
    parse_body_within(upload, MULTIPART_READ_TIMEOUT).await
}

/// [`parse_detection_body`] with an explicit time limit. An upload the budget refused keeps its 503
/// when the limit ends the discarding of its rest: the budget is why it is not used, not the time.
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
                // `discarding` first: both can be set, and `read_multipart` counted that one.
                if wire.discarding.load(Ordering::Acquire) {
                    return Err(BodyError::over_budget(budget));
                }
                if wire.refused() {
                    budget.note_rejected();
                    return Err(BodyError::over_budget(budget));
                }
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

#[cfg(test)]
mod tests;
