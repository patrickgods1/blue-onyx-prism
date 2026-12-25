//! Admission of a detection request ([`admit`]): the server-wide in-flight cap ([`max_inflight`]),
//! the fair share between clients, the upload budget for a declared length and the client's read
//! limit ([`peer_read_limit`]); the 503 of a refused request, sent once its upload was discarded
//! ([`after_drain`]).

use super::upload::{Upload, budget_message, declared_length, drain_refused, note_over_budget};
use super::{BODY_LIMIT, with_request_id};
use crate::api::VisionDetectionResponse;
use crate::metrics::{InflightPermit, Refused, RejectReason};
use crate::server::AppState;
use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::net::IpAddr;
use std::sync::atomic::Ordering;
use tracing::warn;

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

/// The server-wide cap on detection requests in flight: a fixed `Metrics::inflight_limit` when
/// set (tests), else the sum of the models' queue capacities plus [`INFLIGHT_MARGIN`], or
/// [`DEFAULT_MAX_INFLIGHT`] when that sum is 0. Read per request, so it follows reloads and the
/// queue sizing done after warm-up.
pub(in crate::server) fn max_inflight(state: &AppState) -> usize {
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
pub(super) fn admit(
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

/// The answer to a request refused by [`admit`], after its upload was discarded when that is
/// allowed: not past [`DISCARD_LIMIT`](super::upload::DISCARD_LIMIT)
/// (a declared length over it can never end within the
/// limit), and not past [`OVERLOAD_DRAINS`](super::upload::OVERLOAD_DRAINS) waiting
/// at once. Otherwise the answer goes out now
/// and hyper closes the connection. The caller's in-flight permit is long gone: only the drain
/// slot is held meanwhile.
pub(super) async fn after_drain(
    state: &AppState,
    upload: Upload,
    resp: Response,
    id: &str,
) -> Response {
    let Upload {
        request,
        read_slot: _read_slot,
        ..
    } = upload;
    drain_refused(&state.metrics, request).await;
    with_request_id(resp, id)
}

#[cfg(test)]
mod tests;
