//! Tests of the admission ([`super`]): the in-flight cap, the fair share, the read limit of one
//! client, and the refused uploads.

use super::*;
use crate::server::body_budget;
use crate::server::detect::tests::{
    IMAGE_HEAD, MP, PATIENCE, PEER_A, PEER_B, all_drains, image_body, multipart_of, stalled,
    tracked_body,
};
use crate::server::detect::upload::{
    DISCARD_LIMIT, DISCARD_TIMEOUT, OVERLOAD_DRAINS, REFUSED_DRAINS, parse_detection_body,
};
use crate::server::detect::{MULTIPART_READ_TIMEOUT, REQUEST_ID_HEADER};
use crate::server::test_util::*;
use axum::body::{Body, Bytes};
use axum::extract::Request;
use axum::http::{HeaderValue, header};
use futures_util::StreamExt;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A whole small multipart upload to `uri`: a rejection of it waits for nothing.
fn complete(uri: &str) -> Request {
    Request::post(uri)
        .header(header::CONTENT_TYPE, MP)
        .body(Body::from(image_body(b"jpeg")))
        .unwrap()
}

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
    let (status, _, body) = call(&state, from_peer(complete("/v1/vision/detection"), PEER_A)).await;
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
    assert!(text.contains("blue_onyx_prism_requests_rejected_total{reason=\"peer_body_reads\"} 2"));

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
    let (status, _, _) = call(&state, from_peer(complete("/v1/vision/detection"), PEER_B)).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(state.metrics.rejected(RejectReason::Overloaded), 1);
    a.pop().unwrap().abort();
    wait_inflight(&state, 3).await;
    let (status, _, body) = call(&state, from_peer(complete("/v1/vision/detection"), PEER_A)).await;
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
    let (status, _, _) = call(&state, from_peer(complete("/v1/vision/detection"), PEER_A)).await;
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

/// S5: hosts the gates refuse (not in `detection_clients`, or a credential on the plain port)
/// fill [`REFUSED_DRAINS`] and no more, and never an overload slot: with all of theirs stalled, a
/// Blue Iris answered 503 still has its upload read to the end, so its connection stays usable.
#[tokio::test]
async fn stalled_uploads_of_refused_hosts_leave_the_overload_drains_free() {
    for credential in [false, true] {
        // With the credential the client itself is allowed: only the plain port's gate refuses.
        let state = if credential {
            test_state()
        } else {
            test_state_with(|c| c.detection_clients = None)
        };
        let refused = |mut req: Request| {
            if credential {
                req.headers_mut()
                    .insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer x"));
            }
            plain(from_peer(req, PEER_A))
        };
        let upload = || {
            let (body, read) = tracked_body(vec![Bytes::from(image_body(b"jpeg"))]);
            let req = Request::post("/v1/vision/detection")
                .header(header::CONTENT_TYPE, MP)
                .body(body)
                .unwrap();
            (req, read)
        };
        state.metrics.inflight_limit.store(1, Ordering::Relaxed);
        let _held = state.metrics.try_begin_detection(1).unwrap();
        let stalls: Vec<_> = (0..REFUSED_DRAINS)
            .map(|_| {
                let (st, req) = (state.clone(), refused(stalled("/v1/vision/detection")));
                tokio::spawn(async move { call(&st, req).await })
            })
            .collect();
        wait_body_reads(&state, REFUSED_DRAINS).await;

        let (req, read) = upload();
        let (status, _, body) = call(&state, plain(from_peer(req, LOCAL))).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{credential}");
        let r: VisionDetectionResponse = serde_json::from_slice(&body).unwrap();
        assert!(r.error.as_deref().unwrap().contains("overloaded"), "{r:?}");
        assert!(
            read.load(Ordering::SeqCst),
            "credential {credential}: Blue Iris's upload was not read to its end"
        );

        // One more refused upload: answered with its body untouched.
        let (req, read) = upload();
        let (status, _, _) = call(&state, refused(req)).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{credential}");
        assert!(
            !read.load(Ordering::SeqCst),
            "credential {credential}: more than {REFUSED_DRAINS} refused uploads read at once"
        );

        for s in stalls {
            s.abort();
        }
        wait_body_reads(&state, 0).await;
    }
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
