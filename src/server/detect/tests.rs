//! Tests of the detection endpoints ([`super`]): the multipart parser, the read and in-flight
//! limits, the upload budget, refused uploads and the shape of the answers.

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
    let stream = futures_util::stream::iter(chunks.into_iter().map(Ok::<_, std::io::Error>)).chain(
        futures_util::stream::poll_fn(move |_| {
            flag.store(true, Ordering::SeqCst);
            std::task::Poll::Ready(None)
        }),
    );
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
    assert!(text.contains("blue_onyx_prism_requests_rejected_total{reason=\"body_too_large\"} 1"));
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
    assert!(text.contains("blue_onyx_prism_requests_rejected_total{reason=\"body_timeout\"} 1"));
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
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/test.js")).unwrap();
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
