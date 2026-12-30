//! Tests of the detection endpoints ([`super`]): what the open routes say of a failed model, the
//! Test page's header and the unknown-model warning. Also the uploads, clients and drain slots the
//! tests of both parts use.

use super::upload::{DRAIN_POOL, OVERLOAD_DRAINS};
use super::*;
use crate::metrics::BodyReadPermit;
use crate::server::test_util::*;
use axum::body::{Body, Bytes};
use axum::extract::{FromRequest, Request};
use axum::http::header;
use futures_util::StreamExt;

pub(super) const IMAGE_HEAD: &str = "--XBOUNDARYX\r\nContent-Disposition: form-data; name=\"image\"; \
                              filename=\"t.jpg\"\r\nContent-Type: image/jpeg\r\n\r\nxx";

/// Two LAN clients (`Blue Iris`, or a stalled sender) in the routing tests.
pub(super) const PEER_A: &str = "10.0.0.7:50000";
pub(super) const PEER_B: &str = "10.0.0.8:50000";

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
pub(super) fn stalled(uri: &str) -> Request {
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

/// Every [`OVERLOAD_DRAINS`] slot, held: refusals go out at once, as without a drain.
pub(super) fn all_drains(state: &Arc<AppState>) -> Vec<BodyReadPermit> {
    (0..OVERLOAD_DRAINS)
        .map(|_| {
            state
                .metrics
                .try_begin_body_read(DRAIN_POOL, OVERLOAD_DRAINS)
                .unwrap()
        })
        .collect()
}

pub(super) async fn multipart_of(req: Request) -> Upload {
    match Upload::from_request(req, &()).await {
        Ok(u) => u,
        Err(never) => match never {},
    }
}

/// A body of `chunks` that sets the returned flag once it has been read to its end.
pub(super) fn tracked_body(chunks: Vec<Bytes>) -> (Body, Arc<std::sync::atomic::AtomicBool>) {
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

/// Longest the tests wait for something that takes moments: a limit for a test that would
/// otherwise hang, not a speed claim (CI runners stall for seconds).
pub(super) const PATIENCE: Duration = Duration::from_secs(30);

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

pub(super) const MP: &str = "multipart/form-data; boundary=XBOUNDARYX";

/// One `image` part with `data`, then the closing boundary.
pub(super) fn image_body(data: &[u8]) -> Vec<u8> {
    let mut b = IMAGE_HEAD.as_bytes()[..IMAGE_HEAD.len() - 2].to_vec();
    b.extend_from_slice(data);
    b.extend_from_slice(b"\r\n--XBOUNDARYX--\r\n");
    b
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
        // With a second subscriber no other test's thread decides that the line is unwanted.
        let _second = tracing::Dispatch::new(tracing_subscriber::registry());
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
