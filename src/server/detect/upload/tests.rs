//! Tests of the detection upload ([`super`]): the multipart parser and its limits, the upload
//! budget, and the bodies that are discarded.

use super::*;
use crate::api::VisionDetectionResponse;
use crate::server::detect::REQUEST_ID_HEADER;
use crate::server::detect::admit::{BODY_READS_PER_PEER, admit};
use crate::server::detect::tests::{
    IMAGE_HEAD, MP, PATIENCE, PEER_A, all_drains, image_body, multipart_of, stalled, tracked_body,
};
use crate::server::test_util::*;
use axum::Json;
use axum::body::Bytes;
use axum::response::{IntoResponse, Response};
use std::time::Instant;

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

/// A body that gives the parser one of `chunks` at a time (it is pending once after each, which
/// ends the parser's read-ahead) and then stalls forever.
fn stalls_after(chunks: Vec<Bytes>) -> Body {
    use std::task::Poll;
    let mut chunks = chunks.into_iter();
    let mut give = false;
    Body::from_stream(futures_util::stream::poll_fn(move |cx| {
        give = !give;
        if give && let Some(c) = chunks.next() {
            return Poll::Ready(Some(Ok::<_, std::io::Error>(c)));
        }
        if chunks.len() > 0 {
            cx.waker().wake_by_ref();
        }
        Poll::Pending
    }))
}

/// N136: an upload the budget refused stays a 503 of the budget, counted once, when its rest
/// stalls until the read deadline while it is discarded: refused as a chunk arrives
/// ([`charged_stream`]), and refused as the image's buffer grows ([`read_charged`]).
#[tokio::test]
async fn an_upload_past_the_budget_that_stalls_is_still_refused_by_the_budget() {
    const LIMIT: usize = 3500;
    let head = || Bytes::from(&IMAGE_HEAD.as_bytes()[..IMAGE_HEAD.len() - 2]);
    let on_arrival = || vec![head(), Bytes::from(vec![1u8; 5000])];
    // The third chunk fits, the buffer doubling from 2000 to 4000 bytes for it does not.
    let on_growth = || {
        let mut chunks = vec![head()];
        chunks.extend((0..3).map(|_| Bytes::from(vec![1u8; 1000])));
        chunks
    };
    // Each body is refused where it should be.
    for (chunks, arrival) in [(on_arrival(), true), (on_growth(), false)] {
        let budget = body_budget::leaked(LIMIT);
        let wire = Wire::new(budget, None);
        let mut fields = multipart_stream(post(stalls_after(chunks)), &wire)
            .await
            .ok()
            .unwrap();
        let mut field = fields.next_field().await.unwrap().unwrap();
        let read = read_charged(&mut field, &wire, budget, 0);
        let refusal = tokio::time::timeout(PATIENCE, read)
            .await
            .expect("refused before the body stalls")
            .unwrap_err();
        assert_eq!((refusal.is_some(), wire.refused()), (arrival, arrival));
    }

    let state = test_state();
    for (what, chunks) in [("arrival", on_arrival()), ("growth", on_growth())] {
        let budget = body_budget::leaked(LIMIT);
        let mut upload = multipart_of(post(stalls_after(chunks))).await;
        upload.budget = budget;
        upload.drains = Some(state.metrics.clone());
        let limit = Duration::from_millis(200);
        let started = Instant::now();
        let err = parse_body_within(upload, limit).await.unwrap_err();
        assert!(
            started.elapsed() >= limit,
            "{what}: its rest was waited for"
        );
        assert_eq!(err.reason, body_budget::REJECT_REASON, "{what}: {err:?}");
        assert_eq!(err.status, StatusCode::SERVICE_UNAVAILABLE, "{what}");
        assert_eq!(err.message, budget_message(budget), "{what}");
        assert_eq!(budget.rejected(), 1, "{what}: counted once");
        assert_eq!(budget.used(), 0, "{what}: nothing stays charged");
        assert_eq!(state.metrics.body_reads(), 0, "{what}: the slot is back");
    }
}

/// S5: the two drain pools are apart, and neither is a client: with both full a lone client
/// still gets every read of its share.
#[test]
fn full_drain_pools_take_no_reads_from_a_client() {
    const READS: usize = 16;
    let m = Arc::new(Metrics::new("x"));
    let fill = |pool, slots: usize| -> Vec<BodyReadPermit> {
        let held = (0..slots).map(|_| m.try_begin_body_read(pool, slots).unwrap());
        held.collect()
    };
    let _overload = fill(DRAIN_POOL, OVERLOAD_DRAINS);
    let _refused = fill(REFUSED_POOL, REFUSED_DRAINS);
    let blue_iris: IpAddr = "192.168.1.20".parse().unwrap();
    let reads: Vec<_> = (0..READS)
        .map(|i| {
            m.try_begin_peer_read(blue_iris, READS, READS)
                .unwrap_or_else(|e| panic!("read {i}: {e:?}"))
        })
        .collect();
    assert_eq!(reads.len(), READS);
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
