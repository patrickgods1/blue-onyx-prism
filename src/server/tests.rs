//! Tests of the router ([`super`]): which routes are open, moved URLs, connections, hosts and
//! cross-site posts, headers, and that `docs/reference/http-api.md` names every route.

use super::*;

use crate::metrics::ModelMetrics;
use crate::registry::RuntimeInfo;
use crate::server::test_util::*;

use crate::api::VisionDetectionResponse;
use crate::config::Config;
use crate::metrics::Metrics;
use crate::registry::ModelRegistry;

use axum::http::{StatusCode, header};

use std::sync::Arc;

use axum::body::Body;
use axum::http::Request;

/// One Accept rule for every route: all `Accept` headers, any case, parameters ignored, a
/// wildcard names nothing; without the header `wants_html` routes answer JSON and
/// `wants_json` routes the page.
#[test]
fn accept_matching() {
    let h = |values: &[&str]| {
        let mut m = HeaderMap::new();
        for v in values {
            m.append(header::ACCEPT, v.parse().unwrap());
        }
        m
    };
    let none = h(&[]);
    assert!(!wants_html(&none) && !wants_json(&none));
    for star in [h(&["*/*"]), h(&["text/*, application/*"])] {
        assert!(!wants_html(&star) && !wants_json(&star));
    }
    // Upper case and parameters (the first header alone was read, case-sensitively).
    assert!(wants_html(&h(&["TEXT/HTML;q=0.9"])));
    assert!(wants_json(&h(&["Application/JSON; charset=utf-8"])));
    // The second of two headers, and a later range of a list.
    assert!(wants_json(&h(&["text/plain", "application/json"])));
    assert!(wants_html(&h(&["image/png", "text/plain, text/html"])));
    // A browser's navigation names both html and */*.
    let browser = h(&["text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"]);
    assert!(wants_html(&browser) && !wants_json(&browser));
    // Whole types only: neither a suffix nor a longer name matches.
    assert!(!wants_json(&h(&[
        "application/json-seq",
        "application/vnd.x+json"
    ])));
    assert!(!wants_html(&h(&["text/htmlx"])));
    assert!(accepts(&h(&["text/csv"]), "text/csv"));
}

// QA-229: the plain port's allow list matches whole segments, case and slashes included; a
// `{param}` takes exactly one non-empty segment. A prefix or case-folding "simplification"
// would open admin paths on plain HTTP.
#[test]
fn is_open_path_matches_whole_segments_only() {
    for open in [
        "/v1/status",
        "/static/x.js",
        "/v1/vision/custom/m",
        "/v1/vision/custom/list",
        "/v1/status/updateavailable",
    ] {
        assert!(is_open_path(open), "{open} should be open");
    }
    for closed in [
        "/v1/status/",
        "/v1/vision/custom/",
        "/v1/vision/custom/a/b",
        "/static/",
        "/static/a/b",
        "//v1/status",
        "/V1/STATUS",
        "/V1/status",
        "/v1/statusx",
        "/v1/status/updateavailable/x",
        "/v1",
        "/config",
        "/",
        "",
        "v1/status",
    ] {
        assert!(!is_open_path(closed), "{closed:?} should not be open");
    }
}

// QA-121: the generation hand-over's placeholder was badged "Waiting for download" (every
// detail but a compile's was); only a download wait's detail is that now.
#[test]
fn state_view_labels_only_download_waits_as_waiting() {
    let mm = Arc::new(ModelMetrics::new("m", "CPU", ""));
    let hand_over = WorkerHandle::placeholder("m", "the new generation is taking over", mm.clone());
    assert_eq!(
        state_view(&hand_over),
        (
            "Loading".into(),
            "loading",
            Some("the new generation is taking over".into())
        )
    );
    let w = WorkerHandle::placeholder("m", "x", mm);
    w.state
        .set_initializing("compiling on openvino:gpu for 7 min");
    assert_eq!(state_view(&w).0, "Loading");
    w.state
        .set_waiting_for_download("downloading OpenVINO runtime 42% (18/44 MB)");
    assert_eq!(
        state_view(&w),
        (
            "Waiting for download".into(),
            "wait",
            Some("downloading OpenVINO runtime 42% (18/44 MB)".into())
        )
    );
    w.state.set(ModelState::Initializing);
    assert_eq!(state_view(&w), ("Loading".into(), "loading", None));
    w.state.set(ModelState::Ready);
    assert_eq!(state_view(&w), ("Ready".into(), "ok", None));
    // A GPU left behind is said of a Ready model only.
    let hung = Some("The GPU stopped answering".to_string());
    assert_eq!(
        state_view_with(&w, hung.clone()),
        ("Ready".into(), "ok", hung.clone())
    );
    w.state.set(ModelState::Failed("no such file".into()));
    assert_eq!(
        state_view_with(&w, hung),
        ("Failed:".into(), "fail", Some("no such file".into()))
    );
}

/// Sessions belong to the process: the next generation's `AppState` gets the same
/// [`crate::accounts::Auth`] (as `runner`'s `state_for` hands it over), so a session made
/// before a restart still checks after the swap. `AppState::new` makes its own.
#[test]
fn sessions_survive_a_generation_swap() {
    use crate::accounts::sessions::Activity;
    let now = crate::accounts::now();
    let users = crate::accounts::Users {
        format: crate::accounts::FORMAT,
        users: vec![crate::accounts::User {
            name: "alice".into(),
            hash: "$argon2id$x".into(),
            created: now,
            password_changed: now,
            generation: 1,
            failures: 0,
            last_failure: None,
        }],
    };
    let first = test_state();
    let shared = Shared::new(first.clone());
    let id = shared.current().auth.sessions.create("alice", 1, now);
    let mut next = Arc::try_unwrap(test_state()).unwrap();
    assert!(
        next.auth.sessions.record(&id).is_none(),
        "a fresh state has its own (only the seeded test session)"
    );
    assert_eq!(next.auth.sessions.len(), 1);
    next.auth = first.auth.clone();
    drop(first);
    let old = shared.swap(Arc::new(next));
    drop(old);
    let current = shared.current();
    let valid = current
        .auth
        .sessions
        .check(id.reveal().as_bytes(), &users, now, Activity::User)
        .unwrap();
    assert_eq!(valid.user, "alice");
    assert!(
        format!("{current:?}").contains("sessions: 2"),
        "{current:?}"
    );
}

/// Answers given before the image is used (unknown model, no usable default model) still
/// read the upload: otherwise hyper closes the connection, and a client that pooled it
/// (Blue Iris, reqwest) fails its next request (WSAECONNABORTED on Windows, a reset or
/// broken pipe elsewhere).
#[tokio::test]
async fn early_answers_keep_the_connection_usable() {
    let listeners = bind([127, 0, 0, 1].into(), 0).await.unwrap();
    let port = listeners.v4.local_addr().unwrap().port();
    let token = CancellationToken::new();
    let server = tokio::spawn(serve_on(listeners, test_state().into(), token.clone()));
    // One pooled connection: every request reuses the one the previous answer left behind.
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(1)
        .build()
        .unwrap();
    for i in 0..6 {
        let path = if i % 2 == 0 {
            "v1/vision/custom/no-such-model"
        } else {
            "v1/vision/detection"
        };
        let part = reqwest::multipart::Part::bytes(vec![0u8; 8 << 20])
            .file_name("big.jpg")
            .mime_str("image/jpeg")
            .unwrap();
        let form = reqwest::multipart::Form::new().part("image", part);
        let resp = client
            .post(format!("http://127.0.0.1:{port}/{path}"))
            .multipart(form)
            .send()
            .await
            .unwrap_or_else(|e| panic!("request {i} ({path}): {e:?}"));
        let r: VisionDetectionResponse = resp.json().await.unwrap();
        assert!(!r.success, "{r:?}");
    }
    token.cancel();
    server.await.unwrap().unwrap();
}

/// SV-04: a client that never finishes its request head, and a keep-alive connection
/// left idle after its answer, are both closed after [`HEADER_READ_TIMEOUT`]; shutdown
/// still completes.
#[tokio::test]
async fn slow_heads_and_idle_connections_are_closed() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listeners = bind([127, 0, 0, 1].into(), 0).await.unwrap();
    let port = listeners.v4.local_addr().unwrap().port();
    let token = CancellationToken::new();
    let server = tokio::spawn(serve_on(listeners, test_state().into(), token.clone()));
    /// Seconds until the server closes a connection that sent `send`.
    async fn closed_after(port: u16, send: &'static [u8]) -> (f64, Vec<u8>) {
        let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();
        s.write_all(send).await.unwrap();
        let started = std::time::Instant::now();
        let mut got = Vec::new();
        let limit = HEADER_READ_TIMEOUT + std::time::Duration::from_secs(10);
        tokio::time::timeout(limit, s.read_to_end(&mut got))
            .await
            .expect("the server should close the connection")
            .ok();
        (started.elapsed().as_secs_f64(), got)
    }
    let (slow, idle) = tokio::join!(
        closed_after(port, b"GET / HTTP/1.1\r\nHost: localhost\r\n"),
        closed_after(
            port,
            b"GET /favicon.ico HTTP/1.1\r\nHost: localhost\r\n\r\n"
        ),
    );
    let t = HEADER_READ_TIMEOUT.as_secs_f64();
    assert!(
        slow.0 >= t - 0.5 && slow.0 < t + 5.0,
        "slow head closed after {}",
        slow.0
    );
    assert!(
        idle.0 >= t - 0.5 && idle.0 < t + 5.0,
        "idle closed after {}",
        idle.0
    );
    assert!(
        idle.1.starts_with(b"HTTP/1.1 200"),
        "the full request was answered"
    );
    token.cancel();
    server.await.unwrap().unwrap();
}

/// SV-15: a panicking handler (directly or in its `blocking` work) answers 500 and the
/// server, and the connection, keep serving.
#[tokio::test]
async fn handler_panic_answers_500_and_server_keeps_serving() {
    let listeners = bind([127, 0, 0, 1].into(), 0).await.unwrap();
    let port = listeners.v4.local_addr().unwrap().port();
    let token = CancellationToken::new();
    let server = tokio::spawn(serve_on(listeners, test_state().into(), token.clone()));
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(1)
        .build()
        .unwrap();
    for path in ["__test/panic", "__test/blocking-panic"] {
        let resp = client
            .get(format!("http://127.0.0.1:{port}/{path}"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR, "{path}");
        let body: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(
            body,
            serde_json::json!({
                "success": false,
                "message": "internal error",
                "error": "internal error"
            })
        );
        let html = client
            .get(format!("http://127.0.0.1:{port}/{path}"))
            .header(header::ACCEPT, "text/html")
            .send()
            .await
            .unwrap();
        assert_eq!(html.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert!(html.text().await.unwrap().contains("Internal error"));
        let ok = client
            .get(format!("http://127.0.0.1:{port}/v1/vision/custom/list"))
            .send()
            .await
            .unwrap();
        assert_eq!(ok.status(), StatusCode::OK, "after {path}");
    }
    token.cancel();
    server.await.unwrap().unwrap();
}

#[tokio::test]
async fn shared_swap_serves_the_new_generation() {
    let a = test_state();
    let mm = Arc::new(ModelMetrics::new("next", "CPU", ""));
    let registry = ModelRegistry::from_handles(
        vec![WorkerHandle::failed("next", "x", mm)],
        Some(0),
        RuntimeInfo::default(),
    );
    let b = Arc::new(AppState::new(
        Arc::new(registry),
        Arc::new(Metrics::new("0.0.0")),
        Config::default(),
        a.config_path.clone(),
    ));
    let shared = Shared::new(a.clone());
    let app = router(shared.clone());
    assert_eq!(listed(&app).await, ["ipcam-general", "<b>evil</b>"]);

    // Same router (= same listener): the next request sees the new generation.
    let prev = shared.swap(b.clone());
    assert!(Arc::ptr_eq(&prev, &a));
    assert!(Arc::ptr_eq(&shared.current(), &b));
    assert_eq!(listed(&app).await, ["next"]);
    // Nothing but the caller holds the old generation once its requests are done.
    drop(prev);
    assert_eq!(Arc::strong_count(&a), 1);
}

/// `method uri` from `peer` (an empty urlencoded body for POST), optionally as a browser.
fn from(peer: &str, method: &str, uri: &str, html: bool) -> Request<Body> {
    let mut b = Request::builder().method(method).uri(uri);
    if method == "POST" {
        b = b.header(header::CONTENT_TYPE, "application/x-www-form-urlencoded");
    }
    if html {
        b = b.header(header::ACCEPT, "text/html");
    }
    from_peer(b.body(Body::empty()).unwrap(), peer)
}

/// A token in the right shape, for the tests that are about something else.
const TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

/// `req` with the API token instead of the seeded session.
fn signed_in(req: Request<Body>) -> Request<Body> {
    bearer(req, TOKEN)
}

/// [`test_state_with`] with [`TOKEN`] in its API token file.
fn remote_state_with_token(edit: impl FnOnce(&mut Config)) -> Arc<AppState> {
    let state = test_state_with(edit);
    std::fs::write(
        crate::admin_token::prepare(&state.config_read()).unwrap(),
        TOKEN,
    )
    .unwrap();
    state
}

/// What counts as this machine for the file dialog and the token's rotation (never a way in).
#[test]
fn loopback_peers_are_local() {
    let none = HeaderMap::new();
    let ok = |a: &str| direct_local(Some(a.parse().unwrap()), &none);
    assert!(ok("127.0.0.1:1"));
    assert!(ok("127.8.9.10:1"));
    assert!(ok("[::1]:1"));
    assert!(ok("[::ffff:127.0.0.1]:1"));
    assert!(!ok("10.0.0.5:1"));
    assert!(!ok("192.168.1.20:1"));
    assert!(!ok("[fe80::1]:1"));
    assert!(!ok("[::ffff:10.0.0.5]:1"));
    assert!(!direct_local(None, &none));
    assert!(loopback_peer(Some("127.0.0.1:1".parse().unwrap())));
    assert!(!loopback_peer(None));
}

/// SV-12, rewritten for sign-in: a loopback request carrying a proxy's forwarding header is no
/// request of this machine (for the dialog and the rotation), and like every other request it
/// needs a sign-in; signed in, it is served.
#[tokio::test]
async fn a_local_proxy_is_no_local_request() {
    let local: std::net::SocketAddr = "127.0.0.1:1".parse().unwrap();
    assert!(direct_local(Some(local), &HeaderMap::new()));
    for (name, value) in [
        ("x-forwarded-for", "192.168.1.9"),
        ("forwarded", "for=192.168.1.9"),
        ("x-real-ip", "192.168.1.9"),
    ] {
        let mut h = HeaderMap::new();
        h.insert(name, value.parse().unwrap());
        assert!(!direct_local(Some(local), &h), "{name}");
    }
    let state = test_state();
    let proxied = |r: Request<Body>| {
        let mut r = r;
        r.headers_mut()
            .insert("x-forwarded-for", "192.168.1.9".parse().unwrap());
        r
    };
    let req = proxied(anonymous(from("127.0.0.1:40000", "GET", "/config", true)));
    let (s, h, _) = call(&state, req).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert_eq!(h[header::LOCATION], "/login?next=%2Fconfig");
    let req = proxied(from("127.0.0.1:40000", "GET", "/config", true));
    assert_eq!(call(&state, req).await.0, StatusCode::OK);
}

/// QA-219: every review post with a few fields carries [`small`]'s body limit; a forgotten
/// layer would fall back to [`BODY_LIMIT`] (an upload's) and pass every other test. A new
/// `/v1/review/` route must be listed here, in one list or the other.
#[tokio::test]
async fn review_posts_refuse_bodies_over_the_small_limit() {
    const SMALL: &[&str] = &[
        "/v1/review/accept-auto",
        "/v1/review/reject-low",
        "/v1/review/reject-other-class",
        "/v1/review/reject-unwanted-reviewed",
        "/v1/review/reject-stacked",
        "/v1/review/restore-reopened",
        "/v1/review/suggest-overlaps",
        "/v1/review/export",
        "/v1/review/classes",
        "/v1/review/reject-spot",
        "/v1/review/accept-spot",
        "/v1/review/accept-repeats",
        "/v1/review/spots/parked",
        "/v1/review/spots/retire",
        "/v1/review/spots/moved",
        "/v1/review/folder",
        "/v1/review/rescan",
    ];
    // GET only, or (labels, import) a larger limit of its own, pinned in review.rs's tests.
    const OTHER: &[&str] = &[
        "/v1/review/next",
        "/v1/review/labels",
        "/v1/review/import",
        "/v1/review/class-catalog",
        "/v1/review/history",
        "/v1/review/spots",
    ];
    for (path, _) in admin_routes() {
        if path.starts_with("/v1/review/") {
            assert!(
                SMALL.contains(&path) || OTHER.contains(&path),
                "{path}: add it to SMALL (with `small`) or OTHER"
            );
        }
    }
    let state = test_state();
    let big = format!(r#"{{"pad": "{}"}}"#, "x".repeat(review::SMALL_BODY_LIMIT));
    let fits = r#"{"pad": "x"}"#;
    for path in SMALL {
        let post = |body: &str| {
            Request::post(*path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        let (s, _, b) = call(&state, post(&big)).await;
        assert_eq!(
            s,
            StatusCode::PAYLOAD_TOO_LARGE,
            "{path}: {}",
            String::from_utf8_lossy(&b)
        );
        // The limit is the route's, not a refusal of every body.
        let (s, _, _) = call(&state, post(fits)).await;
        assert_ne!(s, StatusCode::PAYLOAD_TOO_LARGE, "{path}");
    }
}

/// One path the URL unification moved (`old` -> `new`; docs/reference/http-api.md lists
/// the routes): the one method it serves and the body limit its POST keeps (`None`: a GET, a
/// POST whose handler reads no body, or one that answers 400 for any unreadable form, a body
/// over the limit included: `/v1/models/remove`, `/v1/logs/level`). Every one is an admin
/// route; no aliases: the old path is no route at all (404).
struct Moved {
    method: &'static str,
    old: &'static str,
    new: &'static str,
    limit: Option<usize>,
}

const fn moved(
    method: &'static str,
    old: &'static str,
    new: &'static str,
    limit: Option<usize>,
) -> Moved {
    Moved {
        method,
        old,
        new,
        limit,
    }
}

/// `BODY_LIMIT` on a form post is the router's default (no layer of its own). The router's
/// own `BODY_LIMIT` layer caps every route, so one byte over it is 413 on these rows whatever
/// their own layer: it shows the POST is served and reads a body; only [`JUNK_IS_HARMLESS`]
/// rows also show the limit is not smaller.
const MOVED: &[Moved] = &[
    moved("GET", "/stats.json", "/v1/stats", None),
    moved("GET", "/logs.json", "/v1/logs", None),
    moved("GET", "/dataset/image", "/v1/dataset/image", None),
    moved("GET", "/dataset/sidecar", "/v1/dataset/sidecar", None),
    moved(
        "POST",
        "/dataset/settings",
        "/train/collect/settings",
        Some(BODY_LIMIT),
    ),
    moved(
        "POST",
        "/dataset/review",
        "/train/collect/review",
        Some(BODY_LIMIT),
    ),
    moved("POST", "/dataset/resume", "/train/collect/resume", None),
    moved("GET", "/v1/training", "/v1/train", None),
    moved(
        "POST",
        "/v1/training/metric-columns",
        "/v1/train/metric-columns",
        Some(review::SMALL_BODY_LIMIT),
    ),
    moved(
        "GET",
        "/v1/training/dataset-classes",
        "/v1/train/dataset-classes",
        None,
    ),
    moved(
        "POST",
        "/v1/training/balance-preview",
        "/v1/train/balance-preview",
        Some(train::runs::BALANCE_PREVIEW_LIMIT),
    ),
    moved("GET", "/v1/training/compare", "/v1/train/compare", None),
    moved(
        "GET",
        "/v1/training/switch-preview",
        "/v1/train/switch-preview",
        None,
    ),
    moved(
        "GET",
        "/v1/training/import/preview",
        "/v1/import/preview",
        None,
    ),
    moved(
        "POST",
        "/training/autolabel/preview",
        "/v1/autolabel/preview",
        Some(BODY_LIMIT),
    ),
    moved(
        "POST",
        "/training/queue",
        "/train/train/queue",
        Some(BODY_LIMIT),
    ),
    moved(
        "POST",
        "/training/datasets",
        "/train/train/datasets",
        Some(BODY_LIMIT),
    ),
    moved(
        "POST",
        "/training/dir",
        "/train/train/dir",
        Some(BODY_LIMIT),
    ),
    moved(
        "POST",
        "/training/remove-env",
        "/train/train/remove-env",
        None,
    ),
    moved(
        "POST",
        "/training/import",
        "/train/import/start",
        Some(BODY_LIMIT),
    ),
    moved(
        "POST",
        "/training/autolabel",
        "/train/autolabel/start",
        Some(BODY_LIMIT),
    ),
    moved(
        "POST",
        "/training/use",
        "/train/models/use",
        Some(BODY_LIMIT),
    ),
    moved(
        "POST",
        "/training/revert",
        "/train/models/revert",
        Some(BODY_LIMIT),
    ),
    moved(
        "POST",
        "/training/cancel",
        "/train/jobs/cancel",
        Some(BODY_LIMIT),
    ),
    moved(
        "POST",
        "/training/finish",
        "/train/jobs/finish",
        Some(BODY_LIMIT),
    ),
    moved(
        "POST",
        "/training/pause",
        "/train/jobs/pause",
        Some(BODY_LIMIT),
    ),
    moved(
        "POST",
        "/training/resume",
        "/train/jobs/resume",
        Some(BODY_LIMIT),
    ),
    moved(
        "POST",
        "/training/remove",
        "/train/jobs/remove",
        Some(BODY_LIMIT),
    ),
    moved(
        "POST",
        "/training/retry-export",
        "/train/jobs/retry-export",
        Some(BODY_LIMIT),
    ),
    moved("POST", "/config/models/remove", "/v1/models/remove", None),
    moved("POST", "/config/loglevel", "/v1/logs/level", None),
    moved(
        "POST",
        "/config/admin-token/rotate",
        "/v1/admin-token/rotate",
        None,
    ),
    moved(
        "POST",
        "/config/accounts/add",
        "/v1/accounts/add",
        Some(auth::LOGIN_BODY_LIMIT),
    ),
    moved(
        "POST",
        "/config/accounts/remove",
        "/v1/accounts/remove",
        Some(auth::LOGIN_BODY_LIMIT),
    ),
    moved(
        "POST",
        "/config/accounts/unlock",
        "/v1/accounts/unlock",
        Some(auth::LOGIN_BODY_LIMIT),
    ),
    moved(
        "POST",
        "/config/accounts/password",
        "/v1/accounts/password",
        Some(auth::LOGIN_BODY_LIMIT),
    ),
    moved(
        "POST",
        "/config/accounts/sign-out-everywhere",
        "/v1/accounts/sign-out-everywhere",
        Some(auth::LOGIN_BODY_LIMIT),
    ),
];

/// The old pages' redirects (`GET /dataset`, `/review`, `/training`), dropped without a
/// successor.
const DROPPED: &[&str] = &["/dataset", "/review", "/training"];

/// The `MOVED` POSTs (by new path) whose handler is inert on a junk body of exactly their
/// limit: invalid JSON (400, nothing saved), previews that write nothing, queue actions on a
/// run id nobody has, and account forms that cannot be read (nothing changed). Every other
/// POST would act on a body that fits, so it gets only the over-the-limit probe.
const JUNK_IS_HARMLESS: &[&str] = &[
    "/v1/train/metric-columns",
    "/v1/train/balance-preview",
    "/v1/autolabel/preview",
    "/train/jobs/cancel",
    "/train/jobs/finish",
    "/train/jobs/pause",
    "/train/jobs/resume",
    "/v1/accounts/add",
    "/v1/accounts/remove",
    "/v1/accounts/unlock",
    "/v1/accounts/password",
    "/v1/accounts/sign-out-everywhere",
];

/// No aliases, same methods, same body limits: a moved path answers 404 at its old address
/// (signed in or not, browser or script) and is an admin route at the new one, serving only
/// its method, and a body one byte over its limit is refused there (413) before the handler
/// runs, so nothing is queued or saved. Where a body of exactly the limit is harmless
/// ([`JUNK_IS_HARMLESS`]) it is sent too, so the limit is not smaller either. The dropped
/// redirects answer 404 the same way.
#[tokio::test]
async fn moved_urls_have_no_alias_and_keep_their_body_limits() {
    let routes = |list: Vec<(&'static str, MethodRouter<Shared>)>| -> Vec<&'static str> {
        list.into_iter().map(|(p, _)| p).collect()
    };
    let admin = routes(admin_routes());
    let mut routed = admin.clone();
    routed.extend(routes(open_routes()));
    routed.extend(routes(login_routes()));
    let mut seen = std::collections::HashSet::new();
    for m in MOVED {
        assert!(seen.insert(m.old) && seen.insert(m.new), "{} twice", m.old);
    }
    for p in JUNK_IS_HARMLESS {
        assert!(
            MOVED.iter().any(|m| m.new == *p && m.limit.is_some()),
            "{p}"
        );
    }
    let gone = MOVED
        .iter()
        .map(|m| (m.method, m.old))
        .chain(DROPPED.iter().map(|p| ("GET", *p)));
    let state = test_state();
    for (method, old) in gone {
        assert!(!routed.contains(&old), "{old} must be no route (no alias)");
        for html in [false, true] {
            for signed_in in [true, false] {
                let mut req = from(REMOTE, method, old, html);
                if !signed_in {
                    req = anonymous(req);
                }
                let (s, _, _) = call(&state, req).await;
                assert_eq!(s, StatusCode::NOT_FOUND, "{method} {old}");
            }
        }
    }
    // One buffer over the largest limit, sliced per route (allocated once).
    let over = axum::body::Bytes::from(vec![b'x'; BODY_LIMIT + 1]);
    for m in MOVED {
        let new = m.new;
        assert!(admin.contains(&new), "{new} should be an admin route");
        // Its own method only: the other one is not served.
        let other = if m.method == "GET" { "POST" } else { "GET" };
        let (s, _, _) = call(&state, from(REMOTE, other, new, false)).await;
        assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "{other} {new}");
        let Some(limit) = m.limit else { continue };
        let post = |body: axum::body::Bytes| {
            let kind = if new.ends_with("/metric-columns") {
                "application/json"
            } else {
                "application/x-www-form-urlencoded"
            };
            Request::post(new)
                .header(header::CONTENT_TYPE, kind)
                .body(Body::from(body))
                .unwrap()
        };
        let (s, _, b) = call(&state, post(over.slice(..=limit))).await;
        assert_eq!(
            s,
            StatusCode::PAYLOAD_TOO_LARGE,
            "{new}: {}",
            String::from_utf8_lossy(&b)
        );
        if JUNK_IS_HARMLESS.contains(&new) {
            let (s, _, _) = call(&state, post(over.slice(..limit))).await;
            assert_ne!(s, StatusCode::PAYLOAD_TOO_LARGE, "{new}");
        }
    }
}

/// docs/reference/http-api.md section names every route: by its path in backticks, followed by
/// its query or the closing backtick (the `/static/...` routes as `/static/*`; the
/// `/__test/*` routes exist only in tests). The other way round, every path in the table's
/// Path column (its query and `[...]` part cut) is a routed path, so a renamed route cannot
/// leave a stale row.
#[test]
fn api_doc_names_every_route() {
    let doc = include_str!("../../docs/reference/http-api.md");
    let section = doc
        .split("\n## Routes\n")
        .nth(1)
        .expect("docs/reference/http-api.md has a Routes section");
    let section = section.split("\n## ").next().unwrap_or(section);
    assert!(section.contains("`/static/*`"));
    let routes: Vec<&str> = open_routes()
        .iter()
        .chain(login_routes().iter())
        .chain(admin_routes().iter())
        .map(|(path, _)| *path)
        .collect();
    let missing: Vec<&str> = routes
        .iter()
        .copied()
        .filter(|path| !path.starts_with("/static/"))
        .filter(|path| {
            !["`", "?", "["]
                .iter()
                .any(|end| section.contains(&format!("`{path}{end}")))
        })
        .collect();
    assert!(
        missing.is_empty(),
        "docs/reference/http-api.md's Routes section does not name {missing:?}"
    );
    let mut rows = 0;
    let mut stale = Vec::new();
    for line in section.lines().filter(|l| l.starts_with("| ")) {
        let Some(paths) = line.split(" | ").nth(1) else {
            continue;
        };
        for named in paths.split('`').skip(1).step_by(2) {
            if !named.starts_with('/') {
                continue;
            }
            rows += 1;
            let path = named.split(['?', '[']).next().unwrap_or(named);
            if !routes.contains(&path) {
                stale.push(named);
            }
        }
    }
    assert!(
        rows > 100,
        "the table's Path column was not found ({rows} paths)"
    );
    assert!(
        stale.is_empty(),
        "docs/reference/http-api.md's Routes table names paths the router does not have: {stale:?}"
    );
}

/// Every route of the router, classified. A new route must be added here: the test fails
/// when the router has a path this list does not (and the other way round), and probes each
/// path: anonymous on HTTPS, admin routes want a sign-in (401), login routes take none, open
/// routes never answer 401 or 403; on the plain port only the open routes are served. The
/// new paths of [`MOVED`] are admin routes.
#[tokio::test]
async fn router_classification() {
    const OPEN: &[&str] = &[
        "/v1/vision/detection",
        "/v1/vision/custom/list",
        "/v1/vision/custom/{model}",
        "/v1/status",
        "/v1/status/updateavailable",
        "/v1/config",
        "/favicon.ico",
        "/apple-touch-icon.png",
        "/apple-touch-icon-precomposed.png",
    ];
    const LOGIN: &[&str] = &["/login", "/logout", "/setup"];
    // Admin routes that stay where they are (the moved ones come from `MOVED`).
    const ADMIN_KEPT: &[&str] = &[
        "/",
        "/prometheus",
        "/v1/devices",
        "/v1/resources",
        "/v1/resources/download",
        "/v1/resources/remove",
        "/v1/resources/add-to-config",
        "/v1/models/add",
        "/v1/fs/browse",
        "/v1/fs/pick",
        "/v1/resources/export",
        "/v1/resources/export/cancel",
        "/v1/storage",
        "/v1/storage/clear",
        "/v1/storage/exports/remove",
        "/v1/diagnostics",
        "/stats",
        "/test",
        "/v1/test/detect",
        "/config",
        "/config/models",
        "/config/restart",
        "/train",
        "/train/collect",
        "/train/import",
        "/train/autolabel",
        "/train/review",
        "/train/refine",
        "/v1/refine",
        "/v1/refine/preview",
        "/v1/refine/check",
        "/v1/refine/spots",
        "/v1/refine/coverage",
        "/v1/refine/accept-spot",
        "/v1/refine/static-cap",
        "/v1/refine/floor",
        "/v1/refine/size-floor",
        "/v1/refine/ignore-mode",
        "/v1/refine/resolve-small",
        "/train/dataset",
        "/train/train",
        "/train/models",
        "/train/jobs",
        "/v1/train/summary",
        "/v1/train/jobs",
        "/v1/dataset",
        "/v1/review/next",
        "/v1/review/labels",
        "/v1/review/accept-auto",
        "/v1/review/reject-low",
        "/v1/review/reject-other-class",
        "/v1/review/reject-unwanted-reviewed",
        "/v1/review/reject-stacked",
        "/v1/review/restore-reopened",
        "/v1/review/suggest-overlaps",
        "/v1/review/export",
        "/v1/review/import",
        "/v1/review/classes",
        "/v1/review/class-catalog",
        "/v1/review/history",
        "/v1/review/reject-spot",
        "/v1/review/accept-spot",
        "/v1/review/accept-repeats",
        "/v1/review/spots",
        "/v1/review/spots/parked",
        "/v1/review/spots/retire",
        "/v1/review/spots/moved",
        "/v1/review/folder",
        "/v1/review/rescan",
        "/v1/autolabel/models",
        "/v1/autolabel/sam3",
        "/v1/autolabel/sam3/download",
        "/v1/autolabel/sam3/remove",
        "/logs",
        "/benchmark",
        "/benchmark/run",
        "/benchmark/compare",
        "/benchmark/tune",
        "/benchmark/history",
        "/benchmark/images",
        "/v1/benchmark",
        "/v1/benchmark/cancel",
        "/v1/benchmark/apply",
        "/v1/benchmark/apply-threshold",
        "/v1/benchmark/apply-profiles",
        "/v1/benchmark/threshold-search",
        "/v1/benchmark/settings",
        "/v1/benchmark/datasets/remove",
        "/v1/benchmark/report",
        "/v1/benchmark/rescore",
        "/v1/benchmark/compare",
        "/v1/benchmark/tune",
        "/v1/benchmark/tune/images",
        "/v1/benchmark/goal",
        "/v1/benchmark/images",
        "/v1/benchmark/image",
        "/v1/benchmark/history",
        "/v1/benchmark/history/compare",
        "/v1/benchmark/history/pin",
        "/v1/benchmark/history/delete",
    ];
    let expected_admin: Vec<&str> = ADMIN_KEPT
        .iter()
        .copied()
        .chain(MOVED.iter().map(|m| m.new))
        .collect();
    // Static files are open as a group (`/static/*`).
    let is_open = |p: &str| OPEN.contains(&p) || p.starts_with("/static/");
    let open: Vec<&str> = open_routes().into_iter().map(|(p, _)| p).collect();
    let admin: Vec<&str> = admin_routes().into_iter().map(|(p, _)| p).collect();
    for p in &open {
        assert!(is_open(p), "open route {p} is not in the expected open set");
        assert!(!expected_admin.contains(p), "{p} is both open and admin");
    }
    for p in OPEN {
        assert!(open.contains(p), "expected open route {p} is not routed");
    }
    let login: Vec<&str> = login_routes().into_iter().map(|(p, _)| p).collect();
    assert_eq!(login, LOGIN, "login routes");
    for p in &admin {
        assert!(
            expected_admin.contains(p),
            "admin route {p} is not in the expected admin set"
        );
    }
    for p in &expected_admin {
        assert!(admin.contains(p), "expected admin route {p} is not routed");
    }
    let mut all: Vec<&str> = open
        .iter()
        .chain(admin.iter())
        .chain(login.iter())
        .copied()
        .collect();
    let n = all.len();
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), n, "a path is routed twice");

    let state = test_state();
    let probe = |p: &str| p.replace("{model}", "x").replace("{file}", "x.js");
    // The plain port's gate knows exactly the open routes.
    for p in &open {
        assert!(is_open_path(&probe(p)), "{p} is open but gated");
    }
    for p in admin.iter().chain(login.iter()) {
        assert!(!is_open_path(p), "{p} is not open but passes the gate");
    }
    for peer in [REMOTE, LOCAL] {
        for p in &admin {
            for method in ["GET", "POST"] {
                let r = anonymous(from(peer, method, &probe(p), false));
                let (s, h, _) = call(&state, r).await;
                assert_eq!(
                    s,
                    StatusCode::UNAUTHORIZED,
                    "{method} {p} anonymous from {peer}"
                );
                assert_eq!(h[header::WWW_AUTHENTICATE], "Bearer", "{method} {p}");
            }
        }
    }
    for (method, p) in [
        ("GET", "/login"),
        ("POST", "/login"),
        ("POST", "/logout"),
        ("GET", "/setup"),
        ("POST", "/setup"),
    ] {
        let (s, _, b) = call(&state, anonymous(from(REMOTE, method, p, false))).await;
        let answer = String::from_utf8_lossy(&b);
        assert_ne!(s, StatusCode::FORBIDDEN, "{method} {p}: {answer}");
        // POST /login with no form is no sign-in; the route itself let the peer in.
        if p != "/login" || method == "GET" {
            assert_ne!(s, StatusCode::UNAUTHORIZED, "{method} {p}: {answer}");
        }
    }
    for p in &open {
        for method in ["GET", "POST"] {
            let (s, _, _) = call(&state, anonymous(from(REMOTE, method, &probe(p), false))).await;
            assert_ne!(s, StatusCode::FORBIDDEN, "{method} {p} from a remote peer");
            assert_ne!(
                s,
                StatusCode::UNAUTHORIZED,
                "{method} {p} from a remote peer"
            );
        }
    }
    // Signed in, every admin route is reached (whatever it answers then).
    for p in &admin {
        let (s, _, _) = call(&state, from(REMOTE, "GET", &probe(p), false)).await;
        assert!(![401, 403].contains(&s.as_u16()), "GET {p} signed in: {s}");
    }
    // The plain port: open routes as before, everything else refused (non-browser: 403),
    // except Blue Iris's online check, a non-browser GET of `/` (`blue_iris_root`).
    for p in &open {
        let (s, _, _) = call(&state, plain(from(REMOTE, "GET", &probe(p), false))).await;
        assert_ne!(s, StatusCode::FORBIDDEN, "GET {p} on the plain port");
    }
    for p in admin.iter().chain(login.iter()) {
        for method in ["GET", "POST"] {
            let (s, _, _) = call(&state, plain(from(REMOTE, method, &probe(p), false))).await;
            if method == "GET" && *p == "/" {
                assert_eq!(s, StatusCode::OK, "GET / on the plain port (Blue Iris)");
            } else {
                assert_eq!(s, StatusCode::FORBIDDEN, "{method} {p} on the plain port");
            }
        }
    }
}

/// S1: a request as a DNS-rebound page makes it. The peer is this machine and `Origin`
/// matches `Host`, so only the `Host` itself gives it away.
fn with_host(mut req: Request<Body>, host: &str) -> Request<Body> {
    req.headers_mut()
        .insert(header::HOST, host.parse().unwrap());
    let origin = format!("https://{host}");
    req.headers_mut()
        .insert(header::ORIGIN, origin.parse().unwrap());
    req
}

/// S1: the admin routes refuse a DNS name they do not know, on every method, whatever the
/// peer, and the `Origin == Host` check alone would have let these through.
#[tokio::test]
async fn dns_rebound_admin_requests_are_refused() {
    let state = test_state();
    let rebound = "rebind.attacker.test:32168";
    for (method, uri) in [
        ("GET", "/config"),
        ("POST", "/config"),
        ("GET", "/logs"),
        ("GET", "/v1/dataset/image?path=x.jpg"),
        ("POST", "/config/restart"),
        ("GET", "/v1/fs/browse"),
    ] {
        for host in [rebound, "localhost.evil.test", "localhost.evil.test:32168"] {
            let (s, h, b) = call(&state, with_host(from(LOCAL, method, uri, false), host)).await;
            let body = String::from_utf8_lossy(&b).to_string();
            assert_eq!(s, StatusCode::FORBIDDEN, "{method} {uri} {host}: {body}");
            assert!(
                h[header::CONTENT_TYPE]
                    .to_str()
                    .unwrap()
                    .starts_with("application/json"),
                "{method} {uri}"
            );
            let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
            assert_eq!(j["success"], false);
            let msg = j["message"].as_str().unwrap();
            assert_eq!(j["error"], msg);
            assert!(msg.contains(host), "{msg}");
            assert!(msg.contains("allowed_hosts"), "{msg}");
        }
        // Browsers get a page.
        let (s, h, b) = call(&state, with_host(from(LOCAL, method, uri, true), rebound)).await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{method} {uri}");
        assert!(
            h[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .starts_with("text/html")
        );
        assert!(String::from_utf8_lossy(&b).contains("allowed_hosts"));
    }
    assert_eq!(state.config_read().port, Config::default().port);
    // Neither a session (above) nor the API token lifts it: the rebound browser may be on the
    // LAN.
    let open = remote_state_with_token(|_| {});
    let req = with_host(signed_in(from(REMOTE, "GET", "/config", false)), rebound);
    assert_eq!(call(&open, req).await.0, StatusCode::FORBIDDEN);
    // A remote peer, signed in or not, gets the same refusal: the name is the problem.
    for req in [
        from(REMOTE, "GET", "/config", false),
        anonymous(from(REMOTE, "GET", "/config", false)),
    ] {
        let (s, _, b) = call(&state, with_host(req, rebound)).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        assert!(String::from_utf8_lossy(&b).contains("allowed_hosts"));
    }
}

/// S1: IP literals, `localhost` and `allowed_hosts` names reach the handler.
#[tokio::test]
async fn admin_hosts_that_cannot_be_rebound_pass() {
    let state = test_state();
    for host in [
        "localhost",
        "localhost:32168",
        "LOCALHOST.:32168",
        "LocalHost.",
        "127.0.0.1:32168",
        "[::1]:32168",
        "[::1]",
    ] {
        let req = with_host(from(LOCAL, "GET", "/config", false), host);
        assert_eq!(call(&state, req).await.0, StatusCode::OK, "{host}");
    }
    // LAN administration by address, with a browser's matching Origin on a POST.
    let lan = remote_state_with_token(|_| {});
    for host in ["192.168.1.10:32168", "[fe80::1]:32168"] {
        let req = with_host(signed_in(from(REMOTE, "GET", "/config", false)), host);
        assert_eq!(call(&lan, req).await.0, StatusCode::OK, "{host}");
    }
    // A listed name, in any case, with or without a port or a trailing dot; its
    // subdomains and other names stay out.
    let named = remote_state_with_token(|c| c.allowed_hosts = vec!["nas.home.arpa".into()]);
    for host in [
        "nas.home.arpa",
        "NAS.Home.Arpa:32168",
        "nas.home.arpa.:32168",
    ] {
        let req = with_host(signed_in(from(REMOTE, "GET", "/config", false)), host);
        assert_eq!(call(&named, req).await.0, StatusCode::OK, "{host}");
    }
    for host in ["x.nas.home.arpa", "nas.home.arpa.evil.test", "home.arpa"] {
        let req = with_host(signed_in(from(REMOTE, "GET", "/config", false)), host);
        assert_eq!(call(&named, req).await.0, StatusCode::FORBIDDEN, "{host}");
    }
}

/// S1: a saved `allowed_hosts` is read per request, and the refusal never echoes more than
/// 100 characters of what the client sent.
#[tokio::test]
async fn allowed_hosts_apply_at_once_and_the_refusal_stays_short() {
    let state = test_state();
    let req = with_host(from(LOCAL, "GET", "/config", false), "nas.home.arpa");
    assert_eq!(call(&state, req).await.0, StatusCode::FORBIDDEN);
    let body = "allowed_hosts=nas.home.arpa";
    let (s, _, b) = call(&state, post_form("/config", body, false)).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    let req = with_host(from(LOCAL, "GET", "/config", false), "nas.home.arpa");
    assert_eq!(call(&state, req).await.0, StatusCode::OK);

    let long = format!("{}.test", "a".repeat(300));
    let req = with_host(from(LOCAL, "GET", "/config", false), &long);
    let (s, _, b) = call(&state, req).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let text = String::from_utf8_lossy(&b);
    assert!(text.contains(&"a".repeat(100)), "{text}");
    assert!(!text.contains(&"a".repeat(101)), "{text}");
}

/// The open routes do not look at `Host` for a client that is no browser: Blue Iris may use
/// any name it likes. A browser's POST (it sends `Origin` and `Sec-Fetch-Site`) is answered
/// under an IP address, `localhost` or an `allowed_hosts` name only, on both ports: a page can
/// point a name of its own at this server, and then its `Origin` equals the `Host`.
#[tokio::test]
async fn open_routes_ignore_the_host() {
    const POSTS: [&str; 3] = [
        "/v1/vision/detection",
        "/v1/vision/custom/ipcam-general",
        "/v1/vision/custom/list",
    ];
    let state = test_state();
    for host in [
        "rebind.attacker.test:32168",
        "blue-iris-target",
        "localhost",
    ] {
        let posts = POSTS.map(|uri| ("POST", uri));
        for (method, uri) in posts
            .into_iter()
            .chain([("GET", "/v1/status"), ("GET", "/favicon.ico")])
        {
            let mut req = with_host(from(REMOTE, method, uri, false), host);
            // `with_host` adds a browser's `Origin`; Blue Iris sends none.
            req.headers_mut().remove(header::ORIGIN);
            let (s, _, _) = call(&state, req).await;
            assert_ne!(s, StatusCode::FORBIDDEN, "{method} {uri} {host}");
        }
    }
    // What a page of `host` sends with a POST: both headers, or one of them.
    let browser = |host: &str, uri: &str, tls: bool, which: usize| {
        let mut req = with_host(from(REMOTE, "POST", uri, false), host);
        let scheme = if tls { "https" } else { "http" };
        let h = req.headers_mut();
        h.remove(header::ORIGIN);
        if which != 1 {
            h.insert("origin", format!("{scheme}://{host}").parse().unwrap());
        }
        if which != 0 {
            h.insert("sec-fetch-site", "same-origin".parse().unwrap());
        }
        if tls { anonymous(req) } else { plain(req) }
    };
    let named = test_state_with(|c| c.allowed_hosts = vec!["nas.home.arpa".into()]);
    for uri in POSTS {
        for tls in [false, true] {
            for which in 0..3 {
                let what = format!("{uri} tls {tls} headers {which}");
                for host in ["rebind.attacker.test:32168", "nas.home.arpa:32168"] {
                    let (s, _, b) = call(&state, browser(host, uri, tls, which)).await;
                    let text = String::from_utf8_lossy(&b);
                    assert_eq!(s, StatusCode::FORBIDDEN, "{what} {host}: {text}");
                    assert!(text.contains("allowed_hosts"), "{what}: {text}");
                }
                for host in ["192.168.1.5:32168", "[fd00::10]:32168", "localhost:32168"] {
                    let (s, _, _) = call(&state, browser(host, uri, tls, which)).await;
                    assert_ne!(s, StatusCode::FORBIDDEN, "{what} {host}");
                }
                let req = browser("nas.home.arpa:32168", uri, tls, which);
                assert_ne!(call(&named, req).await.0, StatusCode::FORBIDDEN, "{what}");
                let req = browser("x.nas.home.arpa:32168", uri, tls, which);
                assert_eq!(call(&named, req).await.0, StatusCode::FORBIDDEN, "{what}");
            }
        }
    }
}

/// Whether `h` sets the session cookie.
fn set_cookie_has_session(h: &HeaderMap) -> bool {
    h.get_all(header::SET_COOKIE).iter().any(|v| {
        v.to_str()
            .unwrap_or_default()
            .starts_with("__Host-bop_session=")
            && !v.to_str().unwrap_or_default().contains("Max-Age=0")
    })
}

/// SV-01: a state-changing admin request from another site is refused, same-origin and
/// header-less ones reach the handler.
#[tokio::test]
async fn cross_site_admin_posts_are_refused() {
    let state = test_state();
    let post = |headers: &[(&str, &str)], html: bool| {
        let mut b = Request::post("/config")
            .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded");
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        if html {
            b = b.header(header::ACCEPT, "text/html");
        }
        from_peer(b.body(Body::from("port=4000")).unwrap(), LOCAL)
    };
    let host = ("host", "localhost:32168");
    // Cross-site: 403 as JSON, and as a page for browsers; the config is untouched. Over
    // HTTPS (the test default) a plain-HTTP page of this very host and a same-site page are
    // foreign too.
    for headers in [
        vec![host, ("sec-fetch-site", "cross-site")],
        vec![host, ("origin", "http://evil.example")],
        vec![host, ("origin", "null")],
        vec![host, ("referer", "http://evil.example/page")],
        vec![host, ("origin", "https://localhost:8080")],
        vec![host, ("origin", "http://localhost:32168")],
        vec![host, ("referer", "http://localhost:32168/config")],
        vec![host, ("sec-fetch-site", "same-site")],
    ] {
        let (s, h, b) = call(&state, post(&headers, false)).await;
        let body = String::from_utf8_lossy(&b).to_string();
        assert_eq!(s, StatusCode::FORBIDDEN, "{headers:?}: {body}");
        assert!(
            h[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .starts_with("application/json")
        );
        let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(j["success"], false);
        assert!(j["message"].as_str().unwrap().contains("Cross-site"), "{j}");
        assert!(!set_cookie_has_session(&h), "nothing signs in on a refusal");
        let (s, h, b) = call(&state, post(&headers, true)).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        assert!(
            h[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .starts_with("text/html")
        );
        assert!(String::from_utf8_lossy(&b).contains("Forbidden"));
        assert_eq!(state.config_read().port, Config::default().port);
    }
    // Same-origin (Origin, Referer, Sec-Fetch-Site) and header-less: the handler runs.
    for (i, headers) in [
        vec![host, ("origin", "https://localhost:32168")],
        vec![host, ("referer", "https://localhost:32168/config")],
        vec![host, ("sec-fetch-site", "same-origin")],
        vec![host],
        vec![
            host,
            ("origin", "https://LOCALHOST:32168"),
            ("sec-fetch-site", "none"),
        ],
    ]
    .into_iter()
    .enumerate()
    {
        let port = format!("port={}", 4001 + i);
        let req = {
            let mut b = Request::post("/config")
                .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
                .header(header::ACCEPT, "application/json");
            for (k, v) in &headers {
                b = b.header(*k, *v);
            }
            from_peer(b.body(Body::from(port)).unwrap(), LOCAL)
        };
        let (s, _, b) = call(&state, req).await;
        assert_eq!(
            s,
            StatusCode::OK,
            "{headers:?}: {}",
            String::from_utf8_lossy(&b)
        );
        assert_eq!(state.config_read().port, 4001 + i as u16, "{headers:?}");
    }
    // GET is never checked (nothing changes, nothing is readable cross-site).
    let req = from_peer(
        Request::get("/config")
            .header("host", "localhost:32168")
            .header("origin", "http://evil.example")
            .body(Body::empty())
            .unwrap(),
        LOCAL,
    );
    let (s, _, _) = call(&state, req).await;
    assert_eq!(s, StatusCode::OK);
    // The open routes have their own, narrower check (S2b, `guard::open_post`, tested in
    // `browser_tests`): a browser's cross-site POST there is refused too, one without the
    // browser headers (Blue Iris) is not.
    let req = from_peer(
        Request::post("/v1/vision/custom/list")
            .header("sec-fetch-site", "cross-site")
            .header("origin", "http://evil.example")
            .body(Body::empty())
            .unwrap(),
        REMOTE,
    );
    let (s, _, _) = call(&state, req).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let req = from_peer(
        Request::post("/v1/vision/custom/list")
            .body(Body::empty())
            .unwrap(),
        REMOTE,
    );
    let (s, _, _) = call(&state, req).await;
    assert_eq!(s, StatusCode::OK);
}

/// SV-05: `GET /v1/config` gives a request that is not signed in (on any address, loopback
/// included) only the restart poller's counters.
#[tokio::test]
async fn config_json_is_minimal_for_non_admin_peers() {
    let state = test_state();
    for peer in [REMOTE, LOCAL] {
        let (s, h, b) = call(&state, anonymous(from(peer, "GET", "/v1/config", false))).await;
        assert_eq!(s, StatusCode::OK);
        let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
        let mut keys: Vec<&str> = j.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "epoch",
                "generation",
                "pendingCount",
                "restartNeeded",
                "revision",
                "success"
            ],
            "{peer}"
        );
        assert!(j["revision"].is_u64() && j["generation"].is_u64() && j["epoch"].is_u64());
        assert!(h.contains_key(header::ETAG));
    }
    // The ETag round-trips to 304.
    let (_, h, _) = call(&state, anonymous(from(REMOTE, "GET", "/v1/config", false))).await;
    let etag = h[header::ETAG].to_str().unwrap().to_string();
    let req = anonymous(from_peer(
        Request::get("/v1/config")
            .header(header::IF_NONE_MATCH, etag)
            .body(Body::empty())
            .unwrap(),
        REMOTE,
    ));
    let (s, _, _) = call(&state, req).await;
    assert_eq!(s, StatusCode::NOT_MODIFIED);
    // Nothing of the config was read or written from disk for it.
    assert!(!state.config_path.exists());
    // A signed-in browser gets the full payload, from any address, and so does the API token
    // (more cases in `auth::tests`).
    let (_, _, b) = call(&state, from(REMOTE, "GET", "/v1/config", false)).await;
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert!(j["config"].is_object() && j["models"].is_array() && j["path"].is_string());
    std::fs::write(
        crate::admin_token::prepare(&state.config_read()).unwrap(),
        TOKEN,
    )
    .unwrap();
    let req = signed_in(from(REMOTE, "GET", "/v1/config", false));
    let (_, _, b) = call(&state, req).await;
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert!(j["config"].is_object());
    // The plain port never gives it, whatever the request shows.
    let mut req = plain(from(LOCAL, "GET", "/v1/config", false));
    req.headers_mut().insert(
        header::COOKIE,
        format!("__Host-bop_session={TEST_SESSION}")
            .parse()
            .unwrap(),
    );
    let (s, _, b) = call(&state, req).await;
    assert_eq!(s, StatusCode::OK);
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert!(j.get("config").is_none(), "{j}");
}

/// `GET /v1/config` is an open route with its own gate, so [`admin_only`] never sees it: a
/// rebound name gets the minimal answer of a stranger, even from this machine.
#[tokio::test]
async fn the_config_payload_is_not_served_to_a_rebound_name() {
    let state = test_state();
    let rebound = "rebind.attacker.test:32168";
    let req = with_host(from(LOCAL, "GET", "/v1/config", false), rebound);
    let (s, _, b) = call(&state, req).await;
    assert_eq!(s, StatusCode::OK);
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert!(j.get("config").is_none() && j.get("path").is_none(), "{j}");
    // The names an admin page is opened under keep the full payload.
    for host in ["127.0.0.1:32168", "localhost:32168", "[::1]:32168"] {
        let req = with_host(from(LOCAL, "GET", "/v1/config", false), host);
        let (_, _, b) = call(&state, req).await;
        let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert!(j["config"].is_object(), "{host}");
    }
}

/// SV-09: security headers on every answer, CSP on pages, no-store on JSON, a fallback
/// that never echoes the path, 405 for a method a path does not take.
#[tokio::test]
async fn security_headers_fallback_and_405() {
    let state = test_state();
    let (s, h, _) = call(&state, from(LOCAL, "GET", "/config", true)).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h["x-content-type-options"], "nosniff");
    assert_eq!(h["referrer-policy"], "same-origin");
    assert_eq!(h["x-frame-options"], "DENY");
    assert_eq!(h["content-security-policy"], guard::CSP);
    assert_eq!(h[header::CONTENT_TYPE], "text/html; charset=utf-8");
    let (s, h, _) = call(&state, from(REMOTE, "GET", "/v1/stats", false)).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h["x-content-type-options"], "nosniff");
    assert_eq!(h[header::CACHE_CONTROL], "no-store");
    assert!(!h.contains_key("content-security-policy"));
    // `/v1/config` keeps its own cache policy (ETag revalidation).
    let (_, h, _) = call(&state, from(REMOTE, "GET", "/v1/config", false)).await;
    assert_eq!(h[header::CACHE_CONTROL], "no-cache");
    // The 403 page carries them too (and no-store: nobody is signed in to it).
    let req = with_host(from(REMOTE, "GET", "/config", true), "rebind.attacker.test");
    let (s, h, _) = call(&state, req).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    assert_eq!(h[header::CACHE_CONTROL], "no-store");
    assert_eq!(h["content-security-policy"], guard::CSP);
    assert_eq!(h["x-frame-options"], "DENY");

    // Fallback: the path (with markup) is not in the answer, as JSON or HTML.
    let evil = "/no/such/%3Cscript%3Ealert(1)%3C/script%3E";
    let (s, h, b) = call(&state, from(REMOTE, "GET", evil, false)).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert!(
        h[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("application/json")
    );
    let body = String::from_utf8_lossy(&b);
    assert!(
        !body.contains("script") && !body.contains("no/such"),
        "{body}"
    );
    // QA-221: the server core's one refusal shape, `message` and `error` alike.
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&b).unwrap(),
        serde_json::json!({"success": false, "message": "Not found", "error": "Not found"})
    );
    // The page (it loads scripts, so the check is for the path's own text).
    let (s, h, b) = call(&state, from(REMOTE, "GET", evil, true)).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert!(
        h[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("text/html")
    );
    let body = String::from_utf8_lossy(&b);
    assert!(
        !body.contains("alert") && !body.contains("no/such"),
        "{body}"
    );
    assert_eq!(h["content-security-policy"], guard::CSP);
    assert_eq!(h[header::CACHE_CONTROL], "no-store");
    // On the app's look: signed in, the rail with no item current and the user's name;
    // signed out, an API token or a foreign host, nothing of the rail.
    for p in [
        "/static/theme.js?v=",
        "/static/style.css?v=",
        "<h1>Page not found</h1>",
        "<a href=\"/\">Home</a>",
    ] {
        assert!(body.contains(p), "{p}");
    }
    assert!(body.contains("id=\"rail\"") && body.contains("data-page=\"unlisted\""));
    assert!(!body.contains("aria-current=") && !body.contains("<!--bop:user-->"));
    for req in [
        anonymous(from(REMOTE, "GET", "/nope", true)),
        plain(from(LOCAL, "GET", "/nope", true)),
        bearer(from(REMOTE, "GET", "/nope", true), "not-the-token"),
        with_host(from(REMOTE, "GET", "/nope", true), "rebind.attacker.test"),
    ] {
        let (_, _, b) = call(&state, req).await;
        let body = String::from_utf8_lossy(&b);
        assert!(
            !body.contains("id=\"rail\"") && !body.contains("Sign out"),
            "{body}"
        );
    }
    let (s, _, _) = call(&state, from(REMOTE, "POST", "/nope", false)).await;
    assert_eq!(s, StatusCode::NOT_FOUND);

    // A method the path does not take: 405 (open route, or an admin route signed in).
    for (method, uri) in [
        ("DELETE", "/v1/devices"),
        ("PUT", "/"),
        ("PATCH", "/v1/stats"),
    ] {
        let (s, _, _) = call(&state, from(REMOTE, method, uri, false)).await;
        assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "{method} {uri}");
    }
    let (s, _, _) = call(&state, from(LOCAL, "DELETE", "/logs", false)).await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED);
}

/// Every admin route needs a sign-in, from every address: loopback is no exception any more.
/// A browser is sent to the login page, others get a JSON 401; signed in, a remote peer of
/// the local network gets the route. Blue Iris's routes stay open to everyone on the LAN.
#[tokio::test]
async fn admin_routes_need_a_sign_in_from_every_address() {
    let state = test_state();
    let admin = [
        ("GET", "/config"),
        ("POST", "/config"),
        ("GET", "/v1/fs/browse"),
        ("POST", "/v1/resources/export"),
        ("GET", "/"),
        ("GET", "/v1/stats"),
        ("GET", "/prometheus"),
        ("GET", "/v1/devices"),
        // Last: signed in, it really restarts (the token is cancelled `RESTART_DELAY` later).
        ("POST", "/config/restart"),
    ];
    for (method, uri) in admin {
        for peer in [REMOTE, LOCAL, "[::1]:50000"] {
            let (s, h, b) = call(&state, anonymous(from(peer, method, uri, false))).await;
            let body = String::from_utf8_lossy(&b).to_string();
            assert_eq!(s, StatusCode::UNAUTHORIZED, "{method} {uri} {peer}: {body}");
            assert_eq!(h[header::WWW_AUTHENTICATE], "Bearer");
            assert!(
                h[header::CONTENT_TYPE]
                    .to_str()
                    .unwrap()
                    .starts_with("application/json"),
                "{method} {uri}"
            );
            assert_eq!(h[header::CACHE_CONTROL], "no-store");
            let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
            assert_eq!(j["success"], false);
            assert!(j["message"].as_str().unwrap().contains("/login"), "{j}");
            // Browsers go to the login page (back here only for a GET).
            let (s, h, _) = call(&state, anonymous(from(peer, method, uri, true))).await;
            assert_eq!(s, StatusCode::SEE_OTHER, "{method} {uri}");
            let to = h[header::LOCATION].to_str().unwrap();
            if method == "GET" {
                assert_eq!(to, format!("/login?next={}", encode_uri_component(uri)));
            } else {
                assert_eq!(to, "/login");
            }
            assert_eq!(h[header::CACHE_CONTROL], "no-store");
        }
        if uri == "/config/restart" {
            // A refused restart schedules nothing: past the delay a scheduled one waits, the
            // token is still whole. (Checked before the signed-in call, which does restart.)
            tokio::time::sleep(config_page::RESTART_DELAY * 2).await;
            assert!(!state.restart.is_cancelled(), "a refused restart restarted");
        }
        // Signed in: the route, from another machine too.
        let (s, _, b) = call(&state, from(REMOTE, method, uri, true)).await;
        assert!(
            ![401, 403].contains(&s.as_u16()),
            "{method} {uri}: {}",
            String::from_utf8_lossy(&b)
        );
    }
    // The signed-in restart did restart.
    tokio::time::timeout(
        std::time::Duration::from_secs(30),
        state.restart.cancelled(),
    )
    .await
    .expect("the signed-in POST /config/restart cancels the generation's token");

    // Blue Iris's routes, the readiness probe and static files stay open to remote clients.
    for uri in [
        "/v1/config",
        "/static/style.css",
        "/favicon.ico",
        "/apple-touch-icon.png",
        "/static/manifest.webmanifest",
        "/v1/vision/custom/list",
    ] {
        let (s, _, _) = call(&state, anonymous(from(REMOTE, "GET", uri, false))).await;
        assert_eq!(s, StatusCode::OK, "{uri}");
    }
    let (s, _, b) = call(
        &state,
        anonymous(from_peer(
            Request::post("/v1/vision/detection")
                .header(
                    header::CONTENT_TYPE,
                    "multipart/form-data; boundary=XBOUNDARYX",
                )
                .body(Body::from(
                    "--XBOUNDARYX\r\nContent-Disposition: form-data; name=\"image\"; \
                         filename=\"t.jpg\"\r\nContent-Type: image/jpeg\r\n\r\nxx\r\n--XBOUNDARYX--\r\n",
                ))
                .unwrap(),
            REMOTE,
        )),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let r: VisionDetectionResponse = serde_json::from_slice(&b).unwrap();
    assert!(!r.success, "the test models failed to load: {r:?}");
    assert!(r.error.unwrap().contains("ipcam-general"));
}
