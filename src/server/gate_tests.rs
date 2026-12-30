//! The plain HTTP port's gate (`plain_gate`) and the legacy cookie: what the plain port serves,
//! where it sends a browser, what it refuses, and that the `bop_admin` cookie of earlier versions
//! is cleared on both ports and never read.

use super::test_util::*;
use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode, header};

/// The HTTPS port the gate redirects to in these tests.
const HTTPS: u16 = 32169;

fn get(uri: &str, host: &str, html: bool) -> Request<Body> {
    let mut b = Request::get(uri).header(header::HOST, host);
    if html {
        b = b.header(header::ACCEPT, "text/html,application/xhtml+xml");
    }
    plain(from_peer(b.body(Body::empty()).unwrap(), REMOTE))
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn cookies(h: &HeaderMap) -> Vec<String> {
    h.get_all(header::SET_COOKIE)
        .iter()
        .map(|v| v.to_str().unwrap().to_string())
        .collect()
}

const CLEARED: &str = "bop_admin=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0";

/// A browser's GET of a UI page on the plain port is sent to the same page over HTTPS, under the
/// host it used (its port dropped, IPv6 bracketed), with the query; no HSTS.
#[tokio::test]
async fn browsers_are_redirected_to_https_with_the_exact_location() {
    let state = test_state();
    for (host, uri, want) in [
        (
            "localhost:32168",
            "/config",
            "https://localhost:32169/config",
        ),
        (
            "192.168.1.5:32168",
            "/train/review?a=1&b=2",
            "https://192.168.1.5:32169/train/review?a=1&b=2",
        ),
        ("[fe80::1]:32168", "/", "https://[fe80::1]:32169/"),
        ("[::1]", "/logs", "https://[::1]:32169/logs"),
        ("LOCALHOST", "/stats", "https://localhost:32169/stats"),
        (
            "localhost:32168",
            "/login?next=%2Fconfig",
            "https://localhost:32169/login?next=%2Fconfig",
        ),
        // Paths a browser would read as another host never get into Location.
        (
            "localhost:32168",
            "//evil.test/x",
            "https://localhost:32169/",
        ),
        (
            "localhost:32168",
            "/%5Cevil.test",
            "https://localhost:32169/%5Cevil.test",
        ),
    ] {
        let (s, h, b) = call_with_https(&state, Some(HTTPS), get(uri, host, true)).await;
        assert_eq!(
            s,
            StatusCode::PERMANENT_REDIRECT,
            "{host} {uri}: {}",
            text(&b)
        );
        assert_eq!(h[header::LOCATION], want, "{host} {uri}");
        assert!(!h.contains_key("strict-transport-security"));
        assert_eq!(h[header::CACHE_CONTROL], "no-store");
    }
    // A raw backslash path (an HTTP client may send one) is refused by `safe_next`: home.
    let req = Request::get("/x")
        .header(header::HOST, "localhost:32168")
        .header(header::ACCEPT, "text/html")
        .body(Body::empty())
        .unwrap();
    let mut req = plain(from_peer(req, REMOTE));
    *req.uri_mut() = "/\\evil.test"
        .parse()
        .unwrap_or_else(|_| "/x".parse().unwrap());
    let (s, h, _) = call_with_https(&state, Some(HTTPS), req).await;
    assert_eq!(s, StatusCode::PERMANENT_REDIRECT);
    let to = h[header::LOCATION].to_str().unwrap();
    assert!(
        to == "https://localhost:32169/" || to == "https://localhost:32169/x",
        "{to}"
    );
    // HEAD is a browser's GET too.
    let req = plain(from_peer(
        Request::head("/config")
            .header(header::HOST, "localhost:32168")
            .header(header::ACCEPT, "text/html")
            .body(Body::empty())
            .unwrap(),
        REMOTE,
    ));
    let (s, _, _) = call_with_https(&state, Some(HTTPS), req).await;
    assert_eq!(s, StatusCode::PERMANENT_REDIRECT);
}

/// A host the admin routes would not answer under gets 403, not a redirect to that name.
#[tokio::test]
async fn a_foreign_host_is_refused_not_redirected() {
    let state = test_state();
    for host in [
        "rebind.attacker.test:32168",
        "nas.home.arpa",
        "localhost.evil.test",
    ] {
        let (s, h, b) = call_with_https(&state, Some(HTTPS), get("/config", host, true)).await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{host}");
        assert!(!h.contains_key(header::LOCATION));
        assert!(text(&b).contains("allowed_hosts"), "{}", text(&b));
    }
    // Listed: redirected under that name.
    let named = test_state_with(|c| c.allowed_hosts = vec!["nas.home.arpa".into()]);
    let (s, h, _) = call_with_https(
        &named,
        Some(HTTPS),
        get("/config", "NAS.home.arpa:32168", true),
    )
    .await;
    assert_eq!(s, StatusCode::PERMANENT_REDIRECT);
    assert_eq!(h[header::LOCATION], "https://nas.home.arpa:32169/config");
}

/// Anything but a browser's GET: 403 JSON naming the HTTPS address. A request with
/// `Authorization` is refused before anything is compared or counted.
#[tokio::test]
async fn other_requests_get_403_json_and_credentials_are_never_looked_at() {
    let state = test_state();
    std::fs::write(
        crate::admin_token::prepare(&state.config_read()).unwrap(),
        "ab".repeat(32),
    )
    .unwrap();
    let post = |uri: &str, html: bool| {
        let mut b = Request::post(uri)
            .header(header::HOST, "192.168.1.5:32168")
            .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded");
        if html {
            b = b.header(header::ACCEPT, "text/html");
        }
        plain(from_peer(b.body(Body::from("port=4000")).unwrap(), REMOTE))
    };
    for req in [
        post("/config", true),
        post("/config/restart", false),
        post("/login", true),
        post("/setup", false),
        get("/config", "192.168.1.5:32168", false),
        get("/prometheus", "192.168.1.5:32168", false),
    ] {
        let what = format!("{} {}", req.method(), req.uri());
        let (s, h, b) = call_with_https(&state, Some(HTTPS), req).await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{what}");
        assert!(
            h[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .starts_with("application/json"),
            "{what}"
        );
        let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert!(
            j["message"]
                .as_str()
                .unwrap()
                .contains("https://192.168.1.5:32169/"),
            "{what}: {j}"
        );
    }
    assert_eq!(
        state.config_read().port,
        crate::config::Config::default().port
    );
    assert!(!state.restart.is_cancelled());
    // Authorization: refused for a browser too, uncounted, even with the right token.
    for (i, token) in ["ab".repeat(32), "cd".repeat(32)]
        .into_iter()
        .cycle()
        .take(12)
        .enumerate()
    {
        let mut req = get("/prometheus", "localhost:32168", i % 2 == 0);
        req.headers_mut().insert(
            header::AUTHORIZATION,
            format!("Bearer {token}").parse().unwrap(),
        );
        let (s, _, b) = call_with_https(&state, Some(HTTPS), req).await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{}", text(&b));
        assert!(text(&b).contains("plain HTTP"), "{}", text(&b));
    }
    let remote = "10.0.0.5".parse().unwrap();
    assert_eq!(state.admin_failures.lock().unwrap().count(remote), 0);
    assert_eq!(state.login.failures.lock().unwrap().count(remote), 0);
}

/// Blue Iris's online check is `GET /` with `Accept: */*` (0.2.0 answered its welcome page): on
/// the plain port a non-browser `GET` / `HEAD /` gets a 200 naming the HTTPS address, whatever
/// the host or the HTTPS listener; a browser still goes to HTTPS, another method or a credential
/// is still refused, and nothing of the web UI is served.
#[tokio::test]
async fn blue_iris_online_check_on_the_root_is_answered() {
    let state = test_state();
    let blue_iris = |method: &str, accept: Option<&str>, host: &str| {
        let mut b = Request::builder()
            .method(method)
            .uri("/")
            .header(header::HOST, host);
        if let Some(a) = accept {
            b = b.header(header::ACCEPT, a);
        }
        plain(from_peer(b.body(Body::empty()).unwrap(), LOCAL))
    };
    for (method, accept, host, https) in [
        ("GET", Some("*/*"), "127.0.0.1:32168", Some(HTTPS)),
        ("GET", None, "127.0.0.1:32168", Some(HTTPS)),
        (
            "GET",
            Some("application/json"),
            "192.168.1.10:32168",
            Some(HTTPS),
        ),
        ("HEAD", Some("*/*"), "127.0.0.1:32168", Some(HTTPS)),
        ("GET", Some("*/*"), "blue-iris-pc:32168", Some(HTTPS)),
        ("GET", Some("*/*"), "127.0.0.1:32168", None),
    ] {
        let what = format!("{method} / Accept={accept:?} Host={host} https={https:?}");
        let (s, h, b) = call_with_https(&state, https, blue_iris(method, accept, host)).await;
        assert_eq!(s, StatusCode::OK, "{what}: {}", text(&b));
        assert_eq!(h[header::CACHE_CONTROL], "no-store", "{what}");
        if method == "GET" {
            let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
            assert_eq!(j["success"], true, "{what}");
            assert!(
                j["message"].as_str().unwrap().contains(":32169/"),
                "{what}: {j}"
            );
            let lower = text(&b).to_ascii_lowercase();
            assert!(
                !lower.contains("<html") && !lower.contains("<!doctype"),
                "{what}: no page of the web UI"
            );
        }
    }
    // A browser still goes to HTTPS; another method or a credential is still refused.
    let (s, h, _) = call_with_https(
        &state,
        Some(HTTPS),
        blue_iris("GET", Some("text/html"), "127.0.0.1:32168"),
    )
    .await;
    assert_eq!(s, StatusCode::PERMANENT_REDIRECT);
    assert_eq!(h[header::LOCATION], "https://127.0.0.1:32169/");
    let (s, _, _) = call_with_https(
        &state,
        Some(HTTPS),
        blue_iris("POST", Some("*/*"), "127.0.0.1:32168"),
    )
    .await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let mut req = blue_iris("GET", Some("*/*"), "127.0.0.1:32168");
    req.headers_mut()
        .insert(header::AUTHORIZATION, "Bearer x".parse().unwrap());
    let (s, _, _) = call_with_https(&state, Some(HTTPS), req).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    // Only the root: another UI page is still refused.
    let (s, _, _) = call_with_https(
        &state,
        Some(HTTPS),
        get("/config", "127.0.0.1:32168", false),
    )
    .await;
    assert_eq!(s, StatusCode::FORBIDDEN);
}

/// The HTTPS listener down: a browser learns that, rather than being sent nowhere.
#[tokio::test]
async fn https_down_is_503() {
    let state = test_state();
    let (s, h, b) = call_with_https(&state, None, get("/config", "localhost:32168", true)).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
    assert!(!h.contains_key(header::LOCATION));
    assert!(text(&b).contains("HTTPS"), "{}", text(&b));
    // Blue Iris is not affected.
    let req = get("/v1/vision/custom/list", "localhost:32168", false);
    assert_eq!(call_with_https(&state, None, req).await.0, StatusCode::OK);
}

/// The open routes are served on the plain port as on HTTPS, for anyone on the LAN.
#[tokio::test]
async fn open_routes_are_served_on_the_plain_port() {
    let state = test_state();
    for uri in [
        "/v1/vision/custom/list",
        "/v1/config",
        "/static/style.css",
        "/static/live.js",
        "/favicon.ico",
        "/apple-touch-icon.png",
        "/apple-touch-icon-precomposed.png",
        "/static/manifest.webmanifest",
        "/static/icon-192.png",
        "/static/icon-512.png",
        "/static/icon-maskable-512.png",
    ] {
        let (s, _, _) = call_with_https(&state, Some(HTTPS), get(uri, "blue-iris-pc", true)).await;
        assert_eq!(s, StatusCode::OK, "{uri}");
    }
    let (s, _, _) =
        call_with_https(&state, Some(HTTPS), get("/v1/status", "localhost", false)).await;
    assert_eq!(
        s,
        StatusCode::SERVICE_UNAVAILABLE,
        "the test models failed: 503, not 403"
    );
    let req = plain(from_peer(
        Request::post("/v1/vision/custom/ipcam-general")
            .header(header::CONTENT_TYPE, "multipart/form-data; boundary=X")
            .body(Body::from("--X--\r\n"))
            .unwrap(),
        REMOTE,
    ));
    let (s, _, _) = call_with_https(&state, Some(HTTPS), req).await;
    assert_ne!(s, StatusCode::FORBIDDEN);
    // An unknown path is no open route: gated like the UI.
    let (s, _, _) = call_with_https(&state, Some(HTTPS), get("/no/such", "localhost", false)).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    // A request without the transport marker (not from the accept loop) counts as plain, also
    // with the test session's cookie.
    let mut req = from_peer(
        Request::get("/config")
            .header(header::ACCEPT, "text/html")
            .body(Body::empty())
            .unwrap(),
        LOCAL,
    );
    req.extensions_mut().remove::<super::Transport>();
    let resp = tower::ServiceExt::oneshot(router_with_https(&state, Some(HTTPS)), req)
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::PERMANENT_REDIRECT);
}

/// `bop_admin` is cleared on every plain-port answer and on HTTPS answers to requests that send
/// it; it never signs anyone in.
#[tokio::test]
async fn the_legacy_cookie_is_cleared_on_both_ports_and_ignored() {
    let state = test_state();
    std::fs::write(
        crate::admin_token::prepare(&state.config_read()).unwrap(),
        "ab".repeat(32),
    )
    .unwrap();
    for req in [
        get("/v1/vision/custom/list", "localhost", false),
        get("/config", "localhost:32168", true),
        get("/config", "localhost:32168", false),
    ] {
        let (_, h, _) = call_with_https(&state, Some(HTTPS), req).await;
        assert!(
            cookies(&h).contains(&CLEARED.to_string()),
            "{:?}",
            cookies(&h)
        );
    }
    // HTTPS: only when the request sends it.
    let (_, h, _) = call(
        &state,
        from_peer(
            Request::get("/v1/status").body(Body::empty()).unwrap(),
            LOCAL,
        ),
    )
    .await;
    assert!(cookies(&h).is_empty(), "{:?}", cookies(&h));
    let legacy = |uri: &str, html: bool| {
        let mut b =
            Request::get(uri).header(header::COOKIE, format!("bop_admin={}", "ab".repeat(32)));
        if html {
            b = b.header(header::ACCEPT, "text/html");
        }
        from_peer(b.body(Body::empty()).unwrap(), REMOTE)
    };
    let (s, h, _) = call(&state, legacy("/config", false)).await;
    assert_eq!(
        s,
        StatusCode::UNAUTHORIZED,
        "the old cookie with the right token is no sign-in"
    );
    assert!(
        cookies(&h).contains(&CLEARED.to_string()),
        "{:?}",
        cookies(&h)
    );
    let (s, h, _) = call(&state, legacy("/config", true)).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert!(cookies(&h).contains(&CLEARED.to_string()));
    let (_, h, b) = call(&state, legacy("/v1/config", false)).await;
    assert!(cookies(&h).contains(&CLEARED.to_string()));
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert!(j.get("config").is_none(), "{j}");
    // Uncounted: it is not compared at all.
    assert_eq!(
        state
            .admin_failures
            .lock()
            .unwrap()
            .count("10.0.0.5".parse().unwrap()),
        0
    );
}

/// `Authorization` on the plain port is refused on every path, the open routes included (the
/// token would travel unencrypted whatever it was sent to), before anything is compared or
/// counted. Blue Iris sends no such header, so it is not affected.
#[tokio::test]
async fn authorization_is_refused_on_every_plain_path() {
    let state = test_state();
    std::fs::write(
        crate::admin_token::prepare(&state.config_read()).unwrap(),
        "ab".repeat(32),
    )
    .unwrap();
    let with_auth = |mut req: Request<Body>| {
        req.headers_mut().insert(
            header::AUTHORIZATION,
            format!("Bearer {}", "ab".repeat(32)).parse().unwrap(),
        );
        req
    };
    let detection = || {
        plain(from_peer(
            Request::post("/v1/vision/detection")
                .header(header::HOST, "192.168.1.5:32168")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=X")
                .body(Body::from("--X--\r\n"))
                .unwrap(),
            REMOTE,
        ))
    };
    let mut requests = vec![
        ("detection", with_auth(detection())),
        (
            "custom",
            with_auth(plain(from_peer(
                Request::post("/v1/vision/custom/ipcam-general")
                    .header(header::HOST, "192.168.1.5:32168")
                    .header(header::CONTENT_TYPE, "multipart/form-data; boundary=X")
                    .body(Body::from("--X--\r\n"))
                    .unwrap(),
                REMOTE,
            ))),
        ),
    ];
    for uri in [
        "/v1/status",
        "/static/style.css",
        "/v1/config",
        "/v1/vision/custom/list",
        "/favicon.ico",
    ] {
        requests.push((uri, with_auth(get(uri, "192.168.1.5:32168", false))));
    }
    for (what, req) in requests {
        let (s, h, b) = call_with_https(&state, Some(HTTPS), req).await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{what}: {}", text(&b));
        assert!(text(&b).contains("plain HTTP"), "{what}: {}", text(&b));
        assert_eq!(h[header::CACHE_CONTROL], "no-store", "{what}");
    }
    let remote = "10.0.0.5".parse().unwrap();
    assert_eq!(state.admin_failures.lock().unwrap().count(remote), 0);
    assert_eq!(state.login.failures.lock().unwrap().count(remote), 0);
    // Without the header the same requests are served (Blue Iris).
    let (s, _, _) = call_with_https(&state, Some(HTTPS), detection()).await;
    assert_ne!(s, StatusCode::FORBIDDEN);
    let req = get("/v1/config", "192.168.1.5:32168", false);
    assert_eq!(
        call_with_https(&state, Some(HTTPS), req).await.0,
        StatusCode::OK
    );
}

/// S2b review: a detection upload refused on the plain port for its `Authorization` is drained
/// like the API's other refusals (the client reads the 403, not a reset connection).
#[tokio::test]
async fn a_refused_plain_upload_is_drained() {
    use futures_util::StreamExt as _;
    let state = test_state();
    let read = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = read.clone();
    let chunks = futures_util::stream::iter(
        [&b"--X\r\n"[..], &[b'z'; 4096][..], &b"\r\n--X--\r\n"[..]]
            .map(|c| Ok::<_, std::io::Error>(bytes::Bytes::copy_from_slice(c))),
    )
    .chain(futures_util::stream::poll_fn(move |_| {
        flag.store(true, std::sync::atomic::Ordering::SeqCst);
        std::task::Poll::Ready(None)
    }));
    let req = plain(from_peer(
        Request::post("/v1/vision/detection")
            .header(header::HOST, "192.168.1.5:32168")
            .header(header::CONTENT_TYPE, "multipart/form-data; boundary=X")
            .header(header::AUTHORIZATION, "Bearer x")
            .body(Body::from_stream(chunks))
            .unwrap(),
        REMOTE,
    ));
    let (s, _, _) = call_with_https(&state, Some(HTTPS), req).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    assert!(
        read.load(std::sync::atomic::Ordering::SeqCst),
        "the upload was read to its end"
    );
}
