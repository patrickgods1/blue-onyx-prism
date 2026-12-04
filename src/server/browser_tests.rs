//! What the server tells browsers (S2b): `Cache-Control: no-store` on signed-in answers that set
//! no cache policy, `Clear-Site-Data: "cache"` on sign-out, `Cross-Origin-Resource-Policy` on
//! every answer and `Cross-Origin-Opener-Policy` on pages, the CSP's `base-uri` / `object-src`,
//! and the refusal of a browser's cross-site POST to an open route (Blue Iris sends neither
//! `Origin` nor `Sec-Fetch-Site` and is served as before).

use super::test_util::*;
use super::{Transport, guard};
use axum::body::Body;
use axum::http::{Request, StatusCode, header};

fn get(uri: &str, html: bool) -> Request<Body> {
    let mut b = Request::get(uri);
    if html {
        b = b.header(header::ACCEPT, "text/html");
    }
    b.body(Body::empty()).unwrap()
}

/// Signed-in answers without a cache policy of their own are `no-store`: a page or a JSON
/// answer behind the sign-in never stays in the browser's cache for the next person at that
/// computer. One that sets its own (the frames' `private, max-age=600`) keeps it.
#[tokio::test]
async fn signed_in_answers_are_no_store_unless_they_say_otherwise() {
    let state = test_state();
    for (uri, html) in [
        ("/config", true),
        ("/", true),
        ("/prometheus", false),
        ("/stats.json", false),
    ] {
        let (s, h, _) = call(&state, from_peer(get(uri, html), REMOTE)).await;
        assert_eq!(s, StatusCode::OK, "{uri}");
        assert_eq!(h[header::CACHE_CONTROL], "no-store", "{uri}");
    }
    // The rule itself: an answer's own policy wins.
    let own = axum::response::IntoResponse::into_response((
        [(header::CACHE_CONTROL, "private, max-age=600")],
        "frame",
    ));
    let own = super::auth::no_store_unless_set(own);
    assert_eq!(own.headers()[header::CACHE_CONTROL], "private, max-age=600");
    let none =
        super::auth::no_store_unless_set(axum::response::IntoResponse::into_response("page"));
    assert_eq!(none.headers()[header::CACHE_CONTROL], "no-store");
}

/// Signing out clears the browser's HTTP cache of this origin (and nothing else: the theme, the
/// Review page's settings and drafts live in localStorage and stay).
#[tokio::test]
async fn sign_out_clears_the_cache() {
    let state = test_state();
    let req = Request::post("/logout").body(Body::empty()).unwrap();
    let (s, h, _) = call(&state, from_peer(req, REMOTE)).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert_eq!(h["clear-site-data"], "\"cache\"");
}

/// `Cross-Origin-Resource-Policy: same-origin` on every answer (open, signed in, refused), so no
/// other site can embed a frame, an icon or a JSON answer; `Cross-Origin-Opener-Policy` on
/// pages; the CSP forbids `<base>` and plugins.
#[tokio::test]
async fn cross_origin_headers_on_every_answer() {
    let state = test_state();
    for (uri, html) in [
        ("/static/style.css", false),
        ("/favicon.ico", false),
        ("/v1/status", false),
        ("/v1/vision/custom/list", false),
        ("/config", true),
        ("/stats.json", false),
        ("/no/such", false),
    ] {
        let (_, h, _) = call(&state, from_peer(get(uri, html), REMOTE)).await;
        assert_eq!(h["cross-origin-resource-policy"], "same-origin", "{uri}");
        if html {
            assert_eq!(h["cross-origin-opener-policy"], "same-origin", "{uri}");
        } else {
            assert!(!h.contains_key("cross-origin-opener-policy"), "{uri}");
        }
    }
    let (_, h, _) = call(&state, anonymous(from_peer(get("/login", true), REMOTE))).await;
    assert_eq!(h["cross-origin-opener-policy"], "same-origin");
    assert_eq!(h["cross-origin-resource-policy"], "same-origin");
    let csp = h["content-security-policy"].to_str().unwrap();
    assert_eq!(csp, guard::CSP);
    assert!(csp.contains("base-uri 'none'"), "{csp}");
    assert!(csp.contains("object-src 'none'"), "{csp}");
}

/// A detection upload as Blue Iris sends it: no `Origin`, no `Sec-Fetch-*`, the server's address
/// as `Host`.
fn upload(uri: &str, transport: Transport, extra: &[(&str, &str)]) -> Request<Body> {
    let mut b = Request::post(uri)
        .header(header::HOST, "192.168.1.5:32168")
        .header(header::CONTENT_TYPE, "multipart/form-data; boundary=X");
    for (k, v) in extra {
        b = b.header(*k, *v);
    }
    let mut req = b.body(Body::from("--X--\r\n")).unwrap();
    req.extensions_mut().insert(transport);
    anonymous(from_peer(req, REMOTE))
}

/// A browser's POST to an open route from another site is refused (a hostile page could
/// otherwise make a visitor's browser feed images to the models, filling the queues and the
/// dataset); Blue Iris, curl and the server's own Test page are served.
#[tokio::test]
async fn cross_site_posts_to_open_routes_are_refused() {
    let state = test_state();
    for transport in [Transport::Plain, Transport::Tls] {
        for uri in [
            "/v1/vision/detection",
            "/v1/vision/custom/ipcam-general",
            "/v1/vision/custom/list",
        ] {
            for extra in [
                vec![("sec-fetch-site", "cross-site")],
                vec![("origin", "http://evil.test")],
                vec![("origin", "null")],
                vec![("origin", "http://192.168.1.5:9999")],
                vec![
                    ("origin", "http://192.168.1.5:32168"),
                    ("sec-fetch-site", "cross-site"),
                ],
            ] {
                let what = format!("{transport:?} {uri} {extra:?}");
                let (s, h, b) = call(&state, upload(uri, transport, &extra)).await;
                assert_eq!(
                    s,
                    StatusCode::FORBIDDEN,
                    "{what}: {}",
                    String::from_utf8_lossy(&b)
                );
                assert_eq!(h[header::CACHE_CONTROL], "no-store", "{what}");
                let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
                assert_eq!(j["success"], false, "{what}");
            }
            // Blue Iris (no browser headers), and a page of this server.
            let scheme = if transport == Transport::Tls {
                "https"
            } else {
                "http"
            };
            let own = format!("{scheme}://192.168.1.5:32168");
            for extra in [
                vec![],
                vec![("origin", own.as_str()), ("sec-fetch-site", "same-origin")],
                vec![("origin", own.as_str())],
                vec![("sec-fetch-site", "same-origin")],
                vec![("sec-fetch-site", "none")],
            ] {
                let what = format!("{transport:?} {uri} {extra:?}");
                let (s, _, b) = call(&state, upload(uri, transport, &extra)).await;
                assert_ne!(
                    s,
                    StatusCode::FORBIDDEN,
                    "{what}: {}",
                    String::from_utf8_lossy(&b)
                );
            }
        }
    }
    // A cross-site GET of an open route is not a state change: served (its answer cannot be read
    // cross-site, and CORP keeps it from being embedded).
    let mut req = get("/v1/vision/custom/list", false);
    req.headers_mut()
        .insert("sec-fetch-site", "cross-site".parse().unwrap());
    let (s, _, _) = call(&state, anonymous(from_peer(req, REMOTE))).await;
    assert_eq!(s, StatusCode::OK);
}
