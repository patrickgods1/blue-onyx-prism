//! Who is signed in ([`super`]) at the router: sessions, the API and metrics tokens, the markers
//! filled in each page, and what every refusal says. The helpers here also serve the tests of the
//! pages.

use super::super::test_util::*;
use super::limits::WINDOW;
use super::*;
use crate::accounts::{Store, User};
use crate::server::{AppState, router};
use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode, header};
use std::path::PathBuf;
use std::sync::Arc;
use tower::ServiceExt;

pub(super) fn token_a() -> String {
    "ab".repeat(32)
}

fn token_b() -> String {
    "cd".repeat(32)
}

pub(super) fn token_path(state: &AppState) -> PathBuf {
    crate::admin_token::prepare(&state.config_read()).unwrap()
}

pub(super) fn root(state: &AppState) -> PathBuf {
    state.running().data_root()
}

/// A test state whose API token file holds [`token_a`].
pub(super) fn token_state() -> Arc<AppState> {
    let state = test_state();
    std::fs::write(token_path(&state), format!("{}\n", token_a())).unwrap();
    state
}

/// `method uri` from `peer`, signed in as the test user, as a browser or not; POSTs have an
/// empty form body.
pub(super) fn req(peer: &str, method: &str, uri: &str, html: bool) -> Request<Body> {
    let mut b = Request::builder().method(method).uri(uri);
    if method == "POST" {
        b = b.header(header::CONTENT_TYPE, "application/x-www-form-urlencoded");
    }
    if html {
        b = b.header(header::ACCEPT, "text/html");
    }
    from_peer(b.body(Body::empty()).unwrap(), peer)
}

/// [`req`] with no credential.
pub(super) fn anon(peer: &str, method: &str, uri: &str, html: bool) -> Request<Body> {
    anonymous(req(peer, method, uri, html))
}

/// `POST uri` from `peer` with this urlencoded body and no session.
pub(super) fn form_post(peer: &str, uri: &str, body: String, html: bool) -> Request<Body> {
    let mut b =
        Request::post(uri).header(header::CONTENT_TYPE, "application/x-www-form-urlencoded");
    if html {
        b = b.header(header::ACCEPT, "text/html");
    }
    anonymous(from_peer(b.body(Body::from(body)).unwrap(), peer))
}

/// `POST /login` from `peer` with this urlencoded body.
pub(super) fn login(peer: &str, body: String, html: bool) -> Request<Body> {
    form_post(peer, "/login", body, html)
}

/// The login body for `user` / `password`.
pub(super) fn creds(user: &str, password: &str) -> String {
    format!(
        "username={}&password={}",
        urlencode(user),
        urlencode(password)
    )
}

pub(super) fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

pub(super) fn location(h: &HeaderMap) -> &str {
    h[header::LOCATION].to_str().unwrap()
}

pub(super) fn set_cookies(h: &HeaderMap) -> Vec<String> {
    h.get_all(header::SET_COOKIE)
        .iter()
        .map(|v| v.to_str().unwrap().to_string())
        .collect()
}

/// The value a `Set-Cookie` of `name` sets (not a clearing one).
pub(super) fn cookie_set(h: &HeaderMap, name: &str) -> Option<String> {
    set_cookies(h).into_iter().find_map(|c| {
        let v = c
            .strip_prefix(&format!("{name}="))?
            .split(';')
            .next()?
            .to_string();
        (!v.is_empty()).then_some(v)
    })
}

pub(super) fn with_header(mut r: Request<Body>, name: &str, value: &str) -> Request<Body> {
    r.headers_mut().insert(
        header::HeaderName::from_bytes(name.as_bytes()).unwrap(),
        value.parse().unwrap(),
    );
    r
}

/// Change the test user in `users.json` (through the store, under its lock).
pub(super) fn edit_user(state: &AppState, f: impl FnOnce(&mut User)) {
    Store::open(&root(state))
        .locked(|_, cur| {
            let mut users = cur.unwrap();
            f(&mut users.users[0]);
            Ok((Some(users), ()))
        })
        .unwrap();
    state.auth.users.invalidate();
}

// ---------------------------------------------------------------------------------------------
// Who is signed in
// ---------------------------------------------------------------------------------------------

/// Rewritten from "a remote peer without the token is refused": now nobody without a session or
/// the token gets in, this machine included. A browser goes to the login page (and back for a
/// GET), anything else gets a JSON 401 with `WWW-Authenticate: Bearer`.
#[tokio::test]
async fn anonymous_requests_go_to_login_or_get_401() {
    let state = test_state();
    for peer in [REMOTE, LOCAL] {
        for (method, uri) in [
            ("GET", "/config"),
            ("POST", "/config"),
            ("GET", "/v1/logs"),
            ("POST", "/config/restart"),
            ("GET", "/v1/dataset/image?path=x.jpg"),
        ] {
            let (s, h, b) = call(&state, anon(peer, method, uri, false)).await;
            assert_eq!(s, StatusCode::UNAUTHORIZED, "{method} {uri}: {}", text(&b));
            assert_eq!(h[header::WWW_AUTHENTICATE], "Bearer");
            let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
            assert_eq!(j["success"], false);
            assert_eq!(j["error"], j["message"]);
            assert!(j["message"].as_str().unwrap().contains("/login"), "{j}");
        }
    }
    assert!(!state.restart.is_cancelled());
    let (s, h, _) = call(&state, anon(REMOTE, "GET", "/config?x=1", true)).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert_eq!(location(&h), "/login?next=%2Fconfig%3Fx%3D1");
    assert_eq!(h[header::CACHE_CONTROL], "no-store");
    // A POST cannot be repeated by a redirect, and its path may not take GET at all.
    let (s, h, _) = call(&state, anon(REMOTE, "POST", "/config/restart", true)).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert_eq!(location(&h), "/login");
    // Signed in, the same requests pass.
    let (s, _, _) = call(&state, req(REMOTE, "GET", "/config", true)).await;
    assert_eq!(s, StatusCode::OK);
}

/// No `users.json`: browsers go to `/setup`, others get a 401 naming it; the login page too.
#[tokio::test]
async fn with_no_accounts_everyone_is_sent_to_setup() {
    let state = test_state();
    std::fs::remove_file(Store::open(&root(&state)).path()).unwrap();
    let (s, h, _) = call(&state, req(REMOTE, "GET", "/config", true)).await;
    assert_eq!(s, StatusCode::SEE_OTHER, "the old session is no account");
    assert_eq!(location(&h), "/setup");
    let (s, h, b) = call(&state, anon(LOCAL, "GET", "/v1/train", false)).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert_eq!(h[header::WWW_AUTHENTICATE], "Bearer");
    assert!(text(&b).contains("setup-code"), "{}", text(&b));
    let (s, h, _) = call(&state, anon(REMOTE, "GET", "/login", true)).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert_eq!(location(&h), "/setup");
    let (s, h, _) = call(&state, login(REMOTE, creds("tester", TEST_PASSWORD), true)).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert_eq!(location(&h), "/setup");
    // The API token still works meanwhile.
    std::fs::write(token_path(&state), token_a()).unwrap();
    let r = bearer(req(REMOTE, "GET", "/config", false), &token_a());
    assert_eq!(call(&state, r).await.0, StatusCode::OK);
}

/// A damaged, unreadable or newer `users.json` closes sign-in with 503 and never opens setup.
#[tokio::test]
async fn a_broken_accounts_file_closes_sign_in_and_never_opens_setup() {
    for damage in [
        "{ not json",
        r#"{"format": 99, "users": []}"#,
        r#"{"format": 1, "users": [{"name": "BAD NAME"}]}"#,
    ] {
        let state = test_state();
        let path = Store::open(&root(&state)).path();
        std::fs::write(&path, damage).unwrap();
        for r in [
            req(REMOTE, "GET", "/config", true),
            anon(REMOTE, "GET", "/config", false),
            anon(REMOTE, "GET", "/login", true),
            anon(REMOTE, "GET", "/setup", true),
            login(REMOTE, creds("tester", TEST_PASSWORD), true),
            form_post(
                REMOTE,
                "/setup",
                "code=x&username=a&password=b&password2=b".into(),
                true,
            ),
        ] {
            let what = format!("{} {}", r.method(), r.uri());
            let (s, h, b) = call(&state, r).await;
            assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{damage}: {what}");
            assert!(!h.contains_key(header::LOCATION), "{what}");
            assert!(text(&b).contains("Nobody can sign in"), "{}", text(&b));
            assert!(
                !text(&b).contains(&path.display().to_string()),
                "the path stays in the log"
            );
        }
        assert!(
            crate::accounts::setup::read_code(&root(&state))
                .unwrap()
                .is_none(),
            "no setup code is made"
        );
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            damage,
            "left as it is"
        );
    }
}

/// The seeded session passes; a session past its idle or absolute limit, of a removed account or
/// of an older generation (a password reset) sends the browser to the login page and is cleared.
#[tokio::test]
async fn sessions_pass_until_they_expire_or_their_account_changes() {
    let state = test_state();
    let now = crate::accounts::now();
    let idle = "11".repeat(32);
    let old = "22".repeat(32);
    let bumped = "33".repeat(32);
    state.auth.sessions.insert_known(
        &idle,
        TEST_USER,
        1,
        now - crate::accounts::sessions::IDLE_SECS - 5,
    );
    state.auth.sessions.insert_known(
        &old,
        TEST_USER,
        1,
        now - crate::accounts::sessions::ABSOLUTE_SECS - 5,
    );
    state.auth.sessions.insert_known(&bumped, TEST_USER, 1, now);
    assert_eq!(
        call(&state, req(REMOTE, "GET", "/config", true)).await.0,
        StatusCode::OK
    );
    for id in [&idle, &old] {
        let (s, h, _) = call(
            &state,
            with_session(req(REMOTE, "GET", "/config", true), id),
        )
        .await;
        assert_eq!(s, StatusCode::SEE_OTHER);
        assert_eq!(location(&h), "/login?next=%2Fconfig");
        assert!(
            set_cookies(&h)
                .iter()
                .any(|c| c.starts_with("__Host-bop_session=;") && c.contains("Max-Age=0")),
            "{:?}",
            set_cookies(&h)
        );
    }
    // A password reset by the CLI bumps the generation: every session of the account ends.
    edit_user(&state, |u| u.generation += 1);
    for id in [&bumped, &TEST_SESSION.to_string()] {
        let (s, _, _) = call(
            &state,
            with_session(req(REMOTE, "GET", "/config", false), id),
        )
        .await;
        assert_eq!(s, StatusCode::UNAUTHORIZED);
    }
    // A removed account's: a fresh state, the user renamed away.
    let state = test_state();
    edit_user(&state, |u| u.name = "someone-else".into());
    let (s, _, _) = call(&state, req(REMOTE, "GET", "/config", false)).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    // Ids of another shape, and planted cookies of similar names, are nobody.
    let state = test_state();
    for cookie in [
        "__Host-bop_session=abc".to_string(),
        format!("bop_session={TEST_SESSION}"),
        format!("__host-bop_session={TEST_SESSION}"),
    ] {
        let mut r = anon(REMOTE, "GET", "/config", false);
        r.headers_mut()
            .insert(header::COOKIE, cookie.parse().unwrap());
        assert_eq!(
            call(&state, r).await.0,
            StatusCode::UNAUTHORIZED,
            "{cookie}"
        );
    }
}

/// `X-Prism-Poll: 1` (a page polling on its own) does not move the idle clock; anything else does.
#[tokio::test]
async fn polls_do_not_extend_the_idle_clock() {
    let state = test_state();
    let now = crate::accounts::now();
    let id = "44".repeat(32);
    let at = now - 1000;
    state.auth.sessions.insert_known(&id, TEST_USER, 1, at);
    let sid = crate::accounts::sessions::SessionId::from_presented(id.as_bytes()).unwrap();
    for uri in ["/v1/train/summary", "/v1/config", "/v1/logs"] {
        let r = with_header(
            with_session(req(REMOTE, "GET", uri, false), &id),
            "x-prism-poll",
            "1",
        );
        let (s, _, b) = call(&state, r).await;
        assert!(s.is_success(), "{uri}: {s} {}", text(&b));
        assert_eq!(
            state.auth.sessions.record(&sid).unwrap().last_active,
            at,
            "{uri}"
        );
    }
    // The full config answer was given to the poll: it is signed in.
    let r = with_header(
        with_session(req(REMOTE, "GET", "/v1/config", false), &id),
        "x-prism-poll",
        "1",
    );
    let (_, _, b) = call(&state, r).await;
    assert!(serde_json::from_slice::<serde_json::Value>(&b).unwrap()["config"].is_object());
    let (s, _, _) = call(
        &state,
        with_session(req(REMOTE, "GET", "/v1/logs", false), &id),
    )
    .await;
    assert!(s.is_success());
    assert!(state.auth.sessions.record(&sid).unwrap().last_active >= now);
}

/// A reload a poll makes carries `__Host-bop_poll`: it does not move the idle clock, and its
/// answer clears the cookie, so the next load counts again.
#[tokio::test]
async fn a_reload_made_by_a_poll_does_not_count_as_activity() {
    let state = test_state();
    let now = crate::accounts::now();
    let id = "55".repeat(32);
    let at = now - 1000;
    state.auth.sessions.insert_known(&id, TEST_USER, 1, at);
    let sid = crate::accounts::sessions::SessionId::from_presented(id.as_bytes()).unwrap();
    let r = with_header(
        anon(REMOTE, "GET", "/", true),
        "cookie",
        &format!("__Host-bop_session={id}; __Host-bop_poll=1"),
    );
    let (s, h, _) = call(&state, r).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(state.auth.sessions.record(&sid).unwrap().last_active, at);
    assert!(
        set_cookies(&h)
            .contains(&"__Host-bop_poll=; Secure; SameSite=Strict; Path=/; Max-Age=0".to_string()),
        "{:?}",
        set_cookies(&h)
    );
    let r = with_session(req(REMOTE, "GET", "/", true), &id);
    let (_, h, _) = call(&state, r).await;
    assert!(
        set_cookies(&h)
            .iter()
            .all(|c| !c.starts_with("__Host-bop_poll"))
    );
    assert!(state.auth.sessions.record(&sid).unwrap().last_active >= now);
}

#[test]
fn next_is_a_local_path_or_nothing() {
    for ok in [
        "/",
        "/config",
        "/train/review?a=1&b=/x",
        "/config#x",
        "/a//b",
        "/a?u=http://x",
    ] {
        assert_eq!(safe_next(ok), Some(ok), "{ok}");
    }
    for bad in [
        "",
        "//evil",
        "//evil.test/x",
        "/\\evil",
        "\\\\evil",
        "\\/evil",
        "http://evil",
        "https://evil/x",
        "HTTP://evil",
        "javascript:alert(1)",
        "evil",
        "config",
        " /config",
        "/\t/evil",
        "/\n/evil",
        "/\r/evil",
        "/ /evil",
        "/a\\b",
        "/caf\u{e9}",
    ] {
        assert_eq!(safe_next(bad), None, "{bad:?}");
    }
    assert_eq!(safe_next(&format!("/{}", "a".repeat(5000))), None);
}

/// A refused browser's way back: a GET is its own; another method's is the page that sent it
/// (its `Referer`), only when that page is on this host and its path is a safe `next`.
#[test]
fn the_way_back_of_a_refused_post_is_its_page_on_this_host() {
    let post = Method::POST;
    let uri: Uri = "/v1/accounts/add".parse().unwrap();
    let headers = |pairs: &[(header::HeaderName, &str)]| {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(k.clone(), v.parse().unwrap());
        }
        h
    };
    let host = |referer: &str| {
        headers(&[
            (header::HOST, "192.168.1.5:32169"),
            (header::REFERER, referer),
        ])
    };
    // The same host (any case), its path and query kept, a fragment never sent but dropped.
    for (referer, want) in [
        (
            "https://192.168.1.5:32169/config?x=1",
            "/login?next=%2Fconfig%3Fx%3D1",
        ),
        (
            "https://192.168.1.5:32169/train/review",
            "/login?next=%2Ftrain%2Freview",
        ),
        ("https://192.168.1.5:32169", "/login?next=%2F"),
        ("https://192.168.1.5:32169?a=b", "/login?next=%2F%3Fa%3Db"),
        (
            "https://192.168.1.5:32169/config#x",
            "/login?next=%2Fconfig",
        ),
    ] {
        assert_eq!(login_url(&post, &uri, &host(referer)), want, "{referer}");
    }
    let named = headers(&[
        (header::HOST, "NAS.local:32169"),
        (header::REFERER, "https://nas.LOCAL:32169/train/jobs"),
    ]);
    assert_eq!(
        login_url(&post, &uri, &named),
        "/login?next=%2Ftrain%2Fjobs"
    );
    // The default port is the same authority.
    let default_port = headers(&[
        (header::HOST, "prism.example"),
        (header::REFERER, "https://prism.example:443/config"),
    ]);
    assert_eq!(
        login_url(&post, &uri, &default_port),
        "/login?next=%2Fconfig"
    );
    // Another host, another port, not http(s), or an unsafe path: no way back.
    for referer in [
        "https://evil.test/config",
        "https://192.168.1.5:9999/config",
        "https://192.168.1.50:32169/config",
        "https://192.168.1.5.evil.test:32169/config",
        "ftp://192.168.1.5:32169/config",
        "/config",
        "null",
        "https://192.168.1.5:32169//evil.test/x",
        "https://192.168.1.5:32169/\\evil.test",
        "https://192.168.1.5:32169/caf\u{e9}",
    ] {
        let h = HeaderMap::from_iter(
            [(header::HOST, HeaderValue::from_static("192.168.1.5:32169"))]
                .into_iter()
                .chain(
                    HeaderValue::from_str(referer)
                        .ok()
                        .map(|v| (header::REFERER, v)),
                ),
        );
        assert_eq!(login_url(&post, &uri, &h), "/login", "{referer}");
    }
    // No Referer, or no Host to compare it with.
    assert_eq!(
        login_url(
            &post,
            &uri,
            &headers(&[(header::HOST, "192.168.1.5:32169")])
        ),
        "/login"
    );
    assert_eq!(
        login_url(
            &post,
            &uri,
            &headers(&[(header::REFERER, "https://192.168.1.5:32169/config")])
        ),
        "/login"
    );
    // A GET keeps its own path and query, whatever the Referer says.
    let get: Uri = "/config?x=1".parse().unwrap();
    assert_eq!(
        login_url(&Method::GET, &get, &host("https://192.168.1.5:32169/stats")),
        "/login?next=%2Fconfig%3Fx%3D1"
    );
    assert_eq!(
        login_url(&Method::GET, &get, &HeaderMap::new()),
        "/login?next=%2Fconfig%3Fx%3D1"
    );
}

/// Through the router: a refused browser POST from a page of this server goes to the login page
/// with that page as the way back.
#[tokio::test]
async fn a_refused_browser_post_keeps_its_page_as_the_way_back() {
    let state = test_state();
    let page = format!("https://{TEST_HOST}/config?tab=1");
    let r = with_header(
        with_header(
            anon(REMOTE, "POST", "/config/restart", true),
            "origin",
            &format!("https://{TEST_HOST}"),
        ),
        "referer",
        &page,
    );
    let (s, h, _) = call(&state, r).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert_eq!(location(&h), "/login?next=%2Fconfig%3Ftab%3D1");
    assert!(!state.restart.is_cancelled());
}

// ---------------------------------------------------------------------------------------------
// The API token
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn the_api_token_opens_the_admin_routes_over_https() {
    let state = token_state();
    for (method, uri) in [
        ("GET", "/config"),
        ("GET", "/v1/logs"),
        ("GET", "/prometheus"),
        ("POST", "/v1/benchmark/cancel"),
    ] {
        let (s, _, b) = call(&state, bearer(req(REMOTE, method, uri, false), &token_a())).await;
        assert!(
            ![401, 403, 429].contains(&s.as_u16()),
            "{method} {uri}: {}",
            text(&b)
        );
    }
    // The scheme is case-insensitive (RFC 9110).
    let mut r = anon(REMOTE, "GET", "/config", false);
    r.headers_mut().insert(
        header::AUTHORIZATION,
        format!("bearer {}", token_a()).parse().unwrap(),
    );
    assert_eq!(call(&state, r).await.0, StatusCode::OK);
    // Valid traffic never fills the failure list, however much of it there is.
    for _ in 0..(MAX_FAILURES * 3) {
        let r = bearer(req(REMOTE, "GET", "/v1/logs", false), &token_a());
        assert_eq!(call(&state, r).await.0, StatusCode::OK);
    }
    // A wrong token is refused, never repeated; other schemes and non-text are no token.
    let (s, h, b) = call(
        &state,
        bearer(req(REMOTE, "GET", "/config", false), &token_b()),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert!(!text(&b).contains(&token_b()) && !text(&b).contains(&token_a()));
    assert!(!format!("{h:?}").contains(&token_a()));
    let mut r = anon(REMOTE, "GET", "/config", false);
    r.headers_mut().insert(
        header::AUTHORIZATION,
        format!("Basic {}", token_a()).parse().unwrap(),
    );
    assert_eq!(call(&state, r).await.0, StatusCode::UNAUTHORIZED);
    let mut r = anon(REMOTE, "GET", "/config", false);
    r.headers_mut().insert(
        header::AUTHORIZATION,
        header::HeaderValue::from_bytes(b"Bearer \xff\xfe").unwrap(),
    );
    assert_eq!(call(&state, r).await.0, StatusCode::UNAUTHORIZED);
}

/// Six wrong tokens: the sixth is 429 without being compared, and a minute later (aged by the
/// test) the right one works again. The token's bucket is its own: a person's password sign-in
/// from the same address is not blocked by it.
#[tokio::test]
async fn wrong_tokens_count_in_their_own_bucket() {
    let state = token_state();
    for i in 0..MAX_FAILURES {
        let r = bearer(req(REMOTE, "GET", "/config", false), &token_b());
        assert_eq!(
            call(&state, r).await.0,
            StatusCode::UNAUTHORIZED,
            "failure {i}"
        );
    }
    let (s, h, b) = call(
        &state,
        bearer(req(REMOTE, "GET", "/config", false), &token_b()),
    )
    .await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);
    let wait: u64 = h[header::RETRY_AFTER].to_str().unwrap().parse().unwrap();
    assert!((1..=60).contains(&wait), "{wait}");
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(j["error"], j["message"]);
    let r = bearer(req(REMOTE, "GET", "/config", false), &token_a());
    assert_eq!(call(&state, r).await.0, StatusCode::TOO_MANY_REQUESTS);
    // The session and a password sign-in from the same address are not affected.
    assert_eq!(
        call(&state, req(REMOTE, "GET", "/config", false)).await.0,
        StatusCode::OK
    );
    let (s, h, _) = call(&state, login(REMOTE, creds(TEST_USER, TEST_PASSWORD), true)).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert!(cookie_set(&h, crate::accounts::cookies::SESSION).is_some());
    // Another peer is not affected.
    let r = bearer(req("10.0.0.6:50000", "GET", "/config", false), &token_a());
    assert_eq!(call(&state, r).await.0, StatusCode::OK);
    state.admin_failures.lock().unwrap().age(WINDOW);
    let r = bearer(req(REMOTE, "GET", "/config", false), &token_a());
    assert_eq!(call(&state, r).await.0, StatusCode::OK);
}

/// Wrong tokens from 40 addresses of one IPv6 /64 never block a correct scraper at another
/// address of it: the token's bucket has no /64 tier.
#[tokio::test]
async fn wrong_tokens_from_a_64_never_block_another_address_of_it() {
    let state = token_state();
    for i in 0..40 {
        // The test LAN's IPv6 subnet is fd00::/64.
        let peer = format!("[fd00::{:x}:1]:50000", i + 0x100);
        let r = bearer(req(&peer, "GET", "/config", false), &token_b());
        assert_eq!(call(&state, r).await.0, StatusCode::UNAUTHORIZED, "{peer}");
    }
    let r = bearer(
        req("[fd00::beef:9]:50000", "GET", "/config", false),
        &token_a(),
    );
    assert_eq!(call(&state, r).await.0, StatusCode::OK);
}

fn token_c() -> String {
    "ef".repeat(32)
}

/// [`token_state`] with the metrics token file holding [`token_c`].
fn metrics_state() -> Arc<AppState> {
    let state = token_state();
    std::fs::write(
        crate::admin_token::metrics_path_in(state.auth.data_root()),
        format!("{}\n", token_c()),
    )
    .unwrap();
    state
}

/// The metrics token opens `GET`/`HEAD /prometheus` (its query too) and nothing else: no other
/// route, no other method, and no other spelling of the path, which axum routes elsewhere (the
/// 404 fallback) whatever the token. The API token still opens `/prometheus`.
#[tokio::test]
async fn the_metrics_token_opens_prometheus_only() {
    let state = metrics_state();
    for (method, uri) in [
        ("GET", "/prometheus"),
        ("HEAD", "/prometheus"),
        ("GET", "/prometheus?x"),
        ("GET", "/prometheus?x=1&y=/v1/config"),
    ] {
        let (s, h, b) = call(&state, bearer(req(REMOTE, method, uri, false), &token_c())).await;
        assert_eq!(s, StatusCode::OK, "{method} {uri}: {}", text(&b));
        assert!(
            h[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .starts_with("text/plain"),
            "{method} {uri}"
        );
        if method == "GET" {
            assert!(text(&b).contains("blue_onyx_prism_"), "{uri}");
        }
    }
    let (s, _, _) = call(
        &state,
        bearer(req(REMOTE, "GET", "/prometheus", false), &token_a()),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "the API token too");
    // Other routes: refused like a wrong token.
    for (method, uri) in [
        ("GET", "/config"),
        ("GET", "/v1/stats"),
        ("GET", "/v1/devices"),
        ("GET", "/v1/logs"),
        ("GET", "/"),
        ("POST", "/v1/benchmark/cancel"),
        ("POST", "/v1/admin-token/rotate"),
    ] {
        let peer = "10.0.9.1:1";
        let (s, h, b) = call(&state, bearer(req(peer, method, uri, false), &token_c())).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{method} {uri}: {}", text(&b));
        assert!(h.contains_key(header::WWW_AUTHENTICATE), "{method} {uri}");
        assert!(
            text(&b).contains("That API token is wrong"),
            "{method} {uri}"
        );
        state.admin_failures.lock().unwrap().age(WINDOW);
    }
    // Another method on the metrics path is no metrics read either.
    for method in ["POST", "PUT", "DELETE"] {
        let (s, _, b) = call(
            &state,
            bearer(req("10.0.9.2:1", method, "/prometheus", false), &token_c()),
        )
        .await;
        assert!(!s.is_success(), "{method}: {s}");
        assert!(!text(&b).contains("blue_onyx_prism_"), "{method}");
        state.admin_failures.lock().unwrap().age(WINDOW);
    }
    // Other spellings of the path: never the metrics, never another admin route; the API token
    // shows they are routed nowhere (the same 404 with either token). These pass by routing
    // alone; the admin routes above (`/config`, `/v1/stats`, ...) are the scope's coverage.
    for uri in [
        "/prometheus/",
        "//prometheus",
        "/Prometheus",
        "/PROMETHEUS",
        "/prometheus/../v1/config",
        "/prometheus/..%2Fconfig",
        "/prometheus%2F..%2Fconfig",
        "/%70rometheus",
        "/prometheus;x",
        "/prometheus/x",
        "/x/../prometheus",
    ] {
        let mut statuses = Vec::new();
        for token in [token_c(), token_a()] {
            let (s, _, b) =
                call(&state, bearer(req("10.0.9.3:1", "GET", uri, false), &token)).await;
            assert!(!text(&b).contains("blue_onyx_prism_"), "{uri}");
            assert!(!text(&b).contains("\"config\""), "{uri}");
            statuses.push(s);
        }
        assert_eq!(statuses, [StatusCode::NOT_FOUND; 2], "{uri}");
    }
}

/// `GET /v1/config` signs in by itself (an open route): the metrics token gets the minimal
/// answer there, never the full config the API token gets.
#[tokio::test]
async fn the_metrics_token_never_gets_the_full_config() {
    let state = metrics_state();
    let full =
        |b: &[u8]| serde_json::from_slice::<serde_json::Value>(b).unwrap()["config"].is_object();
    let (s, _, b) = call(
        &state,
        bearer(req(REMOTE, "GET", "/v1/config", false), &token_a()),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(full(&b), "the API token");
    let (s, _, b) = call(
        &state,
        bearer(req(REMOTE, "GET", "/v1/config", false), &token_c()),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(!full(&b), "the metrics token: {}", text(&b));
}

/// A metrics token sent anywhere but `/prometheus` counts as a wrong token in the API token's
/// bucket: five, then 429 for the right API token too. Its answer is the wrong token's, word for
/// word.
#[tokio::test]
async fn the_metrics_token_elsewhere_counts_as_a_wrong_token() {
    let state = metrics_state();
    let wrong = call(
        &state,
        bearer(req(REMOTE, "GET", "/config", false), &token_b()),
    )
    .await;
    state.admin_failures.lock().unwrap().age(WINDOW);
    let metrics = call(
        &state,
        bearer(req(REMOTE, "GET", "/config", false), &token_c()),
    )
    .await;
    assert_eq!(metrics.0, wrong.0);
    assert_eq!(metrics.2, wrong.2);
    for _ in 1..MAX_FAILURES {
        let r = bearer(req(REMOTE, "GET", "/v1/stats", false), &token_c());
        assert_eq!(call(&state, r).await.0, StatusCode::UNAUTHORIZED);
    }
    let r = bearer(req(REMOTE, "GET", "/config", false), &token_a());
    assert_eq!(call(&state, r).await.0, StatusCode::TOO_MANY_REQUESTS);
    let r = bearer(req(REMOTE, "GET", "/prometheus", false), &token_c());
    assert_eq!(call(&state, r).await.0, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        state
            .login
            .failures
            .lock()
            .unwrap()
            .count(REMOTE.parse::<SocketAddr>().unwrap().ip()),
        0,
        "the password bucket is another"
    );
}

/// Either token file unusable leaves the other working: no metrics token is just none, and a
/// broken API token file still lets the metrics token read the metrics (and nothing else).
#[tokio::test]
async fn either_token_file_failing_leaves_the_other_working() {
    let state = token_state();
    let r = bearer(req(REMOTE, "GET", "/prometheus", false), &token_a());
    assert_eq!(call(&state, r).await.0, StatusCode::OK, "no metrics token");
    let r = bearer(req(REMOTE, "GET", "/prometheus", false), &token_c());
    assert_eq!(call(&state, r).await.0, StatusCode::UNAUTHORIZED);
    let state = metrics_state();
    std::fs::write(token_path(&state), "damaged").unwrap();
    let r = bearer(req(REMOTE, "GET", "/prometheus", false), &token_c());
    assert_eq!(call(&state, r).await.0, StatusCode::OK);
    let (s, _, b) = call(
        &state,
        bearer(req(REMOTE, "GET", "/config", false), &token_c()),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert!(
        text(&b).contains("cannot read its API token"),
        "{}",
        text(&b)
    );
    let state = metrics_state();
    std::fs::write(
        crate::admin_token::metrics_path_in(state.auth.data_root()),
        "damaged",
    )
    .unwrap();
    let r = bearer(req(REMOTE, "GET", "/prometheus", false), &token_a());
    assert_eq!(call(&state, r).await.0, StatusCode::OK);
}

#[tokio::test]
async fn rotating_invalidates_the_old_token_at_once() {
    let state = token_state();
    let r = bearer(req(REMOTE, "GET", "/config", false), &token_a());
    assert_eq!(call(&state, r).await.0, StatusCode::OK);
    // As `admin-token --rotate` from another process does: only the file changes.
    crate::admin_token::rotate(&token_path(&state)).unwrap();
    let r = bearer(req(REMOTE, "GET", "/config", false), &token_a());
    assert_eq!(call(&state, r).await.0, StatusCode::UNAUTHORIZED);
    let new = std::fs::read_to_string(token_path(&state)).unwrap();
    let r = bearer(req(REMOTE, "GET", "/config", false), new.trim());
    assert_eq!(call(&state, r).await.0, StatusCode::OK);
}

/// The token file missing, empty, malformed or unreadable: nobody passes with a token, the
/// answer names no path, and accounts still sign in.
#[tokio::test]
async fn a_missing_or_unreadable_token_file_fails_closed() {
    type Damage = fn(&PathBuf);
    let cases: [(&str, Damage); 5] = [
        ("missing", |p| std::fs::remove_file(p).unwrap()),
        ("empty", |p| std::fs::write(p, "").unwrap()),
        ("blank", |p| std::fs::write(p, " \n").unwrap()),
        ("short", |p| std::fs::write(p, "ab").unwrap()),
        ("a folder", |p| {
            std::fs::remove_file(p).unwrap();
            std::fs::create_dir(p).unwrap();
        }),
    ];
    for (name, damage) in cases {
        let state = token_state();
        let path = token_path(&state);
        damage(&path);
        for attempt in [token_a(), "ab".to_string()] {
            let (s, _, b) = call(
                &state,
                bearer(req(REMOTE, "GET", "/config", false), &attempt),
            )
            .await;
            assert_eq!(s, StatusCode::UNAUTHORIZED, "{name} with {attempt:?}");
            assert!(
                !text(&b).contains(&path.display().to_string()),
                "{}",
                text(&b)
            );
            let (_, _, b) = call(
                &state,
                bearer(req(REMOTE, "GET", "/v1/config", false), &attempt),
            )
            .await;
            assert!(!has_config(&b), "{name}");
        }
        // Nothing at all after `Bearer` is no empty token an empty file could match.
        let mut r = anon(REMOTE, "GET", "/config", false);
        r.headers_mut()
            .insert(header::AUTHORIZATION, "Bearer ".parse().unwrap());
        assert_eq!(call(&state, r).await.0, StatusCode::UNAUTHORIZED, "{name}");
        if !path.is_dir() {
            std::fs::write(&path, token_a()).unwrap();
            let r = bearer(req(REMOTE, "GET", "/config", false), &token_a());
            assert_eq!(call(&state, r).await.0, StatusCode::OK, "{name}");
        }
        assert_eq!(
            call(&state, req(REMOTE, "GET", "/config", false)).await.0,
            StatusCode::OK
        );
    }
}

fn has_config(b: &[u8]) -> bool {
    let j: serde_json::Value = serde_json::from_slice(b).unwrap();
    j.get("config").is_some() || j.get("path").is_some()
}

/// Rewritten from "the full config payload needs the token": it needs a sign-in now (a session
/// or the token); a wrong token gets the minimal answer and counts.
#[tokio::test]
async fn the_full_config_payload_needs_a_sign_in() {
    let state = token_state();
    for peer in [REMOTE, LOCAL] {
        let (s, _, b) = call(&state, anon(peer, "GET", "/v1/config", false)).await;
        assert_eq!(s, StatusCode::OK);
        assert!(!has_config(&b), "{peer}: {}", text(&b));
    }
    let (_, _, b) = call(&state, req(REMOTE, "GET", "/v1/config", false)).await;
    assert!(has_config(&b));
    let (_, _, b) = call(
        &state,
        bearer(req(REMOTE, "GET", "/v1/config", false), &token_a()),
    )
    .await;
    assert!(has_config(&b));
    for _ in 0..MAX_FAILURES {
        let (s, _, b) = call(
            &state,
            bearer(req(REMOTE, "GET", "/v1/config", false), &token_b()),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        assert!(!has_config(&b));
    }
    // Limited: still the minimal answer, and the right token no longer tells them apart.
    let (s, _, b) = call(
        &state,
        bearer(req(REMOTE, "GET", "/v1/config", false), &token_a()),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(!has_config(&b));
    // Neither credential lifts the `Host` check.
    state.admin_failures.lock().unwrap().age(WINDOW);
    let r = with_header(
        bearer(req(REMOTE, "GET", "/v1/config", false), &token_a()),
        "host",
        "rebind.attacker.test",
    );
    assert!(!has_config(&call(&state, r).await.2));
    let r = with_header(
        req(REMOTE, "GET", "/v1/config", false),
        "host",
        "rebind.attacker.test",
    );
    assert!(!has_config(&call(&state, r).await.2));
}

/// Open routes never look at a credential: no login needed, a wrong token is not counted.
#[tokio::test]
async fn open_routes_never_need_a_sign_in() {
    let state = token_state();
    for uri in [
        "/v1/status",
        "/v1/status/updateavailable",
        "/static/style.css",
        "/favicon.ico",
        "/apple-touch-icon.png",
        "/apple-touch-icon-precomposed.png",
        "/static/manifest.webmanifest",
        "/static/icon-192.png",
        "/v1/vision/custom/list",
    ] {
        let (s, _, _) = call(&state, anon(REMOTE, "GET", uri, false)).await;
        assert!(
            s != StatusCode::UNAUTHORIZED && s != StatusCode::FORBIDDEN,
            "{uri}: {s}"
        );
        for _ in 0..MAX_FAILURES {
            let r = bearer(req(REMOTE, "GET", uri, false), &token_b());
            assert!(call(&state, r).await.0 != StatusCode::TOO_MANY_REQUESTS);
        }
    }
    let r = bearer(req(REMOTE, "GET", "/config", false), &token_a());
    assert_eq!(call(&state, r).await.0, StatusCode::OK);
}

// ---------------------------------------------------------------------------------------------
// The API token's card and the page markers
// ---------------------------------------------------------------------------------------------

/// The API token card: the file and the command for everyone signed in, never the token; the
/// Rotate button for a browser on the server only; the header names the account and signs out.
#[tokio::test]
async fn the_config_page_shows_the_api_token_card_and_the_signed_in_user() {
    let state = token_state();
    let path = token_path(&state).display().to_string();
    for (peer, rotate) in [(LOCAL, true), (REMOTE, false)] {
        let (s, _, b) = call(&state, req(peer, "GET", "/config", true)).await;
        assert_eq!(s, StatusCode::OK);
        let html = text(&b);
        assert!(html.contains("API token"), "{peer}");
        assert!(html.contains(&path), "{peer}: the file's path");
        assert_eq!(
            html.contains("action=\"/v1/admin-token/rotate#admin-token\""),
            rotate,
            "{peer}"
        );
        assert!(!html.contains(&token_a()));
        assert!(!html.contains("allow_remote_admin"), "the checkbox is gone");
        assert!(html.contains("action=\"/logout\""), "Sign out");
        assert!(
            html.contains(&format!("<span class=\"signed-in\">{TEST_USER}</span>")),
            "the name"
        );
    }
    // Over the token, no account name is shown.
    let (_, _, b) = call(
        &state,
        bearer(req(REMOTE, "GET", "/config", true), &token_a()),
    )
    .await;
    assert!(text(&b).contains("<span class=\"signed-in\"><!--bop:user--></span>"));
}

/// The `data-tz` value of a page: what [`crate::clock::browser_name`] gives, so no exact value
/// (the process-wide zone is shared by every test thread), only that it is filled and safe.
fn page_zone(html: &str) -> String {
    let at = html.find("data-tz=\"").expect("base.html has data-tz") + "data-tz=\"".len();
    let end = html[at..].find('"').unwrap();
    html[at..at + end].to_string()
}

fn assert_zone_filled(html: &str, what: &str) {
    assert!(!html.contains(TZ_MARKER), "{what}: the marker is left");
    let zone = page_zone(html);
    assert!(!zone.is_empty(), "{what}");
    assert!(
        zone.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '/' | '+' | ':' | '-')),
        "{what}: {zone}"
    );
}

/// The markers are filled with filtered values: the name only when given, the zone always (by ""
/// when nothing safe is left); a page without markers is not rewritten.
#[test]
fn fill_markers_fills_and_filters() {
    let page = format!("<html data-tz=\"{TZ_MARKER}\"><span>{USER_MARKER}</span>");
    assert_eq!(
        fill_markers(&page, Some("tester"), "America/Los_Angeles").unwrap(),
        "<html data-tz=\"America/Los_Angeles\"><span>tester</span>"
    );
    assert_eq!(
        fill_markers(&page, None, "+08:00").unwrap(),
        format!("<html data-tz=\"+08:00\"><span>{USER_MARKER}</span>")
    );
    assert_eq!(
        fill_markers(&page, Some("a<b>\"c"), "Etc/GMT+5\"><script>").unwrap(),
        "<html data-tz=\"Etc/GMT+5script\"><span>abc</span>"
    );
    assert_eq!(
        fill_markers(&page, None, "\"<>").unwrap(),
        format!("<html data-tz=\"\"><span>{USER_MARKER}</span>")
    );
    // Only a user marker: filled; none at all: nothing to do.
    assert_eq!(
        fill_markers(USER_MARKER, Some("tester"), "UTC").as_deref(),
        Some("tester")
    );
    assert_eq!(fill_markers("<p>hi</p>", Some("tester"), "UTC"), None);
    assert_eq!(fill_markers(USER_MARKER, None, "UTC"), None);
}

/// Every page built on `base.html` carries the zone: signed in, over the API token, and without
/// a session (sign-in, setup, the 404 page).
#[tokio::test]
async fn every_page_carries_the_time_zone() {
    let state = token_state();
    let (s, _, b) = call(&state, req(LOCAL, "GET", "/config", true)).await;
    assert_eq!(s, StatusCode::OK);
    assert_zone_filled(&text(&b), "signed in");
    let r = bearer(req(REMOTE, "GET", "/config", true), &token_a());
    let (s, _, b) = call(&state, r).await;
    assert_eq!(s, StatusCode::OK);
    assert_zone_filled(&text(&b), "API token");
    let (s, _, b) = call(&state, anon(REMOTE, "GET", "/login", true)).await;
    assert_eq!(s, StatusCode::OK);
    assert_zone_filled(&text(&b), "login");
    let (s, _, b) = call(&state, req(LOCAL, "GET", "/no-such-page", true)).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    let html = text(&b);
    if html.contains("data-tz") {
        assert_zone_filled(&html, "404");
    }
    std::fs::remove_file(Store::open(&root(&state)).path()).unwrap();
    let (s, _, b) = call(&state, anon(LOCAL, "GET", "/setup", true)).await;
    assert_eq!(s, StatusCode::OK);
    assert_zone_filled(&text(&b), "setup");
}

// ---------------------------------------------------------------------------------------------
// Peers
// ---------------------------------------------------------------------------------------------

/// A request with no peer address is refused by the network rule before any credential is
/// looked at, also with the right token.
#[tokio::test]
async fn a_request_without_a_peer_address_is_refused() {
    let state = token_state();
    for with_token in [false, true] {
        let mut r = Request::get("/config")
            .header(header::HOST, TEST_HOST)
            .body(Body::empty())
            .unwrap();
        if with_token {
            r.headers_mut().insert(
                header::AUTHORIZATION,
                format!("Bearer {}", token_a()).parse().unwrap(),
            );
        }
        let resp = router(state.clone()).oneshot(r).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(text(&b).contains("allowed_networks"), "{}", text(&b));
    }
}

/// Rewritten from the proxy tests: a forwarding header never signs anyone in or makes them this
/// machine; a proxied client signs in like any other.
#[tokio::test]
async fn forwarding_headers_never_stand_in_for_a_sign_in() {
    let state = token_state();
    for (name, value) in [
        ("x-forwarded-for", "127.0.0.1"),
        ("X-Forwarded-For", "192.168.1.9, 10.1.2.3"),
        ("forwarded", "for=192.168.1.9"),
        ("x-real-ip", "127.0.0.1"),
    ] {
        for peer in [LOCAL, REMOTE] {
            let r = with_header(anon(peer, "GET", "/config", false), name, value);
            assert_eq!(
                call(&state, r).await.0,
                StatusCode::UNAUTHORIZED,
                "{peer} {name}"
            );
            let r = with_header(anon(peer, "GET", "/config", true), name, value);
            assert_eq!(
                call(&state, r).await.0,
                StatusCode::SEE_OTHER,
                "{peer} {name}"
            );
            let r = with_header(req(peer, "GET", "/config", false), name, value);
            assert_eq!(call(&state, r).await.0, StatusCode::OK, "{peer} {name}");
            let r = with_header(req(peer, "GET", "/login", true), name, value);
            assert_eq!(
                call(&state, r).await.0,
                StatusCode::SEE_OTHER,
                "signed in already"
            );
        }
        // Wrong tokens count under the proxy's address: that is all there is to go by.
        let state = token_state();
        for _ in 0..MAX_FAILURES {
            let r = with_header(
                bearer(req(LOCAL, "GET", "/config", false), &token_b()),
                name,
                value,
            );
            assert_eq!(call(&state, r).await.0, StatusCode::UNAUTHORIZED);
        }
        let r = with_header(
            bearer(req(LOCAL, "GET", "/config", false), &token_a()),
            name,
            value,
        );
        assert_eq!(call(&state, r).await.0, StatusCode::TOO_MANY_REQUESTS);
    }
}
