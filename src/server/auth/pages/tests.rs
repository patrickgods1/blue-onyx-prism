//! Tests of the sign-in pages ([`super`]) at the router: `/login`, `/logout`, `/setup` and the API
//! token's rotation, with the limits (per address, per account, the hashing permits) they apply.

use super::*;
use crate::accounts::Store;
use crate::server::auth::limits::{Logins, MAX_FAILURES, WINDOW};
use crate::server::auth::tests::{
    anon, cookie_set, creds, edit_user, form_post, location, login, req, root, set_cookies, text,
    token_a, token_path, token_state, with_header,
};
use crate::server::test_util::*;
use rustls::pki_types::pem::PemObject;
use std::time::Duration;

/// Wait (10 s at most) until every sign-in result of `state` is written (`record_later`).
async fn recorded(state: &AppState) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while state.auth.attempts.total() > 0 {
        assert!(Instant::now() < deadline, "sign-in results not written");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// The recorded failures of the test user.
fn failures(state: &AppState) -> u32 {
    Store::open(&root(state)).load().unwrap().unwrap().users[0].failures
}

/// The hashes run so far for `state`.
fn hashed(state: &AppState) -> u64 {
    state
        .login
        .hashed
        .load(std::sync::atomic::Ordering::Relaxed)
}

// ---------------------------------------------------------------------------------------------
// /login and /logout
// ---------------------------------------------------------------------------------------------

/// A page for nobody signed in shows no nav links, JSON links or restart indicator: every one
/// leads back to `/login` (and a Home Screen app has no address bar to leave a JSON page by). The
/// brand still goes home, and the head still names the manifest and the touch icon.
fn assert_leads_nowhere_signed_in(html: &str) {
    for absent in [
        "<nav",
        "href=\"/stats\"",
        "href=\"/config",
        "class=\"endpoints\"",
        "href=\"/v1/",
        "href=\"/prometheus\"",
        "id=\"pending-restart\"",
    ] {
        assert!(!html.contains(absent), "{absent}: {html}");
    }
    assert!(html.contains("<a class=\"brand\" href=\"/\">"), "{html}");
    assert!(html.contains("rel=\"manifest\""), "{html}");
    assert!(html.contains("rel=\"apple-touch-icon\""), "{html}");
}

#[tokio::test]
async fn the_login_page_is_a_plain_form_with_no_inline_code() {
    let state = test_state();
    let (s, h, b) = call(
        &state,
        anon(REMOTE, "GET", "/login?next=%2Fconfig%3Fa%3D%22x", true),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(
        h[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("text/html")
    );
    assert!(h.contains_key("content-security-policy"));
    assert_eq!(h[header::CACHE_CONTROL], "no-store");
    let html = text(&b);
    for want in [
        "action=\"/login\"",
        "name=\"username\"",
        "autocomplete=\"username\"",
        "type=\"password\"",
        "autocomplete=\"current-password\"",
    ] {
        assert!(html.contains(want), "{want}: {html}");
    }
    assert!(
        !html.contains(" style=") && !html.contains("<script>"),
        "CSP: {html}"
    );
    assert!(!html.contains("onpaste"), "paste allowed");
    assert!(
        html.contains("&#34;x") || html.contains("&quot;x"),
        "escaped: {html}"
    );
    assert!(
        !html.contains("action=\"/logout\""),
        "no sign-out form for nobody"
    );
    assert_leads_nowhere_signed_in(&html);
    // A browser that is signed in already goes on.
    let (s, h, _) = call(&state, req(REMOTE, "GET", "/login?next=/config", true)).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert_eq!(location(&h), "/config");
}

/// A good password: a new session id every time (never the one the browser sent, which ends),
/// both cookies with their exact attributes, and the way back.
#[tokio::test]
async fn signing_in_sets_both_cookies_and_a_new_session_every_time() {
    let state = test_state();
    let mut seen = std::collections::HashSet::new();
    for i in 0..3 {
        let body = format!(
            "{}&next=%2Ftrain%2Freview%3Fa%3D1",
            creds("TESTER", TEST_PASSWORD)
        );
        let mut r = login(REMOTE, body, true);
        if i > 0 {
            // A session cookie the browser already has (planted or old) is never reused.
            r.headers_mut().insert(
                header::COOKIE,
                format!("__Host-bop_session={TEST_SESSION}")
                    .parse()
                    .unwrap(),
            );
        }
        let (s, h, _) = call(&state, r).await;
        assert_eq!(s, StatusCode::SEE_OTHER);
        assert_eq!(location(&h), "/train/review?a=1");
        let cookies = set_cookies(&h);
        let session = cookie_set(&h, "__Host-bop_session").unwrap();
        let device = cookie_set(&h, "__Host-bop_device").unwrap();
        assert!(cookies.contains(&format!(
            "__Host-bop_session={session}; Secure; HttpOnly; SameSite=Strict; Path=/; Max-Age=43200"
        )), "{cookies:?}");
        assert!(cookies.contains(&format!(
            "__Host-bop_device={device}; Secure; HttpOnly; SameSite=Strict; Path=/; Max-Age=15552000"
        )), "{cookies:?}");
        assert_ne!(session, TEST_SESSION);
        assert!(seen.insert(session.clone()), "a new id each time");
        // It works.
        let (s, _, _) = call(
            &state,
            with_session(req(REMOTE, "GET", "/config", false), &session),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
    }
    // The pre-set session was ended by the sign-in that came with it.
    let (s, _, _) = call(&state, req(REMOTE, "GET", "/config", false)).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    // A JSON client gets JSON (and the cookies).
    let (s, h, b) = call(
        &state,
        login(REMOTE, creds(TEST_USER, TEST_PASSWORD), false),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&b).unwrap()["success"],
        true
    );
    assert!(cookie_set(&h, "__Host-bop_session").is_some());
    // Without a next: home.
    let (_, h, _) = call(&state, login(REMOTE, creds(TEST_USER, TEST_PASSWORD), true)).await;
    assert_eq!(location(&h), "/");
}

/// A wrong password and an unknown name get the same status and the same words; what was typed
/// is never repeated, a typed name is kept only when it has the shape of one.
#[tokio::test]
async fn wrong_passwords_and_unknown_names_answer_alike() {
    let state = test_state();
    let (s1, h1, b1) = call(
        &state,
        login(REMOTE, creds(TEST_USER, "not the password at all"), true),
    )
    .await;
    let (s2, h2, b2) = call(
        &state,
        login(REMOTE, creds("nobody", "not the password at all"), true),
    )
    .await;
    assert_eq!(s1, StatusCode::UNAUTHORIZED);
    assert_eq!(s1, s2);
    assert!(set_cookies(&h1).iter().all(|c| !c.starts_with("__Host-")));
    assert!(set_cookies(&h2).iter().all(|c| !c.starts_with("__Host-")));
    for (b, typed) in [(&b1, TEST_USER), (&b2, "nobody")] {
        let html = text(b);
        assert!(html.contains("Wrong username or password."), "{html}");
        assert!(!html.contains("not the password at all"));
        assert!(
            html.contains(&format!("value=\"{typed}\"")),
            "the name is kept: {html}"
        );
    }
    let (_, _, b) = call(
        &state,
        login(REMOTE, creds("<b>x</b> y", "pw pw pw pw pw pw"), true),
    )
    .await;
    assert!(
        !text(&b).contains("<b>x</b>") && !text(&b).contains("&lt;b&gt;"),
        "{}",
        text(&b)
    );
    // JSON clients: the same message.
    let (s, _, b) = call(&state, login(REMOTE, creds("nobody", "x"), false)).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(j["message"], "Wrong username or password.");
}

/// 20 wrong sign-ins at once from one address: five are checked (each reserved its slot before
/// hashing), the others answer 429 without hashing; the right password is refused as well.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_wrong_logins_cannot_pass_the_address_limit() {
    // Enough hashing permits that the per-address share (all but one) never answers 503 here,
    // whatever this machine's core count: this test is about the failure limit.
    let mut state = test_state();
    Arc::get_mut(&mut state).unwrap().login = Arc::new(Logins {
        hashing: Box::leak(Box::new(crate::accounts::password::Semaphore::new(
            MAX_FAILURES + 2,
        ))),
        ..Logins::default()
    });
    let attempts = (0..20).map(|i| {
        let state = state.clone();
        async move {
            let r = login(
                REMOTE,
                creds(TEST_USER, &format!("wrong password number {i}")),
                false,
            );
            call(&state, r).await.0
        }
    });
    let statuses = futures_util::future::join_all(attempts).await;
    let wrong = statuses
        .iter()
        .filter(|s| **s == StatusCode::UNAUTHORIZED)
        .count();
    let limited = statuses
        .iter()
        .filter(|s| **s == StatusCode::TOO_MANY_REQUESTS)
        .count();
    assert_eq!(
        (wrong, limited),
        (MAX_FAILURES, 20 - MAX_FAILURES),
        "{statuses:?}"
    );
    assert_eq!(hashed(&state), MAX_FAILURES as u64);
    let (s, h, _) = call(&state, login(REMOTE, creds(TEST_USER, TEST_PASSWORD), true)).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);
    assert!(h.contains_key(header::RETRY_AFTER));
    assert_eq!(hashed(&state), MAX_FAILURES as u64, "not hashed");
    // Another address may; a minute later this one may too.
    let (s, _, _) = call(
        &state,
        login("10.0.0.6:1", creds(TEST_USER, TEST_PASSWORD), true),
    )
    .await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    state.login.failures.lock().unwrap().age(WINDOW);
    let (s, _, _) = call(&state, login(REMOTE, creds(TEST_USER, TEST_PASSWORD), true)).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
}

/// After 10 failures in a row the account waits (429 without hashing, for unknown names too);
/// a browser with the account's device cookie skips that wait, but not the per-address limit;
/// past 100 in a row (an earlier version's `disabled: true` included) it still only waits.
#[tokio::test]
async fn account_lockout_device_cookies_and_waits_only() {
    let state = test_state();
    // A device cookie from a good sign-in first.
    let (_, h, _) = call(
        &state,
        login("10.0.1.1:1", creds(TEST_USER, TEST_PASSWORD), true),
    )
    .await;
    let device = cookie_set(&h, "__Host-bop_device").unwrap();
    let now = crate::accounts::now();
    edit_user(&state, |u| {
        u.failures = crate::accounts::lockout::DELAY_AFTER + 5;
        u.last_failure = Some(now);
    });
    let before = hashed(&state);
    let (s, h, b) = call(
        &state,
        login("10.0.2.1:1", creds(TEST_USER, TEST_PASSWORD), true),
    )
    .await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "{}", text(&b));
    let wait: u64 = h[header::RETRY_AFTER].to_str().unwrap().parse().unwrap();
    // `last_failure` and the handler's clock are whole seconds read at two moments: when the
    // second ticks between them (a loaded machine), the wait left is one less.
    let delay = crate::accounts::lockout::delay(crate::accounts::lockout::DELAY_AFTER + 5);
    assert!(
        (delay.saturating_sub(1)..=delay).contains(&wait),
        "{wait} vs {delay}"
    );
    assert!(text(&b).contains("Too many attempts"));
    assert_eq!(hashed(&state), before, "refused without hashing");
    // The device cookie skips the account's delay.
    let r = with_header(
        login("10.0.3.1:1", creds(TEST_USER, TEST_PASSWORD), true),
        "cookie",
        &format!("__Host-bop_device={device}"),
    );
    let (s, h, _) = call(&state, r).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert_eq!(
        cookie_set(&h, "__Host-bop_device").as_deref(),
        Some(device.as_str()),
        "renewed"
    );
    // The reset is written after the answer (`record_later`): wait for it.
    recorded(&state).await;
    assert_eq!(failures(&state), 0, "a success resets the count");
    // But not the per-address limit.
    for i in 0..MAX_FAILURES {
        let (s, _, _) = call(
            &state,
            login("10.0.4.1:1", creds("nobody", &format!("x{i}")), true),
        )
        .await;
        assert_eq!(s, StatusCode::UNAUTHORIZED);
    }
    let r = with_header(
        login("10.0.4.1:1", creds(TEST_USER, TEST_PASSWORD), true),
        "cookie",
        &format!("__Host-bop_device={device}"),
    );
    assert_eq!(call(&state, r).await.0, StatusCode::TOO_MANY_REQUESTS);
    // A wrong password counts on the account (and on the device's own budget).
    let (s, _, _) = call(
        &state,
        login("10.0.5.1:1", creds(TEST_USER, "nope nope nope"), true),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    recorded(&state).await;
    let u = Store::open(&root(&state)).load().unwrap().unwrap().users[0].clone();
    assert_eq!(u.failures, 1);
    // An account an earlier version disabled at 100 (the key in the file): its wait is over an
    // hour after the last failure, so the right password signs in, without the device cookie
    // too, and the next write drops the key. Within the wait it answers 429, never 401.
    let plant = |last: u64| {
        let path = Store::open(&root(&state)).path();
        let mut v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        v["users"][0]["failures"] = 100.into();
        v["users"][0]["last_failure"] = last.into();
        v["users"][0]["disabled"] = true.into();
        std::fs::write(&path, v.to_string()).unwrap();
        state.auth.users.invalidate();
    };
    plant(now);
    let before = hashed(&state);
    let (s, h, _) = call(
        &state,
        login("10.0.6.1:1", creds(TEST_USER, TEST_PASSWORD), true),
    )
    .await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);
    let wait: u64 = h[header::RETRY_AFTER].to_str().unwrap().parse().unwrap();
    assert!(wait <= crate::accounts::lockout::MAX_DELAY_SECS, "{wait}");
    assert_eq!(hashed(&state), before, "a waiting account is not checked");
    plant(now - 3600);
    let (s, h, b) = call(
        &state,
        login("10.0.6.2:1", creds(TEST_USER, TEST_PASSWORD), true),
    )
    .await;
    assert_eq!(s, StatusCode::SEE_OTHER, "{}", text(&b));
    assert!(cookie_set(&h, "__Host-bop_session").is_some());
    recorded(&state).await;
    assert_eq!(failures(&state), 0);
    let file = std::fs::read_to_string(Store::open(&root(&state)).path()).unwrap();
    assert!(!file.contains("disabled"), "{file}");
    // Unknown names wait the same way after 10 (five more counted here directly, so the delay
    // is 32 s and the next second cannot end it).
    let state = test_state();
    for i in 0..crate::accounts::lockout::DELAY_AFTER {
        let peer = format!("10.1.{i}.1:1");
        let (s, _, _) = call(
            &state,
            login(&peer, creds("ghost", "wrong wrong wrong"), true),
        )
        .await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{i}");
    }
    let now = crate::accounts::now();
    {
        let mut unknown = state.auth.unknown.lock().unwrap();
        assert_eq!(
            unknown.len(),
            1,
            "the ten failures were counted under one name"
        );
        for _ in 0..5 {
            unknown.record_failure("ghost", now);
        }
    }
    let (s, h, _) = call(
        &state,
        login("10.2.0.1:1", creds("GHOST", "wrong wrong wrong"), true),
    )
    .await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);
    assert!(h.contains_key(header::RETRY_AFTER));
}

/// Every hashing permit busy for longer than the wait: 503 with `Retry-After`, nothing counted.
#[tokio::test]
async fn busy_hashing_answers_503() {
    let mut state = test_state();
    let sem: &'static crate::accounts::password::Semaphore =
        Box::leak(Box::new(crate::accounts::password::Semaphore::new(1)));
    Arc::get_mut(&mut state).unwrap().login = Arc::new(Logins {
        hashing: sem,
        hash_wait: Duration::from_millis(50),
        ..Logins::default()
    });
    let held = sem.acquire(Duration::from_secs(1)).unwrap();
    let (s, h, b) = call(&state, login(REMOTE, creds(TEST_USER, TEST_PASSWORD), true)).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{}", text(&b));
    assert_eq!(h[header::RETRY_AFTER], "2");
    assert!(cookie_set(&h, "__Host-bop_session").is_none());
    assert_eq!(
        state
            .login
            .failures
            .lock()
            .unwrap()
            .count("10.0.0.5".parse().unwrap()),
        0
    );
    drop(held);
    let (s, _, _) = call(&state, login(REMOTE, creds(TEST_USER, TEST_PASSWORD), true)).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
}

/// One address holds or waits for at most all hashing permits but one: past that it waits for
/// its turn within `hash_wait`, then is answered 503 (nothing counted), while another address
/// still gets the last permit and signs in.
#[tokio::test]
async fn one_address_cannot_hold_every_hashing_slot() {
    let mut state = test_state();
    let sem: &'static crate::accounts::password::Semaphore =
        Box::leak(Box::new(crate::accounts::password::Semaphore::new(4)));
    Arc::get_mut(&mut state).unwrap().login = Arc::new(Logins {
        hashing: sem,
        hash_wait: Duration::from_millis(400),
        ..Logins::default()
    });
    assert_eq!(state.login.per_address(), 3);
    let busy: SocketAddr = REMOTE.parse().unwrap();
    // The same address in another spelling (mapped into IPv6) is the same address.
    let mapped: SocketAddr = "[::ffff:10.0.0.5]:9".parse().unwrap();
    let held: Vec<_> = [busy, mapped, busy]
        .into_iter()
        .map(|p| state.login.acquire(Some(p)).unwrap())
        .collect();
    assert!(state.login.acquire(Some(busy)).is_none());
    let t = Instant::now();
    let (s, h, b) = call(&state, login(REMOTE, creds(TEST_USER, TEST_PASSWORD), true)).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{}", text(&b));
    assert_eq!(h[header::RETRY_AFTER], "2");
    assert!(
        t.elapsed() >= Duration::from_millis(400),
        "waited for its turn first: {:?}",
        t.elapsed()
    );
    assert_eq!(state.login.failures.lock().unwrap().count(busy.ip()), 0);
    // Another address gets the fourth permit.
    let (s, _, b) = call(
        &state,
        login("10.0.0.77:1", creds(TEST_USER, TEST_PASSWORD), true),
    )
    .await;
    assert_eq!(s, StatusCode::SEE_OTHER, "{}", text(&b));
    // Given back: the address may hash again, and the map holds nothing.
    drop(held);
    assert!(state.login.acquire(Some(busy)).is_some());
    let (s, _, _) = call(&state, login(REMOTE, creds(TEST_USER, TEST_PASSWORD), true)).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    // A single permit cannot be shared out: one address may take it.
    let one = Logins {
        hashing: Box::leak(Box::new(crate::accounts::password::Semaphore::new(1))),
        ..Logins::default()
    };
    assert_eq!(one.per_address(), 1);
    assert!(one.acquire(Some(busy)).is_some());
}

#[tokio::test]
async fn login_never_redirects_off_this_server() {
    let state = test_state();
    for evil in [
        "//evil.test",
        "/%5Cevil.test",
        "%2F%5Cevil.test",
        "http://evil.test",
        "https%3A%2F%2Fevil.test",
        "%2F%2Fevil.test",
        "/%09/evil.test",
        "javascript:alert(1)",
    ] {
        let body = format!("{}&next={evil}", creds(TEST_USER, TEST_PASSWORD));
        let (s, h, _) = call(&state, login(REMOTE, body, true)).await;
        assert_eq!(s, StatusCode::SEE_OTHER, "{evil}");
        assert_eq!(location(&h), "/", "{evil}");
        let uri = format!("/login?next={evil}");
        let (s, _, b) = call(&state, anon(REMOTE, "GET", &uri, true)).await;
        assert_eq!(s, StatusCode::OK, "{evil}");
        assert!(!text(&b).contains("evil.test"), "{}", text(&b));
    }
}

/// Sign-out ends the session on the server: the old cookie stops working, also if it was kept.
#[tokio::test]
async fn logout_ends_the_session_on_the_server() {
    let state = test_state();
    let (_, h, _) = call(&state, login(REMOTE, creds(TEST_USER, TEST_PASSWORD), true)).await;
    let session = cookie_set(&h, "__Host-bop_session").unwrap();
    let (s, _, _) = call(
        &state,
        with_session(req(REMOTE, "GET", "/config", false), &session),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let (s, h, _) = call(
        &state,
        with_session(req(REMOTE, "POST", "/logout", true), &session),
    )
    .await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert_eq!(location(&h), "/login");
    let cookies = set_cookies(&h);
    assert!(
        cookies.contains(
            &"__Host-bop_session=; Secure; HttpOnly; SameSite=Strict; Path=/; Max-Age=0"
                .to_string()
        ),
        "{cookies:?}"
    );
    assert!(
        cookies.iter().all(|c| !c.starts_with("__Host-bop_device")),
        "the device cookie stays"
    );
    let (s, _, _) = call(
        &state,
        with_session(req(REMOTE, "GET", "/config", false), &session),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    // A sign-out with no session, or an unknown one, still answers.
    let (s, _, _) = call(&state, anon(REMOTE, "POST", "/logout", true)).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
}

/// `/login`, `/logout` and `/setup` pass the `Host` check and the CSRF guard: on HTTPS an
/// `http` origin and a same-site request are refused, and nothing is set.
#[tokio::test]
async fn login_logout_and_setup_go_through_the_host_and_csrf_checks() {
    let state = test_state();
    let rebound = "rebind.attacker.test:32169";
    for (method, uri) in [
        ("GET", "/login"),
        ("POST", "/login"),
        ("POST", "/logout"),
        ("GET", "/setup"),
        ("POST", "/setup"),
    ] {
        let (s, _, b) = call(
            &state,
            with_header(anon(REMOTE, method, uri, false), "host", rebound),
        )
        .await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{method} {uri}");
        assert!(text(&b).contains("allowed_hosts"), "{}", text(&b));
    }
    for uri in ["/login", "/logout", "/setup"] {
        for (name, value) in [
            ("sec-fetch-site", "cross-site"),
            ("sec-fetch-site", "same-site"),
            ("origin", "http://evil.test"),
            ("origin", "http://localhost:32168"),
            ("origin", "https://evil.test"),
        ] {
            let r = with_header(anon(REMOTE, "POST", uri, false), name, value);
            assert_eq!(
                call(&state, r).await.0,
                StatusCode::FORBIDDEN,
                "{uri} {name}: {value}"
            );
        }
    }
    let r = with_header(
        login(REMOTE, creds(TEST_USER, TEST_PASSWORD), true),
        "origin",
        "http://localhost:32168",
    );
    let (s, h, _) = call(&state, r).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    assert!(cookie_set(&h, "__Host-bop_session").is_none());
    // The browser's own HTTPS origin passes.
    let r = with_header(
        login(REMOTE, creds(TEST_USER, TEST_PASSWORD), true),
        "origin",
        "https://localhost:32168",
    );
    assert_eq!(call(&state, r).await.0, StatusCode::SEE_OTHER);
    // A logout from another site does not sign anyone out.
    let r = with_header(
        req(REMOTE, "POST", "/logout", true),
        "sec-fetch-site",
        "cross-site",
    );
    assert_eq!(call(&state, r).await.0, StatusCode::FORBIDDEN);
    assert_eq!(
        call(&state, req(REMOTE, "GET", "/config", false)).await.0,
        StatusCode::OK
    );
}

// ---------------------------------------------------------------------------------------------
// /setup
// ---------------------------------------------------------------------------------------------

/// A state with no accounts and its setup code.
fn setup_state() -> (Arc<AppState>, String) {
    let state = test_state();
    std::fs::remove_file(Store::open(&root(&state)).path()).unwrap();
    let code = match crate::accounts::setup::ensure_code(&root(&state)).unwrap() {
        crate::accounts::setup::Ensured::Created(c)
        | crate::accounts::setup::Ensured::Existing(c) => c.reveal().to_string(),
        crate::accounts::setup::Ensured::AccountsExist => unreachable!(),
    };
    (state, code)
}

fn setup_body(code: &str, user: &str, pw: &str, pw2: &str) -> String {
    format!(
        "code={}&username={}&password={}&password2={}",
        urlencode(code),
        urlencode(user),
        urlencode(pw),
        urlencode(pw2)
    )
}

const NEW_PW: &str = "a fresh long passphrase here";

/// In a container the setup page shows `docker exec`, on every system it says how to run the first
/// command and each command has a Copy button, hidden until the script shows it.
#[test]
fn the_setup_page_says_how_to_run_its_commands_here() {
    use crate::cli::shown::CommandPlace;
    let docker = CommandPlace {
        os: "linux",
        exe_dir: "/app",
        config: "/app/config/blue_onyx_prism_config.json",
        account: None,
        container: true,
    };
    let linux = CommandPlace {
        exe_dir: "/opt/blue-onyx-prism",
        account: Some("blueonyx"),
        container: false,
        ..docker
    };
    let page = |place| askama::Template::render(&SetupTemplate::of(place, "", None)).unwrap();
    let html = page(&docker);
    assert!(html.contains("docker exec blue-onyx-prism /app/"), "{html}");
    assert!(html.contains("runs Docker"), "{html}");
    assert!(!html.contains("sudo -u"), "{html}");
    let html = page(&linux);
    assert!(html.contains("sudo -u"), "{html}");
    let note = html.find("terminal on the server").expect(&html);
    assert!(
        note < html.find("setup-code").unwrap(),
        "the note comes first"
    );
    for html in [page(&docker), page(&linux)] {
        assert!(!html.contains("service&#39;s account"), "{html}");
        for id in ["setup-command", "fingerprint-command"] {
            assert!(
                html.contains(&format!("data-copy=\"{id}\"")),
                "{id}: {html}"
            );
            assert!(html.contains(&format!("id=\"{id}\"")), "{id}: {html}");
        }
        assert_eq!(html.matches(" hidden>Copy</button>").count(), 2, "{html}");
    }
}

/// The sign-in page is read by whoever reaches the port: it says how a forgotten password is
/// reset on every system, and nothing about this one (no folder, config file, account, container).
#[tokio::test]
async fn the_login_page_says_nothing_about_this_server() {
    let state = test_state();
    let wrong = login(REMOTE, creds("nobody", "not the password at all"), true);
    let pages = [
        call(&state, anon(REMOTE, "GET", "/login", true)).await.2,
        call(&state, wrong).await.2,
    ];
    let account = std::env::var("USER").unwrap_or_else(|_| "blueonyx".into());
    for b in pages {
        let html = text(&b);
        for want in [
            "user reset-password NAME",
            "Windows",
            "Linux",
            "macOS",
            "Docker",
        ] {
            assert!(html.contains(want), "{want}: {html}");
        }
        assert!(
            html.contains("docs/guides/troubleshooting.md#the-password-is-forgotten-or-the-sign-in-page-says-to-wait"),
            "{html}"
        );
        for secret in [
            crate::exe_dir().display().to_string(),
            state.config_path.display().to_string(),
            root(&state).display().to_string(),
            format!("sudo -u {account}"),
            "docker exec".to_string(),
            "BOP_IN_CONTAINER".to_string(),
        ] {
            assert!(!html.contains(&secret), "{secret}: {html}");
        }
    }
}

/// The setup page explains the code and the certificate check, and never shows a fingerprint
/// itself (one served by the page would prove nothing: a page in the middle shows its own).
#[tokio::test]
async fn the_setup_page_explains_and_shows_no_fingerprint() {
    let (state, code) = setup_state();
    let cert = crate::tls::cert_path(&state.running());
    let made = crate::tls::generate(
        &crate::tls::Identity::default(),
        std::time::SystemTime::now(),
    )
    .unwrap();
    std::fs::create_dir_all(cert.parent().unwrap()).unwrap();
    std::fs::write(&cert, &made.cert_pem).unwrap();
    let (s, h, b) = call(&state, anon(REMOTE, "GET", "/setup", true)).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h[header::CACHE_CONTROL], "no-store");
    let html = text(&b);
    for want in [
        "action=\"/setup\"",
        "name=\"code\"",
        "name=\"password2\"",
        "autocomplete=\"new-password\"",
        "setup-code",
        "tls-fingerprint",
        "only works until",
    ] {
        assert!(html.contains(want), "{want}: {html}");
    }
    assert!(!html.contains(&code), "the code is never on the page");
    assert_leads_nowhere_signed_in(&html);
    assert!(
        !html.contains(" style=") && !html.contains("<script>"),
        "CSP"
    );
    let der = rustls::pki_types::CertificateDer::from_pem_slice(made.cert_pem.as_bytes()).unwrap();
    let fp = crate::tls::fingerprint_sha256(&der);
    assert!(!html.contains(&fp[..20]), "no fingerprint on the page");
}

/// `GET /setup` takes `auth/.lock` (its file is made then) only to make a code: with one there, a
/// process that keeps the lock holds up nobody's page.
#[tokio::test]
async fn the_setup_page_needs_no_lock_for_a_code_that_is_there() {
    let (state, code) = setup_state();
    let lock = Store::open(&root(&state))
        .dir()
        .join(crate::accounts::lock::LOCK_FILE);
    std::fs::remove_file(&lock).unwrap();
    let get = || anon(REMOTE, "GET", "/setup", true);
    let (s, _, b) = call(&state, get()).await;
    assert_eq!(s, StatusCode::OK);
    assert!(text(&b).contains("action=\"/setup\""));
    assert!(!lock.exists(), "the lock was taken");
    let read = || crate::accounts::setup::read_code(&root(&state)).unwrap();
    assert_eq!(read().unwrap().reveal(), code);
    // Without a code the page still makes one, under the lock.
    crate::accounts::setup::clear_code(&root(&state)).unwrap();
    std::fs::remove_file(&lock).unwrap();
    assert_eq!(call(&state, get()).await.0, StatusCode::OK);
    assert!(read().is_some());
    assert!(lock.exists());
}

/// An account made after `GET /setup` looked at the accounts, and before it has its code, closes
/// the page for that request too.
#[test]
fn an_account_made_meanwhile_closes_the_setup_page() {
    let state = test_state();
    let file = Store::open(&root(&state))
        .dir()
        .join(crate::accounts::setup::FILE_NAME);
    // A code left behind beside the account opens nothing either.
    for leftover in [false, true] {
        if leftover {
            let code = crate::accounts::setup::generate();
            std::fs::write(&file, code.reveal()).unwrap();
        }
        let resp = open_setup(&state);
        assert_eq!(resp.status(), StatusCode::SEE_OTHER, "{leftover}");
        assert_eq!(location(resp.headers()), "/login");
    }
    assert!(!file.exists());
}

/// A setup code that cannot be used is logged at most once a minute, not per `GET /setup`.
#[test]
fn a_damaged_setup_code_is_logged_at_most_once_a_minute() {
    use tracing_subscriber::layer::SubscriberExt as _;
    let (state, _) = setup_state();
    let auth = Store::open(&root(&state)).dir();
    std::fs::write(auth.join(crate::accounts::setup::FILE_NAME), "no code").unwrap();
    let buf = crate::logbuf::LogBuffer::new(100);
    let _guard = tracing::subscriber::set_default(tracing_subscriber::registry().with(buf.clone()));
    // With a second subscriber no other test's thread decides that the line is unwanted.
    let _second = tracing::Dispatch::new(tracing_subscriber::registry());
    for _ in 0..20 {
        assert_eq!(open_setup(&state).status(), StatusCode::OK);
    }
    let entries = buf.since(0, None, 100).entries;
    let lines = entries
        .iter()
        .filter(|e| e.message.contains("could not make the setup code"))
        .count();
    assert_eq!(lines, 1, "no other test logs this line");
}

/// Setup creates the first account and signs the browser in; afterwards it is closed.
#[tokio::test]
async fn setup_creates_the_first_account_and_signs_in() {
    let (state, code) = setup_state();
    // Mismatched passwords: refused before anything, not counted.
    let (s, _, b) = call(
        &state,
        form_post(
            REMOTE,
            "/setup",
            setup_body(&code, "alice", NEW_PW, "something else entirely"),
            true,
        ),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(text(&b).contains("differ"));
    // A password the policy refuses: its message (the code was right).
    let (s, _, b) = call(
        &state,
        form_post(
            REMOTE,
            "/setup",
            setup_body(&code, "alice", "short", "short"),
            true,
        ),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(text(&b).contains("Not created"), "{}", text(&b));
    assert!(!text(&b).contains(&code));
    assert_eq!(
        state
            .login
            .failures
            .lock()
            .unwrap()
            .count("10.0.0.5".parse().unwrap()),
        0
    );
    let (s, h, _) = call(
        &state,
        form_post(
            REMOTE,
            "/setup",
            setup_body(&code.to_lowercase(), "Alice", NEW_PW, NEW_PW),
            true,
        ),
    )
    .await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert_eq!(location(&h), "/");
    let session = cookie_set(&h, "__Host-bop_session").unwrap();
    assert!(cookie_set(&h, "__Host-bop_device").is_some());
    let users = Store::open(&root(&state)).load().unwrap().unwrap();
    assert_eq!(users.users.len(), 1);
    assert_eq!(users.users[0].name, "alice");
    assert!(
        crate::accounts::setup::read_code(&root(&state))
            .unwrap()
            .is_none(),
        "the code is gone"
    );
    let (s, _, _) = call(
        &state,
        with_session(req(REMOTE, "GET", "/config", false), &session),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    // Closed now: to the login page, also with the old code.
    let (s, h, _) = call(&state, anon(REMOTE, "GET", "/setup", true)).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert_eq!(location(&h), "/login");
    let (s, h, _) = call(
        &state,
        form_post(
            REMOTE,
            "/setup",
            setup_body(&code, "mallory", NEW_PW, NEW_PW),
            true,
        ),
    )
    .await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    assert_eq!(location(&h), "/login");
    assert_eq!(
        Store::open(&root(&state))
            .load()
            .unwrap()
            .unwrap()
            .users
            .len(),
        1
    );
}

/// A wrong setup code counts against the address like a wrong password.
#[tokio::test]
async fn wrong_setup_codes_are_limited() {
    let (state, code) = setup_state();
    for i in 0..MAX_FAILURES {
        let (s, _, b) = call(
            &state,
            form_post(
                REMOTE,
                "/setup",
                setup_body(&format!("WRONG{i}"), "alice", NEW_PW, NEW_PW),
                true,
            ),
        )
        .await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{i}");
        assert!(text(&b).contains("not the setup code"));
    }
    let (s, h, _) = call(
        &state,
        form_post(
            REMOTE,
            "/setup",
            setup_body(&code, "alice", NEW_PW, NEW_PW),
            true,
        ),
    )
    .await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);
    assert!(h.contains_key(header::RETRY_AFTER));
    assert!(Store::open(&root(&state)).load().unwrap().is_none());
    // The same failures block a password sign-in from there too: one bucket.
    let (s, _, _) = call(&state, login(REMOTE, creds("alice", NEW_PW), true)).await;
    assert_eq!(
        s,
        StatusCode::SEE_OTHER,
        "no accounts yet: to setup, nothing checked"
    );
}

/// Of concurrent setups with the right code, one creates an account.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_setups_create_one_account() {
    let (state, code) = setup_state();
    let tries = (0..5).map(|i| {
        let (state, code) = (state.clone(), code.clone());
        async move {
            let peer = format!("10.3.{i}.1:1");
            let r = form_post(
                &peer,
                "/setup",
                setup_body(&code, &format!("user{i}"), NEW_PW, NEW_PW),
                true,
            );
            let (_, h, _) = call(&state, r).await;
            cookie_set(&h, "__Host-bop_session").is_some()
        }
    });
    let signed_in = futures_util::future::join_all(tries).await;
    assert_eq!(signed_in.iter().filter(|b| **b).count(), 1, "{signed_in:?}");
    assert_eq!(
        Store::open(&root(&state))
            .load()
            .unwrap()
            .unwrap()
            .users
            .len(),
        1
    );
}

// ---------------------------------------------------------------------------------------------
// The API token's rotation
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn the_rotate_button_is_for_this_machine_and_never_shows_the_token() {
    const ROTATE: &str = "/v1/admin-token/rotate";
    let state = token_state();
    let on_disk = |s: &AppState| {
        std::fs::read_to_string(token_path(s))
            .unwrap()
            .trim()
            .to_string()
    };
    // Not signed in: nobody, this machine included.
    assert_eq!(
        call(&state, anon(LOCAL, "POST", ROTATE, false)).await.0,
        StatusCode::UNAUTHORIZED
    );
    // Signed in from another machine, with the session or the token: refused.
    assert_eq!(
        call(&state, req(REMOTE, "POST", ROTATE, false)).await.0,
        StatusCode::FORBIDDEN
    );
    let r = bearer(req(REMOTE, "POST", ROTATE, false), &token_a());
    assert_eq!(call(&state, r).await.0, StatusCode::FORBIDDEN);
    // A local proxy's client is not this machine.
    let r = with_header(
        req(LOCAL, "POST", ROTATE, false),
        "x-forwarded-for",
        "192.168.1.9",
    );
    assert_eq!(call(&state, r).await.0, StatusCode::FORBIDDEN);
    // CSRF: the guard runs before the handler.
    let r = with_header(
        req(LOCAL, "POST", ROTATE, true),
        "origin",
        "http://evil.test",
    );
    assert_eq!(call(&state, r).await.0, StatusCode::FORBIDDEN);
    assert_eq!(on_disk(&state), token_a());

    let (s, h, b) = call(&state, req(LOCAL, "POST", ROTATE, true)).await;
    assert_eq!(s, StatusCode::OK);
    let new = on_disk(&state);
    assert_ne!(new, token_a());
    assert!(!text(&b).contains(&new) && !text(&b).contains(&token_a()));
    assert!(!format!("{h:?}").contains(&new));
    let (s, _, b) = call(&state, req(LOCAL, "POST", ROTATE, false)).await;
    assert_eq!(s, StatusCode::OK);
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(j["success"], true);
    assert!(!text(&b).contains(&on_disk(&state)));
}

/// The refusal sends nobody to a page that does not answer: a service bound to one address is not on
/// `localhost`.
#[tokio::test]
async fn a_refused_rotation_names_the_page_only_where_it_answers() {
    for (bind, page) in [
        ("0.0.0.0", true),
        ("::", true),
        ("127.0.0.1", true),
        ("192.168.1.20", false),
    ] {
        let state = test_state_with(|c| c.bind_address = bind.parse().unwrap());
        let r = req(REMOTE, "POST", "/v1/admin-token/rotate", false);
        let (s, _, b) = call(&state, r).await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{bind}");
        let said = text(&b);
        assert!(said.contains("admin-token --rotate"), "{bind}: {said}");
        assert_eq!(said.contains("https://localhost"), page, "{bind}: {said}");
    }
}

// ---------------------------------------------------------------------------------------------
// Review findings: the per-account race, the data root, timing
// ---------------------------------------------------------------------------------------------

/// 50 wrong sign-ins for one account at once, each from its own address: decided as if one at a
/// time. Below the delay they run side by side; once failures plus attempts in flight reach 10,
/// at most one more runs per delay window.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_wrong_logins_for_one_account_are_judged_one_at_a_time() {
    let state = test_state();
    let t0 = Instant::now();
    let attempts = (0..50).map(|i| {
        let state = state.clone();
        async move {
            let peer = format!("10.6.{i}.1:1");
            let r = login(
                &peer,
                creds(TEST_USER, &format!("wrong password number {i}")),
                false,
            );
            call(&state, r).await.0
        }
    });
    let statuses = futures_util::future::join_all(attempts).await;
    recorded(&state).await;
    let elapsed = t0.elapsed().as_secs();
    let wrong = statuses
        .iter()
        .filter(|s| **s == StatusCode::UNAUTHORIZED)
        .count();
    let waited = statuses
        .iter()
        .filter(|s| **s == StatusCode::TOO_MANY_REQUESTS)
        .count();
    assert_eq!(wrong + waited, 50, "{statuses:?}");
    // Every checked attempt was hashed and recorded, nothing else.
    assert_eq!(hashed(&state), wrong as u64);
    assert_eq!(failures(&state) as usize, wrong);
    // Ten may run side by side; past them one per delay window (1 s, 2 s, 4 s, ...): with the
    // whole burst done in `elapsed` seconds, only a handful more.
    let extra_bound = 2 + elapsed as usize;
    assert!(
        (crate::accounts::lockout::DELAY_AFTER as usize..=10 + extra_bound).contains(&wrong),
        "{wrong} checked in {elapsed} s: {statuses:?}"
    );
}

/// At the longest wait a burst gets one guess: 98 recorded (an hour ago) and 30 at once leave
/// exactly one checked and 99 recorded; the account then waits 15 minutes, never more.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_burst_at_the_longest_wait_gets_one_guess() {
    let state = test_state();
    let now = crate::accounts::now();
    edit_user(&state, |u| {
        u.failures = 98;
        u.last_failure = Some(now - 3600);
    });
    let attempts = (0..30).map(|i| {
        let state = state.clone();
        async move {
            let r = login(
                &format!("10.7.{i}.1:1"),
                creds(TEST_USER, "wrong wrong wrong"),
                false,
            );
            call(&state, r).await.0
        }
    });
    futures_util::future::join_all(attempts).await;
    recorded(&state).await;
    assert_eq!(hashed(&state), 1, "one attempt checked");
    let u = Store::open(&root(&state)).load().unwrap().unwrap().users[0].clone();
    assert_eq!(u.failures, 99, "one failure recorded");
    let left = match crate::accounts::lockout::decide(&u.lockout(), crate::accounts::now()) {
        crate::accounts::lockout::Decision::Wait(s) => s,
        other => panic!("{other:?}"),
    };
    assert!(left <= crate::accounts::lockout::MAX_DELAY_SECS, "{left}");
}

/// A stolen device cookie sent many times at once, each from its own address, at an account
/// that waits: the device skips the wait for at most its own budget of guesses (attempts in
/// flight count), then it waits like every browser. The results are written slowly here, so
/// every attempt is still in flight when the next is decided.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stolen_device_cookie_skips_the_wait_for_its_budget_only() {
    use crate::accounts::devices::DEVICE_FAILURE_BUDGET;
    let mut state = test_state();
    Arc::get_mut(&mut state).unwrap().login = Arc::new(Logins {
        record_delay: Duration::from_millis(1500),
        ..Logins::default()
    });
    let (_, h, _) = call(
        &state,
        login("10.0.1.1:1", creds(TEST_USER, TEST_PASSWORD), true),
    )
    .await;
    let device = cookie_set(&h, "__Host-bop_device").unwrap();
    recorded(&state).await;
    let now = crate::accounts::now();
    edit_user(&state, |u| {
        u.failures = 40;
        u.last_failure = Some(now);
    });
    let before = hashed(&state);
    let attempts = (0..40).map(|i| {
        let state = state.clone();
        let device = device.clone();
        async move {
            let r = with_header(
                login(
                    &format!("10.8.{i}.1:1"),
                    creds(TEST_USER, &format!("guess number {i} of many")),
                    false,
                ),
                "cookie",
                &format!("__Host-bop_device={device}"),
            );
            call(&state, r).await.0
        }
    });
    let statuses = futures_util::future::join_all(attempts).await;
    let checked = hashed(&state) - before;
    assert_eq!(checked, u64::from(DEVICE_FAILURE_BUDGET), "{statuses:?}");
    assert_eq!(
        statuses
            .iter()
            .filter(|s| **s == StatusCode::TOO_MANY_REQUESTS)
            .count(),
        40 - DEVICE_FAILURE_BUDGET as usize
    );
    recorded(&state).await;
    // The device is spent: it waits like every other browser now, the right password included.
    let r = with_header(
        login("10.9.0.1:1", creds(TEST_USER, TEST_PASSWORD), true),
        "cookie",
        &format!("__Host-bop_device={device}"),
    );
    assert_eq!(call(&state, r).await.0, StatusCode::TOO_MANY_REQUESTS);
}

/// The accounts live in the data root the process started with (`Auth::data_root`): a running
/// config that names another one (a restart with a new `download_dir`) changes nothing for them.
#[tokio::test]
async fn sign_in_writes_to_the_data_root_it_started_with() {
    let state = test_state();
    let elsewhere = crate::test_dirs::TempDir::new("srv-other");
    let mut moved = (*state.running()).clone();
    moved.download_dir = Some(elsewhere.to_path_buf());
    state.running.store(Arc::new(moved));
    assert_ne!(state.running().data_root(), state.auth.data_root());
    let (s, _, _) = call(
        &state,
        login(REMOTE, creds(TEST_USER, "not the password at all"), true),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    recorded(&state).await;
    assert_eq!(
        Store::open(state.auth.data_root())
            .load()
            .unwrap()
            .unwrap()
            .users[0]
            .failures,
        1
    );
    assert!(
        !Store::open(&elsewhere).path().exists(),
        "nothing written elsewhere"
    );
    let (s, _, _) = call(&state, login(REMOTE, creds(TEST_USER, TEST_PASSWORD), true)).await;
    assert_eq!(s, StatusCode::SEE_OTHER);
    recorded(&state).await;
    assert_eq!(
        Store::open(state.auth.data_root())
            .load()
            .unwrap()
            .unwrap()
            .users[0]
            .failures,
        0
    );
    // The API token too is the start root's.
    std::fs::write(
        crate::admin_token::path_in(state.auth.data_root()),
        token_a(),
    )
    .unwrap();
    let r = bearer(req(REMOTE, "GET", "/config", false), &token_a());
    assert_eq!(call(&state, r).await.0, StatusCode::OK);
}

/// A wrong password for an account is answered before its failure is written (the write is
/// slow here), as an unknown name is; the failure lands afterwards, and the attempt's slot is
/// held until it has.
#[tokio::test]
async fn a_wrong_password_is_answered_before_the_failure_is_written() {
    let mut state = test_state();
    Arc::get_mut(&mut state).unwrap().login = Arc::new(Logins {
        record_delay: Duration::from_millis(600),
        ..Logins::default()
    });
    let t = Instant::now();
    let (s, _, _) = call(
        &state,
        login(REMOTE, creds(TEST_USER, "not the password at all"), true),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert!(
        t.elapsed() < Duration::from_millis(500),
        "waited {:?}",
        t.elapsed()
    );
    assert_eq!(failures(&state), 0, "not written yet");
    assert_eq!(
        state.auth.attempts.in_flight(TEST_USER),
        1,
        "its slot is held meanwhile"
    );
    recorded(&state).await;
    assert_eq!(failures(&state), 1);
}

/// RA-107: a locked-out address that keeps posting gets its 429s at once, and the refusal is
/// logged at most once a minute (before, one line per request).
#[tokio::test]
async fn refused_sign_ins_are_logged_at_most_once_a_minute() {
    use tracing_subscriber::layer::SubscriberExt as _;
    let state = test_state();
    let ip: IpAddr = REMOTE.parse::<std::net::SocketAddr>().unwrap().ip();
    for _ in 0..MAX_FAILURES {
        state
            .login
            .failures
            .lock()
            .unwrap()
            .fail(ip, Instant::now());
    }
    let buf = crate::logbuf::LogBuffer::new(1000);
    let _guard = tracing::subscriber::set_default(tracing_subscriber::registry().with(buf.clone()));
    // With a second subscriber no other test's thread decides that the line is unwanted.
    let _second = tracing::Dispatch::new(tracing_subscriber::registry());
    for _ in 0..20 {
        let (s, _, _) = call(&state, login(REMOTE, creds(TEST_USER, "wrong"), false)).await;
        assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);
    }
    assert_eq!(hashed(&state), 0, "nothing was hashed");
    let lines = buf
        .since(0, None, 1000)
        .entries
        .into_iter()
        .filter(|e| {
            e.message
                .contains("too many wrong attempts from this address")
        })
        .count();
    // Another test may have taken this minute's line; either way, not one per request.
    assert!(lines <= 1, "{lines} lines");
}

/// N73: what the log says to run is the whole line for this install, with its config file.
#[test]
fn the_log_names_the_commands_with_the_config_file() {
    use tracing_subscriber::layer::SubscriberExt as _;
    let state = test_state();
    let config = Path::new("/data/my.json");
    let mut user = Store::open(&root(&state)).load().unwrap().unwrap().users[0].clone();
    user.hash = "not a hash".into();
    let buf = crate::logbuf::LogBuffer::new(100);
    let _guard = tracing::subscriber::set_default(tracing_subscriber::registry().with(buf.clone()));
    // With a second subscriber no other test's thread decides that the line is unwanted.
    let _second = tracing::Dispatch::new(tracing_subscriber::registry());
    let hashing = state.login.acquire(None).unwrap();
    assert!(!verify_logged(&user, "x", &hashing.permit, config));
    let entries = buf.since(0, None, 100).entries;
    let line = &entries.last().unwrap().message;
    assert!(line.contains("my.json"), "{line}");
    assert!(line.contains(" user reset-password NAME"), "{line}");
    let unlock = unlock_command(config);
    assert!(
        unlock.contains("my.json") && unlock.ends_with(" user unlock NAME"),
        "{unlock}"
    );
}
