//! The pages a person signs in through: `/login`, `/logout` and the first account's `/setup`, and
//! the API token's rotation (`POST /v1/admin-token/rotate`). The checks of a password that the
//! Accounts card shares with `/login` are here too ([`reserve`], [`lockout_base`],
//! [`verify_logged`]).
//!
//! - **Per account** ([`crate::accounts::lockout`]): after 10 failures in a row a doubling wait,
//!   15 minutes from 20 on, never disabling; names without an account get the same answers
//!   ([`crate::accounts::Auth`] `unknown`). A browser with a device cookie of that account skips
//!   the wait until that device has 10 failures of its own (in flight included,
//!   `accounts::process::Attempts`; never the per-address limit). Every refusal reads like a
//!   wrong password (the 429s say how long to wait); the log says which it was. Refusals decided
//!   before any hashing (these limits, busy hashing) log at most one line a minute per kind
//!   ([`WARN_EVERY`], with the `dropped` count); a checked password logs every attempt.

use super::limits::Reserved;
use super::{
    BUSY_RETRY_SECS, WARN_EVERY, closed, cookie, json_refusal, no_store, safe_next, see_other,
    set_cookie, to_setup, who, with_retry_after,
};
use crate::accounts::sessions::{Activity, SessionId};
use crate::accounts::{self, Snapshot, cookies, lockout, password};
use crate::admin_token;
use crate::cli::shown::{self, CommandPlace, ShownCommand};
use crate::logthrottle::Throttle;
use crate::server::page::Page;
use crate::server::{AppState, blocking, guard, render, wants_html};
use crate::sync::LockExt;
use askama::Template;
use axum::Json;
use axum::extract::rejection::{ExtensionRejection, FormRejection, QueryRejection};
use axum::extract::{ConnectInfo, Form, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;
use tracing::{error, info, warn};

/// `POST /login` and `POST /setup` bodies: a few short fields, urlencoded.
pub(in crate::server) const LOGIN_BODY_LIMIT: usize = 4 * 1024;
/// What every refused sign-in reads.
const WRONG: &str = "Wrong username or password.";

/// Sign-in and setup attempts refused before any hashing (a limit of the address, the account
/// or the name, every hashing slot busy): each costs microseconds, so a
/// locked-out client could log thousands a second. The warnings after a password was checked
/// stay one per attempt: hashing and the per-address limit already pace them.
static REFUSED_WARNS: Throttle = Throttle::new(WARN_EVERY);
/// The setup code could not be made: anyone can ask for `/setup` again and again.
static NO_CODE_WARNS: Throttle = Throttle::new(WARN_EVERY);

// ---------------------------------------------------------------------------------------------
// /login
// ---------------------------------------------------------------------------------------------

/// The login page.
#[derive(Template)]
#[template(path = "login.html")]
struct LoginTemplate {
    page: Page,
    /// Where to go after signing in: checked by [`safe_next`], escaped by the template.
    next: String,
    /// The name typed last time, when it has the shape of one.
    username: String,
    error: Option<String>,
}

fn login_form(status: StatusCode, next: &str, username: &str, error: Option<String>) -> Response {
    let page = LoginTemplate {
        page: Page::SIGNED_OUT,
        next: next.to_string(),
        username: username.to_string(),
        error,
    };
    no_store((status, render(&page)).into_response())
}

/// `?next=` of the login page.
#[derive(serde::Deserialize)]
pub(in crate::server) struct LoginQuery {
    #[serde(default)]
    next: String,
}

/// `GET /login`: the form. With no accounts yet: to `/setup`; a damaged accounts file: 503; a
/// browser that is signed in already goes on.
pub(in crate::server) async fn login_page(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    query: Result<Query<LoginQuery>, QueryRejection>,
) -> Response {
    let next = query.map(|Query(q)| q.next).unwrap_or_default();
    let next = safe_next(&next).unwrap_or_default();
    let snapshot = state.auth.users.get();
    match &*snapshot {
        Snapshot::Missing => return see_other("/setup"),
        Snapshot::Broken(why) => return closed(why, &headers),
        Snapshot::Users(users) => {
            let signed_in = cookie(&headers, cookies::SESSION).is_some_and(|p| {
                state
                    .auth
                    .sessions
                    .check(p, users, accounts::now(), Activity::User)
                    .is_some()
            });
            if signed_in {
                return see_other(if next.is_empty() { "/" } else { next });
            }
        }
    }
    login_form(StatusCode::OK, next, "", None)
}

/// The body of `POST /login`. No `Debug`: it holds the attempt.
#[derive(serde::Deserialize)]
pub(in crate::server) struct LoginForm {
    #[serde(default)]
    username: String,
    #[serde(default)]
    password: String,
    #[serde(default)]
    next: String,
}

/// How a refused sign-in is answered: the form again for browsers (the typed name kept only when
/// it has the shape of a name), JSON for other clients.
struct Answerer<'a> {
    html: bool,
    next: &'a str,
    shown: &'a str,
}

impl Answerer<'_> {
    fn fail(&self, status: StatusCode, message: &str) -> Response {
        if self.html {
            login_form(status, self.next, self.shown, Some(message.to_string()))
        } else {
            json_refusal(status, message)
        }
    }

    fn wait(&self, secs: u64) -> Response {
        with_retry_after(
            self.fail(
                StatusCode::TOO_MANY_REQUESTS,
                &format!("Too many attempts. Wait {secs} s, then try again."),
            ),
            secs,
        )
    }

    fn busy(&self) -> Response {
        with_retry_after(
            self.fail(
                StatusCode::SERVICE_UNAVAILABLE,
                &format!(
                    "The server is busy checking other sign-ins. Try again in {BUSY_RETRY_SECS} s."
                ),
            ),
            BUSY_RETRY_SECS,
        )
    }
}

/// The key of a name without an account in [`crate::accounts::lockout::UnknownNames`]: lowercase,
/// at most 64 characters (the map is bounded; a longer name is no account anyway).
fn unknown_key(typed: &str) -> String {
    typed.trim().to_lowercase().chars().take(64).collect()
}

/// The account `name` as the accounts read now; None when there is no such account or the
/// accounts cannot be used. Called inside an attempt's reservation (`Attempts::reserve`), so
/// what it reads and the attempts in flight are one view.
pub(in crate::server) fn account_now(
    state: &AppState,
    name: Option<&str>,
) -> Option<accounts::User> {
    match &*state.auth.users.get() {
        Snapshot::Users(users) => name.and_then(|n| users.get(n)).cloned(),
        _ => None,
    }
}

/// What an attempt on the account `u` at `now` is decided by (the base of
/// `accounts::process::Attempts::reserve`): its recorded failures, and, when `device` (the
/// request's device cookie) is a trusted device of this account, that device's recorded failures
/// (it skips the wait within its budget). The one rule `/login` and the Accounts card's password
/// check share.
pub(in crate::server) fn lockout_base(
    state: &AppState,
    u: &accounts::User,
    device: Option<&[u8]>,
    now: u64,
) -> (lockout::State, Option<u32>) {
    let trusted = device.and_then(|d| {
        state
            .auth
            .devices
            .trusted_failures(d, &u.name, u.created, now)
    });
    (u.lockout(), trusted)
}

/// Whether `password` is `u`'s, checked with `permit` (on the blocking pool). A stored hash
/// that cannot be checked is logged with the way out (for the config file `config`) and counts as wrong.
pub(in crate::server) fn verify_logged(
    u: &accounts::User,
    password: &str,
    permit: &password::Permit<'_>,
    config: &Path,
) -> bool {
    match password::verify(&u.hash, password, permit) {
        Ok(good) => good,
        Err(e) => {
            let reset = shown::shown_for(config, "user reset-password NAME").command;
            error!(user = %u.name, "the stored password of this account cannot be checked: {e:#}; reset it with: {reset}");
            false
        }
    }
}

/// The command that ends an account's wait, for the config file `config`.
fn unlock_command(config: &Path) -> String {
    shown::shown_for(config, "user unlock NAME").command
}

/// Reserve an attempt for `peer` in the password bucket.
pub(in crate::server) fn reserve(
    state: &AppState,
    peer: Option<SocketAddr>,
) -> Result<Reserved, u64> {
    let ip = peer.map_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED), |a| a.ip());
    state
        .login
        .failures
        .lock_recover()
        .reserve(ip, Instant::now())
}

pub(in crate::server) fn refund(state: &AppState, r: Reserved) {
    state.login.failures.lock_recover().refund(r);
}

/// The cookies and redirect of a browser that just signed in to the account `u` (its name,
/// generation and `created` as read): a new session (never the one the browser may have sent),
/// the device cookie renewed or issued (a device of an earlier account of the same name is no
/// device of this one: a new one is issued), 303 to `next` or home. Written before it returns.
fn signed_in_answer(
    state: &AppState,
    headers: &HeaderMap,
    u: &accounts::User,
    next: &str,
    html: bool,
) -> Response {
    let now = accounts::now();
    let user = u.name.as_str();
    if let Some(old) = cookie(headers, cookies::SESSION).and_then(SessionId::from_presented) {
        state.auth.sessions.end(&old, now);
    }
    let device = cookie(headers, cookies::DEVICE)
        .filter(|d| state.auth.devices.record_success(d, user, u.created, now))
        .and_then(accounts::devices::DeviceId::from_presented)
        .unwrap_or_else(|| state.auth.devices.issue(user, u.created, now));
    let session = state.auth.sessions.create(user, u.generation, now);
    let target = if next.is_empty() { "/" } else { next };
    let mut resp = if html {
        see_other(target)
    } else {
        no_store(Json(serde_json::json!({ "success": true, "next": target })).into_response())
    };
    let h = resp.headers_mut();
    let max_age = accounts::sessions::ABSOLUTE_SECS;
    for v in [
        cookies::session_set_cookie(&session, max_age),
        cookies::device_set_cookie(&device),
    ] {
        if let Some(v) = set_cookie(&v) {
            h.append(header::SET_COOKIE, v);
        }
    }
    resp
}

/// `POST /login`: the per-address limit (reserved before anything slow), the account's lockout
/// (or the device cookie that skips its delay), one hash on the blocking pool, then the session
/// and device cookies, or the form again with one generic message. A body that cannot be read,
/// or an empty field, is no attempt.
pub(in crate::server) async fn login_submit(
    State(state): State<Arc<AppState>>,
    peer: Result<ConnectInfo<SocketAddr>, ExtensionRejection>,
    headers: HeaderMap,
    form: Result<Form<LoginForm>, FormRejection>,
) -> Response {
    let peer = peer.ok().map(|c| c.0);
    let (typed, password, next) = form.map_or_else(
        |_| (String::new(), String::new(), String::new()),
        |Form(f)| (f.username, f.password, f.next),
    );
    let next = safe_next(&next).unwrap_or_default().to_string();
    let name = accounts::normalize_name(typed.trim()).ok();
    let answer = Answerer {
        html: wants_html(&headers),
        next: &next,
        shown: name.as_deref().unwrap_or_default(),
    };
    if typed.trim().is_empty() || password.is_empty() {
        return answer.fail(StatusCode::UNAUTHORIZED, WRONG);
    }
    match &*state.auth.users.get() {
        Snapshot::Missing => return to_setup(&headers),
        Snapshot::Broken(why) => return closed(why, &headers),
        Snapshot::Users(_) => {}
    }
    let reserved = match reserve(&state, peer) {
        Ok(r) => r,
        Err(wait) => {
            if let Some(dropped) = REFUSED_WARNS.allow_now() {
                warn!(peer = %who(peer), wait, dropped, "sign-in refused: too many wrong attempts from this address");
            }
            return answer.wait(wait);
        }
    };
    let now = accounts::now();
    // One key per typed name, the same for known and unknown names.
    let key = unknown_key(&typed);
    let device = cookie(&headers, cookies::DEVICE).map(<[u8]>::to_vec);
    // Decided and counted in flight under one lock, with the accounts read inside it: concurrent
    // attempts are judged as if one at a time (`accounts::process::Attempts`).
    let mut account: Option<accounts::User> = None;
    let slot = state
        .auth
        .attempts
        .reserve(&key, device.as_deref(), now, || {
            account = account_now(&state, name.as_deref());
            match &account {
                Some(u) => lockout_base(&state, u, device.as_deref(), now),
                None => (state.auth.unknown.lock_recover().state(&key), None),
            }
        });
    let slot = match (slot, &account) {
        (Ok(slot), _) => slot,
        (Err(secs), Some(u)) => {
            if let Some(dropped) = REFUSED_WARNS.allow_now() {
                warn!(peer = %who(peer), user = %u.name, failures = u.failures, wait = secs, dropped, "sign-in refused: the account waits after failures in a row");
            }
            return answer.wait(secs);
        }
        (Err(secs), None) => {
            if let Some(dropped) = REFUSED_WARNS.allow_now() {
                warn!(peer = %who(peer), wait = secs, dropped, "sign-in refused: an unknown username waits after failures in a row");
            }
            return answer.wait(secs);
        }
    };
    let logins = Arc::clone(&state.login);
    let config = state.config_path.clone();
    let user = account.clone();
    let verified = blocking(move || {
        let hashing = logins.acquire(peer)?;
        logins.hashed.fetch_add(1, Ordering::Relaxed);
        Some(match &user {
            Some(u) => verify_logged(u, &password, &hashing.permit, &config),
            None => password::dummy_verify(&password, &hashing.permit),
        })
    })
    .await;
    let Some(good) = verified else {
        refund(&state, reserved);
        drop(slot);
        if let Some(dropped) = REFUSED_WARNS.allow_now() {
            warn!(peer = %who(peer), dropped, "sign-in not checked: no password-hashing slot came free in time (this address's share, or every slot, stayed busy); answered 503");
        }
        return answer.busy();
    };
    match account {
        Some(u) if good => {
            refund(&state, reserved);
            info!(peer = %who(peer), user = %u.name, "signed in to the web UI");
            let signed_in = u.clone();
            if u.failures > 0 || u.last_failure.is_some() {
                record_later(&state, slot, move |st| {
                    if let Err(e) =
                        accounts::Store::open(st.auth.data_root()).record_success(&u.name)
                    {
                        warn!(user = %u.name, "could not reset the account's failure count: {e:#}");
                    }
                });
            } else {
                drop(slot);
            }
            let html = answer.html;
            let st = Arc::clone(&state);
            blocking(move || signed_in_answer(&st, &headers, &signed_in, &next, html)).await
        }
        Some(u) => {
            // Answered at once; the write follows on its own task, which holds the attempt's slot
            // until it has landed (so the next decision sees it). An unknown name's failure is a
            // memory write, so both answers take the same work before they go out.
            let who = who(peer);
            record_later(&state, slot, move |st| {
                if let Some(d) = &device {
                    st.auth.devices.record_failure(d, &u.name, u.created, now);
                }
                match accounts::Store::open(st.auth.data_root()).record_failure(&u.name, now) {
                    Ok(Some(s)) if s.failures >= lockout::DELAY_AFTER => {
                        let unlock = unlock_command(&st.config_path);
                        warn!(peer = %who, user = %u.name, failures = s.failures, "wrong password; the account now waits before each attempt (`{unlock}` on the server clears it)")
                    }
                    Ok(_) => {
                        warn!(peer = %who, user = %u.name, "wrong password for a web UI account")
                    }
                    Err(e) => {
                        warn!(peer = %who, user = %u.name, "wrong password; the failure could not be saved: {e:#}")
                    }
                }
            });
            answer.fail(StatusCode::UNAUTHORIZED, WRONG)
        }
        None => {
            state.auth.unknown.lock_recover().record_failure(&key, now);
            drop(slot);
            warn!(peer = %who(peer), "sign-in with a username that has no account");
            answer.fail(StatusCode::UNAUTHORIZED, WRONG)
        }
    }
}

/// Write a sign-in's result after answering: `write` on a blocking task of its own, holding
/// `slot` until it is done and the accounts cache is dropped, so the next decision on the name
/// sees the result or still counts the attempt (`Logins::record_delay` first).
fn record_later(
    state: &Arc<AppState>,
    slot: accounts::process::AttemptSlot,
    write: impl FnOnce(&AppState) + Send + 'static,
) {
    let st = Arc::clone(state);
    let delay = state.login.record_delay;
    tokio::task::spawn_blocking(move || {
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
        write(&st);
        st.auth.users.invalidate();
        drop(slot);
    });
}

/// `POST /logout`: the session ends on the server (its cookie stops working everywhere), the
/// session cookie is cleared (the device cookie stays), back to the login page.
pub(in crate::server) async fn logout(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    let id = cookie(&headers, cookies::SESSION).and_then(SessionId::from_presented);
    if let Some(id) = id {
        let user = state.auth.sessions.record(&id).map(|r| r.user);
        let ended = blocking(move || state.auth.sessions.end(&id, accounts::now())).await;
        if ended && let Some(user) = user {
            info!(%user, "signed out of the web UI");
        }
    }
    let mut resp = see_other("/login");
    if let Some(v) = set_cookie(&cookies::cleared(cookies::SESSION)) {
        resp.headers_mut().append(header::SET_COOKIE, v);
    }
    // The browser's HTTP cache of this origin goes too; only the cache: localStorage keeps the
    // theme, the Review page's settings, table sorting and drafts.
    resp.headers_mut().insert(
        header::HeaderName::from_static("clear-site-data"),
        HeaderValue::from_static("\"cache\""),
    );
    resp
}

// ---------------------------------------------------------------------------------------------
// /setup
// ---------------------------------------------------------------------------------------------

/// The first-account page.
#[derive(Template)]
#[template(path = "setup.html")]
struct SetupTemplate {
    page: Page,
    /// The command that prints the code on the server.
    command: ShownCommand,
    /// The command that prints the certificate's fingerprint on the server. The page never shows
    /// a fingerprint itself: one shown by the page proves nothing (a man in the middle would
    /// show its own).
    fingerprint_command: ShownCommand,
    username: String,
    error: Option<String>,
}

impl SetupTemplate {
    /// The page of the service at `place`.
    fn of(place: &CommandPlace<'_>, username: &str, error: Option<String>) -> Self {
        Self {
            page: Page::SIGNED_OUT,
            command: shown::shown(place, "setup-code"),
            fingerprint_command: shown::shown(place, "tls-fingerprint"),
            username: username.to_string(),
            error,
        }
    }
}

fn setup_form(
    state: &AppState,
    status: StatusCode,
    username: &str,
    error: Option<String>,
) -> Response {
    let page = shown::with_place(&state.config_path, |place| {
        SetupTemplate::of(place, username, error)
    });
    no_store((status, render(&page)).into_response())
}

/// `GET /setup`: the form while no accounts exist (a setup code is made if there is none);
/// otherwise to `/login`, or 503 when the accounts file cannot be used.
pub(in crate::server) async fn setup_page(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    let snapshot = state.auth.users.get();
    match &*snapshot {
        Snapshot::Users(_) => return see_other("/login"),
        Snapshot::Broken(why) => return closed(why, &headers),
        Snapshot::Missing => {}
    }
    blocking(move || open_setup(&state)).await
}

/// The form of `GET /setup`, with a setup code made if there is none; to `/login` when an account
/// was made since the caller looked.
fn open_setup(state: &AppState) -> Response {
    match accounts::setup::ensure_code(state.auth.data_root()) {
        Ok(accounts::setup::Ensured::AccountsExist) => return see_other("/login"),
        Ok(_) => {}
        Err(e) => {
            if let Some(dropped) = NO_CODE_WARNS.allow_now() {
                warn!(dropped, "could not make the setup code: {e:#}");
            }
        }
    }
    setup_form(state, StatusCode::OK, "", None)
}

/// The body of `POST /setup`. No `Debug`: it holds the code and the password.
#[derive(serde::Deserialize)]
pub(in crate::server) struct SetupForm {
    #[serde(default)]
    code: String,
    #[serde(default)]
    username: String,
    #[serde(default)]
    password: String,
    #[serde(default)]
    password2: String,
}

/// `POST /setup`: the first account, with the setup code. The per-address limit is reserved
/// first (a wrong code keeps it, like a wrong password), mismatched passwords are refused before
/// anything else, then [`accounts::setup::create_first`] with a hashing permit (it checks the
/// code before the policy and the hash, and again under the lock, so of concurrent setups one
/// wins). Success signs the browser in.
pub(in crate::server) async fn setup_submit(
    State(state): State<Arc<AppState>>,
    peer: Result<ConnectInfo<SocketAddr>, ExtensionRejection>,
    headers: HeaderMap,
    form: Result<Form<SetupForm>, FormRejection>,
) -> Response {
    let peer = peer.ok().map(|c| c.0);
    let html = wants_html(&headers);
    let Ok(Form(f)) = form else {
        return setup_refusal(
            &state,
            html,
            StatusCode::BAD_REQUEST,
            "",
            "The form could not be read; reload the page and try again.",
        );
    };
    let name = accounts::normalize_name(f.username.trim()).ok();
    let shown = name.clone().unwrap_or_default();
    let snapshot = state.auth.users.get();
    match &*snapshot {
        Snapshot::Users(_) => return see_other("/login"),
        Snapshot::Broken(why) => return closed(why, &headers),
        Snapshot::Missing => {}
    }
    let reserved = match reserve(&state, peer) {
        Ok(r) => r,
        Err(wait) => {
            if let Some(dropped) = REFUSED_WARNS.allow_now() {
                warn!(peer = %who(peer), wait, dropped, "setup refused: too many wrong attempts from this address");
            }
            let resp = setup_refusal(
                &state,
                html,
                StatusCode::TOO_MANY_REQUESTS,
                &shown,
                &format!("Too many attempts. Wait {wait} s, then try again."),
            );
            return with_retry_after(resp, wait);
        }
    };
    if f.password != f.password2 {
        refund(&state, reserved);
        return setup_refusal(
            &state,
            html,
            StatusCode::BAD_REQUEST,
            &shown,
            "The two passwords differ; type the same password twice.",
        );
    }
    let logins = Arc::clone(&state.login);
    let st = Arc::clone(&state);
    let root = state.auth.data_root().to_path_buf();
    let typed_name = f.username.trim().to_string();
    let outcome = blocking(move || {
        let hashing = logins.acquire(peer)?;
        let out = accounts::setup::create_first(
            &root,
            &f.code,
            &typed_name,
            &f.password,
            &hashing.permit,
            accounts::now(),
        );
        if !matches!(
            out,
            Err(accounts::setup::SetupError::WrongCode | accounts::setup::SetupError::NoCode)
        ) {
            logins.hashed.fetch_add(1, Ordering::Relaxed);
        }
        st.auth.users.invalidate();
        Some(out)
    })
    .await;
    use accounts::setup::SetupError;
    let Some(outcome) = outcome else {
        refund(&state, reserved);
        let resp = setup_refusal(
            &state,
            html,
            StatusCode::SERVICE_UNAVAILABLE,
            &shown,
            &format!(
                "The server is busy checking other sign-ins. Try again in {BUSY_RETRY_SECS} s."
            ),
        );
        return with_retry_after(resp, BUSY_RETRY_SECS);
    };
    match outcome {
        Ok(user) => {
            refund(&state, reserved);
            info!(peer = %who(peer), user = %user.name, "created the first web UI account with the setup code");
            blocking(move || signed_in_answer(&state, &headers, &user, "", html)).await
        }
        Err(SetupError::WrongCode | SetupError::NoCode) => {
            warn!(peer = %who(peer), "setup refused: wrong setup code");
            setup_refusal(
                &state,
                html,
                StatusCode::UNAUTHORIZED,
                &shown,
                "That is not the setup code. Run the command below on the server and type what it prints.",
            )
        }
        Err(SetupError::AccountsExist) => {
            refund(&state, reserved);
            see_other("/login")
        }
        Err(SetupError::Refused(e)) => {
            refund(&state, reserved);
            setup_refusal(
                &state,
                html,
                StatusCode::BAD_REQUEST,
                &shown,
                &format!("Not created: {e}."),
            )
        }
        Err(SetupError::Other(e)) => {
            refund(&state, reserved);
            error!("the first account could not be created: {e:#}");
            setup_refusal(
                &state,
                html,
                StatusCode::INTERNAL_SERVER_ERROR,
                &shown,
                "The account could not be saved; the server's log says why. Fix that and try again.",
            )
        }
    }
}

/// A refused setup: the form again (browsers) or JSON.
fn setup_refusal(
    state: &AppState,
    html: bool,
    status: StatusCode,
    shown: &str,
    message: &str,
) -> Response {
    if html {
        setup_form(state, status, shown, Some(message.to_string()))
    } else {
        json_refusal(status, message)
    }
}

// ---------------------------------------------------------------------------------------------
// The API token's rotation
// ---------------------------------------------------------------------------------------------

/// `POST /v1/admin-token/rotate` (the Config page's button): replace the API token. For a
/// browser on the server itself only ([`super::super::direct_local`], on top of the sign-in every admin
/// route needs), so a token that leaked cannot be used to lock everyone else out. Neither the page
/// nor the JSON shows the new token.
pub(in crate::server) async fn rotate(
    State(state): State<Arc<AppState>>,
    page: super::super::config_page::PageCtx,
) -> Response {
    if !super::super::direct_local(page.peer, &page.headers) {
        // Bound to one address of this machine, the service never sees a loopback client.
        let bind = state.running().bind_address;
        let open_page = if crate::local_url::local_ip(bind).is_loopback() {
            "open the Config page there (https://localhost:<https port>/config), or "
        } else {
            ""
        };
        return guard::forbidden(
            &page.headers,
            format!(
                "The API token can only be rotated from the server itself: {open_page}run \
                 `blue-onyx-prism admin-token --rotate`."
            ),
        );
    }
    blocking(move || {
        let path = admin_token::path_in(state.auth.data_root());
        let command = admin_token::read_command(&state.config_path).command;
        let html = wants_html(&page.headers);
        let rotated = crate::private_dir::ensure(state.auth.data_root())
            .and_then(|_| admin_token::rotate(&path));
        match rotated {
            Ok(_) => {
                info!(path = %path.display(), "the API token was rotated");
                let msg = format!(
                    "The API token was replaced; the old one stopped working, so scripts and \
                     Prometheus need the new one. Read it on this machine with: {command}"
                );
                if html {
                    return super::super::config_page::token_result(
                        &state,
                        &page,
                        StatusCode::OK,
                        Some(msg),
                        None,
                    );
                }
                Json(serde_json::json!({ "success": true, "message": msg })).into_response()
            }
            Err(e) => {
                warn!("the API token was not rotated: {e:#}");
                let status = StatusCode::INTERNAL_SERVER_ERROR;
                let msg = format!(
                    "Not rotated, the old token still works: {e:#}. Fix that and try again."
                );
                if html {
                    return super::super::config_page::token_result(
                        &state,
                        &page,
                        status,
                        None,
                        Some(msg),
                    );
                }
                json_refusal(status, &msg)
            }
        }
    })
    .await
}

#[cfg(test)]
mod tests;
