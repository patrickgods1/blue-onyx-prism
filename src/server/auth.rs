//! Signing in at the HTTP layer: who is signed in ([`authenticate`]), what a refusal says
//! ([`refused`]), and the sign-in, sign-out and first-account pages (`/login`, `/logout`,
//! `/setup`). The accounts, sessions and device cookies themselves are [`crate::accounts`]; the
//! API token's file is [`crate::admin_token`].
//!
//! Its parts:
//! - `limits`: the limit per address ([`FailureLimit`]) and the hashing permits ([`Logins`]);
//! - `pages`: `/login`, `/logout`, `/setup` and the API token's rotation, with the checks of a
//!   password (address, account, hash) that `server::accounts` shares.
//!
//! This file holds who is signed in, the refusals and headers its parts share, and the markers
//! filled in every page ([`personalize`]).
//!
//! - **Credentials** (HTTPS only: the plain port never reaches an admin route, see
//!   `server::plain_gate`): a session cookie (`__Host-bop_session`, [`crate::accounts::cookies`])
//!   checked against the accounts as last read, or `Authorization: Bearer <API token>` for scripts
//!   and Prometheus. The metrics token ([`crate::admin_token`], `admin-token --metrics`) passes
//!   only on `GET`/`HEAD` of exactly [`METRICS_PATH`] ([`Scope`], decided in `server::admin_only`;
//!   `GET /v1/config` never takes it); anywhere else it is compared with nothing and refused as a
//!   wrong token, counted in the API token's bucket. Nothing else: the
//!   `bop_admin` cookie of earlier versions is ignored (and cleared), and no address, loopback
//!   included, passes without one. A request with `X-Prism-Poll: 1` (a page polling on its own)
//!   does not move the session's idle clock.
//! - **No accounts yet** (`users.json` missing) sends browsers to `/setup`; **a damaged accounts
//!   file** closes sign-in (503) and never reopens setup (fail closed, [`crate::accounts`]).
//!
//! No password, hash, token, session or device id or setup code is in a log line, an answer or an
//! error; an unknown name that was typed is never logged or repeated.

use super::answer::json_error;
use super::guard;
use super::{AppState, blocking, encode_uri_component, wants_html};
use crate::accounts::sessions::Activity;
use crate::accounts::{self, Snapshot, cookies};
use crate::admin_token::{self, AdminToken};
use crate::logthrottle::Throttle;
use crate::sync::LockExt;
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tracing::{debug, warn};

mod limits;
mod pages;

#[cfg(test)]
pub(super) use limits::MAX_FAILURES;
pub(super) use limits::peer_key;
pub(crate) use limits::{FailureLimit, Logins};
pub(super) use pages::{
    LOGIN_BODY_LIMIT, account_now, lockout_base, login_page, login_submit, logout, refund, reserve,
    rotate, setup_page, setup_submit, verify_logged,
};

/// Longest `next` kept: a real admin path with its query is far shorter.
const MAX_NEXT: usize = 2048;
/// `Retry-After` of a 503 for busy hashing.
pub(super) const BUSY_RETRY_SECS: u64 = 2;
/// The request header of a page polling on its own (`PrismPoll` in `assets/live.js`).
pub(crate) const POLL_HEADER: &str = "x-prism-poll";
/// The cookie a page sets before a reload or navigation a poll makes (`PrismPoll.navigate`): a
/// page load carries no header of ours. `__Host-`, so plain HTTP cannot plant it; cleared in the
/// answer it arrives with ([`clear_poll_cookie`]).
pub(crate) const POLL_COOKIE: &str = "__Host-bop_poll";
/// What [`SignedIn::user`] holds for the API token.
pub(crate) const TOKEN_USER: &str = "api-token";
/// What [`SignedIn::user`] holds for the metrics token.
pub(crate) const METRICS_USER: &str = "metrics-token";
/// The one route the metrics token opens.
pub(crate) const METRICS_PATH: &str = "/prometheus";
/// At most one log line per this long for each kind of refusal logged before any hashing
/// (refused tokens, sign-ins refused by a limit, sign-in closed): a guessing client would write
/// one per request.
const WARN_EVERY: Duration = Duration::from_secs(60);
/// The place in `templates/base.html` where the signed-in name goes ([`personalize`]).
pub(super) const USER_MARKER: &str = "<!--bop:user-->";
/// The place in `templates/base.html` (`<html data-tz="...">`) where the configured time zone
/// goes, for the page's scripts ([`personalize`], [`crate::clock::browser_name`]).
pub(super) const TZ_MARKER: &str = "<!--bop:tz-->";
/// The place in `templates/base.html` (`data-tz-abbr="..."`) where the zone's letter abbreviations
/// go ([`crate::clock::Zone::abbreviation_map`]), so `assets/time.js` prints what the server prints.
pub(super) const TZ_ABBR_MARKER: &str = "<!--bop:tzabbr-->";
/// Largest page [`personalize`] rewrites (every page of the UI is far smaller).
const PERSONALIZE_LIMIT: usize = 8 * 1024 * 1024;

/// The wrong-token warnings of this process.
static TOKEN_WARNS: Throttle = Throttle::new(WARN_EVERY);
/// The "the API token cannot be checked" warnings of this process: apart from
/// [`TOKEN_WARNS`], so a scraper's wrong tokens never hide that the token file is unusable.
static UNAVAILABLE_WARNS: Throttle = Throttle::new(WARN_EVERY);
/// The "the metrics token cannot be checked" warnings of this process.
static METRICS_UNAVAILABLE_WARNS: Throttle = Throttle::new(WARN_EVERY);
/// The "sign-in is closed" warnings of this process.
static CLOSED_WARNS: Throttle = Throttle::new(WARN_EVERY);

// ---------------------------------------------------------------------------------------------
// Who is signed in
// ---------------------------------------------------------------------------------------------

/// How a request is signed in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Via {
    /// A web UI session (an account).
    Session,
    /// The API token (`Authorization: Bearer`).
    Token,
    /// The metrics token, on [`METRICS_PATH`] only.
    Metrics,
}

/// What a request may be signed in with besides a session and the API token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Scope {
    /// Any admin route: the metrics token is a wrong token here.
    Admin,
    /// `GET`/`HEAD` [`METRICS_PATH`]: the metrics token passes too.
    Metrics,
}

/// A request extension of every admin request that got through ([`super::admin_only`]): for
/// templates and logs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SignedIn {
    /// The account's name ([`TOKEN_USER`] for the API token, [`METRICS_USER`] for the metrics
    /// token).
    pub(crate) user: String,
    pub(crate) via: Via,
}

/// What came of an API token check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Verdict {
    Valid,
    /// The metrics token, where it is in scope.
    ValidMetrics,
    /// It shows a wrong one.
    Wrong,
    /// Too many wrong ones: wait this many seconds. Not compared.
    Limited(u64),
    /// The token file cannot be used, so nobody passes with a token.
    Unavailable,
}

/// What [`authenticate`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Outcome {
    SignedIn(SignedIn),
    /// No credential, or a session that is not (any more) valid (`stale`: one was shown).
    Anonymous {
        stale: bool,
    },
    /// No accounts exist yet: setup.
    NoAccounts,
    /// The accounts file cannot be used (why, for the log only): nobody signs in.
    Closed(String),
    /// A Bearer token was shown and refused.
    Token(Verdict),
}

/// The Bearer token a request shows. Bytes, so a value that is not text is a wrong token rather
/// than none; an empty value is none.
fn bearer_token(headers: &HeaderMap) -> Option<&[u8]> {
    headers.get_all(header::AUTHORIZATION).iter().find_map(|v| {
        let (scheme, rest) = v.as_bytes().split_at_checked(7)?;
        scheme
            .eq_ignore_ascii_case(b"bearer ")
            .then(|| rest.trim_ascii())
            .filter(|t| !t.is_empty())
    })
}

/// The value of the cookie named exactly `name` over every `Cookie` header.
pub(super) fn cookie<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a [u8]> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .find_map(|v| cookies::value(v.as_bytes(), name))
}

/// Whether the request is a page polling on its own (`X-Prism-Poll: 1`), or the page load a
/// poll made ([`POLL_COOKIE`]).
fn activity(headers: &HeaderMap) -> Activity {
    let poll = headers
        .get(POLL_HEADER)
        .is_some_and(|v| v.as_bytes().trim_ascii() == b"1")
        || cookie(headers, POLL_COOKIE) == Some(b"1");
    if poll { Activity::Poll } else { Activity::User }
}

/// Clear [`POLL_COOKIE`] in `resp` (its request sent it), so only that one load is a poll.
pub(super) fn clear_poll_cookie(resp: &mut Response) {
    if let Some(v) = set_cookie(&format!(
        "{POLL_COOKIE}=; Secure; SameSite=Strict; Path=/; Max-Age=0"
    )) {
        resp.headers_mut().append(header::SET_COOKIE, v);
    }
}

/// `presented` against the API token `api` and the metrics token `metrics` (each when there is
/// one to compare: the caller passes the metrics token only where it is in scope) for `ip`:
/// limit first, then the comparisons and the count under one lock.
fn judge(
    limit: &Mutex<FailureLimit>,
    ip: IpAddr,
    now: Instant,
    api: Option<&AdminToken>,
    metrics: Option<&AdminToken>,
    presented: &[u8],
) -> Verdict {
    let mut limit = limit.lock_recover();
    if let Some(wait) = limit.blocked(ip, now) {
        return Verdict::Limited(wait);
    }
    if api.is_some_and(|t| t.matches(presented)) {
        return Verdict::Valid;
    }
    if metrics.is_some_and(|t| t.matches(presented)) {
        return Verdict::ValidMetrics;
    }
    limit.fail(ip, now);
    Verdict::Wrong
}

pub(super) fn who(peer: Option<SocketAddr>) -> String {
    peer.map_or_else(
        || "unknown".to_string(),
        |a| a.ip().to_canonical().to_string(),
    )
}

/// `presented` against the token files, for `peer`: the API token's, and in `scope`
/// [`Scope::Metrics`] the metrics token's too (a missing metrics token is none; either file
/// unusable leaves the other one working).
async fn token_attempt(
    state: &Arc<AppState>,
    peer: Option<SocketAddr>,
    presented: &[u8],
    scope: Scope,
) -> Verdict {
    let root = state.auth.data_root().to_path_buf();
    let (api, metrics) = blocking(move || {
        let api = admin_token::read(&admin_token::path_in(&root));
        let metrics = (scope == Scope::Metrics)
            .then(|| admin_token::read_if_present(&admin_token::metrics_path_in(&root)));
        (api, metrics)
    })
    .await;
    let metrics = match metrics {
        None | Some(Ok(None)) => None,
        Some(Ok(Some(t))) => Some(t),
        Some(Err(e)) => {
            if let Some(dropped) = METRICS_UNAVAILABLE_WARNS.allow_now() {
                warn!(
                    dropped,
                    "the metrics token cannot be checked, so nobody passes with it: {e:#}"
                );
            }
            None
        }
    };
    let api = match api {
        Ok(t) => Some(t),
        Err(e) => {
            if let Some(dropped) = UNAVAILABLE_WARNS.allow_now() {
                warn!(
                    dropped,
                    "the API token cannot be checked, so nobody passes with it: {e:#}"
                );
            }
            if metrics.is_none() {
                return Verdict::Unavailable;
            }
            None
        }
    };
    let ip = peer.map_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED), |a| a.ip());
    let verdict = judge(
        &state.admin_failures,
        ip,
        Instant::now(),
        api.as_ref(),
        metrics.as_ref(),
        presented,
    );
    if !matches!(verdict, Verdict::Valid | Verdict::ValidMetrics)
        && let Some(dropped) = TOKEN_WARNS.allow_now()
    {
        warn!(peer = %who(peer), ?verdict, dropped, "wrong API token");
    }
    verdict
}

/// Who `headers` sign in as on a route of `scope` (see the module docs). The caller has checked
/// the transport (HTTPS) and the `Host`.
pub(super) async fn authenticate(
    state: &Arc<AppState>,
    peer: Option<SocketAddr>,
    headers: &HeaderMap,
    scope: Scope,
) -> Outcome {
    if let Some(token) = bearer_token(headers) {
        return match token_attempt(state, peer, token, scope).await {
            Verdict::Valid => Outcome::SignedIn(SignedIn {
                user: TOKEN_USER.to_string(),
                via: Via::Token,
            }),
            Verdict::ValidMetrics => Outcome::SignedIn(SignedIn {
                user: METRICS_USER.to_string(),
                via: Via::Metrics,
            }),
            other => Outcome::Token(other),
        };
    }
    let presented = cookie(headers, cookies::SESSION);
    let snapshot = state.auth.users.get();
    let users = match &*snapshot {
        Snapshot::Missing => return Outcome::NoAccounts,
        Snapshot::Broken(why) => return Outcome::Closed(why.clone()),
        Snapshot::Users(u) => u,
    };
    let Some(presented) = presented else {
        return Outcome::Anonymous { stale: false };
    };
    match state
        .auth
        .sessions
        .check(presented, users, accounts::now(), activity(headers))
    {
        Some(valid) => Outcome::SignedIn(SignedIn {
            user: valid.user,
            via: Via::Session,
        }),
        None => Outcome::Anonymous { stale: true },
    }
}

// ---------------------------------------------------------------------------------------------
// Answers
// ---------------------------------------------------------------------------------------------

/// `next` when it is a path on this server: one leading `/`, then printable ASCII with no
/// backslash. Browsers read `\` as `/`, and drop tabs and newlines before they parse a URL, so
/// `/\evil` and `/<tab>/evil` are `//evil`, another host.
pub(super) fn safe_next(next: &str) -> Option<&str> {
    let rest = next.strip_prefix('/')?;
    let local = next.len() <= MAX_NEXT
        && !rest.starts_with('/')
        && next.bytes().all(|b| b.is_ascii_graphic() && b != b'\\');
    local.then_some(next)
}

/// `Cache-Control: no-store` on an answer to someone not signed in (login, setup, refusals and
/// redirects), so no shared cache or back button keeps it.
pub(super) fn no_store(mut resp: Response) -> Response {
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

/// `Cache-Control: no-store` on a signed-in answer that sets no cache policy of its own (`admin_only`):
/// a page or answer behind the sign-in never stays in the browser's cache for the next person at
/// that computer. One that sets its own (the frames' `private, max-age=600`) keeps it.
pub(super) fn no_store_unless_set(mut resp: Response) -> Response {
    if !resp.headers().contains_key(header::CACHE_CONTROL) {
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    }
    resp
}

/// A `Set-Cookie` value (`sensitive`, so it is never logged by a layer that prints headers).
pub(super) fn set_cookie(value: &str) -> Option<HeaderValue> {
    let mut v = HeaderValue::from_str(value).ok()?;
    v.set_sensitive(true);
    Some(v)
}

/// 303 to `location` (a path of ours: printable ASCII, else the home page).
pub(super) fn see_other(location: &str) -> Response {
    let value = HeaderValue::from_str(location).unwrap_or(HeaderValue::from_static("/"));
    no_store((StatusCode::SEE_OTHER, [(header::LOCATION, value)]).into_response())
}

/// Where a refused browser goes: the login page, with the way back. For a GET that is the
/// request itself. Another method cannot be repeated by a redirect (and its path may not take a
/// GET at all), so the way back is the page that sent it: the `Referer`'s path and query, when
/// that page is on this server (its authority is the request's `Host`); else none.
fn login_url(method: &Method, uri: &Uri, headers: &HeaderMap) -> String {
    let back = if matches!(*method, Method::GET | Method::HEAD) {
        uri.path_and_query().map(|p| p.as_str().to_string())
    } else {
        guard::request_host(headers, uri).and_then(|host| guard::referer_on_host(headers, &host))
    };
    match back.as_deref().and_then(safe_next) {
        Some(path) => format!("/login?next={}", encode_uri_component(path)),
        None => "/login".to_string(),
    }
}

/// `status` with the JSON shape of the other refusals.
pub(super) fn json_refusal(status: StatusCode, message: &str) -> Response {
    no_store(json_error(status, message))
}

pub(super) fn with_retry_after(mut resp: Response, secs: u64) -> Response {
    resp.headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from(secs));
    resp
}

fn with_bearer_challenge(mut resp: Response) -> Response {
    resp.headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    resp
}

/// Log that sign-in is closed (throttled), with the reason the operator needs.
pub(super) fn note_closed(why: &str) {
    if let Some(dropped) = CLOSED_WARNS.allow_now() {
        warn!(dropped, "web UI sign-in is closed: {why}");
    }
}

/// The 503 of a damaged accounts file: sign-in is closed (the reason is in the log, not here:
/// it names the file).
fn closed(why: &str, headers: &HeaderMap) -> Response {
    note_closed(why);
    no_store(guard::refused(
        StatusCode::SERVICE_UNAVAILABLE,
        headers,
        "Sign-in is closed",
        "Nobody can sign in right now: the server cannot use its accounts file (it is \
         unreadable, damaged or from a newer version). The server's log says which and what to \
         do; on the server, `blue-onyx-prism user list` shows the same error. Setup does not \
         reopen by itself."
            .to_string(),
    ))
}

/// Browsers to `/setup`, others a JSON 401 that names it.
fn to_setup(headers: &HeaderMap) -> Response {
    if wants_html(headers) {
        return see_other("/setup");
    }
    with_bearer_challenge(json_refusal(
        StatusCode::UNAUTHORIZED,
        "No web UI account exists yet. Open /setup over HTTPS in a browser and create the first \
         account with the setup code that `blue-onyx-prism setup-code` prints on the server (or \
         run `blue-onyx-prism user add NAME` there); scripts can use `Authorization: Bearer \
         <API token>` meanwhile.",
    ))
}

/// The answer to a request [`authenticate`] did not sign in: a browser goes to the login (or
/// setup) page, anything else gets a JSON 401 with `WWW-Authenticate: Bearer`, too many wrong
/// tokens 429, a closed accounts file 503.
pub(super) fn refused(
    outcome: &Outcome,
    method: &Method,
    uri: &Uri,
    headers: &HeaderMap,
    peer: Option<SocketAddr>,
) -> Response {
    let peer = who(peer);
    debug!(%peer, path = %super::guard::path_for_log(uri.path()), ?outcome, "admin route refused");
    match outcome {
        Outcome::SignedIn(_) => see_other("/"),
        Outcome::NoAccounts => to_setup(headers),
        Outcome::Closed(why) => closed(why, headers),
        Outcome::Anonymous { stale } => {
            let mut resp = if wants_html(headers) {
                see_other(&login_url(method, uri, headers))
            } else {
                with_bearer_challenge(json_refusal(
                    StatusCode::UNAUTHORIZED,
                    "Sign in first: open this server's /login page over HTTPS in a browser, or \
                     send `Authorization: Bearer <API token>` (`blue-onyx-prism admin-token` \
                     prints it on the server).",
                ))
            };
            if *stale && let Some(v) = set_cookie(&cookies::cleared(cookies::SESSION)) {
                resp.headers_mut().append(header::SET_COOKIE, v);
            }
            resp
        }
        Outcome::Token(Verdict::Limited(wait)) => with_retry_after(
            no_store(guard::refused(
                StatusCode::TOO_MANY_REQUESTS,
                headers,
                "Too many attempts",
                format!(
                    "Too many wrong API tokens from your address ({peer}). Wait {wait} s, then \
                     try again with the token that `blue-onyx-prism admin-token` prints on the \
                     server."
                ),
            )),
            *wait,
        ),
        Outcome::Token(Verdict::Unavailable) => with_bearer_challenge(json_refusal(
            StatusCode::UNAUTHORIZED,
            "The server cannot read its API token, so nobody passes with one. On the server, \
             check the service's log and run `blue-onyx-prism admin-token`; people can still \
             sign in with an account.",
        )),
        Outcome::Token(_) => with_bearer_challenge(json_refusal(
            StatusCode::UNAUTHORIZED,
            &format!(
                "That API token is wrong (your address: {peer}); it may have been rotated. Run \
                 `blue-onyx-prism admin-token` on the server to read the current one."
            ),
        )),
    }
}

/// Marks a response [`personalize`] has seen, so the router's outer pass ([`fill_zone`]) does
/// not read the page again.
#[derive(Debug, Clone, Copy)]
struct Personalized;

/// `text` with its markers filled: the account name `user` at [`USER_MARKER`] (None leaves the
/// marker, an HTML comment in the header) and `zone` at [`TZ_MARKER`] (inside an attribute, so
/// always replaced, by "" when nothing is left of `zone`). Both are cut to their safe alphabets
/// (names `[a-z0-9._-]`, zones `[A-Za-z0-9_/+:-]`), so nothing needs escaping. None when the
/// page has neither marker.
#[cfg(test)]
pub(super) fn fill_markers(text: &str, user: Option<&str>, zone: &str) -> Option<String> {
    fill_all_markers(text, user, zone, "")
}

/// [`fill_markers`] plus `abbr` at [`TZ_ABBR_MARKER`] (cut to `[A-Za-z0-9+:,-]`).
pub(super) fn fill_all_markers(
    text: &str,
    user: Option<&str>,
    zone: &str,
    abbr: &str,
) -> Option<String> {
    let user = user.filter(|_| text.contains(USER_MARKER));
    let has_zone = text.contains(TZ_MARKER);
    let has_abbr = text.contains(TZ_ABBR_MARKER);
    if user.is_none() && !has_zone && !has_abbr {
        return None;
    }
    let mut page = text.to_string();
    if let Some(user) = user {
        // Account names are [a-z0-9._-] only; filtered anyway.
        let name: String = user
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
            .collect();
        page = page.replacen(USER_MARKER, &name, 1);
    }
    if has_zone {
        let zone: String = zone
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '/' | '+' | ':' | '-'))
            .collect();
        page = page.replacen(TZ_MARKER, &zone, 1);
    }
    if has_abbr {
        let abbr: String = abbr
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | ':' | ',' | '-'))
            .collect();
        page = page.replacen(TZ_ABBR_MARKER, &abbr, 1);
    }
    Some(page)
}

/// Fill an HTML page's markers ([`fill_markers`]): the signed-in `user` (`templates/base.html`'s
/// header) and the process-wide time zone ([`crate::clock::browser_name`]). Other answers, pages
/// over [`PERSONALIZE_LIMIT`] and pages already personalized pass as they are.
pub(super) async fn personalize(resp: Response, user: Option<&str>) -> Response {
    use axum::body::HttpBody as _;
    if resp.extensions().get::<Personalized>().is_some() {
        return resp;
    }
    let html = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("text/html"));
    let small = resp
        .body()
        .size_hint()
        .exact()
        .is_some_and(|n| n <= PERSONALIZE_LIMIT as u64);
    if !html || !small {
        return resp;
    }
    let (mut parts, body) = resp.into_parts();
    parts.extensions.insert(Personalized);
    let Ok(bytes) = axum::body::to_bytes(body, PERSONALIZE_LIMIT).await else {
        return (StatusCode::INTERNAL_SERVER_ERROR, "page could not be read").into_response();
    };
    let text = String::from_utf8_lossy(&bytes);
    match fill_all_markers(
        &text,
        user,
        &crate::clock::browser_name(),
        &crate::clock::abbreviation_map(),
    ) {
        None => Response::from_parts(parts, axum::body::Body::from(bytes)),
        Some(page) => {
            parts.headers.remove(header::CONTENT_LENGTH);
            Response::from_parts(parts, axum::body::Body::from(page))
        }
    }
}

/// The router's outer pass: [`personalize`] without an account name for every page the signed-in
/// path did not fill (sign-in, setup, refusals, 404, the API token's pages), so `data-tz` is
/// never left as a raw marker.
pub(super) async fn fill_zone(resp: Response) -> Response {
    personalize(resp, None).await
}

#[cfg(test)]
mod tests;
