//! The Config page's Accounts card and its routes: list the web UI accounts, add one, remove
//! one, unlock one, change your own password, sign yourself out everywhere.
//!
//! - **Routes** (admin routes, so HTTPS, a session and the CSRF guard come first; bodies of at
//!   most [`super::auth::LOGIN_BODY_LIMIT`]): `POST /v1/accounts/add`, `.../remove`,
//!   `.../unlock`, `.../password`, `.../sign-out-everywhere`.
//! - **Your current password** confirms every one of them ([`reauth`]), checked by the same
//!   machinery as `/login`: the per-address reservation before hashing, the account's attempt
//!   slot and lockout (a device cookie of the account skips only its wait, within the device's
//!   own budget), a hashing permit, and a failure counted against the signed-in account. A wrong
//!   one answers **403**, never 401: a 401 sends the page to `/login` (`assets/live.js`), and
//!   the person is signed in. The API token has no password, so it
//!   cannot use these routes at all (manage accounts with `blue-onyx-prism user ...` on the
//!   server, or sign in).
//! - **Answers:** browsers get the Config page again at the card (`#accounts`) with a notice or
//!   an error and the route's status, after a refused new account with its name as typed (never a
//!   password); other clients JSON (`success`, `message`). Removing your
//!   own account and signing out everywhere end this browser's session too: 303 to `/login`.
//! - **What ends what:** a removed account's sessions and device cookies go at once; a password
//!   change ends every other session of the account (its generation goes up) and gives this
//!   browser a new session id, keeping its device cookie; signing out everywhere bumps the
//!   generation and ends every session of the account, this one included.
//!
//! Every change is logged with who made it and from where; never a password, hash, session or
//! device id. A refusal that costs no hashing (the API token, the address limit, the account's
//! wait, every hashing slot busy) logs at most one line a minute per kind
//! ([`WARN_EVERY`], with the `dropped` count), as a sign-in's do: a client that keeps posting
//! could log thousands a second. A checked wrong password logs one line per attempt (hashing and
//! the limits pace them), and says when the account now waits. Everything is
//! written to the data root the process started with ([`crate::accounts::Auth::data_root`]).

use super::auth::{self, SignedIn, Via};
use super::config_page::{PageCtx, accounts_result};
use super::{AppState, blocking, wants_html};
use crate::accounts::lockout;
use crate::accounts::sessions::{ABSOLUTE_SECS, SessionId};
use crate::accounts::{self, Refused, Snapshot, Store, cookies, password};
use crate::cli::shown::{self, ShownCommand};
use crate::logthrottle::Throttle;
use axum::Json;
use axum::extract::rejection::{ExtensionRejection, FormRejection};
use axum::extract::{ConnectInfo, Extension, Form, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tracing::{error, info, warn};

/// At most one line per this per kind of refusal that costs no hashing (see the module doc).
const WARN_EVERY: Duration = Duration::from_secs(60);
/// "an account change with the API token was refused".
static TOKEN_WARNS: Throttle = Throttle::new(WARN_EVERY);
/// "current password not checked: too many wrong attempts from this address".
static ADDRESS_WARNS: Throttle = Throttle::new(WARN_EVERY);
/// "current password not checked: the account waits after failures in a row".
static WAIT_WARNS: Throttle = Throttle::new(WARN_EVERY);
/// "current password not checked: every password-hashing slot stayed busy".
static BUSY_WARNS: Throttle = Throttle::new(WARN_EVERY);

/// What a wrong current password reads.
const WRONG_CURRENT: &str = "Wrong password: type the password you sign in with as your current \
                             password. Nothing was changed.";
/// What the API token reads on these routes, for the service with the config file at `config`.
fn token_refused(config: &Path) -> String {
    let c = shown::shown_for(config, "user add NAME");
    format!(
        "The API token cannot change accounts: every change is confirmed with the signed-in \
         account's current password, and the token has none. Sign in with an account, or make the \
         change on the server, for example: `{}`. {}",
        c.command, c.note
    )
}

// ---------------------------------------------------------------------------------------------
// The card
// ---------------------------------------------------------------------------------------------

/// One account in the card. Never the hash.
pub(super) struct AccountRow {
    pub(super) name: String,
    pub(super) created: String,
    pub(super) password_changed: String,
    /// "none", "3 in a row", "12 in a row (each attempt waits)", ...
    pub(super) failures: String,
    /// Whether `failures` is worth a colour (some failures).
    pub(super) warn: bool,
    /// The signed-in account.
    pub(super) you: bool,
}

/// The Accounts card of the Config page.
pub(super) struct AccountsPanel {
    pub(super) rows: Vec<AccountRow>,
    /// The accounts file cannot be used (or is missing): why, instead of the list.
    pub(super) closed: Option<String>,
    /// The signed-in account; None with the API token.
    pub(super) me: Option<String>,
    /// Signed in with the API token: the forms are left out.
    pub(super) token: bool,
    /// The username of a refused *Add an account*, shown again as typed. Never a password.
    pub(super) typed_name: String,
    /// The command that resets a forgotten password on the server.
    pub(super) reset_command: ShownCommand,
}

/// `secs` (unix) in the process-wide zone, `YYYY-MM-DD HH:MM PST`.
fn when(secs: u64) -> String {
    crate::clock::zone().display_unix(secs)
}

/// The failures column of `u`.
fn failures_text(u: &accounts::User) -> String {
    if u.failures >= lockout::DELAY_AFTER {
        format!(
            "{} in a row (each attempt waits; unlock it below)",
            u.failures
        )
    } else if u.failures > 0 {
        format!("{} in a row", u.failures)
    } else {
        "none".to_string()
    }
}

impl AccountsPanel {
    /// The card from the accounts as last read, nobody marked "you" yet ([`Self::signed_in`]).
    pub(super) fn of(state: &AppState) -> Self {
        let snapshot = state.auth.users.get();
        let (rows, closed) = match &*snapshot {
            Snapshot::Users(users) => {
                let mut rows: Vec<AccountRow> = users
                    .users
                    .iter()
                    .map(|u| AccountRow {
                        name: u.name.clone(),
                        created: when(u.created),
                        password_changed: when(u.password_changed),
                        failures: failures_text(u),
                        warn: u.failures > 0,
                        you: false,
                    })
                    .collect();
                rows.sort_by(|a, b| a.name.cmp(&b.name));
                (rows, None)
            }
            Snapshot::Missing => (
                Vec::new(),
                Some(
                    "No accounts exist yet: create the first one on the /setup page with the \
                     setup code."
                        .to_string(),
                ),
            ),
            Snapshot::Broken(_) => (
                Vec::new(),
                Some(
                    "The server cannot use its accounts file, so nobody can sign in or change \
                     accounts; the server's log says why and what to do."
                        .to_string(),
                ),
            ),
        };
        Self {
            rows,
            closed,
            me: None,
            token: false,
            typed_name: String::new(),
            reset_command: shown::shown_for(&state.config_path, "user reset-password NAME"),
        }
    }

    /// Mark who is signed in (`signed`): their row says "you", the token gets no forms.
    pub(super) fn signed_in(&mut self, signed: Option<&SignedIn>) {
        let Some(s) = signed else { return };
        if s.via != Via::Session {
            // The API token (the metrics token never reaches an account page).
            self.token = true;
            return;
        }
        for r in &mut self.rows {
            r.you = r.name == s.user;
        }
        self.me = Some(s.user.clone());
    }
}

// ---------------------------------------------------------------------------------------------
// Answers
// ---------------------------------------------------------------------------------------------

/// What every account route knows about its request.
struct Ctx {
    state: Arc<AppState>,
    signed: SignedIn,
    peer: Option<SocketAddr>,
    headers: HeaderMap,
    html: bool,
    /// The username typed in *Add an account* (`add` sets it): a refusal shows it again.
    typed_name: String,
}

impl Ctx {
    /// The request's context, or the refusal of a caller that is not an account (the API
    /// token, or no sign-in at all, which `admin_only` already refuses).
    fn new(
        state: Arc<AppState>,
        signed: Option<Extension<SignedIn>>,
        peer: Result<ConnectInfo<SocketAddr>, ExtensionRejection>,
        headers: HeaderMap,
    ) -> Result<Self, Box<Response>> {
        let html = wants_html(&headers);
        let peer = peer.ok().map(|c| c.0);
        let Some(Extension(signed)) = signed else {
            return Err(Box::new(super::guard::forbidden(
                &headers,
                "Sign in with an account to change accounts.".to_string(),
            )));
        };
        let ctx = Self {
            state,
            signed,
            peer,
            headers,
            html,
            typed_name: String::new(),
        };
        if ctx.signed.via != Via::Session {
            if let Some(dropped) = TOKEN_WARNS.allow_now() {
                warn!(peer = %ctx.who(), dropped, "an account change with the API token was refused");
            }
            return Err(Box::new(super::guard::forbidden(
                &ctx.headers,
                token_refused(&ctx.state.config_path),
            )));
        }
        Ok(ctx)
    }

    fn me(&self) -> &str {
        &self.signed.user
    }

    fn who(&self) -> String {
        auth::who(self.peer)
    }

    /// The Config page at the card (browsers) or JSON, with `status`.
    async fn page(
        &self,
        status: StatusCode,
        message: Option<String>,
        error: Option<String>,
    ) -> Response {
        if !self.html {
            return match (message, error) {
                (_, Some(e)) => auth::json_refusal(status, &e),
                (m, None) => (
                    status,
                    Json(serde_json::json!({ "success": true, "message": m.unwrap_or_default() })),
                )
                    .into_response(),
            };
        }
        let state = Arc::clone(&self.state);
        let page = PageCtx {
            signed: Some(self.signed.clone()),
            peer: self.peer,
            headers: self.headers.clone(),
        };
        let typed = if error.is_some() {
            self.typed_name.clone()
        } else {
            String::new()
        };
        blocking(move || accounts_result(&state, &page, status, message, error, typed)).await
    }

    async fn ok(&self, message: String) -> Response {
        self.page(StatusCode::OK, Some(message), None).await
    }

    async fn fail(&self, status: StatusCode, message: String) -> Response {
        self.page(status, None, Some(message)).await
    }

    /// The answer to a form that could not be read (too large: 413).
    async fn unreadable(&self, rejection: &FormRejection) -> Response {
        self.fail(
            rejection.status(),
            "The form could not be read; reload the page and try again.".to_string(),
        )
        .await
    }

    /// This browser is signed out now (its own account removed, or signed out everywhere):
    /// the session cookie cleared, browsers to `/login`.
    fn signed_out(&self, message: String) -> Response {
        let mut resp = if self.html {
            auth::see_other("/login")
        } else {
            auth::no_store(
                Json(serde_json::json!({
                    "success": true,
                    "message": message,
                    "signed_out": true,
                }))
                .into_response(),
            )
        };
        if let Some(v) = auth::set_cookie(&cookies::cleared(cookies::SESSION)) {
            resp.headers_mut().append(header::SET_COOKIE, v);
        }
        resp
    }

    /// The answer to a [`reauth`] that did not pass.
    async fn denied(&self, d: Denied) -> Response {
        match d {
            Denied::Empty => {
                self.fail(
                    StatusCode::BAD_REQUEST,
                    "Type your current password: every account change asks for it.".to_string(),
                )
                .await
            }
            Denied::Wrong => {
                self.fail(StatusCode::FORBIDDEN, WRONG_CURRENT.to_string())
                    .await
            }
            Denied::Wait(secs) => auth::with_retry_after(
                self.fail(
                    StatusCode::TOO_MANY_REQUESTS,
                    format!("Too many attempts. Wait {secs} s, then try again."),
                )
                .await,
                secs,
            ),
            Denied::Busy => auth::with_retry_after(
                self.fail(
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!(
                        "The server is busy checking other passwords. Try again in {} s.",
                        auth::BUSY_RETRY_SECS
                    ),
                )
                .await,
                auth::BUSY_RETRY_SECS,
            ),
            Denied::Closed(why) => {
                auth::note_closed(&why);
                self.fail(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "The server cannot use its accounts file, so nothing was changed; the \
                     server's log says why and what to do."
                        .to_string(),
                )
                .await
            }
        }
    }

    /// The answer to an account change that failed after the password passed: the store's
    /// refusals as 400 / 409 with their message, anything else 500 (logged).
    async fn change_failed(&self, what: &str, e: &anyhow::Error) -> Response {
        if let Some(r) = e.downcast_ref::<Refused>() {
            let status = match r {
                Refused::NameTaken | Refused::LastAccount => StatusCode::CONFLICT,
                _ => StatusCode::BAD_REQUEST,
            };
            return self.fail(status, format!("{what}: {r}.")).await;
        }
        error!(by = %self.me(), peer = %self.who(), "{what}: {e:#}");
        self.fail(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("{what}: the change could not be saved ({e:#}). Fix that and try again."),
        )
        .await
    }
}

// ---------------------------------------------------------------------------------------------
// Your current password
// ---------------------------------------------------------------------------------------------

/// Why [`reauth`] did not pass.
#[derive(Debug)]
enum Denied {
    /// No current password typed: nothing was counted.
    Empty,
    /// Wrong: counted.
    Wrong,
    /// Too many attempts (the address's or the account's): wait this many seconds.
    Wait(u64),
    /// No hashing permit came in time.
    Busy,
    /// The accounts file cannot be used (why, for the log).
    Closed(String),
}

/// Check `current` as the password of the signed-in account `me`, the way `POST /login` checks
/// one (see the module docs), and run `action` on the blocking pool when it passes, with the
/// hashing permit still held (for a new password's hash) and the attempt's slot taken, so it
/// runs before the account's next attempt is decided.
async fn reauth<T: Send + 'static>(
    ctx: &Ctx,
    current: String,
    action: impl FnOnce(&AppState, &password::Permit<'_>) -> T + Send + 'static,
) -> Result<T, Denied> {
    let state = &ctx.state;
    if current.is_empty() {
        return Err(Denied::Empty);
    }
    match &*state.auth.users.get() {
        Snapshot::Users(_) => {}
        Snapshot::Missing => {
            return Err(Denied::Closed(
                "the accounts file is gone while someone is signed in".to_string(),
            ));
        }
        Snapshot::Broken(why) => return Err(Denied::Closed(why.clone())),
    }
    let me = ctx.me().to_string();
    let who = ctx.who();
    let reserved = match auth::reserve(state, ctx.peer) {
        Ok(r) => r,
        Err(wait) => {
            if let Some(dropped) = ADDRESS_WARNS.allow_now() {
                warn!(peer = %who, user = %me, wait, dropped, "current password not checked: too many wrong attempts from this address");
            }
            return Err(Denied::Wait(wait));
        }
    };
    let now = accounts::now();
    let device = auth::cookie(&ctx.headers, cookies::DEVICE).map(<[u8]>::to_vec);
    let mut account: Option<accounts::User> = None;
    let slot = state
        .auth
        .attempts
        .reserve(&me, device.as_deref(), now, || {
            account = auth::account_now(state, Some(&me));
            match &account {
                Some(u) => auth::lockout_base(state, u, device.as_deref(), now),
                None => (lockout::State::default(), None),
            }
        });
    let slot = match slot {
        Ok(slot) => slot,
        Err(secs) => {
            if let Some(dropped) = WAIT_WARNS.allow_now() {
                warn!(peer = %who, user = %me, wait = secs, dropped, "current password not checked: the account waits after failures in a row");
            }
            return Err(Denied::Wait(secs));
        }
    };
    let Some(user) = account else {
        // Removed meanwhile: its session ends with the next request.
        auth::refund(state, reserved);
        drop(slot);
        return Err(Denied::Wrong);
    };
    let st = Arc::clone(state);
    let peer = ctx.peer;
    blocking(move || {
        let Some(hashing) = st.login.acquire(peer) else {
            auth::refund(&st, reserved);
            drop(slot);
            if let Some(dropped) = BUSY_WARNS.allow_now() {
                warn!(peer = %who, user = %user.name, dropped, "current password not checked: no password-hashing slot came free in time (this address's share, or every slot, stayed busy); answered 503");
            }
            return Err(Denied::Busy);
        };
        st.login.hashed.fetch_add(1, Ordering::Relaxed);
        let permit = &hashing.permit;
        let good = auth::verify_logged(&user, &current, permit, &st.config_path);
        let store = Store::open(st.auth.data_root());
        if good {
            auth::refund(&st, reserved);
            if (user.failures > 0 || user.last_failure.is_some())
                && let Err(e) = store.record_success(&user.name)
            {
                warn!(user = %user.name, "could not reset the account's failure count: {e:#}");
            }
            let out = action(&st, permit);
            st.auth.users.invalidate();
            drop(slot);
            return Ok(out);
        }
        if let Some(d) = &device {
            st.auth.devices.record_failure(d, &user.name, user.created, now);
        }
        match store.record_failure(&user.name, now) {
            Ok(s) => {
                let failures = s.map_or(0, |s| s.failures);
                warn!(peer = %who, user = %user.name, failures, "wrong current password for an account change{}", after_wrong(s.as_ref(), &st.config_path))
            }
            Err(e) => {
                warn!(peer = %who, user = %user.name, "wrong current password for an account change; the failure could not be saved: {e:#}")
            }
        }
        st.auth.users.invalidate();
        drop(slot);
        Err(Denied::Wrong)
    })
    .await
}

/// What the log line of a wrong current password adds about the account once that failure is
/// counted (`state`, None when the account is gone): now waiting before each attempt (extra
/// [14]: an operator who sees it knows `user unlock` is the way out), else nothing.
fn after_wrong(state: Option<&lockout::State>, config: &Path) -> String {
    match state {
        Some(s) if s.failures >= lockout::DELAY_AFTER => {
            let unlock = shown::shown_for(config, "user unlock NAME").command;
            format!(
                "; the account now waits before each attempt (`{unlock}` on the server clears it)"
            )
        }
        _ => String::new(),
    }
}

/// The accounts as last read, when they can be used.
fn users(state: &AppState) -> Option<accounts::Users> {
    match &*state.auth.users.get() {
        Snapshot::Users(u) => Some(u.clone()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------------------------------

/// The body of `POST /v1/accounts/add`. No `Debug`: it holds passwords.
#[derive(serde::Deserialize)]
pub(super) struct AddForm {
    #[serde(default)]
    name: String,
    #[serde(default)]
    password: String,
    #[serde(default)]
    password2: String,
    #[serde(default)]
    current: String,
}

/// `POST /v1/accounts/add`: a new account `name` with `password` (twice), confirmed with
/// the signed-in account's `current` password. The name and the policy are checked before the
/// current password, so a typo costs no attempt.
pub(super) async fn add(
    State(state): State<Arc<AppState>>,
    signed: Option<Extension<SignedIn>>,
    peer: Result<ConnectInfo<SocketAddr>, ExtensionRejection>,
    headers: HeaderMap,
    form: Result<Form<AddForm>, FormRejection>,
) -> Response {
    let mut ctx = match Ctx::new(state, signed, peer, headers) {
        Ok(c) => c,
        Err(resp) => return *resp,
    };
    let f = match form {
        Ok(Form(f)) => f,
        Err(e) => return ctx.unreadable(&e).await,
    };
    // As long as the field allows.
    ctx.typed_name = f.name.chars().take(accounts::NAME_MAX).collect();
    let name = match accounts::normalize_name(f.name.trim()) {
        Ok(n) => n,
        Err(e) => {
            return ctx
                .fail(StatusCode::BAD_REQUEST, format!("Not added: {e}."))
                .await;
        }
    };
    if users(&ctx.state).is_some_and(|u| u.get(&name).is_some()) {
        return ctx
            .fail(
                StatusCode::CONFLICT,
                format!("Not added: {}.", Refused::NameTaken),
            )
            .await;
    }
    if f.password != f.password2 {
        return ctx
            .fail(
                StatusCode::BAD_REQUEST,
                "Not added: the two new passwords differ; type the same password twice."
                    .to_string(),
            )
            .await;
    }
    if let Err(e) = password::check(&f.password, &name) {
        return ctx
            .fail(StatusCode::BAD_REQUEST, format!("Not added: {e}."))
            .await;
    }
    let new = f.password;
    let n = name.clone();
    let done = reauth(&ctx, f.current, move |st, permit| {
        Store::open(st.auth.data_root()).add(&n, &new, permit, accounts::now())
    })
    .await;
    match done {
        Err(d) => ctx.denied(d).await,
        Ok(Err(e)) => ctx.change_failed("Not added", &e).await,
        Ok(Ok(user)) => {
            info!(by = %ctx.me(), peer = %ctx.who(), account = %user.name, "web UI account added");
            ctx.ok(format!(
                "Added the account {}. It can sign in now and do everything you can.",
                user.name
            ))
            .await
        }
    }
}

/// The body of `POST /v1/accounts/remove` and `.../unlock`. No `Debug`.
#[derive(serde::Deserialize)]
pub(super) struct TargetForm {
    #[serde(default)]
    name: String,
    #[serde(default)]
    current: String,
}

/// The account `typed` names among the accounts, or the answer that it does not.
async fn target(ctx: &Ctx, typed: &str, what: &str) -> Result<String, Box<Response>> {
    let known = accounts::normalize_name(typed.trim())
        .ok()
        .filter(|n| users(&ctx.state).is_some_and(|u| u.get(n).is_some()));
    match known {
        Some(n) => Ok(n),
        None => Err(Box::new(
            ctx.fail(
                StatusCode::BAD_REQUEST,
                format!("{what}: choose one of the accounts in the list."),
            )
            .await,
        )),
    }
}

/// `POST /v1/accounts/remove`: remove the account `name` (never the last one), confirmed
/// with the signed-in account's `current` password; its sessions and device cookies end at once.
/// Removing your own account signs this browser out.
pub(super) async fn remove(
    State(state): State<Arc<AppState>>,
    signed: Option<Extension<SignedIn>>,
    peer: Result<ConnectInfo<SocketAddr>, ExtensionRejection>,
    headers: HeaderMap,
    form: Result<Form<TargetForm>, FormRejection>,
) -> Response {
    let ctx = match Ctx::new(state, signed, peer, headers) {
        Ok(c) => c,
        Err(resp) => return *resp,
    };
    let f = match form {
        Ok(Form(f)) => f,
        Err(e) => return ctx.unreadable(&e).await,
    };
    let name = match target(&ctx, &f.name, "Not removed").await {
        Ok(n) => n,
        Err(resp) => return *resp,
    };
    if users(&ctx.state).is_some_and(|u| u.users.len() <= 1) {
        return ctx
            .fail(
                StatusCode::CONFLICT,
                format!("Not removed: {}.", Refused::LastAccount),
            )
            .await;
    }
    let n = name.clone();
    let done = reauth(&ctx, f.current, move |st, _permit| {
        Store::open(st.auth.data_root()).remove(&n)?;
        let now = accounts::now();
        let sessions = st.auth.sessions.end_user(&n, now);
        let devices = st.auth.devices.forget_user(&n, now);
        Ok::<_, anyhow::Error>((sessions, devices))
    })
    .await;
    match done {
        Err(d) => ctx.denied(d).await,
        Ok(Err(e)) => ctx.change_failed("Not removed", &e).await,
        Ok(Ok((sessions, devices))) => {
            info!(by = %ctx.me(), peer = %ctx.who(), account = %name, sessions, devices, "web UI account removed");
            if name == ctx.me() {
                return ctx.signed_out(format!(
                    "Removed your own account {name}; this browser is signed out."
                ));
            }
            ctx.ok(format!(
                "Removed the account {name}; its sessions ended ({sessions} signed out)."
            ))
            .await
        }
    }
}

/// `POST /v1/accounts/unlock`: clear the wrong-password count (and so the wait) of the
/// account `name`, confirmed with the signed-in account's `current` password.
pub(super) async fn unlock(
    State(state): State<Arc<AppState>>,
    signed: Option<Extension<SignedIn>>,
    peer: Result<ConnectInfo<SocketAddr>, ExtensionRejection>,
    headers: HeaderMap,
    form: Result<Form<TargetForm>, FormRejection>,
) -> Response {
    let ctx = match Ctx::new(state, signed, peer, headers) {
        Ok(c) => c,
        Err(resp) => return *resp,
    };
    let f = match form {
        Ok(Form(f)) => f,
        Err(e) => return ctx.unreadable(&e).await,
    };
    let name = match target(&ctx, &f.name, "Not unlocked").await {
        Ok(n) => n,
        Err(resp) => return *resp,
    };
    let n = name.clone();
    let done = reauth(&ctx, f.current, move |st, _permit| {
        Store::open(st.auth.data_root()).unlock(&n)
    })
    .await;
    match done {
        Err(d) => ctx.denied(d).await,
        Ok(Err(e)) => ctx.change_failed("Not unlocked", &e).await,
        Ok(Ok(_)) => {
            info!(by = %ctx.me(), peer = %ctx.who(), account = %name, "web UI account unlocked");
            ctx.ok(format!(
                "Unlocked the account {name}: its wrong passwords are forgotten and it can sign \
                 in again."
            ))
            .await
        }
    }
}

/// The body of `POST /v1/accounts/password`. No `Debug`.
#[derive(serde::Deserialize)]
pub(super) struct PasswordForm {
    #[serde(default)]
    current: String,
    #[serde(default)]
    password: String,
    #[serde(default)]
    password2: String,
}

/// `POST /v1/accounts/password`: the signed-in account's new `password` (twice), confirmed
/// with its `current` one. Every other session of the account ends; this browser stays signed
/// in under a new session id (its device cookie stays).
pub(super) async fn change_password(
    State(state): State<Arc<AppState>>,
    signed: Option<Extension<SignedIn>>,
    peer: Result<ConnectInfo<SocketAddr>, ExtensionRejection>,
    headers: HeaderMap,
    form: Result<Form<PasswordForm>, FormRejection>,
) -> Response {
    let ctx = match Ctx::new(state, signed, peer, headers) {
        Ok(c) => c,
        Err(resp) => return *resp,
    };
    let f = match form {
        Ok(Form(f)) => f,
        Err(e) => return ctx.unreadable(&e).await,
    };
    if f.password != f.password2 {
        return ctx
            .fail(
                StatusCode::BAD_REQUEST,
                "Not changed: the two new passwords differ; type the same password twice."
                    .to_string(),
            )
            .await;
    }
    if let Err(e) = password::check(&f.password, ctx.me()) {
        return ctx
            .fail(StatusCode::BAD_REQUEST, format!("Not changed: {e}."))
            .await;
    }
    let me = ctx.me().to_string();
    let current_session =
        auth::cookie(&ctx.headers, cookies::SESSION).and_then(SessionId::from_presented);
    let new = f.password;
    let done = reauth(&ctx, f.current, move |st, permit| {
        let now = accounts::now();
        let user = Store::open(st.auth.data_root()).set_password(&me, &new, permit, now)?;
        let sessions = &st.auth.sessions;
        // This session moves to the new generation and gets a new id; the others end. A request
        // of this browser that saw the new file first may have ended it already: then it starts
        // afresh (the password was just shown, as at a sign-in).
        let kept = current_session.and_then(|cur| {
            sessions
                .end_all_except(&me, &cur, user.generation, now)
                .then(|| sessions.rotate(&cur, now))
                .flatten()
        });
        let session = kept.unwrap_or_else(|| {
            sessions.end_user(&me, now);
            sessions.create(&me, user.generation, now)
        });
        let max_age = sessions.record(&session).map_or(ABSOLUTE_SECS, |r| {
            r.created
                .saturating_add(ABSOLUTE_SECS)
                .saturating_sub(now)
                .max(1)
        });
        Ok::<_, anyhow::Error>(cookies::session_set_cookie(&session, max_age))
    })
    .await;
    match done {
        Err(d) => ctx.denied(d).await,
        Ok(Err(e)) => ctx.change_failed("Not changed", &e).await,
        Ok(Ok(set_cookie)) => {
            info!(by = %ctx.me(), peer = %ctx.who(), "web UI password changed; the account's other sessions ended");
            let mut resp = ctx
                .ok(
                    "Your password was changed. Every other browser signed in to your account \
                     was signed out; this one stays signed in."
                        .to_string(),
                )
                .await;
            if let Some(v) = auth::set_cookie(&set_cookie) {
                resp.headers_mut().append(header::SET_COOKIE, v);
            }
            auth::no_store(resp)
        }
    }
}

/// The body of `POST /v1/accounts/sign-out-everywhere`. No `Debug`.
#[derive(serde::Deserialize)]
pub(super) struct CurrentForm {
    #[serde(default)]
    current: String,
}

/// `POST /v1/accounts/sign-out-everywhere`: end every session of the signed-in account,
/// this one included (its generation goes up, so a session another process or a copy of the
/// file holds ends too), confirmed with its `current` password.
pub(super) async fn sign_out_everywhere(
    State(state): State<Arc<AppState>>,
    signed: Option<Extension<SignedIn>>,
    peer: Result<ConnectInfo<SocketAddr>, ExtensionRejection>,
    headers: HeaderMap,
    form: Result<Form<CurrentForm>, FormRejection>,
) -> Response {
    let ctx = match Ctx::new(state, signed, peer, headers) {
        Ok(c) => c,
        Err(resp) => return *resp,
    };
    let f = match form {
        Ok(Form(f)) => f,
        Err(e) => return ctx.unreadable(&e).await,
    };
    let me = ctx.me().to_string();
    let done = reauth(&ctx, f.current, move |st, _permit| {
        Store::open(st.auth.data_root()).bump_generation(&me)?;
        Ok::<_, anyhow::Error>(st.auth.sessions.end_user(&me, accounts::now()))
    })
    .await;
    match done {
        Err(d) => ctx.denied(d).await,
        Ok(Err(e)) => ctx.change_failed("Not signed out", &e).await,
        Ok(Ok(sessions)) => {
            info!(by = %ctx.me(), peer = %ctx.who(), sessions, "web UI account signed out everywhere");
            ctx.signed_out(format!(
                "Signed out everywhere: {sessions} session(s) ended, this one included."
            ))
        }
    }
}

#[cfg(test)]
mod tests;
