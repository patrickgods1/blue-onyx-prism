//! Signing in at the HTTP layer: who is signed in ([`authenticate`]), what a refusal says
//! ([`refused`]), and the sign-in, sign-out and first-account pages (`/login`, `/logout`,
//! `/setup`). The accounts, sessions and device cookies themselves are [`crate::accounts`]; the
//! API token's file is [`crate::admin_token`].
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
//! - **Per address** ([`FailureLimit`]): at most [`MAX_FAILURES`] wrong attempts a [`WINDOW`],
//!   then 429 with `Retry-After`; an IPv6 /64 whose failures come from [`NET_MIN_ADDRESSES`]
//!   addresses or more also meets [`NET_MAX_FAILURES`] (passwords and setup codes only). A
//!   password or setup-code attempt reserves its slot under the lock *before* hashing ([`FailureLimit::reserve`]) and gets it back on
//!   success, so concurrent guesses cannot pass the limit. Bearer failures count in a bucket of
//!   their own (`AppState::admin_failures`, per address only), so a misconfigured scraper never
//!   blocks a person's sign-in from the same address.
//! - **Per account** ([`crate::accounts::lockout`]): after 10 failures in a row a doubling wait,
//!   15 minutes from 20 on, never disabling; names without an account get the same answers
//!   ([`crate::accounts::Auth`] `unknown`). A browser with a device cookie of that account skips
//!   the wait until that device has 10 failures of its own (in flight included,
//!   `accounts::process::Attempts`; never the per-address limit). Every refusal reads like a
//!   wrong password (the 429s say how long to wait); the log says which it was. Refusals decided
//!   before any hashing (these limits, busy hashing, wrong or unreadable API tokens, closed
//!   sign-in) log at most one line a minute per kind ([`WARN_EVERY`], with the `dropped` count);
//!   a checked password logs every attempt.
//! - **Hashing** takes a permit of the process's semaphore ([`Logins::hashing`]) within
//!   [`HASH_WAIT`], else 503 with `Retry-After`, and runs on the blocking pool. One address
//!   holds or waits for at most all permits but one ([`Logins::per_address`]; one more of it
//!   waits for its turn within the same [`HASH_WAIT`], then the same 503), so it cannot take
//!   every slot from everyone else.
//!
//! No password, hash, token, session or device id or setup code is in a log line, an answer or an
//! error; an unknown name that was typed is never logged or repeated.

use super::answer::json_error;
use super::guard;
use super::{AppState, blocking, encode_uri_component, render, wants_html};
use crate::accounts::sessions::{Activity, SessionId};
use crate::accounts::{self, Snapshot, cookies, lockout, password};
use crate::admin_token::{self, AdminToken};
use crate::cli::shown::{self, CommandPlace, ShownCommand};
use crate::logthrottle::Throttle;
use crate::server::page::Page;
use crate::sync::LockExt;
use askama::Template;
use axum::Json;
use axum::extract::rejection::{ExtensionRejection, FormRejection, QueryRejection};
use axum::extract::{ConnectInfo, Form, Query, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use std::collections::{HashMap, VecDeque};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};
use tracing::{debug, error, info, warn};

/// Wrong attempts one address may make in [`WINDOW`] (per bucket).
pub(crate) const MAX_FAILURES: usize = 5;
/// Wrong passwords and setup codes all addresses of one IPv6 /64 together may make in [`WINDOW`],
/// counted only once [`NET_MIN_ADDRESSES`] of its addresses are among them (see [`FailureLimit`]).
pub(crate) const NET_MAX_FAILURES: usize = 10;
/// Distinct addresses of one IPv6 /64 among its recent failures before [`NET_MAX_FAILURES`]
/// applies. One host that picks a new address of its prefix for every guess (privacy addresses,
/// any of 2^64) shows up as many addresses at once; a LAN's hosts each mistyping a password
/// within the same minute, four of them, practically never. Below it the /64 adds nothing to
/// the per-address limit, so one host at its limit never blocks its neighbours.
pub(crate) const NET_MIN_ADDRESSES: usize = 4;
/// Failures the /64 tier keeps per /64: one more than [`NET_MIN_ADDRESSES`] - 1 addresses can
/// make at [`MAX_FAILURES`] each, so the kept failures of a window always show the fourth
/// address. Keeping only [`NET_MAX_FAILURES`] would let a host rotate in runs of five (A x5,
/// B x5, C x5, ...): no ten kept failures would ever come from four addresses.
pub(crate) const NET_RETAIN: usize = (NET_MIN_ADDRESSES - 1) * MAX_FAILURES + 1;
const _: () =
    assert!(NET_RETAIN > (NET_MIN_ADDRESSES - 1) * MAX_FAILURES && NET_RETAIN >= NET_MAX_FAILURES);
/// How long a wrong attempt counts.
pub(crate) const WINDOW: Duration = Duration::from_secs(60);
/// Peers [`FailureLimit`] remembers.
pub(crate) const MAX_PEERS: usize = 1024;
/// Longest `next` kept: a real admin path with its query is far shorter.
const MAX_NEXT: usize = 2048;
/// `POST /login` and `POST /setup` bodies: a few short fields, urlencoded.
pub(super) const LOGIN_BODY_LIMIT: usize = 4 * 1024;
/// Longest wait for a hashing permit before answering 503.
pub(crate) const HASH_WAIT: Duration = Duration::from_secs(2);
/// `Retry-After` of a 503 for busy hashing.
pub(super) const BUSY_RETRY_SECS: u64 = 2;
/// The request header of a page polling on its own (`PrismPoll` in `assets/live.js`).
pub(crate) const POLL_HEADER: &str = "x-prism-poll";
/// The cookie a page sets before a reload or navigation a poll makes (`PrismPoll.navigate`): a
/// page load carries no header of ours. `__Host-`, so plain HTTP cannot plant it; cleared in the
/// answer it arrives with ([`clear_poll_cookie`]).
pub(crate) const POLL_COOKIE: &str = "__Host-bop_poll";
/// What every refused sign-in reads.
const WRONG: &str = "Wrong username or password.";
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
/// Sign-in and setup attempts refused before any hashing (a limit of the address, the account
/// or the name, every hashing slot busy): each costs microseconds, so a
/// locked-out client could log thousands a second. The warnings after a password was checked
/// stay one per attempt: hashing and the per-address limit already pace them.
static REFUSED_WARNS: Throttle = Throttle::new(WARN_EVERY);

/// The prefix key of `ip`: an IPv4 address (also one mapped into IPv6) as it is, an IPv6 address
/// by its /64. One host can pick any of the 2^64 addresses of its prefix (privacy addresses), so
/// the connection caps count by it, and [`FailureLimit`] by it too once a /64 shows several
/// addresses (link-local ones excepted, [`net_key`]).
pub(crate) fn peer_key(ip: IpAddr) -> IpAddr {
    match ip.to_canonical() {
        IpAddr::V6(v6) => {
            let prefix = u128::from(v6) & !(u128::from(u64::MAX));
            IpAddr::V6(std::net::Ipv6Addr::from(prefix))
        }
        v4 => v4,
    }
}

/// Recent wrong attempts, oldest first (with the address each came from), in two tiers: per exact
/// address (IPv4, IPv6 /128; [`MAX_FAILURES`]) and, for IPv6 other than link-local, per /64
/// ([`peer_key`]). The /64 tier keeps its last [`NET_RETAIN`] failures and refuses when those
/// in the window are [`NET_MAX_FAILURES`] or more and come from at least [`NET_MIN_ADDRESSES`]
/// addresses (so at most [`NET_RETAIN`] guesses a [`WINDOW`] from one /64): one address
/// is limited by itself, so one IPv6 host at its limit does not block its neighbours, and one
/// that rotates through addresses of its prefix meets the /64 cap after a few. Link-local
/// addresses (`fe80::/10`) are counted per address only: every host of a link shares
/// `fe80::/64`, so grouping them would let one neighbour block all. The API token's bucket
/// ([`Self::per_address`]) has no /64 tier: a 256-bit token cannot be guessed, the limit only
/// keeps a wrong scraper from filling the log, and it must not block a correct one beside it.
/// Both tiers are checked and counted under one lock. Bounded: at most [`MAX_PEERS`] keys per
/// tier (the one whose last failure is oldest goes), each with at most [`MAX_FAILURES`] or
/// [`NET_RETAIN`] entries. Every method takes the time, so the tests need no sleep.
#[derive(Debug)]
pub(crate) struct FailureLimit {
    peers: Tier,
    /// None: per address only ([`Self::per_address`]).
    nets: Option<Tier>,
}

/// One tier of [`FailureLimit`]: the failures of each key, oldest first, with their address.
type Tier = HashMap<IpAddr, VecDeque<(Instant, IpAddr)>>;

impl Default for FailureLimit {
    /// Both tiers: the passwords' and setup codes' limit.
    fn default() -> Self {
        Self {
            peers: Tier::new(),
            nets: Some(Tier::new()),
        }
    }
}

/// An attempt [`FailureLimit::reserve`] counted in advance: give it back with
/// [`FailureLimit::refund`] when the attempt succeeded (or never happened).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub(crate) struct Reserved {
    ip: IpAddr,
    at: Instant,
}

/// The exact address `ip` counts under (an IPv4 address mapped into IPv6 is IPv4).
fn exact_key(ip: IpAddr) -> IpAddr {
    ip.to_canonical()
}

/// The /64 `ip` also counts under: IPv6 only, never a link-local address (see [`FailureLimit`]).
fn net_key(ip: IpAddr) -> Option<IpAddr> {
    match ip.to_canonical() {
        IpAddr::V6(v6) if v6.segments()[0] & 0xffc0 != 0xfe80 => Some(peer_key(ip)),
        _ => None,
    }
}

/// One tier: seconds until `key` may try again under `max` failures a [`WINDOW`] from at least
/// `min_addresses` distinct addresses, counted over every failure the tier keeps for it.
fn tier_blocked(
    map: &mut Tier,
    key: IpAddr,
    max: usize,
    min_addresses: usize,
    now: Instant,
) -> Option<u64> {
    let times = map.get_mut(&key)?;
    while times
        .front()
        .is_some_and(|(t, _)| now.saturating_duration_since(*t) >= WINDOW)
    {
        times.pop_front();
    }
    let Some((oldest, _)) = times.front().copied() else {
        map.remove(&key);
        return None;
    };
    if times.len() < max {
        return None;
    }
    if min_addresses > 1 {
        let mut seen: Vec<IpAddr> = Vec::with_capacity(min_addresses);
        for (_, ip) in times.iter() {
            if !seen.contains(ip) {
                seen.push(*ip);
                if seen.len() >= min_addresses {
                    break;
                }
            }
        }
        if seen.len() < min_addresses {
            return None;
        }
    }
    // The wait ends when enough of the oldest have left the window (fewer than `max` remain).
    let decisive = times.get(times.len() - max).map_or(oldest, |(t, _)| *t);
    let left = WINDOW.saturating_sub(now.saturating_duration_since(decisive));
    Some(left.as_secs() + u64::from(left.subsec_nanos() > 0))
}

/// One tier: one more failure of `key`, from `ip`; the tier keeps the last `retain` of them.
fn tier_fail(map: &mut Tier, key: IpAddr, ip: IpAddr, retain: usize, now: Instant) {
    if !map.contains_key(&key) && map.len() >= MAX_PEERS {
        map.retain(|_, times| {
            times
                .back()
                .is_some_and(|(t, _)| now.saturating_duration_since(*t) < WINDOW)
        });
        if map.len() >= MAX_PEERS {
            let oldest = map
                .iter()
                .min_by_key(|(_, times)| times.back().map(|(t, _)| *t))
                .map(|(ip, _)| *ip);
            if let Some(ip) = oldest {
                map.remove(&ip);
            }
        }
    }
    let times = map.entry(key).or_default();
    times.push_back((now, ip));
    while times.len() > retain {
        times.pop_front();
    }
}

/// One tier: take back the failure of `key` from `ip` made at `at`.
fn tier_refund(map: &mut Tier, key: IpAddr, ip: IpAddr, at: Instant) {
    if let Some(times) = map.get_mut(&key) {
        if let Some(i) = times.iter().rposition(|e| *e == (at, ip)) {
            times.remove(i);
        }
        if times.is_empty() {
            map.remove(&key);
        }
    }
}

impl FailureLimit {
    /// Per address only, no /64 tier: the API token's bucket (see the type's docs).
    pub(crate) fn per_address() -> Self {
        Self {
            peers: Tier::new(),
            nets: None,
        }
    }

    /// The /64 tier and key `ip` also counts under, if any.
    fn net(&mut self, ip: IpAddr) -> Option<(&mut Tier, IpAddr)> {
        Some((self.nets.as_mut()?, net_key(ip)?))
    }

    /// Seconds (rounded up, at least 1) until `ip` may try again; `None` when it may now.
    fn blocked(&mut self, ip: IpAddr, now: Instant) -> Option<u64> {
        let exact = tier_blocked(&mut self.peers, exact_key(ip), MAX_FAILURES, 1, now);
        let net = self
            .net(ip)
            .and_then(|(tier, k)| tier_blocked(tier, k, NET_MAX_FAILURES, NET_MIN_ADDRESSES, now));
        exact.max(net)
    }

    /// One more wrong attempt from `ip`.
    fn fail(&mut self, ip: IpAddr, now: Instant) {
        let exact = exact_key(ip);
        tier_fail(&mut self.peers, exact, exact, MAX_FAILURES, now);
        if let Some((tier, k)) = self.net(ip) {
            tier_fail(tier, k, exact, NET_RETAIN, now);
        }
    }

    /// Check and count in one step: `Err(seconds to wait)` when `ip` is over either limit, else
    /// the attempt counts as a failure in both tiers from now on until it is
    /// [refunded](Self::refund). Callers do this under the lock before any slow work, so
    /// concurrent attempts cannot pass the limits.
    pub(crate) fn reserve(&mut self, ip: IpAddr, now: Instant) -> Result<Reserved, u64> {
        if let Some(wait) = self.blocked(ip, now) {
            return Err(wait);
        }
        self.fail(ip, now);
        Ok(Reserved { ip, at: now })
    }

    /// Give back a [`Self::reserve`]d attempt (it succeeded): one entry with its time goes, in
    /// both tiers.
    pub(crate) fn refund(&mut self, r: Reserved) {
        let exact = exact_key(r.ip);
        tier_refund(&mut self.peers, exact, exact, r.at);
        if let Some((tier, k)) = self.net(r.ip) {
            tier_refund(tier, k, exact, r.at);
        }
    }

    #[cfg(test)]
    fn peers(&self) -> usize {
        self.peers.len()
    }

    /// Attempts counted for the exact address `ip` now (tests).
    #[cfg(test)]
    pub(crate) fn count(&self, ip: IpAddr) -> usize {
        self.peers.get(&exact_key(ip)).map_or(0, VecDeque::len)
    }

    /// Make every failure `by` older.
    #[cfg(test)]
    pub(crate) fn age(&mut self, by: Duration) {
        for (t, _) in self
            .peers
            .values_mut()
            .chain(self.nets.iter_mut().flat_map(|n| n.values_mut()))
            .flatten()
        {
            *t = t.checked_sub(by).unwrap();
        }
    }
}

/// The sign-in guards of the process (one for every generation, like `admin_failures`): the
/// per-address limit of passwords and setup codes, the hashing semaphore, how long a request
/// waits for it and the permits each address holds or waits for ([`Self::acquire`]), how many
/// hashes ran (a counter for tests and diagnostics), and a pause before a sign-in's result is
/// written (zero; tests make the write slow to show nobody waits for it).
#[derive(Debug)]
pub(crate) struct Logins {
    pub(crate) failures: Mutex<FailureLimit>,
    pub(crate) hashing: &'static password::Semaphore,
    pub(crate) hash_wait: Duration,
    pub(crate) hashed: AtomicU64,
    pub(crate) record_delay: Duration,
    /// Attempts per address holding or waiting for a hashing permit; an entry exists only while
    /// one does (so at most one per request in flight).
    hashers: Mutex<HashMap<IpAddr, usize>>,
    /// Notified when an attempt leaves [`Self::hashers`]: an attempt over its address's share
    /// waits on it for its turn.
    turn: Condvar,
}

impl Default for Logins {
    fn default() -> Self {
        Self {
            failures: Mutex::default(),
            hashing: password::semaphore(),
            hash_wait: HASH_WAIT,
            hashed: AtomicU64::new(0),
            record_delay: Duration::ZERO,
            hashers: Mutex::default(),
            turn: Condvar::new(),
        }
    }
}

/// A hashing permit and its address's share of them ([`Logins::acquire`]); dropping it gives
/// both back.
pub(crate) struct Hashing<'a> {
    pub(crate) permit: password::Permit<'a>,
    _hold: AddressHold<'a>,
}

/// One attempt of an address in [`Logins::hashers`].
struct AddressHold<'a> {
    logins: &'a Logins,
    ip: IpAddr,
}

impl Drop for AddressHold<'_> {
    fn drop(&mut self) {
        let mut map = self.logins.hashers.lock_recover();
        if let Some(n) = map.get_mut(&self.ip) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                map.remove(&self.ip);
            }
        }
        drop(map);
        self.logins.turn.notify_all();
    }
}

impl Logins {
    /// Permits one address may hold or wait for at once: all but one, so one address (one
    /// script sending sign-ins side by side) never holds every hashing slot and someone else
    /// can still sign in; one when there is a single permit (a machine of three physical cores
    /// or fewer, `password::permits_for`: nothing can be left over there). Addresses count one
    /// by one, an IPv6 /64 is not grouped: the per-address limit's /64 tier already bounds how
    /// many attempts a rotating host gets in, and a household's addresses share one /64.
    pub(crate) fn per_address(&self) -> usize {
        self.hashing.total().saturating_sub(1).max(1)
    }

    /// A hashing permit for an attempt from `peer`, waiting at most `hash_wait` in all
    /// (blocking): first for the address's turn while it holds or waits for its share
    /// ([`Self::per_address`]; a double-click or a second tab waits for the first), then for a
    /// free permit. None when either did not come in time: the caller answers "busy".
    pub(crate) fn acquire(&self, peer: Option<SocketAddr>) -> Option<Hashing<'_>> {
        let ip = peer.map_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED), |a| a.ip().to_canonical());
        let deadline = Instant::now() + self.hash_wait;
        let cap = self.per_address();
        let mut map = self.hashers.lock_recover();
        while map.get(&ip).is_some_and(|n| *n >= cap) {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            map = self
                .turn
                .wait_timeout(map, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        *map.entry(ip).or_insert(0) += 1;
        drop(map);
        let hold = AddressHold { logins: self, ip };
        let permit = self
            .hashing
            .acquire(deadline.saturating_duration_since(Instant::now()))?;
        Some(Hashing {
            permit,
            _hold: hold,
        })
    }
}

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
pub(super) struct LoginQuery {
    #[serde(default)]
    next: String,
}

/// `GET /login`: the form. With no accounts yet: to `/setup`; a damaged accounts file: 503; a
/// browser that is signed in already goes on.
pub(super) async fn login_page(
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
pub(super) struct LoginForm {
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
pub(super) fn account_now(state: &AppState, name: Option<&str>) -> Option<accounts::User> {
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
pub(super) fn lockout_base(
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
/// that cannot be checked is logged with the way out and counts as wrong.
pub(super) fn verify_logged(
    u: &accounts::User,
    password: &str,
    permit: &password::Permit<'_>,
) -> bool {
    match password::verify(&u.hash, password, permit) {
        Ok(good) => good,
        Err(e) => {
            error!(user = %u.name, "the stored password of this account cannot be checked: {e:#}; reset it with `blue-onyx-prism user reset-password NAME`");
            false
        }
    }
}

/// Reserve an attempt for `peer` in the password bucket.
pub(super) fn reserve(state: &AppState, peer: Option<SocketAddr>) -> Result<Reserved, u64> {
    let ip = peer.map_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED), |a| a.ip());
    state
        .login
        .failures
        .lock_recover()
        .reserve(ip, Instant::now())
}

pub(super) fn refund(state: &AppState, r: Reserved) {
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
pub(super) async fn login_submit(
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
    let user = account.clone();
    let verified = blocking(move || {
        let hashing = logins.acquire(peer)?;
        logins.hashed.fetch_add(1, Ordering::Relaxed);
        Some(match &user {
            Some(u) => verify_logged(u, &password, &hashing.permit),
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
                        warn!(peer = %who, user = %u.name, failures = s.failures, "wrong password; the account now waits before each attempt (`blue-onyx-prism user unlock NAME` on the server clears it)")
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
pub(super) async fn logout(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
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
pub(super) async fn setup_page(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let snapshot = state.auth.users.get();
    match &*snapshot {
        Snapshot::Users(_) => return see_other("/login"),
        Snapshot::Broken(why) => return closed(why, &headers),
        Snapshot::Missing => {}
    }
    blocking(move || {
        if let Err(e) = accounts::setup::ensure_code(state.auth.data_root()) {
            warn!("could not make the setup code: {e:#}");
        }
        setup_form(&state, StatusCode::OK, "", None)
    })
    .await
}

/// The body of `POST /setup`. No `Debug`: it holds the code and the password.
#[derive(serde::Deserialize)]
pub(super) struct SetupForm {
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
pub(super) async fn setup_submit(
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
/// browser on the server itself only ([`super::direct_local`], on top of the sign-in every admin
/// route needs), so a token that leaked cannot be used to lock everyone else out. Neither the page
/// nor the JSON shows the new token.
pub(super) async fn rotate(
    State(state): State<Arc<AppState>>,
    peer: Result<ConnectInfo<SocketAddr>, ExtensionRejection>,
    headers: HeaderMap,
) -> Response {
    if !super::direct_local(peer.ok().map(|c| c.0), &headers) {
        // Bound to one address of this machine, the service never sees a loopback client.
        let bind = state.running().bind_address;
        let page = if crate::local_url::local_ip(bind).is_loopback() {
            "open the Config page there (https://localhost:<https port>/config), or "
        } else {
            ""
        };
        return guard::forbidden(
            &headers,
            format!(
                "The API token can only be rotated from the server itself: {page}run \
                 `blue-onyx-prism admin-token --rotate`."
            ),
        );
    }
    blocking(move || {
        let path = admin_token::path_in(state.auth.data_root());
        let command = admin_token::read_command(&state.config_path).command;
        let html = wants_html(&headers);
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
                    return super::config_page::token_result(&state, Some(msg), None);
                }
                Json(serde_json::json!({ "success": true, "message": msg })).into_response()
            }
            Err(e) => {
                warn!("the API token was not rotated: {e:#}");
                let msg = format!(
                    "Not rotated, the old token still works: {e:#}. Fix that and try again."
                );
                if html {
                    return super::config_page::token_result(&state, None, Some(msg));
                }
                json_refusal(StatusCode::INTERNAL_SERVER_ERROR, &msg)
            }
        }
    })
    .await
}

#[cfg(test)]
mod tests;
