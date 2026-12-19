//! Request guards of the router: the network rule at accept and on every request ([`admit`],
//! [`network_rule`]; the rule itself is [`super::network`]), the admin routes' cross-site check
//! (SV-01), their `Host` check against DNS rebinding, the security response headers (SV-09) and
//! the clearing of the earlier versions' `bop_admin` cookie ([`legacy_cookie`]).
//!
//! # Cross-site requests (CSRF)
//!
//! A signed-in browser sends its session cookie by itself ([`super::auth`]; `SameSite=Strict`
//! keeps it off cross-site requests, and this is the second line), and may change the config,
//! start downloads or restart the server. A web page on any site can make the admin's browser
//! send such a request (an auto-submitted form needs no CORS preflight), so [`csrf`] refuses a
//! state-changing request (POST/PUT/PATCH/DELETE) that a browser marks as coming from another
//! site:
//!
//! - `Sec-Fetch-Site: cross-site` (every current browser sends the header);
//! - over HTTPS, also `Sec-Fetch-Site: same-site`: a plain-HTTP page of the same host (the
//!   detection port, another service on port 80) is same-site, and anyone on the LAN can inject
//!   into plain HTTP;
//! - an `Origin` (else `Referer`) header whose scheme authority is not the request's `Host`
//!   (over HTTPS the scheme must be `https`; `Origin: null` counts as foreign unless the browser
//!   marks the request `Sec-Fetch-Site: same-origin`; `Host` must be present).
//!
//! A plain HTML form POST from a page served with `Referrer-Policy: no-referrer` carries
//! `Origin: null` even to its own origin (the Fetch spec ties the serialized origin to the
//! referrer policy), so pages are served with `same-origin` instead, and `null` with a
//! same-origin `Sec-Fetch-Site` (a header pages cannot set) passes.
//!
//! A request with none of those headers passes. Non-browser clients (curl, scripts and tools on
//! the machine, the CLI) send none of them, while a browser sends `Origin` on every cross-origin
//! POST, and on an HTTPS or `localhost` page `Sec-Fetch-Site` on every request, so the absence of all three means the request did
//! not come from a browser page. GET requests are not checked here: they change nothing, and a
//! cross-site page cannot read their answer (no CORS headers are sent).
//!
//! # DNS rebinding
//!
//! The cross-site check compares `Origin` with `Host`, and that says nothing about a rebound
//! page. A hostile site serves a page from `http://rebind.attacker.test:32168`, then changes
//! that name's DNS answer to `127.0.0.1` (or a LAN address). The browser still thinks it talks
//! to the same site, so it lets the page's scripts read the answers, and every request carries
//! `Host: rebind.attacker.test:32168` with `Origin: http://rebind.attacker.test:32168`, or
//! `Sec-Fetch-Site: same-origin`: `Origin` equals `Host` because the two come from the same
//! lie. The TCP peer is the victim's own machine or LAN, so the network rule passes too. The
//! session cookie is not sent to the attacker's name, but the page could still use the login
//! form, or a session it makes there, against the real server.
//!
//! Only the name itself gives the attack away: it needs a DNS name the attacker controls. So
//! [`foreign_host`], applied by `admin_only` to every admin route and every method (and to
//! `/login`, `/logout` and `/setup`, and by the plain port before it redirects), passes an
//! IP literal (nothing to rebind, so LAN administration by address keeps working), `localhost`,
//! and the names listed in `allowed_hosts`, and refuses any other name. It reads the `Host`
//! header, else the URI authority (HTTP/2). A request with neither passes: a browser always
//! sends one, so this is not a page, and [`cross_site`] refuses a state change with no `Host`.
//!
//! The detection API has no session to protect, but a rebound page could feed images to the
//! models and read the answers. Its clients may use any name, so there the same names are asked
//! of a browser's requests only ([`open_post`]). Open GETs carry no reliable mark of a browser
//! page and are answered under any name.
//!
//! # Response headers
//!
//! [`security_headers`] adds `X-Content-Type-Options: nosniff`, `Referrer-Policy: same-origin`
//! (no referrer to other sites), `X-Frame-Options: DENY` and `Cross-Origin-Resource-Policy:
//! same-origin` (no other site embeds an answer) to every answer, [`CSP`] and
//! `Cross-Origin-Opener-Policy: same-origin` to HTML pages (every script and style must come from
//! `/static/`), `charset=utf-8` to HTML without one, and `Cache-Control: no-store` to JSON that
//! sets no cache policy of its own (signed-in answers get it whatever their type,
//! `auth::no_store_unless_set`). The exported benchmark report is a self-contained file (inline
//! style and script, no URL of this server), so CORP takes nothing from it.
//!
//! # Open routes
//!
//! [`open_post`] refuses a browser's cross-site POST to the open routes (the detection API) on
//! both ports: `Sec-Fetch-Site: cross-site`, an `Origin` other than `Host`, or either header on
//! a request under a `Host` that [`host_allowed`] does not pass.
//!
//! # Log lines
//!
//! Every refusal here can be sent by any LAN client at its own rate, so each kind logs at most
//! one line per interval ([`crate::logthrottle::Throttle`], one per kind, the line carrying the
//! `dropped` count), and the client's text in it is cut: a `Host`, `Origin` or `Referer` to
//! [`MAX_HOST_SHOWN`] characters (also in the 403 answer), a path to [`MAX_PATH_LOGGED`].

use super::answer::json_error;
use super::{MessageTemplate, network, render, wants_html};
use crate::logthrottle::Throttle;
use crate::server::page::Page;
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::time::Duration;
use tracing::warn;

/// Content-Security-Policy of the HTML pages: everything from this origin, inline scripts
/// and styles refused, no framing, forms post here only, no `<base>` (an injected one would
/// re-point every relative script and form) and no plugins.
pub(crate) const CSP: &str = "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; \
                              script-src 'self'; frame-ancestors 'none'; form-action 'self'; \
                              base-uri 'none'; object-src 'none'";

/// Why [`csrf`] refused a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CrossSite {
    /// `Sec-Fetch-Site: cross-site`.
    FetchSite,
    /// `Sec-Fetch-Site: same-site` over HTTPS (a plain-HTTP page of this host).
    SameSite,
    /// `Origin`/`Referer` (the field, as shown: [`shown`]) is not `https` on the HTTPS port.
    Scheme(String),
    /// `Host` missing.
    NoHost,
    /// `Origin`/`Referer` (first field) names another authority than `Host` (second field),
    /// both as shown ([`shown`]; the decision compared the full values).
    Mismatch(String, String),
    /// A browser's request under a `Host` (as shown) that is not an IP address, `localhost` or
    /// an `allowed_hosts` name ([`open_cross_site`] only).
    ForeignHost(String),
}

impl std::fmt::Display for CrossSite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CrossSite::FetchSite => write!(f, "the browser marked the request as cross-site"),
            CrossSite::SameSite => write!(
                f,
                "the browser marked the request as coming from another page of this host \
                 (same-site), such as a plain-HTTP one"
            ),
            CrossSite::Scheme(origin) => write!(
                f,
                "the request comes from a page that is not HTTPS ({origin})"
            ),
            CrossSite::NoHost => write!(f, "the request has no Host header"),
            CrossSite::Mismatch(origin, host) => write!(
                f,
                "the request's origin ({origin}) is not this server's address ({host})"
            ),
            CrossSite::ForeignHost(host) => write!(
                f,
                "a web page sent it under the name {host}, which is not in allowed_hosts"
            ),
        }
    }
}

/// `scheme` and lowercased `authority` of `http(s)://authority[/...]`; None for anything else
/// (`null`, a bare word, another scheme).
fn authority(url: &str) -> Option<(&str, String)> {
    let (scheme, rest) = url.trim().split_once("://")?;
    let scheme = scheme.trim().to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let auth = rest.get(..end)?.trim();
    if auth.is_empty() {
        return None;
    }
    // User info never appears in Origin; a Referer may carry it (`user@host`): drop it.
    let auth = auth.rsplit_once('@').map_or(auth, |(_, h)| h);
    let scheme = if scheme == "https" { "https" } else { "http" };
    Some((scheme, auth.to_ascii_lowercase()))
}

/// `host[:port]` without the scheme's default port, lowercased.
fn normalize_authority(auth: &str, scheme: &str) -> String {
    let auth = auth.trim().to_ascii_lowercase();
    let default = if scheme == "https" { ":443" } else { ":80" };
    match auth.strip_suffix(default) {
        // `[::1]:80` -> `[::1]`; `host:80` -> `host`.
        Some(h) if !h.is_empty() => h.to_string(),
        _ => auth,
    }
}

/// The path and query of the request's `Referer` when that page is on this server: its
/// authority is `host` (the request's `Host`; case-insensitive, the scheme's default port
/// ignored). None for another host, no `Referer`, or one that is not an http(s) URL. The caller
/// still checks the path ([`super::auth::safe_next`]).
pub(super) fn referer_on_host(headers: &HeaderMap, host: &str) -> Option<String> {
    let referer = headers.get(header::REFERER)?.to_str().ok()?.trim();
    let (scheme, auth) = authority(referer)?;
    if normalize_authority(&auth, scheme) != normalize_authority(host, scheme) {
        return None;
    }
    let rest = referer.split_once("://")?.1;
    let start = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let tail = rest.get(start..)?;
    let tail = tail.split('#').next().unwrap_or_default();
    Some(match tail.chars().next() {
        None => "/".to_string(),
        Some('?') => format!("/{tail}"),
        Some(_) => tail.to_string(),
    })
}

/// Whether the browser marked the request `Sec-Fetch-Site: cross-site` (also used by GET
/// routes whose answer leaks something or whose work is costly, such as the import preview).
pub(crate) fn fetch_site_cross(headers: &HeaderMap) -> bool {
    headers
        .get("sec-fetch-site")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("cross-site"))
}

/// The cross-site decision for the request headers of a state-changing request (see the
/// module doc), `tls` when it arrived on the HTTPS port. `Ok` passes.
pub(crate) fn cross_site(headers: &HeaderMap, tls: bool) -> Result<(), CrossSite> {
    let text = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
    if fetch_site_cross(headers) {
        return Err(CrossSite::FetchSite);
    }
    let fetch_site = text("sec-fetch-site").map(str::trim);
    if tls && fetch_site.is_some_and(|v| v.eq_ignore_ascii_case("same-site")) {
        return Err(CrossSite::SameSite);
    }
    let Some(host) = text("host").map(str::trim).filter(|h| !h.is_empty()) else {
        return Err(CrossSite::NoHost);
    };
    let source = text("origin").or_else(|| text("referer"));
    let Some(source) = source.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    let same_origin = fetch_site.is_some_and(|v| v.eq_ignore_ascii_case("same-origin"));
    if source.eq_ignore_ascii_case("null") && same_origin {
        return Ok(());
    }
    let Some((scheme, auth)) = authority(source) else {
        return Err(CrossSite::Mismatch(shown(source), shown(host)));
    };
    if tls && scheme != "https" {
        return Err(CrossSite::Scheme(shown(&format!("{scheme}://{auth}"))));
    }
    if normalize_authority(&auth, scheme) == normalize_authority(host, scheme) {
        Ok(())
    } else {
        Err(CrossSite::Mismatch(shown(&auth), shown(host)))
    }
}

/// Headers a reverse proxy adds: a request carrying one did not come straight from a browser on
/// this machine, whatever the TCP peer is. Read in that direction only: the header takes the
/// trust of a loopback peer away, and an address in it can only get the request refused
/// ([`super::network::forwarding_problem`]), never let in, since any client can send it. The one
/// list of these names (lower case): the common three plus the single-address headers of CDNs
/// and load balancers (Cloudflare, Akamai, Fastly and others).
pub(super) const PROXY_HEADERS: [&str; 8] = [
    "x-forwarded-for",
    "forwarded",
    "x-real-ip",
    "cf-connecting-ip",
    "true-client-ip",
    "x-client-ip",
    "x-cluster-client-ip",
    "fastly-client-ip",
];

/// The first [`PROXY_HEADERS`] entry the request carries.
pub(super) fn proxy_header(headers: &HeaderMap) -> Option<&'static str> {
    PROXY_HEADERS.into_iter().find(|h| headers.contains_key(*h))
}

/// Most characters of a client's `Host`, `Origin` or `Referer` repeated in a refusal or in the
/// log: a request head may carry hundreds of KiB of it, and each refused request would format
/// all of it (audit RA-106).
const MAX_HOST_SHOWN: usize = 100;

/// Client text as a refusal or a log line may repeat it: control characters dropped, at most
/// [`MAX_HOST_SHOWN`] characters. Display only: decisions compare the full values.
fn shown(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_control())
        .take(MAX_HOST_SHOWN)
        .collect()
}

/// Most characters of a request path written to the log by a refusal: a client may send a
/// path of tens of KiB, and each refused request would format all of it (audit RA-079).
pub(super) const MAX_PATH_LOGGED: usize = 200;

/// `path` cut to [`MAX_PATH_LOGGED`] characters (control characters dropped) for a log line.
pub(super) fn path_for_log(path: &str) -> String {
    let mut out: String = path
        .chars()
        .filter(|c| !c.is_control())
        .take(MAX_PATH_LOGGED)
        .collect();
    if path
        .chars()
        .filter(|c| !c.is_control())
        .nth(MAX_PATH_LOGGED)
        .is_some()
    {
        out.push_str("...");
    }
    out
}

/// At most one log line per this long for refused `Host` names: every request of a hostile
/// page would otherwise write one.
const HOST_WARN_EVERY: Duration = Duration::from_secs(60);

/// The request's host: the `Host` header, else the URI's authority (HTTP/2). A header that is
/// not text counts as present, so it cannot pass for a missing one.
pub(super) fn request_host(headers: &HeaderMap, uri: &Uri) -> Option<String> {
    headers
        .get(header::HOST)
        .map(|v| String::from_utf8_lossy(v.as_bytes()).into_owned())
        .or_else(|| uri.authority().map(|a| a.as_str().to_string()))
}

/// The host part of a `Host` value (`localhost:32168` -> `localhost`, `[::1]:80` -> `::1`,
/// lowercased); None when it is not well formed: no name, or a port that is not a number.
pub(super) fn host_part(host: &str) -> Option<String> {
    let h = host.trim();
    let (name, port) = if let Some(rest) = h.strip_prefix('[') {
        let (v6, after) = rest.split_once(']')?;
        match after.strip_prefix(':') {
            Some(port) => (v6, port),
            None if after.is_empty() => (v6, ""),
            None => return None,
        }
    } else if h.matches(':').count() > 1 {
        // A bare IPv6 literal (`::1`), no port.
        (h, "")
    } else {
        h.split_once(':').unwrap_or((h, ""))
    };
    let good = !name.is_empty() && port.bytes().all(|b| b.is_ascii_digit());
    good.then(|| name.to_ascii_lowercase())
}

/// Whether the admin routes answer under this `Host` value (see the module doc): an IPv4
/// literal, a bracketed IPv6 literal, `localhost` or a name of `allowed`, the last two in any
/// case and with one trailing dot. Exact names only: `localhost.evil.test` is a foreign name,
/// and so is a subdomain of a listed name.
pub(super) fn host_allowed(host: &str, allowed: &[String]) -> bool {
    let Some(name) = host_part(host) else {
        return false;
    };
    if host.trim_start().starts_with('[') {
        return name.parse::<Ipv6Addr>().is_ok();
    }
    if name.parse::<Ipv4Addr>().is_ok() {
        return true;
    }
    let name = name.strip_suffix('.').unwrap_or(&name);
    name == "localhost" || allowed.iter().any(|a| a.eq_ignore_ascii_case(name))
}

/// The request's host as it may be shown, when the admin routes must not answer under it
/// ([`host_allowed`]); None lets the request through. No host at all passes (module doc).
pub(super) fn foreign_host(headers: &HeaderMap, uri: &Uri, allowed: &[String]) -> Option<String> {
    let host = request_host(headers, uri)?;
    (!host_allowed(&host, allowed)).then(|| shown(&host))
}

/// At most one log line per this long for each of [`NETWORK_WARNS`], [`ACCEPT_WARNS`] and
/// [`CSRF_WARNS`]: a scanner or a hostile client would otherwise write one per connection or
/// request.
const NETWORK_WARN_EVERY: Duration = Duration::from_secs(60);

/// The refused-`Host` warnings of this process.
static HOST_WARNS: Throttle = Throttle::new(HOST_WARN_EVERY);

/// Refusals of the network rule ([`network_rule`]) logged by this process.
static NETWORK_WARNS: Throttle = Throttle::new(NETWORK_WARN_EVERY);

/// Connections dropped at accept ([`admit`]) logged by this process.
static ACCEPT_WARNS: Throttle = Throttle::new(NETWORK_WARN_EVERY);

/// Cross-site refusals ([`csrf`]) logged by this process: the login routes are behind it with
/// no sign-in, so any LAN client can repeat one at its own rate.
static CSRF_WARNS: Throttle = Throttle::new(NETWORK_WARN_EVERY);

/// Whether the accept loop serves a connection from `peer`: [`network::allowed`] with the
/// current config's `allowed_networks` and the current interface snapshot (one atomic load). A
/// refused one is logged (throttled) and the caller drops it, before anything is read or
/// written; when a fresh snapshot could let it in ([`network::reread_could_help`], never for a
/// gateway) it asks for one ([`network::lan::NetworkState::kick`], never waits for it).
pub(super) fn admit(peer: std::net::SocketAddr, shared: &super::Shared) -> bool {
    let state = shared.current();
    let extra = state.config_read().extra_networks();
    let lan = state.network.snapshot();
    let verdict = network::verdict(peer.ip(), &extra, &lan);
    if verdict == network::Verdict::Allowed {
        return true;
    }
    if verdict == network::Verdict::Outside && network::reread_could_help(peer.ip()) {
        state.network.kick();
    }
    if let Some(dropped) = ACCEPT_WARNS.allow_now() {
        let ip = peer.ip().to_canonical();
        let entry = network::single_entry(ip);
        let why = if verdict == network::Verdict::Gateway {
            "it is a default gateway (router) of this server, where port-forwarded internet \
             clients arrive from"
        } else {
            "it is outside the local network (this server answers loopback, link-local and the \
             private subnets of its own network adapters)"
        };
        warn!(
            peer = %ip,
            dropped,
            "closed a connection from {ip}: {why}; if this client should be served, add \
             \"{entry}\" to allowed_networks in the config file (\"allowed_networks\": \
             [\"{entry}\"] when it is empty)"
        );
    }
    false
}

/// Outermost middleware of the router (inside the panic catcher and the security headers): a
/// request with no peer, from a peer outside [`network::allowed`], or with a forwarding header
/// that names an address outside it or cannot be read, gets a 403 with a short JSON body
/// ([`network::refusal_message`]) before any route, credential or body is looked at. Every route,
/// the detection API included. `allowed_networks` is read per request, so a change applies at
/// once.
pub(super) async fn network_rule(
    axum::extract::State(state): axum::extract::State<std::sync::Arc<super::AppState>>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    let extra = state.config_read().extra_networks();
    let lan = state.network.snapshot();
    let peer = super::peer_of(&req).map(|a| a.ip());
    let Some(why) = network::refusal(peer, req.headers(), &extra, &lan) else {
        return next.run(req).await;
    };
    if let network::Refusal::Peer(ip) = why
        && network::reread_could_help(ip)
    {
        state.network.kick();
    }
    if let Some(dropped) = NETWORK_WARNS.allow_now() {
        let who = peer.map_or_else(|| "unknown".to_string(), |ip| ip.to_canonical().to_string());
        let (header, problem) = match why {
            network::Refusal::Header {
                header, problem, ..
            } => (header, Some(problem)),
            _ => ("", None),
        };
        let fix = match why {
            network::Refusal::Peer(ip) | network::Refusal::Gateway(ip) => {
                let entry = network::single_entry(ip);
                format!(
                    "add \"{entry}\" to allowed_networks in the config file \
                     (\"allowed_networks\": [\"{entry}\"] when it is empty)"
                )
            }
            _ => "add its network to allowed_networks in the config file".to_string(),
        };
        let gateway = matches!(why, network::Refusal::Gateway(_));
        warn!(
            peer = %who,
            path = %path_for_log(req.uri().path()),
            header,
            ?problem,
            gateway,
            dropped,
            "refused a request from outside the local network (a default gateway of this \
             server counts as outside); if this client should be served, {fix}"
        );
    }
    json_error(StatusCode::FORBIDDEN, network::refusal_message(why))
}

/// 403 for a `host` the admin routes do not answer under: an HTML page for browsers, else
/// JSON. `host` comes from [`foreign_host`].
pub(super) fn host_refused(headers: &HeaderMap, path: &str, host: &str) -> Response {
    if let Some(dropped) = HOST_WARNS.allow_now() {
        let path = path_for_log(path);
        warn!(%host, %path, dropped, "admin route refused for an unknown host name (DNS rebinding?)");
    }
    forbidden(
        headers,
        format!(
            "This server does not answer administration requests under the name {host}: a web \
             page can point a name of its own at this machine (DNS rebinding), so only IP \
             addresses, localhost and the names in allowed_hosts are served. If this is your \
             name for the server, add it to \"allowed_hosts\" in the config (on the Config page, \
             opened by IP address or as localhost, or in the config file); otherwise open the \
             page by IP address."
        ),
    )
}

/// A 403 with `msg`: an HTML page for browsers, else JSON.
pub(super) fn forbidden(headers: &HeaderMap, msg: String) -> Response {
    refused(StatusCode::FORBIDDEN, headers, "Forbidden", msg)
}

/// `status` with `msg`: an HTML page under `heading` for browsers, else JSON.
pub(super) fn refused(
    status: StatusCode,
    headers: &HeaderMap,
    heading: &str,
    msg: String,
) -> Response {
    if wants_html(headers) {
        let page = MessageTemplate {
            page: Page::SIGNED_OUT,
            heading: heading.into(),
            message: msg,
            refresh_secs: 0,
            refresh_url: String::new(),
            restarting: false,
            generation: 0,
            epoch: 0,
        };
        (status, render(&page)).into_response()
    } else {
        json_error(status, msg)
    }
}

/// Middleware of the admin routes: 403 (an HTML page for browsers, else JSON) for a
/// state-changing request that comes from another site (see the module doc).
pub(super) async fn csrf(req: axum::extract::Request, next: Next) -> Response {
    if !matches!(
        *req.method(),
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    ) {
        return next.run(req).await;
    }
    let tls = req.extensions().get::<super::Transport>() == Some(&super::Transport::Tls);
    let why = match cross_site(req.headers(), tls) {
        Ok(()) => return next.run(req).await,
        Err(why) => why,
    };
    note_cross_site(
        &CSRF_WARNS,
        crate::logthrottle::process_ms(),
        req.uri().path(),
        &why,
    );
    let msg = format!(
        "Cross-site request refused: {why}. Changes through the admin API must come from this \
         server's own pages (same scheme, host and port as the address in the browser) or from \
         a non-browser client."
    );
    forbidden(req.headers(), msg)
}

/// Why a browser's POST to an open route is refused ([`open_post`]): `Sec-Fetch-Site:
/// cross-site`, an `Origin` that is not this server's `Host` (`null` included), or either header
/// (whatever it says) with a `Host` that [`host_allowed`] refuses or none at all: a rebound page
/// is same-origin with its own name, so only that name tells (module doc). Narrower than
/// [`cross_site`] on purpose: no `Referer`, no `same-site`, and no look at the `Host` of a
/// request with neither header, so an odd but honest client (Blue Iris and other CodeProject.AI
/// clients send none of these headers, curl and scripts neither) is never caught. `Ok` passes.
pub(crate) fn open_cross_site(
    headers: &HeaderMap,
    uri: &Uri,
    allowed: &[String],
) -> Result<(), CrossSite> {
    if fetch_site_cross(headers) {
        return Err(CrossSite::FetchSite);
    }
    open_origin(headers)?;
    if !from_browser(headers) {
        return Ok(());
    }
    match request_host(headers, uri) {
        None => Err(CrossSite::NoHost),
        Some(host) if host_allowed(&host, allowed) => Ok(()),
        Some(host) => Err(CrossSite::ForeignHost(shown(&host))),
    }
}

/// Whether the request carries a header that only browsers send with a POST.
fn from_browser(headers: &HeaderMap) -> bool {
    headers.contains_key(header::ORIGIN) || headers.contains_key("sec-fetch-site")
}

/// The `Origin` part of [`open_cross_site`]: none, or the request's own `Host`.
fn open_origin(headers: &HeaderMap) -> Result<(), CrossSite> {
    let text = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
    let Some(origin) = text("origin").map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    let host = text("host").map(str::trim).unwrap_or_default();
    match authority(origin) {
        Some((scheme, auth))
            if !host.is_empty()
                && normalize_authority(&auth, scheme) == normalize_authority(host, scheme) =>
        {
            Ok(())
        }
        Some((_, auth)) => Err(CrossSite::Mismatch(shown(&auth), shown(host))),
        None => Err(CrossSite::Mismatch(shown(origin), shown(host))),
    }
}

/// Rate limit of the [`open_post`] refusal's warning (its own: a hostile page can send one per
/// visitor's frame).
static OPEN_POST_WARNS: Throttle = Throttle::new(NETWORK_WARN_EVERY);

/// Route layer of the open routes (both ports): a browser's POST from another site, or under a
/// name that is not this server's ([`open_cross_site`], with the current `allowed_hosts`), gets
/// 403, so a page on any site cannot make a visitor's browser feed images to the models (filling
/// their queues, the dataset and the saved images) or read what they see. Blue Iris sends no
/// `Origin` and no `Sec-Fetch-Site` and passes under any `Host`; GETs pass (they change nothing,
/// and no CORS header lets another site read an answer).
pub(super) async fn open_post(
    axum::extract::State(state): axum::extract::State<std::sync::Arc<super::AppState>>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    if !matches!(
        *req.method(),
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    ) || !from_browser(req.headers())
    {
        return next.run(req).await;
    }
    let checked = open_cross_site(req.headers(), req.uri(), &state.config_read().allowed_hosts);
    let why = match checked {
        Ok(()) => return next.run(req).await,
        Err(why) => why,
    };
    if let Some(dropped) = OPEN_POST_WARNS.allow(crate::logthrottle::process_ms()) {
        let path = path_for_log(req.uri().path());
        warn!(
            %path,
            %why,
            dropped,
            "a browser's POST to the detection API was refused (a page on another site made a \
             visitor's browser send it, or a page uses a name for this server that is not in \
             allowed_hosts); Blue Iris is not affected"
        );
    }
    let fix = if matches!(why, CrossSite::ForeignHost(_)) {
        " If this is your name for the server, add it to \"allowed_hosts\" in the config (on the \
         Config page or in the config file), or use the server's IP address."
    } else {
        ""
    };
    let msg = format!(
        "Cross-site request refused: {why}. The detection API takes uploads from Blue Iris and \
         other programs, and from this server's own pages, not from pages of other sites.{fix}"
    );
    super::auth::no_store(forbidden(req.headers(), msg))
}

/// The warning of a [`csrf`] refusal at `now_ms` (on [`crate::logthrottle::process_ms`]),
/// throttled by `warns`, with the path cut ([`path_for_log`]) and the reason as shown (its
/// client text is cut by [`cross_site`]). `Some(dropped)` when it logged.
fn note_cross_site(warns: &Throttle, now_ms: u64, path: &str, why: &CrossSite) -> Option<u64> {
    let dropped = warns.allow(now_ms)?;
    let path = path_for_log(path);
    warn!(%path, %why, dropped, "cross-site request to an admin route refused");
    Some(dropped)
}

/// Middleware of the whole router (outside the network rule): every answer on the plain port, and
/// every HTTPS answer to a request that still sends it, clears the `bop_admin` cookie of earlier
/// versions (it held the admin token, sent over plain HTTP). It is never read.
pub(super) async fn legacy_cookie(req: axum::extract::Request, next: Next) -> Response {
    let plain = req.extensions().get::<super::Transport>() != Some(&super::Transport::Tls);
    let sent = plain
        || req.headers().get_all(header::COOKIE).iter().any(|v| {
            crate::accounts::cookies::value(v.as_bytes(), crate::accounts::cookies::LEGACY_ADMIN)
                .is_some()
        });
    let mut resp = next.run(req).await;
    if sent && let Ok(v) = HeaderValue::from_str(&crate::accounts::cookies::cleared_legacy_admin())
    {
        resp.headers_mut().append(header::SET_COOKIE, v);
    }
    resp
}

/// `map_response` middleware of the whole router (see the module doc).
pub(super) async fn security_headers(mut resp: Response) -> Response {
    let h = resp.headers_mut();
    h.insert(
        "x-content-type-options",
        HeaderValue::from_static("nosniff"),
    );
    h.insert("referrer-policy", HeaderValue::from_static("same-origin"));
    h.insert("x-frame-options", HeaderValue::from_static("DENY"));
    // No other site may embed any answer (a frame, an icon, a JSON answer as a script).
    h.insert(
        "cross-origin-resource-policy",
        HeaderValue::from_static("same-origin"),
    );
    let ct = h
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if ct.starts_with("text/html") {
        h.insert("content-security-policy", HeaderValue::from_static(CSP));
        // A page this one opens, or that opened it, gets no handle on it.
        h.insert(
            "cross-origin-opener-policy",
            HeaderValue::from_static("same-origin"),
        );
        if !ct.contains("charset=") {
            h.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/html; charset=utf-8"),
            );
        }
    } else if ct.starts_with("application/json") && !h.contains_key(header::CACHE_CONTROL) {
        h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`cross_site`] as on the plain port (the scheme is not checked).
    fn cross_site_plain(h: &HeaderMap) -> Result<(), CrossSite> {
        cross_site(h, false)
    }

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.append(
                header::HeaderName::from_bytes(k.as_bytes()).unwrap(),
                HeaderValue::from_str(v).unwrap(),
            );
        }
        h
    }

    #[test]
    fn same_origin_and_headerless_requests_pass() {
        let host = ("host", "localhost:32168");
        assert_eq!(cross_site_plain(&headers(&[host])), Ok(()));
        assert_eq!(
            cross_site_plain(&headers(&[host, ("origin", "http://localhost:32168")])),
            Ok(())
        );
        assert_eq!(
            cross_site_plain(&headers(&[host, ("origin", "HTTP://LocalHost:32168")])),
            Ok(())
        );
        assert_eq!(
            cross_site_plain(&headers(&[
                host,
                ("referer", "http://localhost:32168/config#models")
            ])),
            Ok(())
        );
        assert_eq!(
            cross_site_plain(&headers(&[host, ("sec-fetch-site", "same-origin")])),
            Ok(())
        );
        // A form POST from a page served with `Referrer-Policy: no-referrer` (an old page):
        // `Origin: null`, but the browser vouches that it is same-origin.
        assert_eq!(
            cross_site_plain(&headers(&[
                host,
                ("origin", "null"),
                ("sec-fetch-site", "same-origin")
            ])),
            Ok(())
        );
        // Default ports: `http://host` is `host:80`; TLS behind a proxy that keeps Host.
        assert_eq!(
            cross_site_plain(&headers(&[
                ("host", "cam.local"),
                ("origin", "http://cam.local:80")
            ])),
            Ok(())
        );
        assert_eq!(
            cross_site_plain(&headers(&[
                ("host", "cam.local"),
                ("origin", "https://cam.local:443")
            ])),
            Ok(())
        );
        assert_eq!(
            cross_site_plain(&headers(&[
                ("host", "[::1]:32168"),
                ("origin", "http://[::1]:32168")
            ])),
            Ok(())
        );
        // Origin wins over Referer.
        assert_eq!(
            cross_site_plain(&headers(&[
                host,
                ("origin", "http://localhost:32168"),
                ("referer", "http://evil.example/")
            ])),
            Ok(())
        );
    }

    #[test]
    fn foreign_requests_are_refused() {
        let host = ("host", "localhost:32168");
        assert_eq!(
            cross_site_plain(&headers(&[host, ("sec-fetch-site", "cross-site")])),
            Err(CrossSite::FetchSite)
        );
        assert_eq!(
            cross_site_plain(&headers(&[
                host,
                ("origin", "http://localhost:32168"),
                ("sec-fetch-site", "Cross-Site")
            ])),
            Err(CrossSite::FetchSite)
        );
        assert_eq!(
            cross_site_plain(&headers(&[host, ("origin", "http://evil.example")])),
            Err(CrossSite::Mismatch(
                "evil.example".into(),
                "localhost:32168".into()
            ))
        );
        // Another port of the same host is another origin; so is `null`; so is another name
        // than the Host. (A DNS-rebound page is not caught here: its Origin equals its Host,
        // see the module doc. `foreign_host` stops it.)
        assert!(cross_site_plain(&headers(&[host, ("origin", "http://localhost:8080")])).is_err());
        assert!(cross_site_plain(&headers(&[host, ("origin", "null")])).is_err());
        assert!(
            cross_site_plain(&headers(&[
                host,
                ("origin", "null"),
                ("sec-fetch-site", "same-site")
            ]))
            .is_err()
        );
        assert!(
            cross_site_plain(&headers(&[host, ("referer", "http://attacker.test/x")])).is_err()
        );
        assert!(cross_site_plain(&headers(&[host, ("origin", "file://x")])).is_err());
        assert_eq!(
            cross_site_plain(&headers(&[("origin", "http://localhost:32168")])),
            Err(CrossSite::NoHost)
        );
        assert_eq!(cross_site_plain(&headers(&[])), Err(CrossSite::NoHost));
    }

    /// Over HTTPS the page must be HTTPS too, and a same-site page (plain HTTP on this host,
    /// which anyone on the LAN can inject into) is refused; header-less clients still pass.
    #[test]
    fn over_https_the_origin_must_be_https_and_same_site_is_refused() {
        let host = ("host", "192.168.1.5:32169");
        let tls = |pairs: &[(&str, &str)]| cross_site(&headers(pairs), true);
        assert_eq!(
            tls(&[host, ("origin", "https://192.168.1.5:32169")]),
            Ok(())
        );
        assert_eq!(
            tls(&[host, ("origin", "HTTPS://192.168.1.5:32169")]),
            Ok(())
        );
        assert_eq!(
            tls(&[host, ("referer", "https://192.168.1.5:32169/config#x")]),
            Ok(())
        );
        assert_eq!(tls(&[host, ("sec-fetch-site", "same-origin")]), Ok(()));
        assert_eq!(
            tls(&[host, ("origin", "null"), ("sec-fetch-site", "same-origin")]),
            Ok(())
        );
        assert_eq!(tls(&[host]), Ok(()));
        assert_eq!(
            cross_site(
                &headers(&[("host", "cam.local"), ("origin", "https://cam.local:443")]),
                true
            ),
            Ok(())
        );
        // The same address over plain HTTP, its plain port, or a same-site page: refused.
        assert_eq!(
            tls(&[host, ("origin", "http://192.168.1.5:32169")]),
            Err(CrossSite::Scheme("http://192.168.1.5:32169".into()))
        );
        assert!(matches!(
            tls(&[host, ("referer", "http://192.168.1.5:32168/x")]),
            Err(CrossSite::Scheme(_))
        ));
        assert_eq!(
            tls(&[host, ("sec-fetch-site", "same-site")]),
            Err(CrossSite::SameSite)
        );
        assert_eq!(
            tls(&[
                host,
                ("origin", "https://192.168.1.5:32169"),
                ("sec-fetch-site", "Same-Site")
            ]),
            Err(CrossSite::SameSite)
        );
        // Another HTTPS origin is still a mismatch.
        assert!(matches!(
            tls(&[host, ("origin", "https://192.168.1.5:8443")]),
            Err(CrossSite::Mismatch(..))
        ));
        // The plain port keeps the old rule (it never reaches a state-changing route anyway).
        assert_eq!(
            cross_site(
                &headers(&[
                    ("host", "192.168.1.5:32168"),
                    ("origin", "http://192.168.1.5:32168"),
                    ("sec-fetch-site", "same-site")
                ]),
                false
            ),
            Ok(())
        );
    }

    #[test]
    fn host_parts() {
        for (h, want) in [
            ("localhost:32168", Some("localhost")),
            ("LocalHost", Some("localhost")),
            ("LOCALHOST.:32168", Some("localhost.")),
            ("127.0.0.1:80", Some("127.0.0.1")),
            ("[::1]:32168", Some("::1")),
            ("[::1]", Some("::1")),
            ("::1", Some("::1")),
            ("evil.example:32168", Some("evil.example")),
            ("localhost.evil.example", Some("localhost.evil.example")),
            ("[::1]x", None),
            ("[::1]:x", None),
            ("localhost:x", None),
            ("localhost:80@evil.test", None),
            ("", None),
            (":80", None),
        ] {
            assert_eq!(host_part(h).as_deref(), want, "{h}");
        }
    }

    #[test]
    fn hosts_the_admin_routes_answer_under() {
        let allowed = ["nas.home.arpa".to_string(), "Prism_1".to_string()];
        for h in [
            "localhost",
            "localhost:32168",
            "LOCALHOST.:32168",
            "127.0.0.1",
            "127.0.0.1:32168",
            "192.168.1.10:32168",
            "[::1]",
            "[::1]:32168",
            "[fe80::1]:32168",
            "[::ffff:127.0.0.1]:32168",
            "nas.home.arpa",
            "NAS.HOME.ARPA.:80",
            "prism_1:32168",
        ] {
            assert!(host_allowed(h, &allowed), "{h}");
        }
        for h in [
            "",
            ":32168",
            "rebind.attacker.test:32168",
            "localhost.evil.test",
            "localhost.evil.test:32168",
            "evil-localhost",
            "x.nas.home.arpa",
            "nas.home.arpa.evil.test",
            // Not IP literals: a name made of digits resolves through DNS like any other. A
            // browser normalizes the numeric forms before it sends them.
            "127.0.0.1.evil.test",
            "127.0.0.1.",
            "127.1",
            "2130706433",
            "0x7f.0.0.1",
            // Brackets hold an IPv6 address and nothing else; an address needs its brackets.
            "[localhost]:32168",
            "[nas.home.arpa]",
            "[evil.test]",
            "::1",
            "localhost:80@evil.test",
            "localhost:evil.test",
            "localhost..",
        ] {
            assert!(!host_allowed(h, &allowed), "{h}");
        }
        assert!(!host_allowed("nas.home.arpa", &[]));
    }

    #[test]
    fn foreign_host_reads_the_header_then_the_authority() {
        let uri = |s: &str| s.parse::<Uri>().unwrap();
        let allowed: &[String] = &[];
        let host = |v: &str| headers(&[("host", v)]);
        assert_eq!(foreign_host(&host("localhost"), &uri("/x"), allowed), None);
        assert_eq!(
            foreign_host(&host("evil.test:1"), &uri("/x"), allowed).as_deref(),
            Some("evil.test:1")
        );
        // The header wins over an absolute request target.
        assert!(foreign_host(&host("evil.test"), &uri("http://localhost/x"), allowed).is_some());
        // No header: the authority, else nothing to judge.
        let none = HeaderMap::new();
        assert_eq!(
            foreign_host(&none, &uri("http://localhost/x"), allowed),
            None
        );
        assert!(foreign_host(&none, &uri("http://evil.test/x"), allowed).is_some());
        assert_eq!(foreign_host(&none, &uri("/x"), allowed), None);
        // A header that is present but not text is refused, not taken for a missing one.
        let mut bytes = HeaderMap::new();
        bytes.insert(
            header::HOST,
            HeaderValue::from_bytes(b"evil\xff.test").unwrap(),
        );
        assert!(foreign_host(&bytes, &uri("/x"), allowed).is_some());
        // Empty is present, and no name.
        assert!(foreign_host(&host(""), &uri("/x"), allowed).is_some());
        // Short and without control characters, whatever the client sent.
        let shown = foreign_host(&host(&"a".repeat(300)), &uri("/x"), allowed).unwrap();
        assert_eq!(shown.chars().count(), MAX_HOST_SHOWN);
    }

    #[test]
    fn logged_paths_are_cut() {
        assert_eq!(path_for_log("/v1/status"), "/v1/status");
        let long = format!("/{}", "a".repeat(64 << 10));
        let shown = path_for_log(&long);
        assert_eq!(shown.chars().count(), MAX_PATH_LOGGED + 3);
        assert!(shown.ends_with("..."));
        assert_eq!(path_for_log("/a\nb"), "/ab");
        let exact = "b".repeat(MAX_PATH_LOGGED);
        assert_eq!(path_for_log(&exact), exact);
    }

    #[test]
    fn repeated_warnings_are_throttled() {
        // Start the process clock first: an `Instant` before its start reads as its start.
        crate::logthrottle::process_ms();
        let t0 = std::time::Instant::now();
        let every = NETWORK_WARN_EVERY;
        let w = Throttle::new(every);
        assert_eq!(w.allow_at(t0), Some(0));
        for s in 0..59 {
            assert_eq!(w.allow_at(t0 + Duration::from_secs(s)), None);
        }
        assert_eq!(w.allow_at(t0 + every), Some(59));
        assert_eq!(w.allow_at(t0 + every), None);
        assert_eq!(w.allow_at(t0 + every * 2), Some(1));
    }

    /// RA-106: a flood of cross-site refusals logs one line per interval, with the path cut and
    /// the count dropped.
    #[test]
    fn cross_site_refusals_log_once_per_interval() {
        use tracing_subscriber::layer::SubscriberExt as _;
        let w = Throttle::new(NETWORK_WARN_EVERY);
        let every = u64::try_from(NETWORK_WARN_EVERY.as_millis()).unwrap();
        let why = CrossSite::FetchSite;
        let long = format!("/login{}", "a".repeat(64 << 10));
        let buf = crate::logbuf::LogBuffer::new(100);
        let sub = tracing_subscriber::registry().with(buf.clone());
        let got: Vec<Option<u64>> = tracing::subscriber::with_default(sub, || {
            tracing::callsite::rebuild_interest_cache();
            let mut got: Vec<_> = (0..30)
                .map(|i| note_cross_site(&w, 5 + i, &long, &why))
                .collect();
            got.push(note_cross_site(&w, 5 + every, "/login", &why));
            got
        });
        assert_eq!(got.first(), Some(&Some(0)));
        assert_eq!(got.last(), Some(&Some(29)));
        assert_eq!(got.iter().flatten().count(), 2, "{got:?}");
        let lines: Vec<String> = buf
            .since(0, None, 100)
            .entries
            .into_iter()
            .map(|e| e.message)
            .filter(|m| m.contains("cross-site"))
            .collect();
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(
            lines[0].len() < 1000,
            "the path is cut: {} bytes",
            lines[0].len()
        );
        assert!(lines[1].contains("dropped=29"), "{}", lines[1]);
    }

    /// RA-106: a huge `Origin` is compared in full but shown cut, in the reason and so in the
    /// 403 answer.
    #[tokio::test]
    async fn a_huge_origin_is_cut_in_the_answer() {
        let host = ("host", "192.168.1.5:32169");
        let huge = format!("https://{}.example", "o".repeat(10 << 10));
        let why = cross_site(&headers(&[host, ("origin", &huge)]), true).unwrap_err();
        let CrossSite::Mismatch(origin, shown_host) = &why else {
            panic!("{why:?}");
        };
        assert_eq!(origin.chars().count(), MAX_HOST_SHOWN);
        assert_eq!(shown_host, "192.168.1.5:32169");
        let plain = format!("http://{}", "p".repeat(10 << 10));
        let scheme = cross_site(&headers(&[host, ("origin", &plain)]), true).unwrap_err();
        let CrossSite::Scheme(s) = &scheme else {
            panic!("{scheme:?}");
        };
        assert_eq!(s.chars().count(), MAX_HOST_SHOWN);
        // The comparison uses the full value: the same long name in Host and Origin passes,
        // and two long names that differ only after the shown part do not.
        let name = "n".repeat(10 << 10);
        let same = cross_site(
            &headers(&[("host", &name), ("origin", &format!("https://{name}"))]),
            true,
        );
        assert_eq!(same, Ok(()));
        let other = cross_site(
            &headers(&[("host", &name), ("origin", &format!("https://{name}x"))]),
            true,
        );
        assert!(matches!(other, Err(CrossSite::Mismatch(..))), "{other:?}");
        // The answer repeats the cut text only.
        let req = axum::http::Request::post("/login")
            .header("host", "192.168.1.5:32169")
            .header("origin", &huge)
            .extension(super::super::Transport::Tls)
            .body(axum::body::Body::empty())
            .unwrap();
        let app = axum::Router::new()
            .route("/login", axum::routing::post(|| async { "ok" }))
            .layer(axum::middleware::from_fn(csrf));
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(body.len() < 2000, "{} bytes", body.len());
    }

    #[test]
    fn authority_parsing() {
        assert_eq!(
            authority("http://A.b:1/x?y"),
            Some(("http", "a.b:1".to_string()))
        );
        assert_eq!(
            authority("https://u:p@h.i/"),
            Some(("https", "h.i".to_string()))
        );
        assert_eq!(authority("null"), None);
        assert_eq!(authority("ftp://x"), None);
        assert_eq!(authority("http:///x"), None);
        assert_eq!(normalize_authority("H:80", "http"), "h");
        assert_eq!(normalize_authority("h:80", "https"), "h:80");
        assert_eq!(normalize_authority(":80", "http"), ":80");
    }
}
