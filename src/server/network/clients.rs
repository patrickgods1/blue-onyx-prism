//! The detection API's allowlist, `detection_clients` ([`crate::config::DetectionClients`]): who
//! may call the open `/v1/vision/*` routes (detection, custom model, model list) on top of the
//! network rule. It checks the TCP peer and every address a forwarding header names (deny-only,
//! like the network rule: a local reverse proxy does not make its LAN clients "this machine"),
//! and nothing else: no session, no account file, so a damaged `users.json` never affects
//! detection.
//!
//! - [`gate`]: the routes' middleware. A refusal takes no in-flight slot and never reaches the
//!   handler; its upload is discarded through `detect::drain_refused` (only when the declared
//!   length is within `DISCARD_LIMIT` and a `REFUSED_DRAINS` slot is free, else not read; never
//!   under the slots of the overload 503), so the client reads the answer rather than a reset. The
//!   answer is 403 with the CodeProject.AI error shape
//!   ([`crate::api::VisionDetectionResponse::error`], `command` set), naming the exact entry to
//!   add. It is never silent, since a refused Blue Iris misses alerts: an ERROR line for each
//!   newly remembered peer's first refusal ([`NEW_PEER_LOGS`]) and throttled ones for repeats
//!   ([`PEER_LOGS`], [`FORWARDED_LOGS`]; the Windows Event Log layer passes every ERROR), the
//!   peer remembered for the signed-in Home page ([`Refusals`], [`home_banner`]) and, on a peer's
//!   first refusal, a kick of the interface refresher (this machine's own addresses may have
//!   changed). Never on the open `/v1/status`.
//! - [`test_detect`]: `POST /v1/test/detect[?model=<name>]`, the Test page's (and token
//!   scripts') way to run a detection: an admin route (HTTPS, signed in or the API token), the
//!   same handlers as `/v1/vision/detection` and `/v1/vision/custom/{model}`, not subject to the
//!   allowlist, and its answer says why a detection failed ([`Audience::SignedIn`]).

use super::Lan;
use super::lan::NetworkState;
use crate::api::VisionDetectionResponse;
use crate::config::DetectionClients;
use crate::logthrottle::Throttle;
use crate::server::AppState;
use crate::server::detect::{
    Audience, Upload, detect_custom_for, detect_default_for, unreadable_model,
};
use crate::server::form::Params;
use crate::sync::LockExt;
use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use chrono::{DateTime, Utc};
use std::net::IpAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tracing::error;

/// At most one ERROR line per this long for repeated refusals, per kind (a peer, a proxy).
const REFUSAL_LOG_EVERY: Duration = Duration::from_secs(60);

/// The ERROR lines of repeated refusals of a peer.
static PEER_LOGS: Throttle = Throttle::new(REFUSAL_LOG_EVERY);

/// The ERROR lines of repeated refusals through a proxy.
static FORWARDED_LOGS: Throttle = Throttle::new(REFUSAL_LOG_EVERY);

/// The ERROR lines of a newly remembered peer's first refusal: each one, unless new peers come
/// faster than one per this long (one-off addresses, a scan), which then share the line.
static NEW_PEER_LOGS: Throttle = Throttle::new(Duration::from_secs(5));

/// Most refused peers remembered for the Home page ([`Refusals::note`] decides which go).
const MAX_REMEMBERED: usize = 8;

/// How long a refused peer stays on the Home page after its last refusal.
const SHOWN_FOR: chrono::TimeDelta = chrono::TimeDelta::hours(24);

/// Whether `clients` lets a client at `ip` call the detection API. `lan` mode lets every
/// address in (the network rule already ran); `this machine` is loopback and this machine's
/// own interface addresses.
pub(crate) fn permits(clients: &DetectionClients, ip: IpAddr, lan: &Lan) -> bool {
    let ip = ip.to_canonical();
    if *clients == DetectionClients::Lan {
        return true;
    }
    let (this_machine, nets) = clients.networks();
    (this_machine && (ip.is_loopback() || lan.own.contains(&ip)))
        || nets.iter().any(|n| n.contains(&ip))
}

/// Why `detection_clients` refuses a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// The TCP peer is not allowed (`::` for a request with no peer, which the network rule
    /// refuses before any route).
    Peer(IpAddr),
    /// The peer is allowed, but a forwarding header names a client that is not (`named`, the
    /// first such address). The named address is the client's text: it goes into the log only,
    /// never into an answer or the Home page, which name the peer (the proxy) instead.
    Forwarded { peer: IpAddr, named: IpAddr },
}

impl Refusal {
    /// The TCP peer: what answers and the Home page name.
    pub(crate) fn peer(self) -> IpAddr {
        match self {
            Refusal::Peer(ip) | Refusal::Forwarded { peer: ip, .. } => ip,
        }
    }
}

/// What `clients` refuses of a request: the peer, then every address of every forwarding
/// header; None lets it through. A request with no peer, or a forwarding header that cannot be
/// read (the network rule refuses both before any route), is refused at the peer (or `::`).
pub(crate) fn refusal(
    peer: Option<IpAddr>,
    headers: &HeaderMap,
    clients: &DetectionClients,
    lan: &Lan,
) -> Option<Refusal> {
    let Some(peer) = peer.map(|p| p.to_canonical()) else {
        return Some(Refusal::Peer(IpAddr::V6(std::net::Ipv6Addr::UNSPECIFIED)));
    };
    if !permits(clients, peer, lan) {
        return Some(Refusal::Peer(peer));
    }
    let Some(forwarded) = super::forwarded_addresses(headers) else {
        return Some(Refusal::Peer(peer));
    };
    forwarded
        .into_iter()
        .find(|ip| !permits(clients, *ip, lan))
        .map(|named| Refusal::Forwarded { peer, named })
}

/// What the setting allows, in words.
fn who(clients: &DetectionClients) -> &'static str {
    match clients {
        DetectionClients::ThisMachine => "this machine only",
        DetectionClients::Lan => "the local network",
        DetectionClients::List(_) => "the listed addresses only",
    }
}

/// What a refused client is told: the exact entry to add for a refused peer, never the current
/// list and never a forwarding header's value.
pub(crate) fn refusal_message(r: Refusal, clients: &DetectionClients) -> String {
    let allows = who(clients);
    match r {
        Refusal::Peer(ip) => {
            let entry = super::single_entry(ip);
            let example = DetectionClients::ThisMachine.with_addresses(&[ip]).json();
            format!(
                "Refused: this server's detection API answers {allows} (\"detection_clients\" \
                 in the config file), and this request comes from {ip}. If Blue Iris or another \
                 camera client runs there, add \"{entry}\" to \"detection_clients\" in the \
                 config file on the server, for example \"detection_clients\": {example}; it \
                 applies at once. To test detection from a browser, use the Test page (signed \
                 in)."
            )
        }
        Refusal::Forwarded { peer, .. } => format!(
            "Refused: this server's detection API answers {allows} (\"detection_clients\" in the \
             config file), and this request (from {peer}) has a forwarding header that names a \
             client outside it. A proxy in front of the detection API must forward allowed \
             clients only; add the client's address to \"detection_clients\" in the config file \
             on the server if it should be served."
        ),
    }
}

/// The `command` of a refused route's answer, as its handler would set it.
fn command_of(path: &str) -> &'static str {
    match path {
        "/v1/vision/detection" => "detect",
        "/v1/vision/custom/list" => "list",
        _ => "custom",
    }
}

/// Middleware of the `/v1/vision/*` routes (module doc).
pub(crate) async fn gate(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    let lan = state.network.snapshot();
    let clients = {
        let c = state.config_read();
        DetectionClients::effective(c.detection_clients.as_ref(), lan.container)
    };
    let peer = crate::server::peer_of(&req).map(|a| a.ip());
    let Some(why) = refusal(peer, req.headers(), &clients, &lan) else {
        return next.run(req).await;
    };
    let new = state.network.detection.note(why, Utc::now());
    if new {
        // This machine's own addresses may have changed (DHCP, a new adapter); a peer refused
        // before was checked against a fresh read already.
        state.network.kick();
    }
    let path = super::super::guard::path_for_log(req.uri().path());
    let text = log_text(why, &clients);
    // A new peer's first refusal has its own line (a refused Blue Iris shows up at once, also
    // after other refusals); repeats go through one throttle per kind.
    if let Some(dropped) = new.then(|| NEW_PEER_LOGS.allow_now()).flatten() {
        error!(
            peer = %why.peer(),
            path = %path,
            dropped,
            "refused a detection request from a client not refused before: {text}"
        );
    } else {
        match why {
            Refusal::Peer(ip) => {
                if let Some(dropped) = PEER_LOGS.allow_now() {
                    error!(peer = %ip, path = %path, dropped, "{text}");
                }
            }
            Refusal::Forwarded { peer, .. } => {
                if let Some(dropped) = FORWARDED_LOGS.allow_now() {
                    error!(peer = %peer, path = %path, dropped, "{text}");
                }
            }
        }
    }
    let mut body = VisionDetectionResponse::error(refusal_message(why, &clients));
    body.command = command_of(req.uri().path()).to_string();
    let answer = (StatusCode::FORBIDDEN, Json(body)).into_response();
    // The upload is discarded first when S2b's rule allows it (declared length within
    // `DISCARD_LIMIT`, a free `REFUSED_DRAINS` slot), so a refused Blue Iris reads the 403 on a
    // connection that stays usable instead of a reset mid-upload; otherwise the answer goes out
    // at once.
    crate::server::detect::drain_refused(&state.metrics, req).await;
    answer
}

/// The log text of refusal `why` (the forwarded address appears here only).
fn log_text(why: Refusal, clients: &DetectionClients) -> String {
    match why {
        Refusal::Peer(ip) => format!(
            "refused a detection request: detection_clients allows {} and {ip} is not in it, so \
             a Blue Iris there gets no detections and misses alerts; if it should be served, set \
             this line in the config file on the server (it applies at once): \
             \"detection_clients\": {}",
            who(clients),
            clients.with_addresses(&[ip]).json()
        ),
        Refusal::Forwarded { peer, named } => format!(
            "refused a detection request: it came through a proxy at {peer} whose forwarding \
             header names {named}, which detection_clients ({}) does not allow; if that client \
             should be served, add it to detection_clients in the config file on the server (it \
             applies at once)",
            who(clients)
        ),
    }
}

/// One refused peer: how often and when last, and the forwarded client its last refusal named
/// (kept to re-check, never shown).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Refused {
    pub(crate) ip: IpAddr,
    pub(crate) count: u64,
    pub(crate) last: DateTime<Utc>,
    pub(crate) forwarded: Option<IpAddr>,
}

/// The detection API's refused peers of this process (newest first, at most
/// [`MAX_REMEMBERED`]), for [`home_banner`].
#[derive(Debug, Default)]
pub(crate) struct Refusals(Mutex<Vec<Refused>>);

impl Refusals {
    /// Count refusal `why` at `now`, under its TCP peer; true when the peer is new (not
    /// remembered). When full, the peer refused least often goes (the oldest of those), so a
    /// stream of one-off addresses (IPv6 privacy addresses, a scan) never pushes out a Blue Iris
    /// refused on every alert.
    pub(crate) fn note(&self, why: Refusal, now: DateTime<Utc>) -> bool {
        let ip = why.peer();
        let forwarded = match why {
            Refusal::Forwarded { named, .. } => Some(named),
            Refusal::Peer(_) => None,
        };
        let mut list = self.0.lock_recover();
        let count = match list.iter().position(|r| r.ip == ip) {
            Some(i) => list.remove(i).count.saturating_add(1),
            None => {
                if list.len() >= MAX_REMEMBERED {
                    // Newest first, so from the back the first least-refused one is the oldest.
                    let least = (0..list.len())
                        .rev()
                        .min_by_key(|&i| list.get(i).map_or(u64::MAX, |r| r.count));
                    if let Some(i) = least {
                        list.remove(i);
                    }
                }
                1
            }
        };
        list.insert(
            0,
            Refused {
                ip,
                count,
                last: now,
                forwarded,
            },
        );
        list.truncate(MAX_REMEMBERED);
        count == 1
    }

    /// The remembered refusals, newest first.
    pub(crate) fn list(&self) -> Vec<Refused> {
        self.0.lock_recover().clone()
    }
}

/// The Home page's warning, one line per peer refused in the last [`SHOWN_FOR`] that the
/// current setting still refuses, each naming that peer and its own config line (never one
/// line folding several peers: any LAN host can get itself refused, and the admin should add
/// only the ones they know). A refusal through a proxy names the proxy and no line (the
/// forwarded address is client text). Empty when there are none, so it goes away once the line
/// is in the file.
pub(crate) fn banner(
    refused: &[Refused],
    clients: &DetectionClients,
    lan: &Lan,
    now: DateTime<Utc>,
    zone: crate::clock::Zone,
) -> Vec<String> {
    refused
        .iter()
        .filter(|r| now - r.last <= SHOWN_FOR)
        .filter_map(|r| {
            let seen = format!("{} refused, last {}", r.count, zone.display(r.last));
            if let Some(named) = r.forwarded
                && permits(clients, r.ip, lan)
            {
                return (!permits(clients, named, lan)).then(|| {
                    format!(
                        "{} ({seen}): a proxy there forwards a client that detection_clients \
                         does not allow; the log names it",
                        r.ip
                    )
                });
            }
            (!permits(clients, r.ip, lan)).then(|| {
                format!(
                    "{} ({seen}): if Blue Iris runs there, set \"detection_clients\": {}",
                    r.ip,
                    clients.with_addresses(&[r.ip]).json()
                )
            })
        })
        .collect()
}

/// [`banner`] for the current state (the Home page).
pub(crate) fn home_banner(state: &AppState) -> Vec<String> {
    let network: &NetworkState = &state.network;
    let lan = network.snapshot();
    let clients = {
        let c = state.config_read();
        DetectionClients::effective(c.detection_clients.as_ref(), lan.container)
    };
    banner(
        &network.detection.list(),
        &clients,
        &lan,
        Utc::now(),
        crate::clock::zone(),
    )
}

/// The query of [`test_detect`].
#[derive(Debug, serde::Deserialize)]
pub(crate) struct TestQuery {
    /// The model to run; absent or empty = the default model.
    #[serde(default)]
    model: Option<String>,
}

/// `POST /v1/test/detect[?model=<name>]` (module doc): the detection handlers behind sign-in.
pub(crate) async fn test_detect(
    State(state): State<Arc<AppState>>,
    query: Result<Params<TestQuery>, crate::server::answer::Refused>,
    headers: HeaderMap,
    upload: Upload,
) -> Response {
    let q = match query {
        Ok(Params(q)) => q,
        Err(e) => {
            let (status, message) = e.into_parts();
            return unreadable_model(&state, upload, status, message).await;
        }
    };
    match q.model.filter(|m| !m.trim().is_empty()) {
        Some(model) => detect_custom_for(Audience::SignedIn, state, model, headers, upload).await,
        None => detect_default_for(Audience::SignedIn, state, headers, upload).await,
    }
}

#[cfg(test)]
mod tests;
