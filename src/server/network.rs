//! The network rule (pure): which client addresses this server answers at all, before any route,
//! credential or body is looked at.
//!
//! - [`allowed`]: loopback and this machine's own addresses, link-local, the subnets of its
//!   interfaces (address + prefix, a [`Lan`] snapshot from [`lan`]) that lie wholly inside a
//!   private range ([`PRIVATE_RANGES`]: RFC 1918, IPv6 unique-local), plus the config file's
//!   `allowed_networks` (e.g. a VPN such as Tailscale's 100.64/10). So the rule is never wider
//!   than the built-in private ranges plus `allowed_networks` (this machine's own addresses
//!   aside): an adapter on a public or CGNAT subnet (a bridge-mode modem, a VPS, a VPN overlay)
//!   shares it with strangers, so only `allowed_networks` adds it ([`Lan::skipped`], logged with
//!   the entry). Every default gateway of this machine (IPv4 and IPv6, an `fe80::` one included)
//!   is refused next, also inside a subnet or a listed network: a router that forwards a port
//!   from the internet makes those clients arrive from its own address. Only an exact
//!   single-address (`/32`, `/128`) `allowed_networks` entry lets a gateway in. This machine is
//!   checked before its gateways (a PPP / RAS adapter can name itself as its gateway).
//!   Everything else is refused: other private subnets behind a router, public addresses, and,
//!   even when a listed network covers them, the unspecified, multicast and broadcast
//!   addresses. An IPv4 address mapped into IPv6 (`::ffff:a.b.c.d`) counts as that IPv4
//!   address.
//! - In a container ([`Lan::container`], `BOP_IN_CONTAINER=1` from `deploy/docker-entrypoint.sh`)
//!   every client arrives from the bridge network, so the rule is the built-in private ranges
//!   instead (loopback, RFC 1918, link-local, IPv6 unique-local) with no gateway refusal: the
//!   published port's binding is the gate there.
//! - [`forwarding_problem`]: the forwarding headers (`guard::PROXY_HEADERS`) are deny-only. When
//!   one names an address outside the rule, or holds an entry this cannot read (`unknown`, an
//!   obfuscated `_token`, garbage), the request is refused. A header never grants anything: a
//!   private address in it does not make a request local, and any client can send one.
//!
//! The router applies both to every request (`guard::network_rule`) and the accept loop applies
//! [`allowed`] to every connection (`guard::admit`), each reading the current snapshot; a refusal
//! that a fresh read could change ([`reread_could_help`]) asks [`lan`] for one. [`clients`] is the detection API's own allowlist on top.

use super::guard::PROXY_HEADERS;
use axum::http::HeaderMap;
use ipnet::{IpNet, Ipv4Net, Ipv6Net};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

pub(crate) mod clients;
pub(crate) mod lan;

/// The private ranges an adapter subnet must lie wholly inside to count as local: RFC 1918 and
/// IPv6 unique-local. A subnet anywhere else (a bridge-mode modem's or a VPS's public subnet, a
/// VPN overlay in a public or CGNAT range) is shared with strangers and needs
/// `allowed_networks`.
const PRIVATE_RANGES: [IpNet; 4] = [
    IpNet::V4(Ipv4Net::new_assert(Ipv4Addr::new(10, 0, 0, 0), 8)),
    IpNet::V4(Ipv4Net::new_assert(Ipv4Addr::new(172, 16, 0, 0), 12)),
    IpNet::V4(Ipv4Net::new_assert(Ipv4Addr::new(192, 168, 0, 0), 16)),
    IpNet::V6(Ipv6Net::new_assert(
        Ipv6Addr::new(0xfc00, 0, 0, 0, 0, 0, 0, 0),
        7,
    )),
];

/// One interface as the rule reads it: its addresses with their prefix and its default gateways.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Interface {
    pub(crate) addrs: Vec<IpNet>,
    pub(crate) gateways: Vec<IpAddr>,
}

/// What the rule knows of this machine's networks: one snapshot of its interfaces ([`lan`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Lan {
    /// On-link subnets (network form), without the ones [`Lan::from_interfaces`] leaves out.
    pub(crate) subnets: Vec<IpNet>,
    /// This machine's own addresses (canonical).
    pub(crate) own: Vec<IpAddr>,
    /// Every default gateway of every interface (canonical).
    pub(crate) gateways: Vec<IpAddr>,
    /// Adapter subnets that are not counted as local (not wholly inside a private range):
    /// logged when the table changes, with the `allowed_networks` entry that would add them.
    pub(crate) skipped: Vec<IpNet>,
    /// Running in a container: the built-in private ranges, no gateway refusal (module doc).
    pub(crate) container: bool,
}

impl Lan {
    /// The snapshot of an interface table (the pure part of [`lan`]'s reading).
    pub(crate) fn from_interfaces(list: &[Interface], container: bool) -> Self {
        let mut lan = Lan {
            container,
            ..Lan::default()
        };
        for iface in list {
            for net in &iface.addrs {
                let ip = net.addr().to_canonical();
                if !ip.is_unspecified() {
                    lan.own.push(ip);
                }
                match on_link_subnet(*net) {
                    Subnet::Local(n) => lan.subnets.push(n),
                    Subnet::Public(n) if !container => lan.skipped.push(n),
                    Subnet::Public(_) | Subnet::Nothing => {}
                }
            }
            lan.gateways.extend(
                iface
                    .gateways
                    .iter()
                    .map(|gw| gw.to_canonical())
                    .filter(|gw| !gw.is_unspecified()),
            );
        }
        // Sorted, so the same adapters listed in another order are the same table (no "local
        // network changed" line when the OS reorders them).
        for list in [&mut lan.own, &mut lan.gateways] {
            list.sort_unstable();
            list.dedup();
        }
        for list in [&mut lan.subnets, &mut lan.skipped] {
            list.sort_unstable();
            list.dedup();
        }
        lan
    }

    /// A fixed table for tests (`AppState::new`, the unit tests' `test_state`): this machine at
    /// `10.0.0.1/8`, `172.16.0.1/12`, `192.168.1.10/16` and `fd00::10/64`, gateways
    /// [`TEST_GATEWAYS`], not a container.
    #[doc(hidden)]
    pub(crate) fn for_tests() -> Self {
        let [gw4, gw6] = TEST_GATEWAYS;
        let iface = |addr: IpAddr, prefix: u8, gateways: Vec<IpAddr>| Interface {
            addrs: vec![IpNet::new_assert(addr, prefix)],
            gateways,
        };
        Lan::from_interfaces(
            &[
                iface(IpAddr::from([10, 0, 0, 1]), 8, Vec::new()),
                iface(IpAddr::from([172, 16, 0, 1]), 12, Vec::new()),
                iface(IpAddr::from([192, 168, 1, 10]), 16, vec![gw4]),
                iface(
                    IpAddr::V6(Ipv6Addr::new(0xfd00, 0, 0, 0, 0, 0, 0, 0x10)),
                    64,
                    vec![gw6],
                ),
            ],
            false,
        )
    }
}

/// The default gateways of [`Lan::for_tests`]: `192.168.1.254` and `fe80::fe`.
pub(crate) const TEST_GATEWAYS: [IpAddr; 2] = [
    IpAddr::V4(Ipv4Addr::new(192, 168, 1, 254)),
    IpAddr::V6(Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 0xfe)),
];

/// What an adapter's address + prefix adds to the rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Subnet {
    /// A subnet wholly inside [`PRIVATE_RANGES`] (network form): local.
    Local(IpNet),
    /// Any other subnet wider than one address: not local, logged with the entry that adds it.
    Public(IpNet),
    /// Nothing: loopback, link-local (both always allowed), multicast, unspecified, or a single
    /// address (only this machine's own, which always counts).
    Nothing,
}

/// `net` as an on-link subnet (module doc).
fn on_link_subnet(net: IpNet) -> Subnet {
    let net = net.trunc();
    let addr = net.addr().to_canonical();
    if addr.is_unspecified() || addr.is_multicast() || addr.is_loopback() || link_local(addr) {
        return Subnet::Nothing;
    }
    if PRIVATE_RANGES.iter().any(|r| r.contains(&net)) {
        Subnet::Local(net)
    } else if net.prefix_len() < net.max_prefix_len() {
        Subnet::Public(net)
    } else {
        Subnet::Nothing
    }
}

/// The rule's verdict on one address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    Allowed,
    /// Outside the local network.
    Outside,
    /// A default gateway of this machine (module doc).
    Gateway,
}

/// The rule for a client at `ip`, with `extra` the parsed `allowed_networks` and `lan` the
/// current snapshot (module doc).
pub(crate) fn verdict(ip: IpAddr, extra: &[IpNet], lan: &Lan) -> Verdict {
    let ip = ip.to_canonical();
    if ip.is_unspecified() || ip.is_multicast() || ip == IpAddr::V4(Ipv4Addr::BROADCAST) {
        return Verdict::Outside;
    }
    let listed = || extra.iter().any(|net| net.contains(&ip));
    if lan.container {
        return if local(ip) || listed() {
            Verdict::Allowed
        } else {
            Verdict::Outside
        };
    }
    // This machine first: a PPP / RAS adapter can name its own address as its gateway.
    if ip.is_loopback() || lan.own.contains(&ip) {
        return Verdict::Allowed;
    }
    if lan.gateways.contains(&ip) {
        let exact = extra
            .iter()
            .any(|n| n.prefix_len() == n.max_prefix_len() && n.addr() == ip);
        return if exact {
            Verdict::Allowed
        } else {
            Verdict::Gateway
        };
    }
    let on_link = link_local(ip) || lan.subnets.iter().any(|n| n.contains(&ip));
    if on_link || listed() {
        Verdict::Allowed
    } else {
        Verdict::Outside
    }
}

/// Whether this server answers a client at `ip` ([`verdict`]).
pub(crate) fn allowed(ip: IpAddr, extra: &[IpNet], lan: &Lan) -> bool {
    verdict(ip, extra, lan) == Verdict::Allowed
}

/// Whether a fresh read of the adapters could let a refused client at `ip` in: only a private,
/// unique-local or link-local address can come from an adapter subnet (a gateway never does),
/// so only those ask the refresher ([`lan::NetworkState::kick`]).
pub(crate) fn reread_could_help(ip: IpAddr) -> bool {
    match ip.to_canonical() {
        IpAddr::V4(v4) => v4.is_private() || v4.is_link_local(),
        IpAddr::V6(v6) => unique_local(v6) || link_local_v6(v6),
    }
}

/// The built-in private ranges of a container, for a canonical address.
fn local(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            // 127/8, 10/8, 172.16/12, 192.168/16, 169.254/16.
            v4.is_loopback() || v4.is_private() || v4.is_link_local()
        }
        IpAddr::V6(v6) => v6.is_loopback() || unique_local(v6) || link_local_v6(v6),
    }
}

/// `169.254/16` or `fe80::/10`, for a canonical address.
fn link_local(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_link_local(),
        IpAddr::V6(v6) => link_local_v6(v6),
    }
}

/// `fc00::/7`.
fn unique_local(ip: Ipv6Addr) -> bool {
    ip.segments()[0] & 0xfe00 == 0xfc00
}

/// `fe80::/10`.
fn link_local_v6(ip: Ipv6Addr) -> bool {
    ip.segments()[0] & 0xffc0 == 0xfe80
}

/// What is wrong with a forwarding header. The value itself is never kept: it is the client's
/// text and goes into no answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Problem {
    /// It names this address, outside the rule.
    Outside(IpAddr),
    /// It says `unknown`.
    Unknown,
    /// It holds an obfuscated identifier (`_token`).
    Obfuscated,
    /// It holds something that is no address.
    Unreadable,
}

impl std::fmt::Display for Problem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Problem::Outside(_) => write!(f, "names a client outside the local network"),
            Problem::Unknown => write!(f, "names an unknown client"),
            Problem::Obfuscated => write!(f, "names a hidden (obfuscated) client"),
            Problem::Unreadable => write!(f, "holds a client address that cannot be read"),
        }
    }
}

/// Every address the forwarding headers name, each with its header's name, in header order;
/// the first header that cannot be read ends it with that header's [`Problem`].
fn forwarded(headers: &HeaderMap) -> Result<Vec<(&'static str, IpAddr)>, (&'static str, Problem)> {
    let mut out = Vec::new();
    for name in PROXY_HEADERS {
        for value in headers.get_all(name) {
            let Ok(text) = value.to_str() else {
                return Err((name, Problem::Unreadable));
            };
            let nodes = if name == "forwarded" {
                forwarded_nodes(text)
            } else {
                list_nodes(text)
            };
            out.extend(
                nodes
                    .map_err(|p| (name, p))?
                    .into_iter()
                    .map(|ip| (name, ip)),
            );
        }
    }
    Ok(out)
}

/// The canonical addresses the forwarding headers name; None when one cannot be read (the
/// network rule refuses such a request before any route).
pub(crate) fn forwarded_addresses(headers: &HeaderMap) -> Option<Vec<IpAddr>> {
    forwarded(headers)
        .ok()
        .map(|v| v.into_iter().map(|(_, ip)| ip.to_canonical()).collect())
}

/// The first forwarding header (its name, from `guard::PROXY_HEADERS`) that refuses the request,
/// and why; `None` when every address in every occurrence of every such header is [`allowed`].
pub(crate) fn forwarding_problem(
    headers: &HeaderMap,
    extra: &[IpNet],
    lan: &Lan,
) -> Option<(&'static str, Problem)> {
    match forwarded(headers) {
        Err(problem) => Some(problem),
        Ok(nodes) => nodes
            .into_iter()
            .find(|(_, ip)| !allowed(*ip, extra, lan))
            .map(|(name, ip)| (name, Problem::Outside(ip.to_canonical()))),
    }
}

/// The addresses of an `X-Forwarded-For` / `X-Real-IP` value (and of the CDN headers, which
/// hold one): a comma list of nodes, every one of which must be an address (an empty entry is
/// unreadable too).
fn list_nodes(text: &str) -> Result<Vec<IpAddr>, Problem> {
    text.split(',').map(|n| node(n.trim())).collect()
}

/// The `for=` addresses of a `Forwarded` value (RFC 7239): comma-separated elements of
/// `;`-separated `key=value` pairs, keys in any case, values a token or a quoted string. Empty
/// list elements are allowed (the RFC's list syntax); a pair without `=` or an empty `for` is
/// unreadable. Other keys (`by`, `proto`, `host`) are not looked at.
fn forwarded_nodes(text: &str) -> Result<Vec<IpAddr>, Problem> {
    let mut out = Vec::new();
    for pair in split_outside_quotes(text)? {
        let pair = pair.trim();
        if pair.is_empty() {
            continue;
        }
        let (key, value) = pair.split_once('=').ok_or(Problem::Unreadable)?;
        if !key.trim().eq_ignore_ascii_case("for") {
            continue;
        }
        out.push(node(&unquote(value.trim())?)?);
    }
    Ok(out)
}

/// `text` split at every `,` and `;` that is not inside a quoted string. An unterminated quote
/// is unreadable.
fn split_outside_quotes(text: &str) -> Result<Vec<&str>, Problem> {
    let mut parts = Vec::new();
    let (mut start, mut quoted, mut escaped) = (0, false, false);
    for (i, c) in text.char_indices() {
        if escaped {
            escaped = false;
        } else if quoted && c == '\\' {
            escaped = true;
        } else if c == '"' {
            quoted = !quoted;
        } else if !quoted && (c == ',' || c == ';') {
            parts.push(&text[start..i]);
            start = i + 1;
        }
    }
    if quoted {
        return Err(Problem::Unreadable);
    }
    parts.push(&text[start..]);
    Ok(parts)
}

/// A token, or the content of a quoted string with its `\` escapes undone.
fn unquote(value: &str) -> Result<String, Problem> {
    let Some(inner) = value.strip_prefix('"') else {
        return if value.contains('"') {
            Err(Problem::Unreadable)
        } else {
            Ok(value.to_string())
        };
    };
    let inner = inner.strip_suffix('"').ok_or(Problem::Unreadable)?;
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => out.push(chars.next().ok_or(Problem::Unreadable)?),
            '"' => return Err(Problem::Unreadable),
            c => out.push(c),
        }
    }
    Ok(out)
}

/// One node: `a.b.c.d`, `a.b.c.d:port`, `v6`, `[v6]` or `[v6]:port` (a `%zone` of an IPv6
/// address is dropped), `unknown` in any case, or an obfuscated `_token`.
fn node(text: &str) -> Result<IpAddr, Problem> {
    if text.eq_ignore_ascii_case("unknown") {
        return Err(Problem::Unknown);
    }
    if text.starts_with('_') {
        return Err(Problem::Obfuscated);
    }
    if let Ok(ip) = text.parse::<IpAddr>() {
        return Ok(ip);
    }
    let port_ok = |p: &str| !p.is_empty() && p.len() <= 5 && p.bytes().all(|b| b.is_ascii_digit());
    if let Some(rest) = text.strip_prefix('[') {
        let (inside, after) = rest.split_once(']').ok_or(Problem::Unreadable)?;
        if !after.is_empty() && !after.strip_prefix(':').is_some_and(port_ok) {
            return Err(Problem::Unreadable);
        }
        return v6_with_zone(inside).map(IpAddr::V6);
    }
    if let Some((host, port)) = text.split_once(':')
        && !port.contains(':')
    {
        let v4 = host.parse::<Ipv4Addr>().map_err(|_| Problem::Unreadable)?;
        return if port_ok(port) {
            Ok(IpAddr::V4(v4))
        } else {
            Err(Problem::Unreadable)
        };
    }
    v6_with_zone(text).map(IpAddr::V6)
}

/// An IPv6 address, with an optional non-empty `%zone` that is dropped.
fn v6_with_zone(text: &str) -> Result<Ipv6Addr, Problem> {
    let (addr, zone) = text.split_once('%').unwrap_or((text, "x"));
    if zone.is_empty() {
        return Err(Problem::Unreadable);
    }
    addr.parse().map_err(|_| Problem::Unreadable)
}

/// Why a request is refused ([`refusal`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// The request has no peer address (it did not come through the listener).
    NoPeer,
    /// The peer is outside the rule.
    Peer(IpAddr),
    /// The peer is a default gateway of this machine.
    Gateway(IpAddr),
    /// The peer is inside, but a forwarding header (named) refuses the request.
    Header {
        peer: IpAddr,
        header: &'static str,
        problem: Problem,
    },
}

/// The rule for one request: its peer, then its forwarding headers. `None` passes.
pub(crate) fn refusal(
    peer: Option<IpAddr>,
    headers: &HeaderMap,
    extra: &[IpNet],
    lan: &Lan,
) -> Option<Refusal> {
    let Some(peer) = peer else {
        return Some(Refusal::NoPeer);
    };
    match verdict(peer, extra, lan) {
        Verdict::Allowed => {}
        Verdict::Outside => return Some(Refusal::Peer(peer.to_canonical())),
        Verdict::Gateway => return Some(Refusal::Gateway(peer.to_canonical())),
    }
    forwarding_problem(headers, extra, lan).map(|(header, problem)| Refusal::Header {
        peer: peer.to_canonical(),
        header,
        problem,
    })
}

/// The `allowed_networks` entry that lets `ip` alone in (`/32` or `/128`).
pub(crate) fn single_entry(ip: IpAddr) -> String {
    IpNet::from(ip.to_canonical()).to_string()
}

/// What the refused client is told: what happened and the exact `allowed_networks` entry that
/// would let it in. Names the peer address (the client knows it anyway) and the header, never a
/// header's value, and never the current config.
pub(crate) fn refusal_message(r: Refusal) -> String {
    const FIX: &str = "If this client should be served (a VPN such as Tailscale, or another \
                       network of your own), add its network to \"allowed_networks\" in the \
                       config file on the server, for example \"allowed_networks\": \
                       [\"100.64.0.0/10\"]; it applies at once.";
    match r {
        Refusal::NoPeer => format!(
            "Refused: this server only answers its local network, and this request has no \
             client address to check. {FIX}"
        ),
        Refusal::Peer(ip) => {
            let entry = single_entry(ip);
            format!(
                "Refused: this server only answers its local network (this machine, the private \
                 subnets of its network adapters and link-local addresses), and your address \
                 ({ip}) is outside it. If this client should be served (a VPN such as Tailscale, \
                 another network of your own behind a router, or a public subnet this server is \
                 on), add \"{entry}\" (or its whole network) to \
                 \"allowed_networks\" in the config file on the server, for example \
                 \"allowed_networks\": [\"{entry}\"]; it applies at once."
            )
        }
        Refusal::Gateway(ip) => {
            let entry = single_entry(ip);
            format!(
                "Refused: this server only answers its local network, and your address ({ip}) \
                 is a default gateway (router) of this server: a router that forwards a port \
                 from the internet makes those clients arrive from its address. If the router itself should be served, add \"{entry}\" to \
                 \"allowed_networks\" in the config file on the server, for example \
                 \"allowed_networks\": [\"{entry}\"] (only this exact single address lets a \
                 gateway in; a wider network does not); it applies at once."
            )
        }
        Refusal::Header {
            peer,
            header,
            problem,
        } => format!(
            "Refused: this server only answers its local network, and this request (from \
             {peer}) has a {header} header that {problem}. A proxy in front of this server must \
             forward clients of the local network only. {FIX}"
        ),
    }
}

#[cfg(test)]
mod router_tests;

#[cfg(test)]
mod tests;
