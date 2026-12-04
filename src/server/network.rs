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
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    fn nets(list: &[&str]) -> Vec<IpNet> {
        list.iter().map(|n| n.parse().unwrap()).collect()
    }

    fn iface(addrs: &[&str], gateways: &[&str]) -> Interface {
        Interface {
            addrs: nets(addrs),
            gateways: gateways.iter().map(|g| ip(g)).collect(),
        }
    }

    /// A container with no interface known: the built-in private ranges.
    fn container() -> Lan {
        Lan {
            container: true,
            ..Lan::default()
        }
    }

    /// A box with a wired LAN (IPv4 + IPv6, both gateways), Wi-Fi on another subnet, a Hyper-V /
    /// WSL switch and loopback.
    fn home() -> Lan {
        Lan::from_interfaces(
            &[
                iface(
                    &["192.168.1.10/24", "fe80::10/64", "2a02:1234:5678:1::10/64"],
                    &["192.168.1.1", "fe80::1"],
                ),
                iface(&["10.20.0.5/16"], &["10.20.0.1"]),
                iface(&["172.29.160.1/20"], &[]),
                iface(&["127.0.0.1/8", "::1/128"], &[]),
            ],
            false,
        )
    }

    #[test]
    fn the_lan_is_this_machines_subnets_and_nothing_else() {
        let lan = home();
        for a in [
            "127.0.0.1",
            "::1",
            "::ffff:127.0.0.1",
            "192.168.1.10",
            "192.168.1.20",
            "192.168.1.255",
            "::ffff:192.168.1.20",
            "10.20.5.5",
            "172.29.170.3",
            "2a02:1234:5678:1::10",
            "169.254.3.4",
            "fe80::5",
        ] {
            assert_eq!(verdict(ip(a), &[], &lan), Verdict::Allowed, "{a}");
        }
        for a in [
            // Another private subnet behind a router, unique-local without an adapter there.
            "192.168.2.5",
            "10.21.0.1",
            "172.16.0.5",
            "fd00::5",
            // A public subnet of an adapter needs `allowed_networks`.
            "2a02:1234:5678:1::99",
            "2a02:1234:5678:2::1",
            "8.8.8.8",
            "100.64.0.1",
            "0.0.0.0",
            "255.255.255.255",
            "224.0.0.1",
            "::",
            "ff02::1",
            "64:ff9b::c0a8:114",
        ] {
            assert_eq!(verdict(ip(a), &[], &lan), Verdict::Outside, "{a}");
        }
        // Every gateway, an fe80 one and one inside an on-link subnet included.
        for a in ["192.168.1.1", "::ffff:192.168.1.1", "fe80::1", "10.20.0.1"] {
            assert_eq!(verdict(ip(a), &[], &lan), Verdict::Gateway, "{a}");
        }
    }

    /// A bridge-mode modem, a VPS on a shared public subnet, a VPN overlay in a public or CGNAT
    /// range: the adapter's subnet is not local (strangers share it), only this machine's own
    /// address on it is, until `allowed_networks` lists it. The skipped subnets are named.
    #[test]
    fn a_public_subnet_needs_allowed_networks() {
        let lan = Lan::from_interfaces(
            &[
                iface(
                    &["203.0.113.10/24", "2a02:1234:5678:1::10/64"],
                    &["203.0.113.1"],
                ),
                iface(&["100.100.1.2/10"], &[]),
                iface(&["10.8.0.2/24", "fd12:3456::2/64"], &[]),
                iface(&["169.254.7.7/16", "fe80::7/64", "127.0.0.1/8"], &[]),
            ],
            false,
        );
        for a in ["203.0.113.20", "2a02:1234:5678:1::20", "100.64.0.5"] {
            assert_eq!(verdict(ip(a), &[], &lan), Verdict::Outside, "{a}");
        }
        for a in [
            "203.0.113.10",
            "2a02:1234:5678:1::10",
            "100.100.1.2",
            "10.8.0.7",
            "fd12:3456::9",
        ] {
            assert_eq!(verdict(ip(a), &[], &lan), Verdict::Allowed, "{a}");
        }
        assert_eq!(
            lan.skipped,
            nets(&["100.64.0.0/10", "203.0.113.0/24", "2a02:1234:5678:1::/64"])
        );
        let listed = nets(&["203.0.113.0/24"]);
        assert!(allowed(ip("203.0.113.20"), &listed, &lan));
        // The gateway is still refused.
        assert_eq!(verdict(ip("203.0.113.1"), &listed, &lan), Verdict::Gateway);
    }

    /// Whatever the adapters, the rule answers nothing the built-in private ranges (the rule
    /// before adapter subnets) and `allowed_networks` would not, except this machine's own
    /// addresses (a connection from one is this machine).
    #[test]
    fn the_rule_is_never_wider_than_the_private_ranges_and_the_list() {
        let tables = [
            home(),
            Lan::for_tests(),
            Lan::from_interfaces(
                &[
                    iface(&["203.0.113.10/24", "2a02:1234:5678:1::10/64"], &[]),
                    iface(&["100.100.1.2/10", "198.18.0.1/15"], &[]),
                    iface(&["11.1.1.1/8", "172.32.0.1/11", "192.169.0.1/16"], &[]),
                    iface(&["2001:0:4136:e378::1/32", "2002:c000:204::1/16"], &[]),
                    iface(&["fc00::1/6", "fec0::1/10", "1.2.3.4/1", "::2/0"], &[]),
                ],
                false,
            ),
        ];
        let probes = [
            "8.8.8.8",
            "1.2.3.5",
            "11.2.2.2",
            "100.64.0.5",
            "100.127.255.1",
            "198.18.5.5",
            "203.0.113.20",
            "172.32.5.5",
            "172.15.0.1",
            "192.169.5.5",
            "2a02:1234:5678:1::20",
            "2a00::2",
            "2001:0:4136:e378::2",
            "2002:c000:205::1",
            "64:ff9b::c0a8:114",
            "fec0::2",
            "fe00::1",
            "f800::1",
            "192.168.1.20",
            "10.1.2.3",
            "172.20.0.1",
            "fd00::5",
            "169.254.1.1",
            "fe80::5",
            "127.0.0.2",
        ];
        for lan in &tables {
            for extra in [Vec::new(), nets(&["198.51.100.0/24"])] {
                for p in probes {
                    let a = ip(p).to_canonical();
                    if allowed(a, &extra, lan) && !lan.own.contains(&a) {
                        assert!(
                            local(a) || extra.iter().any(|n| n.contains(&a)),
                            "{p} answered beyond the private ranges: {lan:?}"
                        );
                    }
                }
            }
        }
    }

    /// This machine counts before its gateways: a PPP / RAS adapter on Windows can name its own
    /// address as its gateway.
    #[test]
    fn this_machine_counts_before_its_gateways() {
        let lan = Lan::from_interfaces(
            &[
                iface(&["10.9.0.5/32"], &["10.9.0.5"]),
                iface(&["127.0.0.1/8"], &["127.0.0.1"]),
            ],
            false,
        );
        assert_eq!(verdict(ip("10.9.0.5"), &[], &lan), Verdict::Allowed);
        assert_eq!(verdict(ip("127.0.0.1"), &[], &lan), Verdict::Allowed);
    }

    #[test]
    fn only_an_exact_entry_lets_a_gateway_in() {
        let lan = home();
        for wide in [
            nets(&["192.168.1.0/24"]),
            nets(&["192.168.0.0/16", "fe80::/10"]),
            nets(&["0.0.0.0/1", "128.0.0.0/1", "::/1", "8000::/1"]),
        ] {
            assert!(!allowed(ip("192.168.1.1"), &wide, &lan), "{wide:?}");
            assert!(!allowed(ip("fe80::1"), &wide, &lan), "{wide:?}");
        }
        let exact = nets(&["192.168.1.1/32", "fe80::1/128"]);
        assert!(allowed(ip("192.168.1.1"), &exact, &lan));
        assert!(allowed(ip("::ffff:192.168.1.1"), &exact, &lan));
        assert!(allowed(ip("fe80::1"), &exact, &lan));
        // The entry lets that gateway in, not the other one.
        assert!(!allowed(ip("10.20.0.1"), &exact, &lan));
    }

    #[test]
    fn an_interface_that_appears_later_counts_from_the_next_snapshot() {
        let before = home();
        assert!(!allowed(ip("10.50.0.7"), &[], &before));
        let mut table = vec![iface(&["192.168.1.10/24"], &["192.168.1.1"])];
        table.push(iface(&["10.50.0.2/24"], &[]));
        let after = Lan::from_interfaces(&table, false);
        assert!(allowed(ip("10.50.0.7"), &[], &after));
        assert!(allowed(ip("192.168.1.20"), &[], &after));
        // A new IPv6 (temporary) address on a known adapter is this machine at once.
        let temp = Lan::from_interfaces(&[iface(&["2a02:1234:5678:1::beef/128"], &[])], false);
        assert!(allowed(ip("2a02:1234:5678:1::beef"), &[], &temp));
    }

    #[test]
    fn the_same_adapters_in_another_order_are_the_same_table() {
        let a = iface(&["192.168.1.10/24", "fd00::10/64"], &["192.168.1.1"]);
        let b = iface(
            &["10.50.0.2/24", "192.168.1.11/24"],
            &["fe80::1", "192.168.1.1"],
        );
        let one = Lan::from_interfaces(&[a.clone(), b.clone()], false);
        let other = Lan::from_interfaces(&[b, a], false);
        assert_eq!(one, other);
        assert_eq!(one.gateways.len(), 2, "{:?}", one.gateways);
        assert_eq!(one.subnets.len(), 3, "{:?}", one.subnets);
    }

    #[test]
    fn tunnels_and_short_prefixes_are_no_subnet() {
        let lan = Lan::from_interfaces(
            &[iface(
                &[
                    "2001:0:4136:e378:8000:63bf:3fff:fdd2/32",
                    "2002:c000:204::1/16",
                    "2002:c000:204::1/48",
                    "64:ff9b::1/96",
                    "1.2.3.4/4",
                    "2a00::1/16",
                    "0.0.0.0/0",
                ],
                &[],
            )],
            false,
        );
        assert!(lan.subnets.is_empty(), "{:?}", lan.subnets);
        for a in [
            "2001:0:4136:e378::1",
            "2002:c000:205::1",
            "1.2.3.5",
            "2a00::2",
        ] {
            assert!(!allowed(ip(a), &[], &lan), "{a}");
        }
        // Their own addresses still are this machine.
        assert!(allowed(ip("1.2.3.4"), &[], &lan));
        assert!(allowed(ip("2002:c000:204::1"), &[], &lan));
    }

    /// In a container (`BOP_IN_CONTAINER`) every client arrives from the bridge network: the
    /// built-in private ranges, no gateway refusal, so a LAN client behind Docker's proxy and
    /// the bridge gateway itself are served.
    #[test]
    fn a_container_keeps_the_private_ranges() {
        let mut lan = container();
        lan.gateways = vec![ip("172.17.0.1")];
        assert!(allowed(ip("172.17.0.1"), &[], &lan));
        assert!(allowed(ip("192.168.1.50"), &[], &lan));
        assert!(!allowed(ip("8.8.8.8"), &[], &lan));
    }

    #[test]
    fn the_container_ranges_are_allowed_and_nothing_else() {
        let lan = container();
        for a in [
            "127.0.0.1",
            "127.255.255.254",
            "10.0.0.0",
            "10.255.255.255",
            "172.16.0.0",
            "172.20.1.2",
            "172.31.255.255",
            "192.168.0.0",
            "192.168.1.2",
            "192.168.255.255",
            "169.254.0.1",
            "169.254.255.254",
            "::1",
            "fe80::1",
            "febf:ffff::1",
            "fc00::1",
            "fd00::1",
            "fdff:ffff::1",
            "::ffff:192.168.1.2",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.5",
        ] {
            assert!(allowed(ip(a), &[], &lan), "{a} should be allowed");
        }
        for a in [
            "8.8.8.8",
            "1.1.1.1",
            "203.0.113.5",
            "9.255.255.255",
            "11.0.0.0",
            "172.15.255.255",
            "172.32.0.0",
            "192.167.255.255",
            "192.169.0.0",
            "169.253.255.255",
            "169.255.0.0",
            "100.64.0.1",
            "100.127.255.254",
            "0.0.0.0",
            "255.255.255.255",
            "224.0.0.1",
            "239.255.255.250",
            "::",
            "::ffff:8.8.8.8",
            "::ffff:0.0.0.0",
            // IPv4-compatible (deprecated), not mapped: not taken for 127.0.0.1.
            "::127.0.0.1",
            "64:ff9b::808:808",
            "64:ff9b::c0a8:102",
            "2001:db8::1",
            "2606:4700::1111",
            "fec0::1",
            "fe7f:ffff::1",
            "fec0:ffff::1",
            "fbff:ffff::1",
            "fe00::1",
            "ff02::1",
            "ff05::1:3",
        ] {
            assert!(!allowed(ip(a), &[], &lan), "{a} should be refused");
        }
    }

    #[test]
    fn listed_networks_add_to_the_rule() {
        let lan = Lan::default();
        let tailscale = nets(&["100.64.0.0/10", "fd7a:115c:a1e0::/48"]);
        assert!(!allowed(ip("100.64.0.1"), &[], &lan));
        assert!(allowed(ip("100.64.0.1"), &tailscale, &lan));
        assert!(allowed(ip("::ffff:100.100.1.2"), &tailscale, &lan));
        assert!(allowed(ip("100.127.255.255"), &tailscale, &lan));
        assert!(!allowed(ip("100.128.0.0"), &tailscale, &lan));
        assert!(!allowed(ip("8.8.8.8"), &tailscale, &lan));
        // A single address (`/32`) and an IPv6 one.
        assert!(allowed(ip("203.0.113.5"), &nets(&["203.0.113.5/32"]), &lan));
        assert!(!allowed(
            ip("203.0.113.6"),
            &nets(&["203.0.113.5/32"]),
            &lan
        ));
        assert!(allowed(ip("2001:db8::1"), &nets(&["2001:db8::/32"]), &lan));
        // A listed network never opens the unspecified, multicast or broadcast addresses.
        let wide = nets(&["0.0.0.0/1", "128.0.0.0/1", "::/1", "8000::/1"]);
        assert!(allowed(ip("8.8.8.8"), &wide, &lan));
        for a in ["0.0.0.0", "255.255.255.255", "224.0.0.1", "::", "ff02::1"] {
            assert!(!allowed(ip(a), &wide, &lan), "{a}");
        }
    }

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.append(
                axum::http::HeaderName::from_bytes(k.as_bytes()).unwrap(),
                HeaderValue::from_str(v).unwrap(),
            );
        }
        h
    }

    fn check(pairs: &[(&str, &str)]) -> Option<(&'static str, Problem)> {
        forwarding_problem(&headers(pairs), &[], &Lan::for_tests())
    }

    #[test]
    fn private_forwarded_addresses_pass() {
        assert_eq!(check(&[]), None);
        for (name, value) in [
            ("x-forwarded-for", "192.168.1.9"),
            ("X-Forwarded-For", "192.168.1.9, 10.0.0.1 ,127.0.0.1"),
            ("x-forwarded-for", "192.168.1.9:51234"),
            ("x-forwarded-for", "fd00::1"),
            ("x-forwarded-for", "[fd00::1]:443"),
            ("x-forwarded-for", "[fe80::1%eth0]"),
            ("x-forwarded-for", "fe80::1%25"),
            ("x-forwarded-for", "::ffff:192.168.1.9"),
            ("x-real-ip", "10.1.2.3"),
            ("forwarded", "for=192.168.1.9"),
            ("Forwarded", "For=192.168.1.9;proto=https;by=10.0.0.1"),
            ("forwarded", "for=\"[fd00::1]:4711\""),
            ("forwarded", "for=\"192.168.1.9:80\", for=10.0.0.2"),
            ("forwarded", "FOR=\"10.0.0.2\";host=\"a,b;c\""),
            ("forwarded", "proto=https;host=example.test"),
            ("forwarded", "for=10.0.0.2, , for=10.0.0.3"),
            ("forwarded", "for=\"\\1\\0.0.0.4\""),
        ] {
            assert_eq!(check(&[(name, value)]), None, "{name}: {value}");
        }
        // A listed network passes in a header too.
        let h = headers(&[("x-forwarded-for", "100.64.0.9")]);
        let lan = Lan::for_tests();
        assert_eq!(
            forwarding_problem(&h, &nets(&["100.64.0.0/10"]), &lan),
            None
        );
        assert!(forwarding_problem(&h, &[], &lan).is_some());
    }

    #[test]
    fn public_or_unreadable_forwarded_addresses_refuse() {
        let outside = |a: &str| Problem::Outside(ip(a));
        for (pairs, want) in [
            (
                vec![("x-forwarded-for", "8.8.8.8")],
                ("x-forwarded-for", outside("8.8.8.8")),
            ),
            (
                vec![("x-forwarded-for", "192.168.1.9, 8.8.8.8")],
                ("x-forwarded-for", outside("8.8.8.8")),
            ),
            (
                vec![("x-forwarded-for", "8.8.8.8:443")],
                ("x-forwarded-for", outside("8.8.8.8")),
            ),
            // The second occurrence of a header counts as much as the first.
            (
                vec![
                    ("x-forwarded-for", "192.168.1.9"),
                    ("x-forwarded-for", "203.0.113.5"),
                ],
                ("x-forwarded-for", outside("203.0.113.5")),
            ),
            (
                vec![("x-forwarded-for", "[2001:db8::1]:80")],
                ("x-forwarded-for", outside("2001:db8::1")),
            ),
            (
                vec![("x-forwarded-for", "::ffff:8.8.8.8")],
                ("x-forwarded-for", outside("8.8.8.8")),
            ),
            (
                vec![("x-forwarded-for", "64:ff9b::808:808")],
                ("x-forwarded-for", outside("64:ff9b::808:808")),
            ),
            (
                vec![("x-forwarded-for", "unknown")],
                ("x-forwarded-for", Problem::Unknown),
            ),
            (
                vec![("x-forwarded-for", "10.0.0.1,")],
                ("x-forwarded-for", Problem::Unreadable),
            ),
            (
                vec![("x-forwarded-for", "")],
                ("x-forwarded-for", Problem::Unreadable),
            ),
            (
                vec![("x-forwarded-for", "localhost")],
                ("x-forwarded-for", Problem::Unreadable),
            ),
            (
                vec![("x-forwarded-for", "10.0.0.1:port")],
                ("x-forwarded-for", Problem::Unreadable),
            ),
            (
                vec![("x-forwarded-for", "[fd00::1]x")],
                ("x-forwarded-for", Problem::Unreadable),
            ),
            (
                vec![("x-forwarded-for", "[fd00::1")],
                ("x-forwarded-for", Problem::Unreadable),
            ),
            (
                vec![("x-forwarded-for", "fe80::1%")],
                ("x-forwarded-for", Problem::Unreadable),
            ),
            (
                vec![("x-forwarded-for", "10.0.0.1:123456")],
                ("x-forwarded-for", Problem::Unreadable),
            ),
            (
                vec![("x-real-ip", "8.8.4.4")],
                ("x-real-ip", outside("8.8.4.4")),
            ),
            (
                vec![("x-real-ip", "garbage")],
                ("x-real-ip", Problem::Unreadable),
            ),
            (
                vec![("CF-Connecting-IP", "8.8.8.8")],
                ("cf-connecting-ip", outside("8.8.8.8")),
            ),
            (
                vec![("True-Client-IP", "2001:db8::5")],
                ("true-client-ip", outside("2001:db8::5")),
            ),
            (
                vec![("X-Client-IP", "unknown")],
                ("x-client-ip", Problem::Unknown),
            ),
            (
                vec![("X-Cluster-Client-IP", "203.0.113.9:80")],
                ("x-cluster-client-ip", outside("203.0.113.9")),
            ),
            (
                vec![("Fastly-Client-IP", "nope")],
                ("fastly-client-ip", Problem::Unreadable),
            ),
            // A default gateway in a header is refused like the peer would be.
            (
                vec![("x-forwarded-for", "192.168.1.254")],
                ("x-forwarded-for", outside("192.168.1.254")),
            ),
            (
                vec![("forwarded", "for=8.8.8.8")],
                ("forwarded", outside("8.8.8.8")),
            ),
            (
                vec![("Forwarded", "FoR=\"[2001:db8:cafe::17]:4711\"")],
                ("forwarded", outside("2001:db8:cafe::17")),
            ),
            (
                vec![("forwarded", "for=192.168.1.9;proto=http, for=198.51.100.17")],
                ("forwarded", outside("198.51.100.17")),
            ),
            (
                vec![("forwarded", "proto=https;for=10.0.0.1;for=8.8.8.8")],
                ("forwarded", outside("8.8.8.8")),
            ),
            (
                vec![("forwarded", "for=unknown")],
                ("forwarded", Problem::Unknown),
            ),
            (
                vec![("forwarded", "for=\"UNKNOWN\"")],
                ("forwarded", Problem::Unknown),
            ),
            (
                vec![("forwarded", "for=_hidden")],
                ("forwarded", Problem::Obfuscated),
            ),
            (
                vec![("forwarded", "for=\"_SEVKISEK\"")],
                ("forwarded", Problem::Obfuscated),
            ),
            (
                vec![("forwarded", "for=\"[fd00::1]:_obfport\"")],
                ("forwarded", Problem::Unreadable),
            ),
            (
                vec![("forwarded", "for=")],
                ("forwarded", Problem::Unreadable),
            ),
            (
                vec![("forwarded", "for=\"10.0.0.1")],
                ("forwarded", Problem::Unreadable),
            ),
            (
                vec![("forwarded", "for=10.0.0.1\"x\"")],
                ("forwarded", Problem::Unreadable),
            ),
            (
                vec![("forwarded", "garbage")],
                ("forwarded", Problem::Unreadable),
            ),
            (
                vec![("forwarded", "for=10.0.0.1"), ("forwarded", "for=8.8.8.8")],
                ("forwarded", outside("8.8.8.8")),
            ),
            // A private header does not cover a public one of another name.
            (
                vec![("x-real-ip", "10.0.0.1"), ("forwarded", "for=8.8.8.8")],
                ("forwarded", outside("8.8.8.8")),
            ),
        ] {
            assert_eq!(check(&pairs), Some(want), "{pairs:?}");
        }
        // A value that is not text.
        let mut h = HeaderMap::new();
        h.insert(
            "x-forwarded-for",
            HeaderValue::from_bytes(b"10.0.0.1\xff").unwrap(),
        );
        assert_eq!(
            forwarding_problem(&h, &[], &Lan::for_tests()),
            Some(("x-forwarded-for", Problem::Unreadable))
        );
    }

    #[test]
    fn a_request_needs_a_peer_inside_and_headers_that_agree() {
        let lan = Lan::for_tests();
        let none = HeaderMap::new();
        assert_eq!(refusal(None, &none, &[], &lan), Some(Refusal::NoPeer));
        assert_eq!(refusal(Some(ip("192.168.1.2")), &none, &[], &lan), None);
        assert_eq!(
            refusal(Some(ip("::ffff:203.0.113.5")), &none, &[], &lan),
            Some(Refusal::Peer(ip("203.0.113.5")))
        );
        let h = headers(&[("x-forwarded-for", "8.8.8.8")]);
        assert_eq!(
            refusal(Some(ip("127.0.0.1")), &h, &[], &lan),
            Some(Refusal::Header {
                peer: ip("127.0.0.1"),
                header: "x-forwarded-for",
                problem: Problem::Outside(ip("8.8.8.8")),
            })
        );
        // A private header never lets an outside peer in.
        let h = headers(&[("x-forwarded-for", "192.168.1.9")]);
        assert_eq!(
            refusal(Some(ip("203.0.113.5")), &h, &[], &lan),
            Some(Refusal::Peer(ip("203.0.113.5")))
        );
        assert_eq!(refusal(Some(ip("127.0.0.1")), &h, &[], &lan), None);
    }

    #[test]
    fn refusals_name_the_peer_and_the_fix_but_no_header_value() {
        for r in [
            Refusal::NoPeer,
            Refusal::Peer(ip("203.0.113.5")),
            Refusal::Gateway(ip("192.168.1.1")),
            Refusal::Header {
                peer: ip("127.0.0.1"),
                header: "forwarded",
                problem: Problem::Outside(ip("8.8.8.8")),
            },
        ] {
            let m = refusal_message(r);
            assert!(
                m.contains("allowed_networks") && m.contains("local network"),
                "{m}"
            );
            assert!(!m.contains("8.8.8.8"), "{m}");
        }
        assert!(refusal_message(Refusal::Peer(ip("203.0.113.5"))).contains("203.0.113.5"));
        // The exact entry to add: the peer alone, and for a gateway that only an exact one works.
        let m = refusal_message(Refusal::Peer(ip("192.168.7.9")));
        assert!(
            m.contains("\"allowed_networks\": [\"192.168.7.9/32\"]"),
            "{m}"
        );
        let m = refusal_message(Refusal::Peer(ip("2001:db8::7")));
        assert!(m.contains("[\"2001:db8::7/128\"]"), "{m}");
        let m = refusal_message(Refusal::Gateway(ip("192.168.1.1")));
        assert!(
            m.contains("gateway") && m.contains("\"allowed_networks\": [\"192.168.1.1/32\"]"),
            "{m}"
        );
        let m = refusal_message(Refusal::Header {
            peer: ip("127.0.0.1"),
            header: "forwarded",
            problem: Problem::Unknown,
        });
        assert!(
            m.contains("127.0.0.1") && m.contains("forwarded header"),
            "{m}"
        );
    }

    #[test]
    fn problems_never_repeat_the_value() {
        for p in [
            Problem::Outside(ip("8.8.8.8")),
            Problem::Unknown,
            Problem::Obfuscated,
            Problem::Unreadable,
        ] {
            assert!(!p.to_string().contains("8.8"), "{p}");
        }
    }
}
