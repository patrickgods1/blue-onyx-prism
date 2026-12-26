//! What a URL import may reach and how its URL is shown: [`check_url`] refuses URLs of
//! unsecured-camera aggregators ([`DENYLIST`]), internal hosts, user names and passwords, and
//! anything but http(s), [`check_resolved`] refuses names that resolve to an internal address,
//! [`redact_url`] is how a URL is shown and recorded, [`site_of`] names the camera of a URL import.
//! `is_internal_ip` has a twin in `scripts/import_footage.py`, which checks every connection.

use anyhow::{Result, bail};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use tracing::debug;

/// Hosts (and their subdomains) that list unsecured or private cameras without their owners'
/// consent. Footage from them is never imported, whatever licence is claimed.
pub const DENYLIST: [&str; 12] = [
    "insecam.org",
    "insecam.com",
    "insecam.net",
    "insecam.cc",
    "opentopia.com",
    "shodan.io",
    "camhacker.com",
    "camhackers.com",
    "lookcam.com",
    "unsecuredcams.com",
    "unsecuredcameras.com",
    "openipcam.com",
];

/// The authority of a lowercase http(s) URL: what lies between `//` and the path.
fn authority_of(url: &str) -> Option<&str> {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))?;
    rest.split(['/', '?', '#']).next()
}

/// The host of an http(s) URL, lowercase, without credentials, port or a trailing dot.
fn host_of(url: &str) -> Option<String> {
    let host_port = authority_of(url)?.rsplit('@').next()?;
    let host = if let Some(v6) = host_port.strip_prefix('[') {
        v6.split(']').next()?.to_string()
    } else {
        host_port.split(':').next()?.to_string()
    };
    let h = host.trim_end_matches('.').to_ascii_lowercase();
    (!h.is_empty()).then_some(h)
}

/// Sites whose page URL names the video in its query: the host (and its subdomains) and the
/// parameter with the ID.
const SITE_ID_PARAMS: [(&str, &str); 4] = [
    ("youtube.com", "v"),
    ("youtube-nocookie.com", "v"),
    ("facebook.com", "v"),
    ("dailymotion.com", "video"),
];

/// `url` as titles, logs and records show it: without a user name, query and fragment, where
/// passwords, signatures and tokens are. The video ID of a site in [`SITE_ID_PARAMS`] stays, or
/// the text would not say which video it is.
pub fn redact_url(url: &str) -> String {
    let no_fragment = url.split('#').next().unwrap_or_default();
    let (page, query) = no_fragment.split_once('?').unwrap_or((no_fragment, ""));
    let mut out = match page.split_once("://") {
        Some((scheme, rest)) => {
            let (authority, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
            let host = authority.rsplit('@').next().unwrap_or_default();
            format!("{scheme}://{host}{path}")
        }
        None => page.to_string(),
    };
    let host = host_of(&url.to_ascii_lowercase()).unwrap_or_default();
    let param = SITE_ID_PARAMS
        .iter()
        .find(|(site, _)| host == *site || host.ends_with(&format!(".{site}")))
        .map(|(_, p)| *p);
    let id = param.and_then(|p| {
        query
            .split('&')
            .filter_map(|kv| kv.split_once('='))
            .find(|(k, _)| *k == p)
    });
    if let Some((k, v)) = id
        && (1..=64).contains(&v.len())
        && v.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
    {
        out.push_str(&format!("?{k}={v}"));
    }
    out
}

/// The site a URL import names its camera after when none is given: the URL's host without
/// credentials, port, brackets or a leading `www.` ([`host_of`]; QA-107: never the user name of
/// `https://user:pw@host/`), else `web`.
pub(in crate::training::import) fn site_of(url: &str) -> String {
    host_of(&url.trim().to_ascii_lowercase())
        .map(|h| h.trim_start_matches("www.").to_string())
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| "web".into())
}

/// Name endings that only ever mean this machine or the local network, whatever a resolver
/// answers.
const INTERNAL_SUFFIXES: [&str; 3] = [".localhost", ".local", ".internal"];

/// The next action in every "this host is internal" refusal.
const INTERNAL_HINT: &str = "a URL import only fetches public sites, because the job runs with \
                             the service's network access. For a video on your own network, \
                             copy it to this machine and import the file";

/// One part of a number-form IPv4 address: decimal, octal after a `0`, hex after `0x`. Lowercase
/// input (see [`host_of`]).
fn ipv4_part(part: &str) -> Option<u64> {
    let (digits, radix) = match (part.strip_prefix("0x"), part.strip_prefix('0')) {
        (Some(hex), _) => (hex, 16),
        (None, Some(oct)) if !oct.is_empty() => (oct, 8),
        _ => (part, 10),
    };
    if digits.is_empty() {
        // `0x` alone: 0 for URL parsers, so it must not pass as a name.
        return (radix == 16).then_some(0);
    }
    // `from_str_radix` also takes a sign, which no address form has.
    if !digits.chars().all(|c| c.is_digit(radix)) {
        return None;
    }
    u64::from_str_radix(digits, radix).ok()
}

/// `host` read the way `inet_aton` reads it, as `getaddrinfo`, curl and browsers do: one to four
/// parts, each decimal, octal or hex, the last filling every byte left (`127.1`, `2130706433`,
/// `0x7f.0.0.1`, `0177.0.0.1`). `None` when it is not one.
fn parse_ipv4(host: &str) -> Option<Ipv4Addr> {
    let parts: Vec<&str> = host.split('.').collect();
    let (last, head) = parts.split_last()?;
    let largest_last: u32 = match head.len() {
        0 => u32::MAX,
        1 => 0x00ff_ffff,
        2 => 0xffff,
        3 => 0xff,
        _ => return None,
    };
    let mut bytes = [0u8; 4];
    for (slot, part) in bytes.iter_mut().zip(head) {
        *slot = u8::try_from(ipv4_part(part)?).ok()?;
    }
    let last = u32::try_from(ipv4_part(last)?).ok()?;
    if last > largest_last {
        return None;
    }
    let value = u32::from_be_bytes(bytes) | last;
    Some(Ipv4Addr::from(value))
}

/// The last label of `host` is a number, so resolvers and URL parsers read the whole host as an
/// address, never as a name: no top-level domain is numeric.
fn ends_in_number(host: &str) -> bool {
    let last = host.rsplit('.').next().unwrap_or(host);
    match last.strip_prefix("0x") {
        Some(hex) => hex.chars().all(|c| c.is_ascii_hexdigit()),
        None => !last.is_empty() && last.chars().all(|c| c.is_ascii_digit()),
    }
}

/// An IPv4 address that is not on the public internet: loopback, private, link-local, CGNAT,
/// "this network" (0.0.0.0/8), multicast, reserved or broadcast.
fn is_internal_v4(ip: Ipv4Addr) -> bool {
    let [a, b, ..] = ip.octets();
    ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || a == 0
        || (a == 100 && (64..128).contains(&b))
        || ip.is_multicast()
        || a >= 240
}

/// The IPv4 address that traffic for `ip` ends up at, for the forms that carry one: IPv4-mapped
/// and IPv4-translated (`::ffff:0:0/96` around them), IPv4-compatible, NAT64 (`64:ff9b::/96`)
/// and 6to4 (`2002::/16`).
fn embedded_v4(ip: Ipv6Addr) -> Option<Ipv4Addr> {
    let [.., o12, o13, o14, o15] = ip.octets();
    let [_, _, o2, o3, o4, o5, ..] = ip.octets();
    match ip.segments() {
        [0, 0, 0, 0, 0, 0xffff, ..]
        | [0, 0, 0, 0, 0xffff, 0, ..]
        | [0, 0, 0, 0, 0, 0, ..]
        | [0x64, 0xff9b, 0, 0, 0, 0, ..] => Some(Ipv4Addr::new(o12, o13, o14, o15)),
        [0x2002, ..] => Some(Ipv4Addr::new(o2, o3, o4, o5)),
        _ => None,
    }
}

/// An IPv6 address that is not on the public internet: unspecified, loopback, link-local,
/// site-local, unique-local, multicast, or a form around an internal IPv4 address.
fn is_internal_v6(ip: Ipv6Addr) -> bool {
    let [first, ..] = ip.segments();
    ip.is_unspecified()
        || ip.is_loopback()
        || (first & 0xffc0) == 0xfe80
        || (first & 0xffc0) == 0xfec0
        || (first & 0xfe00) == 0xfc00
        || ip.is_multicast()
        || embedded_v4(ip).is_some_and(is_internal_v4)
}

/// `ip` is not on the public internet. Its twin in `scripts/import_footage.py` checks each
/// connection of the download (a parity test keeps them equal).
fn is_internal_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_internal_v4(v4),
        IpAddr::V6(v6) => is_internal_v6(v6),
    }
}

/// `host` (from [`host_of`]) as an address literal in any form it can be spelled.
fn literal_ip(host: &str) -> Option<IpAddr> {
    host.parse::<Ipv6Addr>()
        .ok()
        .map(IpAddr::V6)
        .or_else(|| parse_ipv4(host).map(IpAddr::V4))
}

/// Refuse a URL whose host is internal, as far as the text tells: an address in any spelling, or
/// a local name. Anything a URL parser might read differently from [`host_of`] is refused too,
/// since the host checked here has to be the host yt-dlp connects to.
fn check_host(url: &str, host: &str) -> Result<()> {
    let authority = authority_of(url).unwrap_or_default();
    // A backslash ends the authority for urllib3 but not for `urlsplit`, and yt-dlp holds both.
    if authority.contains('\\') {
        bail!("the URL is not valid: its host has a backslash; write it with forward slashes");
    }
    if authority
        .rsplit('@')
        .next()
        .is_some_and(|h| h.starts_with('['))
    {
        return match host.parse::<Ipv6Addr>() {
            Ok(ip) if is_internal_v6(ip) => {
                bail!("{host} is a private or local address: {INTERNAL_HINT}")
            }
            Ok(_) => Ok(()),
            Err(_) => bail!("the URL is not valid: {host} is not an IPv6 address"),
        };
    }
    // Only plain ASCII names. A resolver folds Unicode (ideographic dots, full-width digits,
    // circled letters) to ASCII and `%` escapes are decoded by some parsers, so either could
    // spell `127.0.0.1` past the checks below. An international name has an `xn--` form.
    if !host
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_'))
    {
        bail!(
            "the URL is not valid: its host {host:?} has characters a host name cannot hold; \
             write an international name in its xn-- form"
        );
    }
    if ends_in_number(host) {
        let Some(ip) = parse_ipv4(host) else {
            bail!(
                "the URL is not valid: {host} is no IP address, and a host name cannot end in a \
                 number"
            );
        };
        if is_internal_v4(ip) {
            bail!("{host} is a private or local address ({ip}): {INTERNAL_HINT}");
        }
        return Ok(());
    }
    if host == "localhost" || INTERNAL_SUFFIXES.iter().any(|s| host.ends_with(s)) {
        bail!("{host} is a private or local name: {INTERNAL_HINT}");
    }
    Ok(())
}

/// Check a video URL: http(s) only, a host, not on the [`DENYLIST`] of unsecured-camera
/// aggregators (the host or any parent domain), not an internal host (see [`check_host`]), and no
/// user name or password, which would end up in the dataset's records. Returns the URL trimmed. No
/// error repeats more of the URL than its host or scheme. Pure: no network, so it also runs when a
/// queued job starts.
///
/// This stops a URL from pointing at the service's own network; [`check_resolved`] does the same
/// for a name that resolves there. Both answer before anything is queued; what decides is
/// `ConnectGuard` in `scripts/import_footage.py`, which applies [`is_internal_ip`]'s rules to
/// every connection of the download: redirects, playlist segments, a DNS answer that changed.
pub fn check_url(url: &str) -> Result<String> {
    let u = url.trim();
    if u.is_empty() {
        bail!("no URL given");
    }
    if u.chars().any(char::is_control) || u.len() > 2048 {
        bail!("the URL is not valid");
    }
    let lower = u.to_ascii_lowercase();
    if !(lower.starts_with("https://") || lower.starts_with("http://")) {
        // Only a scheme is repeated: the text before a colon can also be a user name.
        let got = u.split_once("://").map_or("no scheme", |(s, _)| s);
        let got = if got.chars().all(|c| c.is_ascii_alphanumeric() || c == ' ') {
            got
        } else {
            "something else"
        };
        bail!(
            "only http:// and https:// video URLs can be imported (got {got}); for a camera \
             stream, record a clip and import the file"
        );
    }
    let Some(host) = host_of(&lower) else {
        bail!("the URL has no host");
    };
    if let Some(bad) = DENYLIST
        .iter()
        .find(|d| host == **d || host.ends_with(&format!(".{d}")))
    {
        bail!(
            "{host} is refused: {bad} lists unsecured or private cameras whose owners did not \
             agree to be watched; footage from such sites is never imported. Use your own \
             cameras' clips or footage published under a licence that allows it"
        );
    }
    check_host(&lower, &host)?;
    if authority_of(&lower).is_some_and(|a| a.contains('@')) {
        bail!(
            "the URL has a user name or password (before the @), which the import would have to \
             keep in its records; give the URL without it, or download the video yourself and \
             import the file"
        );
    }
    Ok(u.to_string())
}

/// Addresses of `host` from the system resolver.
pub fn system_resolve(host: &str) -> std::io::Result<Vec<IpAddr>> {
    Ok((host, 0u16).to_socket_addrs()?.map(|a| a.ip()).collect())
}

/// The second half of [`check_url`], at plan time: resolve the URL's host once through `resolve`
/// and refuse it when any answer is internal. A resolver failure carries on: yt-dlp reports a
/// name that does not resolve in its own words, and an offline planner must not guess. An
/// address literal needs no lookup. See [`check_url`] for what this does not cover.
pub fn check_resolved(
    url: &str,
    resolve: &dyn Fn(&str) -> std::io::Result<Vec<IpAddr>>,
) -> Result<()> {
    let Some(host) = host_of(url.to_ascii_lowercase().as_str()) else {
        return Ok(());
    };
    if literal_ip(&host).is_some() {
        return Ok(());
    }
    let answers = match resolve(&host) {
        Ok(a) => a,
        Err(e) => {
            debug!("resolving {host} for the import failed, yt-dlp will report it: {e}");
            return Ok(());
        }
    };
    if let Some(ip) = answers.into_iter().find(|ip| is_internal_ip(*ip)) {
        bail!("{host} resolves to a private or local address ({ip}): {INTERNAL_HINT}");
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
