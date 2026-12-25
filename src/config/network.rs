//! The network settings: `allowed_hosts`, `allowed_networks`, and the HTTPS port and certificate
//! paths.

use anyhow::Result;
use std::path::PathBuf;

use super::Config;

/// Most entries of `allowed_hosts`.
pub const MAX_ALLOWED_HOSTS: usize = 32;

/// Most entries of `allowed_networks`.
pub const MAX_ALLOWED_NETWORKS: usize = 32;

/// An `allowed_hosts` entry as it is stored and compared: trimmed, lower-case, no trailing dot.
pub(super) fn normalized_host(entry: &str) -> String {
    let h = entry.trim().to_ascii_lowercase();
    h.strip_suffix('.').map(str::to_string).unwrap_or(h)
}

/// Whether `name` is a host name: dot-separated labels of letters, digits, `-` and `_`
/// (Docker service names use it) within the DNS length limits.
fn is_host_name(name: &str) -> bool {
    name.len() <= 253
        && name.split('.').all(|label| {
            !label.is_empty()
                && label.len() <= 63
                && label
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        })
}

/// `allowed_hosts`: at most [`MAX_ALLOWED_HOSTS`] plain host names. An entry is compared with
/// the name in a request's `Host`, so a scheme, a port, a path or a wildcard could never match.
pub fn validate_allowed_hosts(hosts: &[String]) -> Result<()> {
    use anyhow::bail;
    if hosts.len() > MAX_ALLOWED_HOSTS {
        bail!(
            "allowed_hosts: {} names, at most {MAX_ALLOWED_HOSTS} are accepted; list only the \
             names you open this server under",
            hosts.len()
        );
    }
    for entry in hosts {
        let name = normalized_host(entry);
        if name.is_empty() {
            bail!("allowed_hosts: an entry is empty; remove it or give a name such as nas.local");
        }
        if !is_host_name(&name) {
            bail!(
                "allowed_hosts: '{}' is not a host name; give the bare name, such as nas.local, \
                 without a scheme, port, path or wildcard",
                name.chars().take(100).collect::<String>()
            );
        }
    }
    Ok(())
}

/// An `allowed_networks` entry as a network: `addr/len`, or a bare address as a single-address
/// network. The error says what is wrong in words a config file's author can act on.
pub fn parse_network(entry: &str) -> std::result::Result<ipnet::IpNet, String> {
    let e = entry.trim();
    let shown: String = e.chars().take(100).collect();
    let net = match e.parse::<ipnet::IpNet>() {
        Ok(net) => net,
        Err(_) => match e.parse::<std::net::IpAddr>() {
            Ok(ip) => ipnet::IpNet::from(ip),
            Err(_) if e.is_empty() => {
                return Err("an entry is empty; remove it or give a network such as \
                            100.64.0.0/10"
                    .to_string());
            }
            Err(_) => {
                return Err(format!(
                    "'{shown}' is not a network; give an address with its prefix length, such \
                     as 100.64.0.0/10 or fd7a:115c:a1e0::/48, or a single address"
                ));
            }
        },
    };
    if net.prefix_len() == 0 {
        return Err(format!(
            "'{shown}' covers every address, so this server would answer the whole internet; \
             list only the networks you reach it from, such as your VPN's (100.64.0.0/10 for \
             Tailscale)"
        ));
    }
    if let ipnet::IpNet::V6(v6) = net
        && v6.network().to_ipv4_mapped().is_some()
        && v6.prefix_len() >= 96
    {
        return Err(format!(
            "'{shown}' is an IPv4 network written as IPv6; write it as IPv4 (such as \
             192.0.2.0/24), which also covers clients that arrive mapped into IPv6"
        ));
    }
    Ok(net.trunc())
}

/// `allowed_networks` as it is stored: each entry in its network form, or trimmed when it does
/// not parse (so [`validate_allowed_networks`] can name it), the first of equal entries only.
pub fn normalized_networks(entries: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(entries.len());
    for entry in entries {
        let n = parse_network(entry).map_or_else(|_| entry.trim().to_string(), |n| n.to_string());
        if !out.contains(&n) {
            out.push(n);
        }
    }
    out
}

/// `allowed_networks`: at most [`MAX_ALLOWED_NETWORKS`] networks ([`parse_network`]), none
/// listed twice.
pub fn validate_allowed_networks(networks: &[String]) -> Result<()> {
    use anyhow::bail;
    if networks.len() > MAX_ALLOWED_NETWORKS {
        bail!(
            "allowed_networks: {} networks, at most {MAX_ALLOWED_NETWORKS} are accepted; list \
             whole networks (such as 100.64.0.0/10) rather than single addresses",
            networks.len()
        );
    }
    let mut seen = Vec::with_capacity(networks.len());
    for entry in networks {
        let net = parse_network(entry).map_err(|e| anyhow::anyhow!("allowed_networks: {e}"))?;
        if seen.contains(&net) {
            bail!("allowed_networks: {net} is listed twice; remove one of the entries");
        }
        seen.push(net);
    }
    Ok(())
}

impl Config {
    /// The `allowed_networks` that parse ([`parse_network`]); a config that passed
    /// [`Config::validate`] has no other kind. An entry that does not parse opens nothing.
    pub fn extra_networks(&self) -> Vec<ipnet::IpNet> {
        self.allowed_networks
            .iter()
            .filter_map(|n| parse_network(n).ok())
            .collect()
    }
}

/// `https_port` (1-65535, not `port`) and `tls_cert_path` / `tls_key_path` (both or neither,
/// neither empty). Runs after `port` was checked to be 1-65535 ([`Config::validate`]).
pub(super) fn validate_https(c: &Config) -> Result<()> {
    use anyhow::bail;
    if c.https_port == 0 {
        bail!(
            "https_port: must be between 1 and 65535, got 0; set the port of the web UI's HTTPS \
             listener (default {})",
            crate::DEFAULT_HTTPS_PORT
        );
    }
    if c.https_port == c.port {
        bail!(
            "https_port: {} is also `port`; the HTTPS listener (web UI) and the HTTP listener \
             (Blue Iris) need two ports. Set https_port to another port, such as {}",
            c.https_port,
            if c.port == crate::DEFAULT_HTTPS_PORT {
                crate::DEFAULT_PORT
            } else {
                crate::DEFAULT_HTTPS_PORT
            }
        );
    }
    let empty = |p: &Option<PathBuf>| p.as_ref().is_some_and(|p| p.as_os_str().is_empty());
    for (key, p) in [
        ("tls_cert_path", &c.tls_cert_path),
        ("tls_key_path", &c.tls_key_path),
    ] {
        if empty(p) {
            bail!(
                "{key}: empty; remove the key from the config file to use the generated \
                 certificate, or name a PEM file"
            );
        }
    }
    match (&c.tls_cert_path, &c.tls_key_path) {
        (Some(_), None) => bail!(
            "tls_key_path: missing; tls_cert_path is set, and its certificate needs its private \
             key. Set both in the config file, or remove tls_cert_path to use the generated \
             certificate"
        ),
        (None, Some(_)) => bail!(
            "tls_cert_path: missing; tls_key_path is set, and a key needs its certificate. Set \
             both in the config file, or remove tls_key_path to use the generated certificate"
        ),
        _ => Ok(()),
    }
}
