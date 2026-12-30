//! Where this machine reaches its own service, for a listener bound to `bind_address`: the address to
//! connect to ([`local_ip`]), the web UI's URL to print or open ([`web_url`]), and the plain port's,
//! which sends a browser on to the web UI ([`plain_url`]). Used by the service, the commands and the
//! tray app, so that none of them names an address nobody answers on.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

/// The address to connect to for a listener bound to `bind`: the loopback address of the same
/// family for `0.0.0.0` and `::` (every interface), else `bind` itself.
pub fn local_ip(bind: IpAddr) -> IpAddr {
    match bind {
        IpAddr::V4(a) if a.is_unspecified() => Ipv4Addr::LOCALHOST.into(),
        IpAddr::V6(a) if a.is_unspecified() => Ipv6Addr::LOCALHOST.into(),
        a => a,
    }
}

/// The web UI on this machine, with a `/` at its end: `https://localhost:<port>/` (a name the
/// generated certificate always holds) when `bind` is loopback or every interface, else
/// `https://<bind>:<port>/`.
pub fn web_url(bind: IpAddr, port: u16) -> String {
    url("https", bind, port)
}

/// The same for the plain HTTP port. A browser that opens it is redirected to the web UI on the HTTPS
/// port that is really bound, under the same host name, or reads why there is none
/// (`server::plain_gate`).
pub fn plain_url(bind: IpAddr, port: u16) -> String {
    url("http", bind, port)
}

fn url(scheme: &str, bind: IpAddr, port: u16) -> String {
    let ip = local_ip(bind);
    if ip.is_loopback() {
        format!("{scheme}://localhost:{port}/")
    } else {
        format!("{scheme}://{}/", SocketAddr::new(ip, port))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_address_and_url_follow_the_bind_address() {
        for (bind, ip, url) in [
            ("0.0.0.0", "127.0.0.1", "https://localhost:8443/"),
            ("::", "::1", "https://localhost:8443/"),
            ("127.0.0.1", "127.0.0.1", "https://localhost:8443/"),
            ("::1", "::1", "https://localhost:8443/"),
            ("192.168.1.20", "192.168.1.20", "https://192.168.1.20:8443/"),
            ("fd00::5", "fd00::5", "https://[fd00::5]:8443/"),
        ] {
            let at: IpAddr = bind.parse().unwrap();
            assert_eq!(local_ip(at), ip.parse::<IpAddr>().unwrap(), "{bind}");
            assert_eq!(web_url(at, 8443), url, "{bind}");
            let plain = url.replace("https://", "http://");
            assert_eq!(plain_url(at, 8443), plain, "{bind}");
        }
    }
}
