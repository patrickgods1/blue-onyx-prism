//! Where the tray finds the service, and the CLI used to control it (`--cli`, else the installed
//! location). The path lookups are thin; the parsing and address math are pure and unit-tested.
//!
//! - **The address it asks** ([`Finder`]): `--port`, else the port of the installed service's config
//!   when the user can read it, else 32168; the host is the config's `bind_address`. The config is read
//!   at the start and again only in a round without a status answer. The address it names then is asked
//!   too, and becomes the tray's when a status answer comes from it, not before: a port that is saved
//!   takes effect only when the service's process starts again, so until then the old one is right.
//!   With `--port` the port never changes; the host still follows `bind_address` in the same way.
//! - **The page it opens** ([`web_ui_url`]): the plain port of the server that answers, which sends the
//!   browser on to the HTTPS port in use. The tray so needs no HTTPS port of its own; `--https-port`
//!   opens that one directly.

use super::probe::HttpStatus;
use serde_json::Value;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};

/// Port of the service when nothing says otherwise (CodeProject.AI's).
pub use crate::DEFAULT_PORT;

/// Port and listen address read from a service config.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServiceListen {
    pub port: Option<u16>,
    pub bind_address: Option<IpAddr>,
}

/// The installed service's config file.
pub fn service_config_path() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        let root = std::env::var_os("ProgramData")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\ProgramData"));
        Some(
            root.join("BlueOnyxPrism")
                .join(crate::config::SERVICE_CONFIG_FILE),
        )
    }
    #[cfg(target_os = "macos")]
    {
        Some(PathBuf::from(
            "/usr/local/var/blue-onyx-prism/blue_onyx_prism_config.json",
        ))
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        None
    }
}

/// Read the service config; `None` when it is missing, not readable (macOS: mode 0640, so usually
/// not by the logged-in user) or no config ([`parse_service_listen`]).
pub fn read_service_listen() -> Option<ServiceListen> {
    let text = std::fs::read_to_string(service_config_path()?).ok()?;
    parse_service_listen(&text)
}

/// `port` and `bind_address` of a config JSON (a missing or invalid field is `None`: the service's
/// default). `None` for a text that is no JSON object, such as a half-written file: it says nothing
/// about the port.
pub fn parse_service_listen(text: &str) -> Option<ServiceListen> {
    // The byte order mark some Windows editors write first.
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let v = serde_json::from_str::<Value>(text).ok()?;
    let v = v.as_object()?;
    Some(ServiceListen {
        port: v
            .get("port")
            .and_then(Value::as_u64)
            .and_then(|p| u16::try_from(p).ok())
            .filter(|p| *p != 0),
        bind_address: v
            .get("bind_address")
            .and_then(Value::as_str)
            .and_then(|s| s.parse().ok()),
    })
}

/// The address to probe: [`crate::local_url::local_ip`] of the address the service binds (loopback when
/// the config does not say).
pub fn service_addr(arg_port: Option<u16>, listen: ServiceListen) -> SocketAddr {
    let port = arg_port.or(listen.port).unwrap_or(DEFAULT_PORT);
    let bind = listen.bind_address.unwrap_or(Ipv4Addr::LOCALHOST.into());
    SocketAddr::new(crate::local_url::local_ip(bind), port)
}

/// Which address the tray asks, round by round (rules: module doc).
#[derive(Debug)]
pub struct Finder {
    /// `--port`: the only port that is asked.
    typed: Option<u16>,
    /// Where the service answered last, or is expected before it ever did.
    known: SocketAddr,
}

impl Finder {
    /// Starts at `arg_port` (`--port`) and `listen`, the config as read at the start.
    pub fn new(arg_port: Option<u16>, listen: ServiceListen) -> Self {
        Self {
            typed: arg_port,
            known: service_addr(arg_port, listen),
        }
    }

    /// The address the next round asks first.
    pub fn known(&self) -> SocketAddr {
        self.known
    }

    /// One round: the last address asked and what came from it. `read` gives the config as it is now;
    /// it is called only when `known` gives no status answer.
    pub fn ask(
        &mut self,
        probe: impl Fn(SocketAddr) -> HttpStatus,
        read: impl FnOnce() -> Option<ServiceListen>,
    ) -> (SocketAddr, HttpStatus) {
        let http = probe(self.known);
        if matches!(http, HttpStatus::Answer(_)) {
            return (self.known, http);
        }
        let configured = read().map(|listen| service_addr(self.typed, listen));
        let Some(addr) = configured.filter(|a| *a != self.known) else {
            return (self.known, http);
        };
        let http = probe(addr);
        if matches!(http, HttpStatus::Answer(_)) {
            tracing::info!("the service now answers at http://{addr}/");
            self.known = addr;
        }
        (addr, http)
    }
}

/// What *Open Web UI* opens for the server that answers at `addr`: its plain port
/// ([`crate::local_url::plain_url`]), or with `https_port` (`--https-port`) the web UI there.
pub fn web_ui_url(addr: SocketAddr, https_port: Option<u16>) -> String {
    match https_port {
        Some(port) => crate::local_url::web_url(addr.ip(), port),
        None => crate::local_url::plain_url(addr.ip(), addr.port()),
    }
}

/// File name of the CLI binary.
pub const CLI_NAME: &str = if cfg!(windows) {
    "blue-onyx-prism.exe"
} else {
    "blue-onyx-prism"
};

/// Where the macOS package installs the CLI.
pub const MACOS_CLI: &str = "/usr/local/blue-onyx-prism/blue-onyx-prism";

/// The CLI used to control the service: `--cli`, else on macOS the installed CLI, else the CLI
/// next to the tray executable (`exe_dir`).
pub fn cli_path(arg: Option<&Path>, exe_dir: Option<&Path>) -> PathBuf {
    if let Some(p) = arg {
        return p.to_path_buf();
    }
    if cfg!(target_os = "macos") {
        return PathBuf::from(MACOS_CLI);
    }
    match exe_dir {
        Some(d) => d.join(CLI_NAME),
        None => PathBuf::from(CLI_NAME),
    }
}

/// Directory of the running executable.
pub fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tray::probe::StatusReport;

    #[test]
    fn parses_port_and_bind_address() {
        let parsed = |text: &str| parse_service_listen(text).expect("a config");
        let l = parsed(r#"{"port": 8080, "bind_address": "0.0.0.0", "x": 1}"#);
        assert_eq!(l.port, Some(8080));
        assert_eq!(l.bind_address, Some(IpAddr::V4(Ipv4Addr::UNSPECIFIED)));
        assert_eq!(parsed("\u{feff}{\"port\": 8080}").port, Some(8080));
        assert_eq!(parsed("{}"), ServiceListen::default());
        assert_eq!(parsed(r#"{"port": 70000}"#).port, None);
        assert_eq!(parsed(r#"{"port": 0}"#).port, None);
        assert_eq!(parsed(r#"{"port": "80"}"#).port, None);
    }

    /// A text that is no config says nothing: it must not read as "the default port".
    #[test]
    fn no_config_is_not_the_default_port() {
        for text in ["", "not json", r#"{"port": 40"#, "null", "[]", "4000"] {
            assert_eq!(parse_service_listen(text), None, "{text:?}");
        }
    }

    #[test]
    fn port_precedence() {
        let cfg = ServiceListen {
            port: Some(9000),
            bind_address: None,
        };
        assert_eq!(service_addr(Some(1234), cfg).port(), 1234);
        assert_eq!(service_addr(None, cfg).port(), 9000);
        assert_eq!(
            service_addr(None, ServiceListen::default()),
            "127.0.0.1:32168".parse().unwrap()
        );
    }

    #[test]
    fn address_follows_the_bind_address() {
        let at = |b: &str| {
            service_addr(
                None,
                ServiceListen {
                    port: Some(1),
                    bind_address: Some(b.parse().unwrap()),
                },
            )
        };
        assert_eq!(at("0.0.0.0"), "127.0.0.1:1".parse().unwrap());
        assert_eq!(at("::"), "[::1]:1".parse().unwrap());
        assert_eq!(at("127.0.0.1"), "127.0.0.1:1".parse().unwrap());
        assert_eq!(at("192.168.1.5"), "192.168.1.5:1".parse().unwrap());
    }

    /// The plain port of the address that answers, whatever HTTPS port the config names; a typed
    /// `--https-port` is opened itself.
    #[test]
    fn the_web_ui_opens_through_the_plain_port() {
        for (addr, plain, typed) in [
            (
                "127.0.0.1:4000",
                "http://localhost:4000/",
                "https://localhost:9443/",
            ),
            (
                "[::1]:4000",
                "http://localhost:4000/",
                "https://localhost:9443/",
            ),
            (
                "192.168.1.5:4000",
                "http://192.168.1.5:4000/",
                "https://192.168.1.5:9443/",
            ),
            (
                "[fd00::5]:4000",
                "http://[fd00::5]:4000/",
                "https://[fd00::5]:9443/",
            ),
        ] {
            let at = addr.parse().unwrap();
            assert_eq!(web_ui_url(at, None), plain, "{addr}");
            assert_eq!(web_ui_url(at, Some(9443)), typed, "{addr}");
        }
    }

    fn answer() -> HttpStatus {
        HttpStatus::Answer(StatusReport {
            http_code: 200,
            ready: true,
            status: "ready".into(),
            models: vec![],
            version: None,
        })
    }

    fn local(port: u16) -> SocketAddr {
        SocketAddr::new(Ipv4Addr::LOCALHOST.into(), port)
    }

    fn port(p: u16) -> Option<ServiceListen> {
        Some(ServiceListen {
            port: Some(p),
            bind_address: None,
        })
    }

    /// One round with a status answer on the ports `up` only and the config saying `config`: the
    /// address asked last and whether the status came from it.
    fn round(f: &mut Finder, up: &[u16], config: Option<ServiceListen>) -> (SocketAddr, bool) {
        let (addr, http) = f.ask(
            |a| {
                if up.contains(&a.port()) {
                    answer()
                } else {
                    HttpStatus::Unreachable
                }
            },
            || config,
        );
        (addr, matches!(http, HttpStatus::Answer(_)))
    }

    #[test]
    fn a_new_port_is_taken_over_once_it_answers() {
        let mut f = Finder::new(None, ServiceListen::default());
        assert_eq!(f.known(), local(32168));
        assert_eq!(round(&mut f, &[4000], port(4000)), (local(4000), true));
        assert_eq!(f.known(), local(4000));
        // From then on it is the known one: the config is not needed any more.
        assert_eq!(round(&mut f, &[4000], None), (local(4000), true));
        // The same for another address of this machine.
        let moved = ServiceListen {
            port: Some(4000),
            bind_address: Some("192.168.1.5".parse().unwrap()),
        };
        let want: SocketAddr = "192.168.1.5:4000".parse().unwrap();
        let (addr, _) = f.ask(
            |a| {
                if a == want {
                    answer()
                } else {
                    HttpStatus::Unreachable
                }
            },
            || Some(moved),
        );
        assert_eq!((addr, f.known()), (want, want));
    }

    /// Another program on the old port (no status report) does not keep the tray there.
    #[test]
    fn another_program_on_the_old_port_is_no_answer() {
        let mut f = Finder::new(None, ServiceListen::default());
        let (addr, http) = f.ask(
            |a| {
                if a.port() == 4000 {
                    answer()
                } else {
                    HttpStatus::Invalid("HTTP 404".into())
                }
            },
            || port(4000),
        );
        assert_eq!((addr, http), (local(4000), answer()));
        assert_eq!(f.known(), local(4000));
    }

    /// A saved port is not in force before the service's process starts again: while the old one
    /// answers, the config is not even read, and one missed answer does not move the tray.
    #[test]
    fn a_saved_port_that_is_not_in_force_yet_does_not_move_the_tray() {
        let mut f = Finder::new(None, ServiceListen::default());
        let (addr, _) = f.ask(|_| answer(), || panic!("the config is read"));
        assert_eq!(addr, local(32168));
        // One slow answer: both are silent, and the address of the config is the one to name.
        assert_eq!(round(&mut f, &[], port(4000)), (local(4000), false));
        assert_eq!(f.known(), local(32168));
        assert_eq!(round(&mut f, &[32168], port(4000)), (local(32168), true));
    }

    /// Another program on the config's port is no status answer either: the tray stays where it was.
    #[test]
    fn another_program_on_the_new_port_does_not_move_the_tray() {
        let not_found = HttpStatus::Invalid("HTTP 404".into());
        let mut f = Finder::new(None, ServiceListen::default());
        let (addr, http) = f.ask(
            |a| {
                if a.port() == 4000 {
                    not_found.clone()
                } else {
                    HttpStatus::Unreachable
                }
            },
            || port(4000),
        );
        assert_eq!((addr, http), (local(4000), not_found));
        assert_eq!(f.known(), local(32168));
    }

    #[test]
    fn a_config_that_cannot_be_read_keeps_the_address() {
        let mut f = Finder::new(None, port(4000).unwrap());
        assert_eq!(round(&mut f, &[32168], None), (local(4000), false));
        let half = parse_service_listen(r#"{"port": 40"#);
        assert_eq!(round(&mut f, &[32168], half), (local(4000), false));
        assert_eq!(f.known(), local(4000));
    }

    #[test]
    fn a_typed_port_is_the_only_one() {
        let mut f = Finder::new(Some(5000), port(4000).unwrap());
        let (addr, http) = f.ask(
            |a| {
                assert_eq!(a, local(5000), "no other address is asked");
                HttpStatus::Unreachable
            },
            || port(4000),
        );
        assert_eq!((addr, http), (local(5000), HttpStatus::Unreachable));
        assert_eq!(f.known(), local(5000));
    }

    /// `--port` fixes the port, not the host: a changed `bind_address`, or one the first read could not
    /// see, is taken over like a new port, once a status answer comes from there.
    #[test]
    fn a_typed_port_still_follows_the_bind_address() {
        let config = ServiceListen {
            port: Some(4000),
            bind_address: Some("192.168.1.5".parse().unwrap()),
        };
        let want: SocketAddr = "192.168.1.5:5000".parse().unwrap();
        // As when the config could not be read at the start.
        let mut f = Finder::new(Some(5000), ServiceListen::default());
        assert_eq!(f.known(), local(5000));
        assert_eq!(round(&mut f, &[], Some(config)), (want, false));
        assert_eq!(f.known(), local(5000), "not before it answers");
        let (addr, http) = f.ask(
            |a| {
                if a == want {
                    answer()
                } else {
                    HttpStatus::Unreachable
                }
            },
            || Some(config),
        );
        assert_eq!((addr, http), (want, answer()));
        assert_eq!(f.known(), want);
    }

    #[test]
    fn cli_path_precedence() {
        let arg = Path::new("/opt/x/blue-onyx-prism");
        assert_eq!(cli_path(Some(arg), None), arg);
        let got = cli_path(None, Some(Path::new("/a/b")));
        if cfg!(target_os = "macos") {
            assert_eq!(got, Path::new(MACOS_CLI));
        } else {
            assert_eq!(got, Path::new("/a/b").join(CLI_NAME));
        }
    }
}
