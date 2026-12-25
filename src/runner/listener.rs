//! The HTTP listener of a run: binding it once per process and reporting it bound
//! ([`start_listener`]), the typed bind failure ([`BindFailed`]) with the service's count of them
//! ([`BindRetry`], [`BIND_GIVE_UP`]), and the bounded wait for the stopped server ([`stop_server`]).

use crate::config::Config;
use crate::server;
use anyhow::Result;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use tracing::warn;

/// The HTTP listener could not be bound, so no generation started. Typed so the Windows service
/// tells it from other startup failures (`anyhow::Error::downcast_ref::<BindFailed>()`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindFailed {
    pub address: std::net::IpAddr,
    pub port: u16,
    /// What failed, what holds the port ([`crate::port_holder`]) and what to do.
    pub message: String,
}

impl std::fmt::Display for BindFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BindFailed {}

impl BindFailed {
    /// The failure to bind `address:port` (`error`), with the holder `holder` found for it.
    pub fn new(
        address: std::net::IpAddr,
        port: u16,
        error: &anyhow::Error,
        holder: Option<&crate::port_holder::Lookup>,
        config_path: &std::path::Path,
    ) -> Self {
        let held = holder
            .map(|h| format!("; {}", h.describe(port)))
            .unwrap_or_default();
        Self {
            address,
            port,
            message: format!(
                "{error:#}{held}. Stop the program that holds the port, or set another `port` in \
                 {} and start again",
                config_path.display()
            ),
        }
    }
}

/// How long the Windows service keeps retrying a port it cannot bind before it stops with an
/// error, so the service's failure actions (restart, alert) apply instead of a service that
/// reports Running with no HTTP server.
pub const BIND_GIVE_UP: Duration = Duration::from_secs(60);

/// The service's count of bind failures in a row: [`BindRetry::failed`] says when to give up
/// (binds failing for [`BIND_GIVE_UP`] with no success between). Other failures (a config
/// that cannot be read, a model registry that does not start) neither count nor reset it.
#[derive(Debug, Clone)]
pub struct BindRetry {
    first_failure: Option<Instant>,
    limit: Duration,
}

impl BindRetry {
    pub fn new(limit: Duration) -> Self {
        Self {
            first_failure: None,
            limit,
        }
    }

    /// A bind failed at `now`: true once binds have failed for at least the limit.
    pub fn failed(&mut self, now: Instant) -> bool {
        let first = *self.first_failure.get_or_insert(now);
        now.saturating_duration_since(first) >= self.limit
    }

    /// The listener is bound: the next failure starts a new count.
    pub fn bound(&mut self) {
        self.first_failure = None;
    }

    /// How long binds have been failing at `now` (zero when the last one succeeded).
    pub fn failing_for(&self, now: Instant) -> Duration {
        self.first_failure
            .map_or(Duration::ZERO, |f| now.saturating_duration_since(f))
    }
}

/// Bind the HTTP listener, once per process (it survives generation restarts; a port change in
/// the config applies when the process restarts), then report it bound: `on_bound`, systemd's
/// `READY=1`, and the watchdog. A bind failure is a [`BindFailed`] naming what holds the port;
/// nothing is reported then.
///
/// HTTPS starts with the server (`serve_on`) and never holds HTTP up: a port it cannot bind, or a
/// certificate that does not load, is logged and retried in the background.
pub(super) fn start_listener(
    rt: &tokio::runtime::Runtime,
    config: &Config,
    config_path: &std::path::Path,
    on_bound: Option<Box<dyn FnOnce(u16) + Send>>,
    shutdown: &CancellationToken,
) -> Result<server::Listeners> {
    let listeners = match rt.block_on(server::bind(config.bind_address, config.port)) {
        Ok(l) => l.with_https(server::HttpsPlan::of(config)),
        Err(e) => {
            let holder = (config.port != 0).then(|| crate::port_holder::lookup(config.port));
            return Err(BindFailed::new(
                config.bind_address,
                config.port,
                &e,
                holder.as_ref(),
                config_path,
            )
            .into());
        }
    };
    if let Some(f) = on_bound {
        f(listeners.port());
    }
    // systemd `Type=notify`: the listener is up (models compile in the background; `/v1/status`
    // reports readiness). The watchdog pings while the listener accepts connections, so a hung
    // process is restarted but a model that compiles for minutes is not.
    crate::sdnotify::notify("READY=1");
    let port = listeners.port();
    let ip = watchdog_ip(config.bind_address);
    crate::sdnotify::spawn_watchdog(
        move || {
            std::net::TcpStream::connect_timeout(
                &std::net::SocketAddr::new(ip, port),
                Duration::from_secs(5),
            )
            .is_ok()
        },
        shutdown.clone(),
    );
    Ok(listeners)
}

/// The address the watchdog connects to for a listener bound to `bind`: the loopback address of
/// the same family for an unspecified (all-interfaces) one, else `bind` itself.
fn watchdog_ip(bind: std::net::IpAddr) -> std::net::IpAddr {
    match bind {
        std::net::IpAddr::V4(a) if a.is_unspecified() => std::net::IpAddr::from([127, 0, 0, 1]),
        std::net::IpAddr::V6(a) if a.is_unspecified() => {
            std::net::IpAddr::from(std::net::Ipv6Addr::LOCALHOST)
        }
        other => other,
    }
}

/// Wait for the stopped server task, at most `timeout` (CO-12: a slow client must not hold
/// the shutdown). The server closes its own connections within [`server::SERVER_STOP_BOUND`];
/// a task still running after `timeout` is aborted (what it still holds is dropped).
pub(super) fn stop_server(
    rt: &tokio::runtime::Runtime,
    mut task: tokio::task::JoinHandle<Result<()>>,
    timeout: Duration,
) -> Result<()> {
    rt.block_on(async {
        match tokio::time::timeout(timeout, &mut task).await {
            Ok(r) => r.unwrap_or_else(|e| Err(anyhow::anyhow!("HTTP server task: {e}"))),
            Err(_) => {
                warn!(
                    "the HTTP server did not stop within {:.1} s; aborting it",
                    timeout.as_secs_f32()
                );
                task.abort();
                Ok(())
            }
        }
    })
}

#[cfg(test)]
mod tests;
