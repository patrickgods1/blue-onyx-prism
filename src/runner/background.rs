//! What runs beside the server for the whole run, whatever generation serves: the sessions' flusher
//! ([`AuthFlusher`]) and the retention sweeper ([`Sweeper`]), each a thread that is cancelled and joined
//! on drop, and the sign-in's step at the start of a run ([`prepare_sign_in`]).

use crate::config::Config;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use tracing::warn;

/// The sessions' flusher ([`crate::accounts::Auth::spawn_flusher`]) of one run: cancelled and
/// joined on drop, which makes it write once more, forced (a graceful shutdown keeps every
/// session as it was). Without the thread (the OS refused one), the drop still flushes.
pub(super) struct AuthFlusher {
    auth: Arc<crate::accounts::Auth>,
    stop: CancellationToken,
    join: Option<std::thread::JoinHandle<()>>,
}

impl AuthFlusher {
    pub(super) fn spawn(auth: &Arc<crate::accounts::Auth>, shutdown: &CancellationToken) -> Self {
        let stop = shutdown.child_token();
        let join = auth
            .spawn_flusher(stop.clone())
            .map_err(|e| {
                warn!(
                    "could not start the sessions' flusher ({e}); sessions are saved at sign-in, \
                     sign-out and shutdown only"
                );
            })
            .ok();
        Self {
            auth: auth.clone(),
            stop,
            join,
        }
    }
}

impl Drop for AuthFlusher {
    fn drop(&mut self) {
        self.stop.cancel();
        match self.join.take() {
            Some(j) => {
                if j.join().is_err() {
                    warn!("sessions' flusher panicked");
                    self.auth.flush(crate::accounts::now(), true);
                }
            }
            None => self.auth.flush(crate::accounts::now(), true),
        }
    }
}

/// At the start of a run: the one-time rotation of the API token after an upgrade from the retired
/// `allow_remote_admin` ([`crate::admin_token::rotate_once_after_remote_admin`]), and while no web
/// UI account exists, the setup code and where to use it (the code itself is never logged).
pub(super) fn prepare_sign_in(config: &Config, config_path: &std::path::Path) {
    match crate::admin_token::rotate_once_after_remote_admin(config) {
        Ok(true) => warn!(
            "allow_remote_admin was on, so the API token travelled in a cookie over plain HTTP: it \
             was replaced by a new one, once. Scripts and Prometheus that use it must read the new \
             one with: {}",
            crate::admin_token::read_command(config_path).command
        ),
        Ok(false) => {}
        Err(e) => warn!(
            "the API token could not be rotated after the upgrade from allow_remote_admin \
             ({e:#}); rotate it by hand with: {}",
            crate::cli::shown::shown_for(config_path, "admin-token --rotate").command
        ),
    }
    use crate::accounts::setup::{Ensured, ensure_code};
    let code = crate::cli::shown::shown_for(config_path, "setup-code");
    let elsewhere = if config.bind_address.is_loopback() {
        ""
    } else {
        " (or this server's address from another computer of the local network)"
    };
    match ensure_code(&config.data_root()) {
        Ok(Ensured::Created(_) | Ensured::Existing(_)) => warn!(
            "no web UI accounts yet: open {}setup{elsewhere}. It asks for the setup code, which \
             this command prints: `{}`. {}",
            crate::local_url::web_url(config.bind_address, config.https_port),
            code.command,
            code.note
        ),
        Ok(Ensured::AccountsExist) => {}
        Err(e) => warn!(
            "web UI sign-in is closed: {e:#}. Detection is not affected; fix the accounts file \
             (or restore it from a backup) and nobody needs to restart"
        ),
    }
}

/// How long dropping the retention sweeper waits for its thread: the storage sweep stops
/// between two items, so only the item in hand is left to finish.
const SWEEPER_JOIN: Duration = Duration::from_secs(2);

/// The retention sweeper thread ([`crate::retention::spawn_sweeper`]) of one run: cancelled and
/// joined on drop, so a server that stops for any reason takes it along.
pub(super) struct Sweeper {
    stop: CancellationToken,
    join: Option<std::thread::JoinHandle<()>>,
}

impl Sweeper {
    pub(super) fn spawn(
        store: Arc<crate::config_store::ConfigStore>,
        shutdown: &CancellationToken,
    ) -> Self {
        let stop = shutdown.child_token();
        let join = crate::retention::spawn_sweeper(
            Arc::new(move || {
                let (_, c) = store.snapshot();
                crate::retention::SweeperConfig {
                    save_image_dir: c.save_image_path.as_deref().map(crate::resolve_path),
                    max_age_days: c.save_image_max_age_days,
                    max_mb: c.save_image_max_mb,
                    data_root: c.data_root(),
                    min_free_mb: crate::retention::MIN_FREE_MB,
                    dataset: Some(crate::collect::CollectSettings::for_config(&c)),
                    storage: Some(
                        crate::storage::Settings::for_config(&c).with_config_path(store.path()),
                    ),
                }
            }),
            stop.clone(),
        );
        Self {
            stop,
            join: Some(join),
        }
    }
}

impl Drop for Sweeper {
    fn drop(&mut self) {
        self.stop.cancel();
        if let Some(j) = self.join.take() {
            // Past the deadline the thread is left to finish its item (logged by join_within).
            let _ = crate::sync::join_within(j, Instant::now() + SWEEPER_JOIN, "retention");
        }
    }
}

#[cfg(test)]
mod tests;
