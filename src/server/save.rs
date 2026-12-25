//! Saving a page's change to the config, and the restart from a page. [`save_config`] stores a
//! route's edit, applies what can be applied now and words the message; [`what_to_correct`] ends the
//! message of a refused save. [`schedule_restart`] ends this generation once the reply is out.

use super::AppState;
use super::apply::apply_config_locked;
use crate::config::Config;
use crate::sync::LockExt;
use std::time::Duration;
use tracing::info;

/// Delay between answering `POST /config/restart` and stopping the server, so the reply gets out.
pub(super) const RESTART_DELAY: Duration = Duration::from_millis(250);

/// Apply `edit` to the current config through the config store (one writer for everything:
/// it bumps the revision and logs the change under `source`), write the file and apply what
/// can be applied now ([`apply_config`](super::apply::apply_config): live settings, per-model reloads, the log level).
/// Returns the message for the page ("Applied now: ...", "reloading x on y", "restart to
/// apply ...").
pub(super) fn save_config(
    state: &AppState,
    source: &str,
    edit: impl FnOnce(&mut Config) -> anyhow::Result<()>,
) -> anyhow::Result<String> {
    // Write and apply under the apply lock: another applier (a page's config sync, the runner
    // after a restart) could otherwise apply this edit in between, and the message below would
    // miss what it reloaded ("Saved." without "Loading x on y; stopping z.").
    let (up, applied) = {
        let held = state.apply_lock.lock_recover();
        let up = state.config.update(source, edit)?;
        // Also applies a change picked up from the file before the edit.
        (up, apply_config_locked(state, held))
    };
    if !up.changed {
        // Not "the file has these values": it may be one the service does not use.
        let mut msg = "No changes: the service already uses these values.".to_string();
        if state.config.file_error().is_some() {
            msg.push_str(&format!(
                " The config file {} was left as it is, and the service still cannot use it.",
                state.config_path.display()
            ));
        }
        return Ok(msg);
    }
    info!(path = %state.config_path.display(), revision = up.revision, source, "config saved from the web UI");
    let mut msg = format!("Saved to {}.", state.config_path.display());
    if let Some(r) = &up.kept {
        msg.push_str(&format!(" {}", r.line()));
    }
    let live = up.record.as_ref().map(|r| r.live.clone());
    let live = live.unwrap_or_default();
    if !live.is_empty() {
        msg.push_str(&format!(" Applied now: {}.", live.join(", ")));
    }
    if let Some(text) = applied.describe() {
        msg.push(' ');
        msg.push_str(&text);
    }
    let mut pending = crate::config_merge::pending(&state.running(), &state.config_read());
    if applied.to_load.is_some() {
        // The server restarts by itself, from the config just saved: that applies these too.
        pending.global.clear();
        pending.models.clear();
    }
    if pending.restart_needed() {
        msg.push(' ');
        msg.push_str(pending.what_to_do());
    }
    Ok(msg)
}

/// The end of a refused save's message: what to correct (`which`: "value"), unless the config file
/// itself is why nothing was saved; that error says what to do.
pub(super) fn what_to_correct(e: &anyhow::Error, which: &str) -> String {
    if e.is::<crate::config_store::NotSaved>() || e.is::<crate::config_file::LockBusy>() {
        ".".to_string()
    } else {
        format!(". Correct that {which} and save again.")
    }
}

/// Cancel this generation's restart token after [`RESTART_DELAY`] (so the reply gets out).
pub(super) fn schedule_restart(state: &AppState) {
    info!("restart requested from the web UI");
    let token = state.restart.clone();
    tokio::spawn(async move {
        tokio::time::sleep(RESTART_DELAY).await;
        token.cancel();
    });
}
