//! Applying a changed config to the running service: live settings or a per-model reload.

use super::AppState;
use crate::config::Config;
use crate::config_store::ConfigRef;
use crate::resources::catalog::{self, Platform};
use crate::resources::provision::runtime_to_load;
use crate::sync::LockExt;
use std::sync::Arc;
use tracing::{info, warn};

/// What [`apply_config`] did.
#[derive(Debug, Default)]
pub(crate) struct Applied {
    pub live: crate::registry::LiveApplied,
    /// Per-model reloads, starts and stops.
    pub reloads: Vec<crate::registry::Reload>,
    /// Downloads queued for a new device ("ONNX Runtime CUDA ...").
    pub queued: Vec<String>,
    /// Models whose change could not be applied (they stay pending).
    pub errors: Vec<String>,
    /// Id of a runtime a model needs that only a new generation loads: one was asked for
    /// ([`crate::resources::provision::runtime_to_load`]).
    pub to_load: Option<&'static str>,
}

impl Applied {
    /// "Reloading IPcam-general on OpenVINO CPU; stopping yolo26s. Downloading ...: ..."
    pub fn describe(&self) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        let r: Vec<String> = self
            .reloads
            .iter()
            .filter(|r| !matches!(r, crate::registry::Reload::Unchanged { .. }))
            .map(crate::registry::Reload::describe)
            .collect();
        if !r.is_empty() {
            let mut t = r.join("; ");
            if let Some(c) = t.get_mut(0..1) {
                c.make_ascii_uppercase();
            }
            parts.push(format!("{t}."));
        }
        if !self.queued.is_empty() {
            parts.push(format!(
                "Downloading {} for the new device setting; the model serves on what it can \
                 meanwhile and switches when the download is installed; a second build of ONNX \
                 Runtime only after the service or the program is restarted (progress on the home \
                 and Config pages).",
                self.queued.join(", ")
            ));
        }
        if let Some(id) = self.to_load {
            let here = Platform::current();
            let title = catalog::find(id, here.os, here.arch).map_or(id, |r| r.title);
            parts.push(format!(
                "The server restarts to load {title} (already installed)."
            ));
        }
        if !self.errors.is_empty() {
            parts.push(format!("Not applied: {}.", self.errors.join("; ")));
        }
        (!parts.is_empty()).then(|| parts.join(" "))
    }
}

/// Apply the current config to this generation as far as it can without a restart, and
/// record the result as what runs ([`AppState::running`]):
/// - per-model changes ([`crate::config_merge::model_reloads`]: enabled/disabled, added,
///   removed, device, path, family, ...) reload, start or stop that model's worker only
///   ([`ModelRegistry::reload_model`]); a device that needs a download queues it first and the
///   model waits for it (or serves on what it can meanwhile);
/// - the live settings (thresholds, object filters, timeout, image saving, NMS) and the
///   default model swap at once ([`ModelRegistry::apply_live`]);
/// - the log level and the time zone follow the store ([`crate::cli::LogReloadHandle::follow`]).
///
/// Runtime-level globals keep their running values until a restart. Idempotent; one at a
/// time. It may end this generation: when a model needs a runtime that got installed since the
/// generation started, a new one is asked for ([`AppState::restart_for_runtime`]).
pub(crate) fn apply_config(state: &AppState) -> Applied {
    apply_config_locked(state, state.apply_lock.lock_recover())
}

/// [`apply_config`] for a caller that holds `state.apply_lock` (`held`, released here): a save
/// writes and applies under one lock, so no other applier (a page's config sync, the runner
/// after a restart) applies its edit in between and leaves its message without what it
/// reloaded.
pub(crate) fn apply_config_locked(
    state: &AppState,
    held: std::sync::MutexGuard<'_, ()>,
) -> Applied {
    let current = state.config.read();
    let revision = ConfigRef::revision(&current);
    let running = state.running();
    let mut next = crate::config_merge::runtime_overlay(&running, &current);
    let names = crate::config_merge::model_reloads(&running, &next);
    let mut out = Applied::default();
    if !names.is_empty() && state.registry.can_reload() {
        let provision = state.resources.as_ref().map(|ctx| {
            // A device the dropdown marks "will download" is downloaded even with
            // `auto_download` off (the user picked it).
            let device_changed = names.iter().any(|n| {
                let key = crate::registry::normalize_name(n);
                let dev = |c: &Config| {
                    c.models
                        .iter()
                        .find(|m| m.key() == key)
                        .filter(|m| m.enabled)
                        .map(|m| c.device_for(m))
                };
                dev(&next).is_some() && dev(&running) != dev(&next)
            });
            // Not the default model of a file without models: nobody picked that.
            let picked = !ConfigRef::seeded(&current);
            if device_changed && (next.auto_download || picked) {
                out.queued = crate::resources::actions::queue_needs(ctx, &next);
                if !out.queued.is_empty() {
                    info!("device change needs downloads: {}", out.queued.join(", "));
                }
            }
            let plan = Arc::new(ctx.provisioner.prepare(&next, ctx.ort_loaded));
            state.registry.set_provision(plan.clone());
            plan
        });
        for name in &names {
            match state
                .registry
                .reload_model(name, &next, provision.as_deref())
            {
                Ok(r) => out.reloads.push(r),
                Err(e) => {
                    warn!(model = %name, "not reloaded: {e:#}");
                    out.errors.push(format!("{name}: {e:#}"));
                    crate::config_merge::keep_model_from(&mut next, &running, name);
                }
            }
        }
        // Not after a refused change (two models of one name): the new generation would refuse the
        // whole config for it, and go back to the one that ran.
        if let (Some(ctx), Some(plan)) = (&state.resources, &provision)
            && out.errors.is_empty()
        {
            let landed = state.landed.lock_recover();
            out.to_load = runtime_to_load(&ctx.provision, plan, &landed, ctx.loaded());
        }
    } else {
        // Registries built from handles cannot spawn workers: the changes stay pending.
        for name in &names {
            crate::config_merge::keep_model_from(&mut next, &running, name);
        }
    }
    out.live = state.registry.apply_live(&next);
    // Process-wide, so never compared with `running`: a new generation's is the new config already,
    // and the Logs page sets the level without a word to it.
    if let Some(log) = &state.log_reload
        && let Err(e) = log.follow(&state.config)
    {
        warn!("{e:#}");
    }
    state.running.store(Arc::new(next));
    state
        .applied_revision
        .store(revision, std::sync::atomic::Ordering::Release);
    drop(held);
    if let Some(id) = out.to_load {
        info!(
            resource = id,
            "a model needs a runtime installed since the last start; the server restarts to load it"
        );
        state.restart_for_runtime();
    }
    out
}

/// Reload `names` as they run now (their files or runtimes changed, not the config), e.g. the
/// models that failed for a missing file once it is installed. One at a time with
/// [`apply_config`].
pub(crate) fn reload_models(state: &AppState, names: &[String]) -> Vec<crate::registry::Reload> {
    let _one = state.apply_lock.lock_recover();
    let running = state.running();
    names
        .iter()
        .filter_map(|n| match state.registry.reload_model(n, &running, None) {
            Ok(r) => Some(r),
            Err(e) => {
                warn!(model = %n, "not reloaded: {e:#}");
                None
            }
        })
        .collect()
}

/// Pick up a config file changed on disk (or a change another writer made, e.g. an export
/// that added its model) and apply it ([`apply_config`]).
pub(crate) fn sync_config(state: &AppState) {
    state.config.check_disk();
    if state.config.revision()
        != state
            .applied_revision
            .load(std::sync::atomic::Ordering::Acquire)
    {
        apply_config(state);
    }
}

#[cfg(test)]
mod tests;
