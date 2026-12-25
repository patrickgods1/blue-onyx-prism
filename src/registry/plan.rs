//! Planning the workers of a registry generation: for each enabled model, where it is headed
//! and whether it can be spawned at all. Pure decisions over the config, the provisioning plan
//! and what the runtimes offer; no threads are started here (`Spawner::spawn_model`
//! turns a [`ModelPlan`] into a worker). A plan made while other models compile asks through the
//! runtimes lock, which it tries or waits for a bounded time ([`RELOAD_LOCK_WAIT`]).

use super::{LoadedRuntimes, load_request, validate_names};
use crate::backend::spec::Device;
use crate::backend::{DeviceSpec, LoadRequest, Runtimes};
use crate::config::{Config, ModelConfig};
use crate::model::classes::resolve_class_names;
use crate::resources::catalog::ResourceKind;
use crate::resources::provision::{Block, Provision, Wait};
use crate::sync::LockExt;
use crate::worker::LiveSettings;
use anyhow::{Result, bail};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tracing::info;

/// What the planner asks the runtimes. [`Runtimes`] answers it directly; `LockedRuntimes`
/// answers through the generation's mutex (reloads); tests use a fake.
pub trait PlanRuntimes {
    /// The first runnable load candidate of `spec` for `model` and its option label; None when
    /// nothing can run, or when the runtimes are busy compiling and the answer is not worth
    /// waiting for.
    fn first_runnable(&self, spec: &DeviceSpec, model: &Path) -> Option<(Device, String)>;

    /// As [`Self::first_runnable`], but may wait a little for busy runtimes (a reload waits at
    /// most [`RELOAD_LOCK_WAIT`]; None when they stay busy).
    fn first_runnable_wait(&self, spec: &DeviceSpec, model: &Path) -> Option<(Device, String)> {
        self.first_runnable(spec, model)
    }

    /// Whether anything `spec` can fall back to runs `model` now. Yes while the runtimes are busy: one
    /// of them compiles, and the load finds out. Never waits.
    fn runs_now(&self, spec: &DeviceSpec, model: &Path) -> bool {
        self.first_runnable(spec, model).is_some()
    }

    /// OpenVINO is loaded. Never waits.
    fn openvino_loaded(&self) -> bool;
}

impl PlanRuntimes for Runtimes {
    fn first_runnable(&self, spec: &DeviceSpec, model: &Path) -> Option<(Device, String)> {
        Runtimes::first_runnable(self, spec, model)
    }

    fn openvino_loaded(&self) -> bool {
        self.openvino().is_some()
    }
}

/// The spec, label and planned devices helpers need the runtimes lock; a reload must not wait
/// behind a model that is compiling, so it only tries.
pub(super) fn try_lock_runtimes(
    rt: &Mutex<Runtimes>,
) -> Option<std::sync::MutexGuard<'_, Runtimes>> {
    rt.try_lock_recover()
}

/// How long a reload waits for the runtimes lock before planning without it (PL-11): a model
/// compiling on another worker holds the lock for the whole compile (minutes on a first GPU
/// compile), and the config-save path must not wait for that.
pub const RELOAD_LOCK_WAIT: Duration = Duration::from_secs(2);

/// [`try_lock_runtimes`], retried for at most `wait` (None: still busy).
fn lock_runtimes_within(
    rt: &Mutex<Runtimes>,
    wait: Duration,
) -> Option<std::sync::MutexGuard<'_, Runtimes>> {
    try_lock_within(rt, wait)
}

/// Try to lock `m` for at most `wait`, polling (std has no timed mutex lock).
fn try_lock_within<T>(m: &Mutex<T>, wait: Duration) -> Option<std::sync::MutexGuard<'_, T>> {
    let deadline = Instant::now() + wait;
    loop {
        if let Some(g) = m.try_lock_recover() {
            return Some(g);
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The generation's shared runtimes, for planning a reload while other models may compile:
/// the label query only tries the lock, the interim-device query waits for it at most
/// [`RELOAD_LOCK_WAIT`] (PL-11: a reload runs on the config-save path and must not wait for a
/// whole compile; when the lock stays busy the model waits for its downloads instead of
/// loading on an interim device).
pub(super) struct LockedRuntimes<'a>(pub &'a Mutex<Runtimes>, pub LoadedRuntimes);

impl PlanRuntimes for LockedRuntimes<'_> {
    fn first_runnable(&self, spec: &DeviceSpec, model: &Path) -> Option<(Device, String)> {
        try_lock_runtimes(self.0)?.first_runnable(spec, model)
    }

    fn first_runnable_wait(&self, spec: &DeviceSpec, model: &Path) -> Option<(Device, String)> {
        lock_runtimes_within(self.0, RELOAD_LOCK_WAIT)?.first_runnable(spec, model)
    }

    fn runs_now(&self, spec: &DeviceSpec, model: &Path) -> bool {
        try_lock_runtimes(self.0).is_none_or(|rt| rt.first_runnable(spec, model).is_some())
    }

    fn openvino_loaded(&self) -> bool {
        self.1.openvino
    }
}

/// Whether a planned model can be spawned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanOutcome {
    /// Spawn a worker (it may still wait for downloads: see [`ModelPlan::wait`]).
    Spawn,
    /// No worker can be set up: the message becomes the model's `Failed` state (missing file,
    /// pending export, bad classes, downloads that must be fetched by hand).
    Failed(String),
}

/// Everything `Spawner::spawn_model` needs to start the worker of one model.
#[derive(Debug)]
pub struct ModelPlan {
    pub name: String,
    /// Absolute model path.
    pub path: PathBuf,
    /// Where to run (for a failed plan: the best guess, unused).
    pub device: DeviceSpec,
    pub load: LoadRequest,
    /// Empty while `wait` is set (read from disk once the files are there).
    pub classes: Vec<String>,
    pub live: LiveSettings,
    pub lazy: bool,
    /// Downloads the worker waits for before loading; None when the model can load now.
    pub wait: Option<Wait>,
    /// The config entry with its paths resolved.
    pub model: ModelConfig,
    /// Where the model is headed (its first runnable load candidate) and that option's label.
    pub planned: Option<(Device, String)>,
    pub outcome: PlanOutcome,
}

/// Plans for every enabled model of `config`, in config order. Errors for duplicate names.
pub fn plan_models<R: PlanRuntimes + ?Sized>(
    config: &Config,
    runtimes: &R,
    provision: Option<&Provision>,
    best_cpu: DeviceSpec,
) -> Result<Vec<ModelPlan>> {
    validate_names(config)?;
    Ok(config
        .enabled_models()
        .map(|m| plan_model(config, m, runtimes, provision, best_cpu))
        .collect())
}

/// The plan of one model (`m` is an entry of `config`).
pub fn plan_model<R: PlanRuntimes + ?Sized>(
    config: &Config,
    m: &ModelConfig,
    runtimes: &R,
    provision: Option<&Provision>,
    best_cpu: DeviceSpec,
) -> ModelPlan {
    let name = m.effective_name();
    let path = config.data_path(&m.path);
    let load = load_request(config, m, path.clone());
    let model = ModelConfig {
        path: path.clone(),
        classes: m.classes.as_deref().map(|c| config.data_path(c)),
        ..m.clone()
    };

    let spec = if config.force_cpu {
        Some(best_cpu)
    } else {
        config.device_spec_for(m).ok()
    };
    // Where it is headed, shown as "<label> (loading)".
    let planned = spec.and_then(|device| runtimes.first_runnable(&device, &path));

    let mut plan = ModelPlan {
        name: name.clone(),
        path: path.clone(),
        device: best_cpu,
        load,
        classes: Vec::new(),
        live: LiveSettings::for_model(config, m),
        lazy: m.lazy,
        wait: None,
        model,
        planned,
        outcome: PlanOutcome::Spawn,
    };

    // Downloads this model waits for (phase 7.3).
    // What was lost too often is given up, but not a model that something else runs.
    let runs_on_another = |p: &Provision| {
        p.auto_download
            && p.manual_failure(&name).is_some()
            && p.blocks(&name).iter().all(Block::is_runtime)
            && serves_now(spec, &path, runtimes)
    };
    let provision = provision.filter(|p| {
        !runs_without_ours(p.blocks(&name), spec, &path, runtimes) && !runs_on_another(p)
    });
    if let Some(p) = provision
        && let Some(msg) = p.manual_failure(&name)
    {
        plan.outcome = PlanOutcome::Failed(msg);
        return plan;
    }
    let mut wait = provision.and_then(|p| p.wait_for(&name));
    if runtimes.openvino_loaded() {
        // No restart loads ours beside it (`Provision::restart_for`): a wait for it would not end.
        wait = wait.and_then(Wait::without_openvino);
    }
    if let Some(w) = &wait {
        let only_runtimes = w.blocks().iter().all(|b| b.is_runtime());
        if only_runtimes && path.is_file() {
            let device = config.device_spec_for(m).unwrap_or(best_cpu);
            if let Some((interim, _)) = runtimes.first_runnable_wait(&device, &path) {
                let ids: Vec<&str> = w.blocks().iter().map(|b| b.resource.id).collect();
                info!(
                    model = %name,
                    "loading on {} while {} downloads; switching after it is installed",
                    interim,
                    ids.join(", ")
                );
                wait = None;
            }
        }
    }

    let setup = (|| -> Result<(DeviceSpec, Vec<String>)> {
        // `force_cpu`: the best CPU option (OpenVINO, else ONNX Runtime).
        let device = if config.force_cpu {
            best_cpu
        } else {
            config.device_spec_for(m)?
        };
        if wait.is_some() {
            // Class names are read after the files arrive (in the worker).
            return Ok((device, Vec::new()));
        }
        // An exported model's file is made by a user-started export, never downloaded;
        // a file from another version (the old RF-DETR large download) is not used.
        if let Some(r) = crate::resources::export::pending_export(&path) {
            bail!(
                "{}",
                crate::resources::export::needs_export_message(r, &m.path, path.is_file())
            );
        }
        if !path.is_file() {
            bail!(
                "model file not found: {}; it was not downloaded yet or `path` points to the \
                 wrong place; download it with `download-models` (or the Resources page) or fix \
                 `path` for this model",
                path.display()
            );
        }
        let classes_path = m.classes.as_deref().map(|c| config.data_path(c));
        let classes = resolve_class_names(&path, classes_path.as_deref()).map_err(|e| {
            anyhow::anyhow!(
                "{e:#}; the classes file is missing or not a YOLO-style `names:` list or map; \
                 fix the file or the `classes` path of this model (or remove it to use \
                 <model>.yaml or COCO-80)"
            )
        })?;
        Ok((device, classes))
    })();
    match setup {
        Ok((device, classes)) => {
            plan.device = device;
            plan.classes = classes;
            plan.wait = wait;
        }
        Err(e) => plan.outcome = PlanOutcome::Failed(format!("{e:#}")),
    }
    plan
}

/// Whether a model that waits for `blocks` runs without them: all it lacks is the OpenVINO this server
/// downloads, another one is loaded (the system's, or one from a folder that the config no longer
/// names), and something runs it now. (An ONNX Runtime that is loaded never counts as missing.)
fn runs_without_ours<R: PlanRuntimes + ?Sized>(
    blocks: &[Block],
    spec: Option<DeviceSpec>,
    path: &Path,
    runtimes: &R,
) -> bool {
    runtimes.openvino_loaded()
        && blocks
            .iter()
            .all(|b| b.resource.kind == ResourceKind::OpenVinoRuntime)
        && serves_now(spec, path, runtimes)
}

/// The model's file is there and something runs it now.
fn serves_now<R: PlanRuntimes + ?Sized>(
    spec: Option<DeviceSpec>,
    path: &Path,
    runtimes: &R,
) -> bool {
    path.is_file() && spec.is_some_and(|spec| runtimes.runs_now(&spec, path))
}

#[cfg(test)]
mod tests;
