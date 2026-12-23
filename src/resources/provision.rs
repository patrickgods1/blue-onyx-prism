//! Service startup integration (docs/PLAN.md, phase 7.3): before each registry generation the
//! runner asks the [`Provisioner`] what the config needs; missing resources are queued on the
//! download manager (which outlives generations) and models blocked on them wait with live
//! progress in their state.
//!
//! Rules:
//! - **Model files** (`model:*`): the blocked worker waits and loads as soon as they are
//!   installed, in the same generation.
//! - **Runtimes** (OpenVINO, an ONNX Runtime flavor, the CUDA libraries): runtimes are created
//!   once per generation, so when one is installed the runner starts a new generation
//!   ([`Provision::restart_for`]), and so does a config change that needs one installed since the
//!   generation started ([`runtime_to_load`]). While it downloads, a model whose file is present
//!   and which has some runnable option *now* (e.g. OpenVINO CPU while ONNX Runtime CUDA downloads)
//!   loads on that in the meantime; otherwise it waits.
//! - A second ONNX Runtime flavor while one is already loaded in this process cannot be used
//!   before the process restarts; it is downloaded and marked active for the next start.
//! - **Updates** (an installed runtime or model file from an older pin, [`Need::update_from`]):
//!   queued like any need but blocking no model, which keeps running on the installed version; a
//!   loaded runtime's update is used after the process restarts (`manager::in_use`). Before
//!   planning, what waits beside any runtime that is not in use is swapped in, when it is the
//!   catalog's version, and a runtime that a crash left missing mid-swap is put back.
//! - **`auto_download: false`**: nothing is downloaded; blocked models are `Failed` with
//!   [`Resolution::manual_message`] (the missing resources and the command to run). One that lacks
//!   only our OpenVINO runs all the same where another one is loaded (`registry::plan`).
//! - Downloads are queued model files first, then CPU-fallback runtimes (small, so something can
//!   run early), then the rest.

use super::catalog::{self, Flavor, Resource, ResourceKind};
use super::manager::{self, Manager, ManagerOptions, State, Subscribers, Subscription};
use super::resolve::{self, Need, Resolution};
use crate::backend::spec::{Device, Runtime, Target};
use crate::cli::shown::{self, ShownCommand};
use crate::config::Config;
use crate::sync::LockExt;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

/// How long the service waits for another process's download lock before retrying later.
pub const SERVICE_LOCK_WAIT: Duration = Duration::from_secs(5);

/// Whose resources these are, and test hooks.
#[derive(Clone, Default)]
pub struct ProvisionOptions {
    /// The command that fetches them by hand, for the messages of `auto_download: false`.
    pub fetch: Option<ShownCommand>,
    /// Extra downloadable models (see `resolve::Installed::extra_models`).
    pub extra_models: Vec<&'static Resource>,
    /// Retry schedule override for the manager.
    pub backoff: Option<fn(u32) -> Duration>,
    /// Attempts per download before giving up (default [`manager::SERVICE_MAX_ATTEMPTS`]).
    pub max_attempts: Option<u32>,
    /// Replaces the YOLO26 exporter's process runner and downloads (tests).
    pub export_hooks: Option<(
        Arc<dyn super::export::CommandRunner>,
        Arc<dyn super::export::Fetcher>,
    )>,
}

impl ProvisionOptions {
    /// For the service at the config file `config`.
    pub fn for_config(config: &Path) -> Self {
        Self {
            fetch: Some(shown::shown_for(config, resolve::FETCH)),
            ..Self::default()
        }
    }
}

impl std::fmt::Debug for ProvisionOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProvisionOptions")
            .field("extra_models", &self.extra_models)
            .field("export_hooks", &self.export_hooks.is_some())
            .finish_non_exhaustive()
    }
}

/// Owns the download manager (and the YOLO26 exporter) across registry generations, and the list
/// of who hears of its downloads ([`Self::subscribe`]): the manager is made when something is
/// first downloaded, which can be long after a generation started.
///
/// The run's stop calls [`Self::stop_for_exit`] explicitly (RA restart-2): the exporter's and the
/// manager's own `Drop` would only run once the last `Arc` of this provisioner goes, which a
/// process-wide holder can delay past the process exit. After the stop both stay in their
/// slots, stopped: a late caller gets an exporter that refuses new exports and a manager whose
/// jobs fail at once, never a fresh thread that would outlive the stop.
#[derive(Debug)]
pub struct Provisioner {
    manager: std::sync::Mutex<Option<Arc<Manager>>>,
    exporter: std::sync::Mutex<Option<Arc<super::export::Exporter>>>,
    /// Who hears of finished downloads ([`Self::subscribe`]).
    subscribers: Subscribers,
    opts: ProvisionOptions,
    /// [`Self::stop_for_exit`] ran.
    stopped: std::sync::atomic::AtomicBool,
}

impl Default for Provisioner {
    fn default() -> Self {
        Self::new()
    }
}

impl Provisioner {
    /// The process (or this run, for an in-process restart) is stopping (audit 2026-11 phase 1,
    /// step 1 of the stop): cancel every queued and the running model export (its process tree
    /// is killed and its staging removed, as on a user cancel; the export's in-flight download
    /// is cancelled with it) and stop the download thread (the running download keeps its
    /// `.partial` for the next start), without waiting past `deadline`. Both are signalled
    /// first and then joined, so they stop in parallel. Idempotent.
    pub fn stop_for_exit(&self, deadline: std::time::Instant) {
        use std::sync::atomic::Ordering;
        self.stopped.store(true, Ordering::SeqCst);
        let exporter = self.exporter();
        let manager = self.manager();
        if let Some(e) = &exporter {
            e.request_stop();
        }
        if let Some(m) = &manager {
            m.request_stop();
        }
        if let Some(e) = &exporter
            && !e.shutdown_by(deadline)
        {
            warn!("the model export did not stop before the service's stop deadline");
        }
        if let Some(m) = &manager {
            m.shutdown_by(deadline);
        }
    }

    fn is_stopped(&self) -> bool {
        self.stopped.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub fn new() -> Self {
        Self::with_options(ProvisionOptions::default())
    }

    pub fn with_options(opts: ProvisionOptions) -> Self {
        Self {
            manager: std::sync::Mutex::new(None),
            exporter: std::sync::Mutex::new(None),
            subscribers: Subscribers::default(),
            opts,
            stopped: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// The YOLO26 exporter, once an export was started.
    pub fn exporter(&self) -> Option<Arc<super::export::Exporter>> {
        self.exporter.lock_recover().clone()
    }

    /// The YOLO26 exporter, started on first use (Config page Export buttons). Its downloads go
    /// through [`Self::manager_for`].
    pub fn exporter_for(&self, config: &Config) -> Arc<super::export::Exporter> {
        let mut slot = self.exporter.lock_recover();
        if let Some(e) = slot.as_ref() {
            return e.clone();
        }
        let (runner, fetcher): (
            Arc<dyn super::export::CommandRunner>,
            Arc<dyn super::export::Fetcher>,
        ) = match &self.opts.export_hooks {
            Some((r, f)) => (r.clone(), f.clone()),
            None => (
                Arc::new(super::export::SystemRunner),
                Arc::new(super::export::ManagerFetcher::new(self.manager_for(config))),
            ),
        };
        let e = Arc::new(super::export::Exporter::start(runner, fetcher));
        if self.is_stopped() {
            // Started after the stop (a late request): refuses every export.
            e.request_stop();
        }
        *slot = Some(e.clone());
        e
    }

    /// Finished and failed downloads of this run from now on, until the subscription is dropped;
    /// also those of a manager that is made later.
    pub fn subscribe(&self) -> Subscription {
        self.subscribers.subscribe()
    }

    #[cfg(test)]
    pub(crate) fn subscribers(&self) -> &Subscribers {
        &self.subscribers
    }

    /// The manager, once something was queued.
    pub fn manager(&self) -> Option<Arc<Manager>> {
        self.manager.lock_recover().clone()
    }

    /// Extra downloadable models (test hook, see [`ProvisionOptions`]).
    pub fn extra_models(&self) -> &[&'static Resource] {
        &self.opts.extra_models
    }

    /// The download manager, started on first use (also used by the web UI's Download
    /// buttons).
    pub fn manager_for(&self, config: &Config) -> Arc<Manager> {
        let mut slot = self.manager.lock_recover();
        if let Some(m) = slot.as_ref() {
            return m.clone();
        }
        let mut mo = ManagerOptions::new(config.data_root());
        mo.retry = true;
        mo.max_attempts = Some(
            self.opts
                .max_attempts
                .unwrap_or(manager::SERVICE_MAX_ATTEMPTS),
        );
        mo.lock_wait = Some(SERVICE_LOCK_WAIT);
        mo.subscribers = self.subscribers.clone();
        if let Some(b) = self.opts.backoff {
            mo.backoff = b;
        }
        let m = Arc::new(Manager::start(mo));
        if self.is_stopped() {
            // Started after the stop (a late request): its jobs fail at once.
            m.shutdown_by(std::time::Instant::now());
        }
        *slot = Some(m.clone());
        m
    }

    /// Plan one generation: what is installed, what the config needs, mark the wanted ONNX
    /// Runtime flavor active when it is installed and none is loaded yet, and (with
    /// `auto_download`) queue the downloads. `loaded_ort` is the flavor this process already
    /// loaded in an earlier generation (it cannot change before the process restarts).
    pub fn prepare(&self, config: &Config, loaded_ort: Option<Flavor>) -> Provision {
        let root = config.data_root();
        let hw = crate::backend::detect::hardware();
        // Before anything looks at what is installed: a runtime a crash left missing in the
        // middle of an update's swap is put back (RA resources-10), and what was downloaded for a
        // runtime in use is put in place (RA resources-11), also beside what is left of a damaged
        // one, which would be planned again. Not for one that is still in use.
        for target in manager::runtime_targets(&root) {
            manager::recover_missing(&root, &target);
        }
        let here = catalog::Platform::current();
        for r in catalog::for_platform(here.os, here.arch).filter(|r| r.kind.is_runtime()) {
            let dir = root.join(r.dest);
            if manager::waits_for_next_start(r, &dir) {
                manager::apply_pending(&dir);
            }
        }
        let mut installed = resolve::detect_installed(config, &root, None);
        installed.extra_models = self.opts.extra_models.clone();
        if loaded_ort.is_some() {
            installed.active_ort = loaded_ort;
        }
        let mut resolution = resolve::needed(config, hw, &installed);
        resolution.fetch.clone_from(&self.opts.fetch);
        if resolution.ort_activation().is_some() {
            match manager::apply_ort_activation(&resolution, &root) {
                Ok(Some(f)) if loaded_ort.is_none() => {
                    info!("ONNX Runtime flavor '{f}' marked active")
                }
                Ok(Some(f)) => info!(
                    "ONNX Runtime flavor '{f}' marked active; it is used after the process restarts"
                ),
                Ok(None) => {}
                Err(e) => warn!("{e:#}"),
            }
        }
        for m in &resolution.models {
            if let Some(e) = &m.error {
                warn!(model = %m.model, "{e}");
            }
        }
        for n in &resolution.optional {
            match (&n.update_from, &n.unusable) {
                (Some(old), None) => info!(
                    "{} {} is available ({}; {} is installed and keeps working); set \
                     allow_large_downloads, or press Update on the Config page, to download it",
                    n.id(),
                    n.resource.version,
                    catalog::format_size(n.size()),
                    old
                ),
                (Some(old), Some(why)) => info!(
                    "{} could use {} {} ({}) on its planned device; the installed {old} cannot \
                     run there: {why}; set allow_large_downloads to download what that device \
                     needs",
                    n.blocking_models.join(", "),
                    n.id(),
                    n.resource.version,
                    catalog::format_size(n.size())
                ),
                _ => info!(
                    "{} could use {} ({}); set allow_large_downloads to download it",
                    n.blocking_models.join(", "),
                    n.id(),
                    catalog::format_size(n.size())
                ),
            }
        }

        let mut jobs = Vec::new();
        let mut in_flight: Vec<(&'static str, String)> = Vec::new();
        let manager = if resolution.needs.is_empty() {
            self.manager()
        } else if config.auto_download {
            let list: Vec<String> = resolution
                .needs
                .iter()
                .map(|n| format!("{} ({})", n.resource.describe(), n.reason))
                .collect();
            info!("downloading missing resources: {}", list.join("; "));
            let m = self.manager_for(config);
            let mut ordered: Vec<&Need> = resolution.needs.iter().collect();
            ordered.sort_by_key(|n| priority(n));
            let ordered: Vec<Need> = ordered.into_iter().cloned().collect();
            for job in manager::jobs_for(&resolution, &ordered, &root) {
                let key = m.enqueue(job.clone());
                jobs.push((key, job));
            }
            Some(m)
        } else {
            // Nothing is queued automatically, but a download started by hand (web UI, `fetch`
            // in this process) still counts.
            if let Some(m) = self.manager() {
                for st in m.statuses() {
                    let wanted = resolution.needs.iter().any(|n| n.id() == st.id);
                    if wanted && !matches!(st.state, State::Failed { retry_at: None, .. }) {
                        in_flight.push((st.id, st.key.clone()));
                    }
                }
            }
            if let Some(msg) = resolution.manual_message() {
                warn!("{msg}");
            }
            self.manager()
        };

        // Jobs per need, in resolution order (keys as the manager knows them).
        let keys: HashMap<&str, String> = jobs
            .iter()
            .map(|(k, j)| (j.resource.id, k.clone()))
            .chain(in_flight.iter().map(|(id, k)| (*id, k.clone())))
            .collect();
        let in_flight: std::collections::HashSet<String> =
            in_flight.into_iter().map(|(_, k)| k).collect();
        let mut blocks: HashMap<String, Vec<Block>> = HashMap::new();
        for n in &resolution.needs {
            let key = keys
                .get(n.id())
                .cloned()
                .unwrap_or_else(|| n.id().to_string());
            for model in &n.blocking_models {
                blocks
                    .entry(crate::registry::normalize_name(model))
                    .or_default()
                    .push(Block {
                        key: key.clone(),
                        resource: n.resource,
                    });
            }
        }
        Provision {
            resolution,
            manager,
            blocks,
            auto_download: config.auto_download,
            in_flight,
            installed: installed.resources,
            folder_warnings: folder_warnings(config),
        }
    }
}

/// What to tell of the keys of `config` that name a runtime folder without the runtime's library:
/// what is named, what is used instead now and what to do. Nothing of a key that is not set or names
/// a folder that is used.
pub fn folder_warnings(config: &Config) -> Vec<String> {
    use crate::backend::libs::{self, OrtSource};
    let root = config.data_root();
    let mut out = Vec::new();
    if let Some(named) = &config.openvino_dir
        && config.usable_openvino_dir().is_none()
    {
        let held = libs::openvino_folder_fixed()
            .then(libs::loaded_openvino_c)
            .flatten();
        out.push(folder_warning(&UselessFolder {
            key: "openvino_dir",
            title: "OpenVINO",
            wrong: format!(
                "that is not an OpenVINO install folder, which contains the folder runtime with {} \
                 below it",
                libs::openvino_c_file_name()
            ),
            expected: "",
            named: crate::resolve_path(named),
            held,
            other: libs::openvino_source(config.openvino_dir_effective().as_deref()),
            by_env: false,
            decided: libs::openvino_dir_from_outside(),
            target: root.join(libs::BUNDLED_DIR_NAME),
            auto_download: config.auto_download,
        }));
    }
    if let Some(named) = &config.onnxruntime_dir
        && cfg!(feature = "onnxruntime")
    {
        let named = crate::resolve_path(named);
        let found = config.ort_options().find();
        // The folder of the downloads itself counts too: each is in a folder of its own in it.
        let used = found.source == OrtSource::Config
            || found
                .library
                .as_ref()
                .is_some_and(|lib| lib.starts_with(&named));
        if !used {
            out.push(folder_warning(&UselessFolder {
                key: "onnxruntime_dir",
                title: "ONNX Runtime",
                wrong: format!(
                    "ONNX Runtime ({}) is not there",
                    libs::ort_library_file_name()
                ),
                expected: "It must name the folder that directly holds this file. ",
                named,
                held: crate::backend::held_onnxruntime(),
                other: found
                    .library
                    .and_then(|lib| lib.parent().map(std::path::Path::to_path_buf)),
                by_env: found.source == OrtSource::Env,
                decided: None,
                target: root.join(libs::ORT_DIR_NAME),
                auto_download: config.auto_download,
            }));
        }
    }
    out
}

/// A runtime folder the config names although the runtime's library is not in it.
struct UselessFolder<'a> {
    key: &'a str,
    title: &'a str,
    /// What is wrong with [`Self::named`]. A folder that holds OpenVINO's library itself, as the
    /// system's does, is not said to lack it.
    wrong: String,
    /// The sentence that says which folder the key is for, where [`Self::wrong`] does not.
    expected: &'a str,
    named: std::path::PathBuf,
    /// The library this process loaded, which it keeps.
    held: Option<std::path::PathBuf>,
    /// The folder (OpenVINO of the system: the library) that is used instead.
    other: Option<std::path::PathBuf>,
    /// `ORT_DYLIB_PATH` names [`Self::other`].
    by_env: bool,
    /// What `OPENVINO_INSTALL_DIR` names: it wins over the key.
    decided: Option<std::path::PathBuf>,
    /// Where a download goes.
    target: std::path::PathBuf,
    auto_download: bool,
}

fn folder_warning(f: &UselessFolder<'_>) -> String {
    let (key, title) = (f.key, f.title);
    let what = format!("{key} names {}, but {}.", f.named.display(), f.wrong);
    let option = key.replace('_', "-");
    if let Some(dir) = &f.decided {
        return format!(
            "{what} The setting has no effect anyway: the environment variable {} is set to {}, and \
             only that counts. Correct or unset the variable, correct or remove {key} in the config \
             file (or the option --{option}), then restart the service or the program.",
            crate::backend::libs::ENV_INSTALL_DIR,
            dir.display()
        );
    }
    let download = "download it (Config > Resources), then press Restart server.";
    if f.other.is_none() && f.held.is_none() && f.named == f.target {
        return if f.auto_download {
            format!("{what} The server downloads {title} into that folder when a model needs it.")
        } else {
            format!("{what} To get {title}, {download}")
        };
    }
    let instead = match (&f.held, &f.other) {
        (Some(held), other) if !other.as_ref().is_some_and(|o| held.starts_with(o)) => format!(
            "{} stays in use until the service or the program is restarted.",
            held.display()
        ),
        (_, Some(other)) if f.by_env => format!(
            "{} is used instead, because {} names it.",
            other.display(),
            crate::backend::libs::ENV_ORT_DYLIB_PATH
        ),
        (_, Some(other)) => format!("{} is used instead.", other.display()),
        _ if f.auto_download => format!(
            "The server downloads {title} into {} when a model needs it.",
            f.target.display()
        ),
        _ => format!("No other {title} was found when the server started: {download}"),
    };
    format!(
        "{what} {}{instead} Correct or remove {key} in the config file (or the option \
         --{option}), then restart the service or the program.",
        f.expected
    )
}

/// Download order: model files, then CPU fallbacks (they block nothing and are small, so a
/// model can run early), then the runtimes models wait for.
fn priority(n: &Need) -> u8 {
    match (n.resource.kind, n.blocking_models.is_empty()) {
        (ResourceKind::Model | ResourceKind::BenchImages | ResourceKind::ExportModel, _) => 0,
        (_, true) => 1,
        _ => 2,
    }
}

/// One resource a model waits for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// Manager key of the job (the resource id when nothing was queued).
    pub key: String,
    pub resource: &'static Resource,
}

impl Block {
    /// A runtime (needs a new generation), not a model file.
    pub fn is_runtime(&self) -> bool {
        !self.resource.kind.is_plain_files()
    }
}

/// The plan of one generation.
pub struct Provision {
    pub resolution: Resolution,
    manager: Option<Arc<Manager>>,
    /// Normalized model name -> what it waits for.
    blocks: HashMap<String, Vec<Block>>,
    pub auto_download: bool,
    /// With `auto_download: false`: keys of downloads started by hand that models may wait for.
    in_flight: std::collections::HashSet<String>,
    /// Ids of the runtimes and libraries that were installed when this plan was made.
    installed: BTreeSet<String>,
    /// What is wrong with the runtime folders the config names ([`folder_warnings`]).
    pub folder_warnings: Vec<String>,
}

impl std::fmt::Debug for Provision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Provision")
            .field("needs", &self.resolution.needs.len())
            .field("blocks", &self.blocks)
            .field("auto_download", &self.auto_download)
            .finish_non_exhaustive()
    }
}

/// What a blocked model should do now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WaitStatus {
    /// Still downloading (or retrying); the text goes into the model state.
    Pending(String),
    /// Every file is installed: load now.
    Ready,
    /// A runtime it needs is installed; a new generation will load it.
    AwaitingRestart(String),
    /// A download failed for good.
    Failed(String),
}

/// A blocked model's view of its downloads (polled by its worker).
#[derive(Clone)]
pub struct Wait {
    manager: Arc<Manager>,
    blocks: Vec<Block>,
    /// Set once everything is downloaded: part of it only replaces a copy in use
    /// ([`manager::waits_for_next_start`]). Asked once, as [`Self::poll`] goes on for as long as
    /// the model waits.
    needs_process_restart: std::sync::OnceLock<bool>,
    /// Tests: the statuses [`Self::poll`] answers instead of the manager's (QA-273).
    #[cfg(test)]
    script: Option<WaitScript>,
}

/// Tests (QA-273): what a scripted [`Wait`] answers, in order; the last status is held until
/// another is pushed. Clones share the script, so a test keeps one to push and count polls.
#[cfg(test)]
#[derive(Debug, Clone, Default)]
pub(crate) struct WaitScript(
    Arc<std::sync::Mutex<(std::collections::VecDeque<WaitStatus>, usize)>>,
);

#[cfg(test)]
impl WaitScript {
    pub(crate) fn new(statuses: impl IntoIterator<Item = WaitStatus>) -> Self {
        let s = Self::default();
        s.0.lock_recover().0.extend(statuses);
        s
    }

    /// Answer `status` once the statuses before it were polled.
    pub(crate) fn push(&self, status: WaitStatus) {
        self.0.lock_recover().0.push_back(status);
    }

    /// How often the script was polled.
    pub(crate) fn polls(&self) -> usize {
        self.0.lock_recover().1
    }

    fn next(&self) -> WaitStatus {
        let mut g = self.0.lock_recover();
        g.1 += 1;
        if g.0.len() > 1 {
            g.0.pop_front().unwrap_or(WaitStatus::Ready)
        } else {
            g.0.front()
                .cloned()
                .unwrap_or_else(|| WaitStatus::Pending(String::new()))
        }
    }
}

#[cfg(test)]
impl Wait {
    /// A wait on `blocks` that answers from `script` (`manager` is never asked).
    pub(crate) fn scripted(manager: Arc<Manager>, blocks: Vec<Block>, script: WaitScript) -> Self {
        Self {
            manager,
            blocks,
            needs_process_restart: Default::default(),
            script: Some(script),
        }
    }
}

#[cfg(test)]
impl Provision {
    /// [`Self::none`] with `model` waiting for `blocks` on `manager` (QA-151).
    pub(crate) fn with_blocks(
        config: &Config,
        manager: Arc<Manager>,
        model: &str,
        blocks: Vec<Block>,
    ) -> Self {
        let mut p = Self::none(config);
        p.manager = Some(manager);
        p.auto_download = true;
        p.blocks
            .insert(crate::registry::normalize_name(model), blocks);
        p
    }
}

impl std::fmt::Debug for Wait {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Wait")
            .field("blocks", &self.blocks)
            .finish()
    }
}

impl Wait {
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    pub fn poll(&self) -> WaitStatus {
        #[cfg(test)]
        if let Some(script) = &self.script {
            return script.next();
        }
        let mut pending: Vec<String> = Vec::new();
        let mut runtime_installed: Option<&'static str> = None;
        for b in &self.blocks {
            let state = match self.manager.status(&b.key) {
                Some(s) => s.state,
                // Never queued here and nobody left to run it.
                None if !self.manager.is_alive() => {
                    return WaitStatus::Failed(format!(
                        "{} is missing and the download manager is not running; restart the \
                         service, or run `{}`",
                        b.resource.title,
                        manager::fetch_command(b.resource)
                    ));
                }
                None => State::Queued,
            };
            match &state {
                State::Installed => {
                    if b.is_runtime() {
                        runtime_installed = Some(b.resource.title);
                    }
                }
                State::Failed { retry_at: None, .. } => {
                    return WaitStatus::Failed(state.describe_for(b.resource.title));
                }
                _ => pending.push(state.describe_for(b.resource.title)),
            }
        }
        // Queued behind another download (e.g. a CPU-fallback runtime): say which.
        let all_queued = self.blocks.iter().all(|b| {
            matches!(
                self.manager.status(&b.key).map(|s| s.state),
                None | Some(State::Queued) | Some(State::Installed)
            )
        });
        let active = all_queued
            .then(|| {
                self.manager.statuses().into_iter().find(|s| {
                    matches!(
                        s.state,
                        State::Downloading { .. } | State::Verifying | State::Extracting
                    )
                })
            })
            .flatten();
        match (pending.first(), runtime_installed) {
            (Some(first), _) => {
                let mut text = match pending.len() {
                    1 => first.clone(),
                    n => format!("{first} (+{} more)", n - 1),
                };
                if let Some(a) = active {
                    text.push_str(&format!("; first {}", a.state.describe_for(a.title)));
                }
                WaitStatus::Pending(text)
            }
            (None, Some(title)) => {
                let staged = |b: &Block| {
                    self.manager
                        .status(&b.key)
                        .is_some_and(|s| manager::waits_for_next_start(b.resource, &s.target))
                };
                let by_hand = self
                    .needs_process_restart
                    .get_or_init(|| self.blocks.iter().any(staged));
                WaitStatus::AwaitingRestart(if *by_hand {
                    format!(
                        "{title} is downloaded, but the old copy is still in place; {} to use it",
                        manager::next_start()
                    )
                } else {
                    format!("{title} installed; waiting for the restart that loads it")
                })
            }
            (None, None) => WaitStatus::Ready,
        }
    }
}

impl Provision {
    /// No downloads involved (e.g. for registries started without provisioning).
    pub fn none(config: &Config) -> Self {
        Self {
            resolution: Resolution {
                needs: Vec::new(),
                optional: Vec::new(),
                models: Vec::new(),
                ort_flavor: None,
                active_ort: None,
                ort_pinned: false,
                auto_download: config.auto_download,
                fetch: None,
            },
            manager: None,
            blocks: HashMap::new(),
            auto_download: config.auto_download,
            in_flight: Default::default(),
            installed: BTreeSet::new(),
            folder_warnings: Vec::new(),
        }
    }

    /// What `model` (effective name) waits for.
    pub fn blocks(&self, model: &str) -> &[Block] {
        self.blocks
            .get(&crate::registry::normalize_name(model))
            .map_or(&[], Vec::as_slice)
    }

    /// Whether the download manager has installed `b` since this generation listed it (the
    /// blocks are listed once, at the generation's start).
    pub fn block_installed(&self, b: &Block) -> bool {
        self.manager
            .as_ref()
            .and_then(|m| m.status(&b.key))
            .is_some_and(|s| matches!(s.state, State::Installed))
    }

    /// Something is missing (downloading, or to be fetched by hand).
    pub fn has_needs(&self) -> bool {
        !self.resolution.needs.is_empty()
    }

    /// The wait handle for a blocked model (None when it is not blocked or nothing downloads).
    pub fn wait_for(&self, model: &str) -> Option<Wait> {
        let blocks = self.blocks(model);
        if blocks.is_empty() || !self.downloading_all(model) {
            return None;
        }
        Some(Wait {
            manager: self.manager.clone()?,
            blocks: blocks.to_vec(),
            needs_process_restart: Default::default(),
            #[cfg(test)]
            script: None,
        })
    }

    /// `Failed` message for a blocked model when `auto_download` is off: what blocks this model
    /// (never another model's needs, never an update, which blocks nothing).
    pub fn manual_failure(&self, model: &str) -> Option<String> {
        if self.blocks(model).is_empty() || self.downloading_all(model) {
            return None;
        }
        self.resolution.manual_message_for(model)
    }

    /// Every resource `model` waits for is being downloaded (always with `auto_download`).
    fn downloading_all(&self, model: &str) -> bool {
        self.auto_download
            || self
                .blocks(model)
                .iter()
                .all(|b| self.in_flight.contains(&b.key))
    }

    /// Whether `resource`, just installed, warrants a new generation: it is a runtime, this process
    /// can still load it, and some model of this generation is not served on its planned device
    /// yet (`not_ready`: names of models that are not `Ready`, or loaded on an interim device).
    ///
    /// `loaded` is what this process has now, not what this plan was made with: the first
    /// generation loads its flavor after its plan is made.
    ///
    /// A runtime that is only on offer ([`Resolution::optional`]: a large one, not allowed by itself)
    /// was fetched by a person who wants it used, though the model is ready on another device. It
    /// counts once all that the model's device needs is `installed`, as the CUDA flavor does nothing
    /// for it without its libraries. An update never does: what is installed keeps working.
    ///
    /// A runtime this plan does not list was installed when the plan was made, and was downloaded
    /// again, or landed just before. It counts when it is not loaded and a model is planned on it,
    /// also one that is ready on another device meanwhile.
    pub fn restart_for(
        &self,
        resource: &Resource,
        not_ready: &[String],
        loaded: Loaded,
        installed: impl Fn(&str) -> bool,
    ) -> Result<(), String> {
        if !resource.kind.is_runtime() {
            return Err("it is no runtime".into());
        }
        if loaded.rules_out(resource.kind) {
            return Err(
                "this process keeps the runtime libraries it loaded first; restart the service \
                 or the program to use what was installed"
                    .into(),
            );
        }
        let offers = &self.resolution.optional;
        if let Some(offer) = offers.iter().find(|n| n.id() == resource.id) {
            if offer.update_from.is_some() || offer.blocking_models.is_empty() {
                return Err("no model waits for it".into());
            }
            let missing = offers.iter().find(|n| {
                n.device == offer.device
                    && n.blocking_models
                        .iter()
                        .any(|m| offer.blocking_models.contains(m))
                    && (n.unusable.is_some() || (n.update_from.is_none() && !installed(n.id())))
            });
            return match missing {
                Some(n) => Err(format!("the model that needs it needs {} too", n.id())),
                None => Ok(()),
            };
        }
        if !self.resolution.needs.iter().any(|n| n.id() == resource.id) {
            // The CUDA libraries are of no use before their flavor is there.
            let usable = resource.kind != ResourceKind::CudaLibs
                || loaded.ort_held
                || installed(Flavor::Cuda.resource_id());
            let waits = |m: &resolve::ModelPlan| {
                usable
                    && m.device
                        .is_some_and(|d| self.runtimes_of(d).contains(&resource.kind))
            };
            return if resource.kind == ResourceKind::OpenVinoRuntime && loaded.openvino {
                Err("OpenVINO is loaded already".into())
            } else if self.resolution.models.iter().any(waits) {
                Ok(())
            } else {
                Err("no model waits for it".into())
            };
        }
        let blocked = self
            .blocks
            .values()
            .flatten()
            .any(|b| b.resource.id == resource.id);
        if blocked || !not_ready.is_empty() {
            Ok(())
        } else {
            Err("every model already runs on its planned device".into())
        }
    }

    /// The runtimes a model on `device` uses by this plan.
    fn runtimes_of(&self, device: Device) -> Vec<ResourceKind> {
        match device.runtime {
            Runtime::OpenVino => vec![ResourceKind::OpenVinoRuntime],
            Runtime::Ort => {
                let flavor = self.resolution.ort_flavor.map(ResourceKind::OnnxRuntime);
                let libs = matches!(device.target, Target::Cuda | Target::TensorRt)
                    .then_some(ResourceKind::CudaLibs);
                flavor.into_iter().chain(libs).collect()
            }
        }
    }

    /// Models of this generation that should load on what is runnable now while their runtime
    /// downloads (decided by the registry; recorded for [`Self::restart_for`]).
    pub fn is_blocked_on_runtime(&self, model: &str) -> bool {
        self.blocks(model).iter().any(Block::is_runtime)
    }
}

/// The runtimes this process has loaded. A new generation can load the others, except an ONNX
/// Runtime library beside the one that is held, a new copy of an OpenVINO library that opened but
/// failed, and CUDA libraries after the first try.
#[derive(Debug, Clone, Copy, Default)]
pub struct Loaded {
    pub openvino: bool,
    /// The ONNX Runtime flavor.
    pub ort: Option<Flavor>,
    /// An ONNX Runtime library is held, also one that does not work
    /// ([`crate::backend::held_onnxruntime`]).
    pub ort_held: bool,
    /// The CUDA libraries were tried, also when none of them loaded
    /// ([`crate::backend::libs::cuda_libs_tried`]).
    pub cuda_libs: bool,
}

impl Loaded {
    /// What this process holds keeps `runtime` from ever being loaded by it. Only the CUDA flavor
    /// uses the CUDA libraries.
    pub fn rules_out(&self, runtime: ResourceKind) -> bool {
        match runtime {
            ResourceKind::OnnxRuntime(_) => self.ort_held,
            ResourceKind::CudaLibs => {
                self.cuda_libs || self.ort_held && self.ort != Some(Flavor::Cuda)
            }
            _ => false,
        }
    }
}

/// The runtime that a model is planned on by `plan`, just made for a config change, and that this
/// generation cannot have loaded: it is installed now, but was not when the generation started
/// (`started`, its own first plan), or was put in place again since (`landed`, see
/// [`crate::server::AppState`]). None: no such runtime, or one only a process restart loads.
///
/// Every model counts, not only the ones the change reloads: a runtime that another model waits for
/// may land just before this plan, and is missing from it then.
///
/// Compared with what was installed, not only with what is `loaded`: the generation that follows
/// has the runtime at its start even when the library then does not load, so one that is broken is
/// tried once and not at every save.
pub fn runtime_to_load(
    started: &Provision,
    plan: &Provision,
    landed: &BTreeSet<&str>,
    loaded: Loaded,
) -> Option<&'static str> {
    let has_cuda = plan.installed.contains(Flavor::Cuda.resource_id());
    let devices = plan.resolution.models.iter().filter_map(|m| m.device);
    devices
        .flat_map(|d| plan.runtimes_of(d))
        .filter(|kind| !loaded.rules_out(*kind))
        .filter_map(|kind| match kind {
            ResourceKind::OpenVinoRuntime if !loaded.openvino => Some(catalog::OPENVINO_RUNTIME_ID),
            ResourceKind::OnnxRuntime(f) => Some(f.resource_id()),
            // Of no use before their flavor is there.
            ResourceKind::CudaLibs if has_cuda || loaded.ort_held => Some(catalog::CUDA_LIBS_ID),
            _ => None,
        })
        .find(|id| {
            let new = !started.installed.contains(*id) || landed.contains(id);
            new && plan.installed.contains(*id)
        })
}

/// Log line for a manager event.
pub fn describe_event(ev: &manager::Event) -> String {
    match ev {
        manager::Event::Installed { id, target, .. } => {
            format!("{id} installed in {}", target.display())
        }
        manager::Event::Failed {
            id,
            error,
            retry_at,
            ..
        } => {
            let unix = |t: &std::time::SystemTime| {
                t.duration_since(std::time::SystemTime::UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs())
            };
            match manager::retry_in(retry_at.as_ref().map(unix)) {
                Some(s) => format!("download of {id} failed: {error}; retrying in {s} s"),
                None => format!("download of {id} failed: {error}"),
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::backend::detect::{GpuAdapter, GpuVendor, HardwareInfo};
    use crate::config::ModelConfig;

    /// After a *Restart server* with an `onnxruntime_dir` that holds no library (or none named any
    /// more), the library this process loaded still serves: nothing is planned as missing.
    #[test]
    fn a_loaded_onnxruntime_is_not_missing_when_its_folder_left_the_config() {
        // Without this shell's `ORT_DYLIB_PATH`.
        if !crate::test_dirs::in_own_process(
            "resources::provision::tests::a_loaded_onnxruntime_is_not_missing_when_its_folder_left_the_config",
        ) {
            return;
        }
        let dir = crate::test_dirs::TempDir::new("provision-held");
        let model = dir.join("m.onnx");
        std::fs::write(&model, b"onnx").unwrap();
        for named in [Some(dir.join("mistyped")), None] {
            let config = Config {
                download_dir: Some(dir.to_path_buf()),
                onnxruntime_dir: named.clone(),
                auto_download: false,
                models: vec![ModelConfig {
                    path: model.clone(),
                    device: Some("ort:cpu".into()),
                    ..Default::default()
                }],
                ..Default::default()
            };
            let ort_needs = |loaded| {
                let plan = Provisioner::new().prepare(&config, loaded).resolution;
                let ids = plan.needs.iter().chain(&plan.optional);
                ids.filter(|n| n.resource.flavor().is_some()).count()
            };
            assert_eq!(ort_needs(Some(Flavor::Cpu)), 0, "{named:?}");
            if cfg!(feature = "onnxruntime") {
                assert_eq!(ort_needs(None), 1, "{named:?}: needed without one");
            }
        }
    }

    /// A folder as `openvino_dir` / `onnxruntime_dir` may name it when it is of no use.
    fn useless_folders(dir: &std::path::Path) -> [std::path::PathBuf; 4] {
        let (empty, other) = (dir.join("empty"), dir.join("other"));
        for d in [&empty, &other] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(other.join("readme.txt"), b"x").unwrap();
        // The last one is relative: looked for beside the program.
        [dir.join("missing"), empty, other, "no-such-folder".into()]
    }

    /// A model on `device`, its data root in `dir`; nothing is downloaded.
    fn config_on(device: &str, dir: &std::path::Path) -> Config {
        let model = dir.join("m.onnx");
        std::fs::write(&model, b"onnx").unwrap();
        Config {
            download_dir: Some(dir.to_path_buf()),
            auto_download: false,
            models: vec![ModelConfig {
                path: model,
                device: Some(device.into()),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    /// A complete install of `res` at `version` in the data root `root`, with its library.
    fn install(root: &std::path::Path, res: &Resource, version: &str) {
        let dir = root.join(res.dest);
        if let Some(f) = res.flavor() {
            crate::test_dirs::put_onnxruntime(&dir);
            std::fs::write(dir.join(crate::backend::libs::ORT_FLAVOR_FILE), f.as_str()).unwrap();
        } else {
            crate::test_dirs::put_openvino(&dir);
        }
        put_manifest(&dir, res, version, &[]);
    }

    fn put_manifest(dir: &std::path::Path, res: &Resource, version: &str, files: &[&str]) {
        std::fs::create_dir_all(dir).unwrap();
        let m = manager::Manifest {
            id: res.id.into(),
            version: version.into(),
            sha256: Vec::new(),
            files: files.iter().map(|f| f.to_string()).collect(),
        };
        let text = serde_json::to_vec(&m).unwrap();
        std::fs::write(dir.join(manager::MANIFEST_FILE), text).unwrap();
    }

    /// The runtime of `config`'s model that its plan downloads.
    fn planned(config: &Config) -> &'static Resource {
        let plan = Provisioner::new().prepare(config, None).resolution;
        let device = plan.models[0].device.unwrap();
        let of_it = |n: &&Need| match device.runtime {
            Runtime::OpenVino => n.resource.kind == ResourceKind::OpenVinoRuntime,
            Runtime::Ort => n.resource.flavor().is_some(),
        };
        plan.needs.iter().find(of_it).unwrap().resource
    }

    /// The plan of `config` downloads `res`, or offers it (a large update).
    fn needs(config: &Config, res: &Resource) -> bool {
        let plan = Provisioner::new().prepare(config, None).resolution;
        let mut all = plan.needs.iter().chain(&plan.optional);
        all.any(|n| n.id() == res.id)
    }

    /// A named folder without the library counts as not named: the runtime is planned, then the
    /// downloaded one is used, and a warning says so.
    #[test]
    fn a_named_folder_without_its_library_is_as_if_not_named() {
        if !crate::test_dirs::in_own_process(
            "resources::provision::tests::a_named_folder_without_its_library_is_as_if_not_named",
        ) {
            return;
        }
        for device in ["openvino:cpu", "ort:cpu"] {
            let openvino = device.starts_with("openvino");
            if !openvino && !cfg!(feature = "onnxruntime") {
                continue;
            }
            // Where the system has an OpenVINO, the warning names that one instead.
            if openvino && openvino_sys::library::find().is_some() {
                continue;
            }
            for i in 0..4 {
                let dir = crate::test_dirs::TempDir::new("provision-useless");
                let folder = useless_folders(&dir)[i].clone();
                let mut config = config_on(device, &dir);
                let key = if openvino {
                    config.openvino_dir = Some(folder.clone());
                    "openvino_dir"
                } else {
                    config.onnxruntime_dir = Some(folder.clone());
                    "onnxruntime_dir"
                };
                let warned = || {
                    let w = Provisioner::new().prepare(&config, None).folder_warnings;
                    assert_eq!(w, folder_warnings(&config));
                    assert_eq!(w.len(), 1, "{w:?}");
                    w.into_iter().next().unwrap()
                };
                let named = crate::resolve_path(&folder).display().to_string();
                let res = planned(&config);
                let root = dir.join(if openvino { "openvino" } else { "onnxruntime" });
                let w = warned();
                assert!(w.contains(key) && w.contains(&named), "{w}");
                assert!(w.contains("in the config file"), "{w}");
                assert_eq!(w.contains("It must name the"), !openvino, "{w}");
                assert!(w.contains("No other"), "nothing is downloaded: {w}");
                let auto = Config {
                    auto_download: true,
                    ..config.clone()
                };
                let w = folder_warnings(&auto).remove(0);
                let title = if openvino { "OpenVINO" } else { "ONNX Runtime" };
                let into = format!("downloads {title} into {}", root.display());
                assert!(w.contains(&into), "{w}");

                install(&dir, res, res.version);
                assert!(!needs(&config, res), "{}", folder.display());
                let used = if openvino {
                    config.openvino_dir_effective().unwrap()
                } else {
                    let library = config.ort_options().lookup().library.unwrap();
                    library.parent().unwrap().to_path_buf()
                };
                assert_eq!(used, dir.join(res.dest));
                let w = warned();
                assert!(
                    w.contains(&format!("{} is used instead", used.display())),
                    "{w}"
                );

                // Ours, so it is updated.
                install(&dir, res, "0.1");
                assert!(needs(&config, res), "{device}: {}", folder.display());
            }
        }
    }

    /// The folder with the system's libraries holds the file itself, but it is no install folder.
    #[test]
    fn a_folder_with_only_the_library_is_not_said_to_lack_it() {
        if !crate::test_dirs::in_own_process(
            "resources::provision::tests::a_folder_with_only_the_library_is_not_said_to_lack_it",
        ) {
            return;
        }
        let dir = crate::test_dirs::TempDir::new("provision-library-only");
        let file = crate::backend::libs::openvino_c_file_name();
        let mut config = config_on("openvino:cpu", &dir);
        for named in [dir.join("lib"), dir.join("openvino")] {
            std::fs::create_dir_all(&named).unwrap();
            std::fs::write(named.join(&file), b"").unwrap();
            config.openvino_dir = Some(named.clone());
            for auto_download in [false, true] {
                config.auto_download = auto_download;
                let w = folder_warnings(&config).remove(0);
                let what = format!(
                    "openvino_dir names {}, but that is not an OpenVINO install folder, which \
                     contains the folder runtime with {file} below it. ",
                    named.display()
                );
                assert!(w.starts_with(&what), "{w}");
                assert!(!w.contains("is not there"), "{w}");
            }
        }
    }

    /// The folder the download goes into anyway needs no correction.
    #[test]
    fn a_named_download_folder_is_only_waited_for() {
        if !crate::test_dirs::in_own_process(
            "resources::provision::tests::a_named_download_folder_is_only_waited_for",
        ) {
            return;
        }
        let dir = crate::test_dirs::TempDir::new("provision-same");
        let mut config = config_on("openvino:cpu", &dir);
        config.openvino_dir = Some(dir.join("openvino"));
        config.onnxruntime_dir = Some(dir.join("onnxruntime"));
        for (auto_download, says) in [
            (true, " into that folder when a model needs it."),
            (false, ", download it (Config > Resources)"),
        ] {
            config.auto_download = auto_download;
            let w = folder_warnings(&config);
            assert_eq!(w.len(), if cfg!(feature = "onnxruntime") { 2 } else { 1 });
            for w in &w {
                // Where the system has an OpenVINO, that one is used.
                if w.starts_with("openvino_dir") && openvino_sys::library::find().is_some() {
                    continue;
                }
                assert!(w.contains(says), "{w}");
                assert!(!w.contains("remove") && !w.contains("orrect"), "{w}");
            }
        }
        crate::test_dirs::put_openvino(&dir.join("openvino"));
        crate::test_dirs::put_onnxruntime(&dir.join("onnxruntime/cpu"));
        assert_eq!(folder_warnings(&config), Vec::<String>::new());
    }

    /// What this process holds goes on, whatever is found now; and who chose the other one is named.
    #[test]
    fn the_folder_warning_names_what_is_used() {
        let text = |held: Option<&str>, other: Option<&str>, by_env| {
            folder_warning(&UselessFolder {
                key: "onnxruntime_dir",
                title: "ONNX Runtime",
                wrong: "ONNX Runtime (libonnxruntime.so) is not there".into(),
                expected: "It must name the folder. ",
                named: "/named".into(),
                held: held.map(Into::into),
                other: other.map(Into::into),
                by_env,
                decided: None,
                target: "/data/onnxruntime".into(),
                auto_download: true,
            })
        };
        let restart = "/old/lib.so stays in use until the service or the program is restarted.";
        for other in [None, Some("/new")] {
            let w = text(Some("/old/lib.so"), other, false);
            assert!(w.contains(restart) && !w.contains("/new"), "{w}");
        }
        let w = text(Some("/new/lib.so"), Some("/new"), false);
        assert!(w.contains(". /new is used instead. "), "{w}");
        let w = text(None, Some("/new"), true);
        assert!(w.contains("because ORT_DYLIB_PATH names it"), "{w}");
        assert!(w.contains("(or the option --onnxruntime-dir)"), "{w}");
    }

    /// An OpenVINO of the system never counts as installed, with a useless `openvino_dir` as without the
    /// key: it may not load, so ours stays planned and can be downloaded. The warning names what is
    /// used until then.
    #[test]
    fn a_system_openvino_never_counts_as_installed() {
        const VAR: &str = "INTEL_OPENVINO_DIR";
        let system = crate::test_dirs::TempDir::new("provision-system");
        crate::test_dirs::put_openvino(&system);
        if !crate::test_dirs::in_own_process_with(
            "resources::provision::tests::a_system_openvino_never_counts_as_installed",
            &[(VAR, &system)],
        ) {
            return;
        }
        let system = std::env::var(VAR).unwrap();
        let dir = crate::test_dirs::TempDir::new("provision-no-own");
        let mut config = config_on("openvino:cpu", &dir);
        let res = planned(&config);
        for folder in useless_folders(&dir) {
            config.openvino_dir = Some(folder);
            for auto_download in [false, true] {
                config.auto_download = auto_download;
                // Only the plan: a `Provisioner` would start the download.
                let found = resolve::detect_installed(&config, &dir, None);
                let plan = resolve::needed(&config, crate::backend::detect::hardware(), &found);
                assert!(plan.needs.iter().any(|n| n.id() == res.id), "{plan:?}");
                let w = folder_warnings(&config).remove(0);
                assert!(w.contains(&system) && w.contains("is used instead"), "{w}");
            }
        }
        config.auto_download = false;
        install(&dir, res, "0.1");
        assert!(needs(&config, res), "ours, so it is updated");
        let w = folder_warnings(&config).remove(0);
        assert!(!w.contains(&system), "{w}");
    }

    /// `OPENVINO_INSTALL_DIR` wins over the key: a download would not be used, and correcting the key
    /// alone changes nothing.
    #[test]
    fn a_variable_that_wins_over_the_key_is_named() {
        const VAR: &str = "OPENVINO_INSTALL_DIR";
        let outside = crate::test_dirs::TempDir::new("provision-variable");
        if !crate::test_dirs::in_own_process_with(
            "resources::provision::tests::a_variable_that_wins_over_the_key_is_named",
            &[(VAR, &outside)],
        ) {
            return;
        }
        let outside = std::path::PathBuf::from(std::env::var_os(VAR).unwrap());
        let dir = crate::test_dirs::TempDir::new("provision-loses");
        let mut config = config_on("openvino:cpu", &dir);
        config.auto_download = true;
        for named in [dir.join("gone"), dir.join("openvino")] {
            config.openvino_dir = Some(named);
            for holds in [false, true] {
                if holds {
                    crate::test_dirs::put_openvino(&outside);
                }
                let w = folder_warnings(&config).remove(0);
                let set = format!("{VAR} is set to {}", outside.display());
                assert!(w.contains(&set) && w.contains("unset the variable"), "{w}");
                assert!(!w.contains("download"), "{w}");
            }
            std::fs::remove_dir_all(outside.join("runtime")).unwrap();
        }
    }

    /// The system's OpenVINO that this process loaded stays in use when ours is installed later.
    #[test]
    fn a_loaded_system_openvino_is_named_as_in_use() {
        let system = crate::test_dirs::TempDir::new("provision-system-held");
        crate::test_dirs::put_openvino(&system);
        if !crate::test_dirs::in_own_process_with(
            "resources::provision::tests::a_loaded_system_openvino_is_named_as_in_use",
            &[("INTEL_OPENVINO_DIR", &system)],
        ) {
            return;
        }
        let dir = crate::test_dirs::TempDir::new("provision-ours");
        crate::test_dirs::hold_a_library();
        crate::backend::libs::note_loaded();
        let system = openvino_sys::library::find().unwrap();
        let mut config = config_on("openvino:cpu", &dir);
        config.openvino_dir = Some(dir.join("gone"));
        crate::test_dirs::put_openvino(&dir.join("openvino"));
        let w = folder_warnings(&config).remove(0);
        let held = format!("{} stays in use", system.display());
        assert!(w.contains(&held), "{w}");
    }

    /// A user's own runtime is used as it is, whatever was downloaded: nothing is planned, nothing is
    /// put into its folder and nothing is warned about.
    #[test]
    fn a_users_own_runtime_is_never_replaced() {
        if !crate::test_dirs::in_own_process(
            "resources::provision::tests::a_users_own_runtime_is_never_replaced",
        ) {
            return;
        }
        for device in ["openvino:cpu", "ort:cpu"] {
            let openvino = device.starts_with("openvino");
            if !openvino && !cfg!(feature = "onnxruntime") {
                continue;
            }
            let dir = crate::test_dirs::TempDir::new("provision-own");
            let mut config = config_on(device, &dir);
            let res = planned(&config);
            let ours = dir.join(res.dest);
            install(&dir, res, "0.1");
            let staged = manager::pending_dir(&ours).unwrap();
            put_manifest(&staged, res, res.version, &[]);
            let own = dir.join("own");
            if openvino {
                crate::test_dirs::put_openvino(&own);
                config.openvino_dir = Some(own.clone());
                assert_eq!(config.openvino_dir_effective(), Some(own.clone()));
            } else {
                crate::test_dirs::put_onnxruntime(&own);
                config.onnxruntime_dir = Some(own.clone());
            }
            assert!(!needs(&config, res), "{device}");
            assert_eq!(folder_warnings(&config), Vec::<String>::new());
            assert!(!own.join(manager::MANIFEST_FILE).exists());
            assert!(!staged.exists(), "it goes to the downloaded copy");
        }
    }

    /// Only a library that is really in the named folder keeps the plan on its flavor.
    #[test]
    fn the_best_onnxruntime_is_planned_when_the_named_folder_has_none() {
        if !crate::test_dirs::in_own_process(
            "resources::provision::tests::the_best_onnxruntime_is_planned_when_the_named_folder_has_none",
        ) {
            return;
        }
        let nvidia = GpuAdapter {
            vendor: GpuVendor::Nvidia,
            name: "NVIDIA GeForce RTX 3060".into(),
            vram_mb: 12288,
            index: 0,
            discrete: true,
            cuda: None,
        };
        let machines = [
            ("linux", "ort:cuda:0", Flavor::Cuda),
            ("windows", "ort:directml:0", Flavor::DirectMl),
        ];
        for (os, device, best) in machines {
            let hw = HardwareInfo::new(os, "x86_64", vec![nvidia.clone()]);
            let dir = crate::test_dirs::TempDir::new("provision-flavor");
            let mut config = config_on(device, &dir);
            config.allow_large_downloads = true;
            let plan = |config: &Config| {
                let mut found = resolve::detect_installed(config, &dir, None);
                found.ort_in_build = true;
                resolve::needed(config, &hw, &found)
            };
            for folder in useless_folders(&dir) {
                config.onnxruntime_dir = Some(folder);
                let r = plan(&config);
                assert!(!r.ort_pinned);
                assert!(
                    r.needs.iter().any(|n| n.id() == best.resource_id()),
                    "{r:?}"
                );
            }
            let own = dir.join("own");
            crate::test_dirs::put_onnxruntime(&own);
            config.onnxruntime_dir = Some(own);
            let r = plan(&config);
            assert!(r.ort_pinned);
            assert!(
                r.needs.iter().all(|n| n.resource.flavor().is_none()),
                "{r:?}"
            );
        }
    }

    /// A repair that waits beside what is left of the install goes in at the next start. Not while
    /// the runtime is in use.
    #[test]
    fn a_staged_repair_is_put_in_place_at_the_next_start() {
        if !crate::test_dirs::in_own_process(
            "resources::provision::tests::a_staged_repair_is_put_in_place_at_the_next_start",
        ) {
            return;
        }
        for (device, in_use) in [
            ("openvino:cpu", false),
            ("ort:cpu", false),
            ("ort:cpu", true),
        ] {
            if device.starts_with("ort") && !cfg!(feature = "onnxruntime") {
                continue;
            }
            let dir = crate::test_dirs::TempDir::new("provision-repair");
            let config = config_on(device, &dir);
            let res = planned(&config);
            let target = dir.join(res.dest);
            put_manifest(&target, res, res.version, &[]);
            if in_use {
                manager::before_load(&target);
            }
            put_manifest(&target, res, res.version, &["lib"]);
            let staged = manager::pending_dir(&target).unwrap();
            put_manifest(&staged, res, res.version, &["lib"]);
            std::fs::write(staged.join("lib"), b"new").unwrap();
            assert_eq!(needs(&config, res), in_use, "{device}");
            assert_eq!(target.join("lib").is_file(), !in_use);
            assert_eq!(staged.exists(), in_use);
        }
    }

    /// The same for every runtime there is here, the CUDA libraries too, also when no model needs it
    /// and when what it replaces is whole but older.
    #[test]
    fn what_waits_beside_any_runtime_goes_in_at_the_next_start() {
        for damaged in [true, false] {
            let dir = crate::test_dirs::TempDir::new("provision-waits");
            let config = config_on("openvino:cpu", &dir);
            let here = catalog::Platform::current();
            let all: Vec<&Resource> = catalog::for_platform(here.os, here.arch)
                .filter(|r| r.kind.is_runtime())
                .collect();
            for res in &all {
                let target = dir.join(res.dest);
                if damaged {
                    put_manifest(&target, res, res.version, &["lib"]);
                } else {
                    put_manifest(&target, res, "0.1", &[]);
                }
                let staged = manager::pending_dir(&target).unwrap();
                put_manifest(&staged, res, res.version, &["lib"]);
                std::fs::write(staged.join("lib"), b"new").unwrap();
            }
            Provisioner::new().prepare(&config, None);
            for res in all {
                let there = dir.join(res.dest).join("lib").is_file();
                assert!(there, "{} (damaged: {damaged})", res.id);
            }
        }
    }

    /// Generations that start and end while nothing is downloaded leave no listener behind.
    #[test]
    fn a_dropped_subscription_leaves_the_list() {
        let p = Provisioner::new();
        let kept = p.subscribe();
        for _ in 0..10 {
            drop(p.subscribe());
        }
        assert_eq!(p.subscribers().len(), 1);
        let ev = manager::Event::Installed {
            key: "k".into(),
            id: catalog::OPENVINO_RUNTIME_ID,
            target: "t".into(),
        };
        p.subscribers().emit(&ev);
        assert_eq!(kept.try_recv(), Ok(ev));
        drop(kept);
        assert_eq!(p.subscribers().len(), 0);
    }

    /// OpenVINO is not loaded, and `ort` is held (`Some(None)`: a library that does not work).
    fn holding(ort: Option<Option<Flavor>>) -> Loaded {
        Loaded {
            openvino: false,
            ort: ort.flatten(),
            ort_held: ort.is_some(),
            cuda_libs: false,
        }
    }

    /// The plan of `m` on `device` on a Linux machine with an NVIDIA GPU where `ids` are installed.
    fn plan_on(device: &str, ids: &[&str], loaded_ort: Option<Flavor>) -> Provision {
        plan_with(device, ids, loaded_ort, true)
    }

    /// [`plan_on`] with `allow_large_downloads` at `large`.
    pub(crate) fn plan_with(
        device: &str,
        ids: &[&str],
        loaded_ort: Option<Flavor>,
        large: bool,
    ) -> Provision {
        let gpu = GpuAdapter {
            vendor: GpuVendor::Nvidia,
            name: "NVIDIA GeForce RTX 3060".into(),
            vram_mb: 12288,
            index: 0,
            discrete: true,
            cuda: None,
        };
        let hw = HardwareInfo::new("linux", "x86_64", vec![gpu]);
        let config = Config {
            allow_large_downloads: large,
            models: vec![ModelConfig {
                name: Some("M".into()),
                path: "m.onnx".into(),
                device: Some(device.into()),
                ..Default::default()
            }],
            ..Default::default()
        };
        let installed = resolve::Installed {
            active_ort: loaded_ort,
            ort_in_build: true,
            ..Default::default()
        }
        .with_resources(ids)
        .with_files(&["m.onnx"]);
        Provision {
            resolution: resolve::needed(&config, &hw, &installed),
            installed: installed.resources,
            ..Provision::none(&config)
        }
    }

    /// [`runtime_to_load`] where no download ended since the start.
    fn ask_for(started: &Provision, plan: &Provision, loaded: Loaded) -> Option<&'static str> {
        runtime_to_load(started, plan, &BTreeSet::new(), loaded)
    }

    #[test]
    fn a_config_change_asks_for_a_runtime_installed_since_the_start() {
        const OV: &str = catalog::OPENVINO_RUNTIME_ID;
        const LIBS: &str = catalog::CUDA_LIBS_ID;
        let (cpu, cuda) = (Flavor::Cpu.resource_id(), Flavor::Cuda.resource_id());
        type Case<'a> = (
            &'a str,
            &'a [&'a str],
            &'a [&'a str],
            Option<Flavor>,
            Option<&'a str>,
        );
        // The device, what was installed at the start and what is now, the loaded flavor.
        let cases: &[Case] = &[
            ("openvino:cpu", &[cpu], &[cpu, OV], None, Some(OV)),
            ("openvino:cpu", &[cpu, OV], &[cpu, OV], None, None),
            (
                "openvino:cpu",
                &[cpu],
                &[cpu, OV],
                Some(Flavor::Cpu),
                Some(OV),
            ),
            // Not there yet: its download ends with an event.
            ("openvino:cpu", &[cpu], &[cpu], None, None),
            // Installed since, but the model does not run on it.
            ("openvino:cpu", &[OV], &[OV, cpu], None, None),
            ("ort:cpu", &[OV], &[OV, cpu], None, Some(cpu)),
            ("ort:cpu", &[OV, cpu], &[OV, cpu, LIBS], None, None),
            ("ort:cuda:0", &[OV], &[OV, cuda, LIBS], None, Some(cuda)),
            // The libraries do nothing before their flavor is there.
            ("ort:cuda:0", &[OV], &[OV, LIBS], None, None),
            (
                "ort:cuda:0",
                &[OV, cuda],
                &[OV, cuda, LIBS],
                None,
                Some(LIBS),
            ),
            (
                "ort:cuda:0",
                &[OV, cuda],
                &[OV, cuda, LIBS],
                Some(Flavor::Cuda),
                Some(LIBS),
            ),
            (
                "ort:cuda:0",
                &[OV, cuda, LIBS],
                &[OV, cuda, LIBS],
                None,
                None,
            ),
            // Another flavor is held: only a process restart loads this one, or uses its libraries.
            (
                "ort:cuda:0",
                &[OV, cpu],
                &[OV, cpu, cuda, LIBS],
                Some(Flavor::Cpu),
                None,
            ),
        ];
        for (device, before, now, loaded, want) in cases {
            let started = plan_on("openvino:cpu", before, None);
            let plan = plan_on(device, now, *loaded);
            let planned = plan.resolution.models[0].device.unwrap();
            assert_eq!(planned.to_string(), *device);
            let what = format!("{device}: {before:?} -> {now:?}, {loaded:?} loaded");
            let held = holding(loaded.map(Some));
            assert_eq!(ask_for(&started, &plan, held), *want, "{what}");
            // Loaded from the folder the config named when the process first used it.
            let all = Loaded {
                openvino: true,
                ..held
            };
            let want = want.filter(|id| *id != OV);
            assert_eq!(ask_for(&started, &plan, all), want, "{what}");
        }
        // Held, but it failed to initialise: no flavor counts as loaded, and no other loads.
        let started = plan_on("openvino:cpu", &[OV], None);
        let plan = plan_on("ort:cuda:0", &[OV, cuda, LIBS], None);
        assert_eq!(ask_for(&started, &plan, holding(Some(None))), None);
    }

    /// It was there at the start and was downloaded again since. Not one that this process has loaded
    /// or can no longer load.
    #[test]
    fn a_config_change_asks_for_a_runtime_repaired_since_the_start() {
        const OV: &str = catalog::OPENVINO_RUNTIME_ID;
        const LIBS: &str = catalog::CUDA_LIBS_ID;
        let cuda = Flavor::Cuda.resource_id();
        let all = [OV, cuda, LIBS];
        let started = plan_on("openvino:cpu", &all, None);
        let holds_cuda = holding(Some(Some(Flavor::Cuda)));
        let openvino = Loaded {
            openvino: true,
            ..Default::default()
        };
        let tried = Loaded {
            cuda_libs: true,
            ..holds_cuda
        };
        for (device, id, loaded, want) in [
            ("openvino:cpu", OV, Loaded::default(), Some(OV)),
            ("openvino:cpu", OV, openvino, None),
            ("openvino:cpu", cuda, Loaded::default(), None),
            ("ort:cuda:0", cuda, Loaded::default(), Some(cuda)),
            ("ort:cuda:0", cuda, holds_cuda, None),
            ("ort:cuda:0", LIBS, holds_cuda, Some(LIBS)),
            ("ort:cuda:0", LIBS, tried, None),
        ] {
            let plan = plan_on(device, &all, loaded.ort);
            let ask = runtime_to_load(&started, &plan, &[id].into(), loaded);
            assert_eq!(ask, want, "{id} for {device}, {loaded:?}");
        }
    }

    /// With `allow_large_downloads` off, a config change asks for what is there as the end of a
    /// download does: only once the flavor and its libraries both are.
    #[test]
    fn a_config_change_asks_for_large_runtimes_fetched_by_hand_together() {
        const OV: &str = catalog::OPENVINO_RUNTIME_ID;
        const LIBS: &str = catalog::CUDA_LIBS_ID;
        let cuda = Flavor::Cuda.resource_id();
        let started = plan_with("openvino:cpu", &[OV], None, false);
        let cases: [(&[&str], _, _); 4] = [
            (&[OV, cuda], None, None),
            (&[OV, LIBS], None, None),
            (&[OV, cuda, LIBS], None, Some(cuda)),
            (&[OV, cuda, LIBS], Some(Flavor::Cpu), None),
        ];
        for (now, held, want) in cases {
            let plan = plan_with("ort:cuda:0", now, held, false);
            let ask = ask_for(&started, &plan, holding(held.map(Some)));
            assert_eq!(ask, want, "{now:?}, {held:?} held");
        }
    }

    /// Without `allow_large_downloads` the CUDA downloads are only on offer, and the model is ready
    /// on another device: fetched by hand, they are loaded once both are there.
    #[test]
    fn large_runtimes_fetched_by_hand_are_loaded_together() {
        const OV: &str = catalog::OPENVINO_RUNTIME_ID;
        const LIBS: &str = catalog::CUDA_LIBS_ID;
        let cuda = Flavor::Cuda.resource_id();
        let plan = plan_with("ort:cuda:0", &[OV], None, false);
        let ids = |needs: &[Need]| needs.iter().map(Need::id).collect::<Vec<_>>();
        assert_eq!(ids(&plan.resolution.optional), [cuda, LIBS]);
        let resource = |plan: &Provision, id| {
            let mut listed = plan.resolution.optional.iter();
            listed.find(|n| n.id() == id).unwrap().resource
        };
        let restarts = |plan: &Provision, id, now: &[&str], ort| {
            plan.restart_for(resource(plan, id), &[], holding(ort), |id| {
                now.contains(&id)
            })
            .is_ok()
        };
        for (first, second) in [(cuda, LIBS), (LIBS, cuda)] {
            assert!(!restarts(&plan, first, &[OV, first], None));
            assert!(restarts(&plan, second, &[OV, cuda, LIBS], None));
            // Another flavor is held, or a library that did not work.
            for ort in [Some(Flavor::Cpu), None] {
                assert!(!restarts(&plan, second, &[OV, cuda, LIBS], Some(ort)));
            }
        }

        // The flavor was there before; this process may have loaded it for the CPU.
        let plan = plan_with("ort:cuda:0", &[OV, cuda], None, false);
        assert_eq!(ids(&plan.resolution.optional), [LIBS]);
        for ort in [None, Some(Some(Flavor::Cuda))] {
            assert!(restarts(&plan, LIBS, &[OV, cuda, LIBS], ort));
        }

        // An update keeps for the next process, also one the device cannot do without.
        let mut plan = plan_with("ort:cuda:0", &[OV], None, false);
        plan.resolution.optional[0].update_from = Some("1.0".into());
        assert!(!restarts(&plan, cuda, &[OV, cuda, LIBS], None));
        assert!(restarts(&plan, LIBS, &[OV, cuda, LIBS], None));
        plan.resolution.optional[0].unusable = Some("no kernels".into());
        assert!(!restarts(&plan, cuda, &[OV, cuda, LIBS], None));
        assert!(!restarts(&plan, LIBS, &[OV, cuda, LIBS], None));
    }

    /// A second flavor lands, or the libraries only that one uses, while the first one is held.
    /// The plan of the first generation knows of none.
    #[test]
    fn a_second_flavor_needs_no_new_generation() {
        let plan = plan_on("ort:cuda:0", &[Flavor::Cpu.resource_id()], None);
        for id in [Flavor::Cuda.resource_id(), catalog::CUDA_LIBS_ID] {
            let need = plan.resolution.needs.iter().find(|n| n.id() == id);
            let ask = |ort| {
                let res = need.unwrap().resource;
                plan.restart_for(res, &["m".into()], holding(ort), |_| true)
            };
            for ort in [Some(Flavor::Cpu), None] {
                let why = ask(Some(ort)).unwrap_err();
                assert!(why.contains("restart the service"), "{id}: {why}");
            }
            assert_eq!(ask(None), Ok(()), "{id}");
            // The libraries go with the flavor that is held; a new copy of that one does not.
            let cuda = ask(Some(Some(Flavor::Cuda)));
            assert_eq!(cuda.is_ok(), id == catalog::CUDA_LIBS_ID, "{id}");
        }
    }

    /// All was installed when the plan was made, so it lists nothing; then one is downloaded again.
    /// The model may be ready on another device, as one on `auto` is.
    #[test]
    fn a_runtime_no_plan_lists_is_loaded_for_a_model_planned_on_it() {
        const OV: &str = catalog::OPENVINO_RUNTIME_ID;
        const LIBS: &str = catalog::CUDA_LIBS_ID;
        let cuda = Flavor::Cuda.resource_id();
        let all = [OV, cuda, Flavor::Cpu.resource_id(), LIBS];
        for (device, waits_for) in [("openvino:cpu", vec![OV]), ("ort:cuda:0", vec![cuda, LIBS])] {
            let plan = plan_on(device, &all, None);
            let r = &plan.resolution;
            assert!(r.needs.is_empty() && r.optional.is_empty());
            for id in all {
                let res = catalog::find(id, "linux", "x86_64").unwrap();
                let ask = |not_ready: &[String], loaded| {
                    plan.restart_for(res, not_ready, loaded, |_| true).is_ok()
                };
                let none = Loaded::default();
                let waits = waits_for.contains(&id);
                assert_eq!(ask(&["m".into()], none), waits, "{id} for {device}");
                assert_eq!(ask(&[], none), waits, "{id} for {device}, ready");
                for held in [Flavor::Cpu, Flavor::Cuda] {
                    let loaded = Loaded {
                        openvino: true,
                        cuda_libs: held == Flavor::Cuda,
                        ..holding(Some(Some(held)))
                    };
                    assert!(!ask(&["m".into()], loaded), "{id}: loaded, or held off");
                }
            }
        }
        // The libraries do nothing before their flavor, which is only on offer, is there.
        let plan = plan_with("ort:cuda:0", &[OV, LIBS], None, false);
        let libs = catalog::find(LIBS, "linux", "x86_64").unwrap();
        let ask = plan.restart_for(libs, &[], Loaded::default(), |id| id != cuda);
        assert!(ask.is_err(), "{ask:?}");
        // On `auto`, ready on ONNX Runtime CPU.
        let plan = plan_with("auto", &[OV, Flavor::Cpu.resource_id()], None, false);
        let res = catalog::find(OV, "linux", "x86_64").unwrap();
        let on_ort = holding(Some(Some(Flavor::Cpu)));
        assert_eq!(plan.restart_for(res, &[], on_ort, |_| true), Ok(()));
    }
}
