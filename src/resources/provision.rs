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
//!   ([`Provision::restart_for`]). While it downloads, a model whose file is present and which
//!   has some runnable option *now* (e.g. OpenVINO CPU while ONNX Runtime CUDA downloads) loads
//!   on that in the meantime; otherwise it waits.
//! - A second ONNX Runtime flavor while one is already loaded in this process cannot be used
//!   before the process restarts; it is downloaded and marked active for the next start.
//! - **Updates** (an installed runtime or model file from an older pin, [`Need::update_from`]):
//!   queued like any need but blocking no model, which keeps running on the installed version; a
//!   loaded runtime's update is used after the process restarts (`manager::in_use`). Before
//!   planning, a staged update of a runtime this generation loads is swapped in and a runtime
//!   that a crash left missing mid-swap is put back; a staged update of a runtime nothing loads
//!   stays as it is (the Resources card shows it with its size; Remove deletes it).
//! - **`auto_download: false`**: nothing is downloaded; blocked models are `Failed` with
//!   [`Resolution::manual_message`] (the missing resources and the command to run).
//! - Downloads are queued model files first, then CPU-fallback runtimes (small, so something can
//!   run early), then the rest.

use super::catalog::{Flavor, Resource, ResourceKind};
use super::manager::{self, Manager, ManagerOptions, State};
use super::resolve::{self, Need, Resolution};
use crate::config::Config;
use crate::sync::LockExt;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

/// How long the service waits for another process's download lock before retrying later.
pub const SERVICE_LOCK_WAIT: Duration = Duration::from_secs(5);

/// Test hooks.
#[derive(Clone, Default)]
pub struct ProvisionOptions {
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

impl std::fmt::Debug for ProvisionOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProvisionOptions")
            .field("extra_models", &self.extra_models)
            .field("export_hooks", &self.export_hooks.is_some())
            .finish_non_exhaustive()
    }
}

/// Owns the download manager (and the YOLO26 exporter) across registry generations.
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
        // middle of an update's swap is put back (RA resources-10), and the staged update of a
        // runtime this generation loads is swapped in, as loading it would (RA resources-11).
        for target in manager::runtime_targets(&root) {
            manager::recover_missing(&root, &target);
        }
        for dir in runtimes_to_load(config, &root, loaded_ort, hw) {
            manager::apply_pending(&dir);
        }
        let mut installed = resolve::detect_installed(config, &root, None);
        installed.extra_models = self.opts.extra_models.clone();
        if loaded_ort.is_some() {
            installed.active_ort = loaded_ort;
        }
        let resolution = resolve::needed(config, hw, &installed);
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
                    super::catalog::format_size(n.size()),
                    old
                ),
                (Some(old), Some(why)) => info!(
                    "{} could use {} {} ({}) on its planned device; the installed {old} cannot \
                     run there: {why}; set allow_large_downloads to download what that device \
                     needs",
                    n.blocking_models.join(", "),
                    n.id(),
                    n.resource.version,
                    super::catalog::format_size(n.size())
                ),
                _ => info!(
                    "{} could use {} ({}); set allow_large_downloads to download it",
                    n.blocking_models.join(", "),
                    n.id(),
                    super::catalog::format_size(n.size())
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
            loaded_ort,
            in_flight,
        }
    }
}

/// The install folders of the runtimes a generation of `config` loads (see `backend::Runtimes`):
/// OpenVINO from the download root unless `openvino_dir` names another one; the ONNX Runtime the
/// loader finds, unless an earlier generation of this process loaded one already; the CUDA
/// libraries with the CUDA flavor on an NVIDIA machine. A staged update of a runtime outside this
/// list is left for the start that loads it ([`manager::apply_pending`] only swaps our installs).
fn runtimes_to_load(
    config: &Config,
    root: &std::path::Path,
    loaded_ort: Option<Flavor>,
    hw: &crate::backend::detect::HardwareInfo,
) -> Vec<std::path::PathBuf> {
    use crate::backend::libs;
    let mut dirs = Vec::new();
    if config.openvino_dir.is_none() {
        dirs.push(root.join(libs::BUNDLED_DIR_NAME));
    }
    if cfg!(feature = "onnxruntime") && loaded_ort.is_none() {
        let env = std::env::var_os(libs::ENV_ORT_DYLIB_PATH)
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from);
        let lookup = libs::find_onnxruntime_from(
            config.onnxruntime_dir.as_deref(),
            env.as_deref(),
            &root.join(libs::ORT_DIR_NAME),
        );
        if let Some(dir) = lookup.library.as_deref().and_then(std::path::Path::parent) {
            let cuda = libs::read_ort_flavor(dir).and_then(|f| Flavor::parse(&f))
                == Some(Flavor::Cuda)
                && hw.has_vendor(crate::backend::detect::GpuVendor::Nvidia);
            dirs.push(dir.to_path_buf());
            if cuda {
                dirs.push(root.join(super::catalog::CUDA_LIBS_DEST));
            }
        }
    }
    dirs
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
    /// ONNX Runtime flavor loaded by an earlier generation of this process.
    pub loaded_ort: Option<Flavor>,
    /// With `auto_download: false`: keys of downloads started by hand that models may wait for.
    in_flight: std::collections::HashSet<String>,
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
                WaitStatus::AwaitingRestart(format!("{title} installed; restarting to load it"))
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
            },
            manager: None,
            blocks: HashMap::new(),
            auto_download: config.auto_download,
            loaded_ort: None,
            in_flight: Default::default(),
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

    pub fn manager(&self) -> Option<&Arc<Manager>> {
        self.manager.as_ref()
    }

    /// Whether installing `resource` warrants a new generation: it is a runtime, this process
    /// can still load it (not a second ONNX Runtime flavor), and some model of this generation
    /// is not served on its planned device yet (`not_ready`: names of models that are not
    /// `Ready`, or loaded on an interim device).
    pub fn restart_for(&self, resource: &Resource, not_ready: &[String]) -> Result<(), String> {
        if resource.kind.is_model() {
            return Err("model files are loaded without a restart".into());
        }
        if resource.kind == ResourceKind::BenchImages {
            return Err("benchmark images need no restart".into());
        }
        if resource.kind == ResourceKind::Tool {
            return Err("tools are not loaded by the service".into());
        }
        if let (Some(f), Some(loaded)) = (resource.flavor(), self.loaded_ort)
            && f != loaded
        {
            return Err(format!(
                "ONNX Runtime '{loaded}' is already loaded in this process; '{f}' is used after \
                 the process restarts"
            ));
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

    /// Models of this generation that should load on what is runnable now while their runtime
    /// downloads (decided by the registry; recorded for [`Self::restart_for`]).
    pub fn is_blocked_on_runtime(&self, model: &str) -> bool {
        self.blocks(model).iter().any(Block::is_runtime)
    }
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
mod tests {
    use super::*;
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
}
