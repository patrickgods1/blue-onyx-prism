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
//! - **An install whose files are gone again** (an antivirus program) is downloaded again, until
//!   it was installed [`MAX_LOST_INSTALLS`] times in one folder in one run. Then its models load on what
//!   else runs them, or are `Failed`, until a person presses Download.
//! - **`auto_download: false`**: nothing is downloaded; blocked models are `Failed` with
//!   [`Resolution::manual_message`] (the missing resources and the command to run). Where another
//!   OpenVINO is loaded, one that lacks only ours runs all the same (`registry::plan`), and one that
//!   lacks its file too waits for a download of that file alone.
//! - Downloads are queued model files first, then CPU-fallback runtimes (small, so something can
//!   run early), then the rest.

use super::catalog::{self, Flavor, Resource, ResourceKind};
use super::manager::{self, Job, Manager, ManagerOptions, State, Subscribers, Subscription};
use super::resolve::{self, Need, Resolution};
use crate::backend::libs::{self, OrtSource};
use crate::backend::spec::{Device, Runtime, Target};
use crate::cli::shown::{self, ShownCommand};
use crate::config::Config;
use crate::sync::LockExt;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

/// How long the service waits for another process's download lock before retrying later.
pub const SERVICE_LOCK_WAIT: Duration = Duration::from_secs(5);

/// After this many installs of a resource into one folder in one run whose files were gone again, the
/// service no longer downloads it there by itself: each install of a runtime restarts the server.
pub const MAX_LOST_INSTALLS: u32 = 3;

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
    /// Replaces the model exporter's process runner and downloads (tests).
    pub export_hooks: Option<(
        Arc<dyn super::export::CommandRunner>,
        Arc<dyn super::export::Fetcher>,
    )>,
}

impl ProvisionOptions {
    /// For the service at the config file `config`.
    pub fn for_config(config: &Path) -> Self {
        Self {
            fetch: Some(shown::fetch_for(config)),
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

/// Owns the download manager (and the model exporter) across registry generations, and the list
/// of who hears of its downloads ([`Self::subscribe`]): the manager is made when something is
/// first downloaded, which can be long after a generation started. A generation with another data
/// root gets a new one ([`Self::start_generation`]).
///
/// The run's stop calls [`Self::stop_for_exit`] explicitly (RA restart-2): the exporter's and the
/// manager's own `Drop` would only run once the last `Arc` of this provisioner goes, which a
/// process-wide holder can delay past the process exit. After the stop both stay in their
/// slots, stopped: a late caller gets an exporter that refuses new exports and a manager whose
/// jobs fail at once, never a fresh thread that would outlive the stop.
#[derive(Debug)]
pub struct Provisioner {
    manager: ManagerSlot,
    exporter: std::sync::Mutex<Option<Arc<super::export::Exporter>>>,
    /// By resource id and [`Job::key`]: installs of this run whose files were gone again
    /// ([`Self::count_lost`]).
    lost: std::sync::Mutex<HashMap<(&'static str, String), u32>>,
    /// Who hears of finished downloads ([`Self::subscribe`]).
    subscribers: Subscribers,
    opts: ProvisionOptions,
    /// [`Self::stop_for_exit`] ran.
    stopped: std::sync::atomic::AtomicBool,
}

/// The download manager of now, shared with the exporter's downloads ([`DownloadsNow`]).
type ManagerSlot = Arc<std::sync::Mutex<Current>>;

#[derive(Debug, Default)]
struct Current {
    manager: Option<Arc<Manager>>,
    /// The data root it works in, or will: the generation's.
    root: Option<PathBuf>,
}

/// The exporter's downloads. It outlives a download manager, so each one asks for that of now.
struct DownloadsNow(ManagerSlot);

impl super::export::Fetcher for DownloadsNow {
    fn fetch(
        &self,
        res: &'static Resource,
        dir: &Path,
        progress: &mut dyn FnMut(u64, u64),
        cancel: &std::sync::atomic::AtomicBool,
    ) -> anyhow::Result<()> {
        let now = self.0.lock_recover().manager.clone();
        let manager = now.ok_or_else(|| anyhow::anyhow!("there is no download manager"))?;
        super::export::ManagerFetcher::new(manager).fetch(res, dir, progress, cancel)
    }
}

/// `res` was installed in `target`, but is not there any more and no copy waits for the next start.
fn is_gone(res: &Resource, target: &Path) -> bool {
    !manager::is_installed(res, target) && !manager::waits_for_next_start(res, target)
}

/// Why `job` is not downloaded any more, for the log and its models.
fn lost_message(job: &Job) -> String {
    format!(
        "{} was installed {MAX_LOST_INSTALLS} times and its files were gone again each time, so it is \
         not downloaded any more. The usual cause is an antivirus program: look at its log and \
         exclude the folder {}. Then press Download (Config > Resources) or, if the files are \
         back, restart the service or the program",
        job.resource.title,
        job.target.display()
    )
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
            manager: ManagerSlot::default(),
            exporter: std::sync::Mutex::new(None),
            lost: std::sync::Mutex::default(),
            subscribers: Subscribers::default(),
            opts,
            stopped: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// The model exporter, once an export was started.
    pub fn exporter(&self) -> Option<Arc<super::export::Exporter>> {
        self.exporter.lock_recover().clone()
    }

    /// The model exporter, started on first use (Config page Export buttons). Its downloads go
    /// through [`Self::manager_for`].
    pub fn exporter_for(&self, config: &Config) -> Arc<super::export::Exporter> {
        let mut slot = self.exporter.lock_recover();
        if self.opts.export_hooks.is_none() {
            // Also for an exporter that is there: the thread of the last one may be gone.
            self.manager_for(config);
        }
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
                Arc::new(DownloadsNow(self.manager.clone())),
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
        self.manager.lock_recover().manager.clone()
    }

    /// Extra downloadable models (test hook, see [`ProvisionOptions`]).
    pub fn extra_models(&self) -> &[&'static Resource] {
        &self.opts.extra_models
    }

    /// The download manager, started on first use (also used by the web UI's Download
    /// buttons), and again when its thread is gone. It works in the data root of the generation, also
    /// when the file names another one by now; in that of `config` before there is a generation.
    pub fn manager_for(&self, config: &Config) -> Arc<Manager> {
        let mut slot = self.manager.lock_recover();
        // A stopped run gets no new thread.
        if let Some(m) = &slot.manager
            && (self.is_stopped() || m.is_alive())
        {
            return m.clone();
        }
        let root = slot.root.get_or_insert_with(|| config.data_root()).clone();
        let m = self.start_manager(root);
        let old = slot.manager.replace(m.clone());
        drop(slot);
        if let Some(old) = old {
            Self::retire(&old);
        }
        m
    }

    fn start_manager(&self, root: PathBuf) -> Arc<Manager> {
        let mut mo = ManagerOptions::new(root);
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
        m
    }

    /// Stop a download manager that another one took over from. Whoever waits for one of its downloads
    /// hears that none comes.
    fn retire(old: &Manager) {
        old.shutdown();
        for s in old.statuses().iter().filter(|s| !s.state.is_final()) {
            old.cancel(&s.key);
        }
    }

    /// How many installs of `job` were gone again ([`is_gone`]) in this run: another folder has a count
    /// of its own, as what deletes them (an antivirus program) may leave that one alone. Asked before
    /// the service queues `job` by itself, which it does up to [`MAX_LOST_INSTALLS`]. An install that
    /// is gone is counted here, once: its status is dropped.
    pub(super) fn count_lost(&self, job: &Job) -> u32 {
        // Before the status is read, so that two callers never count one install twice.
        let mut lost = self.lost.lock_recover();
        let count = lost.entry((job.resource.id, job.key())).or_default();
        if let Some(m) = self.manager()
            && m.status(&job.key())
                .is_some_and(|s| s.state == State::Installed)
            && is_gone(job.resource, &job.target)
        {
            m.forget(&job.key());
            *count += 1;
            if *count == MAX_LOST_INSTALLS {
                warn!("{}", lost_message(job));
            }
        }
        *count
    }

    /// A person downloads the resource `id`: what was lost of it, in any folder, no longer counts.
    pub(super) fn forget_lost(&self, id: &str) {
        self.lost.lock_recover().retain(|(of, _), _| *of != id);
    }

    /// [`Self::prepare`] for a new generation: the only one that moves the downloads to the data root
    /// of `config`, as `download_dir` applies at a restart. While one still runs in the old root this
    /// generation goes on with the old manager. One that waits for its next try does not count (a full disk
    /// may be why the root was changed) and is cancelled, unless a job waits for it.
    pub fn start_generation(&self, config: &Config, loaded_ort: Option<Flavor>) -> Provision {
        self.move_downloads(config.data_root());
        self.prepare(config, loaded_ort)
    }

    fn move_downloads(&self, root: PathBuf) {
        let mut slot = self.manager.lock_recover();
        if self.is_stopped() || slot.root.as_ref() == Some(&root) {
            return;
        }
        if let Some(old) = &slot.manager {
            let runs = |s: &manager::Status| match s.state {
                State::Installed => false,
                // A training, an import or an export goes on when it is there.
                State::Failed { retry_at, .. } => retry_at.is_some() && old.is_waited_for(&s.key),
                _ => true,
            };
            if old.is_alive() && old.statuses().iter().any(runs) {
                info!(
                    "a download still runs in the old data root; downloads go to {} after the next \
                     restart",
                    root.display()
                );
                return;
            }
            info!("downloads go to {} now", root.display());
        }
        // One takes the place of the other: an export that runs asks for it.
        let old = slot.manager.take();
        slot.manager = old.is_some().then(|| self.start_manager(root.clone()));
        slot.root = Some(root);
        drop(slot);
        if let Some(old) = old {
            Self::retire(&old);
        }
    }

    /// Plan one generation: what is installed, what the config needs, mark the wanted ONNX
    /// Runtime flavor active when it is installed and none is loaded yet, and (with
    /// `auto_download`) queue the downloads. `loaded_ort` is the flavor this process already
    /// loaded in an earlier generation (it cannot change before the process restarts).
    pub fn prepare(&self, config: &Config, loaded_ort: Option<Flavor>) -> Provision {
        let root = config.data_root();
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
        let mut resolution = resolve::needed_here(config, &installed);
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
            if let Some(n) = &m.note {
                warn!(model = %m.model, "{n}");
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
        let mut refused: HashMap<String, String> = HashMap::new();
        let manager = if resolution.needs.is_empty() {
            self.manager()
        } else if config.auto_download {
            let mut ordered: Vec<&Need> = resolution.needs.iter().collect();
            ordered.sort_by_key(|n| priority(n));
            let ordered: Vec<Need> = ordered.into_iter().cloned().collect();
            let (queue, given_up): (Vec<Job>, Vec<Job>) =
                manager::jobs_for(&resolution, &ordered, &root)
                    .into_iter()
                    .partition(|j| self.count_lost(j) < MAX_LOST_INSTALLS);
            for job in given_up {
                refused.insert(job.key(), lost_message(&job));
                jobs.push((job.key(), job));
            }
            if queue.is_empty() {
                self.manager()
            } else {
                let list: Vec<String> = resolution
                    .needs
                    .iter()
                    .filter(|n| queue.iter().any(|j| j.resource.id == n.id()))
                    .map(|n| format!("{} ({})", n.resource.describe(), n.reason))
                    .collect();
                info!("downloading missing resources: {}", list.join("; "));
                let m = self.manager_for(config);
                for job in queue {
                    let key = m.enqueue(job.clone());
                    jobs.push((key, job));
                }
                Some(m)
            }
        } else {
            // Nothing is queued automatically, but a download started by hand (web UI, `fetch`
            // in this process) still counts. Not one whose files are gone again, nor one into the
            // data root of before.
            if let Some(m) = self.manager() {
                for job in manager::jobs_for(&resolution, &resolution.needs, &root) {
                    let counts = m.status(&job.key()).is_some_and(|s| match s.state {
                        State::Installed => !is_gone(job.resource, &job.target),
                        State::Failed { retry_at, .. } => retry_at.is_some(),
                        _ => true,
                    });
                    if counts {
                        in_flight.push((job.resource.id, job.key()));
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
        let in_flight: HashSet<String> = in_flight.into_iter().map(|(_, k)| k).collect();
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
            refused,
            installed: installed.resources,
            openvino_unused: resolve::openvino_unused(&root),
            folder_warnings: folder_warnings(config),
        }
    }
}

/// The folder `OPENVINO_INSTALL_DIR` names, set outside this process, when OpenVINO is not in it: the
/// one downloaded into the data root `root` is not used all the same. None when it names that one.
fn useless_variable(root: &Path) -> Option<std::path::PathBuf> {
    let ours = root.join(libs::BUNDLED_DIR_NAME);
    libs::openvino_dir_instead_of(&ours).filter(|dir| !libs::holds_openvino(dir))
}

/// What to tell of the keys of `config`, and of `OPENVINO_INSTALL_DIR`, that name a runtime folder
/// without the runtime's library: what is named, what is used instead now and what to do. Nothing of
/// a key that is not set or names a folder that is used.
pub fn folder_warnings(config: &Config) -> Vec<String> {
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
    } else if let Some(dir) = useless_variable(&root)
        // Else `libs::openvino_dir_override_warning` says which one the variable keeps from use.
        && config.openvino_dir_effective().or_else(libs::bundled_dir).is_none()
    {
        let var = libs::ENV_INSTALL_DIR;
        let instead = libs::openvino_source(None)
            .map(|other| format!("{} is used instead. ", other.display()))
            .unwrap_or_default();
        out.push(format!(
            "The environment variable {var} is set to {}, but that is not an OpenVINO install \
             folder, which contains the folder runtime with {} below it. {instead}While it is set, an \
             OpenVINO that the server downloads is not used. Correct or unset the variable, then \
             restart the service or the program.",
            dir.display(),
            libs::openvino_c_file_name()
        ));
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
    in_flight: HashSet<String>,
    /// Keys of what is not downloaded any more ([`Provisioner::count_lost`]), with the reason.
    refused: HashMap<String, String>,
    /// Ids of the runtimes and libraries that were installed when this plan was made.
    installed: BTreeSet<String>,
    /// No generation loads our OpenVINO ([`resolve::openvino_unused`]).
    openvino_unused: bool,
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
    /// No runtime the models wait for is downloaded any more, for the reason `why`.
    pub(crate) fn given_up(mut self, why: &str) -> Self {
        let runtimes = self.blocks.values().flatten().filter(|b| b.is_runtime());
        self.refused = runtimes.map(|b| (b.key.clone(), why.to_string())).collect();
        self
    }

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
                        "{} is missing and the download manager is not running; press \
                         Download (Config > Resources), or run `{}`",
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
            refused: HashMap::new(),
            installed: BTreeSet::new(),
            openvino_unused: false,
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

    /// [`Self::blocks`] without our OpenVINO where one is loaded (`openvino_loaded`): no restart loads
    /// ours beside it ([`Self::restart_for`]), so a wait for it would not end.
    fn waits_on(&self, model: &str, openvino_loaded: bool) -> Vec<Block> {
        let ours = |b: &Block| b.resource.kind == ResourceKind::OpenVinoRuntime;
        let blocks = self.blocks(model).iter();
        blocks
            .filter(|b| !(openvino_loaded && ours(b)))
            .cloned()
            .collect()
    }

    /// The wait handle for a blocked model (None when it is not blocked or nothing downloads), for a
    /// process that has an OpenVINO loaded or not.
    pub fn wait_for(&self, model: &str, openvino_loaded: bool) -> Option<Wait> {
        let blocks = self.waits_on(model, openvino_loaded);
        if blocks.is_empty() || !self.downloading_all(&blocks) {
            return None;
        }
        Some(Wait {
            manager: self.manager.clone()?,
            blocks,
            needs_process_restart: Default::default(),
            #[cfg(test)]
            script: None,
        })
    }

    /// `Failed` message for a blocked model when `auto_download` is off, or no longer downloads what
    /// blocks it: what blocks this model (never another model's needs, never an update, which blocks
    /// nothing). Our OpenVINO beside one that is loaded (`openvino_loaded`) only when it is all the
    /// model lacks: `registry::plan` asks before whether the loaded one runs it.
    pub fn manual_failure(&self, model: &str, openvino_loaded: bool) -> Option<String> {
        let mut blocks = self.waits_on(model, openvino_loaded);
        if blocks.is_empty() {
            blocks = self.blocks(model).to_vec();
        }
        if self.downloading_all(&blocks) {
            return None;
        }
        let refused = blocks.iter().find_map(|b| self.refused.get(&b.key));
        refused.cloned().or_else(|| {
            let mut missing = self.resolution.clone();
            let named = |n: &Need| blocks.iter().any(|b| b.resource.id == n.id());
            missing.needs.retain(named);
            missing.manual_message_for(model)
        })
    }

    /// Every one of `blocks` is being downloaded (with `auto_download`: all but what was lost too
    /// often).
    fn downloading_all(&self, blocks: &[Block]) -> bool {
        blocks.iter().all(|b| {
            if self.auto_download {
                !self.refused.contains_key(&b.key)
            } else {
                self.in_flight.contains(&b.key)
            }
        })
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
    ///
    /// Our OpenVINO beside one that is loaded never counts: a process keeps the first. No model waits
    /// for it there (`registry::plan`).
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
            return if self.resolution.models.iter().any(waits) {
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

    /// The runtimes of ours a model on `device` uses by this plan.
    fn runtimes_of(&self, device: Device) -> Vec<ResourceKind> {
        match device.runtime {
            Runtime::OpenVino if self.openvino_unused => Vec::new(),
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

/// The runtimes this process has loaded, which it keeps. A new generation can load the others, except an
/// ONNX Runtime library beside the one that is held, a new copy of an OpenVINO library that opened but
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
            ResourceKind::OpenVinoRuntime => self.openvino,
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
            ResourceKind::OpenVinoRuntime => Some(catalog::OPENVINO_RUNTIME_ID),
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
pub(crate) mod tests;
