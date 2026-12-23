//! Resolver (docs/history/PLAN.md, "Resolver"): what the config needs that is not installed yet.
//!
//! [`needed`] is pure over plain data: the [`Config`], the detected [`HardwareInfo`] and an
//! [`Installed`] snapshot. [`detect_installed`] is the small I/O step that builds the snapshot
//! from the download root (and, in a running service, the live [`RuntimeProbe`]).
//!
//! Rules:
//! - **Models**: an enabled model whose file (or default `<stem>.yaml`) is missing and whose file
//!   name matches a catalog model needs that model resource. A missing file that is not in the
//!   catalog is reported in [`ModelPlan::error`]. A missing (or outdated) exported model file
//!   (Ultralytics YOLO, RF-DETR L, DEIMv2) is "needs export" ([`ModelPlan::needs_export`]): it is
//!   never downloaded or exported automatically (exporting runs downloaded code and needs a
//!   click, see `super::export`).
//! - **Runtimes**: each enabled model's device plan is computed with the real `select` /
//!   `plan` code on a *hypothetical* probe in which every runtime that is installed **or
//!   downloadable** for this platform is present. The candidates are walked in order and the
//!   first one whose runtime is installed or downloadable (and allowed: downloads over
//!   [`LARGE_DOWNLOAD_BYTES`](super::catalog::LARGE_DOWNLOAD_BYTES) need
//!   `allow_large_downloads`) wins; its missing resources become needs. Large downloads that
//!   were skipped are listed in [`Resolution::optional`] (the UI's "downloadable" options).
//! - **ONNX Runtime flavor**: one per process. The first model (the default model first) that
//!   settles on an ORT device fixes the flavor; later models only consider that flavor. A flavor
//!   other than the active one is downloaded next to it and is active after a restart
//!   ([`Need::after_restart`]). A library found through `onnxruntime_dir` /
//!   `ORT_DYLIB_PATH` pins the active flavor: it is never replaced.
//! - **Updates**: an installed OpenVINO, `nvidia-cuda-libs` or catalog model in another version
//!   than the catalog's (a pin changed in a new release) is a need with
//!   [`Need::update_from`] set, so its reason ends in "(update from X)". The installed version
//!   keeps working until then: an update blocks no model and never makes a device unrunnable;
//!   it is used after a restart ([`Need::after_restart`]: a loaded runtime is replaced at the
//!   next start, see `manager::in_use`; a model file the next time the model loads). The one
//!   exception is an installed ONNX Runtime CUDA flavor whose build has no kernels for the GPU
//!   (`catalog::ORT_CUDA_BUILDS`, e.g. 1.24.4 on Pascal): the device runs only once the pin is
//!   installed, so that need blocks its models like a missing runtime and carries the reason
//!   ([`Need::unusable`]); a build of unknown GPU code is an update (the provider decides). A large
//!   update without `allow_large_downloads` is listed in [`Resolution::optional`]. Versions come
//!   from our manifests (else a runtime's `VERSION` file); an install of unknown version, a
//!   user-managed `openvino_dir` and a system CUDA are never updated. An update already
//!   downloaded and waiting for the next start ([`Installed::staged`]) is no need.
//! - **`auto_download: false`**: the needs are still computed; [`Resolution::downloads`] is
//!   empty and [`Resolution::manual_message`] names the command to run instead.

use super::catalog::{self, Flavor, Resource};
use crate::backend::detect::{GpuVendor, HardwareInfo};
use crate::backend::plan;
use crate::backend::select::{
    self, EpStatus, OpenVinoProbe, OrtProbe, OvDevice, RuntimeProbe, Selection,
};
use crate::backend::spec::{Device, DeviceSpec, Runtime, Target};
use crate::cli::shown::ShownCommand;
use crate::config::{Config, ModelConfig};
use crate::model::name::same_model_name;
use serde::{Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Command that downloads everything the config needs (for `auto_download: false`), as a person
/// types it who runs the CLI already; the service shows its whole line ([`Resolution::fetch`]).
pub const FETCH_FOR_CONFIG: &str = "blue-onyx-prism fetch --for-config";

/// The subcommand of [`FETCH_FOR_CONFIG`].
pub const FETCH: &str = "fetch --for-config";

/// What is present, as plain data (built by [`detect_installed`], or by hand in tests).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Installed {
    /// Ids of installed runtime/library resources (`openvino-runtime`, `onnxruntime-cuda`,
    /// `nvidia-cuda-libs`), whether downloaded by us or user-managed (`openvino_dir`).
    pub resources: BTreeSet<String>,
    /// Installed version per resource id, when known (`.installed.json`, else the `VERSION`
    /// file). A version other than the catalog's means an update is available
    /// ([`Installed::outdated`]). Catalog models too, from their manifest in `models_dir`
    /// (shown by the Resources card; the resolver uses [`Installed::model_versions`]).
    pub versions: BTreeMap<String, String>,
    /// Version per resource id downloaded as an update while the runtime was in use, waiting for
    /// the next start (`manager::pending_dir`).
    pub staged: BTreeMap<String, String>,
    /// Catalog model downloads by configured model path (as written in the config): the version
    /// the manifest in that model's folder records. A file without one is absent here.
    pub model_versions: BTreeMap<PathBuf, String>,
    /// ONNX Runtime flavor this process loads (or would load at startup); None = no ORT library.
    pub active_ort: Option<Flavor>,
    /// The library was found through `onnxruntime_dir` / `ORT_DYLIB_PATH`: the active flavor is
    /// user-managed and never replaced.
    pub ort_pinned: bool,
    /// Model-related files that exist, spelled as in the config (model paths, `<stem>.yaml`
    /// class files, `<stem>.onnx` siblings of `.xml` models).
    pub files: BTreeSet<PathBuf>,
    /// Live probe of the loaded runtimes (running service). When set, an available OpenVINO
    /// counts as installed and the active ORT flavor's real EP status is used.
    pub probe: Option<RuntimeProbe>,
    /// This binary has ONNX Runtime support (the `onnxruntime` feature).
    pub ort_in_build: bool,
    /// Extra downloadable models besides [`catalog::MODELS`] (tests point these at a local
    /// server).
    pub extra_models: Vec<&'static Resource>,
    /// The system already provides CUDA 12 + cuDNN 9 (a toolkit install on the library path), so
    /// `nvidia-cuda-libs` is not needed.
    pub system_cuda: bool,
}

// Derivable only in builds without the `onnxruntime` feature.
#[allow(clippy::derivable_impls)]
impl Default for Installed {
    fn default() -> Self {
        Self {
            resources: BTreeSet::new(),
            versions: BTreeMap::new(),
            staged: BTreeMap::new(),
            model_versions: BTreeMap::new(),
            active_ort: None,
            ort_pinned: false,
            files: BTreeSet::new(),
            probe: None,
            ort_in_build: cfg!(feature = "onnxruntime"),
            extra_models: Vec::new(),
            system_cuda: false,
        }
    }
}

impl Installed {
    pub fn has(&self, id: &str) -> bool {
        self.resources.contains(id)
    }

    pub fn has_file(&self, p: &Path) -> bool {
        self.files.contains(p)
    }

    /// Mark resource ids installed (builder for tests and callers).
    pub fn with_resources(mut self, ids: &[&str]) -> Self {
        self.resources.extend(ids.iter().map(|s| s.to_string()));
        self
    }

    /// Mark files present (builder).
    pub fn with_files<P: AsRef<Path>>(mut self, files: &[P]) -> Self {
        self.files
            .extend(files.iter().map(|p| p.as_ref().to_path_buf()));
        self
    }

    /// Record the installed version of resource `id` (builder).
    pub fn with_version(mut self, id: &str, version: &str) -> Self {
        self.versions.insert(id.to_string(), version.to_string());
        self
    }

    /// The installed version of resource `id`, when known.
    pub fn installed_version(&self, id: &str) -> Option<&str> {
        self.versions.get(id).map(String::as_str)
    }

    /// Record that the catalog model download at config path `path` is version `version`
    /// (builder).
    pub fn with_model_version<P: AsRef<Path>>(mut self, path: P, version: &str) -> Self {
        self.model_versions
            .insert(path.as_ref().to_path_buf(), version.to_string());
        self
    }

    /// Record that version `version` of resource `id` waits for the next start (builder).
    pub fn with_staged(mut self, id: &str, version: &str) -> Self {
        self.staged.insert(id.to_string(), version.to_string());
        self
    }

    /// `r` is installed in a version other than the catalog's (an update is available) and the
    /// catalog's version is not already downloaded for the next start ([`Self::update_staged`]).
    /// An install of unknown version never counts as outdated.
    pub fn outdated(&self, r: &Resource) -> bool {
        self.installed_version(r.id).is_some_and(|v| v != r.version) && !self.update_staged(r)
    }

    /// The catalog's version of `r` is downloaded and replaces the installed one at the next
    /// start.
    pub fn update_staged(&self, r: &Resource) -> bool {
        self.staged.get(r.id).is_some_and(|v| v == r.version)
            && self.installed_version(r.id) != Some(r.version)
    }

    /// The ONNX Runtime flavor this process has loaded (live probe), if any.
    pub fn loaded_flavor(&self) -> Option<Flavor> {
        self.live_ort()
            .and_then(|o| o.flavor.as_deref())
            .and_then(Flavor::parse)
    }

    /// OpenVINO can be used without downloading anything.
    fn openvino_present(&self) -> bool {
        self.has(catalog::OPENVINO_RUNTIME_ID)
            || self
                .probe
                .as_ref()
                .is_some_and(|p| p.openvino.is_available())
    }

    /// The live probe's OpenVINO, when it is loaded.
    fn live_openvino(&self) -> Option<&OpenVinoProbe> {
        self.probe
            .as_ref()
            .map(|p| &p.openvino)
            .filter(|o| o.is_available())
    }

    /// Active flavor: the snapshot's, else the live probe's.
    fn active_flavor(&self) -> Option<Flavor> {
        self.active_ort.or_else(|| {
            self.live_ort()
                .and_then(|o| o.flavor.as_deref())
                .and_then(Flavor::parse)
        })
    }

    /// The live probe's ONNX Runtime, when a library is loaded.
    fn live_ort(&self) -> Option<&OrtProbe> {
        self.probe
            .as_ref()
            .map(|p| &p.ort)
            .filter(|o| o.is_available())
    }

    fn flavor_present(&self, f: Flavor) -> bool {
        self.has(f.resource_id()) || self.active_flavor() == Some(f)
    }
}

/// One resource to download.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Need {
    #[serde(serialize_with = "ser_resource_id")]
    pub resource: &'static Resource,
    /// Why, e.g. "IPcam-general on ort:cuda:0" or "model file models/IPcam-general.onnx is
    /// missing".
    pub reason: String,
    /// Enabled models that cannot load (on their chosen device) until this is installed.
    pub blocking_models: Vec<String>,
    /// Device option this resource enables for the first blocking model (runtimes only).
    #[serde(serialize_with = "ser_opt_device")]
    pub device: Option<Device>,
    /// Takes effect only after a process restart: a second ONNX Runtime flavor while another one
    /// is active, or an update (`update_from`).
    pub after_restart: bool,
    /// An update: the version installed now, which keeps working until then (unless
    /// [`Self::unusable`] says it cannot).
    pub update_from: Option<String>,
    /// The installed version ([`Self::update_from`]) cannot run the device this need is for
    /// (its CUDA build has no kernels for the GPU): why. Such a need is no update that keeps
    /// working: it blocks its models like a missing runtime, and messages say why.
    pub unusable: Option<String>,
    /// Models only: directory to put the files in, as written in the config (relative paths
    /// resolve against the exe dir). Runtimes go to `<download root>/<resource.dest>`.
    pub model_dir: Option<PathBuf>,
}

impl Need {
    pub fn id(&self) -> &'static str {
        self.resource.id
    }

    pub fn size(&self) -> u64 {
        self.resource.size()
    }

    /// Command that downloads just this resource ([`super::manager::fetch_command`]: with
    /// `--allow-large` when it needs it).
    pub fn fetch_command(&self) -> String {
        super::manager::fetch_command(self.resource)
    }
}

fn ser_resource_id<S: Serializer>(r: &&'static Resource, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_str(r.id)
}

fn ser_opt_device<S: Serializer>(d: &Option<Device>, s: S) -> Result<S::Ok, S::Error> {
    match d {
        Some(d) => s.collect_str(d),
        None => s.serialize_none(),
    }
}

/// What one enabled model will run on once the needs are met.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelPlan {
    pub model: String,
    /// First candidate whose runtime is installed or will be downloaded. None when nothing can
    /// run the model (see `error`).
    #[serde(serialize_with = "ser_opt_device")]
    pub device: Option<Device>,
    /// Better candidates that were passed over, with why ("ort:cuda:0: needs NVIDIA CUDA 12 +
    /// cuDNN 9 libraries (1.9 GB); set allow_large_downloads").
    pub skipped: Vec<String>,
    /// Why the model cannot be provisioned (missing non-catalog file, no device).
    pub error: Option<String>,
    /// The missing model file is produced by exporting this resource (`model:yolo26s`); only a
    /// user action starts it.
    pub needs_export: Option<&'static str>,
}

/// Result of [`needed`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Resolution {
    /// Resources to download, deduplicated, in the order models need them (default model first).
    pub needs: Vec<Need>,
    /// Downloads that would enable a better device but are gated by `allow_large_downloads`.
    pub optional: Vec<Need>,
    /// Per enabled model, default model first.
    pub models: Vec<ModelPlan>,
    /// ONNX Runtime flavor the config wants active; None = no model settles on ONNX Runtime.
    pub ort_flavor: Option<Flavor>,
    /// Flavor active now (from [`Installed`]).
    pub active_ort: Option<Flavor>,
    /// The ONNX Runtime library is user-managed (`onnxruntime_dir` / `ORT_DYLIB_PATH`).
    pub ort_pinned: bool,
    /// Config `auto_download`.
    pub auto_download: bool,
    /// [`FETCH_FOR_CONFIG`] with the program's folder and the config file of the service and how to
    /// run it, once the provisioner that knows them has the resolution.
    #[serde(skip)]
    pub fetch: Option<ShownCommand>,
}

impl Resolution {
    /// Needs the service should download now: all of them with `auto_download`, none without.
    pub fn downloads(&self) -> &[Need] {
        if self.auto_download { &self.needs } else { &[] }
    }

    /// Nothing is missing.
    pub fn is_satisfied(&self) -> bool {
        self.needs.is_empty()
    }

    /// The wanted ORT flavor differs from the active one: it is used after a restart.
    pub fn ort_restart_required(&self) -> bool {
        matches!((self.ort_flavor, self.active_ort), (Some(w), Some(a)) if w != a)
    }

    /// The flavor to mark active (`onnxruntime/active.txt`) so the next start loads it: the
    /// wanted flavor when it differs from the active one and ORT is not user-managed.
    pub fn ort_activation(&self) -> Option<Flavor> {
        let want = self.ort_flavor?;
        (!self.ort_pinned && self.active_ort != Some(want)).then_some(want)
    }

    /// Total size of [`Self::needs`] in bytes.
    pub fn total_size(&self) -> u64 {
        self.needs.iter().map(Need::size).sum()
    }

    /// Needs that block `model` (effective name).
    pub fn blocking<'a>(&'a self, model: &'a str) -> impl Iterator<Item = &'a Need> + 'a {
        self.needs
            .iter()
            .filter(move |n| n.blocking_models.iter().any(|m| m == model))
    }

    pub fn model(&self, name: &str) -> Option<&ModelPlan> {
        self.models.iter().find(|m| m.model == name)
    }

    /// With `auto_download: false` and something missing: what is missing and the command that
    /// fetches it.
    pub fn manual_message(&self) -> Option<String> {
        if self.auto_download {
            return None;
        }
        self.manual_text(&self.needs.iter().collect::<Vec<_>>())
    }

    /// [`Self::manual_message`] limited to what blocks `model` (effective name): its `Failed`
    /// message. None when nothing blocks it (an update never does). Names match as
    /// `Provision::blocks` keys them (`normalize_name` of both, [`same_model_name`]).
    pub fn manual_message_for(&self, model: &str) -> Option<String> {
        if self.auto_download {
            return None;
        }
        let blocking: Vec<&Need> = self
            .needs
            .iter()
            .filter(|n| n.blocking_models.iter().any(|m| same_model_name(m, model)))
            .collect();
        self.manual_text(&blocking)
    }

    /// The `auto_download: false` text for `needs`: what is to be fetched and the command.
    fn manual_text(&self, needs: &[&Need]) -> Option<String> {
        let what = missing_text(needs)?;
        let how = match &self.fetch {
            Some(c) => format!("`{}`. {}", c.command, c.note),
            None => format!("`{FETCH_FOR_CONFIG}`."),
        };
        Some(format!(
            "auto_download is off; {what}. This command fetches it: {how} You can also turn on \
             auto_download. No internet on the server: \
             https://github.com/patrickgods1/blue-onyx-prism/blob/main/docs/guides/install.md#downloading-ahead-and-offline-installs"
        ))
    }
}

/// Whether `n` is an update the installed version keeps working through (not missing, and not
/// an installed version that cannot run, [`Need::unusable`]).
pub fn is_plain_update(n: &Need) -> bool {
    n.update_from.is_some() && n.unusable.is_none()
}

/// What `needs` are: missing, installed but unusable, updates.
fn missing_text(needs: &[&Need]) -> Option<String> {
    if needs.is_empty() {
        return None;
    }
    let (updates, rest): (Vec<&Need>, Vec<&Need>) =
        needs.iter().copied().partition(|n| is_plain_update(n));
    let (unusable, missing): (Vec<&Need>, Vec<&Need>) =
        rest.into_iter().partition(|n| n.unusable.is_some());
    let mut parts = Vec::new();
    if !missing.is_empty() {
        let list: Vec<String> = missing.iter().map(|n| n.resource.describe()).collect();
        parts.push(format!("missing: {}", list.join(", ")));
    }
    if !unusable.is_empty() {
        let list: Vec<String> = unusable
            .iter()
            .map(|n| {
                format!(
                    "{} (installed {}: {})",
                    n.resource.describe(),
                    n.update_from.as_deref().unwrap_or("?"),
                    n.unusable.as_deref().unwrap_or("?")
                )
            })
            .collect();
        parts.push(format!(
            "the installed version cannot run here, needed: {}",
            list.join(", ")
        ));
    }
    if !updates.is_empty() {
        let list: Vec<String> = updates
            .iter()
            .map(|n| {
                format!(
                    "{} (installed {})",
                    n.resource.describe(),
                    n.update_from.as_deref().unwrap_or("?")
                )
            })
            .collect();
        parts.push(format!(
            "updates available, the installed versions keep working: {}",
            list.join(", ")
        ));
    }
    Some(parts.join("; "))
}

/// The resources `config` needs on `hw` given what is `installed`. Pure.
pub fn needed(config: &Config, hw: &HardwareInfo, installed: &Installed) -> Resolution {
    let mut r = Resolver {
        config,
        hw,
        installed,
        chosen: None,
        out: Resolution {
            needs: Vec::new(),
            optional: Vec::new(),
            models: Vec::new(),
            ort_flavor: None,
            active_ort: installed.active_flavor(),
            ort_pinned: installed.ort_pinned,
            auto_download: config.auto_download,
            fetch: None,
        },
    };
    if installed.ort_pinned {
        // A user-managed library is what loads; never plan another flavor.
        r.chosen = Some(installed.active_flavor().unwrap_or(Flavor::Cpu));
    }
    for m in ordered_models(config) {
        r.model(m);
    }
    r.out.ort_flavor = r.chosen.filter(|_| {
        r.out
            .models
            .iter()
            .any(|m| m.device.is_some_and(|d| d.runtime == Runtime::Ort))
    });
    let needs: BTreeSet<&str> = r.out.needs.iter().map(Need::id).collect();
    r.out.optional.retain(|n| !needs.contains(n.id()));
    r.out
}

/// Enabled models, the effective default model first.
fn ordered_models(config: &Config) -> Vec<&ModelConfig> {
    let first = config.effective_default_index();
    first
        .and_then(|i| config.models.get(i))
        .into_iter()
        .chain(
            config
                .models
                .iter()
                .enumerate()
                .filter(|(i, m)| m.enabled && Some(*i) != first)
                .map(|(_, m)| m),
        )
        .collect()
}

/// Catalog model for a configured model path: an `.onnx` file named like a catalog model.
pub fn catalog_model_for(m: &ModelConfig) -> Option<&'static Resource> {
    catalog_model_in(m, &[])
}

/// [`catalog_model_for`], also searching `extra` models.
pub fn catalog_model_in(m: &ModelConfig, extra: &[&'static Resource]) -> Option<&'static Resource> {
    let is_onnx = m
        .path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("onnx"));
    if !is_onnx {
        return None;
    }
    let file = m.path.file_name()?.to_string_lossy();
    extra
        .iter()
        .copied()
        .find(|r| {
            r.parts
                .first()
                .is_some_and(|p| p.file_name.eq_ignore_ascii_case(&file))
        })
        .or_else(|| catalog::model(&file))
}

/// The catalog model ships a class file (`.yaml` part). D-FINE / RF-DETR use the COCO-80
/// fallback and have none.
fn has_class_file(r: &Resource) -> bool {
    r.parts.iter().any(|p| {
        std::path::Path::new(p.file_name)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("yaml"))
    })
}

/// The class file a model uses by default: `classes`, else `<stem>.yaml` next to it.
fn classes_path(m: &ModelConfig) -> PathBuf {
    m.classes
        .clone()
        .unwrap_or_else(|| m.path.with_extension("yaml"))
}

/// Files [`detect_installed`] checks for one model.
fn model_files(m: &ModelConfig) -> [PathBuf; 3] {
    [
        m.path.clone(),
        classes_path(m),
        m.path.with_extension("onnx"),
    ]
}

struct Resolver<'a> {
    config: &'a Config,
    hw: &'a HardwareInfo,
    installed: &'a Installed,
    /// ORT flavor fixed by an earlier model (or pinned).
    chosen: Option<Flavor>,
    out: Resolution,
}

/// What a usable candidate needs.
struct Usable {
    /// Missing resources (possibly none): the device runs once they are installed.
    missing: Vec<&'static Resource>,
    /// Installed in an older version: the device runs now, the update is used after a restart.
    updates: Vec<&'static Resource>,
    flavor: Option<Flavor>,
}

/// Outcome of checking one candidate.
enum Check {
    /// Usable, with what it needs.
    Ok(Usable),
    /// Usable only with a large download that is not allowed.
    Large(Vec<&'static Resource>, String),
    /// Cannot run here.
    No(String),
}

impl Resolver<'_> {
    fn os(&self) -> &str {
        &self.hw.os
    }

    fn arch(&self) -> &str {
        &self.hw.arch
    }

    fn model(&mut self, m: &ModelConfig) {
        let name = m.effective_name();
        let entry = catalog_model_in(m, &self.installed.extra_models);
        let mut plan = ModelPlan {
            model: name.clone(),
            device: None,
            skipped: Vec::new(),
            error: None,
            needs_export: None,
        };

        // Model files.
        let mut model_need: Option<String> = None;
        if !self.installed.has_file(&m.path) {
            match entry {
                Some(_) => model_need = Some(format!("model file {} is missing", m.path.display())),
                None => {
                    plan.needs_export = catalog::export_model(&m.path.to_string_lossy())
                        .filter(|r| export_produces(r, &m.path))
                        .map(|r| r.id);
                    plan.error = Some(missing_model_message_for(
                        &m.path,
                        self.config.data_path(&m.path).is_file(),
                    ));
                    self.out.models.push(plan);
                    return;
                }
            }
        } else if entry.is_some_and(has_class_file)
            && m.classes.is_none()
            && !self.installed.has_file(&classes_path(m))
        {
            model_need = Some(format!(
                "class file {} is missing",
                classes_path(m).display()
            ));
        }
        // Present, but downloaded from an older pin (the manifest in its folder says so):
        // replaced, and used the next time the model loads. A file without a manifest is never
        // replaced on a guess.
        let model_update = entry
            .filter(|_| model_need.is_none())
            .and_then(|r| {
                self.installed
                    .model_versions
                    .get(&m.path)
                    .filter(|v| v.as_str() != r.version)
            })
            .cloned();
        let has_onnx = m
            .path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
            || self.installed.has_file(&m.path.with_extension("onnx"));

        // Device plan.
        let spec = match self.config.device_spec_for(m) {
            Ok(s) => s,
            Err(e) => {
                plan.error = Some(format!("{e:#}"));
                self.out.models.push(plan);
                return;
            }
        };
        let (probe, ov_names) = self.hypothetical_probe();
        let sel = select::select(self.hw, &probe, has_onnx);
        let spec = if self.config.force_cpu {
            DeviceSpec::Device(plan::best_cpu(&sel))
        } else {
            spec
        };
        let candidates = plan::plan_for(&spec, &sel, &ov_names);

        let mut accepted: Option<(Device, Usable)> = None;
        for cand in &candidates {
            match self.check(cand.device, &sel) {
                Check::Ok(usable) => {
                    accepted = Some((cand.device, usable));
                    break;
                }
                Check::Large(res, why) => {
                    plan.skipped.push(format!("{}: {why}", cand.device));
                    for r in res {
                        let reason = format!("{name} on {}", cand.device);
                        let need = self.need(r, reason, &name, Some(cand.device), None);
                        push_need(&mut self.out.optional, need);
                    }
                }
                Check::No(why) => plan.skipped.push(format!("{}: {why}", cand.device)),
            }
        }
        let Some((device, usable)) = accepted else {
            plan.error = Some(format!(
                "no device can run this model here ({})",
                if plan.skipped.is_empty() {
                    "no candidates".to_string()
                } else {
                    plan.skipped.join("; ")
                }
            ));
            self.out.models.push(plan);
            return;
        };
        plan.device = Some(device);
        if let Some(f) = usable.flavor {
            self.chosen = Some(f);
        }
        // The plan's CPU fallback (tried when the chosen device fails to compile): make sure its
        // runtime is there too when that is a small download. It blocks nothing.
        let fallback = candidates
            .iter()
            .skip_while(|c| c.device != device)
            .skip(1)
            .find(|c| c.device.is_cpu())
            .and_then(|c| match self.check(c.device, &sel) {
                Check::Ok(u) => Some((c.device, u)),
                _ => None,
            });

        let model_dir = || m.path.parent().map(Path::to_path_buf).unwrap_or_default();
        if let (Some(reason), Some(entry)) = (model_need, entry) {
            let need = self.need(entry, reason, &name, None, Some(model_dir()));
            push_need(&mut self.out.needs, need);
        }
        if let (Some(old), Some(entry)) = (model_update, entry) {
            let mut need = self.need(entry, String::new(), &name, None, Some(model_dir()));
            need.reason = format!(
                "model file {} was downloaded from an older pin (update from {old})",
                m.path.display()
            );
            need.update_from = Some(old);
            self.push_update(need);
        }
        for r in usable.missing {
            let need = self.need(r, format!("{name} on {device}"), &name, Some(device), None);
            push_need(&mut self.out.needs, need);
        }
        for r in usable.updates {
            let need = self.need(r, format!("{name} on {device}"), &name, Some(device), None);
            self.push_update(need);
        }
        if let Some((fb, u)) = fallback {
            let reason = format!("CPU fallback for {name} ({fb})");
            for r in u.missing {
                let mut need = self.need(r, reason.clone(), &name, Some(fb), None);
                need.blocking_models.clear();
                push_need(&mut self.out.needs, need);
            }
            for r in u.updates {
                let need = self.need(r, reason.clone(), &name, Some(fb), None);
                self.push_update(need);
            }
        }
        self.out.models.push(plan);
    }

    /// Add an update ([`Need::update_from`]): it blocks no model (the installed version keeps
    /// working) and is used after a restart. A large one needs `allow_large_downloads` exactly as
    /// a first install does; without it, it is only listed as optional.
    fn push_update(&mut self, mut need: Need) {
        need.after_restart = true;
        if need.resource.is_large() && !self.config.allow_large_downloads {
            push_need(&mut self.out.optional, need);
        } else {
            need.blocking_models.clear();
            push_need(&mut self.out.needs, need);
        }
    }

    fn need(
        &self,
        resource: &'static Resource,
        reason: String,
        model: &str,
        device: Option<Device>,
        model_dir: Option<PathBuf>,
    ) -> Need {
        let active = self.installed.active_flavor();
        let outdated = self.outdated(resource);
        // A flavor other than the active one is used after a restart; so is an update of the
        // flavor this process has loaded (its new files land beside the mapped old ones).
        let after_restart = resource.flavor().is_some_and(|f| {
            active.is_some_and(|a| a != f)
                || (outdated && self.installed.loaded_flavor() == Some(f))
        });
        // Model updates are judged per file by the caller (`Installed::model_versions`).
        let update_from = self
            .installed
            .installed_version(resource.id)
            .filter(|_| outdated && !resource.kind.is_model())
            .map(str::to_string);
        // The installed version cannot run `device` (no update that keeps working): the reason
        // says why instead, so the old version is not named again.
        let unusable = update_from
            .as_ref()
            .and_then(|_| self.installed_ort_cannot_run(resource.flavor()?, device?));
        let reason = match &update_from {
            Some(old) if unusable.is_none() => format!("{reason} (update from {old})"),
            _ => reason,
        };
        Need {
            resource,
            reason,
            blocking_models: vec![model.to_string()],
            device,
            after_restart,
            update_from,
            unusable,
            model_dir,
        }
    }

    /// ORT flavors this model may use: the chosen one, else every flavor installed or
    /// downloadable here.
    fn usable_flavors(&self) -> Vec<Flavor> {
        if let Some(c) = self.chosen {
            return vec![c];
        }
        Flavor::ALL
            .into_iter()
            .filter(|f| {
                self.installed.flavor_present(*f)
                    || catalog::onnxruntime(self.os(), self.arch(), *f).is_some()
            })
            .collect()
    }

    /// CUDA 12 + cuDNN 9 are available: `nvidia-cuda-libs` installed, or a system install.
    fn cuda_libs_present(&self) -> bool {
        self.installed.has(catalog::CUDA_LIBS_ID) || self.installed.system_cuda
    }

    /// Real status of `target` from the live probe, when `flavor` is the loaded one.
    fn live_status(&self, flavor: Flavor, target: Target) -> Option<Option<String>> {
        let ort = self.installed.live_ort()?;
        (self.installed.active_flavor() == Some(flavor)).then(|| ort.ep_error(target))
    }

    /// A probe in which every runtime that is installed or downloadable is present, plus the
    /// OpenVINO device names for `plan_for`.
    fn hypothetical_probe(&self) -> (RuntimeProbe, Vec<String>) {
        let openvino = self.hypothetical_openvino();
        let names = openvino.devices.iter().map(|d| d.name.clone()).collect();
        (
            RuntimeProbe {
                openvino,
                ort: self.hypothetical_ort(),
            },
            names,
        )
    }

    fn hypothetical_openvino(&self) -> OpenVinoProbe {
        if let Some(live) = self.installed.live_openvino() {
            return live.clone();
        }
        let package = catalog::openvino_runtime(self.os(), self.arch());
        if let Some(p) = &self.installed.probe
            && self.installed.has(catalog::OPENVINO_RUNTIME_ID)
        {
            // Installed but failed to load: downloading again would not help.
            return p.openvino.clone();
        }
        if !self.installed.has(catalog::OPENVINO_RUNTIME_ID) && package.is_none() {
            return OpenVinoProbe::unavailable(format!(
                "no OpenVINO runtime package for {}/{}",
                self.os(),
                self.arch()
            ));
        }
        // OpenVINO lists the CPU, and the Intel GPUs where the GPU plugin ships.
        let gpu_plugin =
            package.is_none_or(|p| p.provides.provides_target(Runtime::OpenVino, Target::Gpu));
        let mut devices = vec![OvDevice::named("CPU")];
        if gpu_plugin {
            let intel: Vec<_> = self.hw.gpus_of(GpuVendor::Intel).collect();
            for (i, g) in intel.iter().enumerate() {
                devices.push(OvDevice {
                    name: if intel.len() == 1 {
                        "GPU".to_string()
                    } else {
                        format!("GPU.{i}")
                    },
                    full_name: g.name.clone(),
                    device_type: Some(if g.discrete { "discrete" } else { "integrated" }.into()),
                });
            }
        }
        OpenVinoProbe {
            error: None,
            devices,
        }
    }

    fn hypothetical_ort(&self) -> OrtProbe {
        if !self.installed.ort_in_build {
            return OrtProbe::not_in_build();
        }
        let flavors = self.usable_flavors();
        if flavors.is_empty() {
            return OrtProbe::unavailable(format!(
                "no ONNX Runtime package for {}/{}",
                self.os(),
                self.arch()
            ));
        }
        let mut providers: Vec<EpStatus> = Vec::new();
        for f in &flavors {
            for &t in f.targets() {
                let status = self.ep_status(*f, t);
                match providers.iter_mut().find(|p| p.target == t) {
                    Some(p) if p.error.is_some() => *p = status,
                    Some(_) => {}
                    None => providers.push(status),
                }
            }
        }
        // The CUDA build `select` judges NVIDIA GPUs by: the loaded CUDA flavor's when it is
        // current (an outdated one gets updated by this plan, so the catalog's build applies,
        // as it does when the flavor is not loaded). A pinned library is never outdated.
        let loaded_current_cuda = self.installed.loaded_flavor() == Some(Flavor::Cuda)
            && !catalog::onnxruntime(self.os(), self.arch(), Flavor::Cuda)
                .is_some_and(|r| self.outdated(r));
        let version = if loaded_current_cuda {
            self.installed.live_ort().and_then(|o| o.version.clone())
        } else {
            None
        };
        OrtProbe {
            error: None,
            flavor: match flavors.as_slice() {
                [only] => Some(only.as_str().to_string()),
                _ if version.is_some() => Some(Flavor::Cuda.as_str().to_string()),
                _ => None,
            },
            version,
            providers,
        }
    }

    /// Hypothetical EP status of `target` in `flavor`.
    fn ep_status(&self, flavor: Flavor, target: Target) -> EpStatus {
        let live = self.live_status(flavor, target);
        if let Some(None) = live {
            return EpStatus::usable(target);
        }
        match target {
            Target::TensorRt => EpStatus::broken(
                target,
                live.flatten().unwrap_or_else(|| {
                    "TensorRT libraries are not downloadable (install TensorRT 10 for CUDA 12)"
                        .to_string()
                }),
            ),
            Target::Cuda => match live.flatten() {
                // Broken although the libraries are installed: a download will not help.
                Some(e) if self.cuda_libs_present() => EpStatus::broken(target, e),
                _ if self.cuda_libs_present()
                    || catalog::cuda_libs_for(self.os(), self.arch()).is_some() =>
                {
                    EpStatus::usable(target)
                }
                e => EpStatus::broken(
                    target,
                    e.unwrap_or_else(|| {
                        format!(
                            "CUDA 12/cuDNN 9 libraries are not downloadable for {}/{}",
                            self.os(),
                            self.arch()
                        )
                    }),
                ),
            },
            _ => match live.flatten() {
                Some(e) => EpStatus::broken(target, e),
                None => EpStatus::usable(target),
            },
        }
    }

    /// Whether `device` can be provisioned, and with what.
    fn check(&self, device: Device, sel: &Selection) -> Check {
        match find_option(sel, &device) {
            None => return Check::No("not available on this machine".to_string()),
            Some(o) if !o.runnable => {
                return Check::No(o.reason.clone().unwrap_or_else(|| "cannot run".into()));
            }
            Some(_) => {}
        }
        let usable = match device.runtime {
            Runtime::OpenVino => {
                let package = catalog::openvino_runtime(self.os(), self.arch());
                if self.installed.openvino_present() {
                    // Present in an older version: runs now, updated for the next start.
                    Usable {
                        missing: Vec::new(),
                        updates: package
                            .filter(|r| self.installed.outdated(r))
                            .into_iter()
                            .collect(),
                        flavor: None,
                    }
                } else {
                    match package {
                        Some(r) => Usable {
                            missing: vec![r],
                            updates: Vec::new(),
                            flavor: None,
                        },
                        None => return Check::No("no OpenVINO runtime package".to_string()),
                    }
                }
            }
            Runtime::Ort => match self.ort_resources(device) {
                Ok(v) => v,
                Err(e) => return Check::No(e),
            },
        };
        let missing = &usable.missing;
        let large: Vec<&'static Resource> =
            missing.iter().copied().filter(|r| r.is_large()).collect();
        if !large.is_empty() && !self.config.allow_large_downloads {
            let what: Vec<String> = large.iter().map(|r| r.describe()).collect();
            return Check::Large(
                usable.missing,
                format!(
                    "needs {}; set allow_large_downloads to download it",
                    what.join(", ")
                ),
            );
        }
        Check::Ok(usable)
    }

    /// Missing resources, updates and the flavor for an ONNX Runtime target.
    fn ort_resources(&self, device: Device) -> Result<Usable, String> {
        let target = device.target;
        let (os, arch) = (self.os(), self.arch());
        let flavor = match Flavor::providing(target) {
            Some(f) => f,
            None => self
                .chosen
                .or_else(|| self.installed.active_flavor())
                .or_else(|| {
                    // Every flavor has the CPU EP. On macOS the CoreML package is the CPU
                    // package, so take CoreML there (later models can then use it); elsewhere
                    // the plain CPU package.
                    let have = catalog::ort_flavors(os, arch);
                    [Flavor::CoreMl, Flavor::Cpu]
                        .into_iter()
                        .find(|f| {
                            have.contains(f)
                                && (*f == Flavor::Cpu
                                    || catalog::onnxruntime(os, arch, *f).map(|r| r.parts)
                                        == catalog::onnxruntime(os, arch, Flavor::Cpu)
                                            .map(|r| r.parts))
                        })
                        .or_else(|| have.first().copied())
                })
                .ok_or_else(|| format!("no ONNX Runtime package for {os}/{arch}"))?,
        };
        if let Some(c) = self.chosen
            && c != flavor
        {
            return Err(format!(
                "needs ONNX Runtime {flavor}, but {c} is the flavor in use (one per process)"
            ));
        }
        let mut missing = Vec::new();
        let mut updates = Vec::new();
        let package = catalog::onnxruntime(os, arch, flavor);
        if !self.installed.flavor_present(flavor) {
            missing.push(
                package
                    .ok_or_else(|| format!("no ONNX Runtime {flavor} package for {os}/{arch}"))?,
            );
        } else if let Some(r) = package.filter(|r| self.outdated(r)) {
            // Installed in another version than the catalog's: an update (the files are
            // replaced in place and used after a restart when the flavor is loaded) that the
            // model does not wait for, unless the installed build cannot run this device
            // (`need` then records why, `Need::unusable`).
            if self.installed_ort_cannot_run(flavor, device).is_some() {
                missing.push(r);
            } else {
                updates.push(r);
            }
        }
        if matches!(target, Target::Cuda | Target::TensorRt) {
            let libs = catalog::cuda_libs_for(os, arch);
            if !self.cuda_libs_present() && self.live_status(Flavor::Cuda, target) != Some(None) {
                missing.push(
                    libs.ok_or_else(|| format!("no CUDA libraries package for {os}/{arch}"))?,
                );
            } else if let Some(r) = libs.filter(|r| {
                // Ours in an older version (they are preloaded by path, so used after a
                // restart); a system CUDA install makes them unnecessary.
                !self.installed.system_cuda
                    && self.installed.has(catalog::CUDA_LIBS_ID)
                    && self.installed.outdated(r)
            }) {
                updates.push(r);
            }
        }
        Ok(Usable {
            missing,
            updates,
            flavor: Some(flavor),
        })
    }

    /// [`Installed::outdated`], except for an ONNX Runtime flavor while the library is pinned
    /// (`onnxruntime_dir` / `ORT_DYLIB_PATH`): the loaded library is not the catalog folder's,
    /// so that folder's version says nothing about it.
    fn outdated(&self, r: &Resource) -> bool {
        !(self.installed.ort_pinned && r.flavor().is_some()) && self.installed.outdated(r)
    }

    /// Why the installed (older) ONNX Runtime `flavor` cannot run `device`: a CUDA build with no
    /// kernels for the GPU's compute capability, in `select`'s words
    /// ([`select::ort_cuda_unsupported`] of the installed version). None when it can, for other
    /// flavors and targets, for a pinned library, and when the build's GPU code or the GPU's
    /// compute capability is unknown (the provider decides at run time, as `select` has it).
    fn installed_ort_cannot_run(&self, flavor: Flavor, device: Device) -> Option<String> {
        if flavor != Flavor::Cuda
            || !matches!(device.target, Target::Cuda | Target::TensorRt)
            || self.installed.ort_pinned
        {
            return None;
        }
        let version = self.installed.installed_version(flavor.resource_id())?;
        let mut gpus = select::cuda_ordinals(self.hw).into_iter();
        let (_, g) = match device.index {
            Some(i) => gpus.find(|(o, _)| *o == i)?,
            None => gpus.next()?,
        };
        select::ort_cuda_unsupported(self.hw, g, Some(version))
    }
}

/// A device option that is not runnable now but can be after downloading `resources`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Downloadable {
    pub device: Device,
    /// Option label as `select` builds it for the hypothetical install.
    pub label: String,
    pub resources: Vec<&'static Resource>,
}

impl Downloadable {
    pub fn size(&self) -> u64 {
        self.resources.iter().map(|r| r.size()).sum()
    }

    /// Any resource over the large-download threshold (needs `allow_large_downloads`).
    pub fn large(&self) -> bool {
        self.resources.iter().any(|r| r.is_large())
    }

    /// "will download ONNX Runtime CUDA/TensorRT 1.24.4 (281 MB), ... (2.1 GB total)".
    pub fn summary(&self) -> String {
        let list: Vec<String> = self.resources.iter().map(|r| r.describe()).collect();
        let mut s = format!("will download {}", list.join(", "));
        if self.resources.len() > 1 {
            s.push_str(&format!(" ({} total)", catalog::format_size(self.size())));
        }
        if self.large() {
            s.push_str("; needs allow_large_downloads");
        }
        s
    }
}

/// Device options that become runnable once their runtime is downloaded (the "downloadable"
/// state of `list-devices`, `/v1/devices` and the config dropdown). Pure.
///
/// `has_onnx`: as for `select::select` (true when listing options without a particular model).
pub fn downloadable_options(
    config: &Config,
    hw: &HardwareInfo,
    installed: &Installed,
    has_onnx: bool,
) -> Vec<Downloadable> {
    let r = Resolver {
        config,
        hw,
        installed,
        chosen: installed
            .ort_pinned
            .then(|| installed.active_flavor().unwrap_or(Flavor::Cpu)),
        out: Resolution {
            needs: Vec::new(),
            optional: Vec::new(),
            models: Vec::new(),
            ort_flavor: None,
            active_ort: installed.active_flavor(),
            ort_pinned: installed.ort_pinned,
            auto_download: config.auto_download,
            fetch: None,
        },
    };
    let (probe, _) = r.hypothetical_probe();
    let sel = select::select(hw, &probe, has_onnx);
    // Large downloads are offered too (flagged), so evaluate as if they were allowed.
    let all = Config {
        allow_large_downloads: true,
        ..config.clone()
    };
    let r = Resolver { config: &all, ..r };
    sel.options
        .iter()
        .filter(|o| o.runnable)
        .filter_map(|o| match r.check(o.spec, &sel) {
            Check::Ok(u) if !u.missing.is_empty() => Some(Downloadable {
                device: o.spec,
                label: o.label.clone(),
                resources: u.missing,
            }),
            _ => None,
        })
        .collect()
}

/// Add the downloadable options to `sel` (see [`downloadable_options`]); `auto` is unchanged.
pub fn annotate_selection(
    sel: &mut Selection,
    config: &Config,
    hw: &HardwareInfo,
    installed: &Installed,
    has_onnx: bool,
) {
    for d in downloadable_options(config, hw, installed, has_onnx) {
        sel.offer_download(
            d.device,
            &d.label,
            select::DownloadOffer {
                resources: d.resources.iter().map(|r| r.id.to_string()).collect(),
                size: d.size(),
                large: d.large(),
                summary: d.summary(),
            },
        );
    }
}

/// The option for `device`; a spec without an index (`ort:cuda`, `ort:directml`) matches the
/// first option of that runtime and target, as the backends default to the first device.
fn find_option<'a>(sel: &'a Selection, device: &Device) -> Option<&'a select::DeviceOption> {
    sel.option(device).or_else(|| {
        device.index.is_none().then(|| {
            sel.options
                .iter()
                .find(|o| o.spec.runtime == device.runtime && o.spec.target == device.target)
        })?
    })
}

/// Add `need`, merging with an existing need for the same resource.
fn push_need(list: &mut Vec<Need>, need: Need) {
    match list.iter_mut().find(|n| n.resource.id == need.resource.id) {
        Some(n) => {
            for m in need.blocking_models {
                if !n.blocking_models.contains(&m) {
                    n.blocking_models.push(m);
                }
            }
            n.after_restart |= need.after_restart;
            n.device = n.device.or(need.device);
            // The installed version cannot run one model's device: the need is no plain update.
            if n.unusable.is_none() {
                n.unusable = need.unusable;
            }
        }
        None => list.push(need),
    }
}

/// `path` is the model file an export of `res` writes (`yolo26s.onnx`; the on-demand export
/// makes no OpenVINO IR).
fn export_produces(res: &Resource, path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
        && catalog::export_model(&path.to_string_lossy()).is_some_and(|r| r.id == res.id)
}

/// Why a configured model file that is not downloadable is missing.
pub fn missing_model_message(path: &Path) -> String {
    missing_model_message_for(path, false)
}

/// [`missing_model_message`]; `outdated`: the file exists but is an older export / download of an
/// exportable model (see `export::is_outdated`).
fn missing_model_message_for(path: &Path, outdated: bool) -> String {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if let Some(r) = catalog::export_model(&stem).filter(|r| export_produces(r, path)) {
        super::export::needs_export_message(r, path, outdated)
    } else if let Some(r) = catalog::export_model(&stem) {
        format!(
            "model file {} not found; {} is not downloadable: export it on the Config page \
             (Resources, exported models; it writes {stem}.onnx, so point `path` at that) or with \
             scripts/export_model.py",
            path.display(),
            r.title
        )
    } else {
        format!(
            "model file {} not found and not in the download catalog (`list-models` shows \
             what can be downloaded)",
            path.display()
        )
    }
}

// ---------------------------------------------------------------------------------------------
// Installed-state detection (the only I/O in this module)
// ---------------------------------------------------------------------------------------------

/// Root that runtime resources install under: `download_dir`, else the exe dir.
pub fn download_root(config: &Config) -> PathBuf {
    config.data_root()
}

/// `dir` holds a completed install of resource `id`: the manager's `.installed.json` names it
/// and its files are intact, or (installs from before the manager) there is no manifest and a
/// `VERSION` file is present. A manifest that cannot be read (truncated, damaged) is a damaged
/// install, never a legacy one: the ONNX Runtime flavors' rule in [`detect_installed`].
fn installed_in(dir: &Path, id: &str) -> bool {
    intact_manifest(dir, id).is_some()
        || (!dir.join(super::manager::MANIFEST_FILE).exists()
            && dir.join(super::extract::VERSION_FILE).is_file())
}

/// The manifest of `id` in `dir`, when there is one and the files it lists are intact.
fn intact_manifest(dir: &Path, id: &str) -> Option<super::manager::Manifest> {
    let path = dir.join(super::manager::MANIFEST_FILE);
    super::manager::read_manifest(&path)
        .filter(|m| m.id == id && super::manager::install_damage(&path, dir).is_none())
}

/// The `VERSION` marker of an install directory, when present and non-empty.
fn version_file(dir: &Path) -> Option<String> {
    std::fs::read_to_string(dir.join(super::extract::VERSION_FILE))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn dir_non_empty(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|mut rd| rd.next().is_some())
}

/// Whether a system CUDA install (CUDA 12 runtime, cuBLAS, cuDNN 9 in the CUDA search
/// directories, `extra` first) makes the `cuda-libs` download unnecessary. Only asked with an
/// NVIDIA GPU (`nvidia`). A command that loads nothing (`list-resources`, `diagnostics`,
/// `setup-onnxruntime`; [`crate::backend::load_guard::uses_none`]) looks for the files; any
/// other process loads them ([`crate::backend::libs::system_cuda_present`], `extra` unused), so
/// a library that is there but does not load is not counted.
pub(crate) fn system_cuda(nvidia: bool, extra: &[&Path]) -> bool {
    if !nvidia {
        return false;
    }
    use crate::backend::load_guard::{Use, uses_none};
    if uses_none(&[Use::Runtime]) {
        crate::backend::libs::cuda_core_files_present(extra)
    } else {
        crate::backend::libs::system_cuda_present()
    }
}

/// Snapshot of what is installed under `root` (see [`download_root`]) for `config`.
/// `probe` is the live runtime probe of a running service, if any.
pub fn detect_installed(config: &Config, root: &Path, probe: Option<RuntimeProbe>) -> Installed {
    let mut out = Installed {
        probe,
        ..Installed::default()
    };

    // OpenVINO: our install, or a user-managed one in `openvino_dir`. The system's never counts: it
    // may be too old or not load. Where it does load, models run on it while ours is missing
    // (`registry::plan`).
    let ov_dir = root.join(crate::backend::libs::BUNDLED_DIR_NAME);
    let user_ov = config.usable_openvino_dir().is_some();
    if user_ov || installed_in(&ov_dir, catalog::OPENVINO_RUNTIME_ID) {
        out.resources
            .insert(catalog::OPENVINO_RUNTIME_ID.to_string());
    }
    // Its version only for our install: a user-managed one is never updated. Without
    // a manifest the `VERSION` file speaks for it; unreadable = unknown, never outdated.
    if !user_ov && out.has(catalog::OPENVINO_RUNTIME_ID) {
        record_versions(&mut out, &ov_dir, catalog::OPENVINO_RUNTIME_ID);
    }

    // ONNX Runtime: the library the loader would pick, plus per-flavor installs.
    let ort_root = root.join(crate::backend::libs::ORT_DIR_NAME);
    let env = std::env::var_os(crate::backend::libs::ENV_ORT_DYLIB_PATH)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    // A CUDA toolkit already on the library path makes the 1.8 GB download unnecessary.
    out.system_cuda = system_cuda(
        crate::backend::detect::hardware().has_vendor(GpuVendor::Nvidia),
        &[],
    );
    let lookup = crate::backend::libs::find_onnxruntime_from(
        config.onnxruntime_dir.as_deref(),
        env.as_deref(),
        &ort_root,
    );
    out.ort_pinned = lookup.source != crate::backend::libs::OrtSource::Root;
    if let Some(lib) = &lookup.library {
        let flavor = lib
            .parent()
            .and_then(crate::backend::libs::read_ort_flavor)
            .and_then(|f| Flavor::parse(&f))
            .unwrap_or(Flavor::Cpu);
        out.active_ort = Some(flavor);
        out.resources.insert(flavor.resource_id().to_string());
    }
    for f in Flavor::ALL {
        let dir = root.join(f.dest());
        let manifest = intact_manifest(&dir, f.resource_id());
        // A marker speaks for an install without a manifest; one with a damaged manifest is
        // damaged, even when the loader above still found a library in it.
        let has_manifest = dir.join(super::manager::MANIFEST_FILE).is_file();
        let by_marker = !has_manifest
            && crate::backend::libs::read_ort_flavor(&dir).as_deref() == Some(f.as_str());
        if has_manifest && manifest.is_none() && !out.ort_pinned {
            out.resources.remove(f.resource_id());
        }
        if manifest.is_some() || by_marker {
            out.resources.insert(f.resource_id().to_string());
            record_versions(&mut out, &dir, f.resource_id());
        }
    }
    let cuda_dir = root.join(catalog::CUDA_LIBS_DEST);
    let cuda_manifest = intact_manifest(&cuda_dir, catalog::CUDA_LIBS_ID);
    let cuda_unlisted =
        !cuda_dir.join(super::manager::MANIFEST_FILE).is_file() && dir_non_empty(&cuda_dir);
    if cuda_manifest.is_some() || cuda_unlisted {
        out.resources.insert(catalog::CUDA_LIBS_ID.to_string());
        record_versions(&mut out, &cuda_dir, catalog::CUDA_LIBS_ID);
    }

    // Model files, spelled as in the config. An exported model's file from another version (the
    // old RF-DETR large download) does not count: it needs an export.
    for m in config.enabled_models() {
        for p in model_files(m) {
            let abs = config.data_path(&p);
            if abs.is_file() && super::export::pending_export(&abs).is_none() {
                out.files.insert(p);
            }
        }
    }
    record_model_versions(&mut out, config);
    out
}

/// Versions of the runtime `id` installed in `dir`: the manifest's (else the `VERSION` file's),
/// and one downloaded for the next start ([`super::manager::staged_version`]).
fn record_versions(out: &mut Installed, dir: &Path, id: &str) {
    let version = intact_manifest(dir, id).map(|m| m.version).or_else(|| {
        (!dir.join(super::manager::MANIFEST_FILE).is_file())
            .then(|| version_file(dir))
            .flatten()
    });
    if let Some(v) = version {
        out.versions.insert(id.to_string(), v);
    }
    if let Some(v) = super::manager::staged_version(id, dir) {
        out.staged.insert(id.to_string(), v);
    }
}

/// Versions of catalog models from their manifests (`.<model>.installed.json`): per enabled
/// model, the one in its own folder ([`Installed::model_versions`], what the resolver updates),
/// and per resource the one in `models_dir` ([`Installed::versions`], for the Resources card and
/// `list-resources`). A model file without a manifest (placed by hand, or by an older release)
/// records nothing, so it is never replaced on a guess.
fn record_model_versions(out: &mut Installed, config: &Config) {
    let version_in = |res: &Resource, dir: &Path| {
        super::manager::read_manifest(&super::manager::manifest_path(res, dir))
            .filter(|m| m.id == res.id)
            .map(|m| m.version)
    };
    for m in config.enabled_models() {
        let Some(res) = catalog_model_for(m) else {
            continue;
        };
        let dir = config.data_path(m.path.parent().unwrap_or(Path::new("")));
        if let Some(v) = version_in(res, &dir) {
            out.model_versions.insert(m.path.clone(), v);
        }
    }
    let models_dir = config.data_path(&config.models_dir);
    for res in catalog::MODELS {
        if let Some(v) = version_in(res, &models_dir) {
            out.versions.insert(res.id.to_string(), v);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod install_damage_tests {
    use super::*;

    /// An install with one listed file; returns that file.
    fn install(dir: &Path, id: &str) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let file = dir.join("runtime.bin");
        std::fs::write(&file, b"library").unwrap();
        let manifest = serde_json::json!({
            "id": id, "version": "1", "sha256": [], "files": ["runtime.bin"],
        });
        std::fs::write(
            dir.join(super::super::manager::MANIFEST_FILE),
            manifest.to_string(),
        )
        .unwrap();
        file
    }

    /// The CPU / CoreML ONNX Runtime pins moved from the GitHub release archives to the
    /// `Microsoft.ML.OnnxRuntime` NuGet package of the same version: an install made from the old
    /// archive (its manifest records that archive's SHA-256) stays installed at the catalog's
    /// version, with no update offered, and the manager agrees. Only the id, the version and the
    /// listed files count, never the part hashes, so a change of source alone downloads nothing.
    #[test]
    fn a_same_version_install_from_the_old_archive_stays_current() {
        // SHA-256 of `onnxruntime-linux-x64-1.24.4.tgz`, the GitHub-era pin.
        const OLD_ARCHIVE: &str =
            "3a211fbea252c1e66290658f1b735b772056149f28321e71c308942cdb54b747";
        let root = crate::test_dirs::TempDir::new("resolve");
        let config = Config::default();
        let flavor = Flavor::Cpu;
        let res = catalog::onnxruntime("linux", "x86_64", flavor).unwrap();
        assert_ne!(res.parts[0].sha256, OLD_ARCHIVE, "the pin moved");
        let dir = root.join(flavor.dest());
        std::fs::create_dir_all(dir.join("licenses/onnxruntime")).unwrap();
        let files = [
            ("libonnxruntime.so.1.24.4", "library"),
            ("libonnxruntime_providers_shared.so", "shared"),
            ("licenses/onnxruntime/LICENSE", "MIT"),
            (
                super::super::extract::VERSION_FILE,
                catalog::ONNXRUNTIME_VERSION,
            ),
            (crate::backend::libs::ORT_FLAVOR_FILE, flavor.as_str()),
        ];
        for (f, text) in files {
            std::fs::write(dir.join(f), text).unwrap();
        }
        let sizes: serde_json::Map<String, serde_json::Value> = files
            .iter()
            .map(|(f, text)| (f.to_string(), text.len().into()))
            .collect();
        let manifest = serde_json::json!({
            "id": res.id, "version": res.version, "sha256": [OLD_ARCHIVE],
            "files": files.iter().map(|(f, _)| *f).collect::<Vec<_>>(), "sizes": sizes,
        });
        std::fs::write(
            dir.join(super::super::manager::MANIFEST_FILE),
            manifest.to_string(),
        )
        .unwrap();

        let found = detect_installed(&config, &root, None);
        assert!(found.resources.contains(res.id));
        assert_eq!(found.installed_version(res.id), Some(res.version));
        assert!(!found.outdated(res));
        assert!(super::super::manager::is_installed(res, &dir));
    }

    /// Antivirus or a user removed a runtime library and left the manifest: it is not installed,
    /// so the next provision downloads it again instead of reporting Installed.
    #[test]
    fn a_runtime_that_lost_a_file_is_not_installed() {
        let root = crate::test_dirs::TempDir::new("resolve");
        let config = Config::default();
        let flavor = Flavor::Cpu;
        let installs = [
            (
                root.join(crate::backend::libs::BUNDLED_DIR_NAME),
                catalog::OPENVINO_RUNTIME_ID,
            ),
            (root.join(flavor.dest()), flavor.resource_id()),
            (root.join(catalog::CUDA_LIBS_DEST), catalog::CUDA_LIBS_ID),
        ];
        let files: Vec<PathBuf> = installs.iter().map(|(d, id)| install(d, id)).collect();
        let found = detect_installed(&config, &root, None);
        for (_, id) in &installs {
            assert!(found.resources.contains(*id), "{id} intact");
        }
        for f in &files {
            std::fs::remove_file(f).unwrap();
        }
        let found = detect_installed(&config, &root, None);
        for (_, id) in &installs {
            assert!(!found.resources.contains(*id), "{id} lost its file");
        }
    }

    /// One rule for OpenVINO and an ONNX Runtime flavor (audit 2026-11, QA-019): a manifest cut
    /// short (a crash, a full disk) beside a `VERSION` file is a damaged install, not a legacy
    /// one; without any manifest the `VERSION` file still speaks for an install from before the
    /// manager.
    #[test]
    fn a_truncated_manifest_beside_version_is_not_installed() {
        let root = crate::test_dirs::TempDir::new("resolve");
        let config = Config::default();
        let flavor = Flavor::Cpu;
        let installs = [
            (
                root.join(crate::backend::libs::BUNDLED_DIR_NAME),
                catalog::OPENVINO_RUNTIME_ID,
            ),
            (root.join(flavor.dest()), flavor.resource_id()),
        ];
        for (dir, id) in &installs {
            install(dir, id);
            std::fs::write(dir.join("VERSION"), "1\n").unwrap();
            std::fs::write(
                dir.join(crate::backend::libs::ORT_FLAVOR_FILE),
                flavor.as_str(),
            )
            .unwrap();
            let manifest = dir.join(super::super::manager::MANIFEST_FILE);
            let bytes = std::fs::read(&manifest).unwrap();
            std::fs::write(&manifest, &bytes[..bytes.len() / 2]).unwrap();
        }
        let found = detect_installed(&config, &root, None);
        for (dir, id) in &installs {
            assert!(!found.resources.contains(*id), "{id}: damaged manifest");
            assert!(!installed_in(dir, id), "{id}");
        }
        // No manifest at all: the VERSION file (OpenVINO) or the flavor marker (ORT) speaks.
        for (dir, _) in &installs {
            std::fs::remove_file(dir.join(super::super::manager::MANIFEST_FILE)).unwrap();
        }
        let found = detect_installed(&config, &root, None);
        for (_, id) in &installs {
            assert!(found.resources.contains(*id), "{id}: legacy install");
        }
    }

    /// A flavor whose manifest names it but whose files went is never marked active.
    #[test]
    fn a_damaged_flavor_is_never_marked_active() {
        let root = crate::test_dirs::TempDir::new("resolve");
        let flavor = Flavor::Cpu;
        let dir = root.join(flavor.dest());
        let file = install(&dir, flavor.resource_id());
        let resolution = Resolution {
            needs: Vec::new(),
            optional: Vec::new(),
            models: Vec::new(),
            ort_flavor: Some(flavor),
            active_ort: None,
            ort_pinned: false,
            auto_download: true,
            fetch: None,
        };
        let ort_root = root.join(crate::backend::libs::ORT_DIR_NAME);
        std::fs::remove_file(&file).unwrap();
        assert_eq!(
            super::super::manager::apply_ort_activation(&resolution, &root).unwrap(),
            None
        );
        assert_eq!(crate::backend::libs::read_active_flavor(&ort_root), None);
        // Intact: marked.
        install(&dir, flavor.resource_id());
        assert_eq!(
            super::super::manager::apply_ort_activation(&resolution, &root).unwrap(),
            Some(flavor)
        );
        assert_eq!(
            crate::backend::libs::read_active_flavor(&ort_root).as_deref(),
            Some(flavor.as_str())
        );
    }
}
