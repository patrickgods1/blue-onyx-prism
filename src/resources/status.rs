//! What the web UI shows about resources (phase 7.5): the rows of `GET /v1/resources` and the
//! config page's Resources card. The actions on them live in [`super::actions`]:
//!
//! - **Download** queues the resource on the shared download manager. Resources over the
//!   large-download threshold need `confirm_large` (the button that shows the size supplies it)
//!   unless `allow_large_downloads` is set.
//! - **Remove** deletes an install we made (a `.installed.json` manifest names it, and its folder
//!   holds nothing else: `manager::exclusively_ours`; an install merged into a folder with other
//!   files is left for the user to tidy by hand). It refuses
//!   while the resource downloads, when this process or another has the runtime loaded (OpenVINO, the
//!   loaded ONNX Runtime flavor, preloaded CUDA libraries: "in use"; another process is noticed only
//!   by the removal, which takes `manager::ExclusiveUse`), when an enabled model of the config uses the
//!   model files, and when the model file is the user's own. Disabled config entries using them are
//!   dropped with them (`actions::Removed::config_entries`, saved by the server's config writer).
//!   A runtime's downloaded update waiting for the next start that loads it (`.<name>.pending`)
//!   is shown with its size ([`ResourceRow::pending_bytes`]) and removed with the install, or
//!   alone when the install it was meant for is gone.
//! - **Add to config** appends an installed catalog model to `models` with the same rules as
//!   `download-models --add-to-config`, or a model file found in `models_dir` that no config
//!   entry references (id `local:<file>`, see [`local_models`]).
//!
//! - **Export** (Ultralytics YOLO, RF-DETR L, DEIMv2; [`super::actions::export`]): queues a
//!   user-confirmed export on the [`super::export`] exporter (the toolchain download needs
//!   `confirm_large` unless `allow_large_downloads`); **Cancel** stops it. Remove deletes
//!   everything of that one export (`export::export_leftovers`: files, weights, work files, CoreML
//!   rewrites) but not a model or class file that is the user's own, nor a class file that another model
//!   needs, also when only leftovers are on disk; removing `tool:uv` removes the whole export toolchain
//!   (including the DEIMv2 source, which has no row of its own). Both removals are refused while an export runs, and
//!   while a training, import, auto-label or environment setup (this service's queue or a
//!   command in another process) holds `tools/.train.lock` or `tools/.model-export.lock`
//!   (`export::tools_in_use`, a look at the locks; the removal takes both,
//!   `export::hold_tools`).
//!
//! Rows carry a `group` ([`group_of`]) so the UI shows Runtimes, GPU libraries and Models
//! (by family) as separate tables ([`grouped`]).

use super::catalog::{self, Flavor, Platform, Resource, ResourceKind};
use super::export::{self, ExportState};
use super::manager::{self, State, Status};
use super::provision::{Loaded, Provision, Provisioner};
use super::resolve::{self, Installed, Resolution};
use crate::config::Config;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// What the HTTP layer of one generation knows about resources.
#[derive(Clone)]
pub struct ResourcesCtx {
    /// Owns the download manager for the whole run.
    pub provisioner: Arc<Provisioner>,
    /// This generation's plan (what models wait for).
    pub provision: Arc<Provision>,
    /// OpenVINO is loaded in this process (its files are in use).
    pub openvino_loaded: bool,
    /// ONNX Runtime flavor loaded in this process.
    pub ort_loaded: Option<Flavor>,
}

impl ResourcesCtx {
    /// The runtimes this process has loaded.
    pub(crate) fn loaded(&self) -> Loaded {
        Loaded {
            openvino: self.openvino_loaded,
            ort: self.ort_loaded,
            ort_held: self.ort_loaded.is_some() || crate::backend::held_onnxruntime().is_some(),
            cuda_libs: crate::backend::libs::cuda_libs_tried(),
        }
    }
}

impl std::fmt::Debug for ResourcesCtx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResourcesCtx")
            .field("openvino_loaded", &self.openvino_loaded)
            .field("ort_loaded", &self.ort_loaded)
            .finish_non_exhaustive()
    }
}

/// One resource as shown by `/v1/resources` and the Resources card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ResourceRow {
    pub id: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    /// `openvino-runtime`, `onnx-runtime`, `cuda-libs`, `model`.
    pub kind: &'static str,
    /// UI section: `runtimes`, `gpu-libraries`, `models-yolov5`, `models-rt-detr`,
    /// `models-d-fine`, `models-rf-detr` (see [`group_of`]).
    pub group: &'static str,
    pub version: &'static str,
    pub license: &'static str,
    pub size: u64,
    /// "29 MB".
    pub size_text: String,
    /// Over the large-download threshold (needs confirmation / `allow_large_downloads`).
    pub large: bool,
    /// [`RowState`], serialized `installed`, `downloading`, `needs-export`, ...
    pub state: RowState,
    /// Human-readable state, e.g. "downloading 42% (18/44 MB)".
    pub state_text: String,
    /// A download or an export in progress ([`RowState::is_busy`]).
    pub busy: bool,
    /// Download progress in percent while downloading.
    pub progress: Option<u8>,
    /// Last error of a failed download.
    pub error: Option<String>,
    /// Seconds until the next automatic retry of a failed download.
    pub retry_in: Option<u64>,
    /// Device options / model it provides (`ort:coreml`, `model:IPcam-general`).
    pub provides: Vec<String>,
    /// Enabled models that wait for it.
    pub blocking: Vec<String>,
    /// The ONNX Runtime flavor marked active (`active.txt`) or loaded.
    pub active: bool,
    /// Loaded by this process right now, ours (it cannot be removed then) or one of the user's.
    pub loaded: bool,
    /// Remove is possible now.
    pub removable: bool,
    /// Why Remove is not possible (when installed).
    pub remove_blocked: Option<String>,
    /// A model resource that can be appended to `models` (installed, not in the config yet).
    pub can_add_to_config: bool,
    /// Where it installs.
    pub target: String,
    /// Which buttons the UI shows: `download` (catalog downloads), `export` (exported models), `toolchain`
    /// (`tool:uv`: Remove deletes the whole export toolchain), `none` (not possible here).
    pub action: &'static str,
    /// A running export or download can be cancelled.
    pub cancellable: bool,
    /// Text of the confirmation before the action (exports: size and license).
    pub confirm: Option<String>,
    /// Second size line, e.g. "+ export toolchain ~350 MB (once)".
    pub size_note: Option<String>,
    /// Last lines of output of a running or failed export.
    pub log: Vec<String>,
    /// Installed in another version than the catalog's: the catalog version Download installs
    /// (the UI labels the button Update).
    pub update_available: Option<&'static str>,
    /// Bytes of a downloaded update of this runtime waiting beside it (`.<name>.pending`) for the
    /// next start that loads it; Remove deletes it with the install (also alone, when the install
    /// it was meant for is gone).
    pub pending_bytes: Option<u64>,
}

/// A row's state as `/v1/resources` and the Resources card (`data-state`, the JS) spell it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RowState {
    Installed,
    Downloading,
    Queued,
    Verifying,
    Extracting,
    Failed,
    /// An enabled model waits for it.
    Needed,
    /// An exportable model the config uses, not exported yet.
    NeedsExport,
    /// Needed by a better device, gated by `allow_large_downloads`.
    Optional,
    Available,
    /// An export on a platform where exports cannot run.
    Unavailable,
    Exporting,
}

impl RowState {
    /// Every state, for tests over all of them.
    #[cfg(test)]
    const ALL: [Self; 12] = [
        Self::Installed,
        Self::Downloading,
        Self::Queued,
        Self::Verifying,
        Self::Extracting,
        Self::Failed,
        Self::Needed,
        Self::NeedsExport,
        Self::Optional,
        Self::Available,
        Self::Unavailable,
        Self::Exporting,
    ];

    /// The serialized spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Installed => "installed",
            Self::Downloading => "downloading",
            Self::Queued => "queued",
            Self::Verifying => "verifying",
            Self::Extracting => "extracting",
            Self::Failed => "failed",
            Self::Needed => "needed",
            Self::NeedsExport => "needs-export",
            Self::Optional => "optional",
            Self::Available => "available",
            Self::Unavailable => "unavailable",
            Self::Exporting => "exporting",
        }
    }

    /// A download (queued, downloading, verifying, extracting) or an export (queued, running)
    /// in progress.
    pub fn is_busy(self) -> bool {
        matches!(
            self,
            Self::Downloading | Self::Queued | Self::Verifying | Self::Extracting | Self::Exporting
        )
    }
}

impl std::fmt::Display for RowState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The config page's template compares the state with its spelling (`r.state == "installed"`).
impl PartialEq<&str> for RowState {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl ResourceRow {
    /// The row of `r` with what every builder shares: its catalog facts and install folder;
    /// `available`, nothing in progress, nothing removable or to add, the Download action.
    fn base(r: &Resource, config: &Config) -> Self {
        Self {
            id: r.id,
            title: r.title,
            description: r.description,
            kind: kind_str(r.kind),
            group: group_of(r),
            version: r.version,
            license: r.license,
            size: r.size(),
            size_text: catalog::format_size(r.size()),
            large: false,
            state: RowState::Available,
            state_text: String::new(),
            busy: false,
            progress: None,
            error: None,
            retry_in: None,
            provides: r.provides.labels(),
            blocking: Vec::new(),
            active: false,
            loaded: false,
            removable: false,
            remove_blocked: None,
            can_add_to_config: false,
            target: target_dir(config, r).display().to_string(),
            action: "download",
            cancellable: false,
            confirm: None,
            size_note: None,
            log: Vec::new(),
            update_available: None,
            pending_bytes: None,
        }
    }
}

fn kind_str(k: ResourceKind) -> &'static str {
    match k {
        ResourceKind::OpenVinoRuntime => "openvino-runtime",
        ResourceKind::OnnxRuntime(_) => "onnx-runtime",
        ResourceKind::CudaLibs => "cuda-libs",
        ResourceKind::Model => "model",
        ResourceKind::BenchImages => "bench-images",
        ResourceKind::ExportModel => "export-model",
        ResourceKind::Tool => "tool",
    }
}

/// Group keys in display order with their titles.
pub const GROUPS: &[(&str, &str)] = &[
    ("runtimes", "Runtimes"),
    ("gpu-libraries", "GPU libraries"),
    ("models-yolov5", "Models \u{b7} YOLOv5 (IPcam and custom)"),
    ("models-rt-detr", "Models \u{b7} RT-DETRv2"),
    ("models-d-fine", "Models \u{b7} D-FINE"),
    ("models-rf-detr", "Models \u{b7} RF-DETR"),
    (
        "models-export",
        "Models \u{b7} exported on this machine (Ultralytics YOLO, RF-DETR L, DEIMv2)",
    ),
    ("bench-images", "Benchmark images"),
];

/// Group key of the local (unconfigured) model files.
pub const LOCAL_GROUP: &str = "local-models";

/// UI section of a resource: runtimes (OpenVINO, ONNX Runtime flavors incl. DirectML), GPU
/// libraries (NVIDIA CUDA/cuDNN), and models by family, keyed on the id prefix.
pub fn group_of(r: &Resource) -> &'static str {
    match r.kind {
        ResourceKind::OpenVinoRuntime | ResourceKind::OnnxRuntime(_) => "runtimes",
        ResourceKind::CudaLibs => "gpu-libraries",
        ResourceKind::Model => model_group(r.id),
        ResourceKind::BenchImages => "bench-images",
        ResourceKind::ExportModel | ResourceKind::Tool => EXPORT_GROUP,
    }
}

/// Group key of the exported models and their toolchain.
pub const EXPORT_GROUP: &str = "models-export";

fn model_group(id: &str) -> &'static str {
    let id = id.to_ascii_lowercase();
    let name = id.strip_prefix(catalog::MODEL_ID_PREFIX).unwrap_or(&id);
    if name.starts_with("rt-detr") {
        "models-rt-detr"
    } else if name.starts_with("dfine") {
        "models-d-fine"
    } else if name.starts_with("rfdetr") {
        "models-rf-detr"
    } else {
        "models-yolov5"
    }
}

/// Rows of one UI section.
#[derive(Debug, Clone)]
pub struct ResourceGroup {
    pub key: &'static str,
    pub title: &'static str,
    pub rows: Vec<ResourceRow>,
    /// The group starts open: a row needs attention (needed, installed, failed, busy, an
    /// update); groups of merely available downloads start collapsed.
    pub open: bool,
    /// Counts for the collapsed header ("7 resources · 1 needed · 2 installed").
    pub summary: String,
    /// One line for the whole group (the export toolchain cost, stated once).
    pub note: Option<String>,
}

/// A row the Resources card should not hide in a collapsed group.
fn wants_attention(r: &ResourceRow) -> bool {
    r.busy
        || r.update_available.is_some()
        || !r.blocking.is_empty()
        || !matches!(r.state, RowState::Available | RowState::Unavailable)
}

/// "7 resources · 1 needed · 2 installed · 1 failed".
fn group_summary(rows: &[ResourceRow]) -> String {
    let n = |f: &dyn Fn(&ResourceRow) -> bool| rows.iter().filter(|r| f(r)).count();
    let mut parts = vec![if rows.len() == 1 {
        "1 resource".to_string()
    } else {
        format!("{} resources", rows.len())
    }];
    for (count, what) in [
        (
            n(&|r| !r.busy && matches!(r.state, RowState::Needed | RowState::NeedsExport)),
            "needed",
        ),
        (n(&|r| r.busy), "in progress"),
        (n(&|r| r.state == RowState::Installed), "installed"),
        (n(&|r| r.update_available.is_some()), "update"),
        (n(&|r| r.state == RowState::Failed), "failed"),
    ] {
        if count > 0 {
            parts.push(format!("{count} {what}"));
        }
    }
    parts.join(" \u{b7} ")
}

/// Split `rows` into the non-empty [`GROUPS`], in display order. `export_note` is the line of
/// the export group (see [`export_group_note`]).
pub fn grouped(rows: Vec<ResourceRow>, export_note: Option<String>) -> Vec<ResourceGroup> {
    let mut out: Vec<ResourceGroup> = GROUPS
        .iter()
        .map(|&(key, title)| ResourceGroup {
            key,
            title,
            rows: Vec::new(),
            open: false,
            summary: String::new(),
            note: None,
        })
        .collect();
    for r in rows {
        if let Some(g) = out.iter_mut().find(|g| g.key == r.group) {
            g.rows.push(r);
        }
    }
    out.retain(|g| !g.rows.is_empty());
    for g in &mut out {
        g.open = g.rows.iter().any(wants_attention);
        g.summary = group_summary(&g.rows);
        if g.key == EXPORT_GROUP {
            g.note = export_note.clone();
        }
    }
    out
}

/// The export group's line: what the export toolchain costs (once), or that it is installed;
/// None where exports cannot run (the rows say why).
pub fn export_group_note(config: &Config) -> Option<String> {
    let platform = Platform::current();
    if export::unsupported_reason(platform.os, platform.arch).is_some() {
        return None;
    }
    let paths = export::Paths::for_config(config);
    Some(export_note_text(
        export::toolchain_state(&paths, platform).ready(),
        toolchain_cost(platform).as_deref(),
    ))
}

fn export_note_text(toolchain_ready: bool, cost: Option<&str>) -> String {
    if toolchain_ready {
        "Export toolchain installed: an export downloads only the model's weights (the size shown)."
            .to_string()
    } else {
        format!(
            "The first export also sets up the export toolchain once ({}); later exports download \
             only the model's weights (the size shown).",
            cost.unwrap_or("large")
        )
    }
}

/// Id prefix of local model files (`local:yolo26s.onnx`).
pub const LOCAL_ID_PREFIX: &str = "local:";

/// A model file in `models_dir` that no config entry references and that is not a catalog
/// download (those have their own rows).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LocalModel {
    /// `local:<file name>`.
    pub id: String,
    /// File name, e.g. `yolo26s.onnx` (the `.onnx` when both formats exist).
    pub file: String,
    /// Model name it gets when added (the file stem).
    pub name: String,
    /// `onnx` or `openvino-ir`.
    pub format: &'static str,
    /// The other format of the same stem when both exist (`yolo26s.xml`).
    pub also: Option<String>,
    pub size: u64,
    pub size_text: String,
    /// `rfdetr` when a record beside the file says a trained one ([`crate::model::record`]), else
    /// `auto` (picked when it loads).
    pub family: &'static str,
    /// Full path.
    pub path: String,
    /// What it can run on.
    pub note: &'static str,
    pub group: &'static str,
}

pub(super) fn model_ext(p: &Path) -> Option<&'static str> {
    match p
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("onnx") => Some("onnx"),
        Some("xml") => Some("xml"),
        _ => None,
    }
}

pub(super) fn same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

/// Model files (`.onnx`, `.xml`) in `models_dir` not referenced by any config entry (by stem:
/// a configured `x.xml` hides `x.onnx` too) and not part of a catalog resource. When both
/// `x.xml` and `x.onnx` exist, the `.onnx` is offered (it runs on both runtimes and CoreML).
pub fn local_models(ctx: Option<&ResourcesCtx>, config: &Config) -> Vec<LocalModel> {
    let dir = config.data_path(&config.models_dir);
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let catalog_files = catalog_model_files(ctx);
    let configured: Vec<PathBuf> = config
        .models
        .iter()
        .map(|m| config.data_path(&m.path))
        .collect();
    // stem -> (onnx, xml)
    let mut stems: std::collections::BTreeMap<String, (Option<PathBuf>, Option<PathBuf>)> =
        Default::default();
    for e in rd.flatten() {
        let p = e.path();
        if !p.is_file() {
            continue;
        }
        let Some(ext) = model_ext(&p) else { continue };
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()).map(str::to_string) else {
            continue;
        };
        let slot = stems.entry(stem).or_default();
        if ext == "onnx" {
            slot.0 = Some(p);
        } else {
            slot.1 = Some(p);
        }
    }
    let mut out = Vec::new();
    for (stem, (onnx, xml)) in stems {
        let files: Vec<&PathBuf> = onnx.iter().chain(xml.iter()).collect();
        let is_catalog = files.iter().any(|f| {
            f.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| catalog_files.contains(&n.to_ascii_lowercase()))
        });
        let is_configured = files
            .iter()
            .any(|f| configured.iter().any(|c| same_file(c, f)));
        if is_catalog || is_configured {
            continue;
        }
        let (main, other) = match (&onnx, &xml) {
            (Some(o), x) => (o, x.as_ref()),
            (None, Some(x)) => (x, None),
            (None, None) => continue,
        };
        let file = main
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let is_onnx = model_ext(main) == Some("onnx");
        let mut size = std::fs::metadata(main).map_or(0, |m| m.len());
        if !is_onnx {
            size += std::fs::metadata(main.with_extension("bin")).map_or(0, |m| m.len());
        }
        out.push(LocalModel {
            id: format!("{LOCAL_ID_PREFIX}{file}"),
            name: stem,
            format: if is_onnx { "onnx" } else { "openvino-ir" },
            also: other.and_then(|o| o.file_name().map(|n| n.to_string_lossy().to_string())),
            size,
            size_text: catalog::format_size(size),
            // Read for each page: a damaged record is logged when the model loads.
            family: if crate::model::record::trained_rfdetr(main).0 {
                "rfdetr"
            } else {
                "auto"
            },
            path: main.display().to_string(),
            note: if is_onnx {
                "ONNX: runs on OpenVINO and ONNX Runtime (CoreML, CUDA, DirectML, CPU)"
            } else {
                "OpenVINO IR: OpenVINO devices only (export the .onnx for ONNX Runtime / CoreML)"
            },
            group: LOCAL_GROUP,
            file,
        });
    }
    out
}

/// Lowercase file names of catalog downloads and exports (their Resources rows manage them).
pub(super) fn catalog_model_files(ctx: Option<&ResourcesCtx>) -> Vec<String> {
    platform_resources(ctx)
        .into_iter()
        .chain(catalog::MODELS.iter())
        .filter(|r| r.kind == ResourceKind::Model)
        .flat_map(|r| r.parts.iter().map(|p| p.file_name.to_ascii_lowercase()))
        // Exported models have their own rows (with Add to config).
        .chain(
            catalog::EXPORT_MODELS
                .iter()
                .filter_map(catalog::export_files)
                .map(|(onnx, _)| onnx),
        )
        .collect()
}

/// Every resource of this platform, plus the provisioner's extra (test) models.
pub fn platform_resources(ctx: Option<&ResourcesCtx>) -> Vec<&'static Resource> {
    let hw = crate::backend::detect::hardware();
    let mut out: Vec<&'static Resource> = ctx
        .map(|c| c.provisioner.extra_models().to_vec())
        .unwrap_or_default();
    out.extend(catalog::for_platform(&hw.os, &hw.arch));
    out
}

/// Find a resource by id (case-insensitive) among [`platform_resources`].
pub fn find(ctx: Option<&ResourcesCtx>, id: &str) -> Option<&'static Resource> {
    let id = id.trim();
    platform_resources(ctx)
        .into_iter()
        .find(|r| r.id.eq_ignore_ascii_case(id))
        .or_else(|| catalog::bench_alias(id))
}

/// Install directory of `res` for `config`: models in `models_dir`, runtimes under the data
/// root.
pub fn target_dir(config: &Config, res: &Resource) -> PathBuf {
    match res.kind {
        ResourceKind::Model | ResourceKind::ExportModel => config.data_path(&config.models_dir),
        _ => config.data_root().join(res.dest),
    }
}

pub(super) fn installed_snapshot(ctx: Option<&ResourcesCtx>, config: &Config) -> Installed {
    let mut installed = resolve::detect_installed(config, &config.data_root(), None);
    if let Some(c) = ctx {
        installed.extra_models = c.provisioner.extra_models().to_vec();
        if c.ort_loaded.is_some() {
            installed.active_ort = c.ort_loaded;
        }
    }
    installed
}

pub(super) fn model_installed(res: &Resource, dir: &Path) -> bool {
    manager::is_installed(res, dir) || res.parts.iter().all(|p| dir.join(p.file_name).is_file())
}

/// The user's own model in `dir` that has the name of the catalog model `res` and lacks its class
/// file, so `res` is not installed ([`model_installed`]) and a download of it is refused.
pub(super) fn own_model(res: &Resource, dir: &Path) -> Option<PathBuf> {
    let part = res
        .parts
        .first()
        .filter(|_| res.kind == ResourceKind::Model)?;
    let file = dir.join(part.file_name);
    (!model_installed(res, dir) && manager::is_own_model(res, dir, &file)).then_some(file)
}

/// The model file in `dir` under the name of the catalog model or export `res`, when its size says that it
/// is the user's own, or no manifest tells of an export. A manifest without sizes (of a download before
/// 0.3.0, of an export before 0.3.1) cannot tell: there, as for a file of the catalog's size, only the hash
/// does, which `actions::remove` asks and no page.
pub(super) fn own_by_size(res: &Resource, dir: &Path) -> Option<PathBuf> {
    let (name, _) = manager::model_file(res)?;
    let file = dir.join(&name);
    let cannot_tell = manager::only_hash_tells(res, dir, &name);
    (!cannot_tell && manager::is_own_model(res, dir, &file)).then_some(file)
}

/// What the row of a catalog model or export `res`, and Remove (`stays`: ", and stays"), say of a file
/// under its name that we neither downloaded nor exported.
pub(super) fn own_file(res: &Resource, file: &Path, stays: &str) -> String {
    format!(
        "{} is your own file, or a damaged {}{stays}; delete it by hand if you do not need it",
        file.display(),
        manager::how(res)
    )
}

/// How to remove a runtime this server holds: every start loads what is installed, whichever models are
/// enabled, so nothing pressed on a page lets go of it.
pub(super) fn remove_by_hand(dir: &Path) -> String {
    format!(
        "stop the service, delete the folder {} by hand, and start it again",
        dir.display()
    )
}

pub(super) fn is_installed(res: &Resource, installed: &Installed, config: &Config) -> bool {
    match res.kind {
        ResourceKind::Model => model_installed(res, &target_dir(config, res)),
        ResourceKind::ExportModel => export::is_exported(res, &target_dir(config, res)),
        ResourceKind::BenchImages | ResourceKind::Tool => {
            manager::is_installed(res, &target_dir(config, res))
        }
        _ => installed.has(res.id),
    }
}

/// The model files of `res` in the models directory (exports: the `.onnx` and `.yaml` they write).
pub(super) fn model_paths(res: &Resource, config: &Config) -> Vec<PathBuf> {
    let dir = target_dir(config, res);
    match catalog::export_files(res) {
        Some((onnx, yaml)) => vec![dir.join(onnx), dir.join(yaml)],
        None => res.parts.iter().map(|p| dir.join(p.file_name)).collect(),
    }
}

/// Our install of `res` and nothing else ([`manager::exclusively_ours`], the rule the download
/// manager replaces a directory by), so Remove may delete the whole directory; for a runtime also
/// a downloaded update of ours waiting beside a missing install ([`pending_update`]). An install
/// merged into a directory that holds other files is not (QA-025): Remove would delete them.
fn ours(res: &Resource, config: &Config) -> bool {
    let dir = target_dir(config, res);
    manager::exclusively_ours(&dir, res.id)
        || (std::fs::symlink_metadata(&dir).is_err() && pending_update(res, config).is_some())
}

/// Why Remove leaves `res` alone when it is not [`ours`]: user-managed, or our files sharing a
/// directory with others.
fn not_ours_reason(res: &Resource, config: &Config) -> String {
    let dir = target_dir(config, res);
    if manager::read_manifest(&manager::manifest_path(res, &dir)).is_some_and(|m| m.id == res.id) {
        format!(
            "{} also holds files Blue Onyx Prism did not install, so it is not removed as a \
             whole; delete what you no longer need by hand",
            dir.display()
        )
    } else {
        "not installed by Blue Onyx Prism (user-managed); remove it by hand".into()
    }
}

/// The downloaded update of the runtime `res` waiting beside its install for the next start
/// that loads it (`manager::pending_dir`, its manifest names `res`), with its size on disk.
pub(super) fn pending_update(res: &Resource, config: &Config) -> Option<(PathBuf, u64)> {
    if !res.kind.is_runtime() {
        return None;
    }
    let p = manager::pending_dir(&target_dir(config, res)).filter(|p| p.is_dir())?;
    manager::read_manifest(&p.join(manager::MANIFEST_FILE)).filter(|m| m.id == res.id)?;
    let bytes = crate::storage::size_of(&p);
    Some((p, bytes))
}

/// Config models (enabled or not) whose file is part of `res`, as `(name, enabled)` in config order.
/// Compared while the files exist ([`same_file`] also matches another spelling of the same file).
pub(super) fn config_entries_using(res: &Resource, config: &Config) -> Vec<(String, bool)> {
    if !res.kind.is_model() {
        return Vec::new();
    }
    let files = model_paths(res, config);
    config
        .models
        .iter()
        .filter(|m| {
            let p = config.data_path(&m.path);
            files.iter().any(|f| same_file(f, &p))
        })
        .map(|m| (m.effective_name(), m.enabled))
        .collect()
}

/// Enabled config models whose file is part of `res` ([`config_entries_using`]).
fn models_using(res: &Resource, config: &Config) -> Vec<String> {
    config_entries_using(res, config)
        .into_iter()
        .filter(|(_, enabled)| *enabled)
        .map(|(n, _)| n)
        .collect()
}

/// `file` is in the folder `dir`, in any spelling of the two; as written too, as a file that is gone has
/// no canonical path.
pub(crate) fn is_inside(file: &Path, dir: &Path) -> bool {
    let real = file.canonicalize().ok().zip(dir.canonicalize().ok());
    file.starts_with(dir) || real.is_some_and(|(file, dir)| file.starts_with(dir))
}

/// Why `res` cannot be removed right now (None = it can).
pub(super) fn remove_blocked(
    ctx: Option<&ResourcesCtx>,
    res: &Resource,
    config: &Config,
    status: Option<&Status>,
) -> Option<String> {
    if status.is_some_and(|s| !s.state.is_final()) {
        return Some("downloading; wait until it finishes".into());
    }
    let restart = || {
        let by_hand = remove_by_hand(&target_dir(config, res));
        Some(format!("in use: loaded by this server; {by_hand}"))
    };
    // The loaded library is ours: not the user's (`openvino_dir`, a variable) or the system's. So is one
    // that this process marked in use, as at a restart of the server beside a loaded one: the mark stays.
    let ours_loaded = |lib: Option<PathBuf>| {
        let dir = target_dir(config, res);
        lib.is_none_or(|lib| is_inside(&lib, &dir)) || manager::loaded_here(&dir)
    };
    let exporting = ctx
        .and_then(|c| c.provisioner.exporter())
        .is_some_and(|e| e.busy());
    match res.kind {
        ResourceKind::Tool if exporting => {
            return Some("an export is running; cancel it or wait until it finishes".into());
        }
        // A training, import, auto-label or environment setup (this service's queue or a
        // command in another process) holds a tool lock: `tools/python` is its interpreter.
        ResourceKind::Tool => {
            if let Some(why) = export::tools_in_use(&export::Paths::for_config(config)) {
                return Some(why);
            }
        }
        ResourceKind::ExportModel
            if ctx
                .and_then(|c| c.provisioner.exporter())
                .and_then(|e| e.status(res.id))
                .is_some_and(|s| s.state.is_busy()) =>
        {
            return Some("being exported; cancel it first".into());
        }
        ResourceKind::Model | ResourceKind::ExportModel => {
            if let Some(own) = own_by_size(res, &target_dir(config, res)) {
                return Some(own_file(res, &own, ""));
            }
            let users = models_using(res, config);
            if !users.is_empty() {
                return Some(format!(
                    "used by enabled model(s) {}; disable them first",
                    users.join(", ")
                ));
            }
            // An export or a training may read its weights.
            if res.kind == ResourceKind::ExportModel
                && let Some(why) = export::tools_in_use(&export::Paths::for_config(config))
            {
                return Some(why);
            }
        }
        ResourceKind::OpenVinoRuntime
            if ctx.is_some_and(|c| c.openvino_loaded)
                && ours_loaded(crate::backend::libs::loaded_openvino_c()) =>
        {
            return restart();
        }
        ResourceKind::OnnxRuntime(f)
            if ctx.is_some_and(|c| c.ort_loaded == Some(f))
                && ours_loaded(crate::backend::held_onnxruntime()) =>
        {
            return restart();
        }
        ResourceKind::CudaLibs
            if crate::backend::libs::cuda_libs_preloaded()
                .is_some_and(|d| d == target_dir(config, res)) =>
        {
            return restart();
        }
        _ => {}
    }
    if !res.kind.is_model() && res.kind != ResourceKind::Tool && !ours(res, config) {
        return Some(not_ours_reason(res, config));
    }
    None
}

/// The latest manager status for resource `id` (any target).
pub(super) fn status_of<'a>(statuses: &'a [Status], id: &str) -> Option<&'a Status> {
    // Prefer an active job over a finished one.
    statuses
        .iter()
        .filter(|s| s.id == id)
        .min_by_key(|s| s.state.is_final())
}

/// Rows for `/v1/resources` and the Resources card.
pub fn rows(ctx: Option<&ResourcesCtx>, config: &Config) -> Vec<ResourceRow> {
    let statuses: Vec<Status> = ctx
        .and_then(|c| c.provisioner.manager())
        .map(|m| m.statuses())
        .unwrap_or_default();
    let installed = installed_snapshot(ctx, config);
    let res: Resolution = resolve::needed_here(config, &installed);
    // Once per call, not per export row (RS-14).
    let platform = Platform::current();
    let paths = export::Paths::for_config(config);
    let export_env = ExportEnv {
        toolchain: export::toolchain_state(&paths, platform),
        unsupported: export::unsupported_reason(platform.os, platform.arch),
        paths,
        platform,
    };
    let ort_root = config.data_root().join(crate::backend::libs::ORT_DIR_NAME);
    let active_flavor = crate::backend::libs::read_active_flavor(&ort_root);
    let configured: Vec<PathBuf> = config
        .models
        .iter()
        .map(|m| config.data_path(&m.path))
        .collect();

    let env = DownloadEnv {
        statuses: &statuses,
        installed: &installed,
        resolution: &res,
        active_flavor: active_flavor.as_deref(),
        configured: &configured,
    };
    platform_resources(ctx)
        .into_iter()
        // The DEIMv2 source and the Windows Visual C++ runtime are part of the export toolchain
        // (the `tool:uv` row).
        .filter(|r| r.id != catalog::DEIMV2_SRC_ID && r.id != catalog::VC_RUNTIME_ID)
        .map(|r| {
            if matches!(r.kind, ResourceKind::ExportModel | ResourceKind::Tool) {
                return export_row(ctx, config, r, &res, &statuses, &configured, &export_env);
            }
            download_row(ctx, config, r, &env)
        })
        .collect()
}

/// What every download row shares, computed once per [`rows`] call.
struct DownloadEnv<'a> {
    statuses: &'a [Status],
    installed: &'a Installed,
    resolution: &'a Resolution,
    /// The ONNX Runtime flavor `active.txt` names.
    active_flavor: Option<&'a str>,
    /// The resolved paths of the config's model entries.
    configured: &'a [PathBuf],
}

/// The state of a download row from the manager's state and what is on disk, with the
/// progress, error and seconds to the next retry it shows. `update`: installed in another
/// version than the catalog's (a failed update shows as failed: the installed one still works).
fn download_state(
    status: Option<&State>,
    on_disk: bool,
    update: bool,
    needed: bool,
    optional: bool,
) -> (RowState, Option<u8>, Option<String>, Option<u64>) {
    match status {
        Some(State::Downloading { bytes, total }) => (
            RowState::Downloading,
            Some(super::manager::percent(*bytes, *total)),
            None,
            None,
        ),
        Some(State::Queued) => (RowState::Queued, None, None, None),
        Some(State::Verifying) => (RowState::Verifying, None, None, None),
        Some(State::Extracting) => (RowState::Extracting, None, None, None),
        // A failed update shows too: the installed version still works.
        Some(State::Failed {
            error, retry_at, ..
        }) if !on_disk || update => (
            RowState::Failed,
            None,
            Some(error.clone()),
            super::manager::retry_in(*retry_at),
        ),
        _ if on_disk => (RowState::Installed, None, None, None),
        _ if needed => (RowState::Needed, None, None, None),
        _ if optional => (RowState::Optional, None, None, None),
        _ => (RowState::Available, None, None, None),
    }
}

/// The row of a catalog download (runtimes, GPU libraries, models, benchmark images).
fn download_row(
    ctx: Option<&ResourcesCtx>,
    config: &Config,
    r: &'static Resource,
    env: &DownloadEnv<'_>,
) -> ResourceRow {
    let (statuses, installed, res) = (env.statuses, env.installed, env.resolution);
    let status = status_of(statuses, r.id);
    let on_disk = is_installed(r, installed, config);
    let update = on_disk && installed.outdated(r);
    // The catalog's version is downloaded and waits for the next start.
    let staged = on_disk && installed.update_staged(r);
    let pending = pending_update(r, config);
    let need = res.needs.iter().find(|n| n.id() == r.id);
    let optional = res.optional.iter().any(|n| n.id() == r.id);
    let (state, progress, error, retry_in) = download_state(
        status.map(|s| &s.state),
        on_disk,
        update,
        need.is_some(),
        optional,
    );
    let dir = target_dir(config, r);
    // Under the catalog model's name, so there is nothing to download: `actions::download` refuses.
    let own = own_model(r, &dir).filter(|_| state == RowState::Available);
    let state = own.as_ref().map_or(state, |_| RowState::Installed);
    let flavor = r.flavor();
    let loaded = match r.kind {
        ResourceKind::OpenVinoRuntime => on_disk && ctx.is_some_and(|c| c.openvino_loaded),
        ResourceKind::OnnxRuntime(f) => ctx.is_some_and(|c| c.ort_loaded == Some(f)),
        ResourceKind::CudaLibs => crate::backend::libs::cuda_libs_preloaded().is_some(),
        ResourceKind::Model
        | ResourceKind::BenchImages
        | ResourceKind::ExportModel
        | ResourceKind::Tool => false,
    };
    let state_text = match (status, state) {
        (
            Some(s),
            RowState::Downloading
            | RowState::Queued
            | RowState::Verifying
            | RowState::Extracting
            | RowState::Failed,
        ) => s.state.describe(),
        (_, RowState::Needed) => format!(
            "needed: {}",
            need.map_or(String::new(), |n| n.reason.clone())
        ),
        (_, RowState::Optional) => "would enable a better device (large download)".into(),
        (_, RowState::Installed) if update => format!(
            "installed {}; {} available (Update replaces it{})",
            installed.installed_version(r.id).unwrap_or("?"),
            r.version,
            update_note(r, need, loaded)
        ),
        (_, RowState::Installed) if staged => format!(
            "installed {}; {} is downloaded ({}); {} to use it (Delete files… deletes both)",
            installed.installed_version(r.id).unwrap_or("?"),
            r.version,
            catalog::format_size(pending.as_ref().map_or(0, |(_, b)| *b)),
            manager::next_start()
        ),
        (_, s) => s.as_str().to_string(),
    };
    let state_text = own.map_or(state_text, |own| resolve::own_model_note(&own));
    let waits =
        !on_disk && pending.is_some() && manager::waits_for_next_start(r, &target_dir(config, r));
    // Not in an elevated server: it never puts one in place, so there it can still be deleted.
    let repair = waits && !crate::backend::load_guard::checks_folders();
    let state_text = if waits {
        format!(
            "downloaded, but the old, damaged copy is still in place; {} to use it",
            manager::next_start()
        )
    } else {
        with_pending(state_text, pending.as_ref(), on_disk, staged)
    };
    // A pending update alone can be removed too (RA resources-11).
    let present = on_disk || pending.is_some();
    let blocked = if repair {
        Some("the repaired copy is put in place at the next start".into())
    } else if present {
        remove_blocked(ctx, r, config, status)
    } else {
        Some("not installed".into())
    };
    let can_add = r.kind == ResourceKind::Model
        && on_disk
        && !r.parts.iter().any(|p| {
            env.configured
                .contains(&target_dir(config, r).join(p.file_name))
        });
    ResourceRow {
        large: r.is_large(),
        state,
        state_text,
        busy: state.is_busy(),
        progress,
        error,
        retry_in,
        blocking: need.map(|n| n.blocking_models.clone()).unwrap_or_default(),
        active: flavor.is_some()
            && (flavor.map(|f| f.as_str()) == env.active_flavor
                || flavor == ctx.and_then(|c| c.ort_loaded)),
        loaded,
        removable: present && blocked.is_none(),
        remove_blocked: if present { blocked } else { None },
        can_add_to_config: can_add,
        confirm: r.is_large().then(|| {
            format!(
                "{} is {} ({}). Download it?",
                r.title,
                catalog::format_size(r.size()),
                r.license
            )
        }),
        update_available: update.then_some(r.version),
        pending_bytes: pending.as_ref().map(|(_, b)| *b),
        ..ResourceRow::base(r, config)
    }
}

/// `state_text` with the downloaded update waiting beside the install (`pending`: folder, bytes)
/// when the text does not tell of it already (`staged`: it is the catalog's version, which the
/// installed state's text names).
fn with_pending(
    state_text: String,
    pending: Option<&(PathBuf, u64)>,
    on_disk: bool,
    staged: bool,
) -> String {
    match pending {
        Some((p, bytes)) if !on_disk => format!(
            "{state_text}; a downloaded update ({}) waits in {} for an install that is gone; \
             Delete files… deletes it",
            catalog::format_size(*bytes),
            p.display()
        ),
        Some((p, bytes)) if !staged => format!(
            "{state_text}; an earlier downloaded update ({}) waits in {} (Delete files… deletes both)",
            catalog::format_size(*bytes),
            p.display()
        ),
        _ => state_text,
    }
}

/// The tail of an "update available" state: why the installed version cannot run here
/// ([`resolve::Need::unusable`]), who waits for it and when it is used.
fn update_note(r: &Resource, need: Option<&resolve::Need>, loaded: bool) -> String {
    let cannot = need
        .and_then(|n| n.unusable.as_deref())
        .map_or(String::new(), |why| format!("; cannot run here: {why}"));
    format!("{cannot}{}", update_tail(r, need, loaded))
}

/// [`update_note`] without the reason: who waits for the update and when it is used.
fn update_tail(r: &Resource, need: Option<&resolve::Need>, loaded: bool) -> String {
    let when = if r.kind == ResourceKind::Model {
        "used the next time the model loads"
    } else {
        "used at the next start"
    };
    let later = loaded || need.is_some_and(|n| n.after_restart);
    match need.map(|n| n.blocking_models.as_slice()) {
        Some(models) if !models.is_empty() && later => {
            format!("; needed by {}, {when}", models.join(", "))
        }
        Some(models) if !models.is_empty() => format!("; needed by {}", models.join(", ")),
        _ if later => format!("; {when}"),
        _ => String::new(),
    }
}

/// "~350 MB download, ~1.1 GB on disk".
pub(super) fn toolchain_cost(p: Platform) -> Option<String> {
    catalog::toolchain_estimate(p.os, p.arch).map(|e| {
        format!(
            "~{} download, ~{} on disk",
            catalog::format_size(e.download),
            catalog::format_size(e.disk)
        )
    })
}

/// Confirmation text before exporting `res`.
pub fn export_confirm(res: &Resource, toolchain_ready: bool, p: Platform) -> String {
    let recipe = catalog::export_recipe(res);
    let extra: u64 = catalog::export_extras(res).iter().map(|r| r.size()).sum();
    let size = catalog::format_size(res.size() + extra);
    let what = if toolchain_ready {
        format!("Downloads the {} weights ({size}).", res.title)
    } else {
        format!(
            "Sets up the export toolchain once (uv, Python 3.13, PyTorch CPU, Ultralytics and \
             transformers: {}) and downloads the {} weights ({size}).",
            toolchain_cost(p).unwrap_or_else(|| "large".into()),
            res.title,
        )
    };
    format!(
        "Export {}? {what} It runs {} locally (a few minutes). {}",
        res.title,
        recipe.map_or("the exporter", |r| r.exporter()),
        recipe.map_or("", |r| r.notice())
    )
}

/// What every export row shares, computed once per [`rows`] call.
struct ExportEnv {
    platform: Platform,
    paths: export::Paths,
    toolchain: export::ToolchainState,
    unsupported: Option<String>,
}

/// Rows of the export group: exportable models and the `tool:uv` toolchain row.
fn export_row(
    ctx: Option<&ResourcesCtx>,
    config: &Config,
    r: &'static Resource,
    resolution: &Resolution,
    statuses: &[Status],
    configured: &[PathBuf],
    env: &ExportEnv,
) -> ResourceRow {
    let platform = env.platform;
    let paths = &env.paths;
    let toolchain = &env.toolchain;
    let unsupported = env.unsupported.clone();
    let exporter = ctx.and_then(|c| c.provisioner.exporter());
    let mut row = ResourceRow {
        action: if unsupported.is_some() {
            "none"
        } else if r.kind == ResourceKind::Tool {
            "toolchain"
        } else {
            "export"
        },
        ..ResourceRow::base(r, config)
    };
    if r.kind == ResourceKind::Tool {
        let dl = status_of(statuses, r.id).filter(|s| !s.state.is_final());
        row.target = paths.tools.display().to_string();
        row.size_note = toolchain_cost(platform).map(|c| format!("with Python env: {c}"));
        if let Some(s) = dl {
            row.state = RowState::Downloading;
            row.busy = true;
            row.state_text = s.state.describe();
            if let State::Downloading { bytes, total } = s.state {
                row.progress = Some(super::manager::percent(bytes, total));
            }
        } else if toolchain.present {
            row.state = RowState::Installed;
            row.state_text = match (toolchain.uv, toolchain.env_ready) {
                (true, true) => format!(
                    "installed: uv {}, Python {} environment in {}",
                    catalog::UV_VERSION,
                    export::PYTHON_VERSION,
                    paths.env.display()
                ),
                (true, false) => {
                    "uv installed; the Python environment is set up by the first export".into()
                }
                _ => "partly installed (an export was interrupted); the next export completes it"
                    .into(),
            };
            let blocked = remove_blocked(ctx, r, config, None);
            row.removable = blocked.is_none();
            row.remove_blocked = blocked;
            row.confirm = Some(format!(
                "Remove the model export toolchain ({})? Exported models stay; a later export \
                 downloads it again.",
                paths.tools.display()
            ));
        } else {
            row.state_text = "not installed; the first model export downloads it".into();
        }
        if let Some(why) = unsupported {
            row.state_text = why;
        }
        return row;
    }

    // An exportable model.
    let on_disk = export::is_exported(r, &target_dir(config, r));
    let st = exporter.as_ref().and_then(|e| e.status(r.id));
    let needed_by: Vec<String> = resolution
        .models
        .iter()
        .filter(|m| m.needs_export == Some(r.id))
        .map(|m| m.model.clone())
        .collect();
    row.blocking = needed_by.clone();
    // The toolchain cost is stated once, in the group's line ([`export_group_note`]).
    row.large = !toolchain.ready();
    row.confirm = Some(export_confirm(r, toolchain.ready(), platform));
    match st.as_ref().map(|s| &s.state) {
        Some(state @ ExportState::Running { percent, .. }) => {
            row.state = RowState::Exporting;
            row.busy = true;
            row.progress = Some(*percent);
            row.state_text = state.describe();
        }
        Some(ExportState::Queued) => {
            row.state = RowState::Queued;
            row.busy = true;
            row.state_text = "export queued (one export at a time)".into();
        }
        Some(state @ ExportState::Failed { error, .. }) if !on_disk => {
            row.state = RowState::Failed;
            row.error = Some(error.clone());
            row.state_text = state.describe();
        }
        _ if on_disk => {
            row.state = RowState::Installed;
            row.state_text = if export::manifest(r, &target_dir(config, r)).is_some() {
                "exported".into()
            } else {
                "exported (by hand)".into()
            };
        }
        _ if !needed_by.is_empty() => {
            row.state = RowState::NeedsExport;
            row.state_text = format!(
                "needs export: used by {} in the config; click Export",
                needed_by.join(", ")
            );
        }
        Some(ExportState::Cancelled) => row.state_text = "export cancelled".into(),
        _ => row.state_text = "not exported".into(),
    }
    if let Some(s) = &st
        && (row.busy || row.state == RowState::Failed)
    {
        row.log = s.log.iter().rev().take(6).rev().cloned().collect();
    }
    row.cancellable = row.busy;
    if on_disk {
        let blocked = remove_blocked(ctx, r, config, None);
        row.removable = blocked.is_none();
        row.remove_blocked = blocked;
        row.can_add_to_config = !model_paths(r, config)
            .first()
            .is_some_and(|onnx| configured.contains(onnx));
    } else if !row.busy {
        // An outdated export, an interrupted one, or weights alone.
        let left = export::export_leftovers(r, paths, config.cache_dir_path().as_deref());
        if !left.is_empty() {
            let blocked = remove_blocked(ctx, r, config, None);
            row.removable = blocked.is_none();
            row.remove_blocked = blocked;
            row.state_text.push_str(&format!(
                "; {} leftover file(s) of an earlier export on disk",
                left.len()
            ));
            if row.removable {
                row.state_text.push_str(" (Delete files… deletes them)");
            }
        }
    }
    if let Some(why) = unsupported
        && !on_disk
    {
        row.state = RowState::Unavailable;
        row.state_text = why;
    }
    row
}

#[cfg(test)]
mod tests;
