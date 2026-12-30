//! What the web UI and `add-model` do with resources (phase 7.5): the Download / Remove /
//! Add-to-config / Export / Cancel actions behind `POST /v1/resources/*`, the "Add a model by
//! path" form and `add-model`. The rows they act on are built in `super::status`, whose module
//! docs describe when each action is refused.

use super::catalog::{self, Platform, Resource, ResourceKind};
use super::export;
use super::manager::{self, Job, Status};
use super::provision::{Loaded, MAX_LOST_INSTALLS};
use super::resolve;
use super::status::{
    LOCAL_ID_PREFIX, ResourcesCtx, config_entries_using, find, installed_snapshot, is_installed,
    model_ext, model_installed, model_paths, own_by_size, own_file, own_model, remove_blocked,
    remove_by_hand, same_file, status_of, target_dir, toolchain_cost,
};
use crate::config::Config;
use crate::model::ModelFamilyKind;
use anyhow::Context as _;
use std::path::{Path, PathBuf};

/// Why an action was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActionError {
    NotFound(String),
    /// Refused in the current state (409): large without confirmation, in use, downloading.
    Conflict(String),
    Failed(String),
    /// Invalid input (400): empty or malformed fields.
    BadRequest(String),
}

impl ActionError {
    pub fn message(&self) -> &str {
        match self {
            ActionError::NotFound(m)
            | ActionError::Conflict(m)
            | ActionError::Failed(m)
            | ActionError::BadRequest(m) => m,
        }
    }

    /// HTTP status code.
    pub fn status(&self) -> u16 {
        match self {
            ActionError::NotFound(_) => 404,
            ActionError::Conflict(_) => 409,
            ActionError::Failed(_) => 500,
            ActionError::BadRequest(_) => 400,
        }
    }
}

impl std::error::Error for ActionError {}

impl std::fmt::Display for ActionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

/// Queue an export of `id` (an exportable model). Without a ready toolchain it needs `confirm` unless
/// `allow_large_downloads` is set. `on_done` runs after a successful export (e.g. add it to the
/// config).
pub fn export(
    ctx: &ResourcesCtx,
    config: &Config,
    id: &str,
    confirm: bool,
    on_done: Option<export::OnDone>,
) -> Result<String, ActionError> {
    let res = find(Some(ctx), id)
        .ok_or_else(|| ActionError::NotFound(format!("unknown resource '{id}'")))?;
    if res.kind != ResourceKind::ExportModel {
        return Err(ActionError::Conflict(format!(
            "{} is not exported locally; use Download",
            res.title
        )));
    }
    let platform = Platform::current();
    if let Some(why) = export::unsupported_reason(platform.os, platform.arch) {
        return Err(ActionError::Conflict(why));
    }
    let paths = export::Paths::for_config(config);
    if export::is_exported(res, &paths.models) {
        return Ok(format!(
            "{} is already exported in {}",
            res.title,
            paths.models.display()
        ));
    }
    let toolchain = export::toolchain_state(&paths, platform);
    if !toolchain.ready() && !confirm && !config.allow_large_downloads {
        return Err(ActionError::Conflict(format!(
            "exporting {} sets up the export toolchain first ({}) and runs {} ({}); confirm it",
            res.title,
            toolchain_cost(platform).unwrap_or_else(|| "large".into()),
            catalog::export_recipe(res).map_or("the exporter", |r| r.exporter()),
            res.license
        )));
    }
    let exporter = ctx.provisioner.exporter_for(config);
    exporter.forget(res.id);
    let mut job = export::ExportJob::new(res, paths);
    job.platform = platform;
    exporter
        .enqueue(export::ExportRequest { job, on_done })
        .map_err(ActionError::Conflict)?;
    Ok(format!(
        "exporting {} ({}): progress is shown below and in the Logs",
        res.title, res.license
    ))
}

/// Cancel a queued or running export of `id`.
pub fn cancel_export(ctx: &ResourcesCtx, id: &str) -> Result<String, ActionError> {
    let res = find(Some(ctx), id)
        .ok_or_else(|| ActionError::NotFound(format!("unknown resource '{id}'")))?;
    match ctx.provisioner.exporter() {
        Some(e) if e.cancel(res.id) => Ok(format!("cancelling the export of {}", res.title)),
        _ => Err(ActionError::Conflict(format!(
            "no export of {} is running",
            res.title
        ))),
    }
}

/// Queue `id` for download. Large resources need `confirm_large` unless the config allows them.
/// Returns a message for the user.
pub fn download(
    ctx: &ResourcesCtx,
    config: &Config,
    id: &str,
    confirm_large: bool,
) -> Result<String, ActionError> {
    let res = find(Some(ctx), id)
        .ok_or_else(|| ActionError::NotFound(format!("unknown resource '{id}'")))?;
    if res.kind == ResourceKind::ExportModel {
        return Err(ActionError::Conflict(format!(
            "{} cannot be downloaded ({}); use Export",
            res.title, res.license
        )));
    }
    let installed = installed_snapshot(Some(ctx), config);
    let update = installed.outdated(res);
    if is_installed(res, &installed, config) && !update {
        return Ok(format!("{} is already installed", res.title));
    }
    if let Some(own) = own_model(res, &target_dir(config, res)) {
        return Err(ActionError::Conflict(manager::not_ours_text(
            &own, false, "download",
        )));
    }
    if res.is_large() && !confirm_large && !config.allow_large_downloads {
        return Err(ActionError::Conflict(format!(
            "{} is {} ({}); confirm the large download",
            res.title,
            catalog::format_size(res.size()),
            res.license
        )));
    }
    let mut job = match res.kind {
        ResourceKind::Model => Job::into_dir(res, target_dir(config, res)),
        _ => Job::new(res, &config.data_root()),
    };
    // A new flavor becomes active only when none is; an update keeps the active one active.
    job.activate_ort = res.flavor().is_some()
        && !installed.ort_pinned
        && (installed.active_ort.is_none() || installed.active_ort == res.flavor());
    // Downloaded already, to replace a copy that is in use.
    let waits = manager::waits_for_next_start(res, &job.target);
    let target = job.target.clone();
    ctx.provisioner.forget_lost(res.id);
    let manager = ctx.provisioner.manager_for(config);
    manager.forget(&job.key());
    manager.enqueue(job);
    if waits {
        return Ok(format!(
            "{} is downloaded already, but the old copy is still in place; {} to use it, Restart \
             server is not enough",
            res.title,
            manager::next_start()
        ));
    }
    let old = update.then(|| installed.installed_version(res.id).unwrap_or("version"));
    let unused =
        res.kind == ResourceKind::OpenVinoRuntime && resolve::openvino_unused(&config.data_root());
    let after = if unused {
        format!(
            "it is not used while the environment variable {} names a folder without OpenVINO: correct \
             or unset the variable, then restart the service or the program",
            crate::backend::libs::ENV_INSTALL_DIR
        )
    } else {
        after_download(res.kind, old, ctx.loaded(), &target)
    };
    Ok(format!("downloading {} ({after})", res.describe()))
}

/// What becomes of a download of `kind` to `target` when it is done. `old`: the installed version it
/// replaces.
fn after_download(
    kind: ResourceKind,
    old: Option<&str>,
    loaded: Loaded,
    target: &std::path::Path,
) -> String {
    let cuda = match kind {
        ResourceKind::CudaLibs | ResourceKind::OnnxRuntime(catalog::Flavor::Cuda) => {
            "; CUDA needs both ONNX Runtime CUDA and the NVIDIA libraries"
        }
        _ => "",
    };
    // A copy in use is replaced at a later start. Beside a runtime that is loaded from elsewhere (the
    // system's OpenVINO, another build of ONNX Runtime) the new one is in place at once.
    let next = manager::to_use(target);
    match (kind, old) {
        (ResourceKind::Model, Some(old)) => format!(
            "replaces the installed {old}; a model using it loads the new file the next time it \
             loads (a restart, or a change to its device or family)"
        ),
        (ResourceKind::Model, None) => "add it to the config when it is installed".to_string(),
        (_, Some(old)) => format!(
            "replaces the installed {old}; if that one is in use now, {next} to use the new one"
        ),
        (kind, None) if loaded.rules_out(kind) => {
            format!(
                "this process keeps the runtime libraries it loaded first; {next} to use what was \
                 downloaded, Restart server is not enough{cuda}"
            )
        }
        (kind, None) if kind.is_runtime() => format!(
            "if a model needs it, the server restarts by itself to load it; if not, it is loaded \
             when you switch a model to it or restart the server{cuda}"
        ),
        (_, None) => "used the next time it is needed, without a restart".to_string(),
    }
}

/// What [`remove`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Removed {
    /// "removed <title> from <dir>".
    pub message: String,
    /// Names of the (disabled) config entries whose model file was removed: the caller drops
    /// them with [`drop_config_entries`] through its config writer and tells the user with
    /// [`Removed::describe`]. Enabled entries block the removal instead.
    pub config_entries: Vec<String>,
}

impl Removed {
    fn files(message: String) -> Self {
        Removed {
            message,
            config_entries: Vec::new(),
        }
    }

    /// The answer after `dropped` (from [`drop_config_entries`]) left the config:
    /// "removed X from <dir> and its config entry 'x'".
    pub fn describe(&self, dropped: &[String]) -> String {
        match dropped {
            [] => self.message.clone(),
            [one] => format!("{} and its config entry '{one}'", self.message),
            many => format!(
                "{} and its config entries {}",
                self.message,
                many.iter()
                    .map(|n| format!("'{n}'"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

/// Drop the config entries named in `names` (normalized names) that are not enabled; a
/// `default_model` naming one of them is cleared (the first enabled model serves
/// `/v1/vision/detection`, as before: a disabled entry never did). Returns the dropped names.
pub fn drop_config_entries(config: &mut Config, names: &[String]) -> Vec<String> {
    let wanted: Vec<String> = names
        .iter()
        .map(|n| crate::registry::normalize_name(n))
        .collect();
    let mut dropped = Vec::new();
    config.models.retain(|m| {
        let go = !m.enabled && wanted.contains(&m.key());
        if go {
            dropped.push(m.effective_name());
        }
        !go
    });
    if let Some(d) = &config.default_model
        && dropped
            .iter()
            .any(|n| crate::registry::normalize_name(n) == crate::registry::normalize_name(d))
    {
        config.default_model = None;
    }
    dropped
}

/// What [`remove_config_entry`] took out of the config. The files go only after the config is
/// saved ([`EntryRemoved::delete_files`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryRemoved {
    pub name: String,
    /// Files of the entry that are ours to delete: inside the models folder, not a catalog
    /// download or export, not used by another entry.
    pub files: Vec<PathBuf>,
    /// Why the model file stays, when it exists and is not in `files`; or which class file stays
    /// for another model.
    pub kept: Option<String>,
}

impl EntryRemoved {
    /// Delete [`EntryRemoved::files`] and describe the outcome: "removed 'x' from the config
    /// and deleted ...". A file that cannot be deleted is reported, not an error (the entry is
    /// already gone).
    pub fn delete_files(&self) -> String {
        let mut deleted = Vec::new();
        let mut failed = Vec::new();
        for f in &self.files {
            match std::fs::remove_file(f) {
                Ok(()) => deleted.push(f.display().to_string()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    tracing::warn!("deleting {}: {e}", f.display());
                    failed.push(format!("{} ({e})", f.display()));
                }
            }
        }
        let mut msg = format!("removed '{}' from the config", self.name);
        if !deleted.is_empty() {
            msg.push_str(&format!(" and deleted {}", deleted.join(", ")));
        }
        if !failed.is_empty() {
            msg.push_str(&format!(
                "; could not delete {} (still in use? delete it by hand)",
                failed.join(", ")
            ));
        }
        if let Some(why) = &self.kept {
            msg.push_str(&format!("; {why}"));
        }
        msg
    }
}

/// Whether `p` is a classes file a Remove may delete, and a page may add
/// ([`crate::config_form::check_classes_file`]): `.yaml` / `.yml` only (a `classes` entry of a
/// config file can name any file, and must not make Remove delete it).
pub(crate) fn is_classes_file(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("yaml") || e.eq_ignore_ascii_case("yml"))
}

/// The files of entry `m` that its Remove may delete (see [`EntryRemoved::files`]), or why the
/// model file stays. `others` are the entries left in the config. Only model files (`.onnx`, or
/// `.xml` with its `.bin`), their sidecars (`<stem>.yaml`, `<stem>.provenance.json`) and a
/// `.yaml` / `.yml` classes file, in the models folder; never anything inside the data root's
/// `auth`, `tools`, `openvino` or `onnxruntime` ([`crate::config::inside_protected`], through a
/// link too), nor a sidecar or classes file that belongs to another model file which stays
/// ([`model_beside`]), whether the config names that one or not.
fn entry_files(
    config: &Config,
    m: &crate::config::ModelConfig,
    others: &[crate::config::ModelConfig],
) -> (Vec<PathBuf>, Option<String>) {
    let model = config.data_path(&m.path);
    if !model.is_file() {
        return (Vec::new(), None);
    }
    let data_root = config.data_root();
    if let Some(p) = crate::config::inside_protected(&model, &data_root) {
        return (
            Vec::new(),
            Some(format!(
                "its file {} is inside {}, which Remove never touches, so it stays",
                model.display(),
                p.display()
            )),
        );
    }
    if model_ext(&model).is_none() {
        return (
            Vec::new(),
            Some(format!(
                "its file {} is not a model file (.onnx, .xml), so it stays",
                model.display()
            )),
        );
    }
    let models_dir = config.data_path(&config.models_dir);
    if !under_root(&model, &models_dir) {
        return (
            Vec::new(),
            Some(format!(
                "its file {} is outside the models folder {}, so it stays",
                model.display(),
                models_dir.display()
            )),
        );
    }
    let file_name = model
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if super::status::catalog_model_files(None).contains(&file_name) {
        let own = model.parent().and_then(|dir| {
            let mut all = catalog::MODELS.iter().chain(catalog::EXPORT_MODELS);
            all.find_map(|r| {
                let own = own_by_size(r, dir).filter(|f| same_file(f, &model))?;
                Some(own_file(r, &own, ", and stays"))
            })
        });
        let why = match own {
            // *Resources* refuses it too.
            Some(own) => format!("its file {own}"),
            None => format!(
                "its file {} is a catalog model and stays (remove it under Resources)",
                model.display()
            ),
        };
        return (Vec::new(), Some(why));
    }
    let in_use: Vec<PathBuf> = others
        .iter()
        .flat_map(|o| {
            let p = config.data_path(&o.path);
            let mut v = vec![p.with_extension("bin"), p.with_extension("yaml"), p];
            v.extend(o.classes.as_ref().map(|c| config.data_path(c)));
            v
        })
        .collect();
    if in_use.iter().any(|u| same_file(u, &model)) {
        return (
            Vec::new(),
            Some(format!(
                "its file {} stays (another config entry uses it)",
                model.display()
            )),
        );
    }
    let mut files = vec![model.clone()];
    if model_ext(&model) == Some("xml") {
        files.push(model.with_extension("bin"));
    }
    files.push(model.with_extension("yaml"));
    files.push(crate::model::record::provenance_of(&model));
    if let Some(c) = &m.classes {
        let c = config.data_path(c);
        if under_root(&c, &models_dir) && is_classes_file(&c) {
            files.push(c);
        }
    }
    files.retain(|f| {
        f.is_file()
            && crate::config::inside_protected(f, &data_root).is_none()
            && !in_use.iter().any(|u| same_file(u, f))
    });
    files.dedup_by(|a, b| same_file(a, b));
    let mut stays = None;
    files.retain(|f| {
        if model_ext(f).is_some() || f.extension().is_some_and(|e| e.eq_ignore_ascii_case("bin")) {
            return true;
        }
        let Some(other) = model_beside(f, &model) else {
            return true;
        };
        if is_classes_file(f) {
            stays = Some(class_file_stays(f, &other));
        }
        false
    });
    (files, stays)
}

/// The model file with the stem of `sidecar` (`<stem>.yaml`, `<stem>.provenance.json`) beside it that
/// is not `removed`: `cam.onnx` or `cam.xml`.
fn model_beside(sidecar: &Path, removed: &Path) -> Option<PathBuf> {
    let name = sidecar.file_name()?.to_str()?;
    let stem = name
        .strip_suffix(".provenance.json")
        .or_else(|| name.rsplit_once('.').map(|(s, _)| s))?;
    ["onnx", "xml"]
        .map(|ext| sidecar.with_file_name(format!("{stem}.{ext}")))
        .into_iter()
        .find(|p| p.is_file() && !same_file(p, removed))
}

/// What Remove says of the class file `f` that the model file `other` needs.
fn class_file_stays(f: &Path, other: &Path) -> String {
    format!("{} stays: {} uses it", f.display(), other.display())
}

/// Remove the config entry `name` (the Models card's Remove): only a disabled entry. Its files
/// are deleted by [`EntryRemoved::delete_files`] once the config is saved.
pub fn remove_config_entry(config: &mut Config, name: &str) -> Result<EntryRemoved, ActionError> {
    let Some(m) = config.model(name.trim()) else {
        return Err(ActionError::NotFound(format!(
            "no model named '{}' in the config; reload the page",
            name.trim()
        )));
    };
    let shown = m.effective_name();
    if m.enabled {
        return Err(ActionError::Conflict(format!(
            "'{shown}' is enabled; disable it first (untick Load and save), then remove it"
        )));
    }
    let entry = m.clone();
    let dropped = drop_config_entries(config, std::slice::from_ref(&shown));
    debug_assert_eq!(dropped.len(), 1);
    let (files, kept) = entry_files(config, &entry, &config.models);
    Ok(EntryRemoved {
        name: shown,
        files,
        kept,
    })
}

/// Exclusive use of the folder `dir` of the runtime `res`; refused while a process has it loaded, this
/// one included (also when the library then failed to start), and when nobody can tell.
fn exclusive_use(res: &Resource, dir: &Path) -> Result<manager::ExclusiveUse, ActionError> {
    match manager::ExclusiveUse::try_take(dir) {
        Ok(Some(held)) => Ok(held),
        Ok(None) => Err(ActionError::Conflict(format!(
            "cannot remove {}: in use: this server or another program has loaded it. Stop a second copy \
             of the service or a command such as `benchmark`, then remove it again. If it is this \
             server, {}",
            res.title,
            remove_by_hand(dir)
        ))),
        Err(e) => {
            let lock = manager::lock_path(dir).unwrap_or_default();
            // A new lock file helps when this one does not open, not on a drive that cannot lock.
            let mut open = std::fs::OpenOptions::new();
            let opens = open.read(true).write(true).open(&lock).is_ok();
            let help = if lock.exists() && !opens {
                "When no other copy of Blue Onyx Prism runs, delete that file, then remove it again"
                    .to_string()
            } else {
                format!("To remove it all the same, {}", remove_by_hand(dir))
            };
            Err(ActionError::Failed(format!(
                "cannot remove {}: its lock file {} cannot be used ({e}), so nobody can tell whether \
                 a program uses it. {help}",
                res.title,
                lock.display()
            )))
        }
    }
}

/// The refusal or failure of a removal that takes the tool locks. A lock taken between
/// `remove_blocked` and the removal (a job, setup or export that just started) is a refusal in the
/// current state, not a failure.
fn tools_error(res: &Resource, e: anyhow::Error) -> ActionError {
    if e.is::<export::ToolsBusy>() {
        ActionError::Conflict(format!("cannot remove {}: {e:#}", res.title))
    } else {
        ActionError::Failed(format!("{e:#}"))
    }
}

/// Delete our install of `id` (`super::status`'s module docs say when it is refused). For a model,
/// the disabled config entries using its files are returned in [`Removed::config_entries`].
pub fn remove(
    ctx: Option<&ResourcesCtx>,
    config: &Config,
    id: &str,
) -> Result<Removed, ActionError> {
    let res =
        find(ctx, id).ok_or_else(|| ActionError::NotFound(format!("unknown resource '{id}'")))?;
    let installed = installed_snapshot(ctx, config);
    let platform = Platform::current();
    let paths = export::Paths::for_config(config);
    let cache_dir = config.cache_dir_path();
    let present = match res.kind {
        ResourceKind::Tool => export::toolchain_state(&paths, platform).present,
        // Also an outdated export or what an earlier export left behind.
        ResourceKind::ExportModel => {
            is_installed(res, &installed, config)
                || !export::export_leftovers(res, &paths, cache_dir.as_deref()).is_empty()
        }
        // A runtime's downloaded update counts too, also without the install it was meant for.
        _ => {
            is_installed(res, &installed, config)
                || super::status::pending_update(res, config).is_some()
        }
    };
    if !present {
        return Err(ActionError::Conflict(format!(
            "{} is not installed",
            res.title
        )));
    }
    let statuses: Vec<Status> = ctx
        .and_then(|c| c.provisioner.manager())
        .map(|m| m.statuses())
        .unwrap_or_default();
    if let Some(why) = remove_blocked(ctx, res, config, status_of(&statuses, res.id)) {
        return Err(ActionError::Conflict(format!(
            "cannot remove {}: {why}",
            res.title
        )));
    }
    // Before the files go (the comparison also resolves other spellings of existing files).
    let config_entries: Vec<String> = config_entries_using(res, config)
        .into_iter()
        .filter(|(_, enabled)| !enabled)
        .map(|(n, _)| n)
        .collect();
    let dir = target_dir(config, res);
    let mut stays = String::new();
    let fail =
        |e: std::io::Error, p: &Path| ActionError::Failed(format!("removing {}: {e}", p.display()));
    match res.kind {
        ResourceKind::Tool => {
            export::remove_toolchain(&paths).map_err(|e| tools_error(res, e))?;
            // The manager remembers the uv and weights downloads as installed.
            if let Some(m) = ctx.and_then(|c| c.provisioner.manager()) {
                for s in m.statuses().iter().filter(|s| {
                    s.id == res.id
                        || s.id == catalog::DEIMV2_SRC_ID
                        || s.id == catalog::VC_RUNTIME_ID
                        || catalog::export_model(s.id).is_some()
                }) {
                    m.forget(&s.key);
                }
            }
            return Ok(Removed::files(format!(
                "removed the model export toolchain from {}",
                paths.tools.display()
            )));
        }
        ResourceKind::Model | ResourceKind::ExportModel => {
            // A running export or training, also of another model, may read the weights. Without a `tools`
            // folder nobody can.
            let exported = res.kind == ResourceKind::ExportModel;
            let held = exported.then(|| export::hold_tools(&paths)).transpose();
            let _held = held.map_err(|e| tools_error(res, e))?;
            let listed = model_paths(res, config);
            let Some(model) = listed.first().cloned() else {
                return Err(ActionError::Failed(format!("{} has no files", res.title)));
            };
            // The model of an entry that stays in the config and names the class file `f`.
            let used_by = |f: &Path| {
                let names = |m: &&crate::config::ModelConfig| {
                    let classes = m.classes.as_ref().map(|c| config.data_path(c));
                    !config_entries.contains(&m.effective_name())
                        && classes.is_some_and(|c| same_file(&c, f))
                };
                let user = config.models.iter().find(names)?;
                Some(config.data_path(&user.path))
            };
            let class_stays = |f: &Path| match used_by(f) {
                Some(other) => format!("{}; ", class_file_stays(f, &other)),
                None => format!("{}; ", own_file(res, f, ", and stays")),
            };
            let mut our_class_file_stays = false;
            // All of them are looked at before the first one goes.
            let mut files = Vec::new();
            let never = std::sync::atomic::AtomicBool::new(false);
            for f in listed.into_iter().filter(|f| f.exists()) {
                let name = f
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                let classes = is_classes_file(&f);
                if classes && let Some(other) = model_beside(&f, &model) {
                    stays = format!("{}; ", class_file_stays(&f, &other));
                    continue;
                }
                let ours = manager::is_ours(res, &dir, &name, &never)
                    .map_err(|e| ActionError::Failed(format!("{e:#}")))?;
                if classes && (!ours || used_by(&f).is_some()) {
                    stays = class_stays(&f);
                    our_class_file_stays = ours;
                } else if ours {
                    files.push(f);
                } else {
                    // The model itself: it keeps its class file, whoever that is from.
                    return Err(ActionError::Conflict(format!(
                        "cannot remove {}: {}",
                        res.title,
                        own_file(res, &f, ", and stays")
                    )));
                }
            }
            for f in files {
                std::fs::remove_file(&f).map_err(|e| fail(e, &f))?;
            }
            // What a trained model of the name left. Its class file stays, also where the catalog's model
            // has none (D-FINE, RF-DETR) and would use it; then the provenance file stays too and stops
            // the next download, which names both. Without a class file of theirs it goes, to stop none.
            let (yaml, p) = (
                model.with_extension("yaml"),
                crate::model::record::provenance_of(&model),
            );
            if model_beside(&p, &p).is_none() {
                if yaml.symlink_metadata().is_ok() && !our_class_file_stays {
                    stays = class_stays(&yaml);
                } else if p.symlink_metadata().is_ok() {
                    std::fs::remove_file(&p).map_err(|e| fail(e, &p))?;
                }
            }
            let m = manager::manifest_path(res, &dir);
            let _ = std::fs::remove_file(m);
            if exported {
                export::remove_export_work(res, &paths, cache_dir.as_deref())
                    .map_err(|e| ActionError::Failed(format!("{e:#}")))?;
                if let Some(e) = ctx.and_then(|c| c.provisioner.exporter()) {
                    e.forget(res.id);
                }
            }
        }
        _ => {
            // Until the deletion has ended, so that nobody loads what is half gone. The lock file lies
            // beside `dir`, not in it, and stays; so on Windows too, no file that goes is open here.
            let runtime = res.kind.is_runtime();
            let _exclusive = runtime.then(|| exclusive_use(res, &dir)).transpose()?;
            if std::fs::symlink_metadata(&dir).is_ok() {
                std::fs::remove_dir_all(&dir).map_err(|e| fail(e, &dir))?;
            }
            // An update waiting for the next start would otherwise bring it back.
            if let Some(p) = manager::pending_dir(&dir).filter(|p| p.exists()) {
                std::fs::remove_dir_all(&p).map_err(|e| fail(e, &p))?;
            }
            if let (Some(f), Some(parent)) = (res.flavor(), dir.parent())
                && crate::backend::libs::read_active_flavor(parent).as_deref() == Some(f.as_str())
            {
                let _ = std::fs::remove_file(parent.join(crate::backend::libs::ORT_ACTIVE_FILE));
            }
        }
    }
    if let Some(m) = ctx.and_then(|c| c.provisioner.manager()) {
        for s in m.statuses().iter().filter(|s| s.id == res.id) {
            m.forget(&s.key);
        }
    }
    Ok(Removed {
        message: format!("{stays}removed {} from {}", res.title, dir.display()),
        config_entries,
    })
}

/// Append installed catalog model `id` to `config.models` (`download-models --add-to-config`
/// rules: disabled when another model is enabled). Returns the outcome text.
pub fn add_to_config(
    ctx: Option<&ResourcesCtx>,
    config: &mut Config,
    id: &str,
) -> Result<String, ActionError> {
    if let Some(file) = catalog::strip_prefix_ci(id.trim(), LOCAL_ID_PREFIX) {
        return add_local_to_config(config, file);
    }
    let res =
        find(ctx, id).ok_or_else(|| ActionError::NotFound(format!("unknown resource '{id}'")))?;
    if res.kind == ResourceKind::ExportModel {
        return add_export_to_config(config, res);
    }
    if res.kind != ResourceKind::Model {
        return Err(ActionError::Conflict(format!(
            "{} is not a model",
            res.title
        )));
    }
    let dir = target_dir(config, res);
    if !model_installed(res, &dir) {
        return Err(ActionError::Conflict(format!(
            "{} is not installed; download it first",
            res.title
        )));
    }
    let files: Vec<PathBuf> = res.parts.iter().map(|p| dir.join(p.file_name)).collect();
    let mut models = crate::download::model_configs(&files, config);
    if models.is_empty()
        && let catalog::Provides::Model { name, family } = res.provides
    {
        // Not in the static catalog (e.g. an extra test model): same shape by hand.
        let Some(first) = files.first() else {
            return Err(ActionError::Conflict(format!("{} has no files", res.title)));
        };
        let rel = |p: &Path| config.relative_to_data_root(p);
        models.push(crate::config::ModelConfig {
            name: Some(name.to_string()),
            path: rel(first),
            family,
            classes: files.get(1).map(|p| rel(p)),
            ..Default::default()
        });
    }
    let out = crate::download::add_to_config(config, models);
    Ok(describe_outcomes(&out))
}

/// Append an exported model: `models/<name>.onnx` with its class file and the catalog family.
fn add_export_to_config(config: &mut Config, res: &Resource) -> Result<String, ActionError> {
    let dir = target_dir(config, res);
    if !export::is_exported(res, &dir) {
        return Err(ActionError::Conflict(format!(
            "{} is not exported yet; export it first",
            res.title
        )));
    }
    let files = model_paths(res, config);
    let Some(first) = files.first() else {
        return Err(ActionError::Conflict(format!("{} has no files", res.title)));
    };
    let rel = |p: &Path| config.relative_to_data_root(p);
    let catalog::Provides::Model { name, family } = res.provides else {
        return Err(ActionError::Conflict(format!(
            "{} is not a model",
            res.title
        )));
    };
    let out = crate::download::add_to_config(
        config,
        vec![crate::config::ModelConfig {
            name: Some(name.to_string()),
            path: rel(first),
            family,
            classes: files.get(1).filter(|p| p.is_file()).map(|p| rel(p)),
            ..Default::default()
        }],
    );
    Ok(describe_outcomes(&out))
}

/// Append model file `file` (a plain file name in `models_dir`) with family `auto`.
fn add_local_to_config(config: &mut Config, file: &str) -> Result<String, ActionError> {
    let file = file.trim();
    let plain = !file.is_empty()
        && !file.contains(['/', '\\'])
        && file != "."
        && file != ".."
        && Path::new(file).file_name().and_then(|n| n.to_str()) == Some(file);
    if !plain || model_ext(Path::new(file)).is_none() {
        return Err(ActionError::NotFound(format!(
            "'{file}' is not a model file name (.onnx or .xml in the models directory)"
        )));
    }
    let models_dir = config.data_path(&config.models_dir);
    let full = models_dir.join(file);
    if !full.is_file() {
        return Err(ActionError::NotFound(format!(
            "{} does not exist",
            full.display()
        )));
    }
    // Relative to the data root like downloads (`models/x.onnx`), absolute otherwise.
    let path = config.relative_to_data_root(&full);
    let name = Path::new(file)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| file.to_string());
    let out = crate::download::add_to_config(
        config,
        vec![crate::config::ModelConfig {
            name: Some(name),
            path,
            family: crate::model::ModelFamilyKind::Auto,
            ..Default::default()
        }],
    );
    Ok(describe_outcomes(&out))
}

/// Row id of the "Add a model by path" form (notices land next to it).
pub const CUSTOM_MODEL_ROW: &str = "custom-model";

/// A custom model to add to the config (the form / `add-model` fields).
#[derive(Debug, Clone, Default)]
pub struct CustomModel {
    /// A `.onnx` / `.xml` file or the directory holding one.
    pub path: String,
    pub name: Option<String>,
    pub family: ModelFamilyKind,
    /// YAML with the class names.
    pub classes: Option<String>,
}

/// Trim and strip one pair of surrounding quotes ("Copy as path" on Windows).
pub(crate) fn unquote(s: &str) -> &str {
    let s = s.trim();
    for q in ['"', '\''] {
        if s.len() >= 2 && s.starts_with(q) && s.ends_with(q) {
            return s[1..s.len() - 1].trim();
        }
    }
    s
}

fn model_files_in(dir: &Path) -> Vec<(String, PathBuf)> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && model_ext(p).is_some())
        .collect();
    files.sort();
    // One entry per stem, `.onnx` preferred over `.xml`.
    let mut by_stem: Vec<(String, PathBuf)> = Vec::new();
    for f in files {
        let stem = f
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        match by_stem.iter_mut().find(|(s, _)| *s == stem) {
            Some(e) => {
                if model_ext(&f) == Some("onnx") {
                    e.1 = f;
                }
            }
            None => by_stem.push((stem, f)),
        }
    }
    by_stem
}

/// Largest class-names YAML "Add a model by path" parses (RS-16: the path is admin input).
pub const MAX_CLASSES_FILE_BYTES: u64 = 1024 * 1024;

/// Whether `p` is under `root`. A `..` in either is never under (QA-081: `Path::starts_with`
/// compares components, and `..` is just one, so `<root>/models/../auth/users.json` would pass a
/// lexical test). When both exist, only their canonical forms are compared (links resolved);
/// the lexical test is the fallback for a path that does not exist.
fn under_root(p: &Path, root: &Path) -> bool {
    let parent = |q: &Path| {
        q.components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    };
    if parent(p) || parent(root) {
        return false;
    }
    match (p.canonicalize(), root.canonicalize()) {
        (Ok(a), Ok(b)) => a.starts_with(b),
        _ => p.starts_with(root),
    }
}

/// `load_class_names` behind a size cap, so the form cannot make the service parse an arbitrary
/// large file as YAML.
fn load_classes_capped(p: &Path) -> anyhow::Result<Vec<String>> {
    let len = std::fs::metadata(p)
        .with_context(|| format!("reading {}", p.display()))?
        .len();
    if len > MAX_CLASSES_FILE_BYTES {
        anyhow::bail!(
            "classes file {} is {len} bytes; the limit is {MAX_CLASSES_FILE_BYTES}",
            p.display()
        );
    }
    crate::model::classes::load_class_names(p)
}

/// The single model file in `dir` (or its `onnx/` subdirectory). The names found are only
/// echoed when `dir` is under the data root (RS-16: no directory listing of arbitrary paths
/// in error messages).
fn pick_model_in_dir(dir: &Path, list_names: bool) -> Result<PathBuf, ActionError> {
    let mut found = model_files_in(dir);
    if found.is_empty() {
        found = model_files_in(&dir.join("onnx"));
    }
    match found.len() {
        0 => Err(ActionError::NotFound(format!(
            "no .onnx or .xml model in {}",
            dir.display()
        ))),
        1 => Ok(found.remove(0).1),
        n => {
            let names: Vec<String> = found
                .iter()
                .filter_map(|(_, p)| p.file_name().map(|n| n.to_string_lossy().to_string()))
                .collect();
            let which = if list_names {
                format!(" ({})", names.join(", "))
            } else {
                String::new()
            };
            Err(ActionError::Conflict(format!(
                "{} holds {n} model files{which}; give the path of the model file instead",
                dir.display()
            )))
        }
    }
}

/// Add a custom model by file or directory (the config page's "Add a model by path" form and
/// `add-model`). Duplicates by name or file are errors, not skips.
pub fn add_custom_model(config: &mut Config, req: &CustomModel) -> Result<String, ActionError> {
    let raw = unquote(&req.path);
    if raw.is_empty() {
        return Err(ActionError::BadRequest("the model path is empty".into()));
    }
    let given = config.data_path(Path::new(raw));
    let file = if given.is_dir() {
        pick_model_in_dir(&given, under_root(&given, &config.data_root()))?
    } else if given.is_file() {
        if model_ext(&given).is_none() {
            return Err(ActionError::BadRequest(format!(
                "{} is not a model file (.onnx or .xml)",
                given.display()
            )));
        }
        given
    } else {
        return Err(ActionError::NotFound(format!(
            "{} does not exist",
            given.display()
        )));
    };
    if model_ext(&file) == Some("xml") && !file.with_extension("bin").is_file() {
        return Err(ActionError::NotFound(format!(
            "{} needs its weights file {} beside it",
            file.display(),
            file.with_extension("bin").display()
        )));
    }
    let stem = file
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();

    let name = req
        .name
        .as_deref()
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| stem.clone());
    if name.contains(['/', '\\', '?', '#']) || name.chars().any(char::is_control) {
        return Err(ActionError::BadRequest(format!(
            "invalid model name '{name}': it is part of a URL, so it must not contain / \\ ? # or control characters"
        )));
    }

    // Classes: explicit file, else a `<stem>.yaml` sidecar (found at load), else a well-known
    // file beside the model.
    let classes = match req
        .classes
        .as_deref()
        .map(unquote)
        .filter(|c| !c.is_empty())
    {
        Some(c) => {
            let p = config.data_path(Path::new(c));
            if !p.is_file() {
                return Err(ActionError::NotFound(format!(
                    "classes file {} does not exist",
                    p.display()
                )));
            }
            load_classes_capped(&p).map_err(|e| ActionError::BadRequest(format!("{e:#}")))?;
            Some(p)
        }
        None => {
            let dir = file.parent().unwrap_or_else(|| Path::new("."));
            if file.with_extension("yaml").is_file() {
                None
            } else {
                let ok: Vec<PathBuf> = ["classes.yaml", "classes.yml", "data.yaml", "names.yaml"]
                    .iter()
                    .map(|n| dir.join(n))
                    .filter(|p| p.is_file() && load_classes_capped(p).is_ok())
                    .collect();
                match ok.as_slice() {
                    [only] => Some(only.clone()),
                    _ => None,
                }
            }
        }
    };

    // Duplicates are errors here (add_to_config would skip them silently).
    for m in &config.models {
        if m.is_named(&name) {
            return Err(ActionError::Conflict(format!(
                "a model named '{name}' is already in the config"
            )));
        }
        if same_file(&config.data_path(&m.path), &file) {
            return Err(ActionError::Conflict(format!(
                "{} is already in the config as '{}'",
                file.display(),
                m.effective_name()
            )));
        }
    }

    let rel = |p: &Path| config.relative_to_data_root(p);
    let out = crate::download::add_to_config(
        config,
        vec![crate::config::ModelConfig {
            name: Some(name),
            path: rel(&file),
            family: req.family,
            classes: classes.map(|c| rel(&c)),
            ..Default::default()
        }],
    );
    let mut msg = describe_outcomes(&out);
    if req.family != ModelFamilyKind::Auto {
        msg.push_str(&format!(" (family {})", req.family));
    }
    Ok(msg)
}

fn describe_outcomes(out: &[crate::download::AddOutcome]) -> String {
    out.iter()
        .map(|o| match o {
            crate::download::AddOutcome::Added {
                name,
                enabled: true,
            } => {
                format!("added '{name}' to the config (enabled; restart to load it)")
            }
            crate::download::AddOutcome::Added { name, .. } => {
                format!("added '{name}' to the config (disabled; enable it in the Models card)")
            }
            crate::download::AddOutcome::Skipped { name } => {
                format!("'{name}' is already in the config")
            }
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Download what `config` needs (respecting `allow_large_downloads`): used after the config
/// page changes a device to a downloadable option. Returns the queued resource titles. Our OpenVINO is
/// left out where it would not be used (`resolve::needed_here`), and with `auto_download` off also while
/// one is loaded: the model runs on that. With it on, so is what was lost too often
/// (`Provisioner::count_lost`).
pub fn queue_needs(ctx: &ResourcesCtx, config: &Config) -> Vec<String> {
    let installed = installed_snapshot(Some(ctx), config);
    let r = resolve::needed_here(config, &installed);
    let mut jobs = manager::jobs_for(&r, &r.needs, &config.data_root());
    jobs.retain(|j| {
        if config.auto_download {
            ctx.provisioner.count_lost(j) < MAX_LOST_INSTALLS
        } else {
            !(ctx.openvino_loaded && j.resource.kind == ResourceKind::OpenVinoRuntime)
        }
    });
    if jobs.is_empty() {
        return Vec::new();
    }
    let manager = ctx.provisioner.manager_for(config);
    jobs.into_iter()
        .map(|j| {
            let title = j.resource.describe();
            manager.forget(&j.key());
            manager.enqueue(j);
            title
        })
        .collect()
}

#[cfg(test)]
mod custom_model_tests;

#[cfg(test)]
mod remove_tests;

#[cfg(test)]
mod download_tests {
    use super::*;
    use crate::resources::catalog::Flavor;
    use crate::resources::provision::Provisioner;

    /// N113: the user's own model under a catalog model's name, without its class file, is not
    /// offered as a download, and one that is asked for anyway is refused.
    #[test]
    fn a_download_is_refused_over_the_users_own_model() {
        use crate::resources::commands::list_resources;
        use crate::resources::status::{RowState, installed_snapshot, rows};
        let res = catalog::model("IPcam-general").unwrap();
        let root = crate::test_dirs::TempDir::new("own-model");
        let dir = root.join("models");
        std::fs::create_dir_all(&dir).unwrap();
        let config = Config {
            download_dir: Some(root.to_path_buf()),
            auto_download: false,
            models: Vec::new(),
            ..Default::default()
        };
        let provisioner = std::sync::Arc::new(Provisioner::new());
        let provision = std::sync::Arc::new(provisioner.prepare(&config, None));
        let ctx = ResourcesCtx {
            provisioner,
            provision,
            openvino_loaded: false,
            ort_loaded: None,
        };
        let row = || {
            let all = rows(Some(&ctx), &config);
            all.into_iter().find(|r| r.id == res.id).unwrap()
        };
        // `list-resources` says the same as the row.
        let listed = || {
            let hw = crate::backend::detect::HardwareInfo::new("linux", "x86_64", vec![]);
            let text = list_resources(&config, &hw, &installed_snapshot(None, &config));
            let line = text.lines().find(|l| l.contains(res.id));
            line.unwrap().to_string()
        };
        let own = dir.join(res.parts[0].file_name);
        std::fs::write(&own, b"trained here").unwrap();
        let r = row();
        // `installed` is the state without a Download button; none of its buttons either.
        assert_eq!(r.state, RowState::Installed);
        assert!(!r.removable && !r.can_add_to_config && r.update_available.is_none());
        assert_eq!(r.state_text, resolve::own_model_note(&own));
        assert!(listed().contains("your own file"), "{}", listed());
        let e = download(&ctx, &config, res.id, true).unwrap_err();
        assert_eq!(e.status(), 409);
        assert!(e.message().contains("is not the catalog's file"), "{e}");
        assert!(ctx.provisioner.manager().is_none(), "nothing is queued");
        remove(Some(&ctx), &config, res.id).unwrap_err();
        assert_eq!(std::fs::read(&own).unwrap(), b"trained here");

        // A file of the pinned size may be the catalog's: it is offered, and hashed by the download.
        let same_size = std::fs::File::create(&own).unwrap();
        same_size.set_len(res.parts[0].size).unwrap();
        assert_eq!(row().state, RowState::Available);
        assert!(listed().contains("available"), "{}", listed());
    }

    /// CUDA is of no use with one of its two downloads, also while another library is held.
    #[test]
    fn a_download_says_what_becomes_of_it() {
        let cuda = "; CUDA needs both ONNX Runtime CUDA and the NVIDIA libraries";
        let held = Loaded {
            ort_held: true,
            ..Default::default()
        };
        let dir = crate::test_dirs::TempDir::new("actions-download");
        let elsewhere = dir.join("not-loaded");
        for (kind, note) in [
            (ResourceKind::OnnxRuntime(Flavor::Cuda), cuda),
            (ResourceKind::CudaLibs, cuda),
            (ResourceKind::OnnxRuntime(Flavor::Cpu), ""),
        ] {
            assert_eq!(
                after_download(kind, None, Loaded::default(), &elsewhere),
                format!(
                    "if a model needs it, the server restarts by itself to load it; if not, it is \
                     loaded when you switch a model to it or restart the server{note}"
                )
            );
            assert_eq!(
                after_download(kind, None, held, &elsewhere),
                format!(
                    "this process keeps the runtime libraries it loaded first; restart the \
                     service or the program to use what was downloaded, Restart server is not \
                     enough{note}"
                )
            );
        }
        // OpenVINO that this process has loaded is downloaded again: a repair.
        let kind = ResourceKind::OpenVinoRuntime;
        let openvino = Loaded {
            openvino: true,
            ..Default::default()
        };
        let text = after_download(kind, None, openvino, &elsewhere);
        assert!(text.contains("Restart server is not enough"), "{text}");
        // What this process loaded is in use: an elevated server never puts the new copy in place,
        // however often it is restarted. Where it loaded another copy, or an ONNX Runtime from
        // elsewhere, the new one is in place at once, and any restart loads it.
        use crate::backend::load_guard::{Class, Elevation, with_test_policy};
        let in_use = dir.join("loaded");
        std::fs::create_dir_all(&in_use).unwrap();
        let manifest = r#"{"id": "any", "version": "1", "sha256": [], "files": []}"#;
        std::fs::write(in_use.join(manager::MANIFEST_FILE), manifest).unwrap();
        manager::before_load(&in_use);
        let server = "blue-onyx-prism";
        with_test_policy(
            server,
            Class::LoadsRuntime,
            Elevation::Administrator,
            || {
                let ort = ResourceKind::OnnxRuntime(Flavor::Cpu);
                for (kind, old, loaded) in [
                    (kind, None, openvino),
                    (kind, Some("1"), openvino),
                    (ort, None, held),
                ] {
                    let text = after_download(kind, old, loaded, &in_use);
                    assert!(text.contains("once without administrator rights"), "{text}");
                    assert!(!text.contains("restart the service"), "{text}");
                    let text = after_download(kind, old, loaded, &elsewhere);
                    assert!(
                        text.contains("restart the service or the program"),
                        "{text}"
                    );
                    assert!(!text.contains("rights"), "{text}");
                }
            },
        );
        let text = after_download(kind, None, held, &elsewhere);
        assert!(text.contains("the server restarts by itself"), "{text}");
        for kind in [ResourceKind::BenchImages, ResourceKind::Tool] {
            let text = after_download(kind, None, held, &elsewhere);
            assert_eq!(text, "used the next time it is needed, without a restart");
        }
    }
}
