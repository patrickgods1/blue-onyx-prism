//! Installed-state detection, the only I/O of the resolver: [`detect_installed`] reads what is under
//! the download root ([`download_root`]) and beside the configured models into an [`Installed`]
//! snapshot. Also here, as it asks the environment: whether our OpenVINO would be used at all
//! ([`openvino_unused`]), and what this machine needs in view of that ([`needed_here`]).

use super::super::catalog::{self, Flavor, ResourceKind};
use super::super::{export, extract, manager};
use super::{Installed, Resolution, catalog_model_for, model_files, needed};
use crate::backend::detect::GpuVendor;
use crate::backend::select::RuntimeProbe;
use crate::config::Config;
use std::path::{Path, PathBuf};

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
        || (!dir.join(manager::MANIFEST_FILE).exists() && dir.join(extract::VERSION_FILE).is_file())
}

/// The manifest of `id` in `dir`, when there is one and the files it lists are intact.
fn intact_manifest(dir: &Path, id: &str) -> Option<manager::Manifest> {
    let path = dir.join(manager::MANIFEST_FILE);
    manager::read_manifest(&path)
        .filter(|m| m.id == id && manager::install_damage(&path, dir).is_none())
}

/// The `VERSION` marker of an install directory, when present and non-empty.
fn version_file(dir: &Path) -> Option<String> {
    std::fs::read_to_string(dir.join(extract::VERSION_FILE))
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

/// An OpenVINO in the data root `root` would not be used, there or yet to be downloaded:
/// `OPENVINO_INSTALL_DIR` names another folder, without OpenVINO. Not said where the system has one:
/// that one may not load, and the server starts without a runtime only where none is there or one is
/// planned.
pub(crate) fn openvino_unused(root: &Path) -> bool {
    use crate::backend::libs;
    let ours = root.join(libs::BUNDLED_DIR_NAME);
    libs::openvino_dir_instead_of(&ours).is_some() && libs::openvino_source(None).is_none()
}

/// [`needed`] on this machine for a server, without our OpenVINO where it would not be used
/// ([`openvino_unused`]): nothing waits for it, a model says instead why it does not load.
pub(in crate::resources) fn needed_here(config: &Config, installed: &Installed) -> Resolution {
    let mut r = needed(config, crate::backend::detect::hardware(), installed);
    if openvino_unused(&config.data_root()) {
        let openvino = ResourceKind::OpenVinoRuntime;
        r.needs.retain(|n| n.resource.kind != openvino);
    }
    r
}

/// Snapshot of what is installed under `root` (see [`download_root`]) for `config`.
/// `probe` is the live runtime probe of a running service, if any.
pub fn detect_installed(config: &Config, root: &Path, probe: Option<RuntimeProbe>) -> Installed {
    let mut out = Installed {
        probe,
        ..Installed::default()
    };

    // OpenVINO: our install, or a user-managed one in `openvino_dir` or in the folder that
    // `OPENVINO_INSTALL_DIR` names, which wins over ours. The system's never counts: it may be too
    // old or not load. Where it does load, models run on it while ours is missing
    // (`registry::plan`).
    let ov_dir = root.join(crate::backend::libs::BUNDLED_DIR_NAME);
    let user_ov = config.usable_openvino_dir().is_some()
        || crate::backend::libs::openvino_dir_instead_of(&ov_dir)
            .is_some_and(|dir| crate::backend::libs::holds_openvino(&dir));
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
        let has_manifest = dir.join(manager::MANIFEST_FILE).is_file();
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
        !cuda_dir.join(manager::MANIFEST_FILE).is_file() && dir_non_empty(&cuda_dir);
    if cuda_manifest.is_some() || cuda_unlisted {
        out.resources.insert(catalog::CUDA_LIBS_ID.to_string());
        record_versions(&mut out, &cuda_dir, catalog::CUDA_LIBS_ID);
    }

    // Model files, spelled as in the config. An exported model's file from another version (the
    // old RF-DETR large download) does not count: it needs an export.
    for m in config.enabled_models() {
        for p in model_files(m) {
            let abs = config.data_path(&p);
            if abs.is_file() && export::pending_export(&abs).is_none() {
                out.files.insert(p);
            }
        }
    }
    record_model_versions(&mut out, config);
    out
}

/// Versions of the runtime `id` installed in `dir`: the manifest's (else the `VERSION` file's),
/// and one downloaded for the next start ([`manager::staged_version`]).
fn record_versions(out: &mut Installed, dir: &Path, id: &str) {
    let version = intact_manifest(dir, id).map(|m| m.version).or_else(|| {
        (!dir.join(manager::MANIFEST_FILE).is_file())
            .then(|| version_file(dir))
            .flatten()
    });
    if let Some(v) = version {
        out.versions.insert(id.to_string(), v);
    }
    if let Some(v) = manager::staged_version(id, dir) {
        out.staged.insert(id.to_string(), v);
    }
}

/// Versions of catalog models from their manifests (`.<model>.installed.json`): per enabled
/// model, the one in its own folder ([`Installed::model_versions`], what the resolver updates),
/// and per resource the one in `models_dir` ([`Installed::versions`], for the Resources card and
/// `list-resources`). A model file without a manifest (placed by hand, or by an older release), or
/// saved over the one it describes (`manager::downloaded_version`), records nothing, so it is never
/// replaced on a guess.
fn record_model_versions(out: &mut Installed, config: &Config) {
    use manager::{downloaded_version, is_own_model};
    for m in config.enabled_models() {
        let Some(res) = catalog_model_for(m) else {
            continue;
        };
        let dir = config.data_path(m.path.parent().unwrap_or(Path::new("")));
        let file = config.data_path(&m.path);
        if let Some(v) = downloaded_version(res, &dir, &file) {
            out.model_versions.insert(m.path.clone(), v);
        } else if is_own_model(res, &dir, &file) {
            out.own_models.insert(m.path.clone());
        }
    }
    let models_dir = config.data_path(&config.models_dir);
    for res in catalog::MODELS {
        if let Some(part) = res.parts.first()
            && let Some(v) = downloaded_version(res, &models_dir, &models_dir.join(part.file_name))
        {
            out.versions.insert(res.id.to_string(), v);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod install_damage_tests;
