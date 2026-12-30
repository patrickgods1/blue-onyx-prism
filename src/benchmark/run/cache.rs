//! Whether a compile came from the runtime's compile cache ([`cache_status`]): the compiled files
//! under the cache root before and after it ([`cache_files`]), in the folders its device writes to
//! ([`cache_scope`]).

use crate::backend::spec::Runtime;
use std::path::{Path, PathBuf};

/// Folder levels below the cache root [`cache_files`] lists: OpenVINO blobs and TensorRT engines
/// are two levels down, in the model's own subfolder
/// (`openvino-<device>-<precision>/<stem>-<key16>/<hash>.blob`, `tensorrt/<stem>-<key16>/...`,
/// [`crate::storage::caches::model_cache_dir`]), ORT's CoreML model cache a few more
/// (`coreml/<COREML_CACHE_KEY>/...`).
const CACHE_DEPTH: usize = 4;

/// Whether `name` is a cache's own bookkeeping rather than a compiled file: the last-use
/// marker, the `model.txt` naming a subfolder's model (written before the compile, so a new
/// subfolder alone is no miss) and a temporary file of either.
fn is_cache_bookkeeping(name: &str) -> bool {
    name == crate::storage::caches::LAST_USED_FILE
        || name == crate::storage::caches::MODEL_FILE
        || crate::fsx::is_temp_name(name)
}

/// Every compiled file under `dir` (down to [`CACHE_DEPTH`] folders; bookkeeping files left
/// out, [`is_cache_bookkeeping`]), as paths relative to it.
pub(super) fn cache_files(dir: &Path) -> std::collections::HashSet<PathBuf> {
    fn walk(root: &Path, dir: &Path, depth: usize, out: &mut std::collections::HashSet<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let path = e.path();
            match e.file_type() {
                Ok(t) if t.is_dir() => {
                    if depth < CACHE_DEPTH {
                        walk(root, &path, depth + 1, out);
                    }
                }
                Ok(_) => {
                    let bookkeeping = e.file_name().to_str().is_some_and(is_cache_bookkeeping);
                    if !bookkeeping && let Ok(rel) = path.strip_prefix(root) {
                        out.insert(rel.to_path_buf());
                    }
                }
                Err(_) => {}
            }
        }
    }
    let mut out = std::collections::HashSet::new();
    walk(dir, dir, 0, &mut out);
    out
}

/// The folders under the cache root a compile on one device writes to ([`cache_scope`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum CacheScope {
    /// Every folder whose name starts with this (`openvino-cpu-`).
    Prefix(String),
    /// This folder (`tensorrt`, `coreml`).
    Folder(&'static str),
}

impl CacheScope {
    /// Whether `rel` (a file path relative to the cache root) is inside the scope's folders.
    pub(super) fn holds(&self, rel: &Path) -> bool {
        let mut parts = rel.components();
        let Some(first) = parts.next().and_then(|c| c.as_os_str().to_str()) else {
            return false;
        };
        // A file directly in the root is in no folder.
        if parts.next().is_none() {
            return false;
        }
        match self {
            CacheScope::Prefix(p) => first.starts_with(p.as_str()),
            CacheScope::Folder(f) => first == *f,
        }
    }
}

/// The cache folders a compile on `device` writes to; None for a runtime that keeps no compile
/// cache (ORT CPU, CUDA, DirectML).
///
/// - OpenVINO: `openvino-<class>-<precision>` ([`crate::backend::device::ov_cache_dir`], set
///   per compile from the precision the plugin reports at that moment). Every precision folder
///   of the device's class counts: the precision is not known out here, and the CPU blob hash
///   ignores it, so the folder is all that tells a CPU f32 blob from a bf16 one.
/// - ORT TensorRT: `tensorrt/` (engines, timing cache). ORT CoreML: `coreml/` (the graph
///   rewrite's copies at its top, the CoreML model cache below).
pub(super) fn cache_scope(device: &crate::backend::device::DeviceInfo) -> Option<CacheScope> {
    use crate::backend::spec::{self, Target};
    match device.runtime {
        Runtime::OpenVino => {
            // The folder name with an empty precision: `openvino-<class>-` (the same cleaning).
            let probe = crate::backend::device::ov_cache_dir(Path::new(""), &device.actual, "x");
            let name = probe.to_string_lossy().into_owned();
            let prefix = name.strip_suffix('x').unwrap_or(&name).to_string();
            Some(CacheScope::Prefix(prefix))
        }
        Runtime::Ort => match spec::parse(&device.spec).ok()?.device()?.target {
            Target::TensorRt => Some(CacheScope::Folder("tensorrt")),
            Target::CoreMl => Some(CacheScope::Folder("coreml")),
            _ => None,
        },
    }
}

/// The cache result of a compile on `device` from the files under the cache root before
/// ([`cache_files`]) and after it: "miss" (a file appeared in the device's cache folder,
/// [`cache_scope`]), "hit" (that folder holds files and none is new), "unknown" (it holds none:
/// caching off or failing) or "none" (the runtime keeps no compile cache).
pub(super) fn cache_status(
    before: &std::collections::HashSet<PathBuf>,
    after: &std::collections::HashSet<PathBuf>,
    device: &crate::backend::device::DeviceInfo,
) -> String {
    let Some(mine) = cache_scope(device) else {
        return "none".into();
    };
    let mut any = false;
    for f in after.iter().filter(|f| mine.holds(f)) {
        if !before.contains(f) {
            return "miss".into();
        }
        any = true;
    }
    if any { "hit" } else { "unknown" }.into()
}

#[cfg(test)]
mod tests;
