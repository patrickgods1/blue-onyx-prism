//! Locate the OpenVINO runtime libraries before `Core::new()`.
//!
//! `openvino-finder` searches `OPENVINO_INSTALL_DIR`, `INTEL_OPENVINO_DIR`, then the OS library
//! path (`PATH` / `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH`) and `/opt/intel/openvino*`. It never
//! looks in the executable directory. The folder used is `openvino_dir`, else `openvino` in the data
//! root (archive layout: `runtime/{bin|lib}/<arch>/Release`), when it has the library: on Windows we
//! point `OPENVINO_INSTALL_DIR` at it, on Unix we load `openvino_c` from it by path.
//!
//! On Windows `openvino_c.dll` is opened by absolute path, which does not make the loader search
//! that DLL's directory for its own dependencies (`openvino.dll`, `tbb12.dll`, plugins), so the
//! runtime bin directories are also prepended to `PATH`.
//!
//! On Linux the archive's libraries have no `$ORIGIN` RUNPATH, so `libopenvino_c.so`'s
//! dependency `libopenvino.so.2640` (and its `libtbb.so.12`) only resolve through
//! `LD_LIBRARY_PATH`, which glibc reads once at process start. We therefore preload the
//! dependency chain by absolute path (TBB, then libopenvino) with `RTLD_NOW | RTLD_GLOBAL` and
//! keep the handles for the process lifetime; later loads (`libopenvino_c`, plugins, frontends)
//! find those dependencies among the already-loaded objects by soname. On macOS the same
//! preload is harmless (dyld matches loaded images by install name) and `setup-openvino`
//! additionally installs TBB next to libopenvino for `@rpath` resolution.
//!
//! # Trust boundary
//!
//! Every shared library this module (and `ort.rs` / `detect.rs` through it) loads runs its
//! initializers with the privileges of the service: anyone who can write the runtime
//! directories owns the process. Those directories are the configured `openvino_dir` /
//! `onnxruntime_dir`, `<download root>/openvino`, `<download root>/onnxruntime/<flavor>` and
//! `<download root>/onnxruntime/cuda-libs` (plus `ORT_DYLIB_PATH` and `OPENVINO_INSTALL_DIR`
//! when set). Keep them writable by the service account and administrators only; the
//! downloader verifies every archive's SHA-256 before extracting into them.
//!
//! Nothing is ever loaded from the current working directory: libraries are opened by absolute
//! path (`open_path`) or, for OS-provided ones such as the NVIDIA driver, by bare name with
//! the loader restricted to the system and registered directories (`open_system`). On
//! Windows `harden_dll_search` removes the working directory and `PATH` from the process-wide
//! default DLL search (`SetDefaultDllDirectories`), and the runtime directories are added with
//! `AddDllDirectory` ([`register_dll_dir`]) so that the dependencies of a loaded DLL
//! (`openvino.dll`, `tbb12.dll`, `DirectML.dll`, the CUDA DLLs) still resolve. CUDA libraries
//! of a system install are probed by absolute path in the explicitly enumerated library path
//! (`cuda_search_dirs`) and kept loaded, never by bare name.
//!
//! Its parts, their items re-exported here for the callers outside:
//! - `loader`: opening a library and reading its symbols, the DLL search and the `PATH` on Windows;
//! - `ov`: OpenVINO: its folder, the environment and the preload before `Core::new()`
//!   ([`prepare_environment`]), what is said when it is not found;
//! - `onnxruntime`: finding the ONNX Runtime library and its flavor;
//! - `cuda`: the CUDA libraries: preloading `cuda-libs`, finding a system install.
//!
//! This file holds what they share: the name of the library path variable, the notes for
//! `diagnostics()` and the choice among versioned library names (`pick_library`).

use crate::sync::LockExt;
use std::sync::Mutex;

mod cuda;
mod loader;
mod onnxruntime;
mod ov;

#[cfg(any(feature = "onnxruntime", all(test, windows)))]
pub(crate) use cuda::cuda_search_dirs_here;
#[cfg(any(feature = "onnxruntime", test))]
pub(crate) use cuda::probe_cuda_library;
pub(crate) use cuda::{
    CUDA_LIBS_DIR_NAME, cuda_core_files_present, cuda_libs_preloaded, cuda_libs_tried,
    system_cuda_present,
};
#[cfg(all(test, windows))]
pub(crate) use cuda::{CudaEnv, with_cuda_env, without_system_folders};
pub use cuda::{CudaPreload, cuda_lib_family, cuda_preload_order, preload_cuda_libs};
#[cfg(test)]
pub(crate) use cuda::{cuda_core_libs, cuda_search_dirs, preload_from};
#[cfg(any(all(windows, feature = "onnxruntime"), test))]
pub(crate) use loader::dl_error;
#[cfg(any(feature = "onnxruntime", test))]
pub(crate) use loader::open_path;
pub use loader::register_dll_dir;
#[cfg(feature = "onnxruntime")]
pub(crate) use loader::symbol;
pub(crate) use loader::{child_path, confine_path};
#[cfg(test)]
pub(crate) use loader::{confined_path, original_path, registered_dll_dirs, system_root};
#[cfg(any(windows, target_os = "linux", test))]
pub(crate) use loader::{leak_system, static_symbol};
pub use onnxruntime::{
    ENV_ORT_DYLIB_PATH, ORT_DIR_NAME, OrtLookup, OrtSource, find_onnxruntime_from,
};
pub(crate) use onnxruntime::{
    ORT_ACTIVE_FILE, ORT_FLAVOR_DIRS, find_onnxruntime, find_onnxruntime_with, find_ort_library_in,
    ort_library_file_name, read_active_flavor, read_ort_flavor, write_active_flavor,
};
#[cfg(test)]
pub(crate) use onnxruntime::{ORT_FLAVOR_FILE, default_onnxruntime_dir, pick_ort_library};
#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
pub(crate) use ov::core_set_property_variadic;
pub(crate) use ov::{
    BUNDLED_DIR_NAME, ENV_INSTALL_DIR, diagnostics, holds_a_library, holds_openvino, note_loaded,
    openvino_c_file_name, openvino_dir_from_outside, openvino_dir_instead_of,
    openvino_dir_override_warning, openvino_source,
};
#[cfg(all(test, unix))]
use ov::{LOADED_OPENVINO_C, note_held};
pub use ov::{
    bundled_dir, loaded_openvino_c, openvino_folder_fixed, openvino_install_dir,
    prepare_environment,
};

#[cfg(target_os = "windows")]
pub(super) const ENV_LIBRARY_PATH: &str = "PATH";
#[cfg(target_os = "macos")]
pub(super) const ENV_LIBRARY_PATH: &str = "DYLD_LIBRARY_PATH";
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
pub(super) const ENV_LIBRARY_PATH: &str = "LD_LIBRARY_PATH";

/// What `prepare_environment` decided, for `diagnostics()`.
static NOTES: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn note(s: String) {
    tracing::debug!("{s}");
    NOTES.lock_recover().push(s);
}

/// Pick the file to preload for library `base` (`"openvino"`, `"tbb"`) among the file names
/// of one directory. Versioned soname-style names (`libtbb.so.12`, `libopenvino.2640.dylib`)
/// are preferred, shortest first (the soname rather than the full version); the unversioned
/// development name (`libtbb.so`, `libopenvino.dylib`) is the fallback. Names of other
/// libraries sharing the prefix (`libopenvino_c.so`, `libtbbmalloc.so.2`) never match.
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) fn pick_library<'a>(names: &[&'a str], base: &str) -> Option<&'a str> {
    let prefix = format!("lib{base}.");
    let mut versioned: Vec<&'a str> = Vec::new();
    let mut plain: Option<&'a str> = None;
    for &n in names {
        let Some(rest) = n.strip_prefix(&prefix) else {
            continue;
        };
        // rest: "so", "so.12", "so.12.13", "dylib", "12.dylib", "2026.4.0.dylib"
        if rest == "so" || rest == "dylib" {
            plain = Some(n);
            continue;
        }
        let version = if let Some(v) = rest.strip_prefix("so.") {
            v
        } else if let Some(v) = rest.strip_suffix(".dylib") {
            v
        } else {
            continue;
        };
        if !version.is_empty()
            && version
                .split('.')
                .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        {
            versioned.push(n);
        }
    }
    versioned.sort_by_key(|n| (n.len(), *n));
    versioned.first().copied().or(plain)
}

#[cfg(test)]
mod tests;
