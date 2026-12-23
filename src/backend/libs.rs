//! Locate the OpenVINO runtime libraries before `Core::new()`.
//!
//! `openvino-finder` searches `OPENVINO_INSTALL_DIR`, `INTEL_OPENVINO_DIR`, then the OS library
//! path (`PATH` / `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH`) and `/opt/intel/openvino*`. It never
//! looks in the executable directory, so we point `OPENVINO_INSTALL_DIR` at `<exe_dir>/openvino`
//! (archive layout: `runtime/{bin|lib}/<arch>/Release`) when that folder exists.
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

use crate::sync::LockExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

pub(crate) const BUNDLED_DIR_NAME: &str = "openvino";

pub(crate) const ENV_INSTALL_DIR: &str = "OPENVINO_INSTALL_DIR";
const ENV_INTEL_DIR: &str = "INTEL_OPENVINO_DIR";

#[cfg(target_os = "windows")]
const ENV_LIBRARY_PATH: &str = "PATH";
#[cfg(target_os = "macos")]
const ENV_LIBRARY_PATH: &str = "DYLD_LIBRARY_PATH";
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
const ENV_LIBRARY_PATH: &str = "LD_LIBRARY_PATH";

/// Sub-directories of an install dir that `openvino-finder` probes (same list, same order).
const KNOWN_SUBDIRS: &[&str] = &[
    "runtime/lib/intel64/Release",
    "runtime/lib/intel64",
    "runtime/lib/arm64/Release",
    "runtime/lib/arm64",
    "runtime/lib/aarch64/Release",
    "runtime/lib/aarch64",
    "runtime/lib/armv7l",
    "runtime/lib/armv7l/Release",
    "runtime/bin/intel64/Release",
    "runtime/bin/intel64",
    "runtime/bin/arm64/Release",
    "runtime/bin/arm64",
    "runtime/3rdparty/tbb/bin",
    "runtime/3rdparty/tbb/lib",
];

/// Windows directories holding DLLs that `openvino_c.dll` depends on.
#[cfg(windows)]
const WINDOWS_DLL_SUBDIRS: &[&str] = &["runtime/bin/intel64/Release", "runtime/3rdparty/tbb/bin"];

/// The `openvino_c` library this process loaded: by explicit path (Unix; an elevated run's pinned
/// library on every platform, [`pin_openvino_c`]), or the finder's ([`note_loaded`]).
static LOADED_OPENVINO_C: Mutex<Option<PathBuf>> = Mutex::new(None);

/// The `openvino_c` library this process loaded; before that, what the finder's environment search
/// sees.
pub fn loaded_openvino_c() -> Option<PathBuf> {
    let loaded = LOADED_OPENVINO_C.lock_recover().clone();
    loaded.or_else(|| find_openvino_c(&mut Vec::new()))
}

/// This process set `OPENVINO_INSTALL_DIR` ([`prepare_environment`], Windows only).
static INSTALL_DIR_SET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether this process keeps the OpenVINO folder it has, so that only a process restart applies
/// another `openvino_dir`. openvino-sys never lets go of a library, also of one that was too old
/// or whose core failed. On Windows the folder is fixed even earlier: [`prepare_environment`]
/// leaves an `OPENVINO_INSTALL_DIR` that is set as it is, its own as well (which it sets only to a
/// folder with the library).
pub fn openvino_folder_fixed() -> bool {
    if INSTALL_DIR_SET.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    holds_a_library()
}

/// openvino-sys has a library. It has no question for this, but once it holds one, a load from
/// anywhere succeeds and does nothing. There is never a file below the program's own file, so
/// without one this load fails and changes nothing.
fn holds_a_library() -> bool {
    std::env::current_exe().is_ok_and(|exe| openvino_sys::load_from(exe.join("none")).is_ok())
}

/// After `openvino::Core::new`: when this process has its library from there, and not from the
/// folder [`prepare_environment`] chose, it is `found` ([`found_outside`], asked just before).
pub(crate) fn note_loaded(found: Option<PathBuf>) {
    if holds_a_library() {
        let mut loaded = LOADED_OPENVINO_C.lock_recover();
        if loaded.is_none() {
            *loaded = found;
        }
    }
}

/// What `prepare_environment` decided, for `diagnostics()`.
static NOTES: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn note(s: String) {
    tracing::debug!("{s}");
    NOTES.lock_recover().push(s);
}

/// Set when `OPENVINO_INSTALL_DIR` overrides the configured `openvino_dir` or the bundled
/// runtime (BE-08); see [`openvino_dir_override_warning`].
static OVERRIDE_WARNING: Mutex<Option<String>> = Mutex::new(None);

/// The warning of the last [`prepare_environment`] when an inherited `OPENVINO_INSTALL_DIR`
/// made it ignore the configured `openvino_dir` (or the bundled `<download root>/openvino`),
/// for the status page's runtime section; None when nothing was overridden. Also logged at
/// `warn` when it happens.
pub(crate) fn openvino_dir_override_warning() -> Option<String> {
    OVERRIDE_WARNING.lock_recover().clone()
}

/// What happened / likely cause / next action when `env_dir` (`OPENVINO_INSTALL_DIR`) wins over
/// the configured `explicit` dir or the `bundled` one. None when neither is set, they are the
/// same directory, or this process set the variable itself (`set_here`): a restart of it is then
/// what helps, which the pending changes say.
fn install_dir_override_warning(
    env_dir: &Path,
    explicit: Option<&Path>,
    bundled: Option<&Path>,
    set_here: bool,
) -> Option<String> {
    if set_here {
        return None;
    }
    let (what, dir) = match (explicit, bundled) {
        (Some(e), _) => ("configured OpenVINO folder", e),
        (None, Some(b)) => ("bundled OpenVINO runtime", b),
        (None, None) => return None,
    };
    let canon = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    if canon(dir) == canon(env_dir) {
        return None;
    }
    Some(format!(
        "{what} {} is ignored because {ENV_INSTALL_DIR} is set to {}, so OpenVINO loads from \
         there; the variable was most likely exported by an Intel OpenVINO install's setupvars \
         script and may be a different OpenVINO version; unset {ENV_INSTALL_DIR} for the service \
         (or point it at {}) to use the {what}",
        dir.display(),
        env_dir.display(),
        dir.display()
    ))
}

/// The OpenVINO install folder [`prepare_environment`] would use for `explicit` (config
/// `openvino_dir`), without changing anything: an already-set `OPENVINO_INSTALL_DIR`, else
/// `explicit` (resolved against the exe dir), else `<exe_dir>/openvino` when it exists. None:
/// OpenVINO is looked for in the OS library path (a system install).
pub fn openvino_install_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(v) = std::env::var_os(ENV_INSTALL_DIR).filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(v));
    }
    match explicit {
        Some(e) => Some(crate::resolve_path(e)),
        None => Some(crate::exe_dir().join(BUNDLED_DIR_NAME)).filter(|b| b.is_dir()),
    }
}

/// What OpenVINO would be loaded from for `explicit`: the install folder [`prepare_environment`]
/// chooses, else the library that `openvino::Core::new` finds (the system's). None: there is none.
pub(crate) fn openvino_source(explicit: Option<&Path>) -> Option<PathBuf> {
    openvino_install_dir(explicit)
        .filter(|d| holds_openvino(d))
        .or_else(openvino_sys::library::find)
}

/// The library `openvino::Core::new` is about to load by itself, for [`note_loaded`]: the one it finds
/// when the folder [`prepare_environment`] chose for `explicit` has none. None when that one has: it
/// goes first, and which library is loaded should it fail is not known. None as well when a library was
/// `held` before that call: this process keeps it.
pub(crate) fn found_outside(held: bool, explicit: Option<&Path>) -> Option<PathBuf> {
    if held || openvino_install_dir(explicit).is_some_and(|d| holds_openvino(&d)) {
        return None;
    }
    openvino_sys::library::find()
}

/// The folder `OPENVINO_INSTALL_DIR` names when it was set outside this process: OpenVINO is then
/// loaded from there, whatever the config says.
pub(crate) fn openvino_dir_from_outside() -> Option<PathBuf> {
    let set_here = INSTALL_DIR_SET.load(std::sync::atomic::Ordering::Relaxed);
    std::env::var_os(ENV_INSTALL_DIR)
        .filter(|v| !v.is_empty() && !set_here)
        .map(PathBuf::from)
}

/// Set up environment variables so the finder can locate the runtime (and, on affected Windows
/// CPUs, `ONEDNN_MAX_CPU_ISA`; see [`super::cpu_isa`]).
/// `explicit` (from config `openvino_dir`) wins over `<exe_dir>/openvino`; an already-set
/// `OPENVINO_INSTALL_DIR` is left untouched.
///
/// An error when this process's command may not load OpenVINO from that folder
/// ([`super::load_guard::admit`]: checked first for a command that never loads a runtime, again
/// on the folder after a staged update is swapped in, and on the folder of the `openvino_c`
/// library the finder picks, which is then loaded from there, [`pin_openvino_c`]).
pub fn prepare_environment(explicit: Option<&Path>) -> Result<(), String> {
    use super::load_guard::{Depth, Use, admit};
    admit(Use::Runtime, "the OpenVINO runtime", None)?;
    harden_dll_search();
    NOTES.lock_recover().clear();
    *OVERRIDE_WARNING.lock_recover() = None;
    // Before OpenVINO loads: cap oneDNN's ISA on Windows CPUs whose AMX path faults (decided once).
    if let Some(n) = super::cpu_isa::apply() {
        note(n);
    }
    let existing = std::env::var_os(ENV_INSTALL_DIR).filter(|v| !v.is_empty());
    // The folder chosen here, and whether OPENVINO_INSTALL_DIR still has to name it (Windows).
    let (install_dir, set_env): (Option<PathBuf>, bool) = if let Some(v) = existing {
        let p = PathBuf::from(&v);
        note(format!(
            "{ENV_INSTALL_DIR} already set to {} (left untouched)",
            p.display()
        ));
        let bundled = crate::exe_dir().join(BUNDLED_DIR_NAME);
        let bundled = (explicit.is_none() && bundled.is_dir()).then_some(bundled);
        let warning = install_dir_override_warning(
            &p,
            explicit.map(crate::resolve_path).as_deref(),
            bundled.as_deref(),
            INSTALL_DIR_SET.load(std::sync::atomic::Ordering::Relaxed),
        );
        if let Some(w) = &warning {
            tracing::warn!("{w}");
            note(w.clone());
        }
        *OVERRIDE_WARNING.lock_recover() = warning;
        (Some(p), false)
    } else {
        let chosen = match explicit {
            Some(e) => {
                let e = crate::resolve_path(e);
                if !e.is_dir() {
                    note(format!(
                        "configured openvino_dir {} does not exist",
                        e.display()
                    ));
                }
                Some(e)
            }
            None => {
                let b = crate::exe_dir().join(BUNDLED_DIR_NAME);
                if b.is_dir() {
                    Some(b)
                } else {
                    note(format!("no bundled runtime at {}", b.display()));
                    None
                }
            }
        };
        (chosen, true)
    };

    // Our install: apply an update downloaded while it was in use, and mark it in use so the
    // downloader never swaps it under this process (`resources::manager::in_use`). One without the
    // library is not in use, so that its repair is put in place as soon as it is downloaded; unless
    // the repair waits beside it already. (One that is gone may be put back by `before_load`.)
    use crate::resources::manager::{apply_pending, before_load};
    let marked = install_dir
        .as_deref()
        .is_some_and(|dir| holds_openvino(dir) || !dir.is_dir() || apply_pending(dir));
    // After the swap: the folder as it will be loaded (S1d).
    let judge = |dir: &Path| {
        let tree = Some((dir, Depth::Tree));
        admit(Use::Runtime, "the OpenVINO runtime", tree)
    };
    if let Some(dir) = &install_dir {
        if marked {
            before_load(dir);
        }
        judge(dir)?;
    }
    // From here on only a folder that has the library now; one whose library came after the question
    // above is marked too. One that gets it later is loaded by the generation its download starts.
    let install_dir = install_dir.filter(|dir| {
        let there = holds_openvino(dir);
        if !there {
            let file = openvino_c_file_name();
            note(format!("no {file} under {}", dir.display()));
        }
        there
    });
    if let Some(dir) = install_dir.as_deref().filter(|_| !marked) {
        before_load(dir);
        super::load_guard::forget(dir);
        judge(dir)?;
    }
    // Windows: the finder reads OPENVINO_INSTALL_DIR. Never set to a folder without the library:
    // the finder would go on to the next place, and later calls, which leave the variable alone,
    // could name no other folder. Unix: the library is loaded by explicit path below instead,
    // because this also runs in later registry generations (after a runtime download) while other
    // threads exist, where `setenv` is not sound.
    #[cfg(windows)]
    if set_env && let Some(dir) = &install_dir {
        // SAFETY: the Windows environment block is protected by a lock (SetEnvironmentVariableW),
        // so this is sound even with other threads running.
        unsafe { std::env::set_var(ENV_INSTALL_DIR, dir) };
        INSTALL_DIR_SET.store(true, std::sync::atomic::Ordering::Relaxed);
        note(format!("set {ENV_INSTALL_DIR}={}", dir.display()));
    }
    #[cfg(not(windows))]
    let _ = set_env;
    #[cfg(windows)]
    if let Some(dir) = &install_dir {
        let dirs: Vec<PathBuf> = WINDOWS_DLL_SUBDIRS
            .iter()
            .map(|s| dir.join(s))
            .filter(|d| d.is_dir())
            .collect();
        prepend_to_path(&dirs);
    }
    #[cfg(unix)]
    if let Some(dir) = &install_dir {
        preload_dependencies(dir);
        if let Some(lib_dir) = lib_dir_of(dir) {
            let lib = lib_dir.join(openvino_c_file_name());
            match openvino_sys::library::load_from(&lib) {
                Ok(()) => {
                    note(format!("loaded {}", lib.display()));
                    let mut g = LOADED_OPENVINO_C.lock_recover();
                    if g.is_none() {
                        *g = Some(lib.clone());
                    }
                }
                Err(e) => note(format!("loading {} failed: {e}", lib.display())),
            }
        }
    }
    #[cfg(not(any(windows, unix)))]
    let _ = &install_dir;
    pin_openvino_c()
}

/// S1d: the `openvino_c` library `openvino::Core::new` would load is the one the finder picks
/// (`OPENVINO_BUILD_DIR`, `OPENVINO_INSTALL_DIR`, `INTEL_OPENVINO_DIR`, then the library path),
/// which need not be in the folder chosen above. Check that library's folder, then load it from
/// that path now, so `Core::new` uses exactly what was checked. Only in a run whose folders are
/// checked ([`super::load_guard::checks_folders`]); nothing when this process loaded one
/// already or none is found (`Core::new` then says so).
fn pin_openvino_c() -> Result<(), String> {
    use super::load_guard::{Depth, Use, admit};
    if !super::load_guard::checks_folders() || LOADED_OPENVINO_C.lock_recover().is_some() {
        return Ok(());
    }
    let Some(lib) = openvino_sys::library::find() else {
        return Ok(());
    };
    if let Some(dir) = lib.parent() {
        admit(
            Use::Runtime,
            "the OpenVINO runtime",
            Some((dir, Depth::Tree)),
        )?;
    }
    match openvino_sys::library::load_from(&lib) {
        Ok(()) => {
            note(format!("loaded {}", lib.display()));
            let mut g = LOADED_OPENVINO_C.lock_recover();
            if g.is_none() {
                *g = Some(lib);
            }
        }
        Err(e) => note(format!("loading {} failed: {e}", lib.display())),
    }
    Ok(())
}

/// OpenVINO can be loaded from the install folder `dir`: `openvino_c` is where the finder looks. A
/// configured folder without it is used as if none were configured
/// ([`crate::config::Config::usable_openvino_dir`]).
pub(crate) fn holds_openvino(dir: &Path) -> bool {
    lib_dir_of(dir).is_some()
}

/// Directory holding `openvino_c` inside an install dir (same probe order as the finder).
fn lib_dir_of(install_dir: &Path) -> Option<PathBuf> {
    let file = openvino_c_file_name();
    KNOWN_SUBDIRS
        .iter()
        .filter(|s| !s.contains("3rdparty"))
        .map(|s| install_dir.join(s))
        .find(|d| d.join(&file).is_file())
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

/// Absolute paths to preload, in order: TBB (from the lib dir when `setup-openvino` mirrored
/// it there, else `runtime/3rdparty/tbb/lib`), then libopenvino. Missing pieces are skipped.
#[cfg_attr(not(unix), allow(dead_code))]
fn preload_plan(install_dir: &Path) -> Vec<PathBuf> {
    let Some(lib_dir) = lib_dir_of(install_dir) else {
        return Vec::new();
    };
    let list = |d: &Path| -> Vec<String> {
        std::fs::read_dir(d)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter_map(|e| e.file_name().to_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default()
    };
    let pick = |d: &Path, base: &str| -> Option<PathBuf> {
        let names = list(d);
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        pick_library(&refs, base).map(|n| d.join(n))
    };
    let mut plan = Vec::new();
    let tbb = pick(&lib_dir, "tbb")
        .or_else(|| pick(&install_dir.join("runtime/3rdparty/tbb/lib"), "tbb"));
    plan.extend(tbb);
    plan.extend(pick(&lib_dir, "openvino"));
    plan
}

/// Handles of preloaded libraries; never dropped so the objects stay loaded for the process.
#[cfg(unix)]
static PRELOADED: Mutex<Vec<libloading::os::unix::Library>> = Mutex::new(Vec::new());

/// Load the OpenVINO dependency chain by absolute path (see the module docs). Failures are
/// only noted: if the libraries are reachable some other way, `Core::new()` still works, and
/// if not, its error plus `diagnostics()` tell the story.
#[cfg(unix)]
fn preload_dependencies(install_dir: &Path) {
    use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_NOW};
    let mut loaded = PRELOADED.lock_recover();
    if !loaded.is_empty() {
        return;
    }
    for path in preload_plan(install_dir) {
        // SAFETY: loading OpenVINO's own runtime libraries (TBB, libopenvino) from the
        // configured install dir; their initializers are the same ones that would run when
        // openvino-sys loads libopenvino_c. The handles are kept for the process lifetime, so
        // no symbol from them can outlive its library.
        match unsafe { Library::open(Some(&path), RTLD_NOW | RTLD_GLOBAL) } {
            Ok(lib) => {
                note(format!("preloaded {}", path.display()));
                loaded.push(lib);
            }
            Err(e) => note(format!(
                "could not preload {}: {}",
                path.display(),
                dl_error(&e)
            )),
        }
    }
}

/// Result of the one-time `SetDefaultDllDirectories` call (Windows), for diagnostics.
#[cfg(windows)]
static DLL_SEARCH_HARDENED: OnceLock<Result<(), String>> = OnceLock::new();

/// Restrict the process-wide default DLL search to the application directory, `System32` and
/// the directories registered with [`register_dll_dir`]: the working directory and `PATH` are
/// no longer consulted by bare-name `LoadLibrary` calls or when a loaded DLL's imports are
/// resolved (BE-01). The working directory also leaves the search orders that do not follow
/// that default (a DLL loaded by path with `LOAD_WITH_ALTERED_SEARCH_PATH`, [`open_path`]):
/// `SetDllDirectoryW("")`. Idempotent; the first call does the work, later calls return at
/// once. A no-op on other platforms (their loaders never search the working directory).
pub(crate) fn harden_dll_search() {
    #[cfg(windows)]
    {
        DLL_SEARCH_HARDENED.get_or_init(|| {
            use windows::Win32::System::LibraryLoader::{
                LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, SetDefaultDllDirectories, SetDllDirectoryW,
            };
            // SAFETY: a plain kernel32 call with a static NUL-terminated empty string; it only
            // takes the working directory out of this process's DLL search order.
            if let Err(e) = unsafe { SetDllDirectoryW(windows::core::w!("")) } {
                tracing::warn!("SetDllDirectoryW(\"\") failed: {e}");
            }
            // SAFETY: a plain kernel32 call that only changes the loader's search policy for
            // this process; it has no memory-safety preconditions.
            let r = unsafe { SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) }
                .map_err(|e| e.to_string());
            match &r {
                Ok(()) => tracing::debug!(
                    "DLL search restricted to the application directory, System32 and \
                     registered runtime directories"
                ),
                Err(e) => tracing::warn!("SetDefaultDllDirectories failed: {e}"),
            }
            r
        });
    }
}

/// Directories added to the DLL search with `AddDllDirectory` (Windows); the cookies are kept
/// for the process lifetime.
#[cfg(windows)]
static DLL_DIRS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// The directories [`register_dll_dir`] added so far (tests; always empty off Windows).
#[cfg(test)]
pub(crate) fn registered_dll_dirs() -> Vec<PathBuf> {
    #[cfg(windows)]
    {
        DLL_DIRS.lock_recover().clone()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// Make `dir` (absolute) part of the DLL search for bare-name loads and for the dependencies
/// of DLLs loaded later (`AddDllDirectory`); registering a directory twice is a no-op. Call it
/// for every runtime directory (OpenVINO bin dirs, the ONNX Runtime flavor dir, `cuda-libs`)
/// because `harden_dll_search` takes `PATH` out of the search. A no-op on other platforms.
pub fn register_dll_dir(dir: &Path) {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows::Win32::System::LibraryLoader::AddDllDirectory;
        use windows::core::PCWSTR;
        harden_dll_search();
        let dir = std::path::absolute(dir).unwrap_or_else(|_| dir.to_path_buf());
        let mut known = DLL_DIRS.lock_recover();
        let same = |a: &Path| a.as_os_str().eq_ignore_ascii_case(dir.as_os_str());
        if known.iter().any(|d| same(d)) {
            return;
        }
        let wide: Vec<u16> = dir
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is a NUL-terminated UTF-16 string that outlives the call; the loader
        // copies the path, and the returned cookie is intentionally never removed.
        let cookie = unsafe { AddDllDirectory(PCWSTR(wide.as_ptr())) };
        if cookie.is_null() {
            note(format!(
                "AddDllDirectory({}) failed: {}",
                dir.display(),
                windows::core::Error::from_thread()
            ));
        } else {
            note(format!("registered {} for DLL loading", dir.display()));
            known.push(dir);
        }
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
    }
}

/// `PATH` as it was before the first [`prepend_to_path`] (Windows), see [`original_path`].
#[cfg(windows)]
static ORIGINAL_PATH: OnceLock<std::ffi::OsString> = OnceLock::new();

/// The process `PATH` from before this module prepended the runtime directories to it (BE-15),
/// for child processes that must not resolve DLLs from the service's OpenVINO / TBB / CUDA
/// copies first: `Command::env("PATH", original)` when this returns `Some`. None when `PATH`
/// was never changed, which is always the case outside Windows (there the child inherits the
/// unchanged `PATH`).
pub(crate) fn original_path() -> Option<std::ffi::OsString> {
    #[cfg(windows)]
    {
        ORIGINAL_PATH.get().cloned()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// The folders of a confined `PATH` (S1d, pure): Windows' own default `PATH` entries under the
/// Windows folder `system_root` (System32, the Windows folder, `System32\Wbem`,
/// `System32\WindowsPowerShell\v1.0`), which only administrators may change. Kept rather than
/// naming each helper program by full path: the helpers already start by full path
/// (`crate::command::system32`, `system_info::windows_powershell_exe`), and a program a child
/// starts by name still finds the system's own.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn confined_path(system_root: &Path) -> Vec<PathBuf> {
    let s32 = system_root.join("System32");
    vec![
        s32.clone(),
        system_root.to_path_buf(),
        s32.join("Wbem"),
        s32.join("WindowsPowerShell").join("v1.0"),
    ]
}

/// The Windows folder (`SystemRoot`, else `C:\Windows`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn system_root() -> PathBuf {
    std::env::var_os("SystemRoot")
        .filter(|v| !v.is_empty())
        .map_or_else(|| PathBuf::from("C:\\Windows"), PathBuf::from)
}

/// The `PATH` a child process gets (`Command::env("PATH", ..)` when `Some`): in a run whose
/// folders are checked (elevated, Windows) the confined one ([`confined_path`]), no runtime
/// folder in it; else [`original_path`].
pub(crate) fn child_path() -> Option<std::ffi::OsString> {
    #[cfg(windows)]
    if super::load_guard::checks_folders() {
        return std::env::join_paths(confined_path(&system_root())).ok();
    }
    original_path()
}

/// The `PATH` this process started with, kept by [`confine_path`]: where an elevated run still
/// looks for a system CUDA, cuDNN or TensorRT install ([`cuda_search_dirs_here`]).
#[cfg(windows)]
static PATH_BEFORE_CONFINING: OnceLock<std::ffi::OsString> = OnceLock::new();

/// S1d (Windows): in a run whose folders are checked, this process's `PATH` becomes
/// [`confined_path`]; folders added later are admitted ones ([`prepend_to_path`]). A library
/// loaded with `LOAD_WITH_ALTERED_SEARCH_PATH` (ONNX Runtime's CUDA and TensorRT providers load
/// cuFFT, cuBLASLt, nvonnxparser and nvinfer_plugin by name) still searches every `PATH` folder,
/// which no check covered. Once per process, right after the command's policy is set
/// ([`super::load_guard::install`]). Nothing elsewhere (Unix reads `LD_LIBRARY_PATH` at start).
pub(crate) fn confine_path() {
    #[cfg(windows)]
    {
        // A command that loads and starts nothing keeps its PATH (N2): it has no use for one.
        use super::load_guard::{Use, checks_folders, uses_none};
        if !checks_folders() || uses_none(&[Use::Runtime, Use::Tools]) {
            return;
        }
        static CONFINED: OnceLock<()> = OnceLock::new();
        CONFINED.get_or_init(|| {
            let Ok(joined) = std::env::join_paths(confined_path(&system_root())) else {
                return;
            };
            PATH_BEFORE_CONFINING.get_or_init(|| std::env::var_os("PATH").unwrap_or_default());
            ORIGINAL_PATH.get_or_init(|| joined.clone());
            // SAFETY: called from `load_guard::install`, the first thing a command does on its
            // thread, before it starts any thread of its own that could read the environment
            // (the same moment `prepare_environment` relies on).
            unsafe { std::env::set_var("PATH", &joined) };
            note(format!(
                "PATH confined to {} (an elevated run)",
                joined.to_string_lossy()
            ));
        });
    }
}

/// Prepend `dirs` to `PATH` (for child processes and anything that enumerates `PATH` itself)
/// and register them for DLL loading ([`register_dll_dir`]), skipping entries already present.
#[cfg(windows)]
fn prepend_to_path(dirs: &[PathBuf]) {
    for d in dirs {
        register_dll_dir(d);
    }
    let current = std::env::var_os("PATH").unwrap_or_default();
    let existing: Vec<PathBuf> = std::env::split_paths(&current).collect();
    let same = |a: &Path, b: &Path| a.as_os_str().eq_ignore_ascii_case(b.as_os_str());
    let new: Vec<PathBuf> = dirs
        .iter()
        .filter(|d| !existing.iter().any(|e| same(e, d)))
        .cloned()
        .collect();
    if new.is_empty() {
        return;
    }
    let joined = match std::env::join_paths(new.iter().chain(existing.iter())) {
        Ok(j) => j,
        Err(e) => {
            note(format!("could not extend PATH: {e}"));
            return;
        }
    };
    ORIGINAL_PATH.get_or_init(|| current.clone());
    // SAFETY: see `prepare_environment`.
    unsafe { std::env::set_var("PATH", joined) };
    for d in &new {
        note(format!("prepended {} to PATH", d.display()));
    }
}

/// `ov_core_set_property(core, device, key, value)` called with its real, variadic C signature.
///
/// The C API declares `ov_core_set_property(const ov_core_t*, const char* device, ...)`, but
/// openvino-sys 0.11 binds (and, with runtime linking, calls) it as a fixed 4-argument function.
/// On x86_64 and Linux/Windows aarch64 both conventions pass the extra pointers in the same
/// registers, but Apple arm64 passes variadic arguments on the stack, so the plugin reads
/// garbage keys ("Unsupported property ...") and can crash. This looks the symbol up in the
/// already-loaded `openvino_c` and calls it as variadic.
#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
pub(crate) fn core_set_property_variadic(
    core: &openvino::Core,
    device: &str,
    key: &str,
    value: &str,
) -> Result<(), String> {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    type SetProperty = unsafe extern "C" fn(*const c_void, *const c_char, ...) -> c_int;
    type LastErr = unsafe extern "C" fn() -> *const c_char;
    // `openvino::Core` (0.11) is a struct whose only field is the `*mut ov_core_t` and has no
    // public getter for it. Cargo.toml pins `openvino` exactly (`=0.11.0`), so the layout cannot
    // change under a `cargo update`; the asserts catch a deliberate bump (BE-11).
    const _: () = assert!(
        std::mem::size_of::<openvino::Core>() == std::mem::size_of::<*const c_void>()
            && std::mem::align_of::<openvino::Core>() == std::mem::align_of::<*const c_void>()
    );

    let path =
        loaded_openvino_c().ok_or_else(|| format!("{} not found", openvino_c_file_name()))?;
    let cstr = |s: &str| CString::new(s).map_err(|e| format!("invalid string {s:?}: {e}"));
    let (device, key, value) = (cstr(device)?, cstr(key)?, cstr(value)?);
    // SAFETY: `path` is the openvino_c library openvino-sys already loaded (Core exists), so
    // this only bumps its reference count. The symbol types match the C declarations in
    // ov_core.h / ov_common.h. The core pointer is read from `openvino::Core`, whose single
    // field is that pointer (size and alignment asserted above); `core` outlives the call and
    // the C strings are NUL-terminated and alive for the call.
    unsafe {
        let lib = open_path(&path)?;
        let set = symbol::<SetProperty>(&lib, b"ov_core_set_property\0")?;
        let raw: *const c_void = std::mem::transmute_copy(core);
        let status = set(raw, device.as_ptr(), key.as_ptr(), value.as_ptr());
        if status == 0 {
            return Ok(());
        }
        let msg = lib
            .get::<LastErr>(b"ov_get_last_err_msg\0")
            .ok()
            .map(|f| f())
            .filter(|p| !p.is_null())
            .map(|p| CStr::from_ptr(p).to_string_lossy().into_owned())
            .unwrap_or_default();
        Err(format!("status {status}: {msg}"))
    }
}

/// Directory that would be used for the bundled runtime, if present.
pub fn bundled_dir() -> Option<PathBuf> {
    let d = crate::exe_dir().join(BUNDLED_DIR_NAME);
    d.is_dir().then_some(d)
}

/// File name of the OpenVINO C library on this OS (`openvino_c.dll`, `libopenvino_c.so`, ...).
pub(crate) fn openvino_c_file_name() -> String {
    format!(
        "{}openvino_c{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    )
}

/// Mirror of the env-var based part of the `openvino-finder` search; returns the first hit.
fn find_openvino_c(checked: &mut Vec<String>) -> Option<PathBuf> {
    let file = openvino_c_file_name();
    for var in [ENV_INSTALL_DIR, ENV_INTEL_DIR] {
        match std::env::var_os(var).filter(|v| !v.is_empty()) {
            Some(v) => {
                let root = PathBuf::from(v);
                checked.push(format!(
                    "{var}={} (runtime/lib|bin/<arch>[/Release])",
                    root.display()
                ));
                for sub in KNOWN_SUBDIRS {
                    let p = root.join(sub).join(&file);
                    if p.is_file() {
                        return Some(p);
                    }
                }
            }
            None => checked.push(format!("{var} (unset)")),
        }
    }
    match std::env::var_os(ENV_LIBRARY_PATH) {
        Some(path) => {
            checked.push(format!("{ENV_LIBRARY_PATH} entries"));
            for d in std::env::split_paths(&path) {
                let p = d.join(&file);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
        None => checked.push(format!("{ENV_LIBRARY_PATH} (unset)")),
    }
    None
}

/// Human readable summary of where the runtime was looked for (used in error messages).
pub(crate) fn diagnostics() -> String {
    let mut checked = Vec::new();
    let found = find_openvino_c(&mut checked);
    let notes = NOTES.lock_recover().clone();
    let mut s = format!(
        "OpenVINO runtime lookup for {}: checked {}.",
        openvino_c_file_name(),
        checked.join(", ")
    );
    if !notes.is_empty() {
        s.push_str(&format!(" Environment setup: {}.", notes.join("; ")));
    }
    match found {
        Some(p) => s.push_str(&format!(
            " Found {} (if loading still fails, a dependent library or plugin next to it is missing).",
            p.display()
        )),
        None => s.push_str(&format!(
            " {} was NOT found there (system dirs such as /opt/intel/openvino may still be probed). \
             Run `blue-onyx-prism setup-openvino` to download the runtime into {}.",
            openvino_c_file_name(),
            crate::exe_dir().join(BUNDLED_DIR_NAME).display()
        )),
    }
    s
}

// ---------------------------------------------------------------------------------------------
// ONNX Runtime library lookup (pure apart from directory listings; shared with
// `setup-onnxruntime` and the download manager). Layout under `<exe_dir>/onnxruntime/`:
// - one directory per installed flavor (`cpu/`, `cuda/`, `directml/`, `coreml/`), each holding
//   the shared library (plus provider libraries / DirectML.dll) flat and a `flavor.txt`;
// - `active.txt` naming the flavor this process loads (a process can load only one);
// - legacy (before phase 7.2): the libraries flat in `onnxruntime/` itself, with `flavor.txt`.
// ---------------------------------------------------------------------------------------------

/// Folder next to the executable that `setup-onnxruntime` installs into.
pub const ORT_DIR_NAME: &str = "onnxruntime";
/// File in the ONNX Runtime folder naming the installed flavor (`cpu`, `cuda`, `directml`,
/// `coreml`).
pub(crate) use crate::resources::extract::FLAVOR_FILE as ORT_FLAVOR_FILE;
/// Environment variable `ort` itself honors: the path of the ONNX Runtime library (or, for us, a
/// directory holding it).
pub const ENV_ORT_DYLIB_PATH: &str = "ORT_DYLIB_PATH";

/// File name of the ONNX Runtime shared library on this OS (`onnxruntime.dll`,
/// `libonnxruntime.so`, `libonnxruntime.dylib`). Installs may carry only a versioned name
/// (`libonnxruntime.so.1.24.4`, `libonnxruntime.1.24.4.dylib`); [`find_ort_library_in`] accepts
/// those too.
pub(crate) fn ort_library_file_name() -> &'static str {
    if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_vendor = "apple") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

/// `<exe_dir>/onnxruntime`.
pub(crate) fn default_onnxruntime_dir() -> PathBuf {
    crate::exe_dir().join(ORT_DIR_NAME)
}

/// Pick the ONNX Runtime library among the file names of one directory: the plain name
/// ([`ort_library_file_name`]) when present, else the shortest versioned one
/// (`libonnxruntime.so.1`, `libonnxruntime.1.24.4.dylib`). Provider libraries
/// (`libonnxruntime_providers_cuda.so`) never match.
pub(crate) fn pick_ort_library<'a>(names: &[&'a str], plain: &str) -> Option<&'a str> {
    if let Some(n) = names.iter().find(|n| n.eq_ignore_ascii_case(plain)) {
        return Some(n);
    }
    // Versioned names exist only on Unix-like systems ("lib" prefix).
    let base = plain
        .strip_prefix("lib")
        .and_then(|b| b.split('.').next())
        .filter(|_| !plain.ends_with(".dll"))?;
    pick_library(names, base)
}

/// The ONNX Runtime library inside `dir`, if any.
pub(crate) fn find_ort_library_in(dir: &Path) -> Option<PathBuf> {
    let names: Vec<String> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .filter_map(|e| e.file_name().to_str().map(str::to_string))
        .collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    pick_ort_library(&refs, ort_library_file_name()).map(|n| dir.join(n))
}

/// Which setting an ONNX Runtime library was found through.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OrtSource {
    /// The config's `onnxruntime_dir`.
    Config,
    /// `ORT_DYLIB_PATH`.
    Env,
    /// The install root, where the downloads go (also when nothing was found).
    #[default]
    Root,
}

/// Where the ONNX Runtime library was looked for, and what was found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OrtLookup {
    /// The library to load (None = not found anywhere).
    pub library: Option<PathBuf>,
    /// Where [`Self::library`] was found. Only a library of the user's own (the first two) is
    /// never updated or replaced, so a named folder without one does not count.
    pub source: OrtSource,
    /// Every place checked, in order, for error messages.
    pub checked: Vec<String>,
    /// The install root that was searched (`<download_dir>/onnxruntime`): where an install
    /// must go for this lookup to find it.
    pub root: PathBuf,
}

impl OrtLookup {
    /// Error text when nothing was found: where we looked and how to install it (into the
    /// root this process searches, which is not the exe dir when `download_dir` is set, e.g.
    /// the Windows service).
    pub fn not_found_message(&self) -> String {
        format!(
            "ONNX Runtime library ({}) not found; checked {}. Install it from the Resources \
             card of the web UI, or run `blue-onyx-prism setup-onnxruntime` with the same \
             --config as this process, to put it into {}",
            ort_library_file_name(),
            if self.checked.is_empty() {
                "nothing".to_string()
            } else {
                self.checked.join(", ")
            },
            self.root.display()
        )
    }
}

/// File in the ONNX Runtime folder naming the active flavor's subdirectory.
pub(crate) const ORT_ACTIVE_FILE: &str = "active.txt";
/// Per-flavor subdirectories, in the order they are tried when `active.txt` is absent.
pub(crate) const ORT_FLAVOR_DIRS: &[&str] = &["cuda", "directml", "coreml", "cpu"];

/// The flavor named by `<ort_root>/active.txt` (trimmed, lowercase), when it is a known flavor.
pub(crate) fn read_active_flavor(ort_root: &Path) -> Option<String> {
    let f = std::fs::read_to_string(ort_root.join(ORT_ACTIVE_FILE)).ok()?;
    let f = f.trim().to_ascii_lowercase();
    ORT_FLAVOR_DIRS.contains(&f.as_str()).then_some(f)
}

/// Make `flavor` the active one (`<ort_root>/active.txt`, replaced atomically,
/// [`crate::fsx::write_atomic`]). It is used from the next process start (a process keeps the
/// ONNX Runtime library it loaded).
pub(crate) fn write_active_flavor(ort_root: &Path, flavor: &str) -> std::io::Result<()> {
    if !ORT_FLAVOR_DIRS.contains(&flavor) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("unknown ONNX Runtime flavor '{flavor}'"),
        ));
    }
    std::fs::create_dir_all(ort_root)?;
    // A temporary file of its own, synced before the rename: two writers (the service and a
    // `setup-onnxruntime` command) never share one, and a power loss never leaves it empty.
    crate::fsx::write_atomic(
        &ort_root.join(ORT_ACTIVE_FILE),
        format!("{flavor}\n").as_bytes(),
    )
}

/// Why a file named anywhere but in `ORT_DYLIB_PATH` is not loaded.
const ORT_FILE_REFUSED: &str = "is a file, not a folder; set onnxruntime_dir to the folder that \
     holds the library, or set ORT_DYLIB_PATH to name a single file";

/// Log once per process that a file was refused: the lookup runs for every status page, and
/// with a library found elsewhere the line in [`OrtLookup::checked`] would never be shown.
fn warn_ort_file_once(label: &str, p: &Path) {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!("{label} {} {ORT_FILE_REFUSED}", p.display());
    }
}

/// [`find_onnxruntime`] with another install root than `<exe_dir>/onnxruntime` (config
/// `download_dir`).
pub(crate) fn find_onnxruntime_with(explicit: Option<&Path>, default_dir: &Path) -> OrtLookup {
    let env = std::env::var_os(ENV_ORT_DYLIB_PATH)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    find_onnxruntime_from(explicit, env.as_deref(), default_dir)
}

/// Locate the ONNX Runtime library. Order (first hit wins):
/// 1. config `onnxruntime_dir` (`explicit`, a directory; a file is refused and noted);
/// 2. `ORT_DYLIB_PATH` (file or directory);
/// 3. `<exe_dir>/onnxruntime/<flavor>/` for the flavor in `onnxruntime/active.txt`;
/// 4. `<exe_dir>/onnxruntime/` itself (the legacy flat layout);
/// 5. the first installed `<exe_dir>/onnxruntime/<flavor>/` in [`ORT_FLAVOR_DIRS`] order.
pub(crate) fn find_onnxruntime(explicit: Option<&Path>) -> OrtLookup {
    let env = std::env::var_os(ENV_ORT_DYLIB_PATH)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    find_onnxruntime_from(explicit, env.as_deref(), &default_onnxruntime_dir())
}

/// `find_onnxruntime` with the environment and the default folder passed in (testable).
pub fn find_onnxruntime_from(
    explicit: Option<&Path>,
    env_path: Option<&Path>,
    default_dir: &Path,
) -> OrtLookup {
    let mut out = OrtLookup {
        root: default_dir.to_path_buf(),
        ..OrtLookup::default()
    };
    let mut try_path = |label: &str, p: &Path| -> Option<PathBuf> {
        // Only the environment may name a file: it is set by whoever controls the service.
        let file_ok = label == ENV_ORT_DYLIB_PATH;
        let is_file = p.is_file();
        let hit = if is_file {
            file_ok.then(|| p.to_path_buf())
        } else if p.is_dir() {
            find_ort_library_in(p)
        } else {
            None
        };
        let state = match (&hit, p.exists()) {
            (Some(_), _) => "found",
            (None, true) if is_file => {
                warn_ort_file_once(label, p);
                ORT_FILE_REFUSED
            }
            (None, true) => "no ONNX Runtime library inside",
            (None, false) => "does not exist",
        };
        out.checked
            .push(format!("{label} {} ({state})", p.display()));
        hit
    };
    let explicit = explicit.map(crate::resolve_path);
    let active = read_active_flavor(default_dir);
    let named = explicit
        .as_deref()
        .and_then(|p| try_path("onnxruntime_dir", p))
        .map(|lib| (lib, OrtSource::Config))
        .or_else(|| {
            let lib = try_path(ENV_ORT_DYLIB_PATH, env_path?)?;
            Some((lib, OrtSource::Env))
        });
    let source = named.as_ref().map(|(_, s)| *s).unwrap_or_default();
    let found = named
        .map(|(lib, _)| lib)
        .or_else(|| {
            let f = active.as_deref()?;
            try_path(
                &format!("active flavor ({ORT_ACTIVE_FILE})"),
                &default_dir.join(f),
            )
        })
        .or_else(|| try_path("bundled", default_dir))
        .or_else(|| {
            ORT_FLAVOR_DIRS
                .iter()
                .filter(|f| Some(**f) != active.as_deref())
                .map(|f| default_dir.join(f))
                .filter(|d| d.is_dir())
                .find_map(|d| try_path("bundled flavor", &d))
        });
    out.library = found;
    out.source = source;
    out
}

/// Installed flavor from `flavor.txt` next to the library (trimmed, lowercase), if present.
pub(crate) fn read_ort_flavor(lib_dir: &Path) -> Option<String> {
    std::fs::read_to_string(lib_dir.join(ORT_FLAVOR_FILE))
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
}

// ---------------------------------------------------------------------------------------------
// NVIDIA CUDA libraries (`nvidia-cuda-libs`, extracted flat into `onnxruntime/cuda-libs`).
//
// ONNX Runtime's CUDA provider links cudart, cuBLAS(Lt), cuDNN 9, cuFFT and cuRAND by name
// (`DT_NEEDED` / PE imports), and cuDNN loads its sub-libraries by name at run time. The
// directory cannot be put on `LD_LIBRARY_PATH` after the process started, so every library is
// preloaded by absolute path: a later by-name load then finds the already loaded module (glibc
// matches loaded objects by soname; Windows uses an already loaded DLL of the same module
// name). On Windows the directory is also prepended to `PATH` for anything loaded later.
// ---------------------------------------------------------------------------------------------

/// Subdirectory of the ONNX Runtime folder holding the NVIDIA libraries.
pub(crate) const CUDA_LIBS_DIR_NAME: &str = "cuda-libs";

/// Libraries that make a usable CUDA 12 / cuDNN 9 setup, by platform (any system install that
/// can load all of these does not need `nvidia-cuda-libs`).
pub(crate) fn cuda_core_libs(windows: bool) -> &'static [&'static str] {
    if windows {
        &["cudart64_12.dll", "cublas64_12.dll", "cudnn64_9.dll"]
    } else {
        &["libcudart.so.12", "libcublas.so.12", "libcudnn.so.9"]
    }
}

/// Library family of a CUDA library file name: `libcublasLt.so.12` / `cublasLt64_12.dll` ->
/// `cublaslt`, `cudnn_graph64_9.dll` -> `cudnn_graph`, `nvrtc-builtins64_128.dll` ->
/// `nvrtc-builtins`. None when the name is not a shared library of that platform.
pub fn cuda_lib_family(name: &str, windows: bool) -> Option<String> {
    let lower = name.to_ascii_lowercase();
    let base = if windows {
        lower.strip_suffix(".dll")?
    } else {
        let (b, _) = lower.split_once(".so")?;
        b.strip_prefix("lib")?
    };
    let family = base.trim_end_matches(|c: char| c.is_ascii_digit() || c == '_');
    (!family.is_empty()).then(|| family.to_string())
}

/// Preload order: libraries before the ones that link them (cudart, nvJitLink and NVRTC, then
/// cuBLASLt before cuBLAS, cuFFT, cuRAND, the cuDNN sub-libraries, cuDNN itself last).
/// Unknown libraries go between the known ones and cuDNN; ties sort by name. The loader also
/// retries failures after each pass, so this only has to be right in the common case.
pub fn cuda_preload_order(names: &[&str], windows: bool) -> Vec<String> {
    const ORDER: &[&str] = &[
        "cudart",
        "nvjitlink",
        "nvrtc-builtins",
        "nvrtc",
        "cublaslt",
        "cublas",
        "cufft",
        "curand",
        "cudnn_graph",
        "cudnn_engines_precompiled",
        "cudnn_engines_runtime_compiled",
        "cudnn_heuristic",
        "cudnn_ops",
        "cudnn_cnn",
        "cudnn_adv",
    ];
    let rank = |family: &str| -> usize {
        if family == "cudnn" {
            ORDER.len() + 1
        } else {
            ORDER
                .iter()
                .position(|f| *f == family)
                .unwrap_or(ORDER.len())
        }
    };
    let mut out: Vec<(usize, String)> = names
        .iter()
        .filter_map(|n| cuda_lib_family(n, windows).map(|f| (rank(&f), n.to_string())))
        .collect();
    out.sort();
    out.dedup_by(|a, b| a.1 == b.1);
    out.into_iter().map(|(_, n)| n).collect()
}

/// What [`preload_cuda_libs`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CudaPreload {
    pub loaded: Vec<PathBuf>,
    /// Libraries that would not load, with the last error.
    pub failed: Vec<(PathBuf, String)>,
}

/// Directory preloaded so far (once per process).
static CUDA_PRELOADED: Mutex<Option<(PathBuf, CudaPreload)>> = Mutex::new(None);

/// The `cuda-libs` directory this process preloaded, if any (its files must not be removed).
pub(crate) fn cuda_libs_preloaded() -> Option<PathBuf> {
    let slot = CUDA_PRELOADED.lock_recover();
    slot.as_ref()
        .filter(|(_, r)| !r.loaded.is_empty())
        .map(|(d, _)| d.clone())
}

/// This process has tried to preload the CUDA libraries. It keeps the result, also one where nothing
/// loaded, and does not preload them again.
pub(crate) fn cuda_libs_tried() -> bool {
    CUDA_PRELOADED.lock_recover().is_some()
}

/// Preload every CUDA library in `dir` by absolute path (see the section comment), in
/// [`cuda_preload_order`], retrying failures until no pass makes progress. Runs once per
/// process; later calls return the first result. The libraries stay loaded for the process.
/// An error when the load guard refuses the folder ([`super::load_guard::admit`]): nothing is
/// loaded, registered or added to `PATH` then.
pub fn preload_cuda_libs(dir: &Path) -> Result<CudaPreload, String> {
    super::load_guard::admit(super::load_guard::Use::Runtime, "the CUDA libraries", None)?;
    let mut slot = CUDA_PRELOADED.lock_recover();
    if let Some((d, r)) = slot.as_ref() {
        if d != dir {
            tracing::debug!(
                "CUDA libraries already preloaded from {}; {} ignored",
                d.display(),
                dir.display()
            );
        }
        return Ok(r.clone());
    }
    let report = preload_from(dir)?;
    *slot = Some((dir.to_path_buf(), report.clone()));
    Ok(report)
}

/// [`preload_cuda_libs`] without the once-per-process memory: a staged update first, then the
/// folder as it will be loaded must pass the guard, and only then is it registered for DLL
/// loading, added to `PATH` and loaded from.
pub(crate) fn preload_from(dir: &Path) -> Result<CudaPreload, String> {
    use super::load_guard::{Depth, Use, admit};
    // As for OpenVINO (`prepare_environment`): a staged update first, then marked in use.
    crate::resources::manager::before_load(dir);
    admit(Use::Runtime, "the CUDA libraries", Some((dir, Depth::Tree)))?;
    let windows = cfg!(windows);
    let names: Vec<String> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().is_file())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut pending: Vec<PathBuf> = cuda_preload_order(&refs, windows)
        .into_iter()
        .map(|n| dir.join(n))
        .collect();
    #[cfg(windows)]
    prepend_to_path(&[dir.to_path_buf()]);
    let mut report = CudaPreload::default();
    let mut errors: std::collections::HashMap<PathBuf, String> = Default::default();
    loop {
        let before = pending.len();
        pending.retain(|p| match open_cuda_lib(p) {
            Ok(()) => {
                report.loaded.push(p.clone());
                false
            }
            Err(e) => {
                errors.insert(p.clone(), e);
                true
            }
        });
        if pending.is_empty() || pending.len() == before {
            break;
        }
    }
    report.failed = pending
        .into_iter()
        .map(|p| {
            let e = errors.remove(&p).unwrap_or_default();
            (p, e)
        })
        .collect();
    Ok(report)
}

/// A libloading error as text, with its OS cause: since libloading 0.9 the `Display` text is
/// only "dlopen failed" / "LoadLibraryExW failed" and the dlerror / Windows error is the source.
pub(crate) fn dl_error(e: &libloading::Error) -> String {
    use std::error::Error as _;
    let mut text = e.to_string();
    let mut cause = e.source();
    while let Some(c) = cause {
        text.push_str(": ");
        text.push_str(&c.to_string());
        cause = c.source();
    }
    text
}

/// Load the library at an explicit `path` from a folder of ours, with the OS cause in the error
/// text ([`dl_error`]), once the load guard admits that whole folder
/// ([`super::load_guard::admit`], [`super::load_guard::Depth::Tree`]). On Windows the DLL's own
/// directory is searched first for its imports (`LOAD_WITH_ALTERED_SEARCH_PATH`), never the
/// working directory ([`harden_dll_search`]).
///
/// # Safety
/// Same contract as [`libloading::Library::new`]: the library's initializers run, and the
/// caller is responsible for them being sound to run.
// Used by the ONNX Runtime backend and the Apple arm64 property fix; an OpenVINO-only build
// elsewhere has no caller.
#[cfg_attr(
    not(any(
        feature = "onnxruntime",
        all(target_vendor = "apple", target_arch = "aarch64")
    )),
    allow(dead_code)
)]
pub(crate) unsafe fn open_path(path: &Path) -> Result<libloading::Library, String> {
    use super::load_guard::{Depth, Use, admit};
    admit(
        Use::Runtime,
        &path.display().to_string(),
        path.parent().map(|d| (d, Depth::Tree)),
    )?;
    // SAFETY: upheld by the caller (see `# Safety`).
    unsafe { open_admitted(path) }
}

/// [`open_path`] once the caller's own guard check passed.
///
/// # Safety
/// As [`open_path`].
#[cfg_attr(
    not(any(
        windows,
        feature = "onnxruntime",
        all(target_vendor = "apple", target_arch = "aarch64")
    )),
    allow(dead_code)
)]
unsafe fn open_admitted(path: &Path) -> Result<libloading::Library, String> {
    #[cfg(windows)]
    {
        use libloading::os::windows::{LOAD_WITH_ALTERED_SEARCH_PATH, Library};
        harden_dll_search();
        let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        // SAFETY: upheld by the caller (see `# Safety`).
        unsafe { Library::load_with_flags(&path, LOAD_WITH_ALTERED_SEARCH_PATH) }
            .map(libloading::Library::from)
            .map_err(|e| dl_error(&e))
    }
    #[cfg(not(windows))]
    {
        // SAFETY: upheld by the caller (see `# Safety`).
        unsafe { libloading::Library::new(path) }.map_err(|e| dl_error(&e))
    }
}

/// Load an OS-provided library by bare `name` (`nvcuda.dll`, `libcuda.so.1`), with the OS
/// cause in the error text ([`dl_error`]). On Windows the search is limited to the application
/// directory, `System32` and the directories from [`register_dll_dir`]
/// (`LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS`): never the working
/// directory or `PATH`. On Unix `dlopen` by name never looks in the working directory.
///
/// # Safety
/// Same contract as [`libloading::Library::new`]: the library's initializers run, and the
/// caller is responsible for them being sound to run.
// Every caller is platform- or feature-gated; unused on other targets.
#[allow(dead_code)]
pub(crate) unsafe fn open_system(name: &str) -> Result<libloading::Library, String> {
    #[cfg(windows)]
    {
        use libloading::os::windows::{
            LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_USER_DIRS, Library,
        };
        harden_dll_search();
        // SAFETY: upheld by the caller (see `# Safety`).
        unsafe {
            Library::load_with_flags(
                name,
                LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS,
            )
        }
        .map(libloading::Library::from)
        .map_err(|e| dl_error(&e))
    }
    #[cfg(not(windows))]
    {
        // SAFETY: upheld by the caller (see `# Safety`).
        unsafe { libloading::Library::new(name) }.map_err(|e| dl_error(&e))
    }
}

/// [`libloading::Library::get`] with the OS cause in the error text ([`dl_error`]).
///
/// # Safety
/// Same contract as [`libloading::Library::get`]: `T` must match the symbol's real type, and
/// the caller is responsible for how the symbol is used.
// Every caller is platform- or feature-gated; unused on other targets.
#[allow(dead_code)]
pub(crate) unsafe fn symbol<'a, T>(
    lib: &'a libloading::Library,
    name: &[u8],
) -> Result<libloading::Symbol<'a, T>, String> {
    // SAFETY: upheld by the caller (see `# Safety`).
    unsafe { lib.get(name) }.map_err(|e| dl_error(&e))
}

/// [`open_system`], never unloaded: the library is leaked, so it stays loaded for the whole
/// process and code pointers read from it ([`static_symbol`]) stay valid for `'static`. For
/// driver APIs (NVML, the CUDA driver) whose function pointers the process keeps.
///
/// # Safety
/// Same contract as [`open_system`].
// Every caller is platform-gated; unused on other targets.
#[allow(dead_code)]
pub(crate) unsafe fn leak_system(name: &str) -> Result<&'static libloading::Library, String> {
    // SAFETY: upheld by the caller (see `# Safety`).
    let lib = unsafe { open_system(name) }?;
    Ok(Box::leak(Box::new(lib)))
}

/// The value of symbol `name` (a function pointer) of a library that is never unloaded
/// ([`leak_system`]), copied out of its [`libloading::Symbol`]: valid for the whole process.
///
/// # Safety
/// Same contract as [`symbol`]: `T` must be the symbol's real type (its C signature, with the
/// right calling convention).
// Every caller is platform-gated; unused on other targets.
#[allow(dead_code)]
pub(crate) unsafe fn static_symbol<T: Copy>(
    lib: &'static libloading::Library,
    name: &[u8],
) -> Result<T, String> {
    // SAFETY: upheld by the caller (see `# Safety`); `lib` is never unloaded, so the copied
    // pointer outlives the `Symbol` borrow.
    unsafe { symbol::<T>(lib, name) }.map(|s| *s)
}

/// Load one CUDA library by absolute path and keep it loaded. The load guard admits its folder
/// with the files directly in it (the library picks up its siblings by name; nobody else may
/// add or change one) and the file, each with the folders above: a system folder
/// (`/usr/lib/x86_64-linux-gnu`, the CUDA toolkit's `bin`) is never walked deeper;
/// `cuda-libs`, ours, was admitted whole by [`preload_cuda_libs`].
fn open_cuda_lib(path: &Path) -> Result<(), String> {
    use super::load_guard::{Depth, Use, admit};
    if let Some(dir) = path.parent() {
        admit(
            Use::Runtime,
            &format!("the CUDA libraries in {}", dir.display()),
            Some((dir, Depth::Files)),
        )?;
    }
    admit(
        Use::Runtime,
        &path.display().to_string(),
        Some((path, Depth::Shallow)),
    )?;
    // S1d: an elevated run's PATH holds admitted folders only; this one just passed. The CUDA
    // provider loads cuFFT, cuBLASLt, the cuDNN parts and TensorRT's plugins by name from here.
    #[cfg(windows)]
    if super::load_guard::checks_folders()
        && let Some(dir) = path.parent()
    {
        prepend_to_path(&[dir.to_path_buf()]);
    }
    #[cfg(unix)]
    {
        use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_NOW};
        // SAFETY: NVIDIA's CUDA/cuDNN redistributable libraries (verified by SHA-256 when
        // downloaded) that ONNX Runtime's CUDA provider would load itself; their initializers
        // run as they would then. The handle is leaked so they stay loaded for the process.
        let lib = unsafe { Library::open(Some(path), RTLD_NOW | RTLD_GLOBAL) }
            .map_err(|e| dl_error(&e))?;
        std::mem::forget(lib);
        Ok(())
    }
    #[cfg(windows)]
    {
        // SAFETY: as above, admitted above. The DLL's own imports resolve from its directory
        // first (the other CUDA DLLs next to it), never from the working directory
        // ([`harden_dll_search`]).
        let lib = unsafe { open_admitted(path) }?;
        std::mem::forget(lib);
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        Err(format!("cannot load {} on this platform", path.display()))
    }
}

/// Directories a system CUDA install is looked for in, in order: `extra` (the ONNX Runtime
/// dir, `cuda-libs`), `<CUDA_PATH|CUDA_HOME>/bin|lib64`, every absolute entry of the library
/// path (`PATH` on Windows, else `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH`; relative and empty
/// entries, which would mean the working directory, are skipped) and on Linux the usual
/// toolkit / distro locations. Pure: `env` is `(CUDA_PATH or CUDA_HOME, library path)`; a
/// relative `CUDA_PATH` is skipped like a relative library path entry.
pub(crate) fn cuda_search_dirs(
    extra: &[&Path],
    env: (Option<&std::ffi::OsStr>, Option<&std::ffi::OsStr>),
    windows: bool,
    linux: bool,
) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = extra.iter().map(|d| d.to_path_buf()).collect();
    out.extend(cuda_home_dirs(env.0, windows));
    if let Some(lp) = env.1 {
        out.extend(std::env::split_paths(lp).filter(|d| d.is_absolute()));
    }
    if linux {
        out.extend(
            [
                "/usr/local/cuda/lib64",
                "/usr/local/cuda/targets/x86_64-linux/lib",
                "/usr/local/cuda/targets/sbsa-linux/lib",
                "/usr/lib/x86_64-linux-gnu",
                "/usr/lib/aarch64-linux-gnu",
                "/usr/lib64",
                "/usr/lib",
            ]
            .into_iter()
            .map(PathBuf::from),
        );
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|d| seen.insert(d.clone()));
    out
}

/// The folders `CUDA_PATH` / `CUDA_HOME` (`home`) names: `bin` on Windows, else `lib64` and
/// `lib`. None when unset, empty or relative (which would mean the working directory).
fn cuda_home_dirs(home: Option<&std::ffi::OsStr>, windows: bool) -> Vec<PathBuf> {
    let Some(home) = home.map(PathBuf::from).filter(|h| h.is_absolute()) else {
        return Vec::new();
    };
    if windows {
        vec![home.join("bin")]
    } else {
        vec![home.join("lib64"), home.join("lib")]
    }
}

/// The CUDA search of this process ([`cuda_search_dirs_here`]): every folder in order, and which
/// of them were named for CUDA.
#[derive(Debug, Clone)]
pub(crate) struct CudaSearch {
    /// [`cuda_search_dirs`], in order.
    pub(crate) dirs: Vec<PathBuf>,
    /// The folders named for CUDA: `extra` (the ONNX Runtime dir, `cuda-libs`) and
    /// `CUDA_PATH` / `CUDA_HOME`. The others were found on the library path or are the usual
    /// distro locations.
    named: Vec<PathBuf>,
}

impl CudaSearch {
    /// The first of `names` that is a file in a search folder (each name in every folder before
    /// the next name), loading nothing. A run whose folders are checked (S1d, elevated) skips a
    /// folder nobody named that fails the folder rule ([`super::load_guard::passes`], which
    /// records nothing), warning once per folder, and looks on: a junk DLL planted in an open
    /// folder on an administrator's `PATH` must not fail every elevated command. A named folder
    /// is returned as found; its load ([`open_cuda_lib`]) refuses it when it fails, and that
    /// refusal fails the run. The error says where it looked and what was skipped.
    pub(crate) fn find(&self, names: &[&str]) -> Result<PathBuf, String> {
        let mut skipped: Vec<String> = Vec::new();
        for n in names {
            for d in &self.dirs {
                let p = d.join(n);
                if !p.is_file() {
                    continue;
                }
                if self.named.contains(d) {
                    return Ok(p);
                }
                match unnamed_cuda_folder_passes(d, &p) {
                    Ok(()) => return Ok(p),
                    Err(why) => {
                        warn_skipped_cuda_folder(d, n, &why);
                        skipped.push(format!("{} ({why})", d.display()));
                    }
                }
            }
        }
        let mut e = format!(
            "{} not found in {}",
            names.join(" / "),
            self.dirs
                .iter()
                .map(|d| d.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        if !skipped.is_empty() {
            e.push_str(&format!(
                "; skipped in an elevated run: {}",
                skipped.join(", ")
            ));
        }
        Err(e)
    }
}

/// [`super::load_guard::passes`] for a CUDA library `file` in `dir`, a folder nobody named: the
/// folder with the files directly in it, then the file, as [`open_cuda_lib`] admits them.
fn unnamed_cuda_folder_passes(dir: &Path, file: &Path) -> Result<(), String> {
    use super::load_guard::{Depth, finding, passes};
    passes(dir, Depth::Files)
        .and_then(|()| passes(file, Depth::Shallow))
        .map_err(|v| finding(&v))
}

/// Warn once per folder that an elevated run skipped `dir` for the CUDA library `name`.
fn warn_skipped_cuda_folder(dir: &Path, name: &str, why: &str) {
    static WARNED: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
    let mut warned = WARNED.lock_recover();
    if warned.iter().any(|d| d == dir) {
        return;
    }
    warned.push(dir.to_path_buf());
    tracing::warn!(
        "{} holds {name}, but {why}; this elevated run skips that folder (CUDA_PATH does not name \
         it) and looks for CUDA in the next one. To use it elevated, let only administrators \
         change it, or set CUDA_PATH to a CUDA install only administrators can change",
        dir.display()
    );
}

/// [`cuda_search_dirs`] for this process and platform. An elevated run on Windows (S1d) reads the
/// `PATH` it started with, not the confined one ([`confine_path`]), and leaves out the Windows
/// folder and its system folders ([`without_system_folders`]): a CUDA library is never loaded
/// from there, and a folder it is loaded from is admitted with every file in it, then put on the
/// `PATH` ([`open_cuda_lib`]). [`CudaSearch::find`] then skips found folders that fail.
pub(crate) fn cuda_search_dirs_here(extra: &[&Path]) -> CudaSearch {
    let env = cuda_env();
    let home = env.home.as_deref();
    let elevated = cfg!(windows) && super::load_guard::checks_folders();
    let lp = if elevated {
        env.at_start.or(env.now)
    } else {
        env.now
    };
    let dirs = cuda_search_dirs(
        extra,
        (home, lp.as_deref()),
        cfg!(windows),
        cfg!(target_os = "linux"),
    );
    let dirs = if elevated {
        without_system_folders(dirs, &system_root())
    } else {
        dirs
    };
    let mut named: Vec<PathBuf> = extra.iter().map(|d| d.to_path_buf()).collect();
    named.extend(cuda_home_dirs(home, cfg!(windows)));
    CudaSearch { dirs, named }
}

/// What [`cuda_search_dirs_here`] reads from the environment.
#[derive(Debug, Clone, Default)]
pub(crate) struct CudaEnv {
    /// `CUDA_PATH`, else `CUDA_HOME`.
    pub(crate) home: Option<std::ffi::OsString>,
    /// The library path now.
    pub(crate) now: Option<std::ffi::OsString>,
    /// Windows: the `PATH` this process started with, when [`confine_path`] replaced it.
    pub(crate) at_start: Option<std::ffi::OsString>,
}

#[cfg(test)]
thread_local! {
    /// A test's [`CudaEnv`] for its own thread ([`with_cuda_env`]).
    static TEST_CUDA_ENV: std::cell::RefCell<Option<CudaEnv>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` on this thread with `env` as what the CUDA search reads (tests only: the process
/// environment and [`PATH_BEFORE_CONFINING`] reach every test). Only Windows tests use it.
#[cfg(all(test, windows))]
pub(crate) fn with_cuda_env<R>(env: CudaEnv, f: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_CUDA_ENV.with(|t| *t.borrow_mut() = None);
        }
    }
    TEST_CUDA_ENV.with(|t| *t.borrow_mut() = Some(env));
    let _reset = Reset;
    f()
}

/// The environment the CUDA search reads ([`CudaEnv`]).
fn cuda_env() -> CudaEnv {
    #[cfg(test)]
    if let Some(e) = TEST_CUDA_ENV.with(|t| t.borrow().clone()) {
        return e;
    }
    #[cfg(windows)]
    let at_start = PATH_BEFORE_CONFINING.get().cloned();
    #[cfg(not(windows))]
    let at_start = None;
    CudaEnv {
        home: std::env::var_os("CUDA_PATH").or_else(|| std::env::var_os("CUDA_HOME")),
        now: std::env::var_os(ENV_LIBRARY_PATH),
        at_start,
    }
}

/// `dirs` without the Windows folder `system_root` and its system folders (System32, SysWOW64,
/// Sysnative), compared without case, a `\\?\` prefix or a trailing separator (pure). Another
/// spelling of them (an 8.3 name, a link) is not caught here; it would still be admitted or
/// skipped like any folder.
pub(crate) fn without_system_folders(dirs: Vec<PathBuf>, system_root: &Path) -> Vec<PathBuf> {
    let key = |p: &Path| {
        let s = p.to_string_lossy().replace('/', "\\");
        let s = s.strip_prefix(r"\\?\").unwrap_or(&s);
        s.trim_end_matches('\\').to_ascii_lowercase()
    };
    let skip: Vec<String> = std::iter::once(key(system_root))
        .chain(
            ["System32", "SysWOW64", "Sysnative"]
                .iter()
                .map(|f| key(&system_root.join(f))),
        )
        .collect();
    dirs.into_iter()
        .filter(|d| !skip.contains(&key(d)))
        .collect()
}

/// Find and load the CUDA library `name` (`cudart64_12.dll`, `libcudnn.so.9`) by absolute
/// path in `extra` then the system directories ([`cuda_search_dirs`]); never by bare name, so
/// the working directory is never a candidate. A loaded library stays loaded for the process
/// (like `cuda-libs`), so the CUDA provider's own by-name imports resolve to it later; loading
/// one that is already loaded is cheap. Returns the path loaded.
pub(crate) fn probe_cuda_library(name: &str, extra: &[&Path]) -> Result<PathBuf, String> {
    let path = cuda_search_dirs_here(extra).find(&[name])?;
    open_cuda_lib(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// Whether every [`cuda_core_libs`] name is a file in a [`cuda_search_dirs`] directory (`extra`
/// first), loading nothing: for a command that loads no runtime
/// ([`crate::resources::resolve::system_cuda`]).
pub(crate) fn cuda_core_files_present(extra: &[&Path]) -> bool {
    let search = cuda_search_dirs_here(extra);
    cuda_core_libs(cfg!(windows))
        .iter()
        .all(|n| search.find(&[n]).is_ok())
}

/// Whether the system (driver/toolkit install, library path) already provides CUDA 12 and
/// cuDNN 9: every [`cuda_core_libs`] name exists in a [`cuda_search_dirs`] directory and loads
/// from there. Probed once per process (the result is cached; libraries found stay loaded), so
/// a toolkit installed while the service runs is seen after a restart.
pub(crate) fn system_cuda_present() -> bool {
    static PRESENT: OnceLock<bool> = OnceLock::new();
    *PRESENT.get_or_init(|| {
        cuda_core_libs(cfg!(windows))
            .iter()
            .all(|n| match probe_cuda_library(n, &[]) {
                Ok(p) => {
                    tracing::debug!("system CUDA probe: {n}: {}", p.display());
                    true
                }
                Err(e) => {
                    tracing::debug!("system CUDA probe: {e}");
                    false
                }
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder without the library ties the process to nothing, so another one can still be used.
    /// Windows is tied before the library loads: the finder is told the folder through
    /// `OPENVINO_INSTALL_DIR`, which later calls leave as it is.
    #[test]
    fn only_a_folder_with_a_library_is_fixed() {
        if !crate::test_dirs::in_own_process(
            "backend::libs::tests::only_a_folder_with_a_library_is_fixed",
        ) {
            return;
        }
        let dir = crate::test_dirs::TempDir::new("openvino-empty");
        for folder in [dir.join("not-there"), dir.to_path_buf()] {
            prepare_environment(Some(&folder)).unwrap();
            assert!(!openvino_folder_fixed(), "{}", folder.display());
            assert_eq!(std::env::var_os(ENV_INSTALL_DIR), None);
        }
        // The same folder once its library is there (one that does not load).
        crate::test_dirs::put_openvino(&dir);
        prepare_environment(Some(&dir)).unwrap();
        assert_eq!(openvino_folder_fixed(), cfg!(windows));
    }

    /// The system's library speaks for this process only when it loads that one: not beside a chosen
    /// folder that has its own, and not when a library is held already.
    #[test]
    fn the_systems_library_is_noted_only_when_it_is_loaded() {
        let system = crate::test_dirs::TempDir::new("openvino-system");
        crate::test_dirs::put_openvino(&system);
        if !crate::test_dirs::in_own_process_with(
            "backend::libs::tests::the_systems_library_is_noted_only_when_it_is_loaded",
            &[("INTEL_OPENVINO_DIR", &system)],
        ) {
            return;
        }
        let found = openvino_sys::library::find();
        assert!(found.is_some());
        let dir = crate::test_dirs::TempDir::new("openvino-chosen");
        assert_eq!(found_outside(false, Some(&dir)), found);
        assert_eq!(found_outside(true, Some(&dir)), None);
        crate::test_dirs::put_openvino(&dir);
        assert_eq!(found_outside(false, Some(&dir)), None);
    }

    #[test]
    fn install_dir_override_is_explained() {
        let env = Path::new("/opt/intel/openvino_2024");
        let cfg = Path::new("/srv/bop/openvino");
        let w = install_dir_override_warning(env, Some(cfg), None, false).unwrap();
        assert!(
            w.contains("configured OpenVINO folder /srv/bop/openvino is ignored")
                && w.contains("OPENVINO_INSTALL_DIR is set to /opt/intel/openvino_2024")
                && w.contains("setupvars")
                && w.contains("unset OPENVINO_INSTALL_DIR"),
            "{w}"
        );
        let w = install_dir_override_warning(env, None, Some(cfg), false).unwrap();
        assert!(
            w.starts_with("bundled OpenVINO runtime /srv/bop/openvino"),
            "{w}"
        );
        assert_eq!(install_dir_override_warning(env, None, None, false), None);
        assert_eq!(
            install_dir_override_warning(env, Some(env), None, false),
            None
        );
        // This process set the variable for an earlier `openvino_dir`: nobody has to unset it.
        assert_eq!(
            install_dir_override_warning(env, Some(cfg), None, true),
            None
        );
        // Outside Windows PATH is never changed, so children need no override.
        #[cfg(not(windows))]
        assert_eq!(original_path(), None);
    }

    #[test]
    fn dl_error_keeps_the_os_cause() {
        // SAFETY: the file does not exist, so nothing is loaded and no initializer runs.
        let e = unsafe { libloading::Library::new("bop-no-such-library-xyz.so") }
            .expect_err("a missing library must not load");
        let text = dl_error(&e);
        assert!(text.len() > e.to_string().len(), "{text}");
    }

    #[test]
    fn leaked_system_libraries_give_typed_symbols() {
        // SAFETY: the file does not exist, so nothing is loaded and no initializer runs.
        assert!(unsafe { leak_system("bop-no-such-library-xyz.so") }.is_err());
        // The C runtime every process already has loaded; loading it again runs nothing new.
        #[cfg(target_os = "macos")]
        let (name, func): (&str, &[u8]) = ("libSystem.B.dylib", b"strlen\0");
        #[cfg(all(unix, not(target_os = "macos")))]
        let (name, func): (&str, &[u8]) = ("libc.so.6", b"strlen\0");
        #[cfg(windows)]
        let (name, func): (&str, &[u8]) = ("kernel32.dll", b"lstrlenA\0");
        #[cfg(unix)]
        type Len = unsafe extern "C" fn(*const std::ffi::c_char) -> usize;
        #[cfg(windows)]
        type Len = unsafe extern "system" fn(*const std::ffi::c_char) -> i32;
        // SAFETY: as above.
        let lib = unsafe { leak_system(name) }.unwrap();
        // SAFETY: `Len` is the C signature of that function.
        let len = unsafe { static_symbol::<Len>(lib, func) }.unwrap();
        // SAFETY: a NUL-terminated string.
        let n = unsafe { len(c"prism".as_ptr()) };
        assert_eq!(n, 5);
        // SAFETY: the type does not matter for a symbol that is not there.
        let missing = unsafe { static_symbol::<Len>(lib, b"bop_no_such_symbol\0") };
        assert!(missing.is_err());
    }

    #[test]
    fn picks_soname_style_files() {
        let linux = [
            "libopenvino.so",
            "libopenvino.so.2026.4.0",
            "libopenvino.so.2640",
            "libopenvino_c.so",
            "libopenvino_c.so.2640",
            "libopenvino_intel_cpu_plugin.so",
            "libopenvino_onnx_frontend.so.2640",
            "cache.json",
        ];
        assert_eq!(
            pick_library(&linux, "openvino"),
            Some("libopenvino.so.2640")
        );
        assert_eq!(
            pick_library(&linux, "openvino_c"),
            Some("libopenvino_c.so.2640")
        );
        let tbb = [
            "libtbb.so",
            "libtbb.so.12",
            "libtbb.so.12.13",
            "libtbbmalloc.so.2",
            "libtbbmalloc_proxy.so.2",
            "libtbbbind_2_5.so.3",
            "libhwloc.so.15",
        ];
        assert_eq!(pick_library(&tbb, "tbb"), Some("libtbb.so.12"));
        let mac = [
            "libopenvino.dylib",
            "libopenvino.2026.4.0.dylib",
            "libopenvino.2640.dylib",
            "libopenvino_c.2640.dylib",
            "libopenvino_arm_cpu_plugin.so",
            "libtbb.12.13.dylib",
            "libtbb.12.dylib",
            "libtbb.dylib",
        ];
        assert_eq!(
            pick_library(&mac, "openvino"),
            Some("libopenvino.2640.dylib")
        );
        assert_eq!(pick_library(&mac, "tbb"), Some("libtbb.12.dylib"));
        // Unversioned fallback; nothing when absent; never a sibling library.
        assert_eq!(pick_library(&["libtbb.so"], "tbb"), Some("libtbb.so"));
        assert_eq!(
            pick_library(&["libtbbmalloc.so.2", "libtbb.so.x"], "tbb"),
            None
        );
        assert_eq!(pick_library(&[], "openvino"), None);
    }

    #[cfg(unix)]
    #[test]
    fn preload_plan_orders_tbb_then_openvino() {
        let root = crate::test_dirs::TempDir::new("libs");
        let lib = root.join(if cfg!(target_os = "macos") {
            "runtime/lib/arm64/Release"
        } else {
            "runtime/lib/intel64"
        });
        let tbb = root.join("runtime/3rdparty/tbb/lib");
        std::fs::create_dir_all(&lib).unwrap();
        std::fs::create_dir_all(&tbb).unwrap();
        let (ov, ovc, t) = if cfg!(target_os = "macos") {
            (
                "libopenvino.2640.dylib",
                "libopenvino_c.dylib",
                "libtbb.12.dylib",
            )
        } else {
            ("libopenvino.so.2640", "libopenvino_c.so", "libtbb.so.12")
        };
        for (d, n) in [(&lib, ov), (&lib, ovc), (&tbb, t)] {
            std::fs::write(d.join(n), b"").unwrap();
        }
        assert_eq!(preload_plan(&root), vec![tbb.join(t), lib.join(ov)]);
        // Without openvino_c the dir is not an install dir.
        std::fs::remove_file(lib.join(ovc)).unwrap();
        assert!(preload_plan(&root).is_empty());
    }

    #[test]
    fn diagnostics_mentions_library() {
        let d = diagnostics();
        assert!(d.contains(&openvino_c_file_name()));
        assert!(d.contains("OPENVINO_INSTALL_DIR"));
    }

    #[test]
    fn picks_onnxruntime_library() {
        let mac = [
            "libonnxruntime.1.24.4.dylib",
            "libonnxruntime_providers_shared.dylib",
            "flavor.txt",
        ];
        assert_eq!(
            pick_ort_library(&mac, "libonnxruntime.dylib"),
            Some("libonnxruntime.1.24.4.dylib")
        );
        let mac_plain = ["libonnxruntime.1.24.4.dylib", "libonnxruntime.dylib"];
        assert_eq!(
            pick_ort_library(&mac_plain, "libonnxruntime.dylib"),
            Some("libonnxruntime.dylib")
        );
        let linux = [
            "libonnxruntime.so.1.24.4",
            "libonnxruntime.so.1",
            "libonnxruntime_providers_cuda.so",
            "libonnxruntime_providers_shared.so",
        ];
        assert_eq!(
            pick_ort_library(&linux, "libonnxruntime.so"),
            Some("libonnxruntime.so.1")
        );
        let win = [
            "onnxruntime.dll",
            "onnxruntime_providers_shared.dll",
            "DirectML.dll",
        ];
        assert_eq!(
            pick_ort_library(&win, "onnxruntime.dll"),
            Some("onnxruntime.dll")
        );
        assert_eq!(
            pick_ort_library(&["onnxruntime_providers_cuda.dll"], "onnxruntime.dll"),
            None
        );
        assert_eq!(
            pick_ort_library(&["libonnxruntime_providers_cuda.so"], "libonnxruntime.so"),
            None
        );
    }

    #[test]
    fn onnxruntime_lookup_order() {
        let root = crate::test_dirs::TempDir::unmade("ortlib");
        let (a, b, c) = (root.join("a"), root.join("b"), root.join("c"));
        for d in [&a, &b, &c] {
            std::fs::create_dir_all(d).unwrap();
        }
        let lib = ort_library_file_name();
        std::fs::write(b.join(lib), b"").unwrap();
        std::fs::write(c.join(lib), b"").unwrap();
        std::fs::write(c.join(ORT_FLAVOR_FILE), " CoreML\n").unwrap();

        // Explicit dir without a library falls through to the env path.
        let r = find_onnxruntime_from(Some(&a), Some(&b), &c);
        assert_eq!(r.library, Some(b.join(lib)));
        assert_eq!(r.source, OrtSource::Env);
        assert_eq!(r.checked.len(), 2);
        assert!(r.checked[0].contains("no ONNX Runtime library inside"));
        // Explicit dir with a library wins; a file path works too.
        assert_eq!(
            find_onnxruntime_from(Some(&c), Some(&b), &a).library,
            Some(c.join(lib))
        );
        assert_eq!(
            find_onnxruntime_from(None, Some(&b.join(lib)), &c).library,
            Some(b.join(lib))
        );
        // Default dir last; nothing found anywhere.
        assert_eq!(
            find_onnxruntime_from(None, None, &c).library,
            Some(c.join(lib))
        );
        let none = find_onnxruntime_from(Some(&root.join("missing")), None, &a);
        assert_eq!(none.library, None);
        let source = |named, env| find_onnxruntime_from(named, env, &c).source;
        assert_eq!(
            source(Some(b.as_path()), Some(b.as_path())),
            OrtSource::Config
        );
        assert_eq!(
            source(Some(a.as_path()), Some(a.as_path())),
            OrtSource::Root
        );
        assert!(
            none.checked[0].contains("does not exist"),
            "{:?}",
            none.checked
        );
        // The install hint names the root that was searched, not the exe dir.
        let msg = none.not_found_message();
        assert!(msg.ends_with(&format!("into {}", a.display())), "{msg}");
        assert_eq!(read_ort_flavor(&c).as_deref(), Some("coreml"));
        assert_eq!(read_ort_flavor(&a), None);
        assert!(default_onnxruntime_dir().ends_with(ORT_DIR_NAME));
    }

    /// S2: the config's `onnxruntime_dir` must be a folder; only `ORT_DYLIB_PATH`, which the
    /// web UI cannot touch, may name a file.
    #[test]
    fn onnxruntime_dir_in_the_config_refuses_a_file() {
        let root = crate::test_dirs::TempDir::unmade("ortfile");
        let (a, b) = (root.join("a"), root.join("b"));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        let lib = ort_library_file_name();
        std::fs::write(a.join(lib), b"").unwrap();
        std::fs::write(b.join(lib), b"").unwrap();
        let file = a.join(lib);

        // Refused, with the reason in the list of what was checked; the search goes on.
        let r = find_onnxruntime_from(Some(&file), None, &root.join("empty"));
        assert_eq!(r.library, None);
        assert!(
            r.checked[0].contains("is a file, not a folder"),
            "{:?}",
            r.checked
        );
        assert!(r.checked[0].contains("ORT_DYLIB_PATH"), "{:?}", r.checked);
        let r = find_onnxruntime_from(Some(&file), None, &b);
        assert_eq!(r.library, Some(b.join(lib)));
        // The same library through its folder, and a file through the environment, are fine.
        assert_eq!(
            find_onnxruntime_from(Some(&a), None, &b).library,
            Some(a.join(lib))
        );
        let r = find_onnxruntime_from(None, Some(&file), &root.join("empty"));
        assert_eq!(r.library, Some(file.clone()));
    }

    #[test]
    fn cuda_library_families_and_order() {
        assert_eq!(
            cuda_lib_family("libcublasLt.so.12", false).as_deref(),
            Some("cublaslt")
        );
        assert_eq!(
            cuda_lib_family("cublasLt64_12.dll", true).as_deref(),
            Some("cublaslt")
        );
        assert_eq!(
            cuda_lib_family("cudnn_graph64_9.dll", true).as_deref(),
            Some("cudnn_graph")
        );
        assert_eq!(
            cuda_lib_family("libcudnn.so.9", false).as_deref(),
            Some("cudnn")
        );
        assert_eq!(
            cuda_lib_family("nvrtc-builtins64_128.dll", true).as_deref(),
            Some("nvrtc-builtins")
        );
        assert_eq!(
            cuda_lib_family("nvJitLink_120_0.dll", true).as_deref(),
            Some("nvjitlink")
        );
        assert_eq!(cuda_lib_family("VERSION", false), None);
        assert_eq!(cuda_lib_family("cudnn.h", true), None);
        assert_eq!(cuda_lib_family(".installed.json", true), None);

        let linux = [
            "libcudnn.so.9",
            "libcudnn_ops.so.9",
            "libcublas.so.12",
            "libcublasLt.so.12",
            "libcudnn_graph.so.9",
            "libcufft.so.11",
            "libnvJitLink.so.12",
            "libcudart.so.12",
            "libcurand.so.10",
            "libnvrtc.so.12",
            "libcudnn_engines_precompiled.so.9",
            "VERSION",
            ".installed.json",
        ];
        assert_eq!(
            cuda_preload_order(&linux, false),
            [
                "libcudart.so.12",
                "libnvJitLink.so.12",
                "libnvrtc.so.12",
                "libcublasLt.so.12",
                "libcublas.so.12",
                "libcufft.so.11",
                "libcurand.so.10",
                "libcudnn_graph.so.9",
                "libcudnn_engines_precompiled.so.9",
                "libcudnn_ops.so.9",
                "libcudnn.so.9",
            ]
        );
        let win = [
            "cudnn64_9.dll",
            "cublas64_12.dll",
            "cublasLt64_12.dll",
            "cudart64_12.dll",
            "cudnn_cnn64_9.dll",
            "zlibwapi.dll",
        ];
        assert_eq!(
            cuda_preload_order(&win, true),
            [
                "cudart64_12.dll",
                "cublasLt64_12.dll",
                "cublas64_12.dll",
                "cudnn_cnn64_9.dll",
                "zlibwapi.dll",
                "cudnn64_9.dll",
            ]
        );
        assert_eq!(cuda_core_libs(false)[2], "libcudnn.so.9");
        // The catalog installs `nvidia-cuda-libs` where the loader looks.
        assert_eq!(
            crate::resources::catalog::CUDA_LIBS_DEST,
            format!("{ORT_DIR_NAME}/{CUDA_LIBS_DIR_NAME}")
        );
    }

    // Unix path layout (absolute `/...` paths, lib64 / ld.so.conf dirs).
    #[cfg(unix)]
    #[test]
    fn cuda_search_dirs_skip_relative_entries_and_dedupe() {
        use std::ffi::OsString;
        let extra = PathBuf::from("/opt/ort/cuda");
        let home = OsString::from("/opt/cuda");
        let lp = std::env::join_paths([
            PathBuf::from("/opt/ort/cuda"),
            PathBuf::from("."),
            PathBuf::from(""),
            PathBuf::from("relative/dir"),
            PathBuf::from("/usr/local/cuda/lib64"),
            PathBuf::from("/home/me/lib"),
        ])
        .unwrap();
        let dirs = cuda_search_dirs(&[&extra], (Some(&home), Some(&lp)), false, true);
        assert_eq!(dirs[0], extra);
        assert_eq!(dirs[1], PathBuf::from("/opt/cuda/lib64"));
        assert_eq!(dirs[2], PathBuf::from("/opt/cuda/lib"));
        assert_eq!(dirs[3], PathBuf::from("/usr/local/cuda/lib64"));
        assert_eq!(dirs[4], PathBuf::from("/home/me/lib"));
        assert!(dirs.contains(&PathBuf::from("/usr/lib/x86_64-linux-gnu")));
        assert!(dirs.iter().all(|d| d.is_absolute()), "{dirs:?}");
        assert_eq!(
            dirs.iter().filter(|d| **d == extra).count(),
            1,
            "deduplicated"
        );
        // Windows: `<CUDA_PATH>/bin`, no Linux defaults; macOS: no defaults at all.
        let win = cuda_search_dirs(&[], (Some(&home), None), true, false);
        assert_eq!(win, vec![PathBuf::from("/opt/cuda").join("bin")]);
        assert!(cuda_search_dirs(&[], (None, None), false, false).is_empty());
        // A library that is not in any directory is not loaded (and nothing is probed by name).
        let e = probe_cuda_library("bop-no-such-cuda-lib.so", &[&extra]).unwrap_err();
        assert!(e.contains("not found in"), "{e}");
        assert!(e.contains("/opt/ort/cuda"), "{e}");
    }

    /// A relative or empty `CUDA_PATH` (the working directory) names no folder.
    #[test]
    fn a_relative_cuda_path_is_skipped() {
        use std::ffi::OsStr;
        for windows in [true, false] {
            for home in ["cuda", "", "."] {
                let dirs = cuda_search_dirs(&[], (Some(OsStr::new(home)), None), windows, false);
                assert!(dirs.is_empty(), "{home:?}: {dirs:?}");
            }
        }
    }

    #[test]
    fn cuda_preload_of_an_empty_dir_reports_nothing() {
        // The process keeps the result.
        if !crate::test_dirs::in_own_process(
            "backend::libs::tests::cuda_preload_of_an_empty_dir_reports_nothing",
        ) {
            return;
        }
        let dir = crate::test_dirs::TempDir::new("cudalibs");
        assert!(!cuda_libs_tried());
        let r = preload_cuda_libs(&dir).unwrap();
        assert!(r.loaded.is_empty() && r.failed.is_empty(), "{r:?}");
        assert!(cuda_libs_tried() && cuda_libs_preloaded().is_none());
    }

    #[test]
    fn per_flavor_dirs_and_active_file() {
        let root = crate::test_dirs::TempDir::unmade("ortflv");
        let lib = ort_library_file_name();
        for f in ["cpu", "cuda"] {
            std::fs::create_dir_all(root.join(f)).unwrap();
            std::fs::write(root.join(f).join(lib), b"").unwrap();
        }
        // No active.txt, no flat library: the first per-flavor dir in order (cuda).
        assert_eq!(
            find_onnxruntime_from(None, None, &root).library,
            Some(root.join("cuda").join(lib))
        );
        // A legacy flat install wins over unmarked per-flavor dirs...
        std::fs::write(root.join(lib), b"").unwrap();
        assert_eq!(
            find_onnxruntime_from(None, None, &root).library,
            Some(root.join(lib))
        );
        // ...but active.txt wins over the flat install.
        write_active_flavor(&root, "cpu").unwrap();
        assert_eq!(read_active_flavor(&root).as_deref(), Some("cpu"));
        assert_eq!(
            find_onnxruntime_from(None, None, &root).library,
            Some(root.join("cpu").join(lib))
        );
        // An active flavor that is not installed falls through.
        write_active_flavor(&root, "directml").unwrap();
        assert_eq!(
            find_onnxruntime_from(None, None, &root).library,
            Some(root.join(lib))
        );
        assert!(write_active_flavor(&root, "../evil").is_err());
        let temps: Vec<String> = std::fs::read_dir(&root)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp"))
            .collect();
        assert!(
            temps.is_empty(),
            "no active.txt temporary file is left: {temps:?}"
        );
        std::fs::write(root.join(ORT_ACTIVE_FILE), "nonsense").unwrap();
        assert_eq!(read_active_flavor(&root), None);
    }
}
