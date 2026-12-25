//! OpenVINO before `Core::new()`: which install folder is used ([`openvino_install_dir`]) and whether
//! it holds the library ([`holds_openvino`]), the environment and the preload that let the finder and
//! the loader get it ([`prepare_environment`]; why each system needs its own: the docs of
//! [`super`]), which library this process loaded ([`loaded_openvino_c`]), and the text for when there
//! is none ([`diagnostics`]).

#[cfg(unix)]
use super::loader::dl_error;
use super::loader::harden_dll_search;
#[cfg(windows)]
use super::loader::prepend_to_path;
#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
use super::loader::{open_path, symbol};
use super::{ENV_LIBRARY_PATH, NOTES, note, pick_library};
use crate::sync::LockExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub(crate) const BUNDLED_DIR_NAME: &str = "openvino";

pub(crate) const ENV_INSTALL_DIR: &str = "OPENVINO_INSTALL_DIR";
const ENV_INTEL_DIR: &str = "INTEL_OPENVINO_DIR";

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
pub(super) static LOADED_OPENVINO_C: Mutex<Option<PathBuf>> = Mutex::new(None);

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
pub(crate) fn holds_a_library() -> bool {
    std::env::current_exe().is_ok_and(|exe| openvino_sys::load_from(exe.join("none")).is_ok())
}

/// After the `openvino::Core::new` that loaded the library, also when it then failed: it is the one
/// the finder picks, unless [`prepare_environment`] loaded it.
pub(crate) fn note_loaded() {
    if let Some(lib) = openvino_sys::library::find() {
        note_held(&lib);
    }
}

/// `lib` was just loaded, or tried: record it as this process's library if there is one now and none
/// is recorded. Not only after a success: a library that is too old gives an error and stays.
pub(super) fn note_held(lib: &Path) {
    if holds_a_library() {
        let mut loaded = LOADED_OPENVINO_C.lock_recover();
        loaded.get_or_insert_with(|| lib.to_path_buf());
    }
}

/// The library the last [`prepare_environment`] tried to load in vain.
static FAILED_OPENVINO_C: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Load `openvino_c` from the file `lib`. A failure is only noted: `Core::new` fails after it.
fn load_openvino_c(lib: &Path) {
    match openvino_sys::library::load_from(lib) {
        Ok(()) => note(format!("loaded {}", lib.display())),
        Err(e) => {
            note(format!("loading {} failed: {e}", lib.display()));
            *FAILED_OPENVINO_C.lock_recover() = Some(lib.to_path_buf());
        }
    }
    note_held(lib);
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
    if same_folder(dir, env_dir) {
        return None;
    }
    let instead = if holds_openvino(env_dir) {
        "so OpenVINO loads from there"
    } else {
        "although OpenVINO is not there"
    };
    Some(format!(
        "{what} {} is ignored because {ENV_INSTALL_DIR} is set to {}, {instead}; \
         the variable was most likely exported by an Intel OpenVINO install's setupvars \
         script and may be a different OpenVINO version; unset {ENV_INSTALL_DIR} for the service \
         (or point it at {}) to use the {what}",
        dir.display(),
        env_dir.display(),
        dir.display()
    ))
}

/// `p` without links, also when it, or folders above it, do not exist yet.
fn real_path(p: &Path) -> PathBuf {
    match (std::fs::canonicalize(p), p.parent(), p.file_name()) {
        (Ok(real), ..) => real,
        (_, Some(dir), Some(name)) => real_path(dir).join(name),
        _ => p.to_path_buf(),
    }
}

/// Both paths name one folder, in whatever spelling, whether it exists yet or not.
fn same_folder(a: &Path, b: &Path) -> bool {
    let (a, b) = (real_path(a), real_path(b));
    a == b || cfg!(windows) && a.as_os_str().eq_ignore_ascii_case(b.as_os_str())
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

/// The folder `OPENVINO_INSTALL_DIR` names when it was set outside this process: OpenVINO is then
/// loaded from there, whatever the config says.
pub(crate) fn openvino_dir_from_outside() -> Option<PathBuf> {
    let set_here = INSTALL_DIR_SET.load(std::sync::atomic::Ordering::Relaxed);
    std::env::var_os(ENV_INSTALL_DIR)
        .filter(|v| !v.is_empty() && !set_here)
        .map(PathBuf::from)
}

/// [`openvino_dir_from_outside`] when it is another folder than `ours`, the one the server downloads
/// OpenVINO into: a downloaded one is then not used.
pub(crate) fn openvino_dir_instead_of(ours: &Path) -> Option<PathBuf> {
    openvino_dir_from_outside().filter(|dir| !same_folder(dir, ours))
}

/// Set up environment variables so the finder can locate the runtime (and, on affected Windows
/// CPUs, `ONEDNN_MAX_CPU_ISA`; see [`super::super::cpu_isa`]).
/// `explicit` (from config `openvino_dir`) wins over `<exe_dir>/openvino`; an already-set
/// `OPENVINO_INSTALL_DIR` is left untouched.
///
/// An error when this process's command may not load OpenVINO from that folder
/// ([`super::super::load_guard::admit`]: checked first for a command that never loads a runtime, again
/// on the folder after a staged update is swapped in, and on the folder of the `openvino_c`
/// library the finder picks, which is then loaded from there, [`pin_openvino_c`]).
pub fn prepare_environment(explicit: Option<&Path>) -> Result<(), String> {
    use super::super::load_guard::{Depth, Use, admit};
    admit(Use::Runtime, "the OpenVINO runtime", None)?;
    harden_dll_search();
    NOTES.lock_recover().clear();
    *FAILED_OPENVINO_C.lock_recover() = None;
    *OVERRIDE_WARNING.lock_recover() = None;
    // Before OpenVINO loads: cap oneDNN's ISA on Windows CPUs whose AMX path faults (decided once).
    if let Some(n) = super::super::cpu_isa::apply() {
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
        super::super::load_guard::forget(dir);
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
    // Not once a library is held: a load then succeeds and does nothing.
    #[cfg(unix)]
    if let Some(dir) = &install_dir
        && !holds_a_library()
    {
        preload_dependencies(dir);
        if let Some(lib_dir) = lib_dir_of(dir) {
            load_openvino_c(&lib_dir.join(openvino_c_file_name()));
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
/// checked ([`super::super::load_guard::checks_folders`]); nothing when this process loaded one
/// already or none is found (`Core::new` then says so).
fn pin_openvino_c() -> Result<(), String> {
    use super::super::load_guard::{Depth, Use, admit};
    if !super::super::load_guard::checks_folders() || LOADED_OPENVINO_C.lock_recover().is_some() {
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
    load_openvino_c(&lib);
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

/// Load the OpenVINO dependency chain by absolute path (see the docs of [`super`]). Failures are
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
    let failed = FAILED_OPENVINO_C.lock_recover().clone();
    let found = failed.or(found);
    let notes = NOTES.lock_recover().clone();
    let held = holds_a_library();
    let mut s = String::new();
    if held {
        let lib = LOADED_OPENVINO_C.lock_recover().clone();
        let lib = lib.map_or_else(
            || "an OpenVINO library whose path is not known".to_string(),
            |p| p.display().to_string(),
        );
        s = format!(
            "This process holds {lib}: it was loaded but does not work, because it is too old or a \
             file beside it is missing or damaged. Another OpenVINO, also a repaired copy, is used \
             only after a restart of the service or the program. "
        );
    }
    s.push_str(&format!(
        "OpenVINO runtime lookup for {}: checked {}.",
        openvino_c_file_name(),
        checked.join(", ")
    ));
    if !notes.is_empty() {
        s.push_str(&format!(" Environment setup: {}.", notes.join("; ")));
    }
    match &found {
        // What is held is named above; what is found now can be another one.
        _ if held => {}
        Some(p) => s.push_str(&format!(
            " Found {} (if loading still fails, a dependent library or plugin next to it is missing).",
            p.display()
        )),
        None => s.push_str(&format!(
            " {} was NOT found there (system dirs such as /opt/intel/openvino may still be probed).",
            openvino_c_file_name()
        )),
    }
    if let Some(dir) = openvino_dir_from_outside() {
        s.push_str(&format!(
            " {ENV_INSTALL_DIR} is set to {}, so an OpenVINO downloaded into another folder is not \
             used: correct or unset the variable, then restart the service or the program. Where it \
             names the folder the server downloads OpenVINO into, run `blue-onyx-prism setup-openvino` \
             instead.",
            dir.display()
        ));
    } else if held {
        s.push_str(
            " Run `blue-onyx-prism setup-openvino` to download OpenVINO (an `openvino_dir` in the \
             config file wins over it), then restart.",
        );
    } else if found.is_none() {
        s.push_str(" Run `blue-onyx-prism setup-openvino` to download OpenVINO.");
    }
    s
}

#[cfg(test)]
mod tests;
