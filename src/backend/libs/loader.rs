//! Opening shared libraries and reading their symbols: by absolute path from a folder the load
//! guard admits ([`open_path`]) or by bare name from the system ([`open_system`]), with the OS cause
//! in the error text ([`dl_error`]). On Windows also where the process looks for a DLL
//! ([`harden_dll_search`], [`register_dll_dir`]) and its `PATH`: the runtime folders put on it, the
//! one an elevated run is confined to ([`confine_path`]) and the one a child process gets
//! ([`child_path`]). The trust boundary is in the docs of [`super`].

#[cfg(windows)]
use super::note;
#[cfg(windows)]
use crate::sync::LockExt;
use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::sync::{Mutex, OnceLock};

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
    if super::super::load_guard::checks_folders() {
        return std::env::join_paths(confined_path(&system_root())).ok();
    }
    original_path()
}

/// The `PATH` this process started with, kept by [`confine_path`]: where an elevated run still
/// looks for a system CUDA, cuDNN or TensorRT install ([`super::cuda::cuda_search_dirs_here`]).
#[cfg(windows)]
pub(super) static PATH_BEFORE_CONFINING: OnceLock<std::ffi::OsString> = OnceLock::new();

/// S1d (Windows): in a run whose folders are checked, this process's `PATH` becomes
/// [`confined_path`]; folders added later are admitted ones ([`prepend_to_path`]). A library
/// loaded with `LOAD_WITH_ALTERED_SEARCH_PATH` (ONNX Runtime's CUDA and TensorRT providers load
/// cuFFT, cuBLASLt, nvonnxparser and nvinfer_plugin by name) still searches every `PATH` folder,
/// which no check covered. Once per process, right after the command's policy is set
/// ([`super::super::load_guard::install`]). Nothing elsewhere (Unix reads `LD_LIBRARY_PATH` at start).
pub(crate) fn confine_path() {
    #[cfg(windows)]
    {
        // A command that loads and starts nothing keeps its PATH (N2): it has no use for one.
        use super::super::load_guard::{Use, checks_folders, uses_none};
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
pub(super) fn prepend_to_path(dirs: &[PathBuf]) {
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
    // SAFETY: see `super::ov::prepare_environment`.
    unsafe { std::env::set_var("PATH", joined) };
    for d in &new {
        note(format!("prepended {} to PATH", d.display()));
    }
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
/// ([`super::super::load_guard::admit`], [`super::super::load_guard::Depth::Tree`]). On Windows the DLL's own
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
    use super::super::load_guard::{Depth, Use, admit};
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
pub(super) unsafe fn open_admitted(path: &Path) -> Result<libloading::Library, String> {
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
