//! NVIDIA CUDA libraries (`nvidia-cuda-libs`, extracted flat into `onnxruntime/cuda-libs`).
//!
//! ONNX Runtime's CUDA provider links cudart, cuBLAS(Lt), cuDNN 9, cuFFT and cuRAND by name
//! (`DT_NEEDED` / PE imports), and cuDNN loads its sub-libraries by name at run time. The
//! directory cannot be put on `LD_LIBRARY_PATH` after the process started, so every library is
//! preloaded by absolute path: a later by-name load then finds the already loaded module (glibc
//! matches loaded objects by soname; Windows uses an already loaded DLL of the same module
//! name). On Windows the directory is also prepended to `PATH` for anything loaded later.
//!
//! A system install (toolkit, distro packages) is looked for in the folders of
//! [`cuda_search_dirs_here`] and loaded from there by path ([`probe_cuda_library`]).

use super::ENV_LIBRARY_PATH;
#[cfg(unix)]
use super::loader::dl_error;
use super::loader::system_root;
#[cfg(windows)]
use super::loader::{PATH_BEFORE_CONFINING, open_admitted, prepend_to_path};
use crate::sync::LockExt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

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

/// Preload every CUDA library in `dir` by absolute path (see the module docs), in
/// [`cuda_preload_order`], retrying failures until no pass makes progress. Runs once per
/// process; later calls return the first result. The libraries stay loaded for the process.
/// An error when the load guard refuses the folder ([`super::super::load_guard::admit`]): nothing is
/// loaded, registered or added to `PATH` then.
pub fn preload_cuda_libs(dir: &Path) -> Result<CudaPreload, String> {
    super::super::load_guard::admit(
        super::super::load_guard::Use::Runtime,
        "the CUDA libraries",
        None,
    )?;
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
    use super::super::load_guard::{Depth, Use, admit};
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

/// Load one CUDA library by absolute path and keep it loaded. The load guard admits its folder
/// with the files directly in it (the library picks up its siblings by name; nobody else may
/// add or change one) and the file, each with the folders above: a system folder
/// (`/usr/lib/x86_64-linux-gnu`, the CUDA toolkit's `bin`) is never walked deeper;
/// `cuda-libs`, ours, was admitted whole by [`preload_cuda_libs`].
fn open_cuda_lib(path: &Path) -> Result<(), String> {
    use super::super::load_guard::{Depth, Use, admit};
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
    if super::super::load_guard::checks_folders()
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
        // ([`super::loader::harden_dll_search`]).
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
    /// folder nobody named that fails the folder rule ([`super::super::load_guard::passes`], which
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

/// [`super::super::load_guard::passes`] for a CUDA library `file` in `dir`, a folder nobody named: the
/// folder with the files directly in it, then the file, as [`open_cuda_lib`] admits them.
fn unnamed_cuda_folder_passes(dir: &Path, file: &Path) -> Result<(), String> {
    use super::super::load_guard::{Depth, finding, passes};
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
/// `PATH` it started with, not the confined one ([`super::loader::confine_path`]), and leaves out the Windows
/// folder and its system folders ([`without_system_folders`]): a CUDA library is never loaded
/// from there, and a folder it is loaded from is admitted with every file in it, then put on the
/// `PATH` ([`open_cuda_lib`]). [`CudaSearch::find`] then skips found folders that fail.
pub(crate) fn cuda_search_dirs_here(extra: &[&Path]) -> CudaSearch {
    let env = cuda_env();
    let home = env.home.as_deref();
    let elevated = cfg!(windows) && super::super::load_guard::checks_folders();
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
    /// Windows: the `PATH` this process started with, when [`super::loader::confine_path`] replaced it.
    pub(crate) at_start: Option<std::ffi::OsString>,
}

#[cfg(test)]
thread_local! {
    /// A test's [`CudaEnv`] for its own thread ([`with_cuda_env`]).
    static TEST_CUDA_ENV: std::cell::RefCell<Option<CudaEnv>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` on this thread with `env` as what the CUDA search reads (tests only: the process
/// environment and [`super::loader::PATH_BEFORE_CONFINING`] reach every test). Only Windows tests use it.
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
