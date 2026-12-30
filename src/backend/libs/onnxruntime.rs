//! ONNX Runtime library lookup (pure apart from directory listings; shared with
//! `setup-onnxruntime` and the download manager). Layout under `<exe_dir>/onnxruntime/`:
//! - one directory per installed flavor (`cpu/`, `cuda/`, `directml/`, `coreml/`), each holding
//!   the shared library (plus provider libraries / DirectML.dll) flat and a `flavor.txt`;
//! - `active.txt` naming the flavor this process loads (a process can load only one);
//! - legacy (before phase 7.2): the libraries flat in `onnxruntime/` itself, with `flavor.txt`.

use super::pick_library;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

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
