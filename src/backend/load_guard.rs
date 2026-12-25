//! What a command line run may load or start (audit S1d): the runtime libraries (OpenVINO,
//! ONNX Runtime, the CUDA libraries) and the tools (`uv` and the Python environments under
//! `<data root>/tools`) are folders the service's account can write. A command that loads or runs
//! them with administrator rights would run code that account could have changed.
//!
//! - **Classes.** The command line sorts every command into a [`Class`] (an exhaustive `match`
//!   in [`crate::cli::command_class`], so a new command has to choose) and installs it once,
//!   first thing ([`install`]). A process that installs none (the service exe, every test) is
//!   never limited; the console server (`blue-onyx-prism` without a command) installs one.
//! - **The latch.** A [`Class::NoRuntime`] command never loads a runtime and never starts a tool.
//!   Reaching such a load is a bug: the choke point refuses it with an error naming the command
//!   ([`admit`]) and the run ends with that error, never silently.
//! - **Elevated runs.** Any other command, run elevated (Windows: an elevated token or SYSTEM;
//!   Unix: effective uid 0; [`elevation`]), first checks the folders it would use ([`preflight`]),
//!   and every choke point checks again on the folder it is about to load from or run in
//!   ([`admit`]): each must be changeable by administrators and this account only ([`verdict`]).
//!   [`decide`] is the whole rule, pure. Such a run also swaps in no staged update and puts back
//!   no set-aside install (`resources::manager::before_load`), reads no compiled-model cache
//!   ([`no_cache`]) and runs with a `PATH` of system folders and admitted ones only.
//!
//! The choke points, one per kind: OpenVINO in [`super::libs::prepare_environment`] (the folder
//! of the `openvino_c` library the finder picked, which [`super::OvCore::new`] then loads), a
//! library opened by path in [`super::libs::open_path`] (ONNX Runtime's version read, the Apple
//! property call), the CUDA loads (`cuda-libs` preload, the CUDA probes, `libs::cuda::open_cuda_lib`),
//! ONNX Runtime in `ort::OrtRuntime::new`, and the one spawn path of tools,
//! `resources::export`'s `Tree::spawn`. System libraries the OS loader finds by name
//! (`open_system`: the NVIDIA driver, NVML, DXGI) and short helper programs ([`crate::command`])
//! are not runtimes of ours and pass.
//!
//! **Folder rule** ([`verdict`], in [`folder_rule`]): who may change a path, read as deep as its
//! [`Depth`] says.
//!
//! **Owner rule** ([`ownership`]): what root may *write* to is asked by owner alone, for commands
//! that change the data root ([`crate::cli::command_writes`]) and the orphan sweep
//! ([`crate::children::sweep_orphans_once`]).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

mod folder_rule;
mod owner;
pub use folder_rule::{folder_verdict, verdict};
pub use owner::{Ownership, account_name_of, ownership, ownership_for, sudo_user};

// For `owner`, which judges owners by the same rule.
use folder_rule::sudo_uid;
#[cfg(unix)]
use folder_rule::unix_link_offender;

/// What a choke point is about to do (for messages and [`preflight`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Use {
    /// Load a runtime library (OpenVINO, ONNX Runtime, CUDA).
    Runtime,
    /// Start a tool (`uv`, a Python environment).
    Tools,
}

/// What a command may load or start (see the module docs). Chosen per command by an exhaustive
/// `match` ([`crate::cli::command_class`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// Loads no runtime and starts no tool (system libraries such as the NVIDIA driver pass).
    NoRuntime,
    /// Loads the runtime libraries.
    LoadsRuntime,
    /// Starts the tools.
    RunsTools,
    /// Does both (the console server, training with its benchmark, auto-label with a model).
    LoadsRuntimeAndRunsTools,
}

impl Class {
    /// The class of a command that may load runtimes (`runtime`) and / or start tools (`tools`).
    pub fn of(runtime: bool, tools: bool) -> Self {
        match (runtime, tools) {
            (false, false) => Self::NoRuntime,
            (true, false) => Self::LoadsRuntime,
            (false, true) => Self::RunsTools,
            (true, true) => Self::LoadsRuntimeAndRunsTools,
        }
    }

    /// Whether a command of this class uses `u`: which folders [`preflight`] checks. Only
    /// [`Class::NoRuntime`] is latched; the others are checked where they load ([`decide`]).
    pub fn allows(self, u: Use) -> bool {
        match self {
            Self::LoadsRuntimeAndRunsTools => true,
            Self::NoRuntime => false,
            Self::LoadsRuntime => u == Use::Runtime,
            Self::RunsTools => u == Use::Tools,
        }
    }
}

/// With what rights this process runs ([`elevation`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Elevation {
    /// A normal account (Windows: a token that is not elevated).
    None,
    /// Windows: an elevated administrator token (or one whose elevation could not be read).
    Administrator,
    /// Windows: the SYSTEM account.
    System,
    /// Unix: effective uid 0.
    Root,
}

impl Elevation {
    pub fn is_elevated(self) -> bool {
        self != Self::None
    }

    /// "with administrator rights (elevated)" and the like, for messages.
    fn describe(self) -> &'static str {
        match self {
            Self::None => "without administrator rights",
            Self::Administrator => "with administrator rights (elevated)",
            Self::System => "as SYSTEM",
            Self::Root => "as root",
        }
    }
}

/// How much of a path the folder rule reads ([`verdict`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Depth {
    /// The folder, everything in it and every folder above it: a folder of code of ours (the
    /// runtime folders, `tools`).
    Tree,
    /// The entry itself and every folder above it: data (the training folder, a tool's working
    /// folder) or one named library file.
    Shallow,
    /// The folder itself, the entries directly in it (a link there also where it leads) and every
    /// folder above it, never deeper: a system folder libraries are loaded from by name and by
    /// path (the CUDA toolkit's `bin`, `/usr/lib/x86_64-linux-gnu`), whose sibling files the
    /// loader may also pick up.
    Files,
}

/// A path a command would load from or run in, for [`preflight`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Folder {
    pub u: Use,
    /// What it holds, for messages ("the OpenVINO runtime").
    pub what: String,
    pub path: PathBuf,
    pub depth: Depth,
}

impl Folder {
    pub fn new(u: Use, what: impl Into<String>, path: PathBuf, depth: Depth) -> Self {
        Self {
            u,
            what: what.into(),
            path,
            depth,
        }
    }
}

/// Who may change a path ([`verdict`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Only administrators and this account (Windows: Administrators, SYSTEM, TrustedInstaller,
    /// this account; Unix: root or this user) can change it.
    AdminOnly,
    /// No such path, and what is made there would be private as well; or none of ours (a system
    /// library the OS loader finds by name).
    Absent,
    /// `path` (the entry, something in it or a folder above it, or for a missing path the
    /// folder it would be made in) can be changed by `who`.
    Open { path: PathBuf, who: String },
    /// The permissions of `path` could not be read.
    Unreadable { path: PathBuf, error: String },
}

/// What a choke point does ([`decide`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// Go ahead.
    Allow,
    /// The command never loads or starts anything: a bug, refused.
    Latch,
    /// Elevated, and the path can be changed by others: refused.
    Refuse(Verdict),
}

/// The rule (pure): a command that loads nothing is latched; any other one not elevated may; an
/// elevated one only from a path only administrators and this account can change (`verdict` is
/// asked only then). A process with no class installed (the service exe) never asks.
pub fn decide(class: Class, elevated: bool, verdict: impl FnOnce() -> Verdict) -> Decision {
    if class == Class::NoRuntime {
        return Decision::Latch;
    }
    if !elevated {
        return Decision::Allow;
    }
    match verdict() {
        Verdict::AdminOnly | Verdict::Absent => Decision::Allow,
        v => Decision::Refuse(v),
    }
}

/// The installed command and its class ([`install`]).
#[derive(Debug, Clone)]
struct Policy {
    command: String,
    class: Class,
    elevation: Elevation,
}

static POLICY: OnceLock<Policy> = OnceLock::new();

#[cfg(test)]
thread_local! {
    /// A test's policy for its own thread (the process-wide one would reach parallel tests).
    static TEST_POLICY: std::cell::RefCell<Option<Policy>> = const { std::cell::RefCell::new(None) };
}

/// With what rights this process runs: [`elevation`], or a test's policy on its thread.
pub(crate) fn rights() -> Elevation {
    #[cfg(test)]
    if let Some(p) = TEST_POLICY.with(|t| t.borrow().clone()) {
        return p.elevation;
    }
    elevation()
}

/// The policy in force: a test's on its thread, else the installed one.
fn current() -> Option<Policy> {
    #[cfg(test)]
    if let Some(p) = TEST_POLICY.with(|t| t.borrow().clone()) {
        return Some(p);
    }
    POLICY.get().cloned()
}

/// Set this process's command (`blue-onyx-prism list-devices`) and its class, once, before
/// anything loads; the rights it runs with. A later call keeps the first.
pub fn install(command: &str, class: Class) -> Elevation {
    let elevation = elevation();
    let _ = POLICY.set(Policy {
        command: command.to_string(),
        class,
        elevation,
    });
    super::libs::confine_path();
    POLICY.get().map_or(elevation, |p| p.elevation)
}

/// Whether this process's command makes none of `uses` (false when no command is installed).
/// `&[Use::Runtime]`: it loads no runtime ([`Class::NoRuntime`], or [`Class::RunsTools`] alone:
/// `fetch model:*`, the tool jobs of `train`), so code that would load a library only to learn
/// something (the system CUDA probe of `resolve`) looks at files instead. `&[Use::Runtime,
/// Use::Tools]`: it loads and starts nothing ([`Class::NoRuntime`]), so it keeps its `PATH`.
pub fn uses_none(uses: &[Use]) -> bool {
    current().is_some_and(|p| uses.iter().all(|u| !p.class.allows(*u)))
}

/// Whether this run's folders are checked: a command is installed and runs elevated.
pub fn checks_folders() -> bool {
    current().is_some_and(|p| p.elevation.is_elevated())
}

/// Whether a load skips the compiled-model caches ([`super::LoadRequest::no_cache`]): when asked,
/// and always in a run whose folders are checked. OpenVINO's CACHE_DIR blobs and TensorRT engines
/// live in the cache folder the service's account writes; an elevated run never reads them.
pub fn no_cache(requested: bool) -> bool {
    requested || checks_folders()
}

/// Run `f` on this thread with `command` / `class` / `elevation` in force (tests only).
#[cfg(test)]
pub(crate) fn with_test_policy<R>(
    command: &str,
    class: Class,
    elevation: Elevation,
    f: impl FnOnce() -> R,
) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_POLICY.with(|t| *t.borrow_mut() = None);
        }
    }
    TEST_POLICY.with(|t| {
        *t.borrow_mut() = Some(Policy {
            command: command.to_string(),
            class,
            elevation,
        })
    });
    let _reset = Reset;
    f()
}

/// Refusals the choke points made in this process ([`admit`]), each once, in order.
static REFUSALS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Every refusal a choke point made in this process. A command whose runtime setup keeps going
/// after a failed load (`list-devices` shows "not available") still ends with an error: the
/// command line fails the run when this is not empty.
pub fn refusals() -> Vec<String> {
    REFUSALS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Paths found [`Verdict::AdminOnly`] in this process, with the depth read (a runtime folder is
/// asked once per file it holds; `tools` once per tool started). Nothing else is kept: a missing
/// folder may be made before the next ask, an open one ends the run.
static ADMIN_ONLY: Mutex<Vec<(PathBuf, Depth)>> = Mutex::new(Vec::new());

/// [`verdict`], remembered when [`Verdict::AdminOnly`].
fn cached_verdict(path: &Path, depth: Depth) -> Verdict {
    let lock = || {
        ADMIN_ONLY
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    };
    if lock().iter().any(|(p, d)| p == path && *d == depth) {
        return Verdict::AdminOnly;
    }
    let v = verdict(path, depth);
    if v == Verdict::AdminOnly {
        lock().push((path.to_path_buf(), depth));
    }
    v
}

/// Forget what was found for `dir` and anything in it: an install or a staged update was just put
/// there (`resources::manager::place`, `before_load`), so the next ask reads it again.
pub fn forget(dir: &Path) {
    ADMIN_ONLY
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|(p, _)| !p.starts_with(dir));
}

/// The choke point: this process is about to do `u` with `what` (a library or program, for the
/// message) from `at` (a path and how much of it to read; None: nothing of ours is named yet,
/// only the latch applies). Ok unless the installed policy refuses ([`decide`]); a refusal is
/// logged and kept for [`refusals`], and its error says what happened, why and what to do
/// instead.
pub fn admit(u: Use, what: &str, at: Option<(&Path, Depth)>) -> Result<(), String> {
    let Err(msg) = evaluate(u, what, at) else {
        return Ok(());
    };
    let mut seen = REFUSALS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !seen.contains(&msg) {
        tracing::error!("{msg}");
        seen.push(msg.clone());
    }
    Err(msg)
}

/// Whether a run whose folders are checked may load from `path` read at `depth`, recording
/// nothing (no refusal, no log): for folders nobody named for this use, which a caller skips
/// when they fail (system CUDA on the library path, `libs::cuda_search_dirs_here`). Ok in any
/// other run.
pub fn passes(path: &Path, depth: Depth) -> Result<(), Verdict> {
    if !checks_folders() {
        return Ok(());
    }
    match cached_verdict(path, depth) {
        Verdict::AdminOnly | Verdict::Absent => Ok(()),
        v => Err(v),
    }
}

/// Why `v` fails the folder rule, for messages (`C:\x can also be changed by Everyone`).
pub fn finding(v: &Verdict) -> String {
    match v {
        Verdict::Open { path, who } => {
            format!(
                "{} can also be changed by {}",
                path.display(),
                account_name(who)
            )
        }
        Verdict::Unreadable { path, error } => format!(
            "the permissions of {} could not be read ({error})",
            path.display()
        ),
        Verdict::AdminOnly | Verdict::Absent => "it is not limited to administrators".to_string(),
    }
}

/// [`admit`] without keeping the refusal.
fn evaluate(u: Use, what: &str, at: Option<(&Path, Depth)>) -> Result<(), String> {
    let Some(p) = current() else {
        return Ok(());
    };
    let verdict = || at.map_or(Verdict::Absent, |(path, d)| cached_verdict(path, d));
    match decide(p.class, p.elevation.is_elevated(), verdict) {
        Decision::Allow => Ok(()),
        Decision::Latch => Err(latch_text(&p.command, u, what)),
        Decision::Refuse(v) => Err(refusal_text(
            &p.command,
            p.elevation,
            u,
            what,
            at.map_or(Path::new(""), |(path, _)| path),
            &v,
        )),
    }
}

/// Before an elevated command starts its work: each folder it would load from or run in must
/// pass ([`decide`]); the first refusal is the error. Uses its class does not make are skipped.
/// Nothing when no policy is installed or the run is not elevated.
pub fn preflight(folders: &[Folder]) -> Result<(), String> {
    let Some(p) = current() else {
        return Ok(());
    };
    for f in folders {
        if p.class.allows(f.u) {
            evaluate(f.u, &f.what, Some((&f.path, f.depth)))?;
        }
    }
    Ok(())
}

/// The folders the runtimes of these options load from, as [`super::Runtimes::new_with`] finds
/// them: OpenVINO ([`super::libs::openvino_install_dir`]), and with the `onnxruntime` feature
/// the ONNX Runtime library's folder and `cuda-libs`. For [`preflight`].
pub fn runtime_folders(openvino_dir: Option<&Path>, ort: &super::OrtOptions) -> Vec<Folder> {
    let mut out = Vec::new();
    if let Some(d) = super::libs::openvino_install_dir(openvino_dir) {
        out.push(Folder::new(
            Use::Runtime,
            "the OpenVINO runtime",
            d,
            Depth::Tree,
        ));
    }
    if cfg!(feature = "onnxruntime") {
        if let Some(dir) = ort.lookup().library.as_deref().and_then(Path::parent) {
            out.push(Folder::new(
                Use::Runtime,
                "the ONNX Runtime library",
                dir.to_path_buf(),
                Depth::Tree,
            ));
        }
        if let Some(d) = ort.cuda_libs_dir.as_ref().filter(|d| d.is_dir()) {
            out.push(Folder::new(
                Use::Runtime,
                "the CUDA libraries",
                d.clone(),
                Depth::Tree,
            ));
        }
    }
    // A staged update (`.<name>.pending`) is not checked: a checked run never swaps one in
    // (`manager::before_load`), and one the service staged would read as open.
    out
}

/// The error of a latched choke point (a bug).
fn latch_text(command: &str, u: Use, what: &str) -> String {
    let (never, verb) = match u {
        Use::Runtime => ("load a runtime library", "load"),
        Use::Tools => ("start a tool", "run"),
    };
    format!(
        "internal error: `{command}` must never {never}, but it was about to {verb} {what}; it \
         was stopped before anything ran. This is a bug in Blue Onyx Prism: please report it \
         with this message"
    )
}

/// The error of a refused elevated load: what happened, why, and what to do instead.
fn refusal_text(
    command: &str,
    elevation: Elevation,
    u: Use,
    what: &str,
    folder: &Path,
    v: &Verdict,
) -> String {
    let why = finding(v);
    let verb = match u {
        Use::Runtime => "load",
        Use::Tools => "run",
    };
    let how = elevation.describe();
    let instead = match u {
        Use::Runtime => runtime_alternatives(),
        Use::Tools => tools_alternatives(),
    };
    format!(
        "refused: `{command}` runs {how} and would {verb} {what} from {}, but {why}. Code from \
         there would run {how}, so whoever can change that folder (the service's account \
         included) could take over this machine. Instead:\n{instead}",
        folder.display()
    )
}

/// What to do instead of loading a runtime elevated (per platform).
fn runtime_alternatives() -> String {
    let mut lines = vec![
        "  - use the web UI: the Config page's device dropdown shows what can run here and why, \
         and the Benchmark pages measure the models on each device; the service does both as \
         its own account"
            .to_string(),
    ];
    if cfg!(windows) {
        lines.push(
            "  - run this command from a prompt that is not elevated (a service account such as \
             LocalService cannot be signed in to)"
                .to_string(),
        );
    } else {
        lines.push(
            "  - run it as the service's account instead of root, e.g. `sudo -u blueonyx \
             blue-onyx-prism ...` (macOS: `sudo -u _blueonyx ...`)"
                .to_string(),
        );
    }
    lines.push(
        "  - or install the runtime into a folder only administrators can change and name it \
         (`openvino_dir` / `onnxruntime_dir` in the config, `--openvino-dir` for list-devices)"
            .to_string(),
    );
    lines.join("\n")
}

/// What to do instead of starting a tool elevated (per platform).
fn tools_alternatives() -> String {
    let mut lines = vec![
        "  - start it from the web UI (the Train area, the Resources page): the service runs \
         it as its own account"
            .to_string(),
    ];
    if cfg!(windows) {
        lines.push(
            "  - run this command from a prompt that is not elevated, with a config of its own"
                .to_string(),
        );
    } else {
        lines.push(
            "  - run it as the service's account instead of root, e.g. `sudo -u blueonyx \
             blue-onyx-prism ...` (macOS: `sudo -u _blueonyx ...`)"
                .to_string(),
        );
    }
    lines.push(
        "  - or use a config whose `download_dir` (it holds `tools`) and training folder only \
         administrators can change"
            .to_string(),
    );
    lines.join("\n")
}

/// A readable name for an account in a verdict (well-known SIDs, `owner <SID>`), else the text.
fn account_name(who: &str) -> String {
    if let Some(owner) = who.strip_prefix("owner ") {
        return format!("its owner, {}", account_name(owner));
    }
    let name = match who {
        "S-1-1-0" => "Everyone",
        "S-1-5-32-545" => "Users",
        "S-1-5-11" => "Authenticated Users",
        "S-1-5-4" => "INTERACTIVE",
        "S-1-5-19" => "LocalService",
        "S-1-5-20" => "NetworkService",
        s if s.starts_with("S-1-5-80-") => return format!("a service account ({s})"),
        other => other,
    };
    name.to_string()
}

// ---- elevation ----------------------------------------------------------------------------

/// With what rights this process runs (read once). Windows: SYSTEM, else the token's
/// elevation (`GetTokenInformation(TokenElevation)`); a token that cannot be read counts as
/// elevated (the folder check then runs; it fails closed). Unix: effective uid 0.
pub fn elevation() -> Elevation {
    static E: OnceLock<Elevation> = OnceLock::new();
    *E.get_or_init(read_elevation)
}

#[cfg(windows)]
fn read_elevation() -> Elevation {
    if super::acl::current_user_sid().is_ok_and(|s| s == "S-1-5-18") {
        return Elevation::System;
    }
    match windows_token_elevated() {
        Ok(false) => Elevation::None,
        Ok(true) => Elevation::Administrator,
        Err(e) => {
            tracing::warn!("{e}; treating this run as elevated");
            Elevation::Administrator
        }
    }
}

#[cfg(windows)]
fn windows_token_elevated() -> Result<bool, String> {
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::Security::{
        GetTokenInformation, TOKEN_ELEVATION, TOKEN_QUERY, TokenElevation,
    };
    use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
    let mut token = HANDLE::default();
    // SAFETY: GetCurrentProcess returns a pseudo handle that needs no closing; `token` is a live,
    // writable out value, closed below once opened.
    unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) }
        .map_err(|e| format!("opening this process's token failed: {e}"))?;
    let mut elevation = TOKEN_ELEVATION::default();
    let size = u32::try_from(std::mem::size_of::<TOKEN_ELEVATION>()).unwrap_or(u32::MAX);
    let mut len = 0u32;
    // SAFETY: `elevation` is a live, writable TOKEN_ELEVATION of `size` bytes, the buffer
    // TokenElevation fills; `len` is a live out value; `token` was opened above.
    let read = unsafe {
        GetTokenInformation(
            token,
            TokenElevation,
            Some(std::ptr::from_mut(&mut elevation).cast()),
            size,
            &mut len,
        )
    };
    // SAFETY: `token` was opened above and is closed exactly once.
    let _ = unsafe { CloseHandle(token) };
    read.map_err(|e| format!("reading this process's elevation failed: {e}"))?;
    Ok(elevation.TokenIsElevated != 0)
}

#[cfg(unix)]
fn read_elevation() -> Elevation {
    if euid() == 0 {
        Elevation::Root
    } else {
        Elevation::None
    }
}

#[cfg(not(any(windows, unix)))]
fn read_elevation() -> Elevation {
    Elevation::None
}

/// This process's effective uid.
#[cfg(unix)]
pub(crate) fn euid() -> u32 {
    // SAFETY: geteuid takes no arguments, cannot fail and touches no memory of ours.
    unsafe { libc::geteuid() }
}

#[cfg(test)]
pub(crate) mod tests;
