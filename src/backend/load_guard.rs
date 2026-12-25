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
//! **Folder rule** ([`verdict`]), at one of three [`Depth`]s: [`Depth::Tree`] (a folder of code
//! of ours: the runtime folders, `tools`) is the folder, everything in it (links followed to
//! their targets) and every folder above it; [`Depth::Files`] (a system CUDA folder) the folder,
//! the entries directly in it and the folders above; [`Depth::Shallow`] (data or one file: the
//! training folder, a tool's working folder, a CUDA library) the entry itself and every folder
//! above it. A missing path is judged by the nearest folder
//! that exists above it: would what is made there be private ([`Verdict::Absent`] when so).
//! - Windows: every allow entry that may write the entry (or, in a tree, anything in it) names
//!   Administrators, SYSTEM, TrustedInstaller or this account, and so does each owner (unless
//!   OWNER RIGHTS limits it); above it, nobody else may delete, rename or re-permission
//!   ([`super::acl::admin_only_writers`]). A volume without permissions (FAT, exFAT) fails.
//! - Unix: the entry (and everything in a tree) is owned by root or this user and writable by
//!   neither group nor others; every folder above it is owned by root, this user or the user
//!   `sudo` ran for (`SUDO_UID`), and not writable by group or others unless sticky (`/tmp`).
//!
//! **Owner rule** ([`ownership`]): what root may *write* to is asked by owner alone, for commands
//! that change the data root ([`crate::cli::command_writes`]) and the orphan sweep
//! ([`crate::children::sweep_orphans_once`]).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

mod owner;
pub use owner::{Ownership, account_name_of, ownership, ownership_for, sudo_user};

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

// ---- folder verdict -----------------------------------------------------------------------

/// Links followed from a tree to targets outside it (or from a dangling link to where it
/// points), at most this deep.
const MAX_LINK_DEPTH: usize = 8;

/// Who may change `path` at `depth` (see the module docs, "Folder rule"). A missing path is
/// judged by the folder it would be made in.
pub fn verdict(path: &Path, depth: Depth) -> Verdict {
    let me = Me::current();
    verdict_at(path, depth, &me, &mut Vec::new(), 0)
}

/// [`verdict`] of a folder of code: the folder, everything in it and every folder above it.
pub fn folder_verdict(dir: &Path) -> Verdict {
    verdict(dir, Depth::Tree)
}

/// This process's account, for the rule.
#[derive(Debug, Clone)]
struct Me {
    /// Windows: this account's SID (empty when it cannot be read: then only Administrators,
    /// SYSTEM and TrustedInstaller are trusted).
    #[cfg(windows)]
    sid: String,
    /// Unix: the effective uid (root is always trusted).
    #[cfg(unix)]
    uid: u32,
    /// Unix: the user `sudo` ran this for ([`sudo_uid`]), trusted above the checked path.
    #[cfg(unix)]
    sudo: Option<u32>,
}

impl Me {
    fn current() -> Self {
        Self {
            #[cfg(windows)]
            sid: super::acl::current_user_sid().unwrap_or_default(),
            #[cfg(unix)]
            uid: euid(),
            #[cfg(unix)]
            sudo: sudo_uid(euid(), std::env::var("SUDO_UID").ok().as_deref()),
        }
    }
}

/// The user `sudo` ran a root process for (pure): `SUDO_UID` when this process is root and it
/// names another user. Only folders *above* the checked path may be theirs (a runtime in their
/// home folder): it stands for this person, as "this account" does on Windows.
#[cfg_attr(not(unix), allow(dead_code))]
fn sudo_uid(euid: u32, sudo_uid: Option<&str>) -> Option<u32> {
    if euid != 0 {
        return None;
    }
    sudo_uid
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&u| u != 0)
}

fn unreadable(path: &Path, error: impl std::fmt::Display) -> Verdict {
    Verdict::Unreadable {
        path: path.to_path_buf(),
        error: error.to_string(),
    }
}

fn verdict_at(
    path: &Path,
    depth: Depth,
    me: &Me,
    seen: &mut Vec<PathBuf>,
    links: usize,
) -> Verdict {
    let meta = match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return absent_verdict(path, me),
        Err(e) => return unreadable(path, e),
        Ok(m) => m,
    };
    let lexical = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let real = match std::fs::canonicalize(path) {
        Ok(r) => r,
        // A dangling link: the link and the folders above it, then where it points (a missing
        // target is judged by the folder it would be made in).
        Err(e) if meta.file_type().is_symlink() => {
            let Some(target) = link_target(&lexical) else {
                return unreadable(path, e);
            };
            if let Some(v) = above_and_link(&lexical, &lexical, me) {
                return v;
            }
            if links >= MAX_LINK_DEPTH {
                return unreadable(path, "links nested too deep");
            }
            return verdict_at(&target, depth, me, seen, links + 1);
        }
        Err(e) => return unreadable(path, e),
    };
    if seen.contains(&real) {
        return Verdict::AdminOnly;
    }
    seen.push(real.clone());
    if let Some(v) = above_and_link(&lexical, &real, me) {
        return v;
    }
    if let Some(v) = volume_finding(&real) {
        return v;
    }
    match depth {
        Depth::Tree => walk(&real, me, seen, links),
        Depth::Shallow => entry_finding(&real, me, false).unwrap_or(Verdict::AdminOnly),
        Depth::Files => files(&real, me, seen, links),
    }
}

/// The folders above the path as named (a link on the way can be re-pointed by whoever may
/// write its folder) and above the real path; then the named entry itself when it is a link.
fn above_and_link(lexical: &Path, real: &Path, me: &Me) -> Option<Verdict> {
    for start in [lexical, real] {
        for a in start.ancestors().skip(1) {
            if let Some(v) = ancestor_finding(a, me) {
                return Some(v);
            }
        }
    }
    if lexical != real || std::fs::symlink_metadata(lexical).is_ok_and(|m| m.is_symlink()) {
        return entry_finding(lexical, me, true);
    }
    None
}

/// Where the link at `link` points (made absolute against its folder), without following it.
fn link_target(link: &Path) -> Option<PathBuf> {
    let t = std::fs::read_link(link).ok()?;
    Some(match link.parent() {
        Some(parent) if t.is_relative() => parent.join(t),
        _ => t,
    })
}

/// A path that does not exist: judged by the nearest folder above it that does. What is made
/// there must be private too: that folder and those above it pass the rule for folders above,
/// and (Windows) no one else is given a right to write by an entry it passes on to new ones.
fn absent_verdict(path: &Path, me: &Me) -> Verdict {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut up = abs.parent();
    while let Some(p) = up {
        match std::fs::symlink_metadata(p) {
            Ok(_) => return made_in(p, me),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => up = p.parent(),
            Err(e) => return unreadable(p, e),
        }
    }
    Verdict::Absent
}

/// [`absent_verdict`] at the existing folder `p`.
fn made_in(p: &Path, me: &Me) -> Verdict {
    let lexical = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    let real = match std::fs::canonicalize(p) {
        Ok(r) => r,
        Err(e) => return unreadable(p, e),
    };
    for start in [&lexical, &real] {
        for a in start.ancestors() {
            if let Some(v) = ancestor_finding(a, me) {
                return v;
            }
        }
    }
    if let Some(v) = volume_finding(&real) {
        return v;
    }
    creation_finding(&real, me).unwrap_or(Verdict::Absent)
}

/// A volume that keeps no permissions (FAT, exFAT): anyone may change anything on it.
fn volume_finding(p: &Path) -> Option<Verdict> {
    match super::acl::keeps_acls(p) {
        Ok(true) => None,
        Ok(false) => Some(Verdict::Open {
            path: p.to_path_buf(),
            who: "any account (the volume keeps no permissions)".to_string(),
        }),
        Err(e) => Some(unreadable(p, format!("{e:#}"))),
    }
}

/// The folder at `root` (real path) and the entries directly in it ([`Depth::Files`]); a link
/// there is judged itself and where it leads (that entry and the folders above it).
fn files(root: &Path, me: &Me, seen: &mut Vec<PathBuf>, links: usize) -> Verdict {
    if let Some(v) = entry_finding(root, me, false) {
        return v;
    }
    let rd = match std::fs::read_dir(root) {
        Ok(rd) => rd,
        Err(e) => return unreadable(root, e),
    };
    for e in rd {
        let p = match e {
            Ok(e) => e.path(),
            Err(e) => return unreadable(root, e),
        };
        let link = match std::fs::symlink_metadata(&p) {
            Ok(m) => m.file_type().is_symlink(),
            Err(e) => return unreadable(&p, e),
        };
        if let Some(v) = entry_finding(&p, me, link) {
            return v;
        }
        if link {
            if links >= MAX_LINK_DEPTH {
                return unreadable(&p, "links nested too deep");
            }
            let target = std::fs::canonicalize(&p).ok().or_else(|| link_target(&p));
            let Some(target) = target else {
                return unreadable(&p, "a link whose target cannot be read");
            };
            // An entry of this folder is read above; one deeper inside it is not, so judge it.
            if target.parent() == Some(root) {
                continue;
            }
            match verdict_at(&target, Depth::Shallow, me, seen, links + 1) {
                Verdict::AdminOnly | Verdict::Absent => {}
                v => return v,
            }
        }
    }
    Verdict::AdminOnly
}

/// The folder at `root` (real path) and everything in it.
fn walk(root: &Path, me: &Me, seen: &mut Vec<PathBuf>, links: usize) -> Verdict {
    let mut stack = vec![root.to_path_buf()];
    while let Some(p) = stack.pop() {
        let meta = match std::fs::symlink_metadata(&p) {
            Ok(m) => m,
            Err(e) => return unreadable(&p, e),
        };
        let link = meta.file_type().is_symlink();
        if let Some(v) = entry_finding(&p, me, link) {
            return v;
        }
        if link {
            // Where it leads, unless inside this tree (read anyway); a dangling link by the
            // folder its target would be made in.
            let target = match std::fs::canonicalize(&p) {
                Ok(t) if t.starts_with(root) => continue,
                Ok(t) => t,
                Err(_) => match link_target(&p) {
                    Some(t) => t,
                    None => return unreadable(&p, "a link whose target cannot be read"),
                },
            };
            if links >= MAX_LINK_DEPTH {
                return unreadable(&p, "links nested too deep");
            }
            match verdict_at(&target, Depth::Tree, me, seen, links + 1) {
                Verdict::AdminOnly | Verdict::Absent => continue,
                v => return v,
            }
        }
        if meta.is_dir() {
            let rd = match std::fs::read_dir(&p) {
                Ok(rd) => rd,
                Err(e) => return unreadable(&p, e),
            };
            for e in rd {
                match e {
                    Ok(e) => stack.push(e.path()),
                    Err(e) => return unreadable(&p, e),
                }
            }
        }
    }
    Verdict::AdminOnly
}

/// Windows: who besides administrators and this account may change the entry at `p` (a folder
/// or file, or the link that names it).
#[cfg(windows)]
fn entry_finding(p: &Path, me: &Me, link: bool) -> Option<Verdict> {
    let read = if link {
        super::acl::read_link_dacl(p)
    } else {
        super::acl::read_dacl_on_acl_volume(p)
    };
    let dacl = match read {
        Ok(d) => d,
        Err(e) => return Some(unreadable(p, format!("{e:#}"))),
    };
    // A link's own inherit-only entries give no right to re-point it (N3).
    super::acl::admin_only_writers(&dacl, &me.sid, super::acl::WRITE_BITS, link).map(|who| {
        Verdict::Open {
            path: p.to_path_buf(),
            who,
        }
    })
}

/// Windows: who besides administrators and this account may delete, rename or re-permission
/// the folder `a` above the checked path. A folder above that is itself a link (junction or
/// symbolic link) is judged as an entry too ([`entry_finding`], write rights on the link): whoever
/// may write it can point it elsewhere. A drive root's own delete right is not counted
/// ([`is_drive_root`]).
#[cfg(windows)]
fn ancestor_finding(a: &Path, me: &Me) -> Option<Verdict> {
    if std::fs::symlink_metadata(a).is_ok_and(|m| m.file_type().is_symlink())
        && let Some(v) = entry_finding(a, me, true)
    {
        return Some(v);
    }
    let dacl = match super::acl::read_dacl(a) {
        Ok(d) => d,
        Err(e) => return Some(unreadable(a, format!("{e:#}"))),
    };
    let mask = if is_drive_root(a) {
        super::acl::ROOT_REPLACE_BITS
    } else {
        super::acl::REPLACE_BITS
    };
    super::acl::admin_only_writers(&dacl, &me.sid, mask, true).map(|who| Verdict::Open {
        path: a.to_path_buf(),
        who,
    })
}

/// Windows: `p` is a drive's root folder (`C:\`, `\\?\C:\`), which Windows never deletes or
/// renames ([`super::acl::ROOT_REPLACE_BITS`]). A share root, a folder a volume is mounted on
/// and a drive-relative `C:` are not.
#[cfg(windows)]
fn is_drive_root(p: &Path) -> bool {
    use std::path::{Component, Prefix};
    let mut parts = p.components();
    matches!(parts.next(), Some(Component::Prefix(x))
        if matches!(x.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_)))
        && matches!(parts.next(), Some(Component::RootDir))
        && parts.next().is_none()
}

/// Windows: who besides administrators and this account would get a right to write what is made
/// in folder `p` (its entries, inherit-only ones included, and its owner).
#[cfg(windows)]
fn creation_finding(p: &Path, me: &Me) -> Option<Verdict> {
    entry_finding(p, me, false)
}

/// Unix: the owner and mode rule ([`unix_entry_offender`]) for an entry.
#[cfg(unix)]
fn entry_finding(p: &Path, me: &Me, link: bool) -> Option<Verdict> {
    use std::os::unix::fs::MetadataExt;
    let m = match std::fs::symlink_metadata(p) {
        Ok(m) => m,
        Err(e) => return Some(unreadable(p, e)),
    };
    unix_entry_offender(m.uid(), m.mode(), link, me.uid).map(|who| Verdict::Open {
        path: p.to_path_buf(),
        who,
    })
}

/// Unix: the rule for a folder above the checked path ([`unix_ancestor_offender`]); when the
/// folder is named through a link, the link's own owner too ([`unix_link_offender`]).
#[cfg(unix)]
fn ancestor_finding(a: &Path, me: &Me) -> Option<Verdict> {
    use std::os::unix::fs::MetadataExt;
    let open = |who: String| {
        Some(Verdict::Open {
            path: a.to_path_buf(),
            who,
        })
    };
    match std::fs::symlink_metadata(a) {
        Ok(l) if l.file_type().is_symlink() => {
            if let Some(who) = unix_link_offender(l.uid(), me.uid, me.sudo) {
                return open(who);
            }
        }
        Ok(_) => {}
        Err(e) => return Some(unreadable(a, e)),
    }
    let m = match std::fs::metadata(a) {
        Ok(m) => m,
        Err(e) => return Some(unreadable(a, e)),
    };
    unix_ancestor_offender(m.uid(), m.mode(), me.uid, me.sudo).and_then(open)
}

/// Unix: the folder a missing path would be made in ([`unix_creation_offender`]).
#[cfg(unix)]
fn creation_finding(p: &Path, _me: &Me) -> Option<Verdict> {
    use std::os::unix::fs::MetadataExt;
    match std::fs::metadata(p) {
        Ok(m) => unix_creation_offender(m.mode()).map(|who| Verdict::Open {
            path: p.to_path_buf(),
            who,
        }),
        Err(e) => Some(unreadable(p, e)),
    }
}

#[cfg(not(any(windows, unix)))]
fn entry_finding(_p: &Path, _me: &Me, _link: bool) -> Option<Verdict> {
    None
}

#[cfg(not(any(windows, unix)))]
fn ancestor_finding(_a: &Path, _me: &Me) -> Option<Verdict> {
    None
}

#[cfg(not(any(windows, unix)))]
fn creation_finding(_p: &Path, _me: &Me) -> Option<Verdict> {
    None
}

/// Unix rule for an entry (pure): owned by root or `me`, and (unless a link, whose mode means
/// nothing) writable by neither group nor others. Who else may change it, else None.
#[cfg_attr(not(unix), allow(dead_code))]
fn unix_entry_offender(uid: u32, mode: u32, link: bool, me: u32) -> Option<String> {
    if uid != 0 && uid != me {
        return Some(format!("its owner (uid {uid})"));
    }
    if !link && mode & 0o022 != 0 {
        return Some(writable_by(mode));
    }
    None
}

/// Unix rule for a folder above (pure): owned by root, `me` or the user `sudo` ran for, and
/// writable by neither group nor others unless sticky (`/tmp`: nobody may rename another's entry
/// there).
#[cfg_attr(not(unix), allow(dead_code))]
fn unix_ancestor_offender(uid: u32, mode: u32, me: u32, sudo: Option<u32>) -> Option<String> {
    if let Some(who) = unix_link_offender(uid, me, sudo) {
        return Some(who);
    }
    if mode & 0o022 != 0 && mode & 0o1000 == 0 {
        return Some(writable_by(mode));
    }
    None
}

/// Unix rule for the folder a missing path would be made in (pure): writable by neither group nor
/// others, sticky or not. In a sticky `/tmp` another account cannot rename what this process
/// makes, but it can make the missing path first, its own and with its own contents.
#[cfg_attr(not(unix), allow(dead_code))]
fn unix_creation_offender(mode: u32) -> Option<String> {
    (mode & 0o022 != 0).then(|| writable_by(mode))
}

/// Unix rule for the owner of a folder above, or of a link naming one (pure): root, `me` or the
/// user `sudo` ran for.
#[cfg_attr(not(unix), allow(dead_code))]
fn unix_link_offender(uid: u32, me: u32, sudo: Option<u32>) -> Option<String> {
    if uid == 0 || uid == me || Some(uid) == sudo {
        None
    } else {
        Some(format!("its owner (uid {uid})"))
    }
}

/// "its group and others (mode 0777)" and the like.
#[cfg_attr(not(unix), allow(dead_code))]
fn writable_by(mode: u32) -> String {
    let who = match (mode & 0o020 != 0, mode & 0o002 != 0) {
        (true, true) => "its group and others",
        (true, false) => "its group",
        _ => "others",
    };
    format!("{who} (mode {:04o})", mode & 0o7777)
}

#[cfg(test)]
pub(crate) mod tests;
