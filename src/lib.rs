//! Blue Onyx Prism (formerly Blue Onyx OpenVINO): a Blue Iris / CodeProject.AI compatible
//! object detection service on native OpenVINO, with ONNX Runtime as a second runtime.
//!
//! Module map (how the parts fit and their rules: docs/ARCHITECTURE.md):
//! - [`accounts`]  the web UI's accounts: `auth/users.json`, password policy, Argon2id, lockout, setup code
//! - [`admin_token`] the token remote administration needs: its file, creation and rotation
//! - [`api`]       wire structs for the CodeProject.AI compatible JSON API
//! - [`clock`]     the configured time zone (`timezone`): log stamps, file names, times shown to people
//! - [`config`]    JSON config next to the executable, merged with CLI flags
//! - [`config_form`] applying the web UI's forms (config page, models, devices, thresholds) to a `Config`
//! - [`config_store`] the live config with a revision and change log (every writer goes through it)
//! - [`config_file`] the cross-process config file lock and the commands' load-edit-save (`edit_file`)
//! - [`config_merge`] field-level config view: change summaries, pending restart, 3-way form merge
//! - [`backend`]   runtimes (OpenVINO, ONNX Runtime), device specs, load plans, inference backends
//! - [`model`]     model families (yolo26, yolo5, yolo8, detr, rfdetr, rtdetr): pre/post-processing
//! - [`image`]     image decode / encode and annotation (boxes + labels)
//! - [`prep`]      process-wide decode + preprocess pool shared by the workers
//! - [`image_stats`] cheap per-frame luma / colour statistics and the day / night / IR scene
//! - [`static_memory`] static-box memory: suppress boxes that repeat at the same place
//! - [`collect`]   dataset collector: frames + sidecar JSON for review and training
//! - [`verify`]    verifier cascade: candidate crops and the keep / reject rule (pure)
//! - [`geom`]      box geometry (`[x0, y0, x1, y1]`): area, IoU, inside share, proper box, box order
//! - [`profile`]   hardware profile (low/mid/high): defaults of the concurrency settings
//! - [`registry`]  loads all configured models and owns their worker threads
//! - [`worker`]    per-model inference thread
//! - [`startup`]   model readiness state shared with the HTTP layer
//! - [`supervisor`] automatic recovery of models that failed while serving
//! - [`server`]    axum HTTP server
//! - [`runner`]    server run loop (generations, restart) shared by the CLI and the service
//! - [`cli`]       command line, config resolution and logging setup
//! - [`main_thread`] a binary's `main` body on a thread with a larger stack
//! - [`sdnotify`]  systemd `Type=notify` / watchdog datagrams (no-op elsewhere)
//! - [`service_ctl`] start / stop / restart / query the installed service (SCM, launchd, systemd)
//! - [`tray`]      the tray / menu bar app's logic (Windows, macOS)
//! - [`metrics`]   request/latency counters and Prometheus rendering
//! - [`local_url`] where this machine reaches its own service, from the config's `bind_address`
//! - [`logbuf`]    in-memory ring of recent log events for the web UI's Logs page
//! - [`logthrottle`] the one rate limiter for log lines a lasting fault would repeat
//! - [`panic`]     the panic hook every binary installs: panics go to the log
//! - [`diagnostics`] the support bundle (`diagnostics` command, `GET /v1/diagnostics`)
//! - [`port_holder`] which process listens on a port (for a bind failure's message)
//! - [`private_dir`] `<data root>/auth/`: the folder only the service and administrators may read
//!   (Windows ACLs in `private_dir::acl`)
//! - [`secret`]    random secrets from the OS (tokens, the setup code)
//! - [`tls`]       the HTTPS listener's certificate: generated and kept, or the config's own files
//! - [`resources`] downloadable runtimes/models: pinned catalog and the needs resolver
//! - [`download`]  `download-models` / `list-models`: the catalog's model files
//! - [`setup_openvino`] / [`setup_onnxruntime`] install the pinned runtimes (`setup-*` commands)
//! - [`update`]    release update check against the project's GitHub releases
//! - [`benchmark`] per-model device benchmark (CLI, `/v1/benchmark`), results and recommendations
//! - [`training`]  in-app model training: capability, recipes, dataset assembly, the run queue
//! - [`storage`]   disk use and the cleanup of rebuildable files (caches, staging, crashed job folders)
//! - [`retention`] retention of the saved-image folder and the low-free-space warning
//! - [`system_info`] best-effort host information for logs and the status page
//! - [`parallel`]  work-stealing maps on scoped threads (import analysis, dataset walks)
//! - [`fsx`]       atomic writes, file-lock waits and safe on-disk names shared by every writer
//! - `idle_cache`  a process-wide cache whose entries go once nobody read them for a while
//! - [`json_aside`] setting a damaged JSON store aside (training's records, the benchmark's files)
//! - [`text`]      byte caps on UTF-8 text on a char boundary (client-chosen names, log messages)
//! - `test_dirs`   (tests only) scratch folders removed on drop
//! - [`children`]  registry of child processes the service started; the post-crash orphan sweep
//! - [`command`]   the bounded runner for short helper programs (output drained and capped, stopped at the deadline)
//! - [`sync`]      poison-recovering `Mutex` / `RwLock` helpers (`lock_recover`, `read_recover`, `write_recover`)
//!   and [`sync::nap`], a sleep that a `CancellationToken` cuts short without polling

//! # Lint policy
//!
//! Non-test code warns on every panicking or truncating construct so that a new `unwrap`, index
//! or `as` cast must be justified at the site with `#[allow(..., reason = "...")]`; CI runs
//! clippy with `-D warnings`, so a warning is a failure. Tests (`cfg(test)`) are exempt.
//! `unsafe` is only permitted in [`backend`] (FFI into OpenVINO, ONNX Runtime, DXGI, CUDA and
//! `libloading`), every block with a `// SAFETY:` comment.
#![cfg_attr(
    not(test),
    warn(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::large_futures,
        clippy::unused_async,
        clippy::dbg_macro,
        clippy::undocumented_unsafe_blocks,
        missing_debug_implementations
    )
)]
#![warn(unsafe_op_in_unsafe_fn)]
#![deny(unsafe_code)]

pub mod accounts;
pub mod admin_token;
pub mod api;
#[allow(
    unsafe_code,
    reason = "FFI into OpenVINO, ONNX Runtime, DXGI, CUDA and libloading"
)]
pub mod backend;
pub mod benchmark;
pub mod children;
pub mod cli;
pub mod clock;
pub mod collect;
pub mod command;
pub mod config;
pub mod config_file;
pub mod config_form;
pub mod config_merge;
pub mod config_store;
pub mod diagnostics;
pub mod download;
pub mod fsx;
pub mod geom;
pub(crate) mod idle_cache;
pub mod image;
pub mod image_stats;
pub mod json_aside;
pub mod local_url;
pub mod logbuf;
pub mod logthrottle;
pub mod main_thread;
pub mod metrics;
pub mod model;
pub mod panic;
pub mod parallel;
pub mod port_holder;
pub mod prep;
pub mod private_dir;
pub mod profile;
pub mod registry;
pub mod resources;
pub mod retention;
pub mod runner;
pub mod sdnotify;
pub mod secret;
pub mod server;
pub mod service_ctl;
pub mod setup_onnxruntime;
pub mod setup_openvino;
pub mod startup;
pub mod static_memory;
pub mod storage;
pub mod supervisor;
pub mod sync;
pub mod system_info;
#[cfg(test)]
pub(crate) mod test_dirs;
pub mod text;
pub mod tls;
pub mod training;
pub mod tray;
pub mod update;
pub mod verify;
pub mod worker;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Git commit the binary was built from, set by the release workflow through the
/// `BLUE_ONYX_PRISM_GIT_SHA` environment variable at build time (no build script by
/// convention); `"unknown"` for a local build.
pub const GIT_SHA: &str = match option_env!("BLUE_ONYX_PRISM_GIT_SHA") {
    Some(s) => s,
    None => "unknown",
};
/// Build date (`YYYY-MM-DD`, UTC) from `BLUE_ONYX_PRISM_BUILD_DATE`; `"unknown"` locally.
pub const BUILD_DATE: &str = match option_env!("BLUE_ONYX_PRISM_BUILD_DATE") {
    Some(s) => s,
    None => "unknown",
};

/// `<version> (<git sha>, <build date>)` for `--version`, the UI footer and the start-up log.
pub fn long_version() -> String {
    format!("{VERSION} ({GIT_SHA}, {BUILD_DATE})")
}
pub const MODULE_ID: &str = "ObjectDetectionPrism";
pub const MODULE_NAME: &str = "Object Detection (Prism)";
pub const PROCESSED_BY: &str = "BlueOnyxPrism";
/// The plain HTTP port (CodeProject.AI's): Blue Iris and the open routes.
pub const DEFAULT_PORT: u16 = 32168;
/// The HTTPS port (`https_port`): the web UI ([`tls`], `server::serve_on`).
pub const DEFAULT_HTTPS_PORT: u16 = 32169;

/// Directory containing the running executable (falls back to cwd).
pub fn exe_dir() -> std::path::PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
}

/// Resolve a possibly relative path against the executable directory.
pub fn resolve_path(p: &std::path::Path) -> std::path::PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        exe_dir().join(p)
    }
}
