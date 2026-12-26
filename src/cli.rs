//! Command line, config resolution and logging setup.

use crate::config::{Config, LogFormat, LogLevel, ModelConfig};
use crate::model::ModelFamilyKind;
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
mod root_run;
pub mod shown;
pub use root_run::{
    Place, RootRun, Writes, check as check_root_run, check_folder as check_root_folder,
};

use tracing_subscriber::{
    EnvFilter, Layer, Registry,
    layer::{Layered, SubscriberExt},
    reload,
    util::SubscriberInitExt,
};

/// `--family` parser: the lowercase family names (each with its help line) parsed through
/// `ModelFamilyKind`'s `FromStr`, so the model layer needs no clap derive.
pub(crate) fn family_parser() -> impl clap::builder::TypedValueParser<Value = ModelFamilyKind> {
    use clap::builder::{PossibleValue, PossibleValuesParser, TypedValueParser};
    PossibleValuesParser::new(
        ModelFamilyKind::ALL.map(|k| PossibleValue::new(k.name()).help(k.description())),
    )
    .try_map(|s| s.parse::<ModelFamilyKind>().map_err(|e| e.to_string()))
}

#[derive(Debug, Clone, Subcommand)]
pub enum Command {
    /// Download the OpenVINO runtime libraries next to the executable.
    SetupOpenvino {
        /// Destination directory (default: <exe_dir>/openvino).
        #[arg(long)]
        dest: Option<PathBuf>,
        /// OpenVINO version to download (default: the pinned version).
        #[arg(long)]
        version: Option<String>,
        /// Use an already downloaded archive instead of downloading.
        #[arg(long)]
        archive: Option<PathBuf>,
    },
    /// Download the ONNX Runtime libraries next to the executable (for the `ort:*` devices).
    SetupOnnxruntime {
        /// Which package to install; auto picks from the detected hardware.
        #[arg(long, value_enum, default_value = "auto")]
        flavor: crate::setup_onnxruntime::FlavorChoice,
        /// Destination directory (default: <exe_dir>/onnxruntime).
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Download models from Hugging Face.
    DownloadModels {
        /// Download every model in the catalog.
        #[arg(long)]
        all: bool,
        /// Model name (repeatable). See `list-models`.
        #[arg(long)]
        name: Vec<String>,
        /// Destination directory (default: the configured models dir).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Append the downloaded models to the config file's `models` list.
        #[arg(long)]
        add_to_config: bool,
    },
    /// Add a custom model file (or the directory holding it) to the config's models list.
    AddModel {
        /// A `.onnx` / `.xml` file, or the directory holding one.
        #[arg(long)]
        path: PathBuf,
        /// Name in `/v1/vision/custom/{name}` (default: the file name without extension).
        #[arg(long)]
        name: Option<String>,
        /// Model family (`auto` does not know a fine-tuned RF-DETR from elsewhere: `rfdetr`).
        #[arg(long, value_parser = family_parser(), default_value = "auto")]
        family: crate::model::ModelFamilyKind,
        /// YAML with the class names (default: `<model>.yaml` beside it, then COCO-80).
        #[arg(long)]
        classes: Option<PathBuf>,
    },
    /// List downloadable models and whether they are present locally.
    ListModels {
        /// Models directory to look in (default: the configured models dir).
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Download what the config needs (default), named resources, or everything for this
    /// platform: runtimes, ONNX Runtime flavors, NVIDIA libraries and models (for Docker builds
    /// and offline preparation).
    Fetch {
        /// Everything the config needs on this machine (the default without other flags).
        #[arg(long)]
        for_config: bool,
        /// Resource id (repeatable), e.g. `openvino-runtime`, `onnxruntime-cuda`,
        /// `nvidia-cuda-libs`, `model:IPcam-general`. See `list-resources`. Exportable models
        /// (`model:yolov8n`, `model:yolo26s`, `model:rfdetr-large`, `model:deimv2-n`, ...) are
        /// exported on this machine (sets up a pinned uv + Python toolchain in `<data root>/tools`
        /// the first time, which needs --allow-large).
        #[arg(long)]
        resource: Vec<String>,
        /// Every resource available for this platform (large ones need --allow-large).
        #[arg(long)]
        all_for_platform: bool,
        /// Allow downloads over 500 MB (also config `allow_large_downloads`).
        #[arg(long)]
        allow_large: bool,
    },
    /// Show the downloadable resources for this platform: installed, needed by the config, or
    /// available, with sizes.
    ListResources {
        /// Instead, check that every pinned URL of every platform answers with its catalogued
        /// size (no full download; used by the weekly CI job). Exits non-zero on failure.
        #[arg(long)]
        check_urls: bool,
    },
    /// Benchmark models with the production pipeline (same flags as `blue-onyx-prism-benchmark`).
    /// `--all-devices` times every runnable device per model, checks detections against the CPU,
    /// recommends the fastest agreeing device and saves `benchmark.json` (web UI Benchmark page);
    /// `--apply` also writes the recommended per-model `device` into the config file.
    Benchmark(Box<crate::benchmark::cli::BenchArgs>),
    /// Train a custom model on reviewed frames (needs an NVIDIA GPU or Apple silicon; see
    /// docs/training/train.md): `train capability`, `train estimate`, `train prepare`, `train run
    /// --model yolo26n --dataset <review export>`, `train list`, `train remove-env`.
    Train(Box<crate::training::cli::TrainArgs>),
    /// Show detected GPUs, every device option (runnable or why not) and what `auto` picks.
    ListDevices {
        /// Also show the load plan for this model file (repeatable; default: the enabled models
        /// in the config file).
        #[arg(long)]
        model: Vec<PathBuf>,
    },
    /// Start, stop, restart or query the installed background service (Windows service,
    /// launchd daemon or systemd unit).
    Service {
        #[command(subcommand)]
        action: ServiceCommand,
    },
    /// Sign in to Hugging Face for gated downloads (SAM 3): asks for a token without echoing it
    /// (or reads it from stdin when piped), checks it, saves it under `<data root>/tools/hf` and
    /// says whether the account has SAM 3 access. A read-only token is enough. `--config` goes
    /// before the subcommand; run it as the service's account.
    HfLogin,
    /// Delete the token saved by `hf-login`. `HF_TOKEN` and the `hf` CLI's own login stay.
    HfLogout,
    /// Print the API token scripts send as `Authorization: Bearer` to the HTTPS port (made if
    /// there is none), or with `--metrics` the metrics token, which opens `GET /prometheus` only
    /// (for a Prometheus scraper). Run it as the service's account, with the service's config.
    /// Stdout holds the token and nothing else.
    AdminToken {
        /// Replace the token. A running service uses the new one at once (scripts need the new
        /// one; browsers signed in with an account are not affected).
        #[arg(long)]
        rotate: bool,
        /// The metrics token instead of the API token: accepted on `/prometheus` only, and made
        /// by the first `admin-token --metrics` (never at start).
        #[arg(long)]
        metrics: bool,
        /// The service's config file, which says where the token lives (default:
        /// <exe_dir>/blue_onyx_prism_config.json; `--config` before the subcommand works too).
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Manage the web UI's accounts (all are administrators): add, remove, list, reset a
    /// password, unlock after too many wrong passwords. Run it on the server as the service's
    /// account, with the service's config. Passwords are asked without echo (twice), or read as
    /// one line from stdin when it is not a terminal; never from the command line.
    User {
        #[command(subcommand)]
        action: UserCommand,
        /// The service's config file (default: <exe_dir>/blue_onyx_prism_config.json;
        /// `--config` before the subcommand works too).
        #[arg(long, global = true)]
        config: Option<PathBuf>,
    },
    /// Print the one-time setup code that creates the first account in the web UI (made when
    /// there is none), with the HTTPS addresses and the certificate's fingerprint. Refused once
    /// an account exists. Run it as the service's account, with the service's config.
    SetupCode {
        /// The service's config file (default: <exe_dir>/blue_onyx_prism_config.json;
        /// `--config` before the subcommand works too).
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Print the SHA-256 fingerprint of the HTTPS certificate (to compare with what the browser
    /// shows before accepting it) and the HTTPS addresses of the web UI. Makes the generated
    /// certificate when there is none yet; reads `tls_cert_path` when that is set. Run it as the
    /// service's account, with the service's config.
    TlsFingerprint {
        /// The service's config file (default: <exe_dir>/blue_onyx_prism_config.json;
        /// `--config` before the subcommand works too).
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Replace the generated HTTPS certificate with a new one (a running service switches to
    /// it by itself; browsers ask once more). Refused when `tls_cert_path` / `tls_key_path` name
    /// files of your own. Run it as the service's account, with the service's config.
    TlsRegenerate {
        /// The service's config file (default: <exe_dir>/blue_onyx_prism_config.json;
        /// `--config` before the subcommand works too).
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Write a diagnostics zip for a bug report: version, OS, devices, resources, the config,
    /// the newest 5 MB of logs, metrics and a benchmark summary (devices and metrics from the
    /// service running on this machine, when it answers). Never frames, labels, datasets or
    /// tokens; camera names and paths stay. `--config` (before the subcommand) names the
    /// service's config.
    Diagnostics {
        /// Folder for the zip (default: the current directory).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Write the `index.jsonl` lines a copy of a dataset folder left out, from the sidecars of the
    /// frames (a frame with its image and sidecar and no line). Only lines are added; nothing is
    /// changed or removed. Safe while the service runs (the index lock is shared); its Review
    /// tab shows the frames after a Rescan folder. On Linux and macOS run it as the service's
    /// account, not as root.
    RepairIndex {
        /// The dataset folder (default: the Review tab's folder from the config).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Count what would be written; write nothing.
        #[arg(long)]
        dry_run: bool,
    },
}

/// `blue-onyx-prism user ...`.
#[derive(Debug, Clone, PartialEq, Eq, Subcommand)]
pub enum UserCommand {
    /// Add an account (asks for its password). The first account may be made this way too.
    Add {
        /// 1 to 32 characters of a-z, 0-9, '.', '_', '-' (upper case is lowered).
        name: String,
    },
    /// Remove an account; never the last one.
    Remove {
        /// The account name.
        name: String,
    },
    /// List the accounts: name, created, password changed, failed attempts in a row.
    List,
    /// Set a new password (asks for it); ends the account's sessions and clears its wait. The way
    /// back in when a password is forgotten.
    ResetPassword {
        /// The account name.
        name: String,
    },
    /// Clear an account's failed attempts, so it no longer waits after wrong passwords.
    Unlock {
        /// The account name.
        name: String,
    },
}

/// `blue-onyx-prism service ...`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Subcommand)]
pub enum ServiceCommand {
    /// Start the installed background service (needs administrator rights / sudo).
    Start,
    /// Stop the installed background service until the next start or reboot (needs
    /// administrator rights / sudo).
    Stop,
    /// Restart the installed background service (needs administrator rights / sudo).
    Restart,
    /// Show the service state; exits 0 when running, 3 when stopped or not installed.
    Status,
}

/// What a command line run may load or start (S1d, [`crate::backend::load_guard`]): its name
/// for messages (`blue-onyx-prism list-devices`) and its class. Exhaustive on purpose, with no
/// wildcard arm, so a new command (or `train` subcommand) has to choose. `None` is the console
/// server (the service exe installs no class).
///
/// - Runtimes (OpenVINO, ONNX Runtime, CUDA from the data root): the console server,
///   `list-devices`, `benchmark` (not `--list-datasets`), `train run` / `retry-export` unless
///   `--no-register` / `--no-benchmark` (the benchmark hook), `train refine` (its fold models
///   predict in this process), `train autolabel --with-model`.
/// - Tools (`uv` and Python from `<data root>/tools`): the console server, `fetch` naming a
///   model export ([`crate::resources::commands::runs_exporter`]), the `train` jobs (run,
///   retry-export, import, autolabel, overlaps, refine).
/// - Neither: everything else. System libraries the OS loader finds (the NVIDIA driver, NVML,
///   DXGI: `diagnostics`, `list-resources`, `setup-onnxruntime`, `train capability`) pass.
///
/// Dry runs keep their command's class (a preview may still read what a run would).
pub fn command_class(cmd: Option<&Command>) -> (String, crate::backend::load_guard::Class) {
    use crate::backend::load_guard::Class;
    use crate::training::cli::TrainCommand as T;
    let Some(cmd) = cmd else {
        return (
            "blue-onyx-prism (the server)".to_string(),
            Class::LoadsRuntimeAndRunsTools,
        );
    };
    let (name, class) = match cmd {
        Command::SetupOpenvino { .. } => ("setup-openvino", Class::NoRuntime),
        Command::SetupOnnxruntime { .. } => ("setup-onnxruntime", Class::NoRuntime),
        Command::DownloadModels { .. } => ("download-models", Class::NoRuntime),
        Command::AddModel { .. } => ("add-model", Class::NoRuntime),
        Command::ListModels { .. } => ("list-models", Class::NoRuntime),
        Command::Fetch {
            for_config,
            resource,
            all_for_platform,
            allow_large,
        } => {
            let req = crate::resources::commands::FetchRequest {
                for_config: *for_config,
                resources: resource.clone(),
                all_for_platform: *all_for_platform,
                allow_large: *allow_large,
            };
            let exports = crate::resources::commands::requested_exports(
                &req,
                std::env::consts::OS,
                std::env::consts::ARCH,
            );
            let runs = exports
                .iter()
                .any(|r| crate::resources::commands::runs_exporter(r));
            ("fetch", Class::of(false, runs))
        }
        Command::ListResources { .. } => ("list-resources", Class::NoRuntime),
        Command::Benchmark(a) => ("benchmark", Class::of(!a.list_datasets, false)),
        Command::Train(args) => match &args.command {
            T::Capability { .. } => ("train capability", Class::NoRuntime),
            T::Estimate { .. } => ("train estimate", Class::NoRuntime),
            T::Prepare { .. } => ("train prepare", Class::NoRuntime),
            T::Classes(_) => ("train classes", Class::NoRuntime),
            T::List => ("train list", Class::NoRuntime),
            T::RemoveEnv => ("train remove-env", Class::NoRuntime),
            T::Run(a) => (
                "train run",
                Class::of(!a.no_register && !a.no_benchmark, true),
            ),
            T::RetryExport {
                no_register,
                no_benchmark,
                ..
            } => (
                "train retry-export",
                Class::of(!no_register && !no_benchmark, true),
            ),
            T::Import(_) => ("train import", Class::RunsTools),
            T::Autolabel(a) => ("train autolabel", Class::of(a.with_model.is_some(), true)),
            T::Overlaps(_) => ("train overlaps", Class::RunsTools),
            // The fold models (and a quick check's model) predict in this process.
            T::Refine(_) => ("train refine", Class::LoadsRuntimeAndRunsTools),
        },
        Command::ListDevices { .. } => ("list-devices", Class::LoadsRuntime),
        Command::Service { .. } => ("service", Class::NoRuntime),
        Command::HfLogin => ("hf-login", Class::NoRuntime),
        Command::HfLogout => ("hf-logout", Class::NoRuntime),
        Command::AdminToken { .. } => ("admin-token", Class::NoRuntime),
        Command::User { .. } => ("user", Class::NoRuntime),
        Command::SetupCode { .. } => ("setup-code", Class::NoRuntime),
        Command::TlsFingerprint { .. } => ("tls-fingerprint", Class::NoRuntime),
        Command::TlsRegenerate { .. } => ("tls-regenerate", Class::NoRuntime),
        Command::Diagnostics { .. } => ("diagnostics", Class::NoRuntime),
        Command::RepairIndex { .. } => ("repair-index", Class::NoRuntime),
    };
    (format!("blue-onyx-prism {name}"), class)
}

/// What a command changes, for the check of a run as root ([`check_root_run`]): which folders it
/// writes to besides the config and the data root. Exhaustive on purpose, with no wildcard arm, like
/// [`command_class`]. A command that only takes a lock file or sweeps orphans changes the data root
/// too; so do `user list`, `tls-fingerprint` and a plain `admin-token`, which make `auth` and what
/// is missing in it.
pub fn command_writes(cmd: Option<&Command>) -> Writes {
    use crate::training::cli::TrainCommand as T;
    let Some(cmd) = cmd else {
        return Writes::Exempt;
    };
    let named = |p: &Option<PathBuf>, default: Place| p.clone().map_or(default, Place::Named);
    match cmd {
        Command::Service { .. } => Writes::Exempt,
        Command::ListModels { .. }
        | Command::ListResources { .. }
        | Command::ListDevices { .. } => Writes::Nothing,
        Command::SetupOpenvino { dest, .. } => {
            Writes::Data(vec![Place::Downloads, named(dest, Place::Openvino)])
        }
        Command::SetupOnnxruntime { dir, .. } => {
            Writes::Data(vec![Place::Downloads, named(dir, Place::Onnxruntime)])
        }
        Command::DownloadModels { dir, .. } => {
            Writes::Data(vec![Place::Downloads, named(dir, Place::Models)])
        }
        Command::AddModel { .. } => Writes::Data(Vec::new()),
        Command::Fetch { .. } => Writes::Data(vec![
            Place::Downloads,
            Place::Openvino,
            Place::Onnxruntime,
            Place::Tools,
            Place::BenchImages,
            Place::Models,
            Place::ModelEntries,
        ]),
        Command::Benchmark(args) => benchmark_writes(args),
        Command::Train(args) => match &args.command {
            T::Capability { .. } | T::Estimate { .. } | T::Classes(_) | T::List => Writes::Nothing,
            T::Prepare { dry_run: true, .. } => Writes::Nothing,
            T::Prepare { out, .. } => {
                let mut places = vec![Place::Downloads, Place::BenchImages];
                places.extend(out.clone().map(|p| Place::Named(from_cwd(&p))));
                Writes::Data(places)
            }
            T::Run(a) => Writes::Data(vec![
                Place::Downloads,
                Place::BenchImages,
                Place::Tools,
                Place::Training,
                named(&a.install_dir, Place::Models),
            ]),
            // The record's own install folder is asked once it is read ([`check_root_folder`]).
            T::RetryExport { .. } => Writes::Data(vec![
                Place::Downloads,
                Place::BenchImages,
                Place::Tools,
                Place::Training,
                Place::Models,
            ]),
            T::Import(a) => Writes::Data(vec![
                Place::Downloads,
                Place::Models,
                Place::Tools,
                Place::Training,
                named(&a.out_dir, Place::Dataset),
            ]),
            T::Autolabel(_) | T::Overlaps(_) | T::Refine(_) => Writes::Data(vec![
                Place::Downloads,
                Place::Models,
                Place::Tools,
                Place::Training,
                Place::Review,
            ]),
            T::RemoveEnv => Writes::Data(vec![Place::Tools]),
        },
        Command::HfLogin | Command::HfLogout => Writes::Data(vec![Place::Login]),
        Command::AdminToken { .. }
        | Command::User { .. }
        | Command::SetupCode { .. }
        | Command::TlsFingerprint { .. }
        | Command::TlsRegenerate { .. } => Writes::Data(vec![Place::Auth]),
        Command::Diagnostics { out } => {
            Writes::Diagnostics(from_cwd(out.as_deref().unwrap_or(Path::new("."))))
        }
        Command::RepairIndex { dry_run: true, .. } => Writes::Nothing,
        Command::RepairIndex { dir, .. } => Writes::Data(vec![named(dir, Place::Review)]),
    }
}

/// [`command_writes`] of the benchmark, also as its own program (`blue-onyx-prism-benchmark`).
pub fn benchmark_writes(args: &crate::benchmark::cli::BenchArgs) -> Writes {
    if args.list_datasets {
        return Writes::Nothing;
    }
    let mut places = vec![Place::Downloads, Place::BenchImages];
    places.extend(args.report.as_deref().map(|p| Place::Named(from_cwd(p))));
    Writes::Data(places)
}

/// `p` against the current folder, for paths [`Cli::absolutized`] leaves as typed.
fn from_cwd(p: &Path) -> PathBuf {
    std::env::current_dir().map_or_else(|_| p.to_path_buf(), |cwd| absolutize(p, &cwd))
}

/// The config file named on the command line: the command's own `--config` (the commands acting on
/// a service, `benchmark`), else the global one. None: the default path.
pub fn config_arg(cli: &Cli) -> Option<PathBuf> {
    let own = match &cli.command {
        Some(
            Command::AdminToken { config, .. }
            | Command::User { config, .. }
            | Command::SetupCode { config }
            | Command::TlsFingerprint { config }
            | Command::TlsRegenerate { config },
        ) => config.clone(),
        Some(Command::Benchmark(a)) => a.config.clone(),
        _ => None,
    };
    own.or_else(|| cli.config.clone())
}

/// The config an elevated run's preflight ([`guard_preflight`]) reads: the file the command reads
/// (`benchmark --config`, else the global one), with the console server's `--openvino-dir` and
/// `--onnxruntime-dir` on top, as its run merges them ([`resolve_config`]; nothing is written),
/// and `--openvino-dir` for `list-devices`, its only runtime flag. So the preflight checks the
/// folders the run loads from, never the config file's or the exe dir's instead.
pub fn preflight_config(cli: &Cli) -> Result<Config> {
    let file = match &cli.command {
        Some(Command::Benchmark(a)) => a.config.clone().or_else(|| cli.config.clone()),
        _ => cli.config.clone(),
    }
    .unwrap_or_else(Config::default_config_path);
    let mut config = Config::load_or_default(&file)?;
    match &cli.command {
        None => merge_runtime_dirs(&mut config, cli),
        Some(Command::ListDevices { .. }) => {
            if let Some(v) = &cli.openvino_dir {
                config.openvino_dir = Some(v.clone());
            }
        }
        Some(_) => {}
    }
    Ok(config)
}

/// Before an elevated command of `class` starts (S1d): the folders it would load runtimes from
/// (the config's `openvino_dir` / `onnxruntime_dir`, else the defaults; [`preflight_config`]) or
/// run tools in (`<data root>/tools`, and for a `train` job (`training`) the training folder its
/// trainer works in, checked itself and above) must be changeable by administrators and this
/// account only ([`crate::backend::load_guard::preflight`]). The error is the refusal text. The
/// choke points check again where they load.
pub fn guard_preflight(
    config: &Config,
    class: crate::backend::load_guard::Class,
    training: bool,
) -> Result<(), String> {
    use crate::backend::load_guard::{self as guard, Depth, Folder, Use};
    let mut folders = Vec::new();
    if class.allows(Use::Runtime) {
        let ov = config.openvino_dir_effective();
        folders.extend(guard::runtime_folders(ov.as_deref(), &config.ort_options()));
    }
    if class.allows(Use::Tools) {
        let tools = config.data_root().join(crate::resources::export::TOOLS_DIR);
        folders.push(Folder::new(
            Use::Tools,
            "uv and the Python environments",
            tools,
            Depth::Tree,
        ));
        if training {
            folders.push(Folder::new(
                Use::Tools,
                "the trainer (it works in the training folder)",
                crate::training::training_dir(config),
                Depth::Shallow,
            ));
        }
    }
    guard::preflight(&folders)
}

/// [`crate::long_version`] as a `&'static str` for clap's `version` (every binary's
/// `--version`): version, git sha and build date.
pub fn long_version_str() -> &'static str {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(crate::long_version).as_str()
}

#[derive(Debug, Clone, Default, Parser)]
#[command(
    name = "blue-onyx-prism",
    version = long_version_str(),
    about = "Blue Iris compatible object detection service on native OpenVINO"
)]
pub struct Cli {
    /// Path to the JSON config file (default: <exe_dir>/blue_onyx_prism_config.json).
    #[arg(long)]
    pub config: Option<PathBuf>,
    /// HTTP listen port.
    #[arg(long)]
    pub port: Option<u16>,
    /// Address to listen on (config `bind_address`, default 0.0.0.0; 127.0.0.1 = this machine
    /// only).
    #[arg(long)]
    pub bind_address: Option<std::net::IpAddr>,
    /// Retired, accepted and ignored (with a warning): every browser, also on other machines of
    /// the local network, signs in with an account at the HTTPS port.
    #[arg(long, hide = true)]
    pub allow_remote_admin: bool,
    /// Model file (.xml OpenVINO IR or .onnx). Replaces the configured model list unless
    /// already present in it.
    #[arg(long)]
    pub model: Option<PathBuf>,
    /// Model family for --model.
    #[arg(long, value_parser = family_parser())]
    pub family: Option<ModelFamilyKind>,
    /// Class names YAML for --model.
    #[arg(long)]
    pub classes: Option<PathBuf>,
    /// Name of the model that serves `/v1/vision/detection`.
    #[arg(long)]
    pub default_model: Option<String>,
    /// Inference device spec. Syntax: see `list-devices` for what can run here.
    #[arg(long, value_parser = parse_device_arg, long_help = device_help())]
    pub device: Option<String>,
    /// Device index added to a GPU device spec that has none (GPU -> GPU.N, ort:cuda -> ort:cuda:N).
    #[arg(long)]
    pub gpu_index: Option<u32>,
    /// Force CPU inference, for this run only (not written to the config; see `force_cpu`).
    #[arg(long)]
    pub force_cpu: bool,
    /// Default minimum confidence, 0-1 (config `confidence_threshold`); a request's
    /// `min_confidence` above 0 overrides it.
    #[arg(long)]
    pub confidence_threshold: Option<f32>,
    /// Only report these labels, comma separated.
    #[arg(long, value_delimiter = ',', num_args = 1..)]
    pub object_filter: Option<Vec<String>>,
    #[arg(long, value_enum)]
    pub log_level: Option<LogLevel>,
    /// Directory for the daily rolling log files (config `log_path`).
    #[arg(long)]
    pub log_path: Option<PathBuf>,
    /// Save annotated detections in this folder (config `save_image_path`).
    #[arg(long)]
    pub save_image_path: Option<PathBuf>,
    /// Also save the unannotated image, for this run only (not written to the config; see
    /// `save_ref_image`).
    #[arg(long)]
    pub save_ref_image: bool,
    /// Longest time a request may wait in the queue plus processing, in seconds (config
    /// `request_timeout_secs`).
    #[arg(long)]
    pub request_timeout_secs: Option<u64>,
    /// Per-model queue length; 0 = automatic from the timeout and the measured inference time
    /// (config `worker_queue_size`).
    #[arg(long)]
    pub worker_queue_size: Option<usize>,
    /// CPU inference threads; 0 = all physical cores but one on machines with 4 or more
    /// (config `intra_threads`).
    #[arg(long)]
    pub intra_threads: Option<usize>,
    /// Compiled-model cache folder; "" turns the cache off (config `cache_dir`).
    #[arg(long)]
    pub cache_dir: Option<String>,
    /// Directory with the OpenVINO runtime libraries (default: openvino in the data root, else the
    /// system install; config `openvino_dir`).
    #[arg(long)]
    pub openvino_dir: Option<PathBuf>,
    /// Directory with the ONNX Runtime libraries (default: <exe_dir>/onnxruntime, see
    /// `setup-onnxruntime`).
    #[arg(long)]
    pub onnxruntime_dir: Option<PathBuf>,
    #[command(subcommand)]
    pub command: Option<Command>,
}

/// Load the config file (explicit `--config`, else the default path if it exists, else
/// defaults), apply every CLI option that was given, validate the result
/// ([`Config::validate`]; an invalid result is an error and the file is not written) and write
/// it back when it differs from the file (or the file does not exist yet). The one-off flags
/// (`--force-cpu`, `--save-ref-image`) apply to the returned config only and are never written
/// back (`without_one_off_flags`). The retired `--allow-remote-admin` is ignored with a warning.
/// The load and the write-back hold the config lock ([`crate::config_file::lock`]).
pub fn resolve_config(cli: &Cli) -> Result<(Config, PathBuf)> {
    let path = cli
        .config
        .clone()
        .unwrap_or_else(Config::default_config_path);
    // The load and the save under the config lock (QA-016): a command or a running service
    // saving the file meanwhile is never undone by this start's write-back.
    let _held = crate::config_file::lock(&path, crate::config_file::LOCK_WAIT)?;
    let existed = path.exists();
    // A file of an older format: its moved values are logged (by the load), and the write-back
    // below happens even with nothing else changed, so they move once.
    let moves = format_moves_at(&path);
    let mut config = Config::load_or_default(&path)?;
    let loaded = config.clone();
    let base = std::env::current_dir().context("reading current directory")?;
    if cli.allow_remote_admin {
        crate::logbuf::early(
            tracing::Level::WARN,
            "--allow-remote-admin is no longer used and was ignored: other computers on the local \
             network sign in with an account at https://<this server>:<https_port>/ (see \
             `blue-onyx-prism setup-code` for the first one); remove the flag"
                .to_string(),
        );
    }
    merge_cli(&mut config, &cli.absolutized(&base));
    // Same names in memory as in the written file (a `--model` entry gets its file stem).
    config.fill_model_names();
    // `--port 32169` with `https_port` at its default: HTTPS moves aside (see the method).
    config.move_default_https_port();
    config
        .validate()
        .context("invalid command-line option (the config file was not changed)")?;
    let to_save = without_one_off_flags(&config, &loaded);
    let unchanged = existed && moves == 0 && to_save.saved_text()? == loaded.saved_text()?;
    if !unchanged && let Err(e) = to_save.save(&path) {
        // Runs before logging is set up: kept until `init_logging` (CO-11).
        crate::logbuf::early(
            tracing::Level::WARN,
            format!(
                "could not save the merged config: {e:#}. The folder is probably read-only for \
                 this account, so the command-line options apply to this run only; make the \
                 file writable or pass --config <a writable file>"
            ),
        );
    }
    Ok((config, path))
}

/// CO-05: a config without models gets the default catalog model
/// ([`Config::seed_default_model`]), written to `path`, so a first start binds the HTTP port,
/// serves the web UI and downloads the model (`auto_download`). Messages go through
/// [`crate::logbuf::early`] (this runs before logging is set up). Returns whether a model was
/// added. `config` may hold the one-off flags of this run: the file keeps its own values (the
/// seed is added to the file as it is now, through [`crate::config_file::edit_file`]).
pub fn seed_default_model(config: &mut Config, path: &Path) -> bool {
    let Some(name) = config.seed_default_model() else {
        return false;
    };
    let fetch = if config.auto_download {
        "it is downloaded in the background now".to_string()
    } else {
        let c = shown::fetch_for(path);
        format!(
            "auto_download is off, so fetch it with `{}`. {}",
            c.command,
            c.note.trim_end_matches('.')
        )
    };
    crate::logbuf::early(
        tracing::Level::WARN,
        format!(
            "no models were configured in {} (first start?); added the default model '{name}': \
             {fetch}. Add or replace models on the Config page (Add a model by path) or with \
             `{}`",
            path.display(),
            shown::shown_for(path, "add-model --path FILE").command
        ),
    );
    crate::logbuf::early(
        tracing::Level::INFO,
        seeded_model_note(&name, config.auto_download),
    );
    // Seeded into the file as it is now, under the config lock (QA-016): this run's one-off
    // flags stay out, and an edit saved since the start's load is kept.
    let seeded = crate::config_file::edit_file(path, crate::config_file::Missing::Default, |c| {
        c.seed_default_model();
        Ok(())
    });
    if let Err(e) = seeded {
        crate::logbuf::early(
            tracing::Level::WARN,
            format!(
                "could not save the default model to the config: {e:#}. The folder is probably \
                 read-only for this account, so it is used for this run only; make the file \
                 writable"
            ),
        );
    }
    true
}

/// The first-start INFO line about the seeded model `name`: its licence from the catalog (the
/// default, IPcam-general, is AGPL-3.0) and whether its weights download now.
pub(crate) fn seeded_model_note(name: &str, auto_download: bool) -> String {
    let license = crate::download::find(name)
        .map(|r| r.license)
        .filter(|l| !l.is_empty())
        .unwrap_or("unknown (not in the catalog)");
    let weights = if auto_download {
        "its weights download now"
    } else {
        "its weights are not downloaded (auto_download is off)"
    };
    format!("default model {name} (license: {license}) added to the config; {weights}")
}

/// `config` with the one-off boolean flags ([`Config::one_off_flags`]) put back to their values
/// in `file`: what a startup write puts on disk. A test run with `--force-cpu` must not leave
/// later starts on the CPU. The running service's writes do the same in
/// [`crate::config_store::ConfigStore::update`].
fn without_one_off_flags(config: &Config, file: &Config) -> Config {
    let mut out = config.clone();
    out.set_one_off_flags(file.one_off_flags());
    out
}

/// Log the settings of the starting config that widen what the service exposes or does (call
/// once logging is up, at every start). A retired `allow_remote_admin: true` in the file is
/// logged at warn, with what replaced it. `config_path`: the file this process serves.
pub fn log_startup_warnings(config: &Config, config_path: &Path) {
    for (what, t) in blocking_thresholds(config) {
        tracing::warn!(
            "{what} is {t}: no detection can reach it, so every request answers 0 objects; set a \
             threshold below 1 (0.4 to 0.6 is usual)"
        );
    }
    if let Some(w) = retired_remote_admin_warning(config, config_path) {
        tracing::warn!("{w}");
    }
    for w in crate::config::protected_dir_warnings(config) {
        tracing::warn!("{w}");
    }
}

/// The start's warning for a config file that still has the retired `allow_remote_admin: true`
/// (None without it): what replaced it and to remove the key.
pub fn retired_remote_admin_warning(config: &Config, config_path: &Path) -> Option<String> {
    config.allow_remote_admin.then(|| {
        format!(
            "allow_remote_admin is no longer used: other computers on the local network sign in \
             with an account at https://<this server>:{}/ (the first one is created with the \
             code `{}` prints; the API token is for scripts, over HTTPS only); remove the key \
             from {}",
            config.https_port,
            shown::shown_for(config_path, "setup-code").command,
            config_path.display()
        )
    })
}

/// The confidence thresholds (global, per enabled model and per device profile of an enabled
/// model) at or above 1.0, which no detection can pass: `("confidence_threshold", 1.0)`,
/// `("model 'x' confidence_threshold", 1.0)` or `("model 'x' confidence profile for
/// ort:coreml", 1.0)` (a profile blocks only on that device). Valid for the config, silent "0 objects" for every request.
pub fn blocking_thresholds(config: &Config) -> Vec<(String, f32)> {
    let mut out = Vec::new();
    if config.confidence_threshold >= 1.0
        && config
            .models
            .iter()
            .any(|m| m.enabled && m.confidence_threshold.is_none())
    {
        out.push((
            "confidence_threshold".to_string(),
            config.confidence_threshold,
        ));
    }
    for m in config.models.iter().filter(|m| m.enabled) {
        if let Some(t) = m.confidence_threshold
            && t >= 1.0
        {
            out.push((
                format!("model '{}' confidence_threshold", m.effective_name()),
                t,
            ));
        }
        for (device, t) in &m.device_thresholds {
            if *t >= 1.0 {
                out.push((
                    format!(
                        "model '{}' confidence profile for {device}",
                        m.effective_name()
                    ),
                    *t,
                ));
            }
        }
    }
    out
}

/// Whether two model paths name the same file: equal as given, or equal once both are
/// canonicalized (when both exist).
fn same_model_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

/// `stem`, or `stem-2`, `stem-3`, ... : the first name no entry of `config` uses.
fn unique_model_name(config: &Config, stem: &str) -> String {
    let taken = |n: &str| config.model_index(n).is_some();
    let mut name = stem.to_string();
    let mut k = 2u32;
    while taken(&name) {
        name = format!("{stem}-{k}");
        k = k.saturating_add(1);
    }
    name
}

/// `p` joined onto `base` when relative (no filesystem access, no canonicalization).
fn absolutize(p: &Path, base: &Path) -> PathBuf {
    if p.is_absolute() || p.as_os_str().is_empty() {
        p.to_path_buf()
    } else {
        base.join(p)
    }
}

impl Cli {
    /// Copy of the CLI with every user-typed path made absolute against `base` (the current
    /// working directory). Paths typed on the command line are relative to where the user ran
    /// the command, whereas relative paths in the JSON config file resolve against the exe dir
    /// (`crate::resolve_path`); absolutizing here keeps the two rules apart, and the merged
    /// config is written back with absolute paths. An empty `--cache-dir` (disable caching)
    /// stays empty.
    pub fn absolutized(&self, base: &Path) -> Cli {
        let abs = |p: &Option<PathBuf>| p.as_deref().map(|p| absolutize(p, base));
        let mut c = self.clone();
        c.config = abs(&self.config);
        c.model = abs(&self.model);
        c.classes = abs(&self.classes);
        c.log_path = abs(&self.log_path);
        c.save_image_path = abs(&self.save_image_path);
        c.openvino_dir = abs(&self.openvino_dir);
        c.onnxruntime_dir = abs(&self.onnxruntime_dir);
        c.cache_dir = self.cache_dir.as_ref().map(|d| {
            if d.trim().is_empty() {
                d.clone()
            } else {
                absolutize(Path::new(d), base)
                    .to_string_lossy()
                    .into_owned()
            }
        });
        c.command = self.command.clone().map(|cmd| match cmd {
            Command::SetupOpenvino {
                dest,
                version,
                archive,
            } => Command::SetupOpenvino {
                dest: abs(&dest),
                version,
                archive: abs(&archive),
            },
            Command::SetupOnnxruntime { flavor, dir } => Command::SetupOnnxruntime {
                flavor,
                dir: abs(&dir),
            },
            Command::DownloadModels {
                all,
                name,
                dir,
                add_to_config,
            } => Command::DownloadModels {
                all,
                name,
                dir: abs(&dir),
                add_to_config,
            },
            Command::AddModel {
                path,
                name,
                family,
                classes,
            } => Command::AddModel {
                path: absolutize(&path, base),
                name,
                family,
                classes: abs(&classes),
            },
            Command::ListModels { dir } => Command::ListModels { dir: abs(&dir) },
            Command::AdminToken {
                rotate,
                metrics,
                config,
            } => Command::AdminToken {
                rotate,
                metrics,
                config: abs(&config),
            },
            Command::User { action, config } => Command::User {
                action,
                config: abs(&config),
            },
            Command::SetupCode { config } => Command::SetupCode {
                config: abs(&config),
            },
            Command::TlsFingerprint { config } => Command::TlsFingerprint {
                config: abs(&config),
            },
            Command::TlsRegenerate { config } => Command::TlsRegenerate {
                config: abs(&config),
            },
            Command::Diagnostics { out } => Command::Diagnostics { out: abs(&out) },
            Command::RepairIndex { dir, dry_run } => Command::RepairIndex {
                dir: abs(&dir),
                dry_run,
            },
            Command::Fetch { .. }
            | Command::ListResources { .. }
            | Command::Benchmark(_)
            | Command::Train(_)
            | Command::Service { .. }
            | Command::HfLogin
            | Command::HfLogout => cmd,
            Command::ListDevices { model } => Command::ListDevices {
                model: model.iter().map(|p| absolutize(p, base)).collect(),
            },
        });
        c
    }
}

/// `--device` help: the spec syntax from the parser (single source of truth).
fn device_help() -> String {
    format!(
        "Inference device spec, one of: {}. Case-insensitive. `list-devices` shows what can run \
         on this machine and what `auto` picks.",
        crate::backend::spec::SPEC_SYNTAX
    )
}

/// Validate `--device` with the spec parser but keep the string as typed (it is written back to
/// the config file).
fn parse_device_arg(s: &str) -> Result<String, String> {
    crate::backend::spec::parse(s)
        .map(|_| s.trim().to_string())
        .map_err(|e| e.to_string())
}

/// `--openvino-dir` and `--onnxruntime-dir` onto `config` (the server's run, [`merge_cli`], and
/// its preflight, [`preflight_config`]).
fn merge_runtime_dirs(config: &mut Config, cli: &Cli) {
    if let Some(v) = &cli.openvino_dir {
        config.openvino_dir = Some(v.clone());
    }
    if let Some(v) = &cli.onnxruntime_dir {
        config.onnxruntime_dir = Some(v.clone());
    }
}

impl Cli {
    /// The one-off flags given, in the order of [`Config::one_off_flags`]: [`merge_cli`] switches
    /// them on, and the run keeps them on ([`crate::runner::StartConfig`]).
    pub fn one_off_flags(&self) -> [bool; 2] {
        [self.force_cpu, self.save_ref_image]
    }
}

fn merge_cli(config: &mut Config, cli: &Cli) {
    config.add_one_off_flags(cli.one_off_flags());
    if let Some(v) = cli.port {
        config.port = v;
    }
    if let Some(v) = cli.bind_address {
        config.bind_address = v;
    }
    if let Some(v) = &cli.default_model {
        config.default_model = Some(v.clone());
    }
    if let Some(v) = &cli.device {
        config.device = v.clone();
    }
    if let Some(v) = cli.gpu_index {
        config.gpu_index = v;
    }
    if let Some(v) = cli.confidence_threshold {
        config.confidence_threshold = v;
    }
    if let Some(v) = &cli.object_filter {
        config.object_filter = v.clone();
    }
    if let Some(v) = cli.log_level {
        config.log_level = v;
    }
    if let Some(v) = &cli.log_path {
        config.log_path = Some(v.clone());
    }
    if let Some(v) = &cli.save_image_path {
        config.save_image_path = Some(v.clone());
    }
    if let Some(v) = cli.request_timeout_secs {
        config.request_timeout_secs = v;
    }
    if let Some(v) = cli.worker_queue_size {
        config.worker_queue_size = v;
    }
    if let Some(v) = cli.intra_threads {
        config.intra_threads = v;
    }
    if let Some(v) = &cli.cache_dir {
        config.cache_dir = v.clone();
    }
    merge_runtime_dirs(config, cli);
    if let Some(model) = &cli.model {
        // `--model` always loads that model: enable the entries whose resolved path (relative
        // config paths resolve under `download_dir`, as the registry does) is that file, else
        // append a new enabled entry. No other entry is changed.
        let hits: Vec<bool> = config
            .models
            .iter()
            .map(|m| same_model_file(&config.data_path(&m.path), model))
            .collect();
        for (m, _) in config.models.iter_mut().zip(&hits).filter(|(_, hit)| **hit) {
            m.enabled = true;
        }
        if !hits.contains(&true) {
            let stem = model
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "model".to_string());
            let name = unique_model_name(config, &stem);
            config.models.push(ModelConfig {
                name: Some(name),
                path: model.clone(),
                family: cli.family.unwrap_or(ModelFamilyKind::Auto),
                classes: cli.classes.clone(),
                enabled: true,
                ..Default::default()
            });
        }
    }
}

/// Log directory of a freshly created service config (relative to the exe dir).
pub const SERVICE_LOG_DIR: &str = "logs";

/// The service binary's `--config <path>` / `--config=<path>` flag (from the process args, i.e.
/// the service ImagePath; SCM start arguments are not used).
pub const SERVICE_CONFIG_FLAG: &str = "--config";

/// Config path named by the service process arguments `args` (without argv\[0\]):
/// `--config <path>` or `--config=<path>`, a relative path resolved against `exe_dir` (a
/// service starts in System32). `Ok(None)` when the flag is absent; other arguments (e.g.
/// `--version`) are ignored. An empty or missing value, or the flag given twice, is an error.
pub fn service_config_arg<I, S>(args: I, exe_dir: &Path) -> Result<Option<PathBuf>>
where
    I: IntoIterator<Item = S>,
    S: Into<std::ffi::OsString>,
{
    let mut args = args.into_iter().map(Into::into);
    let mut found: Option<PathBuf> = None;
    let prefix = format!("{SERVICE_CONFIG_FLAG}=");
    while let Some(arg) = args.next() {
        let value = if arg == SERVICE_CONFIG_FLAG {
            Some(args.next().with_context(|| {
                format!(
                    "{SERVICE_CONFIG_FLAG} needs a value: the path of the service config file \
                     (fix the service command line, e.g. reinstall the service)"
                )
            })?)
        } else {
            arg.to_str()
                .and_then(|s| s.strip_prefix(&prefix))
                .map(std::ffi::OsString::from)
        };
        let Some(value) = value else { continue };
        if value.is_empty() {
            anyhow::bail!(
                "{SERVICE_CONFIG_FLAG} was given an empty path; name the service config file \
                 (fix the service command line, e.g. reinstall the service)"
            );
        }
        if found.is_some() {
            anyhow::bail!(
                "{SERVICE_CONFIG_FLAG} was given more than once; keep one (fix the service \
                 command line, e.g. reinstall the service)"
            );
        }
        let p = PathBuf::from(value);
        found = Some(if p.is_absolute() { p } else { exe_dir.join(p) });
    }
    Ok(found)
}

/// The service config path: `--config` from the process arguments ([`service_config_arg`],
/// relative to the exe dir), else [`Config::service_config_path`].
pub fn service_config_path_from_args() -> Result<PathBuf> {
    Ok(
        service_config_arg(std::env::args_os().skip(1), &crate::exe_dir())?
            .unwrap_or_else(Config::service_config_path),
    )
}

/// Load `blue_onyx_prism_config_service.json`, creating a default one (log level info, file
/// log in `logs/` next to the exe: a service's stdout is discarded, and the event log only gets
/// INFO and above) when missing. A config without models gets the default catalog model
/// ([`seed_default_model`], CO-05): the service then binds its port and serves the web UI on
/// the first start instead of failing in a retry loop.
pub fn for_service() -> Result<(Config, PathBuf)> {
    let path = Config::service_config_path();
    for_service_at(&path).map(|c| (c, path))
}

/// [`for_service`] for the config file at `path`. A config created outside the exe dir (e.g.
/// `--config C:\ProgramData\BlueOnyxPrism\config.json` from an MSI install) keeps its data
/// next to it: see [`service_default_config`].
pub fn for_service_at(path: &Path) -> Result<Config> {
    for_service_at_in(path, &crate::exe_dir())
}

/// Whether `a` and `b` name the same directory (canonicalized when they exist).
fn same_dir(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => {
            let abs = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
            abs(a) == abs(b)
        }
    }
}

/// Default service config for a file created in `config_dir`: log level info (debug writes a line
/// per request, which a busy Blue Iris turns into hundreds of MB a day) and a file log (a service's
/// stdout is discarded). In `exe_dir` everything stays relative to the exe dir
/// (`logs/`, `cache/`, downloads next to the exe). Elsewhere the data lives next to the config:
/// absolute `download_dir = <config_dir>`, `cache_dir = <config_dir>/cache`,
/// `log_path = <config_dir>/logs` (the install folder may be read-only, e.g. Program Files).
pub fn service_default_config(config_dir: &Path, exe_dir: &Path) -> Config {
    let mut config = Config {
        log_level: LogLevel::Info,
        log_path: Some(PathBuf::from(SERVICE_LOG_DIR)),
        ..Default::default()
    };
    if !same_dir(config_dir, exe_dir) {
        let dir = std::path::absolute(config_dir).unwrap_or_else(|_| config_dir.to_path_buf());
        config.cache_dir = dir.join("cache").to_string_lossy().into_owned();
        config.log_path = Some(dir.join(SERVICE_LOG_DIR));
        config.download_dir = Some(dir);
    }
    config
}

/// [`for_service_at`] with the exe dir given (tests).
fn for_service_at_in(path: &Path, exe_dir: &Path) -> Result<Config> {
    // One that may not be looked for is there: the load says so.
    let mut config = if path.try_exists().unwrap_or(true) {
        upgrade_service_config(path)?
    } else {
        create_service_config(path, exe_dir)?
    };
    seed_default_model(&mut config, path);
    Ok(config)
}

/// How many values a load of the config file at `path` moves because the file is of an older
/// format ([`crate::config::format_moves`]; [`Config::load`] logs them). 0 without a file.
fn format_moves_at(path: &Path) -> usize {
    std::fs::read_to_string(path)
        .map(|t| crate::config::format_moves(t.strip_prefix('\u{feff}').unwrap_or(&t)).len())
        .unwrap_or_default()
}

/// The service's existing config at `path` ([`Config::load`]); a file of an older format whose
/// values moved is written back once in the current format (under the config lock, QA-016), so
/// the move is logged once. A file with nothing to move is loaded without the lock (a start
/// never waits on a command holding it). A write that fails is a warning: the moved values
/// apply to this run and the next start moves them again.
fn upgrade_service_config(path: &Path) -> Result<Config> {
    if format_moves_at(path) == 0 {
        return Config::load(path);
    }
    let _held = crate::config_file::lock(path, crate::config_file::LOCK_WAIT)?;
    // Again under the lock: a writer may have saved the file meanwhile.
    let moves = format_moves_at(path);
    let config = Config::load(path)?;
    if moves > 0
        && let Err(e) = config.save(path)
    {
        crate::logbuf::early(
            tracing::Level::WARN,
            format!(
                "could not write the config file {} in the current format: {e:#}. The moved \
                 values apply to this run and move again at the next start; make the file \
                 writable for the service's account",
                path.display()
            ),
        );
    }
    Ok(config)
}

/// The first start of the service with no config at `path`: write [`service_default_config`]
/// there, under the config lock (QA-016), so a command that created the file meanwhile
/// (`add-model` before the first start) is loaded instead of written over.
fn create_service_config(path: &Path, exe_dir: &Path) -> Result<Config> {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let dir = abs
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| exe_dir.to_path_buf());
    let cannot = || {
        format!(
            "could not create the default service config {} (its folder {} is probably \
             read-only for the service account, e.g. the install folder or the folder named by \
             --config); grant it write access or create the file by hand",
            path.display(),
            dir.display()
        )
    };
    std::fs::create_dir_all(&dir).with_context(cannot)?;
    let _held = crate::config_file::lock(path, crate::config_file::LOCK_WAIT)?;
    if path.exists() {
        return Config::load(path);
    }
    let config = service_default_config(&dir, exe_dir);
    config.save(path).with_context(cannot)?;
    Ok(config)
}

type FilterHandle = reload::Handle<EnvFilter, Registry>;

/// Lets the log level be changed at runtime. Cheap to clone (the HTTP layer keeps one). The
/// file appender's flush guard is not in here but in [`LOG_GUARD`] ([`flush_logs`]): a clone kept
/// by a task that outlives the run must not decide when the file log's tail is written.
#[derive(Clone)]
pub struct LogReloadHandle {
    handle: FilterHandle,
    /// The level the filter currently has (for the "changed from X to Y" line).
    level: Arc<std::sync::Mutex<LogLevel>>,
    /// See [`Self::opened`].
    opened: (Option<PathBuf>, LogFormat),
    /// The in-memory ring behind the web UI's Logs page.
    buffer: crate::logbuf::LogBuffer,
    /// Keeps the filter layer of a [`Self::detached`] handle alive (reloads need it).
    _detached: Option<Arc<reload::Layer<EnvFilter, Registry>>>,
}

impl std::fmt::Debug for LogReloadHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogReloadHandle").finish_non_exhaustive()
    }
}

/// Whether `level` lets info events through.
fn shows_info(level: LogLevel) -> bool {
    matches!(level, LogLevel::Trace | LogLevel::Debug | LogLevel::Info)
}

impl LogReloadHandle {
    /// Replace the global level filter; takes effect immediately for every thread. A change is
    /// logged at info as "log level changed from X to Y", under whichever of the two levels
    /// shows info (before the switch when the new level hides it).
    pub fn set_level(&self, level: LogLevel) -> Result<()> {
        use crate::sync::LockExt;
        self.set_held(&mut self.level.lock_recover(), level)
    }

    /// Make the log level and the process-wide time zone those of the config in `store`, whoever
    /// changed it: the one way both follow it in a running server. The level's lock is held from the
    /// read to the set, so of two callers the one with the older config never has the last word. A
    /// caller may hold `apply_lock`; nothing under this lock takes another one of the config.
    pub(crate) fn follow(&self, store: &crate::config_store::ConfigStore) -> Result<()> {
        use crate::sync::LockExt;
        let mut current = self.level.lock_recover();
        let config = store.read();
        crate::clock::change(config.timezone);
        self.set_held(&mut current, config.log_level)
    }

    /// [`Self::set_level`] for a caller that holds the lock of [`Self::level`] (`current`), which is
    /// not reentrant.
    fn set_held(&self, current: &mut LogLevel, level: LogLevel) -> Result<()> {
        let from = *current;
        if from == level {
            return Ok(());
        }
        let announce = || {
            tracing::info!(
                from = from.as_str(),
                to = level.as_str(),
                "log level changed from {} to {}",
                from.as_str(),
                level.as_str()
            );
        };
        if !shows_info(level) {
            announce();
        }
        self.handle.reload(filter_for(level)).map_err(|e| {
            anyhow::anyhow!(
                "could not change the log level to {}: {e} (the logging system was shut down); \
                 restart the service to apply it",
                level.as_str()
            )
        })?;
        *current = level;
        if shows_info(level) {
            announce();
        }
        Ok(())
    }

    /// The level the filter has now.
    pub fn level(&self) -> LogLevel {
        use crate::sync::LockExt;
        *self.level.lock_recover()
    }

    /// `log_path` and `log_format` that logging was set up with, as the config spells them: the log
    /// file is opened once per process.
    pub(crate) fn opened(&self) -> &(Option<PathBuf>, LogFormat) {
        &self.opened
    }

    /// The recent log events (the Logs page).
    pub fn buffer(&self) -> &crate::logbuf::LogBuffer {
        &self.buffer
    }

    /// A handle that is not installed as the global subscriber: its level filter and buffer
    /// work but see no events unless `buffer` is fed directly (tests of the HTTP layer).
    pub fn detached(level: LogLevel) -> Self {
        let (layer, handle) = reload::Layer::<EnvFilter, Registry>::new(filter_for(level));
        let buffer = crate::logbuf::LogBuffer::default();
        Self {
            handle,
            level: Arc::new(std::sync::Mutex::new(level)),
            opened: Default::default(),
            buffer,
            _detached: Some(Arc::new(layer)),
        }
    }
}

/// The file log's non-blocking writer guard (audit 2026-11, RA-024): set by
/// [`init_logging_opts`], taken by [`flush_logs`]. Process-wide, because the paths that end the
/// process (`std::process::exit` on a second Ctrl-C or the shutdown deadline, the Windows service
/// giving up on a stop) run no destructors and must still get the last lines into the file.
static LOG_GUARD: std::sync::Mutex<Option<tracing_appender::non_blocking::WorkerGuard>> =
    std::sync::Mutex::new(None);

/// Write every queued file-log line now and stop the file writer (its guard's drop waits up to
/// about a second for the writer thread). Call it last: before `std::process::exit` and at the end
/// of a binary's main. Lines logged after it no longer reach the file (stdout logging and the
/// Windows event log are synchronous and unaffected). Idempotent; a no-op without a file log.
pub fn flush_logs() {
    use crate::sync::LockExt;
    let guard = LOG_GUARD.lock_recover().take();
    drop(guard);
}

/// Keep `guard` for [`flush_logs`] (a second file log replaces the first, flushing it).
fn keep_log_guard(guard: tracing_appender::non_blocking::WorkerGuard) {
    use crate::sync::LockExt;
    let old = LOG_GUARD.lock_recover().replace(guard);
    drop(old);
}

fn filter_for(level: LogLevel) -> EnvFilter {
    EnvFilter::new(level.as_str())
}

/// Subscriber below the extra layer passed to [`init_logging_with`]: the registry plus the
/// reloadable level filter.
pub type LogBase = Layered<reload::Layer<EnvFilter, Registry>, Registry>;

/// An additional log sink (e.g. the Windows event log in the service binary).
pub type ExtraLogLayer = Box<dyn Layer<LogBase> + Send + Sync>;

/// Daily log files kept under `log_path` (two weeks).
pub const MAX_LOG_FILES: usize = 14;
/// All log files under `log_path` together: past it the oldest go (never today's).
pub const MAX_LOG_TOTAL_BYTES: u64 = 500 * 1000 * 1000;
/// Most bytes written to one day's file. Past it the rest of the day's lines are dropped, after one
/// line saying so (ERROR lines still go in, up to [`MAX_LOG_ERROR_RESERVE_BYTES`]): today's log is
/// never deleted, so this is what bounds it.
pub const MAX_LOG_FILE_BYTES: u64 = 200 * 1000 * 1000;
/// Bytes past [`MAX_LOG_FILE_BYTES`] a day's file still takes for ERROR lines: a flood of warnings
/// that fills the file must not hide the error that follows it (a model going Failed, a panic,
/// the stop sequence). Small next to the cap, so the total stays bounded; about 50,000 lines.
pub const MAX_LOG_ERROR_RESERVE_BYTES: u64 = 10 * 1000 * 1000;

/// Whether today's log file reached its cap ([`MAX_LOG_FILE_BYTES`]) and lines are dropped; set
/// and cleared by the file log's writer ([`log_files`]), read by [`file_log_capped`].
static FILE_LOG_CAPPED: AtomicBool = AtomicBool::new(false);

/// Whether this process logs to files and today's file reached its cap, so lines below ERROR are
/// being dropped until the next day (`GET /v1/status` `fileLogCapped`, the Logs page).
pub fn file_log_capped() -> bool {
    FILE_LOG_CAPPED.load(Ordering::Relaxed)
}

/// Initialize global tracing. Logs to stdout, or to a daily file in `log_path` when given (see
/// [`log_files`]: [`MAX_LOG_FILES`] days, [`MAX_LOG_TOTAL_BYTES`] in all, [`MAX_LOG_FILE_BYTES`]
/// a day).
pub fn init_logging(level: LogLevel, log_path: Option<&Path>) -> Result<LogReloadHandle> {
    init_logging_with(level, log_path, None)
}

/// [`init_logging`] plus an optional extra layer, text log files.
pub fn init_logging_with(
    level: LogLevel,
    log_path: Option<&Path>,
    extra: Option<ExtraLogLayer>,
) -> Result<LogReloadHandle> {
    init_logging_opts(level, log_path, LogFormat::Text, extra)
}

/// The daily log files under `dir` (created when missing), lines in `format`; their cap state is
/// [`file_log_capped`].
fn file_appender(dir: &Path, format: LogFormat) -> Result<log_files::LogFiles> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("could not create the log directory {}", dir.display()))?;
    log_files::LogFiles::open(
        dir,
        log_files::Limits::default(),
        format == LogFormat::Json,
        Box::new(std::time::SystemTime::now),
        Box::new(crate::clock::zone),
    )
    .map(|f| f.reporting_to(&FILE_LOG_CAPPED))
    .with_context(|| format!("could not open a log file in {}", dir.display()))
}

/// The file log: `blue_onyx_prism.log.<date>`, one file a day, dated in the
/// process-wide zone ([`crate::clock`]; a change of zone starts the new date's file; the names
/// `tracing_appender`'s daily rotation used, so older files are counted and pruned too). Bounded
/// three ways, so a long-running service cannot fill the disk with logs: the newest
/// [`MAX_LOG_FILES`] days are kept, the oldest go first while all of them hold more than
/// [`MAX_LOG_TOTAL_BYTES`], and one day's file stops at [`MAX_LOG_FILE_BYTES`] with a line saying
/// so. Today's file is never deleted. Runs on the `non_blocking` writer's thread, so it cannot log
/// its own failures; a file it cannot write is skipped, like a full disk.
///
/// Past the cap (a lasting fault that logs far more than usual):
/// - ERROR lines still go to the file, up to [`MAX_LOG_ERROR_RESERVE_BYTES`] more (the level is
///   read from the line: the word after the time stamp in text, `"level":"ERROR"` in JSON);
/// - the lines dropped are counted, and the file ends with one line saying how many, written when
///   the day changes or the writer closes (a restart, a stop);
/// - [`super::file_log_capped`] is true until a day's file has room again (`GET /v1/status`, the
///   Logs page).
///
/// The total's pruning keeps the day such a fault began: while today's file is capped, the
/// oldest of the capped files that run back from today without an uncapped one between them (a
/// file within 1% of the cap counts as capped) is kept before the newer ones, as long as it fits
/// beside today's. The days in between go first, so the file with the first lines of the fault,
/// usually its cause, outlives two days of its repeats.
pub(crate) mod log_files {
    use std::fs::File;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::SystemTime;

    use chrono::NaiveDate;

    /// File names start with this, then `.` and the date.
    pub(crate) const PREFIX: &str = "blue_onyx_prism.log";
    /// Target of the lines this writer adds itself. The text is fixed, wherever the module lives:
    /// people search logs for it.
    pub(crate) const TARGET: &str = "blue_onyx_prism::cli::log_files";
    /// Bytes written between two checks of the folder's total.
    const CHECK_EVERY: u64 = 16 * 1000 * 1000;

    /// How many bytes under a file's cap still count as a capped file when pruning (1/this of
    /// the cap): the line that met the cap was not written, so a capped file ends a little short
    /// of it, by up to one line (a few KiB, or hundreds for a hostile request header).
    const CAPPED_SLACK_DIV: u64 = 100;

    /// The bounds (tests shrink them).
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct Limits {
        pub files: usize,
        pub total: u64,
        pub per_file: u64,
        /// Bytes past `per_file` taken by ERROR lines only.
        pub error_reserve: u64,
    }

    impl Default for Limits {
        fn default() -> Self {
            Self {
                files: super::MAX_LOG_FILES,
                total: super::MAX_LOG_TOTAL_BYTES,
                per_file: super::MAX_LOG_FILE_BYTES,
                error_reserve: super::MAX_LOG_ERROR_RESERVE_BYTES,
            }
        }
    }

    impl Limits {
        /// Whether a past day's file of `len` bytes reached its cap (see [`CAPPED_SLACK_DIV`]).
        fn hit_cap(&self, len: u64) -> bool {
            len >= self
                .per_file
                .saturating_sub(self.per_file / CAPPED_SLACK_DIV)
        }
    }

    /// Whether `line` (one formatted event) is at ERROR level: the token after the time stamp in
    /// the text format (`<stamp> ERROR target: ...`), `"level":"ERROR"` near the start in JSON.
    pub(crate) fn is_error(line: &[u8], json: bool) -> bool {
        /// Where the level is looked for in a JSON line: after the time stamp, which is first.
        const JSON_HEAD: usize = 128;
        if json {
            let head = line.get(..line.len().min(JSON_HEAD)).unwrap_or_default();
            return head
                .windows(b"\"level\":\"ERROR\"".len())
                .any(|w| w == b"\"level\":\"ERROR\"");
        }
        let Some(space) = line.iter().position(|&b| b == b' ') else {
            return false;
        };
        let rest = line.get(space..).unwrap_or_default();
        let level = rest.trim_ascii_start();
        level.starts_with(b"ERROR ")
    }

    /// The clock (tests pass their own).
    pub(crate) type Clock = Box<dyn Fn() -> SystemTime + Send>;
    /// The zone whose calendar day names the files, read at every write (a config change applies
    /// to the next line; tests pass their own).
    pub(crate) type ZoneFn = Box<dyn Fn() -> crate::clock::Zone + Send>;

    pub(crate) struct LogFiles {
        dir: PathBuf,
        limits: Limits,
        json: bool,
        clock: Clock,
        zone: ZoneFn,
        /// The date (in the zone) of the open file.
        day: NaiveDate,
        file: Option<File>,
        /// Bytes in the open file.
        size: u64,
        /// Today's file reached its cap: lines below ERROR are dropped until tomorrow.
        capped: bool,
        /// Lines dropped since the cap (said in the file at the day change or when closed).
        dropped: u64,
        /// Where the cap state is published ([`super::file_log_capped`]; None in tests).
        flag: Option<&'static AtomicBool>,
        since_check: u64,
    }

    /// The file of `day` under `dir`.
    pub(crate) fn path_of(dir: &Path, day: NaiveDate) -> PathBuf {
        dir.join(format!("{PREFIX}.{}", day.format("%Y-%m-%d")))
    }

    impl LogFiles {
        /// Open (append) today's file under `dir` and prune the folder.
        pub(crate) fn open(
            dir: &Path,
            limits: Limits,
            json: bool,
            clock: Clock,
            zone: ZoneFn,
        ) -> std::io::Result<Self> {
            let day = zone().day(clock());
            let mut me = Self {
                dir: dir.to_path_buf(),
                limits,
                json,
                clock,
                zone,
                day,
                file: None,
                size: 0,
                capped: false,
                dropped: 0,
                flag: None,
                since_check: 0,
            };
            me.open_day(day)?;
            Ok(me)
        }

        /// Publish the cap state in `flag` (now and on every change).
        pub(crate) fn reporting_to(mut self, flag: &'static AtomicBool) -> Self {
            flag.store(self.capped, Ordering::Relaxed);
            self.flag = Some(flag);
            self
        }

        /// Whether today's file reached its cap.
        #[cfg(test)]
        pub(crate) fn capped(&self) -> bool {
            self.capped
        }

        fn set_capped(&mut self, capped: bool) {
            self.capped = capped;
            if let Some(flag) = self.flag {
                flag.store(capped, Ordering::Relaxed);
            }
        }

        /// End the open file's record of dropped lines: one line saying how many (nothing when
        /// none was dropped).
        fn note_dropped(&mut self) {
            let dropped = std::mem::take(&mut self.dropped);
            if dropped == 0 {
                return;
            }
            let line = self.line(
                "WARN",
                &format!(
                    "{dropped} lines were dropped after this file reached its cap of {} MB \
                     (ERROR lines were kept, up to {} MB more)",
                    self.limits.per_file / 1_000_000,
                    self.limits.error_reserve / 1_000_000
                ),
            );
            if let Some(file) = self.file.as_mut()
                && file.write_all(line.as_bytes()).is_ok()
            {
                self.size = self.size.saturating_add(line.len() as u64);
            }
        }

        fn open_day(&mut self, day: NaiveDate) -> std::io::Result<()> {
            if day != self.day {
                self.note_dropped();
            }
            self.day = day;
            self.file = None;
            self.since_check = 0;
            let path = path_of(&self.dir, day);
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)?;
            self.size = file.metadata().map(|m| m.len()).unwrap_or(0);
            // A restart on a day whose file is already full keeps it full.
            self.set_capped(self.size >= self.limits.per_file);
            self.file = Some(file);
            self.prune();
            Ok(())
        }

        /// The line written once when today's file reaches its cap.
        fn cap_line(&self) -> String {
            self.line(
                "WARN",
                &format!(
                    "this log file reached {} MB, so the rest of today's lines are dropped, \
                     except errors; logging goes on in tomorrow's file. Something logs far more \
                     than usual: look at the lines above, or lower log_level",
                    self.limits.per_file / 1_000_000
                ),
            )
        }

        /// A line of this writer's own at `level` (`WARN`), in the file's format.
        fn line(&self, level: &str, text: &str) -> String {
            let at = crate::clock::log_stamp(chrono::Utc::now());
            if self.json {
                serde_json::json!({
                    "timestamp": at,
                    "level": level,
                    "fields": { "message": text },
                    "target": TARGET,
                })
                .to_string()
                    + "\n"
            } else {
                format!("{at} {level:>5} {TARGET}: {text}\n")
            }
        }

        /// Delete the oldest log files while there are more than `limits.files` or they hold more
        /// than `limits.total` bytes, never the open (today's) file. Files of another name are left
        /// alone.
        pub(crate) fn prune(&mut self) {
            let today = path_of(&self.dir, self.day);
            let Ok(entries) = std::fs::read_dir(&self.dir) else {
                return;
            };
            let mut files: Vec<(String, PathBuf, u64)> = entries
                .flatten()
                .filter_map(|e| {
                    let name = e.file_name().to_str()?.to_string();
                    let rest = name.strip_prefix(PREFIX)?.strip_prefix('.')?;
                    if rest.is_empty() {
                        return None;
                    }
                    let meta = e.metadata().ok()?;
                    meta.is_file().then(|| (name, e.path(), meta.len()))
                })
                .collect();
            // Newest first: the dates sort as text.
            files.sort_by(|a, b| b.0.cmp(&a.0));
            let today_bytes = files.iter().find(|f| f.1 == today).map_or(0, |f| f.2);
            let mut kept = 1usize;
            let mut total = today_bytes;
            // The day a fault that lasts until today began (module doc): kept first.
            let onset = if self.capped {
                files
                    .iter()
                    .filter(|f| f.1 != today)
                    .take_while(|f| self.limits.hit_cap(f.2))
                    .last()
                    .map(|f| (f.1.clone(), f.2))
            } else {
                None
            };
            let onset = onset.filter(|&(_, len)| {
                kept < self.limits.files && total.saturating_add(len) <= self.limits.total
            });
            if let Some((_, len)) = &onset {
                kept += 1;
                total = total.saturating_add(*len);
            }
            let keep_first = onset.map(|(path, _)| path);
            for (_, path, len) in files
                .into_iter()
                .filter(|f| f.1 != today && Some(&f.1) != keep_first.as_ref())
            {
                if kept < self.limits.files && total.saturating_add(len) <= self.limits.total {
                    kept += 1;
                    total = total.saturating_add(len);
                } else {
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
    }

    impl Write for LogFiles {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let day = (self.zone)().day((self.clock)());
            if day != self.day || self.file.is_none() {
                // A file that cannot be opened drops the line; the next one tries again.
                if self.open_day(day).is_err() {
                    return Ok(buf.len());
                }
            }
            let len = buf.len() as u64;
            if !self.capped && self.size.saturating_add(len) > self.limits.per_file {
                self.set_capped(true);
                let line = self.cap_line();
                if let Some(file) = self.file.as_mut()
                    && file.write_all(line.as_bytes()).is_ok()
                {
                    self.size = self.size.saturating_add(line.len() as u64);
                }
            }
            if self.capped {
                let room = self
                    .limits
                    .per_file
                    .saturating_add(self.limits.error_reserve);
                if !is_error(buf, self.json) || self.size.saturating_add(len) > room {
                    self.dropped = self.dropped.saturating_add(1);
                    return Ok(buf.len());
                }
            }
            let Some(file) = self.file.as_mut() else {
                return Ok(buf.len());
            };
            file.write_all(buf)?;
            self.size = self.size.saturating_add(len);
            self.since_check = self.since_check.saturating_add(len);
            if self.since_check >= CHECK_EVERY.min(self.limits.total / 4).max(1) {
                self.since_check = 0;
                self.prune();
            }
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.file.as_mut().map_or(Ok(()), File::flush)
        }
    }

    impl Drop for LogFiles {
        /// A stop or restart ends the file with its count of dropped lines.
        fn drop(&mut self) {
            self.note_dropped();
        }
    }
}

/// Install the global subscriber: the reloadable level filter (which also governs `extra` and
/// the in-memory [`crate::logbuf::LogBuffer`] behind [`LogReloadHandle::buffer`]; `extra` may
/// add its own per-layer filter on top), then either a daily rolling file in `log_path` in
/// `format` (`json`: one object per line) or stdout (always text). Timestamps are in the
/// process-wide zone ([`crate::clock`]): set it from the config before this call
/// ([`crate::clock::set`]); [`crate::clock::change`] applies a later one to the next event.
///
/// `log_path` is the config's: a relative one is resolved here ([`crate::resolve_path`]).
/// One that cannot be created or opened does not stop the program (CO-11): logging
/// falls back to stdout with a warning. Messages kept by [`crate::logbuf::early`] before this
/// call are logged right after it.
pub fn init_logging_opts(
    level: LogLevel,
    log_path: Option<&Path>,
    format: LogFormat,
    extra: Option<ExtraLogLayer>,
) -> Result<LogReloadHandle> {
    let (filter, handle) = reload::Layer::new(filter_for(level));
    let buffer = crate::logbuf::LogBuffer::default();
    let timer = crate::logbuf::LogTimer;
    let registry = tracing_subscriber::registry()
        .with(filter)
        .with(extra)
        .with(buffer.clone());
    let dir = log_path.map(crate::resolve_path);
    let appender = match dir.map(|dir| (file_appender(&dir, format), dir)) {
        Some((Ok(a), _)) => Some(a),
        Some((Err(e), dir)) => {
            crate::logbuf::early(
                tracing::Level::WARN,
                format!(
                    "{e:#}; logging to stdout instead. The folder is probably not writable by \
                     this account or on a missing drive; fix log_path ({}) or its permissions \
                     and restart the service or the program",
                    dir.display()
                ),
            );
            None
        }
        None => None,
    };
    let init_err = |e: tracing_subscriber::util::TryInitError| {
        anyhow::anyhow!(
            "could not set up logging: {e} (logging was already set up in this process); \
             this is a bug, please report it"
        )
    };
    match appender {
        Some(appender) => {
            let (writer, guard) = tracing_appender::non_blocking(appender);
            let file_layer = match format {
                LogFormat::Text => tracing_subscriber::fmt::layer()
                    .with_timer(timer)
                    .with_writer(writer)
                    .with_ansi(false)
                    .boxed(),
                LogFormat::Json => tracing_subscriber::fmt::layer()
                    .json()
                    .with_timer(timer)
                    .with_writer(writer)
                    .with_ansi(false)
                    .boxed(),
            };
            registry.with(file_layer).try_init().map_err(init_err)?;
            keep_log_guard(guard);
        }
        None => {
            registry
                .with(tracing_subscriber::fmt::layer().with_timer(timer))
                .try_init()
                .map_err(init_err)?;
        }
    }
    crate::logbuf::replay_early();
    Ok(LogReloadHandle {
        handle,
        level: Arc::new(std::sync::Mutex::new(level)),
        opened: (log_path.map(Path::to_path_buf), format),
        buffer,
        _detached: None,
    })
}

#[cfg(test)]
mod tests;
