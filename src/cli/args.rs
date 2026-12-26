//! The arguments of `blue-onyx-prism`: the server's options and every subcommand with its own, and how
//! one value is read. Their doc comments are the `--help` text and `docs/reference/cli.md`.

use crate::config::LogLevel;
use crate::model::ModelFamilyKind;
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};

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
    /// the newest 5 MB of logs, metrics and a benchmark summary. It is the zip of the service
    /// running on this machine; when that gives none, one made from the files, which lacks the
    /// recent log, the device options and the metrics (the command says why). Never frames, labels,
    /// datasets or tokens; camera names and paths stay. `--config` (before the subcommand) names
    /// the service's config.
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

/// `p` joined onto `base` when relative (no filesystem access, no canonicalization).
pub(super) fn absolutize(p: &Path, base: &Path) -> PathBuf {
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
    /// stays empty. The benchmark does it itself for `--dataset dir:`, `--images` and `--gt`
    /// (`benchmark::cli`), which its own program takes too.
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

impl Cli {
    /// The one-off flags given, in the order of [`crate::config::Config::one_off_flags`]:
    /// [`super::resolve::merge_cli`] switches them on, and the run keeps them on
    /// ([`crate::runner::StartConfig`]).
    pub fn one_off_flags(&self) -> [bool; 2] {
        [self.force_cpu, self.save_ref_image]
    }
}
