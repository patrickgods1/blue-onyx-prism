//! What each command may load, start and write: its class for the load guard ([`command_class`]), the
//! folders it changes for the check of a run as root ([`command_writes`]), and, before an elevated run,
//! the config and the folders that are checked ([`preflight_config`], [`guard_preflight`]).

use super::args::{Cli, Command, absolutize};
use super::resolve::merge_runtime_dirs;
use super::root_run::{Place, Writes};
use crate::config::Config;
use anyhow::Result;
use std::path::{Path, PathBuf};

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

/// What a command changes, for the check of a run as root ([`super::check_root_run`]): which folders it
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
            // The record's own install folder is asked once it is read ([`super::check_root_folder`]).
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
/// `--onnxruntime-dir` on top, as its run merges them ([`super::resolve_config`]; nothing is written),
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
