//! Command line, config resolution and logging setup.
//!
//! Its parts, all reached through this module (`cli::...`):
//! - `args`: [`Cli`] and every [`Command`] with its options (their doc comments are the help text);
//! - `access`: what a command may load, start and write, and the config its preflight reads;
//! - `entry`: what both programs do before and after a command;
//! - `root_run`: the check of a run as root;
//! - `resolve`: the config a start runs with: the file, the options over it, the default model, the
//!   warnings about it;
//! - `service_config`: the service's config file: where it is, and what a new one holds;
//! - `logging`: the global subscriber, its level at runtime, the flush at the end;
//! - `log_files`: the daily log files;
//! - [`shown`]: the commands a person is told to run.

mod access;
mod args;
mod entry;
pub(crate) mod log_files;
mod logging;
mod resolve;
mod root_run;
mod service_config;
pub mod shown;

pub use access::{command_class, command_writes, config_arg, guard_preflight, preflight_config};
pub(crate) use args::family_parser;
pub use args::{Cli, Command, ServiceCommand, UserCommand, long_version_str};
pub use entry::start;
pub use logging::{
    ExtraLogLayer, LogBase, LogReloadHandle, MAX_LOG_ERROR_RESERVE_BYTES, MAX_LOG_FILE_BYTES,
    MAX_LOG_FILES, MAX_LOG_TOTAL_BYTES, file_log_capped, flush_logs, init_logging,
    init_logging_opts, init_logging_with,
};
pub use resolve::{
    blocking_thresholds, log_startup_warnings, resolve_config, retired_remote_admin_warning,
    seed_default_model,
};
pub use root_run::{
    Place, RootRun, Writes, check as check_root_run, check_folder as check_root_folder,
};
pub use service_config::{
    SERVICE_CONFIG_FLAG, SERVICE_LOG_DIR, for_service, for_service_at, service_config_arg,
    service_config_path_from_args, service_default_config,
};

#[cfg(test)]
mod tests;
