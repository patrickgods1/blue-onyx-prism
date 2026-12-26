//! The service's config file: its path from the service's arguments ([`service_config_arg`]), the
//! defaults a new one gets ([`service_default_config`]), and loading it, with the values of an older
//! format written back once ([`for_service_at`]).

use super::resolve::seed_default_model;
use crate::config::{Config, LogLevel};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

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
pub(super) fn format_moves_at(path: &Path) -> usize {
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

#[cfg(test)]
mod tests;
