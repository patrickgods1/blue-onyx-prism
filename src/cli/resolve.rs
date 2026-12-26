//! The config a start runs with: the file with the command line's options over it, written back without
//! the one-off flags ([`resolve_config`]), the default model of a config that has none
//! ([`seed_default_model`]), and the warnings a start logs about it ([`log_startup_warnings`]).

use super::args::Cli;
use super::shown;
use crate::config::{Config, ModelConfig};
use crate::model::ModelFamilyKind;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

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

/// `--openvino-dir` and `--onnxruntime-dir` onto `config` (the server's run, [`merge_cli`], and
/// its preflight, [`super::preflight_config`]).
pub(super) fn merge_runtime_dirs(config: &mut Config, cli: &Cli) {
    if let Some(v) = &cli.openvino_dir {
        config.openvino_dir = Some(v.clone());
    }
    if let Some(v) = &cli.onnxruntime_dir {
        config.onnxruntime_dir = Some(v.clone());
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

/// How many values a load of the config file at `path` moves because the file is of an older
/// format ([`crate::config::format_moves`]; [`Config::load`] logs them). 0 without a file.
pub(super) fn format_moves_at(path: &Path) -> usize {
    std::fs::read_to_string(path)
        .map(|t| crate::config::format_moves(t.strip_prefix('\u{feff}').unwrap_or(&t)).len())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests;
