//! The config file: its name, reading it ([`Config::load`]) and writing it ([`Config::save`]), the
//! command-line switches that are never written to it, and the model a config without one starts
//! with.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use super::{
    CONFIG_FORMAT, Config, ModelConfig, log_format_moves, log_unknown_keys, newer_format_error,
    unknown_keys,
};
use crate::model::ModelFamilyKind;

pub const CONFIG_FILE: &str = "blue_onyx_prism_config.json";
pub const SERVICE_CONFIG_FILE: &str = "blue_onyx_prism_config_service.json";
/// Config file names used before the project was renamed from Blue Onyx OpenVINO.
pub(super) const LEGACY_CONFIG_FILE: &str = "blue_onyx_openvino_config.json";
const LEGACY_SERVICE_CONFIG_FILE: &str = "blue_onyx_openvino_config_service.json";

/// The error of a config file that the system does not let us read.
fn unreadable_config(path: &Path, e: &std::io::Error) -> anyhow::Error {
    let how = match crate::cli::shown::if_refused(e) {
        how if how.is_empty() => "; check the file, or pass --config <another file>".to_string(),
        how => how,
    };
    anyhow::anyhow!(
        "could not read the config file {} ({e}){how}",
        path.display()
    )
}

/// Rename `dir/legacy` to `dir/current` when only the legacy file exists. Returns the path to use.
pub(super) fn migrate_legacy(dir: &Path, current: &str, legacy: &str) -> PathBuf {
    let path = dir.join(current);
    let old = dir.join(legacy);
    if !path.exists() && old.is_file() {
        // Logged through `logbuf::early`: this runs before logging is set up (CO-11).
        match std::fs::rename(&old, &path) {
            Ok(()) => crate::logbuf::early(
                tracing::Level::INFO,
                format!(
                    "renamed the config file {} -> {} (the project's old name); nothing to do",
                    old.display(),
                    path.display()
                ),
            ),
            Err(e) => {
                crate::logbuf::early(
                    tracing::Level::WARN,
                    format!(
                        "could not rename the config file {} to {}: {e}. The folder is probably \
                         read-only for this account; the old file is used as is (rename it by \
                         hand to silence this warning)",
                        old.display(),
                        path.display()
                    ),
                );
                return old;
            }
        }
    }
    path
}

impl Config {
    /// The config in the file at `path`, normalized and valid. What is wrong with a file that cannot
    /// be used is said by the check the running service makes too (`config_store::judge`).
    pub fn load(path: &Path) -> Result<Self> {
        use crate::config_store::Problem;
        let bytes = std::fs::read(path).map_err(|e| unreadable_config(path, &e))?;
        let (config, text) = match crate::config_store::judge(&bytes) {
            Ok(read) => read,
            Err(Problem::LaterFormat(found)) => {
                return Err(newer_format_error(found))
                    .with_context(|| format!("the config file {} is not loaded", path.display()));
            }
            Err(Problem::Refused(why) | Problem::Unreadable(why)) => {
                return Err(anyhow::Error::msg(why)).with_context(|| {
                    format!(
                        "the config file {} cannot be used (most likely a hand edit); fix the \
                         place named here, delete that setting to use its default, or restore a \
                         backup",
                        path.display()
                    )
                });
            }
        };
        log_format_moves(path, text);
        log_unknown_keys(path, unknown_keys(text).as_ref());
        Ok(config)
    }

    /// The config in the file at `path` ([`Self::load`]), or the default config when there is no
    /// such file: what every command that edits the config starts from. A file that cannot be
    /// used is an error that says what to do (fix it, or pass another file), never the default
    /// config (which a save would write over the user's file).
    pub fn load_or_default(path: &Path) -> Result<Self> {
        Ok(Self::load_if_there(path)?.unwrap_or_default())
    }

    /// [`Self::load_or_default`], `None` when there is no such file. A file this account may not
    /// look for (a service's folder is closed to others) is an error, never "not there": the
    /// command would answer for the default config.
    pub fn load_if_there(path: &Path) -> Result<Option<Self>> {
        let there = path.try_exists().map_err(|e| unreadable_config(path, &e))?;
        there
            .then(|| {
                Self::load(path).context("fix the config file, or pass --config <another file>")
            })
            .transpose()
    }

    /// The switches a command-line flag turns on for one run only (`force_cpu`,
    /// `save_ref_image`): every write of a config that may hold such a flag has to put the file's
    /// values back ([`Self::set_one_off_flags`]).
    pub fn one_off_flags(&self) -> [bool; 2] {
        [self.force_cpu, self.save_ref_image]
    }

    /// Set the switches of [`Self::one_off_flags`], in that order.
    pub fn set_one_off_flags(&mut self, [cpu, image]: [bool; 2]) {
        self.force_cpu = cpu;
        self.save_ref_image = image;
    }

    /// Switch on those of [`Self::one_off_flags`] that the command line has (`typed`); the others
    /// stay as they are.
    pub fn add_one_off_flags(&mut self, typed: [bool; 2]) {
        let mut flags = self.one_off_flags();
        for (flag, typed) in flags.iter_mut().zip(typed) {
            *flag |= typed;
        }
        self.set_one_off_flags(flags);
    }

    /// The config in the file at `path`, parsed only (nothing is logged or checked), for what a
    /// writer has to keep from it. `None`: no such file, or not a config.
    pub fn parse_file(path: &Path) -> Option<Self> {
        let bytes = std::fs::read(path).ok()?;
        serde_json::from_slice(crate::config_store::without_bom(&bytes)).ok()
    }

    /// Give a config without any model the default catalog model ([`DEFAULT_MODEL_NAME`],
    /// `<models_dir>/IPcam-general.onnx`, YOLOv5), so a first start serves the web UI and
    /// `auto_download` fetches the file (CO-05). Returns the name of the added model, or None
    /// when the config already has models.
    pub fn seed_default_model(&mut self) -> Option<String> {
        if !self.models.is_empty() {
            return None;
        }
        let family = crate::download::find(DEFAULT_MODEL_NAME)
            .and_then(|r| match r.provides {
                crate::resources::catalog::Provides::Model { family, .. } => Some(family),
                _ => None,
            })
            .unwrap_or(ModelFamilyKind::Yolo5);
        self.models.push(ModelConfig {
            name: Some(DEFAULT_MODEL_NAME.to_string()),
            path: self.models_dir.join(format!("{DEFAULT_MODEL_NAME}.onnx")),
            family,
            ..Default::default()
        });
        Some(DEFAULT_MODEL_NAME.to_string())
    }

    /// The text [`Self::save`] writes: pretty JSON with every model entry named
    /// ([`ModelConfig::effective_name`]).
    pub fn saved_text(&self) -> Result<String> {
        let mut named = self.clone();
        named.format = CONFIG_FORMAT;
        named.fill_model_names();
        Ok(serde_json::to_string_pretty(&named)?)
    }

    /// Write the config as pretty JSON ([`Self::saved_text`]), atomically
    /// ([`crate::fsx::write_atomic`]): the text goes to a temporary file of its own in the
    /// same directory (`.<name>.<uuid>.tmp`, so two processes saving at once never write into
    /// one file), keeps the existing file's permissions (an installer's `chmod 0640` stays), is
    /// flushed to disk, then renamed over `path`, retried for up to a second while Windows
    /// reports the file in use (an antivirus or indexer). A crash or a full disk leaves the
    /// previous file intact; on failure the temp file is removed.
    pub fn save(&self, path: &Path) -> Result<()> {
        let text = self.saved_text()?;
        crate::fsx::write_atomic(path, text.as_bytes())
            .with_context(|| format!("writing config {}", path.display()))
    }

    /// `<exe_dir>/blue_onyx_prism_config.json`, adopting a pre-rename config file if present.
    pub fn default_config_path() -> PathBuf {
        migrate_legacy(&crate::exe_dir(), CONFIG_FILE, LEGACY_CONFIG_FILE)
    }

    pub fn service_config_path() -> PathBuf {
        migrate_legacy(
            &crate::exe_dir(),
            SERVICE_CONFIG_FILE,
            LEGACY_SERVICE_CONFIG_FILE,
        )
    }
}

/// Catalog model a config without models starts with ([`Config::seed_default_model`]).
pub const DEFAULT_MODEL_NAME: &str = "IPcam-general";
