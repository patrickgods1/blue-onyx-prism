//! What a check is asked for: the folds and epochs, which reviewed frames ([`RefineFrames`]), the
//! closer look and the quick check's model ([`RefineRequest`]), with their bounds and defaults.

use crate::collect::labels::export::ExportFrame;
use crate::config::Config;
use crate::resources::export::train::TrainPaths;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// Default number of folds: each model trains on three quarters of the camera days.
pub const DEFAULT_FOLDS: usize = 4;
/// Folds allowed (more train longer for a small gain in training data).
pub const FOLDS: std::ops::RangeInclusive<usize> = 2..=8;
/// Default epochs of a fold model: enough for a short fine-tune to find the common objects.
pub const DEFAULT_EPOCHS: u32 = 8;
/// Epochs allowed per fold model.
pub const EPOCHS: std::ops::RangeInclusive<u32> = 1..=50;

/// Which reviewed frames a check looks at (`--frames "scene=ir,camera=patio"`): every reviewed
/// frame of the folder under review by default. A scene or camera narrows the whole check: the
/// fold models train on those frames only.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefineFrames {
    /// `day`, `night`, `ir`; empty = every scene.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scenes: Vec<String>,
    /// Camera folder names; empty = every camera.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cameras: Vec<String>,
}

impl RefineFrames {
    /// `scene=ir,camera=patio,camera=front` (a key may repeat; empty = every frame).
    pub fn parse(filter: &str) -> Result<Self> {
        let mut out = Self::default();
        for part in filter.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let Some((k, v)) = part.split_once('=') else {
                bail!(
                    "'{part}' in --frames is not key=value; use scene=<day|night|ir> or \
                     camera=<name>, comma-separated"
                );
            };
            let v = v.trim();
            match k.trim() {
                "scene" => {
                    if !crate::collect::layout::SCENES.contains(&v) {
                        bail!("scene '{v}' in --frames is not day, night or ir");
                    }
                    out.scenes.push(v.to_string());
                }
                "camera" if !v.is_empty() => out.cameras.push(v.to_string()),
                "camera" => bail!("camera= in --frames needs a camera folder name"),
                other => bail!(
                    "'{other}' in --frames is not a filter of the refine check; use scene= or \
                     camera= (every reviewed frame by default)"
                ),
            }
        }
        out.scenes.sort();
        out.scenes.dedup();
        out.cameras.sort();
        out.cameras.dedup();
        Ok(out)
    }

    /// Whether `f` is in the filter.
    pub fn keeps(&self, f: &ExportFrame) -> bool {
        (self.scenes.is_empty() || self.scenes.contains(&f.rel.scene))
            && (self.cameras.is_empty() || self.cameras.contains(&f.rel.camera))
    }

    /// `all reviewed frames`, `scene ir, camera patio`.
    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if !self.scenes.is_empty() {
            parts.push(format!("scene {}", self.scenes.join("+")));
        }
        if !self.cameras.is_empty() {
            parts.push(format!("camera {}", self.cameras.join("+")));
        }
        if parts.is_empty() {
            "all reviewed frames".into()
        } else {
            format!("reviewed frames of {}", parts.join(", "))
        }
    }
}

/// What to check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefineRequest {
    /// Folds ([`FOLDS`]); lowered to the number of camera days when there are fewer.
    #[serde(default = "default_folds")]
    pub folds: usize,
    /// Epochs of each fold model ([`EPOCHS`]); every epoch runs (no early stopping).
    #[serde(default = "default_epochs")]
    pub epochs: u32,
    #[serde(default)]
    pub frames: RefineFrames,
    /// GPU (`cuda:N` of [`crate::training::capability::Capability::cuda_options`]; None = the
    /// automatic pick).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<String>,
    /// Downloads over the large-download limit are allowed (the training environment, the base
    /// weights).
    #[serde(default)]
    pub allow_large: bool,
    /// A closer look at the loose labels after the last fold ([`super::tighten`]), proposing
    /// better-fitting boxes. None: on when RF-DETR L's weights are downloaded
    /// ([`tighten_weights_ready`]), else off with a warning; `Some(true)` asks for it (the weights
    /// downloaded with the check like the overlap check's), `Some(false)` never. A planned job
    /// holds the answer ([`super::plan_refine`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tighten: Option<bool>,
    /// A quick check with this configured model ([`super::quick`]): it judges the reviewed frames it
    /// never trained or validated on, and nothing trains (`folds` and `epochs` are not used). None:
    /// the fold check.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Start even when the memory commit check would refuse ([`crate::training::commit::gate`]):
    /// "Start anyway" / `--ignore-memory-check`. Kept with the queued job, never in the config.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ignore_memory_check: bool,
}

/// Longest model name a request may carry (a config name; more is no name of the config).
pub const MAX_MODEL_NAME: usize = 255;

fn default_folds() -> usize {
    DEFAULT_FOLDS
}

fn default_epochs() -> u32 {
    DEFAULT_EPOCHS
}

impl Default for RefineRequest {
    fn default() -> Self {
        Self {
            folds: DEFAULT_FOLDS,
            epochs: DEFAULT_EPOCHS,
            frames: RefineFrames::default(),
            gpu: None,
            allow_large: false,
            tighten: None,
            model: None,
            ignore_memory_check: false,
        }
    }
}

/// Whether the closer look's weights (RF-DETR L, the overlap check's model) are on disk: then a
/// check looks closer at its loose labels unless told not to.
pub fn tighten_weights_ready(config: &Config) -> bool {
    let paths = TrainPaths::for_config(config);
    crate::training::overlaps::rfdetr_weights(&paths)
        .is_ok_and(|w| super::super::pyenv::missing_bytes(&[w]) == 0)
}

/// Whether a check of `request` on `config` looks closer at its loose labels: the request's
/// answer, else [`tighten_weights_ready`].
pub fn tighten_on(config: &Config, request: &RefineRequest) -> bool {
    request
        .tighten
        .unwrap_or_else(|| tighten_weights_ready(config))
}

impl RefineRequest {
    /// The bounds of every field.
    pub fn validate(&self) -> Result<()> {
        if !FOLDS.contains(&self.folds) {
            bail!(
                "folds must be between {} and {}, got {}",
                FOLDS.start(),
                FOLDS.end(),
                self.folds
            );
        }
        if !EPOCHS.contains(&self.epochs) {
            bail!(
                "epochs must be between {} and {}, got {}",
                EPOCHS.start(),
                EPOCHS.end(),
                self.epochs
            );
        }
        if let Some(m) = &self.model {
            let m = m.trim();
            if m.is_empty() {
                bail!("the quick check needs the name of a configured model");
            }
            if m.len() > MAX_MODEL_NAME || m.chars().any(char::is_control) {
                bail!(
                    "a model name is up to {MAX_MODEL_NAME} characters, without control characters"
                );
            }
        }
        Ok(())
    }

    /// The quick check's model, trimmed; None for the fold check.
    pub fn quick_model(&self) -> Option<&str> {
        self.model.as_deref().map(str::trim)
    }
}
