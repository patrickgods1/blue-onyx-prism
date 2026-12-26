//! The `training` config section: where runs go, which review exports the Train tab offers,
//! and the dataset assembly defaults. Read when a run is queued (every field applies at once);
//! pure data plus validation.

use crate::resources::catalog::TrainFamily;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Folder name of the default training folder under the data root.
pub const DEFAULT_DIR_NAME: &str = "training";
/// The old default `training.epochs`, written out by every save before the per-family
/// recommendations: a stored 50 reads as unset ([`legacy_epochs`]).
pub const LEGACY_DEFAULT_EPOCHS: u32 = 50;
/// Most epochs of a run.
pub const MAX_EPOCHS: u32 = 1000;
/// Default share of frames without objects in the training split.
pub const DEFAULT_NEGATIVE_SHARE: f32 = 0.15;
/// Default share of the review frames held out (by camera + day) for the benchmark.
pub const DEFAULT_HELDOUT_SHARE: f32 = 0.2;
/// Default repeat factor of the review frames when public frames are mixed in.
pub const DEFAULT_OVERSAMPLE: u32 = 3;
/// Most repeats.
pub const MAX_OVERSAMPLE: u32 = 10;
/// Default longest run before it is stopped.
pub const DEFAULT_TIMEOUT_HOURS: u32 = 48;
/// Most hours of a run.
pub const MAX_TIMEOUT_HOURS: u32 = 24 * 14;
/// The Train tab's per-epoch table columns when `metric_columns` is empty.
pub const DEFAULT_METRIC_COLUMNS: [&str; 8] = [
    "map",
    "map50",
    "iou",
    "f1",
    "f2",
    "precision",
    "recall",
    "loss",
];
/// Most columns of the per-epoch table.
pub const MAX_METRIC_COLUMNS: usize = 20;
/// Most data loader workers `training.workers` may force.
pub const MAX_WORKERS: u32 = 32;

/// `training` in the config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainingConfig {
    /// Folder of the training runs (prepared datasets, logs, held-out sets). None =
    /// `<data root>/training`; relative paths resolve against the data root.
    pub dir: Option<PathBuf>,
    /// Review export folders (YOLO layout, see docs/training/export.md) offered on the Train tab
    /// and used by `train run` without `--dataset`.
    pub datasets: Vec<PathBuf>,
    /// Epochs of every run (a cap while early stopping is on); None = the family's
    /// recommendation ([`super::recipe::recommended`]). A stored 50 (the old default every save
    /// wrote) reads as None.
    #[serde(
        deserialize_with = "legacy_epochs",
        skip_serializing_if = "Option::is_none"
    )]
    pub epochs: Option<u32>,
    /// Epochs without improvement before a run stops (0 = off); None = the family's
    /// recommendation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub patience: Option<u32>,
    /// Learning rate of every run (above 0, below 1); None = the family's default
    /// ([`super::recipe::default_lr_label`]). A run's form value wins.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr: Option<f32>,
    /// Learning-rate schedule of every run; None = the family's default. A family that does
    /// not take it trains with its default ([`Self::lr_schedule_for`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr_schedule: Option<super::recipe::LrSchedule>,
    /// Final learning rate as a share of the starting one (0-1); None = the family's default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr_min_factor: Option<f32>,
    /// What every run selects its best epoch and converges on; None = `map`. A run's form value
    /// or `--select-metric` wins ([`Self::select_metric_for`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub select_metric: Option<super::recipe::SelectMetric>,
    /// Share of frames without objects (hard negatives) kept in the training split (0-0.9).
    #[serde(serialize_with = "crate::config::thr::ser_clean")]
    pub negative_share: f32,
    /// Share of the review frames held out by camera + day for the benchmark (0-0.9).
    #[serde(serialize_with = "crate::config::thr::ser_clean")]
    pub heldout_share: f32,
    /// How often a review frame repeats in the training split when public frames are mixed in.
    pub oversample: u32,
    /// A run is stopped after this many hours.
    pub timeout_hours: u32,
    /// Auto-label prompt phrases per class (`{"raccoon": ["raccoon", "trash panda"]}`), replacing
    /// the built-in ones of that class (MM-Grounding-DINO prompts, SigLIP species prompts).
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub synonyms: std::collections::BTreeMap<String, Vec<String>>,
    /// Columns of the Train tab's per-epoch metrics table, in order: metric ids
    /// (`map`, `f2`, ... see `progress::METRICS`) or a trainer's raw metric names. Empty = the
    /// default ([`DEFAULT_METRIC_COLUMNS`]). Applies at once.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub metric_columns: Vec<String>,
    /// The Train tab's and the CLI's default balancing of the training frames
    /// ([`super::dataset::Balance`]); None = off. A run uses what its request says.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub balance: Option<super::dataset::Balance>,
    /// Data loader worker processes of every run; None = automatic (all cores but one, at most 8,
    /// on Windows fewer when the commit or the available RAM cannot hold them:
    /// [`super::workers_for`]). 0 loads the data in the training process (slower, needs the
    /// least memory).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workers: Option<u32>,
    /// Devices the benchmark at the end of a run uses, one after the other (canonical specs:
    /// `ort:cuda:0`, `openvino:gpu.0`, ...). Empty = the one device the model would load on.
    /// Saved from the Train form; a queued run keeps the list it was queued with.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub benchmark_devices: Vec<String>,
    /// Most train / valid frames kept per static spot of those showing nothing but objects at
    /// static spots (a parked car frame after frame; [`super::dataset::Options::static_cap`]);
    /// 0 = off. Default [`DEFAULT_STATIC_CAP`], not written while it is the default (a config
    /// without the key saves without it).
    #[serde(skip_serializing_if = "is_default_static_cap")]
    pub static_cap: usize,
    /// What a train / valid frame with ignore regions (unsure, too small, under the export's size
    /// floor) becomes ([`super::dataset::IgnoreMode`]): `background` (default, not written: the
    /// frame trains with the object unlabelled, a frame of nothing else is left out, validation
    /// never holds one) or `drop-frame` (every such frame left out, as earlier versions did).
    #[serde(skip_serializing_if = "super::dataset::IgnoreMode::is_default")]
    pub ignore: super::dataset::IgnoreMode,
}

/// Default `training.static_cap` ([`super::dataset::PARKED_CAP`]).
pub const DEFAULT_STATIC_CAP: usize = super::dataset::PARKED_CAP;
/// Largest `training.static_cap`.
pub const MAX_STATIC_CAP: usize = 100_000;

fn is_default_static_cap(n: &usize) -> bool {
    *n == DEFAULT_STATIC_CAP
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            dir: None,
            datasets: Vec::new(),
            epochs: None,
            patience: None,
            lr: None,
            lr_schedule: None,
            lr_min_factor: None,
            select_metric: None,
            negative_share: DEFAULT_NEGATIVE_SHARE,
            heldout_share: DEFAULT_HELDOUT_SHARE,
            oversample: DEFAULT_OVERSAMPLE,
            timeout_hours: DEFAULT_TIMEOUT_HOURS,
            synonyms: std::collections::BTreeMap::new(),
            metric_columns: Vec::new(),
            balance: None,
            workers: None,
            benchmark_devices: Vec::new(),
            static_cap: DEFAULT_STATIC_CAP,
            ignore: super::dataset::IgnoreMode::Background,
        }
    }
}

/// Benchmark device specs in canonical form, deduplicated in order; `auto` and unknown specs are
/// refused (the benchmark runs exact devices).
pub fn benchmark_devices(specs: &[impl AsRef<str>]) -> anyhow::Result<Vec<String>> {
    let mut out: Vec<String> = Vec::new();
    for s in specs {
        let s = s.as_ref();
        match crate::backend::spec::parse(s).map_err(|e| anyhow::anyhow!("device '{s}': {e}"))? {
            crate::backend::DeviceSpec::Auto => anyhow::bail!(
                "device 'auto' is not a single device; pick devices, or none for the device the \
                 model would load on"
            ),
            crate::backend::DeviceSpec::Device(d) => {
                let d = d.to_string();
                if !out.contains(&d) {
                    out.push(d);
                }
            }
        }
    }
    Ok(out)
}

impl TrainingConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// The time limit of one queued job (a run, a retry export, an import, an auto-label, an
    /// overlap or quick check): [`Self::timeout_hours`] as a duration.
    pub fn timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(u64::from(self.timeout_hours) * 3600)
    }

    /// [`Self::static_cap`] as the plan takes it ([`super::dataset::Options::static_cap`]): None
    /// when 0 (off).
    pub fn static_cap_option(&self) -> Option<usize> {
        (self.static_cap > 0).then_some(self.static_cap)
    }

    /// The training folder for the data root `root`.
    pub fn dir_in(&self, root: &Path) -> PathBuf {
        match &self.dir {
            Some(d) if d.is_absolute() => d.clone(),
            Some(d) => root.join(d),
            None => root.join(DEFAULT_DIR_NAME),
        }
    }

    /// Epochs of a `family` run: `epochs`, else the family's recommendation.
    pub fn epochs_for(&self, family: TrainFamily) -> u32 {
        self.epochs
            .unwrap_or_else(|| super::recipe::recommended(family).epochs)
    }

    /// Patience of a `family` run: `patience`, else the family's recommendation (at most the
    /// run's epochs).
    pub fn patience_for(&self, family: TrainFamily) -> u32 {
        self.patience
            .unwrap_or_else(|| super::recipe::recommended(family).patience)
            .min(self.epochs_for(family))
    }

    /// `lr_schedule` and `lr_min_factor` for a `family` run: each when the family takes it
    /// ([`super::recipe::lr_schedule_error`]), else None (the family's default), so a stored
    /// choice for one family never fails a run of another.
    pub fn lr_schedule_for(
        &self,
        family: TrainFamily,
    ) -> (Option<super::recipe::LrSchedule>, Option<f32>) {
        use super::recipe::lr_schedule_error;
        let schedule = self
            .lr_schedule
            .filter(|&s| lr_schedule_error(family, Some(s), None).is_none());
        let factor = self
            .lr_min_factor
            .filter(|&f| lr_schedule_error(family, schedule, Some(f)).is_none());
        (schedule, factor)
    }

    /// Fill `r`'s learning-rate settings: each typed value (the form's, the CLI's) wins, else
    /// this config's when `r`'s family takes it ([`Self::lr_schedule_for`]; a stored factor
    /// also has to suit the typed schedule), else None (the family's default).
    pub fn apply_lr(
        &self,
        r: &mut super::recipe::TrainRecipe,
        lr: Option<f32>,
        schedule: Option<super::recipe::LrSchedule>,
        min_factor: Option<f32>,
    ) {
        let (cfg_schedule, _) = self.lr_schedule_for(r.family);
        r.lr = lr.or(self.lr);
        r.lr_schedule = schedule.or(cfg_schedule);
        r.lr_min_factor = min_factor.or_else(|| {
            self.lr_min_factor.filter(|&k| {
                super::recipe::lr_schedule_error(r.family, r.lr_schedule, Some(k)).is_none()
            })
        });
    }

    /// The metric of a run: the typed one (form, CLI), else this config's, else `map`.
    pub fn select_metric_for(
        &self,
        typed: Option<super::recipe::SelectMetric>,
    ) -> super::recipe::SelectMetric {
        typed.or(self.select_metric).unwrap_or_default()
    }

    /// The per-epoch table's columns: `metric_columns`, else the default.
    pub fn effective_metric_columns(&self) -> Vec<String> {
        if self.metric_columns.is_empty() {
            DEFAULT_METRIC_COLUMNS
                .iter()
                .map(|s| s.to_string())
                .collect()
        } else {
            self.metric_columns.clone()
        }
    }

    /// Range-check every field; errors name the key.
    pub fn validate(&self) -> anyhow::Result<()> {
        if let Some(e) = self.epochs
            && !(1..=MAX_EPOCHS).contains(&e)
        {
            anyhow::bail!("training.epochs must be between 1 and {MAX_EPOCHS}, got {e}");
        }
        if let Some(p) = self.patience
            && p > MAX_EPOCHS
        {
            anyhow::bail!("training.patience must be between 0 (off) and {MAX_EPOCHS}, got {p}");
        }
        if let (Some(e), Some(p)) = (self.epochs, self.patience)
            && p > e
        {
            anyhow::bail!("training.patience ({p}) must not exceed training.epochs ({e})");
        }
        if let Some(lr) = self.lr
            && !(lr.is_finite() && lr > 0.0 && lr < 1.0)
        {
            anyhow::bail!("training.lr must be above 0 and below 1 (e.g. 0.0001), got {lr}");
        }
        if let Some(f) = self.lr_min_factor
            && !(f.is_finite() && (0.0..=1.0).contains(&f))
        {
            anyhow::bail!("training.lr_min_factor must be between 0 and 1, got {f}");
        }
        for (key, v) in [
            ("training.negative_share", self.negative_share),
            ("training.heldout_share", self.heldout_share),
        ] {
            if !v.is_finite() || !(0.0..=0.9).contains(&v) {
                anyhow::bail!("{key} must be between 0 and 0.9, got {v}");
            }
        }
        if !(1..=MAX_OVERSAMPLE).contains(&self.oversample) {
            anyhow::bail!(
                "training.oversample must be between 1 and {MAX_OVERSAMPLE}, got {}",
                self.oversample
            );
        }
        if !(1..=MAX_TIMEOUT_HOURS).contains(&self.timeout_hours) {
            anyhow::bail!(
                "training.timeout_hours must be between 1 and {MAX_TIMEOUT_HOURS}, got {}",
                self.timeout_hours
            );
        }
        for d in &self.datasets {
            if d.as_os_str().is_empty() {
                anyhow::bail!("training.datasets has an empty path");
            }
        }
        if self.synonyms.len() > crate::collect::config::MAX_CLASSES {
            anyhow::bail!(
                "training.synonyms has more than {} classes",
                crate::collect::config::MAX_CLASSES
            );
        }
        validate_metric_columns(&self.metric_columns)?;
        if let Some(w) = self.workers
            && w > MAX_WORKERS
        {
            anyhow::bail!("training.workers must be between 0 and {MAX_WORKERS}, got {w}");
        }
        if let Some(b) = &self.balance {
            b.validate().map_err(|e| anyhow::anyhow!("training.{e}"))?;
        }
        if self.static_cap > MAX_STATIC_CAP {
            anyhow::bail!(
                "training.static_cap must be between 0 (off) and {MAX_STATIC_CAP}, got {}",
                self.static_cap
            );
        }
        for (class, phrases) in &self.synonyms {
            let ok = |s: &str| {
                !s.trim().is_empty()
                    && s.chars().count() <= crate::collect::config::MAX_CLASS_LEN
                    && !s.chars().any(|c| c.is_control() || c == '.')
            };
            if !ok(class) || phrases.len() > 16 || !phrases.iter().all(|p| ok(p)) {
                anyhow::bail!(
                    "training.synonyms.{class}: give at most 16 phrases of 1 to {} characters \
                     without periods",
                    crate::collect::config::MAX_CLASS_LEN
                );
            }
        }
        Ok(())
    }
}

/// `training.epochs`, with the legacy rule: 50 (the old default every save wrote) = None.
fn legacy_epochs<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<u32>, D::Error> {
    Ok(Option::<u32>::deserialize(d)?.filter(|&e| e != LEGACY_DEFAULT_EPOCHS))
}

/// Check a `metric_columns` list: at most [`MAX_METRIC_COLUMNS`] distinct names of 1 to
/// [`super::progress::MAX_METRIC_KEY`] characters without control characters (a known metric id
/// or a trainer's raw metric name).
pub fn validate_metric_columns(cols: &[String]) -> anyhow::Result<()> {
    if cols.len() > MAX_METRIC_COLUMNS {
        anyhow::bail!(
            "training.metric_columns has {} entries; choose at most {MAX_METRIC_COLUMNS}",
            cols.len()
        );
    }
    let max = super::progress::MAX_METRIC_KEY;
    for (i, c) in cols.iter().enumerate() {
        if c.trim().is_empty() || c.trim() != c {
            anyhow::bail!(
                "training.metric_columns has an empty name or one with surrounding spaces"
            );
        }
        if c.chars().count() > max || c.chars().any(char::is_control) {
            anyhow::bail!(
                "training.metric_columns: '{}' is not a metric name (1 to {max} characters, \
                 no control characters)",
                c.escape_debug()
            );
        }
        if cols.iter().take(i).any(|x| x == c) {
            anyhow::bail!("training.metric_columns lists '{c}' twice");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
