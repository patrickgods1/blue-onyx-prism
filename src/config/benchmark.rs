//! The benchmark's defaults (`benchmark` in the config file): datasets, goal and the burst test.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use super::check_range;

/// A benchmark dataset: a built-in set id (`coco-cctv`), `sample` (the embedded image),
/// `dir:<path>`, or a directory object with optional ground truth and display name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DatasetRef {
    Id(String),
    Dir {
        dir: PathBuf,
        /// COCO JSON file or YOLO labels directory (default: found in `dir`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gt: Option<PathBuf>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
}

impl DatasetRef {
    /// The directory of a `dir:<path>` id or a directory object.
    pub fn dir(&self) -> Option<(PathBuf, Option<PathBuf>, Option<String>)> {
        match self {
            DatasetRef::Id(s) => s
                .trim()
                .strip_prefix(crate::benchmark::images::DIR_PREFIX)
                .map(|d| (PathBuf::from(d.trim()), None, None)),
            DatasetRef::Dir { dir, gt, name } => Some((dir.clone(), gt.clone(), name.clone())),
        }
    }

    /// Display / CLI form: the id, or `dir:<path>`.
    pub fn label(&self) -> String {
        match self {
            DatasetRef::Id(s) => s.trim().to_string(),
            DatasetRef::Dir { dir, name, .. } => match name {
                Some(n) if !n.trim().is_empty() => n.trim().to_string(),
                _ => format!("{}{}", crate::benchmark::images::DIR_PREFIX, dir.display()),
            },
        }
    }
}

/// Benchmark defaults (`benchmark` in the config file). Old config files without it get these
/// defaults.
///
/// `remote = "Self"`: the derives become the inherent `BenchmarkConfig::serialize` /
/// `BenchmarkConfig::deserialize`, wrapped by the trait impls below: a file without `goal` takes
/// it from `threshold_objective` / `accuracy_metric` ([`crate::benchmark::eval::Goal::from_legacy`]),
/// and both legacy keys are written from the goal ([`crate::benchmark::eval::Goal::legacy`]) so
/// an older binary reading the file keeps working; `goal` wins when both are present.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, remote = "Self")]
pub struct BenchmarkConfig {
    /// Datasets to run on (see [`DatasetRef`]). Default: the three built-in sets.
    pub datasets: Vec<DatasetRef>,
    /// Images per dataset, evenly spread (0 = all).
    pub max_images_per_dataset: usize,
    /// Device specs. Empty: the Benchmark page ticks, and a service run uses, the devices the
    /// models run on; `benchmark --all-devices` takes it as every runnable option.
    pub devices: Vec<String>,
    /// Model names; empty = the enabled models whose files are present.
    pub models: Vec<String>,
    /// Untimed warm-up iterations per model and device.
    pub warmup: usize,
    /// Timed runs per image.
    pub repeat_per_image: usize,
    /// Model whose detections are the pseudo ground truth of datasets without ground truth;
    /// None = the most accurate installed model.
    pub reference_model: Option<String>,
    /// Accuracy vs speed weights of the overall grade.
    pub weights: crate::benchmark::grade::Weights,
    /// Download the selected built-in datasets when a run starts (large ones still need
    /// `allow_large_downloads`).
    pub auto_download_datasets: bool,
    /// What Compare ranks by and Tune picks the confidence for ([`crate::benchmark::eval::goal`]):
    /// `optimize_for` (a threshold objective or `ap50` / `ap50_95` / `roc_auc` / `grade`),
    /// `tune_for` (the objective of a rank-only goal), `classes` (counted classes, [] = every
    /// scored class the set labels) and `speed_budget_ms` (null = none).
    pub goal: crate::benchmark::eval::Goal,
    /// Written from `goal` (its tuning objective) for older binaries; read only from files
    /// without `goal`.
    /// What the best confidence threshold optimizes: `f1` (default), `f2` (favor recall), `f05`
    /// (favor precision), `precision:<p>` (highest recall with precision >= p), `recall:<r>`,
    /// `recall_at_fa:<N>` (highest recall with at most N false alerts per 100 empty frames),
    /// `youden` (frame-level TPR - FPR, one sample per frame) or `fpr:<x>` (highest frame TPR
    /// with frame FPR <= x).
    pub threshold_objective: crate::benchmark::threshold::Objective,
    /// What the accuracy grade, the ranking and the device recommendation use: `ap50` (default,
    /// box-level AP@0.5 with small-object recall) or `roc_auc` (macro frame-level ROC AUC).
    pub accuracy_metric: crate::benchmark::grade::AccuracyMetric,
    /// Run benchmarks of CPU devices at below-normal process priority so the desktop stays
    /// responsive; GPU devices keep the normal priority (Windows: the whole process while a CPU
    /// device runs, restored before a GPU device and after the run; CLI on Unix: nice 10 for a
    /// CPU-only run). Applies at once.
    pub low_priority: bool,
    /// Benchmark each model "as served" (`benchmark --served`): with its live serving settings
    /// (enhancement, filter rules, night threshold, night model, verifier), results named
    /// `<model>+served` beside the bare ones ([`crate::benchmark::variant`]). Default false:
    /// the bare model.
    pub served: bool,
    /// The burst test ([`crate::benchmark::burst`]): after each model x device's timed run, a
    /// temporary worker of the serving code gets `cameras` triggers at once, each sending
    /// `images` frames `interval_ms` apart (open loop). Off by default: it adds 10 s to a minute
    /// per combo (more when the queue backs up) and loads the device like a busy Blue Iris.
    pub burst: BurstConfig,
}

/// `benchmark.burst`: the burst test's switch and load ([`crate::benchmark::burst`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BurstConfig {
    /// Run the burst test (default false).
    pub enabled: bool,
    /// Cameras that trigger at the same moment ([`BURST_CAMERAS`]).
    pub cameras: usize,
    /// Images each camera sends per trigger ([`BURST_IMAGES`]).
    pub images: usize,
    /// Time between one camera's images, ms ([`BURST_INTERVAL_MS`]).
    pub interval_ms: u64,
}

/// Accepted range of `benchmark.burst.cameras`.
pub const BURST_CAMERAS: (usize, usize) = (1, 32);
/// Accepted range of `benchmark.burst.images`.
pub const BURST_IMAGES: (usize, usize) = (1, 20);
/// Accepted range of `benchmark.burst.interval_ms`.
pub const BURST_INTERVAL_MS: (u64, u64) = (50, 5000);

impl Default for BurstConfig {
    /// 8 cameras x 4 images, 500 ms apart: inside the 5-10 cameras x 3-5 images a Blue Iris
    /// trigger of a typical install sends (1 + "real-time images").
    fn default() -> Self {
        Self {
            enabled: false,
            cameras: 8,
            images: 4,
            interval_ms: 500,
        }
    }
}

impl BurstConfig {
    /// Range-check the load (the switch is free); errors name the key.
    pub fn validate(&self) -> Result<()> {
        check_range(
            "benchmark.burst.cameras",
            self.cameras,
            BURST_CAMERAS.0,
            BURST_CAMERAS.1,
        )?;
        check_range(
            "benchmark.burst.images",
            self.images,
            BURST_IMAGES.0,
            BURST_IMAGES.1,
        )?;
        check_range(
            "benchmark.burst.interval_ms",
            self.interval_ms,
            BURST_INTERVAL_MS.0,
            BURST_INTERVAL_MS.1,
        )
    }

    /// "8 cameras x 4 images, 500 ms apart".
    pub fn describe(&self) -> String {
        format!(
            "{} camera{} x {} image{}, {} ms apart",
            self.cameras,
            if self.cameras == 1 { "" } else { "s" },
            self.images,
            if self.images == 1 { "" } else { "s" },
            self.interval_ms
        )
    }
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            datasets: crate::benchmark::images::DEFAULT_SET_IDS
                .iter()
                .map(|s| DatasetRef::Id(s.to_string()))
                .collect(),
            max_images_per_dataset: 0,
            devices: Vec::new(),
            models: Vec::new(),
            warmup: 3,
            repeat_per_image: 1,
            reference_model: None,
            weights: Default::default(),
            auto_download_datasets: true,
            goal: Default::default(),
            threshold_objective: Default::default(),
            accuracy_metric: Default::default(),
            low_priority: true,
            served: false,
            burst: BurstConfig::default(),
        }
    }
}

impl BenchmarkConfig {
    /// Write `threshold_objective` / `accuracy_metric` from the goal.
    pub fn sync_legacy(&mut self) {
        (self.threshold_objective, self.accuracy_metric) = self.goal.legacy();
    }

    /// What an older form or flag sets: a changed objective / metric pair becomes the goal
    /// (keeping its classes and budget); the pair the goal already writes leaves it alone.
    pub fn set_legacy(
        &mut self,
        objective: crate::benchmark::threshold::Objective,
        metric: crate::benchmark::grade::AccuracyMetric,
    ) {
        let (o, m) = self.goal.legacy();
        self.goal = self.goal.with_legacy(
            (objective != o).then_some(objective),
            (metric != m).then_some(metric),
        );
        self.sync_legacy();
    }

    /// Set the goal (the legacy keys follow).
    pub fn set_goal(&mut self, goal: crate::benchmark::eval::Goal) {
        self.goal = goal;
        self.sync_legacy();
    }
}

impl Serialize for BenchmarkConfig {
    /// The legacy keys are written from the goal, in spellings release 0.2.0 parses
    /// ([`crate::benchmark::threshold::Objective::for_previous_release`]): an objective it does
    /// not know would make it refuse the whole config file.
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        let mut c = self.clone();
        c.sync_legacy();
        c.threshold_objective = c.threshold_objective.for_previous_release();
        BenchmarkConfig::serialize(&c, s)
    }
}

impl<'de> Deserialize<'de> for BenchmarkConfig {
    /// The derived fields (the goal read on its own); then the goal: `goal` when it parses and
    /// validates, else (absent, or with a warning: an unknown `optimize_for`, a bad budget, a
    /// target no finite set can show) the goal of the legacy keys
    /// ([`crate::benchmark::eval::Goal::from_legacy`], the default goal when that one does not
    /// validate either): a goal never stops the service from starting. The legacy keys are then
    /// written from the goal.
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use crate::benchmark::eval::Goal;
        use serde::de::Error;
        let mut v = serde_json::Value::deserialize(d)?;
        let goal = v
            .as_object_mut()
            .and_then(|o| o.remove("goal"))
            .filter(|g| !g.is_null());
        let mut c = BenchmarkConfig::deserialize(v).map_err(D::Error::custom)?;
        let legacy = Goal::from_legacy(c.threshold_objective, c.accuracy_metric);
        let legacy = match legacy.validate() {
            Ok(()) => legacy,
            Err(e) => {
                tracing::warn!(
                    "benchmark.threshold_objective: {e}; the benchmark goal is the default ({})",
                    Goal::default().describe()
                );
                Goal::default()
            }
        };
        c.goal = match goal.map(|g| {
            serde_json::from_value::<Goal>(g)
                .map_err(|e| e.to_string())
                .and_then(|g| g.validate().map(|()| g))
        }) {
            None => legacy,
            Some(Ok(g)) => g,
            Some(Err(e)) => {
                tracing::warn!(
                    "benchmark.goal is not used: {e}. The benchmark goal is {} (from \
                     threshold_objective / accuracy_metric) until the goal is set again on the \
                     Benchmark page",
                    legacy.describe()
                );
                legacy
            }
        };
        c.sync_legacy();
        Ok(c)
    }
}
