//! Benchmark results: per-device agreement with the CPU reference (image by image over the
//! images both ran, the mean per-image share of matched objects; "not checked" without a CPU
//! reference, B7), the recommended device per model (only a device that agrees, or the one
//! device of a run without a reference), what a run shared the machine with
//! ([`shared_load_text`]), and the persisted `benchmark.json` (the latest run of every model,
//! next to the config file) that the CLI and the web UI both read and write.
//!
//! A load-modify-save of `benchmark.json`, its history and its stored predictions goes through
//! [`load_or_move_aside`] ([`crate::json_aside`]'s policy, tag `bad`): a file that cannot be read
//! is refused and left alone, one that does not parse is set aside as `<name>.bad-<time>`, and
//! one whose entries were dropped is first copied aside whole, so a save never loses them.
//!
//! This file has the file's struct ([`BenchmarkResults`]): loading, merging and saving it, and what
//! is asked of all its models. The parts, their items re-exported here:
//!
//! - `agreement`: a device's detections against the CPU reference's ([`Agreement`], [`Verdict`]).
//! - `results`: one device's run ([`DeviceResult`]) and one model's sweep ([`ModelResult`]), with
//!   the sentences on a run's load and first load.
//! - `hardware`: the machine and the runtime versions of a run ([`HardwareSummary`],
//!   [`RuntimeVersions`]).
//! - `images`: the datasets as recorded ([`ImageSetInfo`], [`ImageInfo`]).
//! - `rank`: the rows of the cross-model ranking ([`RankRow`]).
//! - `recommend`: the recommended device and the measured `auto` order.
//! - `load`: reading a benchmark store without losing what does not load
//!   ([`load_or_move_aside`]).

use super::grade::{AccuracyMetric, Grades, Weights};
use super::images::ImageSet;
use crate::backend::detect::HardwareInfo;
use crate::backend::spec::Device;
use crate::config::{Config, ModelConfig};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

mod agreement;
mod hardware;
mod images;
mod load;
mod rank;
mod recommend;
mod results;
#[cfg(test)]
pub(crate) mod test_support;

#[cfg(test)]
pub(crate) use agreement::agreement;
pub use agreement::{Agreement, Verdict};
pub(crate) use agreement::{paired_comparison, run_agreement};
pub use hardware::{HardwareSummary, RuntimeVersions};
pub use images::{ImageInfo, ImageSetInfo, upsert_sets};
pub(super) use load::entry_name;
#[cfg(test)]
pub(crate) use load::load_or_move_aside_with;
pub(crate) use load::{
    ASIDE_TAG, Load, is_unreadable, load_or_move_aside, parse_lenient, read_if_exists, unreadable,
};
use rank::ranked;
pub use rank::{RankRow, best_text, follow_order};
pub use recommend::{ACCURACY_TIE, Recommendation, auto_orders, recommend, speed_order};
pub use results::{
    DeviceResult, LeftOut, ModelResult, SHOWN_DECODE_PCT, ServedSettings, first_load_text,
    shared_load_text,
};

/// File name of the persisted results, in the config file's directory.
pub(crate) const RESULTS_FILE: &str = "benchmark.json";
/// Devices within this fraction of the fastest total p50 count as equally fast (timing noise);
/// among them the configured device is kept.
pub(crate) const NOISE_MARGIN: f64 = 0.05;

/// `benchmark.json` beside `config_path`.
pub fn results_path(config_path: &Path) -> PathBuf {
    config_path
        .parent()
        .map(|d| d.join(RESULTS_FILE))
        .unwrap_or_else(|| PathBuf::from(RESULTS_FILE))
}

/// The persisted results file: the latest sweep of every benchmarked model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkResults {
    /// Blue Onyx Prism version that wrote the file.
    #[serde(default)]
    pub version: String,
    /// RFC 3339 time of the last update.
    #[serde(default)]
    pub timestamp: String,
    #[serde(default)]
    pub hardware: HardwareSummary,
    #[serde(default)]
    pub runtimes: RuntimeVersions,
    #[serde(default)]
    pub models: Vec<ModelResult>,
    /// Datasets the models were run on (images, tags, ground truth).
    #[serde(default)]
    pub image_sets: Vec<ImageSetInfo>,
}

fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

impl BenchmarkResults {
    pub fn new(
        hardware: HardwareSummary,
        runtimes: RuntimeVersions,
        models: Vec<ModelResult>,
    ) -> Self {
        Self {
            version: crate::VERSION.to_string(),
            timestamp: now(),
            hardware,
            runtimes,
            models,
            image_sets: Vec::new(),
        }
    }

    /// The results with `sets` as their image sets, each image's computed scene taken from the
    /// runs ([`super::ImageRun::scene`]: every run of the same frame computes the same one).
    pub fn with_sets(mut self, sets: &[ImageSet]) -> Self {
        self.image_sets = sets.iter().map(ImageSetInfo::of).collect();
        let mut scenes: HashMap<(String, String), crate::image_stats::Scene> = HashMap::new();
        for m in &self.models {
            for r in m.devices.iter().filter_map(|d| d.run.as_ref()) {
                for i in &r.per_image {
                    if let Some(sc) = i.scene {
                        scenes.entry((i.set.clone(), i.file.clone())).or_insert(sc);
                    }
                }
            }
        }
        for set in &mut self.image_sets {
            for img in &mut set.images {
                img.scene = scenes.get(&(set.id.clone(), img.file.clone())).copied();
            }
        }
        self
    }

    pub fn image_set(&self, id: &str) -> Option<&ImageSetInfo> {
        self.image_sets.iter().find(|s| s.id == id)
    }

    /// Models ranked by the grades of their recommended device (best first): "the best model
    /// for this machine" is the first row.
    pub fn ranking(&self) -> Vec<RankRow> {
        let latest = super::history::view::latest_run_id(self);
        ranked(
            self.models
                .iter()
                .filter_map(|m| {
                    let rec = m.recommended.as_deref()?;
                    let d = m.devices.iter().find(|d| d.device == rec)?;
                    RankRow::of(m, d, latest.as_deref())
                })
                .collect(),
        )
    }

    /// Every model on every device that ran (with grades), ranked like [`Self::ranking`], the
    /// best trade-offs marked over all of them (the Compare scatter).
    pub fn points(&self) -> Vec<RankRow> {
        let latest = super::history::view::latest_run_id(self);
        ranked(
            self.models
                .iter()
                .flat_map(|m| {
                    m.devices
                        .iter()
                        .filter_map(|d| RankRow::of(m, d, latest.as_deref()))
                        .collect::<Vec<_>>()
                })
                .collect(),
        )
    }

    /// The metric the grades were computed from (the first graded run's; AP50 without any).
    pub fn accuracy_metric(&self) -> AccuracyMetric {
        self.models
            .iter()
            .flat_map(|m| m.devices.iter())
            .find_map(|d| d.run.as_ref()?.grades.filter(|g| g.accuracy.is_some()))
            .map_or(AccuracyMetric::Ap50, |g| g.metric)
    }

    /// Re-grade every run on `metric` with `weights` from its stored accuracy and speed, and
    /// recompute each model's recommendation: models kept from earlier runs (merged results)
    /// are then graded like the new ones, so the ranking compares like with like.
    pub fn regrade(&mut self, metric: AccuracyMetric, weights: Weights) {
        for m in &mut self.models {
            let mut changed = false;
            for d in &mut m.devices {
                let Some(run) = d.run.as_mut() else { continue };
                let Some(old) = run.grades else { continue };
                // A score against the model's own pseudo labels (results of older versions) is
                // no accuracy (B10).
                let score = run
                    .accuracy
                    .as_ref()
                    .filter(|a| !a.scored_on_own_labels(&m.model))
                    .and_then(|a| a.score(metric));
                let g = Grades::with_metric(metric, score, old.p50_ms, weights, old.relative);
                if g != old {
                    run.grades = Some(g);
                    changed = true;
                }
            }
            if changed {
                m.finish();
            }
        }
    }

    /// A copy without per-image details (for polling).
    pub fn summary(&self) -> Self {
        let mut r = self.clone();
        r.models = r.models.iter().map(ModelResult::summary).collect();
        for s in &mut r.image_sets {
            for i in &mut s.images {
                i.objects = None;
            }
        }
        r
    }

    /// The file at `path`; None when it does not exist. Model entries that do not load are
    /// dropped (logged); see [`Self::load_with_warnings`].
    pub fn load(path: &Path) -> Result<Option<Self>> {
        let (r, warnings) = Self::load_with_warnings(path)?;
        for w in warnings {
            tracing::warn!("{w}");
        }
        Ok(r)
    }

    /// [`Self::load`] returning the warnings instead of logging them: the `models` list is
    /// deserialized entry by entry, so one bad entry drops only that entry (with a warning
    /// naming it). An unreadable or unparsable file is an error.
    pub fn load_with_warnings(path: &Path) -> Result<(Option<Self>, Vec<String>)> {
        Self::load_counted(path).map(|l| (l.value, l.warnings))
    }

    /// [`Self::load_with_warnings`] with the count of model entries dropped.
    fn load_counted(path: &Path) -> Result<Load<Self>> {
        let Some(text) = read_if_exists(path)? else {
            return Ok(Load {
                value: None,
                warnings: Vec::new(),
                dropped: 0,
            });
        };
        let (mut r, models, mut warnings) =
            parse_lenient::<Self, ModelResult>(&text, "models", path)?;
        let dropped = warnings.len();
        r.models = models;
        // "Your cameras" is scored against its snapshot, kept beside the file.
        warnings.extend(super::cameras::snapshot::overlay(&mut r, path));
        Ok(Load {
            value: Some(r),
            warnings,
            dropped,
        })
    }

    /// The previous results to merge a new run into before saving ([`load_or_move_aside`]):
    /// like [`Self::load_with_warnings`], but a file that does not load is set aside with a
    /// warning instead of being overwritten by the next save, and a file whose entries were
    /// dropped is first copied aside whole. Errors when the file cannot be read, or what the
    /// save would lose cannot be kept (the caller must then not save).
    pub fn load_for_merge(path: &Path) -> Result<(Option<Self>, Vec<String>)> {
        load_or_move_aside(path, Self::load_counted)
    }

    /// [`Self::load`], logging (not returning) errors.
    pub fn load_or_warn(path: &Path) -> Option<Self> {
        Self::load(path)
            .map_err(|e| tracing::warn!("{e:#}"))
            .ok()
            .flatten()
    }

    /// Write pretty JSON through a temporary file of its own and a rename (readers never see
    /// half a file, [`super::results_io::write_atomic`]). The labels of "Your cameras" stay out
    /// (they are its snapshot's, [`super::cameras::snapshot::strip`]). A load-modify-save holds
    /// [`super::results_io::lock`].
    pub fn save(&self, path: &Path) -> Result<()> {
        let text = serde_json::to_string_pretty(&*super::cameras::snapshot::strip(self))?;
        super::results_io::write_atomic(path, text.as_bytes())
    }

    /// Why `self`'s results (an earlier run) are not comparable with `new`'s, or None: the
    /// hardware differs ([`HardwareSummary::difference`]) or a runtime version changed.
    pub fn incomparable(&self, new: &Self) -> Option<String> {
        if let Some(d) = self.hardware.difference(&new.hardware) {
            return Some(d);
        }
        if self.runtimes != new.runtimes {
            let v = |r: &RuntimeVersions| {
                format!(
                    "OpenVINO {}, ONNX Runtime {}{}",
                    r.openvino.as_deref().unwrap_or("none"),
                    r.onnxruntime.as_deref().unwrap_or("none"),
                    r.onnxruntime_flavor
                        .as_deref()
                        .map(|f| format!(" ({f})"))
                        .unwrap_or_default()
                )
            };
            return Some(format!(
                "the runtime versions changed ({} -> {})",
                v(&self.runtimes),
                v(&new.runtimes)
            ));
        }
        None
    }

    /// The warning for a merge of `new` into `previous` that drops the previous results
    /// ([`Self::merge`]), naming what changed and how many models are lost; None when they are
    /// kept (or there are none).
    pub fn merge_warning(previous: Option<&Self>, new: &Self) -> Option<String> {
        let prev = previous?;
        let reason = prev.incomparable(new)?;
        let new_keys: Vec<String> = new
            .models
            .iter()
            .map(|m| crate::registry::normalize_name(&m.model))
            .collect();
        let lost: Vec<&str> = prev
            .models
            .iter()
            .filter(|m| !new_keys.contains(&crate::registry::normalize_name(&m.model)))
            .map(|m| m.model.as_str())
            .collect();
        if lost.is_empty() {
            return None;
        }
        Some(format!(
            "The earlier benchmark results of {} were dropped. They were measured with other \
             hardware or runtimes: {reason}, so their timings are not comparable. Benchmark \
             those models again to rank them with this run.",
            lost.join(", ")
        ))
    }

    /// Fold `new` into the previous results: models in `new` replace their previous entries
    /// (matched by normalized name), other models are kept, unless the hardware or runtime
    /// versions changed ([`Self::incomparable`]; then the previous results are dropped as not
    /// comparable, see [`Self::merge_warning`]). A set of `new` replaces the previous one but
    /// keeps the previous images the kept models' runs still score ([`upsert_sets`]): a later
    /// run of fewer frames leaves the earlier runs their frames.
    pub fn merge(previous: Option<Self>, new: Self) -> Self {
        let (mut merged, comparable) = Self::merge_parts(previous, new);
        if comparable {
            merged.retain_referenced_sets();
        }
        merged
    }

    /// [`Self::merge`] without dropping the image sets no model refers to: a run that saves
    /// its models one at a time drops them after its last model ([`Self::retain_referenced_sets`]).
    pub(super) fn merge_keep_sets(previous: Option<Self>, new: Self) -> Self {
        Self::merge_parts(previous, new).0
    }

    /// The merged results with every image set kept, and whether `previous` was merged (it
    /// existed and was comparable).
    fn merge_parts(previous: Option<Self>, new: Self) -> (Self, bool) {
        let Some(prev) = previous else {
            return (new, false);
        };
        if prev.incomparable(&new).is_some() {
            return (new, false);
        }
        let key = |m: &ModelResult| crate::registry::normalize_name(&m.model);
        let mut models: Vec<ModelResult> = prev.models;
        for m in new.models {
            match models.iter_mut().find(|p| key(p) == key(&m)) {
                Some(slot) => *slot = m,
                None => models.push(m),
            }
        }
        let image_sets = upsert_sets(prev.image_sets, new.image_sets, &models);
        let merged = Self {
            models,
            image_sets,
            ..new
        };
        (merged, true)
    }

    /// Keep only the image sets some model still refers to.
    pub(super) fn retain_referenced_sets(&mut self) {
        let models = &self.models;
        self.image_sets
            .retain(|s| models.iter().any(|m| m.datasets.contains(&s.id)));
    }

    /// The latest result for model `name` (normalized match).
    pub fn find(&self, name: &str) -> Option<&ModelResult> {
        let key = crate::registry::normalize_name(name);
        self.models
            .iter()
            .find(|m| crate::registry::normalize_name(&m.model) == key)
    }

    /// The measured `auto` order of model `name` on `hw` ([`speed_order`] of its latest sweep:
    /// by speed, the devices that refused too many burst requests last): None when it has no
    /// results, they were measured on other GPUs ([`HardwareSummary::same_gpus`]) or no device
    /// qualified. Specs that no longer parse are dropped.
    pub fn auto_order(&self, name: &str, hw: &HardwareInfo) -> Option<Vec<Device>> {
        if !self.hardware.same_gpus(hw) {
            return None;
        }
        let order: Vec<Device> = speed_order(&self.find(name)?.devices)
            .into_iter()
            .filter_map(|s| crate::backend::spec::parse(s).ok()?.device().copied())
            .collect();
        (!order.is_empty()).then_some(order)
    }

    /// `(model, recommended device)` of every model with a recommendation, optionally limited
    /// to `only` (normalized names).
    pub fn recommendations(&self, only: Option<&[String]>) -> Vec<(String, String)> {
        let wanted = |name: &str| {
            only.is_none_or(|o| {
                o.iter().any(|n| {
                    crate::registry::normalize_name(n) == crate::registry::normalize_name(name)
                })
            })
        };
        self.models
            .iter()
            .filter(|m| wanted(&m.model))
            .filter_map(|m| m.recommended.as_ref().map(|d| (m.model.clone(), d.clone())))
            .collect()
    }
}

#[cfg(test)]
mod tests;
