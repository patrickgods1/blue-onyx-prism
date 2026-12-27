//! What to benchmark ([`RunRequest`]): the config's defaults, the page's form over them, the limits
//! of a run and the devices ([`parse_devices`]).

use crate::backend::spec::{self, Device, DeviceSpec};
use crate::benchmark::grade::{AccuracyMetric, Weights};
use crate::benchmark::threshold::Objective;
use crate::config::{BenchmarkConfig, DatasetRef};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

pub const MAX_REPEAT: usize = 1000;
pub const MAX_WARMUP: usize = 100;
/// Images one run benchmarks at most, over all its datasets (BM-11: every device run keeps
/// per-image results and evaluation predictions until its model is saved). `max_images` above
/// it is refused; `max_images = 0` ("all") and several datasets are cut to it, spread over the
/// datasets in proportion to their size (at least one image each), with a run warning.
pub const MAX_IMAGES_PER_RUN: usize = 2000;

/// What to benchmark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRequest {
    /// Config model names; empty = the enabled models whose files are present.
    pub models: Vec<String>,
    /// Device specs; empty = each model on the device it runs on.
    pub devices: Vec<String>,
    pub datasets: Vec<DatasetRef>,
    /// Images per dataset (0 = all); a run takes at most [`MAX_IMAGES_PER_RUN`] in total.
    pub max_images: usize,
    /// Timed runs per image.
    pub repeat: usize,
    pub warmup: usize,
    /// Pseudo-ground-truth model (None = automatic).
    pub reference_model: Option<String>,
    pub weights: Weights,
    /// What the best confidence threshold optimizes.
    #[serde(default)]
    pub threshold_objective: Objective,
    /// What the accuracy grade is computed from.
    #[serde(default)]
    pub accuracy_metric: AccuracyMetric,
    /// Run CPU devices at below-normal process priority, GPU devices at normal
    /// (`benchmark.low_priority`, see [`crate::backend::priority`]).
    #[serde(default = "default_true")]
    pub low_priority: bool,
    /// Benchmark each model as served (`benchmark.served`, [`super::super::variant`]): results named
    /// `<model>+served`.
    #[serde(default)]
    pub served: bool,
    /// The burst test after each device's timed runs (`benchmark.burst`, [`super::super::burst`]).
    #[serde(default)]
    pub burst: crate::config::BurstConfig,
}

fn default_true() -> bool {
    true
}

/// A form boolean: `1`/`on`/`true`/`yes` or `0`/`off`/`false`/`no` (case-insensitive).
fn parse_form_bool(key: &str, v: &str) -> Result<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Ok(true),
        "0" | "off" | "false" | "no" => Ok(false),
        _ => bail!("{key}: '{v}' is not a yes/no value (use 1 or 0)"),
    }
}

impl RunRequest {
    /// The configured defaults (`benchmark` in the config).
    pub fn defaults(b: &BenchmarkConfig) -> Self {
        Self {
            models: b.models.clone(),
            devices: b.devices.clone(),
            datasets: b.datasets.clone(),
            max_images: b.max_images_per_dataset,
            repeat: b.repeat_per_image.max(1),
            warmup: b.warmup,
            reference_model: b.reference_model.clone(),
            weights: b.weights,
            threshold_objective: b.threshold_objective,
            accuracy_metric: b.accuracy_metric,
            low_priority: b.low_priority,
            served: b.served,
            burst: b.burst,
        }
    }

    /// Parse form fields over the configured defaults: `model`, `device`, `dataset` (repeated:
    /// a given field replaces the default list), `max_images`, `repeat`, `warmup`,
    /// `reference_model` ("" = automatic), `accuracy_weight` (0..1), `threshold_objective`
    /// (`f1`, `f2`, `f05`, `precision:<p>`, `recall:<r>`, `recall_at_fa:<N>`, `youden`,
    /// `fpr:<x>`), `accuracy_metric`
    /// (`ap50`, `roc_auc`), `low_priority`, `served` and `burst` (the last value wins: the page
    /// sends a hidden `0` followed by the checkbox's `1`), `burst_cameras`, `burst_images` and
    /// `burst_interval_ms` (`benchmark.burst`'s ranges).
    pub fn from_form(form: &[(String, String)], defaults: &BenchmarkConfig) -> Result<Self> {
        let has = |k: &str| form.iter().any(|(key, _)| key == k);
        let all = |k: &str| -> Vec<String> {
            form.iter()
                .filter(|(key, _)| key == k)
                .map(|(_, v)| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .collect()
        };
        let one = |k: &str| form.iter().find(|(key, _)| key == k).map(|(_, v)| v.trim());
        let num = |k: &str, default: usize| -> Result<usize> {
            match one(k) {
                None | Some("") => Ok(default),
                Some(v) => v
                    .parse()
                    .map_err(|_| anyhow::anyhow!("{k}: '{v}' is not a number")),
            }
        };
        let mut req = Self::defaults(defaults);
        if has("model") {
            req.models = all("model");
        }
        if has("device") {
            req.devices = all("device");
        }
        if has("dataset") {
            req.datasets = all("dataset").into_iter().map(DatasetRef::Id).collect();
        }
        req.max_images = num("max_images", req.max_images)?;
        req.repeat = num("repeat", req.repeat)?;
        req.warmup = num("warmup", req.warmup)?;
        if let Some(r) = one("reference_model") {
            req.reference_model = (!r.is_empty()).then(|| r.to_string());
        }
        if let Some(w) = one("accuracy_weight").filter(|w| !w.is_empty()) {
            req.weights = parse_accuracy_weight(w)?;
        }
        if let Some(o) = one("threshold_objective").filter(|o| !o.is_empty()) {
            req.threshold_objective =
                Objective::parse_target(o).map_err(|e: String| anyhow::anyhow!(e))?;
        }
        if let Some(m) = one("accuracy_metric").filter(|m| !m.is_empty()) {
            req.accuracy_metric = m.parse().map_err(|e: String| anyhow::anyhow!(e))?;
        }
        if let Some((_, v)) = form.iter().rev().find(|(key, _)| key == "low_priority") {
            req.low_priority = parse_form_bool("low_priority", v)?;
        }
        if let Some((_, v)) = form.iter().rev().find(|(key, _)| key == "served") {
            req.served = parse_form_bool("served", v)?;
        }
        if let Some((_, v)) = form.iter().rev().find(|(key, _)| key == "burst") {
            req.burst.enabled = parse_form_bool("burst", v)?;
        }
        req.burst.cameras = num("burst_cameras", req.burst.cameras)?;
        req.burst.images = num("burst_images", req.burst.images)?;
        let interval = num(
            "burst_interval_ms",
            usize::try_from(req.burst.interval_ms).unwrap_or(usize::MAX),
        )?;
        req.burst.interval_ms = u64::try_from(interval).unwrap_or(u64::MAX);
        req.validate()?;
        Ok(req)
    }

    pub fn validate(&self) -> Result<()> {
        if !(1..=MAX_REPEAT).contains(&self.repeat) {
            bail!("repeat: must be 1-{MAX_REPEAT}");
        }
        if self.warmup > MAX_WARMUP {
            bail!("warmup: must be 0-{MAX_WARMUP}");
        }
        if self.max_images > MAX_IMAGES_PER_RUN {
            bail!(
                "max_images: must be 0-{MAX_IMAGES_PER_RUN} (0 = all images of each dataset, \
                 still at most {MAX_IMAGES_PER_RUN} per run)"
            );
        }
        if self.datasets.is_empty() {
            bail!("choose at least one dataset");
        }
        self.burst.validate()?;
        self.parsed_devices()?;
        Ok(())
    }

    /// The device filter: None = each model on its own device.
    pub fn parsed_devices(&self) -> Result<Option<Vec<Device>>> {
        parse_devices(&self.devices)
    }

    /// Save as the configured defaults.
    pub fn to_config(&self, b: &mut BenchmarkConfig) {
        b.models = self.models.clone();
        b.devices = self.devices.clone();
        b.datasets = self.datasets.clone();
        b.max_images_per_dataset = self.max_images;
        b.repeat_per_image = self.repeat;
        b.warmup = self.warmup;
        b.reference_model = self.reference_model.clone();
        b.weights = self.weights;
        b.set_legacy(self.threshold_objective, self.accuracy_metric);
        b.low_priority = self.low_priority;
        b.served = self.served;
        b.burst = self.burst;
    }
}

/// The form field `accuracy_weight` (0..1): speed gets the rest.
pub fn parse_accuracy_weight(w: &str) -> Result<Weights> {
    let a: f64 = w
        .parse()
        .map_err(|_| anyhow::anyhow!("accuracy_weight: '{w}' is not a number"))?;
    if !(0.0..=1.0).contains(&a) {
        bail!("accuracy_weight: must be between 0 and 1");
    }
    Ok(Weights {
        accuracy: a,
        speed: 1.0 - a,
    })
}

/// Device specs to devices (`auto` is refused): None for an empty list.
pub fn parse_devices(devices: &[String]) -> Result<Option<Vec<Device>>> {
    if devices.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::new();
    for d in devices {
        match spec::parse(d).map_err(|e| anyhow::anyhow!("device '{d}': {e}"))? {
            DeviceSpec::Auto => bail!("device 'auto' is not a single device; pick devices"),
            DeviceSpec::Device(dev) => {
                if !out.contains(&dev) {
                    out.push(dev)
                }
            }
        }
    }
    Ok(Some(out))
}
