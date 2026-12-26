//! What a run needs before it starts: a model with its resolved settings ([`Job`]) from a file, a
//! config entry or as it serves ([`job_as_served`]), the config's models and the device each runs
//! on ([`configured_device`]), and the reference model for pseudo ground truth
//! ([`pick_reference`]).

use super::PipelineVariant;
use super::metrics::ClassMap;
use crate::backend::Selection;
use crate::backend::spec;
use crate::config::{Config, ModelConfig};
use crate::model::ModelFamilyKind;
use crate::model::classes::resolve_class_names;
use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// One model to benchmark with its resolved settings.
#[derive(Debug, Clone)]
pub struct Job {
    pub name: String,
    pub path: PathBuf,
    pub family: ModelFamilyKind,
    pub classes: Vec<String>,
    /// Device spec for single-device runs ([`super::Bench::run`]); sweeps ignore it.
    pub device: String,
    pub gpu_precision: Option<String>,
    /// Per-model confidence threshold (else the bench's).
    pub confidence_threshold: Option<f32>,
    /// Per-model label filter (else the bench's).
    pub object_filter: Option<Vec<String>>,
    /// Enhancement and filter rules on top of the plain pipeline ([`super::variant`]); `name` is then
    /// `<model>+<variant>`.
    pub variant: Option<PipelineVariant>,
    /// What decides the model's compile tuning on each device, as for its worker
    /// ([`crate::worker::device_tuning`]): a benchmark of a served model compiles what serves
    /// (B4). None = serial ([`crate::profile::DeviceTuning::SERIAL`]: detections over frames,
    /// files given on the command line without a config).
    pub concurrency: Option<crate::worker::Concurrency>,
    /// The model's per-device confidence profiles (`device_thresholds`): the threshold of a run
    /// is the one the service uses on the device it loaded on ([`crate::worker::served_threshold`],
    /// B5).
    pub device_thresholds: BTreeMap<String, f32>,
}

/// Models to benchmark from a config: every enabled entry, in order.
pub fn config_models(config: &Config) -> Result<Vec<&ModelConfig>> {
    if config.models.is_empty() {
        bail!("no --model given and no models in the config file");
    }
    let models: Vec<&ModelConfig> = config.enabled_models().collect();
    if models.is_empty() {
        bail!("no --model given and every model in the config file is disabled");
    }
    Ok(models)
}

/// The config entry named `name` (matched like `/v1/vision/custom/{model}`).
pub fn find_model<'a>(config: &'a Config, name: &str) -> Option<&'a ModelConfig> {
    config.model(name)
}

/// A job for a model file given on the command line.
pub(crate) fn job_for_file(
    path: &Path,
    family: Option<ModelFamilyKind>,
    classes: Option<&Path>,
    device: Option<&str>,
) -> Result<Job> {
    Ok(Job {
        name: ModelConfig {
            path: path.to_path_buf(),
            ..Default::default()
        }
        .effective_name(),
        path: path.to_path_buf(),
        family: family.unwrap_or(ModelFamilyKind::Auto),
        classes: resolve_class_names(path, classes)?,
        device: device.unwrap_or("auto").to_string(),
        gpu_precision: None,
        confidence_threshold: None,
        object_filter: None,
        variant: None,
        concurrency: None,
        device_thresholds: BTreeMap::new(),
    })
}

/// A job for a config entry: paths resolved like the registry does, device from the config
/// unless `device_override` is given.
pub(crate) fn job_for_config(
    config: &Config,
    m: &ModelConfig,
    device_override: Option<&str>,
) -> Result<Job> {
    let path = config.data_path(&m.path);
    if !path.is_file() {
        bail!("model file not found: {}", path.display());
    }
    let classes_path = m.classes.as_deref().map(|c| config.data_path(c));
    let classes = resolve_class_names(&path, classes_path.as_deref())?;
    let device = match device_override {
        Some(d) => d.to_string(),
        None => config.device_spec_for(m)?.to_string(),
    };
    Ok(Job {
        name: m.effective_name(),
        family: m.family,
        classes,
        device,
        gpu_precision: m.gpu_precision.clone(),
        confidence_threshold: m.confidence_threshold,
        object_filter: m.object_filter.clone(),
        path,
        variant: None,
        concurrency: None,
        device_thresholds: BTreeMap::new(),
    })
}

/// [`job_for_config`] for a benchmark of the model as it serves: its worker's compile tuning
/// under `profile` (the serving registry's; None = this machine's under the config's
/// `hardware_profile`, read only once the model file is found) (B4) and its per-device
/// confidence profiles (B5). Detections over frames (auto-label, pseudo ground truth, the
/// dataset check) keep [`job_for_config`]: their own threshold and serial compiles.
pub(crate) fn job_as_served(
    config: &Config,
    m: &ModelConfig,
    device_override: Option<&str>,
    profile: Option<crate::profile::Profile>,
) -> Result<Job> {
    let mut job = job_for_config(config, m, device_override)?;
    let profile = profile.unwrap_or_else(|| config.profile());
    job.concurrency = Some(crate::worker::Concurrency::for_model(profile, config, m));
    job.device_thresholds = m.device_thresholds.clone();
    Ok(job)
}

/// The device a config model runs on (or would, after a restart), as a canonical spec:
/// `force_cpu` -> the best CPU option, `auto` -> the first option of the ranking, else the
/// configured device. None when the device does not parse or nothing is runnable for `auto`.
pub fn configured_device(config: &Config, m: &ModelConfig, sel: &Selection) -> Option<String> {
    if config.force_cpu {
        return Some(crate::backend::best_cpu(sel).to_string());
    }
    match config.device_spec_for(m).ok()? {
        spec::DeviceSpec::Auto => sel.auto.first().map(|d| d.to_string()),
        spec::DeviceSpec::Device(d) => Some(d.to_string()),
    }
}

/// Reference models for pseudo ground truth, most accurate first (matched as name prefixes,
/// case-insensitive; the longest matching prefix decides, so `rt-detrv2-ms` ranks as itself and
/// not as `rt-detrv2-m`).
pub(crate) const REFERENCE_PREFERENCE: [&str; 16] = [
    "rt-detrv2-x",
    "dfine-x",
    "rfdetr-large",
    "rt-detrv2-l",
    "dfine-l",
    "rfdetr-base",
    "rt-detrv2-m",
    "dfine-m",
    "yolo26x",
    "yolo26l",
    "rt-detrv2-ms",
    "rt-detrv2-s",
    "dfine-s",
    "yolo26m",
    "yolo26s",
    "yolo26n",
];

/// The pseudo-ground-truth reference: `explicit` when given (must be a configured model whose
/// file exists), else the most accurate present config model with COCO-style labels
/// ([`REFERENCE_PREFERENCE`]), else the largest present one with CCTV classes.
pub(crate) fn pick_reference<'a>(
    config: &'a Config,
    explicit: Option<&str>,
) -> Result<&'a ModelConfig> {
    let present = |m: &&ModelConfig| config.data_path(&m.path).is_file();
    if let Some(name) = explicit.map(str::trim).filter(|n| !n.is_empty()) {
        let m = find_model(config, name)
            .with_context(|| format!("reference model '{name}' is not a configured model"))?;
        if !present(&m) {
            bail!(
                "reference model '{name}': file {} not found",
                config.data_path(&m.path).display()
            );
        }
        return Ok(m);
    }
    let candidates: Vec<&ModelConfig> = config.models.iter().filter(present).collect();
    let rank = |m: &ModelConfig| {
        let n = m.effective_name().to_ascii_lowercase();
        // QA-048: the longest matching prefix, not the first one.
        REFERENCE_PREFERENCE
            .iter()
            .enumerate()
            .filter(|(_, p)| n.starts_with(**p))
            .max_by_key(|(_, p)| p.len())
            .map_or(usize::MAX, |(i, _)| i)
    };
    if let Some(m) = candidates
        .iter()
        .filter(|m| rank(m) != usize::MAX)
        .min_by_key(|m| rank(m))
    {
        return Ok(m);
    }
    // Unknown names: the largest file among models with many CCTV classes.
    candidates
        .into_iter()
        .filter(|m| {
            let path = config.data_path(&m.path);
            let classes = m.classes.as_deref().map(|c| config.data_path(c));
            resolve_class_names(&path, classes.as_deref())
                .map(|c| ClassMap::for_model(&c).classes.len() >= 6)
                .unwrap_or(false)
        })
        .max_by_key(|m| {
            std::fs::metadata(config.data_path(&m.path))
                .map(|md| md.len())
                .unwrap_or(0)
        })
        .context(
            "no reference model for pseudo ground truth: install a COCO model such as \
             rt-detrv2-x or dfine-s, or set benchmark.reference_model",
        )
}

#[cfg(test)]
mod tests;
