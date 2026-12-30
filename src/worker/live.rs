//! The settings of a model that a config change applies without reloading it ([`LiveSettings`]):
//! how each is resolved from the global and the model's own values, and the confidence threshold
//! a request runs with ([`served_threshold`] per device, [`effective_threshold`] with the
//! request's `min_confidence`).

use crate::config::{Config, ModelConfig, ThresholdSource};
use arc_swap::ArcSwap;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

/// The per-model settings a config change applies without reloading the model (per-model
/// overrides already resolved). The worker takes one snapshot when a request arrives and uses
/// it for that request's timeout, postprocessing and image saving.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveSettings {
    /// The fallback threshold: the model's own `confidence_threshold`, else the global one.
    /// What runs on a device is [`LiveSettings::threshold_for`] (a device profile wins).
    pub confidence_threshold: f32,
    /// The model's per-device thresholds (`device_thresholds`, keyed by device spec).
    pub device_thresholds: Arc<BTreeMap<String, f32>>,
    /// Where `confidence_threshold` comes from ([`ThresholdSource::Model`] or
    /// [`ThresholdSource::Global`]).
    pub fallback_source: ThresholdSource,
    pub nms_iou: f32,
    /// Only report these labels (case-insensitive); empty = all.
    pub object_filter: Vec<String>,
    /// Save annotated images here.
    pub save_image_path: Option<PathBuf>,
    pub save_ref_image: bool,
    /// `save_image_max_mb` / `save_image_max_age_days`: the image-save thread prunes the folder
    /// itself once its own files pass the cap by a margin ([`save`]), between the sweeper's
    /// passes.
    ///
    /// [`save`]: super::save
    pub save_image_max_mb: u64,
    pub save_image_max_age_days: u32,
    /// The data root ([`Config::data_root`]): the image-save thread never prunes a folder that
    /// is, holds or lies inside one of its protected folders.
    pub data_root: PathBuf,
    /// How long a request may wait in the queue plus processing.
    pub request_timeout: Duration,
    /// Night / IR false-positive rules applied before the object filter.
    pub filters: crate::model::filters::FilterRules,
    /// Static-box memory settings (the memory itself lives in the worker).
    pub static_suppression: crate::static_memory::StaticSuppression,
    /// Image enhancement modes, passed to the prep pool with each request.
    pub preprocess: crate::model::enhance::PreprocessModes,
    /// Served model that night / IR frames are forwarded to (`night_model`); None = run here.
    pub night_model: Option<String>,
    /// The threshold on night / IR frames run here (`night_threshold`), replacing the device's
    /// ([`Self::threshold_for_scene`]); None = the same as by day.
    pub night_threshold: Option<f32>,
    /// Verifier cascade (`verify`, the model's own over the global one; None = off, and
    /// always None for the verifier model itself).
    pub verify: Option<crate::verify::VerifyConfig>,
    /// Dataset collector settings (`collect`, process-wide; see [`crate::collect`]).
    pub collect: Arc<crate::collect::CollectSettings>,
}

impl LiveSettings {
    /// The settings of model `m` under `config` (the model's threshold and object filter win
    /// over the global ones).
    pub fn for_model(config: &Config, m: &ModelConfig) -> Self {
        let (confidence_threshold, fallback_source) =
            m.threshold_on(None, config.confidence_threshold);
        Self {
            confidence_threshold,
            device_thresholds: Arc::new(m.device_thresholds.clone()),
            fallback_source,
            nms_iou: config.nms_iou,
            object_filter: m
                .object_filter
                .clone()
                .unwrap_or_else(|| config.object_filter.clone()),
            save_image_path: config.save_image_path.as_deref().map(crate::resolve_path),
            save_ref_image: config.save_ref_image,
            save_image_max_mb: config.save_image_max_mb,
            save_image_max_age_days: config.save_image_max_age_days,
            data_root: config.data_root(),
            request_timeout: config.request_timeout(),
            filters: filter_rules(config, m),
            static_suppression: m
                .static_suppression
                .clone()
                .unwrap_or_else(|| config.static_suppression.clone()),
            preprocess: config.preprocess_modes(m),
            night_model: m
                .night_model
                .as_deref()
                .map(str::trim)
                .filter(|n| !n.is_empty())
                .map(str::to_string),
            night_threshold: m.night_threshold,
            verify: verify_settings(config, m),
            collect: Arc::new(crate::collect::CollectSettings::for_config(config)),
        }
    }

    /// [`Self::threshold_for`] on a frame of `scene`: a night / IR frame uses `night_threshold`
    /// when set (lower or higher than the day value).
    pub fn threshold_for_scene(
        &self,
        device: &str,
        scene: crate::image_stats::Scene,
    ) -> (f32, ThresholdSource) {
        match self.night_threshold {
            Some(t) if scene.is_night() => (t, ThresholdSource::Night),
            _ => self.threshold_for(device),
        }
    }

    /// The threshold that runs on `device` (a spec such as the loaded `DeviceInfo.spec`) and
    /// where it comes from: the model's profile for that device
    /// ([`crate::config::lookup_device_threshold_entry`]: `openvino:gpu` == `openvino:gpu.0`),
    /// else the fallback ([`Self::confidence_threshold`]). A request's `min_confidence` still
    /// wins over it.
    pub fn threshold_for(&self, device: &str) -> (f32, ThresholdSource) {
        served_threshold(
            &self.device_thresholds,
            (self.confidence_threshold, self.fallback_source.clone()),
            device,
        )
    }

    /// A shareable cell holding `self` (what [`WorkerConfig::live`] and the handle share).
    ///
    /// [`WorkerConfig::live`]: super::WorkerConfig::live
    pub fn shared(self) -> Arc<ArcSwap<LiveSettings>> {
        Arc::new(ArcSwap::from_pointee(self))
    }
}

/// The verifier settings of model `m`: its own `verify` over the global one; None when off,
/// without a model, or naming `m` itself (the global default never makes a model verify
/// itself).
pub fn verify_settings(config: &Config, m: &ModelConfig) -> Option<crate::verify::VerifyConfig> {
    let v = m.verify.as_ref().or(config.verify.as_ref())?;
    (v.enabled && !v.model.trim().is_empty() && !m.is_named(&v.model)).then(|| v.clone())
}

/// The night / IR rules of model `m`: its own values over the global ones; the label maps are
/// merged (the model's entries win).
pub fn filter_rules(config: &Config, m: &ModelConfig) -> crate::model::filters::FilterRules {
    let merged = |global: &std::collections::BTreeMap<String, f32>,
                  own: &Option<std::collections::BTreeMap<String, f32>>| {
        let mut out = global.clone();
        for (k, v) in own.iter().flatten() {
            out.retain(|g, _| !g.eq_ignore_ascii_case(k));
            out.insert(k.clone(), *v);
        }
        out
    };
    crate::model::filters::FilterRules {
        night_confidence_threshold: m
            .night_confidence_threshold
            .or(config.night_confidence_threshold),
        label_thresholds: merged(&config.label_thresholds, &m.label_thresholds),
        night_label_thresholds: merged(&config.night_label_thresholds, &m.night_label_thresholds),
        person_aspect: m.person_aspect.or(config.person_aspect),
        min_box_area_frac: m.min_box_area_frac.or(config.min_box_area_frac),
        suppress_overlaps: m
            .suppress_overlaps
            .clone()
            .unwrap_or_else(|| config.suppress_overlaps.clone()),
    }
}

impl Default for LiveSettings {
    fn default() -> Self {
        Self::for_model(&Config::default(), &ModelConfig::default())
    }
}

/// The threshold that runs on `device` (a spec such as the loaded `DeviceInfo.spec`) and where it
/// comes from: the profile of `device_thresholds` for that device
/// ([`crate::config::lookup_device_threshold_entry`]: `openvino:gpu` == `openvino:gpu.0`), else
/// `fallback` (the model's own threshold, else the global one). [`LiveSettings::threshold_for`]
/// and the benchmark's served threshold.
pub fn served_threshold(
    device_thresholds: &BTreeMap<String, f32>,
    fallback: (f32, ThresholdSource),
    device: &str,
) -> (f32, ThresholdSource) {
    match crate::config::lookup_device_threshold_entry(device_thresholds, device) {
        Some((k, t)) => (t, ThresholdSource::Device(k.to_string())),
        None => fallback,
    }
}

/// Request `min_confidence` overrides the configured threshold when > 0. The result is never
/// below [`crate::model::nms::MIN_CONFIDENCE_FLOOR`] (0.01): a tiny request value or a configured
/// 0.0 uses the floor, so a client cannot turn every anchor into an NMS candidate (PL-01).
/// A value above 1 is a percentage (`40` = 0.4; CodeProject.AI takes a fraction, but a client
/// that sends percent would otherwise get "0 objects" on every request without any error);
/// above 100 it is ignored (configured threshold).
pub(crate) fn effective_threshold(min_confidence: f32, configured: f32) -> f32 {
    let floor = crate::model::nms::MIN_CONFIDENCE_FLOOR;
    let t = if min_confidence > 0.0 && min_confidence.is_finite() {
        if min_confidence <= 1.0 {
            min_confidence
        } else if min_confidence <= 100.0 {
            min_confidence / 100.0
        } else {
            configured
        }
    } else {
        configured
    };
    if t.is_finite() && t >= floor {
        t
    } else {
        floor
    }
}

#[cfg(test)]
mod tests;
