//! The checks of a config: the accepted range of every number, the model entries, the night / IR
//! rules ([`Config::validate`]), and what a config the server runs with needs besides
//! ([`validate_config`]). The checks of folders and of hosts, networks and ports are in `paths` and
//! `network`.

use anyhow::Result;
use std::collections::BTreeMap;

use super::network::validate_https;
use super::thresholds::profile_device;
use super::{
    CONFIG_FORMAT, Config, ModelConfig, device_threshold_key, newer_format_error,
    validate_allowed_hosts, validate_allowed_networks,
};
use crate::model::filters::OverlapRule;
use crate::static_memory::StaticSuppression;

/// Accepted range of `intra_threads` and `preprocess_threads`.
pub const MAX_THREADS: usize = 256;
/// Accepted range of `inflight` (global and per model).
pub const MAX_INFLIGHT_SETTING: usize = 64;
/// Accepted range of `ort_sessions`.
pub const MAX_ORT_SESSIONS: usize = 16;
/// Accepted range of `ort_gpu_mem_limit_mb`: below 64 MB no detection model fits, above 1 TB is
/// a typo.
pub const MIN_ORT_GPU_MEM_LIMIT_MB: u64 = 64;
pub const MAX_ORT_GPU_MEM_LIMIT_MB: u64 = 1024 * 1024;
/// Accepted range of `gpu_index`.
pub const MAX_GPU_INDEX: u32 = 64;
/// Accepted range of `request_timeout_secs`.
pub const MAX_REQUEST_TIMEOUT_SECS: u64 = 3600;
/// Accepted range of `max_image_pixels`.
pub const MIN_IMAGE_PIXELS: u64 = 1_000;
pub const MAX_IMAGE_PIXELS: u64 = 1_000_000_000;
/// Default of `save_image_max_age_days`.
pub const DEFAULT_SAVE_IMAGE_MAX_AGE_DAYS: u32 = 30;
/// Accepted range of `save_image_max_age_days` (10 years; 0 = unlimited).
pub const MAX_SAVE_IMAGE_AGE_DAYS: u32 = 3650;
/// Default of `save_image_max_mb`.
pub const DEFAULT_SAVE_IMAGE_MAX_MB: u64 = 2048;
/// Accepted range of `save_image_max_mb` (about 1 TB; 0 = unlimited).
pub const MAX_SAVE_IMAGE_MB: u64 = 1_000_000;
/// Accepted range of `benchmark.warmup` and `benchmark.repeat_per_image`.
pub const MAX_BENCH_ITERATIONS: usize = 1000;

/// `field` must lie in `lo..=hi`; the error names the key and the range.
pub fn check_range<T: PartialOrd + std::fmt::Display>(
    field: &str,
    v: T,
    lo: T,
    hi: T,
) -> Result<()> {
    if v < lo || v > hi {
        anyhow::bail!("{field}: must be between {lo} and {hi}, got {v}; set a value in that range");
    }
    Ok(())
}

/// The one rule for confidence thresholds and `nms_iou` (global and per model): a finite
/// number in `0..=1`. 0 is allowed (report every box).
pub fn check_threshold(field: &str, t: f32) -> Result<()> {
    if !(t.is_finite() && (0.0..=1.0).contains(&t)) {
        anyhow::bail!(
            "{field}: must be between 0 and 1, got {t}; use a fraction such as 0.5 (not a \
             percentage)"
        );
    }
    Ok(())
}

/// The confidence profiles of model `key`: every key a concrete device spec
/// ([`device_threshold_key`]), no two keys naming the same device (`GPU` and `openvino:gpu`,
/// or `openvino:gpu` and `openvino:gpu.0`), every value per [`check_threshold`].
fn validate_profiles(key: &str, map: &BTreeMap<String, f32>) -> Result<()> {
    let mut seen: std::collections::HashMap<crate::backend::spec::Device, &str> =
        std::collections::HashMap::new();
    for (k, t) in map {
        let field = format!("models: '{key}' device_thresholds '{k}'");
        let canon = device_threshold_key(k).map_err(|e| {
            anyhow::anyhow!(
                "{field}: {e}; run `blue-onyx-prism list-devices` for the specs this machine \
                 accepts, or remove the entry"
            )
        })?;
        if let Some(d) = profile_device(&canon)
            && let Some(prev) = seen.insert(d, k)
        {
            anyhow::bail!(
                "models: '{key}' device_thresholds: '{prev}' and '{k}' name the same device; \
                 keep one of them"
            );
        }
        check_threshold(&field, *t)?;
    }
    Ok(())
}

/// Every model entry on its own (an empty list is fine here): a non-empty `path`, distinct
/// names, valid per-model device specs, thresholds per [`check_threshold`] and `inflight` in
/// range.
pub fn validate_model_entries(models: &[ModelConfig]) -> Result<()> {
    use anyhow::bail;
    let mut seen = std::collections::HashSet::new();
    for m in models {
        if m.path.as_os_str().is_empty() {
            bail!(
                "models: an entry has no `path`; set it to the model file (.onnx or .xml) or \
                 remove the entry"
            );
        }
        let key = m.key();
        if !seen.insert(key.clone()) {
            bail!("models: duplicate model name '{key}'; set a distinct `name` for each entry");
        }
        if let Some(d) = &m.device {
            crate::backend::spec::parse(d).map_err(|e| {
                anyhow::anyhow!(
                    "models: '{key}' device: {e}; run `blue-onyx-prism list-devices` for the \
                     specs this machine accepts, or remove the key to use the global device"
                )
            })?;
        }
        if let Some(t) = m.confidence_threshold {
            check_threshold(&format!("models: '{key}' confidence_threshold"), t)?;
        }
        validate_profiles(&key, &m.device_thresholds)?;
        if let Some(n) = m.inflight {
            check_range(
                &format!("models: '{key}' inflight"),
                n,
                0,
                MAX_INFLIGHT_SETTING,
            )?;
        }
        validate_filter_rules(
            &format!("models: '{key}' "),
            &FilterFields {
                night_confidence_threshold: m.night_confidence_threshold,
                label_thresholds: m.label_thresholds.as_ref(),
                night_label_thresholds: m.night_label_thresholds.as_ref(),
                person_aspect: m.person_aspect,
                min_box_area_frac: m.min_box_area_frac,
                suppress_overlaps: m.suppress_overlaps.as_deref(),
                static_suppression: m.static_suppression.as_ref(),
            },
        )?;
    }
    validate_night_models(models)?;
    for m in models {
        if let Some(t) = m.night_threshold {
            let key = m.key();
            check_threshold(&format!("models: '{key}' night_threshold"), t)?;
        }
        if let Some(v) = &m.verify {
            let key = m.key();
            let field = format!("models: '{key}' verify");
            v.validate(&field)?;
            if v.enabled && crate::registry::normalize_name(&v.model) == key {
                anyhow::bail!(
                    "{field}.model: names the model itself; name another configured model (one \
                     that makes different mistakes, e.g. another family) or remove `verify`"
                );
            }
            check_verify_model(&field, v, models)?;
        }
    }
    Ok(())
}

/// The global `verify`: ranges and a configured `model`.
pub fn validate_verify(
    v: Option<&crate::verify::VerifyConfig>,
    models: &[ModelConfig],
) -> Result<()> {
    let Some(v) = v else {
        return Ok(());
    };
    v.validate("verify")?;
    check_verify_model("verify", v, models)
}

/// An enabled `verify` names a configured model (enabled or not: a disabled or unloaded
/// verifier leaves the candidates unverified).
fn check_verify_model(
    field: &str,
    v: &crate::verify::VerifyConfig,
    models: &[ModelConfig],
) -> Result<()> {
    if !v.enabled {
        return Ok(());
    }
    if !models.iter().any(|m| m.is_named(&v.model)) {
        anyhow::bail!(
            "{field}.model: '{}' is not a configured model; add it to `models` first, or fix the \
             name (see the Models card)",
            v.model
        );
    }
    Ok(())
}

/// `night_model` of every entry names another entry (any, enabled or not: a disabled night
/// model only makes the switch fall back) that has no `night_model` itself (one hop: no chains
/// or cycles).
pub fn validate_night_models(models: &[ModelConfig]) -> Result<()> {
    use crate::registry::normalize_name;
    use anyhow::bail;
    let night_of = |key: &str| models.iter().find(|m| m.key() == key);
    for m in models {
        let Some(night) = m.night_model.as_deref() else {
            continue;
        };
        let key = m.key();
        let field = format!("models: '{key}' night_model");
        if night.trim().is_empty() {
            bail!("{field}: is empty; name another model or remove the key");
        }
        let nkey = normalize_name(night);
        if nkey == key {
            bail!(
                "{field}: names the model itself; to run night / IR frames on this model with \
                 another threshold set its night_threshold instead (Models card: Night model, \
                 same model), or name another configured model (e.g. one trained on IR frames)"
            );
        }
        let Some(target) = night_of(&nkey) else {
            bail!(
                "{field}: '{night}' is not a configured model; add it to `models` first, or fix \
                 the name (see the Models card)"
            );
        };
        if target.night_model.is_some() {
            bail!(
                "{field}: '{night}' has a night_model of its own; night models do not chain, so \
                 remove night_model from '{night}' or point '{key}' at a model without one"
            );
        }
    }
    Ok(())
}

/// Largest accepted `person_aspect` bound (width / height).
pub const MAX_PERSON_ASPECT: f32 = 20.0;

/// The night / IR rule fields of the config or of one model entry (see
/// [`validate_filter_rules`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct FilterFields<'a> {
    pub night_confidence_threshold: Option<f32>,
    pub label_thresholds: Option<&'a BTreeMap<String, f32>>,
    pub night_label_thresholds: Option<&'a BTreeMap<String, f32>>,
    pub person_aspect: Option<[f32; 2]>,
    pub min_box_area_frac: Option<f32>,
    pub suppress_overlaps: Option<&'a [OverlapRule]>,
    pub static_suppression: Option<&'a StaticSuppression>,
}

/// Range checks of the night / IR rules; errors start with `prefix` (empty for the globals,
/// `models: 'x' ` for a model) and name the key.
pub fn validate_filter_rules(prefix: &str, f: &FilterFields<'_>) -> Result<()> {
    use anyhow::bail;
    if let Some(t) = f.night_confidence_threshold {
        check_threshold(&format!("{prefix}night_confidence_threshold"), t)?;
    }
    for (field, map) in [
        ("label_thresholds", f.label_thresholds),
        ("night_label_thresholds", f.night_label_thresholds),
    ] {
        for (label, t) in map.into_iter().flatten() {
            if label.trim().is_empty() {
                bail!("{prefix}{field}: has an empty label; use a class name such as \"person\"");
            }
            check_threshold(&format!("{prefix}{field}.{label}"), *t)?;
        }
    }
    if let Some([lo, hi]) = f.person_aspect {
        let field = format!("{prefix}person_aspect");
        if !(lo.is_finite() && hi.is_finite() && lo >= 0.0 && hi <= MAX_PERSON_ASPECT && lo < hi) {
            bail!(
                "{field}: must be [min, max] width/height with 0 <= min < max <= \
                 {MAX_PERSON_ASPECT}, got [{lo}, {hi}]; a standing person is about [0.2, 0.9]"
            );
        }
    }
    if let Some(a) = f.min_box_area_frac {
        check_threshold(&format!("{prefix}min_box_area_frac"), a)?;
    }
    for (i, r) in f.suppress_overlaps.into_iter().flatten().enumerate() {
        let field = format!("{prefix}suppress_overlaps[{i}]");
        if r.drop.trim().is_empty() || r.if_overlaps.trim().is_empty() {
            bail!(
                "{field}: `drop` and `if_overlaps` must both name a label, e.g. \
                 {{\"drop\": \"person\", \"if_overlaps\": \"potted plant\"}}"
            );
        }
        check_threshold(&format!("{field}.iou"), r.iou)?;
        if r.iou <= 0.0 {
            bail!("{field}.iou: must be above 0 (0 would match boxes that do not touch), got 0");
        }
        // QA-044: accepted (a file that loaded before must still load) but skipped by
        // `filters::apply`; said once per field and label, not on every save or disk check.
        if r.is_self_overlap() && first_self_overlap(&format!("{field}:{}", r.drop)) {
            // Said once, and the start checks the config before logging is set up.
            crate::logbuf::early(
                tracing::Level::WARN,
                format!(
                    "{field}: `drop` and `if_overlaps` both name \"{}\", so the rule has no effect \
                     (it would remove both of two overlapping \"{}\" boxes); name another label in \
                     `if_overlaps`, such as \"potted plant\", or remove the rule",
                    r.drop, r.drop
                ),
            );
        }
    }
    if let Some(s) = f.static_suppression {
        s.validate(&format!("{prefix}static_suppression"))?;
    }
    Ok(())
}

/// True the first time this process sees `key` (a `suppress_overlaps[i]:<label>` of a
/// same-label overlap rule), so its warning is logged once, not on every validation. The keys
/// come from the config file, never from a client, so the set stays small.
pub(super) fn first_self_overlap(key: &str) -> bool {
    use crate::sync::LockExt as _;
    static SEEN: std::sync::Mutex<std::collections::BTreeSet<String>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    SEEN.lock_recover().insert(key.to_string())
}

/// The models list on its own: at least one entry, and [`validate_model_entries`].
pub fn validate_models(models: &[ModelConfig]) -> Result<()> {
    if models.is_empty() {
        anyhow::bail!("{NO_MODELS}");
    }
    validate_model_entries(models)
}

impl Config {
    /// Range-check every field (see docs/reference/config.md). Each error names the key
    /// and the accepted range, e.g. `confidence_threshold: must be between 0 and 1, got 5`.
    /// An empty models list is fine here (first start); [`validate_config`] adds the checks a
    /// config the server runs with must pass.
    pub fn validate(&self) -> Result<()> {
        use anyhow::bail;
        // [`Config::load`] refuses such a file first; this covers a file adopted from disk while
        // running (`config_store`) and any other parse.
        if self.format > CONFIG_FORMAT {
            return Err(newer_format_error(u64::from(self.format)));
        }
        check_range("port", self.port, 1, u16::MAX)?;
        validate_https(self)?;
        validate_allowed_hosts(&self.allowed_hosts)?;
        validate_allowed_networks(&self.allowed_networks)?;
        if let Some(c) = &self.detection_clients {
            c.validate()?;
        }
        check_range(
            "request_timeout_secs",
            self.request_timeout_secs,
            1,
            MAX_REQUEST_TIMEOUT_SECS,
        )?;
        check_range(
            "worker_queue_size",
            self.worker_queue_size,
            0,
            crate::worker::MAX_QUEUE_SIZE,
        )?;
        check_threshold("confidence_threshold", self.confidence_threshold)?;
        check_threshold("nms_iou", self.nms_iou)?;
        check_range("intra_threads", self.intra_threads, 0, MAX_THREADS)?;
        check_range(
            "preprocess_threads",
            self.preprocess_threads,
            0,
            MAX_THREADS,
        )?;
        check_range("inflight", self.inflight, 0, MAX_INFLIGHT_SETTING)?;
        check_range("ort_sessions", self.ort_sessions, 0, MAX_ORT_SESSIONS)?;
        if let Some(mb) = self.ort_gpu_mem_limit_mb {
            check_range(
                "ort_gpu_mem_limit_mb",
                mb,
                MIN_ORT_GPU_MEM_LIMIT_MB,
                MAX_ORT_GPU_MEM_LIMIT_MB,
            )?;
        }
        check_range("gpu_index", self.gpu_index, 0, MAX_GPU_INDEX)?;
        check_range(
            "max_image_pixels",
            self.max_image_pixels,
            MIN_IMAGE_PIXELS,
            MAX_IMAGE_PIXELS,
        )?;
        check_range(
            "save_image_max_age_days",
            self.save_image_max_age_days,
            0,
            MAX_SAVE_IMAGE_AGE_DAYS,
        )?;
        check_range(
            "save_image_max_mb",
            self.save_image_max_mb,
            0,
            MAX_SAVE_IMAGE_MB,
        )?;
        if self.models_dir.as_os_str().is_empty() {
            bail!("models_dir: must not be empty; set a folder such as \"models\"");
        }
        crate::backend::spec::parse(&self.device).map_err(|e| {
            anyhow::anyhow!(
                "device: {e}; run `blue-onyx-prism list-devices` for the specs this machine \
                 accepts, or use \"auto\""
            )
        })?;
        validate_filter_rules(
            "",
            &FilterFields {
                night_confidence_threshold: self.night_confidence_threshold,
                label_thresholds: Some(&self.label_thresholds),
                night_label_thresholds: Some(&self.night_label_thresholds),
                person_aspect: self.person_aspect,
                min_box_area_frac: self.min_box_area_frac,
                suppress_overlaps: Some(&self.suppress_overlaps),
                static_suppression: Some(&self.static_suppression),
            },
        )?;
        validate_model_entries(&self.models)?;
        validate_verify(self.verify.as_ref(), &self.models)?;
        self.collect.validate(&self.data_root())?;
        self.training.validate()?;
        let b = &self.benchmark;
        check_range("benchmark.warmup", b.warmup, 0, MAX_BENCH_ITERATIONS)?;
        check_range(
            "benchmark.repeat_per_image",
            b.repeat_per_image,
            0,
            MAX_BENCH_ITERATIONS,
        )?;
        for (field, w) in [
            ("benchmark.weights.accuracy", b.weights.accuracy),
            ("benchmark.weights.speed", b.weights.speed),
        ] {
            if !(w.is_finite() && (0.0..=1.0).contains(&w)) {
                bail!("{field}: must be between 0 and 1, got {w}");
            }
        }
        b.burst.validate()?;
        Ok(())
    }
}

/// Error of an empty models list.
const NO_MODELS: &str = "models: at least one model is required; add one on the Config page \
     (Add a model by path), with `blue-onyx-prism add-model --path <file>`, or fetch the default \
     with `blue-onyx-prism download-models --name IPcam-general --add-to-config`";

/// Checks of a config the server runs with: [`Config::validate`], at least one model, at least
/// one enabled model and a `default_model` that names a configured model.
pub fn validate_config(c: &Config) -> Result<()> {
    use anyhow::bail;
    c.validate()?;
    if c.models.is_empty() {
        bail!("{NO_MODELS}");
    }
    if !c.models.iter().any(|m| m.enabled) {
        bail!(
            "models: at least one model must be enabled; tick Load for a model on the Models \
             card (or set \"enabled\": true)"
        );
    }
    if let Some(name) = &c.default_model
        && c.default_model_index().is_none()
    {
        bail!(
            "default_model: '{name}' is not one of the configured models (renamed or \
             removed?); pick one of the configured models or clear default_model"
        );
    }
    Ok(())
}
