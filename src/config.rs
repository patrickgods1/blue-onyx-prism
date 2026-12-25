//! Service configuration: a JSON file next to the executable, merged with CLI flags.
//! Merge rule: a flag given on the command line overrides the file value (`cli::merge_cli`; an
//! absent flag leaves the file value alone), the result is validated and written back to the
//! file, except the one-off flags (`--force-cpu`, `--save-ref-image`), which apply to that run
//! only, to its end or until a page switches them off, and are never written back
//! ([`Config::one_off_flags`]).

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::model::ModelFamilyKind;
use crate::model::enhance::{Preprocess, PreprocessModes};
use crate::model::filters::OverlapRule;
use crate::static_memory::StaticSuppression;

mod detection_clients;
pub use detection_clients::{DetectionClients, MAX_DETECTION_CLIENTS};

pub const CONFIG_FILE: &str = "blue_onyx_prism_config.json";
pub const SERVICE_CONFIG_FILE: &str = "blue_onyx_prism_config_service.json";
/// Config file names used before the project was renamed from Blue Onyx OpenVINO.
const LEGACY_CONFIG_FILE: &str = "blue_onyx_openvino_config.json";
const LEGACY_SERVICE_CONFIG_FILE: &str = "blue_onyx_openvino_config_service.json";

/// Layout version of the config file ([`Config::format`]), written on every save. Bumped only
/// when an older build would misread a file of this build (a key that changes meaning, a value
/// it cannot parse) or a stored value has to move once; a new key keeps it, older builds ignore
/// unknown keys. 0.2.0 wrote no `format`: a file without one is format 1 ([`FORMAT_ABSENT`]).
///
/// - 2 (S2b): the default of `max_image_pixels` moved from 50 MP to 24 MP. A file of format 1
///   holding exactly the old default gets the new one at load ([`format_moves`] names it for the
///   start's log, and the start writes the file once in this format); any other value stays.
pub const CONFIG_FORMAT: u32 = 2;

/// The format of a config file that names none: what 0.2.0 and every build up to format 1 wrote.
pub const FORMAT_ABSENT: u32 = 1;

/// The first format whose `max_image_pixels` of `50000000` is the user's own choice.
const PIXELS_MOVED_IN: u32 = 2;

fn format_absent() -> u32 {
    FORMAT_ABSENT
}

/// The values a load of `text` (a config file) moves on purpose because the file is of an older
/// format, one sentence each for the start's log; empty for a file of this format, one that
/// keeps every value, or text that is not a config. Pure: [`Config`]'s deserializer makes the
/// same moves ([`Config::upgrade_format`]).
pub fn format_moves(text: &str) -> Vec<String> {
    #[derive(Deserialize)]
    struct Head {
        format: Option<serde_json::Value>,
        max_image_pixels: Option<serde_json::Value>,
    }
    let Ok(head) = serde_json::from_str::<Head>(text) else {
        return Vec::new();
    };
    let format = match head.format {
        None => u64::from(FORMAT_ABSENT),
        Some(v) => match v.as_u64() {
            Some(f) => f,
            None => return Vec::new(),
        },
    };
    let old = crate::image::OLD_MAX_IMAGE_PIXELS_DEFAULT;
    let mut out = Vec::new();
    if format < u64::from(PIXELS_MOVED_IN)
        && head.max_image_pixels.and_then(|v| v.as_u64()) == Some(old)
    {
        out.push(format!(
            "max_image_pixels moved from {old} (the old default) to {}, the new default (the \
             largest frame any client can make the server decode); if a camera sends larger \
             frames (an 8K camera is 33177600 pixels), set max_image_pixels again in the config \
             file",
            crate::image::MAX_IMAGE_PIXELS_DEFAULT
        ));
    }
    out
}

/// Log every value of [`format_moves`] for the config file at `path` (text `text`), through
/// [`crate::logbuf::early`] (also before logging is set up). The one place a move is logged:
/// every load that may be saved back goes through it ([`Config::load`], the config store's
/// disk check), so no file's value moves without a line in the log.
pub fn log_format_moves(path: &Path, text: &str) {
    for m in format_moves(text) {
        crate::logbuf::early(
            tracing::Level::WARN,
            format!("config {}: {m}", path.display()),
        );
    }
}

/// The `format` of the config text, when it is a JSON object with a whole-number `format`.
fn file_format(text: &str) -> Option<u64> {
    #[derive(Deserialize)]
    struct Head {
        format: Option<serde_json::Value>,
    }
    serde_json::from_str::<Head>(text).ok()?.format?.as_u64()
}

/// The format of the config text when a later version wrote it (above [`CONFIG_FORMAT`]); None
/// for this format, an older one, or text that is not a config.
pub fn later_format(text: &str) -> Option<u64> {
    file_format(text).filter(|&f| f > u64::from(CONFIG_FORMAT))
}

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

/// Why a config of format `found` (a later one than [`CONFIG_FORMAT`]) is refused, and what to do.
pub fn newer_format_error(found: u64) -> anyhow::Error {
    anyhow::anyhow!(
        "format: the file was written by a later version of Blue Onyx Prism (config format \
         {found}; this version reads format {CONFIG_FORMAT} and older), so its settings may mean \
         something this version does not know; it is left as it is. Install that later version \
         again, or start this one with --config <another file> (a backup of the file from before \
         the upgrade works)"
    )
}

/// Rename `dir/legacy` to `dir/current` when only the legacy file exists. Returns the path to use.
fn migrate_legacy(dir: &Path, current: &str, legacy: &str) -> PathBuf {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum LogLevel {
    Trace,
    Debug,
    #[default]
    Info,
    Warn,
    Error,
}

impl LogLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            LogLevel::Trace => "trace",
            LogLevel::Debug => "debug",
            LogLevel::Info => "info",
            LogLevel::Warn => "warn",
            LogLevel::Error => "error",
        }
    }
}

/// Format of the log files under `log_path` (`log_format`). The console always gets text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase", try_from = "String")]
pub enum LogFormat {
    /// Human-readable lines (the default).
    #[default]
    Text,
    /// One JSON object per line (timestamp, level, target, fields), for log shippers.
    Json,
}

impl LogFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            LogFormat::Text => "text",
            LogFormat::Json => "json",
        }
    }
}

impl TryFrom<String> for LogFormat {
    type Error = anyhow::Error;
    fn try_from(s: String) -> Result<Self> {
        s.parse()
    }
}

impl std::str::FromStr for LogFormat {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "text" => Ok(LogFormat::Text),
            "json" => Ok(LogFormat::Json),
            other => anyhow::bail!("log_format: must be \"text\" or \"json\", got '{other}'"),
        }
    }
}

impl std::str::FromStr for LogLevel {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "trace" => LogLevel::Trace,
            "debug" => LogLevel::Debug,
            "info" => LogLevel::Info,
            "warn" | "warning" => LogLevel::Warn,
            "error" => LogLevel::Error,
            other => anyhow::bail!(
                "unknown log level '{other}'; use one of trace, debug, info, warn, error"
            ),
        })
    }
}

/// A confidence threshold rounded to 2 decimals (the precision the UI, the benchmark's
/// "rounded down to 0.01" picks and the config file use), as the nearest `f32`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "narrowing the f64 form of an f32 back to f32 is the point (nearest f32)"
)]
pub fn round_threshold(t: f32) -> f32 {
    round_threshold_f64(t) as f32
}

/// [`round_threshold`] as the `f64` to put in JSON: `0.35`, not `0.3499999940395355` (what an
/// `f32` widened to `f64` prints).
pub fn round_threshold_f64(t: f32) -> f64 {
    if !t.is_finite() {
        return t as f64;
    }
    (t as f64 * 100.0).round() / 100.0
}

/// An `f32` as the `f64` with the same shortest decimal form (`0.45f32` -> `0.45`), so values
/// that pass through `serde_json::Value` (which stores `f64`) print as typed.
pub fn clean_f32(x: f32) -> f64 {
    if !x.is_finite() {
        return x as f64;
    }
    format!("{x}").parse::<f64>().unwrap_or(x as f64)
}

/// Serializers for threshold fields (see [`round_threshold_f64`] and [`clean_f32`]).
pub mod thr {
    use serde::Serializer;
    pub fn ser<S: Serializer>(t: &f32, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(super::round_threshold_f64(*t))
    }
    pub fn ser_opt<S: Serializer>(t: &Option<f32>, s: S) -> Result<S::Ok, S::Error> {
        match t {
            Some(t) => s.serialize_some(&super::round_threshold_f64(*t)),
            None => s.serialize_none(),
        }
    }
    pub fn ser_clean<S: Serializer>(t: &f32, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(super::clean_f32(*t))
    }
    pub fn ser_opt_clean<S: Serializer>(t: &Option<f32>, s: S) -> Result<S::Ok, S::Error> {
        match t {
            Some(t) => s.serialize_some(&super::clean_f32(*t)),
            None => s.serialize_none(),
        }
    }
    pub fn ser_opt_pair_clean<S: Serializer>(
        t: &Option<[f32; 2]>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        match t {
            Some([a, b]) => s.serialize_some(&[super::clean_f32(*a), super::clean_f32(*b)]),
            None => s.serialize_none(),
        }
    }
    fn clean_map(m: &super::BTreeMap<String, f32>) -> super::BTreeMap<&str, f64> {
        m.iter()
            .map(|(k, v)| (k.as_str(), super::clean_f32(*v)))
            .collect()
    }
    pub fn ser_map_clean<S: Serializer>(
        m: &super::BTreeMap<String, f32>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        serde::Serialize::serialize(&clean_map(m), s)
    }
    /// A map of thresholds with each value rounded like [`ser`] (`device_thresholds`).
    pub fn ser_map<S: Serializer>(
        m: &super::BTreeMap<String, f32>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let rounded: super::BTreeMap<&str, f64> = m
            .iter()
            .map(|(k, v)| (k.as_str(), super::round_threshold_f64(*v)))
            .collect();
        serde::Serialize::serialize(&rounded, s)
    }
    pub fn ser_opt_map_clean<S: Serializer>(
        m: &Option<super::BTreeMap<String, f32>>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        match m {
            Some(m) => s.serialize_some(&clean_map(m)),
            None => s.serialize_none(),
        }
    }
}

/// One model entry. Relative paths resolve against the executable directory.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ModelConfig {
    /// Name used in `/v1/vision/custom/{name}`; defaults to the file stem.
    pub name: Option<String>,
    /// `.xml` (OpenVINO IR, with `.bin` beside it) or `.onnx`.
    pub path: PathBuf,
    pub family: ModelFamilyKind,
    /// YAML with a `NAMES:` list. Defaults to `<stem>.yaml` next to the model, then COCO-80.
    pub classes: Option<PathBuf>,
    /// Per-model device override, same syntax as the global `device` ("GPU", "openvino:cpu",
    /// ...). None = global setting.
    pub device: Option<String>,
    /// Per-model confidence threshold (None = global). Kept rounded to 2 decimals.
    #[serde(serialize_with = "thr::ser_opt")]
    pub confidence_threshold: Option<f32>,
    /// Confidence profiles: the threshold to use when this model runs on a given device, keyed
    /// by canonical device spec ([`device_threshold_key`], e.g. `ort:coreml`,
    /// `openvino:gpu.1`). The device that actually loaded picks its entry
    /// ([`ModelConfig::threshold_on`]); a device without one uses `confidence_threshold`, then
    /// the global value. Kept rounded to 2 decimals. Applies at once.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        serialize_with = "thr::ser_map"
    )]
    pub device_thresholds: BTreeMap<String, f32>,
    pub object_filter: Option<Vec<String>>,
    /// Compile on first request instead of at startup. That request (and every one until the
    /// model is ready) is answered at once with "Model 'x' is initializing", never queued.
    pub lazy: bool,
    /// Per-model inference precision hint on GPU ("f16" default, "f32" escape hatch).
    pub gpu_precision: Option<String>,
    /// Load this model at startup. Disabled models stay in the config but are not loaded or
    /// served.
    pub enabled: bool,
    /// Concurrent inferences of this model (None = the global `inflight`). Model reload.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inflight: Option<usize>,
    /// OpenVINO GPU compile hint of this model, `latency` or `throughput` (None = the global
    /// `performance_hint`; [`crate::profile::Profile::tuning_with`]). Model reload.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub performance_hint: Option<crate::profile::PerformanceHint>,
    /// Night / IR false-positive rules ([`crate::model::filters`]); None = the global value.
    /// Maps (`label_thresholds`, `night_label_thresholds`) are merged over the global ones
    /// (this model's entries win); the other fields replace the global value. Applies at once.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "thr::ser_opt_clean"
    )]
    pub night_confidence_threshold: Option<f32>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "thr::ser_opt_map_clean"
    )]
    pub label_thresholds: Option<BTreeMap<String, f32>>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "thr::ser_opt_map_clean"
    )]
    pub night_label_thresholds: Option<BTreeMap<String, f32>>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "thr::ser_opt_pair_clean"
    )]
    pub person_aspect: Option<[f32; 2]>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "thr::ser_opt_clean"
    )]
    pub min_box_area_frac: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suppress_overlaps: Option<Vec<OverlapRule>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub static_suppression: Option<StaticSuppression>,
    /// Image enhancement before the model's resize ([`crate::model::enhance`]); None = the
    /// global `preprocess`. Applies at once.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preprocess: Option<Preprocess>,
    /// Enhancement on night / IR frames, replacing `preprocess` there; None = the global
    /// `night_preprocess`. Applies at once.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub night_preprocess: Option<Preprocess>,
    /// Another configured model that answers this model's night / IR frames (scene `night` or
    /// `ir`, see [`crate::image_stats`]): the decoded frame is forwarded to its worker and its
    /// result returned. It must not have a `night_model` itself. Falls back to this model when
    /// the night model is not served or not ready. Applies at once.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub night_model: Option<String>,
    /// This model's confidence threshold on night / IR frames, replacing its threshold (and its
    /// device profile) there: lower or higher, unlike `night_confidence_threshold`, which only
    /// raises it. The "same model, other threshold" choice of the Night model column; on frames
    /// forwarded to a `night_model`, that model's own value applies. None = off. Kept rounded
    /// to 2 decimals. Applies at once.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "thr::ser_opt_clean"
    )]
    pub night_threshold: Option<f32>,
    /// Verifier cascade ([`crate::verify`]): another configured model checks this model's
    /// candidate boxes; None = the global `verify`. Applies at once.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify: Option<crate::verify::VerifyConfig>,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            name: None,
            path: PathBuf::new(),
            family: ModelFamilyKind::Auto,
            classes: None,
            device: None,
            confidence_threshold: None,
            device_thresholds: BTreeMap::new(),
            object_filter: None,
            lazy: false,
            gpu_precision: None,
            enabled: true,
            inflight: None,
            performance_hint: None,
            night_confidence_threshold: None,
            label_thresholds: None,
            night_label_thresholds: None,
            person_aspect: None,
            min_box_area_frac: None,
            suppress_overlaps: None,
            static_suppression: None,
            preprocess: None,
            night_preprocess: None,
            night_model: None,
            night_threshold: None,
            verify: None,
        }
    }
}

impl Config {
    /// The enhancement modes of model `m`: its own `preprocess` / `night_preprocess` over the
    /// global ones (each field separately; an unset night mode means `preprocess`).
    pub fn preprocess_modes(&self, m: &ModelConfig) -> PreprocessModes {
        PreprocessModes {
            preprocess: m.preprocess.or(self.preprocess).unwrap_or_default(),
            night_preprocess: m.night_preprocess.or(self.night_preprocess),
        }
    }
}

/// The canonical key of a confidence profile ([`ModelConfig::device_thresholds`]) for the
/// device spec `raw`: parsed with [`crate::backend::spec::parse`] and printed in canonical form
/// (`GPU` -> `openvino:gpu`, `ORT:CoreML` -> `ort:coreml`). `auto` is an error: a profile is
/// for one device.
pub fn device_threshold_key(raw: &str) -> Result<String> {
    use crate::backend::spec::DeviceSpec;
    match crate::backend::spec::parse(raw)? {
        DeviceSpec::Auto => anyhow::bail!(
            "'{}': a confidence profile is for one device, not auto; name the device it was \
             measured on, e.g. openvino:cpu or ort:coreml",
            raw.trim()
        ),
        DeviceSpec::Device(d) => Ok(d.to_string()),
    }
}

/// The concrete device of a spec string with the index filled in (`openvino:gpu` and
/// `openvino:gpu.0` compare equal); None for `auto` and specs that do not parse.
fn profile_device(spec: &str) -> Option<crate::backend::spec::Device> {
    crate::backend::spec::parse(spec)
        .ok()?
        .device()
        .map(|d| d.with_default_index(0))
}

/// The profile entry of `map` ([`ModelConfig::device_thresholds`]) for `device` (a spec such as
/// the loaded `DeviceInfo.spec`), with its key: the exact key first, then a key naming the same
/// device, where no index means index 0 (`openvino:gpu` == `openvino:gpu.0`, `ort:cuda` ==
/// `ort:cuda:0`) and any spelling `spec::parse` accepts (`GPU`). None when no entry matches or
/// `device` is `auto` / not a spec.
pub fn lookup_device_threshold_entry<'a>(
    map: &'a BTreeMap<String, f32>,
    device: &str,
) -> Option<(&'a str, f32)> {
    if let Some((k, t)) = map.get_key_value(device) {
        return Some((k.as_str(), *t));
    }
    map.iter()
        .find(|(k, _)| same_device(k, device))
        .map(|(k, t)| (k.as_str(), *t))
}

/// Whether two device spec strings name the same concrete device: any spelling
/// [`crate::backend::spec::parse`] accepts (`GPU` == `openvino:gpu`), no index = index 0
/// (`openvino:gpu` == `openvino:gpu.0`, `ort:cuda` == `ort:cuda:0`). False when either is
/// `auto` or does not parse.
pub fn same_device(a: &str, b: &str) -> bool {
    match (profile_device(a), profile_device(b)) {
        (Some(x), Some(y)) => x == y,
        _ => false,
    }
}

/// The threshold of `map`'s profile for `device` ([`lookup_device_threshold_entry`]).
pub fn lookup_device_threshold(map: &BTreeMap<String, f32>, device: &str) -> Option<f32> {
    lookup_device_threshold_entry(map, device).map(|(_, t)| t)
}

/// Where an effective confidence threshold comes from ([`ModelConfig::threshold_on`]).
/// Serializes as its [`ThresholdSource::label`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThresholdSource {
    /// The model's profile for this device (the profile's key, canonical spec).
    Device(String),
    /// The model's own `confidence_threshold`.
    Model,
    /// The global `confidence_threshold`.
    Global,
    /// The model's `night_threshold` (a night / IR frame).
    Night,
}

impl ThresholdSource {
    /// "profile for ort:coreml", "model" or "global".
    pub fn label(&self) -> String {
        match self {
            ThresholdSource::Device(d) => format!("profile for {d}"),
            ThresholdSource::Model => "model".into(),
            ThresholdSource::Global => "global".into(),
            ThresholdSource::Night => "night threshold".into(),
        }
    }
}

impl std::fmt::Display for ThresholdSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.label())
    }
}

impl Serialize for ThresholdSource {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.label())
    }
}

impl ModelConfig {
    /// The confidence threshold this model uses on `device` (the spec that loaded, e.g.
    /// `DeviceInfo.spec`; None = not known yet), and where it comes from: the device's profile
    /// ([`lookup_device_threshold_entry`]), else the model's `confidence_threshold`, else
    /// `global`.
    pub fn threshold_on(&self, device: Option<&str>, global: f32) -> (f32, ThresholdSource) {
        if let Some((k, t)) =
            device.and_then(|d| lookup_device_threshold_entry(&self.device_thresholds, d))
        {
            return (t, ThresholdSource::Device(k.to_string()));
        }
        match self.confidence_threshold {
            Some(t) => (t, ThresholdSource::Model),
            None => (global, ThresholdSource::Global),
        }
    }

    pub fn effective_name(&self) -> String {
        self.name.clone().unwrap_or_else(|| {
            self.path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "model".to_string())
        })
    }

    /// The name requests and config entries compare by:
    /// [`crate::model::name::normalize_name`] of [`Self::effective_name`] (QA-205).
    pub fn key(&self) -> String {
        crate::model::name::normalize_name(&self.effective_name())
    }

    /// Whether this entry is the model `name` (any case, with or without `.onnx` / `.xml`).
    pub fn is_named(&self, name: &str) -> bool {
        self.key() == crate::model::name::normalize_name(name)
    }
}

/// `remote = "Self"`: the derives become the inherent `Config::serialize` / `Config::deserialize`,
/// and the trait impls below wrap them (the deserializer resolves `timezone` against the retired
/// `log_timezone`). Call `serde_json` and friends, never the inherent functions, outside tests.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, remote = "Self")]
pub struct Config {
    /// Layout version of the file ([`CONFIG_FORMAT`]; absent = [`FORMAT_ABSENT`]). A parse moves
    /// an older one's values ([`Config::upgrade_format`]) and makes it the current one; every
    /// save writes the current one; a file of a later format is refused at load
    /// ([`newer_format_error`]) rather than misread and then written over.
    #[serde(default = "format_absent")]
    pub format: u32,
    pub port: u16,
    /// Address the HTTP and HTTPS listeners bind (`0.0.0.0` = every IPv4 interface, plus
    /// `[::1]` for `localhost`). `127.0.0.1` keeps the service local to this machine. Process
    /// restart.
    pub bind_address: std::net::IpAddr,
    /// Port of the HTTPS listener (web UI; [`crate::tls`]), default
    /// [`crate::DEFAULT_HTTPS_PORT`]. Must differ from `port`. Process restart.
    pub https_port: u16,
    /// The HTTPS listener's own certificate (PEM, the chain allowed: leaf first) instead of the
    /// generated self-signed one; set together with `tls_key_path`. Used as given, never written;
    /// a relative path is under the data root. Config file / command line only, never
    /// web-editable ([`crate::config_form::FILE_ONLY_SETTINGS`]). Process restart.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tls_cert_path: Option<PathBuf>,
    /// The private key (PEM: PKCS#8, PKCS#1 or SEC1) of `tls_cert_path`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tls_key_path: Option<PathBuf>,
    /// Retired: earlier versions served the admin pages to other machines with the admin token
    /// when this was true. Read from old files only (never written: `skip_serializing`) and
    /// otherwise ignored: every browser signs in with an account over HTTPS now. True in the file
    /// at start means a warning and a one-time rotation of the API token
    /// ([`crate::admin_token::rotate_once_after_remote_admin`]), whose old value travelled in a
    /// cookie over plain HTTP.
    #[serde(default, skip_serializing)]
    pub allow_remote_admin: bool,
    /// Host names (no scheme, port or path; at most [`MAX_ALLOWED_HOSTS`]) the admin routes
    /// answer under, besides IP addresses and `localhost`: the defence against DNS rebinding
    /// (`server::guard`). The name a reverse proxy or `http://nas.local:32168` arrives with
    /// goes here, also to sign in from a browser under that name. Stored lower-case. Applies
    /// at once.
    pub allowed_hosts: Vec<String>,
    /// Networks (CIDR such as `100.64.0.0/10`, a bare address = `/32` or `/128`; at most
    /// [`MAX_ALLOWED_NETWORKS`]) this server answers besides its local network (loopback,
    /// link-local and the subnets of this machine's interfaces, its default gateways refused):
    /// e.g. a VPN such as Tailscale. Every other client is refused on every route, before
    /// anything is read (`server::network`). Only an exact single-address entry lets a default
    /// gateway in. Config file only, never web-editable
    /// ([`crate::config_form::FILE_ONLY_SETTINGS`]). Stored in network form
    /// (`192.168.5.7/24` -> `192.168.5.0/24`). Applies at once.
    pub allowed_networks: Vec<String>,
    /// Who may call the detection API (`/v1/vision/*`) besides the network rule:
    /// `"this machine"`, `"lan"` or a list of addresses ([`DetectionClients`]). Absent = `lan`
    /// in a container (`BOP_IN_CONTAINER`), else `this machine`. Config file only, never
    /// web-editable ([`crate::config_form::FILE_ONLY_SETTINGS`]). Applies at once.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detection_clients: Option<DetectionClients>,
    /// How long a request may wait in the queue + processing before it is dropped (the only
    /// request timeout; the HTTP handler waits this plus a 500 ms grace for the worker).
    pub request_timeout_secs: u64,
    /// 0 = auto-size from timeout and measured inference time.
    pub worker_queue_size: usize,
    /// Global inference device spec (`backend::spec`): "auto" (default: best runtime and device
    /// for the hardware), "openvino:gpu.1", "ort:cuda", "ort:coreml", ... Legacy "GPU", "GPU.N"
    /// and "CPU" keep meaning OpenVINO.
    pub device: String,
    pub gpu_index: u32,
    /// Use the best CPU option: OpenVINO CPU, or ONNX Runtime CPU when OpenVINO is missing.
    pub force_cpu: bool,
    /// Compiled-model cache directory (relative to exe dir). Empty disables caching.
    pub cache_dir: String,
    /// Directory holding the OpenVINO runtime (archive layout). None = `openvino` in the data root,
    /// else the system's. File and command line only, see `onnxruntime_dir`. Process restart once
    /// this process has loaded one.
    pub openvino_dir: Option<PathBuf>,
    /// Directory holding the ONNX Runtime library; a file is refused (`ORT_DYLIB_PATH` may name
    /// one). None = `ORT_DYLIB_PATH`, then `<exe_dir>/onnxruntime`. It decides what the process
    /// loads, so like `openvino_dir` and `download_dir` it is set in this file or on the
    /// command line only, never through a web form. Process restart.
    pub onnxruntime_dir: Option<PathBuf>,
    /// Kept rounded to 2 decimals ([`round_threshold`]).
    #[serde(serialize_with = "thr::ser")]
    pub confidence_threshold: f32,
    #[serde(serialize_with = "thr::ser_clean")]
    pub nms_iou: f32,
    /// Only report these labels (case-insensitive). Empty = all.
    pub object_filter: Vec<String>,
    /// Minimum score on night / IR frames ([`crate::image_stats::Scene`]); raises, never lowers,
    /// the threshold. None = off. Applies at once.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "thr::ser_opt_clean"
    )]
    pub night_confidence_threshold: Option<f32>,
    /// Minimum score per label (`{"person": 0.6}`, case-insensitive). Applies at once.
    #[serde(
        skip_serializing_if = "BTreeMap::is_empty",
        serialize_with = "thr::ser_map_clean"
    )]
    pub label_thresholds: BTreeMap<String, f32>,
    /// Minimum score per label on night / IR frames. Applies at once.
    #[serde(
        skip_serializing_if = "BTreeMap::is_empty",
        serialize_with = "thr::ser_map_clean"
    )]
    pub night_label_thresholds: BTreeMap<String, f32>,
    /// Allowed width / height of a `person` box, `[min, max]` (suggested `[0.2, 0.9]`). None =
    /// off. Applies at once.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "thr::ser_opt_pair_clean"
    )]
    pub person_aspect: Option<[f32; 2]>,
    /// Drop boxes smaller than this share of the image area. None = off. Applies at once.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "thr::ser_opt_clean"
    )]
    pub min_box_area_frac: Option<f32>,
    /// Drop a box of one label that overlaps a box of another (`person` on `potted plant`).
    /// Applies at once.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub suppress_overlaps: Vec<OverlapRule>,
    /// Suppress boxes that repeat at the same place ([`crate::static_memory`]). Off by
    /// default. Applies at once.
    #[serde(skip_serializing_if = "StaticSuppression::is_default")]
    pub static_suppression: StaticSuppression,
    /// Image enhancement before the model's resize: `none`, `grayscale`, `gamma:<g>`,
    /// `clahe[:<clip>[,<tiles>]]` ([`crate::model::enhance`]). None = off. Applies at once.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preprocess: Option<Preprocess>,
    /// Enhancement on night / IR frames, replacing `preprocess` there. None = `preprocess`.
    /// Applies at once.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub night_preprocess: Option<Preprocess>,
    /// Verifier cascade for every model without its own `verify` ([`crate::verify`]); the
    /// verifier model itself is never verified. None = off. Applies at once.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify: Option<crate::verify::VerifyConfig>,
    /// Dataset collector ([`crate::collect`], `docs/training/collect.md`): saves frames with what the
    /// model saw for review and training. Off by default. Applies at once.
    #[serde(skip_serializing_if = "crate::collect::CollectConfig::is_default")]
    pub collect: crate::collect::CollectConfig,
    /// Model training ([`crate::training`], docs/training/train.md): where runs go, the review
    /// exports offered, dataset defaults. Read when a run is queued. Applies at once.
    #[serde(skip_serializing_if = "crate::training::TrainingConfig::is_default")]
    pub training: crate::training::TrainingConfig,
    pub log_level: LogLevel,
    /// Directory of the daily rolling log files (None = stdout only). Relative paths resolve
    /// against the exe dir. Process restart.
    pub log_path: Option<PathBuf>,
    /// Format of the log files under `log_path`: `"text"` (default) or `"json"` (one object
    /// per line, for log shippers); the console stays text. An unknown value is a parse error
    /// naming the key. Process restart.
    pub log_format: LogFormat,
    /// The time zone of log timestamps, file and folder names and every time shown to people
    /// ([`crate::clock`]): `"local"` (default, this computer's zone), `"utc"`, an IANA name
    /// (`"America/Los_Angeles"`) or a fixed offset (`"+08:00"`). Timestamps stored inside
    /// records stay UTC. An unknown value is a parse error naming the key. Applies at once
    /// ([`crate::clock::change`]). A file without it takes the retired `log_timezone`, except
    /// that key's old default `"utc"` (every save wrote it), which means `"local"` (the
    /// `Deserialize` impl).
    #[serde(default = "timezone_unset")]
    pub timezone: crate::clock::Zone,
    /// Retired: the zone of log timestamps only, before `timezone` covered names and views.
    /// Read from old files only (never written: `skip_serializing`) and folded into `timezone`
    /// while the file is read; always None afterwards.
    #[serde(default, skip_serializing)]
    pub log_timezone: Option<crate::clock::Zone>,
    /// Save annotated images here (optional).
    pub save_image_path: Option<PathBuf>,
    pub save_ref_image: bool,
    /// Delete saved images older than this many days (0 = keep forever). Applies at once.
    pub save_image_max_age_days: u32,
    /// Keep the saved-image folder under this many MB, oldest files deleted first
    /// (0 = unlimited). Applies at once.
    pub save_image_max_mb: u64,
    /// CPU inference threads (0 = all physical cores but one on machines with at least 4 cores,
    /// every core on smaller ones; the OS and the desktop keep a core; see
    /// [`crate::backend::cpu_threads`]). Restart.
    pub intra_threads: usize,
    /// Decode + preprocess threads shared by every model (0 = from the hardware profile:
    /// `clamp(cores / 2, 1, 8)`, at most 2 when every model runs on the CPU). Restart.
    pub preprocess_threads: usize,
    /// Concurrent inferences per model (0 = from the hardware profile and the model's device,
    /// see [`crate::profile::Profile::tuning_for`]); a model's own `inflight` wins. Restart.
    pub inflight: usize,
    /// ONNX Runtime sessions per model, one inference in flight each (0 = from the hardware
    /// profile: 2 for the default model on a machine with a discrete GPU of at least 4 GB and
    /// 8 GB of memory, else 1). Each session holds its own copy of the model. Restart.
    pub ort_sessions: usize,
    /// Cap of each ONNX Runtime CUDA / TensorRT session's memory arena, MB (`gpu_mem_limit`;
    /// None = no cap). Restart.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ort_gpu_mem_limit_mb: Option<u64>,
    /// `auto` (classify the hardware) or a forced class: `low`, `mid`, `high`. Restart.
    pub hardware_profile: crate::profile::HardwareProfile,
    /// OpenVINO compile hint for models on an OpenVINO GPU: `latency` (one stream, 2 in flight)
    /// or `throughput` (THROUGHPUT, in flight = `OPTIMAL_NUMBER_OF_INFER_REQUESTS` up to
    /// [`crate::profile::THROUGHPUT_INFLIGHT_CAP`]). None = the profile's (LATENCY on an
    /// integrated GPU, THROUGHPUT on a discrete Intel GPU). A model's own value wins. CPU, NPU
    /// and ONNX Runtime ignore it. Restart (a model's own value: model reload).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub performance_hint: Option<crate::profile::PerformanceHint>,
    pub models_dir: PathBuf,
    /// Download missing resources (runtimes, models) in the background at startup. `false`
    /// (air-gapped, Docker) only reports what is missing and the command to fetch it.
    pub auto_download: bool,
    /// Ask GitHub, at most once an hour while the home page is open, whether a newer release
    /// exists (`GET /v1/status/updateavailable`). `false`: no request leaves the machine; the
    /// route answers that the check is off. Read per request.
    pub check_updates: bool,
    /// Allow downloads over 500 MB (`resources::LARGE_DOWNLOAD_BYTES`), in practice the NVIDIA
    /// CUDA/cuDNN libraries. Off by default.
    pub allow_large_downloads: bool,
    /// Root for downloaded runtimes (`openvino/`, `onnxruntime/<flavor>/`, ...), relative to the
    /// exe dir. None = the exe dir. Model files go where each model's `path` points. File only,
    /// see `onnxruntime_dir`: libraries load from under this folder.
    pub download_dir: Option<PathBuf>,
    /// Largest image accepted for decoding, in pixels (width x height), checked from the image
    /// header before any pixel buffer is allocated; applies to detection requests, the test
    /// page, saved images and benchmark datasets. Applies at once.
    pub max_image_pixels: u64,
    /// Name of the model that serves `/v1/vision/detection`. None = first enabled entry.
    pub default_model: Option<String>,
    /// What the last "Use as default" replaced, for its one-click Revert
    /// ([`crate::training::switch`]). Never validated against `models`: the model it names may
    /// have been removed since, which Revert reports instead of a config that no longer loads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_default: Option<PreviousDefault>,
    pub models: Vec<ModelConfig>,
    /// Defaults of the benchmark (web UI Benchmark page and `benchmark` CLI).
    pub benchmark: BenchmarkConfig,
}

/// The record behind Revert ([`Config::previous_default`]). A Revert writes the opposite record
/// (the two sides swapped), so a second Revert redoes the switch and nothing is lost.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct PreviousDefault {
    /// The model a Revert goes back to (effective name).
    pub model: String,
    /// `default_model` as it was (None = the first enabled model).
    pub default_model: Option<String>,
    /// The default model the record was written for; a default changed by hand since then makes
    /// the record stale, and Revert is no longer offered.
    pub switched_to: String,
    /// The fields of `settings` the switch changed; only these go back.
    pub changed: Vec<String>,
    /// The entry of the model whose settings the switch changed, before the change; None when
    /// it changed none. Its name says which entry that is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub settings: Option<ModelConfig>,
    /// RFC 3339 time of the switch.
    pub at: String,
}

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

impl Default for Config {
    fn default() -> Self {
        Self {
            format: CONFIG_FORMAT,
            port: crate::DEFAULT_PORT,
            bind_address: std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED),
            https_port: crate::DEFAULT_HTTPS_PORT,
            tls_cert_path: None,
            tls_key_path: None,
            allow_remote_admin: false,
            allowed_hosts: Vec::new(),
            allowed_networks: Vec::new(),
            detection_clients: None,
            request_timeout_secs: 15,
            worker_queue_size: 0,
            device: "auto".to_string(),
            gpu_index: 0,
            force_cpu: false,
            cache_dir: "cache".to_string(),
            openvino_dir: None,
            onnxruntime_dir: None,
            confidence_threshold: 0.5,
            nms_iou: 0.5,
            object_filter: Vec::new(),
            night_confidence_threshold: None,
            label_thresholds: BTreeMap::new(),
            night_label_thresholds: BTreeMap::new(),
            person_aspect: None,
            min_box_area_frac: None,
            suppress_overlaps: Vec::new(),
            static_suppression: StaticSuppression::default(),
            preprocess: None,
            night_preprocess: None,
            verify: None,
            collect: crate::collect::CollectConfig::default(),
            training: crate::training::TrainingConfig::default(),
            log_level: LogLevel::Info,
            log_path: None,
            log_format: LogFormat::Text,
            timezone: crate::clock::Zone::Local,
            log_timezone: None,
            save_image_path: None,
            save_ref_image: false,
            save_image_max_age_days: DEFAULT_SAVE_IMAGE_MAX_AGE_DAYS,
            save_image_max_mb: DEFAULT_SAVE_IMAGE_MAX_MB,
            intra_threads: 0,
            preprocess_threads: 0,
            inflight: 0,
            ort_sessions: 0,
            ort_gpu_mem_limit_mb: None,
            hardware_profile: crate::profile::HardwareProfile::Auto,
            performance_hint: None,
            models_dir: PathBuf::from("models"),
            auto_download: true,
            check_updates: true,
            allow_large_downloads: false,
            download_dir: None,
            max_image_pixels: crate::image::MAX_IMAGE_PIXELS_DEFAULT,
            default_model: None,
            previous_default: None,
            models: Vec::new(),
            benchmark: BenchmarkConfig::default(),
        }
    }
}

/// What a file without `timezone` deserializes to before [`Config::deserialize`] resolves it: an
/// offset of 23:59:59, which no `timezone` value parses to (offsets are whole minutes up to
/// 23:59), so it can only mean "absent". It never leaves deserialization.
fn timezone_unset() -> crate::clock::Zone {
    const SECS: i32 = 24 * 3600 - 1;
    chrono::FixedOffset::east_opt(SECS)
        .map(crate::clock::Zone::Fixed)
        .unwrap_or_default()
}

impl Serialize for Config {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        Config::serialize(self, s)
    }
}

impl<'de> Deserialize<'de> for Config {
    /// The derived fields, then `timezone`: the file's value when present; else the retired
    /// `log_timezone` unless that is `"utc"` (the old default, which every save wrote, so it
    /// says nothing about a choice); else `"local"`. `log_timezone` is None afterwards.
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let mut c = Config::deserialize(d)?;
        let legacy = c.log_timezone.take();
        if c.timezone == timezone_unset() {
            c.timezone = legacy
                .filter(|z| *z != crate::clock::Zone::Utc)
                .unwrap_or_default();
        }
        c.upgrade_format();
        Ok(c)
    }
}

impl Config {
    /// The moves of a parsed file of an older format (see [`CONFIG_FORMAT`] and
    /// [`format_moves`], which names them), then the current format. A later format is left as
    /// it is, for [`Config::validate`] to refuse.
    fn upgrade_format(&mut self) {
        if self.format >= CONFIG_FORMAT {
            return;
        }
        if self.format < PIXELS_MOVED_IN
            && self.max_image_pixels == crate::image::OLD_MAX_IMAGE_PIXELS_DEFAULT
        {
            self.max_image_pixels = crate::image::MAX_IMAGE_PIXELS_DEFAULT;
        }
        self.format = CONFIG_FORMAT;
    }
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

    /// The in-memory form of a config as it is saved and loaded: every model named
    /// ([`Self::fill_model_names`]) and the confidence thresholds rounded to 2 decimals
    /// ([`round_threshold`]). The config store keeps configs normalized so a reloaded file
    /// compares equal to what was saved.
    pub fn normalize(&mut self) {
        self.fill_model_names();
        let mut hosts: Vec<String> = Vec::with_capacity(self.allowed_hosts.len());
        for h in self.allowed_hosts.iter().map(|h| normalized_host(h)) {
            if !hosts.contains(&h) {
                hosts.push(h);
            }
        }
        self.allowed_hosts = hosts;
        self.allowed_networks = normalized_networks(&self.allowed_networks);
        self.detection_clients = self
            .detection_clients
            .as_ref()
            .map(DetectionClients::normalized);
        self.confidence_threshold = round_threshold(self.confidence_threshold);
        for m in &mut self.models {
            m.confidence_threshold = m.confidence_threshold.map(round_threshold);
            m.device_thresholds = normalized_profiles(&m.device_thresholds);
        }
        self.move_default_https_port();
    }

    /// `https_port` still at its default ([`crate::DEFAULT_HTTPS_PORT`]) while `port` is that
    /// same port: moved to the next port up. Configs from before the HTTPS
    /// listener existed have no `https_port`, and 32169 was a common choice of `port` (the old
    /// MSI docs suggested it), so without this such an install would refuse to start after an
    /// upgrade. Any other clash is the user's own two values and stays refused
    /// ([`validate_https`]).
    pub fn move_default_https_port(&mut self) {
        if self.port == crate::DEFAULT_HTTPS_PORT && self.https_port == crate::DEFAULT_HTTPS_PORT {
            let moved = crate::DEFAULT_HTTPS_PORT + 1;
            tracing::warn!(
                port = self.port,
                https_port = moved,
                "port is {}, the default HTTPS port, so the web UI's HTTPS listener uses {} \
                 instead; set \"https_port\" in the config to choose another",
                self.port,
                moved
            );
            self.https_port = moved;
        }
    }

    /// Give every model entry without a `name` its [`ModelConfig::effective_name`] (the file
    /// stem), so the JSON and every model list show it. Names that are set are kept.
    pub fn fill_model_names(&mut self) {
        for m in &mut self.models {
            if m.name.as_deref().is_none_or(|n| n.trim().is_empty()) {
                m.name = None;
                m.name = Some(m.effective_name());
            }
        }
    }

    /// The model that serves `/v1/vision/detection`.
    pub fn default_model_index(&self) -> Option<usize> {
        match &self.default_model {
            Some(name) => self.model_index(name),
            None => (!self.models.is_empty()).then_some(0),
        }
    }

    /// Models that are loaded at startup (`enabled`), in config order.
    pub fn enabled_models(&self) -> impl Iterator<Item = &ModelConfig> {
        self.models.iter().filter(|m| m.enabled)
    }

    /// Index into `models` of the model that will actually serve `/v1/vision/detection`:
    /// `default_model` when it names an enabled model, else the first enabled model.
    pub fn effective_default_index(&self) -> Option<usize> {
        self.default_model_index()
            .filter(|&i| self.models.get(i).is_some_and(|m| m.enabled))
            .or_else(|| self.models.iter().position(|m| m.enabled))
    }

    /// Append `model` unless an entry with the same normalized name or the same path already
    /// exists. Returns whether it was added.
    pub fn add_model_if_absent(&mut self, model: ModelConfig) -> bool {
        let new_name = model.key();
        let new_path = crate::resolve_path(&model.path);
        let exists = self
            .models
            .iter()
            .any(|m| m.key() == new_name || crate::resolve_path(&m.path) == new_path);
        if !exists {
            self.models.push(model);
        }
        !exists
    }

    pub fn request_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.request_timeout_secs.max(1))
    }

    /// Effective device string for a model, honoring `force_cpu`, per-model override and
    /// `gpu_index`. This is the string reported as the requested device; see
    /// [`Self::device_spec_for`] for the parsed form.
    ///
    /// `gpu_index > 0` fills in the index of a global GPU-like spec without one (legacy `GPU`
    /// becomes `GPU.N`, `ort:cuda` becomes `ort:cuda:N`); a per-model override is used verbatim.
    pub fn device_for(&self, m: &ModelConfig) -> String {
        if self.force_cpu {
            return "CPU".to_string();
        }
        if let Some(d) = &m.device {
            return d.clone();
        }
        if self.gpu_index > 0 {
            if self.device.trim().eq_ignore_ascii_case("gpu") {
                return format!("GPU.{}", self.gpu_index);
            }
            if let Ok(spec) = crate::backend::spec::parse(&self.device) {
                let indexed = spec.with_default_index(self.gpu_index);
                if indexed != spec {
                    return indexed.to_string();
                }
            }
        }
        self.device.clone()
    }

    /// Parsed device for a model: `force_cpu` -> `openvino:cpu`, else the per-model override,
    /// else the global device with `gpu_index` applied (see [`Self::device_for`]). The registry
    /// turns `force_cpu` into the best CPU option of the machine (`Runtimes::best_cpu`), which is
    /// `ort:cpu` when OpenVINO is missing.
    pub fn device_spec_for(&self, m: &ModelConfig) -> Result<crate::backend::DeviceSpec> {
        if self.force_cpu {
            return Ok(crate::backend::DeviceSpec::OPENVINO_CPU);
        }
        let field = if m.device.is_some() {
            format!("model '{}': device", m.effective_name())
        } else {
            "device".to_string()
        };
        crate::backend::spec::parse(&self.device_for(m)).with_context(|| field)
    }

    /// Root for downloaded runtimes and relative model paths: `download_dir` (resolved against
    /// the exe dir), else the exe dir.
    pub fn data_root(&self) -> PathBuf {
        self.download_dir
            .as_deref()
            .map(crate::resolve_path)
            .unwrap_or_else(crate::exe_dir)
    }

    /// `p` relative to [`Self::data_root`] when it lies under it (also under the root's
    /// canonical spelling, e.g. `/private/var` for `/var` on macOS), else `p` unchanged: how
    /// downloads and added models are stored in the config (`models/x.onnx`; QA-130).
    pub fn relative_to_data_root(&self, p: &Path) -> PathBuf {
        let root = self.data_root();
        if let Ok(rel) = p.strip_prefix(&root) {
            return rel.to_path_buf();
        }
        if let Ok(canon) = std::fs::canonicalize(&root)
            && let Ok(rel) = p.strip_prefix(&canon)
        {
            return rel.to_path_buf();
        }
        p.to_path_buf()
    }

    /// Position of the model entry named `name` ([`ModelConfig::is_named`]), enabled or not.
    pub fn model_index(&self, name: &str) -> Option<usize> {
        let key = crate::model::name::normalize_name(name);
        self.models.iter().position(|m| m.key() == key)
    }

    /// The model entry named `name` ([`Self::model_index`]).
    pub fn model(&self, name: &str) -> Option<&ModelConfig> {
        self.model_index(name).and_then(|i| self.models.get(i))
    }

    /// The model entry named `name`, mutable ([`Self::model_index`]).
    pub fn model_mut(&mut self, name: &str) -> Option<&mut ModelConfig> {
        self.model_index(name).and_then(|i| self.models.get_mut(i))
    }

    /// A model/classes/models_dir path: absolute as is, else under [`Self::data_root`].
    pub fn data_path(&self, p: &Path) -> PathBuf {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.data_root().join(p)
        }
    }

    /// The folder `openvino_dir` names (resolved against the exe dir), if OpenVINO is in it. One
    /// that is gone, empty or mistyped counts as not named, so that it never keeps the service
    /// from starting ([`crate::resources::provision::folder_warnings`] tells of it). The ONNX
    /// Runtime lookup has the same rule for `onnxruntime_dir`
    /// ([`crate::backend::libs::OrtLookup::source`]).
    pub(crate) fn usable_openvino_dir(&self) -> Option<PathBuf> {
        let dir = self.openvino_dir.as_deref().map(crate::resolve_path);
        dir.filter(|d| crate::backend::libs::holds_openvino(d))
    }

    /// OpenVINO install dir to use: [`Self::usable_openvino_dir`], else `<download_dir>/openvino`
    /// when `download_dir` is set and that exists. None = the exe dir's `openvino/`, then the
    /// system.
    pub fn openvino_dir_effective(&self) -> Option<PathBuf> {
        if let Some(d) = self.usable_openvino_dir() {
            return Some(d);
        }
        self.download_dir.as_ref()?;
        let d = self
            .data_root()
            .join(crate::backend::libs::BUNDLED_DIR_NAME);
        d.is_dir().then_some(d)
    }

    /// ONNX Runtime lookup options for this config (explicit dir and the install root).
    pub fn ort_options(&self) -> crate::backend::OrtOptions {
        // Process-wide like the library itself: every runtime is built from these options.
        crate::backend::vram::set_ort_session_limit_mb(self.ort_gpu_mem_limit_mb);
        crate::backend::OrtOptions {
            onnxruntime_dir: self.onnxruntime_dir.as_deref().map(crate::resolve_path),
            default_dir: self
                .download_dir
                .is_some()
                .then(|| self.data_root().join(crate::backend::libs::ORT_DIR_NAME)),
            cuda_libs_dir: Some(
                self.data_root()
                    .join(crate::backend::libs::ORT_DIR_NAME)
                    .join(crate::backend::libs::CUDA_LIBS_DIR_NAME),
            ),
        }
    }

    /// The hardware profile of this machine under `hardware_profile`.
    pub fn profile(&self) -> crate::profile::Profile {
        crate::profile::Profile::current(self.hardware_profile)
    }

    /// Explicit concurrency settings of `m` (its `inflight`, else the global one; 0 = profile),
    /// and whether it is the default model (the one that may get a second ONNX Runtime session).
    pub fn concurrency_overrides(&self, m: &ModelConfig) -> crate::profile::Overrides {
        let default = self
            .effective_default_index()
            .and_then(|i| self.models.get(i))
            .map(ModelConfig::key);
        crate::profile::Overrides {
            inflight: m.inflight.filter(|&n| n > 0).unwrap_or(self.inflight),
            ort_sessions: self.ort_sessions,
            default_model: default.is_some_and(|d| d == m.key()),
            hint: self.hint_for(m),
        }
    }

    /// The `performance_hint` model `m` compiles with: its own, else the global one (None = the
    /// profile's hint for the device it loads on).
    pub fn hint_for(&self, m: &ModelConfig) -> Option<crate::profile::PerformanceHint> {
        m.performance_hint.or(self.performance_hint)
    }

    /// Cache directory resolved against the exe dir, or None when disabled.
    pub fn cache_dir_path(&self) -> Option<PathBuf> {
        if self.cache_dir.trim().is_empty() {
            None
        } else {
            Some(crate::resolve_path(Path::new(&self.cache_dir)))
        }
    }
}

/// Catalog model a config without models starts with ([`Config::seed_default_model`]).
pub const DEFAULT_MODEL_NAME: &str = "IPcam-general";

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

/// `device_thresholds` with values rounded ([`round_threshold`]) and keys canonical
/// ([`device_threshold_key`]). Keys that do not parse (or are `auto`) are kept as they are, and
/// when two keys canonicalize to the same one every key is kept as written, so validation can
/// name them.
fn normalized_profiles(map: &BTreeMap<String, f32>) -> BTreeMap<String, f32> {
    let canon: Vec<(String, f32)> = map
        .iter()
        .map(|(k, v)| {
            (
                device_threshold_key(k).unwrap_or_else(|_| k.clone()),
                round_threshold(*v),
            )
        })
        .collect();
    let distinct: std::collections::BTreeSet<&str> =
        canon.iter().map(|(k, _)| k.as_str()).collect();
    if distinct.len() == canon.len() {
        canon.into_iter().collect()
    } else {
        map.iter()
            .map(|(k, v)| (k.clone(), round_threshold(*v)))
            .collect()
    }
}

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
            tracing::warn!(
                "{field}: `drop` and `if_overlaps` both name \"{}\", so the rule has no effect \
                 (it would remove both of two overlapping \"{}\" boxes); name another label in \
                 `if_overlaps`, such as \"potted plant\", or remove the rule",
                r.drop,
                r.drop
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
fn first_self_overlap(key: &str) -> bool {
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

// ---------------------------------------------------------------------------------------------
// Path settings (SV-03) and the file browser's path syntax (SV-10)

/// Longest accepted path setting, in bytes.
pub const MAX_PATH_LEN: usize = 4096;
/// Longest accepted path component, in bytes.
pub const MAX_PATH_COMPONENT_LEN: usize = 255;

/// Most entries of `allowed_hosts`.
pub const MAX_ALLOWED_HOSTS: usize = 32;

/// Most entries of `allowed_networks`.
pub const MAX_ALLOWED_NETWORKS: usize = 32;

/// The settings that name a directory and go through [`validate_dir_setting`].
pub const DIR_SETTINGS: &[&str] = &[
    "save_image_path",
    "log_path",
    "cache_dir",
    "download_dir",
    "models_dir",
];

/// Directory settings that must not be empty.
const REQUIRED_DIR_SETTINGS: &[&str] = &["models_dir"];

/// Directories the service must never write to or list from, as the target or an ancestor
/// (matched on both platforms' spellings, so a Windows path typed on Linux is refused too).
const SYSTEM_DIRS: &[&str] = &["/etc", "/bin", "/sbin", "/usr", "/system", "/library"];
/// Windows system directories, matched on any drive letter: `<x>:/windows`,
/// `<x>:/program files*`.
const WINDOWS_SYSTEM_DIRS: &[&str] = &["windows", "program files"];

/// `p` with `\` as `/`, lowercased, without a trailing separator (for prefix comparisons).
fn normalized(p: &str) -> String {
    let s = p.replace('\\', "/").to_ascii_lowercase();
    let t = s.trim_end_matches('/');
    if t.is_empty() { s } else { t.to_string() }
}

/// `C:` / `c:` at the start of `s` (a Windows drive).
fn drive_prefix(s: &str) -> bool {
    matches!(s.as_bytes(), [d, b':', ..] if d.is_ascii_alphabetic())
}

/// Absolute on either platform: `/x`, `\x`, `C:\x`, `C:/x`.
pub fn is_absolute_path_text(s: &str) -> bool {
    if s.starts_with('/') || s.starts_with('\\') {
        return true;
    }
    drive_prefix(s)
        && s.as_bytes()
            .get(2)
            .is_some_and(|c| *c == b'\\' || *c == b'/')
}

/// Whether `raw` starts with two separators of either kind: a UNC path to Windows, which
/// treats `/` and `\` alike (`\\host`, `//host`, `\/host`, `/\host`).
fn has_unc_prefix(raw: &str) -> bool {
    let sep = |b: Option<&u8>| matches!(b, Some(b'/' | b'\\'));
    let b = raw.as_bytes();
    sep(b.first()) && sep(b.get(1))
}

/// Whether `raw` starts with a Windows verbatim prefix.
fn has_verbatim_prefix(raw: &str) -> bool {
    raw.starts_with(r"\\?\") || raw.starts_with(r"\??\") || raw.starts_with("//?/")
}

/// Syntax checks shared by the path settings and the file browser: no NUL bytes, at most
/// [`MAX_PATH_LEN`] bytes and [`MAX_PATH_COMPONENT_LEN`] per component, no `..` component, no
/// Windows verbatim (`\\?\`) or UNC (`\\server\share`, either separator) prefix and no
/// drive-relative path
/// (`C:foo`). `key` names the setting in the error.
pub fn check_path_syntax(key: &str, raw: &str) -> Result<()> {
    use anyhow::bail;
    if raw.contains('\0') {
        bail!("{key}: the path contains a NUL byte");
    }
    if raw.len() > MAX_PATH_LEN {
        bail!("{key}: the path is longer than {MAX_PATH_LEN} bytes");
    }
    if has_verbatim_prefix(raw) {
        bail!("{key}: verbatim paths (\\\\?\\) are not accepted");
    }
    if has_unc_prefix(raw) {
        bail!("{key}: UNC paths (\\\\server\\share) are not accepted");
    }
    if drive_prefix(raw) && !is_absolute_path_text(raw) {
        bail!(
            "{key}: drive-relative paths ({}) are not accepted; give the full path",
            &raw[..2]
        );
    }
    for part in raw.split(['/', '\\']) {
        if part == ".." {
            bail!("{key}: '..' is not accepted in a path");
        }
        if part.len() > MAX_PATH_COMPONENT_LEN {
            bail!("{key}: a path component is longer than {MAX_PATH_COMPONENT_LEN} bytes");
        }
    }
    Ok(())
}

/// Folders a folder setting changed from the web UI may not be, matched exactly (the folder
/// itself; folders below stay allowed, so a dataset in a home folder keeps working): `/`, the
/// folders holding every user's or program's data, and on Windows the drive roots plus
/// [`WINDOWS_EXACT_SYSTEM_DIRS`] on any drive. Lowercase, `/` separators.
const EXACT_SYSTEM_DIRS: &[&str] = &["/", "/var", "/opt", "/root", "/home", "/users"];
/// Windows folders matched exactly on any drive letter: `<x>:/programdata`, `<x>:/users`.
const WINDOWS_EXACT_SYSTEM_DIRS: &[&str] = &["programdata", "users"];

/// Folders of the data root that hold what runs with the service's rights or its secrets: the
/// accounts, sessions, API token and HTTPS key (`auth`), the Python toolchains and the Hugging
/// Face token (`tools`), and the OpenVINO / ONNX Runtime libraries the service loads. Nothing
/// inside them is ever deleted by a Remove or a prune, and a folder setting changed from the web
/// UI may not be one, hold one or lie inside one ([`protected_conflict`]).
pub const PROTECTED_DATA_DIRS: &[&str] = &["auth", "tools", "openvino", "onnxruntime"];

/// `p` without a Windows verbatim prefix (`\\?\C:\x` -> `C:\x`, `\\?\UNC\s\x` -> `\\s\x`), as
/// text: `canonicalize` adds one on Windows, a configured path has none. The one copy: the folder
/// rules here, the file browser and the native picker (`server::browse`, `server::pick`).
pub(crate) fn strip_verbatim(p: &str) -> String {
    if let Some(rest) = p.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = p.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        p.to_string()
    }
}

/// `p` as compared by the folder rules: canonical where it exists (a junction or symlink is
/// followed), else its deepest existing ancestor's canonical form with the rest appended, else
/// `p` itself; then [`normalized`] (lowercase, `/`). Lowercase on every OS: the rules only
/// refuse, so a case that differs on a case-sensitive file system refuses at worst a look-alike.
fn folder_key(p: &Path) -> String {
    let mut rest = Vec::new();
    let mut cur = Some(p);
    let mut resolved = None;
    while let Some(c) = cur {
        if let Ok(canon) = c.canonicalize() {
            let mut out = canon;
            for part in rest.iter().rev() {
                out.push(part);
            }
            resolved = Some(out);
            break;
        }
        match c.file_name() {
            Some(name) => rest.push(as_created(name)),
            None => break,
        }
        cur = c.parent();
    }
    let p = resolved.unwrap_or_else(|| p.to_path_buf());
    normalized(&strip_verbatim(&p.to_string_lossy()))
}

/// The name a folder `name` would get when it is made: Windows leaves out dots and spaces at the
/// end, so `openvino.` makes `openvino`.
fn as_created(name: &std::ffi::OsStr) -> std::ffi::OsString {
    let text = name.to_string_lossy();
    let kept = text.trim_end_matches(['.', ' ']);
    if cfg!(windows) && !kept.is_empty() && kept.len() < text.len() {
        kept.into()
    } else {
        name.to_os_string()
    }
}

/// Whether the [`folder_key`] `inner` is `outer` or lies below it.
fn key_within(inner: &str, outer: &str) -> bool {
    if inner == outer {
        return true;
    }
    let prefix = if outer.ends_with('/') {
        outer.to_string()
    } else {
        format!("{outer}/")
    };
    inner.starts_with(&prefix)
}

/// The protected folder of `data_root` ([`PROTECTED_DATA_DIRS`]) that `p` is or lies inside,
/// compared canonically where the paths exist (so a symlink or junction leading there counts).
/// None when `p` is outside all of them.
pub fn inside_protected(p: &Path, data_root: &Path) -> Option<PathBuf> {
    if data_root.as_os_str().is_empty() {
        return None;
    }
    let key = folder_key(p);
    PROTECTED_DATA_DIRS
        .iter()
        .map(|d| data_root.join(d))
        .find(|d| key_within(&key, &folder_key(d)))
}

/// The protected folder of `data_root` ([`PROTECTED_DATA_DIRS`]) that the folder `dir` is,
/// holds or lies inside (so the data root itself conflicts: it holds them all). None when it
/// touches none of them.
pub fn protected_conflict(dir: &Path, data_root: &Path) -> Option<PathBuf> {
    if data_root.as_os_str().is_empty() {
        return None;
    }
    let key = folder_key(dir);
    PROTECTED_DATA_DIRS
        .iter()
        .map(|d| data_root.join(d))
        .find(|d| {
            let pk = folder_key(d);
            key_within(&key, &pk) || key_within(&pk, &key)
        })
}

/// Whether `p` is one of the folders matched exactly ([`EXACT_SYSTEM_DIRS`], a drive root,
/// [`WINDOWS_EXACT_SYSTEM_DIRS`]), compared as written and canonically where it exists.
fn is_exact_system_dir(p: &Path) -> bool {
    let keys = [
        normalized(&strip_verbatim(&p.to_string_lossy())),
        folder_key(p),
    ];
    keys.iter().any(|n| {
        if EXACT_SYSTEM_DIRS.contains(&n.as_str()) {
            return true;
        }
        if !drive_prefix(n) {
            return false;
        }
        // `c:` (what `normalized` makes of `C:\`), `c:/`, `c:/users`, `c:/programdata`.
        match n.get(2..) {
            None | Some("" | "/") => true,
            Some(rest) => rest
                .strip_prefix('/')
                .is_some_and(|r| WINDOWS_EXACT_SYSTEM_DIRS.contains(&r)),
        }
    })
}

/// Whether `p` lies below `data_root` as written (no `..` component, compared [`normalized`]):
/// the data root is the service's own, so the system-folder rule does not apply under it even
/// when the root itself is in a system tree (an archive install in `C:\Program Files`, macOS's
/// `/usr/local/var/...`). The protected folders under it are checked apart, canonically.
fn under_data_root(p: &Path, data_root: &Path) -> bool {
    !data_root.as_os_str().is_empty()
        && !p
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        && normalized(&p.to_string_lossy())
            .starts_with(&format!("{}/", normalized(&data_root.to_string_lossy())))
}

/// The checks of a folder setting the web UI changes (the Config page's folders, the dataset,
/// review and training folders), on top of [`validate_dir_setting`] / the browse checks: outside
/// the data root ([`under_data_root`], the same test as [`validate_dir_setting`]), not a system
/// folder ([`is_system_dir`], which also matches drive roots, `C:\Users`, `C:\ProgramData`,
/// `/home`, ... exactly); anywhere, not a protected folder of the data root, nor a folder holding
/// or inside one ([`protected_conflict`]; so not the data root itself). `key` names the setting.
/// Only for a value that changes: a config file already holding such a value still loads (with a
/// start warning, [`protected_dir_warnings`]); what would delete in it is refused instead.
pub fn check_folder_edit(key: &str, dir: &Path, data_root: &Path) -> Result<()> {
    if !under_data_root(dir, data_root) && is_system_dir(dir) {
        anyhow::bail!(
            "{key}: {} is a system folder or holds other accounts' or programs' files; choose a \
             folder of your own (a folder inside it is fine, for example {})",
            dir.display(),
            dir.join("blue-onyx-prism").display()
        );
    }
    if let Some(p) = protected_conflict(dir, data_root) {
        anyhow::bail!(
            "{key}: {} is, holds or lies inside {}, which keeps the service's secrets or the \
             programs it runs; choose another folder (for example {})",
            dir.display(),
            p.display(),
            data_root.join("data").display()
        );
    }
    Ok(())
}

/// The check of a folder the service only writes results into (a review export, an import's frames,
/// a trained model, a benchmark report): not a protected folder of the data root, nor inside one
/// ([`inside_protected`], through a link too). Weaker than [`check_folder_edit`] on purpose: a
/// folder that holds the data root (a drive, `Downloads`) is a fine place for a report. `key` names
/// the field. Give it the folder as resolved by the browse checks.
pub fn check_output_folder(key: &str, dir: &Path, data_root: &Path) -> Result<()> {
    if let Some(p) = inside_protected(dir, data_root) {
        anyhow::bail!(
            "{key}: {} is inside {}, which keeps the service's secrets or the programs it runs; \
             choose another folder (for example {})",
            dir.display(),
            p.display(),
            data_root.join("data").display()
        );
    }
    Ok(())
}

/// The folder settings of `config` that a web edit would refuse ([`check_folder_edit`]), as
/// start warnings: the service runs with them; retention does not prune a saved-image folder that
/// is, holds or lies inside a protected folder ([`protected_conflict`]) until it is changed (in a
/// system folder it deletes only the images the service saved). Also a `training.dir` that
/// exists and lets other accounts write in it ([`crate::private_dir::open_to_others`]: Windows'
/// DACL, Unix `o+w`), which the Train tab would refuse. `download_dir` is the data root and is never checked; `models_dir` may
/// lie outside the data root (Docker's `/app/models`).
pub fn protected_dir_warnings(config: &Config) -> Vec<String> {
    protected_dir_warnings_with(config, &crate::private_dir::open_to_others)
}

/// [`protected_dir_warnings`] with the training folder's permission check passed in (tests fake
/// it; the real one is [`crate::private_dir::open_to_others`]).
pub fn protected_dir_warnings_with(
    config: &Config,
    openness: &dyn Fn(&Path) -> Result<crate::private_dir::Openness>,
) -> Vec<String> {
    let root = config.data_root();
    let mut dirs: Vec<(&str, PathBuf)> = Vec::new();
    if let Some(p) = &config.save_image_path {
        dirs.push(("save_image_path", crate::resolve_path(p)));
    }
    if let Some(p) = &config.log_path {
        dirs.push(("log_path", crate::resolve_path(p)));
    }
    if let Some(p) = config.cache_dir_path() {
        dirs.push(("cache_dir", p));
    }
    dirs.push(("models_dir", config.data_path(&config.models_dir)));
    if config.collect.dir.is_some() {
        dirs.push(("collect.dir", config.collect.resolved_dir(&root)));
    }
    if config.collect.review_dir.is_some() {
        dirs.push((
            "collect.review_dir",
            config.collect.resolved_review_dir(&root),
        ));
    }
    let training = config
        .training
        .dir
        .is_some()
        .then(|| config.training.dir_in(&root));
    if let Some(t) = &training {
        dirs.push(("training.dir", t.clone()));
    }
    let mut out: Vec<String> = dirs
        .into_iter()
        .filter_map(|(key, dir)| {
            check_folder_edit(key, &dir, &root).err().map(|e| {
                // Retention's gate is the protected folders only (`retention::refused_folder`,
                // saved images); the dataset prune touches only the collector's own day folders.
                if key == "save_image_path" && protected_conflict(&dir, &root).is_some() {
                    format!(
                        "{e:#}. The service runs with it, but retention prunes nothing there \
                         until it is changed (Config page, or the config file)"
                    )
                } else if key == "save_image_path" {
                    format!(
                        "{e:#}. The service runs with it; retention there deletes only the \
                         images the service saved (Config page, or the config file, to change it)"
                    )
                } else {
                    format!(
                        "{e:#}. The service runs with it; set {key} to a folder of its own \
                         (Config page, or the config file)"
                    )
                }
            })
        })
        .collect();
    if let Some(t) = training.filter(|t| t.is_dir())
        && let Ok(crate::private_dir::Openness::OpenTo(who)) = openness(&t)
    {
        out.push(format!(
            "training.dir: {} lets {} write in it, and the service runs the models and scripts \
             it finds there; remove their write permission (Properties, Security) or choose \
             another folder on the Train tab",
            t.display(),
            who.join(", ")
        ));
    }
    out
}

/// Whether `p` (absolute, either platform's spelling) is one of the system directories or
/// inside one (see `SYSTEM_DIRS`, `WINDOWS_SYSTEM_DIRS`), or exactly one of the folders that
/// hold every user's or program's data ([`EXACT_SYSTEM_DIRS`]: `/`, `/home`, a drive root,
/// `C:\Users`, ...; folders below those stay allowed). The rule of web edits
/// ([`check_folder_edit`]); [`validate_dir_setting`], which a config file passes at load, uses
/// only the first part ([`is_system_tree`]), so a config file holding `D:\` still loads.
pub fn is_system_dir(p: &Path) -> bool {
    is_system_tree(p) || is_exact_system_dir(p)
}

/// Whether `p` (absolute, either platform's spelling) is one of the system directories or
/// inside one (see `SYSTEM_DIRS`, `WINDOWS_SYSTEM_DIRS`).
fn is_system_tree(p: &Path) -> bool {
    let n = normalized(&p.to_string_lossy());
    let under = |dir: &str| n == dir || n.starts_with(&format!("{dir}/"));
    if SYSTEM_DIRS.iter().any(|d| under(d)) {
        return true;
    }
    // `c:/windows`, `c:/program files`, `c:/program files (x86)`.
    let Some(rest) = n
        .get(3..)
        .filter(|_| drive_prefix(&n) && n.as_bytes().get(2) == Some(&b'/'))
    else {
        return false;
    };
    WINDOWS_SYSTEM_DIRS.iter().any(|d| {
        rest == *d
            || rest.starts_with(&format!("{d}/"))
            || (*d == "program files" && rest.starts_with(d))
    })
}

/// Validate a directory setting typed into the Config page (`key` is one of
/// [`DIR_SETTINGS`]): `Ok(None)` for an empty value (an error for a required one),
/// [`check_path_syntax`], relative paths resolved under `data_root`, a path that is not under
/// the data root must not be a system directory or inside one ([`is_system_tree`]), and a path
/// that exists must be a directory. Returns the path to store (absolute). A config file passes
/// this at load; a web edit of a folder also passes [`check_folder_edit`] (stricter).
pub fn validate_dir_setting(key: &str, raw: &str, data_root: &Path) -> Result<Option<PathBuf>> {
    use anyhow::bail;
    let raw = raw.trim();
    let raw = ['"', '\'']
        .iter()
        .find(|q| raw.len() >= 2 && raw.starts_with(**q) && raw.ends_with(**q))
        .map_or(raw, |_| raw.get(1..raw.len() - 1).unwrap_or(raw).trim());
    if raw.is_empty() {
        if REQUIRED_DIR_SETTINGS.contains(&key) {
            bail!("{key}: must not be empty");
        }
        return Ok(None);
    }
    if !has_verbatim_prefix(raw) && has_unc_prefix(raw) {
        // A network share picked in the native dialog arrives as `\\server\share\...`: the
        // service (often LocalService) may not reach it, and its paths are not checked here.
        bail!(
            "{key}: UNC paths (\\\\server\\share) are not accepted for a folder setting; map the \
             share to a drive letter (for example Z:, in File Explorer: This PC, Map network \
             drive) and choose the folder on that drive instead (a drive mapped in your \
             session is not visible to the installed service: use a local folder for it)"
        );
    }
    check_path_syntax(key, raw)?;
    let resolved = if is_absolute_path_text(raw) {
        PathBuf::from(raw)
    } else {
        data_root.join(raw)
    };
    if !under_data_root(&resolved, data_root) && is_system_tree(&resolved) {
        bail!(
            "{key}: {} is a system directory; choose a folder of your own (for example under {})",
            resolved.display(),
            data_root.display()
        );
    }
    if resolved.exists() && !resolved.is_dir() {
        bail!(
            "{key}: {} is not a folder; choose the folder itself, not a file in it",
            resolved.display()
        );
    }
    Ok(Some(resolved))
}

/// An `allowed_hosts` entry as it is stored and compared: trimmed, lower-case, no trailing dot.
fn normalized_host(entry: &str) -> String {
    let h = entry.trim().to_ascii_lowercase();
    h.strip_suffix('.').map(str::to_string).unwrap_or(h)
}

/// Whether `name` is a host name: dot-separated labels of letters, digits, `-` and `_`
/// (Docker service names use it) within the DNS length limits.
fn is_host_name(name: &str) -> bool {
    name.len() <= 253
        && name.split('.').all(|label| {
            !label.is_empty()
                && label.len() <= 63
                && label
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        })
}

/// `allowed_hosts`: at most [`MAX_ALLOWED_HOSTS`] plain host names. An entry is compared with
/// the name in a request's `Host`, so a scheme, a port, a path or a wildcard could never match.
pub fn validate_allowed_hosts(hosts: &[String]) -> Result<()> {
    use anyhow::bail;
    if hosts.len() > MAX_ALLOWED_HOSTS {
        bail!(
            "allowed_hosts: {} names, at most {MAX_ALLOWED_HOSTS} are accepted; list only the \
             names you open this server under",
            hosts.len()
        );
    }
    for entry in hosts {
        let name = normalized_host(entry);
        if name.is_empty() {
            bail!("allowed_hosts: an entry is empty; remove it or give a name such as nas.local");
        }
        if !is_host_name(&name) {
            bail!(
                "allowed_hosts: '{}' is not a host name; give the bare name, such as nas.local, \
                 without a scheme, port, path or wildcard",
                name.chars().take(100).collect::<String>()
            );
        }
    }
    Ok(())
}

/// An `allowed_networks` entry as a network: `addr/len`, or a bare address as a single-address
/// network. The error says what is wrong in words a config file's author can act on.
pub fn parse_network(entry: &str) -> std::result::Result<ipnet::IpNet, String> {
    let e = entry.trim();
    let shown: String = e.chars().take(100).collect();
    let net = match e.parse::<ipnet::IpNet>() {
        Ok(net) => net,
        Err(_) => match e.parse::<std::net::IpAddr>() {
            Ok(ip) => ipnet::IpNet::from(ip),
            Err(_) if e.is_empty() => {
                return Err("an entry is empty; remove it or give a network such as \
                            100.64.0.0/10"
                    .to_string());
            }
            Err(_) => {
                return Err(format!(
                    "'{shown}' is not a network; give an address with its prefix length, such \
                     as 100.64.0.0/10 or fd7a:115c:a1e0::/48, or a single address"
                ));
            }
        },
    };
    if net.prefix_len() == 0 {
        return Err(format!(
            "'{shown}' covers every address, so this server would answer the whole internet; \
             list only the networks you reach it from, such as your VPN's (100.64.0.0/10 for \
             Tailscale)"
        ));
    }
    if let ipnet::IpNet::V6(v6) = net
        && v6.network().to_ipv4_mapped().is_some()
        && v6.prefix_len() >= 96
    {
        return Err(format!(
            "'{shown}' is an IPv4 network written as IPv6; write it as IPv4 (such as \
             192.0.2.0/24), which also covers clients that arrive mapped into IPv6"
        ));
    }
    Ok(net.trunc())
}

/// `allowed_networks` as it is stored: each entry in its network form, or trimmed when it does
/// not parse (so [`validate_allowed_networks`] can name it), the first of equal entries only.
pub fn normalized_networks(entries: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(entries.len());
    for entry in entries {
        let n = parse_network(entry).map_or_else(|_| entry.trim().to_string(), |n| n.to_string());
        if !out.contains(&n) {
            out.push(n);
        }
    }
    out
}

/// `allowed_networks`: at most [`MAX_ALLOWED_NETWORKS`] networks ([`parse_network`]), none
/// listed twice.
pub fn validate_allowed_networks(networks: &[String]) -> Result<()> {
    use anyhow::bail;
    if networks.len() > MAX_ALLOWED_NETWORKS {
        bail!(
            "allowed_networks: {} networks, at most {MAX_ALLOWED_NETWORKS} are accepted; list \
             whole networks (such as 100.64.0.0/10) rather than single addresses",
            networks.len()
        );
    }
    let mut seen = Vec::with_capacity(networks.len());
    for entry in networks {
        let net = parse_network(entry).map_err(|e| anyhow::anyhow!("allowed_networks: {e}"))?;
        if seen.contains(&net) {
            bail!("allowed_networks: {net} is listed twice; remove one of the entries");
        }
        seen.push(net);
    }
    Ok(())
}

impl Config {
    /// The `allowed_networks` that parse ([`parse_network`]); a config that passed
    /// [`Config::validate`] has no other kind. An entry that does not parse opens nothing.
    pub fn extra_networks(&self) -> Vec<ipnet::IpNet> {
        self.allowed_networks
            .iter()
            .filter_map(|n| parse_network(n).ok())
            .collect()
    }
}

/// Error of an empty models list.
const NO_MODELS: &str = "models: at least one model is required; add one on the Config page \
     (Add a model by path), with `blue-onyx-prism add-model --path <file>`, or fetch the default \
     with `blue-onyx-prism download-models --name IPcam-general --add-to-config`";

/// `https_port` (1-65535, not `port`) and `tls_cert_path` / `tls_key_path` (both or neither,
/// neither empty). Runs after `port` was checked to be 1-65535 ([`Config::validate`]).
fn validate_https(c: &Config) -> Result<()> {
    use anyhow::bail;
    if c.https_port == 0 {
        bail!(
            "https_port: must be between 1 and 65535, got 0; set the port of the web UI's HTTPS \
             listener (default {})",
            crate::DEFAULT_HTTPS_PORT
        );
    }
    if c.https_port == c.port {
        bail!(
            "https_port: {} is also `port`; the HTTPS listener (web UI) and the HTTP listener \
             (Blue Iris) need two ports. Set https_port to another port, such as {}",
            c.https_port,
            if c.port == crate::DEFAULT_HTTPS_PORT {
                crate::DEFAULT_PORT
            } else {
                crate::DEFAULT_HTTPS_PORT
            }
        );
    }
    let empty = |p: &Option<PathBuf>| p.as_ref().is_some_and(|p| p.as_os_str().is_empty());
    for (key, p) in [
        ("tls_cert_path", &c.tls_cert_path),
        ("tls_key_path", &c.tls_key_path),
    ] {
        if empty(p) {
            bail!(
                "{key}: empty; remove the key from the config file to use the generated \
                 certificate, or name a PEM file"
            );
        }
    }
    match (&c.tls_cert_path, &c.tls_key_path) {
        (Some(_), None) => bail!(
            "tls_key_path: missing; tls_cert_path is set, and its certificate needs its private \
             key. Set both in the config file, or remove tls_cert_path to use the generated \
             certificate"
        ),
        (None, Some(_)) => bail!(
            "tls_cert_path: missing; tls_key_path is set, and a key needs its certificate. Set \
             both in the config file, or remove tls_key_path to use the generated certificate"
        ),
        _ => Ok(()),
    }
}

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

/// The key names a derived `Deserialize` of the struct `T` reads (serde's own field list,
/// renames applied), so a test can hold every key against docs/reference/config.md, including the ones the
/// serializer leaves out while they are unset or default (`skip_serializing_if`,
/// `skip_serializing`). Only for structs whose `deserialize` asks for a struct (no `flatten`).
#[cfg(test)]
pub(crate) fn serde_fields<T, F>(deserialize: F) -> &'static [&'static str]
where
    F: FnOnce(test_fields::FieldsOf) -> Result<T, test_fields::Fields>,
{
    match deserialize(test_fields::FieldsOf) {
        Err(test_fields::Fields(fields)) if !fields.is_empty() => fields,
        _ => panic!("the deserializer did not ask for a struct with fields"),
    }
}

/// The deserializer behind [`serde_fields`]: it answers a struct request with its field list
/// (as the error) and anything else with an empty one.
#[cfg(test)]
pub(crate) mod test_fields {
    /// The fields a `deserialize_struct` asked for (empty for any other request).
    #[derive(Debug)]
    pub struct Fields(pub &'static [&'static str]);

    impl std::fmt::Display for Fields {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "fields {:?}", self.0)
        }
    }

    impl std::error::Error for Fields {}

    impl serde::de::Error for Fields {
        fn custom<T: std::fmt::Display>(_msg: T) -> Self {
            Fields(&[])
        }
    }

    #[derive(Debug)]
    pub struct FieldsOf;

    impl<'de> serde::Deserializer<'de> for FieldsOf {
        type Error = Fields;

        fn deserialize_any<V: serde::de::Visitor<'de>>(self, _v: V) -> Result<V::Value, Fields> {
            Err(Fields(&[]))
        }

        fn deserialize_struct<V: serde::de::Visitor<'de>>(
            self,
            _name: &'static str,
            fields: &'static [&'static str],
            _v: V,
        ) -> Result<V::Value, Fields> {
            Err(Fields(fields))
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf
            option unit unit_struct newtype_struct seq tuple tuple_struct map enum identifier
            ignored_any
        }
    }
}

#[cfg(test)]
mod tests;
