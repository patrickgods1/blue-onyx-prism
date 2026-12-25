//! Service configuration: a JSON file next to the executable, merged with CLI flags.
//! Merge rule: a flag given on the command line overrides the file value (`cli::merge_cli`; an
//! absent flag leaves the file value alone), the result is validated and written back to the
//! file, except the one-off flags (`--force-cpu`, `--save-ref-image`), which apply to that run
//! only, to its end or until a page switches them off, and are never written back
//! ([`Config::one_off_flags`]).
//!
//! Its parts:
//! - `file`: the config file: its name, reading and writing it;
//! - `format`: the file's layout version, and what a load moves in an older file;
//! - `lookup`: what a config answers: a model's default, device and concurrency, the folders in use;
//! - `thresholds`: confidence thresholds, their rounding, and the profiles per device;
//! - `validate`: the accepted ranges and the checks of a whole config;
//! - `paths`: the folder settings, and the folders of the data root nothing else may use;
//! - `network`: hosts, networks, and the HTTPS port and certificate;
//! - `detection_clients`: who may call the detection API;
//! - `benchmark`: the benchmark's defaults;
//! - `log`: log level and format.
//!
//! This file has the keys themselves ([`Config`], [`ModelConfig`]), their defaults, how they are
//! read and written, and [`Config::normalize`].

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[cfg(test)]
use std::path::Path;
use std::path::PathBuf;

use crate::model::ModelFamilyKind;
use crate::model::enhance::Preprocess;
use crate::model::filters::OverlapRule;
use crate::static_memory::StaticSuppression;

mod benchmark;
mod detection_clients;
mod file;
mod format;
mod log;
mod lookup;
mod network;
mod paths;
mod thresholds;
mod validate;

pub use self::benchmark::{
    BURST_CAMERAS, BURST_IMAGES, BURST_INTERVAL_MS, BenchmarkConfig, BurstConfig, DatasetRef,
};
pub use self::file::{CONFIG_FILE, DEFAULT_MODEL_NAME, SERVICE_CONFIG_FILE};
pub use self::format::{
    CONFIG_FORMAT, FORMAT_ABSENT, format_moves, later_format, log_format_moves, newer_format_error,
};
pub use self::log::{LogFormat, LogLevel};
pub use self::network::{
    MAX_ALLOWED_HOSTS, MAX_ALLOWED_NETWORKS, normalized_networks, parse_network,
    validate_allowed_hosts, validate_allowed_networks,
};
pub(crate) use self::paths::strip_verbatim;
pub use self::paths::{
    DIR_SETTINGS, MAX_PATH_COMPONENT_LEN, MAX_PATH_LEN, PROTECTED_DATA_DIRS, check_folder_edit,
    check_output_folder, check_path_syntax, inside_protected, is_absolute_path_text, is_system_dir,
    protected_conflict, protected_dir_warnings, protected_dir_warnings_with, validate_dir_setting,
};
pub use self::thresholds::{
    ThresholdSource, clean_f32, device_threshold_key, lookup_device_threshold,
    lookup_device_threshold_entry, round_threshold, round_threshold_f64, same_device, thr,
};
pub use self::validate::{
    DEFAULT_SAVE_IMAGE_MAX_AGE_DAYS, DEFAULT_SAVE_IMAGE_MAX_MB, FilterFields, MAX_BENCH_ITERATIONS,
    MAX_GPU_INDEX, MAX_IMAGE_PIXELS, MAX_INFLIGHT_SETTING, MAX_ORT_GPU_MEM_LIMIT_MB,
    MAX_ORT_SESSIONS, MAX_PERSON_ASPECT, MAX_REQUEST_TIMEOUT_SECS, MAX_SAVE_IMAGE_AGE_DAYS,
    MAX_SAVE_IMAGE_MB, MAX_THREADS, MIN_IMAGE_PIXELS, MIN_ORT_GPU_MEM_LIMIT_MB, check_range,
    check_threshold, validate_config, validate_filter_rules, validate_model_entries,
    validate_models, validate_night_models, validate_verify,
};
pub use detection_clients::{DetectionClients, MAX_DETECTION_CLIENTS};

#[cfg(test)]
use self::file::{LEGACY_CONFIG_FILE, migrate_legacy};
use self::format::format_absent;
use self::network::normalized_host;
#[cfg(test)]
use self::network::validate_https;
use self::thresholds::normalized_profiles;
#[cfg(test)]
use self::validate::first_self_overlap;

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

impl ModelConfig {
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
    /// ([`Config::validate`]).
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
