//! What a config answers: the default and enabled models, an entry by name, the device,
//! enhancement and concurrency each one gets, and the folders and timeouts in use.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use super::{Config, ModelConfig};
use crate::model::enhance::PreprocessModes;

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

impl Config {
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
