//! OpenVINO core properties, model loading on one device, tensor IO. The GPU->CPU fallback is
//! the caller's candidate loop (`plan.rs`, `WorkerCtx::load`).
//!
//! Built against the `openvino` 0.11 crate (runtime-linking). Port metadata is read from the
//! (possibly reshaped) `Model` before compilation; tensors are addressed by port index so models
//! whose ports have no tensor names still work.
//!
//! Here is what the parts and the ONNX Runtime side share: the static shapes of dynamic inputs
//! ([`dynamic_image_shape`]), the device a model ended up on ([`DeviceInfo`]) and its name. The parts,
//! their items re-exported here for the callers outside:
//! - `properties`: properties of the Core and of a compiled model ([`apply_core_properties`],
//!   [`core_property`]);
//! - `ports`: a model's inputs and outputs before the compile ([`find_image_input`],
//!   [`image_input_size`]);
//! - `infer`: infer requests, tensors and outputs ([`create_backend`], [`submit`], [`collect`]);
//! - `compile`: loading a model on one device, and its compile cache ([`load_model`],
//!   [`ov_cache_dir`]).

mod compile;
mod infer;
mod ports;
mod properties;

pub(crate) use compile::{load_model, ov_cache_dir};
pub(crate) use infer::{OvSlot, abort, collect, create_backend, is_busy, recycle, submit};
// `compile` and `infer` import these through here: outside, only `ort.rs` uses them, which an
// OpenVINO-only build leaves out.
pub(crate) use ports::{extra_input_index, find_image_input, image_input_size};
pub(crate) use properties::{apply_core_properties, core_property, full_device_name};

use super::spec::{Runtime, Target};
use crate::model::PortSpec;

/// Static input shape used when the image input has dynamic dimensions and nothing better is
/// known (what [`dynamic_image_shape`] returns for an unknown model).
#[cfg(test)]
pub(crate) const DEFAULT_IMAGE_SHAPE: [i64; 4] = [
    1,
    3,
    crate::model::DEFAULT_INPUT_SIZE as i64,
    crate::model::DEFAULT_INPUT_SIZE as i64,
];

/// `[1, 3, H, W]` for a model at `path` whose image input has dynamic dimensions: the size from
/// [`crate::model::dynamic_input_size`] (catalog size by file name, Hugging Face
/// `preprocessor_config.json`, RF-DETR default, else 640). The catalog lookup happens here so
/// the model layer stays independent of `crate::resources`.
pub(crate) fn dynamic_image_shape(path: &std::path::Path, outputs: &[PortSpec]) -> [i64; 4] {
    let catalog_hint = path
        .file_name()
        .and_then(|f| f.to_str())
        .and_then(crate::resources::catalog::model_input_size);
    let (w, h) = crate::model::dynamic_input_size(path, outputs, catalog_hint);
    [1, 3, h as i64, w as i64]
}
/// Static shape for RT-DETR's `orig_target_sizes` when dynamic.
pub(crate) const DEFAULT_TARGET_SIZES_SHAPE: [i64; 2] = [1, 2];

/// Which device a model was requested on and ended up on.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeviceInfo {
    /// Device as configured ("GPU", "GPU.1", "CPU", "auto", "ort:cuda", ...).
    pub requested: String,
    /// Runtime device: "GPU", "GPU.1", "CPU" for OpenVINO.
    pub actual: String,
    /// FULL_DEVICE_NAME, e.g. "Intel(R) UHD Graphics 630 (iGPU)"
    pub full_name: String,
    pub fell_back: bool,
    pub runtime: Runtime,
    /// Canonical spec of the candidate that loaded, e.g. "openvino:gpu", "openvino:cpu".
    pub spec: String,
}

impl DeviceInfo {
    pub(crate) fn is_gpu(&self) -> bool {
        match self.runtime {
            Runtime::OpenVino => self.actual.starts_with("GPU"),
            Runtime::Ort => super::spec::parse(&self.spec).is_ok_and(|s| s.is_gpu_like()),
        }
    }
    /// String reported as `executionProvider` in API responses, e.g.
    /// "OpenVINO GPU (Intel(R) UHD Graphics 630, fallback)".
    pub fn execution_provider(&self) -> String {
        let kind = match self.runtime {
            // OpenVINO keeps the pre-6.1 wording: GPU or CPU only.
            Runtime::OpenVino if self.is_gpu() => "GPU",
            Runtime::OpenVino => "CPU",
            Runtime::Ort => super::spec::parse(&self.spec)
                .ok()
                .and_then(|s| s.device().map(|d| d.target.display_name()))
                .unwrap_or(Target::Cpu.display_name()),
        };
        let runtime = self.runtime.display_name();
        let fb = if self.fell_back { ", fallback" } else { "" };
        if self.full_name.is_empty() {
            format!("{runtime} {kind}{fb}")
        } else {
            format!("{runtime} {kind} ({}{fb})", self.full_name)
        }
    }
}

impl DeviceInfo {
    /// The device as the pages write it: its canonical spec with the index a GPU takes
    /// (`openvino:gpu.0`, `ort:cuda:0`, `openvino:cpu`), the index read from the runtime device
    /// (`GPU.1`, `cuda:1`; 0 when it names none). A spec that does not parse is shown as stored.
    pub fn shown_spec(&self) -> String {
        let Ok(spec) = super::spec::parse(&self.spec) else {
            return self.spec.clone();
        };
        let index = self
            .actual
            .rsplit(['.', ':'])
            .next()
            .filter(|n| *n != self.actual)
            .and_then(|n| n.parse::<u32>().ok())
            .unwrap_or(0);
        spec.with_default_index(index).to_string()
    }

    /// The line the pages write under [`Self::shown_spec`]: the adapter's full name, and
    /// "fallback" when it is not the device the model asked for.
    pub fn shown_name(&self) -> String {
        match (self.full_name.trim(), self.fell_back) {
            ("", false) => String::new(),
            ("", true) => "fallback".to_string(),
            (n, false) => n.to_string(),
            (n, true) => format!("{n}, fallback"),
        }
    }
}

/// An OpenVINO device name as the pages write it (`GPU.0` -> `openvino:gpu.0`, `GPU` ->
/// `openvino:gpu.0`, `CPU` -> `openvino:cpu`); a name the spec parser does not know is lowercased
/// under `openvino:`.
pub fn openvino_name_spec(name: &str) -> String {
    match super::spec::parse(name.trim()) {
        Ok(s) if s.device().is_some_and(|d| d.runtime == Runtime::OpenVino) => {
            s.with_default_index(0).to_string()
        }
        _ => format!("openvino:{}", name.trim().to_ascii_lowercase()),
    }
}

#[cfg(test)]
mod tests;
