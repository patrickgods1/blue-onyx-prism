//! Device spec strings: `auto` or `runtime:target[:index]` (see docs/history/PLAN.md, "Device spec").
//!
//! | Spec                                   | Meaning                                  |
//! |----------------------------------------|------------------------------------------|
//! | `auto`                                 | ranked choice (`select.rs`)              |
//! | `openvino:gpu`, `openvino:gpu.N`       | OpenVINO GPU plugin (`GPU`, `GPU.N`)     |
//! | `openvino:cpu`, `openvino:npu`         | OpenVINO CPU / NPU plugin                |
//! | `ort:cuda[:N]`, `ort:tensorrt[:N]`     | ONNX Runtime NVIDIA execution providers  |
//! | `ort:directml[:N]`, `ort:coreml`       | ONNX Runtime DirectML / CoreML           |
//! | `ort:cpu`                              | ONNX Runtime CPU                         |
//!
//! Legacy bare `GPU`, `GPU.N`, `CPU` and `NPU` mean OpenVINO. Parsing is case-insensitive and
//! trims surrounding whitespace; [`std::fmt::Display`] gives the canonical lowercase form, which
//! parses back to the same value. Pure: no runtime libraries needed.

use anyhow::{Result, bail};
use std::fmt;

/// Inference runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Runtime {
    #[default]
    OpenVino,
    Ort,
}

impl Runtime {
    /// Spec prefix (`openvino`, `ort`).
    pub fn as_str(self) -> &'static str {
        match self {
            Runtime::OpenVino => "openvino",
            Runtime::Ort => "ort",
        }
    }

    /// Human readable name, as used in `executionProvider`.
    pub(crate) fn display_name(self) -> &'static str {
        match self {
            Runtime::OpenVino => "OpenVINO",
            Runtime::Ort => "ONNX Runtime",
        }
    }
}

/// Device or execution provider within a runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Target {
    Gpu,
    Cpu,
    Npu,
    Cuda,
    TensorRt,
    DirectMl,
    CoreMl,
}

impl Target {
    /// Spec name (`gpu`, `tensorrt`, ...).
    pub fn as_str(self) -> &'static str {
        match self {
            Target::Gpu => "gpu",
            Target::Cpu => "cpu",
            Target::Npu => "npu",
            Target::Cuda => "cuda",
            Target::TensorRt => "tensorrt",
            Target::DirectMl => "directml",
            Target::CoreMl => "coreml",
        }
    }

    /// Human readable name, as used in `executionProvider`.
    pub(crate) fn display_name(self) -> &'static str {
        match self {
            Target::Gpu => "GPU",
            Target::Cpu => "CPU",
            Target::Npu => "NPU",
            Target::Cuda => "CUDA",
            Target::TensorRt => "TensorRT",
            Target::DirectMl => "DirectML",
            Target::CoreMl => "CoreML",
        }
    }

    fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "gpu" => Target::Gpu,
            "cpu" => Target::Cpu,
            "npu" => Target::Npu,
            "cuda" => Target::Cuda,
            "tensorrt" => Target::TensorRt,
            "directml" => Target::DirectMl,
            "coreml" => Target::CoreMl,
            _ => return None,
        })
    }

    /// Whether `runtime` offers this target.
    pub(crate) fn supported_by(self, runtime: Runtime) -> bool {
        match runtime {
            Runtime::OpenVino => matches!(self, Target::Gpu | Target::Cpu | Target::Npu),
            Runtime::Ort => matches!(
                self,
                Target::Cuda | Target::TensorRt | Target::DirectMl | Target::CoreMl | Target::Cpu
            ),
        }
    }

    /// Whether a device index (`gpu.N` / `cuda:N`) is accepted.
    pub(crate) fn takes_index(self) -> bool {
        matches!(
            self,
            Target::Gpu | Target::Cuda | Target::TensorRt | Target::DirectMl
        )
    }
}

/// A concrete runtime + target (+ device index). Construct through [`Device::new`] or
/// [`parse`] so the combination is always valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Device {
    pub runtime: Runtime,
    pub target: Target,
    pub index: Option<u32>,
}

impl Device {
    pub fn new(runtime: Runtime, target: Target, index: Option<u32>) -> Result<Self> {
        if !target.supported_by(runtime) {
            bail!(
                "{} has no '{}' device",
                runtime.display_name(),
                target.as_str()
            );
        }
        if index.is_some() && !target.takes_index() {
            bail!(
                "'{}:{}' takes no device index",
                runtime.as_str(),
                target.as_str()
            );
        }
        Ok(Self {
            runtime,
            target,
            index,
        })
    }

    pub(crate) const OPENVINO_CPU: Device = Device {
        runtime: Runtime::OpenVino,
        target: Target::Cpu,
        index: None,
    };

    pub(crate) const OPENVINO_GPU: Device = Device {
        runtime: Runtime::OpenVino,
        target: Target::Gpu,
        index: None,
    };

    /// OpenVINO device string ("GPU", "GPU.1", "CPU", "NPU"); None for ONNX Runtime.
    pub(crate) fn openvino_device(&self) -> Option<String> {
        if self.runtime != Runtime::OpenVino {
            return None;
        }
        let name = self.target.display_name();
        Some(match self.index {
            Some(i) => format!("{name}.{i}"),
            None => name.to_string(),
        })
    }

    pub(crate) fn is_cpu(&self) -> bool {
        self.target == Target::Cpu
    }

    /// A GPU-class accelerator: OpenVINO GPU, CUDA, TensorRT, DirectML or CoreML.
    pub(crate) fn is_gpu_like(&self) -> bool {
        matches!(
            self.target,
            Target::Gpu | Target::Cuda | Target::TensorRt | Target::DirectMl | Target::CoreMl
        )
    }

    /// This device with `index` filled in when it takes one and has none.
    pub(crate) fn with_default_index(self, index: u32) -> Self {
        if self.index.is_none() && self.target.takes_index() {
            Self {
                index: Some(index),
                ..self
            }
        } else {
            self
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.runtime.as_str(), self.target.as_str())?;
        match (self.runtime, self.index) {
            (_, None) => Ok(()),
            (Runtime::OpenVino, Some(i)) => write!(f, ".{i}"),
            (Runtime::Ort, Some(i)) => write!(f, ":{i}"),
        }
    }
}

/// Parsed `device` setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceSpec {
    /// Pick the best runtime and device for the hardware (`select::select`), falling back down
    /// the ranking to CPU.
    Auto,
    Device(Device),
}

impl DeviceSpec {
    pub(crate) const OPENVINO_CPU: DeviceSpec = DeviceSpec::Device(Device::OPENVINO_CPU);

    pub fn device(&self) -> Option<&Device> {
        match self {
            DeviceSpec::Auto => None,
            DeviceSpec::Device(d) => Some(d),
        }
    }

    pub fn runtime(&self) -> Option<Runtime> {
        self.device().map(|d| d.runtime)
    }

    /// OpenVINO device string ("GPU", "GPU.1", "CPU", "NPU"); None for `auto` and ONNX Runtime.
    pub fn openvino_device(&self) -> Option<String> {
        self.device().and_then(Device::openvino_device)
    }

    pub fn is_cpu(&self) -> bool {
        self.device().is_some_and(Device::is_cpu)
    }

    pub(crate) fn is_gpu_like(&self) -> bool {
        self.device().is_some_and(Device::is_gpu_like)
    }

    /// See [`Device::with_default_index`]; `auto` is unchanged.
    pub(crate) fn with_default_index(self, index: u32) -> Self {
        match self {
            DeviceSpec::Auto => DeviceSpec::Auto,
            DeviceSpec::Device(d) => DeviceSpec::Device(d.with_default_index(index)),
        }
    }
}

impl fmt::Display for DeviceSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviceSpec::Auto => f.write_str("auto"),
            DeviceSpec::Device(d) => d.fmt(f),
        }
    }
}

impl std::str::FromStr for DeviceSpec {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        parse(s)
    }
}

/// Accepted forms, for error messages and help text.
pub(crate) const SPEC_SYNTAX: &str = "auto, openvino:gpu[.N], openvino:cpu, openvino:npu, \
    ort:cuda[:N], ort:tensorrt[:N], ort:directml[:N], ort:coreml, ort:cpu \
    (legacy GPU, GPU.N, CPU, NPU mean OpenVINO)";

/// Largest accepted device index (`gpu.N`, `cuda:N`, `directml:N`). Real machines have a handful
/// of GPUs; the cap keeps a typo such as `cuda:4294967295` from reaching ONNX Runtime as a
/// negative `device_id` (BE-07).
pub(crate) const MAX_DEVICE_INDEX: u32 = 255;

/// Decimal device index: ASCII digits only (no sign, no whitespace). Values too large for `u32`
/// saturate so [`checked`] reports them as out of range rather than as bad syntax.
fn parse_index(s: &str) -> Option<u32> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(s.parse().unwrap_or(u32::MAX))
}

/// `Ok(Some(device))` unless the index exceeds [`MAX_DEVICE_INDEX`] (an actionable error);
/// `Ok(None)` when the combination is not a device (e.g. `cpu.0`).
fn checked(spec: &str, runtime: Runtime, name: &str, index: Option<u32>) -> Result<Option<Device>> {
    let Some(device) = Target::from_name(name).and_then(|t| Device::new(runtime, t, index).ok())
    else {
        return Ok(None);
    };
    if let Some(i) = index.filter(|i| *i > MAX_DEVICE_INDEX) {
        let shown = if i == u32::MAX {
            "too large".to_string()
        } else {
            i.to_string()
        };
        bail!(
            "device '{spec}' has device index {shown}, above the maximum of {MAX_DEVICE_INDEX}; \
             the index is probably mistyped; run `list-devices` and use one of the indexes it shows"
        );
    }
    Ok(Some(device))
}

/// OpenVINO `name` or `name.N` (`gpu.1`); only GPU takes an index. `Ok(None)` = not a device.
fn parse_openvino(spec: &str, s: &str) -> Result<Option<Device>> {
    match s.split_once('.') {
        Some((n, i)) => match parse_index(i) {
            Some(i) => checked(spec, Runtime::OpenVino, n, Some(i)),
            None => Ok(None),
        },
        None => checked(spec, Runtime::OpenVino, s, None),
    }
}

/// ONNX Runtime `ep` or `ep:N`. `Ok(None)` = not a device.
fn parse_ort(spec: &str, s: &str) -> Result<Option<Device>> {
    match s.split_once(':') {
        Some((n, i)) => match parse_index(i) {
            Some(i) => checked(spec, Runtime::Ort, n, Some(i)),
            None => Ok(None),
        },
        None => checked(spec, Runtime::Ort, s, None),
    }
}

/// Parse a device setting (case-insensitive, surrounding whitespace ignored).
pub fn parse(s: &str) -> Result<DeviceSpec> {
    let spec = s.trim();
    let lower = spec.to_ascii_lowercase();
    let parsed = match lower.split_once(':') {
        _ if lower == "auto" => Some(DeviceSpec::Auto),
        Some(("openvino", rest)) => parse_openvino(spec, rest)?.map(DeviceSpec::Device),
        Some(("ort", rest)) => parse_ort(spec, rest)?.map(DeviceSpec::Device),
        Some(_) => None,
        // Legacy bare OpenVINO names.
        None => parse_openvino(spec, &lower)?.map(DeviceSpec::Device),
    };
    match parsed {
        Some(spec) => Ok(spec),
        None => bail!(
            "unknown device '{spec}': the setting is not one of the accepted forms; \
             use one of {SPEC_SYNTAX}, or run `list-devices` to see what this machine offers"
        ),
    }
}

#[cfg(test)]
mod tests;
