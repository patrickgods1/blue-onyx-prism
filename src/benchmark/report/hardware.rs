//! The machine and the runtime versions a run was measured with ([`HardwareSummary`],
//! [`RuntimeVersions`]), and whether two runs' hardware is comparable
//! ([`HardwareSummary::difference`]).

use crate::backend::detect::HardwareInfo;
use serde::{Deserialize, Serialize};

/// Host facts recorded with the results.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct HardwareSummary {
    #[serde(default)]
    pub os: String,
    #[serde(default)]
    pub arch: String,
    #[serde(default)]
    pub cpu: String,
    #[serde(default)]
    pub gpus: Vec<String>,
}

impl HardwareSummary {
    /// The results were measured on `hw`'s GPUs: same OS/arch and the same GPUs (index and
    /// name) in the same order, so `ort:directml:N` / `openvino:gpu.N` still name the same
    /// devices. Other GPU facts (VRAM, CUDA details) may differ.
    pub fn same_gpus(&self, hw: &HardwareInfo) -> bool {
        self.os == hw.os
            && self.arch == hw.arch
            && self.gpus.len() == hw.gpus.len()
            && self
                .gpus
                .iter()
                .zip(&hw.gpus)
                .all(|(s, g)| s.starts_with(&format!("#{} {} (", g.index, g.name)))
    }

    /// `#0 Name` of a recorded GPU string, without the trailing `(vendor, kind, VRAM, CUDA)`
    /// facts ([`GpuAdapter`]'s Display; the facts themselves contain no parenthesis).
    pub(crate) fn gpu_key(s: &str) -> &str {
        s.rfind(" (").map_or(s, |i| &s[..i]).trim()
    }

    /// Why results recorded on `self` are not comparable with ones measured on `other`, or
    /// None when they are: same OS/arch, the same GPUs (index and name, in order; VRAM and
    /// CUDA facts may differ, like [`Self::same_gpus`]) and the same CPU when both name one.
    pub fn difference(&self, other: &Self) -> Option<String> {
        if self.os != other.os || self.arch != other.arch {
            return Some(format!(
                "the platform changed ({} {} -> {} {})",
                self.os, self.arch, other.os, other.arch
            ));
        }
        let (a, b) = (self.cpu.trim(), other.cpu.trim());
        if !a.is_empty() && !b.is_empty() && a != b {
            return Some(format!("the CPU changed ({a} -> {b})"));
        }
        let a: Vec<&str> = self.gpus.iter().map(|g| Self::gpu_key(g)).collect();
        let b: Vec<&str> = other.gpus.iter().map(|g| Self::gpu_key(g)).collect();
        if a != b {
            let list = |v: &[&str]| {
                if v.is_empty() {
                    "none".to_string()
                } else {
                    v.join(", ")
                }
            };
            return Some(format!("the GPUs changed ({} -> {})", list(&a), list(&b)));
        }
        None
    }

    /// What a [`Self::difference`] means for the confidences picked on results of that other
    /// machine: saved all the same, and said wherever all of them are saved at once.
    pub fn picked_elsewhere(difference: &str) -> String {
        format!(
            "the stored results were measured on other hardware ({difference}), so the confidences \
             were picked for the devices of that machine; benchmark on this machine to pick them \
             for its own"
        )
    }

    pub fn current() -> Self {
        let hw = crate::backend::detect::hardware();
        Self {
            os: hw.os.clone(),
            arch: hw.arch.clone(),
            cpu: crate::system_info::cpu_name(),
            gpus: hw.gpus.iter().map(|g| g.to_string()).collect(),
        }
    }
}

/// Runtime versions recorded with the results.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct RuntimeVersions {
    pub openvino: Option<String>,
    pub onnxruntime: Option<String>,
    pub onnxruntime_flavor: Option<String>,
}

impl RuntimeVersions {
    pub fn of(rt: &crate::backend::Runtimes) -> Self {
        let info = rt.info();
        Self {
            openvino: (!info.openvino_version.is_empty()).then_some(info.openvino_version),
            onnxruntime: rt.onnxruntime_version(),
            onnxruntime_flavor: rt
                .has_ort()
                .then(|| rt.probe().ort.flavor.clone())
                .flatten(),
        }
    }
}
