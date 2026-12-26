//! Can this machine train, on what, and which families and sizes fit ([`capability`], pure over
//! [`HardwareInfo`]). Training needs one of:
//!
//! - an NVIDIA GPU (Windows / Linux x86_64) with compute capability 6.1 or newer that the pinned
//!   PyTorch build has kernels for, and a driver new enough for it: the CUDA 12.6 build
//!   ([`TrainLane::Cu126`], kernels for 5.0-9.0, any CUDA 12 driver) for Pascal to Hopper, the
//!   CUDA 13.0 build ([`TrainLane::Cu130`], 7.5-12.0, a CUDA 13 driver) for Blackwell;
//! - Apple silicon (macOS arm64) with MPS ([`TrainLane::Mps`]): the families whose 1-epoch smoke
//!   run passed there ([`TrainFamily::mps_ok`]).
//!
//! Every qualifying NVIDIA GPU is a [`Capability::cuda_options`] entry (the one with the most VRAM
//! first: the automatic pick); a run may name another one (`gpu: cuda:N`, [`Capability::for_gpu`]),
//! which then sets up that GPU's lane. The ordinal is the CUDA driver's, which is PyTorch's as long
//! as the child sees the service's `CUDA_VISIBLE_DEVICES` / `CUDA_DEVICE_ORDER` (it does: the
//! export runner passes both through).
//!
//! Otherwise the answer says why and points at the by-hand path (`scripts/train_model.py` in an
//! environment from `scripts/requirements-model-train.txt`, on another machine). Sizes whose
//! estimated VRAM ([`super::estimate`]) does not fit even at batch 1 are marked as not fitting.

use super::estimate::{self, Target};
use crate::backend::detect::{ComputeCapability, GpuVendor, HardwareInfo};
use crate::resources::catalog::TrainFamily;
use crate::resources::export::train::TrainLane;
use anyhow::{Result, bail};
use serde::Serialize;

/// Oldest compute capability offered (Pascal consumer cards, GTX 10xx).
pub const MIN_CC: ComputeCapability = ComputeCapability::new(6, 1);
/// Kernels of the PyTorch 2.14 CUDA 12.6 wheels on Windows (`TORCH_CUDA_ARCH_LIST` of the build).
pub const CU126_WINDOWS: &[(u32, u32)] = &[
    (5, 0),
    (6, 0),
    (6, 1),
    (7, 0),
    (7, 5),
    (8, 0),
    (8, 6),
    (9, 0),
];
/// ... on Linux.
pub const CU126_LINUX: &[(u32, u32)] = &[(5, 0), (6, 0), (7, 0), (7, 5), (8, 0), (8, 6), (9, 0)];
/// Kernels of the CUDA 13.0 wheels (Windows and Linux).
pub const CU130: &[(u32, u32)] = &[(7, 5), (8, 0), (8, 6), (9, 0), (10, 0), (12, 0)];
/// Oldest driver CUDA version of each lane.
pub const CU126_MIN_DRIVER: (u32, u32) = (12, 0);
pub const CU130_MIN_DRIVER: (u32, u32) = (13, 0);
/// Share of an Apple machine's unified memory the estimate may use.
pub const MPS_MEMORY_SHARE: f64 = 0.6;

/// A cubin of `sm_X.Y` runs on every GPU of major X and minor >= Y.
pub fn has_kernels(table: &[(u32, u32)], cc: ComputeCapability) -> bool {
    table
        .iter()
        .any(|&(ma, mi)| ma == cc.major && mi <= cc.minor)
}

/// The device a run trains on.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Accelerator {
    Cuda {
        /// CUDA device ordinal (`--device cuda:N`).
        ordinal: u32,
        name: String,
        compute_capability: ComputeCapability,
        vram_mb: u64,
        lane: TrainLane,
    },
    Mps {
        name: String,
        /// Unified memory the estimates may use, MB.
        memory_mb: u64,
    },
}

impl Accelerator {
    pub fn lane(&self) -> TrainLane {
        match self {
            Accelerator::Cuda { lane, .. } => *lane,
            Accelerator::Mps { .. } => TrainLane::Mps,
        }
    }

    /// The GPU's name (`NVIDIA GeForce RTX 3090`, `Apple M1`).
    pub fn name(&self) -> &str {
        match self {
            Accelerator::Cuda { name, .. } | Accelerator::Mps { name, .. } => name,
        }
    }

    /// Memory the estimates compare against, MB (0 = unknown).
    pub fn memory_mb(&self) -> u64 {
        match self {
            Accelerator::Cuda { vram_mb, .. } => *vram_mb,
            Accelerator::Mps { memory_mb, .. } => *memory_mb,
        }
    }

    /// `--device` of the training script.
    pub fn device_arg(&self) -> String {
        match self {
            Accelerator::Cuda { ordinal, .. } => format!("cuda:{ordinal}"),
            Accelerator::Mps { .. } => "mps".to_string(),
        }
    }

    pub fn target(&self) -> Target {
        match self {
            Accelerator::Cuda {
                compute_capability, ..
            } => Target::Cuda(*compute_capability),
            Accelerator::Mps { .. } => Target::Mps,
        }
    }

    /// The PyTorch backend the scripts run on, for the page: `Metal (Apple M1)`,
    /// `CUDA cuda:0 (NVIDIA GeForce RTX 3060)`.
    pub fn torch_backend(&self) -> String {
        match self {
            Accelerator::Cuda { name, .. } => format!("CUDA {} ({name})", self.device_arg()),
            Accelerator::Mps { name, .. } => format!("Metal ({name})"),
        }
    }

    /// One GPU choice of the page and the errors: `NVIDIA GeForce RTX 3090 (cuda:1, 24 GB,
    /// PyTorch cu126)`, `Apple M1 (mps)`.
    pub fn choice_label(&self) -> String {
        match self {
            Accelerator::Cuda {
                name,
                vram_mb,
                lane,
                ..
            } => format!(
                "{name} ({}, {} GB, PyTorch {})",
                self.device_arg(),
                vram_mb / 1024,
                lane.as_str()
            ),
            Accelerator::Mps { name, .. } => format!("{name} (mps)"),
        }
    }

    pub fn describe(&self) -> String {
        match self {
            Accelerator::Cuda {
                name,
                compute_capability,
                vram_mb,
                lane,
                ..
            } => format!(
                "{name} (compute capability {compute_capability}, {} GB, PyTorch {})",
                vram_mb / 1024,
                lane.as_str()
            ),
            Accelerator::Mps { name, memory_mb } => {
                format!(
                    "{name} (Apple MPS, {} GB unified memory usable)",
                    memory_mb / 1024
                )
            }
        }
    }
}

/// One size of a family on this machine.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SizeFit {
    pub size: &'static str,
    /// Trainable here (family available and the estimate fits at some batch).
    pub fits: bool,
    pub default_imgsz: u32,
    /// Largest batch whose estimate fits (None = does not fit / unknown memory).
    pub suggested_batch: Option<u32>,
    /// Estimate at the suggested batch (or 8), per 100 training images and epoch.
    pub vram_mb: Option<u64>,
    pub epoch_s_per_100: Option<f64>,
    pub latency: &'static str,
    /// RF-DETR: whether `auto` trains multi-scale here (None for the other families).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub multi_scale: Option<bool>,
    /// `suggested_batch` comes from the peak memory of an earlier run here
    /// ([`Capability::apply_measured`]), not the cost table.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub measured: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub why: Option<String>,
}

/// One family on this machine.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FamilyFit {
    pub family: TrainFamily,
    pub title: &'static str,
    pub license: &'static str,
    pub available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub why: Option<String>,
    pub sizes: Vec<SizeFit>,
}

/// What this machine can train.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Capability {
    pub available: bool,
    /// The automatic pick (the first of [`Self::cuda_options`] on a PC with NVIDIA GPUs).
    pub accelerator: Option<Accelerator>,
    /// Every NVIDIA GPU PyTorch can run on here, the automatic pick first (most VRAM first; the
    /// driver's order among equals). Empty on Apple silicon and without a usable NVIDIA GPU.
    pub cuda_options: Vec<Accelerator>,
    /// NVIDIA GPUs the CUDA driver numbers but PyTorch cannot run on: (ordinal, why).
    #[serde(skip)]
    passed_over: Vec<(u32, String)>,
    /// Why training is not available, or notes (GPUs passed over).
    pub reasons: Vec<String>,
    pub families: Vec<FamilyFit>,
    /// The machine has an NVIDIA GPU, usable or not.
    #[serde(skip)]
    has_nvidia: bool,
}

impl Capability {
    pub fn family(&self, f: TrainFamily) -> Option<&FamilyFit> {
        self.families.iter().find(|x| x.family == f)
    }

    /// Whether the page offers a GPU choice (more than one usable NVIDIA GPU).
    pub fn has_gpu_choice(&self) -> bool {
        self.cuda_options.len() > 1
    }

    /// The accelerator a run with `gpu` uses ([`gpu_arg`]: `cuda:N` of [`Self::cuda_options`],
    /// `mps` on Apple silicon; None = the automatic pick). Ok(None): no GPU and none asked for
    /// (the caller says what that means for it). An unknown, unusable or foreign choice is an
    /// error naming the usable ones.
    pub fn resolve_gpu(&self, gpu: Option<&str>) -> Result<Option<Accelerator>> {
        let Some(want) = gpu_arg(gpu)? else {
            return Ok(self.accelerator.clone());
        };
        let Some(auto) = &self.accelerator else {
            bail!("GPU {want} was chosen, but {}", self.summary());
        };
        if let Accelerator::Mps { .. } = auto {
            if want == "mps" {
                return Ok(Some(auto.clone()));
            }
            bail!(
                "GPU {want}: this machine runs PyTorch on {} only; there is no GPU to choose \
                 (leave it automatic or use mps)",
                auto.torch_backend()
            );
        }
        if let Some(a) = self.cuda_options.iter().find(|a| a.device_arg() == want) {
            return Ok(Some(a.clone()));
        }
        let usable = self
            .cuda_options
            .iter()
            .map(Accelerator::choice_label)
            .collect::<Vec<_>>()
            .join("; ");
        let why = want
            .strip_prefix("cuda:")
            .and_then(|n| n.parse::<u32>().ok())
            .and_then(|n| self.passed_over.iter().find(|(o, _)| *o == n))
            .map(|(_, why)| format!("PyTorch cannot train on it here ({why})"));
        match why {
            Some(why) => bail!("GPU {want}: {why}; usable: {usable}"),
            None if want == "mps" => {
                bail!("GPU mps: Apple MPS is on Apple silicon only; usable here: {usable}")
            }
            None => bail!("GPU {want}: no such CUDA device here; usable: {usable}"),
        }
    }

    /// This capability on the GPU `gpu` names ([`Self::resolve_gpu`]): its accelerator, the
    /// families' fits and suggested batches re-estimated for that GPU's memory.
    pub fn for_gpu(&self, gpu: Option<&str>) -> Result<Capability> {
        let accel = self.resolve_gpu(gpu)?;
        if accel == self.accelerator {
            return Ok(self.clone());
        }
        Ok(Capability {
            families: families(accel.as_ref()),
            accelerator: accel,
            ..self.clone()
        })
    }

    /// Suggest batches from measured peaks ([`estimate::batch_from_peak`]): for each size at its
    /// default input size, the newest of `peaks` of the same family, size, input size and
    /// (RF-DETR) multi-scale setting on this accelerator replaces the table's suggestion.
    pub fn apply_measured(&mut self, peaks: &[MeasuredPeak]) {
        let Some(accel) = &self.accelerator else {
            return;
        };
        let (device, mem) = (accel.describe(), accel.memory_mb());
        if mem == 0 {
            return;
        }
        // MPS: the measured peak is the driver's allocation (with the allocator's cache), the
        // memory already a conservative share of the RAM: no further 10% slack. CUDA: 90% of the
        // VRAM, and the CUDA context, which the fixed part counts, is not in the peak.
        let (budget, beside_peak) = match accel {
            Accelerator::Mps { .. } => (mem.saturating_mul(10) / 9, 0),
            Accelerator::Cuda { .. } => (mem, estimate::CUDA_CONTEXT_MB),
        };
        for f in &mut self.families {
            for s in &mut f.sizes {
                if !f.available {
                    continue;
                }
                let Some(p) = peaks.iter().rev().find(|p| {
                    p.family == f.family
                        && p.size == s.size
                        && p.imgsz == s.default_imgsz
                        && p.device == device
                        && s.multi_scale.is_none_or(|m| m == p.multi_scale)
                }) else {
                    continue;
                };
                let Some((base, _)) = estimate::memory_cost(f.family, s.size, accel.target())
                else {
                    continue;
                };
                let used = p.peak_mb + f64::from(beside_peak);
                // A batch a training finished with is not lowered while it fits the whole memory: the
                // slack is for the others, one that ran out of memory after some epochs included.
                let trained = (p.finished && used <= mem as f64).then_some(p.batch);
                let fits = estimate::batch_from_peak(base, p.batch, used, budget);
                if let Some(b) = fits.max(trained) {
                    s.suggested_batch = Some(b);
                    s.fits = true;
                    s.why = None;
                    s.measured = true;
                }
            }
        }
    }

    /// What a person who starts to collect frames has to know first: this machine cannot train a
    /// model from them. None where it can. The one wording of Home, the Collect tab and the
    /// strip's next step.
    pub fn no_training_note(&self) -> Option<&'static str> {
        if self.available {
            return None;
        }
        Some(if self.has_nvidia {
            "This machine has an NVIDIA GPU, but as it is now it cannot train a model on it (the \
             Train tab says why). Frames you collect and review here can be exported and trained \
             on another machine."
        } else {
            "This machine cannot train a model itself: that needs an NVIDIA GPU or Apple silicon. \
             Frames you collect and review here can be exported and trained on another machine."
        })
    }

    /// One line for logs and the CLI.
    pub fn summary(&self) -> String {
        match &self.accelerator {
            Some(a) => format!("training available on {}", a.describe()),
            None => format!(
                "training is not available on this machine: {}",
                self.reasons.join("; ")
            ),
        }
    }
}

/// The peak GPU memory one earlier run measured (`mem_gb` of its epochs), for
/// [`Capability::apply_measured`].
#[derive(Debug, Clone, PartialEq)]
pub struct MeasuredPeak {
    pub family: TrainFamily,
    pub size: String,
    pub imgsz: u32,
    /// RF-DETR trained multi-scale.
    pub multi_scale: bool,
    /// The accelerator's [`Accelerator::describe`].
    pub device: String,
    pub batch: u32,
    pub peak_mb: f64,
    /// The run finished, and its training ended with this batch (it did not fail after some epochs).
    pub finished: bool,
}

/// The by-hand path, appended to "not available" answers. The scripts ship in `scripts/` of the
/// release archives and installers (the service itself runs the copies embedded in the binary,
/// [`crate::resources::export::train`]). The command ran as written, on the CPU, down to a checked
/// ONNX (`--epochs 1 --workers 0` added); `--allow-cpu` is a no-op when PyTorch sees a GPU.
pub const BY_HAND: &str = "the easy way: install Blue Onyx Prism on a machine with an NVIDIA GPU or \
    Apple silicon and train your export there \
    (https://github.com/patrickgods1/blue-onyx-prism/blob/main/docs/training/README.md#collect-here-train-elsewhere). \
    By hand, on a machine with a GPU or slowly on this one's CPU, with the scripts folder of the \
    release: `blue-onyx-prism train prepare --out prepared`, `uv venv --python 3.13 .venv`, `uv pip install -r \
    scripts/requirements-model-train.txt`, put yolo26n.pt from \
    https://github.com/ultralytics/assets/releases here (AGPL-3.0, so is the result), then \
    `.venv/bin/python scripts/train_model.py --trainer ultralytics --family yolo26 --size n \
    --name my-model --weights yolo26n.pt --data prepared --out-dir models --work train-work \
    --export-script scripts/export_model.py --allow-cpu` (Windows: .venv\\Scripts\\python.exe) and \
    add models/my-model.onnx with its .yaml on the Config page (Add a model by path)";

/// A GPU choice as typed (`cuda:1`, ` CUDA:1 `; empty or `auto` = the automatic pick) in its
/// canonical form (`cuda:N`, `mps`); anything else is an error saying what is accepted.
pub fn gpu_arg(gpu: Option<&str>) -> Result<Option<String>> {
    let Some(g) = gpu.map(|g| g.trim().to_ascii_lowercase()) else {
        return Ok(None);
    };
    if g.is_empty() || g == "auto" {
        return Ok(None);
    }
    if g == "mps" {
        return Ok(Some(g));
    }
    match g.strip_prefix("cuda:").map(|n| n.trim().parse::<u32>()) {
        Some(Ok(n)) => Ok(Some(format!("cuda:{n}"))),
        _ => bail!(
            "GPU '{g}' is not cuda:N (N = the CUDA device number, see `train capability`), mps or \
             auto"
        ),
    }
}

/// Decide what `hw` can train. `ram_gb`: total system memory (Apple unified memory), if known.
pub fn capability(hw: &HardwareInfo, ram_gb: Option<f64>) -> Capability {
    let mut reasons = Vec::new();
    let mut passed_over = Vec::new();
    let mut cuda_options = Vec::new();
    let accel = if hw.is_apple_silicon() {
        let name = hw
            .gpus_of(GpuVendor::Apple)
            .next()
            .map_or_else(|| "Apple GPU".to_string(), |g| g.name.clone());
        let memory_mb = ram_gb.map_or(0, |g| estimate::to_u64(g * 1024.0 * MPS_MEMORY_SHARE));
        Some(Accelerator::Mps { name, memory_mb })
    } else {
        cuda_options = cuda_gpus(hw, &mut reasons, &mut passed_over);
        cuda_options.first().cloned()
    };
    if accel.is_none() && reasons.is_empty() {
        reasons.push(if hw.is_macos() {
            "Intel Macs have no PyTorch 2.14 GPU support (Apple MPS needs Apple silicon)"
                .to_string()
        } else if !hw.has_vendor(GpuVendor::Nvidia) {
            format!(
                "no NVIDIA GPU found (training needs CUDA on {}/{} or Apple silicon; Intel and \
                 AMD GPUs are not supported by the pinned PyTorch)",
                hw.os, hw.arch
            )
        } else {
            "no usable NVIDIA GPU".to_string()
        });
    }
    if accel.is_none() {
        reasons.push(BY_HAND.to_string());
    }
    Capability {
        available: accel.is_some(),
        families: families(accel.as_ref()),
        accelerator: accel,
        cuda_options,
        passed_over,
        reasons,
        has_nvidia: hw.has_vendor(GpuVendor::Nvidia),
    }
}

fn families(accel: Option<&Accelerator>) -> Vec<FamilyFit> {
    TrainFamily::ALL
        .into_iter()
        .map(|f| family_fit(f, accel))
        .collect()
}

/// The NVIDIA GPUs PyTorch can train on, the one with the most VRAM first (a stable order: the
/// driver's among equals). Every GPU passed over adds its reason (and, when the driver numbers
/// it, its ordinal to `passed_over`).
fn cuda_gpus(
    hw: &HardwareInfo,
    reasons: &mut Vec<String>,
    passed_over: &mut Vec<(u32, String)>,
) -> Vec<Accelerator> {
    let nvidia: Vec<_> = hw.gpus_of(GpuVendor::Nvidia).collect();
    if nvidia.is_empty() {
        return Vec::new();
    }
    let platform_ok = matches!(
        (hw.os.as_str(), hw.arch.as_str()),
        ("windows", "x86_64") | ("linux", "x86_64")
    );
    if !platform_ok {
        reasons.push(format!(
            "no pinned PyTorch CUDA build for {}/{} (Windows and Linux x86_64 only)",
            hw.os, hw.arch
        ));
        return Vec::new();
    }
    let Some(driver) = hw.cuda_driver else {
        reasons.push(
            "the NVIDIA driver does not report a CUDA version (driver missing or too old); \
             install a current NVIDIA driver (CUDA 12 or newer)"
                .to_string(),
        );
        return Vec::new();
    };
    let cu126 = if hw.is_windows() {
        CU126_WINDOWS
    } else {
        CU126_LINUX
    };
    let mut found: Vec<Accelerator> = Vec::new();
    for g in nvidia {
        let Some(cuda) = g.cuda else {
            reasons.push(format!("{}: not visible to the CUDA driver", g.name));
            continue;
        };
        let cc = cuda.compute_capability;
        let lane = if cc < MIN_CC {
            Err(format!(
                "compute capability {cc} is older than {MIN_CC} (Pascal GTX 10xx)"
            ))
        } else if has_kernels(cu126, cc) {
            if (driver.major, driver.minor) < CU126_MIN_DRIVER {
                Err(format!(
                    "the driver supports CUDA {driver}; PyTorch's CUDA 12.6 build needs a CUDA 12 \
                     driver: update the NVIDIA driver"
                ))
            } else {
                Ok(TrainLane::Cu126)
            }
        } else if has_kernels(CU130, cc) {
            if (driver.major, driver.minor) < CU130_MIN_DRIVER {
                Err(format!(
                    "compute capability {cc} needs PyTorch's CUDA 13.0 build, which needs a CUDA \
                     13 driver (this one supports {driver}): update the NVIDIA driver"
                ))
            } else {
                Ok(TrainLane::Cu130)
            }
        } else {
            Err(format!(
                "the pinned PyTorch 2.14 builds have no kernels for compute capability {cc}"
            ))
        };
        match lane {
            Ok(lane) => found.push(Accelerator::Cuda {
                ordinal: cuda.ordinal,
                name: g.name.clone(),
                compute_capability: cc,
                vram_mb: g.vram_mb,
                lane,
            }),
            Err(why) => {
                reasons.push(format!("{}: {why}", g.name));
                passed_over.push((cuda.ordinal, format!("{}: {why}", g.name)));
            }
        }
    }
    // Stable: equal VRAM keeps the driver's order (the first of them is the automatic pick).
    found.sort_by_key(|a| std::cmp::Reverse(a.memory_mb()));
    found
}

fn family_fit(f: TrainFamily, accel: Option<&Accelerator>) -> FamilyFit {
    let why = match accel {
        None => Some("no GPU to train on".to_string()),
        Some(Accelerator::Mps { .. }) if !f.mps_ok() => f.mps_note().map(str::to_string),
        _ => None,
    };
    let available = why.is_none();
    let sizes = f
        .sizes()
        .iter()
        .map(|&size| {
            let imgsz = f.default_imgsz(size);
            let mem = accel.map_or(0, Accelerator::memory_mb);
            // No accelerator: mem 0, nothing is asked of the target.
            let target = accel.map_or(
                estimate::Target::Cuda(crate::backend::detect::ComputeCapability::new(8, 6)),
                Accelerator::target,
            );
            // RF-DETR's `auto` multi-scale: on when it fits batch 4, else off (and the batch
            // suggested for off).
            let fits = |ms: bool| estimate::suggest_batch_with(f, size, imgsz, mem, ms, target);
            let multi_scale = f == TrainFamily::Rfdetr
                && (mem == 0
                    || fits(true).is_some_and(|b| b >= super::recipe::MULTI_SCALE_MIN_BATCH));
            let batch = if mem > 0 { fits(multi_scale) } else { Some(8) };
            let est = accel.and_then(|a| {
                estimate::estimate_with(
                    f,
                    size,
                    imgsz,
                    batch.unwrap_or(1),
                    100,
                    1,
                    a.target(),
                    multi_scale,
                )
            });
            let (fits, why) = if !available {
                (false, None)
            } else if batch.is_none() {
                (
                    false,
                    Some(format!(
                        "needs more than the {} GB of this GPU even at batch 1 (estimate)",
                        mem / 1024
                    )),
                )
            } else {
                (true, None)
            };
            SizeFit {
                size,
                fits,
                default_imgsz: imgsz,
                suggested_batch: batch.filter(|_| available),
                vram_mb: est.map(|e| e.vram_mb),
                epoch_s_per_100: est.map(|e| e.epoch_s),
                latency: estimate::latency_hint(f, size),
                multi_scale: (f == TrainFamily::Rfdetr).then_some(multi_scale),
                measured: false,
                why,
            }
        })
        .collect();
    FamilyFit {
        family: f,
        title: f.title(),
        license: f.license(),
        available,
        why,
        sizes,
    }
}

/// A capability for the machine the tests run on, so jobs planned with it find a training
/// environment for this platform: the M1 on macOS arm64, else an RTX 3060 (8.6, 12 GB, CUDA 12.8
/// driver) on this OS.
#[cfg(test)]
pub(crate) fn host_for_tests() -> Capability {
    use crate::backend::detect::{CudaInfo, GpuAdapter, apple_gpu};
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    let hw = if os == "macos" && arch == "aarch64" {
        HardwareInfo::new(os, arch, vec![apple_gpu("Apple M1")])
    } else {
        HardwareInfo::new(
            os,
            arch,
            vec![GpuAdapter {
                vendor: GpuVendor::Nvidia,
                name: "NVIDIA GeForce RTX 3060".into(),
                vram_mb: 12288,
                index: 0,
                discrete: true,
                cuda: Some(CudaInfo {
                    ordinal: 0,
                    compute_capability: ComputeCapability::new(8, 6),
                }),
            }],
        )
        .with_cuda_driver(12, 8)
    };
    capability(&hw, Some(16.0))
}

#[cfg(test)]
mod tests;
