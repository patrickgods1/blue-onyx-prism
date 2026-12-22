//! Resource catalog (docs/history/PLAN.md, "Resource catalog"): every file the service can download,
//! pinned by URL, SHA-256 and size. Pure data, no I/O.
//!
//! One table per resource kind:
//! - `OPENVINO`: `openvino-runtime` per `(os, arch)`, provides `openvino:*`.
//! - `ONNXRUNTIME`: `onnxruntime-{cpu,cuda,directml,coreml}` per `(os, arch)`. `cpu` and `coreml`
//!   are the `Microsoft.ML.OnnxRuntime` NuGet package (one for every platform; on macOS its
//!   library has both providers), `cuda` (the CUDA 12 `Microsoft.ML.OnnxRuntime.Gpu.Windows` /
//!   `.Gpu.Linux` packages of Microsoft's `onnxruntime-cuda-12` feed, [`ORT_CUDA12_FEED`])
//!   includes TensorRT's provider library (TensorRT itself is not downloadable), `directml` is
//!   two NuGet packages (ONNX Runtime + `DirectML.dll`).
//! - `CUDA_LIBS`: `nvidia-cuda-libs`, NVIDIA's CUDA 12.8 / cuDNN 9.10 redistributable wheels from
//!   PyPI (Windows x64, Linux x64). Large and opt-in.
//! - [`MODELS`]: the Hugging Face models of `download.rs` (`.onnx` + `.yaml` for YOLOv5 and
//!   RT-DETRv2; `.onnx` only for D-FINE and RF-DETR), pinned to a repo commit so the hashes cannot
//!   drift.
//! - [`EXPORT_MODELS`]: models exported on this machine by [`super::export`] when the user asks
//!   for it ([`ExportRecipe`]): Ultralytics YOLOv8/9/10/11/12/26 (AGPL-3.0, official `.pt` release
//!   assets), RF-DETR L (Roboflow's safetensors + config) and DEIMv2 (Intellindust's safetensors +
//!   config, exported with the official code, `DEIMV2_SRC_ID`). Never downloaded or exported
//!   automatically.
//! - [`TOOLS`]: `tool:uv`, Astral's uv per platform (it installs Python and the pinned packages of
//!   `scripts/requirements-model-export.txt`), `tool:deimv2-src`, the DEIMv2 source archive, and
//!   `tool:vc-runtime` (Windows x64), Microsoft's Visual C++ runtime DLLs from the `msvc-runtime`
//!   wheel on PyPI; all used only by the model export.
//!
//! This is the single source of truth for the pinned versions and URLs: `setup_openvino` and
//! `setup_onnxruntime` read their packages from here.
//!
//! Where the hashes come from: OpenVINO `<archive>.sha256` files on storage.openvinotoolkit.org;
//! the PyPI JSON API for the
//! NVIDIA wheels; Hugging Face LFS `oid`s for `.onnx` files; NuGet packages and `.yaml` files were
//! downloaded and hashed (the yaml git blob ids match the Hugging Face tree; each ONNX Runtime
//! NuGet's author signature and signed content hash were checked, and for nuget.org also the
//! repository countersignature and the catalog's `packageHash` SHA-512); the GitHub release
//! API `digest` for the Ultralytics weights (downloaded and hashed), Hugging Face LFS `oid`s for
//! the RF-DETR / DEIMv2 safetensors (downloaded and hashed; their `config.json` files downloaded and
//! hashed), the GitHub archive of the DEIMv2 commit (downloaded and hashed), the release's
//! `<archive>.sha256` files for uv (archives downloaded and checked against them), and the PyPI
//! digest of the `msvc-runtime` wheel (downloaded and hashed, its DLLs hashed one by one).

use crate::backend::detect::ComputeCapability;
use crate::backend::spec::{Runtime, Target};
use crate::model::ModelFamilyKind;
use serde::{Serialize, Serializer};

/// NuGet v3 flat container (`PackageBaseAddress`) of Microsoft's `onnxruntime-cuda-12` feed: the
/// ONNX Runtime team's Azure DevOps feed (organization `aiinfra`, project `PublicPackages`,
/// index https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/nuget/v3/index.json,
/// the PublicPackages project whose feeds https://onnxruntime.ai/docs/install/ links). A literal for `concat!` in the runtime pins;
/// [`ORT_CUDA12_FEED`] is the same text.
macro_rules! ort_cuda12_feed {
    () => {
        "https://aiinfra.pkgs.visualstudio.com/2692857e-05ef-43b4-ba9c-ccf1c22c437c/_packaging/9387c3aa-d9ad-4513-968c-383f6f7f53b8/nuget/v3/flat2/"
    };
}
/// Where the `cuda` flavor's packages come from (the same package IDs as nuget.org's, which are
/// the CUDA 13 build).
pub const ORT_CUDA12_FEED: &str = ort_cuda12_feed!();

mod autolabel;
mod models;
mod runtimes;
mod tools;
mod train;

pub use autolabel::*;
pub use models::*;
pub(crate) use runtimes::*;
pub use tools::*;
pub use train::*;

/// Pinned OpenVINO runtime version.
pub const OPENVINO_VERSION: &str = "2026.5.0";
/// Pinned ONNX Runtime version of the `cpu`, `directml` and `coreml` flavors. The `ort` crate is
/// built without `api-NN` features, so any ONNX Runtime 1.17+ library loads; 1.24.4 is the newest
/// release with a DirectML package (`Microsoft.ML.OnnxRuntime.DirectML` on NuGet and
/// `onnxruntime-directml` on PyPI stop at 1.24.4; the 1.25+ Windows packages have no DirectML
/// provider, checked on their export tables). The CUDA flavor has its own pin,
/// [`ONNXRUNTIME_CUDA_VERSION`]; one flavor loads per process, so they need not match.
pub const ONNXRUNTIME_VERSION: &str = "1.24.4";
/// Pinned ONNX Runtime version of the `cuda` flavor (the CUDA 12 build, split from the CUDA 13
/// one since 1.25: nuget.org and PyPI carry only CUDA 13, so it comes from [`ORT_CUDA12_FEED`]). Newer than the other flavors on purpose: 1.23 through 1.27
/// built the Windows package for Turing (7.5) and up, 1.28+ builds it with Pascal (`sm_61`)
/// kernels again, so GTX 10-series cards run CUDA (see [`ORT_CUDA_BUILDS`]).
pub const ONNXRUNTIME_CUDA_VERSION: &str = "1.32.0";

/// Pinned ONNX Runtime version of `flavor`.
pub const fn onnxruntime_version(flavor: Flavor) -> &'static str {
    match flavor {
        Flavor::Cuda => ONNXRUNTIME_CUDA_VERSION,
        Flavor::Cpu | Flavor::DirectMl | Flavor::CoreMl => ONNXRUNTIME_VERSION,
    }
}

/// Which CUDA toolkit generation a CUDA flavor and its `nvidia-cuda-libs` belong to. One lane
/// today. A CUDA 13 lane (Turing and newer only: CUDA 13 dropped Maxwell, Pascal and Volta;
/// `gpu_cuda13` archives, `*_cu13` wheels, driver R580+) would be a second variant here plus its
/// rows in [`ORT_CUDA_BUILDS`], the runtime table and the wheel table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CudaLane {
    Cuda12,
}

impl CudaLane {
    /// "CUDA 12".
    pub const fn label(self) -> &'static str {
        match self {
            CudaLane::Cuda12 => "CUDA 12",
        }
    }

    /// Lowest CUDA version the NVIDIA driver must support (`cuDriverGetVersion`): CUDA 12.x
    /// applications run on R525 and newer drivers under CUDA minor-version compatibility (the
    /// build ships SASS for every supported GPU, so no PTX JIT by a newer driver is needed).
    pub const fn min_driver_cuda(self) -> (u32, u32) {
        match self {
            CudaLane::Cuda12 => (12, 0),
        }
    }

    /// The `nvidia-*-libs` resource of the lane.
    pub const fn libs_id(self) -> &'static str {
        match self {
            CudaLane::Cuda12 => CUDA_LIBS_ID,
        }
    }
}

/// GPU code in a CUDA build: which compute capabilities its kernels run on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CudaArchs {
    /// Real (SASS) architectures: run on GPUs of the same major version and a minor version at
    /// least this one (an `sm_86` cubin runs on 8.6 and 8.9, not on 8.0 or 9.0).
    pub sass: &'static [ComputeCapability],
    /// Virtual (PTX) architectures: JIT-compiled by the driver for any GPU at or above them.
    pub ptx: &'static [ComputeCapability],
}

impl CudaArchs {
    /// Whether a GPU of compute capability `cc` has kernels in this build.
    pub fn runs_on(&self, cc: ComputeCapability) -> bool {
        self.sass
            .iter()
            .any(|a| a.major == cc.major && a.minor <= cc.minor)
            || self.ptx.iter().any(|a| *a <= cc)
    }

    /// Lowest compute capability with kernels.
    pub fn min(&self) -> Option<ComputeCapability> {
        self.sass.iter().chain(self.ptx).min().copied()
    }

    /// "7.5, 8.6, 8.9 (PTX 9.0)".
    pub fn describe(&self) -> String {
        let list = |v: &[ComputeCapability]| {
            v.iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        };
        match (self.sass.is_empty(), self.ptx.is_empty()) {
            (_, true) => list(self.sass),
            (true, false) => format!("PTX {}", list(self.ptx)),
            (false, false) => format!("{} (PTX {})", list(self.sass), list(self.ptx)),
        }
    }
}

const fn cc(major: u32, minor: u32) -> ComputeCapability {
    ComputeCapability::new(major, minor)
}

/// GPU code of one ONNX Runtime CUDA release build, keyed by OS, lane and version, so both the
/// catalog's build and an older installed one can be judged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OrtCudaBuild {
    pub os: &'static str,
    pub lane: CudaLane,
    pub version: &'static str,
    pub archs: CudaArchs,
}

/// The CUDA builds this program knows the GPU code of (each row says where its list comes from:
/// `CMAKE_CUDA_ARCHITECTURES` of the ONNX Runtime packaging pipelines, checked on the shipped
/// provider library's embedded fatbinaries).
pub(crate) static ORT_CUDA_BUILDS: &[OrtCudaBuild] = &[
    // Windows x64, 1.24.4 (`onnxruntime-win-x64-gpu-1.24.4.zip`): `CudaArchs` for CUDA 12.8 in
    // `tools/ci_build/github/azure-pipelines/cuda-packaging-pipeline.yml` on rel-1.24.4 is
    // `75-real;86-real;89-real;90-virtual`. The shipped `onnxruntime_providers_cuda.dll` holds 200
    // fatbinaries, each with SASS for sm_75, sm_86 and sm_89 and PTX for compute_90. So 7.5 is the
    // minimum; 6.x (Pascal), 7.0/7.2 (Volta) and 8.0 (A100) fail with
    // `cudaErrorNoKernelImageForDevice`. Kept so an installed 1.24.4 is judged correctly.
    OrtCudaBuild {
        os: "windows",
        lane: CudaLane::Cuda12,
        version: "1.24.4",
        archs: CudaArchs {
            sass: &[cc(7, 5), cc(8, 6), cc(8, 9)],
            ptx: &[cc(9, 0)],
        },
    },
    // Windows x64, 1.31.0 (`onnxruntime-win-x64-gpu_cuda12-1.31.0.zip`): `CudaArchs` for CUDA 12.8
    // in `tools/ci_build/github/azure-pipelines/c-api-noopenmp-packaging-pipelines.yml` on
    // rel-1.31.0 is `61-real;75-real;86-real;89-real;120-real` (Pascal came back in 1.28.0; 1.29+
    // ships no PTX). Checked on the shipped `onnxruntime_providers_cuda.dll` (607 fatbinaries):
    // every kernel has SASS for sm_61, sm_75, sm_86, sm_89 and sm_120; a subset also carries
    // sm_90 and PTX compute_120 (kernels compiled with their own architecture lists), which does
    // not make 9.0 runnable. Minimum 6.1 (GTX 10-series); 7.0 (Volta), 8.0 (A100), 9.0 (H100)
    // and 10.0 (B200) are gaps. Run on a GTX 1070 Ti with cuDNN 9.8 (RF-DETR, D-FINE, YOLO).
    OrtCudaBuild {
        os: "windows",
        lane: CudaLane::Cuda12,
        version: "1.31.0",
        archs: CudaArchs {
            sass: &[cc(6, 1), cc(7, 5), cc(8, 6), cc(8, 9), cc(12, 0)],
            ptx: &[],
        },
    },
    // Windows x64, 1.31.1 (`onnxruntime-win-x64-gpu_cuda12-1.31.1.zip`): the same
    // GPU code as 1.31.0. The shipped `onnxruntime_providers_cuda.dll` was scanned without
    // cuobjdump (fatbinary headers, magic 0xBA55ED50, every entry walked to the container's end;
    // the same scan of the 1.31.0 DLL gives the identical tally): 607 fatbinaries, 175 of them
    // the general kernels with SASS sm_61, sm_75, sm_86, sm_89 and sm_120; the rest are
    // architecture-specific (290 sm_90 only, 91 sm_86/89/120, 38 sm_75/86/89 + PTX compute_120,
    // 9 sm_120, 4 sm_75/86/89/120), none adds a GPU below 6.1 or makes 7.0, 8.0, 9.0 or 10.0
    // runnable. Imports the same CUDA libraries as 1.31.0. Run on a GTX 1070 Ti with cuDNN 9.8
    // (RF-DETR nano, YOLOv5): same detections as the CPU and as 1.31.0, same speed. The catalog's
    // `Microsoft.ML.OnnxRuntime.Gpu.Windows` 1.31.1 of the CUDA 12 feed scans the same (607, the
    // same groups); the feed's 1.31.0 DLLs are byte-identical to the GitHub 1.31.0 archive's.
    OrtCudaBuild {
        os: "windows",
        lane: CudaLane::Cuda12,
        version: "1.31.1",
        archs: CudaArchs {
            sass: &[cc(6, 1), cc(7, 5), cc(8, 6), cc(8, 9), cc(12, 0)],
            ptx: &[],
        },
    },
    // Windows x64, 1.32.0 (`Microsoft.ML.OnnxRuntime.Gpu.Windows` 1.32.0 of the CUDA 12 feed):
    // `CudaArchs` for CUDA 12.8 in `c-api-noopenmp-packaging-pipelines.yml` on rel-1.32.0 is
    // still `61-real;75-real;86-real;89-real;120-real`. The shipped
    // `onnxruntime_providers_cuda.dll` scanned as the 1.31.1 row (the scan reproduces that row's
    // tally on the 1.31.1 DLL; the containers fill the `.nv_fatb` section to its padding): 329
    // fatbinaries, every entry compressed, 184 of them the general kernels with SASS sm_61,
    // sm_75, sm_86, sm_89 and sm_120; the rest architecture-specific (93 sm_86/89/120, 39
    // sm_75/86/89 + PTX compute_120, 9 sm_120, 4 sm_75/86/89/120). The 290 sm_90-only
    // containers of 1.31.1 (123 KB in all) are gone; 9.0 was never runnable. Imports the same
    // CUDA libraries as 1.31.1 (plus `dxgi.dll`). The feed's package was built from commit
    // 48bf328, one commit before the v1.32.0 tag (fab30a4, a cherry-pick of LLM / MoE contrib
    // kernels, a logging API and Eigen 5.0.1, which nuget.org's 1.32.0 packages and the GitHub
    // archives carry); its Eigen is the 1.31.1 one. Run on a GTX 1070 Ti with cuDNN 9.10.2
    // (IPcam-general, 24 images): the same 88 boxes as 1.31.1 (confidence within 7e-8) and the
    // CPU (within 1.5e-6), the same speed (19 ms median side by side).
    OrtCudaBuild {
        os: "windows",
        lane: CudaLane::Cuda12,
        version: "1.32.0",
        archs: CudaArchs {
            sass: &[cc(6, 1), cc(7, 5), cc(8, 6), cc(8, 9), cc(12, 0)],
            ptx: &[],
        },
    },
    // Linux x64, 1.24.4 (`onnxruntime-linux-x64-gpu-1.24.4.tgz`): `CUDA_ARCHS="60-real;70-real;
    // 75-real;80-real;90a-real;90-virtual"` for CUDA 12.8 in
    // `tools/ci_build/github/linux/build_cuda_c_api_package.sh` on rel-1.24.4 (`sm_90a` runs on
    // 9.0 only, as `9.0` here). Minimum 6.0.
    OrtCudaBuild {
        os: "linux",
        lane: CudaLane::Cuda12,
        version: "1.24.4",
        archs: CudaArchs {
            sass: &[cc(6, 0), cc(7, 0), cc(7, 5), cc(8, 0), cc(9, 0)],
            ptx: &[cc(9, 0)],
        },
    },
    // Linux x64, 1.31.0 (`onnxruntime-linux-x64-gpu_cuda12-1.31.0.tgz`): `CUDA_ARCHS="60-real;
    // 70-real;75-real;80-real;86-real;89-real;90-real;120-real"` for CUDA 12 in
    // `tools/ci_build/github/linux/build_cuda_c_api_package.sh` on rel-1.31.0. Checked on the
    // shipped `libonnxruntime_providers_cuda.so` (609 fatbinaries): SASS for exactly these, no
    // PTX. Minimum 6.0.
    OrtCudaBuild {
        os: "linux",
        lane: CudaLane::Cuda12,
        version: "1.31.0",
        archs: CudaArchs {
            sass: &[
                cc(6, 0),
                cc(7, 0),
                cc(7, 5),
                cc(8, 0),
                cc(8, 6),
                cc(8, 9),
                cc(9, 0),
                cc(12, 0),
            ],
            ptx: &[],
        },
    },
    // Linux x64, 1.31.1 (`onnxruntime-linux-x64-gpu_cuda12-1.31.1.tgz`): the
    // shipped `libonnxruntime_providers_cuda.so` scanned as the Windows row: 609 fatbinaries, 175
    // general ones with SASS sm_60, 70, 75, 80, 86, 89, 90 and 120, the rest architecture-specific
    // subsets of those (292 sm_90 only); no PTX. Same list as 1.31.0, minimum 6.0. The catalog's
    // `Microsoft.ML.OnnxRuntime.Gpu.Linux` 1.31.1 of the CUDA 12 feed scans the same.
    OrtCudaBuild {
        os: "linux",
        lane: CudaLane::Cuda12,
        version: "1.31.1",
        archs: CudaArchs {
            sass: &[
                cc(6, 0),
                cc(7, 0),
                cc(7, 5),
                cc(8, 0),
                cc(8, 6),
                cc(8, 9),
                cc(9, 0),
                cc(12, 0),
            ],
            ptx: &[],
        },
    },
    // Linux x64, 1.32.0 (`Microsoft.ML.OnnxRuntime.Gpu.Linux` 1.32.0 of the CUDA 12 feed, commit
    // 48bf328 as the Windows row): `CUDA_ARCHS` for CUDA 12.8 in `build_cuda_c_api_package.sh`
    // on rel-1.32.0 is unchanged. The shipped `libonnxruntime_providers_cuda.so`: 621
    // fatbinaries, 184 general ones with SASS sm_60, 70, 75, 80, 86, 89, 90 and 120, the rest
    // architecture-specific subsets (292 sm_90 only; 48 sm_80/90/120, the FlashAttention
    // kernels whose sm_80 code now also serves 8.6 and 8.9); no PTX. Same list, minimum 6.0.
    OrtCudaBuild {
        os: "linux",
        lane: CudaLane::Cuda12,
        version: "1.32.0",
        archs: CudaArchs {
            sass: &[
                cc(6, 0),
                cc(7, 0),
                cc(7, 5),
                cc(8, 0),
                cc(8, 6),
                cc(8, 9),
                cc(9, 0),
                cc(12, 0),
            ],
            ptx: &[],
        },
    },
];

/// GPU code of the ONNX Runtime `version` CUDA build of `lane` for `os`; None when the catalog
/// does not know that build (another OS, or a user-managed library of another version).
pub(crate) fn ort_cuda_archs(
    os: &str,
    lane: CudaLane,
    version: &str,
) -> Option<&'static CudaArchs> {
    ORT_CUDA_BUILDS
        .iter()
        .find(|b| b.os == os && b.lane == lane && b.version == version)
        .map(|b| &b.archs)
}

/// GPU code of the catalog's CUDA build ([`ONNXRUNTIME_CUDA_VERSION`]) for `os`.
pub(crate) fn ort_cuda_catalog_archs(os: &str) -> Option<&'static CudaArchs> {
    ort_cuda_archs(os, CudaLane::Cuda12, ONNXRUNTIME_CUDA_VERSION)
}

/// Lowest compute capability TensorRT 10 (the `ort:tensorrt` provider's library) supports:
/// Turing. TensorRT 10 never supported Pascal and dropped Volta in 10.5 (NVIDIA's support
/// matrix), whatever the ONNX Runtime build has kernels for.
pub const TENSORRT_MIN_CC: ComputeCapability = cc(7, 5);

/// Pinned DirectML redistributable (NuGet `Microsoft.AI.DirectML`).
pub const DIRECTML_VERSION: &str = "1.15.4";
/// Pinned cuDNN of `nvidia-cuda-libs`. 9.10.x is the last cuDNN with kernels for GPUs before
/// Turing (Maxwell, Pascal, Volta: deprecated in 9.9, removed in 9.11.0), so this must stay below
/// 9.11 while the CUDA 12 lane of [`ORT_CUDA_BUILDS`] lists SASS below 7.5 (a test checks it).
pub const CUDNN_VERSION: &str = "9.10.2.21";
/// Version label of `nvidia-cuda-libs`: CUDA 12.8 Update 1 components (ONNX Runtime's CUDA 12
/// build is compiled with CUDA 12.8 and needs CUDA >= 12.8) and cuDNN [`CUDNN_VERSION`].
pub(crate) const CUDA_LIBS_VERSION: &str = "cuda-12.8.1+cudnn-9.10.2.21";

/// Downloads larger than this need `allow_large_downloads` (or a click in the UI).
pub const LARGE_DOWNLOAD_BYTES: u64 = 500 * 1024 * 1024;

/// Resource ids that are not per-flavor or per-model.
pub const OPENVINO_RUNTIME_ID: &str = "openvino-runtime";
pub const CUDA_LIBS_ID: &str = "nvidia-cuda-libs";
/// Install directory of `nvidia-cuda-libs` under the download root.
pub(crate) const CUDA_LIBS_DEST: &str = "onnxruntime/cuda-libs";
/// Model resource ids are `model:<name>` (catalog spelling, matched case-insensitively).
pub(crate) const MODEL_ID_PREFIX: &str = "model:";
/// Id prefix of benchmark image sets: `bench:coco-cctv`.
pub(crate) const BENCH_ID_PREFIX: &str = "bench:";
/// Id prefix of tools: `tool:uv`.
pub(crate) const TOOL_ID_PREFIX: &str = "tool:";
/// The uv tool resource (model export toolchain).
pub const UV_ID: &str = "tool:uv";
/// Install directory of `tool:uv` under the download root.
pub const UV_DEST: &str = "tools/uv";
/// Pinned uv release (2026-11-17).
pub const UV_VERSION: &str = "0.13.13";
/// `(os, arch)` as in `std::env::consts::{OS, ARCH}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct Platform {
    pub os: &'static str,
    pub arch: &'static str,
}

impl Platform {
    pub const WINDOWS_X64: Platform = Platform::new("windows", "x86_64");
    pub const LINUX_X64: Platform = Platform::new("linux", "x86_64");
    pub const LINUX_ARM64: Platform = Platform::new("linux", "aarch64");
    pub const MACOS_ARM64: Platform = Platform::new("macos", "aarch64");

    pub const fn new(os: &'static str, arch: &'static str) -> Self {
        Self { os, arch }
    }

    /// The platform this binary was built for.
    pub fn current() -> Self {
        Self::new(std::env::consts::OS, std::env::consts::ARCH)
    }

    pub fn matches(&self, os: &str, arch: &str) -> bool {
        self.os == os && self.arch == arch
    }
}

impl std::fmt::Display for Platform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}-{}", self.os, self.arch)
    }
}

/// Platforms release binaries are built for. Each has an OpenVINO runtime and at least the CPU
/// flavor of ONNX Runtime in the catalog (checked by a test).
pub const SHIPPED_PLATFORMS: &[Platform] = &[
    Platform::WINDOWS_X64,
    Platform::LINUX_X64,
    Platform::LINUX_ARM64,
    Platform::MACOS_ARM64,
];

/// Installed ONNX Runtime flavor (one per process; written to `flavor.txt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Flavor {
    Cpu,
    Cuda,
    DirectMl,
    CoreMl,
}

impl Flavor {
    pub const ALL: [Flavor; 4] = [Flavor::Cpu, Flavor::Cuda, Flavor::DirectMl, Flavor::CoreMl];

    pub const fn as_str(self) -> &'static str {
        match self {
            Flavor::Cpu => "cpu",
            Flavor::Cuda => "cuda",
            Flavor::DirectMl => "directml",
            Flavor::CoreMl => "coreml",
        }
    }

    /// Parse a flavor name (`flavor.txt`, `--flavor`). `gpu` (the GPU package's name) means
    /// `cuda`.
    pub fn parse(s: &str) -> Option<Flavor> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "cpu" => Flavor::Cpu,
            "cuda" | "gpu" => Flavor::Cuda,
            "directml" => Flavor::DirectMl,
            "coreml" => Flavor::CoreMl,
            _ => return None,
        })
    }

    /// Resource id: `onnxruntime-<flavor>`.
    pub const fn resource_id(self) -> &'static str {
        match self {
            Flavor::Cpu => "onnxruntime-cpu",
            Flavor::Cuda => "onnxruntime-cuda",
            Flavor::DirectMl => "onnxruntime-directml",
            Flavor::CoreMl => "onnxruntime-coreml",
        }
    }

    /// Install directory under the download root: `onnxruntime/<flavor>`.
    pub const fn dest(self) -> &'static str {
        match self {
            Flavor::Cpu => "onnxruntime/cpu",
            Flavor::Cuda => "onnxruntime/cuda",
            Flavor::DirectMl => "onnxruntime/directml",
            Flavor::CoreMl => "onnxruntime/coreml",
        }
    }

    /// Execution providers the flavor's package contains (CPU is in every flavor).
    pub const fn targets(self) -> &'static [Target] {
        match self {
            Flavor::Cpu => &[Target::Cpu],
            Flavor::Cuda => &[Target::Cuda, Target::TensorRt, Target::Cpu],
            Flavor::DirectMl => &[Target::DirectMl, Target::Cpu],
            Flavor::CoreMl => &[Target::CoreMl, Target::Cpu],
        }
    }

    /// The flavor whose package has `target`'s execution provider; None for CPU (every flavor
    /// has it) and for non-ORT targets.
    pub fn providing(target: Target) -> Option<Flavor> {
        match target {
            Target::Cuda | Target::TensorRt => Some(Flavor::Cuda),
            Target::DirectMl => Some(Flavor::DirectMl),
            Target::CoreMl => Some(Flavor::CoreMl),
            _ => None,
        }
    }
}

impl std::fmt::Display for Flavor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What a resource is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "kebab-case", tag = "type", content = "flavor")]
pub enum ResourceKind {
    OpenVinoRuntime,
    OnnxRuntime(Flavor),
    /// NVIDIA CUDA/cuDNN shared libraries for the CUDA execution provider.
    CudaLibs,
    Model,
    /// A benchmark image set (plain image files, `bench/<set>/`), from `assets/bench/<set>.json`.
    BenchImages,
    /// A model exported on this machine: the parts are the verified weights (`.pt`, or
    /// `model.safetensors` + `config.json`, downloaded into the export toolchain's weights
    /// directory); the model files are produced by [`super::export`].
    ExportModel,
    /// A helper of the model export (`tool:uv`, `tool:deimv2-src`, `tool:vc-runtime`), extracted
    /// from an archive.
    Tool,
}

impl ResourceKind {
    /// A library the service loads: once per generation, some once per process.
    pub fn is_runtime(self) -> bool {
        matches!(
            self,
            Self::OpenVinoRuntime | Self::OnnxRuntime(_) | Self::CudaLibs
        )
    }

    /// Plain verified files placed as is (models, benchmark images, export weights), not an
    /// extracted archive.
    pub fn is_plain_files(self) -> bool {
        matches!(
            self,
            ResourceKind::Model | ResourceKind::BenchImages | ResourceKind::ExportModel
        )
    }

    /// Model files: downloaded ([`ResourceKind::Model`]) or exported locally
    /// ([`ResourceKind::ExportModel`]).
    pub fn is_model(self) -> bool {
        matches!(self, ResourceKind::Model | ResourceKind::ExportModel)
    }
}

/// Container format of a downloaded part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ArchiveKind {
    /// `.zip`, `.nupkg` and `.whl` files.
    Zip,
    /// `.tgz` / `.tar.gz`.
    TarGz,
}

/// Which entries of a part are kept, and where they go (whitelists live in the extractors).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Layout {
    /// OpenVINO toolkit archive: `<top>/runtime/...` libraries, layout preserved.
    OpenVino,
    /// ONNX Runtime GitHub release archive: `<top>/lib/<libs>`, copied flat.
    OrtRelease,
    /// ONNX Runtime NuGet package (`Microsoft.ML.OnnxRuntime`, `.DirectML`): the libraries of
    /// the target's `runtimes/<rid>/native/` (`win-x64`, `linux-x64`, `linux-arm64`,
    /// `osx-arm64`), copied flat.
    NugetOrt,
    /// `Microsoft.AI.DirectML` NuGet package: `bin/x64-win/DirectML.dll`.
    NugetDirectMl,
    /// NVIDIA PyPI wheel: `nvidia/<component>/{bin,lib}/<libs>`, copied flat.
    NvidiaWheel,
    /// uv release archive: only `<top>/uv` (`uv.exe` on Windows), copied flat.
    Uv,
    /// Python source archive (DEIMv2): `<top>/engine/**/*.py` and the license, paths kept.
    SourceTree,
    /// The `msvc-runtime` wheel: only the pinned Visual C++ runtime DLLs
    /// (`catalog::VC_RUNTIME_DLLS`), copied flat, each SHA-256 checked.
    VcRuntime,
    /// A plain file saved as [`Part::file_name`].
    File,
}

/// One file to download.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct Part {
    /// HTTPS URL, pinned to a version (and, for Hugging Face, a commit).
    pub url: &'static str,
    /// Lowercase hex SHA-256 of the whole file.
    pub sha256: &'static str,
    /// Exact size in bytes.
    pub size: u64,
    /// File name to download to (the final name for [`Layout::File`] parts).
    pub file_name: &'static str,
    /// None for plain files.
    pub archive: Option<ArchiveKind>,
    pub layout: Layout,
}

/// What a resource makes possible.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provides {
    /// Device options of a runtime (`openvino:gpu`, `ort:cuda`, ...).
    Runtime {
        runtime: Runtime,
        targets: &'static [Target],
    },
    /// Libraries that make `ort:cuda` usable (with the `cuda` flavor).
    CudaLibs,
    /// A model servable under `name`.
    Model {
        name: &'static str,
        family: ModelFamilyKind,
    },
    /// Benchmark images of dataset `set`.
    BenchImages { set: &'static str },
    /// A helper program (`tool:<name>`).
    Tool { name: &'static str },
}

impl Provides {
    /// Human-readable list: `["openvino:gpu", "openvino:cpu"]`, `["model:IPcam-general"]`.
    pub fn labels(&self) -> Vec<String> {
        match self {
            Provides::Runtime { runtime, targets } => targets
                .iter()
                .map(|t| format!("{}:{}", runtime.as_str(), t.as_str()))
                .collect(),
            Provides::CudaLibs => vec!["ort:cuda".to_string(), "ort:tensorrt".to_string()],
            Provides::Model { name, .. } => vec![format!("{MODEL_ID_PREFIX}{name}")],
            Provides::BenchImages { set } => vec![format!("{BENCH_ID_PREFIX}{set}")],
            Provides::Tool { name } => vec![format!("{TOOL_ID_PREFIX}{name}")],
        }
    }

    /// Whether this resource provides `runtime:target`.
    pub fn provides_target(&self, runtime: Runtime, target: Target) -> bool {
        matches!(self, Provides::Runtime { runtime: r, targets } if *r == runtime && targets.contains(&target))
    }
}

impl Serialize for Provides {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(self.labels())
    }
}

/// One downloadable resource (possibly several files).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Resource {
    /// `openvino-runtime`, `onnxruntime-cuda`, `nvidia-cuda-libs`, `model:IPcam-general`. Unique
    /// per platform (models are platform-independent).
    pub id: &'static str,
    pub kind: ResourceKind,
    pub version: &'static str,
    /// None = any platform (models).
    pub platform: Option<Platform>,
    pub parts: &'static [Part],
    /// Install directory relative to the download root (`download_dir`, default the exe dir):
    /// `openvino`, `onnxruntime/<flavor>`, `onnxruntime/cuda-libs`. Models use `models`, but the
    /// resolver places them where the config's model path points.
    pub dest: &'static str,
    pub provides: Provides,
    /// Human-readable name for logs and the UI.
    pub title: &'static str,
    /// One-line description (`list-models`, `list-resources`).
    pub description: &'static str,
    /// License of the downloaded content (shown before opt-in downloads).
    pub license: &'static str,
}

impl Resource {
    /// Total download size in bytes.
    pub fn size(&self) -> u64 {
        self.parts.iter().map(|p| p.size).sum()
    }

    /// Larger than [`LARGE_DOWNLOAD_BYTES`]: needs `allow_large_downloads`.
    pub fn is_large(&self) -> bool {
        is_large(self.size())
    }

    /// Available on `(os, arch)` (always true for platform-independent resources).
    pub fn available_on(&self, os: &str, arch: &str) -> bool {
        self.platform.is_none_or(|p| p.matches(os, arch))
    }

    /// The ONNX Runtime flavor of an `onnxruntime-*` resource.
    pub fn flavor(&self) -> Option<Flavor> {
        match self.kind {
            ResourceKind::OnnxRuntime(f) => Some(f),
            _ => None,
        }
    }

    /// Model name of a model resource.
    pub fn model_name(&self) -> Option<&'static str> {
        match self.provides {
            Provides::Model { name, .. } => Some(name),
            _ => None,
        }
    }

    /// "ONNX Runtime CUDA 1.24.4 (281 MB)".
    pub fn describe(&self) -> String {
        format!(
            "{} {} ({})",
            self.title,
            self.version,
            format_size(self.size())
        )
    }
}

/// Larger than [`LARGE_DOWNLOAD_BYTES`].
pub fn is_large(bytes: u64) -> bool {
    bytes > LARGE_DOWNLOAD_BYTES
}

/// "83 MB", "1.7 GB": [`crate::text::bytes`], the one byte rule (SI units, as download sizes are
/// usually shown and the pages write them).
pub(crate) fn format_size(bytes: u64) -> String {
    crate::text::bytes(bytes)
}

// ---------------------------------------------------------------------------------------------
// Lookups
// ---------------------------------------------------------------------------------------------

/// Every resource of every platform.
pub fn all() -> impl Iterator<Item = &'static Resource> {
    OPENVINO
        .iter()
        .chain(ONNXRUNTIME)
        .chain(CUDA_LIBS)
        .chain(MODELS)
        .chain(EXPORT_MODELS)
        .chain(TOOLS)
        .chain(DEIMV2_SOURCE)
        .chain(VC_RUNTIME)
        .chain(bench_sets())
}

/// A `bench-images` resource for a benchmark set manifest: one plain-file part per image
/// (URL, SHA-256, size and file name from the manifest; images without them are skipped),
/// installed into `bench/<id>/`. Built once per manifest and kept for the process (`'static`
/// like the rest of the catalog).
pub(crate) fn bench_resource(m: &crate::benchmark::images::Manifest) -> Resource {
    fn leak(s: String) -> &'static str {
        Box::leak(s.into_boxed_str())
    }
    let parts: Vec<Part> = m
        .images
        .iter()
        .filter(|i| crate::benchmark::images::safe_file_name(&i.file))
        .filter_map(|i| {
            Some(Part {
                url: leak(i.url.clone()?),
                sha256: leak(i.sha256.clone()?.to_ascii_lowercase()),
                size: i.size?,
                file_name: leak(i.file.clone()),
                archive: None,
                layout: Layout::File,
            })
        })
        .collect();
    let id = leak(format!("{BENCH_ID_PREFIX}{}", m.id));
    let set = leak(m.id.clone());
    Resource {
        id,
        kind: ResourceKind::BenchImages,
        version: leak(if m.revision.is_empty() {
            "1".to_string()
        } else {
            m.revision.clone()
        }),
        platform: None,
        parts: Box::leak(parts.into_boxed_slice()),
        dest: leak(format!("{}/{}", crate::benchmark::images::BENCH_DIR, m.id)),
        provides: Provides::BenchImages { set },
        title: leak(if m.title.is_empty() {
            format!("Benchmark images {}", m.id)
        } else {
            m.title.clone()
        }),
        description: leak(if m.description.is_empty() {
            format!("{} benchmark images", m.images.len())
        } else {
            m.description.clone()
        }),
        license: leak(m.license.clone()),
    }
}

/// The benchmark image sets embedded in this build (`assets/bench/*.json`). A set that reuses
/// another set's images (`images_from`, e.g. `exdark-ir`) has no resource of its own: it is
/// installed by that set's resource (see [`bench_set`]).
pub(crate) fn bench_sets() -> &'static [Resource] {
    static SETS: std::sync::OnceLock<Vec<Resource>> = std::sync::OnceLock::new();
    SETS.get_or_init(|| {
        crate::benchmark::images::builtin_manifests()
            .iter()
            .filter(|m| m.images_from.is_none())
            .map(bench_resource)
            .collect()
    })
}

/// The `bench:<set>` resource; for a set with `images_from`, the resource of that set.
pub(crate) fn bench_set(set: &str) -> Option<&'static Resource> {
    let set =
        crate::benchmark::images::builtin_manifest(set).map_or(set.trim(), |m| m.images_set_id());
    bench_sets().iter().find(
        |r| matches!(r.provides, Provides::BenchImages { set: s } if s.eq_ignore_ascii_case(set)),
    )
}

/// `bench:<set>` of a set that borrows another set's images (`images_from`): the resource that
/// installs them. None for every other id.
pub(crate) fn bench_alias(id: &str) -> Option<&'static Resource> {
    let set = strip_prefix_ci(id.trim(), BENCH_ID_PREFIX)?;
    crate::benchmark::images::builtin_manifest(set)
        .filter(|m| m.images_from.is_some())
        .and_then(|m| bench_set(&m.id))
}

/// Resources usable on `(os, arch)` (`fetch --all-for-platform`).
pub(crate) fn for_platform<'a>(
    os: &'a str,
    arch: &'a str,
) -> impl Iterator<Item = &'static Resource> + 'a {
    all().filter(move |r| r.available_on(os, arch))
}

/// Resource `id` for `(os, arch)`; model ids match case-insensitively.
pub fn find(id: &str, os: &str, arch: &str) -> Option<&'static Resource> {
    let id = id.trim();
    if let Some(name) = strip_prefix_ci(id, MODEL_ID_PREFIX) {
        return model(name).or_else(|| export_model(name));
    }
    for_platform(os, arch)
        .find(|r| r.id.eq_ignore_ascii_case(id))
        .or_else(|| bench_alias(id))
}

/// `s` without `prefix`, compared ASCII case-insensitively.
pub(crate) fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    // `get` (not slicing) so a multibyte character straddling the prefix length is a plain
    // mismatch rather than a panic (user-supplied ids reach this).
    let head = s.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix)
        .then(|| &s[prefix.len()..])
}

/// `openvino-runtime` for `(os, arch)`.
pub fn openvino_runtime(os: &str, arch: &str) -> Option<&'static Resource> {
    OPENVINO.iter().find(|r| r.available_on(os, arch))
}

/// `onnxruntime-<flavor>` for `(os, arch)`.
pub fn onnxruntime(os: &str, arch: &str, flavor: Flavor) -> Option<&'static Resource> {
    ONNXRUNTIME
        .iter()
        .find(|r| r.available_on(os, arch) && r.flavor() == Some(flavor))
}

/// ONNX Runtime flavors downloadable for `(os, arch)`.
pub fn ort_flavors(os: &str, arch: &str) -> Vec<Flavor> {
    Flavor::ALL
        .into_iter()
        .filter(|f| onnxruntime(os, arch, *f).is_some())
        .collect()
}

/// `nvidia-cuda-libs` for `(os, arch)`.
pub fn cuda_libs_for(os: &str, arch: &str) -> Option<&'static Resource> {
    CUDA_LIBS.iter().find(|r| r.available_on(os, arch))
}

/// Model resource by name (case-insensitive; a trailing `.onnx` is accepted), like
/// `download::find`.
pub fn model(name: &str) -> Option<&'static Resource> {
    let n = name.trim();
    let n = n
        .len()
        .checked_sub(5)
        .filter(|&i| n.is_char_boundary(i) && n[i..].eq_ignore_ascii_case(".onnx"))
        .map_or(n, |i| &n[..i]);
    MODELS
        .iter()
        .find(|r| r.model_name().is_some_and(|m| m.eq_ignore_ascii_case(n)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The by-hand export instructions (docs/guides/models.md "Exporting models", the release archive's
    /// `scripts/requirements-export.txt`) name the OpenVINO the service loads, and no other.
    #[test]
    fn by_hand_export_instructions_pin_the_service_openvino() {
        let want = format!("openvino=={OPENVINO_VERSION}");
        for rel in ["docs/guides/models.md", "scripts/requirements-export.txt"] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let pins: Vec<&str> = text
                .match_indices("openvino==")
                .map(|(at, _)| {
                    let rest = text.get(at..).unwrap_or_default();
                    let end = rest
                        .find(|c: char| c.is_whitespace() || c == '`' || c == '"')
                        .unwrap_or(rest.len());
                    rest.get(..end).unwrap_or_default()
                })
                .collect();
            assert!(!pins.is_empty(), "{rel} names no openvino== pin");
            assert!(
                pins.iter().all(|p| *p == want),
                "{rel}: {pins:?}, want {want}"
            );
        }
    }

    #[test]
    fn strip_prefix_ci_is_char_boundary_safe() {
        assert_eq!(strip_prefix_ci("MODEL:x", "model:"), Some("x"));
        assert_eq!(strip_prefix_ci("abcdeé", "abcdef"), None);
        assert_eq!(strip_prefix_ci("abcdé", "abcdef"), None);
        assert_eq!(strip_prefix_ci("é", "ab"), None);
        assert_eq!(strip_prefix_ci("ab", "abc"), None);
    }

    #[test]
    fn ort_cuda_compute_capabilities() {
        let archs = |os: &str, v: &str| ort_cuda_archs(os, CudaLane::Cuda12, v).unwrap();
        assert!(ort_cuda_archs("macos", CudaLane::Cuda12, "1.31.0").is_none());
        assert!(ort_cuda_archs("windows", CudaLane::Cuda12, "1.30.0").is_none());
        assert_eq!(
            ort_cuda_catalog_archs("windows"),
            Some(archs("windows", ONNXRUNTIME_CUDA_VERSION))
        );
        let runs = |a: &CudaArchs, v: &[(u32, u32)]| -> Vec<bool> {
            v.iter().map(|&(m, n)| a.runs_on(cc(m, n))).collect()
        };
        let probe = [
            (5, 2),
            (6, 0),
            (6, 1),
            (7, 0),
            (7, 2),
            (7, 5),
            (8, 0),
            (8, 6),
            (8, 7),
            (8, 9),
            (9, 0),
            (10, 0),
            (12, 0),
        ];
        // 1.24.4: Windows from Turing with PTX for Hopper and up; Linux from Pascal.
        let win_old = archs("windows", "1.24.4");
        assert_eq!(win_old.min(), Some(cc(7, 5)));
        assert_eq!(
            runs(win_old, &probe),
            [
                false, false, false, false, false, true, false, true, true, true, true, true, true
            ]
        );
        assert_eq!(win_old.describe(), "7.5, 8.6, 8.9 (PTX 9.0)");
        let linux_old = archs("linux", "1.24.4");
        assert_eq!(linux_old.min(), Some(cc(6, 0)));
        assert_eq!(
            runs(linux_old, &probe),
            [
                false, true, true, true, true, true, true, true, true, true, true, true, true
            ]
        );
        // 1.31.0: Pascal is back on Windows; no PTX anywhere, so the gaps are real.
        let win = archs("windows", "1.31.0");
        assert_eq!(win.min(), Some(cc(6, 1)));
        assert_eq!(
            runs(win, &probe),
            [
                false, false, true, false, false, true, false, true, true, true, false, false, true
            ]
        );
        assert_eq!(win.describe(), "6.1, 7.5, 8.6, 8.9, 12.0");
        let linux = archs("linux", "1.31.0");
        assert_eq!(linux.min(), Some(cc(6, 0)));
        assert_eq!(
            runs(linux, &probe),
            [
                false, true, true, true, true, true, true, true, true, true, true, false, true
            ]
        );
        // 1.31.1: the same GPU code as 1.31.0 on both OSes.
        assert_eq!(archs("windows", "1.31.1"), win);
        assert_eq!(archs("linux", "1.31.1"), linux);
        // 1.32.0: the same lists again (fewer, larger fatbinaries; sm_61 / sm_60 kept).
        assert_eq!(archs("windows", "1.32.0"), win);
        assert_eq!(archs("linux", "1.32.0"), linux);
        assert!(TENSORRT_MIN_CC > cc(6, 1) && TENSORRT_MIN_CC <= cc(7, 5));
    }

    /// cuDNN 9.11 removed the Maxwell/Pascal/Volta kernels: while the catalog's CUDA 12 build
    /// targets GPUs below Turing, the cuDNN pin must stay below 9.11 (and be the one shipped).
    #[test]
    fn cudnn_pin_keeps_pascal_while_the_cuda12_lane_has_pascal_kernels() {
        let parse = |v: &str| -> (u32, u32) {
            let mut it = v.split('.').map(|n| n.parse::<u32>().unwrap());
            (it.next().unwrap(), it.next().unwrap())
        };
        assert!(CUDA_LIBS_VERSION.ends_with(&format!("+cudnn-{CUDNN_VERSION}")));
        for r in CUDA_LIBS {
            let cudnn: Vec<&Part> = r
                .parts
                .iter()
                .filter(|p| p.file_name.starts_with("nvidia_cudnn_cu12-"))
                .collect();
            assert_eq!(cudnn.len(), 1, "{}", r.id);
            assert!(
                cudnn[0]
                    .file_name
                    .starts_with(&format!("nvidia_cudnn_cu12-{CUDNN_VERSION}-")),
                "{}",
                cudnn[0].file_name
            );
        }
        let pre_turing = ORT_CUDA_BUILDS.iter().any(|b| {
            b.lane == CudaLane::Cuda12
                && b.version == ONNXRUNTIME_CUDA_VERSION
                && b.archs.sass.iter().any(|a| *a < cc(7, 5))
        });
        assert!(pre_turing, "the CUDA 12 lane is expected to cover Pascal");
        assert!(
            parse(CUDNN_VERSION) < (9, 11),
            "cuDNN {CUDNN_VERSION} has no Pascal kernels"
        );
    }

    #[test]
    fn wheel_names_and_model_lookup() {
        assert_eq!(
            CUDA_LIBS[0].parts[0].file_name,
            "nvidia_cuda_runtime_cu12-12.8.90-py3-none-win_amd64.whl"
        );
        assert_eq!(
            model("ipcam-general.ONNX").unwrap().id,
            "model:IPcam-general"
        );
        assert_eq!(model("RT-DETRV2-S").unwrap().id, "model:rt-detrv2-s");
        let rf = model("rfdetr-base.onnx").unwrap();
        assert_eq!(rf.parts.len(), 1);
        assert_eq!(rf.parts[0].file_name, "rfdetr-base.onnx");
        assert_eq!(
            rf.parts[0].url,
            "https://huggingface.co/onnx-community/rfdetr_base-ONNX/resolve/\
             7b18fa82ba7b1d6bc9446518cf2cc1d991097a3f/onnx/model.onnx"
        );
        assert_eq!(rf.version, "7b18fa82ba7b1d6bc9446518cf2cc1d991097a3f");
        assert!(model("yolo26s").is_none());
        assert_eq!(
            find("MODEL:ipcam-dark", "linux", "x86_64").unwrap().id,
            "model:IPcam-dark"
        );
        let cuda = find("onnxruntime-cuda", "windows", "x86_64").unwrap();
        assert_eq!(
            cuda.parts[0].file_name,
            "microsoft.ml.onnxruntime.gpu.windows.1.32.0.nupkg"
        );
        assert!(cuda.parts[0].url.starts_with(ORT_CUDA12_FEED));
        assert!(find("onnxruntime-cuda", "macos", "aarch64").is_none());
    }

    #[test]
    fn detr_models() {
        let detr: Vec<_> = MODELS
            .iter()
            .filter_map(|r| match r.provides {
                Provides::Model { name, family }
                    if matches!(family, ModelFamilyKind::Detr | ModelFamilyKind::RfDetr) =>
                {
                    Some((r, name, family))
                }
                _ => None,
            })
            .collect();
        assert_eq!(detr.len(), 8);
        for (r, name, family) in detr {
            assert_eq!(r.license, "Apache-2.0");
            assert_eq!(r.parts.len(), 1, "{name}: no class file part");
            let p = &r.parts[0];
            assert_eq!(p.file_name, format!("{name}.onnx"));
            assert!(p.url.starts_with("https://huggingface.co/onnx-community/"));
            assert!(
                p.url
                    .ends_with(&format!("/resolve/{}/onnx/model.onnx", r.version))
            );
            assert_eq!(r.version.len(), 40);
            assert_eq!(p.sha256.len(), 64);
            assert!(p.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            let want = if name.starts_with("rfdetr") {
                ModelFamilyKind::RfDetr
            } else {
                ModelFamilyKind::Detr
            };
            assert_eq!(family, want, "{name}");
            assert!(model_input_size(name).is_some(), "{name} has no input size");
        }
        assert_eq!(model_input_size("RFDETR-NANO.onnx"), Some(384));
        assert_eq!(model_input_size("dfine-s"), Some(640));
        assert_eq!(model_input_size("IPcam-general.onnx"), None);
        assert_eq!(model_input_size("unknown"), None);
        // Every size entry names a catalog model (downloaded or exported).
        for (n, _) in MODEL_INPUT_SIZES {
            assert!(model(n).or_else(|| export_model(n)).is_some(), "{n}");
        }
        // RF-DETR L is exported now (704 px); the old onnx-community v1 download is gone.
        assert!(model("rfdetr-large").is_none());
        assert_eq!(model_input_size("rfdetr-large.onnx"), Some(704));
        assert_eq!(model_input_size("DEIMV2-ATTO"), Some(320));
        assert_eq!(model_input_size("deimv2-femto.onnx"), Some(416));
        assert_eq!(model_input_size("deimv2-n"), None);
    }

    #[test]
    fn export_models() {
        use std::collections::HashSet;
        let mut names = HashSet::new();
        for r in EXPORT_MODELS {
            let name = r.model_name().unwrap();
            assert!(names.insert(name), "duplicate {name}");
            assert_eq!(r.id, format!("model:{name}"));
            assert_eq!(r.kind, ResourceKind::ExportModel);
            assert!(r.platform.is_none());
            let recipe = export_recipe(r).unwrap_or_else(|| panic!("{name} has no recipe"));
            let Provides::Model { family, .. } = r.provides else {
                panic!("{name}")
            };
            for p in r.parts {
                assert_eq!(p.sha256.len(), 64, "{name}");
                assert!(p.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
                assert!(p.url.starts_with("https://"), "{name}");
                assert!(p.url.ends_with(p.file_name), "{name}");
                assert_eq!(p.layout, Layout::File);
                assert!(p.size > 0);
            }
            assert!(!r.is_large(), "{name}");
            let mdv6 = name.starts_with("mdv6-");
            let exdark = name.starts_with("exdark-");
            assert_eq!(
                export_class_count(r),
                if mdv6 {
                    3
                } else if exdark {
                    12
                } else {
                    80
                },
                "{name}"
            );
            if mdv6 {
                assert_eq!(export_class_names(r), Some(&MDV6_CLASSES[..]));
                let url = r.parts[0].url;
                assert!(url.starts_with("https://zenodo.org/records/"), "{url}");
                assert!(url.contains("/15398270/files/MDV6-"), "{url}");
                assert_eq!(export_input_size(r), 640);
            }
            match recipe {
                ExportRecipe::Ultralytics => {
                    assert_eq!(r.parts.len(), 1);
                    assert_eq!(r.license, ULTRALYTICS_LICENSE);
                    // End-to-end heads (v10, 26) vs raw heads with NMS.
                    let e2e = ["yolov10", "yolo26", "mdv6-yolov10"]
                        .iter()
                        .any(|p| name.starts_with(p));
                    let want = if e2e {
                        ModelFamilyKind::Yolo26
                    } else {
                        ModelFamilyKind::Yolo8
                    };
                    assert_eq!(family, want, "{name}");
                    if mdv6 {
                        assert_eq!(r.version, MDV6_ULTRALYTICS_VERSION);
                        assert!(r.parts[0].file_name.ends_with(".pt"));
                    } else {
                        assert_eq!(r.parts[0].file_name, format!("{name}.pt"));
                        assert_eq!(r.version, ULTRALYTICS_EXPORT_VERSION);
                        assert!(r.parts[0].url.contains(ULTRALYTICS_ASSETS_RELEASE));
                        assert_eq!(export_input_size(r), 640);
                    }
                }
                ExportRecipe::RtDetrV2 => {
                    assert!(mdv6, "{name}");
                    assert_eq!(family, ModelFamilyKind::RtDetr);
                    assert_eq!(r.version, MDV6_RTDETR_VERSION);
                    assert!(r.version.contains(&DEIMV2_COMMIT[..7]));
                    assert_eq!(r.parts.len(), 1);
                    assert!(r.parts[0].file_name.ends_with(".pth"));
                    assert_eq!(r.license, "Apache-2.0");
                    assert_eq!(export_extras(r), [deimv2_source().unwrap()]);
                    assert!(recipe.takes_file() && recipe.needs_deimv2_source());
                }
                ExportRecipe::RfDetr if exdark => {
                    assert_eq!(family, ModelFamilyKind::RfDetr);
                    assert!(r.version.contains(TRANSFORMERS_VERSION));
                    assert_eq!(export_class_names(r), Some(&EXDARK_CLASSES[..]));
                    let files: Vec<_> = r.parts.iter().map(|p| p.file_name).collect();
                    assert_eq!(files, ["checkpoint_best_total.pth", "config.json"]);
                    for p in r.parts {
                        assert!(p.url.contains("huggingface.co/dronefreak/exdark-rfdetr-"));
                        // Pinned to a commit, not a branch.
                        assert!(!p.url.contains("/resolve/main/"), "{}", p.url);
                        assert!(r.version.ends_with(p.url.split('/').nth(6).unwrap()));
                    }
                    assert!(r.license.starts_with("Non-commercial"), "{name}");
                    let want = if name.ends_with("nano") { 384 } else { 512 };
                    assert_eq!(export_input_size(r), want);
                    // Every ExDark class has a COCO spelling.
                    let coco = crate::model::classes::coco80();
                    for c in EXDARK_CLASSES {
                        let c = crate::benchmark::metrics::canonical_label(c);
                        assert!(
                            coco.iter()
                                .any(|n| crate::benchmark::metrics::canonical_label(n) == c),
                            "{c}"
                        );
                    }
                }
                ExportRecipe::RfDetr => {
                    assert_eq!(family, ModelFamilyKind::RfDetr);
                    assert!(r.version.contains(RFDETR_LARGE_REVISION));
                    assert!(r.version.contains(TRANSFORMERS_VERSION));
                    assert_eq!(export_input_size(r), 704);
                }
                ExportRecipe::DeimV2 => {
                    assert_eq!(family, ModelFamilyKind::RtDetr);
                    assert!(
                        r.parts
                            .iter()
                            .any(|p| p.url.contains("huggingface.co/Intellindust/DEIMv2_"))
                    );
                    assert_eq!(export_extras(r), [deimv2_source().unwrap()]);
                }
            }
            let files: Vec<_> = r.parts.iter().map(|p| p.file_name).collect();
            if !recipe.takes_file() && !exdark {
                assert_eq!(files, ["model.safetensors", "config.json"], "{name}");
                if recipe == ExportRecipe::DeimV2 {
                    assert!(r.license.starts_with("Non-commercial"), "{name}");
                } else {
                    assert!(r.license.starts_with("Apache-2.0"), "{name}");
                }
            }
        }
        // Every size the request asked for.
        for n in [
            "yolov8n",
            "yolov8s",
            "yolov8m",
            "yolov8l",
            "yolov8x",
            "yolov9t",
            "yolov9s",
            "yolov9m",
            "yolov9c",
            "yolov9e",
            "yolov10n",
            "yolov10s",
            "yolov10m",
            "yolov10b",
            "yolov10l",
            "yolov10x",
            "yolo11n",
            "yolo11s",
            "yolo11m",
            "yolo11l",
            "yolo11x",
            "yolo12n",
            "yolo12s",
            "yolo12m",
            "yolo12l",
            "yolo12x",
            "yolo26n",
            "yolo26s",
            "yolo26m",
            "yolo26l",
            "yolo26x",
            "rfdetr-large",
            "deimv2-atto",
            "deimv2-femto",
            "deimv2-pico",
            "deimv2-n",
            "deimv2-s",
            "deimv2-m",
            "deimv2-l",
            "deimv2-x",
            "mdv6-rtdetr-c",
            "mdv6-yolov9-c",
            "mdv6-yolov10-c",
            "exdark-rfdetr-small",
            "exdark-rfdetr-nano",
        ] {
            assert!(names.contains(n), "{n}");
        }
        assert_eq!(names.len(), 45);
        assert_eq!(export_model("YOLOV8N.onnx").unwrap().id, "model:yolov8n");
        assert_eq!(
            find("model:deimv2-s", "linux", "x86_64").unwrap().id,
            "model:deimv2-s"
        );
        assert_eq!(
            find("model:rfdetr-large", "linux", "x86_64").unwrap().kind,
            ResourceKind::ExportModel
        );
        let src = find(DEIMV2_SRC_ID, "windows", "x86_64").unwrap();
        assert_eq!(src.parts[0].layout, Layout::SourceTree);
        assert!(src.parts[0].url.contains(DEIMV2_COMMIT));
        assert_eq!(src.version, DEIMV2_COMMIT);
        assert!(needs_f32("DEIMV2-L.onnx") && needs_f32("rfdetr-large"));
        assert!(!needs_f32("deimv2-s.onnx") && !needs_f32("rfdetr-base.onnx"));
        for m in F32_MODELS {
            assert!(export_model(m).is_some(), "{m}");
        }
        // Exports of the earlier exporters stay valid (their manifests are on users' disks).
        assert_eq!(
            ULTRALYTICS_EXPORT_VERSION,
            format!("ultralytics-{ULTRALYTICS_VERSION}+assets-v8.4.0")
        );
        for before in ["8.4.163", "8.4.184", "8.4.197"] {
            assert!(export_version_matches(
                ULTRALYTICS_EXPORT_VERSION,
                &format!("ultralytics-{before}+assets-v8.4.0")
            ));
            assert!(export_version_matches(
                MDV6_ULTRALYTICS_VERSION,
                &format!("ultralytics-{before}+zenodo-15398270")
            ));
        }
        let rf = export_model("rfdetr-large").unwrap();
        for before in ["5.17.0", "5.20.2", "5.22.1"] {
            assert!(export_version_matches(
                rf.version,
                &format!(
                    "transformers-{before}+rf-detr-large-f62f7dd5252b61097cbace33886045816dadbde9"
                )
            ));
        }
        // Other weights, another recipe, or the old onnx-community download: not a match.
        assert!(!export_version_matches(
            ULTRALYTICS_EXPORT_VERSION,
            "ultralytics-8.4.163+assets-v8.3.0"
        ));
        assert!(!export_version_matches(
            rf.version,
            "transformers-5.17.0+rf-detr-large-0000000"
        ));
        assert!(!export_version_matches(
            rf.version,
            "4988fbacee4aa815e43c2e0666377ab26bddf1e8"
        ));
        assert!(!export_version_matches(
            ULTRALYTICS_EXPORT_VERSION,
            "ultralytics-8.4.100+assets-v8.4.0"
        ));
        // Every entry names the current exporter and an older one.
        for (now, before) in EARLIER_EXPORTERS {
            assert_ne!(now, before);
            let pkg = now.split('-').next().unwrap();
            assert!(before.starts_with(pkg), "{now} {before}");
            let current = match pkg {
                "ultralytics" => ULTRALYTICS_VERSION,
                "transformers" => TRANSFORMERS_VERSION,
                _ => panic!("{now}"),
            };
            assert_eq!(*now, format!("{pkg}-{current}+"));
        }
    }

    #[test]
    fn sizes_and_large_flag() {
        assert_eq!(format_size(29465778), "29 MB");
        assert_eq!(format_size(1_800_000_000), "1.8 GB");
        assert_eq!(format_size(52), "52 B");
        assert_eq!(format_size(5_240_000), "5.2 MB", "the pages' rule");
        assert!(!is_large(LARGE_DOWNLOAD_BYTES));
        assert!(is_large(LARGE_DOWNLOAD_BYTES + 1));
        for r in CUDA_LIBS {
            assert!(r.is_large(), "{} {}", r.id, r.size());
        }
        for r in OPENVINO.iter().chain(ONNXRUNTIME).chain(MODELS) {
            assert!(!r.is_large(), "{} {:?}", r.id, r.platform);
        }
    }

    #[test]
    fn provides_labels() {
        let ov = openvino_runtime("windows", "x86_64").unwrap();
        assert_eq!(ov.provides.labels(), ["openvino:gpu", "openvino:cpu"]);
        assert!(ov.provides.provides_target(Runtime::OpenVino, Target::Gpu));
        let mac = openvino_runtime("macos", "aarch64").unwrap();
        assert!(!mac.provides.provides_target(Runtime::OpenVino, Target::Gpu));
        let json =
            serde_json::to_value(onnxruntime("macos", "aarch64", Flavor::CoreMl).unwrap()).unwrap();
        assert_eq!(
            json["provides"],
            serde_json::json!(["ort:coreml", "ort:cpu"])
        );
        assert_eq!(
            json["kind"],
            serde_json::json!({"type": "onnx-runtime", "flavor": "coreml"})
        );
        for f in Flavor::ALL {
            assert_eq!(Flavor::parse(f.as_str()), Some(f));
        }
        assert_eq!(Flavor::parse(" GPU "), Some(Flavor::Cuda));
    }
}
