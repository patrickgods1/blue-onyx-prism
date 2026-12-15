//! Runtime pins: the OpenVINO runtime archives ([`OPENVINO`]), the ONNX Runtime and DirectML
//! packages ([`ONNXRUNTIME`]) and NVIDIA's CUDA / cuDNN wheels ([`CUDA_LIBS`]).
//!
//! ONNX Runtime sources: the `cpu`, `coreml` and `directml` flavors are Microsoft's NuGet
//! packages on nuget.org (checked for 1.24.4 and DirectML 1.15.4: author-signed by Microsoft
//! Corporation, countersigned by the nuget.org repository, IDs marked verified there with
//! Microsoft among the owners; the Windows DLLs inside carry Authenticode signatures chaining to
//! Microsoft Root Certificate Authority 2011).
//!
//! The `cuda` flavor was the `gpu_cuda12` GitHub release archives; github.com/microsoft/onnxruntime
//! answered 404 from 2026-11-18 (it answers again by 2026-12-14; the pins stay here). nuget.org's
//! `Microsoft.ML.OnnxRuntime.Gpu.Windows` / `.Gpu.Linux` 1.31.x are the CUDA 13 build (they link `cublas64_13.dll` / `libcublas.so.13`; CUDA 13 has no
//! Pascal kernels and does not load with the CUDA 12 `nvidia-cuda-libs`), so the same package IDs
//! come from Microsoft's `onnxruntime-cuda-12` Azure DevOps feed ([`ORT_CUDA12_FEED`], in the
//! PublicPackages project whose feeds https://onnxruntime.ai/docs/install/ links). That feed's packages are author-signed by Microsoft
//! Corporation (signature, chain, RFC 3161 timestamp and signed content hash checked; their DLLs'
//! Authenticode chains to Microsoft Root Certificate Authority 2011) but carry no nuget.org
//! repository countersignature and no nuget.org owner record. Its 1.31.0 Windows DLLs are
//! byte-identical to the GitHub `onnxruntime-win-x64-gpu_cuda12-1.31.0.zip` ones, and the 1.31.1
//! and 1.32.0 providers link the CUDA 12 libraries and hold the GPU code [`ORT_CUDA_BUILDS`]
//! lists. The feed's 1.32.0 (checked as above: signature, timestamp, content hash, Authenticode
//! on every DLL) was built from the commit before the v1.32.0 tag, so its DLLs differ from the
//! GitHub `gpu_cuda12-1.32.0` archives (see the 1.32.0 rows of [`ORT_CUDA_BUILDS`]). The feed
//! answers a download with a 303 to a signed `*.vsblob.vsassets.io` URL (followed like any https
//! redirect; the signed URL is never logged or shown).
//! Pure data: every URL, SHA-256 and size is a reviewed pin; change them only in reviewed commits.

use super::*;

// ---------------------------------------------------------------------------------------------
// OpenVINO runtime
// ---------------------------------------------------------------------------------------------

macro_rules! ov_url {
    ($dir:literal, $file:literal) => {
        concat!(
            "https://storage.openvinotoolkit.org/repositories/openvino/packages/2026.5/",
            $dir,
            "/",
            $file
        )
    };
}

macro_rules! ov_part {
    ($dir:literal, $file:literal, $kind:expr, $sha:literal, $size:literal) => {
        Part {
            url: ov_url!($dir, $file),
            sha256: $sha,
            size: $size,
            file_name: $file,
            archive: Some($kind),
            layout: Layout::OpenVino,
        }
    };
}

const OV_GPU_CPU: &[Target] = &[Target::Gpu, Target::Cpu];
const OV_CPU: &[Target] = &[Target::Cpu];

const fn openvino(
    platform: Platform,
    part: &'static [Part],
    targets: &'static [Target],
) -> Resource {
    Resource {
        id: OPENVINO_RUNTIME_ID,
        kind: ResourceKind::OpenVinoRuntime,
        version: OPENVINO_VERSION,
        platform: Some(platform),
        parts: part,
        dest: "openvino",
        provides: Provides::Runtime {
            runtime: Runtime::OpenVino,
            targets,
        },
        title: "OpenVINO runtime",
        description: "Intel OpenVINO runtime libraries (openvino:* devices)",
        license: "Apache-2.0",
    }
}

/// `openvino-runtime` per platform. The Intel GPU plugin ships only for x86_64.
pub(crate) static OPENVINO: &[Resource] = &[
    openvino(
        Platform::WINDOWS_X64,
        &[ov_part!(
            "windows_vc_mt",
            "openvino_toolkit_windows_vc_mt_2026.5.0.23836.73088206582_x86_64.zip",
            ArchiveKind::Zip,
            "6d8d59f7b8d181002ead16d8d093fbc0f8b9b3549cd77be8639d2aadbff3dd0c",
            244408450
        )],
        OV_GPU_CPU,
    ),
    // The RHEL 8 build: it needs glibc 2.27 and GLIBCXX_3.4.22 at most, so it loads on every
    // distribution the deb/rpm support (Ubuntu 22.04+, Debian 12, RHEL 9+). The ubuntu24 build
    // needs glibc 2.38 and fails to load there (the service then exits at every start).
    // 2026.5's notes say builds based on RHEL 8 moved to RHEL 9; its `rhel8` archive still needs
    // only glibc 2.27 / GLIBCXX_3.4.22 (read from every library's symbol versions): check per bump.
    openvino(
        Platform::LINUX_X64,
        &[ov_part!(
            "linux",
            "openvino_toolkit_rhel8_2026.5.0.23836.73088206582_x86_64.tgz",
            ArchiveKind::TarGz,
            "617ccbbc222d5ff13c3c656e65371ca7e8be99c7179a28a611f6089904c455ff",
            84930792
        )],
        OV_GPU_CPU,
    ),
    openvino(
        Platform::LINUX_ARM64,
        &[ov_part!(
            "linux",
            "openvino_toolkit_ubuntu22_2026.5.0.23836.73088206582_arm64.tgz",
            ArchiveKind::TarGz,
            "794bb6f716259e682ce7fba6a004378396244a0b54583022dc3195c5c3e2e2bf",
            44457163
        )],
        OV_CPU,
    ),
    openvino(
        Platform::MACOS_ARM64,
        &[ov_part!(
            "macos",
            "openvino_toolkit_macos_12_6_2026.5.0.23836.73088206582_arm64.tgz",
            ArchiveKind::TarGz,
            "681511f1c960518144dc949c43943c96724115992b05902f827f7e6673fd274f",
            48308566
        )],
        OV_CPU,
    ),
];

// ---------------------------------------------------------------------------------------------
// ONNX Runtime
// ---------------------------------------------------------------------------------------------

/// A `.nupkg` from a NuGet v3 flat container (`PackageBaseAddress`): nuget.org by default, or
/// the base URL given first.
macro_rules! nuget {
    ($id:literal, $ver:literal, $layout:expr, $sha:literal, $size:literal) => {
        nuget!(
            "https://api.nuget.org/v3-flatcontainer/",
            $id,
            $ver,
            $layout,
            $sha,
            $size
        )
    };
    ($base:expr, $id:literal, $ver:literal, $layout:expr, $sha:literal, $size:literal) => {
        Part {
            url: concat!($base, $id, "/", $ver, "/", $id, ".", $ver, ".nupkg"),
            sha256: $sha,
            size: $size,
            file_name: concat!($id, ".", $ver, ".nupkg"),
            archive: Some(ArchiveKind::Zip),
            layout: $layout,
        }
    };
}

const fn ort(
    platform: Platform,
    flavor: Flavor,
    parts: &'static [Part],
    title: &'static str,
) -> Resource {
    Resource {
        id: flavor.resource_id(),
        kind: ResourceKind::OnnxRuntime(flavor),
        version: onnxruntime_version(flavor),
        platform: Some(platform),
        parts,
        dest: flavor.dest(),
        provides: Provides::Runtime {
            runtime: Runtime::Ort,
            targets: flavor.targets(),
        },
        title,
        description: "ONNX Runtime shared libraries (ort:* devices); one flavor is active per process",
        license: "MIT",
    }
}

/// `Microsoft.ML.OnnxRuntime` 1.24.4 (nuget.org): one package for every platform's CPU build
/// (`runtimes/<rid>/native/`, the macOS one with the CoreML provider:
/// `OrtSessionOptionsAppendExecutionProvider_CoreML` exported, CoreML.framework linked); an
/// install keeps only its own RID's libraries ([`Layout::NugetOrt`]). Larger than the
/// per-platform GitHub archives it replaces (74.4 MB Windows, 8.2 MB Linux x64, 7.2 MB Linux
/// arm64, 30.9 MB macOS): it also carries Android and iOS builds, which are never extracted.
/// Linux x64 / arm64 `libonnxruntime_providers_shared.so` are byte-identical to the PyPI
/// `onnxruntime` 1.24.4 wheels'.
const ORT_CPU_NUGET: Part = nuget!(
    "microsoft.ml.onnxruntime",
    "1.24.4",
    Layout::NugetOrt,
    "4b978d5065b85e7004b6c6f60ca494bd978fbe6836cbf0a0b52d82b61ab99638",
    125194303
);

/// `onnxruntime-<flavor>` per platform (the combinations `setup-onnxruntime` supports).
pub(crate) static ONNXRUNTIME: &[Resource] = &[
    ort(
        Platform::WINDOWS_X64,
        Flavor::Cpu,
        &[ORT_CPU_NUGET],
        "ONNX Runtime CPU",
    ),
    ort(
        Platform::WINDOWS_X64,
        Flavor::Cuda,
        &[nuget!(
            ort_cuda12_feed!(),
            "microsoft.ml.onnxruntime.gpu.windows",
            "1.32.0",
            Layout::NugetOrt,
            "0ff7293668397106a2a32d5f9db566a2b232d527d9236d907a5290cc20509964",
            290921010
        )],
        "ONNX Runtime CUDA/TensorRT (CUDA 12)",
    ),
    ort(
        Platform::WINDOWS_X64,
        Flavor::DirectMl,
        &[
            nuget!(
                "microsoft.ml.onnxruntime.directml",
                "1.24.4",
                Layout::NugetOrt,
                "57e9f11b73437bef7a309496135d4c1f96b1a8e9ddba60013fa27bfc1d788681",
                12458649
            ),
            nuget!(
                "microsoft.ai.directml",
                "1.15.4",
                Layout::NugetDirectMl,
                "4e7cb7ddce8cf837a7a75dc029209b520ca0101470fcdf275c1f49736a3615b9",
                202292617
            ),
        ],
        "ONNX Runtime DirectML",
    ),
    ort(
        Platform::LINUX_X64,
        Flavor::Cpu,
        &[ORT_CPU_NUGET],
        "ONNX Runtime CPU",
    ),
    // 446,017,229 bytes: the largest ONNX Runtime pin, about 78 MB under `LARGE_DOWNLOAD_BYTES`
    // (500 MiB), so it downloads without `allow_large_downloads` like the GitHub archive it
    // replaced. `sizes_and_large_flag` keeps every ONNX Runtime pin below.
    ort(
        Platform::LINUX_X64,
        Flavor::Cuda,
        &[nuget!(
            ort_cuda12_feed!(),
            "microsoft.ml.onnxruntime.gpu.linux",
            "1.32.0",
            Layout::NugetOrt,
            "aa4220de9938f974657d9c29fec5f87f3897c4b57eaa7419efa3cfb810e56c43",
            446017229
        )],
        "ONNX Runtime CUDA/TensorRT (CUDA 12)",
    ),
    ort(
        Platform::LINUX_ARM64,
        Flavor::Cpu,
        &[ORT_CPU_NUGET],
        "ONNX Runtime CPU",
    ),
    ort(
        Platform::MACOS_ARM64,
        Flavor::CoreMl,
        &[ORT_CPU_NUGET],
        "ONNX Runtime CoreML",
    ),
    // The macOS library has both EPs; `cpu` is the same package.
    ort(
        Platform::MACOS_ARM64,
        Flavor::Cpu,
        &[ORT_CPU_NUGET],
        "ONNX Runtime CPU",
    ),
];

// ---------------------------------------------------------------------------------------------
// NVIDIA CUDA / cuDNN libraries (PyPI wheels)
// ---------------------------------------------------------------------------------------------

macro_rules! wheel {
    ($url:literal, $sha:literal, $size:literal) => {
        Part {
            url: $url,
            sha256: $sha,
            size: $size,
            file_name: wheel_file_name($url),
            archive: Some(ArchiveKind::Zip),
            layout: Layout::NvidiaWheel,
        }
    };
}

/// Last path segment of a URL (const, for the wheel table).
const fn wheel_file_name(url: &'static str) -> &'static str {
    let bytes = url.as_bytes();
    let mut head = bytes;
    while let [rest @ .., last] = head {
        if *last == b'/' {
            break;
        }
        head = rest;
    }
    let (_, tail) = bytes.split_at(head.len());
    match std::str::from_utf8(tail) {
        Ok(s) => s,
        // Evaluated at compile time for the static wheel table, so this can only ever be a
        // build error, never a runtime panic.
        #[allow(
            clippy::panic,
            reason = "invariant: tail starts after an ASCII '/' (or at 0) of a &str, so it is \
                      always valid UTF-8; const fn cannot return an error"
        )]
        Err(_) => panic!("URL is not UTF-8"),
    }
}

const fn cuda_libs(platform: Platform, parts: &'static [Part]) -> Resource {
    Resource {
        id: CUDA_LIBS_ID,
        kind: ResourceKind::CudaLibs,
        version: CUDA_LIBS_VERSION,
        platform: Some(platform),
        parts,
        dest: CUDA_LIBS_DEST,
        provides: Provides::CudaLibs,
        title: "NVIDIA CUDA 12 + cuDNN 9.10 libraries",
        description: "CUDA runtime, cuBLAS, cuDNN, cuFFT, cuRAND for ort:cuda (large, opt-in)",
        license: "NVIDIA Software License Agreement (CUDA, cuDNN redistributables)",
    }
}

/// `nvidia-cuda-libs`: what ONNX Runtime's CUDA provider uses: cudart, cuBLAS/cuBLASLt, cuRAND
/// and NVRTC are linked (import tables of the 1.31.x and 1.32.0 provider libraries), cuDNN 9
/// and cuFFT are loaded at run time (linked in 1.24.4), plus nvJitLink (cuFFT's dependency).
/// cuDNN stays at 9.10 (`CUDNN_VERSION`): the last with Pascal kernels. The driver's `libcuda` /
/// `nvcuda.dll` is not included.
pub(crate) static CUDA_LIBS: &[Resource] = &[
    cuda_libs(
        Platform::WINDOWS_X64,
        &[
            wheel!(
                "https://files.pythonhosted.org/packages/30/a5/a515b7600ad361ea14bfa13fb4d6687abf500adc270f19e89849c0590492/nvidia_cuda_runtime_cu12-12.8.90-py3-none-win_amd64.whl",
                "c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8",
                944318
            ),
            wheel!(
                "https://files.pythonhosted.org/packages/70/61/7d7b3c70186fb651d0fbd35b01dbfc8e755f69fd58f817f3d0f642df20c3/nvidia_cublas_cu12-12.8.4.1-py3-none-win_amd64.whl",
                "47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af",
                567544208
            ),
            wheel!(
                "https://files.pythonhosted.org/packages/3d/90/0bd6e586701b3a890fd38aa71c387dab4883d619d6e5ad912ccbd05bfd67/nvidia_cudnn_cu12-9.10.2.21-py3-none-win_amd64.whl",
                "c6288de7d63e6cf62988f0923f96dc339cea362decb1bf5b3141883392a7d65e",
                692992268
            ),
            wheel!(
                "https://files.pythonhosted.org/packages/7d/ec/ce1629f1e478bb5ccd208986b5f9e0316a78538dd6ab1d0484f012f8e2a1/nvidia_cufft_cu12-11.3.3.83-py3-none-win_amd64.whl",
                "7a64a98ef2a7c47f905aaf8931b69a3a43f27c55530c698bb2ed7c75c0b42cb7",
                192216559
            ),
            wheel!(
                "https://files.pythonhosted.org/packages/b9/75/70c05b2f3ed5be3bb30b7102b6eb78e100da4bbf6944fd6725c012831cab/nvidia_curand_cu12-10.3.9.90-py3-none-win_amd64.whl",
                "f149a8ca457277da854f89cf282d6ef43176861926c7ac85b2a0fbd237c587ec",
                62765309
            ),
            wheel!(
                "https://files.pythonhosted.org/packages/ed/d7/34f02dad2e30c31b10a51f6b04e025e5dd60e5f936af9045a9b858a05383/nvidia_nvjitlink_cu12-12.8.93-py3-none-win_amd64.whl",
                "bd93fbeeee850917903583587f4fc3a4eafa022e34572251368238ab5e6bd67f",
                268553710
            ),
            wheel!(
                "https://files.pythonhosted.org/packages/45/51/52a3d84baa2136cc8df15500ad731d74d3a1114d4c123e043cb608d4a32b/nvidia_cuda_nvrtc_cu12-12.8.93-py3-none-win_amd64.whl",
                "7a4b6b2904850fe78e0bd179c4b655c404d4bb799ef03ddc60804247099ae909",
                73586838
            ),
        ],
    ),
    cuda_libs(
        Platform::LINUX_X64,
        &[
            wheel!(
                "https://files.pythonhosted.org/packages/0d/9b/a997b638fcd068ad6e4d53b8551a7d30fe8b404d6f1804abf1df69838932/nvidia_cuda_runtime_cu12-12.8.90-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
                "adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90",
                954765
            ),
            wheel!(
                "https://files.pythonhosted.org/packages/dc/61/e24b560ab2e2eaeb3c839129175fb330dfcfc29e5203196e5541a4c44682/nvidia_cublas_cu12-12.8.4.1-py3-none-manylinux_2_27_x86_64.whl",
                "8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142",
                594346921
            ),
            wheel!(
                "https://files.pythonhosted.org/packages/ba/51/e123d997aa098c61d029f76663dedbfb9bc8dcf8c60cbd6adbe42f76d049/nvidia_cudnn_cu12-9.10.2.21-py3-none-manylinux_2_27_x86_64.whl",
                "949452be657fa16687d0930933f032835951ef0892b37d2d53824d1a84dc97a8",
                706758467
            ),
            wheel!(
                "https://files.pythonhosted.org/packages/1f/13/ee4e00f30e676b66ae65b4f08cb5bcbb8392c03f54f2d5413ea99a5d1c80/nvidia_cufft_cu12-11.3.3.83-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
                "4d2dd21ec0b88cf61b62e6b43564355e5222e4a3fb394cac0db101f2dd0d4f74",
                193118695
            ),
            wheel!(
                "https://files.pythonhosted.org/packages/fb/aa/6584b56dc84ebe9cf93226a5cde4d99080c8e90ab40f0c27bda7a0f29aa1/nvidia_curand_cu12-10.3.9.90-py3-none-manylinux_2_27_x86_64.whl",
                "b32331d4f4df5d6eefa0554c565b626c7216f87a06a4f56fab27c3b68a830ec9",
                63619976
            ),
            wheel!(
                "https://files.pythonhosted.org/packages/f6/74/86a07f1d0f42998ca31312f998bd3b9a7eff7f52378f4f270c8679c77fb9/nvidia_nvjitlink_cu12-12.8.93-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
                "81ff63371a7ebd6e6451970684f916be2eab07321b73c9d244dc2b4da7f73b88",
                39254836
            ),
            wheel!(
                "https://files.pythonhosted.org/packages/05/6b/32f747947df2da6994e999492ab306a903659555dddc0fbdeb9d71f75e52/nvidia_cuda_nvrtc_cu12-12.8.93-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
                "a7756528852ef889772a84c6cd89d41dfa74667e24cca16bb31f8f061e3e9994",
                88040029
            ),
        ],
    ),
];
