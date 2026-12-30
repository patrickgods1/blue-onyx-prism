//! Tests of the device options and the `auto` ranking ([`super`]): GPU indexes, CUDA ordinals and
//! support, and the reasons a runtime is out.

use super::*;

fn ovd(name: &str, full: &str, ty: &str) -> OvDevice {
    OvDevice {
        name: name.into(),
        full_name: full.into(),
        device_type: Some(ty.into()),
    }
}

#[test]
fn bare_gpu_prefers_intel() {
    let nv = ovd("GPU.0", "NVIDIA GeForce RTX 3060 (dGPU)", "discrete");
    let intel = ovd("GPU.1", "Intel(R) UHD Graphics 630 (iGPU)", "integrated");
    let cpu = ovd("CPU", "Intel(R) Core(TM) i5-8500", "");
    let devs = [cpu.clone(), nv.clone(), intel.clone()];
    assert_eq!(bare_gpu_device(&devs), Some(&intel));
    // Intel first: GPU.0.
    let arc = ovd("GPU.1", "Intel(R) Arc(TM) A770 (dGPU)", "discrete");
    let igpu0 = ovd("GPU.0", "Intel(R) UHD Graphics 630 (iGPU)", "integrated");
    assert_eq!(bare_gpu_device(&[igpu0.clone(), arc]), Some(&igpu0));
    // No Intel GPU: GPU.0 (what the plugin's default resolves to).
    assert_eq!(bare_gpu_device(std::slice::from_ref(&nv)), Some(&nv));
    // One unnumbered GPU.
    let single = ovd("GPU", "Intel(R) UHD Graphics 630 (iGPU)", "integrated");
    assert_eq!(
        bare_gpu_device(&[cpu.clone(), single.clone()]),
        Some(&single)
    );
    assert_eq!(bare_gpu_device(&[cpu]), None);
}

#[test]
fn gpu_index_matches_by_name() {
    let m = |names: &[&'static str], n| ov_gpu_name_matches(names.iter().copied(), n);
    assert_eq!(m(&["CPU", "GPU.0", "GPU.1"], 1), Some("GPU.1"));
    assert_eq!(m(&["CPU", "gpu.0", "GPU.1"], 0), Some("gpu.0"));
    assert_eq!(m(&["CPU", "GPU.0", "GPU.1"], 2), None);
    // One unnumbered GPU is GPU.0, and only GPU.0.
    assert_eq!(m(&["CPU", "GPU"], 0), Some("GPU"));
    assert_eq!(m(&["CPU", "gpu"], 0), Some("gpu"));
    assert_eq!(m(&["CPU", "GPU"], 1), None);
    // A bare GPU beside numbered ones does not stand in for GPU.0.
    assert_eq!(m(&["GPU", "GPU.1"], 0), None);
    // Numbered non-GPU devices do not count as numbered GPUs.
    assert_eq!(m(&["NPU.0", "GPU"], 0), Some("GPU"));
    assert_eq!(m(&["CPU", "NPU", "GPUX"], 0), None);
    assert!(is_ov_gpu("gpu.3") && is_ov_gpu("GPU") && !is_ov_gpu("GPUX"));
}

#[test]
fn ov_device_helpers() {
    let d = OvDevice {
        name: "GPU.1".into(),
        full_name: "Intel(R) Arc(TM) A770 Graphics (dGPU)".into(),
        device_type: None,
    };
    assert!(d.is_gpu() && d.is_discrete() && d.is_intel_or_unknown());
    assert_eq!(d.spec().unwrap().to_string(), "openvino:gpu.1");
    let d = OvDevice {
        device_type: Some("integrated".into()),
        ..d
    };
    assert!(!d.is_discrete(), "DEVICE_TYPE wins over the name");
    assert_eq!(OvDevice::named("CPU").spec().unwrap(), Device::OPENVINO_CPU);
    assert_eq!(OvDevice::named("HETERO").spec(), None);
}

#[test]
fn ort_probe_reasons() {
    let p = OrtProbe::not_in_build();
    assert_eq!(
        p.ep_error(Target::Cpu).as_deref(),
        Some(super::super::ORT_UNAVAILABLE)
    );
    let p = OrtProbe::installed(
        "gpu",
        vec![
            EpStatus::usable(Target::Cpu),
            EpStatus::broken(Target::Cuda, "cudnn64_9.dll not found"),
        ],
    );
    assert_eq!(p.ep_error(Target::Cpu), None);
    assert_eq!(
        p.ep_error(Target::Cuda).as_deref(),
        Some("cudnn64_9.dll not found")
    );
    assert!(
        p.ep_error(Target::DirectMl)
            .unwrap()
            .contains("(gpu) has no DirectML")
    );
}

fn nvidia(name: &str, index: u32, cuda: Option<(u32, u32, u32)>) -> GpuAdapter {
    GpuAdapter {
        vendor: GpuVendor::Nvidia,
        name: name.into(),
        vram_mb: 8060,
        index,
        discrete: true,
        cuda: cuda.map(|(ordinal, major, minor)| super::super::detect::CudaInfo {
            ordinal,
            compute_capability: super::super::detect::ComputeCapability::new(major, minor),
        }),
    }
}

fn uhd630(index: u32) -> GpuAdapter {
    GpuAdapter {
        vendor: GpuVendor::Intel,
        name: "Intel(R) UHD Graphics 630".into(),
        vram_mb: 128,
        index,
        discrete: false,
        cuda: None,
    }
}

/// OpenVINO with CPU + the Intel GPU, ONNX Runtime with every EP usable.
fn everything() -> RuntimeProbe {
    RuntimeProbe {
        openvino: OpenVinoProbe::with_device_names(&["CPU".into(), "GPU".into()]),
        ort: OrtProbe::installed(
            "cuda",
            [
                Target::Cuda,
                Target::TensorRt,
                Target::DirectMl,
                Target::Cpu,
            ]
            .into_iter()
            .map(EpStatus::usable)
            .collect(),
        ),
    }
}

fn auto_text(sel: &Selection) -> String {
    format_auto(sel)
}

#[test]
fn cuda_needs_a_supported_compute_capability() {
    let probe = everything();
    let cuda0 = device(Runtime::Ort, Target::Cuda, Some(0));
    let trt0 = device(Runtime::Ort, Target::TensorRt, Some(0));

    // GTX 1070 Ti (6.1) on Windows: the catalog's CUDA build runs it; TensorRT 10 does not.
    let gpu = nvidia("NVIDIA GeForce GTX 1070 Ti", 0, Some((0, 6, 1)));
    let hw = HardwareInfo::new("windows", "x86_64", vec![gpu, uhd630(1)]);
    let sel = select(&hw, &probe, true);
    assert!(sel.option(&cuda0).unwrap().runnable);
    let trt = sel.option(&trt0).unwrap();
    assert!(!trt.runnable);
    assert_eq!(
        trt.reason.as_deref(),
        Some(
            "NVIDIA GeForce GTX 1070 Ti is compute capability 6.1; TensorRT 10 needs 7.5+ \
                 (Turing or newer); use ort:cuda"
        )
    );
    assert_eq!(
        auto_text(&sel),
        "ort:cuda:0 -> ort:directml:0 -> openvino:gpu -> openvino:cpu"
    );

    // The same card with the old 1.24.4 CUDA flavor loaded: refused, with the update hint.
    let old = RuntimeProbe {
        ort: probe.ort.clone().with_version("1.24.4"),
        ..probe.clone()
    };
    let sel = select(&hw, &old, true);
    let o = sel.option(&cuda0).unwrap();
    assert!(!o.runnable);
    assert_eq!(
        o.reason.as_deref(),
        Some(
            "NVIDIA GeForce GTX 1070 Ti is compute capability 6.1; the installed ONNX \
                 Runtime 1.24.4 CUDA build needs 7.5+; ONNX Runtime 1.32.0 has kernels for it: \
                 update onnxruntime-cuda (Resources on the Config page, or `blue-onyx-prism \
                 fetch --resource onnxruntime-cuda`) and restart the service or the \
                 program"
        )
    );
    assert_eq!(
        auto_text(&sel),
        "ort:directml:0 -> openvino:gpu -> openvino:cpu"
    );
    // A CUDA library of a version the catalog does not know: the provider decides.
    let other = RuntimeProbe {
        ort: probe.ort.clone().with_version("1.20.0"),
        ..probe.clone()
    };
    assert!(select(&hw, &other, true).option(&cuda0).unwrap().runnable);
    // Another flavor loaded: its version says nothing about the CUDA build.
    let dml = RuntimeProbe {
        ort: OrtProbe::installed(
            "directml",
            [
                Target::Cuda,
                Target::TensorRt,
                Target::DirectMl,
                Target::Cpu,
            ]
            .into_iter()
            .map(EpStatus::usable)
            .collect(),
        )
        .with_version("1.24.4"),
        ..probe.clone()
    };
    assert!(select(&hw, &dml, true).option(&cuda0).unwrap().runnable);

    // 8.6, 7.5, 12.0 and unknown: CUDA first, as before.
    for cuda in [Some((0, 8, 6)), Some((0, 7, 5)), Some((0, 12, 0)), None] {
        let gpu = nvidia("NVIDIA GeForce RTX 3060", 0, cuda);
        let hw = HardwareInfo::new("windows", "x86_64", vec![gpu, uhd630(1)]);
        let sel = select(&hw, &probe, true);
        assert!(sel.option(&cuda0).unwrap().runnable, "{cuda:?}");
        assert!(sel.option(&trt0).unwrap().runnable, "{cuda:?}");
        assert_eq!(
            auto_text(&sel),
            "ort:cuda:0 -> ort:tensorrt:0 -> ort:directml:0 -> openvino:gpu -> openvino:cpu",
            "{cuda:?}"
        );
    }

    // Gaps of the Windows build: A100 (8.0) and H100 (9.0) have no kernels.
    for (name, cc) in [("NVIDIA A100", (0, 8, 0)), ("NVIDIA H100", (0, 9, 0))] {
        let hw = HardwareInfo::new("windows", "x86_64", vec![nvidia(name, 0, Some(cc))]);
        let reason = ort_cuda_unsupported(&hw, &hw.gpus[0], None).unwrap();
        assert!(
            reason.contains(
                "the ONNX Runtime 1.32.0 CUDA build has kernels for 6.1, 7.5, 8.6, 8.9, \
                     12.0 only; use ort:directml or OpenVINO"
            ),
            "{reason}"
        );
    }
    // Maxwell (5.2) on Windows: below the minimum of both builds, so no update hint.
    let hw = HardwareInfo::new(
        "windows",
        "x86_64",
        vec![nvidia("NVIDIA GeForce GTX 980", 0, Some((0, 5, 2)))],
    );
    assert_eq!(
        ort_cuda_unsupported(&hw, &hw.gpus[0], None).as_deref(),
        Some(
            "NVIDIA GeForce GTX 980 is compute capability 5.2; the ONNX Runtime 1.32.0 CUDA \
                 build needs 6.1+; use ort:directml or OpenVINO"
        )
    );
    assert_eq!(
        ort_cuda_unsupported(&hw, &hw.gpus[0], Some("1.24.4")).as_deref(),
        Some(
            "NVIDIA GeForce GTX 980 is compute capability 5.2; the ONNX Runtime 1.24.4 CUDA \
                 build needs 7.5+; use ort:directml or OpenVINO"
        )
    );

    // Linux: the CUDA build has sm_60 code, so Pascal runs; Maxwell (5.2) does not and
    // B200 (10.0) is a gap.
    let linux = |cc: (u32, u32, u32)| {
        HardwareInfo::new("linux", "x86_64", vec![nvidia("NVIDIA GPU", 0, Some(cc))])
    };
    let hw = linux((0, 6, 1));
    assert_eq!(ort_cuda_unsupported(&hw, &hw.gpus[0], None), None);
    let hw = linux((0, 5, 2));
    let reason = ort_cuda_unsupported(&hw, &hw.gpus[0], None).unwrap();
    assert!(
        reason.contains("needs 6.0+; use OpenVINO or ort:cpu"),
        "{reason}"
    );
    assert!(!select(&hw, &probe, true).option(&cuda0).unwrap().runnable);
    let hw = linux((0, 10, 0));
    let reason = ort_cuda_unsupported(&hw, &hw.gpus[0], None).unwrap();
    assert!(
        reason.contains("has kernels for 6.0, 7.0, 7.5, 8.0, 8.6, 8.9, 9.0, 12.0 only"),
        "{reason}"
    );

    // A driver too old for the CUDA 12 libraries refuses CUDA and TensorRT alike.
    let hw = HardwareInfo::new(
        "windows",
        "x86_64",
        vec![nvidia("NVIDIA GeForce RTX 3060", 0, Some((0, 8, 6)))],
    )
    .with_cuda_driver(11, 8);
    let sel = select(&hw, &probe, true);
    for spec in [cuda0, trt0] {
        let o = sel.option(&spec).unwrap();
        assert!(!o.runnable, "{spec}");
        assert_eq!(
            o.reason.as_deref(),
            Some(
                "the NVIDIA driver supports CUDA 11.8; the CUDA 12 libraries need a driver \
                     with CUDA 12.0 support (R525 or newer); update the NVIDIA driver"
            )
        );
    }
    let hw = hw.with_cuda_driver(12, 4);
    assert!(select(&hw, &probe, true).option(&cuda0).unwrap().runnable);
}

#[test]
fn cuda_ordinals_follow_the_driver() {
    // DXGI lists the 3060 first, the driver (fastest first) the 4090.
    let a = nvidia("NVIDIA GeForce RTX 3060", 0, Some((1, 8, 6)));
    let b = nvidia("NVIDIA GeForce RTX 4090", 2, Some((0, 8, 9)));
    let hw = HardwareInfo::new("windows", "x86_64", vec![a, uhd630(1), b]);
    let v: Vec<(u32, &str)> = cuda_ordinals(&hw)
        .into_iter()
        .map(|(o, g)| (o, g.name.as_str()))
        .collect();
    assert_eq!(
        v,
        [
            (0, "NVIDIA GeForce RTX 4090"),
            (1, "NVIDIA GeForce RTX 3060")
        ]
    );
    let sel = select(&hw, &everything(), true);
    let label = &sel
        .option(&device(Runtime::Ort, Target::Cuda, Some(1)))
        .unwrap()
        .label;
    assert!(label.contains("RTX 3060"), "{label}");

    // `CUDA_VISIBLE_DEVICES=1`: the driver lists the second card only, as device 0.
    let ordinals = |cards| {
        let hw = HardwareInfo::new("windows", "x86_64", cards);
        let v = cuda_ordinals(&hw).into_iter().map(|(o, g)| (o, g.index));
        let labels = select(&hw, &everything(), true).options.into_iter();
        let labels = labels.filter(|o| o.spec.target == Target::Cuda);
        (v.collect::<Vec<_>>(), labels.map(|o| o.label).collect())
    };
    let a = nvidia("NVIDIA GeForce RTX 3060", 0, None);
    let b = nvidia("NVIDIA GeForce RTX 4090", 2, Some((0, 8, 9)));
    let (v, labels): (_, Vec<String>) = ordinals(vec![a.clone(), b.clone()]);
    assert_eq!(v, [(0, 2)]);
    assert_eq!(labels.len(), 1, "{labels:?}");
    assert!(labels[0].contains("RTX 4090"), "{labels:?}");

    // The driver says nothing: positions in platform order. Which of two cards is device 0 is a
    // guess, so none is named; a single one is.
    let (v, labels) = ordinals(vec![a.clone(), GpuAdapter { cuda: None, ..b }]);
    assert_eq!(v, [(0, 0), (1, 2)]);
    assert_eq!(
        labels,
        ["ONNX Runtime CUDA (GPU 0)", "ONNX Runtime CUDA (GPU 1)"]
    );
    let (v, labels) = ordinals(vec![a]);
    assert_eq!(v, [(0, 0)]);
    assert!(labels[0].contains("RTX 3060"), "{labels:?}");
}

#[test]
fn onnx_sibling_lookup() {
    let dir = crate::test_dirs::TempDir::new("select");
    let xml = dir.join("m.xml");
    let onnx = dir.join("m.onnx");
    let lone = dir.join("lone.xml");
    std::fs::write(&xml, "x").unwrap();
    std::fs::write(&lone, "x").unwrap();
    assert_eq!(onnx_path_for(&xml), None);
    std::fs::write(&onnx, "x").unwrap();
    assert_eq!(onnx_path_for(&xml), Some(onnx.clone()));
    assert_eq!(onnx_path_for(&onnx), Some(onnx.clone()));
    assert_eq!(onnx_path_for(&lone), None);
    assert_eq!(onnx_path_for(&dir.join("missing.onnx")), None);
}
