//! Tests of the load plan ([`super`]): the candidates per device spec, the order they are tried
//! in and how failures are classed.

use super::*;
use crate::backend::spec::parse;

fn devs(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

/// (spec, fell_back) pairs of a plan.
fn plan(spec: &str, available: &[&str]) -> Vec<(String, bool)> {
    plan_candidates(&parse(spec).unwrap(), &devs(available))
        .into_iter()
        .map(|c| (c.device.to_string(), c.fell_back))
        .collect()
}

fn s(v: &[(&str, bool)]) -> Vec<(String, bool)> {
    v.iter().map(|(d, f)| (d.to_string(), *f)).collect()
}

/// Texts the runtimes report (or close to them), and what each means for a retry.
#[test]
fn load_failures_classified() {
    use LoadFailure::{DeviceLost, Memory, Other};
    for (text, want) in [
        // OpenVINO GPU plugin.
        ("[GPU] out of GPU resources", Memory),
        (
            "[GPU] clEnqueueMapBuffer, error code: -5 CL_OUT_OF_RESOURCES",
            Memory,
        ),
        ("error code: -4 CL_MEM_OBJECT_ALLOCATION_FAILURE", Memory),
        ("error code: -6 CL_OUT_OF_HOST_MEMORY", Memory),
        (
            "[GPU] Exceeded max size of memory object allocation: requested 3 GB",
            Memory,
        ),
        ("std::bad_alloc", Memory),
        ("bad allocation", Memory),
        // ONNX Runtime CUDA / DirectML.
        ("CUDA failure 2: out of memory ; GPU=0", Memory),
        ("CUDA_ERROR_OUT_OF_MEMORY", Memory),
        (
            "Failed to allocate memory for requested buffer of size 123",
            Memory,
        ),
        (
            "DmlExecutionProvider: The parameter is incorrect, 0x8007000E",
            Memory,
        ),
        ("Not enough memory resources are available", Memory),
        ("kIOGPUCommandBufferCallbackErrorOutOfMemory", Memory),
        // A device that went away.
        ("DXGI_ERROR_DEVICE_REMOVED", DeviceLost),
        ("DXGI_ERROR_DEVICE_HUNG", DeviceLost),
        ("DXGI_ERROR_DEVICE_RESET", DeviceLost),
        ("HRESULT 0x887A0005", DeviceLost),
        ("0x887A0006", DeviceLost),
        ("0x887A0007", DeviceLost),
        ("0x887A0020", DeviceLost),
        (
            "The GPU device instance has been suspended. Use GetDeviceRemovedReason",
            DeviceLost,
        ),
        ("CUDA_ERROR_UNKNOWN", DeviceLost),
        ("CUDA failure 999: unknown error", DeviceLost),
        ("CUDA_ERROR_LAUNCH_TIMEOUT", DeviceLost),
        ("GPU has fallen off the bus", DeviceLost),
        ("CL_DEVICE_NOT_AVAILABLE", DeviceLost),
        (
            "model m.xml on openvino:gpu: starting inference failed; the GPU/device may have been reset or lost; retry",
            DeviceLost,
        ),
        (
            "warm-up inference on ort:cuda did not finish within 180 s; the device driver may have hung or the GPU is not available yet",
            DeviceLost,
        ),
        // Fails the same way every time.
        ("[GPU] Unsupported operation: Foo", Other),
        ("Exception from src/core/shape_inference: wrong rank", Other),
        (
            "OpenVINO is not available (library not found); its runtime libraries are probably missing or of another version; run `setup-openvino`",
            Other,
        ),
        (
            "ONNX Runtime is not available (x); its library is probably not installed",
            Other,
        ),
        ("no CUDA-capable device is detected", Other),
        ("the model's outputs do not fit family `yolo8`", Other),
        ("model file not found: /models/out of order.onnx", Other),
        ("memory pattern disabled for this session", Other),
        ("device openvino:npu is not available", Other),
        ("", Other),
    ] {
        assert_eq!(LoadFailure::of_text(text), want, "{text}");
    }
    assert!(Memory.retryable());
    assert!(DeviceLost.retryable());
    assert!(!Other.retryable());
    // Memory wins when an error names both.
    assert_eq!(
        LoadFailure::of_text("CUDA_ERROR_OUT_OF_MEMORY after device lost"),
        Memory
    );
}

#[test]
fn better_candidates_are_the_ones_worth_another_try() {
    let cand = Candidate::new(Device::OPENVINO_CPU, false);
    let oom = anyhow::anyhow!("CL_OUT_OF_RESOURCES").context("compiling");
    let b = Better::of(&cand, &oom).unwrap();
    assert_eq!(b.failure, LoadFailure::Memory);
    assert_eq!(b.candidate, cand);
    assert_eq!(b.reason, "compiling: CL_OUT_OF_RESOURCES");
    assert_eq!(Better::of(&cand, &anyhow::anyhow!("no such op")), None);
}

#[test]
fn lesser_device_follows_the_candidate_order() {
    let cands = plan_candidates(&parse("GPU").unwrap(), &devs(&["CPU", "GPU"]));
    assert!(lesser_device(&cands, "openvino:gpu", "openvino:cpu"));
    assert!(!lesser_device(&cands, "openvino:cpu", "openvino:gpu"));
    assert!(!lesser_device(&cands, "openvino:gpu", "openvino:gpu"));
    assert!(
        !lesser_device(&cands, "ort:cuda", "openvino:cpu"),
        "unlisted"
    );
}

#[test]
fn gpu_with_and_without_gpu_present() {
    let with_gpu = ["CPU", "GPU"];
    assert_eq!(
        plan("GPU", &with_gpu),
        s(&[("openvino:gpu", false), ("openvino:cpu", true)])
    );
    assert_eq!(
        plan("gpu.1", &["CPU", "GPU.0", "GPU.1"]),
        s(&[("openvino:gpu.1", false), ("openvino:cpu", true)])
    );
    // No GPU listed: only CPU, and it counts as a fallback (old DeviceSelection behavior).
    assert_eq!(plan("GPU", &["CPU"]), s(&[("openvino:cpu", true)]));
    let c = plan_candidates(&parse("GPU").unwrap(), &devs(&["CPU"]));
    assert!(c[0].note.as_deref().unwrap().contains("GPU not available"));
    assert_eq!(plan("GPU.1", &[]), s(&[("openvino:cpu", true)]));
}

#[test]
fn gpu_index_must_be_listed() {
    // GPU.3 on a machine listing only GPU.0: straight to the CPU, with a note.
    assert_eq!(
        plan("gpu.3", &["CPU", "GPU.0"]),
        s(&[("openvino:cpu", true)])
    );
    let c = plan_candidates(&parse("gpu.3").unwrap(), &devs(&["CPU", "GPU.0"]));
    let note = c[0].note.as_deref().unwrap();
    assert!(
        note.contains("GPU.3 not available") && note.contains("index is probably wrong"),
        "{note}"
    );
    // One GPU listed as bare "GPU" is GPU.0.
    assert_eq!(
        plan("gpu.0", &["CPU", "GPU"]),
        s(&[("openvino:gpu.0", false), ("openvino:cpu", true)])
    );
    assert_eq!(plan("gpu.1", &["CPU", "GPU"]), s(&[("openvino:cpu", true)]));
    assert_eq!(
        plan("gpu.1", &["CPU", "gpu.0", "GPU.1"]),
        s(&[("openvino:gpu.1", false), ("openvino:cpu", true)])
    );
    assert!(ov_gpu_listed(&devs(&["GPU.0"]), None));
    assert!(!ov_gpu_listed(&devs(&["CPU", "NPU"]), None));
    assert!(!ov_gpu_listed(&devs(&["GPUX"]), Some(0)));
}

#[test]
fn ort_index_not_detected_gets_a_note() {
    use crate::backend::detect::{GpuAdapter, GpuVendor};
    use crate::backend::select::{EpStatus, OrtProbe};
    let nvidia = GpuAdapter {
        vendor: GpuVendor::Nvidia,
        name: "NVIDIA GeForce RTX 3060".into(),
        vram_mb: 12288,
        index: 0,
        discrete: true,
        cuda: None,
    };
    let hw = HardwareInfo::new("linux", "x86_64", vec![nvidia]);
    let ov = devs(&["CPU"]);
    let mut probe = RuntimeProbe::openvino_only(&ov);
    probe.ort = OrtProbe::installed(
        "gpu",
        vec![
            EpStatus::usable(Target::Cuda),
            EpStatus::usable(Target::Cpu),
        ],
    );
    let sel = select(&hw, &probe, true);
    let c = plan_for(&parse("ort:cuda:3").unwrap(), &sel, &ov);
    assert_eq!(c[0].device.to_string(), "ort:cuda:3");
    let note = c[0].note.as_deref().unwrap();
    assert!(
        note.contains("no cuda device with index 3 (have 1: ort:cuda:0)"),
        "{note}"
    );
    assert!(
        plan_for(&parse("ort:cuda:0").unwrap(), &sel, &ov)[0]
            .note
            .is_none()
    );
    assert!(
        plan_for(&parse("ort:cuda").unwrap(), &sel, &ov)[0]
            .note
            .is_none()
    );
    // Nothing detected of that kind: no note (nothing to compare with).
    assert!(
        plan_for(&parse("ort:directml:5").unwrap(), &sel, &ov)[0]
            .note
            .is_none()
    );
}

#[test]
fn cpu_npu_auto_and_ort() {
    assert_eq!(plan("CPU", &["CPU", "GPU"]), s(&[("openvino:cpu", false)]));
    assert_eq!(
        plan("openvino:npu", &["CPU", "NPU"]),
        s(&[("openvino:npu", false)])
    );
    assert_eq!(
        plan("auto", &["CPU", "GPU"]),
        plan("openvino:gpu", &["CPU", "GPU"])
    );
    // CPU-only machine: CPU is auto's regular pick, not a fallback, and there is no GPU to
    // complain about.
    assert_eq!(plan("auto", &["CPU"]), s(&[("openvino:cpu", false)]));
    let c = plan_candidates(&parse("auto").unwrap(), &devs(&["CPU"]));
    assert!(c[0].note.is_none());
    // Without OpenVINO devices nothing is runnable; CPU is still tried, with a note.
    let c = plan_candidates(&parse("auto").unwrap(), &[]);
    assert_eq!(c.len(), 1);
    assert_eq!((c[0].device, c[0].fell_back), (Device::OPENVINO_CPU, false));
    assert!(c[0].note.is_some());
    assert_eq!(
        plan("ort:cuda:1", &["CPU"]),
        s(&[("ort:cuda:1", false), ("openvino:cpu", true)])
    );
    assert_eq!(
        plan("ort:cpu", &["CPU"]),
        s(&[("ort:cpu", false), ("openvino:cpu", true)])
    );
    for c in plan_candidates(&parse("ort:coreml").unwrap(), &devs(&["CPU"])) {
        assert!(c.note.is_none());
    }
}

#[test]
fn auto_follows_the_selection() {
    use crate::backend::detect::{GpuAdapter, GpuVendor};
    use crate::backend::select::{EpStatus, OrtProbe};
    let nvidia = GpuAdapter {
        vendor: GpuVendor::Nvidia,
        name: "NVIDIA GeForce RTX 3060".into(),
        vram_mb: 12288,
        index: 0,
        discrete: true,
        cuda: None,
    };
    let hw = HardwareInfo::new("linux", "x86_64", vec![nvidia]);
    let ov = devs(&["CPU", "GPU"]);
    let mut probe = RuntimeProbe::openvino_only(&ov);
    probe.ort = OrtProbe::installed(
        "gpu",
        vec![
            EpStatus::usable(Target::Cuda),
            EpStatus::usable(Target::Cpu),
        ],
    );
    let sel = select(&hw, &probe, true);
    let got: Vec<(String, bool)> = plan_for(&DeviceSpec::Auto, &sel, &ov)
        .into_iter()
        .map(|c| (c.device.to_string(), c.fell_back))
        .collect();
    assert_eq!(
        got,
        s(&[
            ("ort:cuda:0", false),
            ("openvino:gpu", true),
            ("openvino:cpu", true)
        ])
    );
    // Explicit specs ignore the ranking.
    assert_eq!(
        plan_for(&parse("GPU").unwrap(), &sel, &ov),
        plan_candidates(&parse("GPU").unwrap(), &ov)
    );

    // NVIDIA found but CUDA unusable and no OpenVINO GPU: CPU with a note naming CUDA.
    probe.ort = OrtProbe::installed("gpu", vec![EpStatus::broken(Target::Cuda, "cudnn missing")]);
    let cpu_only = devs(&["CPU"]);
    probe.openvino = crate::backend::select::OpenVinoProbe::with_device_names(&cpu_only);
    let c = auto_candidates(&select(&hw, &probe, true));
    assert_eq!(c.len(), 1);
    assert!(!c[0].fell_back);
    let note = c[0].note.as_deref().unwrap();
    assert!(note.contains("ort:cuda:0: cudnn missing"), "{note}");
}

#[test]
fn tries_in_order_until_success() {
    let cands = plan_candidates(&parse("GPU").unwrap(), &devs(&["CPU", "GPU"]));
    let mut tried = Vec::new();
    let got = try_candidates("m", &cands, |c| {
        tried.push(c.device.to_string());
        if c.device.is_cpu() {
            Ok(c.fell_back)
        } else {
            anyhow::bail!("compile failed")
        }
    })
    .unwrap();
    assert!(got, "CPU after a GPU failure is a fallback");
    assert_eq!(tried, ["openvino:gpu", "openvino:cpu"]);

    let mut n = 0;
    let first = try_candidates("m", &cands, |c| {
        n += 1;
        Ok(c.device)
    })
    .unwrap();
    assert_eq!((first, n), (Device::OPENVINO_GPU, 1));
}

#[test]
fn error_lists_every_failure() {
    let cands = plan_candidates(&parse("ort:cuda").unwrap(), &devs(&["CPU"]));
    let err =
        try_candidates::<()>("m", &cands, |c| anyhow::bail!("boom on {}", c.device)).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("ort:cuda: boom on ort:cuda"), "{msg}");
    assert!(msg.contains("openvino:cpu: boom on openvino:cpu"), "{msg}");

    // One candidate: its error is returned as is.
    let cands = plan_candidates(&parse("CPU").unwrap(), &devs(&["CPU"]));
    let err = try_candidates::<()>("m", &cands, |_| {
        Err(anyhow::anyhow!("inner").context("outer"))
    })
    .unwrap_err();
    assert_eq!(format!("{err:#}"), "outer: inner");

    assert!(try_candidates::<()>("m", &[], |_| Ok(())).is_err());
}

#[test]
fn ort_aware_cpu_fallbacks() {
    use crate::backend::detect::{GpuAdapter, GpuVendor};
    use crate::backend::select::{EpStatus, OpenVinoProbe, OrtProbe};
    let apple = GpuAdapter {
        vendor: GpuVendor::Apple,
        name: "Apple M1 GPU".into(),
        vram_mb: 0,
        index: 0,
        discrete: false,
        cuda: None,
    };
    let hw = HardwareInfo::new("macos", "aarch64", vec![apple]);
    let ort = OrtProbe::installed(
        "coreml",
        vec![
            EpStatus::usable(Target::Cpu),
            EpStatus::usable(Target::CoreMl),
        ],
    );
    let names = |sel: &Selection, spec: &str, ov: &[&str]| -> Vec<(String, bool)> {
        plan_for(&parse(spec).unwrap(), sel, &devs(ov))
            .into_iter()
            .map(|c| (c.device.to_string(), c.fell_back))
            .collect()
    };

    // OpenVINO and ONNX Runtime both present.
    let both = select(
        &hw,
        &RuntimeProbe {
            openvino: OpenVinoProbe::with_device_names(&devs(&["CPU"])),
            ort: ort.clone(),
        },
        true,
    );
    assert_eq!(best_cpu(&both), Device::OPENVINO_CPU);
    assert_eq!(
        names(&both, "auto", &["CPU"]),
        s(&[("ort:coreml", false), ("openvino:cpu", true)])
    );
    assert_eq!(
        names(&both, "ort:coreml", &["CPU"]),
        s(&[("ort:coreml", false), ("openvino:cpu", true)])
    );
    assert_eq!(
        names(&both, "ort:cpu", &["CPU"]),
        s(&[("ort:cpu", false), ("openvino:cpu", true)])
    );
    assert_eq!(names(&both, "CPU", &["CPU"]), s(&[("openvino:cpu", false)]));

    // ONNX Runtime only: CPU options and "no GPU" fallbacks land on ort:cpu.
    let ort_only = select(
        &hw,
        &RuntimeProbe {
            openvino: OpenVinoProbe::unavailable("missing"),
            ort,
        },
        true,
    );
    assert_eq!(
        best_cpu(&ort_only),
        parse("ort:cpu").unwrap().device().copied().unwrap()
    );
    assert_eq!(
        names(&ort_only, "auto", &[]),
        s(&[("ort:coreml", false), ("ort:cpu", true)])
    );
    let legacy_gpu = plan_for(&parse("GPU").unwrap(), &ort_only, &[]);
    assert_eq!(legacy_gpu.len(), 1);
    assert_eq!(legacy_gpu[0].device.to_string(), "ort:cpu");
    assert!(legacy_gpu[0].fell_back);
    assert!(
        legacy_gpu[0]
            .note
            .as_deref()
            .unwrap()
            .contains("using ort:cpu")
    );
    assert_eq!(
        names(&ort_only, "CPU", &[]),
        s(&[("openvino:cpu", false), ("ort:cpu", true)])
    );
    assert_eq!(
        names(&ort_only, "ort:cuda", &[]),
        s(&[("ort:cuda", false), ("ort:cpu", true)])
    );
    // ort:cpu itself: OpenVINO CPU is still tried so the error names it.
    assert_eq!(
        names(&ort_only, "ort:cpu", &[]),
        s(&[("ort:cpu", false), ("openvino:cpu", true)])
    );
    assert!(ort_only.any_gpu_runnable());
}
