//! Tests of the device spec strings ([`super`]): canonical and legacy forms, what is refused and
//! the OpenVINO device names.

use super::*;

fn ov(target: Target, index: Option<u32>) -> DeviceSpec {
    DeviceSpec::Device(Device::new(Runtime::OpenVino, target, index).unwrap())
}

fn ort(target: Target, index: Option<u32>) -> DeviceSpec {
    DeviceSpec::Device(Device::new(Runtime::Ort, target, index).unwrap())
}

#[test]
fn parses_canonical_and_legacy_forms() {
    let cases = [
        ("auto", DeviceSpec::Auto, "auto"),
        (" AUTO ", DeviceSpec::Auto, "auto"),
        ("openvino:gpu", ov(Target::Gpu, None), "openvino:gpu"),
        ("OpenVINO:GPU.1", ov(Target::Gpu, Some(1)), "openvino:gpu.1"),
        ("openvino:cpu", ov(Target::Cpu, None), "openvino:cpu"),
        ("openvino:npu", ov(Target::Npu, None), "openvino:npu"),
        ("GPU", ov(Target::Gpu, None), "openvino:gpu"),
        ("gpu.0", ov(Target::Gpu, Some(0)), "openvino:gpu.0"),
        ("GPU.12", ov(Target::Gpu, Some(12)), "openvino:gpu.12"),
        ("\tCPU\n", ov(Target::Cpu, None), "openvino:cpu"),
        ("NPU", ov(Target::Npu, None), "openvino:npu"),
        ("ort:cuda", ort(Target::Cuda, None), "ort:cuda"),
        ("ORT:CUDA:1", ort(Target::Cuda, Some(1)), "ort:cuda:1"),
        ("ort:tensorrt", ort(Target::TensorRt, None), "ort:tensorrt"),
        (
            "ort:tensorrt:2",
            ort(Target::TensorRt, Some(2)),
            "ort:tensorrt:2",
        ),
        ("ort:directml", ort(Target::DirectMl, None), "ort:directml"),
        (
            "ort:DirectML:0",
            ort(Target::DirectMl, Some(0)),
            "ort:directml:0",
        ),
        ("ort:coreml", ort(Target::CoreMl, None), "ort:coreml"),
        ("ort:cpu", ort(Target::Cpu, None), "ort:cpu"),
    ];
    for (input, want, canonical) in cases {
        let got = parse(input).unwrap_or_else(|e| panic!("{input:?}: {e:#}"));
        assert_eq!(got, want, "{input:?}");
        assert_eq!(got.to_string(), canonical, "{input:?}");
        assert_eq!(
            parse(&got.to_string()).unwrap(),
            got,
            "round trip {input:?}"
        );
        assert_eq!(input.parse::<DeviceSpec>().unwrap(), got);
    }
}

#[test]
fn rejects_garbage() {
    for bad in [
        "",
        "   ",
        "G P U",
        "GPU 1",
        "gpu.",
        "gpu.x",
        "gpu.-1",
        "gpu.+1",
        "gpu.1.2",
        "gpu:1",
        "cpu.0",
        "npu.1",
        "xpu",
        "HETERO:GPU,CPU",
        "AUTO:GPU",
        "openvino",
        "openvino:",
        "openvino:cuda",
        "openvino:gpu:1",
        "ort",
        "ort:",
        "ort:gpu",
        "ort:npu",
        "ort:cuda.1",
        "ort:cuda:",
        "ort:cuda:1:2",
        "ort:coreml:0",
        "ort:cpu:0",
        "onnx:cuda",
        "auto:gpu",
    ] {
        let err = parse(bad)
            .err()
            .unwrap_or_else(|| panic!("{bad:?} must fail"));
        assert!(format!("{err}").contains("openvino:gpu"), "{bad:?}: {err}");
    }
}

#[test]
fn index_is_capped() {
    assert_eq!(
        parse("ort:cuda:255").unwrap(),
        ort(Target::Cuda, Some(MAX_DEVICE_INDEX))
    );
    assert_eq!(parse("gpu.255").unwrap(), ov(Target::Gpu, Some(255)));
    for bad in [
        "ort:cuda:256",
        "ort:cuda:2147483648",
        "ort:cuda:4294967295",
        "ort:directml:99999999999999999999",
        "openvino:gpu.99999",
        "GPU.256",
    ] {
        let err = format!("{:#}", parse(bad).unwrap_err());
        assert!(
            err.contains("above the maximum of 255") && err.contains("list-devices"),
            "{bad}: {err}"
        );
    }
    // No index allowed at all stays the syntax error.
    let err = format!("{:#}", parse("cpu.999").unwrap_err());
    assert!(err.contains("unknown device"), "{err}");
}

#[test]
fn openvino_device_strings() {
    let dev = |s: &str| parse(s).unwrap().openvino_device();
    assert_eq!(dev("GPU").as_deref(), Some("GPU"));
    assert_eq!(dev("openvino:gpu.1").as_deref(), Some("GPU.1"));
    assert_eq!(dev("cpu").as_deref(), Some("CPU"));
    assert_eq!(dev("openvino:npu").as_deref(), Some("NPU"));
    assert_eq!(dev("auto"), None);
    assert_eq!(dev("ort:cpu"), None);
    assert_eq!(dev("ort:cuda:1"), None);
}

#[test]
fn helpers() {
    let p = |s: &str| parse(s).unwrap();
    assert!(p("CPU").is_cpu() && p("ort:cpu").is_cpu());
    assert!(!p("auto").is_cpu() && !p("GPU").is_cpu());
    for s in [
        "GPU",
        "gpu.1",
        "ort:cuda",
        "ort:tensorrt",
        "ort:directml",
        "ort:coreml",
    ] {
        assert!(p(s).is_gpu_like(), "{s}");
    }
    for s in ["auto", "CPU", "NPU", "ort:cpu"] {
        assert!(!p(s).is_gpu_like(), "{s}");
    }
    assert_eq!(p("GPU").runtime(), Some(Runtime::OpenVino));
    assert_eq!(p("ort:cpu").runtime(), Some(Runtime::Ort));
    assert_eq!(p("auto").runtime(), None);
}

#[test]
fn default_index() {
    let with = |s: &str| parse(s).unwrap().with_default_index(2).to_string();
    assert_eq!(with("GPU"), "openvino:gpu.2");
    assert_eq!(with("GPU.1"), "openvino:gpu.1");
    assert_eq!(with("ort:cuda"), "ort:cuda:2");
    assert_eq!(with("ort:tensorrt"), "ort:tensorrt:2");
    assert_eq!(with("ort:directml:0"), "ort:directml:0");
    assert_eq!(with("ort:coreml"), "ort:coreml");
    assert_eq!(with("CPU"), "openvino:cpu");
    assert_eq!(with("NPU"), "openvino:npu");
    assert_eq!(with("auto"), "auto");
}

#[test]
fn device_validation() {
    assert!(Device::new(Runtime::OpenVino, Target::Cuda, None).is_err());
    assert!(Device::new(Runtime::Ort, Target::Gpu, None).is_err());
    assert!(Device::new(Runtime::Ort, Target::Npu, None).is_err());
    assert!(Device::new(Runtime::Ort, Target::CoreMl, Some(0)).is_err());
    assert!(Device::new(Runtime::OpenVino, Target::Cpu, Some(0)).is_err());
    assert_eq!(
        Device::new(Runtime::OpenVino, Target::Cpu, None).unwrap(),
        Device::OPENVINO_CPU
    );
}
