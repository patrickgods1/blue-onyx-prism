//! Tests of the OpenVINO archive extraction ([`super`]): the files kept per system, the install
//! check and the macOS TBB mirror.

use super::super::test_util::*;
use super::*;

#[test]
fn windows_selection() {
    let s = selection_for("windows").unwrap();
    let top = "openvino_toolkit_windows_vc_mt_2026.4.0.22959.99c81491cc3_x86_64/";
    let w = |p: &str| strip_top(&format!("{top}{p}")).and_then(|r| s.wanted(&r));
    assert_eq!(
        w("runtime/bin/intel64/Release/openvino_c.dll").as_deref(),
        Some("runtime/bin/intel64/Release/openvino_c.dll")
    );
    assert!(w("runtime/bin/intel64/Release/cache.json").is_some());
    assert!(w("runtime/3rdparty/tbb/bin/tbb12.dll").is_some());
    assert!(w("runtime/3rdparty/tbb/bin/tbb12_debug.dll").is_none());
    assert!(w("runtime/bin/intel64/Debug/openvino_cd.dll").is_none());
    assert!(w("runtime/bin/intel64/Release/openvino_intel_npu_plugin.dll").is_none());
    assert!(w("runtime/bin/intel64/Release/openvino_pytorch_frontend.dll").is_none());
    assert!(w("runtime/bin/intel64/Release/../../../evil.dll").is_none());
}

#[test]
fn unix_selection() {
    let s = selection_for("linux").unwrap();
    let w = |p: &str| strip_top(&format!("top/{p}")).and_then(|r| s.wanted(&r));
    assert!(w("runtime/lib/intel64/libopenvino_c.so.2026.4.0").is_some());
    assert!(w("runtime/lib/intel64/libopenvino_c.so").is_some());
    assert!(w("runtime/lib/intel64/libopenvino_intel_npu_plugin.so").is_none());
    assert!(w("runtime/3rdparty/tbb/lib/libtbb.so.12").is_some());
    assert!(w("runtime/3rdparty/tbb/lib/libtbb_debug.so.12").is_none());
    let m = selection_for("macos").unwrap();
    assert!(
        strip_top("top/runtime/lib/arm64/Release/libopenvino.2026.4.0.dylib")
            .and_then(|r| m.wanted(&r))
            .is_some()
    );
    assert_eq!(
        unix_lib_base("libopenvino.2026.4.0.dylib"),
        Some("openvino")
    );
    assert_eq!(unix_lib_base("libopenvino_c.so.2640"), Some("openvino_c"));
    // macOS plugins are `.so`, the ARM CPU plugin is selected; hwloc (tbbbind dep) too.
    let mw = |p: &str| strip_top(&format!("top/{p}")).and_then(|r| m.wanted(&r));
    assert!(mw("runtime/lib/arm64/Release/libopenvino_arm_cpu_plugin.so").is_some());
    assert!(mw("runtime/lib/arm64/Release/libopenvino_auto_batch_plugin.so").is_none());
    assert!(mw("runtime/lib/arm64/Release/libopenvino_pytorch_frontend.2640.dylib").is_none());
    assert!(mw("runtime/3rdparty/tbb/lib/libhwloc.15.dylib").is_some());
    assert!(mw("runtime/3rdparty/tbb/lib/pkgconfig/tbb.pc").is_none());
    assert!(w("runtime/lib/aarch64/libopenvino_arm_cpu_plugin.so").is_some());
}

#[test]
fn check_warnings_per_platform() {
    let mac = set(&[
        "runtime/lib/arm64/Release/libopenvino.2640.dylib",
        "runtime/lib/arm64/Release/libopenvino_c.2640.dylib",
        "runtime/lib/arm64/Release/libopenvino_arm_cpu_plugin.so",
        "runtime/lib/arm64/Release/libopenvino_auto_plugin.so",
        "runtime/lib/arm64/Release/libopenvino_hetero_plugin.so",
        "runtime/lib/arm64/Release/libopenvino_ir_frontend.2640.dylib",
        "runtime/lib/arm64/Release/libopenvino_onnx_frontend.2640.dylib",
        "runtime/3rdparty/tbb/lib/libtbb.12.dylib",
    ]);
    let m = selection_for("macos").unwrap();
    assert!(m.check("aarch64", &mac).unwrap().is_empty());
    // Without any CPU plugin there is a warning.
    let mut no_cpu = mac.clone();
    no_cpu.remove("runtime/lib/arm64/Release/libopenvino_arm_cpu_plugin.so");
    let w = m.check("aarch64", &no_cpu).unwrap();
    assert!(w.len() == 1 && w[0].contains("CPU plugin"), "{w:?}");
    // openvino_c is mandatory.
    let mut no_c = mac.clone();
    no_c.remove("runtime/lib/arm64/Release/libopenvino_c.2640.dylib");
    assert!(m.check("aarch64", &no_c).is_err());

    // Linux x86_64 expects the GPU plugin; aarch64 does not.
    let lin = set(&[
        "runtime/lib/intel64/libopenvino.so.2640",
        "runtime/lib/intel64/libopenvino_c.so.2640",
        "runtime/lib/intel64/libopenvino_intel_cpu_plugin.so",
        "runtime/lib/intel64/libopenvino_auto_plugin.so",
        "runtime/lib/intel64/libopenvino_hetero_plugin.so",
        "runtime/lib/intel64/libopenvino_ir_frontend.so.2640",
        "runtime/lib/intel64/libopenvino_onnx_frontend.so.2640",
        "runtime/3rdparty/tbb/lib/libtbb.so.12",
    ]);
    let l = selection_for("linux").unwrap();
    let w = l.check("x86_64", &lin).unwrap();
    assert!(w.len() == 1 && w[0].contains(GPU_PLUGIN), "{w:?}");
    assert!(l.check("aarch64", &lin).unwrap().is_empty());
}

#[test]
fn macos_tbb_is_mirrored_next_to_libopenvino() {
    let got = set(&[
        "runtime/lib/arm64/Release/libopenvino_c.2640.dylib",
        "runtime/3rdparty/tbb/lib/libtbb.12.13.dylib",
        "runtime/3rdparty/tbb/lib/libtbb.12.dylib",
    ]);
    let plan = tbb_mirror_plan(&selection_for("macos").unwrap(), &got);
    assert_eq!(
        plan,
        vec![
            (
                "runtime/3rdparty/tbb/lib/libtbb.12.13.dylib".to_string(),
                "runtime/lib/arm64/Release/libtbb.12.13.dylib".to_string()
            ),
            (
                "runtime/3rdparty/tbb/lib/libtbb.12.dylib".to_string(),
                "runtime/lib/arm64/Release/libtbb.12.dylib".to_string()
            ),
        ]
    );
    assert!(tbb_mirror_plan(&selection_for("linux").unwrap(), &got).is_empty());
}
