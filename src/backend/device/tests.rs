//! Tests of the OpenVINO side of a load ([`super`]): shapes, inputs, properties, device names and
//! the compile cache.

/// S2b: an output shape's value count overflows to an error, never a wrapped small number.
#[test]
fn shape_len_refuses_an_overflow() {
    use super::shape_len;
    assert_eq!(shape_len(&[1, 300, 6]).unwrap(), 1800);
    assert_eq!(shape_len(&[]).unwrap(), 1);
    assert_eq!(shape_len(&[4, 0, 9]).unwrap(), 0);
    assert!(shape_len(&[usize::MAX, 2]).is_err());
    assert!(shape_len(&[1 << 33, 1 << 33, 1]).is_err());
    let e = shape_len(&[usize::MAX / 2 + 1, 2]).unwrap_err().to_string();
    assert!(e.contains("shape"), "{e}");
}

use super::*;

fn image_port(shape: &[i64]) -> PortSpec {
    PortSpec {
        name: "images".into(),
        shape: shape.to_vec(),
        elem: PortElem::F32,
    }
}

/// QA-026: the load-time check rejects what the preprocessor could not serve, naming the
/// model, the port and the limit, before anything is allocated for it.
#[test]
fn image_input_size_rejects_what_cannot_be_served() {
    let path = std::path::Path::new("models/huge.onnx");
    let size = |shape: &[i64]| image_input_size(path, &image_port(shape));
    assert_eq!(size(&[1, 3, 640, 640]).unwrap(), (640, 640));
    assert_eq!(size(&[1, 3, 384, 640]).unwrap(), (640, 384), "(w, h)");
    assert_eq!(size(&[1, 3, 4096, 4096]).unwrap(), (4096, 4096));
    let err = |shape: &[i64]| format!("{:#}", size(shape).unwrap_err());
    // Over the side limit.
    let e = err(&[1, 3, 16384, 16384]);
    assert!(
        e.contains("16384x16384") && e.contains("8192") && e.contains("huge.onnx"),
        "{e}"
    );
    assert!(e.contains("'images'"), "{e}");
    // Within the side limit, over the tensor bytes limit.
    let e = err(&[1, 3, 8192, 8192]);
    assert!(e.contains("byte"), "{e}");
    // The worker's 60000x60000 warm-up frame of PL-04.
    let e = err(&[1, 3, 60000, 60000]);
    assert!(e.contains("8192"), "{e}");
    // Dynamic, zero and negative dims.
    for shape in [
        [1, 3, -1, 640],
        [1, 3, 640, -1],
        [-1, 3, 640, 640],
        [1, 3, 0, 640],
        [1, 0, 640, 640],
        [1, 3, -7, -7],
    ] {
        let e = err(&shape);
        assert!(e.contains("non-static shape"), "{shape:?}: {e}");
    }
    // Too large for u32.
    let e = err(&[1, 3, 1 << 33, 640]);
    assert!(e.contains("out of range"), "{e}");
    // Not NCHW.
    for shape in [&[][..], &[3, 640, 640][..], &[1, 1, 3, 640, 640][..]] {
        let e = err(shape);
        assert!(e.contains("not 4-D"), "{shape:?}: {e}");
    }
}

/// RA-085: a property value is copied without the crate's `unwrap` on non-UTF-8 text.
#[test]
fn property_strings_are_copied_lossily() {
    let s = std::ffi::CString::new(b"Intel(R) UHD \xff 630".to_vec()).unwrap();
    // SAFETY: a live NUL-terminated string.
    let copied = unsafe { copy_c_string(s.as_ptr()) }.unwrap();
    assert_eq!(copied, "Intel(R) UHD \u{fffd} 630");
    // SAFETY: null is allowed.
    assert_eq!(unsafe { copy_c_string(std::ptr::null()) }, None);
}

#[test]
fn hint_properties_set_only_the_hint() {
    for h in [PerfHint::Latency, PerfHint::Throughput] {
        assert_eq!(
            hint_properties(h),
            [HintProp {
                key: "PERFORMANCE_HINT",
                value: h.as_str(),
            }]
        );
    }
    assert_eq!(hint_properties(PerfHint::Throughput)[0].value, "THROUGHPUT");
    // The key is OpenVINO's own name; nothing touches auto-batching (the AUTO plugin
    // refuses ALLOW_AUTO_BATCHING through the empty device name).
    assert_eq!(
        RwPropertyKey::HintPerformanceMode.as_ref(),
        hint_properties(PerfHint::Latency)[0].key
    );
}

#[test]
fn dynamic_image_shapes() {
    use std::path::Path;
    let out = |c: i64| {
        vec![
            PortSpec {
                name: "logits".into(),
                shape: vec![-1, 300, c],
                elem: PortElem::F32,
            },
            PortSpec {
                name: "pred_boxes".into(),
                shape: vec![-1, 300, 4],
                elem: PortElem::F32,
            },
        ]
    };
    let unknown = Path::new("models/custom.onnx");
    assert_eq!(dynamic_image_shape(unknown, &[]), DEFAULT_IMAGE_SHAPE);
    assert_eq!(dynamic_image_shape(unknown, &out(80)), DEFAULT_IMAGE_SHAPE);
    assert_eq!(dynamic_image_shape(unknown, &out(91)), [1, 3, 560, 560]);
    assert_eq!(
        dynamic_image_shape(Path::new("m/rfdetr-small.onnx"), &out(91)),
        [1, 3, 512, 512]
    );
    // Catalog sizes by file name (case-insensitive), wired through as the hint.
    assert_eq!(
        dynamic_image_shape(Path::new("models/rfdetr-nano.onnx"), &[]),
        [1, 3, 384, 384]
    );
    assert_eq!(
        dynamic_image_shape(Path::new("x/RFDETR-MEDIUM.onnx"), &out(91)),
        [1, 3, 576, 576]
    );
    assert_eq!(
        dynamic_image_shape(Path::new("models/dfine-s.onnx"), &[]),
        DEFAULT_IMAGE_SHAPE
    );
}

#[test]
fn execution_provider_strings() {
    let mut info = DeviceInfo {
        requested: "GPU".into(),
        actual: "GPU".into(),
        full_name: "Intel(R) UHD Graphics 630".into(),
        fell_back: false,
        runtime: Runtime::OpenVino,
        spec: "openvino:gpu".into(),
    };
    assert!(info.is_gpu());
    assert_eq!(
        info.execution_provider(),
        "OpenVINO GPU (Intel(R) UHD Graphics 630)"
    );
    info.actual = "GPU.1".into();
    assert_eq!(
        info.execution_provider(),
        "OpenVINO GPU (Intel(R) UHD Graphics 630)"
    );
    info.actual = "CPU".into();
    info.full_name = "Apple M1".into();
    info.fell_back = true;
    info.spec = "openvino:cpu".into();
    assert!(!info.is_gpu());
    assert_eq!(
        info.execution_provider(),
        "OpenVINO CPU (Apple M1, fallback)"
    );
    info.full_name.clear();
    assert_eq!(info.execution_provider(), "OpenVINO CPU, fallback");
    info.fell_back = false;
    assert_eq!(info.execution_provider(), "OpenVINO CPU");

    let ort = DeviceInfo {
        requested: "ort:cuda".into(),
        actual: "cuda:0".into(),
        full_name: "NVIDIA GeForce RTX 3060".into(),
        fell_back: false,
        runtime: Runtime::Ort,
        spec: "ort:cuda:0".into(),
    };
    assert!(ort.is_gpu());
    assert_eq!(
        ort.execution_provider(),
        "ONNX Runtime CUDA (NVIDIA GeForce RTX 3060)"
    );
}

#[test]
fn the_shown_spec_carries_the_index_a_gpu_takes() {
    let info = |runtime, actual: &str, spec: &str| DeviceInfo {
        requested: String::new(),
        actual: actual.into(),
        full_name: String::new(),
        fell_back: false,
        runtime,
        spec: spec.into(),
    };
    let ov = Runtime::OpenVino;
    // A spec without its index takes the runtime device's, else 0.
    assert_eq!(
        info(ov, "GPU", "openvino:gpu").shown_spec(),
        "openvino:gpu.0"
    );
    assert_eq!(
        info(ov, "GPU.1", "openvino:gpu").shown_spec(),
        "openvino:gpu.1"
    );
    // An indexed spec stays as it is.
    assert_eq!(
        info(ov, "GPU.1", "openvino:gpu.1").shown_spec(),
        "openvino:gpu.1"
    );
    assert_eq!(
        info(ov, "GPU", "openvino:gpu.0").shown_spec(),
        "openvino:gpu.0"
    );
    // Devices that take no index.
    assert_eq!(info(ov, "CPU", "openvino:cpu").shown_spec(), "openvino:cpu");
    assert_eq!(info(ov, "NPU", "openvino:npu").shown_spec(), "openvino:npu");
    let ort = Runtime::Ort;
    assert_eq!(info(ort, "cuda:0", "ort:cuda").shown_spec(), "ort:cuda:0");
    assert_eq!(info(ort, "cuda:1", "ort:cuda").shown_spec(), "ort:cuda:1");
    assert_eq!(info(ort, "cuda:1", "ort:cuda:1").shown_spec(), "ort:cuda:1");
    assert_eq!(info(ort, "CPU", "ort:cpu").shown_spec(), "ort:cpu");
    assert_eq!(info(ort, "CoreML", "ort:coreml").shown_spec(), "ort:coreml");
    // Legacy and unknown specs.
    assert_eq!(info(ov, "GPU.1", "GPU").shown_spec(), "openvino:gpu.1");
    assert_eq!(info(ov, "X", "not a spec").shown_spec(), "not a spec");
    // The line under it.
    let mut i = info(ov, "GPU", "openvino:gpu");
    assert_eq!(i.shown_name(), "");
    i.fell_back = true;
    assert_eq!(i.shown_name(), "fallback");
    i.full_name = "Intel(R) UHD Graphics 630".into();
    assert_eq!(i.shown_name(), "Intel(R) UHD Graphics 630, fallback");
    i.fell_back = false;
    assert_eq!(i.shown_name(), "Intel(R) UHD Graphics 630");
}

#[test]
fn openvino_device_names_are_written_as_specs() {
    assert_eq!(openvino_name_spec("CPU"), "openvino:cpu");
    assert_eq!(openvino_name_spec("GPU"), "openvino:gpu.0");
    assert_eq!(openvino_name_spec("GPU.0"), "openvino:gpu.0");
    assert_eq!(openvino_name_spec("GPU.1"), "openvino:gpu.1");
    assert_eq!(openvino_name_spec("NPU"), "openvino:npu");
    assert_eq!(openvino_name_spec("HETERO"), "openvino:hetero");
}

#[test]
fn extra_input_lookup() {
    use crate::model::{PortElem, PortSpec};
    let port = |name: &str, shape: &[i64]| PortSpec {
        name: name.into(),
        shape: shape.to_vec(),
        elem: PortElem::F32,
    };
    let onnx = [
        port("images", &[1, 3, 640, 640]),
        port("orig_target_sizes", &[1, 2]),
    ];
    assert_eq!(extra_input_index(&onnx, 0, "orig_target_sizes"), Some(1));
    let ir = [
        port("images", &[1, 3, 640, 640]),
        port("/postprocessor/Expand_output_0", &[-1, 2]),
    ];
    assert_eq!(extra_input_index(&ir, 0, "orig_target_sizes"), Some(1));
    assert_eq!(extra_input_index(&ir[..1], 0, "orig_target_sizes"), None);
    let ambiguous = [
        port("a", &[1, 2]),
        port("images", &[1, 3, 640, 640]),
        port("b", &[1, 2]),
    ];
    assert_eq!(extra_input_index(&ambiguous, 1, "orig_target_sizes"), None);
    let not_2d = [
        port("images", &[1, 3, 640, 640]),
        port("mask", &[1, 1, 640, 640]),
    ];
    assert_eq!(extra_input_index(&not_2d, 0, "orig_target_sizes"), None);
}

#[test]
fn half_conversion() {
    assert_eq!(f16_to_f32(0x0000), 0.0);
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xc000), -2.0);
    assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
    assert_eq!(f16_to_f32(0x7bff), 65504.0);
    assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8);
    assert!(f16_to_f32(0x7c00).is_infinite());
    assert!(f16_to_f32(0x7e00).is_nan());
}

#[test]
fn image_input_detection() {
    let p = |n: &str, s: &[i64]| PortSpec {
        name: n.into(),
        shape: s.to_vec(),
        elem: PortElem::F32,
    };
    assert_eq!(
        find_image_input(&[p("x", &[1, 2]), p("images", &[1, 3, 640, 640])]),
        Some(1)
    );
    assert_eq!(
        find_image_input(&[p("a", &[1, 2]), p("b", &[-1, 3, -1, -1])]),
        Some(1)
    );
    assert_eq!(find_image_input(&[p("a", &[1, 2])]), None);
}

#[test]
fn cache_dir_is_partitioned_by_device_class_and_precision() {
    let root = std::path::Path::new("cache");
    let cpu32 = ov_cache_dir(root, "CPU", "f32");
    let cpu16 = ov_cache_dir(root, "CPU", "f16");
    assert_eq!(cpu32, root.join("openvino-cpu-f32"));
    assert_eq!(cpu16, root.join("openvino-cpu-f16"));
    assert_ne!(cpu32, cpu16);
    // GPU.N share their plugin's CACHE_DIR; OpenVINO's GPU hash keys the card itself.
    assert_eq!(
        ov_cache_dir(root, "GPU.1", "f16"),
        root.join("openvino-gpu-f16")
    );
    assert_eq!(
        ov_cache_dir(root, "gpu", " F32 "),
        root.join("openvino-gpu-f32")
    );
    assert_ne!(
        ov_cache_dir(root, "GPU", "f16"),
        ov_cache_dir(root, "GPU", "f32")
    );
    assert_ne!(
        ov_cache_dir(root, "CPU", "f32"),
        ov_cache_dir(root, "GPU", "f32")
    );
    // Nothing in a precision string can leave the cache root.
    assert_eq!(
        ov_cache_dir(root, "CPU", "../x"),
        root.join("openvino-cpu-___x")
    );
    assert_eq!(
        ov_cache_dir(root, "CPU", ""),
        root.join("openvino-cpu-default")
    );
}

#[test]
fn legacy_blobs_are_pruned_and_nothing_else() {
    assert!(is_legacy_blob("4574847747418676496.blob"));
    assert!(!is_legacy_blob(".blob") && !is_legacy_blob("model.blob"));
    assert!(!is_legacy_blob("123.onnx") && !is_legacy_blob("123.blob.tmp"));
    let root = crate::test_dirs::TempDir::new("ovcache");
    std::fs::create_dir_all(root.join("openvino-cpu-f32")).unwrap();
    std::fs::create_dir_all(root.join("coreml")).unwrap();
    for f in [
        "123.blob",
        "openvino-cpu-f32/456.blob",
        "coreml/m.onnx",
        "notes.blob",
    ] {
        std::fs::write(root.join(f), b"x").unwrap();
    }
    prune_legacy_blobs(&root);
    assert!(!root.join("123.blob").exists());
    for f in ["openvino-cpu-f32/456.blob", "coreml/m.onnx", "notes.blob"] {
        assert!(root.join(f).exists(), "{f} removed");
    }
}

/// A real compile writes its blob into the model's own subfolder with `model.txt`; the next
/// compile of the same file hits it; a changed file gets a new subfolder (the old one, which
/// this process compiled into, is kept by the sweep and reported superseded); a `no_cache`
/// compile writes nothing. Needs `openvino/` and `models/IPcam-general.onnx` under
/// [`crate::test_dirs::fixture_root`]: `cargo test --lib -- --ignored backend::device::tests::real_compile`.
#[test]
#[ignore = "needs openvino/ and models/IPcam-general.onnx at the repo root"]
fn real_compile_caches_per_model() {
    use crate::storage::caches;
    let root = crate::test_dirs::fixture_root();
    let ov = root.join("openvino");
    let src = root.join("models").join("IPcam-general.onnx");
    assert!(ov.is_dir() && src.is_file(), "fixtures missing");
    let dir = crate::test_dirs::TempDir::new("ov-sub");
    let model = dir.join("cam.onnx");
    std::fs::copy(&src, &model).unwrap();
    let cache = dir.join("cache");
    let mut rt = super::super::Runtimes::new(&CoreOptions {
        cache_dir: Some(cache.clone()),
        intra_threads: 0,
        openvino_dir: Some(ov),
    });
    rt.require_any().unwrap();
    let cpu = super::super::spec::parse("openvino:cpu").unwrap();
    let req = |no_cache| LoadRequest {
        path: model.clone(),
        requested: "openvino:cpu".into(),
        gpu_precision: None,
        no_cache,
    };
    // (subfolder, blob count) under every `openvino-*` folder, and flat blobs (none).
    let layout = || {
        let mut subs = Vec::new();
        let mut flat = 0;
        for f in caches::cache_dirs(&cache) {
            for e in std::fs::read_dir(&f).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    let blobs = std::fs::read_dir(&p)
                        .unwrap()
                        .flatten()
                        .filter(|b| b.file_name().to_string_lossy().ends_with(".blob"))
                        .count();
                    subs.push((p, blobs));
                } else if p.extension().is_some_and(|x| x == "blob") {
                    flat += 1;
                }
            }
        }
        subs.sort();
        (subs, flat)
    };
    let ms = |rt: &mut super::super::Runtimes, no_cache| {
        rt.load(&cpu, &req(no_cache)).unwrap().info().compile_ms
    };
    let cold = ms(&mut rt, false);
    let (subs, flat) = layout();
    println!("cold compile {cold} ms: {subs:?}");
    assert_eq!(flat, 0);
    let [(sub, 1)] = subs.as_slice() else {
        panic!("{subs:?}")
    };
    let (canonical, key) = caches::model_identity(&model).unwrap();
    assert_eq!(
        sub.file_name().unwrap().to_string_lossy(),
        format!("cam-{key}")
    );
    assert_eq!(
        std::fs::read_to_string(sub.join(caches::MODEL_FILE))
            .unwrap()
            .trim(),
        canonical.to_str().unwrap()
    );
    let warm = ms(&mut rt, false);
    println!("warm compile {warm} ms");
    assert_eq!(layout().0, subs, "a hit adds nothing");
    // A no_cache compile writes nothing.
    let thrown = ms(&mut rt, true);
    println!("no_cache compile {thrown} ms");
    assert_eq!(layout().0, subs);
    // Retrained at the same path (a new modification time): a new subfolder.
    let f = std::fs::File::options().write(true).open(&model).unwrap();
    f.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(5))
        .unwrap();
    drop(f);
    let _ = ms(&mut rt, false);
    let (after, _) = layout();
    assert_eq!(after.len(), 2, "{after:?}");
    let mut out = Vec::new();
    caches::sweep_compiled(&cache, &[], std::time::SystemTime::now(), &mut out);
    assert!(
        out.is_empty(),
        "this process's subfolders are kept: {out:?}"
    );
    let folder = sub.parent().unwrap();
    let entries = caches::compiled_entries(folder);
    assert!(
        entries.iter().any(|u| &u.path == sub && u.superseded),
        "{entries:?}"
    );
    assert!(
        entries
            .iter()
            .any(|u| &u.path != sub && !u.superseded && u.bytes > 0)
    );
    drop(rt);
}
