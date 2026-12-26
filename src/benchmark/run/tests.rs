//! Tests of the parts of a run ([`super`]): the compile cache's status, the timings and a cancel.
//! The read-ahead loop has its tests in `src/benchmark/run_tests.rs`.

use super::*;

fn device(runtime: Runtime, actual: &str, spec: &str) -> crate::backend::device::DeviceInfo {
    crate::backend::device::DeviceInfo {
        actual: actual.into(),
        runtime,
        spec: spec.into(),
        ..Default::default()
    }
}

/// The cache status looks in the folder the compile writes to (`openvino-<class>-<prec>`,
/// `tensorrt`, `coreml`), not the root: a new blob there is a miss, an unchanged folder a
/// hit, one of another device or the root changes nothing, an empty one is unknown and a
/// runtime without a cache says so.
#[test]
fn cache_status_watches_the_compiles_own_folder() {
    let root = std::env::temp_dir().join(format!("bop-cache-{}", uuid::Uuid::new_v4()));
    let cpu = crate::backend::device::ov_cache_dir(&root, "CPU", "f32");
    let gpu = crate::backend::device::ov_cache_dir(&root, "GPU.1", "f16");
    std::fs::create_dir_all(&cpu).unwrap();
    std::fs::create_dir_all(&gpu).unwrap();
    let ov_cpu = device(Runtime::OpenVino, "CPU", "openvino:cpu");
    let ov_gpu = device(Runtime::OpenVino, "GPU.0", "openvino:gpu.0");
    // A model's subfolder with only its bookkeeping (made before the compile, markers): no
    // compiled file, so neither a miss nor a hit.
    let sub = cpu.join("m-0123456789abcdef");
    std::fs::create_dir_all(&sub).unwrap();
    let before = cache_files(&root);
    std::fs::write(sub.join(crate::storage::caches::MODEL_FILE), b"/m.onnx\n").unwrap();
    std::fs::write(sub.join(crate::storage::caches::LAST_USED_FILE), b"1\n").unwrap();
    std::fs::write(cpu.join(crate::storage::caches::LAST_USED_FILE), b"1\n").unwrap();
    assert!(cache_files(&root).is_empty());
    assert_eq!(
        cache_status(&before, &cache_files(&root), &ov_cpu),
        "unknown"
    );
    // Its blob is the compile's: a miss, then a hit.
    std::fs::write(sub.join("77.blob"), b"x").unwrap();
    assert_eq!(cache_status(&before, &cache_files(&root), &ov_cpu), "miss");
    let before = cache_files(&root);
    assert_eq!(cache_status(&before, &cache_files(&root), &ov_cpu), "hit");
    std::fs::remove_dir_all(&sub).unwrap();
    assert_eq!(
        cache_scope(&ov_gpu),
        Some(CacheScope::Prefix("openvino-gpu-".into()))
    );
    assert_eq!(
        cache_scope(&ov_cpu),
        Some(CacheScope::Prefix("openvino-cpu-".into()))
    );
    // An empty folder: caching off or failing.
    let before = cache_files(&root);
    assert_eq!(
        cache_status(&before, &cache_files(&root), &ov_cpu),
        "unknown"
    );
    // The first compile writes a blob into the subfolder: a miss (the old flat listing of
    // the root saw only the folders and called it a hit).
    let before = cache_files(&root);
    std::fs::write(cpu.join("123.blob"), b"x").unwrap();
    let after = cache_files(&root);
    assert!(after.contains(&Path::new(cpu.file_name().unwrap()).join("123.blob")));
    assert_eq!(cache_status(&before, &after, &ov_cpu), "miss");
    // Unchanged: a hit.
    let before = cache_files(&root);
    assert_eq!(cache_status(&before, &cache_files(&root), &ov_cpu), "hit");
    // A blob of another precision of the same class is this compile's (CPU's hash ignores
    // the precision; the folder is chosen by the plugin's hint at compile time).
    let bf16 = crate::backend::device::ov_cache_dir(&root, "CPU", "bf16");
    std::fs::create_dir_all(&bf16).unwrap();
    std::fs::write(bf16.join("456.blob"), b"x").unwrap();
    assert_eq!(cache_status(&before, &cache_files(&root), &ov_cpu), "miss");
    // Another device's folder or a file at the root are not (`GPU.1`'s folder is every
    // GPU's: the class).
    let before = cache_files(&root);
    std::fs::write(gpu.join("789.blob"), b"x").unwrap();
    std::fs::write(root.join("stray.blob"), b"x").unwrap();
    let after = cache_files(&root);
    assert_eq!(cache_status(&before, &after, &ov_cpu), "hit");
    assert_eq!(cache_status(&before, &after, &ov_gpu), "miss");
    // ORT: TensorRT engines and the CoreML cache (nested) in their folders; CPU / CUDA /
    // DirectML keep none.
    let trt = device(Runtime::Ort, "TensorRT", "ort:tensorrt");
    let coreml = device(Runtime::Ort, "CoreML", "ort:coreml");
    let before = cache_files(&root);
    assert_eq!(cache_status(&before, &before, &trt), "unknown");
    std::fs::create_dir_all(root.join("tensorrt")).unwrap();
    std::fs::write(root.join("tensorrt/engine.engine"), b"x").unwrap();
    std::fs::create_dir_all(root.join("coreml/key/model.mlmodelc")).unwrap();
    std::fs::write(root.join("coreml/key/model.mlmodelc/weights.bin"), b"x").unwrap();
    let after = cache_files(&root);
    assert_eq!(cache_status(&before, &after, &trt), "miss");
    assert_eq!(cache_status(&before, &after, &coreml), "miss");
    assert_eq!(cache_status(&after, &after, &coreml), "hit");
    assert_eq!(cache_status(&after, &after, &ov_cpu), "hit");
    for spec in ["ort:cpu", "ort:cuda", "ort:directml"] {
        let d = device(Runtime::Ort, "x", spec);
        assert_eq!(cache_status(&before, &after, &d), "none", "{spec}");
    }
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn timings_record_overall_and_by_bucket() {
    let mut t = Timings {
        samples: Default::default(),
        by_res: BTreeMap::new(),
        per_image: Vec::new(),
        eval_preds: Vec::new(),
        total_iters: 3,
        loop_time: Duration::ZERO,
        pipelined: false,
        routed: 0,
    };
    let sample = |stages: [f64; 4]| Sample {
        stages,
        predictions: Vec::new(),
        eval: Vec::new(),
        scene: Scene::Day,
        routed: false,
    };
    assert_eq!(t.record("sd", &sample([1.0, 2.0, 10.0, 0.5])), 13.5);
    assert_eq!(t.record("sd", &sample([1.0, 4.0, 20.0, 0.5])), 25.5);
    assert_eq!(t.record("fhd", &sample([3.0, 3.0, 30.0, 1.0])), 37.0);
    t.by_res.entry("sd").or_default().1 += 1;
    t.by_res.entry("fhd").or_default().1 += 1;
    let s = t.stage_stats();
    assert_eq!(s.infer, Stats::from_samples(&[10.0, 20.0, 30.0]));
    assert_eq!(s.total, Stats::from_samples(&[13.5, 25.5, 37.0]));
    let b = t.by_resolution();
    // Bucket order, empty buckets omitted.
    assert_eq!(
        b.iter().map(|b| b.bucket.as_str()).collect::<Vec<_>>(),
        ["sd", "fhd"]
    );
    assert_eq!(b[0].images, 1);
    assert_eq!(b[0].pre_p50, 3.0); // decode + preprocess, nearest rank of [3, 5]
    assert_eq!(b[0].infer_p50, 10.0);
    assert_eq!(b[0].total_p95, 25.5);
    assert_eq!(b[1].post_p50, 1.0);
}

#[test]
fn cancelled_is_detected_through_context() {
    let e = anyhow::Error::from(Cancelled).context("loading x");
    assert!(is_cancelled(&e));
    assert!(!is_cancelled(&anyhow::anyhow!("other")));
}
