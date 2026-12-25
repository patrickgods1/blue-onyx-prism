//! Tests of a compile's precision and of its cache ([`super`]): blobs of older versions.

use super::*;

/// N111: a trained RF-DETR has a name of its own, so its record says that it needs f32. The CPU
/// path takes [`needs_f32`] as it is, the GPU path through [`gpu_precision`].
#[test]
fn a_trained_rfdetr_needs_f32() {
    let ports = |names: &[&str]| -> Vec<PortSpec> {
        let port = |n: &&str| PortSpec {
            name: (*n).into(),
            shape: Vec::new(),
            elem: crate::model::PortElem::F32,
        };
        names.iter().map(port).collect()
    };
    let inputs = ports(&["pixel_values"]);
    let detr = ports(&["logits", "pred_boxes"]);
    let dir = crate::test_dirs::TempDir::new("precision");
    let trained = "NAMES: [cat]\nfamily: rfdetr\n";
    std::fs::write(dir.join("night.yaml"), trained).unwrap();
    std::fs::write(dir.join("rfdetr-base.yaml"), "NAMES: [cat]\n").unwrap();
    let needs = |file: &str, outputs| needs_f32(&dir.join(file), &inputs, outputs);
    assert!(needs("night.onnx", &detr));
    assert!(needs("rfdetr-large.onnx", &detr), "by name, as ever");
    assert!(!needs("rfdetr-base.onnx", &detr), "a stock model");
    assert!(!needs("mine.onnx", &detr), "no record");
    // The record of a model that was there before this YOLO.
    assert!(!needs("night.onnx", &ports(&["output0"])));
}

#[test]
fn the_configured_gpu_precision_wins() {
    assert_eq!(gpu_precision(None, true), "f32");
    assert_eq!(gpu_precision(None, false), "f16");
    assert_eq!(gpu_precision(Some(" "), true), "f32");
    assert_eq!(gpu_precision(Some("F16"), true), "f16");
    assert_eq!(gpu_precision(Some("f32"), false), "f32");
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
