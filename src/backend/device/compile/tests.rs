//! Tests of the compile cache ([`super`]): blobs of older versions.

use super::*;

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
