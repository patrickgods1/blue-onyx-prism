//! Tests of the hang marks ([`super`]): which devices count as the same one, and how long a mark
//! counts.

use super::*;
use crate::backend::detect::{CudaInfo, GpuAdapter, adapter_from_ids};
use std::sync::Arc;

fn dev(spec: &str) -> Device {
    device_of(spec).unwrap()
}

fn token() -> (Arc<dyn Any + Send + Sync>, Weak<dyn Any + Send + Sync>) {
    let t: Arc<dyn Any + Send + Sync> = Arc::new(());
    let w = Arc::downgrade(&t);
    (t, w)
}

fn nvidia(index: u32, ordinal: u32) -> GpuAdapter {
    let mut g = adapter_from_ids(index, detect::VENDOR_NVIDIA, 0x2504, Some("RTX"), 12288);
    g.cuda = Some(CudaInfo {
        ordinal,
        compute_capability: detect::ComputeCapability::new(8, 6),
    });
    g
}

fn windows(gpus: Vec<GpuAdapter>) -> HardwareInfo {
    HardwareInfo::new("windows", "x86_64", gpus)
}

/// `pairs` of specs on `hw`, both ways round.
fn check(hw: &HardwareInfo, pairs: &[(&str, &str, bool)]) {
    for (a, b, same) in pairs {
        assert_eq!(same_card(hw, &dev(a), &dev(b)), *same, "{a} and {b}");
        assert_eq!(same_card(hw, &dev(b), &dev(a)), *same, "{b} and {a}");
    }
}

/// Without detected adapters: runtime, kind and number.
#[test]
fn devices_are_compared_by_kind_and_number_when_no_adapter_is_known() {
    check(
        &HardwareInfo::default(),
        &[
            ("ort:cuda", "ort:cuda:0", true),
            ("ort:cuda:0", "ort:tensorrt", true),
            ("ort:cuda:1", "ort:tensorrt:1", true),
            ("ort:cuda:0", "ort:cuda:1", false),
            ("ort:cuda:0", "ort:directml:0", false),
            ("ort:directml", "ort:directml:0", true),
            ("ort:coreml", "ort:coreml", true),
            ("openvino:gpu", "openvino:gpu.0", true),
            ("openvino:gpu", "openvino:gpu.1", false),
            ("openvino:gpu", "openvino:npu", false),
            ("openvino:npu", "openvino:npu", true),
            ("openvino:gpu", "ort:directml", false),
            // A CPU is no GPU, whatever hangs.
            ("openvino:cpu", "openvino:cpu", false),
            ("ort:cpu", "openvino:cpu", false),
        ],
    );
}

/// With adapters: the card decides, never the raw numbers. The UHD is DXGI 0, the NVIDIA
/// cards are DXGI 1 and 3 but CUDA 1 and 0, the Arc is DXGI 2 and OpenVINO's `GPU.1`.
#[test]
fn runtimes_on_one_card_are_one_gpu() {
    let hw = windows(vec![
        adapter_from_ids(0, detect::VENDOR_INTEL, 0x3E92, Some("UHD 630"), 128),
        nvidia(1, 1),
        adapter_from_ids(2, detect::VENDOR_INTEL, 0x56A0, Some("Arc A770"), 16000),
        nvidia(3, 0),
    ]);
    check(
        &hw,
        &[
            ("ort:cuda", "ort:directml:3", true),
            ("ort:tensorrt:1", "ort:directml:1", true),
            ("ort:cuda:0", "ort:directml:0", false),
            ("ort:cuda:1", "ort:directml:3", false),
            ("openvino:gpu.1", "ort:directml:2", true),
            ("openvino:gpu", "ort:directml", true),
            ("openvino:gpu.1", "ort:directml:1", false),
            ("openvino:gpu", "openvino:gpu.0", true),
            ("openvino:gpu", "openvino:gpu.1", false),
            ("openvino:npu", "openvino:gpu", false),
        ],
    );
}

/// The documented limit: OpenVINO lists the NVIDIA card as `GPU.0`, so bare `openvino:gpu`
/// runs on `GPU.1`, which the adapter list does not know by that number.
#[test]
fn a_non_intel_gpu_0_hides_the_bare_gpu_from_gpu_1() {
    let hw = windows(vec![
        nvidia(0, 0),
        adapter_from_ids(1, detect::VENDOR_INTEL, 0x3E92, Some("UHD 630"), 128),
    ]);
    check(
        &hw,
        &[
            ("openvino:gpu", "openvino:gpu.0", true),
            ("openvino:gpu", "openvino:gpu.1", false),
            ("openvino:gpu.1", "openvino:gpu.1", true),
        ],
    );
    // No Intel GPU at all: by number.
    check(
        &windows(vec![nvidia(0, 0)]),
        &[("openvino:gpu", "openvino:gpu.0", true)],
    );
}

#[test]
fn a_mark_counts_from_its_instant_and_ends_with_its_token() {
    let h = Hangs::new();
    let t0 = Instant::now();
    let gpu = dev("ort:cuda:0");
    let (slow, weak) = token();
    h.mark("ort:cuda:0", t0, t0 + BLOCKED_AFTER, weak);
    assert_eq!(h.hung(&gpu, t0), None);
    assert_eq!(h.hung(&gpu, t0 + BLOCKED_AFTER / 2), None);
    let later = t0 + BLOCKED_AFTER;
    assert_eq!(
        h.hung(&gpu, later),
        Some(Calls {
            blocked: 1,
            longest: BLOCKED_AFTER
        })
    );
    // A second call, known to hang: counts at once, beside the first.
    let (known, weak) = token();
    h.mark("ort:cuda", t0 + BLOCKED_AFTER / 2, t0, weak);
    assert_eq!(h.hung(&gpu, t0).map(|c| c.blocked), Some(1));
    assert_eq!(
        h.hung(&gpu, later),
        Some(Calls {
            blocked: 2,
            longest: BLOCKED_AFTER
        })
    );
    assert_eq!(h.hung(&dev("ort:cuda:1"), later), None);
    drop(slow);
    assert_eq!(
        h.hung(&gpu, later),
        Some(Calls {
            blocked: 1,
            longest: BLOCKED_AFTER / 2
        })
    );
    drop(known);
    assert_eq!(h.hung(&gpu, later), None);
    assert!(h.0.lock().unwrap().is_empty(), "ended marks are not kept");
}

#[test]
fn a_cpu_is_never_hung() {
    let h = Hangs::new();
    let t0 = Instant::now();
    let (_alive, weak) = token();
    h.mark("openvino:cpu", t0, t0, weak.clone());
    h.mark("ort:cuda:0", t0, t0, weak);
    assert_eq!(h.hung(&dev("openvino:cpu"), t0), None);
    assert_eq!(h.hung(&dev("ort:cpu"), t0), None);
    assert!(h.hung(&dev("ort:cuda:0"), t0).is_some());
}

#[test]
fn a_text_without_a_device_marks_nothing() {
    let h = Hangs::new();
    let t0 = Instant::now();
    let (_alive, weak) = token();
    h.mark("auto", t0, t0, weak.clone());
    h.mark("", t0, t0, weak);
    assert!(h.0.lock().unwrap().is_empty());
}
