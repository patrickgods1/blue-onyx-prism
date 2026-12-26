//! Tests of what a machine can train ([`super`]): GPUs and drivers, the choice of a GPU, the sizes
//! that fit, Apple silicon, and that the by-hand scripts are in every package.

use super::*;
use crate::backend::detect::{CudaInfo, GpuAdapter, apple_gpu};

fn nvidia(name: &str, cc: (u32, u32), vram_mb: u64, ordinal: u32) -> GpuAdapter {
    GpuAdapter {
        vendor: GpuVendor::Nvidia,
        name: name.into(),
        vram_mb,
        index: ordinal,
        discrete: true,
        cuda: Some(CudaInfo {
            ordinal,
            compute_capability: ComputeCapability::new(cc.0, cc.1),
        }),
    }
}

fn intel_igpu() -> GpuAdapter {
    GpuAdapter {
        vendor: GpuVendor::Intel,
        name: "Intel(R) UHD Graphics 630".into(),
        vram_mb: 0,
        index: 0,
        discrete: false,
        cuda: None,
    }
}

fn lane(c: &Capability) -> Option<TrainLane> {
    c.accelerator.as_ref().map(Accelerator::lane)
}

#[test]
fn kernel_tables_follow_major_compatibility() {
    let cc = ComputeCapability::new;
    assert!(has_kernels(CU126_LINUX, cc(6, 1)), "sm_60 runs on 6.1");
    assert!(has_kernels(CU126_LINUX, cc(8, 9)), "sm_86 runs on Ada");
    assert!(!has_kernels(CU126_LINUX, cc(12, 0)));
    assert!(has_kernels(CU130, cc(12, 0)));
    assert!(!has_kernels(CU130, cc(6, 1)));
    assert!(!has_kernels(CU130, cc(11, 0)));
}

#[test]
fn pascal_on_windows_uses_the_cuda_12_build() {
    let hw = HardwareInfo::new(
        "windows",
        "x86_64",
        vec![
            intel_igpu(),
            nvidia("NVIDIA GeForce GTX 1070", (6, 1), 8192, 0),
        ],
    )
    .with_cuda_driver(12, 8);
    let c = capability(&hw, Some(16.0));
    assert!(c.available, "{c:?}");
    assert_eq!(lane(&c), Some(TrainLane::Cu126));
    assert_eq!(c.accelerator.as_ref().unwrap().device_arg(), "cuda:0");
    let t = c.accelerator.as_ref().unwrap().torch_backend();
    assert!(t.starts_with("CUDA cuda:0 ("), "{t}");
    for f in &c.families {
        assert!(f.available, "{f:?}");
    }
    // 8 GB: YOLO26 n..l fit, RF-DETR large too at a small batch.
    let y = c.family(TrainFamily::Yolo26).unwrap();
    assert!(y.sizes.iter().all(|s| s.fits), "{y:?}");
    assert_eq!(y.sizes[1].suggested_batch, Some(16));
}

#[test]
fn blackwell_needs_a_cuda_13_driver() {
    let gpu = || vec![nvidia("NVIDIA GeForce RTX 5070", (12, 0), 12288, 0)];
    let old = capability(
        &HardwareInfo::new("linux", "x86_64", gpu()).with_cuda_driver(12, 8),
        None,
    );
    assert!(!old.available);
    assert!(
        old.reasons.iter().any(|r| r.contains("CUDA 13 driver")),
        "{:?}",
        old.reasons
    );
    assert!(old.reasons.iter().any(|r| r.contains("train_model.py")));
    assert!(old.reasons.iter().any(|r| r.contains("--allow-cpu")));
    let new = capability(
        &HardwareInfo::new("linux", "x86_64", gpu()).with_cuda_driver(13, 0),
        None,
    );
    assert_eq!(lane(&new), Some(TrainLane::Cu130));
}

#[test]
fn old_or_unknown_gpus_explain_why() {
    let maxwell = HardwareInfo::new(
        "windows",
        "x86_64",
        vec![nvidia("GTX 960", (5, 2), 4096, 0)],
    )
    .with_cuda_driver(12, 4);
    let c = capability(&maxwell, None);
    assert!(!c.available);
    assert!(c.reasons[0].contains("older than 6.1"), "{:?}", c.reasons);
    let no_driver = HardwareInfo::new(
        "linux",
        "x86_64",
        vec![nvidia("RTX 3060", (8, 6), 12288, 0)],
    );
    assert!(capability(&no_driver, None).reasons[0].contains("driver"));
    let old_driver = HardwareInfo::new(
        "linux",
        "x86_64",
        vec![nvidia("RTX 3060", (8, 6), 12288, 0)],
    )
    .with_cuda_driver(11, 8);
    assert!(capability(&old_driver, None).reasons[0].contains("CUDA 12 driver"));
    let intel = HardwareInfo::new("windows", "x86_64", vec![intel_igpu()]);
    let c = capability(&intel, Some(16.0));
    assert!(!c.available);
    assert!(c.reasons[0].contains("no NVIDIA GPU"), "{:?}", c.reasons);
    assert!(
        c.families
            .iter()
            .all(|f| !f.available && f.sizes.iter().all(|s| !s.fits))
    );
    let arm = HardwareInfo::new("linux", "aarch64", vec![nvidia("Orin", (8, 7), 8192, 0)])
        .with_cuda_driver(12, 6);
    assert!(capability(&arm, None).reasons[0].contains("x86_64 only"));
}

#[test]
fn the_largest_qualifying_gpu_wins() {
    let hw = HardwareInfo::new(
        "linux",
        "x86_64",
        vec![
            nvidia("GTX 1060", (6, 1), 6144, 0),
            nvidia("RTX 3090", (8, 6), 24576, 1),
            nvidia("GTX 750", (5, 0), 2048, 2),
        ],
    )
    .with_cuda_driver(12, 6);
    let c = capability(&hw, None);
    match c.accelerator.as_ref().unwrap() {
        Accelerator::Cuda { ordinal, name, .. } => {
            assert_eq!((*ordinal, name.as_str()), (1, "RTX 3090"));
        }
        other => panic!("{other:?}"),
    }
    assert!(c.reasons.iter().any(|r| r.contains("GTX 750")));
}

/// A GTX 1060 (6 GB, cu126), an RTX 5090 (32 GB, Blackwell: cu130), an RTX 3090 (24 GB,
/// cu126) and a Maxwell card PyTorch cannot run on, on a CUDA 13 driver.
fn three_gpus() -> HardwareInfo {
    HardwareInfo::new(
        "windows",
        "x86_64",
        vec![
            intel_igpu(),
            nvidia("NVIDIA GeForce GTX 1060", (6, 1), 6144, 0),
            nvidia("NVIDIA GeForce RTX 5090", (12, 0), 32768, 1),
            nvidia("NVIDIA GeForce GTX 750", (5, 0), 2048, 2),
            nvidia("NVIDIA GeForce RTX 3090", (8, 6), 24576, 3),
        ],
    )
    .with_cuda_driver(13, 0)
}

fn ordinals(v: &[Accelerator]) -> Vec<(String, TrainLane)> {
    v.iter().map(|a| (a.device_arg(), a.lane())).collect()
}

#[test]
fn every_qualifying_gpu_is_an_option_most_vram_first() {
    let c = capability(&three_gpus(), Some(32.0));
    assert_eq!(
        ordinals(&c.cuda_options),
        [
            ("cuda:1".to_string(), TrainLane::Cu130),
            ("cuda:3".to_string(), TrainLane::Cu126),
            ("cuda:0".to_string(), TrainLane::Cu126),
        ]
    );
    assert!(c.has_gpu_choice());
    // The automatic pick is unchanged: the first option, the most VRAM.
    assert_eq!(c.accelerator.as_ref(), c.cuda_options.first());
    assert_eq!(c.accelerator.as_ref().unwrap().device_arg(), "cuda:1");
    // Only the unqualified card is a reason (no by-hand note: training is available).
    assert_eq!(c.reasons.len(), 1, "{:?}", c.reasons);
    assert!(
        c.reasons[0].starts_with("NVIDIA GeForce GTX 750: compute capability 5.0"),
        "{:?}",
        c.reasons
    );
    let v = serde_json::to_value(&c).unwrap();
    assert_eq!(v["cuda_options"].as_array().unwrap().len(), 3);
    assert_eq!(v["cuda_options"][1]["ordinal"], 3);
    assert_eq!(v["cuda_options"][1]["lane"], "cu126");
    assert!(v.get("passed_over").is_none());
    assert_eq!(
        c.cuda_options[1].choice_label(),
        "NVIDIA GeForce RTX 3090 (cuda:3, 24 GB, PyTorch cu126)"
    );
    // On a CUDA 12 driver the Blackwell card drops out with its reason; equal VRAM keeps
    // the driver's order.
    let mut hw = three_gpus().with_cuda_driver(12, 8);
    hw.gpus[4].vram_mb = 6144;
    let c = capability(&hw, None);
    assert_eq!(
        ordinals(&c.cuda_options),
        [
            ("cuda:0".to_string(), TrainLane::Cu126),
            ("cuda:3".to_string(), TrainLane::Cu126),
        ]
    );
    assert!(
        c.reasons
            .iter()
            .any(|r| r.contains("RTX 5090") && r.contains("CUDA 13 driver"))
    );
    // One GPU, Apple silicon, none: nothing to choose.
    let one = HardwareInfo::new(
        "linux",
        "x86_64",
        vec![nvidia("RTX 3060", (8, 6), 12288, 0)],
    )
    .with_cuda_driver(12, 6);
    let c = capability(&one, None);
    assert_eq!(c.cuda_options.len(), 1);
    assert!(!c.has_gpu_choice());
    let mac = capability(
        &HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]),
        Some(16.0),
    );
    assert!(mac.cuda_options.is_empty() && !mac.has_gpu_choice());
    let none = capability(&HardwareInfo::new("linux", "x86_64", vec![]), None);
    assert!(none.cuda_options.is_empty());
}

#[test]
fn a_chosen_gpu_resolves_to_its_accelerator_or_says_why_not() {
    let c = capability(&three_gpus(), Some(32.0));
    // Automatic.
    for g in [None, Some(""), Some(" auto ")] {
        assert_eq!(c.resolve_gpu(g).unwrap(), c.accelerator, "{g:?}");
    }
    // A usable one, as typed.
    let a = c.resolve_gpu(Some(" CUDA:3 ")).unwrap().unwrap();
    assert_eq!(
        (a.device_arg(), a.lane()),
        ("cuda:3".into(), TrainLane::Cu126)
    );
    // Its capability: the families re-estimated for 6 GB instead of 32 GB.
    let small = c.for_gpu(Some("cuda:0")).unwrap();
    assert_eq!(small.accelerator.as_ref().unwrap().device_arg(), "cuda:0");
    assert_eq!(small.cuda_options, c.cuda_options);
    let batch = |c: &Capability| {
        c.family(TrainFamily::Rfdetr)
            .unwrap()
            .sizes
            .iter()
            .map(|s| s.suggested_batch)
            .collect::<Vec<_>>()
    };
    assert_ne!(batch(&small), batch(&c));
    assert_eq!(c.for_gpu(None).unwrap(), c);
    // Passed over: the reason and the usable ones.
    let e = c.resolve_gpu(Some("cuda:2")).unwrap_err().to_string();
    assert!(e.contains("GTX 750") && e.contains("older than 6.1"), "{e}");
    assert!(e.contains("usable: NVIDIA GeForce RTX 5090 (cuda:1"), "{e}");
    assert!(e.contains("cuda:3") && e.contains("cuda:0"), "{e}");
    // Unknown and malformed.
    let e = c.resolve_gpu(Some("cuda:7")).unwrap_err().to_string();
    assert!(
        e.contains("no such CUDA device") && e.contains("cuda:1"),
        "{e}"
    );
    for bad in ["gpu1", "cuda", "cuda:x", "1"] {
        let e = c.resolve_gpu(Some(bad)).unwrap_err().to_string();
        assert!(e.contains("is not cuda:N"), "{bad}: {e}");
    }
    let e = c.resolve_gpu(Some("mps")).unwrap_err().to_string();
    assert!(e.contains("Apple silicon only"), "{e}");
    // A Mac: mps or automatic only.
    let mac = capability(
        &HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]),
        Some(16.0),
    );
    assert_eq!(mac.resolve_gpu(Some("MPS")).unwrap(), mac.accelerator);
    let e = mac.resolve_gpu(Some("cuda:0")).unwrap_err().to_string();
    assert!(
        e.contains("Metal (Apple M1") && e.contains("no GPU to choose"),
        "{e}"
    );
    // No GPU: a choice names why.
    let none = capability(&HardwareInfo::new("linux", "x86_64", vec![]), None);
    assert_eq!(none.resolve_gpu(None).unwrap(), None);
    let e = none.resolve_gpu(Some("cuda:0")).unwrap_err().to_string();
    assert!(e.contains("not available"), "{e}");
}

#[test]
fn small_cards_hide_the_sizes_that_cannot_fit() {
    let hw = HardwareInfo::new(
        "windows",
        "x86_64",
        vec![nvidia("GTX 1050", (6, 1), 2048, 0)],
    )
    .with_cuda_driver(12, 4);
    let c = capability(&hw, None);
    let rf = c.family(TrainFamily::Rfdetr).unwrap();
    let large = rf.sizes.iter().find(|s| s.size == "large").unwrap();
    assert!(!large.fits);
    assert!(large.why.as_deref().unwrap().contains("batch 1"));
    let yolo = c.family(TrainFamily::Yolo26).unwrap();
    assert!(yolo.sizes[0].fits);
}

/// A machine with one NVIDIA card of `vram` MB.
fn card(vram: u64) -> Capability {
    let gpu = nvidia("RTX 2080 Ti", (7, 5), vram, 0);
    let hw = HardwareInfo::new("linux", "x86_64", vec![gpu]).with_cuda_driver(12, 6);
    capability(&hw, None)
}

/// The batch `c` suggests for RF-DETR nano after a run there peaked at `peak_mb` with 8 images.
fn after_8_images(mut c: Capability, peak_mb: f64) -> Option<u32> {
    c.apply_measured(&[MeasuredPeak {
        family: TrainFamily::Rfdetr,
        size: "nano".into(),
        imgsz: TrainFamily::Rfdetr.default_imgsz("nano"),
        multi_scale: true,
        device: c.accelerator.as_ref().unwrap().describe(),
        batch: 8,
        peak_mb,
        finished: true,
    }]);
    let nano = &c.family(TrainFamily::Rfdetr).unwrap().sizes[0];
    assert_eq!((nano.size, nano.measured), ("nano", true));
    nano.suggested_batch
}

/// The suggestion from a measured peak counts what PyTorch's peak leaves out (the CUDA context) and
/// the fixed part of this kind of GPU: RF-DETR nano peaked at 5800 MB with 8 images, so 16 need
/// 1000 + 16 x 650 = 11400 MB, more than an 11 GB card has.
#[test]
fn a_measured_cuda_peak_does_not_suggest_a_batch_that_runs_out_of_memory() {
    let on = |vram: u64| after_8_images(card(vram), 5800.0);
    assert_eq!(on(11264), Some(8));
    // 11400 MB are 90% of 12667 MB.
    assert_eq!((on(12666), on(12667)), (Some(8), Some(16)));
}

/// The 10% kept free are for batches nobody tried: one that trained on this card stays the
/// suggestion while its peak and the CUDA context (400 MB) fit the whole card.
#[test]
fn a_batch_that_trained_here_is_not_lowered_while_it_fits() {
    let on = |peak: f64| after_8_images(card(8192), peak);
    assert_eq!((on(7300.0), on(7792.0)), (Some(8), Some(8)));
    assert_eq!(on(7793.0), Some(4));
}

/// On Apple silicon the measured peak is all there is: 16 images need 1500 + 2 x (5660 - 1500) =
/// 9820 MB of the 9830 MB a 16 GB Mac has for it. A CUDA context on top would not fit.
#[test]
fn a_measured_peak_on_a_mac_has_no_cuda_context_on_top() {
    let mac = || {
        let hw = HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]);
        capability(&hw, Some(16.0))
    };
    assert_eq!(after_8_images(mac(), 5660.0), Some(16));
    assert_eq!(after_8_images(mac(), 5670.0), Some(8));
}

#[test]
fn apple_silicon_trains_what_passed_the_mps_smoke_test() {
    let hw = HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]);
    let c = capability(&hw, Some(16.0));
    assert!(c.available);
    assert_eq!(lane(&c), Some(TrainLane::Mps));
    assert_eq!(c.accelerator.as_ref().unwrap().device_arg(), "mps");
    let t = c.accelerator.as_ref().unwrap().torch_backend();
    assert!(t.starts_with("Metal ("), "{t}");
    assert!(c.family(TrainFamily::Yolo26).unwrap().available);
    assert!(c.family(TrainFamily::Rfdetr).unwrap().available);
    assert!(c.family(TrainFamily::Rtdetrv2).unwrap().available);
    let d = c.family(TrainFamily::Dfine).unwrap();
    assert!(!d.available);
    assert!(d.why.as_deref().unwrap().contains("MPS"));
    assert!(c.summary().contains("Apple MPS"));
    let intel_mac = HardwareInfo::new("macos", "x86_64", vec![]);
    assert!(capability(&intel_mac, None).reasons[0].contains("Intel Macs"));
}

/// `BY_HAND` names these files: every way of installing the program must carry them.
#[test]
fn the_by_hand_scripts_ship_everywhere() {
    const FILES: [&str; 4] = [
        "train_model.py",
        "export_model.py",
        "autolabel.py",
        "requirements-model-train.txt",
    ];
    let places = [
        (
            "stage-archive.sh",
            include_str!("../../../packaging/release/stage-archive.sh"),
        ),
        ("Cargo.toml", include_str!("../../../Cargo.toml")),
        (
            "build-pkg.sh",
            include_str!("../../../packaging/macos/build-pkg.sh"),
        ),
        (
            "main.wxs",
            include_str!("../../../packaging/windows/main.wxs"),
        ),
    ];
    for (place, text) in places {
        for f in FILES {
            assert!(text.contains(f), "{place} does not ship {f}");
        }
    }
    let cargo = include_str!("../../../Cargo.toml");
    for f in FILES {
        assert!(
            cargo.contains(&format!(
                "\"scripts/{f}\", \"opt/blue-onyx-prism/scripts/\""
            )),
            "the deb does not ship {f}"
        );
        assert!(
            cargo.contains(&format!("dest = \"/opt/blue-onyx-prism/scripts/{f}\"")),
            "the rpm does not ship {f}"
        );
        assert!(BY_HAND.contains(f) || f == "autolabel.py", "{f}");
    }
}

/// A machine that cannot train says so in one sentence, and that another machine can do it; an
/// NVIDIA card the driver or its age keeps from training is not told that it is missing.
#[test]
fn a_machine_that_cannot_train_says_so() {
    assert_eq!(host_for_tests().no_training_note(), None);
    let without = [
        HardwareInfo::new("windows", "x86_64", vec![]),
        HardwareInfo::new("macos", "x86_64", vec![]),
    ];
    for hw in without {
        let note = capability(&hw, None).no_training_note().expect("a note");
        assert!(
            note.contains("cannot train") && note.contains("another machine"),
            "{note}"
        );
        assert!(note.contains("NVIDIA GPU or Apple silicon"), "{note}");
    }
    let mut hw = HardwareInfo::new(
        "windows",
        "x86_64",
        vec![nvidia("NVIDIA GeForce RTX 3060", (8, 6), 12 * 1024, 0)],
    );
    hw.cuda_driver = None;
    let note = capability(&hw, None).no_training_note().expect("a note");
    assert!(!note.contains("needs an NVIDIA GPU"), "{note}");
    assert!(
        note.contains("another machine") && note.contains("Train tab"),
        "{note}"
    );
}
