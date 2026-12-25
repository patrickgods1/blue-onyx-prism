//! Tests of the environment line, the GPU choices and the large downloads they lead to ([`super`]).

use super::super::import_autolabel::large_downloads;
use super::super::tests::mac;
use super::*;
use crate::backend::detect::{ComputeCapability, CudaInfo, GpuAdapter, GpuVendor, HardwareInfo};
use crate::training::capability::capability;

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

/// An RTX 5090 (cu130, the automatic pick) and two cu126 cards, on a CUDA 13 driver.
fn two_lanes() -> Capability {
    capability(
        &HardwareInfo::new(
            "windows",
            "x86_64",
            vec![
                nvidia("RTX 5090", (12, 0), 32768, 0),
                nvidia("RTX 3090", (8, 6), 24576, 1),
                nvidia("GTX 1060", (6, 1), 6144, 2),
            ],
        )
        .with_cuda_driver(13, 0),
        Some(32.0),
    )
}

fn paths(root: &std::path::Path) -> TrainPaths {
    TrainPaths::new(root, root.join("models"))
}

#[test]
fn env_view_without_an_accelerator_offers_nothing() {
    let root = crate::test_dirs::TempDir::new("train-view-env-none");
    let cap = capability(&HardwareInfo::new("linux", "x86_64", vec![]), None);
    let v = env_view(&cap, &paths(&root), Platform::current());
    assert!(!v.ready);
    assert_eq!(v.note, "not available on this machine");
    assert_eq!(v.download, "");
    assert!(v.gpu_choices.is_empty());
    assert_eq!(v.other_env, None);
    assert_eq!(
        large_downloads(&cap, false, &EnvView::default(), &paths(&root)),
        (None, None)
    );
}

#[test]
fn env_view_names_the_download_and_the_other_lanes() {
    let root = crate::test_dirs::TempDir::new("train-view-env-lanes");
    let p = paths(&root);
    let cap = two_lanes();
    let v = env_view(&cap, &p, Platform::current());
    let auto = cap.accelerator.as_ref().unwrap().lane();
    let (dl, disk) = auto.estimate();
    assert!(!v.ready);
    assert_eq!(
        v.note,
        format!(
            "not set up: the first run downloads about {} (PyTorch {} and the trainers, {} on \
                 disk under {})",
            catalog::format_size(dl),
            auto.as_str(),
            catalog::format_size(disk),
            p.export.tools.display()
        )
    );
    assert_eq!(
        v.download,
        format!(
            "the training environment (about {})",
            catalog::format_size(dl)
        )
    );
    let values: Vec<&str> = v.gpu_choices.iter().map(|g| g.value.as_str()).collect();
    assert_eq!(values, ["cuda:0", "cuda:1", "cuda:2"]);
    // Both cu126 cards share one entry; the automatic pick's lane is not listed.
    let other = cap.cuda_options[1].lane();
    assert_ne!(other, auto);
    assert_eq!(
        v.other_env.as_deref(),
        Some(
            format!(
                "PyTorch {}, about {}, for RTX 3090, GTX 1060",
                other.as_str(),
                catalog::format_size(other.estimate().0)
            )
            .as_str()
        )
    );
    // Large downloads allowed: no confirmation.
    assert_eq!(large_downloads(&cap, true, &v, &p), (None, None));
    // Not allowed: the import names the environment, the auto-label run the other GPU too.
    let (import, label) = large_downloads(&cap, false, &v, &p);
    assert!(import.unwrap().starts_with(&v.download));
    let label = label.unwrap();
    assert!(label.starts_with(&v.download), "{label}");
    assert!(
        label.contains("the training environment of another GPU if you choose it (PyTorch"),
        "{label}"
    );
}

#[test]
fn one_gpu_has_no_choices_and_no_other_lane() {
    let root = crate::test_dirs::TempDir::new("train-view-env-mac");
    let v = env_view(&mac(), &paths(&root), Platform::current());
    assert!(v.gpu_choices.is_empty());
    assert_eq!(v.other_env, None);
    assert!(v.note.starts_with("not set up: "), "{}", v.note);
}
