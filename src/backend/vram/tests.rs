//! Tests of the GPU memory readings ([`super`]): each source, how devices map to adapters, the
//! texts, the holds and the cards a test sets.

use super::*;
use crate::backend::detect::{ComputeCapability, CudaInfo, adapter_from_ids};

fn reading(free_mb: u64, total_mb: u64, kind: MemoryKind) -> VramReading {
    VramReading {
        index: 0,
        name: "NVIDIA GeForce GTX 1070 Ti".into(),
        vendor: GpuVendor::Nvidia,
        kind,
        total_mb,
        free_mb,
        source: Source::Nvml,
    }
}

fn nvidia(index: u32, ordinal: u32) -> GpuAdapter {
    let mut g = adapter_from_ids(index, detect::VENDOR_NVIDIA, 0x1B82, Some("GTX"), 8192);
    g.cuda = Some(CudaInfo {
        ordinal,
        compute_capability: ComputeCapability::new(6, 1),
    });
    g
}

#[test]
fn nvml_bytes_and_bus_ids() {
    assert_eq!(from_nvml(8 * 1024 * MIB, 3 * 1024 * MIB + 5), (8192, 3072));
    // A free figure above the total (never seen) is capped.
    assert_eq!(from_nvml(MIB * 10, MIB * 20), (10, 10));
    let p = PciAddress::parse("0000:01:00.0").unwrap();
    assert_eq!(nvml_bus_id(p), "00000000:01:00.0");
    assert_eq!(
        PciAddress::parse(&nvml_bus_id(p)),
        Some(p),
        "NVML's own format parses back"
    );
}

#[test]
fn dxgi_dedicated_and_shared() {
    let gib = 1024 * MIB;
    // A discrete card: the dedicated memory is the total, free = budget - usage.
    let m = DxgiMemory {
        dedicated: 8 * gib,
        local: Segment {
            budget: 7 * gib,
            usage: 2 * gib,
        },
        non_local: Segment {
            budget: 16 * gib,
            usage: 0,
        },
    };
    assert_eq!(
        from_dxgi(&m, false),
        Some((MemoryKind::Dedicated, 8192, 5120))
    );
    // A budget above the card (never trusted) is capped at the card.
    let big = DxgiMemory {
        local: Segment {
            budget: 9 * gib,
            usage: 0,
        },
        ..m
    };
    assert_eq!(from_dxgi(&big, false).unwrap().2, 8192);
    // UHD 630: 128 MB carve-out, the shared pool in the local group (UMA).
    let igpu = DxgiMemory {
        dedicated: 128 * MIB,
        local: Segment {
            budget: 8 * gib,
            usage: gib,
        },
        non_local: Segment::default(),
    };
    assert_eq!(
        from_dxgi(&igpu, true),
        Some((MemoryKind::Shared, 8192, 7168))
    );
    // ... or in the non-local group: the larger budget wins.
    let other = DxgiMemory {
        local: Segment {
            budget: 128 * MIB,
            usage: 0,
        },
        non_local: Segment {
            budget: 6 * gib,
            usage: 3 * gib,
        },
        ..igpu
    };
    assert_eq!(
        from_dxgi(&other, true),
        Some((MemoryKind::Shared, 6144, 3072))
    );
    // No budget at all: no reading.
    assert_eq!(from_dxgi(&DxgiMemory::default(), true), None);
    assert_eq!(
        from_dxgi(
            &DxgiMemory {
                dedicated: gib,
                ..DxgiMemory::default()
            },
            false
        ),
        None
    );
}

#[test]
fn sysfs_files() {
    assert_eq!(
        from_sysfs("17163091968\n", "1073741824\n"),
        Some((16368, 15344))
    );
    assert_eq!(from_sysfs("0", "0"), None);
    assert_eq!(from_sysfs("x", "1"), None);
    // Used above total (racing reads) is 0 free, not a wrap.
    assert_eq!(from_sysfs("1048576", "2097152"), Some((1, 0)));
    let dir = crate::test_dirs::TempDir::unmade("vram");
    let dev = dir.join("card1").join("device");
    std::fs::create_dir_all(&dev).unwrap();
    std::fs::write(dev.join("mem_info_vram_total"), "8589934592\n").unwrap();
    std::fs::write(dev.join("mem_info_vram_used"), "536870912\n").unwrap();
    assert_eq!(sysfs_in(&dir, 1), Some((8192, 7680)));
    assert_eq!(sysfs_in(&dir, 0), None);
}

#[test]
fn sources_per_platform_and_vendor() {
    let nv = nvidia(0, 0);
    let intel = adapter_from_ids(1, detect::VENDOR_INTEL, 0x3E92, Some("UHD 630"), 128);
    let amd = adapter_from_ids(2, detect::VENDOR_AMD, 0x73BF, Some("RX 6800"), 16368);
    assert_eq!(
        sources_for("windows", &nv),
        [Source::Nvml, Source::Dxgi],
        "NVML first, DXGI when it cannot be loaded"
    );
    assert_eq!(sources_for("linux", &nv), [Source::Nvml]);
    assert_eq!(sources_for("windows", &intel), [Source::Dxgi]);
    assert!(sources_for("linux", &intel).is_empty(), "no guess");
    assert_eq!(sources_for("linux", &amd), [Source::Sysfs]);
    assert_eq!(sources_for("windows", &amd), [Source::Dxgi]);
    assert!(sources_for("macos", &detect::apple_gpu("Apple M1")).is_empty());
}

#[test]
fn devices_map_to_adapters() {
    let uhd = adapter_from_ids(0, detect::VENDOR_INTEL, 0x3E92, Some("UHD 630"), 128);
    let arc = adapter_from_ids(2, detect::VENDOR_INTEL, 0x56A0, Some("Arc A770"), 16000);
    let hw = HardwareInfo::new(
        "windows",
        "x86_64",
        vec![uhd, nvidia(1, 0), arc, nvidia(3, 1)],
    );
    let dev = |s: &str| match crate::backend::spec::parse(s).unwrap() {
        crate::backend::spec::DeviceSpec::Device(d) => d,
        crate::backend::spec::DeviceSpec::Auto => unreachable!(),
    };
    assert_eq!(adapter_for(&hw, &dev("ort:cuda")), Some(1));
    assert_eq!(adapter_for(&hw, &dev("ort:cuda:1")), Some(3));
    assert_eq!(adapter_for(&hw, &dev("ort:tensorrt:1")), Some(3));
    assert_eq!(adapter_for(&hw, &dev("ort:cuda:2")), None);
    assert_eq!(adapter_for(&hw, &dev("ort:directml:2")), Some(2));
    assert_eq!(adapter_for(&hw, &dev("ort:directml:7")), None);
    // OpenVINO: GPU.0 is the integrated GPU, GPU.1 the Arc.
    assert_eq!(adapter_for(&hw, &dev("openvino:gpu")), Some(0));
    assert_eq!(adapter_for(&hw, &dev("openvino:gpu.1")), Some(2));
    assert_eq!(adapter_for(&hw, &dev("openvino:gpu.2")), None);
    for none in ["openvino:cpu", "ort:cpu", "ort:coreml", "openvino:npu"] {
        assert_eq!(adapter_for(&hw, &dev(none)), None, "{none}");
    }
    assert_eq!(adapter_for_cuda(&hw, 0), Some(1));
}

#[test]
fn texts_and_the_load_line() {
    let before = reading(7270, 8192, MemoryKind::Dedicated);
    let after = reading(6758, 8192, MemoryKind::Dedicated);
    assert_eq!(before.text(), "7.1 GB free of 8.0 GB");
    assert_eq!(before.used_mb(), 922);
    assert_eq!(
        load_line("IPcam-general", "ort:cuda:0", Some(&before), Some(&after)).unwrap(),
        "model IPcam-general on ort:cuda:0: GPU memory 7.1 GB free of 8.0 GB before loading, \
             6.6 GB free after (about 0.5 GB taken; NVIDIA GeForce GTX 1070 Ti, nvml)"
    );
    // Free rose during the load: 0 taken, not a wrap.
    assert_eq!(taken_mb(Some(&after), Some(&before)), Some(0));
    let line = load_line(
        "m",
        "openvino:gpu",
        None,
        Some(&reading(3000, 8000, MemoryKind::Shared)),
    )
    .unwrap();
    assert!(
        line.contains("GPU shared memory unknown before loading, 2.9 GB free after ("),
        "{line}"
    );
    assert_eq!(load_line("m", "ort:cuda", None, None), None);
    assert_eq!(
        reading(3000, 8000, MemoryKind::Shared).text(),
        "2.9 GB of the 7.8 GB shared-memory budget free"
    );
    let json = serde_json::to_value(&before).unwrap();
    assert_eq!(json["kind"], "dedicated");
    assert_eq!(json["source"], "nvml");
    assert_eq!(json["freeMb"], 7270);
    assert_eq!(json["vendor"], "NVIDIA");
}

#[test]
fn job_warning_only_when_the_card_is_short() {
    let need = JobNeed {
        what: "this training run".into(),
        need_mb: 5000,
        detail: "YOLO26 s, batch 16 at 640 px".into(),
        smaller: "a smaller size or batch".into(),
    };
    let hold = |model: &str, mb| Holder {
        model: model.into(),
        device: "ort:cuda:0".into(),
        adapter: 0,
        held_mb: mb,
    };
    // Unknown free memory: no warning, not a guess.
    assert_eq!(job_warning(&need, None, &[]), None);
    // Enough free.
    let fine = reading(6000, 8192, MemoryKind::Dedicated);
    assert_eq!(
        job_warning(&need, Some(&fine), &[hold("a", Some(500))]),
        None
    );
    let short = reading(2048, 8192, MemoryKind::Dedicated);
    let w = job_warning(
        &need,
        Some(&short),
        &[hold("IPcam-general", Some(600)), hold("yolo26s", None)],
    )
    .unwrap();
    assert!(
        w.starts_with(
            "NVIDIA GeForce GTX 1070 Ti has 2.0 GB free of 8.0 GB and this training run needs \
                 about 4.9 GB (YOLO26 s, batch 16 at 640 px)"
        ),
        "{w}"
    );
    assert!(
        w.contains("loaded on it: IPcam-general (ort:cuda:0, about 0.6 GB), yolo26s (ort:cuda:0)."),
        "{w}"
    );
    assert!(w.ends_with("or choose a smaller size or batch."), "{w}");
    let alone = job_warning(&need, Some(&short), &[]).unwrap();
    assert!(alone.contains("other programs hold the rest"), "{alone}");
}

#[test]
fn holds_register_until_dropped() {
    let h = hold(Holder {
        model: "vram-test-model".into(),
        device: "ort:cuda:5".into(),
        adapter: 905,
        held_mb: Some(10),
    });
    assert_eq!(holders_on(905).len(), 1);
    assert_eq!(holders_on(905)[0].model, "vram-test-model");
    drop(h);
    assert!(holders_on(905).is_empty());
}

/// Tests see no card unless they set one, whatever this machine's GPU holds.
#[test]
fn tests_read_only_the_cards_they_set() {
    let need = JobNeed {
        what: "this test run".into(),
        need_mb: 4096,
        detail: "a test".into(),
        smaller: "less".into(),
    };
    assert!(readings().is_empty());
    assert_eq!(reading_now(0), None);
    assert_eq!(check_cuda_job(0, &need), None);
    let short = test_cards::set(vec![test_cards::Card {
        cuda_ordinal: Some(0),
        reading: reading(1024, 8192, MemoryKind::Dedicated),
        holders: vec![],
    }]);
    assert_eq!(readings().len(), 1);
    assert_eq!(reading_now(0).map(|r| r.free_mb), Some(1024));
    let w = check_cuda_job(0, &need).expect("short of memory");
    assert!(w.contains("may run out of GPU memory"), "{w}");
    assert_eq!(check_cuda_job(1, &need), None, "another CUDA device");
    drop(short);
    assert_eq!(check_cuda_job(0, &need), None, "back to no card");
}

#[test]
fn session_limit_round_trips() {
    set_ort_session_limit_mb(Some(1536));
    assert_eq!(ort_session_limit_mb(), Some(1536));
    set_ort_session_limit_mb(None);
    assert_eq!(ort_session_limit_mb(), None);
    set_ort_session_limit_mb(Some(0));
    assert_eq!(ort_session_limit_mb(), None);
}

#[test]
fn readings_on_this_machine_never_panic_and_are_consistent() {
    let _live = test_cards::live();
    let all = readings();
    for r in &all {
        assert!(r.free_mb <= r.total_mb, "{r:?}");
    }
    // The cache answers again within MAX_AGE.
    assert_eq!(readings().len(), all.len());
    #[cfg(target_os = "macos")]
    assert!(all.is_empty(), "unified memory: no reading on macOS");
}
