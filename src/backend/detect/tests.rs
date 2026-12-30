//! Tests of hardware detection ([`super`]): vendor and card names, the adapters put together, the
//! Linux sysfs tree, PCI addresses and the CUDA devices matched to adapters.

use super::*;
use std::path::Path;

#[test]
fn cuda_version_from_the_driver_encoding() {
    assert_eq!(CudaVersion::from_driver(12080).to_string(), "12.8");
    assert_eq!(CudaVersion::from_driver(13000).to_string(), "13.0");
    assert_eq!(CudaVersion::from_driver(11040), CudaVersion::new(11, 4));
    assert!(CudaVersion::new(11, 8) < CudaVersion::new(12, 0));
    assert_eq!(
        serde_json::to_string(
            &HardwareInfo::new("linux", "x86_64", vec![]).with_cuda_driver(12, 8)
        )
        .unwrap(),
        r#"{"gpus":[],"os":"linux","arch":"x86_64","cuda_driver":"12.8"}"#
    );
}

#[test]
fn vendor_mapping() {
    assert_eq!(GpuVendor::from_pci_id(0x10DE), GpuVendor::Nvidia);
    assert_eq!(GpuVendor::from_pci_id(0x8086), GpuVendor::Intel);
    assert_eq!(GpuVendor::from_pci_id(0x1002), GpuVendor::Amd);
    assert_eq!(GpuVendor::from_pci_id(0x5143), GpuVendor::Other(0x5143));
    assert_eq!(GpuVendor::Other(0x5143).to_string(), "vendor 0x5143");
    assert_eq!(
        serde_json::to_string(&GpuVendor::Nvidia).unwrap(),
        "\"NVIDIA\""
    );
}

#[test]
fn hex_ids_and_card_names() {
    assert_eq!(parse_hex_id("0x8086\n"), Some(0x8086));
    assert_eq!(parse_hex_id("10de"), Some(0x10DE));
    assert_eq!(parse_hex_id("0X1002"), Some(0x1002));
    assert_eq!(parse_hex_id(""), None);
    assert_eq!(parse_hex_id("0x"), None);
    assert_eq!(parse_hex_id("0xzz"), None);

    assert_eq!(drm_card_index("card0"), Some(0));
    assert_eq!(drm_card_index("card12"), Some(12));
    assert_eq!(drm_card_index("card0-HDMI-A-1"), None);
    assert_eq!(drm_card_index("card1-eDP-1"), None);
    assert_eq!(drm_card_index("renderD128"), None);
    assert_eq!(drm_card_index("card"), None);
    assert_eq!(drm_card_index("version"), None);
}

#[test]
fn uevent_and_nvidia_information() {
    let uevent = "DRIVER=nvidia\nPCI_CLASS=30000\nPCI_ID=10DE:2504\n\
                      PCI_SLOT_NAME=0000:01:00.0\nMODALIAS=pci:v000010DEd00002504\n";
    assert_eq!(uevent_pci_slot(uevent).as_deref(), Some("0000:01:00.0"));
    assert_eq!(uevent_pci_slot("DRIVER=i915\n"), None);

    let info = "Model: \t\t NVIDIA GeForce RTX 3060\n\
                    IRQ:   \t\t 140\n\
                    GPU UUID: \t GPU-6a1b2c3d-0000-1111-2222-333344445555\n\
                    Video BIOS: \t 94.06.2f.00.9a\n\
                    Bus Type: \t PCIe\n\
                    DMA Size: \t 47 bits\n\
                    Bus Location: \t 0000:01:00.0\n\
                    Device Minor: \t 0\n";
    assert_eq!(
        parse_nvidia_information(info),
        Some(NvidiaProcInfo {
            model: "NVIDIA GeForce RTX 3060".into(),
            bus: Some("0000:01:00.0".into()),
        })
    );
    assert_eq!(parse_nvidia_information("IRQ: 1\n"), None);
    assert_eq!(parse_nvidia_information("Model:   \n"), None);
}

#[test]
fn discrete_heuristics() {
    // UHD 630 (0x3E92) with its 128 MB DXGI carve-out: integrated.
    assert!(!guess_discrete(GpuVendor::Intel, 0x3E92, 128));
    assert!(guess_discrete(GpuVendor::Intel, 0x56A0, 0)); // Arc A770
    assert!(guess_discrete(GpuVendor::Intel, 0xE20B, 0)); // Arc B580
    assert!(guess_discrete(GpuVendor::Intel, 0x4905, 0)); // DG1
    assert!(!guess_discrete(GpuVendor::Intel, 0x7D55, 0)); // Meteor Lake Arc iGPU
    assert!(guess_discrete(GpuVendor::Intel, 0x1234, 8192));
    assert!(guess_discrete(GpuVendor::Nvidia, 0, 0));
    assert!(guess_discrete(GpuVendor::Amd, 0x73FF, 8176));
    assert!(!guess_discrete(GpuVendor::Amd, 0x1638, 512)); // APU carve-out
    assert!(!guess_discrete(GpuVendor::Apple, 0, 0));
}

#[test]
fn adapter_assembly_and_names() {
    let g = adapter_from_ids(1, 0x10DE, 0x2504, Some(" NVIDIA GeForce RTX 3060 "), 12288);
    assert_eq!(
        g,
        GpuAdapter {
            vendor: GpuVendor::Nvidia,
            name: "NVIDIA GeForce RTX 3060".into(),
            vram_mb: 12288,
            index: 1,
            discrete: true,
            cuda: None,
        }
    );
    let g = adapter_from_ids(0, 0x8086, 0x3E92, None, 0);
    assert_eq!(g.name, "Intel GPU [8086:3e92]");
    assert!(!g.discrete);
    assert_eq!(generic_name(0x1AF4, 0x1050), "Unknown GPU [1af4:1050]");

    let mut raw = [0u16; 128];
    for (i, c) in "Intel(R) UHD Graphics 630".encode_utf16().enumerate() {
        raw[i] = c;
    }
    assert_eq!(utf16_name(&raw), "Intel(R) UHD Graphics 630");
    assert_eq!(utf16_name(&[]), "");

    assert_eq!(apple_gpu("Apple M2 Pro").name, "Apple M2 Pro GPU");
    assert_eq!(apple_gpu("arm64").name, "Apple GPU");
    assert_eq!(apple_gpu("x").vendor, GpuVendor::Apple);
}

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

#[test]
fn linux_sysfs_tree() {
    let root = crate::test_dirs::TempDir::unmade("detect");
    let drm = root.join("drm");
    let nv = root.join("nvidia");
    // card0: Intel iGPU, card1: NVIDIA, card2: virtual (no ids), plus connector/render nodes.
    write(&drm.join("card0/device/vendor"), "0x8086\n");
    write(&drm.join("card0/device/device"), "0x3e92\n");
    write(&drm.join("card0-HDMI-A-1/status"), "connected\n");
    write(&drm.join("renderD128/dev"), "226:128\n");
    write(&drm.join("card1/device/vendor"), "0x10de\n");
    write(&drm.join("card1/device/device"), "0x2504\n");
    write(
        &drm.join("card1/device/uevent"),
        "DRIVER=nvidia\nPCI_SLOT_NAME=0000:01:00.0\n",
    );
    write(
        &drm.join("card2/device/uevent"),
        "DRIVER=simple-framebuffer\n",
    );
    write(&drm.join("card3/device/vendor"), "0x1002\n");
    write(&drm.join("card3/device/device"), "0x73ff\n");
    write(
        &drm.join("card3/device/mem_info_vram_total"),
        "8573157376\n",
    );
    // Real directories are named after the bus ("0000:01:00.0"), which is not a valid file
    // name on Windows; these are matched through their `Bus Location` line instead.
    write(
        &nv.join("gpu-01/information"),
        "Model: \t\t NVIDIA GeForce RTX 3060\nBus Location: \t 0000:01:00.0\n",
    );
    // A second NVIDIA GPU without a DRM card.
    write(
        &nv.join("gpu-02/information"),
        "Model: \t\t NVIDIA RTX A2000\nBus Location: \t 0000:02:00.0\n",
    );

    let gpus = linux::adapters(&drm, &nv);
    let summary: Vec<(u32, GpuVendor, &str, u64, bool)> = gpus
        .iter()
        .map(|g| (g.index, g.vendor, g.name.as_str(), g.vram_mb, g.discrete))
        .collect();
    assert_eq!(
        summary,
        vec![
            (0, GpuVendor::Intel, "Intel GPU [8086:3e92]", 0, false),
            (1, GpuVendor::Nvidia, "NVIDIA GeForce RTX 3060", 0, true),
            (3, GpuVendor::Amd, "AMD GPU [1002:73ff]", 8176, true),
            (4, GpuVendor::Nvidia, "NVIDIA RTX A2000", 0, true),
        ]
    );
    // Missing roots: nothing, no panic.
    assert!(linux::adapters(&root.join("none"), &root.join("none")).is_empty());
}

#[test]
fn pci_addresses() {
    let p = PciAddress {
        domain: 0,
        bus: 1,
        device: 0,
        function: 0,
    };
    assert_eq!(PciAddress::parse("0000:01:00.0"), Some(p));
    assert_eq!(PciAddress::parse("00000000:01:00.0\0\0"), Some(p));
    assert_eq!(
        PciAddress::parse("0001:AF:1f.7").map(|a| (a.domain, a.bus, a.device, a.function)),
        Some((1, 0xAF, 0x1F, 7))
    );
    assert_eq!(PciAddress::parse("01:00.0"), None);
    assert_eq!(PciAddress::parse("0000:01:00"), None);
    assert_eq!(PciAddress::parse("0000::00.0"), None);
    assert_eq!(PciAddress::parse(""), None);
}

fn cuda_dev(ordinal: u32, name: &str, cc: (u32, u32), luid: Option<u64>) -> CudaDevice {
    CudaDevice {
        ordinal,
        name: name.into(),
        compute_capability: ComputeCapability::new(cc.0, cc.1),
        luid,
        pci: None,
    }
}

fn ordinals(gpus: &[GpuAdapter]) -> Vec<Option<(u32, String)>> {
    gpus.iter()
        .map(|g| {
            g.cuda
                .map(|c| (c.ordinal, c.compute_capability.to_string()))
        })
        .collect()
}

#[test]
fn cuda_devices_attach_by_key_name_or_last_one() {
    let intel = || {
        adapter_from_ids(
            1,
            VENDOR_INTEL,
            0x3E92,
            Some("Intel(R) UHD Graphics 630"),
            128,
        )
    };
    let nv = |i: u32, name: &str| adapter_from_ids(i, VENDOR_NVIDIA, 0x1B82, Some(name), 8060);

    // LUID wins over name and order: identical names, the driver lists them the other way.
    let mut gpus = vec![nv(0, "NVIDIA X"), intel(), nv(2, "NVIDIA X")];
    let keys = [
        AdapterKey::Luid(10),
        AdapterKey::Luid(11),
        AdapterKey::Luid(12),
    ];
    let cuda = [
        cuda_dev(0, "NVIDIA X", (8, 6), Some(12)),
        cuda_dev(1, "NVIDIA X", (6, 1), Some(10)),
    ];
    attach_cuda(&mut gpus, &keys, &cuda);
    assert_eq!(
        ordinals(&gpus),
        [Some((1, "6.1".into())), None, Some((0, "8.6".into()))]
    );

    // PCI address (Linux).
    let addr = |bus| PciAddress {
        domain: 0,
        bus,
        device: 0,
        function: 0,
    };
    let mut gpus = vec![nv(0, "A"), nv(1, "B")];
    let keys = [AdapterKey::Pci(addr(1)), AdapterKey::Pci(addr(2))];
    let mut c0 = cuda_dev(0, "B", (8, 9), None);
    c0.pci = Some(addr(2));
    let mut c1 = cuda_dev(1, "A", (7, 5), None);
    c1.pci = Some(addr(1));
    attach_cuda(&mut gpus, &keys, &[c0, c1]);
    assert_eq!(
        ordinals(&gpus),
        [Some((1, "7.5".into())), Some((0, "8.9".into()))]
    );

    // No keys: by name; the one left over pairs with the one device left.
    let mut gpus = vec![
        nv(0, "NVIDIA GeForce GTX 1070 Ti"),
        nv(1, "Odd name"),
        intel(),
    ];
    let cuda = [
        cuda_dev(0, "Other", (8, 6), None),
        cuda_dev(1, "nvidia geforce gtx 1070 ti", (6, 1), None),
    ];
    attach_cuda(&mut gpus, &[], &cuda);
    assert_eq!(
        ordinals(&gpus),
        [Some((1, "6.1".into())), Some((0, "8.6".into())), None]
    );

    // Ambiguous leftovers stay unknown; no driver devices -> unknown.
    let mut gpus = vec![nv(0, "P"), nv(1, "Q")];
    let cuda = [
        cuda_dev(0, "R", (8, 6), None),
        cuda_dev(1, "S", (8, 6), None),
    ];
    attach_cuda(&mut gpus, &[], &cuda);
    assert_eq!(ordinals(&gpus), [None, None]);
    let mut gpus = vec![nv(0, "P")];
    attach_cuda(&mut gpus, &[AdapterKey::Luid(1)], &[]);
    assert_eq!(ordinals(&gpus), [None]);
    assert!(!gpus[0].to_string().contains("compute capability"));
    gpus[0].cuda = Some(CudaInfo {
        ordinal: 0,
        compute_capability: ComputeCapability::new(6, 1),
    });
    assert!(
        gpus[0]
            .to_string()
            .ends_with("8060 MB VRAM, CUDA device 0 compute capability 6.1)")
    );
    assert_eq!(
        serde_json::to_value(gpus[0].cuda).unwrap(),
        serde_json::json!({"ordinal": 0, "compute_capability": "6.1"})
    );
}

#[test]
fn platform_helpers() {
    let mac = HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]);
    assert!(mac.is_macos() && mac.is_apple_silicon() && !mac.is_windows());
    assert!(mac.has_vendor(GpuVendor::Apple) && !mac.has_vendor(GpuVendor::Intel));
    assert!(!HardwareInfo::new("macos", "x86_64", vec![]).is_apple_silicon());
    // Detection on the build host never panics and reports the host platform.
    let hw = hardware();
    assert_eq!(hw.os, std::env::consts::OS);
    assert_eq!(hw.arch, std::env::consts::ARCH);
}

#[test]
fn adapter_ids_come_from_the_platform_key_or_the_cuda_device() {
    let pci = |bus| PciAddress {
        domain: 0,
        bus,
        device: 0,
        function: 0,
    };
    let mut gpus = vec![
        adapter_from_ids(0, VENDOR_NVIDIA, 0x1B82, Some("GTX 1070 Ti"), 8192),
        adapter_from_ids(1, VENDOR_INTEL, 0x3E92, Some("UHD 630"), 128),
        adapter_from_ids(2, VENDOR_AMD, 0x73BF, Some("RX 6800"), 16368),
    ];
    let mut dev = cuda_dev(3, "GTX 1070 Ti", (6, 1), Some(7));
    dev.pci = Some(pci(1));
    attach_cuda(&mut gpus, &[AdapterKey::Luid(7)], &[dev.clone()]);
    let keys = [
        AdapterKey::Luid(7),
        AdapterKey::Luid(9),
        AdapterKey::Pci(pci(4)),
    ];
    let ids = adapter_ids_of(&gpus, &keys, &[dev]);
    // NVIDIA on Windows: the LUID from DXGI, the PCI address from the CUDA driver.
    assert_eq!(
        ids[0],
        AdapterIds {
            luid: Some(7),
            pci: Some(pci(1))
        }
    );
    // No CUDA device: only the platform key.
    assert_eq!(
        ids[1],
        AdapterIds {
            luid: Some(9),
            pci: None
        }
    );
    // Linux: the sysfs slot.
    assert_eq!(
        ids[2],
        AdapterIds {
            luid: None,
            pci: Some(pci(4))
        }
    );
    // Fewer keys than GPUs (never on a real platform) leaves the rest unknown.
    assert_eq!(adapter_ids_of(&gpus, &[], &[])[2], AdapterIds::default());
    assert_eq!(adapter_ids().len(), hardware().gpus.len());
}
