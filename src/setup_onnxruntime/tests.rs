//! Tests of `setup-onnxruntime` ([`super`]): flavor names, the `auto` flavor and the packages per
//! platform.

use super::*;
use crate::backend::detect::{GpuAdapter, GpuVendor, HardwareInfo};

fn gpu(vendor: GpuVendor) -> GpuAdapter {
    GpuAdapter {
        vendor,
        name: "test".into(),
        vram_mb: 0,
        index: 0,
        discrete: true,
        cuda: None,
    }
}

fn hw(os: &str, arch: &str, vendors: &[GpuVendor]) -> HardwareInfo {
    HardwareInfo::new(os, arch, vendors.iter().map(|v| gpu(*v)).collect())
}

#[test]
fn auto_flavor_follows_hardware() {
    let n = GpuVendor::Nvidia;
    let i = GpuVendor::Intel;
    assert_eq!(auto_flavor(&hw("windows", "x86_64", &[i, n])), Flavor::Cuda);
    assert_eq!(
        auto_flavor(&hw("windows", "x86_64", &[i])),
        Flavor::DirectMl
    );
    assert_eq!(auto_flavor(&hw("windows", "x86_64", &[])), Flavor::DirectMl);
    assert_eq!(auto_flavor(&hw("linux", "x86_64", &[n])), Flavor::Cuda);
    assert_eq!(auto_flavor(&hw("linux", "x86_64", &[i])), Flavor::Cpu);
    assert_eq!(auto_flavor(&hw("linux", "aarch64", &[n])), Flavor::Cpu);
    assert_eq!(auto_flavor(&hw("macos", "aarch64", &[])), Flavor::CoreMl);

    // An NVIDIA GPU the catalog's CUDA build has no kernels for: not CUDA. The 1.32.0
    // Windows build covers 6.1, 7.5, 8.6, 8.9 and 12.0; Linux 6.0 and up (10.0 excepted).
    let with_cc = |os: &str, major: u32, minor: u32| {
        let mut h = hw(os, "x86_64", &[i, n]);
        h.gpus[1].cuda = Some(crate::backend::detect::CudaInfo {
            ordinal: 0,
            compute_capability: crate::backend::detect::ComputeCapability::new(major, minor),
        });
        h
    };
    assert_eq!(auto_flavor(&with_cc("windows", 6, 1)), Flavor::Cuda);
    assert_eq!(auto_flavor(&with_cc("windows", 5, 2)), Flavor::DirectMl);
    assert_eq!(auto_flavor(&with_cc("windows", 7, 0)), Flavor::DirectMl);
    assert_eq!(auto_flavor(&with_cc("windows", 8, 6)), Flavor::Cuda);
    assert_eq!(auto_flavor(&with_cc("windows", 9, 0)), Flavor::DirectMl);
    assert_eq!(auto_flavor(&with_cc("windows", 12, 0)), Flavor::Cuda);
    assert_eq!(auto_flavor(&with_cc("linux", 5, 2)), Flavor::Cpu);
    assert_eq!(auto_flavor(&with_cc("linux", 6, 1)), Flavor::Cuda);
    // A driver older than the CUDA 12 libraries need: not CUDA either.
    assert_eq!(
        auto_flavor(&with_cc("windows", 8, 6).with_cuda_driver(11, 8)),
        Flavor::DirectMl
    );
    assert_eq!(
        auto_flavor(&with_cc("windows", 8, 6).with_cuda_driver(12, 8)),
        Flavor::Cuda
    );
}

#[test]
fn packages_per_platform() {
    let v = ONNXRUNTIME_VERSION;
    let cv = catalog::ONNXRUNTIME_CUDA_VERSION;
    let one = |os, arch, f| {
        let p = packages_for(os, arch, f).unwrap();
        assert_eq!(p.len(), 1);
        p[0].url.clone()
    };
    // CUDA: the CUDA 12 build of Microsoft's `onnxruntime-cuda-12` feed (nuget.org's GPU
    // packages are CUDA 13).
    for (os, id) in [
        ("windows", "microsoft.ml.onnxruntime.gpu.windows"),
        ("linux", "microsoft.ml.onnxruntime.gpu.linux"),
    ] {
        assert_eq!(
            one(os, "x86_64", Flavor::Cuda),
            format!("{}{id}/{cv}/{id}.{cv}.nupkg", catalog::ORT_CUDA12_FEED)
        );
        let p = packages_for(os, "x86_64", Flavor::Cuda).unwrap();
        assert_eq!(p[0].layout, Layout::NugetOrt);
    }
    // CPU / CoreML: the one `Microsoft.ML.OnnxRuntime` NuGet on nuget.org, per platform.
    let cpu = format!(
        "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/{v}/microsoft.ml.onnxruntime.{v}.nupkg"
    );
    for (os, arch, f) in [
        ("windows", "x86_64", Flavor::Cpu),
        ("linux", "x86_64", Flavor::Cpu),
        ("linux", "aarch64", Flavor::Cpu),
        ("macos", "aarch64", Flavor::CoreMl),
        ("macos", "aarch64", Flavor::Cpu),
    ] {
        assert_eq!(one(os, arch, f), cpu, "{os}/{arch} {f}");
        let p = packages_for(os, arch, f).unwrap();
        assert_eq!(p[0].layout, Layout::NugetOrt);
        assert_eq!(p[0].kind, ArchiveKind::Zip);
    }
    let dml = packages_for("windows", "x86_64", Flavor::DirectMl).unwrap();
    assert_eq!(dml.len(), 2);
    assert!(
        dml[0]
            .url
            .contains("microsoft.ml.onnxruntime.directml.1.24.4.nupkg")
    );
    assert!(dml[1].url.contains("microsoft.ai.directml.1.15.4.nupkg"));
    assert_eq!(dml[1].layout, Layout::NugetDirectMl);
    assert!(packages_for("macos", "aarch64", Flavor::Cuda).is_err());
    assert!(packages_for("linux", "aarch64", Flavor::Cuda).is_err());
    assert!(packages_for("linux", "x86_64", Flavor::DirectMl).is_err());
    assert!(packages_for("freebsd", "x86_64", Flavor::Cpu).is_err());
}

#[test]
fn explicit_flavor_must_exist_for_platform() {
    let mac = hw("macos", "aarch64", &[]);
    assert!(resolve_flavor(&mac, FlavorChoice::Cuda).is_err());
    assert_eq!(
        resolve_flavor(&mac, FlavorChoice::Auto).unwrap(),
        Flavor::CoreMl
    );
    let lin = hw("linux", "x86_64", &[]);
    assert_eq!(
        resolve_flavor(&lin, FlavorChoice::Cuda).unwrap(),
        Flavor::Cuda
    );
}

#[test]
fn flavor_names_round_trip() {
    for f in [Flavor::Cpu, Flavor::Cuda, Flavor::DirectMl, Flavor::CoreMl] {
        assert_eq!(Flavor::parse(f.as_str()), Some(f));
    }
    assert_eq!(Flavor::parse("nope"), None);
}
