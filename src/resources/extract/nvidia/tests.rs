//! Tests of the NVIDIA wheel extraction ([`super`]): the whitelist, flat files and soname links.

use super::super::test_util::*;
use super::*;

#[test]
fn nvidia_wheel_whitelist() {
    let w = |e: &str| wheel_wanted(true, e);
    assert_eq!(
        w("nvidia/cudnn/bin/cudnn64_9.dll").as_deref(),
        Some("cudnn64_9.dll")
    );
    assert!(w("nvidia/cublas/bin/cublasLt64_12.dll").is_some());
    assert!(w("nvidia/cudnn/include/cudnn.h").is_none());
    assert!(w("nvidia/cudnn/lib/x64/cudnn.lib").is_none());
    assert!(w("nvidia_cudnn_cu12-9.8.0.87.dist-info/RECORD").is_none());
    assert!(w("nvidia/../bin/evil.dll").is_none());
    let l = |e: &str| wheel_wanted(false, e);
    assert_eq!(
        l("nvidia/cudnn/lib/libcudnn.so.9").as_deref(),
        Some("libcudnn.so.9")
    );
    assert!(l("nvidia/cuda_runtime/lib/libcudart.so.12").is_some());
    assert!(l("nvidia/cuda_runtime/lib/libcudart_static.a").is_none());
    assert!(l("nvidia/cudnn/bin/libcudnn.so.9").is_none());
    let dir = TempDir::new("wheelchk");
    let mut got = set(&["libcudart.so.12", "libcublas.so.12"]);
    let err = wheel_check(false, &dir, &mut got).unwrap_err();
    assert!(format!("{err}").contains("libcudnn.so.9"), "{err}");
    let mut got: BTreeSet<String> = cuda_provider_needs(true)
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert!(wheel_check(true, &dir, &mut got).is_ok());
}

#[test]
fn soname_links_fill_in_missing_names() {
    let names = set(&[
        "libcudart.so.12.8.90",
        "libcudnn.so.9",
        "libcudnn.so.9.8.0",
        "libnvrtc.so.12.8.93",
        "libnvrtc.so.12.8",
        "libweird.so.x.1",
        "cudart64_12.dll",
    ]);
    assert_eq!(
        soname_links(&names),
        [
            (
                "libcudart.so.12".to_string(),
                "libcudart.so.12.8.90".to_string()
            ),
            ("libnvrtc.so.12".to_string(), "libnvrtc.so.12.8".to_string()),
        ]
    );
    assert!(soname_links(&set(&["libcudnn.so.9"])).is_empty());
}

/// Synthetic Linux wheels: only shared libraries land (flat), headers / static libs /
/// metadata do not, and a missing soname gets its link.
#[test]
fn linux_wheels_extract_flat_with_soname_links() {
    let dir = TempDir::new("wheel-l");
    let w1 = dir.join("rt.whl");
    zip_with(
        &w1,
        &[
            ("nvidia/__init__.py", b""),
            ("nvidia/cuda_runtime/include/cuda.h", b"h"),
            ("nvidia/cuda_runtime/lib/libcudart.so.12.8.90", b"cudart"),
            ("nvidia/cuda_runtime/lib/libcudart_static.a", b"a"),
            ("nvidia_cuda_runtime_cu12-12.8.90.dist-info/RECORD", b"r"),
        ],
    );
    let w2 = dir.join("rest.whl");
    zip_with(
        &w2,
        &[
            ("nvidia/cublas/lib/libcublas.so.12", b"cublas"),
            ("nvidia/cublas/lib/libcublasLt.so.12", b"lt"),
            ("nvidia/cudnn/lib/libcudnn.so.9", b"cudnn"),
            ("nvidia/cudnn/lib/libcudnn_graph.so.9", b"graph"),
            ("nvidia/cudnn/include/cudnn.h", b"h"),
            ("nvidia/cufft/lib/libcufft.so.11", b"fft"),
            ("nvidia/curand/lib/libcurand.so.10", b"rand"),
            ("nvidia/evil/include/libevil.so.1", b"x"),
        ],
    );
    let dest = dir.join("cuda-libs");
    let t = Target {
        os: "linux",
        arch: "x86_64",
    };
    let mut got = BTreeSet::new();
    for w in [&w1, &w2] {
        got.extend(extract_part(w, ArchiveKind::Zip, Layout::NvidiaWheel, None, t, &dest).unwrap());
    }
    let res = crate::resources::catalog::cuda_libs_for("linux", "x86_64").unwrap();
    finalize(res, res.version, t, &dest, &mut got).unwrap();
    for n in cuda_provider_needs(false) {
        assert!(dest.join(n).exists(), "{n}");
    }
    assert_eq!(
        std::fs::read(dest.join("libcudart.so.12")).unwrap(),
        b"cudart"
    );
    #[cfg(unix)]
    assert!(
        dest.join("libcudart.so.12")
            .symlink_metadata()
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(dest.join("libcudnn_graph.so.9").is_file());
    assert!(dest.join("VERSION").is_file());
    for no in [
        "cuda.h",
        "cudnn.h",
        "libcudart_static.a",
        "RECORD",
        "libevil.so.1",
    ] {
        assert!(!dest.join(no).exists(), "{no}");
    }
}

/// Synthetic Windows wheels: DLLs from `bin/`, never `.lib`, headers or other dirs.
#[test]
fn windows_wheels_extract_only_dlls() {
    let dir = TempDir::new("wheel-w");
    let w = dir.join("all.whl");
    let mut entries: Vec<(String, Vec<u8>)> = cuda_provider_needs(true)
        .iter()
        .map(|n| (format!("nvidia/x/bin/{n}"), n.as_bytes().to_vec()))
        .collect();
    entries.push(("nvidia/cudnn/bin/cudnn_graph64_9.dll".into(), b"g".to_vec()));
    entries.push(("nvidia/cudnn/lib/x64/cudnn.lib".into(), b"l".to_vec()));
    entries.push(("nvidia/cudnn/include/cudnn.h".into(), b"h".to_vec()));
    entries.push((
        "nvidia/cudnn/lib/cudnn64_9.dll".into(),
        b"wrong dir".to_vec(),
    ));
    let refs: Vec<(&str, &[u8])> = entries
        .iter()
        .map(|(n, d)| (n.as_str(), d.as_slice()))
        .collect();
    zip_with(&w, &refs);
    let dest = dir.join("cuda-libs");
    let t = Target {
        os: "windows",
        arch: "x86_64",
    };
    let mut got = extract_part(&w, ArchiveKind::Zip, Layout::NvidiaWheel, None, t, &dest).unwrap();
    let res = crate::resources::catalog::cuda_libs_for("windows", "x86_64").unwrap();
    finalize(res, res.version, t, &dest, &mut got).unwrap();
    assert!(got.contains("cudnn_graph64_9.dll"));
    assert_eq!(
        std::fs::read(dest.join("cudnn64_9.dll")).unwrap(),
        b"cudnn64_9.dll"
    );
    for no in ["cudnn.lib", "cudnn.h"] {
        assert!(!dest.join(no).exists(), "{no}");
    }
}
