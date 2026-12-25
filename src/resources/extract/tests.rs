//! Tests of archive extraction ([`super`]): the whitelists, hostile paths and links, and the size
//! limits.

use super::test_util::*;
use super::*;

#[test]
fn link_targets() {
    let rel = "runtime/lib/arm64/Release/libopenvino.2640.dylib";
    // Symlinks: bare same-dir names only.
    assert_eq!(
        same_dir_link_target(rel, "libopenvino.2026.4.0.dylib", false).as_deref(),
        Some("libopenvino.2026.4.0.dylib")
    );
    assert_eq!(same_dir_link_target(rel, "../x.dylib", false), None);
    assert_eq!(same_dir_link_target(rel, "/usr/lib/x.dylib", false), None);
    // Hard links: full archive path, mapped through strip_top and required in the same dir.
    assert_eq!(
        same_dir_link_target(
            rel,
            "openvino_toolkit_macos_12_6_2026.4.0_arm64/runtime/lib/arm64/Release/libopenvino.2026.4.0.dylib",
            true
        )
        .as_deref(),
        Some("libopenvino.2026.4.0.dylib")
    );
    assert_eq!(
        same_dir_link_target(rel, "top/runtime/3rdparty/tbb/lib/libtbb.12.dylib", true),
        None
    );
    assert_eq!(
        same_dir_link_target(rel, "top/runtime/lib/arm64/Release/../../../../evil", true),
        None
    );
}

/// Only wanted regular files are opened and extracted; directory entries and unwanted
/// files are skipped on their metadata.
#[test]
fn zip_extracts_only_wanted_files() {
    let dir = TempDir::new("zip-filter");
    let archive = dir.join("a.zip");
    {
        let f = std::fs::File::create(&archive).unwrap();
        let mut z = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        z.add_directory("lib/", opts).unwrap();
        z.start_file("lib/skip.txt", opts).unwrap();
        z.write_all(b"skip").unwrap();
        z.start_file("lib/keep.bin", opts).unwrap();
        z.write_all(b"keep").unwrap();
        z.finish().unwrap();
    }
    let dest = dir.join("out");
    std::fs::create_dir_all(&dest).unwrap();
    let mut budget = Budget::new(Limits::default(), None);
    let got = extract_zip(
        &archive,
        &dest,
        |name| {
            assert!(!name.ends_with('/'), "directory entry offered: {name}");
            name.strip_prefix("lib/")
                .filter(|n| n.ends_with(".bin"))
                .map(str::to_string)
        },
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.used, 4);
    assert_eq!(got, BTreeSet::from(["keep.bin".to_string()]));
    assert_eq!(std::fs::read(dest.join("keep.bin")).unwrap(), b"keep");
    assert!(!dest.join("skip.txt").exists());
    assert!(!dest.join("lib").exists());
}

/// The space an archive is said to need: for a zip exactly what is extracted, not what is packed
/// or skipped; for a tar.gz a multiple of its size.
#[test]
fn unpacked_size_is_what_the_extraction_writes() {
    let dir = TempDir::new("unpacked-size");
    let linux = Target {
        os: "linux",
        arch: "x86_64",
    };
    let zip = dir.join("ort.nupkg");
    zip_with(
        &zip,
        &[
            ("runtimes/linux-x64/native/libonnxruntime.so", &[1; 5000]),
            ("runtimes/win-x64/native/onnxruntime.dll", &[2; 9000]),
        ],
    );
    let (kind, layout) = (ArchiveKind::Zip, Layout::NugetOrt);
    let size = unpacked_size(&zip, kind, layout, Some(Flavor::Cpu), linux).unwrap();
    let out = dir.join("out");
    let got = extract_part(&zip, kind, layout, Some(Flavor::Cpu), linux, &out).unwrap();
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(size, 5000);
    assert_eq!(size, crate::resources::manager::dir_size(&out));

    let tgz = dir.join("uv.tar.gz");
    tgz_with(&tgz, &[TarEntry::File("uv-x/uv", &[3; 5000], 0o755)]);
    let size = unpacked_size(&tgz, ArchiveKind::TarGz, Layout::Uv, None, linux).unwrap();
    assert_eq!(size, 3 * std::fs::metadata(&tgz).unwrap().len());
}

/// Build a small tar.gz with a library, a symlink to it, a link escaping the directory and
/// a non-whitelisted file, and extract it with the ORT release layout.
#[test]
fn tgz_links_and_whitelist() {
    let dir = TempDir::new("extract");
    let archive = dir.join("a.tgz");
    {
        let f = std::fs::File::create(&archive).unwrap();
        let gz = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
        let mut tar = tar::Builder::new(gz);
        let mut add = |path: &str, data: &[u8]| {
            let mut h = tar::Header::new_gnu();
            h.set_size(data.len() as u64);
            h.set_mode(0o644);
            h.set_cksum();
            tar.append_data(&mut h, path, data).unwrap();
        };
        add("ort-1/lib/libonnxruntime.so.1.24.4", b"lib");
        add("ort-1/lib/libcustom.so", b"no");
        add("ort-1/include/onnxruntime_c_api.h", b"no");
        let mut link = |path: &str, target: &str| {
            let mut h = tar::Header::new_gnu();
            h.set_entry_type(tar::EntryType::Symlink);
            h.set_size(0);
            h.set_mode(0o777);
            tar.append_link(&mut h, path, target).unwrap();
        };
        link("ort-1/lib/libonnxruntime.so", "libonnxruntime.so.1.24.4");
        link(
            "ort-1/lib/libonnxruntime_providers_shared.so",
            "../../etc/passwd",
        );
        tar.into_inner().unwrap().finish().unwrap();
    }
    let dest = dir.join("out");
    let got = extract_part(
        &archive,
        ArchiveKind::TarGz,
        Layout::OrtRelease,
        Some(Flavor::Cpu),
        Target {
            os: "linux",
            arch: "x86_64",
        },
        &dest,
    )
    .unwrap();
    assert_eq!(got, set(&["libonnxruntime.so", "libonnxruntime.so.1.24.4"]));
    assert_eq!(
        std::fs::read(dest.join("libonnxruntime.so")).unwrap(),
        b"lib"
    );
    assert!(!dest.join("libcustom.so").exists());
    assert!(!dest.join("libonnxruntime_providers_shared.so").exists());
}

#[test]
fn uv_archives_extract_only_the_binary() {
    assert_eq!(
        uv_wanted(false, "uv-aarch64-apple-darwin/uv").as_deref(),
        Some("uv")
    );
    assert_eq!(uv_wanted(false, "uv-aarch64-apple-darwin/uvx"), None);
    assert_eq!(
        uv_wanted(false, "a/b/uv"),
        None,
        "only top level or one folder deep"
    );
    assert_eq!(uv_wanted(false, "../uv"), None);
    assert_eq!(uv_wanted(true, "uv.exe").as_deref(), Some("uv.exe"));
    assert_eq!(uv_wanted(true, "uvw.exe"), None);
    assert_eq!(uv_wanted(true, "uv"), None);

    let dir = TempDir::new("uv");
    let mac = crate::resources::catalog::uv_for("macos", "aarch64").unwrap();
    // tar.gz with uv + uvx in a top folder.
    let archive = dir.join("uv.tgz");
    {
        let f = std::fs::File::create(&archive).unwrap();
        let gz = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
        let mut tar = tar::Builder::new(gz);
        for name in ["uv-aarch64-apple-darwin/uv", "uv-aarch64-apple-darwin/uvx"] {
            let mut h = tar::Header::new_gnu();
            h.set_size(4);
            h.set_mode(0o644);
            h.set_cksum();
            tar.append_data(&mut h, name, &b"\x7fELF"[..]).unwrap();
        }
        tar.into_inner().unwrap().finish().unwrap();
    }
    let t = Target {
        os: "macos",
        arch: "aarch64",
    };
    let dest = dir.join("out");
    let mut got = extract_part(&archive, ArchiveKind::TarGz, Layout::Uv, None, t, &dest).unwrap();
    assert_eq!(got.iter().collect::<Vec<_>>(), ["uv"]);
    assert!(!dest.join("uvx").exists());
    finalize(mac, "0.12.19", t, &dest, &mut got).unwrap();
    assert!(got.contains("VERSION"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(dest.join("uv"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o755);
    }
    // Windows zip: uv.exe at the top; an archive without it is refused.
    let win = crate::resources::catalog::uv_for("windows", "x86_64").unwrap();
    let wt = Target {
        os: "windows",
        arch: "x86_64",
    };
    let zip = dir.join("uv.zip");
    zip_with(
        &zip,
        &[("uv.exe", b"MZ"), ("uvx.exe", b"MZ"), ("uvw.exe", b"MZ")],
    );
    let wdest = dir.join("win");
    let mut got = extract_part(&zip, ArchiveKind::Zip, Layout::Uv, None, wt, &wdest).unwrap();
    assert_eq!(got.iter().collect::<Vec<_>>(), ["uv.exe"]);
    finalize(win, "0.12.19", wt, &wdest, &mut got).unwrap();
    zip_with(&zip, &[("uvx.exe", b"MZ")]);
    let empty = dir.join("empty");
    let mut got = extract_part(&zip, ArchiveKind::Zip, Layout::Uv, None, wt, &empty).unwrap();
    assert!(finalize(win, "0.12.19", wt, &empty, &mut got).is_err());
}

#[test]
fn source_tree_whitelist() {
    let w = source_wanted;
    assert_eq!(
        w("DEIMv2-abc/engine/deim/postprocessor.py").as_deref(),
        Some("engine/deim/postprocessor.py")
    );
    assert_eq!(
        w("DEIMv2-abc/engine/backbone/dinov3/layers/block.py").as_deref(),
        Some("engine/backbone/dinov3/layers/block.py")
    );
    assert_eq!(w("DEIMv2-abc/LICENSE").as_deref(), Some("LICENSE"));
    assert_eq!(
        w("DEIMv2-abc/configs/deimv2/deimv2_hgnetv2_pico_coco.yml").as_deref(),
        Some("configs/deimv2/deimv2_hgnetv2_pico_coco.yml")
    );
    for bad in [
        "pax_global_header",
        "DEIMv2-abc/",
        "DEIMv2-abc/train.py",
        "DEIMv2-abc/tools/deployment/export_onnx.py",
        "DEIMv2-abc/engine/data/x.yml",
        "DEIMv2-abc/configs/x.py",
        "DEIMv2-abc/configs/deimv2/x.yaml.sh",
        "DEIMv2-abc/engine/../../x.py",
        "DEIMv2-abc/engine/.hidden/x.py",
        "DEIMv2-abc/engine/a b.py",
        "DEIMv2-abc/engine/x.py.sh",
        "DEIMv2-abc/example.jpg",
        "C:/x/engine/x.py",
    ] {
        assert_eq!(w(bad), None, "{bad}");
    }

    // A real tar.gz: only the whitelisted files land, paths kept.
    let dir = TempDir::new("src");
    let archive = dir.join("src.tar.gz");
    {
        let f = std::fs::File::create(&archive).unwrap();
        let gz = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
        let mut tar = tar::Builder::new(gz);
        for (name, body) in [
            ("top/engine/__init__.py", "from . import data\n"),
            ("top/engine/deim/deim.py", "x = 1\n"),
            ("top/configs/base/deimv2.yml", "a: 1\n"),
            ("top/train.py", "import os\n"),
            ("top/LICENSE", "Apache\n"),
        ] {
            let mut h = tar::Header::new_gnu();
            h.set_size(body.len() as u64);
            h.set_mode(0o644);
            h.set_cksum();
            tar.append_data(&mut h, name, body.as_bytes()).unwrap();
        }
        tar.into_inner().unwrap().finish().unwrap();
    }
    let dest = dir.join("out");
    let t = Target {
        os: "linux",
        arch: "x86_64",
    };
    let mut got = extract_part(
        &archive,
        ArchiveKind::TarGz,
        Layout::SourceTree,
        None,
        t,
        &dest,
    )
    .unwrap();
    assert_eq!(
        got.iter().map(String::as_str).collect::<Vec<_>>(),
        [
            "LICENSE",
            "configs/base/deimv2.yml",
            "engine/__init__.py",
            "engine/deim/deim.py"
        ]
    );
    assert!(dest.join("engine/deim/deim.py").is_file());
    assert!(!dest.join("train.py").exists());
    let src = crate::resources::catalog::deimv2_source().unwrap();
    finalize(src, src.version, t, &dest, &mut got).unwrap();
    assert!(dest.join("VERSION").is_file());
    let mut empty = BTreeSet::new();
    assert!(finalize(src, src.version, t, &dir.join("none"), &mut empty).is_err());
}

/// The `msvc-runtime` wheel: only the pinned DLL paths are written (flat), and every one must
/// match its pinned SHA-256.
#[test]
fn vc_runtime_wheel_extracts_only_pinned_dlls() {
    use crate::resources::catalog::{VC_RUNTIME_DLLS, vc_runtime_for};
    let data = "msvc_runtime-14.44.35112.data/data";
    assert_eq!(
        vc_runtime_wanted(&format!("{data}/msvcp140.dll")).as_deref(),
        Some("msvcp140.dll")
    );
    assert_eq!(
        vc_runtime_wanted(&format!("{data}\\Scripts\\vcruntime140_1.dll")).as_deref(),
        Some("vcruntime140_1.dll")
    );
    for refused in [
        format!("{data}/Scripts/msvcp140.dll"),
        format!("{data}/vcamp140.dll"),
        format!("{data}/vccorlib140.dll"),
        "msvc_runtime.cp311-win_amd64.pyd".to_string(),
        "msvc_runtime-14.44.35112.dist-info/licenses/LICENSE".to_string(),
        "msvcp140.dll".to_string(),
        format!("other/{data}/msvcp140.dll"),
    ] {
        assert_eq!(vc_runtime_wanted(&refused), None, "{refused}");
    }

    let dir = TempDir::new("vc-runtime");
    let wheel = dir.join("msvc.whl");
    let mut entries: Vec<(String, Vec<u8>)> = VC_RUNTIME_DLLS
        .iter()
        .map(|(name, path, _)| (path.to_string(), format!("MZ {name}").into_bytes()))
        .collect();
    for extra in [
        "msvc_runtime.cp311-win_amd64.pyd",
        "msvc_runtime-14.44.35112.data/data/vcamp140.dll",
        "msvc_runtime-14.44.35112.data/data/Scripts/msvcp140.dll",
    ] {
        entries.push((extra.to_string(), b"MZ extra".to_vec()));
    }
    let refs: Vec<(&str, &[u8])> = entries
        .iter()
        .map(|(n, d)| (n.as_str(), d.as_slice()))
        .collect();
    zip_with(&wheel, &refs);
    let wt = Target {
        os: "windows",
        arch: "x86_64",
    };
    let dest = dir.join("out");
    let mut got =
        extract_part(&wheel, ArchiveKind::Zip, Layout::VcRuntime, None, wt, &dest).unwrap();
    let names: BTreeSet<String> = VC_RUNTIME_DLLS
        .iter()
        .map(|(n, _, _)| n.to_string())
        .collect();
    assert_eq!(got, names);
    assert_eq!(
        std::fs::read(dest.join("msvcp140.dll")).unwrap(),
        b"MZ msvcp140.dll",
        "the data/ copy, not the Scripts/ duplicate"
    );
    assert!(!dest.join("vcamp140.dll").exists());
    assert!(!dest.join("Scripts").exists());
    // Synthetic bytes: the per-file pins refuse them.
    let res = vc_runtime_for("windows", "x86_64").unwrap();
    let e = finalize(res, res.version, wt, &dest, &mut got).unwrap_err();
    assert!(format!("{e:#}").contains("pinned"), "{e:#}");
    // A wheel without one of the DLLs is refused too.
    zip_with(&wheel, &refs[1..]);
    let short = dir.join("short");
    let mut got = extract_part(
        &wheel,
        ArchiveKind::Zip,
        Layout::VcRuntime,
        None,
        wt,
        &short,
    )
    .unwrap();
    let e = finalize(res, res.version, wt, &short, &mut got).unwrap_err();
    assert!(format!("{e:#}").contains("has no concrt140.dll"), "{e:#}");
}

#[test]
fn hostile_paths_are_refused() {
    for (entry, why) in [
        ("/etc/passwd", "absolute path"),
        ("C:/Windows/evil.dll", "drive letter"),
        ("lib/../../x", "`..`"),
        ("..", "`..`"),
        ("nvidia/..\\evil/lib/libevil.so.1", "`..`"),
    ] {
        assert!(
            format!("{}", check_entry_path(entry).unwrap_err()).contains(why),
            "{entry}"
        );
    }
    assert!(check_entry_path("ort-1/lib/libonnxruntime.so").is_ok());
    assert!(check_entry_path("./lib/x").is_ok());
    assert!(check_entry_path("a..b/c...").is_ok());
    assert!(check_entry_mode("x", Some(0o755)).is_ok());
    assert!(check_entry_mode("x", None).is_ok());
    assert!(check_entry_mode("x", Some(0o4755)).is_err());
    assert!(check_entry_mode("x", Some(0o2644)).is_err());
}

#[test]
fn tgz_refuses_dotdot_absolute_and_setuid_entries() {
    let dir = TempDir::new("tgz-refuse");
    let good = TarEntry::File("ort-1/lib/libonnxruntime.so", b"lib", 0o644);
    // `..` in any entry, wanted or not, fails the whole archive and leaves nothing.
    let a = dir.join("dotdot.tgz");
    tgz_with(
        &a,
        &[
            good,
            TarEntry::File("ort-1/lib/../../evil.txt", b"x", 0o644),
        ],
    );
    let dest = dir.join("dotdot");
    refused(ort_tgz(&a, &dest, Limits::default()), "`..`");
    assert!(!dir.join("evil.txt").exists());
    // Absolute path.
    let a = dir.join("abs.tgz");
    tgz_with(&a, &[TarEntry::File("/tmp/evil.txt", b"x", 0o644)]);
    refused(ort_tgz(&a, &dir.join("abs"), Limits::default()), "absolute");
    // setuid / setgid on a wanted file.
    for (name, mode) in [("suid.tgz", 0o4755), ("sgid.tgz", 0o2755)] {
        let a = dir.join(name);
        tgz_with(
            &a,
            &[TarEntry::File("ort-1/lib/libonnxruntime.so", b"lib", mode)],
        );
        let dest = dir.join(format!("{name}.out"));
        refused(ort_tgz(&a, &dest, Limits::default()), "setuid/setgid");
        assert!(!dest.join("libonnxruntime.so").exists());
    }
    // A plain archive still extracts, with the mode ignored.
    let a = dir.join("ok.tgz");
    tgz_with(
        &a,
        &[TarEntry::File("ort-1/lib/libonnxruntime.so", b"lib", 0o755)],
    );
    assert_eq!(
        ort_tgz(&a, &dir.join("ok"), Limits::default()).unwrap(),
        set(&["libonnxruntime.so"])
    );
}

#[test]
fn tgz_links_outside_the_whitelist_are_not_created() {
    let dir = TempDir::new("tgz-links");
    let a = dir.join("links.tgz");
    tgz_with(
        &a,
        &[
            TarEntry::File("ort-1/lib/libonnxruntime.so.1", b"lib", 0o644),
            // Symlink out of the tree, symlink to an absolute path.
            TarEntry::Symlink("ort-1/lib/libonnxruntime.so", "../../../etc/passwd"),
            TarEntry::Symlink(
                "ort-1/lib/libonnxruntime_providers_shared.so",
                "/etc/passwd",
            ),
            // Hard link to a file in another directory of the archive.
            TarEntry::Hardlink(
                "ort-1/lib/libonnxruntime_providers_cuda.so",
                "ort-1/include/onnxruntime_c_api.h",
            ),
        ],
    );
    let dest = dir.join("out");
    let got = ort_tgz(&a, &dest, Limits::default()).unwrap();
    assert_eq!(got, set(&["libonnxruntime.so.1"]));
    for no in [
        "libonnxruntime.so",
        "libonnxruntime_providers_shared.so",
        "libonnxruntime_providers_cuda.so",
    ] {
        assert!(dest.join(no).symlink_metadata().is_err(), "{no}");
    }
    // A same-directory link to a whitelisted file is fine.
    let a = dir.join("ok.tgz");
    tgz_with(
        &a,
        &[
            TarEntry::File("ort-1/lib/libonnxruntime.so.1", b"lib", 0o644),
            TarEntry::Symlink("ort-1/lib/libonnxruntime.so", "libonnxruntime.so.1"),
            TarEntry::Hardlink(
                "ort-1/lib/libonnxruntime_providers_shared.so",
                "ort-1/lib/libonnxruntime.so.1",
            ),
        ],
    );
    let dest = dir.join("ok");
    let got = ort_tgz(&a, &dest, Limits::default()).unwrap();
    // The symlink is recreated; the flat ORT layout never recreates hard links (only the
    // OpenVINO layout maps them, within one directory).
    assert_eq!(got, set(&["libonnxruntime.so", "libonnxruntime.so.1"]));
    assert_eq!(
        std::fs::read(dest.join("libonnxruntime.so")).unwrap(),
        b"lib"
    );
    assert!(
        dest.join("libonnxruntime_providers_shared.so")
            .symlink_metadata()
            .is_err()
    );
}

#[test]
fn zip_refuses_dotdot_absolute_and_setuid_entries() {
    let dir = TempDir::new("zip-refuse");
    let good: (&str, &[u8], Option<u32>) =
        ("nvidia/cudnn/lib/libcudnn.so.9", b"cudnn", Some(0o644));
    let a = dir.join("dotdot.whl");
    zip_with_modes(&a, &[good, ("nvidia/../evil/lib/libevil.so.1", b"x", None)]);
    let dest = dir.join("dotdot");
    refused(wheel_zip(&a, &dest, Limits::default()), "`..`");
    assert!(!dest.join("libcudnn.so.9").exists() || !dir.join("evil").exists());
    let a = dir.join("abs.whl");
    zip_with_modes(&a, &[("/nvidia/cudnn/lib/libcudnn.so.9", b"x", None)]);
    refused(
        wheel_zip(&a, &dir.join("abs"), Limits::default()),
        "absolute",
    );
    let a = dir.join("suid.whl");
    zip_with_modes(
        &a,
        &[("nvidia/cudnn/lib/libcudnn.so.9", b"x", Some(0o4755))],
    );
    // The zip reader itself strips the special bits from `unix_mode()`, and no entry
    // mode is ever applied to a written file: the file lands as a plain file.
    let dest = dir.join("suid");
    assert_eq!(
        wheel_zip(&a, &dest, Limits::default()).unwrap(),
        set(&["libcudnn.so.9"])
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(dest.join("libcudnn.so.9"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o6000, 0, "{mode:o}");
    }
    // An unwanted entry's mode does not matter; a symlink entry is skipped.
    let a = dir.join("ok.whl");
    zip_with_modes(
        &a,
        &[
            good,
            ("nvidia/cudnn/include/tool", b"x", Some(0o4755)),
            (
                "nvidia/cudnn/lib/libcudnn_link.so.9",
                b"libcudnn.so.9",
                Some(0o120777),
            ),
        ],
    );
    let dest = dir.join("ok");
    assert_eq!(
        wheel_zip(&a, &dest, Limits::default()).unwrap(),
        set(&["libcudnn.so.9"])
    );
    assert!(dest.join("libcudnn_link.so.9").symlink_metadata().is_err());
}

#[test]
fn decompressed_size_ceilings_are_enforced_while_streaming() {
    let dir = TempDir::new("limits");
    let big = vec![0u8; 10_000];
    let small = Limits {
        entry_bytes: 4_000,
        total_bytes: 1 << 20,
    };
    // Per-file ceiling, tar.gz: the file is removed and nothing is installed.
    let a = dir.join("big.tgz");
    tgz_with(
        &a,
        &[TarEntry::File("ort-1/lib/libonnxruntime.so", &big, 0o644)],
    );
    let dest = dir.join("tgz");
    refused(ort_tgz(&a, &dest, small), "per file");
    assert!(std::fs::read_dir(&dest).unwrap().next().is_none());
    // Per-file ceiling, zip, with a header that lies (the zip writer stores the real
    // size; the check counts bytes while streaming regardless).
    let a = dir.join("big.whl");
    zip_with_modes(&a, &[("nvidia/cudnn/lib/libcudnn.so.9", &big, None)]);
    refused(wheel_zip(&a, &dir.join("zip"), small), "per file");
    // Exactly the ceiling is fine.
    let exact = Limits {
        entry_bytes: big.len() as u64,
        total_bytes: 1 << 20,
    };
    assert_eq!(
        wheel_zip(&a, &dir.join("exact"), exact).unwrap(),
        set(&["libcudnn.so.9"])
    );
    // Total ceiling across files.
    let a = dir.join("many.whl");
    zip_with_modes(
        &a,
        &[
            ("nvidia/cudnn/lib/libcudnn.so.9", &big, None),
            ("nvidia/cublas/lib/libcublas.so.12", &big, None),
            ("nvidia/cufft/lib/libcufft.so.11", &big, None),
        ],
    );
    let total = Limits {
        entry_bytes: 1 << 20,
        total_bytes: 25_000,
    };
    refused(wheel_zip(&a, &dir.join("total"), total), "archive total");
    let roomy = Limits {
        entry_bytes: 1 << 20,
        total_bytes: 30_000,
    };
    assert_eq!(wheel_zip(&a, &dir.join("roomy"), roomy).unwrap().len(), 3);
    // The defaults are generous enough for every pinned archive.
    const { assert!(MAX_ENTRY_BYTES >= 2 << 30 && MAX_TOTAL_BYTES >= MAX_ENTRY_BYTES) };
}

/// RS-13: the temp file is `<full name>.partial`, not `with_extension` (which would cut a
/// versioned soname at its last dot), and it is gone once the entry is in place.
#[test]
fn write_entry_keeps_the_full_name_for_the_partial_file() {
    let dir = TempDir::new("partial-name");
    struct Probe<'a> {
        dir: &'a Path,
        seen: bool,
    }
    impl Read for Probe<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.seen {
                return Ok(0);
            }
            self.seen = true;
            assert!(self.dir.join("libonnxruntime.so.1.24.4.partial").is_file());
            assert!(!self.dir.join("libonnxruntime.so.1.24.partial").exists());
            buf[..3].copy_from_slice(b"lib");
            Ok(3)
        }
    }
    let mut probe = Probe {
        dir: &dir,
        seen: false,
    };
    let mut budget = Budget::new(Limits::default(), None);
    let n = write_entry(&dir, "libonnxruntime.so.1.24.4", &mut probe, &mut budget).unwrap();
    assert!(probe.seen);
    assert_eq!(n, 3);
    assert_eq!(
        std::fs::read(dir.join("libonnxruntime.so.1.24.4")).unwrap(),
        b"lib"
    );
    let names: Vec<_> = std::fs::read_dir(&*dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names, ["libonnxruntime.so.1.24.4"]);
}

/// Only the extracted file itself is made executable, never what a link in its place names.
#[cfg(unix)]
#[test]
fn uv_is_made_executable_through_no_link() {
    use std::os::unix::fs::PermissionsExt;
    let d = crate::test_dirs::TempDir::new("uv-link");
    let target = d.join("theirs");
    std::fs::write(&target, b"x").unwrap();
    std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o600)).unwrap();
    std::os::unix::fs::symlink(&target, d.join("uv")).unwrap();
    let got = BTreeSet::from(["uv".to_string()]);
    let e = format!("{:#}", uv_check(false, &d, &got).unwrap_err());
    assert!(e.contains("is a link"), "{e}");
    let mode = std::fs::metadata(&target).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600);
}
