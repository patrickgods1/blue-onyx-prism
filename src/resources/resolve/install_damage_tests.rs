//! Tests of damaged installs ([`super`]): a lost file or a cut manifest is not installed.

use super::*;

/// An install with one listed file; returns that file.
fn install(dir: &Path, id: &str) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let file = dir.join("runtime.bin");
    std::fs::write(&file, b"library").unwrap();
    let manifest = serde_json::json!({
        "id": id, "version": "1", "sha256": [], "files": ["runtime.bin"],
    });
    std::fs::write(
        dir.join(super::super::manager::MANIFEST_FILE),
        manifest.to_string(),
    )
    .unwrap();
    file
}

/// The CPU / CoreML ONNX Runtime pins moved from the GitHub release archives to the
/// `Microsoft.ML.OnnxRuntime` NuGet package of the same version: an install made from the old
/// archive (its manifest records that archive's SHA-256) stays installed at the catalog's
/// version, with no update offered, and the manager agrees. Only the id, the version and the
/// listed files count, never the part hashes, so a change of source alone downloads nothing.
#[test]
fn a_same_version_install_from_the_old_archive_stays_current() {
    // SHA-256 of `onnxruntime-linux-x64-1.24.4.tgz`, the GitHub-era pin.
    const OLD_ARCHIVE: &str = "3a211fbea252c1e66290658f1b735b772056149f28321e71c308942cdb54b747";
    let root = crate::test_dirs::TempDir::new("resolve");
    let config = Config::default();
    let flavor = Flavor::Cpu;
    let res = catalog::onnxruntime("linux", "x86_64", flavor).unwrap();
    assert_ne!(res.parts[0].sha256, OLD_ARCHIVE, "the pin moved");
    let dir = root.join(flavor.dest());
    std::fs::create_dir_all(dir.join("licenses/onnxruntime")).unwrap();
    let files = [
        ("libonnxruntime.so.1.24.4", "library"),
        ("libonnxruntime_providers_shared.so", "shared"),
        ("licenses/onnxruntime/LICENSE", "MIT"),
        (
            super::super::extract::VERSION_FILE,
            catalog::ONNXRUNTIME_VERSION,
        ),
        (crate::backend::libs::ORT_FLAVOR_FILE, flavor.as_str()),
    ];
    for (f, text) in files {
        std::fs::write(dir.join(f), text).unwrap();
    }
    let sizes: serde_json::Map<String, serde_json::Value> = files
        .iter()
        .map(|(f, text)| (f.to_string(), text.len().into()))
        .collect();
    let manifest = serde_json::json!({
        "id": res.id, "version": res.version, "sha256": [OLD_ARCHIVE],
        "files": files.iter().map(|(f, _)| *f).collect::<Vec<_>>(), "sizes": sizes,
    });
    std::fs::write(
        dir.join(super::super::manager::MANIFEST_FILE),
        manifest.to_string(),
    )
    .unwrap();

    let found = detect_installed(&config, &root, None);
    assert!(found.resources.contains(res.id));
    assert_eq!(found.installed_version(res.id), Some(res.version));
    assert!(!found.outdated(res));
    assert!(super::super::manager::is_installed(res, &dir));
}

/// Antivirus or a user removed a runtime library and left the manifest: it is not installed,
/// so the next provision downloads it again instead of reporting Installed.
#[test]
fn a_runtime_that_lost_a_file_is_not_installed() {
    if !crate::test_dirs::in_own_process(
        "resources::resolve::install_damage_tests::a_runtime_that_lost_a_file_is_not_installed",
    ) {
        return;
    }
    let root = crate::test_dirs::TempDir::new("resolve");
    let config = Config::default();
    let flavor = Flavor::Cpu;
    let installs = [
        (
            root.join(crate::backend::libs::BUNDLED_DIR_NAME),
            catalog::OPENVINO_RUNTIME_ID,
        ),
        (root.join(flavor.dest()), flavor.resource_id()),
        (root.join(catalog::CUDA_LIBS_DEST), catalog::CUDA_LIBS_ID),
    ];
    let files: Vec<PathBuf> = installs.iter().map(|(d, id)| install(d, id)).collect();
    let found = detect_installed(&config, &root, None);
    for (_, id) in &installs {
        assert!(found.resources.contains(*id), "{id} intact");
    }
    for f in &files {
        std::fs::remove_file(f).unwrap();
    }
    let found = detect_installed(&config, &root, None);
    for (_, id) in &installs {
        assert!(!found.resources.contains(*id), "{id} lost its file");
    }
}

/// One rule for OpenVINO and an ONNX Runtime flavor (audit 2026-11, QA-019): a manifest cut
/// short (a crash, a full disk) beside a `VERSION` file is a damaged install, not a legacy
/// one; without any manifest the `VERSION` file still speaks for an install from before the
/// manager.
#[test]
fn a_truncated_manifest_beside_version_is_not_installed() {
    if !crate::test_dirs::in_own_process(
        "resources::resolve::install_damage_tests::a_truncated_manifest_beside_version_is_not_installed",
    ) {
        return;
    }
    let root = crate::test_dirs::TempDir::new("resolve");
    let config = Config::default();
    let flavor = Flavor::Cpu;
    let installs = [
        (
            root.join(crate::backend::libs::BUNDLED_DIR_NAME),
            catalog::OPENVINO_RUNTIME_ID,
        ),
        (root.join(flavor.dest()), flavor.resource_id()),
    ];
    for (dir, id) in &installs {
        install(dir, id);
        std::fs::write(dir.join("VERSION"), "1\n").unwrap();
        std::fs::write(
            dir.join(crate::backend::libs::ORT_FLAVOR_FILE),
            flavor.as_str(),
        )
        .unwrap();
        let manifest = dir.join(super::super::manager::MANIFEST_FILE);
        let bytes = std::fs::read(&manifest).unwrap();
        std::fs::write(&manifest, &bytes[..bytes.len() / 2]).unwrap();
    }
    let found = detect_installed(&config, &root, None);
    for (dir, id) in &installs {
        assert!(!found.resources.contains(*id), "{id}: damaged manifest");
        assert!(!installed_in(dir, id), "{id}");
    }
    // No manifest at all: the VERSION file (OpenVINO) or the flavor marker (ORT) speaks.
    for (dir, _) in &installs {
        std::fs::remove_file(dir.join(super::super::manager::MANIFEST_FILE)).unwrap();
    }
    let found = detect_installed(&config, &root, None);
    for (_, id) in &installs {
        assert!(found.resources.contains(*id), "{id}: legacy install");
    }
}

/// A flavor whose manifest names it but whose files went is never marked active.
#[test]
fn a_damaged_flavor_is_never_marked_active() {
    let root = crate::test_dirs::TempDir::new("resolve");
    let flavor = Flavor::Cpu;
    let dir = root.join(flavor.dest());
    let file = install(&dir, flavor.resource_id());
    let resolution = Resolution {
        needs: Vec::new(),
        optional: Vec::new(),
        models: Vec::new(),
        ort_flavor: Some(flavor),
        active_ort: None,
        ort_pinned: false,
        auto_download: true,
        fetch: None,
    };
    let ort_root = root.join(crate::backend::libs::ORT_DIR_NAME);
    std::fs::remove_file(&file).unwrap();
    assert_eq!(
        super::super::manager::apply_ort_activation(&resolution, &root).unwrap(),
        None
    );
    assert_eq!(crate::backend::libs::read_active_flavor(&ort_root), None);
    // Intact: marked.
    install(&dir, flavor.resource_id());
    assert_eq!(
        super::super::manager::apply_ort_activation(&resolution, &root).unwrap(),
        Some(flavor)
    );
    assert_eq!(
        crate::backend::libs::read_active_flavor(&ort_root).as_deref(),
        Some(flavor.as_str())
    );
}
