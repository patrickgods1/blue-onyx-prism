//! Tests of what [`super`] keeps to itself: the text for an ignored OpenVINO folder and the preload
//! order.

#[cfg(not(windows))]
use super::super::loader::original_path;
use super::*;

#[test]
fn install_dir_override_is_explained() {
    let env = Path::new("/no-such-folder/openvino_2024");
    let cfg = Path::new("/srv/bop/openvino");
    let w = install_dir_override_warning(env, Some(cfg), None, false).unwrap();
    assert!(
        w.contains("configured OpenVINO folder /srv/bop/openvino is ignored")
            && w.contains("OPENVINO_INSTALL_DIR is set to /no-such-folder/openvino_2024")
            && w.contains("although OpenVINO is not there")
            && w.contains("setupvars")
            && w.contains("unset OPENVINO_INSTALL_DIR"),
        "{w}"
    );
    let there = crate::test_dirs::TempDir::new("override");
    crate::test_dirs::put_openvino(&there);
    let w = install_dir_override_warning(&there, Some(cfg), None, false).unwrap();
    assert!(w.contains("so OpenVINO loads from there"), "{w}");
    let w = install_dir_override_warning(env, None, Some(cfg), false).unwrap();
    assert!(
        w.starts_with("bundled OpenVINO runtime /srv/bop/openvino"),
        "{w}"
    );
    assert_eq!(install_dir_override_warning(env, None, None, false), None);
    assert_eq!(
        install_dir_override_warning(env, Some(env), None, false),
        None
    );
    // This process set the variable for an earlier `openvino_dir`: nobody has to unset it.
    assert_eq!(
        install_dir_override_warning(env, Some(cfg), None, true),
        None
    );
    // Outside Windows PATH is never changed, so children need no override.
    #[cfg(not(windows))]
    assert_eq!(original_path(), None);
}

#[cfg(unix)]
#[test]
fn preload_plan_orders_tbb_then_openvino() {
    let root = crate::test_dirs::TempDir::new("libs");
    let lib = root.join(if cfg!(target_os = "macos") {
        "runtime/lib/arm64/Release"
    } else {
        "runtime/lib/intel64"
    });
    let tbb = root.join("runtime/3rdparty/tbb/lib");
    std::fs::create_dir_all(&lib).unwrap();
    std::fs::create_dir_all(&tbb).unwrap();
    let (ov, ovc, t) = if cfg!(target_os = "macos") {
        (
            "libopenvino.2640.dylib",
            "libopenvino_c.dylib",
            "libtbb.12.dylib",
        )
    } else {
        ("libopenvino.so.2640", "libopenvino_c.so", "libtbb.so.12")
    };
    for (d, n) in [(&lib, ov), (&lib, ovc), (&tbb, t)] {
        std::fs::write(d.join(n), b"").unwrap();
    }
    assert_eq!(preload_plan(&root), vec![tbb.join(t), lib.join(ov)]);
    // Without openvino_c the dir is not an install dir.
    std::fs::remove_file(lib.join(ovc)).unwrap();
    assert!(preload_plan(&root).is_empty());
}

/// A folder that is not there yet is known in another spelling too.
#[test]
fn a_missing_folder_is_the_same_through_a_link() {
    let dir = crate::test_dirs::TempDir::new("same-folder");
    let (root, link) = (dir.join("data"), dir.join("link"));
    std::fs::create_dir_all(&root).unwrap();
    crate::test_dirs::link_dir(&root, &link);
    // The second one: the folder above it is missing as well.
    for name in ["openvino", "new/openvino"] {
        let (a, b) = (root.join(name), link.join(name));
        assert!(same_folder(&a, &b), "{name}, missing");
        assert!(!same_folder(&a, &link.join("other")), "{name}");
        assert_eq!(
            same_folder(&a, &link.join("OpenVINO")),
            cfg!(windows) && name == "openvino"
        );
        std::fs::create_dir_all(&a).unwrap();
        assert!(same_folder(&a, &b), "{name}, there");
        std::fs::remove_dir(&a).unwrap();
    }
}
