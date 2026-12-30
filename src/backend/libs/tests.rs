//! Tests of the runtime library lookup ([`super`]): which folders and files are picked, the preload
//! order, the CUDA libraries and the messages.

use super::*;
#[cfg(unix)]
use std::path::PathBuf;

/// A folder without the library ties the process to nothing, so another one can still be used.
/// Windows is tied before the library loads: the finder is told the folder through
/// `OPENVINO_INSTALL_DIR`, which later calls leave as it is.
#[test]
fn only_a_folder_with_a_library_is_fixed() {
    if !crate::test_dirs::in_own_process(
        "backend::libs::tests::only_a_folder_with_a_library_is_fixed",
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("openvino-empty");
    for folder in [dir.join("not-there"), dir.to_path_buf()] {
        prepare_environment(Some(&folder)).unwrap();
        assert!(!openvino_folder_fixed(), "{}", folder.display());
        assert_eq!(std::env::var_os(ENV_INSTALL_DIR), None);
    }
    // The same folder once its library is there (one that does not load).
    crate::test_dirs::put_openvino(&dir);
    prepare_environment(Some(&dir)).unwrap();
    assert_eq!(openvino_folder_fixed(), cfg!(windows));
}

/// Once a library is held, loading another one succeeds and does nothing: the folder chosen then is
/// not what this process runs on. (On Windows the finder is told the folder instead.)
#[cfg(unix)]
#[test]
fn a_folder_chosen_after_the_load_is_not_recorded() {
    let system = crate::test_dirs::TempDir::new("openvino-system");
    crate::test_dirs::put_openvino(&system);
    if !crate::test_dirs::in_own_process_with(
        "backend::libs::tests::a_folder_chosen_after_the_load_is_not_recorded",
        &[("INTEL_OPENVINO_DIR", &system)],
    ) {
        return;
    }
    // Found, but nothing is loaded: no library to name.
    note_loaded();
    assert_eq!(*LOADED_OPENVINO_C.lock_recover(), None);
    crate::test_dirs::hold_a_library();
    let dir = crate::test_dirs::TempDir::new("openvino-chosen");
    crate::test_dirs::put_openvino(&dir);
    prepare_environment(Some(&dir)).unwrap();
    assert_eq!(*LOADED_OPENVINO_C.lock_recover(), None);
    note_loaded();
    let found = openvino_sys::library::find();
    assert!(found.is_some());
    assert_eq!(loaded_openvino_c(), found);
}

/// A library that was loaded before the core failed is named, not called missing, and another one
/// found now is not taken for it.
#[cfg(unix)]
#[test]
fn a_held_library_that_does_not_work_is_named() {
    let other = crate::test_dirs::TempDir::new("openvino-other");
    crate::test_dirs::put_openvino(&other);
    if !crate::test_dirs::in_own_process_with(
        "backend::libs::tests::a_held_library_that_does_not_work_is_named",
        &[("INTEL_OPENVINO_DIR", &other)],
    ) {
        return;
    }
    let other = openvino_sys::library::find().unwrap();
    let lib = PathBuf::from("/data/openvino/libopenvino_c.so");
    // Nothing is held: nothing is recorded, and what is found is named.
    note_held(&lib);
    let text = diagnostics();
    assert!(!text.contains("This process holds"), "{text}");
    assert!(
        text.contains(&format!("Found {}", other.display())),
        "{text}"
    );

    crate::test_dirs::hold_a_library();
    let unknown = diagnostics();
    note_held(&lib);
    note_held(&other);
    let known = diagnostics();
    let named = format!("This process holds {}: ", lib.display());
    assert!(known.starts_with(&named), "{known}");
    assert!(unknown.contains("whose path is not known"), "{unknown}");
    for text in [unknown, known] {
        assert!(
            text.contains("only after a restart of the service"),
            "{text}"
        );
        assert!(text.contains("setup-openvino"), "{text}");
        assert!(!text.contains("NOT found"), "{text}");
        assert!(!text.contains(&other.display().to_string()), "{text}");
    }
}

/// A library that is there but does not load is not called missing.
#[cfg(unix)]
#[test]
fn a_library_that_does_not_load_is_not_called_missing() {
    if !crate::test_dirs::in_own_process(
        "backend::libs::tests::a_library_that_does_not_load_is_not_called_missing",
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("openvino-broken");
    crate::test_dirs::put_openvino(&dir);
    prepare_environment(Some(&dir)).unwrap();
    let text = diagnostics();
    let lib = dir.join("runtime/lib/intel64").join(openvino_c_file_name());
    assert!(text.contains(&format!("Found {}", lib.display())), "{text}");
    assert!(!text.contains("NOT found"), "{text}");
    // Gone again: the next try has nothing to load.
    std::fs::remove_dir_all(dir.join("runtime")).unwrap();
    prepare_environment(Some(&dir)).unwrap();
    assert!(!diagnostics().contains("Found "));
}

/// While the variable decides, a download does not help, also when what it names does not load.
#[test]
fn a_download_is_not_advised_where_the_variable_decides() {
    let empty = crate::test_dirs::TempDir::new("openvino-variable");
    if !crate::test_dirs::in_own_process_with(
        "backend::libs::tests::a_download_is_not_advised_where_the_variable_decides",
        &[(ENV_INSTALL_DIR, &empty)],
    ) {
        return;
    }
    let named = std::env::var_os(ENV_INSTALL_DIR).unwrap();
    for there in [false, true] {
        if there {
            crate::test_dirs::put_openvino(std::path::Path::new(&named));
        }
        let text = diagnostics();
        assert_eq!(text.contains("NOT found"), !there, "{text}");
        assert!(!text.contains("to download OpenVINO"), "{text}");
        assert!(text.contains("correct or unset the variable"), "{text}");
    }
}

#[test]
fn dl_error_keeps_the_os_cause() {
    // SAFETY: the file does not exist, so nothing is loaded and no initializer runs.
    let e = unsafe { libloading::Library::new("bop-no-such-library-xyz.so") }
        .expect_err("a missing library must not load");
    let text = dl_error(&e);
    assert!(text.len() > e.to_string().len(), "{text}");
}

#[test]
fn leaked_system_libraries_give_typed_symbols() {
    // SAFETY: the file does not exist, so nothing is loaded and no initializer runs.
    assert!(unsafe { leak_system("bop-no-such-library-xyz.so") }.is_err());
    // The C runtime every process already has loaded; loading it again runs nothing new.
    #[cfg(target_os = "macos")]
    let (name, func): (&str, &[u8]) = ("libSystem.B.dylib", b"strlen\0");
    #[cfg(all(unix, not(target_os = "macos")))]
    let (name, func): (&str, &[u8]) = ("libc.so.6", b"strlen\0");
    #[cfg(windows)]
    let (name, func): (&str, &[u8]) = ("kernel32.dll", b"lstrlenA\0");
    #[cfg(unix)]
    type Len = unsafe extern "C" fn(*const std::ffi::c_char) -> usize;
    #[cfg(windows)]
    type Len = unsafe extern "system" fn(*const std::ffi::c_char) -> i32;
    // SAFETY: as above.
    let lib = unsafe { leak_system(name) }.unwrap();
    // SAFETY: `Len` is the C signature of that function.
    let len = unsafe { static_symbol::<Len>(lib, func) }.unwrap();
    // SAFETY: a NUL-terminated string.
    let n = unsafe { len(c"prism".as_ptr()) };
    assert_eq!(n, 5);
    // SAFETY: the type does not matter for a symbol that is not there.
    let missing = unsafe { static_symbol::<Len>(lib, b"bop_no_such_symbol\0") };
    assert!(missing.is_err());
}

#[test]
fn picks_soname_style_files() {
    let linux = [
        "libopenvino.so",
        "libopenvino.so.2026.4.0",
        "libopenvino.so.2640",
        "libopenvino_c.so",
        "libopenvino_c.so.2640",
        "libopenvino_intel_cpu_plugin.so",
        "libopenvino_onnx_frontend.so.2640",
        "cache.json",
    ];
    assert_eq!(
        pick_library(&linux, "openvino"),
        Some("libopenvino.so.2640")
    );
    assert_eq!(
        pick_library(&linux, "openvino_c"),
        Some("libopenvino_c.so.2640")
    );
    let tbb = [
        "libtbb.so",
        "libtbb.so.12",
        "libtbb.so.12.13",
        "libtbbmalloc.so.2",
        "libtbbmalloc_proxy.so.2",
        "libtbbbind_2_5.so.3",
        "libhwloc.so.15",
    ];
    assert_eq!(pick_library(&tbb, "tbb"), Some("libtbb.so.12"));
    let mac = [
        "libopenvino.dylib",
        "libopenvino.2026.4.0.dylib",
        "libopenvino.2640.dylib",
        "libopenvino_c.2640.dylib",
        "libopenvino_arm_cpu_plugin.so",
        "libtbb.12.13.dylib",
        "libtbb.12.dylib",
        "libtbb.dylib",
    ];
    assert_eq!(
        pick_library(&mac, "openvino"),
        Some("libopenvino.2640.dylib")
    );
    assert_eq!(pick_library(&mac, "tbb"), Some("libtbb.12.dylib"));
    // Unversioned fallback; nothing when absent; never a sibling library.
    assert_eq!(pick_library(&["libtbb.so"], "tbb"), Some("libtbb.so"));
    assert_eq!(
        pick_library(&["libtbbmalloc.so.2", "libtbb.so.x"], "tbb"),
        None
    );
    assert_eq!(pick_library(&[], "openvino"), None);
}

#[test]
fn diagnostics_mentions_library() {
    let d = diagnostics();
    assert!(d.contains(&openvino_c_file_name()));
    assert!(d.contains("OPENVINO_INSTALL_DIR"));
}

#[test]
fn picks_onnxruntime_library() {
    let mac = [
        "libonnxruntime.1.24.4.dylib",
        "libonnxruntime_providers_shared.dylib",
        "flavor.txt",
    ];
    assert_eq!(
        pick_ort_library(&mac, "libonnxruntime.dylib"),
        Some("libonnxruntime.1.24.4.dylib")
    );
    let mac_plain = ["libonnxruntime.1.24.4.dylib", "libonnxruntime.dylib"];
    assert_eq!(
        pick_ort_library(&mac_plain, "libonnxruntime.dylib"),
        Some("libonnxruntime.dylib")
    );
    let linux = [
        "libonnxruntime.so.1.24.4",
        "libonnxruntime.so.1",
        "libonnxruntime_providers_cuda.so",
        "libonnxruntime_providers_shared.so",
    ];
    assert_eq!(
        pick_ort_library(&linux, "libonnxruntime.so"),
        Some("libonnxruntime.so.1")
    );
    let win = [
        "onnxruntime.dll",
        "onnxruntime_providers_shared.dll",
        "DirectML.dll",
    ];
    assert_eq!(
        pick_ort_library(&win, "onnxruntime.dll"),
        Some("onnxruntime.dll")
    );
    assert_eq!(
        pick_ort_library(&["onnxruntime_providers_cuda.dll"], "onnxruntime.dll"),
        None
    );
    assert_eq!(
        pick_ort_library(&["libonnxruntime_providers_cuda.so"], "libonnxruntime.so"),
        None
    );
}

#[test]
fn onnxruntime_lookup_order() {
    let root = crate::test_dirs::TempDir::unmade("ortlib");
    let (a, b, c) = (root.join("a"), root.join("b"), root.join("c"));
    for d in [&a, &b, &c] {
        std::fs::create_dir_all(d).unwrap();
    }
    let lib = ort_library_file_name();
    std::fs::write(b.join(lib), b"").unwrap();
    std::fs::write(c.join(lib), b"").unwrap();
    std::fs::write(c.join(ORT_FLAVOR_FILE), " CoreML\n").unwrap();

    // Explicit dir without a library falls through to the env path.
    let r = find_onnxruntime_from(Some(&a), Some(&b), &c);
    assert_eq!(r.library, Some(b.join(lib)));
    assert_eq!(r.source, OrtSource::Env);
    assert_eq!(r.checked.len(), 2);
    assert!(r.checked[0].contains("no ONNX Runtime library inside"));
    // Explicit dir with a library wins; a file path works too.
    assert_eq!(
        find_onnxruntime_from(Some(&c), Some(&b), &a).library,
        Some(c.join(lib))
    );
    assert_eq!(
        find_onnxruntime_from(None, Some(&b.join(lib)), &c).library,
        Some(b.join(lib))
    );
    // Default dir last; nothing found anywhere.
    assert_eq!(
        find_onnxruntime_from(None, None, &c).library,
        Some(c.join(lib))
    );
    let none = find_onnxruntime_from(Some(&root.join("missing")), None, &a);
    assert_eq!(none.library, None);
    let source = |named, env| find_onnxruntime_from(named, env, &c).source;
    assert_eq!(
        source(Some(b.as_path()), Some(b.as_path())),
        OrtSource::Config
    );
    assert_eq!(
        source(Some(a.as_path()), Some(a.as_path())),
        OrtSource::Root
    );
    assert!(
        none.checked[0].contains("does not exist"),
        "{:?}",
        none.checked
    );
    // The install hint names the root that was searched, not the exe dir.
    let msg = none.not_found_message();
    assert!(msg.ends_with(&format!("into {}", a.display())), "{msg}");
    assert_eq!(read_ort_flavor(&c).as_deref(), Some("coreml"));
    assert_eq!(read_ort_flavor(&a), None);
    assert!(default_onnxruntime_dir().ends_with(ORT_DIR_NAME));
}

/// S2: the config's `onnxruntime_dir` must be a folder; only `ORT_DYLIB_PATH`, which the
/// web UI cannot touch, may name a file.
#[test]
fn onnxruntime_dir_in_the_config_refuses_a_file() {
    let root = crate::test_dirs::TempDir::unmade("ortfile");
    let (a, b) = (root.join("a"), root.join("b"));
    std::fs::create_dir_all(&a).unwrap();
    std::fs::create_dir_all(&b).unwrap();
    let lib = ort_library_file_name();
    std::fs::write(a.join(lib), b"").unwrap();
    std::fs::write(b.join(lib), b"").unwrap();
    let file = a.join(lib);

    // Refused, with the reason in the list of what was checked; the search goes on.
    let r = find_onnxruntime_from(Some(&file), None, &root.join("empty"));
    assert_eq!(r.library, None);
    assert!(
        r.checked[0].contains("is a file, not a folder"),
        "{:?}",
        r.checked
    );
    assert!(r.checked[0].contains("ORT_DYLIB_PATH"), "{:?}", r.checked);
    let r = find_onnxruntime_from(Some(&file), None, &b);
    assert_eq!(r.library, Some(b.join(lib)));
    // The same library through its folder, and a file through the environment, are fine.
    assert_eq!(
        find_onnxruntime_from(Some(&a), None, &b).library,
        Some(a.join(lib))
    );
    let r = find_onnxruntime_from(None, Some(&file), &root.join("empty"));
    assert_eq!(r.library, Some(file.clone()));
}

#[test]
fn cuda_library_families_and_order() {
    assert_eq!(
        cuda_lib_family("libcublasLt.so.12", false).as_deref(),
        Some("cublaslt")
    );
    assert_eq!(
        cuda_lib_family("cublasLt64_12.dll", true).as_deref(),
        Some("cublaslt")
    );
    assert_eq!(
        cuda_lib_family("cudnn_graph64_9.dll", true).as_deref(),
        Some("cudnn_graph")
    );
    assert_eq!(
        cuda_lib_family("libcudnn.so.9", false).as_deref(),
        Some("cudnn")
    );
    assert_eq!(
        cuda_lib_family("nvrtc-builtins64_128.dll", true).as_deref(),
        Some("nvrtc-builtins")
    );
    assert_eq!(
        cuda_lib_family("nvJitLink_120_0.dll", true).as_deref(),
        Some("nvjitlink")
    );
    assert_eq!(cuda_lib_family("VERSION", false), None);
    assert_eq!(cuda_lib_family("cudnn.h", true), None);
    assert_eq!(cuda_lib_family(".installed.json", true), None);

    let linux = [
        "libcudnn.so.9",
        "libcudnn_ops.so.9",
        "libcublas.so.12",
        "libcublasLt.so.12",
        "libcudnn_graph.so.9",
        "libcufft.so.11",
        "libnvJitLink.so.12",
        "libcudart.so.12",
        "libcurand.so.10",
        "libnvrtc.so.12",
        "libcudnn_engines_precompiled.so.9",
        "VERSION",
        ".installed.json",
    ];
    assert_eq!(
        cuda_preload_order(&linux, false),
        [
            "libcudart.so.12",
            "libnvJitLink.so.12",
            "libnvrtc.so.12",
            "libcublasLt.so.12",
            "libcublas.so.12",
            "libcufft.so.11",
            "libcurand.so.10",
            "libcudnn_graph.so.9",
            "libcudnn_engines_precompiled.so.9",
            "libcudnn_ops.so.9",
            "libcudnn.so.9",
        ]
    );
    let win = [
        "cudnn64_9.dll",
        "cublas64_12.dll",
        "cublasLt64_12.dll",
        "cudart64_12.dll",
        "cudnn_cnn64_9.dll",
        "zlibwapi.dll",
    ];
    assert_eq!(
        cuda_preload_order(&win, true),
        [
            "cudart64_12.dll",
            "cublasLt64_12.dll",
            "cublas64_12.dll",
            "cudnn_cnn64_9.dll",
            "zlibwapi.dll",
            "cudnn64_9.dll",
        ]
    );
    assert_eq!(cuda_core_libs(false)[2], "libcudnn.so.9");
    // The catalog installs `nvidia-cuda-libs` where the loader looks.
    assert_eq!(
        crate::resources::catalog::CUDA_LIBS_DEST,
        format!("{ORT_DIR_NAME}/{CUDA_LIBS_DIR_NAME}")
    );
}

// Unix path layout (absolute `/...` paths, lib64 / ld.so.conf dirs).
#[cfg(unix)]
#[test]
fn cuda_search_dirs_skip_relative_entries_and_dedupe() {
    use std::ffi::OsString;
    let extra = PathBuf::from("/opt/ort/cuda");
    let home = OsString::from("/opt/cuda");
    let lp = std::env::join_paths([
        PathBuf::from("/opt/ort/cuda"),
        PathBuf::from("."),
        PathBuf::from(""),
        PathBuf::from("relative/dir"),
        PathBuf::from("/usr/local/cuda/lib64"),
        PathBuf::from("/home/me/lib"),
    ])
    .unwrap();
    let dirs = cuda_search_dirs(&[&extra], (Some(&home), Some(&lp)), false, true);
    assert_eq!(dirs[0], extra);
    assert_eq!(dirs[1], PathBuf::from("/opt/cuda/lib64"));
    assert_eq!(dirs[2], PathBuf::from("/opt/cuda/lib"));
    assert_eq!(dirs[3], PathBuf::from("/usr/local/cuda/lib64"));
    assert_eq!(dirs[4], PathBuf::from("/home/me/lib"));
    assert!(dirs.contains(&PathBuf::from("/usr/lib/x86_64-linux-gnu")));
    assert!(dirs.iter().all(|d| d.is_absolute()), "{dirs:?}");
    assert_eq!(
        dirs.iter().filter(|d| **d == extra).count(),
        1,
        "deduplicated"
    );
    // Windows: `<CUDA_PATH>/bin`, no Linux defaults; macOS: no defaults at all.
    let win = cuda_search_dirs(&[], (Some(&home), None), true, false);
    assert_eq!(win, vec![PathBuf::from("/opt/cuda").join("bin")]);
    assert!(cuda_search_dirs(&[], (None, None), false, false).is_empty());
    // A library that is not in any directory is not loaded (and nothing is probed by name).
    let e = probe_cuda_library("bop-no-such-cuda-lib.so", &[&extra]).unwrap_err();
    assert!(e.contains("not found in"), "{e}");
    assert!(e.contains("/opt/ort/cuda"), "{e}");
}

/// A relative or empty `CUDA_PATH` (the working directory) names no folder.
#[test]
fn a_relative_cuda_path_is_skipped() {
    use std::ffi::OsStr;
    for windows in [true, false] {
        for home in ["cuda", "", "."] {
            let dirs = cuda_search_dirs(&[], (Some(OsStr::new(home)), None), windows, false);
            assert!(dirs.is_empty(), "{home:?}: {dirs:?}");
        }
    }
}

#[test]
fn cuda_preload_of_an_empty_dir_reports_nothing() {
    // The process keeps the result.
    if !crate::test_dirs::in_own_process(
        "backend::libs::tests::cuda_preload_of_an_empty_dir_reports_nothing",
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("cudalibs");
    assert!(!cuda_libs_tried());
    let r = preload_cuda_libs(&dir).unwrap();
    assert!(r.loaded.is_empty() && r.failed.is_empty(), "{r:?}");
    assert!(cuda_libs_tried() && cuda_libs_preloaded().is_none());
}

#[test]
fn per_flavor_dirs_and_active_file() {
    let root = crate::test_dirs::TempDir::unmade("ortflv");
    let lib = ort_library_file_name();
    for f in ["cpu", "cuda"] {
        std::fs::create_dir_all(root.join(f)).unwrap();
        std::fs::write(root.join(f).join(lib), b"").unwrap();
    }
    // No active.txt, no flat library: the first per-flavor dir in order (cuda).
    assert_eq!(
        find_onnxruntime_from(None, None, &root).library,
        Some(root.join("cuda").join(lib))
    );
    // A legacy flat install wins over unmarked per-flavor dirs...
    std::fs::write(root.join(lib), b"").unwrap();
    assert_eq!(
        find_onnxruntime_from(None, None, &root).library,
        Some(root.join(lib))
    );
    // ...but active.txt wins over the flat install.
    write_active_flavor(&root, "cpu").unwrap();
    assert_eq!(read_active_flavor(&root).as_deref(), Some("cpu"));
    assert_eq!(
        find_onnxruntime_from(None, None, &root).library,
        Some(root.join("cpu").join(lib))
    );
    // An active flavor that is not installed falls through.
    write_active_flavor(&root, "directml").unwrap();
    assert_eq!(
        find_onnxruntime_from(None, None, &root).library,
        Some(root.join(lib))
    );
    assert!(write_active_flavor(&root, "../evil").is_err());
    let temps: Vec<String> = std::fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".tmp"))
        .collect();
    assert!(
        temps.is_empty(),
        "no active.txt temporary file is left: {temps:?}"
    );
    std::fs::write(root.join(ORT_ACTIVE_FILE), "nonsense").unwrap();
    assert_eq!(read_active_flavor(&root), None);
}
