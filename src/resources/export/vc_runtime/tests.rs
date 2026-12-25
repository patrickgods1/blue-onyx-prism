//! Tests of the Visual C++ runtime check ([`super`]): file versions, what is placed and where.

use super::*;

const OLD: FileVersion = FileVersion([14, 26, 28720, 3]);
const NEW: FileVersion = FileVersion([14, 50, 35719, 0]);

fn all(system: Option<FileVersion>, python: Option<FileVersion>) -> Vec<Found> {
    VC_RUNTIME_DLLS
        .iter()
        .map(|(name, _, _)| Found {
            name,
            system,
            python,
        })
        .collect()
}

/// uv's Python ships `vcruntime140*.dll` 14.44 next to `python.exe`; System32 has the rest.
fn uv_python(system: Option<FileVersion>) -> Vec<Found> {
    let mut f = all(system, None);
    for x in f.iter_mut().filter(|f| f.name.starts_with("vcruntime140")) {
        if x.name != "vcruntime140_threads.dll" {
            x.python = Some(FileVersion::PIN);
        }
    }
    f
}

#[test]
fn file_version_from_synthetic_and_bad_images() {
    let v = FileVersion([14, 44, 35211, 0]);
    assert_eq!(pe_file_version(&synthetic_dll(v)), Some(v));
    assert_eq!(v.to_string(), "14.44.35211.0");
    assert_eq!(FileVersion::PIN, v);
    // Not a PE, truncated headers, no signature.
    assert_eq!(pe_file_version(b""), None);
    assert_eq!(pe_file_version(b"MZ"), None);
    assert_eq!(pe_file_version(&[b'M', b'Z', 0, 0, 0xFF, 0xFF]), None);
    let mut b = synthetic_dll(v);
    b.truncate(0x22C);
    assert_eq!(pe_file_version(&b), None, "resource data cut off");
    let mut b = synthetic_dll(v);
    let sig = b
        .windows(4)
        .position(|w| w == FIXED_FILE_INFO_SIGNATURE.to_le_bytes())
        .unwrap();
    b[sig + 4] = 9; // wrong dwStrucVersion
    assert_eq!(pe_file_version(&b), None);
    let mut b = synthetic_dll(v);
    b[0x40] = b'X';
    assert_eq!(pe_file_version(&b), None, "no PE signature");
    // A huge e_lfanew does not panic.
    let mut b = synthetic_dll(v);
    b[0x3C..0x40].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(pe_file_version(&b), None);
    // Ordering is numeric per field.
    assert!(FileVersion([14, 9, 0, 0]) < FileVersion([14, 40, 0, 0]));
    assert!(OLD < FileVersion::PIN && FileVersion::PIN < NEW);
    assert!(!OLD.at_least([14, 40]) && FileVersion::PIN.at_least([14, 40]));
    assert_eq!(torch_min(), "14.40");
}

/// Real system DLLs carry a version resource (Windows only).
#[cfg(windows)]
#[test]
fn file_version_of_real_system_dlls() {
    let sys = system_dir().unwrap();
    let k = file_version(&sys.join("kernel32.dll")).expect("kernel32.dll has a FileVersion");
    assert_eq!(k.0[0], 10, "{k}");
    if let Some(v) = file_version(&sys.join("msvcp140.dll")) {
        assert_eq!(v.0[0], 14, "{v}");
    }
}

#[test]
fn current_system_runtime_needs_nothing() {
    let plan = decide(&uv_python(Some(NEW)), FileVersion::PIN, false);
    assert_eq!(plan, Plan::default());
    assert!(!plan.needed());
    // Exactly the pin is enough too.
    assert!(!decide(&uv_python(Some(FileVersion::PIN)), FileVersion::PIN, false).needed());
}

/// The incident: System32 14.26 and no `vcruntime140_threads.dll` / `msvcp140_atomic_wait.dll`.
#[test]
fn old_system_runtime_places_all_but_current_python_copies() {
    let mut found = uv_python(Some(OLD));
    for f in found
        .iter_mut()
        .filter(|f| f.name == "vcruntime140_threads.dll" || f.name == "msvcp140_atomic_wait.dll")
    {
        f.system = None;
    }
    let plan = decide(&found, FileVersion::PIN, false);
    assert!(plan.needed());
    assert!(
        plan.reasons
            .contains(&"msvcp140.dll 14.26.28720.3 (System32) is older than 14.44.35211.0".into()),
        "{:?}",
        plan.reasons
    );
    assert!(
        plan.reasons
            .contains(&"vcruntime140_threads.dll is missing".to_string())
    );
    // vcruntime140/_1 next to Python are current: kept, not counted as a reason.
    assert!(
        !plan
            .reasons
            .iter()
            .any(|r| r.starts_with("vcruntime140.dll"))
    );
    assert_eq!(
        plan.place,
        [
            "concrt140.dll",
            "msvcp140.dll",
            "msvcp140_1.dll",
            "msvcp140_2.dll",
            "msvcp140_atomic_wait.dll",
            "msvcp140_codecvt_ids.dll",
            "vcomp140.dll",
            "vcruntime140_threads.dll"
        ]
    );
    assert_eq!(
        system_runtime(&found),
        "msvcp140.dll 14.26.28720.3 in System32"
    );
    assert_eq!(system_runtime(&[]), "no msvcp140.dll in System32");
}

#[test]
fn python_copies_win_over_system32() {
    // Placed earlier: the copies next to Python decide, whatever System32 has.
    assert!(
        !decide(
            &all(Some(OLD), Some(FileVersion::PIN)),
            FileVersion::PIN,
            false
        )
        .needed()
    );
    assert!(!decide(&all(None, Some(NEW)), FileVersion::PIN, false).needed());
    // An old copy next to Python shadows a current System32.
    let mut found = all(Some(NEW), None);
    found[1].python = Some(OLD); // msvcp140.dll
    let plan = decide(&found, FileVersion::PIN, false);
    assert_eq!(
        plan.reasons,
        ["msvcp140.dll 14.26.28720.3 (next to Python) is older than 14.44.35211.0"]
    );
    assert_eq!(plan.place.len(), VC_RUNTIME_DLLS.len());
    // Old vcruntime140 next to Python is replaced; a newer one is kept.
    let mut found = uv_python(Some(NEW));
    found
        .iter_mut()
        .find(|f| f.name == "vcruntime140.dll")
        .unwrap()
        .python = Some(OLD);
    found
        .iter_mut()
        .find(|f| f.name == "vcruntime140_1.dll")
        .unwrap()
        .python = Some(NEW);
    let plan = decide(&found, FileVersion::PIN, false);
    assert!(plan.place.contains(&"vcruntime140.dll"));
    assert!(!plan.place.contains(&"vcruntime140_1.dll"));
    // No System32 at all (a test platform): everything is missing.
    let plan = decide(&all(None, None), FileVersion::PIN, false);
    assert_eq!(plan.reasons.len(), PROBED.len());
    assert_eq!(plan.place.len(), VC_RUNTIME_DLLS.len());
}

#[test]
fn force_places_what_is_not_current() {
    let plan = decide(&uv_python(Some(NEW)), FileVersion::PIN, true);
    assert_eq!(plan.reasons, ["BOP_VC_RUNTIME=force is set"]);
    assert_eq!(plan.place.len(), VC_RUNTIME_DLLS.len() - 2);
    assert!(!decide(&all(None, Some(FileVersion::PIN)), FileVersion::PIN, true).needed());
}

#[test]
fn pyvenv_home_line() {
    let cfg = "home = C:\\data\\tools\\python\\cpython-3.13-windows-x86_64-none\n\
                   implementation = CPython\nuv = 0.12.19\nversion_info = 3.13.18\n";
    assert_eq!(
        pyvenv_home(cfg),
        Some(PathBuf::from(
            "C:\\data\\tools\\python\\cpython-3.13-windows-x86_64-none"
        ))
    );
    assert_eq!(
        pyvenv_home("HOME=/opt/py/bin"),
        Some(PathBuf::from("/opt/py/bin"))
    );
    assert_eq!(pyvenv_home("home =\nversion = 3.13"), None);
    assert_eq!(pyvenv_home("homes = x"), None);
}

#[test]
fn base_python_dir_must_be_ours_and_place_copies() {
    let root = std::env::temp_dir().join(format!("bop-vcrt-{}", uuid::Uuid::new_v4()));
    let paths = Paths::new(&root, root.join("models"));
    assert!(base_python_dir(&paths, "export").is_err(), "no pyvenv.cfg");
    // QA-084: a training environment setup is told about the training environment.
    let e = format!(
        "{:#}",
        base_python_dir(&paths, "training environment setup").unwrap_err()
    );
    assert!(
        e.contains("the training environment is incomplete")
            && e.contains("Remove training environment")
            && e.contains("and try again)")
            && !e.contains("export again"),
        "{e}"
    );
    let base = paths.python_installs.join("cpython-3.13.18-x");
    std::fs::create_dir_all(&base).unwrap();
    std::fs::create_dir_all(&paths.env).unwrap();
    let outside = root.join("elsewhere");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(
        paths.env.join("pyvenv.cfg"),
        format!("home = {}\n", outside.display()),
    )
    .unwrap();
    let e = base_python_dir(&paths, "export").unwrap_err();
    assert!(
        format!("{e:#}").contains("Remove export toolchain"),
        "{e:#}"
    );
    std::fs::write(
        paths.env.join("pyvenv.cfg"),
        format!("home = {}\n", base.display()),
    )
    .unwrap();
    let dir = base_python_dir(&paths, "export").unwrap();
    assert_eq!(dir, base);

    // place: only pinned-version sources, through a temp file, reporting what was there.
    std::fs::create_dir_all(&paths.vc_runtime).unwrap();
    std::fs::write(
        paths.vc_runtime.join("msvcp140.dll"),
        synthetic_dll(FileVersion::PIN),
    )
    .unwrap();
    std::fs::write(paths.vc_runtime.join("vcomp140.dll"), synthetic_dll(OLD)).unwrap();
    std::fs::write(dir.join("msvcp140.dll"), synthetic_dll(OLD)).unwrap();
    let found = probe(None, &dir);
    let placed = place(&paths.vc_runtime, &dir, &["msvcp140.dll"], &found, "export").unwrap();
    assert_eq!(placed, ["msvcp140.dll (was 14.26.28720.3)"]);
    assert_eq!(
        file_version(&dir.join("msvcp140.dll")),
        Some(FileVersion::PIN)
    );
    let e = place(&paths.vc_runtime, &dir, &["vcomp140.dll"], &found, "export").unwrap_err();
    assert!(format!("{e:#}").contains("not the pinned"), "{e:#}");
    assert!(!dir.join("vcomp140.dll").exists());
    let leftovers: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains("bop-tmp"))
        .collect();
    assert!(leftovers.is_empty());
    let _ = std::fs::remove_dir_all(&root);
}
