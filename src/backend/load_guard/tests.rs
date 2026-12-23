use super::*;
use crate::test_dirs::TempDir;

const CMD: &str = "blue-onyx-prism admin-token";

fn open_verdict() -> Verdict {
    Verdict::Open {
        path: PathBuf::from("/data/openvino"),
        who: "S-1-5-19".to_string(),
    }
}

fn unreadable_verdict() -> Verdict {
    Verdict::Unreadable {
        path: PathBuf::from("/x"),
        error: "denied".to_string(),
    }
}

/// The whole rule, row by row: a command that loads nothing is latched whatever the folder (no
/// verdict read); any other one not elevated goes ahead (no verdict read); elevated, only from an
/// admin-only or absent path.
#[test]
fn decision_table() {
    use Class::*;
    use Decision::{Allow, Latch, Refuse};
    let rows: Vec<(Class, bool, Verdict, Decision, bool)> = vec![
        // class, elevated, verdict, decision, verdict read
        (NoRuntime, false, Verdict::AdminOnly, Latch, false),
        (NoRuntime, true, Verdict::AdminOnly, Latch, false),
        (NoRuntime, true, open_verdict(), Latch, false),
        (LoadsRuntime, false, open_verdict(), Allow, false),
        (LoadsRuntime, false, unreadable_verdict(), Allow, false),
        (LoadsRuntime, true, Verdict::AdminOnly, Allow, true),
        (LoadsRuntime, true, Verdict::Absent, Allow, true),
        (
            LoadsRuntime,
            true,
            open_verdict(),
            Refuse(open_verdict()),
            true,
        ),
        (
            LoadsRuntime,
            true,
            unreadable_verdict(),
            Refuse(unreadable_verdict()),
            true,
        ),
        (RunsTools, false, open_verdict(), Allow, false),
        (RunsTools, true, Verdict::AdminOnly, Allow, true),
        (RunsTools, true, Verdict::Absent, Allow, true),
        (
            RunsTools,
            true,
            open_verdict(),
            Refuse(open_verdict()),
            true,
        ),
        (
            LoadsRuntimeAndRunsTools,
            false,
            open_verdict(),
            Allow,
            false,
        ),
        (
            LoadsRuntimeAndRunsTools,
            true,
            Verdict::AdminOnly,
            Allow,
            true,
        ),
        (
            LoadsRuntimeAndRunsTools,
            true,
            open_verdict(),
            Refuse(open_verdict()),
            true,
        ),
        (
            LoadsRuntimeAndRunsTools,
            true,
            unreadable_verdict(),
            Refuse(unreadable_verdict()),
            true,
        ),
    ];
    for (class, elevated, v, want, read) in rows {
        let mut asked = false;
        let got = decide(class, elevated, || {
            asked = true;
            v.clone()
        });
        assert_eq!(got, want, "{class:?} elevated={elevated} {v:?}");
        assert_eq!(asked, read, "verdict read: {class:?} elevated={elevated}");
    }
}

#[test]
fn classes_from_flags() {
    assert_eq!(Class::of(false, false), Class::NoRuntime);
    assert_eq!(Class::of(true, false), Class::LoadsRuntime);
    assert_eq!(Class::of(false, true), Class::RunsTools);
    assert_eq!(Class::of(true, true), Class::LoadsRuntimeAndRunsTools);
    assert!(!Class::NoRuntime.allows(Use::Runtime) && !Class::NoRuntime.allows(Use::Tools));
    assert!(Class::LoadsRuntime.allows(Use::Runtime) && !Class::LoadsRuntime.allows(Use::Tools));
    assert!(!Class::RunsTools.allows(Use::Runtime) && Class::RunsTools.allows(Use::Tools));
}

/// A folder holding junk named like the runtime libraries: nothing in it can load, so an error
/// that is not the guard's would come from the loader, and the guard's must come first.
fn junk_runtime(dir: &Path) -> PathBuf {
    for name in [
        "openvino_c.dll",
        "libopenvino_c.so",
        "libopenvino_c.dylib",
        "onnxruntime.dll",
        "libonnxruntime.so",
        "libonnxruntime.dylib",
        "cudart64_12.dll",
        "cublas64_12.dll",
        "cudnn64_9.dll",
        "libcudart.so.12",
        "libcublas.so.12",
        "libcudnn.so.9",
        "uv.exe",
        "uv",
    ] {
        std::fs::write(dir.join(name), b"not a library").unwrap();
    }
    dir.join(if cfg!(windows) {
        "onnxruntime.dll"
    } else {
        "libonnxruntime.so"
    })
}

fn is_latch(e: &str, command: &str) -> bool {
    e.contains("internal error") && e.contains(&format!("`{command}` must never"))
}

fn is_refusal(e: &str, command: &str) -> bool {
    e.starts_with(&format!("refused: `{command}`"))
}

/// Let every account change `dir` and what is made in it, as a folder the service's account can
/// write would be: Windows grants Everyone modify (inherited by what is made inside), Unix sets
/// mode 0777. False on a volume that keeps no permissions (FAT, exFAT): every folder there is
/// open already, so the test proves nothing.
pub(crate) fn open_up(dir: &Path) -> bool {
    #[cfg(windows)]
    {
        if !crate::backend::acl::keeps_acls(dir).unwrap() {
            return false;
        }
        let out = std::process::Command::new("icacls")
            .arg(dir)
            .args(["/grant", "*S-1-1-0:(OI)(CI)M", "/Q"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        true
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o777)).unwrap();
        true
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = dir;
        false
    }
}

/// The precondition of the tests that open a folder up: `path` reads as private here (AdminOnly,
/// or Absent when missing). Their temp folder is under the user's profile, which only
/// administrators, SYSTEM and this account may change; a machine whose temp folder is elsewhere
/// (a shared volume) skips them with a note rather than failing on a folder above it. Under `CI`
/// it fails instead: there a skip could hide a rule that refuses every private folder.
pub(crate) fn private_here(path: &Path, depth: Depth) -> bool {
    let want = if path.exists() {
        Verdict::AdminOnly
    } else {
        Verdict::Absent
    };
    let v = verdict(path, depth);
    if v == want {
        return true;
    }
    let note = format!(
        "{} is not private here ({v:?}); this test needs a private temp folder",
        path.display()
    );
    assert!(std::env::var_os("CI").is_none(), "{note} (CI is set)");
    eprintln!("skipped: {note}");
    false
}

/// A folder link (Windows: a junction, which needs no privilege; Unix: a symbolic link).
fn link_dir(link: &Path, target: &Path) {
    #[cfg(windows)]
    {
        let out = std::process::Command::new("cmd")
            .args(["/d", "/c", "mklink", "/J"])
            .arg(link)
            .arg(target)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, link).unwrap();
    #[cfg(not(any(windows, unix)))]
    let _ = (link, target);
}

/// Remove a folder link made by [`link_dir`] (the link only).
fn unlink_dir(link: &Path) {
    if cfg!(windows) {
        std::fs::remove_dir(link).unwrap();
    } else {
        std::fs::remove_file(link).unwrap();
    }
}

/// The latch trips at every choke point when a command that loads nothing reaches one: the error
/// names the command and comes before anything is loaded or started.
#[test]
fn the_latch_trips_at_every_choke_point() {
    let dir = TempDir::new("guard-latch");
    let lib = junk_runtime(&dir);
    with_test_policy(CMD, Class::NoRuntime, Elevation::None, || {
        // A library opened by path (ONNX Runtime's version read).
        // SAFETY: the guard refuses before anything is loaded (asserted).
        let e = unsafe { crate::backend::libs::open_path(&lib) }.unwrap_err();
        assert!(is_latch(&e, CMD), "{e}");
        // OpenVINO, before anything is set or loaded.
        let e = crate::backend::libs::prepare_environment(Some(&dir)).unwrap_err();
        assert!(is_latch(&e, CMD), "{e}");
        let e = crate::backend::OvCore::new(&crate::backend::CoreOptions {
            openvino_dir: Some(dir.to_path_buf()),
            ..Default::default()
        })
        .unwrap_err();
        assert!(is_latch(&format!("{e:#}"), CMD), "{e:#}");
        // The CUDA probe (by absolute path in `cuda-libs` and the system dirs) and preload.
        let name = if cfg!(windows) {
            "cudart64_12.dll"
        } else {
            "libcudart.so.12"
        };
        let e = crate::backend::libs::probe_cuda_library(name, &[&dir]).unwrap_err();
        assert!(is_latch(&e, CMD), "{e}");
        let e = crate::backend::libs::preload_cuda_libs(&dir).unwrap_err();
        assert!(is_latch(&e, CMD), "{e}");
        // ONNX Runtime.
        #[cfg(feature = "onnxruntime")]
        {
            let e = crate::backend::ort::OrtRuntime::new(
                &lib,
                &crate::backend::CoreOptions::default(),
                &crate::backend::detect::HardwareInfo::default(),
                None,
            )
            .unwrap_err();
            assert!(is_latch(&format!("{e:#}"), CMD), "{e:#}");
        }
        // A tool: the one spawn path of uv and Python.
        let e = run_tool(&dir).unwrap_err();
        assert!(is_latch(&format!("{e:#}"), CMD), "{e:#}");
    });
}

/// A command allowed to load, not elevated: the guard lets the load through (it then fails on
/// the junk, with the loader's error, not the guard's).
#[test]
fn an_allowed_load_reaches_the_loader() {
    let dir = TempDir::new("guard-allow");
    let lib = junk_runtime(&dir);
    with_test_policy(
        "blue-onyx-prism list-devices",
        Class::LoadsRuntime,
        Elevation::None,
        || {
            // SAFETY: a junk file that is no library: the loader refuses it, nothing runs.
            let e = unsafe { crate::backend::libs::open_path(&lib) }.unwrap_err();
            assert!(
                !e.contains("internal error") && !e.contains("refused:"),
                "{e}"
            );
        },
    );
}

fn run_tool(dir: &Path) -> anyhow::Result<()> {
    use crate::resources::export::{Cmd, CommandRunner, Stage, SystemRunner};
    let tools = dir.join("tools").join("uv");
    std::fs::create_dir_all(&tools).unwrap();
    let program = tools.join(if cfg!(windows) { "uv.exe" } else { "uv" });
    std::fs::write(&program, b"not a program").unwrap();
    SystemRunner.run(
        &Cmd {
            stage: Stage::Uv,
            program,
            args: Vec::new(),
            env: Vec::new(),
            cwd: dir.to_path_buf(),
            timeout: std::time::Duration::from_secs(5),
            low_priority: false,
        },
        &mut |_| {},
        &std::sync::atomic::AtomicBool::new(false),
    )
}

/// The refusal says what happened (the command, the rights, what and from where), why (who else
/// can change it), and what to do instead; the latch names the command and calls itself a bug.
#[test]
fn messages_say_what_why_and_what_instead() {
    let t = refusal_text(
        "blue-onyx-prism list-devices",
        Elevation::Administrator,
        Use::Runtime,
        "the OpenVINO runtime",
        Path::new("/data/openvino"),
        &open_verdict(),
    );
    assert!(t.starts_with("refused: `blue-onyx-prism list-devices` runs with administrator"));
    assert!(
        t.contains("the OpenVINO runtime from /data/openvino"),
        "{t}"
    );
    assert!(t.contains("can also be changed by LocalService"), "{t}");
    assert!(t.contains("web UI") && t.contains("openvino_dir"), "{t}");
    let t = refusal_text(
        "blue-onyx-prism fetch",
        Elevation::Root,
        Use::Tools,
        "uv",
        Path::new("/data/tools"),
        &Verdict::Open {
            path: PathBuf::from("/data/tools/uv"),
            who: "its group (mode 0775)".to_string(),
        },
    );
    assert!(
        t.contains("runs as root and would run uv from /data/tools"),
        "{t}"
    );
    assert!(
        t.contains("Train area") && t.contains("download_dir"),
        "{t}"
    );
    let t = latch_text(CMD, Use::Tools, "uv");
    assert!(is_latch(&t, CMD) && t.contains("bug"), "{t}");
    assert_eq!(account_name("owner S-1-5-19"), "its owner, LocalService");
    assert_eq!(
        account_name("S-1-5-80-1-2-3-4-5"),
        "a service account (S-1-5-80-1-2-3-4-5)"
    );
    assert_eq!(account_name("S-1-5-32-545"), "Users");
}

/// Unix rules (pure, tested everywhere): owner root or this user; no group / other write inside;
/// above, sticky folders may be world-writable and the user `sudo` ran for may own them.
#[test]
fn unix_rules() {
    const ME: u32 = 1000;
    assert_eq!(unix_entry_offender(0, 0o40755, false, ME), None);
    assert_eq!(unix_entry_offender(ME, 0o100644, false, ME), None);
    assert_eq!(
        unix_entry_offender(999, 0o100644, false, ME).as_deref(),
        Some("its owner (uid 999)")
    );
    assert_eq!(
        unix_entry_offender(0, 0o40775, false, ME).as_deref(),
        Some("its group (mode 0775)")
    );
    assert_eq!(
        unix_entry_offender(0, 0o100666, false, ME).as_deref(),
        Some("its group and others (mode 0666)")
    );
    assert_eq!(
        unix_entry_offender(0, 0o41777, false, ME).as_deref(),
        Some("its group and others (mode 1777)"),
        "sticky counts only above"
    );
    // A link's own mode means nothing; its owner still counts.
    assert_eq!(unix_entry_offender(0, 0o120777, true, ME), None);
    assert!(unix_entry_offender(999, 0o120777, true, ME).is_some());
    assert_eq!(unix_ancestor_offender(0, 0o41777, ME, None), None, "/tmp");
    assert_eq!(unix_ancestor_offender(ME, 0o40700, ME, None), None);
    assert!(unix_ancestor_offender(0, 0o40777, ME, None).is_some());
    assert!(unix_ancestor_offender(0, 0o40775, ME, None).is_some());
    assert!(unix_ancestor_offender(999, 0o40755, ME, None).is_some());
    // Run by `sudo` for uid 1001: their folders above count as this account's; not inside.
    assert_eq!(unix_ancestor_offender(1001, 0o40755, 0, Some(1001)), None);
    assert!(unix_ancestor_offender(1001, 0o40775, 0, Some(1001)).is_some());
    assert!(unix_ancestor_offender(1002, 0o40755, 0, Some(1001)).is_some());
    assert!(unix_entry_offender(1001, 0o40755, false, 0).is_some());
    // A link naming a folder above: its own owner counts.
    assert_eq!(unix_link_offender(0, ME, None), None);
    assert_eq!(unix_link_offender(1001, 0, Some(1001)), None);
    assert_eq!(
        unix_link_offender(999, ME, None).as_deref(),
        Some("its owner (uid 999)")
    );
    // Fix 3: where a missing path would be made, sticky is no excuse (another account makes the
    // path first in `/tmp`).
    assert_eq!(unix_creation_offender(0o40755), None);
    assert_eq!(unix_creation_offender(0o40700), None);
    assert_eq!(
        unix_creation_offender(0o41777).as_deref(),
        Some("its group and others (mode 1777)"),
        "/tmp"
    );
    assert_eq!(
        unix_creation_offender(0o40775).as_deref(),
        Some("its group (mode 0775)")
    );
    // `SUDO_UID` counts only for root, and never names root itself.
    assert_eq!(sudo_uid(0, Some("1001")), Some(1001));
    assert_eq!(sudo_uid(0, Some(" 1001\n")), Some(1001));
    assert_eq!(sudo_uid(1000, Some("1001")), None);
    assert_eq!(sudo_uid(0, Some("0")), None);
    assert_eq!(sudo_uid(0, Some("me")), None);
    assert_eq!(sudo_uid(0, None), None);
}

/// A missing folder in a private one is absent (nothing loads from it, and what is made there is
/// private too); the same goes for one a few levels down.
#[test]
fn a_missing_folder_in_a_private_one_is_absent() {
    let root = TempDir::new("guard-missing");
    if !private_here(&root, Depth::Tree) {
        return;
    }
    assert_eq!(folder_verdict(&root.join("tools")), Verdict::Absent);
    assert_eq!(
        verdict(&root.join("a").join("b"), Depth::Shallow),
        Verdict::Absent
    );
}

/// B1: a folder missing at the preflight and made afterwards (it inherits the data root's
/// permissions) is read again where it is used: a missing folder is never remembered.
#[test]
fn a_folder_made_after_the_preflight_is_read_again() {
    let root = TempDir::new("guard-made-later");
    let tools = root.join("tools");
    if !private_here(&tools, Depth::Tree) {
        return;
    }
    with_test_policy(
        "blue-onyx-prism fetch",
        Class::RunsTools,
        Elevation::Administrator,
        || {
            preflight(&[Folder::new(Use::Tools, "uv", tools.clone(), Depth::Tree)]).unwrap();
            std::fs::create_dir_all(&tools).unwrap();
            if !open_up(&tools) {
                return;
            }
            let e = admit(Use::Tools, "uv", Some((&tools, Depth::Tree))).unwrap_err();
            assert!(is_refusal(&e, "blue-onyx-prism fetch"), "{e}");
        },
    );
}

/// B1: a missing folder is judged by the folder it would be made in: when what is made there can
/// be changed by others (the installer's data root lets the service's account modify what is
/// made in it), the elevated command is refused before it starts.
#[test]
fn a_missing_folder_in_an_open_one_is_refused_up_front() {
    let root = TempDir::new("guard-open-parent");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    if !private_here(&data, Depth::Tree) || !open_up(&data) {
        return;
    }
    let tools = data.join("tools");
    match verdict(&tools, Depth::Tree) {
        Verdict::Open { path, .. } => {
            assert_eq!(path.canonicalize().unwrap(), data.canonicalize().unwrap())
        }
        v => panic!("{v:?}"),
    }
    with_test_policy(
        "blue-onyx-prism fetch",
        Class::RunsTools,
        Elevation::Administrator,
        || {
            let e = preflight(&[Folder::new(Use::Tools, "uv", tools.clone(), Depth::Tree)])
                .unwrap_err();
            assert!(is_refusal(&e, "blue-onyx-prism fetch"), "{e}");
        },
    );
}

/// A folder of ours that others can change is refused to an elevated command at the choke
/// point; the same folder private passes (checked first, so the refusal is the grant's doing).
#[test]
fn an_elevated_load_from_an_open_folder_is_refused() {
    let dir = TempDir::new("guard-elevated");
    let lib = junk_runtime(&dir);
    if !private_here(&dir, Depth::Tree) || !open_up(&dir) {
        return;
    }
    match folder_verdict(&dir) {
        Verdict::Open { who, .. } => {
            assert!(who == "S-1-1-0" || who.contains("others"), "{who}")
        }
        v => panic!("{v:?}"),
    }
    with_test_policy(
        "blue-onyx-prism list-devices",
        Class::LoadsRuntime,
        Elevation::Administrator,
        || {
            // SAFETY: the guard refuses before anything is loaded (asserted).
            let e = unsafe { crate::backend::libs::open_path(&lib) }.unwrap_err();
            assert!(is_refusal(&e, "blue-onyx-prism list-devices"), "{e}");
        },
    );
}

/// S1: a refused `cuda-libs` folder is never registered for DLL loading or added to `PATH`: the
/// guard decides before anything touches it.
#[test]
fn a_refused_cuda_folder_is_never_put_on_the_search_path() {
    let dir = TempDir::new("guard-cuda-order");
    junk_runtime(&dir);
    if !open_up(&dir) {
        return;
    }
    with_test_policy(
        "blue-onyx-prism list-devices",
        Class::LoadsRuntime,
        Elevation::Administrator,
        || {
            let e = crate::backend::libs::preload_from(&dir).unwrap_err();
            assert!(is_refusal(&e, "blue-onyx-prism list-devices"), "{e}");
        },
    );
    let same = |d: &PathBuf| {
        d.as_os_str()
            .to_string_lossy()
            .eq_ignore_ascii_case(&dir.as_os_str().to_string_lossy())
    };
    assert!(
        !crate::backend::libs::registered_dll_dirs().iter().any(same),
        "{} was registered",
        dir.display()
    );
    let path = std::env::var_os("PATH").unwrap_or_default();
    assert!(
        !std::env::split_paths(&path).any(|d| same(&d)),
        "{} was added to PATH",
        dir.display()
    );
}

/// B2: a command that loads nothing (`list-resources`, `diagnostics`) or only runs tools still
/// learns whether a system CUDA install is there, from its files, and never reaches the CUDA
/// loader (which would latch, or load cudart, cuBLAS and cuDNN for nothing).
#[test]
fn a_command_that_loads_nothing_finds_system_cuda_by_its_files() {
    let dir = TempDir::new("guard-system-cuda");
    junk_runtime(&dir);
    let marker = dir.display().to_string();
    // Fix 6: a command that only runs tools (`fetch model:*`) loads no runtime either.
    for class in [Class::NoRuntime, Class::RunsTools] {
        with_test_policy(
            "blue-onyx-prism list-resources",
            class,
            Elevation::None,
            || {
                assert!(
                    crate::resources::resolve::system_cuda(true, &[&dir]),
                    "{class:?}"
                );
                assert!(!crate::resources::resolve::system_cuda(false, &[&dir]));
            },
        );
    }
    assert!(
        !refusals().iter().any(|r| r.contains(&marker)),
        "{:?}",
        refusals()
    );
}

/// A shallow check reads the entry itself and the folders above, never what is in it.
#[test]
fn a_shallow_check_reads_the_entry_not_its_contents() {
    let root = TempDir::new("guard-shallow");
    let inner = root.join("inner");
    std::fs::create_dir_all(&inner).unwrap();
    if !private_here(&root, Depth::Tree) || !open_up(&inner) {
        return;
    }
    assert_eq!(verdict(&root, Depth::Shallow), Verdict::AdminOnly);
    assert!(matches!(verdict(&root, Depth::Tree), Verdict::Open { .. }));
}

/// Unix on the real file system: a private tree passes; a file others may write, a folder its
/// group may write, a link out to an open folder or a dangling link into one does not.
#[cfg(unix)]
#[test]
fn unix_folder_verdicts() {
    use std::os::unix::fs::PermissionsExt;
    let set = |p: &Path, mode: u32| {
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(mode)).unwrap()
    };
    // Reported paths may be named through a link above (macOS: /var -> /private/var).
    let real = |p: &Path| p.canonicalize().unwrap();
    let open_at = |v: Verdict| match v {
        Verdict::Open { path, .. } => real(&path),
        v => panic!("{v:?}"),
    };
    let root = TempDir::new("guard-unix");
    set(&root, 0o700);
    let rt = root.join("openvino");
    std::fs::create_dir_all(rt.join("lib")).unwrap();
    set(&rt, 0o755);
    set(&rt.join("lib"), 0o755);
    let lib = rt.join("lib").join("libopenvino_c.so");
    std::fs::write(&lib, b"x").unwrap();
    set(&lib, 0o644);
    if !private_here(&rt, Depth::Tree) {
        return;
    }
    set(&lib, 0o666);
    assert_eq!(open_at(folder_verdict(&rt)), real(&lib));
    set(&lib, 0o644);
    set(&rt.join("lib"), 0o775);
    assert!(matches!(folder_verdict(&rt), Verdict::Open { .. }));
    set(&rt.join("lib"), 0o755);
    // A link out of the tree is checked where it leads.
    let open = root.join("open");
    std::fs::create_dir_all(&open).unwrap();
    set(&open, 0o777);
    std::os::unix::fs::symlink(&open, rt.join("lib").join("plugins")).unwrap();
    assert_eq!(open_at(folder_verdict(&rt)), real(&open));
    std::fs::remove_file(rt.join("lib").join("plugins")).unwrap();
    assert_eq!(folder_verdict(&rt), Verdict::AdminOnly);
    // A dangling link: judged by the folder its target would be made in.
    std::os::unix::fs::symlink(open.join("missing"), rt.join("lib").join("dangling")).unwrap();
    assert_eq!(open_at(folder_verdict(&rt)), real(&open));
    std::fs::remove_file(rt.join("lib").join("dangling")).unwrap();
    std::os::unix::fs::symlink(root.join("missing"), rt.join("lib").join("dangling")).unwrap();
    assert_eq!(folder_verdict(&rt), Verdict::AdminOnly);
    // The folder above counts: a world-writable (not sticky) parent.
    let inner = open.join("rt");
    std::fs::create_dir_all(&inner).unwrap();
    set(&inner, 0o755);
    assert_eq!(open_at(folder_verdict(&inner)), real(&open));
}

/// Windows on the real system, read only: `C:\Program Files` itself and the folders above it
/// pass (Users may only read it; TrustedInstaller owns it; Authenticated Users may only add at
/// the volume root). Catches a wrong TrustedInstaller SID or a rule too strict for any
/// admin-only folder to pass.
#[cfg(windows)]
#[test]
fn program_files_passes_on_windows() {
    let pf = std::env::var_os("ProgramFiles")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"));
    assert_eq!(
        verdict(&pf, Depth::Shallow),
        Verdict::AdminOnly,
        "{}",
        pf.display()
    );
}

/// Windows: only a drive's root folder skips the delete right (Windows never deletes or renames
/// one); a folder on it, a share root and a drive-relative path do not.
#[cfg(windows)]
#[test]
fn only_a_drive_root_skips_the_delete_right() {
    for root in [r"C:\", r"d:\", r"\\?\C:\"] {
        assert!(is_drive_root(Path::new(root)), "{root}");
    }
    for other in [
        r"C:\ProgramData",
        r"C:\ProgramData\BlueOnyxPrism",
        r"\\?\C:\ProgramData",
        r"C:",
        r"\\server\share\",
        r"\\server\share\folder",
        r"\",
    ] {
        assert!(!is_drive_root(Path::new(other)), "{other}");
    }
}

/// Windows: this process's elevation reads without error (whatever it is).
#[cfg(windows)]
#[test]
fn elevation_reads() {
    windows_token_elevated().unwrap();
}

/// Fix 5: an elevated run reads no compiled model (OpenVINO CACHE_DIR blobs, TensorRT engines):
/// they live in the cache folder the service's account writes.
#[test]
fn an_elevated_run_reads_no_compiled_cache() {
    for class in [Class::LoadsRuntime, Class::LoadsRuntimeAndRunsTools] {
        with_test_policy(CMD, class, Elevation::Administrator, || {
            assert!(no_cache(false), "{class:?}");
            assert!(no_cache(true));
        });
        with_test_policy(CMD, class, Elevation::None, || {
            assert!(!no_cache(false), "{class:?}");
            assert!(no_cache(true));
        });
    }
}

/// Fix 4: `train retry-export` admits the run's `work` whole before the exporter unpickles the
/// checkpoint kept there: one others can change is refused to an elevated run.
#[test]
fn an_elevated_retry_export_reads_the_whole_checkpoint_folder() {
    let run = TempDir::new("guard-retry");
    let weights = crate::training::retry::work_dir(&run)
        .join("run")
        .join("weights");
    std::fs::create_dir_all(&weights).unwrap();
    std::fs::write(weights.join("best.pt"), b"x").unwrap();
    if !private_here(&run, Depth::Tree) || !open_up(&weights) {
        return;
    }
    let cmd = "blue-onyx-prism train retry-export";
    with_test_policy(cmd, Class::RunsTools, Elevation::Administrator, || {
        let e = crate::training::retry::admit_checkpoint(&run).unwrap_err();
        assert!(is_refusal(&format!("{e:#}"), cmd), "{e:#}");
    });
    with_test_policy(cmd, Class::RunsTools, Elevation::None, || {
        crate::training::retry::admit_checkpoint(&run).unwrap();
    });
}

/// Fix 1: an elevated run's `PATH` (Windows) holds the system's own folders and admitted ones
/// only; a child (uv, Python) gets the system folders alone. An ordinary run is unchanged.
#[test]
fn an_elevated_run_gives_children_the_system_path_only() {
    use crate::backend::libs::{child_path, confined_path, original_path, system_root};
    let win = Path::new(r"C:\Windows");
    let s32 = win.join("System32");
    assert_eq!(
        confined_path(win),
        [
            s32.clone(),
            win.to_path_buf(),
            s32.join("Wbem"),
            s32.join("WindowsPowerShell").join("v1.0")
        ]
    );
    let cmd = "blue-onyx-prism train";
    with_test_policy(cmd, Class::RunsTools, Elevation::Administrator, || {
        if cfg!(windows) {
            let dirs: Vec<PathBuf> = std::env::split_paths(&child_path().unwrap()).collect();
            assert_eq!(dirs, confined_path(&system_root()));
        } else {
            assert_eq!(child_path(), original_path());
        }
    });
    with_test_policy(cmd, Class::RunsTools, Elevation::None, || {
        assert_eq!(child_path(), original_path());
    });
}

/// Nit: a folder above that is a link (here a junction) is judged by who may write the link
/// itself, since whoever may can point it elsewhere: a grant on the junction alone (`icacls /L`,
/// its target untouched) makes what is under it open.
#[cfg(windows)]
#[test]
fn a_link_above_is_judged_by_who_may_re_point_it() {
    let root = TempDir::new("guard-junction");
    let target = root.join("target");
    std::fs::create_dir_all(target.join("inner")).unwrap();
    let link = root.join("link");
    link_dir(&link, &target);
    let inner = link.join("inner");
    if !private_here(&inner, Depth::Shallow) {
        return;
    }
    let out = std::process::Command::new("icacls")
        .arg(&link)
        .args(["/L", "/grant", "*S-1-1-0:(W)", "/Q"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        folder_verdict(&target),
        Verdict::AdminOnly,
        "the target is untouched"
    );
    match verdict(&inner, Depth::Shallow) {
        Verdict::Open { path, who } => {
            assert_eq!(path, std::path::absolute(&link).unwrap());
            assert_eq!(who, "S-1-1-0");
        }
        v => panic!("{v:?}"),
    }
}

/// Nit: a system CUDA folder is read with the entries directly in it ([`Depth::Files`]): one of
/// them open is found; one a level deeper is not (a tree walk would).
#[test]
fn a_files_check_reads_the_entries_directly_in_the_folder() {
    let root = TempDir::new("guard-files");
    let direct = root.join("direct");
    let deeper = root.join("sub").join("deeper");
    std::fs::create_dir_all(&direct).unwrap();
    std::fs::create_dir_all(&deeper).unwrap();
    if !private_here(&root, Depth::Tree) || !open_up(&deeper) {
        return;
    }
    assert_eq!(verdict(&root, Depth::Files), Verdict::AdminOnly);
    assert!(matches!(verdict(&root, Depth::Tree), Verdict::Open { .. }));
    // S3: a link among the entries that leads deeper inside the folder is judged where it leads.
    let link = root.join("deeper-link");
    link_dir(&link, &deeper);
    match verdict(&root, Depth::Files) {
        Verdict::Open { path, .. } => {
            assert_eq!(path.canonicalize().unwrap(), deeper.canonicalize().unwrap())
        }
        v => panic!("{v:?}"),
    }
    unlink_dir(&link);
    assert!(open_up(&direct));
    match verdict(&root, Depth::Files) {
        Verdict::Open { path, .. } => {
            assert_eq!(path.canonicalize().unwrap(), direct.canonicalize().unwrap())
        }
        v => panic!("{v:?}"),
    }
    assert_eq!(verdict(&root, Depth::Shallow), Verdict::AdminOnly);
}

/// S1: an elevated run puts a CUDA folder on its `PATH` once the folder passed (the CUDA provider
/// loads the libraries beside it by name), never one that was refused; the Windows folder and its
/// system folders are left out of its CUDA search.
///
/// The admitted folder stays on this test process's `PATH` and registered for DLL loading
/// (`AddDllDirectory` cookies are not kept, and nothing takes a folder off again): it is a
/// unique temp folder this test owns, deleted at its end, and no other test asserts on it.
#[cfg(windows)]
#[test]
fn an_admitted_cuda_folder_joins_the_path_and_a_refused_one_does_not() {
    use crate::backend::libs::{
        CudaEnv, probe_cuda_library, registered_dll_dirs, with_cuda_env, without_system_folders,
    };
    let win = Path::new(r"C:\Windows");
    let dirs = vec![
        win.join("System32"),
        PathBuf::from(r"c:\windows\"),
        PathBuf::from(r"\\?\C:\Windows\SysWOW64"),
        PathBuf::from(r"C:/Windows/Sysnative/"),
        PathBuf::from(r"C:\CUDA\bin"),
    ];
    assert_eq!(
        without_system_folders(dirs, win),
        [PathBuf::from(r"C:\CUDA\bin")]
    );
    let name = "bop-guard-test-cuda.dll";
    let ok = TempDir::new("guard-cuda-ok");
    std::fs::write(ok.join(name), b"not a library").unwrap();
    let open = TempDir::new("guard-cuda-refused");
    std::fs::write(open.join(name), b"not a library").unwrap();
    if !private_here(&ok, Depth::Tree) || !open_up(&open) {
        return;
    }
    let cmd = "blue-onyx-prism list-devices";
    let elevated = || {
        // Admitted, put on the PATH, then the loader refuses the junk.
        let e = probe_cuda_library(name, &[&ok]).unwrap_err();
        assert!(!e.contains("refused:"), "{e}");
        // A folder named for CUDA (`extra`) that fails is refused, not skipped.
        let e = probe_cuda_library(name, &[&open]).unwrap_err();
        assert!(e.contains("refused:"), "{e}");
    };
    with_cuda_env(CudaEnv::default(), || {
        with_test_policy(cmd, Class::LoadsRuntime, Elevation::Administrator, elevated)
    });
    let on = |d: &Path| {
        let same = |p: &PathBuf| {
            p.as_os_str()
                .to_string_lossy()
                .eq_ignore_ascii_case(&d.as_os_str().to_string_lossy())
        };
        let path = std::env::var_os("PATH").unwrap_or_default();
        (
            registered_dll_dirs().iter().any(same),
            std::env::split_paths(&path).any(|p| same(&p)),
        )
    };
    assert_eq!(on(&ok), (true, true));
    assert_eq!(on(&open), (false, false));
}

/// Review round 5 A: a folder an elevated run found on the `PATH` it started with, which nobody
/// named for CUDA, is skipped when others can change it (a warning, no refusal), and the search
/// goes on to a later folder that passes; with none left, CUDA is just not found. A folder
/// `CUDA_PATH` names that others can change is refused. Same note on the `PATH` as above.
#[cfg(windows)]
#[test]
fn an_open_folder_on_the_starting_path_is_skipped_and_an_open_cuda_path_refused() {
    use crate::backend::libs::{CudaEnv, cuda_search_dirs_here, probe_cuda_library, with_cuda_env};
    let name = "bop-guard-test-skip.dll";
    let open = TempDir::new("guard-cuda-path-open");
    std::fs::write(open.join(name), b"not a library").unwrap();
    let ok = TempDir::new("guard-cuda-path-ok");
    std::fs::write(ok.join(name), b"not a library").unwrap();
    let home = TempDir::new("guard-cuda-home-open");
    let bin = home.join("bin");
    std::fs::create_dir(&bin).unwrap();
    std::fs::write(bin.join(name), b"not a library").unwrap();
    if !private_here(&ok, Depth::Tree) || !open_up(&open) || !open_up(&home) {
        return;
    }
    let cmd = "blue-onyx-prism list-devices";
    let started = |dirs: &[&Path]| CudaEnv {
        at_start: Some(std::env::join_paths(dirs).unwrap()),
        ..CudaEnv::default()
    };
    with_test_policy(cmd, Class::LoadsRuntime, Elevation::Administrator, || {
        with_cuda_env(started(&[&open, &ok]), || {
            assert_eq!(cuda_search_dirs_here(&[]).find(&[name]), Ok(ok.join(name)));
            // Loaded from the folder that passed: the loader refuses the junk, the guard nothing.
            let e = probe_cuda_library(name, &[]).unwrap_err();
            assert!(!e.contains("refused:"), "{e}");
            assert!(e.contains(&ok.display().to_string()), "{e}");
        });
        with_cuda_env(started(&[&open]), || {
            let e = probe_cuda_library(name, &[]).unwrap_err();
            assert!(e.contains("not found in") && !e.contains("refused:"), "{e}");
            assert!(e.contains("skipped in an elevated run"), "{e}");
        });
        let named = CudaEnv {
            home: Some(home.as_os_str().to_owned()),
            ..started(&[&ok])
        };
        with_cuda_env(named, || {
            let e = probe_cuda_library(name, &[]).unwrap_err();
            assert!(e.contains(&format!("refused: `{cmd}`")), "{e}");
        });
    });
    let refused = refusals();
    let open_text = open.display().to_string();
    assert!(
        !refused.iter().any(|r| r.contains(&open_text)),
        "{refused:?}"
    );
    let bin_text = bin.display().to_string();
    assert!(refused.iter().any(|r| r.contains(&bin_text)), "{refused:?}");
}

/// Review round 5 B: the TensorRT presence check (`nvinfer`, which is looked for, not loaded)
/// reads the `PATH` an elevated run started with, as the load does; the confined `PATH` holds no
/// TensorRT folder.
#[cfg(all(windows, feature = "onnxruntime"))]
#[test]
fn the_tensorrt_check_reads_the_path_the_run_started_with() {
    use crate::backend::libs::{CudaEnv, with_cuda_env};
    use crate::backend::ort_plan::find_cuda_file;
    let name = "bop-guard-test-nvinfer.dll";
    let dir = TempDir::new("guard-trt-start");
    std::fs::write(dir.join(name), b"not a library").unwrap();
    if !private_here(&dir, Depth::Tree) {
        return;
    }
    let env = || CudaEnv {
        home: None,
        now: Some(std::ffi::OsString::from(r"C:\Windows\System32")),
        at_start: Some(dir.as_os_str().to_owned()),
    };
    let cmd = "blue-onyx-prism list-devices";
    with_test_policy(cmd, Class::LoadsRuntime, Elevation::Administrator, || {
        with_cuda_env(env(), || {
            assert_eq!(find_cuda_file(&[name], &[]), Some(dir.join(name)));
        });
    });
    // Not elevated: nothing was confined, so the `PATH` now is the one to read.
    with_cuda_env(env(), || assert_eq!(find_cuda_file(&[name], &[]), None));
}

/// Unix on the real system, read only: `/usr` and the folders above it pass (root owns them,
/// nobody else may write them). An unconditional check that the rule lets a private folder pass.
#[cfg(unix)]
#[test]
fn usr_passes_on_unix() {
    assert_eq!(
        verdict(Path::new("/usr"), Depth::Shallow),
        Verdict::AdminOnly
    );
}

/// The preflight and the load judge the folder OpenVINO really comes from: the downloaded one while
/// `openvino_dir` names a folder without the library, the named one as soon as it has it.
#[test]
fn the_folder_openvino_really_comes_from_is_judged() {
    if !crate::test_dirs::in_own_process(
        "backend::load_guard::tests::the_folder_openvino_really_comes_from_is_judged",
    ) {
        return;
    }
    const LIST: &str = "blue-onyx-prism list-devices";
    let root = TempDir::new("guard-fallback");
    let (named, downloaded) = (root.join("named"), root.join("openvino"));
    std::fs::create_dir_all(&named).unwrap();
    crate::test_dirs::put_openvino(&downloaded);
    if !private_here(&root, Depth::Tree) || !open_up(&named) {
        return;
    }
    let config = crate::config::Config {
        download_dir: Some(root.to_path_buf()),
        openvino_dir: Some(named.clone()),
        ..Default::default()
    };
    let preflight = || crate::cli::guard_preflight(&config, Class::LoadsRuntime, false);
    let load = || {
        let dir = config.openvino_dir_effective();
        crate::backend::libs::prepare_environment(dir.as_deref())
    };
    with_test_policy(LIST, Class::LoadsRuntime, Elevation::Administrator, || {
        preflight().unwrap();
        // The library lands in the open folder after the preflight.
        crate::test_dirs::put_openvino(&named);
        let e = load().unwrap_err();
        assert!(is_refusal(&e, LIST) && e.contains("named"), "{e}");
        std::fs::remove_dir_all(named.join("runtime")).unwrap();
        load().unwrap();
    });
}

/// `openvino_dir` names a private folder, but one without the library: the downloaded OpenVINO that
/// is used instead lies in an open one, and is refused.
#[test]
fn an_open_downloaded_openvino_is_refused_whatever_folder_is_named() {
    // In a process of its own: a folder another test had chosen would be judged instead (Windows).
    if !crate::test_dirs::in_own_process(
        "backend::load_guard::tests::an_open_downloaded_openvino_is_refused_whatever_folder_is_named",
    ) {
        return;
    }
    const LIST: &str = "blue-onyx-prism list-devices";
    let root = TempDir::new("guard-fallback-open");
    let (named, downloaded) = (root.join("named"), root.join("openvino"));
    std::fs::create_dir_all(&named).unwrap();
    crate::test_dirs::put_openvino(&downloaded);
    if !private_here(&root, Depth::Tree) || !open_up(&downloaded) {
        return;
    }
    let config = crate::config::Config {
        download_dir: Some(root.to_path_buf()),
        openvino_dir: Some(named),
        ..Default::default()
    };
    with_test_policy(LIST, Class::LoadsRuntime, Elevation::Administrator, || {
        let e = crate::cli::guard_preflight(&config, Class::LoadsRuntime, false).unwrap_err();
        assert!(is_refusal(&e, LIST), "{e}");
        let dir = config.openvino_dir_effective();
        let e = crate::backend::libs::prepare_environment(dir.as_deref()).unwrap_err();
        assert!(is_refusal(&e, LIST), "{e}");
    });
}
