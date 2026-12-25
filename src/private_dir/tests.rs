//! Tests of the secrets' folder ([`super`]): links, permissions on Unix and Windows, inherited
//! rights and private files.

use super::*;

/// [`super::ensure_with`], letting the folder go at once.
fn ensure_with(
    data_root: &Path,
    protect: &dyn Fn(&Path) -> Result<(), String>,
    protected: &dyn Fn(&Path) -> Result<bool>,
) -> Result<(PathBuf, Option<String>)> {
    super::ensure_with(data_root, protect, protected).map(|(d, w)| (d.to_path_buf(), w))
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch() -> Scratch {
    let d = std::env::temp_dir().join(format!("bo_private_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    Scratch(d)
}

fn names(dir: &Path) -> Vec<String> {
    let mut n: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    n.sort();
    n
}

/// A probe answering "protected" (the installer's folder, or any Unix folder).
fn protected(_: &Path) -> Result<bool> {
    Ok(true)
}

/// `link` pointing at the folder `target`: a symlink on Unix, a junction on Windows (what a
/// local account can make without any privilege).
fn link_dir(target: &Path, link: &Path) {
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, link).unwrap();
    #[cfg(windows)]
    {
        let out = std::process::Command::new("cmd")
            .args(["/c", "mklink", "/J"])
            .arg(link)
            .arg(target)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
    }
}

/// S1c L7: any reparse point is refused, not only the ones std calls symlinks: cloud-files
/// placeholders (tags 0x9000xx1A with FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS or _OPEN) and
/// other tags carry only FILE_ATTRIBUTE_REPARSE_POINT.
#[test]
fn any_reparse_point_is_a_link() {
    const DIRECTORY: u32 = 0x10;
    const RECALL_ON_OPEN: u32 = 0x4_0000;
    const RECALL_ON_DATA_ACCESS: u32 = 0x40_0000;
    const PINNED: u32 = 0x8_0000;
    assert!(!is_link(false, 0));
    assert!(!is_link(false, DIRECTORY));
    assert!(!is_link(false, DIRECTORY | PINNED));
    assert!(is_link(true, 0), "a Unix symlink");
    assert!(is_link(true, DIRECTORY | REPARSE_POINT), "a junction");
    assert!(
        is_link(false, DIRECTORY | REPARSE_POINT),
        "a tag std does not call a symlink"
    );
    assert!(is_link(false, DIRECTORY | REPARSE_POINT | RECALL_ON_OPEN));
    assert!(is_link(
        false,
        DIRECTORY | REPARSE_POINT | RECALL_ON_DATA_ACCESS | PINNED
    ));
}

/// S1 review: an `auth` or `auth/tls` that is a link (a junction on Windows, which std's
/// `symlink_metadata` reports as a symlink; `is_dir` follows it) is refused, and nothing is
/// written through it.
#[test]
fn a_linked_auth_folder_is_refused() {
    let root = scratch();
    let target = root.0.join("theirs");
    std::fs::create_dir_all(&target).unwrap();
    let auth = path(&root.0);
    link_dir(&target, &auth);
    assert!(
        auth.is_dir(),
        "a link to a folder looks like a folder when followed"
    );
    let e = ensure_with(&root.0, &|_| Ok(()), &protected).unwrap_err();
    assert!(e.to_string().contains("is a link"), "{e:#}");
    assert!(names(&target).is_empty());

    // `auth` itself a real folder, `auth/tls` a link.
    #[cfg(unix)]
    std::fs::remove_file(&auth).unwrap();
    #[cfg(windows)]
    std::fs::remove_dir(&auth).unwrap();
    assert!(target.is_dir(), "removing the link keeps its target");
    let (auth, _) = ensure_with(&root.0, &|_| Ok(()), &protected).unwrap();
    link_dir(&target, &auth.join("tls"));
    let e = ensure_child(&auth, "tls").unwrap_err();
    assert!(e.to_string().contains("is a link"), "{e:#}");
    // A real folder passes.
    assert!(ensure_child(&auth, "other").is_ok());
}

#[test]
fn ensure_makes_the_folder_once_and_protects_only_a_new_one() {
    let root = scratch();
    let data_root = root.0.join("data");
    let calls = std::cell::Cell::new(0);
    let protect = |dir: &Path| {
        assert!(dir.is_dir());
        calls.set(calls.get() + 1);
        Ok(())
    };
    let probed = std::cell::Cell::new(0);
    let probe = |_: &Path| {
        probed.set(probed.get() + 1);
        Ok(true)
    };
    let (dir, warning) = ensure_with(&data_root, &protect, &probe).unwrap();
    assert_eq!(dir, data_root.join(DIR_NAME));
    assert_eq!(warning, None);
    assert_eq!(
        probed.get(),
        0,
        "a folder made now is protected without asking"
    );
    let (again, warning) = ensure_with(&data_root, &protect, &probe).unwrap();
    assert_eq!(again, dir);
    assert_eq!(warning, None);
    assert_eq!(
        calls.get(),
        1,
        "an existing protected folder keeps its DACL"
    );
    assert_eq!(probed.get(), 1);
    // A file in its place is an error, never replaced.
    let other = root.0.join("other");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(other.join(DIR_NAME), "x").unwrap();
    assert!(ensure_with(&other, &protect, &probe).is_err());
}

/// RA-044: a start that crashed (or failed) between creating the folder and restricting it
/// left an existing, unprotected folder; the next start protects it and says which secrets to
/// replace. A probe that cannot read the DACL leaves the folder alone.
#[test]
fn an_existing_unprotected_folder_is_protected_again() {
    let root = scratch();
    // The crash: the folder exists, its DACL was never restricted.
    std::fs::create_dir_all(path(&root.0)).unwrap();
    let calls = std::cell::Cell::new(0);
    let protect = |_: &Path| {
        calls.set(calls.get() + 1);
        Ok(())
    };
    let (dir, warning) = ensure_with(&root.0, &protect, &|_| Ok(false)).unwrap();
    assert_eq!(calls.get(), 1, "the unprotected folder is protected");
    let w = warning.unwrap();
    assert!(w.contains("tls-regenerate"), "{w}");
    assert!(w.contains("admin-token --rotate"), "{w}");
    assert!(w.contains(&dir.display().to_string()), "{w}");
    // Unknown (the DACL cannot be read): nothing proves it needs it, nothing is tried.
    let (_, warning) = ensure_with(&root.0, &protect, &|_| Err(anyhow::anyhow!("denied"))).unwrap();
    assert_eq!(warning, None);
    assert_eq!(calls.get(), 1);
    // Protecting it fails (LocalService without WRITE_DAC): the advice says the next start
    // tries again.
    let (_, warning) = ensure_with(&root.0, &|_| Err("Access is denied".to_string()), &|_| {
        Ok(false)
    })
    .unwrap();
    let w = warning.unwrap();
    assert!(w.contains("Access is denied"), "{w}");
    assert!(w.contains("Every start tries again"), "{w}");
}

/// The real probe runs once per folder and process (every secret write calls `ensure`).
#[test]
fn the_real_probe_asks_once_per_folder() {
    let root = scratch();
    let dir = ensure(&root.0).unwrap();
    // Off Windows the probe always says protected; on Windows `ensure` made and protected
    // it. Either way the next ask is answered from memory.
    assert!(first_check_protected(&dir).unwrap());
    let gone = root.0.join("never-made");
    assert!(first_check_protected(&gone).unwrap_or(false) || cfg!(windows));
    assert!(first_check_protected(&gone).unwrap(), "asked once");
}

#[test]
fn a_failed_acl_is_a_warning_and_the_folder_is_still_usable() {
    let root = scratch();
    let (dir, warning) = ensure_with(&root.0, &|_| Err("Access is denied".to_string()), &|_| {
        Ok(false)
    })
    .unwrap();
    let w = warning.unwrap();
    assert!(w.contains("Access is denied"), "{w}");
    assert!(w.contains("administrator"), "{w}");
    write_file(&dir, "x", "y").unwrap();
    assert_eq!(std::fs::read_to_string(dir.join("x")).unwrap(), "y");
}

/// Audit S1c N2: a folder the service made under an installer's data root, which it cannot
/// give its own DACL, inherits private permissions: no warning (it was one on every start).
/// A probe that cannot tell keeps the warning.
#[test]
fn a_folder_that_inherits_private_permissions_is_not_warned_about() {
    let root = scratch();
    let (_, warning) = ensure_with(
        &root.0,
        &|_| Err("Access is denied".to_string()),
        &protected,
    )
    .unwrap();
    assert_eq!(warning, None);
    let other = scratch();
    let (_, warning) = ensure_with(&other.0, &|_| Err("Access is denied".to_string()), &|_| {
        Err(anyhow::anyhow!("denied"))
    })
    .unwrap();
    assert!(warning.unwrap().contains("Access is denied"));
}

/// The real probe on Windows: a folder inheriting from an owner-only parent is private
/// already; one whose parent gives Users read, or LocalService anything, is not.
#[cfg(windows)]
#[test]
fn private_already_reads_what_the_folder_inherits() {
    let root = scratch();
    let icacls = |dir: &Path, args: &[&str]| {
        let out = std::process::Command::new("icacls")
            .arg(dir)
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{args:?}: {out:?}");
    };
    // OWNER RIGHTS full control keeps this account (the owner) able to remove it all.
    icacls(
        &root.0,
        &["/inheritance:r", "/grant:r", "*S-1-3-4:(OI)(CI)F", "/Q"],
    );
    if crate::backend::acl::read_dacl(&root.0).unwrap() == crate::backend::acl::Dacl::NoAcls {
        return;
    }
    let child = root.0.join("child");
    std::fs::create_dir(&child).unwrap();
    assert!(!crate::backend::acl::dacl_protected(&child).unwrap());
    assert!(private_already(&child).unwrap());
    icacls(&root.0, &["/grant", "*S-1-5-19:(OI)(CI)(RX)", "/Q"]);
    assert!(!private_already(&child).unwrap(), "LocalService reaches it");
    icacls(&root.0, &["/remove:g", "*S-1-5-19", "/Q"]);
    assert!(private_already(&child).unwrap());
    // Audit S1c review S1: an allowlist, not a list of broad groups. Any other account that
    // the folder above passes on read access to makes it not private: ALL APPLICATION
    // PACKAGES, NETWORK SERVICE, another service's SID (TrustedInstaller's), Guests.
    for other in [
        "S-1-15-2-1",
        "S-1-5-20",
        "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464",
        "S-1-5-32-546",
    ] {
        icacls(&root.0, &["/grant", &format!("*{other}:(OI)(CI)(R)"), "/Q"]);
        assert!(!private_already(&child).unwrap(), "{other} reads it");
        icacls(&root.0, &["/remove:g", &format!("*{other}"), "/Q"]);
        assert!(private_already(&child).unwrap(), "{other} removed");
    }
    icacls(&root.0, &["/grant", "*S-1-5-32-545:(OI)(CI)(R)", "/Q"]);
    assert!(!private_already(&child).unwrap(), "Users read it");
}

#[test]
fn only_root_hands_files_over_and_never_to_root() {
    assert_eq!(chown_to(0, (1001, 1002)), Some((1001, 1002)));
    assert_eq!(chown_to(0, (0, 0)), None);
    assert_eq!(chown_to(1001, (1001, 1001)), None);
    assert_eq!(chown_to(1000, (1001, 1001)), None);
}

#[test]
fn write_file_replaces_and_leaves_no_temporary_file() {
    let root = scratch();
    let dir = ensure(&root.0).unwrap();
    let tls = ensure_child(&dir, "tls").unwrap();
    write_file(&tls, "key.pem", "one").unwrap();
    write_file(&tls, "key.pem", "two").unwrap();
    assert_eq!(std::fs::read_to_string(tls.join("key.pem")).unwrap(), "two");
    assert_eq!(names(&tls), ["key.pem"]);
    // A rename that cannot happen (a folder with something in it in the way) keeps it so.
    std::fs::create_dir_all(tls.join("busy").join("inside")).unwrap();
    assert!(write_file(&tls, "busy", "x").is_err());
    assert_eq!(names(&tls), ["busy", "key.pem"]);
    assert_eq!(
        names(&root.0),
        [DIR_NAME],
        "nothing written in the data root"
    );
}

#[cfg(unix)]
#[test]
fn folders_are_0700_and_files_0600_on_unix() {
    use std::os::unix::fs::PermissionsExt;
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    let root = scratch();
    let dir = ensure(&root.0).unwrap();
    assert_eq!(mode(&dir), 0o700);
    // A folder made looser by hand is closed again.
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    ensure(&root.0).unwrap();
    assert_eq!(mode(&dir), 0o700);
    let tls = ensure_child(&dir, "tls").unwrap();
    assert_eq!(mode(&tls), 0o700);
    write_file(&tls, "key.pem", "secret").unwrap();
    assert_eq!(mode(&tls.join("key.pem")), 0o600);
}

/// RA-044 on the real OS: an `auth` folder left with the inherited DACL (a crash before
/// icacls) is protected by the next `ensure`, and then reads as protected.
#[cfg(windows)]
#[test]
fn an_inherited_windows_folder_is_repaired() {
    let root = scratch();
    let dir = path(&root.0);
    std::fs::create_dir_all(&dir).unwrap();
    assert!(!crate::backend::acl::dacl_protected(&dir).unwrap());
    let (_, warning) = ensure_with(
        &root.0,
        &protect_new_folder,
        &crate::backend::acl::dacl_protected,
    )
    .unwrap();
    let w = warning.unwrap();
    assert!(w.contains("tls-regenerate"), "{w}");
    assert!(crate::backend::acl::dacl_protected(&dir).unwrap());
    let (_, warning) = ensure_with(
        &root.0,
        &protect_new_folder,
        &crate::backend::acl::dacl_protected,
    )
    .unwrap();
    assert_eq!(warning, None, "a protected folder is left alone");
}

/// The real Windows DACL: nothing for Users (S-1-5-32-545), Administrators and SYSTEM in it,
/// nothing inherited.
#[cfg(windows)]
#[test]
fn the_windows_folder_has_no_users_entry() {
    let root = scratch();
    let (dir, warning) = ensure_with(&root.0, &protect_new_folder, &protected).unwrap();
    assert_eq!(warning, None);
    // Passed as -EncodedCommand (base64 of UTF-16LE): quotes inside a -Command argument do
    // not survive Windows' command-line parsing intact. Stop on the first error, so a failed
    // Get-Acl fails the run with its message instead of printing empty values.
    let script = format!(
        "$ErrorActionPreference = 'Stop'\n\
             $a = Get-Acl -LiteralPath '{}'\n\
             \"protected=$($a.AreAccessRulesProtected)\"\n\
             foreach ($r in $a.Access) {{ \
               $r.IdentityReference.Translate([System.Security.Principal.SecurityIdentifier]).Value }}\n",
        dir.display().to_string().replace('\'', "''")
    );
    let encoded = {
        use base64::Engine as _;
        let bytes: Vec<u8> = script.encode_utf16().flat_map(u16::to_le_bytes).collect();
        base64::engine::general_purpose::STANDARD.encode(bytes)
    };
    // Without PSModulePath (see the helper): started from PowerShell 7, as CI's steps are,
    // Windows PowerShell would inherit 7's module path and fail to load Get-Acl's module.
    let out = crate::system_info::windows_powershell_command(
        crate::system_info::windows_powershell_exe(),
    )
    .args(["-NoProfile", "-NonInteractive", "-EncodedCommand", &encoded])
    .output()
    .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{text}\n{err}");
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    assert!(lines.contains(&"protected=True"), "{text}");
    assert!(lines.contains(&"S-1-5-32-544"), "{text}");
    assert!(lines.contains(&"S-1-5-18"), "{text}");
    assert!(!lines.contains(&"S-1-5-32-545"), "{text}");
    assert!(!lines.contains(&"S-1-1-0"), "Everyone: {text}");
}

/// The folder's mode is set on the folder itself: a link in its place keeps its target as it
/// was.
#[cfg(unix)]
#[test]
fn closing_a_folder_never_follows_a_link() {
    use std::os::unix::fs::PermissionsExt;
    let root = scratch();
    let target = root.0.join("theirs");
    std::fs::create_dir(&target).unwrap();
    std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755)).unwrap();
    let link = root.0.join("auth");
    link_dir(&target, &link);
    let e = close_unix(&link, &root.0).unwrap_err();
    assert!(format!("{e:#}").contains("is a link"), "{e:#}");
    let mode = std::fs::metadata(&target).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o755);
}

/// While an elevated command asks who it is (`whoami`, the step before `icacls`), `auth` can be
/// neither renamed, deleted nor made a junction; nor can `auth/tls` until its last write.
#[cfg(windows)]
#[test]
fn an_elevated_command_holds_the_folder_while_it_sets_permissions() {
    use crate::backend::acl::{assert_held, junction_in_place};
    use crate::backend::load_guard::{Class, Elevation, with_test_policy};
    let root = scratch();
    let target = root.0.join("target");
    std::fs::create_dir(&target).unwrap();
    let asked = std::cell::Cell::new(false);
    let protect = |dir: &Path| {
        let run = |tool: &str, _: &[std::ffi::OsString]| -> Result<String, String> {
            if tool == "whoami.exe" {
                asked.set(true);
                assert_held(dir, &target);
                return Ok("\"pc\\me\",\"S-1-5-21-9-1001\"\r\n".to_string());
            }
            Ok(String::new())
        };
        acl::protect(dir, Ok(None), &run, acl::ServiceAccess::Modify)
    };
    let admin = Elevation::Administrator;
    with_test_policy(
        "blue-onyx-prism setup-code",
        Class::NoRuntime,
        admin,
        || {
            let (auth, _) = super::ensure_with(&root.0, &protect, &protected).unwrap();
            assert!(asked.get());
            let tls = ensure_child(&auth, "tls").unwrap();
            assert_held(&tls, &target);
            write_file(&tls, "key.pem", "x").unwrap();
            assert_held(&auth, &target);
        },
    );
    // Let go, with nothing left behind; made a junction now, it is refused.
    let auth = path(&root.0);
    assert_eq!(names(&auth), ["tls"]);
    assert_eq!(names(&auth.join("tls")), ["key.pem"]);
    std::fs::remove_dir_all(auth.join("tls")).unwrap();
    junction_in_place(&auth, &target).unwrap();
    assert!(super::ensure_with(&root.0, &protect, &protected).is_err());
    assert!(names(&target).is_empty());
}
