//! Tests of the folder DACL inspection ([`super`]): which allow entries count as admin-only, the
//! real DACL on Windows, what other systems answer, and held folders.

use super::*;

/// The entry rule: allow entries of the broad groups with a write bit; never the folder's
/// own accounts, SYSTEM or Administrators, never read-only or deny entries.
#[test]
fn only_broad_allow_entries_with_write_count() {
    const MODIFY: u32 = 0x0013_01bf;
    const FULL: u32 = 0x001f_01ff;
    const READ_EXECUTE: u32 = 0x0012_00a9;
    const ADD_SUBDIR: u32 = 0x0000_0004;
    for sid in BROAD_SIDS {
        assert!(ace_grants_write(0, MODIFY, sid), "{sid}");
        assert!(ace_grants_write(0, FULL, sid), "{sid}");
        assert!(ace_grants_write(0, ADD_SUBDIR, sid), "{sid}");
        assert!(ace_grants_write(0, 0x4000_0000, sid), "GENERIC_WRITE {sid}");
        assert!(!ace_grants_write(0, READ_EXECUTE, sid), "{sid}");
        assert!(!ace_grants_write(1, FULL, sid), "deny {sid}");
    }
    // An owner-only folder (the user, SYSTEM, Administrators, CREATOR OWNER).
    for sid in [
        "S-1-5-21-1-2-3-1001",
        "S-1-5-18",
        "S-1-5-32-544",
        "S-1-3-0",
        "S-1-5-19",
    ] {
        assert!(!ace_grants_write(0, FULL, sid), "{sid}");
    }
}

/// S1d: who besides administrators may change an elevated command's runtime or tools folder.
/// Reading is fine (Users read Program Files); writing, deleting or re-permissioning by anyone
/// but Administrators, SYSTEM, TrustedInstaller and this account is not, the service's SID
/// included; the owner counts unless OWNER RIGHTS limits it. Above the folder only the rights
/// that swap it count, and inherit-only entries are skipped there.
#[test]
fn admin_only_writers_is_an_allowlist_of_writers() {
    const SVC: &str = "S-1-5-80-1-2-3-4-5";
    const ME: &str = "S-1-5-21-1-2-3-1001";
    const FULL: u32 = 0x001f_01ff;
    const MODIFY: u32 = 0x0013_01bf;
    const READ_EXECUTE: u32 = 0x0012_00a9;
    const ADD_BOTH: u32 = 0x0000_0006 | READ_EXECUTE;
    let allow = |sid: &str, flags: u8, mask: u32| DaclEntry {
        ace_type: 0,
        flags,
        mask,
        sid: sid.to_string(),
    };
    // `C:\Program Files` as Windows ships it.
    let program_files = Dacl::Entries {
        owner: TRUSTED_INSTALLER_SID.to_string(),
        entries: vec![
            allow(TRUSTED_INSTALLER_SID, 0, MODIFY),
            allow(TRUSTED_INSTALLER_SID, 0x0a, 0x1000_0000),
            allow("S-1-5-18", 0, MODIFY),
            allow("S-1-5-18", 0x0b, 0x1000_0000),
            allow("S-1-5-32-544", 0, MODIFY),
            allow("S-1-5-32-544", 0x0b, 0x1000_0000),
            allow("S-1-5-32-545", 0, READ_EXECUTE),
            allow("S-1-5-32-545", 0x0b, 0xa000_0000),
            allow(CREATOR_OWNER_SID, 0x0b, 0x1000_0000),
            allow("S-1-15-2-1", 0, READ_EXECUTE),
            allow("S-1-15-2-1", 0x0b, 0xa000_0000),
        ],
    };
    assert_eq!(
        admin_only_writers(&program_files, ME, WRITE_BITS, false),
        None
    );
    assert_eq!(
        admin_only_writers(&program_files, ME, REPLACE_BITS, true),
        None
    );
    // This account may write; a shared service account may not stand for it.
    let mine = Dacl::Entries {
        owner: ME.to_string(),
        entries: vec![allow(ME, 0x03, FULL), allow("S-1-5-18", 0x03, FULL)],
    };
    assert_eq!(admin_only_writers(&mine, ME, WRITE_BITS, false), None);
    assert_eq!(
        admin_only_writers(&mine, "S-1-5-19", WRITE_BITS, false).as_deref(),
        Some(ME)
    );
    // The installer's data root: the service's SID may modify what is made inside
    // (inherit-only) and add to the folder itself. Inside, that is a writer; above a
    // runtime folder it swaps nothing.
    let data_root = Dacl::Entries {
        owner: "S-1-5-32-544".to_string(),
        entries: vec![
            allow("S-1-5-32-544", 0x03, FULL),
            allow("S-1-5-18", 0x03, FULL),
            allow(SVC, 0x0b, MODIFY),
            allow(SVC, 0, ADD_BOTH),
            allow(OWNER_RIGHTS_SID, 0x03, 0x0002_0000),
        ],
    };
    assert_eq!(
        admin_only_writers(&data_root, ME, WRITE_BITS, false).as_deref(),
        Some(SVC)
    );
    assert_eq!(admin_only_writers(&data_root, ME, REPLACE_BITS, true), None);
    // A runtime folder the service made: it owns it (no OWNER RIGHTS entry) and inherits
    // modify.
    let services = Dacl::Entries {
        owner: "S-1-5-19".to_string(),
        entries: vec![allow("S-1-5-32-544", 0x10, FULL), allow(SVC, 0x10, MODIFY)],
    };
    assert_eq!(
        admin_only_writers(&services, ME, WRITE_BITS, false).as_deref(),
        Some(SVC)
    );
    let owned = Dacl::Entries {
        owner: "S-1-5-19".to_string(),
        entries: vec![allow("S-1-5-32-544", 0x10, FULL)],
    };
    assert_eq!(
        admin_only_writers(&owned, ME, WRITE_BITS, false).as_deref(),
        Some("owner S-1-5-19")
    );
    // ... unless OWNER RIGHTS leaves the owner reading the permissions only; one that
    // grants write gives the owner its say back.
    let limited = |mask: u32| Dacl::Entries {
        owner: "S-1-5-19".to_string(),
        entries: vec![
            allow("S-1-5-32-544", 0x10, FULL),
            allow(OWNER_RIGHTS_SID, 0, mask),
        ],
    };
    assert_eq!(
        admin_only_writers(&limited(READ_EXECUTE), ME, WRITE_BITS, false),
        None
    );
    assert_eq!(
        admin_only_writers(&limited(MODIFY), ME, WRITE_BITS, false).as_deref(),
        Some("owner S-1-5-19")
    );
    // Above: delete-child, delete, permissions or all rights by anyone else swap the folder.
    for bits in [0x40, 0x0001_0000, 0x0004_0000, 0x0008_0000, 0x1000_0000] {
        let above = Dacl::Entries {
            owner: "S-1-5-18".to_string(),
            entries: vec![allow("S-1-5-32-545", 0, bits | READ_EXECUTE)],
        };
        assert_eq!(
            admin_only_writers(&above, ME, REPLACE_BITS, true).as_deref(),
            Some("S-1-5-32-545"),
            "{bits:#x}"
        );
        let inherit_only = Dacl::Entries {
            owner: "S-1-5-18".to_string(),
            entries: vec![allow("S-1-5-32-545", 0x0b, bits)],
        };
        assert_eq!(
            admin_only_writers(&inherit_only, ME, REPLACE_BITS, true),
            None
        );
        assert!(admin_only_writers(&inherit_only, ME, WRITE_BITS, false).is_some());
    }
    // A drive root: its own delete right swaps nothing (Windows never deletes or renames
    // `C:\`), so Authenticated Users' Modify on it passes; delete-child or more does not.
    let root = Dacl::Entries {
        owner: "S-1-5-18".to_string(),
        entries: vec![
            allow("S-1-5-32-544", 0x10, FULL),
            allow("S-1-5-11", 0x10, MODIFY),
            allow("S-1-5-11", 0x1b, MODIFY),
            allow("S-1-5-32-545", 0x10, READ_EXECUTE),
        ],
    };
    assert_eq!(
        admin_only_writers(&root, ME, REPLACE_BITS, true).as_deref(),
        Some("S-1-5-11")
    );
    assert_eq!(admin_only_writers(&root, ME, ROOT_REPLACE_BITS, true), None);
    for bits in [0x40, 0x0004_0000, 0x0008_0000, 0x1000_0000] {
        let root = Dacl::Entries {
            owner: "S-1-5-18".to_string(),
            entries: vec![allow("S-1-5-11", 0, MODIFY | bits)],
        };
        assert_eq!(
            admin_only_writers(&root, ME, ROOT_REPLACE_BITS, true).as_deref(),
            Some("S-1-5-11"),
            "{bits:#x}"
        );
    }
    // Writing the attributes or extended attributes changes the folder too.
    for bits in [0x10, 0x100] {
        let attrs = Dacl::Entries {
            owner: "S-1-5-18".to_string(),
            entries: vec![allow("S-1-5-32-545", 0, bits | READ_EXECUTE)],
        };
        assert_eq!(
            admin_only_writers(&attrs, ME, WRITE_BITS, false).as_deref(),
            Some("S-1-5-32-545"),
            "{bits:#x}"
        );
    }
    // No permissions, a NULL DACL, an entry type not read: never admin-only.
    assert!(admin_only_writers(&Dacl::NoAcls, ME, WRITE_BITS, false).is_some());
    assert!(
        admin_only_writers(
            &Dacl::Null {
                owner: ME.to_string()
            },
            ME,
            REPLACE_BITS,
            true
        )
        .is_some()
    );
    let mut object = allow(ME, 0, FULL);
    object.ace_type = 5;
    let odd = Dacl::Entries {
        owner: ME.to_string(),
        entries: vec![object],
    };
    assert!(admin_only_writers(&odd, ME, WRITE_BITS, false).is_some());
}

/// The allowlist (audit S1c review S1): only Administrators, SYSTEM, the service's SID, this
/// account (never LocalService or NetworkService), OWNER RIGHTS and inherit-only CREATOR
/// OWNER; the owner too unless OWNER RIGHTS limits it to reading the permissions.
#[test]
fn only_trusted_is_an_allowlist() {
    const SVC: &str = "S-1-5-80-1-2-3-4-5";
    const ME: &str = "S-1-5-21-1-2-3-1001";
    const FULL: u32 = 0x001f_01ff;
    let allow = |sid: &str, flags: u8, mask: u32| DaclEntry {
        ace_type: 0,
        flags,
        mask,
        sid: sid.to_string(),
    };
    let base = || {
        vec![
            allow("S-1-5-32-544", 0x03, FULL),
            allow("S-1-5-18", 0x03, FULL),
            allow(SVC, 0x0b, 0x0013_01bf),
            allow(OWNER_RIGHTS_SID, 0x03, 0x0002_0000),
        ]
    };
    let with = |owner: &str, extra: Vec<DaclEntry>| Dacl::Entries {
        owner: owner.to_string(),
        entries: base().into_iter().chain(extra).collect(),
    };
    // The installer's layout, owned by LocalService (what an older MSI's service created):
    // private.
    assert!(only_trusted(&with("S-1-5-19", vec![]), ME, SVC));
    // ... and owned by the service's virtual account (what it creates from S1d on), whether
    // this process is the service or an administrator's command.
    assert!(only_trusted(&with(SVC, vec![]), SVC, SVC));
    assert!(only_trusted(&with(SVC, vec![]), ME, SVC));
    assert!(only_trusted(
        &with(ME, vec![allow(ME, 0x03, FULL)]),
        ME,
        SVC
    ));
    assert!(only_trusted(
        &with(ME, vec![allow(CREATOR_OWNER_SID, 0x0b, FULL)]),
        ME,
        SVC
    ));
    // A deny entry only takes away.
    let mut deny = allow("S-1-1-0", 0, FULL);
    deny.ace_type = 1;
    assert!(only_trusted(&with(ME, vec![deny]), ME, SVC));
    // Anyone else with any access, read or inherit-only included.
    for other in [
        "S-1-1-0",
        "S-1-5-32-545",
        "S-1-5-11",
        "S-1-5-19",
        "S-1-5-20",
        "S-1-15-2-1",
        "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464",
        "S-1-5-21-1-2-3-513",
        "S-1-5-21-1-2-3-1002",
    ] {
        assert!(
            !only_trusted(&with(ME, vec![allow(other, 0, 0x0012_00a9)]), ME, SVC),
            "{other}"
        );
        assert!(
            !only_trusted(&with(ME, vec![allow(other, 0x0b, 0x0002_0000)]), ME, SVC),
            "{other} inherit-only"
        );
    }
    // CREATOR OWNER on the folder itself, an object entry, a NULL DACL, no permissions.
    assert!(!only_trusted(
        &with(ME, vec![allow(CREATOR_OWNER_SID, 0x03, FULL)]),
        ME,
        SVC
    ));
    let mut object = allow(ME, 0, FULL);
    object.ace_type = 5;
    assert!(!only_trusted(&with(ME, vec![object]), ME, SVC));
    assert!(!only_trusted(
        &Dacl::Null {
            owner: ME.to_string()
        },
        ME,
        SVC
    ));
    assert!(!only_trusted(&Dacl::NoAcls, ME, SVC));
    // This account is trusted, unless it is a shared service account.
    for shared in SHARED_ACCOUNTS {
        assert!(!only_trusted(
            &with(ME, vec![allow(shared, 0x03, FULL)]),
            shared,
            SVC
        ));
    }
    // The owner: an untrusted owner is fine only while OWNER RIGHTS limits it.
    let no_ow = |owner: &str| Dacl::Entries {
        owner: owner.to_string(),
        entries: base()
            .into_iter()
            .filter(|e| e.sid != OWNER_RIGHTS_SID)
            .collect(),
    };
    assert!(only_trusted(&no_ow(ME), ME, SVC));
    assert!(only_trusted(&no_ow("S-1-5-32-544"), ME, SVC));
    assert!(!only_trusted(&no_ow("S-1-5-19"), ME, SVC));
    assert!(!only_trusted(&no_ow("S-1-5-21-1-2-3-1002"), ME, SVC));
    let ow_full = with("S-1-5-19", vec![allow(OWNER_RIGHTS_SID, 0x03, FULL)]);
    assert!(
        !only_trusted(&ow_full, ME, SVC),
        "OWNER RIGHTS full control"
    );
    let ow_inherit_only = Dacl::Entries {
        owner: "S-1-5-19".to_string(),
        entries: base()
            .into_iter()
            .map(|mut e| {
                if e.sid == OWNER_RIGHTS_SID {
                    e.flags = 0x0b;
                }
                e
            })
            .collect(),
    };
    assert!(
        !only_trusted(&ow_inherit_only, ME, SVC),
        "an inherit-only OWNER RIGHTS entry does not limit the folder's owner"
    );
}

/// The real DACL and this process's account.
#[cfg(windows)]
#[test]
fn read_dacl_reads_the_owner_and_every_entry() {
    let dir = std::env::temp_dir().join(format!("bop_acl_{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    let me = current_user_sid().unwrap();
    assert!(me.starts_with("S-1-5-"), "{me}");
    let icacls = |args: &[&str]| {
        let out = std::process::Command::new("icacls")
            .arg(&dir)
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{args:?}: {out:?}");
    };
    icacls(&["/inheritance:r", "/grant:r", "*S-1-3-4:(OI)(CI)F", "/Q"]);
    let read = read_dacl(&dir).unwrap();
    if read == Dacl::NoAcls {
        std::fs::remove_dir_all(&dir).ok();
        return;
    }
    let Dacl::Entries { owner, entries } = read else {
        panic!("{read:?}")
    };
    assert!(!owner.is_empty());
    // `/inheritance:r` keeps explicit entries the temp folder's own DACL had (CI's has
    // SYSTEM, Administrators and the runner's account), so only the OWNER RIGHTS entry and
    // the count's change are checked.
    let ow = entries.iter().find(|e| e.sid == OWNER_RIGHTS_SID);
    assert_eq!(
        ow.map(|e| e.flags & 0x03),
        Some(0x03),
        "(OI)(CI): {entries:?}"
    );
    let before = entries.len();
    icacls(&["/grant", "*S-1-15-2-1:(OI)(CI)(IO)(RX)", "/Q"]);
    let Dacl::Entries { entries, .. } = read_dacl(&dir).unwrap() else {
        panic!("acls")
    };
    assert_eq!(entries.len(), before + 1, "{entries:?}");
    let aap = entries.iter().find(|e| e.sid == "S-1-15-2-1").unwrap();
    assert_eq!(aap.ace_type, 0);
    assert_ne!(aap.flags & INHERIT_ONLY_ACE, 0);
    std::fs::remove_dir_all(&dir).ok();
}

/// A real DACL: an owner-only folder has no broad writer; a read entry for Users is no
/// writer either.
#[cfg(windows)]
#[test]
fn folder_writers_reads_the_real_dacl() {
    let dir = std::env::temp_dir().join(format!("bop_acl_{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    let icacls = |args: &[&str]| {
        let out = std::process::Command::new("icacls")
            .arg(&dir)
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{args:?}: {out:?}");
    };
    // OWNER RIGHTS full control keeps this account (the owner) able to remove the folder.
    icacls(&["/inheritance:r", "/grant:r", "*S-1-3-4:(OI)(CI)F", "/Q"]);
    if folder_writers(&dir).unwrap() == FolderWriters::NoAcls {
        std::fs::remove_dir_all(&dir).ok();
        return;
    }
    assert_eq!(folder_writers(&dir).unwrap(), FolderWriters::Broad(vec![]));
    icacls(&["/grant", "*S-1-5-32-545:(R)", "/Q"]);
    assert_eq!(folder_writers(&dir).unwrap(), FolderWriters::Broad(vec![]));
    icacls(&["/grant", "*S-1-5-32-545:(M)", "/Q"]);
    assert_eq!(
        folder_writers(&dir).unwrap(),
        FolderWriters::Broad(vec!["S-1-5-32-545".to_string()])
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(not(windows))]
#[test]
fn off_windows_every_folder_counts_as_protected() {
    assert!(dacl_protected(&std::env::temp_dir()).unwrap());
}

/// A fresh folder in the temp dir inherits its parent's DACL; after `icacls /inheritance:r`
/// it is protected. A missing folder is an error.
#[cfg(windows)]
#[test]
fn a_folder_is_protected_after_inheritance_is_removed() {
    let dir = std::env::temp_dir().join(format!("bop_acl_{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    assert!(!dacl_protected(&dir).unwrap(), "a new folder inherits");
    let out = std::process::Command::new("icacls")
        .arg(&dir)
        .arg("/inheritance:d")
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    assert!(dacl_protected(&dir).unwrap());
    std::fs::remove_dir_all(&dir).ok();
    assert!(dacl_protected(&dir).is_err());
}

/// Held folders cannot be renamed, deleted or made a junction, and leave nothing behind; let go,
/// an empty one can (the control), and is then refused.
#[cfg(windows)]
#[test]
fn held_folders_stay_what_they_are() {
    let d = crate::test_dirs::TempDir::new("hold");
    let target = d.join("target");
    let (tools, hf) = (d.join("tools"), d.join("tools").join("hf"));
    std::fs::create_dir_all(&hf).unwrap();
    std::fs::create_dir(&target).unwrap();
    let held = hold_folders(&[&tools, &hf]).unwrap();
    assert_held(&hf, &target);
    assert_held(&tools, &target);
    // Writing in them goes on.
    std::fs::write(hf.join("token.tmp"), b"x").unwrap();
    std::fs::rename(hf.join("token.tmp"), hf.join("token")).unwrap();
    std::fs::remove_file(hf.join("token")).unwrap();
    drop(held);
    assert!(std::fs::read_dir(&hf).unwrap().next().is_none());

    junction_in_place(&hf, &target).unwrap();
    let e = hold_folders(&[&tools, &hf]).unwrap_err().to_string();
    assert!(e.contains("is a link"), "{e}");
    // A link further up sends the inner folder elsewhere.
    std::fs::create_dir(target.join("hf")).unwrap();
    let linked = d.join("linked");
    std::fs::create_dir(&linked).unwrap();
    junction_in_place(&linked, &target).unwrap();
    assert!(hold_folders(&[&linked, &linked.join("hf")]).is_err());
    assert!(
        std::fs::read_dir(target.join("hf"))
            .unwrap()
            .next()
            .is_none()
    );
}

#[cfg(not(windows))]
#[test]
fn holding_folders_does_nothing_elsewhere() {
    hold_folders(&[Path::new("/not/there")]).unwrap();
}
