//! Windows folder DACL inspection (audit 2026-11, RA-044): [`dacl_protected`] tells whether a
//! folder's DACL is protected (`SE_DACL_PROTECTED`: it inherits nothing from its parent), so
//! [`crate::private_dir`] can re-protect `auth/` when an earlier start crashed or failed between
//! creating it and restricting it. Lives under `backend/` because it needs `unsafe` FFI.
//!
//! Elsewhere (Unix) folder privacy is a mode, re-applied on every start, and this always answers
//! `Ok(true)` (nothing to repair here).
//!
//! [`folder_writers`] reads a folder's DACL entry by entry (S1): which of the broad local groups
//! ([`BROAD_SIDS`]: Everyone, Users, Authenticated Users, INTERACTIVE) an allow entry gives write
//! access to, or that the volume keeps no permissions at all (FAT, exFAT). The training folder a
//! user picks is checked with it ([`crate::private_dir::open_to_others`]). The decision on each
//! entry ([`ace_grants_write`]) is pure and tested on every OS. [`folder_others`] reads the same
//! entries for any access by those groups or LocalService ([`ace_grants_others`]): a folder of
//! secrets that inherits only such a DACL from an installer-made data root is private already
//! ([`crate::private_dir`], audit S1c N2).

use anyhow::Result;
use std::path::Path;

/// Whether `dir`'s DACL is protected from inheritance (Windows: `GetNamedSecurityInfoW` with
/// `DACL_SECURITY_INFORMATION`, then `SE_DACL_PROTECTED` in the descriptor's control bits). An
/// error when the descriptor cannot be read (no such folder, no `READ_CONTROL` right). Always
/// `Ok(true)` off Windows.
pub fn dacl_protected(dir: &Path) -> Result<bool> {
    #[cfg(windows)]
    {
        windows_dacl_protected(dir)
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
        Ok(true)
    }
}

/// A security descriptor `GetNamedSecurityInfoW` allocated, freed with `LocalFree` on drop.
#[cfg(windows)]
struct Descriptor(windows::Win32::Security::PSECURITY_DESCRIPTOR);

#[cfg(windows)]
impl Drop for Descriptor {
    fn drop(&mut self) {
        if self.0.is_invalid() {
            return;
        }
        // SAFETY: the pointer came from GetNamedSecurityInfoW, which documents LocalFree as its
        // release; it is freed exactly once (this value owns it) and not used afterwards.
        let _ = unsafe {
            windows::Win32::Foundation::LocalFree(Some(windows::Win32::Foundation::HLOCAL(
                self.0.0,
            )))
        };
    }
}

#[cfg(windows)]
fn windows_dacl_protected(dir: &Path) -> Result<bool> {
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::Security::Authorization::{GetNamedSecurityInfoW, SE_FILE_OBJECT};
    use windows::Win32::Security::{
        DACL_SECURITY_INFORMATION, GetSecurityDescriptorControl, PSECURITY_DESCRIPTOR,
        SE_DACL_PROTECTED,
    };
    let wide: Vec<u16> = dir
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut sd = PSECURITY_DESCRIPTOR::default();
    // SAFETY: `wide` is a NUL-terminated UTF-16 path that outlives the call; `sd` is a live,
    // writable out pointer; the owner, group, DACL and SACL out pointers are null (allowed when
    // the descriptor itself is requested). On success `sd` owns a LocalAlloc'd descriptor, freed
    // by `Descriptor`'s drop.
    let rc = unsafe {
        GetNamedSecurityInfoW(
            windows::core::PCWSTR(wide.as_ptr()),
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION,
            None,
            None,
            None,
            None,
            &mut sd,
        )
    };
    if rc != ERROR_SUCCESS {
        anyhow::bail!(
            "reading the permissions of {} failed (Windows error {}); check that the folder \
             exists and that this account may read its permissions",
            dir.display(),
            rc.0
        );
    }
    let sd = Descriptor(sd);
    let (mut control, mut revision) = (0u16, 0u32);
    // SAFETY: `sd.0` is the valid descriptor returned above and stays allocated for the call;
    // `control` and `revision` are live, writable out values.
    unsafe { GetSecurityDescriptorControl(sd.0, &mut control, &mut revision) }.map_err(|e| {
        anyhow::anyhow!(
            "reading the permission flags of {} failed: {e}",
            dir.display()
        )
    })?;
    Ok(control & SE_DACL_PROTECTED.0 != 0)
}

/// Well-known SIDs of groups every local account (or every interactive one) is in: Everyone,
/// Users, Authenticated Users, INTERACTIVE.
pub const BROAD_SIDS: &[&str] = &["S-1-1-0", "S-1-5-32-545", "S-1-5-11", "S-1-5-4"];

/// Access bits that let an account change what is in a folder or the folder itself: add files
/// (`FILE_WRITE_DATA`) or subfolders (`FILE_APPEND_DATA`), delete children or the folder,
/// change its permissions or owner, and the generic write / all rights.
pub const WRITE_BITS: u32 = 0x0000_0002 // FILE_WRITE_DATA / FILE_ADD_FILE
    | 0x0000_0004 // FILE_APPEND_DATA / FILE_ADD_SUBDIRECTORY
    | 0x0000_0040 // FILE_DELETE_CHILD
    | 0x0001_0000 // DELETE
    | 0x0004_0000 // WRITE_DAC
    | 0x0008_0000 // WRITE_OWNER
    | 0x4000_0000 // GENERIC_WRITE
    | 0x1000_0000; // GENERIC_ALL

/// `ACCESS_ALLOWED_ACE_TYPE`.
const ACCESS_ALLOWED_ACE_TYPE: u8 = 0;

/// Whether one DACL entry (its type, access mask and trustee SID as `S-1-...`) lets one of the
/// [`BROAD_SIDS`] write ([`WRITE_BITS`]). Only allow entries count; an inherit-only entry counts
/// too (it grants that access to everything created in the folder). Deny entries and object
/// or callback entries are not read: a refusal never rests on them.
pub fn ace_grants_write(ace_type: u8, mask: u32, sid: &str) -> bool {
    ace_type == ACCESS_ALLOWED_ACE_TYPE && mask & WRITE_BITS != 0 && BROAD_SIDS.contains(&sid)
}

/// Who besides its own accounts may write in a folder ([`folder_writers`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FolderWriters {
    /// The volume keeps no permissions (FAT, exFAT): any local account may write there, and
    /// nothing can be restricted.
    NoAcls,
    /// The [`BROAD_SIDS`] an allow entry of the DACL gives write access to (empty: none). A NULL
    /// DACL (everyone full control) lists Everyone.
    Broad(Vec<String>),
}

/// The broad groups `dir`'s DACL lets write in it ([`FolderWriters`]). Windows only
/// (`GetVolumeInformationW` for `FILE_PERSISTENT_ACLS`, then `GetNamedSecurityInfoW` and
/// `GetAce` over the DACL); elsewhere always `Broad(vec![])` (Unix callers read the mode).
pub fn folder_writers(dir: &Path) -> Result<FolderWriters> {
    #[cfg(windows)]
    {
        windows_folder_entries(dir, ace_grants_write)
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
        Ok(FolderWriters::Broad(Vec::new()))
    }
}

/// LocalService (`S-1-5-19`): every service running as it holds this SID, so an entry for it is
/// an entry for all of them.
pub const LOCAL_SERVICE_SID: &str = "S-1-5-19";

/// Whether one DACL entry gives one of the [`BROAD_SIDS`] or LocalService any access at all
/// (read included; an inherit-only entry counts too). Deny, object and callback entries are not
/// read.
pub fn ace_grants_others(ace_type: u8, mask: u32, sid: &str) -> bool {
    ace_type == ACCESS_ALLOWED_ACE_TYPE
        && mask != 0
        && (BROAD_SIDS.contains(&sid) || sid == LOCAL_SERVICE_SID)
}

/// The broad groups and LocalService that `dir`'s DACL gives any access ([`ace_grants_others`]):
/// whether a folder of secrets that inherits its permissions inherits private ones (an empty
/// list). Windows only; elsewhere always `Broad(vec![])`.
pub fn folder_others(dir: &Path) -> Result<FolderWriters> {
    #[cfg(windows)]
    {
        windows_folder_entries(dir, ace_grants_others)
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
        Ok(FolderWriters::Broad(Vec::new()))
    }
}

/// `p` as a NUL-terminated UTF-16 string.
#[cfg(windows)]
fn wide(p: &std::ffi::OsStr) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    p.encode_wide().chain(std::iter::once(0)).collect()
}

/// Whether the volume holding `dir` keeps permissions (`FILE_PERSISTENT_ACLS`).
#[cfg(windows)]
fn volume_keeps_acls(dir: &Path) -> Result<bool> {
    use windows::Win32::Storage::FileSystem::{GetVolumeInformationW, GetVolumePathNameW};
    /// `FILE_PERSISTENT_ACLS`.
    const PERSISTENT_ACLS: u32 = 0x8;
    let name = wide(dir.as_os_str());
    let mut volume = vec![0u16; 1024];
    // SAFETY: `name` is a NUL-terminated UTF-16 path that outlives the call; `volume` is a
    // writable buffer whose length the binding passes along.
    unsafe { GetVolumePathNameW(windows::core::PCWSTR(name.as_ptr()), &mut volume) }
        .map_err(|e| anyhow::anyhow!("finding the volume of {} failed: {e}", dir.display()))?;
    let mut flags = 0u32;
    // SAFETY: `volume` was NUL-terminated by GetVolumePathNameW and outlives the call; `flags` is
    // a live, writable out value; the buffers left out are optional.
    unsafe {
        GetVolumeInformationW(
            windows::core::PCWSTR(volume.as_ptr()),
            None,
            None,
            None,
            Some(&mut flags),
            None,
        )
    }
    .map_err(|e| anyhow::anyhow!("reading the file system of {} failed: {e}", dir.display()))?;
    Ok(flags & PERSISTENT_ACLS != 0)
}

/// The `S-1-...` text of `sid` (`ConvertSidToStringSidW`).
#[cfg(windows)]
fn sid_text(sid: windows::Win32::Security::PSID) -> Option<String> {
    use windows::Win32::Security::Authorization::ConvertSidToStringSidW;
    let mut text = windows::core::PWSTR::null();
    // SAFETY: `sid` points into a live DACL entry of the descriptor the caller holds; `text` is a
    // live, writable out pointer. On success it owns a LocalAlloc'd string, read once and freed
    // below.
    unsafe { ConvertSidToStringSidW(sid, &mut text) }.ok()?;
    // SAFETY: `text` is the NUL-terminated string ConvertSidToStringSidW returned.
    let out = unsafe { text.to_string() }.ok();
    // SAFETY: allocated by ConvertSidToStringSidW, which documents LocalFree as its release;
    // freed exactly once and not used afterwards.
    let _ = unsafe {
        windows::Win32::Foundation::LocalFree(Some(windows::Win32::Foundation::HLOCAL(
            text.0.cast(),
        )))
    };
    out
}

/// The SIDs of `dir`'s DACL entries that `keep` (type, mask, SID) picks, each once; a NULL DACL
/// (everyone full control) lists Everyone.
#[cfg(windows)]
fn windows_folder_entries(dir: &Path, keep: fn(u8, u32, &str) -> bool) -> Result<FolderWriters> {
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::Security::Authorization::{GetNamedSecurityInfoW, SE_FILE_OBJECT};
    use windows::Win32::Security::{
        ACCESS_ALLOWED_ACE, ACE_HEADER, ACL, DACL_SECURITY_INFORMATION, GetAce,
        PSECURITY_DESCRIPTOR, PSID,
    };
    if !volume_keeps_acls(dir)? {
        return Ok(FolderWriters::NoAcls);
    }
    let name = wide(dir.as_os_str());
    let mut sd = PSECURITY_DESCRIPTOR::default();
    let mut dacl: *mut ACL = std::ptr::null_mut();
    // SAFETY: `name` is a NUL-terminated UTF-16 path that outlives the call; `dacl` and `sd` are
    // live, writable out pointers. On success `sd` owns a LocalAlloc'd descriptor (freed by
    // `Descriptor`'s drop) and `dacl` points into it or is null (a NULL DACL).
    let rc = unsafe {
        GetNamedSecurityInfoW(
            windows::core::PCWSTR(name.as_ptr()),
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION,
            None,
            None,
            Some(&mut dacl),
            None,
            &mut sd,
        )
    };
    if rc != ERROR_SUCCESS {
        anyhow::bail!(
            "reading the permissions of {} failed (Windows error {}); check that the folder \
             exists and that this account may read its permissions",
            dir.display(),
            rc.0
        );
    }
    let _sd = Descriptor(sd);
    if dacl.is_null() {
        return Ok(FolderWriters::Broad(vec!["S-1-1-0".to_string()]));
    }
    // SAFETY: `dacl` is non-null and points to the ACL header inside the descriptor `_sd` keeps
    // alive until the end of this function.
    let count = unsafe { (*dacl).AceCount };
    let mut broad = Vec::new();
    for i in 0..u32::from(count) {
        let mut ace: *mut core::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `dacl` is a valid ACL (above) and `i` is below its entry count; `ace` is a
        // live, writable out pointer, set to an entry inside the ACL.
        if unsafe { GetAce(dacl, i, &mut ace) }.is_err() || ace.is_null() {
            continue;
        }
        // SAFETY: every entry starts with an ACE_HEADER; `ace` points to one inside the ACL.
        let header = unsafe { *ace.cast::<ACE_HEADER>() };
        if header.AceType != ACCESS_ALLOWED_ACE_TYPE {
            continue;
        }
        // SAFETY: an entry of type ACCESS_ALLOWED_ACE_TYPE has the ACCESS_ALLOWED_ACE layout:
        // the header, the mask, then the SID starting at `SidStart`, all inside the ACL.
        let (mask, sid) = unsafe {
            let a = ace.cast::<ACCESS_ALLOWED_ACE>();
            (
                (*a).Mask,
                PSID(std::ptr::addr_of_mut!((*a).SidStart).cast()),
            )
        };
        if let Some(text) = sid_text(sid)
            && keep(header.AceType, mask, &text)
            && !broad.contains(&text)
        {
            broad.push(text);
        }
    }
    Ok(FolderWriters::Broad(broad))
}

#[cfg(test)]
mod tests {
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

    /// Any access counts for the "others" rule, read included, and LocalService is one of them;
    /// the folder's own accounts never are.
    #[test]
    fn others_are_the_broad_groups_and_localservice_with_any_access() {
        const READ_EXECUTE: u32 = 0x0012_00a9;
        for sid in BROAD_SIDS.iter().chain([&LOCAL_SERVICE_SID]) {
            assert!(ace_grants_others(0, READ_EXECUTE, sid), "{sid}");
            assert!(ace_grants_others(0, 0x0002_0000, sid), "READ_CONTROL {sid}");
            assert!(!ace_grants_others(0, 0, sid), "{sid}");
            assert!(!ace_grants_others(1, READ_EXECUTE, sid), "deny {sid}");
        }
        for sid in ["S-1-5-21-1-2-3-1001", "S-1-5-18", "S-1-5-32-544", "S-1-3-4"] {
            assert!(!ace_grants_others(0, 0x001f_01ff, sid), "{sid}");
        }
    }

    /// A real DACL: an owner-only folder has no others; a read entry for Users, then one for
    /// LocalService, are listed.
    #[cfg(windows)]
    #[test]
    fn folder_others_reads_the_real_dacl() {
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
        if folder_others(&dir).unwrap() == FolderWriters::NoAcls {
            std::fs::remove_dir_all(&dir).ok();
            return;
        }
        assert_eq!(folder_others(&dir).unwrap(), FolderWriters::Broad(vec![]));
        icacls(&["/grant", "*S-1-5-32-545:(R)", "/Q"]);
        assert_eq!(
            folder_others(&dir).unwrap(),
            FolderWriters::Broad(vec!["S-1-5-32-545".to_string()])
        );
        assert_eq!(folder_writers(&dir).unwrap(), FolderWriters::Broad(vec![]));
        icacls(&["/grant", "*S-1-5-19:(OI)(CI)(IO)(RX)", "/Q"]);
        let FolderWriters::Broad(others) = folder_others(&dir).unwrap() else {
            panic!("acls")
        };
        assert!(others.contains(&"S-1-5-19".to_string()), "{others:?}");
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
}
