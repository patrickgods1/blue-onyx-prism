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
//! entry ([`ace_grants_write`]) is pure and tested on every OS. [`read_dacl`] reads a folder's
//! owner and every entry, and [`only_trusted`] (pure) decides from them whether a folder of
//! secrets that inherits its DACL from an installer-made data root is private already: an
//! allowlist of Administrators, SYSTEM, the service's SID, this account, OWNER RIGHTS and
//! inherit-only CREATOR OWNER ([`crate::private_dir`], audit S1c N2 and its review's S1).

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

/// One entry of a DACL as [`read_dacl`] reads it: type, flags, access mask and trustee SID as
/// `S-1-...` (empty for an entry type whose SID is not read here: object and callback entries).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaclEntry {
    pub ace_type: u8,
    pub flags: u8,
    pub mask: u32,
    pub sid: String,
}

/// A folder's owner and DACL ([`read_dacl`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dacl {
    /// The volume keeps no permissions (FAT, exFAT).
    NoAcls,
    /// A NULL DACL: every account has full control.
    Null { owner: String },
    /// The entries in order, inherited ones included.
    Entries {
        owner: String,
        entries: Vec<DaclEntry>,
    },
}

/// `ACCESS_DENIED_ACE_TYPE`.
const ACCESS_DENIED_ACE_TYPE: u8 = 1;
/// `INHERIT_ONLY_ACE`: the entry reaches only what is created inside, not the folder itself.
const INHERIT_ONLY_ACE: u8 = 0x08;
/// `READ_CONTROL | SYNCHRONIZE`: what an OWNER RIGHTS entry may give and still leave the owner
/// unable to change the DACL.
const READ_PERMISSIONS: u32 = 0x0002_0000 | 0x0010_0000;
/// Administrators, SYSTEM, OWNER RIGHTS, CREATOR OWNER.
const ADMINISTRATORS_SID: &str = "S-1-5-32-544";
const SYSTEM_SID: &str = "S-1-5-18";
const OWNER_RIGHTS_SID: &str = "S-1-3-4";
const CREATOR_OWNER_SID: &str = "S-1-3-0";
/// LocalService and NetworkService: every service running as one holds its SID, so it is never
/// "this account" for [`only_trusted`].
const SHARED_ACCOUNTS: &[&str] = &["S-1-5-19", "S-1-5-20"];

/// Whether `dacl` lets only trusted accounts in (audit S1c review S1): an allowlist, so an
/// inheriting folder of secrets is private only when every allow entry with any access names
/// Administrators, SYSTEM, `service` (the service's own SID), `me` (this process's account,
/// unless it is LocalService or NetworkService), OWNER RIGHTS, or CREATOR OWNER inherit-only;
/// and the owner is one of those accounts too, unless a (not inherit-only) OWNER RIGHTS entry
/// leaves it no more than reading the permissions. Deny entries are ignored (they only take
/// away); any other entry type, a NULL DACL or a volume without permissions is not private.
pub fn only_trusted(dacl: &Dacl, me: &str, service: &str) -> bool {
    let Dacl::Entries { owner, entries } = dacl else {
        return false;
    };
    let trusted = |sid: &str| {
        !sid.is_empty()
            && (sid == ADMINISTRATORS_SID
                || sid == SYSTEM_SID
                || sid == service
                || (sid == me && !SHARED_ACCOUNTS.contains(&me)))
    };
    let mut owner_limited = false;
    let mut owner_widened = false;
    for e in entries {
        match e.ace_type {
            ACCESS_DENIED_ACE_TYPE => continue,
            ACCESS_ALLOWED_ACE_TYPE => {}
            _ => return false,
        }
        if e.mask == 0 {
            continue;
        }
        let inherit_only = e.flags & INHERIT_ONLY_ACE != 0;
        if e.sid == OWNER_RIGHTS_SID {
            if !inherit_only {
                owner_limited = true;
            }
            if e.mask & !READ_PERMISSIONS != 0 {
                owner_widened = true;
            }
            continue;
        }
        if e.sid == CREATOR_OWNER_SID && inherit_only {
            continue;
        }
        if !trusted(&e.sid) {
            return false;
        }
    }
    (owner_limited && !owner_widened) || trusted(owner)
}

/// `dir`'s owner and DACL entry by entry ([`Dacl`]). Windows only (`GetNamedSecurityInfoW`, then
/// `GetAce`); elsewhere always an empty list owned by nobody.
pub fn read_dacl(dir: &Path) -> Result<Dacl> {
    #[cfg(windows)]
    {
        windows_read_dacl(dir)
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
        Ok(Dacl::Entries {
            owner: String::new(),
            entries: Vec::new(),
        })
    }
}

/// The SID (`S-1-...`) of this process's account (`GetTokenInformation(TokenUser)`). Windows
/// only; elsewhere empty.
pub fn current_user_sid() -> Result<String> {
    #[cfg(windows)]
    {
        windows_current_user_sid()
    }
    #[cfg(not(windows))]
    {
        Ok(String::new())
    }
}

#[cfg(windows)]
fn windows_current_user_sid() -> Result<String> {
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::Security::{GetTokenInformation, TOKEN_QUERY, TOKEN_USER, TokenUser};
    use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
    let mut token = HANDLE::default();
    // SAFETY: GetCurrentProcess returns a pseudo handle that needs no closing; `token` is a live,
    // writable out value, closed below once opened.
    unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) }
        .map_err(|e| anyhow::anyhow!("opening this process's token failed: {e}"))?;
    let read = || -> Result<String> {
        let mut len = 0u32;
        // SAFETY: a size query: no buffer, `len` is a live out value. It fails with
        // ERROR_INSUFFICIENT_BUFFER and sets `len`, which is all that is wanted here.
        let _ = unsafe { GetTokenInformation(token, TokenUser, None, 0, &mut len) };
        if len == 0 {
            anyhow::bail!("reading this process's account failed (no size)");
        }
        // u64 elements: TOKEN_USER holds pointers, so the buffer is 8-byte aligned.
        let mut buf = vec![0u64; (len as usize).div_ceil(8)];
        // SAFETY: `buf` is writable for at least `len` bytes and outlives the call.
        unsafe {
            GetTokenInformation(
                token,
                TokenUser,
                Some(buf.as_mut_ptr().cast()),
                len,
                &mut len,
            )
        }
        .map_err(|e| anyhow::anyhow!("reading this process's account failed: {e}"))?;
        // SAFETY: GetTokenInformation(TokenUser) filled `buf` with a TOKEN_USER whose SID points
        // inside `buf`, which stays alive while the SID is read.
        let sid = unsafe { (*buf.as_ptr().cast::<TOKEN_USER>()).User.Sid };
        sid_text(sid).ok_or_else(|| anyhow::anyhow!("this process's account has no SID text"))
    };
    let out = read();
    // SAFETY: `token` was opened above and is closed exactly once.
    let _ = unsafe { CloseHandle(token) };
    out
}

#[cfg(windows)]
fn windows_read_dacl(dir: &Path) -> Result<Dacl> {
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::Security::Authorization::{GetNamedSecurityInfoW, SE_FILE_OBJECT};
    use windows::Win32::Security::{
        ACCESS_ALLOWED_ACE, ACE_HEADER, ACL, DACL_SECURITY_INFORMATION, GetAce,
        OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID,
    };
    if !volume_keeps_acls(dir)? {
        return Ok(Dacl::NoAcls);
    }
    let name = wide(dir.as_os_str());
    let mut sd = PSECURITY_DESCRIPTOR::default();
    let mut owner = PSID::default();
    let mut dacl: *mut ACL = std::ptr::null_mut();
    // SAFETY: `name` is a NUL-terminated UTF-16 path that outlives the call; `owner`, `dacl` and
    // `sd` are live, writable out pointers. On success `sd` owns a LocalAlloc'd descriptor (freed
    // by `Descriptor`'s drop), and `owner` and `dacl` point into it (`dacl` null: a NULL DACL).
    let rc = unsafe {
        GetNamedSecurityInfoW(
            windows::core::PCWSTR(name.as_ptr()),
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            Some(&mut owner),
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
    let owner = if owner.is_invalid() {
        String::new()
    } else {
        sid_text(owner).unwrap_or_default()
    };
    if dacl.is_null() {
        return Ok(Dacl::Null { owner });
    }
    // SAFETY: `dacl` is non-null and points to the ACL header inside the descriptor `_sd` keeps
    // alive until the end of this function.
    let count = unsafe { (*dacl).AceCount };
    let mut entries = Vec::with_capacity(usize::from(count));
    for i in 0..u32::from(count) {
        let mut ace: *mut core::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `dacl` is a valid ACL (above) and `i` is below its entry count; `ace` is a
        // live, writable out pointer, set to an entry inside the ACL.
        if unsafe { GetAce(dacl, i, &mut ace) }.is_err() || ace.is_null() {
            anyhow::bail!(
                "reading entry {i} of the permissions of {} failed",
                dir.display()
            );
        }
        // SAFETY: every entry starts with an ACE_HEADER; `ace` points to one inside the ACL.
        let header = unsafe { *ace.cast::<ACE_HEADER>() };
        let (mask, sid) = if header.AceType == ACCESS_ALLOWED_ACE_TYPE
            || header.AceType == ACCESS_DENIED_ACE_TYPE
        {
            // SAFETY: allow and deny entries share the ACCESS_ALLOWED_ACE layout: the header,
            // the mask, then the SID starting at `SidStart`, all inside the ACL.
            let (mask, sid) = unsafe {
                let a = ace.cast::<ACCESS_ALLOWED_ACE>();
                (
                    (*a).Mask,
                    PSID(std::ptr::addr_of_mut!((*a).SidStart).cast()),
                )
            };
            (mask, sid_text(sid).unwrap_or_default())
        } else {
            // SAFETY: every entry type has the mask right after the header.
            let mask = unsafe { (*ace.cast::<ACCESS_ALLOWED_ACE>()).Mask };
            (mask, String::new())
        };
        entries.push(DaclEntry {
            ace_type: header.AceType,
            flags: header.AceFlags,
            mask,
            sid,
        });
    }
    Ok(Dacl::Entries { owner, entries })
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
}
