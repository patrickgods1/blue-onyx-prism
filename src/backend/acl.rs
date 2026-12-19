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
//!
//! [`hold_folders`] keeps folders of secrets from being swapped for links while an elevated command
//! sets their permissions and writes in them.

use anyhow::Result;
use std::path::Path;

/// Folders held by [`hold_folders`] until this is dropped (off Windows: nothing).
#[derive(Debug, Default)]
pub struct Held {
    #[cfg(windows)]
    _placeholder: Option<std::fs::File>,
    #[cfg(windows)]
    _folders: Vec<std::fs::File>,
}

/// Hold `folders`, each one directly in the one before it, as plain folders of their own: while
/// the answer lives none of them can be renamed, deleted or turned into a junction, so what is done
/// to them by path reaches them and nothing else. An error when one is a link. Windows only; a
/// no-op elsewhere.
///
/// The service's account may write in these folders, and an *empty* folder it may write in can be
/// made a junction in place. So, in this order:
/// 1. each folder is opened as itself (never through a link), for listing (Windows ignores the
///    share mode of a handle that only reads attributes) and without sharing deletion;
/// 2. a placeholder file is made in the innermost one and held the same way (a folder with
///    something in it cannot become a junction); it goes when its handle closes, a crash included;
/// 3. only then is it checked on the handles that each one lies in the one before it, the
///    placeholder in the last (a link that was there for a moment had sent it elsewhere), and that
///    none is a link.
///
/// The folder above the first one is the caller's: the data root may be a junction an administrator
/// made.
pub fn hold_folders(folders: &[&Path]) -> Result<Held> {
    #[cfg(windows)]
    {
        windows_hold(folders)
    }
    #[cfg(not(windows))]
    {
        let _ = folders;
        Ok(Held::default())
    }
}

#[cfg(windows)]
fn windows_hold(folders: &[&Path]) -> Result<Held> {
    use anyhow::Context as _;
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use windows::Win32::Storage::FileSystem::{
        DELETE, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS,
        FILE_FLAG_DELETE_ON_CLOSE, FILE_FLAG_OPEN_REPARSE_POINT, FILE_GENERIC_READ,
        FILE_GENERIC_WRITE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };
    let mut held = Vec::with_capacity(folders.len());
    for dir in folders {
        let handle = std::fs::OpenOptions::new()
            .access_mode(FILE_GENERIC_READ.0)
            .share_mode(FILE_SHARE_READ.0 | FILE_SHARE_WRITE.0)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS.0 | FILE_FLAG_OPEN_REPARSE_POINT.0)
            .open(dir)
            .with_context(|| format!("holding {} while it is changed", dir.display()))?;
        held.push(handle);
    }
    let Some(innermost) = folders.last() else {
        return Ok(Held::default());
    };
    let name = innermost.join(format!(".hold-{}.tmp", uuid::Uuid::new_v4().simple()));
    let placeholder = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .access_mode(FILE_GENERIC_WRITE.0 | DELETE.0)
        .share_mode(FILE_SHARE_READ.0)
        .custom_flags(FILE_FLAG_DELETE_ON_CLOSE.0)
        .open(&name)
        .with_context(|| format!("making {} to hold its folder", name.display()))?;
    let mut above: Option<std::path::PathBuf> = None;
    for (dir, handle) in folders.iter().zip(&held) {
        let real = final_path(handle)?;
        let link = handle
            .metadata()
            .with_context(|| format!("reading {}", dir.display()))?
            .file_attributes()
            & FILE_ATTRIBUTE_REPARSE_POINT.0
            != 0;
        if link || above.as_deref().is_some_and(|a| real.parent() != Some(a)) {
            return Err(is_a_link(dir));
        }
        above = Some(real);
    }
    if final_path(&placeholder)?.parent() != above.as_deref() {
        return Err(is_a_link(innermost));
    }
    // Once more, now that the placeholder is known to be in the innermost folder: from here on none
    // can change.
    for (dir, handle) in folders.iter().zip(&held) {
        let attributes = handle
            .metadata()
            .with_context(|| format!("reading {}", dir.display()))?
            .file_attributes();
        if attributes & FILE_ATTRIBUTE_REPARSE_POINT.0 != 0 {
            return Err(is_a_link(dir));
        }
    }
    Ok(Held {
        _placeholder: Some(placeholder),
        _folders: held,
    })
}

#[cfg(windows)]
fn is_a_link(dir: &Path) -> anyhow::Error {
    anyhow::anyhow!(
        "{} is a link (a symlink, junction or other reparse point), or was swapped for one just \
         now, so no secret is written there and no permission changed; remove the link and run the \
         command again",
        dir.display()
    )
}

/// Where the open file or folder really is (`\Device\HarddiskVolume3\...`, which every volume has),
/// for comparing two open handles.
#[cfg(windows)]
fn final_path(file: &std::fs::File) -> Result<std::path::PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Storage::FileSystem::{GetFinalPathNameByHandleW, VOLUME_NAME_NT};
    // The longest path Windows has.
    let mut buf = vec![0u16; 32_768];
    // SAFETY: the handle is open for as long as `file` is borrowed; `buf` is writable and the binding
    // passes its length along.
    let len = unsafe {
        GetFinalPathNameByHandleW(HANDLE(file.as_raw_handle()), &mut buf, VOLUME_NAME_NT)
    } as usize;
    match buf.get(..len) {
        Some(path) if len > 0 => Ok(std::ffi::OsString::from_wide(path).into()),
        _ => Err(anyhow::Error::new(std::io::Error::last_os_error())
            .context("asking where an open folder is")),
    }
}

/// Turn the empty folder `dir` into a junction to `target` in place, as any account that may write
/// in it can (`packaging/windows/junction-racer.ps1` does the same): what the tests of
/// [`hold_folders`] try.
#[cfg(all(test, windows))]
pub(crate) fn junction_in_place(dir: &Path, target: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn DeviceIoControl(
            device: *mut core::ffi::c_void,
            code: u32,
            input: *const core::ffi::c_void,
            input_len: u32,
            output: *mut core::ffi::c_void,
            output_len: u32,
            returned: *mut u32,
            overlapped: *mut core::ffi::c_void,
        ) -> i32;
    }
    const FSCTL_SET_REPARSE_POINT: u32 = 0x0009_00A4;
    const MOUNT_POINT: u32 = 0xA000_0003;
    const FILE_WRITE_ATTRIBUTES: u32 = 0x100;
    const SHARE_ALL: u32 = 0x7;
    const AS_ITSELF: u32 = 0x0200_0000 | 0x0020_0000;
    let bytes = |text: &std::ffi::OsStr| -> Vec<u8> {
        text.encode_wide().flat_map(u16::to_le_bytes).collect()
    };
    let mut nt = std::ffi::OsString::from(r"\??\");
    nt.push(target);
    let (real, shown) = (bytes(&nt), bytes(target.as_os_str()));
    let short = |n: usize| u16::try_from(n).unwrap().to_le_bytes();
    let mut b = Vec::new();
    b.extend(MOUNT_POINT.to_le_bytes());
    b.extend(short(8 + real.len() + 2 + shown.len() + 2));
    b.extend(short(0));
    b.extend(short(0));
    b.extend(short(real.len()));
    b.extend(short(real.len() + 2));
    b.extend(short(shown.len()));
    b.extend(&real);
    b.extend([0, 0]);
    b.extend(&shown);
    b.extend([0, 0]);
    let handle = std::fs::OpenOptions::new()
        .access_mode(FILE_WRITE_ATTRIBUTES)
        .share_mode(SHARE_ALL)
        .custom_flags(AS_ITSELF)
        .open(dir)?;
    let mut returned = 0u32;
    // SAFETY: `handle` is open; `b` is a complete REPARSE_DATA_BUFFER of the length given, alive for
    // the call; there is no output buffer, and `returned` is a live out value.
    let ok = unsafe {
        DeviceIoControl(
            handle.as_raw_handle(),
            FSCTL_SET_REPARSE_POINT,
            b.as_ptr().cast(),
            u32::try_from(b.len()).unwrap(),
            std::ptr::null_mut(),
            0,
            &mut returned,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// What the service's account could try on a folder of secrets: a rename, a delete and a junction in
/// place, each of which must fail.
#[cfg(all(test, windows))]
pub(crate) fn assert_held(dir: &Path, target: &Path) {
    let aside = dir.with_file_name("moved-aside");
    assert!(
        std::fs::rename(dir, &aside).is_err(),
        "{} was renamed",
        dir.display()
    );
    assert!(
        std::fs::remove_dir(dir).is_err(),
        "{} was deleted",
        dir.display()
    );
    assert!(
        junction_in_place(dir, target).is_err(),
        "{} became a junction",
        dir.display()
    );
}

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
/// (`FILE_WRITE_DATA`) or subfolders (`FILE_APPEND_DATA`), write its attributes or extended
/// attributes, delete children or the folder, change its permissions or owner, and the generic
/// write / all rights.
pub const WRITE_BITS: u32 = 0x0000_0002 // FILE_WRITE_DATA / FILE_ADD_FILE
    | 0x0000_0004 // FILE_APPEND_DATA / FILE_ADD_SUBDIRECTORY
    | 0x0000_0010 // FILE_WRITE_EA
    | 0x0000_0100 // FILE_WRITE_ATTRIBUTES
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
    let trusted = |sid: &str| !sid.is_empty() && (sid == service || this_account(sid, me));
    untrusted_access(dacl, &trusted, u32::MAX, false).is_none()
}

/// TrustedInstaller's service SID (`NT SERVICE\TrustedInstaller`, the owner of the Windows and
/// Program Files folders): the same on every Windows.
pub const TRUSTED_INSTALLER_SID: &str =
    "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464";

/// Rights on a folder *above* a runtime or tools folder that let an account swap that folder
/// for another: delete or rename what is in it (`FILE_DELETE_CHILD`), delete or rename the
/// folder itself (`DELETE`), change its permissions or owner, and all rights. Adding files or
/// subfolders is not among them (an existing folder cannot be replaced that way), so the
/// installer's data root (the service's SID may add, never delete) passes.
pub const REPLACE_BITS: u32 = 0x0000_0040 // FILE_DELETE_CHILD
    | 0x0001_0000 // DELETE
    | 0x0004_0000 // WRITE_DAC
    | 0x0008_0000 // WRITE_OWNER
    | 0x1000_0000; // GENERIC_ALL

/// [`REPLACE_BITS`] for a drive root above the checked path (`C:\`): the same without `DELETE`.
/// Windows never deletes or renames a volume's root folder, so a right to delete it swaps
/// nothing; some machines give Authenticated Users Modify (which holds `DELETE`) on `C:\`
/// itself. Delete-child, permissions, owner and all rights still count.
pub const ROOT_REPLACE_BITS: u32 = REPLACE_BITS & !0x0001_0000;

/// Administrators, SYSTEM, or `me` unless `me` is LocalService or NetworkService (every service
/// running as one holds that SID, so it never stands for this account alone).
fn this_account(sid: &str, me: &str) -> bool {
    !sid.is_empty()
        && (sid == ADMINISTRATORS_SID
            || sid == SYSTEM_SID
            || (sid == me && !SHARED_ACCOUNTS.contains(&me)))
}

/// Whether only administrators can change what `dacl` guards (S1d, an elevated command's
/// runtime or tools folder): every allow entry with a right of `mask` names Administrators,
/// SYSTEM, TrustedInstaller, `me` (unless LocalService or NetworkService), OWNER RIGHTS or
/// inherit-only CREATOR OWNER, and so does the owner unless OWNER RIGHTS limits it. `mask` is
/// [`WRITE_BITS`] for the folder and everything in it, [`REPLACE_BITS`] for the folders above
/// it (whose inherit-only entries are then skipped: they reach only what is created later).
/// None when so, else who else may change it (a SID, `owner <SID>`, or a description).
pub fn admin_only_writers(dacl: &Dacl, me: &str, mask: u32, above: bool) -> Option<String> {
    let trusted = |sid: &str| sid == TRUSTED_INSTALLER_SID || this_account(sid, me);
    untrusted_access(dacl, &trusted, mask, above)
}

/// The first account outside `trusted` that `dacl` gives a right of `mask` (an allow entry,
/// inherit-only ones too unless `skip_inherit_only`), or the owner when it is outside `trusted`
/// and no (not inherit-only) OWNER RIGHTS entry limits it to at most reading the permissions.
/// OWNER RIGHTS and inherit-only CREATOR OWNER are never offenders themselves; deny entries are
/// ignored (they only take away); an entry of another type, a NULL DACL or a volume without
/// permissions always answers. None: only `trusted` accounts hold such a right.
fn untrusted_access(
    dacl: &Dacl,
    trusted: &dyn Fn(&str) -> bool,
    mask: u32,
    skip_inherit_only: bool,
) -> Option<String> {
    let (owner, entries) = match dacl {
        Dacl::NoAcls => {
            return Some("any account (the volume keeps no permissions)".to_string());
        }
        Dacl::Null { .. } => return Some("Everyone (a NULL DACL)".to_string()),
        Dacl::Entries { owner, entries } => (owner, entries),
    };
    let mut owner_limited = false;
    let mut owner_widened = false;
    for e in entries {
        match e.ace_type {
            ACCESS_DENIED_ACE_TYPE => continue,
            ACCESS_ALLOWED_ACE_TYPE => {}
            other => return Some(format!("an entry of type {other}, which is not read here")),
        }
        if e.mask == 0 {
            continue;
        }
        let inherit_only = e.flags & INHERIT_ONLY_ACE != 0;
        if e.sid == OWNER_RIGHTS_SID {
            if !inherit_only {
                owner_limited = true;
            }
            if e.mask & mask & !READ_PERMISSIONS != 0 {
                owner_widened = true;
            }
            continue;
        }
        if e.mask & mask == 0 || (inherit_only && skip_inherit_only) {
            continue;
        }
        if e.sid == CREATOR_OWNER_SID && inherit_only {
            continue;
        }
        if !trusted(&e.sid) {
            return Some(if e.sid.is_empty() {
                "an entry without a readable account".to_string()
            } else {
                e.sid.clone()
            });
        }
    }
    if (owner_limited && !owner_widened) || trusted(owner) {
        None
    } else {
        Some(format!("owner {owner}"))
    }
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

/// [`read_dacl`] of a file or folder on a volume already known to keep permissions
/// ([`keeps_acls`]): a walk over a whole tree asks the volume once. Same answer elsewhere.
pub fn read_dacl_on_acl_volume(path: &Path) -> Result<Dacl> {
    #[cfg(windows)]
    {
        windows_read_entries(path)
    }
    #[cfg(not(windows))]
    {
        read_dacl(path)
    }
}

/// The owner and DACL of the link at `path` itself (a junction or symbolic link: who may re-point
/// it), not of what it names. Windows only; elsewhere [`read_dacl`] (a link's mode means nothing
/// there, its owner is read by the caller).
pub fn read_link_dacl(path: &Path) -> Result<Dacl> {
    #[cfg(windows)]
    {
        windows_read(path, true)
    }
    #[cfg(not(windows))]
    {
        read_dacl(path)
    }
}

/// Whether the volume holding `dir` keeps permissions (Windows: `FILE_PERSISTENT_ACLS`; FAT and
/// exFAT do not). Always true elsewhere.
pub fn keeps_acls(dir: &Path) -> Result<bool> {
    #[cfg(windows)]
    {
        volume_keeps_acls(dir)
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
        Ok(true)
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
    if !volume_keeps_acls(dir)? {
        return Ok(Dacl::NoAcls);
    }
    windows_read_entries(dir)
}

/// [`windows_read_dacl`] without the volume check (the caller made it once for a whole tree).
#[cfg(windows)]
fn windows_read_entries(dir: &Path) -> Result<Dacl> {
    windows_read(dir, false)
}

/// The owner and DACL of `dir`: with `link`, of the entry itself (a junction or symbolic link,
/// opened with `FILE_FLAG_OPEN_REPARSE_POINT`, whose own DACL says who may re-point it); else of
/// what the path names (`GetNamedSecurityInfoW` reads through a link).
#[cfg(windows)]
fn windows_read(dir: &Path, link: bool) -> Result<Dacl> {
    use anyhow::Context as _;
    use windows::Win32::Foundation::{CloseHandle, ERROR_SUCCESS};
    use windows::Win32::Security::Authorization::{
        GetNamedSecurityInfoW, GetSecurityInfo, SE_FILE_OBJECT,
    };
    use windows::Win32::Security::{
        ACCESS_ALLOWED_ACE, ACE_HEADER, ACL, DACL_SECURITY_INFORMATION, GetAce,
        OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID,
    };
    use windows::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_DELETE,
        FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, READ_CONTROL,
    };
    let name = wide(dir.as_os_str());
    let mut sd = PSECURITY_DESCRIPTOR::default();
    let mut owner = PSID::default();
    let mut dacl: *mut ACL = std::ptr::null_mut();
    let what = OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION;
    let rc = if link {
        // SAFETY: `name` is a NUL-terminated UTF-16 path that outlives the call; no security
        // attributes or template. The handle is closed below, exactly once.
        let handle = unsafe {
            CreateFileW(
                windows::core::PCWSTR(name.as_ptr()),
                READ_CONTROL.0,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                None,
                OPEN_EXISTING,
                FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS,
                None,
            )
        }
        .with_context(|| format!("opening the link {} to read its permissions", dir.display()))?;
        // SAFETY: `handle` is open with READ_CONTROL; `owner`, `dacl` and `sd` are live,
        // writable out pointers. On success `sd` owns a LocalAlloc'd descriptor (freed by
        // `Descriptor`'s drop), and `owner` and `dacl` point into it, not into the handle.
        let rc = unsafe {
            GetSecurityInfo(
                handle,
                SE_FILE_OBJECT,
                what,
                Some(&mut owner),
                None,
                Some(&mut dacl),
                None,
                Some(&mut sd),
            )
        };
        // SAFETY: `handle` was opened above and is closed exactly once.
        let _ = unsafe { CloseHandle(handle) };
        rc
    } else {
        // SAFETY: `name` is a NUL-terminated UTF-16 path that outlives the call; `owner`, `dacl`
        // and `sd` are live, writable out pointers. On success `sd` owns a LocalAlloc'd
        // descriptor (freed by `Descriptor`'s drop), and `owner` and `dacl` point into it
        // (`dacl` null: a NULL DACL).
        unsafe {
            GetNamedSecurityInfoW(
                windows::core::PCWSTR(name.as_ptr()),
                SE_FILE_OBJECT,
                what,
                Some(&mut owner),
                None,
                Some(&mut dacl),
                None,
                &mut sd,
            )
        }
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
}
