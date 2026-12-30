//! `<data root>/auth/`: the folder of the service's secrets, readable by the service's account and
//! administrators only: the HTTPS certificate and its key (`auth/tls/`, see [`crate::tls`]), the
//! web UI's accounts and the setup code ([`crate::accounts`]) and the admin token
//! ([`crate::admin_token`]). Every read-modify-write in it holds `auth/.lock`
//! ([`crate::accounts::lock`]).
//!
//! - **Unix:** the folder and its subfolders are 0700, files 0600 from their first byte
//!   ([`crate::fsx::Options::private`]). Run as root (a `sudo` CLI command), what is
//!   made is handed to the owner of the folder above it, so the service account can still read
//!   and replace it.
//! - **Windows:** the data root's DACL may let every local user read (the installers give Users
//!   read on the root and the files directly in it: the tray reads the config there; a data
//!   root made by hand may give more), so `auth` gets a protected DACL of its own when this
//!   creates it: Administrators and SYSTEM full control, the account creating it full control,
//!   the installed service's account modify, nothing inherited, no Users. The installers create
//!   the folder with the same DACL first (`scripts/data_folder.ps1`, run by the MSI and
//!   dot-sourced by `scripts/install_service.ps1`). A folder that exists is protected again
//!   only when its DACL is not protected ([`crate::backend::acl::dacl_protected`], checked once
//!   per folder and process):
//!   a start that crashed or failed between creating it and restricting it left it with the data
//!   root's permissions, so the next start repairs it and warns that the secrets written while
//!   it was open (the HTTPS key, the admin token) should be replaced. A protected folder (the
//!   installer's) is left as it is: the service (its own SID, modify; OWNER RIGHTS leaves an
//!   owner only READ_CONTROL, see [`acl`]) could not rewrite its DACL, and neither can it give
//!   one it creates itself its own DACL (that folder keeps the data root's entries, the same
//!   accounts: [`private_already`] sees that and logs it at debug only, audit S1c N2). Its
//!   subfolders and files inherit it.
//! - **Writes** ([`write_file`]) go through a temporary file made inside the folder, never in the
//!   data root (which Users can read on Windows), then a rename over the old file, retried for a
//!   short while when Windows reports a sharing violation (an antivirus or indexer holding it).
//!   The Hugging Face token's folder (`tools/hf`, [`crate::resources::hf_token`]) is written
//!   the same way, and its Windows DACL comes from the same `acl` helpers.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

#[cfg(any(windows, test))]
pub(crate) mod acl;
pub(crate) mod nofollow;

/// Folder name under the data root.
pub const DIR_NAME: &str = "auth";

/// `<data_root>/auth`.
pub fn path(data_root: &Path) -> PathBuf {
    data_root.join(DIR_NAME)
}

/// A private folder, ready to write in: its path (it derefs to one). Keep it until the last write:
/// in an elevated Windows command it holds the folder, so that it cannot be swapped for a link
/// meanwhile ([`crate::backend::acl::hold_folders`]).
#[derive(Debug)]
pub struct PrivateDir {
    path: PathBuf,
    _held: crate::backend::acl::Held,
}

impl std::ops::Deref for PrivateDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.path
    }
}

impl AsRef<Path> for PrivateDir {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

/// [`crate::backend::acl::hold_folders`] in an elevated command. The service needs none: it runs
/// as the account that could swap them.
pub(crate) fn hold(folders: &[&Path]) -> Result<crate::backend::acl::Held> {
    if crate::backend::load_guard::checks_folders() {
        crate::backend::acl::hold_folders(folders)
    } else {
        Ok(crate::backend::acl::Held::default())
    }
}

/// Make sure `<data_root>/auth` exists and is private (see the module docs). A Windows
/// DACL that could not be set is logged as a warning and the folder is used anyway (the files
/// then keep the data root's permissions); everything else that fails is an error.
pub fn ensure(data_root: &Path) -> Result<PrivateDir> {
    let (dir, warning) = ensure_with(data_root, &protect_new_folder, &first_check_protected)?;
    if let Some(w) = warning {
        tracing::warn!("{w}");
    }
    Ok(dir)
}

/// Folders whose DACL [`first_check_protected`] already looked at in this process.
static CHECKED: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());

/// [`private_already`] the first time this process asks about `dir`; later calls answer
/// `Ok(true)`. `ensure` runs on every write of a secret, so a folder that cannot be protected (an
/// account without the right) is tried, and warned about, once per process.
fn first_check_protected(dir: &Path) -> Result<bool> {
    {
        let mut checked = CHECKED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if checked.iter().any(|d| d == dir) {
            return Ok(true);
        }
        checked.push(dir.to_path_buf());
    }
    private_already(dir)
}

/// Whether `dir` is private already: its DACL is protected
/// ([`crate::backend::acl::dacl_protected`]), or it inherits one that lets only trusted accounts
/// in ([`crate::backend::acl::only_trusted`], an allowlist: Administrators, SYSTEM, the service's
/// SID, this account unless it is LocalService or NetworkService, OWNER RIGHTS, inherit-only
/// CREATOR OWNER; the owner too unless OWNER RIGHTS limits it). The second is a folder the
/// service made under an installer's data root (audit S1c N2): the root's entries reach it
/// (Administrators, SYSTEM, the service's SID, OWNER RIGHTS; the root's Users read entry is for
/// the files directly in it only), and the service, which has no WRITE_DAC there, could never give
/// it its own DACL, so there is nothing to repair or warn about. Any other account in an
/// inherited entry (another user, Domain Users, ALL APPLICATION PACKAGES, another service's SID)
/// makes it not private, so it is repaired as before (audit S1c review S1). Always `Ok(true)` off
/// Windows.
fn private_already(dir: &Path) -> Result<bool> {
    if crate::backend::acl::dacl_protected(dir)? {
        return Ok(true);
    }
    #[cfg(windows)]
    {
        use crate::backend::acl::{current_user_sid, only_trusted, read_dacl};
        // Not protected: private only when the allowlist can be checked and passes. A DACL or
        // token that cannot be read is "not private", so the folder is repaired (and the repair
        // warned about when it fails), never left alone on an error.
        match read_dacl(dir).and_then(|d| Ok((d, current_user_sid()?))) {
            Ok((dacl, me)) => Ok(only_trusted(
                &dacl,
                &me,
                acl::SERVICE_SID.trim_start_matches('*'),
            )),
            Err(e) => {
                tracing::debug!(
                    "treating {} as not private: its inherited permissions could not be \
                     checked: {e:#}",
                    dir.display()
                );
                Ok(false)
            }
        }
    }
    #[cfg(not(windows))]
    {
        Ok(true)
    }
}

/// [`ensure`] with `protect` as the Windows protection of a folder (`Err`: why not) and
/// `protected` telling whether a folder is private already ([`private_already`]), returning the
/// warning instead of logging it. A folder made now is protected; an existing one only when
/// `protected` says `Ok(false)` (an `Err` leaves it alone: nothing proves it needs it). A folder
/// made now that could not be protected but is private already (it inherits an installer's data
/// root's DACL) is logged at debug only, not warned about (audit S1c N2).
fn ensure_with(
    data_root: &Path,
    protect: &dyn Fn(&Path) -> Result<(), String>,
    protected: &dyn Fn(&Path) -> Result<bool>,
) -> Result<(PrivateDir, Option<String>)> {
    std::fs::create_dir_all(data_root).with_context(|| {
        format!(
            "creating the data folder {}; check that this account may write there",
            data_root.display()
        )
    })?;
    let dir = path(data_root);
    let created = make_dir(&dir)?;
    // Before any permission is read.
    let held = hold(&[&dir])?;
    let repair = !created
        && match protected(&dir) {
            Ok(p) => !p,
            Err(e) => {
                tracing::debug!("not checking the permissions of {}: {e:#}", dir.display());
                false
            }
        };
    let warning = if created || repair {
        match protect(&dir) {
            Err(why) if created && matches!(protected(&dir), Ok(true)) => {
                tracing::debug!(
                    "{} keeps the data folder's permissions, which are private already ({why})",
                    dir.display()
                );
                None
            }
            Err(why) => Some(acl_warning(&dir, &why)),
            Ok(()) if repair => Some(repaired_warning(&dir)),
            Ok(()) => None,
        }
    } else {
        None
    };
    #[cfg(unix)]
    close_unix(&dir, data_root)?;
    let dir = PrivateDir {
        path: dir,
        _held: held,
    };
    Ok((dir, warning))
}

/// Make sure `<auth>/<name>` exists, private like `auth` (0700 on Unix; on Windows it inherits
/// the folder's DACL).
pub fn ensure_child(auth: &Path, name: &str) -> Result<PrivateDir> {
    let dir = auth.join(name);
    make_dir(&dir)?;
    let held = hold(&[auth, &dir])?;
    #[cfg(unix)]
    close_unix(&dir, auth)?;
    Ok(PrivateDir {
        path: dir,
        _held: held,
    })
}

/// Create `dir` (its parent exists): true when made now. Something that is not a folder in its
/// place is an error, and so is a link ([`refuse_link`]).
fn make_dir(dir: &Path) -> Result<bool> {
    match std::fs::create_dir(dir) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && dir.is_dir() => {
            refuse_link(dir)?;
            Ok(false)
        }
        Err(e) => Err(anyhow::anyhow!(
            "creating {}: {e}; check that this account may write in {} and that no file has \
             that name",
            dir.display(),
            dir.parent().unwrap_or(dir).display()
        )),
    }
}

/// An error when `dir` is a link rather than a folder of its own, read from the entry itself
/// ([`std::fs::symlink_metadata`], never followed): a symlink, or on Windows any reparse point
/// ([`is_link`]). Someone who could create `auth` before the service (an older install let every
/// local account write in the data folder) could point it at a folder of theirs and receive every
/// secret written there; this refuses such a link.
pub(crate) fn refuse_link(dir: &Path) -> Result<()> {
    let meta =
        std::fs::symlink_metadata(dir).with_context(|| format!("reading {}", dir.display()))?;
    #[cfg(windows)]
    let attributes = std::os::windows::fs::MetadataExt::file_attributes(&meta);
    #[cfg(not(windows))]
    let attributes = 0;
    if is_link(meta.file_type().is_symlink(), attributes) {
        anyhow::bail!(
            "{} is a link (a symlink, junction, mount point or other reparse point, such as a \
             OneDrive / cloud-files folder), not a plain folder of its own, so the service's \
             secrets are not written there; move it away (a link's target is left as it is; keep \
             the data folder out of a synced folder) and start the service again",
            dir.display()
        );
    }
    Ok(())
}

/// `FILE_ATTRIBUTE_REPARSE_POINT`.
const REPARSE_POINT: u32 = 0x400;

/// Whether an entry is no folder of its own: a symlink (std's `is_symlink`: on Windows only the
/// name-surrogate reparse points, symbolic links, junctions and mount points), or on Windows,
/// from its `FILE_ATTRIBUTE_*` bits (0 elsewhere), any reparse point at all. A reparse point std
/// does not call a symlink (a cloud-files / OneDrive placeholder, a filter driver's tag) hands
/// the folder's contents to the program behind that tag, so it is refused too (audit S1c L7):
/// nothing here expects one.
fn is_link(is_symlink: bool, attributes: u32) -> bool {
    is_symlink || attributes & REPARSE_POINT != 0
}

/// The warning of a Windows folder that kept its parent's permissions.
fn acl_warning(dir: &Path, why: &str) -> String {
    format!(
        "could not restrict {} to the service's account and Administrators ({why}); the folder \
         keeps the data folder's permissions, so other accounts on this computer may be able to \
         read the secrets in it (the HTTPS key, the accounts' password hashes, the admin \
         token). Every start tries again while the folder is not restricted: run \
         `blue-onyx-prism admin-token --rotate --config <the service's config>` once as an \
         administrator (it restricts the folder, then replaces the token) and then \
         `blue-onyx-prism tls-regenerate --config <the service's config>`, or reinstall with \
         the MSI, which protects the folder. On a drive without NTFS permissions keep the data \
         folder on an NTFS drive instead",
        dir.display()
    )
}

/// The warning of an existing Windows folder that was protected now: its secrets were readable
/// until this start.
fn repaired_warning(dir: &Path) -> String {
    format!(
        "{} had kept the data folder's permissions (an earlier start stopped, or failed, before \
         restricting it) and is now restricted to the service's account and Administrators. \
         Until now other accounts on this computer could read the secrets in it: replace the \
         HTTPS key with `blue-onyx-prism tls-regenerate` and the admin token with \
         `blue-onyx-prism admin-token --rotate` (both with `--config <the service's config>`, \
         run as the service's account)",
        dir.display()
    )
}

/// Windows: protect the folder ([`acl::protect_private_folder`], the service gets modify;
/// `icacls /reset` then `/inheritance:r`, so it is safe to run again on a folder that has files).
/// Elsewhere: nothing to do here (Unix uses modes, see `close_unix`).
fn protect_new_folder(dir: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        acl::protect_private_folder(dir, acl::ServiceAccess::Modify)
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
        Ok(())
    }
}

/// Who besides the service's own accounts may write in a folder ([`open_to_others`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Openness {
    /// No broad group may write (Windows: no allow entry for Everyone, Users, Authenticated
    /// Users or INTERACTIVE with a write right; Unix: not writable by others).
    Closed,
    /// The volume keeps no permissions (FAT, exFAT): nothing to check or restrict.
    NoAcls,
    /// Who may write: the broad groups' names (Windows) or `others` (Unix mode o+w).
    OpenTo(Vec<String>),
}

/// The name of a broad group's SID ([`crate::backend::acl::BROAD_SIDS`]), for messages.
#[cfg(windows)]
fn broad_name(sid: &str) -> String {
    match sid {
        "S-1-1-0" => "Everyone".to_string(),
        "S-1-5-32-545" => "Users".to_string(),
        "S-1-5-11" => "Authenticated Users".to_string(),
        "S-1-5-4" => "INTERACTIVE".to_string(),
        other => other.to_string(),
    }
}

/// Whether accounts other than the service's and the administrators' may write in `dir` (S1, the
/// training folder a user picks): Windows reads the DACL entry by entry
/// ([`crate::backend::acl::folder_writers`], never the text of `icacls`); Unix reads the mode
/// (others may write, `o+w`). An error when the permissions cannot be read.
pub fn open_to_others(dir: &Path) -> Result<Openness> {
    #[cfg(windows)]
    {
        use crate::backend::acl::{FolderWriters, folder_writers};
        Ok(match folder_writers(dir)? {
            FolderWriters::NoAcls => Openness::NoAcls,
            FolderWriters::Broad(v) if v.is_empty() => Openness::Closed,
            FolderWriters::Broad(v) => Openness::OpenTo(v.iter().map(|s| broad_name(s)).collect()),
        })
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(dir)
            .with_context(|| format!("reading {}", dir.display()))?
            .permissions()
            .mode();
        Ok(if mode & 0o002 != 0 {
            Openness::OpenTo(vec!["others (o+w)".to_string()])
        } else {
            Openness::Closed
        })
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = dir;
        Ok(Openness::Closed)
    }
}

/// Create `dir` (and its missing parents) as a folder of the service's (S1, the training folder):
/// when it is made now, Windows gives it a protected DACL ([`acl::protect_private_folder`]:
/// Administrators and SYSTEM full control, this account full control, the installed service's
/// account modify, nothing inherited, no Users) unless its volume keeps no permissions; Unix makes
/// it 0750 (the service's data root mode). A folder that exists is left as it is. A permission
/// that cannot be set is logged as a warning and the folder used anyway, at debug only when the
/// folder inherits private permissions ([`private_already`]: the service making it under an
/// installer's data root, audit S1c N2).
pub fn make_service_folder(dir: &Path) -> Result<()> {
    if dir.is_dir() {
        return Ok(());
    }
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    #[cfg(windows)]
    {
        let keeps = !matches!(open_to_others(dir), Ok(Openness::NoAcls));
        if keeps && let Err(why) = acl::protect_private_folder(dir, acl::ServiceAccess::Modify) {
            if matches!(private_already(dir), Ok(true)) {
                tracing::debug!(
                    "{} keeps the permissions of the folder above it, which are private already \
                     ({why})",
                    dir.display()
                );
                return Ok(());
            }
            tracing::warn!(
                "{} was created but keeps the permissions of the folder above it ({why}); other \
                 accounts on this computer may be able to read or change it",
                dir.display()
            );
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(e) = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o750)) {
            tracing::warn!("restricting {} to mode 0750: {e}", dir.display());
        }
    }
    Ok(())
}

/// Unix: `dir` is 0700, and owned like `parent` when this runs as root (a root-owned `auth` in
/// a data root of the service's account would lock the service out of its own secrets). Who we
/// are is read from what we made (no libc call): a folder made by root is root's; a folder that
/// existed and is root's in a data root that is not is given back too, which only root can do
/// (any other account gets EPERM, ignored: such a folder is not this account's to fix). Mode and
/// owner change through a handle on the folder itself, never through a link ([`nofollow`]).
#[cfg(unix)]
fn close_unix(dir: &Path, parent: &Path) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let folder = nofollow::open_dir(dir)
        .and_then(|f| nofollow::set_mode(&f, 0o700).map(|()| f))
        .with_context(|| {
            format!(
                "restricting {} to its owner (mode 0700); run this as the account that owns it \
                 (the service's)",
                dir.display()
            )
        })?;
    let up = std::fs::metadata(parent).with_context(|| format!("reading {}", parent.display()))?;
    nofollow::hand_over(&folder, (up.uid(), up.gid()))
        .with_context(|| format!("giving {} to uid {}", dir.display(), up.uid()))
}

/// Write `text` as `<dir>/<name>`, replacing what is there: a temporary file inside `dir`
/// (`.<name>.<uuid>.tmp`, 0600 on Unix from its first byte, handed to `dir`'s owner when run as
/// root; [`crate::fsx::write_atomic_with`] with [`crate::fsx::Options::private`]), then a rename,
/// tried again for up to a second while Windows reports the target in use. A failure leaves the
/// old file and no temporary one.
pub fn write_file(dir: &Path, name: &str, text: &str) -> Result<()> {
    let target = dir.join(name);
    #[cfg(unix)]
    let hand_over = |tmp: &Path| {
        give_to_folder_owner(tmp, dir).map_err(|e| std::io::Error::other(format!("{e:#}")))
    };
    let opts = crate::fsx::Options {
        private: true,
        #[cfg(unix)]
        before_rename: Some(&hand_over),
        ..crate::fsx::Options::default()
    };
    crate::fsx::write_atomic_with(&target, text.as_bytes(), &opts).map_err(|e| match e.step {
        crate::fsx::Step::Rename => anyhow::Error::new(e.source).context(format!(
            "replacing {}; check that this account may write there and that no other program \
             holds the file open",
            target.display()
        )),
        crate::fsx::Step::Create | crate::fsx::Step::CreateParent => {
            anyhow::Error::new(e.source).context(format!("creating {}", e.temp.display()))
        }
        crate::fsx::Step::Write => {
            anyhow::Error::new(e.source).context(format!("writing {}", e.temp.display()))
        }
        crate::fsx::Step::Prepare => anyhow::Error::new(e.source),
    })
}

/// Who should own what account `me` made, when its folder (or data root) is `owner`'s: the
/// owner, only when this runs as root and the owner is not root. Run as root (a `sudo` CLI
/// command), what is made is handed over, or the service could not read it (nor add its own
/// files beside it).
#[cfg(any(unix, test))]
pub(crate) fn chown_to(me: u32, owner: (u32, u32)) -> Option<(u32, u32)> {
    (me == 0 && owner.0 != 0).then_some(owner)
}

/// Run as root, `made` goes to the owner of `dir` (see `close_unix`).
#[cfg(unix)]
fn give_to_folder_owner(made: &Path, dir: &Path) -> Result<()> {
    let owner = nofollow::open_dir(dir)
        .and_then(|d| nofollow::owner(&d))
        .with_context(|| format!("reading {}", dir.display()))?;
    nofollow::open_read(made)
        .and_then(|f| nofollow::hand_over(&f, owner))
        .with_context(|| format!("giving {} to uid {}", made.display(), owner.0))
}

#[cfg(test)]
mod tests;
