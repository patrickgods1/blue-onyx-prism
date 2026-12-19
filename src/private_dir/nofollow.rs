//! Opening files and folders that another account may be able to plant links beside or in place of:
//! the service's account can write in the data root, and a command run as root (or a server started
//! as root) works there too.
//!
//! - The last part of the path is never followed when it is a link (`O_NOFOLLOW`); something else
//!   than a regular file (a pipe, a device) is refused, without waiting on it.
//! - Run as root, a file must have one name only (link count 1): a second name may be a hard link
//!   to a file that belongs to root. Any other account's files may have more names: a hard-link
//!   backup gives them one.
//! - Mode and owner are then changed through the open handle ([`set_mode`], [`hand_over`]), so they
//!   reach what was checked and nothing else.
//! - Nothing is emptied before the check: callers that start a file over use [`create_new`], or
//!   `set_len(0)` on the handle.
//!
//! Only the last part of a path is checked here. The folders above it are the caller's: root's
//! commands check who owns them ([`crate::backend::load_guard::ownership`]).
//!
//! On Windows these are plain opens: the folders of secrets are held there instead
//! ([`crate::backend::acl::hold_folders`]).

use std::fs::{File, OpenOptions};
use std::io::{Error, ErrorKind, Result};
use std::path::Path;

/// Whether this process runs as root.
fn as_root() -> bool {
    crate::backend::load_guard::elevation() == crate::backend::load_guard::Elevation::Root
}

/// Open `path` for reading and writing, made when missing, never emptied: a lock file, a download
/// to go on with.
pub(crate) fn open_or_create(path: &Path) -> Result<File> {
    let mut o = OpenOptions::new();
    o.read(true).write(true).create(true).truncate(false);
    open(path, &mut o, as_root())
}

/// Open the existing `path` for reading.
pub(crate) fn open_read(path: &Path) -> Result<File> {
    open(path, OpenOptions::new().read(true), as_root())
}

/// Make `path` anew for writing. What was there (a file of an earlier run, a link) is removed
/// first, itself and not what it names; something that takes its place meanwhile is an error.
pub(crate) fn create_new(path: &Path) -> Result<File> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    OpenOptions::new().write(true).create_new(true).open(path)
}

fn open(path: &Path, options: &mut OpenOptions, root: bool) -> Result<File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // O_NONBLOCK: opening a pipe returns at once; it changes nothing for a regular file.
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options.open(path).map_err(|e| link_error(path, e))?;
    check_file(path, &file, root)?;
    Ok(file)
}

/// `e`, or that `path` is a link when that is why it did not open (the code differs per system).
fn link_error(path: &Path, e: Error) -> Error {
    if cfg!(unix) && std::fs::symlink_metadata(path).is_ok_and(|m| m.is_symlink()) {
        refused(path, "is a link")
    } else {
        e
    }
}

fn refused(path: &Path, why: &str) -> Error {
    Error::other(format!(
        "{} {why}, so it is not used: another account may have put it there. Remove it and try \
         again",
        path.display()
    ))
}

/// `file`, opened at `path`, is a regular file, and for root one with a single name.
#[cfg(unix)]
fn check_file(path: &Path, file: &File, root: bool) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let m = file.metadata()?;
    if !m.is_file() {
        return Err(refused(path, "is not a regular file"));
    }
    if root && m.nlink() != 1 {
        return Err(refused(path, "has a second name (a hard link)"));
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_file(_path: &Path, _file: &File, _root: bool) -> Result<()> {
    Ok(())
}

/// Open the folder `path`, which must not be a link itself, to change its mode or owner.
#[cfg(unix)]
pub(crate) fn open_dir(path: &Path) -> Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY)
        .open(path)
        .map_err(|e| link_error(path, e))
}

/// Set the mode of the open file or folder.
#[cfg(unix)]
pub(crate) fn set_mode(file: &File, mode: u32) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    file.set_permissions(std::fs::Permissions::from_mode(mode))
}

/// Give the open file or folder to `owner` (uid, gid) when it is root's and `owner` is not
/// ([`super::chown_to`]).
#[cfg(unix)]
pub(crate) fn hand_over(file: &File, owner: (u32, u32)) -> Result<()> {
    use std::os::unix::fs::{MetadataExt, fchown};
    match super::chown_to(file.metadata()?.uid(), owner) {
        Some((uid, gid)) => fchown(file, Some(uid), Some(gid)),
        None => Ok(()),
    }
}

/// The owner (uid, gid) of the open file or folder.
#[cfg(unix)]
pub(crate) fn owner(file: &File) -> Result<(u32, u32)> {
    use std::os::unix::fs::MetadataExt;
    file.metadata().map(|m| (m.uid(), m.gid()))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::test_dirs::TempDir;
    use std::io::Write;

    fn rw(path: &Path, root: bool) -> Result<File> {
        let mut o = OpenOptions::new();
        o.read(true).write(true).create(true).truncate(false);
        open(path, &mut o, root)
    }

    #[test]
    fn links_and_special_files_are_refused_and_contents_kept() {
        let d = TempDir::new("nofollow");
        let target = d.join("target");
        std::fs::write(&target, b"keep").unwrap();
        let link = d.join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        for root in [false, true] {
            let e = rw(&link, root).unwrap_err().to_string();
            assert!(e.contains("is a link"), "{e}");
        }
        assert!(open_read(&link).is_err());
        // A dangling link makes nothing.
        std::os::unix::fs::symlink(d.join("none"), d.join("dangling")).unwrap();
        assert!(rw(&d.join("dangling"), false).is_err());
        assert!(!d.join("none").exists());
        // A folder, and a pipe (which must not block either).
        assert!(open_read(&d).is_err());
        let pipe = d.join("pipe");
        let made = std::process::Command::new("mkfifo").arg(&pipe).status();
        assert!(made.unwrap().success());
        let e = rw(&pipe, false).unwrap_err().to_string();
        assert!(e.contains("not a regular file"), "{e}");
        // An existing file opens with what it holds.
        assert_eq!(rw(&target, true).unwrap().metadata().unwrap().len(), 4);
    }

    /// Two names: refused for root, whose file the other name may be; fine for anyone else (a
    /// hard-link backup).
    #[test]
    fn a_second_name_is_refused_for_root_only() {
        let d = TempDir::new("nofollow-hard");
        let (a, b) = (d.join("a"), d.join("b"));
        std::fs::write(&a, b"keep").unwrap();
        std::fs::hard_link(&a, &b).unwrap();
        assert!(rw(&b, false).is_ok());
        let e = rw(&b, true).unwrap_err().to_string();
        assert!(e.contains("second name"), "{e}");
        std::fs::remove_file(&a).unwrap();
        assert!(rw(&b, true).is_ok());
    }

    #[test]
    fn a_new_file_replaces_links_never_what_they_name() {
        let d = TempDir::new("nofollow-new");
        let target = d.join("target");
        std::fs::write(&target, b"keep").unwrap();
        let (soft, hard) = (d.join("soft"), d.join("hard"));
        std::os::unix::fs::symlink(&target, &soft).unwrap();
        std::fs::hard_link(&target, &hard).unwrap();
        for p in [&soft, &hard] {
            create_new(p).unwrap().write_all(b"new").unwrap();
            assert_eq!(std::fs::read(p).unwrap(), b"new");
            assert_eq!(std::fs::read(&target).unwrap(), b"keep");
        }
    }

    #[test]
    fn a_folder_opens_only_as_itself() {
        let d = TempDir::new("nofollow-dir");
        let real = d.join("real");
        std::fs::create_dir(&real).unwrap();
        std::os::unix::fs::symlink(&real, d.join("link")).unwrap();
        let f = open_dir(&real).unwrap();
        set_mode(&f, 0o700).unwrap();
        // Not root: nothing to hand over, and no error.
        hand_over(&f, owner(&f).unwrap()).unwrap();
        let e = open_dir(&d.join("link")).unwrap_err().to_string();
        assert!(e.contains("is a link"), "{e}");
        std::fs::write(d.join("file"), b"x").unwrap();
        assert!(open_dir(&d.join("file")).is_err());
    }
}
