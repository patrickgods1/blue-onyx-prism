//! Who owns the way to a path: whether a process run as root may write there. The service's account
//! owns the data root of an installed service, so it can put a link or a hard link anywhere in it,
//! and root writing there would write where that account points.
//!
//! [`ownership`] walks the path from the top as the system resolves it: every folder, every link on
//! the way and its target must belong to root or to the user `sudo` ran for. Owners only: a
//! home folder its group may write passes, as does a sticky `/tmp`. What does not exist yet is
//! judged by the folders above it.
//!
//! The rule itself is [`super::unix_link_offender`] with root as "me", so it is tested without root
//! by naming the owner it accepts ([`ownership_for`]).

use std::path::{Path, PathBuf};

/// Links followed on the way to a path (as many as Linux follows).
#[cfg(unix)]
const MAX_LINKS: usize = 40;

/// What [`ownership`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ownership {
    /// Everything on the way belongs to root or the user `sudo` ran for.
    Ours,
    /// `path`, on the way, belongs to `uid`.
    Foreign { path: PathBuf, uid: u32 },
    /// Who owns `path` could not be read.
    Unreadable { path: PathBuf, error: String },
}

/// Who owns the way to `path`, for this process and the user `sudo` ran it for (`SUDO_UID`).
/// Always [`Ownership::Ours`] off Unix, where no caller decides by it.
pub fn ownership(path: &Path) -> Ownership {
    ownership_for(path, sudo_user())
}

/// The user `sudo` ran this process for, when it runs as root.
pub fn sudo_user() -> Option<u32> {
    let value = std::env::var("SUDO_UID").ok();
    super::sudo_uid(0, value.as_deref())
}

/// [`ownership`] with `sudo` as the user `sudo` ran this for.
pub fn ownership_for(path: &Path, sudo: Option<u32>) -> Ownership {
    #[cfg(unix)]
    {
        walk(path, &|uid| {
            super::unix_link_offender(uid, 0, sudo).is_none()
        })
    }
    #[cfg(not(unix))]
    {
        let _ = (path, sudo);
        Ownership::Ours
    }
}

#[cfg(unix)]
fn walk(path: &Path, ours: &dyn Fn(u32) -> bool) -> Ownership {
    use std::collections::VecDeque;
    use std::ffi::OsString;
    use std::os::unix::fs::MetadataExt;
    use std::path::Component;

    let unreadable = |path: &Path, error: String| Ownership::Unreadable {
        path: path.to_path_buf(),
        error,
    };
    let names = |p: &Path| -> VecDeque<OsString> {
        p.components()
            .filter(|c| matches!(c, Component::Normal(_) | Component::ParentDir))
            .map(|c| c.as_os_str().to_owned())
            .collect()
    };
    let abs = match std::path::absolute(path) {
        Ok(p) => p,
        Err(e) => return unreadable(path, e.to_string()),
    };
    let mut at = PathBuf::from("/");
    let mut todo = names(&abs);
    let mut links = 0;
    match std::fs::symlink_metadata(&at) {
        Ok(m) if ours(m.uid()) => {}
        Ok(m) => {
            return Ownership::Foreign {
                path: at,
                uid: m.uid(),
            };
        }
        Err(e) => return unreadable(&at, e.to_string()),
    }
    while let Some(name) = todo.pop_front() {
        if name == ".." {
            at.pop();
            continue;
        }
        let next = at.join(&name);
        let meta = match std::fs::symlink_metadata(&next) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Made later, in a folder that passed. A `..` behind it cannot be resolved yet.
                if todo.iter().any(|n| n == "..") {
                    return unreadable(&next, "it does not exist".to_string());
                }
                return Ownership::Ours;
            }
            Err(e) => return unreadable(&next, e.to_string()),
        };
        if !ours(meta.uid()) {
            return Ownership::Foreign {
                path: next,
                uid: meta.uid(),
            };
        }
        if !meta.is_symlink() {
            at = next;
            continue;
        }
        links += 1;
        if links > MAX_LINKS {
            return unreadable(&next, "too many links".to_string());
        }
        let target = match std::fs::read_link(&next) {
            Ok(t) => t,
            Err(e) => return unreadable(&next, e.to_string()),
        };
        if target.is_absolute() {
            at = PathBuf::from("/");
        }
        let mut rest = names(&target);
        rest.append(&mut todo);
        todo = rest;
    }
    Ownership::Ours
}

/// The name of account `uid`, None when there is no such account (or off Unix).
pub fn account_name_of(uid: u32) -> Option<String> {
    #[cfg(unix)]
    {
        // Larger than any entry seen; a longer one only costs the name in a message.
        let mut buf = vec![0; 16 * 1024];
        let mut found: *mut libc::passwd = std::ptr::null_mut();
        // SAFETY: an all-zero passwd is valid (null pointers and integers).
        let mut entry: libc::passwd = unsafe { std::mem::zeroed() };
        // SAFETY: `entry`, `buf` and `found` are live and writable for the call, and the length is
        // `buf`'s own.
        let rc =
            unsafe { libc::getpwuid_r(uid, &mut entry, buf.as_mut_ptr(), buf.len(), &mut found) };
        if rc != 0 || found.is_null() || entry.pw_name.is_null() {
            return None;
        }
        // SAFETY: on success `pw_name` is a NUL-terminated string inside `buf`, which is alive.
        let name = unsafe { std::ffi::CStr::from_ptr(entry.pw_name) };
        Some(name.to_string_lossy().into_owned())
    }
    #[cfg(not(unix))]
    {
        let _ = uid;
        None
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::test_dirs::TempDir;
    use std::os::unix::fs::{MetadataExt, symlink};

    /// Walk with only the folders above the temp folder accepted besides `extra`.
    fn foreign(path: &Path, sudo: Option<u32>) -> Option<PathBuf> {
        match ownership_for(path, sudo) {
            Ownership::Foreign { path, .. } => Some(path),
            Ownership::Ours => None,
            Ownership::Unreadable { path, error } => panic!("{}: {error}", path.display()),
        }
    }

    #[test]
    fn every_folder_and_link_on_the_way_is_asked() {
        let d = TempDir::new("owner");
        let me = std::fs::metadata(&*d).unwrap().uid();
        if me == 0 {
            return; // Everything here would be root's.
        }
        let data = d.join("data");
        std::fs::create_dir(&data).unwrap();
        // This account stands for the service's: the walk stops at the first thing of its own.
        assert!(foreign(&data, None).is_some());
        assert!(foreign(&data.join("not/made/yet"), None).is_some());
        // It stands for the user `sudo` ran for: everything passes, group-writable or not.
        std::fs::set_permissions(&data, std::os::unix::fs::PermissionsExt::from_mode(0o775))
            .unwrap();
        assert_eq!(foreign(&data, Some(me)), None);
        assert_eq!(foreign(&data.join("not/made/yet"), Some(me)), None);
        // Root's own folders.
        assert_eq!(foreign(Path::new("/usr/bin"), None), None);
        assert_eq!(foreign(Path::new("/no-such-folder-here/x"), None), None);

        // A link is asked itself, also when its target is root's.
        symlink("/usr", d.join("to-usr")).unwrap();
        let all: &dyn Fn(u32) -> bool = &|_| true;
        assert_eq!(walk(&d.join("to-usr/bin"), all), Ownership::Ours);
        assert!(foreign(&d.join("to-usr/bin"), None).is_some());
    }

    /// Each hop of a chain of links is asked where it lies, relative targets and `..` included.
    #[test]
    fn a_chain_of_links_is_followed_hop_by_hop() {
        let d = TempDir::new("owner-chain");
        let real = std::fs::canonicalize(&*d).unwrap();
        std::fs::create_dir_all(real.join("a/b")).unwrap();
        std::fs::create_dir(real.join("end")).unwrap();
        symlink("b/second", real.join("a/first")).unwrap();
        symlink("../../end", real.join("a/b/second")).unwrap();
        let asked = std::cell::RefCell::new(0);
        let count: &dyn Fn(u32) -> bool = &|_| {
            *asked.borrow_mut() += 1;
            true
        };
        assert_eq!(walk(&real.join("a/first"), count), Ownership::Ours);
        let above = real.components().count();
        // a, first, b, second, end.
        assert_eq!(*asked.borrow(), above + 5);
        // A loop ends.
        symlink("loop", real.join("loop")).unwrap();
        assert!(matches!(
            walk(&real.join("loop"), &|_| true),
            Ownership::Unreadable { .. }
        ));
    }

    #[test]
    fn accounts_have_names() {
        assert_eq!(account_name_of(0).as_deref(), Some("root"));
        assert_eq!(account_name_of(3_999_999_999), None);
    }
}
