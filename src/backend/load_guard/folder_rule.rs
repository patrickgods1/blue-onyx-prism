//! The folder rule of the load guard ([`super`]): who may change a path a command would load from
//! or run in ([`verdict`]). It reads the owners and permissions of the path, of what is in it and
//! of every folder above it, and follows links; what a run does with the answer is
//! [`super::decide`]'s.
//!
//! **Folder rule** ([`verdict`]), at one of three [`Depth`]s: [`Depth::Tree`] (a folder of code
//! of ours: the runtime folders, `tools`) is the folder, everything in it (links followed to
//! their targets) and every folder above it; [`Depth::Files`] (a system CUDA folder) the folder,
//! the entries directly in it and the folders above; [`Depth::Shallow`] (data or one file: the
//! training folder, a tool's working folder, a CUDA library) the entry itself and every folder
//! above it. A missing path is judged by the nearest folder
//! that exists above it: would what is made there be private ([`Verdict::Absent`] when so).
//! - Windows: every allow entry that may write the entry (or, in a tree, anything in it) names
//!   Administrators, SYSTEM, TrustedInstaller or this account, and so does each owner (unless
//!   OWNER RIGHTS limits it); above it, nobody else may delete, rename or re-permission
//!   ([`acl::admin_only_writers`]). A volume without permissions (FAT, exFAT) fails.
//! - Unix: the entry (and everything in a tree) is owned by root or this user and writable by
//!   neither group nor others; every folder above it is owned by root, this user or the user
//!   `sudo` ran for (`SUDO_UID`), and not writable by group or others unless sticky (`/tmp`).

use std::path::{Path, PathBuf};

use super::super::acl;
#[cfg(unix)]
use super::euid;
use super::{Depth, Verdict};

/// Links followed from a tree to targets outside it (or from a dangling link to where it
/// points), at most this deep.
const MAX_LINK_DEPTH: usize = 8;

/// Who may change `path` at `depth` (see the module docs, "Folder rule"). A missing path is
/// judged by the folder it would be made in.
pub fn verdict(path: &Path, depth: Depth) -> Verdict {
    let me = Me::current();
    verdict_at(path, depth, &me, &mut Vec::new(), 0)
}

/// [`verdict`] of a folder of code: the folder, everything in it and every folder above it.
pub fn folder_verdict(dir: &Path) -> Verdict {
    verdict(dir, Depth::Tree)
}

/// This process's account, for the rule.
#[derive(Debug, Clone)]
struct Me {
    /// Windows: this account's SID (empty when it cannot be read: then only Administrators,
    /// SYSTEM and TrustedInstaller are trusted).
    #[cfg(windows)]
    sid: String,
    /// Unix: the effective uid (root is always trusted).
    #[cfg(unix)]
    uid: u32,
    /// Unix: the user `sudo` ran this for ([`sudo_uid`]), trusted above the checked path.
    #[cfg(unix)]
    sudo: Option<u32>,
}

impl Me {
    fn current() -> Self {
        Self {
            #[cfg(windows)]
            sid: acl::current_user_sid().unwrap_or_default(),
            #[cfg(unix)]
            uid: euid(),
            #[cfg(unix)]
            sudo: sudo_uid(euid(), std::env::var("SUDO_UID").ok().as_deref()),
        }
    }
}

/// The user `sudo` ran a root process for (pure): `SUDO_UID` when this process is root and it
/// names another user. Only folders *above* the checked path may be theirs (a runtime in their
/// home folder): it stands for this person, as "this account" does on Windows.
#[cfg_attr(not(unix), allow(dead_code))]
pub(super) fn sudo_uid(euid: u32, sudo_uid: Option<&str>) -> Option<u32> {
    if euid != 0 {
        return None;
    }
    sudo_uid
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&u| u != 0)
}

fn unreadable(path: &Path, error: impl std::fmt::Display) -> Verdict {
    Verdict::Unreadable {
        path: path.to_path_buf(),
        error: error.to_string(),
    }
}

fn verdict_at(
    path: &Path,
    depth: Depth,
    me: &Me,
    seen: &mut Vec<PathBuf>,
    links: usize,
) -> Verdict {
    let meta = match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return absent_verdict(path, me),
        Err(e) => return unreadable(path, e),
        Ok(m) => m,
    };
    let lexical = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let real = match std::fs::canonicalize(path) {
        Ok(r) => r,
        // A dangling link: the link and the folders above it, then where it points (a missing
        // target is judged by the folder it would be made in).
        Err(e) if meta.file_type().is_symlink() => {
            let Some(target) = link_target(&lexical) else {
                return unreadable(path, e);
            };
            if let Some(v) = above_and_link(&lexical, &lexical, me) {
                return v;
            }
            if links >= MAX_LINK_DEPTH {
                return unreadable(path, "links nested too deep");
            }
            return verdict_at(&target, depth, me, seen, links + 1);
        }
        Err(e) => return unreadable(path, e),
    };
    if seen.contains(&real) {
        return Verdict::AdminOnly;
    }
    seen.push(real.clone());
    if let Some(v) = above_and_link(&lexical, &real, me) {
        return v;
    }
    if let Some(v) = volume_finding(&real) {
        return v;
    }
    match depth {
        Depth::Tree => walk(&real, me, seen, links),
        Depth::Shallow => entry_finding(&real, me, false).unwrap_or(Verdict::AdminOnly),
        Depth::Files => files(&real, me, seen, links),
    }
}

/// The folders above the path as named (a link on the way can be re-pointed by whoever may
/// write its folder) and above the real path; then the named entry itself when it is a link.
fn above_and_link(lexical: &Path, real: &Path, me: &Me) -> Option<Verdict> {
    for start in [lexical, real] {
        for a in start.ancestors().skip(1) {
            if let Some(v) = ancestor_finding(a, me) {
                return Some(v);
            }
        }
    }
    if lexical != real || std::fs::symlink_metadata(lexical).is_ok_and(|m| m.is_symlink()) {
        return entry_finding(lexical, me, true);
    }
    None
}

/// Where the link at `link` points (made absolute against its folder), without following it.
fn link_target(link: &Path) -> Option<PathBuf> {
    let t = std::fs::read_link(link).ok()?;
    Some(match link.parent() {
        Some(parent) if t.is_relative() => parent.join(t),
        _ => t,
    })
}

/// A path that does not exist: judged by the nearest folder above it that does. What is made
/// there must be private too: that folder and those above it pass the rule for folders above,
/// and (Windows) no one else is given a right to write by an entry it passes on to new ones.
fn absent_verdict(path: &Path, me: &Me) -> Verdict {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut up = abs.parent();
    while let Some(p) = up {
        match std::fs::symlink_metadata(p) {
            Ok(_) => return made_in(p, me),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => up = p.parent(),
            Err(e) => return unreadable(p, e),
        }
    }
    Verdict::Absent
}

/// [`absent_verdict`] at the existing folder `p`.
fn made_in(p: &Path, me: &Me) -> Verdict {
    let lexical = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    let real = match std::fs::canonicalize(p) {
        Ok(r) => r,
        Err(e) => return unreadable(p, e),
    };
    for start in [&lexical, &real] {
        for a in start.ancestors() {
            if let Some(v) = ancestor_finding(a, me) {
                return v;
            }
        }
    }
    if let Some(v) = volume_finding(&real) {
        return v;
    }
    creation_finding(&real, me).unwrap_or(Verdict::Absent)
}

/// A volume that keeps no permissions (FAT, exFAT): anyone may change anything on it.
fn volume_finding(p: &Path) -> Option<Verdict> {
    match acl::keeps_acls(p) {
        Ok(true) => None,
        Ok(false) => Some(Verdict::Open {
            path: p.to_path_buf(),
            who: "any account (the volume keeps no permissions)".to_string(),
        }),
        Err(e) => Some(unreadable(p, format!("{e:#}"))),
    }
}

/// The folder at `root` (real path) and the entries directly in it ([`Depth::Files`]); a link
/// there is judged itself and where it leads (that entry and the folders above it).
fn files(root: &Path, me: &Me, seen: &mut Vec<PathBuf>, links: usize) -> Verdict {
    if let Some(v) = entry_finding(root, me, false) {
        return v;
    }
    let rd = match std::fs::read_dir(root) {
        Ok(rd) => rd,
        Err(e) => return unreadable(root, e),
    };
    for e in rd {
        let p = match e {
            Ok(e) => e.path(),
            Err(e) => return unreadable(root, e),
        };
        let link = match std::fs::symlink_metadata(&p) {
            Ok(m) => m.file_type().is_symlink(),
            Err(e) => return unreadable(&p, e),
        };
        if let Some(v) = entry_finding(&p, me, link) {
            return v;
        }
        if link {
            if links >= MAX_LINK_DEPTH {
                return unreadable(&p, "links nested too deep");
            }
            let target = std::fs::canonicalize(&p).ok().or_else(|| link_target(&p));
            let Some(target) = target else {
                return unreadable(&p, "a link whose target cannot be read");
            };
            // An entry of this folder is read above; one deeper inside it is not, so judge it.
            if target.parent() == Some(root) {
                continue;
            }
            match verdict_at(&target, Depth::Shallow, me, seen, links + 1) {
                Verdict::AdminOnly | Verdict::Absent => {}
                v => return v,
            }
        }
    }
    Verdict::AdminOnly
}

/// The folder at `root` (real path) and everything in it.
fn walk(root: &Path, me: &Me, seen: &mut Vec<PathBuf>, links: usize) -> Verdict {
    let mut stack = vec![root.to_path_buf()];
    while let Some(p) = stack.pop() {
        let meta = match std::fs::symlink_metadata(&p) {
            Ok(m) => m,
            Err(e) => return unreadable(&p, e),
        };
        let link = meta.file_type().is_symlink();
        if let Some(v) = entry_finding(&p, me, link) {
            return v;
        }
        if link {
            // Where it leads, unless inside this tree (read anyway); a dangling link by the
            // folder its target would be made in.
            let target = match std::fs::canonicalize(&p) {
                Ok(t) if t.starts_with(root) => continue,
                Ok(t) => t,
                Err(_) => match link_target(&p) {
                    Some(t) => t,
                    None => return unreadable(&p, "a link whose target cannot be read"),
                },
            };
            if links >= MAX_LINK_DEPTH {
                return unreadable(&p, "links nested too deep");
            }
            match verdict_at(&target, Depth::Tree, me, seen, links + 1) {
                Verdict::AdminOnly | Verdict::Absent => continue,
                v => return v,
            }
        }
        if meta.is_dir() {
            let rd = match std::fs::read_dir(&p) {
                Ok(rd) => rd,
                Err(e) => return unreadable(&p, e),
            };
            for e in rd {
                match e {
                    Ok(e) => stack.push(e.path()),
                    Err(e) => return unreadable(&p, e),
                }
            }
        }
    }
    Verdict::AdminOnly
}

/// Windows: who besides administrators and this account may change the entry at `p` (a folder
/// or file, or the link that names it).
#[cfg(windows)]
fn entry_finding(p: &Path, me: &Me, link: bool) -> Option<Verdict> {
    let read = if link {
        acl::read_link_dacl(p)
    } else {
        acl::read_dacl_on_acl_volume(p)
    };
    let dacl = match read {
        Ok(d) => d,
        Err(e) => return Some(unreadable(p, format!("{e:#}"))),
    };
    // A link's own inherit-only entries give no right to re-point it (N3).
    acl::admin_only_writers(&dacl, &me.sid, acl::WRITE_BITS, link).map(|who| Verdict::Open {
        path: p.to_path_buf(),
        who,
    })
}

/// Windows: who besides administrators and this account may delete, rename or re-permission
/// the folder `a` above the checked path. A folder above that is itself a link (junction or
/// symbolic link) is judged as an entry too ([`entry_finding`], write rights on the link): whoever
/// may write it can point it elsewhere. A drive root's own delete right is not counted
/// ([`is_drive_root`]).
#[cfg(windows)]
fn ancestor_finding(a: &Path, me: &Me) -> Option<Verdict> {
    if std::fs::symlink_metadata(a).is_ok_and(|m| m.file_type().is_symlink())
        && let Some(v) = entry_finding(a, me, true)
    {
        return Some(v);
    }
    let dacl = match acl::read_dacl(a) {
        Ok(d) => d,
        Err(e) => return Some(unreadable(a, format!("{e:#}"))),
    };
    let mask = if is_drive_root(a) {
        acl::ROOT_REPLACE_BITS
    } else {
        acl::REPLACE_BITS
    };
    acl::admin_only_writers(&dacl, &me.sid, mask, true).map(|who| Verdict::Open {
        path: a.to_path_buf(),
        who,
    })
}

/// Windows: `p` is a drive's root folder (`C:\`, `\\?\C:\`), which Windows never deletes or
/// renames ([`acl::ROOT_REPLACE_BITS`]). A share root, a folder a volume is mounted on
/// and a drive-relative `C:` are not.
#[cfg(windows)]
fn is_drive_root(p: &Path) -> bool {
    use std::path::{Component, Prefix};
    let mut parts = p.components();
    matches!(parts.next(), Some(Component::Prefix(x))
        if matches!(x.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_)))
        && matches!(parts.next(), Some(Component::RootDir))
        && parts.next().is_none()
}

/// Windows: who besides administrators and this account would get a right to write what is made
/// in folder `p` (its entries, inherit-only ones included, and its owner).
#[cfg(windows)]
fn creation_finding(p: &Path, me: &Me) -> Option<Verdict> {
    entry_finding(p, me, false)
}

/// Unix: the owner and mode rule ([`unix_entry_offender`]) for an entry.
#[cfg(unix)]
fn entry_finding(p: &Path, me: &Me, link: bool) -> Option<Verdict> {
    use std::os::unix::fs::MetadataExt;
    let m = match std::fs::symlink_metadata(p) {
        Ok(m) => m,
        Err(e) => return Some(unreadable(p, e)),
    };
    unix_entry_offender(m.uid(), m.mode(), link, me.uid).map(|who| Verdict::Open {
        path: p.to_path_buf(),
        who,
    })
}

/// Unix: the rule for a folder above the checked path ([`unix_ancestor_offender`]); when the
/// folder is named through a link, the link's own owner too ([`unix_link_offender`]).
#[cfg(unix)]
fn ancestor_finding(a: &Path, me: &Me) -> Option<Verdict> {
    use std::os::unix::fs::MetadataExt;
    let open = |who: String| {
        Some(Verdict::Open {
            path: a.to_path_buf(),
            who,
        })
    };
    match std::fs::symlink_metadata(a) {
        Ok(l) if l.file_type().is_symlink() => {
            if let Some(who) = unix_link_offender(l.uid(), me.uid, me.sudo) {
                return open(who);
            }
        }
        Ok(_) => {}
        Err(e) => return Some(unreadable(a, e)),
    }
    let m = match std::fs::metadata(a) {
        Ok(m) => m,
        Err(e) => return Some(unreadable(a, e)),
    };
    unix_ancestor_offender(m.uid(), m.mode(), me.uid, me.sudo).and_then(open)
}

/// Unix: the folder a missing path would be made in ([`unix_creation_offender`]).
#[cfg(unix)]
fn creation_finding(p: &Path, _me: &Me) -> Option<Verdict> {
    use std::os::unix::fs::MetadataExt;
    match std::fs::metadata(p) {
        Ok(m) => unix_creation_offender(m.mode()).map(|who| Verdict::Open {
            path: p.to_path_buf(),
            who,
        }),
        Err(e) => Some(unreadable(p, e)),
    }
}

#[cfg(not(any(windows, unix)))]
fn entry_finding(_p: &Path, _me: &Me, _link: bool) -> Option<Verdict> {
    None
}

#[cfg(not(any(windows, unix)))]
fn ancestor_finding(_a: &Path, _me: &Me) -> Option<Verdict> {
    None
}

#[cfg(not(any(windows, unix)))]
fn creation_finding(_p: &Path, _me: &Me) -> Option<Verdict> {
    None
}

/// Unix rule for an entry (pure): owned by root or `me`, and (unless a link, whose mode means
/// nothing) writable by neither group nor others. Who else may change it, else None.
#[cfg_attr(not(unix), allow(dead_code))]
fn unix_entry_offender(uid: u32, mode: u32, link: bool, me: u32) -> Option<String> {
    if uid != 0 && uid != me {
        return Some(format!("its owner (uid {uid})"));
    }
    if !link && mode & 0o022 != 0 {
        return Some(writable_by(mode));
    }
    None
}

/// Unix rule for a folder above (pure): owned by root, `me` or the user `sudo` ran for, and
/// writable by neither group nor others unless sticky (`/tmp`: nobody may rename another's entry
/// there).
#[cfg_attr(not(unix), allow(dead_code))]
fn unix_ancestor_offender(uid: u32, mode: u32, me: u32, sudo: Option<u32>) -> Option<String> {
    if let Some(who) = unix_link_offender(uid, me, sudo) {
        return Some(who);
    }
    if mode & 0o022 != 0 && mode & 0o1000 == 0 {
        return Some(writable_by(mode));
    }
    None
}

/// Unix rule for the folder a missing path would be made in (pure): writable by neither group nor
/// others, sticky or not. In a sticky `/tmp` another account cannot rename what this process
/// makes, but it can make the missing path first, its own and with its own contents.
#[cfg_attr(not(unix), allow(dead_code))]
fn unix_creation_offender(mode: u32) -> Option<String> {
    (mode & 0o022 != 0).then(|| writable_by(mode))
}

/// Unix rule for the owner of a folder above, or of a link naming one (pure): root, `me` or the
/// user `sudo` ran for.
#[cfg_attr(not(unix), allow(dead_code))]
pub(super) fn unix_link_offender(uid: u32, me: u32, sudo: Option<u32>) -> Option<String> {
    if uid == 0 || uid == me || Some(uid) == sudo {
        None
    } else {
        Some(format!("its owner (uid {uid})"))
    }
}

/// "its group and others (mode 0777)" and the like.
#[cfg_attr(not(unix), allow(dead_code))]
fn writable_by(mode: u32) -> String {
    let who = match (mode & 0o020 != 0, mode & 0o002 != 0) {
        (true, true) => "its group and others",
        (true, false) => "its group",
        _ => "others",
    };
    format!("{who} (mode {:04o})", mode & 0o7777)
}

#[cfg(test)]
mod tests;
