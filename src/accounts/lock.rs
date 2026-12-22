//! `<auth>/.lock`: the one lock of the secrets folder. Every read-modify-write of a file in
//! `auth/` (accounts, the setup code, sessions and devices, the API tokens, the generated HTTPS
//! certificate) holds it, in the service and in the CLI alike, so two writers never lose each
//! other's change. It is held for one read, change and rename, never while a password is hashed or
//! a certificate made (hash first, then lock, read again, apply, write).
//!
//! The pattern of `.labels.lock` (`collect::labels`): a zero-byte file never deleted, an `fs4`
//! exclusive lock polled with a short backoff, the lock released explicitly on drop. Unlike label
//! writes, which go on without a lock that cannot work, an account change fails closed: a lock
//! that cannot be taken within [`LOCK_WAIT`] is an error and nothing is written ([`lock`],
//! [`lock_within`]). Only the certificate may go on without it ([`crate::tls`], "One writer"),
//! which is why [`acquire`] says which way it failed ([`NoLock`]).
//!
//! The lock is per open file, so it also orders threads of one process (each call opens its own
//! handle) on every OS.

use crate::private_dir::nofollow;
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The lock file's name in `auth/`.
pub const LOCK_FILE: &str = ".lock";
/// Longest wait for the lock. A holder keeps it for milliseconds; running out means another
/// process stopped while holding it (a lock dies with its process, so that one is still running).
pub const LOCK_WAIT: Duration = Duration::from_secs(30);
/// What a person can do about a lock that stays held ([`NoLock::Held`]).
pub const HELD_ADVICE: &str = "Close that process (a blue-onyx-prism command, the service, or \
     another program that has the file open) and try again; if you cannot find it, restart the \
     machine";
/// Longest pause between tries of a held lock.
const LOCK_POLL: Duration = Duration::from_millis(2);

/// The held lock, released on drop.
#[derive(Debug)]
pub struct AuthLock {
    file: std::fs::File,
    path: PathBuf,
}

impl Drop for AuthLock {
    fn drop(&mut self) {
        // Explicitly: a child spawned right now would share the open file until it execs.
        if let Err(e) = fs4::FileExt::unlock(&self.file) {
            tracing::debug!("releasing {}: {e}", self.path.display());
        }
    }
}

/// Take `<auth>/.lock`, waiting at most [`LOCK_WAIT`]. `auth` must exist
/// ([`crate::private_dir::ensure`]).
pub fn lock(auth: &Path) -> Result<AuthLock> {
    lock_within(auth, LOCK_WAIT)
}

/// [`lock`] with its own longest wait.
pub fn lock_within(auth: &Path, wait: Duration) -> Result<AuthLock> {
    acquire(auth, wait).map_err(|e| match e {
        NoLock::Held { .. } => anyhow::anyhow!("{e}, so nothing was changed. {HELD_ADVICE}"),
        NoLock::Unusable { .. } => anyhow::anyhow!(
            "{e}, so nothing was changed; check that this runs as the service's account (the \
             folder is readable by it and administrators only) and keep the data folder on a \
             local disk"
        ),
    })
}

/// Why there is no lock.
#[derive(Debug, thiserror::Error)]
pub enum NoLock {
    /// Another process kept it for the whole wait.
    #[error(
        "{} stayed locked for {} s by another process",
        path.display(),
        wait.as_secs()
    )]
    Held { path: PathBuf, wait: Duration },
    /// The file does not open, or this disk has no locks.
    #[error("could not lock {} ({source})", path.display())]
    Unusable {
        path: PathBuf,
        source: std::io::Error,
    },
}

/// Take `<auth>/.lock`, waiting at most `wait`; for a caller that may go on without it.
pub fn acquire(auth: &Path, wait: Duration) -> std::result::Result<AuthLock, NoLock> {
    let path = auth.join(LOCK_FILE);
    let file = match open(&path) {
        Ok(f) => f,
        Err(source) => return Err(NoLock::Unusable { path, source }),
    };
    let waited = crate::fsx::lock_wait_with(
        &file,
        crate::fsx::LockKind::Exclusive,
        crate::fsx::deadline_after(wait),
        crate::fsx::Pauses::doubling(Duration::from_micros(100), LOCK_POLL),
        || true,
    );
    match waited {
        Ok(crate::fsx::Waited::Held) => Ok(AuthLock { file, path }),
        Ok(crate::fsx::Waited::TimedOut | crate::fsx::Waited::Stopped) => {
            Err(NoLock::Held { path, wait })
        }
        Err(source) => Err(NoLock::Unusable { path, source }),
    }
}

/// Open (creating) the lock file, never through a link ([`nofollow`]). Another account's file (root made it) locks through a read
/// handle too. Made by root, it is handed to the folder's owner, as every file in `auth/`.
fn open(path: &Path) -> std::io::Result<std::fs::File> {
    let file = match nofollow::open_or_create(path) {
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            return nofollow::open_read(path).map_err(|_| e);
        }
        r => r?,
    };
    #[cfg(unix)]
    hand_over(path, &file);
    Ok(file)
}

/// Run as root, the lock file goes to the owner of its folder (the service's account), which
/// could otherwise only lock it through a read handle. A failure only costs that.
#[cfg(unix)]
fn hand_over(path: &Path, file: &std::fs::File) {
    let owner = path
        .parent()
        .and_then(|dir| nofollow::open_dir(dir).ok())
        .and_then(|dir| nofollow::owner(&dir).ok());
    if let Some(owner) = owner {
        let _ = nofollow::hand_over(file, owner);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn a_held_lock_makes_the_next_wait_then_fail_closed() {
        let dir = std::env::temp_dir().join(format!("bo_authlock_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let held = lock(&dir).unwrap();
        let started = Instant::now();
        let e = format!(
            "{:#}",
            lock_within(&dir, Duration::from_millis(100)).unwrap_err()
        );
        assert!(started.elapsed() >= Duration::from_millis(100));
        assert!(e.contains("nothing was changed"), "{e}");
        // The certificate's writer waits for it too, so the text names no kind of change.
        assert!(!e.contains("accounts"), "{e}");
        drop(held);
        let again = lock_within(&dir, Duration::from_millis(100)).unwrap();
        drop(again);
        assert!(dir.join(LOCK_FILE).is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The lock file is never opened through a link: what it names is neither made nor changed.
    #[cfg(unix)]
    #[test]
    fn a_link_in_place_of_the_lock_is_refused() {
        let d = crate::test_dirs::TempDir::new("authlock-link");
        let target = d.join("elsewhere");
        std::os::unix::fs::symlink(&target, d.join(LOCK_FILE)).unwrap();
        let e = format!("{:#}", lock(&d).unwrap_err());
        assert!(e.contains("is a link"), "{e}");
        assert!(!target.exists(), "the link's target was made");
    }
}
