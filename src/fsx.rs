//! File-system helpers shared by every writer of the data root (audit 2026-11, Phase 0):
//! the one atomic write, the one file-lock wait and the one rule for on-disk names built from
//! user input. Std + fs4 + uuid only (a leaf: nothing else of the crate).
//!
//! - [`write_atomic`] / [`write_atomic_with`] write `<dir>/.<name>.<uuid>.tmp` (the shape
//!   [`is_temp_name`] recognises, so a sweep can remove one a crash left; [`temp_path`] makes
//!   it), opened with `create_new` (two writers never share a temporary file), synced
//!   (`sync_all`), then renamed over the target, so a reader sees the old file or the new one,
//!   never a mix. On Unix the target's mode (permission bits) is copied onto the temporary file
//!   before a byte is written, so a `chmod 0640` an installer set survives the save, and the
//!   folder is synced after the rename (best effort: the rename itself is then on the disk). No
//!   chmod is done when the new file has that mode already, because some mounts (another owner's,
//!   FUSE, a network share) refuse every chmod; one that is needed and refused fails the write, as
//!   the file would silently get other rights. On Windows nothing is copied: the file's DACL is
//!   inherited from its folder (the temporary file is made in the target's folder, so it gets what
//!   a new file there gets, e.g. `auth/`'s protected DACL), and the read-only attribute cannot
//!   carry over because a rename onto a read-only file fails. [`Options::private`] instead makes the temporary
//!   file 0600 from its creation (secrets). Any error removes the temporary file.
//! - [`link_or_copy`] / [`copy_new`] give a file a second place that must not exist yet: a copy onto
//!   an existing name would write through a hard link into the file it is a second name of.
//! - Every atomic write tries its rename again ([`RENAME_ATTEMPTS`] x [`RENAME_PAUSE`]) while
//!   Windows reports a sharing violation: an antivirus or the indexer holds the file for a moment.
//!   A real refusal has the same error code (ERROR_ACCESS_DENIED), and a job over thousands of
//!   files would wait a second for each, often under a lock. So a write does not wait for a target
//!   that is read-only or a folder (`never_replaced`), and after `USED_UP_LIMIT` writes in a row
//!   into one folder that waited in vain, writes into that folder try once, until one succeeds or
//!   `USED_UP_REST` is over (`UsedUp`). [`rename_retrying`] is the wait alone, for other renames.
//! - [`lock_wait`] / [`lock_wait_with`] take an fs4 lock, polling until a deadline (fixed or
//!   doubling pauses, [`Pauses`]), optionally stopped early by the caller (a cancel flag).
//!   Callers keep their own lock-file names, open flags, error texts and policies.
//! - [`is_windows_reserved`] tells a Windows reserved device name (`CON`, `NUL`, `COM1`, ...),
//!   which opens the device instead of a file when used as a file or folder name.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// The temporary file [`write_atomic`] writes beside `path`: `<dir>/.<name>.<uuid>.tmp` (`uuid`
/// as 32 lowercase hex digits). Unique per call.
pub fn temp_path(path: &Path) -> PathBuf {
    let dir = parent_of(path);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".into());
    dir.join(format!(".{name}.{}.tmp", uuid::Uuid::new_v4().simple()))
}

/// Whether `file_name` has exactly the shape [`temp_path`] makes: `.`, a non-empty name, `.`,
/// 32 hex digits, `.tmp`.
pub fn is_temp_name(file_name: &str) -> bool {
    let Some(rest) = file_name.strip_prefix('.') else {
        return false;
    };
    let Some(rest) = rest.strip_suffix(".tmp") else {
        return false;
    };
    match rest.rsplit_once('.') {
        Some((name, id)) => {
            !name.is_empty() && id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit())
        }
        None => false,
    }
}

/// The folder of `path` (`.` for a bare name).
fn parent_of(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

/// [`Options::before_rename`]: a step on the complete temporary file (its path).
pub type Prepare<'a> = dyn Fn(&Path) -> std::io::Result<()> + 'a;

/// How [`write_atomic_with`] writes. `Options::default()` is [`write_atomic`].
#[derive(Clone, Copy, Default)]
pub struct Options<'a> {
    /// Create the target's folder (and its parents) first when it is missing.
    pub create_parent: bool,
    /// A secret: the temporary file is created 0600 on Unix (never readable by others, not even
    /// for a moment), and the target's mode is not copied. On Windows the folder's DACL protects
    /// it (as for every file).
    pub private: bool,
    /// Run on the complete, synced temporary file just before the rename (e.g. hand it to the
    /// folder's owner when running as root). An error stops the write.
    pub before_rename: Option<&'a Prepare<'a>>,
}

impl std::fmt::Debug for Options<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Options")
            .field("create_parent", &self.create_parent)
            .field("private", &self.private)
            .field("before_rename", &self.before_rename.is_some())
            .finish()
    }
}

/// Which part of [`write_atomic_with`] failed, so callers keep their own error texts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    /// Creating the target's folder ([`Options::create_parent`]).
    CreateParent,
    /// Creating the temporary file (or setting its permissions).
    Create,
    /// Writing or syncing the temporary file.
    Write,
    /// [`Options::before_rename`].
    Prepare,
    /// Renaming the temporary file over the target.
    Rename,
}

/// A failed [`write_atomic_with`]: the step, the temporary file it used (already removed) and the
/// OS error. Displays as the OS error alone; callers add what they were writing.
#[derive(Debug)]
pub struct WriteError {
    pub step: Step,
    pub temp: PathBuf,
    pub source: std::io::Error,
}

impl std::fmt::Display for WriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.source.fmt(f)
    }
}

impl std::error::Error for WriteError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source.source()
    }
}

impl From<WriteError> for std::io::Error {
    fn from(e: WriteError) -> Self {
        e.source
    }
}

/// Write `bytes` to `path` through a synced temporary file in the same folder and a rename, so a
/// reader never sees a half-written file (see the module docs). The folder must exist.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    write_atomic_with(path, bytes, &Options::default()).map_err(std::io::Error::from)
}

/// [`write_atomic`] with [`Options`].
pub fn write_atomic_with(path: &Path, bytes: &[u8], opts: &Options<'_>) -> Result<(), WriteError> {
    write_on(&Real, path, bytes, opts)
}

/// What a write asks of the operating system where the answer depends on the system or the mount.
/// The tests answer in its place: no Unix refuses a rename as in use, few folders refuse a chmod.
trait System {
    fn rename(&self, from: &Path, to: &Path) -> std::io::Result<()> {
        std::fs::rename(from, to)
    }
    /// Whether the rename error `e` may be another program holding the file.
    fn in_use(&self, e: &std::io::Error) -> bool {
        is_sharing_violation(e)
    }
    #[cfg(unix)]
    fn set_mode(&self, f: &std::fs::File, mode: u32) -> std::io::Result<()> {
        use std::os::unix::fs::PermissionsExt;
        f.set_permissions(std::fs::Permissions::from_mode(mode))
    }
    fn sleep(&self, pause: Duration) {
        std::thread::sleep(pause);
    }
    fn now(&self) -> Instant {
        Instant::now()
    }
    /// The folders whose writes waited in vain.
    fn used_up(&self) -> &UsedUp;
}

/// The operating system itself.
struct Real;

impl System for Real {
    fn used_up(&self) -> &UsedUp {
        static USED_UP: UsedUp = UsedUp::new();
        &USED_UP
    }
}

/// [`write_atomic_with`] on `sys`.
fn write_on(
    sys: &impl System,
    path: &Path,
    bytes: &[u8],
    opts: &Options<'_>,
) -> Result<(), WriteError> {
    let tmp = temp_path(path);
    let fail = |step: Step, source: std::io::Error| WriteError {
        step,
        temp: tmp.clone(),
        source,
    };
    if opts.create_parent {
        std::fs::create_dir_all(parent_of(path)).map_err(|e| fail(Step::CreateParent, e))?;
    }
    let mut open = std::fs::OpenOptions::new();
    open.write(true).create_new(true);
    #[cfg(unix)]
    if opts.private {
        use std::os::unix::fs::OpenOptionsExt;
        open.mode(0o600);
    }
    let mut f = open.open(&tmp).map_err(|e| fail(Step::Create, e))?;
    // From here on the temporary file exists: every failure removes it.
    let result = (|| {
        if !opts.private {
            keep_permissions(sys, &f, path).map_err(|e| (Step::Create, e))?;
        }
        f.write_all(bytes)
            .and_then(|()| f.sync_all())
            .map_err(|e| (Step::Write, e))?;
        drop(f);
        if let Some(prepare) = opts.before_rename {
            prepare(&tmp).map_err(|e| (Step::Prepare, e))?;
        }
        replace(sys, &tmp, path).map_err(|e| (Step::Rename, e))
    })();
    if let Err((step, e)) = result {
        let _ = std::fs::remove_file(&tmp);
        return Err(fail(step, e));
    }
    sync_dir(parent_of(path));
    Ok(())
}

/// Hard-link `src` to `dst`, else copy it ([`copy_new`]: another volume, a file system without hard
/// links). `dst` must not exist: that is an error, and what is there stays.
pub fn link_or_copy(src: &Path, dst: &Path) -> std::io::Result<()> {
    match std::fs::hard_link(src, dst) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Err(e),
        Err(_) => copy_new(src, dst),
    }
}

/// Copy `src` to `dst`, which must not exist. `std::fs::copy` alone empties an existing `dst` before
/// it reads `src`: with `dst` a hard link to `src`, that is the source itself. A copy that fails
/// leaves no `dst`.
pub fn copy_new(src: &Path, dst: &Path) -> std::io::Result<()> {
    // Made here and only here, so what the copy then writes over is this empty file.
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dst)?;
    std::fs::copy(src, dst).map(|_| ()).inspect_err(|_| {
        let _ = std::fs::remove_file(dst);
    })
}

/// Give the new file `f` the permission bits of the existing regular file `target` (Unix: the
/// mode's rwx bits, never setuid/setgid/sticky), with no chmod when it has them already. Nothing
/// when there is no target, and on Windows (see the module docs).
#[cfg(unix)]
fn keep_permissions(sys: &impl System, f: &std::fs::File, target: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let bits = |m: &std::fs::Metadata| m.permissions().mode() & 0o777;
    let wanted = match std::fs::metadata(target) {
        Ok(m) if m.is_file() => bits(&m),
        _ => return Ok(()),
    };
    if f.metadata().is_ok_and(|m| bits(&m) == wanted) {
        return Ok(());
    }
    sys.set_mode(f, wanted)
}

#[cfg(not(unix))]
fn keep_permissions(_sys: &impl System, _f: &std::fs::File, _target: &Path) -> std::io::Result<()> {
    Ok(())
}

/// Sync the folder `dir`, so a rename in it is on the disk (Unix; best effort: an error only
/// means the rename may need the next sync). Windows has no folder sync through std.
#[cfg(unix)]
fn sync_dir(dir: &Path) {
    if let Ok(d) = std::fs::File::open(dir) {
        let _ = d.sync_all();
    }
}

#[cfg(not(unix))]
fn sync_dir(_dir: &Path) {}

/// How often a write tries its rename while Windows reports a sharing violation:
/// [`RENAME_ATTEMPTS`] x [`RENAME_PAUSE`], one second at most.
pub const RENAME_ATTEMPTS: u32 = 20;
/// Pause between those attempts.
pub const RENAME_PAUSE: Duration = Duration::from_millis(50);

/// After this many writes in a row into one folder that waited in vain, writes there try once.
const USED_UP_LIMIT: u32 = 3;
/// How long after the last of them they do so; then the count starts again.
const USED_UP_REST: Duration = Duration::from_secs(60);

/// The folders where a write used up its attempts: how many in a row, and when the last one did.
/// A write there that succeeds takes its folder off. Per folder and not for the whole process,
/// because a refusal belongs to a place: a dataset folder that refuses must not take the retry
/// from the config file, and frames saved elsewhere meanwhile say nothing about that folder.
struct UsedUp(Mutex<BTreeMap<PathBuf, (u32, Instant)>>);

impl UsedUp {
    const fn new() -> Self {
        Self(Mutex::new(BTreeMap::new()))
    }

    fn folders(&self) -> MutexGuard<'_, BTreeMap<PathBuf, (u32, Instant)>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// How often a write into `folder` may try its rename.
    fn attempts(&self, folder: &Path, now: Instant) -> u32 {
        match self.folders().get(folder) {
            Some((n, last)) if *n >= USED_UP_LIMIT && resting(*last, now) => 1,
            _ => RENAME_ATTEMPTS,
        }
    }

    /// A write into `folder` used up its attempts. Folders whose rest is over are dropped, so the
    /// list stays small.
    fn add(&self, folder: &Path, now: Instant) {
        let mut folders = self.folders();
        folders.retain(|_, (_, last)| resting(*last, now));
        let (n, last) = folders.entry(folder.to_path_buf()).or_insert((0, now));
        *n = n.saturating_add(1);
        *last = now;
    }

    /// A write into `folder` succeeded.
    fn clear(&self, folder: &Path) {
        self.folders().remove(folder);
    }
}

/// Whether `now` is within [`USED_UP_REST`] of `last`.
fn resting(last: Instant, now: Instant) -> bool {
    now.saturating_duration_since(last) < USED_UP_REST
}

/// Rename the temporary file `tmp` over `path`, waiting for a program that holds it for a moment
/// (see the module docs).
fn replace(sys: &impl System, tmp: &Path, path: &Path) -> std::io::Result<()> {
    let folder = parent_of(path);
    let attempts = sys.used_up().attempts(folder, sys.now());
    let worth_waiting = |e: &std::io::Error| sys.in_use(e) && !never_replaced(path);
    let r = retry(
        || sys.rename(tmp, path),
        worth_waiting,
        attempts,
        || sys.sleep(RENAME_PAUSE),
    );
    match &r {
        Ok(()) => sys.used_up().clear(folder),
        Err(e) if attempts > 1 && worth_waiting(e) => sys.used_up().add(folder, sys.now()),
        Err(_) => {}
    }
    r
}

/// Whether a file at `path` refuses to be replaced however long one waits: Windows answers
/// "Access is denied" for a read-only file and for a folder, as for a file in use. Asked only
/// after such an answer.
fn never_replaced(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|m| m.is_dir() || m.permissions().readonly())
}

/// `rename(from, to)`, tried `attempts` times `pause` apart while the error is a Windows sharing
/// violation ([`is_sharing_violation`]); any other error at once. Works for folders too: a
/// folder whose new files a virus scanner or the search indexer still holds open is refused with
/// ERROR_ACCESS_DENIED for a moment after they were written. The caller's own wait: it neither
/// reads nor changes what the writes know of a folder (`UsedUp`).
pub fn rename_retrying(
    from: &Path,
    to: &Path,
    attempts: u32,
    pause: Duration,
) -> std::io::Result<()> {
    retry(
        || std::fs::rename(from, to),
        is_sharing_violation,
        attempts,
        || std::thread::sleep(pause),
    )
}

/// `call`, tried `attempts` times (0 = once) with `pause` between them while `again` says so of its
/// error.
fn retry(
    call: impl Fn() -> std::io::Result<()>,
    again: impl Fn(&std::io::Error) -> bool,
    attempts: u32,
    pause: impl Fn(),
) -> std::io::Result<()> {
    let mut left = attempts.max(1);
    loop {
        match call() {
            Err(e) if left > 1 && again(&e) => {
                left -= 1;
                pause();
            }
            r => return r,
        }
    }
}

/// Whether `e` is Windows saying another process has the file open: ERROR_ACCESS_DENIED (5, a
/// file open without delete sharing), ERROR_SHARING_VIOLATION (32), ERROR_LOCK_VIOLATION (33).
/// Never on other systems, where a rename over an open file works.
pub fn is_sharing_violation(e: &std::io::Error) -> bool {
    cfg!(windows) && matches!(e.raw_os_error(), Some(5 | 32 | 33))
}

// ---------------------------------------------------------------------------------------------
// File locks
// ---------------------------------------------------------------------------------------------

/// Which lock [`lock_wait`] takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockKind {
    /// `try_lock_shared`.
    Shared,
    /// `try_lock` (exclusive).
    Exclusive,
}

/// The pauses between lock attempts: `first`, doubling up to `max` (equal = a fixed pause).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pauses {
    next: Duration,
    max: Duration,
}

impl Pauses {
    /// The same pause every time.
    pub fn fixed(pause: Duration) -> Self {
        Self {
            next: pause,
            max: pause,
        }
    }

    /// `first`, then twice the last one, never more than `max`.
    pub fn doubling(first: Duration, max: Duration) -> Self {
        Self {
            next: first.min(max),
            max,
        }
    }

    /// The pause to take now.
    fn take(&mut self) -> Duration {
        let now = self.next;
        self.next = now.saturating_mul(2).min(self.max);
        now
    }
}

/// How [`lock_wait_with`] ended (an OS error that makes the lock unusable is its `Err`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Waited {
    /// The lock is held by `file` now.
    Held,
    /// Someone else still held it when the deadline passed.
    TimedOut,
    /// The caller's `keep_waiting` said stop.
    Stopped,
}

/// The deadline `wait` from now; None (no deadline) when that is past what `Instant` holds.
pub fn deadline_after(wait: Duration) -> Option<Instant> {
    Instant::now().checked_add(wait)
}

/// Take an fs4 lock on `file`, retrying every `poll` until `deadline` passes. `Ok(true)` = held,
/// `Ok(false)` = still held by someone else at the deadline, `Err` = the lock call cannot work
/// on this file (callers decide their fallback).
pub fn lock_wait(
    file: &std::fs::File,
    kind: LockKind,
    deadline: Instant,
    poll: Duration,
) -> std::io::Result<bool> {
    let waited = lock_wait_with(file, kind, Some(deadline), Pauses::fixed(poll), || true)?;
    Ok(waited == Waited::Held)
}

/// Take an fs4 lock on `file`. While another holder has it: `keep_waiting()` is asked first
/// (false = [`Waited::Stopped`]; the place for a cancel flag or a one-time "waiting" message),
/// then a passed `deadline` (None = none) gives [`Waited::TimedOut`], else it sleeps the next of
/// `pauses` and tries again. The first try is immediate. `Err`: the lock call failed with
/// something other than "held by another" (callers decide their fallback).
pub fn lock_wait_with(
    file: &std::fs::File,
    kind: LockKind,
    deadline: Option<Instant>,
    mut pauses: Pauses,
    mut keep_waiting: impl FnMut() -> bool,
) -> std::io::Result<Waited> {
    loop {
        let r = match kind {
            LockKind::Shared => fs4::FileExt::try_lock_shared(file),
            LockKind::Exclusive => fs4::FileExt::try_lock(file),
        };
        match r {
            Ok(()) => return Ok(Waited::Held),
            Err(fs4::TryLockError::WouldBlock) => {}
            Err(fs4::TryLockError::Error(e)) => return Err(e),
        }
        if !keep_waiting() {
            return Ok(Waited::Stopped);
        }
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return Ok(Waited::TimedOut);
        }
        std::thread::sleep(pauses.take());
    }
}

// ---------------------------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------------------------

/// Windows reserved device names: `CON.jpg` (any extension, any case) opens the device. `stem`
/// is a file or folder name; only the part before its first `.` counts (`CON`, `PRN`, `AUX`,
/// `NUL`, `COM0`-`COM9`, `LPT0`-`LPT9`).
pub fn is_windows_reserved(stem: &str) -> bool {
    let base = stem.split('.').next().unwrap_or(stem).to_ascii_uppercase();
    match base.as_str() {
        "CON" | "PRN" | "AUX" | "NUL" => true,
        _ => {
            let b = base.as_bytes();
            b.len() == 4
                && (base.starts_with("COM") || base.starts_with("LPT"))
                && b.get(3).is_some_and(u8::is_ascii_digit)
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
