//! The one cross-process transaction on the config file (audit 2026-11, QA-016): every
//! load-edit-save of the config, by the service ([`crate::config_store::ConfigStore::update`])
//! and by the commands that edit it while it runs (`add-model`, `download-models
//! --add-to-config`, `train` registering its model, `train autolabel` / `train import
//! --review-folder` through `FileConfigWriter`, `benchmark --apply` / `--apply-threshold`, the
//! start's `resolve_config` and default-model seed), holds [`lock`], so no writer saves a copy
//! it read before another writer's save (a lost update, silent on both sides).
//!
//! - **The lock** is an fs4 exclusive lock on a separate zero-byte file beside the config,
//!   `.<config file name>.lock` ([`lock_path`]); never on the config itself (on Windows that
//!   would block the save's rename and every reader). It is never deleted (a holder keeps its
//!   lock on an unlinked file while the next taker would lock a new one). Readers take no lock:
//!   every save is an atomic rename ([`Config::save`]). Commands wait for it up to
//!   [`LOCK_WAIT`] (another holder keeps it for milliseconds), the service's page saves up to
//!   [`STORE_LOCK_WAIT`] (they hold the store's writer mutex meanwhile), then [`LockBusy`],
//!   which names the lock file. A lock file that cannot be opened or locked (a read-only folder,
//!   a file system without locks) is gone without: the write goes on unlocked, with one warning
//!   per folder; one that exists but is not writable for this account (created by another one)
//!   is locked through a read-only handle.
//! - **[`edit_file`]** is the transaction of the commands: lock, load the file (a later format
//!   is refused there, nothing written), edit, normalize, validate when changed, save only when
//!   the saved text changed or there is no file yet ([`Edited::changed`]), release.
//!
//! Lock order: `server::AppState::apply_lock` -> `ConfigStore`'s `writer` -> this lock. Nothing
//! done under this lock (an [`edit_file`] closure included) may call a writer of a
//! `ConfigStore` or [`edit_file`] again: fs4 locks are per open file, so a second take in the
//! same thread waits for itself until its deadline.

use crate::config::Config;
use crate::sync::LockExt;
use anyhow::{Context, Result};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

/// How long a command waits for another writer's hold of the config lock: holders keep it for
/// one load-edit-save (milliseconds; a page save's edit plus its `fsync`), so this is only
/// reached by a process stuck while holding it.
pub const LOCK_WAIT: Duration = Duration::from_secs(30);

/// How long a save of the service ([`crate::config_store::ConfigStore::update`]) waits for a
/// command's hold: short, because the store's writer mutex is held meanwhile and every other
/// page save queues behind it.
pub const STORE_LOCK_WAIT: Duration = Duration::from_secs(3);

/// The longest pause between two tries of the lock (doubling from 1 ms).
const LOCK_POLL: Duration = Duration::from_millis(25);

/// Folders whose lock file could not be used (warned once each).
static NO_FILE_LOCK: Mutex<Option<HashSet<PathBuf>>> = Mutex::new(None);

/// The lock file of the config at `config`: `.<file name>.lock` in its folder.
pub fn lock_path(config: &Path) -> PathBuf {
    let name = config
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "config".into());
    folder_of(config).join(format!(".{name}.lock"))
}

/// The folder of `path` (`.` for a bare name).
fn folder_of(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

/// Another process held the config lock past the wait: nothing was written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockBusy {
    /// The config file.
    pub config: PathBuf,
    /// Its lock file ([`lock_path`]).
    pub lock: PathBuf,
    /// How long this writer waited.
    pub waited: Duration,
}

impl std::fmt::Display for LockBusy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the config file {} was not changed: its lock {} stayed held for {:.1} s by another \
             blue-onyx-prism process writing the config (the service saving a page, or a \
             command such as add-model, train or benchmark --apply). Try again in a moment; a \
             process that holds it stuck releases it when it ends",
            self.config.display(),
            self.lock.display(),
            self.waited.as_secs_f32()
        )
    }
}

impl std::error::Error for LockBusy {}

/// A hold of the config lock ([`lock`]); released on drop.
#[derive(Debug)]
pub struct ConfigLock {
    /// None: going on without a lock (see the module docs).
    file: Option<std::fs::File>,
}

impl ConfigLock {
    /// Whether the file lock is held (false: the write goes on unlocked).
    pub fn is_held(&self) -> bool {
        self.file.is_some()
    }
}

impl Drop for ConfigLock {
    fn drop(&mut self) {
        // Explicitly: a child process spawned now would share the open file until it execs.
        if let Some(f) = self.file.take()
            && let Err(e) = fs4::FileExt::unlock(&f)
        {
            tracing::debug!("releasing the config lock: {e}");
        }
    }
}

/// Take the lock of the config file `config`, waiting at most `wait` for another holder (see
/// the module docs). Errors with [`LockBusy`] when it stays held; a lock file that cannot be
/// used gives an unlocked hold ([`ConfigLock::is_held`] false) and one warning per folder.
pub fn lock(config: &Path, wait: Duration) -> Result<ConfigLock> {
    let path = lock_path(config);
    let dir = folder_of(config);
    let without = |why: String| {
        // A missing folder has no config to protect (the save fails on its own).
        if !dir.is_dir() {
            return ConfigLock { file: None };
        }
        let mut warned = NO_FILE_LOCK.lock_recover();
        if warned
            .get_or_insert_with(HashSet::new)
            .insert(dir.to_path_buf())
        {
            crate::logbuf::early(
                tracing::Level::WARN,
                format!(
                    "the config lock {} {why}, so saves of the config in {} are not \
                     coordinated with other blue-onyx-prism processes: a command editing the \
                     config (add-model, train, benchmark --apply) while the service saves a \
                     page could undo one of the two. Make the folder writable for this account",
                    path.display(),
                    dir.display()
                ),
            );
        }
        ConfigLock { file: None }
    };
    let file = match std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&path)
    {
        Ok(f) => f,
        // Created by another account: a read-only handle locks it as well.
        Err(e) => match std::fs::File::open(&path) {
            Ok(f) => f,
            Err(_) => return Ok(without(format!("cannot be opened ({e})"))),
        },
    };
    let waited = crate::fsx::lock_wait_with(
        &file,
        crate::fsx::LockKind::Exclusive,
        crate::fsx::deadline_after(wait),
        crate::fsx::Pauses::doubling(Duration::from_millis(1), LOCK_POLL),
        || true,
    );
    match waited {
        Ok(crate::fsx::Waited::Held) => Ok(ConfigLock { file: Some(file) }),
        Ok(crate::fsx::Waited::TimedOut | crate::fsx::Waited::Stopped) => {
            Err(anyhow::Error::new(LockBusy {
                config: config.to_path_buf(),
                lock: path,
                waited: wait,
            }))
        }
        Err(e) => Ok(without(format!("cannot be locked ({e})"))),
    }
}

/// What [`edit_file`] does when the config file does not exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Missing {
    /// Edit the default config and write it ([`Config::load_or_default`]).
    Default,
    /// Fail ([`Config::load`]'s error).
    Error,
}

/// What [`edit_file`] did.
#[derive(Debug)]
pub struct Edited<R> {
    /// What the edit returned.
    pub value: R,
    /// The file was written: the edit changed the saved text, or there was no file yet. False:
    /// the file was left untouched (bytes and modification time).
    pub changed: bool,
    /// The config after the edit (normalized), as it is in the file.
    pub config: Config,
}

/// Edit the config file at `path` under its lock ([`lock`], waiting at most [`LOCK_WAIT`]):
/// load it (or the default, see [`Missing`]; a file of a later format is refused and left as it
/// is), run `edit`, normalize, validate when the saved text changed, and save only then or when
/// there is no file yet. An error from any step writes nothing.
pub fn edit_file<R>(
    path: &Path,
    missing: Missing,
    edit: impl FnOnce(&mut Config) -> Result<R>,
) -> Result<Edited<R>> {
    edit_file_within(path, missing, LOCK_WAIT, edit)
}

/// [`edit_file`] waiting at most `wait` for the lock.
pub fn edit_file_within<R>(
    path: &Path,
    missing: Missing,
    wait: Duration,
    edit: impl FnOnce(&mut Config) -> Result<R>,
) -> Result<Edited<R>> {
    let _held = lock(path, wait)?;
    let existed = path.exists();
    let before = match missing {
        Missing::Default => Config::load_or_default(path)?,
        Missing::Error => Config::load(path)?,
    };
    let mut config = before.clone();
    let value = edit(&mut config)?;
    config.normalize();
    let changed = !existed || config.saved_text()? != before.saved_text()?;
    if changed {
        config.validate().with_context(|| {
            format!(
                "the change would leave an invalid value in the config file {}, so it was not \
                 changed",
                path.display()
            )
        })?;
        config.save(path)?;
    }
    Ok(Edited {
        value,
        changed,
        config,
    })
}

#[cfg(test)]
mod tests;
