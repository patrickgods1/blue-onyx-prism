//! The one in-memory config of the service with a revision number and a short change log.
//!
//! Every change goes through [`ConfigStore::update`] (web UI forms, Benchmark apply, Resources
//! "Add to config", the log level, YOLO26 export) or is picked up from the file
//! ([`ConfigStore::check_disk`]: the CLI or an editor changed it) or a restart
//! ([`ConfigStore::adopt`]). Each change bumps the revision and is logged with its source and a
//! summary, which the pages poll through `GET /v1/config`.
//!
//! The store is shared by every registry generation of the process (restarts keep the revision
//! and the log).
//!
//! Readers never wait (RR-Q3): the state readers see (config, revision, generation, change log,
//! file error) is an immutable `Published` value behind an [`ArcSwap`]; [`ConfigStore::read`]
//! and the other readers are one atomic load, and a [`ConfigRef`] is one consistent state. A
//! writer builds the next state beside the current one and publishes it after the file is
//! written, so a request handler reading the config while a save syncs the file to disk gets
//! the previous config at once instead of waiting for the `fsync`.
//!
//! Lock order: readers take no lock. Writers ([`ConfigStore::update`], [`ConfigStore::adopt`],
//! [`ConfigStore::restart_failed`], [`ConfigStore::check_disk`]) serialize on `writer`, the store's
//! in-process lock, held across the external-edit check, the edit, the file write (its `fsync`) and
//! the publish. When a writer also holds `server::AppState::apply_lock` (`save_config`), that lock is taken first:
//! `apply_lock` -> `writer`, never the reverse (nothing done under `writer`, an edit closure
//! included, may take `apply_lock` or call a writer of this store: the mutex is not reentrant).
//! [`ConfigStore::update`] then takes the config file lock ([`crate::config_file::lock`], an
//! fs4 lock on `.<config name>.lock` that the commands editing the file hold too, through
//! [`crate::config_file::edit_file`]), waiting at most [`crate::config_file::STORE_LOCK_WAIT`]
//! (an error naming the lock file after that), and holds it across the external-edit check, the
//! later-format check, the edit and the write, so no command's save lands between
//! the hash and the write and none saves a copy read before this save. The full order is
//! `apply_lock` -> `writer` -> config file lock; nothing under the file lock calls a writer of
//! this store or `edit_file`. [`ConfigStore::check_disk`] only tries `writer` and, like
//! [`ConfigStore::adopt`], takes no file lock (it only reads, and every save is an atomic
//! rename): the polls that call it never queue behind a save.
//!
//! Edits on disk: each generation runs a disk watch ([`spawn_disk_watch`], every
//! [`DISK_POLL`]) that calls `server::sync_config`, which applies a changed file exactly like a
//! Save (live settings swap, per-model reload, runtime-level fields pending until a restart).
//! The pages and `GET /v1/config` sync as well.
//!
//! A file the service cannot use ([`file_error`]: it does not parse or validate, a later version
//! wrote it, or it cannot be read) is not adopted: the running config stays, and the reason is
//! logged once per content and shown (`fileError` and `fileNotice` of `GET /v1/config`, the banner
//! on every page) exactly while the file is like that. Every read judges it ([`look`]), the store's
//! start and a restart included; refused bytes are checked again every time, since a folder they
//! name can come back, but parsed once, so what the parse logs is logged once (`Writer::judge`). A
//! file caught mid-write (in-place rewrite), or one that could not be read, is tried again for
//! [`SETTLE`] before it counts.
//!
//! Bytes are this store's own only when memory holds them: it took them over, or wrote them
//! (`Writer::taken`). Those are not adopted again. Nor is a file a restart failed with
//! (`Writer::failed`), but that one is not the store's own.
//!
//! The one-off flags of the command line ([`Config::one_off_flags`]) stay on in memory until the
//! process ends or an edit through [`ConfigStore::update`] switches them off (`Published::typed`):
//! every config read from the file gets them, in [`look`] and in the runner's reload
//! ([`ConfigStore::typed_flags`]). `Writer::take` gets the file's own flags only, or the next save
//! would write a typed one.
//!
//! Names in the file that are no setting ([`crate::config::unknown_keys`]) keep it from nothing. They
//! are shown exactly while the file on disk has them: every read that finds a usable file sets them
//! (`Writer::unknown`), a save or a deleted file clears them.
//!
//! Everything else that a save replaces is copied first, beside the file ([`crate::json_aside`],
//! `<name>.bad-<time>`): decided from the bytes on disk right before the write, and told on the
//! pages for [`REPLACED_SHOWN`] ([`Replaced`]). No copy, no save; a file of a later format, one that
//! cannot be read, or one that is being written is never replaced ([`NotSaved`]). A save that
//! changes nothing writes nothing.

use crate::config::{Config, UnknownKeys, log_unknown_keys, unknown_keys};
use crate::config_merge::{FieldChange, describe_changes};
use crate::sync::LockExt;
use anyhow::Result;
use arc_swap::ArcSwap;
use serde::Serialize;
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime};

mod file_error;
pub use file_error::{FileError, NotSaved, Problem, Replaced};
pub(crate) use file_error::{judge, without_bom};

/// Changes kept for `GET /v1/config`.
pub const CHANGE_LOG_LEN: usize = 50;

/// Source of changes found in the file.
pub const SOURCE_DISK: &str = "file changed on disk";

/// How often the disk watch looks at the config file (one `stat` when it did not change).
pub const DISK_POLL: std::time::Duration = std::time::Duration::from_secs(2);

/// A file modified this recently that ends before its JSON does may still be being written (an
/// editor truncates and rewrites in place): it is read again on the next poll before being
/// reported. A file that cannot be read is reported once every read failed for this long.
pub const SETTLE: std::time::Duration = std::time::Duration::from_secs(3);

/// How long the pages say where the file is kept that a save replaced ([`Replaced`]).
const REPLACED_SHOWN: std::time::Duration = std::time::Duration::from_secs(10 * 60);

/// Tag of the copy of a replaced config file ([`crate::json_aside`]): `<name>.bad-<time>`.
const ASIDE_TAG: &str = "bad";

/// Run `tick` every `interval` on a thread named `config-watch` until `cancel` is cancelled or
/// `tick` returns false (its state is gone). The thread sleeps the whole interval between ticks
/// and wakes at once on a cancel. The runner passes `server::sync_config` of the
/// generation, so a file edited on disk applies without any page open.
pub fn spawn_disk_watch(
    interval: std::time::Duration,
    cancel: tokio_util::sync::CancellationToken,
    mut tick: impl FnMut() -> bool + Send + 'static,
) -> Option<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name("config-watch".into())
        .spawn(move || {
            // Parked for the whole interval (`sync::nap`): one wake-up per check, and a cancel
            // (of the generation or the whole process) ends the thread at once.
            while crate::sync::nap(interval, &cancel) {
                if !tick() {
                    return;
                }
            }
        })
        .map_err(|e| {
            tracing::warn!(
                "could not start the config file watch ({e}); edits on disk apply when a page \
                 is opened or the service restarts"
            )
        })
        .ok()
}

/// One logged change.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChangeRecord {
    pub revision: u64,
    /// RFC 3339.
    pub time: String,
    /// "config page", "benchmark apply", "file changed on disk", ...
    pub source: String,
    /// "IPcam-general device → openvino:cpu, threshold → 0.35".
    pub summary: String,
    pub fields: Vec<FieldChange>,
    /// Labels of the fields of this change that apply without a restart (live settings, the
    /// default model, the log level; see [`crate::config_merge::applied_live`]).
    pub live: Vec<String>,
}

/// What one `stat` says of the file. `access` is who may read it (mode, owner and group on Unix;
/// constant on Windows, where a changed ACL alone shows at the next save): a file that became
/// unreadable keeps its time stamp and length.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FileStat {
    modified: Option<SystemTime>,
    len: u64,
    access: (u32, u32, u32),
}

/// The file as one read found it, to notice changes made by other processes.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DiskStamp {
    /// None: the file was gone again, or this store wrote it and did not look since.
    stat: Option<FileStat>,
    hash: u64,
}

fn hash_bytes(b: &[u8]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    b.hash(&mut h);
    h.finish()
}

#[cfg(unix)]
fn access(md: &std::fs::Metadata) -> (u32, u32, u32) {
    use std::os::unix::fs::MetadataExt;
    (md.mode(), md.uid(), md.gid())
}

#[cfg(not(unix))]
fn access(_md: &std::fs::Metadata) -> (u32, u32, u32) {
    (0, 0, 0)
}

fn stat(path: &Path) -> Option<FileStat> {
    let md = std::fs::metadata(path).ok()?;
    Some(FileStat {
        modified: md.modified().ok(),
        len: md.len(),
        access: access(&md),
    })
}

/// `bytes` end before the JSON does (empty, or cut off): what a reader sees while an editor
/// rewrites the file in place. Validation errors and other syntax errors are never this.
fn looks_incomplete(bytes: &[u8]) -> bool {
    let bytes = without_bom(bytes);
    bytes.iter().all(u8::is_ascii_whitespace)
        || serde_json::from_slice::<serde::de::IgnoredAny>(bytes)
            .err()
            .is_some_and(|e| e.is_eof())
}

/// What [`look`] found.
enum Look {
    /// Nothing can be said yet: an editor may be writing the file. What is shown stays, and the next
    /// check looks again.
    Unclear,
    Missing,
    /// The system's error. `lasting`: every read failed for [`SETTLE`]; before that the pages do
    /// not show it.
    Unreadable {
        why: String,
        lasting: bool,
    },
    /// `config`: with the flags of the command line; `flags`: the file's own, for [`Writer::take`].
    /// `taken`: the bytes of [`Writer::taken`] or the config of [`Writer::failed`], which are not
    /// adopted. `seeded`: the file has no model, so the config got the default one.
    Usable {
        config: Box<Config>,
        flags: [bool; 2],
        text: String,
        taken: bool,
        seeded: bool,
    },
    /// The bytes of [`Writer::taken`], which would be refused now: something on the disk changed (a
    /// folder they name is gone), not the file.
    TakenBefore,
    /// `same`: the last read found these bytes too.
    Unusable {
        problem: Problem,
        same: bool,
    },
}

/// `bytes`, read when the file's stat was `stat`, are cut off and new: an editor may be writing it.
fn being_written(stat: Option<&FileStat>, bytes: &[u8]) -> bool {
    looks_incomplete(bytes)
        && stat
            .and_then(|s| SystemTime::now().duration_since(s.modified?).ok())
            .is_some_and(|age| age < SETTLE)
}

/// Read, judge ([`Writer::judge`]) and stamp the file at `path`. Without any model it means the
/// default one, and the flags of the command line (`typed`, [`Published::typed`]) are on: both in
/// memory only, since the file is the user's.
fn look(path: &Path, w: &mut Writer, typed: [bool; 2]) -> Look {
    // Before the read: a write in between leaves a stamp the next check does not match.
    let now = stat(path);
    let bytes = match crate::json_aside::read_retrying(path) {
        Ok(Some(bytes)) => bytes,
        Ok(None) => {
            w.unread_since = None;
            w.look_again = true;
            w.unknown = None;
            return Look::Missing;
        }
        Err(e) => {
            w.look_again = true;
            let since = *w.unread_since.get_or_insert_with(Instant::now);
            return Look::Unreadable {
                why: e.to_string(),
                lasting: since.elapsed() >= SETTLE,
            };
        }
    };
    w.unread_since = None;
    if being_written(now.as_ref(), &bytes) {
        w.look_again = true;
        return Look::Unclear;
    }
    let hash = hash_bytes(&bytes);
    let judged = w.judge(&bytes, hash);
    let taken = w.taken == Some(hash);
    if taken {
        // The file a restart failed with is gone: put there again, it is an edit.
        w.failed = None;
    }
    if taken || judged.is_ok() {
        w.unknown = w.parsed.as_ref().and_then(|(_, _, names)| names.clone());
    }
    // Refused bytes may be good at the next check: `validate` looks at the folders they name.
    w.look_again = !taken && matches!(judged, Err(Problem::Refused(_)));
    let same = w.disk.as_ref().is_some_and(|d| d.hash == hash);
    w.disk = Some(DiskStamp { stat: now, hash });
    match judged {
        Ok(mut config) => {
            let seeded = config.seed_default_model();
            let flags = config.one_off_flags();
            config.add_one_off_flags(typed);
            let taken = taken || w.failed.as_deref() == Some(&config);
            if let Some(name) = seeded.as_ref().filter(|_| !taken) {
                let path = path.display();
                tracing::warn!("no model in {path}, so the default one runs: {name}");
            }
            Look::Usable {
                config: Box::new(config),
                flags,
                text: String::from_utf8_lossy(without_bom(&bytes)).into_owned(),
                taken,
                seeded: seeded.is_some(),
            }
        }
        Err(_) if taken => Look::TakenBefore,
        Err(problem) => Look::Unusable { problem, same },
    }
}

/// What readers see: one consistent state, never changed in place; every change publishes a new
/// one ([`ConfigStore::publish`]).
#[derive(Debug, Clone)]
struct Published {
    config: Config,
    /// See [`ConfigRef::seeded`].
    seeded: bool,
    /// The one-off flags of the command line that no edit has switched off since. Each is on in
    /// `config` too. Not in [`Writer`]: a restart reads them without waiting for a save.
    typed: [bool; 2],
    revision: u64,
    generation: u64,
    changes: VecDeque<ChangeRecord>,
    file_error: Option<FileError>,
    /// See [`Writer::unknown`].
    unknown: Option<UnknownKeys>,
    /// The last file a save replaced that was not this store's own, for [`REPLACED_SHOWN`].
    replaced: Option<Replaced>,
    /// +1 per publish: anything a reader sees changed (config, revision, generation, change
    /// log, file error, unknown names, replaced file).
    serial: u64,
}

/// What only writers touch (under [`ConfigStore::writer`]).
#[derive(Debug, Default)]
struct Writer {
    /// The file as this store last read or wrote it.
    disk: Option<DiskStamp>,
    /// The last bytes [`Self::judge`] parsed (their hash), what they hold, and the names in them that
    /// are no setting.
    parsed: Option<(u64, Result<Config, Problem>, Option<UnknownKeys>)>,
    /// The names that are no setting in the file on disk, as [`look`] last found it usable.
    unknown: Option<UnknownKeys>,
    /// The hash of the last bytes this store took over or wrote, which it never adopts again. Bytes
    /// it refused are not in here: they are adopted as soon as they are good.
    taken: Option<u64>,
    /// What a restart failed with, until other bytes are taken or the file holds the taken ones
    /// again: a file that holds it is not adopted, or it would be back, but is not this store's own.
    /// The config, not the file's hash: the file may be half written or unreadable when the restart
    /// ends.
    failed: Option<Box<Config>>,
    /// The one-off flags ([`Config::one_off_flags`]) in the bytes last taken. Until there are any:
    /// those of the start that nobody typed.
    file_flags: [bool; 2],
    /// Read the file at the next check although its `stat` is the stamp's: it was missing,
    /// unreadable, half written or refused.
    look_again: bool,
    /// Since when every read of the file failed.
    unread_since: Option<Instant>,
}

impl Writer {
    /// The bytes last read or written are this store's; `flags`: the one-off flags in them.
    fn take(&mut self, flags: [bool; 2]) {
        self.taken = self.disk.as_ref().map(|d| d.hash);
        self.failed = None;
        self.file_flags = flags;
    }

    /// [`judge`] on `bytes` with this hash. The same bytes are parsed once, however often they are
    /// checked, or every check of a refused file would log the parse's warnings again.
    fn judge(&mut self, bytes: &[u8], hash: u64) -> Result<Config, Problem> {
        let (parsed, unknown) = match self.parsed.take() {
            Some((of, parsed, unknown)) if of == hash => (parsed, unknown),
            _ => match file_error::parse(bytes) {
                Ok((config, text)) => (Ok(config), unknown_keys(text)),
                Err(problem) => (Err(problem), None),
            },
        };
        let config = self.parsed.insert((hash, parsed, unknown)).1.clone()?;
        file_error::validate(&config)?;
        Ok(config)
    }
}

/// How a restart that adopts a config went ([`ConfigStore::adopt`]).
#[derive(Debug)]
pub enum Restarted {
    /// It runs what the config file held when it began.
    Reloaded,
    /// It failed with this config, and the previous one runs.
    Restored(Box<Config>),
}

impl Restarted {
    /// The source its change is logged under.
    fn source(&self) -> &'static str {
        match self {
            Self::Reloaded => "restart (config file reloaded)",
            Self::Restored(_) => "restart failed: previous config restored",
        }
    }
}

/// Read access to the current config: a shared handle on one published state, so it never
/// blocks a writer, a writer never blocks it, and it can be held across an `.await`. It derefs
/// to the [`Config`]; the store state it was taken from is read with the associated functions
/// ([`ConfigRef::revision`], ...), named like `Arc::ptr_eq` so none shadows a `Config` item.
pub struct ConfigRef(Arc<Published>);

impl std::fmt::Debug for ConfigRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ConfigRef").field(&self.0.config).finish()
    }
}

impl std::ops::Deref for ConfigRef {
    type Target = Config;
    fn deref(&self) -> &Config {
        &self.0.config
    }
}

impl ConfigRef {
    /// Revision of this config.
    pub fn revision(this: &Self) -> u64 {
        this.0.revision
    }

    /// Registry generation when this was published.
    pub fn generation(this: &Self) -> u64 {
        this.0.generation
    }

    /// Publish counter: equal for two handles exactly when they hold the same published state
    /// (config, revision, generation, change log, file error, unknown names, replaced file), so a
    /// cache keyed by it is never stale.
    pub fn serial(this: &Self) -> u64 {
        this.0.serial
    }

    /// The last `n` changes, oldest first.
    pub fn changes(this: &Self, n: usize) -> Vec<ChangeRecord> {
        let skip = this.0.changes.len().saturating_sub(n);
        this.0.changes.iter().skip(skip).cloned().collect()
    }

    /// The config has the default model because the file it came from has none: nobody chose it, so
    /// it is not downloaded with `auto_download` off. Until an edit changes the models. An edit that
    /// takes the last one away leaves none, not this one; it is seeded when the file is read next.
    pub fn seeded(this: &Self) -> bool {
        this.0.seeded
    }

    /// Why the file on disk cannot be used, if so.
    pub fn file_error(this: &Self) -> Option<&FileError> {
        this.0.file_error.as_ref()
    }

    /// The names in the file on disk that are no setting, if there are any.
    pub fn unknown(this: &Self) -> Option<&UnknownKeys> {
        this.0.unknown.as_ref()
    }

    /// The file a save replaced lately, if it was not the store's own.
    pub fn replaced(this: &Self) -> Option<&Replaced> {
        this.0.replaced.as_ref()
    }
}

/// Outcome of [`ConfigStore::update`].
#[derive(Debug)]
pub struct Updated<R> {
    /// What the edit returned.
    pub value: R,
    /// Revision after the update.
    pub revision: u64,
    /// The config changed (and the revision was bumped).
    pub changed: bool,
    /// The config before the edit.
    pub before: Config,
    /// The logged change, when something changed.
    pub record: Option<ChangeRecord>,
    /// The file this save replaced, when it was not the store's own.
    pub kept: Option<Replaced>,
}

/// Test hook: runs inside [`ConfigStore::update`] with `writer` held, right where the file is
/// written and synced to disk (the first of `write_hooks` before that, the second after it).
#[cfg(test)]
pub(crate) type WriteHook = Arc<dyn Fn() + Send + Sync>;

pub struct ConfigStore {
    path: PathBuf,
    /// Process start in Unix milliseconds: revisions restart at 1 in a new process.
    epoch: u64,
    /// What readers see (replaced whole, only with `writer` held).
    current: ArcSwap<Published>,
    /// Serializes the writers (see the module doc for the lock order).
    writer: Mutex<Writer>,
    /// How long [`Self::update`] waits for another process's hold of the config file lock
    /// ([`crate::config_file::STORE_LOCK_WAIT`]).
    file_wait: std::time::Duration,
    #[cfg(test)]
    write_hooks: Mutex<[Option<WriteHook>; 2]>,
}

impl std::fmt::Debug for ConfigStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConfigStore")
            .field("path", &self.path)
            .field("epoch", &self.epoch)
            .finish_non_exhaustive()
    }
}

/// Make the process-wide decode ceiling follow a config change (`max_image_pixels` applies at
/// once). Only set when the value changed, so unrelated saves never touch the global.
fn apply_max_pixels(before: &Config, after: &Config) {
    if before.max_image_pixels != after.max_image_pixels {
        crate::image::set_max_pixels(after.max_image_pixels);
    }
}

impl ConfigStore {
    /// A store holding `config` (normalized, see [`Config::normalize`]) for the file at `path`.
    pub fn new(config: Config, path: PathBuf) -> Self {
        Self::with_typed(config, path, [false; 2])
    }

    /// [`Self::new`] for a run with these one-off flags on its command line ([`Config::one_off_flags`]),
    /// on in `config` too.
    pub fn with_typed(mut config: Config, path: PathBuf, typed: [bool; 2]) -> Self {
        config.normalize();
        let [cpu, image] = config.one_off_flags();
        let mut writer = Writer {
            file_flags: [cpu && !typed[0], image && !typed[1]],
            ..Writer::default()
        };
        // Stamped, so the file the config came from is not adopted over it (it lacks the command
        // line's options); judged, because it may have changed since it was loaded.
        let file_error = match look(&path, &mut writer, typed) {
            Look::Usable { flags, .. } => {
                writer.take(flags);
                None
            }
            Look::Unusable { problem, .. } => Some(FileError::new(&path, problem)),
            // No read of it failed for long yet, and nothing was taken before.
            Look::Unclear | Look::Missing | Look::Unreadable { .. } | Look::TakenBefore => None,
        };
        if let Some(e) = &file_error {
            tracing::warn!("{}", e.message());
        }
        // The start's load said them, unless the file changed since.
        log_unknown_keys(&path, writer.unknown.as_ref());
        let epoch = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .ok()
            .and_then(|d| u64::try_from(d.as_millis()).ok())
            .unwrap_or(0);
        Self {
            path,
            epoch,
            current: ArcSwap::from_pointee(Published {
                config,
                // The start applies nothing, and what comes after it sets this.
                seeded: false,
                typed,
                revision: 1,
                generation: 1,
                changes: VecDeque::new(),
                file_error,
                unknown: writer.unknown.clone(),
                replaced: None,
                serial: 1,
            }),
            writer: Mutex::new(writer),
            file_wait: crate::config_file::STORE_LOCK_WAIT,
            #[cfg(test)]
            write_hooks: Mutex::default(),
        }
    }

    /// Run `hook` inside every later [`Self::update`] that writes the file, with the writer lock
    /// held, just before the write and its `fsync` (None removes it).
    #[cfg(test)]
    pub(crate) fn set_write_hook(&self, hook: Option<WriteHook>) {
        self.write_hooks.lock_recover()[0] = hook;
    }

    #[cfg(test)]
    fn run_write_hook(&self, which: usize) {
        let hook = self.write_hooks.lock_recover()[which].clone();
        if let Some(h) = hook {
            h();
        }
    }

    #[cfg(not(test))]
    fn run_write_hook(&self, _which: usize) {}

    /// What an edit from `before` to `new` writes: `new`, but a one-off flag of this run
    /// ([`Config::one_off_flags`]) stays in memory, or any save from a page would make it
    /// permanent. An edit that changes such a flag is a real change and is written, and one that is
    /// off in memory is off in the file. The file's own flags are those of the bytes last taken: a
    /// file that is refused, or gone, says nothing true about them.
    fn for_the_file(w: &Writer, before: &Config, new: &Config) -> Config {
        let mut out = new.clone();
        let mut flags = w.file_flags;
        let edits = before.one_off_flags().into_iter().zip(new.one_off_flags());
        for (flag, (was, now)) in flags.iter_mut().zip(edits) {
            *flag = now && (*flag || was != now);
        }
        out.set_one_off_flags(flags);
        out
    }

    /// Publish the current state changed by `edit` (a copy: readers holding the old one keep
    /// it). `_held` proves the caller holds `writer`, so no two publishes race.
    fn publish<R>(&self, _held: &Writer, edit: impl FnOnce(&mut Published) -> R) -> R {
        let mut next = Published::clone(&self.current.load());
        let out = edit(&mut next);
        next.serial += 1;
        self.current.store(Arc::new(next));
        out
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The current config. Never waits, also not while a save writes the file; the handle is
    /// one consistent state (see [`ConfigRef`]).
    pub fn read(&self) -> ConfigRef {
        ConfigRef(self.current.load_full())
    }

    /// Revision and a copy of the config, consistent with each other.
    pub fn snapshot(&self) -> (u64, Config) {
        let g = self.current.load();
        (g.revision, g.config.clone())
    }

    pub fn revision(&self) -> u64 {
        self.current.load().revision
    }

    /// The one-off flags of the command line that are still on: a config read from the file runs with
    /// them ([`Config::add_one_off_flags`]).
    pub fn typed_flags(&self) -> [bool; 2] {
        self.current.load().typed
    }

    /// Registry generation (1 for the first, +1 per restart).
    pub fn generation(&self) -> u64 {
        self.current.load().generation
    }

    /// The last `n` changes, oldest first.
    pub fn changes(&self, n: usize) -> Vec<ChangeRecord> {
        ConfigRef::changes(&self.read(), n)
    }

    /// Why the file on disk cannot be used (it is not valid JSON, ...), if so: the log's words
    /// ([`ConfigRef::file_error`] has the pages' too).
    pub fn file_error(&self) -> Option<String> {
        ConfigRef::file_error(&self.read()).map(FileError::message)
    }

    /// Show `error` (None: the file can be used, or there is none). Logged once per content.
    fn show_file_error(&self, w: &Writer, error: Option<FileError>, same_content: bool) {
        let shown = self.current.load().file_error == error;
        if let Some(e) = &error
            && !(shown && same_content)
        {
            tracing::warn!("{}", e.message());
        }
        if !shown {
            self.publish(w, |p| p.file_error = error);
        }
    }

    /// Show and log the names that are no setting in the file as it is now ([`Writer::unknown`]).
    fn show_unknown(&self, w: &Writer) {
        if self.current.load().unknown != w.unknown {
            log_unknown_keys(&self.path, w.unknown.as_ref());
            self.publish(w, |p| p.unknown.clone_from(&w.unknown));
        }
    }

    /// Bump the revision and log the change from `before` to `p.config`, if any.
    fn record(p: &mut Published, source: &str, before: &Config) -> Option<ChangeRecord> {
        if *before == p.config {
            return None;
        }
        p.revision += 1;
        let (fields, summary) = describe_changes(before, &p.config);
        let rec = ChangeRecord {
            revision: p.revision,
            time: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
            source: source.to_string(),
            summary,
            live: crate::config_merge::applied_live(&fields),
            fields,
        };
        p.changes.push_back(rec.clone());
        while p.changes.len() > CHANGE_LOG_LEN {
            p.changes.pop_front();
        }
        Some(rec)
    }

    /// Read and hash the file (`w` is the held writer lock), adopt it when another process changed it
    /// and publish what that changed. An edit within the same mtime tick (1-2 s on FAT/exFAT, some SMB
    /// and bind mounts, HFS+) that keeps the length (`4000` -> `4001`) is only seen by reading it
    /// (CO-08).
    ///
    /// After it, the file error is there exactly when the file cannot be used. `Err`: a save must not
    /// go over the file, also after a read that failed only now, which the pages do not show yet.
    fn sync_disk(&self, w: &mut Writer) -> std::result::Result<Option<ChangeRecord>, NotSaved> {
        let cur = self.current.load_full();
        let found = look(&self.path, w, cur.typed);
        // Here, for every way out below: a misspelled name mostly changes nothing in the config.
        self.show_unknown(w);
        let (config, flags, text, seeded) = match found {
            Look::Unclear => {
                tracing::debug!(
                    "config file {} changed but does not read yet; reading it again shortly",
                    self.path.display()
                );
                return Err(NotSaved::being_written());
            }
            Look::Missing | Look::TakenBefore | Look::Usable { taken: true, .. } => {
                self.show_file_error(w, None, true);
                return Ok(None);
            }
            Look::Unreadable { why, lasting } => {
                let error = FileError::new(&self.path, Problem::Unreadable(why));
                let refusal = error.not_saved();
                if lasting {
                    self.show_file_error(w, Some(error), true);
                }
                return refusal.map_or(Ok(None), Err);
            }
            Look::Unusable { problem, same } => {
                let error = FileError::new(&self.path, problem);
                let refusal = error.not_saved();
                self.show_file_error(w, Some(error), same);
                return refusal.map_or(Ok(None), Err);
            }
            Look::Usable {
                config,
                flags,
                text,
                seeded,
                ..
            } => (config, flags, text, seeded),
        };
        w.take(flags);
        // An older format put on disk meanwhile (a restored backup): its moves are logged as at a
        // start; the next save writes them.
        crate::config::log_format_moves(&self.path, &text);
        if *config == cur.config {
            self.show_file_error(w, None, true);
            if seeded != cur.seeded {
                self.publish(w, |p| p.seeded = seeded);
            }
            return Ok(None);
        }
        apply_max_pixels(&cur.config, &config);
        let rec = self.publish(w, |p| {
            p.file_error = None;
            p.seeded = seeded;
            let before = std::mem::replace(&mut p.config, *config);
            Self::record(p, SOURCE_DISK, &before)
        });
        if let Some(r) = &rec {
            tracing::info!(
                revision = r.revision,
                "config file changed on disk ({}): {}",
                self.path.display(),
                r.summary
            );
        }
        Ok(rec)
    }

    /// The last step before a save writes the file: when what is there now is not this store's own,
    /// keep a copy beside it ([`crate::json_aside`], tag [`ASIDE_TAG`], once per content, readable
    /// by this account alone): a file the service cannot use, one a restart failed with, or an edit
    /// that landed since the save's first look. A copy, not a move: a crash before the save must not
    /// leave the service without a config file. An error ([`NotSaved`]) means the save must not go
    /// on: no copy could be kept, or the file must not be replaced at all.
    fn keep_replaced(&self, w: &mut Writer) -> Result<Option<Replaced>> {
        let now = stat(&self.path);
        let (bytes, problem) = match crate::json_aside::read_retrying(&self.path) {
            Ok(None) => return Ok(None),
            Ok(Some(bytes)) if w.taken == Some(hash_bytes(&bytes)) => return Ok(None),
            Ok(Some(bytes)) if being_written(now.as_ref(), &bytes) => {
                return Err(NotSaved::being_written().into());
            }
            Ok(Some(bytes)) => {
                let problem = w.judge(&bytes, hash_bytes(&bytes)).err();
                (bytes, problem)
            }
            Err(e) => (Vec::new(), Some(Problem::Unreadable(e.to_string()))),
        };
        let error = problem.map(|p| FileError::new(&self.path, p));
        if let Some(refusal) = error.as_ref().and_then(FileError::not_saved) {
            return Err(refusal.into());
        }
        let opts = crate::fsx::Options {
            private: true,
            ..crate::fsx::Options::default()
        };
        match crate::json_aside::keep_copy_with(&self.path, &bytes, ASIDE_TAG, &opts) {
            Ok((copy, _)) => Ok(Some(Replaced {
                copy,
                usable: error.is_none(),
                until: Instant::now() + REPLACED_SHOWN,
            })),
            Err(e) => Err(NotSaved::no_copy(&self.path, error.as_ref(), &e).into()),
        }
    }

    /// Pick up changes other processes made to the file (cheap when it did not change: one
    /// `stat`; an edit that keeps both the length and the mtime tick is only seen by the next
    /// [`Self::update`], which always hashes). Returns the logged change.
    ///
    /// Never waits for a writer: while one holds the lock (a save writing the file) this
    /// returns None at once. That writer hashes the file itself before it writes, and the next
    /// poll (the disk watch, a page) looks again.
    pub fn check_disk(&self) -> Option<ChangeRecord> {
        let mut w = self.writer.try_lock_recover()?;
        let replaced = self.current.load().replaced.clone();
        if replaced.is_some_and(|r| Instant::now() >= r.until) {
            self.publish(&w, |p| p.replaced = None);
        }
        if !w.look_again
            && let Some(seen) = w.disk.as_ref().and_then(|d| d.stat.as_ref())
            && stat(&self.path).as_ref() == Some(seen)
        {
            return None;
        }
        self.sync_disk(&mut w).ok().flatten()
    }

    /// Apply `edit` to a copy of the current config (after picking up external file changes),
    /// write the file and make it current. The revision is bumped and the change logged when
    /// the config changed; the file is written when it changed or does not exist yet. On error
    /// the config stays (a change picked up from the file before the edit is kept).
    ///
    /// Readers keep the previous config until the file is written; `edit` runs
    /// with the writer lock held (see the module doc).
    pub fn update<R>(
        &self,
        source: &str,
        edit: impl FnOnce(&mut Config) -> Result<R>,
    ) -> Result<Updated<R>> {
        let mut w = self.writer.lock_recover();
        // The file lock of every config writer (QA-016), held to the end of the save: a command
        // editing the file (add-model, train, benchmark --apply) saves before the hash below or
        // after this save, never inside it.
        let _file = crate::config_file::lock(&self.path, self.file_wait)?;
        // Always hash here (rare, and about to overwrite the file): the stat-only shortcut of
        // the poll can miss an external edit, which this write would then destroy.
        // Refused here already when the file must not be replaced; the copy of one that may be is
        // kept right before the write.
        self.sync_disk(&mut w)?;
        let cur = self.current.load_full();
        let before = cur.config.clone();
        let mut new = before.clone();
        let value = edit(&mut new)?;
        new.normalize();
        let changed = new != before;
        if changed {
            new.validate()?;
        }
        let wrote = changed || !self.path.exists();
        let mut kept = None;
        if wrote {
            self.run_write_hook(0);
            kept = self.keep_replaced(&mut w)?;
            let file = Self::for_the_file(&w, &before, &new);
            file.save(&self.path)?;
            self.run_write_hook(1);
            // What was written, not what is there by now: that may be an edit already. Without a
            // `stat` the next check reads the file.
            w.disk = Some(DiskStamp {
                stat: None,
                hash: hash_bytes(file.saved_text()?.as_bytes()),
            });
            w.take(file.one_off_flags());
            w.unknown = None;
        }
        let told = cur.file_error.is_some() || kept.is_some();
        let (revision, record) = if changed || (wrote && told) {
            apply_max_pixels(&before, &new);
            self.publish(&w, |p| {
                if wrote {
                    p.file_error = None;
                }
                if kept.is_some() {
                    p.replaced.clone_from(&kept);
                }
                p.seeded &= new.models == before.models;
                // Switched off on a page: from now on the file says what it is.
                for (typed, on) in p.typed.iter_mut().zip(new.one_off_flags()) {
                    *typed &= on;
                }
                p.config = new;
                let rec = Self::record(p, source, &before);
                (p.revision, rec)
            })
        } else {
            (cur.revision, None)
        };
        self.show_unknown(&w);
        drop(w);
        if let Some(r) = &kept {
            tracing::warn!(source, "{}", r.line());
        }
        if let Some(r) = &record {
            tracing::info!(
                revision = r.revision,
                source,
                "config changed: {}",
                r.summary
            );
        }
        Ok(Updated {
            value,
            revision,
            changed,
            before,
            record,
            kept,
        })
    }

    /// A restart failed with `config`, and the previous one loads again: until [`Self::adopt`] says how
    /// that went, a check does not take the file over for holding it. None: it was not to blame after
    /// all, so the next check looks at the file.
    pub(crate) fn restart_failed(&self, config: Option<&Config>) {
        let mut w = self.writer.lock_recover();
        w.failed = config.cloned().map(Box::new);
        w.look_again = true;
    }

    /// Start a new registry generation, with the config a restart brought, if any (the reloaded file,
    /// or the previous config when the restart failed). The in-memory config becomes that one when
    /// the revision is still `based_on` (the revision the generation's config was read at); a
    /// difference is logged under [`Restarted::source`]. A config saved while the generation was
    /// being built (a newer revision) is kept: the runner applies it to the new generation.
    pub fn adopt(
        &self,
        restarted: Option<(Config, Restarted)>,
        based_on: u64,
    ) -> Option<ChangeRecord> {
        let mut w = self.writer.lock_recover();
        let (revision, typed) = {
            let cur = self.current.load();
            (cur.revision, cur.typed)
        };
        let Some((mut config, how)) = restarted else {
            self.publish(&w, |p| p.generation += 1);
            return None;
        };
        let source = how.source();
        if revision != based_on {
            tracing::info!(
                revision,
                based_on,
                "the config was saved while the server restarted; keeping the saved config ({source} not adopted)"
            );
            self.publish(&w, |p| p.generation += 1);
            return None;
        }
        config.normalize();
        if config != self.current.load().config {
            // What was taken before no longer runs: put back, it is an edit too.
            w.taken = None;
        }
        // The same config when the restart did not get to the file (one it could not use): a file
        // that holds what runs is this store's own.
        if let Restarted::Restored(failed) = how
            && *failed != config
        {
            w.failed = Some(failed);
        }
        // Whether the file has no model, when `config` is what it holds.
        let mut from_the_file = None;
        let found = look(&self.path, &mut w, typed);
        self.show_unknown(&w);
        match found {
            // An editor or a failing read: the next check says more.
            Look::Unclear | Look::Unreadable { lasting: false, .. } => {}
            Look::Missing | Look::TakenBefore => self.show_file_error(&w, None, true),
            Look::Usable {
                config: file,
                flags,
                seeded,
                ..
            } => {
                self.show_file_error(&w, None, true);
                // Else the next check looks: a file edited while the restart ran is an edit like any
                // other.
                if config == *file {
                    w.take(flags);
                    from_the_file = Some(seeded);
                } else {
                    w.look_again = true;
                }
            }
            Look::Unreadable { why, lasting: true } => {
                let error = FileError::new(&self.path, Problem::Unreadable(why));
                self.show_file_error(&w, Some(error), true);
            }
            Look::Unusable { problem, same } => {
                self.show_file_error(&w, Some(FileError::new(&self.path, problem)), same);
            }
        }
        self.publish(&w, |p| {
            p.generation += 1;
            p.seeded = from_the_file.unwrap_or(p.seeded && config.models == p.config.models);
            let before = std::mem::replace(&mut p.config, config);
            Self::record(p, source, &before)
        })
    }
}

#[cfg(test)]
mod tests;
