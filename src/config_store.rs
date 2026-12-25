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
//! Everything else that a save replaces is copied first, beside the file ([`crate::json_aside`],
//! `<name>.bad-<time>`): decided from the bytes on disk right before the write, and told on the
//! pages for [`REPLACED_SHOWN`] ([`Replaced`]). No copy, no save; a file of a later format, one that
//! cannot be read, or one that is being written is never replaced ([`NotSaved`]). A save that
//! changes nothing writes nothing.

use crate::config::Config;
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
    /// The last file a save replaced that was not this store's own, for [`REPLACED_SHOWN`].
    replaced: Option<Replaced>,
    /// +1 per publish: anything a reader sees changed (config, revision, generation, change
    /// log, file error, replaced file).
    serial: u64,
}

/// What only writers touch (under [`ConfigStore::writer`]).
#[derive(Debug, Default)]
struct Writer {
    /// The file as this store last read or wrote it.
    disk: Option<DiskStamp>,
    /// The last bytes [`Self::judge`] parsed (their hash), and what they hold.
    parsed: Option<(u64, Result<Config, Problem>)>,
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
        let parsed = match self.parsed.take() {
            Some((of, parsed)) if of == hash => parsed,
            _ => file_error::parse(bytes).map(|(config, _)| config),
        };
        let config = self.parsed.insert((hash, parsed)).1.clone()?;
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
    /// (config, revision, generation, change log, file error, replaced file), so a cache keyed by it
    /// is never stale.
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
        let (config, flags, text, seeded) = match look(&self.path, w, cur.typed) {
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
        match look(&self.path, &mut w, typed) {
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
mod tests {
    use super::*;
    use crate::config::ModelConfig;

    /// `cfg.json` in a new temporary folder, removed with the guard.
    struct Tmp(PathBuf);

    impl std::ops::Deref for Tmp {
        type Target = PathBuf;
        fn deref(&self) -> &PathBuf {
            &self.0
        }
    }

    impl AsRef<Path> for Tmp {
        fn as_ref(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Tmp {
        fn drop(&mut self) {
            if let Some(d) = self.0.parent() {
                let _ = std::fs::remove_dir_all(d);
            }
        }
    }

    fn tmp() -> Tmp {
        let d = std::env::temp_dir().join(format!("bo_store_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&d).unwrap();
        Tmp(d.join("cfg.json"))
    }

    fn cfg() -> Config {
        Config {
            models: vec![ModelConfig {
                name: Some("IPcam-general".into()),
                path: "models/IPcam-general.onnx".into(),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    /// How long a test waits for a step another thread must reach (never a sleep: a timeout
    /// only turns a hang into a failure).
    const STEP: std::time::Duration = std::time::Duration::from_secs(20);

    /// A write hook that parks the writing thread inside the file write until released:
    /// `entered` receives one message per write that reached the hook.
    struct Park {
        entered: std::sync::mpsc::Receiver<()>,
        release: std::sync::mpsc::Sender<()>,
    }

    fn park(s: &ConfigStore) -> Park {
        let (entered_tx, entered) = std::sync::mpsc::channel();
        let (release, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = Mutex::new(release_rx);
        s.set_write_hook(Some(Arc::new(move || {
            entered_tx.send(()).unwrap();
            release_rx
                .lock_recover()
                .recv_timeout(STEP)
                .expect("released");
        })));
        Park { entered, release }
    }

    /// RR-Q3: while a save is inside its file write (`fsync` included), with the writer lock
    /// held, every reader answers at once with the previous config, and the poll's disk check
    /// does not queue behind the writer. Once the save returns, readers see the new config.
    #[test]
    fn readers_are_not_blocked_while_a_save_writes() {
        let path = tmp();
        let s = Arc::new(ConfigStore::new(cfg(), path.clone()));
        s.update("test", |_| Ok(())).unwrap();
        let p = park(&s);
        let writer = {
            let s = s.clone();
            std::thread::spawn(move || {
                s.update("config page", |c| {
                    c.port = 4000;
                    Ok(())
                })
                .unwrap()
            })
        };
        p.entered
            .recv_timeout(STEP)
            .expect("the save reached its write");
        // The writer is parked in the write, holding the lock.
        assert!(
            s.writer.try_lock().is_err(),
            "writer lock held across the write"
        );
        let (done_tx, done) = std::sync::mpsc::channel();
        let reader = {
            let s = s.clone();
            std::thread::spawn(move || {
                let r = s.read();
                let seen = (
                    r.port,
                    ConfigRef::revision(&r),
                    s.snapshot().0,
                    s.revision(),
                    s.generation(),
                    s.changes(10).len(),
                    s.file_error(),
                    s.check_disk().is_none(),
                );
                done_tx.send(seen).unwrap();
            })
        };
        let seen = done
            .recv_timeout(STEP)
            .expect("a reader waited for the save's write");
        assert_eq!(
            seen,
            (crate::DEFAULT_PORT, 1, 1, 1, 1, 0, None, true),
            "readers see the previous config while the save writes"
        );
        reader.join().unwrap();
        p.release.send(()).unwrap();
        let up = writer.join().unwrap();
        assert_eq!(up.revision, 2);
        let r = s.read();
        assert_eq!((r.port, ConfigRef::revision(&r)), (4000, 2));
        assert_eq!(Config::load(&path).unwrap().port, 4000);
        // A handle taken before the save still holds the old state, consistently.
        drop(r);
    }

    /// Saves still serialize: a second save that starts while the first is inside its write
    /// runs its edit only after the first published, so it starts from the first's result and
    /// neither edit is lost.
    #[test]
    fn concurrent_saves_serialize() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let path = tmp();
        let s = Arc::new(ConfigStore::new(cfg(), path.clone()));
        s.update("test", |_| Ok(())).unwrap();
        let p = park(&s);
        let first = {
            let s = s.clone();
            std::thread::spawn(move || {
                s.update("first", |c| {
                    c.port = 4000;
                    Ok(())
                })
                .unwrap()
            })
        };
        p.entered
            .recv_timeout(STEP)
            .expect("the first save reached its write");
        let released = Arc::new(AtomicBool::new(false));
        let (started_tx, started) = std::sync::mpsc::channel();
        let second = {
            let (s, released) = (s.clone(), released.clone());
            std::thread::spawn(move || {
                started_tx.send(()).unwrap();
                s.update("second", |c| {
                    // Runs only once the first save let go of the writer lock.
                    assert!(
                        released.load(Ordering::SeqCst),
                        "edit ran during another save"
                    );
                    assert_eq!(c.port, 4000, "the edit starts from the first save");
                    c.nms_iou = 0.45;
                    Ok(())
                })
                .unwrap()
            })
        };
        started.recv_timeout(STEP).unwrap();
        // The second save cannot have taken the lock: the first still holds it.
        assert!(s.writer.try_lock().is_err());
        assert!(p.entered.try_recv().is_err(), "two saves inside the write");
        released.store(true, Ordering::SeqCst);
        p.release.send(()).unwrap();
        assert_eq!(first.join().unwrap().revision, 2);
        p.entered
            .recv_timeout(STEP)
            .expect("the second save writes after");
        p.release.send(()).unwrap();
        assert_eq!(second.join().unwrap().revision, 3);
        let on_disk = Config::load(&path).unwrap();
        assert_eq!((on_disk.port, on_disk.nms_iou), (4000, 0.45));
        let sources: Vec<String> = s.changes(10).into_iter().map(|c| c.source).collect();
        assert_eq!(sources, ["first", "second"]);
    }

    /// A file a later version wrote (a higher `format`) is never overwritten by a save of this one.
    #[test]
    fn a_save_never_writes_over_a_config_of_a_later_format() {
        let path = tmp();
        let s = Arc::new(ConfigStore::new(cfg(), path.clone()));
        s.update("test", |_| Ok(())).unwrap();
        // A later version wrote the file while this one runs.
        let later = std::fs::read_to_string(&path).unwrap().replacen(
            &format!("\"format\": {}", crate::config::CONFIG_FORMAT),
            "\"format\": 9",
            1,
        );
        assert!(later.contains("\"format\": 9"), "{later}");
        std::fs::write(&path, &later).unwrap();
        let err = s
            .update("config page", |c| {
                c.port = 4322;
                Ok(())
            })
            .unwrap_err();
        assert!(format!("{err:#}").contains("later version"), "{err:#}");
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            later,
            "left as it is"
        );
        assert_ne!(s.read().port, 4322, "not applied either");
    }

    /// The external-edit check still runs under the writer lock before every save: an edit on
    /// disk is adopted before the save writes (never overwritten), and a file that does not
    /// validate is refused, reported to readers, and replaced by the save with the running
    /// config. A disk check while a save writes leaves the file to that save.
    #[test]
    fn saves_still_check_the_file_first() {
        let path = tmp();
        let s = Arc::new(ConfigStore::new(cfg(), path.clone()));
        s.update("test", |_| Ok(())).unwrap();
        let serial = ConfigRef::serial(&s.read());
        // An editor sets the port; a save of another field keeps it.
        let mut other = Config::load(&path).unwrap();
        other.port = 4321;
        other.save(&path).unwrap();
        s.update("config page", |c| {
            c.nms_iou = 0.45;
            Ok(())
        })
        .unwrap();
        let now = Config::load(&path).unwrap();
        assert_eq!((now.port, now.nms_iou), (4321, 0.45));
        assert!(ConfigRef::serial(&s.read()) > serial);
        // A value out of range on disk: refused, readers see why, the config stays.
        let text = std::fs::read_to_string(&path).unwrap().replace(
            "\"worker_queue_size\": 0",
            "\"worker_queue_size\": 1000000000",
        );
        std::fs::write(&path, text).unwrap();
        assert!(s.check_disk().is_none());
        let err = ConfigRef::file_error(&s.read())
            .map(FileError::message)
            .expect("refusal published");
        assert!(err.contains("worker_queue_size"), "{err}");
        assert_eq!(s.read().worker_queue_size, 0);
        // The next save writes the running config over the broken file and clears the error.
        s.update("config page", |c| {
            c.port = 4322;
            Ok(())
        })
        .unwrap();
        assert_eq!(s.file_error(), None);
        let now = Config::load(&path).unwrap();
        assert_eq!((now.port, now.worker_queue_size), (4322, 0));
        // A file edit seen by a poll during a save: the poll leaves it to the save, which
        // hashes the file first, so the edit made before the save's write survives it.
        let mut other = Config::load(&path).unwrap();
        other.nms_iou = 0.4;
        other.save(&path).unwrap();
        let p = park(&s);
        let writer = {
            let s = s.clone();
            std::thread::spawn(move || {
                s.update("config page", |c| {
                    c.port = 4323;
                    Ok(())
                })
                .unwrap()
            })
        };
        p.entered.recv_timeout(STEP).unwrap();
        assert!(s.check_disk().is_none(), "a poll never waits for the save");
        p.release.send(()).unwrap();
        writer.join().unwrap();
        let now = Config::load(&path).unwrap();
        assert_eq!((now.port, now.nms_iou), (4323, 0.4));
        let sources: Vec<String> = s.changes(10).into_iter().map(|c| c.source).collect();
        assert_eq!(
            sources,
            [
                SOURCE_DISK,
                "config page",
                "config page",
                SOURCE_DISK,
                "config page"
            ]
        );
    }

    /// QA-013 (the lost update of QA-016): a command saving the file (here
    /// [`crate::config_file::edit_file`] adding a model, as `add-model` does) while a page save
    /// is between its hash of the file and its write. Before the file lock the command's save
    /// landed inside that window and the page save wrote over it; now the command waits for the
    /// page save and edits its result, so the file and the store keep both changes. The 500 ms
    /// wait only decides the order (it can never fail the test after the fix).
    #[test]
    fn a_save_by_another_process_during_a_ui_save_is_kept() {
        let path = tmp();
        let s = Arc::new(ConfigStore::new(cfg(), path.clone()));
        s.update("test", |_| Ok(())).unwrap();
        let p = park(&s);
        let page = {
            let s = s.clone();
            std::thread::spawn(move || {
                s.update("config page", |c| {
                    c.port = 4000;
                    Ok(())
                })
                .unwrap()
            })
        };
        p.entered
            .recv_timeout(STEP)
            .expect("the page save reached its write");
        let (done_tx, done) = std::sync::mpsc::channel();
        let command = {
            let path = path.clone();
            std::thread::spawn(move || {
                let r = crate::config_file::edit_file(
                    &path,
                    crate::config_file::Missing::Default,
                    |c| {
                        c.models.push(ModelConfig {
                            name: Some("added-by-command".into()),
                            path: "models/added-by-command.onnx".into(),
                            ..Default::default()
                        });
                        Ok(())
                    },
                );
                done_tx.send(()).unwrap();
                r.unwrap()
            })
        };
        let _ = done.recv_timeout(std::time::Duration::from_millis(500));
        p.release.send(()).unwrap();
        page.join().unwrap();
        assert!(command.join().unwrap().changed);
        let names = |c: &Config| -> Vec<String> {
            c.models.iter().map(ModelConfig::effective_name).collect()
        };
        let both = (
            4000,
            vec!["IPcam-general".to_string(), "added-by-command".into()],
        );
        let on_disk = Config::load(&path).unwrap();
        assert_eq!((on_disk.port, names(&on_disk)), both, "the file keeps both");
        s.check_disk();
        let r = s.read();
        assert_eq!((r.port, names(&r)), both, "the service keeps both");
    }

    /// A page save waits a short while for a command's hold of the config file lock, then
    /// fails with an error naming the lock file; nothing is written or published.
    #[test]
    fn a_save_gives_up_on_a_config_lock_held_too_long() {
        let path = tmp();
        let mut store = ConfigStore::new(cfg(), path.clone());
        store.file_wait = std::time::Duration::from_millis(100);
        let s = store;
        s.update("test", |_| Ok(())).unwrap();
        let before = std::fs::read(&*path).unwrap();
        let lock = crate::config_file::lock_path(&path);
        let held = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock)
            .unwrap();
        fs4::FileExt::try_lock(&held).unwrap();
        let err = s
            .update("config page", |c| {
                c.port = 4000;
                Ok(())
            })
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains(&lock.display().to_string()), "{msg}");
        assert!(msg.contains("another blue-onyx-prism process"), "{msg}");
        assert_eq!(std::fs::read(&*path).unwrap(), before);
        assert_eq!((s.revision(), s.read().port), (1, crate::DEFAULT_PORT));
        assert!(s.writer.try_lock().is_ok(), "the writer lock was released");
        drop(held);
        s.update("config page", |c| {
            c.port = 4000;
            Ok(())
        })
        .unwrap();
        assert_eq!(Config::load(&path).unwrap().port, 4000);
    }

    /// Every publish changes the serial; a write that changes nothing publishes nothing, so a
    /// cache keyed by the serial stays valid.
    #[test]
    fn serial_changes_with_every_published_state() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        let serial = || ConfigRef::serial(&s.read());
        let a = serial();
        s.update("test", |_| Ok(())).unwrap();
        assert_eq!(
            serial(),
            a,
            "a first write of the same config publishes nothing"
        );
        s.update("test", |c| {
            c.port = 4000;
            Ok(())
        })
        .unwrap();
        let b = serial();
        assert!(b > a);
        s.adopt(None, 2);
        let c = serial();
        assert!(c > b, "a new generation is a new state");
        std::fs::write(&path, "{ not json").unwrap();
        s.check_disk();
        assert!(serial() > c, "a file error is a new state");
        let d = serial();
        s.check_disk();
        assert_eq!(serial(), d, "the same error again publishes nothing");
    }

    #[test]
    fn update_bumps_revision_and_logs() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        assert_eq!(s.revision(), 1);
        // No-op edit: file written once (did not exist), no bump.
        let u = s.update("test", |_| Ok(())).unwrap();
        assert!(!u.changed);
        assert_eq!(u.revision, 1);
        assert!(path.exists());
        let u = s
            .update("benchmark apply", |c| {
                c.models[0].device = Some("openvino:cpu".into());
                c.models[0].confidence_threshold = Some(0.3449 + 0.0052);
                Ok(())
            })
            .unwrap();
        assert!(u.changed);
        assert_eq!(u.revision, 2);
        let log = s.changes(10);
        assert_eq!(log.len(), 1);
        assert_eq!(log[0].source, "benchmark apply");
        assert_eq!(
            log[0].summary,
            "IPcam-general device \u{2192} openvino:cpu, threshold \u{2192} 0.35"
        );
        // Stored rounded, in memory and in the file.
        assert_eq!(s.read().models[0].confidence_threshold, Some(0.35));
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("\"confidence_threshold\": 0.35"), "{text}");
        // Our own write is not reported as an external change.
        assert!(s.check_disk().is_none());
        // A failing edit changes nothing.
        assert!(
            s.update("x", |c| -> Result<()> {
                c.port = 1;
                anyhow::bail!("no")
            })
            .is_err()
        );
        assert_eq!(s.revision(), 2);
        assert_eq!(s.read().port, crate::DEFAULT_PORT);
    }

    #[test]
    fn external_file_changes_are_detected() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        assert!(s.check_disk().is_none());
        // Another process (the CLI, an editor) rewrites the file.
        let mut other = Config::load(&path).unwrap();
        other.port = 4321;
        // Same length and possibly the same mtime tick: the content hash catches it.
        std::thread::sleep(std::time::Duration::from_millis(20));
        other.save(&path).unwrap();
        let rec = s.check_disk().expect("change detected");
        assert_eq!(rec.source, SOURCE_DISK);
        assert_eq!(rec.revision, 2);
        assert!(
            rec.summary.contains("Port \u{2192} 4321"),
            "{}",
            rec.summary
        );
        assert_eq!(s.read().port, 4321);
        assert!(s.check_disk().is_none());
        // A broken file is reported and ignored.
        std::fs::write(&path, "{ not json").unwrap();
        assert!(s.check_disk().is_none());
        assert!(s.file_error().is_some());
        assert_eq!(s.read().port, 4321);
        // An update after an external change starts from the file's content.
        let mut other = s.read().clone();
        other.nms_iou = 0.45;
        other.save(&path).unwrap();
        s.update("config page", |c| {
            c.port = 4000;
            Ok(())
        })
        .unwrap();
        let now = Config::load(&path).unwrap();
        assert_eq!((now.port, now.nms_iou), (4000, 0.45));
        let log = s.changes(10);
        assert_eq!(
            log.iter().map(|c| c.source.as_str()).collect::<Vec<_>>(),
            [SOURCE_DISK, SOURCE_DISK, "config page"]
        );
        assert_eq!(s.revision(), 4);
    }

    /// CO-08: an external edit that keeps the length and the mtime (coarse-mtime filesystems)
    /// is missed by the stat-only poll but picked up by `update`, never overwritten.
    #[test]
    fn same_length_same_mtime_edit_survives_an_update() {
        let path = tmp();
        let s = ConfigStore::new(
            Config {
                port: 4000,
                ..cfg()
            },
            path.clone(),
        );
        s.update("test", |_| Ok(())).unwrap();
        s.check_disk();
        let mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
        let len = std::fs::metadata(&path).unwrap().len();
        // An editor changes 4000 -> 4001 within the same mtime tick.
        let text = std::fs::read_to_string(&path)
            .unwrap()
            .replace("\"port\": 4000", "\"port\": 4001");
        std::fs::write(&path, &text).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(mtime)
            .unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), len);
        assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), mtime);
        // The cheap poll does not see it (by design)...
        assert!(s.check_disk().is_none());
        assert_eq!(s.read().port, 4000);
        // ...but a UI save starts from the edited file instead of overwriting it.
        s.update("config page", |c| {
            c.nms_iou = 0.45;
            Ok(())
        })
        .unwrap();
        let now = Config::load(&path).unwrap();
        assert_eq!((now.port, now.nms_iou), (4001, 0.45));
        assert_eq!(s.read().port, 4001);
        let sources: Vec<String> = s.changes(10).into_iter().map(|c| c.source).collect();
        assert_eq!(sources, [SOURCE_DISK, "config page"]);
    }

    /// QA-077: the warning about a broken file says what a save does to it. A save that changes
    /// nothing writes nothing, so the hand-edited bytes stay for the user to fix; one that
    /// changes a setting replaces them.
    #[test]
    fn the_broken_file_warning_matches_what_a_save_does() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&path, "{ not json").unwrap();
        assert!(s.check_disk().is_none());
        let err = s.file_error().expect("disk error recorded");
        assert!(
            err.contains("that changes a setting replaces the file"),
            "{err}"
        );
        s.update("config page", |_| Ok(())).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ not json");
        assert!(s.file_error().is_some());
        s.update("config page", |c| {
            c.port = 4002;
            Ok(())
        })
        .unwrap();
        assert_eq!(Config::load(&path).unwrap().port, 4002);
        assert_eq!(s.file_error(), None);
    }

    /// The copies of a refused config file kept beside it (`<name>.bad-<time>`), sorted.
    fn copies(path: &Path) -> Vec<PathBuf> {
        let prefix = format!("{}.bad-", path.file_name().unwrap().to_string_lossy());
        let mut v: Vec<PathBuf> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(&prefix))
            .map(|e| e.path())
            .collect();
        v.sort();
        v
    }

    fn set_port(port: u16) -> impl FnOnce(&mut Config) -> Result<()> {
        move |c| {
            c.port = port;
            Ok(())
        }
    }

    /// The saved file of `s` with a value no page accepts, and with a second, valid hand edit.
    fn out_of_range(path: &Path) -> String {
        let mut v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        v["worker_queue_size"] = 1_000_000_000u64.into();
        v["nms_iou"] = 0.33.into();
        serde_json::to_string_pretty(&v).unwrap()
    }

    /// U1: a file the service refuses (its syntax, or a value) is kept byte for byte before a save
    /// replaces it, once per content. A save that changes nothing writes nothing.
    #[test]
    fn a_refused_file_is_kept_before_a_save_replaces_it() {
        for by_value in [false, true] {
            let path = tmp();
            let s = ConfigStore::new(cfg(), path.clone());
            s.update("test", |_| Ok(())).unwrap();
            assert!(copies(&path).is_empty(), "a missing file is just written");
            let text = if by_value {
                out_of_range(&path)
            } else {
                "{ not json".to_string()
            };
            std::fs::write(&path, &text).unwrap();
            assert!(s.check_disk().is_none());
            assert!(s.file_error().is_some());

            s.update("config page", |_| Ok(())).unwrap();
            assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
            assert!(copies(&path).is_empty(), "nothing written, no copy");
            assert!(s.file_error().is_some(), "still refused");

            s.update("config page", set_port(4002)).unwrap();
            let kept = copies(&path);
            assert_eq!(kept.len(), 1, "{kept:?}");
            assert_eq!(std::fs::read_to_string(&kept[0]).unwrap(), text);
            let now = Config::load(&path).unwrap();
            assert_eq!((now.port, now.nms_iou), (4002, 0.5));
            assert_eq!(s.file_error(), None);

            // The same bytes put back: the copy is there already. Other bytes: another copy.
            std::fs::write(&path, &text).unwrap();
            s.update("config page", set_port(4003)).unwrap();
            assert_eq!(copies(&path), kept);
            std::fs::write(&path, format!("{text} ")).unwrap();
            s.update("config page", set_port(4004)).unwrap();
            assert_eq!(copies(&path).len(), 2);
            assert_eq!(Config::load(&path).unwrap().port, 4004);
            // A usable file is replaced without a copy.
            s.update("config page", set_port(4005)).unwrap();
            assert_eq!(copies(&path).len(), 2);
        }
    }

    /// The bytes on disk decide, not what a poll saw: a file changed after the save's first look,
    /// just before its write, is kept as well, one the service could use included. One an editor has
    /// only half written is not replaced.
    #[test]
    fn a_file_changed_during_a_save_is_kept() {
        for (edit, says) in [
            ("{ not json", "could not be used"),
            (r#"{"nms_iou": 0.33}"#, "held changes that were not in use"),
            (r#"{"nms_iou": "#, ""),
        ] {
            let path = tmp();
            let s = ConfigStore::new(cfg(), path.clone());
            s.update("test", |_| Ok(())).unwrap();
            let file = path.clone();
            s.set_write_hook(Some(Arc::new(move || {
                std::fs::write(&file, edit).unwrap();
            })));
            let saved = s.update("config page", set_port(4002));
            if says.is_empty() {
                let e = saved.unwrap_err().to_string();
                assert!(e.contains("is being written right now"), "{e}");
                assert_eq!(std::fs::read_to_string(&path).unwrap(), edit);
                continue;
            }
            let kept = saved.unwrap().kept.expect(edit);
            assert!(kept.line().contains(says), "{}", kept.line());
            assert_eq!(copies(&path), [kept.copy.as_path()]);
            assert_eq!(std::fs::read_to_string(&kept.copy).unwrap(), edit);
            assert_eq!(Config::load(&path).unwrap().port, 4002);
        }
    }

    /// An edit from outside right after the write is no part of the save: the next check adopts it.
    #[test]
    fn an_edit_right_after_a_save_is_adopted() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        let file = path.clone();
        s.write_hooks.lock_recover()[1] = Some(Arc::new(move || {
            let mut c = Config::load(&file).unwrap();
            c.nms_iou = 0.33;
            c.save(&file).unwrap();
        }));
        s.update("config page", set_port(4002)).unwrap();
        assert_eq!(s.read().nms_iou, 0.5);
        assert_eq!(s.check_disk().expect("adopted").source, SOURCE_DISK);
        assert_eq!((s.read().port, s.read().nms_iou), (4002, 0.33));
    }

    /// A save does not go over a file an editor is still writing: it says so, the pages do not.
    #[test]
    fn a_save_waits_for_a_file_that_is_being_written() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        for partial in ["", "{\"port\": 40"] {
            std::fs::write(&path, partial).unwrap();
            let e = s.update("config page", set_port(4002)).unwrap_err();
            assert!(e.is::<NotSaved>());
            assert_eq!(
                e.to_string(),
                "The config file is being written right now. Nothing was saved; save again in a few \
                 seconds"
            );
            assert_eq!(std::fs::read_to_string(&path).unwrap(), partial);
            assert_eq!((s.file_error(), s.read().port), (None, cfg().port));
        }
        // Still cut off after SETTLE: a broken file like any other.
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(SystemTime::now() - SETTLE - std::time::Duration::from_secs(1))
            .unwrap();
        assert!(
            s.update("config page", set_port(4002))
                .unwrap()
                .kept
                .is_some()
        );
    }

    /// The pages are told where the replaced file is, for a while: a restart keeps it, the next save
    /// too, and its end is a new state for the polls.
    #[test]
    fn a_replaced_file_is_told_for_a_while() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        let replaced = || ConfigRef::replaced(&s.read()).cloned();
        assert_eq!(replaced(), None);
        std::fs::write(&path, "{ not json").unwrap();
        let kept = s.update("config page", set_port(4002)).unwrap().kept;
        assert!(kept.is_some());
        assert_eq!(s.file_error(), None);
        s.update("config page", set_port(4003)).unwrap();
        s.adopt(None, s.revision());
        s.check_disk();
        assert_eq!(replaced(), kept);
        let serial = ConfigRef::serial(&s.read());
        s.publish(&s.writer.lock_recover(), |p| {
            p.replaced.as_mut().unwrap().until = Instant::now();
        });
        s.check_disk();
        assert_eq!(replaced(), None);
        assert_eq!(ConfigRef::serial(&s.read()), serial + 2);
    }

    /// The copy is readable by no account that could not read the config file.
    #[cfg(unix)]
    #[test]
    fn the_copy_of_a_refused_file_is_no_more_readable_than_the_file() {
        use std::os::unix::fs::PermissionsExt;
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        std::fs::write(&path, "{ not json").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
        s.update("config page", set_port(4002)).unwrap();
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let kept = copies(&path);
        assert_eq!(kept.len(), 1, "{kept:?}");
        assert_eq!(mode(&kept[0]) & !0o640, 0, "{:o}", mode(&kept[0]));
        assert_eq!(mode(&path), 0o640, "the config keeps its own");
    }

    /// No copy can be kept: the save is refused, says so, and changes nothing. Two ways: a file
    /// name so long that only the copy's longer name does not fit (the save alone would work,
    /// also as root), and a folder that is read-only.
    #[cfg(unix)]
    #[test]
    fn a_save_is_refused_when_no_copy_can_be_kept() {
        use std::os::unix::fs::PermissionsExt;
        let refused = |path: &Path, s: &ConfigStore| {
            let err = s.update("config page", set_port(4002)).unwrap_err();
            let err = format!("{err:#}");
            assert!(err.contains("no copy of it could be kept"), "{err}");
            assert!(err.contains("nothing was changed"), "{err}");
            assert!(err.contains(&path.display().to_string()), "{err}");
            assert_eq!(std::fs::read(path).unwrap(), b"{ not json");
            assert!(copies(path).is_empty());
            assert_eq!(s.read().port, crate::DEFAULT_PORT);
            assert_eq!(s.revision(), 1);
            assert!(s.file_error().is_some());
        };
        let dir = tmp();
        let path = dir.with_file_name(format!("{}.json", "c".repeat(205)));
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        std::fs::write(&path, "{ not json").unwrap();
        refused(&path, &s);

        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        std::fs::write(&path, "{ not json").unwrap();
        let folder = path.parent().unwrap().to_path_buf();
        std::fs::set_permissions(&folder, std::fs::Permissions::from_mode(0o555)).unwrap();
        // Root writes there all the same: nothing to see then.
        if std::fs::write(folder.join("probe"), b"").is_err() {
            refused(&path, &s);
        }
        std::fs::set_permissions(&folder, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// A file of a later format is never replaced: also when this version cannot parse one of
    /// its values, which is then no typo.
    #[test]
    fn a_file_of_a_later_format_is_refused_and_says_so() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        for text in [
            r#"{"format": 99, "models": []}"#,
            r#"{"format": 99, "port": "auto"}"#,
        ] {
            std::fs::write(&path, text).unwrap();
            assert!(s.check_disk().is_none());
            let shown = s.file_error().expect("reported");
            assert!(shown.contains("later version"), "{shown}");
            assert!(!shown.contains("replaces the file"), "{shown}");
            let err = s.update("config page", set_port(4002)).unwrap_err();
            let err = format!("{err:#}");
            assert!(err.contains("later version"), "{err}");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
            assert!(copies(&path).is_empty());
            assert_eq!(s.read().port, crate::DEFAULT_PORT);
        }
    }

    /// `new()` and `adopt()` stamp the file as seen: what they saw is judged, so a broken file is
    /// reported and kept, and one repaired before the restart leaves no error.
    #[test]
    fn a_new_store_and_a_restart_judge_the_file_they_stamp() {
        let path = tmp();
        std::fs::write(&path, "{ not json").unwrap();
        let s = ConfigStore::new(cfg(), path.clone());
        s.check_disk();
        assert!(s.file_error().is_some(), "broken before the store was made");
        s.update("config page", set_port(4002)).unwrap();
        assert_eq!(copies(&path).len(), 1);
        assert_eq!(s.file_error(), None);

        // Broken, seen, repaired and restarted before the next poll: no error is left.
        let good = std::fs::read(&path).unwrap();
        std::fs::write(&path, "{ still not json").unwrap();
        s.check_disk();
        assert!(s.file_error().is_some());
        std::fs::write(&path, &good).unwrap();
        let reloaded = Config::load(&path).unwrap();
        s.adopt(Some((reloaded, Restarted::Reloaded)), s.revision());
        s.check_disk();
        assert_eq!(s.file_error(), None, "repaired");

        // Broken just before the restart, which then keeps the running config: reported.
        std::fs::write(&path, "{ not json either").unwrap();
        s.adopt(Some((s.read().clone(), Restarted::Reloaded)), s.revision());
        s.check_disk();
        assert!(s.file_error().is_some(), "the file the restart found");
        assert_eq!(s.read().port, 4002);
    }

    /// A refused file that is deleted leaves no error; the same file put back is refused again,
    /// also with the same time stamp and length.
    #[test]
    fn a_refused_file_that_is_deleted_leaves_no_error() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        std::fs::write(&path, "{ not json").unwrap();
        s.check_disk();
        assert!(s.file_error().is_some());
        let away = path.with_file_name("away.json");
        std::fs::rename(&path, &away).unwrap();
        s.check_disk();
        assert_eq!(s.file_error(), None);
        std::fs::rename(&away, &path).unwrap();
        s.check_disk();
        assert!(s.file_error().is_some(), "back again");
        std::fs::remove_file(&path).unwrap();
        s.update("config page", set_port(4002)).unwrap();
        assert_eq!(Config::load(&path).unwrap().port, 4002);
        assert_eq!(s.file_error(), None);
        assert!(copies(&path).is_empty(), "nothing was replaced");
    }

    /// A file that is there but cannot be read is never saved over.
    #[cfg(unix)]
    #[test]
    fn a_save_never_goes_over_a_file_it_cannot_read() {
        use std::os::unix::fs::PermissionsExt;
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        let set = |mode| {
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
        };
        let text = std::fs::read(&path).unwrap();
        set(0o000);
        if std::fs::read(&path).is_ok() {
            set(0o644);
            println!("skipped: this account (root) reads every file");
            return;
        }
        let err = s.update("config page", set_port(4002)).unwrap_err();
        let err = format!("{err:#}");
        assert!(err.contains("cannot read"), "{err}");
        assert!(err.contains(&path.display().to_string()), "{err}");
        assert_eq!(s.read().port, crate::DEFAULT_PORT);
        assert!(copies(&path).is_empty());
        assert_eq!(s.file_error(), None, "one failed read puts no banner up");
        unread_for_long(&s);
        s.check_disk();
        let shown = s.file_error().expect("shown on the pages too");
        assert!(shown.contains("cannot be read"), "{shown}");
        // Readable again: the next poll takes the error back, though neither its time stamp nor
        // its length changed.
        set(0o644);
        assert_eq!(std::fs::read(&path).unwrap(), text, "untouched");
        s.check_disk();
        assert_eq!(s.file_error(), None);
        s.update("config page", set_port(4002)).unwrap();
        assert_eq!(Config::load(&path).unwrap().port, 4002);
    }

    /// The first failed read was longer than [`SETTLE`] ago.
    fn unread_for_long(s: &ConfigStore) {
        let mut w = s.writer.lock_recover();
        assert!(w.unread_since.is_some(), "a failed read was noted");
        w.unread_since = Instant::now().checked_sub(SETTLE);
    }

    /// The poll reports a file it cannot read, but not for one failed read: only once reads failed
    /// for [`SETTLE`]. It takes the error back when the file reads again. A folder in the file's
    /// place fails to read on every system and for every account.
    #[test]
    fn a_file_the_poll_cannot_read_is_reported_after_a_while() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        let text = std::fs::read(&path).unwrap();
        let swap = |folder: bool| {
            if folder {
                std::fs::remove_file(&path).unwrap();
                std::fs::create_dir(&path).unwrap();
            } else {
                std::fs::remove_dir(&path).unwrap();
                std::fs::write(&path, &text).unwrap();
            }
        };
        swap(true);
        s.check_disk();
        assert_eq!(s.file_error(), None, "one failed read");
        swap(false);
        s.check_disk();
        assert_eq!(s.file_error(), None);
        swap(true);
        s.check_disk();
        assert_eq!(s.file_error(), None, "counted from the start again");
        unread_for_long(&s);
        s.check_disk();
        let shown = s.file_error().expect("reported");
        assert!(shown.contains("cannot be read"), "{shown}");
        let serial = ConfigRef::serial(&s.read());
        s.check_disk();
        assert_eq!(ConfigRef::serial(&s.read()), serial, "said once");
        // A save finds the same, at once, and leaves what is there.
        let err = s.update("config page", set_port(4002)).unwrap_err();
        assert!(err.is::<NotSaved>(), "{err:#}");
        assert!(path.is_dir());
        swap(false);
        s.check_disk();
        assert_eq!(s.file_error(), None);
        assert_eq!(s.revision(), 1);
    }

    /// Rights taken away change neither the time stamp nor the length: the poll sees them anyway.
    #[cfg(unix)]
    #[test]
    fn the_poll_sees_rights_taken_away() {
        use std::os::unix::fs::PermissionsExt;
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        // The first look after a save reads the file in any case.
        s.check_disk();
        let set = |mode| {
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
        };
        set(0o000);
        if std::fs::read(&path).is_err() {
            s.check_disk();
            assert_eq!(s.file_error(), None);
            unread_for_long(&s);
            s.check_disk();
            assert!(s.file_error().is_some());
        } else {
            println!("skipped: this account (root) reads every file");
        }
        set(0o644);
        s.check_disk();
        assert_eq!(s.file_error(), None);
    }

    /// A usable file that goes and comes back unchanged is no edit: a one-off flag of this run,
    /// which the file lacks, stays.
    #[test]
    fn a_file_that_comes_back_unchanged_is_not_adopted() {
        let path = tmp();
        cfg().save(&path).unwrap();
        let run = Config {
            force_cpu: true,
            ..cfg()
        };
        let s = ConfigStore::new(run, path.clone());
        let away = path.with_file_name("away.json");
        std::fs::rename(&path, &away).unwrap();
        assert!(s.check_disk().is_none());
        std::fs::rename(&away, &path).unwrap();
        assert!(s.check_disk().is_none());
        assert!(s.read().force_cpu);
        assert_eq!((s.revision(), s.file_error()), (1, None));
    }

    /// Each problem has its own true words on the pages, with the reason and the file.
    #[test]
    fn the_banner_says_what_is_wrong_and_what_a_save_does() {
        let path = Path::new("cfg.json");
        let error = |bytes: &[u8]| FileError::new(path, judge(bytes).unwrap_err());
        for (bytes, reason) in [
            (&b"{ not json"[..], "not valid JSON"),
            (
                b"{\"port\": \"abc\"}",
                "\"abc\", expected a whole number at",
            ),
            (b" \n", "What is wrong: the file is empty."),
            (b"{\"nms_iou\": 7}", "nms_iou"),
            (b"\xff\xfe{", "save it with the encoding UTF-8"),
        ] {
            let e = error(bytes);
            assert!(e.save_question().is_some() && e.not_saved().is_none());
            let more = e.details().join("\n");
            assert!(more.contains(reason), "{more}");
            assert!(more.contains("File: cfg.json"), "{more}");
            assert!(more.contains("read again within 2 s"), "{more}");
            assert!(more.contains("A copy of your file is kept"), "{more}");
            assert!(
                more.contains("does not start again once it has stopped"),
                "{more}"
            );
        }
        let later = error(b"{\"format\": 99, \"port\": \"auto\"}");
        let unreadable = FileError::new(path, Problem::Unreadable("denied".into()));
        for e in [&later, &unreadable] {
            assert!(e.save_question().is_none() && e.not_saved().is_some());
            let more = e.details().join("\n");
            assert!(more.contains("no setting can be saved"), "{more}");
            assert!(!more.contains("replaces"), "{more}");
        }
        assert!(later.line().contains("later version"));
        assert!(unreadable.line().contains("cannot read"));
    }

    /// What is wrong, in words for a person, with the place.
    #[test]
    fn the_reason_names_what_to_look_for() {
        let kind = "a value in it is not of the kind its setting takes: ";
        let syntax = "it is not valid JSON (most likely a missing comma, quote or bracket; look at \
                      the end of the line above too): ";
        for (text, says) in [
            (
                r#"{"cache_dir": "C:\Users\me"}"#,
                String::from(
                    r"a backslash in it is not written twice (write C:\\folder or C:/folder): invalid escape at line 1 column 19",
                ),
            ),
            (
                "{\n\"port\": 1\n\"nms_iou\": 1}",
                format!("{syntax}expected `,` or `}}` at line 3 column 1"),
            ),
            ("", "the file is empty".into()),
            ("\u{feff}\r\n", "the file is empty".into()),
            (
                r#"{"port": 70000}"#,
                format!(
                    "{kind}invalid value: integer `70000`, expected a whole number at line 1 column 14"
                ),
            ),
            (
                r#"{"nms_iou": "x, expected u16"}"#,
                format!(
                    "{kind}invalid type: string \"x, expected u16\", expected a number at line 1 column 29"
                ),
            ),
            (
                r#"{"force_cpu": 1}"#,
                format!(
                    "{kind}invalid type: integer `1`, expected true or false at line 1 column 15"
                ),
            ),
            (
                r#"{"models": 1}"#,
                format!("{kind}invalid type: integer `1`, expected a sequence at line 1 column 12"),
            ),
        ] {
            assert_eq!(judge(text.as_bytes()).unwrap_err(), Problem::Refused(says));
        }
    }

    /// `collect.dir` of `c` is `dir`: a file there makes the config refused, a folder makes the same
    /// bytes good again (a drive that is back, a file moved out of the way).
    fn with_dir(c: &Config, dir: &Path) -> Config {
        let mut c = c.clone();
        c.collect.dir = Some(dir.to_path_buf());
        c.download_dir = dir.parent().map(Path::to_path_buf);
        c.nms_iou = 0.33;
        c
    }

    /// R1-1: refused bytes are no adopted ones. Once what was in their way is gone, the same bytes
    /// apply: by the poll alone, by saving the same text again, and before a page save.
    #[test]
    fn a_refused_edit_applies_once_the_disk_allows_it() {
        for by in ["the poll", "the same text saved again", "a page save"] {
            let path = tmp();
            let s = ConfigStore::new(cfg(), path.clone());
            s.update("test", |_| Ok(())).unwrap();
            let dir = path.with_file_name("dataset");
            std::fs::write(&dir, b"a file in the folder's place").unwrap();
            let text = with_dir(&s.read(), &dir).saved_text().unwrap();
            std::fs::write(&path, &text).unwrap();
            assert!(s.check_disk().is_none());
            let why = s.file_error().expect("refused");
            assert!(why.contains("collect.dir"), "{why}");
            let serial = ConfigRef::serial(&s.read());
            s.check_disk();
            assert_eq!(ConfigRef::serial(&s.read()), serial, "said once");

            std::fs::remove_file(&dir).unwrap();
            match by {
                "a page save" => {
                    let up = s.update("config page", set_port(4002)).unwrap();
                    assert_eq!(up.kept, None, "nothing was lost");
                    let now = Config::load(&path).unwrap();
                    assert_eq!((now.port, now.nms_iou), (4002, 0.33));
                }
                _ => {
                    if by != "the poll" {
                        std::fs::write(&path, &text).unwrap();
                    }
                    let rec = s.check_disk().expect("adopted");
                    assert_eq!(rec.source, SOURCE_DISK, "{by}");
                }
            }
            assert_eq!((s.read().nms_iou, s.file_error()), (0.33, None), "{by}");
            assert!(copies(&path).is_empty(), "{by}");
            assert!(s.check_disk().is_none(), "{by}: once");
        }
    }

    /// The reverse: the file in use would be refused now because of something else on the disk. It
    /// did not change, so it is no edit to report or to keep a copy of; the save says what is wrong.
    #[test]
    fn a_file_in_use_is_not_reported_for_what_happened_to_a_folder() {
        let path = tmp();
        let dir = path.with_file_name("dataset");
        let s = ConfigStore::new(with_dir(&cfg(), &dir), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        std::fs::write(&dir, b"a file in the folder's place").unwrap();
        s.check_disk();
        let err = s.update("config page", set_port(4002)).unwrap_err();
        assert!(!err.is::<NotSaved>(), "{err:#}");
        assert!(format!("{err:#}").contains("collect.dir"), "{err:#}");
        assert_eq!(s.file_error(), None);
        let up = s
            .update("config page", |c| {
                c.collect.dir = None;
                Ok(())
            })
            .unwrap();
        assert_eq!(up.kept, None);
        assert!(copies(&path).is_empty());
    }

    /// R1-2: a file edited while a restart ran is an edit like any other, also when the restart
    /// failed (with what the file held before): the next poll adopts it.
    #[test]
    fn a_file_edited_during_a_restart_is_adopted_after_it() {
        let failed = Config {
            port: 4001,
            ..cfg()
        };
        for how in [Restarted::Reloaded, Restarted::Restored(Box::new(failed))] {
            let path = tmp();
            let s = ConfigStore::new(cfg(), path.clone());
            s.update("test", |_| Ok(())).unwrap();
            let running = Config::load(&path).unwrap();
            let mut edited = running.clone();
            edited.nms_iou = 0.33;
            edited.save(&path).unwrap();
            s.adopt(Some((running, how)), s.revision());
            assert_eq!(s.read().nms_iou, 0.5);
            assert_eq!(s.check_disk().expect("adopted").source, SOURCE_DISK);
            assert_eq!(s.read().nms_iou, 0.33);
            assert!(s.check_disk().is_none(), "once");
            assert_eq!(s.file_error(), None);
        }
    }

    /// The file a restart failed with is not adopted again, whether a poll had seen it before the
    /// restart or not, also when an editor is just writing it again as the restart ends. There is no
    /// error to show for it. A save keeps a copy of it first.
    #[test]
    fn a_file_a_restart_failed_with_is_kept_by_a_save() {
        for (seen, half_written) in [(true, false), (false, false), (true, true)] {
            let path = tmp();
            let s = ConfigStore::new(cfg(), path.clone());
            s.update("test", |_| Ok(())).unwrap();
            let running = s.read().clone();
            let mut failed = running.clone();
            failed.nms_iou = 0.33;
            failed.save(&path).unwrap();
            let text = std::fs::read(&path).unwrap();
            assert!(!seen || s.check_disk().is_some());
            let how = Restarted::Restored(Box::new(failed));
            if half_written {
                std::fs::write(&path, &text[..text.len() / 2]).unwrap();
            }
            s.adopt(Some((running, how)), s.revision());
            std::fs::write(&path, &text).unwrap();
            assert!(s.check_disk().is_none() && s.check_disk().is_none());
            assert_eq!((s.read().nms_iou, s.file_error()), (0.5, None));
            let kept = s.update("config page", set_port(4002)).unwrap().kept;
            let kept = kept.expect("a copy");
            assert_eq!(std::fs::read(&kept.copy).unwrap(), text);
            assert!(kept.line().contains("not in use"), "{}", kept.line());
            let now = Config::load(&path).unwrap();
            assert_eq!((now.port, now.nms_iou), (4002, 0.5));
            // Put back by hand, it is an edit again.
            std::fs::write(&path, &text).unwrap();
            assert!(s.check_disk().is_some());
            assert_eq!(s.read().nms_iou, 0.33);
        }
    }

    /// A restart that could not use the file and failed with the config that runs: the file repaired
    /// to those settings holds no change, so a save keeps no copy of it.
    #[test]
    fn a_restart_that_failed_with_what_runs_leaves_nothing_to_copy() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        let running = s.read().clone();
        let mut text = std::fs::read(&path).unwrap();
        std::fs::write(&path, r#"{"nms_iou": 7}"#).unwrap();
        let how = Restarted::Restored(Box::new(running.clone()));
        s.adopt(Some((running, how)), s.revision());
        text.push(b'\n');
        std::fs::write(&path, &text).unwrap();
        assert!(s.check_disk().is_none());
        assert_eq!(s.file_error(), None);
        let saved = s.update("config page", set_port(4002)).unwrap();
        assert!(saved.kept.is_none());
    }

    /// The file from before the edit a restart failed with is put back, then that edit again: the
    /// second one is an edit like any other, whoever reads the first text, a check or the restart.
    #[test]
    fn a_file_a_restart_failed_with_is_an_edit_again_after_the_old_one() {
        for back_before_the_end in [false, true] {
            let path = tmp();
            let s = ConfigStore::new(cfg(), path.clone());
            s.update("test", |_| Ok(())).unwrap();
            let old = std::fs::read(&path).unwrap();
            let running = s.read().clone();
            let mut failed = running.clone();
            failed.nms_iou = 0.33;
            failed.save(&path).unwrap();
            let text = std::fs::read(&path).unwrap();
            // No check reads the edit before the restart does.
            if back_before_the_end {
                std::fs::write(&path, &old).unwrap();
            }
            let how = Restarted::Restored(Box::new(failed));
            s.adopt(Some((running, how)), s.revision());
            if !back_before_the_end {
                assert!(s.check_disk().is_none());
                std::fs::write(&path, &old).unwrap();
            }
            assert!(s.check_disk().is_none());
            assert_eq!(s.read().nms_iou, 0.5);
            std::fs::write(&path, &text).unwrap();
            assert!(s.check_disk().is_some());
            assert_eq!((s.read().nms_iou, s.file_error()), (0.33, None));
        }
    }

    /// The restart brought an edit the poll had not seen, and the file was broken before it was over:
    /// the text from before the edit, put back, is an edit again.
    #[test]
    fn an_older_text_put_back_after_a_restart_is_adopted() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        let old = std::fs::read(&path).unwrap();
        let mut edited = s.read().clone();
        edited.nms_iou = 0.33;
        std::fs::write(&path, "{ not json").unwrap();
        s.adopt(Some((edited, Restarted::Reloaded)), s.revision());
        assert_eq!(s.read().nms_iou, 0.33);
        assert!(s.file_error().is_some());
        std::fs::write(&path, &old).unwrap();
        assert!(s.check_disk().is_some());
        assert_eq!((s.read().nms_iou, s.file_error()), (0.5, None));
    }

    /// A file without models means the default one, for a check and a restart alike, and is not
    /// written: it is no edit after that restart, nor after one that failed with it, and an edit of
    /// another key leaves the model.
    #[test]
    fn a_file_without_models_means_the_default_one() {
        let mut running = cfg();
        running.models[0].name = Some("m".into());
        for seen in [true, false] {
            for fails in [false, true] {
                let path = tmp();
                let s = ConfigStore::new(running.clone(), path.clone());
                s.update("test", |_| Ok(())).unwrap();
                let mut file = s.read().clone();
                file.models.clear();
                file.save(&path).unwrap();
                let text = std::fs::read(&path).unwrap();
                assert!(!seen || s.check_disk().is_some());
                let mut seeded = file.clone();
                seeded.seed_default_model();
                assert_eq!(seeded.models.len(), 1);
                assert_eq!(s.read().models == seeded.models, seen);
                let (runs, how) = if fails {
                    (running.clone(), Restarted::Restored(Box::new(seeded)))
                } else {
                    (seeded, Restarted::Reloaded)
                };
                s.adopt(Some((runs.clone(), how)), s.revision());
                assert!(s.check_disk().is_none() && s.check_disk().is_none());
                assert_eq!(s.read().models, runs.models);
                assert_eq!(std::fs::read(&path).unwrap(), text);
                if !fails {
                    file.nms_iou = 0.33;
                    file.save(&path).unwrap();
                    assert!(s.check_disk().is_some());
                    assert_eq!((s.read().nms_iou, &s.read().models), (0.33, &runs.models));
                }
                // The next save writes what runs. Only the file that failed was not in use.
                let kept = s.update("config page", set_port(4002)).unwrap().kept;
                assert_eq!(kept.is_some(), fails);
                assert_eq!(Config::load(&path).unwrap().models, runs.models);
            }
        }
    }

    /// The default model counts as chosen by nobody from the read of a file without models until an
    /// edit changes the models, also over a restart.
    #[test]
    fn the_store_knows_that_nobody_chose_the_default_model() {
        let path = tmp();
        let mut m = cfg();
        m.models[0].name = Some("m".into());
        let s = ConfigStore::new(m, path.clone());
        s.update("test", |_| Ok(())).unwrap();
        let seeded = || ConfigRef::seeded(&s.read());
        let by_hand = |edit: &dyn Fn(&mut Config)| {
            let mut file = s.read().clone();
            edit(&mut file);
            file.save(&path).unwrap();
            s.check_disk();
        };
        assert!(!seeded());
        by_hand(&|c| c.models.clear());
        assert!(seeded());
        // Another setting says nothing about the model.
        s.update("config page", set_port(4002)).unwrap();
        assert!(seeded());
        // Its entry in a file edited by hand, then none again: the second changes nothing else.
        let same = s.revision();
        by_hand(&|c| c.nms_iou = 0.33);
        assert!(!seeded());
        by_hand(&|c| c.models.clear());
        assert!(seeded());
        assert_eq!(s.revision(), same + 1);

        let choose = |c: &mut Config| {
            c.models[0].enabled = false;
            Ok(())
        };
        s.update("config page", choose).unwrap();
        assert!(!seeded());

        // Without any model there is none to choose; the restart brings the default one.
        let remove = |c: &mut Config| {
            c.models.clear();
            Ok(())
        };
        s.update("config page", remove).unwrap();
        assert!(!seeded() && s.read().models.is_empty());
        let mut restarted = Config::load(&path).unwrap();
        restarted.seed_default_model();
        let how = || Some((restarted.clone(), Restarted::Reloaded));
        s.adopt(how(), s.revision());
        assert!(seeded());
        std::fs::write(&path, "{ not json").unwrap();
        s.adopt(how(), s.revision());
        assert!(seeded());
        restarted.save(&path).unwrap();
        s.adopt(how(), s.revision());
        assert!(!seeded());
    }

    /// A refused file is checked every 2 s: what its parse logs is logged once per content, also when a
    /// save replaces it.
    #[test]
    fn a_refused_file_logs_the_warnings_of_its_parse_once() {
        use tracing_subscriber::layer::SubscriberExt as _;
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        let text = r#"{"port": 32169, "nms_iou": 7}"#;
        // With one subscriber in the process, a warning first met on the thread of another test would
        // be off for all of them: it is met here first, and there are two.
        judge(text.as_bytes()).unwrap_err();
        let _second = tracing::Dispatch::new(tracing_subscriber::registry());
        let logged = crate::logbuf::LogBuffer::new(1000);
        let _here =
            tracing::subscriber::set_default(tracing_subscriber::registry().with(logged.clone()));
        let count = |what: &str| {
            let entries = logged.since(0, None, 1000).entries;
            entries.iter().filter(|e| e.message.contains(what)).count()
        };
        let counts = || (count("the default HTTPS port"), count("was not applied"));
        std::fs::write(&path, text).unwrap();
        for _ in 0..3 {
            s.check_disk();
            assert_eq!(counts(), (1, 1));
        }
        std::fs::write(&path, format!("{text}\n")).unwrap();
        for _ in 0..3 {
            s.check_disk();
            assert_eq!(counts(), (2, 2));
        }
        let saved = s.update("config page", set_port(4002)).unwrap();
        assert!(saved.kept.is_some());
        assert_eq!(counts(), (2, 2));
    }

    /// Every case of a one-off flag at a save: in the file, in memory before and after the edit, and
    /// what is written.
    #[test]
    fn a_one_off_flag_is_written_only_when_it_is_on_and_not_of_this_run() {
        for (file, was, now, written) in [
            (false, false, false, false),
            (false, false, true, true),
            (false, true, false, false),
            (false, true, true, false),
            (true, false, false, false),
            (true, false, true, true),
            (true, true, false, false),
            (true, true, true, true),
        ] {
            let config = |on: bool| {
                let mut c = cfg();
                c.set_one_off_flags([on, false]);
                c
            };
            let w = Writer {
                file_flags: [file, false],
                ..Writer::default()
            };
            let out = ConfigStore::for_the_file(&w, &config(was), &config(now));
            assert_eq!(
                out.one_off_flags(),
                [written, false],
                "file {file}, memory {was} -> {now}"
            );
        }
    }

    /// R1-3: a save over a refused file writes the one-off flags of the last usable file: not this
    /// run's (`--force-cpu` would become permanent), nor those of the refused text.
    #[test]
    fn a_save_over_a_refused_file_keeps_the_flags_of_the_last_usable_one() {
        for broken in [
            "{ not json",
            r#"{"nms_iou": 7, "save_ref_image": false, "force_cpu": true}"#,
        ] {
            let path = tmp();
            let file = Config {
                save_ref_image: true,
                ..cfg()
            };
            file.save(&path).unwrap();
            let run = Config {
                force_cpu: true,
                ..file
            };
            let s = ConfigStore::new(run, path.clone());
            std::fs::write(&path, broken).unwrap();
            s.check_disk();
            assert!(s.file_error().is_some());
            s.update("config page", set_port(4002)).unwrap();
            let now = Config::load(&path).unwrap();
            assert_eq!(
                (now.port, now.force_cpu, now.save_ref_image),
                (4002, false, true),
                "{broken}"
            );
            assert!(s.read().force_cpu, "this run keeps it");
        }
    }

    /// R1-5: the start and the banner give one reason; a byte order mark (some Windows editors) is
    /// no mistake for either, nor for a file caught half written.
    #[test]
    fn the_start_and_the_banner_say_the_same() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        for bytes in [
            &b"{ not json"[..],
            b"{\"port\": \"abc\"}",
            b"{\"nms_iou\": 7}",
            b"\xff\xfe{",
        ] {
            std::fs::write(&path, bytes).unwrap();
            s.check_disk();
            let shown = s.read();
            let Problem::Refused(why) = &ConfigRef::file_error(&shown).unwrap().problem else {
                panic!("{shown:?}");
            };
            let start = format!("{:#}", Config::load(&path).unwrap_err());
            assert!(start.ends_with(why.as_str()), "{start} / {why}");
            assert!(start.contains(&path.display().to_string()), "{start}");
        }
        let marked = |text: &str| [&b"\xef\xbb\xbf"[..], text.as_bytes()].concat();
        std::fs::write(&path, marked("{\"port\": 40")).unwrap();
        s.check_disk();
        std::fs::write(&path, marked(r#"{"port": 4000}"#)).unwrap();
        assert_eq!(s.check_disk().expect("adopted").source, SOURCE_DISK);
        assert_eq!((s.read().port, s.file_error()), (4000, None));
        assert_eq!(Config::load(&path).unwrap().port, 4000);
        assert_eq!(Config::parse_file(&path).unwrap().port, 4000);
        assert!(looks_incomplete(&marked("{\"port\": 40")));
    }

    #[test]
    fn invalid_values_are_not_adopted() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        // A hand edit with an out-of-range value: reported, the in-memory config stays.
        std::thread::sleep(std::time::Duration::from_millis(20));
        let text = std::fs::read_to_string(&path).unwrap().replace(
            "\"worker_queue_size\": 0",
            "\"worker_queue_size\": 1000000000",
        );
        std::fs::write(&path, text).unwrap();
        assert!(s.check_disk().is_none());
        let err = s.file_error().expect("disk error recorded");
        assert!(err.contains("worker_queue_size"), "{err}");
        assert_eq!(s.read().worker_queue_size, 0);
        assert_eq!(s.revision(), 1);
        // An edit that makes the config invalid is refused and changes nothing.
        let path2 = tmp();
        let s = ConfigStore::new(cfg(), path2.clone());
        assert!(
            s.update("x", |c| {
                c.nms_iou = 3.0;
                Ok(())
            })
            .is_err()
        );
        assert_eq!(s.read().nms_iou, 0.5);
    }

    /// A run with `--force-cpu` (or the other one-off flags) keeps them in memory, and a save from
    /// a page must not make them permanent. The retired `allow_remote_admin` is never written at
    /// all.
    #[test]
    fn one_off_flags_stay_out_of_every_save() {
        let path = tmp();
        let file = cfg();
        file.save(&path).unwrap();
        let merged = Config {
            allow_remote_admin: true,
            force_cpu: true,
            save_ref_image: true,
            ..file
        };
        let s = ConfigStore::new(merged, path.clone());
        let flags = |c: &Config| (c.force_cpu, c.save_ref_image);

        s.update("page", |c| {
            c.port = 4000;
            Ok(())
        })
        .unwrap();
        let on_disk = Config::load(&path).unwrap();
        assert_eq!(on_disk.port, 4000);
        assert_eq!(flags(&on_disk), (false, false));
        assert!(!on_disk.allow_remote_admin);
        assert!(
            !std::fs::read_to_string(&path)
                .unwrap()
                .contains("allow_remote_admin")
        );
        // This run keeps them, and the watch sees no change in the file.
        assert_eq!(flags(&s.read()), (true, true));
        assert!(s.check_disk().is_none());
        assert_eq!(flags(&s.read()), (true, true));

        // Changing one by hand is a real change: that one is saved, the others stay out.
        s.update("page", |c| {
            c.force_cpu = false;
            Ok(())
        })
        .unwrap();
        s.update("page", |c| {
            c.force_cpu = true;
            Ok(())
        })
        .unwrap();
        assert_eq!(flags(&Config::load(&path).unwrap()), (true, false));
    }

    /// A store as a start with `typed` on the command line makes it, for the file `file`.
    fn typed_store(path: &Path, file: &Config, typed: [bool; 2]) -> ConfigStore {
        file.save(path).unwrap();
        let mut run = file.clone();
        run.add_one_off_flags(typed);
        ConfigStore::with_typed(run, path.to_path_buf(), typed)
    }

    /// Edit the file by hand.
    fn edit_file(path: &Path, edit: impl FnOnce(&mut Config)) {
        let mut file = Config::load(path).unwrap();
        edit(&mut file);
        file.save(path).unwrap();
    }

    /// S4: an edit of the file by hand leaves the flags of the command line on, says nothing of
    /// them, and no later save writes them. Also when the flag was in the file too and is taken out
    /// of it.
    #[test]
    fn typed_flags_stay_on_through_an_edit_by_hand() {
        for in_the_file in [[false, false], [true, true]] {
            let path = tmp();
            let mut file = cfg();
            file.set_one_off_flags(in_the_file);
            let s = typed_store(&path, &file, [true, true]);
            edit_file(&path, |c| {
                c.nms_iou = 0.33;
                c.set_one_off_flags([false, false]);
            });
            let rec = s.check_disk().expect("adopted");
            let changed: Vec<&str> = rec.fields.iter().map(|f| f.key.as_str()).collect();
            assert_eq!(changed, ["nms_iou"], "in the file: {in_the_file:?}");
            assert_eq!(s.read().nms_iou, 0.33);
            assert_eq!(s.read().one_off_flags(), [true, true]);
            assert!(s.check_disk().is_none(), "once");
            s.update("config page", set_port(4002)).unwrap();
            let now = Config::load(&path).unwrap();
            assert_eq!((now.port, now.one_off_flags()), (4002, [false, false]));
        }
    }

    /// S4: switched off on a page, a flag of the command line is off for good, also after an edit by
    /// hand; the other one stays. Switched on again, it is in the file.
    #[test]
    fn a_typed_flag_ends_when_a_page_switches_it_off() {
        let path = tmp();
        let s = typed_store(&path, &cfg(), [true, true]);
        let force_cpu = |on: bool| {
            s.update("config page", |c| {
                c.force_cpu = on;
                Ok(())
            })
            .unwrap()
        };
        assert!(force_cpu(false).changed);
        edit_file(&path, |c| c.nms_iou = 0.33);
        assert!(s.check_disk().is_some());
        assert_eq!(s.read().one_off_flags(), [false, true]);
        assert_eq!(s.typed_flags(), [false, true]);
        force_cpu(true);
        let file = Config::load(&path).unwrap();
        assert_eq!(file.one_off_flags(), [true, false]);
        edit_file(&path, |c| c.nms_iou = 0.34);
        s.check_disk();
        assert_eq!(s.read().one_off_flags(), [true, true]);
    }

    /// S4: a restart with flags of the command line runs what the file holds: the file is the store's
    /// own then, so nobody chose the default model of a file without one, no check adopts the file
    /// and a save keeps no copy of it, nor writes the flags.
    #[test]
    fn a_restart_with_typed_flags_runs_the_file() {
        let path = tmp();
        let s = typed_store(&path, &cfg(), [true, true]);
        // No check reads the edit before the restart does.
        edit_file(&path, |c| {
            c.nms_iou = 0.33;
            c.models.clear();
        });
        let mut config = Config::load(&path).unwrap();
        config.seed_default_model();
        config.add_one_off_flags(s.typed_flags());
        s.adopt(Some((config, Restarted::Reloaded)), s.revision());
        assert!(ConfigRef::seeded(&s.read()));
        assert!(s.check_disk().is_none());
        assert_eq!(s.read().one_off_flags(), [true, true]);
        let saved = s.update("config page", set_port(4002)).unwrap();
        assert_eq!(saved.kept, None);
        let now = Config::load(&path).unwrap();
        assert_eq!((now.port, now.nms_iou), (4002, 0.33));
        assert_eq!(now.one_off_flags(), [false, false]);
    }

    /// S4: the file a restart failed with stays out, though it lacks the flags of the command line
    /// that the failed config had.
    #[test]
    fn a_file_a_restart_failed_with_stays_out_with_typed_flags() {
        let path = tmp();
        let s = typed_store(&path, &cfg(), [true, true]);
        let running = s.read().clone();
        edit_file(&path, |c| c.nms_iou = 0.33);
        let mut failed = Config::load(&path).unwrap();
        failed.add_one_off_flags(s.typed_flags());
        s.adopt(
            Some((running, Restarted::Restored(Box::new(failed)))),
            s.revision(),
        );
        assert!(s.check_disk().is_none() && s.check_disk().is_none());
        assert_eq!(s.read().nms_iou, 0.5);
        assert_eq!(s.read().one_off_flags(), [true, true]);
    }

    /// S4: a start whose file is missing (it could not be written) or refused: the first save writes
    /// no flag of the command line, but one that is on for another reason.
    #[test]
    fn the_first_save_without_a_usable_file_leaves_typed_flags_out() {
        for text in [None, Some("{ not json")] {
            let path = tmp();
            if let Some(text) = text {
                std::fs::write(&path, text).unwrap();
            }
            let run = Config {
                force_cpu: true,
                save_ref_image: true,
                ..cfg()
            };
            let s = ConfigStore::with_typed(run, path.to_path_buf(), [true, false]);
            s.update("config page", set_port(4002)).unwrap();
            let now = Config::load(&path).unwrap();
            assert_eq!((now.port, now.one_off_flags()), (4002, [false, true]));
        }
    }

    /// Flags the file itself holds are no one-off: a save keeps them. The retired
    /// `allow_remote_admin` of an old file is dropped by the first save.
    #[test]
    fn flags_in_the_file_survive_a_save() {
        let path = tmp();
        let file = Config {
            save_ref_image: true,
            ..cfg()
        };
        file.save(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let old = text.replacen('{', "{\n  \"allow_remote_admin\": true,", 1);
        std::fs::write(&path, old).unwrap();
        let loaded = Config::load(&path).unwrap();
        assert!(loaded.allow_remote_admin, "an old file is read");
        let s = ConfigStore::new(loaded, path.clone());
        s.update("page", |c| {
            c.port = 4000;
            Ok(())
        })
        .unwrap();
        let on_disk = Config::load(&path).unwrap();
        assert!(on_disk.save_ref_image);
        assert!(!on_disk.allow_remote_admin);
        assert!(
            !std::fs::read_to_string(&path)
                .unwrap()
                .contains("allow_remote_admin")
        );
    }

    #[test]
    fn adopt_on_restart() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        assert_eq!(s.generation(), 1);
        // Resource restart: same config, new generation, no bump.
        assert!(s.adopt(None, 1).is_none());
        assert_eq!((s.generation(), s.revision()), (2, 1));
        let mut c = cfg();
        c.port = 5000;
        let rec = s.adopt(Some((c, Restarted::Reloaded)), 1).unwrap();
        assert_eq!(rec.revision, 2);
        assert_eq!(s.generation(), 3);
        assert_eq!(s.read().port, 5000);
    }

    #[test]
    fn adopt_keeps_a_config_saved_during_the_restart() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        // The restart read the config at revision 1; a save lands while it builds.
        let based_on = s.revision();
        s.update("test", |c| {
            c.port = 6000;
            Ok(())
        })
        .unwrap();
        let mut stale = cfg();
        stale.port = 5000;
        assert!(
            s.adopt(Some((stale, Restarted::Reloaded)), based_on)
                .is_none()
        );
        assert_eq!(s.read().port, 6000);
        assert_eq!(s.generation(), 2);
    }

    /// An editor that truncates and rewrites in place: a poll between the two sees an empty or
    /// cut-off file, which is read again instead of being reported; once written, it applies.
    #[test]
    fn half_written_file_is_read_again() {
        let path = tmp();
        let s = ConfigStore::new(cfg(), path.clone());
        s.update("test", |_| Ok(())).unwrap();
        let mut edited = s.read().clone();
        edited.port = 4321;
        let full = serde_json::to_string_pretty(&edited).unwrap();
        for partial in ["", "  ", &full[..full.len() / 2]] {
            std::fs::write(&path, partial).unwrap();
            assert!(s.check_disk().is_none());
            assert_eq!(s.file_error(), None, "{partial:?} reported while settling");
        }
        std::fs::write(&path, &full).unwrap();
        let rec = s.check_disk().expect("the finished write applies");
        assert_eq!(rec.source, SOURCE_DISK);
        assert_eq!(s.read().port, 4321);

        // Still cut off after SETTLE: reported, with what failed and what to do.
        std::fs::write(&path, &full[..full.len() / 2]).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(SystemTime::now() - SETTLE - std::time::Duration::from_secs(1))
            .unwrap();
        assert!(s.check_disk().is_none());
        let err = s.file_error().expect("reported after SETTLE");
        assert!(err.contains("changed on disk but was not applied"), "{err}");
        assert!(err.contains("EOF while parsing"), "{err}");
        assert!(
            err.contains("keeps running with the previous config"),
            "{err}"
        );
        assert!(err.contains("re-read within 2 s"), "{err}");
        assert_eq!(s.read().port, 4321);
    }

    #[test]
    fn incomplete_json_is_told_apart_from_broken_json() {
        assert!(looks_incomplete(b""));
        assert!(looks_incomplete(b" \n"));
        assert!(looks_incomplete(b"{\"port\": 32"));
        assert!(looks_incomplete(b"{\"models\": ["));
        assert!(!looks_incomplete(b"{ not json"));
        assert!(!looks_incomplete(b"{\"port\": 1}"));
        assert!(!looks_incomplete(b"{\"port\": 1}}"));
    }

    /// The per-model fields of the night / verifier work are part of the compared config: an
    /// edit on disk to them alone is a change.
    #[test]
    fn edits_to_new_model_fields_on_disk_are_changes() {
        let path = tmp();
        let mut c = cfg();
        c.models.push(ModelConfig {
            name: Some("verifier".into()),
            path: "models/verifier.onnx".into(),
            ..Default::default()
        });
        let s = ConfigStore::new(c, path.clone());
        s.update("test", |_| Ok(())).unwrap();
        let mut v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        v["models"][1]["enabled"] = false.into();
        v["models"][0]["night_confidence_threshold"] = 0.2.into();
        v["models"][0]["verify"] = serde_json::json!({"model": "verifier"});
        std::fs::write(&path, serde_json::to_string_pretty(&v).unwrap()).unwrap();
        let rec = s.check_disk().expect("change detected");
        assert_eq!(rec.source, SOURCE_DISK);
        let keys: Vec<&str> = rec.fields.iter().map(|f| f.key.as_str()).collect();
        for k in ["enabled", "night_confidence_threshold", "verify"] {
            assert!(
                keys.iter().any(|x| x.contains(k)),
                "{k} missing from {keys:?}"
            );
        }
        let now = s.read();
        assert!(!now.models[1].enabled);
        assert_eq!(now.models[0].verify.as_ref().unwrap().model, "verifier");
    }

    #[test]
    fn disk_watch_ticks_until_cancelled_or_done() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU32, Ordering};
        let ms = std::time::Duration::from_millis;
        let n = Arc::new(AtomicU32::new(0));
        let cancel = tokio_util::sync::CancellationToken::new();
        let counter = n.clone();
        let h = spawn_disk_watch(ms(10), cancel.clone(), move || {
            counter.fetch_add(1, Ordering::SeqCst);
            true
        })
        .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while n.load(Ordering::SeqCst) < 3 {
            assert!(std::time::Instant::now() < deadline, "watch did not tick");
            std::thread::sleep(ms(5));
        }
        cancel.cancel();
        h.join().unwrap();
        let after = n.load(Ordering::SeqCst);
        std::thread::sleep(ms(50));
        assert_eq!(n.load(Ordering::SeqCst), after, "ticked after cancel");
        // A tick returning false (its state is gone) ends the thread.
        let h =
            spawn_disk_watch(ms(1), tokio_util::sync::CancellationToken::new(), || false).unwrap();
        h.join().unwrap();
    }

    /// One tick per interval over a known time, and a cancel ends a long interval within 1 s.
    #[test]
    fn disk_watch_wakes_per_interval_and_stops_at_once() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU32, Ordering};
        let ms = std::time::Duration::from_millis;
        let n = Arc::new(AtomicU32::new(0));
        let cancel = tokio_util::sync::CancellationToken::new();
        let counter = n.clone();
        let start = std::time::Instant::now();
        let h = spawn_disk_watch(ms(50), cancel.clone(), move || {
            counter.fetch_add(1, Ordering::SeqCst);
            true
        })
        .unwrap();
        std::thread::sleep(ms(525));
        // About 10 by now. A loaded machine (a CI runner) may run the thread late: wait for 3
        // (it keeps ticking, a watch that stopped after one never gets there), then cancel. The
        // upper bound is the time that really passed, so waiting longer only raises it: never
        // more than once per 50 ms (+1 for a nap that ended as the cancel came).
        let wait = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while n.load(Ordering::SeqCst) < 3 {
            assert!(
                std::time::Instant::now() < wait,
                "{} ticks in 10 s at 50 ms",
                n.load(Ordering::SeqCst)
            );
            std::thread::sleep(ms(5));
        }
        cancel.cancel();
        let elapsed = start.elapsed();
        h.join().unwrap();
        let ticks = n.load(Ordering::SeqCst);
        let most = u32::try_from(elapsed.as_millis() / 50)
            .unwrap_or(u32::MAX)
            .saturating_add(1);
        assert!(
            (3..=most).contains(&ticks),
            "{ticks} ticks in {elapsed:?} at 50 ms (at most {most})"
        );

        // Through the parent token, as at a process stop.
        let parent = tokio_util::sync::CancellationToken::new();
        let h = spawn_disk_watch(
            std::time::Duration::from_secs(600),
            parent.child_token(),
            || true,
        )
        .unwrap();
        std::thread::sleep(ms(30));
        let t = std::time::Instant::now();
        parent.cancel();
        while !h.is_finished() {
            assert!(t.elapsed() < ms(1000), "the watch did not stop within 1 s");
            std::thread::sleep(ms(5));
        }
        h.join().unwrap();
    }
}
