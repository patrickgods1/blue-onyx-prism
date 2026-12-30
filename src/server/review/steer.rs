//! What steers the Review queue's Recommended order from outside its rows ([`snapshot`], one
//! [`Steer`] per `GET /v1/review/next`, handed to the review index and the walk alike): the
//! measured recall of the newest trained models ([`recall`]), the folder's parked spots
//! ([`spots`]) and the camera days held out for good ([`heldout_listed`]). Nothing here runs a walk
//! on the request path, and nothing here writes a file.
//!
//! Held-out days. The `camera/date` keys of the review folder's `heldout-days.json`
//! ([`crate::collect::labels::heldout::parse`], read only: never written, locked or moved aside
//! here), one cached entry keyed on the file's (path, modification time, length) like the recall's.
//! A missing file lists nothing; a newer or damaged one lists nothing too, with a warning once per
//! change of the key, and the order then holds out the hash split's days alone (an export refuses
//! such a file, so no export follows it until it is fixed). One that cannot be read lists nothing for
//! now and is read again at the next request, since neither its time nor its length changes when it can be
//! read again (one warning until then); so is a `runs.json` that cannot be read. A list read again that
//! is the same keeps its `Arc`.
//!
//! Recall. A [`Measured`] from `runs.json` through [`crate::training::bench::measured_recall`],
//! one cached entry keyed on `runs.json`'s (path, modification time, length): a request costs one
//! `stat` while nothing changed, and the table is rebuilt only after the training queue saved a run
//! (it rewrites the whole file). Records come from the started queue, else from the file through
//! the pure [`crate::training::task::try_read_records`] ([`crate::server::train::runs::records_read_only`]):
//! a damaged `runs.json` is no measured run here, and is never renamed, moved aside or written (the
//! queue deals with it when it starts). A missing file, or one without measured runs, is None,
//! logged once per change of the key; never an error to the request.
//!
//! Spots. The static spots of the folder's reviewed frames ([`SpotCache`]), by the export's rules
//! ([`crate::collect::labels::need::spot_obs`]: no reviewed frame with a pending box or a label off
//! the class list): from the review index's reviewed rows when the folder has a built index
//! ([`crate::collect::labels::index::reviewed_obs`], no label file read), rebuilt when those rows
//! changed and the last build is [`SPOTS_INDEXED_EVERY`] old; neutral (empty) while a folder that
//! takes an index has none built yet; else walked ([`crate::collect::labels::queue::reviewed_obs`],
//! a small folder) at most every [`SPOTS_EVERY`]. Both make the observations through the one
//! function, at the same whole-pixel geometry, so a spot near [`statics::SPOT_IOU`] is the same
//! either way. A rebuild that finds the same table serves the old `Arc` on, so the index's
//! per-shard need cache keeps its parts. A request serves the last table built for the folder and
//! class list, empty (so neutral: no box counts as parked) until the first is in; so the order may
//! shift a little when a new table lands. Builds run on one background thread at a time; one asked
//! for while another runs is remembered (the latest) and run after it; a build that panics keeps
//! the old table and waits its interval before the next try (a guard). In tests the build runs on
//! the request's thread at every ask that is due, the intervals zero, so an answer never depends
//! on a thread's timing; the decision ([`refresh_due`]) and the builder ([`build`]) are the
//! service's.

use crate::collect::labels::need::Steer;
use crate::collect::labels::recall::Measured;
use crate::collect::labels::statics;
use crate::server::AppState;
use crate::server::walk_cache::wanted_key;
use crate::sync::LockExt;
use crate::training::service::RunRecord;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

/// Least time between two builds of a folder's spot table without an index.
pub const SPOTS_EVERY: Duration = Duration::from_secs(10 * 60);
/// Least time between two builds from the index's rows, while they change.
pub const SPOTS_INDEXED_EVERY: Duration = Duration::from_secs(60);

/// What steers the Recommended order of the folder under review `dir` for the class list
/// (`classes`, `hidden`) now: one snapshot for the whole request.
pub(super) fn snapshot(
    state: &AppState,
    dir: &Path,
    classes: &[String],
    hidden: &[String],
) -> Arc<Steer> {
    Arc::new(Steer {
        recall: recall(state),
        spots: spots(dir, classes, hidden),
        heldout_listed: Some(heldout_listed(dir)),
    })
}

/// A spot table to build: for which folder and class list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Job {
    /// The folder and class list.
    pub key: String,
    /// The index rows' stamp when asked (None: no built index).
    pub stamp: Option<u64>,
    pub dir: PathBuf,
    pub classes: Vec<String>,
    pub hidden: Vec<String>,
}

/// The table last built for one key.
#[derive(Debug)]
struct SpotSlot {
    /// The stamp of the rows it was built from (None: walked, or neutral).
    stamp: Option<u64>,
    /// When it was built (or a build of it last failed).
    at: Instant,
    table: Arc<statics::Table>,
    /// Dropped by a rescan ([`forget_spots`]), or built from files read before one: due without
    /// waiting its interval, once its rows changed (or at once without an index).
    forgotten: bool,
}

/// Keys kept at once (folders and class lists): one is in use, the others are switches back.
const SLOTS: usize = 4;

#[derive(Debug, Default)]
struct Slots {
    slots: HashMap<String, SpotSlot>,
    building: bool,
    /// The latest build asked for while one ran.
    queued: Option<Job>,
    /// Bumped by [`forget_spots`]: a build that began before keeps its table forgotten.
    epoch: u64,
}

impl Slots {
    /// Keep `table` for `key`, built from rows of `stamp`: the old `Arc` when it is the same
    /// table. At most [`SLOTS`] keys, the oldest let go.
    fn store(&mut self, key: &str, stamp: Option<u64>, table: statics::Table) {
        let table = match self.slots.get(key) {
            Some(old) if *old.table == table => old.table.clone(),
            _ => Arc::new(table),
        };
        self.slots.insert(
            key.to_string(),
            SpotSlot {
                stamp,
                at: Instant::now(),
                table,
                forgotten: false,
            },
        );
        while self.slots.len() > SLOTS {
            let Some(oldest) = self
                .slots
                .iter()
                .min_by_key(|(_, s)| s.at)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.slots.remove(&oldest);
        }
    }

    /// The table of `job`'s key now (empty when none), and whether a build of it is due.
    fn ask(&self, job: &Job, every: Duration) -> (Arc<statics::Table>, bool) {
        let slot = self.slots.get(&job.key);
        let table = slot.map(|s| s.table.clone()).unwrap_or_default();
        // A forgotten table is as old as can be: due when its rows changed, or without rows.
        let age = |s: &SpotSlot| {
            if s.forgotten {
                Duration::MAX
            } else {
                s.at.elapsed()
            }
        };
        let due = refresh_due(slot.map(|s| (s.stamp, age(s))), job.stamp, every);
        (table, due)
    }

    /// Forget the tables of the folder `dir` ([`forget_spots`]).
    fn forget(&mut self, dir: &Path) {
        self.epoch = self.epoch.wrapping_add(1);
        // Every key of the folder starts so ([`wanted_key`]).
        let prefix = format!("{}\u{1f}", dir.display());
        for (key, slot) in &mut self.slots {
            if key.starts_with(&prefix) {
                slot.forgotten = true;
            }
        }
    }
}

/// Whether the table of a key is to be built again: `built` = the stamp it was built from and its
/// age (None: never built), `stamp` = the rows' stamp now (None: no built index). Never built:
/// yes. Younger than `every`: no. Else, with no stamp (a walked folder) yes, and with one, yes when
/// the rows changed since.
pub(super) fn refresh_due(
    built: Option<(Option<u64>, Duration)>,
    stamp: Option<u64>,
    every: Duration,
) -> bool {
    match built {
        None => true,
        Some((_, age)) if age < every => false,
        Some((was, _)) => stamp.is_none() || was != stamp,
    }
}

/// The spot tables of the process (see the module docs): one build at a time, the latest asked
/// for run next, a panicking build waiting its interval.
#[derive(Debug)]
pub(super) struct SpotCache {
    slots: Mutex<Option<Slots>>,
}

/// On a build that did not finish (a panic): no longer building, and the key's last try is now,
/// its old table and stamp kept, so the next try waits `every`.
struct Building<'a> {
    cache: &'a SpotCache,
    key: String,
    done: bool,
}

impl Drop for Building<'_> {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let mut guard = self.cache.slots.lock_recover();
        let s = guard.get_or_insert_with(Slots::default);
        s.building = false;
        s.queued = None;
        match s.slots.get_mut(&self.key) {
            Some(slot) => slot.at = Instant::now(),
            None => {
                s.slots.insert(
                    self.key.clone(),
                    SpotSlot {
                        stamp: None,
                        at: Instant::now(),
                        table: Arc::default(),
                        forgotten: false,
                    },
                );
            }
        }
    }
}

/// What builds a table: the stamp of the rows it came from and the table.
pub(super) type Builder<'a> = &'a dyn Fn(&Job) -> (Option<u64>, statics::Table);

impl SpotCache {
    pub(super) const fn new() -> Self {
        Self {
            slots: Mutex::new(None),
        }
    }

    /// The table to serve for `job` now, and the job to build (the caller runs it with
    /// [`Self::run`] on a thread) when one is due ([`refresh_due`]). While a build runs, `job` is
    /// remembered for after it.
    pub(super) fn get(&self, job: Job, every: Duration) -> (Arc<statics::Table>, Option<Job>) {
        let mut guard = self.slots.lock_recover();
        let s = guard.get_or_insert_with(Slots::default);
        let (table, due) = s.ask(&job, every);
        if !due {
            return (table, None);
        }
        if s.building {
            s.queued = Some(job);
            return (table, None);
        }
        s.building = true;
        (table, Some(job))
    }

    /// Build `job` with `build`, then the latest job asked for meanwhile, until none is left.
    pub(super) fn run(&self, mut job: Job, build: Builder<'_>) {
        loop {
            let mut guard = Building {
                cache: self,
                key: job.key.clone(),
                done: false,
            };
            let epoch = self
                .slots
                .lock_recover()
                .get_or_insert_with(Slots::default)
                .epoch;
            let (stamp, table) = build(&job);
            let next = {
                let mut g = self.slots.lock_recover();
                let s = g.get_or_insert_with(Slots::default);
                s.store(&job.key, stamp, table);
                if s.epoch != epoch
                    && let Some(slot) = s.slots.get_mut(&job.key)
                {
                    // A rescan during the build: what it read may be from before.
                    slot.forgotten = true;
                }
                let next = s.queued.take().filter(|q| *q != job);
                if next.is_none() {
                    s.building = false;
                }
                next
            };
            guard.done = true;
            drop(guard);
            match next {
                Some(n) => job = n,
                None => return,
            }
        }
    }

    /// [`Self::get`] and, when due, the build on this thread (tests: no other build is waited
    /// for), then the key's table.
    #[cfg(test)]
    pub(super) fn get_now(
        &self,
        job: Job,
        every: Duration,
        build: Builder<'_>,
    ) -> Arc<statics::Table> {
        let due = {
            let mut guard = self.slots.lock_recover();
            guard.get_or_insert_with(Slots::default).ask(&job, every).1
        };
        if due {
            let (stamp, table) = build(&job);
            self.slots
                .lock_recover()
                .get_or_insert_with(Slots::default)
                .store(&job.key, stamp, table);
        }
        self.table_of(&job.key).unwrap_or_default()
    }

    /// Forget the tables of `dir` ([`forget_spots`]).
    fn forget(&self, dir: &Path) {
        self.slots
            .lock_recover()
            .get_or_insert_with(Slots::default)
            .forget(dir);
    }

    /// The table last built for `key`, if any.
    #[cfg(test)]
    fn table_of(&self, key: &str) -> Option<Arc<statics::Table>> {
        self.slots
            .lock_recover()
            .as_ref()
            .and_then(|s| s.slots.get(key))
            .map(|s| s.table.clone())
    }
}

/// The spot table of `job` and the stamp of the rows it came from (see the module docs): the
/// index's rows when it is built, neutral while a folder that takes an index has none yet, else a
/// walk.
pub(super) fn build(job: &Job) -> (Option<u64>, statics::Table) {
    use crate::collect::labels::{index, queue};
    let wanted = (job.classes.clone(), job.hidden.clone());
    if let Some((stamp, obs)) = index::reviewed_obs(&job.dir, Some(&wanted)) {
        return (Some(stamp), statics::Table::build(obs));
    }
    if index::building(&job.dir, Some(&wanted)) {
        return (None, statics::Table::default());
    }
    let all = queue::candidates(&job.dir, queue::QueueSource::All);
    if index::takes_index(all.len()) {
        // Its index comes with the first Next: a walk of a big folder is not this table's.
        return (None, statics::Table::default());
    }
    let w = crate::collect::labels::bulk::Wanted {
        classes: &job.classes,
        hidden: &job.hidden,
    };
    (
        None,
        statics::Table::build(queue::reviewed_obs(&job.dir, all, &w)),
    )
}

static SPOTS: SpotCache = SpotCache::new();

/// The folder `dir` was rescanned: its spot tables are due again without waiting their
/// interval: a walked folder's at the next Next, an indexed one's once the index's walk of
/// everything changed its rows. Each keeps serving its table until the new one is in; a build
/// running now stores what it found, still due ([`SpotSlot::forgotten`]).
pub(super) fn forget_spots(dir: &Path) {
    SPOTS.forget(dir);
}

/// The job of `dir` and the class list now.
fn job_of(dir: &Path, classes: &[String], hidden: &[String]) -> Job {
    let wanted = (classes.to_vec(), hidden.to_vec());
    let stamp = crate::collect::labels::index::rows_version(dir, Some(&wanted));
    Job {
        key: wanted_key(dir, classes, hidden),
        stamp,
        dir: dir.to_path_buf(),
        classes: wanted.0,
        hidden: wanted.1,
    }
}

/// The interval of `job` (see the module docs; zero in tests).
fn every_of(job: &Job) -> Duration {
    if cfg!(test) {
        Duration::ZERO
    } else if job.stamp.is_some() {
        SPOTS_INDEXED_EVERY
    } else {
        SPOTS_EVERY
    }
}

/// The parked spots of `dir`'s reviewed frames for the class list, built on the request's thread
/// in tests (see the module docs).
#[cfg(test)]
pub(super) fn spots(dir: &Path, classes: &[String], hidden: &[String]) -> Arc<statics::Table> {
    let job = job_of(dir, classes, hidden);
    let every = every_of(&job);
    SPOTS.get_now(job, every, &build)
}

/// The parked spots of `dir`'s reviewed frames for the class list (see the module docs).
#[cfg(not(test))]
pub(super) fn spots(dir: &Path, classes: &[String], hidden: &[String]) -> Arc<statics::Table> {
    let job = job_of(dir, classes, hidden);
    let every = every_of(&job);
    let (table, due) = SPOTS.get(job, every);
    if let Some(job) = due {
        let key = job.key.clone();
        let spawned = std::thread::Builder::new()
            .name("review-spots".into())
            .spawn(move || {
                // A walk for the page: never ahead of detections for the CPU.
                crate::backend::priority::lower_this_thread(
                    crate::backend::priority::ThreadRole::Background,
                );
                SPOTS.run(job, &build);
            });
        if let Err(e) = spawned {
            tracing::warn!(
                "review queue: no thread to find the parked spots ({e}), so the order counts \
                 every box as unparked for now; it tries again on the next Next"
            );
            // As a build that failed: not building, the next try after the interval.
            drop(Building {
                cache: &SPOTS,
                key,
                done: false,
            });
        }
    }
    table
}

/// What the cached table was built from.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Key {
    path: PathBuf,
    modified: Option<SystemTime>,
    len: u64,
}

/// The one cached table (None = the file was missing, could not be read or measured nothing).
struct Entry {
    /// None = missing, or could not be read: a file that is there is read at the next ask.
    key: Option<Key>,
    path: PathBuf,
    value: Option<Arc<Measured>>,
}

static CACHE: Mutex<Option<Entry>> = Mutex::new(None);

/// The measured recall of the training runs of the current config (see the module docs).
pub fn recall(state: &AppState) -> Option<Arc<Measured>> {
    let path = crate::training::runs_file(&state.config_read());
    cached(&CACHE, &path, || {
        crate::server::train::runs::records_read_only(state)
    })
}

/// The key of `path` now; None when it is missing, is no regular file (unlike
/// [`crate::benchmark::search::file_stamp`]) or cannot be looked at. A file that is there may still fail to
/// be read: what the callers do then is theirs.
fn key_of(path: &Path) -> Option<Key> {
    let m = std::fs::metadata(path).ok().filter(|m| m.is_file())?;
    Some(Key {
        path: path.to_path_buf(),
        modified: m.modified().ok(),
        len: m.len(),
    })
}

/// [`recall`] over `cache` for the `runs.json` at `path`, reading the records with `read` only
/// when the key changed or the last read failed.
fn cached(
    cache: &Mutex<Option<Entry>>,
    path: &Path,
    read: impl FnOnce() -> std::io::Result<Vec<RunRecord>>,
) -> Option<Arc<Measured>> {
    let mut key = key_of(path);
    let mut c = cache.lock_recover();
    if let Some(e) = c.as_ref()
        && e.path == path
        && e.key == key
    {
        return e.value.clone();
    }
    let records = key.as_ref().map(|_| read());
    let value = match records {
        None => {
            tracing::debug!(
                "no {}: the Review queue has no measured recall to steer by",
                path.display()
            );
            None
        }
        Some(Err(e)) => {
            tracing::debug!(
                "{} cannot be read ({e}): the Review queue has no measured recall to steer by until \
                 it can",
                path.display()
            );
            key = None;
            None
        }
        Some(Ok(records)) => {
            let v = crate::training::bench::measured_recall(&records).map(Arc::new);
            if v.is_none() {
                tracing::debug!(
                    "{} holds no finished run with per-class held-out recall: the Review queue \
                     has no measured recall to steer by",
                    path.display()
                );
            }
            v
        }
    };
    *c = Some(Entry {
        key,
        path: path.to_path_buf(),
        value: value.clone(),
    });
    value
}

/// The one cached list of held-out days.
struct Listed {
    /// As [`Entry::key`].
    key: Option<Key>,
    path: PathBuf,
    /// The last read failed, and the log says so.
    unread: bool,
    value: Arc<BTreeSet<String>>,
}

static LISTED: Mutex<Option<Listed>> = Mutex::new(None);

/// The camera days `heldout-days.json` of the review folder `dir` lists (see the module docs).
pub fn heldout_listed(dir: &Path) -> Arc<BTreeSet<String>> {
    listed_in(&LISTED, dir)
}

/// [`heldout_listed`] over `cache`.
fn listed_in(cache: &Mutex<Option<Listed>>, dir: &Path) -> Arc<BTreeSet<String>> {
    use crate::collect::labels::heldout;
    let path = dir.join(heldout::FILE);
    let mut key = key_of(&path);
    let mut c = cache.lock_recover();
    if let Some(e) = c.as_ref()
        && e.path == path
        && e.key == key
    {
        return e.value.clone();
    }
    let bytes = key.as_ref().map(|_| std::fs::read(&path));
    let mut unread = false;
    let read = match bytes {
        None => BTreeSet::new(),
        Some(Ok(bytes)) => match heldout::parse(&path, &bytes) {
            Ok(file) => file.keys(),
            Err(e) => {
                tracing::warn!(
                    "review queue: {e:#}. Until it reads, the Recommended order holds out only the \
                     days the export's hash split does"
                );
                BTreeSet::new()
            }
        },
        Some(Err(e)) => {
            let told = c.as_ref().is_some_and(|l| l.path == path && l.unread);
            if !told {
                tracing::warn!(
                    "review queue: {} cannot be read ({e}). Until it can, the Recommended order holds \
                     out only the days the export's hash split does",
                    path.display()
                );
            }
            (key, unread) = (None, true);
            BTreeSet::new()
        }
    };
    let value = match c.as_ref() {
        Some(e) if e.path == path && *e.value == read => e.value.clone(),
        _ => Arc::new(read),
    };
    *c = Some(Listed {
        key,
        path,
        unread,
        value: value.clone(),
    });
    value
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
