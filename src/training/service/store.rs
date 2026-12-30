//! The training folder's files and who owns them: opening the folder as its owner, a guest or away
//! ([`Stores::open`]), saving over nothing this queue did not read or write (`Inner::save`,
//! `Inner::merge_found`), and moving to another folder or back to one that returned
//! ([`TrainingService::set_store`], [`TrainingService::refresh`]).

use super::records::{
    RunRecord, RunState, end_busy, interrupt, left_unseen, load_bare_records, now, open_records,
};
use super::settle::{check_left, due_and_owed};
use super::{Inner, STOPPED, TrainingService, history};
use crate::sync::LockExt;
use crate::training::ledger;
use crate::training::task::{self, TaskRecord};
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

/// How long a save waits for the folder's lock ([`Inner::merge_found`]): a page that only looks whether
/// somebody holds it ([`task::queue_owned`]) has it for a moment, and is no owner.
const LOOK_GRACE: Duration = Duration::from_millis(100);

/// Why a guest queue ([`TrainingService::foreign_owner`]) takes no job and removes nothing.
pub(super) fn guest_refusal(dir: &Path) -> String {
    format!("{}; wait for it to finish, then try again", in_use(dir))
}

/// Another process's queue owns the training folder `dir`.
fn in_use(dir: &Path) -> String {
    format!(
        "another blue-onyx-prism process (a `train` command) is using the training folder {}",
        dir.display()
    )
}

/// Why the jobs shown of a training folder cannot be cancelled, finished early, paused or resumed from
/// here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForeignJobs {
    pub why: String,
    /// Another process's queue has them. What to do there is the caller's to say: Ctrl+C cancels them, and a
    /// cancelled training is lost. False: the lock file does not tell, so there may be no such process.
    pub held: bool,
}

impl ForeignJobs {
    /// Of the training folder `dir`, which another process's queue owns.
    fn of(dir: &Path) -> Self {
        Self {
            why: format!("{}, so this page cannot act on its jobs", in_use(dir)),
            held: true,
        }
    }
}

/// [`TrainingService::foreign_jobs`] before this process's queue has started: whether another
/// process's queue owns the folder of `runs`, its `runs.json`.
pub fn foreign_jobs_in(runs: &Path) -> Option<ForeignJobs> {
    let (dir, lock) = (folder_of(runs), task::queue_lock_file(runs));
    match task::queue_holder(&lock) {
        task::Holder::Nobody => None,
        task::Holder::Queue => Some(ForeignJobs::of(&dir)),
        task::Holder::Unknown(e) => Some(ForeignJobs {
            why: format!(
                "cannot tell whether another blue-onyx-prism process is using the training folder {}: \
                 {} cannot be opened or locked ({e}). Check that the service may read and write that \
                 file, then try again",
                dir.display(),
                lock.display()
            ),
            held: false,
        }),
    }
}

/// Why a `train` command does not run beside a queue that owns its folder
/// ([`TrainingService::start_owner`]).
pub fn owner_refusal(dir: &Path) -> String {
    format!(
        "the service's training queue owns {}; queue it on the Train tab, or stop the service and \
         run the command again",
        dir.display()
    )
}

#[derive(Debug, Default)]
pub(super) struct Stores {
    pub(super) runs: Option<PathBuf>,
    tasks: Option<PathBuf>,
    /// This file holds damage that could not be set aside, or another process owns it (a
    /// guest), or the folder is not there: this process does not write it
    /// ([`task::Loaded::writable`]), and its records live in memory.
    hold_runs: bool,
    hold_tasks: bool,
    /// What each file held when this queue last read or wrote it ([`task::mark`]); None: there was no
    /// file, or one with an empty list. A save replaces nothing else ([`Inner::save`]).
    seen_runs: Option<String>,
    seen_tasks: Option<String>,
    /// Why the folder cannot be used: it was not there when this queue opened it. Every job and
    /// removal is refused with it.
    pub(super) away: Option<String>,
    /// The folder's owner lock, held for as long as this is the store (None: memory only, a
    /// guest, a folder that is not there, or one whose lock cannot work, warned).
    lock: Option<task::QueueLock>,
    /// The lock was let go for that of the file at the path now, and this queue does not have that one
    /// ([`Inner::merge_found`]): the folder is another process's.
    lock_lost: bool,
    /// The ledger entries left open because the folder's drive was not there: at this queue's start
    /// ([`super::settle::settle_open`]), or when a run ended ([`Inner::drive_went`]). [`TrainingService::refresh`] has
    /// them checked once the drive is back. None for a guest and for a store moved to
    /// ([`TrainingService::set_store`]).
    pub(super) owed: Vec<ledger::Entry>,
    /// Another process's queue owns the folder: its records are read, never written, and every
    /// job and removal is refused ([`guest_refusal`]).
    pub(super) guest: bool,
}

/// What [`Stores::open`] read.
pub(super) struct Opened {
    pub(super) stores: Stores,
    pub(super) runs: Vec<RunRecord>,
    pub(super) tasks: Vec<TaskRecord>,
    /// The owner changed run records as it opened them (busy ones interrupted, histories of an
    /// older `runs.json` moved to their files, [`history::migrate`]): `runs.json` is to be saved
    /// once.
    pub(super) runs_changed: bool,
    /// Busy task records were interrupted: `tasks.json` is to be saved once.
    pub(super) tasks_changed: bool,
}

impl Opened {
    /// Log that the folder is not there.
    pub(super) fn warn_away(&self) {
        if let Some(why) = &self.stores.away {
            tracing::warn!("{why}. Until then no job starts and nothing is saved there");
        }
    }
}

impl Stores {
    /// The stores at `runs` and the records they hold. With the folder's lock (tried for
    /// `grace`) this queue is its owner: busy records a crash left are interrupted
    /// ([`open_records`]) and histories moved out ([`history::migrate`]). Held by another queue:
    /// a guest, with the records as a reader sees them ([`load_bare_records`],
    /// [`task::load_records`]). A lock that cannot work (a read-only folder, a file system
    /// without locks) is warned and the queue owns the folder without it, as before locks.
    /// A folder that is not there and is no new one ([`super::super::folder_problem_at`], which gets
    /// `data_root`) is not made: [`Self::away`].
    pub(super) fn open(runs: Option<PathBuf>, grace: Duration, data_root: Option<&Path>) -> Opened {
        let Some(path) = runs else {
            return Opened {
                stores: Self::default(),
                runs: Vec::new(),
                tasks: Vec::new(),
                runs_changed: false,
                tasks_changed: false,
            };
        };
        let dir = folder_of(&path);
        if let Some(why) = folder_problem(&dir, data_root) {
            return Self::absent(path, why);
        }
        let lock_file = task::queue_lock_file(&path);
        match task::QueueLock::try_take(&lock_file, grace) {
            Ok(Some(lock)) => Self::own(path, Some(lock)),
            Ok(None) => Self::visit(path),
            Err(e) if !dir.is_dir() => {
                let why = match super::super::folder_not_made(&dir, data_root) {
                    Some(why) => {
                        tracing::warn!("cannot make {}: {e}", dir.display());
                        without_full_stop(&why)
                    }
                    // The default folder, tried again at every look.
                    None => format!(
                        "The training folder is not available: {} cannot be made ({e}); check the \
                         permissions of the folder above it or choose another folder",
                        dir.display()
                    ),
                };
                Self::absent(path, why)
            }
            Err(e) => {
                tracing::warn!(
                    "cannot lock {} ({e}): this queue writes the training folder without the \
                     check that keeps a second blue-onyx-prism process (the service and a `train` \
                     command) from writing it too; check the permissions of the folder",
                    lock_file.display()
                );
                Self::own(path, None)
            }
        }
    }

    /// The owner's open of `runs` and `tasks.json` beside it.
    fn own(runs: PathBuf, lock: Option<task::QueueLock>) -> Opened {
        let tasks = task::tasks_file(&runs);
        let (mut run_records, interrupted) = open_records(&runs);
        let mut task_records = task::load_or_move_aside::<TaskRecord>(&tasks);
        let tasks_changed = task::interrupt_busy(&mut task_records.records) > 0;
        let migrated = history::migrate(&mut run_records.records) > 0;
        Opened {
            stores: Self {
                hold_runs: !run_records.writable,
                hold_tasks: !task_records.writable,
                seen_runs: run_records.seen,
                seen_tasks: task_records.seen,
                away: None,
                runs: Some(runs),
                tasks: Some(tasks),
                lock,
                lock_lost: false,
                owed: Vec::new(),
                guest: false,
            },
            runs: run_records.records,
            tasks: task_records.records,
            runs_changed: interrupted || migrated,
            tasks_changed,
        }
    }

    /// A guest's open: the records as the files hold them, nothing to write.
    fn visit(runs: PathBuf) -> Opened {
        let tasks = task::tasks_file(&runs);
        Opened {
            runs: load_bare_records(&runs),
            tasks: task::load_records(&tasks),
            stores: Self {
                hold_runs: true,
                hold_tasks: true,
                runs: Some(runs),
                tasks: Some(tasks),
                guest: true,
                ..Self::default()
            },
            runs_changed: false,
            tasks_changed: false,
        }
    }

    /// The open of a folder that is not there ([`Self::away`]): nothing is known, nothing is written.
    fn absent(runs: PathBuf, why: String) -> Opened {
        Opened {
            stores: Self {
                hold_runs: true,
                hold_tasks: true,
                tasks: Some(task::tasks_file(&runs)),
                runs: Some(runs),
                away: Some(why),
                ..Self::default()
            },
            runs: Vec::new(),
            tasks: Vec::new(),
            runs_changed: false,
            tasks_changed: false,
        }
    }

    /// The training folder of a guest ([`Self::guest`]).
    pub(super) fn guest_dir(&self) -> Option<PathBuf> {
        self.runs.as_deref().filter(|_| self.guest).map(folder_of)
    }

    /// These are the files of the training folder `folder`.
    pub(super) fn is_in(&self, folder: &Path) -> bool {
        self.runs.as_deref().map(folder_of).as_deref() == Some(folder)
    }

    /// `runs.json` and [`Self::seen_runs`], when this queue writes it.
    fn runs_to_write(&self) -> Option<(PathBuf, Option<String>)> {
        let path = self.runs.clone().filter(|_| !self.hold_runs)?;
        Some((path, self.seen_runs.clone()))
    }

    /// `tasks.json` and [`Self::seen_tasks`], when this queue writes it.
    fn tasks_to_write(&self) -> Option<(PathBuf, Option<String>)> {
        let path = self.tasks.clone().filter(|_| !self.hold_tasks)?;
        Some((path, self.seen_tasks.clone()))
    }

    /// This queue owns its folder and has neither read nor written a record there: a new folder, or an
    /// empty mount point whose drive comes later.
    fn never_filled(&self) -> bool {
        // A guest and a queue whose folder is not there hold both files.
        self.runs.is_some()
            && !(self.hold_runs || self.hold_tasks)
            && self.seen_runs.is_none()
            && self.seen_tasks.is_none()
    }
}

/// Why the training folder `dir` cannot be used now ([`super::super::folder_problem_at`]), without the full
/// stop, as the queue's other refusals.
pub(super) fn folder_problem(dir: &Path, data_root: Option<&Path>) -> Option<String> {
    super::super::folder_problem_at(dir, data_root).map(|why| without_full_stop(&why))
}

fn without_full_stop(why: &str) -> String {
    why.trim_end_matches('.').to_string()
}

/// What [`Inner::save`] asks of a record, a run or a task.
pub(super) struct Key<'a> {
    pub(super) id: &'a str,
    pub(super) created: &'a str,
    pub(super) finished: Option<&'a str>,
    pub(super) busy: bool,
}

fn run_key(r: &RunRecord) -> Key<'_> {
    Key {
        id: &r.id,
        created: &r.created,
        finished: r.finished.as_deref(),
        busy: r.state.is_busy(),
    }
}

fn task_key(r: &TaskRecord) -> Key<'_> {
    Key {
        id: &r.id,
        created: &r.created,
        finished: r.finished.as_deref(),
        busy: r.state.is_busy(),
    }
}

/// Whether the record `found` in the file goes over this queue's `own` of the same id: only when it
/// finished later, and never over a job of this queue that still waits or runs.
pub(super) fn goes_over(found: &Key<'_>, own: &Key<'_>) -> bool {
    !own.busy && found.finished > own.finished
}

/// The training folder of its `runs.json`.
pub(super) fn folder_of(runs: &Path) -> PathBuf {
    runs.parent().unwrap_or(runs).to_path_buf()
}

impl Inner {
    /// Save what an owner's open changed ([`Opened::runs_changed`], [`Opened::tasks_changed`];
    /// the caller holds `persist_lock`, or no other thread has the queue yet).
    pub(super) fn save_opened(&self, runs: bool, tasks: bool) {
        if runs {
            self.write_runs();
        }
        if tasks {
            self.write_tasks();
        }
    }

    /// Why the folder of the file `path` cannot be used now.
    fn folder_problem(&self, path: &Path) -> Option<String> {
        folder_problem(&folder_of(path), self.ledger.data_root())
    }

    /// [`Self::folder_problem`] of the training folder; None in memory.
    pub(super) fn store_problem(&self) -> Option<String> {
        let runs = self.stores.lock_recover().runs.clone();
        runs.and_then(|p| self.folder_problem(&p))
    }

    /// Every job and removal is refused while the folder is not there ([`Stores::away`]) or another
    /// process owns it.
    pub(super) fn refuse_unowned(&self) -> Result<(), String> {
        let away = self.stores.lock_recover().away.clone();
        match away {
            Some(why) => Err(why),
            None => self.refuse_guest(),
        }
    }

    /// Refused with [`guest_refusal`] while another process owns the folder.
    pub(super) fn refuse_guest(&self) -> Result<(), String> {
        match self.stores.lock_recover().guest_dir() {
            Some(dir) => Err(guest_refusal(&dir)),
            None => Ok(()),
        }
    }

    pub(super) fn persist(&self) {
        let _order = self.persist_lock.lock_recover();
        self.write_runs();
    }

    /// Write the runs (the caller holds `persist_lock`). The path is copied out first: `stores`
    /// is never held while `runs` is taken or the file written (the lock order on [`Inner`]).
    pub(super) fn write_runs(&self) {
        let to = self.stores.lock_recover().runs_to_write();
        if let Some((path, seen)) = to {
            let seen = self.save(&path, seen, &self.runs, run_key, |r| {
                end_busy(r);
            });
            self.stores.lock_recover().seen_runs = seen;
        }
    }

    /// Write `list` to `path` over what this queue read or wrote there last (`seen`), and over nothing
    /// else: a file with other content is loaded first ([`Self::merge_found`]). Nothing is written
    /// while that file cannot be read, or while the folder is not there (it would be made in the
    /// drive's place); the next save tries again. An empty list makes no file: without one the queue
    /// still looks for the drive's ([`Stores::never_filled`]). Returns what `path` holds now, as far as
    /// this queue knows. The caller holds `persist_lock`.
    fn save<T: Serialize + DeserializeOwned + Clone>(
        &self,
        path: &Path,
        seen: Option<String>,
        list: &Mutex<Vec<T>>,
        key: fn(&T) -> Key<'_>,
        end_busy: fn(&mut T),
    ) -> Option<String> {
        match crate::json_aside::read_retrying(path) {
            Ok(Some(b)) => {
                let found = task::mark(&b);
                if found.is_none() && list.lock_recover().is_empty() {
                    return None;
                }
                if seen != found && !self.merge_found(path, list, key, end_busy) {
                    return seen;
                }
            }
            Ok(None) => {
                if let Some(why) = self.folder_problem(path) {
                    tracing::warn!("{} is not saved for now: {why}", path.display());
                    return seen;
                }
                if list.lock_recover().is_empty() {
                    return None;
                }
            }
            Err(e) => {
                tracing::error!(
                    "{} is not saved for now, because what is in it cannot be read ({e}); check that \
                     no other program holds it",
                    path.display()
                );
                return seen;
            }
        }
        let records = list.lock_recover().clone();
        match task::save_file(path, &records) {
            // The last record was removed: nothing is saved there, as after a load ([`task::mark`]).
            Some(_) if records.is_empty() => None,
            saved => saved.or(seen),
        }
    }

    /// `path` holds a file this queue neither read nor wrote: the drive it is on was connected after
    /// the queue opened the folder, or it was put back. Its records are added to `list`, a busy one
    /// ended as at an open (`end_busy`), so that the save that follows loses none; of one that is in
    /// both, [`goes_over`] decides. Epochs an older version kept in `runs.json` stay in the record: only
    /// an open moves them to their files ([`history::migrate`]). False when the file must not be
    /// written over: another process owns the folder now, or it holds damage that could not be set
    /// aside.
    fn merge_found<T: DeserializeOwned>(
        &self,
        path: &Path,
        list: &Mutex<Vec<T>>,
        key: fn(&T) -> Key<'_>,
        end_busy: fn(&mut T),
    ) -> bool {
        // The lock in hand may be of a file under the mount. Let go first: held here, it would keep this
        // queue out too. `stores` is not held over the disk (`persist_lock` keeps others from it).
        let old = {
            let mut stores = self.stores.lock_recover();
            stores.lock_lost = true;
            stores.lock.take()
        };
        drop(old);
        let lock = match task::QueueLock::try_take(&task::queue_lock_file(path), LOOK_GRACE) {
            Ok(None) => {
                tracing::error!(
                    "{} is not saved for now: {}",
                    path.display(),
                    guest_refusal(&folder_of(path))
                );
                return false;
            }
            Ok(l) => l,
            // As in [`Stores::open`]: a folder whose lock cannot work.
            Err(_) => None,
        };
        {
            let mut stores = self.stores.lock_recover();
            stores.lock = lock;
            stores.lock_lost = false;
        }
        let mut found = task::load_or_move_aside::<T>(path);
        if !found.writable {
            return false;
        }
        // Before the list is taken: it looks at the run folders.
        found.records.iter_mut().for_each(end_busy);
        let mut taken = 0;
        let mut list = list.lock_recover();
        for r in found.records {
            match list.iter_mut().find(|own| key(own).id == key(&r).id) {
                Some(own) if !goes_over(&key(&r), &key(own)) => continue,
                Some(own) => *own = r,
                None => list.push(r),
            }
            taken += 1;
        }
        list.sort_by(|a, b| key(a).created.cmp(key(b).created));
        drop(list);
        tracing::warn!(
            "{} is not the file this training queue saved last (a drive connected since?): {taken} \
             record(s) of it are taken into the list",
            path.display()
        );
        true
    }

    /// [`Self::update`] and [`Self::persist`] as one step: a record that stops being busy is
    /// written before the store can move.
    pub(super) fn update_persist(&self, id: &str, f: impl FnOnce(&mut RunRecord)) {
        let _order = self.persist_lock.lock_recover();
        self.update(id, f);
        self.write_runs();
    }

    pub(super) fn persist_tasks(&self) {
        let _order = self.persist_lock.lock_recover();
        self.write_tasks();
    }

    /// Write the tasks (the caller holds `persist_lock`; the path copied out first, as in
    /// [`Self::write_runs`]).
    fn write_tasks(&self) {
        let to = self.stores.lock_recover().tasks_to_write();
        if let Some((path, seen)) = to {
            let seen = self.save(&path, seen, &self.tasks, task_key, |r| {
                if r.state.is_busy() {
                    task::interrupt(r);
                }
            });
            self.stores.lock_recover().seen_tasks = seen;
        }
    }

    /// [`Self::update_task`] and [`Self::persist_tasks`] as one step.
    pub(super) fn update_persist_task(&self, id: &str, f: impl FnOnce(&mut TaskRecord)) {
        let _order = self.persist_lock.lock_recover();
        self.update_task(id, f);
        self.write_tasks();
    }

    /// Mark every run and task whose state `pick` selects interrupted ([`interrupt`],
    /// [`task::interrupt`]) and write both files; returns how many.
    pub(super) fn interrupt_where(&self, pick: impl Fn(RunState) -> bool) -> usize {
        let _order = self.persist_lock.lock_recover();
        let stamp = now();
        let mut n = 0;
        for r in self
            .runs
            .lock_recover()
            .iter_mut()
            .filter(|r| pick(r.state))
        {
            // Its thread hangs, maybe on its drive: not asked here.
            r.drive_went |= left_unseen(r);
            interrupt(r);
            r.finished.get_or_insert_with(|| stamp.clone());
            n += 1;
        }
        for r in self
            .tasks
            .lock_recover()
            .iter_mut()
            .filter(|r| pick(r.state))
        {
            task::interrupt(r);
            r.finished.get_or_insert_with(|| stamp.clone());
            n += 1;
        }
        self.notify_all();
        self.write_runs();
        self.write_tasks();
        n
    }

    /// Never write `runs.json` or `tasks.json` again, and let go of the folder's lock (a stopped
    /// queue whose thread may still end a job: the files are the next queue's, in this process
    /// after an in-process restart or in another).
    pub(super) fn forget_stores(&self) {
        let _order = self.persist_lock.lock_recover();
        let old = std::mem::take(&mut *self.stores.lock_recover());
        drop(old);
        self.notify_all();
    }

    /// The training folder of the run in `run_dir`: the store's, or the one it lies in for a queue
    /// without files (or one that let go of them).
    pub(super) fn training_folder(&self, run_dir: &Path) -> Option<PathBuf> {
        let stores = self.stores.lock_recover();
        let dir = stores.runs.as_deref().unwrap_or(run_dir).parent();
        dir.map(Path::to_path_buf)
    }
}

impl TrainingService {
    /// Another process's queue owns this queue's folder: its records are shown as the files hold
    /// them, nothing is written, and every job and removal is refused until [`Self::refresh`]
    /// gets the folder's lock.
    pub fn foreign_owner(&self) -> bool {
        self.inner.stores.lock_recover().guest
    }

    /// This queue owns the folder that is at its path now. Not one that lies under the mount of a drive
    /// connected since: its lock is of the file down there, and another process may own the drive's. A
    /// folder whose lock cannot work is taken for its own.
    pub fn owns_folder(&self) -> bool {
        // The files are looked at with no lock held.
        let (path, file) = {
            let stores = self.inner.stores.lock_recover();
            match (&stores.runs, &stores.lock) {
                _ if stores.guest || stores.lock_lost => return false,
                (Some(runs), Some(lock)) => (task::queue_lock_file(runs), lock.file()),
                _ => return true,
            }
        };
        file.is_ok_and(|f| crate::fsx::names_file(&f, &path))
    }

    /// Why the jobs this queue shows cannot be cancelled, finished early, paused or resumed: they are
    /// another process's ([`Self::foreign_owner`]). None: they are its own.
    pub fn foreign_jobs(&self) -> Option<ForeignJobs> {
        let dir = self.inner.stores.lock_recover().guest_dir()?;
        Some(ForeignJobs::of(&dir))
    }

    /// A guest ([`Self::foreign_owner`]) tries once more to own its folder: with the lock it
    /// loads the folder as at start (as the owner: busy records a crash left are interrupted, the
    /// file saved); else it reads the files again, so it shows the owner's records as they stand.
    /// A queue whose folder was not there looks whether it is, and opens it the same way. So does an
    /// owner that found no record in the folder and has saved none: records that are there now came with
    /// a drive. The checkpoints that could not be checked without the drive ([`Stores::owed`]) are checked
    /// then; that is all it does for any other owner ([`Self::check_returned`]). Nothing for a memory-only
    /// or a stopped queue.
    pub fn refresh(&self) {
        // An owner's reads never wait for a save (`persist_lock`).
        let look = {
            let stores = self.inner.stores.lock_recover();
            let never_filled = stores.never_filled();
            match &stores.runs {
                Some(p) if stores.guest || stores.away.is_some() || never_filled => {
                    Some((p.clone(), stores.away.is_some(), never_filled))
                }
                _ => None,
            }
        };
        let Some((path, away, never_filled)) = look else {
            return self.check_returned();
        };
        // Asked with no lock held: a dead network drive would stop every page.
        if away && self.inner.folder_problem(&path).is_some() {
            return;
        }
        if never_filled
            && !task::holds_records(&path)
            && !task::holds_records(&task::tasks_file(&path))
        {
            return;
        }
        let order = self.inner.persist_lock.lock_recover();
        let mut runs = self.inner.runs.lock_recover();
        let mut tasks = self.inner.tasks.lock_recover();
        let mut stores = self.inner.stores.lock_recover();
        if self.stopped() || stores.runs.as_ref() != Some(&path) {
            return;
        }
        if stores.never_filled() {
            // Records whose save failed: the next save adds the file's ([`Inner::merge_found`]).
            if !(runs.is_empty() && tasks.is_empty()) {
                return;
            }
            // Its own lock would make it a guest of itself.
            stores.lock = None;
        } else if !stores.guest && stores.away.is_none() {
            return;
        }
        let owed = std::mem::take(&mut stores.owed);
        // A short look of another process at the lock must not cost the entries owed.
        let grace = if owed.is_empty() {
            Duration::ZERO
        } else {
            LOOK_GRACE
        };
        let data_root = self.inner.ledger.data_root();
        let folder = folder_of(&path);
        let mut opened = Stores::open(Some(path), grace, data_root);
        let owner = !opened.stores.guest && opened.stores.away.is_none();
        let mut due = Vec::new();
        if owner {
            (due, opened.stores.owed) = due_and_owed(&folder, data_root, &opened.runs, owed);
        } else if !opened.stores.guest {
            opened.stores.owed = owed;
        }
        // Before the records show: a retry meanwhile is told to try again shortly.
        self.inner.settling(&due);
        let save = (opened.runs_changed, opened.tasks_changed);
        (*stores, *runs, *tasks) = (opened.stores, opened.runs, opened.tasks);
        drop((stores, tasks, runs));
        if owner {
            tracing::info!("the training queue owns its folder again");
            // `order` is held: no other write can come between.
            self.inner.save_opened(save.0, save.1);
        }
        drop(order);
        check_left(&self.inner, folder, due);
        self.inner.notify_all();
    }

    /// The `runs.json` the queue keeps (None = memory only).
    pub fn store(&self) -> Option<PathBuf> {
        self.inner.stores.lock_recover().runs.clone()
    }

    /// Keep the runs in `store` (and `tasks.json` beside it) from now on: the records shown
    /// become that folder's (loaded like at start); the old folder's files stay where they are.
    /// The new folder's lock is taken before the old one is let go. A folder that is not there becomes
    /// the store too, and jobs are refused until it is ([`Self::refresh`]): the old folder must not
    /// get the records of jobs whose files go to the new one. `Ok(false)` when it already
    /// is the store; refused while a run or task is queued or running (its records belong to the
    /// old folder), and when another process's queue owns the new folder (the queue stays where
    /// it is).
    pub fn set_store(&self, store: &Path) -> Result<bool, String> {
        let _order = self.inner.persist_lock.lock_recover();
        let mut runs = self.inner.runs.lock_recover();
        let mut tasks = self.inner.tasks.lock_recover();
        let mut stores = self.inner.stores.lock_recover();
        if stores.runs.as_deref() == Some(store) {
            return Ok(false);
        }
        if self.stopped() {
            return Err(STOPPED.into());
        }
        if runs.iter().any(|r| r.state.is_busy()) || tasks.iter().any(|r| r.state.is_busy()) {
            return Err(
                "a training run, import or auto-label job is queued or running; wait for it or \
                 cancel it first"
                    .into(),
            );
        }
        let opened = Stores::open(
            Some(store.to_path_buf()),
            Duration::ZERO,
            self.inner.ledger.data_root(),
        );
        if let Some(dir) = opened.stores.guest_dir() {
            return Err(guest_refusal(&dir));
        }
        opened.warn_away();
        let save = (opened.runs_changed, opened.tasks_changed);
        // The old folder's lock goes with the old stores, after the new one was taken.
        (*stores, *runs, *tasks) = (opened.stores, opened.runs, opened.tasks);
        drop((stores, tasks, runs));
        // `_order` is held: no other write can come between.
        self.inner.save_opened(save.0, save.1);
        self.inner.notify_all();
        Ok(true)
    }

    /// Asked before every job and removal, with no lock held that a page waits for: why the training
    /// folder cannot be used now, a drive that went since included. One that is back is opened first
    /// ([`Self::refresh`]).
    pub(super) fn folder_there(&self) -> Result<(), String> {
        self.refresh();
        match self.inner.store_problem() {
            Some(why) => Err(why),
            None => Ok(()),
        }
    }
}
