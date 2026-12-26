//! The queue's side of the training ledger ([`crate::training::ledger`]): a run's entry opened before it
//! trains and closed at its end ([`record_start`], [`record_end`]), and what an interrupted run left,
//! hashed at an owner's start ([`settle_open`]) or once the run's drive is back
//! ([`TrainingService::check_returned`]), on a thread of its own ([`check_left`]).

use super::records::{RunRecord, left_unseen, run_is_there, trained};
use super::store::{folder_of, folder_problem};
use super::{Inner, TrainingService};
use crate::storage::busy;
use crate::sync::LockExt;
use crate::training::job::{RunOutcome, TrainError, TrainJob};
use crate::training::ledger;
use crate::training::task;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

impl Inner {
    /// The runs `due` are being checked from now on.
    pub(super) fn settling(&self, due: &[Due]) {
        let ids = due.iter().map(|d| d.entry.run.clone());
        self.settling.lock_recover().extend(ids);
    }

    /// The folder of the run of `entry`, in the training folder `folder`, went away with its drive before
    /// what the run left was checked: its entry stays open, for [`TrainingService::refresh`] or the next
    /// start. Only for the next start when the queue stopped or moved meanwhile, or when `unreadable`: the
    /// folder still seems to be there, and every refresh would try again.
    fn drive_went(&self, folder: &Path, entry: ledger::Entry, unreadable: bool) {
        tracing::warn!(
            run = %entry.run,
            "{} went away before the run's checkpoint was checked: it is checked {}",
            folder.join(&entry.run).display(),
            if unreadable {
                "at the next start of the service"
            } else {
                "once its drive is connected"
            }
        );
        self.update(&entry.run, |r| r.drive_went = true);
        let mut stores = self.stores.lock_recover();
        if !unreadable && !stores.guest && stores.is_in(folder) {
            stores.owed.push(entry);
        }
    }
}

impl TrainingService {
    /// The drive went under a queue that owned its folder: of the runs it owes a check
    /// ([`super::store::Stores::owed`]), those whose folder is there again are checked now ([`check_left`]). One that
    /// another process trains is not.
    pub(super) fn check_returned(&self) {
        let (folder, owed) = {
            let stores = self.inner.stores.lock_recover();
            match &stores.runs {
                Some(runs) if !stores.owed.is_empty() => (folder_of(runs), stores.owed.clone()),
                _ => return,
            }
        };
        // Asked with no lock held, as in [`Self::refresh`].
        let back: HashSet<String> = owed
            .into_iter()
            .map(|e| e.run)
            .filter(|run| {
                let dir = folder.join(run);
                run_is_there(&dir) && !matches!(busy::probe(&dir), busy::State::Live)
            })
            .collect();
        if back.is_empty() {
            return;
        }
        let due: Vec<Due> = {
            let mut stores = self.inner.stores.lock_recover();
            // Moved or stopped meanwhile.
            if !stores.is_in(&folder) {
                return;
            }
            let (due, owed): (Vec<_>, Vec<_>) = std::mem::take(&mut stores.owed)
                .into_iter()
                .partition(|e| back.contains(&e.run));
            stores.owed = owed;
            let due = due
                .into_iter()
                .map(|entry| Due { entry, there: true })
                .collect::<Vec<_>>();
            // Before another call finds them gone from `owed`: a retry meanwhile is told to try again.
            self.inner.settling(&due);
            due
        };
        check_left(&self.inner, folder, due);
    }

    /// [`check_left`] of the entry `e`, whose run's folder was there just before.
    #[cfg(test)]
    pub(in crate::training) fn check_one(&self, folder: &Path, e: ledger::Entry) {
        let due = vec![Due {
            entry: e,
            there: true,
        }];
        self.inner.settling(&due);
        check_left(&self.inner, folder.to_path_buf(), due);
    }

    /// Block until the start has checked what run `id` left ([`settle_open`]): for a command, whose
    /// queue ends with it.
    pub fn wait_settled(&self, id: &str) {
        let mut settling = self.inner.settling.lock_recover();
        while settling.contains(id) {
            settling = self
                .inner
                .settled
                .wait(settling)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// The start of a training, on the ledger: its training folder, for [`record_end`]. None for an
/// export retry (it never writes there), and for a run that could not be recorded: it trains, but
/// has no Retry export.
pub(super) fn record_start(inner: &Inner, job: &TrainJob) -> Option<PathBuf> {
    if job.export_only.is_some() {
        return None;
    }
    let folder = inner
        .training_folder(&job.run_dir)
        .filter(|f| super::super::retry::is_run_dir(&job.run_dir, &job.id, f));
    let Some(folder) = folder else {
        tracing::warn!(
            run = %job.id,
            "{} is not this run's folder under the training folder: it gets no Retry export",
            job.run_dir.display()
        );
        return None;
    };
    match inner
        .ledger
        .open(&job.id, &folder, job.request.recipe.family)
    {
        Ok(true) => Some(folder),
        Ok(false) => {
            tracing::warn!(run = %job.id, "the training ledger has this run already: it gets no Retry export");
            None
        }
        Err(e) => {
            tracing::error!(run = %job.id, "the training ledger was not written ({e:#}): if this run fails, it gets no Retry export");
            None
        }
    }
}

/// The end of a training, on the ledger: closed when it finished or was cancelled, failed with the
/// hash of what it left. A run ended by the process's stop stays open: the next start settles it
/// ([`settle_open`]). So does one whose drive went, until the drive is back ([`Inner::drive_went`]);
/// what is changed on the drive meanwhile is trusted (the owner's decision of 2026-12-25). On the
/// queue's thread, no lock of the queue held.
pub(super) fn record_end(
    inner: &Inner,
    job: &TrainJob,
    folder: &Path,
    result: &Result<RunOutcome, TrainError>,
) {
    let family = job.request.recipe.family;
    let exiting = inner.exiting.load(Ordering::SeqCst);
    let done = match result {
        Ok(_) => inner.ledger.close(&job.id, folder),
        Err(e) if e.cancelled && !exiting => inner.ledger.close(&job.id, folder),
        Err(e) => {
            // None: a stop, before the hash or during it.
            let look = || {
                if exiting {
                    return None;
                }
                let work = super::super::retry::work_dir(&job.run_dir);
                ledger::read_failed(&job.id, family.trainer(), &work, &inner.exiting)
            };
            // A run that trained had its folder. One that did not has no checkpoint.
            let had = trained(e.stage);
            let left = match look_at(folder, inner.ledger.data_root(), &job.id, had, look) {
                Looked::Left(left) => left,
                Looked::Stopped => return,
                Looked::DriveWent { unreadable } => {
                    let entry = ledger::Entry {
                        run: job.id.clone(),
                        folder: folder.to_path_buf(),
                        family,
                        state: ledger::State::Open,
                    };
                    return inner.drive_went(folder, entry, unreadable);
                }
            };
            inner.ledger.fail(&job.id, folder, left)
        }
    };
    if let Err(e) = done {
        tracing::error!(run = %job.id, "the end of the run was not written to the training ledger ({e:#}); the next start of the service does it");
    }
}

/// What [`look_at`] found.
enum Looked {
    /// The run left this.
    Left(Option<ledger::Checkpoint>),
    /// The queue stops.
    Stopped,
    /// The run's drive went. `unreadable`: its folder still seems to be there.
    DriveWent { unreadable: bool },
}

/// What the run `run` of the training folder `folder` left, by `read` ([`ledger::read_failed`]). `had`: its
/// folder was there before. When it is not there before or after the read, its drive went, and what was read
/// says nothing. Never in the default folder of the data root, where a missing run was deleted. (Files that
/// someone deletes by hand from a chosen folder just then look the same.)
fn look_at(
    folder: &Path,
    data_root: Option<&Path>,
    run: &str,
    had: bool,
    read: impl FnOnce() -> Option<Result<Option<ledger::Checkpoint>, ledger::Unreachable>>,
) -> Looked {
    let on_drive = had && super::super::is_chosen(folder, data_root);
    let dir = folder.join(run);
    let before = run_is_there(&dir);
    let left = read();
    if on_drive && !(before && run_is_there(&dir)) {
        return Looked::DriveWent { unreadable: false };
    }
    match left {
        None => Looked::Stopped,
        Some(Err(ledger::Unreachable)) if on_drive => Looked::DriveWent { unreadable: true },
        Some(left) => Looked::Left(left.unwrap_or_default()),
    }
}

#[cfg(test)]
thread_local! {
    /// How often this thread called [`settle_open`]: what its own thread writes comes at some later time.
    pub(in crate::training) static SETTLED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// An owner's start: the folder's runs whose ledger entries are still open (the process crashed or
/// stopped under them) become failed, with the hash of what they left ([`check_left`]). A start never
/// waits for that; until a run's turn came, its retry is refused ([`super::enqueue::CHECKING`]). Nothing for a guest. A
/// run another process still trains keeps its open entry ([`super::STILL_RUNNING`]).
///
/// Without the folder's drive a checkpoint that is there would count as none for good. So every entry
/// stays open while the folder is not there ([`super::store::Stores::away`]), else the entry of each run that may be on
/// a drive ([`may_be_on_drive`]). They are owed ([`super::store::Stores::owed`]) until [`TrainingService::refresh`]
/// finds the drive, or a later start does. What is changed on the drive until then is trusted
/// (the owner's decision of 2026-12-25).
pub(super) fn settle_open(inner: &Arc<Inner>) {
    #[cfg(test)]
    SETTLED.with(|n| n.set(n.get() + 1));
    let (store, away) = {
        let stores = inner.stores.lock_recover();
        if stores.guest {
            return;
        }
        (stores.runs.clone(), stores.away.is_some())
    };
    let Some(store) = store else { return };
    let folder = folder_of(&store);
    let open = match inner.ledger.unsettled(&folder) {
        Ok(v) => v,
        Err(e) => {
            tracing::error!("{e}. Until that is solved, no failed training run can be retried");
            return;
        }
    };
    let (due, owed) = if away {
        (Vec::new(), open)
    } else {
        due_and_owed(
            &folder,
            inner.ledger.data_root(),
            &inner.runs.lock_recover(),
            open,
        )
    };
    if !owed.is_empty() {
        tracing::warn!(
            "{} interrupted training run(s) are not in {}: their checkpoints are checked once the drive \
             with them is connected",
            owed.len(),
            folder.display()
        );
        inner.stores.lock_recover().owed = owed;
    }
    inner.settling(&due);
    check_left(inner, folder, due);
}

/// Whether the run `run` of the training folder `folder`, whose ledger entry is open, may be on a drive
/// that is not connected: its folder is missing, and `runs.json` does not list it either (`listed`,
/// [`is_listed`]). The folder may be there all the same: a mount point stays, and jobs can have written
/// records into it. Never in the default folder of the data root, where a missing run was deleted.
fn may_be_on_drive(folder: &Path, data_root: Option<&Path>, run: &str, listed: bool) -> bool {
    !listed && super::super::is_chosen(folder, data_root) && !run_is_there(&folder.join(run))
}

/// Whether `runs`, a folder's records, list the run `run` as one whose folder was there: when it is
/// missing now, it was deleted.
fn is_listed(runs: &[RunRecord], run: &str) -> bool {
    runs.iter()
        .any(|r| r.id == run && !r.drive_went && !left_unseen(r))
}

/// Whether the service's start has to start the queue on `store` for the ledger's open entries `open`:
/// one can be checked now, or the folder is not there and is to be opened once it is. Not for runs alone
/// that may be on a drive while their folder is there: the queue would own it from every start on, and
/// `train` commands would be refused, also when that drive never comes back.
pub fn start_settles(store: &Path, data_root: Option<&Path>, open: &[ledger::Entry]) -> bool {
    let folder = folder_of(store);
    if open.is_empty() || folder_problem(&folder, data_root).is_some() {
        return !open.is_empty();
    }
    let runs = task::read_records::<RunRecord>(store);
    open.iter()
        .any(|e| !may_be_on_drive(&folder, data_root, &e.run, is_listed(&runs, &e.run)))
}

/// An open ledger entry to check now ([`check_left`]).
pub(super) struct Due {
    entry: ledger::Entry,
    /// The run's folder was there: when it is not any more, its drive went.
    there: bool,
}

/// `open`, the open entries of the folder `folder` with the records `runs`: those to check now and those
/// that wait for a drive ([`may_be_on_drive`]). A run another process still trains is in neither.
pub(super) fn due_and_owed(
    folder: &Path,
    data_root: Option<&Path>,
    runs: &[RunRecord],
    open: Vec<ledger::Entry>,
) -> (Vec<Due>, Vec<ledger::Entry>) {
    let (mut due, mut owed) = (Vec::new(), Vec::new());
    for entry in open {
        let dir = folder.join(&entry.run);
        if may_be_on_drive(folder, data_root, &entry.run, is_listed(runs, &entry.run)) {
            owed.push(entry);
        } else if !matches!(busy::probe(&dir), busy::State::Live) {
            due.push(Due {
                there: run_is_there(&dir),
                entry,
            });
        }
    }
    (due, owed)
}

/// Hash what the runs `due` of `folder` left and write it to the ledger, on a thread of its own. Their
/// ids are in [`Inner::settling`] already. One not reached when the queue stops keeps its open entry, as
/// does one whose folder goes meanwhile ([`Inner::drive_went`]).
pub(super) fn check_left(inner: &Arc<Inner>, folder: PathBuf, due: Vec<Due>) {
    if due.is_empty() {
        return;
    }
    /// The runs whose turn has not come. However the thread ends, nobody waits for them any more.
    struct Over(Arc<Inner>, Vec<String>);
    impl Over {
        fn reached(&mut self, run: &str) {
            self.1.retain(|r| r != run);
            self.0.settling.lock_recover().remove(run);
            self.0.settled.notify_all();
        }
    }
    impl Drop for Over {
        fn drop(&mut self) {
            let mut settling = self.0.settling.lock_recover();
            for run in &self.1 {
                settling.remove(run);
            }
            drop(settling);
            self.0.settled.notify_all();
        }
    }
    let mut over = Over(
        Arc::clone(inner),
        due.iter().map(|d| d.entry.run.clone()).collect(),
    );
    let spawned = std::thread::Builder::new()
        .name("training-ledger".into())
        .spawn(move || {
            let inner = Arc::clone(&over.0);
            for Due { entry: e, there } in due {
                let dir = folder.join(&e.run);
                let work = super::super::retry::work_dir(&dir);
                let read =
                    || ledger::read_failed(&e.run, e.family.trainer(), &work, &inner.stop);
                match look_at(&folder, inner.ledger.data_root(), &e.run, there, read) {
                    Looked::Stopped => return,
                    Looked::Left(left) => {
                        if let Err(x) = inner.ledger.fail(&e.run, &folder, left) {
                            tracing::error!(run = %e.run, "the training ledger was not written ({x:#}): restart the service to retry this run's export");
                        }
                        over.reached(&e.run);
                    }
                    Looked::DriveWent { unreadable } => {
                        // First: once it is owed again, a refresh may have it checked.
                        over.reached(&e.run);
                        inner.drive_went(&folder, e, unreadable);
                    }
                }
            }
        });
    if let Err(e) = spawned {
        tracing::error!(
            "checking the checkpoints of interrupted training runs did not start ({e}); restart the service to retry them"
        );
    }
}
