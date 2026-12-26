//! Queueing: several runs, all or none ([`TrainingService::enqueue_all`]), the export of a failed run's
//! checkpoint ([`TrainingService::enqueue_retry`]) and the other jobs
//! ([`TrainingService::enqueue_task_unless`]), with what refuses a batch or a retry.

use super::records::{RunRecord, RunState, now, run_in_use};
use super::worker::Msg;
use super::{Inner, STOPPED, TrainingService};
use crate::model::name::same_model_name;
use crate::sync::LockExt;
use crate::training::job::TrainJob;
use crate::training::ledger;
use crate::training::task::{self, Task, TaskRecord};
use std::path::PathBuf;

/// Why [`TrainingService::enqueue_task_unless`] did not queue a task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotQueued {
    /// The caller's rule refused it, in the rule's words.
    Refused(String),
    /// The queue could not take it (an id already listed, the training thread gone).
    Failed(String),
}

/// Why a retry is refused while what the run left is still hashed ([`super::settle::check_left`]).
const CHECKING: &str = "is still being checked, which can take a minute for a large one; try again \
                        shortly";
/// Why a job whose message could not reach the queue's thread failed.
pub(super) const THREAD_GONE: &str = "the training thread has stopped, so this job never ran; restart the \
                           service and queue it again";

/// Why `jobs` cannot all be queued beside `runs`: one trains a model name that a queued or running
/// run trains, or that an earlier one of `jobs` does; or its id is taken.
fn refuse_batch(runs: &[RunRecord], jobs: &[TrainJob]) -> Result<(), String> {
    for (i, job) in jobs.iter().enumerate() {
        let earlier = || jobs.iter().take(i);
        if runs
            .iter()
            .any(|r| r.state.is_busy() && same_model_name(&r.name, &job.name))
        {
            return Err(format!(
                "a run training {} is already queued or running",
                job.name
            ));
        }
        if earlier().any(|e| same_model_name(&e.name, &job.name)) {
            return Err(format!(
                "two of these runs would train a model named {}; give each model only once",
                job.name
            ));
        }
        if runs.iter().any(|r| r.id == job.id) || earlier().any(|e| e.id == job.id) {
            return Err(format!("run {} exists", job.id));
        }
    }
    Ok(())
}

impl Inner {
    /// The queue's thread is gone: fail the runs `ids` that still wait for it, in one save.
    fn fail_queued(&self, ids: &[String]) {
        let _order = self.persist_lock.lock_recover();
        let mut runs = self.runs.lock_recover();
        for r in runs
            .iter_mut()
            .filter(|r| r.state == RunState::Queued && ids.contains(&r.id))
        {
            r.state = RunState::Failed;
            r.error = Some(THREAD_GONE.into());
            r.finished = Some(now());
        }
        drop(runs);
        self.runs_changed.notify_all();
        self.write_runs();
    }
}

impl TrainingService {
    /// Queue a run ([`Self::enqueue_all`] of one); returns its id.
    pub fn enqueue(&self, job: TrainJob) -> Result<String, String> {
        let id = job.id.clone();
        self.enqueue_all(vec![job]).map(|_| id)
    }

    /// Queue `jobs` in their order, all or none; returns their ids. Everything that refuses one of
    /// them ([`refuse_batch`] too) is asked before the first is recorded, and `admit` is held until
    /// the last is with the queue's thread. Without that thread every one still waiting fails.
    pub fn enqueue_all(&self, jobs: Vec<TrainJob>) -> Result<Vec<String>, String> {
        let ids: Vec<String> = jobs.iter().map(|j| j.id.clone()).collect();
        if ids.is_empty() {
            return Ok(ids);
        }
        let _admit = self.inner.admit.lock_recover();
        self.folder_there()?;
        {
            let mut runs = self.inner.runs.lock_recover();
            // Under the runs lock: a stop that comes later finds these records and marks them.
            if self.stopped() {
                return Err(STOPPED.into());
            }
            // Under the runs lock too: a store move cannot come between the check and the push.
            self.inner.refuse_unowned()?;
            refuse_batch(&runs, &jobs)?;
            // Never dropped: a run owns its folder and model, which only Remove deletes.
            runs.extend(jobs.iter().map(RunRecord::new));
        }
        self.inner.persist();
        self.inner.runs_changed.notify_all();
        let sent = jobs
            .into_iter()
            .all(|j| self.tx.send(Msg::Job(Box::new(j))).is_ok());
        if !sent {
            self.inner.fail_queued(&ids);
            return Err(match ids.len() {
                1 => THREAD_GONE.into(),
                n => format!(
                    "the training thread has stopped, so these {n} runs failed; restart the \
                     service and queue them again"
                ),
            });
        }
        Ok(ids)
    }

    /// The record of the failed run `job` would export again, or why it cannot as the queue
    /// stands.
    fn retryable<'a>(
        &self,
        runs: &'a mut [RunRecord],
        job: &TrainJob,
    ) -> Result<&'a mut RunRecord, String> {
        let id = &job.id;
        if self.stopped() {
            return Err(STOPPED.into());
        }
        self.inner.refuse_unowned()?;
        if runs
            .iter()
            .any(|r| r.state.is_busy() && same_model_name(&r.name, &job.name))
        {
            return Err(format!(
                "a run training {} is already queued or running",
                job.name
            ));
        }
        let Some(r) = runs.iter_mut().find(|r| r.id == *id) else {
            return Err(format!("no run {id}"));
        };
        if r.state != RunState::Failed {
            return Err(format!("run {id} is {}, not failed", r.describe()));
        }
        match run_in_use(r) {
            Some(why) => Err(why),
            None => Ok(r),
        }
    }

    /// The checkpoint the ledger has for the retry `job` and where it is, compared with the disk
    /// now; or why it is not loaded. Hashes it: no lock of the queue is held.
    fn kept_checkpoint(&self, job: &TrainJob) -> Result<(ledger::Checkpoint, PathBuf), String> {
        let (id, family) = (&job.id, job.request.recipe.family);
        let folder = self
            .inner
            .training_folder(&job.run_dir)
            .filter(|f| super::super::retry::is_run_dir(&job.run_dir, id, f))
            .ok_or_else(|| {
                format!(
                    "{} is not the folder of run {id} under the training folder, so nothing in it \
                     is loaded; train it again",
                    job.run_dir.display()
                )
            })?;
        // Before the ledger is read: a run that is not in here any more has its answer there.
        if self.inner.settling.lock_recover().contains(id) {
            return Err(format!("the checkpoint of run {id} {CHECKING}"));
        }
        let entries = self
            .inner
            .ledger
            .entries()
            .map_err(|e| format!("{e}. Without it no checkpoint is loaded"))?;
        let kept = ledger::kept(&entries, id, &folder, family)?.clone();
        let work = super::super::retry::work_dir(&job.run_dir);
        let path = kept
            .verify(family.trainer(), &work, &self.inner.stop)
            .map_err(|e| {
                if self.stopped() {
                    STOPPED.into()
                } else {
                    format!("{e:#}")
                }
            })?;
        Ok((kept, path))
    }

    /// Queue the export of a failed run's checkpoint ([`super::super::retry::plan_retry`]) on its own
    /// record: same id, folder and history. Refused unless the training ledger has the run as
    /// failed with exactly the checkpoint that is there ([`super::super::ledger`]), whatever the record
    /// says. A cancelled retry goes back to the failure it came from.
    pub fn enqueue_retry(&self, mut job: TrainJob) -> Result<String, String> {
        let id = job.id.clone();
        if job.export_only.is_none() {
            return Err(format!("the job of run {id} trains, it is no export retry"));
        }
        self.folder_there()?;
        // Asked before the hash as well as after it: a refusal should not take that long.
        self.retryable(&mut self.inner.runs.lock_recover(), &job)?;
        let (kept, path) = self.kept_checkpoint(&job)?;
        if let Some(x) = job.export_only.as_mut() {
            (x.kept, x.checkpoint) = (Some(kept), path);
        }
        let _admit = self.inner.admit.lock_recover();
        let before;
        {
            let mut runs = self.inner.runs.lock_recover();
            let r = self.retryable(&mut runs, &job)?;
            before = (r.percent, std::mem::take(&mut r.detail), r.finished.take());
            r.state = RunState::Queued;
            r.retrying = true;
            r.percent = 0;
        }
        self.inner.persist();
        self.inner.runs_changed.notify_all();
        if self.tx.send(Msg::Job(Box::new(job))).is_err() {
            // Back to the failure it was, its checkpoint still there to retry.
            let (percent, detail, finished) = before;
            self.inner.update_persist(&id, |r| {
                if r.state == RunState::Queued {
                    r.state = RunState::Failed;
                    r.retrying = false;
                    r.percent = percent;
                    r.detail = detail;
                    r.finished = finished;
                }
            });
            return Err(THREAD_GONE.into());
        }
        Ok(id)
    }

    /// Queue an import or auto-label task (after the runs and tasks queued before it).
    pub fn enqueue_task(&self, task: Box<dyn Task>) -> Result<String, String> {
        self.enqueue_task_unless(task, &|_| None)
            .map_err(|e| match e {
                NotQueued::Refused(m) | NotQueued::Failed(m) => m,
            })
    }

    /// [`Self::enqueue_task`], unless `refuse` answers a reason for the task list as it stands.
    /// `refuse` runs under the list's own lock, so no other enqueue comes between its decision
    /// and the queueing: two starts of a job that runs one at a time (the dataset check) cannot
    /// both pass. `refuse` gets the records only; it must take no lock of this queue.
    pub fn enqueue_task_unless(
        &self,
        task: Box<dyn Task>,
        refuse: &dyn Fn(&[TaskRecord]) -> Option<String>,
    ) -> Result<String, NotQueued> {
        let id = task.id().to_string();
        let _admit = self.inner.admit.lock_recover();
        self.folder_there().map_err(NotQueued::Failed)?;
        {
            let mut tasks = self.inner.tasks.lock_recover();
            if self.stopped() {
                return Err(NotQueued::Failed(STOPPED.into()));
            }
            self.inner.refuse_unowned().map_err(NotQueued::Failed)?;
            if let Some(why) = refuse(&tasks) {
                return Err(NotQueued::Refused(why));
            }
            if tasks.iter().any(|r| r.id == id) {
                return Err(NotQueued::Failed(format!("job {id} exists")));
            }
            tasks.push(TaskRecord::new(task.as_ref(), now()));
            task::cap_finished(&mut tasks);
        }
        self.inner.persist_tasks();
        self.inner.tasks_changed.notify_all();
        if self.tx.send(Msg::Task(task)).is_err() {
            self.inner.update_persist_task(&id, |r| {
                if r.state == RunState::Queued {
                    r.state = RunState::Failed;
                    r.error = Some(THREAD_GONE.into());
                    r.finished = Some(now());
                }
            });
            return Err(NotQueued::Failed(THREAD_GONE.into()));
        }
        Ok(id)
    }
}
