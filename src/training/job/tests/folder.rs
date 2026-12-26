//! A training folder on a drive that is not there when the queue opens it, or that goes and comes back
//! ([`TrainingService::refresh`]): the runs and tasks on the drive are never saved over, no job starts
//! meanwhile, and nothing makes the folder in the drive's place.

use super::*;
use crate::test_dirs::TempDir;
use crate::training::ledger::{Entry, State};
use crate::training::service::RUNS_FILE;
use crate::training::task;

const WAIT: Duration = Duration::from_secs(30);

/// `<tmp>/data` (the data root) and `<tmp>/drive`, which is not made.
struct Place {
    tmp: TempDir,
}

impl Place {
    fn new(tag: &str) -> Self {
        let tmp = TempDir::new(tag);
        std::fs::create_dir(tmp.join("data")).unwrap();
        Self { tmp }
    }

    fn data(&self) -> PathBuf {
        self.tmp.join("data")
    }

    fn drive(&self) -> PathBuf {
        self.tmp.join("drive")
    }

    /// The service's start, with `folder` as its training folder.
    fn start(&self, folder: &Path, fake: TrainFake) -> Arc<TrainingService> {
        let fake = Arc::new(fake);
        TrainingService::start_with(
            fake.clone(),
            fake,
            Arc::new(NoHooks),
            Some(folder.join(RUNS_FILE)),
            Ledger::in_root(&self.data()),
        )
    }

    /// A run to queue in `folder`.
    fn job(&self, folder: &Path) -> TrainJob {
        let mut j = job(
            &self.data(),
            TrainFamily::Yolo26,
            "n",
            mps(),
            Platform::MACOS_ARM64,
        );
        j.run_dir = folder.join(&j.id);
        j
    }

    /// Make `folder` with what earlier starts left there: the runs `old-1` and `old-2`, the task
    /// `old-task`.
    fn fill(&self, folder: &Path) {
        let run = |id: &str, created: &str| {
            serde_json::json!({
                "id": id, "name": id, "created": created, "request": self.job(folder).request,
                "device": "mps", "state": "done", "stage": null, "step": 8, "steps": 8,
                "percent": 100, "detail": "", "run_dir": folder.join(id),
            })
        };
        let runs = [
            run("old-1", "2020-10-01T10:00:00Z"),
            run("old-2", "2020-10-02T10:00:00Z"),
        ];
        let tasks = serde_json::json!([{
            "id": "old-task", "kind": "import", "title": "import", "state": "done",
            "created": "2020-10-01T09:00:00Z", "step": 1, "steps": 1, "percent": 100,
        }]);
        std::fs::create_dir_all(folder).unwrap();
        let store = folder.join(RUNS_FILE);
        std::fs::write(&store, serde_json::to_vec(&runs).unwrap()).unwrap();
        std::fs::write(task::tasks_file(&store), tasks.to_string()).unwrap();
    }

    /// What is on the drive is mounted over the folder `drive`: another folder at the same path.
    #[cfg(unix)]
    fn mount(&self, folder: &Path) {
        std::fs::rename(self.drive(), self.tmp.join("under the mount")).unwrap();
        self.fill(folder);
    }
}

/// `x`, in the file of runs or tasks: its `state`, its `finished` time, and `note` as its result.
fn both(file: &Path, state: &str, finished: Option<&str>, note: Option<&str>, more: bool) {
    let mut v: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    v.truncate(1);
    let mut x = v[0].clone();
    x["id"] = "x".into();
    x["state"] = state.into();
    x["finished"] = finished.into();
    x["registered"] = note.into();
    x["summary"] = note.into();
    if !more {
        v.clear();
    }
    v.push(x);
    std::fs::write(file, serde_json::to_vec(&v).unwrap()).unwrap();
}

/// The ids in the file itself.
fn ids_in(file: &Path) -> Vec<String> {
    let v: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    v.iter()
        .map(|r| r["id"].as_str().unwrap().to_string())
        .collect()
}

fn runs_in(folder: &Path) -> Vec<String> {
    ids_in(&folder.join(RUNS_FILE))
}

fn tasks_in(folder: &Path) -> Vec<String> {
    ids_in(&folder.join(task::TASKS_FILE))
}

fn until(what: &str, done: impl Fn() -> bool) {
    let deadline = Instant::now() + WAIT;
    while !done() {
        assert!(Instant::now() < deadline, "waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Wait until `runs.json` itself says that run `id` got as far as `done` asks: the queue shows a change
/// before it saved it, and a test that then replaces the file or its folder would race with that save.
fn until_saved(folder: &Path, id: &str, done: impl Fn(&service::RunRecord) -> bool) {
    until("the save", || {
        service::load_records(&folder.join(RUNS_FILE))
            .iter()
            .any(|r| r.id == id && done(r))
    });
}

fn stop(svc: &TrainingService) {
    assert!(svc.stop_for_exit(Instant::now() + WAIT));
}

/// Case A of N130, without a click: the service starts before the drive is there, the drive comes, the
/// service stops. Both files are what they were, byte for byte.
#[test]
fn a_start_without_the_drive_and_a_stop_with_it_leave_the_records_alone() {
    let p = Place::new("folder-a");
    let folder = p.drive().join("training");
    let svc = p.start(&folder, TrainFake::new());
    assert!(!p.drive().exists(), "nothing is made in the drive's place");
    p.fill(&folder);
    let files = || {
        (
            std::fs::read(folder.join(RUNS_FILE)).unwrap(),
            std::fs::read(folder.join(task::TASKS_FILE)).unwrap(),
        )
    };
    let before = files();
    stop(&svc);
    assert_eq!(files(), before);
}

/// Case B of N130: a job asked for while the drive is away is refused with the folder's name and makes
/// nothing. With the drive back the records show, and the next run is added to them.
#[test]
fn a_job_waits_for_the_drive_and_is_added_to_the_records_on_it() {
    let p = Place::new("folder-b");
    let folder = p.drive().join("training");
    let svc = p.start(&folder, TrainFake::new());
    let j = p.job(&folder);
    let e = svc.enqueue(j.clone()).unwrap_err();
    assert!(
        e.starts_with("The training folder is not available") && e.contains("connect the drive"),
        "{e}"
    );
    assert!(e.contains(&folder.display().to_string()), "{e}");
    assert_eq!(svc.remove("old-1").unwrap_err(), e);
    assert_eq!(svc.remove_with_files("old-1", |_| Ok(())).unwrap_err(), e);
    assert!(svc.records().is_empty() && svc.tasks().is_empty());
    assert!(!p.drive().exists(), "nothing is made in the drive's place");

    p.fill(&folder);
    svc.refresh();
    let ids: Vec<String> = svc.records().into_iter().map(|r| r.id).collect();
    assert_eq!(ids, ["old-1", "old-2"]);
    assert_eq!(svc.tasks().len(), 1);
    assert!(task::queue_owned(&folder.join(task::QUEUE_LOCK_FILE)));
    let id = svc.enqueue(j).unwrap();
    assert_eq!(svc.wait(&id, WAIT).unwrap().state, RunState::Done);
    assert_eq!(runs_in(&folder), ["old-1", "old-2", id.as_str()]);
    stop(&svc);
    assert_eq!(runs_in(&folder), ["old-1", "old-2", id.as_str()]);
    assert_eq!(tasks_in(&folder), ["old-task"]);
}

/// The core of N130 on every system: the files change under a queue that owns the folder. A job adds
/// itself to the file that is there, and a stop on a folder that was empty at the start leaves it.
#[test]
fn a_save_never_replaces_a_file_the_queue_did_not_read() {
    let p = Place::new("folder-replaced");
    let folder = p.drive().join("training");
    p.fill(&folder);
    let svc = p.start(&folder, TrainFake::new());
    let store = folder.join(RUNS_FILE);
    let other = std::fs::read_to_string(&store)
        .unwrap()
        .replace("old-2", "new-2");
    std::fs::write(&store, other).unwrap();
    let id = svc.enqueue(p.job(&folder)).unwrap();
    svc.wait(&id, WAIT).unwrap();
    stop(&svc);
    let mut ids = runs_in(&folder);
    ids.sort();
    let mut want = ["old-1", "old-2", "new-2", id.as_str()];
    want.sort_unstable();
    assert_eq!(ids, want);

    let empty = p.tmp.join("empty");
    std::fs::create_dir(&empty).unwrap();
    let svc = p.start(&empty, TrainFake::new());
    p.fill(&empty);
    stop(&svc);
    assert_eq!(runs_in(&empty), ["old-1", "old-2"]);
    assert_eq!(tasks_in(&empty), ["old-task"]);
}

/// A run or task in the list and in the file: the one that finished later stays, with its results.
#[test]
fn of_a_record_in_both_the_one_that_finished_later_stays() {
    const EARLY: Option<&str> = Some("2020-10-03T10:00:00Z");
    const LATE: Option<&str> = Some("2020-10-03T12:00:00Z");
    for (done_in_file, failed_at) in [(true, None), (true, EARLY), (false, EARLY), (false, None)] {
        let p = Place::new("folder-both");
        let folder = p.drive().join("training");
        p.fill(&folder);
        let files = [folder.join(RUNS_FILE), folder.join(task::TASKS_FILE)];
        let write = |done: bool, more: bool| {
            for f in &files {
                if done {
                    both(f, "done", LATE, Some("the result"), more);
                } else {
                    both(f, "failed", failed_at, None, more);
                }
            }
        };
        write(!done_in_file, true);
        let svc = p.start(&folder, TrainFake::new());
        // Without the other record, so that it is another file in every case.
        write(done_in_file, false);
        stop(&svc);
        let tag = format!("done in the file: {done_in_file}, failed at {failed_at:?}");
        let store = folder.join(RUNS_FILE);
        let runs = service::load_records(&store);
        let run = runs.iter().find(|r| r.id == "x").unwrap();
        assert_eq!(run.state, RunState::Done, "{tag}");
        assert_eq!(run.registered.as_deref(), Some("the result"), "{tag}");
        assert_eq!(runs.len(), 2, "{tag}");
        let tasks = task::load_records(&task::tasks_file(&store));
        let task = tasks.iter().find(|r| r.id == "x").unwrap();
        assert_eq!(task.state, RunState::Done, "{tag}");
        assert_eq!(task.summary.as_deref(), Some("the result"), "{tag}");
        assert_eq!(tasks.len(), 2, "{tag}");
    }
}

/// A queue with nothing to save makes no file, so it goes on looking for the drive's.
#[test]
fn an_empty_list_makes_no_file() {
    let p = Place::new("folder-nothing");
    let folder = p.drive();
    std::fs::create_dir(&folder).unwrap();
    let svc = p.start(&folder, TrainFake::new());
    stop(&svc);
    assert!(!folder.join(RUNS_FILE).exists());
    assert!(!folder.join(task::TASKS_FILE).exists());
}

/// Version 0.3.0 left files with an empty list under the mount: they are nothing saved, so the drive's
/// records show without a restart, or are added to those of a job queued before. So is the file of a
/// queue whose last run was removed.
#[test]
fn a_file_with_an_empty_list_is_nothing_saved() {
    let p = Place::new("folder-empty-lists");
    let folder = p.drive().join("training");
    std::fs::create_dir_all(&folder).unwrap();
    let empty = || {
        for f in [RUNS_FILE, task::TASKS_FILE] {
            std::fs::write(folder.join(f), "[]").unwrap();
        }
    };
    empty();
    let svc = p.start(&folder, TrainFake::new());
    svc.refresh();
    assert!(svc.records().is_empty());
    p.fill(&folder);
    svc.refresh();
    assert_eq!((svc.records().len(), svc.tasks().len()), (2, 1));
    stop(&svc);

    empty();
    let svc = p.start(&folder, TrainFake::new());
    let id = svc.enqueue(p.job(&folder)).unwrap();
    until_saved(&folder, &id, |r| r.state == RunState::Done);
    p.fill(&folder);
    stop(&svc);
    assert_eq!(runs_in(&folder), ["old-1", "old-2", id.as_str()]);
    assert_eq!(tasks_in(&folder), ["old-task"]);

    // Without a job: the end of one saves the empty list once more, over a file that already has none.
    p.fill(&folder);
    std::fs::write(folder.join(task::TASKS_FILE), "[]").unwrap();
    let svc = p.start(&folder, TrainFake::new());
    for id in ["old-1", "old-2"] {
        svc.remove(id).unwrap();
    }
    assert!(runs_in(&folder).is_empty());
    p.fill(&folder);
    svc.refresh();
    assert_eq!((svc.records().len(), svc.tasks().len()), (2, 1));
    stop(&svc);
}

/// A chosen folder that cannot be made (its parent is read-only) is refused with the words of the
/// pages, and not tried again: only the folder itself ends that.
#[cfg(unix)]
#[test]
fn a_chosen_folder_that_cannot_be_made_is_not_tried_again() {
    use std::os::unix::fs::PermissionsExt;
    let p = Place::new("folder-read-only");
    let folder = p.drive().join("training");
    std::fs::create_dir(p.drive()).unwrap();
    let mode = |m| std::fs::set_permissions(p.drive(), PermissionsExt::from_mode(m)).unwrap();
    mode(0o555);
    // Permissions do not hold root back: nothing to test then.
    if std::fs::create_dir(p.drive().join("probe")).is_ok() {
        return;
    }
    let svc = p.start(&folder, TrainFake::new());
    mode(0o755);
    let page = crate::training::folder_problem_at(&folder, Some(&p.data())).unwrap();
    let e = svc.enqueue(p.job(&folder)).unwrap_err();
    assert_eq!(format!("{e}."), page);
    assert!(!folder.exists());
    std::fs::create_dir(&folder).unwrap();
    let id = svc.enqueue(p.job(&folder)).unwrap();
    assert_eq!(svc.wait(&id, WAIT).unwrap().state, RunState::Done);
    stop(&svc);
}

/// Case A where the mount point is a folder the service may write in (Linux): the start takes it for
/// a new training folder. `training.dir` below the mount point, and the mount point itself.
#[cfg(unix)]
#[test]
fn a_drive_mounted_over_an_empty_folder_keeps_its_records_at_the_stop() {
    for below in [true, false] {
        let p = Place::new("folder-a-mount");
        std::fs::create_dir(p.drive()).unwrap();
        let folder = if below {
            p.drive().join("training")
        } else {
            p.drive()
        };
        let svc = p.start(&folder, TrainFake::new());
        p.mount(&folder);
        stop(&svc);
        assert_eq!(runs_in(&folder), ["old-1", "old-2"], "below: {below}");
        assert_eq!(tasks_in(&folder), ["old-task"], "below: {below}");
    }
}

/// Case B there: the records show once the drive is mounted, and the next run is added to them.
#[cfg(unix)]
#[test]
fn a_drive_mounted_over_an_empty_folder_is_opened_and_added_to() {
    let p = Place::new("folder-b-mount");
    std::fs::create_dir(p.drive()).unwrap();
    let folder = p.drive().join("training");
    let svc = p.start(&folder, TrainFake::new());
    p.mount(&folder);
    svc.refresh();
    assert_eq!(svc.records().len(), 2);
    assert_eq!(svc.tasks().len(), 1);
    assert!(!svc.foreign_owner(), "not a guest of itself");
    assert!(task::queue_owned(&folder.join(task::QUEUE_LOCK_FILE)));
    let id = svc.enqueue(p.job(&folder)).unwrap();
    svc.wait(&id, WAIT).unwrap();
    stop(&svc);
    assert_eq!(runs_in(&folder), ["old-1", "old-2", id.as_str()]);
    assert_eq!(tasks_in(&folder), ["old-task"]);
}

/// The drive is mounted while a run already trains in the folder under it. The run goes on as it is,
/// and its record is added to those of the drive. While another process owns the folder on the drive,
/// nothing is written there; the first save after that does it.
#[cfg(unix)]
#[test]
fn a_drive_mounted_under_a_running_job_gets_its_record_added() {
    for owned in [false, true] {
        let p = Place::new("folder-running");
        std::fs::create_dir(p.drive()).unwrap();
        let folder = p.drive().join("training");
        let hang = TrainFake {
            hang: true,
            ..TrainFake::new()
        };
        let svc = p.start(&folder, hang);
        let id = svc.enqueue(p.job(&folder)).unwrap();
        until_saved(&folder, &id, |r| r.stage == Some(TrainStage::Train));
        p.mount(&folder);
        let store = folder.join(RUNS_FILE);
        let before = std::fs::read(&store).unwrap();
        let other = owned.then(|| {
            task::QueueLock::try_take(&task::queue_lock_file(&store), Duration::ZERO)
                .unwrap()
                .unwrap()
        });
        svc.refresh();
        assert_eq!(svc.record(&id).unwrap().state, RunState::Running);
        // A pause saves at once, on this thread.
        assert!(svc.pause(&id));
        if let Some(other) = other {
            assert_eq!(std::fs::read(&store).unwrap(), before, "not ours to write");
            assert!(!svc.owns_folder(), "the other process has it");
            drop(other);
        } else {
            assert_eq!(runs_in(&folder), ["old-1", "old-2", id.as_str()]);
            assert!(svc.owns_folder(), "the drive's lock is this queue's now");
        }
        assert!(svc.cancel(&id));
        assert_eq!(svc.wait(&id, WAIT).unwrap().state, RunState::Cancelled);
        stop(&svc);
        assert_eq!(
            runs_in(&folder),
            ["old-1", "old-2", id.as_str()],
            "owned: {owned}"
        );
        assert_eq!(tasks_in(&folder), ["old-task"], "owned: {owned}");
    }
}

/// The drive goes while the queue owns its folder: jobs are refused, neither they nor a save make the
/// folder again, and with the drive back everything goes on.
#[cfg(unix)]
#[test]
fn a_folder_that_goes_later_is_not_made_again() {
    let p = Place::new("folder-goes");
    let folder = p.drive().join("training");
    p.fill(&folder);
    let svc = p.start(&folder, TrainFake::new());
    let unplugged = p.tmp.join("unplugged");
    std::fs::rename(&folder, &unplugged).unwrap();
    let j = p.job(&folder);
    let e = svc.enqueue(j.clone()).unwrap_err();
    assert!(e.starts_with("The training folder is not available"), "{e}");
    assert!(!folder.exists());
    std::fs::rename(&unplugged, &folder).unwrap();
    let id = svc.enqueue(j).unwrap();
    until_saved(&folder, &id, |r| r.state == RunState::Done);
    std::fs::rename(&folder, &unplugged).unwrap();
    stop(&svc);
    assert!(!folder.exists(), "a stop does not make it either");
    assert_eq!(runs_in(&unplugged), ["old-1", "old-2", id.as_str()]);
}

/// The drive goes while a run waits for its turn: that run ends as failed with the folder's name, and
/// does not make its folder in the drive's place.
#[cfg(unix)]
#[test]
fn a_queued_run_does_not_make_the_folder_when_its_turn_comes() {
    let p = Place::new("folder-queued");
    let folder = p.drive().join("training");
    p.fill(&folder);
    let hang = TrainFake {
        hang: true,
        ..TrainFake::new()
    };
    let svc = p.start(&folder, hang);
    let first = svc.enqueue(p.job(&folder)).unwrap();
    let mut j = p.job(&folder);
    j.name.push_str("-next");
    let next = svc.enqueue(j).unwrap();
    // The first run writes nothing more after its epoch.
    let epochs = folder.join(&first).join("history.jsonl");
    until("the first run's epoch", || {
        std::fs::read_to_string(&epochs).is_ok_and(|t| t.ends_with('\n'))
    });
    let unplugged = p.tmp.join("unplugged");
    std::fs::rename(p.drive(), &unplugged).unwrap();
    assert!(svc.cancel(&first));
    let r = svc.wait(&next, WAIT).unwrap();
    assert_eq!(r.state, RunState::Failed);
    let e = r.error.unwrap();
    assert!(
        e.starts_with("Not started: The training folder is not available"),
        "{e}"
    );
    assert!(!p.drive().exists(), "nothing is made in the drive's place");
    std::fs::rename(&unplugged, p.drive()).unwrap();
    stop(&svc);
    assert_eq!(
        runs_in(&folder),
        ["old-1", "old-2", first.as_str(), next.as_str()]
    );
}

/// A fresh install: the default folder is made, and made again after somebody deleted it.
#[test]
fn the_default_folder_is_made_whenever_it_is_missing() {
    let p = Place::new("folder-default");
    let folder = p.data().join("training");
    for _start in 0..2 {
        let svc = p.start(&folder, TrainFake::new());
        assert!(folder.is_dir());
        let id = svc.enqueue(p.job(&folder)).unwrap();
        svc.wait(&id, WAIT).unwrap();
        stop(&svc);
        assert_eq!(runs_in(&folder), [id.as_str()]);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}

/// `training.dir` written into the config file by hand: made in a folder that is there; else jobs are
/// refused until somebody makes it.
#[test]
fn a_new_chosen_folder_is_made_only_in_a_folder_that_is_there() {
    let p = Place::new("folder-new");
    let new = p.tmp.join("runs");
    let svc = p.start(&new, TrainFake::new());
    let id = svc.enqueue(p.job(&new)).unwrap();
    svc.wait(&id, WAIT).unwrap();
    stop(&svc);
    assert_eq!(runs_in(&new), [id.as_str()]);

    let deep = p.tmp.join("a/runs");
    let svc = p.start(&deep, TrainFake::new());
    let e = svc.enqueue(p.job(&deep)).unwrap_err();
    assert!(e.contains("create this folder if it is new"), "{e}");
    assert!(!p.tmp.join("a").exists());
    std::fs::create_dir_all(&deep).unwrap();
    let id = svc.enqueue(p.job(&deep)).unwrap();
    svc.wait(&id, WAIT).unwrap();
    stop(&svc);
    assert_eq!(runs_in(&deep), [id.as_str()]);
}

/// With the drive away another folder can be chosen, which is what the refusal advises; and a folder
/// that is not there can become the store (the config file names it), where jobs are refused.
#[test]
fn the_folder_can_be_changed_while_it_is_away() {
    let p = Place::new("folder-change");
    let folder = p.drive().join("training");
    let svc = p.start(&folder, TrainFake::new());
    let good = p.tmp.join("good");
    std::fs::create_dir(&good).unwrap();
    let moved = svc.while_idle(&|_, _| None, || svc.set_store(&good.join(RUNS_FILE)));
    assert_eq!(moved, Ok(Ok(true)));
    let id = svc.enqueue(p.job(&good)).unwrap();
    svc.wait(&id, WAIT).unwrap();
    assert_eq!(svc.set_store(&folder.join(RUNS_FILE)), Ok(true));
    assert!(svc.records().is_empty());
    let e = svc.enqueue(p.job(&folder)).unwrap_err();
    assert!(e.starts_with("The training folder is not available"), "{e}");
    stop(&svc);
    assert!(!p.drive().exists());
    assert_eq!(runs_in(&good), [id.as_str()]);
}

/// A `train` command with the drive away ends with the reason, makes nothing and leaves the ledger's
/// open entries open.
#[test]
fn a_command_is_refused_while_the_folder_is_away() {
    let p = Place::new("folder-cli");
    let folder = p.drive().join("training");
    let ledger = Ledger::in_root(&p.data());
    assert!(ledger.open("r", &folder, TrainFamily::Yolo26).unwrap());
    let fake = Arc::new(TrainFake::new());
    let settled = service::SETTLED.get();
    let e = TrainingService::start_owner(
        fake.clone(),
        fake,
        Arc::new(NoHooks),
        folder.join(RUNS_FILE),
        Ledger::in_root(&p.data()),
    )
    .unwrap_err();
    assert!(e.starts_with("The training folder is not available"), "{e}");
    assert!(e.contains(&folder.display().to_string()), "{e}");
    assert!(!p.drive().exists());
    assert_eq!(service::SETTLED.get(), settled, "nothing is to be settled");
    assert_eq!(ledger.entries().unwrap()[0].state, State::Open);
}

/// A run that trains in a folder on the drive when the service stops; its entry in the ledger is open.
struct Interrupted {
    p: Place,
    folder: PathBuf,
    job: TrainJob,
}

impl Interrupted {
    fn new(tag: &str) -> Self {
        let p = Place::new(tag);
        let folder = p.drive().join("training");
        std::fs::create_dir(p.drive()).unwrap();
        Self::in_folder(p, folder)
    }

    fn in_folder(p: Place, folder: PathBuf) -> Self {
        let job = p.job(&folder);
        let svc = p.start(
            &folder,
            TrainFake {
                checkpoint: true,
                hang: true,
                ..TrainFake::new()
            },
        );
        svc.enqueue(job.clone()).unwrap();
        let best = job.run_dir.join("work/run/weights/best.pt");
        until("the checkpoint", || best.is_file());
        stop(&svc);
        let it = Self { p, folder, job };
        assert_eq!(it.state(), State::Open);
        it
    }

    fn entry(&self, run: &str) -> Entry {
        let v = Ledger::in_root(&self.p.data()).entries().unwrap();
        v.into_iter().find(|e| e.run == run).unwrap()
    }

    fn state(&self) -> State {
        self.entry(&self.job.id).state
    }

    fn unplug(&self) {
        std::fs::rename(self.p.drive(), self.p.tmp.join("unplugged")).unwrap();
    }

    fn plug(&self) {
        std::fs::rename(self.p.tmp.join("unplugged"), self.p.drive()).unwrap();
    }

    /// The entry stays open on `svc`, and a retry is told to restart the service.
    fn left_alone(&self, svc: &TrainingService) {
        svc.wait_settled(&self.job.id);
        assert_eq!(self.state(), State::Open);
        let e = svc.enqueue_retry(retry_of(&self.job)).unwrap_err();
        assert!(e.contains("Restart the service, then try again"), "{e}");
    }
}

/// N131: starts without the drive leave an interrupted run's entry open. Once the drive is back its
/// checkpoint is checked, without a restart, and the retry works. An entry opened since the start is none
/// of its business.
#[test]
fn a_run_interrupted_before_a_start_without_the_drive_can_be_retried_once_it_is_back() {
    let it = Interrupted::new("folder-ledger");
    it.unplug();
    for _ in 0..2 {
        let svc = it.p.start(&it.folder, TrainFake::new());
        svc.wait_settled(&it.job.id);
        stop(&svc);
        assert_eq!(it.state(), State::Open);
    }
    let svc = it.p.start(&it.folder, TrainFake::new());
    svc.refresh();
    let e = svc.enqueue_retry(retry_of(&it.job)).unwrap_err();
    assert!(e.starts_with("The training folder is not available"), "{e}");
    assert_eq!(it.state(), State::Open);
    let ledger = Ledger::in_root(&it.p.data());
    ledger
        .open("later", &it.folder, TrainFamily::Yolo26)
        .unwrap();
    it.plug();
    std::fs::create_dir(it.folder.join("later")).unwrap();
    can_be_retried(&it, &svc);
    svc.wait_settled("later");
    assert_eq!(it.entry("later").state, State::Open);
}

/// The same with a training folder that is there, empty, while the drive is away (a mount point): the
/// queue owns it, and looks for the drive's records.
#[cfg(unix)]
#[test]
fn a_run_interrupted_before_a_start_on_an_empty_mount_point_can_be_retried_too() {
    let it = Interrupted::new("folder-ledger-mount");
    it.unplug();
    std::fs::create_dir_all(&it.folder).unwrap();
    let svc = it.p.start(&it.folder, TrainFake::new());
    assert!(svc.owns_folder());
    svc.refresh();
    svc.wait_settled(&it.job.id);
    assert_eq!(it.state(), State::Open);
    std::fs::rename(it.p.drive(), it.p.tmp.join("under the mount")).unwrap();
    it.plug();
    can_be_retried(&it, &svc);
}

/// A run trained in the mount point while the drive was away: the folder has records then, but not the
/// interrupted run's. Its entry still waits for the drive.
#[test]
fn records_written_without_the_drive_do_not_cost_an_interrupted_run_its_checkpoint() {
    let it = Interrupted::new("folder-ledger-records");
    it.unplug();
    std::fs::create_dir_all(&it.folder).unwrap();
    let mut j = it.p.job(&it.folder);
    j.name = "other".into();
    let svc = it.p.start(&it.folder, TrainFake::new());
    let id = svc.enqueue(j).unwrap();
    let r = svc.wait(&id, WAIT).unwrap();
    assert_eq!(r.state, RunState::Done, "{}", r.describe());
    stop(&svc);
    drop(svc);
    let svc = it.p.start(&it.folder, TrainFake::new());
    svc.wait_settled(&it.job.id);
    assert_eq!(it.state(), State::Open);
    stop(&svc);
    drop(svc);
    std::fs::rename(it.p.drive(), it.p.tmp.join("under the mount")).unwrap();
    it.plug();
    let svc = it.p.start(&it.folder, TrainFake::new());
    can_be_retried(&it, &svc);
}

/// The drive goes while the checkpoint is checked: the entry stays open for the next start.
#[test]
fn a_drive_that_goes_during_the_check_leaves_the_entry_open() {
    let it = Interrupted::new("folder-ledger-goes");
    it.unplug();
    let svc = it.p.start(&it.p.tmp.join("elsewhere"), TrainFake::new());
    svc.check_one(&it.folder, it.entry(&it.job.id));
    svc.wait_settled(&it.job.id);
    assert_eq!(it.state(), State::Open);
    stop(&svc);
    it.plug();
    let svc = it.p.start(&it.folder, TrainFake::new());
    can_be_retried(&it, &svc);
}

/// The drive of `it` is back: `svc` checks the checkpoint and exports it.
fn can_be_retried(it: &Interrupted, svc: &TrainingService) {
    svc.refresh();
    svc.wait_settled(&it.job.id);
    let state = it.state();
    assert!(
        matches!(
            state,
            State::Failed {
                checkpoint: Some(_)
            }
        ),
        "{state:?}"
    );
    svc.enqueue_retry(retry_of(&it.job)).unwrap();
    let r = svc.wait(&it.job.id, WAIT).unwrap();
    assert_eq!(r.state, RunState::Done, "{}", r.describe());
    stop(svc);
}

/// The drive comes back, but this is not the folder's owner since the start: another process has it
/// then, or the queue was moved to the folder while it was away. The next start checks the entry.
#[test]
fn a_drive_that_comes_back_settles_nothing_for_a_guest_or_after_a_move() {
    let it = Interrupted::new("folder-ledger-guest");
    let store = it.folder.join(RUNS_FILE);
    it.unplug();
    let svc = it.p.start(&it.folder, TrainFake::new());
    it.plug();
    let other = task::QueueLock::try_take(&task::queue_lock_file(&store), Duration::ZERO)
        .unwrap()
        .unwrap();
    svc.refresh();
    assert!(svc.foreign_owner());
    svc.wait_settled(&it.job.id);
    assert_eq!(it.state(), State::Open);
    drop(other);
    svc.refresh();
    assert!(!svc.foreign_owner());
    it.left_alone(&svc);
    stop(&svc);
    drop(svc);

    it.unplug();
    let svc = it.p.start(&it.p.tmp.join("elsewhere"), TrainFake::new());
    assert!(svc.set_store(&store).unwrap());
    it.plug();
    svc.refresh();
    assert_eq!(svc.records().len(), 1, "the folder is open");
    it.left_alone(&svc);
    stop(&svc);

    let svc = it.p.start(&it.folder, TrainFake::new());
    can_be_retried(&it, &svc);
}

/// A run that is listed but whose folder is gone was deleted, and so was one in the default folder, listed
/// or not: no checkpoint, for good.
#[test]
fn an_interrupted_run_whose_folder_was_deleted_has_no_checkpoint() {
    let gone = |it: Interrupted, delete: &Path| {
        std::fs::remove_dir_all(delete).unwrap();
        let svc = it.p.start(&it.folder, TrainFake::new());
        svc.wait_settled(&it.job.id);
        assert_eq!(it.state(), State::Failed { checkpoint: None });
        stop(&svc);
    };
    let it = Interrupted::new("folder-ledger-gone");
    let dir = it.job.run_dir.clone();
    gone(it, &dir);
    let p = Place::new("folder-ledger-default");
    let folder = p.data().join("training");
    let it = Interrupted::in_folder(p, folder.clone());
    gone(it, &folder);
}

/// A run in training whose checkpoint is written. With `needs_work` it fails once its folder goes, else it
/// waits for the stop.
#[cfg(unix)]
fn training(p: Place, folder: PathBuf, fake: TrainFake) -> (Interrupted, Arc<TrainingService>) {
    let job = p.job(&folder);
    let fake = TrainFake {
        checkpoint: true,
        hang: true,
        ..fake
    };
    let svc = p.start(&folder, fake);
    svc.enqueue(job.clone()).unwrap();
    // The run writes nothing more after its epoch.
    let epochs = job.run_dir.join("history.jsonl");
    until("the run's epoch", || {
        std::fs::read_to_string(&epochs).is_ok_and(|t| t.ends_with('\n'))
    });
    (Interrupted { p, folder, job }, svc)
}

/// The drive goes while a run trains: the run fails, and its entry stays open. With the drive back the
/// checkpoint is checked without a restart, and the retry works.
#[cfg(unix)]
#[test]
fn a_run_whose_drive_goes_while_it_trains_can_be_retried_once_it_is_back() {
    let p = Place::new("folder-goes-training");
    let folder = p.drive().join("training");
    std::fs::create_dir(p.drive()).unwrap();
    let fake = TrainFake {
        needs_work: true,
        ..TrainFake::new()
    };
    let (it, svc) = training(p, folder, fake);
    it.unplug();
    let r = svc.wait(&it.job.id, WAIT).unwrap();
    assert_eq!(r.state, RunState::Failed);
    assert_eq!(it.state(), State::Open);
    svc.refresh();
    let e = svc.enqueue_retry(retry_of(&it.job)).unwrap_err();
    assert!(e.starts_with("The training folder is not available"), "{e}");
    assert_eq!(it.state(), State::Open);
    assert!(!it.p.drive().exists(), "nothing is made in its place");
    it.plug();
    can_be_retried(&it, &svc);
}

/// The same where a mount point stays, and the queue saves its records into it, the run's among them: a
/// start that finds them there does not take the run for deleted. Not when it failed after its trainer made
/// its folder again there, not when it was stopped, and not when the process crashed under it.
#[cfg(unix)]
#[test]
fn records_saved_in_a_drives_place_do_not_make_its_run_a_deleted_one() {
    for end in ["failed", "stopped", "crashed"] {
        let p = Place::new("folder-goes-mount");
        let folder = p.drive().join("training");
        std::fs::create_dir(p.drive()).unwrap();
        let fake = TrainFake {
            needs_work: end == "failed",
            makes_work_again: true,
            ..TrainFake::new()
        };
        let (it, svc) = training(p, folder, fake);
        let id = it.job.id.as_str();
        it.unplug();
        if end == "failed" {
            let r = svc.wait(id, WAIT).unwrap();
            assert_eq!(r.state, RunState::Failed);
        } else {
            let e = svc.finish(id).unwrap_err();
            assert!(e.contains("is not there"), "{e}");
            assert!(!it.p.drive().exists(), "Finish now does not make it");
        }
        std::fs::create_dir_all(&it.folder).unwrap();
        stop(&svc);
        drop(svc);
        let store = it.folder.join(RUNS_FILE);
        assert_eq!(runs_in(&it.folder), [id]);
        if end == "crashed" {
            let mut v: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&store).unwrap()).unwrap();
            let r = v[0].as_object_mut().unwrap();
            assert!(r.remove("drive_went").is_some());
            r.insert("state".into(), "running".into());
            std::fs::write(&store, v.to_string()).unwrap();
        }
        assert_eq!(it.state(), State::Open, "{end}");
        let data = it.p.data();
        let open = [it.entry(id)];
        assert!(!service::start_settles(&store, Some(&data), &open), "{end}");

        let svc = it.p.start(&it.folder, TrainFake::new());
        svc.wait_settled(id);
        assert_eq!(it.state(), State::Open, "{end}");
        // The drive over it, while the service runs.
        std::fs::rename(it.p.drive(), it.p.tmp.join("under the mount")).unwrap();
        it.plug();
        can_be_retried(&it, &svc);
    }
}

/// In the default folder there is no drive to wait for: a run whose folder goes while it trains was
/// deleted, for good.
#[cfg(unix)]
#[test]
fn a_run_deleted_from_the_default_folder_while_it_trains_has_no_checkpoint() {
    let p = Place::new("folder-goes-default");
    let folder = p.data().join("training");
    let fake = TrainFake {
        needs_work: true,
        ..TrainFake::new()
    };
    let (it, svc) = training(p, folder, fake);
    std::fs::rename(&it.job.run_dir, it.p.tmp.join("deleted")).unwrap();
    let r = svc.wait(&it.job.id, WAIT).unwrap();
    assert_eq!(r.state, RunState::Failed);
    assert_eq!(it.state(), State::Failed { checkpoint: None });
    stop(&svc);
}

/// A run that fails before it trains, here before it has a folder, left nothing on any drive: no
/// checkpoint, for good.
#[test]
fn a_run_that_never_trained_does_not_wait_for_a_drive() {
    let p = Place::new("folder-never-trained");
    let folder = p.drive().join("training");
    p.fill(&folder);
    let fake = Arc::new(TrainFake::new());
    let svc = TrainingService::start_with(
        fake.clone(),
        fake,
        Arc::new(NameTaken),
        Some(folder.join(RUNS_FILE)),
        Ledger::in_root(&p.data()),
    );
    let id = svc.enqueue(p.job(&folder)).unwrap();
    let r = svc.wait(&id, WAIT).unwrap();
    assert_eq!(r.state, RunState::Failed);
    assert!(!folder.join(&id).exists());
    let v = Ledger::in_root(&p.data()).entries().unwrap();
    let e = v.into_iter().find(|e| e.run == id).unwrap();
    assert_eq!(e.state, State::Failed { checkpoint: None });
    stop(&svc);
}

/// A run's folder goes while its checkpoint is checked, under a queue that owns the training folder: it is
/// checked once the folder is there again. No other open entry is, and one whose run is removed with its
/// files is closed.
#[test]
fn a_check_the_drive_broke_off_is_made_up_for_without_a_restart() {
    let p = Place::new("folder-check-again");
    let folder = p.drive().join("training");
    p.fill(&folder);
    let svc = p.start(&folder, TrainFake::new());
    let ledger = Ledger::in_root(&p.data());
    let entry = |run: &str| {
        let v = ledger.entries().unwrap();
        v.into_iter().find(|e| e.run == run).unwrap()
    };
    let runs = ["gone", "other", "old-1"];
    for run in runs {
        ledger.open(run, &folder, TrainFamily::Yolo26).unwrap();
    }
    for run in ["gone", "old-1"] {
        svc.check_one(&folder, entry(run));
        svc.wait_settled(run);
        assert_eq!(entry(run).state, State::Open);
    }
    svc.remove_with_files("old-1", |_| Ok(())).unwrap();
    for run in runs {
        let dir = folder.join(run);
        std::fs::create_dir_all(dir.join("data")).unwrap();
        std::fs::write(dir.join("data/dataset.json"), b"{}").unwrap();
        std::fs::create_dir_all(dir.join("work/run/weights")).unwrap();
        std::fs::write(dir.join("work/run/weights/best.pt"), b"trained").unwrap();
    }
    until("the check", || {
        svc.refresh();
        entry("gone").state != State::Open
    });
    assert!(matches!(
        entry("gone").state,
        State::Failed {
            checkpoint: Some(_)
        }
    ));
    assert_eq!(entry("other").state, State::Open);
    assert_eq!(entry("old-1").state, State::Closed);
    stop(&svc);
}
