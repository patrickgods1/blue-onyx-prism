//! A training folder on a drive that is not there when the queue opens it, or that goes and comes back
//! ([`TrainingService::refresh`]): the runs and tasks on the drive are never saved over, no job starts
//! meanwhile, and nothing makes the folder in the drive's place.

use super::*;
use crate::test_dirs::TempDir;
use crate::training::ledger::State;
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
        until("the training", || {
            svc.record(&id)
                .is_some_and(|r| r.stage == Some(TrainStage::Train))
        });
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
            drop(other);
        } else {
            assert_eq!(runs_in(&folder), ["old-1", "old-2", id.as_str()]);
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
    svc.wait(&id, WAIT).unwrap();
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

/// A `train` command with the drive away ends with the reason and makes nothing.
#[test]
fn a_command_is_refused_while_the_folder_is_away() {
    let p = Place::new("folder-cli");
    let folder = p.drive().join("training");
    let fake = Arc::new(TrainFake::new());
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
}

/// N131, as it is decided so far: a start with the drive away finds no checkpoint of an interrupted
/// run and says so in the ledger for good. With the drive back the run is listed, its retry refused.
#[test]
fn a_start_without_the_drive_settles_an_interrupted_run_as_without_checkpoint() {
    let p = Place::new("folder-ledger");
    let folder = p.drive().join("training");
    std::fs::create_dir(p.drive()).unwrap();
    let j = p.job(&folder);
    let state = || {
        let v = Ledger::in_root(&p.data()).entries().unwrap();
        v.into_iter().find(|e| e.run == j.id).unwrap().state
    };
    let svc = p.start(
        &folder,
        TrainFake {
            checkpoint: true,
            hang: true,
            ..TrainFake::new()
        },
    );
    svc.enqueue(j.clone()).unwrap();
    let best = j.run_dir.join("work/run/weights/best.pt");
    until("the checkpoint", || best.is_file());
    stop(&svc);
    drop(svc);
    assert_eq!(state(), State::Open);

    let unplugged = p.tmp.join("unplugged");
    std::fs::rename(p.drive(), &unplugged).unwrap();
    let svc = p.start(&folder, TrainFake::new());
    svc.wait_settled(&j.id);
    assert_eq!(state(), State::Failed { checkpoint: None });
    std::fs::rename(&unplugged, p.drive()).unwrap();
    svc.refresh();
    assert_eq!(svc.record(&j.id).unwrap().state, RunState::Failed);
    let e = svc.enqueue_retry(retry_of(&j)).unwrap_err();
    assert!(e.contains("left no checkpoint when it failed"), "{e}");
    stop(&svc);
}
