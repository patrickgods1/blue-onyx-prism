//! Retry export against the training ledger, through the queue ([`crate::training::ledger`]): an
//! honest failed run can be retried, after a restart too; whatever was prepared or edited in the
//! training folder is never loaded.

use super::*;
use crate::storage::{Busy, busy};
use crate::training::ledger::{self, State};
use crate::training::service::RUNS_FILE;
use crate::training::task;

const WAIT: Duration = Duration::from_secs(30);
const BEST: &str = "work/run/weights/best.pt";

/// A failure after training, with a checkpoint.
fn failing() -> TrainFake {
    TrainFake {
        checkpoint: true,
        export_fails: vec!["RuntimeError: disagree"],
        ..TrainFake::new()
    }
}

fn training(root: &Path) -> PathBuf {
    root.join("training")
}

/// A run in its own folder under `<root>/training`, as the service makes them.
fn own_job(root: &Path) -> TrainJob {
    let mut j = job(root, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    j.run_dir = training(root).join(&j.id);
    j
}

/// The start of a service (or a restart) whose data root is `root`, on its training folder.
fn start(root: &Path, fake: TrainFake) -> (Arc<TrainingService>, Arc<TrainFake>) {
    start_at(root, &training(root), fake)
}

fn start_at(root: &Path, folder: &Path, fake: TrainFake) -> (Arc<TrainingService>, Arc<TrainFake>) {
    let fake = Arc::new(fake);
    let svc = TrainingService::start_with(
        fake.clone(),
        fake.clone(),
        Arc::new(NoHooks),
        Some(folder.join(RUNS_FILE)),
        Ledger::in_root(root),
    );
    (svc, fake)
}

/// The retry of `j` as it is asked for: the queue fills in what the ledger has.
fn ask(j: &TrainJob) -> TrainJob {
    let mut j = j.clone();
    j.export_only = Some(ExportRetry {
        checkpoint: j.run_dir.join(BEST),
        kept: None,
        train_seconds: None,
        device: "mps".into(),
    });
    j
}

fn state_of(root: &Path, id: &str) -> Option<State> {
    let v = Ledger::in_root(root).entries().unwrap();
    v.into_iter().find(|e| e.run == id).map(|e| e.state)
}

/// Train `j` to its end on a queue of its own, and stop that.
fn train(root: &Path, j: &TrainJob, fake: TrainFake, want: RunState) {
    let (svc, _) = start(root, fake);
    let id = svc.enqueue(j.clone()).unwrap();
    let r = svc.wait(&id, WAIT).unwrap();
    assert_eq!(r.state, want, "{}", r.describe());
    svc.shutdown();
}

fn until(what: &str, done: impl Fn() -> bool) {
    let deadline = Instant::now() + WAIT;
    while !done() {
        assert!(Instant::now() < deadline, "waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// `j` in training, with a checkpoint, when the service stops.
fn stopped_while_training(root: &Path, j: &TrainJob) {
    let (svc, _) = start(
        root,
        TrainFake {
            checkpoint: true,
            hang: true,
            ..TrainFake::new()
        },
    );
    svc.enqueue(j.clone()).unwrap();
    until("the checkpoint", || j.run_dir.join(BEST).is_file());
    assert_eq!(state_of(root, &j.id), Some(State::Open));
    assert!(svc.stop_for_exit(Instant::now() + WAIT));
    assert_eq!(
        state_of(root, &j.id),
        Some(State::Open),
        "nothing is hashed during the stop"
    );
}

/// The retry of `j` works on `svc`, and the ledger stays as it was.
fn retries(root: &Path, svc: &TrainingService, j: &TrainJob) {
    svc.wait_settled(&j.id);
    let before = state_of(root, &j.id);
    assert!(
        matches!(
            before,
            Some(State::Failed {
                checkpoint: Some(_)
            })
        ),
        "{before:?}"
    );
    svc.enqueue_retry(ask(j)).unwrap();
    let r = svc.wait(&j.id, WAIT).unwrap();
    assert_eq!(r.state, RunState::Done, "{}", r.describe());
    assert_eq!(state_of(root, &j.id), before, "a retry never writes there");
}

/// Write the file a finished or foreign run would be given.
fn plant(j: &TrainJob, bytes: &[u8]) {
    let best = j.run_dir.join(BEST);
    std::fs::create_dir_all(best.parent().unwrap()).unwrap();
    std::fs::write(best, bytes).unwrap();
}

/// Edit run `j`'s record in `runs.json` to a plain failure.
fn record_as_failed(j: &TrainJob) {
    let store = j.run_dir.with_file_name(RUNS_FILE);
    let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(&store).unwrap()).unwrap();
    let r = v
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|r| r["id"] == j.id.as_str())
        .unwrap();
    r["state"] = "failed".into();
    r["error"] = "the export failed".into();
    r["output"] = serde_json::Value::Null;
    r["registered"] = serde_json::Value::Null;
    std::fs::write(&store, serde_json::to_vec(&v).unwrap()).unwrap();
    // The record and the folder alone would offer it.
    let shown = service::load_bare_records(&store);
    let shown = shown.iter().find(|r| r.id == j.id).unwrap();
    super::super::super::retry::retry_checkpoint(shown).unwrap();
}

/// No script was started to load a checkpoint.
fn nothing_loaded(fake: &TrainFake) {
    let cmds = fake.train_cmds.lock().unwrap();
    assert!(cmds.iter().all(|c| arg_after(c, "--export-only").is_none()));
}

/// A restart inside one process (the Windows service's): the stop, then the next queue.
#[test]
fn a_run_stopped_with_the_service_is_retried_after_a_restart_in_the_same_process() {
    let t = tmp("retry-restart");
    let j = own_job(&t.0);
    stopped_while_training(&t.0, &j);
    let (svc, _) = start(&t.0, TrainFake::new());
    retries(&t.0, &svc, &j);
    svc.shutdown();
}

/// Not a test of its own: the process [`a_crashed_run_is_retried_by_the_next_process`] starts and
/// kills while it trains.
#[test]
fn crashing_child() {
    let Some(root) = std::env::var_os("BOP_TEST_CRASH_ROOT").map(PathBuf::from) else {
        return;
    };
    let j = own_job(&root);
    let (svc, _) = start(
        &root,
        TrainFake {
            checkpoint: true,
            hang: true,
            ..TrainFake::new()
        },
    );
    svc.enqueue(j.clone()).unwrap();
    until("the checkpoint", || j.run_dir.join(BEST).is_file());
    // Whole at once: the other process reads it as soon as it is there.
    crate::fsx::write_atomic(&root.join("ready"), j.id.as_bytes()).unwrap();
    std::thread::sleep(Duration::from_secs(600));
}

/// A process killed while it trains, then the next process: the service's queue, and a command's
/// ([`TrainingService::start_owner`]) without any service.
#[test]
fn a_crashed_run_is_retried_by_the_next_process() {
    for cli in [false, true] {
        let t = tmp("retry-crash");
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["training::job::tests::retries::crashing_child", "--exact"])
            .env("BOP_TEST_CRASH_ROOT", t.0.as_os_str())
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        until("the other process's run", || t.0.join("ready").is_file());
        child.kill().unwrap();
        child.wait().unwrap();
        let mut j = own_job(&t.0);
        j.id = std::fs::read_to_string(t.0.join("ready")).unwrap();
        j.run_dir = training(&t.0).join(&j.id);
        // Windows lets go of a killed process's locks a little later.
        let lock = task::queue_lock_file(&training(&t.0).join(RUNS_FILE));
        until("the killed process's locks", || {
            !task::queue_owned(&lock) && !matches!(busy::probe(&j.run_dir), busy::State::Live)
        });
        assert_eq!(state_of(&t.0, &j.id), Some(State::Open));
        let svc = if cli {
            let fake = Arc::new(TrainFake::new());
            TrainingService::start_owner(
                fake.clone(),
                fake,
                Arc::new(NoHooks),
                training(&t.0).join(RUNS_FILE),
                Ledger::in_root(&t.0),
            )
            .unwrap()
        } else {
            start(&t.0, TrainFake::new()).0
        };
        assert_eq!(svc.record(&j.id).unwrap().state, RunState::Failed);
        retries(&t.0, &svc, &j);
        svc.shutdown();
    }
}

/// An honest failure, retried twice: the first retry fails again, a second is cancelled, the last
/// makes the model.
#[test]
fn an_honest_failed_run_can_be_retried_again_and_again() {
    let t = tmp("retry-twice");
    let j = own_job(&t.0);
    train(&t.0, &j, failing(), RunState::Failed);
    let before = state_of(&t.0, &j.id);
    let (svc, _) = start(
        &t.0,
        TrainFake {
            retry_fails: true,
            ..TrainFake::new()
        },
    );
    svc.enqueue_retry(ask(&j)).unwrap();
    let r = svc.wait(&j.id, WAIT).unwrap();
    assert_eq!(r.state, RunState::Failed);
    let error = r.error.unwrap();
    assert!(error.contains("the export failed again"), "{error}");
    svc.shutdown();
    assert_eq!(state_of(&t.0, &j.id), before);

    let (svc, fake) = start(
        &t.0,
        TrainFake {
            hang: true,
            ..TrainFake::new()
        },
    );
    svc.enqueue_retry(ask(&j)).unwrap();
    until("the export", || {
        let cmds = fake.train_cmds.lock().unwrap();
        cmds.iter().any(|c| arg_after(c, "--export-only").is_some())
    });
    assert!(svc.cancel(&j.id));
    assert_eq!(svc.wait(&j.id, WAIT).unwrap().state, RunState::Failed);
    svc.shutdown();
    assert_eq!(state_of(&t.0, &j.id), before);

    let (svc, _) = start(&t.0, TrainFake::new());
    retries(&t.0, &svc, &j);
    svc.shutdown();
}

/// A changed checkpoint is refused, on the second try and after a restart too: a refusal leaves
/// nothing behind that would accept it later.
#[test]
fn a_changed_checkpoint_is_refused_every_time() {
    let t = tmp("retry-changed");
    let j = own_job(&t.0);
    train(&t.0, &j, failing(), RunState::Failed);
    // The same size: only the hash tells.
    plant(&j, &[8u8; 2048]);
    for _start in 0..2 {
        let (svc, fake) = start(&t.0, TrainFake::new());
        for _try in 0..2 {
            let e = svc.enqueue_retry(ask(&j)).unwrap_err();
            assert!(e.contains("is not the one this run's training left"), "{e}");
            assert_eq!(svc.record(&j.id).unwrap().state, RunState::Failed);
        }
        svc.shutdown();
        nothing_loaded(&fake);
    }
    // Put back as it was, it is the run's again.
    plant(&j, &[7u8; 2048]);
    let (svc, _) = start(&t.0, TrainFake::new());
    retries(&t.0, &svc, &j);
    svc.shutdown();
}

/// Changed while the retry waited in the queue: compared again when the job runs, just before the
/// script would load it.
#[test]
fn a_checkpoint_changed_after_the_retry_was_queued_is_not_loaded() {
    let t = tmp("retry-late");
    let j = own_job(&t.0);
    train(&t.0, &j, failing(), RunState::Failed);
    let (svc, fake) = start(
        &t.0,
        TrainFake {
            hang: true,
            ..TrainFake::new()
        },
    );
    let mut first = own_job(&t.0);
    first.name = "first".into();
    let first = svc.enqueue(first).unwrap();
    svc.enqueue_retry(ask(&j)).unwrap();
    plant(&j, &[8u8; 2048]);
    assert!(svc.cancel(&first));
    let r = svc.wait(&j.id, WAIT).unwrap();
    assert_eq!(r.state, RunState::Failed, "{}", r.describe());
    let e = r.error.unwrap();
    assert!(e.contains("is not the one this run's training left"), "{e}");
    assert!(!e.contains("Retry export"), "{e}");
    nothing_loaded(&fake);
    assert!(svc.enqueue_retry(ask(&j)).is_err());
    svc.shutdown();
}

/// A run that failed before any checkpoint, given one later.
#[test]
fn a_checkpoint_added_after_a_failure_without_one_is_refused() {
    let t = tmp("retry-added");
    let j = own_job(&t.0);
    let fake = TrainFake {
        fail_lines: vec!["RuntimeError: no epoch"],
        ..TrainFake::new()
    };
    train(&t.0, &j, fake, RunState::Failed);
    assert_eq!(
        state_of(&t.0, &j.id),
        Some(State::Failed { checkpoint: None })
    );
    plant(&j, &[7u8; 2048]);
    for _start in 0..2 {
        let (svc, fake) = start(&t.0, TrainFake::new());
        let e = svc.enqueue_retry(ask(&j)).unwrap_err();
        assert!(e.contains("left no checkpoint when it failed"), "{e}");
        svc.shutdown();
        nothing_loaded(&fake);
    }
}

/// A finished run and a cancelled one, their records edited to failed and given a checkpoint: after
/// a restart, and after the training folder was switched away and back.
#[test]
fn an_ended_run_made_to_look_failed_is_refused() {
    for cancelled in [false, true] {
        let t = tmp("retry-edited");
        let j = own_job(&t.0);
        if cancelled {
            let (svc, _) = start(
                &t.0,
                TrainFake {
                    checkpoint: true,
                    hang: true,
                    ..TrainFake::new()
                },
            );
            svc.enqueue(j.clone()).unwrap();
            until("the checkpoint", || j.run_dir.join(BEST).is_file());
            assert!(svc.cancel(&j.id));
            assert_eq!(svc.wait(&j.id, WAIT).unwrap().state, RunState::Cancelled);
            svc.shutdown();
        } else {
            train(&t.0, &j, TrainFake::new(), RunState::Done);
        }
        assert_eq!(state_of(&t.0, &j.id), Some(State::Closed));
        plant(&j, &[7u8; 2048]);
        record_as_failed(&j);
        let refused = |svc: &TrainingService| {
            assert_eq!(svc.record(&j.id).unwrap().state, RunState::Failed);
            let e = svc.enqueue_retry(ask(&j)).unwrap_err();
            assert!(e.contains("was cancelled or was removed"), "{e}");
        };
        let (svc, fake) = start(&t.0, TrainFake::new());
        refused(&svc);
        let away = t.0.join("elsewhere").join(RUNS_FILE);
        assert!(svc.set_store(&away).unwrap());
        assert!(
            svc.set_store(&training(&t.0).join(RUNS_FILE)).unwrap(),
            "and back"
        );
        refused(&svc);
        svc.shutdown();
        nothing_loaded(&fake);
        assert_eq!(state_of(&t.0, &j.id), Some(State::Closed));
    }
}

/// A training folder another installation filled (or a run of a version without the ledger): its
/// failed run is honest there and unknown here.
#[test]
fn a_run_from_a_foreign_folder_is_refused() {
    let (theirs, mine) = (tmp("retry-theirs"), tmp("retry-mine"));
    let j = own_job(&theirs.0);
    train(&theirs.0, &j, failing(), RunState::Failed);
    for _start in 0..2 {
        let (svc, fake) = start_at(&mine.0, &training(&theirs.0), TrainFake::new());
        assert_eq!(svc.record(&j.id).unwrap().state, RunState::Failed);
        let e = svc.enqueue_retry(ask(&j)).unwrap_err();
        assert!(e.contains("no record of training run"), "{e}");
        assert!(e.ends_with("train it again"), "{e}");
        svc.shutdown();
        nothing_loaded(&fake);
    }
    assert_eq!(state_of(&mine.0, &j.id), None, "a start adds no entry");
}

/// A record whose folder is not `<training folder>/<id>` points at files of nobody's run.
#[test]
fn a_record_that_names_another_folder_is_refused() {
    let t = tmp("retry-dir");
    let j = own_job(&t.0);
    train(&t.0, &j, failing(), RunState::Failed);
    let (svc, fake) = start(&t.0, TrainFake::new());
    let mut other = ask(&j);
    other.run_dir = t.0.join("elsewhere").join(&j.id);
    std::fs::create_dir_all(other.run_dir.join("work/run/weights")).unwrap();
    std::fs::copy(j.run_dir.join(BEST), other.run_dir.join(BEST)).unwrap();
    let e = svc.enqueue_retry(other).unwrap_err();
    assert!(e.contains("is not the folder of run"), "{e}");
    // Nor does a job that would train get in as a retry.
    assert!(svc.enqueue_retry(j.clone()).is_err());
    svc.shutdown();
    nothing_loaded(&fake);
}

/// Only an owner's start settles an open entry: not a move to its folder while the service runs,
/// not a guest, not the guest that gets the folder later, and not while the run's process lives.
#[test]
fn only_a_start_that_owns_the_folder_settles_an_open_entry() {
    let t = tmp("retry-owner");
    let j = own_job(&t.0);
    stopped_while_training(&t.0, &j);
    let open = || assert_eq!(state_of(&t.0, &j.id), Some(State::Open));
    let refused = |svc: &TrainingService| {
        svc.wait_settled(&j.id);
        let e = svc.enqueue_retry(ask(&j)).unwrap_err();
        assert!(e.contains("Restart the service, then try again"), "{e}");
        open();
    };
    let store = training(&t.0).join(RUNS_FILE);

    let (svc, _) = start_at(&t.0, &t.0.join("elsewhere"), TrainFake::new());
    assert!(svc.set_store(&store).unwrap());
    refused(&svc);
    svc.shutdown();

    let held = task::QueueLock::try_take(&task::queue_lock_file(&store), Duration::ZERO)
        .unwrap()
        .unwrap();
    let (guest, _) = start(&t.0, TrainFake::new());
    assert!(guest.foreign_owner());
    guest.wait_settled(&j.id);
    open();
    drop(held);
    guest.refresh();
    assert!(!guest.foreign_owner());
    refused(&guest);
    guest.shutdown();

    let alive = Busy::hold(&j.run_dir);
    let (svc, _) = start(&t.0, TrainFake::new());
    svc.wait_settled(&j.id);
    open();
    assert!(
        svc.enqueue_retry(ask(&j))
            .unwrap_err()
            .starts_with("a training in another process is using run")
    );
    svc.shutdown();
    drop(alive);

    let (svc, _) = start(&t.0, TrainFake::new());
    retries(&t.0, &svc, &j);
    svc.shutdown();
}

/// A large checkpoint: the start does not wait for its hash, a retry meanwhile is told to try again
/// shortly, and a stop ends the hash with the entry still open.
#[test]
fn a_start_does_not_wait_for_the_hash_and_a_stop_ends_it() {
    let t = tmp("retry-large");
    let j = own_job(&t.0);
    stopped_while_training(&t.0, &j);
    let f = std::fs::File::options()
        .write(true)
        .open(j.run_dir.join(BEST))
        .unwrap();
    // Seconds of hashing on any machine.
    f.set_len(2 << 30).unwrap();
    drop(f);
    let (svc, _) = start(&t.0, TrainFake::new());
    let e = svc.enqueue_retry(ask(&j)).unwrap_err();
    assert!(e.contains("try again shortly"), "{e}");
    assert!(svc.stop_for_exit(Instant::now() + WAIT));
    svc.wait_settled(&j.id);
    assert_eq!(state_of(&t.0, &j.id), Some(State::Open));
}

/// The script reads its own scratch back: a link put in its place is taken away, not followed.
#[cfg(unix)]
#[test]
fn a_link_in_place_of_the_exports_scratch_is_removed() {
    let t = tmp("retry-scratch");
    let j = own_job(&t.0);
    train(&t.0, &j, failing(), RunState::Failed);
    let outside = t.0.join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("checkpoint_best_total.pth"), b"planted").unwrap();
    for n in ["export", "rfdetr-export-weights"] {
        std::os::unix::fs::symlink(&outside, j.run_dir.join("work").join(n)).unwrap();
    }
    let fake = TrainFake {
        retry_fails: true,
        ..TrainFake::new()
    };
    let (svc, _) = start(&t.0, fake);
    svc.enqueue_retry(ask(&j)).unwrap();
    assert_eq!(svc.wait(&j.id, WAIT).unwrap().state, RunState::Failed);
    svc.shutdown();
    for n in ["export", "rfdetr-export-weights"] {
        let p = j.run_dir.join("work").join(n);
        assert!(std::fs::symlink_metadata(&p).is_err(), "{n}");
    }
    assert!(outside.join("checkpoint_best_total.pth").is_file());
}

/// With a ledger that cannot be used nothing is loaded, the file stays, and training still works.
#[test]
fn an_unusable_ledger_refuses_retries_and_lets_runs_train() {
    let t = tmp("retry-no-ledger");
    let j = own_job(&t.0);
    let path = t.0.join(ledger::FILE);
    let newer = br#"{"format":99,"runs":[]}"#;
    std::fs::write(&path, newer).unwrap();
    train(&t.0, &j, failing(), RunState::Failed);
    let (svc, fake) = start(&t.0, TrainFake::new());
    let e = svc.enqueue_retry(ask(&j)).unwrap_err();
    assert!(e.contains("written by a newer version"), "{e}");
    svc.shutdown();
    nothing_loaded(&fake);
    assert_eq!(std::fs::read(&path).unwrap(), newer);
}

/// Q5, N152: a run that failed by itself, and the service stops while what it left is being checked: the
/// record keeps the run's own error. Until it is written the run shows as running, and Finish now says that
/// it has ended.
#[test]
fn a_run_that_failed_before_the_stop_keeps_its_own_error() {
    let t = tmp("retry-failed-then-stop");
    let j = own_job(&t.0);
    let fake = TrainFake {
        checkpoint: true,
        hang: true,
        needs_work: true,
        ..TrainFake::new()
    };
    let (svc, _) = start(&t.0, fake);
    svc.enqueue(j.clone()).unwrap();
    until("the checkpoint", || j.run_dir.join(BEST).is_file());
    // The run writes nothing more after its epoch.
    until("the run's epoch", || {
        std::fs::read_to_string(j.run_dir.join("history.jsonl")).is_ok_and(|t| t.ends_with('\n'))
    });
    // Another process has the ledger, so the run's end waits there, before its record is written.
    let ledger = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(t.0.join(ledger::LOCK_FILE))
        .unwrap();
    fs4::FileExt::try_lock(&ledger).unwrap();
    let work = j.run_dir.join("work");
    until("the work folder's removal", || {
        std::fs::remove_dir_all(&work).is_ok() || !work.exists()
    });
    until("the run's end", || svc.ending(&j.id).is_some());
    assert_eq!(svc.finish(&j.id).unwrap_err(), svc.ending(&j.id).unwrap());
    assert!(!svc.cancel(&j.id), "nothing is left to cancel");
    std::thread::scope(|s| {
        let stop = s.spawn(|| svc.stop_for_exit(Instant::now() + WAIT));
        until("the stop", || svc.stopped());
        fs4::FileExt::unlock(&ledger).unwrap();
        assert!(stop.join().unwrap());
    });
    let saved = service::load_records(&training(&t.0).join(RUNS_FILE));
    for r in [svc.record(&j.id).unwrap(), saved[0].clone()] {
        assert_eq!(r.state, RunState::Failed);
        let e = r.error.unwrap();
        assert!(e.contains("last.pt") && !e.contains("interrupted"), "{e}");
    }
    assert_eq!(svc.ending(&j.id), None);
}
