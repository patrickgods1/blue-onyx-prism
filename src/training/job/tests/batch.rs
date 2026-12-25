//! P2: several runs queued together ([`TrainingService::enqueue_all`]) are all queued, or none is.

use super::*;
use crate::test_dirs::TempDir;
use crate::training::service::RUNS_FILE;

const WAIT: Duration = Duration::from_secs(30);

/// A queue on `<root>/training`.
fn start(root: &Path, fake: TrainFake) -> Arc<TrainingService> {
    let fake = Arc::new(fake);
    let store = root.join("training").join(RUNS_FILE);
    TrainingService::start(fake.clone(), fake, Arc::new(NoHooks), Some(store))
}

/// A run that trains the model `name`.
fn named(root: &Path, name: &str) -> TrainJob {
    let mut j = job(root, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    j.run_dir = root.join("training").join(&j.id);
    j.name = name.into();
    j
}

/// Name, state and error of every run in `runs.json` itself.
fn in_file(root: &Path) -> Vec<(String, String, Option<String>)> {
    let bytes = crate::json_aside::read_retrying(&root.join("training").join(RUNS_FILE)).unwrap();
    let runs: Vec<serde_json::Value> = serde_json::from_slice(&bytes.unwrap()).unwrap();
    let text = |r: &serde_json::Value, key: &str| r[key].as_str().map(str::to_string);
    runs.iter()
        .map(|r| {
            (
                text(r, "name").unwrap(),
                text(r, "state").unwrap(),
                text(r, "error"),
            )
        })
        .collect()
}

fn names_in_file(root: &Path) -> Vec<String> {
    in_file(root).into_iter().map(|(name, ..)| name).collect()
}

/// One run that cannot be queued refuses the others with it, the ones before it too: the page says
/// "Not queued", so nothing may start.
#[test]
fn several_runs_are_queued_together_or_none_is() {
    let root = TempDir::new("batch");
    let svc = start(
        &root,
        TrainFake {
            hang: true,
            ..TrainFake::new()
        },
    );
    assert_eq!(svc.enqueue_all(Vec::new()), Ok(Vec::new()));
    let first = svc.enqueue(named(&root, "foo-s1")).unwrap();
    let batch = |names: &[&str]| names.iter().map(|n| named(&root, n)).collect::<Vec<_>>();
    let mut one_id = batch(&["foo", "bar"]);
    one_id[1].id = one_id[0].id.clone();
    let mut known_id = batch(&["foo", "bar"]);
    known_id[1].id = first.clone();
    for (jobs, why) in [
        (
            batch(&["foo", "foo-s1", "foo-s2"]),
            "a run training foo-s1 is already queued or running",
        ),
        (
            batch(&["foo", "bar", "FOO.onnx"]),
            "two of these runs would train a model named FOO.onnx",
        ),
        (one_id, " exists"),
        (known_id, " exists"),
    ] {
        let e = svc.enqueue_all(jobs).unwrap_err();
        assert!(e.contains(why), "{why}: {e}");
        assert_eq!(svc.records().len(), 1, "{why}");
        assert_eq!(names_in_file(&root), ["foo-s1"], "{why}");
    }

    let ids = svc.enqueue_all(batch(&["foo", "foo-s2"])).unwrap();
    let listed: Vec<String> = svc.records().into_iter().map(|r| r.id).collect();
    assert_eq!(listed, [first.clone(), ids[0].clone(), ids[1].clone()]);
    assert_eq!(names_in_file(&root), ["foo-s1", "foo", "foo-s2"]);
    // They run in the order they were given.
    let state = |id: &str| svc.record(id).unwrap().state;
    assert!(svc.cancel(&first));
    let deadline = Instant::now() + WAIT;
    while state(&ids[0]) != RunState::Running {
        assert!(Instant::now() < deadline, "{:?}", state(&ids[0]));
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(state(&ids[1]), RunState::Queued);
    assert!(svc.cancel(&ids[1]) && svc.cancel(&ids[0]));
    svc.wait(&ids[0], WAIT).unwrap();
    svc.shutdown();
}

/// Without the queue's thread no run of a batch stays queued, in memory or in the file, and the answer
/// speaks of all of them.
#[test]
fn a_batch_that_finds_no_thread_fails_as_a_whole() {
    let root = TempDir::new("batch-gone");
    let svc = start(&root, TrainFake::new());
    svc.end_thread_only();
    let jobs = ["a", "b", "c"].map(|n| named(&root, n)).to_vec();
    let e = svc.enqueue_all(jobs).unwrap_err();
    assert!(e.contains("these 3 runs failed"), "{e}");
    assert!(!svc.busy());
    let saved = in_file(&root);
    assert_eq!(saved.len(), 3);
    for (name, state, error) in saved {
        assert_eq!(state, "failed", "{name}");
        assert!(error.unwrap().contains("never ran"), "{name}");
    }
    assert!(svc.records().iter().all(|r| r.finished.is_some()));
}
