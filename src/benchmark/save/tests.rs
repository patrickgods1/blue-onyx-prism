//! Tests of a save ([`super`]): no saved result is lost by one that replaces or drops it (N62).
//! That the command line and the service write the same file is tested in
//! `src/benchmark/service/run/tests.rs`.

use super::*;
use crate::benchmark::cameras::snapshot;
use crate::benchmark::history::{History, history_path};
use crate::benchmark::metrics::GtBox;
use crate::benchmark::report::test_support::{dev, model, scene};
use crate::benchmark::report::{ASIDE_TAG, HardwareSummary, RuntimeVersions};
use crate::json_aside::asides;
use crate::test_dirs::TempDir;

/// The run the saved results are of: one run of two models.
const EARLIER: &str = "2026-10-01T10:00:00.000Z";
/// The run being saved.
const NOW: &str = "2026-12-01T10:00:00.000Z";

/// A result of `name` with timings, from run `run_id`.
fn ran(name: &str, run_id: &str) -> ModelResult {
    let mut m = model(vec![dev("openvino:cpu", 20.0, scene())], None);
    m.model = name.into();
    m.run_id = Some(run_id.into());
    m
}

/// The same of a model that failed.
fn failed(name: &str) -> ModelResult {
    let mut m = ModelResult::failed(name, "", "the device hangs".into());
    m.run_id = Some(NOW.into());
    m
}

/// Results measured with this version of OpenVINO.
fn with(openvino: &str, models: Vec<ModelResult>) -> BenchmarkResults {
    let runtimes = RuntimeVersions {
        openvino: Some(openvino.into()),
        ..Default::default()
    };
    BenchmarkResults::new(HardwareSummary::default(), runtimes, models)
}

/// A folder whose `benchmark.json` holds `a` and `b` of one run, and no history.
fn folder(tag: &str) -> (TempDir, PathBuf) {
    let dir = TempDir::new(tag);
    let path = dir.join("benchmark.json");
    with("2026.0", vec![ran("a", EARLIER), ran("b", EARLIER)])
        .save(&path)
        .unwrap();
    (dir, path)
}

/// A save of `results` without image sets.
fn what(path: &Path, results: BenchmarkResults) -> Save<'_> {
    static GOAL: std::sync::LazyLock<Goal> = std::sync::LazyLock::new(Goal::default);
    Save {
        path,
        results,
        sets: &[],
        cameras: None,
        goal: &GOAL,
        metric: AccuracyMetric::default(),
        weights: Weights::default(),
        cancelled: None,
    }
}

fn save_run(path: &Path, results: BenchmarkResults) -> Result<Saved> {
    save(
        what(path, results),
        &mut SaveState::default(),
        BenchmarkResults::merge,
    )
}

/// The run ids the history beside `path` has of model `name`.
fn recorded(path: &Path, name: &str) -> Vec<String> {
    let h = History::load(&history_path(path))
        .unwrap()
        .unwrap_or_default();
    h.entries(name).iter().map(|e| e.run_id.clone()).collect()
}

/// Each warning that a save returns is one line in the log: the command line shows its log and prints
/// them no second time.
#[test]
fn the_warnings_of_a_save_are_each_logged_once() {
    use tracing_subscriber::layer::SubscriberExt as _;
    // A damaged history and damaged predictions.
    let run = || {
        let (_dir, path) = folder("save-warnings");
        std::fs::write(history_path(&path), "{nope").unwrap();
        let preds = path.with_file_name(crate::benchmark::search::PREDS_FILE);
        std::fs::write(preds, "{nope").unwrap();
        let saved = save_run(&path, with("2026.0", vec![ran("a", NOW)])).unwrap();
        assert!(saved.merge_warning.is_none());
        saved.warnings
    };
    // As in `config_store`'s test of the log: met here first, and with two subscribers.
    run();
    let _second = tracing::Dispatch::new(tracing_subscriber::registry());
    let logged = crate::logbuf::LogBuffer::new(100);
    let _here =
        tracing::subscriber::set_default(tracing_subscriber::registry().with(logged.clone()));
    let warnings = run();
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    let entries = logged.since(0, None, 100).entries;
    for w in &warnings {
        let lines = entries.iter().filter(|e| e.message == *w).count();
        assert_eq!(lines, 1, "{w}: {entries:?}");
    }
}

/// After an update of the runtimes a run drops every earlier result. A failed model alone was
/// then the end of all of them, when they came from a version without a history.
#[test]
fn a_failed_run_after_an_update_loses_no_result() {
    let (_dir, path) = folder("save-update");
    let saved = save_run(&path, with("2026.4", vec![failed("a")])).unwrap();
    assert!(saved.merge_warning.is_some());
    assert!(saved.warnings.is_empty(), "{:?}", saved.warnings);
    let now = BenchmarkResults::load(&path).unwrap().unwrap();
    assert_eq!(now.models.len(), 1, "both were dropped from the results");
    assert_eq!(recorded(&path, "a"), [EARLIER]);
    assert_eq!(recorded(&path, "b"), [EARLIER]);
}

/// The same with a history that is there but does not hold them, and a run that worked.
#[test]
fn a_history_without_the_dropped_models_gets_them() {
    for finished in [failed("a"), ran("a", NOW)] {
        let (_dir, path) = folder("save-other-history");
        let mut h = History::default();
        let other = with("2026.0", vec![ran("other", EARLIER)]);
        for e in history::seed_entries(&other) {
            h.append(e);
        }
        h.save(&history_path(&path)).unwrap();
        let worked = finished.error.is_none();
        save_run(&path, with("2026.4", vec![finished])).unwrap();
        let mut a = vec![EARLIER];
        a.extend(worked.then_some(NOW));
        assert_eq!(recorded(&path, "a"), a);
        assert_eq!(recorded(&path, "b"), [EARLIER]);
        assert_eq!(recorded(&path, "other"), [EARLIER]);
    }
}

/// A failed model replaces its earlier result also without any update. Its run id is still in the
/// file, with the other model of that run.
#[test]
fn a_failed_model_keeps_its_earlier_result_in_the_history() {
    let (_dir, path) = folder("save-failed");
    save_run(&path, with("2026.0", vec![failed("a")])).unwrap();
    let now = BenchmarkResults::load(&path).unwrap().unwrap();
    assert!(now.find("a").unwrap().error.is_some());
    assert_eq!(recorded(&path, "a"), [EARLIER]);
    // The history is new, so it starts from every saved result.
    assert_eq!(recorded(&path, "b"), [EARLIER]);
}

/// A failed run that takes nothing away records nothing.
#[test]
fn a_failed_run_that_loses_nothing_writes_no_history() {
    let (_dir, path) = folder("save-nothing");
    save_run(&path, with("2026.0", vec![failed("new")])).unwrap();
    assert!(!history_path(&path).exists());
}

/// A run someone deleted in History does not come back while the model has others, although the
/// results file still held it.
#[test]
fn a_deleted_run_stays_deleted() {
    let (_dir, path) = folder("save-deleted");
    let older = "2026-09-01T10:00:00.000Z";
    let mut h = History::default();
    for e in history::seed_entries(&with("2026.0", vec![ran("a", older), ran("b", older)])) {
        h.append(e);
    }
    h.save(&history_path(&path)).unwrap();
    let before = std::fs::read(history_path(&path)).unwrap();
    save_run(&path, with("2026.4", vec![failed("a")])).unwrap();
    assert_eq!(std::fs::read(history_path(&path)).unwrap(), before);
}

/// A damaged history is set aside, and the results at risk go into the new one.
#[test]
fn a_damaged_history_does_not_cost_the_results() {
    let (_dir, path) = folder("save-damaged");
    std::fs::write(history_path(&path), "{nope").unwrap();
    let saved = save_run(&path, with("2026.4", vec![ran("a", NOW)])).unwrap();
    assert!(
        saved.warnings.iter().any(|w| w.contains("moved it aside")),
        "{:?}",
        saved.warnings
    );
    assert_eq!(asides(&history_path(&path), ASIDE_TAG).len(), 1);
    assert_eq!(recorded(&path, "a"), [EARLIER, NOW]);
    assert_eq!(recorded(&path, "b"), [EARLIER]);
}

/// "Your cameras" without frames: a set whose labels snapshot a save writes.
fn cameras(dir: &Path) -> (ImageSet, CamerasLoaded) {
    let mut set = ImageSet::sample();
    set.id = crate::benchmark::cameras::ID.into();
    let source = crate::benchmark::cameras::Source {
        dir: dir.to_path_buf(),
        classes: vec!["person".into()],
        size_floor: None,
        hidden: vec![],
        problem: None,
    };
    let reviewed = Default::default();
    (set, CamerasLoaded { source, reviewed })
}

/// The history gets them before the labels snapshot and the results file are written: whatever
/// ends the save in between, they are in one of the two. (A snapshot that cannot be read, a folder
/// in its place, stands in for that end.)
#[test]
fn the_history_comes_before_the_results_file() {
    let (dir, path) = folder("save-order");
    let before = std::fs::read(&path).unwrap();
    std::fs::create_dir(snapshot::path_beside(&path)).unwrap();
    let (set, loaded) = cameras(&dir);
    let run = Save {
        sets: std::slice::from_ref(&set),
        cameras: Some(&loaded),
        ..what(&path, with("2026.4", vec![failed("a")]))
    };
    let e = save(run, &mut SaveState::default(), BenchmarkResults::merge).unwrap_err();
    assert!(format!("{e:#}").contains(snapshot::FILE), "{e:#}");
    assert_eq!(std::fs::read(&path).unwrap(), before);
    assert_eq!(recorded(&path, "a"), [EARLIER]);
    assert_eq!(recorded(&path, "b"), [EARLIER]);
}

/// A history that cannot take them: a copy of the results file keeps them, and the person is told
/// where.
#[test]
fn results_the_history_cannot_take_are_copied_aside() {
    let (_dir, path) = folder("save-aside");
    let before = std::fs::read(&path).unwrap();
    // A folder in its place cannot be read or replaced on any system.
    std::fs::create_dir(history_path(&path)).unwrap();
    let saved = save_run(&path, with("2026.4", vec![ran("a", NOW)])).unwrap();
    let kept = asides(&path, ASIDE_TAG);
    assert_eq!(kept.len(), 1);
    assert_eq!(std::fs::read(&kept[0]).unwrap(), before);
    let copy = kept[0].display().to_string();
    assert!(
        saved.warnings.iter().any(|w| w.contains(&copy)),
        "{:?}",
        saved.warnings
    );
    let now = BenchmarkResults::load(&path).unwrap().unwrap();
    assert_eq!(
        now.find("a").unwrap().run_id.as_deref(),
        Some(NOW),
        "the run itself is saved"
    );
    // It could not be looked at, so nobody knows whether they are in it.
    assert!(
        saved
            .warnings
            .iter()
            .any(|w| w.contains("could not be read, so they may not be in it")),
        "{:?}",
        saved.warnings
    );
    // And what this one misses is said in words that are true.
    assert!(
        saved
            .warnings
            .iter()
            .any(|w| w.contains("missing from History")),
        "{:?}",
        saved.warnings
    );
}

/// The service saves after every model: the copy of the first save does for the later ones, as
/// long as it holds what they replace and is there.
#[test]
fn a_run_copies_the_results_aside_once() {
    let (_dir, path) = folder("save-aside-once");
    std::fs::create_dir(history_path(&path)).unwrap();
    let mut state = SaveState::default();
    let mut next = |model| {
        let run = what(&path, with("2026.0", vec![model]));
        let saved = save(run, &mut state, BenchmarkResults::merge).unwrap();
        let said = saved.warnings.iter().any(|w| w.contains("a copy of"));
        (asides(&path, ASIDE_TAG).len(), said)
    };
    assert_eq!(next(ran("a", NOW)), (1, true));
    assert_eq!(next(ran("b", NOW)), (1, false));
    // A run of another process in between: its result is not in that copy.
    with("2026.0", vec![ran("a", "2026-11-30T10:00:00.000Z")])
        .save(&path)
        .unwrap();
    assert_eq!(next(ran("a", NOW)), (2, true));
}

/// The results are saved and the predictions are not: the caller learns it, so that nobody is told to save
/// from the stored ones.
#[test]
fn predictions_that_are_not_stored_are_said() {
    let (_dir, path) = folder("save-preds");
    assert!(
        save_run(&path, with("2026.0", vec![ran("a", NOW)]))
            .unwrap()
            .preds_saved
    );
    let preds = crate::benchmark::search::preds_path(&path);
    std::fs::remove_file(&preds).ok();
    std::fs::create_dir(&preds).unwrap();
    let saved = save_run(&path, with("2026.0", vec![ran("a", NOW)])).unwrap();
    assert!(!saved.preds_saved && !saved.warnings.is_empty());
}

/// Neither the history nor a copy can take them: nothing is replaced, not the labels snapshot
/// either.
#[test]
fn nothing_is_replaced_when_the_results_can_be_kept_nowhere() {
    let (dir, path) = folder("save-nowhere");
    std::fs::create_dir(history_path(&path)).unwrap();
    let snap = snapshot::path_beside(&path);
    std::fs::write(&snap, "the labels of the earlier run").unwrap();
    let before = std::fs::read(&path).unwrap();
    let (set, loaded) = cameras(&dir);
    let run = Save {
        sets: std::slice::from_ref(&set),
        cameras: Some(&loaded),
        ..what(&path, with("2026.4", vec![failed("a")]))
    };
    let full = |_: &Path| Err(std::io::Error::other("the disk is full"));
    let state = &mut SaveState::default();
    let e = save_with(run, state, BenchmarkResults::merge, &full).unwrap_err();
    let e = format!("{e:#}");
    assert!(e.contains("not overwriting"), "{e}");
    assert!(e.contains("they may not be in it"), "{e}");
    assert!(e.contains("the disk is full"), "{e}");
    assert_eq!(std::fs::read(&path).unwrap(), before);
    let labels = std::fs::read_to_string(&snap).unwrap();
    assert_eq!(labels, "the labels of the earlier run");
    assert!(asides(&snap, ASIDE_TAG).is_empty());
}

/// The predictions of the saved models go beside the results: a threshold search and Compare read
/// them.
#[test]
fn a_save_stores_the_predictions_of_its_models() {
    use crate::benchmark::search::{PREDS_FILE, StoredPreds};
    let (dir, path) = folder("save-preds");
    let mut set = ImageSet::sample();
    set.ground_truth = crate::benchmark::images::GroundTruth::Manifest;
    set.images[0].gt = Some(vec![GtBox {
        label: "person".into(),
        bbox: [4.0, 4.0, 40.0, 40.0],
        ignore: false,
        crowd: false,
    }]);
    let (_, mut m) = crate::benchmark::cameras::tests::scored_results(&set);
    m.model = "a".into();
    m.run_id = Some(NOW.into());
    save_run(&path, with("2026.0", vec![m])).unwrap();
    let stored = StoredPreds::load(&dir.join(PREDS_FILE)).unwrap().unwrap();
    let runs: Vec<(&str, usize)> = stored
        .runs
        .iter()
        .map(|r| (r.model.as_str(), r.images[0].preds.len()))
        .collect();
    assert_eq!(runs, [("a", 1)]);
}
