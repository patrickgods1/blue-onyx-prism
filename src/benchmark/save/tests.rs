//! Tests of a save ([`super`]): no saved result is lost by one that replaces or drops it (N62).
//! That the command line and the service write the same file is tested in
//! `src/benchmark/service/run/tests.rs`.

use super::*;
use crate::benchmark::history::{History, history_path};
use crate::benchmark::report::test_support::{dev, model, scene};
use crate::benchmark::report::{ASIDE_TAG, HardwareSummary, RuntimeVersions};
use crate::json_aside::asides;
use crate::test_dirs::TempDir;
use std::path::PathBuf;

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

fn save_run(path: &Path, results: BenchmarkResults) -> Result<Saved> {
    let run = Save {
        path,
        results,
        sets: &[],
        cameras: None,
        goal: &Goal::default(),
        metric: AccuracyMetric::default(),
        weights: Weights::default(),
        cancelled: None,
    };
    save(run, &mut RunSnapshot::default(), BenchmarkResults::merge)
}

/// The run ids the history beside `path` has of model `name`.
fn recorded(path: &Path, name: &str) -> Vec<String> {
    let h = History::load(&history_path(path))
        .unwrap()
        .unwrap_or_default();
    h.entries(name).iter().map(|e| e.run_id.clone()).collect()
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

/// The history gets them before the results file is replaced: whatever ends the save in between,
/// they are in one of the two. (A folder in the results' place stands in for that end.)
#[test]
fn the_history_comes_before_the_results_file() {
    let dir = TempDir::new("save-order");
    let path = dir.join("benchmark.json");
    std::fs::create_dir(&path).unwrap();
    let before = with("2026.0", vec![ran("a", EARLIER)]);
    let seeds = history::seed_entries(&before);
    let new = with("2026.4", vec![failed("a")]);
    let merged = BenchmarkResults::merge(Some(before), new);
    let e = replace(&path, &seeds, &merged).unwrap_err();
    assert!(format!("{e:#}").contains("benchmark.json"), "{e:#}");
    assert_eq!(recorded(&path, "a"), [EARLIER]);
}

/// A history that cannot take them: a copy of the results file keeps them, and the person is told
/// where. Without a copy either, the file is not replaced.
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

#[test]
fn nothing_is_replaced_when_the_results_can_be_kept_nowhere() {
    let dir = TempDir::new("save-nowhere");
    let path = dir.join("benchmark.json");
    std::fs::create_dir(history_path(&path)).unwrap();
    let before = with("2026.0", vec![ran("a", EARLIER)]);
    let seeds = history::seed_entries(&before);
    let merged = BenchmarkResults::merge(Some(before), with("2026.4", vec![failed("a")]));
    // No file to copy: the copy fails as it does on a full disk.
    let e = replace(&path, &seeds, &merged).unwrap_err();
    assert!(format!("{e:#}").contains("not overwriting"), "{e:#}");
    assert!(!path.exists());
}
