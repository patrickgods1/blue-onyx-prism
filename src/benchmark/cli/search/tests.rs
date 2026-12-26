//! Tests of `--threshold-search` over stored predictions ([`super`]): what it leaves out, the folders it
//! finds, and that `--apply`, `--apply-threshold` and `--report` work without a run.

use super::*;
use crate::benchmark::cli::tests::{parse, stored_run};
use crate::test_dirs::TempDir;

/// Run the stored search of `argv` on the config `path`; what `--json` prints, read back.
fn found(path: &Path, argv: &[&str]) -> serde_json::Value {
    let mut all = vec!["x", "--threshold-search", "--json"];
    all.extend_from_slice(argv);
    let args = parse(&all).unwrap();
    let config = Config::load(path).unwrap();
    let found = stored_threshold_search(&args, &config, path)
        .unwrap()
        .expect("predictions are stored");
    serde_json::from_str(&serde_json::to_string_pretty(&found).unwrap()).unwrap()
}

/// B3, B5: the stored results are applied and reported without a run, and the one document has the
/// search's own fields, the picks, and every suggestion with the reason it was not saved.
#[test]
fn stored_results_are_applied_and_reported_without_a_run() {
    let dir = TempDir::new("search-apply");
    let (path, mut results, preds) = stored_run(&dir);
    // A model that left the config: its pick is named, not saved.
    results.models[1].model = "removed".into();
    let mut preds = preds;
    preds.runs[2].model = "removed".into();
    results.models[0].recommended = Some("openvino:cpu".into());
    results.save(&results_path(&path)).unwrap();
    preds.save(&preds_path(&path)).unwrap();
    let report = dir.join("r.html");

    let plain = found(&path, &[]);
    assert!(plain.get("applied").is_none() && plain.get("suggested").is_none());
    assert_eq!(plain["results"].as_array().unwrap().len(), 2);
    assert!(plain["elapsed_ms"].is_number() && plain["errors"].is_array());
    assert_eq!(plain["cross_validated"].as_array().unwrap().len(), 2);
    assert!(plain["cross_validated"][0]["threshold"].is_number());
    assert!(
        Config::load(&path).unwrap().models[0]
            .device_thresholds
            .is_empty()
    );

    let v = found(
        &path,
        &[
            "--apply",
            "--apply-threshold",
            "--report",
            report.to_str().unwrap(),
            "--tag",
            "camera:a",
        ],
    );
    let saved = Config::load(&path).unwrap();
    assert_eq!(saved.models[0].device.as_deref(), Some("openvino:cpu"));
    assert_eq!(saved.models[0].device_thresholds.len(), 2, "both devices");
    assert_eq!(v["applied"].as_array().unwrap().len(), 1, "{v:#}");
    assert_eq!(v["applied_thresholds"].as_array().unwrap().len(), 2);
    let rows = v["suggested"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    let gone = rows.iter().find(|r| r["model"] == "removed").unwrap();
    assert_eq!(gone["saved"], false);
    assert_eq!(gone["refusal"], "it is not in the config");
    assert!(rows.iter().filter(|r| r["saved"] == true).count() == 2);
    let warnings = v["warnings"].to_string();
    assert!(warnings.contains("removed: unchanged"), "{warnings}");
    assert!(warnings.contains("--tag narrow"), "{warnings}");
    let html = std::fs::read_to_string(&report).unwrap();
    assert!(html.contains("ipcam-general"));
}

/// Only the models of `--search-model` are applied.
#[test]
fn search_model_limits_what_is_applied() {
    let dir = TempDir::new("search-model");
    let (path, ..) = stored_run(&dir);
    let v = found(&path, &["--search-model", "dfine-s", "--apply-threshold"]);
    let rows = v["suggested"].as_array().unwrap();
    assert!(rows.iter().all(|r| r["model"] == "dfine-s"), "{v:#}");
    let saved = Config::load(&path).unwrap();
    assert!(saved.models[0].device_thresholds.is_empty());
}

/// An option that chooses what to run is not dropped without a word.
#[test]
fn options_of_a_run_are_said_to_be_unused() {
    let of = |argv: &[&str]| not_used(&parse(argv).unwrap());
    assert_eq!(
        of(&["x", "--threshold-search", "--dataset", "sample"]),
        None
    );
    let w = of(&["x", "--threshold-search", "--model", "a.onnx", "--served"]).unwrap();
    assert!(w.starts_with("--model, --served not used"), "{w}");
}

/// C3: `--dataset dir:<folder>` finds the stored set of that folder, however its run was given it.
#[test]
fn a_typed_folder_finds_its_stored_set() {
    let (mut results, _) = crate::benchmark::search::tests::fixture();
    let base = std::env::temp_dir();
    results.image_sets[0].id = "dir:pics".into();
    results.image_sets[0].dir = Some(base.join("pics").join("images"));
    results.image_sets[1].id = format!("dir:{}", base.join("other").display());
    let ids = |typed: &str| dataset_ids(&[typed.to_string()], &results, Some(&base));
    assert_eq!(ids("dir:./pics"), ["dir:./pics", "dir:pics"]);
    assert_eq!(
        ids("dir:other"),
        ["dir:other", results.image_sets[1].id.as_str()]
    );
    assert_eq!(ids("night-set"), ["night-set"]);
    let elsewhere = dataset_ids(&["dir:pics2".into()], &results, Some(&base));
    assert_eq!(elsewhere, ["dir:pics2"]);
}
