//! Tests of `--threshold-search` over stored predictions ([`super`]): what it leaves out, the folders it
//! finds, and that `--apply`, `--apply-threshold` and `--report` work without a run.

use super::*;
use crate::benchmark::cli::tests::{parse, stored_run};
use crate::test_dirs::TempDir;

/// Run the stored search of `argv` on the config `path`, on the machine `here`, with the options as
/// `change` leaves them.
fn stored(
    path: &Path,
    argv: &[&str],
    here: HardwareSummary,
    change: impl FnOnce(&mut BenchArgs),
) -> StoredFound {
    let mut all = vec!["x", "--threshold-search", "--json"];
    all.extend_from_slice(argv);
    let mut args = parse(&all).unwrap();
    change(&mut args);
    let config = Config::load(path).unwrap();
    stored_threshold_search(&args, &config, path, &|| here.clone())
        .unwrap()
        .expect("predictions are stored")
}

/// What `--json` prints of `found`, read back.
fn document(found: &StoredFound) -> serde_json::Value {
    serde_json::from_str(&serde_json::to_string_pretty(found).unwrap()).unwrap()
}

/// The document of a search on the machine of the stored results.
fn found(path: &Path, argv: &[&str]) -> serde_json::Value {
    document(&stored(path, argv, HardwareSummary::default(), |_| {}))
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
    // Each option names what it left; a reader of the document has no other word of it.
    for left in [
        "--apply: removed: unchanged",
        "--apply-threshold: removed on ",
    ] {
        assert!(warnings.contains(left), "{left}: {warnings}");
    }
    assert!(warnings.contains("--tag narrow"), "{warnings}");
    let html = std::fs::read_to_string(&report).unwrap();
    assert!(html.contains("ipcam-general"));
}

/// An option that fails does not take the document away: it is in the errors, beside the results and what
/// was written before it.
#[test]
fn what_fails_is_in_the_document() {
    let dir = TempDir::new("search-errors");
    let (path, mut results, _) = stored_run(&dir);
    results.models[0].recommended = Some("openvino:cpu".into());
    results.models[1].recommended = None;
    results.save(&results_path(&path)).unwrap();
    // A folder in the report's place cannot be written.
    let report = dir.join("r.html");
    std::fs::create_dir(&report).unwrap();
    let argv = ["--apply", "--report", report.to_str().unwrap()];
    let same = HardwareSummary::default;

    let got = stored(&path, &argv, same(), |_| {});
    assert!(!got.ok());
    let v = document(&got);
    assert!(
        v["errors"][0].as_str().unwrap().starts_with("--report: "),
        "{v:#}"
    );
    assert_eq!(v["applied"].as_array().unwrap().len(), 1, "{v:#}");
    assert_eq!(v["results"].as_array().unwrap().len(), 2);

    // The search itself fails: the parser would refuse this value.
    let got = stored(&path, &["--apply"], same(), |a| a.iou = Some(0.0));
    assert!(!got.ok());
    let v = document(&got);
    let error = v["errors"][0].as_str().unwrap();
    assert!(error.starts_with("--threshold-search: iou"), "{error}");
}

/// Results of another machine: `--apply` leaves the devices, `--apply-threshold` saves and says so.
#[test]
fn stored_results_of_other_hardware_are_said() {
    let dir = TempDir::new("search-elsewhere");
    let (path, mut results, _) = stored_run(&dir);
    results.models[0].recommended = Some("openvino:cpu".into());
    results.models[1].recommended = None;
    results.save(&results_path(&path)).unwrap();
    let here = HardwareSummary {
        cpu: "another one".into(),
        gpus: vec!["#0 New card (NVIDIA, discrete)".into()],
        ..Default::default()
    };
    let argv = ["--apply", "--apply-threshold"];
    let v = document(&stored(&path, &argv, here, |_| {}));
    assert!(v.get("applied").is_none(), "{v:#}");
    let warnings = v["warnings"].to_string();
    for part in [
        "--apply: ipcam-general: unchanged (measured on other hardware: the GPUs changed",
        "--apply-threshold: the stored results were measured on other hardware",
    ] {
        assert!(warnings.contains(part), "{part}: {warnings}");
    }
    let saved = Config::load(&path).unwrap();
    assert_eq!(saved.models[0].device, None);
    assert_eq!(saved.models[0].device_thresholds.len(), 2);
    // On the machine of the results nothing is said of it.
    let v = found(&path, &argv);
    assert_eq!(v["applied"].as_array().unwrap().len(), 1, "{v:#}");
    assert!(!v["warnings"].to_string().contains("other hardware"));
}

/// Only the models of `--search-model` are applied, and a pick that `--apply-threshold` leaves out for
/// what its model trained on says so (P17).
#[test]
fn search_model_limits_what_is_applied() {
    let dir = TempDir::new("search-model");
    let (path, mut results, _) = stored_run(&dir);
    let argv = ["--search-model", "dfine-s", "--apply-threshold"];
    let v = found(&path, &argv);
    let rows = v["suggested"].as_array().unwrap();
    assert!(rows.iter().all(|r| r["model"] == "dfine-s"), "{v:#}");
    let saved = Config::load(&path).unwrap();
    assert!(saved.models[0].device_thresholds.is_empty());
    let picks = v["cross_validated"].as_array().unwrap();
    assert_eq!(picks.len(), 1, "{v:#}");
    assert!(picks[0].get("trained_on").is_none(), "{v:#}");

    results.models[1].trained_on_share = Some(0.4);
    results.save(&results_path(&path)).unwrap();
    let v = found(&path, &argv);
    let why = crate::benchmark::combos::PICK_TRAINED;
    assert_eq!(v["cross_validated"][0]["trained_on"], why, "{v:#}");
    assert!(v["cross_validated"][0]["threshold"].is_number());
    assert_eq!(v["suggested"][0]["refusal"], why, "{v:#}");
}

/// An option that does nothing with stored predictions is not dropped without a word.
#[test]
fn options_of_a_run_are_said_to_be_unused() {
    let of = |argv: &[&str]| {
        let mut all = vec!["x", "--threshold-search"];
        all.extend_from_slice(argv);
        not_used(&parse(&all).unwrap())
    };
    let none: [String; 0] = [];
    assert_eq!(of(&["--dataset", "sample"]), none);
    for option in [
        &["--model", "a.onnx"][..],
        &["--all-devices"],
        &["--images", "pics"],
        &["--max-images", "5"],
        &["--reference-model", "m"],
        &["--repeat", "2"],
        &["--warmup", "1"],
        &["--served"],
        &["--burst"],
    ] {
        let said = of(option);
        assert_eq!(said.len(), 1, "{option:?}");
        let want = format!("{} not used: ", option[0]);
        assert!(said[0].starts_with(&want), "{said:?}");
    }
    let w = of(&["--model", "a.onnx", "--served"]);
    assert!(w[0].starts_with("--model, --served not used"), "{w:?}");

    // They choose the pick and the ranks of a search, but not the device a run recommended.
    let judged = ["--goal", "f2", "--accuracy-weight", "0.5"];
    assert_eq!(of(&judged), none);
    let mut with_apply = judged.to_vec();
    with_apply.push("--apply");
    let w = of(&with_apply);
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].starts_with("--goal, --accuracy-weight not used by --apply"),
        "{w:?}"
    );
}

/// C3: `--dataset dir:<folder>` finds the stored set of that folder, however its run was given it.
#[test]
fn a_typed_folder_finds_its_stored_set() {
    let (mut results, _) = crate::benchmark::search::tests::fixture();
    let base = std::env::temp_dir();
    results.image_sets[0].id = "dir:pics".into();
    results.image_sets[0].dir = Some(base.join("pics").join("images"));
    results.image_sets[1].id = format!("dir:{}", base.join("other").display());
    let config = Config::default();
    let ids = |typed: &str| dataset_ids(&[typed.to_string()], &results, &config, Some(&base));
    assert_eq!(ids("dir:./pics"), ["dir:./pics", "dir:pics"]);
    assert_eq!(
        ids("dir:other"),
        ["dir:other", results.image_sets[1].id.as_str()]
    );
    assert_eq!(ids("night-set"), ["night-set"]);
    let elsewhere = dataset_ids(&["dir:pics2".into()], &results, &config, Some(&base));
    assert_eq!(elsewhere, ["dir:pics2"]);
    // In the data folder its set has the short name, also where the run's folder was not kept.
    results.image_sets[0].dir = None;
    let config = Config {
        download_dir: Some(base.clone()),
        ..Default::default()
    };
    let short = dataset_ids(&["dir:./pics".into()], &results, &config, Some(&base));
    assert_eq!(short, ["dir:./pics", "dir:pics"]);
}
