//! Tests of the steps after a sweep ([`super`]) that need no runtime: what the options did is in the run's
//! one document, also when one of them fails.

use super::*;
use crate::benchmark::cli::apply::named_device;
use crate::benchmark::cli::tests::{parse, stored_run};
use crate::test_dirs::TempDir;

/// The document of a run whose sweep gave the results of [`stored_run`] in `dir`, with the options `args`.
fn document(dir: &TempDir, args: &BenchArgs) -> (bool, serde_json::Value) {
    let (path, mut results, preds) = stored_run(dir);
    results.models[0].recommended = Some("openvino:cpu".into());
    results.models[1].recommended = None;
    let config = Config::load(&path).unwrap();
    let goal = crate::benchmark::eval::Goal::default();
    let found = Found {
        args,
        config: &config,
        config_path: &path,
        results: &results,
        preds: &preds,
        plain: results.models.iter().collect(),
        goal: &goal,
        weights: Default::default(),
        device: &named_device,
        elsewhere: None,
        unread: None,
        kept: Kept::Stored,
        fresh: true,
    };
    let mut report = Report::new(Default::default(), Vec::new(), &[], Vec::new());
    follow_up(&found, &mut report);
    let text = serde_json::to_string_pretty(&report).unwrap();
    (report.ok(), serde_json::from_str(&text).unwrap())
}

/// What `--apply`, `--apply-threshold`, `--report` and `--threshold-search` did is in the report.
#[test]
fn the_report_of_a_run_has_what_the_options_did() {
    let dir = TempDir::new("follow-up");
    let out = dir.join("r.md");
    let mut args = parse(&["x", "--json", "--apply", "--apply-threshold"]).unwrap();
    args.threshold_search = true;
    args.report = Some(out.clone());
    let (ok, v) = document(&dir, &args);
    assert!(ok, "{v:#}");
    assert_eq!(v["applied"].as_array().unwrap().len(), 1, "{v:#}");
    assert_eq!(v["applied_thresholds"].as_array().unwrap().len(), 3);
    assert_eq!(v["suggested"].as_array().unwrap().len(), 3);
    assert_eq!(v["search"]["results"].as_array().unwrap().len(), 2);
    assert_eq!(v["search"]["cross_validated"].as_array().unwrap().len(), 2);
    let warnings = v["warnings"].to_string();
    assert!(
        warnings.contains("--apply: dfine-s: unchanged"),
        "{warnings}"
    );
    assert!(out.is_file());

    let (ok, v) = document(&dir, &parse(&["x", "--json"]).unwrap());
    assert!(ok);
    for none in ["applied", "applied_thresholds", "suggested", "search"] {
        assert!(v.get(none).is_none(), "{none}: {v:#}");
    }
}

/// A step that fails after the sweep is an error in the report; what was done before it is there too.
#[test]
fn a_failed_step_leaves_the_report_of_the_run() {
    let dir = TempDir::new("follow-up-errors");
    let mut args = parse(&["x", "--json", "--apply", "--threshold-search"]).unwrap();
    // A folder that is not there, and a value the parser refuses.
    args.report = Some(dir.join("missing").join("r.md"));
    args.iou = Some(0.0);
    let (ok, v) = document(&dir, &args);
    assert!(!ok);
    let errors: Vec<&str> = v["errors"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e.as_str())
        .collect();
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(errors[0].starts_with("--report: "), "{errors:?}");
    assert!(
        errors[1].starts_with("--threshold-search: iou"),
        "{errors:?}"
    );
    assert_eq!(v["applied"].as_array().unwrap().len(), 1, "{v:#}");
    assert!(v.get("search").is_none());
}

/// Results that could not be saved: the options that were left out are named.
#[test]
fn results_that_are_not_saved_name_what_was_left_out() {
    let e = anyhow::anyhow!("the disk is full");
    let said = |argv: &[&str]| not_saved(&parse(argv).unwrap(), &e);
    let plain = "the results could not be saved: the disk is full";
    assert_eq!(said(&["x", "--all-devices"]), plain);
    assert_eq!(
        said(&["x", "--apply", "--report", "r.md"]),
        format!("{plain}; not done for that reason: --apply, --report")
    );
}

/// With `--json` nothing is said while the run goes on; after a Ctrl-C, when no document follows, these
/// lines have all of it.
#[test]
fn the_problems_of_a_quiet_run_are_kept_for_the_end() {
    let mut report = Report::new(
        Default::default(),
        vec!["no such model".into()],
        &[],
        vec!["left out".into()],
    );
    report.warn(true, "an earlier result was dropped".into());
    report.logged(vec!["a copy of the results is kept".into()]);
    report.error(true, "a: no frames left".into());
    let want = [
        "warning: left out",
        "warning: an earlier result was dropped",
        "error: no such model",
        "error: a: no frames left",
    ];
    assert_eq!(
        report.problems(),
        want,
        "what the log has said is not said again"
    );
    assert!(
        report
            .warnings
            .contains(&"a copy of the results is kept".to_string())
    );
}
