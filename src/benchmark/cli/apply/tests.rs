//! Tests of what `--apply`, `--apply-threshold` and `--report` do with results ([`super`]), and what they
//! say of a model that stays as it was.

use super::*;
use crate::benchmark::cli::tests::{parse, stored_run};
use crate::benchmark::eval::tune::suggestions;
use crate::test_dirs::TempDir;

/// The texts of an option for a person.
fn text<C>(a: &Applied<C>, args: &BenchArgs) -> String {
    a.lines("--apply", DEVICES, Path::new("c.json"), args)
        .join("\n")
}

/// `--apply-threshold` writes the suggestions (the Tune view's picks, the web UI's rule) of
/// the configured models into their profiles; an unsavable one stays as it was, with its reason.
#[test]
fn apply_thresholds_writes_the_suggestions() {
    let dir = TempDir::new("apply-thresholds");
    let (path, results, preds) = stored_run(&dir);
    let goal = crate::benchmark::eval::Goal::default();
    let mut s = suggestions(&results, &preds, &goal, Default::default(), None);
    assert_eq!(s.len(), 3, "every stored combo");
    assert!(
        s.iter()
            .all(|x| x.threshold.is_some() && x.refusal.is_none()),
        "{s:?}"
    );
    // One the page would refuse, and one of a model that is not configured.
    s[2].refusal = Some("not savable: a flat curve".into());
    s.push(Suggested {
        model: "removed".into(),
        device: "ort:cpu".into(),
        threshold: Some(0.4),
        refusal: None,
        low_confidence: None,
        recommended: true,
        figures: None,
    });
    let (applied, rows) = apply_thresholds(&["no-preds".to_string()], &s, &path).unwrap();
    let want: Vec<(String, String, Option<f32>, Option<f32>)> = s[..2]
        .iter()
        .map(|x| (x.model.clone(), x.device.clone(), None, x.threshold))
        .collect();
    assert_eq!(
        applied
            .changes
            .iter()
            .map(|c| (c.model.clone(), c.device.clone(), c.from, c.to))
            .collect::<Vec<_>>(),
        want
    );
    assert_eq!(
        rows.iter()
            .map(|r| (r.saved, r.refusal.as_deref()))
            .collect::<Vec<_>>(),
        [
            (true, None),
            (true, None),
            (false, Some("not savable: a flat curve")),
            (false, Some(NOT_CONFIGURED)),
        ]
    );
    let args = parse(&["x"]).unwrap();
    let said = text(&applied, &args);
    for part in [
        ": saved ",
        "(not savable: a flat curve)",
        "removed on ort:cpu: unchanged (it is not in the config)",
        "no-preds: unchanged (",
    ] {
        assert!(said.contains(part), "{part}: {said}");
    }
    let saved = Config::load(&path).unwrap();
    assert_eq!(saved.models[0].device_thresholds.len(), 2);
    assert!(
        saved.models[1].device_thresholds.is_empty(),
        "refused: unchanged"
    );
    assert_eq!(saved.models[0].confidence_threshold, None);
    // Again: nothing to change, and "already" only without the ones left out.
    let (again, rows) = apply_thresholds(&[], &s, &path).unwrap();
    assert!(again.changes.is_empty() && rows[0].saved);
    let said = text(&again, &args);
    assert!(!said.contains("already"), "{said}");
    let (again, _) = apply_thresholds(&[], &s[..2], &path).unwrap();
    assert!(text(&again, &args).contains("already has"));
}

/// P17: `--apply-threshold` leaves out a threshold picked on images its model trained on, names it with
/// the reason, and saves the others.
#[test]
fn a_threshold_of_a_model_that_trained_on_the_images_is_not_applied() {
    use crate::benchmark::combos::PICK_TRAINED;
    let dir = TempDir::new("apply-trained");
    let (path, mut results, preds) = stored_run(&dir);
    results.models[0].trained_on_share = Some(0.4);
    let config = Config::load(&path).unwrap();
    let args = parse(&["x", "--json"]).unwrap();
    let goal = crate::benchmark::eval::Goal::default();
    let found = Found {
        args: &args,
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
        fresh: false,
    };
    let mut done = Done::default();
    found.save_thresholds(&mut done).unwrap();
    let rows: Vec<(&str, bool, Option<&str>)> = done
        .suggested
        .iter()
        .map(|r| (r.model.as_str(), r.saved, r.refusal.as_deref()))
        .collect();
    let out = ("ipcam-general", false, Some(PICK_TRAINED));
    assert_eq!(rows, [out, out, ("dfine-s", true, None)]);
    let named = format!("ipcam-general on ort:coreml: unchanged ({PICK_TRAINED})");
    assert!(
        done.warnings.iter().any(|w| w.contains(&named)),
        "{:?}",
        done.warnings
    );
    let saved = Config::load(&path).unwrap();
    assert!(saved.models[0].device_thresholds.is_empty());
    assert_eq!(saved.models[1].device_thresholds.len(), 1);
}

/// C1: nothing that could be applied is not "already": neither with no plain result, nor when every
/// pick was refused.
#[test]
fn nothing_looked_at_is_not_already_so() {
    let dir = TempDir::new("apply-nothing");
    let (path, results, preds) = stored_run(&dir);
    let args = parse(&["x"]).unwrap();
    let before = std::fs::read(&path).unwrap();

    let (none, _) = apply_devices(&[], None, &path).unwrap();
    let said = text(&none, &args);
    assert!(said.contains("nothing to apply"), "{said}");
    assert!(said.contains("--served"), "{said}");
    assert!(!said.contains("already"), "{said}");
    // JSON says it as a warning.
    let left = none.left("--apply", DEVICES, Path::new("c.json"), &args);
    assert_eq!(left, [said]);

    let (none, _) = apply_thresholds(&[], &[], &path).unwrap();
    assert!(text(&none, &args).contains("nothing to apply"));
    let named = parse(&["x", "--threshold-search", "--search-model", "zzz"]).unwrap();
    assert!(text(&none, &named).contains("--search-model"));

    let goal = crate::benchmark::eval::Goal::default();
    let mut s = suggestions(&results, &preds, &goal, Default::default(), None);
    for x in &mut s {
        x.refusal = Some("not savable: pseudo labels".into());
    }
    let (refused, _) = apply_thresholds(&[], &s, &path).unwrap();
    let said = text(&refused, &args);
    assert!(said.contains("nothing changed in"), "{said}");
    assert!(!said.contains("already"), "{said}");
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

/// `--apply`: the recommended device of each configured model; the others are named with the reason.
#[test]
fn apply_devices_writes_the_recommended_ones() {
    let dir = TempDir::new("apply-devices");
    let (path, mut results, _) = stored_run(&dir);
    results.models[0].recommended = Some("openvino:cpu".into());
    results.models[1].recommended = None;
    results.models[1].recommendation = "no device was fast enough".into();
    let mut gone = results.models[0].clone();
    gone.model = "removed".into();
    results.models.push(gone);
    let plain: Vec<&ModelResult> = results.models.iter().collect();
    let args = parse(&["x"]).unwrap();
    let (applied, _) = apply_devices(&plain, None, &path).unwrap();
    let said = text(&applied, &args);
    assert_eq!(applied.changes.len(), 1, "{said}");
    for part in [
        "dfine-s: unchanged (no device was fast enough)",
        "removed: unchanged (it is not in the config)",
    ] {
        assert!(said.contains(part), "{part}: {said}");
    }
    let saved = Config::load(&path).unwrap();
    assert_eq!(saved.models[0].device.as_deref(), Some("openvino:cpu"));
    assert_eq!(saved.models[1].device, None);
    let (again, _) = apply_devices(&plain[..1], None, &path).unwrap();
    assert!(text(&again, &args).contains("already has"));
}

/// Results of another machine: no device is written, and each model says why.
#[test]
fn devices_of_other_hardware_are_not_applied() {
    let dir = TempDir::new("apply-elsewhere");
    let (path, mut results, _) = stored_run(&dir);
    for m in &mut results.models {
        m.recommended = Some("openvino:gpu.1".into());
    }
    results.models[1].model = "removed".into();
    let plain: Vec<&ModelResult> = results.models.iter().collect();
    let before = std::fs::read(&path).unwrap();
    let why = Some("the CPU changed (a -> b)");
    let (applied, _) = apply_devices(&plain, why, &path).unwrap();
    let said = text(&applied, &parse(&["x"]).unwrap());
    for part in [
        "nothing changed in",
        "ipcam-general: unchanged (measured on other hardware: the CPU changed (a -> b)",
        "removed: unchanged (it is not in the config)",
    ] {
        assert!(said.contains(part), "{part}: {said}");
    }
    assert!(applied.changes.is_empty());
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

/// C6: predictions that cannot be read are not "none": the run says so. A file that is not there, or
/// that `--no-save` leaves alone, is no reason to warn.
#[test]
fn unreadable_stored_predictions_are_said() {
    let dir = TempDir::new("apply-preds");
    let config = dir.join("cfg.json");
    assert!(earlier_preds(&config, false).unwrap().is_none());
    // A folder in the file's place cannot be read.
    std::fs::create_dir(preds_path(&config)).unwrap();
    assert!(earlier_preds(&config, false).is_err());
    assert!(earlier_preds(&config, true).unwrap().is_none());
}

/// A config file that cannot be read any more: the report is written, and says what it compares with.
#[test]
fn a_report_without_the_config_file_of_now_says_so() {
    let dir = TempDir::new("apply-report");
    let (path, results, preds) = stored_run(&dir);
    let config = Config::load(&path).unwrap();
    let args = parse(&["x"]).unwrap();
    let goal = crate::benchmark::eval::Goal::default();
    let found = Found {
        args: &args,
        config: &config,
        config_path: &path,
        results: &results,
        preds: &preds,
        plain: Vec::new(),
        goal: &goal,
        weights: Default::default(),
        device: &named_device,
        elsewhere: None,
        unread: None,
        kept: Kept::Stored,
        fresh: true,
    };
    let out = dir.join("r.md");
    assert_eq!(found.write_report(&out).unwrap(), None);
    std::fs::write(&path, "{ broken").unwrap();
    std::fs::remove_file(&out).unwrap();
    let w = found.write_report(&out).unwrap().unwrap();
    assert!(w.contains("when this command began"), "{w}");
    assert!(out.is_file());
}

/// A stored result is plain by its name, unless a configured model has just that name.
#[test]
fn as_served_and_variant_results_are_not_applied() {
    let mut config = Config::default();
    assert!(is_plain(&config, "m"));
    assert!(!is_plain(&config, "m+served"));
    assert!(!is_plain(&config, "m+filters"));
    config.models = vec![ModelConfig {
        name: Some("m+filters".into()),
        path: "models/a.onnx".into(),
        ..Default::default()
    }];
    assert!(is_plain(&config, "m+filters"));
}

/// Without a runtime only a device that is named is known.
#[test]
fn the_device_of_a_model_without_a_runtime() {
    let mut m = ModelConfig {
        name: Some("m".into()),
        path: "models/m.onnx".into(),
        device: Some("GPU".into()),
        ..Default::default()
    };
    let mut config = Config::default();
    let gpu = named_device(&config, &m).unwrap();
    assert!(crate::config::same_device(&gpu, "openvino:gpu"), "{gpu}");
    config.force_cpu = true;
    assert_eq!(named_device(&config, &m), None);
    config.force_cpu = false;
    m.device = Some("auto".into());
    assert_eq!(named_device(&config, &m), None);
}

/// Predictions of earlier runs that cannot be read: the report does not call them missing.
#[test]
fn a_report_says_that_stored_predictions_could_not_be_read() {
    let dir = TempDir::new("apply-unread");
    let (path, results, _) = stored_run(&dir);
    let config = Config::load(&path).unwrap();
    let args = parse(&["x"]).unwrap();
    let goal = crate::benchmark::eval::Goal::default();
    let none = StoredPreds::default();
    let out = dir.join("r.md");
    let report = |unread: Option<&str>| {
        let found = Found {
            args: &args,
            config: &config,
            config_path: &path,
            results: &results,
            preds: &none,
            plain: Vec::new(),
            goal: &goal,
            weights: Default::default(),
            device: &named_device,
            elsewhere: None,
            unread: unread.map(Into::into),
            kept: Kept::Stored,
            fresh: true,
        };
        found.write_report(&out).unwrap();
        std::fs::read_to_string(&out).unwrap()
    };
    let why = "could not be read: access denied";
    assert!(report(Some("access denied")).contains(why));
    let text = report(None);
    assert!(!text.contains("could not be read"));
    assert!(text.contains("no stored predictions"), "{text}");
}

/// The report of a run that `--no-save` kept out of the stored results names no command that would save
/// from those: they are another run's.
#[test]
fn a_report_of_results_that_are_not_stored_names_no_save() {
    let dir = TempDir::new("apply-kept");
    let (path, results, preds) = stored_run(&dir);
    let config = Config::load(&path).unwrap();
    let args = parse(&["x", "--no-save"]).unwrap();
    let goal = crate::benchmark::eval::Goal::default();
    let out = dir.join("r.md");
    let report = |kept: Kept| {
        let found = Found {
            args: &args,
            config: &config,
            config_path: &path,
            results: &results,
            preds: &preds,
            plain: Vec::new(),
            goal: &goal,
            weights: Default::default(),
            device: &named_device,
            elsewhere: None,
            unread: None,
            kept,
            fresh: true,
        };
        found.write_report(&out).unwrap();
        std::fs::read_to_string(&out).unwrap()
    };
    let command = "--threshold-search --apply-threshold";
    assert!(report(Kept::Stored).contains(command));
    let text = report(Kept::NotSaved);
    assert!(!text.contains(command) && text.contains("were not saved"));
}

/// `--dataset` chooses the images of a run, so it reaches what is saved; of stored results it narrows only
/// what is shown.
#[test]
fn the_dataset_of_a_run_reaches_what_is_saved() {
    let argv = ["x", "--threshold-search", "--dataset", "sample"];
    let args = parse(&argv).unwrap();
    assert!(
        narrowed(&args, false)
            .unwrap()
            .starts_with("--dataset narrow")
    );
    assert_eq!(narrowed(&args, true), None);
    let mut both = argv.to_vec();
    both.extend(["--tag", "night"]);
    let note = narrowed(&parse(&both).unwrap(), true).unwrap();
    assert!(note.starts_with("--tag narrow"), "{note}");
}
