//! Tests of the printed tables ([`super`]): the agreement text, the burst lines.

use super::*;

#[test]
fn agreement_texts() {
    use crate::benchmark::report::Agreement;
    let mut r = RunResult {
        model: "m".into(),
        path: String::new(),
        family: String::new(),
        requested_device: String::new(),
        device: String::new(),
        device_name: String::new(),
        spec: String::new(),
        fell_back: false,
        input: String::new(),
        image: String::new(),
        image_size: String::new(),
        images: 1,
        compile_ms: 0.0,
        cache: String::new(),
        warmup_iterations: 0,
        warmup_ms: 0.0,
        warmup_runs: 0,
        tuning: None,
        served_threshold: None,
        served_threshold_source: None,
        live_requests: None,
        live_requests_per_min: None,
        video_decode_pct: None,
        repeat: 1,
        stages_ms: Default::default(),
        throughput_fps: 0.0,
        pipelined: false,
        detections: Vec::new(),
        by_resolution: Vec::new(),
        accuracy: None,
        accuracy_note: None,
        reference_for: Vec::new(),
        preds_capped_images: 0,
        tag_recall: vec![],
        grades: None,
        agreement: None,
        served: None,
        burst: None,
        per_image: Vec::new(),
        eval_preds: Vec::new(),
    };
    assert_eq!(agreement_text(&r), "-");
    let a = |verdict, matched, only_device, only_reference| Agreement {
        reference: "openvino:cpu".into(),
        matched,
        only_device,
        only_reference,
        max_confidence_diff: 0.0,
        mean_confidence_diff: 0.0,
        score: 0.0,
        verdict,
        images: 1,
    };
    r.agreement = Some(a(Verdict::Minor, 2, 0, 1));
    assert_eq!(agreement_text(&r), "minor (2/3)");
    r.agreement = Some(a(Verdict::Disagrees, 0, 0, 3));
    assert_eq!(agreement_text(&r), "BAD (0/3)");
    r.agreement = Some(a(Verdict::Reference, 3, 0, 0));
    assert_eq!(agreement_text(&r), "ref");
    r.agreement = Some(Agreement::not_checked());
    assert_eq!(agreement_text(&r), "unchecked");
    // BM-07: counts near usize::MAX from a hand-edited benchmark.json do not overflow.
    r.agreement = Some(a(Verdict::Minor, usize::MAX, usize::MAX, 1));
    assert_eq!(
        agreement_text(&r),
        format!("minor ({}/{})", usize::MAX, usize::MAX)
    );
}

/// B10: no gap inside a line.
#[test]
fn the_burst_lines_have_no_gaps() {
    let mut r = crate::benchmark::report::test_support::dev("cpu", 10.0, Vec::new())
        .run
        .unwrap();
    r.burst = Some(crate::benchmark::burst::BurstResult {
        requests: 96,
        answered: 96,
        triggers: 24,
        frames: 12,
        frame_sets: vec!["cameras".into()],
        ..Default::default()
    });
    let lines = burst_lines(&r);
    assert!(lines.len() > 1, "{lines:?}");
    for l in lines {
        assert!(!l.trim_start().contains("  "), "{l:?}");
    }
}

/// C16: the terminal names the values that a save writes and how to save them; a model that is not in the
/// config has none.
#[test]
fn the_values_to_save_are_named_with_how_to_save_them() {
    use super::thresholds::saves_lines;
    use crate::benchmark::cli::tests::stored_run;
    use crate::benchmark::eval::{Goal, tune::suggestions};
    use crate::benchmark::export::saves::Kept;
    let dir = crate::test_dirs::TempDir::new("print-saves");
    let (path, results, preds) = stored_run(&dir);
    let mut config = crate::config::Config::load(&path).unwrap();
    let goal = Goal::default();
    let suggested = suggestions(&results, &preds, &goal, Default::default(), None);
    let of = |config: &crate::config::Config, model: &str, kept: Kept| -> (String, String) {
        let lines = saves_lines(&suggested, &goal, config, kept);
        let row = lines.iter().find(|l| l.contains(model)).unwrap().clone();
        (row, lines.last().unwrap().trim().to_string())
    };
    let s = suggested.iter().find(|s| s.model == "dfine-s").unwrap();
    let value = format!("{:.2}", s.threshold.unwrap());
    let (row, how) = of(&config, "dfine-s", Kept::Stored);
    // The value, and the images it was picked on.
    let set = &s.figures.as_ref().unwrap().set;
    assert!(row.contains(&format!("{value}  on {set}")), "{row}");
    let saved = &config.benchmark.goal;
    for kept in [Kept::Stored, Kept::NotSaved, Kept::PredictionsNotSaved] {
        assert_eq!(of(&config, "dfine-s", kept).1, kept.how(&goal, saved));
    }
    assert!(
        how.contains("--threshold-search --apply-threshold"),
        "{how}"
    );
    assert!(Kept::NotSaved.how(&goal, saved).contains("--no-save"));
    config.models.retain(|m| m.effective_name() != "dfine-s");
    let (row, _) = of(&config, "dfine-s", Kept::Stored);
    assert!(!row.contains(&value), "{row}");
    assert!(row.contains("not in the config"), "{row}");
    assert!(saves_lines(&[], &goal, &config, Kept::Stored).is_empty());
    // No value: nothing is said on saving one.
    config.models.clear();
    let lines = saves_lines(&suggested, &goal, &config, Kept::Stored);
    assert_eq!(lines.len(), 2 + suggested.len(), "{lines:?}");
}
