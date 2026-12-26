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
