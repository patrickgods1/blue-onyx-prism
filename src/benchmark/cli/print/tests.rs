//! Tests of the printed tables ([`super`]): the p95 cell of a burst and the agreement text.

use super::*;

/// The p95 a Compare row shows is the one the speed budget is judged on: once burst requests
/// were sent never the idle time, also when nothing was answered.
#[test]
fn the_p95_cell_never_shows_the_idle_time_of_a_burst_nobody_answered() {
    use crate::benchmark::burst::BurstResult;
    use crate::benchmark::eval::compare::{BurstSpeed, FirstLoad, Speed};
    let speed = |burst: Option<BurstResult>| {
        let burst = burst.as_ref().map(BurstSpeed::of);
        Speed {
            p50_ms: Some(30.0),
            p95_ms: Some(40.0),
            p99_ms: None,
            frames: 10,
            decode_ms: 0.0,
            preprocess_ms: 0.0,
            infer_ms: 0.0,
            postprocess_ms: 0.0,
            burst_p95_ms: burst.as_ref().and_then(|b| b.p95_ms),
            burst,
            first_load: FirstLoad {
                compile_ms: 0.0,
                warmup_ms: 0.0,
                cache: String::new(),
            },
        }
    };
    let burst = |requests, answered| {
        let mut b = BurstResult {
            requests,
            answered,
            ..BurstResult::default()
        };
        b.latency_ms.p95 = 480.0;
        Some(b)
    };
    assert_eq!(p95_cell(&speed(None)), "40.0");
    assert_eq!(p95_cell(&speed(burst(96, 96))), "480.0b");
    // It did not load: nothing was sent.
    assert_eq!(p95_cell(&speed(burst(0, 0))), "40.0");
    assert_eq!(p95_cell(&speed(burst(96, 0))), "no answer");
}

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
