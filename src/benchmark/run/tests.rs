//! Tests of the parts of a run ([`super`]): the timings and a cancel. The compile cache's status
//! has its test in `src/benchmark/run/cache/tests.rs`, the read-ahead loop in
//! `src/benchmark/run_tests.rs`.

use super::timings::Timings;
use super::*;
use crate::image_stats::Scene;

#[test]
fn timings_record_overall_and_by_bucket() {
    let mut t = Timings {
        samples: Default::default(),
        by_res: BTreeMap::new(),
        per_image: Vec::new(),
        eval_preds: Vec::new(),
        total_iters: 3,
        loop_time: Duration::ZERO,
        pipelined: false,
        routed: 0,
    };
    let sample = |stages: [f64; 4]| Sample {
        stages,
        predictions: Vec::new(),
        eval: Vec::new(),
        scene: Scene::Day,
        routed: false,
    };
    assert_eq!(t.record("sd", &sample([1.0, 2.0, 10.0, 0.5])), 13.5);
    assert_eq!(t.record("sd", &sample([1.0, 4.0, 20.0, 0.5])), 25.5);
    assert_eq!(t.record("fhd", &sample([3.0, 3.0, 30.0, 1.0])), 37.0);
    t.by_res.entry("sd").or_default().1 += 1;
    t.by_res.entry("fhd").or_default().1 += 1;
    let s = t.stage_stats();
    assert_eq!(s.infer, Stats::from_samples(&[10.0, 20.0, 30.0]));
    assert_eq!(s.total, Stats::from_samples(&[13.5, 25.5, 37.0]));
    let b = t.by_resolution();
    // Bucket order, empty buckets omitted.
    assert_eq!(
        b.iter().map(|b| b.bucket.as_str()).collect::<Vec<_>>(),
        ["sd", "fhd"]
    );
    assert_eq!(b[0].images, 1);
    assert_eq!(b[0].pre_p50, 3.0); // decode + preprocess, nearest rank of [3, 5]
    assert_eq!(b[0].infer_p50, 10.0);
    assert_eq!(b[0].total_p95, 25.5);
    assert_eq!(b[1].post_p50, 1.0);
}

#[test]
fn cancelled_is_detected_through_context() {
    let e = anyhow::Error::from(Cancelled).context("loading x");
    assert!(is_cancelled(&e));
    assert!(!is_cancelled(&anyhow::anyhow!("other")));
}
