//! Tests of the comparing tables ([`super`]): the p95 cell of a burst.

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
