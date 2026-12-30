//! Tests of the retry schedule ([`super::backoff`]).

use super::*;

#[test]
fn backoff_schedule() {
    let s: Vec<u64> = (1..=7).map(|a| backoff(a).as_secs()).collect();
    assert_eq!(s, [30, 60, 120, 240, 300, 300, 300]);
    assert_eq!(backoff(0).as_secs(), 30);
    assert_eq!(backoff(u32::MAX), BACKOFF_MAX);
}
