//! Tests of the sweeper's timing ([`super`]): when the storage sweep is due, and the low-space
//! warning with its throttle.

use super::*;

#[test]
fn the_storage_sweep_runs_first_then_once_a_day() {
    let now = Instant::now();
    assert!(storage_due(None, now));
    assert!(!storage_due(Some(now), now + SWEEP_INTERVAL));
    assert!(storage_due(
        Some(now),
        now + crate::storage::sweep::INTERVAL
    ));
}

#[test]
fn low_space_message_and_throttle() {
    let root = Path::new("/data");
    assert!(low_space_message(root, 10 * BYTES_PER_MB, 1024).is_some());
    assert!(low_space_message(root, 2048 * BYTES_PER_MB, 1024).is_none());
    assert!(low_space_message(root, 0, 0).is_none());
    let now = Instant::now();
    assert!(may_warn(None, now));
    assert!(!may_warn(Some(now), now));
    if let Some(later) = now.checked_add(FREE_SPACE_WARN_INTERVAL) {
        assert!(may_warn(Some(now), later));
    }
}
