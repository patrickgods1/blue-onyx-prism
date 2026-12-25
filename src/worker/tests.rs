//! Tests of what the worker's parts share ([`super`]): queue sizes and request ids. The parts have
//! theirs beside them; the run loop as a whole is tested in `run_tests.rs`.

use super::*;

#[test]
fn queue_sizing() {
    let t = Duration::from_secs(15);
    assert_eq!(auto_queue_size(t, 100), 64);
    assert_eq!(auto_queue_size(t, 500), 30);
    assert_eq!(auto_queue_size(t, 0), 64);
    assert_eq!(auto_queue_size(Duration::from_secs(1), 5000), 1);
    assert_eq!(auto_queue_size(Duration::from_millis(1000), 300), 3);
}

#[test]
fn request_ids_are_short_and_distinct() {
    let a = new_request_id();
    let b = new_request_id();
    assert_eq!(a.len(), 8);
    assert!(a.chars().all(|c| c.is_ascii_hexdigit()), "{a}");
    assert_ne!(a, b);
}
