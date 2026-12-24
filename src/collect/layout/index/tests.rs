//! Test of a day's index ([`super`]): the waits for an index lock that stays held.

use super::super::tests::{day_of, hold_index_lock, index_line, tmp};
use super::*;

/// D8: with the index lock held by a stopped process only the first frame waits for long.
#[test]
fn only_the_first_append_waits_long_for_a_lock_that_stays_held() {
    let dir = tmp("index-lock-held");
    let day = dir.join("ir/cam/2026-10-22");
    day_of(&day, &[]);
    let lock = dir.join(INDEX_LOCK_FILE);
    let marked = || INDEX_LONG_HELD.lock_recover().contains(&lock);
    let held = hold_index_lock(&dir);
    // A rewrite gives up, and says nothing to the appends.
    wait_for_index(Duration::from_millis(30));
    assert!(rewrite_index(&day).is_err());
    assert!(!marked());
    append_index(&day, &index_line("a", "ir", &[])).unwrap();
    assert!(marked());
    wait_for_index(INDEX_LOCK_WAIT);
    let started = std::time::Instant::now();
    append_index(&day, &index_line("b", "ir", &[])).unwrap();
    let short = started.elapsed();
    assert!(
        short >= INDEX_HELD_WAIT,
        "{short:?}: it still tries the lock"
    );
    assert!(short < INDEX_LOCK_WAIT / 2, "{short:?}");
    // A rewrite knows of it too: a clean-up must not hold up the collector for the long wait.
    let started = std::time::Instant::now();
    assert!(rewrite_index(&day).is_err());
    let short = started.elapsed();
    assert!(
        short >= INDEX_HELD_WAIT && short < INDEX_LOCK_WAIT / 2,
        "{short:?}"
    );
    // The holder gone, the lock is taken again and the next long wait is a full one.
    fs4::FileExt::unlock(&held).unwrap();
    append_index(&day, &index_line("c", "ir", &[])).unwrap();
    assert!(!marked());
    assert_eq!(read_index(&day.join(INDEX_FILE)).len(), 3);
    let _ = std::fs::remove_dir_all(&dir);
}
