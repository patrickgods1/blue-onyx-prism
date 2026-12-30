//! Tests of what the worker's run loop keeps for itself ([`super`]): the text of a contained panic.
//! The parts have theirs beside them; the loop as a whole is tested in `worker/run_tests.rs`.

use super::*;

#[test]
fn panic_text_reads_str_and_string_payloads() {
    let s = std::panic::catch_unwind(|| panic!("plain")).unwrap_err();
    assert_eq!(panic_text(s.as_ref()), "plain");
    let n = 3;
    let f = std::panic::catch_unwind(move || panic!("formatted {n}")).unwrap_err();
    assert_eq!(panic_text(f.as_ref()), "formatted 3");
    let other = std::panic::catch_unwind(|| std::panic::panic_any(7u8)).unwrap_err();
    assert_eq!(panic_text(other.as_ref()), "non-string panic payload");
}
