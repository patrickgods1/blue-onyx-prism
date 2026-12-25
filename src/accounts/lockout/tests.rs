//! Tests of the lockout ([`super`]): the delays and their cap, clocks that jump, and unknown names.

use super::*;

/// Earlier versions disable an account at 100 failures in a row: the count stops at 99, so
/// going back to one never finds an account disabled by this one.
#[test]
fn the_count_stops_below_what_earlier_versions_disable_at() {
    let s = State {
        failures: 98,
        last_failure: Some(5),
    };
    let s = on_failure(&s, 6);
    assert_eq!(s.failures, MAX_STORED_FAILURES);
    let s = on_failure(&s, 7);
    assert_eq!(s.failures, MAX_STORED_FAILURES);
    const { assert!(MAX_STORED_FAILURES < 100) };
    assert_eq!(s.last_failure, Some(7), "still stamped");
    assert_eq!(delay(s.failures), MAX_DELAY_SECS);
}

fn after(n: u32, at: u64) -> State {
    (0..n).fold(State::default(), |s, _| on_failure(&s, at))
}

#[test]
fn delays_double_from_ten_and_cap_at_fifteen_minutes() {
    let table: [(u32, u64); 14] = [
        (0, 0),
        (1, 0),
        (9, 0),
        (10, 1),
        (11, 2),
        (12, 4),
        (13, 8),
        (15, 32),
        (19, 512),
        (20, 900),
        (21, 900),
        (50, 900),
        (99, 900),
        (u32::MAX, 900),
    ];
    for (failures, want) in table {
        assert_eq!(delay(failures), want, "{failures}");
    }
    // The cap lands at 20 in a row; while the count stays there, 96 guesses a day.
    assert!(delay(19) < MAX_DELAY_SECS && delay(20) == MAX_DELAY_SECS);
    assert_eq!(86_400 / MAX_DELAY_SECS, 96);
}

#[test]
fn decisions_follow_the_time() {
    let t = 1_000_000;
    assert_eq!(decide(&State::default(), t), Decision::Allow);
    assert_eq!(decide(&after(9, t), t), Decision::Allow);
    let ten = after(10, t);
    assert_eq!(ten.failures, 10);
    assert_eq!(decide(&ten, t), Decision::Wait(1));
    assert_eq!(decide(&ten, t + 1), Decision::Allow);
    let twelve = after(12, t);
    assert_eq!(decide(&twelve, t), Decision::Wait(4));
    assert_eq!(decide(&twelve, t + 3), Decision::Wait(1));
    assert_eq!(decide(&twelve, t + 4), Decision::Allow);
    let many = after(60, t);
    assert_eq!(decide(&many, t), Decision::Wait(900));
    assert_eq!(decide(&many, t + 899), Decision::Wait(1));
    assert_eq!(decide(&many, t + 900), Decision::Allow);
    // A clock that went back a little still waits for the stamp (at most twice the delay).
    assert_eq!(decide(&many, t - 5), Decision::Wait(905));
    assert_eq!(decide(&many, t - 900), Decision::Wait(1800));
}

// QA-085
#[test]
fn a_failure_stamped_by_a_clock_that_ran_ahead_does_not_lock_until_it_catches_up() {
    let now = 1_700_000_000;
    let ahead = after(15, now + 365 * 86_400);
    assert_eq!(decide(&ahead, now), Decision::Allow);
    // The next failure is stamped with the corrected clock and waits as usual.
    let again = on_failure(&ahead, now);
    assert_eq!(again.failures, 16);
    assert_eq!(decide(&again, now), Decision::Wait(delay(16)));
    // Just past the delay ahead: allowed; within it: still waits for the stamp.
    let near = after(40, now + MAX_DELAY_SECS + 1);
    assert_eq!(decide(&near, now), Decision::Allow);
    let near = after(40, now + MAX_DELAY_SECS);
    assert_eq!(decide(&near, now), Decision::Wait(2 * MAX_DELAY_SECS));
}

// QA-232 (lockout half): the stamps a file can hold at the edges. No stamp (a hand-edited
// file) is the epoch, long past; the largest stamp is a clock far ahead (allowed, QA-085);
// a `now` at the end of time never overflows.
#[test]
fn edge_stamps_decide_without_overflow() {
    let now = 1_700_000_000;
    let unstamped = State {
        failures: 15,
        last_failure: None,
    };
    assert_eq!(decide(&unstamped, now), Decision::Allow);
    assert_eq!(decide(&unstamped, 0), Decision::Wait(delay(15)));
    let at_max = after(15, u64::MAX);
    assert_eq!(decide(&at_max, now), Decision::Allow);
    assert_eq!(decide(&at_max, 0), Decision::Allow);
    // A wait that ends exactly at the end of time still counts down; one that would end
    // past it saturates there (no panic, no wrap to a tiny `until`).
    assert_eq!(
        decide(&after(15, u64::MAX - delay(15)), u64::MAX - delay(15)),
        Decision::Wait(delay(15))
    );
    assert_eq!(decide(&after(15, u64::MAX - 1), u64::MAX), Decision::Allow);
    assert_eq!(decide(&after(15, now), now), Decision::Wait(delay(15)));
}

/// No count disables: a hundred, a thousand or `u32::MAX` failures in a row wait at most
/// [`MAX_DELAY_SECS`] after the last one, then the next attempt is checked.
#[test]
fn no_count_of_failures_disables_an_account() {
    let t = 5_000;
    // Counts past MAX_STORED_FAILURES only come from earlier versions' files.
    for n in [99, 100, 101, 1_000, u32::MAX] {
        let s = State {
            failures: n,
            last_failure: Some(t),
        };
        assert_eq!(decide(&s, t), Decision::Wait(MAX_DELAY_SECS), "{n}");
        assert_eq!(decide(&s, t + MAX_DELAY_SECS), Decision::Allow, "{n}");
        assert_eq!(decide(&s, t + 10 * 365 * 86_400), Decision::Allow, "{n}");
    }
    let most = State {
        failures: u32::MAX,
        last_failure: Some(t),
    };
    assert_eq!(on_failure(&most, t).failures, MAX_STORED_FAILURES);
    assert_eq!(decide(&most, t + MAX_DELAY_SECS), Decision::Allow);
}

#[test]
fn a_success_resets_the_count() {
    let t = 77;
    let s = after(15, t);
    let s = on_success(&s);
    assert_eq!(s, State::default());
    assert_eq!(decide(&s, t), Decision::Allow);
    assert_eq!(decide(&after(9, t), t), Decision::Allow);
}

#[test]
fn unknown_names_get_the_same_delays_and_stay_bounded() {
    let t = 10_000;
    let mut u = UnknownNames::new();
    assert!(u.is_empty());
    for _ in 0..12 {
        u.record_failure("ghost", t);
    }
    assert_eq!(u.decide("ghost", t), decide(&after(12, t), t));
    assert_eq!(u.decide("ghost", t), Decision::Wait(4));
    assert_eq!(u.decide("other", t), Decision::Allow);
    for _ in 0..88 {
        u.record_failure("ghost", t);
    }
    assert_eq!(u.decide("ghost", t), Decision::Wait(MAX_DELAY_SECS));
    assert_eq!(u.decide("ghost", t + MAX_DELAY_SECS), Decision::Allow);
    // Bounded: the name with the oldest failure goes first.
    for i in 0..UNKNOWN_NAMES_CAP + 50 {
        u.record_failure(&format!("n{i}"), t);
    }
    assert_eq!(u.len(), UNKNOWN_NAMES_CAP);
    assert_eq!(
        u.decide("ghost", t),
        Decision::Allow,
        "the oldest is forgotten"
    );
    assert_eq!(u.decide("n0", t), Decision::Allow);
    let last = format!("n{}", UNKNOWN_NAMES_CAP + 49);
    assert!(u.names.contains_key(&last));
    // A name failing again moves to the back of the line.
    let early = format!("n{}", 60);
    u.record_failure(&early, t);
    u.record_failure("fresh", t);
    assert!(u.names.contains_key(&early));
}
