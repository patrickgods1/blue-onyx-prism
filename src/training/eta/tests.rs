//! Tests of the time left of a step ([`super`]): slow starts, stalls, new steps and pauses.

use super::*;

fn at(t0: Instant, s: u64) -> Instant {
    t0 + Duration::from_secs(s)
}

#[test]
fn a_step_is_measured_from_its_first_gain_so_a_slow_start_does_not_count() {
    let t0 = Instant::now();
    let mut c = JobClock::new(t0);
    c.report(t0, 1, 0);
    // A model takes 100 s to load, then 1% every 2 s.
    c.report(at(t0, 100), 1, 1);
    assert_eq!(c.timing(at(t0, 100)).step_left_s, None);
    c.report(at(t0, 120), 1, 11);
    let left = c.timing(at(t0, 120)).step_left_s.unwrap();
    assert!((left - 178.0).abs() < 1e-6, "{left}");
}

#[test]
fn no_estimate_until_enough_has_been_measured_nor_at_the_end() {
    let t0 = Instant::now();
    let mut c = JobClock::new(t0);
    c.report(t0, 1, 0);
    c.report(at(t0, 1), 1, 10);
    c.report(at(t0, 2), 1, 11);
    assert_eq!(c.timing(at(t0, 2)).step_left_s, None, "one percent gained");
    c.report(at(t0, 3), 1, 50);
    assert_eq!(
        c.timing(at(t0, 3)).step_left_s,
        None,
        "two seconds measured"
    );
    c.report(at(t0, 20), 1, 100);
    assert_eq!(c.timing(at(t0, 20)).step_left_s, None);
}

#[test]
fn a_new_step_or_a_fall_measures_again() {
    let t0 = Instant::now();
    let mut c = JobClock::new(t0);
    c.report(t0, 1, 0);
    c.report(at(t0, 10), 1, 10);
    c.report(at(t0, 20), 1, 20);
    assert!(c.timing(at(t0, 20)).step_left_s.is_some());
    c.report(at(t0, 21), 2, 40);
    assert_eq!(c.timing(at(t0, 40)).step_left_s, None);
    c.report(at(t0, 50), 2, 50);
    c.report(at(t0, 60), 2, 60);
    assert!(c.timing(at(t0, 60)).step_left_s.is_some());
    c.report(at(t0, 61), 2, 10);
    assert_eq!(c.timing(at(t0, 61)).step_left_s, None);
}

#[test]
fn a_stall_lengthens_the_estimate() {
    let t0 = Instant::now();
    let mut c = JobClock::new(t0);
    c.report(t0, 1, 0);
    c.report(at(t0, 10), 1, 10);
    c.report(at(t0, 20), 1, 20);
    let soon = c.timing(at(t0, 20)).step_left_s.unwrap();
    let later = c.timing(at(t0, 120)).step_left_s.unwrap();
    assert!(later > soon, "{later} > {soon}");
}

#[test]
fn only_the_current_steps_pauses_are_reported() {
    let t0 = Instant::now();
    let mut c = JobClock::new(t0);
    c.report(t0, 1, 0);
    c.pause(at(t0, 10));
    c.resume(at(t0, 3610));
    c.report(at(t0, 3620), 2, 0);
    let t = c.timing(at(t0, 3700));
    assert_eq!(t.paused_s, 0.0);
    assert_eq!(t.elapsed_s, 100.0);
    c.pause(at(t0, 3700));
    assert_eq!(c.timing(at(t0, 3730)).paused_s, 30.0);
}

#[test]
fn paused_time_counts_as_nothing() {
    let t0 = Instant::now();
    let mut c = JobClock::new(t0);
    c.report(t0, 1, 0);
    c.report(at(t0, 10), 1, 10);
    c.report(at(t0, 20), 1, 20);
    let before = c.timing(at(t0, 20));
    c.pause(at(t0, 20));
    c.pause(at(t0, 500));
    let during = c.timing(at(t0, 1000));
    assert_eq!(during.step_left_s, before.step_left_s);
    assert_eq!(during.elapsed_s, 20.0);
    assert_eq!(during.paused_s, 980.0);
    c.resume(at(t0, 1000));
    c.resume(at(t0, 1100));
    let after = c.timing(at(t0, 1000));
    assert_eq!(after.step_left_s, before.step_left_s);
    assert_eq!(after.paused_s, 980.0);
}
