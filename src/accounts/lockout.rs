//! Per-account lockout (pure; the caller passes `now` in unix seconds).
//!
//! Waits only, never disabling: an account is never shut by failures, so a guesser on the
//! network cannot lock its owner out (an owner's own browser also skips the wait with its device
//! cookie, `accounts::devices`). Here:
//! - fewer than [`DELAY_AFTER`] (10) failures in a row: every attempt is allowed;
//! - from 10 on: an attempt is refused without hashing until `last_failure + delay`, the delay
//!   1 s at 10 failures and doubling with each further one, capped at [`MAX_DELAY_SECS`]
//!   (15 min, reached at 20 failures in a row: 1, 2, 4, ... 512 s, then 900 s). While the count
//!   stays at 20 or more an account takes at most one guess per 15 minutes, 96 a day, however
//!   many addresses send them (in-flight attempts count as failures,
//!   `accounts::process::Attempts`). The owner's successful sign-in resets the count, which
//!   gives a guesser about 20 quicker guesses again (10 free, then the doubling waits), so the
//!   bound in practice is 96 a day plus about 20 per success of the owner; against passwords of
//!   15 or more characters checked against a blocklist (`accounts::password`) that is no way in.
//!
//!   This departs from NIST SP 800-63B-4 on purpose: it says a verifier SHALL limit consecutive
//!   failed attempts to no more than 100 by disabling the authenticator, and treats waits as an
//!   additional technique. Disabling lets anyone who can reach the sign-in page lock the owner
//!   out (until `user unlock` on the server), and the service answers only the local network,
//!   with long, blocklist-checked passwords: there a guesser's 96 a day cannot find a password,
//!   while a lockout they could cause at will is a real outage. So the count never disables,
//!   it only waits;
//! - a `last_failure` more than the delay ahead of `now` (stamped while the clock ran ahead) is
//!   not waited for, so a corrected clock never refuses an account until the wall clock catches
//!   up;
//! - a success resets the count; so do `user unlock` and `user reset-password`.
//!
//! Earlier versions disabled an account at 100 failures in a row (`"disabled": true` in
//! `users.json`). That key is no longer read or written: such an account waits like any other
//! with its count (at most [`MAX_DELAY_SECS`] after its last failure), and the next write of the
//! file drops the key. The count stops at [`MAX_STORED_FAILURES`] (99; the file is written with
//! at most that too), so going back to an earlier version never finds an account disabled by
//! this one (the delay is the same from 20 on).
//!
//! [`UnknownNames`] applies the same rules, in memory, to names that have no account, so the
//! answers (and their delays) never tell which names exist. It holds at most
//! [`UNKNOWN_NAMES_CAP`] names and forgets the one with the oldest failure first.

use std::collections::HashMap;

/// Failures in a row after which attempts wait.
pub const DELAY_AFTER: u32 = 10;
/// The delay at [`DELAY_AFTER`] failures.
pub const FIRST_DELAY_SECS: u64 = 1;
/// The longest delay.
pub const MAX_DELAY_SECS: u64 = 15 * 60;
/// The highest count kept and written: one below the 100 at which earlier versions disable an
/// account (see the module docs).
pub const MAX_STORED_FAILURES: u32 = 99;
/// Names [`UnknownNames`] remembers at most.
pub const UNKNOWN_NAMES_CAP: usize = 1024;

/// An account's failure state (the fields of `users.json` it reads and writes).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct State {
    /// Consecutive failures.
    pub failures: u32,
    /// When the last one happened (unix seconds).
    pub last_failure: Option<u64>,
}

/// What to do with an attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// Check the password.
    Allow,
    /// Refuse without checking; this many seconds are left (at least 1).
    Wait(u64),
}

/// The delay after `failures` consecutive failures (0 below [`DELAY_AFTER`]).
pub fn delay(failures: u32) -> u64 {
    if failures < DELAY_AFTER {
        return 0;
    }
    let doublings = failures - DELAY_AFTER;
    if doublings >= 20 {
        return MAX_DELAY_SECS;
    }
    (FIRST_DELAY_SECS << doublings).min(MAX_DELAY_SECS)
}

/// The decision for an attempt at `now` on an account in `state`.
pub fn decide(state: &State, now: u64) -> Decision {
    let wait = delay(state.failures);
    if wait == 0 {
        return Decision::Allow;
    }
    let last = state.last_failure.unwrap_or(0);
    // A failure stamped more than the delay ahead of `now` was stamped while the clock ran
    // ahead (a bad NTP step, a VM resumed with a skewed clock): waiting for it would refuse the
    // account until the wall clock catches up, months maybe, and a refusal stamps nothing new.
    // Allow the attempt instead; its failure, if any, is stamped with the corrected clock, so
    // the count and the delays carry on from there (QA-085). A smaller step back still waits
    // for the stamp, at most twice the delay.
    if last > now.saturating_add(wait) {
        return Decision::Allow;
    }
    let until = last.saturating_add(wait);
    if now < until {
        Decision::Wait(until - now)
    } else {
        Decision::Allow
    }
}

/// `state` after a failure at `now`.
pub fn on_failure(state: &State, now: u64) -> State {
    State {
        failures: state.failures.saturating_add(1).min(MAX_STORED_FAILURES),
        last_failure: Some(now),
    }
}

/// `state` after a success: nothing counted. Tests only: the store resets a success itself
/// (`Store::record_success`).
#[cfg(test)]
pub fn on_success(_state: &State) -> State {
    State::default()
}

/// The failure state of names that have no account (see the module docs).
#[derive(Debug, Default)]
pub struct UnknownNames {
    names: HashMap<String, (State, u64)>,
    /// Bumped by each failure: the order to forget in.
    seq: u64,
}

impl UnknownNames {
    /// An empty map.
    pub fn new() -> Self {
        Self::default()
    }

    /// How many names it holds.
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// Whether it holds no name.
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// The decision for `name` (lowercased by the caller) at `now`. Tests only: the sign-in
    /// path reads [`Self::state`] and decides with its in-flight attempts counted
    /// (`accounts::process::Attempts`).
    #[cfg(test)]
    pub fn decide(&self, name: &str, now: u64) -> Decision {
        self.names
            .get(name)
            .map_or(Decision::Allow, |(s, _)| decide(s, now))
    }

    /// The failure state of `name` (no failures when it is not held).
    pub fn state(&self, name: &str) -> State {
        self.names.get(name).map(|(s, _)| *s).unwrap_or_default()
    }

    /// Count a failure of `name` at `now`, forgetting the oldest name when full.
    pub fn record_failure(&mut self, name: &str, now: u64) {
        self.seq = self.seq.wrapping_add(1);
        let seq = self.seq;
        if let Some((state, at)) = self.names.get_mut(name) {
            *state = on_failure(state, now);
            *at = seq;
            return;
        }
        if self.names.len() >= UNKNOWN_NAMES_CAP {
            let oldest = self
                .names
                .iter()
                .min_by_key(|(_, (_, at))| *at)
                .map(|(n, _)| n.clone());
            if let Some(n) = oldest {
                self.names.remove(&n);
            }
        }
        self.names
            .insert(name.to_string(), (on_failure(&State::default(), now), seq));
    }
}

#[cfg(test)]
mod tests {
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
}
