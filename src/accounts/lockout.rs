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
mod tests;
