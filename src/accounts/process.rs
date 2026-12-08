//! [`Auth`]: the sign-in state of one process, made once at start (`runner`) and shared by every
//! generation's `AppState`, so a restart from the Config page signs nobody out and forgives no
//! failure. It holds the accounts as last read ([`Cached`]), the sessions, the device cookies and
//! the failures of names that have no account, the sign-in attempts still being checked
//! ([`Attempts`]) and the data root all of it lives in (fixed at start: a restart that changes
//! `download_dir` does not move the accounts; a process restart does).
//!
//! [`Auth::spawn_flusher`] writes what waits (moved `last_active`, expired entries, sessions and
//! devices of accounts that are gone or replaced) every [`FLUSH_EVERY_SECS`] and once more,
//! forced, when it is stopped at shutdown. [`Auth::load`] already leaves out, in memory, the
//! sessions and devices `users.json` no longer allows (an account removed by the CLI while the
//! service was stopped), and the first flush writes that.

use super::devices::{DEVICE_FAILURE_BUDGET, Devices};
use super::lockout::UnknownNames;
use super::lockout::{self, Decision};
use super::opaque::{self, Digest};
use super::sessions::{FLUSH_EVERY_SECS, Sessions};
use super::{Cached, Snapshot};
use crate::sync::LockExt;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// The sign-in state of the process (see the module docs).
pub struct Auth {
    /// `users.json` as last read.
    pub users: Cached,
    /// Web UI sessions.
    pub sessions: Arc<Sessions>,
    /// Device cookies.
    pub devices: Arc<Devices>,
    /// Failures of names with no account.
    pub unknown: Mutex<UnknownNames>,
    /// Sign-in attempts decided and not yet recorded, per name.
    pub attempts: Attempts,
    /// The data root everything above was loaded from and is written to.
    data_root: PathBuf,
}

impl std::fmt::Debug for Auth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Unknown names are what someone typed: left out.
        f.debug_struct("Auth")
            .field("users", &self.users)
            .field("sessions", &self.sessions)
            .field("devices", &self.devices)
            .finish_non_exhaustive()
    }
}

impl Auth {
    /// The state saved under `data_root` at `now`, the sessions and devices of accounts that
    /// are gone or replaced left out when `users.json` reads (reads only; the next flush writes
    /// the removal).
    pub fn load(data_root: &Path, now: u64) -> Self {
        let me = Self {
            users: Cached::new(data_root),
            sessions: Arc::new(Sessions::load(data_root, now)),
            devices: Arc::new(Devices::load(data_root, now)),
            unknown: Mutex::new(UnknownNames::new()),
            attempts: Attempts::default(),
            data_root: data_root.to_path_buf(),
        };
        me.prune_users(now);
        me
    }

    /// Drop the sessions and devices the accounts no longer allow (gone, another generation; a
    /// device whose account is gone or replaced), when the accounts read.
    fn prune_users(&self, now: u64) {
        if let Snapshot::Users(users) = &*self.users.get() {
            self.sessions.prune_users(users, now);
            self.devices.prune_users(users, now);
        }
    }

    /// The data root of the accounts, sessions, devices, setup code and API token this process
    /// uses: the one at start (see the module docs).
    pub fn data_root(&self) -> &Path {
        &self.data_root
    }

    /// Drop the sessions and devices the accounts no longer allow (when they read; an account
    /// the CLI removed never touches either file), then flush sessions and devices (see
    /// [`Sessions::flush`]).
    pub fn flush(&self, now: u64, force: bool) {
        self.prune_users(now);
        self.sessions.flush(now, force);
        self.devices.flush(now, force);
    }

    /// A thread that calls [`Self::flush`] every [`FLUSH_EVERY_SECS`] until `stop`, then once
    /// more, forced.
    pub fn spawn_flusher(
        self: &Arc<Self>,
        stop: CancellationToken,
    ) -> std::io::Result<std::thread::JoinHandle<()>> {
        self.spawn_flusher_every(stop, Duration::from_secs(FLUSH_EVERY_SECS))
    }

    fn spawn_flusher_every(
        self: &Arc<Self>,
        stop: CancellationToken,
        every: Duration,
    ) -> std::io::Result<std::thread::JoinHandle<()>> {
        let me = Arc::clone(self);
        std::thread::Builder::new()
            .name("auth-flush".into())
            .spawn(move || {
                every_until(every, &stop, || me.flush(super::now(), false));
                me.flush(super::now(), true);
            })
    }
}

/// Sign-in attempts in flight per name (the account's normalized name, or the key of a name
/// with no account) and per trusted device (the SHA-256 of its cookie, never the cookie):
/// decided as allowed, being checked, and not yet recorded. The lockout decision counts them as
/// failures already, so a burst of concurrent guesses (from many addresses) is judged as if they
/// came one at a time: below [`lockout::DELAY_AFTER`] they may run side by side; from there on,
/// while one is in flight, the next waits as if it had failed just now, so at most one guess runs
/// per delay window. A trusted device skips the account's wait only while its recorded failures
/// plus its attempts in flight stay below [`DEVICE_FAILURE_BUDGET`]: one stolen device cookie
/// buys at most that many guesses past the wait, however many are sent at once.
#[derive(Debug, Clone, Default)]
pub struct Attempts {
    map: Arc<Mutex<InFlight>>,
}

/// The counts of [`Attempts`]; an entry exists only while an attempt is in flight.
#[derive(Debug, Default)]
struct InFlight {
    names: HashMap<String, u32>,
    devices: HashMap<Digest, u32>,
}

/// One less in flight under `key` (the entry goes at 0).
fn release<K: std::hash::Hash + Eq>(map: &mut HashMap<K, u32>, key: &K) {
    if let Some(n) = map.get_mut(key) {
        *n = n.saturating_sub(1);
        if *n == 0 {
            map.remove(key);
        }
    }
}

/// One attempt's place in [`Attempts`]; dropping it (once the result is recorded) frees it.
#[derive(Debug)]
#[must_use]
pub struct AttemptSlot {
    map: Arc<Mutex<InFlight>>,
    key: String,
    device: Option<Digest>,
}

impl Drop for AttemptSlot {
    fn drop(&mut self) {
        let mut map = self.map.lock_recover();
        release(&mut map.names, &self.key);
        if let Some(d) = &self.device {
            release(&mut map.devices, d);
        }
    }
}

impl Attempts {
    /// Decide an attempt on `key` at `now`, from the browser with the device cookie `device`
    /// (its value as sent), and when it may run, take its slot; else the seconds it must wait.
    /// `base` runs under the same lock (so a result recorded meanwhile is either in what it reads
    /// or still counted in flight) and returns the recorded state and, when `device` is a trusted
    /// device of the account, that device's recorded failures (see the type's docs for what they
    /// allow).
    pub fn reserve(
        &self,
        key: &str,
        device: Option<&[u8]>,
        now: u64,
        base: impl FnOnce() -> (lockout::State, Option<u32>),
    ) -> Result<AttemptSlot, u64> {
        let mut map = self.map.lock_recover();
        let (state, trusted) = base();
        let in_flight = map.names.get(key).copied().unwrap_or(0);
        let device = trusted.and_then(|recorded| {
            let digest = device.and_then(opaque::digest_of)?;
            let pending = map.devices.get(&digest).copied().unwrap_or(0);
            Some((
                digest,
                recorded.saturating_add(pending) < DEVICE_FAILURE_BUDGET,
            ))
        });
        match lockout::decide(&effective(&state, in_flight, now), now) {
            Decision::Allow => {}
            Decision::Wait(_) if device.is_some_and(|(_, skips)| skips) => {}
            Decision::Wait(secs) => return Err(secs),
        }
        *map.names.entry(key.to_string()).or_insert(0) += 1;
        let device = device.map(|(digest, _)| digest);
        if let Some(d) = device {
            *map.devices.entry(d).or_insert(0) += 1;
        }
        Ok(AttemptSlot {
            map: Arc::clone(&self.map),
            key: key.to_string(),
            device,
        })
    }

    /// Attempts in flight on `key` (tests; the decision counts them in [`Self::reserve`]).
    #[cfg(test)]
    pub fn in_flight(&self, key: &str) -> u32 {
        self.map.lock_recover().names.get(key).copied().unwrap_or(0)
    }

    /// Attempts in flight on every name.
    pub fn total(&self) -> u32 {
        self.map.lock_recover().names.values().sum()
    }
}

/// `state` with `in_flight` attempts counted as failures made at `now`.
fn effective(state: &lockout::State, in_flight: u32, now: u64) -> lockout::State {
    if in_flight == 0 {
        return *state;
    }
    lockout::State {
        failures: state.failures.saturating_add(in_flight),
        last_failure: Some(now),
    }
}

/// Call `tick` every `every` until `stop` is cancelled. The thread parks for the whole interval
/// ([`crate::sync::nap`]): no wake-up in between, and a cancel ends the wait at once (the forced
/// flush at shutdown is prompt).
fn every_until(every: Duration, stop: &CancellationToken, mut tick: impl FnMut()) {
    while crate::sync::nap(every, stop) {
        tick();
    }
}

#[cfg(test)]
mod tests {
    use super::super::sessions::Activity;
    use super::*;

    fn state(failures: u32, last_failure: Option<u64>) -> lockout::State {
        lockout::State {
            failures,
            last_failure,
        }
    }

    /// In-flight attempts count as failures made now: side by side below the delay, one at a
    /// time from there, and a trusted device skips only the wait.
    #[test]
    fn attempts_in_flight_count_as_failures() {
        let a = Attempts::default();
        let now = 1_000_000;
        let cookie = crate::secret::random_hex(32);
        let dev_cookie = Some(cookie.as_bytes());
        // Nine recorded: one more may run, then the tenth in flight makes the next wait.
        let first = a
            .reserve("alice", None, now, || (state(9, Some(now - 5000)), None))
            .unwrap();
        assert_eq!(a.in_flight("alice"), 1);
        assert_eq!(
            a.reserve("alice", None, now, || (state(9, Some(now - 5000)), None))
                .unwrap_err(),
            lockout::delay(10)
        );
        // A cookie that is no trusted device of the account skips nothing.
        assert!(
            a.reserve("alice", dev_cookie, now, || (
                state(9, Some(now - 5000)),
                None
            ))
            .is_err()
        );
        // Below the delay several run at once.
        let few: Vec<_> = (0..5)
            .map(|_| {
                a.reserve("bob", None, now, || (state(0, None), None))
                    .unwrap()
            })
            .collect();
        assert_eq!(a.in_flight("bob"), 5);
        drop(few);
        assert_eq!(a.in_flight("bob"), 0);
        // A trusted device skips the wait, and still takes a slot.
        let dev = a
            .reserve("alice", dev_cookie, now, || {
                (state(9, Some(now - 5000)), Some(0))
            })
            .unwrap();
        assert_eq!(a.in_flight("alice"), 2);
        drop((first, dev));
        // Freed and recorded: the normal rule decides again.
        assert!(
            a.reserve("alice", None, now, || (state(10, Some(now - 5000)), None))
                .is_ok()
        );
        // Waits only: 99 recorded and one in flight, the next waits the longest delay, never
        // more; a trusted device with budget left still skips it.
        let last = a.reserve("carol", None, now, || (state(99, Some(now - 10_000)), None));
        let last = last.unwrap_or_else(|d| panic!("{d:?}"));
        assert_eq!(
            a.reserve("carol", None, now, || (state(99, Some(now - 10_000)), None))
                .unwrap_err(),
            lockout::MAX_DELAY_SECS
        );
        let trusted = a
            .reserve("carol", dev_cookie, now, || {
                (state(99, Some(now - 10_000)), Some(0))
            })
            .unwrap();
        drop((last, trusted));
        assert_eq!(a.total(), 0, "every slot was given back");
        assert!(a.map.lock_recover().devices.is_empty());
    }

    /// A stolen device cookie sent many times at once: its recorded failures plus its attempts
    /// in flight reach [`DEVICE_FAILURE_BUDGET`], and from there it waits like every browser,
    /// so at most that many guesses ever skip the account's wait. Another trusted device keeps
    /// its own budget.
    #[test]
    fn a_trusted_device_skips_the_wait_only_within_its_own_budget_in_flight_included() {
        let a = Attempts::default();
        let now = 1_000_000;
        let waiting = state(40, Some(now - 1));
        let stolen = crate::secret::random_hex(32);
        for recorded in [0, 3, DEVICE_FAILURE_BUDGET - 1] {
            let mut held = Vec::new();
            for _ in 0..50 {
                match a.reserve("dave", Some(stolen.as_bytes()), now, || {
                    (waiting, Some(recorded))
                }) {
                    Ok(slot) => held.push(slot),
                    Err(wait) => assert!(wait > 0),
                }
            }
            assert_eq!(
                held.len() as u32,
                DEVICE_FAILURE_BUDGET - recorded,
                "{recorded} recorded"
            );
            // The owner's own device is another budget.
            let own = crate::secret::random_hex(32);
            let mine = a
                .reserve("dave", Some(own.as_bytes()), now, || (waiting, Some(0)))
                .unwrap();
            drop((held, mine));
        }
        assert_eq!(a.total(), 0);
        assert!(a.map.lock_recover().devices.is_empty());
    }

    #[test]
    fn the_flusher_writes_what_waits_and_flushes_at_stop() {
        let d = std::env::temp_dir().join(format!("bo_authproc_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&d).unwrap();
        let now = super::super::now();
        let auth = Arc::new(Auth::load(&d, now));
        let id = auth.sessions.create("alice", 1, now);
        let users = super::super::Users {
            format: super::super::FORMAT,
            users: vec![],
        };
        // No accounts file: the flusher leaves the session to `check`, which ends it.
        let stop = CancellationToken::new();
        let h = auth
            .spawn_flusher_every(stop.clone(), Duration::from_millis(20))
            .unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(auth.sessions.len(), 1);
        assert!(
            auth.sessions
                .check(id.reveal().as_bytes(), &users, now, Activity::User)
                .is_none()
        );
        stop.cancel();
        h.join().unwrap();
        // The forced flush at stop wrote the removal.
        assert!(Sessions::load(&d, now).is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The flusher's wait ticks once per interval (no short steps in between) and a cancel ends
    /// even a long interval at once.
    #[test]
    fn the_flush_loop_ticks_per_interval_and_stops_at_once() {
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::time::Instant;
        let n = Arc::new(AtomicU32::new(0));
        let stop = CancellationToken::new();
        let (c, s) = (n.clone(), stop.clone());
        let start = Instant::now();
        let h = std::thread::spawn(move || {
            every_until(Duration::from_millis(50), &s, || {
                c.fetch_add(1, Ordering::SeqCst);
            })
        });
        std::thread::sleep(Duration::from_millis(525));
        // About 10 by now. A loaded machine (a CI runner) may run the thread late: wait for 3
        // (it keeps ticking, a loop that stopped after one never gets there), then cancel. The
        // upper bound is the time that really passed, so waiting longer only raises it: never
        // more than once per 50 ms (no short steps between ticks; +1 for a nap that ended as the
        // cancel came).
        let wait = Instant::now() + Duration::from_secs(10);
        while n.load(Ordering::SeqCst) < 3 {
            assert!(
                Instant::now() < wait,
                "{} ticks in 10 s at 50 ms",
                n.load(Ordering::SeqCst)
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        stop.cancel();
        let elapsed = start.elapsed();
        h.join().unwrap();
        let ticks = n.load(Ordering::SeqCst);
        let most = u32::try_from(elapsed.as_millis() / 50)
            .unwrap_or(u32::MAX)
            .saturating_add(1);
        assert!(
            (3..=most).contains(&ticks),
            "{ticks} ticks in {elapsed:?} at 50 ms (at most {most})"
        );

        let stop = CancellationToken::new();
        let s = stop.clone();
        let h = std::thread::spawn(move || every_until(Duration::from_secs(600), &s, || {}));
        std::thread::sleep(Duration::from_millis(30));
        let t = Instant::now();
        stop.cancel();
        let until = t + Duration::from_secs(1);
        while !h.is_finished() {
            assert!(
                Instant::now() < until,
                "the flusher did not stop within 1 s"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        h.join().unwrap();
    }
}
