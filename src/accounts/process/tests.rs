//! Tests of the sign-in state of one process ([`super`]): attempts in flight, trusted devices and
//! the flusher.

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
