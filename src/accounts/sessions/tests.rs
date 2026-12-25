//! Tests of the session store ([`super`]): the idle and absolute limits, removed accounts, ids,
//! flushing and the saved file.

use super::super::User;
use super::*;
use std::path::PathBuf;
use std::sync::Arc;

pub(crate) struct Scratch(pub(crate) PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn scratch() -> Scratch {
    let d = std::env::temp_dir().join(format!("bo_sessions_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    Scratch(d)
}

fn user(name: &str, generation: u64) -> User {
    User {
        name: name.to_string(),
        hash: "$argon2id$x".to_string(),
        created: 1,
        password_changed: 1,
        generation,
        failures: 0,
        last_failure: None,
    }
}

fn users(list: &[(&str, u64)]) -> Users {
    Users {
        format: super::super::FORMAT,
        users: list.iter().map(|(n, g)| user(n, *g)).collect(),
    }
}

const T: u64 = 1_700_000_000;

fn file_text(s: &Sessions) -> String {
    std::fs::read_to_string(s.path()).unwrap()
}

fn file_last_active(s: &Sessions) -> Vec<u64> {
    let f: serde_json::Value = serde_json::from_str(&file_text(s)).unwrap();
    f["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["last_active"].as_u64().unwrap())
        .collect()
}

#[test]
fn a_new_session_checks_and_hides_its_id() {
    let d = scratch();
    let s = Sessions::load(&d.0, T);
    assert!(s.is_empty());
    let u = users(&[("alice", 1)]);
    let id = s.create("alice", 1, T);
    assert_eq!(format!("{id:?}"), "SessionId(..)");
    assert!(!format!("{s:?}").contains(id.reveal()));
    let v = s
        .check(id.reveal().as_bytes(), &u, T + 5, Activity::User)
        .unwrap();
    assert_eq!(
        v,
        Valid {
            user: "alice".into(),
            created: T,
            expires_in: ABSOLUTE_SECS - 5,
        }
    );
    assert_eq!(s.len(), 1);
    assert_eq!(SessionId::from_presented(id.reveal().as_bytes()), Some(id));
}

#[test]
fn idle_expiry_passes_at_the_limit_and_ends_one_second_later() {
    let d = scratch();
    let s = Sessions::load(&d.0, T);
    let u = users(&[("alice", 1)]);
    let a = s.create("alice", 1, T);
    let b = s.create("alice", 1, T);
    // Exactly IDLE_SECS idle: still valid (and the check moves last_active).
    assert!(
        s.check(a.reveal().as_bytes(), &u, T + IDLE_SECS, Activity::User)
            .is_some()
    );
    // One second more: gone, and removed.
    assert!(
        s.check(b.reveal().as_bytes(), &u, T + IDLE_SECS + 1, Activity::User)
            .is_none()
    );
    assert!(s.record(&b).is_none());
    assert!(s.record(&a).is_some());
}

#[test]
fn absolute_expiry_ends_even_a_busy_session() {
    let d = scratch();
    let s = Sessions::load(&d.0, T);
    let u = users(&[("alice", 1)]);
    let id = s.create("alice", 1, T);
    let mut t = T;
    while t + 600 <= T + ABSOLUTE_SECS {
        t += 600;
        let v = s
            .check(id.reveal().as_bytes(), &u, t, Activity::User)
            .unwrap();
        assert_eq!(v.expires_in, T + ABSOLUTE_SECS - t);
    }
    assert_eq!(t, T + ABSOLUTE_SECS);
    assert!(
        s.check(id.reveal().as_bytes(), &u, t + 1, Activity::User)
            .is_none()
    );
    assert!(s.is_empty());
}

#[test]
fn polls_do_not_extend_the_idle_limit() {
    let d = scratch();
    let s = Sessions::load(&d.0, T);
    let u = users(&[("alice", 1)]);
    let id = s.create("alice", 1, T);
    for k in 1..=6 {
        assert!(
            s.check(id.reveal().as_bytes(), &u, T + k * 600, Activity::Poll)
                .is_some()
        );
    }
    assert_eq!(s.record(&id).unwrap().last_active, T);
    assert!(
        s.check(
            id.reveal().as_bytes(),
            &u,
            T + IDLE_SECS + 1,
            Activity::Poll
        )
        .is_none()
    );
}

#[test]
fn the_account_decides_too() {
    let d = scratch();
    let s = Sessions::load(&d.0, T);
    let a = s.create("alice", 1, T);
    let b = s.create("bob", 3, T);
    let c = s.create("carol", 1, T);
    let mut u = users(&[("alice", 2), ("bob", 3), ("carol", 1)]);
    // A generation bump (password change, reset, sign out everywhere) ends it.
    assert!(
        s.check(a.reveal().as_bytes(), &u, T, Activity::User)
            .is_none()
    );
    assert!(s.record(&a).is_none());
    // Failures in a row (a wait, never disabling) leave the session alone.
    u.users[1].failures = 1_000;
    u.users[1].last_failure = Some(T);
    assert!(
        s.check(b.reveal().as_bytes(), &u, T, Activity::User)
            .is_some()
    );
    // Removed.
    u.users.retain(|x| x.name != "carol");
    assert!(
        s.check(c.reveal().as_bytes(), &u, T, Activity::User)
            .is_none()
    );
    assert_eq!(s.len(), 1, "only bob's is left");
}

/// QA-038: `user remove bob` and `user add bob` (the store, as the CLI does it; neither
/// touches this file) with bob's session still held: the new bob starts at another
/// generation, so the old session is nobody's, whatever the clock says.
#[test]
fn a_new_account_of_a_removed_ones_name_inherits_no_session() {
    let d = scratch();
    let store = super::super::Store::open(&d.0);
    store.add_hashed("alice", "$argon2id$x".into(), T).unwrap();
    let old = store.add_hashed("bob", "$argon2id$x".into(), T).unwrap();
    let s = Sessions::load(&d.0, T);
    let id = s.create("bob", old.generation, T);
    let read = || store.load().unwrap().unwrap();
    assert!(
        s.check(id.reveal().as_bytes(), &read(), T, Activity::Poll)
            .is_some()
    );
    store.remove("bob").unwrap();
    // The same second, so nothing but the generation tells the two apart.
    let new = store.add_hashed("bob", "$argon2id$x".into(), T).unwrap();
    assert_ne!(new.generation, old.generation);
    assert_eq!(new.created, old.created);
    assert!(
        s.check(id.reveal().as_bytes(), &read(), T, Activity::User)
            .is_none()
    );
    assert!(s.is_empty(), "the check removed it");
}

#[test]
fn ending_and_rotating() {
    let d = scratch();
    let s = Sessions::load(&d.0, T);
    let u = users(&[("alice", 1), ("bob", 1)]);
    let a1 = s.create("alice", 1, T);
    let a2 = s.create("alice", 1, T + 1);
    let a3 = s.create("alice", 1, T + 2);
    let b1 = s.create("bob", 1, T);
    let ok = |id: &SessionId, users: &Users| {
        s.check(id.reveal().as_bytes(), users, T + 10, Activity::Poll)
            .is_some()
    };
    assert!(s.end(&a1, T + 3));
    assert!(!s.end(&a1, T + 3));
    assert!(!ok(&a1, &u));

    // A password change through a2: the others end, a2 moves to the new generation.
    let u2 = users(&[("alice", 2), ("bob", 1)]);
    assert!(s.end_all_except("alice", &a2, 2, T + 4));
    assert!(ok(&a2, &u2));
    assert!(!ok(&a3, &u2));
    assert!(ok(&b1, &u2));

    // Rotation: the old id dies, the new one keeps `created`.
    let created = s.record(&a2).unwrap().created;
    let new = s.rotate(&a2, T + 5).unwrap();
    assert_ne!(new, a2);
    assert!(!ok(&a2, &u2));
    assert!(ok(&new, &u2));
    assert_eq!(s.record(&new).unwrap().created, created);
    assert_eq!(s.record(&new).unwrap().last_active, T + 5);
    assert!(s.rotate(&a2, T + 5).is_none());

    // Another account's session is no keeper (and stays).
    let a4 = s.create("alice", 2, T + 6);
    assert!(!s.end_all_except("alice", &b1, 2, T + 6));
    assert!(s.record(&a4).is_none());
    assert!(ok(&b1, &u2));

    assert_eq!(s.end_user("bob", T + 6), 1);
    assert!(!ok(&b1, &u2));
    assert!(s.is_empty());
    // A timed-out one is not rotated, and goes.
    let late = s.create("alice", 2, T + 7);
    assert!(s.rotate(&late, T + 7 + ABSOLUTE_SECS + 1).is_none());
    assert!(s.record(&late).is_none());
    assert!(s.is_empty());
}

#[test]
fn the_oldest_goes_beyond_the_per_account_limit() {
    let d = scratch();
    let s = Sessions::load(&d.0, T);
    let u = users(&[("alice", 1), ("bob", 1)]);
    let b = s.create("bob", 1, T);
    let ids: Vec<SessionId> = (0..MAX_PER_USER as u64 + 2)
        .map(|i| s.create("alice", 1, T + i))
        .collect();
    assert_eq!(s.len(), MAX_PER_USER + 1);
    let alive = |id: &SessionId| {
        s.check(id.reveal().as_bytes(), &u, T + 100, Activity::Poll)
            .is_some()
    };
    assert!(!alive(&ids[0]));
    assert!(!alive(&ids[1]));
    assert!(ids[2..].iter().all(alive));
    assert!(alive(&b), "another account's sessions stay");
}

#[test]
fn malformed_ids_are_refused_without_a_lookup() {
    let d = scratch();
    let s = Sessions::load(&d.0, T);
    let u = users(&[("alice", 1)]);
    let id = s.create("alice", 1, T);
    let good = id.reveal().as_bytes();
    let upper = id.reveal().to_ascii_uppercase();
    let long = format!("{}a", id.reveal());
    let spaced = format!(" {}", &id.reveal()[1..]);
    for bad in [
        &b""[..],
        &good[..63],
        long.as_bytes(),
        upper.as_bytes(),
        spaced.as_bytes(),
        &[0xc3u8; 64][..],
    ] {
        assert!(s.check(bad, &u, T, Activity::User).is_none());
        assert!(SessionId::from_presented(bad).is_none());
    }
    // A well-formed id that is no session.
    let other = crate::secret::random_hex(32);
    assert!(s.check(other.as_bytes(), &u, T, Activity::User).is_none());
    assert!(s.check(good, &u, T, Activity::User).is_some());
}

#[test]
fn sessions_survive_a_reload_and_the_file_holds_no_id() {
    let d = scratch();
    let u = users(&[("alice", 1), ("bob", 1)]);
    let s = Sessions::load(&d.0, T);
    let a = s.create("alice", 1, T);
    let b = s.create("bob", 1, T + 1);
    let text = file_text(&s);
    assert!(!text.contains(a.reveal()) && !text.contains(b.reveal()));
    assert!(text.contains(&opaque::digest_hex(&a.digest())));
    let again = Sessions::load(&d.0, T + 2);
    assert_eq!(again.len(), 2);
    assert_eq!(again.record(&a), s.record(&a));
    assert!(
        again
            .check(a.reveal().as_bytes(), &u, T + 2, Activity::User)
            .is_some()
    );
    // Expired ones are not loaded.
    let late = Sessions::load(&d.0, T + ABSOLUTE_SECS + 2);
    assert!(late.is_empty());
}

/// The file's exact text: pretty JSON, entries sorted by hash, a final newline (QA-218
/// characterisation of the write shared with `devices` through `opaque`).
#[test]
fn the_file_is_pretty_json_sorted_by_hash() {
    let d = scratch();
    let s = Sessions::load(&d.0, T);
    let ids = [
        "c".repeat(64),
        "a".repeat(64),
        "b".repeat(64),
        "0".repeat(64),
    ];
    let mut want = Vec::new();
    for (at, id) in (T..).zip(&ids) {
        s.insert_known(id, "alice", 7, at);
        let hash = opaque::digest_hex(&opaque::digest_of(id.as_bytes()).unwrap());
        want.push((hash, at));
    }
    want.sort();
    assert!(s.flush(T + 10, true));
    let entries: Vec<String> = want
        .iter()
        .map(|(hash, at)| {
            format!(
                "    {{\n      \"hash\": \"{hash}\",\n      \"user\": \"alice\",\n      \
                     \"generation\": 7,\n      \"created\": {at},\n      \"last_active\": {at}\n    }}"
            )
        })
        .collect();
    let expected = format!(
        "{{\n  \"format\": 1,\n  \"sessions\": [\n{}\n  ]\n}}\n",
        entries.join(",\n")
    );
    assert_eq!(file_text(&s), expected);
    // An empty store writes an empty list.
    for id in &ids {
        let id = SessionId::from_presented(id.as_bytes()).unwrap();
        s.end(&id, T + 11);
    }
    assert_eq!(
        file_text(&s),
        "{\n  \"format\": 1,\n  \"sessions\": []\n}\n"
    );
}

#[test]
fn a_damaged_file_means_no_sessions_and_stays_until_a_write() {
    let d = scratch();
    let auth = crate::private_dir::ensure(&d.0).unwrap();
    let path = auth.join(FILE_NAME);
    for junk in [
        &b"{\"format\": 1, \"sessions\": [{\"hash\": 5"[..],
        b"{\"format\": 9, \"sessions\": []}",
        b"{\"format\": 1, \"sessions\": [{\"hash\": \"zz\", \"user\": \"a\", \
              \"generation\": 1, \"created\": 1, \"last_active\": 1}]}",
        b"\xff\xfe",
    ] {
        std::fs::write(&path, junk).unwrap();
        let s = Sessions::load(&d.0, T);
        assert!(s.is_empty());
        assert!(!s.flush(T + 10_000, true), "nothing to write");
        assert_eq!(std::fs::read(&path).unwrap(), junk);
        s.create("alice", 1, T);
        assert_eq!(Sessions::load(&d.0, T).len(), 1);
    }
}

#[test]
fn a_moved_last_active_waits_for_the_flush_interval() {
    let d = scratch();
    let u = users(&[("alice", 1)]);
    let s = Sessions::load(&d.0, T);
    let id = s.create("alice", 1, T);
    // Written at once by `create`.
    assert_eq!(file_last_active(&s), vec![T]);
    assert!(
        s.check(id.reveal().as_bytes(), &u, T + 10, Activity::User)
            .is_some()
    );
    assert!(!s.flush(T + 10, false));
    assert!(!s.flush(T + FLUSH_EVERY_SECS - 1, false));
    assert_eq!(file_last_active(&s), vec![T]);
    assert!(s.flush(T + FLUSH_EVERY_SECS, false));
    assert_eq!(file_last_active(&s), vec![T + 10]);
    // Nothing changed: no write, forced or not.
    assert!(!s.flush(T + 10 * FLUSH_EVERY_SECS, true));
    // A forced flush (shutdown) writes a pending move at once.
    let t = T + FLUSH_EVERY_SECS + 1;
    s.check(id.reveal().as_bytes(), &u, t, Activity::User);
    assert!(s.flush(t, true));
    assert_eq!(file_last_active(&s), vec![t]);
    // A second session is written at once, whatever the interval.
    let other = s.create("alice", 1, t + 1);
    assert_eq!(file_last_active(&s).len(), 2);
    assert!(s.end(&other, t + 2));
    assert_eq!(file_last_active(&s).len(), 1);
}

#[test]
fn a_flush_drops_expired_entries() {
    let d = scratch();
    let s = Sessions::load(&d.0, T);
    s.create("alice", 1, T);
    s.create("alice", 1, T + IDLE_SECS);
    // The expired one goes at once; the file waits (written by `create` a second ago).
    assert!(!s.flush(T + IDLE_SECS + 1, false));
    assert_eq!(s.len(), 1);
    assert!(s.flush(T + IDLE_SECS + 1, true));
    assert_eq!(file_last_active(&s), vec![T + IDLE_SECS]);
    assert_eq!(s.prune(T + 3 * IDLE_SECS), 1);
    assert!(s.is_empty());
}

#[test]
fn concurrent_checks_agree() {
    let d = scratch();
    let s = Arc::new(Sessions::load(&d.0, T));
    let u = Arc::new(users(&[("alice", 1)]));
    let ids: Vec<SessionId> = (0..4).map(|_| s.create("alice", 1, T)).collect();
    let handles: Vec<_> = (0..8)
        .map(|t| {
            let (s, u, id) = (s.clone(), u.clone(), ids[t % 4].clone());
            std::thread::spawn(move || {
                for i in 0..500u64 {
                    let act = if i % 2 == 0 {
                        Activity::User
                    } else {
                        Activity::Poll
                    };
                    assert!(s.check(id.reveal().as_bytes(), &u, T + i, act).is_some());
                    if i % 100 == 0 {
                        s.flush(T + i, false);
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(s.len(), 4);
    for id in &ids {
        assert_eq!(s.record(id).unwrap().last_active, T + 498);
    }
    // Whether this forced flush still has anything to write depends on the interleaving:
    // a thread's lazy flush may already have written the last move (a check that finds
    // `last_active` moved past it by another thread marks nothing). Either way the file
    // ends up holding the final state.
    s.flush(T + 1000, true);
    assert_eq!(file_last_active(&s), vec![T + 498; 4]);
    assert_eq!(Sessions::load(&d.0, T + 1000).len(), 4);
}

#[cfg(unix)]
#[test]
fn the_file_is_private() {
    use std::os::unix::fs::PermissionsExt;
    let d = scratch();
    let s = Sessions::load(&d.0, T);
    s.create("alice", 1, T);
    let mode = std::fs::metadata(s.path()).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);
    let dir = std::fs::metadata(s.path().parent().unwrap())
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(dir & 0o777, 0o700);
}
