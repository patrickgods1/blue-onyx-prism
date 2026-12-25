//! Tests of the device cookies' store ([`super`]): which account a device is trusted for, its
//! failure budget, the caps and the saved file.

use super::*;
use std::path::PathBuf;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch() -> Scratch {
    let d = std::env::temp_dir().join(format!("bo_devices_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    Scratch(d)
}

const T: u64 = 1_700_000_000;
/// The accounts' `created`.
const C: u64 = 1_600_000_000;

#[test]
fn an_issued_device_is_trusted_for_its_account_only() {
    let d = scratch();
    let s = Devices::load(&d.0, T);
    let id = s.issue("alice", C, T);
    assert_eq!(format!("{id:?}"), "DeviceId(..)");
    assert!(!format!("{s:?}").contains(id.reveal()));
    let p = id.reveal().as_bytes();
    assert!(s.trusted(p, "alice", C, T + 1));
    assert!(!s.trusted(p, "bob", C, T + 1));
    assert!(!s.record_failure(p, "bob", C, T + 1), "not bob's device");
    assert_eq!(s.device(&id).unwrap().failures, 0);
    assert!(!s.trusted(b"not-an-id", "alice", C, T));
    assert!(!s.trusted(&p[..63], "alice", C, T));
    assert!(!s.trusted(crate::secret::random_hex(32).as_bytes(), "alice", C, T));
    assert_eq!(DeviceId::from_presented(p), Some(id));
}

#[test]
fn devices_expire_and_a_success_extends_them() {
    let d = scratch();
    let s = Devices::load(&d.0, T);
    let id = s.issue("alice", C, T);
    let p = id.reveal().as_bytes();
    assert!(s.trusted(p, "alice", C, T + MAX_AGE_SECS - 1));
    assert!(s.record_success(p, "alice", C, T + 100));
    assert!(s.trusted(p, "alice", C, T + MAX_AGE_SECS + 99));
    assert!(!s.trusted(p, "alice", C, T + MAX_AGE_SECS + 100));
    assert!(s.device(&id).is_none(), "an expired device is dropped");
    assert!(!s.record_success(p, "alice", C, T + MAX_AGE_SECS + 100));
}

#[test]
fn the_failure_budget_forgets_the_device_and_a_success_resets_it() {
    let d = scratch();
    let s = Devices::load(&d.0, T);
    let id = s.issue("alice", C, T);
    let p = id.reveal().as_bytes();
    for _ in 0..DEVICE_FAILURE_BUDGET - 1 {
        assert!(s.record_failure(p, "alice", C, T));
    }
    assert_eq!(s.device(&id).unwrap().failures, DEVICE_FAILURE_BUDGET - 1);
    assert!(s.record_success(p, "alice", C, T + 5));
    assert_eq!(s.device(&id).unwrap().failures, 0);
    for _ in 0..DEVICE_FAILURE_BUDGET - 1 {
        assert!(s.record_failure(p, "alice", C, T));
    }
    assert!(s.trusted(p, "alice", C, T));
    assert!(s.record_failure(p, "alice", C, T));
    assert!(!s.trusted(p, "alice", C, T));
    assert!(s.device(&id).is_none());
    assert!(!s.record_failure(p, "alice", C, T));
    // Persisted: a reload does not bring it back.
    assert!(Devices::load(&d.0, T).is_empty());
}

#[test]
fn caps_evict_the_soonest_expiring() {
    let d = scratch();
    let s = Devices::load(&d.0, T);
    let first = s.issue("alice", C, T);
    let mine: Vec<DeviceId> = (1..MAX_PER_USER as u64 + 1)
        .map(|i| s.issue("alice", C, T + i))
        .collect();
    assert_eq!(s.len(), MAX_PER_USER);
    assert!(s.device(&first).is_none());
    assert!(mine.iter().all(|id| s.device(id).is_some()));
    assert_eq!(s.forget_user("alice", T + 100), MAX_PER_USER);
    assert!(s.is_empty());

    // The total cap, over many accounts.
    let oldest = s.issue("u0", C, T);
    for i in 1..MAX_DEVICES as u64 + 10 {
        s.state.lock_recover().map.insert(
            Secret::generate().digest(),
            Device {
                user: format!("u{}", i % 1000),
                account_created: C,
                failures: 0,
                expires: T + MAX_AGE_SECS + i,
            },
        );
    }
    let newest = s.issue("zed", C, T + 1000);
    assert_eq!(s.len(), MAX_DEVICES);
    assert!(s.device(&oldest).is_none());
    assert!(s.device(&newest).is_some());
}

#[test]
fn devices_survive_a_reload_without_their_ids() {
    let d = scratch();
    let s = Devices::load(&d.0, T);
    let a = s.issue("alice", C, T);
    let b = s.issue("bob", C, T);
    s.record_failure(b.reveal().as_bytes(), "bob", C, T + 1);
    let text = std::fs::read_to_string(s.path()).unwrap();
    assert!(!text.contains(a.reveal()) && !text.contains(b.reveal()));
    let again = Devices::load(&d.0, T + 2);
    assert_eq!(again.len(), 2);
    assert_eq!(again.device(&b).unwrap().failures, 1);
    assert!(again.trusted(a.reveal().as_bytes(), "alice", C, T + 2));
    // Damaged: none, and the file stays until a write.
    std::fs::write(s.path(), b"{\"format\": 1, \"devices\": 7}").unwrap();
    let broken = Devices::load(&d.0, T);
    assert!(broken.is_empty());
    assert!(!broken.flush(T + 10_000, true));
    assert_eq!(
        std::fs::read(s.path()).unwrap(),
        b"{\"format\": 1, \"devices\": 7}"
    );
    broken.issue("alice", C, T);
    assert_eq!(Devices::load(&d.0, T).len(), 1);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(s.path()).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
}

/// The file's exact text: pretty JSON, entries sorted by hash, a final newline (QA-218
/// characterisation of the write shared with `sessions` through `opaque`).
#[test]
fn the_file_is_pretty_json_sorted_by_hash() {
    let d = scratch();
    let s = Devices::load(&d.0, T);
    let mut want: Vec<(String, &str)> = ["alice", "bob", "carol", "dave"]
        .into_iter()
        .map(|u| (opaque::digest_hex(&s.issue(u, C, T).digest()), u))
        .collect();
    want.sort();
    let entries: Vec<String> = want
        .iter()
        .map(|(hash, user)| {
            format!(
                "    {{\n      \"hash\": \"{hash}\",\n      \"user\": \"{user}\",\n      \
                     \"account_created\": {C},\n      \"failures\": 0,\n      \"expires\": {}\n    }}",
                T + MAX_AGE_SECS
            )
        })
        .collect();
    let expected = format!(
        "{{\n  \"format\": 1,\n  \"devices\": [\n{}\n  ]\n}}\n",
        entries.join(",\n")
    );
    assert_eq!(std::fs::read_to_string(s.path()).unwrap(), expected);
}

/// Unreadable or damaged files of every kind load as no devices and stay until a write;
/// entries over the failure budget or expired are left out at load.
#[test]
fn a_damaged_file_means_no_devices_and_stays_until_a_write() {
    let d = scratch();
    let auth = crate::private_dir::ensure(&d.0).unwrap();
    let path = auth.join(FILE_NAME);
    for junk in [
        &b"{\"format\": 1, \"devices\": [{\"hash\": 5"[..],
        b"{\"format\": 9, \"devices\": []}",
        b"{\"format\": 1, \"devices\": [{\"hash\": \"zz\", \"user\": \"a\", \
              \"account_created\": 1, \"failures\": 0, \"expires\": 1}]}",
        b"\xff\xfe",
    ] {
        std::fs::write(&path, junk).unwrap();
        let s = Devices::load(&d.0, T);
        assert!(s.is_empty());
        assert!(!s.flush(T + 10_000, true), "nothing to write");
        assert_eq!(std::fs::read(&path).unwrap(), junk);
        s.issue("alice", C, T);
        assert_eq!(Devices::load(&d.0, T).len(), 1);
    }
    let s = Devices::load(&d.0, T);
    let spent = s.issue("bob", C, T);
    for _ in 0..DEVICE_FAILURE_BUDGET - 1 {
        assert!(s.record_failure(spent.reveal().as_bytes(), "bob", C, T));
    }
    s.flush(T, true);
    assert_eq!(Devices::load(&d.0, T).len(), 2, "within the budget");
    assert_eq!(Devices::load(&d.0, T + MAX_AGE_SECS).len(), 0, "expired");
    // A file holding a device at the budget (another version's, or a hand edit).
    let mut f: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    for e in f["devices"].as_array_mut().unwrap() {
        if e["user"] == "bob" {
            e["failures"] = DEVICE_FAILURE_BUDGET.into();
        }
    }
    std::fs::write(&path, f.to_string()).unwrap();
    assert_eq!(Devices::load(&d.0, T).len(), 1, "over the budget");
}

fn users(list: &[(&str, u64)]) -> super::super::Users {
    super::super::Users {
        format: super::super::FORMAT,
        users: list
            .iter()
            .map(|(n, created)| {
                let mut u = super::super::User::new(n.to_string(), "$argon2id$x".into(), 1);
                u.created = *created;
                u
            })
            .collect(),
    }
}

/// QA-038: a device of a removed account is no device of a new account of the same name
/// (another `created`), however the clock moved: equality, never an ordering.
#[test]
fn a_device_of_a_removed_account_is_not_trusted_for_a_new_one_of_its_name() {
    let d = scratch();
    let s = Devices::load(&d.0, T);
    let id = s.issue("bob", C, T);
    let p = id.reveal().as_bytes();
    assert!(s.trusted(p, "bob", C, T + 1));
    for other in [C + 10, C - 10] {
        assert!(!s.trusted(p, "bob", other, T + 1), "created {other}");
        assert!(!s.record_failure(p, "bob", other, T + 1));
        assert!(!s.record_success(p, "bob", other, T + 1));
    }
    assert_eq!(s.device(&id).unwrap().failures, 0, "nothing counted");
    // The account instance survives a reload.
    let again = Devices::load(&d.0, T + 2);
    assert!(again.trusted(p, "bob", C, T + 2));
    assert!(!again.trusted(p, "bob", C + 10, T + 2));
}

/// A file written before devices named their account instance: those entries are never
/// trusted and not kept (their browsers get a new device at the next sign-in).
#[test]
fn a_device_without_account_created_is_dropped_at_load() {
    let d = scratch();
    let s = Devices::load(&d.0, T);
    let kept = s.issue("alice", C, T);
    let mut f: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(s.path()).unwrap()).unwrap();
    let mut old = f["devices"][0].clone();
    old.as_object_mut().unwrap().remove("account_created");
    old["hash"] = opaque::digest_hex(&Secret::generate().digest()).into();
    f["devices"].as_array_mut().unwrap().push(old);
    std::fs::write(s.path(), f.to_string()).unwrap();
    let again = Devices::load(&d.0, T + 1);
    assert_eq!(again.len(), 1);
    assert!(again.trusted(kept.reveal().as_bytes(), "alice", C, T + 1));
}

/// RA-069: the flusher's prune drops devices of accounts that are gone or replaced (and
/// expired ones), keeps the others, and the next flush writes it.
#[test]
fn prune_users_drops_devices_of_removed_and_replaced_accounts() {
    let d = scratch();
    let s = Devices::load(&d.0, T);
    let alice = s.issue("alice", C, T);
    let bob = s.issue("bob", C, T);
    let carol = s.issue("carol", C, T);
    let dave = s.issue("dave", C, T);
    // bob removed (the CLI never touches devices.json), carol re-created, dave expired.
    let now = T + MAX_AGE_SECS - 1;
    assert!(s.record_success(alice.reveal().as_bytes(), "alice", C, now));
    let u = users(&[("alice", C), ("carol", C + 5), ("dave", C)]);
    assert_eq!(s.prune_users(&u, T + MAX_AGE_SECS), 3);
    assert!(s.device(&alice).is_some());
    for gone in [&bob, &carol, &dave] {
        assert!(s.device(gone).is_none());
    }
    assert_eq!(
        s.prune_users(&u, T + MAX_AGE_SECS),
        0,
        "nothing left to drop"
    );
    // Lazy: written by a due flush, never before.
    assert_eq!(Devices::load(&d.0, T).len(), 4);
    assert!(s.flush(T + MAX_AGE_SECS + FLUSH_EVERY_SECS, false));
    let again = Devices::load(&d.0, T + 1);
    assert_eq!(again.len(), 1);
    assert!(again.device(&alice).is_some());
}
