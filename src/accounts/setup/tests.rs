//! Tests of the setup code ([`super`]): its form, when one is made, and that it makes one account
//! only.

use super::*;
use std::time::Duration;

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch() -> Scratch {
    let d = std::env::temp_dir().join(format!("bo_setup_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    Scratch(d)
}

const PW: &str = "correct horse battery staple violet";

fn permit() -> password::Permit<'static> {
    password::acquire(Duration::from_secs(60)).unwrap()
}

#[test]
fn codes_are_twenty_base32_characters() {
    for _ in 0..50 {
        let c = generate();
        assert_eq!(c.reveal().len(), CODE_LEN);
        assert!(well_formed(c.reveal()), "{}", c.reveal());
        let g = c.grouped();
        assert_eq!(g.len(), CODE_LEN + 4);
        assert_eq!(g.matches('-').count(), 4);
    }
    assert_ne!(generate(), generate());
    // RFC 4648 test vectors, whole 5-bit groups only (a code never needs padding):
    // "fooba" -> MZXW6YTB, "foobar" -> MZXW6YTBOI====== (its first 9 characters).
    assert_eq!(base32(b"fooba", 8), "MZXW6YTB");
    assert_eq!(base32(b"foobar", 9), "MZXW6YTBO");
    assert_eq!(base32(&[0xff; 13], CODE_LEN), "7".repeat(CODE_LEN));
    let c = generate();
    assert!(!format!("{c:?}").contains(c.reveal()));
}

#[test]
fn matches_ignores_case_spaces_and_dashes_only() {
    let c = SetupCode("ABCDEFGHIJKLMNOPQRST".into());
    assert!(c.matches("ABCDEFGHIJKLMNOPQRST"));
    assert!(c.matches("abcdefghijklmnopqrst"));
    assert!(c.matches("ABCD-EFGH-IJKL-MNOP-QRST"));
    assert!(c.matches(" abcd efgh\tijkl mnop qrst \n"));
    assert!(!c.matches("ABCDEFGHIJKLMNOPQRS"));
    assert!(!c.matches("ABCDEFGHIJKLMNOPQRSTU"));
    assert!(!c.matches("ABCDEFGHIJKLMNOPQRS_T"));
    assert!(!c.matches(""));
}

#[test]
fn a_code_is_made_only_without_accounts() {
    let d = scratch();
    let first = match ensure_code(&d.0).unwrap() {
        Ensured::Created(c) => c,
        other => panic!("{other:?}"),
    };
    assert_eq!(read_code(&d.0).unwrap(), Some(first.clone()));
    assert_eq!(ensure_code(&d.0).unwrap(), Ensured::Existing(first));
    assert!(clear_code(&d.0).unwrap());
    assert!(!clear_code(&d.0).unwrap());
    assert_eq!(read_code(&d.0).unwrap(), None);
    // With an account there is none, and a leftover goes.
    assert!(matches!(ensure_code(&d.0).unwrap(), Ensured::Created(_)));
    Store::open(&d.0).add("alice", PW, &permit(), 1).unwrap();
    assert_eq!(read_code(&d.0).unwrap(), None, "the first add removes it");
    std::fs::write(d.0.join("auth").join(FILE_NAME), "ABCDEFGHIJKLMNOPQRST").unwrap();
    assert_eq!(ensure_code(&d.0).unwrap(), Ensured::AccountsExist);
    assert_eq!(read_code(&d.0).unwrap(), None);
}

/// A code that is there is found without `auth/.lock` (whose file every use of the lock makes);
/// with an account beside it, it is not, and goes under the lock.
#[test]
fn a_code_that_is_there_needs_no_lock() {
    let d = crate::test_dirs::TempDir::new("setup-lock");
    let lock = d.join("auth").join(super::super::lock::LOCK_FILE);
    let Ensured::Created(code) = ensure_code(&d).unwrap() else {
        panic!("no code");
    };
    std::fs::remove_file(&lock).unwrap();
    assert_eq!(ensure_code(&d).unwrap(), Ensured::Existing(code.clone()));
    assert!(!lock.exists(), "the lock was taken");
    Store::open(&d).add("alice", PW, &permit(), 1).unwrap();
    std::fs::write(d.join("auth").join(FILE_NAME), code.reveal()).unwrap();
    std::fs::remove_file(&lock).unwrap();
    assert_eq!(ensure_code(&d).unwrap(), Ensured::AccountsExist);
    assert!(lock.exists(), "deleted without the lock");
    assert_eq!(read_code(&d).unwrap(), None);
}

#[test]
fn no_code_when_the_accounts_file_is_damaged() {
    let d = scratch();
    let auth = crate::private_dir::ensure(&d.0).unwrap();
    std::fs::write(auth.join(super::super::FILE_NAME), "{not json").unwrap();
    assert!(ensure_code(&d.0).is_err());
    assert!(!auth.join(FILE_NAME).exists());
    assert_eq!(
        std::fs::read_to_string(auth.join(super::super::FILE_NAME)).unwrap(),
        "{not json"
    );
    // A damaged code file is an error, never quoted.
    std::fs::remove_file(auth.join(super::super::FILE_NAME)).unwrap();
    std::fs::write(auth.join(FILE_NAME), "hello-there").unwrap();
    let e = format!("{:#}", read_code(&d.0).unwrap_err());
    assert!(!e.contains("hello-there"), "{e}");
    // Without the lock, like a good one: nothing there makes it better.
    let lock = auth.join(super::super::lock::LOCK_FILE);
    std::fs::remove_file(&lock).unwrap();
    assert_eq!(format!("{:#}", ensure_code(&d.0).unwrap_err()), e);
    assert!(!lock.exists(), "the lock was taken");
    // A good code beside a damaged accounts file opens nothing.
    std::fs::write(auth.join(FILE_NAME), generate().reveal()).unwrap();
    std::fs::write(auth.join(super::super::FILE_NAME), "{not json").unwrap();
    let e = format!("{:#}", ensure_code(&d.0).unwrap_err());
    assert!(e.contains("damaged"), "{e}");
}

#[test]
fn create_first_checks_the_code_and_closes_setup() {
    let d = scratch();
    let p = permit();
    assert!(matches!(
        create_first(&d.0, "x", "alice", PW, &p, 1),
        Err(SetupError::NoCode)
    ));
    let Ensured::Created(code) = ensure_code(&d.0).unwrap() else {
        panic!("no code");
    };
    assert!(matches!(
        create_first(&d.0, "AAAAAAAAAAAAAAAAAAAA", "alice", PW, &p, 1),
        Err(SetupError::WrongCode)
    ));
    assert!(matches!(
        create_first(&d.0, code.reveal(), "Bad Name", PW, &p, 1),
        Err(SetupError::Refused(Refused::BadName))
    ));
    assert!(matches!(
        create_first(&d.0, code.reveal(), "alice", "short", &p, 1),
        Err(SetupError::Refused(Refused::Password(_)))
    ));
    let typed = code.grouped().to_lowercase();
    let user = create_first(&d.0, &typed, "Alice", PW, &p, 7).unwrap();
    assert_eq!(user.name, "alice");
    assert_eq!(user.created, 7);
    assert_eq!(read_code(&d.0).unwrap(), None);
    assert!(matches!(
        create_first(&d.0, code.reveal(), "bob", PW, &p, 8),
        Err(SetupError::AccountsExist)
    ));
    let users = Store::open(&d.0).load().unwrap().unwrap();
    assert_eq!(users.users.len(), 1);
}

#[test]
fn of_concurrent_setups_exactly_one_wins() {
    let d = scratch();
    let Ensured::Created(code) = ensure_code(&d.0).unwrap() else {
        panic!("no code");
    };
    let results: Vec<bool> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..8)
            .map(|i| {
                let root = d.0.clone();
                let code = code.reveal().to_string();
                s.spawn(move || {
                    // A semaphore of its own per thread, so all of them hash at once.
                    let sem = password::Semaphore::new(1);
                    let p = sem.acquire(Duration::ZERO).unwrap();
                    create_first(&root, &code, &format!("user{i}"), PW, &p, 1).is_ok()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(results.iter().filter(|ok| **ok).count(), 1, "{results:?}");
    let users = Store::open(&d.0).load().unwrap().unwrap();
    assert_eq!(users.users.len(), 1);
    assert_eq!(read_code(&d.0).unwrap(), None);
    let left: Vec<String> = std::fs::read_dir(d.0.join("auth"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".tmp"))
        .collect();
    assert!(left.is_empty(), "{left:?}");
}
