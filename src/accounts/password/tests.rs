//! Tests of the password policy and hashing ([`super`]): lengths, refusals, the Argon2id constants,
//! foreign hashes and the limit on hashes at once.

use super::*;

fn permit() -> Permit<'static> {
    acquire(Duration::from_secs(60)).unwrap()
}

#[test]
fn nfc_makes_composed_and_decomposed_equal() {
    let composed = "caf\u{e9}";
    let decomposed = "cafe\u{301}";
    assert_ne!(composed, decomposed);
    assert_eq!(nfc(composed), nfc(decomposed));
    assert_eq!(length(composed), 4);
    assert_eq!(length(decomposed), 4);
    assert_eq!(decomposed.chars().count(), 5);
}

#[test]
fn lengths_count_code_points() {
    // An emoji is one code point (4 UTF-8 bytes), a CJK character one (3 bytes).
    assert_eq!(length("\u{1F600}"), 1);
    assert_eq!(length("\u{732B}\u{72AC}"), 2);
    let fifteen_emoji = "\u{1F600}".repeat(15);
    assert_eq!(fifteen_emoji.len(), 60);
    assert_eq!(check(&fifteen_emoji, "x"), Ok(()));
    let cjk = "\u{732B}\u{72AC}\u{9CE5}\u{9B5A}\u{82B1}".repeat(3);
    assert_eq!(check(&cjk, "x"), Ok(()));
    assert_eq!(
        check(&"\u{732B}".repeat(14), "x"),
        Err(Refusal::TooShort(14))
    );
}

#[test]
fn length_bounds() {
    let w = |n: usize| "kx7mq".repeat(n / 5) + &"z".repeat(n % 5);
    assert_eq!(check(&w(14), "bob"), Err(Refusal::TooShort(14)));
    assert_eq!(check(&w(15), "bob"), Ok(()));
    assert_eq!(check(&w(128), "bob"), Ok(()));
    assert_eq!(check(&w(129), "bob"), Err(Refusal::TooLong(129)));
    // A decomposed accent counts once.
    let p = format!("{}e\u{301}", w(14));
    assert_eq!(check(&p, "bob"), Ok(()));
}

#[test]
fn refusals_name_the_problem_and_never_the_password() {
    let secret = "Tr0ub4dor-and-something";
    for (pw, name, want) in [
        ("1234567890123456", "alice", Refusal::Common),
        ("QWERTYUIOPASDFGHJKL", "alice", Refusal::Common),
        ("my name is ALICE and more", "alice", Refusal::ContainsName),
        (
            "this is my Prism password ok",
            "alice",
            Refusal::ContainsProduct,
        ),
        (
            "blueonyxrocks forever and ever",
            "x",
            Refusal::ContainsProduct,
        ),
        (
            "BlueOnyx rocks forever and ever",
            "x",
            Refusal::ContainsProduct,
        ),
    ] {
        assert_eq!(check(pw, name), Err(want), "{pw}");
    }
    // A two-letter name is not looked for.
    assert_eq!(check("my name is BO and more words", "bo"), Ok(()));
    for r in [
        Refusal::TooShort(3),
        Refusal::TooLong(200),
        Refusal::Common,
        Refusal::ContainsName,
        Refusal::ContainsProduct,
    ] {
        let m = r.to_string();
        assert!(!m.contains(secret), "{m}");
        assert!(m.contains(": "), "says what to do: {m}");
    }
    assert!(
        Refusal::TooShort(3)
            .to_string()
            .contains("four or more words")
    );
}

#[test]
fn hashing_round_trip_with_test_params() {
    let p = permit();
    let phc = hash("correct horse battery staple violet", &p).unwrap();
    assert!(phc.starts_with("$argon2id$v=19$m=64,t=1,p=1$"), "{phc}");
    assert!(verify(&phc, "correct horse battery staple violet", &p).unwrap());
    assert!(!verify(&phc, "correct horse battery staple violeT", &p).unwrap());
    assert!(!verify(&phc, "", &p).unwrap());
    // NFC on both sides.
    let phc = hash("caf\u{e9} au lait every morning", &p).unwrap();
    assert!(verify(&phc, "cafe\u{301} au lait every morning", &p).unwrap());
    // Two hashes of one password differ (salt).
    let a = hash("correct horse battery staple violet", &p).unwrap();
    assert_ne!(a, hash("correct horse battery staple violet", &p).unwrap());
    // Far too long never matches and costs nothing.
    assert!(!verify(&phc, &"x".repeat(10_000), &p).unwrap());
}

/// The one production-parameter hash of the suite (with its verify).
#[test]
fn production_hashes_carry_argon2id_and_the_owasp_constants() {
    assert_eq!(PRODUCTION, (19_456, 2, 1));
    assert_eq!((MIN_M_COST, MIN_T_COST), (7_168, 1));
    assert_eq!(SALT_LEN, 16);
    let p = permit();
    let phc = hash_with("correct horse battery staple violet", PRODUCTION, &p).unwrap();
    assert!(phc.starts_with("$argon2id$v=19$m=19456,t=2,p=1$"), "{phc}");
    let parsed = PasswordHash::new(&phc).unwrap();
    assert_eq!(parsed.salt.unwrap().len(), SALT_LEN);
    assert_eq!(parsed.hash.unwrap().len(), OUTPUT_LEN);
    assert!(verify(&phc, "correct horse battery staple violet", &p).unwrap());
}

#[test]
fn weak_odd_or_foreign_hashes_are_refused() {
    let p = permit();
    // Below the (test) floor: m = 32 < 64.
    let weak = hash_with("correct horse battery staple violet", (32, 1, 1), &p).unwrap();
    let e = format!(
        "{:#}",
        verify(&weak, "correct horse battery staple violet", &p).unwrap_err()
    );
    assert!(e.contains("weaker than allowed"), "{e}");
    // Above the ceiling.
    let good = hash("correct horse battery staple violet", &p).unwrap();
    let huge = good.replace("m=64,", "m=999999,");
    assert!(verify(&huge, "x", &p).is_err());
    let wide = good.replace("p=1$", "p=9$");
    assert!(verify(&wide, "x", &p).is_err());
    // Another algorithm or version, or no hash at all.
    assert!(verify(&good.replace("argon2id", "argon2i"), "x", &p).is_err());
    assert!(verify(&good.replace("v=19", "v=16"), "x", &p).is_err());
    assert!(verify("", "x", &p).is_err());
    assert!(verify("plain text", "x", &p).is_err());
    let no_hash = good.rsplit_once('$').unwrap().0.to_string();
    assert!(verify(&no_hash, "x", &p).is_err());
    // The floor outside tests is OWASP's.
    assert!(MIN_M_COST > TEST_PARAMS.0);
}

#[test]
fn dummy_verify_is_false_and_repeatable() {
    let p = permit();
    assert!(!dummy_verify("correct horse battery staple violet", &p));
    assert!(!dummy_verify("", &p));
}

/// RA-096: the idle hook runs once per burst, when the last permit comes back, never while
/// another hash still holds one.
#[test]
fn the_end_of_a_burst_calls_the_idle_hook_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static ENDED: AtomicUsize = AtomicUsize::new(0);
    fn ended() {
        ENDED.fetch_add(1, Ordering::SeqCst);
    }
    let sem = Semaphore::with_idle_hook(3, Some(ended));
    let a = sem.acquire(Duration::ZERO).unwrap();
    let b = sem.acquire(Duration::ZERO).unwrap();
    drop(a);
    assert_eq!(ENDED.load(Ordering::SeqCst), 0, "b still hashes");
    let c = sem.acquire(Duration::ZERO).unwrap();
    drop(b);
    assert_eq!(ENDED.load(Ordering::SeqCst), 0, "c still hashes");
    drop(c);
    assert_eq!(ENDED.load(Ordering::SeqCst), 1, "the burst ended");
    drop(sem.acquire(Duration::ZERO).unwrap());
    assert_eq!(
        ENDED.load(Ordering::SeqCst),
        2,
        "a lone hash is a burst too"
    );
    // Without a hook nothing is called (and nothing breaks).
    let plain = Semaphore::new(1);
    drop(plain.acquire(Duration::ZERO).unwrap());
    assert_eq!(ENDED.load(Ordering::SeqCst), 2);
}

/// The process-wide semaphore asks for a trim at the end of a burst.
#[test]
fn the_process_semaphore_trims_after_a_burst() {
    assert!(semaphore().on_idle.is_some());
}

#[test]
fn permits_are_bounded_and_time_out() {
    assert_eq!(permits_for(0), 1);
    assert_eq!(permits_for(1), 1);
    assert_eq!(permits_for(2), 1);
    assert_eq!(permits_for(6), 3);
    assert_eq!(permits_for(8), 4);
    assert_eq!(permits_for(64), 4);
    assert!((1..=4).contains(&semaphore().total()));

    let sem = Semaphore::new(2);
    let a = sem.acquire(Duration::ZERO).unwrap();
    let b = sem.acquire(Duration::ZERO).unwrap();
    let started = Instant::now();
    assert!(sem.acquire(Duration::from_millis(50)).is_none());
    assert!(started.elapsed() >= Duration::from_millis(50));
    drop(a);
    let c = sem.acquire(Duration::ZERO).unwrap();
    // A waiter is woken by a release.
    std::thread::scope(|s| {
        let waiter = s.spawn(|| sem.acquire(Duration::from_secs(10)).is_some());
        std::thread::sleep(Duration::from_millis(20));
        drop(b);
        assert!(waiter.join().unwrap());
    });
    drop(c);
    let all: Vec<_> = (0..2)
        .map(|_| sem.acquire(Duration::ZERO).unwrap())
        .collect();
    assert_eq!(all.len(), 2);
    assert!(sem.acquire(Duration::ZERO).is_none());
}
