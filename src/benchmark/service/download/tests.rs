//! Test of the wait for image sets ([`super`]): installed, failed, unknown and stalled ones.

use super::*;

fn wait_of(ids: &[&str]) -> DownloadWait {
    DownloadWait::new(
        Instant::now(),
        ids.iter()
            .map(|i| (i.to_string(), format!("key-{i}")))
            .collect(),
    )
}

/// The dataset wait ends: installed sets drop out, failures and keys the manager never
/// knew become warnings after the grace period, and a wait with no progress for the
/// stall time turns the remaining sets into warnings (BM-06).
#[test]
fn dataset_wait_has_deadlines() {
    use crate::resources::State;
    let t0 = Instant::now();
    let s = |secs: u64| t0 + Duration::from_secs(secs);
    let dl = |b: u64| State::Downloading {
        bytes: b,
        total: 100,
    };

    // Unknown key: waits during the grace period, then a warning.
    let mut w = wait_of(&["a"]);
    w.last_change = t0;
    let step = w.step(s(0), |_| None);
    assert_eq!(step.waiting, ["a"]);
    let step = w.step(s(DOWNLOAD_UNKNOWN_GRACE.as_secs() + 1), |_| None);
    assert!(step.waiting.is_empty());
    assert_eq!(step.warnings.len(), 1);
    assert!(
        step.warnings[0].contains("does not know"),
        "{:?}",
        step.warnings
    );

    // Progress keeps the wait alive past the stall time; a later stall ends it.
    let mut w = wait_of(&["a", "b"]);
    let stall = DOWNLOAD_STALL.as_secs();
    let step = w.step(s(0), |k| {
        Some(if k == "key-a" { dl(10) } else { State::Queued })
    });
    assert_eq!((step.bytes, step.total), (10, 100));
    let step = w.step(s(stall - 1), |k| {
        Some(if k == "key-a" { dl(50) } else { State::Queued })
    });
    assert_eq!(step.waiting, ["a", "b"]);
    let step = w.step(s(2 * stall - 2), |k| {
        Some(if k == "key-a" { dl(50) } else { State::Queued })
    });
    assert_eq!(step.waiting, ["a", "b"], "not stalled yet");
    let step = w.step(s(2 * stall), |k| {
        Some(if k == "key-a" { dl(50) } else { State::Queued })
    });
    assert!(step.waiting.is_empty());
    assert_eq!(step.warnings.len(), 2);
    assert!(step.warnings[0].contains("no download progress"));

    // Installed and failed sets leave the wait; a failure is reported once.
    let mut w = wait_of(&["a", "b"]);
    let step = w.step(s(0), |k| {
        Some(if k == "key-a" {
            State::Installed
        } else {
            State::Failed {
                error: "HTTP 404".into(),
                retry_at: None,
                attempts: 1,
            }
        })
    });
    assert!(step.waiting.is_empty());
    assert_eq!(step.warnings.len(), 1);
    assert!(step.warnings[0].contains("HTTP 404"));
}
