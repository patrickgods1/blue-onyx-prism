//! Tests of the busy markers ([`super`]): a held, an ended and a crashed one, and staging folders.

use super::*;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("bop-busy-{tag}-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A held lock is waited for, then a `WouldBlock` error naming the wait; a free one at once.
#[test]
fn lock_waiting_waits_then_gives_up() {
    let d = tmp("wait");
    let open = || open_marker(&d.join("m.busy")).unwrap();
    let held = open();
    fs4::FileExt::try_lock(&held).unwrap();
    let f = open();
    let started = std::time::Instant::now();
    let e = lock_waiting(&f, std::time::Duration::from_millis(60)).unwrap_err();
    assert!(started.elapsed() >= std::time::Duration::from_millis(60));
    assert_eq!(e.kind(), std::io::ErrorKind::WouldBlock);
    assert!(e.to_string().starts_with("still held after"), "{e}");
    fs4::FileExt::unlock(&held).unwrap();
    lock_waiting(&f, std::time::Duration::ZERO).unwrap();
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn marker_names_round_trip() {
    let t = Path::new("/x/autolabel/20261107-1");
    assert_eq!(marker_of(t), Path::new("/x/autolabel/20261107-1.busy"));
    assert_eq!(target_of(&marker_of(t)).unwrap(), t);
    assert_eq!(target_of(Path::new("/x/a.json")), None);
    assert_eq!(target_of(Path::new("/x/.busy")), None);
}

#[test]
fn a_held_marker_is_live_an_ended_one_is_gone_a_crashed_one_is_claimed() {
    let d = tmp("states");
    let work = d.join("job");
    std::fs::create_dir_all(&work).unwrap();
    assert!(matches!(probe(&work), State::Ended));
    let held = Busy::hold(&work);
    assert!(held.marker().is_file());
    // Another open file of the same marker (what another process does) sees it held.
    assert!(matches!(probe(&work), State::Live));
    drop(held);
    assert!(!marker_of(&work).exists());
    assert!(work.is_dir(), "an orderly end keeps what the job kept");
    assert!(matches!(probe(&work), State::Ended));

    // A crash: the marker stays, unlocked.
    std::fs::write(marker_of(&work), b"123\n").unwrap();
    let State::Crashed(claim) = probe(&work) else {
        panic!("a marker nobody holds is a crash")
    };
    // While claimed, nobody else gets it.
    assert!(matches!(probe(&work), State::Live));
    drop(claim);
    assert!(
        marker_of(&work).exists(),
        "an unfinished claim keeps the marker"
    );
    let State::Crashed(claim) = probe(&work) else {
        panic!("still crashed")
    };
    claim.finish();
    assert!(!marker_of(&work).exists());
    let _ = std::fs::remove_dir_all(&d);
}

/// A job that panics keeps its marker (unlocked) and its folder, even a staging one: the
/// sweep then sees a crash, never an orderly end that kept the folder on purpose.
#[test]
fn a_hold_dropped_by_a_panic_reads_as_crashed() {
    let d = tmp("panic");
    let work = d.join("job");
    let staging = d.join(".m.train-staging");
    let (w, s) = (work.clone(), staging.clone());
    let r = std::panic::catch_unwind(move || {
        let _busy = Busy::hold(&w);
        let _staging = Busy::hold(&s).remove_target_on_drop();
        std::fs::create_dir_all(w.join("sub")).unwrap();
        std::fs::create_dir_all(&s).unwrap();
        std::fs::write(w.join("sub/proposals.jsonl"), b"{}\n").unwrap();
        panic!("a bug in the job");
    });
    assert!(r.is_err());
    assert!(work.join("sub/proposals.jsonl").is_file(), "the work stays");
    assert!(staging.is_dir(), "a staging folder stays for the sweep");
    for t in [&work, &staging] {
        assert!(marker_of(t).is_file(), "the marker stays");
        let State::Crashed(claim) = probe(t) else {
            panic!("a panicked job's folder reads as crashed")
        };
        claim.finish();
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// `sub` made unwritable, so removing the folder above it fails; None when it still can be
/// written (root ignores the mode): the test then has nothing to check.
#[cfg(unix)]
fn lock_down(sub: &Path) -> Option<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(sub).unwrap();
    std::fs::write(sub.join("f_012345.jpg"), b"x").unwrap();
    std::fs::set_permissions(sub, std::fs::Permissions::from_mode(0o555)).unwrap();
    if std::fs::write(sub.join("probe"), b"x").is_ok() {
        eprintln!("skipped: permissions are not enforced for this user");
        return None;
    }
    Some(())
}

#[cfg(unix)]
fn unlock_down(sub: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(sub, std::fs::Permissions::from_mode(0o755));
}

/// A job done with its folder removes it and its marker; one whose removal fails keeps the
/// marker, unlocked, so the next sweep sees a crashed job and removes the folder.
#[test]
fn finish_removing_removes_the_folder_or_leaves_it_to_the_sweep() {
    let d = tmp("finish");
    let work = d.join("job");
    let busy = Busy::hold(&work);
    std::fs::create_dir_all(work.join("sub")).unwrap();
    std::fs::write(work.join("sub/proposals.jsonl"), b"{}\n").unwrap();
    assert!(busy.finish_removing());
    assert!(!work.exists());
    assert!(!marker_of(&work).exists());
    assert!(matches!(probe(&work), State::Ended));

    #[cfg(unix)]
    {
        let sub = work.join("candidates");
        let busy = Busy::hold(&work);
        if lock_down(&sub).is_some() {
            assert!(!busy.finish_removing(), "the removal failed");
            assert!(work.is_dir());
            assert!(marker_of(&work).is_file(), "the marker stays");
            let State::Crashed(claim) = probe(&work) else {
                panic!("a folder its job could not remove reads as crashed")
            };
            claim.finish();
        }
        unlock_down(&sub);
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// A staging folder that cannot be removed when its hold drops keeps its marker, unlocked.
#[cfg(unix)]
#[test]
fn a_staging_folder_that_cannot_be_removed_reads_as_crashed() {
    let d = tmp("staging-stuck");
    let staging = d.join(".m.train-staging");
    let sub = staging.join("sub");
    let held = Busy::hold(&staging).remove_target_on_drop();
    if lock_down(&sub).is_some() {
        drop(held);
        assert!(staging.is_dir());
        let State::Crashed(claim) = probe(&staging) else {
            panic!("a staging folder its job could not remove reads as crashed")
        };
        claim.finish();
    }
    unlock_down(&sub);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_staging_hold_removes_its_folder() {
    let d = tmp("staging");
    let staging = d.join(".m.train-staging");
    let held = Busy::hold(&staging).remove_target_on_drop();
    std::fs::create_dir_all(staging.join("sub")).unwrap();
    std::fs::write(staging.join("sub/x.onnx"), b"x").unwrap();
    drop(held);
    assert!(!staging.exists());
    assert!(!marker_of(&staging).exists());
    let _ = std::fs::remove_dir_all(&d);
}
