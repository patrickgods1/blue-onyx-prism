//! Tests of the benchmark breadcrumb ([`super`]): what is left by a run that ended, never ended or
//! was busy at a stop, and a second run beside the first.

use super::*;

fn tmp() -> PathBuf {
    let d = std::env::temp_dir().join(format!("bop-crumb-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn a_run_that_ends_leaves_nothing() {
    let root = tmp();
    let trail = Trail::new(&root);
    assert!(!path_in(&root).exists(), "nothing before a device starts");
    trail.note("ort:cuda:0", "m");
    trail.note("openvino:gpu.0", "m");
    let crumb = trail.recorded();
    assert_eq!(
        (crumb.device.as_str(), crumb.model.as_str()),
        ("openvino:gpu.0", "m"),
        "the last device"
    );
    assert!(chrono::DateTime::parse_from_rfc3339(&crumb.time).is_ok());
    drop(trail);
    assert!(!path_in(&root).exists());
    std::fs::remove_dir_all(&root).ok();
}

/// What a hard hang leaves: the file, unlocked once the process is gone (here: forgotten
/// without the `Drop`, its handle closed).
#[test]
fn a_run_that_never_ended_is_left_behind_and_a_live_one_is_not() {
    let root = tmp();
    let trail = Trail::new(&root);
    trail.note("ort:directml:1", "IPcam-general");
    assert_eq!(left_behind(&root), None, "a live run holds it");
    clear(&root);
    assert!(path_in(&root).exists(), "clear leaves a live run's file");

    let TrailState::Open(file, _) =
        std::mem::replace(&mut *trail.state.lock_recover(), TrailState::Off)
    else {
        panic!("the trail holds the file");
    };
    drop(file);
    drop(trail);
    let crumb = left_behind(&root).expect("left behind");
    assert_eq!(crumb.stopped_at, None);
    assert_eq!(crumb.crumb.device, "ort:directml:1");
    let text = crumb.message();
    assert!(
        text.contains("IPcam-general") && text.contains("ort:directml:1"),
        "{text}"
    );
    assert!(text.contains("cannot tell why"), "{text}");
    clear(&root);
    assert_eq!(left_behind(&root), None);
    assert!(!path_in(&root).exists());
    std::fs::remove_dir_all(&root).ok();
}

/// A run the service gave up on at a planned stop keeps its breadcrumb, which then says the
/// service stopped while the device was busy (and still names the device).
#[test]
fn a_run_left_busy_at_a_stop_is_reported_as_such() {
    let root = tmp();
    let trail = Trail::new(&root);
    assert_eq!(trail.mark_stopped(), None, "no step yet");
    trail.note("openvino:gpu.0", "rtdetr");
    let (device, model, _) = trail.mark_stopped().expect("a step was running");
    assert_eq!(
        (device.as_str(), model.as_str()),
        ("openvino:gpu.0", "rtdetr")
    );
    let left = trail.recorded_left();
    assert!(
        left.stopped_at.is_some() && left.busy_s.is_some(),
        "{left:?}"
    );
    // The process exits with the run still busy: the file stays, unlocked.
    let TrailState::Open(file, _) =
        std::mem::replace(&mut *trail.state.lock_recover(), TrailState::Off)
    else {
        panic!("the trail holds the file");
    };
    drop(file);
    drop(trail);
    let left = left_behind(&root).expect("kept");
    let text = left.message();
    assert!(text.contains("the service was stopped at"), "{text}");
    assert!(text.contains("rtdetr on openvino:gpu.0"), "{text}");
    assert!(text.contains("leave openvino:gpu.0 out"), "{text}");
    assert!(!text.contains("cannot tell why"), "{text}");
    // An older file (no stop note) still reads.
    clear(&root);
    std::fs::write(
        path_in(&root),
        br#"{"device":"ort:cpu","model":"m","time":"2026-11-06T10:00:00Z"}"#,
    )
    .unwrap();
    let left = left_behind(&root).expect("read");
    assert!(left.stopped_at.is_none() && left.message().contains("cannot tell why"));
    // A run that ends after the mark, with the process alive, still removes it.
    clear(&root);
    let trail = Trail::new(&root);
    trail.note("ort:cpu", "m");
    trail.mark_stopped();
    drop(trail);
    assert!(!path_in(&root).exists());
    std::fs::remove_dir_all(&root).ok();
}

/// While a run saves its results it is on no device: a stop then must not call the last one hung,
/// nor the next start report it, and the file is still this run's.
#[test]
fn a_run_between_two_devices_names_none() {
    let root = crate::test_dirs::TempDir::new("crumb-between");
    let trail = Trail::new(&root);
    trail.step_done();
    assert!(!path_in(&root).exists(), "nothing to end yet");
    trail.note("openvino:gpu.0", "rtdetr");
    trail.step_done();
    assert_eq!(trail.mark_stopped(), None);
    let second = Trail::new(&root);
    second.note("ort:cpu", "other");
    assert!(second.mark_stopped().is_none(), "the first one holds it");
    trail.note("ort:cpu", "m");
    assert_eq!(trail.recorded().model, "m", "the next device is on record");
    trail.step_done();
    // The process goes away while it saves.
    let TrailState::Open(file, _) =
        std::mem::replace(&mut *trail.state.lock_recover(), TrailState::Off)
    else {
        panic!("the trail holds the file");
    };
    drop(file);
    assert_eq!(left_behind(&root), None);
}

#[test]
fn a_second_run_stays_off_the_file_of_the_first() {
    let root = tmp();
    let first = Trail::new(&root);
    first.note("ort:cpu", "a");
    let second = Trail::new(&root);
    second.note("openvino:cpu", "b");
    assert_eq!(first.recorded().model, "a");
    drop(second);
    assert!(path_in(&root).exists(), "the second one removes nothing");
    drop(first);
    assert!(!path_in(&root).exists());
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn a_file_nobody_can_read_is_dropped_and_a_missing_folder_is_no_error() {
    let root = tmp();
    std::fs::write(path_in(&root), b"not json").unwrap();
    assert_eq!(left_behind(&root), None);
    assert!(!path_in(&root).exists());
    let trail = Trail::new(&root.join("gone"));
    trail.note("ort:cpu", "m");
    drop(trail);
    std::fs::remove_dir_all(&root).ok();
}

/// A probe (a page load's `clear` / `left_behind`) holding the lock for a moment while a run
/// starts: the run waits and still writes its breadcrumb.
#[test]
fn a_run_starting_during_a_probe_still_writes() {
    let root = tmp();
    let probe = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path_in(&root))
        .unwrap();
    probe.try_lock().unwrap();
    let trail = Trail::new(&root);
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(60));
            drop(probe);
        });
        trail.note("ort:cpu", "m");
    });
    assert_eq!(trail.recorded().device, "ort:cpu");
    drop(trail);
    std::fs::remove_dir_all(&root).ok();
}

/// A probe removed the file between the run's open and its lock: the run must not keep
/// writing to the unlinked file; it opens the path again.
#[test]
fn a_path_removed_between_open_and_lock_is_opened_again() {
    let root = tmp();
    let trail = Trail::new(&root);
    let first = std::cell::Cell::new(true);
    let mut file = trail
        .open_with(&|p| {
            if first.replace(false) {
                std::fs::remove_file(p).unwrap();
            }
        })
        .unwrap()
        .expect("locked");
    // Checked through the path, not through `fsx::names_file`: what the run writes must be what
    // a later start reads. Read once the handle is closed: on Windows its lock is mandatory,
    // so a read beside it fails.
    std::io::Write::write_all(&mut file, b"written by the run").unwrap();
    drop(file);
    assert_eq!(
        std::fs::read(path_in(&root)).ok().as_deref(),
        Some(&b"written by the run"[..]),
        "the run holds a file the path no longer names"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// `clear` removes the file under its lock: after it, a run can open a fresh one.
#[test]
fn clear_and_left_behind_remove_what_they_report() {
    let root = tmp();
    std::fs::write(
        path_in(&root),
        br#"{"device":"ort:cpu","model":"m","time":"2026-11-06T10:00:00Z"}"#,
    )
    .unwrap();
    assert!(left_behind(&root).is_some());
    clear(&root);
    assert!(!path_in(&root).exists());
    let trail = Trail::new(&root);
    trail.note("ort:cpu", "m");
    assert_eq!(trail.recorded().model, "m");
    drop(trail);
    std::fs::remove_dir_all(&root).ok();
}
