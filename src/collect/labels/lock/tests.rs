//! Tests of the label write lock ([`super`]): where its file lies, a held one, one that cannot work, a
//! folder that is gone, and what a save and a delete do then.

use super::super::tests::{add_a_box, laid_out_label_file};
use super::super::{LabelFile, revision, write_checked};
use super::*;

/// A lock another process holds for long is busy, not broken: the next write must wait for it
/// again. Treating a timeout as a failure ran every write of the next minute with no lock, and
/// lost writes on a slow disk.
#[test]
fn a_lock_that_stayed_held_is_not_given_up_on() {
    let (dir, path) = laid_out_label_file("busy-lock");
    std::fs::create_dir_all(&dir).unwrap();
    let held = std::fs::File::create(dir.join(".labels.lock")).unwrap();
    fs4::FileExt::try_lock(&held).unwrap();
    assert!(folder_lock(&path, Duration::from_millis(20)).is_none());
    let listed = |p: &Path| NO_FOLDER_LOCK.lock_recover().contains_key(&lock_path(p));
    assert!(!listed(&path), "a busy lock was given up on");
    fs4::FileExt::unlock(&held).unwrap();
    assert!(folder_lock(&path, Duration::from_secs(5)).is_some());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_lock_sits_at_the_dataset_root_whatever_the_day() {
    let root = Path::new("data").join("dataset");
    let label = root.join("ir/cam/2026-10-22/x.labels.json");
    assert_eq!(lock_path(&label), root.join(LOCK_FILE));
    let label = root.join("day/ir/2026-10-22/x.labels.json");
    assert_eq!(lock_path(&label), root.join(LOCK_FILE), "a camera named ir");
    // Outside the layout: beside the file.
    let flat = Path::new("some").join("where").join("x.labels.json");
    assert_eq!(
        lock_path(&flat),
        Path::new("some").join("where").join(LOCK_FILE)
    );
}

#[test]
fn a_save_goes_on_where_locks_fail_and_warns_once() {
    let (dir, path) = laid_out_label_file("no-lock");
    // Something at the lock's path that cannot be opened as a file.
    std::fs::create_dir(dir.join(LOCK_FILE)).unwrap();
    add_a_box(&path);
    add_a_box(&path);
    assert_eq!(read(&path).unwrap().unwrap().boxes.len(), 2);
    // The folder is remembered, so the warning above was the only one.
    assert!(!folder_lock_failed(&lock_path(&path)));
    let revision = revision(&path).unwrap();
    write_checked(&path, Some(&revision), |_| Ok(LabelFile::default())).unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

#[cfg(unix)]
#[test]
fn a_read_only_dataset_root_still_saves_in_a_writable_day_folder() {
    use std::os::unix::fs::PermissionsExt;
    let (dir, path) = laid_out_label_file("read-only-root");
    let mode = |m: u32| std::fs::Permissions::from_mode(m);
    std::fs::set_permissions(&dir, mode(0o555)).unwrap();
    let denied = std::fs::File::create(dir.join("probe")).is_err();
    add_a_box(&path);
    std::fs::set_permissions(&dir, mode(0o755)).unwrap();
    assert_eq!(read(&path).unwrap().unwrap().boxes.len(), 1);
    // Root writes anywhere: then the lock simply worked.
    if denied {
        assert!(!folder_lock_failed(&lock_path(&path)), "remembered");
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_lock_held_too_long_gives_way_to_the_save_and_comes_back() {
    let (dir, path) = laid_out_label_file("held");
    let lock = lock_path(&path);
    let held = std::fs::File::create(&lock).unwrap();
    fs4::FileExt::try_lock(&held).unwrap();
    let wait = Duration::from_millis(30);
    let start = Instant::now();
    assert!(folder_lock(&path, wait).is_none());
    assert!(start.elapsed() >= wait);
    // Only one long wait: the next write still tries the lock, for a moment.
    let start = Instant::now();
    assert!(folder_lock(&path, 2 * HELD_WAIT).is_none());
    assert!(start.elapsed() >= HELD_WAIT);
    assert!(start.elapsed() < 2 * HELD_WAIT);
    add_a_box(&path);
    // The holder gone, the lock works again, and the next long wait is a full one.
    fs4::FileExt::unlock(&held).unwrap();
    assert!(folder_lock(&path, wait).is_some());
    assert!(!LONG_HELD.lock().unwrap().contains(&lock));
    let _ = std::fs::remove_dir_all(dir);
}

/// D6: a delete whose lock stays held does not happen, and tells the saves nothing: their next wait
/// is still the long one.
#[test]
fn a_delete_gives_way_to_a_held_lock_and_leaves_the_saves_alone() {
    let (dir, path) = laid_out_label_file("held-delete");
    let lock = lock_path(&path);
    let held = std::fs::File::create(&lock).unwrap();
    fs4::FileExt::try_lock(&held).unwrap();
    let mut ran = false;
    assert_eq!(unless_protected(&path, || ran = true), Removal::Busy);
    assert!(!ran);
    assert!(!LONG_HELD.lock().unwrap().contains(&lock));
    assert!(!NO_FOLDER_LOCK.lock().unwrap().contains_key(&lock));
    // A thread asked to stop does not wait. It may wait behind another test ([`WRITE_LOCK`]), but not
    // every time.
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    crate::collect::bind_stop(Some(stop));
    let at_once = || {
        let start = Instant::now();
        assert_eq!(unless_protected(&path, || ()), Removal::Busy);
        start.elapsed() < DELETE_LOCK_WAIT
    };
    assert!((0..50).any(|_| at_once()));
    crate::collect::bind_stop(None);
    fs4::FileExt::unlock(&held).unwrap();
    assert_eq!(unless_protected(&path, || 7), Removal::Done(7));
    let _ = std::fs::remove_dir_all(dir);
}

/// A save that found no lock to be had leaves the lock untried for a while. A delete tries it all
/// the same: by now another process may hold it.
#[test]
fn a_delete_tries_the_lock_a_save_gave_up_on() {
    let (dir, path) = laid_out_label_file("retry-delete");
    let lock = lock_path(&path);
    assert!(folder_lock_failed(&lock));
    let held = std::fs::File::create(&lock).unwrap();
    fs4::FileExt::try_lock(&held).unwrap();
    assert_eq!(unless_protected(&path, || 7), Removal::Busy);
    fs4::FileExt::unlock(&held).unwrap();
    assert_eq!(unless_protected(&path, || 7), Removal::Done(7));
    let _ = std::fs::remove_dir_all(dir);
}

/// Windows says "not found" for every file of a share that is gone. That is no word on the label
/// file, so nothing is deleted while its folder cannot be looked at.
#[test]
fn nothing_is_deleted_in_a_folder_that_is_gone() {
    let (dir, path) = laid_out_label_file("gone-folder");
    assert_eq!(unless_protected(&path, || 7), Removal::Done(7));
    std::fs::remove_dir(path.parent().unwrap()).unwrap();
    assert_eq!(unless_protected(&path, || 7), Removal::Away);
    // The dataset folder too: no lock can be had, which says nothing of locks in that folder.
    std::fs::remove_dir_all(&dir).unwrap();
    let lock = lock_path(&path);
    let got = take_folder_lock(&lock, Duration::ZERO, || true);
    assert!(matches!(got, FolderLock::Away));
    assert_eq!(unless_protected(&path, || 7), Removal::Away);
    assert!(!NO_FOLDER_LOCK.lock_recover().contains_key(&lock));
}

/// `TrainLock`'s history: a child spawned at that moment shares the lock's open file until it
/// execs, so a lock released by closing alone can look held. Run without the guard's unlock,
/// this fails.
#[cfg(unix)]
#[test]
fn a_child_spawned_at_the_wrong_moment_does_not_keep_the_lock() {
    let (dir, path) = laid_out_label_file("fork");
    let stop = std::sync::atomic::AtomicBool::new(false);
    let mut held = 0;
    std::thread::scope(|s| {
        for _ in 0..3 {
            s.spawn(|| {
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let _ = std::process::Command::new("/bin/sh")
                        .args(["-c", "true"])
                        .status();
                }
            });
        }
        for _ in 0..5000 {
            let folder = folder_lock(&path, Duration::ZERO);
            let missed = folder.is_none();
            let _guard = WriteGuard {
                _folder: folder,
                _process: WRITE_LOCK.lock_recover(),
            };
            if missed {
                held += 1;
                // Back on the lock for the next round.
                NO_FOLDER_LOCK.lock().unwrap().remove(&lock_path(&path));
            }
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
    });
    assert_eq!(
        held, 0,
        "of 5000 locks taken at once, this many looked held"
    );
    let _ = std::fs::remove_dir_all(dir);
}
