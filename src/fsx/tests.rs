//! Tests of the file-system helpers ([`super`]): atomic writes, link or copy, rename retries, the
//! file-lock wait and safe names.

use super::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// N24: a link or copy onto an existing name is refused and leaves both files as they were,
/// above all when that name is a hard link to the source.
#[test]
fn a_link_or_copy_never_writes_over_what_is_there() {
    let dir = crate::test_dirs::TempDir::new("fsx-link");
    let (src, link, other) = (dir.join("src"), dir.join("link"), dir.join("other"));
    std::fs::write(&src, b"image").unwrap();
    std::fs::write(&other, b"other").unwrap();
    link_or_copy(&src, &link).unwrap();
    for place in [link_or_copy, copy_new] {
        for dst in [&link, &other, &src] {
            let e = place(&src, dst).unwrap_err();
            assert_eq!(e.kind(), std::io::ErrorKind::AlreadyExists);
        }
    }
    assert_eq!(std::fs::read(&src).unwrap(), b"image");
    assert_eq!(std::fs::read(&link).unwrap(), b"image");
    assert_eq!(std::fs::read(&other).unwrap(), b"other");
    // A copy is a file of its own; one that fails leaves nothing.
    let copy = dir.join("copy");
    copy_new(&src, &copy).unwrap();
    std::fs::write(&copy, b"changed").unwrap();
    assert_eq!(std::fs::read(&src).unwrap(), b"image");
    copy_new(&dir.join("gone"), &dir.join("new")).unwrap_err();
    assert!(!dir.join("new").exists());
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch() -> Scratch {
    let d = std::env::temp_dir().join(format!("bop_fsx_{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&d).unwrap();
    Scratch(d)
}

fn names(dir: &Path) -> Vec<String> {
    let mut n: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    n.sort();
    n
}

#[test]
fn temp_names_round_trip() {
    for target in ["c.json", "runs.json", "a.b.c", ".hidden", "x"] {
        let t = temp_path(&Path::new("/some/dir").join(target));
        assert_eq!(t.parent(), Some(Path::new("/some/dir")));
        let name = t.file_name().unwrap().to_str().unwrap();
        assert!(is_temp_name(name), "{name}");
        assert!(name.starts_with(&format!(".{target}.")), "{name}");
    }
    assert_ne!(temp_path(Path::new("a")), temp_path(Path::new("a")));
    assert_eq!(temp_path(Path::new("bare")).parent(), Some(Path::new(".")));
    let id = "0123456789abcdef0123456789ABCDEF";
    assert!(is_temp_name(&format!(".c.json.{id}.tmp")));
    for other in [
        "c.json.tmp",
        ".c.json.tmp",
        &format!("..{id}.tmp"),
        &format!(".c.{id}"),
        &format!("c.{id}.tmp"),
        ".c.0123.tmp",
        &format!(".c.{}.tmp", "g".repeat(32)),
        &format!(".c.{id}0.tmp"),
        ".token.12345678-1234-1234-1234-123456789abc.tmp",
        ".c.json.123.4.tmp",
        ".c.tmp-1-2",
    ] {
        assert!(!is_temp_name(other), "{other}");
    }
}

#[test]
fn writes_and_leaves_no_temp_file() {
    let s = scratch();
    let p = s.0.join("a.json");
    write_atomic(&p, b"one").unwrap();
    assert_eq!(std::fs::read(&p).unwrap(), b"one");
    write_atomic(&p, b"two, longer").unwrap();
    assert_eq!(std::fs::read(&p).unwrap(), b"two, longer");
    assert_eq!(names(&s.0), ["a.json"]);
}

#[test]
fn a_failed_rename_leaves_no_temp_file() {
    let s = scratch();
    // The target is a non-empty folder: the rename fails.
    let target = s.0.join("sub");
    std::fs::create_dir_all(target.join("x")).unwrap();
    let e = write_atomic_with(&target, b"x", &Options::default()).unwrap_err();
    assert_eq!(e.step, Step::Rename);
    assert!(!e.temp.exists());
    assert_eq!(names(&s.0), ["sub"]);
    assert!(write_atomic(&target, b"x").is_err());
    assert_eq!(names(&s.0), ["sub"]);
}

#[test]
fn a_failed_prepare_leaves_the_old_file_and_no_temp_file() {
    let s = scratch();
    let p = s.0.join("a");
    std::fs::write(&p, "old").unwrap();
    let refuse = |_: &Path| -> std::io::Result<()> { Err(std::io::Error::other("no")) };
    let opts = Options {
        before_rename: Some(&refuse),
        ..Options::default()
    };
    let e = write_atomic_with(&p, b"new", &opts).unwrap_err();
    assert_eq!(e.step, Step::Prepare);
    assert_eq!(e.to_string(), "no");
    assert_eq!(std::fs::read_to_string(&p).unwrap(), "old");
    assert_eq!(names(&s.0), ["a"]);
    // The hook sees the complete temporary file.
    let seen = std::sync::Mutex::new(Vec::new());
    let look = |t: &Path| -> std::io::Result<()> {
        seen.lock().unwrap().push(std::fs::read(t)?);
        Ok(())
    };
    let opts = Options {
        before_rename: Some(&look),
        ..Options::default()
    };
    write_atomic_with(&p, b"new", &opts).unwrap();
    assert_eq!(*seen.lock().unwrap(), [b"new".to_vec()]);
}

#[test]
fn a_missing_folder_is_created_only_when_asked() {
    let s = scratch();
    let p = s.0.join("x").join("y").join("f");
    let e = write_atomic_with(&p, b"1", &Options::default()).unwrap_err();
    assert_eq!(e.step, Step::Create);
    assert!(!s.0.join("x").exists());
    let opts = Options {
        create_parent: true,
        ..Options::default()
    };
    write_atomic_with(&p, b"1", &opts).unwrap();
    assert_eq!(std::fs::read(&p).unwrap(), b"1");
}

#[cfg(unix)]
#[test]
fn the_targets_mode_is_kept() {
    use std::os::unix::fs::PermissionsExt;
    let s = scratch();
    let p = s.0.join("c.json");
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o7777;
    for m in [0o640, 0o600, 0o644, 0o400] {
        std::fs::write(&p, "old").unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(m)).unwrap();
        write_atomic(&p, b"new").unwrap();
        assert_eq!(mode(&p), m, "{m:o}");
        assert_eq!(std::fs::read(&p).unwrap(), b"new");
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::remove_file(&p).unwrap();
    }
    // Special bits are never copied.
    std::fs::write(&p, "old").unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o1640)).unwrap();
    write_atomic(&p, b"new").unwrap();
    assert_eq!(mode(&p), 0o640);
}

#[cfg(unix)]
#[test]
fn a_private_file_is_0600_from_its_first_byte() {
    use std::os::unix::fs::PermissionsExt;
    let s = scratch();
    let p = s.0.join("secret");
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    let seen = std::sync::Mutex::new(None);
    let look = |t: &Path| -> std::io::Result<()> {
        *seen.lock().unwrap() = Some(mode(t));
        Ok(())
    };
    let opts = Options {
        private: true,
        before_rename: Some(&look),
        ..Options::default()
    };
    write_atomic_with(&p, b"s3cret", &opts).unwrap();
    assert_eq!(mode(&p), 0o600);
    assert_eq!(*seen.lock().unwrap(), Some(0o600));
    // A wider existing file does not widen the new one.
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
    write_atomic_with(&p, b"s3cret2", &opts).unwrap();
    assert_eq!(mode(&p), 0o600);
    assert_eq!(names(&s.0), ["secret"]);
}

/// Two writers of different sizes, 200 writes each, and a reader: every read is one whole
/// input, never a mix, and no temporary file stays.
#[test]
fn concurrent_writers_never_mix() {
    let s = scratch();
    let p = Arc::new(s.0.join("shared.json"));
    let inputs: Arc<Vec<Vec<u8>>> = Arc::new(vec![
        format!("[{}]", vec!["1"; 3000].join(",")).into_bytes(),
        format!("[{}]", vec!["22"; 50].join(",")).into_bytes(),
    ]);
    write_atomic(&p, inputs.first().unwrap()).unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let reader = {
        let (p, inputs, done) = (p.clone(), inputs.clone(), done.clone());
        std::thread::spawn(move || {
            let mut reads = 0u32;
            loop {
                let last = done.load(Ordering::Relaxed);
                match std::fs::read(&*p) {
                    Ok(got) => {
                        assert!(inputs.contains(&got), "a mixed file of {} bytes", got.len());
                        let _: serde_json::Value = serde_json::from_slice(&got).unwrap();
                        reads += 1;
                    }
                    // Windows refuses an open while a rename replaces the file.
                    Err(e) if cfg!(windows) && e.kind() == std::io::ErrorKind::PermissionDenied => {
                    }
                    Err(e) => panic!("{e}"),
                }
                if last {
                    break reads;
                }
            }
        })
    };
    let writers: Vec<_> = (0..2)
        .map(|i| {
            let (p, inputs) = (p.clone(), inputs.clone());
            std::thread::spawn(move || {
                // A reader or the other writer can hold the target for a moment on Windows.
                let opts = Options {
                    rename_attempts: RENAME_ATTEMPTS,
                    rename_pause: Duration::from_millis(1),
                    ..Options::default()
                };
                for _ in 0..200 {
                    write_atomic_with(&p, inputs.get(i).unwrap(), &opts).unwrap();
                }
            })
        })
        .collect();
    for w in writers {
        w.join().unwrap();
    }
    done.store(true, Ordering::Relaxed);
    let reads = reader.join().unwrap();
    assert!(cfg!(windows) || reads > 0);
    assert!(inputs.contains(&std::fs::read(&*p).unwrap()));
    assert_eq!(names(&s.0), ["shared.json"]);
}

#[test]
fn rename_retrying_retries_only_sharing_violations() {
    let s = scratch();
    let started = Instant::now();
    let e = rename_retrying(
        &s.0.join("missing"),
        &s.0.join("b"),
        20,
        Duration::from_millis(50),
    )
    .unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::NotFound);
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "not retried"
    );
    let err = |code| std::io::Error::from_raw_os_error(code);
    assert_eq!(is_sharing_violation(&err(32)), cfg!(windows));
    assert_eq!(is_sharing_violation(&err(5)), cfg!(windows));
    assert!(!is_sharing_violation(&std::io::Error::other("x")));
}

fn lock_file(dir: &Path) -> std::fs::File {
    std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join(".lock"))
        .unwrap()
}

#[test]
fn lock_wait_takes_a_free_lock_at_once() {
    let s = scratch();
    let f = lock_file(&s.0);
    let started = Instant::now();
    let far = Instant::now() + Duration::from_secs(60);
    assert!(lock_wait(&f, LockKind::Exclusive, far, Duration::from_secs(10)).unwrap());
    assert!(started.elapsed() < Duration::from_secs(5));
    // Held: another handle cannot have it, shared or exclusive.
    let other = lock_file(&s.0);
    for kind in [LockKind::Shared, LockKind::Exclusive] {
        assert!(!lock_wait(&other, kind, Instant::now(), Duration::ZERO).unwrap());
    }
    fs4::FileExt::unlock(&f).unwrap();
    // Shared locks share.
    assert!(lock_wait(&f, LockKind::Shared, Instant::now(), Duration::ZERO).unwrap());
    assert!(lock_wait(&other, LockKind::Shared, Instant::now(), Duration::ZERO).unwrap());
}

#[test]
fn lock_wait_times_out_while_held() {
    let s = scratch();
    let held = lock_file(&s.0);
    fs4::FileExt::try_lock(&held).unwrap();
    let f = lock_file(&s.0);
    let started = Instant::now();
    let deadline = started + Duration::from_millis(80);
    assert!(!lock_wait(&f, LockKind::Exclusive, deadline, Duration::from_millis(5)).unwrap());
    assert!(started.elapsed() >= Duration::from_millis(80));
    let w = lock_wait_with(
        &f,
        LockKind::Shared,
        deadline_after(Duration::ZERO),
        Pauses::fixed(Duration::ZERO),
        || true,
    )
    .unwrap();
    assert_eq!(w, Waited::TimedOut);
}

#[test]
fn lock_wait_gets_a_lock_released_meanwhile() {
    let s = scratch();
    let held = lock_file(&s.0);
    fs4::FileExt::try_lock(&held).unwrap();
    let release = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        fs4::FileExt::unlock(&held).unwrap();
    });
    let f = lock_file(&s.0);
    let mut asked = 0;
    let w = lock_wait_with(
        &f,
        LockKind::Exclusive,
        deadline_after(Duration::from_secs(30)),
        Pauses::doubling(Duration::from_micros(100), Duration::from_millis(5)),
        || {
            asked += 1;
            true
        },
    )
    .unwrap();
    assert_eq!(w, Waited::Held);
    assert!(asked > 1, "{asked}");
    release.join().unwrap();
}

#[test]
fn lock_wait_stops_when_asked() {
    let s = scratch();
    let held = lock_file(&s.0);
    fs4::FileExt::try_lock(&held).unwrap();
    let f = lock_file(&s.0);
    let mut asked = 0;
    let w = lock_wait_with(
        &f,
        LockKind::Exclusive,
        None,
        Pauses::fixed(Duration::from_millis(1)),
        || {
            asked += 1;
            asked < 3
        },
    )
    .unwrap();
    assert_eq!(w, Waited::Stopped);
    assert_eq!(asked, 3);
}

#[test]
fn pauses_double_up_to_their_ceiling() {
    let mut p = Pauses::doubling(Duration::from_millis(1), Duration::from_millis(5));
    let got: Vec<u128> = (0..5).map(|_| p.take().as_millis()).collect();
    assert_eq!(got, [1, 2, 4, 5, 5]);
    let mut p = Pauses::fixed(Duration::from_millis(3));
    assert_eq!(
        (p.take(), p.take()),
        (Duration::from_millis(3), Duration::from_millis(3))
    );
    let mut p = Pauses::doubling(Duration::from_secs(9), Duration::from_secs(1));
    assert_eq!(p.take(), Duration::from_secs(1));
    assert!(deadline_after(Duration::MAX).is_none());
}

/// The cases image.rs's `safe_stem` relied on (moved here with the rule).
#[test]
fn windows_reserved_names() {
    for bad in [
        "CON",
        "con",
        "Nul",
        "Nul.png",
        "aux",
        "PRN.x.jpg",
        "COM1",
        "lpt9",
        "COM0",
        "con.",
        "con..jpg",
        "LPT0.txt",
    ] {
        assert!(is_windows_reserved(bad), "{bad:?}");
    }
    for ok in [
        "CONSOLE", "COM10", "LPTX", "con_od", "NULL", "", "x.con", "COM", "cam1", "acon",
    ] {
        assert!(!is_windows_reserved(ok), "{ok:?}");
    }
}

const SHORT: Duration = Duration::from_millis(30);

/// [`take_lock`] on `path` with a short pause, never asked to stop.
fn take(path: &Path, wait: Duration) -> FileLock {
    take_lock(path, wait, Pauses::fixed(Duration::from_millis(1)), || true)
}

#[test]
fn a_lock_file_is_made_held_and_released() {
    let s = scratch();
    let path = s.0.join(".lock");
    let first = take(&path, Duration::ZERO);
    assert!(matches!(first, FileLock::Held(_)), "{first:?}");
    assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
    let started = Instant::now();
    assert!(matches!(take(&path, SHORT), FileLock::Busy));
    assert!(started.elapsed() >= SHORT);
    // A caller that says stop does not wait for the deadline.
    let far = Duration::from_secs(60);
    let stopped = take_lock(&path, far, Pauses::fixed(SHORT), || false);
    assert!(matches!(stopped, FileLock::Busy));
    drop(first);
    assert!(matches!(take(&path, Duration::ZERO), FileLock::Held(_)));
    assert!(path.is_file(), "never deleted");
}

#[test]
fn a_lock_file_that_cannot_work_says_why() {
    let s = scratch();
    let none = take(&s.0.join("none").join(".lock"), SHORT);
    let FileLock::Broken(why) = none else {
        panic!("{none:?}");
    };
    assert!(why.no_folder(), "{why}");
    assert!(!s.0.join("none").exists(), "its folder is never made");
    // A folder in its place.
    std::fs::create_dir(s.0.join(".lock")).unwrap();
    let FileLock::Broken(why) = take(&s.0.join(".lock"), SHORT) else {
        panic!("a folder was locked");
    };
    assert!(why.to_string().starts_with("cannot be "), "{why}");
    assert!(!why.no_folder(), "{why}");
}

/// "Not found" in a folder that is there (a link to a drive that is gone; a share that hides lock files)
/// means that locks do not work there.
#[cfg(unix)]
#[test]
fn a_lock_file_not_found_in_a_folder_that_is_there_cannot_work() {
    let s = scratch();
    let path = s.0.join(".lock");
    std::os::unix::fs::symlink(s.0.join("none").join(".lock"), &path).unwrap();
    let FileLock::Broken(why) = take(&path, SHORT) else {
        panic!("a link to nowhere was locked");
    };
    assert!(!why.no_folder(), "{why}");
}

/// Another account's lock file (root made it) can only be read: that handle locks as well.
#[cfg(unix)]
#[test]
fn a_lock_file_it_may_only_read_locks_through_a_read_handle() {
    use std::os::unix::fs::PermissionsExt;
    let s = scratch();
    let path = s.0.join(".lock");
    std::fs::write(&path, b"").unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o444)).unwrap();
    let held = take(&path, Duration::ZERO);
    assert!(matches!(held, FileLock::Held(_)), "{held:?}");
    assert!(matches!(take(&path, SHORT), FileLock::Busy));
}
