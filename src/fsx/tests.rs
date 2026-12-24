//! Tests of the file-system helpers ([`super`]): atomic writes, link or copy, rename retries, the
//! file-lock wait and safe names.

use super::*;
use std::cell::Cell;
#[cfg(unix)]
use std::cell::RefCell;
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

/// The real system with short pauses: on Windows a reader or the other writer can hold the target
/// for a moment, many times in 400 writes.
struct Hasty;

impl System for Hasty {
    fn sleep(&self, _pause: Duration) {
        std::thread::sleep(Duration::from_millis(1));
    }
    fn used_up(&self) -> &UsedUp {
        Real.used_up()
    }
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
                for _ in 0..200 {
                    write_on(&Hasty, &p, inputs.get(i).unwrap(), &Options::default()).unwrap();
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

/// The code [`Fake`] refuses a rename with as in use: ERROR_SHARING_VIOLATION.
const IN_USE: i32 = 32;

/// A system whose renames and chmods answer as a test says; its clock moves only by the pauses and
/// by [`Fake::pass`].
struct Fake {
    /// The next renames that fail, and their error code.
    refuse: Cell<(u32, i32)>,
    /// The error code of every chmod (None: it works).
    #[cfg(unix)]
    chmod: Option<i32>,
    #[cfg(unix)]
    chmods: RefCell<Vec<u32>>,
    renames: Cell<u32>,
    start: Instant,
    clock: Cell<Duration>,
    used_up: UsedUp,
}

impl Fake {
    fn new() -> Self {
        Self {
            refuse: Cell::new((0, 0)),
            #[cfg(unix)]
            chmod: None,
            #[cfg(unix)]
            chmods: RefCell::new(Vec::new()),
            renames: Cell::new(0),
            start: Instant::now(),
            clock: Cell::new(Duration::ZERO),
            used_up: UsedUp::new(),
        }
    }

    fn pass(&self, time: Duration) {
        self.clock.set(self.clock.get() + time);
    }

    /// Write `path` while its next `refused` renames fail with `code`: whether it worked, how often
    /// the rename was tried and how long the write waited.
    fn write(&self, path: &Path, refused: u32, code: i32) -> (bool, u32, Duration) {
        self.refuse.set((refused, code));
        self.renames.set(0);
        let before = self.clock.get();
        let r = write_on(self, path, b"new", &Options::default());
        if let Err(e) = &r {
            assert_eq!(e.step, Step::Rename, "{e}");
            assert_eq!(
                e.source.raw_os_error(),
                Some(code),
                "the system's own error"
            );
            assert!(!e.temp.exists());
        }
        (r.is_ok(), self.renames.get(), self.clock.get() - before)
    }
}

impl System for Fake {
    fn rename(&self, from: &Path, to: &Path) -> std::io::Result<()> {
        self.renames.set(self.renames.get() + 1);
        let (left, code) = self.refuse.get();
        if left > 0 {
            self.refuse.set((left - 1, code));
            return Err(std::io::Error::from_raw_os_error(code));
        }
        std::fs::rename(from, to)
    }
    fn in_use(&self, e: &std::io::Error) -> bool {
        e.raw_os_error() == Some(IN_USE)
    }
    #[cfg(unix)]
    fn set_mode(&self, f: &std::fs::File, mode: u32) -> std::io::Result<()> {
        self.chmods.borrow_mut().push(mode);
        match self.chmod {
            Some(code) => Err(std::io::Error::from_raw_os_error(code)),
            None => Real.set_mode(f, mode),
        }
    }
    fn sleep(&self, pause: Duration) {
        self.pass(pause);
    }
    fn now(&self) -> Instant {
        self.start + self.clock.get()
    }
    fn used_up(&self) -> &UsedUp {
        &self.used_up
    }
}

/// What [`Fake::write`] says of a write that waited in vain, and of one that tried once.
const WAITED: (bool, u32, Duration) = (false, RENAME_ATTEMPTS, Duration::from_millis(950));
const TRIED_ONCE: (bool, u32, Duration) = (false, 1, Duration::ZERO);

/// D4: a write with the default options waits for a program that holds the file for a moment.
#[test]
fn a_write_waits_for_a_file_in_use() {
    let s = scratch();
    let p = s.0.join("a.json");
    std::fs::write(&p, "old").unwrap();
    let sys = Fake::new();
    assert_eq!(sys.write(&p, 3, IN_USE), (true, 4, RENAME_PAUSE * 3));
    assert_eq!(std::fs::read(&p).unwrap(), b"new");
    // The last attempt counts too.
    let last = RENAME_ATTEMPTS - 1;
    assert_eq!(sys.write(&p, last, IN_USE), (true, last + 1, WAITED.2));
    // Held for longer: the write fails, the old file stays.
    std::fs::write(&p, "old").unwrap();
    assert_eq!(sys.write(&p, u32::MAX, IN_USE), WAITED);
    assert_eq!(std::fs::read(&p).unwrap(), b"old");
    assert_eq!(names(&s.0), ["a.json"]);
}

#[test]
fn a_write_never_retries_another_error() {
    let s = scratch();
    let p = s.0.join("a.json");
    let sys = Fake::new();
    // More often than the limit: such errors do not count as waited in vain either.
    for _ in 0..=USED_UP_LIMIT {
        assert_eq!(sys.write(&p, u32::MAX, 28), TRIED_ONCE);
    }
    assert_eq!(sys.write(&p, 1, IN_USE), (true, 2, RENAME_PAUSE));
}

/// Windows refuses to replace a read-only file or a folder with the code of a file in use.
#[test]
fn a_write_never_waits_for_a_read_only_file_or_a_folder() {
    let s = scratch();
    let (file, folder) = (s.0.join("read-only"), s.0.join("folder"));
    std::fs::write(&file, "old").unwrap();
    std::fs::create_dir(&folder).unwrap();
    let writable = std::fs::metadata(&file).unwrap().permissions();
    let mut read_only = writable.clone();
    read_only.set_readonly(true);
    std::fs::set_permissions(&file, read_only).unwrap();
    let sys = Fake::new();
    for _ in 0..=USED_UP_LIMIT {
        assert_eq!(sys.write(&file, u32::MAX, IN_USE), TRIED_ONCE);
        assert_eq!(sys.write(&folder, u32::MAX, IN_USE), TRIED_ONCE);
    }
    // They say nothing about the other files of the folder.
    assert_eq!(sys.write(&s.0.join("b"), u32::MAX, IN_USE), WAITED);
    std::fs::set_permissions(&file, writable).unwrap();
}

/// A folder that refuses for good costs a job over many files a few waits, not one per file.
#[test]
fn after_a_few_waits_in_vain_a_folder_is_tried_once_until_a_write_succeeds() {
    let s = scratch();
    let file = |n: u32| s.0.join(format!("{n}.json"));
    let sys = Fake::new();
    // A success in between starts the count again.
    for n in 1..USED_UP_LIMIT {
        assert_eq!(sys.write(&file(n), u32::MAX, IN_USE), WAITED, "{n}");
    }
    assert_eq!(sys.write(&file(0), 0, IN_USE), (true, 1, Duration::ZERO));
    for n in 0..USED_UP_LIMIT {
        assert_eq!(sys.write(&file(n), u32::MAX, IN_USE), WAITED, "{n}");
    }
    for n in 0..20 {
        assert_eq!(sys.write(&file(n), u32::MAX, IN_USE), TRIED_ONCE, "{n}");
    }
    // Another folder keeps its waits, and a write there changes nothing here.
    let other = s.0.join("other");
    std::fs::create_dir(&other).unwrap();
    let there = other.join("a");
    assert_eq!(sys.write(&there, 1, IN_USE), (true, 2, RENAME_PAUSE));
    assert_eq!(sys.write(&file(1), 1, IN_USE), TRIED_ONCE);
    // A write that succeeds at its one try ends it.
    assert_eq!(sys.write(&file(1), 0, IN_USE), (true, 1, Duration::ZERO));
    assert_eq!(sys.write(&file(1), 1, IN_USE), (true, 2, RENAME_PAUSE));
}

#[test]
fn a_folder_that_waited_in_vain_waits_again_after_a_rest() {
    let s = scratch();
    let p = s.0.join("a.json");
    let sys = Fake::new();
    for _ in 0..USED_UP_LIMIT {
        assert_eq!(sys.write(&p, u32::MAX, IN_USE), WAITED);
    }
    // Writes that try once do not make the rest longer.
    sys.pass(USED_UP_REST / 2);
    assert_eq!(sys.write(&p, u32::MAX, IN_USE), TRIED_ONCE);
    sys.pass(USED_UP_REST / 2 - Duration::from_millis(1));
    assert_eq!(sys.write(&p, u32::MAX, IN_USE), TRIED_ONCE);
    sys.pass(Duration::from_millis(1));
    for _ in 0..USED_UP_LIMIT {
        assert_eq!(sys.write(&p, u32::MAX, IN_USE), WAITED);
    }
    assert_eq!(sys.write(&p, u32::MAX, IN_USE), TRIED_ONCE);
    // Folders whose rest is over are forgotten when another one is noted.
    sys.pass(USED_UP_REST);
    let other = s.0.join("other");
    std::fs::create_dir(&other).unwrap();
    assert_eq!(sys.write(&other.join("a"), u32::MAX, IN_USE), WAITED);
    assert_eq!(sys.used_up.folders().keys().collect::<Vec<_>>(), [&other]);
}

/// D4 on the real system: a scanner holds the target open without sharing it.
#[cfg(windows)]
#[test]
fn a_write_waits_for_a_real_program_holding_the_file() {
    use std::os::windows::fs::OpenOptionsExt;
    let s = scratch();
    let p = s.0.join("a.json");
    std::fs::write(&p, "old").unwrap();
    let held = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(0)
        .open(&p)
        .unwrap();
    let release = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        drop(held);
    });
    write_atomic(&p, b"new").unwrap();
    release.join().unwrap();
    assert_eq!(std::fs::read(&p).unwrap(), b"new");
}

/// D5: some mounts refuse every chmod. A file that gets the target's mode anyway needs none.
#[cfg(unix)]
#[test]
fn equal_modes_need_no_chmod() {
    use std::os::unix::fs::PermissionsExt;
    let s = scratch();
    let p = s.0.join("a.json");
    let mut sys = Fake::new();
    sys.chmod = Some(1);
    // Made by the same account in the same folder: the mode every new file gets there.
    for text in [&b"one"[..], b"two", b"three"] {
        write_on(&sys, &p, text, &Options::default()).unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), text);
    }
    assert!(sys.chmods.borrow().is_empty());
    // Another mode does need one: refused, the write fails and the old file stays as it was.
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o400)).unwrap();
    let e = write_on(&sys, &p, b"four", &Options::default()).unwrap_err();
    assert_eq!((e.step, e.source.raw_os_error()), (Step::Create, Some(1)));
    assert_eq!(*sys.chmods.borrow(), [0o400]);
    assert_eq!(std::fs::read(&p).unwrap(), b"three");
    assert_eq!(names(&s.0), ["a.json"]);
    // Where it works, the new file has the mode.
    sys.chmod = None;
    write_on(&sys, &p, b"four", &Options::default()).unwrap();
    let mode = std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o400);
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
