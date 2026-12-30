//! Tests of the image writer thread ([`super`]): its queue, flush, warnings, the free space floor
//! and pruning.

use super::*;

fn job(dir: &std::path::Path) -> SaveJob {
    SaveJob {
        model: "m".into(),
        dir: dir.to_path_buf(),
        image_name: "cam1.jpg".into(),
        img: super::super::frames::Kept::unaccounted(RgbImage {
            width: 8,
            height: 8,
            rgb: vec![100; 8 * 8 * 3],
        }),
        predictions: Vec::new(),
        save_ref: false,
        upload: None,
        max_mb: 0,
        max_age_days: 0,
        data_root: dir.parent().unwrap_or(dir).join("data-root"),
    }
}

/// [`job`] for the image `name`.
fn named(dir: &std::path::Path, name: &str) -> SaveJob {
    SaveJob {
        image_name: name.into(),
        ..job(dir)
    }
}

/// A budget on a drive with plenty of room.
fn roomy() -> Budget {
    Budget::with_free(Box::new(|_| Some(u64::MAX)))
}

/// A full queue drops the save, counted; only the first drop of an interval warns.
#[test]
fn a_full_queue_drops_with_one_warning() {
    let dir = crate::test_dirs::TempDir::unmade("save-test");
    let (saver, rx) = Saver::unstarted(1);
    assert_eq!(saver.submit(job(&dir)), Submitted::Queued);
    assert_eq!(saver.submit(job(&dir)), Submitted::Dropped { warned: true });
    assert_eq!(
        saver.submit(job(&dir)),
        Submitted::Dropped { warned: false },
        "rate-limited"
    );
    assert_eq!(saver.dropped(), 2);
    // The queued one is written by whoever drains the queue.
    write(rx.try_recv().unwrap());
    assert!(dir.join("cam1_od.jpg").is_file());
    let names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        names,
        ["cam1_od.jpg"],
        "written in place by a rename, no temporary file"
    );
    assert!(rx.try_recv().is_err(), "the dropped ones are gone");
    // A writer that is gone is no full queue.
    drop(rx);
    assert_eq!(saver.submit(job(&dir)), Submitted::Stopped);
    assert_eq!(saver.queued.load(Ordering::Acquire), 1, "only the first");
}

/// A panic while one image is saved costs that image: the next one is written by the same thread,
/// with a new budget, and none counts as queued any more.
#[test]
fn a_panic_costs_only_the_image_it_hit() {
    let dir = crate::test_dirs::TempDir::unmade("save-panic");
    let budgets = Arc::new(AtomicUsize::new(0));
    let made = budgets.clone();
    // The first budget panics when it is asked for the free space, in the middle of a save.
    let w = Writer::start(move || {
        let first = made.fetch_add(1, Ordering::SeqCst) == 0;
        Budget::with_free(Box::new(move |_| {
            assert!(!first, "expected: a save panics");
            Some(u64::MAX)
        }))
    })
    .unwrap();
    let queued = w.saver.queued.clone();
    for name in ["a.jpg", "b.jpg", "c.jpg"] {
        assert_eq!(w.saver.submit(named(&dir, name)), Submitted::Queued);
    }
    let deadline = Instant::now() + Duration::from_secs(30);
    assert_eq!(w.finish(deadline), Flushed::Drained);
    assert_eq!(files_in(&dir), ["b_od.jpg", "c_od.jpg"]);
    assert_eq!(queued.load(Ordering::Acquire), 0);
    assert_eq!(
        budgets.load(Ordering::SeqCst),
        2,
        "a new one after the panic"
    );
}

/// A writer whose thread has ended.
fn ended() -> Writer {
    let (saver, rx) = Saver::unstarted(1);
    let thread = std::thread::spawn(move || drop(rx));
    while !thread.is_finished() {
        std::thread::sleep(Duration::from_millis(1));
    }
    Writer { saver, thread }
}

/// The next image replaces a writer whose thread has ended and is written; threads that keep
/// ending are started once per backoff, not once per image.
#[test]
fn an_ended_writer_is_replaced_once_per_backoff() {
    let dir = crate::test_dirs::TempDir::unmade("save-again");
    let deadline = || Instant::now() + Duration::from_secs(30);
    let mut g = Global::new();
    g.writer = Some(ended());
    let t0 = Instant::now();
    assert_eq!(g.submit(named(&dir, "a.jpg"), t0), Submitted::Queued);
    let second = g.writer.replace(ended()).unwrap();
    assert_eq!(second.finish(deadline()), Flushed::Drained);
    for _ in 0..2 {
        let soon = t0 + SPAWN_BACKOFF / 2;
        assert_eq!(g.submit(named(&dir, "b.jpg"), soon), Submitted::Stopped);
    }
    let later = t0 + SPAWN_BACKOFF;
    assert_eq!(g.submit(named(&dir, "c.jpg"), later), Submitted::Queued);
    let third = g.writer.take().unwrap();
    assert_eq!(third.finish(deadline()), Flushed::Drained);
    assert_eq!(files_in(&dir), ["a_od.jpg", "c_od.jpg"]);
}

fn files_in(dir: &std::path::Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .map(|d| {
            d.map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

/// RA-075: a stop writes what is queued and ends the thread (before, the thread was
/// detached and queued saves were lost without a word).
#[test]
fn finish_writes_the_queue_and_ends_the_thread() {
    let dir = crate::test_dirs::TempDir::unmade("save-flush");
    let w = Writer::start(Budget::default).unwrap();
    for name in ["a.jpg", "b.jpg", "c.jpg"] {
        assert_eq!(w.saver.submit(named(&dir, name)), Submitted::Queued);
    }
    let queued = w.saver.queued.clone();
    assert_eq!(
        w.finish(Instant::now() + Duration::from_secs(30)),
        Flushed::Drained
    );
    assert_eq!(files_in(&dir), ["a_od.jpg", "b_od.jpg", "c_od.jpg"]);
    assert_eq!(queued.load(Ordering::Acquire), 0);
}

/// Past the deadline the saves still queued are reported (and logged), and the thread is
/// left to finish on its own.
#[test]
fn finish_past_the_deadline_reports_what_is_left() {
    let dir = crate::test_dirs::TempDir::unmade("save-late");
    let w = Writer::start(Budget::default).unwrap();
    // Large frames: encoding them takes long enough that none is done at once.
    let big = || RgbImage {
        width: 2000,
        height: 2000,
        rgb: vec![90; 2000 * 2000 * 3],
    };
    for name in ["a.jpg", "b.jpg", "c.jpg"] {
        let j = SaveJob {
            image_name: name.into(),
            img: super::super::frames::Kept::unaccounted(big()),
            ..job(&dir)
        };
        assert_eq!(w.saver.submit(j), Submitted::Queued);
    }
    let queued = w.saver.queued.clone();
    let Flushed::Left(n) = w.finish(Instant::now()) else {
        panic!("drained at once");
    };
    assert!((1..=3).contains(&n), "{n}");
    // The thread goes on writing them.
    let t = Instant::now();
    while queued.load(Ordering::Acquire) > 0 {
        assert!(t.elapsed() < Duration::from_secs(60), "never written");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The process-wide saver starts again after a flush (the Windows service restarts in
/// process).
#[test]
fn the_global_saver_starts_again_after_a_flush() {
    let dir = crate::test_dirs::TempDir::unmade("save-global");
    let deadline = || Instant::now() + Duration::from_secs(30);
    // Another test's registry shutdown may flush the global saver at the same time, and
    // then writes this test's save itself: wait for the file rather than for this flush.
    let written = |want: &[&str]| {
        let t = Instant::now();
        while files_in(&dir) != want {
            assert!(
                t.elapsed() < Duration::from_secs(30),
                "{:?}",
                files_in(&dir)
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    assert_eq!(submit(None, job(&dir)), Submitted::Queued);
    assert_eq!(flush(deadline()), Flushed::Drained);
    written(&["cam1_od.jpg"]);
    let again = named(&dir, "cam2.jpg");
    assert_eq!(submit(None, again), Submitted::Queued, "a new writer");
    assert_eq!(flush(deadline()), Flushed::Drained);
    written(&["cam1_od.jpg", "cam2_od.jpg"]);
}

/// RA-110: a save that fails at once (here: its folder is a file) warns once per interval,
/// not per frame, and the next warning counts the ones held back.
#[test]
fn failed_writes_warn_once_per_interval() {
    let root = crate::test_dirs::TempDir::new("save-fail");
    let dir = root.join("blocker");
    std::fs::write(&dir, b"not a folder").unwrap();
    let throttle = LogThrottle::default();
    let clock = Instant::now();
    let warned: Vec<Option<u64>> = (0..10)
        .map(|_| write_logged(job(&dir), &throttle, &mut roomy(), clock))
        .collect();
    assert_eq!(warned.first(), Some(&Some(0)), "{warned:?}");
    assert!(warned.iter().skip(1).all(Option::is_none), "{warned:?}");
    assert_eq!(throttle.held_back(), 9);
    // A write that works logs nothing and holds nothing back.
    let ok = crate::test_dirs::TempDir::unmade("save-ok");
    assert_eq!(write_logged(job(&ok), &throttle, &mut roomy(), clock), None);
    assert_eq!(throttle.held_back(), 9);
    // Past the interval (a clock started that long ago), the next failure reports the 9.
    let earlier = Instant::now()
        .checked_sub(crate::metrics::LOG_THROTTLE_INTERVAL * 2)
        .unwrap();
    assert_eq!(
        write_logged(job(&dir), &throttle, &mut roomy(), earlier),
        Some(9)
    );
}

/// S1: below the free-space floor a save is refused (nothing written), warned through its
/// own throttle (the write failures' is untouched); back above it, saves go on.
#[test]
fn a_save_below_the_free_space_floor_is_refused() {
    let dir = crate::test_dirs::TempDir::unmade("save-floor");
    let free = std::sync::Arc::new(AtomicU64::new(FREE_FLOOR_BYTES - 1));
    let probe = free.clone();
    let mut budget = Budget::with_free(Box::new(move |_| Some(probe.load(Ordering::Relaxed))));
    let failures = LogThrottle::default();
    let clock = Instant::now();
    for _ in 0..3 {
        assert_eq!(write_logged(job(&dir), &failures, &mut budget, clock), None);
    }
    assert!(files_in(&dir).is_empty(), "{:?}", files_in(&dir));
    assert_eq!(
        budget.floor_log.held_back(),
        2,
        "one warning, two held back"
    );
    assert_eq!(failures.held_back(), 0);
    free.store(FREE_FLOOR_BYTES, Ordering::Relaxed);
    write_logged(job(&dir), &failures, &mut budget, clock);
    assert_eq!(files_in(&dir), ["cam1_od.jpg"]);
}

/// S1: the running count of the folder's own bytes starts from what is there and makes the
/// thread prune once it passes the cap by the slack: the oldest saved images go, foreign files
/// stay, and the count follows the prune.
#[test]
fn the_running_count_prunes_past_the_cap() {
    const MB: u64 = 1024 * 1024;
    let dir = crate::test_dirs::TempDir::new("save-count");
    let old = std::time::SystemTime::now() - Duration::from_secs(3600);
    for name in ["a_od.jpg", "b_od.jpg", "c_od.jpg", "user.jpg"] {
        let p = dir.join(name);
        std::fs::write(&p, vec![0u8; (4 * MB) as usize]).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&p)
            .unwrap()
            .set_modified(old)
            .unwrap();
    }
    // Cap 1 MB: 12 MB of own files is past 1 MB + 8 MB of slack.
    assert_eq!(slack(MB), 8 * MB);
    let mut budget = roomy();
    let mut j = job(&dir);
    j.max_mb = 1;
    write_logged(j, &LogThrottle::default(), &mut budget, Instant::now());
    assert_eq!(files_in(&dir), ["cam1_od.jpg", "user.jpg"]);
    let own = std::fs::metadata(dir.join("cam1_od.jpg")).unwrap().len();
    assert_eq!(budget.bytes, Some(own));
    // Under the cap the count only grows.
    let mut j = job(&dir);
    j.max_mb = 1;
    j.image_name = "cam2.jpg".into();
    write_logged(j, &LogThrottle::default(), &mut budget, Instant::now());
    assert!(budget.bytes.unwrap() > own);
    assert_eq!(files_in(&dir).len(), 3);
}

/// S1 review: a save_image_path that is, holds or lies inside a protected folder of the data
/// root (a config file can hold one) is never pruned by the thread, however far past the cap.
#[test]
fn the_thread_never_prunes_a_protected_folder() {
    const MB: u64 = 1024 * 1024;
    let root = crate::test_dirs::TempDir::new("save-protected");
    for dir in [root.to_path_buf(), root.join("tools")] {
        std::fs::create_dir_all(root.join("auth")).unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        let old = std::time::SystemTime::now() - Duration::from_secs(3600);
        for name in ["a_od.jpg", "b_od.jpg", "c_od.jpg"] {
            let p = dir.join(name);
            std::fs::write(&p, vec![0u8; (4 * MB) as usize]).unwrap();
            std::fs::File::options()
                .write(true)
                .open(&p)
                .unwrap()
                .set_modified(old)
                .unwrap();
        }
        let mut j = job(&dir);
        j.max_mb = 1;
        j.data_root = root.to_path_buf();
        write_logged(j, &LogThrottle::default(), &mut roomy(), Instant::now());
        let files = files_in(&dir);
        for name in ["a_od.jpg", "b_od.jpg", "c_od.jpg", "cam1_od.jpg"] {
            assert!(
                files.iter().any(|f| f == name),
                "{}: {files:?}",
                dir.display()
            );
        }
    }
}
