//! Tests of the review queue ([`super`]): a compaction, and a compaction against another process's
//! appends.

use super::super::tests::{frame, images, review_line, tmp};
use super::*;
use crate::fsx::{Pauses, take_lock};

/// [`queue_lock`] as another process takes it: the lock file only, never this process's mutex.
fn other_queue_lock(dir: &Path, wait: Duration) -> FileLock {
    let pauses = Pauses::fixed(Duration::from_millis(2));
    take_lock(&dir.join(QUEUE_LOCK_FILE), wait, pauses, || true)
}

#[test]
fn compaction_drops_duplicates_and_gone_frames_and_keeps_the_rest_in_order() {
    let dir = tmp("compact");
    let (a, b, gone) = (frame(1), frame(2), frame(3));
    images(&dir, &[a.clone(), b.clone()]);
    let queue = dir.join(REVIEW_QUEUE_FILE);
    let line = |f: &str| serde_json::to_string(&review_line(f)).unwrap();
    let mut text = String::new();
    for l in [
        line(&b),
        line(&a),
        line(&gone),
        line(&b),
        "{damaged".into(),
        line(&a),
    ] {
        text.push_str(&l);
        text.push('\n');
    }
    std::fs::write(&queue, &text).unwrap();
    let c = compact_review(&dir).unwrap().unwrap();
    assert_eq!(
        c,
        Compacted {
            kept: 3,
            duplicates: 2,
            gone: 1
        }
    );
    let frames: Vec<String> = read_review(&queue).into_iter().map(|l| l.frame).collect();
    assert_eq!(
        frames,
        [b.clone(), a.clone()],
        "first line of each frame, in order"
    );
    assert_eq!(
        read_lines::<ReviewLine>(&queue).damaged,
        1,
        "a damaged line is kept"
    );
    // Nothing left to drop: the file is not rewritten.
    let before = std::fs::read(&queue).unwrap();
    assert_eq!(compact_review(&dir).unwrap().unwrap().dropped(), 0);
    assert_eq!(std::fs::read(&queue).unwrap(), before);
    // No queue: nothing to do. A queue whose lock another process holds: left alone.
    assert_eq!(compact_review(&tmp("none")).unwrap(), None);
    std::fs::write(&queue, format!("{}\n{}\n", line(&a), line(&a))).unwrap();
    let other = other_queue_lock(&dir, Duration::ZERO);
    assert!(matches!(other, FileLock::Held(_)));
    let started = std::time::Instant::now();
    assert_eq!(compact_review(&dir).unwrap(), None);
    assert!(started.elapsed() >= COMPACT_LOCK_WAIT);
    drop(other);
    assert_eq!(compact_review(&dir).unwrap().unwrap().duplicates, 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_append_of_another_process_during_compaction_is_never_lost() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    /// Set when the appender's thread ends, a panic included, so the compactor stops waiting.
    struct Ended<'a>(&'a AtomicBool);
    impl Drop for Ended<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
    // The writers take turns: after each compaction the compactor waits for the appender's
    // next line. Without it the compactor took the lock again within microseconds, 600 times
    // in a row, and the appender, which polls every 2 ms, could wait out its whole
    // QUEUE_LOCK_WAIT on a slow Windows runner (CI, 2026-12-17). A service compacts once a
    // sweep, never back to back. Each append still waits through a compaction.
    let appended = AtomicUsize::new(0);
    let ended = AtomicBool::new(false);
    let dir = tmp("two-writers");
    const N: usize = 300;
    let frames: Vec<String> = (0..N).map(frame).collect();
    images(&dir, &frames);
    let queue = dir.join(REVIEW_QUEUE_FILE);
    std::thread::scope(|s| {
        // "Another process": the folder lock only, never this process's mutex.
        s.spawn(|| {
            let _ended = Ended(&ended);
            for (i, f) in frames.iter().enumerate() {
                let started = std::time::Instant::now();
                let lock = other_queue_lock(&dir, QUEUE_LOCK_WAIT);
                assert!(
                    matches!(lock, FileLock::Held(_)),
                    "append {i}: no lock after {:?}: {lock:?}",
                    started.elapsed()
                );
                append_review_lines(&dir, vec![review_line(f)]).unwrap();
                appended.fetch_add(1, Ordering::SeqCst);
            }
        });
        s.spawn(|| {
            for i in 0..N {
                // A line of a frame that is gone, so every compaction rewrites the file.
                {
                    let _l = queue_lock(&dir, QUEUE_LOCK_WAIT);
                    let gone = format!("ir/c/2026-10-23/20261023T000000000Z_g{i}.jpg");
                    append_line(&queue, &serde_json::to_string(&review_line(&gone)).unwrap())
                        .unwrap();
                }
                let before = appended.load(Ordering::SeqCst);
                compact_review(&dir).unwrap();
                while appended.load(Ordering::SeqCst) == before && !ended.load(Ordering::SeqCst) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        });
    });
    compact_review(&dir).unwrap();
    let mut got: Vec<String> = read_review(&queue).into_iter().map(|l| l.frame).collect();
    got.sort();
    let mut want = frames.clone();
    want.sort();
    assert_eq!(got.len(), N, "every appended frame is still queued");
    assert_eq!(got, want);
    let _ = std::fs::remove_dir_all(&dir);
}
