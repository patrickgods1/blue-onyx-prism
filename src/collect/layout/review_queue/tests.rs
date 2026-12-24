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
    assert_eq!(queue_lines(&queue).damaged, 1, "a damaged line is kept");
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

/// The frame `rel` of `dir`: its image and its sidecar.
fn whole_frame(dir: &Path, rel: &str) {
    images(dir, &[rel.to_string()]);
    let mut record = crate::collect::record::empty_record();
    record.id = rel.into();
    let sidecar = dir.join(rel.replace(".jpg", ".json"));
    std::fs::write(sidecar, serde_json::to_vec(&record).unwrap()).unwrap();
}

fn queued_frames(dir: &Path) -> Vec<String> {
    read_review(&dir.join(REVIEW_QUEUE_FILE))
        .into_iter()
        .map(|l| l.frame)
        .collect()
}

/// N84: a frame deleted meanwhile (its image, its sidecar, or its whole day folder) keeps none of the
/// others out of the queue, and is named.
#[test]
fn frames_that_are_gone_are_named_and_the_others_queued() {
    let dir = crate::test_dirs::TempDir::new("queue-gone");
    let there: Vec<String> = (0..3).map(frame).collect();
    for rel in &there {
        whole_frame(&dir, rel);
    }
    let no_image = frame(10);
    let no_sidecar = frame(11);
    images(&dir, std::slice::from_ref(&no_sidecar));
    let no_day = "ir/c/2026-10-01/20261001T000000000Z_x.jpg".to_string();
    assert_eq!(append_review(&dir, &there[..1]).unwrap().added, 1);
    let batch = [
        no_image.clone(),
        there[0].clone(),
        there[1].clone(),
        no_sidecar.clone(),
        there[1].clone(),
        no_day.clone(),
        there[2].clone(),
    ];
    let q = append_review(&dir, &batch).unwrap();
    assert_eq!((q.added, q.already, q.queued()), (2, 2, 4), "{q:?}");
    assert_eq!(q.gone, [no_image.clone(), no_sidecar, no_day]);
    let text = q.gone_text().unwrap();
    assert!(text.starts_with("3 frame(s) are gone"), "{text}");
    assert!(text.contains(&no_image), "{text}");
    assert_eq!(queued_frames(&dir), there);
    // Nothing but gone frames: nothing queued, and no error.
    let q = append_review(&dir, std::slice::from_ref(&no_image)).unwrap();
    assert_eq!((q.queued(), q.gone.len()), (0, 1));
    // Many: the first few by name.
    let many: Vec<String> = (20..30).map(frame).collect();
    let text = append_review(&dir, &many).unwrap().gone_text().unwrap();
    assert!(text.ends_with(" and 5 more"), "{text}");
    assert_eq!(Queued::default().gone_text(), None);
}

/// Only a frame that is certainly gone is passed over: every other trouble is an error, with nothing
/// queued.
#[test]
fn a_frame_that_may_be_there_is_never_called_gone() {
    let dir = crate::test_dirs::TempDir::new("queue-unsure");
    let good = frame(1);
    whole_frame(&dir, &good);
    let refused = |bad: &str| {
        let e = append_review(&dir, &[good.clone(), bad.to_string()]).unwrap_err();
        assert!(!dir.join(REVIEW_QUEUE_FILE).exists(), "nothing is queued");
        format!("{e:#}")
    };
    assert!(refused("ir/c/../x.jpg").contains("is not a frame of the dataset"));
    // A damaged sidecar.
    let damaged = frame(2);
    whole_frame(&dir, &damaged);
    std::fs::write(dir.join(damaged.replace(".jpg", ".json")), b"{torn").unwrap();
    assert!(refused(&damaged).contains("reading "));
    // Something else in the image's and in the sidecar's place.
    let folder = frame(3);
    whole_frame(&dir, &folder);
    std::fs::remove_file(dir.join(&folder)).unwrap();
    std::fs::create_dir(dir.join(&folder)).unwrap();
    assert!(refused(&folder).contains("cannot be used"));
    let folder = frame(4);
    images(&dir, std::slice::from_ref(&folder));
    std::fs::create_dir(dir.join(folder.replace(".jpg", ".json"))).unwrap();
    assert!(refused(&folder).contains("reading "));
    // The whole dataset folder away (a drive): nothing can be called gone.
    let away = dir.join("unplugged");
    assert!(append_review(&away, std::slice::from_ref(&good)).is_err());
    assert!(!away.exists());
}
