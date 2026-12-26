//! The end of an import: what its write does when an image, a folder or the disk goes, or on Cancel.

use super::*;
use crate::collect::layout::{FrameStep, REVIEW_QUEUE_FILE, fail_frames_at, read_review};
use crate::test_dirs::TempDir;

/// A planned dHash import of `n` pictures a day apart (none a duplicate of another) in
/// `<root>/snaps`, every one kept; no Python.
fn snaps(root: &Path, n: usize) -> ImportJob {
    std::fs::create_dir_all(root.join("snaps")).unwrap();
    for i in 0..n {
        std::fs::write(snap(root, i), jpeg(i, false)).unwrap();
    }
    let mut req = path_request(root.join("snaps"));
    req.frames = n;
    plan_import(&config(root), req, &host()).unwrap()
}

/// Picture `i` of [`snaps`].
fn snap(root: &Path, i: usize) -> PathBuf {
    root.join(format!("snaps/Gate.202401{:02}_120000.jpg", i + 1))
}

/// [`ImportJob::stages`] with `guard`; `on` gets the percent of every report of the last stage, before
/// which its frames are chosen.
fn write_with(job: &ImportJob, guard: &Guard, on: &mut dyn FnMut(u8, &str)) -> Result<TaskOutcome> {
    let fake = ImportFake::new(0, 0);
    job.stages(
        TaskContext {
            runner: &fake,
            fetcher: &fake,
        },
        &mut |p| {
            if let TaskReport::Stage {
                step: 7,
                step_percent,
                detail,
                ..
            } = p
            {
                on(step_percent, detail);
            }
        },
        guard,
    )
}

fn guard(job: &ImportJob) -> Guard {
    Guard::new(&job.work, &job.dataset_dir)
}

/// The report of the write's tenth frame, when ten are in the dataset.
const TEN: &str = "10 of 12 frames written";

/// One picture deleted and one damaged after they were chosen cost the import those two alone.
#[test]
fn an_image_that_goes_before_the_write_is_left_out_and_counted() {
    let t = TempDir::new("import-image-gone");
    let mut job = snaps(&t, 4);
    job.request.frames = 5;
    // Not a JPEG, so the write decodes it (a JPEG goes in as it is).
    let png = t.join("snaps/Gate.20240120_120000.png");
    let img = crate::image::decode(&jpeg(4, false)).unwrap();
    ::image::RgbImage::from_raw(img.width, img.height, img.rgb)
        .unwrap()
        .save(&png)
        .unwrap();
    let out = write_with(&job, &guard(&job), &mut |pct, _| {
        if pct == 0 {
            std::fs::remove_file(snap(&t, 1)).unwrap();
            std::fs::write(&png, b"not an image").unwrap();
        }
    })
    .unwrap();
    assert_eq!(
        (&out.result["frames"], &out.result["unread"]),
        (&3.into(), &2.into()),
        "{}",
        out.result
    );
    let says = "2 frame(s) were not written, because their image is gone or cannot be read";
    assert!(out.summary.contains(says), "{}", out.summary);
    assert!(
        warnings(&out.result).iter().any(|w| w.starts_with(says)),
        "{}",
        out.result
    );
    let dir = t.join("dataset");
    assert_eq!(records(&dir).len(), 3);
    assert_eq!(write::read_imports(&dir)[0].frames, 3);
    assert_eq!(read_review(&dir.join(REVIEW_QUEUE_FILE)).len(), 3);
}

/// The folder the pictures come from goes: the import stops with the reason. Every picture gone with
/// the folder still there: nothing was imported, which is no finished import.
#[test]
fn an_import_whose_images_are_all_gone_fails() {
    for folder_goes in [false, true] {
        let t = TempDir::new("import-source-gone");
        let job = snaps(&t, 3);
        let e = write_with(&job, &guard(&job), &mut |pct, _| {
            if pct == 0 {
                std::fs::remove_dir_all(t.join("snaps")).unwrap();
                if !folder_goes {
                    std::fs::create_dir(t.join("snaps")).unwrap();
                }
            }
        })
        .unwrap_err();
        let e = format!("{e:#}");
        if folder_goes {
            assert!(e.starts_with("reading "), "{e}");
        } else {
            assert!(e.starts_with("3 frame(s) were not written"), "{e}");
        }
        assert!(!t.join("dataset").join(write::IMPORTS_FILE).exists());
    }
}

/// An error that is no full disk says too how many frames are in the dataset already.
#[test]
fn a_write_that_fails_says_what_it_wrote() {
    let t = TempDir::new("import-write-fails");
    let job = snaps(&t, 12);
    let r = job.run(
        TaskContext {
            runner: &ImportFake::new(0, 0),
            fetcher: &ImportFake::new(0, 0),
        },
        &mut |p| {
            if matches!(p, TaskReport::Stage { detail: TEN, .. }) {
                let kind = std::io::ErrorKind::PermissionDenied;
                fail_frames_at(Some((FrameStep::Image, kind)));
            }
        },
        &AtomicBool::new(false),
    );
    fail_frames_at(None);
    let e = format!("{:#}", r.unwrap_err());
    assert!(
        e.starts_with("10 frame(s) were written to ") && e.contains("(queued for review)"),
        "{e}"
    );
    assert!(e.contains("writing "), "the cause: {e}");
    assert_eq!(records(&t.join("dataset")).len(), 10);
}

/// Cancel during the write: the frames written are queued and listed, and the outcome says how many. A
/// disk that fills up stops the write through the same flag and stays an error with its advice.
#[test]
fn a_cancelled_write_says_what_it_kept_and_a_full_disk_stays_an_error() {
    let t = TempDir::new("import-write-cancel");
    let job = snaps(&t, 12);
    let g = guard(&job);
    let out = write_with(&job, &g, &mut |_, detail| {
        if detail == TEN {
            // What the task's own cancel does ([`ImportJob::run_guarded`]).
            g.stop.store(true, Ordering::SeqCst);
        }
    })
    .unwrap();
    assert_eq!(out.result["cancelled"], true, "{}", out.result);
    assert_eq!(out.result["frames"], 10, "{}", out.result);
    assert!(
        out.summary
            .starts_with("stopped by Cancel after 10 of 12 frames; 10 frames from snaps"),
        "{}",
        out.summary
    );
    let dir = t.join("dataset");
    assert_eq!(write::read_imports(&dir)[0].frames, 10);
    assert_eq!(read_review(&dir.join(REVIEW_QUEUE_FILE)).len(), 10);

    let t = TempDir::new("import-write-full");
    let job = snaps(&t, 12);
    let g = guard(&job);
    let e = write_with(&job, &g, &mut |_, detail| {
        if detail == TEN {
            g.trip(Trip::Low);
        }
    })
    .unwrap_err();
    let e = job.explain(e, &g).to_string();
    assert!(
        e.starts_with("the import stopped before the disk filled up"),
        "{e}"
    );
    assert!(e.contains("10 frame(s) were written to "), "{e}");
}
