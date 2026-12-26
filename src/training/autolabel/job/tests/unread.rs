//! What a run cannot read or queue: images, label files, a folder that went, the review queue.

use super::*;
use crate::collect::layout::{REVIEW_QUEUE_FILE, before_queueing};
use crate::test_dirs::TempDir;
use crate::training::autolabel::relabel::{Detections, PassFailed, readable};

/// A detector like the real one: one pass over the images, failed whole by one it cannot read.
struct ReadingDetector {
    /// False: it answers without a look at the images (they went after it had read them).
    reads: bool,
    dets: BTreeMap<String, Vec<Det>>,
    /// Done once, as the model starts.
    meanwhile: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

/// A [`ReadingDetector`] answering `dets`.
fn reading(
    dets: BTreeMap<String, Vec<Det>>,
    meanwhile: impl FnOnce() + Send + 'static,
) -> Arc<dyn Detector> {
    Arc::new(ReadingDetector {
        reads: true,
        dets,
        meanwhile: Mutex::new(Some(Box::new(meanwhile))),
    })
}

impl Detector for ReadingDetector {
    fn detect(
        &self,
        _: &Config,
        _: &ModelConfig,
        _: Option<&str>,
        images: &[Image],
        _: f32,
        _: &AtomicBool,
    ) -> Result<Detections> {
        let meanwhile = self.meanwhile.lock().unwrap().take();
        if let Some(f) = meanwhile {
            f();
        }
        let mut frames = BTreeMap::new();
        for i in images {
            if self.reads
                && let Err(e) = readable(i)
            {
                return Err(e.context(PassFailed {
                    model: "m".into(),
                    device: "openvino:cpu".into(),
                    finished: frames,
                }));
            }
            let dets = self.dets.get(&i.frame).cloned().unwrap_or_default();
            frames.insert(i.frame.clone(), dets);
        }
        Ok(Detections {
            frames,
            device: "openvino:cpu".into(),
            ..Detections::default()
        })
    }
}

/// A run of the configured model over the frames of `filter`.
fn model_job(cfg: &Config, filter: &str, detector: Arc<dyn Detector>) -> AutolabelJob {
    let mut req = AutolabelRequest::new(FrameFilter::parse(filter, "unreviewed").unwrap());
    req.with_model = Some("IPcam-general".into());
    let mut job = plan_autolabel(cfg, req, &no_gpu()).unwrap();
    job.detector = Some(detector);
    job
}

fn jpg(dir: &Path, rel: &str) -> PathBuf {
    Frame::resolve(dir, rel).unwrap().jpg
}

const DAMAGED: [u8; 6] = [0xFF, 0xD8, 0xFF, 0, 1, 2];

/// One image deleted and one damaged while a run with a model works do not cost the others their
/// labels, and get no marker, so the next run looks at the damaged one again.
#[test]
fn a_model_run_labels_the_frames_it_can_read() {
    let t = TempDir::new("autolabel-model-unread");
    let rels = frames(&t, 3, false);
    let dir = t.join("dataset");
    let cfg = config(&t);
    let gone = Frame::resolve(&dir, &rels[0]).unwrap();
    let (gone_jpg, damaged) = (gone.jpg.clone(), jpg(&dir, &rels[1]));
    let dets = [(
        rels[2].clone(),
        vec![det("car", 0.9, [1.0, 1.0, 30.0, 20.0])],
    )];
    let detector = reading(dets.into(), move || {
        std::fs::remove_file(gone_jpg).unwrap();
        std::fs::write(damaged, DAMAGED).unwrap();
    });
    let job = model_job(&cfg, "", detector);
    let out = run_job(&job, &LabelFake::default()).unwrap();
    let rep = &out.result;
    assert_eq!(
        (&rep["frames"], &rep["frames_no_result"], &rep["added"]),
        (&1.into(), &2.into(), &1.into()),
        "{rep}"
    );
    assert_eq!(rep["frames_failed"], 0, "{rep}");
    // The newest frame is first in the run.
    assert!(
        out.summary.contains(&format!(
            "2 of 3 frames got no result and were left as they were (first: {})",
            rels[1]
        )),
        "{}",
        out.summary
    );
    assert!(labels_of(&dir, &rels[2]).auto_run.is_some());
    assert!(!gone.labels.exists(), "no label file for a frame that went");
    assert!(labels_of_opt(&dir, &rels[1]).is_none(), "nor a marker");
    assert_eq!(job.preview().unwrap().frames, [rels[1].clone()]);
}

/// A reviewed frame whose image cannot be read is no frame the model found nothing on: it is not sent
/// back for missed labels.
#[test]
fn a_reviewed_frame_that_cannot_be_read_is_not_reopened() {
    let t = TempDir::new("autolabel-model-reviewed");
    let rels = frames(&t, 2, false);
    let dir = t.join("dataset");
    let cfg = config(&t);
    for path in label_paths(&dir, &rels) {
        labels::write(&path, &reviewed_car(vec![])).unwrap();
    }
    let before = std::fs::read(&label_paths(&dir, &rels)[0]).unwrap();
    let damaged = jpg(&dir, &rels[0]);
    let dets = [(
        rels[1].clone(),
        vec![det("car", 0.9, [1.0, 1.0, 30.0, 20.0])],
    )];
    let detector = reading(dets.into(), move || {
        std::fs::write(damaged, DAMAGED).unwrap();
    });
    let out = run_job(
        &model_job(&cfg, "status=any", detector),
        &LabelFake::default(),
    )
    .unwrap();
    assert_eq!(
        (
            &out.result["reopened"],
            &out.result["disagreements"],
            &out.result["frames_no_result"]
        ),
        (&0.into(), &0.into(), &1.into()),
        "{}",
        out.result
    );
    assert_eq!(
        std::fs::read(&label_paths(&dir, &rels)[0]).unwrap(),
        before,
        "the file stays as it was"
    );
    assert_eq!(labels_of(&dir, &rels[1]).status, Status::Reviewed);
}

/// No image could be read: a failure, not a finished run over no frame. When the folder went, that
/// is what it says, and nothing makes the folder again.
#[test]
fn a_model_run_that_can_read_no_frame_fails() {
    for folder_goes in [false, true] {
        let t = TempDir::new("autolabel-model-none");
        let rels = frames(&t, 2, false);
        let dir = t.join("dataset");
        let mut cfg = config(&t);
        cfg.collect.review_dir = Some(dir.clone());
        let images: Vec<PathBuf> = rels.iter().map(|r| jpg(&dir, r)).collect();
        let (from, to) = (dir.clone(), t.join("away"));
        let detector = reading(BTreeMap::new(), move || {
            if folder_goes {
                crate::fsx::rename_waiting(&from, &to).unwrap();
            } else {
                for i in images {
                    std::fs::write(i, DAMAGED).unwrap();
                }
            }
        });
        let mut log = Vec::new();
        let e = model_job(&cfg, "", detector)
            .run(
                TaskContext {
                    runner: &LabelFake::default(),
                    fetcher: &LabelFake::default(),
                },
                &mut |p| {
                    if let TaskReport::Line(l) = p {
                        log.push(l.to_string());
                    }
                },
                &AtomicBool::new(false),
            )
            .unwrap_err();
        let e = format!("{e:#}");
        // The job's own log names the images; once the folder is gone, no other one is read.
        let named = log
            .iter()
            .find(|l| l.contains("2 of 2 frames cannot be read"));
        let named = named.unwrap_or_else(|| panic!("{log:?}"));
        assert!(rels.iter().all(|r| named.contains(r.as_str())), "{named}");
        assert_eq!(
            named.contains("the folder under review is not available"),
            folder_goes,
            "{named}"
        );
        if folder_goes {
            assert!(
                e.contains("The folder under review is not available"),
                "{e}"
            );
            assert!(!dir.exists());
        } else {
            assert!(
                e.contains("none of the 2 frames got a result (first: "),
                "{e}"
            );
        }
    }
}

/// The same for a labelers run: the folder goes while the script runs, and it can read no image.
#[test]
fn a_labelers_run_without_a_result_names_the_folder_that_went() {
    let t = TempDir::new("autolabel-labelers-none");
    let rels = frames(&t, 2, false);
    let (dir, away) = (t.join("dataset"), t.join("away"));
    let mut cfg = config(&t);
    cfg.collect.review_dir = Some(dir.clone());
    let req = AutolabelRequest::new(FrameFilter::default());
    let job = plan_autolabel(&cfg, req, &host()).unwrap();
    let fake = LabelFake {
        unreadable: rels,
        ..LabelFake::default()
    };
    let mut went = false;
    let e = job
        .run(
            TaskContext {
                runner: &fake,
                fetcher: &fake,
            },
            &mut |p| {
                if let TaskReport::Stage { step: 4, .. } = p
                    && !went
                {
                    crate::fsx::rename_waiting(&dir, &away).unwrap();
                    went = true;
                }
            },
            &AtomicBool::new(false),
        )
        .unwrap_err();
    assert!(went);
    let e = format!("{e:#}");
    assert!(
        e.contains("The folder under review is not available"),
        "{e}"
    );
    assert!(!dir.exists(), "nothing is made in its place");
}

/// The folder goes after the model read the images: no label file can be written, and the run says
/// why instead of advising to free disk space.
#[test]
fn a_model_run_whose_folder_goes_before_the_writes_names_it() {
    let t = TempDir::new("autolabel-model-writes");
    frames(&t, 2, false);
    let dir = t.join("dataset");
    let mut cfg = config(&t);
    cfg.collect.review_dir = Some(dir.clone());
    let (from, to) = (dir.clone(), t.join("away"));
    let detector = Arc::new(ReadingDetector {
        reads: false,
        dets: BTreeMap::new(),
        meanwhile: Mutex::new(Some(Box::new(move || {
            crate::fsx::rename_waiting(&from, &to).unwrap();
        }))),
    });
    let e = run_job(&model_job(&cfg, "", detector), &LabelFake::default()).unwrap_err();
    let e = format!("{e:#}");
    assert!(
        e.starts_with("The folder under review is not available"),
        "{e}"
    );
    assert!(!dir.exists(), "nothing is made in its place");
}

/// The folder goes while a labelers run writes its label files, before the first or after ten, also
/// when the labelers failed: the error names the folder, what was saved and where the proposals are
/// kept, and running again labels the others, as it says.
#[test]
fn a_labelers_run_whose_folder_goes_during_the_writes_keeps_its_proposals() {
    for (at, saved, fail_after) in [
        ("0 of 12", 0, None),
        ("10 of 12", 10, None),
        ("10 of 12", 10, Some(11)),
    ] {
        let t = TempDir::new("autolabel-labelers-writes");
        let rels = frames(&t, 12, false);
        let (dir, away) = (t.join("dataset"), t.join("away"));
        let mut cfg = config(&t);
        cfg.collect.review_dir = Some(dir.clone());
        let req = AutolabelRequest::new(FrameFilter::default());
        let job = plan_autolabel(&cfg, req, &host()).unwrap();
        let fake = LabelFake {
            fail_after,
            ..LabelFake::default()
        };
        let e = job
            .run(
                TaskContext {
                    runner: &fake,
                    fetcher: &fake,
                },
                &mut |p| {
                    if let TaskReport::Stage {
                        step: 5, detail, ..
                    } = p
                        && detail == at
                    {
                        crate::fsx::rename_waiting(&dir, &away).unwrap();
                    }
                },
                &AtomicBool::new(false),
            )
            .unwrap_err();
        let e = format!("{e:#}");
        assert!(
            e.contains("The folder under review is not available"),
            "{e}"
        );
        assert_eq!(
            e.contains("10 frames were labelled and saved before it went"),
            saved == 10,
            "{e}"
        );
        assert_eq!(e.contains("the GPU fell off the bus"), fail_after.is_some());
        assert!(!e.contains("free disk space"), "{e}");
        let kept = job.proposals_file();
        assert!(kept.is_file(), "{e}");
        assert!(e.contains(&format!("kept in {}", kept.display())), "{e}");
        assert!(
            e.contains("run the same auto-label again: it skips the frames already saved"),
            "{e}"
        );
        assert_eq!(e.contains("not queued for review"), saved > 0, "{e}");
        assert!(!dir.exists(), "nothing is made in its place");
        // The kept folder is nobody's to finish: a storage sweep only lists it.
        assert!(!crate::storage::busy::marker_of(&job.work).exists());
        crate::fsx::rename_waiting(&away, &dir).unwrap();
        let req = AutolabelRequest::new(FrameFilter::default());
        let again = plan_autolabel(&cfg, req, &host()).unwrap();
        let out = run_job(&again, &LabelFake::default()).unwrap();
        assert_eq!(out.result["frames"], 12 - saved, "{}", out.summary);
        let labelled = rels
            .iter()
            .filter(|r| labels_of_opt(&dir, r).is_some_and(|l| l.auto_run.is_some()))
            .count();
        assert_eq!(labelled, 12);
    }
}

/// The same after a Cancel: its summary names the folder and says once to run again, and what that
/// does. A run with `again=1` looks at all of its frames again.
#[test]
fn a_cancelled_run_names_the_folder_that_went() {
    for (filter, at, saved, next) in [
        (
            "again=1",
            "0 of ",
            0,
            "it looks at all of its frames again.",
        ),
        ("", "10 of ", 10, "it skips the frames already saved."),
    ] {
        let t = TempDir::new("autolabel-cancel-writes");
        frames(&t, 12, false);
        let (dir, away) = (t.join("dataset"), t.join("away"));
        let mut cfg = config(&t);
        cfg.collect.review_dir = Some(dir.clone());
        let req = AutolabelRequest::new(FrameFilter::parse(filter, "unreviewed").unwrap());
        let job = plan_autolabel(&cfg, req, &host()).unwrap();
        let fake = LabelFake {
            stop_after: Some(12),
            ..LabelFake::default()
        };
        let out = job
            .run(
                TaskContext {
                    runner: &fake,
                    fetcher: &fake,
                },
                &mut |p| {
                    if let TaskReport::Stage {
                        step: 5, detail, ..
                    } = p
                        && detail.starts_with(at)
                    {
                        crate::fsx::rename_waiting(&dir, &away).unwrap();
                    }
                },
                &AtomicBool::new(false),
            )
            .unwrap();
        assert_eq!(out.result["cancelled"], true, "{}", out.result);
        assert_eq!(out.result["frames_saved"], saved, "{}", out.result);
        let s = &out.summary;
        assert!(
            s.contains(". The folder under review is not available"),
            "{s}"
        );
        assert!(
            s.ends_with(&format!("run the same auto-label again: {next}")),
            "{s}"
        );
        assert_eq!(s.matches("again: ").count(), 1, "{s}");
        assert_eq!(s.matches("same auto-label").count(), 1, "{s}");
        assert_eq!(s.matches("frame filters").count(), saved.min(1), "{s}");
        assert!(!s.contains("free disk space"), "{s}");
    }
}

/// What another run looks at: without a marker skipped, all of its frames.
#[test]
fn the_advice_to_run_again_says_what_that_does() {
    let t = TempDir::new("autolabel-again");
    frames(&t, 1, false);
    let mut job = model_job(&config(&t), "", reading(BTreeMap::new(), || {}));
    assert_eq!(job.what_again_does(), ": it skips the frames already saved");
    job.request.missing_only = true;
    assert_eq!(
        job.what_again_does(),
        ": it looks at all of its frames again"
    );
}

/// *Find missing labels*: the reviewed and unreviewed frames of the summary are those checked, so
/// they add up to the frames it names.
#[test]
fn the_kinds_of_frames_checked_add_up() {
    let t = TempDir::new("autolabel-missing-counts");
    let rels = frames(&t, 4, false);
    let dir = t.join("dataset");
    let cfg = config(&t);
    let paths = label_paths(&dir, &rels);
    for path in &paths[..2] {
        labels::write(path, &reviewed_car(vec![])).unwrap();
    }
    let damaged = [jpg(&dir, &rels[0]), jpg(&dir, &rels[2])];
    let detector = reading(BTreeMap::new(), move || {
        for i in damaged {
            std::fs::write(i, DAMAGED).unwrap();
        }
    });
    let mut req = AutolabelRequest::new(FrameFilter::parse("", "unreviewed").unwrap());
    req.with_model = Some("IPcam-general".into());
    req.missing_only = true;
    let mut job = plan_autolabel(&cfg, req, &no_gpu()).unwrap();
    job.detector = Some(detector);
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["taken_reviewed"], 2, "{}", out.result);
    assert!(
        out.summary
            .starts_with("2 frames checked for missing labels by IPcam-general")
            && out
                .summary
                .contains("(1 reviewed or sent back, 1 unreviewed)"),
        "{}",
        out.summary
    );
}

/// The labelers' script leaves out a frame it cannot read: the run counts it, and a run without any
/// result fails.
#[test]
fn a_labelers_run_counts_the_frames_without_a_result() {
    let t = TempDir::new("autolabel-labelers-unread");
    let rels = frames(&t, 3, false);
    let dir = t.join("dataset");
    let cfg = config(&t);
    let job =
        || plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let fake = LabelFake {
        unreadable: rels.clone(),
        ..LabelFake::default()
    };
    let e = format!("{:#}", run_job(&job(), &fake).unwrap_err());
    assert!(e.contains("none of the 3 frames got a result"), "{e}");
    let fake = LabelFake {
        unreadable: rels[..1].to_vec(),
        ..LabelFake::default()
    };
    let out = run_job(&job(), &fake).unwrap();
    assert_eq!(
        (&out.result["frames"], &out.result["frames_no_result"]),
        (&2.into(), &1.into()),
        "{}",
        out.result
    );
    assert!(
        out.summary.contains(&format!(
            "1 of 3 frames got no result and was left as it was ({})",
            rels[0]
        )),
        "{}",
        out.summary
    );
    assert!(labels_of_opt(&dir, &rels[0]).is_none());
}

/// Put a folder where the review queue of `dir` is, just before the run queues its frames.
fn break_the_queue(dir: &Path) {
    let queue = dir.join(REVIEW_QUEUE_FILE);
    before_queueing(move || {
        std::fs::remove_file(&queue).unwrap();
        std::fs::create_dir(&queue).unwrap();
    });
}

/// The label files were written and the queue could not be: the run says that the frames are saved
/// and where to find them. A cancelled run's record takes no error, so its summary says it.
#[test]
fn a_run_whose_queueing_fails_says_that_the_frames_are_saved() {
    let t = TempDir::new("autolabel-queue-fails");
    let rels = frames(&t, 4, false);
    let dir = t.join("dataset");
    let cfg = config(&t);
    let job =
        || plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let stopped = LabelFake {
        // Two frames finish.
        stop_after: Some(3),
        ..LabelFake::default()
    };
    let queue = dir.join(REVIEW_QUEUE_FILE);
    let queued = std::fs::read(&queue).unwrap();
    break_the_queue(&dir);
    let out = run_job(&job(), &stopped).unwrap();
    assert_eq!(out.result["cancelled"], true, "{}", out.result);
    assert_eq!(out.result["frames_no_result"], 0, "stopped, not unread");
    let says = |text: &str| {
        assert!(
            text.contains("2 frames were labelled and saved, but queueing them for review failed"),
            "{text}"
        );
        assert!(text.contains("frame filters on the Review tab"), "{text}");
        assert!(text.contains(REVIEW_QUEUE_FILE), "the cause: {text}");
    };
    says(&out.summary);
    // The other two.
    std::fs::remove_dir(&queue).unwrap();
    std::fs::write(&queue, queued).unwrap();
    break_the_queue(&dir);
    let job = job();
    says(&format!(
        "{:#}",
        run_job(&job, &LabelFake::default()).unwrap_err()
    ));
    assert!(rels.iter().all(|r| labels_of(&dir, r).auto_run.is_some()));
    assert!(!job.work.exists(), "every proposal is written");
}

/// The error counts the reviewed frames the run reopened too: they left the exports.
#[test]
fn a_run_whose_queueing_fails_says_what_it_reopened() {
    let t = TempDir::new("autolabel-queue-reopened");
    let rels = frames(&t, 1, false);
    let dir = t.join("dataset");
    labels::write(&label_paths(&dir, &rels)[0], &reviewed_car(vec![])).unwrap();
    let job = sam3_over(&config(&t), "status=reviewed");
    let fake = LabelFake {
        boxes: Some(sam3_boxes()),
        ..LabelFake::default()
    };
    break_the_queue(&dir);
    let e = format!("{:#}", run_job(&job, &fake).unwrap_err());
    assert!(
        e.starts_with("1 frame was labelled and saved, but queueing it for review failed: find it"),
        "{e}"
    );
    assert!(
        e.contains("1 frame reopened: reopened frames leave exports"),
        "{e}"
    );
}

/// A label file that cannot be read leaves its frame out: the run says so like its preview, also
/// when no other frame is left.
#[test]
fn a_run_says_which_files_it_could_not_read() {
    let t = TempDir::new("autolabel-unread-sidecar");
    let rels = frames(&t, 2, false);
    let dir = t.join("dataset");
    let cfg = config(&t);
    unwritable(&label_paths(&dir, &rels)[0]);
    let job =
        || plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let says = "1 file or folder could not be read, so its frames are left out";
    let p = job().preview().unwrap();
    assert_eq!(p.warnings, [format!("{says}.")], "said once");
    let out = run_job(&job(), &LabelFake::default()).unwrap();
    assert_eq!(out.result["frames"], 1);
    assert!(out.summary.contains(says), "{}", out.summary);
    let warnings = out.result["warnings"].as_array().unwrap();
    assert!(warnings.iter().any(|w| w == says), "{warnings:?}");
    // The other frame has its marker now.
    let e = run_job(&job(), &LabelFake::default())
        .unwrap_err()
        .to_string();
    assert!(e.contains("all 1 frame(s)") && e.contains(says), "{e}");
    std::fs::remove_file(jpg(&dir, &rels[1])).unwrap();
    let e = run_job(&job(), &LabelFake::default())
        .unwrap_err()
        .to_string();
    assert!(e.contains("no frame matches") && e.contains(says), "{e}");
}
