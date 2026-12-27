//! What an import does not bring in a second time: a video that is in already, under any name, day or
//! camera, and our own folders inside the source.

use super::*;
use crate::test_dirs::TempDir;

/// A folder that holds the dataset and the training folder (the data root, a whole drive) gives its own
/// pictures only, in the plan and in the job; the two folders themselves are refused.
#[test]
fn an_import_of_the_folder_that_holds_the_dataset_leaves_the_dataset_out() {
    // The second import knows the pictures again by their time.
    let _zone = ZoneSet::new("utc");
    let t = TempDir::new("import-holds-dataset");
    std::fs::create_dir_all(t.join("snaps")).unwrap();
    for i in 0..2 {
        let name = format!("snaps/Gate.2024010{}_120000.jpg", i + 1);
        std::fs::write(t.join(name), jpeg(i, false)).unwrap();
    }
    let import = |p: PathBuf| plan_import(&config(&t), path_request(p), &host());
    let job = import(t.join("snaps")).unwrap();
    run(&job, &ImportFake::new(0, 0)).0.unwrap();
    std::fs::create_dir_all(t.join("training/exports")).unwrap();
    std::fs::write(t.join("training/exports/x.jpg"), jpeg(3, false)).unwrap();
    let job = import(t.to_path_buf()).unwrap();
    let rep = run(&job, &ImportFake::new(0, 0)).0.unwrap().result;
    assert_eq!(rep["images"], 2, "{rep}");
    assert_eq!(records(&t.join("dataset")).len(), 2);
    assert!(
        warnings(&rep).contains(
            &"left out, so that no picture comes in twice: the dataset folder, the training folder"
                .to_string()
        ),
        "{rep}"
    );
    for (dir, says) in [
        ("dataset", "is the dataset folder"),
        ("dataset/day", "is in the dataset folder"),
        ("training/exports", "is in the training folder"),
    ] {
        let e = import(t.join(dir)).unwrap_err().to_string();
        assert!(e.contains(says), "{e}");
    }
}

/// The file `rel` under `root`, holding `bytes`.
fn clip(root: &Path, rel: &str, bytes: &str) -> PathBuf {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(&p, bytes).unwrap();
    p
}

/// A dHash import of `source` into `<root>/dataset`. No frame of one video is a duplicate of another of
/// it: they are 10 s apart.
fn planned(root: &Path, source: ImportSource, camera: Option<&str>) -> ImportJob {
    let mut req = ImportRequest::new(source);
    req.license = Some("CC BY 4.0".into());
    req.license_confirmed = true;
    req.selection = Selection::Dhash;
    req.dedup_window_s = 1.0;
    req.camera = camera.map(str::to_string);
    plan_import(&config(root), req, &host()).unwrap()
}

/// What an import of the file or folder `path` ends with, and its reports ([`run_reports`]).
fn import(
    root: &Path,
    path: &Path,
    camera: Option<&str>,
    fake: &ImportFake,
) -> (TaskOutcome, Vec<String>) {
    let job = planned(root, ImportSource::Path(path.to_path_buf()), camera);
    let (out, reports) = run_reports(&job, fake);
    (out.unwrap(), reports)
}

/// How often `fake` extracted a video, and whether any program ran at all.
fn extracted(fake: &ImportFake) -> (usize, bool) {
    let ran = fake.inner.runs.load(Ordering::SeqCst) > 0 || !fake.cmds.lock().unwrap().is_empty();
    (fake.script_cmds("extract").len(), ran)
}

const WHY: &str = "so its frames are not used for both training and testing";

/// The owner's case: the same bytes under a second name with another file date, and as another camera.
/// Nothing runs and nothing is written; the import is done and says which video it was and when it came in.
#[test]
fn a_video_imported_before_is_skipped_under_any_name_date_and_camera() {
    let _zone = ZoneSet::new("utc");
    let t = TempDir::new("import-again");
    let first = clip(&t, "a/clip.mp4", "the yard");
    import(&t, &first, None, &ImportFake::new(3, 0));
    let dir = t.join("dataset");
    let lines = write::read_imports(&dir);
    let v = &lines[0].videos[0];
    assert_eq!((lines[0].videos.len(), v.name.as_str()), (1, "clip.mp4"));
    assert_eq!((v.frames.len(), lines[0].frames), (3, 3));
    let day = &lines[0].created[..10];
    let second = clip(&t, "b/clip2.mp4", "the yard");
    std::fs::File::options()
        .write(true)
        .open(&second)
        .unwrap()
        .set_modified(SystemTime::now() - Duration::from_secs(9 * 86_400))
        .unwrap();
    for (path, camera, same) in [
        (
            &second,
            None,
            format!("clip2.mp4 is the same video as clip.mp4, imported on {day}"),
        ),
        (
            &first,
            Some("other"),
            format!("clip.mp4 was imported on {day} as camera {}", v.camera),
        ),
    ] {
        let fake = ImportFake::new(3, 0);
        let (out, log) = import(&t, path, camera, &fake);
        assert!(
            out.summary.starts_with(&format!(
                "nothing new to import: {same}: skipped, {WHY}. To import "
            )),
            "{}",
            out.summary
        );
        assert!(
            out.summary.contains(
                " again, first delete the frames it left, the .jpg and the .json of each: "
            ),
            "{}",
            out.summary
        );
        let line = log
            .iter()
            .find(|l| l.starts_with(&format!("line {same}: skipped. ")));
        assert!(
            line.is_some_and(|l| l.contains("the files with _imp-")),
            "{log:#?}"
        );
        assert_eq!(out.result["frames"], 0);
        assert_eq!(out.result["skipped_videos"], serde_json::json!([same]));
        assert_eq!(extracted(&fake), (0, false), "no program ran");
    }
    assert_eq!(write::read_imports(&dir), lines, "nothing was listed");
    assert_eq!(records(&dir).len(), 3, "nothing was written");
}

/// Two copies in one folder with dates a day apart: one of them comes in. The same folder again brings
/// in only what is new in it, without Python when that is a picture.
#[test]
fn of_two_copies_in_one_import_one_comes_in() {
    let t = TempDir::new("import-copies");
    let clips = t.join("clips");
    for (day, bytes) in [(15, "a"), (16, "a"), (17, "new")] {
        clip(&clips, &format!("Yard.202403{day}_083012.mp4"), bytes);
    }
    // Nothing to know an empty file by, so it is no copy: the extraction says what is wrong with it.
    clip(&clips, "Yard.20240321_083012.mp4", "");
    clip(&clips, "Yard.20240322_083012.mp4", "");
    let fake = || ImportFake {
        fail_on: Some("Yard.2024032"),
        ..ImportFake::new(2, 0)
    };
    let (again, fake) = (fake(), fake());
    let (out, _) = import(&t, &clips, None, &fake);
    let same =
        "Yard.20240316_083012.mp4 is the same video as Yard.20240315_083012.mp4 in this import";
    assert!(
        out.summary.ends_with(&format!("; {same}: skipped, {WHY}")),
        "{}",
        out.summary
    );
    assert!(
        warnings(&out.result).contains(&format!("{same}: skipped, {WHY}")),
        "{}",
        out.result
    );
    assert_eq!(out.result["videos"], 4);
    assert_eq!(extracted(&fake).0, 4);
    let dir = t.join("dataset");
    assert_eq!(records(&dir).len(), 4);
    assert!(records(&dir).iter().all(|r| !r.id.starts_with("20240316")));
    let names: Vec<String> = write::read_imports(&dir)[0]
        .videos
        .iter()
        .map(|v| v.name.clone())
        .collect();
    assert_eq!(
        names,
        ["Yard.20240315_083012.mp4", "Yard.20240317_083012.mp4"]
    );
    // Again: all is in but the two that cannot be read. Done, not an error, and it names them.
    let (out, _) = import(&t, &clips, None, &again);
    assert_eq!(extracted(&again).0, 2);
    assert!(
        out.summary
            .starts_with("nothing new to import: Yard.20240321_083012.mp4: not read (")
            && out
                .summary
                .contains("; Yard.20240322_083012.mp4: not read (")
            && out.summary.contains(
                "; 3 videos skipped, so their frames are not used for both training and testing: \
                 Yard.20240315_083012.mp4 was imported on "
            ),
        "{}",
        out.summary
    );
    let said = warnings(&out.result);
    assert_eq!(
        said.iter().filter(|w| w.contains(": not read (")).count(),
        2,
        "{said:?}"
    );
    assert_eq!(out.result["skipped_videos"].as_array().unwrap().len(), 3);
    // A picture is new.
    for f in ["Yard.20240321_083012.mp4", "Yard.20240322_083012.mp4"] {
        std::fs::remove_file(clips.join(f)).unwrap();
    }
    std::fs::write(clips.join("Yard.20240320_120000.jpg"), jpeg(5, false)).unwrap();
    let fake = ImportFake::new(2, 0);
    let (out, _) = import(&t, &clips, None, &fake);
    assert_eq!(out.result["frames"], 1, "{}", out.summary);
    assert_eq!(extracted(&fake), (0, false), "a picture needs no Python");
}

/// The same URL twice, and one video the site sent with other bytes: known by the file, or by the id of
/// a site on the list.
#[test]
fn a_url_imported_before_is_skipped_after_its_download() {
    let t = TempDir::new("import-url-again");
    let youtube = || Some(serde_json::json!({"extractor": "Youtube", "id": "abc"}));
    let run_url = |site, url_video| {
        let fake = ImportFake {
            site,
            url_video,
            ..ImportFake::new(2, 0)
        };
        let url = ImportSource::Url("https://www.example.org/v/1".into());
        let out = run(&planned(&t, url, None), &fake).0.unwrap();
        (out, extracted(&fake).0)
    };
    assert_eq!(run_url(youtube(), None).1, 1);
    for (site, bytes) in [
        (youtube(), None),
        (youtube(), Some("the site encoded it again")),
        (None, None),
    ] {
        let (out, extractions) = run_url(site, bytes);
        assert!(
            out.summary
                .starts_with("nothing new to import: https://www.example.org/v/1 was imported on "),
            "{}",
            out.summary
        );
        assert_eq!(extractions, 0);
    }
    // Other bytes from a page yt-dlp has no id for: another video, as far as anyone can tell.
    assert_eq!(run_url(None, Some("another video")).1, 1);
}

/// A URL has no recording time, so the frames of a stopped import are not known again: its message says
/// which ones to delete first, after a Cancel and after a failure.
#[test]
fn a_stopped_url_import_names_the_frames_to_delete_before_the_next() {
    let t = TempDir::new("import-url-stopped");
    let dir = t.join("dataset");
    let job = || {
        let url = ImportSource::Url("https://www.example.org/v/1".into());
        planned(&t, url, None)
    };
    for full in [false, true] {
        let job = job();
        let guard = Guard::new(&job.work, &job.dataset_dir);
        let fake = ImportFake::new(12, 0);
        let out = job.stages(
            TaskContext {
                runner: &fake,
                fetcher: &fake,
            },
            &mut |p| {
                if let TaskReport::Stage { detail, .. } = p
                    && detail == "10 of 12 frames written"
                {
                    if full {
                        guard.trip(Trip::Low);
                    }
                    guard.stop.store(true, Ordering::SeqCst);
                }
            },
            &guard,
        );
        // The second time the frames of the first are there, and all ten come in again.
        assert_eq!(records(&dir).len(), if full { 20 } else { 10 });
        let said = if full {
            out.unwrap_err();
            guard.notes().join("; ")
        } else {
            out.unwrap().summary
        };
        let tag = write::tag_of(&job.id);
        assert!(
            said.ends_with(&format!(
                "; before you import this URL again, delete the frames this import wrote (the files with \
                 _imp-{tag}- in their names), or they come in twice"
            )),
            "{said}"
        );
        let named = |r: &&String| r.contains(&format!("_imp-{tag}-"));
        let lines = write::read_imports(&dir);
        assert!(
            lines.iter().all(|l| l.videos.is_empty()),
            "none is finished"
        );
        let queue = std::fs::read_to_string(dir.join("review-queue.jsonl")).unwrap();
        let queued: Vec<String> = queue.lines().map(str::to_string).collect();
        assert_eq!(
            queued.iter().filter(named).count(),
            10,
            "the names are right"
        );
    }
    // One that wrote them all but could not be listed is not known either.
    let list = dir.join(write::IMPORTS_FILE);
    let lines = std::fs::read(&list).unwrap();
    std::fs::remove_file(&list).unwrap();
    std::fs::create_dir(&list).unwrap();
    let unlisted = job();
    let guard = Guard::new(&unlisted.work, &unlisted.dataset_dir);
    let fake = ImportFake::new(12, 0);
    let ctx = TaskContext {
        runner: &fake,
        fetcher: &fake,
    };
    unlisted.stages(ctx, &mut |_| {}, &guard).unwrap_err();
    let said = guard.notes().join("; ");
    let tag = write::tag_of(&unlisted.id);
    assert!(
        said.contains("the list of imports could not be written; before you import this URL again")
            && said.contains(&format!("_imp-{tag}- in their names")),
        "{said}"
    );
    std::fs::remove_dir(&list).unwrap();
    std::fs::write(&list, lines).unwrap();
    // One that is not stopped says nothing of it.
    let out = run(&job(), &ImportFake::new(12, 0)).0.unwrap();
    assert_eq!(out.result["frames"], 12);
    assert!(!out.summary.contains("again"), "{}", out.summary);
}

/// An import that failed, or stopped before a video was finished, locks nobody out of that video.
#[test]
fn a_video_an_import_did_not_finish_can_be_imported_again() {
    // The frames of the stopped import are known again by their time.
    let _zone = ZoneSet::new("utc");
    let t = TempDir::new("import-unfinished");
    let clips = t.join("clips");
    clip(&clips, "Yard.20240315_083012.mp4", "one");
    clip(&clips, "Yard.20240316_083012.mp4", "two");
    let job = || planned(&t, ImportSource::Path(clips.clone()), None);
    let failing = ImportFake {
        fail_on: Some("Yard"),
        ..ImportFake::new(8, 0)
    };
    assert!(run(&job(), &failing).0.is_err());
    // Stopped at the tenth of sixteen frames: the first video is in, two frames of the second are.
    let first = job();
    let guard = Guard::new(&first.work, &first.dataset_dir);
    let fake = ImportFake::new(8, 0);
    let out = first
        .stages(
            TaskContext {
                runner: &fake,
                fetcher: &fake,
            },
            &mut |p| {
                if let TaskReport::Stage { detail, .. } = p
                    && detail == "10 of 16 frames written"
                {
                    guard.stop.store(true, Ordering::SeqCst);
                }
            },
            &guard,
        )
        .unwrap();
    assert_eq!(
        extracted(&fake).0,
        2,
        "the failed import counts for neither"
    );
    assert_eq!(out.result["frames"], 10, "{}", out.summary);
    let dir = t.join("dataset");
    let videos = &write::read_imports(&dir)[0].videos;
    assert_eq!(videos.len(), 1, "{videos:?}");
    assert_eq!(videos[0].name, "Yard.20240315_083012.mp4");
    assert_eq!(videos[0].frames.len(), 8);
    let fake = ImportFake::new(8, 0);
    let out = run(&job(), &fake).0.unwrap();
    assert_eq!(extracted(&fake).0, 1, "the second video only");
    assert_eq!(
        out.result["frames"], 6,
        "the frames it lacked: {}",
        out.summary
    );
    assert_eq!(records(&dir).len(), 16);
    // The record has all eight, also the two the stopped import had written, but counts what it wrote.
    let lines = write::read_imports(&dir);
    let (last, second) = (&lines[1], &lines[1].videos[0]);
    assert_eq!((last.frames, second.frames.len()), (6, 8));
    let other = |fake: &ImportFake| import(&t, &clips, Some("other"), fake).0;
    let id = format!("_imp-{}-", last.id.rsplit('-').next().unwrap());
    let wrote: Vec<&String> = second.frames.iter().filter(|r| r.contains(&id)).collect();
    assert_eq!(wrote.len(), 6);
    for rel in wrote {
        for ext in ["jpg", "json"] {
            std::fs::remove_file(dir.join(rel).with_extension(ext)).unwrap();
        }
    }
    assert_eq!(
        other(&ImportFake::new(8, 0)).result["frames"],
        0,
        "two frames of the second video are still there"
    );
    // Without the list (or from before 0.3.1) the frames are known by their time, and the videos are
    // recorded then: a line that counts no frame.
    std::fs::remove_file(dir.join(write::IMPORTS_FILE)).unwrap();
    let out = run(&job(), &ImportFake::new(8, 0)).0.unwrap();
    assert_eq!(
        out.result["frames"], 6,
        "those deleted above: {}",
        out.summary
    );
    std::fs::remove_file(dir.join(write::IMPORTS_FILE)).unwrap();
    let out = run(&job(), &ImportFake::new(8, 0)).0.unwrap();
    assert_eq!(out.result["frames"], 0, "{}", out.summary);
    let line = &write::read_imports(&dir)[0];
    let held: Vec<usize> = line.videos.iter().map(|v| v.frames.len()).collect();
    assert_eq!((line.frames, held), (0, vec![8, 8]));
    assert_eq!(other(&ImportFake::new(8, 0)).result["frames"], 0);
}

/// A video of which a kept frame was not found again at full resolution is not finished: importing it
/// again brings the frame that lacks.
#[test]
fn a_video_that_lacks_a_frame_can_be_imported_again() {
    let t = TempDir::new("import-lacks");
    let path = clip(&t, "a/clip.mp4", "the yard");
    let broken = ImportFake {
        missing: vec!["f_000001.jpg"],
        ..ImportFake::new(3, 0)
    };
    assert_eq!(import(&t, &path, None, &broken).0.result["frames"], 2);
    let dir = t.join("dataset");
    assert!(write::read_imports(&dir)[0].videos.is_empty());
    let (out, _) = import(&t, &path, None, &ImportFake::new(3, 0));
    assert_eq!(out.result["frames"], 1, "{}", out.summary);
    assert_eq!(write::read_imports(&dir)[1].videos[0].frames.len(), 3);
    let (out, _) = import(&t, &path, None, &ImportFake::new(3, 0));
    assert!(out.summary.starts_with("nothing new"), "{}", out.summary);
}

/// The way to import a video again, as the sentence says it: delete the frames it left. Then the newer
/// import counts. A damaged line in the list is said and costs no other line.
#[test]
fn a_video_whose_frames_were_deleted_can_be_imported_again() {
    let t = TempDir::new("import-deleted");
    let path = clip(&t, "a/clip.mp4", "the yard");
    let dir = t.join("dataset");
    let (out, _) = import(&t, &path, None, &ImportFake::new(3, 0));
    assert_eq!(out.result["frames"], 3);
    let frames = write::read_imports(&dir)[0].videos[0].frames.clone();
    for (i, rel) in frames.iter().enumerate() {
        let (out, _) = import(&t, &path, None, &ImportFake::new(3, 0));
        assert_eq!(out.result["frames"], 0, "{i} of 3 deleted");
        for ext in ["jpg", "json"] {
            std::fs::remove_file(dir.join(rel).with_extension(ext)).unwrap();
        }
    }
    let (out, _) = import(&t, &path, None, &ImportFake::new(3, 0));
    assert_eq!(out.result["frames"], 3, "{}", out.summary);
    let list = dir.join(write::IMPORTS_FILE);
    let mut text = std::fs::read_to_string(&list).unwrap();
    text.push_str("{\"id\":\"cut o\n");
    std::fs::write(&list, &text).unwrap();
    let (out, _) = import(&t, &path, None, &ImportFake::new(3, 0));
    assert!(out.summary.starts_with("nothing new"), "{}", out.summary);
    let said = warnings(&out.result);
    assert!(
        said[0].contains("could not be read in full, so a video that was imported before may"),
        "{said:?}"
    );
    assert_eq!(std::fs::read_to_string(&list).unwrap(), text, "left alone");
    // Not said of an import without a video.
    std::fs::create_dir_all(t.join("snaps")).unwrap();
    std::fs::write(t.join("snaps/s.jpg"), jpeg(5, false)).unwrap();
    let (out, _) = import(&t, &t.join("snaps"), None, &ImportFake::new(0, 0));
    assert_eq!(warnings(&out.result), Vec::<String>::new());
}

/// The parts of a recording all carry its start time: a part that is skipped still counts for where the
/// next ones start.
#[test]
fn a_skipped_part_of_a_recording_keeps_its_time() {
    let _zone = ZoneSet::new("utc");
    let t = TempDir::new("import-skipped-part");
    let part = |k: u32| format!("clips/Back.20261010_160000_{k}.mp4");
    let fake = || ImportFake {
        duration: Some(60.0),
        ..ImportFake::new(2, 0)
    };
    import(&t, &clip(&t, &part(1), "part 1"), None, &fake());
    clip(&t, &part(2), "part 2");
    let (out, _) = import(&t, &t.join("clips"), None, &fake());
    assert_eq!(out.result["skipped_videos"].as_array().unwrap().len(), 1);
    let mut stamps: Vec<String> = records(&t.join("dataset"))
        .into_iter()
        .map(|r| r.timestamp)
        .collect();
    stamps.sort();
    let minutes: Vec<&str> = stamps.iter().map(|s| &s[..16]).collect();
    assert_eq!(
        minutes,
        [
            "2026-10-10T16:00",
            "2026-10-10T16:00",
            "2026-10-10T16:01",
            "2026-10-10T16:01"
        ]
    );
}
