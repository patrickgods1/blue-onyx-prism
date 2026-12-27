//! Tests of the import preview ([`super`]): what it counts, large folders, and a newer preview that
//! replaces a running one.

use super::*;

#[test]
fn a_folder_preview_counts_cameras_bytes_and_skips() {
    let dir = crate::test_dirs::TempDir::new("import-preview");
    std::fs::create_dir_all(dir.join("Clips")).unwrap();
    for (i, (f, n)) in [
        ("Clips/Drive.20240101_010101.mp4", 1000),
        ("Clips/Drive.20240101_020202.mp4", 1000),
        ("Clips/Porch.20240101_010101.mkv", 500),
        ("Clips/Porch.20240101_020202.bvr", 10),
        ("a.jpg", 20),
        ("notes.txt", 5),
    ]
    .into_iter()
    .enumerate()
    {
        std::fs::write(dir.join(f), vec![u8::try_from(i).unwrap(); n]).unwrap();
    }
    let p = preview(&dir, None, 0).unwrap();
    assert_eq!((p.videos, p.images, p.bvr, p.other), (3, 1, 1, 1));
    assert_eq!(
        p.cameras,
        [
            CameraVideos {
                camera: "drive".into(),
                videos: 2
            },
            CameraVideos {
                camera: "porch".into(),
                videos: 1
            }
        ]
    );
    assert_eq!(p.bytes, 2520);
    assert_eq!(p.per_video, DEFAULT_MAX_CANDIDATES);
    assert_eq!(p.images_used, 1);
    assert_eq!(
        p.summary,
        "3 videos from 2 cameras, 1 image (3 kB); 1 .bvr skipped; up to 1,500 frames per video"
    );
    assert!(p.warnings[0].contains(".bvr"));
    // One camera given: one folder; a smaller cap shows.
    let p = preview(&dir, Some("Yard"), 100).unwrap();
    assert_eq!(p.cameras.len(), 1);
    assert!(p.summary.contains("from 1 camera,"), "{}", p.summary);
    assert!(
        p.summary.ends_with("up to 100 frames per video"),
        "{}",
        p.summary
    );
    // JSON for the page.
    let v = serde_json::to_value(&p).unwrap();
    assert_eq!(v["cameras"][0]["camera"], "yard");
    assert_eq!(v["per_video"], 100);
    assert!(preview(&dir.join("missing"), None, 0).is_err());
}

#[test]
fn a_large_folder_preview_says_what_it_counted() {
    let dir = crate::test_dirs::TempDir::new("import-large");
    for i in 0..6 {
        let sub = dir.join(format!("d{i}"));
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join(format!("Cam.2024010{i}_010101.mp4")), [b'a' + i]).unwrap();
    }
    let folders = source::Budget {
        max_dirs: Some(3),
        sizes: true,
        ..source::Budget::default()
    };
    let p = preview_with(&dir, None, 0, &folders, None).unwrap();
    assert!(p.truncated);
    assert!(
        p.summary.starts_with(
            "large folder: counted the first 2 videos and images in 3 folders (the preview \
                 stops there): 2 videos from 1 camera"
        ),
        "{}",
        p.summary
    );
    let files = source::Budget {
        max_files: Some(4),
        sizes: true,
        ..source::Budget::default()
    };
    let p = preview_with(&dir, None, 0, &files, None).unwrap();
    assert!(
        p.summary
            .starts_with("large folder: 4+ videos and images, counted the first 4: 4 videos"),
        "{}",
        p.summary
    );
    assert_eq!(p.bytes, 4);
    let late = source::Budget {
        deadline: Some(Instant::now()),
        ..source::Budget::default()
    };
    let e = preview_with(&dir, None, 0, &late, None).unwrap_err();
    assert!(e.to_string().contains("large folder"), "{e}");
    let stop = || true;
    let cancelled = source::Budget {
        cancel: Some(&stop),
        ..source::Budget::default()
    };
    let e = preview_with(&dir, None, 0, &cancelled, None).unwrap_err();
    assert_eq!(e.downcast_ref::<Busy>(), Some(&Busy));
}

/// The videos the import would skip are named and not counted: one of an earlier import into the folder
/// the frames go to, and a second copy in the path. A size of its own is enough to be new.
#[test]
fn a_preview_leaves_out_the_videos_that_are_in_already() {
    let t = crate::test_dirs::TempDir::new("import-preview-copies");
    let clips = t.join("clips");
    std::fs::create_dir_all(&clips).unwrap();
    for (f, bytes) in [
        ("Drive.20240101_010101.mp4", "old"),
        ("Drive.20240101_020202.mp4", "new one"),
        ("Porch.20240101_010101.mp4", "twice"),
        ("Porch.20240101_020202.mp4", "twice"),
    ] {
        std::fs::write(clips.join(f), bytes).unwrap();
    }
    let dataset = t.join("dataset");
    let rel = "day/drive/2024-01-01/20240101T010101000Z_imp-ab12-00000.jpg";
    std::fs::create_dir_all(dataset.join(rel).parent().unwrap()).unwrap();
    std::fs::write(dataset.join(rel), b"x").unwrap();
    std::fs::write(dataset.join(rel).with_extension("json"), b"{}").unwrap();
    let line = super::super::write::ImportLine {
        id: "20261220-120000-ab12".into(),
        created: "2026-12-20T12:00:00Z".into(),
        source: "clip.mp4".into(),
        kind: "path".into(),
        license: "l".into(),
        attribution: None,
        frames: 1,
        cameras: vec![],
        scenes: Default::default(),
        videos: vec![super::super::write::ImportedVideo {
            name: "clip.mp4".into(),
            camera: "drive".into(),
            print: repeats::print_of(&clips.join("Drive.20240101_010101.mp4"), &|| false),
            site: None,
            seconds: None,
            frames: vec![rel.into()],
        }],
    };
    super::super::write::append_import(&dataset, &line).unwrap();
    let budget = source::Budget {
        sizes: true,
        ..source::Budget::default()
    };
    let p = preview_with(&clips, None, 0, &budget, Some(&dataset)).unwrap();
    assert_eq!((p.videos, p.copies, p.bytes), (2, 2, 12), "{p:?}");
    assert_eq!(p.cameras.iter().map(|c| c.videos).sum::<usize>(), 2);
    assert_eq!(
        p.summary,
        "2 videos from 2 cameras (12 bytes); 2 copies skipped; up to 1,500 frames per video"
            .replace("12 bytes", &p.size)
    );
    let said = p.warnings.join("\n");
    assert!(
        said.contains("2 videos skipped, so their frames are not used for both training and testing: ")
            && said.contains("Drive.20240101_010101.mp4 is the same video as clip.mp4, imported on ")
            && said.contains(
                "Porch.20240101_020202.mp4 is the same video as Porch.20240101_010101.mp4 in this import"
            ),
        "{said}"
    );
    // Another folder for the frames: nothing was imported into it.
    let p = preview_with(&clips, None, 0, &budget, Some(&t.join("other"))).unwrap();
    assert_eq!((p.videos, p.copies), (3, 1));
    // Nothing else there.
    let one = clips.join("Drive.20240101_010101.mp4");
    let p = preview_with(&one, None, 0, &budget, Some(&dataset)).unwrap();
    assert_eq!(p.summary, "nothing new to import; 1 copy skipped");
    assert!(
        p.warnings[0].contains("again, first delete the frames it left, the .jpg and the .json ")
    );
}

/// One walk at a time: a newer request stops the running walk (which answers busy) and runs
/// right after it; a request superseded while it waits answers busy at once.
#[test]
fn a_newer_preview_supersedes_the_running_one() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    let sf = Arc::new(SingleFlight::new());
    let walking = Arc::new(AtomicBool::new(false));
    // A walk that runs until it is cancelled.
    let (s1, w1) = (sf.clone(), walking.clone());
    let first = std::thread::spawn(move || {
        s1.run::<()>(|cancel| {
            w1.store(true, Ordering::SeqCst);
            let t = Instant::now();
            while !cancel() {
                assert!(t.elapsed() < Duration::from_secs(10), "never cancelled");
                std::thread::sleep(Duration::from_millis(1));
            }
            bail!(Busy)
        })
    });
    let t = Instant::now();
    while !walking.load(Ordering::SeqCst) {
        assert!(t.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(1));
    }
    let started = Instant::now();
    let second = sf.run(|cancel| Ok(cancel()));
    assert!(!second.unwrap(), "ran, not cancelled");
    assert!(started.elapsed() < PREVIEW_TIME, "{:?}", started.elapsed());
    let e = first.join().unwrap().unwrap_err();
    assert_eq!(e.downcast_ref::<Busy>(), Some(&Busy));

    // Waiting behind a walk that never lets go: busy after the wait budget.
    let sf = SingleFlight::new();
    let held = sf.walk.lock().unwrap();
    let t = Instant::now();
    let e = sf.run(|_| Ok(())).unwrap_err();
    assert!(e.downcast_ref::<Busy>().is_some());
    assert!(t.elapsed() >= PREVIEW_TIME, "{:?}", t.elapsed());
    // Superseded while waiting: busy at once. The bump must come after the waiter's own
    // `fetch_add` (a bump before it would make the waiter the newest request, which then
    // waits out the whole budget), so wait until `latest` shows it.
    let before = sf.latest.load(Ordering::SeqCst);
    std::thread::scope(|s| {
        let waiter = s.spawn(|| sf.run(|_| Ok::<(), anyhow::Error>(())));
        let t = Instant::now();
        while sf.latest.load(Ordering::SeqCst) == before {
            assert!(
                t.elapsed() < Duration::from_secs(10),
                "the waiter never asked"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        // Now waiting on the held walk (or about to): a newer request supersedes it.
        std::thread::sleep(Duration::from_millis(20));
        sf.latest.fetch_add(1, Ordering::SeqCst);
        let t = Instant::now();
        assert!(
            waiter
                .join()
                .unwrap()
                .unwrap_err()
                .downcast_ref::<Busy>()
                .is_some()
        );
        assert!(t.elapsed() < Duration::from_secs(1));
    });
    drop(held);
    // Free again.
    assert!(sf.run(|_| Ok(1)).is_ok());
}
