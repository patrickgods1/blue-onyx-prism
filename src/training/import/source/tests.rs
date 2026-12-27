//! Tests of what an import reads ([`super`]): licences, the times and cameras in file names and the
//! folder walk.

use super::*;

#[test]
fn licence_confirmation_is_required_for_files_and_urls() {
    let url = ImportSource::Url("https://example.com/v.mp4".into());
    let path = ImportSource::Path("clip.mp4".into());
    let ds = ImportSource::Dataset("meva-sample".into());
    assert!(
        check_license(&url, None, true)
            .unwrap_err()
            .to_string()
            .contains("--license")
    );
    assert!(
        check_license(&url, Some("CC BY 4.0"), false)
            .unwrap_err()
            .to_string()
            .contains("--confirm-license")
    );
    assert_eq!(
        check_license(&url, Some(" CC BY 4.0 "), true).unwrap(),
        "CC BY 4.0"
    );
    assert!(check_license(&path, None, false).is_err());
    assert_eq!(check_license(&path, None, true).unwrap(), "own footage");
    assert_eq!(check_license(&ds, None, false).unwrap(), "");
    assert!(check_license(&url, Some("a\nb"), true).is_err());
}

#[test]
fn blue_iris_and_meva_names() {
    use crate::clock::Zone;
    let utc = Zone::Utc;
    let t = blue_iris_time("Driveway.20240315_083012.mp4", utc).unwrap();
    assert_eq!(t.to_rfc3339(), "2024-03-15T08:30:12+00:00");
    // Blue Iris writes its computer's wall time: read in the configured zone.
    let la: Zone = "America/Los_Angeles".parse().unwrap();
    let t = blue_iris_time("Driveway.20240315_083012.mp4", la).unwrap();
    assert_eq!(t.to_rfc3339(), "2024-03-15T15:30:12+00:00", "PDT, -07:00");
    let t = blue_iris_time("Driveway.20240115_083012.mp4", la).unwrap();
    assert_eq!(t.to_rfc3339(), "2024-01-15T16:30:12+00:00", "PST, -08:00");
    let ist: Zone = "+05:30".parse().unwrap();
    let t = blue_iris_time("Driveway.20240315_083012.mp4", ist).unwrap();
    assert_eq!(t.to_rfc3339(), "2024-03-15T03:00:12+00:00");
    // The fold night (01:30 twice): the earlier, PDT; the gap night's 02:30 is 03:30 PDT.
    let t = blue_iris_time("Cam.20261101_013000.mp4", la).unwrap();
    assert_eq!(t.to_rfc3339(), "2026-11-01T08:30:00+00:00");
    let t = blue_iris_time("Cam.20260308_023000.mp4", la).unwrap();
    assert_eq!(t.to_rfc3339(), "2026-03-08T10:30:00+00:00");
    // The frame's stem names the same wall time back.
    assert_eq!(
        la.frame_stamp(blue_iris_time("Cam.20261116_140211.mp4", la).unwrap()),
        "20261116T140211000-0800"
    );
    assert!(
        blue_iris_time(
            "D:\\BlueIris\\Alerts\\Cam1.20240315_083012.123456.3-1.jpg",
            utc
        )
        .is_some()
    );
    assert!(
        blue_iris_time("Cam1.20241315_083012.mp4", utc).is_none(),
        "month 13"
    );
    assert!(blue_iris_time("clip.mp4", utc).is_none());
    let seg = "/v/Export/Back.20261010_160000_12.mp4";
    assert!(blue_iris_time(seg, la).is_some());
    assert_eq!(
        blue_iris_segment(seg),
        Some(("/v/Export/Back.20261010_160000", 12))
    );
    assert_eq!(
        blue_iris_segment("D:\\Clips\\Front Door.20261010_160000_1.mp4"),
        Some(("D:\\Clips\\Front Door.20261010_160000", 1))
    );
    for other in [
        "Driveway.20240315_083012.mp4",
        "Cam1.20240315_083012.123456.3-1.jpg",
        "Back.20261010_160000_.mp4",
        "Back.20261010_160000_x1.mp4",
        "Back.20261010_160000_123456.mp4",
        "20261010_160000_3.mp4",
        "clip.mp4",
    ] {
        assert_eq!(blue_iris_segment(other), None, "{other}");
    }
    let m = meva_time("2018-03-11.23-55-00.00-00-00.school.G639.r13.avi").unwrap();
    assert_eq!(m.to_rfc3339(), "2018-03-11T23:55:00+00:00");
    assert_eq!(
        camera_of(Path::new("/x/Driveway.20240315_083012.mp4"), None),
        "driveway"
    );
    assert_eq!(
        camera_of(
            Path::new("2018-03-11.23-55-00.00-00-00.school.G639.r13.avi"),
            None
        ),
        "meva-school-g639"
    );
    assert_eq!(camera_of(Path::new("image.jpg"), None), "import");
    assert_eq!(
        camera_of(Path::new("a.mp4"), Some("Back Yard")),
        "back_yard"
    );
    // QA-186: a typed Windows device name keeps its digit, so the folder gets a `_`.
    assert_ne!(camera_of(Path::new("a.mp4"), Some("COM1")), "com1");
    assert_eq!(camera_of(Path::new("a.mp4"), Some("COM1")), "com1_");
    assert_eq!(
        camera_of(Path::new("/x/Nul.20240315_083012.mp4"), None),
        "nul_"
    );
}

#[test]
fn discover_lists_videos_images_and_explains_bvr() {
    let dir = crate::test_dirs::TempDir::new("import-src");
    std::fs::create_dir_all(dir.join("Clips/sub")).unwrap();
    std::fs::create_dir_all(dir.join(".hidden")).unwrap();
    for f in [
        "Clips/Drive.20240101_010101.mp4",
        "Clips/Drive.20240101_020202.bvr",
        "Clips/sub/b.MKV",
        "Alerts.jpg",
        "notes.txt",
        ".hidden/x.mp4",
    ] {
        std::fs::write(dir.join(f), b"x").unwrap();
    }
    let d = discover(&dir).unwrap();
    assert_eq!(d.videos.len(), 2);
    assert_eq!(d.images, [dir.join("Alerts.jpg")]);
    assert_eq!((d.bvr, d.other), (1, 1));
    assert!(d.warnings()[0].contains("export the clips to MP4"));
    let one = discover(&dir.join("Clips/sub/b.MKV")).unwrap();
    assert_eq!(one.videos.len(), 1);
    let e = discover(&dir.join("Clips/Drive.20240101_020202.bvr")).unwrap_err();
    assert!(e.to_string().contains(".bvr"), "{e}");
    assert!(discover(&dir.join("notes.txt")).is_err());
    assert!(discover(&dir.join("missing")).is_err());
}

#[test]
fn a_budget_stops_the_walk_without_reading_further_folders() {
    let dir = crate::test_dirs::TempDir::new("import-budget");
    // 30 folders of one clip each, plus a notes file.
    for i in 0..30 {
        let sub = dir.join(format!("d{i:02}"));
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("Cam.20240101_010101.mp4"), b"vid").unwrap();
    }
    std::fs::write(dir.join("notes.txt"), b"x").unwrap();
    let all = discover_with(
        &dir,
        &Budget {
            sizes: true,
            ..Budget::default()
        },
    )
    .unwrap();
    assert_eq!((all.videos.len(), all.dirs, all.truncated), (30, 31, false));
    assert_eq!(all.stopped, None);
    assert_eq!(all.bytes, 90);
    // At most 5 folders read: the root and 4 sub-folders.
    let d = discover_with(
        &dir,
        &Budget {
            max_dirs: Some(5),
            sizes: true,
            ..Budget::default()
        },
    )
    .unwrap();
    assert_eq!((d.videos.len(), d.dirs), (4, 5));
    assert_eq!(d.stopped, Some(Stop::Folders));
    assert!(d.truncated);
    assert_eq!(d.bytes, 12);
    assert!(
        d.warnings()[0].contains("first 5 folders"),
        "{:?}",
        d.warnings()
    );
    // A deadline in the past reads nothing; with nothing found that is an error that says
    // the folder is large.
    let e = discover_with(
        &dir,
        &Budget {
            deadline: Some(std::time::Instant::now()),
            ..Budget::default()
        },
    )
    .unwrap_err();
    assert!(e.to_string().contains("is a large folder"), "{e}");
    // A cancelled walk answers what it has, without an error.
    let yes = || true;
    let c = discover_with(
        &dir,
        &Budget {
            cancel: Some(&yes),
            ..Budget::default()
        },
    )
    .unwrap();
    assert_eq!(
        (c.stopped, c.dirs, c.videos.len()),
        (Some(Stop::Cancelled), 0, 0)
    );
}

#[test]
fn the_file_cap_stops_at_once_and_only_claims_more_when_there_is_more() {
    let dir = crate::test_dirs::TempDir::new("import-cap");
    std::fs::create_dir_all(dir.join("a")).unwrap();
    for i in 0..10 {
        std::fs::write(dir.join("a").join(format!("{i:02}.jpg")), b"").unwrap();
    }
    let cap = |n| Budget {
        max_files: Some(n),
        ..Budget::default()
    };
    // Exactly the cap: not truncated.
    let d = discover_with(&dir, &cap(10)).unwrap();
    assert_eq!((d.images.len(), d.truncated), (10, false));
    // Entries left in the folder: more.
    let d = discover_with(&dir, &cap(4)).unwrap();
    assert_eq!((d.images.len(), d.stopped), (4, Some(Stop::Files)));
    // Folders are read last-sorted first: `a`, then `0extra`, which is never read once `a`
    // fills the cap (the walk stops at once), yet makes it "more".
    std::fs::create_dir_all(dir.join("0extra/c")).unwrap();
    std::fs::write(dir.join("0extra/c/x.mp4"), b"").unwrap();
    let d = discover_with(&dir, &cap(10)).unwrap();
    assert_eq!((d.images.len(), d.videos.len()), (10, 0));
    assert_eq!(d.stopped, Some(Stop::Files));
    assert_eq!(d.dirs, 2, "the root and `a` only");
    assert!(
        d.warnings()[0].contains("only the first 20000"),
        "{:?}",
        d.warnings()
    );
    // Without the cap everything is listed.
    let d = discover(&dir).unwrap();
    assert_eq!((d.images.len(), d.videos.len(), d.dirs), (10, 1, 4));
}

/// A folder that cannot be listed is not an empty one: below the path it is counted, the path itself
/// is an error that says why.
#[cfg(unix)]
#[test]
fn folders_that_cannot_be_read_are_counted_and_the_path_itself_is_an_error() {
    use std::os::unix::fs::PermissionsExt as _;
    let closed = |dir: &Path| {
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o000)).unwrap();
    };
    let t = crate::test_dirs::TempDir::new("import-closed");
    let sub = t.join("closed");
    std::fs::create_dir(&sub).unwrap();
    std::fs::write(sub.join("Cam.20240101_010101.mp4"), b"vid").unwrap();
    std::fs::write(t.join("Cam.20240101_020202.mp4"), b"vid").unwrap();
    closed(&sub);
    if std::fs::read_dir(&sub).is_ok() {
        // Root reads everything.
        return;
    }
    let d = discover(&t).unwrap();
    assert_eq!((d.videos.len(), d.unreadable), (1, 1));
    assert_eq!(
        d.warnings(),
        ["1 file(s) or folder(s) could not be read and are left out"]
    );
    // Said beside "nothing found" too.
    std::fs::remove_file(t.join("Cam.20240101_020202.mp4")).unwrap();
    let e = discover(&t).unwrap_err().to_string();
    assert!(
        e.contains("has no video") && e.contains("could not be read"),
        "{e}"
    );
    let e = discover(&sub).unwrap_err().to_string();
    assert!(
        e.starts_with(&format!("cannot read {}: ", sub.display())),
        "{e}"
    );
}

/// Our own folders are left out of a folder that holds them, also behind a link; a path that is one of
/// them or lies in one is refused with what to do.
#[test]
fn our_own_folders_are_never_read() {
    let t = crate::test_dirs::TempDir::new("import-own");
    for f in ["a.jpg", "clips/b.jpg", "ours/day/c.jpg", "ours2/d.jpg"] {
        let f = t.join(f);
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(f, b"x").unwrap();
    }
    let own = |dir: &str| {
        vec![
            Own {
                kind: OwnKind::Dataset,
                dir: t.join(dir),
            },
            Own {
                kind: OwnKind::Training,
                dir: t.join("not/there/yet"),
            },
        ]
    };
    let read = |path: &Path, own: &[Own]| {
        discover_with(
            path,
            &Budget {
                own,
                ..Budget::default()
            },
        )
    };
    let d = read(&t, &own("ours")).unwrap();
    // `ours2` only starts like it.
    assert_eq!(
        d.images,
        [
            t.join("a.jpg"),
            t.join("clips/b.jpg"),
            t.join("ours2/d.jpg")
        ]
    );
    assert_eq!(
        d.warnings(),
        ["left out, so that no picture comes in twice: the dataset folder"]
    );
    let refused = |path: &Path, own: &[Own], says: &str| {
        let e = read(path, own).unwrap_err().to_string();
        assert!(e.contains(says) && e.contains("outside it"), "{e}");
    };
    refused(&t.join("ours"), &own("ours"), "is the dataset folder");
    refused(
        &t.join("ours/day"),
        &own("ours"),
        "is in the dataset folder (",
    );
    refused(
        &t.join("ours/day/c.jpg"),
        &own("ours"),
        "is in the dataset folder (",
    );
    #[cfg(unix)]
    {
        let link = t.join("link");
        std::os::unix::fs::symlink(t.join("ours"), &link).unwrap();
        // The setting names the link, the import the folder, and the other way round.
        assert_eq!(read(&t, &own("link")).unwrap().images.len(), 3);
        refused(
            &t.join("ours/day"),
            &own("link"),
            "is in the dataset folder (",
        );
        refused(&link, &own("ours"), "is the dataset folder");
    }
}

/// A drive that goes while its folders are listed leaves no short list, but an error.
#[test]
fn a_folder_that_goes_while_it_is_listed_is_an_error() {
    let t = crate::test_dirs::TempDir::new("import-goes");
    let clips = t.join("clips");
    std::fs::create_dir_all(clips.join("sub")).unwrap();
    std::fs::write(clips.join("Cam.20240101_010101.mp4"), b"vid").unwrap();
    std::fs::write(clips.join("sub/Cam.20240101_020202.mp4"), b"vid").unwrap();
    // Asked before each folder: it goes between the first and the second.
    let asked = std::sync::atomic::AtomicUsize::new(0);
    let goes = || {
        if asked.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 1 {
            std::fs::remove_dir_all(&clips).unwrap();
        }
        false
    };
    let budget = Budget {
        cancel: Some(&goes),
        ..Budget::default()
    };
    let e = discover_with(&clips, &budget).unwrap_err().to_string();
    assert!(
        e.starts_with(&format!("cannot read {}: ", clips.display())),
        "{e}"
    );
}

#[test]
fn segments_of_one_recording_follow_each_other() {
    // Out of order, a gap (no part 3), another recording, another folder, a plain clip and a
    // part of unknown length.
    let v = [
        ("/e/Back.20261010_160000_2.mp4", Some(63.3)),
        ("/e/Back.20261010_160000_1.mp4", Some(35.9)),
        ("/e/Back.20261010_160000_4.mp4", Some(64.0)),
        ("/e/Back.20261010_170042_1.mp4", Some(60.0)),
        ("/e/Back.20261010_170042_2.mp4", None),
        ("/e/Back.20261010_170042_3.mp4", Some(60.0)),
        ("/f/Back.20261010_160000_2.mp4", Some(10.0)),
        ("/e/Driveway.20261010_160000.mp4", Some(300.0)),
    ];
    let o = segment_offsets(&v);
    let want = [35.9, 0.0, 35.9 + 63.3, 0.0, 60.0, 60.0, 0.0, 0.0];
    assert_eq!(o.len(), want.len());
    for (i, (a, b)) in o.iter().zip(want).enumerate() {
        assert!((a - b).abs() < 1e-9, "{i}: {a} != {b}");
    }
    assert!(segment_offsets(&[]).is_empty());
}

/// The folder under review and the one the frames are saved to can be a person's own folder with clips in
/// it: only the frames in it are ours. Each refusal says which folder it is and what to do.
#[test]
fn clips_beside_the_frames_are_read() {
    let t = crate::test_dirs::TempDir::new("import-beside");
    for f in [
        "front/a.mp4",
        "b.mp4",
        "day/yard/2024-03-15/c.jpg",
        "night/yard/d.jpg",
    ] {
        let f = t.join(f);
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(f, b"x").unwrap();
    }
    let dir = t.display();
    for (kind, left_out, why) in [
        (
            OwnKind::Review,
            "the frames in the folder under review",
            format!(
                "is where the frames of the folder under review ({dir}) are, which are in use already: \
                 choose a video or folder outside {}, so that no picture comes in twice",
                t.join("day").display()
            ),
        ),
        (
            OwnKind::SavedTo,
            "the frames in the folder they are saved to",
            format!(
                "is where the frames of imports into {dir} are saved: choose a video or folder outside \
                 {}, or save the frames to another folder, so that no picture comes in twice",
                t.join("day").display()
            ),
        ),
    ] {
        let own = [Own {
            kind,
            dir: t.to_path_buf(),
        }];
        let read = |path: &Path| {
            discover_with(
                path,
                &Budget {
                    own: &own,
                    ..Budget::default()
                },
            )
        };
        let d = read(&t).unwrap();
        assert_eq!(d.videos, [t.join("b.mp4"), t.join("front/a.mp4")]);
        assert!(d.images.is_empty(), "{:?}", d.images);
        assert_eq!(
            d.warnings(),
            [format!(
                "left out, so that no picture comes in twice: {left_out}"
            )]
        );
        assert_eq!(read(&t.join("front")).unwrap().videos.len(), 1);
        assert_eq!(read(&t.join("b.mp4")).unwrap().videos.len(), 1);
        for ours in ["day", "day/yard"] {
            let ours = t.join(ours);
            assert_eq!(
                read(&ours).unwrap_err().to_string(),
                format!("{} {why}", ours.display())
            );
        }
    }
}
