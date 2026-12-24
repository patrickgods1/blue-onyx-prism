//! Tests of the dataset folder's layout ([`super`]): the frame writer, folder names and stems, the
//! index lines and the review queue file.

use super::*;

/// A 16x8 JPEG.
fn small_jpeg() -> Vec<u8> {
    let img = crate::image::RgbImage {
        width: 16,
        height: 8,
        rgb: (0..16 * 8 * 3).map(|i| (i % 251) as u8).collect(),
    };
    crate::image::encode_jpeg(&img, 90).unwrap()
}

fn frame_record() -> Record {
    Record {
        camera: "cam".into(),
        scene: "day".into(),
        ..super::super::record::empty_record()
    }
}

/// The file names in `day`, sorted (none when it is missing).
fn names_in(day: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(day)
        .map(|r| {
            r.flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

/// A dataset copied from a Mac to exFAT holds a `._<name>` AppleDouble file beside every file
/// (and `.DS_Store`). They are no frames, strays, label files or prunable images: nothing
/// lists, reads or deletes them, and a frame beside them is handled as before.
#[test]
fn files_another_os_left_are_skipped_and_kept() {
    assert!(is_os_metadata("._20261124T000000000Z_a.labels.json"));
    assert!(is_os_metadata(".DS_Store"));
    assert!(!is_os_metadata("20261124T000000000Z_a.jpg"));
    assert!(!is_os_metadata(".index.lock"));

    let root = crate::test_dirs::TempDir::new("os-metadata");
    let day = root.join("day/cam/2026-11-24");
    let stem = "20261124T000000000Z_a";
    write_frame(&day, stem, &small_jpeg(), &mut frame_record()).unwrap();
    // AppleDouble header (magic 00 05 16 07, version 2): no JPEG, no JSON.
    let apple_double = [0u8, 5, 22, 7, 0, 2, 0, 0, 0, 0, 0, 0];
    let foreign = [
        format!("._{stem}.jpg"),
        format!("._{stem}.json"),
        format!("._{stem}.labels.json"),
        // An AppleDouble jpg with no label file beside it: once counted as a prunable frame.
        "._20261124T000001000Z_b.jpg".to_string(),
        ".DS_Store".to_string(),
    ];
    for name in &foreign {
        std::fs::write(day.join(name), apple_double).unwrap();
    }
    std::fs::write(root.join("day/._cam"), apple_double).unwrap();
    std::fs::write(root.join(".DS_Store"), apple_double).unwrap();

    let strays = crate::collect::labels::strays::find(&root);
    assert_eq!((strays.count, strays.unlisted), (0, 0), "{strays:?}");
    let scan = crate::collect::labels::scan_labels(&root);
    assert!(scan.files.is_empty() && scan.orphans.is_empty(), "{scan:?}");
    let usage = crate::retention::dataset_usage(&root);
    assert_eq!(usage.protected_frames, 0, "{usage:?}");
    let frame_bytes = std::fs::metadata(day.join(format!("{stem}.jpg")))
        .unwrap()
        .len()
        + std::fs::metadata(day.join(format!("{stem}.json")))
            .unwrap()
            .len();
    assert_eq!(usage.prunable_bytes, frame_bytes, "{usage:?}");

    // A prune down to nothing deletes the frame and none of the other OS's files.
    crate::retention::prune_dataset(&root, 0, 1).unwrap();
    assert!(!day.join(format!("{stem}.jpg")).exists());
    for name in &foreign {
        assert!(day.join(name).is_file(), "{name} kept");
    }
    assert!(root.join("day/._cam").is_file());
    assert!(root.join(".DS_Store").is_file());
}

/// Audit 2026-11 phase 9 (Q:collect-7): the shared writer keeps a JPEG as it is, names the
/// record after the stem, and lists the frame under the dataset's index lock.
#[test]
fn a_frame_is_its_image_its_sidecar_and_an_index_line() {
    let root = crate::test_dirs::TempDir::new("write-frame");
    let day = root.join("day/cam/2026-11-24");
    let jpeg = small_jpeg();
    let mut rec = frame_record();
    let (line, total) = write_frame(&day, "s1", &jpeg, &mut rec).unwrap();
    assert_eq!(rec.id, "s1");
    assert_eq!(
        rec.image,
        super::super::record::ImageInfo {
            file: "s1.jpg".into(),
            bytes: jpeg.len() as u64,
            original: true,
        }
    );
    assert_eq!(std::fs::read(day.join("s1.jpg")).unwrap(), jpeg);
    let side = std::fs::read(day.join("s1.json")).unwrap();
    assert_eq!(side, serde_json::to_vec_pretty(&rec).unwrap());
    assert_eq!(total, (jpeg.len() + side.len()) as u64);
    assert_eq!(line, IndexLine::of(&rec, total));
    assert_eq!(read_index(&day.join(INDEX_FILE)), [line]);
    assert!(root.join(INDEX_LOCK_FILE).is_file(), "the index lock");
    assert_eq!(names_in(&day), ["index.jsonl", "s1.jpg", "s1.json"]);
}

#[test]
fn another_image_is_reencoded_and_one_that_does_not_decode_leaves_no_folder() {
    let root = crate::test_dirs::TempDir::new("write-frame-png");
    let day = root.join("day/cam/2026-11-24");
    let img = crate::image::decode(&small_jpeg()).unwrap();
    let mut png = Vec::new();
    image::write_buffer_with_format(
        &mut std::io::Cursor::new(&mut png),
        &img.rgb,
        img.width,
        img.height,
        image::ExtendedColorType::Rgb8,
        image::ImageFormat::Png,
    )
    .unwrap();
    let mut rec = frame_record();
    write_frame(&day, "p", &png, &mut rec).unwrap();
    let jpg = std::fs::read(day.join("p.jpg")).unwrap();
    assert_eq!(
        jpg,
        crate::image::encode_jpeg(&img, REENCODE_QUALITY).unwrap()
    );
    assert!(!rec.image.original);
    assert_eq!(rec.image.bytes, jpg.len() as u64);
    let other = root.join("night/cam/2026-11-24");
    let e = write_frame(&other, "x", b"not an image", &mut frame_record()).unwrap_err();
    assert!(matches!(e, FrameWriteError::Decode(_)), "{e:?}");
    assert!(
        !other.exists(),
        "no folder for a frame that does not decode"
    );
}

/// Audit 2026-11 phase 9 (Q:collect-7): whichever write fails, the image, the sidecar or the
/// index line, nothing of the frame is left (and the day's other frames stay as they were).
#[test]
fn a_failed_write_leaves_no_part_of_the_frame() {
    let jpeg = small_jpeg();
    for step in [FrameStep::Image, FrameStep::Sidecar, FrameStep::Index] {
        let root = crate::test_dirs::TempDir::new("write-frame-fault");
        let day = root.join("day/cam/2026-11-24");
        write_frame(&day, "before", &jpeg, &mut frame_record()).unwrap();
        fail_frames_at(Some((step, std::io::ErrorKind::StorageFull)));
        let out = write_frame(&day, "s1", &jpeg, &mut frame_record());
        fail_frames_at(None);
        match out {
            Err(FrameWriteError::Io { step: at, error }) => {
                assert_eq!(at, step);
                assert_eq!(error.kind(), std::io::ErrorKind::StorageFull);
            }
            other => panic!("{step:?}: {other:?}"),
        }
        assert_eq!(
            names_in(&day),
            ["before.jpg", "before.json", "index.jsonl"],
            "{step:?}"
        );
        assert_eq!(read_index(&day.join(INDEX_FILE)).len(), 1, "{step:?}");
    }
}

#[test]
fn camera_folder_names() {
    assert_eq!(camera_dir("m|cam:driveway", 10, 10), "driveway");
    assert_eq!(camera_dir("m|cam:Back Yard/../x", 10, 10), "back_yard____x");
    assert_eq!(camera_dir("m|640x480", 640, 480), "frame-640x480");
    assert_eq!(camera_dir("m|cam:...", 4, 3), "frame-4x3");
    assert_eq!(
        camera_dir(&format!("m|cam:{}", "a".repeat(100)), 1, 1).len(),
        64
    );
    assert_eq!(safe_id("ab/../c d"), "abcd");
    assert_eq!(safe_id("../"), "req");
}

// QA-059 / QA-186: a Windows device name never becomes a camera folder, on any OS; folders
// written under such a name before still read.
#[test]
fn camera_folders_are_never_windows_device_names() {
    for n in ["AUX", "con", "Nul", "PRN", "com1", "LPT9"] {
        let d = camera_dir(&format!("m|cam:{n}"), 1, 1);
        assert!(!crate::fsx::is_windows_reserved(&d), "{d}");
        assert!(camera_ok(&d), "{d}");
        assert_eq!(d, format!("{}_", n.to_ascii_lowercase()));
    }
    assert_eq!(camera_dir("m|cam:AUX", 1, 1), "aux_");
    assert_eq!(camera_dir("m|cam:console", 1, 1), "console");
    assert_eq!(camera_dir("m|cam:com10", 1, 1), "com10");
    assert!(camera_ok("aux"));
    assert!(parse_rel("day/aux/2026-01-01/x.jpg").is_some());
}

#[test]
fn relative_paths_are_strict() {
    let ok = "ir/driveway/2026-10-22/20261022T010203004Z_abcd1234.jpg";
    let r = parse_rel(ok).unwrap();
    assert_eq!(r.jpg(), ok);
    assert_eq!(r.json(), ok.replace(".jpg", ".json"));
    for bad in [
        "",
        "ir/driveway/2026-10-22",
        "dusk/driveway/2026-10-22/a.jpg",
        "ir/../2026-10-22/a.jpg",
        "ir/driveway/../a.jpg",
        "ir/driveway/2026-10-22/../../../etc/passwd",
        "ir/drive way/2026-10-22/a.jpg",
        "ir/Driveway/2026-10-22/a.jpg",
        "ir/driveway/2026-1-22/a.jpg",
        "ir/driveway/2026-10-22/a.png",
        "ir/driveway/2026-10-22/.jpg",
        "ir/driveway/2026-10-22/a.b.jpg",
        "/ir/driveway/2026-10-22/a.jpg",
        "ir\\driveway\\2026-10-22\\a.jpg",
        "ir/driveway/2026-10-22/sub/a.jpg",
        "ir/driveway/2026-10-22/a.jpg\0",
    ] {
        assert!(parse_rel(bad).is_none(), "{bad:?} accepted");
    }
}

#[test]
fn stems_of_every_zone_are_valid_paths() {
    let at = |s: &str| chrono::DateTime::parse_from_rfc3339(s).unwrap().to_utc();
    let zone = |s: &str| s.parse::<crate::clock::Zone>().unwrap();
    // The new stems, with the longest request id, and the old UTC one.
    let id = "x".repeat(MAX_ID_LEN);
    for ok in [
        format!("day/cam/2026-11-16/20261116T140211583-0800_{id}.jpg"),
        format!("day/cam/2026-11-17/20261117T033211583p0530_{id}.json"),
        "day/cam/2026-11-16/20261116T220211583Z_abc.jpg".to_string(),
        "day/cam/2026-11-16/20261116T140211583-0800_imp-abcd1234-00001.jpg".to_string(),
    ] {
        let r = parse_rel(&ok).unwrap_or_else(|| panic!("{ok} refused"));
        assert!(crate::clock::parse_frame_stamp(&r.stem).is_some(), "{ok}");
    }
    // `+` is never written; a path holding one is refused.
    assert!(parse_rel("day/cam/2026-11-17/20261117T033211583+0530_a.jpg").is_none());
    // The folder is the stem's date, in every zone, across midnight edges.
    let instants = [
        "2026-11-17T07:59:59.999Z",
        "2026-11-17T08:00:00.000Z",
        "2026-11-16T18:29:59.999Z",
        "2026-11-16T18:30:00.000Z",
        "2026-11-16T23:59:59.999Z",
        "2026-03-08T10:00:00.000Z",
        "2026-11-01T08:30:00.000Z",
    ];
    for z in [
        "utc",
        "local",
        "America/Los_Angeles",
        "Asia/Kolkata",
        "+14:00",
        "-12:00",
    ] {
        for i in instants {
            let (z, t) = (zone(z), at(i));
            let date = day_folder(z, t);
            let stem = format!("{}_{}", z.frame_stamp(t), safe_id("req-1"));
            let rel = format!("night/cam/{date}/{stem}.jpg");
            let r = parse_rel(&rel).unwrap_or_else(|| panic!("{rel} refused"));
            assert_eq!(
                Some(r.date.replace('-', "").as_str()),
                r.stem.get(..8),
                "{rel}"
            );
            assert_eq!(crate::clock::parse_frame_stamp(&r.stem), Some(t), "{rel}");
        }
    }
    let la = zone("America/Los_Angeles");
    assert_eq!(day_folder(la, at("2026-11-17T07:59:59.999Z")), "2026-11-16");
    assert_eq!(day_folder(la, at("2026-11-17T08:00:00Z")), "2026-11-17");
    assert_eq!(
        day_folder(crate::clock::Zone::Utc, at("2026-11-17T07:59:59Z")),
        "2026-11-17"
    );
}

#[test]
fn index_lines_round_trip_through_the_summary() {
    let line = |id: &str, ts: &str, b: Vec<Bucket>| IndexLine {
        id: id.into(),
        timestamp: ts.into(),
        scene: "ir".into(),
        camera: "cam".into(),
        model: "m".into(),
        buckets: b,
        labels: vec!["person".into()],
        bytes: 100,
    };
    let mut s = Summary::default();
    for i in 0..10 {
        s.add(
            &line(
                &format!("f{i}"),
                &format!("2026-10-22T00:00:0{i}Z"),
                vec![Bucket::Positive, Bucket::Suppressed],
            ),
            "2026-10-22",
        );
    }
    assert_eq!(s.frames, 10);
    assert_eq!(s.bytes, 1000);
    assert_eq!(s.count("ir", Bucket::Positive), 10);
    assert_eq!(s.count("day", Bucket::Positive), 0);
    let newest = &s.newest[&Bucket::Suppressed];
    assert_eq!(newest.len(), NEWEST_PER_BUCKET);
    assert_eq!(newest[0].rel, "ir/cam/2026-10-22/f9.jpg");
    assert_eq!(s.by_camera["cam"].newest, "2026-10-22T00:00:09Z");
    assert_eq!(s.by_label["person"]["ir"], 10);
}

fn index_line(id: &str, scene: &str, labels: &[&str]) -> IndexLine {
    IndexLine {
        id: id.into(),
        timestamp: "2026-10-22T00:00:00Z".into(),
        scene: scene.into(),
        camera: "cam".into(),
        model: "m".into(),
        buckets: vec![Bucket::Positive],
        labels: labels.iter().map(|l| l.to_string()).collect(),
        bytes: 10,
    }
}

#[test]
fn labels_count_once_per_frame_and_empty_frames_count_as_none() {
    let mut s = Summary::default();
    s.add(
        &index_line("a", "day", &["person", "person", "car"]),
        "2026-10-22",
    );
    s.add(&index_line("b", "night", &["person"]), "2026-10-22");
    s.add(&index_line("c", "ir", &[]), "2026-10-22");
    assert_eq!(
        s.by_label["person"]["day"], 1,
        "deduplicated within a frame"
    );
    assert_eq!(s.by_label["person"]["night"], 1);
    assert_eq!(s.by_label["car"]["day"], 1);
    assert_eq!(s.by_label[NO_DETECTION]["ir"], 1);
    assert_eq!(s.by_label.len(), 3);
}

#[test]
fn scan_rebuilds_the_label_counts_from_the_index() {
    let dir = std::env::temp_dir().join(format!("bop-layout-{}", uuid::Uuid::new_v4()));
    let day = dir.join("night/cam/2026-10-22");
    std::fs::create_dir_all(&day).unwrap();
    for l in [
        index_line("a", "night", &["dog", "dog"]),
        index_line("b", "night", &[]),
    ] {
        append_line(&day.join(INDEX_FILE), &serde_json::to_string(&l).unwrap()).unwrap();
    }
    let s = Summary::scan(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(s.frames, 2);
    assert_eq!(s.by_label["dog"]["night"], 1);
    assert_eq!(s.by_label[NO_DETECTION]["night"], 1);
}

fn tmp(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bop-layout-{tag}-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn review_line(frame: &str) -> ReviewLine {
    ReviewLine {
        version: REVIEW_VERSION,
        frame: frame.into(),
        sidecar: frame.replace(".jpg", ".json"),
        id: "x".into(),
        buckets: vec![Bucket::Positive],
        scene: "ir".into(),
        camera: "cam".into(),
        queued_at: "2026-10-22T00:00:00Z".into(),
    }
}

/// An image for each of `frames` (`<scene>/<camera>/<date>/<stem>.jpg`).
fn images(dir: &Path, frames: &[String]) {
    for f in frames {
        let p = dir.join(f);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b"x").unwrap();
    }
}

fn frame(i: usize) -> String {
    format!("ir/c/2026-10-22/20261022T000000000Z_f{i}.jpg")
}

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

#[test]
fn a_torn_last_line_does_not_swallow_the_next_good_one() {
    let dir = tmp("torn");
    // An index: crash or ENOSPC mid-append left half a line and no newline.
    let index = dir.join(INDEX_FILE);
    let good = serde_json::to_string(&index_line("a", "ir", &[])).unwrap();
    std::fs::write(&index, format!("{good}\n{{\"id\":\"tor")).unwrap();
    let next = serde_json::to_string(&index_line("b", "ir", &[])).unwrap();
    append_line(&index, &next).unwrap();
    let ids: Vec<String> = read_index(&index).into_iter().map(|l| l.id).collect();
    assert_eq!(ids, ["a", "b"]);
    // The review queue the same way.
    let queue = dir.join(REVIEW_QUEUE_FILE);
    let good = serde_json::to_string(&review_line("ir/c/2026-10-22/a.jpg")).unwrap();
    std::fs::write(&queue, format!("{good}\n{{\"version\":1,\"fr")).unwrap();
    let next = serde_json::to_string(&review_line("ir/c/2026-10-22/b.jpg")).unwrap();
    append_line(&queue, &next).unwrap();
    let frames: Vec<String> = read_review(&queue).into_iter().map(|l| l.frame).collect();
    assert_eq!(frames, ["ir/c/2026-10-22/a.jpg", "ir/c/2026-10-22/b.jpg"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn one_invalid_byte_costs_only_its_line() {
    let dir = tmp("utf8");
    let index = dir.join(INDEX_FILE);
    let mut bytes = Vec::new();
    for id in ["a", "b"] {
        bytes.extend_from_slice(
            serde_json::to_string(&index_line(id, "ir", &[]))
                .unwrap()
                .as_bytes(),
        );
        bytes.push(b'\n');
        bytes.extend_from_slice(b"\xff\xfe not json\n");
    }
    std::fs::write(&index, &bytes).unwrap();
    assert_eq!(read_index(&index).len(), 2);
    let read = read_lines::<IndexLine>(&index);
    assert_eq!((read.lines.len(), read.damaged), (2, 2));
    assert_eq!(read.failed, None);
    let queue = dir.join(REVIEW_QUEUE_FILE);
    let mut bytes = serde_json::to_vec(&review_line("ir/c/2026-10-22/a.jpg")).unwrap();
    bytes.extend_from_slice(b"\n\xff\n");
    std::fs::write(&queue, &bytes).unwrap();
    assert_eq!(read_review(&queue).len(), 1);
    assert_eq!(read_lines::<ReviewLine>(&queue).damaged, 1);
    // Damage inside a string is kept, replaced: the line still names its frame.
    let line = serde_json::to_string(&review_line("ir/c/2026-10-22/a.jpg")).unwrap();
    let bytes = line.replace("\"x\"", "\"\u{1}\"").into_bytes();
    let at = bytes.iter().position(|b| *b == 1).unwrap();
    let mut damaged = bytes.clone();
    damaged[at] = 0xff;
    std::fs::write(&queue, &damaged).unwrap();
    let read = read_lines::<ReviewLine>(&queue);
    assert_eq!((read.lines.len(), read.damaged), (1, 0));
    assert_eq!(read.lines[0].id, "\u{fffd}");
    // A missing file is empty, with nothing to report.
    let none = read_lines::<ReviewLine>(&dir.join("none.jsonl"));
    assert_eq!((none.lines.len(), none.damaged, none.failed), (0, 0, None));
    // A file that cannot be read is said to be so.
    let folder = read_lines::<ReviewLine>(&dir);
    assert!(folder.failed.is_some());
    assert!(
        rewrite_index(&dir.join("ir/cam/2026-10-22")).is_ok(),
        "no index, nothing to do"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_scan_counts_the_lines_it_could_not_read() {
    let dir = tmp("scan");
    let day = dir.join("night/cam/2026-10-22");
    std::fs::create_dir_all(&day).unwrap();
    let mut bytes = serde_json::to_vec(&index_line("a", "night", &[])).unwrap();
    bytes.extend_from_slice(b"\n\xff\xfe\n{\"id\":\"torn");
    std::fs::write(day.join(INDEX_FILE), &bytes).unwrap();
    let s = Summary::scan(&dir);
    assert_eq!((s.frames, s.damaged_lines), (1, 2));
    assert_eq!(
        serde_json::to_value(&s).unwrap()["damaged_lines"],
        serde_json::json!(2)
    );
    assert!(
        serde_json::to_value(Summary::default()).unwrap()["damaged_lines"].is_null(),
        "an intact dataset's summary is unchanged"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn an_unreadable_index_is_not_rewritten_as_empty() {
    use std::os::unix::fs::PermissionsExt;
    let day = tmp("eacces");
    let index = day.join(INDEX_FILE);
    append_line(
        &index,
        &serde_json::to_string(&index_line("a", "ir", &[])).unwrap(),
    )
    .unwrap();
    std::fs::set_permissions(&index, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::read(&index).is_err() {
        assert!(rewrite_index(&day).is_err());
        assert!(index.exists(), "kept");
    }
    let _ = std::fs::remove_dir_all(&day);
}

#[test]
fn appending_to_an_empty_file_or_after_a_newline_adds_no_blank_line() {
    let dir = tmp("plain");
    let p = dir.join("x.jsonl");
    append_line(&p, "1").unwrap();
    append_line(&p, "2").unwrap();
    assert_eq!(std::fs::read(&p).unwrap(), b"1\n2\n");
    // A torn tail gets its newline in the same write.
    std::fs::write(&p, b"1\n2").unwrap();
    append_line(&p, "3").unwrap();
    assert_eq!(std::fs::read(&p).unwrap(), b"1\n2\n3\n");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_damaged_index_is_not_deleted_as_empty() {
    let day = tmp("rewrite");
    std::fs::write(day.join("a.jpg"), b"x").unwrap();
    let mut bytes = serde_json::to_vec(&index_line("a", "ir", &[])).unwrap();
    bytes.extend_from_slice(b"\n\xff\n");
    std::fs::write(day.join(INDEX_FILE), &bytes).unwrap();
    assert_eq!(rewrite_index(&day).unwrap(), 1);
    assert_eq!(read_index(&day.join(INDEX_FILE)).len(), 1);
    let _ = std::fs::remove_dir_all(&day);
}

#[test]
fn a_walker_looks_at_a_day_folder_once() {
    let dir = tmp("walker-days");
    let rel = |date: &str, stem: &str| format!("ir/cam/{date}/{stem}.jpg");
    let day = dir.join("ir/cam/2026-10-22");
    std::fs::create_dir_all(&day).unwrap();
    for stem in ["a", "b"] {
        std::fs::write(day.join(format!("{stem}.jpg")), b"x").unwrap();
    }
    let mut w = Walker::new(&dir);
    assert!(w.resolve(&rel("2026-10-22", "a"), "jpg").is_some());
    assert!(w.resolve(&rel("2026-10-22", "b"), "jpg").is_some());
    assert!(w.resolve(&rel("2026-10-22", "gone"), "jpg").is_none());
    assert_eq!(w.day_lookups, 1, "a folder that is there");
    // A folder that is not there costs one failed look, not one per frame.
    let mut w = Walker::new(&dir);
    for i in 0..50 {
        assert!(
            w.resolve(&rel("2026-10-23", &format!("f{i}")), "jpg")
                .is_none()
        );
    }
    assert_eq!(w.day_lookups, 1, "a folder that is gone");
    // The threads of a walk share what the root cost; each keeps its own days.
    let clone = w.clone();
    assert_eq!(clone.root, w.root);
    assert!(w.resolve(&rel("2026-10-22", "a"), "jpg").is_some());
    assert_eq!(w.day_lookups, 2, "another folder");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The dataset's index lock as another process holds it: a handle of its own, no mutex.
fn hold_index_lock(dir: &Path) -> std::fs::File {
    let f = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join(INDEX_LOCK_FILE))
        .unwrap();
    fs4::FileExt::try_lock(&f).unwrap();
    f
}

/// Wait (bounded) for `t` to end, then its answer.
fn finished<T>(t: std::thread::JoinHandle<T>) -> T {
    t.join().unwrap()
}

/// Audit 2026-11 phase 2 (Q:collect-1): a rewrite that read the index before an import's
/// append and renamed its copy after would lose the imported frame's line. The rewrite waits
/// for the index lock the import holds, then keeps the line.
#[test]
fn an_import_append_during_a_rewrite_is_never_lost() {
    let dir = tmp("index-lock-rewrite");
    let day = dir.join("ir/cam/2026-10-22");
    std::fs::create_dir_all(&day).unwrap();
    std::fs::write(day.join("kept.jpg"), b"x").unwrap();
    for id in ["kept", "deleted"] {
        append_line(
            &day.join(INDEX_FILE),
            &serde_json::to_string(&index_line(id, "ir", &[])).unwrap(),
        )
        .unwrap();
    }
    // "The import" holds the lock while it writes its frame and appends the line.
    let held = hold_index_lock(&dir);
    let rewrite = {
        let day = day.clone();
        std::thread::spawn(move || rewrite_index(&day))
    };
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert!(
        !rewrite.is_finished(),
        "the rewrite waits for the index lock"
    );
    std::fs::write(day.join("imported.jpg"), b"x").unwrap();
    append_line(
        &day.join(INDEX_FILE),
        &serde_json::to_string(&index_line("imported", "ir", &[])).unwrap(),
    )
    .unwrap();
    fs4::FileExt::unlock(&held).unwrap();
    assert_eq!(finished(rewrite).unwrap(), 2);
    let ids: Vec<String> = read_index(&day.join(INDEX_FILE))
        .into_iter()
        .map(|l| l.id)
        .collect();
    assert_eq!(ids, ["kept", "imported"]);
    assert!(dir.join(INDEX_LOCK_FILE).is_file(), "the lock file stays");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_index_append_waits_for_the_lock_and_lands_after_it() {
    let dir = tmp("index-lock-append");
    let day = dir.join("night/cam/2026-10-22");
    std::fs::create_dir_all(&day).unwrap();
    let held = hold_index_lock(&dir);
    let append = {
        let day = day.clone();
        std::thread::spawn(move || append_index(&day, &index_line("a", "night", &["dog"])))
    };
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert!(!append.is_finished(), "the append waits for the index lock");
    assert!(read_index(&day.join(INDEX_FILE)).is_empty());
    fs4::FileExt::unlock(&held).unwrap();
    finished(append).unwrap();
    let read = read_index(&day.join(INDEX_FILE));
    assert_eq!(read.len(), 1);
    assert_eq!(read[0].labels, ["dog"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_index_lock_lives_at_the_dataset_root() {
    let root = Path::new("data");
    let day = root.join("ir").join("cam").join("2026-10-22");
    assert_eq!(index_root(&day), root);
    // Not in the layout: beside the index itself.
    let other = root.join("photos").join("cam").join("2026-10-22");
    assert_eq!(index_root(&other), other.as_path());
    assert_eq!(index_root(Path::new("x")), Path::new("x"));
}

/// Frames of every camera day of a dataset that refuses count together.
#[test]
fn a_write_counts_its_waits_with_the_whole_dataset() {
    let root = Path::new("data");
    let place = |path: PathBuf| write_options(&path).place.map(Path::to_path_buf);
    let label = root.join("ir/cam/2026-10-22/a.labels.json");
    assert_eq!(place(label), Some(root.to_path_buf()));
    assert_eq!(
        place(root.join(REVIEW_QUEUE_FILE)),
        Some(root.to_path_buf())
    );
    // Not in the layout: the file's own folder.
    assert_eq!(
        place(root.join("run/history.jsonl")),
        Some(root.join("run"))
    );
}

#[test]
fn a_day_folder_removed_before_the_first_write_is_made_again() {
    let dir = tmp("write-in-day");
    let day = dir.join("day/cam/2026-10-22");
    std::fs::create_dir_all(&day).unwrap();
    // Retention removed it, still empty, between `create_day` and the image.
    std::fs::remove_dir(&day).unwrap();
    std::fs::remove_dir(day.parent().unwrap()).unwrap();
    let jpg = day.join("a.jpg");
    write_in_day(&day, &jpg, b"img").unwrap();
    assert_eq!(std::fs::read(&jpg).unwrap(), b"img");
    // A folder that is there and another error stay errors.
    let file_as_day = day.join("a.jpg");
    assert!(write_in_day(&file_as_day, &file_as_day.join("b.jpg"), b"x").is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// P1: a frame write makes the dataset folder only inside a folder that is there. With
/// its drive gone it fails and nothing is made, the retry of [`write_in_day`] included.
#[test]
fn a_frame_write_never_makes_the_folder_of_a_drive_that_is_gone() {
    let dir = tmp("gone-drive");
    let drive = dir.join("drive");
    let day = drive.join("dataset/ir/cam/2026-10-22");
    let jpeg = [0xFF, 0xD8, 0xFF, 0xD9];
    let mut rec = crate::collect::record::empty_record();
    let e = write_frame(&day, "a", &jpeg, &mut rec).unwrap_err();
    assert!(
        matches!(&e, FrameWriteError::Io { step: FrameStep::Folder, error }
            if error.kind() == std::io::ErrorKind::NotFound),
        "{e:?}"
    );
    assert!(write_in_day(&day, &day.join("a.jpg"), b"img").is_err());
    assert!(!drive.exists());
    // The drive is there: its dataset folder is made on the first frame.
    std::fs::create_dir(&drive).unwrap();
    write_frame(&day, "a", &jpeg, &mut rec).unwrap();
    assert!(day.join("a.jpg").is_file());
    // Retention took the emptied day, camera and scene folders before a write: made again.
    std::fs::remove_dir_all(drive.join("dataset/ir")).unwrap();
    write_in_day(&day, &day.join("a.jpg"), b"img").unwrap();
    assert!(day.join("a.jpg").is_file());
    // The dataset folder went between the day folder and the image: the retry makes the levels
    // below it only.
    std::fs::remove_dir_all(drive.join("dataset")).unwrap();
    assert!(write_in_day(&day, &day.join("a.jpg"), b"img").is_err());
    assert!(!drive.join("dataset").exists());
    // Gone again between two writes.
    std::fs::remove_dir_all(&drive).unwrap();
    assert!(write_frame(&day, "b", &jpeg, &mut rec).is_err());
    assert!(!drive.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn frame_stems_are_the_written_ones() {
    let zone = crate::clock::Zone::Utc;
    let t = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_790_000_000);
    let collector = format!("{}_{}", zone.frame_stamp(t), safe_id("req-1"));
    assert!(is_frame_stem(&collector), "{collector}");
    assert!(is_frame_stem("20261116T140211583-0800_abc"));
    assert!(is_frame_stem("20261022T120000000Z_imp-ab12-00001"));
    for no in [
        "",
        "notes",
        "a.labels",
        "20261022T120000000Z_a.b",
        "2026-10-22",
    ] {
        assert!(!is_frame_stem(no), "{no}");
    }
}

/// The images `<id>.jpg` in `day`, made with it.
fn day_of(day: &Path, ids: &[&str]) {
    std::fs::create_dir_all(day).unwrap();
    for id in ids {
        std::fs::write(day.join(format!("{id}.jpg")), b"x").unwrap();
    }
}

fn line_text(id: &str) -> String {
    serde_json::to_string(&index_line(id, "ir", &[])).unwrap()
}

/// D7: retention's rewrite takes out the lines of gone frames and nothing else. What this build
/// cannot read (a newer version's line, a damaged byte) is kept byte for byte, as are the fields
/// it does not know.
#[test]
fn a_rewrite_takes_out_only_the_lines_of_gone_frames() {
    let dir = tmp("rewrite-raw");
    let day = dir.join("ir/cam/2026-10-22");
    day_of(&day, &["a", "b", "c", "d"]);
    // A field of a newer version, and spacing of someone's own.
    let unknown = line_text("a").replace("\"bytes\":10}", "\"bytes\": 10, \"weather\":\"rain\"}");
    assert!(unknown.contains("weather"));
    // A newer version's line this build does not parse, for a frame that is there and one that is not.
    let newer = |id: &str| format!("{{\"id\":\"{id}\",\"v\":2,\"timestamp\":7}}").into_bytes();
    // One damaged byte: in the id (whose image is there) and in another string.
    let at = |line: String, from: &str| {
        let i = line.find(from).unwrap();
        let mut bytes = line.into_bytes();
        bytes[i] = 0xff;
        bytes
    };
    let bad_id = at(line_text("c"), "c\",\"timestamp");
    let kept: Vec<Vec<u8>> = vec![
        unknown.into_bytes(),
        newer("b"),
        bad_id,
        at(line_text("d"), "2026"),
        b"{\"id\":\"a\", \"times".to_vec(),
    ];
    let mut text = Vec::new();
    for (i, line) in kept.iter().enumerate() {
        let gone = match i {
            0 => line_text("gone").into_bytes(),
            1 => newer("gone"),
            _ => at(line_text("gone"), "2026"),
        };
        for l in [&gone, line] {
            text.extend_from_slice(l);
            text.push(b'\n');
        }
    }
    // The last line was cut off before its newline.
    text.pop();
    std::fs::write(day.join(INDEX_FILE), &text).unwrap();
    // Three of the kept lines name a frame.
    assert_eq!(rewrite_index(&day).unwrap(), 3);
    let mut want = kept.join(&b'\n');
    want.push(b'\n');
    let got = std::fs::read(day.join(INDEX_FILE)).unwrap();
    assert_eq!(
        String::from_utf8_lossy(&got),
        String::from_utf8_lossy(&want)
    );
    assert_eq!(got, want);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Lines that name no frame stay while the folder holds an image they may be about, and go with
/// the last one: the emptied day folder must not stay for them.
#[test]
fn damaged_lines_go_with_the_last_image_of_their_day() {
    let dir = tmp("rewrite-damaged");
    let day = dir.join("ir/cam/2026-10-22");
    day_of(&day, &["unlisted"]);
    let index = day.join(INDEX_FILE);
    std::fs::write(&index, format!("{}\n{{\"id\":\"unl\n", line_text("gone"))).unwrap();
    assert_eq!(rewrite_index(&day).unwrap(), 0);
    assert_eq!(std::fs::read(&index).unwrap(), b"{\"id\":\"unl\n");
    std::fs::remove_file(day.join("unlisted.jpg")).unwrap();
    // Another system's metadata file is no image.
    std::fs::write(day.join("._unlisted.jpg"), b"x").unwrap();
    assert_eq!(rewrite_index(&day).unwrap(), 0);
    assert!(!index.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// N85: only an image that is not there takes its line with it, never one the system would not
/// look at (a share that timed out, a folder without rights; here a symlink loop).
#[cfg(unix)]
#[test]
fn an_image_that_cannot_be_looked_at_keeps_its_line() {
    let dir = tmp("rewrite-stat");
    let day = dir.join("ir/cam/2026-10-22");
    day_of(&day, &["a"]);
    std::os::unix::fs::symlink("loop.jpg", day.join("loop.jpg")).unwrap();
    std::fs::create_dir(day.join("folder.jpg")).unwrap();
    for id in ["loop", "a", "gone", "folder"] {
        append_line(&day.join(INDEX_FILE), &line_text(id)).unwrap();
    }
    assert_eq!(rewrite_index(&day).unwrap(), 3);
    let ids: Vec<String> = read_index(&day.join(INDEX_FILE))
        .into_iter()
        .map(|l| l.id)
        .collect();
    assert_eq!(ids, ["loop", "a", "folder"]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Windows says "not found" for every file of a share that is gone. A file counts as gone only in a
/// folder that can be looked at.
#[test]
fn a_file_is_gone_only_from_a_folder_that_is_there() {
    let dir = tmp("file-gone");
    let day = dir.join("ir/cam/2026-10-22");
    day_of(&day, &["a"]);
    let image = |stem: &str| day.join(format!("{stem}.jpg"));
    assert!(!file_gone(&image("a"), &day));
    assert!(file_gone(&image("b"), &day));
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("nowhere.jpg", image("link")).unwrap();
        assert!(!file_gone(&image("link"), &day), "a dangling link");
    }
    std::fs::remove_dir_all(&day).unwrap();
    assert!(!file_gone(&image("b"), &day));
    assert!(file_gone(&image("b"), &dir), "asked of the dataset folder");
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(!file_gone(&image("b"), &dir));
}

/// D8: with the index lock held by a stopped process only the first frame waits for long.
#[test]
fn only_the_first_append_waits_long_for_a_lock_that_stays_held() {
    let dir = tmp("index-lock-held");
    let day = dir.join("ir/cam/2026-10-22");
    day_of(&day, &[]);
    let lock = dir.join(INDEX_LOCK_FILE);
    let marked = || INDEX_LONG_HELD.lock_recover().contains(&lock);
    let held = hold_index_lock(&dir);
    // A rewrite gives up, and says nothing to the appends.
    wait_for_index(Duration::from_millis(30));
    assert!(rewrite_index(&day).is_err());
    assert!(!marked());
    append_index(&day, &index_line("a", "ir", &[])).unwrap();
    assert!(marked());
    wait_for_index(INDEX_LOCK_WAIT);
    let started = std::time::Instant::now();
    append_index(&day, &index_line("b", "ir", &[])).unwrap();
    let short = started.elapsed();
    assert!(
        short >= INDEX_HELD_WAIT,
        "{short:?}: it still tries the lock"
    );
    assert!(short < INDEX_LOCK_WAIT / 2, "{short:?}");
    // A rewrite knows of it too: a clean-up must not hold up the collector for the long wait.
    let started = std::time::Instant::now();
    assert!(rewrite_index(&day).is_err());
    let short = started.elapsed();
    assert!(
        short >= INDEX_HELD_WAIT && short < INDEX_LOCK_WAIT / 2,
        "{short:?}"
    );
    // The holder gone, the lock is taken again and the next long wait is a full one.
    fs4::FileExt::unlock(&held).unwrap();
    append_index(&day, &index_line("c", "ir", &[])).unwrap();
    assert!(!marked());
    assert_eq!(read_index(&day.join(INDEX_FILE)).len(), 3);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Retention removes an emptied day folder with its camera and scene folders: the queue lines of its
/// frames go all the same.
#[test]
fn compaction_drops_the_frames_of_a_removed_day_folder() {
    let dir = tmp("compact-day");
    let (kept, gone) = (frame(1), "day/other/2026-10-23/20261023T000000000Z_g.jpg");
    images(&dir, std::slice::from_ref(&kept));
    let queue = dir.join(REVIEW_QUEUE_FILE);
    for f in [gone, &kept] {
        append_line(&queue, &serde_json::to_string(&review_line(f)).unwrap()).unwrap();
    }
    let c = compact_review(&dir).unwrap().unwrap();
    assert_eq!((c.kept, c.gone), (1, 1));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A lock file that cannot be made because the dataset folder is not there (a share that went) is not a
/// lock that cannot work: the index is left alone.
#[test]
fn a_rewrite_leaves_the_index_alone_when_the_dataset_folder_is_gone() {
    let dir = tmp("index-lock-away");
    let day = dir.join("ir/cam/2026-10-22");
    day_of(&day, &["a"]);
    std::fs::create_dir(dir.join(INDEX_LOCK_FILE)).unwrap();
    assert_eq!(rewrite_index(&day).unwrap(), 0, "locks cannot work");
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(rewrite_index(&day).is_err());
    assert!(!dir.exists(), "and nothing is made there");
}
