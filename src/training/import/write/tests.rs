//! Tests of writing imported frames ([`super`]): folders and stems, frames imported before, the
//! index, a write that stops part way and damaged files.

use super::*;
use crate::collect::labels::Frame as LabelFrame;
use crate::collect::record::IndexLine;

fn jpeg(gray: bool) -> Vec<u8> {
    let mut img = crate::image::RgbImage {
        width: 32,
        height: 24,
        rgb: vec![0; 32 * 24 * 3],
    };
    for (i, px) in img.rgb.chunks_mut(3).enumerate() {
        let v = u8::try_from(i % 251).unwrap();
        px[0] = v;
        px[1] = if gray { v } else { v / 2 };
        px[2] = if gray { v } else { 255 - v };
    }
    crate::image::encode_jpeg(&img, 90).unwrap()
}

/// [`write_frames`] with UTC folders and stems (never the process-wide zone, which other
/// tests may change).
fn utc(dir: &Path, import_id: &str, frames: &[Frame]) -> Result<(Vec<String>, usize)> {
    write_frames_with(dir, Zone::Utc, import_id, frames, &mut stop_at_unreadable)
        .map_err(|p| p.error)
}

#[test]
fn folders_and_stems_follow_the_zone_and_a_reimport_in_another_zone_is_skipped() {
    let root = std::env::temp_dir().join(format!("bop-import-zone-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    std::fs::create_dir_all(&root).unwrap();
    let src = root.join("f.jpg");
    let bytes = jpeg(false);
    std::fs::write(&src, &bytes).unwrap();
    let img = crate::image::decode(&bytes).unwrap();
    // 2018-03-11T23:55:00Z + 12.5 s: 16:55 PDT the same day, 13:55 the next day at +14:00.
    let base = SystemTime::UNIX_EPOCH + Duration::from_secs(1_520_812_500);
    let frame = |dhash: u64| Frame {
        file: src.clone(),
        image_name: "c.mp4".into(),
        camera: "cam".into(),
        time: frame_time(base, Some(12.5)),
        width: img.width,
        height: img.height,
        stats: ImageStats::compute(&img),
        dhash,
        provenance: Provenance::default(),
    };
    let write = |zone: &str, id: &str, f: Frame| {
        let zone: Zone = zone.parse().unwrap();
        write_frames_with(&dir, zone, id, &[f], &mut |_| Ok(())).unwrap()
    };
    let (la, _) = write("America/Los_Angeles", "20261022-120000-ab12", frame(1));
    assert_eq!(
        la,
        ["day/cam/2018-03-11/20180311T165512500-0700_imp-ab12-00000.jpg"]
    );
    let (east, _) = write("+14:00", "20261022-120000-cd34", frame(2));
    assert_eq!(
        east,
        ["day/cam/2018-03-12/20180312T135512500p1400_imp-cd34-00000.jpg"]
    );
    // The sidecar's time stays UTC; the record's id is the stem.
    let rec = LabelFrame::resolve(&dir, &la[0]).unwrap().record().unwrap();
    assert_eq!(rec.timestamp, "2018-03-11T23:55:12.500Z");
    assert_eq!(rec.id, "20180311T165512500-0700_imp-ab12-00000");
    // The same footage again, in a zone whose folder is another day: still skipped, both
    // the frame named in Los Angeles and the one named at +14:00.
    for (zone, dhash) in [("utc", 1), ("Asia/Tokyo", 1), ("utc", 2), ("-08:00", 2)] {
        let (rels, skipped) = write(zone, "20261023-000000-ef56", frame(dhash));
        assert_eq!((rels.len(), skipped), (0, 1), "{zone} {dhash}");
    }
    // Another picture at that millisecond is not the same footage.
    let (rels, skipped) = write("utc", "20261023-000000-ef56", frame(3));
    assert_eq!(
        (rels, skipped),
        (
            vec!["day/cam/2018-03-11/20180311T235512500Z_imp-ef56-00000.jpg".to_string()],
            0
        )
    );
    // The matching helper of the import job gives the stem's start.
    let la_zone: Zone = "America/Los_Angeles".parse().unwrap();
    assert!(la[0].contains(&stamp(la_zone, frame_time(base, Some(12.5)))));
    let _ = std::fs::remove_dir_all(&root);
}

/// Audit 2026-11 phase 2 (Q:collect-1): the import lists its frames under the dataset's index
/// lock, which retention's index rewrite holds, so the line is appended only once a rewrite
/// in hand is done (and never lost to it).
#[test]
fn an_import_lists_its_frame_under_the_index_lock() {
    let root = std::env::temp_dir().join(format!("bop-import-lock-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    std::fs::create_dir_all(&dir).unwrap();
    let src = root.join("f.jpg");
    let bytes = jpeg(false);
    std::fs::write(&src, &bytes).unwrap();
    let img = crate::image::decode(&bytes).unwrap();
    let f = Frame {
        file: src.clone(),
        image_name: "c.mp4".into(),
        camera: "cam".into(),
        time: SystemTime::UNIX_EPOCH + Duration::from_secs(1_520_812_500),
        width: img.width,
        height: img.height,
        stats: ImageStats::compute(&img),
        dhash: 7,
        provenance: Provenance::default(),
    };
    // Retention (another process, or the collector thread) holds the lock.
    let held = std::fs::File::create(dir.join(layout::INDEX_LOCK_FILE)).unwrap();
    fs4::FileExt::try_lock(&held).unwrap();
    let write = {
        let dir = dir.clone();
        std::thread::spawn(move || utc(&dir, "20261022-120000-ab12", &[f]))
    };
    // The image is in before the lock is asked for: wait for it (a loaded machine may take
    // a while), then the write must still be waiting for the index lock.
    let day = dir.join("day/cam/2018-03-11");
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while !std::fs::read_dir(&day).is_ok_and(|d| {
        d.flatten()
            .any(|e| e.file_name().to_string_lossy().ends_with(".jpg"))
    }) {
        assert!(!write.is_finished(), "the write ended without its image");
        assert!(
            std::time::Instant::now() < deadline,
            "the image never appeared"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(50));
    assert!(!write.is_finished(), "the append waits for the index lock");
    assert!(layout::read_index(&day.join(layout::INDEX_FILE)).is_empty());
    fs4::FileExt::unlock(&held).unwrap();
    let (rels, _) = write.join().unwrap().unwrap();
    let index = layout::read_index(&day.join(layout::INDEX_FILE));
    assert_eq!(index.len(), 1);
    assert!(rels[0].ends_with(&format!("{}.jpg", index[0].id)));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn frames_land_in_the_dataset_layout_with_provenance() {
    let root = std::env::temp_dir().join(format!("bop-import-write-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    std::fs::create_dir_all(&root).unwrap();
    let src = root.join("f_000001.jpg");
    let bytes = jpeg(true);
    std::fs::write(&src, &bytes).unwrap();
    let img = crate::image::decode(&bytes).unwrap();
    let stats = ImageStats::compute(&img);
    let base = SystemTime::UNIX_EPOCH + Duration::from_secs(1_520_812_500);
    let prov = Provenance {
        import_id: "20261022-120000-ab12".into(),
        kind: "video".into(),
        path: Some("/v/clip.mp4".into()),
        license: "CC BY 4.0".into(),
        license_confirmed: true,
        time_offset_s: Some(12.5),
        ..Provenance::default()
    };
    let f = Frame {
        file: src.clone(),
        image_name: "clip.mp4".into(),
        camera: "meva-school-g639".into(),
        time: frame_time(base, Some(12.5)),
        width: img.width,
        height: img.height,
        stats,
        dhash: 0xabcd,
        provenance: prov,
    };
    let mut other = f.clone();
    other.dhash = 0x1234;
    let (rels, skipped) = utc(&dir, "20261022-120000-ab12", &[f.clone(), other.clone()]).unwrap();
    assert_eq!((rels.len(), skipped), (2, 0));
    // The same footage again: skipped.
    let (again, skipped) = utc(&dir, "20261023-000000-cd34", &[f, other]).unwrap();
    assert_eq!((again.len(), skipped), (0, 2));
    assert_ne!(rels[0], rels[1], "same time: distinct numbers");
    assert!(
        rels[0].starts_with("ir/meva-school-g639/2018-03-11/"),
        "{}",
        rels[0]
    );
    let fr = LabelFrame::resolve(&dir, &rels[0]).unwrap();
    let rec = fr.record().unwrap();
    assert_eq!(rec.source.as_deref(), Some("import:20261022-120000-ab12"));
    assert_eq!(rec.provenance.as_ref().unwrap().time_offset_s, Some(12.5));
    assert!(rec.image.original);
    assert!(rec.raw.is_empty() && rec.predictions.is_empty());
    assert_eq!(rec.scene, "ir");
    assert_eq!(
        std::fs::read(&fr.jpg).unwrap(),
        bytes,
        "the JPEG is copied as is"
    );
    let idx = layout::read_index(&fr.jpg.parent().unwrap().join(layout::INDEX_FILE));
    assert_eq!(idx.len(), 2);
    // The sidecar is a version-1 record: an older reader sees an unknown field only.
    let v: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&fr.sidecar).unwrap()).unwrap();
    assert_eq!(v["version"], 1);
    assert_eq!(v["provenance"]["license"], "CC BY 4.0");
    let summary = layout::Summary::scan(&dir);
    assert_eq!(summary.frames, 2);
    append_import(
        &dir,
        &ImportLine {
            id: "x".into(),
            created: "c".into(),
            source: "clip.mp4".into(),
            kind: "path".into(),
            license: "CC BY 4.0".into(),
            attribution: None,
            frames: 2,
            cameras: vec!["meva-school-g639".into()],
            scenes: [("ir".to_string(), 2)].into(),
        },
    )
    .unwrap();
    assert_eq!(read_imports(&dir).len(), 1);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_write_stopped_part_way_answers_the_complete_frames() {
    let root = std::env::temp_dir().join(format!("bop-import-partial-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    std::fs::create_dir_all(&root).unwrap();
    let src = root.join("f.jpg");
    let bytes = jpeg(false);
    std::fs::write(&src, &bytes).unwrap();
    let img = crate::image::decode(&bytes).unwrap();
    let base = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    let frames: Vec<Frame> = (0u32..4)
        .map(|i| Frame {
            file: src.clone(),
            image_name: "c.mp4".into(),
            camera: "cam".into(),
            time: frame_time(base, Some(f64::from(i))),
            width: img.width,
            height: img.height,
            stats: ImageStats::compute(&img),
            dhash: u64::from(i) * 0x0101_0101,
            provenance: Provenance::default(),
        })
        .collect();
    let mut steps = Vec::new();
    let p = write_frames_with(&dir, Zone::Utc, "20261022-120000-ab12", &frames, &mut |s| {
        steps.push(s);
        if s == Step::Before(2) {
            anyhow::bail!(std::io::Error::from(std::io::ErrorKind::StorageFull));
        }
        Ok(())
    })
    .unwrap_err();
    assert_eq!(p.rels.len(), 2);
    assert_eq!(
        steps,
        [
            Step::Before(0),
            Step::Written(0),
            Step::Before(1),
            Step::Written(1),
            Step::Before(2)
        ]
    );
    assert!(crate::training::import::disk::is_disk_full(&p.error));
    // Exactly the two frames: images, sidecars and index lines, no temporary files.
    let day = LabelFrame::resolve(&dir, &p.rels[0])
        .unwrap()
        .jpg
        .parent()
        .unwrap()
        .to_path_buf();
    let mut names: Vec<String> = std::fs::read_dir(&day)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names.len(), 5, "{names:?}");
    assert!(names.iter().all(|n| !n.ends_with(".tmp")), "{names:?}");
    assert_eq!(layout::read_index(&day.join(layout::INDEX_FILE)).len(), 2);
    let _ = std::fs::remove_dir_all(&root);
}

/// Audit 2026-11 (RA-128): the already-imported check lists each day folder once per write,
/// however many frames go into it, and still finds the same footage again (in that write
/// and in a later one).
#[test]
fn the_already_imported_check_lists_each_day_folder_once() {
    let root = std::env::temp_dir().join(format!("bop-import-once-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    std::fs::create_dir_all(&root).unwrap();
    let src = root.join("f.jpg");
    let bytes = jpeg(false);
    std::fs::write(&src, &bytes).unwrap();
    let img = crate::image::decode(&bytes).unwrap();
    let base = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    let frame = |i: u32, dhash: u64| Frame {
        file: src.clone(),
        image_name: "c.mp4".into(),
        camera: "cam".into(),
        time: frame_time(base, Some(f64::from(i))),
        width: img.width,
        height: img.height,
        stats: ImageStats::compute(&img),
        dhash,
        provenance: Provenance::default(),
    };
    // 40 frames of one day, the last repeating the first one's millisecond and dHash.
    let mut frames: Vec<Frame> = (0u32..40).map(|i| frame(i, u64::from(i) + 1)).collect();
    frames.push(frame(0, 1));
    let listed = || LISTED.with(std::cell::Cell::get);
    let before = listed();
    let (rels, skipped) = utc(&dir, "20261022-120000-ab12", &frames).unwrap();
    assert_eq!((rels.len(), skipped), (40, 1), "a repeat within the write");
    // The UTC day and the days either side of it, once each.
    assert_eq!(listed() - before, 3);
    // Again: every frame is found in its own day folder, listed once (the days either side
    // are not looked in when the first folder has it).
    let before = listed();
    let (rels, skipped) = utc(&dir, "20261023-000000-cd34", &frames).unwrap();
    assert_eq!((rels.len(), skipped), (0, 41));
    assert_eq!(listed() - before, 1);
    // Another picture at a known millisecond is not the same footage.
    let (rels, skipped) = utc(&dir, "20261023-000000-cd34", &[frame(3, 999)]).unwrap();
    assert_eq!((rels.len(), skipped), (1, 0));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn imported_stamps_come_only_from_imported_sidecars() {
    let at = crate::clock::parse_frame_stamp("20231114T221320000Z").unwrap();
    assert_eq!(
        imported_stamp("20231114T221320000Z_imp-ab12-00000.json"),
        Some(at)
    );
    for name in [
        "20231114T221320000Z_imp-ab12-00000.jpg",
        "20231114T221320000Z_imp-ab12-00000.labels.json",
        "20231114T221320000Z_req.json",
        "index.jsonl",
        "x_imp-.json",
    ] {
        assert_eq!(imported_stamp(name), None, "{name}");
    }
}

#[test]
fn a_damaged_imports_file_costs_only_the_damaged_lines() {
    let dir = std::env::temp_dir().join(format!("bop-imports-{}", uuid::Uuid::new_v4()));
    let line = |id: &str| ImportLine {
        id: id.into(),
        created: "t".into(),
        source: "s".into(),
        kind: "path".into(),
        license: "l".into(),
        attribution: None,
        frames: 1,
        cameras: vec![],
        scenes: Default::default(),
    };
    append_import(&dir, &line("a")).unwrap();
    // An invalid byte, and a torn line with no newline.
    let path = dir.join(IMPORTS_FILE);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.extend_from_slice(b"\xff\n{\"id\":\"to");
    std::fs::write(&path, &bytes).unwrap();
    append_import(&dir, &line("b")).unwrap();
    let ids: Vec<String> = read_imports(&dir).into_iter().map(|l| l.id).collect();
    assert_eq!(ids, ["a", "b"]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A frame of the import at a fixed time, from the image file `src` (phase 9 characterisation
/// of the frame writer).
fn fixed_frame(src: &Path, width: u32, height: u32, stats: ImageStats) -> Frame {
    Frame {
        file: src.to_path_buf(),
        image_name: "clip.mp4".into(),
        camera: "cam".into(),
        time: SystemTime::UNIX_EPOCH + Duration::from_millis(1_700_000_000_250),
        width,
        height,
        stats,
        dhash: 0x0123_4567_89ab_cdef,
        provenance: Provenance {
            import_id: "20261022-120000-ab12".into(),
            kind: "video".into(),
            license: "CC BY 4.0".into(),
            license_confirmed: true,
            ..Provenance::default()
        },
    }
}

/// Audit 2026-11 phase 9 (Q:collect-7), pinned before the shared frame writer: a frame that is
/// not a JPEG is re-encoded at quality 92 and written as exactly this sidecar and index line.
#[test]
fn a_png_frame_is_written_as_this_jpeg_sidecar_and_index_line() {
    let root = crate::test_dirs::TempDir::new("import-png");
    let dir = root.join("dataset");
    let img = crate::image::RgbImage {
        width: 8,
        height: 6,
        rgb: vec![200; 8 * 6 * 3],
    };
    let mut png = Vec::new();
    image::write_buffer_with_format(
        &mut std::io::Cursor::new(&mut png),
        &img.rgb,
        8,
        6,
        image::ExtendedColorType::Rgb8,
        image::ImageFormat::Png,
    )
    .unwrap();
    let src = root.join("f.png");
    std::fs::write(&src, &png).unwrap();
    let f = fixed_frame(&src, 8, 6, ImageStats::compute(&img));
    let (rels, _) = utc(&dir, "20261022-120000-ab12", &[f]).unwrap();
    assert_eq!(
        rels,
        ["ir/cam/2023-11-14/20231114T221320250Z_imp-ab12-00000.jpg"]
    );
    let day = dir.join("ir/cam/2023-11-14");
    let jpg = std::fs::read(day.join("20231114T221320250Z_imp-ab12-00000.jpg")).unwrap();
    let expected = crate::image::encode_jpeg(&crate::image::decode(&png).unwrap(), 92).unwrap();
    assert_eq!(jpg, expected);
    let side = std::fs::read(day.join("20231114T221320250Z_imp-ab12-00000.json")).unwrap();
    let rec: Record = serde_json::from_slice(&side).unwrap();
    assert_eq!(rec.id, "20231114T221320250Z_imp-ab12-00000");
    assert_eq!(rec.request_id, "imp-ab12-00000");
    assert_eq!(
        rec.image,
        crate::collect::record::ImageInfo {
            file: "20231114T221320250Z_imp-ab12-00000.jpg".into(),
            bytes: jpg.len() as u64,
            original: false,
        }
    );
    assert_eq!(side, serde_json::to_vec_pretty(&rec).unwrap());
    let index = std::fs::read_to_string(day.join(layout::INDEX_FILE)).unwrap();
    assert_eq!(
        index,
        format!(
            "{{\"id\":\"20231114T221320250Z_imp-ab12-00000\",\
                 \"timestamp\":\"2023-11-14T22:13:20.250Z\",\"scene\":\"ir\",\"camera\":\"cam\",\
                 \"model\":\"import\",\"buckets\":[],\"labels\":[],\"bytes\":{}}}\n",
            jpg.len() + side.len()
        )
    );
    let names: std::collections::BTreeSet<String> = std::fs::read_dir(&day)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names.len(), 3, "{names:?}");
}

/// Audit 2026-11 phase 9, pinned before the shared frame writer: what a frame that cannot be
/// read or decoded answers, and that it leaves no folder behind.
#[test]
fn a_frame_that_cannot_be_read_or_decoded_names_its_file_and_leaves_nothing() {
    let root = crate::test_dirs::TempDir::new("import-bad");
    let dir = root.join("dataset");
    let src = root.join("f.jpg");
    let stats = ImageStats::compute(&crate::image::RgbImage {
        width: 1,
        height: 1,
        rgb: vec![0; 3],
    });
    let err = utc(
        &dir,
        "20261022-120000-ab12",
        &[fixed_frame(&src, 1, 1, stats)],
    )
    .unwrap_err();
    assert!(
        format!("{err:#}").starts_with(&format!("reading {}: ", src.display())),
        "{err:#}"
    );
    std::fs::write(&src, b"not an image").unwrap();
    let err = utc(
        &dir,
        "20261022-120000-ab12",
        &[fixed_frame(&src, 1, 1, stats)],
    )
    .unwrap_err();
    assert_eq!(err.to_string(), format!("decoding {}", src.display()));
    assert_eq!(err.chain().count(), 2, "{err:#}");
    assert!(!dir.exists(), "no folder for a frame that is not written");
}

#[test]
fn a_frame_after_a_torn_index_line_is_indexed_whole() {
    let root = std::env::temp_dir().join(format!("bop-import-torn-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    std::fs::create_dir_all(&root).unwrap();
    let src = root.join("f.jpg");
    let bytes = jpeg(false);
    std::fs::write(&src, &bytes).unwrap();
    let img = crate::image::decode(&bytes).unwrap();
    let base = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    let frame = |i: u32| Frame {
        file: src.clone(),
        image_name: "c.mp4".into(),
        camera: "cam".into(),
        time: frame_time(base, Some(f64::from(i))),
        width: img.width,
        height: img.height,
        stats: ImageStats::compute(&img),
        dhash: u64::from(i + 1) * 0x0101_0101,
        provenance: Provenance::default(),
    };
    let (rels, _) = utc(&dir, "20261022-120000-ab12", &[frame(0)]).unwrap();
    let index = LabelFrame::resolve(&dir, &rels[0])
        .unwrap()
        .jpg
        .parent()
        .unwrap()
        .join(layout::INDEX_FILE);
    // ENOSPC stopped an append part way: the frames went, the half line stayed.
    let mut text = std::fs::read(&index).unwrap();
    text.extend_from_slice(b"{\"id\":\"half");
    std::fs::write(&index, &text).unwrap();
    utc(&dir, "20261022-120000-ab12", &[frame(1)]).unwrap();
    let read = layout::read_lines::<IndexLine>(&index);
    assert_eq!((read.lines.len(), read.damaged), (2, 1));
    let _ = std::fs::remove_dir_all(&root);
}
