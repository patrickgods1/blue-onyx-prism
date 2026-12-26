//! Tests of the dataset check's report ([`super`]): the Wilson interval, size buckets, the tally,
//! and files the reader refuses.

use super::*;

fn close(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() < 1e-4 && (a.1 - b.1).abs() < 1e-4
}

#[test]
fn wilson_matches_known_values() {
    // Reference values (Wilson 1927; e.g. Newcombe 1998, method 3).
    assert!(
        close(wilson(5, 10), (0.236_594, 0.763_406)),
        "{:?}",
        wilson(5, 10)
    );
    assert!(
        close(wilson(0, 10), (0.0, 0.277_533)),
        "{:?}",
        wilson(0, 10)
    );
    assert!(
        close(wilson(10, 10), (0.722_467, 1.0)),
        "{:?}",
        wilson(10, 10)
    );
    assert!(
        close(wilson(81, 100), (0.722_21, 0.874_85)),
        "{:?}",
        wilson(81, 100)
    );
    assert!(close(wilson(1, 1), (0.206_543, 1.0)), "{:?}", wilson(1, 1));
    // Exact ends, no trial, more found than tried (clamped).
    assert_eq!(wilson(0, 57).0, 0.0);
    assert_eq!(wilson(57, 57).1, 1.0);
    assert_eq!(wilson(0, 0), (0.0, 1.0));
    assert_eq!(wilson(12, 10), wilson(10, 10));
    // Symmetric, and narrower with more boxes.
    let (a, b) = wilson(3, 20);
    let (c, d) = wilson(17, 20);
    assert!((a - (1.0 - d)).abs() < 1e-12 && (b - (1.0 - c)).abs() < 1e-12);
    let w57 = wilson(50, 57);
    let w570 = wilson(500, 570);
    assert!(w570.1 - w570.0 < w57.1 - w57.0);
    // 57 persons give about +/- 10 points at 88%.
    assert!((w57.1 - w57.0) > 0.15 && (w57.1 - w57.0) < 0.22, "{w57:?}");
}

#[test]
fn size_buckets_have_their_edges_in_the_upper_bucket() {
    let cases = [
        (0.0, 0),
        (7.99, 0),
        (8.0, 1),
        (11.99, 1),
        (12.0, 2),
        (23.9, 2),
        (24.0, 3),
        (47.99, 3),
        (48.0, 4),
        (900.0, 4),
        (f32::INFINITY, 4),
    ];
    for (px, b) in cases {
        assert_eq!(size_bucket(px), b, "{px}");
    }
    let labels: Vec<String> = (0..5).map(size_label).collect();
    assert_eq!(labels, ["under 8", "8-12", "12-24", "24-48", "48+"]);
    // NaN (a broken box) lands in the first bucket, never panics.
    assert_eq!(size_bucket(f32::NAN), 0);
}

#[test]
fn the_tally_and_the_json_round_trip() {
    let mut t = RecallTally::default();
    let fact = |class: &str, px: f32, found: bool| BoxFact {
        class: class.into(),
        short_px: px,
        found,
        // The cars stand at a static spot.
        at_spot: class == "car",
        under_floor: false,
    };
    t.add(
        "patio",
        "night",
        &[
            fact("person", 9.0, false),
            fact("person", 30.0, true),
            fact("car", 60.0, true),
        ],
    );
    t.add("patio", "night", &[fact("person", 30.0, true)]);
    t.add("front", "day", &[fact("car", 100.0, false)]);
    let mut r = RefineReport::new(
        "20261111-120000-abcd",
        4,
        RecipeInfo {
            model: "rfdetr-nano".into(),
            imgsz: 384,
            epochs: 8,
            batch: 4,
            from: "default".into(),
        },
    );
    r.finish(&t);
    assert_eq!((r.recall.boxes, r.recall.found), (5, 3));
    assert_eq!(
        (r.recall_at_spots.boxes, r.recall_at_spots.found),
        (2, 1),
        "the cars"
    );
    assert_eq!((r.recall_elsewhere.boxes, r.recall_elsewhere.found), (3, 2));
    assert_eq!(r.recall_at_spots.recall, Some(0.5));
    // A report of an earlier check (no spot fields) reads.
    let mut old = serde_json::to_value(&r).unwrap();
    for k in [
        "static_spots",
        "recall_at_spots",
        "recall_elsewhere",
        "adds_at_spots",
    ] {
        old.as_object_mut().unwrap().remove(k);
    }
    let back: RefineReport = serde_json::from_value(old).unwrap();
    assert_eq!(back.recall_at_spots, Recall::default());
    let g: Vec<(&str, &str, &str, u64, u64)> = r
        .recall_by_group
        .iter()
        .map(|g| {
            (
                g.camera.as_str(),
                g.scene.as_str(),
                g.class.as_str(),
                g.recall.boxes,
                g.recall.found,
            )
        })
        .collect();
    assert_eq!(
        g,
        [
            ("front", "day", "car", 1, 0),
            ("patio", "night", "car", 1, 1),
            ("patio", "night", "person", 3, 2),
        ]
    );
    let person = &r.recall_by_group[2].recall;
    assert_eq!(person.recall, Some(0.666_667));
    let (lo, hi) = wilson(2, 3);
    assert!((person.low - lo).abs() < 1e-6 && (person.high - hi).abs() < 1e-6);
    let sizes: Vec<(String, u64, u64)> = r
        .recall_by_size
        .iter()
        .map(|s| (s.bucket.clone(), s.recall.boxes, s.recall.found))
        .collect();
    assert_eq!(
        sizes,
        [
            ("under 8".to_string(), 0, 0),
            ("8-12".to_string(), 1, 0),
            ("12-24".to_string(), 0, 0),
            ("24-48".to_string(), 2, 2),
            ("48+".to_string(), 2, 1),
        ]
    );
    assert_eq!(r.recall_by_size[0].recall.recall, None);
    assert_eq!(
        (r.recall_by_size[1].min_px, r.recall_by_size[1].max_px),
        (Some(8.0), Some(12.0))
    );
    assert_eq!(r.recall_by_size[4].max_px, None);
    // The JSON reads back as it was, and the file is written whole.
    let dir = std::env::temp_dir().join(format!("bop-refine-report-{}", uuid::Uuid::new_v4()));
    // A folder under review that is not there (an unmounted drive) is not created.
    let e = r.write(&dir).unwrap_err().to_string();
    assert!(e.contains("is not available"), "{e}");
    assert!(!dir.exists(), "the vanished folder was created again");
    std::fs::create_dir_all(&dir).unwrap();
    let path = r.write(&dir).unwrap();
    // A second write replaces it in the existing refine/ folder.
    assert_eq!(r.write(&dir).unwrap(), path);
    assert_eq!(path, dir.join("refine").join("report.json"));
    let back: RefineReport = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(back, r);
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(v["recall_by_group"][2]["boxes"], 3, "flattened: {v}");
    assert_eq!(v["found_score"], 0.3);
    let left: Vec<_> = std::fs::read_dir(dir.join("refine")).unwrap().collect();
    assert_eq!(left.len(), 1, "no temporary file left");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_box_under_the_size_floor_counts_in_the_size_table_only() {
    let fact = |px: f32, found: bool, under_floor: bool| BoxFact {
        class: "person".into(),
        short_px: px,
        found,
        at_spot: false,
        under_floor,
    };
    let mut t = RecallTally::default();
    t.add(
        "patio",
        "night",
        &[
            fact(6.0, false, true),
            fact(7.0, true, true),
            fact(30.0, true, false),
        ],
    );
    let total = t.total();
    assert_eq!((total.boxes, total.found), (1, 1), "an ignore region");
    assert_eq!((t.elsewhere().boxes, t.at_spots().boxes), (1, 0));
    assert_eq!(t.by_group()[0].recall.boxes, 1);
    let sizes = t.by_size();
    assert_eq!(
        (sizes[0].recall.boxes, sizes[0].recall.found),
        (2, 1),
        "the table a floor is chosen from keeps them"
    );
}

/// Audit 2026-11 (QA-202): the one reader of the report (the Refine tab's and the quick
/// check's pace): none for no file, refused past [`MAX_REPORT_BYTES`] before it is read, a
/// newer format "newer" even when it would not parse here, this format's broken file
/// "damaged", this format's report read.
#[test]
fn the_reader_refuses_too_large_newer_and_damaged_reports() {
    let dir = crate::test_dirs::TempDir::new("refine-report-read");
    let path = quick_report_path(&dir);
    assert_eq!(read(&path), (None, None), "no file is no error");
    std::fs::create_dir_all(dir.join(REPORT_DIR)).unwrap();
    let mut r = RefineReport::new(
        "20261111-120000-abcd",
        4,
        RecipeInfo {
            model: "rfdetr-nano".into(),
            imgsz: 384,
            epochs: 8,
            batch: 4,
            from: "default".into(),
        },
    );
    r.mode = Mode::Model;
    assert_eq!(r.write(&dir).unwrap(), path);
    assert_eq!(read(&path), (Some(r.clone()), None));

    let mut newer = serde_json::to_value(&r).unwrap();
    newer["version"] = (REPORT_VERSION + 1).into();
    newer["folds"] = "a field of another shape".into();
    std::fs::write(&path, newer.to_string()).unwrap();
    let (none, why) = read(&path);
    let why = why.unwrap();
    assert!(none.is_none());
    let words = format!(
        "was written by a newer version of this program (report format {}, this one reads \
             up to {REPORT_VERSION}); update to see it",
        REPORT_VERSION + 1
    );
    assert!(why.ends_with(&words), "{why}");

    newer["version"] = REPORT_VERSION.into();
    std::fs::write(&path, newer.to_string()).unwrap();
    let (none, why) = read(&path);
    assert!(none.is_none());
    let why = why.unwrap();
    assert!(
        why.contains("is damaged and was not read (")
            && why.ends_with("); the next check writes a new one"),
        "{why}"
    );

    // Sparse: the size is checked before a byte is read.
    let f = std::fs::File::create(&path).unwrap();
    f.set_len(MAX_REPORT_BYTES + 1).unwrap();
    drop(f);
    let (none, why) = read(&path);
    assert!(none.is_none());
    assert!(why.unwrap().ends_with(&format!(
        "is too large to be a report of the refine check ({} bytes)",
        MAX_REPORT_BYTES + 1
    )));
}
