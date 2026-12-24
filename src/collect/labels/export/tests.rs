//! Tests of the exports ([`super`]): splits, the files of each format, and real exports of temporary
//! review folders, failed and stopped ones too.

use super::super::Source;
use super::*;

#[test]
fn a_preview_leaves_out_boxes_a_reviewer_has_yet_to_decide() {
    let mut flagged = super::super::tests_support::auto_box("person");
    flagged.auto.triage = Some(super::super::Triage::Review);
    let plain = super::super::tests_support::auto_box("car");
    let p = preview(&LabelFile {
        boxes: vec![flagged, plain],
        ..LabelFile::default()
    });
    assert_eq!(p.boxes.len(), 1);
    assert_eq!(p.boxes[0].label, "car");
    assert_eq!(p.boxes[0].state, BoxState::Accepted);
}

#[test]
fn only_frames_with_nothing_but_parked_boxes_are_listed() {
    let parked = |bbox: [f32; 4]| {
        let mut b = lb("car", bbox, BoxState::Accepted);
        b.reason = Some(spots::PARKED_REASON.into());
        b.auto.parked = Some(super::super::ParkedMark {
            since: "2026-10-01".into(),
            bbox: [10.0, 10.0, 50.0, 50.0],
        });
        b
    };
    let f = frame(vec![parked([11.0, 11.0, 50.0, 50.0])], false);
    let key = "cam/200x100/car/10,10,50,50".to_string();
    assert_eq!(f.parked_spots(), std::slice::from_ref(&key));
    // Two boxes at one spot are one spot.
    let two = frame(
        vec![
            parked([11.0, 11.0, 50.0, 50.0]),
            parked([10.0, 10.0, 50.0, 50.0]),
        ],
        false,
    );
    assert_eq!(two.parked_spots(), std::slice::from_ref(&key));
    // Another label on the frame, and a box a reviewer moved or renamed.
    let mixed = vec![
        parked([1.0, 1.0, 9.0, 9.0]),
        lb("car", [20.0, 20.0, 60.0, 60.0], BoxState::Accepted),
    ];
    assert!(frame(mixed, false).parked_spots().is_empty());
    let mut moved = parked([1.0, 1.0, 9.0, 9.0]);
    moved.orig_bbox = Some([2.0, 2.0, 9.0, 9.0]);
    assert!(frame(vec![moved], false).parked_spots().is_empty());
    let mut renamed = parked([1.0, 1.0, 9.0, 9.0]);
    renamed.model_label = Some("truck".into());
    assert!(frame(vec![renamed], false).parked_spots().is_empty());
    // A rejected box is no training box, and an empty frame has no spot.
    let side = lb("car", [20.0, 20.0, 60.0, 60.0], BoxState::Rejected);
    assert_eq!(
        frame(vec![parked([11.0, 11.0, 50.0, 50.0]), side], false).parked_spots(),
        std::slice::from_ref(&key)
    );
    assert!(frame(Vec::new(), true).parked_spots().is_empty());
    let file = ignore_file(&[f]);
    assert_eq!(file.parked.values().next(), Some(&vec![key]));
    assert!(file.images.is_empty());
}

fn g(c: &str, d: &str) -> Group {
    (c.to_string(), d.to_string())
}

fn frame(boxes: Vec<LabelBox>, empty: bool) -> ExportFrame {
    ExportFrame {
        rel: layout::parse_rel("ir/cam/2026-10-22/20261022T010203004Z_abcd.jpg").unwrap(),
        name: "ir.cam.2026-10-22.20261022T010203004Z_abcd.jpg".into(),
        image: PathBuf::from("x.jpg"),
        width: 200,
        height: 100,
        buckets: vec![Bucket::Suppressed],
        split: Split::Val,
        labels: LabelFile {
            status: Status::Reviewed,
            empty_confirmed: empty,
            boxes,
            ..LabelFile::default()
        },
        floor: None,
    }
}

fn lb(label: &str, b: [f32; 4], state: BoxState) -> LabelBox {
    LabelBox {
        label: label.into(),
        bbox: b,
        source: Source::Model,
        score: Some(0.9),
        state,
        origin: None,
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: Default::default(),
    }
}

fn classes() -> Vec<String> {
    vec!["person".into(), "dog".into(), "raccoon".into()]
}

#[test]
fn yolo_lines_are_normalised_and_clamped() {
    let f = frame(
        vec![
            lb("dog", [20.0, 10.0, 60.0, 50.0], BoxState::Accepted),
            lb("person", [150.0, 50.0, 260.0, 130.0], BoxState::Added),
            lb("person", [0.0, 0.0, 10.0, 10.0], BoxState::Rejected),
            lb("raccoon", [250.0, 0.0, 300.0, 10.0], BoxState::Accepted),
        ],
        false,
    );
    let txt = yolo_txt(&f, &classes()).unwrap();
    assert_eq!(
        txt, "1 0.200000 0.300000 0.200000 0.400000\n0 0.875000 0.750000 0.250000 0.500000\n",
        "rejected and outside boxes left out, the clipped box clamped"
    );
    let bad = frame(
        vec![lb("unicorn", [0.0, 0.0, 5.0, 5.0], BoxState::Accepted)],
        false,
    );
    assert!(yolo_txt(&bad, &classes()).is_err());
    assert_eq!(yolo_txt(&frame(vec![], true), &classes()).unwrap(), "");
}

#[test]
fn coco_ids_and_boxes() {
    let a = frame(
        vec![
            lb("raccoon", [10.1, 20.2, 30.3, 40.4], BoxState::Accepted),
            lb("dog", [0.0, 0.0, 5.0, 5.0], BoxState::Rejected),
        ],
        false,
    );
    let mut b = frame(
        vec![lb("person", [0.0, 0.0, 300.0, 50.0], BoxState::Added)],
        false,
    );
    b.name = "second.jpg".into();
    let empty = frame(vec![], true);
    let v = coco_json(&[&a, &b, &empty], &classes()).unwrap();
    assert_eq!(
        v["categories"][0],
        serde_json::json!({"id": 1, "name": "person", "supercategory": "object"})
    );
    assert_eq!(v["categories"][2]["id"], 3);
    assert_eq!(v["images"][1]["id"], 2);
    assert_eq!(v["images"][1]["file_name"], "second.jpg");
    assert_eq!(v["images"].as_array().unwrap().len(), 3);
    let anns = v["annotations"].as_array().unwrap();
    assert_eq!(anns.len(), 2);
    assert_eq!(anns[0]["id"], 1);
    assert_eq!(anns[0]["image_id"], 1);
    assert_eq!(anns[0]["category_id"], 3);
    assert_eq!(anns[0]["bbox"], serde_json::json!([10.1, 20.2, 20.2, 20.2]));
    assert_eq!(anns[0]["area"], 408.04);
    assert_eq!(anns[1]["id"], 2);
    assert_eq!(anns[1]["image_id"], 2);
    assert_eq!(
        anns[1]["bbox"],
        serde_json::json!([0.0, 0.0, 200.0, 50.0]),
        "clamped"
    );
    // It reads back through the benchmark's COCO parser.
    let parsed = crate::benchmark::images::parse_coco(&v.to_string()).unwrap();
    assert_eq!(parsed[0].1[0].label, "raccoon");
    assert!(parsed[2].1.is_empty());
}

#[test]
fn benchmark_manifest_tags_and_objects() {
    let f = frame(
        vec![lb("dog", [1.0, 2.0, 3.0, 4.0], BoxState::Accepted)],
        false,
    );
    let e = frame(vec![], true);
    let m = benchmark_manifest(&[&f, &e], &classes(), "review-x");
    assert_eq!(m.scored_labels.as_deref(), Some(classes().as_slice()));
    assert_eq!(
        m.images[0].tags,
        [
            "ir",
            "camera:cam",
            "date:2026-10-22",
            "split:val",
            "bucket:suppressed"
        ]
    );
    assert!(m.images[1].tags.contains(&"hard-negative".to_string()));
    assert_eq!(m.images[1].objects.as_ref().unwrap().len(), 0);
    assert!(m.has_ground_truth());
    let text = serde_json::to_string(&m).unwrap();
    assert_eq!(Manifest::parse(&text).unwrap(), m);
    // A random pick of the Review queue is tagged `random`; an unknown pick is not.
    let mut r = frame(vec![], true);
    r.labels.review_pick = Some(ReviewPick::Random);
    let mut u = frame(vec![], true);
    u.labels.review_pick = Some(ReviewPick::Other("stratified".into()));
    let m = benchmark_manifest(&[&f, &r, &u], &classes(), "review-x");
    assert_eq!(m.images[1].tags.last().map(String::as_str), Some("random"));
    for i in [0, 2] {
        assert!(!m.images[i].tags.iter().any(|t| t == "random"), "{i}");
    }
}

#[test]
fn frame_notes_list_the_random_picks_and_read_without_them() {
    let named = |name: &str, pick: Option<ReviewPick>, bulk: bool| {
        let mut f = frame(vec![], false);
        f.name = name.into();
        f.labels.review_pick = pick;
        f.labels.bulk_accepted = bulk;
        f
    };
    let frames = [
        named("c.jpg", Some(ReviewPick::Random), false),
        named("a.jpg", Some(ReviewPick::Random), true),
        named("b.jpg", None, true),
        named("d.jpg", Some(ReviewPick::Other("stratified".into())), false),
    ];
    let notes = frame_notes(&frames);
    assert_eq!(notes.version, FRAMES_VERSION);
    assert_eq!(notes.version, 1, "an added list, no new version");
    assert_eq!(notes.random_pick, ["a.jpg", "c.jpg"], "sorted");
    assert_eq!(notes.bulk_accepted, ["a.jpg", "b.jpg"]);
    let v = serde_json::to_value(&notes).unwrap();
    assert_eq!(v["random_pick"], serde_json::json!(["a.jpg", "c.jpg"]));
    let back: FrameNotes = serde_json::from_value(v).unwrap();
    assert_eq!(back, notes);
    // A frames.json of an earlier build has no such key: no random picks.
    let old: FrameNotes = serde_json::from_str(
        r#"{"version": 1, "empty_confirmed": ["e.jpg"], "bulk_accepted": []}"#,
    )
    .unwrap();
    assert!(old.random_pick.is_empty());
    assert_eq!(old.empty_confirmed, ["e.jpg"]);
}

#[test]
fn splits_are_deterministic_and_respect_holdouts() {
    let groups: BTreeSet<Group> = [
        g("drive", "2026-10-20"),
        g("drive", "2026-10-21"),
        g("yard", "2026-10-20"),
        g("yard", "2026-10-21"),
        g("porch", "2026-10-21"),
    ]
    .into_iter()
    .collect();
    let cfg = SplitConfig::default();
    let a = assign_splits(&groups, &cfg);
    assert_eq!(a, assign_splits(&groups, &cfg), "deterministic");
    assert!(a.values().any(|s| *s == Split::Val));
    assert!(a.values().any(|s| *s == Split::Train));
    // Adding a group keeps the others where they were unless the at-least-one rule applies.
    let mut more = groups.clone();
    more.insert(g("drive", "2026-10-22"));
    let b = assign_splits(&more, &cfg);
    let moved = groups.iter().filter(|k| a[*k] != b[*k]).count();
    assert!(moved <= 1, "{a:?} vs {b:?}");
    let explicit = SplitConfig {
        holdout_cameras: vec!["yard".into()],
        holdout_days: vec!["2026-10-21".into()],
        ..SplitConfig::default()
    };
    let e = assign_splits(&groups, &explicit);
    assert_eq!(e[&g("drive", "2026-10-20")], Split::Train);
    assert_eq!(e[&g("drive", "2026-10-21")], Split::Val);
    assert_eq!(e[&g("yard", "2026-10-20")], Split::Val);
    let none = SplitConfig {
        holdout_fraction: 0.0,
        ..SplitConfig::default()
    };
    assert!(
        assign_splits(&groups, &none)
            .values()
            .all(|s| *s == Split::Train)
    );
    let all = SplitConfig {
        holdout_fraction: 1.0,
        ..SplitConfig::default()
    };
    let x = assign_splits(&groups, &all);
    assert_eq!(x.values().filter(|s| **s == Split::Train).count(), 1);
    let one: BTreeSet<Group> = [g("a", "2026-01-01")].into_iter().collect();
    assert_eq!(assign_splits(&one, &cfg).len(), 1);
}

/// [`hash_heldout`] is [`assign_splits`]' rule per day: over a grid of cameras, dates and
/// fractions, every group splits as the function says unless the guard had to move one, and
/// the hash is still the one of `camera/date`.
#[test]
fn the_per_day_hash_rule_agrees_with_assign_splits() {
    let cameras = ["drive", "yard", "porch", "back-door", "cam 7"];
    let dates: Vec<String> = (1..=28).map(|d| format!("2026-10-{d:02}")).collect();
    let grid: BTreeSet<Group> = cameras
        .iter()
        .flat_map(|c| dates.iter().map(|d| g(c, d)))
        .collect();
    let small: BTreeSet<Group> = grid.iter().take(3).cloned().collect();
    let (mut held, mut trained, mut guarded) = (0, 0, 0);
    for groups in [&grid, &small] {
        for frac in [
            0.0f32,
            0.01,
            0.05,
            0.2,
            DEFAULT_HOLDOUT_FRACTION,
            0.5,
            0.9,
            1.0,
        ] {
            let cfg = SplitConfig {
                holdout_fraction: frac,
                ..SplitConfig::default()
            };
            let splits = assign_splits(groups, &cfg);
            let rule: BTreeMap<&Group, bool> = groups
                .iter()
                .map(|x| (x, hash_heldout(&x.0, &x.1, f64::from(frac))))
                .collect();
            // The guard moves one group, only when a side would be empty.
            let one_sided = rule.values().all(|v| *v) || !rule.values().any(|v| *v);
            let moved = rule
                .iter()
                .filter(|(x, val)| (splits[**x] == Split::Val) != **val)
                .count();
            if one_sided && frac > 0.0 {
                assert_eq!(moved, 1, "{frac}");
                guarded += 1;
            } else {
                assert_eq!(moved, 0, "{frac}");
            }
            held += rule.values().filter(|v| **v).count();
            trained += rule.values().filter(|v| !**v).count();
        }
    }
    assert!(
        held > 100 && trained > 100 && guarded > 0,
        "{held} {trained} {guarded}"
    );
    // The hash is that of the joined name, as before the factoring.
    use sha2::Digest;
    let d = sha2::Sha256::digest(b"drive/2026-10-20");
    let want = u64::from_be_bytes(d[..8].try_into().unwrap());
    assert_eq!(group_hash(&g("drive", "2026-10-20")), want);
    assert!(!hash_heldout("drive", "2026-10-20", 0.0));
    assert!(hash_heldout("drive", "2026-10-20", 1.0));
}

#[test]
fn the_class_filter_keeps_frames_with_a_training_box_of_a_named_class() {
    let dog = frame(
        vec![
            lb("dog", [1.0, 1.0, 9.0, 9.0], BoxState::Accepted),
            lb("person", [20.0, 1.0, 29.0, 9.0], BoxState::Added),
        ],
        false,
    );
    let rejected_dog = frame(
        vec![
            lb("dog", [1.0, 1.0, 9.0, 9.0], BoxState::Rejected),
            lb("person", [20.0, 1.0, 29.0, 9.0], BoxState::Accepted),
        ],
        false,
    );
    let empty = frame(vec![], true);
    let all = ClassFilter::default();
    assert!(all.keeps(&dog.labels) && all.keeps(&rejected_dog.labels) && all.keeps(&empty.labels));
    let only_dog = ClassFilter {
        labels: vec!["dog".into()],
        include_empty: true,
    };
    assert!(only_dog.keeps(&dog.labels));
    assert!(
        !only_dog.keeps(&rejected_dog.labels),
        "a rejected box is no training box"
    );
    assert!(only_dog.keeps(&empty.labels));
    let no_empty = ClassFilter {
        include_empty: false,
        ..only_dog.clone()
    };
    assert!(!no_empty.keeps(&empty.labels));
    let every_class_no_empty = ClassFilter {
        labels: vec![],
        include_empty: false,
    };
    assert!(every_class_no_empty.keeps(&dog.labels) && !every_class_no_empty.keeps(&empty.labels));
    assert!(only_dog.check(&classes()).is_ok());
    let e = ClassFilter {
        labels: vec!["unicorn".into()],
        include_empty: true,
    }
    .check(&classes())
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("'unicorn' is not in the class list") && e.contains("Dataset tab"),
        "{e}"
    );
}

/// A reviewed frame (64x48 image, sidecar, label file) of `camera` on `date`.
fn put_reviewed(
    dir: &Path,
    camera: &str,
    date: &str,
    stem: &str,
    boxes: Vec<LabelBox>,
    empty: bool,
) {
    let day = dir.join("day").join(camera).join(date);
    std::fs::create_dir_all(&day).unwrap();
    image::RgbImage::from_pixel(64, 48, image::Rgb([90, 90, 90]))
        .save(day.join(format!("{stem}.jpg")))
        .unwrap();
    let mut r = super::super::super::record::empty_record();
    r.id = stem.into();
    r.camera = camera.into();
    r.width = 64;
    r.height = 48;
    std::fs::write(
        day.join(format!("{stem}.json")),
        serde_json::to_vec(&r).unwrap(),
    )
    .unwrap();
    let f = LabelFile {
        status: Status::Reviewed,
        empty_confirmed: empty,
        boxes,
        ..LabelFile::default()
    };
    super::super::write(
        &day.join(format!("{stem}{}", super::super::LABELS_SUFFIX)),
        &f,
    )
    .unwrap();
}

/// N24: a frame sent back to review between the selection and the walk of the queue is in both.
/// The second copy into the X-AnyLabeling folder went through the hard link the first one had
/// made, and emptied the dataset's own image.
#[test]
fn a_frame_sent_back_during_an_export_is_exported_once_and_keeps_its_image() {
    let root = crate::test_dirs::TempDir::new("export-both");
    let dir = root.join("dataset");
    let person = lb("person", [1.0, 1.0, 30.0, 40.0], BoxState::Accepted);
    put_reviewed(&dir, "drive", "2026-10-21", "a", vec![person], false);
    layout::append_review(&dir, &["day/drive/2026-10-21/a.jpg".to_string()]).unwrap();
    let day = dir.join("day/drive/2026-10-21");
    let image = std::fs::read(day.join("a.jpg")).unwrap();
    let split = SplitConfig::default();
    let selected = reviewed_frames_filtered(&dir, &classes(), &split, &ClassFilter::default());
    super::super::update(&day.join("a.labels.json"), |f| {
        let mut f = f.unwrap();
        f.status = Status::Unreviewed;
        Ok(Some(f))
    })
    .unwrap();
    let req = ExportRequest {
        formats: vec![Format::XAnyLabeling],
        include_unreviewed: true,
        ..all_formats(root.join("out"))
    };
    let r = run_selected(&dir, &classes(), &req, &ClassFilter::default(), selected);
    assert_eq!(
        std::fs::read(day.join("a.jpg")).unwrap().len(),
        image.len(),
        "the dataset's image"
    );
    let r = r.unwrap();
    assert_eq!((r.frames, r.unreviewed_frames), (1, 0));
    let x: xany::XFile = serde_json::from_slice(
        &std::fs::read(root.join("out/xanylabeling/day.drive.2026-10-21.a.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(serde_json::to_value(&x.checked).unwrap(), true);
}

#[test]
fn a_filtered_export_keeps_other_class_boxes_and_records_the_filter() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    put_reviewed(
        &dir,
        "drive",
        "2026-10-21",
        "a",
        vec![
            lb("raccoon", [4.0, 4.0, 20.0, 20.0], BoxState::Accepted),
            lb("person", [30.0, 4.0, 60.0, 40.0], BoxState::Added),
        ],
        false,
    );
    put_reviewed(
        &dir,
        "drive",
        "2026-10-21",
        "b",
        vec![lb("person", [1.0, 1.0, 9.0, 9.0], BoxState::Accepted)],
        false,
    );
    put_reviewed(
        &dir,
        "yard",
        "2026-10-22",
        "c",
        vec![lb("raccoon", [1.0, 1.0, 9.0, 9.0], BoxState::Rejected)],
        true,
    );
    let req = |out: &str| ExportRequest {
        formats: vec![Format::Yolo, Format::Benchmark],
        out_dir: root.join(out),
        split: SplitConfig {
            holdout_cameras: vec!["yard".into()],
            ..SplitConfig::default()
        },
        benchmark_split: BenchSplit::All,
        include_unreviewed: false,
        hidden_classes: Vec::new(),
        size_floor: None,
        heldout: None,
    };
    let filter = ClassFilter {
        labels: vec!["raccoon".into()],
        include_empty: true,
    };
    let r = run_filtered(&dir, &classes(), &req("one"), &filter).unwrap();
    assert_eq!((r.frames, r.filtered_out, r.empty_confirmed), (2, 1, 1));
    assert_eq!(
        r.per_class.get("person"),
        Some(&1),
        "the kept frame's person stays labelled"
    );
    let txt =
        std::fs::read_to_string(root.join("one/labels/train/day.drive.2026-10-21.a.txt")).unwrap();
    let ids: Vec<&str> = txt.lines().map(|l| &l[..1]).collect();
    assert_eq!(ids, ["2", "0"], "class ids follow the class list");
    assert!(
        !root
            .join("one/labels/train/day.drive.2026-10-21.b.txt")
            .exists()
    );
    assert!(
        root.join("one/labels/val/day.yard.2026-10-22.c.txt")
            .is_file()
    );
    let report: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("one/export.json")).unwrap())
            .unwrap();
    assert_eq!(
        report["class_filter"],
        serde_json::json!({"labels": ["raccoon"], "include_empty": true})
    );
    assert_eq!(report["filtered_out"], 1);
    // Without confirmed-empty frames.
    let r = run_filtered(
        &dir,
        &classes(),
        &req("two"),
        &ClassFilter {
            include_empty: false,
            ..filter.clone()
        },
    )
    .unwrap();
    assert_eq!((r.frames, r.filtered_out, r.empty_confirmed), (1, 2, 0));
    // No filter: every reviewed frame, as before.
    let r = run(&dir, &classes(), &req("three")).unwrap();
    assert_eq!((r.frames, r.filtered_out), (3, 0));
    assert_eq!(r.class_filter, ClassFilter::default());
    // A filter nothing matches says so; a label outside the class list is refused.
    let e = run_filtered(
        &dir,
        &classes(),
        &req("four"),
        &ClassFilter {
            labels: vec!["dog".into()],
            include_empty: false,
        },
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("left out by the class filter"), "{e}");
    assert!(
        run_filtered(
            &dir,
            &classes(),
            &req("five"),
            &ClassFilter {
                labels: vec!["fox".into()],
                include_empty: true
            }
        )
        .is_err()
    );
    assert!(!root.join("four").exists() && !root.join("five").exists());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn unsure_boxes_left_out_of_yolo_marked_in_coco_and_ignored_in_the_benchmark() {
    let unsure = LabelBox {
        difficult: true,
        ..lb("raccoon", [100.0, 10.0, 140.0, 40.0], BoxState::Accepted)
    };
    let f = frame(
        vec![
            lb("dog", [20.0, 10.0, 60.0, 50.0], BoxState::Accepted),
            unsure,
        ],
        false,
    );
    assert_eq!(
        yolo_txt(&f, &classes()).unwrap(),
        "1 0.200000 0.300000 0.200000 0.400000\n",
        "the unsure box is left out, the frame's other box stays"
    );
    let only = frame(f.labels.boxes[1..].to_vec(), false);
    assert_eq!(
        yolo_txt(&only, &classes()).unwrap(),
        "",
        "a frame of unsure boxes stays"
    );
    let v = coco_json(&[&f], &classes()).unwrap();
    let anns = v["annotations"].as_array().unwrap();
    assert_eq!(anns.len(), 2);
    assert!(anns[0].get("attributes").is_none());
    assert_eq!(
        anns[1]["attributes"],
        serde_json::json!({"difficult": true})
    );
    let m = benchmark_manifest(&[&f], &classes(), "t");
    let objs = m.images[0].objects.as_ref().unwrap();
    assert_eq!(
        objs.iter().map(|o| o.ignore).collect::<Vec<_>>(),
        [false, true]
    );
}

#[test]
fn too_small_rejects_are_ignored_in_the_benchmark_and_listed_for_training() {
    let tiny = LabelBox {
        reject_reason: Some(super::super::RejectReason::TooSmall),
        ..lb("person", [20.0, 10.0, 24.0, 18.0], BoxState::Rejected)
    };
    let unsure = LabelBox {
        difficult: true,
        ..lb("raccoon", [100.0, 10.0, 140.0, 40.0], BoxState::Accepted)
    };
    let wrong = lb("dog", [50.0, 50.0, 60.0, 60.0], BoxState::Rejected);
    // Off the frame once clamped: nothing to ignore.
    let gone = LabelBox {
        reject_reason: Some(super::super::RejectReason::TooSmall),
        ..lb("person", [300.0, 10.0, 320.0, 30.0], BoxState::Rejected)
    };
    let keep = lb("dog", [20.0, 10.0, 60.0, 50.0], BoxState::Accepted);
    let f = frame(vec![keep, tiny, unsure, wrong, gone], false);
    // Neither reaches YOLO or COCO as a label: the rejected box was never one.
    assert_eq!(
        yolo_txt(&f, &classes()).unwrap(),
        "1 0.200000 0.300000 0.200000 0.400000\n"
    );
    assert_eq!(
        coco_json(&[&f], &classes()).unwrap()["annotations"]
            .as_array()
            .unwrap()
            .len(),
        2,
        "the accepted box and the unsure one"
    );
    let m = benchmark_manifest(&[&f], &classes(), "t");
    let objs: Vec<(&str, bool)> = m.images[0]
        .objects
        .iter()
        .flatten()
        .map(|o| (o.label.as_str(), o.ignore))
        .collect();
    assert_eq!(
        objs,
        [("dog", false), ("person", true), ("raccoon", true)],
        "the plain reject is no ground truth"
    );
    let plain = frame(
        vec![lb("dog", [1.0, 1.0, 9.0, 9.0], BoxState::Accepted)],
        true,
    );
    let file = ignore_file(&[f.clone(), plain]);
    assert_eq!(file.version, IGNORE_VERSION);
    assert_eq!(file.images.len(), 1, "a frame without any is not listed");
    assert_eq!(
        file.images[&f.name],
        [
            IgnoreBox {
                label: "person".into(),
                cx: 0.11,
                cy: 0.14,
                w: 0.02,
                h: 0.08,
                size_floor: false,
            },
            IgnoreBox {
                label: "raccoon".into(),
                cx: 0.6,
                cy: 0.25,
                w: 0.2,
                h: 0.3,
                size_floor: false,
            },
        ]
    );
}

fn floor_384() -> Option<SizeFloor> {
    Some(SizeFloor {
        px: 10.0,
        input: 384,
    })
}

#[test]
fn a_box_under_the_size_floor_is_exported_as_an_unsure_box_is() {
    // 200 x 100 at 384: 4 px wide is 7.7 px, under 10; the dog is 77 px.
    let tiny = lb("person", [100.0, 10.0, 104.0, 30.0], BoxState::Accepted);
    let dog = lb("dog", [20.0, 10.0, 60.0, 50.0], BoxState::Accepted);
    let unsure = LabelBox {
        difficult: true,
        ..lb("raccoon", [120.0, 10.0, 160.0, 40.0], BoxState::Accepted)
    };
    let mut f = frame(vec![dog.clone(), tiny.clone(), unsure.clone()], false);
    let off = f.clone();
    f.floor = floor_384();
    assert!(f.under_floor(&f.labels.boxes[1]));
    assert!(!f.under_floor(&f.labels.boxes[0]) && !f.under_floor(&f.labels.boxes[2]));
    assert_eq!(
        yolo_txt(&f, &classes()).unwrap(),
        "1 0.200000 0.300000 0.200000 0.400000\n",
        "out of the labels"
    );
    assert_eq!(
        yolo_txt(&off, &classes()).unwrap(),
        "1 0.200000 0.300000 0.200000 0.400000\n0 0.510000 0.200000 0.020000 0.200000\n",
        "the floor off: a label as before"
    );
    let file = ignore_file(&[f.clone()]);
    let regions: Vec<(&str, bool)> = file.images[&f.name]
        .iter()
        .map(|b| (b.label.as_str(), b.size_floor))
        .collect();
    assert_eq!(regions, [("person", true), ("raccoon", false)]);
    let text = serde_json::to_string(&ignore_file(std::slice::from_ref(&off))).unwrap();
    assert!(!text.contains("size_floor"), "{text}");
    // An older reader of ignore.json reads the marked region like any other.
    #[derive(Deserialize)]
    struct OldBox {
        label: String,
    }
    #[derive(Deserialize)]
    struct OldFile {
        images: BTreeMap<String, Vec<OldBox>>,
    }
    let mut marked = ignore_file(&[f.clone()]);
    marked.size_floor = floor_384();
    let old: OldFile = serde_json::from_slice(&json_bytes(&marked).unwrap()).unwrap();
    assert_eq!(old.images[&f.name][0].label, "person");
    let coco = coco_json(&[&f], &classes()).unwrap();
    let attrs: Vec<serde_json::Value> = coco["annotations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a.get("attributes").cloned().unwrap_or_default())
        .collect();
    assert_eq!(
        attrs,
        [
            serde_json::Value::Null,
            serde_json::json!({"difficult": true, "size_floor": true}),
            serde_json::json!({"difficult": true}),
        ]
    );
    assert_eq!(
        coco_json(&[&off], &classes()).unwrap()["annotations"][1].get("attributes"),
        None
    );
    let m = benchmark_manifest(&[&f], &classes(), "t");
    let objs: Vec<(&str, bool)> = m.images[0]
        .objects
        .iter()
        .flatten()
        .map(|o| (o.label.as_str(), o.ignore))
        .collect();
    assert_eq!(objs, [("dog", false), ("person", true), ("raccoon", true)]);
    // X-AnyLabeling keeps every training box as it is.
    assert_eq!(f.training_boxes().len(), 3);
    assert_eq!(f.boxes().len(), 2);
    // A box already an ignore region, or no training box, is not the floor's.
    let mut rejected = tiny.clone();
    rejected.state = BoxState::Rejected;
    let tiny_unsure = LabelBox {
        difficult: true,
        ..tiny
    };
    assert!(!f.under_floor(&rejected) && !f.under_floor(&tiny_unsure));
}

#[test]
fn an_export_with_a_size_floor_changes_no_label_file_and_says_what_it_did() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    // 64 x 48 frames at 384: 1 px wide is 6 px, under the floor of 10.
    let tiny = |label: &str| lb(label, [1.0, 1.0, 2.0, 9.0], BoxState::Accepted);
    let big = |label: &str| lb(label, [30.0, 4.0, 60.0, 40.0], BoxState::Accepted);
    put_reviewed(
        &dir,
        "drive",
        "2026-10-21",
        "a",
        vec![big("dog"), tiny("person")],
        false,
    );
    put_reviewed(
        &dir,
        "drive",
        "2026-10-21",
        "b",
        vec![tiny("person")],
        false,
    );
    put_reviewed(
        &dir,
        "yard",
        "2026-10-22",
        "c",
        vec![tiny("raccoon")],
        false,
    );
    put_reviewed(&dir, "yard", "2026-10-22", "d", vec![big("person")], false);
    let files: Vec<PathBuf> = [
        "drive/2026-10-21/a",
        "drive/2026-10-21/b",
        "yard/2026-10-22/c",
    ]
    .iter()
    .map(|p| {
        dir.join("day")
            .join(format!("{p}{}", super::super::LABELS_SUFFIX))
    })
    .collect();
    let bytes = || {
        files
            .iter()
            .map(|p| std::fs::read(p).unwrap())
            .collect::<Vec<_>>()
    };
    let before = bytes();
    let req = |out: &str, floor: Option<SizeFloor>| ExportRequest {
        formats: Format::ALL.to_vec(),
        out_dir: root.join(out),
        split: SplitConfig {
            holdout_cameras: vec!["yard".into()],
            ..SplitConfig::default()
        },
        benchmark_split: BenchSplit::All,
        include_unreviewed: false,
        hidden_classes: Vec::new(),
        size_floor: floor,
        heldout: None,
    };
    let off = run(&dir, &classes(), &req("off", None)).unwrap();
    let on = run(&dir, &classes(), &req("on", floor_384())).unwrap();
    assert_eq!(bytes(), before, "the label files are never rewritten");
    // Off: nothing new in the files.
    for name in ["export.json", IGNORE_FILE] {
        let text = std::fs::read_to_string(root.join("off").join(name)).unwrap();
        assert!(!text.contains("floor"), "{name}: {text}");
    }
    assert_eq!((off.size_floor, off.under_floor.as_ref()), (None, None));
    assert_eq!(off.per_class.get("person"), Some(&3));
    // On: recorded and counted per split and class.
    assert_eq!(on.size_floor, floor_384());
    let u = on.under_floor.clone().unwrap();
    assert_eq!(u.train, BTreeMap::from([("person".to_string(), 2)]));
    assert_eq!(u.val, BTreeMap::from([("raccoon".to_string(), 1)]));
    assert_eq!(
        u.frames_only, 2,
        "b and c are left with ignore regions only"
    );
    assert_eq!(on.per_class.get("person"), Some(&1));
    assert_eq!((on.ignore_boxes, off.ignore_boxes), (3, 0));
    let report: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("on/export.json")).unwrap())
            .unwrap();
    assert_eq!(
        report["size_floor"],
        serde_json::json!({"px": 10.0, "input": 384})
    );
    assert_eq!(report["under_floor"]["train"]["person"], 2);
    let ignore: IgnoreFile =
        serde_json::from_slice(&std::fs::read(root.join("on").join(IGNORE_FILE)).unwrap()).unwrap();
    assert_eq!(ignore.size_floor, floor_384());
    assert!(ignore.images.values().flatten().all(|b| b.size_floor));
    // A frame of tiny boxes only is no confirmed-empty frame, and its label file is empty.
    let notes: FrameNotes =
        serde_json::from_slice(&std::fs::read(root.join("on").join(FRAMES_FILE)).unwrap()).unwrap();
    assert!(notes.empty_confirmed.is_empty());
    assert_eq!(
        std::fs::read_to_string(root.join("on/labels/train/day.drive.2026-10-21.b.txt")).unwrap(),
        ""
    );
    // X-AnyLabeling gets every box as reviewed, so an import changes nothing.
    let x: xany::XFile = serde_json::from_slice(
        &std::fs::read(root.join("on/xanylabeling/day.drive.2026-10-21.a.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(x.shapes.len(), 2);
    assert!(x.shapes.iter().all(|s| !s.difficult));
    // What a training run reads: the tiny person an ignore region beside the dog.
    let source = crate::training::dataset::read_export(&root.join("on")).unwrap();
    let a = source
        .frames
        .iter()
        .find(|f| f.image.ends_with("day.drive.2026-10-21.a.jpg"))
        .unwrap();
    assert_eq!((a.boxes.len(), a.ignore.len()), (1, 1));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn floor_counts_name_the_boxes_an_export_would_turn_into_ignore_regions() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    let tiny = |label: &str| lb(label, [1.0, 1.0, 2.0, 9.0], BoxState::Accepted);
    let big = |label: &str| lb(label, [30.0, 4.0, 60.0, 40.0], BoxState::Accepted);
    let unsure = LabelBox {
        difficult: true,
        ..tiny("dog")
    };
    put_reviewed(
        &dir,
        "drive",
        "2026-10-21",
        "a",
        vec![big("dog"), tiny("person")],
        false,
    );
    put_reviewed(
        &dir,
        "drive",
        "2026-10-21",
        "b",
        vec![tiny("person"), unsure],
        false,
    );
    put_reviewed(&dir, "yard", "2026-10-22", "c", vec![big("person")], false);
    let c = floor_counts(&dir, &classes(), floor_384().unwrap());
    assert_eq!(c.frames, 3);
    assert_eq!(
        c.boxes,
        BTreeMap::from([("dog".to_string(), 1), ("person".to_string(), 3)]),
        "an unsure box is an ignore region already"
    );
    assert_eq!(c.under, BTreeMap::from([("person".to_string(), 2)]));
    assert_eq!((c.frames_with, c.frames_only), (2, 1));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn hard_negatives_carry_the_reject_reason() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    put_reviewed(
        &dir,
        "drive",
        "2026-10-21",
        "a",
        vec![
            lb("person", [30.0, 4.0, 60.0, 40.0], BoxState::Accepted),
            LabelBox {
                reject_reason: Some(super::super::RejectReason::InsectWeb),
                ..lb("person", [1.0, 1.0, 9.0, 9.0], BoxState::Rejected)
            },
            lb("dog", [70.0, 1.0, 90.0, 20.0], BoxState::Rejected),
            // A second box on the accepted person: no false positive.
            LabelBox {
                reject_reason: Some(super::super::RejectReason::Duplicate),
                ..lb("person", [30.0, 4.0, 60.0, 39.0], BoxState::Rejected)
            },
            // Real, only too small to label: no false positive either.
            LabelBox {
                reject_reason: Some(super::super::RejectReason::TooSmall),
                ..lb("person", [50.0, 30.0, 60.0, 45.0], BoxState::Rejected)
            },
            LabelBox {
                reason: Some(super::super::bulk::DISMISSED_REASON.into()),
                ..lb("person", [100.0, 1.0, 120.0, 20.0], BoxState::Rejected)
            },
        ],
        false,
    );
    let req = ExportRequest {
        formats: vec![Format::Yolo],
        out_dir: root.join("out"),
        split: SplitConfig::default(),
        benchmark_split: BenchSplit::All,
        include_unreviewed: false,
        hidden_classes: Vec::new(),
        size_floor: None,
        heldout: None,
    };
    let r = run(&dir, &classes(), &req).unwrap();
    assert_eq!(
        r.hard_negative_boxes, 2,
        "duplicate, too small and dismissed left out"
    );
    assert_eq!(r.ignore_boxes, 1);
    let ignore: IgnoreFile =
        serde_json::from_slice(&std::fs::read(root.join("out").join(IGNORE_FILE)).unwrap())
            .unwrap();
    let (name, list) = ignore.images.iter().next().unwrap();
    assert!(root.join("out/images/train").join(name).is_file(), "{name}");
    assert_eq!(list[0].label, "person");
    // What a training run reads back from a real export.
    let source = crate::training::dataset::read_export(&root.join("out")).unwrap();
    let frame = &source.frames[0];
    assert_eq!(frame.boxes.len(), 1);
    assert_eq!(frame.ignore.len(), 1);
    assert_eq!(frame.ignore[0].class, "person");
    assert!((frame.ignore[0].cx - 0.859_375).abs() < 1e-6);
    assert!((frame.ignore[0].h - 0.3125).abs() < 1e-6);
    let neg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("out/hard_negatives.json")).unwrap(),
    )
    .unwrap();
    let reasons: Vec<&serde_json::Value> = neg
        .as_array()
        .unwrap()
        .iter()
        .map(|n| &n["reject_reason"])
        .collect();
    assert_eq!(
        reasons,
        [&serde_json::json!("insect_web"), &serde_json::Value::Null]
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn out_folder_new_empty_nonempty_or_dataset() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    std::fs::create_dir_all(dir.join("day")).unwrap();
    let now = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_800_000_000);
    // New and empty folders are used as they are.
    let new = root.join("new");
    assert_eq!(prepare_out(&dir, &new, now).unwrap(), new);
    assert!(
        !new.exists(),
        "nothing is created before the export is whole"
    );
    std::fs::create_dir_all(&new).unwrap();
    assert_eq!(prepare_out(&dir, &new, now).unwrap(), new);
    // A non-empty one gets a new export-<frame stamp> folder inside it.
    std::fs::write(new.join("x.txt"), b"x").unwrap();
    let sub = prepare_out(&dir, &new, now).unwrap();
    assert_eq!(sub.parent(), Some(new.as_path()));
    let name = sub.file_name().unwrap().to_string_lossy().into_owned();
    let stamp = name.strip_prefix("export-").expect("export- prefix");
    let parsed = crate::clock::parse_frame_stamp(stamp).expect("a frame stamp");
    let want: chrono::DateTime<chrono::Utc> = now.into();
    assert_eq!(parsed.timestamp(), want.timestamp());
    std::fs::create_dir_all(&sub).unwrap();
    assert!(
        prepare_out(&dir, &new, now).is_err(),
        "that folder exists now"
    );
    // The dataset, a folder inside it (existing or not) and a `..` path into it are refused.
    for out in [
        dir.clone(),
        dir.join("day"),
        dir.join("exports/a"),
        root.join("new/../dataset"),
    ] {
        let e = prepare_out(&dir, &out, now).unwrap_err().to_string();
        assert!(e.contains("dataset folder under review"), "{e}");
    }
    // The dataset's parent is fine (non-empty, so a subfolder).
    assert!(prepare_out(&dir, &root, now).unwrap().starts_with(&root));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn the_benchmark_set_defaults_to_held_out_frames() {
    assert_eq!(BenchSplit::default(), BenchSplit::Val);
    // The page starts there too, and offers the others with what they mean.
    let page = include_str!("../../../../templates/train/dataset.html");
    assert!(page.contains(r#"<option value="val" selected>held-out frames"#));
    assert!(page.contains("all frames (includes training frames"));
}

#[test]
fn flat_names_round_trip() {
    let r = layout::parse_rel("night/back_yard-2/2026-10-22/20261022T010203004Z_ab-c.jpg").unwrap();
    let n = flat_name(&r);
    assert_eq!(
        n,
        "night.back_yard-2.2026-10-22.20261022T010203004Z_ab-c.jpg"
    );
    assert_eq!(parse_flat_name(&n), Some(r));
    for bad in [
        "a.jpg",
        "x.cam.2026-10-22.s.jpg",
        "ir.cam.2026-10-22.s.t.jpg",
        "ir.cam.2026-10-22.s.png",
    ] {
        assert_eq!(parse_flat_name(bad), None, "{bad}");
    }
}

fn all_formats(out: PathBuf) -> ExportRequest {
    ExportRequest {
        formats: Format::ALL.to_vec(),
        out_dir: out,
        split: SplitConfig::default(),
        benchmark_split: BenchSplit::All,
        include_unreviewed: false,
        hidden_classes: Vec::new(),
        size_floor: None,
        heldout: None,
    }
}

fn fail_write(name: Option<&str>) {
    FAIL_WRITE.with_borrow_mut(|n| *n = name.map(Into::into));
}

fn names_in(p: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(p)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

#[test]
fn a_failed_export_leaves_nothing_that_looks_valid() {
    for name in [IGNORE_FILE, FRAMES_FILE, "export.json", "classes.txt"] {
        let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
        let dir = root.join("dataset");
        put_reviewed(
            &dir,
            "drive",
            "2026-10-21",
            "a",
            vec![lb("person", [1.0, 1.0, 9.0, 9.0], BoxState::Accepted)],
            false,
        );
        // A new folder under exports/ (the page's default).
        let exports = root.join("exports");
        let out = exports.join("new");
        fail_write(Some(name));
        let e = run(&dir, &classes(), &all_formats(out.clone())).unwrap_err();
        fail_write(None);
        assert!(format!("{e:#}").contains(name), "{e:#}");
        assert!(!out.exists(), "{name}: {:?}", names_in(&exports));
        assert_eq!(
            names_in(&exports),
            Vec::<String>::new(),
            "{name}: the partial folder goes"
        );
        // An empty folder a user chose stays empty.
        let chosen = root.join("chosen");
        std::fs::create_dir_all(&chosen).unwrap();
        fail_write(Some(name));
        run(&dir, &classes(), &all_formats(chosen.clone())).unwrap_err();
        fail_write(None);
        assert_eq!(names_in(&chosen), Vec::<String>::new(), "{name}");
        let _ = std::fs::remove_dir_all(&root);
    }
}

// QA-184: a request refused up front (no format, a label not in the class list) is refused
// before the walk and before the held-out list is read or grown.
#[test]
fn a_refused_request_walks_nothing_and_leaves_the_list_alone() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    for (date, stem) in [("2026-10-21", "a"), ("2026-10-22", "b")] {
        put_reviewed(
            &dir,
            "drive",
            date,
            stem,
            vec![lb("person", [1.0, 1.0, 9.0, 9.0], BoxState::Accepted)],
            false,
        );
    }
    let steps = std::sync::atomic::AtomicUsize::new(0);
    let progress = |_: ExportStep| {
        steps.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    };
    let mut req = all_formats(root.join("out"));
    req.heldout = Some(HeldoutPolicy { seen: None });
    req.formats.clear();
    let e = run_filtered_until(
        &dir,
        &classes(),
        &req,
        &ClassFilter::default(),
        &progress,
        &|| false,
    )
    .unwrap_err();
    assert_eq!(
        format!("{e:#}"),
        "no export format given (yolo, coco, xanylabeling, benchmark)"
    );
    req.formats = Format::ALL.to_vec();
    let zebra = ClassFilter {
        labels: vec!["zebra".into()],
        ..ClassFilter::default()
    };
    let e = run_filtered_until(&dir, &classes(), &req, &zebra, &progress, &|| false).unwrap_err();
    assert!(
        format!("{e:#}").contains("'zebra' is not in the class list"),
        "{e:#}"
    );
    assert_eq!(
        steps.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "no walk"
    );
    assert!(!dir.join(heldout::FILE).exists(), "the list is left alone");
    assert!(!root.join("out").exists());
    let _ = std::fs::remove_dir_all(&root);
}

// QA-184: a split goes by (camera, day) group; a frame whose group has none trains.
#[test]
fn splits_go_by_camera_day_and_default_to_train() {
    let at = |rel: &str| ExportFrame {
        rel: layout::parse_rel(rel).unwrap(),
        ..frame(Vec::new(), true)
    };
    let mut frames = vec![
        at("day/a/2026-10-21/20261021T010203004Z_x.jpg"),
        at("ir/a/2026-10-21/20261021T020203004Z_y.jpg"),
        at("day/a/2026-10-22/20261022T010203004Z_z.jpg"),
        at("day/b/2026-10-21/20261021T010203004Z_w.jpg"),
    ];
    assert_eq!(
        groups_of(&frames),
        [
            g("a", "2026-10-21"),
            g("a", "2026-10-22"),
            g("b", "2026-10-21")
        ]
        .into_iter()
        .collect::<BTreeSet<_>>(),
        "scenes of one camera day are one group"
    );
    let splits: BTreeMap<Group, Split> = [
        (g("a", "2026-10-21"), Split::Val),
        (g("a", "2026-10-22"), Split::Train),
    ]
    .into_iter()
    .collect();
    set_splits(&mut frames, &splits);
    let got: Vec<Split> = frames.iter().map(|f| f.split).collect();
    assert_eq!(got, [Split::Val, Split::Val, Split::Train, Split::Train]);
}

/// Audit 2026-11 phase 1: an export stopped by the service, or cut by a panic, leaves no
/// `.building-*` folder (and a stop during the walk leaves the held-out list alone).
#[test]
fn a_stopped_or_panicking_export_leaves_no_staging_behind() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    for stem in ["a", "b", "c"] {
        put_reviewed(
            &dir,
            "drive",
            "2026-10-21",
            stem,
            vec![lb("person", [1.0, 1.0, 9.0, 9.0], BoxState::Accepted)],
            false,
        );
    }
    let exports = root.join("exports");
    let chosen = root.join("chosen");
    std::fs::create_dir_all(&chosen).unwrap();
    let none = || false;
    for out in [exports.join("new"), chosen.clone()] {
        // Stop after the second file written.
        let files = std::sync::atomic::AtomicUsize::new(0);
        let progress = |s: ExportStep| {
            if let ExportStep::Writing { done, .. } = s {
                files.store(done, std::sync::atomic::Ordering::SeqCst);
            }
        };
        let stop = || files.load(std::sync::atomic::Ordering::SeqCst) >= 2;
        let req = all_formats(out.clone());
        let filter = ClassFilter::default();
        let e = run_filtered_until(&dir, &classes(), &req, &filter, &progress, &stop).unwrap_err();
        assert!(is_stopped(&e), "{e:#}");
        let left = |p: &Path| if p.exists() { names_in(p) } else { Vec::new() };
        assert_eq!(left(&exports), Vec::<String>::new(), "{}", out.display());
        assert_eq!(left(&chosen), Vec::<String>::new(), "{}", out.display());
        // A panic in the middle (here: writing ignore.json) unwinds past the error path.
        PANIC_WRITE.with_borrow_mut(|n| *n = Some(IGNORE_FILE.into()));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_filtered_until(&dir, &classes(), &req, &filter, &|_| {}, &none)
        }));
        PANIC_WRITE.with_borrow_mut(|n| *n = None);
        assert!(panicked.is_err());
        assert_eq!(left(&exports), Vec::<String>::new(), "{}", out.display());
        assert_eq!(left(&chosen), Vec::<String>::new(), "{}", out.display());
    }
    // A stop during the walk: no export, and the held-out list is never written.
    let mut req = all_formats(exports.join("walk"));
    req.heldout = Some(HeldoutPolicy { seen: None });
    let e = run_filtered_until(
        &dir,
        &classes(),
        &req,
        &ClassFilter::default(),
        &|_| {},
        &|| true,
    )
    .unwrap_err();
    assert!(is_stopped(&e), "{e:#}");
    assert!(!exports.join("walk").exists());
    assert!(!dir.join(heldout::FILE).exists(), "the list is left alone");
    // Not stopped: the same export goes through.
    run_filtered_until(
        &dir,
        &classes(),
        &req,
        &ClassFilter::default(),
        &|_| {},
        &none,
    )
    .unwrap();
    assert!(exports.join("walk/export.json").is_file());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_reviewed_frame_that_lost_a_file_is_counted_and_warned_about() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    let reviewed = |stem: &str| {
        put_reviewed(
            &dir,
            "drive",
            "2026-10-21",
            stem,
            vec![lb("person", [1.0, 1.0, 9.0, 9.0], BoxState::Accepted)],
            false,
        );
    };
    reviewed("keep");
    reviewed("nosidecar");
    reviewed("noimage");
    let day = dir.join("day/drive/2026-10-21");
    std::fs::remove_file(day.join("nosidecar.json")).unwrap();
    std::fs::remove_file(day.join("noimage.jpg")).unwrap();
    let r = run(&dir, &classes(), &all_formats(root.join("out"))).unwrap();
    assert_eq!(r.frames, 1);
    let text = r.warnings.join("\n");
    assert!(text.contains("nosidecar"), "{text}");
    assert!(text.contains("noimage"), "{text}");
    assert_eq!((r.lost_frames, r.unreadable_folders), (2, 0));
    // Only reviewed frames count: an unreviewed one is simply not exported.
    let empty = root.join("nothing");
    let day = dir.join("day/drive/2026-10-21");
    std::fs::remove_file(day.join("keep.jpg")).unwrap();
    let e = run(&dir, &classes(), &all_formats(empty.clone())).unwrap_err();
    assert!(format!("{e:#}").contains("keep"), "{e:#}");
    assert!(!empty.exists());
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn an_unreadable_day_folder_is_warned_about() {
    use std::os::unix::fs::PermissionsExt;
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    for date in ["2026-10-21", "2026-10-22"] {
        put_reviewed(
            &dir,
            "drive",
            date,
            "a",
            vec![lb("person", [1.0, 1.0, 9.0, 9.0], BoxState::Accepted)],
            false,
        );
    }
    let day = dir.join("day/drive/2026-10-22");
    let mode = |m: u32| std::fs::Permissions::from_mode(m);
    std::fs::set_permissions(&day, mode(0o000)).unwrap();
    if std::fs::read_dir(&day).is_ok() {
        // Root reads everything: nothing to show here.
        std::fs::set_permissions(&day, mode(0o755)).unwrap();
        let _ = std::fs::remove_dir_all(&root);
        return;
    }
    let r = run(&dir, &classes(), &all_formats(root.join("out")));
    std::fs::set_permissions(&day, mode(0o755)).unwrap();
    let r = r.unwrap();
    assert_eq!(r.frames, 1);
    let text = r.warnings.join("\n");
    assert!(text.contains("2026-10-22"), "{text}");
    assert_eq!((r.lost_frames, r.unreadable_folders), (0, 1));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn an_export_into_an_empty_folder_keeps_the_folder_and_publishes_everything() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    put_reviewed(
        &dir,
        "drive",
        "2026-10-21",
        "a",
        vec![lb("person", [1.0, 1.0, 9.0, 9.0], BoxState::Accepted)],
        false,
    );
    let (fresh, chosen) = (root.join("exports/fresh"), root.join("chosen"));
    std::fs::create_dir_all(&chosen).unwrap();
    // A marker the folder keeps through the export: the same folder, not a replacement.
    #[cfg(unix)]
    let inode = {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(&chosen).unwrap().ino()
    };
    let a = run(&dir, &classes(), &all_formats(fresh.clone())).unwrap();
    let b = run(&dir, &classes(), &all_formats(chosen.clone())).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(std::fs::metadata(&chosen).unwrap().ino(), inode);
    }
    assert_eq!(names_in(&fresh), names_in(&chosen));
    assert!(names_in(&fresh).iter().all(|n| !n.starts_with('.')));
    assert_eq!(
        names_in(&root.join("exports")),
        ["fresh"],
        "no scratch left"
    );
    for (r, out) in [(&a, &fresh), (&b, &chosen)] {
        for must in [
            "classes.txt",
            "data.yaml",
            "export.json",
            IGNORE_FILE,
            "benchmark/manifest.json",
        ] {
            assert!(out.join(must).is_file(), "{must}");
        }
        // Paths in the export name where it ended up, never the scratch folder.
        assert_eq!(&r.out_dir, out);
        assert_eq!(r.paths["yolo"], out.join("data.yaml"));
        assert!(
            r.benchmark_dataset
                .as_deref()
                .unwrap()
                .contains(&*out.to_string_lossy())
        );
        let yaml = std::fs::read_to_string(out.join("data.yaml")).unwrap();
        assert!(!yaml.contains("building"), "{yaml}");
        let report = std::fs::read_to_string(out.join("export.json")).unwrap();
        assert!(!report.contains("building"), "{report}");
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_scratch_folder_left_by_a_crash_does_not_look_like_an_export() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let s = Staging::new(&root.join("exports/new")).unwrap();
    write_file(&s.build.join("classes.txt"), b"person\n").unwrap();
    // What `training::discover_exports` looks for, one level under exports/.
    for entry in names_in(&root.join("exports")) {
        let p = root.join("exports").join(entry);
        assert!(!p.join("classes.txt").exists() && !p.join("data.yaml").exists());
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_failed_final_move_keeps_the_finished_export_and_says_where() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let target = root.join("exports/new");
    let s = Staging::new(&target).unwrap();
    write_file(&s.build.join("export.json"), b"{}").unwrap();
    // Something else took the name meanwhile.
    write_file(&target.join("x.txt"), b"x").unwrap();
    let e = format!("{:#}", s.publish().unwrap_err());
    assert!(e.contains("complete in"), "{e}");
    assert!(e.contains(&*s.build.to_string_lossy()), "{e}");
    assert!(e.contains(&*target.to_string_lossy()), "{e}");
    assert!(s.build.join("export.json").is_file(), "kept");
    assert!(target.join("x.txt").is_file(), "what was there stays");
    let _ = std::fs::remove_dir_all(&root);
}

/// A scanner holding a new file open (no delete sharing) refuses the folder's rename with
/// "Access is denied" for a moment; the publish waits it out instead of failing the job.
#[cfg(windows)]
#[test]
fn a_folder_held_open_for_a_moment_is_still_published() {
    use std::os::windows::fs::OpenOptionsExt;
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let target = root.join("exports/new");
    let s = Staging::new(&target).unwrap();
    write_file(&s.build.join("export.json"), b"{}").unwrap();
    let held = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(0)
        .open(s.build.join("export.json"))
        .unwrap();
    let refused = std::fs::rename(&s.build, &target).unwrap_err();
    assert!(crate::fsx::is_sharing_violation(&refused), "{refused:?}");
    let release = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(600));
        drop(held);
    });
    s.publish().unwrap();
    release.join().unwrap();
    assert!(target.join("export.json").is_file());
    assert!(!s.scratch.exists(), "the scratch folder is gone");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn files_of_an_export_move_up_with_what_marks_it_valid_last() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let s = Staging::new(&root).unwrap();
    for f in ["export.json", "classes.txt", "ignore.json", "data.yaml"] {
        write_file(&s.build.join(f), b"x").unwrap();
    }
    // The move stops at a file that cannot arrive: a folder holds its name.
    std::fs::create_dir_all(root.join("data.yaml/full")).unwrap();
    s.publish().unwrap_err();
    assert!(root.join("ignore.json").is_file(), "first");
    assert!(!root.join("export.json").exists(), "last");
    let _ = std::fs::remove_dir_all(&root);
}

/// Audit 2026-11 phase 2 (RA-055, RA-060): the scratch folder is held busy (marker beside it)
/// and recorded while the export runs; a publish, a discard and a panic each leave neither
/// marker nor record; a failed publish keeps the complete export with no marker (ended, never
/// swept); a scratch folder that cannot be removed keeps its marker, unlocked, for the sweep.
#[test]
fn the_scratch_folder_is_held_while_building_and_released_when_dealt_with() {
    use crate::storage::busy::{self, State};
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let pending = root
        .join("training")
        .join(crate::storage::sweep::EXPORTS_PENDING_DIR);
    let records = || names_in_or_none(&pending);
    // A new target: published.
    let s = Staging::recorded(&root.join("exports/new"), Some(&pending)).unwrap();
    assert!(busy::marker_of(&s.scratch).is_file());
    assert!(
        matches!(busy::probe(&s.scratch), State::Live),
        "held while building"
    );
    assert_eq!(records().len(), 1);
    let rec = pending.join(&records()[0]);
    assert_eq!(
        std::fs::read_to_string(&rec).unwrap(),
        std::path::absolute(&s.scratch)
            .unwrap()
            .display()
            .to_string()
    );
    write_file(&s.build.join("classes.txt"), b"person\n").unwrap();
    s.publish().unwrap();
    assert!(!busy::marker_of(&s.scratch).exists() && !s.scratch.exists());
    assert_eq!(records(), Vec::<String>::new());
    assert_eq!(names_in(&root.join("exports")), ["new"]);
    // An existing folder: discarded.
    let chosen = root.join("chosen");
    std::fs::create_dir_all(&chosen).unwrap();
    let s = Staging::recorded(&chosen, Some(&pending)).unwrap();
    assert!(busy::marker_of(&s.scratch).starts_with(&chosen));
    s.discard();
    assert_eq!(names_in(&chosen), Vec::<String>::new());
    assert_eq!(records(), Vec::<String>::new());
    // A panic while building: dropped unsettled while unwinding.
    let target = root.join("exports/panicked");
    let r = std::panic::catch_unwind(|| {
        let s = Staging::recorded(&target, Some(&pending)).unwrap();
        write_file(&s.build.join("a.txt"), b"x").unwrap();
        panic!("a bug while building");
    });
    assert!(r.is_err());
    assert_eq!(names_in(&root.join("exports")), ["new"]);
    assert_eq!(records(), Vec::<String>::new());
    // A failed publish keeps the export, which then reads as ended (never swept).
    let target = root.join("exports/taken");
    let s = Staging::recorded(&target, Some(&pending)).unwrap();
    write_file(&s.build.join("classes.txt"), b"person\n").unwrap();
    write_file(&target.join("x.txt"), b"x").unwrap();
    s.publish().unwrap_err();
    assert!(s.build.join("classes.txt").is_file());
    assert!(!busy::marker_of(&s.scratch).exists());
    assert!(matches!(busy::probe(&s.scratch), State::Ended));
    assert_eq!(records(), Vec::<String>::new());
    drop(s);
    assert!(target.parent().unwrap().is_dir());
    // A scratch folder that cannot be removed: its marker stays, unlocked (a crash to the sweep).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let s = Staging::recorded(&root.join("exports/stuck"), Some(&pending)).unwrap();
        let sub = s.build.join("images");
        write_file(&sub.join("a.jpg"), b"x").unwrap();
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o555)).unwrap();
        if std::fs::write(sub.join("probe"), b"x").is_err() {
            s.discard();
            assert!(s.scratch.is_dir());
            let State::Crashed(claim) = busy::probe(&s.scratch) else {
                panic!("a scratch folder its export could not remove reads as crashed")
            };
            drop(claim);
            assert_eq!(records().len(), 1, "the record stays for the sweep");
        } else {
            eprintln!("skipped: permissions are not enforced for this user");
            s.discard();
        }
        let _ = std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o755));
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// The names in `dir`, none when it does not exist.
fn names_in_or_none(dir: &Path) -> Vec<String> {
    if dir.exists() {
        names_in(dir)
    } else {
        Vec::new()
    }
}

/// An export cut off by a crash: what the next storage sweep finds of it and removes,
/// beside a new target under exports/ and inside a folder of the user's choice.
#[test]
fn a_crashed_exports_scratch_is_what_the_storage_sweep_removes() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let mut c = crate::config::Config {
        download_dir: Some(root.clone()),
        cache_dir: String::new(),
        ..Default::default()
    };
    c.models.clear();
    let settings = crate::storage::sweep::Settings::for_config(&c);
    let training = settings.training_dir();
    let pending = training.join(crate::storage::sweep::EXPORTS_PENDING_DIR);
    let chosen = root.join("chosen");
    std::fs::create_dir_all(&chosen).unwrap();
    let mut scratch = Vec::new();
    for target in [training.join("exports/20261123-1200"), chosen.clone()] {
        let s = Staging::recorded(&target, Some(&pending)).unwrap();
        write_file(&s.build.join("images/a.jpg"), b"x").unwrap();
        // A crash: the process is gone, so its lock is, while marker and folder stay.
        let busy = s.busy.borrow_mut().take().unwrap();
        busy.abandon();
        s.settled.set(true);
        scratch.push(s.scratch.clone());
    }
    let mut out = Vec::new();
    crate::storage::sweep::sweep_export_scratch(&settings, std::time::SystemTime::now(), &mut out);
    assert_eq!(out.len(), 2, "{out:?}");
    for p in &scratch {
        assert!(!p.exists(), "{}", p.display());
        assert!(!crate::storage::busy::marker_of(p).exists());
    }
    assert_eq!(names_in(&chosen), Vec::<String>::new());
    assert_eq!(names_in_or_none(&pending), Vec::<String>::new());
    let _ = std::fs::remove_dir_all(&root);
}

/// Every file under `dir`, relative, `/`-separated, sorted.
fn tree(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                let rel = p.strip_prefix(dir).unwrap().to_string_lossy();
                out.push(rel.replace('\\', "/"));
            }
        }
    }
    out.sort();
    out
}

/// Characterises what an export writes in every format and in each alone (QA-177, before
/// `build_export` was split into one writer per format): the file list, the last `Writing`
/// count against the files counted up front, the paths and the warnings.
#[test]
fn every_format_writes_the_files_it_counts() {
    let root = crate::test_dirs::TempDir::new("export-formats");
    let dir = root.join("dataset");
    let mut negative = lb("dog", [30.0, 20.0, 40.0, 30.0], BoxState::Rejected);
    negative.reject_reason = Some(super::super::RejectReason::FalsePositive);
    let mut unsure = lb("person", [40.0, 30.0, 50.0, 40.0], BoxState::Accepted);
    unsure.difficult = true;
    put_reviewed(
        &dir,
        "drive",
        "2026-10-21",
        "a",
        vec![
            lb("person", [1.0, 1.0, 9.0, 9.0], BoxState::Accepted),
            negative,
            unsure,
        ],
        false,
    );
    put_reviewed(&dir, "drive", "2026-10-22", "b", vec![], true);
    put_reviewed(
        &dir,
        "yard",
        "2026-10-21",
        "c",
        vec![lb("dog", [5.0, 5.0, 25.0, 20.0], BoxState::Accepted)],
        false,
    );
    // A queue frame with no label file: the X-AnyLabeling folder's unreviewed frame.
    let day = dir.join("day").join("yard").join("2026-10-23");
    std::fs::create_dir_all(&day).unwrap();
    image::RgbImage::from_pixel(64, 48, image::Rgb([90, 90, 90]))
        .save(day.join("d.jpg"))
        .unwrap();
    let mut rec = super::super::super::record::empty_record();
    rec.id = "d".into();
    rec.camera = "yard".into();
    rec.width = 64;
    rec.height = 48;
    std::fs::write(day.join("d.json"), serde_json::to_vec(&rec).unwrap()).unwrap();
    layout::append_review(&dir, &["day/yard/2026-10-23/d.jpg".to_string()]).unwrap();
    let split = SplitConfig {
        holdout_cameras: vec!["yard".into()],
        ..SplitConfig::default()
    };
    let cases: Vec<(&str, Vec<Format>, BenchSplit, SplitConfig)> = vec![
        ("all", Format::ALL.to_vec(), BenchSplit::All, split.clone()),
        ("yolo", vec![Format::Yolo], BenchSplit::Val, split.clone()),
        ("coco", vec![Format::Coco], BenchSplit::Val, split.clone()),
        (
            "xany",
            vec![Format::XAnyLabeling],
            BenchSplit::Val,
            split.clone(),
        ),
        (
            "bench",
            vec![Format::Benchmark],
            BenchSplit::Val,
            split.clone(),
        ),
        (
            "yolo-coco",
            vec![Format::Yolo, Format::Coco],
            BenchSplit::Val,
            split.clone(),
        ),
        (
            "no-val",
            vec![Format::Yolo, Format::Benchmark],
            BenchSplit::Val,
            SplitConfig {
                holdout_fraction: 0.0,
                ..SplitConfig::default()
            },
        ),
    ];
    let mut seen = Vec::new();
    for (name, formats, benchmark_split, split) in cases {
        let out = root.join("out").join(name);
        let req = ExportRequest {
            formats,
            out_dir: out.clone(),
            split,
            benchmark_split,
            include_unreviewed: true,
            hidden_classes: Vec::new(),
            size_floor: None,
            heldout: None,
        };
        let last = std::sync::Mutex::new(None);
        let progress = |s: ExportStep| {
            if let ExportStep::Writing { done, of } = s {
                *last.lock().unwrap() = Some((done, of));
            }
        };
        let r = run_filtered_until(
            &dir,
            &classes(),
            &req,
            &ClassFilter::default(),
            &progress,
            &|| false,
        )
        .unwrap();
        let at = out.display().to_string();
        let (done, of) = last.lock().unwrap().unwrap();
        assert_eq!(done, of, "{name}: every counted file written");
        seen.push(format!(
            "{name}: {done}/{of} files={:?} paths={:?} warnings={:?}",
            tree(&out),
            r.paths.keys().collect::<Vec<_>>(),
            r.warnings
                .iter()
                .map(|w| w.replace(&at, "<out>"))
                .collect::<Vec<_>>(),
        ));
    }
    // As the export wrote before its split into one writer per format, and the X-AnyLabeling
    // record since.
    let want = [
        "all: 17/17 files=[\"annotations/instances_train.json\", \"annotations/instances_val.json\", \"benchmark/images/day.drive.2026-10-21.a.jpg\", \"benchmark/images/day.drive.2026-10-22.b.jpg\", \"benchmark/images/day.yard.2026-10-21.c.jpg\", \"benchmark/manifest.json\", \"classes.txt\", \"data.yaml\", \"export.json\", \"frames.json\", \"hard_negatives.json\", \"ignore.json\", \"images/train/day.drive.2026-10-21.a.jpg\", \"images/train/day.drive.2026-10-22.b.jpg\", \"images/val/day.yard.2026-10-21.c.jpg\", \"labels/train/day.drive.2026-10-21.a.txt\", \"labels/train/day.drive.2026-10-22.b.txt\", \"labels/val/day.yard.2026-10-21.c.txt\", \"xanylabeling/classes.txt\", \"xanylabeling/day.drive.2026-10-21.a.jpg\", \"xanylabeling/day.drive.2026-10-21.a.json\", \"xanylabeling/day.drive.2026-10-22.b.jpg\", \"xanylabeling/day.drive.2026-10-22.b.json\", \"xanylabeling/day.yard.2026-10-21.c.jpg\", \"xanylabeling/day.yard.2026-10-21.c.json\", \"xanylabeling/day.yard.2026-10-23.d.jpg\", \"xanylabeling/day.yard.2026-10-23.d.json\", \"xanylabeling/export-record.json\"] paths=[\"benchmark\", \"coco\", \"xanylabeling\", \"yolo\"] warnings=[]",
        "yolo: 6/6 files=[\"classes.txt\", \"data.yaml\", \"export.json\", \"frames.json\", \"hard_negatives.json\", \"ignore.json\", \"images/train/day.drive.2026-10-21.a.jpg\", \"images/train/day.drive.2026-10-22.b.jpg\", \"images/val/day.yard.2026-10-21.c.jpg\", \"labels/train/day.drive.2026-10-21.a.txt\", \"labels/train/day.drive.2026-10-22.b.txt\", \"labels/val/day.yard.2026-10-21.c.txt\"] paths=[\"yolo\"] warnings=[]",
        "coco: 3/3 files=[\"annotations/instances_train.json\", \"annotations/instances_val.json\", \"export.json\", \"frames.json\", \"hard_negatives.json\", \"ignore.json\", \"images/train/day.drive.2026-10-21.a.jpg\", \"images/train/day.drive.2026-10-22.b.jpg\", \"images/val/day.yard.2026-10-21.c.jpg\"] paths=[\"coco\"] warnings=[]",
        "xany: 8/8 files=[\"export.json\", \"frames.json\", \"hard_negatives.json\", \"ignore.json\", \"xanylabeling/classes.txt\", \"xanylabeling/day.drive.2026-10-21.a.jpg\", \"xanylabeling/day.drive.2026-10-21.a.json\", \"xanylabeling/day.drive.2026-10-22.b.jpg\", \"xanylabeling/day.drive.2026-10-22.b.json\", \"xanylabeling/day.yard.2026-10-21.c.jpg\", \"xanylabeling/day.yard.2026-10-21.c.json\", \"xanylabeling/day.yard.2026-10-23.d.jpg\", \"xanylabeling/day.yard.2026-10-23.d.json\", \"xanylabeling/export-record.json\"] paths=[\"xanylabeling\"] warnings=[]",
        "bench: 1/1 files=[\"benchmark/images/day.yard.2026-10-21.c.jpg\", \"benchmark/manifest.json\", \"export.json\", \"frames.json\", \"hard_negatives.json\", \"ignore.json\"] paths=[\"benchmark\"] warnings=[]",
        "yolo-coco: 6/6 files=[\"annotations/instances_train.json\", \"annotations/instances_val.json\", \"classes.txt\", \"data.yaml\", \"export.json\", \"frames.json\", \"hard_negatives.json\", \"ignore.json\", \"images/train/day.drive.2026-10-21.a.jpg\", \"images/train/day.drive.2026-10-22.b.jpg\", \"images/val/day.yard.2026-10-21.c.jpg\", \"labels/train/day.drive.2026-10-21.a.txt\", \"labels/train/day.drive.2026-10-22.b.txt\", \"labels/val/day.yard.2026-10-21.c.txt\"] paths=[\"coco\", \"yolo\"] warnings=[]",
        "no-val: 6/6 files=[\"classes.txt\", \"data.yaml\", \"export.json\", \"frames.json\", \"hard_negatives.json\", \"ignore.json\", \"images/train/day.drive.2026-10-21.a.jpg\", \"images/train/day.drive.2026-10-22.b.jpg\", \"images/train/day.yard.2026-10-21.c.jpg\", \"labels/train/day.drive.2026-10-21.a.txt\", \"labels/train/day.drive.2026-10-22.b.txt\", \"labels/train/day.yard.2026-10-21.c.txt\"] paths=[\"yolo\"] warnings=[\"no frame was held out for validation; data.yaml validates on the training images (name holdout cameras or days, or review more cameras/days)\", \"the benchmark set was not written: no frame is in the chosen split (a share of 0 holds nothing out); hold out some cameras or days, or choose another set\"]",
    ];
    assert_eq!(seen, want);
}
