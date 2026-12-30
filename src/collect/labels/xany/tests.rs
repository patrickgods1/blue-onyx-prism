//! Tests of the X-AnyLabeling interop ([`super`]): the shapes written and read, and what an import
//! does to a frame's label file.

use super::super::{Origin, prefill};
use super::*;

fn model_box(label: &str, b: [f32; 4], state: BoxState) -> LabelBox {
    LabelBox {
        label: label.into(),
        bbox: b,
        source: Source::Model,
        score: Some(0.8),
        state,
        origin: Some(Origin::Prediction),
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: Default::default(),
    }
}

/// The label decides first, then that the box is not rejected, then the IoU.
#[test]
fn a_shape_matches_its_label_before_a_live_box_before_the_closest() {
    let at = [10.0, 10.0, 110.0, 110.0];
    let near = [11.0, 10.0, 111.0, 110.0];
    let boxes = [
        model_box("raccoon", at, BoxState::Accepted),
        model_box("person", at, BoxState::Rejected),
    ];
    let shape = |label: &str| (label.to_string(), at, None, false);
    assert_eq!(matches(&boxes, &[shape("person")]), [Some(1)]);
    assert_eq!(matches(&boxes, &[shape("dog")]), [Some(0)]);
    let boxes = [
        model_box("person", near, BoxState::Accepted),
        model_box("person", at, BoxState::Rejected),
    ];
    let twice = [shape("person"), shape("person"), shape("person")];
    assert_eq!(matches(&boxes, &twice), [Some(0), Some(1), None]);
}

#[test]
fn export_writes_four_corner_rectangles() {
    let b = model_box("person", [10.0, 20.0, 30.5, 40.25], BoxState::Accepted);
    let x = to_xany("ir.cam.2026-10-22.s.jpg", 640, 480, [&b], true);
    let v = serde_json::to_value(&x).unwrap();
    assert_eq!(v["imagePath"], "ir.cam.2026-10-22.s.jpg");
    assert_eq!(v["imageWidth"], 640);
    assert_eq!(v["imageHeight"], 480);
    assert_eq!(v["imageData"], serde_json::Value::Null);
    assert_eq!(v["checked"], true);
    let s = &v["shapes"][0];
    assert_eq!(s["shape_type"], "rectangle");
    assert_eq!(
        s["points"],
        serde_json::json!([[10.0, 20.0], [30.5, 20.0], [30.5, 40.25], [10.0, 40.25]])
    );
    assert_eq!(s["score"], 0.8);
    assert_eq!(s["kie_linking"], serde_json::json!([]));
}

#[test]
fn reads_two_point_rectangles_polygons_and_skips_others() {
    let x: XFile = serde_json::from_str(
        r#"{"version": "2.4.0", "flags": {}, "imagePath": "a.jpg", "imageData": null,
                "imageHeight": 480, "imageWidth": 640, "extra": 1,
                "shapes": [
                  {"label": "dog", "points": [[50, 60], [10, 20]], "shape_type": "rectangle"},
                  {"label": "cat", "points": [[1, 1], [9, 2], [5, 8]], "shape_type": "polygon", "score": 0.4, "difficult": true},
                  {"label": "p", "points": [[1, 1]], "shape_type": "point"},
                  {"label": "bad", "points": [[1, 1]], "shape_type": "rectangle"}
                ]}"#,
    )
    .unwrap();
    let (r, w) = rects(&x);
    assert_eq!(r[0], ("dog".into(), [10.0, 20.0, 50.0, 60.0], None, false));
    assert_eq!(r[1], ("cat".into(), [1.0, 1.0, 9.0, 8.0], Some(0.4), true));
    assert_eq!(r.len(), 2);
    assert_eq!(w.len(), 2, "{w:?}");
    assert_eq!(x.checked, CheckedMark::Flag(false));
}

/// QA-053: an import keeps the last auto-label run's marker, through the save's checks too,
/// so a skip-done run does not label the corrected frame again.
#[test]
fn apply_import_keeps_the_auto_run_marker() {
    let base = LabelFile {
        boxes: vec![model_box(
            "person",
            [10.0, 10.0, 50.0, 90.0],
            BoxState::Pending,
        )],
        auto_run: Some(super::super::AutoRun {
            at: "2026-10-22T00:00:00Z".into(),
            labeler: "mm-gdino-tiny + rfdetr-large".into(),
            classes: vec!["person".into()],
        }),
        ..LabelFile::default()
    };
    let rects = [("person".to_string(), [11.0, 10.0, 50.0, 90.0], None, false)];
    let merged = apply_import(base.clone(), &rects);
    assert_eq!(merged.auto_run, base.auto_run);
    let classes = vec!["person".to_string()];
    let saved = normalize(merged, &classes, 640, 480, "2026-10-23T00:00:00Z").unwrap();
    assert_eq!(saved.auto_run, base.auto_run);
}

#[test]
fn import_replaces_training_boxes_and_keeps_evidence() {
    let base = LabelFile {
        boxes: vec![
            model_box("person", [10.0, 10.0, 50.0, 90.0], BoxState::Pending),
            model_box("dog", [100.0, 100.0, 150.0, 140.0], BoxState::Accepted),
            LabelBox {
                source: Source::Human,
                ..model_box("cat", [300.0, 300.0, 340.0, 340.0], BoxState::Added)
            },
        ],
        ..LabelFile::default()
    };
    let rects = vec![
        // The person, moved a little and relabeled.
        ("raccoon".to_string(), [10.0, 10.0, 50.0, 88.0], None, false),
        // New.
        ("deer".to_string(), [400.0, 10.0, 500.0, 100.0], None, false),
    ];
    let f = apply_import(base.clone(), &rects);
    assert_eq!(f.status, Status::Reviewed);
    assert!(!f.empty_confirmed);
    let got: Vec<(&str, BoxState, Source)> = f
        .boxes
        .iter()
        .map(|b| (b.label.as_str(), b.state, b.source))
        .collect();
    assert_eq!(
        got,
        [
            ("raccoon", BoxState::Accepted, Source::Model),
            ("dog", BoxState::Rejected, Source::Model),
            ("deer", BoxState::Added, Source::Human),
        ]
    );
    assert_eq!(f.boxes[0].model_label.as_deref(), Some("person"));
    assert_eq!(f.boxes[0].bbox, [10.0, 10.0, 50.0, 88.0]);
    let mut checked = base.clone();
    checked.overlaps_checked = true;
    assert!(
        apply_import(checked, &rects).overlaps_checked,
        "the reviewer's look survives the rebuild"
    );
    let mut picked = base.clone();
    picked.review_pick = Some(super::super::ReviewPick::Random);
    assert_eq!(
        apply_import(picked, &rects).review_pick,
        Some(super::super::ReviewPick::Random),
        "how the frame was chosen survives the rebuild"
    );
    let empty = apply_import(base, &[]);
    assert!(empty.empty_confirmed);
    assert_eq!(empty.training().count(), 0);
    assert_eq!(empty.rejected().count(), 2);
}

#[test]
fn round_trip_through_the_files() {
    let mut rec = super::super::super::record::empty_record();
    rec.width = 640;
    rec.height = 480;
    rec.predictions = vec![super::super::super::record::Det {
        label: "person".into(),
        score: 0.81,
        bbox: [10.0, 10.0, 50.0, 90.0],
    }];
    let classes = super::super::super::config::default_classes();
    let mut reviewed = prefill(&rec, &classes, &[]);
    reviewed.status = Status::Reviewed;
    reviewed.boxes.push(LabelBox {
        label: "dog".into(),
        bbox: [100.5, 100.25, 150.0, 140.0],
        source: Source::Human,
        score: None,
        state: BoxState::Added,
        origin: None,
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: Default::default(),
    });
    let reviewed = normalize(reviewed, &classes, 640, 480, "t").unwrap();
    let x = to_xany("n.jpg", 640, 480, reviewed.training(), true);
    let text = serde_json::to_string_pretty(&x).unwrap();
    let back: XFile = serde_json::from_str(&text).unwrap();
    assert_eq!(back, x);
    let (r, w) = rects(&back);
    assert!(w.is_empty());
    let again = normalize(apply_import(reviewed.clone(), &r), &classes, 640, 480, "t").unwrap();
    assert_eq!(again, reviewed, "an unchanged round trip changes nothing");
}

#[test]
fn unsure_round_trips_through_the_files() {
    let unsure = LabelBox {
        difficult: true,
        ..model_box("person", [10.0, 10.0, 50.0, 90.0], BoxState::Accepted)
    };
    let sure = model_box("dog", [100.0, 100.0, 150.0, 140.0], BoxState::Accepted);
    let x = to_xany("n.jpg", 640, 480, [&unsure, &sure], true);
    let v = serde_json::to_value(&x).unwrap();
    assert_eq!(v["shapes"][0]["difficult"], true);
    assert_eq!(v["shapes"][1]["difficult"], false);
    let (r, _) = rects(&x);
    // Marked unsure in X-AnyLabeling: the matched box and a new one take the flag.
    let mut flipped = r.clone();
    flipped[0].3 = false;
    flipped[1].3 = true;
    flipped.push(("cat".into(), [300.0, 300.0, 340.0, 340.0], None, true));
    let base = LabelFile {
        boxes: vec![unsure, sure],
        ..LabelFile::default()
    };
    let f = apply_import(base, &flipped);
    let got: Vec<(&str, bool)> = f
        .boxes
        .iter()
        .map(|b| (b.label.as_str(), b.difficult))
        .collect();
    assert_eq!(got, [("person", false), ("dog", true), ("cat", true)]);
}

#[test]
fn import_keeps_a_dismissed_box_out_of_the_negatives_until_a_rectangle_claims_it() {
    let d = LabelBox {
        reason: Some(super::super::bulk::DISMISSED_REASON.into()),
        ..model_box("dog", [100.0, 100.0, 150.0, 140.0], BoxState::Rejected)
    };
    let base = LabelFile {
        boxes: vec![d],
        ..LabelFile::default()
    };
    // No rectangle on it: still dismissed, no negative.
    let f = apply_import(base.clone(), &[]);
    assert!(f.boxes[0].is_dismissed());
    assert_eq!(f.hard_negatives().count(), 0);
    // A rectangle on it: a label, the reason gone once normalized.
    let rects = vec![("dog".to_string(), [100.0, 100.0, 150.0, 140.0], None, false)];
    let f = normalize(
        apply_import(base, &rects),
        &crate::collect::config::default_classes(),
        640,
        480,
        "t",
    )
    .unwrap();
    assert_eq!(
        (f.boxes[0].state, f.boxes[0].reason.as_deref()),
        (BoxState::Accepted, None)
    );
}
