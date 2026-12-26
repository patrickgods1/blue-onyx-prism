//! Tests of writing a fold's suggestions ([`super`]): the counts, and what the closer look
//! replaces.

use super::*;
use crate::collect::labels::bulk::Wanted;
use crate::collect::labels::bulk::test_support::put_frame_at;
use crate::collect::labels::export::{self, ClassFilter, SplitConfig};
use crate::collect::labels::statics;
use crate::collect::labels::{BoxState, LabelBox, Source, Status};
use crate::training::autolabel::triage::Det;
use std::collections::BTreeMap;

#[test]
fn found_counts_what_apply_kept_not_the_copies_it_dropped() {
    let dir = std::env::temp_dir().join(format!("bo_refine_write_{}", uuid::Uuid::new_v4()));
    // A parked car at one place of camera `yard` on 12 other frames of 3 other days.
    let car_at = [100.0f32, 100.0, 300.0, 250.0];
    let nb = statics::normalised(&car_at, 640, 480).unwrap();
    let table = statics::Table::build((0..12).map(|i| statics::Obs {
        camera: "yard".into(),
        frame: format!("other/{i}"),
        day: format!("2026-10-0{}", i % 3 + 1),
        scene: "day".into(),
        label: "car".into(),
        bbox: nb,
    }));
    assert_eq!(table.len(), 1);
    // A reviewed frame without its box, and a person elsewhere.
    let person = LabelBox {
        label: "person".into(),
        bbox: [400.0, 100.0, 450.0, 300.0],
        source: Source::Auto,
        score: Some(0.9),
        state: BoxState::Accepted,
        origin: None,
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: Default::default(),
    };
    let rel = put_frame_at(&dir, "yard", "f1", (640, 480), None, vec![person]);
    let path = Frame::resolve(&dir, &rel).unwrap().labels;
    labels::update(&path, |c| {
        let mut f = c.unwrap();
        f.status = Status::Reviewed;
        Ok(Some(f))
    })
    .unwrap();
    let classes = vec!["car".to_string(), "truck".to_string(), "person".to_string()];
    let wanted = Wanted {
        classes: &classes,
        hidden: &[],
    };
    let sel = export::reviewed_frames_filtered(
        &dir,
        &classes,
        &SplitConfig::default(),
        &ClassFilter::default(),
    );
    assert_eq!(sel.frames.len(), 1, "{:?}", sel.warnings);
    // Two weak detections of the one parked car: both become the spot's car at the place, one
    // finding; apply keeps the stronger.
    let det = |label: &str, d: f32, score: f32| Det {
        label: label.into(),
        score,
        bbox: [car_at[0] + d, car_at[1], car_at[2] + d, car_at[3]],
    };
    let mut found = Detections {
        frames: BTreeMap::new(),
        device: String::new(),
        cancelled: false,
        load_s: None,
    };
    found.frames.insert(
        rel.clone(),
        vec![det("car", 0.0, 0.45), det("truck", 4.0, 0.4)],
    );
    // Persons too rare for a verify: the frame's one finding is the car's.
    let counts: BTreeMap<String, usize> = classes
        .iter()
        .map(|c| (c.clone(), if c == "person" { 0 } else { 500 }))
        .collect();
    let ctx = Context {
        model: None,
        wanted: &wanted,
        imgsz: 640,
        class_boxes: &counts,
        run: "r1",
        spots: Some(&table),
        floor: None,
    };
    let frames: Vec<&ExportFrame> = sel.frames.iter().collect();
    let mut tally = RecallTally::default();
    let w = write_fold(&dir, &frames, &found, &ctx, &mut tally, &mut |_, _| {});
    let file = labels::read(&path).unwrap().unwrap();
    assert_eq!(file.refine.len(), 1, "{:?}", file.refine);
    assert_eq!(
        (w.found.add, w.add_at_spots, w.written.add),
        (1, 1, 1),
        "{w:?}"
    );
    // A rerun finds the same: nothing written, still one found.
    let again = write_fold(&dir, &frames, &found, &ctx, &mut tally, &mut |_, _| {});
    assert_eq!(
        (
            again.found.add,
            again.add_at_spots,
            again.written.add,
            again.frames
        ),
        (1, 1, 0, 0)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn car(bbox: [f32; 4]) -> LabelBox {
    LabelBox {
        label: "car".into(),
        bbox,
        source: Source::Auto,
        score: Some(0.9),
        state: BoxState::Accepted,
        origin: None,
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: Default::default(),
    }
}

#[test]
fn the_look_replaces_only_the_tighten_of_labels_it_answered_and_counts_its_own() {
    use super::super::judge::{Look, Loose};
    use crate::collect::labels::overlaps::Det as ZoomDet;
    let dir = std::env::temp_dir().join(format!("bo_refine_tight_{}", uuid::Uuid::new_v4()));
    // Two loose car labels on one reviewed frame. The fold model finds A's car at 0.45 (no
    // candidate) and B's at 0.9 (a candidate the look answers).
    let (la, da) = (
        [100.0f32, 100.0, 300.0, 180.0],
        [100.0f32, 100.0, 200.0, 180.0],
    );
    let (lb, db) = (
        [400.0f32, 100.0, 600.0, 180.0],
        [400.0f32, 100.0, 500.0, 180.0],
    );
    let zb = [401.0f32, 100.0, 501.0, 181.0];
    let rel = put_frame_at(&dir, "yard", "f1", (640, 480), None, vec![car(la), car(lb)]);
    let path = Frame::resolve(&dir, &rel).unwrap().labels;
    // An open better box on A from an earlier check (two looks agreed then).
    let earlier = |target: [f32; 4], bbox: [f32; 4]| Suggestion {
        kind: Kind::Tighten,
        target: Some(target),
        target_label: Some("car".into()),
        bbox: Some(bbox),
        label: None,
        score: Some(0.7),
        why: "an earlier look".into(),
        spot: None,
        answer: None,
        run: "old".into(),
    };
    let on_a = earlier(la, [102.0, 100.0, 202.0, 180.0]);
    labels::update(&path, |c| {
        let mut f = c.unwrap();
        f.status = Status::Reviewed;
        f.refine = vec![on_a.clone()];
        Ok(Some(f))
    })
    .unwrap();
    let classes = vec!["car".to_string(), "person".to_string()];
    let wanted = Wanted {
        classes: &classes,
        hidden: &[],
    };
    let counts: BTreeMap<String, usize> = classes.iter().map(|c| (c.clone(), 500)).collect();
    let ctx = Context {
        model: None,
        wanted: &wanted,
        imgsz: 640,
        class_boxes: &counts,
        run: "r2",
        spots: None,
        floor: None,
    };
    let det = |bbox: [f32; 4], score: f32| SavedDet {
        label: "car".into(),
        score,
        bbox,
    };
    let frame = FrameCandidates {
        rel: rel.clone(),
        image: dir.join("unused.jpg"),
        width: 640,
        height: 480,
        camera: "yard".into(),
        day: "2026-10-01".into(),
        dets: vec![det(da, 0.45), det(db, 0.9)],
        loose: vec![],
    };
    let cand_b = Loose {
        target: lb,
        target_label: "car".into(),
        class: "car".into(),
        det: db,
        det_score: 0.9,
    };
    let look = |dets: Vec<ZoomDet>| {
        vec![Looked {
            frame: &frame,
            answers: vec![(cand_b.clone(), Look { dets, place: None })],
        }]
    };
    let z = ZoomDet {
        label: "car".into(),
        bbox: zb.map(f64::from),
        score: 0.88,
    };
    let w = write_tighten(&dir, &look(vec![z.clone()]), &ctx, &mut |_, _| {});
    let file = labels::read(&path).unwrap().unwrap();
    let tight: Vec<&Suggestion> = file
        .refine
        .iter()
        .filter(|s| s.kind == Kind::Tighten)
        .collect();
    assert_eq!(tight.len(), 2, "{:?}", file.refine);
    assert!(
        file.refine.contains(&on_a),
        "A was not answered: kept as it was"
    );
    let mine = tight.iter().find(|s| s.target == Some(lb)).unwrap();
    assert_eq!((mine.bbox, mine.run.as_str()), (Some(zb), "r2"));
    // Found: this look's one proposal, not the earlier one on A.
    assert_eq!((w.found, w.written, w.shapes.len()), (1, 1, 1), "{w:?}");
    assert!(w.reasons.is_empty());
    // Again: the same proposal is found again (written 0), A's still kept.
    let again = write_tighten(&dir, &look(vec![z]), &ctx, &mut |_, _| {});
    assert_eq!((again.found, again.written, again.changed.len()), (1, 0, 0));
    // An answer that supports nothing now replaces B's open one with nothing, says why, and
    // still leaves A's alone.
    let none = write_tighten(&dir, &look(vec![]), &ctx, &mut |_, _| {});
    let file = labels::read(&path).unwrap().unwrap();
    assert_eq!(file.refine, vec![on_a.clone()]);
    assert_eq!((none.found, none.written), (0, 0));
    assert_eq!(
        none.reasons,
        vec![(rel.clone(), cand_b.clone(), judge::NoTighten::NoAgree)]
    );
    let _ = std::fs::remove_dir_all(&dir);
}
