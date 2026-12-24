//! Tests of the bulk edits ([`super`]) on temporary dataset folders: which frames and boxes each
//! edit changes, and which it leaves alone.

use super::super::queue::StatusFilter;
use super::super::{Frame, Origin, Triage, auto_accept_eligible};
use super::test_support::{auto_box, labels_of, put_frame, put_frame_at};
use super::*;

// QA-195: the start of a bulk accept: every eligible frame counted, a dry run names the
// first LISTED of them.
#[test]
fn listed_counts_all_and_a_dry_run_names_the_first() {
    let names: Vec<String> = (0..LISTED + 3).map(|i| format!("f{i}")).collect();
    let found: Vec<(String, ())> = names.iter().map(|n| (n.clone(), ())).collect();
    let dry = listed(&found, true);
    assert_eq!(dry.eligible, LISTED + 3);
    assert_eq!(dry.done, names[..LISTED].to_vec());
    assert_eq!(dry.done_count, 0);
    let real = listed(&found, false);
    assert_eq!(real.eligible, LISTED + 3);
    assert!(real.done.is_empty() && real.failed.is_empty());
    let none = listed::<()>(&[], true);
    assert_eq!((none.eligible, none.done.len()), (0, 0));
    assert!(first_names(&names).ends_with("f18, f19 and 3 more"));
    assert_eq!(first_names(&names[..2]), "f0, f1");
}

#[test]
fn a_spot_everywhere_takes_only_that_cameras_unreviewed_frames_of_its_size() {
    use super::super::repeats::{ACCEPT_SPOT_IOU, REJECT_SPOT_IOU, Spot, Verdict};
    let dir = std::env::temp_dir().join(format!("bop-spot-{}", uuid::Uuid::new_v4()));
    let car = || auto_box("car", 0.4, Triage::Review); // at [2, 2, 30, 40]
    let mut shifted = car();
    shifted.bbox = [3.0, 2.0, 31.0, 40.0];
    let mut far = car();
    far.bbox = [34.0, 2.0, 62.0, 40.0];
    let a = put_frame(
        &dir,
        "a",
        None,
        vec![car(), auto_box("dog", 0.4, Triage::Review)],
    );
    let b = put_frame(&dir, "b", None, vec![shifted.clone()]);
    let c = put_frame(&dir, "c", None, vec![far]);
    let d = put_frame_at(&dir, "drive", "d", (64, 48), None, vec![car()]);
    let e = put_frame_at(&dir, "cam", "e", (32, 24), None, vec![car()]);
    let f = put_frame(&dir, "f", None, vec![car()]);
    let mut reviewed = labels_of(&dir, &f);
    reviewed.status = Status::Reviewed;
    super::super::write(&Frame::resolve(&dir, &f).unwrap().labels, &reviewed).unwrap();
    let spot = Spot {
        camera: "cam".into(),
        label: "car".into(),
        bbox: [2.0, 2.0, 30.0, 40.0],
        width: 64,
        height: 48,
        min_iou: REJECT_SPOT_IOU,
    };
    let reject = Verdict::Reject(Some(super::super::RejectReason::StaticObject));
    let all = Filters::default();
    let cls = ["car".to_string(), "dog".to_string()];
    let before: Vec<LabelFile> = [&a, &b, &c, &d, &e, &f]
        .iter()
        .map(|r| labels_of(&dir, r))
        .collect();
    let dry = bulk_spot(&dir, &all, &cls, &[], &spot, &reject, 100, true, &|_| true);
    assert_eq!((dry.eligible, dry.boxes, dry.done_count), (2, 2, 0));
    let after: Vec<LabelFile> = [&a, &b, &c, &d, &e, &f]
        .iter()
        .map(|r| labels_of(&dir, r))
        .collect();
    assert_eq!(before, after, "a dry run writes nothing");
    let o = bulk_spot(&dir, &all, &cls, &[], &spot, &reject, 100, false, &|_| true);
    assert_eq!((o.boxes, o.done_count), (2, 2));
    let la = labels_of(&dir, &a);
    assert_eq!(la.boxes[0].state, BoxState::Rejected);
    assert_eq!(
        la.boxes[0].reason.as_deref(),
        Some(super::super::repeats::REPEAT_SPOT_REASON)
    );
    assert_eq!(
        la.boxes[1].state,
        BoxState::Pending,
        "the dog is another object"
    );
    assert!(la.repeat_spot && labels_of(&dir, &b).repeat_spot);
    for (r, i) in [(&c, 2), (&d, 3), (&e, 4), (&f, 5)] {
        assert_eq!(
            labels_of(&dir, r),
            before[i],
            "{r}: another place, camera, size or reviewed"
        );
    }
    // Repeat-only: b (nothing pending) is saved; a (the dog) never is.
    let acc = bulk_accept_repeats(
        &dir,
        &all,
        &["car".to_string(), "dog".to_string()],
        100,
        "now",
        true,
        &|_| true,
    );
    assert_eq!((acc.eligible, acc.done.clone()), (1, vec![b.clone()]));
    let acc = bulk_accept_repeats(
        &dir,
        &all,
        &["car".to_string(), "dog".to_string()],
        100,
        "now",
        false,
        &|_| true,
    );
    assert_eq!(acc.done_count, 1);
    let lb = labels_of(&dir, &b);
    assert_eq!(lb.status, Status::Reviewed);
    assert!(lb.bulk_accepted && !lb.repeat_spot);
    assert_eq!(labels_of(&dir, &a).status, Status::Unreviewed);
    // An accept needs IoU 0.8: a box at 0.75 stays pending.
    let mut near = car();
    near.bbox = [2.0, 2.0, 30.0, 33.5]; // 31.5 / 38 high: IoU ~0.83
    let mut loose = car();
    loose.bbox = [2.0, 2.0, 30.0, 30.5]; // IoU 0.75
    let g = put_frame(&dir, "g", None, vec![near, loose]);
    let accept_spot = Spot {
        min_iou: ACCEPT_SPOT_IOU,
        ..spot
    };
    let o = bulk_spot(
        &dir,
        &all,
        &cls,
        &[],
        &accept_spot,
        &Verdict::Accept,
        100,
        false,
        &|_| true,
    );
    assert_eq!(o.boxes, 1);
    let lg = labels_of(&dir, &g);
    assert_eq!(
        (lg.boxes[0].state, lg.boxes[1].state),
        (BoxState::Accepted, BoxState::Pending)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_spot_everywhere_takes_frames_never_opened_as_the_page_shows_them() {
    use super::super::repeats::{REJECT_SPOT_IOU, Spot, Verdict};
    let dir = std::env::temp_dir().join(format!("bop-spot-new-{}", uuid::Uuid::new_v4()));
    // A frame with only its sidecar (no label file): the model's car at the spot.
    let rel = put_frame(&dir, "fresh", None, vec![]);
    let frame = Frame::resolve(&dir, &rel).unwrap();
    std::fs::remove_file(&frame.labels).unwrap();
    let mut rec = frame.record().unwrap();
    rec.predictions.push(crate::collect::record::Det {
        label: "car".into(),
        score: 0.7,
        bbox: [2.0, 2.0, 30.0, 40.0],
    });
    let json = frame.labels.with_file_name("fresh.json");
    std::fs::write(&json, serde_json::to_vec(&rec).unwrap()).unwrap();
    let spot = Spot {
        camera: "cam".into(),
        label: "car".into(),
        bbox: [2.0, 2.0, 30.0, 40.0],
        width: 64,
        height: 48,
        min_iou: REJECT_SPOT_IOU,
    };
    let cls = ["car".to_string()];
    let all = Filters::default();
    let reject = Verdict::Reject(None);
    let dry = bulk_spot(&dir, &all, &cls, &[], &spot, &reject, 100, true, &|_| true);
    assert_eq!((dry.eligible, dry.boxes), (1, 1));
    assert!(
        frame.labels().unwrap().is_none(),
        "a dry run writes nothing"
    );
    let o = bulk_spot(&dir, &all, &cls, &[], &spot, &reject, 100, false, &|_| true);
    assert_eq!((o.boxes, o.done_count), (1, 1));
    let l = labels_of(&dir, &rel);
    assert_eq!(l.status, Status::Unreviewed);
    assert_eq!(l.boxes[0].state, BoxState::Rejected);
    assert!(l.repeat_spot);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pending_boxes_under_the_size_floor_are_dismissed_by_the_rule() {
    let dir = std::env::temp_dir().join(format!("bop-floor-{}", uuid::Uuid::new_v4()));
    // 64 x 48 frames; at input 384 a box 1 px wide is 6 px, the floor 10.
    let floor = super::super::SizeFloor {
        px: 10.0,
        input: 384,
    };
    let tiny = |label: &str| {
        let mut b = auto_box(label, 0.6, Triage::Review);
        b.bbox = [2.0, 2.0, 3.0, 30.0];
        b
    };
    let big = auto_box("car", 0.6, Triage::Review);
    let mut drawn = tiny("car");
    drawn.source = Source::Human;
    let mut moved = tiny("car");
    moved.orig_bbox = Some([2.0, 2.0, 40.0, 40.0]);
    let mut audit = tiny("car");
    audit.auto.audit = true;
    let mut unsure = tiny("car");
    unsure.difficult = true;
    let mut prediction = model_box("car", Origin::Prediction);
    prediction.bbox = [10.0, 10.0, 40.0, 11.0];
    let mut accepted = tiny("car");
    accepted.state = BoxState::Accepted;
    let a = put_frame(
        &dir,
        "a",
        None,
        vec![
            tiny("person"),
            big.clone(),
            drawn,
            moved,
            audit,
            unsure,
            prediction,
            accepted,
        ],
    );
    // Reviewed and skipped frames are never touched (a reviewed one cannot hold a pending box
    // through a save; a hand-written one shows the rule looks at the status).
    let reviewed = put_frame(&dir, "r", None, vec![tiny("car")]);
    let skipped = put_frame(&dir, "s", None, vec![tiny("car")]);
    for (rel, status) in [(&reviewed, Status::Reviewed), (&skipped, Status::Skipped)] {
        let mut l = labels_of(&dir, rel);
        l.status = status;
        super::super::write(&Frame::resolve(&dir, rel).unwrap().labels, &l).unwrap();
    }
    // A frame never opened: its model's tiny car, as the page would pre-fill it.
    let fresh = put_frame(&dir, "f", None, vec![]);
    let frame = Frame::resolve(&dir, &fresh).unwrap();
    std::fs::remove_file(&frame.labels).unwrap();
    let mut rec = frame.record().unwrap();
    rec.predictions.push(crate::collect::record::Det {
        label: "car".into(),
        score: 0.7,
        bbox: [40.0, 40.0, 60.0, 41.0],
    });
    std::fs::write(
        frame.labels.with_file_name("f.json"),
        serde_json::to_vec(&rec).unwrap(),
    )
    .unwrap();
    let cls = vec!["person".to_string(), "car".to_string()];
    let filters = Filters {
        wanted: Some((cls.clone(), Vec::new())),
        ..Filters::default()
    };
    let all = [&a, &reviewed, &skipped];
    let before: Vec<LabelFile> = all.iter().map(|r| labels_of(&dir, r)).collect();
    let dry = bulk_resolve_small(&dir, &filters, floor, true, 100);
    assert_eq!((dry.eligible, dry.boxes, dry.done_count), (2, 3, 0));
    let after: Vec<LabelFile> = all.iter().map(|r| labels_of(&dir, r)).collect();
    assert_eq!(before, after, "a dry run writes nothing");
    assert!(frame.labels().unwrap().is_none());
    // Without the class list a frame never opened is passed over.
    let bare = bulk_resolve_small(&dir, &Filters::default(), floor, true, 100);
    assert_eq!((bare.eligible, bare.boxes), (1, 2));
    let o = bulk_resolve_small(&dir, &filters, floor, false, 100);
    assert_eq!(
        (o.boxes, o.done_count, o.failed_count),
        (dry.boxes, 2, 0),
        "the dry run's count is what the run does"
    );
    let la = labels_of(&dir, &a);
    let got: Vec<(BoxState, Option<&str>)> = la
        .boxes
        .iter()
        .map(|b| (b.state, b.reason.as_deref()))
        .collect();
    let rule = Some(SIZE_FLOOR_REASON);
    assert_eq!(
        got,
        [
            (BoxState::Rejected, rule),
            (BoxState::Pending, None),
            (BoxState::Pending, None),
            (BoxState::Pending, None),
            (BoxState::Pending, None),
            (BoxState::Pending, None),
            (BoxState::Rejected, rule),
            (BoxState::Accepted, None),
        ],
        "only pending model and auto boxes no person touched, no audit sample"
    );
    // A dismissal: nobody looked, so no real object (no ignore region), no false positive.
    let d = &la.boxes[0];
    assert!(d.is_dismissed() && d.is_size_floor_dismissal());
    assert!(!d.is_ignore() && d.reject_reason.is_none());
    assert!(super::super::unjudged_reject(d));
    assert_eq!(la.status, Status::Unreviewed);
    assert_eq!(la.hard_negatives().count(), 0, "nobody judged it");
    assert!(!la.boxes[0].has_human_decision() && !la.boxes[6].has_human_decision());
    assert!(
        !super::super::auto_accept_eligible(&la),
        "a frame holding a dismissal is never saved unseen"
    );
    assert_eq!(labels_of(&dir, &reviewed), before[1]);
    assert_eq!(labels_of(&dir, &skipped), before[2]);
    let lf = frame.labels().unwrap().unwrap();
    assert_eq!(lf.boxes[0].state, BoxState::Rejected);
    assert!(lf.boxes[0].is_size_floor_dismissal());
    // Out of the camera's repeats history: no verdict on the spot.
    let h = super::super::repeats::scan(&dir, "cam", 100);
    assert!(
        h.decisions
            .iter()
            .all(|d| d.state != BoxState::Rejected || d.frame.ends_with("r.jpg")),
        "{:?}",
        h.decisions
    );
    // Done: a second run finds nothing.
    let again = bulk_resolve_small(&dir, &filters, floor, false, 100);
    assert_eq!((again.eligible, again.boxes), (0, 0));
    // A limit takes the first frames only; the rest wait.
    let g = put_frame(&dir, "g", None, vec![tiny("car")]);
    let h2 = put_frame(&dir, "h", None, vec![tiny("car")]);
    let one = bulk_resolve_small(&dir, &filters, floor, false, 1);
    assert_eq!((one.eligible, one.boxes, one.done_count), (2, 1, 1));
    let left = bulk_resolve_small(&dir, &filters, floor, true, 100);
    assert_eq!((left.eligible, left.boxes), (1, 1));
    assert!(
        labels_of(&dir, &g).boxes[0].is_size_floor_dismissal()
            != labels_of(&dir, &h2).boxes[0].is_size_floor_dismissal()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn size_floor_dismissals_the_floor_no_longer_covers_come_back_pending() {
    let dir = std::env::temp_dir().join(format!("bop-floor-back-{}", uuid::Uuid::new_v4()));
    // 64 x 48 frames at input 384: 1 px wide is 6 px, 2 px wide 12 px.
    let floor = |px: f32| super::super::SizeFloor { px, input: 384 };
    let at = |label: &str, w: f32| {
        let mut b = auto_box(label, 0.6, Triage::Review);
        b.bbox = [2.0, 2.0, 2.0 + w, 30.0];
        b
    };
    let a = put_frame(&dir, "a", None, vec![at("person", 1.0), at("car", 1.5)]);
    let r = put_frame(&dir, "r", None, vec![at("car", 1.0)]);
    // A box a labelers run dismissed for its score is not the rule's to give back.
    let mut scored = at("dog", 1.0);
    scored.state = BoxState::Rejected;
    scored.reason = Some(DISMISSED_REASON.into());
    let s = put_frame(&dir, "s", None, vec![scored]);
    let filters = Filters::default();
    let o = bulk_resolve_small(&dir, &filters, floor(12.0), false, 100);
    assert_eq!((o.boxes, o.done_count), (3, 2));
    // The frame was reviewed since: it holds no pending box, so it keeps its dismissal.
    let mut lr = labels_of(&dir, &r);
    lr.status = Status::Reviewed;
    super::super::write(&Frame::resolve(&dir, &r).unwrap().labels, &lr).unwrap();
    let before = labels_of(&dir, &a);
    // The same floor covers them all: nothing to give back.
    let same = bulk_restore_small(&dir, &filters, Some(floor(12.0)), true, 100);
    assert_eq!((same.eligible, same.boxes), (0, 0));
    // A lower floor: the 9 px car is no longer under 8 px, the 6 px person still is.
    let lower = bulk_restore_small(&dir, &filters, Some(floor(8.0)), true, 100);
    assert_eq!((lower.eligible, lower.boxes), (1, 1));
    assert_eq!(labels_of(&dir, &a), before, "a dry run writes nothing");
    let o = bulk_restore_small(&dir, &filters, Some(floor(8.0)), false, 100);
    assert_eq!((o.boxes, o.done_count), (lower.boxes, 1), "dry run = apply");
    let la = labels_of(&dir, &a);
    assert_eq!(
        la.boxes
            .iter()
            .map(|b| (b.state, b.reason.as_deref()))
            .collect::<Vec<_>>(),
        [
            (BoxState::Rejected, Some(SIZE_FLOOR_REASON)),
            (BoxState::Pending, None)
        ]
    );
    assert_eq!(la.status, Status::Unreviewed);
    // The floor off: every one of them, never another dismissal or a reviewed frame's.
    let off = bulk_restore_small(&dir, &filters, None, false, 100);
    assert_eq!((off.boxes, off.done_count), (1, 1));
    assert_eq!(labels_of(&dir, &a).boxes[0].state, BoxState::Pending);
    assert!(labels_of(&dir, &s).boxes[0].is_dismissed());
    assert_eq!(labels_of(&dir, &r), lr);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reject_low_leaves_an_audit_sample_to_be_looked_at() {
    let mut b = auto_box("car", 0.1, Triage::Review);
    b.auto.audit = true;
    let mut f = LabelFile {
        boxes: vec![b],
        ..LabelFile::default()
    };
    assert_eq!(reject_low(&mut f, 0.3), 0);
    assert_eq!(f.boxes[0].state, BoxState::Pending);
}

#[test]
fn reject_low_touches_only_pending_auto_boxes_below_the_score() {
    let mut model = auto_box("car", 0.1, Triage::Review);
    model.source = Source::Model;
    model.origin = Some(Origin::Prediction);
    let mut human = auto_box("dog", 0.1, Triage::Review);
    human.source = Source::Human;
    let mut decided = auto_box("person", 0.1, Triage::Review);
    decided.state = BoxState::Accepted;
    let mut unscored = auto_box("person", 0.1, Triage::Review);
    unscored.score = None;
    let mut f = LabelFile {
        boxes: vec![
            auto_box("person", 0.9, Triage::Accept),
            auto_box("person", 0.29, Triage::Review),
            auto_box("car", 0.3, Triage::Review),
            model,
            human,
            decided,
            unscored,
        ],
        ..LabelFile::default()
    };
    let before = f.clone();
    assert_eq!(count_low(&f, 0.3), 1);
    assert_eq!(reject_low(&mut f, 0.3), 1);
    assert_eq!(f.boxes[1].state, BoxState::Rejected);
    assert_eq!(f.boxes[1].reason.as_deref(), Some(LOW_SCORE_REASON));
    for i in [0, 2, 3, 4, 5, 6] {
        assert_eq!(f.boxes[i], before.boxes[i], "box {i}");
    }
    assert_eq!(f.status, Status::Unreviewed);
    assert_eq!(reject_low(&mut f, 0.3), 0, "already rejected");
    // Reviewed and skipped frames are untouched.
    for s in [Status::Reviewed, Status::Skipped] {
        let mut r = before.clone();
        r.status = s;
        assert_eq!(count_low(&r, 0.5), 0);
        assert_eq!(reject_low(&mut r, 0.5), 0);
        assert_eq!(r.boxes, before.boxes);
    }
}

#[test]
fn rejecting_the_low_review_boxes_leaves_a_frame_the_triage_settles() {
    let mut f = LabelFile {
        boxes: vec![
            auto_box("person", 0.9, Triage::Accept),
            auto_box("car", 0.2, Triage::Review),
        ],
        ..LabelFile::default()
    };
    assert!(!auto_accept_eligible(&f));
    assert_eq!(reject_low(&mut f, 0.3), 1);
    assert!(auto_accept_eligible(&f));
    // A review box above the minimum still needs a look.
    let mut g = LabelFile {
        boxes: vec![
            auto_box("person", 0.9, Triage::Accept),
            auto_box("car", 0.5, Triage::Review),
        ],
        ..LabelFile::default()
    };
    assert_eq!(reject_low(&mut g, 0.3), 0);
    assert!(!auto_accept_eligible(&g));
}

/// A pending model box of `label` from the sidecar part `origin`.
fn model_box(label: &str, origin: Origin) -> super::super::LabelBox {
    let mut b = auto_box(label, 0.7, Triage::Review);
    b.source = Source::Model;
    b.origin = Some(origin);
    b.auto = Default::default();
    b
}

fn classes() -> Vec<String> {
    ["person", "car", "potted plant"].map(String::from).to_vec()
}

/// The wanted classes of `classes` without `hidden`.
fn wanted<'a>(classes: &'a [String], hidden: &'a [String]) -> Wanted<'a> {
    Wanted { classes, hidden }
}

#[test]
fn reject_other_class_touches_only_pending_proposals_off_the_list() {
    let mut decided = model_box("clock", Origin::Prediction);
    decided.state = BoxState::Accepted;
    let mut human = model_box("clock", Origin::Prediction);
    human.source = Source::Human;
    let mut f = LabelFile {
        boxes: vec![
            model_box("person", Origin::Prediction),
            model_box("parking meter", Origin::Prediction),
            model_box("pottedplant", Origin::BelowThreshold),
            model_box("Car", Origin::Suppressed),
            auto_box("clock", 0.9, Triage::Review),
            decided,
            human,
        ],
        ..LabelFile::default()
    };
    let before = f.clone();
    let cl = classes();
    let w = wanted(&cl, &[]);
    assert_eq!(count_other_class(&f, &w), (2, 2));
    assert_eq!(reject_other_class(&mut f, &w), (2, 2));
    assert_eq!(f.boxes[1].state, BoxState::Rejected);
    assert_eq!(f.boxes[1].reason.as_deref(), Some(OTHER_CLASS_REASON));
    assert_eq!(f.boxes[1].label, "parking meter");
    // An auto box of another class too.
    assert_eq!(
        (f.boxes[4].state, f.boxes[4].reason.as_deref()),
        (BoxState::Rejected, Some(OTHER_CLASS_REASON))
    );
    // An alias: renamed, still pending, the model's spelling kept.
    assert_eq!(
        (
            f.boxes[2].label.as_str(),
            f.boxes[2].model_label.as_deref(),
            f.boxes[2].state
        ),
        ("potted plant", Some("pottedplant"), BoxState::Pending)
    );
    // Another case only: renamed without a model label.
    assert_eq!(
        (f.boxes[3].label.as_str(), f.boxes[3].model_label.as_deref()),
        ("car", None)
    );
    for i in [0, 5, 6] {
        assert_eq!(f.boxes[i], before.boxes[i], "box {i}");
    }
    assert_eq!(f.status, Status::Unreviewed);
    assert_eq!(reject_other_class(&mut f, &w), (0, 0), "done");
    // Reviewed and skipped frames are untouched.
    for s in [Status::Reviewed, Status::Skipped] {
        let mut r = before.clone();
        r.status = s;
        assert_eq!(count_other_class(&r, &w), (0, 0));
        assert_eq!(reject_other_class(&mut r, &w), (0, 0));
        assert_eq!(r.boxes, before.boxes);
    }
}

#[test]
fn pending_proposals_of_a_hidden_class_are_rejected_human_boxes_kept() {
    let mut human = auto_box("car", 0.9, Triage::Review);
    human.source = Source::Human;
    human.score = None;
    let mut decided = auto_box("car", 0.9, Triage::Accept);
    decided.state = BoxState::Accepted;
    let mut f = LabelFile {
        boxes: vec![
            model_box("person", Origin::Prediction),
            model_box("Car", Origin::Prediction),
            auto_box("car", 0.9, Triage::Accept),
            model_box("pottedplant", Origin::BelowThreshold),
            human,
            decided,
        ],
        ..LabelFile::default()
    };
    let before = f.clone();
    let cl = classes();
    let hidden = vec!["CAR".to_string()];
    let w = wanted(&cl, &hidden);
    assert_eq!(count_other_class(&f, &w), (2, 1));
    assert_eq!(reject_other_class(&mut f, &w), (2, 1));
    let got: Vec<(&str, BoxState)> = f
        .boxes
        .iter()
        .map(|b| (b.label.as_str(), b.state))
        .collect();
    assert_eq!(
        got,
        [
            ("person", BoxState::Pending),
            ("Car", BoxState::Rejected),
            ("car", BoxState::Rejected),
            ("potted plant", BoxState::Pending),
            ("car", BoxState::Pending),
            ("car", BoxState::Accepted),
        ]
    );
    assert_eq!(f.boxes[4], before.boxes[4], "a human box is the reviewer's");
    assert_eq!(f.boxes[5], before.boxes[5], "a decided box stays");
    // Whatever the status: the save of the Review tab.
    let mut r = before.clone();
    r.status = Status::Reviewed;
    assert_eq!(reject_unwanted_proposals(&mut r, &w), (2, 1));
}

#[test]
fn reviewed_training_boxes_of_unwanted_classes_only_on_request() {
    let mut accepted_model = model_box("car", Origin::Prediction);
    accepted_model.state = BoxState::Accepted;
    let mut added = auto_box("dog", 0.9, Triage::Review);
    added.source = Source::Human;
    added.state = BoxState::Added;
    added.score = None;
    let mut person = model_box("person", Origin::Prediction);
    person.state = BoxState::Accepted;
    let mut rejected = model_box("car", Origin::Suppressed);
    rejected.state = BoxState::Rejected;
    let reviewed = LabelFile {
        status: Status::Reviewed,
        boxes: vec![person, accepted_model, added, rejected],
        ..LabelFile::default()
    };
    // `dog` was dropped from the list, `car` is hidden.
    let cl = classes();
    let hidden = vec!["car".to_string()];
    let w = wanted(&cl, &hidden);
    let mut untouched = reviewed.clone();
    assert_eq!(reject_other_class(&mut untouched, &w), (0, 0));
    assert_eq!(untouched, reviewed, "the unreviewed reject leaves it alone");
    assert_eq!(count_unwanted_reviewed(&reviewed, &w), 2);
    let mut f = reviewed.clone();
    assert_eq!(reject_unwanted_reviewed(&mut f, &w), 2);
    assert_eq!(f.status, Status::Reviewed);
    let got: Vec<(&str, BoxState)> = f
        .boxes
        .iter()
        .map(|b| (b.label.as_str(), b.state))
        .collect();
    assert_eq!(
        got,
        [
            ("person", BoxState::Accepted),
            ("car", BoxState::Rejected),
            ("dog", BoxState::Rejected),
            ("car", BoxState::Rejected),
        ]
    );
    assert_eq!(f.boxes[1].reason.as_deref(), Some(OTHER_CLASS_REASON));
    assert_eq!(f.boxes[3].reason, None, "already rejected: unchanged");
    assert_eq!(reject_unwanted_reviewed(&mut f, &w), 0, "done");
    // Still a valid reviewed file for the new list (the dog was dropped from it).
    let n = super::super::normalize(f, &cl, 64, 48, "t").unwrap();
    assert_eq!(n.status, Status::Reviewed);
    assert_eq!(
        n.training().map(|b| b.label.as_str()).collect::<Vec<_>>(),
        ["person"]
    );
    assert_eq!(
        n.boxes.len(),
        3,
        "the rejected human box is dropped at save"
    );
    // Unreviewed and skipped frames are not touched by the reviewed reject.
    for s in [Status::Unreviewed, Status::Skipped] {
        let mut r = reviewed.clone();
        r.status = s;
        assert_eq!(reject_unwanted_reviewed(&mut r, &w), 0);
    }
}

#[test]
fn rejecting_an_off_list_prediction_leaves_a_frame_the_triage_settles() {
    let mut f = LabelFile {
        boxes: vec![
            auto_box("person", 0.9, Triage::Accept),
            model_box("clock", Origin::Prediction),
            model_box("dog", Origin::BelowThreshold),
        ],
        ..LabelFile::default()
    };
    assert!(!auto_accept_eligible(&f), "the clock would be accepted");
    let cl = classes();
    assert_eq!(reject_other_class(&mut f, &wanted(&cl, &[])), (2, 0));
    assert!(auto_accept_eligible(&f));
    let n = super::super::normalize(
        LabelFile {
            status: Status::Reviewed,
            ..f
        },
        &classes(),
        64,
        48,
        "t",
    )
    .unwrap();
    assert_eq!(n.training().count(), 1, "the save no longer fails");
}

/// A box of the "reviewed frame" shape at `bbox`.
fn car_at(bbox: [f32; 4], score: f32) -> super::super::LabelBox {
    let mut b = auto_box("car", score, Triage::Accept);
    b.bbox = bbox;
    b.state = BoxState::Accepted;
    b
}

/// Make `rel` a reviewed frame as of `at`.
fn mark_reviewed(dir: &Path, rel: &str, at: &str) {
    let frame = Frame::resolve(dir, rel).unwrap();
    let mut l = labels_of(dir, rel);
    l.status = Status::Reviewed;
    l.reviewed_at = Some(at.into());
    super::super::write(&frame.labels, &l).unwrap();
}

/// A frame reopened by a re-label: reviewed once, sent back with a note and `boxes`.
fn reopened(dir: &Path, stem: &str, boxes: Vec<super::super::LabelBox>) -> String {
    let rel = put_frame(dir, stem, None, boxes);
    let frame = Frame::resolve(dir, &rel).unwrap();
    let mut l = labels_of(dir, &rel);
    l.reviewed_at = Some("2026-10-01T00:00:00Z".into());
    l.disagreement = Some("re-label by sam3: 1 new box".into());
    super::super::write(&frame.labels, &l).unwrap();
    rel
}

#[test]
fn restore_takes_only_reopened_frames_with_nothing_pending() {
    let root = std::env::temp_dir().join(format!("bop-restore-{}", uuid::Uuid::new_v4()));
    let dir = root.as_path();
    let any = Filters {
        status: StatusFilter::Any,
        ..Filters::default()
    };
    let mut rejected = auto_box("car", 0.8, Triage::Review);
    rejected.state = BoxState::Rejected;
    let settled = car_at([1.0, 1.0, 20.0, 20.0], 0.8);
    let done = reopened(dir, "a", vec![settled.clone(), rejected.clone()]);
    let pending = reopened(
        dir,
        "b",
        vec![settled.clone(), auto_box("dog", 0.9, Triage::Review)],
    );
    // Never reviewed, whatever else it has.
    let never = put_frame(dir, "c", None, vec![settled.clone()]);
    let sent = put_frame(dir, "d", None, vec![settled.clone()]);
    let frame = Frame::resolve(dir, &sent).unwrap();
    let mut l = labels_of(dir, &sent);
    l.disagreement = Some("re-label by m: 1 new box".into());
    super::super::write(&frame.labels, &l).unwrap();
    // Reviewed once, reopened with no note (a proposal merge of an older build).
    let quiet = put_frame(dir, "e", None, vec![settled.clone()]);
    let frame = Frame::resolve(dir, &quiet).unwrap();
    let mut l = labels_of(dir, &quiet);
    l.reviewed_at = Some("2026-10-01T00:00:00Z".into());
    super::super::write(&frame.labels, &l).unwrap();
    let reviewed = put_frame(dir, "f", None, vec![settled.clone()]);
    mark_reviewed(dir, &reviewed, "2026-10-01T00:00:00Z");
    let empty = reopened(dir, "g", vec![settled.clone()]);
    let frame = Frame::resolve(dir, &empty).unwrap();
    let mut l = labels_of(dir, &empty);
    l.empty_confirmed = true;
    super::super::write(&frame.labels, &l).unwrap();

    let untouched = [&pending, &never, &sent, &quiet, &reviewed, &empty];
    let before: Vec<LabelFile> = untouched.iter().map(|r| labels_of(dir, r)).collect();
    let dry = bulk_restore_reopened(dir, &any, 500, true, &|_| true);
    assert_eq!((dry.eligible, dry.done_count), (1, 0));
    assert_eq!(dry.done, std::slice::from_ref(&done));
    assert_eq!(labels_of(dir, &done).status, Status::Unreviewed);

    let was = labels_of(dir, &done);
    let o = bulk_restore_reopened(dir, &any, 500, false, &|_| true);
    assert_eq!((o.eligible, o.done_count, o.failed_count), (1, 1, 0));
    let l = labels_of(dir, &done);
    assert_eq!(l.status, Status::Reviewed);
    assert_eq!(l.disagreement, None);
    assert_eq!(l.boxes, was.boxes, "boxes as they were");
    assert_eq!(l.reviewed_at, was.reviewed_at, "the review it goes back to");
    let after: Vec<LabelFile> = untouched.iter().map(|r| labels_of(dir, r)).collect();
    assert_eq!(after, before);
    // It exports again, and a rerun finds nothing.
    assert_eq!(
        bulk_restore_reopened(dir, &any, 500, false, &|_| true).eligible,
        0
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn restore_checks_again_under_the_lock_and_honours_the_scope() {
    let mut f = LabelFile {
        disagreement: Some("x".into()),
        reviewed_at: Some("t".into()),
        repeat_spot: true,
        ..LabelFile::default()
    };
    // A box that went pending between the list and the write.
    let mut pending = f.clone();
    pending.boxes.push(auto_box("dog", 0.9, Triage::Review));
    let frozen = pending.clone();
    assert_eq!(restore_reopened(&mut pending), 0);
    assert_eq!(pending, frozen);
    assert_eq!(restore_reopened(&mut f), 1);
    assert_eq!(f.status, Status::Reviewed);
    assert!(!f.repeat_spot, "as a save clears it");
    assert_eq!(restore_reopened(&mut f), 0, "reviewed already");

    let root = std::env::temp_dir().join(format!("bop-restore-{}", uuid::Uuid::new_v4()));
    let dir = root.as_path();
    let any = Filters::default();
    let a = reopened(dir, "a", vec![]);
    let b = reopened(dir, "b", vec![]);
    let o = bulk_restore_reopened(dir, &any, 1, false, &|_| true);
    assert_eq!((o.eligible, o.done_count), (2, 1));
    let o = bulk_restore_reopened(dir, &any, 500, false, &|r| r != b);
    assert_eq!(o.eligible, 0, "{a} went first, {b} is out of scope");
    assert_eq!(
        [labels_of(dir, &a).status, labels_of(dir, &b).status]
            .iter()
            .filter(|s| **s == Status::Reviewed)
            .count(),
        1
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn overlaps_left_reviewed_leaves_out_unreviewed_frames() {
    let dir = std::env::temp_dir().join(format!("bop-stacked-{}", uuid::Uuid::new_v4()));
    let (a, small) = ([0.0, 0.0, 40.0, 40.0], [5.0, 5.0, 25.0, 25.0]);
    let reviewed = put_frame(&dir, "r", None, vec![car_at(a, 0.9), car_at(small, 0.3)]);
    put_frame(&dir, "u", None, vec![car_at(a, 0.9), car_at(small, 0.3)]);
    mark_reviewed(&dir, &reviewed, "2026-10-01T00:00:00Z");
    let cl = classes();
    let w = wanted(&cl, &[]);
    let o = bulk_reject_stacked(&dir, &Filters::default(), &w, 100, true, &|_| true);
    assert_eq!((o.overlaps_left, o.overlaps_left_reviewed), (2, 1));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn stacked_duplicates_go_on_reviewed_frames_which_stay_reviewed() {
    use super::super::RejectReason;
    use super::super::stacks::DUPLICATE_REASON;
    let dir = std::env::temp_dir().join(format!("bop-stacked-{}", uuid::Uuid::new_v4()));
    let (a, near, small) = (
        [0.0, 0.0, 40.0, 40.0],
        [0.0, 0.0, 40.0, 38.0],
        [5.0, 5.0, 25.0, 25.0],
    );
    // Reviewed, stacked; reviewed on another camera; unreviewed, pending; nested only.
    let r = put_frame(&dir, "r", None, vec![car_at(a, 0.9), car_at(near, 0.4)]);
    let other = put_frame_at(
        &dir,
        "drive",
        "o",
        (64, 48),
        None,
        vec![car_at(a, 0.9), car_at(near, 0.4), car_at(small, 0.3)],
    );
    let mut p = car_at(near, 0.4);
    p.state = BoxState::Pending;
    let u = put_frame(&dir, "u", None, vec![car_at(a, 0.9), p]);
    let n = put_frame(&dir, "n", None, vec![car_at(a, 0.9), car_at(small, 0.3)]);
    for rel in [&r, &other, &n] {
        mark_reviewed(&dir, rel, "2026-10-01T00:00:00Z");
    }
    // Past the default filters: out of the review queue altogether.
    std::fs::remove_file(dir.join(crate::collect::layout::REVIEW_QUEUE_FILE)).unwrap();
    let cl = classes();
    let w = wanted(&cl, &[]);
    let all = Filters::default();
    let everything = |_: &str| true;
    let before: Vec<LabelFile> = [&r, &other, &u, &n]
        .iter()
        .map(|f| labels_of(&dir, f))
        .collect();
    let dry = bulk_reject_stacked(&dir, &all, &w, 100, true, &everything);
    assert_eq!(
        (
            dry.outcome.eligible,
            dry.outcome.boxes,
            dry.outcome.done_count
        ),
        (3, 3, 0)
    );
    assert_eq!(
        dry.overlaps_left, 2,
        "the frame with a nested box left and the nested frame, after the removal"
    );
    assert_eq!(dry.overlaps_left_reviewed, 2, "both of those are reviewed");
    let after: Vec<LabelFile> = [&r, &other, &u, &n]
        .iter()
        .map(|f| labels_of(&dir, f))
        .collect();
    assert_eq!(before, after, "a dry run writes nothing");
    // One camera first.
    let drive = Filters {
        camera: Some("drive".into()),
        ..Filters::default()
    };
    let o = bulk_reject_stacked(&dir, &drive, &w, 100, false, &everything);
    assert_eq!((o.outcome.boxes, o.outcome.done_count), (1, 1));
    assert_eq!(o.overlaps_left, 1);
    assert_eq!(
        labels_of(&dir, &r),
        before[0],
        "another camera is untouched"
    );
    assert_eq!(
        labels_of(&dir, &u),
        before[2],
        "another camera is untouched"
    );
    // The rest.
    let o = bulk_reject_stacked(&dir, &all, &w, 100, false, &everything);
    assert_eq!(
        (o.outcome.eligible, o.outcome.boxes, o.outcome.done_count),
        (2, 2, 2)
    );
    assert_eq!(o.overlaps_left, 2, "the same answer as the dry run");
    assert_eq!(o.overlaps_left_reviewed, dry.overlaps_left_reviewed);
    let lr = labels_of(&dir, &r);
    assert_eq!(lr.status, Status::Reviewed);
    assert_eq!(
        lr.reviewed_at.as_deref(),
        Some("2026-10-01T00:00:00Z"),
        "no re-save"
    );
    assert_eq!(lr.boxes[0], before[0].boxes[0], "the keeper is untouched");
    let dropped = &lr.boxes[1];
    assert_eq!(
        (
            dropped.state,
            dropped.reject_reason.clone(),
            dropped.reason.as_deref()
        ),
        (
            BoxState::Rejected,
            Some(RejectReason::Duplicate),
            Some(DUPLICATE_REASON)
        )
    );
    let lu = labels_of(&dir, &u);
    assert_eq!(lu.status, Status::Unreviewed);
    assert_eq!(lu.boxes[1].state, BoxState::Rejected);
    assert_eq!(
        labels_of(&dir, &n),
        before[3],
        "nested boxes are a reviewer's"
    );
    // A second run finds nothing and writes nothing.
    let settled: Vec<LabelFile> = [&r, &other, &u, &n]
        .iter()
        .map(|f| labels_of(&dir, f))
        .collect();
    let again = bulk_reject_stacked(&dir, &all, &w, 100, false, &everything);
    assert_eq!(
        (
            again.outcome.eligible,
            again.outcome.boxes,
            again.outcome.done_count
        ),
        (0, 0, 0)
    );
    assert_eq!(again.overlaps_left, 2);
    let now: Vec<LabelFile> = [&r, &other, &u, &n]
        .iter()
        .map(|f| labels_of(&dir, f))
        .collect();
    assert_eq!(now, settled);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_restored_frame_is_checked_again_only_if_it_was_before() {
    let root = std::env::temp_dir().join(format!("bop-restore-{}", uuid::Uuid::new_v4()));
    let dir = root.as_path();
    let (a, near) = ([0.0, 0.0, 40.0, 40.0], [0.0, 0.0, 40.0, 38.0]);
    let cars = || vec![car_at(a, 0.9), car_at(near, 0.4)];
    let kept = reopened(dir, "a", cars());
    let open = reopened(dir, "b", cars());
    let frame = Frame::resolve(dir, &kept).unwrap();
    let mut l = labels_of(dir, &kept);
    l.checked_before_reopen = true;
    super::super::write(&frame.labels, &l).unwrap();

    let all = Filters::default();
    let cl = classes();
    let w = wanted(&cl, &[]);
    // While the rerun has it open, the reviewer's check still holds the bulk back.
    let o = bulk_reject_stacked(dir, &all, &w, 100, true, &|_| true);
    assert_eq!(o.outcome.eligible, 1, "only the frame nobody checked");
    assert_eq!(o.outcome.done, vec![open.clone()]);

    let o = bulk_restore_reopened(dir, &all, 500, false, &|_| true);
    assert_eq!(o.done_count, 2);
    let l = labels_of(dir, &kept);
    assert!(l.overlaps_checked && !l.checked_before_reopen, "{l:?}");
    let l = labels_of(dir, &open);
    assert!(!l.overlaps_checked && !l.checked_before_reopen, "{l:?}");

    let o = bulk_reject_stacked(dir, &all, &w, 100, false, &|_| true);
    assert_eq!(o.outcome.done_count, 1, "only the frame nobody checked");
    assert_eq!(labels_of(dir, &kept).boxes[1].state, BoxState::Accepted);
    assert_eq!(labels_of(dir, &open).boxes[1].state, BoxState::Rejected);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn accepting_a_repeat_only_frame_keeps_a_check_from_before_the_reopen() {
    let root = std::env::temp_dir().join(format!("bop-repeat-check-{}", uuid::Uuid::new_v4()));
    let dir = root.as_path();
    let (a, near) = ([0.0, 0.0, 40.0, 40.0], [0.0, 0.0, 40.0, 38.0]);
    let cars = || vec![car_at(a, 0.9), car_at(near, 0.4)];
    let kept = reopened(dir, "a", cars());
    let open = reopened(dir, "b", cars());
    for (rel, checked) in [(&kept, true), (&open, false)] {
        let frame = Frame::resolve(dir, rel).unwrap();
        let mut l = labels_of(dir, rel);
        l.repeat_spot = true;
        l.checked_before_reopen = checked;
        super::super::write(&frame.labels, &l).unwrap();
    }
    let all = Filters::default();
    let o = bulk_accept_repeats(dir, &all, &classes(), 100, "now", false, &|_| true);
    assert_eq!(o.done_count, 2);
    let l = labels_of(dir, &kept);
    assert_eq!(l.status, Status::Reviewed);
    assert!(l.overlaps_checked && !l.checked_before_reopen, "{l:?}");
    let l = labels_of(dir, &open);
    assert_eq!(l.status, Status::Reviewed);
    assert!(!l.overlaps_checked && !l.checked_before_reopen, "{l:?}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_limit_and_a_reviewers_check_hold_the_stacked_reject_back() {
    let dir = std::env::temp_dir().join(format!("bop-stacked-{}", uuid::Uuid::new_v4()));
    let (a, near) = ([0.0, 0.0, 40.0, 40.0], [0.0, 0.0, 40.0, 38.0]);
    let first = put_frame(&dir, "a", None, vec![car_at(a, 0.9), car_at(near, 0.4)]);
    let second = put_frame(&dir, "b", None, vec![car_at(a, 0.9), car_at(near, 0.4)]);
    let kept = put_frame(&dir, "c", None, vec![car_at(a, 0.9), car_at(near, 0.4)]);
    let skipped = put_frame(&dir, "d", None, vec![car_at(a, 0.9), car_at(near, 0.4)]);
    let frame = Frame::resolve(&dir, &kept).unwrap();
    let mut l = labels_of(&dir, &kept);
    l.status = Status::Reviewed;
    l.overlaps_checked = true;
    super::super::write(&frame.labels, &l).unwrap();
    let frame = Frame::resolve(&dir, &skipped).unwrap();
    let mut l = labels_of(&dir, &skipped);
    l.status = Status::Skipped;
    super::super::write(&frame.labels, &l).unwrap();
    let cl = classes();
    let w = wanted(&cl, &[]);
    let all = Filters::default();
    let o = bulk_reject_stacked(&dir, &all, &w, 1, false, &|_| true);
    assert_eq!(
        (o.outcome.eligible, o.outcome.done_count, o.overlaps_left),
        (2, 1, 0),
        "a checked frame and a skipped one are neither eligible nor left to look at"
    );
    assert_eq!(labels_of(&dir, &first).boxes[1].state, BoxState::Rejected);
    assert_eq!(labels_of(&dir, &second).boxes[1].state, BoxState::Accepted);
    assert_eq!(labels_of(&dir, &kept).boxes[1].state, BoxState::Accepted);
    assert_eq!(labels_of(&dir, &skipped).boxes[1].state, BoxState::Accepted);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_stacked_reject_invalidates_the_cameras_history() {
    use super::super::repeats::history;
    let dir = std::env::temp_dir().join(format!("bop-stacked-{}", uuid::Uuid::new_v4()));
    let (a, near) = ([0.0, 0.0, 40.0, 40.0], [0.0, 0.0, 40.0, 38.0]);
    put_frame(&dir, "a", None, vec![car_at(a, 0.9), car_at(near, 0.4)]);
    assert_eq!(history(&dir, "cam").decisions.len(), 2);
    let cl = classes();
    let o = bulk_reject_stacked(
        &dir,
        &Filters::default(),
        &wanted(&cl, &[]),
        10,
        false,
        &|_| true,
    );
    assert_eq!(o.outcome.done_count, 1);
    // Seen at once, and the duplicate is no decision on the spot.
    assert_eq!(history(&dir, "cam").decisions.len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_bulk_accept_rejects_pending_duplicates_and_keeps_explicit_accepts() {
    use super::super::RejectReason;
    let dir = std::env::temp_dir().join(format!("bop-stacked-{}", uuid::Uuid::new_v4()));
    let (a, near) = ([0.0, 0.0, 40.0, 40.0], [0.0, 0.0, 40.0, 38.0]);
    let pending = |bbox: [f32; 4], score: f32| {
        let mut b = auto_box("car", score, Triage::Accept);
        b.bbox = bbox;
        b
    };
    // Two proposals on one car, a far person; then an accepted box with a proposal on it.
    let mut person = auto_box("person", 0.9, Triage::Accept);
    person.bbox = [45.0, 2.0, 60.0, 40.0];
    let two = put_frame(
        &dir,
        "two",
        None,
        vec![pending(a, 0.6), pending(near, 0.8), person],
    );
    let mut explicit = pending(a, 0.5);
    explicit.state = BoxState::Accepted;
    let mut extra = pending(near, 0.9);
    extra.state = BoxState::Accepted;
    let decided = put_frame(
        &dir,
        "dec",
        None,
        vec![explicit.clone(), extra, pending(near, 0.95)],
    );
    let cl = vec!["person".to_string(), "car".to_string()];
    let filters = Filters {
        source: queue::QueueSource::All,
        ..Filters::default()
    };
    let o = bulk_accept(&dir, &filters, &cl, 10, "t", false, &|_| true);
    assert_eq!((o.done_count, o.failed_count), (2, 0), "{:?}", o.failed);
    assert_eq!(
        o.boxes, 2,
        "the car's best box and the person; no duplicate"
    );
    let f = labels_of(&dir, &two);
    assert_eq!(f.status, Status::Reviewed);
    assert!(f.bulk_accepted);
    let got: Vec<BoxState> = f.boxes.iter().map(|b| b.state).collect();
    assert_eq!(
        got,
        [BoxState::Rejected, BoxState::Accepted, BoxState::Accepted]
    );
    assert_eq!(f.boxes[0].reject_reason, Some(RejectReason::Duplicate));
    // Two explicit accepts stay: only a pending box is the rule's to reject.
    let f = labels_of(&dir, &decided);
    assert_eq!(
        f.boxes.iter().map(|b| b.state).collect::<Vec<_>>(),
        [BoxState::Accepted, BoxState::Accepted, BoxState::Rejected]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn outcome_lists_are_capped_and_counts_exact() {
    let mut o = BulkOutcome::default();
    for i in 0..(LISTED + 5) {
        o.done(&format!("f{i}"));
        o.failed(&format!("g{i}"), "x");
    }
    assert_eq!((o.done.len(), o.done_count), (LISTED, LISTED + 5));
    assert_eq!((o.failed.len(), o.failed_count), (LISTED, LISTED + 5));
    assert_eq!(o.failed[0], "g0: x");
}

#[test]
fn bulk_reject_and_accept_on_disk_with_a_scope() {
    let dir = std::env::temp_dir().join(format!("bop-bulk-{}", uuid::Uuid::new_v4()));
    let a = put_frame(
        &dir,
        "a",
        Some("import:x"),
        vec![
            auto_box("person", 0.9, Triage::Accept),
            auto_box("car", 0.1, Triage::Review),
            auto_box("car", 0.2, Triage::Review),
        ],
    );
    let b = put_frame(
        &dir,
        "b",
        Some("import:y"),
        vec![
            auto_box("person", 0.9, Triage::Accept),
            auto_box("car", 0.1, Triage::Review),
        ],
    );
    let filters = Filters {
        source: queue::QueueSource::All,
        ..Filters::default()
    };
    let all = |_: &str| true;
    let dry = bulk_reject_below(&dir, &filters, 0.3, 10, true, &all);
    assert_eq!((dry.eligible, dry.boxes, dry.done_count), (2, 3, 0));
    assert_eq!(
        dry.done,
        [b.clone(), a.clone()],
        "fewer flagged boxes first"
    );
    assert_eq!(labels_of(&dir, &a).boxes[1].state, BoxState::Pending, "dry");
    // Only the frames of `keep`.
    let only_a = |r: &str| r == a;
    let o = bulk_reject_below(&dir, &filters, 0.3, 10, false, &only_a);
    assert_eq!((o.eligible, o.boxes, o.done_count), (1, 2, 1));
    let la = labels_of(&dir, &a);
    assert_eq!(la.status, Status::Unreviewed);
    assert_eq!(
        la.boxes.iter().map(|b| b.state).collect::<Vec<_>>(),
        [BoxState::Pending, BoxState::Rejected, BoxState::Rejected]
    );
    assert_eq!(labels_of(&dir, &b).boxes[1].state, BoxState::Pending);
    // `a` is now settled by the triage; `b` is not.
    let classes = vec!["person".to_string(), "car".into()];
    let dry = bulk_accept(&dir, &filters, &classes, 10, "t", true, &all);
    assert_eq!((dry.eligible, dry.done.clone()), (1, vec![a.clone()]));
    let o = bulk_accept(
        &dir,
        &filters,
        &classes,
        10,
        "2026-10-26T00:00:00Z",
        false,
        &all,
    );
    assert_eq!(
        (o.eligible, o.done_count, o.boxes, o.failed_count),
        (1, 1, 1, 0)
    );
    let la = labels_of(&dir, &a);
    assert_eq!(la.status, Status::Reviewed);
    assert!(la.bulk_accepted);
    assert_eq!(la.boxes[0].state, BoxState::Accepted);
    assert!(
        !accept_one(&dir, &a, &classes, "t").unwrap(),
        "not eligible any more"
    );
    // Limit: one frame of two.
    let o = bulk_reject_below(&dir, &filters, 0.3, 1, false, &all);
    assert_eq!(
        (o.eligible, o.done_count),
        (1, 1),
        "a is reviewed: left alone"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bulk_unwanted_rejects_on_disk_and_counts_reviewed_frames() {
    let dir = std::env::temp_dir().join(format!("bop-bulk-{}", uuid::Uuid::new_v4()));
    let u = put_frame(
        &dir,
        "u",
        None,
        vec![
            auto_box("person", 0.9, Triage::Accept),
            auto_box("car", 0.9, Triage::Review),
            model_box("clock", Origin::Prediction),
        ],
    );
    let keep = put_frame(
        &dir,
        "k",
        None,
        vec![auto_box("person", 0.9, Triage::Review)],
    );
    let r = put_frame(&dir, "r", None, vec![]);
    let frame = Frame::resolve(&dir, &r).unwrap();
    let mut accepted = auto_box("car", 0.9, Triage::Accept);
    accepted.state = BoxState::Accepted;
    let mut person = auto_box("person", 0.9, Triage::Accept);
    person.state = BoxState::Accepted;
    super::super::write(
        &frame.labels,
        &LabelFile {
            status: Status::Reviewed,
            boxes: vec![person, accepted.clone(), accepted],
            ..LabelFile::default()
        },
    )
    .unwrap();
    let cl = vec!["person".to_string(), "car".into()];
    let hidden = vec!["car".to_string()];
    let w = wanted(&cl, &hidden);
    let dry = bulk_reject_unwanted(&dir, &w, Scope::Unreviewed, usize::MAX, true);
    assert_eq!((dry.eligible, dry.boxes, dry.done_count), (1, 2, 0));
    assert_eq!(
        reviewed_with_unwanted(&dir, &w),
        ReviewedUnwanted {
            frames: 1,
            boxes: 2,
            drawn: 0,
            classes: vec!["car".into()],
        }
    );
    let o = bulk_reject_unwanted(&dir, &w, Scope::Unreviewed, usize::MAX, false);
    assert_eq!((o.eligible, o.boxes, o.done_count), (1, 2, 1));
    assert_eq!(o.done, [u.as_str()]);
    let lu = labels_of(&dir, &u);
    assert_eq!(
        lu.boxes.iter().map(|b| b.state).collect::<Vec<_>>(),
        [BoxState::Pending, BoxState::Rejected, BoxState::Rejected]
    );
    assert!(
        auto_accept_eligible(&lu),
        "only the accept box is left pending"
    );
    assert_eq!(labels_of(&dir, &keep).boxes[0].state, BoxState::Pending);
    assert_eq!(labels_of(&dir, &r).boxes[1].state, BoxState::Accepted);
    // The reviewed frame, on request.
    let o = bulk_reject_unwanted(&dir, &w, Scope::Reviewed, usize::MAX, false);
    assert_eq!((o.eligible, o.boxes, o.done_count), (1, 2, 1));
    let lr = labels_of(&dir, &r);
    assert_eq!(lr.status, Status::Reviewed);
    assert_eq!(lr.training().count(), 1);
    assert_eq!(
        reviewed_with_unwanted(&dir, &w),
        ReviewedUnwanted::default()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn dismissed(label: &str) -> super::super::LabelBox {
    super::super::LabelBox {
        state: BoxState::Rejected,
        reason: Some(DISMISSED_REASON.into()),
        ..auto_box(label, 0.1, Triage::Review)
    }
}

#[test]
fn the_bulk_edits_leave_dismissed_boxes_as_they_are() {
    let wanted_list = ["car".to_string()];
    let wanted = Wanted {
        classes: &wanted_list,
        hidden: &[],
    };
    let mut f = LabelFile {
        boxes: vec![dismissed("car"), dismissed("dog"), dismissed("car")],
        ..LabelFile::default()
    };
    let before = f.clone();
    assert_eq!(reject_low(&mut f, 0.5), 0);
    assert_eq!(reject_other_class(&mut f, &wanted), (0, 0));
    assert_eq!(stacks::reject_stacked(&mut f, &wanted), 0, "not live");
    assert_eq!(f, before);
    assert_eq!(f.hard_negatives().count(), 0);
}

#[test]
fn no_bulk_save_passes_over_a_dismissed_box() {
    let dir = std::env::temp_dir().join(format!("bop-dismissed-{}", uuid::Uuid::new_v4()));
    let sure = auto_box("car", 0.9, Triage::Accept);
    let clean = put_frame(&dir, "a", None, vec![sure.clone()]);
    let held = put_frame(&dir, "b", None, vec![sure, dismissed("dog")]);
    let classes = ["car".to_string(), "dog".to_string()];
    let f = Filters {
        source: queue::QueueSource::All,
        ..Filters::default()
    };
    let o = bulk_accept(&dir, &f, &classes, 500, "t", false, &|_| true);
    assert_eq!((o.eligible, o.done_count), (1, 1));
    assert_eq!(labels_of(&dir, &clean).status, Status::Reviewed);
    assert_eq!(labels_of(&dir, &held).status, Status::Unreviewed);
    assert!(!accept_one(&dir, &held, &classes, "t").unwrap());
    // A repeat-only frame with one: not saved either.
    let mut l = labels_of(&dir, &held);
    l.repeat_spot = true;
    l.boxes[0].state = BoxState::Rejected;
    let frame = Frame::resolve(&dir, &held).unwrap();
    super::super::write(&frame.labels, &l).unwrap();
    let o = bulk_accept_repeats(&dir, &f, &classes, 500, "t", false, &|_| true);
    assert_eq!(o.eligible, 0);
    // Once a reviewer's decision clears the reason it is one.
    l.boxes[1].reason = None;
    super::super::write(&frame.labels, &l).unwrap();
    let o = bulk_accept_repeats(&dir, &f, &classes, 500, "t", false, &|_| true);
    assert_eq!(o.done_count, 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_bulk_accept_never_accepts_a_hidden_or_unlisted_box() {
    let dir = std::env::temp_dir().join(format!("bop-bulk-{}", uuid::Uuid::new_v4()));
    let classes = vec!["person".to_string(), "car".to_string(), "cat".to_string()];
    let hidden = vec!["cat".to_string()];
    // Far apart so that no box is a duplicate of another.
    let at = |label: &str, x: f32| {
        let mut b = auto_box(label, 0.9, Triage::Accept);
        b.bbox = [x, 2.0, x + 10.0, 40.0];
        b
    };
    let mixed = put_frame(
        &dir,
        "mixed",
        None,
        vec![at("person", 1.0), at("cat", 20.0), at("clock", 40.0)],
    );
    let only = put_frame(&dir, "only", None, vec![at("cat", 1.0)]);
    let filters = Filters {
        source: queue::QueueSource::All,
        wanted: Some((classes.clone(), hidden.clone())),
        ..Filters::default()
    };
    let o = bulk_accept(&dir, &filters, &classes, 10, "t", false, &|_| true);
    // Nothing wanted to accept: the frame waits for a reviewer, as it was.
    let f = labels_of(&dir, &only);
    assert_eq!(f.status, Status::Unreviewed);
    assert_eq!(f.boxes[0].state, BoxState::Pending);
    assert_eq!(o.done_count, 1, "{:?}", o.failed);
    assert_eq!(o.boxes, 1, "the person only");
    assert_eq!((o.left, o.failed_count), (1, 0), "{:?}", o.failed);
    let f = labels_of(&dir, &mixed);
    assert_eq!(f.status, Status::Reviewed);
    let got: Vec<(BoxState, Option<&str>)> = f
        .boxes
        .iter()
        .map(|b| (b.state, b.reason.as_deref()))
        .collect();
    assert_eq!(
        got,
        [
            (BoxState::Accepted, None),
            (BoxState::Rejected, Some(OTHER_CLASS_REASON)),
            (BoxState::Rejected, Some(OTHER_CLASS_REASON)),
        ]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn drawn_box(label: &str) -> super::super::LabelBox {
    super::super::LabelBox {
        source: Source::Human,
        state: BoxState::Added,
        score: None,
        auto: super::super::AutoInfo::default(),
        ..auto_box(label, 0.9, Triage::Accept)
    }
}

/// 0.3.1 audit D3: how many of the boxes a reviewed-frame reject takes were drawn by hand (a save
/// drops those), the same in the count before and in the write.
#[test]
fn the_reviewed_reject_counts_the_boxes_drawn_by_hand() {
    let accepted = |label: &str| super::super::LabelBox {
        state: BoxState::Accepted,
        ..auto_box(label, 0.9, Triage::Accept)
    };
    let cl = vec!["person".to_string(), "car".into()];
    let hidden = vec!["car".to_string()];
    let w = wanted(&cl, &hidden);
    // (boxes of the frame, boxes rejected, of those drawn)
    for (boxes, rejected, drawn) in [
        (
            vec![
                accepted("person"),
                accepted("car"),
                drawn_box("car"),
                drawn_box("person"),
            ],
            2,
            1,
        ),
        (vec![drawn_box("car"), drawn_box("car")], 2, 2),
        (vec![accepted("car")], 1, 0),
    ] {
        let dir = std::env::temp_dir().join(format!("bop-drawn-{}", uuid::Uuid::new_v4()));
        let rel = put_frame(&dir, "r", None, vec![]);
        let frame = Frame::resolve(&dir, &rel).unwrap();
        let kept = boxes.len();
        super::super::write(
            &frame.labels,
            &LabelFile {
                status: Status::Reviewed,
                boxes,
                ..LabelFile::default()
            },
        )
        .unwrap();
        let counted = reviewed_with_unwanted(&dir, &w);
        assert_eq!((counted.boxes, counted.drawn), (rejected, drawn));
        let dry = bulk_reject_unwanted(&dir, &w, Scope::Reviewed, usize::MAX, true);
        assert_eq!((dry.boxes, dry.drawn), (rejected, drawn));
        let o = bulk_reject_unwanted(&dir, &w, Scope::Reviewed, usize::MAX, false);
        assert_eq!((o.boxes, o.drawn, o.done_count), (rejected, drawn, 1));
        // The write keeps every box, rejected; the frame's next save drops the drawn ones.
        let f = labels_of(&dir, &rel);
        assert_eq!(f.boxes.len(), kept);
        let saved = super::super::normalize(f, &cl, 64, 48, "t").unwrap();
        assert_eq!(saved.boxes.len(), kept - drawn);
        // Past the limit nothing is counted as done.
        let o = bulk_reject_unwanted(&dir, &w, Scope::Reviewed, 0, false);
        assert_eq!((o.boxes, o.drawn), (0, 0));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Review round 1 of D3: a frame Accept auto does not accept is left as it is, as its question
/// says: nothing on it is counted, and its label file is not written.
#[test]
fn a_frame_with_only_unwanted_boxes_is_left_untouched_by_the_accept() {
    let dir = std::env::temp_dir().join(format!("bop-accept-left-{}", uuid::Uuid::new_v4()));
    let classes = vec!["car".to_string(), "cat".into()];
    let auto = |label: &str| vec![auto_box(label, 0.9, Triage::Accept)];
    put_frame(&dir, "a", None, auto("car"));
    let left = ["b", "c", "d"].map(|stem| {
        let rel = put_frame(&dir, stem, None, auto("cat"));
        let file = Frame::resolve(&dir, &rel).unwrap().labels;
        let bytes = std::fs::read(&file).unwrap();
        (file, bytes)
    });
    let filters = Filters {
        source: queue::QueueSource::All,
        wanted: Some((classes.clone(), vec!["cat".to_string()])),
        ..Filters::default()
    };
    let run = |dry: bool| bulk_accept(&dir, &filters, &classes, 10, "t", dry, &|_| true);
    let dry = run(true);
    assert_eq!((dry.would_accept, dry.boxes, dry.rejected), (1, 1, 0));
    let o = run(false);
    assert_eq!((o.done_count, o.boxes, o.rejected), (1, 1, 0));
    // One count, not a list of errors.
    assert_eq!(
        (dry.left, o.left, o.failed_count),
        (3, 3, 0),
        "{:?}",
        o.failed
    );
    for (file, bytes) in &left {
        assert_eq!(&std::fs::read(file).unwrap(), bytes, "{}", file.display());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// D3: the accept's dry run counts the boxes by the code that accepts: frames within the limit
/// only, a frame that would fail not among the accepted.
#[test]
fn the_accepts_dry_run_counts_what_the_run_then_does() {
    let dir = std::env::temp_dir().join(format!("bop-accept-{}", uuid::Uuid::new_v4()));
    let classes = vec!["person".to_string(), "car".into(), "cat".into()];
    let at = |label: &str, x: f32| {
        let mut b = auto_box(label, 0.9, Triage::Accept);
        b.bbox = [x, 2.0, x + 10.0, 40.0];
        b
    };
    let mut hint = model_box("person", Origin::Suppressed);
    hint.bbox = [48.0, 2.0, 58.0, 40.0];
    // Two accepted; a hidden class, a duplicate and an unconfirmed hint rejected.
    put_frame(
        &dir,
        "mixed",
        None,
        vec![
            at("person", 1.0),
            at("car", 20.0),
            at("car", 20.5),
            at("cat", 34.0),
            hint,
        ],
    );
    put_frame(&dir, "plain", None, vec![at("car", 1.0)]);
    // Nothing wanted to accept: not this action's, so nothing of it is counted or written.
    put_frame(&dir, "only", None, vec![at("cat", 1.0)]);
    // A box outside the frame: the save refuses it, so nothing of this frame is counted.
    put_frame(&dir, "bad", None, vec![at("car", 100.0)]);
    let filters = Filters {
        source: queue::QueueSource::All,
        wanted: Some((classes.clone(), vec!["cat".to_string()])),
        ..Filters::default()
    };
    let run =
        |limit: usize, dry: bool| bulk_accept(&dir, &filters, &classes, limit, "t", dry, &|_| true);
    let dry = run(10, true);
    assert_eq!(dry.eligible, 4);
    assert_eq!((dry.would_accept, dry.boxes, dry.rejected), (2, 3, 3));
    assert_eq!(dry.done_count, 0);
    // Within the limit only: frame by frame it adds up to what each run then does.
    assert_eq!(run(0, true).would_accept, 0);
    for limit in [1, 2, 10] {
        let dry = run(limit, true);
        let o = run(limit, false);
        assert_eq!(
            (o.done_count, o.boxes, o.rejected),
            (dry.would_accept, dry.boxes, dry.rejected),
            "{:?}",
            o.failed
        );
        assert_eq!(
            (o.left, o.failed_count, o.more),
            (dry.left, dry.failed_count, dry.more),
            "{limit}: {:?}",
            o.failed
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Task 3 of D3: a frame the accept leaves does not use up the limit, so such frames at the head
/// of the queue never block the ones behind them; `more` is only there when another run would
/// accept one.
#[test]
fn frames_with_nothing_to_accept_do_not_use_up_the_accepts_limit() {
    let dir = std::env::temp_dir().join(format!("bop-accept-limit-{}", uuid::Uuid::new_v4()));
    let classes = vec!["car".to_string(), "cat".into()];
    let filters = Filters {
        source: queue::QueueSource::All,
        wanted: Some((classes.clone(), vec!["cat".to_string()])),
        ..Filters::default()
    };
    let put = |stem: &str, label: &str, x: f32| {
        let mut b = auto_box(label, 0.9, Triage::Accept);
        b.bbox = [x, 2.0, x + 10.0, 40.0];
        put_frame(&dir, stem, None, vec![b])
    };
    let hidden = ["d", "e", "f"].map(|s| put(s, "cat", 1.0));
    let _ = ["g", "h", "i"].map(|s| put(s, "car", 1.0));
    let accept = Filters {
        auto: Some(AutoFilter::Accept),
        ..filters.clone()
    };
    let order: Vec<String> = queue::build(&dir, &accept)
        .items
        .into_iter()
        .map(|i| i.frame)
        .collect();
    assert_eq!(order.get(..3), Some(&hidden[..]), "{order:?}");
    let run = |dry: bool| bulk_accept(&dir, &filters, &classes, 2, "t", dry, &|_| true);
    // (eligible, accepted, left, more) of each run, its dry run first.
    for (eligible, accepted, more) in [(6, 2, 1), (4, 1, 0), (3, 0, 0)] {
        let dry = run(true);
        assert_eq!(
            (dry.eligible, dry.would_accept, dry.left, dry.more),
            (eligible, accepted, 3, more)
        );
        let o = run(false);
        assert_eq!(
            (o.eligible, o.done_count, o.left, o.more),
            (eligible, accepted, 3, more)
        );
        assert_eq!((dry.failed_count, o.failed_count), (0, 0), "{:?}", o.failed);
    }
    // A real error does use it up, and stays at the head: another run would stop there again.
    let _ = ["a", "b"].map(|s| put(s, "car", 100.0));
    put("c", "car", 1.0);
    for dry in [true, false] {
        let o = run(dry);
        assert_eq!(
            (o.failed_count, o.left, o.more),
            (2, 0, 0),
            "{:?}",
            o.failed
        );
        assert_eq!(o.would_accept + o.done_count, 0);
    }
    let _ = std::fs::remove_dir_all(&dir);
    // Frames that fail past the limit are what another run meets first: `more` only when it gets
    // by them. (x of the box: 100 is outside the frame; more after one run, accepted by the next.)
    for (xs, more, next) in [
        ([1.0, 100.0, 100.0, 1.0], 0, 0),
        ([1.0, 1.0, 100.0, 1.0], 1, 1),
    ] {
        for (stem, x) in ["a", "b", "c", "d"].into_iter().zip(xs) {
            put(stem, "car", x);
        }
        assert_eq!(run(true).more, more, "{xs:?}");
        assert_eq!(run(false).more, more, "{xs:?}");
        assert_eq!(run(false).done_count, next, "{xs:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// N90: a model's sliver at the picture's edge does not keep a frame from being accepted, and is not
/// counted. When slivers are all there is to accept, the frame fails: accepted without a box it would
/// be an example of nothing there.
#[test]
fn a_sliver_does_not_stop_an_accept_and_never_makes_an_empty_frame() {
    let dir = crate::test_dirs::TempDir::new("accept-sliver");
    let classes = vec!["car".to_string()];
    let sliver = || {
        let mut b = auto_box("car", 0.9, Triage::Accept);
        b.bbox = [63.5, 2.0, 70.0, 40.0];
        b
    };
    let good = put_frame(
        &dir,
        "a",
        None,
        vec![auto_box("car", 0.9, Triage::Accept), sliver()],
    );
    let only = put_frame(&dir, "b", None, vec![sliver()]);
    let filters = Filters {
        source: queue::QueueSource::All,
        ..Filters::default()
    };
    let run = |dry: bool| bulk_accept(&dir, &filters, &classes, 10, "t", dry, &|_| true);
    let dry = run(true);
    assert_eq!((dry.would_accept, dry.boxes, dry.failed_count), (1, 1, 1));
    let o = run(false);
    assert_eq!((o.done_count, o.boxes, o.failed_count), (1, 1, 1));
    let saved = labels_of(&dir, &good);
    assert_eq!((saved.status, saved.boxes.len()), (Status::Reviewed, 1));
    let left = labels_of(&dir, &only);
    assert_eq!((left.status, left.boxes.len()), (Status::Unreviewed, 1));
    // The same for a frame whose boxes spot edits settled.
    let settled = |boxes: Vec<super::super::LabelBox>| LabelFile {
        repeat_spot: true,
        boxes: boxes
            .into_iter()
            .map(|b| super::super::LabelBox {
                state: BoxState::Accepted,
                ..b
            })
            .collect(),
        ..LabelFile::default()
    };
    for (rel, f) in [
        (
            &good,
            settled(vec![auto_box("car", 0.9, Triage::Accept), sliver()]),
        ),
        (&only, settled(vec![sliver()])),
    ] {
        super::super::write(&Frame::resolve(&dir, rel).unwrap().labels, &f).unwrap();
    }
    let o = bulk_accept_repeats(&dir, &filters, &classes, 10, "t", false, &|_| true);
    assert_eq!((o.done_count, o.failed_count), (1, 1), "{:?}", o.failed);
    assert_eq!(labels_of(&dir, &only).status, Status::Unreviewed);
}

/// A frame of kind `i % KINDS` of a [`varied_folder`]: its sidecar's detections, and its label file
/// (None: never opened). Together the kinds hold something for every bulk edit, and something each of
/// them must leave alone.
fn varied(i: usize) -> (Vec<crate::collect::record::Det>, Option<LabelFile>) {
    let at = |label: &str, score: f32, triage: Triage, x: f32| {
        let mut b = auto_box(label, score, triage);
        b.bbox = [x, 2.0, x + 12.0, 40.0];
        b
    };
    let parked = || at("car", 0.6, Triage::Review, 2.0);
    let tiny = || {
        let mut b = at("person", 0.7, Triage::Review, 30.0);
        b.bbox = [30.0, 2.0, 31.0, 30.0];
        b
    };
    let decided = |mut b: super::super::LabelBox, state: BoxState| {
        b.state = state;
        b
    };
    let file = |boxes| LabelFile {
        boxes,
        ..LabelFile::default()
    };
    let past = Some("2026-10-01T00:00:00Z".to_string());
    let yes = Triage::Accept;
    let labels = match i % KINDS {
        0 => file(vec![at("car", 0.9, yes, 2.0), at("person", 0.8, yes, 40.0)]),
        1 => file(vec![
            at("car", 0.9, yes, 2.0),
            at("car", 0.85, yes, 2.5),
            at("cat", 0.9, yes, 40.0),
        ]),
        // Only an unwanted class to accept; a box outside the frame, which no save takes.
        2 => file(vec![at("cat", 0.9, yes, 2.0)]),
        3 => file(vec![at("car", 0.9, yes, 100.0)]),
        4 => file(vec![at("car", 0.1, Triage::Review, 20.0), parked()]),
        5 => file(vec![
            at("cat", 0.4, Triage::Review, 20.0),
            at("pottedplant", 0.5, Triage::Review, 40.0),
        ]),
        6 => file(vec![tiny(), parked()]),
        7 => {
            let mut b = decided(tiny(), BoxState::Rejected);
            b.reason = Some(SIZE_FLOOR_REASON.into());
            file(vec![b])
        }
        8 => LabelFile {
            repeat_spot: true,
            ..file(vec![decided(parked(), BoxState::Rejected)])
        },
        9 => LabelFile {
            repeat_spot: true,
            checked_before_reopen: true,
            ..file(vec![decided(
                at("car", 0.9, yes, 100.0),
                BoxState::Accepted,
            )])
        },
        10 => LabelFile {
            reviewed_at: past,
            disagreement: Some("re-label: 1 new box".into()),
            ..file(vec![decided(parked(), BoxState::Accepted)])
        },
        11 => LabelFile {
            status: Status::Reviewed,
            reviewed_at: past,
            ..file(vec![
                decided(at("cat", 0.9, yes, 2.0), BoxState::Accepted),
                drawn_box("cat"),
                decided(at("car", 0.9, yes, 30.0), BoxState::Accepted),
                decided(at("car", 0.8, yes, 30.5), BoxState::Accepted),
            ])
        },
        12 => LabelFile {
            status: Status::Skipped,
            ..file(vec![parked(), tiny()])
        },
        _ => {
            let det = |label: &str, bbox| crate::collect::record::Det {
                label: label.into(),
                score: 0.7,
                bbox,
            };
            let seen = vec![det("car", parked().bbox), det("person", tiny().bbox)];
            return (seen, None);
        }
    };
    (vec![], Some(labels))
}

const KINDS: usize = 14;

/// `n` [`varied`] frames of 64 x 48 (a few of 32 x 24) over scenes, cameras and days, all in the index
/// files and every third not in the review queue.
fn varied_folder(dir: &Path, n: usize) {
    use crate::collect::{layout, record};
    use std::io::Write as _;
    let mut index: std::collections::BTreeMap<std::path::PathBuf, Vec<u8>> = Default::default();
    let mut queued = Vec::new();
    for i in 0..n {
        // The kinds go through every folder.
        let at = i / KINDS + i % KINDS;
        let (scene, camera) = (["day", "ir"][at % 2], ["cam", "gate", "yard"][at % 3]);
        let date = format!("2026-10-{:02}", 20 + at % 5);
        let stem = format!("f{i:05}");
        let day = dir.join(scene).join(camera).join(&date);
        std::fs::create_dir_all(&day).unwrap();
        let (predictions, labels) = varied(i);
        let mut r = record::empty_record();
        r.id = stem.clone();
        r.scene = scene.into();
        r.camera = camera.into();
        // Ties too: the path orders those.
        r.timestamp = format!("{date}T{:02}:00:00.000Z", i % 24);
        (r.width, r.height) = if i % 40 == 6 { (32, 24) } else { (64, 48) };
        r.raw.clone_from(&predictions);
        r.predictions = predictions;
        std::fs::write(day.join(format!("{stem}.jpg")), b"x").unwrap();
        let sidecar = day.join(format!("{stem}.json"));
        std::fs::write(sidecar, serde_json::to_vec(&r).unwrap()).unwrap();
        if let Some(l) = labels {
            let path = day.join(format!("{stem}{}", super::super::LABELS_SUFFIX));
            super::super::write(&path, &l).unwrap();
        }
        let line = record::IndexLine {
            id: stem.clone(),
            timestamp: r.timestamp,
            scene: scene.into(),
            camera: camera.into(),
            model: String::new(),
            buckets: vec![],
            labels: vec![],
            bytes: 1,
        };
        let text = index.entry(day.join(layout::INDEX_FILE)).or_default();
        writeln!(text, "{}", serde_json::to_string(&line).unwrap()).unwrap();
        if i % 3 != 0 {
            queued.push(format!("{scene}/{camera}/{date}/{stem}.jpg"));
        }
    }
    for (path, text) in index {
        std::fs::write(path, text).unwrap();
    }
    layout::append_review(dir, &queued).unwrap();
}

/// The box edits: the frames the find lists are the queue's, in the queue's order (or that of the
/// folders), the limit takes the first of them, and a run without one changes what the dry run counted.
/// The two accepts, which save frames as reviewed, have tests of their own.
#[test]
fn the_box_edits_do_what_their_dry_run_counts_in_the_order_they_list() {
    use super::super::repeats::{REJECT_SPOT_IOU, Spot, Verdict};
    let dir = std::env::temp_dir().join(format!("bop-bulk-all-{}", uuid::Uuid::new_v4()));
    varied_folder(&dir, KINDS * 14);
    let classes = ["person", "car", "cat", "potted plant"].map(String::from);
    let hidden = ["cat".to_string()];
    let w = wanted(&classes, &hidden);
    let all = Filters {
        source: queue::QueueSource::All,
        wanted: Some((classes.to_vec(), hidden.to_vec())),
        ..Filters::default()
    };
    let floor = super::super::SizeFloor {
        px: 10.0,
        input: 384,
    };
    let spot = Spot {
        camera: "cam".into(),
        label: "car".into(),
        bbox: [2.0, 2.0, 14.0, 40.0],
        width: 64,
        height: 48,
        min_iou: REJECT_SPOT_IOU,
    };
    let any = |_: &str| true;
    let no = Verdict::Reject(None);
    let (dir, all, any) = (dir.as_path(), &all, &any);
    type Act<'a> = Box<dyn Fn(usize, bool) -> BulkOutcome + 'a>;
    let queued: [(&str, Act<'_>); 6] = [
        (
            "restore reopened",
            Box::new(|n, dry| bulk_restore_reopened(dir, all, n, dry, any)),
        ),
        (
            "restore small",
            Box::new(|n, dry| bulk_restore_small(dir, all, None, dry, n)),
        ),
        (
            "resolve small",
            Box::new(|n, dry| bulk_resolve_small(dir, all, floor, dry, n)),
        ),
        (
            "reject below",
            Box::new(|n, dry| bulk_reject_below(dir, all, 0.3, n, dry, any)),
        ),
        (
            "other class",
            Box::new(|n, dry| bulk_reject_other_class(dir, all, &w, n, dry, any)),
        ),
        (
            "spot",
            Box::new(|n, dry| bulk_spot(dir, all, &classes, &hidden, &spot, &no, n, dry, any)),
        ),
    ];
    let by_folder: [(&str, Act<'_>); 2] = [
        (
            "stacked",
            Box::new(|n, dry| bulk_reject_stacked(dir, all, &w, n, dry, any).outcome),
        ),
        (
            "reviewed",
            Box::new(|n, dry| bulk_reject_unwanted(dir, &w, Scope::Reviewed, n, dry)),
        ),
    ];
    let check = |name: &str, act: &Act<'_>, order: &dyn Fn() -> Vec<String>| {
        let order = order();
        let dry = act(3, true);
        assert!(dry.eligible > 4, "{name}: {}", dry.eligible);
        let listed: Vec<&String> = order.iter().filter(|r| dry.done.contains(r)).collect();
        assert_eq!(
            dry.done.iter().collect::<Vec<_>>(),
            listed,
            "{name}: the order"
        );
        let some = act(3, false);
        assert_eq!(
            (some.eligible, some.done_count),
            (dry.eligible, 3),
            "{name}"
        );
        assert_eq!(some.done, dry.done[..3], "{name}: the first ones");
        let rest = act(usize::MAX, false);
        assert_eq!(
            rest.done_count,
            dry.eligible - 3,
            "{name}: {:?}",
            rest.failed
        );
        assert_eq!(some.boxes + rest.boxes, dry.boxes, "{name}: as counted");
        assert_eq!(some.relabelled + rest.relabelled, dry.relabelled, "{name}");
        assert_eq!(some.drawn + rest.drawn, dry.drawn, "{name}");
        assert_eq!(act(usize::MAX, true).eligible, 0, "{name}: all done");
    };
    for (name, act) in &queued {
        check(name, act, &|| {
            let items = queue::build(dir, all).items;
            items.into_iter().map(|i| i.frame).collect()
        });
    }
    for (name, act) in &by_folder {
        check(name, act, &|| {
            let files = super::super::label_files(dir);
            files.into_iter().map(|(rel, _)| rel).collect()
        });
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// The accept of repeat-only frames saves the first `limit` of the queue's order and leaves the rest.
#[test]
fn accepting_repeats_takes_the_first_frames_of_the_queue_up_to_the_limit() {
    let dir = std::env::temp_dir().join(format!("bop-bulk-repeats-{}", uuid::Uuid::new_v4()));
    varied_folder(&dir, KINDS * 14);
    let filters = Filters {
        source: queue::QueueSource::All,
        ..Filters::default()
    };
    // Those with a rejected box: the box of the others is outside the frame, so their save is refused.
    let saves = |rel: &str| labels_of(&dir, rel).boxes[0].state == BoxState::Rejected;
    let waiting = || -> Vec<String> {
        let repeats = Filters {
            auto: Some(AutoFilter::Repeats),
            ..filters.clone()
        };
        let items = queue::build(&dir, &repeats).items;
        let rels = items.into_iter().map(|i| i.frame);
        rels.filter(|r| saves(r)).collect()
    };
    let order = waiting();
    assert!(order.len() > 6, "{}", order.len());
    let classes = classes();
    let o = bulk_accept_repeats(&dir, &filters, &classes, 3, "t", false, &saves);
    assert_eq!((o.eligible, o.failed_count), (order.len(), 0));
    assert_eq!((o.done_count, &o.done[..]), (3, &order[..3]));
    assert_eq!(waiting(), order[3..], "the rest waits, in its order");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The find only says where to look: a frame a person decided after it is edited as it is now, under
/// the write lock. `keep` runs between the find and the edits.
#[test]
fn a_frame_decided_after_the_find_is_left_as_it_is() {
    let dir = std::env::temp_dir().join(format!("bop-bulk-late-{}", uuid::Uuid::new_v4()));
    let low = || auto_box("car", 0.1, Triage::Review);
    let yes = || auto_box("car", 0.9, Triage::Accept);
    let [a, b] = ["a", "b"].map(|s| put_frame(&dir, s, None, vec![low(), low()]));
    let [c, d] = ["c", "d"].map(|s| put_frame(&dir, s, None, vec![yes()]));
    let filters = Filters::default();
    let review = |rel: &str| {
        mark_reviewed(&dir, rel, "2026-10-01T00:00:00Z");
        true
    };
    let one_box = |rel: &str| {
        let mut l = labels_of(&dir, rel);
        l.boxes.truncate(1);
        super::super::write(&Frame::resolve(&dir, rel).unwrap().labels, &l).unwrap();
        true
    };
    // Reviewed meanwhile: found, then passed over. With a box less: what is there now is counted.
    let o = bulk_reject_below(&dir, &filters, 0.3, 10, false, &|r| {
        if r == a { review(r) } else { one_box(r) }
    });
    assert_eq!((o.eligible, o.done_count, o.boxes), (2, 1, 1));
    assert_eq!(o.done, [b]);
    assert_eq!(labels_of(&dir, &a).boxes, [low(), low()]);
    let classes = ["car".to_string()];
    let o = bulk_accept(&dir, &filters, &classes, 10, "t", false, &|r| {
        r != c || review(r)
    });
    assert_eq!((o.eligible, o.done_count, o.left), (2, 1, 1));
    assert_eq!(o.done, [d]);
    assert!(!labels_of(&dir, &c).bulk_accepted);
    // A repeat-only frame with a new pending box is not saved, and named: it needs a look.
    let [e, f] = ["e", "f"].map(|s| {
        let mut rejected = low();
        rejected.state = BoxState::Rejected;
        let rel = put_frame(&dir, s, None, vec![rejected]);
        let l = LabelFile {
            repeat_spot: true,
            ..labels_of(&dir, &rel)
        };
        super::super::write(&Frame::resolve(&dir, &rel).unwrap().labels, &l).unwrap();
        rel
    });
    let mut new_box = labels_of(&dir, &e);
    new_box.boxes.push(yes());
    let o = bulk_accept_repeats(&dir, &filters, &classes, 10, "t", false, &|r| {
        if r == e {
            super::super::write(&Frame::resolve(&dir, r).unwrap().labels, &new_box).unwrap();
        }
        true
    });
    assert_eq!((o.eligible, o.done_count, o.failed_count), (2, 1, 1));
    assert_eq!(o.done, [f]);
    let why = "it changed since the list was built and needs a look; review it by hand";
    assert_eq!(o.failed, [format!("{e}: {why}")]);
    assert_eq!(labels_of(&dir, &e), new_box);
    std::fs::remove_dir_all(&dir).unwrap();
}
