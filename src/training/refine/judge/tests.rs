//! Tests of the judge ([`super`]) on synthetic boxes: each kind of suggestion, the size floor,
//! static spots, and the closer look at loose labels.

use super::*;
use crate::collect::labels::{AutoInfo, Origin, RejectReason, bulk};

fn classes() -> Vec<String> {
    ["person", "car", "truck", "dog"].map(String::from).to_vec()
}

fn many() -> BTreeMap<String, usize> {
    classes().into_iter().map(|c| (c, 500)).collect()
}

fn b(label: &str, bbox: [f32; 4], state: BoxState) -> LabelBox {
    LabelBox {
        label: label.into(),
        bbox,
        source: Source::Auto,
        score: Some(0.7),
        state,
        origin: None,
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: AutoInfo::default(),
    }
}

fn acc(label: &str, bbox: [f32; 4]) -> LabelBox {
    b(label, bbox, BoxState::Accepted)
}

/// An accepted `person` box a model called `pedestrian`: the class list's spelling, no relabel.
fn respelled(bbox: [f32; 4]) -> LabelBox {
    LabelBox {
        model_label: Some("pedestrian".into()),
        ..acc("person", bbox)
    }
}

fn det(label: &str, bbox: [f32; 4], score: f32) -> Det {
    Det {
        label: label.into(),
        score,
        bbox,
    }
}

fn reviewed(boxes: Vec<LabelBox>) -> LabelFile {
    LabelFile {
        status: Status::Reviewed,
        boxes,
        ..LabelFile::default()
    }
}

/// Judge `f` (640 x 480, input 640) with `dets`; with `counts` per class.
fn run_with(f: &LabelFile, dets: &[Det], counts: &BTreeMap<String, usize>) -> Judged {
    run_at(f, dets, counts, None)
}

/// [`run_with`] with the size floor `floor`.
fn run_at(
    f: &LabelFile,
    dets: &[Det],
    counts: &BTreeMap<String, usize>,
    floor: Option<SizeFloor>,
) -> Judged {
    let c = classes();
    let w = Wanted {
        classes: &c,
        hidden: &[],
    };
    let ctx = Context {
        model: None,
        wanted: &w,
        imgsz: 640,
        class_boxes: counts,
        run: "r1",
        spots: None,
        floor,
    };
    let j = judge(
        &FrameInput {
            file: f,
            width: 640,
            height: 480,
            dets,
            camera: "cam",
            day: "2026-10-01",
        },
        &ctx,
    );
    // Everything returned is live (rule 7), whatever the case.
    let mut probe = f.clone();
    probe.refine = j.suggestions.clone();
    assert_eq!(
        refine::live(&probe, Some(&w)).len(),
        j.suggestions.len(),
        "{j:?}"
    );
    assert!(j.suggestions.iter().all(|s| s.run == "r1"));
    j
}

fn run(f: &LabelFile, dets: &[Det]) -> Judged {
    run_with(f, dets, &many())
}

fn kinds(j: &Judged) -> Vec<Kind> {
    j.suggestions.iter().map(|s| s.kind).collect()
}

const CAR: [f32; 4] = [100.0, 100.0, 200.0, 180.0];
/// IoU with [`CAR`] about 0.92.
const NEAR: [f32; 4] = [102.0, 101.0, 201.0, 182.0];
const FAR: [f32; 4] = [400.0, 300.0, 460.0, 400.0];
/// IoU with [`CAR`] = 0.5 (a loose label of it).
const LOOSE: [f32; 4] = [100.0, 100.0, 300.0, 180.0];

/// Judge `f` with `dets` as a quick check's model `mine` that has `has` of [`classes`].
fn run_model(f: &LabelFile, dets: &[Det], has: &[&str]) -> Judged {
    let c = classes();
    let w = Wanted {
        classes: &c,
        hidden: &[],
    };
    let m = ModelJudge {
        name: "mine".into(),
        classes: has.iter().map(|s| s.to_string()).collect(),
    };
    let counts = many();
    let ctx = Context {
        model: Some(&m),
        wanted: &w,
        imgsz: 640,
        class_boxes: &counts,
        run: "q1",
        spots: None,
        floor: None,
    };
    judge(
        &FrameInput {
            file: f,
            width: 640,
            height: 480,
            dets,
            camera: "cam",
            day: "2026-10-01",
        },
        &ctx,
    )
}

#[test]
fn a_quick_checks_model_names_itself_and_says_nothing_of_classes_it_lacks() {
    // With every class: the same findings as a fold model, in the model's words.
    let f = reviewed(vec![acc("car", CAR), acc("person", FAR)]);
    let all = ["person", "car", "truck", "dog"];
    let j = run_model(&f, &[det("person", [10.0, 10.0, 60.0, 120.0], 0.9)], &all);
    assert_eq!(kinds(&j), [Kind::Add, Kind::Verify, Kind::Verify], "{j:?}");
    assert_eq!(
        j.suggestions[0].why,
        "mine (never trained on this frame) found a person here, score 0.90"
    );
    assert_eq!(
        j.suggestions[1].why,
        "mine (never trained on this frame) did not find this car"
    );
    assert!(j.suggestions.iter().all(|s| s.run == "q1"));
    assert_eq!(j.boxes.len(), 2);
    // A dog label the fold models would relabel as a person ...
    let dog = reviewed(vec![acc("dog", CAR)]);
    let person_on_it = [det("person", NEAR, 0.95)];
    let folds = run(&dog, &person_on_it);
    assert_eq!(kinds(&folds), [Kind::Relabel], "{folds:?}");
    // ... is no relabel for a model without dogs, nor an add of a person on top of it, nor a
    // verify (its silence on a dog is no miss), and not in the recall.
    let j = run_model(&dog, &person_on_it, &["person", "car", "truck"]);
    assert!(j.suggestions.is_empty(), "{j:?}");
    assert!(j.boxes.is_empty(), "{j:?}");
    let j = run_model(&dog, &[], &["person", "car", "truck"]);
    assert!(j.suggestions.is_empty(), "{j:?}");
    // Elsewhere on the frame its person is still an add.
    let j = run_model(
        &dog,
        &[det("person", FAR, 0.9)],
        &["person", "car", "truck"],
    );
    assert_eq!(kinds(&j), [Kind::Add], "{j:?}");
    // A model with dogs but no persons: the relabel needs the label's class only.
    let j = run_model(&dog, &person_on_it, &["dog"]);
    assert_eq!(kinds(&j), [Kind::Relabel], "{j:?}");
    assert!(
        j.suggestions[0]
            .why
            .starts_with("mine (never trained on this frame) sees a person here"),
        "{j:?}"
    );
}

#[test]
fn a_label_of_a_class_the_model_lacks_hides_only_a_detection_of_its_own_box() {
    // A model of person and car; the list also wants truck and dog.
    let has = ["person", "car"];
    let truck = [100.0, 50.0, 500.0, 400.0];
    // A person standing in front of the truck: wholly inside its box, IoU small.
    let person = [150.0, 150.0, 200.0, 300.0];
    assert!(iou(&truck, &person) < 0.1 && inside_share(&person, &truck) > 0.99);
    let f = reviewed(vec![acc("truck", truck)]);
    let j = run_model(&f, &[det("person", person, 0.9)], &has);
    assert_eq!(kinds(&j), [Kind::Add], "{j:?}");
    assert_eq!(j.suggestions[0].label.as_deref(), Some("person"));
    // The same for an unsure (ignore) region of such a class.
    let mut unsure = acc("truck", truck);
    unsure.difficult = true;
    let j = run_model(&reviewed(vec![unsure]), &[det("person", person, 0.9)], &has);
    assert_eq!(kinds(&j), [Kind::Add], "{j:?}");
    // A detection about a dog label's own box (the model, without dogs, calls it a person):
    // no add, on a label or an unsure region alike.
    let dog = [100.0, 50.0, 500.0, 400.0];
    let on_it = [110.0, 60.0, 500.0, 400.0];
    assert!(iou(&dog, &on_it) >= 0.9);
    let d = reviewed(vec![acc("dog", dog)]);
    let j = run_model(&d, &[det("person", on_it, 0.9)], &has);
    assert!(j.suggestions.is_empty(), "{j:?}");
    let mut unsure_dog = acc("dog", dog);
    unsure_dog.difficult = true;
    let j = run_model(
        &reviewed(vec![unsure_dog]),
        &[det("person", on_it, 0.9)],
        &has,
    );
    assert!(j.suggestions.is_empty(), "{j:?}");
    // Under the cut (although half of it and more lies inside the dog's box): another object.
    let part = [100.0, 50.0, 290.0, 400.0];
    assert!(iou(&dog, &part) < UNKNOWN_CLASS_COVER_IOU && covers(&dog, &part));
    let j = run_model(&d, &[det("person", part, 0.9)], &has);
    assert_eq!(kinds(&j), [Kind::Add], "{j:?}");
}

#[test]
fn a_good_match_gives_nothing_and_counts_as_found() {
    let f = reviewed(vec![acc("car", CAR)]);
    let j = run(&f, &[det("car", NEAR, 0.9)]);
    assert!(j.suggestions.is_empty(), "{j:?}");
    assert_eq!(j.loose, 0);
    assert_eq!(j.boxes.len(), 1);
    assert!(j.boxes[0].found);
    // A truck detection on a car box: one object, found too.
    let j = run(&f, &[det("truck", NEAR, 0.9)]);
    assert!(j.suggestions.is_empty() && j.boxes[0].found);
    // Below the production threshold but above the noise floor: not found, but no verify
    // either (the model saw it): MATCH_MIN_SCORE <= 0.2 < FOUND_SCORE.
    let j = run(&f, &[det("car", NEAR, 0.2)]);
    assert!(j.suggestions.is_empty() && !j.boxes[0].found);
}

#[test]
fn a_loose_label_is_loose_and_neither_an_add_nor_a_verify() {
    assert!((iou(&CAR, &LOOSE) - 0.5).abs() < 0.01);
    let wide = [100.0, 100.0, 350.0, 230.0];
    let v = iou(&wide, &CAR);
    assert!(v > LOOSE_IOU_MIN && v < VERIFY_IOU, "{v}");
    let f = reviewed(vec![acc("car", wide)]);
    let j = run(&f, &[det("car", CAR, 0.95)]);
    assert!(j.suggestions.is_empty(), "{j:?}");
    assert_eq!(j.loose, 1);
    // Between 0.3 and 0.75 too.
    let f = reviewed(vec![acc("car", LOOSE)]);
    let j = run(&f, &[det("car", CAR, 0.95)]);
    assert!(j.suggestions.is_empty(), "{j:?}");
    assert_eq!(j.loose, 1);
    // A reviewer's box is never loose.
    for edit in [
        |b: &mut LabelBox| b.source = Source::Human,
        |b: &mut LabelBox| b.orig_bbox = Some([0.0, 0.0, 9.0, 9.0]),
        |b: &mut LabelBox| b.model_label = Some("truck".into()),
    ] {
        let mut f = reviewed(vec![acc("car", LOOSE)]);
        edit(&mut f.boxes[0]);
        let j = run(&f, &[det("car", CAR, 0.95)]);
        assert_eq!((j.loose, j.suggestions.len()), (0, 0), "{f:?}");
    }
    // Another spelling of its class is nobody's edit.
    let j = run(
        &reviewed(vec![respelled(LOOSE)]),
        &[det("person", CAR, 0.95)],
    );
    assert_eq!(j.loose, 1);
}

#[test]
fn an_unmatched_confident_detection_is_an_add() {
    let f = reviewed(vec![acc("car", CAR)]);
    let j = run(&f, &[det("car", NEAR, 0.9), det("person", FAR, 0.82)]);
    assert_eq!(kinds(&j), [Kind::Add]);
    let s = &j.suggestions[0];
    assert_eq!(
        (s.bbox, s.label.as_deref(), s.score),
        (Some(FAR), Some("person"), Some(0.82))
    );
    assert_eq!(
        s.why,
        "a model that never saw this camera-day found a person here, score 0.82"
    );
    // Too weak, or of an unwanted class: nothing.
    let car = det("car", NEAR, 0.9);
    assert!(
        run(&f, &[car.clone(), det("person", FAR, 0.49)])
            .suggestions
            .is_empty()
    );
    assert!(
        run(&f, &[car, det("zebra", FAR, 0.99)])
            .suggestions
            .is_empty()
    );
    // A confirmed-empty frame can get one.
    let mut empty = reviewed(vec![]);
    empty.empty_confirmed = true;
    assert_eq!(kinds(&run(&empty, &[det("dog", FAR, 0.7)])), [Kind::Add]);
}

#[test]
fn an_add_is_not_proposed_where_a_box_or_a_judged_reject_is() {
    // Covered at IoU 0.3-0.5 by a pending box of its object (no training box to match).
    let half = [100.0, 100.0, 320.0, 180.0];
    let v = iou(&half, &CAR);
    assert!((0.3..0.5).contains(&v), "{v}");
    let pending = reviewed(vec![b("car", half, BoxState::Pending)]);
    assert!(
        run(&pending, &[det("car", CAR, 0.9)])
            .suggestions
            .is_empty()
    );
    // An ignore box: too small, or unsure.
    let small = LabelBox {
        reject_reason: Some(RejectReason::TooSmall),
        ..b("car", CAR, BoxState::Rejected)
    };
    assert!(
        run(&reviewed(vec![small]), &[det("car", NEAR, 0.9)])
            .suggestions
            .is_empty()
    );
    let unsure = LabelBox {
        difficult: true,
        ..acc("car", CAR)
    };
    let j = run(&reviewed(vec![unsure]), &[det("car", NEAR, 0.9)]);
    assert!(j.suggestions.is_empty() && j.boxes.is_empty(), "{j:?}");
    // A judged reject at the place.
    let fp = LabelBox {
        reject_reason: Some(RejectReason::FalsePositive),
        ..b("car", CAR, BoxState::Rejected)
    };
    assert!(
        run(&reviewed(vec![fp]), &[det("truck", NEAR, 0.9)])
            .suggestions
            .is_empty()
    );
    // An unjudged reject does not block: the add replaces it on accept.
    let low = LabelBox {
        reason: Some(bulk::LOW_SCORE_REASON.into()),
        ..b("car", CAR, BoxState::Rejected)
    };
    assert!(crate::collect::labels::unjudged_reject(&low));
    assert_eq!(
        kinds(&run(&reviewed(vec![low]), &[det("car", NEAR, 0.9)])),
        [Kind::Add]
    );
    let hint = LabelBox {
        source: Source::Model,
        origin: Some(Origin::BelowThreshold),
        ..b("car", CAR, BoxState::Rejected)
    };
    assert_eq!(
        kinds(&run(&reviewed(vec![hint]), &[det("car", NEAR, 0.9)])),
        [Kind::Add]
    );
    // A box of another object covers nothing.
    assert_eq!(
        kinds(&run(
            &reviewed(vec![acc("dog", CAR)]),
            &[det("car", NEAR, 0.6)]
        )),
        [Kind::Add, Kind::Verify]
    );
}

#[test]
fn small_detections_and_boxes_give_nothing() {
    // 640 x 480 at input 640: 9 px wide = 9 px at input.
    let tiny = [10.0, 10.0, 19.0, 60.0];
    assert!(short_px(&tiny, 640, 480, 640) < FLOOR_PX);
    let ok = [10.0, 10.0, 20.0, 60.0];
    assert!((short_px(&ok, 640, 480, 640) - 10.0).abs() < 1e-4);
    let f = reviewed(vec![]);
    assert!(run(&f, &[det("person", tiny, 0.99)]).suggestions.is_empty());
    assert_eq!(kinds(&run(&f, &[det("person", ok, 0.99)])), [Kind::Add]);
    // No detection on a tiny box: no verify, but it counts (not found) in the recall.
    let j = run(&reviewed(vec![acc("person", tiny)]), &[]);
    assert!(j.suggestions.is_empty());
    assert_eq!(j.boxes.len(), 1);
    assert!(!j.boxes[0].found);
    assert_eq!(
        kinds(&run(&reviewed(vec![acc("person", ok)]), &[])),
        [Kind::Verify]
    );
    // A frame of unknown size: no floor.
    assert_eq!(short_px(&tiny, 0, 480, 640), f32::INFINITY);
}

#[test]
fn the_configured_size_floor_is_the_one_rule_and_its_boxes_are_ignore_regions() {
    // At 384 a 14 px wide box of a 640 frame is 8.4 px: under a 10 px floor, though above
    // FLOOR_PX at the fold models' 640.
    let floor = Some(SizeFloor {
        px: 10.0,
        input: 384,
    });
    let small = [100.0, 100.0, 114.0, 200.0];
    let big = [300.0, 100.0, 340.0, 200.0];
    assert!(short_px(&small, 640, 480, 640) >= FLOOR_PX);
    assert!(under_floor(&small, 640, 480, floor));
    let many = many();
    // Without the floor: a verify on the small label, as before.
    let f = reviewed(vec![acc("person", small), acc("person", big)]);
    let j = run_with(&f, &[], &many);
    assert_eq!(kinds(&j), [Kind::Verify, Kind::Verify]);
    assert!(j.boxes.iter().all(|b| !b.under_floor));
    // With it: an ignore region, no verify; in the facts only for the size table.
    let j = run_at(&f, &[], &many, floor);
    assert_eq!(kinds(&j), [Kind::Verify]);
    assert_eq!(j.suggestions[0].target, Some(big));
    assert_eq!(
        j.boxes.iter().map(|b| b.under_floor).collect::<Vec<_>>(),
        [true, false]
    );
    // A detection under it is no add; one above it is.
    let empty = reviewed(vec![]);
    assert!(
        run_at(&empty, &[det("person", small, 0.99)], &many, floor)
            .suggestions
            .is_empty()
    );
    assert_eq!(
        kinds(&run_at(&empty, &[det("person", big, 0.99)], &many, floor)),
        [Kind::Add]
    );
    // The small label still covers its object: a larger detection on it adds nothing. At IoU
    // 0.58 that pair would be a loose label; an ignore region is never one.
    let on_it = [100.0, 100.0, 124.0, 200.0];
    assert!(!under_floor(&on_it, 640, 480, floor));
    let tiny_label = reviewed(vec![acc("person", small)]);
    let j = run_at(&tiny_label, &[det("person", on_it, 0.99)], &many, floor);
    assert!(j.suggestions.is_empty(), "{:?}", j.suggestions);
    assert_eq!(j.loose, 0, "an ignore region is never a loose label");
    assert_eq!(
        run_with(&tiny_label, &[det("person", on_it, 0.99)], &many).loose,
        1,
        "without the floor it is one"
    );
    // Nor does another object's detection on it relabel it.
    let car = run_at(&tiny_label, &[det("car", small, 0.95)], &many, floor);
    assert!(car.suggestions.is_empty(), "{:?}", car.suggestions);
    assert_eq!(
        kinds(&run_with(&tiny_label, &[det("car", small, 0.95)], &many)),
        [Kind::Relabel]
    );
    // A floor that is off is no floor: FLOOR_PX at the input again.
    let off = Some(SizeFloor {
        px: 0.0,
        input: 384,
    });
    assert_eq!(
        kinds(&run_at(&f, &[], &many, off)),
        [Kind::Verify, Kind::Verify]
    );
}

#[test]
fn a_permissive_floor_keeps_the_noise_rule_of_the_fold_models_input() {
    // 9 px wide on a 640 frame: 9 px at the fold models' 640, under FLOOR_PX, but over a
    // permissive floor of 8 px at 640.
    let permissive = Some(SizeFloor {
        px: 8.0,
        input: 640,
    });
    let thin = [100.0, 100.0, 109.0, 300.0];
    assert!(short_px(&thin, 640, 480, 640) < FLOOR_PX);
    assert!(!under_floor(&thin, 640, 480, permissive));
    let many = many();
    // A label no model found: no verify, with or without the floor.
    let f = reviewed(vec![acc("person", thin)]);
    assert!(run_with(&f, &[], &many).suggestions.is_empty());
    let j = run_at(&f, &[], &many, permissive);
    assert!(j.suggestions.is_empty(), "{:?}", j.suggestions);
    assert_eq!(
        j.boxes.iter().map(|b| b.under_floor).collect::<Vec<_>>(),
        [false],
        "not an ignore region: the floor alone decides that"
    );
    // A detection that thin: no add either.
    let empty = reviewed(vec![]);
    assert!(
        run_at(&empty, &[det("person", thin, 0.99)], &many, permissive)
            .suggestions
            .is_empty()
    );
}

#[test]
fn a_label_no_model_found_is_a_verify_unless_the_class_is_rare() {
    let f = reviewed(vec![acc("car", CAR)]);
    let j = run(&f, &[]);
    assert_eq!(kinds(&j), [Kind::Verify]);
    assert_eq!(j.suggestions[0].target, Some(CAR));
    assert_eq!(
        j.suggestions[0].why,
        "no model that never saw this camera-day found this car"
    );
    assert_eq!(j.suggestions[0].score, None);
    // A detection elsewhere, or of another object, does not find it.
    assert_eq!(
        kinds(&run(&f, &[det("car", FAR, 0.9)])),
        [Kind::Add, Kind::Verify]
    );
    // A faint same-object detection at IoU >= 0.3 does, from the noise floor on.
    assert!(
        run(&f, &[det("truck", NEAR, MATCH_MIN_SCORE)])
            .suggestions
            .is_empty()
    );
    // A rare class: no verify.
    let mut counts = many();
    counts.insert("car".into(), MIN_CLASS_BOXES - 1);
    assert!(run_with(&f, &[], &counts).suggestions.is_empty());
    counts.insert("car".into(), MIN_CLASS_BOXES);
    assert_eq!(kinds(&run_with(&f, &[], &counts)), [Kind::Verify]);
}

#[test]
fn detections_under_the_noise_floor_do_not_silence_a_verify() {
    // A training box with only a same-object detection on it, IoU about 0.92.
    assert!(iou(&CAR, &NEAR) > 0.9);
    let f = reviewed(vec![acc("car", CAR)]);
    let cases: [(f32, &[Kind]); 5] = [
        (0.05, &[Kind::Verify]),
        (0.10, &[Kind::Verify]),
        (0.149, &[Kind::Verify]),
        (MATCH_MIN_SCORE, &[]),
        (0.20, &[]),
    ];
    for (score, want) in cases {
        let j = run(&f, &[det("car", NEAR, score)]);
        assert_eq!(kinds(&j), want, "score {score}: {j:?}");
        // Not a pair below the floor, a good one above: never loose, never found at 0.3.
        assert_eq!(j.loose, 0, "score {score}");
        assert!(!j.boxes[0].found, "score {score}");
    }
    // A loose pair at IoU 0.2 with a confident detection that the label does not cover:
    // loose, and neither an add (the detection is the label's pair) nor a verify.
    let big = [100.0, 100.0, 300.0, 300.0];
    assert!((iou(&CAR, &big) - 0.2).abs() < 1e-6);
    assert!(!covers(&CAR, &big), "only the pairing keeps the add away");
    let j = run(&f, &[det("car", big, 0.6)]);
    assert!(j.suggestions.is_empty(), "{j:?}");
    assert_eq!(j.loose, 1);
    // The same detection under the floor is no pair: the label is a verify, and the
    // detection, too weak for an add, nothing.
    let j = run(&f, &[det("car", big, 0.1)]);
    assert_eq!(kinds(&j), [Kind::Verify]);
    assert_eq!(j.loose, 0);
}

#[test]
fn a_reviewers_boxes_get_nothing() {
    let other = det("dog", NEAR, 0.95);
    for (edit, why) in [
        (
            (|b: &mut LabelBox| {
                b.source = Source::Human;
                b.state = BoxState::Added;
            }) as fn(&mut LabelBox),
            "drawn",
        ),
        (
            |b: &mut LabelBox| b.orig_bbox = Some([1.0, 1.0, 50.0, 50.0]),
            "moved",
        ),
        (
            |b: &mut LabelBox| b.model_label = Some("truck".into()),
            "relabelled",
        ),
    ] {
        let mut f = reviewed(vec![acc("car", CAR)]);
        edit(&mut f.boxes[0]);
        let none = run(&f, &[]);
        let dog = run(&f, std::slice::from_ref(&other));
        match why {
            // Drawn: no verify, no relabel.
            "drawn" => {
                assert!(none.suggestions.is_empty(), "{why}");
                assert_eq!(kinds(&dog), [Kind::Add], "{why}: the dog is another object");
            }
            // Moved: no verify; another class is still a question.
            "moved" => {
                assert!(none.suggestions.is_empty(), "{why}");
                assert_eq!(kinds(&dog), [Kind::Relabel], "{why}");
            }
            // Relabelled: no relabel; a verify is still a question.
            _ => {
                assert_eq!(kinds(&none), [Kind::Verify], "{why}");
                assert_eq!(kinds(&dog), [Kind::Add, Kind::Verify], "{why}");
            }
        }
    }
    // Only spelled another way: no reviewer's box, so another class is a question.
    let f = reviewed(vec![respelled(CAR)]);
    assert_eq!(kinds(&run(&f, &[other])), [Kind::Relabel]);
}

#[test]
fn relabel_needs_a_confident_other_object_and_never_between_vehicles() {
    let f = reviewed(vec![acc("car", CAR)]);
    let j = run(&f, &[det("person", NEAR, 0.85)]);
    assert_eq!(kinds(&j), [Kind::Relabel], "no verify and no add beside it");
    let s = &j.suggestions[0];
    assert_eq!(
        (s.target, s.label.as_deref(), s.score),
        (Some(CAR), Some("person"), Some(0.85))
    );
    // Two vehicle classes are one object: a truck on a car is a match.
    assert!(run(&f, &[det("truck", NEAR, 0.99)]).suggestions.is_empty());
    let truck = reviewed(vec![acc("truck", CAR)]);
    assert!(
        run(&truck, &[det("car", NEAR, 0.99)])
            .suggestions
            .is_empty()
    );
    // Too weak or too far off: no relabel (then the box is a verify and the find an add).
    assert_eq!(
        kinds(&run(&f, &[det("person", NEAR, 0.79)])),
        [Kind::Add, Kind::Verify]
    );
    let off = [130.0, 100.0, 230.0, 180.0];
    assert!(iou(&off, &CAR) < RELABEL_IOU);
    assert_eq!(
        kinds(&run(&f, &[det("person", off, 0.95)])),
        [Kind::Add, Kind::Verify]
    );
    // The model also sees the car: no relabel; the person is then another object there.
    assert_eq!(
        kinds(&run(&f, &[det("person", NEAR, 0.95), det("car", CAR, 0.4)])),
        [Kind::Add]
    );
}

#[test]
fn unreviewed_and_skipped_frames_are_not_judged() {
    for status in [Status::Unreviewed, Status::Skipped] {
        let f = LabelFile {
            status,
            ..reviewed(vec![acc("car", CAR)])
        };
        let j = run(&f, &[det("person", FAR, 0.9)]);
        assert_eq!(j, Judged::default(), "{status:?}");
    }
}

#[test]
fn scores_and_boxes_out_of_range_are_clamped_so_a_save_accepts_them() {
    // 640 x 480: a box past the right and bottom edges, a score over 1.
    let f = reviewed(vec![]);
    let j = run(&f, &[det("person", [600.0, 400.0, 700.0, 520.0], 1.2)]);
    assert_eq!(kinds(&j), [Kind::Add]);
    let s = &j.suggestions[0];
    assert_eq!(s.bbox, Some([600.0, 400.0, 640.0, 480.0]));
    assert_eq!(s.score, Some(1.0));
    assert!(s.why.contains("score 1.00"), "{}", s.why);
    refine::check(&j.suggestions).unwrap();
    // A detection wholly outside the frame is no box once clamped: nothing.
    assert!(
        run(&f, &[det("person", [650.0, 10.0, 700.0, 90.0], 0.9)])
            .suggestions
            .is_empty()
    );
    // A frame of unknown size: the box as it came.
    let c = classes();
    let w = Wanted {
        classes: &c,
        hidden: &[],
    };
    let counts = many();
    let ctx = Context {
        model: None,
        wanted: &w,
        imgsz: 640,
        class_boxes: &counts,
        run: "r1",
        spots: None,
        floor: None,
    };
    let dets = [det("person", [600.0, 400.0, 700.0, 520.0], 0.9)];
    let j = judge(
        &FrameInput {
            file: &f,
            width: 0,
            height: 0,
            dets: &dets,
            camera: "cam",
            day: "2026-10-01",
        },
        &ctx,
    );
    assert_eq!(j.suggestions[0].bbox, Some([600.0, 400.0, 700.0, 520.0]));
}

#[test]
fn two_labels_at_one_place_each_get_their_own_suggestion() {
    // A car and a dog labelled with the very same box, no model finds either.
    let f = reviewed(vec![acc("car", CAR), acc("dog", CAR)]);
    let j = run(&f, &[]);
    assert_eq!(kinds(&j), [Kind::Verify, Kind::Verify]);
    let labels: Vec<Option<&str>> = j
        .suggestions
        .iter()
        .map(|s| s.target_label.as_deref())
        .collect();
    assert_eq!(labels, [Some("car"), Some("dog")]);
    // Written, both stay and name their own box.
    let mut g = f.clone();
    let a = refine::apply(
        &mut g,
        j.suggestions,
        &[Kind::Add, Kind::Verify, Kind::Relabel],
    );
    assert_eq!(a.written, 2);
    let c = classes();
    let w = Wanted {
        classes: &c,
        hidden: &[],
    };
    let targets: Vec<Option<usize>> = refine::live(&g, Some(&w))
        .iter()
        .map(|l| l.target)
        .collect();
    assert_eq!(targets, [Some(0), Some(1)]);
    // A relabel names its box too: a person seen on the dog's box only.
    let f = reviewed(vec![acc("dog", CAR)]);
    let j = run(&f, &[det("person", NEAR, 0.9)]);
    assert_eq!(kinds(&j), [Kind::Relabel]);
    assert_eq!(j.suggestions[0].target_label.as_deref(), Some("dog"));
}

#[test]
fn hidden_classes_are_not_judged() {
    let c = classes();
    let hidden = ["dog".to_string()];
    let w = Wanted {
        classes: &c,
        hidden: &hidden,
    };
    let counts = many();
    let ctx = Context {
        model: None,
        wanted: &w,
        imgsz: 640,
        class_boxes: &counts,
        run: "r1",
        spots: None,
        floor: None,
    };
    let f = reviewed(vec![acc("dog", CAR)]);
    let dets = [det("dog", FAR, 0.9)];
    let j = judge(
        &FrameInput {
            file: &f,
            width: 640,
            height: 480,
            dets: &dets,
            camera: "cam",
            day: "2026-10-01",
        },
        &ctx,
    );
    assert_eq!(j, Judged::default());
}

/// A spot table with a car labelled at [`CAR`] (of a 640 x 480 frame) on `frames` frames of
/// camera `cam`: `on_day` of them on 2026-10-01 (the judged frames' day), the others spread
/// over 2026-10-02 to -04.
fn car_spot(frames: usize, on_day: usize) -> statics::Table {
    let nb = statics::normalised(&CAR, 640, 480).unwrap();
    statics::Table::build((0..frames).map(|i| statics::Obs {
        camera: "cam".into(),
        frame: format!("cam/{i}"),
        day: if i < on_day {
            "2026-10-01".to_string()
        } else {
            format!("2026-10-0{}", i % 3 + 2)
        },
        scene: "day".into(),
        label: if i % 4 == 0 { "truck" } else { "car" }.into(),
        bbox: nb,
    }))
}

/// Judge `f` (640 x 480, camera `cam`, 2026-10-01) with `dets` and the spot table `spots`.
fn run_spots(f: &LabelFile, dets: &[Det], spots: &statics::Table) -> Judged {
    let c = classes();
    let w = Wanted {
        classes: &c,
        hidden: &[],
    };
    let counts = many();
    let ctx = Context {
        model: None,
        wanted: &w,
        imgsz: 640,
        class_boxes: &counts,
        run: "r1",
        spots: Some(spots),
        floor: None,
    };
    let j = judge(
        &FrameInput {
            file: f,
            width: 640,
            height: 480,
            dets,
            camera: "cam",
            day: "2026-10-01",
        },
        &ctx,
    );
    let mut probe = f.clone();
    probe.refine = j.suggestions.clone();
    assert_eq!(refine::live(&probe, Some(&w)).len(), j.suggestions.len());
    refine::check(&j.suggestions).unwrap();
    j
}

#[test]
fn a_detection_at_a_static_spot_is_an_add_from_a_lower_score() {
    let table = car_spot(12, 0);
    let spot = &table.camera("cam")[0];
    assert!(spot.holds_without("2026-10-01"));
    let f = reviewed(vec![]);
    // 0.35 at the spot: an add with the spot's id and its own words.
    let j = run_spots(&f, &[det("car", NEAR, 0.35)], &table);
    assert_eq!(kinds(&j), [Kind::Add], "{j:?}");
    let s = &j.suggestions[0];
    assert_eq!(s.spot.as_deref(), Some(spot.id.as_str()));
    assert_eq!((s.label.as_deref(), s.score), (Some("car"), Some(0.35)));
    assert_eq!(
        s.why,
        "a car is labelled at this place on 12 other frames of this camera; a model that \
             never saw this camera-day found one here, score 0.35"
    );
    // Without the table, or under 0.3: nothing.
    assert!(run(&f, &[det("car", NEAR, 0.35)]).suggestions.is_empty());
    assert!(
        run_spots(&f, &[det("car", NEAR, ADD_SCORE_AT_SPOT - 0.01)], &table)
            .suggestions
            .is_empty()
    );
    // Elsewhere the cut-off stays 0.5.
    let elsewhere = [300.0, 300.0, 380.0, 360.0];
    assert!(
        run_spots(&f, &[det("car", elsewhere, 0.45)], &table)
            .suggestions
            .is_empty()
    );
    let j = run_spots(&f, &[det("car", elsewhere, 0.55)], &table);
    assert_eq!(kinds(&j), [Kind::Add]);
    assert_eq!(j.suggestions[0].spot, None);
    // A weak truck where the car is labelled: the spot's label.
    let j = run_spots(&f, &[det("truck", NEAR, 0.4)], &table);
    assert_eq!(j.suggestions[0].label.as_deref(), Some("car"));
    // A confident truck there is a truck (another vehicle parked at the car's place), and
    // says so; at exactly ADD_SCORE it is confident.
    for score in [ADD_SCORE, 0.8] {
        let j = run_spots(&f, &[det("truck", NEAR, score)], &table);
        let s = &j.suggestions[0];
        assert_eq!(s.label.as_deref(), Some("truck"), "{score}");
        assert_eq!(s.spot.as_deref(), Some(spot.id.as_str()));
        assert!(
            s.why.starts_with(
                "a car is labelled at this place on 12 other frames of this camera; a model \
                     that never saw this camera-day found a truck here, score"
            ),
            "{}",
            s.why
        );
    }
    // A strong find at the spot says so too, at the same strength as one elsewhere.
    let j = run_spots(&f, &[det("car", NEAR, 0.8)], &table);
    assert_eq!(j.suggestions[0].spot.as_deref(), Some(spot.id.as_str()));
    assert!(
        j.suggestions[0]
            .why
            .starts_with("a car is labelled at this place")
    );
    let plain = run(&f, &[det("car", NEAR, 0.8)]);
    assert_eq!(
        refine::strength(&j.suggestions[0]),
        refine::strength(&plain.suggestions[0])
    );
    // A person at the car's place is another object: no spot for it.
    assert!(
        run_spots(&reviewed(vec![]), &[det("person", NEAR, 0.4)], &table)
            .suggestions
            .is_empty()
    );
}

#[test]
fn a_person_labelled_at_one_place_lowers_no_cut_off() {
    // A person labelled at CAR's place on 12 frames of 3 days: no spot (people never park).
    let nb = statics::normalised(&CAR, 640, 480).unwrap();
    let persons = statics::Table::build((0..12).map(|i| statics::Obs {
        camera: "cam".into(),
        frame: format!("cam/{i}"),
        day: format!("2026-10-0{}", i % 3 + 2),
        scene: "day".into(),
        label: "person".into(),
        bbox: nb,
    }));
    assert!(persons.is_empty(), "{persons:?}");
    let f = reviewed(vec![]);
    assert!(
        run_spots(&f, &[det("person", NEAR, 0.35)], &persons)
            .suggestions
            .is_empty()
    );
    // From 0.5 it is an ordinary add, with no spot.
    let j = run_spots(&f, &[det("person", NEAR, 0.6)], &persons);
    assert_eq!(kinds(&j), [Kind::Add]);
    assert_eq!(j.suggestions[0].spot, None);
    // A person's training box is never counted at a spot, the car's still is.
    let j = run_spots(&reviewed(vec![acc("person", CAR)]), &[], &car_spot(12, 0));
    assert!(!j.boxes[0].at_spot);
    let j = run_spots(&reviewed(vec![acc("car", CAR)]), &[], &car_spot(12, 0));
    assert!(j.boxes[0].at_spot);
}

#[test]
fn the_add_rules_still_hold_at_a_spot() {
    let table = car_spot(12, 0);
    // Labelled: a match, no add.
    let f = reviewed(vec![acc("car", CAR)]);
    let j = run_spots(&f, &[det("car", NEAR, 0.35)], &table);
    assert!(j.suggestions.is_empty(), "{j:?}");
    assert!(j.boxes[0].at_spot);
    // A judged reject at the place blocks it.
    let fp = LabelBox {
        reject_reason: Some(RejectReason::FalsePositive),
        ..b("car", CAR, BoxState::Rejected)
    };
    assert!(
        run_spots(&reviewed(vec![fp]), &[det("car", NEAR, 0.35)], &table)
            .suggestions
            .is_empty()
    );
    // Too small at model input: nothing, wherever.
    let tiny = [100.0, 100.0, 108.0, 160.0];
    assert!(
        run_spots(&reviewed(vec![]), &[det("car", tiny, 0.9)], &table)
            .suggestions
            .is_empty()
    );
    // A box elsewhere is not at a spot.
    let j = run_spots(&reviewed(vec![acc("car", FAR)]), &[], &table);
    assert!(!j.boxes[0].at_spot);
}

#[test]
fn a_spot_made_by_the_frames_own_day_is_no_evidence() {
    // 12 frames, 9 of them of the judged frame's day: without that day 3 frames are left.
    let table = car_spot(12, 9);
    let spot = &table.camera("cam")[0];
    assert!(!spot.holds_without("2026-10-01"));
    let f = reviewed(vec![]);
    assert!(
        run_spots(&f, &[det("car", NEAR, 0.35)], &table)
            .suggestions
            .is_empty()
    );
    // A strong find is an ordinary add.
    let j = run_spots(&f, &[det("car", NEAR, 0.6)], &table);
    assert_eq!(kinds(&j), [Kind::Add]);
    assert_eq!(j.suggestions[0].spot, None);
    assert!(j.suggestions[0].why.starts_with("a model that never saw"));
    // Its training box there does not count as at a spot either.
    let j = run_spots(&reviewed(vec![acc("car", CAR)]), &[], &table);
    assert!(!j.boxes[0].at_spot);
    // Another camera has no spot.
    let c = classes();
    let w = Wanted {
        classes: &c,
        hidden: &[],
    };
    let counts = many();
    let ok = car_spot(12, 0);
    let ctx = Context {
        model: None,
        wanted: &w,
        imgsz: 640,
        class_boxes: &counts,
        run: "r1",
        spots: Some(&ok),
        floor: None,
    };
    let dets = [det("car", NEAR, 0.35)];
    let j = judge(
        &FrameInput {
            file: &f,
            width: 640,
            height: 480,
            dets: &dets,
            camera: "drive",
            day: "2026-10-01",
        },
        &ctx,
    );
    assert!(j.suggestions.is_empty());
}

// ---- the closer look (`tighten`)

fn zd(label: &str, bbox: [f32; 4], score: f64) -> ZoomDet {
    ZoomDet {
        label: label.into(),
        bbox: bbox.map(f64::from),
        score,
    }
}

/// [`tighten_verdict`] on `f` (640 x 480, input 640) for `c` with `zoom` (no crop place), under `floor`.
fn refit(
    f: &LabelFile,
    c: &Loose,
    zoom: &[ZoomDet],
    floor: Option<SizeFloor>,
) -> Option<Suggestion> {
    verdict(f, c, zoom, None, floor).ok()
}

/// [`tighten_verdict`] on `f` (640 x 480, input 640) for `c` with `zoom` cut from `place`.
fn verdict(
    f: &LabelFile,
    c: &Loose,
    zoom: &[ZoomDet],
    place: Option<CropPlace>,
    floor: Option<SizeFloor>,
) -> Result<Suggestion, NoTighten> {
    let cl = classes();
    let w = Wanted {
        classes: &cl,
        hidden: &[],
    };
    let counts = many();
    let ctx = Context {
        model: None,
        wanted: &w,
        imgsz: 640,
        class_boxes: &counts,
        run: "r1",
        spots: None,
        floor,
    };
    let s = tighten_verdict(
        &FrameInput {
            file: f,
            width: 640,
            height: 480,
            dets: &[],
            camera: "cam",
            day: "2026-10-01",
        },
        c,
        &Look {
            dets: zoom.to_vec(),
            place,
        },
        &ctx,
    );
    if let Ok(s) = &s {
        refine::check(std::slice::from_ref(s)).unwrap();
        assert_eq!(s.run, "r1");
    }
    s
}

/// The loose label [`LOOSE`] (a car) and the fold model's [`CAR`] at 0.9: IoU 0.5.
fn loose_car() -> (LabelFile, Loose) {
    let f = reviewed(vec![acc("car", LOOSE)]);
    let j = run(&f, &[det("car", CAR, 0.9)]);
    assert_eq!(j.loose, 1);
    assert_eq!(j.candidates.len(), 1, "{j:?}");
    (f, j.candidates[0].clone())
}

#[test]
fn a_loose_pair_with_a_confident_detection_is_a_candidate() {
    let (_, c) = loose_car();
    assert_eq!(
        c,
        Loose {
            target: LOOSE,
            target_label: "car".into(),
            class: "car".into(),
            det: CAR,
            det_score: 0.9,
        }
    );
    assert_eq!(c.union(), [100.0, 100.0, 300.0, 180.0]);
    // The fold model's score decides: at TIGHTEN_FOLD_SCORE yes, under it loose only.
    let f = reviewed(vec![acc("car", LOOSE)]);
    let j = run(&f, &[det("car", CAR, TIGHTEN_FOLD_SCORE)]);
    assert_eq!((j.loose, j.candidates.len()), (1, 1));
    let j = run(&f, &[det("car", CAR, 0.49)]);
    assert_eq!((j.loose, j.candidates.len()), (1, 0), "low fold score");
    // A truck detection of a car label is one object: its pair, kept with the label's class.
    let j = run(&f, &[det("truck", CAR, 0.9)]);
    assert_eq!(j.candidates[0].class, "car");
    // A good label is no candidate.
    let j = run(&reviewed(vec![acc("car", CAR)]), &[det("car", NEAR, 0.9)]);
    assert!(j.candidates.is_empty());
    // A reviewer's box is never one.
    for edit in [
        |b: &mut LabelBox| b.source = Source::Human,
        |b: &mut LabelBox| b.orig_bbox = Some([0.0, 0.0, 9.0, 9.0]),
        |b: &mut LabelBox| b.model_label = Some("truck".into()),
    ] {
        let mut f = reviewed(vec![acc("car", LOOSE)]);
        edit(&mut f.boxes[0]);
        let j = run(&f, &[det("car", CAR, 0.95)]);
        assert!(j.candidates.is_empty(), "{f:?}");
    }
    // Another spelling of its class makes none: a candidate, and the closer look may refit it.
    let f = reviewed(vec![respelled(LOOSE)]);
    let j = run(&f, &[det("person", CAR, 0.95)]);
    assert_eq!(j.candidates.len(), 1);
    let s = refit(&f, &j.candidates[0], &[zd("person", NEAR, 0.9)], None);
    assert_eq!(s.map(|s| s.kind), Some(Kind::Tighten));
    // An unreviewed frame has none.
    let mut f = reviewed(vec![acc("car", LOOSE)]);
    f.status = Status::Unreviewed;
    assert!(run(&f, &[det("car", CAR, 0.9)]).candidates.is_empty());
}

#[test]
fn a_small_label_an_ignore_region_or_a_class_rf_detr_cannot_see_is_no_candidate() {
    // Under FLOOR_PX at the fold models' input: loose, no candidate.
    let label = [100.0, 100.0, 109.0, 200.0];
    let d = [100.0, 100.0, 109.0, 150.0];
    assert!(short_px(&label, 640, 480, 640) < FLOOR_PX);
    let j = run(
        &reviewed(vec![acc("person", label)]),
        &[det("person", d, 0.9)],
    );
    assert_eq!((j.loose, j.candidates.len()), (1, 0));
    // Under the configured floor: an ignore region, not even loose.
    let floor = Some(SizeFloor {
        px: 10.0,
        input: 384,
    });
    let label = [100.0, 100.0, 114.0, 200.0];
    let d = [100.0, 100.0, 124.0, 200.0];
    let f = reviewed(vec![acc("person", label)]);
    let j = run_at(&f, &[det("person", d, 0.99)], &many(), floor);
    assert_eq!((j.loose, j.candidates.len()), (0, 0));
    assert_eq!(
        run_with(&f, &[det("person", d, 0.99)], &many())
            .candidates
            .len(),
        1
    );
    // A class outside RF-DETR L's label space: the closer look cannot see it.
    let cl: Vec<String> = ["van", "car"].map(String::from).to_vec();
    let w = Wanted {
        classes: &cl,
        hidden: &[],
    };
    let counts = many();
    let ctx = Context {
        model: None,
        wanted: &w,
        imgsz: 640,
        class_boxes: &counts,
        run: "r1",
        spots: None,
        floor: None,
    };
    let at = |label: &str| {
        let f = reviewed(vec![acc(label, LOOSE)]);
        let dets = [det(label, CAR, 0.9)];
        judge(
            &FrameInput {
                file: &f,
                width: 640,
                height: 480,
                dets: &dets,
                camera: "cam",
                day: "2026-10-01",
            },
            &ctx,
        )
    };
    assert!(coco_class("van").is_none());
    let van = at("van");
    assert_eq!((van.loose, van.candidates.len()), (1, 0));
    assert_eq!(at("car").candidates.len(), 1);
}

#[test]
fn two_looks_that_agree_propose_the_closer_looks_box() {
    let (f, c) = loose_car();
    let s = refit(&f, &c, &[zd("car", NEAR, 0.83)], None).unwrap();
    assert_eq!(s.kind, Kind::Tighten);
    assert_eq!(s.target, Some(LOOSE));
    assert_eq!(s.target_label.as_deref(), Some("car"));
    assert_eq!(s.bbox, Some(NEAR));
    assert_eq!(s.score, Some(0.83));
    assert_eq!(s.label, None);
    assert_eq!(
        s.why,
        "a model that never saw this camera-day (score 0.90) and a closer look by a larger \
             model (score 0.83) both put this car here; the label overlaps that box at IoU 0.48"
    );
    // A truck of the closer look is the car's box too; the best IoU to D wins, then the
    // higher score; an unwanted label of another object is no box of it. (`off` half outside
    // the label: one mostly inside it would be a second object the label spans.)
    let off = [140.0, 60.0, 240.0, 140.0];
    assert!(inside_share(&off, &LOOSE) < TIGHTEN_SPAN_INSIDE);
    let s = refit(
        &f,
        &c,
        &[
            zd("truck", off, 0.99),
            zd("person", CAR, 0.99),
            zd("car", NEAR, 0.6),
            zd("truck", NEAR, 0.7),
        ],
        None,
    )
    .unwrap();
    assert_eq!((s.bbox, s.score), (Some(NEAR), Some(0.7)));
    // A box past the frame's edge is clamped onto it.
    let (l2, d2) = ([0.0, 100.0, 300.0, 180.0], [0.0, 100.0, 190.0, 180.0]);
    let (wide, clamped) = ([-10.0, 100.0, 195.0, 180.0], [0.0, 100.0, 195.0, 180.0]);
    assert!(iou(&clamped, &d2) >= TIGHTEN_AGREE_IOU && iou(&clamped, &l2) < GOOD_IOU);
    let f2 = reviewed(vec![acc("car", l2)]);
    let c2 = Loose {
        target: l2,
        det: d2,
        ..c.clone()
    };
    let s = refit(&f2, &c2, &[zd("car", wide, 0.9)], None).unwrap();
    assert_eq!(s.bbox, Some(clamped));
}

#[test]
fn no_proposal_without_a_closer_look_that_agrees_with_the_fold_model() {
    let (f, c) = loose_car();
    // No detection, too weak, of another object.
    assert!(refit(&f, &c, &[], None).is_none());
    assert!(refit(&f, &c, &[zd("car", NEAR, 0.49)], None).is_none());
    assert!(refit(&f, &c, &[zd("person", NEAR, 0.95)], None).is_none());
    // One that disagrees with D: IoU under TIGHTEN_AGREE_IOU.
    let half = [150.0, 100.0, 250.0, 180.0];
    assert!(iou(&half, &CAR) < TIGHTEN_AGREE_IOU);
    assert!(refit(&f, &c, &[zd("car", half, 0.95)], None).is_none());
    // The constants are the overlap check's, the same model on the same crops.
    use crate::collect::labels::overlaps::{ZOOM_MATCH_IOU, ZOOM_SCORE};
    assert_eq!(f64::from(TIGHTEN_ZOOM_SCORE), ZOOM_SCORE);
    assert!((f64::from(TIGHTEN_AGREE_IOU) - ZOOM_MATCH_IOU).abs() < 1e-6);
}

#[test]
fn a_closer_look_that_agrees_with_the_label_says_the_label_was_fine() {
    let (f, c) = loose_car();
    // IoU 0.667 with D (agrees with the fold model) and 0.75 with L: the label is fine.
    let z = [100.0, 100.0, 250.0, 180.0];
    assert!(iou(&z, &CAR) >= TIGHTEN_AGREE_IOU);
    assert!((iou(&z, &LOOSE) - GOOD_IOU).abs() < 1e-6);
    assert!(refit(&f, &c, &[zd("car", z, 0.9)], None).is_none());
    // Just under GOOD_IOU: proposed.
    let z = [100.0, 100.0, 249.0, 180.0];
    assert!(iou(&z, &LOOSE) < GOOD_IOU);
    assert!(refit(&f, &c, &[zd("car", z, 0.9)], None).is_some());
}

#[test]
fn the_neighbours_box_is_not_proposed() {
    // A second car labelled where the closer look's box is: it fits that box better than the
    // loose label does, so the two looks found the neighbour.
    let neighbour = [101.0, 100.0, 203.0, 182.0];
    let (_, c) = loose_car();
    let f = reviewed(vec![acc("car", LOOSE), acc("car", neighbour)]);
    assert!(iou(&neighbour, &NEAR) > iou(&LOOSE, &NEAR));
    assert!(refit(&f, &c, &[zd("car", NEAR, 0.9)], None).is_none());
    // An unsure box there counts as the neighbour too; a rejected one or another object's
    // does not.
    let unsure = LabelBox {
        difficult: true,
        ..acc("truck", neighbour)
    };
    let f = reviewed(vec![acc("car", LOOSE), unsure]);
    assert!(refit(&f, &c, &[zd("car", NEAR, 0.9)], None).is_none());
    for other in [
        b("car", neighbour, BoxState::Rejected),
        acc("person", neighbour),
    ] {
        let f = reviewed(vec![acc("car", LOOSE), other]);
        assert!(refit(&f, &c, &[zd("car", NEAR, 0.9)], None).is_some());
    }
}

/// The candidate of a car label `l` the fold model found at `d` (score 0.9).
fn pair_of(l: [f32; 4], d: [f32; 4]) -> Loose {
    Loose {
        target: l,
        target_label: "car".into(),
        class: "car".into(),
        det: d,
        det_score: 0.9,
    }
}

#[test]
fn a_closer_look_that_finds_the_label_as_labelled_moves_no_label_to_another_object() {
    // Two overlapping parked cars, only car 1 labelled (correctly). The fold model misses car
    // 1 and finds car 2, which the one-to-one matching pairs with car 1's label as "loose".
    let car1 = CAR;
    let car2 = [150.0, 100.0, 250.0, 180.0];
    assert!((iou(&car1, &car2) - 1.0 / 3.0).abs() < 1e-4);
    let f = reviewed(vec![acc("car", car1)]);
    let j = run(&f, &[det("car", car2, 0.9)]);
    assert_eq!((j.loose, j.candidates.len()), (1, 1), "{j:?}");
    assert!(
        j.suggestions.is_empty(),
        "car 2's detection is the label's pair: no add"
    );
    let c = j.candidates[0].clone();
    assert_eq!(c, pair_of(car1, car2));
    // The closer look sees both: Z1 on the label, Z2 on car 2 (the best IoU to D, so `Z`).
    let z1 = [101.0, 100.0, 201.0, 181.0];
    let z2 = [151.0, 100.0, 251.0, 180.0];
    assert!(iou(&z1, &car1) >= GOOD_IOU && iou(&z2, &car2) >= TIGHTEN_AGREE_IOU);
    assert!(iou(&z2, &car1) < GOOD_IOU);
    let both = [zd("car", z2, 0.9), zd("car", z1, 0.8)];
    assert_eq!(
        verdict(&f, &c, &both, None, None).unwrap_err(),
        NoTighten::LabelFound
    );
    // A truck of the closer look on the label is the car found as labelled too; one under
    // TIGHTEN_ZOOM_SCORE is no box.
    let truck = [zd("car", z2, 0.9), zd("truck", z1, 0.6)];
    assert_eq!(
        verdict(&f, &c, &truck, None, None).unwrap_err(),
        NoTighten::LabelFound
    );
    let faint = [zd("car", z2, 0.9), zd("car", z1, 0.49)];
    assert!(verdict(&f, &c, &faint, None, None).is_ok());
    // Seeing car 2 alone, the closer look cannot tell (the limit of one crop's evidence).
    assert!(verdict(&f, &c, &both[..1], None, None).is_ok());
}

#[test]
fn a_label_around_two_objects_the_closer_look_tells_apart_is_not_moved_onto_one() {
    // One label drawn around two cars; the fold model finds car 2, the closer look both.
    let l = LOOSE;
    let car2 = [200.0, 100.0, 300.0, 180.0];
    assert!((iou(&l, &car2) - 0.5).abs() < 1e-6);
    let f = reviewed(vec![acc("car", l)]);
    let c = pair_of(l, car2);
    let z2 = [201.0, 100.0, 300.0, 181.0];
    let z1 = [100.0, 102.0, 195.0, 178.0];
    assert!(inside_share(&z1, &l) >= TIGHTEN_SPAN_INSIDE);
    assert!(iou(&z1, &l) < GOOD_IOU, "not the label found as labelled");
    let zoom = [zd("car", z2, 0.9), zd("car", z1, 0.85)];
    assert_eq!(
        verdict(&f, &c, &zoom, None, None).unwrap_err(),
        NoTighten::SpansTwo
    );
    // Car 1 mostly outside the label: not spanned.
    let out = [40.0, 102.0, 135.0, 178.0];
    assert!(inside_share(&out, &l) < TIGHTEN_SPAN_INSIDE);
    let s = verdict(
        &f,
        &c,
        &[zd("car", z2, 0.9), zd("car", out, 0.85)],
        None,
        None,
    )
    .unwrap();
    assert_eq!(s.bbox, Some(z2));
    // Car 1 labelled by a box of its own: the move leaves nothing unlabelled.
    let own = [100.0, 100.0, 196.0, 180.0];
    let f2 = reviewed(vec![acc("car", l), acc("car", own)]);
    assert!(verdict(&f2, &c, &zoom, None, None).is_ok());
    // A second box of Z's own object (a truck on the same car, or a part of it) is no second
    // object.
    for copy in [[200.0, 100.0, 299.0, 180.0], [230.0, 110.0, 290.0, 170.0]] {
        let zoom = [zd("car", z2, 0.9), zd("truck", copy, 0.8)];
        assert!(verdict(&f, &c, &zoom, None, None).is_ok(), "{copy:?}");
    }
    // Nor is one under TIGHTEN_ZOOM_SCORE, or of another object.
    for other in [zd("car", z1, 0.4), zd("person", z1, 0.95)] {
        let zoom = [zd("car", z2, 0.9), other];
        assert!(verdict(&f, &c, &zoom, None, None).is_ok());
    }
    // The share is the overlap check's nested share.
    assert_eq!(TIGHTEN_SPAN_INSIDE, stacks::NESTED_SHARE);
}

#[test]
fn a_box_the_crop_cut_off_is_not_proposed() {
    let (f, c) = loose_car();
    let place = |crop: [f64; 4], size: [u32; 2]| Some(CropPlace { crop, size });
    let zoom = [zd("car", NEAR, 0.9)];
    // The script's crop: the union [100, 100, 300, 180] padded by 20%.
    let ok = place([60.0, 84.0, 340.0, 196.0], [640, 480]);
    assert!(verdict(&f, &c, &zoom, ok, None).is_ok());
    // NEAR = [102, 101, 201, 182]: an edge within a pixel of a crop edge inside the frame is a
    // cut; a pixel and more away is not.
    let cases: [([f64; 4], bool); 6] = [
        ([101.0, 84.0, 340.0, 196.0], true),
        ([100.5, 84.0, 340.0, 196.0], false),
        ([60.0, 100.0, 340.0, 196.0], true),
        ([60.0, 84.0, 202.0, 196.0], true),
        ([60.0, 84.0, 340.0, 183.0], true),
        ([60.0, 84.0, 340.0, 183.5], false),
    ];
    for (crop, cut) in cases {
        let v = verdict(&f, &c, &zoom, place(crop, [640, 480]), None);
        assert_eq!(v.err(), cut.then_some(NoTighten::CropEdge), "{crop:?}");
    }
    // The crop's edge is the image's: no cut. A car at the frame's left edge, the crop from 0.
    let (l2, d2) = ([0.0, 100.0, 300.0, 180.0], [0.0, 100.0, 190.0, 180.0]);
    let f2 = reviewed(vec![acc("car", l2)]);
    let c2 = pair_of(l2, d2);
    let z = [zd("car", [0.0, 100.0, 195.0, 180.0], 0.9)];
    assert!(
        verdict(
            &f2,
            &c2,
            &z,
            place([0.0, 84.0, 360.0, 196.0], [640, 480]),
            None
        )
        .is_ok()
    );
    // Its right edge on the crop's: cut, unless the image ends there.
    let right = [0.0, 84.0, 195.0, 196.0];
    assert_eq!(
        verdict(&f2, &c2, &z, place(right, [640, 480]), None).unwrap_err(),
        NoTighten::CropEdge
    );
    assert!(verdict(&f2, &c2, &z, place(right, [195, 480]), None).is_ok());
}

#[test]
fn each_rule_says_why_it_proposes_nothing() {
    let (f, c) = loose_car();
    let why = |zoom: &[ZoomDet], f: &LabelFile| verdict(f, &c, zoom, None, None).unwrap_err();
    assert_eq!(why(&[], &f), NoTighten::NoAgree);
    assert_eq!(
        why(&[zd("car", [150.0, 100.0, 250.0, 180.0], 0.9)], &f),
        NoTighten::NoAgree
    );
    assert_eq!(
        why(&[zd("car", [100.0, 100.0, 250.0, 180.0], 0.9)], &f),
        NoTighten::LabelFine
    );
    let neighbour = reviewed(vec![
        acc("car", LOOSE),
        acc("car", [101.0, 100.0, 203.0, 182.0]),
    ]);
    assert_eq!(
        why(&[zd("car", NEAR, 0.9)], &neighbour),
        NoTighten::Neighbour
    );
    let mut drawn = f.clone();
    drawn.boxes[0].source = Source::Human;
    assert_eq!(why(&[zd("car", NEAR, 0.9)], &drawn), NoTighten::Other);
    let words: Vec<&str> = [
        NoTighten::NoAgree,
        NoTighten::LabelFine,
        NoTighten::LabelFound,
        NoTighten::SpansTwo,
        NoTighten::Small,
        NoTighten::CropEdge,
        NoTighten::Neighbour,
        NoTighten::Other,
    ]
    .map(NoTighten::as_str)
    .to_vec();
    assert_eq!(
        words,
        [
            "no_agree",
            "label_fine",
            "label_found",
            "spans_two",
            "small",
            "crop_edge",
            "neighbour",
            "other"
        ]
    );
}

#[test]
fn a_reviewers_box_a_changed_label_or_a_small_box_gets_no_proposal() {
    let (_, c) = loose_car();
    let z = [zd("car", NEAR, 0.9)];
    for edit in [
        |b: &mut LabelBox| b.source = Source::Human,
        |b: &mut LabelBox| b.orig_bbox = Some([0.0, 0.0, 9.0, 9.0]),
        |b: &mut LabelBox| b.model_label = Some("truck".into()),
        |b: &mut LabelBox| b.bbox = CAR,
        |b: &mut LabelBox| b.label = "dog".into(),
        |b: &mut LabelBox| b.difficult = true,
        |b: &mut LabelBox| b.state = BoxState::Rejected,
    ] {
        let mut f = reviewed(vec![acc("car", LOOSE)]);
        edit(&mut f.boxes[0]);
        assert!(refit(&f, &c, &z, None).is_none(), "{f:?}");
    }
    let mut f = reviewed(vec![acc("car", LOOSE)]);
    f.status = Status::Skipped;
    assert!(refit(&f, &c, &z, None).is_none());
    // The closer look's box under the floor: nothing. Here a thin person label, 30 px wide,
    // whose closer look is 14 px wide (8.4 px at 384, under a 10 px floor).
    let label = [100.0, 100.0, 130.0, 300.0];
    let d = [100.0, 100.0, 116.0, 300.0];
    let thin = [100.0, 100.0, 114.0, 300.0];
    let f = reviewed(vec![acc("person", label)]);
    let j = run(&f, &[det("person", d, 0.9)]);
    let c = j.candidates[0].clone();
    let z = [zd("person", thin, 0.9)];
    let floor = Some(SizeFloor {
        px: 10.0,
        input: 384,
    });
    assert!(refit(&f, &c, &z, None).is_some());
    assert!(refit(&f, &c, &z, floor).is_none());
    // A label that became too small under a floor set since is no candidate either.
    let small = [100.0, 100.0, 113.0, 300.0];
    let f = reviewed(vec![acc("person", small)]);
    let c = Loose { target: small, ..c };
    assert!(
        refit(
            &f,
            &c,
            &[zd("person", [100.0, 100.0, 140.0, 300.0], 0.9)],
            floor
        )
        .is_none()
    );
}
