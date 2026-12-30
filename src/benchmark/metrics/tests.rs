//! Tests of the detection accuracy ([`super`]): class names, matching, AP, recall by size, false
//! alerts and the threshold curve, on boxes worked out by hand and against brute force.

use super::*;

fn gt(label: &str, b: BBox) -> GtBox {
    GtBox {
        label: label.into(),
        bbox: b,
        ignore: false,
        crowd: false,
    }
}

fn p(label: &str, c: f32, b: BBox) -> PredBox {
    PredBox {
        label: label.into(),
        confidence: c,
        bbox: b,
        window: None,
    }
}

/// A COCO crowd region ignores a detection inside it by intersection over the detection's
/// area (pycocotools: `maskUtils.iou(d, g, iscrowd=[1])` = inter / area(d)), where IoU
/// with the large region would make it a false positive (BQ-06). Hand-computed values:
/// detection [10,10,50,90] (area 3200) inside region [0,0,200,100] (area 20000): IoU
/// 3200/20000 = 0.16, IoA 1.0; detection [180,0,240,100] (area 6000): intersection 2000,
/// IoA 1/3.
#[test]
fn crowd_regions_use_intersection_over_detection() {
    let region = [0.0, 0.0, 200.0, 100.0];
    let inside = [10.0, 10.0, 50.0, 90.0];
    let edge = [180.0, 0.0, 240.0, 100.0];
    assert!((iou(&inside, &region) - 0.16).abs() < 1e-6);
    assert!((ioa(&inside, &region) - 1.0).abs() < 1e-6);
    assert!((ioa(&edge, &region) - 1.0 / 3.0).abs() < 1e-6);
    assert_eq!(ioa(&[5.0, 5.0, 5.0, 9.0], &region), 0.0, "empty detection");
    let crowd = vec![GtBox {
        ignore: true,
        crowd: true,
        ..gt("person", region)
    }];
    let other = vec![GtBox {
        ignore: true,
        ..gt("person", region)
    }];
    let preds = [p("person", 0.9, inside), p("person", 0.8, edge)];
    // Crowd: the detection inside is ignored, the one mostly outside is a false positive.
    assert_eq!(match_image(&preds, &crowd, 0.5).pred, [None, Some(false)]);
    // A non-crowd ignore region keeps IoU: both are false positives.
    assert_eq!(
        match_image(&preds, &other, 0.5).pred,
        [Some(false), Some(false)]
    );
    // Several detections may fall in one crowd region (it is never "used up").
    let many = [
        p("person", 0.9, inside),
        p("person", 0.7, [60.0, 10.0, 90.0, 90.0]),
    ];
    assert_eq!(match_image(&many, &crowd, 0.5).pred, [None, None]);
    // A crowd box of another class does not apply.
    assert_eq!(
        match_image(&[p("car", 0.9, inside)], &crowd, 0.5).pred,
        [Some(false)]
    );
}

#[test]
fn canonical_labels_and_class_map() {
    assert_eq!(canonical_label(" Motorbike "), "motorcycle");
    assert_eq!(canonical_label("tvmonitor"), "tv");
    assert_eq!(canonical_label("aeroplane"), "airplane");
    assert_eq!(canonical_label("Car"), "car");
    // COCO-80 as this repo spells it (VOC style) maps onto the CCTV classes.
    let coco = ClassMap::for_model(&crate::model::classes::coco80());
    assert_eq!(coco.classes.len(), CCTV_CLASSES.len());
    assert_eq!(coco.gt_class("motorbike"), Some("motorcycle"));
    assert_eq!(coco.pred_class("motorcycle"), Some("motorcycle"));
    assert_eq!(coco.gt_class("umbrella"), None);
    // IPcam-general: person + vehicle (car/truck/bus).
    let ipcam = ClassMap::for_model(&["person".into(), "vehicle".into(), "unknown".into()]);
    assert_eq!(ipcam.classes, ["person", "vehicle"]);
    assert_eq!(ipcam.gt_class("truck"), Some("vehicle"));
    assert_eq!(ipcam.gt_class("motorcycle"), None);
    assert_eq!(ipcam.pred_class("unknown"), None);
    // A user-typed class (goal / search `classes`) names a scored class directly, through
    // an alias, or through the class its ground-truth label is scored as.
    assert_eq!(ipcam.scored_class("pedestrian").unwrap(), "person");
    assert_eq!(ipcam.scored_class(" Person ").unwrap(), "person");
    assert_eq!(ipcam.scored_class("truck").unwrap(), "vehicle");
    assert_eq!(ipcam.scored_class("cars"), None);
    assert_eq!(ipcam.scored_class("motorbike"), None);
    assert_eq!(coco.scored_class("motorbike").unwrap(), "motorcycle");
    let mapped = ipcam.map_gt(&[gt("bus", [0.0; 4]), gt("dog", [0.0; 4])]);
    assert_eq!(mapped.len(), 1);
    assert_eq!(mapped[0].label, "vehicle");
    // A model with exact classes and a group keeps the exact ones.
    let both = ClassMap::for_model(&["car".into(), "vehicle".into()]);
    assert_eq!(both.gt_class("car"), Some("car"));
    assert_eq!(both.gt_class("bus"), Some("vehicle"));
    // No scored classes (package model).
    assert!(ClassMap::for_model(&["package".into()]).is_empty());
    // MegaDetector: animal / person / vehicle. Every animal ground-truth box is `animal`
    // (COCO animals and camera-trap wildlife), car/truck/bus are `vehicle`; nothing is a
    // wildlife ignore region any more (the model is scored on those animals).
    let md = ClassMap::for_model(&["animal".into(), "person".into(), "vehicle".into()]);
    assert_eq!(md.classes, ["person", "vehicle", "animal"]);
    for l in [
        "dog",
        "cat",
        "bird",
        "horse",
        "Raccoon",
        "black bear",
        "red fox",
        "deer",
    ] {
        assert_eq!(md.gt_class(l), Some("animal"), "{l}");
        assert!(md.wildlife_ignore(l).is_empty(), "{l}");
    }
    assert_eq!(md.gt_class("car"), Some("vehicle"));
    assert_eq!(md.gt_class("bus"), Some("vehicle"));
    assert_eq!(md.gt_class("motorbike"), None);
    assert_eq!(md.gt_class("teddy bear"), None);
    assert_eq!(md.pred_class("animal"), Some("animal"));
    assert_eq!(
        md.restrict(&[
            "person".into(),
            "dog".into(),
            "cat".into(),
            "car".into(),
            "bicycle".into()
        ]),
        ["animal", "person", "vehicle"]
    );
    let mapped = md.map_gt(&[
        gt("raccoon", [0.0; 4]),
        GtBox {
            ignore: true,
            ..gt("opossum", [0.0; 4])
        },
        gt("umbrella", [0.0; 4]),
    ]);
    assert_eq!(mapped.len(), 2);
    assert!(mapped.iter().all(|g| g.label == "animal"));
    assert!(
        !mapped[0].ignore && mapped[1].ignore,
        "ignore regions stay ignore regions"
    );
    // A COCO model keeps its exact animal classes and the wildlife ignore regions.
    let coco = ClassMap::for_model(&crate::model::classes::coco80());
    assert_eq!(coco.gt_class("raccoon"), None);
    assert_eq!(
        coco.wildlife_ignore("raccoon"),
        ["dog", "cat", "bird", "horse"]
    );
    // A model with both `dog` and `animal` scores dogs as dogs.
    let both = ClassMap::for_model(&["dog".into(), "animal".into()]);
    assert_eq!(both.gt_class("dog"), Some("dog"));
    assert_eq!(both.gt_class("cat"), Some("animal"));
    // ipcam-bird: species labels count as bird; a squirrel does not.
    let birds = ClassMap::for_model(&[
        "Blue Jay".into(),
        "Eastern Screech-Owl".into(),
        "House Finch Female".into(),
        "Purple Squirrel".into(),
    ]);
    assert_eq!(birds.classes, ["bird"]);
    assert_eq!(birds.pred_class("Blue Jay"), Some("bird"));
    assert_eq!(birds.pred_class("Eastern Screech-Owl"), Some("bird"));
    assert_eq!(birds.pred_class("Purple Squirrel"), None);
    assert_eq!(birds.gt_class("bird"), Some("bird"));
}

#[test]
fn iou_and_buckets() {
    let a = [0.0, 0.0, 10.0, 10.0];
    assert_eq!(iou(&a, &a), 1.0);
    assert!((iou(&a, &[5.0, 0.0, 15.0, 10.0]) - 1.0 / 3.0).abs() < 1e-6);
    assert_eq!(size_bucket(&[0.0, 0.0, 31.0, 31.0]), "small");
    assert_eq!(size_bucket(&[0.0, 0.0, 32.0, 32.0]), "medium");
    assert_eq!(size_bucket(&[0.0, 0.0, 96.0, 96.0]), "large");
}

#[test]
fn greedy_matching_by_confidence() {
    let g = vec![gt("car", [0.0, 0.0, 100.0, 100.0])];
    // Two detections on one object: the more confident one is the TP even though the other
    // overlaps better.
    let preds = vec![
        p("car", 0.6, [0.0, 0.0, 100.0, 100.0]),
        p("car", 0.9, [10.0, 0.0, 100.0, 100.0]),
    ];
    let m = match_image(&preds, &g, 0.5);
    assert_eq!(m.pred, [Some(false), Some(true)]);
    assert_eq!(m.gt_matched, [true]);
    // A detection takes the best-IoU unmatched box.
    let g2 = vec![
        gt("car", [0.0, 0.0, 100.0, 100.0]),
        gt("car", [20.0, 0.0, 120.0, 100.0]),
    ];
    let m = match_image(&[p("car", 0.9, [18.0, 0.0, 118.0, 100.0])], &g2, 0.5);
    assert_eq!(m.gt_matched, [false, true]);
    // Wrong class never matches.
    let m = match_image(&[p("dog", 0.9, [0.0, 0.0, 100.0, 100.0])], &g, 0.5);
    assert_eq!(m.pred, [Some(false)]);
    // Inside an ignored region: neither TP nor FP; the region is no miss.
    let ig = vec![GtBox {
        ignore: true,
        ..gt("person", [0.0, 0.0, 100.0, 100.0])
    }];
    let m = match_image(&[p("person", 0.9, [5.0, 5.0, 95.0, 95.0])], &ig, 0.5);
    assert_eq!(m.pred, [None]);
    let (c, _, _) = image_counts(
        &EvalImage {
            gt: ig,
            preds: vec![],
            annotated: None,
        },
        0.5,
    );
    assert_eq!(c, Counts::default());
}

#[test]
fn supported_classes_and_fallback() {
    assert_eq!(supported(&[30, 25, 2, 0], 20), (vec![0, 1], false));
    assert_eq!(supported(&[19, 20, 21], 20), (vec![1, 2], false));
    assert_eq!(supported(&[7, 0, 1], 20), (vec![0, 2], true));
    assert_eq!(supported(&[0, 0], 20), (vec![], true));
    let (b, idx) = ApBasis::of(&["person", "car", "dog"], &[25, 30, 2]);
    assert_eq!(idx, vec![0, 1]);
    assert_eq!(b.classes, vec!["person", "car"]);
    assert!(!b.fell_back);
    assert_eq!(b.min_gt, MIN_CLASS_GT);
}

#[test]
fn ap_known_values() {
    // Perfect ranking: AP 1.
    let mut s = vec![(0.9, true), (0.8, true)];
    assert!((average_precision(&mut s, 2).unwrap() - 1.0).abs() < 1e-12);
    // TP, FP, TP with 2 GT: recall 0.5 at precision 1, recall 1 at precision 2/3.
    // 51 points (r = 0..0.5) at 1, 50 points (0.51..1) at 2/3.
    let mut s = vec![(0.9, true), (0.8, false), (0.7, true)];
    let want = (51.0 + 50.0 * 2.0 / 3.0) / 101.0;
    assert!((average_precision(&mut s, 2).unwrap() - want).abs() < 1e-12);
    // FP first: the envelope lifts precision at low recall to the later 2/3 and 1/2.
    // Order: FP (p 0), TP (r .5, p .5), TP (r 1, p 2/3) -> envelope 2/3 everywhere.
    let mut s = vec![(0.9, false), (0.8, true), (0.7, true)];
    assert!((average_precision(&mut s, 2).unwrap() - 2.0 / 3.0).abs() < 1e-12);
    // Half the objects never found: recall points above 0.5 score 0.
    let mut s = vec![(0.9, true)];
    assert!((average_precision(&mut s, 2).unwrap() - 51.0 / 101.0).abs() < 1e-12);
    assert_eq!(average_precision(&mut [], 0), None);
    assert_eq!(average_precision(&mut [], 3), Some(0.0));
}

/// `class_recall` counts like `evaluate`: the same gt and recall per class, integer misses,
/// classes without ground truth left out, an ignore region never a miss.
#[test]
fn class_recall_equals_evaluate() {
    let mut region = gt("cat", [700.0, 0.0, 800.0, 100.0]);
    region.ignore = true;
    let images = vec![
        EvalImage {
            gt: vec![
                gt("person", [0.0, 0.0, 100.0, 200.0]),
                gt("person", [200.0, 0.0, 300.0, 200.0]), // missed (only a 0.3 match)
                gt("raccoon", [400.0, 400.0, 460.0, 440.0]),
                region,
            ],
            preds: vec![
                p("person", 0.9, [2.0, 2.0, 100.0, 200.0]),
                p("person", 0.3, [200.0, 0.0, 300.0, 200.0]),
                p("raccoon", 0.6, [400.0, 400.0, 460.0, 440.0]),
                p("car", 0.9, [0.0, 500.0, 50.0, 550.0]), // FP of a class without gt
            ],
            annotated: None,
        },
        EvalImage {
            gt: vec![gt("raccoon", [0.0, 0.0, 50.0, 50.0])], // missed
            preds: vec![],
            annotated: None,
        },
    ];
    let classes: Vec<String> = ["person", "raccoon", "car", "cat"]
        .map(String::from)
        .to_vec();
    let r = class_recall(&images, &classes, 0.5);
    let s = evaluate(&images, &classes, 0.5);
    let expect: Vec<(String, usize, Option<f64>)> = s
        .per_class
        .iter()
        .filter(|c| c.gt > 0)
        .map(|c| (c.class.clone(), c.gt, c.recall))
        .collect();
    let got: Vec<(String, usize, Option<f64>)> = r
        .iter()
        .map(|c| (c.class.clone(), c.gt, c.recall()))
        .collect();
    assert_eq!(got, expect);
    assert_eq!(
        r,
        vec![
            ClassRecall::new("person", 2, 1),
            ClassRecall::new("raccoon", 2, 1)
        ]
    );
    assert_eq!(r[0].recall(), Some(0.5));
    // The recall is not written; JSON of the first version, which had it, still parses.
    assert_eq!(
        serde_json::to_string(&r[0]).unwrap(),
        r#"{"class":"person","gt":2,"missed":1}"#
    );
    let c: ClassRecall =
        serde_json::from_str(r#"{"class":"fox","gt":3,"missed":1,"recall":0.667}"#).unwrap();
    assert_eq!(c, ClassRecall::new("fox", 3, 1));
    assert_eq!(ClassRecall::new("fox", 2, 5).missed, 2);
    assert_eq!(ClassRecall::new("fox", 0, 0).recall(), None);
}

#[test]
fn evaluate_counts_ap_and_sizes() {
    let images = vec![
        EvalImage {
            gt: vec![
                gt("person", [0.0, 0.0, 100.0, 200.0]),
                gt("car", [300.0, 300.0, 320.0, 320.0]), // small, missed
            ],
            preds: vec![
                p("person", 0.9, [2.0, 2.0, 100.0, 200.0]),
                p("person", 0.1, [500.0, 0.0, 600.0, 100.0]), // low-confidence FP
            ],
            annotated: None,
        },
        EvalImage {
            gt: vec![gt("car", [0.0, 0.0, 200.0, 100.0])],
            preds: vec![
                p("car", 0.8, [0.0, 0.0, 200.0, 100.0]),
                p("car", 0.7, [400.0, 0.0, 500.0, 100.0]), // FP
            ],
            annotated: None,
        },
    ];
    let classes: Vec<String> = vec!["person".into(), "car".into()];
    let s = evaluate(&images, &classes, 0.5);
    assert_eq!(s.images, 2);
    assert_eq!((s.counts.tp, s.counts.fp, s.counts.fn_), (2, 1, 1));
    assert!((s.precision.unwrap() - 2.0 / 3.0).abs() < 1e-12);
    assert!((s.recall.unwrap() - 2.0 / 3.0).abs() < 1e-12);
    assert!((s.f1.unwrap() - 2.0 / 3.0).abs() < 1e-12);
    // person: TP then FP -> AP 1. car: TP (r .5), FP -> AP 51/101.
    let person = &s.per_class[0];
    assert!((person.ap50.unwrap() - 1.0).abs() < 1e-12);
    let car = &s.per_class[1];
    assert_eq!(car.gt, 2);
    assert!((car.ap50.unwrap() - 51.0 / 101.0).abs() < 1e-12);
    assert!((s.ap50.unwrap() - (1.0 + 51.0 / 101.0) / 2.0).abs() < 1e-12);
    // AP@[.5:.95] <= AP@.5; the person box (IoU 0.97) matches at every threshold.
    assert!(s.ap50_95.unwrap() <= s.ap50.unwrap());
    assert!((person.ap50_95.unwrap() - 1.0).abs() < 1e-12);
    assert_eq!(car.recall, Some(0.5));
    assert_eq!(car.precision, Some(0.5));
    let small = s.by_size.iter().find(|b| b.bucket == "small").unwrap();
    assert_eq!((small.gt, small.recall), (1, Some(0.0)));
    let large = s.by_size.iter().find(|b| b.bucket == "large").unwrap();
    assert_eq!((large.gt, large.recall), (2, Some(1.0)));
    // A class without ground truth is left out of the mean.
    let s = evaluate(&images, &["person".into(), "dog".into()], 0.5);
    assert_eq!(s.per_class[1].ap50, None);
    assert!((s.ap50.unwrap() - 1.0).abs() < 1e-12);
}

/// One image per object: `n` boxes of `label`, the first `found` detected exactly.
fn objects(label: &str, n: usize, found: usize) -> Vec<EvalImage> {
    (0..n)
        .map(|k| {
            let b = [0.0, 0.0, 100.0, 100.0];
            EvalImage {
                gt: vec![gt(label, b)],
                preds: if k < found {
                    vec![p(label, 0.9, b)]
                } else {
                    vec![]
                },
                annotated: None,
            }
        })
        .collect()
}

/// AP averages the classes with at least `MIN_CLASS_GT` objects; the old mean over every
/// class with ground truth stays in `ap50_all`.
#[test]
fn ap_averages_supported_classes_only() {
    let mut images = objects("car", 30, 30); // AP 1
    images.extend(objects("person", 25, 20)); // recall 0.8 at precision 1: 81 / 101
    images.extend(objects("dog", 2, 0)); // AP 0
    let classes: Vec<String> = vec!["person".into(), "car".into(), "dog".into()];
    let s = evaluate(&images, &classes, 0.5);
    let person = 81.0 / 101.0;
    assert!((s.per_class[0].ap50.unwrap() - person).abs() < 1e-12);
    assert_eq!(s.per_class[2].ap50, Some(0.0));
    assert!((s.ap50.unwrap() - (1.0 + person) / 2.0).abs() < 1e-12);
    assert!((s.ap50_95.unwrap() - (1.0 + person) / 2.0).abs() < 1e-12);
    assert!((s.ap50_all.unwrap() - (1.0 + person) / 3.0).abs() < 1e-12);
    assert!((s.ap50_95_all.unwrap() - (1.0 + person) / 3.0).abs() < 1e-12);
    assert_eq!(
        s.ap_basis,
        Some(ApBasis {
            min_gt: MIN_CLASS_GT,
            classes: vec!["person".into(), "car".into()],
            fell_back: false,
        })
    );
    assert_eq!(
        s.ap_basis.as_ref().unwrap().describe(),
        "over person, car (\u{2265} 20 objects each)"
    );
    // Every class under 20 objects: the old mean, said so.
    let mut few = objects("car", 5, 5);
    few.extend(objects("dog", 2, 0));
    let s = evaluate(&few, &classes, 0.5);
    assert_eq!((s.ap50, s.ap50_all), (Some(0.5), Some(0.5)));
    let b = s.ap_basis.unwrap();
    assert!(b.fell_back);
    assert_eq!(b.classes, ["car", "dog"]);
    assert_eq!(b.describe(), "every class: none had 20 objects");
    // No ground truth at all: no AP, no basis.
    let none = evaluate(&[EvalImage::default()], &classes, 0.5);
    assert_eq!(
        (none.ap50, none.ap50_all, none.ap_basis),
        (None, None, None)
    );
    // Old results without the new fields load as they were (nothing recomputed).
    let old: Summary = serde_json::from_str(
        r#"{"images":3,"counts":{"tp":1,"fp":0,"fn":2},"precision":1.0,"recall":0.33,
               "f1":0.5,"ap50":0.58,"ap50_95":0.4,"per_class":[],"by_size":[]}"#,
    )
    .unwrap();
    assert_eq!(old.ap50, Some(0.58));
    assert_eq!(
        (old.ap_basis.is_none(), old.ap50_all, old.class_alerts.len()),
        (true, None, 0)
    );
    let back = serde_json::to_value(&old).unwrap();
    for k in ["ap_basis", "ap50_all", "ap50_95_all", "class_alerts"] {
        assert!(back.get(k).is_none(), "{k}");
    }
}

/// False alerts per class: a parked-car frame with a stray person detection counts for
/// person (where `empty_frame_alerts` sees nothing); a person on an ignore region does not.
#[test]
fn class_alerts_count_frames_without_the_class() {
    let big = |x: f32| [x, 0.0, x + 100.0, 100.0];
    let classes: Vec<String> = vec!["car".into(), "person".into()];
    let images = vec![
        // A: parked car found, a stray person detection: a false person alert.
        EvalImage {
            gt: vec![gt("car", big(0.0))],
            preds: vec![p("car", 0.9, big(0.0)), p("person", 0.8, big(300.0))],
            annotated: None,
        },
        // B: only a person ignore region, a person detection on it: left out for person.
        EvalImage {
            gt: vec![GtBox {
                ignore: true,
                ..gt("person", big(0.0))
            }],
            preds: vec![p("person", 0.9, big(1.0))],
            annotated: None,
        },
        // C: a person, found: not a frame without a person.
        EvalImage {
            gt: vec![gt("person", big(0.0))],
            preds: vec![p("person", 0.9, big(0.0))],
            annotated: None,
        },
        // D: parked car, a person detection below the threshold: no alert.
        EvalImage {
            gt: vec![gt("car", big(0.0))],
            preds: vec![p("car", 0.9, big(0.0)), p("person", 0.3, big(300.0))],
            annotated: None,
        },
        // E: empty, nothing detected.
        EvalImage::default(),
    ];
    let a = AlertStats::of(&images, &classes, 0.5);
    // Person first whatever the class order.
    assert_eq!(
        a.class_alerts,
        [
            ClassAlerts {
                class: "person".into(),
                frames_without: 3,
                alerts: 1,
            },
            ClassAlerts {
                class: "car".into(),
                frames_without: 3,
                alerts: 0,
            },
        ]
    );
    // The empty-frame view sees none of it: B (ignore only) and E, no alert.
    assert_eq!((a.empty_frames, a.empty_frame_alerts), (2, 0));
    let s = evaluate(&images, &classes, 0.5);
    let person = s.class_alert("person").unwrap();
    assert_eq!((person.frames_without, person.alerts), (3, 1));
    assert!((person.rate().unwrap() - 1.0 / 3.0).abs() < 1e-12);
    assert_eq!(s.class_alerts, a.class_alerts);
    // At 0.25 frame D alerts too.
    let low = AlertStats::of(&images, &classes, 0.25);
    assert_eq!(low.class_alerts[0].alerts, 2);
    let j = serde_json::to_value(&s).unwrap();
    assert_eq!(j["class_alerts"][0]["frames_without"], 3);
    assert_eq!(
        ClassAlerts {
            class: "cat".into(),
            frames_without: 0,
            alerts: 0
        }
        .rate(),
        None
    );
}

/// Person / vehicle recall and false alerts on empty frames at the threshold, hand-counted.
#[test]
fn alert_stats_hand_computed() {
    let big = |x: f32| [x, 0.0, x + 100.0, 100.0];
    let classes: Vec<String> = ["person", "car", "truck", "bus"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let images = vec![
        // 1: person hit, person missed (detection below the threshold), car taken by a
        // truck detection (vehicle hit, per-class miss), bus missed.
        EvalImage {
            gt: vec![
                gt("person", big(0.0)),
                gt("person", big(200.0)),
                gt("car", big(400.0)),
                gt("bus", big(600.0)),
            ],
            preds: vec![
                p("person", 0.9, big(0.0)),
                p("person", 0.3, big(200.0)),
                p("truck", 0.8, big(401.0)),
            ],
            annotated: None,
        },
        // 2: empty with a false alert.
        EvalImage {
            gt: vec![],
            preds: vec![p("car", 0.6, big(0.0))],
            annotated: None,
        },
        // 3: empty, detection below the threshold: no alert.
        EvalImage {
            gt: vec![],
            preds: vec![p("person", 0.4, big(0.0))],
            annotated: None,
        },
        // 4: only an ignore region (empty); a detection inside it is no alert.
        EvalImage {
            gt: vec![GtBox {
                ignore: true,
                ..gt("person", big(0.0))
            }],
            preds: vec![p("person", 0.9, big(1.0))],
            annotated: None,
        },
        // 5: empty, an unscored-class detection does not alert.
        EvalImage {
            gt: vec![],
            preds: vec![p("dog", 0.9, big(0.0))],
            annotated: None,
        },
        // 6: two trucks, one truck detection and one car detection: both hits as
        // vehicles; one bus detection with no object: a false positive, not a hit.
        EvalImage {
            gt: vec![gt("truck", big(0.0)), gt("truck", big(200.0))],
            preds: vec![
                p("truck", 0.7, big(0.0)),
                p("car", 0.7, big(200.0)),
                p("bus", 0.9, big(800.0)),
            ],
            annotated: None,
        },
    ];
    let a = AlertStats::of(&images, &classes, 0.5);
    assert_eq!(a.person_recall, Some(0.5));
    // Vehicles: car hit, bus missed, two trucks hit -> 3 / 4.
    assert_eq!(a.vehicle_recall, Some(0.75));
    assert_eq!((a.empty_frames, a.empty_frame_alerts), (4, 1));
    let s = evaluate(&images, &classes, 0.5);
    assert_eq!(s.person_recall, Some(0.5));
    assert_eq!(s.vehicle_recall, Some(0.75));
    assert_eq!((s.empty_frames, s.empty_frame_alerts), (Some(4), Some(1)));
    // Per class, the truck detection on the car is a miss: car recall 0.
    let car = s.per_class.iter().find(|c| c.class == "car").unwrap();
    assert_eq!(car.recall, Some(0.0));
    // Person recall equals the per-class recall.
    assert_eq!(s.per_class[0].recall, s.person_recall);
    // At a lower threshold the 0.4 detection alerts on frame 3 and the 0.3 one hits.
    let low = AlertStats::of(&images, &classes, 0.25);
    assert_eq!(low.person_recall, Some(1.0));
    assert_eq!(low.empty_frame_alerts, 2);
    // IPcam-style group class: the same as its per-class recall.
    let ip: Vec<String> = vec!["person".into(), "vehicle".into()];
    let img = EvalImage {
        gt: vec![gt("vehicle", big(0.0)), gt("vehicle", big(200.0))],
        preds: vec![p("vehicle", 0.8, big(0.0))],
        annotated: None,
    };
    let a = AlertStats::of(std::slice::from_ref(&img), &ip, 0.5);
    assert_eq!((a.person_recall, a.vehicle_recall), (None, Some(0.5)));
    assert_eq!((a.empty_frames, a.empty_frame_alerts), (0, 0));
    // A model without person / vehicle classes: none.
    let dogs = AlertStats::of(&images, &["dog".into()], 0.5);
    assert_eq!((dogs.person_recall, dogs.vehicle_recall), (None, None));
    assert_eq!(dogs.empty_frames, 6);
    assert_eq!(dogs.empty_frame_alerts, 1, "frame 5");
    // Old results without the fields load.
    let old: Summary = serde_json::from_str(
        r#"{"images":1,"counts":{"tp":0,"fp":0,"fn":0},"precision":null,"recall":null,
               "f1":null,"ap50":null,"ap50_95":null,"per_class":[],"by_size":[]}"#,
    )
    .unwrap();
    assert_eq!((old.person_recall, old.empty_frames), (None, None));
    let back = serde_json::to_value(&s).unwrap();
    assert_eq!(back["empty_frame_alerts"], 1);
    assert_eq!(back["vehicle_recall"], 0.75);
}

#[test]
fn counts_rates() {
    let c = Counts {
        tp: 0,
        fp: 0,
        fn_: 3,
    };
    // Objects and no detection: precision undefined, F1 0 (every object missed).
    assert_eq!(
        (c.precision(), c.recall(), c.f1()),
        (None, Some(0.0), Some(0.0))
    );
    let c = Counts {
        tp: 0,
        fp: 2,
        fn_: 3,
    };
    assert_eq!(c.f1(), Some(0.0));
}

#[test]
fn threshold_curve_hand_computed() {
    let img = EvalImage {
        gt: vec![
            gt("person", [0.0, 0.0, 100.0, 200.0]),     // large
            gt("person", [300.0, 300.0, 320.0, 320.0]), // small
            GtBox {
                ignore: true,
                ..gt("person", [500.0, 0.0, 600.0, 100.0])
            },
        ],
        preds: vec![
            p("person", 0.9, [0.0, 0.0, 100.0, 200.0]),   // TP (large)
            p("person", 0.7, [505.0, 5.0, 600.0, 100.0]), // in the ignore region
            p("person", 0.6, [700.0, 0.0, 800.0, 100.0]), // FP, large box
            p("person", 0.3, [300.0, 300.0, 320.0, 320.0]), // TP (small)
            p("person", 0.2, [2.0, 0.0, 100.0, 200.0]),   // duplicate: FP, large box
        ],
        annotated: None,
    };
    let s = SweepImage::of(&img);
    assert_eq!(s.gt.len(), 2);
    assert_eq!(s.preds.len(), 4, "the ignored prediction is dropped");
    let imgs = [&s];
    let at = |scope, t| sweep_counts(&imgs, scope, t);
    let c = |tp, fp, fn_| Counts { tp, fp, fn_ };
    assert_eq!(at(SweepScope::All, 0.1), c(2, 2, 0));
    assert_eq!(at(SweepScope::All, 0.25), c(2, 1, 0));
    assert_eq!(at(SweepScope::All, 0.5), c(1, 1, 1));
    assert_eq!(at(SweepScope::All, 0.95), c(0, 0, 2));
    // Small objects: only the small object and small false positives (none) count.
    assert_eq!(at(SweepScope::Small, 0.1), c(1, 0, 0));
    assert_eq!(at(SweepScope::Small, 0.5), c(0, 0, 1));
    assert_eq!(at(SweepScope::Class("car"), 0.1), c(0, 0, 0));

    let curve = threshold_curve(&imgs, SweepScope::All, &SWEEP_THRESHOLDS);
    assert_eq!(curve.len(), 19);
    let pt = |t: f32| *curve.iter().find(|p| p.threshold == t).unwrap();
    let p25 = pt(0.25);
    assert!((p25.precision.unwrap() - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(p25.recall, Some(1.0));
    assert!((p25.f1.unwrap() - 0.8).abs() < 1e-12);
    // F2 = 5 TP / (5 TP + 4 FN + FP) = 10 / 11.
    assert!((p25.f2.unwrap() - 10.0 / 11.0).abs() < 1e-12);
    assert_eq!(p25.fp_per_image, 1.0);
    let p50 = pt(0.5);
    assert_eq!((p50.precision, p50.recall), (Some(0.5), Some(0.5)));
    assert!((p50.f2.unwrap() - 0.5).abs() < 1e-12);
    // Nothing detected: precision unknown, F1 0 (every object missed).
    let p95 = pt(0.95);
    assert_eq!(
        (p95.precision, p95.recall, p95.f1),
        (None, Some(0.0), Some(0.0))
    );
    // No ground truth: no recall, no F.
    let car = threshold_curve(&imgs, SweepScope::Class("car"), &[0.5]);
    assert_eq!((car[0].recall, car[0].f1), (None, None));
}

/// The sweep from one matching equals matching at each threshold (`image_counts`, what the
/// P/R at the configured threshold uses), on pseudo-random scenes with duplicates,
/// overlapping objects, ignore regions and several classes.
#[test]
fn threshold_curve_equals_rematching_at_each_threshold() {
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as f32 / (1u64 << 31) as f32
    };
    let classes = ["person", "car"];
    let mut images = Vec::new();
    for _ in 0..60 {
        let mut img = EvalImage::default();
        for _ in 0..(rnd() * 6.0) as usize {
            let (x, y, w) = (rnd() * 300.0, rnd() * 300.0, 10.0 + rnd() * 80.0);
            img.gt.push(GtBox {
                label: classes[(rnd() * 2.0) as usize % 2].into(),
                bbox: [x, y, x + w, y + w],
                ignore: rnd() < 0.15,
                crowd: false,
            });
        }
        for _ in 0..(rnd() * 10.0) as usize {
            let (x, y, w) = match img.gt.get((rnd() * 8.0) as usize) {
                // Near an object (sometimes a duplicate), else anywhere.
                Some(g) => (
                    g.bbox[0] + rnd() * 12.0 - 6.0,
                    g.bbox[1] + rnd() * 12.0 - 6.0,
                    g.bbox[2] - g.bbox[0] + rnd() * 10.0 - 5.0,
                ),
                None => (rnd() * 300.0, rnd() * 300.0, 10.0 + rnd() * 80.0),
            };
            // Coarse confidences so ties on the grid happen.
            let conf = ((0.05 + rnd() * 0.95) * 40.0).round() / 40.0;
            img.preds.push(p(
                classes[(rnd() * 2.0) as usize % 2],
                conf.max(0.05),
                [x, y, x + w, y + w],
            ));
        }
        images.push(img);
    }
    let sweep: Vec<SweepImage> = images.iter().map(SweepImage::of).collect();
    let refs: Vec<&SweepImage> = sweep.iter().collect();
    let mut nonzero = 0;
    for t in SWEEP_THRESHOLDS.into_iter().chain([0.42, 0.5, 0.125]) {
        let mut want = Counts::default();
        for img in &images {
            want.add(image_counts(img, t).0);
        }
        assert_eq!(sweep_counts(&refs, SweepScope::All, t), want, "t = {t}");
        nonzero += usize::from(want.tp > 0 && want.fp > 0);
        // Per class: the per-class P/R of `evaluate` at the same threshold.
        let s = evaluate(&images, &["person".into(), "car".into()], t);
        for cm in &s.per_class {
            let c = sweep_counts(&refs, SweepScope::Class(&cm.class), t);
            assert_eq!(
                (c.precision(), c.recall()),
                (cm.precision, cm.recall),
                "t = {t}"
            );
        }
    }
    assert!(nonzero > 5, "the scenes exercise true and false positives");
}

/// The breakpoint sweep equals brute-force counting at every breakpoint and in between,
/// for every scope.
#[test]
fn breakpoints_match_brute_force() {
    let mut seed: u64 = 7;
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as f32 / (1u64 << 31) as f32
    };
    let mut imgs = Vec::new();
    for _ in 0..40 {
        let mut img = SweepImage::default();
        for _ in 0..(rnd() * 5.0) as usize {
            img.gt.push((
                ["person", "car"][(rnd() * 2.0) as usize % 2].into(),
                rnd() < 0.3,
            ));
        }
        for _ in 0..(rnd() * 8.0) as usize {
            // Coarse values so equal confidences occur.
            let confidence = 0.05 + ((rnd() * 0.95) * 60.0).floor() / 60.0;
            img.preds.push(SweepPred {
                confidence,
                after: f32::NEG_INFINITY,
                score: confidence,
                class: ["person", "car"][(rnd() * 2.0) as usize % 2].into(),
                tp: rnd() < 0.5,
                small: rnd() < 0.3,
            });
        }
        // Keep TP <= objects per class, as matching guarantees.
        for class in ["person", "car"] {
            for small in [false, true] {
                let objects = img
                    .gt
                    .iter()
                    .filter(|g| g.0 == class && (!small || g.1))
                    .count();
                let mut tps = 0;
                for p in img
                    .preds
                    .iter_mut()
                    .filter(|p| p.class == class && (!small || p.small))
                {
                    if p.tp {
                        tps += 1;
                        if tps > objects {
                            p.tp = false;
                        }
                    }
                }
            }
        }
        imgs.push(img);
    }
    let refs: Vec<&SweepImage> = imgs.iter().collect();
    for scope in [SweepScope::All, SweepScope::Class("car"), SweepScope::Small] {
        let bp = Breakpoints::new(&refs, scope);
        assert!(bp.steps.len() > 20);
        assert!(bp.steps.windows(2).all(|w| w[0].0 > w[1].0));
        for &(c, _, _) in &bp.steps {
            assert_eq!(
                bp.counts_at(c),
                sweep_counts(&refs, scope, c),
                "{scope:?} {c}"
            );
        }
        for t in [0.0, 0.051, 0.33, 0.5, 0.999, 1.5] {
            assert_eq!(
                bp.counts_at(t),
                sweep_counts(&refs, scope, t),
                "{scope:?} {t}"
            );
        }
        let d = bp.decimated(10);
        assert_eq!(d.len(), 10);
        assert_eq!(d[0].threshold, bp.steps.last().unwrap().0);
        assert_eq!(d[9].threshold, bp.steps[0].0);
        assert!(d.windows(2).all(|w| w[0].threshold < w[1].threshold));
    }
}

/// B11: the headline F1 and the sweep's F-scores follow one rule: undefined (None) only
/// without ground truth; 0 when there are objects and none is found, detections or not.
#[test]
fn f1_and_f_beta_agree() {
    let c = |tp, fp, fn_| Counts { tp, fp, fn_ };
    for k in [
        c(0, 0, 3),
        c(0, 2, 3),
        c(2, 1, 1),
        c(5, 0, 0),
        c(0, 0, 0),
        c(0, 4, 0),
    ] {
        assert_eq!(k.f1(), k.f_beta(1.0), "{k:?}");
    }
    assert_eq!(c(0, 0, 3).f1(), Some(0.0), "objects, nothing detected");
    assert_eq!(c(0, 0, 3).precision(), None);
    assert_eq!(c(0, 0, 0).f1(), None, "neither objects nor detections");
    assert_eq!(c(0, 4, 0).recall(), None);
    assert!((c(2, 1, 1).f1().unwrap() - 2.0 / 3.0).abs() < 1e-12);
    let s = evaluate(
        &[EvalImage {
            gt: vec![gt("person", [0.0, 0.0, 10.0, 10.0])],
            preds: vec![],
            ..Default::default()
        }],
        &["person".to_string()],
        0.5,
    );
    assert_eq!((s.precision, s.recall, s.f1), (None, Some(0.0), Some(0.0)));
}
