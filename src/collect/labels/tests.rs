//! Tests of the label files ([`super`]): the pre-fill, what a save and a merge keep, and the one
//! write path with its folder lock.

use super::super::record::{Det, Suppressed, VerifyInfo, empty_record};
use super::*;

#[test]
fn review_pick_round_trips_and_is_absent_by_default() {
    let plain = serde_json::to_value(LabelFile::default()).unwrap();
    assert!(plain.get("review_pick").is_none(), "{plain}");
    let f: LabelFile = serde_json::from_value(plain).unwrap();
    assert_eq!(f.review_pick, None);
    let random = LabelFile {
        review_pick: Some(ReviewPick::Random),
        ..LabelFile::default()
    };
    let v = serde_json::to_value(&random).unwrap();
    assert_eq!(v["review_pick"], "random");
    assert_eq!(serde_json::from_value::<LabelFile>(v).unwrap(), random);
    // A newer build's value loads, and is written back as it was, through a save too.
    let newer: LabelFile =
        serde_json::from_str(r#"{"version": 1, "review_pick": "stratified"}"#).unwrap();
    let stratified = Some(ReviewPick::Other("stratified".into()));
    assert_eq!(newer.review_pick, stratified);
    assert!(
        serde_json::to_string(&newer)
            .unwrap()
            .contains(r#""review_pick":"stratified""#)
    );
    let saved = normalize(newer, &[], 640, 480, "2026-11-16T00:00:00Z").unwrap();
    assert_eq!(saved.review_pick, stratified);
    let back = serde_json::to_value(&saved).unwrap();
    assert_eq!(back["review_pick"], "stratified");
    assert_eq!(
        serde_json::from_value::<LabelFile>(back)
            .unwrap()
            .review_pick,
        stratified
    );
    // A save keeps a random pick, and refuses a value no build writes.
    let saved = normalize(random, &[], 640, 480, "2026-11-16T00:00:00Z").unwrap();
    assert_eq!(saved.review_pick, Some(ReviewPick::Random));
    for bad in ["", "a\u{7}"] {
        let f = LabelFile {
            review_pick: Some(ReviewPick::Other(bad.into())),
            ..LabelFile::default()
        };
        assert!(normalize(f, &[], 640, 480, "now").is_err(), "{bad:?}");
    }
}

fn det(label: &str, score: f32, b: [f32; 4]) -> Det {
    Det {
        label: label.into(),
        score,
        bbox: b,
    }
}

pub(super) fn record() -> Record {
    let mut r = empty_record();
    r.id = "20261022T010203004Z_abcd".into();
    r.width = 640;
    r.height = 480;
    r.threshold = 0.5;
    r.predictions = vec![det("person", 0.8, [10.0, 10.0, 50.0, 90.0])];
    r.raw = vec![
        det("person", 0.8, [10.0, 10.0, 50.0, 90.0]),
        det("dog", 0.55, [100.0, 100.0, 150.0, 140.0]),
    ];
    r.suppressed = vec![Suppressed {
        label: "dog".into(),
        score: 0.55,
        bbox: [100.0, 100.0, 150.0, 140.0],
        reason: "night_threshold".into(),
    }];
    r.below_threshold = vec![
        det("cat", 0.45, [300.0, 300.0, 700.0, 520.0]),
        // The same box as the prediction: a duplicate.
        det("person", 0.42, [10.0, 10.0, 50.0, 90.5]),
    ];
    r.verify = Some(VerifyInfo {
        verifier: "big".into(),
        mode: "frame".into(),
        found: vec![
            det("person", 0.7, [11.0, 11.0, 51.0, 91.0]),
            det("car", 0.6, [400.0, 10.0, 600.0, 120.0]),
        ],
        ..VerifyInfo::default()
    });
    r
}

fn classes() -> Vec<String> {
    super::super::config::default_classes()
}

#[test]
fn prefill_lists_every_sidecar_box_once_and_clamps() {
    let f = prefill(&record(), &classes(), &[]);
    assert_eq!(f.status, Status::Unreviewed);
    let summary: Vec<(&str, Option<Origin>)> = f
        .boxes
        .iter()
        .map(|b| (b.label.as_str(), b.origin))
        .collect();
    assert_eq!(
        summary,
        [
            ("person", Some(Origin::Prediction)),
            ("dog", Some(Origin::Suppressed)),
            ("cat", Some(Origin::BelowThreshold)),
            ("car", Some(Origin::VerifyFound)),
        ]
    );
    assert_eq!(f.boxes[1].reason.as_deref(), Some("night_threshold"));
    assert_eq!(f.boxes[2].bbox, [300.0, 300.0, 640.0, 480.0], "clamped");
    assert!(f.boxes.iter().all(|b| b.state == BoxState::Pending));
}

#[test]
fn prefill_keeps_only_classes_of_the_list_in_its_spelling() {
    let mut r = empty_record();
    r.width = 640;
    r.height = 480;
    r.predictions = vec![
        det("pottedplant", 0.8, [10.0, 10.0, 50.0, 90.0]),
        det("parking meter", 0.7, [100.0, 100.0, 150.0, 140.0]),
        det("Person", 0.9, [200.0, 10.0, 260.0, 200.0]),
    ];
    r.below_threshold = vec![
        // The same box as the prediction once mapped: a duplicate.
        det("potted plant", 0.4, [10.0, 10.0, 50.0, 90.5]),
        det("motorbike", 0.4, [300.0, 300.0, 400.0, 400.0]),
        det("clock", 0.4, [500.0, 10.0, 520.0, 30.0]),
    ];
    let classes: Vec<String> = ["person", "potted plant", "motorcycle"]
        .map(String::from)
        .to_vec();
    let f = prefill(&r, &classes, &[]);
    let summary: Vec<(&str, Option<&str>, Option<Origin>)> = f
        .boxes
        .iter()
        .map(|b| (b.label.as_str(), b.model_label.as_deref(), b.origin))
        .collect();
    assert_eq!(
        summary,
        [
            (
                "potted plant",
                Some("pottedplant"),
                Some(Origin::Prediction)
            ),
            ("person", None, Some(Origin::Prediction)),
            (
                "motorcycle",
                Some("motorbike"),
                Some(Origin::BelowThreshold)
            ),
        ]
    );
    assert!(f.boxes.iter().all(|b| b.state == BoxState::Pending));
    // Nothing of the list: no box.
    assert!(prefill(&r, &["deer".to_string()], &[]).boxes.is_empty());
    // A hidden class: left out in every spelling; the other classes kept.
    let hidden = ["Potted Plant".to_string()];
    let f = prefill(&r, &classes, &hidden);
    let labels: Vec<&str> = f.boxes.iter().map(|b| b.label.as_str()).collect();
    assert_eq!(labels, ["person", "motorcycle"]);
}

#[test]
fn wanted_class_maps_against_the_whole_list_then_drops_hidden() {
    let classes: Vec<String> = ["person", "potted plant", "motorcycle"]
        .map(String::from)
        .to_vec();
    let hidden = ["potted plant".to_string()];
    assert_eq!(wanted_class("Person", &classes, &hidden), Some("person"));
    assert_eq!(
        wanted_class("motorbike", &classes, &hidden),
        Some("motorcycle")
    );
    assert_eq!(wanted_class("pottedplant", &classes, &hidden), None);
    assert_eq!(wanted_class("potted plant", &classes, &hidden), None);
    assert_eq!(wanted_class("clock", &classes, &hidden), None);
    assert!(is_hidden(" Potted Plant", &hidden));
    assert!(!is_hidden("person", &hidden));
}

#[test]
fn reviewed_save_resolves_pending_and_checks_classes() {
    let now = "2026-10-22T12:00:00.000Z";
    let mut f = prefill(&record(), &classes(), &[]);
    f.status = Status::Reviewed;
    // Restore the wrongly suppressed dog (a miss of the rule).
    f.boxes[1].state = BoxState::Accepted;
    f.boxes.push(LabelBox {
        label: "raccoon".into(),
        bbox: [500.0, 400.0, 480.0, 300.0],
        source: Source::Human,
        score: None,
        state: BoxState::Pending,
        origin: None,
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: Default::default(),
    });
    let n = normalize(f.clone(), &classes(), 640, 480, now).unwrap();
    let states: Vec<BoxState> = n.boxes.iter().map(|b| b.state).collect();
    assert_eq!(
        states,
        [
            BoxState::Accepted,
            BoxState::Accepted,
            BoxState::Rejected,
            BoxState::Rejected,
            BoxState::Added
        ]
    );
    assert_eq!(n.boxes[4].bbox, [480.0, 300.0, 500.0, 400.0], "ordered");
    assert_eq!(n.reviewed_at.as_deref(), Some(now));
    assert_eq!(n.classes_version, classes_version(&classes()));
    assert_eq!(n.training().count(), 3);
    assert_eq!(n.rejected().count(), 2);

    let mut bad = f.clone();
    bad.boxes[0].label = "unicorn".into();
    let e = normalize(bad, &classes(), 640, 480, now).unwrap_err();
    assert!(e.to_string().contains("unicorn"), "{e}");
    let mut empty = f.clone();
    empty.empty_confirmed = true;
    let e = normalize(empty, &classes(), 640, 480, now).unwrap_err();
    assert!(e.to_string().contains("confirmed empty"), "{e}");
    let mut tiny = f.clone();
    tiny.boxes[0].bbox = [700.0, 10.0, 800.0, 20.0];
    assert!(normalize(tiny, &classes(), 640, 480, now).is_err());
    let mut nan = f;
    nan.boxes[0].bbox[0] = f32::NAN;
    assert!(normalize(nan, &classes(), 640, 480, now).is_err());
}

#[test]
fn unreviewed_save_keeps_pending_and_drops_rejected_human_boxes() {
    let mut f = prefill(&record(), &classes(), &[]);
    f.boxes[0].label = "unicorn".into();
    f.boxes.push(LabelBox {
        label: "x".into(),
        bbox: [1.0, 1.0, 9.0, 9.0],
        source: Source::Human,
        score: None,
        state: BoxState::Rejected,
        origin: None,
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: Default::default(),
    });
    let n = normalize(f, &classes(), 640, 480, "now").unwrap();
    assert_eq!(n.boxes.len(), 4);
    assert!(n.boxes.iter().all(|b| b.state == BoxState::Pending));
    assert_eq!(n.reviewed_at, None);
}

#[test]
fn unsure_and_reject_reason_round_trip_and_normalize_keeps_them_where_they_belong() {
    let mut f = prefill(&record(), &classes(), &[]);
    f.status = Status::Reviewed;
    // Accepted + unsure; rejected + reason; accepted with a stray reason; rejected + unsure.
    f.boxes[0].state = BoxState::Accepted;
    f.boxes[0].difficult = true;
    f.boxes[1].state = BoxState::Rejected;
    f.boxes[1].reject_reason = Some(RejectReason::IrGlare);
    f.boxes[2].state = BoxState::Accepted;
    f.boxes[2].reject_reason = Some(RejectReason::Duplicate);
    f.boxes[3].state = BoxState::Rejected;
    f.boxes[3].difficult = true;
    let n = normalize(f, &classes(), 640, 480, "now").unwrap();
    let got: Vec<(bool, Option<RejectReason>)> = n
        .boxes
        .iter()
        .map(|b| (b.difficult, b.reject_reason.clone()))
        .collect();
    assert_eq!(
        got,
        [
            (true, None),
            (false, Some(RejectReason::IrGlare)),
            (false, None),
            (false, None),
        ]
    );
    let text = serde_json::to_string(&n).unwrap();
    assert!(text.contains(r#""difficult":true"#) && text.contains(r#""reject_reason":"ir_glare""#));
    assert_eq!(text.matches("difficult").count(), 1, "false is not written");
    let back: LabelFile = serde_json::from_str(&text).unwrap();
    assert_eq!(back, n);
    // A file written before the fields existed loads with them off.
    let old: LabelBox = serde_json::from_str(
        r#"{"label": "dog", "bbox": [1, 2, 30, 40], "source": "model", "state": "rejected"}"#,
    )
    .unwrap();
    assert!(!old.difficult && old.reject_reason.is_none());
    // An unknown reason (a newer build's) loads and is written back as it was.
    let newer: LabelBox = serde_json::from_str(
        r#"{"label": "dog", "bbox": [1, 2, 30, 40], "source": "model", "state": "rejected",
               "reject_reason": "aliens"}"#,
    )
    .unwrap();
    assert_eq!(
        newer.reject_reason,
        Some(RejectReason::Other("aliens".into()))
    );
    assert!(
        serde_json::to_string(&newer)
            .unwrap()
            .contains(r#""reject_reason":"aliens""#)
    );
    assert_eq!(RejectReason::parse("ir_glare"), RejectReason::IrGlare);
    // normalize keeps a short one and refuses a control character.
    let mut f = prefill(&record(), &classes(), &[]);
    f.boxes[0].state = BoxState::Rejected;
    f.boxes[0].reject_reason = Some(RejectReason::Other("aliens".into()));
    let n = normalize(f.clone(), &classes(), 640, 480, "now").unwrap();
    assert_eq!(
        n.boxes[0].reject_reason,
        Some(RejectReason::Other("aliens".into()))
    );
    f.boxes[0].reject_reason = Some(RejectReason::Other("a\u{7}".into()));
    assert!(normalize(f, &classes(), 640, 480, "now").is_err());
}

#[test]
fn label_file_round_trips_and_atomic_write() {
    let dir = std::env::temp_dir().join(format!("bop-labels-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("a.labels.json");
    assert_eq!(read(&p).unwrap(), None);
    let mut f = normalize(
        prefill(&record(), &classes(), &[]),
        &classes(),
        640,
        480,
        "2026-10-22T12:00:00.000Z",
    )
    .unwrap();
    f.boxes[0].model_label = Some("pedestrian".into());
    write(&p, &f).unwrap();
    let back = read(&p).unwrap().unwrap();
    assert_eq!(back, f);
    let text = std::fs::read_to_string(&p).unwrap();
    assert!(text.contains("\"status\": \"unreviewed\""), "{text}");
    assert!(text.contains("\"origin\": \"suppressed\""), "{text}");
    assert!(
        !std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().ends_with(".tmp")),
        "no temporary file left"
    );
    std::fs::write(&p, r#"{"version": 2, "status": "reviewed"}"#).unwrap();
    assert!(read(&p).unwrap_err().to_string().contains("newer"));
    // A minimal hand-written file parses with defaults.
    std::fs::write(&p, r#"{"status": "skipped"}"#).unwrap();
    let m = read(&p).unwrap().unwrap();
    assert_eq!(
        (m.version, m.status, m.boxes.len()),
        (1, Status::Skipped, 0)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn auto(label: &str, b: [f32; 4]) -> LabelBox {
    LabelBox {
        label: label.into(),
        bbox: b,
        source: Source::Auto,
        score: Some(0.7),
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
fn merge_keeps_decisions_and_reopens_on_new_boxes() {
    let mut f = normalize(
        prefill(&record(), &classes(), &[]),
        &classes(),
        640,
        480,
        "t",
    )
    .unwrap();
    f.status = Status::Reviewed;
    f.boxes[1].state = BoxState::Rejected; // the suppressed dog: wrong
    let r = merge_proposals(
        &mut f,
        vec![
            auto("person", [10.0, 10.0, 50.0, 88.0]), // same label: dropped
            auto("dog", [100.0, 100.0, 150.0, 141.0]), // rejected before: dropped
            auto("cat", [100.0, 100.0, 150.0, 140.0]), // another label on a decided box
            auto("deer", [200.0, 200.0, 260.0, 260.0]), // new
            auto("deer", [201.0, 200.0, 260.0, 260.0]), // duplicate of the new one
        ],
    );
    assert_eq!(
        r,
        MergeReport {
            added: 2,
            dropped: 3,
            reopened: true
        }
    );
    assert_eq!(f.status, Status::Unreviewed);
    assert_eq!(f.boxes[1].state, BoxState::Rejected, "decision kept");
    let added: Vec<&str> = f.boxes[4..].iter().map(|b| b.label.as_str()).collect();
    assert_eq!(added, ["cat", "deer"]);
    assert!(f.boxes[4..].iter().all(|b| b.state == BoxState::Pending));

    let mut g = prefill(&record(), &classes(), &[]);
    let r = merge_proposals(&mut g, vec![auto("cat", [10.0, 10.0, 50.0, 90.0])]);
    assert_eq!(r.added, 0, "another label on a pending box is dropped");
    assert!(!r.reopened);
}

#[test]
fn a_save_never_turns_a_flagged_box_into_a_label() {
    let reviewed = |boxes: Vec<LabelBox>| LabelFile {
        status: Status::Reviewed,
        boxes,
        ..LabelFile::default()
    };
    let save = |f| normalize(f, &classes(), 640, 480, "now");
    let mut flagged = tests_support::auto_box("person");
    flagged.auto.triage = Some(Triage::Review);
    assert!(needs_decision(&flagged));
    let e = save(reviewed(vec![flagged.clone()])).unwrap_err();
    assert!(e.to_string().contains("1 box(es)"), "{e:#}");
    // Decided either way, it saves.
    for state in [BoxState::Accepted, BoxState::Rejected] {
        let mut b = flagged.clone();
        b.state = state;
        assert_eq!(save(reviewed(vec![b])).unwrap().boxes[0].state, state);
    }
    // Another status does not settle it, so it stays allowed.
    let skipped = LabelFile {
        status: Status::Skipped,
        ..reviewed(vec![flagged.clone()])
    };
    assert_eq!(save(skipped).unwrap().boxes[0].state, BoxState::Pending);
    // A class suggestion on a model box is flagged too; the same label is not.
    let mut suggestion = hint(Origin::Prediction, None, Some("cat"));
    assert!(needs_decision(&suggestion));
    suggestion.auto.auto_label = Some(suggestion.label.clone());
    assert!(!needs_decision(&suggestion));
    // An unflagged proposal is accepted as before, and a flagged hint is rejected by default:
    // neither is a label nobody chose.
    let plain = tests_support::auto_box("person");
    assert!(!needs_decision(&plain));
    let flagged_hint = hint(Origin::Suppressed, Some(Triage::Review), None);
    assert!(!needs_decision(&flagged_hint));
    let f = save(reviewed(vec![plain, flagged_hint])).unwrap();
    assert_eq!(f.boxes[0].state, BoxState::Accepted);
    assert_eq!(f.boxes[1].state, BoxState::Rejected);
}

#[test]
fn the_reject_the_rest_mark_stays_only_on_a_rejected_box() {
    let mut b = tests_support::auto_box("person");
    b.reason = Some(REST_REASON.into());
    b.state = BoxState::Rejected;
    let mut f = LabelFile {
        status: Status::Reviewed,
        boxes: vec![b],
        ..LabelFile::default()
    };
    let n = normalize(f.clone(), &classes(), 640, 480, "now").unwrap();
    assert_eq!(n.boxes[0].reason.as_deref(), Some(REST_REASON));
    f.boxes[0].state = BoxState::Accepted;
    let n = normalize(f, &classes(), 640, 480, "now").unwrap();
    assert_eq!(n.boxes[0].reason, None);
}

#[test]
fn frames_waiting_for_review_are_not_pruned() {
    let dir = std::env::temp_dir().join(format!("bop-awaits-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("a.labels.json");
    let pending = tests_support::auto_box("person");
    let mut dismissed = pending.clone();
    dismissed.state = BoxState::Rejected;
    dismissed.reason = Some(bulk::DISMISSED_REASON.into());
    let waiting = LabelFile {
        boxes: vec![pending, dismissed.clone()],
        ..LabelFile::default()
    };
    write(&path, &waiting).unwrap();
    assert!(waiting.awaits_review() && !waiting.has_human_decision());
    assert!(is_protected(&path));
    // Nothing left to look at: it ages out with its frame.
    let done = LabelFile {
        boxes: vec![dismissed],
        ..LabelFile::default()
    };
    write(&path, &done).unwrap();
    assert!(!is_protected(&path));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn auto_info_round_trips_flat_and_disagreement_clears_on_review() {
    let mut b = tests_support::auto_box("person");
    b.auto = AutoInfo {
        agree: Some(true),
        triage: Some(Triage::Review),
        why: vec!["night person".into()],
        labelers: [("gdino".to_string(), 0.41), ("rfdetr".to_string(), 0.77)].into(),
        vlm: Some(VlmCheck {
            model: "qwen3-vl-2b".into(),
            answer: "rock".into(),
            expected: "person".into(),
            ok: false,
        }),
        species_scores: Default::default(),
        auto_label: None,
        auto_score: None,
        likely: false,
        audit: false,
        spot_rejections: None,
        parked: None,
    };
    let v = serde_json::to_value(&b).unwrap();
    assert_eq!(v["agree"], true);
    assert_eq!(v["triage"], "review");
    assert_eq!(v["vlm"]["answer"], "rock");
    assert_eq!(v["labelers"]["rfdetr"], serde_json::json!(0.77f32));
    assert!(v.get("species_scores").is_none(), "empty maps are left out");
    let back: LabelBox = serde_json::from_value(v).unwrap();
    assert_eq!(back, b);
    // A plain box has none of the keys.
    let plain = serde_json::to_value(LabelBox {
        auto: AutoInfo::default(),
        ..b.clone()
    })
    .unwrap();
    assert!(plain.get("agree").is_none() && plain.get("triage").is_none());

    let f = LabelFile {
        boxes: vec![b.clone()],
        disagreement: Some("model x: 1 class change".into()),
        ..LabelFile::default()
    };
    let un = normalize(f.clone(), &classes(), 640, 480, "t").unwrap();
    assert!(un.disagreement.is_some(), "kept while unreviewed");
    let mut f = f;
    f.boxes[0].state = BoxState::Accepted;
    let rev = normalize(
        LabelFile {
            status: Status::Reviewed,
            ..f.clone()
        },
        &classes(),
        640,
        480,
        "t",
    )
    .unwrap();
    assert_eq!(rev.disagreement, None);
    assert_eq!(rev.boxes[0].state, BoxState::Accepted);
    let mut bad = f;
    bad.boxes[0].auto.labelers.insert("x".into(), 2.0);
    assert!(normalize(bad, &classes(), 640, 480, "t").is_err());
}

#[test]
fn inside_share_is_the_part_of_the_smaller_box_inside_the_other() {
    let big = [0.0, 0.0, 100.0, 100.0];
    assert_eq!(inside_share(&big, &[10.0, 10.0, 20.0, 20.0]), 1.0);
    assert_eq!(
        inside_share(&[10.0, 10.0, 20.0, 20.0], &big),
        1.0,
        "either order"
    );
    // Half of the small box sticks out on the right.
    assert_eq!(inside_share(&big, &[95.0, 0.0, 105.0, 10.0]), 0.5);
    assert_eq!(inside_share(&big, &[200.0, 0.0, 210.0, 10.0]), 0.0);
    assert_eq!(inside_share(&big, &[5.0, 5.0, 5.0, 50.0]), 0.0, "empty box");
}

#[test]
fn overlaps_checked_round_trips_old_files_load_and_a_new_box_ends_it() {
    let mut f = prefill(&record(), &classes(), &[]);
    f.status = Status::Reviewed;
    f.overlaps_checked = true;
    let n = normalize(f, &classes(), 640, 480, "t").unwrap();
    assert!(n.overlaps_checked, "normalize keeps it");
    let v = serde_json::to_value(&n).unwrap();
    assert_eq!(v["overlaps_checked"], true);
    let back: LabelFile = serde_json::from_value(v).unwrap();
    assert_eq!(back, n);
    // Off: not written, and a file from before the field loads with it off.
    let off = serde_json::to_string(&LabelFile::default()).unwrap();
    assert!(!off.contains("overlaps_checked"), "{off}");
    let old: LabelFile = serde_json::from_str(r#"{"status": "reviewed"}"#).unwrap();
    assert!(!old.overlaps_checked);
    // A proposal dropped changes nothing the reviewer saw; a box added does.
    let mut m = n.clone();
    let r = merge_proposals(&mut m, vec![auto("person", [10.0, 10.0, 50.0, 88.0])]);
    assert_eq!((r.added, m.overlaps_checked), (0, true));
    let r = merge_proposals(&mut m, vec![auto("deer", [200.0, 200.0, 260.0, 260.0])]);
    assert_eq!((r.added, m.overlaps_checked), (1, false));
}

#[test]
fn checked_before_reopen_round_trips_old_files_load_and_a_save_ends_it() {
    let old: LabelFile = serde_json::from_str(r#"{"status":"reviewed","boxes":[]}"#).unwrap();
    assert!(!old.checked_before_reopen);
    let off = serde_json::to_string(&old).unwrap();
    assert!(!off.contains("checked_before_reopen"), "{off}");

    // The Review tab sends back what it loaded, on any status.
    let f = LabelFile {
        disagreement: Some("re-label by sam3: 1 new box".into()),
        reviewed_at: Some("t".into()),
        checked_before_reopen: true,
        ..LabelFile::default()
    };
    let body = serde_json::to_string(&f).unwrap();
    assert!(body.contains(r#""checked_before_reopen":true"#), "{body}");
    for status in [Status::Reviewed, Status::Unreviewed, Status::Skipped] {
        let mut sent: LabelFile = serde_json::from_str(&body).unwrap();
        assert!(sent.checked_before_reopen, "the file keeps it on disk");
        sent.status = status;
        let n = normalize(sent, &["car".to_string()], 640, 480, "now").unwrap();
        assert!(!n.checked_before_reopen, "{status:?}");
    }
}

#[test]
fn too_small_rejects_are_ignore_regions_not_hard_negatives() {
    let mut tiny = tests_support::auto_box("person");
    tiny.state = BoxState::Rejected;
    tiny.reject_reason = Some(RejectReason::TooSmall);
    let mut wrong = tiny.clone();
    wrong.reject_reason = Some(RejectReason::FalsePositive);
    let mut unsure = tests_support::auto_box("dog");
    unsure.state = BoxState::Accepted;
    unsure.difficult = true;
    let mut pending = tiny.clone();
    pending.state = BoxState::Pending;
    assert!(tiny.is_ignore() && unsure.is_ignore());
    assert!(!wrong.is_ignore());
    assert!(!pending.is_ignore(), "too small counts once rejected");
    // A file reviewed before this rule: nothing to rewrite, the same JSON now reads this way.
    let old = r#"{"label":"person","bbox":[1,1,9,9],"source":"model","state":"rejected",
            "reject_reason":"too_small"}"#;
    assert!(serde_json::from_str::<LabelBox>(old).unwrap().is_ignore());
    let f = LabelFile {
        boxes: vec![tiny, wrong, unsure],
        ..LabelFile::default()
    };
    assert_eq!(f.rejected().count(), 2);
    let neg: Vec<_> = f.hard_negatives().collect();
    assert_eq!(neg.len(), 1);
    assert_eq!(neg[0].reject_reason, Some(RejectReason::FalsePositive));
}

#[test]
fn the_size_floor_is_the_short_side_at_model_input() {
    let floor = Some(SizeFloor {
        px: 10.0,
        input: 384,
    });
    // 1920 x 1080 at 384: 10 px is 28.125 frame pixels on the short (vertical) scale.
    let tall = |h: f32| [100.0, 100.0, 300.0, 100.0 + h];
    assert!(under_floor(&tall(27.0), 1920, 1080, floor));
    assert!(!under_floor(&tall(29.0), 1920, 1080, floor));
    // The other axis decides when it is the short one: 50 px wide of 1920 = exactly 10.
    assert!(!under_floor(&[0.0, 0.0, 50.0, 500.0], 1920, 1080, floor));
    assert!(under_floor(&[0.0, 0.0, 49.0, 500.0], 1920, 1080, floor));
    // Exactly at the floor is not under (a 512 frame at input 512 maps a side 1:1).
    let at = Some(SizeFloor {
        px: 10.0,
        input: 512,
    });
    let side = |s: f32| [0.0, 0.0, 300.0, s];
    assert!(!under_floor(&side(10.0), 512, 512, at));
    assert!(under_floor(
        &side(f32::from_bits(10f32.to_bits() - 1)),
        512,
        512,
        at
    ));
    // Measured inside the frame: a box past the edge counts only its visible part, an inverted
    // one is ordered.
    assert!(under_floor(&[505.0, 0.0, 530.0, 300.0], 512, 512, at));
    assert!(!under_floor(&[300.0, 0.0, 0.0, 10.0], 512, 512, at));
    // Never under: the floor off, a frame of unknown size, a broken or empty box.
    let small = [0.0, 0.0, 1.0, 1.0];
    assert!(under_floor(&small, 512, 512, at));
    assert!(!under_floor(&small, 512, 512, None));
    let off = Some(SizeFloor {
        px: 0.0,
        input: 512,
    });
    assert!(!under_floor(&small, 512, 512, off));
    assert!(!under_floor(&small, 0, 512, at) && !under_floor(&small, 512, 0, at));
    assert!(!under_floor(&[f32::NAN, 0.0, 1.0, 1.0], 512, 512, at));
    assert!(!under_floor(&[0.0, 0.0, f32::INFINITY, 1.0], 512, 512, at));
    assert!(!under_floor(&[5.0, 5.0, 5.0, 9.0], 512, 512, at));
    assert!(
        !under_floor(&[600.0, 0.0, 700.0, 9.0], 512, 512, at),
        "off the frame"
    );
}

#[test]
fn a_size_floor_dismissal_is_no_ignore_region_and_no_decision_of_a_person() {
    let mut b = tests_support::auto_box("person");
    b.state = BoxState::Rejected;
    b.reason = Some(bulk::SIZE_FLOOR_REASON.into());
    assert!(b.is_size_floor_dismissal() && b.is_dismissed());
    assert!(
        !b.is_ignore(),
        "an unseen proposal is no real object: its frame may still be a negative"
    );
    assert!(!b.has_human_decision(), "a rule made it");
    assert_eq!(b.audit_verdict(), None);
    let f = LabelFile {
        boxes: vec![b.clone()],
        ..LabelFile::default()
    };
    assert_eq!(f.hard_negatives().count(), 0, "nobody judged it");
    assert!(!f.has_human_decision());
    assert!(unjudged_reject(&b), "a found object may take its place");
    // A reviewer who rejects it as too small by hand is a person, and that is a region.
    let mut by_hand = b.clone();
    by_hand.reason = None;
    by_hand.reject_reason = Some(RejectReason::TooSmall);
    assert!(by_hand.has_human_decision() && by_hand.is_ignore());
    // A reviewer's own verdict ends the mark at the save, as for every dismissal: accepted,
    // or a reason of their own.
    let classes = crate::collect::config::default_classes();
    let mut accepted = b.clone();
    accepted.state = BoxState::Accepted;
    let mut too_small = b.clone();
    too_small.reject_reason = Some(RejectReason::TooSmall);
    let saved = normalize(
        LabelFile {
            boxes: vec![b.clone(), accepted, too_small],
            ..LabelFile::default()
        },
        &classes,
        640,
        480,
        "t",
    )
    .unwrap();
    let reasons: Vec<Option<&str>> = saved.boxes.iter().map(|b| b.reason.as_deref()).collect();
    assert_eq!(reasons, [Some(bulk::SIZE_FLOOR_REASON), None, None]);
    assert!(saved.boxes[1].has_human_decision() && saved.boxes[2].has_human_decision());
    assert!(
        saved.boxes[2].is_ignore(),
        "the reviewer's too small is a region"
    );
}

#[test]
fn hard_negatives_leave_out_duplicates() {
    let mut dup = tests_support::auto_box("car");
    dup.state = BoxState::Rejected;
    dup.reject_reason = Some(RejectReason::Duplicate);
    let mut wrong = dup.clone();
    wrong.reject_reason = Some(RejectReason::IrGlare);
    let mut plain = dup.clone();
    plain.reject_reason = None;
    let f = LabelFile {
        boxes: vec![dup, wrong, plain],
        ..LabelFile::default()
    };
    assert_eq!(f.rejected().count(), 3);
    assert_eq!(f.hard_negatives().count(), 2);
}

#[test]
fn iou_and_clamp() {
    assert_eq!(iou(&[0.0, 0.0, 2.0, 2.0], &[1.0, 1.0, 3.0, 3.0]), 1.0 / 7.0);
    assert_eq!(iou(&[0.0, 0.0, 1.0, 1.0], &[2.0, 2.0, 3.0, 3.0]), 0.0);
    assert_eq!(iou(&[0.0, 0.0, 0.0, 0.0], &[0.0, 0.0, 0.0, 0.0]), 0.0);
    assert_eq!(
        clamp_box([-5.0, 50.0, 20.0, -1.0], 10, 10),
        [0.0, 0.0, 10.0, 10.0]
    );
    assert_eq!(classes_version(&["a".into()]).len(), 16);
    assert_ne!(
        classes_version(&["a".into(), "b".into()]),
        classes_version(&["b".into(), "a".into()])
    );
}

#[test]
fn frames_resolve_only_inside_the_dataset() {
    let dir = std::env::temp_dir().join(format!("bop-frame-{}", uuid::Uuid::new_v4()));
    let day = dir.join("ir/cam/2026-10-22");
    std::fs::create_dir_all(&day).unwrap();
    let stem = "20261022T010203004Z_abcd";
    std::fs::write(day.join(format!("{stem}.jpg")), b"jpg").unwrap();
    let rel = format!("ir/cam/2026-10-22/{stem}.jpg");
    assert!(Frame::resolve(&dir, &rel).is_none(), "no sidecar");
    std::fs::write(
        day.join(format!("{stem}.json")),
        serde_json::to_vec(&record()).unwrap(),
    )
    .unwrap();
    let f = Frame::resolve(&dir, &rel).unwrap();
    assert!(f.labels.ends_with(format!("{stem}.labels.json")));
    assert_eq!(f.record().unwrap().width, 640);
    for bad in [
        format!("ir/cam/2026-10-22/{stem}.json"),
        format!("ir/cam/2026-10-22/{stem}.labels.json"),
        "../x.jpg".to_string(),
        format!("ir/cam/2026-10-22/../../../{stem}.jpg"),
    ] {
        assert!(Frame::resolve(&dir, &bad).is_none(), "{bad}");
    }
    assert!(label_files(&dir).is_empty());
    write(&f.labels, &LabelFile::default()).unwrap();
    let listed = label_files(&dir);
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].0, rel);
    assert!(listed[0].1.ends_with(format!("{stem}.labels.json")));
    #[cfg(unix)]
    {
        std::fs::remove_file(&f.labels).unwrap();
        std::os::unix::fs::symlink("/etc/hosts", &f.labels).unwrap();
        assert!(Frame::resolve(&dir, &rel).is_none(), "symlinked label file");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A pending model box of `origin` with `triage` (and a class suggestion when given).
fn hint(origin: Origin, triage: Option<Triage>, suggest: Option<&str>) -> LabelBox {
    LabelBox {
        label: "dog".into(),
        bbox: [100.0, 100.0, 150.0, 140.0],
        source: Source::Model,
        score: Some(0.4),
        state: BoxState::Pending,
        origin: Some(origin),
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: AutoInfo {
            triage,
            auto_label: suggest.map(str::to_string),
            auto_score: suggest.map(|_| 0.9),
            ..AutoInfo::default()
        },
    }
}

#[test]
fn a_hint_the_auto_labelers_accept_is_accepted_on_save() {
    let accept = hint(Origin::Suppressed, Some(Triage::Accept), None);
    assert_eq!(resolve_pending(&accept), BoxState::Accepted);
    for o in [Origin::BelowThreshold, Origin::VerifyFound] {
        assert_eq!(
            resolve_pending(&hint(o, Some(Triage::Accept), None)),
            BoxState::Accepted
        );
    }
    // Triaged review, a class suggestion, or no evidence: still a hard negative.
    for b in [
        hint(Origin::Suppressed, Some(Triage::Review), None),
        hint(Origin::Suppressed, Some(Triage::Accept), Some("raccoon")),
        hint(Origin::Suppressed, None, None),
        LabelBox {
            origin: None,
            ..hint(Origin::Suppressed, None, None)
        },
    ] {
        assert_eq!(resolve_pending(&b), BoxState::Rejected, "{b:?}");
    }
    // Decided boxes keep their state.
    let mut decided = accept;
    decided.state = BoxState::Rejected;
    assert_eq!(resolve_pending(&decided), BoxState::Rejected);
    let mut f = LabelFile {
        status: Status::Reviewed,
        boxes: vec![
            hint(Origin::Suppressed, Some(Triage::Accept), None),
            hint(Origin::BelowThreshold, Some(Triage::Review), None),
        ],
        ..LabelFile::default()
    };
    f.boxes[1].bbox = [10.0, 10.0, 40.0, 40.0];
    let n = normalize(f, &classes(), 640, 480, "t").unwrap();
    assert_eq!(
        n.boxes.iter().map(|b| b.state).collect::<Vec<_>>(),
        [BoxState::Accepted, BoxState::Rejected]
    );
}

#[test]
fn auto_accept_needs_accepted_boxes_and_only_unconfirmed_hints_besides() {
    let mut acc = tests_support::auto_box("car");
    acc.auto.triage = Some(Triage::Accept);
    let mut rev = tests_support::auto_box("dog");
    rev.auto.triage = Some(Triage::Review);
    let plain_hint = hint(Origin::Suppressed, None, None);
    let file = |boxes: Vec<LabelBox>| LabelFile {
        boxes,
        ..LabelFile::default()
    };
    assert!(auto_accept_eligible(&file(vec![acc.clone()])));
    assert!(auto_accept_eligible(&file(vec![
        acc.clone(),
        plain_hint.clone()
    ])));
    // A confirmed hint counts as accepted.
    assert!(auto_accept_eligible(&file(vec![hint(
        Origin::VerifyFound,
        Some(Triage::Accept),
        None
    )])));
    assert!(!auto_accept_eligible(&file(vec![])), "nothing to accept");
    assert!(!auto_accept_eligible(&file(vec![plain_hint.clone()])));
    assert!(!auto_accept_eligible(&file(vec![acc.clone(), rev.clone()])));
    // A model prediction without evidence would be accepted unseen: not eligible.
    let pred = LabelBox {
        auto: AutoInfo::default(),
        ..hint(Origin::Prediction, None, None)
    };
    assert!(!auto_accept_eligible(&file(vec![acc.clone(), pred])));
    // A class suggestion is never settled.
    assert!(!auto_accept_eligible(&file(vec![
        acc.clone(),
        hint(Origin::Suppressed, Some(Triage::Accept), Some("cat"))
    ])));
    // Decided boxes are ignored.
    let mut decided = rev;
    decided.state = BoxState::Rejected;
    assert!(auto_accept_eligible(&file(vec![acc.clone(), decided])));
    // File-level conditions.
    let mut f = file(vec![acc]);
    f.empty_confirmed = true;
    assert!(!auto_accept_eligible(&f));
    f.empty_confirmed = false;
    f.disagreement = Some("x".into());
    assert!(!auto_accept_eligible(&f));
    f.disagreement = None;
    f.status = Status::Skipped;
    assert!(!auto_accept_eligible(&f));
}

/// QA-071: a blank model label is none on save (as the page's `dupGroups` reads it, so
/// `stacks::rank` and the page pick the same keeper), and one is bounded like a label.
#[test]
fn a_blank_or_unbounded_model_label_is_dropped_or_refused_on_save() {
    let with = |m: &str| LabelFile {
        boxes: vec![LabelBox {
            model_label: Some(m.into()),
            ..tests_support::auto_box("car")
        }],
        ..LabelFile::default()
    };
    let model_label = |m: &str| {
        normalize(with(m), &classes(), 640, 480, "t").map(|n| n.boxes[0].model_label.clone())
    };
    assert_eq!(model_label("").unwrap(), None);
    assert_eq!(model_label("  ").unwrap(), None);
    assert_eq!(model_label("car").unwrap(), None, "equal to the label");
    assert_eq!(model_label("truck").unwrap(), Some("truck".into()));
    assert_eq!(
        model_label(&"t".repeat(MAX_LABEL_LEN)).unwrap(),
        Some("t".repeat(MAX_LABEL_LEN))
    );
    for bad in ["t".repeat(MAX_LABEL_LEN + 1), "tr\nuck".into()] {
        let e = model_label(&bad).unwrap_err();
        assert!(e.to_string().contains("model label"), "{e}");
    }
}

#[test]
fn orig_bbox_auto_run_and_bulk_flag_on_save() {
    let mut b = tests_support::auto_box("car");
    b.orig_bbox = Some([-5.0, 10.0, 50.0, 50.0]);
    b.auto.auto_label = Some("truck".into());
    b.auto.auto_score = Some(0.8);
    let mut f = LabelFile {
        boxes: vec![b],
        auto_run: Some(AutoRun {
            at: "2026-10-22T00:00:00Z".into(),
            labeler: "mm-gdino-tiny + rfdetr-large".into(),
            classes: vec!["person".into(), "car".into()],
        }),
        bulk_accepted: true,
        ..LabelFile::default()
    };
    let n = normalize(f.clone(), &classes(), 640, 480, "t").unwrap();
    assert_eq!(
        n.boxes[0].orig_bbox,
        Some([0.0, 10.0, 50.0, 50.0]),
        "clamped"
    );
    assert_eq!(n.auto_run, f.auto_run, "kept as sent");
    assert!(!n.bulk_accepted, "only the bulk accept sets it");
    let v = serde_json::to_value(&n).unwrap();
    assert_eq!(v["boxes"][0]["auto_label"], "truck");
    assert_eq!(v["auto_run"]["labeler"], "mm-gdino-tiny + rfdetr-large");
    assert_eq!(
        v["auto_run"]["classes"],
        serde_json::json!(["person", "car"])
    );
    assert!(v.get("bulk_accepted").is_none());
    assert_eq!(serde_json::from_value::<LabelFile>(v).unwrap(), n);
    // Equal to the box (after clamping): dropped.
    f.boxes[0].orig_bbox = Some([10.0, 10.0, 50.0, 50.0]);
    let n = normalize(f.clone(), &classes(), 640, 480, "t").unwrap();
    assert_eq!(n.boxes[0].orig_bbox, None);
    f.boxes[0].orig_bbox = Some([f32::INFINITY, 0.0, 1.0, 1.0]);
    assert!(normalize(f.clone(), &classes(), 640, 480, "t").is_err());
    f.boxes[0].orig_bbox = None;
    f.boxes[0].auto.auto_score = Some(1.5);
    assert!(normalize(f.clone(), &classes(), 640, 480, "t").is_err());
    f.boxes[0].auto.auto_score = None;
    f.boxes[0].auto.auto_label = Some(String::new());
    assert!(normalize(f.clone(), &classes(), 640, 480, "t").is_err());
    f.boxes[0].auto.auto_label = None;
    f.auto_run.as_mut().unwrap().classes.push("a\nb".into());
    let e = normalize(f.clone(), &classes(), 640, 480, "t").unwrap_err();
    assert!(e.to_string().contains("auto_run"), "{e}");
    f.auto_run.as_mut().unwrap().classes = vec!["x".repeat(201)];
    assert!(normalize(f.clone(), &classes(), 640, 480, "t").is_err());
    f.auto_run.as_mut().unwrap().classes = vec!["c".into(); MAX_AUTO_RUN_CLASSES + 1];
    let e = normalize(f.clone(), &classes(), 640, 480, "t").unwrap_err();
    assert!(e.to_string().contains("classes"), "{e}");
    f.auto_run.as_mut().unwrap().classes.clear();
    f.auto_run.as_mut().unwrap().labeler = "x".repeat(201);
    let e = normalize(f, &classes(), 640, 480, "t").unwrap_err();
    assert!(e.to_string().contains("auto_run"), "{e}");
}

#[test]
fn auto_run_classes_cover_a_later_run() {
    let r = |c: &[&str]| AutoRun {
        at: "t".into(),
        labeler: "l".into(),
        classes: c.iter().map(|s| (*s).to_string()).collect(),
    };
    let want = |c: &[&str]| c.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
    assert!(
        r(&[]).covers(&want(&["person", "anything"])),
        "old files: everything"
    );
    assert!(r(&["Person", "car"]).covers(&want(&["person"])));
    assert!(r(&["person", "car"]).covers(&want(&["CAR", "person"])));
    assert!(!r(&["person"]).covers(&want(&["person", "dog"])));
    assert!(r(&["person"]).covers(&[]));
    // An old file without the field reads as an empty list and writes none.
    let old: AutoRun = serde_json::from_str(r#"{"at":"t","labeler":"l"}"#).unwrap();
    assert!(old.classes.is_empty());
    assert!(!serde_json::to_string(&old).unwrap().contains("classes"));
}

#[test]
fn revisions_update_and_checked_writes() {
    let dir = std::env::temp_dir().join(format!("bop-labels-rev-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("a.labels.json");
    assert_eq!(revision(&p).unwrap(), "");
    assert_eq!(read_with_revision(&p).unwrap(), (None, String::new()));
    // A checked write against "no file yet".
    let f = LabelFile::default();
    assert_eq!(
        write_checked(&p, Some(""), |_| Ok(f.clone())).unwrap().file,
        f
    );
    let r1 = revision(&p).unwrap();
    assert_eq!(r1.len(), 16);
    assert_eq!(
        read_with_revision(&p).unwrap(),
        (Some(f.clone()), r1.clone())
    );
    // A stale revision writes nothing and names the current one.
    let g = LabelFile {
        status: Status::Skipped,
        ..LabelFile::default()
    };
    let stale = write_checked(&p, Some(""), |_| Ok(g.clone()));
    assert!(matches!(stale, Err(NotWritten::Conflict(now)) if now == r1));
    assert_eq!(read(&p).unwrap(), Some(f));
    // update: None leaves the file, Some writes it; the revision follows the bytes.
    assert!(
        !update(&p, |cur| {
            assert!(cur.is_some());
            Ok(None)
        })
        .unwrap()
    );
    assert_eq!(revision(&p).unwrap(), r1);
    assert!(update(&p, |_| Ok(Some(g.clone()))).unwrap());
    let r2 = revision(&p).unwrap();
    assert_ne!(r1, r2);
    let checked = write_checked(&p, Some(&r2), |stored| {
        assert_eq!(stored, Some(&g));
        Ok(LabelFile::default())
    });
    assert_eq!(checked.unwrap().aside, None);
    // An error inside update writes nothing.
    assert!(update(&p, |_| -> Result<Option<LabelFile>> { bail!("no") }).is_err());
    assert_eq!(revision(&p).unwrap(), r1);
    let missing = dir.join("b.labels.json");
    assert!(
        update(&missing, |cur| {
            assert!(cur.is_none());
            Ok(Some(g.clone()))
        })
        .unwrap()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A box a labelers run dismissed.
fn dismissed(label: &str) -> LabelBox {
    LabelBox {
        state: BoxState::Rejected,
        reason: Some(bulk::DISMISSED_REASON.into()),
        ..tests_support::auto_box(label)
    }
}

#[test]
fn a_dismissed_box_is_rejected_evidence_of_nothing() {
    let plain = LabelBox {
        state: BoxState::Rejected,
        ..tests_support::auto_box("dog")
    };
    let f = LabelFile {
        boxes: vec![dismissed("car"), plain],
        ..LabelFile::default()
    };
    assert_eq!(f.rejected().count(), 2);
    let neg: Vec<&str> = f.hard_negatives().map(|b| b.label.as_str()).collect();
    assert_eq!(neg, ["dog"]);
    // The reason alone is not a dismissal.
    let mut restored = dismissed("car");
    restored.state = BoxState::Accepted;
    assert!(!restored.is_dismissed());
}

#[test]
fn a_decision_on_a_dismissed_box_clears_the_reason() {
    let save = |b: LabelBox, status: Status| {
        let f = LabelFile {
            status,
            boxes: vec![b],
            ..LabelFile::default()
        };
        normalize(f, &classes(), 640, 480, "t")
            .unwrap()
            .boxes
            .remove(0)
    };
    // Left alone: it stays dismissed.
    assert!(save(dismissed("car"), Status::Reviewed).is_dismissed());
    // Accepted.
    let mut b = dismissed("car");
    b.state = BoxState::Accepted;
    assert_eq!(save(b, Status::Reviewed).reason, None);
    // Pending again.
    let mut b = dismissed("car");
    b.state = BoxState::Pending;
    assert_eq!(save(b, Status::Unreviewed).reason, None);
    // Rejected by a reviewer with a reason: a negative like any other.
    let mut b = dismissed("car");
    b.reject_reason = Some(RejectReason::IrGlare);
    let b = save(b, Status::Reviewed);
    assert_eq!(b.reason, None);
    assert_eq!(
        LabelFile {
            boxes: vec![b],
            ..LabelFile::default()
        }
        .hard_negatives()
        .count(),
        1
    );
}

#[test]
fn a_frame_with_a_dismissed_box_is_not_settled_by_its_triage() {
    let mut sure = tests_support::auto_box("dog");
    sure.auto.triage = Some(Triage::Accept);
    let mut f = LabelFile {
        boxes: vec![sure],
        ..LabelFile::default()
    };
    assert!(auto_accept_eligible(&f));
    f.boxes.push(dismissed("car"));
    assert!(!auto_accept_eligible(&f));
    // Another kind of reject does not keep it out.
    f.boxes[1].reason = Some(bulk::LOW_SCORE_REASON.into());
    assert!(auto_accept_eligible(&f));
}

#[test]
fn likely_and_audit_stay_off_the_json_when_false_and_old_files_load() {
    let b = tests_support::auto_box("car");
    let v = serde_json::to_value(&b).unwrap();
    assert!(v.get("likely").is_none() && v.get("audit").is_none());
    let back: LabelBox = serde_json::from_value(v).unwrap();
    assert!(!back.auto.likely && !back.auto.audit);
    let mut set = tests_support::auto_box("car");
    set.auto.likely = true;
    let v = serde_json::to_value(&set).unwrap();
    assert_eq!(v["likely"], true);
    assert!(
        !serde_json::from_value::<LabelBox>(v)
            .unwrap()
            .auto
            .is_empty()
    );
}

#[test]
fn a_box_cannot_be_both_likely_and_an_audit_sample() {
    let mut b = tests_support::auto_box("car");
    b.auto.likely = true;
    b.auto.audit = true;
    let f = LabelFile {
        boxes: vec![b],
        ..LabelFile::default()
    };
    let e = normalize(f, &classes(), 640, 480, "t").unwrap_err();
    assert!(format!("{e:#}").contains("likely and audit"), "{e:#}");
}

#[test]
fn audit_verdicts_count_only_a_look_at_the_box() {
    let audit = |state: BoxState| {
        let mut b = tests_support::auto_box("car");
        b.state = state;
        b.auto.audit = true;
        b
    };
    assert_eq!(audit(BoxState::Pending).audit_verdict(), None);
    assert_eq!(audit(BoxState::Accepted).audit_verdict(), Some(true));
    assert_eq!(audit(BoxState::Rejected).audit_verdict(), Some(false));
    let mut rest = audit(BoxState::Rejected);
    rest.reason = Some(REST_REASON.into());
    assert_eq!(rest.audit_verdict(), Some(false), "the box was on screen");
    for reason in [bulk::LOW_SCORE_REASON, bulk::OTHER_CLASS_REASON] {
        let mut b = audit(BoxState::Rejected);
        b.reason = Some(reason.into());
        assert_eq!(b.audit_verdict(), None, "{reason}");
    }
    for why in [RejectReason::Duplicate, RejectReason::TooSmall] {
        let mut b = audit(BoxState::Rejected);
        b.reject_reason = Some(why);
        assert_eq!(b.audit_verdict(), None);
    }
    let mut other = audit(BoxState::Accepted);
    other.auto.audit = false;
    assert_eq!(other.audit_verdict(), None);
}

#[test]
fn retention_keeps_a_persons_work_and_nothing_else() {
    let pending = LabelBox {
        label: "car".into(),
        bbox: [1.0, 1.0, 50.0, 50.0],
        source: Source::Auto,
        score: Some(0.4),
        state: BoxState::Pending,
        origin: None,
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: AutoInfo::default(),
    };
    let file = |b: Vec<LabelBox>| LabelFile {
        boxes: b,
        ..LabelFile::default()
    };
    let edit = |e: &dyn Fn(&mut LabelBox)| {
        let mut b = pending.clone();
        e(&mut b);
        file(vec![b])
    };
    let rejected = |why: &str| {
        edit(&|b| {
            b.state = BoxState::Rejected;
            b.reason = Some(why.to_string());
        })
    };
    // What a machine wrote: an empty run, pending boxes, its dismissals and bulk rejects.
    assert!(!LabelFile::default().has_human_decision());
    assert!(
        !LabelFile {
            auto_run: Some(AutoRun {
                at: "t".into(),
                labeler: "gdino".into(),
                classes: Vec::new(),
            }),
            ..LabelFile::default()
        }
        .has_human_decision()
    );
    assert!(!file(vec![pending.clone()]).has_human_decision());
    for why in [
        bulk::LOW_SCORE_REASON,
        bulk::OTHER_CLASS_REASON,
        bulk::DISMISSED_REASON,
        bulk::SPOT_DISMISSED_REASON,
        bulk::SIZE_FLOOR_REASON,
        stacks::DUPLICATE_REASON,
    ] {
        let mut f = rejected(why);
        if why == stacks::DUPLICATE_REASON {
            f.boxes[0].reject_reason = Some(RejectReason::Duplicate);
        }
        assert!(!f.has_human_decision(), "{why}");
    }
    assert!(
        !edit(&|b| {
            b.state = BoxState::Accepted;
            b.reason = Some(spots::PARKED_REASON.to_string());
        })
        .has_human_decision()
    );
    // What a person did.
    for f in [
        LabelFile {
            status: Status::Reviewed,
            ..LabelFile::default()
        },
        LabelFile {
            status: Status::Skipped,
            ..LabelFile::default()
        },
        LabelFile {
            reviewed_at: Some("t".into()),
            ..LabelFile::default()
        },
        LabelFile {
            empty_confirmed: true,
            ..LabelFile::default()
        },
        LabelFile {
            overlaps_checked: true,
            ..LabelFile::default()
        },
        edit(&|b| b.state = BoxState::Accepted),
        edit(&|b| b.state = BoxState::Rejected),
        edit(&|b| b.source = Source::Human),
        edit(&|b| b.orig_bbox = Some([0.0, 0.0, 9.0, 9.0])),
        edit(&|b| b.difficult = true),
        rejected(REST_REASON),
    ] {
        assert!(f.has_human_decision(), "{f:?}");
    }
}

#[test]
fn a_frame_is_never_deleted_past_a_save_and_unreadable_labels_protect_it() {
    let dir = std::env::temp_dir().join(format!("bop-prot-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("a.labels.json");
    assert!(!is_protected(&p), "no label file");
    assert_eq!(unless_protected(&p, || 7), Removal::Done(7));
    write(&p, &LabelFile::default()).unwrap();
    assert!(!is_protected(&p));
    write(
        &p,
        &LabelFile {
            status: Status::Reviewed,
            ..LabelFile::default()
        },
    )
    .unwrap();
    assert_eq!(unless_protected(&p, || 7), Removal::Protected);
    std::fs::write(&p, b"garbled").unwrap();
    assert!(is_protected(&p));
    assert_eq!(
        path_of_frame(Path::new("d/x_1.jpg")),
        Path::new("d/x_1.labels.json")
    );
    let _ = std::fs::remove_dir_all(dir);
}

/// What a save sends in the tests below.
fn skipped() -> LabelFile {
    LabelFile {
        status: Status::Skipped,
        ..LabelFile::default()
    }
}

/// The file names beside `path`, sorted, the lock file aside.
fn beside(path: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n != LOCK_FILE)
        .collect();
    v.sort();
    v
}

/// A stored file of `bytes` that a save must leave alone, with and without its revision:
/// `refused` is the answer, and nothing beside it is made.
fn never_replaced(tag: &str, bytes: &[u8], refused: fn(&NotWritten) -> bool) {
    let dir = crate::test_dirs::TempDir::new(tag);
    let p = dir.join("a.labels.json");
    std::fs::write(&p, bytes).unwrap();
    let revision = revision_of(Some(bytes));
    for expected in [None, Some(revision.as_str())] {
        let e = write_checked(&p, expected, |stored| {
            assert!(stored.is_none());
            Ok(skipped())
        })
        .expect_err("saved over it");
        assert!(refused(&e), "{expected:?}: {e:?}");
        assert_eq!(std::fs::read(&p).unwrap(), bytes, "{expected:?}");
        assert_eq!(beside(&p), ["a.labels.json"], "{expected:?}");
    }
}

/// D1: a file that cannot be read is never replaced or moved. One over the size a label file
/// is read to fails the same way on every system.
#[test]
fn a_save_leaves_a_label_file_it_cannot_read() {
    let big = vec![b' '; usize::try_from(MAX_LABEL_FILE_BYTES).unwrap() + 1];
    never_replaced("labels-unreadable", &big, |e| {
        matches!(e, NotWritten::Unreadable(_))
    });
}

/// The same for one the system refuses to open.
#[cfg(unix)]
#[test]
fn a_save_leaves_a_label_file_it_may_not_open() {
    use std::os::unix::fs::PermissionsExt as _;
    let mode = |p: &Path, m: u32| {
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
    };
    let dir = crate::test_dirs::TempDir::new("labels-denied");
    let p = dir.join("a.labels.json");
    write(&p, &LabelFile::default()).unwrap();
    let (before, rev) = (std::fs::read(&p).unwrap(), revision(&p).unwrap());
    mode(&p, 0o000);
    if std::fs::read(&p).is_ok() {
        return; // root reads it anyway
    }
    for expected in [None, Some(rev.as_str())] {
        let e = write_checked(&p, expected, |_| Ok(skipped())).expect_err("saved over it");
        assert!(matches!(e, NotWritten::Unreadable(_)), "{e:?}");
    }
    mode(&p, 0o600);
    assert_eq!(std::fs::read(&p).unwrap(), before);
    assert_eq!(beside(&p), ["a.labels.json"]);
}

/// D1: a newer build's file is whole, not damaged: whether this build can parse the rest or
/// not, it is neither replaced nor set aside, and every reader says it is newer.
#[test]
fn a_save_leaves_a_label_file_of_a_newer_version() {
    for text in [
        r#"{"version": 2, "status": "reviewed", "boxes": []}"#,
        r#"{"version": 2, "status": {"by": "ann"}, "boxes": {"0": "car"}}"#,
        r#"{"boxes": "packed", "version": 4294967296}"#,
    ] {
        never_replaced("labels-newer", text.as_bytes(), |e| {
            matches!(e, NotWritten::Newer(_))
        });
        let e = parse(Path::new("a"), text.as_bytes()).unwrap_err();
        assert!(e.to_string().contains("is newer than this build"), "{e}");
    }
    // No newer version: a damaged file, whatever else is wrong with it.
    for text in [
        "",
        "{",
        r#"{"version": 1, "boxes": 3}"#,
        r#"{"version": "2"}"#,
        r#"{"version": 2, "boxes": ["#,
        "[]x",
    ] {
        let r = parse_bytes(text.as_bytes());
        assert!(matches!(r, Err(Unparsed::Damaged(_))), "{text}: {r:?}");
    }
}

/// D1: a file that does not parse is kept beside the new one, byte for byte, once per content.
#[test]
fn a_save_sets_a_damaged_label_file_aside_first() {
    let dir = crate::test_dirs::TempDir::new("labels-damaged");
    let p = dir.join("a.labels.json");
    let damaged = br#"{"version": 1, "status": "reviewed", "boxes": [{"la"#;
    let rev = revision_of(Some(damaged));
    for expected in [None, Some(rev.as_str())] {
        std::fs::write(&p, damaged).unwrap();
        let done = write_checked(&p, expected, |stored| {
            assert!(stored.is_none());
            Ok(skipped())
        })
        .unwrap();
        let aside = done.aside.expect("set aside");
        assert_eq!(std::fs::read(&aside).unwrap(), damaged);
        assert_eq!(read(&p).unwrap(), Some(skipped()));
        let names = beside(&p);
        assert_eq!(names.len(), 2, "{names:?}");
        assert!(names[1].starts_with("a.labels.json.corrupt-"), "{names:?}");
    }
    // A stale revision stays a conflict: nothing is written or set aside.
    std::fs::write(&p, b"other damage").unwrap();
    let e = write_checked(&p, Some(&rev), |_| Ok(skipped())).unwrap_err();
    assert!(matches!(e, NotWritten::Conflict(_)), "{e:?}");
    assert_eq!(std::fs::read(&p).unwrap(), b"other damage");
    assert_eq!(beside(&p).len(), 2);
}

/// D1: when no copy can be kept, or the sent file is refused, the damaged file stays and
/// nothing is made beside it.
#[test]
fn a_damaged_label_file_stays_when_the_save_does_not_go_ahead() {
    let dir = crate::test_dirs::TempDir::new("labels-damaged-kept");
    let p = dir.join("a.labels.json");
    std::fs::write(&p, b"damaged").unwrap();
    let rev = revision(&p).unwrap();
    for expected in [None, Some(rev.as_str())] {
        let full = |_: &Path, _: &[u8]| Err(std::io::Error::other("disk full"));
        let e =
            write_checked_with(&p, expected, |_| Ok(skipped()), &full).expect_err("saved over it");
        assert!(matches!(e, NotWritten::NotSetAside(_)), "{e:?}");
        let e = write_checked(&p, expected, |_| bail!("no")).unwrap_err();
        assert!(matches!(e, NotWritten::Invalid(_)), "{e:?}");
        assert_eq!(std::fs::read(&p).unwrap(), b"damaged");
        assert_eq!(beside(&p), ["a.labels.json"]);
    }
}

/// D1: an aside is no label file, no stray image and nothing retention deletes, and the
/// frame it lies beside still ages out.
#[test]
fn a_damaged_file_set_aside_is_taken_for_nothing_else() {
    use bulk::test_support::put_frame;
    let dir = crate::test_dirs::TempDir::new("labels-aside-walks");
    let rel = put_frame(&dir, "20261021T010203004Z_a", None, vec![]);
    let frame = Frame::resolve(&dir, &rel).unwrap();
    std::fs::write(&frame.labels, b"damaged").unwrap();
    let done = write_checked(&frame.labels, None, |_| Ok(LabelFile::default())).unwrap();
    let aside = done.aside.expect("set aside");
    let scan = scan_labels(&dir);
    let listed: Vec<&String> = scan.files.iter().map(|(rel, _)| rel).collect();
    assert_eq!(listed, [&rel]);
    assert!(scan.orphans.is_empty(), "{scan:?}");
    let found = strays::find(&dir);
    assert_eq!((found.count, found.unlisted), (0, 0), "{found:?}");
    crate::retention::prune_dataset(&dir, 0, 1).unwrap();
    assert!(!frame.jpg.exists() && !frame.labels.exists());
    assert_eq!(std::fs::read(aside).unwrap(), b"damaged");
}

/// D2: an overlap suggestion stored with too long a reason reads shortened, so its frame
/// saves; the revision is of the bytes as they are.
#[test]
fn a_stored_reason_that_is_too_long_no_longer_blocks_the_save() {
    let dir = crate::test_dirs::TempDir::new("labels-long-why");
    let p = dir.join("a.labels.json");
    let long = overlaps::Suggestion {
        a: [0.0, 0.0, 40.0, 40.0],
        b: [5.0, 5.0, 25.0, 25.0],
        verdict: overlaps::Verdict::Unclear,
        why: "detecteur_\u{e9} ".repeat(60),
        kept_score: None,
        other_score: None,
        low_confidence: false,
        weak: false,
    };
    let stored = LabelFile {
        overlap_suggestions: vec![long.clone()],
        ..LabelFile::default()
    };
    write(&p, &stored).unwrap();
    let bytes = std::fs::read(&p).unwrap();
    let (served, rev) = read_with_revision(&p).unwrap();
    let served = served.unwrap();
    assert_eq!(rev, revision_of(Some(&bytes)));
    let why = &served.overlap_suggestions[0].why;
    assert!(why.chars().count() <= overlaps::MAX_WHY_LEN, "{why}");
    assert!(long.why.starts_with(why.trim_end_matches('\u{2026}')));
    let done = write_checked(&p, Some(&rev), |_| {
        normalize(served.clone(), &classes(), 64, 48, "now")
    });
    assert_eq!(
        done.unwrap().file.overlap_suggestions,
        served.overlap_suggestions
    );
}

/// A label file in the dataset layout under a new folder: (dataset folder, its path).
fn laid_out_label_file(tag: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("bop-labels-{tag}-{}", uuid::Uuid::new_v4()));
    let day = dir.join("ir/cam/2026-10-22");
    std::fs::create_dir_all(&day).unwrap();
    (dir, day.join(format!("x{LABELS_SUFFIX}")))
}

fn add_a_box(path: &Path) {
    update(path, |cur| {
        let mut f = cur.unwrap_or_default();
        f.boxes.push(tests_support::auto_box("person"));
        Ok(Some(f))
    })
    .unwrap();
}

/// The other process of [`two_processes_never_lose_each_others_writes`]; idle in a normal run.
#[test]
fn label_lock_child() {
    if let (Ok(path), Ok(n)) = (
        std::env::var("BOP_TEST_LABEL_LOCK_FILE"),
        std::env::var("BOP_TEST_LABEL_LOCK_WRITES"),
    ) {
        for _ in 0..n.parse::<usize>().unwrap() {
            add_a_box(Path::new(&path));
        }
    }
}

#[test]
fn two_processes_never_lose_each_others_writes() {
    const WRITES: usize = 150;
    let (dir, path) = laid_out_label_file("two-processes");
    let children: Vec<_> = (0..2)
        .map(|_| {
            std::process::Command::new(std::env::current_exe().unwrap())
                .args(["collect::labels::tests::label_lock_child", "--exact"])
                .env("BOP_TEST_LABEL_LOCK_FILE", &path)
                .env("BOP_TEST_LABEL_LOCK_WRITES", WRITES.to_string())
                .stdout(std::process::Stdio::null())
                .spawn()
                .unwrap()
        })
        .collect();
    for mut c in children {
        assert!(c.wait().unwrap().success());
    }
    let boxes = read(&path).unwrap().unwrap().boxes.len();
    assert_eq!(boxes, 2 * WRITES, "writes of the other process were lost");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_write_waits_for_the_lock_another_handle_holds() {
    let (dir, path) = laid_out_label_file("two-handles");
    std::fs::create_dir_all(&dir).unwrap();
    let held = std::fs::File::create(dir.join(".labels.lock")).unwrap();
    fs4::FileExt::try_lock(&held).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let p = path.clone();
    std::thread::spawn(move || {
        add_a_box(&p);
        tx.send(()).unwrap();
    });
    assert!(
        rx.recv_timeout(std::time::Duration::from_millis(300))
            .is_err(),
        "the write went past a held lock"
    );
    fs4::FileExt::unlock(&held).unwrap();
    rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
    assert_eq!(read(&path).unwrap().unwrap().boxes.len(), 1);
    let _ = std::fs::remove_dir_all(dir);
}

/// A lock another process holds for long is busy, not broken: the next write must wait for it
/// again. Treating a timeout as a failure ran every write of the next minute with no lock, and
/// lost writes on a slow disk.
#[test]
fn a_lock_that_stayed_held_is_not_given_up_on() {
    let (dir, path) = laid_out_label_file("busy-lock");
    std::fs::create_dir_all(&dir).unwrap();
    let held = std::fs::File::create(dir.join(".labels.lock")).unwrap();
    fs4::FileExt::try_lock(&held).unwrap();
    assert!(folder_lock(&path, Duration::from_millis(20)).is_none());
    let listed = |p: &Path| NO_FOLDER_LOCK.lock_recover().contains_key(&lock_path(p));
    assert!(!listed(&path), "a busy lock was given up on");
    fs4::FileExt::unlock(&held).unwrap();
    assert!(folder_lock(&path, Duration::from_secs(5)).is_some());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_lock_sits_at_the_dataset_root_whatever_the_day() {
    let root = Path::new("data").join("dataset");
    let label = root.join("ir/cam/2026-10-22/x.labels.json");
    assert_eq!(lock_path(&label), root.join(LOCK_FILE));
    let label = root.join("day/ir/2026-10-22/x.labels.json");
    assert_eq!(lock_path(&label), root.join(LOCK_FILE), "a camera named ir");
    // Outside the layout: beside the file.
    let flat = Path::new("some").join("where").join("x.labels.json");
    assert_eq!(
        lock_path(&flat),
        Path::new("some").join("where").join(LOCK_FILE)
    );
}

#[test]
fn a_save_goes_on_where_locks_fail_and_warns_once() {
    let (dir, path) = laid_out_label_file("no-lock");
    // Something at the lock's path that cannot be opened as a file.
    std::fs::create_dir(dir.join(LOCK_FILE)).unwrap();
    add_a_box(&path);
    add_a_box(&path);
    assert_eq!(read(&path).unwrap().unwrap().boxes.len(), 2);
    // The folder is remembered, so the warning above was the only one.
    assert!(!folder_lock_failed(&lock_path(&path)));
    let revision = revision(&path).unwrap();
    write_checked(&path, Some(&revision), |_| Ok(LabelFile::default())).unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

#[cfg(unix)]
#[test]
fn a_read_only_dataset_root_still_saves_in_a_writable_day_folder() {
    use std::os::unix::fs::PermissionsExt;
    let (dir, path) = laid_out_label_file("read-only-root");
    let mode = |m: u32| std::fs::Permissions::from_mode(m);
    std::fs::set_permissions(&dir, mode(0o555)).unwrap();
    let denied = std::fs::File::create(dir.join("probe")).is_err();
    add_a_box(&path);
    std::fs::set_permissions(&dir, mode(0o755)).unwrap();
    assert_eq!(read(&path).unwrap().unwrap().boxes.len(), 1);
    // Root writes anywhere: then the lock simply worked.
    if denied {
        assert!(!folder_lock_failed(&lock_path(&path)), "remembered");
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_lock_held_too_long_gives_way_to_the_save_and_comes_back() {
    let (dir, path) = laid_out_label_file("held");
    let lock = lock_path(&path);
    let held = std::fs::File::create(&lock).unwrap();
    fs4::FileExt::try_lock(&held).unwrap();
    let wait = Duration::from_millis(30);
    let start = Instant::now();
    assert!(folder_lock(&path, wait).is_none());
    assert!(start.elapsed() >= wait);
    // Only one long wait: the next write still tries the lock, for a moment.
    let start = Instant::now();
    assert!(folder_lock(&path, 2 * HELD_WAIT).is_none());
    assert!(start.elapsed() >= HELD_WAIT);
    assert!(start.elapsed() < 2 * HELD_WAIT);
    add_a_box(&path);
    // The holder gone, the lock works again, and the next long wait is a full one.
    fs4::FileExt::unlock(&held).unwrap();
    assert!(folder_lock(&path, wait).is_some());
    assert!(!LONG_HELD.lock().unwrap().contains(&lock));
    let _ = std::fs::remove_dir_all(dir);
}

/// D6: a delete whose lock stays held does not happen, and tells the saves nothing: their next wait
/// is still the long one.
#[test]
fn a_delete_gives_way_to_a_held_lock_and_leaves_the_saves_alone() {
    let (dir, path) = laid_out_label_file("held-delete");
    let lock = lock_path(&path);
    let held = std::fs::File::create(&lock).unwrap();
    fs4::FileExt::try_lock(&held).unwrap();
    let mut ran = false;
    assert_eq!(unless_protected(&path, || ran = true), Removal::Busy);
    assert!(!ran);
    assert!(!LONG_HELD.lock().unwrap().contains(&lock));
    assert!(!NO_FOLDER_LOCK.lock().unwrap().contains_key(&lock));
    // A thread asked to stop does not wait. It may wait behind another test ([`WRITE_LOCK`]), but not
    // every time.
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    crate::collect::bind_stop(Some(stop));
    let at_once = || {
        let start = Instant::now();
        assert_eq!(unless_protected(&path, || ()), Removal::Busy);
        start.elapsed() < DELETE_LOCK_WAIT
    };
    assert!((0..50).any(|_| at_once()));
    crate::collect::bind_stop(None);
    fs4::FileExt::unlock(&held).unwrap();
    assert_eq!(unless_protected(&path, || 7), Removal::Done(7));
    let _ = std::fs::remove_dir_all(dir);
}

/// A save that found no lock to be had leaves the lock untried for a while. A delete tries it all
/// the same: by now another process may hold it.
#[test]
fn a_delete_tries_the_lock_a_save_gave_up_on() {
    let (dir, path) = laid_out_label_file("retry-delete");
    let lock = lock_path(&path);
    assert!(folder_lock_failed(&lock));
    let held = std::fs::File::create(&lock).unwrap();
    fs4::FileExt::try_lock(&held).unwrap();
    assert_eq!(unless_protected(&path, || 7), Removal::Busy);
    fs4::FileExt::unlock(&held).unwrap();
    assert_eq!(unless_protected(&path, || 7), Removal::Done(7));
    let _ = std::fs::remove_dir_all(dir);
}

/// Windows says "not found" for every file of a share that is gone. That is no word on the label
/// file, so nothing is deleted while its folder cannot be looked at.
#[test]
fn nothing_is_deleted_in_a_folder_that_is_gone() {
    let (dir, path) = laid_out_label_file("gone-folder");
    assert_eq!(unless_protected(&path, || 7), Removal::Done(7));
    std::fs::remove_dir(path.parent().unwrap()).unwrap();
    assert_eq!(unless_protected(&path, || 7), Removal::Away);
    // The dataset folder too: no lock can be had, which says nothing of locks in that folder.
    std::fs::remove_dir_all(&dir).unwrap();
    let lock = lock_path(&path);
    let got = take_folder_lock(&lock, Duration::ZERO, || true);
    assert!(matches!(got, FolderLock::Away));
    assert_eq!(unless_protected(&path, || 7), Removal::Away);
    assert!(!NO_FOLDER_LOCK.lock_recover().contains_key(&lock));
}

/// `TrainLock`'s history: a child spawned at that moment shares the lock's open file until it
/// execs, so a lock released by closing alone can look held. Run without the guard's unlock,
/// this fails.
#[cfg(unix)]
#[test]
fn a_child_spawned_at_the_wrong_moment_does_not_keep_the_lock() {
    let (dir, path) = laid_out_label_file("fork");
    let stop = std::sync::atomic::AtomicBool::new(false);
    let mut held = 0;
    std::thread::scope(|s| {
        for _ in 0..3 {
            s.spawn(|| {
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let _ = std::process::Command::new("/bin/sh")
                        .args(["-c", "true"])
                        .status();
                }
            });
        }
        for _ in 0..5000 {
            let folder = folder_lock(&path, Duration::ZERO);
            let missed = folder.is_none();
            let _guard = WriteGuard {
                _folder: folder,
                _process: WRITE_LOCK.lock_recover(),
            };
            if missed {
                held += 1;
                // Back on the lock for the next round.
                NO_FOLDER_LOCK.lock().unwrap().remove(&lock_path(&path));
            }
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
    });
    assert_eq!(
        held, 0,
        "of 5000 locks taken at once, this many looked held"
    );
    let _ = std::fs::remove_dir_all(dir);
}

/// EACCES on the folder must not read as a camera with no spot memory: the next write would
/// forget its parked spots.
#[cfg(unix)]
#[test]
fn a_spots_store_that_cannot_be_reached_is_an_error_not_an_empty_store() {
    use std::os::unix::fs::PermissionsExt;
    let (dir, _) = laid_out_label_file("spots");
    let folder = dir.join(spots::SPOTS_DIR);
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("cam.json"), b"{}").unwrap();
    let mode = |m: u32| std::fs::Permissions::from_mode(m);
    std::fs::set_permissions(&folder, mode(0o000)).unwrap();
    let denied = std::fs::read_dir(&folder).is_err();
    let read = spots::read(&dir, "cam");
    std::fs::set_permissions(&folder, mode(0o755)).unwrap();
    // Root reads everything: nothing to show then.
    assert!(!denied || read.is_err(), "{read:?}");
    let _ = std::fs::remove_dir_all(dir);
}

/// `<stem>.jpg` and `<stem>.json` in `day`.
fn frame_files(day: &Path, stem: &str) {
    std::fs::create_dir_all(day).unwrap();
    std::fs::write(day.join(format!("{stem}.jpg")), b"x").unwrap();
    let rec = serde_json::to_vec(&record()).unwrap();
    std::fs::write(day.join(format!("{stem}.json")), rec).unwrap();
}

/// Every way of asking for `rel` agrees: a walker of its own, the shared `walker`, and the
/// one-off calls; the paths are canonical on both sides. Returns whether it resolved.
fn agree(dir: &Path, walker: &mut layout::Walker<'_>, rel: &str) -> bool {
    let one_off = Frame::resolve(dir, rel);
    let fresh = Frame::resolve_in(&mut layout::Walker::new(dir), rel);
    assert_eq!(one_off, fresh, "{rel}: a new walker");
    assert_eq!(
        one_off,
        Frame::resolve_in(walker, rel),
        "{rel}: a used walker"
    );
    for ext in ["jpg", "json"] {
        assert_eq!(
            layout::resolve(dir, rel, ext),
            walker.resolve(rel, ext),
            "{rel}: .{ext}"
        );
    }
    one_off.is_some()
}

#[test]
fn a_walker_answers_what_resolve_answers() {
    let tmp = std::env::temp_dir().join(format!("bop-walker-{}", uuid::Uuid::new_v4()));
    let dir = tmp.join("data");
    let day = dir.join("ir/cam/2026-10-22");
    frame_files(&day, "plain");
    // A leaf missing, a leaf that is a folder, a label file that is one.
    frame_files(&day, "no-sidecar");
    std::fs::remove_file(day.join("no-sidecar.json")).unwrap();
    frame_files(&day, "no-image");
    std::fs::remove_file(day.join("no-image.jpg")).unwrap();
    frame_files(&day, "folder-jpg");
    std::fs::remove_file(day.join("folder-jpg.jpg")).unwrap();
    std::fs::create_dir(day.join("folder-jpg.jpg")).unwrap();
    frame_files(&day, "folder-json");
    std::fs::remove_file(day.join("folder-json.json")).unwrap();
    std::fs::create_dir(day.join("folder-json.json")).unwrap();
    frame_files(&day, "folder-labels");
    std::fs::create_dir(day.join("folder-labels.labels.json")).unwrap();
    // A day "folder" that is a file.
    std::fs::write(dir.join("ir/cam/2026-10-25"), b"x").unwrap();

    let mut walker = layout::Walker::new(&dir);
    let at = |d: &str, stem: &str| format!("{d}/{stem}.jpg");
    assert!(agree(&dir, &mut walker, &at("ir/cam/2026-10-22", "plain")));
    for refused in [
        at("ir/cam/2026-10-22", "gone"),
        at("ir/cam/2026-10-22", "no-sidecar"),
        at("ir/cam/2026-10-22", "no-image"),
        at("ir/cam/2026-10-22", "folder-jpg"),
        at("ir/cam/2026-10-22", "folder-json"),
        at("ir/cam/2026-10-22", "folder-labels"),
        at("ir/cam/2026-01-01", "plain"),
        at("ir/nobody/2026-10-22", "plain"),
        at("ir/cam/2026-10-25", "plain"),
        "ir/cam/2026-10-22/plain.json".to_string(),
        "ir/cam/2026-10-22/plain.labels.json".to_string(),
        "../data/ir/cam/2026-10-22/plain.jpg".to_string(),
        "ir/../ir/cam/plain.jpg".to_string(),
    ] {
        assert!(!agree(&dir, &mut walker, &refused), "{refused}");
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let outside = tmp.join("outside");
        frame_files(&outside.join("day"), "plain");
        frame_files(&outside.join("cam/2026-10-22"), "plain");
        frame_files(&outside.join("scene/cam/2026-10-22"), "plain");
        // Folders a symlink takes outside the root.
        symlink(outside.join("day"), dir.join("ir/cam/2026-10-23")).unwrap();
        symlink(outside.join("cam"), dir.join("ir/out-cam")).unwrap();
        symlink(outside.join("scene"), dir.join("night")).unwrap();
        // Folders a symlink keeps inside: they work, with the real path.
        symlink(&day, dir.join("ir/cam/2026-10-24")).unwrap();
        symlink(dir.join("ir/cam"), dir.join("ir/in-cam")).unwrap();
        symlink(dir.join("ir"), dir.join("day")).unwrap();
        // Leaves.
        frame_files(&day, "link-jpg");
        std::fs::remove_file(day.join("link-jpg.jpg")).unwrap();
        symlink(day.join("plain.jpg"), day.join("link-jpg.jpg")).unwrap();
        frame_files(&day, "link-json");
        std::fs::remove_file(day.join("link-json.json")).unwrap();
        symlink(day.join("plain.json"), day.join("link-json.json")).unwrap();
        frame_files(&day, "link-out");
        std::fs::remove_file(day.join("link-out.jpg")).unwrap();
        symlink(outside.join("day/plain.jpg"), day.join("link-out.jpg")).unwrap();
        frame_files(&day, "dangling");
        std::fs::remove_file(day.join("dangling.jpg")).unwrap();
        symlink(day.join("nothing"), day.join("dangling.jpg")).unwrap();
        frame_files(&day, "link-labels");
        symlink("/etc/hosts", day.join("link-labels.labels.json")).unwrap();

        let mut walker = layout::Walker::new(&dir);
        for refused in [
            at("ir/cam/2026-10-23", "plain"),
            at("ir/out-cam/2026-10-22", "plain"),
            at("night/cam/2026-10-22", "plain"),
            at("ir/cam/2026-10-22", "link-jpg"),
            at("ir/cam/2026-10-22", "link-json"),
            at("ir/cam/2026-10-22", "link-out"),
            at("ir/cam/2026-10-22", "dangling"),
            at("ir/cam/2026-10-22", "link-labels"),
        ] {
            assert!(!agree(&dir, &mut walker, &refused), "{refused}");
        }
        let real = dir
            .canonicalize()
            .unwrap()
            .join("ir/cam/2026-10-22/plain.jpg");
        for inside in [
            at("ir/cam/2026-10-24", "plain"),
            at("ir/in-cam/2026-10-22", "plain"),
            at("day/cam/2026-10-22", "plain"),
        ] {
            assert!(agree(&dir, &mut walker, &inside), "{inside}");
            let frame = Frame::resolve_in(&mut walker, &inside).unwrap();
            assert_eq!(frame.jpg, real);
        }
        // The root itself behind a symlink.
        let alias = tmp.join("alias");
        symlink(&dir, &alias).unwrap();
        let mut walker = layout::Walker::new(&alias);
        assert!(agree(
            &alias,
            &mut walker,
            &at("ir/cam/2026-10-22", "plain")
        ));
        assert!(!agree(
            &alias,
            &mut walker,
            &at("night/cam/2026-10-22", "plain")
        ));
    }

    // No root: nothing resolves.
    let none = tmp.join("no-such-folder");
    let mut walker = layout::Walker::new(&none);
    assert!(!agree(
        &none,
        &mut walker,
        &at("ir/cam/2026-10-22", "plain")
    ));
    let _ = std::fs::remove_dir_all(tmp);
}

#[test]
fn one_cameras_label_files_are_what_filtering_all_of_them_gives() {
    let tmp = std::env::temp_dir().join(format!("bop-camera-{}", uuid::Uuid::new_v4()));
    let dir = tmp.join("data");
    for (scene, camera, date, stem) in [
        ("ir", "cam", "2026-10-21", "a"),
        ("ir", "cam", "2026-10-22", "b"),
        ("day", "cam", "2026-10-21", "c"),
        ("ir", "other", "2026-10-21", "d"),
        ("ir", "BadName", "2026-10-21", "e"),
        ("ir", "cam", "not-a-date", "f"),
    ] {
        let day = dir.join(scene).join(camera).join(date);
        frame_files(&day, stem);
        write(
            &day.join(format!("{stem}{LABELS_SUFFIX}")),
            &LabelFile::default(),
        )
        .unwrap();
    }
    #[cfg(unix)]
    {
        // A camera or day folder that is a symlink is no folder of the dataset; a scene folder
        // is listed through one (`Frame::resolve` refuses its frames later).
        use std::os::unix::fs::symlink;
        let scene = tmp.join("outside/scene");
        let day = scene.join("cam/2026-10-21");
        frame_files(&day, "x");
        let file = day.join(format!("x{LABELS_SUFFIX}"));
        write(&file, &LabelFile::default()).unwrap();
        symlink(&scene, dir.join("night")).unwrap();
        symlink(scene.join("cam"), dir.join("ir/linked")).unwrap();
        symlink(&day, dir.join("ir/cam/2026-10-23")).unwrap();
    }
    let all = label_files(&dir);
    let through_scene = usize::from(cfg!(unix));
    assert_eq!(all.len(), 4 + through_scene, "{all:?}");
    for camera in ["cam", "other", "linked", "nobody", "BadName", "bad-name"] {
        let filtered: Vec<_> = all
            .iter()
            .filter(|(rel, _)| rel.split('/').nth(1) == Some(camera))
            .cloned()
            .collect();
        assert_eq!(camera_label_files(&dir, camera), filtered, "{camera}");
    }
    assert_eq!(camera_label_files(&dir, "cam").len(), 3 + through_scene);
    // A name from a client reaches no path.
    for bad in ["..", "../..", "cam/..", "", "."] {
        assert!(camera_label_files(&dir, bad).is_empty(), "{bad}");
    }
    assert!(camera_label_files(&tmp.join("no-such-folder"), "cam").is_empty());
    let _ = std::fs::remove_dir_all(tmp);
}

#[test]
fn a_label_file_keeps_its_frame_by_the_listing_or_by_a_look() {
    let dir = std::env::temp_dir().join(format!("bop-listing-{}", uuid::Uuid::new_v4()));
    let day = dir.join("ir/cam/2026-10-22");
    frame_files(&day, "kept");
    frame_files(&day, "orphan");
    std::fs::remove_file(day.join("orphan.jpg")).unwrap();
    frame_files(&day, "folder");
    std::fs::remove_file(day.join("folder.jpg")).unwrap();
    std::fs::create_dir(day.join("folder.jpg")).unwrap();
    frame_files(&day, "linked");
    std::fs::remove_file(day.join("linked.jpg")).unwrap();
    for stem in ["kept", "orphan", "folder", "linked"] {
        write(
            &day.join(format!("{stem}{LABELS_SUFFIX}")),
            &LabelFile::default(),
        )
        .unwrap();
    }
    let linked = cfg!(unix);
    #[cfg(unix)]
    std::os::unix::fs::symlink(day.join("kept.jpg"), day.join("linked.jpg")).unwrap();
    let scan = scan_labels(&dir);
    let rels = |l: &[(String, PathBuf)]| -> Vec<String> {
        l.iter()
            .map(|(r, _)| r.rsplit('/').next().unwrap().to_string())
            .collect()
    };
    // A symlinked image is a file to `is_file` (Frame::resolve refuses it later).
    let (mut files, mut orphans) = (vec!["kept.jpg"], vec!["folder.jpg", "orphan.jpg"]);
    if linked {
        files.push("linked.jpg");
    } else {
        orphans.push("linked.jpg");
    }
    // Both lists come by name, as the day folder is listed.
    orphans.sort_unstable();
    assert_eq!(rels(&scan.files), files);
    assert_eq!(rels(&scan.orphans), orphans);
    let _ = std::fs::remove_dir_all(dir);
}
