//! Tests of the closer look at loose labels ([`super`]): the candidates' file, the crops, the bound
//! and the preview's words.

use super::*;
use crate::collect::labels::overlaps::Det as ZoomDet;

fn frame(rel: &str, loose: Vec<Loose>) -> FrameCandidates {
    FrameCandidates {
        rel: rel.into(),
        image: PathBuf::from(format!("{rel}.jpg")),
        width: 640,
        height: 480,
        camera: "cam".into(),
        day: "2026-10-01".into(),
        dets: vec![SavedDet {
            label: "car".into(),
            score: 0.9,
            bbox: [1.0, 2.0, 3.0, 4.0],
        }],
        loose,
    }
}

fn pair(x: f32) -> Loose {
    Loose {
        target: [x, 10.0, x + 50.0, 60.0],
        target_label: "car".into(),
        class: "car".into(),
        det: [x + 5.0, 5.0, x + 40.0, 70.0],
        det_score: 0.8,
    }
}

#[test]
fn candidates_append_per_fold_and_read_back() {
    let d = std::env::temp_dir().join(format!("bop-tighten-{}", uuid::Uuid::new_v4()));
    let mut warnings = Vec::new();
    assert!(read(&d, &mut warnings).unwrap().is_empty(), "no file: none");
    let a = frame("day/cam/2026-10-01/a.jpg", vec![pair(0.0), pair(100.0)]);
    let b = frame("day/cam/2026-10-02/b.jpg", vec![pair(200.0)]);
    append(&d, std::slice::from_ref(&a)).unwrap();
    append(&d, &[]).unwrap();
    append(&d, std::slice::from_ref(&b)).unwrap();
    // A torn line (a crash mid-write) is left out with a warning.
    let path = d.join(CANDIDATES_FILE);
    let mut t = std::fs::read_to_string(&path).unwrap();
    t.push_str("{\"rel\":\"x\"\n");
    std::fs::write(&path, t).unwrap();
    let back = read(&d, &mut warnings).unwrap();
    assert_eq!(back, vec![a, b]);
    assert_eq!(warnings.len(), 1);
    assert_eq!(count(&back), 3);
    let _ = std::fs::remove_dir_all(&d);
}

/// Audit 2026-11 (QA-261): a fold's append that failed midway (disk full) leaves a torn last
/// line; the next fold's records start on a line of their own, so only the torn record is
/// lost, not the first new one glued to it. A damaged byte costs its own line, not the file.
#[test]
fn an_append_after_a_torn_line_keeps_the_new_record() {
    let d = std::env::temp_dir().join(format!("bop-tighten-{}", uuid::Uuid::new_v4()));
    let a = frame("day/cam/2026-10-01/a.jpg", vec![pair(0.0)]);
    let b = frame("day/cam/2026-10-02/b.jpg", vec![pair(200.0)]);
    let c = frame("day/cam/2026-10-03/c.jpg", vec![pair(300.0)]);
    append(&d, std::slice::from_ref(&a)).unwrap();
    let path = d.join(CANDIDATES_FILE);
    let mut t = std::fs::read(&path).unwrap();
    t.extend_from_slice(b"\xff\n{\"rel\":\"torn");
    std::fs::write(&path, t).unwrap();
    append(&d, &[b.clone(), c.clone()]).unwrap();
    let mut warnings = Vec::new();
    let back = read(&d, &mut warnings).unwrap();
    assert_eq!(back, vec![a, b, c]);
    assert_eq!(
        warnings,
        vec!["a loose label's record does not parse; its frame got no closer look"; 2]
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn one_crop_per_candidate_on_the_union_and_answers_back_to_their_pair() {
    let frames = vec![
        frame("a", vec![pair(0.0), pair(100.0)]),
        frame("empty", vec![]),
        frame("b", vec![pair(200.0)]),
    ];
    let (sel, ids) = crops(&frames);
    assert_eq!(sel.len(), 2, "a frame without candidates has no crop");
    assert_eq!(ids, [(0, 0), (0, 1), (2, 0)]);
    assert_eq!(sel[0].crops[1].id, 1);
    assert_eq!(sel[0].crops[0].union, [0.0, 5.0, 50.0, 70.0]);
    assert_eq!(sel[1].crops[0].id, 2);
    assert_eq!(sel[1].jpg, PathBuf::from("b.jpg"));
    // The script's input names each crop with its union.
    let text = zoom::crop_list(&sel).unwrap();
    assert_eq!(text.lines().count(), 2);
    assert!(text.contains("\"union\":[0.0,5.0,50.0,70.0]"), "{text}");
    let car = ZoomDet {
        label: "car".into(),
        bbox: [1.0, 1.0, 9.0, 9.0],
        score: 0.7,
    };
    let place = CropPlace {
        crop: [0.0, 0.0, 60.0, 80.0],
        size: [640, 480],
    };
    let results = BTreeMap::from([
        (1, (CropResult::Boxes(vec![car.clone()]), Some(place))),
        (2, (CropResult::Unreadable, None)),
        (7, (CropResult::Boxes(vec![]), None)),
    ]);
    let (l, n) = looked(&frames, &ids, &results);
    assert_eq!(n, 1, "an unreadable frame or an unknown id is no answer");
    assert_eq!(l.len(), 1);
    assert_eq!(l[0].frame.rel, "a");
    assert_eq!(
        l[0].answers,
        vec![(
            pair(100.0),
            Look {
                dets: vec![car],
                place: Some(place)
            }
        )]
    );
}

#[test]
fn the_estimate_is_bounded_and_the_preview_promises_no_minutes() {
    // 851 frames: about 2.6 minutes at most.
    let s = estimate_seconds(851);
    assert!((150.0..200.0).contains(&s), "{s}");
    // A huge dataset: no more than the bound's crops.
    assert_eq!(
        estimate_seconds(10 * MAX_TIGHTEN_CANDIDATES),
        estimate_seconds(MAX_TIGHTEN_CANDIDATES)
    );
    assert_eq!(
        time_line(),
        "the closer look adds a minute or two to set up, then up to about a second per loose \
             label it looks at (at most 2,000)"
    );
    assert_eq!(stage_name(1), "looking closer at 1 loose label");
    assert_eq!(stage_name(148), "looking closer at 148 loose labels");
    assert!(skipped_warning().contains("--tighten"));
}

#[test]
fn the_bound_takes_the_most_confident_fold_detections_in_frame_order() {
    let scored = |x: f32, s: f32| Loose {
        det_score: s,
        ..pair(x)
    };
    let frames = vec![
        frame("b", vec![scored(0.0, 0.6), scored(100.0, 0.9)]),
        frame("a", vec![scored(0.0, 0.7)]),
        frame("c", vec![scored(0.0, 0.6), scored(100.0, 0.55)]),
    ];
    // Under the bound: all, as they were.
    assert_eq!(bound(&frames, 5), (frames.clone(), 0));
    assert_eq!(bound(&frames, 9).1, 0);
    // Three of five: 0.9, 0.7 and of the two at 0.6 the one of frame "b" (rel order), in the
    // frames' order; frame "c" goes.
    let (kept, left) = bound(&frames, 3);
    assert_eq!(left, 2);
    let got: Vec<(&str, Vec<f32>)> = kept
        .iter()
        .map(|f| {
            (
                f.rel.as_str(),
                f.loose.iter().map(|l| l.det_score).collect(),
            )
        })
        .collect();
    assert_eq!(got, [("b", vec![0.6, 0.9]), ("a", vec![0.7])]);
    assert_eq!(count(&kept), 3);
    // The same on every run.
    assert_eq!(bound(&frames, 3), (kept, 2));
    assert!(
        left_out_warning(2).contains("left 2 out"),
        "{}",
        left_out_warning(2)
    );
}
