//! Tests of the auto-label preview ([`super`]): the time estimate, the frames counted and left out,
//! and the warnings.

use super::super::{FrameFilter, VlmSize};
use super::*;

fn request() -> AutolabelRequest {
    AutolabelRequest::new(FrameFilter::default())
}

fn sam3() -> AutolabelRequest {
    let mut r = request();
    r.sam3 = true;
    r.gdino = None;
    r
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

fn preview(r: &AutolabelRequest, c: &Counts) -> AutolabelPreview {
    AutolabelPreview::new(r, "d".into(), "l".into(), 9, c, vec![], vec![])
}

fn unreviewed(n: usize) -> StatusSplit {
    StatusSplit {
        unreviewed: n,
        ..StatusSplit::default()
    }
}

fn reviewed(n: usize) -> StatusSplit {
    StatusSplit {
        reviewed: n,
        ..StatusSplit::default()
    }
}

#[test]
fn the_estimate_uses_the_measured_rates_and_names_the_hardware() {
    let e = estimate(&sam3(), 20, 100, 0).unwrap();
    assert!(near(e.seconds_per_frame, 6.0), "2 s + 0.2 s x 20: {e:?}");
    assert!(near(e.total_seconds, 600.0), "{e:?}");
    assert!(e.text.contains("a GTX 1070 Ti"), "{}", e.text);
    assert!(e.text.contains("20 phrases"), "{}", e.text);
    assert!(e.text.contains("before the VLM check"), "{}", e.text);
    assert!(e.before_vlm);

    let mut r = request();
    r.vlm = None;
    let e = estimate(&r, 20, 1000, 0).unwrap();
    assert!(near(e.seconds_per_frame, 0.55), "phrases do not count");
    assert!(near(e.total_seconds, 550.0), "{e:?}");
    assert!(!e.before_vlm && !e.text.contains("VLM"), "{}", e.text);
    assert!(!e.text.contains("slower"), "{}", e.text);

    r.vlm = Some(VlmSize::Qwen2b);
    r.gdino = Some(GdinoSize::Large);
    let e = estimate(&r, 20, 1, 0).unwrap();
    assert!(e.text.contains("measured with tiny"), "{}", e.text);
}

#[test]
fn frames_skipped_by_the_marker_stay_skipped_at_a_new_sam3_threshold() {
    let c = Counts {
        matched: unreviewed(7),
        taken: unreviewed(4),
        skipped_done: 3,
        ..Counts::default()
    };
    let says = |p: &AutolabelPreview| {
        p.warnings
            .iter()
            .any(|w| w.contains("not the SAM 3 threshold") && w.contains("again=1"))
    };
    let mut r = sam3();
    r.sam3_threshold = 0.45;
    let p = preview(&r, &c);
    assert!(says(&p), "{p:?}");
    assert!(
        p.warnings.iter().any(|w| w.contains("those 3 frames")),
        "{p:?}"
    );
    assert!(!says(&preview(&request(), &c)), "not a SAM 3 run");
    let none = Counts {
        matched: unreviewed(7),
        taken: unreviewed(7),
        ..Counts::default()
    };
    assert!(!says(&preview(&r, &none)), "nothing was skipped");
}

#[test]
fn no_measured_rate_means_no_estimate() {
    let mut r = request();
    r.gdino = None;
    assert_eq!(estimate(&r, 20, 10, 0), None, "RF-DETR L alone");
    let mut m = request();
    m.with_model = Some("mine".into());
    assert_eq!(estimate(&m, 20, 10, 0), None);
    let c = Counts {
        matched: unreviewed(1),
        taken: unreviewed(1),
        ..Counts::default()
    };
    let p = preview(&m, &c);
    assert!(p.summary.contains("No time estimate"), "{}", p.summary);
    assert!(p.summary.starts_with("1 frame matches"), "{}", p.summary);
}

#[test]
fn a_limit_below_the_matches_is_called_a_partial_pass() {
    let c = Counts {
        matched: reviewed(809),
        taken: reviewed(200),
        ..Counts::default()
    };
    let r = request();
    let p = preview(&r, &c);
    assert_eq!((p.matched, p.taken, p.over_limit), (809, 200, 609));
    assert_eq!(p.limit, 200, "the limit is reported, never changed");
    assert!(
        p.warnings[0].starts_with("Partial pass: limit 200"),
        "{p:?}"
    );
    assert!(p.warnings[0].contains("Raise Limit to 809"), "{p:?}");
    assert!(p.warnings[0].contains("next ones"), "{p:?}");
    assert!(p.warnings[1].contains("200 reviewed frames"), "{p:?}");
    assert!(p.warnings[1].contains("leave exports"), "{p:?}");

    // With again=1 a rerun starts from the same frames.
    let again = AutolabelRequest::new(FrameFilter::parse("again=1", "any").unwrap());
    let p = preview(&again, &c);
    assert!(p.warnings[0].contains("same frames first"), "{p:?}");

    // Nothing over the limit: no warning about it.
    let c = Counts {
        matched: reviewed(150),
        taken: reviewed(100),
        skipped_done: 50,
        ..Counts::default()
    };
    let p = preview(&r, &c);
    assert_eq!(p.over_limit, 0);
    assert!(!p.warnings.iter().any(|w| w.contains("Partial")), "{p:?}");
}

#[test]
fn more_frames_than_one_run_can_take_are_said_so() {
    let c = Counts {
        matched: reviewed(MAX_LIMIT + 5),
        taken: reviewed(MAX_LIMIT),
        ..Counts::default()
    };
    let p = preview(&request(), &c);
    assert!(p.warnings[0].contains("Raise Limit to 20000"), "{p:?}");
    assert!(p.warnings[0].contains("the most one run can"), "{p:?}");
}

#[test]
fn reviewed_frames_with_the_vlm_off_warn_that_lone_finds_cannot_reopen() {
    let c = Counts {
        matched: reviewed(5),
        taken: reviewed(5),
        ..Counts::default()
    };
    let says = |p: &AutolabelPreview| p.warnings.iter().any(|w| w.contains("only one labeler"));
    let mut r = request();
    assert!(!says(&preview(&r, &c)), "the VLM is on");
    r.vlm = None;
    assert!(says(&preview(&r, &c)));
    let u = Counts {
        matched: unreviewed(5),
        taken: unreviewed(5),
        ..Counts::default()
    };
    assert!(!says(&preview(&r, &u)), "no reviewed frame in scope");
}

#[test]
fn unreviewed_frames_carry_no_reopen_warning_and_notes_stay() {
    let c = Counts {
        matched: unreviewed(5),
        taken: unreviewed(5),
        ..Counts::default()
    };
    let note = vec!["no training record".to_string()];
    let p = AutolabelPreview::new(&request(), "d".into(), "l".into(), 9, &c, vec![], note);
    assert_eq!(p.warnings, ["no training record"]);
}

#[test]
fn nothing_to_do_says_why() {
    let r = request();
    let p = AutolabelPreview::new(
        &r,
        "D:/data".into(),
        "l".into(),
        9,
        &Counts::default(),
        vec![],
        vec![],
    );
    assert!(p.summary.starts_with("No frame matches"), "{}", p.summary);
    assert!(p.summary.contains("D:/data"), "{}", p.summary);

    let c = Counts {
        matched: reviewed(3),
        skipped_done: 3,
        unreadable: 2,
        ..Counts::default()
    };
    let p = preview(&r, &c);
    assert_eq!((p.taken, p.over_limit), (0, 0));
    assert!(!p.summary.contains("Time:"), "{}", p.summary);
    assert!(p.warnings[0].contains("again=1"), "{p:?}");
    assert!(
        p.warnings[1].contains("2 files or folders could not be read"),
        "{p:?}"
    );

    let c = Counts {
        matched: reviewed(1),
        skipped_trained: 1,
        ..Counts::default()
    };
    let p = preview(&r, &c);
    assert!(p.warnings[0].contains("trained on 1 frame."), "{p:?}");
}
