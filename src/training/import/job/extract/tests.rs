//! Tests of the extraction's `frame` events ([`super::Found`]) and of the warning for the videos
//! that stopped at their share ([`super::capped_warning`]).

use super::*;

#[test]
fn the_capped_warning_names_counts_and_the_quota_range() {
    assert_eq!(capped_warning(&[], 5, 1500), None);
    let one = capped_warning(&[9999], 1, 1500).unwrap();
    assert!(
        one.starts_with(
            "1 of 1 video stopped at their share (9,999 frames each); the rest of that video"
        ),
        "{one}"
    );
    let range = capped_warning(&[3333, 9999, 3333], 40, 10_000).unwrap();
    assert!(
        range.starts_with(
            "3 of 40 videos stopped at their share (3,333-9,999 frames); the rest of those videos"
        ),
        "{range}"
    );
    assert!(
        range.ends_with("at most 20,000 candidate frames, at most 10,000 per video)"),
        "{range}"
    );
}

#[test]
fn extract_events_parse_with_and_without_the_source_fields() {
    let ev = serde_json::json!({"event": "frame", "file": "f_000001.jpg", "t": 1.5, "w": 640,
        "h": 360, "sw": 1920, "sh": 1080, "pts": 101.5, "n": 2537, "full": false});
    assert_eq!(
        Found::parse(&ev),
        Some(Found {
            file: "f_000001.jpg".into(),
            t: 1.5,
            pts: Some(101.5),
            n: Some(2537),
            width: 1920,
            height: 1080,
            full: false,
        })
    );
    // An event without them: the stored frame is the full one.
    let old = serde_json::json!({"event": "frame", "file": "f.jpg", "t": 2.0, "w": 48, "h": 32});
    let f = Found::parse(&old).unwrap();
    assert!(f.full && (f.width, f.height) == (48, 32) && f.pts.is_none());
    assert!(Found::parse(&serde_json::json!({"file": "f.jpg"})).is_none());
}
