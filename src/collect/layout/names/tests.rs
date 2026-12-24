//! Tests of the names ([`super`]): the stems of every time zone, and what a walk looks at on disk.

use super::super::tests::tmp;
use super::*;

#[test]
fn stems_of_every_zone_are_valid_paths() {
    let at = |s: &str| chrono::DateTime::parse_from_rfc3339(s).unwrap().to_utc();
    let zone = |s: &str| s.parse::<crate::clock::Zone>().unwrap();
    // The new stems, with the longest request id, and the old UTC one.
    let id = "x".repeat(MAX_ID_LEN);
    for ok in [
        format!("day/cam/2026-11-16/20261116T140211583-0800_{id}.jpg"),
        format!("day/cam/2026-11-17/20261117T033211583p0530_{id}.json"),
        "day/cam/2026-11-16/20261116T220211583Z_abc.jpg".to_string(),
        "day/cam/2026-11-16/20261116T140211583-0800_imp-abcd1234-00001.jpg".to_string(),
    ] {
        let r = parse_rel(&ok).unwrap_or_else(|| panic!("{ok} refused"));
        assert!(crate::clock::parse_frame_stamp(&r.stem).is_some(), "{ok}");
    }
    // `+` is never written; a path holding one is refused.
    assert!(parse_rel("day/cam/2026-11-17/20261117T033211583+0530_a.jpg").is_none());
    // The folder is the stem's date, in every zone, across midnight edges.
    let instants = [
        "2026-11-17T07:59:59.999Z",
        "2026-11-17T08:00:00.000Z",
        "2026-11-16T18:29:59.999Z",
        "2026-11-16T18:30:00.000Z",
        "2026-11-16T23:59:59.999Z",
        "2026-03-08T10:00:00.000Z",
        "2026-11-01T08:30:00.000Z",
    ];
    for z in [
        "utc",
        "local",
        "America/Los_Angeles",
        "Asia/Kolkata",
        "+14:00",
        "-12:00",
    ] {
        for i in instants {
            let (z, t) = (zone(z), at(i));
            let date = day_folder(z, t);
            let stem = format!("{}_{}", z.frame_stamp(t), safe_id("req-1"));
            let rel = format!("night/cam/{date}/{stem}.jpg");
            let r = parse_rel(&rel).unwrap_or_else(|| panic!("{rel} refused"));
            assert_eq!(
                Some(r.date.replace('-', "").as_str()),
                r.stem.get(..8),
                "{rel}"
            );
            assert_eq!(crate::clock::parse_frame_stamp(&r.stem), Some(t), "{rel}");
        }
    }
    let la = zone("America/Los_Angeles");
    assert_eq!(day_folder(la, at("2026-11-17T07:59:59.999Z")), "2026-11-16");
    assert_eq!(day_folder(la, at("2026-11-17T08:00:00Z")), "2026-11-17");
    assert_eq!(
        day_folder(crate::clock::Zone::Utc, at("2026-11-17T07:59:59Z")),
        "2026-11-17"
    );
}

#[test]
fn a_walker_looks_at_a_day_folder_once() {
    let dir = tmp("walker-days");
    let rel = |date: &str, stem: &str| format!("ir/cam/{date}/{stem}.jpg");
    let day = dir.join("ir/cam/2026-10-22");
    std::fs::create_dir_all(&day).unwrap();
    for stem in ["a", "b"] {
        std::fs::write(day.join(format!("{stem}.jpg")), b"x").unwrap();
    }
    let mut w = Walker::new(&dir);
    assert!(w.resolve(&rel("2026-10-22", "a"), "jpg").is_some());
    assert!(w.resolve(&rel("2026-10-22", "b"), "jpg").is_some());
    assert!(w.resolve(&rel("2026-10-22", "gone"), "jpg").is_none());
    assert_eq!(w.day_lookups, 1, "a folder that is there");
    // A folder that is not there costs one failed look, not one per frame.
    let mut w = Walker::new(&dir);
    for i in 0..50 {
        assert!(
            w.resolve(&rel("2026-10-23", &format!("f{i}")), "jpg")
                .is_none()
        );
    }
    assert_eq!(w.day_lookups, 1, "a folder that is gone");
    // The threads of a walk share what the root cost; each keeps its own days.
    let clone = w.clone();
    assert_eq!(clone.root, w.root);
    assert!(w.resolve(&rel("2026-10-22", "a"), "jpg").is_some());
    assert_eq!(w.day_lookups, 2, "another folder");
    let _ = std::fs::remove_dir_all(&dir);
}
