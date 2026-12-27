//! Tests of the review queue ([`super`]): filters, time ranges, orders and what a frame's row says,
//! on made-up items and temporary dataset folders.

use super::super::super::layout::{self, REVIEW_QUEUE_FILE};
use super::super::super::record::{Bucket, Det, VerifyCandidate, VerifyInfo, empty_record};
use super::super::recommend;
use super::super::refine::Kind as RefineKind;
use super::super::{BoxState, Frame, LabelFile, Status, Triage};
use super::balance::{lack, weighed_need};
use super::coverage::{camera_day, tally_on};
use super::filters::REFINE_KINDS;
use super::labelled::over_days_on;
use super::walk::{Folders, build_on, listed_map_on};
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn item(frame: &str, ts: &str, u: Uncertainty) -> Item {
    Item {
        frame: frame.into(),
        timestamp: ts.into(),
        scene: "ir".into(),
        camera: "cam".into(),
        model: "m".into(),
        buckets: vec![],
        status: Status::Unreviewed,
        queued: true,
        uncertainty: u,
        event_rank: None,
        random_pick: false,
    }
}

fn u(margin: Option<f32>, disagreement: bool, suppressed: usize) -> Uncertainty {
    Uncertainty {
        margin,
        disagreement,
        suppressed,
        relabel: None,
        auto_review: 0,
        likely_boxes: 0,
        repeats_only: false,
        overlap_strength: 0,
        agreed_boxes: 0,
        refine_strength: 0,
        refine_open: 0,
        balance: None,
        need: None,
    }
}

#[test]
fn relabel_disagreements_come_first_then_fewer_flagged_boxes() {
    let relabel = Uncertainty {
        relabel: Some("model m: 1 new box".into()),
        ..u(None, false, 0)
    };
    let auto = Uncertainty {
        auto_review: 2,
        ..u(Some(0.3), false, 0)
    };
    let mut items = vec![
        item("plain", "9", u(Some(0.3), false, 0)),
        item("closest", "0", u(Some(0.0), false, 0)),
        item("auto", "0", auto),
        item("relabel", "0", relabel),
    ];
    sort_items(&mut items);
    let order: Vec<&str> = items.iter().map(|i| i.frame.as_str()).collect();
    assert_eq!(order, ["relabel", "closest", "plain", "auto"]);
    // A repeat-only frame goes last, even with a re-label disagreement.
    let repeats = Uncertainty {
        repeats_only: true,
        relabel: Some("x".into()),
        ..u(Some(0.0), true, 9)
    };
    items.push(item("repeats", "9", repeats));
    sort_items(&mut items);
    assert_eq!(items.last().unwrap().frame, "repeats");
    // From a label file.
    let mut f = LabelFile {
        disagreement: Some("x".into()),
        ..LabelFile::default()
    };
    let mut b = super::super::tests_support::auto_box("dog");
    b.auto.triage = Some(super::super::Triage::Review);
    f.boxes.push(b.clone());
    b.state = super::super::BoxState::Accepted;
    f.boxes.push(b);
    let x = u(None, false, 0).with_labels(Some(&f));
    assert_eq!((x.relabel.as_deref(), x.auto_review), (Some("x"), 1));
}

#[test]
fn queue_ordering() {
    let mut items = vec![
        item("none", "9", u(None, true, 9)),
        item("far", "1", u(Some(0.4), false, 0)),
        item("near-old", "1", u(Some(0.021), false, 0)),
        item("near-new", "2", u(Some(0.019), false, 0)),
        item("near-dis", "0", u(Some(0.02), true, 0)),
        item("near-dis-sup", "0", u(Some(0.02), true, 3)),
        item("closest", "0", u(Some(0.0), false, 0)),
    ];
    sort_items(&mut items);
    let order: Vec<&str> = items.iter().map(|i| i.frame.as_str()).collect();
    assert_eq!(
        order,
        [
            "closest",
            "near-dis-sup",
            "near-dis",
            "near-new",
            "near-old",
            "far",
            "none"
        ]
    );
    assert_eq!(next_after(&items, None, None).unwrap().1.frame, "closest");
    assert_eq!(next_after(&items, Some("far"), None).unwrap().0, 6);
    let (i, it, wrapped) = next_after(&items, Some("none"), None).unwrap();
    assert_eq!(
        (i, it.frame.as_str(), wrapped),
        (0, "closest", true),
        "wraps"
    );
    assert_eq!(
        next_after(&items, Some("gone"), None).unwrap(),
        (0, &items[0], false)
    );
    let one = &items[..1];
    assert_eq!(
        next_after(one, Some("closest"), None).unwrap(),
        (0, &one[0], true)
    );
    assert!(next_after(&[], None, None).is_none());
    assert!(next_after(&[], Some("x"), None).is_none());
}

#[test]
fn then_keeps_the_place_of_a_frame_a_save_took_out() {
    let items: Vec<Item> = ["a", "b", "c", "d"]
        .iter()
        .map(|f| item(f, "0", u(None, false, 0)))
        .collect();
    let at = |after: Option<&str>, then: Option<&str>| {
        let (i, it, wrapped) = next_after(&items, after, then).unwrap();
        (i, it.frame.clone(), wrapped)
    };
    // `after` listed: next after it, `then` ignored, wrapping as before.
    assert_eq!(at(Some("b"), Some("a")), (2, "c".into(), false));
    assert_eq!(at(Some("d"), Some("b")), (0, "a".into(), true));
    // `after` gone (saved out of the list), `then` listed: on `then` itself, never wrapped.
    assert_eq!(at(Some("saved"), Some("c")), (2, "c".into(), false));
    assert_eq!(at(Some("saved"), Some("d")), (3, "d".into(), false));
    assert_eq!(at(Some("saved"), Some("a")), (0, "a".into(), false));
    // `then` alone: the place of the frame on screen.
    assert_eq!(at(None, Some("b")), (1, "b".into(), false));
    // Neither listed: the first.
    assert_eq!(at(Some("saved"), Some("gone")), (0, "a".into(), false));
    assert_eq!(at(None, Some("gone")), (0, "a".into(), false));
    assert_eq!(at(None, None), (0, "a".into(), false));
    assert!(next_after(&[], Some("x"), Some("y")).is_none());
}

#[test]
fn uncertainty_from_the_sidecar() {
    let mut r = empty_record();
    r.threshold = 0.5;
    let d = |l: &str, s: f32| Det {
        label: l.into(),
        score: s,
        bbox: [0.0, 0.0, 1.0, 1.0],
    };
    assert_eq!(Uncertainty::of(&r), u(None, false, 0));
    r.raw = vec![d("person", 0.9), d("person", 0.52), d("dog", 0.7)];
    r.below_threshold = vec![d("cat", 0.44)];
    let x = Uncertainty::of(&r);
    assert!((x.margin.unwrap() - 0.06).abs() < 1e-6, "{x:?}");
    r.verify = Some(VerifyInfo {
        candidates: vec![VerifyCandidate {
            label: "dog".into(),
            score: 0.7,
            bbox: [0.0; 4],
            outcome: "rejected".into(),
        }],
        ..VerifyInfo::default()
    });
    assert!(Uncertainty::of(&r).disagreement);
}

#[test]
fn filters_from_the_query() {
    // In UTC, the zone of `Filters::default()` (the process's zone is no test's to read).
    let q = |pairs: &[(&str, &str)]| {
        Filters::from_query_in(
            &pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect(),
            crate::clock::Zone::Utc,
        )
    };
    assert_eq!(q(&[]).unwrap(), Filters::default());
    // `order` is the Review tab route's alone: bulk actions and auto-label runs that pass
    // a page's query on keep the uncertainty order, and a bad value refuses nothing here.
    for order in ["recommended", "uncertain", "nonsense"] {
        let f = q(&[("order", order)]).unwrap();
        assert_eq!(f.order, Order::Uncertain, "{order}");
        assert_eq!(f, Filters::default(), "{order}");
    }
    assert_eq!(Filters::default().order, Order::Uncertain);
    let f = q(&[
        ("bucket", "near_threshold"),
        ("scene", "ir"),
        ("status", "any"),
        ("source", "all"),
        ("camera", "drive"),
    ])
    .unwrap();
    assert_eq!(f.bucket, Some(Bucket::NearThreshold));
    assert_eq!(f.status, StatusFilter::Any);
    assert_eq!(f.source, QueueSource::All);
    assert!(q(&[("bucket", "nope")]).unwrap_err().contains("bucket"));
    assert!(q(&[("scene", "dusk")]).unwrap_err().contains("scene"));
    assert!(q(&[("status", "done")]).unwrap_err().contains("status"));
    assert!(q(&[("source", "x")]).unwrap_err().contains("source"));
    assert_eq!(
        q(&[("auto", "none")]).unwrap().auto,
        Some(AutoFilter::Never)
    );
    assert_eq!(
        q(&[("auto", "accept")]).unwrap().auto,
        Some(AutoFilter::Accept)
    );
    assert_eq!(q(&[("auto", "")]).unwrap().auto, None);
    assert_eq!(
        q(&[("auto", "overlaps")]).unwrap().auto,
        Some(AutoFilter::Overlaps)
    );
    assert_eq!(q(&[("auto", "both")]).unwrap().auto, Some(AutoFilter::Both));
    assert!(q(&[("auto", "maybe")]).unwrap_err().contains("auto"));
    assert_eq!(q(&[("bucket", "")]).unwrap().bucket, None);
    let set = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<BTreeSet<_>>();
    assert_eq!(
        q(&[("label", " fire hydrant ")]).unwrap().label,
        set(&["fire hydrant"])
    );
    assert_eq!(
        q(&[("label", "dog, ,cat,dog,")]).unwrap().label,
        set(&["cat", "dog"]),
        "a comma list, empty items ignored"
    );
    assert!(q(&[("label", "")]).unwrap().label.is_empty());
    assert!(q(&[("label", " , ")]).unwrap().label.is_empty());
    assert!(q(&[("label", "dog,a\u{7}b")]).is_err());
    let e = q(&[("label", "a\u{7}b")]).unwrap_err();
    assert!(
        e.contains("label") && e.contains("not a valid class name"),
        "{e}"
    );
    assert!(q(&[("label", &"x".repeat(65))]).is_err());
}

/// Unix milliseconds of an RFC 3339 time.
fn ms_of(t: &str) -> i64 {
    chrono::DateTime::parse_from_rfc3339(t)
        .unwrap()
        .timestamp_millis()
}

#[test]
fn a_time_range_resolves_its_bounds_in_its_zone() {
    let la: crate::clock::Zone = "America/Los_Angeles".parse().unwrap();
    let r = |df, tf, dt, tt| TimeRange::parse(df, tf, dt, tt, la);
    let bounds = |r: TimeRange| (r.from_ms(), r.to_ms());
    // Nothing given, or only blanks: every frame, an unreadable time too.
    let any = r(Some(" "), Some(""), None, None).unwrap();
    assert!(any.is_any() && any.keeps("yesterday") && any.keeps_ms(None));
    assert_eq!(any.zone(), la);
    // Date-only ends: the From day's first instant, the To day's end (the next midnight),
    // in the zone: 2026-11-24 is PST, UTC-8.
    let day = r(Some("2026-11-24"), None, Some(" 2026-11-24 "), None).unwrap();
    assert_eq!(
        bounds(day),
        (
            Some(ms_of("2026-11-24T08:00:00Z")),
            Some(ms_of("2026-11-25T08:00:00Z"))
        )
    );
    assert!(day.keeps("2026-11-24T08:00:00.000Z") && day.keeps("2026-11-25T07:59:59.999Z"));
    assert!(!day.keeps("2026-11-24T07:59:59.999Z") && !day.keeps("2026-11-25T08:00:00Z"));
    // Another zone's offset in the sidecar is the same instant.
    assert!(day.keeps("2026-11-24T23:59:59-08:00") && !day.keeps("2026-11-25T00:00:00-08:00"));
    // A time that does not parse is out under any end.
    assert!(!day.keeps("yesterday") && !day.keeps("") && !day.keeps_ms(None));
    // One end alone: unbounded on the other side.
    let from = r(Some("2026-11-24"), None, None, None).unwrap();
    assert_eq!(bounds(from), (Some(ms_of("2026-11-24T08:00:00Z")), None));
    assert!(from.keeps("2099-01-01T00:00:00Z") && !from.keeps("2026-11-24T07:59:00Z"));
    let to = r(None, None, Some("2026-11-24"), None).unwrap();
    assert_eq!(bounds(to), (None, Some(ms_of("2026-11-25T08:00:00Z"))));
    assert!(to.keeps("1999-01-01T00:00:00Z") && !to.keeps("2026-11-25T08:00:00Z"));
    // Times: from the From minute to the end of the To minute.
    let hours = r(
        Some("2026-11-24"),
        Some("16:00"),
        Some("2026-11-24"),
        Some(" 18:00 "),
    )
    .unwrap();
    assert_eq!(
        bounds(hours),
        (
            Some(ms_of("2026-11-25T00:00:00Z")),
            Some(ms_of("2026-11-25T02:01:00Z"))
        )
    );
    assert!(hours.keeps("2026-11-25T00:00:00Z") && hours.keeps("2026-11-25T02:00:59.999Z"));
    assert!(!hours.keeps("2026-11-24T23:59:59.999Z") && !hours.keeps("2026-11-25T02:01:00Z"));
    // One minute: From and To the same.
    let minute = r(
        Some("2026-11-24"),
        Some("17:00"),
        Some("2026-11-24"),
        Some("17:00"),
    )
    .unwrap();
    assert_eq!(minute.to_ms().unwrap() - minute.from_ms().unwrap(), 60_000);
    // A time at one end only; the other end a whole day.
    let mixed = r(Some("2026-11-24"), Some("16:00"), Some("2026-11-24"), None).unwrap();
    assert_eq!(
        bounds(mixed),
        (
            Some(ms_of("2026-11-25T00:00:00Z")),
            Some(ms_of("2026-11-25T08:00:00Z"))
        )
    );
    let late = r(None, None, Some("2026-11-24"), Some("23:59")).unwrap();
    assert_eq!(late.to_ms(), Some(ms_of("2026-11-25T08:00:00Z")));
    // The fold (2026-11-01, clocks back at 02:00 PDT to 01:00 PST): the day has 25 hours;
    // 01:00 to 01:59 happen twice. From takes the first pass, To ends after the last.
    let fold = r(Some("2026-11-01"), None, Some("2026-11-01"), None).unwrap();
    assert_eq!(
        bounds(fold),
        (
            Some(ms_of("2026-11-01T07:00:00Z")),
            Some(ms_of("2026-11-02T08:00:00Z"))
        )
    );
    let on_fold = |tf, tt| r(Some("2026-11-01"), Some(tf), Some("2026-11-01"), Some(tt));
    let twice = on_fold("01:30", "01:30").unwrap();
    assert_eq!(
        bounds(twice),
        (
            Some(ms_of("2026-11-01T08:30:00Z")),
            Some(ms_of("2026-11-01T09:31:00Z"))
        )
    );
    assert!(twice.keeps("2026-11-01T08:30:00Z"), "the first 01:30 (PDT)");
    assert!(
        twice.keeps("2026-11-01T09:30:59Z"),
        "the second 01:30 (PST)"
    );
    assert!(!twice.keeps("2026-11-01T09:31:00Z"));
    // To 01:59 ends at 02:00 PST, not at the first pass (02:00 PDT, an hour earlier).
    let late = on_fold("00:00", "01:59").unwrap();
    assert_eq!(late.to_ms(), Some(ms_of("2026-11-01T10:00:00Z")));
    assert!(late.keeps("2026-11-01T09:59:59Z") && !late.keeps("2026-11-01T10:00:00Z"));
    // Off the fold a To minute is the one pass: 02:00 is PST alone.
    assert_eq!(
        on_fold("00:00", "02:00").unwrap().to_ms(),
        Some(ms_of("2026-11-01T10:01:00Z"))
    );
    // The walls decide From after To, whatever the passes: 01:30 to 01:10 is refused though
    // the first 01:30 is before the last 01:10.
    assert!(
        on_fold("01:30", "01:10")
            .unwrap_err()
            .starts_with("date_from: 2026-11-01 01:30 is after date_to 2026-11-01 01:10")
    );
    // The gap (2026-03-08, clocks forward at 02:00 PST to 03:00 PDT): the day has 23 hours;
    // 02:00 to 02:59 never happen. Either end in it is where the gap ends, 03:00 PDT
    // (10:00Z): a From of 02:30 keeps 03:00 to 03:29, a To of 02:30 ends there (no minute of
    // its own to keep).
    let gap = r(Some("2026-03-08"), None, Some("2026-03-08"), None).unwrap();
    assert_eq!(
        bounds(gap),
        (
            Some(ms_of("2026-03-08T08:00:00Z")),
            Some(ms_of("2026-03-09T07:00:00Z"))
        )
    );
    let on_gap = |tf, tt| r(Some("2026-03-08"), Some(tf), Some("2026-03-08"), Some(tt));
    let skipped = r(Some("2026-03-08"), Some("02:30"), None, None).unwrap();
    assert_eq!(skipped.from_ms(), Some(ms_of("2026-03-08T10:00:00Z")));
    assert!(skipped.keeps("2026-03-08T10:00:00Z") && !skipped.keeps("2026-03-08T09:59:59Z"));
    let to_gap = on_gap("01:00", "02:30").unwrap();
    assert_eq!(
        bounds(to_gap),
        (
            Some(ms_of("2026-03-08T09:00:00Z")),
            Some(ms_of("2026-03-08T10:00:00Z"))
        )
    );
    // Both ends in the gap: an empty range, not an error.
    let inside = on_gap("02:10", "02:50").unwrap();
    assert_eq!(inside.from_ms(), inside.to_ms());
    assert!(!inside.keeps("2026-03-08T10:00:00Z") && !inside.is_any());
    // Around the gap the minutes are as usual: 01:59 PST and 03:00 PDT.
    assert_eq!(
        bounds(on_gap("01:59", "03:00").unwrap()),
        (
            Some(ms_of("2026-03-08T09:59:00Z")),
            Some(ms_of("2026-03-08T10:01:00Z"))
        )
    );
    // A zone whose gap is at midnight (Santiago, 2026-09-06: 00:00 to 00:59 never happen, and
    // the day starts at 01:00 -03).
    let santiago: crate::clock::Zone = "America/Santiago".parse().unwrap();
    let midnight = TimeRange::parse(Some("2026-09-06"), None, Some("2026-09-05"), None, santiago);
    assert!(midnight.is_err(), "From after To by the walls");
    let day =
        TimeRange::parse(Some("2026-09-06"), None, Some("2026-09-06"), None, santiago).unwrap();
    assert_eq!(day.from_ms(), Some(ms_of("2026-09-06T04:00:00Z")));
    let before = TimeRange::parse(None, None, Some("2026-09-05"), None, santiago).unwrap();
    assert_eq!(before.to_ms(), Some(ms_of("2026-09-06T04:00:00Z")));
    // The same wall bounds in UTC are other instants.
    let utc = TimeRange::parse(
        Some("2026-11-24"),
        None,
        Some("2026-11-24"),
        None,
        crate::clock::Zone::Utc,
    )
    .unwrap();
    assert_eq!(
        bounds(utc),
        (
            Some(ms_of("2026-11-24T00:00:00Z")),
            Some(ms_of("2026-11-25T00:00:00Z"))
        )
    );
    assert_ne!(utc, day);
    // A time needs its date.
    assert_eq!(
        r(None, Some("16:00"), Some("2026-11-24"), None).unwrap_err(),
        "time_from: needs date_from (a time is of a day; pick a From day)"
    );
    assert_eq!(
        r(Some("2026-11-24"), None, None, Some("18:00")).unwrap_err(),
        "time_to: needs date_to (a time is of a day; pick a To day)"
    );
    // Bad times name their field.
    for bad in [
        "4pm",
        "24:00",
        "16:60",
        "1:05",
        "16:5",
        "16-00",
        "16:00:00",
        "1600",
        "16:0a",
        "-1:00",
        "１６:００",
    ] {
        let e = r(Some("2026-11-24"), Some(bad), None, None).unwrap_err();
        assert!(
            e.starts_with("time_from:") && e.contains("HH:MM"),
            "{bad}: {e}"
        );
        let e = r(None, None, Some("2026-11-24"), Some(bad)).unwrap_err();
        assert!(e.starts_with("time_to:"), "{bad}: {e}");
    }
    assert!(
        r(
            Some("2026-11-24"),
            Some("00:00"),
            Some("2026-11-24"),
            Some("23:59")
        )
        .is_ok()
    );
    // Bad dates and days that do not exist name their field.
    for bad in [
        "2026-1-05",
        "20261021",
        "2026/10/21",
        "21-10-2026",
        "2026-13-01",
        "2026-02-30",
        "2026-10-21T00:00",
        "yesterday",
    ] {
        let e = r(Some(bad), None, None, None).unwrap_err();
        assert!(
            e.starts_with("date_from:") && e.contains("YYYY-MM-DD"),
            "{e}"
        );
        let e = r(None, None, Some(bad), None).unwrap_err();
        assert!(e.starts_with("date_to:"), "{e}");
    }
    // A leap day exists in a leap year only.
    assert!(r(Some("2028-02-29"), None, None, None).is_ok());
    assert!(r(Some("2026-02-29"), None, None, None).is_err());
    // From after To: by days, and by times on one day (a To minute before the From one).
    assert_eq!(
        r(Some("2026-10-22"), None, Some("2026-10-21"), None).unwrap_err(),
        "date_from: 2026-10-22 is after date_to 2026-10-21; pick a From on or before the To"
    );
    assert_eq!(
        r(
            Some("2026-11-24"),
            Some("18:00"),
            Some("2026-11-24"),
            Some("16:00")
        )
        .unwrap_err(),
        "date_from: 2026-11-24 18:00 is after date_to 2026-11-24 16:00; pick a From on or \
             before the To"
    );
    let e = r(
        Some("2026-11-24"),
        Some("16:00"),
        Some("2026-11-24"),
        Some("15:59"),
    )
    .unwrap_err();
    assert!(e.starts_with("date_from: 2026-11-24 16:00 is after"), "{e}");
    let e = r(Some("2026-11-25"), Some("00:00"), Some("2026-11-24"), None).unwrap_err();
    assert!(
        e.contains("2026-11-25 00:00 is after date_to 2026-11-24;"),
        "{e}"
    );
}

#[test]
fn a_time_range_may_hold_only_the_folders_of_days_near_it() {
    let la: crate::clock::Zone = "America/Los_Angeles".parse().unwrap();
    let utc = crate::clock::Zone::Utc;
    // A folder of day D holds what a collector in UTC-12 to UTC+14 files under D: from
    // D 00:00Z - 14 h to D+1 00:00Z + 12 h.
    let any = TimeRange::any_in(la);
    assert!(any.may_hold_folder("2026-11-24") && any.may_hold_folder("x"));
    // 2026-11-24 in Los Angeles: 11-24 08:00Z to 11-25 08:00Z.
    let day = TimeRange::parse(Some("2026-11-24"), None, Some("2026-11-24"), None, la).unwrap();
    for (folder, may) in [
        ("2026-11-22", false),
        ("2026-11-23", true),
        ("2026-11-24", true),
        ("2026-11-25", true),
        ("2026-11-26", false),
    ] {
        assert_eq!(day.may_hold_folder(folder), may, "{folder}");
    }
    // A name that is not a date is read (the exact check decides).
    assert!(day.may_hold_folder("someday") && day.may_hold_folder("2026-02-30"));
    // The edges, both exclusive where the frames are: From 11-23 12:00Z is past the 22nd's
    // last instant (a UTC-12 collector's 11-22 23:59:59); To 11-21 09:59 ends at 10:00Z,
    // the 22nd's first (a UTC+14 collector's 00:00).
    let from = TimeRange::parse(Some("2026-11-23"), Some("12:00"), None, None, utc).unwrap();
    assert!(!from.may_hold_folder("2026-11-22") && from.may_hold_folder("2099-01-01"));
    let from = TimeRange::parse(Some("2026-11-23"), Some("11:59"), None, None, utc).unwrap();
    assert!(from.may_hold_folder("2026-11-22"));
    let to = TimeRange::parse(None, None, Some("2026-11-21"), Some("09:59"), utc).unwrap();
    assert!(!to.may_hold_folder("2026-11-22") && to.may_hold_folder("2000-01-01"));
    let to = TimeRange::parse(None, None, Some("2026-11-21"), Some("10:00"), utc).unwrap();
    assert!(to.may_hold_folder("2026-11-22"));
}

#[test]
fn the_time_range_from_the_query() {
    let la: crate::clock::Zone = "America/Los_Angeles".parse().unwrap();
    let q = |pairs: &[(&str, &str)]| {
        Filters::from_query_in(
            &pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect(),
            la,
        )
    };
    // Absent or empty: any time, read in the zone given.
    let any = q(&[("date_from", " "), ("time_to", "")]).unwrap().range;
    assert!(any.is_any());
    assert_eq!(any.zone(), la);
    let f = q(&[
        ("date_from", "2026-11-24"),
        ("time_from", "16:00"),
        ("date_to", "2026-11-24"),
        ("time_to", "18:00"),
    ])
    .unwrap();
    assert_eq!(
        f.range,
        TimeRange::parse(
            Some("2026-11-24"),
            Some("16:00"),
            Some("2026-11-24"),
            Some("18:00"),
            la
        )
        .unwrap()
    );
    // The errors are the range's.
    assert!(
        q(&[("time_from", "16:00")])
            .unwrap_err()
            .starts_with("time_from: needs date_from")
    );
    assert!(
        q(&[("date_to", "2026-11-24"), ("time_to", "25:00")])
            .unwrap_err()
            .starts_with("time_to:")
    );
    assert!(
        q(&[("date_from", "2026-10-22"), ("date_to", "2026-10-21")])
            .unwrap_err()
            .contains("after date_to")
    );
    // Filters compare equal only with the same range, and the same zone.
    assert_ne!(f, Filters::default());
    assert_ne!(
        q(&[]).unwrap(),
        Filters::default(),
        "Los Angeles is not UTC"
    );
}

/// Frames of `cam`, each with its sidecar time, indexed: `(day folder, stem, time)`.
fn dated_folder(dir: &Path, frames: &[(&str, &str, &str)]) {
    for (date, stem, time) in frames {
        let day = dir.join("day/cam").join(date);
        std::fs::create_dir_all(&day).unwrap();
        let mut r = empty_record();
        r.id = (*stem).into();
        r.scene = "day".into();
        r.camera = "cam".into();
        r.timestamp = (*time).into();
        r.buckets = vec![Bucket::Positive];
        r.predictions = vec![det("person")];
        r.raw = r.predictions.clone();
        std::fs::write(day.join(format!("{stem}.jpg")), b"jpg").unwrap();
        std::fs::write(
            day.join(format!("{stem}.json")),
            serde_json::to_vec(&r).unwrap(),
        )
        .unwrap();
        let line = super::super::super::record::IndexLine::of(&r, 1);
        layout::append_line(
            &day.join(layout::INDEX_FILE),
            &serde_json::to_string(&line).unwrap(),
        )
        .unwrap();
    }
}

#[test]
fn a_time_range_keeps_frames_by_their_own_time_and_the_time_orders_sort_by_time() {
    let dir = crate::test_dirs::TempDir::unmade("queue");
    // Folders named by UTC day, as a collector whose zone was UTC names them; the reviewer's
    // zone is Los Angeles (PST, UTC-8, in late November). `utc` sits in the 25th's folder
    // but was taken on the 24th at 17:00 there; `early` in the 24th's folder on the 23rd.
    dated_folder(
        &dir,
        &[
            ("2026-11-24", "early", "2026-11-24T03:00:00.000Z"),
            ("2026-11-24", "a", "2026-11-24T18:00:00.000Z"),
            ("2026-11-25", "utc", "2026-11-25T01:00:00.000Z"),
            ("2026-11-25", "b", "2026-11-25T09:00:00.000Z"),
            ("2026-11-25", "tie1", "2026-11-25T10:00:00.000Z"),
            ("2026-11-26", "tie2", "2026-11-25T10:00:00.000Z"),
            ("2026-11-26", "c", "2026-11-26T20:00:00.000Z"),
            ("2026-11-26", "bad", "yesterday"),
        ],
    );
    let la: crate::clock::Zone = "America/Los_Angeles".parse().unwrap();
    let all = Filters {
        source: QueueSource::All,
        status: StatusFilter::Any,
        range: TimeRange::any_in(la),
        ..Filters::default()
    };
    let in_zone = |zone, df, tf, dt, tt, order| Filters {
        range: TimeRange::parse(df, tf, dt, tt, zone).unwrap(),
        order,
        ..all.clone()
    };
    let with = |df, tf, dt, tt| in_zone(la, df, tf, dt, tt, Order::Uncertain);
    let stems = |q: &Queue| -> Vec<String> {
        q.items
            .iter()
            .map(|i| {
                let file = i.frame.rsplit('/').next().unwrap();
                file.trim_end_matches(".jpg").to_string()
            })
            .collect()
    };
    let sorted = |q: &Queue| {
        let mut s = stems(q);
        s.sort();
        s
    };
    // The span is of the frames' own days in the zone, `early`'s 23rd to `c`'s 26th.
    let span = Some(DaySpan {
        first: "2026-11-23".into(),
        last: "2026-11-26".into(),
    });
    let every = build(&dir, &all);
    assert_eq!(every.items.len(), 8, "no range: an unreadable time too");
    assert_eq!(every.dates, span);
    // In UTC the same frames span the folders' days.
    assert_eq!(
        build(
            &dir,
            &Filters {
                range: TimeRange::any_in(crate::clock::Zone::Utc),
                ..all.clone()
            }
        )
        .dates,
        Some(DaySpan {
            first: "2026-11-24".into(),
            last: "2026-11-26".into(),
        })
    );
    // One day in Los Angeles: `utc` from the next day's folder is in, `early` from this
    // day's folder is not.
    let one = build(
        &dir,
        &with(Some("2026-11-24"), None, Some("2026-11-24"), None),
    );
    assert_eq!(sorted(&one), ["a", "utc"]);
    assert_eq!(one.counts.total, 2, "the counts follow the range");
    // The span and the lists are of the frames before the range, in the Next walk (every
    // folder); `build` reads only the folders the range may hold (a folder holds 14 h before
    // its UTC day to 12 h after it: the 24th's and the 25th's here), so its span is of those.
    let next = build_every_folder(
        &dir,
        &with(Some("2026-11-24"), None, Some("2026-11-24"), None),
    );
    assert_eq!(next.items, one.items);
    assert_eq!(next.dates, span);
    assert_eq!(next.cameras, ["cam"]);
    assert_eq!(next.labels, every.labels);
    assert_eq!(
        one.dates,
        Some(DaySpan {
            first: "2026-11-23".into(),
            last: "2026-11-25".into(),
        }),
        "the 26th's folder cannot hold the 24th in Los Angeles (08:00Z to 08:00Z)"
    );
    // The folder's day is not the frame's: 11-25 holds b, tie1 and tie2 (in two folders).
    assert_eq!(
        sorted(&build(
            &dir,
            &with(Some("2026-11-25"), None, Some("2026-11-25"), None)
        )),
        ["b", "tie1", "tie2"]
    );
    // The same days in UTC are the folders' (`bad` never: its time does not parse).
    assert_eq!(
        sorted(&build(
            &dir,
            &in_zone(
                crate::clock::Zone::Utc,
                Some("2026-11-24"),
                None,
                Some("2026-11-24"),
                None,
                Order::Uncertain
            )
        )),
        ["a", "early"]
    );
    // Times: 16:00 to 18:00 on the 24th in Los Angeles is `utc` alone (17:00); the To
    // minute is in, the minute before the frame is not.
    let evening = |tf, tt| {
        sorted(&build(
            &dir,
            &with(Some("2026-11-24"), Some(tf), Some("2026-11-24"), Some(tt)),
        ))
    };
    assert_eq!(evening("16:00", "18:00"), ["utc"]);
    assert_eq!(evening("17:00", "17:00"), ["utc"]);
    assert!(evening("16:00", "16:59").is_empty());
    assert!(evening("17:01", "18:00").is_empty());
    // From alone, to alone.
    assert_eq!(
        sorted(&build(&dir, &with(Some("2026-11-25"), None, None, None))),
        ["b", "c", "tie1", "tie2"]
    );
    assert_eq!(
        sorted(&build(
            &dir,
            &with(None, None, Some("2026-11-24"), Some("10:00"))
        )),
        ["a", "early"]
    );
    // A range with no frame: nothing listed, nothing counted, the span still there.
    let none = build(&dir, &with(Some("2027-01-01"), None, None, None));
    assert!(none.items.is_empty() && none.counts.total == 0);
    assert_eq!(none.dates, None, "no folder read");
    let none = build_every_folder(&dir, &with(Some("2027-01-01"), None, None, None));
    assert!(none.items.is_empty() && none.counts.total == 0);
    assert_eq!(none.dates, span);
    // Newest first: the sidecar time descending (as text: `yesterday` after every digit), a
    // tie by path (`day/cam/2026-11-25/tie1` before `day/cam/2026-11-26/tie2`).
    let ordered = |df, order| stems(&build(&dir, &in_zone(la, df, None, None, None, order)));
    assert_eq!(
        ordered(None, Order::Newest),
        ["bad", "c", "tie1", "tie2", "b", "utc", "a", "early"]
    );
    // Oldest first: ascending, the tie by path still.
    assert_eq!(
        ordered(None, Order::Oldest),
        ["early", "a", "utc", "b", "tie1", "tie2", "c", "bad"]
    );
    // With a range too.
    assert_eq!(
        ordered(Some("2026-11-25"), Order::Newest),
        ["c", "tie1", "tie2", "b"]
    );
    // The bulk walks follow the range by the frame's own time: `labelled` reads only those.
    for (date, stem) in [
        ("2026-11-24", "early"),
        ("2026-11-24", "a"),
        ("2026-11-25", "utc"),
        ("2026-11-25", "b"),
        ("2026-11-26", "bad"),
    ] {
        super::super::write(
            &dir.join(format!(
                "day/cam/{date}/{stem}{}",
                super::super::LABELS_SUFFIX
            )),
            &LabelFile::default(),
        )
        .unwrap();
    }
    let read =
        |f: &Filters| -> Vec<String> { labelled(&dir, f, &|_| true).map(|(rel, _)| rel).collect() };
    assert_eq!(
        read(&with(Some("2026-11-24"), None, Some("2026-11-24"), None)),
        ["day/cam/2026-11-24/a.jpg", "day/cam/2026-11-25/utc.jpg"]
    );
    assert_eq!(
        read(&with(
            Some("2026-11-24"),
            Some("16:00"),
            Some("2026-11-24"),
            Some("18:00")
        )),
        ["day/cam/2026-11-25/utc.jpg"]
    );
    assert_eq!(read(&all).len(), 5, "no range: every file, `bad` too");
    let mapped = labelled_map(
        &dir,
        &with(Some("2026-11-24"), None, Some("2026-11-24"), None),
        &|_| true,
        &|rel, _| Some(rel.to_string()),
    );
    assert_eq!(
        mapped,
        ["day/cam/2026-11-24/a.jpg", "day/cam/2026-11-25/utc.jpg"]
    );
}

#[test]
fn the_time_orders_sort_by_time_then_path_alone() {
    // Uncertainty plays no part: a relabel disagreement and a repeat-only frame sort by time.
    let relabel = Uncertainty {
        relabel: Some("x".into()),
        ..u(Some(0.0), true, 3)
    };
    let repeats = Uncertainty {
        repeats_only: true,
        ..u(None, false, 0)
    };
    let mut items = vec![
        item("b", "2026-10-21T00:00:00Z", u(Some(0.4), false, 0)),
        item("r", "2026-10-20T00:00:00Z", relabel),
        item("a", "2026-10-21T00:00:00Z", repeats),
        item("z", "2026-10-22T00:00:00Z", u(None, false, 0)),
    ];
    sort_by_time(&mut items, true);
    let order = |items: &[Item]| items.iter().map(|i| i.frame.clone()).collect::<Vec<_>>();
    assert_eq!(order(&items), ["z", "a", "b", "r"]);
    sort_by_time(&mut items, false);
    assert_eq!(order(&items), ["r", "a", "b", "z"]);
    // No balance under a time order.
    let f = Filters {
        balance: Balance::parse("class").unwrap(),
        order: Order::Newest,
        ..Filters::default()
    };
    assert_eq!(f.balance_by(), None);
    assert!(f.need().is_none());
}

fn det(l: &str) -> Det {
    Det {
        label: l.into(),
        score: 0.9,
        bbox: [0.0, 0.0, 10.0, 10.0],
    }
}

#[test]
fn frame_labels_use_the_label_file_else_the_predictions() {
    let mut r = empty_record();
    r.predictions = vec![det("person"), det("person"), det("car")];
    r.raw = vec![det("dog")];
    let set = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<BTreeSet<_>>();
    assert_eq!(frame_labels(&r, None), set(&["car", "person"]));
    let mut f = LabelFile::default();
    assert!(frame_labels(&r, Some(&f)).is_empty(), "the label file wins");
    let mut b = super::super::tests_support::auto_box("dog");
    f.boxes.push(b.clone());
    b.label = "cat".into();
    b.state = super::super::BoxState::Rejected;
    f.boxes.push(b.clone());
    b.label = "deer".into();
    b.state = super::super::BoxState::Added;
    f.boxes.push(b.clone());
    b.label = "car".into();
    b.state = super::super::BoxState::Accepted;
    f.boxes.push(b);
    assert_eq!(frame_labels(&r, Some(&f)), set(&["car", "deer", "dog"]));
}

#[test]
fn the_class_filter_keeps_frames_with_that_class_and_lists_every_class() {
    let dir = crate::test_dirs::TempDir::unmade("queue");
    let day = dir.join("night/cam/2026-10-22");
    std::fs::create_dir_all(&day).unwrap();
    let put = |stem: &str, labels: &[&str]| {
        let mut r = empty_record();
        r.id = stem.into();
        r.scene = "night".into();
        r.camera = "cam".into();
        r.buckets = vec![Bucket::Positive];
        r.timestamp = format!("2026-10-22T00:00:0{}Z", stem.len());
        r.predictions = labels.iter().map(|l| det(l)).collect();
        std::fs::write(day.join(format!("{stem}.jpg")), b"jpg").unwrap();
        std::fs::write(
            day.join(format!("{stem}.json")),
            serde_json::to_vec(&r).unwrap(),
        )
        .unwrap();
        let line = super::super::super::record::IndexLine::of(&r, 1);
        layout::append_line(
            &day.join(layout::INDEX_FILE),
            &serde_json::to_string(&line).unwrap(),
        )
        .unwrap();
    };
    put("a", &["person"]);
    put("bb", &["dog", "person"]);
    put("ccc", &[]);
    // A reviewed frame whose label file rejects the model's dog and adds a cat.
    put("dddd", &["dog"]);
    let mut f = LabelFile::default();
    let mut b = super::super::tests_support::auto_box("dog");
    b.state = super::super::BoxState::Rejected;
    f.boxes.push(b.clone());
    b.label = "cat".into();
    b.state = super::super::BoxState::Added;
    f.boxes.push(b);
    std::fs::write(
        day.join("dddd.labels.json"),
        serde_json::to_vec(&f).unwrap(),
    )
    .unwrap();
    let filters = |label: Option<&str>| Filters {
        source: QueueSource::All,
        status: StatusFilter::Any,
        label: label
            .map(|l| l.split(',').map(str::to_string).collect())
            .unwrap_or_default(),
        ..Filters::default()
    };
    let frames = |q: &Queue| {
        let mut v: Vec<String> = q
            .items
            .iter()
            .map(|i| i.frame.rsplit('/').next().unwrap().to_string())
            .collect();
        v.sort();
        v
    };
    let all = build(&dir, &filters(None));
    assert_eq!(all.items.len(), 4);
    assert_eq!(all.labels, ["cat", "dog", "person"]);
    let dog = build(&dir, &filters(Some("dog")));
    assert_eq!(frames(&dog), ["bb.jpg"], "the rejected dog does not count");
    assert_eq!(dog.counts.total, 1, "the counts follow the class filter");
    assert_eq!(dog.labels, all.labels, "the list ignores the class filter");
    assert_eq!(frames(&build(&dir, &filters(Some("cat")))), ["dddd.jpg"]);
    assert_eq!(
        frames(&build(&dir, &filters(Some("person")))),
        ["a.jpg", "bb.jpg"]
    );
    assert!(build(&dir, &filters(Some("deer"))).items.is_empty());
    assert_eq!(
        frames(&build(&dir, &filters(Some("cat,dog")))),
        ["bb.jpg", "dddd.jpg"],
        "any of the classes"
    );
    assert_eq!(build(&dir, &filters(Some("cat,dog"))).counts.total, 2);
}

#[test]
fn the_overlaps_queue_lists_reviewed_frames_strongest_suggestion_first() {
    use super::super::bulk::test_support::{auto_box, put_frame};
    use super::super::overlaps::{Suggestion, Verdict};
    use super::super::write;
    let dir = crate::test_dirs::TempDir::unmade("queue");
    let (big, small) = ([0.0, 0.0, 40.0, 40.0], [5.0, 5.0, 25.0, 25.0]);
    let car = |bbox: [f32; 4]| super::super::LabelBox {
        bbox,
        ..auto_box("car", 0.5, super::super::Triage::Review)
    };
    let drop_b = |kept: f32, other: f32, weak: bool, low: bool| Suggestion {
        a: big,
        b: small,
        verdict: Verdict::DropB,
        why: "x".into(),
        kept_score: (!low).then_some(kept),
        other_score: (!low).then_some(other),
        low_confidence: low,
        weak,
    };
    let put = |stem: &str, status: Status, s: Vec<Suggestion>| {
        let rel = put_frame(&dir, stem, None, vec![car(big), car(small)]);
        let frame = Frame::resolve(&dir, &rel).unwrap();
        let mut l = frame.labels().unwrap().unwrap();
        l.status = status;
        l.overlap_suggestions = s;
        write(&frame.labels, &l).unwrap();
        rel
    };
    let none = put("none", Status::Unreviewed, vec![]);
    let witness = put(
        "witness",
        Status::Reviewed,
        vec![drop_b(0.0, 0.0, false, true)],
    );
    let strong = put(
        "strong",
        Status::Reviewed,
        vec![drop_b(0.9, 0.0, false, false)],
    );
    let two = put(
        "two",
        Status::Unreviewed,
        vec![Suggestion {
            verdict: Verdict::TwoObjects,
            ..drop_b(0.9, 0.8, false, false)
        }],
    );
    let weak = put(
        "weak",
        Status::Unreviewed,
        vec![drop_b(0.9, 0.4, true, false)],
    );
    // A frame whose suggestion went stale is one without.
    let stale = put(
        "stale",
        Status::Unreviewed,
        vec![Suggestion {
            b: [1.0, 1.0, 2.0, 2.0],
            ..drop_b(0.9, 0.0, false, false)
        }],
    );
    let classes: Vec<String> = ["car".to_string()].to_vec();
    let f = Filters {
        status: StatusFilter::Any,
        auto: Some(AutoFilter::Overlaps),
        wanted: Some((classes, Vec::new())),
        ..Filters::default()
    };
    let got: Vec<String> = build(&dir, &f).items.into_iter().map(|i| i.frame).collect();
    assert_eq!(got.len(), 6, "{got:?}");
    assert_eq!(got[..4], [strong, two, weak, witness]);
    let rest: BTreeSet<String> = got[4..].iter().cloned().collect();
    assert_eq!(rest, [none, stale].into_iter().collect());
    // The filter asks for it: another queue is not reordered, and shows no strength.
    let plain = Filters {
        status: StatusFilter::Any,
        ..Filters::default()
    };
    assert!(
        build(&dir, &plain)
            .items
            .iter()
            .all(|i| i.uncertainty.overlap_strength == 0)
    );
}

#[test]
fn the_overlaps_filter_lists_reviewed_frames_until_a_reviewer_checked_them() {
    use super::super::bulk::test_support::put_frame;
    use super::super::{LabelBox, tests_support::auto_box, write};
    let dir = crate::test_dirs::TempDir::unmade("queue");
    let at = |label: &str, bbox: [f32; 4]| LabelBox {
        bbox,
        state: BoxState::Accepted,
        ..auto_box(label)
    };
    let reviewed = |rel: &str, checked: bool| {
        let frame = Frame::resolve(&dir, rel).unwrap();
        let mut l = frame.labels().unwrap().unwrap();
        l.status = Status::Reviewed;
        l.overlaps_checked = checked;
        write(&frame.labels, &l).unwrap();
    };
    let (a, near, small) = (
        [0.0, 0.0, 40.0, 40.0],
        [0.0, 0.0, 40.0, 38.0],
        [5.0, 5.0, 25.0, 25.0],
    );
    let stacked = put_frame(&dir, "s", None, vec![at("car", a), at("car", near)]);
    let nested = put_frame(&dir, "n", None, vec![at("car", a), at("truck", small)]);
    let kept = put_frame(&dir, "k", None, vec![at("car", a), at("car", small)]);
    let plain = put_frame(&dir, "p", None, vec![at("car", a)]);
    let hidden = put_frame(&dir, "h", None, vec![at("dog", a), at("dog", near)]);
    let open = put_frame(&dir, "o", None, vec![at("car", a), at("car", near)]);
    for rel in [&stacked, &nested, &plain, &hidden] {
        reviewed(rel, false);
    }
    reviewed(&kept, true);
    let frames = |f: &Filters| {
        let mut v: Vec<String> = build(&dir, f).items.into_iter().map(|i| i.frame).collect();
        v.sort();
        v
    };
    let mut f = Filters {
        status: StatusFilter::Is(Status::Reviewed),
        auto: Some(AutoFilter::Overlaps),
        ..Filters::default()
    };
    let mut want = vec![hidden.clone(), nested.clone(), stacked.clone()];
    want.sort();
    assert_eq!(frames(&f), want, "no class list: every label counts");
    // With the class list, a frame only an unwanted class overlaps on is not listed.
    f.wanted = Some((
        ["car", "truck", "dog"].map(String::from).to_vec(),
        vec!["dog".to_string()],
    ));
    want.retain(|r| *r != hidden);
    assert_eq!(frames(&f), want);
    f.status = StatusFilter::Is(Status::Unreviewed);
    assert_eq!(frames(&f), [open.as_str()], "any review status");
}

#[test]
fn labelled_reaches_frames_outside_the_queue_and_honours_the_filters() {
    use super::super::bulk::test_support::{put_frame, put_frame_at};
    use super::super::tests_support::auto_box;
    let dir = crate::test_dirs::TempDir::unmade("queue");
    let a = put_frame(&dir, "a", None, vec![auto_box("car")]);
    let b = put_frame_at(&dir, "drive", "b", (64, 48), None, vec![auto_box("dog")]);
    // Out of the review queue, reviewed: only the walk over the label files finds it.
    std::fs::remove_file(dir.join(REVIEW_QUEUE_FILE)).unwrap();
    let frame = Frame::resolve(&dir, &a).unwrap();
    let mut l = frame.labels().unwrap().unwrap();
    l.status = Status::Reviewed;
    super::super::write(&frame.labels, &l).unwrap();
    let rec = frame.sidecar.clone();
    let mut r = frame.record().unwrap();
    r.buckets = vec![Bucket::Positive];
    std::fs::write(&rec, serde_json::to_vec(&r).unwrap()).unwrap();
    assert!(build(&dir, &Filters::default()).items.is_empty());
    let all = |_: &str| true;
    let names = |f: &Filters, keep: &dyn Fn(&str) -> bool| {
        labelled(&dir, f, keep)
            .map(|(rel, _)| rel)
            .collect::<Vec<_>>()
    };
    let mut both = vec![a.clone(), b.clone()];
    both.sort();
    let mut got = names(&Filters::default(), &all);
    got.sort();
    assert_eq!(got, both, "a default filter reaches every label file");
    let camera = Filters {
        camera: Some("drive".into()),
        ..Filters::default()
    };
    assert_eq!(names(&camera, &all), [b.as_str()]);
    let scene = Filters {
        scene: Some("day".into()),
        ..Filters::default()
    };
    assert!(names(&scene, &all).is_empty());
    let bucket = Filters {
        bucket: Some(Bucket::Positive),
        ..Filters::default()
    };
    assert_eq!(names(&bucket, &all), [a.as_str()]);
    let label = Filters {
        label: ["dog".to_string()].into(),
        ..Filters::default()
    };
    assert_eq!(names(&label, &all), [b.as_str()]);
    let only_a = |r: &str| r == a;
    assert_eq!(names(&Filters::default(), &only_a), [a.as_str()]);
}

/// A pending auto box found by `labelers`.
fn found_by(label: &str, labelers: &[&str]) -> super::super::LabelBox {
    let mut b = super::super::tests_support::auto_box(label);
    b.auto.labelers = labelers.iter().map(|k| ((*k).to_string(), 0.5)).collect();
    b
}

#[test]
fn auto_both_needs_two_labelers_on_a_pending_box() {
    let file = |boxes| LabelFile {
        boxes,
        ..LabelFile::default()
    };
    let matches = |l: &LabelFile| AutoFilter::Both.matches(Some(l));
    assert!(!AutoFilter::Both.matches(None), "no label file");
    assert!(matches(&file(vec![found_by("car", &["sam3", "rfdetr"])])));
    assert!(matches(&file(vec![
        found_by("car", &["sam3"]),
        found_by("dog", &["sam3", "gdino", "custom"]),
    ])));
    assert!(!matches(&file(vec![found_by("car", &["sam3"])])), "one");
    assert!(!matches(&file(vec![found_by("car", &[])])), "none");
    // A decided box is settled, however many found it.
    for state in [BoxState::Accepted, BoxState::Added, BoxState::Rejected] {
        let mut b = found_by("car", &["sam3", "rfdetr"]);
        b.state = state;
        assert!(!matches(&file(vec![b])), "{state:?}");
    }
}

#[test]
fn auto_both_leaves_out_unwanted_classes_and_sorts_most_agreed_first() {
    use super::super::bulk::test_support::put_frame;
    let dir = crate::test_dirs::TempDir::unmade("queue");
    let car = || found_by("car", &["sam3", "rfdetr"]);
    let dog = || found_by("dog", &["sam3", "rfdetr"]);
    // Ties fall to the path, so these names alone would sort the fewest first.
    let one = put_frame(&dir, "aone", None, vec![car(), found_by("car", &["sam3"])]);
    let pair = put_frame(&dir, "bpair", None, vec![car(), car()]);
    let three = put_frame(&dir, "cthree", None, vec![car(), car(), car()]);
    let hidden = put_frame(&dir, "dhidden", None, vec![dog()]);
    let other = put_frame(
        &dir,
        "eother",
        None,
        vec![found_by("pottery", &["sam3", "rfdetr"])],
    );
    let lone = put_frame(&dir, "flone", None, vec![found_by("car", &["sam3"])]);
    // Unwanted boxes beside a wanted one: the frame stays, and only the wanted box counts.
    let mixed = put_frame(&dir, "gmixed", None, vec![car(), dog(), dog(), dog()]);
    let mut f = Filters {
        auto: Some(AutoFilter::Both),
        ..Filters::default()
    };
    let frames = |f: &Filters| -> Vec<String> {
        build(&dir, f).items.into_iter().map(|i| i.frame).collect()
    };
    // No class list: every label counts, as `matches` does.
    assert_eq!(
        frames(&f),
        [
            mixed.clone(),
            three.clone(),
            pair.clone(),
            one.clone(),
            hidden.clone(),
            other.clone()
        ]
    );
    f.wanted = Some((
        ["car", "dog"].map(String::from).to_vec(),
        vec!["dog".to_string()],
    ));
    assert_eq!(frames(&f), [three, pair, one, mixed], "{lone}");
    let items = build(&dir, &f).items;
    let counts: Vec<u32> = items.iter().map(|i| i.uncertainty.agreed_boxes).collect();
    assert_eq!(counts, [3, 2, 1, 1]);
    // The filter asks for it: another queue is not reordered, and shows no count.
    let plain = Filters {
        status: StatusFilter::Any,
        ..Filters::default()
    };
    assert!(
        build(&dir, &plain)
            .items
            .iter()
            .all(|i| i.uncertainty.agreed_boxes == 0)
    );
}

/// A suggestion of the dataset check of `kind` at `score`, on the box at `target` (`add`: a new
/// box there).
fn refine_at(
    kind: RefineKind,
    target: [f32; 4],
    label: &str,
    score: f32,
) -> super::super::refine::Suggestion {
    let add = kind == RefineKind::Add;
    super::super::refine::Suggestion {
        kind,
        target: (!add).then_some(target),
        target_label: None,
        bbox: match kind {
            RefineKind::Add => Some(target),
            RefineKind::Tighten => Some([
                target[0] + 1.0,
                target[1] + 1.0,
                target[2] - 1.0,
                target[3] - 1.0,
            ]),
            _ => None,
        },
        label: matches!(kind, RefineKind::Add | RefineKind::Relabel).then(|| label.into()),
        score: Some(score),
        why: "x".into(),
        spot: None,
        answer: None,
        run: "r1".into(),
    }
}

#[test]
fn the_refine_filter_parses_and_its_kind_needs_it() {
    let q = |pairs: &[(&str, &str)]| {
        Filters::from_query(
            &pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect(),
        )
    };
    assert_eq!(
        q(&[("auto", "refine")]).unwrap().auto,
        Some(AutoFilter::Refine)
    );
    assert_eq!(q(&[("auto", "refine")]).unwrap().refine_kind, None);
    for (name, kind) in REFINE_KINDS {
        let f = q(&[("auto", "refine"), ("refine_kind", name)]).unwrap();
        assert_eq!(f.refine_kind, Some(kind), "{name}");
    }
    assert_eq!(
        q(&[("auto", "refine"), ("refine_kind", " ")])
            .unwrap()
            .refine_kind,
        None,
        "empty is any"
    );
    let e = q(&[("auto", "refine"), ("refine_kind", "unknown")]).unwrap_err();
    assert!(e.starts_with("refine_kind:"), "{e}");
    let e = q(&[("refine_kind", "add")]).unwrap_err();
    assert!(e.contains("needs auto=refine"), "{e}");
    let e = q(&[("auto", "overlaps"), ("refine_kind", "add")]).unwrap_err();
    assert!(e.contains("needs auto=refine"), "{e}");
    assert!(q(&[("auto", "x")]).unwrap_err().contains("refine"));
    // In the item only when set.
    let v = serde_json::to_value(u(None, false, 0)).unwrap();
    assert!(v.get("refine_open").is_none() && v.get("refine_strength").is_none());
}

#[test]
fn auto_refine_lists_live_suggestions_strongest_first_of_any_status() {
    use super::super::bulk::test_support::put_frame;
    use super::super::refine::Answer;
    use super::super::{LabelBox, tests_support::auto_box, write};
    let dir = crate::test_dirs::TempDir::unmade("queue");
    let (car, man, far) = (
        [2.0, 2.0, 20.0, 20.0],
        [30.0, 2.0, 40.0, 40.0],
        [44.0, 30.0, 60.0, 46.0],
    );
    let at = |label: &str, bbox: [f32; 4]| LabelBox {
        bbox,
        state: BoxState::Accepted,
        ..auto_box(label)
    };
    let put = |stem: &str, status: Status, s: Vec<super::super::refine::Suggestion>| {
        let rel = put_frame(&dir, stem, None, vec![at("car", car), at("person", man)]);
        let frame = Frame::resolve(&dir, &rel).unwrap();
        let mut l = frame.labels().unwrap().unwrap();
        l.status = status;
        l.refine = s;
        write(&frame.labels, &l).unwrap();
        rel
    };
    // Names that the path alone would sort the other way round.
    let verify = put(
        "averify",
        Status::Reviewed,
        vec![refine_at(RefineKind::Verify, car, "", 0.9)],
    );
    let tighten = put(
        "btighten",
        Status::Unreviewed,
        vec![
            refine_at(RefineKind::Tighten, car, "", 0.6),
            refine_at(RefineKind::Verify, man, "", 0.2),
        ],
    );
    let add = put(
        "cadd",
        Status::Reviewed,
        vec![
            refine_at(RefineKind::Add, far, "dog", 0.7),
            refine_at(RefineKind::Relabel, man, "dog", 0.95),
        ],
    );
    let dismissed = put("ddismissed", Status::Reviewed, {
        let mut s = refine_at(RefineKind::Add, far, "dog", 0.9);
        s.answer = Some(Answer::Dismissed);
        vec![s]
    });
    let stale = put(
        "estale",
        Status::Reviewed,
        vec![refine_at(RefineKind::Verify, [1.0, 1.0, 2.0, 2.0], "", 0.9)],
    );
    let skipped = put(
        "fskipped",
        Status::Skipped,
        vec![refine_at(RefineKind::Verify, car, "", 0.9)],
    );
    // A class no longer wanted: its add is not live, so the frame is not listed.
    let hidden = put(
        "ghidden",
        Status::Reviewed,
        vec![refine_at(RefineKind::Add, far, "cat", 0.9)],
    );
    let classes: Vec<String> = ["car", "person", "dog", "cat"].map(String::from).to_vec();
    let mut f = Filters {
        status: StatusFilter::Any,
        auto: Some(AutoFilter::Refine),
        wanted: Some((classes.clone(), vec!["CAT".to_string()])),
        ..Filters::default()
    };
    let listed = |f: &Filters| -> Vec<(String, u32, u32)> {
        build(&dir, f)
            .items
            .into_iter()
            .map(|i| {
                (
                    i.frame,
                    i.uncertainty.refine_open,
                    i.uncertainty.refine_strength,
                )
            })
            .collect()
    };
    assert_eq!(
        listed(&f),
        [
            (add.clone(), 2, 4949),
            (verify.clone(), 1, 2899),
            (tighten.clone(), 2, 2200)
        ],
        "{dismissed} {stale} {skipped} {hidden}"
    );
    // Without the class list every label is wanted: the cat's add is live.
    let mut plain = f.clone();
    plain.wanted = None;
    assert!(listed(&plain).iter().any(|(r, _, _)| *r == hidden));
    assert!(
        AutoFilter::Refine.matches(Some(
            &Frame::resolve(&dir, &hidden)
                .unwrap()
                .labels()
                .unwrap()
                .unwrap()
        ))
    );
    // One kind: only its suggestions count, for the filter, the order and the count.
    f.refine_kind = Some(RefineKind::Verify);
    assert_eq!(
        listed(&f),
        [(verify.clone(), 1, 2899), (tighten.clone(), 1, 2200)]
    );
    f.refine_kind = Some(RefineKind::Relabel);
    assert_eq!(listed(&f), [(add.clone(), 1, 4949)]);
    f.refine_kind = None;
    f.status = StatusFilter::Is(Status::Unreviewed);
    assert_eq!(listed(&f), [(tighten, 2, 2200)], "the status filter holds");
    // Another queue shows no strength and no count.
    let any = Filters {
        status: StatusFilter::Any,
        ..Filters::default()
    };
    assert!(
        build(&dir, &any)
            .items
            .iter()
            .all(|i| i.uncertainty.refine_open == 0 && i.uncertainty.refine_strength == 0)
    );
    assert!(!AutoFilter::Refine.matches(None), "no label file");
}

#[test]
fn rejected_duplicates_are_not_counted_as_hard_negatives() {
    use super::super::{RejectReason, tests_support::auto_box};
    let mut dup = auto_box("car");
    dup.state = BoxState::Rejected;
    dup.reject_reason = Some(RejectReason::Duplicate);
    let mut wrong = dup.clone();
    wrong.reject_reason = None;
    let mut c = Counts::default();
    c.add(Some(&LabelFile {
        status: Status::Reviewed,
        boxes: vec![dup, wrong],
        ..LabelFile::default()
    }));
    assert_eq!(c.rejected_boxes, 1);
}

#[test]
fn auto_filters_and_counts() {
    use super::super::{AutoRun, tests_support::auto_box};
    let mut accept = auto_box("car");
    accept.auto.triage = Some(Triage::Accept);
    let mut review = auto_box("dog");
    review.auto.triage = Some(Triage::Review);
    let file = |boxes: Vec<super::super::LabelBox>, ran: bool| LabelFile {
        boxes,
        auto_run: ran.then(|| AutoRun {
            at: "t".into(),
            labeler: "l".into(),
            classes: vec![],
        }),
        ..LabelFile::default()
    };
    let which = |l: Option<&LabelFile>| {
        [
            AutoFilter::Review,
            AutoFilter::Accept,
            AutoFilter::Nothing,
            AutoFilter::Never,
        ]
        .into_iter()
        .filter(|a| a.matches(l))
        .collect::<Vec<_>>()
    };
    assert_eq!(which(None), [AutoFilter::Never]);
    assert_eq!(which(Some(&file(vec![], false))), [AutoFilter::Never]);
    assert_eq!(which(Some(&file(vec![], true))), [AutoFilter::Nothing]);
    assert_eq!(
        which(Some(&file(vec![accept.clone()], true))),
        [AutoFilter::Accept]
    );
    assert_eq!(
        which(Some(&file(vec![accept.clone(), review.clone()], false))),
        [AutoFilter::Review]
    );
    // A plain model box carries no evidence: still "nothing" / "none".
    let mut model = auto_box("person");
    model.source = super::super::Source::Model;
    model.origin = Some(super::super::Origin::Prediction);
    assert_eq!(which(Some(&file(vec![model], true))), [AutoFilter::Nothing]);
    // A decided review box does not count as one to review.
    review.state = BoxState::Accepted;
    assert_eq!(
        which(Some(&file(vec![review], true))),
        Vec::<AutoFilter>::new()
    );
    let mut c = Counts::default();
    c.add(Some(&file(vec![accept], true)));
    c.add(None);
    assert_eq!((c.total, c.auto_accept, c.auto_review), (2, 1, 0));
}

#[test]
fn frames_with_likely_boxes_open_the_queue_and_the_yard_of_false_boxes_comes_last() {
    let flagged = |n: usize, likely: u32, margin: Option<f32>| Uncertainty {
        auto_review: n,
        likely_boxes: likely,
        ..u(margin, false, 0)
    };
    let relabel = Uncertainty {
        relabel: Some("x".into()),
        ..u(None, false, 0)
    };
    let repeats = Uncertainty {
        repeats_only: true,
        likely_boxes: 9,
        ..u(None, false, 0)
    };
    let mut items = vec![
        item("yard", "9", flagged(17, 0, Some(0.0))),
        item("three", "1", flagged(3, 0, None)),
        item("one", "1", flagged(1, 0, Some(0.4))),
        item("likely-1", "1", flagged(9, 1, None)),
        item("likely-2", "1", flagged(2, 2, None)),
        item("likely-2-flagged", "1", flagged(5, 2, None)),
        item("relabel", "0", relabel),
        item("repeats", "9", repeats),
    ];
    sort_items(&mut items);
    let order: Vec<&str> = items.iter().map(|i| i.frame.as_str()).collect();
    assert_eq!(
        order,
        [
            "relabel",
            "likely-2",
            "likely-2-flagged",
            "likely-1",
            "one",
            "three",
            "yard",
            "repeats"
        ]
    );
}

#[test]
fn likely_boxes_count_only_while_pending() {
    let mut b = super::super::tests_support::auto_box("dog");
    b.auto.likely = true;
    let mut f = LabelFile {
        boxes: vec![b.clone(), b.clone()],
        ..LabelFile::default()
    };
    f.boxes[1].state = BoxState::Accepted;
    assert_eq!(u(None, false, 0).with_labels(Some(&f)).likely_boxes, 1);
    // In the JSON only when set: older pages and tests see the items of today.
    let v = serde_json::to_value(u(None, false, 0)).unwrap();
    assert!(v.get("likely_boxes").is_none());
}

#[test]
fn auto_dismissed_finds_a_frame_with_nothing_else_on_it() {
    assert_eq!(AutoFilter::parse("dismissed"), Some(AutoFilter::Dismissed));
    let q: BTreeMap<String, String> = [("auto".to_string(), "dismissed".to_string())].into();
    assert_eq!(
        Filters::from_query(&q).unwrap().auto,
        Some(AutoFilter::Dismissed)
    );
    let bad: BTreeMap<String, String> = [("auto".to_string(), "x".to_string())].into();
    assert!(Filters::from_query(&bad).unwrap_err().contains("dismissed"));
    let f = LabelFile {
        boxes: vec![super::super::LabelBox {
            state: BoxState::Rejected,
            reason: Some(super::super::bulk::DISMISSED_REASON.into()),
            ..super::super::tests_support::auto_box("car")
        }],
        ..LabelFile::default()
    };
    assert!(AutoFilter::Dismissed.matches(Some(&f)));
    assert!(!AutoFilter::Review.matches(Some(&f)), "nothing pending");
    assert!(
        !AutoFilter::Nothing.matches(Some(&f)),
        "the run found something"
    );
    assert!(!AutoFilter::Dismissed.matches(Some(&LabelFile::default())));
    assert!(!AutoFilter::Dismissed.matches(None));
    // A low-score reject is another thing.
    let mut low = f;
    low.boxes[0].reason = Some(super::super::bulk::LOW_SCORE_REASON.into());
    assert!(!AutoFilter::Dismissed.matches(Some(&low)));
}

#[test]
fn the_counts_report_audit_verdicts_of_reviewed_frames_only() {
    let audit = |state: BoxState, reason: Option<&str>| super::super::LabelBox {
        state,
        reason: reason.map(str::to_string),
        auto: super::super::AutoInfo {
            audit: true,
            ..Default::default()
        },
        ..super::super::tests_support::auto_box("car")
    };
    let reviewed = LabelFile {
        status: Status::Reviewed,
        boxes: vec![
            audit(BoxState::Accepted, None),
            audit(BoxState::Rejected, None),
            audit(BoxState::Rejected, Some(super::super::REST_REASON)),
            audit(
                BoxState::Rejected,
                Some(super::super::bulk::LOW_SCORE_REASON),
            ),
        ],
        ..LabelFile::default()
    };
    let open = LabelFile {
        boxes: vec![audit(BoxState::Accepted, None)],
        ..LabelFile::default()
    };
    let mut c = Counts::default();
    c.add(Some(&reviewed));
    c.add(Some(&open));
    assert_eq!((c.audit_accepted, c.audit_rejected), (1, 2));
}

#[test]
fn the_tally_counts_what_is_left_and_where_the_reviewed_boxes_are() {
    use super::super::{AutoRun, tests_support::auto_box};
    let cand = |scene: &str, camera: &str, queued: bool| Candidate {
        rel: String::new(),
        scene: scene.into(),
        camera: camera.into(),
        buckets: vec![],
        queued,
    };
    let mut good = auto_box("person");
    good.state = BoxState::Accepted;
    // An accepted box marked unsure is an ignore region: no training box, not counted.
    let mut unsure = good.clone();
    unsure.difficult = true;
    let reviewed = LabelFile {
        status: Status::Reviewed,
        boxes: vec![good.clone(), good, unsure, auto_box("car")],
        ..LabelFile::default()
    };
    let labelled = LabelFile {
        boxes: vec![auto_box("car"), auto_box("dog")],
        auto_run: Some(AutoRun {
            at: "t".into(),
            labeler: "l".into(),
            classes: vec![],
        }),
        ..LabelFile::default()
    };
    let skipped = LabelFile {
        status: Status::Skipped,
        ..LabelFile::default()
    };
    let mut t = Tally::default();
    t.add(&cand("day", "gate", true), Some(&reviewed));
    t.add(&cand("ir", "back", true), Some(&labelled));
    t.add(&cand("day", "back", false), None);
    t.add(&cand("day", "back", false), Some(&skipped));
    // Not in the Review list: its pending box counts in all, not in the list's.
    t.add(&cand("night", "back", false), Some(&labelled));
    t.add(&cand("night", "back", true), None);
    assert_eq!((t.frames, t.reviewed, t.skipped, t.to_review), (6, 1, 1, 4));
    assert_eq!(t.queued_to_review, 2);
    assert_eq!((t.pending_boxes, t.queued_pending_boxes), (4, 2));
    assert_eq!((t.unfiled_to_review, t.queued_unfiled), (2, 1));
    let mut t = Tally::default();
    t.add(&cand("day", "gate", true), Some(&reviewed));
    t.add(&cand("ir", "back", true), Some(&labelled));
    t.add(&cand("day", "back", false), None);
    t.add(&cand("day", "back", false), Some(&skipped));
    assert_eq!((t.frames, t.reviewed, t.skipped, t.to_review), (4, 1, 1, 2));
    assert_eq!(
        t.queued_to_review, 1,
        "the frame with no label file is not queued"
    );
    assert_eq!(t.pending_boxes, 2, "pending boxes of frames to review only");
    assert_eq!(t.never_auto_labelled, 1);
    let person = &t.coverage["person"];
    assert_eq!(person.boxes, 2, "the unsure box is no training box");
    assert_eq!(person.by_scene["day"], 2);
    assert_eq!(person.by_camera["gate"], 2);
    assert!(!t.coverage.contains_key("car"), "a pending box is no label");
    assert_eq!(
        t.unfiled_to_review, 1,
        "the frame to review with no label file"
    );
}

/// Frames to review with no label file are counted apart (their boxes are only in sidecars, so
/// `pending_boxes` misses them), and the reviewed frames' camera days are counted once each,
/// across scene folders and merged walk parts.
#[test]
fn the_tally_counts_unfiled_frames_and_reviewed_camera_days() {
    let cand = |rel: &str| Candidate {
        rel: rel.into(),
        scene: rel.split('/').next().unwrap_or_default().into(),
        camera: rel.split('/').nth(1).unwrap_or_default().into(),
        buckets: vec![],
        queued: false,
    };
    let reviewed = LabelFile {
        status: Status::Reviewed,
        ..LabelFile::default()
    };
    let pending = LabelFile::default();
    let mut a = Tally::default();
    a.add(&cand("day/gate/2026-11-01/a.jpg"), Some(&reviewed));
    a.add(&cand("day/gate/2026-11-01/b.jpg"), Some(&reviewed));
    // The same camera's day in the night folder: the same camera day.
    a.add(&cand("night/gate/2026-11-01/c.jpg"), Some(&reviewed));
    a.add(&cand("day/gate/2026-11-02/d.jpg"), None);
    a.add(&cand("day/gate/2026-11-02/e.jpg"), Some(&pending));
    let mut b = Tally::default();
    b.add(&cand("day/gate/2026-11-02/f.jpg"), Some(&reviewed));
    b.add(&cand("ir/back/2026-11-01/g.jpg"), Some(&reviewed));
    b.add(&cand("ir/back/2026-11-01/h.jpg"), None);
    // Another part of the walk with a day already seen merges into one.
    b.add(&cand("night/gate/2026-11-01/i.jpg"), Some(&reviewed));
    // A path of another shape is no camera day.
    b.add(&cand("odd.jpg"), Some(&reviewed));
    assert_eq!((a.unfiled_to_review, a.reviewed_camera_days()), (1, 1));
    a.merge(b);
    assert_eq!(a.reviewed, 7);
    assert_eq!(a.to_review, 3);
    assert_eq!(a.unfiled_to_review, 2);
    assert_eq!(a.pending_boxes, 0);
    assert_eq!(a.reviewed_camera_days(), 3, "{:?}", a.reviewed_days);
    assert_eq!(camera_day("a/b/c"), None);
    assert_eq!(camera_day("a/b/c/d/e.jpg"), None);
    assert_eq!(
        camera_day("day/gate/2026-11-01/x.jpg"),
        Some(("gate".into(), "2026-11-01".into()))
    );
}

#[test]
fn balance_parses_a_list_and_names_what_it_does_not_know() {
    assert_eq!(Balance::parse(""), Ok(None));
    assert_eq!(Balance::parse(" , "), Ok(None));
    assert_eq!(
        Balance::parse("class, camera"),
        Ok(Some(Balance {
            class: true,
            scene: false,
            camera: true,
        }))
    );
    let e = Balance::parse("class,time").unwrap_err();
    assert!(e.starts_with("balance:") && e.contains("'time'"), "{e}");
    let q = |v: &str| BTreeMap::from([("balance".to_string(), v.to_string())]);
    assert_eq!(
        Filters::from_query(&q("scene")).unwrap().balance,
        Some(Balance {
            scene: true,
            ..Balance::default()
        })
    );
    assert_eq!(Filters::from_query(&q("")).unwrap().balance, None);
    assert!(Filters::from_query(&q("dusk")).is_err());
}

#[test]
fn the_need_is_what_a_value_lacks_against_the_most_reviewed_one() {
    assert_eq!(lack(0, 10), BALANCE_NEED_MAX);
    assert_eq!(lack(10, 10), 0);
    assert_eq!(lack(5, 10), 500);
    assert_eq!(lack(1, 3), 666, "rounded down");
    assert_eq!(lack(0, 0), 0, "nothing reviewed: nothing is rarer");
    let set = |l: &[&str]| l.iter().map(|s| (*s).to_string()).collect::<BTreeSet<_>>();
    let mut t = BalanceTally::default();
    // No proposal counted: the kept share is 1, the needs are those without it.
    t.add(10, "day", "gate", &set(&["car"]), &set(&[]));
    t.add(2, "ir", "gate", &set(&["car", "truck"]), &set(&[]));
    t.add(4, "day", "back", &set(&[]), &set(&[]));
    // car 12, truck 2, empty 4; day 14, ir 2; gate 12, back 4.
    let sure = |l: &[(&str, u8)]| {
        l.iter()
            .map(|(c, s)| ((*c).to_string(), *s))
            .collect::<BTreeMap<_, _>>()
    };
    let truck = t.class_need(&sure(&[("car", 100), ("truck", 100)]), "gate");
    assert_eq!(
        truck.class.as_deref(),
        Some("truck"),
        "the rarest class decides"
    );
    assert_eq!((truck.need, truck.reviewed), (833, 2));
    let bus = t.class_need(&sure(&[("bus", 100), ("car", 100)]), "gate");
    assert_eq!(
        (bus.class.as_deref(), bus.need),
        (Some("bus"), BALANCE_NEED_MAX)
    );
    let empty = t.class_need(&sure(&[]), "gate");
    assert_eq!((empty.class, empty.need, empty.reviewed), (None, 666, 4));
    // Weighed by how sure the frame is: a 0.3 truck (833 x 0.3 = 249) loses to a sure bus (1000).
    let unsure = t.class_need(&sure(&[("bus", 100), ("truck", 30)]), "gate");
    assert_eq!((unsure.class.as_deref(), unsure.need), (Some("bus"), 1000));
    let weak = t.class_need(&sure(&[("truck", 30)]), "gate");
    assert_eq!((weak.need, weak.confidence), (249, 30));
    let strong = t.class_need(&sure(&[("truck", 90)]), "gate");
    assert_eq!(strong.need, 749, "the likelier truck needs more");
    assert_eq!(t.scene_need("ir"), (857, 2));
    assert_eq!(t.camera_need("nowhere"), (BALANCE_NEED_MAX, 0));
    let by = Balance {
        class: true,
        scene: true,
        camera: false,
    };
    let need = t.need(by, Some(truck), "ir", "back");
    assert_eq!(need.score, 833 + 857, "camera is not balanced");
    assert_eq!(need.class_reviewed, Some(2));
    assert_eq!(need.scene_reviewed, Some(2));
    assert_eq!(need.camera_reviewed, None);
}

#[test]
fn a_cameras_rejected_proposals_of_a_class_lower_its_need() {
    let set = |l: &[&str]| l.iter().map(|s| (*s).to_string()).collect::<BTreeSet<_>>();
    let mut t = BalanceTally::default();
    // car on 20 frames of gate, every proposal kept.
    t.add(20, "day", "gate", &set(&["car"]), &set(&["car"]));
    // bush proposed a bicycle on 10 reviewed frames and none was one.
    t.add(10, "day", "bush", &set(&[]), &set(&["bicycle"]));
    // yard: a bicycle proposed and kept.
    t.add(1, "day", "yard", &set(&["bicycle"]), &set(&["bicycle"]));
    // hill: 2 of 5 kept.
    t.add(2, "day", "hill", &set(&["bicycle"]), &set(&["bicycle"]));
    t.add(3, "day", "hill", &set(&[]), &set(&["bicycle"]));
    let k = |kept, proposed| Kept { kept, proposed };
    assert_eq!(t.precision["bush"]["bicycle"], k(0, 10));
    assert_eq!(t.precision["hill"]["bicycle"], k(2, 5));
    assert_eq!(t.precision["gate"]["car"], k(20, 20));
    assert!(!t.precision.contains_key("lane"));
    // car 20, bicycle 3, empty 13: the bicycle lacks 850.
    let bike = BTreeMap::from([("bicycle".to_string(), 60_u8)]);
    let plain = t.class_need(&bike, "lane");
    assert_eq!((plain.need, plain.kept), (510, None), "no data: 850 x 0.6");
    let bush = t.class_need(&bike, "bush");
    assert_eq!(
        (bush.need, bush.kept),
        (85, Some(k(0, 10))),
        "850 x 0.6 x 2 / 12"
    );
    assert!(bush.need < plain.need);
    let yard = t.class_need(&bike, "yard");
    assert_eq!(
        (yard.need, yard.kept),
        (510, None),
        "a kept proposal lowers nothing: (1 + 2) / (1 + 2)"
    );
    let hill = t.class_need(&bike, "hill");
    assert_eq!((hill.need, hill.kept), (291, Some(k(2, 5))), "510 x 4 / 7");
    // Another class of the frame wins once the bush's bicycle is weighed down.
    let both = BTreeMap::from([("bicycle".to_string(), 60_u8), ("car".to_string(), 100)]);
    assert_eq!(
        t.class_need(&both, "bush").class.as_deref(),
        Some("bicycle")
    );
    let by = Balance {
        class: true,
        ..Balance::default()
    };
    let need = t.need(by, Some(bush), "day", "bush");
    assert_eq!(
        (need.score, need.class_kept, need.class_proposed),
        (85, Some(0), Some(10))
    );
    let json = serde_json::to_value(&need).unwrap();
    assert_eq!(json["class_proposed"], 10);
    let lane = t.need(by, Some(plain), "day", "lane");
    let json = serde_json::to_value(&lane).unwrap();
    assert!(json.get("class_kept").is_none() && json.get("class_proposed").is_none());
    // Additive: two halves merged are the whole.
    let mut a = BalanceTally::default();
    let mut b = BalanceTally::default();
    a.add(3, "day", "hill", &set(&[]), &set(&["bicycle"]));
    b.add(2, "day", "hill", &set(&["bicycle"]), &set(&["bicycle"]));
    a.merge(b);
    assert_eq!(a.precision["hill"]["bicycle"], k(2, 5));
}

#[test]
fn the_kept_share_is_integer_math_rounded_down_once() {
    let k = |kept, proposed| Kept { kept, proposed };
    // 950 x 61 x 4 / 700 = 331.14; rounding 950 x 61 / 100 first would give 579 x 4 / 7 = 330.
    assert_eq!(weighed_need(950, 61, k(2, 5)), 331);
    // No data and all kept: exactly lack x sure / 100.
    for (lack, sure) in [(950, 61), (1000, 100), (1, 99), (0, 50), (333, 3)] {
        let plain = lack * u32::from(sure) / 100;
        assert_eq!(weighed_need(lack, sure, k(0, 0)), plain);
        assert_eq!(weighed_need(lack, sure, k(7, 7)), plain);
    }
    assert_eq!(weighed_need(1000, 100, k(0, 10)), 166, "1000 x 2 / 12");
    assert_eq!(weighed_need(1000, 100, k(0, u64::MAX - 2)), 0);
    assert_eq!(weighed_need(1000, 100, k(u64::MAX - 2, u64::MAX - 2)), 1000);
}

#[test]
fn proposed_labels_are_judged_machine_boxes() {
    use super::super::tests_support::auto_box;
    use super::super::{LabelBox, RejectReason, Source};
    let b = |label: &str, state: BoxState| LabelBox {
        state,
        ..auto_box(label)
    };
    let human = LabelBox {
        source: Source::Human,
        ..b("person", BoxState::Added)
    };
    let human_rejected = LabelBox {
        source: Source::Human,
        ..b("horse", BoxState::Rejected)
    };
    let dismissed = LabelBox {
        reason: Some(super::super::bulk::DISMISSED_REASON.into()),
        ..b("cow", BoxState::Rejected)
    };
    let duplicate = LabelBox {
        reject_reason: Some(RejectReason::Duplicate),
        ..b("sheep", BoxState::Rejected)
    };
    let small = LabelBox {
        reject_reason: Some(RejectReason::TooSmall),
        ..b("cat", BoxState::Rejected)
    };
    let unsure = LabelBox {
        difficult: true,
        ..b("bird", BoxState::Accepted)
    };
    // Relabelled by the reviewer: the proposal was a truck.
    let relabelled = LabelBox {
        model_label: Some("truck".into()),
        ..b("car", BoxState::Accepted)
    };
    // The model's spelling of the same class: the box's label.
    let spelled = LabelBox {
        model_label: Some("motorbike".into()),
        ..b("motorcycle", BoxState::Accepted)
    };
    // A name that says nothing: the box's label too.
    let blank = LabelBox {
        model_label: Some(" ".into()),
        ..b("train", BoxState::Accepted)
    };
    // Rejects and accepts nobody judged: a bulk reject by score, a model hint the page's save
    // default rejected, a labelers run's parked-spot accept.
    let low_score = LabelBox {
        reason: Some(super::super::bulk::LOW_SCORE_REASON.into()),
        ..b("giraffe", BoxState::Rejected)
    };
    let hint = |label: &str, state: BoxState| LabelBox {
        source: Source::Model,
        origin: Some(super::super::Origin::Suppressed),
        ..b(label, state)
    };
    let hint_defaulted = hint("zebra", BoxState::Rejected);
    let parked = LabelBox {
        reason: Some(super::super::spots::PARKED_REASON.into()),
        ..b("bear", BoxState::Accepted)
    };
    // Judged: a hint the reviewer kept, one rejected with a reason, a reply's prediction
    // rejected.
    let hint_kept = hint("kite", BoxState::Accepted);
    let hint_judged = LabelBox {
        reject_reason: Some(RejectReason::FalsePositive),
        ..hint("umbrella", BoxState::Rejected)
    };
    let prediction_rejected = LabelBox {
        source: Source::Model,
        origin: Some(super::super::Origin::Prediction),
        ..b("elephant", BoxState::Rejected)
    };
    let l = LabelFile {
        status: Status::Reviewed,
        boxes: vec![
            b("bicycle", BoxState::Rejected),
            b("dog", BoxState::Accepted),
            b("bus", BoxState::Pending),
            human,
            human_rejected,
            dismissed,
            duplicate,
            small,
            unsure,
            relabelled,
            spelled,
            blank,
            low_score,
            hint_defaulted,
            parked,
            hint_kept,
            hint_judged,
            prediction_rejected,
        ],
        ..LabelFile::default()
    };
    assert_eq!(
        proposed_labels(&l),
        BTreeSet::from([
            "bicycle",
            "dog",
            "elephant",
            "kite",
            "motorcycle",
            "train",
            "truck",
            "umbrella"
        ])
    );
}

#[test]
fn balance_sinks_a_camera_whose_proposals_of_the_class_were_rejected() {
    use super::super::bulk::test_support::put_frame_at;
    use super::super::tests_support::auto_box;
    use super::super::{LabelBox, RejectReason};
    let dir = crate::test_dirs::TempDir::unmade("queue");
    let reviewed = |cam: &str, stem: &str, boxes: Vec<LabelBox>| {
        let rel = put_frame_at(&dir, cam, stem, (64, 48), None, Vec::new());
        let frame = Frame::resolve(&dir, &rel).unwrap();
        let l = LabelFile {
            status: Status::Reviewed,
            boxes,
            ..LabelFile::default()
        };
        super::super::write(&frame.labels, &l).unwrap();
    };
    // The most reviewed class: cars on gate.
    for i in 0..12 {
        let car = LabelBox {
            state: BoxState::Accepted,
            ..auto_box("car")
        };
        reviewed("gate", &format!("r_car{i:02}"), vec![car]);
    }
    // A bush the model calls a bicycle: proposed and rejected on 10 reviewed frames of bush.
    for i in 0..10 {
        let bush = LabelBox {
            state: BoxState::Rejected,
            reject_reason: Some(RejectReason::FalsePositive),
            ..auto_box("bicycle")
        };
        reviewed("bush", &format!("r_bush{i:02}"), vec![bush]);
    }
    let pending = |cam: &str| {
        let bike = LabelBox {
            score: Some(0.6),
            ..auto_box("bicycle")
        };
        put_frame_at(&dir, cam, "u_bike", (64, 48), None, vec![bike])
    };
    // The same frame on both cameras.
    let on_bush = pending("bush");
    let on_lane = pending("lane");
    let f = Filters {
        balance: Balance::parse("class").unwrap(),
        status: StatusFilter::Is(Status::Unreviewed),
        source: QueueSource::All,
        wanted: Some((["car", "bicycle"].map(String::from).to_vec(), Vec::new())),
        ..Filters::default()
    };
    let q = build(&dir, &f);
    let frames: Vec<&str> = q.items.iter().map(|i| i.frame.as_str()).collect();
    assert_eq!(frames, [on_lane.as_str(), on_bush.as_str()]);
    let need = |rel: &str| {
        q.items
            .iter()
            .find(|i| i.frame == rel)
            .and_then(|i| i.uncertainty.balance.clone())
            .unwrap()
    };
    let (lane, bush) = (need(&on_lane), need(&on_bush));
    // bicycle: 0 of 12 reviewed, so 1000 x 0.6; on bush x 2 / 12.
    assert_eq!((lane.score, lane.class_proposed), (600, None));
    assert_eq!(
        (bush.score, bush.class_kept, bush.class_proposed),
        (100, Some(0), Some(10))
    );
    assert_eq!(bush.class.as_deref(), Some("bicycle"));
    let tally = q.balance.unwrap();
    assert_eq!(
        tally.precision["bush"]["bicycle"],
        Kept {
            kept: 0,
            proposed: 10
        }
    );
    assert_eq!(
        tally.precision["gate"]["car"],
        Kept {
            kept: 12,
            proposed: 12
        }
    );
}

#[test]
fn balance_puts_the_rarest_class_and_camera_first_and_lists_the_same_frames() {
    use super::super::bulk::test_support::put_frame_at;
    use super::super::tests_support::auto_box;
    let dir = crate::test_dirs::TempDir::unmade("queue");
    let put = |cam: &str, stem: &str, labels: &[&str]| {
        let boxes = labels.iter().map(|l| auto_box(l)).collect();
        put_frame_at(&dir, cam, stem, (64, 48), None, boxes)
    };
    let reviewed = |cam: &str, stem: &str, label: &str| {
        let mut b = auto_box(label);
        b.state = BoxState::Accepted;
        let rel = put(cam, stem, &[]);
        let frame = Frame::resolve(&dir, &rel).unwrap();
        let l = LabelFile {
            status: Status::Reviewed,
            boxes: vec![b],
            ..LabelFile::default()
        };
        super::super::write(&frame.labels, &l).unwrap();
    };
    // Reviewed: car 3 on camera a, truck 1 on camera b, no empty frame.
    for stem in ["r1", "r2", "r3"] {
        reviewed("a", stem, "car");
    }
    reviewed("b", "r4", "truck");
    let car = put("a", "u_car", &["car"]);
    let carb = put("b", "u_carb", &["car"]);
    let truck = put("a", "u_truck", &["truck", "car"]);
    let empty = put("a", "u_empty", &[]);
    // Only an unwanted class: weighed as an empty frame.
    let dog = put("a", "u_dog", &["dog"]);
    let f = |by: &str| Filters {
        balance: Balance::parse(by).unwrap(),
        wanted: Some((["car", "truck"].map(String::from).to_vec(), Vec::new())),
        ..Filters::default()
    };
    let frames = |f: &Filters| -> Vec<String> {
        build(&dir, f).items.into_iter().map(|i| i.frame).collect()
    };
    // Ties fall to the usual order, here the path.
    let usual = frames(&f(""));
    assert_eq!(
        usual,
        [
            car.clone(),
            dog.clone(),
            empty.clone(),
            truck.clone(),
            carb.clone()
        ]
    );
    assert_eq!(
        frames(&f("class")),
        [
            dog.clone(),
            empty.clone(),
            truck.clone(),
            car.clone(),
            carb.clone()
        ],
        "no empty frame reviewed yet, then truck (1 of 3), then car"
    );
    assert_eq!(
        frames(&f("camera")),
        [
            carb.clone(),
            car.clone(),
            dog.clone(),
            empty.clone(),
            truck.clone()
        ]
    );
    assert_eq!(
        frames(&f("class,camera")),
        [dog.clone(), empty, carb, truck.clone(), car],
        "the car of camera b (666) before the 0.5 truck (666 x 0.5 = 333)"
    );
    let q = build(&dir, &f("class,camera"));
    let tally = q.balance.as_ref().unwrap();
    assert_eq!(
        tally.classes,
        BTreeMap::from([("car".into(), 3), ("truck".into(), 1)])
    );
    assert_eq!(
        (tally.empty, tally.cameras["a"], tally.cameras["b"]),
        (0, 3, 1)
    );
    let need = |rel: &str| {
        q.items
            .iter()
            .find(|i| i.frame == rel)
            .and_then(|i| i.uncertainty.balance.clone())
            .unwrap()
    };
    let t = need(&truck);
    assert_eq!(
        (t.class.as_deref(), t.class_reviewed),
        (Some("truck"), Some(1))
    );
    assert_eq!(
        (t.camera_reviewed, t.scene_reviewed, t.score, t.class_score),
        (Some(3), None, 333, Some(0.5))
    );
    let d = need(&dog);
    assert_eq!(
        (d.class, d.class_reviewed, d.score, d.class_score),
        (None, Some(0), 1000, None)
    );
    // Off: no score on the items, no tally.
    let plain = build(&dir, &f(""));
    assert!(plain.balance.is_none());
    assert!(plain.items.iter().all(|i| i.uncertainty.balance.is_none()));
}

#[test]
fn balance_puts_a_likely_box_of_the_rare_class_before_an_unlikely_one() {
    use super::super::bulk::test_support::put_frame_at;
    use super::super::tests_support::auto_box;
    let dir = crate::test_dirs::TempDir::unmade("queue");
    let put = |stem: &str, boxes: &[(&str, f32)]| {
        let boxes = boxes
            .iter()
            .map(|(l, s)| super::super::LabelBox {
                score: Some(*s),
                ..auto_box(l)
            })
            .collect();
        put_frame_at(&dir, "a", stem, (64, 48), None, boxes)
    };
    let rel = put("r1", &[]);
    let mut car = auto_box("car");
    car.state = BoxState::Accepted;
    let l = LabelFile {
        status: Status::Reviewed,
        boxes: vec![car],
        ..LabelFile::default()
    };
    super::super::write(&Frame::resolve(&dir, &rel).unwrap().labels, &l).unwrap();
    // Truck has no reviewed frame: 1000 x confidence. A 0.48 truck sits closest to the 0.5
    // threshold, so the usual order opens on it.
    let unlikely = put("u1", &[("truck", 0.48)]);
    let likely = put("u2", &[("truck", 0.95), ("car", 0.9)]);
    let middling = put("u3", &[("truck", 0.6)]);
    let f = |by: &str| Filters {
        balance: Balance::parse(by).unwrap(),
        wanted: Some((["car", "truck"].map(String::from).to_vec(), Vec::new())),
        status: StatusFilter::Is(Status::Unreviewed),
        ..Filters::default()
    };
    let q = build(&dir, &f("class"));
    let order: Vec<_> = q.items.iter().map(|i| i.frame.clone()).collect();
    assert_eq!(order, [likely.clone(), middling, unlikely.clone()]);
    let first = q.items[0].uncertainty.balance.clone().unwrap();
    assert_eq!(
        (first.class.as_deref(), first.score, first.class_score),
        (Some("truck"), 950, Some(0.95))
    );
    let usual: Vec<_> = build(&dir, &f(""))
        .items
        .into_iter()
        .map(|i| i.frame)
        .collect();
    assert_eq!(
        usual.first(),
        Some(&unlikely),
        "the usual order is the uncertain one"
    );
}

/// [`build`] as one loop over one frame at a time, [`Frame::resolve`] per frame: what the day
/// by day walk must keep answering.
fn serial_build(dir: &Path, f: &Filters) -> Queue {
    let mut q = Queue::default();
    let mut cameras = BTreeSet::new();
    let mut seen_labels = BTreeSet::new();
    let mut span: MsSpan = None;
    for c in candidates(dir, f.source) {
        cameras.insert(c.camera.clone());
        if f.scene.as_ref().is_some_and(|s| *s != c.scene)
            || f.camera.as_ref().is_some_and(|s| *s != c.camera)
            || f.bucket.is_some_and(|b| !c.buckets.contains(&b))
        {
            continue;
        }
        let Some(frame) = Frame::resolve(dir, &c.rel) else {
            continue;
        };
        let (Ok(rec), Ok(labels)) = (frame.record(), frame.labels()) else {
            q.unreadable += 1;
            continue;
        };
        let classes = frame_labels(&rec, labels.as_ref());
        let keep = f.label.is_empty() || f.label.iter().any(|l| classes.contains(l));
        seen_labels.extend(classes);
        DaySpan::widen(&mut span, recommend::event_ms(&rec.timestamp));
        if !keep || !f.range.keeps(&rec.timestamp) {
            continue;
        }
        q.counts.add(labels.as_ref());
        let status = labels.as_ref().map_or(Status::Unreviewed, |l| l.status);
        if let StatusFilter::Is(s) = f.status
            && s != status
        {
            continue;
        }
        if !f.auto_keeps(labels.as_ref()) {
            continue;
        }
        let (refine_open, refine_strength) = f.refine_open(labels.as_ref());
        let uncertainty = Uncertainty {
            overlap_strength: f.overlap_strength(labels.as_ref()),
            agreed_boxes: f.agreed_boxes(labels.as_ref()),
            refine_strength,
            refine_open,
            ..Uncertainty::of(&rec).with_labels(labels.as_ref())
        };
        q.items.push(Item {
            frame: c.rel,
            timestamp: rec.timestamp.clone(),
            scene: c.scene,
            camera: c.camera,
            model: rec.model.clone(),
            buckets: c.buckets,
            status,
            queued: c.queued,
            uncertainty,
            event_rank: None,
            random_pick: false,
        });
    }
    match f.order {
        Order::Newest => sort_by_time(&mut q.items, true),
        Order::Oldest => sort_by_time(&mut q.items, false),
        _ => sort_items(&mut q.items),
    }
    q.cameras = cameras.into_iter().collect();
    q.labels = seen_labels.into_iter().collect();
    q.dates = DaySpan::of(span, f.range.zone());
    q
}

/// [`tally`] likewise.
fn serial_tally(dir: &Path) -> Tally {
    let mut t = Tally::default();
    for c in candidates(dir, QueueSource::All) {
        let Some(frame) = Frame::resolve(dir, &c.rel) else {
            continue;
        };
        match frame.labels() {
            Ok(labels) => t.add(&c, labels.as_ref()),
            Err(_) => t.unreadable += 1,
        }
    }
    t
}

/// A seeded folder of every kind of frame the walks meet: frames with and without a label file
/// across scenes, cameras and days, gone frames and a gone day, an unreadable sidecar, an
/// unreadable label file, review lines in a shuffled order, lines whose camera or scene differ
/// from their path, a line naming a sidecar, indexed frames in and out of the queue.
fn mixed_folder(dir: &Path) {
    use super::super::tests_support::auto_box;
    use super::super::write;
    use crate::collect::record::IndexLine;
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        usize::try_from(seed % n as u64).unwrap()
    };
    let classes = ["person", "car", "dog", "truck"];
    let mut queued: Vec<serde_json::Value> = Vec::new();
    let line = |rel: &str, scene: &str, camera: &str, buckets: Vec<Bucket>| {
        serde_json::json!({
            "version": 1, "frame": rel, "sidecar": rel.replace(".jpg", ".json"), "id": "x",
            "buckets": buckets, "scene": scene, "camera": camera,
            "queued_at": "2026-10-21T00:00:00Z",
        })
    };
    let mut index: BTreeMap<PathBuf, String> = BTreeMap::new();
    for i in 0..120 {
        let scene = ["day", "night", "ir"][next(3)];
        let camera = ["gate", "yard", "porch"][next(3)];
        let date = format!("2026-10-{:02}", 20 + next(4));
        let stem = format!("20261021T{i:06}000Z_f{i}");
        let day = dir.join(scene).join(camera).join(&date);
        std::fs::create_dir_all(&day).unwrap();
        let rel = format!("{scene}/{camera}/{date}/{stem}.jpg");
        let bucket = [Bucket::Positive, Bucket::Empty, Bucket::Suppressed][next(3)];
        let mut r = empty_record();
        r.id = stem.clone();
        r.scene = scene.into();
        r.camera = camera.into();
        // Ties on purpose: only the frame path orders these. Four hours of the folder's day,
        // and one frame in five on the evening before (UTC), as a collector east of UTC
        // files it: sane data, which `TimeRange::may_hold_folder` never drops.
        let folder_day = 20 + (date.as_bytes()[9] - b'0') as usize;
        r.timestamp = if i % 5 == 0 {
            format!("2026-10-{:02}T20:00:{:02}Z", folder_day - 1, next(5))
        } else {
            format!(
                "2026-10-{folder_day:02}T{:02}:00:{:02}Z",
                i / 2 % 4 * 6,
                next(5)
            )
        };
        r.threshold = 0.5;
        r.model = format!("m{}", next(2));
        r.buckets = vec![bucket];
        let d = Det {
            label: classes[next(4)].into(),
            score: 0.5 + next(5) as f32 / 10.0,
            bbox: [0.0, 0.0, 10.0, 10.0],
        };
        if next(5) > 0 {
            r.predictions = vec![d.clone()];
            r.raw = vec![d];
        }
        std::fs::write(day.join(format!("{stem}.jpg")), b"x").unwrap();
        std::fs::write(
            day.join(format!("{stem}.json")),
            serde_json::to_vec(&r).unwrap(),
        )
        .unwrap();
        let labels = day.join(format!("{stem}{}", super::super::LABELS_SUFFIX));
        match next(12) {
            // No label file (a third of the frames).
            0..=3 => {}
            4 => {
                std::fs::write(&labels, b"{ not json").unwrap();
            }
            5 => {
                std::fs::write(day.join(format!("{stem}.json")), b"{ not json").unwrap();
            }
            6 => {
                std::fs::remove_file(day.join(format!("{stem}.jpg"))).unwrap();
            }
            7 => {
                std::fs::remove_file(day.join(format!("{stem}.json"))).unwrap();
            }
            _ => {
                let mut b = auto_box(classes[next(4)]);
                b.auto.triage = Some(Triage::Review);
                b.auto.likely = next(2) == 0;
                let mut stacked = b.clone();
                stacked.bbox[2] -= 1.0;
                if next(3) > 0 {
                    b.state = BoxState::Accepted;
                    stacked.state = BoxState::Rejected;
                }
                let f = LabelFile {
                    status: [Status::Unreviewed, Status::Reviewed, Status::Skipped][next(3)],
                    boxes: vec![b, stacked],
                    ..LabelFile::default()
                };
                write(&labels, &f).unwrap();
            }
        }
        let il = IndexLine {
            id: stem.clone(),
            timestamp: r.timestamp.clone(),
            scene: scene.into(),
            camera: camera.into(),
            model: r.model.clone(),
            buckets: r.buckets.clone(),
            labels: vec![],
            bytes: 1,
        };
        let text = index.entry(day.join(layout::INDEX_FILE)).or_default();
        text.push_str(&serde_json::to_string(&il).unwrap());
        text.push('\n');
        if next(2) == 0 {
            // A review line may disagree with the path it names.
            let (s, c) = match i % 7 {
                0 => ("day", "elsewhere"),
                1 => (scene, "elsewhere"),
                _ => (scene, camera),
            };
            queued.push(line(&rel, s, c, vec![bucket]));
        }
    }
    for (path, text) in index {
        std::fs::write(path, text).unwrap();
    }
    queued.push(line(
        "ir/gate/2026-01-01/20260101T000000000Z_gone.jpg",
        "ir",
        "lost-camera",
        vec![Bucket::Positive],
    ));
    queued.push(line(
        "ir/gate/2026-10-20/20261021T000001000Z_f1.json",
        "ir",
        "sidecar-line",
        vec![],
    ));
    for i in (1..queued.len()).rev() {
        queued.swap(i, next(i + 1));
    }
    let text: String = queued.iter().map(|l| format!("{l}\n")).collect();
    std::fs::write(dir.join(REVIEW_QUEUE_FILE), text).unwrap();
}

#[test]
fn the_day_by_day_walks_answer_what_one_loop_answers() {
    let dir = crate::test_dirs::TempDir::unmade("queue");
    mixed_folder(&dir);
    let all = Filters {
        source: QueueSource::All,
        status: StatusFilter::Any,
        ..Filters::default()
    };
    let reference = serial_build(&dir, &all);
    assert!(reference.items.len() > 30, "{}", reference.items.len());
    assert!(reference.unreadable > 3, "{}", reference.unreadable);
    assert!(reference.cameras.iter().any(|c| c == "lost-camera"));
    assert!(reference.cameras.iter().any(|c| c == "elsewhere"));
    assert!(reference.counts.per_class.len() > 1);
    // The span is of the frames' own times (a gone frame's folder plays no part), in the
    // filter's zone (UTC for `Filters::default()`; Los Angeles is 7 hours behind): here every
    // readable frame is listed, so it is their first and last day.
    let span_of = |q: &Queue, zone: crate::clock::Zone| {
        let days: BTreeSet<String> = q
            .items
            .iter()
            .filter_map(|i| recommend::event_ms(&i.timestamp))
            .filter_map(chrono::DateTime::<chrono::Utc>::from_timestamp_millis)
            .map(|t| zone.display_date(t))
            .collect();
        Some(DaySpan {
            first: days.first().unwrap().clone(),
            last: days.last().unwrap().clone(),
        })
    };
    assert_eq!(
        reference.dates,
        span_of(&reference, crate::clock::Zone::Utc)
    );
    let la: crate::clock::Zone = "America/Los_Angeles".parse().unwrap();
    let in_la = Filters {
        range: TimeRange::any_in(la),
        ..all.clone()
    };
    let la_reference = serial_build(&dir, &in_la);
    assert_eq!(la_reference.dates, span_of(&la_reference, la));
    let range = |df, tf, dt, tt, zone| TimeRange::parse(df, tf, dt, tt, zone).unwrap();
    let classes: Vec<String> = ["person", "car"].map(String::from).to_vec();
    let filters = [
        Filters::default(),
        all.clone(),
        Filters {
            status: StatusFilter::Is(Status::Reviewed),
            ..all.clone()
        },
        Filters {
            scene: Some("day".into()),
            ..all.clone()
        },
        Filters {
            camera: Some("elsewhere".into()),
            ..all.clone()
        },
        Filters {
            bucket: Some(Bucket::Suppressed),
            ..all.clone()
        },
        Filters {
            label: BTreeSet::from(["person".to_string(), "dog".to_string()]),
            ..all.clone()
        },
        Filters {
            auto: Some(AutoFilter::Review),
            ..all.clone()
        },
        Filters {
            auto: Some(AutoFilter::Overlaps),
            wanted: Some((classes, Vec::new())),
            ..all.clone()
        },
        in_la.clone(),
        Filters {
            range: range(Some("2026-10-20"), None, Some("2026-10-20"), None, la),
            ..all.clone()
        },
        Filters {
            order: Order::Newest,
            range: range(
                Some("2026-10-20"),
                Some("12:00"),
                Some("2026-10-21"),
                Some("06:00"),
                crate::clock::Zone::Utc,
            ),
            ..all.clone()
        },
        Filters {
            range: range(None, None, Some("2026-10-20"), Some("23:00"), la),
            ..Filters::default()
        },
        Filters {
            order: Order::Oldest,
            ..all.clone()
        },
    ];
    // What is listed and counted, apart from what is gathered before the range (which the
    // folder skip of `build` narrows).
    let listed = |q: &Queue| Queue {
        dates: None,
        labels: Vec::new(),
        unreadable: 0,
        ..q.clone()
    };
    let mut skipped = 0;
    for f in &filters {
        let want = serial_build(&dir, f);
        let bytes = serde_json::to_vec(&want).unwrap();
        for threads in [1, 2, 4, 8] {
            let got = build_on(&dir, f, Some(threads), Folders::Every);
            assert_eq!(got, want, "{threads} threads, {f:?}");
            assert_eq!(serde_json::to_vec(&got).unwrap(), bytes);
            let ranged = build_on(&dir, f, Some(threads), Folders::InRange);
            assert_eq!(listed(&ranged), listed(&want), "{threads} threads, {f:?}");
        }
        assert_eq!(build_every_folder(&dir, f), want, "{f:?}");
        let ranged = build(&dir, f);
        assert_eq!(listed(&ranged), listed(&want), "{f:?}");
        skipped += usize::from(ranged != want);
    }
    assert!(skipped > 0, "no range skipped a folder");
    let want = serial_tally(&dir);
    assert!(want.unreadable > 0 && want.frames > 30, "{want:?}");
    assert!(!want.coverage.is_empty());
    for threads in [1, 2, 4, 8] {
        assert_eq!(tally_on(&dir, Some(threads)), want, "{threads} threads");
    }
    assert_eq!(tally(&dir), want);
    // The Train area's "frames to review" is the Review tab's default list: the same number as
    // its Remaining, whatever the folder holds.
    let page = Filters::from_query(&BTreeMap::from([
        ("status".to_string(), "unreviewed".to_string()),
        ("source".to_string(), "queue".to_string()),
    ]))
    .unwrap();
    let shown = build(&dir, &page).counts;
    assert!(
        shown.remaining > 0 && want.to_review > shown.remaining,
        "{shown:?}"
    );
    // The walk reads no sidecar: a frame to review whose sidecar is gone or does not read is
    // one Review cannot show (it counts it as unreadable). The rest are the same frames.
    let no_sidecar = candidates(&dir, QueueSource::Queue)
        .iter()
        .filter_map(|c| Frame::resolve(&dir, &c.rel))
        .filter(|f| {
            matches!(f.labels(), Ok(l) if l.as_ref().is_none_or(|l| l.status == Status::Unreviewed))
                && f.record().is_err()
        })
        .count() as u64;
    assert!(no_sidecar > 0, "the folder has such frames");
    assert_eq!(want.queued_to_review, shown.remaining + no_sidecar);
    assert_eq!(
        build(&dir, &Filters::default()).counts.remaining,
        shown.remaining
    );
}

#[test]
fn a_listed_map_lists_what_build_lists_in_its_order_on_any_threads() {
    let dir = crate::test_dirs::TempDir::unmade("queue");
    mixed_folder(&dir);
    let all = Filters {
        source: QueueSource::All,
        status: StatusFilter::Any,
        ..Filters::default()
    };
    for order in [Order::Uncertain, Order::Recommended, Order::Newest] {
        for status in [StatusFilter::Any, StatusFilter::Is(Status::Unreviewed)] {
            let f = Filters {
                status,
                order,
                ..all.clone()
            };
            // A frame's own time and label file, and a frame `each` makes nothing of is left out.
            let want: Vec<(String, (String, Option<LabelFile>))> = build(&dir, &f)
                .items
                .into_iter()
                .filter(|i| i.model == "m0")
                .map(|i| {
                    let labels = Frame::resolve(&dir, &i.frame).unwrap().labels().unwrap();
                    (i.frame, (i.timestamp, labels))
                })
                .collect();
            assert!(want.len() > 5, "{}", want.len());
            for threads in [1, 2, 4, 8] {
                let got = listed_map_on(&dir, &f, Some(threads), &|rec, labels| {
                    (rec.model == "m0").then(|| (rec.timestamp.clone(), labels.cloned()))
                });
                assert_eq!(got, want, "{threads} threads, {f:?}");
            }
        }
    }
}

#[test]
fn a_labelled_map_lists_what_labelled_lists_in_its_order() {
    let dir = crate::test_dirs::TempDir::unmade("queue");
    mixed_folder(&dir);
    let drop_some = |rel: &str| !rel.contains("_f1");
    for f in [
        Filters::default(),
        Filters {
            scene: Some("night".into()),
            ..Filters::default()
        },
        Filters {
            bucket: Some(Bucket::Positive),
            ..Filters::default()
        },
        Filters {
            label: BTreeSet::from(["car".to_string()]),
            ..Filters::default()
        },
    ] {
        let want: Vec<(String, LabelFile)> = labelled(&dir, &f, &drop_some).collect();
        let got = labelled_map(&dir, &f, &drop_some, &|rel, l| Some((rel.to_string(), l)));
        assert_eq!(got, want, "{f:?}");
    }
    assert!(labelled(&dir, &Filters::default(), &drop_some).count() > 10);
    let files = super::super::label_files(&dir);
    let names = |day: &[(String, PathBuf)]| -> Vec<String> {
        day.iter().map(|(rel, _)| rel.clone()).collect()
    };
    let want: Vec<String> = files.iter().map(|(rel, _)| rel.clone()).collect();
    for threads in [1, 3, 8] {
        assert_eq!(over_days_on(&files, threads, &names), want);
    }
}

/// N87: a day index, a review queue and a folder that cannot be read are counted by the list and by
/// the class counts, never taken for empty.
#[test]
fn what_could_not_be_read_is_counted_and_never_empty() {
    use super::super::bulk::test_support::put_frame_at;
    let dir = crate::test_dirs::TempDir::new("queue-unread");
    for camera in ["a", "b"] {
        put_frame_at(
            &dir,
            camera,
            "20261021T010203004Z_x",
            (64, 48),
            None,
            vec![],
        );
        let line = serde_json::json!({
            "id": "20261021T010203004Z_x", "timestamp": "2026-10-21T01:02:03.004Z", "scene": "ir",
            "camera": camera, "model": "m", "buckets": [], "labels": [], "bytes": 1,
        });
        let index = dir.join("ir").join(camera).join("2026-10-21/index.jsonl");
        layout::append_line(&index, &line.to_string()).unwrap();
    }
    let filters = |source| Filters {
        source,
        status: StatusFilter::Any,
        ..Filters::default()
    };
    let look = |source| {
        let q = build(&dir, &filters(source));
        let (listed, unread) = candidates_checked(&dir, source);
        assert_eq!(listed.len(), q.items.len());
        assert_eq!(unread.len() as u64, q.unreadable, "{unread:?}");
        (q.items.len(), q.unreadable)
    };
    assert_eq!(look(QueueSource::All), (2, 0));
    assert_eq!(look(QueueSource::Queue), (2, 0));
    assert_eq!(tally(&dir).unreadable, 0);
    // The queue: a folder in its place fails a read on every OS.
    let queue = dir.join(REVIEW_QUEUE_FILE);
    std::fs::remove_file(&queue).unwrap();
    assert_eq!(look(QueueSource::Queue), (0, 0), "no queue is an empty one");
    std::fs::create_dir(&queue).unwrap();
    assert_eq!(look(QueueSource::Queue), (0, 1));
    assert_eq!(
        look(QueueSource::All),
        (2, 1),
        "the day indexes still list them"
    );
    // A day index too.
    let index = dir.join("ir/a/2026-10-21/index.jsonl");
    std::fs::remove_file(&index).unwrap();
    std::fs::create_dir(&index).unwrap();
    assert_eq!(look(QueueSource::All), (1, 2));
    assert_eq!(tally(&dir).unreadable, 2);
    // And a camera folder.
    let _broken = layout::break_off(&dir.join("ir/b"), 0);
    assert_eq!(look(QueueSource::All), (0, 3));
    assert_eq!(
        look(QueueSource::Queue),
        (0, 1),
        "the queue needs no folder"
    );
    assert_eq!(tally(&dir).unreadable, 3);
    // None of it is a damaged line as well: the page adds the two up.
    assert_eq!(layout::damaged_lines(&dir, true), 0);
}

/// N134: [`labelled_map_checked`] counts the label files, the sidecars its filters need and the folders that
/// do not read; not a frame that is gone, nor one its caller did not ask for.
#[test]
fn a_labelled_map_counts_what_it_could_not_read() {
    use super::super::bulk::test_support::put_frame_at;
    let dir = crate::test_dirs::TempDir::new("labelled-unread");
    for (camera, stem) in [("a", "a1"), ("a", "a2"), ("a", "a3"), ("b", "b1")] {
        put_frame_at(&dir, camera, stem, (64, 48), None, vec![]);
    }
    let read = |f: &Filters, keep: &dyn Fn(&str) -> bool| {
        let (got, unread) = labelled_map_checked(&dir, f, keep, &|rel, _| Some(rel.to_string()));
        assert_eq!(
            got,
            labelled_map(&dir, f, keep, &|rel, _| Some(rel.to_string()))
        );
        (got.len(), unread)
    };
    let every = Filters::default();
    assert_eq!(read(&every, &|_| true), (4, 0));
    let day = dir.join("ir/a/2026-10-21");
    std::fs::write(day.join("a1.labels.json"), b"{ not json").unwrap();
    assert_eq!(read(&every, &|_| true), (3, 1));
    assert_eq!(read(&every, &|rel| !rel.contains("a1")), (3, 0));
    // A sidecar is read only for a filter that needs it (every frame here is of no bucket).
    std::fs::write(day.join("a2.json"), b"{ not json").unwrap();
    assert_eq!(read(&every, &|_| true), (3, 1));
    let bucket = Filters {
        bucket: Some(Bucket::Positive),
        ..Filters::default()
    };
    assert_eq!(read(&bucket, &|_| true).1, 1, "a2; a1 is not of the bucket");
    // Gone is not unread.
    std::fs::remove_file(day.join("a3.jpg")).unwrap();
    assert_eq!(read(&every, &|_| true), (2, 1));
    let _broken = layout::break_off(&dir.join("ir/b"), 0);
    assert_eq!(read(&every, &|_| true), (1, 2));
}

/// The same for a label file and a day folder this account may not read.
#[cfg(unix)]
#[test]
fn a_labelled_map_counts_what_it_may_not_read() {
    use super::super::bulk::test_support::put_frame_at;
    use std::os::unix::fs::PermissionsExt as _;
    let dir = crate::test_dirs::TempDir::new("labelled-rights");
    for (camera, stem) in [("a", "a1"), ("a", "a2"), ("b", "b1")] {
        put_frame_at(&dir, camera, stem, (64, 48), None, vec![]);
    }
    let file = dir.join("ir/a/2026-10-21/a1.labels.json");
    for path in [&file, &dir.join("ir/b/2026-10-21")] {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o000)).unwrap();
    }
    if std::fs::read(&file).is_ok() {
        // Running as root: permissions do not stop a read.
        return;
    }
    let (got, unread) = labelled_map_checked(&dir, &Filters::default(), &|_| true, &|rel, _| {
        Some(rel.to_string())
    });
    assert_eq!(got, ["ir/a/2026-10-21/a2.jpg"]);
    assert_eq!(unread, 2);
}

/// N134: a day folder whose files can be named but not looked at. No frame of it is certainly gone, so the
/// label walk and the tally count each; a symlinked label file stays out without a word.
#[cfg(unix)]
#[test]
fn frames_that_cannot_be_looked_at_are_counted_as_unread() {
    use super::super::bulk::test_support::put_frame_at;
    use std::os::unix::fs::PermissionsExt as _;
    let dir = crate::test_dirs::TempDir::new("labelled-unseen");
    for (camera, stem) in [("a", "a1"), ("a", "a2"), ("b", "b1"), ("b", "b2")] {
        put_frame_at(&dir, camera, stem, (64, 48), None, vec![]);
    }
    let counts = || {
        let (got, unread) =
            labelled_map_checked(&dir, &Filters::default(), &|_| true, &|rel, _| {
                Some(rel.to_string())
            });
        let t = tally(&dir);
        (got.len(), unread, t.frames, t.unreadable)
    };
    assert_eq!(counts(), (4, 0, 4, 0));
    let link = dir.join("ir/b/2026-10-21/b2.labels.json");
    std::fs::remove_file(&link).unwrap();
    std::os::unix::fs::symlink(dir.join("ir/a/2026-10-21/a1.labels.json"), &link).unwrap();
    assert_eq!(counts(), (3, 0, 3, 0), "a link is left out on purpose");
    let day = dir.join("ir/a/2026-10-21");
    std::fs::set_permissions(&day, std::fs::Permissions::from_mode(0o644)).unwrap();
    if std::fs::metadata(day.join("a1.jpg")).is_ok() {
        // Running as root: permissions do not stop a look.
        return;
    }
    // The tally cannot open the day's index either.
    assert_eq!(counts(), (1, 2, 1, 3));
}
