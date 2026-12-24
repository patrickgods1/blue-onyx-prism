//! Tests of the spot memory ([`super`]): what makes a spot, camera moves, the times of old and new
//! frame names, and the store on disk.

use super::super::tests_support::auto_box;
use super::*;

const AT: [f32; 4] = [10.0, 10.0, 50.0, 50.0]; // auto_box's place

fn temp() -> PathBuf {
    let d = std::env::temp_dir().join(format!("bop-spots-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn decision(day: &str, n: u32, label: &str, state: BoxState) -> Decision {
    Decision {
        frame: format!("day/cam/{day}/{}T00000000{n}Z_a.jpg", day.replace('-', "")),
        label: label.into(),
        bbox: AT,
        state,
        reject_reason: None,
        width: 640,
        height: 480,
    }
}

fn memory(decisions: Vec<Decision>, store: CameraSpots) -> CameraMemory {
    let h = History {
        camera: "cam".into(),
        decisions,
        truncated: false,
    };
    CameraMemory::in_zone(&h, store, Zone::Utc)
}

fn rejected(days: &[&str]) -> Vec<Decision> {
    days.iter()
        .enumerate()
        .map(|(i, d)| decision(d, u32::try_from(i).unwrap(), "car", BoxState::Rejected))
        .collect()
}

const FRAME: &str = "day/cam/2026-10-20/20261020T010203004Z_abcd.jpg";

fn hits(m: &CameraMemory, label: &str) -> usize {
    m.rejections_at(&auto_box(label), FRAME, 640, 480)
}

/// P1: the spot store makes its own folder inside a dataset folder that is there, never
/// the dataset folder.
#[test]
fn a_missing_dataset_folder_is_never_made_for_a_spot() {
    let root = temp();
    let dir = root.join("dataset");
    let at = Place {
        camera: "cam",
        width: 640,
        height: 480,
        label: "car",
        bbox: AT,
    };
    assert!(add_parked(&dir, &at, "2026-10-10").is_err());
    assert!(camera_moved(&dir, "cam", "2026-10-10T00:00:00Z", Zone::Utc).is_err());
    assert!(!dir.exists());
    std::fs::create_dir(&dir).unwrap();
    for new in [true, false] {
        assert_eq!(add_parked(&dir, &at, "2026-10-10").unwrap().1, new);
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_spot_takes_repeat_min_frames_at_one_place() {
    let store = CameraSpots::default;
    assert_eq!(hits(&memory(rejected(&["2026-10-10"]), store()), "car"), 0);
    let m = memory(rejected(&["2026-10-10", "2026-10-11"]), store());
    assert_eq!(hits(&m, "car"), 2);
    assert_eq!(hits(&m, "truck"), 2, "another vehicle at the place");
    assert_eq!(hits(&m, "dog"), 0, "another object");
    // Two boxes on one frame are one look.
    let one = rejected(&["2026-10-10", "2026-10-10"]);
    let same_frame = vec![one[0].clone(), one[0].clone()];
    assert_eq!(hits(&memory(same_frame, store()), "car"), 0);
    // Another frame size, and the frame's own decisions, say nothing.
    let mut other = rejected(&["2026-10-10", "2026-10-11"]);
    other[1].width = 1280;
    assert_eq!(hits(&memory(other, store()), "car"), 0);
    let mut own = rejected(&["2026-10-10", "2026-10-11"]);
    own[1].frame = FRAME.into();
    assert_eq!(hits(&memory(own, store()), "car"), 0);
    // Past the place.
    let m = memory(rejected(&["2026-10-10", "2026-10-11"]), store());
    let mut off = auto_box("car");
    off.bbox = [10.0, 10.0, 50.0, 33.0]; // IoU 0.575
    assert_eq!(m.rejections_at(&off, FRAME, 640, 480), 0);
}

#[test]
fn only_rejections_of_the_thirty_days_before_the_frame_count() {
    let store = CameraSpots::default;
    // 30 days before 2026-10-20 is 2026-09-20.
    let edge = memory(rejected(&["2026-09-20", "2026-09-21"]), store());
    assert_eq!(hits(&edge, "car"), 2, "day 30 is in");
    let past = memory(rejected(&["2026-09-19", "2026-09-21"]), store());
    assert_eq!(hits(&past, "car"), 0, "day 31 is out");
    let same_day = memory(rejected(&["2026-10-20", "2026-10-20"]), store());
    assert_eq!(hits(&same_day, "car"), 2, "the frame's own date is in");
    let later = memory(rejected(&["2026-10-21", "2026-10-22"]), store());
    assert_eq!(hits(&later, "car"), 0, "a rejection after the frame is not");
}

#[test]
fn a_mixed_place_is_no_spot_and_an_accept_counts_at_any_age() {
    let store = CameraSpots::default;
    let mut d = rejected(&["2026-10-10", "2026-10-11", "2026-10-12"]);
    d.push(decision("2026-10-13", 9, "car", BoxState::Accepted));
    assert_eq!(hits(&memory(d.clone(), store()), "car"), 0);
    // A truck accepted there is the same object.
    d.pop();
    d.push(decision("2026-10-13", 9, "truck", BoxState::Accepted));
    assert_eq!(hits(&memory(d.clone(), store()), "car"), 0);
    // Older than the window, and later than the frame: still something real comes here.
    d.pop();
    d.push(decision("2026-01-01", 9, "car", BoxState::Accepted));
    assert_eq!(hits(&memory(d.clone(), store()), "car"), 0);
    d.pop();
    d.push(decision("2026-12-01", 9, "car", BoxState::Accepted));
    assert_eq!(hits(&memory(d.clone(), store()), "car"), 0);
    // Another object accepted there is no mix.
    d.pop();
    d.push(decision("2026-10-13", 9, "dog", BoxState::Accepted));
    assert_eq!(hits(&memory(d, store()), "car"), 3);
}

#[test]
fn a_camera_move_ends_the_past_exactly() {
    let store = |moved: &str| CameraSpots {
        moved_at: Some(moved.into()),
        ..CameraSpots::default()
    };
    let d = rejected(&["2026-10-10", "2026-10-11"]);
    let m = memory(d.clone(), store("2026-10-12T00:00:00.000Z"));
    assert_eq!(hits(&m, "car"), 0, "both before the move");
    let m = memory(d.clone(), store("2026-10-11T00:00:00.000Z"));
    assert_eq!(hits(&m, "car"), 0, "one before: under the minimum");
    let m = memory(d.clone(), store("2026-10-01T00:00:00.000Z"));
    assert_eq!(hits(&m, "car"), 2, "both after it");
    // An accepted box from before the move no longer mixes the spot.
    let mut mixed = rejected(&["2026-10-10", "2026-10-11"]);
    mixed.push(decision("2026-10-02", 9, "car", BoxState::Accepted));
    let m = memory(mixed, store("2026-10-05T00:00:00.000Z"));
    assert_eq!(hits(&m, "car"), 2);
    // On the day of the move the stem's time decides, and no time means before.
    let rel = |stem: &str| layout::parse_rel(&format!("day/cam/2026-10-05/{stem}.jpg")).unwrap();
    let moved = "2026-10-05T12:00:00.000Z";
    assert!(!after_move(&rel("20261005T115959999Z_a"), moved, Zone::Utc));
    assert!(after_move(&rel("20261005T120000000Z_a"), moved, Zone::Utc));
    assert!(!after_move(&rel("cam-0001"), moved, Zone::Utc));
}

fn at(day: &str, stem: &str) -> layout::Rel {
    layout::parse_rel(&format!("day/cam/{day}/{stem}.jpg")).unwrap()
}

#[test]
fn old_utc_and_new_zone_stems_are_compared_as_instants() {
    let la: Zone = "America/Los_Angeles".parse().unwrap();
    // 2026-11-16 19:00 PST: the 17th in UTC, the 16th in Los Angeles.
    let moved = "2026-11-17T03:00:00.000Z";
    for zone in [la, Zone::Utc, "+14:00".parse().unwrap()] {
        let after = |day: &str, stem: &str| after_move(&at(day, stem), moved, zone);
        // Old stems in UTC folders.
        assert!(!after("2026-11-17", "20261117T025959999Z_a"));
        assert!(after("2026-11-17", "20261117T030000000Z_a"));
        // New stems in Los Angeles folders: the folder is the day before the move's UTC
        // date, and only the instant counts.
        assert!(!after("2026-11-16", "20261116T185959999-0800_a"));
        assert!(after("2026-11-16", "20261116T190000000-0800_a"));
        // Named at +05:30.
        assert!(!after("2026-11-17", "20261117T082959999p0530_a"));
        assert!(after("2026-11-17", "20261117T083000000p0530_a"));
        // An import's stem.
        assert!(after(
            "2026-11-16",
            "20261116T190000001-0800_imp-ab12-00003"
        ));
        // An unreadable `moved_at` puts every frame before it.
        assert!(!after_move(
            &at("2026-12-01", "20261201T000000000Z_a"),
            "moved",
            zone
        ));
    }
}

#[test]
fn without_a_time_in_the_name_the_folder_must_be_after_both_dates_of_the_move() {
    let la: Zone = "America/Los_Angeles".parse().unwrap();
    let east: Zone = "+14:00".parse().unwrap();
    let after = |day: &str, moved: &str, zone: Zone| after_move(&at(day, "cam-0001"), moved, zone);
    // 2026-11-17T03:00Z: the 17th in UTC, the 16th in Los Angeles, the 17th at +14:00.
    let moved = "2026-11-17T03:00:00.000Z";
    for zone in [la, Zone::Utc, east] {
        assert!(!after("2026-11-16", moved, zone), "{zone}");
        assert!(!after("2026-11-17", moved, zone), "{zone}: the UTC date");
        assert!(after("2026-11-18", moved, zone), "{zone}");
    }
    // 2026-11-17T12:00Z is the 18th at +14:00: a folder of the 18th may be from before.
    let moved = "2026-11-17T12:00:00.000Z";
    assert!(!after("2026-11-18", moved, east));
    assert!(after("2026-11-19", moved, east));
    assert!(after("2026-11-18", moved, la));
    // A camera memory places such frames the same way.
    let d = |frame: &str| Decision {
        frame: frame.into(),
        label: "car".into(),
        bbox: AT,
        state: BoxState::Rejected,
        reject_reason: None,
        width: 640,
        height: 480,
    };
    let h = History {
        camera: "cam".into(),
        decisions: vec![
            d("day/cam/2026-10-15/20261015T025959999Z_a.jpg"),
            d("day/cam/2026-10-14/20261014T200000000-0700_b.jpg"),
            d("day/cam/2026-10-15/20261015T083000000p0530_c.jpg"),
            d("day/cam/2026-10-15/cam-0001.jpg"),
            d("day/cam/2026-10-16/cam-0002.jpg"),
        ],
        truncated: false,
    };
    let store = CameraSpots {
        moved_at: Some("2026-10-15T03:00:00.000Z".into()),
        ..CameraSpots::default()
    };
    let m = CameraMemory::in_zone(&h, store, la);
    let mut kept: Vec<&str> = m.seen.iter().map(|s| s.frame.as_str()).collect();
    kept.sort_unstable();
    assert_eq!(
        kept,
        [
            "day/cam/2026-10-14/20261014T200000000-0700_b.jpg",
            "day/cam/2026-10-15/20261015T083000000p0530_c.jpg",
            "day/cam/2026-10-16/cam-0002.jpg",
        ]
    );
    assert_eq!(hits(&m, "car"), 3);
}

#[test]
fn the_page_window_takes_a_utc_folder_one_day_ahead_of_today() {
    // Rejections on two frames of a UTC folder dated the day after the zone's today (an
    // evening west of UTC, before the `timezone` key).
    let m = memory(
        rejected(&["2026-10-21", "2026-10-21"]),
        CameraSpots::default(),
    );
    let today = NaiveDate::from_ymd_opt(2026, 10, 20).unwrap();
    assert_eq!(m.rejected_spots(today).len(), 1);
    let m = memory(
        rejected(&["2026-10-22", "2026-10-22"]),
        CameraSpots::default(),
    );
    assert!(m.rejected_spots(today).is_empty(), "two days ahead");
}

#[test]
fn parked_needs_the_exact_label_and_the_stricter_iou() {
    let mut store = CameraSpots::default();
    store.parked.insert(
        size_key(640, 480),
        vec![Parked {
            label: "car".into(),
            bbox: AT,
            from: "2026-10-01".into(),
            retired: None,
        }],
    );
    let m = memory(Vec::new(), store.clone());
    assert!(m.parked_at(&auto_box("car"), 640, 480).is_some());
    assert!(m.parked_at(&auto_box("truck"), 640, 480).is_none());
    assert!(m.parked_near(&auto_box("truck"), 640, 480), "same object");
    assert!(m.parked_at(&auto_box("car"), 1280, 480).is_none());
    let mut loose = auto_box("car");
    loose.bbox = [10.0, 10.0, 50.0, 40.0]; // IoU 0.75
    assert!(m.parked_at(&loose, 640, 480).is_none());
    assert!(m.parked_near(&loose, 640, 480));
    store.parked.values_mut().flatten().for_each(|p| {
        p.retired = Some("2026-10-02".into());
    });
    let m = memory(Vec::new(), store);
    assert!(m.parked_at(&auto_box("car"), 640, 480).is_none());
    assert!(!m.parked_near(&auto_box("car"), 640, 480));
}

fn place(label: &'static str, bbox: [f32; 4]) -> Place<'static> {
    Place {
        camera: "cam",
        width: 640,
        height: 480,
        label,
        bbox,
    }
}

#[test]
fn the_store_round_trips_dedups_and_retires() {
    let dir = temp();
    assert_eq!(read(&dir, "cam").unwrap(), CameraSpots::default());
    let (p, new) = add_parked(&dir, &place("car", AT), "2026-10-01").unwrap();
    assert!(new);
    // The same spot again keeps its date.
    let (again, new) = add_parked(&dir, &place("car", AT), "2026-10-09").unwrap();
    assert!(!new);
    assert_eq!(again, p);
    // Another label at the place is another spot.
    assert!(
        add_parked(&dir, &place("truck", AT), "2026-10-09")
            .unwrap()
            .1
    );
    let on_disk: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("spots/cam.json")).unwrap()).unwrap();
    assert_eq!(on_disk["parked"]["640x480"][0]["from"], "2026-10-01");
    assert!(on_disk["parked"]["640x480"][0].get("retired").is_none());
    assert_eq!(read(&dir, "cam").unwrap().live_count(), 2);
    // Retired: not found again, and marking it again is a new spot from the new date.
    assert!(!retire(&dir, &place("bus", AT), "2026-10-10").unwrap());
    assert!(retire(&dir, &place("car", AT), "2026-10-10").unwrap());
    assert!(!retire(&dir, &place("car", AT), "2026-10-10").unwrap());
    assert_eq!(read(&dir, "cam").unwrap().live_count(), 1);
    let (back, new) = add_parked(&dir, &place("car", AT), "2026-10-11").unwrap();
    assert!(new);
    assert_eq!(back.from, "2026-10-11");
    // The move retires what is live and remembers when.
    assert_eq!(
        camera_moved(
            &dir,
            "cam",
            "2026-10-12T01:02:03.004Z",
            "America/Los_Angeles".parse().unwrap()
        )
        .unwrap(),
        2
    );
    let s = read(&dir, "cam").unwrap();
    assert_eq!(s.live_count(), 0);
    // `moved_at` stays UTC; the spots retire on the date in the zone (18:02 PDT the 11th).
    assert_eq!(s.moved_at.as_deref(), Some("2026-10-12T01:02:03.004Z"));
    let retired: Vec<Option<&str>> = s.parked["640x480"]
        .iter()
        .map(|p| p.retired.as_deref())
        .collect();
    assert_eq!(
        retired,
        [Some("2026-10-10"), Some("2026-10-11"), Some("2026-10-11")],
        "kept, retired"
    );
    // A `now` that is not RFC 3339 keeps its first ten characters, as before.
    add_parked(&dir, &place("car", AT), "2026-10-13").unwrap();
    camera_moved(&dir, "cam", "2026-10-14", Zone::Utc).unwrap();
    let s = read(&dir, "cam").unwrap();
    assert_eq!(
        s.parked["640x480"][3].retired.as_deref(),
        Some("2026-10-14")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_damaged_or_newer_store_is_refused_and_left_alone() {
    let dir = temp();
    let path = dir.join("spots/cam.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, "{ not json").unwrap();
    assert!(read(&dir, "cam").is_err());
    assert!(add_parked(&dir, &place("car", AT), "2026-10-01").is_err());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ not json");
    std::fs::write(&path, r#"{"version": 99}"#).unwrap();
    assert!(read(&dir, "cam").unwrap_err().to_string().contains("newer"));
    assert!(read(&dir, "../up").is_err(), "a camera name is checked");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_writes_lose_nothing() {
    let dir = temp();
    let handles: Vec<_> = (0..16)
        .map(|i| {
            let dir = dir.clone();
            std::thread::spawn(move || {
                let x = 100.0 * i as f32;
                let at = Place {
                    bbox: [x, 0.0, x + 50.0, 50.0],
                    ..place("car", AT)
                };
                add_parked(&dir, &at, "2026-10-01").unwrap();
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(read(&dir, "cam").unwrap().live_count(), 16);
    let leftovers = std::fs::read_dir(dir.join("spots")).unwrap().count();
    assert_eq!(leftovers, 1, "no temporary file stays");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn neither_the_label_walks_nor_retention_go_into_the_store() {
    let dir = temp();
    add_parked(&dir, &place("car", AT), "2026-10-01").unwrap();
    // Shaped like the layout on purpose: only a scene folder is walked.
    let fake = dir.join("spots/cam/2026-10-01");
    std::fs::create_dir_all(&fake).unwrap();
    std::fs::write(fake.join("20261001T000000000Z_a.jpg"), b"x").unwrap();
    std::fs::write(fake.join("20261001T000000000Z_a.labels.json"), b"{}").unwrap();
    assert!(layout::day_dirs(&dir).is_empty());
    assert!(super::super::label_files(&dir).is_empty());
    let r = crate::retention::prune_dataset(&dir, 1, 1).unwrap();
    assert_eq!((r.deleted, r.remaining), (0, 0));
    assert!(dir.join("spots/cam.json").is_file());
    assert!(fake.join("20261001T000000000Z_a.jpg").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every reader of a dismissal, for both reasons.
#[test]
fn readers_treat_both_dismissals_alike() {
    use super::super::bulk::{DISMISSED_REASON, SPOT_DISMISSED_REASON};
    use super::super::queue::AutoFilter;
    use super::super::{LabelFile, RejectReason, Status, Triage, auto_accept_eligible, normalize};
    let classes = ["car".to_string()];
    let dismissed = |reason: &str| LabelBox {
        state: BoxState::Rejected,
        reason: Some(reason.into()),
        ..auto_box("car")
    };
    let answers = |reason: &str| {
        let b = dismissed(reason);
        let mut sure = auto_box("car");
        sure.bbox = [100.0, 100.0, 200.0, 200.0];
        sure.auto.triage = Some(Triage::Accept);
        let f = LabelFile {
            repeat_spot: true,
            boxes: vec![b.clone(), sure],
            ..LabelFile::default()
        };
        let mut no_pending = f.clone();
        no_pending.boxes.pop();
        let saved = |mut b: LabelBox, status| {
            b.source = super::super::Source::Auto;
            let f = LabelFile {
                status,
                boxes: vec![b],
                ..LabelFile::default()
            };
            let n = normalize(f, &classes, 640, 480, "t").unwrap();
            (n.boxes[0].state, n.boxes[0].reason.clone())
        };
        let mut with_reason = b.clone();
        with_reason.reject_reason = Some(RejectReason::Reflection);
        let mut accepted = b.clone();
        accepted.state = BoxState::Accepted;
        (
            b.is_dismissed(),
            f.hard_negatives().count(),
            auto_accept_eligible(&f),
            repeats::repeats_only(&no_pending),
            AutoFilter::Dismissed.matches(Some(&f)),
            saved(b.clone(), Status::Reviewed).1.is_some(),
            saved(with_reason, Status::Reviewed),
            saved(accepted, Status::Reviewed),
        )
    };
    let a = answers(DISMISSED_REASON);
    assert_eq!(a, answers(SPOT_DISMISSED_REASON));
    assert_eq!(
        a,
        (
            true,
            0,
            false,
            false,
            true,
            true,
            (BoxState::Rejected, None),
            (BoxState::Accepted, None),
        )
    );
}

#[test]
fn a_save_ends_a_parked_mark_only_on_a_box_taken_back() {
    use super::super::{LabelFile, ParkedMark, normalize};
    let save = |state| {
        let mut b = auto_box("car");
        b.state = state;
        b.reason = Some(PARKED_REASON.into());
        b.auto.parked = Some(ParkedMark {
            since: "2026-10-01".into(),
            bbox: AT,
        });
        let f = LabelFile {
            boxes: vec![b],
            ..LabelFile::default()
        };
        normalize(f, &["car".to_string()], 640, 480, "t")
            .unwrap()
            .boxes
            .remove(0)
    };
    let kept = save(BoxState::Accepted);
    assert_eq!(kept.reason.as_deref(), Some(PARKED_REASON));
    assert!(kept.auto.parked.is_some());
    let back = save(BoxState::Rejected);
    assert_eq!((back.reason, back.auto.parked), (None, None));
}

#[test]
fn a_snapshot_reads_each_camera_once_and_skips_an_unreadable_store() {
    let frames = [
        "day/cam/2026-10-20/a.jpg",
        "night/cam/2026-10-21/b.jpg",
        "day/cam/2026-10-22/c.jpg",
        "day/drive/2026-10-20/d.jpg",
        "day/broken/2026-10-20/e.jpg",
        "not a frame",
    ];
    let (mut scans, mut reads) = (Vec::new(), 0);
    let s = Snapshot::take_with(
        frames.iter().copied(),
        |c| {
            scans.push(c.to_string());
            History::default()
        },
        |c| {
            reads += 1;
            if c == "broken" {
                bail!("damaged");
            }
            Ok(CameraSpots::default())
        },
    );
    assert_eq!(scans, ["cam", "drive"], "one scan per camera per run");
    assert_eq!(reads, 3);
    assert!(s.of(frames[1]).is_some());
    assert!(s.of(frames[4]).is_none(), "no store, no spots");
    assert_eq!(s.warnings.len(), 1);
    assert!(s.warnings[0].contains("broken"));
}

#[test]
fn the_page_lists_rejected_spots_without_mixed_or_parked_ones() {
    let today = NaiveDate::from_ymd_opt(2026, 10, 20).unwrap();
    let m = memory(
        rejected(&["2026-10-10", "2026-10-11"]),
        CameraSpots::default(),
    );
    let list = m.rejected_spots(today);
    assert_eq!(list.len(), 1);
    assert_eq!(
        (list[0].rejections, list[0].last.as_str()),
        (2, "2026-10-11")
    );
    // Out of the window by today's date.
    let later = NaiveDate::from_ymd_opt(2026, 12, 20).unwrap();
    assert!(m.rejected_spots(later).is_empty());
    let mut d = rejected(&["2026-10-10", "2026-10-11"]);
    d.push(decision("2026-10-12", 7, "car", BoxState::Accepted));
    assert!(
        memory(d, CameraSpots::default())
            .rejected_spots(today)
            .is_empty()
    );
    let mut store = CameraSpots::default();
    store.parked.insert(
        size_key(640, 480),
        vec![Parked {
            label: "truck".into(),
            bbox: AT,
            from: "2026-10-01".into(),
            retired: None,
        }],
    );
    let d = rejected(&["2026-10-10", "2026-10-11"]);
    assert!(memory(d, store).rejected_spots(today).is_empty());
}
