//! Tests of reading the check's reports ([`super`]): damaged and newer ones, the full and the quick
//! check's beside each other, and the frames the last check covered.

use super::*;
use crate::server::refine::tests::{get, json, scratch, state_in};
use crate::training::refine as check;
use crate::training::refine::report::{Mode, REPORT_VERSION};
use axum::http::StatusCode;
use std::time::Duration;

fn report_json() -> serde_json::Value {
    let mut r = RefineReport::new(
        "run1",
        4,
        check::recipe_info(
            &crate::training::recipe::TrainRecipe::new(
                crate::resources::catalog::TrainFamily::Rfdetr,
                "nano",
            )
            .unwrap(),
            "the default",
        ),
    );
    r.folds_done = 4;
    r.loose = 7;
    r.warnings = vec!["fold 2 of 4 trains on fewer than 50 boxes of dog (3)".into()];
    let mut tally = report::RecallTally::default();
    tally.add(
        "patio",
        "day",
        &[crate::training::refine::judge::BoxFact {
            class: "person".into(),
            short_px: 30.0,
            found: true,
            at_spot: false,
            under_floor: false,
        }],
    );
    r.finish(&tally);
    serde_json::to_value(&r).unwrap()
}

fn write_report(dir: &Path, text: &str) {
    let p = report::report_path(dir);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, text).unwrap();
}

#[tokio::test]
async fn a_report_is_parsed_and_a_damaged_one_is_null_with_a_problem() {
    let dir = scratch();
    let state = state_in(&dir);
    let review = dir.join("dataset");
    std::fs::create_dir_all(&review).unwrap();
    write_report(&review, &report_json().to_string());
    let (_, v) = json(&state, get("/v1/refine")).await;
    let r = &v["report"];
    assert_eq!(
        (r["folds"].as_u64(), r["folds_done"].as_u64()),
        (Some(4), Some(4)),
        "{v}"
    );
    assert_eq!(r["loose"], 7);
    assert_eq!(r["recall_by_group"][0]["camera"], "patio");
    assert_eq!(r["recall_by_group"][0]["boxes"], 1);
    assert_eq!(r["recall_by_size"].as_array().unwrap().len(), 5);
    assert_eq!(r["warnings"].as_array().unwrap().len(), 1);
    assert!(v.get("report_problem").is_none());

    write_report(&review, "{ this is not json");
    let (s, v) = json(&state, get("/v1/refine")).await;
    assert_eq!(s, StatusCode::OK);
    assert!(v["report"].is_null());
    assert!(
        v["report_problem"].as_str().unwrap().contains("damaged"),
        "{v}"
    );

    // A later build's format is named, not guessed at.
    let mut newer = report_json();
    newer["version"] = (REPORT_VERSION + 1).into();
    write_report(&review, &newer.to_string());
    let (_, v) = json(&state, get("/v1/refine")).await;
    assert!(v["report"].is_null());
    assert!(
        v["report_problem"].as_str().unwrap().contains("newer"),
        "{v}"
    );
}

/// A report of `mode` written by `RefineReport::write` (as the job writes it), created at
/// `created`, with `boxes` person boxes of the patio by day in its recall.
fn written(review: &Path, mode: Mode, created: &str, boxes: u64) {
    let mut r: RefineReport = serde_json::from_value(report_json()).unwrap();
    let mut tally = report::RecallTally::default();
    let facts: Vec<_> = (0..boxes)
        .map(|_| crate::training::refine::judge::BoxFact {
            class: "person".into(),
            short_px: 30.0,
            found: true,
            at_spot: false,
            under_floor: false,
        })
        .collect();
    tally.add("patio", "day", &facts);
    r.finish(&tally);
    r.created = created.into();
    r.mode = mode;
    r.write(review).unwrap();
}

/// Each mode keeps its own last report: a quick check never replaces the full check's (whose
/// recall the cards keep showing), nor the reverse.
#[tokio::test]
async fn the_full_and_the_quick_check_keep_their_own_last_report() {
    let dir = scratch();
    let state = state_in(&dir);
    let review = dir.join("dataset");
    std::fs::create_dir_all(&review).unwrap();
    // Quick only.
    written(&review, Mode::Model, "2026-11-10T10:00:00Z", 3);
    let (_, v) = json(&state, get("/v1/refine")).await;
    assert!(v["report"].is_null(), "{v}");
    assert_eq!(v["quick_report"]["mode"], "model");
    assert!(!report::report_path(&review).exists());
    assert_eq!(recall_report(&review).unwrap().recall.boxes, 3);
    // Full after quick: both kept; the recall tables are the full check's.
    written(&review, Mode::Folds, "2026-11-11T10:00:00Z", 40);
    let (_, v) = json(&state, get("/v1/refine")).await;
    assert_eq!(v["report"]["mode"], "folds");
    assert_eq!(v["report"]["recall"]["boxes"], 40);
    assert_eq!(v["quick_report"]["recall"]["boxes"], 3);
    // Quick after full: still both, and the recall stays the full check's.
    written(&review, Mode::Model, "2026-11-12T10:00:00Z", 5);
    let (_, v) = json(&state, get("/v1/refine")).await;
    assert_eq!(v["report"]["recall"]["boxes"], 40, "{v}");
    assert_eq!(v["quick_report"]["recall"]["boxes"], 5);
    let r = recall_report(&review).unwrap();
    assert_eq!((r.mode, r.recall.boxes), (Mode::Folds, 40));
    // Each has its own problem string.
    std::fs::write(report::quick_report_path(&review), "{ broken").unwrap();
    let (_, v) = json(&state, get("/v1/refine")).await;
    assert!(v["quick_report"].is_null());
    assert!(
        v["quick_report_problem"]
            .as_str()
            .unwrap()
            .contains("report-quick.json"),
        "{v}"
    );
    assert!(v.get("report_problem").is_none());
    assert_eq!(v["report"]["recall"]["boxes"], 40);
    // A report.json of a quick check (the first builds wrote it there) reads as what it says.
    std::fs::remove_file(report::quick_report_path(&review)).unwrap();
    written(&review, Mode::Folds, "2026-11-12T11:00:00Z", 1);
    let mut old: serde_json::Value =
        serde_json::from_slice(&std::fs::read(report::report_path(&review)).unwrap()).unwrap();
    old["mode"] = "model".into();
    std::fs::write(report::report_path(&review), old.to_string()).unwrap();
    let (_, v) = json(&state, get("/v1/refine")).await;
    assert_eq!(v["report"]["mode"], "model");
}

/// The format is read alone first: a later build's report that does not parse as this
/// build's is newer, not damaged; this format's report that does not parse is damaged.
#[test]
fn a_newer_report_that_does_not_parse_here_is_newer_and_this_formats_is_damaged() {
    let dir = scratch();
    let mut newer = report_json();
    newer["version"] = (REPORT_VERSION + 1).into();
    newer["folds"] = "a field of another shape".into();
    newer.as_object_mut().unwrap().remove("recall_by_size");
    write_report(&dir, &newer.to_string());
    let (r, why) = read_report(&dir);
    let why = why.unwrap();
    assert!(r.is_none());
    assert!(
        why.contains("newer version") && why.contains("update to see it"),
        "{why}"
    );
    assert!(!why.contains("damaged"), "{why}");

    let mut broken = report_json();
    broken["folds"] = "a field of another shape".into();
    write_report(&dir, &broken.to_string());
    let (r, why) = read_report(&dir);
    assert!(r.is_none());
    assert!(why.unwrap().contains("damaged"));
    // No format at all, or not JSON: damaged.
    for text in [r#"{"folds": 4}"#, r#"{"version": "two"}"#, "[1, 2"] {
        write_report(&dir, text);
        let (r, why) = read_report(&dir);
        assert!(r.is_none(), "{text}");
        assert!(why.unwrap().contains("damaged"), "{text}");
    }
    // This format's report reads.
    write_report(&dir, &report_json().to_string());
    assert!(matches!(read_report(&dir), (Some(_), None)));
}

/// The covered count is the newer report's judged frames (not its selection), whichever mode
/// wrote it.
#[test]
fn the_last_check_covers_the_newer_reports_judged_frames() {
    let dir = scratch();
    let review = dir.join("dataset");
    std::fs::create_dir_all(&review).unwrap();
    assert_eq!(check_covered(&review), None);
    let put = |mode: Mode, created: &str, frames: usize| {
        let mut r: RefineReport = serde_json::from_value(report_json()).unwrap();
        r.created = created.into();
        r.mode = mode;
        r.frames_selected = frames + 1000;
        r.frames_checked = frames;
        r.write(&review).unwrap();
    };
    put(Mode::Folds, "2026-11-11T10:00:00Z", 120);
    assert_eq!(check_covered(&review), Some(120));
    put(Mode::Model, "2026-11-10T10:00:00Z", 30);
    assert_eq!(check_covered(&review), Some(120), "the full check is newer");
    put(Mode::Model, "2026-11-12T10:00:00Z", 150);
    assert_eq!(
        check_covered(&review),
        Some(150),
        "the quick check is newer"
    );
}

/// The strip asks on every poll: the reports are read again only when one changed (length or
/// time), a missing one appeared, or one went.
#[test]
fn the_covered_count_reads_the_reports_only_when_one_changed() {
    let dir = scratch();
    let review = dir.join("dataset");
    std::fs::create_dir_all(&review).unwrap();
    let cache: CoveredCache = Mutex::new(BTreeMap::new());
    let reads = std::cell::Cell::new(0usize);
    let read = |p: &Path| {
        reads.set(reads.get() + 1);
        report::read(p).0
    };
    let covered = || check_covered_in(&cache, &review, &read);
    assert_eq!(covered(), None);
    assert_eq!(reads.get(), 2);
    assert_eq!(covered(), None);
    assert_eq!(reads.get(), 2, "nothing changed");
    let put = |frames: usize| {
        let mut r: RefineReport = serde_json::from_value(report_json()).unwrap();
        r.mode = Mode::Folds;
        r.frames_checked = frames;
        r.write(&review).unwrap();
    };
    put(120);
    assert_eq!(covered(), Some(120));
    assert_eq!(reads.get(), 4);
    assert_eq!(covered(), Some(120));
    assert_eq!(reads.get(), 4, "the report did not change");
    // Same length, another time.
    let path = report::report_path(&review);
    put(130);
    let f = std::fs::File::options().write(true).open(&path).unwrap();
    f.set_modified(SystemTime::now() + Duration::from_secs(5))
        .unwrap();
    drop(f);
    assert_eq!(covered(), Some(130));
    assert_eq!(reads.get(), 6);
    // Damaged: read once, None, kept.
    std::fs::write(&path, b"{not json").unwrap();
    assert_eq!(covered(), None);
    assert_eq!(covered(), None);
    assert_eq!(reads.get(), 8);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(covered(), None);
    assert_eq!(reads.get(), 10, "the file went");
}
