//! Tests of "Where the data is thin" ([`super`]): the counts per row, the recall from a report, the
//! kept walk and the links into Review.

use super::*;
use crate::collect::labels::bulk::test_support::put_frame_at;
use crate::collect::labels::{BoxState, Frame, LabelBox, Source};
use crate::server::test_util::{call, test_state_with};
use crate::training::refine::judge::BoxFact;
use crate::training::refine::report::{Mode, ModelInfo};
use axum::body::Body;
use axum::http::{Request, StatusCode};
use std::path::PathBuf;

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bo_cover_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn state_in(dir: &Path) -> Arc<AppState> {
    let dir = dir.to_path_buf();
    test_state_with(move |c| {
        c.download_dir = Some(dir.clone());
        c.collect.dir = Some(dir.join("dataset"));
        c.training.dir = Some(dir.join("training"));
        c.collect.classes = vec![
            "person".into(),
            "car".into(),
            "truck".into(),
            "dog".into(),
            "bicycle".into(),
        ];
    })
}

async fn json(state: &Arc<AppState>, req: Request<Body>) -> (StatusCode, serde_json::Value) {
    let (s, _, b) = call(state, req).await;
    (
        s,
        serde_json::from_slice(&b).unwrap_or(serde_json::Value::Null),
    )
}

fn get(uri: &str) -> Request<Body> {
    Request::get(uri).body(Body::empty()).unwrap()
}

fn lbox(label: &str, state: BoxState) -> LabelBox {
    LabelBox {
        label: label.into(),
        bbox: [8.0, 8.0, 28.0, 40.0],
        source: Source::Auto,
        score: Some(0.8),
        state,
        origin: None,
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: Default::default(),
    }
}

/// A frame of `camera` in `scene` with `boxes`, in `status`.
fn frame(
    dir: &Path,
    scene: &str,
    camera: &str,
    stem: &str,
    status: Status,
    empty: bool,
    boxes: Vec<LabelBox>,
) {
    // The test support writes scene `ir`; the frame is moved into the scene's folder.
    put_frame_at(dir, camera, stem, (64, 48), None, boxes);
    if scene != "ir" {
        let from = dir.join("ir").join(camera).join("2026-10-21");
        let to = dir.join(scene).join(camera).join("2026-10-21");
        std::fs::create_dir_all(&to).unwrap();
        for ext in ["jpg", "json", "labels.json"] {
            std::fs::rename(
                from.join(format!("{stem}.{ext}")),
                to.join(format!("{stem}.{ext}")),
            )
            .unwrap();
        }
    }
    // The day's index, as the collector writes it: "all collected" lists frames from it.
    let line = crate::collect::record::IndexLine {
        id: stem.into(),
        timestamp: "2026-10-21T01:02:03.004Z".into(),
        scene: scene.into(),
        camera: camera.into(),
        model: "m".into(),
        buckets: vec![],
        labels: vec![],
        bytes: 1,
    };
    let day = dir.join(scene).join(camera).join("2026-10-21");
    let mut text = std::fs::read_to_string(day.join("index.jsonl")).unwrap_or_default();
    text.push_str(&serde_json::to_string(&line).unwrap());
    text.push('\n');
    std::fs::write(day.join("index.jsonl"), text).unwrap();
    let rel = format!("{scene}/{camera}/2026-10-21/{stem}.jpg");
    let path = Frame::resolve(dir, &rel).unwrap().labels;
    let mut f = crate::collect::labels::read(&path).unwrap().unwrap();
    f.status = status;
    f.empty_confirmed = empty;
    if status == Status::Reviewed {
        f.reviewed_at = Some("2026-10-22T00:00:00Z".into());
    }
    crate::collect::labels::write(&path, &f).unwrap();
}

/// A frame nobody opened: no label file, its sidecar's `predictions` labelled `labels`; with
/// `broken`, a sidecar that does not read.
fn unopened(dir: &Path, scene: &str, camera: &str, stem: &str, labels: &[&str], broken: bool) {
    frame(dir, scene, camera, stem, Status::Unreviewed, false, vec![]);
    let rel = format!("{scene}/{camera}/2026-10-21/{stem}.jpg");
    let f = Frame::resolve(dir, &rel).unwrap();
    std::fs::remove_file(&f.labels).unwrap();
    let sidecar = f.labels.with_file_name(format!("{stem}.json"));
    if broken {
        std::fs::write(&sidecar, b"{ not json").unwrap();
        return;
    }
    let mut r: crate::collect::record::Record =
        serde_json::from_slice(&std::fs::read(&sidecar).unwrap()).unwrap();
    r.predictions = labels
        .iter()
        .map(|l| crate::collect::record::Det {
            label: (*l).into(),
            score: 0.8,
            bbox: [8.0, 8.0, 28.0, 40.0],
        })
        .collect();
    std::fs::write(&sidecar, serde_json::to_vec(&r).unwrap()).unwrap();
}

/// Two cameras and scenes:
/// - `yard` / `night`: 2 reviewed frames (3 accepted persons, 1 accepted car, 1 rejected
///   person, a dog, a bicycle), 1 confirmed empty, 2 unreviewed with a pending person (one
///   with its person rejected on the other box too), 1 unreviewed with a pending car only.
/// - `yard` / `day`: 1 reviewed frame with a truck.
/// - `gate` / `ir`: 1 unreviewed frame with a pending person, nothing reviewed.
/// - a hidden class (`dog` hidden in the config of the tests that say so).
fn folder(dir: &Path) -> PathBuf {
    let review = dir.join("dataset");
    let acc = |l: &str| lbox(l, BoxState::Accepted);
    let pend = |l: &str| lbox(l, BoxState::Pending);
    frame(
        &review,
        "night",
        "yard",
        "n1",
        Status::Reviewed,
        false,
        vec![
            acc("person"),
            acc("person"),
            acc("car"),
            lbox("person", BoxState::Rejected),
            acc("dog"),
        ],
    );
    frame(
        &review,
        "night",
        "yard",
        "n2",
        Status::Reviewed,
        false,
        vec![acc("person"), acc("bicycle")],
    );
    frame(
        &review,
        "night",
        "yard",
        "n3",
        Status::Reviewed,
        true,
        vec![],
    );
    // Reviewed with its only box rejected: an empty frame for training, though not ticked.
    frame(
        &review,
        "night",
        "yard",
        "n5",
        Status::Reviewed,
        false,
        vec![lbox("person", BoxState::Rejected)],
    );
    // Reviewed with only an unsure object: no negative, so not empty.
    let mut unsure = acc("dog");
    unsure.difficult = true;
    frame(
        &review,
        "night",
        "yard",
        "n6",
        Status::Reviewed,
        false,
        vec![unsure],
    );
    frame(
        &review,
        "night",
        "yard",
        "u1",
        Status::Unreviewed,
        false,
        vec![pend("person"), pend("car")],
    );
    frame(
        &review,
        "night",
        "yard",
        "u2",
        Status::Unreviewed,
        false,
        vec![pend("person")],
    );
    frame(
        &review,
        "night",
        "yard",
        "u3",
        Status::Unreviewed,
        false,
        vec![pend("car")],
    );
    // An unreviewed frame whose only person was rejected: not a person frame.
    frame(
        &review,
        "night",
        "yard",
        "u4",
        Status::Unreviewed,
        false,
        vec![lbox("person", BoxState::Rejected)],
    );
    frame(
        &review,
        "day",
        "yard",
        "d1",
        Status::Reviewed,
        false,
        vec![acc("truck")],
    );
    frame(
        &review,
        "ir",
        "gate",
        "g1",
        Status::Unreviewed,
        false,
        vec![pend("person")],
    );
    review
}

fn classes() -> Vec<String> {
    ["person", "car", "truck", "dog", "bicycle"]
        .map(String::from)
        .to_vec()
}

fn row<'a>(v: &'a serde_json::Value, camera: &str, scene: &str) -> &'a serde_json::Value {
    v["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["camera"] == camera && r["scene"] == scene)
        .unwrap_or_else(|| panic!("no row {camera}/{scene}: {v}"))
}

/// `(camera, scene, class, boxes, found)`: one recall row of a report.
type Group = (&'static str, &'static str, &'static str, u64, u64);

/// A report with the recall rows `groups` (built by the report's own tally), written where a
/// check of `mode` writes it: `review/refine/report.json`, a quick check's
/// `review/refine/report-quick.json`.
fn put_report(review: &Path, mode: Mode, groups: &[Group]) {
    let mut r = RefineReport::new(
        "run1",
        4,
        crate::training::refine::recipe_info(
            &crate::training::recipe::TrainRecipe::new(
                crate::resources::catalog::TrainFamily::Rfdetr,
                "nano",
            )
            .unwrap(),
            "the default",
        ),
    );
    let mut tally = report::RecallTally::default();
    for (camera, scene, class, boxes, found) in groups {
        let facts: Vec<BoxFact> = (0..*boxes)
            .map(|i| BoxFact {
                class: (*class).into(),
                short_px: 30.0,
                found: i < *found,
                at_spot: false,
                under_floor: false,
            })
            .collect();
        tally.add(camera, scene, &facts);
    }
    r.finish(&tally);
    if mode == Mode::Model {
        r.mode = Mode::Model;
        r.model = Some(ModelInfo {
            name: "custom-1".into(),
            run: "run-1".into(),
            recipe: "rfdetr-nano".into(),
            imgsz: 384,
            ..ModelInfo::default()
        });
    }
    r.write(review).unwrap();
}

#[tokio::test]
async fn the_route_needs_a_sign_in() {
    let dir = scratch();
    let state = state_in(&dir);
    let (s, _) = json(
        &state,
        crate::server::test_util::anonymous(get("/v1/refine/coverage")),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    let (s, v) = json(&state, get("/v1/refine/coverage")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["success"], true);
}

#[test]
fn rows_count_reviewed_boxes_empty_frames_and_unreviewed_person_frames() {
    let dir = scratch();
    let review = folder(&dir);
    let rows = compute(&review, &classes(), &[]);
    let v = answer(&rows, None);
    // Sorted by camera, then day / night / ir.
    let keys: Vec<(String, String)> = v["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                r["camera"].as_str().unwrap().to_string(),
                r["scene"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert_eq!(
        keys,
        [("gate", "ir"), ("yard", "day"), ("yard", "night")]
            .map(|(a, b)| (a.to_string(), b.to_string()))
    );
    let night = row(&v, "yard", "night");
    assert_eq!(night["reviewed"], 5);
    // The rejected person, the dog (a class but no person or vehicle) and pending boxes of
    // unreviewed frames are not counted.
    assert_eq!(night["persons"], 3);
    // One car and one bicycle.
    assert_eq!(night["vehicles"], 2);
    // n3 (ticked) and n5 (only a rejected box); n6 holds an unsure object.
    assert_eq!(night["empty"], 2);
    assert_eq!(night["empty_confirmed"], 1);
    // u1 and u2; u3 has a car only, u4 only a rejected person.
    assert_eq!(night["unreviewed_person_frames"], 2);
    assert!(night["person"].is_null() && night["vehicle"].is_null());
    let day = row(&v, "yard", "day");
    assert_eq!(
        (
            day["reviewed"].as_u64(),
            day["persons"].as_u64(),
            day["vehicles"].as_u64()
        ),
        (Some(1), Some(0), Some(1))
    );
    let gate = row(&v, "gate", "ir");
    assert_eq!(gate["reviewed"], 0);
    assert_eq!(gate["unreviewed_person_frames"], 1);
    assert_eq!(v["totals"]["rows"], 3);
    assert_eq!(v["totals"]["reviewed"], 6);
    assert_eq!(v["totals"]["persons"], 3);
    assert_eq!(v["totals"]["vehicles"], 3);
    assert_eq!(v["totals"]["empty"], 2);
    assert_eq!(v["totals"]["empty_confirmed"], 1);
    assert_eq!(v["totals"]["unreviewed_person_frames"], 3);
}

#[test]
fn a_hidden_or_unlisted_class_counts_nowhere() {
    let dir = scratch();
    let review = folder(&dir);
    // Person hidden: no person boxes, no person frames; the vehicles stay.
    let rows = compute(&review, &classes(), &["person".to_string()]);
    let v = answer(&rows, None);
    let night = row(&v, "yard", "night");
    assert_eq!(night["persons"], 0);
    assert_eq!(night["unreviewed_person_frames"], 0);
    assert_eq!(night["vehicles"], 2);
    // Bicycle off the class list.
    let short: Vec<String> = ["person", "car"].map(String::from).to_vec();
    let v = answer(&compute(&review, &short, &[]), None);
    assert_eq!(row(&v, "yard", "night")["vehicles"], 1);
    assert_eq!(row(&v, "yard", "day")["vehicles"], 0, "truck is not listed");
}

#[test]
fn the_recall_is_joined_from_the_report_with_vehicles_summed() {
    let dir = scratch();
    let review = folder(&dir);
    put_report(
        &review,
        Mode::Folds,
        &[
            ("yard", "night", "person", 40, 30),
            ("yard", "night", "car", 20, 18),
            ("yard", "night", "bicycle", 10, 4),
            ("yard", "night", "dog", 5, 5),
            ("yard", "day", "truck", 12, 12),
        ],
    );
    let report = recall_report(&review);
    assert_eq!(report.as_ref().map(|r| r.mode), Some(Mode::Folds));
    let v = answer(&compute(&review, &classes(), &[]), report.as_ref());
    let night = row(&v, "yard", "night");
    assert_eq!(night["person"]["boxes"], 40);
    assert_eq!(night["person"]["found"], 30);
    assert!((night["person"]["recall"].as_f64().unwrap() - 0.75).abs() < 1e-9);
    let (lo, hi) = report::wilson(30, 40);
    assert!((night["person"]["low"].as_f64().unwrap() - lo).abs() < 1e-5);
    assert!((night["person"]["high"].as_f64().unwrap() - hi).abs() < 1e-5);
    // Car and bicycle summed (the dog is no vehicle); the interval is of the sums.
    assert_eq!(night["vehicle"]["boxes"], 30);
    assert_eq!(night["vehicle"]["found"], 22);
    let (lo, hi) = report::wilson(22, 30);
    assert!((night["vehicle"]["low"].as_f64().unwrap() - lo).abs() < 1e-5);
    assert!((night["vehicle"]["high"].as_f64().unwrap() - hi).abs() < 1e-5);
    // No row for persons by day, none for the gate: null, never zero.
    assert!(row(&v, "yard", "day")["person"].is_null());
    assert_eq!(row(&v, "yard", "day")["vehicle"]["boxes"], 12);
    assert!(row(&v, "gate", "ir")["person"].is_null());
    assert!(row(&v, "gate", "ir")["vehicle"].is_null());
}

#[tokio::test]
async fn a_quick_checks_recall_is_joined_the_same_way() {
    let dir = scratch();
    let review = folder(&dir);
    put_report(&review, Mode::Model, &[("yard", "night", "person", 8, 6)]);
    let state = state_in(&dir);
    let (s, v) = json(&state, get("/v1/refine/coverage")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(row(&v, "yard", "night")["person"]["boxes"], 8);
    assert_eq!(row(&v, "yard", "night")["person"]["found"], 6);
    // The route answers the counts too, through the process cache's own path.
    assert_eq!(row(&v, "yard", "night")["persons"], 3);
    assert!(report::quick_report_path(&review).is_file());
    assert!(!report::report_path(&review).exists());
    // A full check's report beside it: the recall columns are the full check's.
    put_report(&review, Mode::Folds, &[("yard", "night", "person", 40, 30)]);
    let (_, v) = json(&state, get("/v1/refine/coverage")).await;
    assert_eq!(row(&v, "yard", "night")["person"]["boxes"], 40);
    assert_eq!(recall_report(&review).unwrap().mode, Mode::Folds);
}

#[tokio::test]
async fn an_unplugged_folder_is_reported_and_never_an_empty_dataset() {
    let dir = scratch();
    let state = test_state_with({
        let dir = dir.clone();
        move |c| {
            c.download_dir = Some(dir.clone());
            c.collect.dir = Some(dir.join("dataset"));
            c.collect.review_dir = Some(dir.join("not-there"));
            c.training.dir = Some(dir.join("training"));
        }
    });
    let (s, v) = json(&state, get("/v1/refine/coverage")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["folder_missing"], true);
    assert!(v["message"].as_str().is_some_and(|m| !m.is_empty()));
    assert_eq!(v["rows"].as_array().unwrap().len(), 0);
}

#[test]
fn the_walk_is_kept_until_the_queue_changes_or_a_write_drops_it() {
    let dir = scratch();
    let review = folder(&dir);
    let none: Vec<String> = Vec::new();
    // A cache of its own: other tests clear the process's at any time.
    let cache = WalkCache::new(KEEP, KEEP_FOR, KEEP_FOR);
    let first = computed(&cache, &review, &classes(), &none, "");
    assert_eq!(first.rows.len(), 3);
    let again = computed(&cache, &review, &classes(), &none, "");
    assert!(Arc::ptr_eq(&first, &again), "kept");
    CACHE.forget();
    let kept = computed(&cache, &review, &classes(), &none, "");
    assert!(Arc::ptr_eq(&first, &kept), "another cache's forget");
    let other_classes = computed(&cache, &review, &classes()[..2], &none, "");
    assert!(!Arc::ptr_eq(&first, &other_classes), "another class list");
    let other = computed(&cache, &review, &classes(), &none, "t1:running");
    assert!(!Arc::ptr_eq(&first, &other), "a check changed state");
    cache.forget();
    let third = computed(&cache, &review, &classes(), &none, "t1:running");
    assert!(!Arc::ptr_eq(&other, &third), "dropped");
    // Bounded: more folders than KEEP leave at most KEEP.
    for i in 0..(KEEP + 3) {
        computed(&cache, &review.join(format!("x{i}")), &classes(), &none, "");
    }
    assert!(cache.kept.lock_recover().len() <= KEEP);
}

/// Vehicle frames are frames, never boxes: 2 of 10 reviewed frames with 5 cars each are 10
/// vehicle boxes on 2 frames (the page's "a vehicle in about every frame" reads the frames).
#[test]
fn vehicle_frames_count_frames_with_a_vehicle_not_boxes() {
    let dir = scratch();
    let review = dir.join("dataset");
    let acc = |l: &str| lbox(l, BoxState::Accepted);
    for i in 0..10 {
        let boxes = if i < 2 {
            (0..5).map(|_| acc("car")).collect()
        } else {
            vec![acc("person")]
        };
        frame(
            &review,
            "day",
            "drive",
            &format!("f{i}"),
            Status::Reviewed,
            false,
            boxes,
        );
    }
    let v = answer(&compute(&review, &classes(), &[]), None);
    let r = row(&v, "drive", "day");
    assert_eq!(
        (
            r["reviewed"].as_u64(),
            r["vehicles"].as_u64(),
            r["vehicle_frames"].as_u64(),
            r["empty"].as_u64()
        ),
        (Some(10), Some(10), Some(2), Some(0)),
        "{r}"
    );
    assert_eq!(v["totals"]["vehicle_frames"], 2);
    // The shared folder: n1 (a car) and n2 (a bicycle) by night, d1 (a truck) by day.
    let review = folder(&scratch());
    let v = answer(&compute(&review, &classes(), &[]), None);
    assert_eq!(row(&v, "yard", "night")["vehicle_frames"], 2);
    assert_eq!(row(&v, "yard", "day")["vehicle_frames"], 1);
    assert_eq!(v["totals"]["vehicle_frames"], 3);
}

/// The link the page builds opens exactly the frames the count names: the Review queue under
/// the same query (`RefineFloor.coverageUrl`) lists as many frames as `unreviewed_person_frames`,
/// frames nobody opened yet (no label file: the sidecar's predictions) among them.
#[test]
fn the_review_link_opens_exactly_the_counted_frames() {
    let dir = scratch();
    let review = folder(&dir);
    // Collected frames nobody opened: a person detected, a car only, a sidecar that does not
    // read (the queue cannot list it), and one at the gate.
    unopened(&review, "night", "yard", "o1", &["person", "car"], false);
    unopened(&review, "night", "yard", "o2", &["car"], false);
    unopened(&review, "night", "yard", "o3", &["person"], true);
    unopened(&review, "ir", "gate", "o4", &["person"], false);
    let v = answer(&compute(&review, &classes(), &[]), None);
    // u1, u2 and o1 by night; g1 and o4 at the gate.
    assert_eq!(row(&v, "yard", "night")["unreviewed_person_frames"], 3);
    assert_eq!(row(&v, "gate", "ir")["unreviewed_person_frames"], 2);
    assert_eq!(v["totals"]["unreviewed_person_frames"], 5);
    for r in v["rows"].as_array().unwrap() {
        let q: std::collections::BTreeMap<String, String> = [
            ("status", "unreviewed"),
            ("source", "all"),
            ("scene", r["scene"].as_str().unwrap()),
            ("camera", r["camera"].as_str().unwrap()),
            ("label", "person"),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        let filters = Filters::from_query(&q).unwrap();
        let queue = queue::build(&review, &filters);
        assert_eq!(
            queue.items.len() as u64,
            r["unreviewed_person_frames"].as_u64().unwrap(),
            "{r}"
        );
    }
}

/// N134: label files, details files and folders that do not read are counted, each once although both
/// walks meet them, and the rows still hold what was read.
#[tokio::test]
async fn what_could_not_be_read_is_counted_once() {
    let dir = crate::test_dirs::TempDir::new("cover-unread");
    let review = folder(&dir);
    assert_eq!(compute(&review, &classes(), &[]).unreadable, 0);
    // A reviewed frame's label file and a camera folder: both walks meet them.
    let n1 = review.join("night/yard/2026-10-21/n1.labels.json");
    assert!(n1.is_file());
    std::fs::write(&n1, b"{ not json").unwrap();
    let _broken = layout::break_off(&review.join("day").join("yard"), 0);
    assert_eq!(compute(&review, &classes(), &[]).unreadable, 2);
    // The sidecar of a frame nobody opened: only the queue reads it.
    unopened(&review, "night", "yard", "o3", &["person"], true);
    let state = state_in(&dir);
    let (s, v) = json(&state, get("/v1/refine/coverage")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["unreadable"], 3, "{v}");
    assert_eq!(row(&v, "yard", "night")["reviewed"], 4, "n1 is not in it");
    assert_eq!(v["totals"]["rows"], 2, "{v}");
    // Without the person count the queue is not asked.
    let hidden = compute(&review, &classes(), &["person".to_string()]);
    assert_eq!(hidden.unreadable, 2);
}
