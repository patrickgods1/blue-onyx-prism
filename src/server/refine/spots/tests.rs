//! Tests of the Static objects card ([`super`]): the listing, a dry run against its apply, which
//! frames are left out and the saved cap.

use super::*;
use crate::collect::labels::bulk::test_support::put_frame_at;
use crate::collect::labels::refine::{Answer, Kind, Suggestion};
use crate::collect::labels::{BoxState, LabelBox, Source};
use crate::server::test_util::{call, test_state_with};
use axum::body::Body;
use axum::http::{Request, header};
use std::path::PathBuf;

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bo_spots_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn state_in(dir: &Path) -> Arc<AppState> {
    let dir = dir.to_path_buf();
    test_state_with(move |c| {
        c.download_dir = Some(dir.clone());
        c.collect.dir = Some(dir.join("dataset"));
        c.training.dir = Some(dir.join("training"));
        c.collect.classes = vec!["car".into(), "person".into()];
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

fn post_json(uri: &str, body: &str) -> Request<Body> {
    Request::post(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn car(bbox: [f32; 4]) -> LabelBox {
    LabelBox {
        label: "car".into(),
        bbox,
        source: Source::Auto,
        score: Some(0.8),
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

/// 64 x 48 frames: the parked car, where the checks found it missing on frames without its
/// box (a little off, as a detection is), and a place elsewhere (no spot).
const PARKED: [f32; 4] = [8.0, 24.0, 28.0, 40.0];
const FOUND: [f32; 4] = [9.0, 24.0, 29.0, 40.0];
const MISSING: [f32; 4] = [40.0, 4.0, 60.0, 16.0];

fn add_at(bbox: [f32; 4], score: f32, spot: Option<&str>) -> Suggestion {
    Suggestion {
        kind: Kind::Add,
        target: None,
        target_label: None,
        bbox: Some(bbox),
        label: Some("car".into()),
        score: Some(score),
        why: "a fold model found it".into(),
        spot: spot.map(str::to_string),
        answer: None,
        run: "r1".into(),
    }
}

/// An add at the spot.
fn add(score: f32, spot: Option<&str>) -> Suggestion {
    add_at(FOUND, score, spot)
}

/// A reviewed frame of camera `camera` on `day` with the parked car and `list`.
fn frame(dir: &Path, camera: &str, day: &str, stem: &str, list: Vec<Suggestion>) -> String {
    frame_with(dir, camera, day, stem, vec![car(PARKED)], list)
}

/// A reviewed frame of camera `camera` on `day` with `boxes` and `list`.
fn frame_with(
    dir: &Path,
    camera: &str,
    day: &str,
    stem: &str,
    boxes: Vec<LabelBox>,
    list: Vec<Suggestion>,
) -> String {
    // The test support writes day 2026-10-21; a second day is a moved copy.
    let rel = put_frame_at(dir, camera, stem, (64, 48), None, boxes);
    let rel = if day == "2026-10-21" {
        rel
    } else {
        let from = dir.join("ir").join(camera).join("2026-10-21");
        let to = dir.join("ir").join(camera).join(day);
        std::fs::create_dir_all(&to).unwrap();
        for ext in ["jpg", "json", "labels.json"] {
            std::fs::rename(
                from.join(format!("{stem}.{ext}")),
                to.join(format!("{stem}.{ext}")),
            )
            .unwrap();
        }
        format!("ir/{camera}/{day}/{stem}.jpg")
    };
    let path = Frame::resolve(dir, &rel).unwrap().labels;
    let mut f = labels::read(&path).unwrap().unwrap();
    f.status = Status::Reviewed;
    f.reviewed_at = Some("2026-10-22T00:00:00Z".into());
    f.refine = list;
    labels::write(&path, &f).unwrap();
    rel
}

/// The spot id the folder's frames make: the id is the walk's, so ask it.
fn the_spot(dir: &Path) -> String {
    let classes = vec!["car".to_string(), "person".to_string()];
    let none: Vec<String> = Vec::new();
    let c = compute(dir, &classes, &none);
    assert_eq!(c.spots.len(), 1, "{:?}", c.spots);
    c.spots[0].spot.id.clone()
}

/// 12 frames on 2 days with a parked car (`c00`..`c11`: the spot), and 12 reviewed frames
/// without its box (`a00`..`a11`, returned) where the check found it missing. The suggestions
/// come with the spot's id once it is known (the first pass makes the spot, the second writes
/// the suggestions). Strong adds at the spot on 6 frames of both days, a weak one on 2, an
/// answered one on 1, a strong one on frame 10 that names another spot id (a check's table
/// differs from the folder's now: still at this spot by geometry), and one on frame 11 that
/// names this spot's id but lies elsewhere (at no spot).
fn folder(dir: &Path) -> (PathBuf, String, Vec<String>) {
    let review = dir.join("dataset");
    let mut rels = Vec::new();
    for i in 0..12 {
        let day = if i < 6 { "2026-10-21" } else { "2026-10-22" };
        frame(&review, "yard", day, &format!("c{i:02}"), vec![]);
        rels.push(frame_with(
            &review,
            "yard",
            day,
            &format!("a{i:02}"),
            vec![],
            vec![],
        ));
    }
    let id = the_spot(&review);
    let write = |rel: &str, list: Vec<Suggestion>| {
        let p = Frame::resolve(&review, rel).unwrap().labels;
        labels::update(&p, |cur| {
            let mut f = cur.unwrap();
            f.refine = list;
            Ok(Some(f))
        })
        .unwrap();
    };
    for rel in [0, 1, 2, 6, 7, 8] {
        write(&rels[rel], vec![add(0.8, Some(&id))]);
    }
    for rel in [3, 9] {
        write(&rels[rel], vec![add(0.3, Some(&id))]);
    }
    let mut answered = add(0.9, Some(&id));
    answered.answer = Some(Answer::Dismissed);
    write(&rels[4], vec![answered]);
    write(&rels[10], vec![add(0.9, Some("yard/vehicle/4-16-14-26~7"))]);
    write(&rels[11], vec![add_at(MISSING, 0.9, Some(&id))]);
    (review, id, rels)
}

/// The frames of `folder` the bulk accept at 0.5 takes.
const STRONG: [usize; 7] = [0, 1, 2, 6, 7, 8, 10];

#[tokio::test]
async fn the_routes_need_a_sign_in_a_same_site_post_and_valid_input() {
    let dir = scratch();
    let state = state_in(&dir);
    for (method, uri, body) in [
        ("GET", "/v1/refine/spots", ""),
        ("POST", "/v1/refine/accept-spot", r#"{"spot":"x"}"#),
        ("POST", "/v1/refine/static-cap", r#"{"cap":5}"#),
    ] {
        let mk = || {
            if method == "GET" {
                get(uri)
            } else {
                post_json(uri, body)
            }
        };
        let (s, _) = json(&state, crate::server::test_util::anonymous(mk())).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{uri}");
        if method == "POST" {
            let cross = Request::post(uri)
                .header(header::CONTENT_TYPE, "application/json")
                .header("host", "localhost:32168")
                .header("origin", "http://evil.example")
                .body(Body::from(body.to_string()))
                .unwrap();
            let (s, _) = json(&state, cross).await;
            assert_eq!(s, StatusCode::FORBIDDEN, "{uri}");
            let form = crate::server::test_util::post_form(uri, "cap=5", false);
            let (s, _) = json(&state, form).await;
            assert_eq!(s, StatusCode::UNSUPPORTED_MEDIA_TYPE, "{uri}");
        }
    }
    // Bad input: refused with a message, nothing written.
    for body in [
        "not json",
        r#"{}"#,
        r#"{"spot":""}"#,
        r#"{"spot":"x","extra":1}"#,
        r#"{"spot":"x","min_score":1.5}"#,
        r#"{"spot":"x","min_score":-0.1}"#,
        r#"{"spot":"x","limit":0}"#,
        r#"{"spot":"x","limit":501}"#,
        r#"{"spot":7}"#,
    ] {
        let (s, v) = json(&state, post_json("/v1/refine/accept-spot", body)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {v}");
        assert_eq!(v["success"], false);
        assert!(v["message"].as_str().is_some_and(|m| !m.is_empty()));
    }
    // A body over 4 KiB.
    let big = format!(r#"{{"spot":"{}"}}"#, "x".repeat(5000));
    let (s, _) = json(&state, post_json("/v1/refine/accept-spot", &big)).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn a_spot_that_does_not_exist_is_a_404_and_an_unplugged_folder_a_503() {
    let dir = scratch();
    let (review, _, _) = folder(&dir);
    let _ = review;
    let state = state_in(&dir);
    let (s, v) = json(
        &state,
        post_json("/v1/refine/accept-spot", r#"{"spot":"yard/car/0-0-1-1"}"#),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{v}");
    assert_eq!(v["success"], false);
    let d = dir.clone();
    let gone = test_state_with(move |c| {
        c.download_dir = Some(d.clone());
        c.collect.review_dir = Some(d.join("unplugged"));
        c.training.dir = Some(d.join("training"));
    });
    let (s, v) = json(
        &gone,
        post_json("/v1/refine/accept-spot", r#"{"spot":"a"}"#),
    )
    .await;
    assert_eq!(
        (s, v["folder_missing"].as_bool()),
        (StatusCode::SERVICE_UNAVAILABLE, Some(true))
    );
    let (s, v) = json(&gone, get("/v1/refine/spots")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["folder_missing"], true);
    assert!(v["spots"].as_array().unwrap().is_empty());
    assert_eq!(v["static_cap"], 20);
}

#[tokio::test]
async fn the_listing_has_the_spot_with_its_counts_a_sample_and_a_crop() {
    let dir = scratch();
    let (_, id, _) = folder(&dir);
    let state = state_in(&dir);
    let (s, v) = json(&state, get("/v1/refine/spots")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["folder_missing"], false);
    let list = v["spots"].as_array().unwrap();
    assert_eq!(list.len(), 1, "{v}");
    let sp = &list[0];
    assert_eq!(sp["id"], id.as_str());
    assert_eq!(
        (sp["camera"].as_str(), sp["label"].as_str()),
        (Some("yard"), Some("car"))
    );
    assert_eq!(
        (
            sp["frames"].as_u64(),
            sp["days"].as_u64(),
            sp["stay_days"].as_u64()
        ),
        (Some(12), Some(2), Some(2))
    );
    assert_eq!(sp["labelled"], 12);
    // 6 strong + 2 weak live adds at this spot, and the strong one naming another spot id
    // (geometry decides); not the answered one, nor the one naming this id elsewhere.
    assert_eq!(sp["open_adds"], 9, "{sp}");
    assert!(sp.get("open_frames").is_none());
    assert!(sp.get("day_frames").is_none());
    assert_eq!(sp["sample_size"], serde_json::json!([64, 48]));
    // The newest frame labelled there: the later day, the last stem.
    assert_eq!(sp["sample"], "ir/yard/2026-10-22/c11.jpg");
    let crop: Vec<f64> = sp["crop"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    let b: Vec<f64> = sp["bbox"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    assert!(crop[0] <= b[0] && crop[1] <= b[1] && crop[2] >= b[2] && crop[3] >= b[3]);
    assert!(crop.iter().all(|c| (0.0..=1.0).contains(c)), "{crop:?}");
    assert_eq!(
        v["totals"],
        serde_json::json!({"spots": 1, "labelled_boxes": 12, "open_adds": 9})
    );
    assert_eq!(v["static_cap"], 20);
    assert_eq!(v["static_cap_default"], 20);
    assert_eq!(v["static_cap_max"], 100_000);
    // The image the page shows is served by the existing frame route.
    let (s, h, _) = call(
        &state,
        get(&format!(
            "/v1/dataset/image?path={}",
            sp["sample"].as_str().unwrap()
        )),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h[header::CONTENT_TYPE], "image/jpeg");
}

#[test]
fn the_listing_is_kept_until_the_queue_changes_or_a_write_drops_it() {
    let dir = scratch();
    let (review, _, _) = folder(&dir);
    let classes = vec!["car".to_string(), "person".to_string()];
    let none: Vec<String> = Vec::new();
    // A cache of its own: other tests clear the process's at any time.
    let cache = WalkCache::new(KEEP, KEEP_FOR, KEEP_FOR);
    let first = computed(&cache, &review, &classes, &none, "");
    assert_eq!(first.spots.len(), 1);
    let again = computed(&cache, &review, &classes, &none, "");
    assert!(Arc::ptr_eq(&first, &again), "kept");
    // The process's cache dropped meanwhile does not touch this one.
    CACHE.forget();
    let kept = computed(&cache, &review, &classes, &none, "");
    assert!(Arc::ptr_eq(&first, &kept), "another cache's forget");
    let other = computed(&cache, &review, &classes, &none, "t1:running");
    assert!(!Arc::ptr_eq(&first, &other), "a check changed state");
    cache.forget();
    let third = computed(&cache, &review, &classes, &none, "t1:running");
    assert!(!Arc::ptr_eq(&other, &third), "dropped");
}

fn files_of(dir: &Path, rels: &[String]) -> Vec<LabelFile> {
    rels.iter()
        .map(|r| {
            labels::read(&Frame::resolve(dir, r).unwrap().labels)
                .unwrap()
                .unwrap()
        })
        .collect()
}

/// [`accept_at_spot`] on a frame of `folder` (camera `yard`, 64 x 48) at spot `id` of `walk`.
fn at_spot(f: &mut LabelFile, walk: &Computed, id: &str, wanted: &Wanted<'_>, min: f32) -> AtSpot {
    accept_at_spot(
        f,
        Place {
            table: &walk.table,
            id,
        },
        statics::FrameAt {
            camera: "yard",
            width: 64,
            height: 48,
        },
        wanted,
        min,
    )
}

#[test]
fn a_dry_run_counts_what_the_apply_does_and_a_second_apply_does_nothing() {
    let dir = scratch();
    let (review, id, rels) = folder(&dir);
    let classes = vec!["car".to_string(), "person".to_string()];
    let none: Vec<String> = Vec::new();
    let wanted = Wanted {
        classes: &classes,
        hidden: &none,
    };
    let before = files_of(&review, &rels);
    let dry = accept_spot(&review, &wanted, &id, 0.5, 500, true).unwrap();
    assert_eq!(
        (
            dry.accepted,
            dry.frames,
            dry.eligible,
            dry.below_score,
            dry.left_empty
        ),
        (7, 7, 7, 2, 0),
        "{dry:?}"
    );
    assert_eq!(files_of(&review, &rels), before, "a dry run writes nothing");

    let done = accept_spot(&review, &wanted, &id, 0.5, 500, false).unwrap();
    assert_eq!(
        (done.accepted, done.frames, done.eligible, done.below_score),
        (dry.accepted, dry.frames, dry.eligible, dry.below_score)
    );
    assert_eq!(done.written, dry.written);
    assert_eq!((done.stale, done.failed_count), (0, 0));

    let after = files_of(&review, &rels);
    for (i, (b, a)) in before.iter().zip(&after).enumerate() {
        if STRONG.contains(&i) {
            // Reviewed still, one box more with reason refine, its suggestion gone. Frame 10's
            // suggestion named another spot id: at this spot by its place, so it is taken.
            assert_eq!(a.status, Status::Reviewed, "{i}");
            assert_eq!(a.reviewed_at, b.reviewed_at, "{i}");
            assert_eq!(a.boxes.len(), b.boxes.len() + 1, "{i}");
            assert_eq!(a.boxes[..b.boxes.len()], b.boxes[..], "{i}");
            let new = a.boxes.last().unwrap();
            assert_eq!(new.reason.as_deref(), Some("refine"));
            assert_eq!((new.state, new.source), (BoxState::Accepted, Source::Auto));
            assert_eq!(new.bbox, FOUND);
            assert!(a.refine.is_empty(), "{i}");
            let mut expect = b.clone();
            expect.boxes = a.boxes.clone();
            expect.refine = Vec::new();
            expect.empty_confirmed = a.empty_confirmed;
            assert_eq!(*a, expect, "nothing else changes ({i})");
        } else {
            // Frame 11's suggestion names this spot but lies elsewhere: left alone.
            assert_eq!(a, b, "frame {i} is untouched");
        }
    }
    // A second apply (and a dry run) find nothing to add; the weak ones are still open.
    for dry_run in [true, false] {
        let again = accept_spot(&review, &wanted, &id, 0.5, 500, dry_run).unwrap();
        assert_eq!(
            (
                again.accepted,
                again.frames,
                again.eligible,
                again.below_score
            ),
            (0, 0, 0, 2),
            "{again:?}"
        );
    }
    // A lower minimum takes the weak ones.
    let low = accept_spot(&review, &wanted, &id, 0.2, 500, false).unwrap();
    assert_eq!((low.accepted, low.frames, low.below_score), (2, 2, 0));
}

#[test]
fn suggestions_are_placed_by_geometry_not_by_the_id_they_carry() {
    let dir = scratch();
    let (review, id, rels) = folder(&dir);
    let classes = vec!["car".to_string(), "person".to_string()];
    let none: Vec<String> = Vec::new();
    let wanted = Wanted {
        classes: &classes,
        hidden: &none,
    };
    let walk = compute(&review, &classes, &none);
    let read = |i: usize| {
        labels::read(&Frame::resolve(&review, &rels[i]).unwrap().labels)
            .unwrap()
            .unwrap()
    };
    let at = statics::FrameAt {
        camera: "yard",
        width: 64,
        height: 48,
    };
    // A foreign id at the spot: found there; the spot's own id elsewhere: not.
    assert_eq!(
        statics::live_adds_at(&read(10), &walk.table, at, &id, &wanted),
        [0]
    );
    assert!(statics::live_adds_at(&read(11), &walk.table, at, &id, &wanted).is_empty());
    // An add without an id lies at the spot just the same.
    let mut f = read(10);
    f.refine[0].spot = None;
    assert_eq!(
        statics::live_adds_at(&f, &walk.table, at, &id, &wanted),
        [0]
    );
    let spot = walk.spots.iter().find(|s| s.spot.id == id).unwrap();
    let open: Vec<&str> = spot.open_frames.iter().map(|o| o.rel.as_str()).collect();
    assert!(open.contains(&rels[10].as_str()), "{open:?}");
    assert!(!open.contains(&rels[11].as_str()), "{open:?}");
    assert!(
        spot.open_frames
            .iter()
            .all(|o| (o.width, o.height) == (64, 48))
    );
    // Its accept takes frame 10, never frame 11.
    let mut f = read(10);
    assert_eq!(at_spot(&mut f, &walk, &id, &wanted, 0.5).added, 1);
    let mut f = read(11);
    assert_eq!(at_spot(&mut f, &walk, &id, &wanted, 0.0), AtSpot::default());
}

#[test]
fn frames_confirmed_empty_are_left_for_one_by_one_review() {
    let dir = scratch();
    let (review, id, rels) = folder(&dir);
    let classes = vec!["car".to_string(), "person".to_string()];
    let none: Vec<String> = Vec::new();
    let wanted = Wanted {
        classes: &classes,
        hidden: &none,
    };
    let path = Frame::resolve(&review, &rels[6]).unwrap().labels;
    labels::update(&path, |c| {
        let mut f = c.unwrap();
        f.empty_confirmed = true;
        Ok(Some(f))
    })
    .unwrap();
    let before = labels::read(&path).unwrap().unwrap();
    let dry = accept_spot(&review, &wanted, &id, 0.5, 500, true).unwrap();
    let done = accept_spot(&review, &wanted, &id, 0.5, 500, false).unwrap();
    for o in [&dry, &done] {
        assert_eq!(
            (o.accepted, o.frames, o.left_empty, o.below_score),
            (6, 6, 1, 2),
            "{o:?}"
        );
    }
    assert_eq!(done.written, dry.written);
    assert!(!done.written.contains(&rels[6]));
    assert_eq!(labels::read(&path).unwrap().unwrap(), before, "untouched");
    // Still there for one-by-one review.
    let walk = compute(&review, &classes, &none);
    let mut f = labels::read(&path).unwrap().unwrap();
    assert_eq!(
        at_spot(&mut f, &walk, &id, &wanted, 0.0),
        AtSpot {
            added: 0,
            left: 0,
            on_empty: 1
        }
    );
    assert_eq!(f, before);
}

#[test]
fn the_limit_caps_the_frames_written_and_the_sample_spreads_over_the_days() {
    let dir = scratch();
    let (review, id, rels) = folder(&dir);
    let classes = vec!["car".to_string(), "person".to_string()];
    let none: Vec<String> = Vec::new();
    let wanted = Wanted {
        classes: &classes,
        hidden: &none,
    };
    let dry = accept_spot(&review, &wanted, &id, 0.5, 4, true).unwrap();
    let done = accept_spot(&review, &wanted, &id, 0.5, 4, false).unwrap();
    assert_eq!((dry.frames, dry.accepted, dry.eligible), (4, 4, 7));
    assert_eq!((done.frames, done.accepted, done.eligible), (4, 4, 7));
    assert_eq!(done.written, dry.written);
    // The rest is open: another call takes it.
    let rest = accept_spot(&review, &wanted, &id, 0.5, 4, false).unwrap();
    assert_eq!((rest.frames, rest.eligible), (3, 3));
    let _ = rels;

    let many: Vec<String> = (0..37).map(|i| format!("f{i}")).collect();
    let s = spread(&many, SAMPLE);
    assert_eq!(s.len(), SAMPLE);
    assert_eq!(s[0], "f0");
    assert!(s.windows(2).all(|w| w[0] < w[1] || w[0].len() < w[1].len()));
    assert_eq!(spread(&many[..3], SAMPLE).len(), 3);
}

#[test]
fn stale_answered_and_unreviewed_frames_are_passed_over_cleanly() {
    let dir = scratch();
    let (review, id, rels) = folder(&dir);
    let classes = vec!["car".to_string(), "person".to_string()];
    let none: Vec<String> = Vec::new();
    let wanted = Wanted {
        classes: &classes,
        hidden: &none,
    };
    let path = |i: usize| Frame::resolve(&review, &rels[i]).unwrap().labels;
    // Frame 0 is no longer reviewed, frame 1's suggestion was answered, frame 2 got a box
    // that covers it: none of them is live, so a dry run does not count them.
    labels::update(&path(0), |c| {
        let mut f = c.unwrap();
        f.status = Status::Unreviewed;
        Ok(Some(f))
    })
    .unwrap();
    labels::update(&path(1), |c| {
        let mut f = c.unwrap();
        f.refine[0].answer = Some(Answer::Dismissed);
        Ok(Some(f))
    })
    .unwrap();
    labels::update(&path(2), |c| {
        let mut f = c.unwrap();
        f.boxes.push(car(FOUND));
        Ok(Some(f))
    })
    .unwrap();
    let dry = accept_spot(&review, &wanted, &id, 0.5, 500, true).unwrap();
    let done = accept_spot(&review, &wanted, &id, 0.5, 500, false).unwrap();
    // 7 strong, minus the three above: 4 left; frame 0 is not reviewed so it is no
    // candidate and its weak/strong add is not counted either.
    assert_eq!((dry.accepted, dry.frames), (4, 4), "{dry:?}");
    assert_eq!((done.accepted, done.frames), (4, 4));
    let f0 = labels::read(&path(0)).unwrap().unwrap();
    assert_eq!(
        (f0.status, f0.refine.len()),
        (Status::Unreviewed, 1),
        "untouched"
    );

    // A frame that changes between the look and the write is "stale", not an error.
    let walk = compute(&review, &classes, &none);
    let spot = walk.spots.iter().find(|s| s.spot.id == id).unwrap();
    assert_eq!(
        spot.open_adds, 2,
        "only the weak ones are live reviewed adds now: {spot:?}"
    );
    // The write path alone: accept_at_spot on a frame that lost its suggestion adds nothing.
    let mut f = labels::read(&path(6)).unwrap().unwrap();
    f.refine.clear();
    assert_eq!(at_spot(&mut f, &walk, &id, &wanted, 0.5), AtSpot::default());
    // Unreviewed and skipped frames get nothing.
    let mut f = labels::read(&path(0)).unwrap().unwrap();
    assert_eq!(at_spot(&mut f, &walk, &id, &wanted, 0.0), AtSpot::default());
    f.status = Status::Skipped;
    assert_eq!(at_spot(&mut f, &walk, &id, &wanted, 0.0), AtSpot::default());
}

#[tokio::test]
async fn the_route_answers_dry_run_apply_and_a_second_apply() {
    let dir = scratch();
    let (review, id, rels) = folder(&dir);
    // Frame 3 (a weak add) is confirmed empty: named, left alone.
    let p3 = Frame::resolve(&review, &rels[3]).unwrap().labels;
    labels::update(&p3, |c| {
        let mut f = c.unwrap();
        f.empty_confirmed = true;
        Ok(Some(f))
    })
    .unwrap();
    let state = state_in(&dir);
    let body =
        |dry: bool| serde_json::json!({"spot": id, "dry_run": dry, "min_score": 0.5}).to_string();
    let (s, dry) = json(&state, post_json("/v1/refine/accept-spot", &body(true))).await;
    assert_eq!(s, StatusCode::OK, "{dry}");
    assert_eq!(
        (dry["accepted"].as_u64(), dry["frames"].as_u64()),
        (Some(7), Some(7))
    );
    assert_eq!(dry["below_score"], 1);
    assert_eq!(dry["left_empty"], 1);
    assert_eq!(dry["dry_run"], true);
    assert_eq!(dry["sample"].as_array().unwrap().len(), 7);
    let msg = dry["message"].as_str().unwrap();
    assert!(
        msg.starts_with("Would add 7 box(es) on 7 frame(s)"),
        "{msg}"
    );
    assert!(
        msg.contains("1 weaker suggestion(s) stay for one-by-one review"),
        "{msg}"
    );
    assert!(
        msg.contains("1 frame(s) confirmed empty are left for one-by-one review."),
        "{msg}"
    );
    // The card's own count: 9 open adds before.
    let (_, v) = json(&state, get("/v1/refine/spots")).await;
    assert_eq!(v["spots"][0]["open_adds"], 9);

    let (s, done) = json(&state, post_json("/v1/refine/accept-spot", &body(false))).await;
    assert_eq!(s, StatusCode::OK, "{done}");
    assert_eq!(done["accepted"], dry["accepted"]);
    assert_eq!(done["frames"], dry["frames"]);
    assert_eq!(done["sample"], dry["sample"]);
    assert_eq!(done["left_empty"], 1);
    assert!(
        done["message"]
            .as_str()
            .unwrap()
            .starts_with("Added 7 box(es) on 7 frame(s)")
    );
    assert_eq!(done["failed_count"], 0);
    // Those frames are reviewed with the new box.
    for rel in done["sample"].as_array().unwrap() {
        let f = labels::read(
            &Frame::resolve(&review, rel.as_str().unwrap())
                .unwrap()
                .labels,
        )
        .unwrap()
        .unwrap();
        assert_eq!(f.status, Status::Reviewed);
        assert_eq!(f.boxes.last().unwrap().reason.as_deref(), Some("refine"));
    }
    // The kept listing was dropped: the card sees the 2 weak ones only (one on the frame
    // confirmed empty), and 7 more frames labelled at the spot.
    let (_, v) = json(&state, get("/v1/refine/spots")).await;
    assert_eq!(v["spots"][0]["open_adds"], 2, "{v}");
    assert_eq!(v["spots"][0]["labelled"], 19);
    assert_eq!(v["spots"][0]["id"], id.as_str());
    let (_, again) = json(&state, post_json("/v1/refine/accept-spot", &body(false))).await;
    assert_eq!(
        (again["accepted"].as_u64(), again["frames"].as_u64()),
        (Some(0), Some(0))
    );
    assert_eq!(again["below_score"], 1);
}

#[tokio::test]
async fn the_cap_is_saved_bounded_and_refused_out_of_range() {
    let dir = scratch();
    let state = state_in(&dir);
    assert_eq!(state.config_read().training.static_cap, 20);
    let (s, v) = json(&state, post_json("/v1/refine/static-cap", r#"{"cap":35}"#)).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(
        (v["success"].as_bool(), v["cap"].as_u64()),
        (Some(true), Some(35))
    );
    assert_eq!(state.config_read().training.static_cap, 35);
    let (_, v) = json(&state, get("/v1/refine/spots")).await;
    assert_eq!(v["static_cap"], 35);
    // 0 = off, and the bounds are inclusive.
    for n in [0, 100_000] {
        let (s, _) = json(
            &state,
            post_json("/v1/refine/static-cap", &format!(r#"{{"cap":{n}}}"#)),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{n}");
        assert_eq!(state.config_read().training.static_cap, n);
    }
    for body in [
        r#"{"cap":-1}"#,
        r#"{"cap":100001}"#,
        r#"{"cap":2.5}"#,
        r#"{"cap":"7"}"#,
        r#"{}"#,
        r#"{"cap":1,"x":2}"#,
    ] {
        let (s, v) = json(&state, post_json("/v1/refine/static-cap", body)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {v}");
        assert_eq!(v["success"], false);
        assert_eq!(state.config_read().training.static_cap, 100_000, "{body}");
    }
}

/// N134: the listing says how many label files, details files and folders its walk could not read.
#[tokio::test]
async fn the_listing_counts_what_could_not_be_read() {
    let dir = crate::test_dirs::TempDir::new("spots-unread");
    let review = dir.join("dataset");
    for (camera, stem) in [
        ("yard", "c0"),
        ("yard", "c1"),
        ("yard", "c2"),
        ("gate", "g0"),
    ] {
        frame(&review, camera, "2026-10-21", stem, vec![]);
    }
    let state = state_in(&dir);
    let (s, v) = json(&state, get("/v1/refine/spots")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["unreadable"], 0, "{v}");
    let yard = review.join("ir/yard/2026-10-21");
    std::fs::write(yard.join("c0.labels.json"), b"{ not json").unwrap();
    std::fs::write(yard.join("c1.json"), b"{ not json").unwrap();
    let _broken = crate::collect::layout::break_off(&review.join("ir").join("gate"), 0);
    CACHE.forget();
    let (_, v) = json(&state, get("/v1/refine/spots")).await;
    assert_eq!(v["unreadable"], 3, "{v}");
}

/// N134: the frames of a day folder whose files cannot be looked at are not known to be gone, so the listing
/// counts them; one whose image was deleted is.
#[cfg(unix)]
#[test]
fn the_listing_counts_frames_that_cannot_be_looked_at() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = crate::test_dirs::TempDir::new("spots-unseen");
    let review = dir.join("dataset");
    for (camera, stem) in [
        ("yard", "c0"),
        ("yard", "c1"),
        ("gate", "g0"),
        ("gate", "g1"),
    ] {
        frame(&review, camera, "2026-10-21", stem, vec![]);
    }
    let classes = vec!["car".to_string()];
    let unreadable = || compute(&review, &classes, &[]).unreadable;
    std::fs::remove_file(review.join("ir/gate/2026-10-21/g1.jpg")).unwrap();
    assert_eq!(unreadable(), 0, "gone");
    let day = review.join("ir/yard/2026-10-21");
    std::fs::set_permissions(&day, std::fs::Permissions::from_mode(0o644)).unwrap();
    if std::fs::metadata(day.join("c0.jpg")).is_ok() {
        // Running as root: permissions do not stop a look.
        return;
    }
    assert_eq!(unreadable(), 2);
}
