//! Tests of the Too small card ([`super`]): the preview, the suggested floor, saving it, and the
//! rule applied and taken back.

use super::*;
use crate::collect::labels::bulk::test_support::{auto_box, put_frame_at};
use crate::collect::labels::{self, BoxState, Frame, LabelBox, Source, Status, Triage};
use crate::server::test_util::{call, test_state_with};
use axum::body::Body;
use axum::http::{Request, header};
use std::path::PathBuf;

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bo_floor_{}", uuid::Uuid::new_v4()));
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

const TINY: [f32; 4] = [2.0, 2.0, 3.0, 30.0];
const BIG: [f32; 4] = [4.0, 4.0, 40.0, 40.0];

/// A box of `label` at `bbox`, accepted (a training box) from the auto-labeler.
fn accepted(label: &str, bbox: [f32; 4]) -> LabelBox {
    LabelBox {
        state: BoxState::Accepted,
        bbox,
        ..auto_box(label, 0.9, Triage::Accept)
    }
}

fn pending(label: &str, bbox: [f32; 4]) -> LabelBox {
    LabelBox {
        bbox,
        ..auto_box(label, 0.6, Triage::Review)
    }
}

/// A reviewed frame (64 x 48) of camera `camera` with `boxes`.
fn reviewed(dir: &Path, camera: &str, stem: &str, boxes: Vec<LabelBox>) -> String {
    let rel = put_frame_at(dir, camera, stem, (64, 48), None, boxes);
    let path = Frame::resolve(dir, &rel).unwrap().labels;
    let mut f = labels::read(&path).unwrap().unwrap();
    f.status = Status::Reviewed;
    f.reviewed_at = Some("2026-10-22T00:00:00Z".into());
    labels::write(&path, &f).unwrap();
    rel
}

fn unreviewed(dir: &Path, camera: &str, stem: &str, boxes: Vec<LabelBox>) -> String {
    put_frame_at(dir, camera, stem, (64, 48), None, boxes)
}

fn file(dir: &Path, rel: &str) -> labels::LabelFile {
    labels::read(&Frame::resolve(dir, rel).unwrap().labels)
        .unwrap()
        .unwrap()
}

/// Reviewed: cars (3 big, 1 tiny), people (all 2 tiny) and a frame of only a tiny car;
/// unreviewed: 2 frames with pending tiny proposals (3 boxes), one with a drawn tiny box.
/// At 64 x 48, a box 1 px wide is 6 px at input 384 (under 10); one 36 px wide is 216.
fn folder(dir: &Path) -> PathBuf {
    let review = dir.join("dataset");
    reviewed(
        &review,
        "yard",
        "r1",
        vec![accepted("car", BIG), accepted("car", TINY)],
    );
    reviewed(&review, "yard", "r2", vec![accepted("car", BIG)]);
    reviewed(&review, "yard", "r3", vec![accepted("car", BIG)]);
    reviewed(
        &review,
        "drive",
        "r4",
        vec![accepted("person", TINY), accepted("person", TINY)],
    );
    reviewed(&review, "drive", "r5", vec![accepted("car", TINY)]);
    unreviewed(
        &review,
        "yard",
        "u1",
        vec![
            pending("car", TINY),
            pending("person", TINY),
            pending("car", BIG),
        ],
    );
    unreviewed(&review, "yard", "u2", vec![pending("car", TINY)]);
    let mut drawn = pending("car", TINY);
    drawn.source = Source::Human;
    unreviewed(&review, "yard", "u3", vec![drawn]);
    review
}

#[tokio::test]
async fn the_routes_need_a_sign_in_a_same_site_post_and_valid_input() {
    let dir = scratch();
    let state = state_in(&dir);
    for (method, uri, body) in [
        ("GET", "/v1/refine/floor", ""),
        ("POST", "/v1/refine/size-floor", r#"{"px":10,"input":384}"#),
        ("POST", "/v1/refine/ignore-mode", r#"{"mode":"drop-frame"}"#),
        ("POST", "/v1/refine/resolve-small", r#"{"dry_run":true}"#),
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
            let form = crate::server::test_util::post_form(uri, "px=10", false);
            let (s, _) = json(&state, form).await;
            assert_eq!(s, StatusCode::UNSUPPORTED_MEDIA_TYPE, "{uri}");
        }
    }
    // Bad input: refused with a message, nothing written.
    for (uri, bodies) in [
        (
            "/v1/refine/size-floor",
            vec![
                "not json",
                r#"{}"#,
                r#"{"px":10}"#,
                r#"{"input":384}"#,
                r#"{"px":10,"input":384,"off":true}"#,
                r#"{"off":true,"px":10}"#,
                r#"{"px":10,"input":384,"x":1}"#,
                r#"{"px":0.5,"input":384}"#,
                r#"{"px":65,"input":384}"#,
                r#"{"px":10,"input":63}"#,
                r#"{"px":10,"input":4097}"#,
                r#"{"px":"10","input":384}"#,
                r#"{"px":10,"input":384.5}"#,
            ],
        ),
        (
            "/v1/refine/ignore-mode",
            vec![
                r#"{}"#,
                r#"{"mode":"skip"}"#,
                r#"{"mode":""}"#,
                r#"{"mode":"drop"}"#,
                r#"{"mode":"background","x":1}"#,
                r#"{"mode":7}"#,
            ],
        ),
        (
            "/v1/refine/resolve-small",
            vec![
                r#"{"limit":0}"#,
                r#"{"limit":501}"#,
                r#"{"x":1}"#,
                r#"{"dry_run":"yes"}"#,
                r#"{"restore":"yes"}"#,
            ],
        ),
    ] {
        for body in bodies {
            let (s, v) = json(&state, post_json(uri, body)).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{uri} {body}: {v}");
            assert_eq!(v["success"], false);
            assert!(v["message"].as_str().is_some_and(|m| !m.is_empty()));
        }
    }
    let cfg = state.config_read();
    assert_eq!(cfg.collect.size_floor, None);
    assert_eq!(cfg.training.ignore, IgnoreMode::Background);
    drop(cfg);
    // A body over 4 KiB.
    let big = format!(r#"{{"mode":"{}"}}"#, "x".repeat(5000));
    let (s, _) = json(&state, post_json("/v1/refine/ignore-mode", &big)).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    // The preview's query: both or neither, within bounds, numbers.
    for q in [
        "px=10",
        "input=384",
        "px=x&input=384",
        "px=10&input=3.5",
        "px=0&input=384",
        "px=10&input=5000",
        "px=NaN&input=384",
    ] {
        let (s, v) = json(&state, get(&format!("/v1/refine/floor?{q}"))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{q}: {v}");
        assert_eq!(v["success"], false);
    }
}

#[tokio::test]
async fn the_preview_counts_a_floor_per_class_saved_or_asked_for() {
    let dir = scratch();
    folder(&dir);
    let state = state_in(&dir);
    // No floor: nothing shown, the suggestion is the default, the mode the default.
    let (s, v) = json(&state, get("/v1/refine/floor")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["folder_missing"], false);
    assert!(v["saved"].is_null() && v["shown"].is_null() && v["counts"].is_null());
    assert_eq!(v["pending"], serde_json::json!({"boxes": 0, "frames": 0}));
    assert_eq!(
        v["suggested"],
        serde_json::json!({"px": 10.0, "input": 384, "from": "default"})
    );
    assert_eq!(v["ignore_mode"], "background");
    assert_eq!(v["bounds"]["input_max"], 4096);

    // A floor asked for, not saved.
    let (_, v) = json(&state, get("/v1/refine/floor?px=10&input=384")).await;
    assert!(v["saved"].is_null());
    assert_eq!(v["shown"], serde_json::json!({"px": 10.0, "input": 384}));
    let c = &v["counts"];
    assert_eq!(c["frames"], 5, "{v}");
    assert_eq!(c["frames_with"], 3, "r1, r4 and r5 hold a box under it");
    assert_eq!(c["frames_only"], 2, "r4 and r5 keep no label");
    assert_eq!(
        c["per_class"],
        serde_json::json!([
            {"class": "car", "boxes": 5, "under": 2, "left": 3},
            {"class": "person", "boxes": 2, "under": 2, "left": 0},
        ])
    );
    // 3 pending proposals under it on 2 unreviewed frames (the drawn box is a decision).
    assert_eq!(v["pending"], serde_json::json!({"boxes": 3, "frames": 2}));
    // A smaller floor leaves the same boxes (6 px) over it.
    let (_, v) = json(&state, get("/v1/refine/floor?px=6&input=384")).await;
    assert_eq!(v["counts"]["frames_with"], 0, "6 px is not under 6: {v}");
    assert_eq!(v["pending"], serde_json::json!({"boxes": 0, "frames": 0}));

    // Saved: the same answer with no query, and the query still wins.
    let (s, v) = json(
        &state,
        post_json("/v1/refine/size-floor", r#"{"px":10,"input":384}"#),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let (_, v) = json(&state, get("/v1/refine/floor")).await;
    assert_eq!(v["saved"], serde_json::json!({"px": 10.0, "input": 384}));
    assert_eq!(v["shown"], v["saved"]);
    assert_eq!(v["counts"]["frames_with"], 3);
    let (_, v) = json(&state, get("/v1/refine/floor?px=20&input=640")).await;
    assert_eq!(v["saved"], serde_json::json!({"px": 10.0, "input": 384}));
    assert_eq!(v["shown"], serde_json::json!({"px": 20.0, "input": 640}));
    // 36 px wide at 640 / 64 = 360: over; 1 px wide = 10 px at 640: under 20.
    assert_eq!(v["counts"]["per_class"][0]["under"], 2, "{v}");
}

#[tokio::test]
async fn the_suggestion_follows_the_last_check() {
    use crate::training::refine::report::RefineReport;
    let dir = scratch();
    let review = folder(&dir);
    let state = state_in(&dir);
    // A check's report of imgsz 512: its recipe wins over the default.
    let mut recipe = crate::training::recipe::TrainRecipe::new(
        crate::resources::catalog::TrainFamily::Rfdetr,
        "nano",
    )
    .unwrap();
    recipe.imgsz = 512;
    let report = RefineReport::new(
        "run1",
        4,
        crate::training::refine::recipe_info(&recipe, "test"),
    );
    let path = crate::training::refine::report::report_path(&review);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_vec(&report).unwrap()).unwrap();
    let (_, v) = json(&state, get("/v1/refine/floor")).await;
    assert_eq!(
        v["suggested"],
        serde_json::json!({"px": 10.0, "input": 512, "from": "last_check"}),
        "{v}"
    );
}

#[test]
fn the_walk_is_kept_until_forgotten_and_a_floor_has_its_own_answer() {
    let dir = scratch();
    let review = folder(&dir);
    let classes = vec!["car".to_string(), "person".to_string()];
    let none: Vec<String> = Vec::new();
    let f10 = SizeFloor {
        px: 10.0,
        input: 384,
    };
    let f20 = SizeFloor {
        px: 20.0,
        input: 384,
    };
    // A cache of its own: other tests clear the process's at any time.
    let cache = WalkCache::new(KEEP, KEEP_FOR, KEEP_FOR);
    let first = computed(&cache, &review, &classes, &none, Some(f10), None);
    let again = computed(&cache, &review, &classes, &none, Some(f10), None);
    assert!(Arc::ptr_eq(&first, &again), "kept");
    CACHE.forget();
    assert!(Arc::ptr_eq(
        &first,
        &computed(&cache, &review, &classes, &none, Some(f10), None)
    ));
    let other = computed(&cache, &review, &classes, &none, Some(f20), None);
    assert!(!Arc::ptr_eq(&first, &other), "another floor");
    let saved = computed(&cache, &review, &classes, &none, Some(f10), Some(f10));
    assert!(!Arc::ptr_eq(&first, &saved), "another saved floor");
    let hid = vec!["car".to_string()];
    assert!(!Arc::ptr_eq(
        &first,
        &computed(&cache, &review, &classes, &hid, Some(f10), None)
    ));
    cache.forget();
    assert!(!Arc::ptr_eq(
        &first,
        &computed(&cache, &review, &classes, &none, Some(f10), None)
    ));
    // Bounded: many floors never keep more than KEEP answers.
    for px in 1..=20 {
        computed(
            &cache,
            &review,
            &classes,
            &none,
            Some(SizeFloor {
                px: px as f32,
                input: 384,
            }),
            None,
        );
    }
    assert!(cache.kept.lock_recover().len() <= KEEP);
}

#[tokio::test]
async fn the_floor_and_the_mode_are_saved_bounded_and_turned_off() {
    let dir = scratch();
    let state = state_in(&dir);
    let (s, v) = json(
        &state,
        post_json("/v1/refine/size-floor", r#"{"px":7.3,"input":640}"#),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["success"], true);
    assert_eq!(
        v["size_floor"],
        serde_json::json!({"px": 7.3, "input": 640})
    );
    let f = state.config_read().collect.size_floor.unwrap();
    assert_eq!((f.px, f.input), (7.3, 640));
    // The bounds are inclusive.
    for (px, input) in [(1.0, 64), (64.0, 4096)] {
        let body = format!(r#"{{"px":{px},"input":{input}}}"#);
        let (s, _) = json(&state, post_json("/v1/refine/size-floor", &body)).await;
        assert_eq!(s, StatusCode::OK, "{body}");
    }
    let f = state.config_read().collect.size_floor.unwrap();
    assert_eq!((f.px, f.input), (64.0, 4096));
    // Off.
    let (s, v) = json(
        &state,
        post_json("/v1/refine/size-floor", r#"{"off":true}"#),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(v["size_floor"].is_null());
    assert_eq!(state.config_read().collect.size_floor, None);
    let (_, v) = json(&state, get("/v1/refine/floor")).await;
    assert!(v["saved"].is_null());
    // Off again changes nothing and is no error.
    let (s, _) = json(
        &state,
        post_json("/v1/refine/size-floor", r#"{"off":true}"#),
    )
    .await;
    assert_eq!(s, StatusCode::OK);

    assert_eq!(state.config_read().training.ignore, IgnoreMode::Background);
    let (s, v) = json(
        &state,
        post_json("/v1/refine/ignore-mode", r#"{"mode":"drop-frame"}"#),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["mode"], "drop-frame");
    assert_eq!(state.config_read().training.ignore, IgnoreMode::DropFrame);
    let (_, v) = json(&state, get("/v1/refine/floor")).await;
    assert_eq!(v["ignore_mode"], "drop-frame");
    let (s, _) = json(
        &state,
        post_json("/v1/refine/ignore-mode", r#"{"mode":"background"}"#),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(state.config_read().training.ignore, IgnoreMode::Background);
}

#[tokio::test]
async fn resolve_small_needs_a_saved_floor_and_an_unplugged_folder_is_a_503() {
    let dir = scratch();
    folder(&dir);
    let state = state_in(&dir);
    let (s, v) = json(
        &state,
        post_json("/v1/refine/resolve-small", r#"{"dry_run":true}"#),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["success"], false);
    assert!(
        v["message"]
            .as_str()
            .unwrap()
            .contains("no size floor is saved")
    );
    let d = dir.clone();
    let gone = test_state_with(move |c| {
        c.download_dir = Some(d.clone());
        c.collect.review_dir = Some(d.join("unplugged"));
        c.collect.size_floor = Some(SizeFloor {
            px: 10.0,
            input: 384,
        });
        c.training.dir = Some(d.join("training"));
    });
    let (s, v) = json(&gone, post_json("/v1/refine/resolve-small", "{}")).await;
    assert_eq!(
        (s, v["folder_missing"].as_bool()),
        (StatusCode::SERVICE_UNAVAILABLE, Some(true))
    );
    let (s, v) = json(&gone, get("/v1/refine/floor")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["folder_missing"], true);
    assert!(v["counts"].is_null());
    assert_eq!(v["saved"], serde_json::json!({"px": 10.0, "input": 384}));
}

#[tokio::test]
async fn the_rule_counts_what_it_does_then_has_nothing_left_to_do() {
    let dir = scratch();
    let review = folder(&dir);
    let state = state_in(&dir);
    let (s, _) = json(
        &state,
        post_json("/v1/refine/size-floor", r#"{"px":10,"input":384}"#),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let names = ["r1", "r2", "r3", "r4", "r5", "u1", "u2", "u3"];
    let rel = |n: &str| {
        let cam = if matches!(n, "r4" | "r5") {
            "drive"
        } else {
            "yard"
        };
        format!("ir/{cam}/2026-10-21/{n}.jpg")
    };
    let before: Vec<labels::LabelFile> = names.iter().map(|n| file(&review, &rel(n))).collect();
    // The card's own count first.
    let (_, card) = json(&state, get("/v1/refine/floor")).await;
    assert_eq!(
        card["pending"],
        serde_json::json!({"boxes": 3, "frames": 2})
    );

    let (s, dry) = json(
        &state,
        post_json("/v1/refine/resolve-small", r#"{"dry_run":true}"#),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{dry}");
    assert_eq!(
        (
            dry["boxes"].as_u64(),
            dry["frames"].as_u64(),
            dry["eligible"].as_u64()
        ),
        (Some(3), Some(2), Some(2))
    );
    assert_eq!(dry["dry_run"], true);
    assert!(
        dry["message"]
            .as_str()
            .unwrap()
            .starts_with("Would hide 3 pending proposal(s) under the size floor on 2 unreviewed")
    );
    let same: Vec<labels::LabelFile> = names.iter().map(|n| file(&review, &rel(n))).collect();
    assert_eq!(same, before, "a dry run writes nothing");

    let (s, done) = json(&state, post_json("/v1/refine/resolve-small", "{}")).await;
    assert_eq!(s, StatusCode::OK, "{done}");
    assert_eq!(done["dry_run"], false);
    assert_eq!(
        (
            done["boxes"].as_u64(),
            done["frames"].as_u64(),
            done["failed_count"].as_u64()
        ),
        (dry["boxes"].as_u64(), dry["frames"].as_u64(), Some(0)),
        "the dry run's count is what the apply does"
    );
    assert!(
        done["message"]
            .as_str()
            .unwrap()
            .starts_with("Hid 3 pending proposal(s)")
    );
    let after: Vec<labels::LabelFile> = names.iter().map(|n| file(&review, &rel(n))).collect();
    for (i, (b, a)) in before.iter().zip(&after).enumerate() {
        match names[i] {
            "u1" => {
                assert_eq!(a.status, Status::Unreviewed);
                let got: Vec<(BoxState, Option<&str>)> = a
                    .boxes
                    .iter()
                    .map(|x| (x.state, x.reason.as_deref()))
                    .collect();
                assert_eq!(
                    got,
                    [
                        (BoxState::Rejected, Some("size_floor")),
                        (BoxState::Rejected, Some("size_floor")),
                        (BoxState::Pending, None),
                    ],
                    "the big proposal waits"
                );
                assert!(!a.boxes[0].is_ignore() && a.boxes[0].is_size_floor_dismissal());
            }
            "u2" => {
                assert_eq!(a.boxes[0].state, BoxState::Rejected);
                assert!(a.boxes[0].is_size_floor_dismissal());
            }
            // Reviewed frames, and a frame with a drawn box, are untouched.
            _ => assert_eq!(a, b, "{} is untouched", names[i]),
        }
    }
    // A second apply and a dry run find nothing; the card follows.
    for dry_run in [true, false] {
        let body = format!(r#"{{"dry_run":{dry_run}}}"#);
        let (_, again) = json(&state, post_json("/v1/refine/resolve-small", &body)).await;
        assert_eq!(
            (
                again["boxes"].as_u64(),
                again["frames"].as_u64(),
                again["eligible"].as_u64()
            ),
            (Some(0), Some(0), Some(0)),
            "{again}"
        );
        assert!(
            again["message"]
                .as_str()
                .unwrap()
                .starts_with("No pending proposals")
        );
    }
    let (_, card) = json(&state, get("/v1/refine/floor")).await;
    assert_eq!(
        card["pending"],
        serde_json::json!({"boxes": 0, "frames": 0}),
        "the kept answer was dropped by the apply"
    );
    assert_eq!(
        card["restorable"],
        serde_json::json!({"boxes": 0, "frames": 0}),
        "the saved floor still covers them"
    );
}

#[tokio::test]
async fn a_lower_floor_or_none_gives_the_hidden_proposals_back() {
    let dir = scratch();
    let review = folder(&dir);
    let state = state_in(&dir);
    let save = |body: &'static str| {
        let state = state.clone();
        async move {
            let (s, v) = json(&state, post_json("/v1/refine/size-floor", body)).await;
            assert_eq!(s, StatusCode::OK, "{v}");
        }
    };
    save(r#"{"px":10,"input":384}"#).await;
    json(&state, post_json("/v1/refine/resolve-small", "{}")).await;
    let u1 = || file(&review, "ir/yard/2026-10-21/u1.jpg");
    let hidden = u1();
    assert!(hidden.boxes[0].is_size_floor_dismissal());
    // 6 px boxes: a 6 px floor no longer covers them (not under 6).
    save(r#"{"px":6,"input":384}"#).await;
    let (_, card) = json(&state, get("/v1/refine/floor")).await;
    assert_eq!(
        card["restorable"],
        serde_json::json!({"boxes": 3, "frames": 2}),
        "{card}"
    );
    let (s, dry) = json(
        &state,
        post_json(
            "/v1/refine/resolve-small",
            r#"{"restore":true,"dry_run":true}"#,
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{dry}");
    assert_eq!(
        (
            dry["boxes"].as_u64(),
            dry["frames"].as_u64(),
            dry["restore"].as_bool()
        ),
        (Some(3), Some(2), Some(true))
    );
    assert_eq!(u1(), hidden, "a dry run writes nothing");
    let (_, done) = json(
        &state,
        post_json("/v1/refine/resolve-small", r#"{"restore":true}"#),
    )
    .await;
    assert_eq!(
        (done["boxes"].as_u64(), done["frames"].as_u64()),
        (dry["boxes"].as_u64(), dry["frames"].as_u64()),
        "dry run = apply: {done}"
    );
    assert!(
        done["message"]
            .as_str()
            .unwrap()
            .starts_with("Restored 3 proposal(s)")
    );
    let back = u1();
    assert_eq!(
        back.boxes
            .iter()
            .map(|b| (b.state, b.reason.as_deref()))
            .collect::<Vec<_>>(),
        [
            (BoxState::Pending, None),
            (BoxState::Pending, None),
            (BoxState::Pending, None)
        ]
    );
    // Hidden again under the old floor, then the floor off: a restore needs no saved floor.
    save(r#"{"px":10,"input":384}"#).await;
    json(&state, post_json("/v1/refine/resolve-small", "{}")).await;
    save(r#"{"off":true}"#).await;
    let (_, card) = json(&state, get("/v1/refine/floor")).await;
    assert_eq!(card["restorable"]["boxes"], 3, "{card}");
    let (s, done) = json(
        &state,
        post_json("/v1/refine/resolve-small", r#"{"restore":true}"#),
    )
    .await;
    assert_eq!((s, done["boxes"].as_u64()), (StatusCode::OK, Some(3)));
    let (_, card) = json(&state, get("/v1/refine/floor")).await;
    assert_eq!(card["restorable"]["boxes"], 0, "{card}");
}

#[tokio::test]
async fn the_limit_caps_the_frames_written_and_says_so() {
    let dir = scratch();
    let review = folder(&dir);
    let state = state_in(&dir);
    json(
        &state,
        post_json("/v1/refine/size-floor", r#"{"px":10,"input":384}"#),
    )
    .await;
    let (_, one) = json(
        &state,
        post_json("/v1/refine/resolve-small", r#"{"limit":1}"#),
    )
    .await;
    assert_eq!(
        (one["frames"].as_u64(), one["eligible"].as_u64()),
        (Some(1), Some(2))
    );
    assert!(
        one["message"]
            .as_str()
            .unwrap()
            .contains("1 more frame(s) beyond the limit of 1; run it again."),
        "{one}"
    );
    let (_, rest) = json(&state, post_json("/v1/refine/resolve-small", "{}")).await;
    assert_eq!(
        (rest["frames"].as_u64(), rest["eligible"].as_u64()),
        (Some(1), Some(1))
    );
    let _ = review;
}

#[tokio::test]
async fn the_labels_answer_carries_the_floor_for_the_page() {
    let dir = scratch();
    let review = folder(&dir);
    let state = state_in(&dir);
    let uri = "/v1/review/labels?frame=ir/yard/2026-10-21/u1.jpg";
    let (s, v) = json(&state, get(uri)).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(v["size_floor"].is_null(), "off: null");
    json(
        &state,
        post_json("/v1/refine/size-floor", r#"{"px":10,"input":384}"#),
    )
    .await;
    let (_, v) = json(&state, get(uri)).await;
    assert_eq!(
        v["size_floor"],
        serde_json::json!({"px": 10.0, "input": 384})
    );
    assert_eq!(v["width"], 64);
    let _ = review;
}
