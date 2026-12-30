//! Tests of previewing and starting a check ([`super`]): the request's fields, every refusal, one
//! check at a time, the question before open suggestions are replaced, and the quick check.

use super::*;
use crate::collect::labels::refine::{Answer, Kind};
use crate::collect::labels::{self, Frame};
use crate::server::refine::tests::{
    CAR, FAR, frame_with, get, json, scratch, state_in, suggestion, task,
};
use crate::server::test_util::{get_text, test_state_with};
use axum::body::Body;
use axum::http::{Request, header};
use std::path::Path;
use std::sync::Mutex;

fn post_json(uri: &str, body: &str) -> Request<Body> {
    Request::post(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

/// RF-DETR L's weights on disk under `dir` (every part at its pinned size).
fn put_zoom_weights(dir: &Path) {
    let config = Config {
        download_dir: Some(dir.to_path_buf()),
        ..Config::default()
    };
    let paths = crate::resources::export::train::TrainPaths::for_config(&config);
    let (res, at) = crate::training::overlaps::rfdetr_weights(&paths).unwrap();
    std::fs::create_dir_all(&at).unwrap();
    for p in res.parts {
        std::fs::File::create(at.join(p.file_name))
            .unwrap()
            .set_len(p.size)
            .unwrap();
    }
}

/// QA-131: the start's body is read by the shared reader ([`crate::server::answer::json_body`]):
/// its 415 and 400 answers, `{success: false, message}`.
#[tokio::test]
async fn the_check_answers_a_wrong_body_as_every_json_route_does() {
    let dir = scratch();
    let state = state_in(&dir);
    let (s, v) = json(&state, post_json("/v1/refine/check", "{")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["success"], false);
    let message = v["message"].as_str().unwrap();
    assert!(message.starts_with("invalid JSON body: "), "{message}");
    let plain = Request::post("/v1/refine/check")
        .header(header::CONTENT_TYPE, "text/plain")
        .body(Body::from("{}"))
        .unwrap();
    let (s, v) = json(&state, plain).await;
    assert_eq!(s, StatusCode::UNSUPPORTED_MEDIA_TYPE, "{v}");
    assert_eq!(
        v,
        serde_json::json!({
            "success": false,
            "message": "send the body as JSON (Content-Type: application/json)"
        })
    );
}

#[tokio::test]
async fn the_look_is_ticked_when_its_weights_are_here_and_the_routes_take_the_field() {
    let dir = scratch();
    put_zoom_weights(&dir);
    let state = state_in(&dir);
    let (_, html) = get_text(&state, "/train/refine").await;
    assert!(
        html.contains(
            "<input type=\"checkbox\" id=\"refine-tighten\" name=\"tighten\" checked> \
                 Propose better boxes for loose labels"
        ),
        "{html}"
    );
    assert!(!html.contains("downloads RF-DETR L"));
    let (_, v) = json(&state, get("/v1/refine")).await;
    assert_eq!(v["capability"]["tighten_default"], true, "{v}");
    // The preview follows the default, or the field.
    enough_frames(&dir.join("dataset"));
    let (_, v) = json(&state, get("/v1/refine/preview?folds=2")).await;
    assert_eq!(v["tighten"], true, "{v}");
    let (_, v) = json(&state, get("/v1/refine/preview?folds=2&tighten=0")).await;
    assert_eq!(v["tighten"], false, "{v}");
    assert!(
        v["text"]
            .as_str()
            .unwrap()
            .contains("loose labels: counted only")
    );
    let (s, _) = json(&state, get("/v1/refine/preview?tighten=maybe")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    // A start takes a boolean, nothing else.
    let (s, v) = json(
        &state,
        post_json("/v1/refine/check", r#"{"tighten":"yes"}"#),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    let config = host_config(&dir);
    let seen = Mutex::new(Vec::new());
    let enqueue = |job: RefineJob, _: QueueRule<'_>| {
        seen.lock().unwrap().push(job.request.tighten);
        Ok(job.id.clone())
    };
    for asked in [None, Some(false), Some(true)] {
        let req = RefineRequest {
            folds: 2,
            epochs: 3,
            tighten: asked,
            ..RefineRequest::default()
        };
        start_check(&config, req, true, &host(), &[], None, &enqueue).unwrap();
    }
    assert_eq!(
        *seen.lock().unwrap(),
        [Some(true), Some(false), Some(true)],
        "the planned job holds the answer"
    );
}

// ---- the request

#[test]
fn a_request_is_built_from_the_fields_and_checked() {
    let r = build_request(Fields {
        scenes: &["ir".into(), " day ".into(), "ir".into()],
        cameras: &["patio".into(), "".into(), "front".into()],
        gpu: Some(" ".into()),
        allow_large: true,
        tighten: Some(false),
        ..Fields::default()
    })
    .unwrap();
    assert_eq!((r.folds, r.epochs), (4, 8));
    assert_eq!(r.frames.scenes, ["day", "ir"]);
    assert_eq!(r.frames.cameras, ["front", "patio"]);
    assert!(r.gpu.is_none() && r.allow_large);
    assert_eq!(r.tighten, Some(false));
    assert_eq!(r.model, None);
    for (folds, epochs, scene) in [
        (Some(1), None, "day"),
        (Some(9), None, "day"),
        (None, Some(0), "day"),
        (None, Some(51), "day"),
        (None, None, "dusk"),
    ] {
        let scenes = [scene.to_string()];
        assert!(
            build_request(Fields {
                folds,
                epochs,
                scenes: &scenes,
                ..Fields::default()
            })
            .is_err(),
            "{folds:?} {epochs:?} {scene}"
        );
    }
    // A quick check: the model's name, trimmed; an empty one is the full check; folds or
    // epochs with a model are refused (it trains nothing).
    let quick = |model: &str, folds: Option<usize>, epochs: Option<u32>| {
        build_request(Fields {
            folds,
            epochs,
            model: Some(model.into()),
            ..Fields::default()
        })
    };
    assert_eq!(
        quick(" mine ", None, None).unwrap().model.as_deref(),
        Some("mine")
    );
    assert_eq!(quick("  ", None, None).unwrap().model, None);
    for (f, e) in [(Some(4), None), (None, Some(8))] {
        let m = quick("mine", f, e).unwrap_err();
        assert!(m.contains("quick check with a model trains nothing"), "{m}");
    }
    assert!(quick(&"x".repeat(300), None, None).is_err());
    assert!(quick("a\u{7}b", None, None).is_err());
    let q = PreviewQuery {
        model: Some("mine".into()),
        ..PreviewQuery::default()
    };
    assert_eq!(q.request().unwrap().model.as_deref(), Some("mine"));
    let q = PreviewQuery {
        folds: Some("3".into()),
        scene: Some("ir,day".into()),
        camera: Some("a,b".into()),
        allow_large: Some("1".into()),
        ..PreviewQuery::default()
    };
    let r = q.request().unwrap();
    assert_eq!(r.folds, 3);
    assert_eq!(r.frames.cameras, ["a", "b"]);
    assert!(r.allow_large);
    assert_eq!(r.tighten, None, "absent: the check's default");
    for (v, want) in [("1", Some(true)), ("0", Some(false)), ("", None)] {
        let q = PreviewQuery {
            tighten: Some(v.into()),
            ..PreviewQuery::default()
        };
        assert_eq!(q.request().unwrap().tighten, want, "{v}");
    }
    let bad = PreviewQuery {
        tighten: Some("maybe".into()),
        ..PreviewQuery::default()
    };
    assert!(
        bad.request()
            .unwrap_err()
            .contains("tighten must be 1 or 0")
    );
    let bad = PreviewQuery {
        folds: Some("x".into()),
        ..PreviewQuery::default()
    };
    assert!(
        bad.request()
            .unwrap_err()
            .contains("folds must be a whole number")
    );
}

// ---- GET /v1/refine/preview

#[tokio::test]
async fn the_preview_refuses_few_frames_in_the_checks_words_and_a_bad_field_is_a_400() {
    let dir = scratch();
    let state = state_in(&dir);
    let review = dir.join("dataset");
    frame_with(&review, "patio", "a1", vec![]);
    let (s, v) = json(&state, get("/v1/refine/preview")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["success"], true);
    assert_eq!(v["frames"], 1);
    assert!(
        v["refused"]
            .as_str()
            .unwrap()
            .contains("at least 40 reviewed frames"),
        "{v}"
    );
    assert!(v["text"].as_str().unwrap().contains("refused:"));
    let (s, v) = json(&state, get("/v1/refine/preview?folds=9")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(v["success"], false);
    assert!(
        v["message"]
            .as_str()
            .unwrap()
            .contains("folds must be between 2 and 8")
    );
    let (s, _) = json(&state, get("/v1/refine/preview?scene=dusk")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

/// 44 reviewed frames on four cameras (four camera days): enough for a check.
fn enough_frames(review: &Path) {
    for cam in ["alpha", "bravo", "charlie", "delta"] {
        for i in 0..11 {
            frame_with(review, cam, &format!("f{i:02}"), vec![]);
        }
    }
}

#[tokio::test]
async fn the_preview_of_a_dataset_that_can_be_checked_lists_its_folds() {
    let dir = scratch();
    let state = state_in(&dir);
    enough_frames(&dir.join("dataset"));
    let (s, v) = json(&state, get("/v1/refine/preview?folds=2&epochs=3")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["frames"], 44, "{v}");
    assert_eq!(v["camera_days"], 4);
    assert!(v["refused"].is_null(), "{v}");
    assert_eq!(v["folds"].as_array().unwrap().len(), 2);
    let total: u64 = v["folds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["frames"].as_u64().unwrap())
        .sum();
    assert_eq!(total, 44);
    assert_eq!(v["recipe"]["epochs"], 3);
    assert!(v["recipe"]["from"].as_str().unwrap().len() > 3);
}

// ---- POST /v1/refine/check

fn host_config(dir: &Path) -> Config {
    let mut c = Config {
        download_dir: Some(dir.to_path_buf()),
        allow_large_downloads: true,
        ..Config::default()
    };
    c.seed_default_model();
    c.collect.dir = Some(dir.join("dataset"));
    c
}

fn host() -> Capability {
    crate::training::capability::host_for_tests()
}

#[test]
fn a_check_is_planned_given_its_predictor_and_queued_once() {
    let dir = scratch();
    enough_frames(&dir.join("dataset"));
    let config = host_config(&dir);
    let seen = Mutex::new(Vec::new());
    let enqueue = |job: RefineJob, rule: &dyn Fn(&[TaskRecord]) -> Option<String>| {
        assert!(
            job.predictor.is_some(),
            "the job runs on the registry's predictor"
        );
        assert_eq!(Task::kind(&job), TaskKind::Refine);
        assert!(rule(&[]).is_none());
        assert!(rule(&[task("t1", RunState::Running)]).is_some());
        seen.lock()
            .unwrap()
            .push((job.request.clone(), job.id.clone()));
        Ok(job.id.clone())
    };
    let req = RefineRequest {
        folds: 2,
        epochs: 3,
        ..RefineRequest::default()
    };
    let (id, title) =
        start_check(&config, req.clone(), false, &host(), &[], None, &enqueue).unwrap();
    assert!(
        title.starts_with("Dataset check") || title.to_lowercase().contains("check"),
        "{title}"
    );
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!((seen[0].0.folds, seen[0].0.epochs), (2, 3));
    assert_eq!(seen[0].1, id);
    drop(seen);

    // One at a time: a queued or running check refuses the next, a finished one does not.
    for state in [RunState::Queued, RunState::Running, RunState::Paused] {
        let e = start_check(
            &config,
            req.clone(),
            false,
            &host(),
            &[task("t1", state)],
            None,
            &enqueue,
        )
        .unwrap_err();
        assert_eq!(e.status, StatusCode::CONFLICT, "{state:?}");
        assert!(e.message.contains("already"), "{}", e.message);
    }
    assert!(
        start_check(
            &config,
            req,
            false,
            &host(),
            &[task("t1", RunState::Done)],
            None,
            &enqueue
        )
        .is_ok()
    );
}

/// A queue in memory that checks the rule under its own lock, as the training queue's
/// `enqueue_task_unless` does.
struct FakeQueue(Mutex<Vec<TaskRecord>>);

impl FakeQueue {
    fn enqueue(&self, job: RefineJob, rule: QueueRule<'_>) -> Result<String, NotQueued> {
        let mut list = self.0.lock().unwrap();
        if let Some(why) = rule(&list) {
            return Err(NotQueued::Refused(why));
        }
        list.push(TaskRecord::new(&job, String::new()));
        Ok(job.id.clone())
    }
}

fn never(_: RefineJob, _: QueueRule<'_>) -> Result<String, NotQueued> {
    panic!("queued")
}

/// Two starts at once, both past the first look (the task list each read before its walks
/// held no check): the queue's own check lets one through, the other is the 409.
#[test]
fn two_starts_at_once_queue_one_check_and_the_other_is_refused() {
    let dir = scratch();
    enough_frames(&dir.join("dataset"));
    let config = host_config(&dir);
    let queue = FakeQueue(Mutex::new(Vec::new()));
    let req = RefineRequest {
        folds: 2,
        epochs: 1,
        ..RefineRequest::default()
    };
    let gate = std::sync::Barrier::new(2);
    let answers: Vec<Result<(String, String), Refusal>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let (config, queue, gate, req) = (&config, &queue, &gate, req.clone());
                s.spawn(move || {
                    gate.wait();
                    start_check(config, req, false, &host(), &[], None, &|job, rule| {
                        queue.enqueue(job, rule)
                    })
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(queue.0.lock().unwrap().len(), 1, "exactly one check queued");
    let refused: Vec<&Refusal> = answers.iter().filter_map(|a| a.as_ref().err()).collect();
    assert_eq!(refused.len(), 1, "{answers:?}");
    assert_eq!(refused[0].status, StatusCode::CONFLICT);
    assert!(
        refused[0]
            .message
            .starts_with("Not queued: a refine check is already queued"),
        "{}",
        refused[0].message
    );
    assert_eq!(refused[0].needs_confirm, None);
}

#[test]
fn a_check_that_cannot_run_is_refused_before_it_is_queued() {
    let dir = scratch();
    // Too few frames.
    let config = host_config(&dir);
    frame_with(&dir.join("dataset"), "patio", "a1", vec![]);
    let e = start_check(
        &config,
        RefineRequest::default(),
        false,
        &host(),
        &[],
        None,
        &never,
    )
    .unwrap_err();
    assert_eq!(e.status, StatusCode::BAD_REQUEST);
    assert!(
        e.message
            .starts_with("Not queued: the refine check needs at least 40"),
        "{}",
        e.message
    );
    // An unplugged folder.
    let mut gone = host_config(&dir);
    gone.collect.review_dir = Some(dir.join("unplugged"));
    let e = start_check(
        &gone,
        RefineRequest::default(),
        false,
        &host(),
        &[],
        None,
        &never,
    )
    .unwrap_err();
    assert_eq!(
        (e.status, e.folder_missing),
        (StatusCode::SERVICE_UNAVAILABLE, true)
    );
    // The queue's own refusal comes through.
    enough_frames(&dir.join("dataset"));
    let e = start_check(
        &config,
        RefineRequest::default(),
        false,
        &host(),
        &[],
        None,
        &|_, _| Err(NotQueued::Failed("the training thread has stopped".into())),
    )
    .unwrap_err();
    assert!(
        e.message.contains("the training thread has stopped"),
        "{}",
        e.message
    );
    // Large downloads: not allowed and the environment not set up -> refused in the page's words.
    let mut strict = host_config(&dir);
    strict.allow_large_downloads = false;
    let e = start_check(
        &strict,
        RefineRequest::default(),
        false,
        &host(),
        &[],
        None,
        &never,
    )
    .unwrap_err();
    assert!(!e.message.contains("--allow-large"), "{}", e.message);
}

/// [`enough_frames`] with open suggestions on two of them: 3 open on 2 frames, plus an
/// answered one (not open).
fn enough_frames_with_open(review: &Path) {
    enough_frames(review);
    let add = || suggestion(Kind::Add, None, Some(FAR));
    frame_with(
        review,
        "alpha",
        "f00",
        vec![add(), suggestion(Kind::Verify, Some(CAR), None)],
    );
    frame_with(review, "bravo", "f00", vec![add()]);
    let mut answered = add();
    answered.answer = Some(Answer::Dismissed);
    frame_with(review, "charlie", "f00", vec![answered]);
}

#[test]
fn a_check_over_open_suggestions_asks_first_and_queues_with_replace_open() {
    let dir = scratch();
    let review = dir.join("dataset");
    let config = host_config(&dir);
    let queued = Mutex::new(0);
    let enqueue = |job: RefineJob, _: QueueRule<'_>| {
        *queued.lock().unwrap() += 1;
        Ok(job.id.clone())
    };
    let req = RefineRequest {
        folds: 2,
        epochs: 1,
        ..RefineRequest::default()
    };
    // Nothing open (an answered suggestion is not): no question, no flag needed.
    enough_frames(&review);
    let mut answered = suggestion(Kind::Add, None, Some(FAR));
    answered.answer = Some(Answer::Dismissed);
    frame_with(&review, "charlie", "f00", vec![answered]);
    start_check(&config, req.clone(), false, &host(), &[], None, &enqueue).unwrap();
    assert_eq!(*queued.lock().unwrap(), 1);
    // Open ones: refused with the counts, nothing queued.
    enough_frames_with_open(&review);
    let e = start_check(&config, req.clone(), false, &host(), &[], None, &never).unwrap_err();
    assert_eq!(e.status, StatusCode::CONFLICT);
    assert_eq!(e.needs_confirm, Some((3, 0, 2)));
    assert!(!e.folder_missing);
    assert_eq!(
        e.message,
        format!("Not queued: {}.", check::replace_warning(3, 0, 2))
    );
    // Confirmed: queued as before.
    start_check(&config, req.clone(), true, &host(), &[], None, &enqueue).unwrap();
    assert_eq!(*queued.lock().unwrap(), 2);
    // A check already in the queue is said first: the confirmation would not help.
    let e = start_check(
        &config,
        req,
        false,
        &host(),
        &[task("t1", RunState::Running)],
        None,
        &never,
    )
    .unwrap_err();
    assert_eq!((e.status, e.needs_confirm), (StatusCode::CONFLICT, None));
}

#[test]
fn a_check_with_the_closer_look_asks_before_replacing_open_better_boxes() {
    let dir = scratch();
    let review = dir.join("dataset");
    let config = host_config(&dir);
    let queued = Mutex::new(0);
    let enqueue = |job: RefineJob, _: QueueRule<'_>| {
        *queued.lock().unwrap() += 1;
        Ok(job.id.clone())
    };
    enough_frames(&review);
    // An open better box of an earlier look, nothing else open.
    let tight = [5.0, 5.0, 20.0, 18.0];
    frame_with(
        &review,
        "alpha",
        "f00",
        vec![suggestion(Kind::Tighten, Some(CAR), Some(tight))],
    );
    let req = |tighten: bool| RefineRequest {
        folds: 2,
        epochs: 1,
        tighten: Some(tighten),
        ..RefineRequest::default()
    };
    // Without the look it is never touched: no question.
    start_check(&config, req(false), false, &host(), &[], None, &enqueue).unwrap();
    assert_eq!(*queued.lock().unwrap(), 1);
    // With the look it may be replaced: asked, counted as a bound.
    let e = start_check(&config, req(true), false, &host(), &[], None, &never).unwrap_err();
    assert_eq!(e.status, StatusCode::CONFLICT);
    assert_eq!(e.needs_confirm, Some((0, 1, 1)));
    assert_eq!(
        e.message,
        format!("Not queued: {}.", check::replace_warning(0, 1, 1))
    );
    assert!(
        e.message.contains("up to 1 open proposed box"),
        "{}",
        e.message
    );
    start_check(&config, req(true), true, &host(), &[], None, &enqueue).unwrap();
    assert_eq!(*queued.lock().unwrap(), 2);
}

#[tokio::test]
async fn the_route_answers_needs_confirm_and_takes_replace_open() {
    // A start reaches the process's queue and moves it to this test's folder.
    let _queue = runs::QUEUE_TEST_LOCK.lock().await;
    let dir = scratch();
    let d = dir.clone();
    let state = test_state_with(move |c| {
        c.download_dir = Some(d.clone());
        c.collect.dir = Some(d.join("dataset"));
        c.training.dir = Some(d.join("training"));
        // Nothing can be planned here: a confirmed start stops at the plan, never queued.
        c.allow_large_downloads = false;
    });
    enough_frames_with_open(&dir.join("dataset"));
    let (s, v) = json(&state, post_json("/v1/refine/check", r#"{"folds":2}"#)).await;
    assert_eq!(s, StatusCode::CONFLICT, "{v}");
    assert_eq!(
        v,
        serde_json::json!({
            "success": false,
            "needs_confirm": true,
            "open_suggestions": 3,
            "open_tightens": 0,
            "open_frames": 2,
            "folder_missing": false,
            "message": format!("Not queued: {}.", check::replace_warning(3, 0, 2)),
        })
    );
    // `replace_open: true` passes the question: what refuses now is the plan (no training
    // environment, downloads not allowed, or no GPU), never the question again.
    let (s, v) = json(
        &state,
        post_json("/v1/refine/check", r#"{"folds":2,"replace_open":true}"#),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert!(v.get("needs_confirm").is_none(), "{v}");
    assert!(
        !runs::tasks(&state)
            .iter()
            .any(|t| t.kind == TaskKind::Refine),
        "nothing queued"
    );
    // `replace_open: false` is the default; a wrong type or an unknown field is still a 400.
    let (s, v) = json(
        &state,
        post_json("/v1/refine/check", r#"{"replace_open":false}"#),
    )
    .await;
    assert_eq!(
        (s, v["needs_confirm"].as_bool()),
        (StatusCode::CONFLICT, Some(true))
    );
    for body in [
        r#"{"replace_open":"yes"}"#,
        r#"{"replace_open":true,"replace":true}"#,
    ] {
        let (s, v) = json(&state, post_json("/v1/refine/check", body)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {v}");
        assert!(v.get("needs_confirm").is_none(), "{body}: {v}");
    }
}

#[tokio::test]
async fn the_preview_route_says_what_a_start_would_replace() {
    let dir = scratch();
    let state = state_in(&dir);
    enough_frames_with_open(&dir.join("dataset"));
    let (s, v) = json(&state, get("/v1/refine/preview?folds=2&epochs=1")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(
        (v["open_suggestions"].as_u64(), v["open_frames"].as_u64()),
        (Some(3), Some(2))
    );
    let warnings: Vec<&str> = v["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w.as_str().unwrap())
        .collect();
    assert_eq!(warnings[0], check::replace_warning(3, 0, 2));
    assert!(
        warnings[1].starts_with("1 epoch per fold model is under half"),
        "{warnings:?}"
    );
    assert!(
        v["text"]
            .as_str()
            .unwrap()
            .contains("warning: this check replaces the 3")
    );
}

#[tokio::test]
async fn the_route_refuses_bad_input_and_few_frames_and_needs_a_sign_in_and_a_same_site_post() {
    // A start reaches the process's queue and moves it to this test's folder.
    let _queue = runs::QUEUE_TEST_LOCK.lock().await;
    let dir = scratch();
    let state = state_in(&dir);
    frame_with(&dir.join("dataset"), "patio", "a1", vec![]);
    // Bad bounds, unknown field, not JSON, wrong type.
    for (body, status) in [
        (r#"{"folds":1}"#, StatusCode::BAD_REQUEST),
        (r#"{"epochs":99}"#, StatusCode::BAD_REQUEST),
        (r#"{"scenes":["dusk"]}"#, StatusCode::BAD_REQUEST),
        (r#"{"nope":1}"#, StatusCode::BAD_REQUEST),
        ("not json", StatusCode::BAD_REQUEST),
    ] {
        let (s, v) = json(&state, post_json("/v1/refine/check", body)).await;
        assert_eq!(s, status, "{body}: {v}");
        assert_eq!(v["success"], false, "{body}");
        assert!(
            v["message"].as_str().is_some_and(|m| !m.is_empty()),
            "{body}"
        );
    }
    let form = crate::server::test_util::post_form("/v1/refine/check", "folds=4", false);
    let (s, _) = json(&state, form).await;
    assert_eq!(s, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    // One reviewed frame: refused in the check's own words (before any GPU question).
    let (s, v) = json(&state, post_json("/v1/refine/check", "{}")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert!(
        v["message"]
            .as_str()
            .unwrap()
            .contains("at least 40 reviewed frames"),
        "{v}"
    );
    // Anonymous: 401, not a refusal of the check.
    let anon = crate::server::test_util::anonymous(post_json("/v1/refine/check", "{}"));
    let (s, _) = json(&state, anon).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    // A cross-site POST is refused by the CSRF check, whatever the body.
    let cross = Request::post("/v1/refine/check")
        .header(header::CONTENT_TYPE, "application/json")
        .header("host", "localhost:32168")
        .header("origin", "http://evil.example")
        .body(Body::from("{}"))
        .unwrap();
    let (s, _) = json(&state, cross).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
}

// ---- the quick check

/// A state over the quick check's fixture (a model `mine` trained here, disabled so the test
/// registry does not load it).
fn quick_state(f: &check::quick::tests::Fixture) -> Arc<AppState> {
    let fixed = check::quick::tests::config(f);
    test_state_with(move |c| {
        c.download_dir.clone_from(&fixed.download_dir);
        c.collect.dir.clone_from(&fixed.collect.dir);
        c.collect.classes.clone_from(&fixed.collect.classes);
        c.models = fixed
            .models
            .iter()
            .map(|m| crate::config::ModelConfig {
                enabled: false,
                ..m.clone()
            })
            .collect();
    })
}

#[tokio::test]
async fn a_quick_check_lists_the_models_trained_here_previews_and_asks_about_its_frames_only() {
    // A start reaches the process's queue and moves it to this test's folder.
    let _queue = runs::QUEUE_TEST_LOCK.lock().await;
    let f = check::quick::tests::fixture("route", false);
    let state = quick_state(&f);
    // GET /v1/refine offers the model, with no frame walk for it.
    let (s, v) = json(&state, get("/v1/refine")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let models = v["capability"]["models"].as_array().unwrap();
    assert_eq!(models.len(), 1, "{v}");
    assert_eq!(models[0]["name"], "mine");
    assert_eq!(models[0]["run"], check::quick::tests::RUN);
    assert_eq!(models[0]["imgsz"], 384);
    assert_eq!(models[0]["recipe"], "rfdetr-nano");
    assert_eq!(v["capability"]["unusable"], serde_json::json!([]));
    // The preview takes the model; folds or epochs with it are a 400.
    let (s, v) = json(&state, get("/v1/refine/preview?model=mine")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["mode"], "model");
    assert_eq!(v["frames"], 4);
    assert_eq!(v["model"]["trained_on"], 2);
    assert_eq!(v["model"]["validated_on"], 1);
    assert_eq!(v["folds"], serde_json::json!([]));
    assert!(v["refused"].is_null(), "{v}");
    assert!(
        v["text"]
            .as_str()
            .unwrap()
            .contains("with mine: 4 frames it never saw"),
        "{v}"
    );
    for q in ["model=mine&folds=2", "model=mine&epochs=3"] {
        let (s, v) = json(&state, get(&format!("/v1/refine/preview?{q}"))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{q}: {v}");
    }
    let (s, v) = json(&state, get("/v1/refine/preview?model=nope")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert!(
        v["message"]
            .as_str()
            .unwrap()
            .contains("no configured model")
    );
    // Open suggestions on a frame it trained on are not this check's to replace; those on a
    // frame it never saw are, and the 409 counts them alone, in the model's words.
    let open = |rel: &str| {
        let p = Frame::resolve(&f.dataset, rel).unwrap().labels;
        let mut l = labels::read(&p).unwrap().unwrap();
        l.refine = vec![suggestion(
            Kind::Add,
            None,
            Some([200.0, 60.0, 260.0, 200.0]),
        )];
        labels::write(&p, &l).unwrap();
    };
    open(&f.rels["trained"][0]);
    open(&f.rels["new"][0]);
    let (s, v) = json(
        &state,
        post_json("/v1/refine/check", r#"{"model":"mine","folds":2}"#),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    let (s, v) = json(&state, post_json("/v1/refine/check", r#"{"model":"mine"}"#)).await;
    assert_eq!(s, StatusCode::CONFLICT, "{v}");
    assert_eq!(v["needs_confirm"], true);
    assert_eq!(
        (v["open_suggestions"].as_u64(), v["open_frames"].as_u64()),
        (Some(1), Some(1)),
        "{v}"
    );
    let m = v["message"].as_str().unwrap();
    assert!(
        m.starts_with(
            "Not queued: this check replaces the 1 open suggestion on 1 frame with what mine \
                 finds"
        ),
        "{m}"
    );
    // Confirmed, and with no GPU at all: planned with the registry's predictor and queued.
    let config = state.config_read().clone();
    let mut none = host();
    none.accelerator = None;
    none.cuda_options.clear();
    let seen = Mutex::new(Vec::new());
    let enqueue = |job: RefineJob, _: QueueRule<'_>| {
        assert!(job.predictor.is_some());
        assert!(job.train.is_none() && job.quick.is_some());
        seen.lock().unwrap().push(Task::title(&job));
        Ok(job.id.clone())
    };
    let req = RefineRequest {
        model: Some("mine".into()),
        ..RefineRequest::default()
    };
    let (_, title) = start_check(&config, req.clone(), true, &none, &[], None, &enqueue).unwrap();
    assert_eq!(
        title,
        "quick refine check with mine (4 frames it never saw, all reviewed frames)"
    );
    assert_eq!(seen.lock().unwrap().len(), 1);
    // A model without a training record is refused before anything is queued.
    std::fs::remove_file(f.root.join("models").join("mine.provenance.json")).unwrap();
    let e = start_check(&config, req, true, &none, &[], None, &never).unwrap_err();
    assert_eq!(e.status, StatusCode::BAD_REQUEST);
    assert!(
        e.message.contains("has no training record"),
        "{}",
        e.message
    );
    let (_, v) = json(&state, get("/v1/refine")).await;
    assert_eq!(v["capability"]["models"], serde_json::json!([]), "{v}");
}
