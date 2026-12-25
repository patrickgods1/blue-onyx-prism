//! Tests of the Refine tab ([`super`]): the page, the reports, the counts of open suggestions, and
//! starting a check. The cards of the other files here have theirs beside them.

use super::super::test_util::{call, get_text, test_state_with};
use super::*;
use crate::collect::labels::bulk::test_support::put_frame_at;
use crate::collect::labels::refine::{Answer, Suggestion};
use crate::collect::labels::{self, BoxState, Frame, LabelBox, Source, Status};
use crate::training::refine::report::{Mode, REPORT_VERSION};
use axum::body::Body;
use axum::http::Request;
use axum::http::header;
use std::path::PathBuf;

/// QA-091: one call drops all four Refine caches (other tests may drop them too meanwhile,
/// so each count only has to have moved).
#[test]
fn label_files_changed_drops_every_refine_cache() {
    let counts = || {
        (
            OPEN.forgotten(),
            crate::server::refine::spots::CACHE.forgotten(),
            crate::server::refine::floor::CACHE.forgotten(),
            crate::server::refine::coverage::CACHE.forgotten(),
        )
    };
    let before = counts();
    label_files_changed();
    let after = counts();
    assert!(after.0 > before.0, "open counts");
    assert!(after.1 > before.1, "static spots");
    assert!(after.2 > before.2, "size floor");
    assert!(after.3 > before.3, "coverage");
}

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bo_refine_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A state whose dataset, training and download folders are `dir`'s.
fn state_in(dir: &Path) -> Arc<AppState> {
    let dir = dir.to_path_buf();
    test_state_with(move |c| {
        c.download_dir = Some(dir.clone());
        c.collect.dir = Some(dir.join("dataset"));
        c.training.dir = Some(dir.join("training"));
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

const CAR: [f32; 4] = [4.0, 4.0, 24.0, 20.0];
const FAR: [f32; 4] = [40.0, 24.0, 60.0, 44.0];

fn suggestion(kind: Kind, target: Option<[f32; 4]>, bbox: Option<[f32; 4]>) -> Suggestion {
    Suggestion {
        kind,
        target,
        target_label: target.map(|_| "car".into()),
        bbox,
        label: Some("car".into()),
        score: Some(0.7),
        why: "a fold model disagreed".into(),
        spot: None,
        answer: None,
        run: "r1".into(),
    }
}

/// A reviewed frame of `camera` with a car and `list` on it; its rel.
fn frame_with(dir: &Path, camera: &str, stem: &str, list: Vec<Suggestion>) -> String {
    let rel = put_frame_at(dir, camera, stem, (64, 48), None, vec![car(CAR)]);
    let path = Frame::resolve(dir, &rel).unwrap().labels;
    let mut f = labels::read(&path).unwrap().unwrap();
    f.status = Status::Reviewed;
    f.reviewed_at = Some("2026-10-22T00:00:00Z".into());
    f.refine = list;
    labels::write(&path, &f).unwrap();
    rel
}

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

fn task(id: &str, state: RunState) -> TaskRecord {
    TaskRecord {
        id: id.into(),
        kind: TaskKind::Refine,
        title: "Dataset check of all reviewed frames (4 folds)".into(),
        created: String::new(),
        state,
        stage: Some("fold 1".into()),
        step: 2,
        steps: 6,
        percent: 30,
        detail: "epoch 3 of 8".into(),
        log: vec![],
        summary: Some("0 suggestions".into()),
        result: None,
        error: None,
        finished: None,
        after: None,
        uses: Vec::new(),
    }
}

// ---- the page

#[tokio::test]
async fn the_page_renders_signed_in_and_sends_anonymous_browsers_to_sign_in() {
    let dir = scratch();
    let state = state_in(&dir);
    let (s, html) = get_text(&state, "/train/refine").await;
    assert_eq!(s, StatusCode::OK);
    for want in [
        "id=\"refine-form\"",
        "name=\"folds\" min=\"2\" max=\"8\" step=\"1\" value=\"4\"",
        "name=\"epochs\" min=\"1\" max=\"50\" step=\"1\" value=\"8\"",
        "id=\"refine-preview-btn\"",
        "id=\"refine-findings\"",
        "id=\"refine-coverage\"",
        "id=\"refine-thin-body\"",
        "<h3>Where the data is thin</h3>",
        "id=\"refine-statics\"",
        "id=\"refine-cap-form\"",
        "name=\"cap\" min=\"0\" max=\"100000\" step=\"1\"",
        "id=\"refine-spot-confirm\"",
        "id=\"refine-floor\"",
        "id=\"refine-floor-form\"",
        "name=\"px\" min=\"1\" max=\"64\"",
        "name=\"input\" min=\"64\" max=\"4096\" step=\"1\"",
        "id=\"refine-floor-preview\"",
        "id=\"refine-floor-off\"",
        "id=\"refine-small-confirm\"",
        "id=\"refine-floor-restore\"",
        "id=\"refine-ignore-form\"",
        "name=\"mode\" value=\"background\"",
        "name=\"mode\" value=\"drop-frame\"",
        "/static/train-refine.js?v=",
        // RF-DETR L's weights are not here: the box starts unticked and says it downloads them.
        "<input type=\"checkbox\" id=\"refine-tighten\" name=\"tighten\"> Propose better boxes \
             for loose labels</label>",
        "downloads RF-DETR L (0.14 GB) the first time",
        // The mode choice: the full check by default, the quick check's model select hidden,
        // folds and epochs the full check's only.
        "<input type=\"radio\" name=\"check_mode\" value=\"folds\" checked> Full check (fold \
             models, about an hour)</label>",
        "<input type=\"radio\" name=\"check_mode\" value=\"model\" id=\"refine-mode-model\"> \
             Quick check with a model you trained (only frames it never saw)</label>",
        "<div class=\"tr-field\" id=\"refine-model-field\" hidden>",
        "<select id=\"refine-model\" name=\"model\"></select>",
    ] {
        assert!(html.contains(want), "{want}");
    }
    assert_eq!(
        html.matches("data-full-only").count(),
        2,
        "folds and epochs"
    );
    let folds = html.find("id=\"refine-folds\"").unwrap();
    let wrapper = html[..folds].rfind("<div").unwrap();
    assert!(html[wrapper..folds].contains("data-full-only"));
    // The Static objects card sits between Findings and Coverage.
    let at = |id: &str| html.find(id).unwrap();
    assert!(
        at("id=\"refine-findings\"") < at("id=\"refine-statics\"")
            && at("id=\"refine-statics\"") < at("id=\"refine-floor\"")
            && at("id=\"refine-floor\"") < at("id=\"refine-coverage\""),
    );
    // No cards for what comes later.
    assert!(!html.contains("Tighten"));
    let anon = super::super::test_util::anonymous(get("/train/refine"));
    let (s, h, _) = call(&state, anon).await;
    assert!(
        s == StatusCode::SEE_OTHER || s == StatusCode::UNAUTHORIZED,
        "{s}"
    );
    if s == StatusCode::SEE_OTHER {
        assert!(
            h[header::LOCATION].to_str().unwrap().starts_with("/login")
                || h[header::LOCATION].to_str().unwrap().starts_with("/setup")
        );
    }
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

/// QA-131: the start's body is read by the shared reader ([`super::super::answer::json_body`]):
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

// ---- GET /v1/refine

#[tokio::test]
async fn without_a_report_the_answer_has_none_and_no_problem() {
    let dir = scratch();
    let state = state_in(&dir);
    let (s, v) = json(&state, get("/v1/refine")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["success"], true);
    assert!(
        v["report"].is_null() && v.get("report_problem").is_none(),
        "{v}"
    );
    assert_eq!(v["folder_missing"], false);
    assert_eq!(
        v["open"],
        serde_json::json!({"add":0,"verify":0,"relabel":0,"tighten":0,"frames":0})
    );
    // RF-DETR L's weights are not here: the form's box starts unticked.
    assert_eq!(v["capability"]["tighten_default"], false);
    assert_eq!(v["limits"]["folds"], serde_json::json!([2, 8]));
    assert!(v["capability"]["can_check"].is_boolean());
    assert!(v["review_folder"].as_str().unwrap().ends_with("dataset"));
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

/// The models list is kept a few seconds per config revision and training records, so the
/// Dataset and Refine tabs' loads do not read every record each time.
#[test]
fn the_models_list_is_kept_until_the_revision_or_a_record_changes() {
    let f = check::quick::tests::fixture("kept", false);
    let config = check::quick::tests::config(&f);
    // A long life: the test never depends on how fast it runs.
    const HOUR: Duration = Duration::from_secs(3600);
    let slot = Mutex::new(None);
    let (first, _) = quick_models(&slot, &config, 1, HOUR);
    assert_eq!(first.len(), 1);
    // The run folder goes: still the kept answer (within the few seconds) ...
    let run = f.root.join("training").join(check::quick::tests::RUN);
    let moved = f.root.join("moved-run");
    std::fs::rename(&run, &moved).unwrap();
    assert_eq!(quick_models(&slot, &config, 1, HOUR).0.len(), 1);
    // ... until the revision changes.
    let (ok, bad) = quick_models(&slot, &config, 2, HOUR);
    assert!(ok.is_empty() && bad.len() == 1, "{ok:?} {bad:?}");
    std::fs::rename(&moved, &run).unwrap();
    assert!(quick_models(&slot, &config, 2, HOUR).0.is_empty(), "kept");
    // A record removed is never served stale.
    std::fs::remove_file(f.root.join("models").join("mine.provenance.json")).unwrap();
    let (ok, bad) = quick_models(&slot, &config, 2, HOUR);
    assert!(ok.is_empty() && bad.is_empty());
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

#[tokio::test]
async fn open_suggestions_are_counted_per_kind_and_answered_or_stale_ones_are_not() {
    let dir = scratch();
    let state = state_in(&dir);
    let review = dir.join("dataset");
    let add = || suggestion(Kind::Add, None, Some(FAR));
    let verify = || suggestion(Kind::Verify, Some(CAR), None);
    let relabel = || {
        let mut s = suggestion(Kind::Relabel, Some(CAR), None);
        s.label = Some("dog".into());
        s
    };
    frame_with(&review, "patio", "a1", vec![add(), verify()]);
    frame_with(
        &review,
        "patio",
        "a2",
        vec![
            relabel(),
            suggestion(Kind::Tighten, Some(CAR), Some([5.0, 5.0, 23.0, 19.0])),
        ],
    );
    // Answered: not open.
    let mut done = add();
    done.answer = Some(Answer::Dismissed);
    frame_with(&review, "front", "b1", vec![done]);
    // Stale: its target box is not where the suggestion says.
    frame_with(
        &review,
        "front",
        "b2",
        vec![suggestion(Kind::Verify, Some([1.0, 1.0, 9.0, 9.0]), None)],
    );
    let (_, v) = json(&state, get("/v1/refine")).await;
    assert_eq!(
        v["open"],
        serde_json::json!({"add": 1, "verify": 1, "relabel": 1, "tighten": 1, "frames": 2}),
        "{v}"
    );
}

#[test]
fn counts_are_kept_until_the_queue_changes() {
    let dir = scratch();
    let review = dir.join("dataset");
    frame_with(
        &review,
        "patio",
        "a1",
        vec![suggestion(Kind::Add, None, Some(FAR))],
    );
    let classes = vec!["car".to_string()];
    let none: Vec<String> = Vec::new();
    // A store of its own: every label write in other tests clears the process's
    // (`label_files_changed`), which made the second read below walk again on main's macOS CI.
    let store = store();
    assert_eq!(open_counts_in(store, &review, &classes, &none, "").add, 1);
    // A second frame is not seen inside the 60 s with the same queue ...
    frame_with(
        &review,
        "patio",
        "a2",
        vec![suggestion(Kind::Add, None, Some(FAR))],
    );
    // ... and the process's caches dropped meanwhile do not touch this one ...
    label_files_changed();
    assert_eq!(open_counts_in(store, &review, &classes, &none, "").add, 1);
    // ... but a check starting or ending drops it.
    assert_eq!(
        open_counts_in(store, &review, &classes, &none, "t1:running").add,
        2
    );
}

/// A store of its own: the process's is shared by every test.
fn store() -> &'static OpenStore {
    Box::leak(Box::new(OpenStore::new()))
}

/// [`open_cached_in`] until it answers `want` (a walk on its own thread), at most a minute.
fn cached_until(
    store: &'static OpenStore,
    review: &Path,
    classes: &[String],
    stamp: &str,
    want: usize,
) -> Open {
    let until = Instant::now() + Duration::from_secs(60);
    loop {
        if let Some(o) =
            open_cached_in(store, review, classes, &[], stamp).filter(|o| o.add == want)
        {
            return o;
        }
        assert!(Instant::now() < until, "no count of {want} in 60 s");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// As if the strip's last walk of every key started `ago`.
fn started_ago(store: &OpenStore, ago: Duration) {
    for at in store.started.lock_recover().values_mut() {
        *at = Instant::now() - ago;
    }
}

/// As if every kept answer were `ago` old.
fn kept_ago(store: &OpenStore, ago: Duration) {
    for k in store.kept.lock_recover().values_mut() {
        k.at = Instant::now() - ago;
    }
}

/// A hand-edited `PERSON` in `hidden_classes`: the Train area's strip
/// ([`crate::server::train::summary_of`]) asks for the count under the same key as the
/// Refine tab, which keeps it in the class list's spelling ([`review_ctx`]), so the strip
/// answers the tab's count with no walk of its own.
#[tokio::test]
async fn the_strip_finds_the_tabs_count_under_a_hand_edited_hidden_spelling() {
    let dir = scratch();
    let review = dir.join("dataset");
    frame_with(
        &review,
        "patio",
        "h1",
        vec![suggestion(Kind::Add, None, Some(FAR))],
    );
    let d = dir.clone();
    let state = test_state_with(move |c| {
        c.download_dir = Some(d.clone());
        c.collect.dir = Some(d.join("dataset"));
        c.training.dir = Some(d.join("training"));
        c.collect.classes = vec!["car".into(), "person".into()];
        c.collect.hidden_classes = vec!["PERSON".into()];
    });
    let classes = vec!["car".to_string(), "person".to_string()];
    let key = |hidden: &str| wanted_key(&review, &classes, &[hidden.to_string()]);
    for attempt in 0..5 {
        let (s, v) = json(&state, get("/v1/refine")).await;
        assert_eq!(
            (s, v["open"]["add"].as_u64()),
            (StatusCode::OK, Some(1)),
            "{v}"
        );
        let (strip, _) = crate::server::train::summary_of(&state, Duration::ZERO, Duration::ZERO);
        if let Some(open) = strip.open_relabel_add {
            assert_eq!(open, (0, 1));
            return;
        }
        // Another test dropped the process's counts between the two reads: the strip started
        // a walk of its own, which must be of the tab's key.
        let started = OPEN.started.lock_recover();
        assert!(started.contains_key(&key("person")), "attempt {attempt}");
        assert!(!started.contains_key(&key("PERSON")), "attempt {attempt}");
    }
    panic!("the strip never found the tab's count");
}

/// The strip's read never waits: nothing before the first walk, then the kept answer, nothing
/// once the queue's checks changed while the next walk runs on its own thread.
#[test]
fn the_cached_counts_never_wait_and_a_changed_queue_starts_a_walk() {
    let store = store();
    let dir = scratch();
    let review = dir.join("dataset");
    frame_with(
        &review,
        "patio",
        "c1",
        vec![suggestion(Kind::Add, None, Some(FAR))],
    );
    let classes = vec!["car".to_string()];
    let first = open_cached_in(store, &review, &classes, &[], "").map(|o| o.add);
    assert!(matches!(first, Some(1) | None), "{first:?}");
    assert_eq!(cached_until(store, &review, &classes, "", 1).frames, 1);
    frame_with(
        &review,
        "patio",
        "c2",
        vec![suggestion(Kind::Add, None, Some(FAR))],
    );
    // Fresh: the kept answer, no walk.
    let fresh = open_cached_in(store, &review, &classes, &[], "").map(|o| o.add);
    assert_eq!(fresh, Some(1));
    // A check started: no number, and a walk once the last one is a minute old.
    started_ago(store, STRIP_WALK_EVERY);
    let stale = open_cached_in(store, &review, &classes, &[], "t1:running").map(|o| o.add);
    assert_eq!(stale, None, "the count of the queue before");
    assert_eq!(
        cached_until(store, &review, &classes, "t1:running", 2).add,
        2
    );
    // Many readers at once: none waits for a walk, and the one walk they start answers.
    started_ago(store, STRIP_WALK_EVERY);
    let walks = store.walks.load(Ordering::SeqCst);
    let readers: Vec<_> = (0..8)
        .map(|_| {
            let (review, classes) = (review.clone(), classes.clone());
            std::thread::spawn(move || open_cached_in(store, &review, &classes, &[], "t1:done"))
        })
        .collect();
    for r in readers {
        let got = r.join().unwrap().map(|o| o.add);
        assert!(matches!(got, Some(2) | None), "{got:?}");
    }
    assert_eq!(cached_until(store, &review, &classes, "t1:done", 2).add, 2);
    assert_eq!(store.walks.load(Ordering::SeqCst), walks + 1, "one walk");
}

/// The strip polls every 30 s on every Train tab: a kept count of the same queue answers it
/// with no walk up to [`STRIP_OPEN_TTL`] old, and the strip starts at most one walk a minute.
#[test]
fn the_strip_walks_only_for_a_count_past_its_age_and_at_most_once_a_minute() {
    let store = store();
    let dir = scratch();
    let review = dir.join("dataset");
    frame_with(
        &review,
        "patio",
        "d1",
        vec![suggestion(Kind::Add, None, Some(FAR))],
    );
    let classes = vec!["car".to_string()];
    assert_eq!(open_counts_in(store, &review, &classes, &[], "").add, 1);
    assert_eq!(store.walks.load(Ordering::SeqCst), 1);
    // Past the Refine tab's minute, inside the strip's age: the count, no walk.
    kept_ago(store, STRIP_OPEN_TTL - Duration::from_secs(30));
    for _ in 0..3 {
        let got = open_cached_in(store, &review, &classes, &[], "").map(|o| o.add);
        assert_eq!(got, Some(1));
    }
    assert!(store.started.lock_recover().is_empty(), "no walk started");
    assert!(store.refreshing.lock_recover().is_empty());
    assert_eq!(store.walks.load(Ordering::SeqCst), 1);
    // Past it: the old count while one walk runs.
    kept_ago(store, STRIP_OPEN_TTL);
    let old = open_cached_in(store, &review, &classes, &[], "").map(|o| o.add);
    assert_eq!(old, Some(1));
    let until = Instant::now() + Duration::from_secs(60);
    while store.walks.load(Ordering::SeqCst) < 2 || !store.refreshing.lock_recover().is_empty() {
        assert!(Instant::now() < until, "no walk in 60 s");
        std::thread::sleep(Duration::from_millis(20));
    }
    // Dropped (a save answered a suggestion): nothing, and no second walk inside the minute.
    store.forget();
    for _ in 0..3 {
        assert_eq!(open_cached_in(store, &review, &classes, &[], ""), None);
    }
    assert!(store.refreshing.lock_recover().is_empty());
    assert_eq!(store.walks.load(Ordering::SeqCst), 2);
    // A minute on, the next read starts one.
    started_ago(store, STRIP_WALK_EVERY);
    assert_eq!(cached_until(store, &review, &classes, "", 1).add, 1);
    assert_eq!(store.walks.load(Ordering::SeqCst), 3);
}

/// A walk that began before a drop keeps its answer to itself: it may have read a frame
/// before the save that caused the drop.
#[test]
fn a_walk_from_before_a_drop_is_not_kept() {
    let store = store();
    let review = scratch().join("dataset");
    let classes = vec!["car".to_string()];
    let mid_walk = || {
        store.forget();
        Open {
            add: 5,
            ..Open::default()
        }
    };
    assert_eq!(
        open_counts_with(store, &review, &classes, &[], "", mid_walk).add,
        5
    );
    assert!(store.kept.lock_recover().is_empty(), "not kept");
    let walk = || Open {
        add: 7,
        ..Open::default()
    };
    assert_eq!(
        open_counts_with(store, &review, &classes, &[], "", walk).add,
        7
    );
    assert_eq!(
        open_counts_in(store, &review, &classes, &[], "").add,
        7,
        "kept"
    );
}

/// A save changes the open count only when the file held, or holds, an unanswered suggestion.
#[test]
fn a_save_drops_the_count_only_around_unanswered_suggestions() {
    let open = || suggestion(Kind::Add, None, Some(FAR));
    let answered = || {
        let mut s = open();
        s.answer = Some(Answer::Dismissed);
        s
    };
    let file = |list: Vec<Suggestion>| LabelFile {
        refine: list,
        ..LabelFile::default()
    };
    let (none, done, live) = (file(vec![]), file(vec![answered()]), file(vec![open()]));
    assert!(!save_changes_open(None, &none));
    assert!(!save_changes_open(Some(&none), &none));
    assert!(!save_changes_open(Some(&done), &done), "all answered");
    assert!(save_changes_open(Some(&live), &done), "answered now");
    assert!(save_changes_open(Some(&live), &live), "a box moved");
    assert!(save_changes_open(Some(&none), &live));
    assert!(save_changes_open(None, &live));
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

#[tokio::test]
async fn an_unavailable_review_folder_is_said_and_nothing_is_counted() {
    let dir = scratch();
    let d = dir.clone();
    let state = test_state_with(move |c| {
        c.download_dir = Some(d.clone());
        c.collect.review_dir = Some(d.join("unplugged"));
        c.training.dir = Some(d.join("training"));
    });
    let (s, v) = json(&state, get("/v1/refine")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["folder_missing"], true, "{v}");
    assert!(v["message"].as_str().unwrap().contains("not available"));
    assert!(v["open"].is_null() && v["report"].is_null());
}

#[test]
fn the_job_row_is_the_jobs_list_line_and_a_finished_check_is_last() {
    let tasks = [
        task("old", RunState::Failed),
        task("now", RunState::Running),
    ];
    let v = job_of(&[], &tasks, &|_| None).unwrap();
    assert_eq!(v["id"], "now");
    assert_eq!(v["state"], "running");
    assert_eq!(v["link"], "/train/refine#job-now");
    assert_eq!(v["kind"], "Refine check");
    assert_eq!(v["percent"], 30);
    assert!(job_of(&[], &tasks[..1], &|_| None).is_none());
    let last = last_of(&tasks[..1]).unwrap();
    assert_eq!(
        (last["id"].as_str(), last["state"].as_str()),
        (Some("old"), Some("failed"))
    );
    assert!(last_of(&tasks[1..]).is_none());
    assert_ne!(queue_stamp(&tasks[..1]), queue_stamp(&tasks));
    let mut other = task("x", RunState::Running);
    other.kind = TaskKind::Autolabel;
    assert!(job_of(&[], &[other], &|_| None).is_none());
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
    let form = super::super::test_util::post_form("/v1/refine/check", "folds=4", false);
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
    let anon = super::super::test_util::anonymous(post_json("/v1/refine/check", "{}"));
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

/// The model entry list of the Models tab never gets a fold model: nothing in this module
/// writes the config. Scans all of `mod.rs` before its `mod tests;` (its test-only helpers
/// included).
#[test]
fn nothing_here_writes_the_config() {
    let src = include_str!("mod.rs");
    let code = src.split("\nmod tests;").next().unwrap();
    for word in ["save_config", "ConfigStore", "config_store"] {
        assert!(!code.contains(word), "{word}");
    }
}

/// The Jobs tab links a check to its own tab.
#[test]
fn a_check_belongs_to_this_tab() {
    assert_eq!(crate::server::train::task_tab(TaskKind::Refine), REFINE);
}
