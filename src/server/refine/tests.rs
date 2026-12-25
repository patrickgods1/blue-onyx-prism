//! Tests of the Refine tab ([`super`]): the page, `GET /v1/refine` and what drops the kept answers;
//! and the state, frames and requests its parts' tests share. `open`, `report`, `start` and the
//! cards have theirs beside them.

use super::*;
use crate::collect::labels::bulk::test_support::put_frame_at;
use crate::collect::labels::refine::{Answer, Kind, Suggestion};
use crate::collect::labels::{self, BoxState, Frame, LabelBox, Source, Status};
use crate::server::test_util::{call, get_text, test_state_with};
use crate::training::service::RunState;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use std::path::{Path, PathBuf};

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

/// A folder of its own for a test, removed when the test ends.
pub(super) fn scratch() -> PathBuf {
    crate::test_dirs::of_this_test("refine")
}

/// A state whose dataset, training and download folders are `dir`'s.
pub(super) fn state_in(dir: &Path) -> Arc<AppState> {
    state_with(dir, |_| {})
}

/// [`state_in`] whose classes are `classes`.
pub(super) fn state_of(dir: &Path, classes: &[&str]) -> Arc<AppState> {
    state_with(dir, |c| {
        c.collect.classes = classes.iter().map(|l| (*l).to_string()).collect();
    })
}

fn state_with(dir: &Path, edit: impl FnOnce(&mut Config)) -> Arc<AppState> {
    test_state_with(|c| {
        c.download_dir = Some(dir.to_path_buf());
        c.collect.dir = Some(dir.join("dataset"));
        c.training.dir = Some(dir.join("training"));
        edit(c);
    })
}

pub(super) async fn json(
    state: &Arc<AppState>,
    req: Request<Body>,
) -> (StatusCode, serde_json::Value) {
    let (s, _, b) = call(state, req).await;
    (
        s,
        serde_json::from_slice(&b).unwrap_or(serde_json::Value::Null),
    )
}

pub(super) fn get(uri: &str) -> Request<Body> {
    Request::get(uri).body(Body::empty()).unwrap()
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

pub(super) const CAR: [f32; 4] = [4.0, 4.0, 24.0, 20.0];
pub(super) const FAR: [f32; 4] = [40.0, 24.0, 60.0, 44.0];

pub(super) fn suggestion(
    kind: Kind,
    target: Option<[f32; 4]>,
    bbox: Option<[f32; 4]>,
) -> Suggestion {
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
pub(super) fn frame_with(dir: &Path, camera: &str, stem: &str, list: Vec<Suggestion>) -> String {
    let rel = put_frame_at(dir, camera, stem, (64, 48), None, vec![car(CAR)]);
    let path = Frame::resolve(dir, &rel).unwrap().labels;
    let mut f = labels::read(&path).unwrap().unwrap();
    f.status = Status::Reviewed;
    f.reviewed_at = Some("2026-10-22T00:00:00Z".into());
    f.refine = list;
    labels::write(&path, &f).unwrap();
    rel
}

pub(super) fn task(id: &str, state: RunState) -> TaskRecord {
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
        serde_json::json!({"add":0,"verify":0,"relabel":0,"tighten":0,"frames":0,"unreadable":0})
    );
    // RF-DETR L's weights are not here: the form's box starts unticked.
    assert_eq!(v["capability"]["tighten_default"], false);
    assert_eq!(v["limits"]["folds"], serde_json::json!([2, 8]));
    assert!(v["capability"]["can_check"].is_boolean());
    assert!(v["review_folder"].as_str().unwrap().ends_with("dataset"));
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
        serde_json::json!({
            "add": 1, "verify": 1, "relabel": 1, "tighten": 1, "frames": 2, "unreadable": 0
        }),
        "{v}"
    );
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

/// The model entry list of the Models tab never gets a fold model: nothing in this module
/// writes the config. Scans all of `mod.rs`, `open.rs`, `report.rs` and `start.rs` before their
/// `mod tests;` (their test-only helpers included).
#[test]
fn nothing_here_writes_the_config() {
    for (file, src) in [
        ("mod.rs", include_str!("mod.rs")),
        ("open.rs", include_str!("open.rs")),
        ("report.rs", include_str!("report.rs")),
        ("start.rs", include_str!("start.rs")),
    ] {
        let code = src.split("\nmod tests;").next().unwrap();
        for word in ["save_config", "ConfigStore", "config_store"] {
            assert!(!code.contains(word), "{file}: {word}");
        }
    }
}

/// The Jobs tab links a check to its own tab.
#[test]
fn a_check_belongs_to_this_tab() {
    assert_eq!(crate::server::train::task_tab(TaskKind::Refine), REFINE);
}
