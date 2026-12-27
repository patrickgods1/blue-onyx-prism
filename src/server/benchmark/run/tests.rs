//! Tests of the benchmark's run endpoints ([`super`]): start and cancel, what else is busy, the
//! settings, the datasets and their images.

use super::named_folder;
use crate::benchmark::BenchmarkResults;
use crate::benchmark::images::{GroundTruth, SetKind};
use crate::benchmark::report::ImageSetInfo;
use crate::config::DatasetRef;
use std::path::PathBuf;

#[test]
fn a_held_out_set_is_found_by_its_name_only() {
    let mut r: BenchmarkResults = serde_json::from_str("{}").unwrap();
    let set = |id: &str, kind, dir: &str| ImageSetInfo {
        snapshot: None,
        labels_stale: None,
        id: id.into(),
        title: String::new(),
        kind,
        dir: Some(PathBuf::from(dir)),
        license: String::new(),
        attribution: String::new(),
        source: String::new(),
        ground_truth: GroundTruth::Yolo,
        scored_labels: None,
        images: Vec::new(),
    };
    r.image_sets = vec![
        set("heldout-a", SetKind::Dir, "/t/run/heldout/images"),
        set("plain", SetKind::Dir, "/t/flat"),
        set("coco-cctv", SetKind::Builtin, "/t/bench/coco"),
        set("dir:/x", SetKind::Dir, "/x"),
    ];
    assert_eq!(
        named_folder(&r, "heldout-a"),
        Some(DatasetRef::Dir {
            dir: PathBuf::from("/t/run/heldout"),
            gt: None,
            name: Some("heldout-a".into()),
        }),
        "the folder that holds images/"
    );
    assert!(matches!(
        named_folder(&r, "plain"),
        Some(DatasetRef::Dir { dir, .. }) if dir.as_path() == std::path::Path::new("/t/flat")
    ));
    assert_eq!(
        named_folder(&r, "coco-cctv"),
        None,
        "built-in: an id stays an id"
    );
    assert_eq!(named_folder(&r, "dir:/x"), None, "already a path");
    assert_eq!(named_folder(&r, "unknown"), None);
}

use super::super::tests::{call, get, post, state};
use super::*;
use crate::server::router;
use crate::training::task::TaskKind;
use std::time::Duration;
use tower::ServiceExt;
/// P12: with stored predictions that are there but do not load, the saved results keep their exact
/// advice, and the answer says why; without the file (older results) the grid is all there is.
#[tokio::test]
async fn damaged_predictions_leave_the_saved_advice_alone() {
    use crate::benchmark::report::test_support::{dev, scene, with_sweep};
    let st = state();
    let path = results_path(&st.config_path);
    let preds = crate::benchmark::search::preds_path(&st.config_path);
    let mut r = super::super::tests::profile_results(Default::default());
    let curve = [(0.95, true), (0.7, false), (0.6, true), (0.55, true)];
    r.models[0].devices = vec![with_sweep(dev("openvino:cpu", 20.0, scene()), 3, &curve)];
    r.models[0].finish();
    r.save(&path).unwrap();
    let before = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&preds, "{ broken").unwrap();
    let settings = || {
        post(
            "/v1/benchmark/settings",
            "dataset=sample&threshold_objective=f2",
        )
    };
    let (s, v) = call(&st, settings()).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["regraded"], false, "{v}");
    let said = v["message"].as_str().unwrap();
    assert!(said.contains("were not re-ranked"), "{said}");
    assert!(said.contains("stored predictions did not load"), "{said}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), before);
    std::fs::remove_file(&preds).unwrap();
    let (_, v) = call(&st, settings()).await;
    assert_eq!(v["regraded"], true, "{v}");
}

#[tokio::test]
async fn settings_save_accuracy_metric_and_objective() {
    let st = state();
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark/settings",
            "dataset=sample&accuracy_metric=roc_auc&threshold_objective=youden\
                 &low_priority=0&low_priority=1",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let last = st.config.changes(1).pop().expect("logged");
    assert_eq!(
        (last.source.as_str(), last.revision),
        ("benchmark settings", 2)
    );
    assert!(
        last.summary
            .contains("Benchmark accuracy metric \u{2192} roc_auc"),
        "{}",
        last.summary
    );
    let c = crate::config::Config::load(&st.config_path).unwrap();
    assert_eq!(
        c.benchmark.accuracy_metric,
        crate::benchmark::grade::AccuracyMetric::RocAuc
    );
    assert_eq!(
        c.benchmark.threshold_objective,
        crate::benchmark::threshold::Objective::Youden
    );
    assert!(
        c.benchmark.low_priority,
        "checked checkbox after the hidden 0"
    );
    let html = page_html(&st).await;
    assert!(html.contains(r#"id="o-low" checked>"#), "{html}");
    // Unchecked: only the hidden 0 is sent.
    let (s, v) = call(
        &st,
        post("/v1/benchmark/settings", "dataset=sample&low_priority=0"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let c = crate::config::Config::load(&st.config_path).unwrap();
    assert!(!c.benchmark.low_priority);
    let html = page_html(&st).await;
    assert!(html.contains(r#"id="o-low">"#), "{html}");
    let (s, _) = call(
        &st,
        post(
            "/v1/benchmark/settings",
            "dataset=sample&accuracy_metric=map",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn settings_add_folder_only_inside_the_browsable_folders() {
    let st = state();
    let root =
        crate::server::browse::plain(&st.config_path.parent().unwrap().canonicalize().unwrap());
    let r = root.clone();
    crate::server::save_config(&st, "test", move |c| {
        c.download_dir = Some(r);
        Ok(())
    })
    .unwrap();
    let enc = |p: &std::path::Path| crate::server::encode_uri_component(&p.display().to_string());
    let dirs = |st: &AppState| -> Vec<String> {
        crate::config::Config::load(&st.config_path)
            .unwrap()
            .benchmark
            .datasets
            .iter()
            .map(DatasetRef::label)
            .collect()
    };

    // Inside the data root: added under its canonical path (a relative path resolves
    // against the data root).
    let imgs = root.join("imgs");
    std::fs::create_dir_all(&imgs).unwrap();
    let (s, v) = call(
        &st,
        post("/v1/benchmark/settings", "dataset=sample&add_folder=imgs"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let want = format!("{}{}", images::DIR_PREFIX, imgs.display());
    assert!(dirs(&st).contains(&want), "{:?} lacks {want}", dirs(&st));

    // A file is not a folder.
    std::fs::write(root.join("f.jpg"), b"x").unwrap();
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark/settings",
            &format!("dataset=sample&add_folder={}", enc(&root.join("f.jpg"))),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert!(v["message"].as_str().unwrap().contains("Browse..."), "{v}");

    // Outside every root (Unix only: on Windows every drive is a root): refused, nothing
    // saved.
    #[cfg(unix)]
    {
        let outside = crate::test_dirs::TempDir::new("bench-out");
        let before = dirs(&st);
        let (s, v) = call(
            &st,
            post(
                "/v1/benchmark/settings",
                &format!("dataset=sample&add_folder=dir%3A{}", enc(&outside)),
            ),
        )
        .await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{v}");
        let m = v["message"].as_str().unwrap();
        assert!(
            m.contains("outside the browsable folders") && m.contains("Browse..."),
            "{m}"
        );
        assert_eq!(dirs(&st), before);
        // Start sends the typed folder as a `dir:` dataset: the same check.
        let (s, v) = call(
            &st,
            post("/v1/benchmark", &format!("dataset=dir%3A{}", enc(&outside))),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
        let m = v["message"].as_str().unwrap();
        assert!(m.contains("outside the browsable folders"), "{m}");
        assert!(!st.benchmark.is_running());
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Save `datasets` as the config's benchmark datasets (a test seed, not under test).
fn seed_datasets(st: &Arc<AppState>, datasets: Vec<DatasetRef>) {
    crate::server::save_config(st, "test", move |c| {
        c.benchmark.datasets = datasets;
        Ok(())
    })
    .unwrap();
}

/// The saved dataset labels, read back from the config file.
fn saved_labels(st: &AppState) -> Vec<String> {
    crate::config::Config::load(&st.config_path)
        .unwrap()
        .benchmark
        .datasets
        .iter()
        .map(DatasetRef::label)
        .collect()
}

/// `POST /v1/benchmark/datasets/remove` with `dataset` = `value`.
fn remove_req(value: &str) -> axum::http::Request<axum::body::Body> {
    post(
        "/v1/benchmark/datasets/remove",
        &format!("dataset={}", crate::server::encode_uri_component(value)),
    )
}

/// The `/benchmark/run` page body (status checked).
async fn page_html(st: &Arc<AppState>) -> String {
    let resp = router(st.clone())
        .oneshot(get("/benchmark/run"))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    String::from_utf8(
        axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap()
}

/// A folder dataset ref for `dir`, as the page saves it.
fn folder_ref(dir: &std::path::Path) -> DatasetRef {
    DatasetRef::Id(format!("{}{}", images::DIR_PREFIX, dir.display()))
}

#[tokio::test]
async fn remove_dataset_drops_the_only_saved_folder() {
    let st = state();
    let dir = st
        .config_path
        .parent()
        .unwrap()
        .join("bo_only_folder_marker");
    std::fs::create_dir_all(&dir).unwrap();
    let folder = folder_ref(&dir);
    seed_datasets(&st, vec![folder.clone()]);
    let html = page_html(&st).await;
    assert!(html.contains("bo_only_folder_marker"), "{html}");
    assert!(html.contains("data-remove-folder"), "{html}");
    // Off the list only (the folder stays): plain secondary, not red.
    assert!(
        html.contains("class=\"small secondary\" data-remove-folder=")
            && html.contains(">Remove from list</button>"),
        "{html}"
    );

    let (s, v) = call(&st, remove_req(&folder.label())).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["success"], true, "{v}");
    let m = v["message"].as_str().unwrap();
    assert!(
        m.contains("bo_only_folder_marker") && m.contains("tick one before starting a run"),
        "{m}"
    );
    let last = st.config.changes(1).pop().expect("logged");
    assert_eq!(last.source, "benchmark dataset removed");
    // Explicit empty list on disk: it must not fall back to the built-in sets.
    assert_eq!(saved_labels(&st), Vec::<String>::new());
    assert_eq!(saved_labels(&st), Vec::<String>::new(), "after a reload");
    assert!(st.config_read().benchmark.datasets.is_empty());
    // The page still renders and has no row for the folder.
    let html = page_html(&st).await;
    assert!(!html.contains("bo_only_folder_marker"), "{html}");
    assert!(!html.contains("data-remove-folder"), "{html}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn remove_dataset_drops_a_folder_that_is_gone_from_the_disk() {
    let st = state();
    let gone = st.config_path.parent().unwrap().join("bo_gone_folder");
    assert!(!gone.exists());
    let folder = folder_ref(&gone);
    seed_datasets(&st, vec![folder.clone()]);
    let html = page_html(&st).await;
    assert!(html.contains("folder not found"), "{html}");
    // The settings form cannot do this (it validates the folder); the dedicated route can.
    let (s, v) = call(&st, remove_req(&folder.label())).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(saved_labels(&st).is_empty());
    assert!(!page_html(&st).await.contains("bo_gone_folder"));
}

#[tokio::test]
async fn remove_dataset_keeps_the_other_datasets() {
    let st = state();
    let base = st.config_path.parent().unwrap();
    let (a, b) = (base.join("bo_keep_a"), base.join("bo_keep_b"));
    seed_datasets(
        &st,
        vec![
            DatasetRef::Id("coco-cctv".into()),
            folder_ref(&a),
            DatasetRef::Dir {
                dir: b.clone(),
                gt: None,
                name: Some("porch".into()),
            },
        ],
    );
    let (s, v) = call(&st, remove_req(&folder_ref(&a).label())).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(!v["message"].as_str().unwrap().contains("tick one"), "{v}");
    assert_eq!(saved_labels(&st), ["coco-cctv", "porch"]);
    // A named folder is removed by its label.
    let (s, v) = call(&st, remove_req("porch")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(saved_labels(&st), ["coco-cctv"]);
}

#[tokio::test]
async fn remove_dataset_refuses_built_in_and_unknown_values_without_writing() {
    let st = state();
    let dir = st.config_path.parent().unwrap().join("bo_refuse_folder");
    seed_datasets(
        &st,
        vec![DatasetRef::Id("coco-cctv".into()), folder_ref(&dir)],
    );
    let revision = || st.config.changes(1).pop().map(|c| c.revision);
    let (before, rev) = (saved_labels(&st), revision());
    for value in [
        "coco-cctv",
        "sample",
        "nope",
        "dir:/not/a/saved/folder",
        "bo_refuse_folder",
    ] {
        let (s, v) = call(&st, remove_req(value)).await;
        assert_eq!(s, StatusCode::NOT_FOUND, "{value}: {v}");
        assert_eq!(v["success"], false, "{value}: {v}");
        assert_eq!(saved_labels(&st), before, "{value}");
        assert_eq!(revision(), rev, "{value} must not write the config");
    }
    // No `dataset` field at all.
    let (s, v) = call(&st, post("/v1/benchmark/datasets/remove", "")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(saved_labels(&st), before);
    assert_eq!(revision(), rev);
}

#[tokio::test]
async fn start_with_no_saved_dataset_and_no_field_is_refused() {
    let st = state();
    seed_datasets(&st, Vec::new());
    let (s, v) = call(&st, post("/v1/benchmark", "model=ipcam-general")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert!(
        v["message"]
            .as_str()
            .unwrap()
            .contains("choose at least one dataset"),
        "{v}"
    );
    assert!(!st.benchmark.is_running());
}

#[tokio::test]
async fn start_status_busy_and_cancel() {
    let _queue = crate::server::train::runs::QUEUE_TEST_LOCK.lock().await;
    let st = state();
    let (s, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["state"], "idle");
    assert_eq!(v["running"], false);
    assert!(v["results"].is_null());
    assert_eq!(v["config"]["models"][0]["name"], "ipcam-general");
    assert_eq!(v["config"]["models"][1]["enabled"], false);

    // Bad input.
    let (s, v) = call(&st, post("/v1/benchmark", "repeat=0")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(v["message"].as_str().unwrap().contains("repeat"));
    let (s, v) = call(&st, post("/v1/benchmark", "dataset=nope")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(v["message"].as_str().unwrap().contains("valid ids"), "{v}");
    let (s, _) = call(
        &st,
        post("/v1/benchmark", "model=ipcam-general&device=vulkan"),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _) = call(&st, post("/v1/benchmark/cancel", "")).await;
    assert_eq!(s, StatusCode::CONFLICT);

    // A held run: a second start is refused with 409, cancel ends it.
    let mut req = RunRequest::defaults(&crate::config::BenchmarkConfig::default());
    req.models = vec!["ipcam-general".into()];
    req.low_priority = false;
    st.benchmark
        .start_job(req, |h| {
            while !h.is_cancelled() {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(crate::benchmark::Cancelled.into())
        })
        .unwrap();
    let (s, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(
        (s, v["running"].clone()),
        (StatusCode::OK, serde_json::json!(true))
    );
    let (s, v) = call(&st, post("/v1/benchmark", "model=ipcam-general")).await;
    assert_eq!(s, StatusCode::CONFLICT, "{v}");
    let (s, _) = call(&st, post("/v1/benchmark/cancel", "")).await;
    assert_eq!(s, StatusCode::OK);
    assert!(st.benchmark.wait_idle(Duration::from_secs(5)));
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(v["state"], "cancelled");

    // A real start: the model file is missing, so the run ends quickly without inference
    // and records why (or fails when no runtime can be initialized in this environment).
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark",
            "model=ipcam-general&device=openvino:cpu&repeat=1&warmup=0&low_priority=0",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::ACCEPTED, "{v}");
    // The poll that answers whatever the saved files are like.
    let told = v["message"].as_str().unwrap();
    assert!(told.contains("GET /v1/benchmark?only=run "), "{told}");
    assert!(st.benchmark.wait_idle(Duration::from_secs(60)));
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    match v["state"].as_str().unwrap() {
        "done" => {
            let err = v["run"]["models"][0]["error"].as_str().unwrap();
            assert!(err.contains("not found"), "{v}");
            // Saved, so the page shows it after a reload.
            assert_eq!(v["results"]["models"][0]["model"], "ipcam-general");
        }
        "failed" => assert!(v["run"]["error"].is_string(), "{v}"),
        other => panic!("unexpected state {other}: {v}"),
    }
}

/// G1: more than one GPU needs the confirmation, and the answer says what it risks; a device
/// of each runtime on the same card counts too. The refused run never starts.
#[tokio::test]
async fn several_gpus_need_a_confirmation() {
    let _queue = crate::server::train::runs::QUEUE_TEST_LOCK.lock().await;
    assert_eq!(
        gpu_devices(&[
            "openvino:cpu".into(),
            "ort:cuda:0".into(),
            "openvino:gpu.0".into()
        ]),
        ["ort:cuda:0", "openvino:gpu.0"]
    );
    assert!(gpu_devices(&["ort:cpu".into(), "openvino:cpu".into()]).is_empty());
    assert_eq!(gpu_devices(&["ort:coreml".into()]), ["ort:coreml"]);

    let st = state();
    let two = "model=ipcam-general&device=ort:directml:0&device=ort:directml:1\
                   &repeat=1&warmup=0&low_priority=0";
    let (s, v) = call(&st, post("/v1/benchmark", two)).await;
    assert_eq!(s, StatusCode::CONFLICT, "{v}");
    assert_eq!(v["success"], false);
    assert_eq!(v["confirm"], CONFIRM_GPUS);
    let m = v["message"].as_str().unwrap();
    assert!(m.contains("ort:directml:0, ort:directml:1"), "{m}");
    assert!(
        m.contains("has hung a machine") && m.contains("never found"),
        "{m}"
    );
    assert!(!st.benchmark.is_running());
    let (s, v) = call(
        &st,
        post("/v1/benchmark", &format!("{two}&{CONFIRM_GPUS}=0")),
    )
    .await;
    assert_eq!(s, StatusCode::CONFLICT, "{v}");

    // Neither device exists on the test machines' selection or loads: failed rows, no GPU
    // is touched.
    let (s, v) = call(
        &st,
        post("/v1/benchmark", &format!("{two}&{CONFIRM_GPUS}=1")),
    )
    .await;
    assert_eq!(s, StatusCode::ACCEPTED, "{v}");
    assert!(st.benchmark.wait_idle(Duration::from_secs(60)));
}

/// The running job of the queue is named; a queued one holds nothing yet.
#[test]
fn a_running_job_is_named() {
    use crate::training::dataset::SceneFilter;
    use crate::training::service::RunState;
    let run = |state| {
        let mut r = crate::server::train::runs::tests::record(
            "r",
            SceneFilter::default(),
            None,
            state,
            None,
        );
        r.name = "day-yolo26s".into();
        r
    };
    let task = |kind, state| TaskRecord {
        id: "t".into(),
        kind,
        title: "900 frames".into(),
        created: String::new(),
        state,
        stage: None,
        step: 0,
        steps: 1,
        percent: 0,
        detail: String::new(),
        log: vec![],
        summary: None,
        result: None,
        error: None,
        finished: None,
        after: None,
        uses: Vec::new(),
    };
    assert_eq!(running_job(&[], &[]), None);
    for state in [RunState::Queued, RunState::Done, RunState::Failed] {
        assert_eq!(
            running_job(&[run(state)], &[task(TaskKind::Import, state)]),
            None,
            "{state:?}"
        );
    }
    for state in [RunState::Running, RunState::Paused] {
        assert_eq!(
            running_job(&[run(state)], &[]).as_deref(),
            Some("Training run 'day-yolo26s'")
        );
    }
    for (kind, text) in [
        (TaskKind::Import, "Import '900 frames'"),
        (TaskKind::Autolabel, "Auto-label run '900 frames'"),
        (TaskKind::Overlaps, "Overlap check '900 frames'"),
        (TaskKind::Refine, "Refine check '900 frames'"),
    ] {
        assert_eq!(
            running_job(&[], &[task(kind, RunState::Running)]).as_deref(),
            Some(text)
        );
    }
}

/// A job on the real queue, through the real route: 409 with its name while it runs, and the
/// benchmark is free again when it ended.
#[tokio::test]
async fn a_running_queue_job_refuses_a_benchmark() {
    use crate::training::task::{Task, TaskContext, TaskOutcome, TaskReport};
    use std::sync::atomic::{AtomicBool, Ordering};
    /// Runs until its cancel flag is set; tells when it started.
    struct Waits(Arc<AtomicBool>, String);
    impl Task for Waits {
        fn id(&self) -> &str {
            &self.1
        }
        fn kind(&self) -> TaskKind {
            TaskKind::Overlaps
        }
        fn title(&self) -> String {
            "overlaps of the test".into()
        }
        fn steps(&self) -> usize {
            1
        }
        fn run(
            &self,
            _: TaskContext<'_>,
            _: &mut dyn FnMut(TaskReport<'_>),
            cancel: &AtomicBool,
        ) -> anyhow::Result<TaskOutcome> {
            self.0.store(true, Ordering::SeqCst);
            while !cancel.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(crate::resources::export::Cancelled.into())
        }
    }
    let _queue = crate::server::train::runs::QUEUE_TEST_LOCK.lock().await;
    // Its own data root: the queue keeps its records in the config's training folder.
    let st = crate::server::test_util::test_state();
    let shared: crate::server::Shared = st.clone().into();
    let svc = crate::server::train::runs::service(&shared);
    let started = Arc::new(AtomicBool::new(false));
    let id = uuid::Uuid::new_v4().simple().to_string();
    svc.enqueue_task(Box::new(Waits(started.clone(), id.clone())))
        .unwrap();
    for _ in 0..2000 {
        if started.load(Ordering::SeqCst) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(started.load(Ordering::SeqCst), "the job did not start");

    let (s, v) = call(&st, post("/v1/benchmark", "model=ipcam-general")).await;
    assert_eq!(s, StatusCode::CONFLICT, "{v}");
    let m = v["message"].as_str().unwrap();
    assert!(
        m.contains("Overlap check 'overlaps of the test' is running"),
        "{m}"
    );
    assert!(m.contains("Jobs tab"), "{m}");
    assert!(!st.benchmark.is_running());

    svc.cancel(&id);
    let done = svc.wait_task(&id, Duration::from_secs(30)).unwrap();
    assert!(!done.state.is_busy(), "{done:?}");
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark",
            "model=ipcam-general&device=openvino:cpu&repeat=1&warmup=0&low_priority=0",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::ACCEPTED, "{v}");
    assert!(st.benchmark.wait_idle(Duration::from_secs(60)));
}

#[tokio::test]
async fn image_file_serves_only_listed_images_from_a_cached_index() {
    let st = state();
    let cfg_path = st.config_path.clone();
    let dir = cfg_path.parent().unwrap().join("imgs");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.jpg"), b"jpeg bytes").unwrap();
    std::fs::write(dir.join("secret.jpg"), b"not listed").unwrap();
    let (mut results, _) = crate::benchmark::search::tests::fixture();
    results.image_sets[0].dir = Some(dir.clone());
    let path = results_path(&cfg_path);
    results.save(&path).unwrap();

    let (s, v) = call(&st, get("/v1/benchmark/image?set=night-set&file=a.jpg")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v, serde_json::Value::String("jpeg bytes".into()));
    for q in [
        "set=night-set&file=secret.jpg",
        "set=night-set&file=..%2Fimgs%2Fa.jpg",
        "set=pseudo-set&file=a.jpg",
    ] {
        let (s, _) = call(&st, get(&format!("/v1/benchmark/image?{q}"))).await;
        assert_eq!(s, StatusCode::NOT_FOUND, "{q}");
    }

    // The index is built once per results file version.
    let cache: &'static super::ImagePathsCache = Box::leak(Box::new(
        crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE),
    ));
    let a = image_paths_in(cache, &path).unwrap();
    assert_eq!(
        a.get(&("night-set".to_string(), "a.jpg".to_string())),
        Some(&dir.join("a.jpg"))
    );
    // No directory (pseudo-set): nothing servable.
    assert!(!a.keys().any(|(set, _)| set == "pseudo-set"));
    assert!(Arc::ptr_eq(&a, &image_paths_in(cache, &path).unwrap()));
    results.image_sets[0].images.truncate(1);
    results.save(&path).unwrap();
    let b = image_paths_in(cache, &path).unwrap();
    assert!(!Arc::ptr_eq(&a, &b));
    assert_eq!(b.len(), 1);
    assert_eq!(Arc::strong_count(&a), 1, "the old index was replaced");
    // Unread for the idle time: dropped (RA-098).
    assert!(!cache.sweep_at(std::time::Instant::now() + crate::benchmark::search::CACHE_IDLE));
    assert!(cache.is_empty());
    assert_eq!(Arc::strong_count(&b), 1);
}

/// N142: why the results do not load is the answer for their images too: kept for a damaged file
/// (every image of a run asks), not for one that cannot be read now, whose stamp stays the same.
#[test]
fn the_image_index_says_why_the_results_do_not_load() {
    let dir = crate::test_dirs::TempDir::new("image-index");
    let path = dir.join("benchmark.json");
    let cache: &'static super::ImagePathsCache = Box::leak(Box::new(
        crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE),
    ));
    std::fs::write(&path, "{ broken").unwrap();
    let why = image_paths_in(cache, &path).unwrap_err();
    assert!(why.contains("did not load"), "{why}");
    assert!(!cache.is_empty(), "read once");
    cache.clear();
    // A folder in the file's place cannot be read as a file, on every system.
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    let why = image_paths_in(cache, &path).unwrap_err();
    assert!(why.contains("cannot be read now"), "{why}");
    assert!(cache.is_empty(), "tried again next time");
}

/// N142: while the labels snapshot cannot be read, the index lacks the frames of "Your cameras", and
/// it is not kept; without them for a damaged snapshot it is.
#[test]
fn the_image_index_is_not_kept_while_the_labels_snapshot_cannot_be_read() {
    use crate::benchmark::cameras::{ID, snapshot};
    let dir = crate::test_dirs::TempDir::new("image-index-gt");
    let path = dir.join("benchmark.json");
    let gt = snapshot::path_beside(&path);
    let day = dir.join("day/front/2026-11-01");
    std::fs::create_dir_all(&day).unwrap();
    std::fs::write(day.join("a.jpg"), b"jpeg bytes").unwrap();
    let frame = "day.front.2026-11-01.a.jpg";
    let (mut results, _) = crate::benchmark::search::tests::fixture();
    results.image_sets.truncate(1);
    results.image_sets[0].dir = Some(dir.to_path_buf());
    let mut cams = results.image_sets[0].clone();
    cams.id = ID.into();
    cams.images.truncate(1);
    cams.images[0].file = frame.into();
    results.image_sets.push(cams);
    results.save(&path).unwrap();
    let cache: &'static super::ImagePathsCache = Box::leak(Box::new(
        crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE),
    ));
    let has = |set: &str, file: &str| {
        let paths = image_paths_in(cache, &path).unwrap();
        paths.contains_key(&(set.to_string(), file.to_string()))
    };

    // A folder in the file's place cannot be read as a file, on every system.
    std::fs::create_dir(&gt).unwrap();
    assert!(has("night-set", "a.jpg"), "the other sets are served");
    assert!(!has(ID, frame));
    assert!(cache.is_empty(), "tried again next time");

    std::fs::remove_dir(&gt).unwrap();
    std::fs::write(&gt, "{ broken").unwrap();
    assert!(!has(ID, frame));
    assert!(!cache.is_empty(), "read once");

    let snap = snapshot::GtSnapshot {
        version: snapshot::VERSION,
        set: ID.into(),
        dir: dir.to_path_buf(),
        created: "2026-11-02T00:00:00Z".into(),
        classes: Vec::new(),
        size_floor: None,
        frames: vec![snapshot::GtFrame {
            file: frame.into(),
            frame: "day/front/2026-11-01/a.jpg".into(),
            width: 640,
            height: 480,
            revision: String::new(),
            boxes: Vec::new(),
        }],
        reviewed: Default::default(),
    };
    snap.save(&gt).unwrap();
    assert!(has(ID, frame));
}
