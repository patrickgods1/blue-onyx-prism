//! Tests of the Benchmark page and its status ([`super`]): the steps, what the form starts on and
//! the ranks. The routes of each part have theirs beside it.

use super::super::router;
use super::*;
use crate::config::ModelConfig;
use crate::metrics::{Metrics, ModelMetrics};
use crate::registry::{ModelRegistry, RuntimeInfo};
use crate::worker::WorkerHandle;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use tower::ServiceExt;

/// QA-095: a model moving to another device or running threshold, with no file or config
/// revision change, changes the Home / Stats ranks' cache key (they stayed stale before).
#[test]
fn model_ranks_key_follows_the_running_device_and_threshold() {
    let st = state();
    let path = results_path(&st.config_path);
    let stamp = (None, 0);
    let first = ranks_key(&st, &path, stamp);
    assert_eq!(ranks_key(&st, &path, stamp), first, "nothing changed");
    let w = st.registry.workers()[0].clone();
    *w.device.write().unwrap() = Some(crate::backend::DeviceInfo {
        spec: "openvino:cpu".into(),
        ..crate::backend::DeviceInfo::default()
    });
    let on_cpu = ranks_key(&st, &path, stamp);
    assert_ne!(on_cpu, first, "a device fallback");
    let mut m = ModelConfig::default();
    m.device_thresholds.insert("openvino:cpu".into(), 0.3);
    w.set_live(crate::worker::LiveSettings::for_model(
        &Config::default(),
        &m,
    ));
    assert_ne!(
        ranks_key(&st, &path, stamp),
        on_cpu,
        "a new running threshold"
    );
}

pub(super) fn state() -> Arc<AppState> {
    let dir = crate::test_dirs::of_this_test("bench");
    let metrics = Metrics::new("0.0.0");
    let mm = Arc::new(ModelMetrics::new("ipcam-general", "CPU", ""));
    let workers = vec![WorkerHandle::failed(
        "ipcam-general",
        "model file not found",
        mm,
    )];
    let info = RuntimeInfo {
        openvino_version: "2026.0.0-test".into(),
        available_devices: vec!["CPU".into()],
        has_gpu: false,
    };
    let registry = ModelRegistry::from_handles(workers, Some(0), info);
    let config = Config {
        models: ["ipcam-general", "dfine-s"]
            .iter()
            .map(|n| ModelConfig {
                name: Some(n.to_string()),
                path: dir.join(format!("{n}.onnx")),
                enabled: *n == "ipcam-general",
                ..Default::default()
            })
            .collect(),
        // The data root in the temp folder: the signed-in test user lives there.
        download_dir: Some(dir.clone()),
        ..Default::default()
    };
    Arc::new(AppState::new(
        Arc::new(registry),
        Arc::new(metrics),
        config,
        dir.join("cfg.json"),
    ))
}

/// Saved results for the profile tests: `ipcam-general` (configured, enabled) ran on
/// openvino:cpu (best 0.40, recommended), ort:cpu (best 0.33) and openvino:gpu (failed);
/// `dfine-s` (configured, disabled) on ort:coreml (best 0.30); `removed` (not configured)
/// on ort:cpu (0.25). `hardware` is where they were measured.
pub(super) fn profile_results(
    hardware: crate::benchmark::report::HardwareSummary,
) -> BenchmarkResults {
    use crate::benchmark::report::test_support::{dev, failed, model, scene};
    use crate::benchmark::threshold::{DevicePick, test_advice};
    let mk = |name: &str, devs: Vec<crate::benchmark::DeviceResult>, picks: &[(&str, f32)]| {
        let mut m = model(devs, None);
        m.model = name.into();
        let mut a = test_advice(picks[0].1);
        a.device = picks[0].0.into();
        a.by_device = picks
            .iter()
            .map(|(d, t)| DevicePick {
                device: d.to_string(),
                best: a.best.clone().map(|mut b| {
                    b.threshold = *t;
                    b
                }),
            })
            .collect();
        m.threshold = Some(a);
        m
    };
    BenchmarkResults::new(
        hardware,
        Default::default(),
        vec![
            mk(
                "ipcam-general",
                vec![
                    dev("openvino:cpu", 20.0, scene()),
                    dev("ort:cpu", 30.0, scene()),
                    failed("openvino:gpu"),
                ],
                &[("openvino:cpu", 0.4), ("ort:cpu", 0.33)],
            ),
            mk(
                "dfine-s",
                vec![dev("ort:coreml", 15.0, scene())],
                &[("ort:coreml", 0.3)],
            ),
            mk(
                "removed",
                vec![dev("ort:cpu", 25.0, scene())],
                &[("ort:cpu", 0.25)],
            ),
        ],
    )
}

/// `pairs` urlencoded (the `undo` list of an apply answer posted back).
pub(super) fn form_body(pairs: &serde_json::Value) -> String {
    let enc = crate::server::form::encode_uri_component;
    pairs
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            format!(
                "{}={}",
                enc(p[0].as_str().unwrap()),
                enc(p[1].as_str().unwrap())
            )
        })
        .collect::<Vec<_>>()
        .join("&")
}

pub(super) async fn call(
    state: &Arc<AppState>,
    req: Request<Body>,
) -> (StatusCode, serde_json::Value) {
    let resp = router(state.clone()).oneshot(local(req)).await.unwrap();
    let status = resp.status();
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let v = serde_json::from_slice(&body)
        .unwrap_or_else(|_| serde_json::Value::String(String::from_utf8_lossy(&body).into()));
    (status, v)
}

/// Requests come from this machine (the admin routes refuse remote clients).
pub(super) fn local(req: Request<Body>) -> Request<Body> {
    crate::server::test_util::from_peer(req, "127.0.0.1:50000")
}

pub(super) fn post(uri: &str, body: &str) -> Request<Body> {
    local(
        Request::post(uri)
            .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
}

pub(super) fn get(uri: &str) -> Request<Body> {
    local(Request::get(uri).body(Body::empty()).unwrap())
}

#[tokio::test]
async fn benchmark_goes_to_the_step_with_something_to_show() {
    use axum::http::header::LOCATION;
    let st = state();
    let to = |r: &Response| r.headers()[LOCATION].to_str().unwrap().to_string();
    let r = router(st.clone()).oneshot(get("/benchmark")).await.unwrap();
    assert_eq!(r.status(), StatusCode::TEMPORARY_REDIRECT);
    assert_eq!(to(&r), "/benchmark/run", "no results yet");
    profile_results(Default::default())
        .save(&results_path(&st.config_path))
        .unwrap();
    let r = router(st.clone()).oneshot(get("/benchmark")).await.unwrap();
    assert_eq!(to(&r), "/benchmark/compare");
    let r = router(st.clone())
        .oneshot(get("/benchmark?goal=f2&set=cameras"))
        .await
        .unwrap();
    assert_eq!(
        to(&r),
        "/benchmark/compare?goal=f2&set=cameras",
        "the query is kept"
    );
}

/// Every step: the shell (title, goal chip, stepper with the step current and Run ticked
/// once results exist, History / Images), the Goal dialog, and its scripts (CSP: no inline
/// scripts; bench-core.js first).
#[tokio::test]
async fn every_step_has_the_shell_and_its_scripts() {
    let st = state();
    let steps = [
        ("run", "bench-run.js"),
        ("compare", "bench-compare.js"),
        ("tune", "bench-tune.js"),
        ("history", "bench-history.js"),
        ("images", "bench-images.js"),
    ];
    for with_results in [false, true] {
        if with_results {
            profile_results(Default::default())
                .save(&results_path(&st.config_path))
                .unwrap();
        }
        for (step, script) in steps {
            let (s, html) =
                crate::server::test_util::get_text(&st, &format!("/benchmark/{step}")).await;
            assert_eq!(s, StatusCode::OK, "{step}");
            assert!(
                html.contains("<a href=\"/benchmark\" aria-current=\"page\">"),
                "{step}"
            );
            assert!(html.contains("<h1>Benchmark</h1>"), "{step}");
            assert!(html.contains("id=\"goal-chip\""), "{step}");
            assert!(
                html.contains("<b id=\"goal-chip-v\">F1</b>"),
                "{step}: the saved goal"
            );
            assert!(
                html.contains("<dialog class=\"bn-dialog\" id=\"goal-dlg\""),
                "{step}"
            );
            assert_eq!(
                html.matches("aria-current=\"step\"").count()
                    + html
                        .matches("data-step=\"history\" aria-current=\"page\"")
                        .count()
                    + html
                        .matches("data-step=\"images\" aria-current=\"page\"")
                        .count(),
                1,
                "{step}: one current step"
            );
            assert!(
                html.contains(&format!("data-step=\"{step}\" aria-current=")),
                "{step}: current"
            );
            let ticked = html.contains("class=\"bn-step done\"");
            assert_eq!(
                ticked,
                with_results && step != "run",
                "{step}: the Run tick"
            );
            let core = html.find("/static/bench-core.js?v=").expect(step);
            let shell = html.find("/static/bench-shell.js?v=").expect(step);
            let page = html.find(&format!("/static/{script}?v=")).expect(script);
            assert!(core < shell && shell < page, "{step}: script order");
            assert!(
                super::super::pages::static_file(script).is_some(),
                "{script}"
            );
        }
    }
    // The empty states point at Run.
    let (_, html) = crate::server::test_util::get_text(&state(), "/benchmark/compare").await;
    assert!(
        html.contains("id=\"cmp-empty\" class=\"bn-empty\">"),
        "{html}"
    );
    assert!(html.contains("id=\"cmp-body\" hidden"), "{html}");
    // The pages ask the evaluation endpoints, the shell polls the run.
    let js = |n: &str| super::super::pages::static_file(n).unwrap();
    assert!(js("bench-compare.js").contains("\"/v1/benchmark/compare\""));
    assert!(js("bench-tune.js").contains("\"/v1/benchmark/tune\""));
    assert!(js("bench-tune.js").contains("\"/v1/benchmark/tune/images\""));
    assert!(js("bench-tune.js").contains("\"/v1/benchmark/apply-profiles\""));
    assert!(js("bench-shell.js").contains("\"/v1/benchmark/goal\""));
    assert!(js("bench-shell.js").contains("\"/v1/benchmark/rescore\""));
    assert!(js("bench-history.js").contains("\"/v1/benchmark/history\""));
    assert!(js("bench-images.js").contains("/v1/benchmark/tune/images?"));
}

#[tokio::test]
async fn the_run_step_lists_images_models_and_devices() {
    let st = state();
    let (s, html) = crate::server::test_util::get_text(&st, "/benchmark/run").await;
    assert_eq!(s, StatusCode::OK);
    assert!(
        html.contains("name=\"model\" value=\"ipcam-general\""),
        "{html}"
    );
    // Files are missing: listed but not checked.
    assert!(!html.contains("value=\"ipcam-general\" data-timing=\"{}\" checked"));
    assert!(
        html.contains("name=\"device\" value=\"openvino:cpu\" checked"),
        "{html}"
    );
    assert!(
        html.contains("data-cpu=\"1\""),
        "the CPU reference is marked"
    );
    // ONNX Runtime is not in this probe: listed, disabled.
    assert!(
        html.contains("name=\"device\" value=\"ort:cpu\" disabled"),
        "{html}"
    );
    // Your cameras first; the configured datasets are checked; built-in sets offer a download.
    let cams = html.find("value=\"cameras\"").expect("Your cameras");
    let coco = html
        .find("name=\"dataset\" value=\"coco-cctv\"")
        .expect("coco");
    assert!(cams < coco, "Your cameras first");
    assert!(
        html.contains("name=\"dataset\" value=\"coco-cctv\" data-images=\""),
        "{html}"
    );
    assert!(html.contains("data-download=\"bench:coco-cctv\""));
    assert!(html.contains("name=\"dataset\" value=\"sample\" data-images=\"1\">"));
    assert!(html.contains("same CPU/GPU"));
    assert!(html.contains("id=\"o-served\""), "As served");
    // The burst test: off by default, its load from `benchmark.burst` in the ranges.
    assert!(
        html.contains("<input type=\"checkbox\" id=\"o-burst\"> "),
        "unticked by default: {html}"
    );
    assert!(html.contains("id=\"o-burst-fields\" disabled"), "{html}");
    assert!(
        html.contains(
            "id=\"o-burst-cameras\" min=\"1\" max=\"32\" inputmode=\"numeric\" value=\"8\""
        ),
        "{html}"
    );
    assert!(html.contains("id=\"o-burst-images\" min=\"1\" max=\"20\""));
    assert!(html.contains("id=\"o-burst-interval\" min=\"50\" max=\"5000\""));
    assert!(
        html.contains("id=\"gpu-confirm\""),
        "the in-page GPU confirmation"
    );
    assert_eq!(html.matches("<dialog id=\"browse-dialog\">").count(), 1);
    let js = super::super::pages::static_file("bench-run.js").unwrap();
    for needle in [
        "\"/v1/benchmark\"",
        "\"/v1/benchmark/settings\"",
        "BC.cpuReference",
        "BC.estimate",
        "BC.comboStates",
        "BC.burstSeconds",
        "\"burst_cameras\"",
        "\"burst_images\"",
        "\"burst_interval_ms\"",
    ] {
        assert!(js.contains(needle), "{needle}");
    }
}

#[tokio::test]
async fn saved_devices_that_cannot_run_here_are_not_ticked() {
    let st = state();
    let ticked = |html: &str, spec: &str| html.contains(&format!("value=\"{spec}\" checked"));
    // (the device boxes carry no data-timing: `value` is followed by `checked` directly)
    // Only a vanished iGPU saved: the device the model runs on is ticked instead of none.
    st.config
        .update("test", |c| {
            c.benchmark.devices = vec!["openvino:gpu.0".into()];
            Ok(())
        })
        .unwrap();
    let (_, html) = crate::server::test_util::get_text(&st, "/benchmark/run").await;
    assert!(ticked(&html, "openvino:cpu"), "{html}");
    assert!(!html.contains("value=\"openvino:gpu.0\""), "{html}");
    // Every saved one unavailable (ORT is not in this probe): the same, and a disabled box
    // is never ticked.
    st.config
        .update("test", |c| {
            c.benchmark.devices = vec!["openvino:gpu.0".into(), "ort:cpu".into()];
            Ok(())
        })
        .unwrap();
    let (_, html) = crate::server::test_util::get_text(&st, "/benchmark/run").await;
    assert!(ticked(&html, "openvino:cpu"), "{html}");
    assert!(!ticked(&html, "ort:cpu"), "{html}");
    let js = super::super::pages::static_file("bench-run.js").expect("bench-run.js");
    assert!(js.contains("Tick at least one device"));
}

fn gpu_box() -> DevicesSnapshot {
    use crate::backend::detect::{GpuAdapter, GpuVendor};
    use crate::backend::select::{RuntimeProbe, select};
    let adapter = |index, vendor, name: &str, discrete| GpuAdapter {
        vendor,
        name: name.into(),
        vram_mb: if discrete { 8192 } else { 0 },
        index,
        discrete,
        cuda: None,
    };
    let hardware = crate::backend::HardwareInfo::new(
        "linux",
        "x86_64",
        vec![
            adapter(0, GpuVendor::Intel, "UHD 630", false),
            adapter(1, GpuVendor::Intel, "Arc A770", true),
        ],
    );
    let names: Vec<String> = ["CPU", "GPU.0", "GPU.1"].map(String::from).to_vec();
    let probe = RuntimeProbe::openvino_only(&names);
    let selection = select(&hardware, &probe, true);
    DevicesSnapshot {
        hardware,
        selection,
        probe,
        openvino_version: "test".into(),
        openvino_devices: names,
        onnxruntime: None,
    }
}

/// G1: with nothing saved the form ticks the devices the models run on, not the machine's
/// every device; a saved choice wins; with neither, one device.
#[test]
fn the_form_starts_on_the_devices_in_use() {
    let snap = gpu_box();
    let ticked = |c: &Config, in_use: &[&str]| -> Vec<String> {
        let in_use: Vec<String> = in_use.iter().map(|s| s.to_string()).collect();
        super::pages::device_rows(&snap, c, &in_use)
            .into_iter()
            .filter(|r| r.checked)
            .map(|r| r.spec)
            .collect()
    };
    let mut c = Config::default();
    let runnable = super::pages::device_rows(&snap, &c, &[])
        .iter()
        .filter(|r| r.runnable)
        .count();
    assert!(runnable >= 3, "the fixture has several devices");

    assert_eq!(ticked(&c, &["openvino:gpu.1"]), ["openvino:gpu.1"]);
    // Spelled as the config may spell it.
    assert_eq!(ticked(&c, &["GPU.1", "openvino:gpu.1"]).len(), 1);
    assert_eq!(
        ticked(&c, &["openvino:gpu.0", "openvino:cpu"]).len(),
        2,
        "two models on two devices"
    );
    assert_eq!(ticked(&c, &["ort:coreml"]).len(), 1, "gone: one, not all");
    assert_eq!(ticked(&c, &[]).len(), 1);

    c.benchmark.devices = vec!["openvino:cpu".into()];
    assert_eq!(ticked(&c, &["openvino:gpu.1"]), ["openvino:cpu"]);

    let rows = super::pages::device_rows(&snap, &Config::default(), &[]);
    let gpu = |spec: &str| rows.iter().find(|r| r.spec == spec).unwrap().gpu;
    assert!(gpu("openvino:gpu.0") && gpu("openvino:gpu.1"));
    assert!(!gpu("openvino:cpu"));
}

/// The form's side of the confirmation: the boxes are marked, the warning sits under them,
/// Start asks in the page (no `confirm()`) and then sends the field the server wants.
#[tokio::test]
async fn the_form_warns_about_several_gpus() {
    use crate::benchmark::service::SEVERAL_GPUS_WARNING;
    let (_, html) = crate::server::test_util::get_text(&state(), "/benchmark/run").await;
    assert!(html.contains("id=\"gpu-warn\" hidden"), "{html}");
    assert!(html.contains("never found"), "{html}");
    assert!(SEVERAL_GPUS_WARNING.contains("has hung a machine"));
    let js = super::super::pages::static_file("bench-run.js").expect("bench-run.js");
    assert!(js.contains("dataset.gpu") && js.contains("\"confirm_gpus\""));
    assert!(!js.contains("confirm("), "asked in the page");
    let template = include_str!("../../../templates/benchmark/run.html");
    assert!(template.contains("data-gpu=\"1\""));
    // Why a device cannot run sits after its label (a <details> inside a label would toggle
    // the box), one line plus More; Start stays at the window's foot.
    assert!(template.contains(
        "</span></span></label>\n      {% if let Some(r) = d.reason %}<details class=\"more-line muted small bn-why\">"
    ));
    assert!(template.contains("class=\"card primary bn-start action-bar\" id=\"run-start\""));
}

/// G1: a breadcrumb in the data root is shown on the page once, and the file goes with it.
#[tokio::test]
async fn a_run_that_never_ended_is_shown_once() {
    use crate::benchmark::service::breadcrumb::{BREADCRUMB_FILE, Breadcrumb};
    let st = crate::server::test_util::test_state();
    let file = st.config_read().data_root().join(BREADCRUMB_FILE);
    let (_, html) = crate::server::test_util::get_text(&st, "/benchmark/run").await;
    assert!(!html.contains("id=\"bench-interrupted\""), "nothing left");
    let crumb = Breadcrumb {
        device: "ort:directml:1".into(),
        model: "<b>m</b>".into(),
        time: "2026-11-06T10:00:00Z".into(),
    };
    std::fs::write(&file, serde_json::to_vec(&crumb).unwrap()).unwrap();
    let (_, html) = crate::server::test_util::get_text(&st, "/benchmark/compare").await;
    assert!(html.contains("id=\"bench-interrupted\""), "{html}");
    assert!(html.contains("ort:directml:1"), "{html}");
    assert!(!html.contains("<b>m</b>"), "escaped");
    assert!(!file.exists(), "shown, so gone");
    let (_, html) = crate::server::test_util::get_text(&st, "/benchmark/tune").await;
    assert!(!html.contains("id=\"bench-interrupted\""), "once");
}

#[tokio::test]
async fn models_card_saves_per_model_devices() {
    let st = state();
    let body = "enabled=ipcam-general&default_model=ipcam-general&device.ipcam-general=ort%3Acpu&device.dfine-s=&action=save";
    let resp = router(st.clone())
        .oneshot(post("/config/models", body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let saved = Config::load(&st.config_path).unwrap();
    assert_eq!(saved.models[0].device.as_deref(), Some("ort:cpu"));
    assert_eq!(saved.models[1].device, None);
    // The select shows the saved value; "" = global.
    let resp = router(st.clone()).oneshot(get("/config")).await.unwrap();
    let html = String::from_utf8(
        axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(
        html.contains("<option value=\"ort:cpu\" selected"),
        "{html}"
    );
    // A bad device is rejected and nothing changes.
    let body = "enabled=ipcam-general&device.ipcam-general=vulkan&action=save";
    let resp = router(st.clone())
        .oneshot(post("/config/models", body))
        .await
        .unwrap();
    let html = String::from_utf8(
        axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(html.contains("Models not saved"), "{html}");
    assert_eq!(Config::load(&st.config_path).unwrap(), saved);
}

#[tokio::test]
async fn status_and_search_follow_the_configured_threshold_now() {
    use std::sync::atomic::Ordering;
    let st = state();
    let cfg_path = st.config_path.clone();
    let (results, preds) = crate::benchmark::current::tests::advised_fixture();
    results.save(&results_path(&cfg_path)).unwrap();
    preds
        .save(&crate::benchmark::search::preds_path(&cfg_path))
        .unwrap();
    st.config
        .update("test", |c| {
            c.models.push(ModelConfig {
                name: Some("m".into()),
                path: cfg_path.with_file_name("m.onnx"),
                enabled: false,
                ..Default::default()
            });
            Ok(())
        })
        .unwrap();
    let advice = |v: &serde_json::Value| v["results"]["models"][0]["threshold"].clone();

    // Before: the configured 0.50 (the run's), gain vs it.
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    let a = advice(&v);
    assert_eq!(a["now"]["threshold"].as_f64().unwrap() as f32, 0.5);
    assert_eq!(a["now"]["source"], "run");
    assert_eq!(a["now"]["point"]["fp"], a["configured"]["fp"]);
    // The text of an older version ends with the best of the curve, which no save writes: left out
    // here and on the Config page.
    let text = "fastest agreeing device";
    let old = &results.models[0].recommendation;
    assert!(old.contains("P/R at the best confidence threshold"));
    assert_eq!(v["results"]["models"][0]["recommendation"], text);
    let (s, live) = call(&st, get("/v1/config")).await;
    assert_eq!(s, StatusCode::OK, "{live}");
    let on_config = live["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == "m")
        .unwrap();
    assert_eq!(on_config["bench"]["recommendation"], text, "{on_config}");
    // Polling with nothing changed does not recompute.
    let computed = SAVED_COMPUTED.load(Ordering::Relaxed);
    let (_, v2) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(advice(&v2), a);

    // A saved threshold: Now is the new value, P/R/F1 evaluated there exactly.
    let (s, j) = call(
        &st,
        post("/v1/benchmark/apply-threshold", "model=m&threshold=0.35"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{j}");
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    assert!(SAVED_COMPUTED.load(Ordering::Relaxed) > computed);
    let a = advice(&v);
    let best = a["best"]["threshold"].as_f64().unwrap() as f32;
    assert_eq!(best, 0.35);
    assert_eq!(a["now"]["threshold"].as_f64().unwrap() as f32, 0.35);
    assert_eq!(a["now"]["source"], "preds");
    assert_eq!(
        (
            &a["now"]["point"]["tp"],
            &a["now"]["point"]["fp"],
            &a["now"]["point"]["fn"]
        ),
        (
            &serde_json::json!(3),
            &serde_json::json!(0),
            &serde_json::json!(0)
        )
    );
    assert_eq!(a["now"]["point"]["f1"], a["best"]["point"]["f1"]);
    // The run's own threshold is kept as history.
    assert_eq!(a["configured"]["threshold"].as_f64().unwrap() as f32, 0.5);
    assert!(a["by_dataset"][0]["now"]["f1"].is_number());
    // The per-model config view shows it too.
    let cm = v["config"]["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == "m")
        .unwrap()
        .clone();
    assert_eq!(cm["confidenceThreshold"].as_f64().unwrap() as f32, 0.35);

    // Another config change (a different threshold): recomputed at that value.
    st.config
        .update("test", |c| {
            c.models
                .iter_mut()
                .find(|m| m.name.as_deref() == Some("m"))
                .unwrap()
                .confidence_threshold = Some(0.42);
            Ok(())
        })
        .unwrap();
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    let a = advice(&v);
    assert_eq!(a["now"]["threshold"].as_f64().unwrap() as f32, 0.42);
    assert_eq!(a["now"]["point"]["tp"], 2);

    // The search's "configured" columns are at the current value too.
    let (s, v) = call(&st, post("/v1/benchmark/threshold-search", "")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let r = &v["results"][0];
    assert_eq!(r["now"]["threshold"].as_f64().unwrap() as f32, 0.42);
    assert_eq!(r["now"]["tp"], 2);
    assert_eq!(r["configured"]["threshold"].as_f64().unwrap() as f32, 0.5);
    assert_eq!(
        r["by_dataset"][0]["now"]["threshold"].as_f64().unwrap() as f32,
        0.42
    );
    assert!(
        v["csv"]
            .as_str()
            .unwrap()
            .contains("\nm,ort:coreml,f1,0.42,"),
        "{}",
        v["csv"]
    );
}
/// The status keeps the config's per-model view (profiles, sources), whether the results
/// were measured on other GPUs, and the goal as the views name it.
#[tokio::test]
async fn status_shows_the_config_view_and_the_goal() {
    let st = state();
    let cfg_path = st.config_path.clone();
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(v["otherHardware"], false);
    assert_eq!(v["goal"]["optimizeFor"], "f1");
    assert_eq!(v["goal"]["summary"], "F1");
    assert_eq!(
        v["config"]["models"][0]["deviceThresholds"],
        serde_json::json!({})
    );
    assert_eq!(v["config"]["models"][0]["thresholdSource"], "global");
    // Measured on other hardware (an empty summary never matches this machine).
    profile_results(Default::default())
        .save(&results_path(&cfg_path))
        .unwrap();
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(v["otherHardware"], true);
    profile_results(crate::benchmark::report::HardwareSummary::current())
        .save(&results_path(&cfg_path))
        .unwrap();
    st.config
        .update("test", |c| {
            c.models[0].device_thresholds.insert("ort:cpu".into(), 0.5);
            c.models[0].confidence_threshold = Some(0.45);
            c.benchmark.goal.optimize_for = "f2".parse().unwrap();
            Ok(())
        })
        .unwrap();
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(v["otherHardware"], false);
    assert_eq!(
        v["config"]["models"][0]["deviceThresholds"],
        serde_json::json!({"ort:cpu": 0.5})
    );
    assert_eq!(v["config"]["models"][0]["thresholdSource"], "model");
    assert_eq!(v["goal"]["metric"], "F2");
}

/// N142: a `benchmark.json` that does not load is an error that names the file, never "no results
/// yet", and the file stays as it is. The run is still polled: a run is what replaces the file.
#[tokio::test]
async fn damaged_results_are_an_error_with_the_reason() {
    let st = state();
    let path = results_path(&st.config_path);
    std::fs::write(&path, "{ broken").unwrap();
    for uri in [
        "/v1/benchmark",
        "/v1/benchmark/compare",
        "/v1/benchmark/tune?model=dfine-s",
        "/v1/benchmark/tune/images?model=dfine-s&threshold=0.5",
        "/v1/benchmark/images?model=dfine-s&device=ort:cpu",
        "/v1/benchmark/image?set=own&file=a.jpg",
        "/v1/benchmark/history",
    ] {
        let (s, v) = call(&st, get(uri)).await;
        assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR, "{uri}: {v}");
        assert_eq!(v["success"], false, "{uri}: {v}");
        let why = v["message"].as_str().unwrap();
        assert!(why.contains(&path.display().to_string()), "{uri}: {why}");
        assert!(why.contains("did not load"), "{uri}: {why}");
    }
    let (s, run) = call(&st, get("/v1/benchmark?only=run")).await;
    assert_eq!(s, StatusCode::OK, "{run}");
    assert_eq!(run["success"], true, "{run}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ broken");

    // Good results, damaged predictions: the views that count from them say so.
    let (r, p) = crate::benchmark::eval::tests::fixture(4, 10);
    r.save(&path).unwrap();
    let preds = crate::benchmark::search::preds_path(&st.config_path);
    std::fs::write(&preds, "{ broken").unwrap();
    let (s, v) = call(&st, get("/v1/benchmark/compare")).await;
    assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR, "{v}");
    let why = v["message"].as_str().unwrap();
    assert!(why.contains("stored predictions did not load"), "{why}");
    assert!(why.contains(&preds.display().to_string()), "{why}");

    // Once it all loads the answers are back, and the poll's tag has changed.
    p.save(&preds).unwrap();
    for uri in ["/v1/benchmark", "/v1/benchmark/compare"] {
        let (s, v) = call(&st, get(uri)).await;
        assert_eq!(s, StatusCode::OK, "{uri}: {v}");
    }
    let (_, now) = call(&st, get("/v1/benchmark?only=run")).await;
    assert_ne!(now["viewTag"], run["viewTag"]);
}

/// N142: what a damaged file answers is kept (a poll does not parse it again), what a file that
/// cannot be read now answers is not: with its rights back it has the same stamp, and it is read
/// then.
#[cfg(unix)]
#[test]
fn a_file_that_cannot_be_read_now_is_read_again_later() {
    use std::os::unix::fs::PermissionsExt;
    let st = state();
    let results = results_path(&st.config_path);
    let preds = crate::benchmark::search::preds_path(&st.config_path);
    let hist = crate::benchmark::history::history_path(&results);
    let r = profile_results(Default::default());
    r.save(&results).unwrap();
    let (_, p) = crate::benchmark::eval::tests::fixture(4, 10);
    p.save(&preds).unwrap();
    crate::benchmark::history::History::seeded(Some(&r))
        .save(&hist)
        .unwrap();
    let views: &'static SavedCache = Box::leak(Box::new(crate::benchmark::search::IdleCache::new(
        crate::benchmark::search::CACHE_IDLE,
    )));
    let ranks: &'static RanksCache = Box::leak(Box::new(crate::benchmark::search::IdleCache::new(
        crate::benchmark::search::CACHE_IDLE,
    )));
    let now = HashMap::new();
    let view = || saved_view_in(views, &st, 1, &now);
    let mode = |p: &std::path::Path, m| {
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
    };
    for file in [&results, &preds, &hist] {
        // The predictions have a cache of their own, which would answer for the file.
        crate::benchmark::search::StoredPreds::load_cached(std::path::Path::new("none")).unwrap();
        let stamp = file_stamp(file);
        mode(file, 0o000);
        if std::fs::read(file).is_ok() {
            return; // root reads everything
        }
        let closed = view();
        let no_ranks = model_ranks_in(ranks, &st);
        mode(file, 0o644);
        assert_eq!(file_stamp(file), stamp, "the same stamp");
        let why = closed.error.as_deref().unwrap();
        assert!(why.contains("cannot be read now"), "{why}");
        assert!(why.contains(&file.display().to_string()), "{why}");
        assert!(views.is_empty(), "not kept: {}", file.display());
        // The ranks need no history.
        assert_eq!(no_ranks.is_empty(), *file != hist, "{}", file.display());

        let open = view();
        assert_eq!(open.error, None);
        assert_ne!(open.results.get(), "null", "{}", file.display());
        assert!(!model_ranks_in(ranks, &st).is_empty());
        views.clear();
        ranks.clear();
    }

    // A damaged history hides no results, and that answer is kept.
    std::fs::write(&hist, "{ broken").unwrap();
    let seeded = view();
    assert_eq!(seeded.error, None);
    assert_ne!(seeded.results.get(), "null");
    assert!(Arc::ptr_eq(&seeded, &view()), "kept while it is the same");

    std::fs::write(&results, "{ broken").unwrap();
    let damaged = view();
    assert!(damaged.error.as_deref().unwrap().contains("did not load"));
    assert!(Arc::ptr_eq(&damaged, &view()), "kept while it is the same");
}

/// N142: the poll's tag changes when the results can be read again, although their stamp does not:
/// Compare loads again by it.
#[cfg(unix)]
#[tokio::test]
async fn the_polls_tag_changes_once_the_results_can_be_read_again() {
    use std::os::unix::fs::PermissionsExt;
    let st = state();
    let path = results_path(&st.config_path);
    // Of this machine: `otherHardware` is in the tag too.
    profile_results(crate::benchmark::report::HardwareSummary::current())
        .save(&path)
        .unwrap();
    let mode = |m| {
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(m)).unwrap();
    };
    mode(0o000);
    if std::fs::read(&path).is_ok() {
        return; // root reads everything
    }
    let (closed, _) = call(&st, get("/v1/benchmark")).await;
    let (_, before) = call(&st, get("/v1/benchmark?only=run")).await;
    mode(0o644);
    assert_eq!(closed, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(before["success"], true, "{before}");
    let (_, after) = call(&st, get("/v1/benchmark?only=run")).await;
    assert_ne!(after["viewTag"], before["viewTag"]);
    let (s, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
}

/// N143: the order of Home, Stats and the poll does not depend on which image folders can be read,
/// so [`goal_order`] looks at none (it runs under a cache's lock).
#[test]
fn the_goal_order_is_the_same_whether_a_folder_can_be_read() {
    use crate::benchmark::combos::{Configured, Inputs};
    use crate::benchmark::eval::compare;
    let (mut results, preds) = crate::benchmark::eval::tests::fixture(10, 10);
    results.image_sets[0].dir = Some("/a/share/that/is/off".into());
    let configured = ["ipcam-general", "dfine-s", "never-ran"].map(|n| Configured {
        name: n.into(),
        blocked: None,
    });
    let goal = crate::benchmark::eval::Goal::default();
    let view = |reachable: &dyn Fn(&crate::benchmark::report::ImageSetInfo) -> bool| {
        compare::build(
            &Inputs {
                results: &results,
                preds: Some(&preds),
                now: &HashMap::new(),
                default_model: None,
                configured: &configured,
                trained: &HashMap::new(),
                seen: &HashMap::new(),
                reachable,
            },
            compare::Request {
                goal: &goal,
                weights: Default::default(),
                set: None,
                scene: None,
            },
        )
    };
    let (yes, no) = (view(&|_| true), view(&|_| false));
    let order = |v: &compare::CompareView| -> Vec<(String, String)> {
        v.rows
            .iter()
            .map(|r| (r.model.clone(), r.device.clone()))
            .collect()
    };
    assert_eq!(order(&yes).len(), 3);
    assert_eq!(order(&yes), order(&no));
    // The folder matters to the models that are not on the set, which the order leaves out.
    assert_ne!(yes.missing, no.missing);
}
