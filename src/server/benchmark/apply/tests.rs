//! Tests of the benchmark's apply endpoints ([`super`]): devices, thresholds, profiles, their undo
//! and what is refused.

use super::super::tests::{call, form_body, get, post, state};
use super::*;
use crate::server::router;
use std::time::Duration;
use tower::ServiceExt;
#[tokio::test]
async fn apply_one_and_all() {
    let st = state();
    let cfg_path = st.config_path.clone();

    // `all` without results: 404.
    let (s, _) = call(&st, post("/v1/benchmark/apply", "all=1")).await;
    assert_eq!(s, StatusCode::NOT_FOUND);

    // One model.
    let (s, v) = call(
        &st,
        post("/v1/benchmark/apply", "model=DFINE-S&device=ort%3Acoreml"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["changes"][0]["model"], "dfine-s");
    assert_eq!(v["changes"][0]["to"], "ort:coreml");
    assert_eq!(v["restarting"], false);
    // dfine-s is disabled: nothing to reload or restart.
    assert!(
        v["message"]
            .as_str()
            .unwrap()
            .contains("Used when the model is enabled"),
        "{v}"
    );
    let saved = Config::load(&cfg_path).unwrap();
    assert_eq!(saved.models[1].device.as_deref(), Some("ort:coreml"));
    assert_eq!(*st.config_read(), saved);

    // An empty device is the global one (what Undo posts back for `global`), never a missing
    // field; then back, the fields trimmed.
    let (s, v) = call(&st, post("/v1/benchmark/apply", "model=DFINE-S&device=")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(Config::load(&cfg_path).unwrap().models[1].device, None);
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark/apply",
            "model=+DFINE-S+&device=+ort%3Acoreml+",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let saved = Config::load(&cfg_path).unwrap();
    assert_eq!(saved.models[1].device.as_deref(), Some("ort:coreml"));

    // A form that cannot be read (no form content type) is a 400 in the shared wording.
    let unreadable = axum::http::Request::post("/v1/benchmark/apply")
        .body(axum::body::Body::from("model=DFINE-S&device=ort%3Acpu"))
        .unwrap();
    let (s, v) = call(&st, unreadable).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["success"], false);
    assert!(
        v["message"]
            .as_str()
            .unwrap()
            .starts_with("the request could not be read ("),
        "{v}"
    );

    // Invalid input changes nothing.
    for body in [
        "model=dfine-s&device=vulkan",
        "model=zzz&device=ort%3Acpu",
        "model=dfine-s",
        "",
    ] {
        let (s, _) = call(&st, post("/v1/benchmark/apply", body)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(Config::load(&cfg_path).unwrap(), saved, "{body}");
    }

    // Every recommendation of the saved results; models no longer configured are skipped.
    let mk = |name: &str, rec: Option<&str>| {
        let mut m = crate::benchmark::ModelResult::failed(name, "", String::new());
        m.error = None;
        m.recommended = rec.map(str::to_string);
        m
    };
    let results = BenchmarkResults::new(
        HardwareSummary::current(),
        Default::default(),
        vec![
            mk("ipcam-general", Some("openvino:cpu")),
            mk("dfine-s", Some("ort:coreml")),
            mk("removed", Some("ort:cpu")),
            mk("none", None),
        ],
    );
    results.save(&results_path(&cfg_path)).unwrap();
    let (s, v) = call(&st, post("/v1/benchmark/apply", "all=1&restart=1")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    // dfine-s already had ort:coreml: one change.
    assert_eq!(v["changes"].as_array().unwrap().len(), 1, "{v}");
    assert_eq!(v["changes"][0]["model"], "ipcam-general");
    assert_eq!(v["restarting"], true);
    let saved = Config::load(&cfg_path).unwrap();
    assert_eq!(saved.models[0].device.as_deref(), Some("openvino:cpu"));
    tokio::time::timeout(Duration::from_secs(5), st.restart.cancelled())
        .await
        .expect("restart requested");

    // The config page shows the per-model Device select and the recommendation.
    let resp = router(st.clone()).oneshot(get("/config")).await.unwrap();
    let html = String::from_utf8(
        axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(html.contains("name=\"device.ipcam-general\""), "{html}");
    // The global option ("" = follow the global device; the config page may add data
    // attributes to it).
    assert!(
        html.split("<option value=\"\"").skip(1).any(|o| o
            .split_once('>')
            .is_some_and(|(_, t)| t.starts_with("Global (auto"))),
        "{html}"
    );
    // Configured but not loaded on it (the test workers never load): restart to use.
    assert!(
        html.contains("benchmark: openvino:cpu (configured; restart to use)"),
        "{html}"
    );
    assert!(
        html.contains("benchmark: ort:coreml (configured; restart to use)"),
        "{html}"
    );
}

/// Results of another machine: `all=1` saves no device (the rule of `--apply`) and says why, a
/// device a person names is saved, and suggested thresholds are saved with a note.
#[tokio::test]
async fn devices_of_other_hardware_are_not_applied() {
    let st = state();
    let cfg_path = st.config_path.clone();
    st.config.update("test", |_| Ok(())).unwrap();
    let before = std::fs::read(&cfg_path).unwrap();
    let (mut results, preds) = crate::benchmark::eval::tests::fixture(10, 10);
    for m in &mut results.models {
        m.recommended = Some("openvino:cpu".into());
    }
    preds
        .save(&crate::benchmark::search::preds_path(&cfg_path))
        .unwrap();
    let here = HardwareSummary::current();
    let mut elsewhere = here.clone();
    elsewhere.gpus.push("#9 Old card (NVIDIA, discrete)".into());
    results.hardware = elsewhere;
    results.save(&results_path(&cfg_path)).unwrap();

    for body in ["all=1&restart=1", "all=1&model=dfine-s"] {
        let (s, v) = call(&st, post("/v1/benchmark/apply", body)).await;
        assert_eq!(s, StatusCode::CONFLICT, "{body}: {v}");
        let why = v["message"].as_str().unwrap();
        assert!(
            why.contains("measured on other hardware (the GPUs changed")
                && why.contains("#9 Old card"),
            "{why}"
        );
    }
    assert_eq!(std::fs::read(&cfg_path).unwrap(), before);
    assert!(!st.restart.is_cancelled());
    let (s, v) = call(
        &st,
        post("/v1/benchmark/apply", "model=dfine-s&device=openvino%3Acpu"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");

    let urls = [
        "/v1/benchmark/apply-threshold",
        "/v1/benchmark/apply-profiles",
    ];
    let note = "Note: the stored results were measured on other hardware (the GPUs changed";
    for url in urls {
        let (s, v) = call(&st, post(url, "all=1&confirm=1")).await;
        assert_eq!(s, StatusCode::OK, "{url}: {v}");
        assert!(v["message"].as_str().unwrap().contains(note), "{url}: {v}");
    }
    // A value a person types is not of these results.
    let typed = "model=dfine-s&threshold=0.4";
    let (_, v) = call(&st, post(urls[0], typed)).await;
    assert!(!v["message"].as_str().unwrap().contains("hardware"), "{v}");

    // Results of this machine: the devices are saved and nothing is said.
    results.hardware = here;
    results.save(&results_path(&cfg_path)).unwrap();
    let (s, v) = call(&st, post("/v1/benchmark/apply", "all=1")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    for url in urls {
        let (_, v) = call(&st, post(url, "all=1&confirm=1")).await;
        assert!(!v["message"].as_str().unwrap().contains("hardware"), "{v}");
    }
}

#[tokio::test]
async fn apply_threshold_one_and_all() {
    let st = state();
    let cfg_path = st.config_path.clone();
    let (s, _) = call(&st, post("/v1/benchmark/apply-threshold", "all=1")).await;
    assert_eq!(s, StatusCode::NOT_FOUND);

    // One model.
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark/apply-threshold",
            "model=DFINE-S&threshold=0.35",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["changes"][0]["model"], "dfine-s");
    assert_eq!(v["changes"][0]["to"].as_f64().unwrap() as f32, 0.35);
    let msg = v["message"].as_str().unwrap();
    assert!(msg.contains("0.50 (global) -> 0.35"), "{msg}");
    assert!(msg.contains("min_confidence"), "{msg}");
    let saved = Config::load(&cfg_path).unwrap();
    assert_eq!(saved.models[1].confidence_threshold, Some(0.35));
    assert_eq!(saved.models[0].confidence_threshold, None);
    assert_eq!(*st.config_read(), saved);
    // The status view shows the effective thresholds.
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(
        v["config"]["models"][1]["confidenceThreshold"]
            .as_f64()
            .unwrap() as f32,
        0.35
    );
    assert_eq!(v["config"]["models"][0]["ownThreshold"], false);

    // Invalid input changes nothing.
    for body in [
        "model=dfine-s&threshold=0",
        "model=dfine-s&threshold=1.5",
        "model=dfine-s&threshold=abc",
        "model=zzz&threshold=0.3",
        "model=dfine-s",
        "",
    ] {
        let (s, _) = call(&st, post("/v1/benchmark/apply-threshold", body)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(Config::load(&cfg_path).unwrap(), saved, "{body}");
    }

    // Every model's suggestion on its recommended (else first) device: the Tune view's pick
    // for the saved goal (one rule with the page and the CLI).
    let (results, preds) = crate::benchmark::eval::tests::fixture(10, 10);
    results.save(&results_path(&cfg_path)).unwrap();
    preds
        .save(&crate::benchmark::search::preds_path(&cfg_path))
        .unwrap();
    let goal = st.config_read().benchmark.goal.clone();
    let all = crate::benchmark::eval::tune::suggestions(
        &results,
        &preds,
        &goal,
        Default::default(),
        None,
    );
    let expect = |model: &str| {
        let of: Vec<_> = all.iter().filter(|s| s.model == model).collect();
        of.iter()
            .find(|s| s.recommended)
            .or(of.first())
            .and_then(|s| s.threshold)
            .unwrap()
    };
    let (s, v) = call(
        &st,
        post("/v1/benchmark/apply-threshold", "all=1&confirm=1&restart=1"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(!v["changes"].as_array().unwrap().is_empty(), "{v}");
    // Thresholds apply live: no restart even when asked for.
    assert_eq!(v["restarting"], false);
    assert!(
        v["message"].as_str().unwrap().contains("Applied now"),
        "{v}"
    );
    let saved = Config::load(&cfg_path).unwrap();
    assert_eq!(
        saved.models[0].confidence_threshold,
        Some(expect("ipcam-general"))
    );
    assert_eq!(
        saved.models[1].confidence_threshold,
        Some(expect("dfine-s"))
    );
    // Devices are untouched by the threshold apply.
    assert_eq!(saved.models[0].device, None);
    assert!(!st.restart.is_cancelled());
    // Several pairs at once (the search page's Apply all).
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark/apply-threshold",
            "model=ipcam-general&threshold=0.3&model=dfine-s&threshold=0.25",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["changes"].as_array().unwrap().len(), 2);
    let (s, _) = call(
        &st,
        post(
            "/v1/benchmark/apply-threshold",
            "model=ipcam-general&threshold=0.3&model=dfine-s",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let saved = Config::load(&cfg_path).unwrap();
    assert_eq!(saved.models[1].confidence_threshold, Some(0.25));
    // Back to the results' values for the check below.
    let (s, _) = call(&st, post("/v1/benchmark/apply-threshold", "all=1")).await;
    assert_eq!(s, StatusCode::OK);
    // Limited to one model: nothing left to change.
    let (s, v) = call(
        &st,
        post("/v1/benchmark/apply-threshold", "all=1&model=dfine-s"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(v["changes"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn the_run_step_browses_for_a_folder() {
    let st = state();
    let (s, page) = call(&st, get("/benchmark/run")).await;
    assert_eq!(s, StatusCode::OK);
    let page = page.as_str().unwrap();
    assert!(page.contains("data-browse=\"folder\" data-target=\"add-folder\""));
    assert!(page.contains("<dialog id=\"browse-dialog\">"));
    assert!(page.contains("<script src=\"/static/browse.js?v="));
    // The low-priority box is a check label; As served is off by default (the bare model).
    assert!(page.contains("<label class=\"check\"><input type=\"checkbox\" id=\"o-low\" checked>"));
    assert!(
        page.contains("<input type=\"checkbox\" id=\"o-served\"> <span><strong>As served</strong>")
    );
    let js = crate::server::pages::static_file("bench-run.js").unwrap();
    assert!(js.contains("b.append(\"served\", $(\"o-served\").checked ? \"1\" : \"0\")"));
    assert!(js.contains("b.append(\"low_priority\", $(\"o-low\").checked ? \"1\" : \"0\")"));
}

#[tokio::test]
async fn threshold_search_endpoint() {
    let st = state();
    let cfg_path = st.config_path.clone();
    // Nothing stored yet: the options GET answers 200 `available: false`, the search POST
    // 400; both tell to run a benchmark.
    for (req, status) in [
        (get("/v1/benchmark/threshold-search"), StatusCode::OK),
        (
            post("/v1/benchmark/threshold-search", "model=all"),
            StatusCode::BAD_REQUEST,
        ),
    ] {
        let (s, v) = call(&st, req).await;
        assert_eq!(s, status, "{v}");
        assert!(
            v["message"]
                .as_str()
                .unwrap()
                .contains("run a benchmark first"),
            "{v}"
        );
        if status == StatusCode::OK {
            assert_eq!(v["available"], false, "{v}");
            assert!(v.get("options").is_none(), "{v}");
        }
    }
    let (results, preds) = crate::benchmark::search::tests::fixture();
    results.save(&results_path(&cfg_path)).unwrap();
    // Results but no stored predictions (an older version's results): still 400 / unavailable.
    let (s, _) = call(&st, post("/v1/benchmark/threshold-search", "")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, v) = call(&st, get("/v1/benchmark/threshold-search")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["available"], false, "{v}");
    preds
        .save(&crate::benchmark::search::preds_path(&cfg_path))
        .unwrap();

    let (s, v) = call(&st, get("/v1/benchmark/threshold-search")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["available"], true, "{v}");
    assert_eq!(v["options"]["models"][0]["model"], "m");
    assert_eq!(
        v["options"]["models"][0]["devices"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(v["options"]["models"][0]["recommended"], "ort:coreml");
    assert_eq!(v["options"]["tags"], serde_json::json!(["day", "night"]));
    assert_eq!(v["objective"], "f1");

    // A valid search (default: every model, recommended device, f1).
    let started = std::time::Instant::now();
    let (s, v) = call(&st, post("/v1/benchmark/threshold-search", "")).await;
    let wall_ms = started.elapsed().as_secs_f64() * 1e3;
    assert_eq!(s, StatusCode::OK, "{v}");
    let r = &v["results"][0];
    assert_eq!(r["device"], "ort:coreml");
    assert_eq!(r["best"]["threshold"].as_f64().unwrap() as f32, 0.35);
    assert_eq!(r["grid"].as_array().unwrap().len(), 19);
    assert!(v["csv"].as_str().unwrap().starts_with("model,device"));
    // The search's own time: measured (not the 0 it starts at), in ms, within the call.
    let ms = v["elapsedMs"].as_f64().expect("elapsedMs is a number");
    assert!(ms > 0.0 && ms <= wall_ms, "{ms} ms of a {wall_ms} ms call");

    // Filters.
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark/threshold-search",
            "model=m&device=openvino%3Acpu&tag=night&class=person&objective=recall%3A0.5&iou=0.5",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let r = &v["results"][0];
    assert_eq!(r["device"], "openvino:cpu");
    assert_eq!((r["images"].as_u64(), r["gt"].as_u64()), (Some(1), Some(1)));
    assert_eq!(r["objective"], "recall:0.5");
    assert_eq!(r["classes"], serde_json::json!(["person"]));

    // Frame-level objective from stored data: Youden's J over one sample per frame, cars
    // only (both frames have a person). Frames (real set): a car+ .4, b car- (no car
    // prediction: 0). J = 1 for thresholds up to 0.4 -> grid 0.05 ..= 0.40, middle 0.22.
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark/threshold-search",
            "objective=youden&class=car",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let r = &v["results"][0];
    assert_eq!(r["objective"], "youden");
    assert_eq!(r["best"]["threshold"].as_f64().unwrap() as f32, 0.22);
    assert_eq!(r["best"]["exact_threshold"].as_f64().unwrap() as f32, 0.4);
    assert_eq!(r["best"]["point"]["per_frame"]["tpr"], 1.0);
    assert_eq!(r["best"]["point"]["per_frame"]["fpr"], 0.0);
    assert_eq!(r["roc"]["auc"], 1.0);
    assert!(r["roc"]["curve"].as_array().unwrap().len() >= 2);
    assert!(v["csv"].as_str().unwrap().contains("roc_auc"));
    let (s, v) = call(
        &st,
        post("/v1/benchmark/threshold-search", "objective=fpr%3A0.05"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["results"][0]["objective"], "fpr:0.05");
    // recall_at_fa:N over stored predictions; both frames have objects, so no empty frame
    // and no pick. Nothing was capped.
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark/threshold-search",
            "objective=recall_at_fa%3A5",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["results"][0]["objective"], "recall_at_fa:5");
    assert!(v["results"][0]["best"].is_null(), "{v}");
    assert_eq!(v["results"][0]["preds_capped_images"], 0);

    // Bad input / nothing matching: 400 with a message.
    for body in [
        "objective=f9",
        "iou=2",
        "model=zzz",
        "tag=fog",
        "device=ort%3Acpu",
    ] {
        let (s, v) = call(&st, post("/v1/benchmark/threshold-search", body)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {v}");
        assert!(v["message"].is_string());
    }
}
/// B10: an "apply all" never writes a suggestion fitted on pseudo ground truth (another
/// model's detections), nor one whose target is not met on its bound; it names them. A value
/// the user types still works.
#[tokio::test]
async fn picks_on_pseudo_labels_are_refused_by_apply() {
    use crate::benchmark::threshold::NOT_ON_LABELS;
    let st = state();
    let cfg_path = st.config_path.clone();
    let (mut results, preds) = crate::benchmark::eval::tests::fixture(10, 10);
    results.image_sets[0].ground_truth =
        crate::benchmark::images::GroundTruth::Pseudo("ipcam-general".into());
    results.save(&results_path(&cfg_path)).unwrap();
    preds
        .save(&crate::benchmark::search::preds_path(&cfg_path))
        .unwrap();
    st.config.update("test", |_| Ok(())).unwrap();
    for url in [
        "/v1/benchmark/apply-profiles",
        "/v1/benchmark/apply-threshold",
    ] {
        let (s, v) = call(&st, post(url, "all=1&confirm=1")).await;
        assert_eq!(s, StatusCode::CONFLICT, "{url}: {v}");
        let m = v["message"].as_str().unwrap();
        assert!(m.contains(NOT_ON_LABELS) && m.contains("dfine-s"), "{m}");
    }
    // Real labels, a target only the good model meets: it is written, dfine-s is named.
    let (results, preds) = crate::benchmark::eval::tests::fixture(10, 10);
    results.save(&results_path(&cfg_path)).unwrap();
    preds
        .save(&crate::benchmark::search::preds_path(&cfg_path))
        .unwrap();
    st.config
        .update("test", |c| {
            c.benchmark.goal.optimize_for = "precision:0.9".parse().unwrap();
            Ok(())
        })
        .unwrap();
    let (s, v) = call(&st, post("/v1/benchmark/apply-profiles", "all=1&confirm=1")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let models: Vec<&str> = v["changes"]["profiles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["model"].as_str().unwrap())
        .collect();
    assert!(
        !models.is_empty() && models.iter().all(|m| *m != "dfine-s"),
        "{models:?}"
    );
    let m = v["message"].as_str().unwrap();
    assert!(
        m.contains("Not applied: dfine-s on ort:coreml (not savable: the target is not met"),
        "{m}"
    );
    // A typed value is the user's: written.
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark/apply-profiles",
            "profile=ort%3Acoreml%7C0.35%7Cdfine-s",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark/apply-threshold",
            "model=dfine-s&threshold=0.4",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(!v["message"].as_str().unwrap().contains("Not applied"));
}

/// P17: `all=1` leaves out a threshold picked on images its model trained on and names it with the
/// reason, `confirm=1` or not; a value a person gives is saved.
#[tokio::test]
async fn picks_on_trained_images_are_left_out_by_apply() {
    use crate::benchmark::combos::PICK_TRAINED;
    let st = state();
    let cfg_path = st.config_path.clone();
    let urls = [
        "/v1/benchmark/apply-profiles",
        "/v1/benchmark/apply-threshold",
    ];
    // 3 camera days: every pick is low confidence too, which is not the reason given.
    for groups in [10, 3] {
        let (mut results, preds) = crate::benchmark::eval::tests::fixture(groups, 10);
        results.models[1].trained_on_share = Some(0.4);
        results.save(&results_path(&cfg_path)).unwrap();
        preds
            .save(&crate::benchmark::search::preds_path(&cfg_path))
            .unwrap();
        for url in urls {
            let (s, v) = call(&st, post(url, "all=1&confirm=1")).await;
            assert_eq!(s, StatusCode::OK, "{url}: {v}");
            let m = v["message"].as_str().unwrap();
            let named = format!("Not applied: dfine-s on ort:coreml ({PICK_TRAINED}).");
            assert!(m.contains(&named), "{url}: {m}");
            // Alone: nothing to save, with the reason.
            let (s, v) = call(&st, post(url, "all=1&confirm=1&model=dfine-s")).await;
            assert_eq!(s, StatusCode::CONFLICT, "{url}: {v}");
            let m = v["message"].as_str().unwrap();
            assert!(
                m.contains(PICK_TRAINED) && !m.contains("confirm=1"),
                "{url}: {m}"
            );
        }
        let saved = Config::load(&cfg_path).unwrap();
        assert_eq!(saved.models[0].device_thresholds.len(), 2);
        assert!(saved.models[0].confidence_threshold.is_some());
        assert!(saved.models[1].device_thresholds.is_empty());
        assert_eq!(saved.models[1].confidence_threshold, None);
    }
    for (url, body) in [
        (urls[0], "profile=ort%3Acoreml%7C0.42%7Cdfine-s"),
        (urls[1], "model=dfine-s&threshold=0.42"),
    ] {
        let (s, v) = call(&st, post(url, body)).await;
        assert_eq!(s, StatusCode::OK, "{url}: {v}");
    }
    let saved = Config::load(&cfg_path).unwrap();
    assert_eq!(saved.models[1].confidence_threshold, Some(0.42));
    assert_eq!(
        saved.models[1].device_thresholds,
        [("ort:coreml".to_string(), 0.42)].into()
    );
}

#[tokio::test]
async fn apply_profiles_all_use_and_undo() {
    let st = state();
    let cfg_path = st.config_path.clone();
    let url = "/v1/benchmark/apply-profiles";
    // `all` without results: 404; nothing asked: 400.
    let (s, _) = call(&st, post(url, "all=1")).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    let (s, v) = call(&st, post(url, "")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    let (results, preds) = crate::benchmark::eval::tests::fixture(10, 10);
    results.save(&results_path(&cfg_path)).unwrap();
    preds
        .save(&crate::benchmark::search::preds_path(&cfg_path))
        .unwrap();
    // The suggestions every "Save all" writes (the Tune view's picks).
    let want: Vec<(String, String, f64)> = crate::benchmark::eval::tune::suggestions(
        &results,
        &preds,
        &crate::benchmark::eval::Goal::default(),
        Default::default(),
        None,
    )
    .into_iter()
    .map(|s| {
        let t = f64::from(crate::config::round_threshold(s.threshold.unwrap()));
        (s.model, s.device, (t * 100.0).round() / 100.0)
    })
    .collect();
    assert_eq!(want.len(), 3);
    // The config as it is before (saved once so the file and memory agree).
    st.config.update("test", |_| Ok(())).unwrap();
    let original = st.config_read().clone();
    let rev = st.config.snapshot().0;

    // Every measured device of every configured model, in one revision.
    let (s, v) = call(&st, post(url, "all=1&confirm=1")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(st.config.snapshot().0, rev + 1, "one save");
    let p = v["changes"]["profiles"].as_array().unwrap();
    let got: Vec<(String, String, f64)> = p
        .iter()
        .map(|c| {
            assert_eq!(c["from"], serde_json::Value::Null);
            (
                c["model"].as_str().unwrap().to_string(),
                c["device"].as_str().unwrap().to_string(),
                (c["to"].as_f64().unwrap() * 100.0).round() / 100.0,
            )
        })
        .collect();
    assert_eq!(got, want);
    assert_eq!(v["changes"]["devices"], serde_json::json!([]));
    assert_eq!(
        (&v["needsRestart"], &v["restarting"]),
        (&serde_json::json!(false), &serde_json::json!(false))
    );
    assert!(v["message"].as_str().unwrap().contains("apply now"), "{v}");
    let saved = Config::load(&cfg_path).unwrap();
    assert_eq!(*st.config_read(), saved);
    assert_eq!(saved.models[0].device_thresholds.len(), 2);
    assert_eq!(saved.models[1].device_thresholds.len(), 1);
    // Thresholds and devices untouched.
    assert_eq!(saved.models[0].confidence_threshold, None);
    assert_eq!(saved.models[0].device, None);
    assert_eq!(
        v["undo"],
        serde_json::json!([
            ["profile", "ort:coreml|none|ipcam-general"],
            ["profile", "openvino:cpu|none|ipcam-general"],
            ["profile", "ort:coreml|none|dfine-s"]
        ])
    );
    // Again: nothing to change, no new revision.
    let (s, v2) = call(&st, post(url, "all=1&confirm=1&model=dfine-s")).await;
    assert_eq!(s, StatusCode::OK, "{v2}");
    assert_eq!(v2["changes"]["profiles"], serde_json::json!([]));
    assert_eq!(st.config.snapshot().0, rev + 1);
    // Undo restores the config exactly.
    let (s, u) = call(&st, post(url, &form_body(&v["undo"]))).await;
    assert_eq!(s, StatusCode::OK, "{u}");
    assert_eq!(Config::load(&cfg_path).unwrap(), original);
    assert_eq!(*st.config_read(), original);

    // `use` and explicit profiles (another spelling of a device already profiled under its
    // index; the model name after the second `|` is taken whole).
    st.config
        .update("test", |c| {
            c.models[0]
                .device_thresholds
                .insert("openvino:gpu.0".into(), 0.2);
            c.models[1].device = Some("ort:coreml".into());
            Ok(())
        })
        .unwrap();
    let before = st.config_read().clone();
    let body = "use=ort%3Acpu%7Cipcam-general&use=global%7Cdfine-s\
                    &profile=GPU%7C0.45%7Cipcam-general&profile=ort%3Acpu%7C0.3%7Cdfine-s";
    let (s, v) = call(&st, post(url, body)).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let d = &v["changes"]["devices"];
    assert_eq!(
        (&d[0]["model"], &d[0]["to"]),
        (
            &serde_json::json!("ipcam-general"),
            &serde_json::json!("ort:cpu")
        )
    );
    assert_eq!(
        (&d[1]["model"], &d[1]["to"]),
        (&serde_json::json!("dfine-s"), &serde_json::Value::Null)
    );
    // ipcam-general is enabled: its device change needs a restart (the test workers never
    // reload); not asked to restart.
    assert_eq!(v["needsRestart"], true, "{v}");
    assert_eq!(v["restarting"], false);
    assert!(!st.restart.is_cancelled());
    let saved = Config::load(&cfg_path).unwrap();
    assert_eq!(saved.models[0].device.as_deref(), Some("ort:cpu"));
    assert_eq!(saved.models[1].device, None);
    assert_eq!(
        saved.models[0].device_thresholds,
        [("openvino:gpu".to_string(), 0.45)].into()
    );
    assert_eq!(
        saved.models[1].device_thresholds,
        [("ort:cpu".to_string(), 0.3)].into()
    );
    assert_eq!(
        v["undo"],
        serde_json::json!([
            ["use", "global|ipcam-general"],
            ["use", "ort:coreml|dfine-s"],
            ["profile", "openvino:gpu.0|0.20|ipcam-general"],
            ["profile", "ort:cpu|none|dfine-s"]
        ])
    );
    let (s, u) = call(&st, post(url, &form_body(&v["undo"]))).await;
    assert_eq!(s, StatusCode::OK, "{u}");
    assert_eq!(Config::load(&cfg_path).unwrap(), before);
    assert_eq!(*st.config_read(), before);

    // Bad input: 400, nothing saved.
    let rev = st.config.snapshot().0;
    for body in [
        "use=ort%3Acpu",
        "use=ort%3Acpu%7C",
        "use=vulkan%7Cipcam-general",
        "use=ort%3Acpu%7Czzz",
        "profile=ort%3Acpu%7C0.3",
        "profile=ort%3Acpu%7Cabc%7Cipcam-general",
        "profile=auto%7C0.3%7Cipcam-general",
        "profile=ort%3Acpu%7C1.5%7Cipcam-general",
        "profile=ort%3Acpu%7C0%7Cipcam-general",
        // The model is `ipcam-general|x` (split on the first two `|` only).
        "profile=ort%3Acpu%7C0.3%7Cipcam-general%7Cx",
        // One bad entry refuses the good ones too.
        "profile=ort%3Acpu%7C0.3%7Cipcam-general&use=vulkan%7Cdfine-s",
        "model=ipcam-general",
    ] {
        let (s, v) = call(&st, post(url, body)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {v}");
        assert!(v["message"].is_string(), "{body}");
        assert_eq!(Config::load(&cfg_path).unwrap(), before, "{body}");
        assert_eq!(st.config.snapshot().0, rev, "{body}");
    }
    let (_, v) = call(
        &st,
        post(url, "profile=ort%3Acpu%7C0.3%7Cipcam-general%7Cx"),
    )
    .await;
    assert!(
        v["message"].as_str().unwrap().contains("'ipcam-general|x'"),
        "{v}"
    );
}

#[tokio::test]
async fn apply_threshold_with_device_writes_a_profile() {
    let st = state();
    let cfg_path = st.config_path.clone();
    let url = "/v1/benchmark/apply-threshold";
    st.config.update("test", |_| Ok(())).unwrap();
    let original = st.config_read().clone();
    let (s, v) = call(
        &st,
        post(url, "model=dfine-s&threshold=0.3&device=ORT%3ACoreML"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["changes"], serde_json::json!([]));
    let p = &v["profiles"][0];
    assert_eq!(
        (&p["model"], &p["device"]),
        (
            &serde_json::json!("dfine-s"),
            &serde_json::json!("ort:coreml")
        )
    );
    assert_eq!(
        (&p["from"], &p["to"]),
        (&serde_json::Value::Null, &serde_json::json!(0.3))
    );
    assert_eq!(
        (&v["needsRestart"], &v["restarting"]),
        (&serde_json::json!(false), &serde_json::json!(false))
    );
    assert!(
        v["message"]
            .as_str()
            .unwrap()
            .contains("dfine-s on ort:coreml: none -> 0.30"),
        "{v}"
    );
    let saved = Config::load(&cfg_path).unwrap();
    assert_eq!(
        saved.models[1].device_thresholds,
        [("ort:coreml".to_string(), 0.3)].into()
    );
    assert_eq!(saved.models[1].confidence_threshold, None);
    assert_eq!(
        v["undo"],
        serde_json::json!([
            ["model", "dfine-s"],
            ["threshold", "none"],
            ["device", "ort:coreml"]
        ])
    );
    // Undo removes it again.
    let (s, u) = call(&st, post(url, &form_body(&v["undo"]))).await;
    assert_eq!(s, StatusCode::OK, "{u}");
    assert_eq!(Config::load(&cfg_path).unwrap(), original);

    // A model threshold and a profile in one post; `device=global` is the model threshold.
    let (s, v) = call(
        &st,
        post(
            url,
            "model=ipcam-general&threshold=0.3&device=global&model=dfine-s&threshold=0.25&device=ort%3Acpu",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["changes"].as_array().unwrap().len(), 1);
    assert_eq!(v["changes"][0]["model"], "ipcam-general");
    assert_eq!(v["profiles"].as_array().unwrap().len(), 1);
    assert_eq!(v["previous"]["ipcam-general"], "global");
    let saved = Config::load(&cfg_path).unwrap();
    assert_eq!(saved.models[0].confidence_threshold, Some(0.3));
    assert_eq!(
        saved.models[1].device_thresholds,
        [("ort:cpu".to_string(), 0.25)].into()
    );
    let (s, _) = call(&st, post(url, &form_body(&v["undo"]))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(Config::load(&cfg_path).unwrap(), original);

    // Bad input changes nothing.
    for body in [
        "device=ort%3Acpu&model=dfine-s&threshold=0.3",
        "model=dfine-s&device=ort%3Acpu",
        "model=dfine-s&threshold=0.3&device=auto",
        "model=dfine-s&threshold=0.3&device=vulkan",
        "model=dfine-s&threshold=abc&device=ort%3Acpu",
        "model=dfine-s&threshold=0.3&device=ort%3Acpu&device=ort%3Acoreml",
        "model=zzz&threshold=0.3&device=ort%3Acpu",
    ] {
        let (s, v) = call(&st, post(url, body)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {v}");
        assert_eq!(Config::load(&cfg_path).unwrap(), original, "{body}");
    }
}

/// A save of the benchmark's pages that replaces a config file the service could not use names the
/// copy, as a save on the Config page does.
#[tokio::test]
async fn an_apply_over_a_refused_file_names_the_copy() {
    for (route, body) in [
        ("apply", "model=DFINE-S&device=ort%3Acoreml"),
        ("apply-threshold", "model=DFINE-S&threshold=0.31"),
        ("apply-profiles", "profile=ort%3Acpu%7C0.31%7CDFINE-S"),
    ] {
        let st = state();
        // Any save, so there is a file that this one replaces.
        let first = post(
            "/v1/benchmark/apply-threshold",
            "model=DFINE-S&threshold=0.3",
        );
        assert_eq!(call(&st, first).await.0, StatusCode::OK);
        std::fs::write(&st.config_path, "{ not json").unwrap();
        let (s, v) = call(&st, post(&format!("/v1/benchmark/{route}"), body)).await;
        assert_eq!(s, StatusCode::OK, "{route}: {v}");
        let msg = v["message"].as_str().unwrap();
        assert!(
            msg.contains("Your edited file is kept as "),
            "{route}: {msg}"
        );
    }
}
