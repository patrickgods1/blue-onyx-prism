//! Tests of the run history endpoints ([`super`]): list, compare, pin, delete, the settings and the
//! values for undo.

use super::super::tests::{call, get, post, state};
use super::*;
use crate::benchmark::report::test_support::{dev, model, scene};
use axum::body::Body;
use axum::http::{Request, header};
use tower::ServiceExt;

/// Saved results with model `ipcam-general` (OpenVINO CPU at `p50` ms, ONNX Runtime CPU at
/// 80 ms) of run `run_id`.
fn results_with(run_id: &str, p50: f64) -> BenchmarkResults {
    let mut m = model(
        vec![
            dev("openvino:cpu", p50, scene()),
            dev("ort:cpu", 80.0, scene()),
        ],
        None,
    );
    m.model = "ipcam-general".into();
    m.run_id = Some(run_id.into());
    BenchmarkResults::new(Default::default(), Default::default(), vec![m])
}

const T1: &str = "2026-10-16T14:00:00.000Z";
const T2: &str = "2026-10-16T15:00:00.000Z";
const T1_FORM: &str = "2026-10-16T14%3A00%3A00.000Z";

/// A pin waits for the results lock another handle holds (a CLI run saving), and writes
/// nothing meanwhile.
#[tokio::test]
async fn a_pin_waits_for_the_results_lock() {
    use crate::benchmark::results_io::{Holder, lock};
    let st = state();
    let path = results_path(&st.config_path);
    let hist = history_path(&path);
    results_with(T1, 40.0).save(&path).unwrap();
    let held = lock(&path, Holder::Writer).unwrap();
    let body = format!("model=ipcam-general&run_id={T1_FORM}&pinned=1");
    let (answer, ()) = tokio::join!(call(&st, post("/v1/benchmark/history/pin", &body)), async {
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert!(!hist.exists(), "the pin was saved while the lock was held");
        drop(held);
    });
    assert_eq!(answer.0, StatusCode::OK, "{}", answer.1);
    assert!(hist.exists());
}

/// QA-096: a pin or delete of a run another tab deleted while this one waited answers 404
/// (the run was checked before the lock, so it was a 500 "check that ... is writable").
#[tokio::test]
async fn a_run_deleted_meanwhile_is_404_not_500() {
    use crate::benchmark::results_io::{Holder, lock};
    for route in ["pin", "delete"] {
        let st = state();
        let path = results_path(&st.config_path);
        let hist = history_path(&path);
        let results = results_with(T1, 40.0);
        results.save(&path).unwrap();
        let held = lock(&path, Holder::Writer).unwrap();
        let body = format!("model=ipcam-general&run_id={T1_FORM}");
        let uri = format!("/v1/benchmark/history/{route}");
        let (answer, ()) = tokio::join!(call(&st, post(&uri, &body)), async {
            // The other tab's delete lands while this request waits for the lock.
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            History::update(&hist, Some(&results), |h| h.delete("ipcam-general", T1)).unwrap();
            drop(held);
        });
        assert_eq!(answer.0, StatusCode::NOT_FOUND, "{route}: {}", answer.1);
        let msg = answer.1["message"].as_str().unwrap_or_default();
        assert!(msg.contains("reload the page"), "{route}: {}", answer.1);
    }
}

#[tokio::test]
async fn history_get_compare_pin_delete() {
    let st = state();
    let path = results_path(&st.config_path);
    let hist = history_path(&path);
    // Nothing saved: an empty history.
    let (s, v) = call(&st, get("/v1/benchmark/history")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["models"], serde_json::json!({}));
    assert!(
        v["defaultModel"].is_null(),
        "no runs of the default yet: {v}"
    );

    // Saved results without a history file: seeded in memory, nothing written.
    let first = results_with(T1, 40.0);
    first.save(&path).unwrap();
    let (_, v) = call(&st, get("/v1/benchmark/history?model=IPcam-General")).await;
    let list = v["models"]["ipcam-general"].as_array().unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0]["run_id"], T1);
    // The default model (IPcam-general in the config) has runs: the page opens on it.
    assert_eq!(v["defaultModel"], "ipcam-general", "{v}");
    assert!(!hist.exists());

    // A second run, recorded like a benchmark save does.
    let second = results_with(T2, 20.0);
    second.save(&path).unwrap();
    let w = crate::benchmark::history::record(
        &path,
        &crate::benchmark::history::seed_entries(&first),
        &second,
        &["ipcam-general".into()],
        None,
    );
    assert!(w.is_empty(), "{w:?}");
    let (_, v) = call(&st, get("/v1/benchmark/history")).await;
    let list = v["models"]["ipcam-general"].as_array().unwrap();
    assert_eq!(list.len(), 2);
    // Newest first; both comparable with the newest.
    assert_eq!(list[0]["run_id"], T2);
    assert_eq!(list[0]["devices"][0]["runtime"], "openvino");
    let comp = v["comparability"]["ipcam-general"].as_array().unwrap();
    assert!(comp.iter().all(|c| c["comparable"] == true), "{v}");
    assert_eq!(
        v["pairs"]["ipcam-general"],
        serde_json::json!({"a": T2, "b": T1}),
        "{v}"
    );
    let (_, v) = call(&st, get("/v1/benchmark/history?model=other")).await;
    assert_eq!(v["models"], serde_json::json!({}));

    // Compare: 50% faster on the CPU.
    let uri = format!("/v1/benchmark/history/compare?model=ipcam-general&a={T1}&b={T2}");
    let (s, v) = call(&st, get(&uri)).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["changes"]["comparable"], true);
    assert_eq!(v["changes"]["metrics"][0]["metric"], "p50_ms");
    assert_eq!(v["changes"]["metrics"][0]["verdict"], "better");
    assert!(
        v["changes"]["summary"]
            .as_str()
            .unwrap()
            .starts_with("50% faster"),
        "{v}"
    );
    let uri = format!("/v1/benchmark/history/compare?model=ipcam-general&a=nope&b={T2}");
    let (s, v) = call(&st, get(&uri)).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(v["success"], false);
    assert!(v["error"].as_str().unwrap().contains("nope"), "{v}");
    let (s, _) = call(
        &st,
        get("/v1/benchmark/history/compare?model=ipcam-general"),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);

    // Pin the first run: the status compares against it.
    let body = format!("model=ipcam-general&run_id={T1_FORM}&pinned=1");
    let (s, v) = call(&st, post("/v1/benchmark/history/pin", &body)).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(v["message"].as_str().unwrap().contains("baseline"), "{v}");
    let (_, v) = call(&st, get("/v1/benchmark/history")).await;
    assert_eq!(v["models"]["ipcam-general"][1]["pinned"], true);
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    let changes = &v["results"]["models"][0]["changes"];
    assert_eq!(changes["baseline"]["pinned"], true, "{v}");
    assert_eq!(changes["baseline"]["run_id"], T1);
    let (s, _) = call(
        &st,
        post(
            "/v1/benchmark/history/pin",
            "model=ipcam-general&run_id=nope",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    let (s, _) = call(
        &st,
        post("/v1/benchmark/history/pin", "model=ipcam-general"),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);

    // Delete one run, then everything.
    let body = format!("model=ipcam-general&run_id={T1_FORM}");
    let (s, v) = call(&st, post("/v1/benchmark/history/delete", &body)).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let (_, v) = call(&st, get("/v1/benchmark/history")).await;
    assert_eq!(v["models"]["ipcam-general"].as_array().unwrap().len(), 1);
    let (s, _) = call(
        &st,
        post(
            "/v1/benchmark/history/delete",
            "model=ipcam-general&run_id=nope",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    for bad in ["", "run_id=x", "model=ipcam-general"] {
        let (s, _) = call(&st, post("/v1/benchmark/history/delete", bad)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}");
    }
    let (s, v) = call(&st, post("/v1/benchmark/history/delete", "all=1")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(v["message"].as_str().unwrap().contains("1 run(s)"), "{v}");
    let (_, v) = call(&st, get("/v1/benchmark/history")).await;
    assert_eq!(v["models"], serde_json::json!({}));
    // The empty file stays: the history is not seeded again.
    assert!(hist.exists());
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(
        v["results"]["models"][0]["changes"]["baseline"],
        serde_json::Value::Null
    );
}

/// B1: an interval the rule before 0.3.1 made of one camera day (`low == high`, low
/// confidence) is not handed to the page; the file keeps it.
#[tokio::test]
async fn an_old_one_day_interval_is_not_shown() {
    let st = state();
    let hist = history_path(&results_path(&st.config_path));
    let mut h = History::seeded(Some(&results_with(T1, 40.0)));
    let goal = |low_confidence: bool| -> crate::benchmark::eval::tune::GoalSnap {
        serde_json::from_value(serde_json::json!({
            "optimize_for": "f1", "value": 0.8, "low": 0.8, "high": 0.8,
            "low_confidence": low_confidence,
        }))
        .unwrap()
    };
    let e = &mut h.models.get_mut("ipcam-general").unwrap()[0];
    e.devices[0].goal = Some(goal(true));
    e.devices[1].goal = Some(goal(false));
    h.save(&hist).unwrap();
    let before = std::fs::read_to_string(&hist).unwrap();
    let (_, v) = call(&st, get("/v1/benchmark/history")).await;
    let devices = &v["models"]["ipcam-general"][0]["devices"];
    assert_eq!(devices[0]["goal"]["value"], 0.8, "{v}");
    assert!(devices[0]["goal"]["low"].is_null(), "{v}");
    assert!(devices[0]["goal"]["high"].is_null(), "{v}");
    assert_eq!(devices[1]["goal"]["low"], 0.8, "a real result stays");
    assert_eq!(std::fs::read_to_string(&hist).unwrap(), before);
    // A run that says on how many days its objects are: three equal days are a real interval.
    let mut days = goal(true);
    days.object_days = Some(3);
    h.models.get_mut("ipcam-general").unwrap()[0].devices[0].goal = Some(days);
    h.save(&hist).unwrap();
    let (_, v) = call(&st, get("/v1/benchmark/history")).await;
    let g = &v["models"]["ipcam-general"][0]["devices"][0]["goal"];
    assert_eq!((&g["low"], &g["high"]), (&0.8.into(), &0.8.into()), "{v}");
}

/// P5: a goal metric of another goal than the newest one on that device is named, by the rule the
/// comparison of two runs has; a device the newest run lacks is judged by its own newest.
#[tokio::test]
async fn a_goal_metric_of_another_goal_is_named() {
    let st = state();
    let hist = history_path(&results_path(&st.config_path));
    let mut h = History::seeded(Some(&results_with(T1, 40.0)));
    let goal = |of: &str, classes: &[&str]| -> Option<crate::benchmark::eval::tune::GoalSnap> {
        let g = serde_json::json!({"optimize_for": of, "value": 0.8, "classes": classes});
        Some(serde_json::from_value(g).unwrap())
    };
    let list = h.models.get_mut("ipcam-general").unwrap();
    let mut e = list.remove(0);
    // Oldest first: (openvino:cpu, ort:cpu).
    for (k, goals) in [
        (goal("f2", &["person"]), goal("f1", &["person"])),
        (goal("f1", &["person", "car"]), goal("ap50", &["person"])),
        (goal("f1", &["person"]), None),
    ]
    .into_iter()
    .enumerate()
    {
        e.run_id = format!("r{k}");
        (e.devices[0].goal, e.devices[1].goal) = goals;
        list.push(e.clone());
    }
    let (old, mid) = (&list[0], &list[1]);
    let newest = &list[2];
    let judged = |a: &HistoryEntry, i: usize| {
        crate::benchmark::history::compare(a, newest)
            .metrics
            .into_iter()
            .find(|m| {
                m.metric == "goal" && m.device.as_deref() == Some(a.devices[i].device.as_str())
            })
            .unwrap()
            .why
    };
    assert_eq!(judged(old, 0), "another goal (F2 -> F1)");
    assert!(judged(mid, 0).starts_with("another goal"));
    h.save(&hist).unwrap();
    let (s, v) = call(&st, get("/v1/benchmark/history")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let of = |k: usize| v["comparability"]["ipcam-general"][k]["otherGoal"].clone();
    assert_eq!(of(0), serde_json::json!({}));
    assert_eq!(
        of(1),
        serde_json::json!({"openvino:cpu": "F1 over other classes"})
    );
    assert_eq!(
        of(2),
        serde_json::json!({"openvino:cpu": "F2", "ort:cpu": "F1"})
    );
}

/// A Grade with another accuracy weight than the newest run's is another goal, named by its weight.
#[tokio::test]
async fn a_grade_with_another_weight_is_named() {
    let st = state();
    let hist = history_path(&results_path(&st.config_path));
    let mut h = History::seeded(Some(&results_with(T1, 40.0)));
    let list = h.models.get_mut("ipcam-general").unwrap();
    let mut e = list.remove(0);
    // Oldest first; the first run is of a version that did not store the weight.
    for (k, weight) in [None, Some(0.6), Some(0.8)].into_iter().enumerate() {
        let mut goal = serde_json::json!({"optimize_for": "grade", "value": 2.4});
        if let Some(w) = weight {
            goal["accuracy_weight"] = w.into();
        }
        e.run_id = format!("r{k}");
        e.devices[0].goal = Some(serde_json::from_value(goal).unwrap());
        list.push(e.clone());
    }
    h.save(&hist).unwrap();
    let (s, v) = call(&st, get("/v1/benchmark/history")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let of = |k: usize| v["comparability"]["ipcam-general"][k]["otherGoal"].clone();
    assert_eq!(of(0), serde_json::json!({}));
    assert_eq!(
        of(1),
        serde_json::json!({"openvino:cpu": "Grade with accuracy weight 0.60"})
    );
    assert_eq!(of(2), serde_json::json!({}));
}

#[tokio::test]
async fn history_routes_refuse_remote_peers() {
    let st = state();
    let form = |uri: &str, body: &'static str| {
        Request::post(uri)
            .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
            .body(Body::from(body))
            .unwrap()
    };
    for req in [
        Request::get("/v1/benchmark/history")
            .body(Body::empty())
            .unwrap(),
        Request::get("/v1/benchmark/history/compare?model=a&a=1&b=2")
            .body(Body::empty())
            .unwrap(),
        form("/v1/benchmark/history/pin", "model=a&run_id=1"),
        form("/v1/benchmark/history/delete", "all=1"),
    ] {
        let uri = req.uri().to_string();
        // Not signed in (rewritten from "a remote peer": every address needs a sign-in now).
        let req = crate::server::test_util::anonymous(crate::server::test_util::from_peer(
            req,
            "10.0.0.5:40000",
        ));
        let resp = crate::server::router(st.clone())
            .oneshot(req)
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED, "{uri}");
    }
}

#[tokio::test]
async fn status_carries_history_fields() {
    let st = state();
    let path = results_path(&st.config_path);
    results_with(T2, 20.0).save(&path).unwrap();
    let (s, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["latest_run_id"], T2);
    let m = &v["results"]["models"][0];
    assert_eq!(m["run_id"], T2);
    assert_eq!(m["this_run"], true);
    assert_eq!(m["trust"]["level"], "medium", "{m}");
    // Seeded from these results: the first recorded run.
    assert_eq!(m["changes"]["baseline"], serde_json::Value::Null);
    assert_eq!(m["changes"]["comparable"], false);
    assert!(m["changes"]["summary"].is_string());
    assert_eq!(m["devices"][0]["runtime"], "openvino");
    assert_eq!(m["devices"][1]["runtime"], "onnxruntime");
    assert!(m["devices"][1]["trust"]["reasons"].is_array());
    let r = &v["ranking"][0];
    assert_eq!(r["device"], "openvino:cpu");
    assert_eq!(r["runtime"], "openvino");
    assert_eq!(r["best_tradeoff"], true);
    assert_eq!(r["this_run"], true);
    assert_eq!(r["trust"]["level"], "medium");
    assert!(r.get("recall").is_some() && r.get("threshold").is_some());
    let points = v["points"].as_array().unwrap();
    assert_eq!(points.len(), 2);
    assert_eq!(points[1]["best_tradeoff"], false);
    // A new history file changes the status (the cache key has its stamp).
    let older = results_with(T1, 40.0);
    let mut h = History::default();
    h.append(HistoryEntry::of(&older.models[0], &older));
    h.save(&history_path(&path)).unwrap();
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    let c = &v["results"]["models"][0]["changes"];
    assert_eq!(c["baseline"]["run_id"], T1, "{c}");
    assert_eq!(c["comparable"], true);
}

#[tokio::test]
async fn settings_rescore_the_saved_results() {
    use crate::benchmark::report::test_support::with_sweep;
    let st = state();
    let path = results_path(&st.config_path);
    let mut r = results_with(T2, 20.0);
    let curve = [(0.9, true), (0.6, true), (0.4, true), (0.3, false)];
    let m = &mut r.models[0];
    m.devices = vec![with_sweep(dev("openvino:cpu", 20.0, scene()), 3, &curve)];
    m.finish();
    r.save(&path).unwrap();
    // The objective of the results: nothing to re-rank.
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark/settings",
            "dataset=sample&threshold_objective=f1",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["regraded"], false);
    // Another objective: the saved advice follows it (no stored predictions: the grid).
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark/settings",
            "dataset=sample&threshold_objective=f2",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["regraded"], true, "{v}");
    assert!(v["message"].as_str().unwrap().contains("re-ranked"), "{v}");
    let saved = BenchmarkResults::load(&path).unwrap().unwrap();
    assert_eq!(saved.models[0].threshold.as_ref().unwrap().objective, "f2");
    let (_, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(v["results"]["models"][0]["threshold"]["objective"], "f2");
}

#[tokio::test]
async fn apply_answers_previous_values_for_undo() {
    let st = state();
    let cfg = || crate::config::Config::load(&st.config_path).unwrap();
    let apply = |body: &str| post("/v1/benchmark/apply", body);
    let thr = |body: &str| post("/v1/benchmark/apply-threshold", body);
    // Device: from the global device; Undo posts `global`.
    let (s, v) = call(&st, apply("model=dfine-s&device=ort%3Acpu")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["previous"]["dfine-s"], "global");
    let (s, v) = call(&st, apply("model=dfine-s&device=global")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["previous"]["dfine-s"], "ort:cpu");
    assert_eq!(cfg().models[1].device, None);
    // Threshold: from the global one; Undo posts `global` and clears the model's own.
    let (s, v) = call(&st, thr("model=dfine-s&threshold=0.4")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["previous"]["dfine-s"], "global");
    let (s, v) = call(&st, thr("model=dfine-s&threshold=0.3")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["previous"]["dfine-s"], "0.40");
    let (s, v) = call(&st, thr("model=dfine-s&threshold=0.40")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["previous"]["dfine-s"], "0.30");
    let (s, v) = call(&st, thr("model=dfine-s&threshold=global")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["previous"]["dfine-s"], "0.40");
    assert_eq!(v["changes"][0]["to"].as_f64().unwrap() as f32, 0.5);
    assert_eq!(cfg().models[1].confidence_threshold, None);
    // Nothing to clear: no change; an unknown model: 400.
    let (s, v) = call(&st, thr("model=dfine-s&threshold=global")).await;
    assert_eq!(s, StatusCode::OK);
    assert!(v["changes"].as_array().unwrap().is_empty());
    let (s, _) = call(&st, thr("model=zzz&threshold=global")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

/// N142: a history that does not load is an error of the History page, never one seeded from the last
/// results as if it were complete; the results themselves are answered all the same. One that loads
/// does not need the results. Nothing is written.
#[tokio::test]
async fn a_damaged_history_is_an_error_and_a_good_one_needs_no_results() {
    let st = state();
    let path = results_path(&st.config_path);
    let hist = history_path(&path);
    results_with(T2, 20.0).save(&path).unwrap();
    std::fs::write(&hist, "{ broken").unwrap();
    let compare = format!("/v1/benchmark/history/compare?model=ipcam-general&a={T1}&b={T2}");
    for uri in ["/v1/benchmark/history", compare.as_str()] {
        let (s, v) = call(&st, get(uri)).await;
        assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR, "{uri}: {v}");
        let why = v["message"].as_str().unwrap();
        assert!(why.contains(&hist.display().to_string()), "{uri}: {why}");
        assert_eq!(v["error"], v["message"], "{uri}");
    }
    let (s, v) = call(&st, get("/v1/benchmark")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(!v["results"]["models"].as_array().unwrap().is_empty());
    assert_eq!(std::fs::read_to_string(&hist).unwrap(), "{ broken");

    History::seeded(Some(&results_with(T1, 40.0)))
        .save(&hist)
        .unwrap();
    std::fs::write(&path, "{ broken").unwrap();
    let (s, v) = call(&st, get("/v1/benchmark/history")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["models"]["ipcam-general"][0]["run_id"], T1);
    let body = format!("model=ipcam-general&run_id={T1_FORM}&pinned=1");
    let (s, v) = call(&st, post("/v1/benchmark/history/pin", &body)).await;
    assert_eq!(s, StatusCode::OK, "{v}");
}

/// N142: without a history file an edit starts from the saved results. When those do not load it is
/// refused: an empty history would be saved, and a model's saved result gets into it only when a
/// run replaces or drops it.
#[tokio::test]
async fn an_edit_is_refused_when_the_results_it_starts_from_do_not_load() {
    let st = state();
    let path = results_path(&st.config_path);
    let hist = history_path(&path);
    std::fs::write(&path, "{ broken").unwrap();
    for (route, body) in [
        ("delete", "all=1"),
        ("delete", "model=dfine-s&all=1"),
        ("pin", "model=ipcam-general&run_id=1"),
    ] {
        let uri = format!("/v1/benchmark/history/{route}");
        let (s, v) = call(&st, post(&uri, body)).await;
        assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR, "{route} {body}: {v}");
        let why = v["message"].as_str().unwrap();
        assert!(why.contains("was not changed"), "{why}");
        assert!(why.contains("benchmark.json"), "{why}");
        assert!(!hist.exists(), "{route} {body}");
    }
}

/// F7: a field that is there but empty (an unset variable of a script) deletes nothing: without the
/// name, `all=1` means more than the script asked for.
#[tokio::test]
async fn a_delete_with_an_empty_name_deletes_nothing() {
    let st = state();
    let hist = history_path(&results_path(&st.config_path));
    let h = History::seeded(Some(&results_with(T1, 40.0)));
    h.save(&hist).unwrap();
    for (body, field) in [
        ("model=&all=1", "`model`"),
        ("model=+&all=1", "`model`"),
        ("model=ipcam-general&run_id=&all=1", "`run_id`"),
    ] {
        let (s, v) = call(&st, post("/v1/benchmark/history/delete", body)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {v}");
        assert!(v["message"].as_str().unwrap().contains(field), "{v}");
        let left = History::load(&hist).unwrap().unwrap();
        assert_eq!(left.models, h.models, "{body}");
    }
}

/// N155: a run scored on other labels than the newest still compares, and says that its accuracy
/// does not.
#[tokio::test]
async fn a_run_on_other_labels_says_so() {
    let st = state();
    let hist = history_path(&results_path(&st.config_path));
    let mut h = History::seeded(Some(&results_with(T1, 40.0)));
    let list = h.models.get_mut("ipcam-general").unwrap();
    let mut e = list.remove(0);
    let set = e.settings.datasets.first().cloned().unwrap_or("s".into());
    // Oldest first; the first run is of a version that did not record its labels.
    for (k, print) in [None, Some("a"), Some("b"), Some("b")]
        .into_iter()
        .enumerate()
    {
        e.run_id = format!("r{k}");
        e.settings.label_prints = print
            .map(|p| (set.clone(), p.to_string()))
            .into_iter()
            .collect();
        list.push(e.clone());
    }
    h.save(&hist).unwrap();
    let (s, v) = call(&st, get("/v1/benchmark/history")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let comp = v["comparability"]["ipcam-general"].as_array().unwrap();
    assert!(comp.iter().all(|c| c["comparable"] == true), "{v}");
    let of: Vec<&serde_json::Value> = comp.iter().map(|c| &c["otherLabels"]).collect();
    let changed = serde_json::json!("the images or their labels changed");
    let none = serde_json::Value::Null;
    assert_eq!(of, [&none, &none, &changed, &none]);
}
