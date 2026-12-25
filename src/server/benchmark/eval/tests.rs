//! Tests of the evaluation endpoints ([`super`]): the answers' shapes, the view stamp and the
//! cache.

use super::super::tests::{call, get, post, state};
use super::*;

/// The synthetic results of the evaluation tests beside the state's config.
fn with_results(st: &AppState) {
    let (r, p) = crate::benchmark::eval::tests::fixture(10, 10);
    r.save(&results_path(&st.config_path)).unwrap();
    p.save(&preds_path(&st.config_path)).unwrap();
}

/// R4: a model reload on another device, or a new running threshold, is another cache key
/// for the Compare and Tune views (files and config unchanged).
#[test]
fn the_view_stamp_follows_the_models_now() {
    let st = state();
    let one = |running: Option<f32>, device: &str| {
        let mut now = HashMap::new();
        now.insert(
            "ipcam-general".to_string(),
            ModelNow::new(0.5, running, Some(device.into())),
        );
        now.insert(
            "dfine-s".to_string(),
            ModelNow::new(0.4, None, Some("ort:cpu".into())),
        );
        now
    };
    let base = stamp_of(&st, 7, &one(Some(0.5), "openvino:gpu"));
    assert_eq!(base, stamp_of(&st, 7, &one(Some(0.5), "openvino:gpu")));
    assert_ne!(
        base,
        stamp_of(&st, 7, &one(Some(0.5), "openvino:cpu")),
        "fallback"
    );
    assert_ne!(
        base,
        stamp_of(&st, 7, &one(Some(0.35), "openvino:gpu")),
        "threshold"
    );
    assert_ne!(
        base,
        stamp_of(&st, 7, &one(None, "openvino:gpu")),
        "unloaded"
    );
}

#[tokio::test]
async fn compare_tune_images_and_goal_answer_their_shapes() {
    let st = state();
    // Nothing yet: 404 with a message.
    let (s, v) = call(&st, get("/v1/benchmark/compare")).await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{v}");
    assert!(
        v["message"]
            .as_str()
            .unwrap()
            .contains("no benchmark results")
    );
    with_results(&st);
    let (s, v) = call(&st, get("/v1/benchmark/compare")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let rows = v["compare"]["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0]["model"], "ipcam-general");
    assert_eq!(rows[0]["rank"], 1);
    assert!(rows[0]["metric"]["low"].is_number());
    assert_eq!(v["compare"]["set"]["id"], "own");
    // Trying a goal does not save it.
    let (s, v) = call(
        &st,
        get("/v1/benchmark/compare?goal=ap50&budget=100&scene=day"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["compare"]["goal"]["metric"], "AP50");
    assert_eq!(v["compare"]["set"]["scene"], "day");
    assert_eq!(v["compare"]["rows"][2]["flags"]["tooSlow"], true);
    assert_eq!(
        st.config_read().benchmark.goal,
        crate::benchmark::eval::Goal::default()
    );
    for bad in ["goal=f3", "scene=dusk", "budget=-2", "tune_for=ap50"] {
        let (s, v) = call(&st, get(&format!("/v1/benchmark/compare?{bad}"))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}: {v}");
    }
    // Tune.
    let (s, v) = call(&st, get("/v1/benchmark/tune?model=dfine-s")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let t = &v["tune"];
    assert_eq!(t["grid"].as_array().unwrap().len(), 96);
    assert_eq!(t["device"], "ort:coreml");
    assert_eq!(t["saved"]["source"], "global");
    assert!(t["suggested"]["threshold"].is_number());
    assert_eq!(t["savable"], true);
    let (s, _) = call(&st, get("/v1/benchmark/tune")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _) = call(&st, get("/v1/benchmark/tune?model=nobody")).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    // Example frames.
    let (s, v) = call(
        &st,
        get("/v1/benchmark/tune/images?model=dfine-s&threshold=0.5&kind=fa&limit=3"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let frames = v["images"]["frames"].as_array().unwrap();
    assert_eq!(frames.len(), 3);
    assert!(frames[0]["preds"][0]["bbox"].is_array());
    for bad in [
        "threshold=2",
        "threshold=x",
        "kind=both&threshold=0.5",
        "limit=x&threshold=0.5",
    ] {
        let (s, _) = call(
            &st,
            get(&format!("/v1/benchmark/tune/images?model=dfine-s&{bad}")),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}");
    }
    // Saving a goal: validated, written with the legacy keys, the new ranking answered.
    let (s, v) = call(
        &st,
        post("/v1/benchmark/goal", "optimize_for=recall&tune_for=f1"),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    let (s, v) = call(
        &st,
        post(
            "/v1/benchmark/goal",
            "optimize_for=f2&classes=person&speed_budget_ms=250",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["goal"]["metric"], "F2");
    assert_eq!(v["ranking"]["rows"][0]["model"], "ipcam-general");
    let b = st.config_read().benchmark.clone();
    assert_eq!(b.goal.classes, ["person"]);
    assert_eq!(b.goal.speed_budget_ms, Some(250.0));
    assert_eq!(
        b.threshold_objective,
        crate::benchmark::threshold::Objective::F2
    );
    let text = std::fs::read_to_string(&st.config_path).unwrap();
    assert!(
        text.contains(r#""optimize_for": "f2""#) || text.contains(r#""optimize_for":"f2""#),
        "{text}"
    );
    // The saved goal is the compare default now; `none` clears the budget.
    let (_, v) = call(&st, get("/v1/benchmark/compare")).await;
    assert_eq!(v["compare"]["goal"]["metric"], "F2");
    let (s, _) = call(&st, post("/v1/benchmark/goal", "budget=none")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(st.config_read().benchmark.goal.speed_budget_ms, None);
    assert_eq!(st.config_read().benchmark.goal.classes, ["person"]);
}

/// The answers are bounded, keyed, and dropped once unread for the idle time (RA-098).
#[test]
fn the_cache_is_bounded_keyed_and_idle_dropped() {
    let c: &'static ViewCache = Box::leak(Box::new(IdleCache::with_capacity(
        CACHE_IDLE,
        CACHE_ENTRIES,
    )));
    for i in 0..(CACHE_ENTRIES + 5) {
        c.put(format!("k{i}"), Arc::new(serde_json::json!(i)));
    }
    assert_eq!(c.len(), CACHE_ENTRIES);
    assert!(c.get(&"k0".to_string()).is_none(), "the oldest went first");
    assert_eq!(
        c.get(&format!("k{}", CACHE_ENTRIES + 4)).as_deref(),
        Some(&serde_json::json!(CACHE_ENTRIES + 4))
    );
    c.put("k20".into(), Arc::new(serde_json::json!("new")));
    assert_eq!(
        c.get(&"k20".to_string()).as_deref(),
        Some(&serde_json::json!("new"))
    );
    assert_eq!(c.len(), CACHE_ENTRIES);
    // Computed once while it is read, then gone once nobody asked for the idle time.
    let made = std::cell::Cell::new(0);
    let make = || {
        made.set(made.get() + 1);
        Ok(serde_json::json!("answer"))
    };
    let a = cached_in(c, "view".into(), make).unwrap();
    let b = cached_in(c, "view".into(), make).unwrap();
    assert!(Arc::ptr_eq(&a, &b));
    assert_eq!(made.get(), 1);
    let later = std::time::Instant::now() + CACHE_IDLE;
    assert!(!c.sweep_at(later), "every entry idle: the sweeper ends");
    assert!(c.is_empty());
    assert_eq!(Arc::strong_count(&a), 2, "only the two handles here");
    cached_in(c, "view".into(), make).unwrap();
    assert_eq!(made.get(), 2, "computed again");
}
