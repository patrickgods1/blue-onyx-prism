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

/// P1, P3: the Tune page's table (`picks=1`) holds per row what the combo's Tune view suggests on
/// the shown set for the tried goal, though Compare picks on the classes all its models know; a
/// result that is no configured model is listed and cannot be saved, on the card either.
#[tokio::test]
async fn the_picks_are_the_tune_views_and_only_for_configured_models() {
    let st = state();
    let (mut r, mut p) = crate::benchmark::eval::tests::two_label_spaces();
    // Beside the two models: an As served result, and a model the config does not have.
    for name in ["ipcam-general+served", "removed"] {
        let mut m = r.models[0].clone();
        m.model = name.into();
        r.models.push(m);
        for mut run in p
            .runs_of("ipcam-general")
            .into_iter()
            .cloned()
            .collect::<Vec<_>>()
        {
            run.model = name.into();
            p.runs.push(run);
        }
    }
    // P17: a model that trained on these images can be saved alone, and says why Save all leaves it.
    r.models[1].trained_on_share = Some(0.4);
    r.save(&results_path(&st.config_path)).unwrap();
    p.save(&preds_path(&st.config_path)).unwrap();
    let (_, plain) = call(&st, get("/v1/benchmark/compare?set=own")).await;
    assert!(plain.get("picks").is_none(), "only for who asks");
    // The fixture names no hardware, so it is another machine's: said beside the picks.
    assert!(plain.get("picksNote").is_none(), "only for who asks");
    let picks_note = async || {
        let uri = "/v1/benchmark/compare?set=own&picks=1";
        call(&st, get(uri)).await.1["picksNote"].clone()
    };
    let note = picks_note().await;
    let said = note.as_str().unwrap_or_default();
    assert!(
        said.starts_with("Note: the stored results were measured on other hardware ("),
        "{note}"
    );
    r.hardware = crate::benchmark::report::HardwareSummary::current();
    r.save(&results_path(&st.config_path)).unwrap();
    assert!(picks_note().await.is_null(), "results of this machine");
    let mut differs = false;
    let mut figures = Vec::new();
    for goal in ["f1", "f2", "ap50&tune_for=f2"] {
        let (s, v) = call(
            &st,
            get(&format!(
                "/v1/benchmark/compare?set=own&picks=1&goal={goal}"
            )),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let rows = v["compare"]["rows"].as_array().unwrap();
        let picks = v["picks"].as_array().unwrap();
        assert_eq!(rows.len(), picks.len());
        for (row, pick) in rows.iter().zip(picks) {
            let (m, d) = (row["model"].as_str().unwrap(), &row["device"]);
            assert_eq!((&row["model"], d), (&pick["model"], &pick["device"]));
            let uri = format!(
                "/v1/benchmark/tune?set=own&model={}&device={}&goal={goal}",
                m.replace('+', "%2B"),
                d.as_str().unwrap()
            );
            let (s, t) = call(&st, get(&uri)).await;
            assert_eq!(s, StatusCode::OK, "{uri}: {t}");
            let t = &t["tune"];
            assert_eq!(pick["threshold"], t["suggested"]["threshold"], "{goal} {m}");
            assert_eq!(pick["plateau"], t["suggested"]["plateau"], "{goal} {m}");
            assert_eq!(pick["notSavable"], t["notSavable"], "{goal} {m}");
            assert_eq!(pick["lowConfidence"], t["lowConfidence"], "{goal} {m}");
            assert_eq!(pick["trainedOn"], t["trainedOn"], "{goal} {m}");
            let trained = (m == "dfine-s").then_some(crate::benchmark::combos::PICK_TRAINED);
            assert_eq!(pick["trainedOn"].as_str(), trained, "{goal} {m}");
            // The figures are the tried goal's too: the same pick can suit two goals.
            let row_at = |x: &serde_json::Value| {
                let x = x.as_f64().unwrap();
                t["grid"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|g| (g["threshold"].as_f64().unwrap() - x).abs() < 1e-6)
                    .unwrap_or_else(|| panic!("{x} is on the grid"))
            };
            for (at, x) in [("atSuggested", "threshold"), ("atSaved", "saved")] {
                if pick[x].is_null() {
                    assert!(pick[at].is_null(), "{goal} {m}: {at}");
                    continue;
                }
                let g = row_at(&pick[x]);
                assert_eq!(pick[at]["value"], g["value"], "{goal} {m}: {at}");
                assert_eq!(pick[at]["fa100"], g["fa100"], "{goal} {m}: {at}");
                figures.push((goal, m.to_string(), d.to_string(), at, g["value"].clone()));
            }
            differs |= pick["threshold"] != row["confidence"];
            let why = pick["notSavable"].as_str().unwrap_or_default();
            match m {
                "ipcam-general+served" => {
                    assert!(
                        why.contains("save the threshold on ipcam-general itself"),
                        "{why}"
                    );
                    // It shows what is saved for the model.
                    assert_eq!(pick["saved"], 0.5);
                }
                "removed" => assert!(why.contains("no longer in the config"), "{why}"),
                _ => assert_eq!(why, "", "{m}"),
            }
            assert_eq!(t["savable"], why.is_empty(), "{m}");
        }
    }
    assert!(differs, "the fixture must tell the two class lists apart");
    // Picks for the saved goal (F1) instead of the tried one must not pass: some F2 differs.
    let apart = figures.iter().any(|a| {
        let same = |b: &&(&str, String, String, &str, serde_json::Value)| {
            (a.0, b.0) == ("f1", "f2") && (&a.1, &a.2, a.3) == (&b.1, &b.2, b.3)
        };
        figures.iter().filter(same).any(|b| a.4 != b.4)
    });
    assert!(
        apart,
        "the fixture must tell the two goals apart: {figures:?}"
    );
}

/// P4: the goal and the grade's accuracy weight are one save: both or nothing. The dialog posted
/// the weight after the goal, to a route that also checks the saved image folders, so with a folder
/// gone it said "Nothing changed" over a goal that was saved.
#[tokio::test]
async fn the_goal_and_the_weight_are_saved_together_or_not_at_all() {
    let st = state();
    let (mut r, p) = crate::benchmark::eval::tests::fixture(4, 10);
    r.models[0].devices[0] =
        crate::benchmark::report::test_support::graded("ort:coreml", 40.0, Some(0.8));
    r.save(&results_path(&st.config_path)).unwrap();
    p.save(&preds_path(&st.config_path)).unwrap();
    crate::server::save_config(&st, "test", |c| {
        c.benchmark.datasets = vec![crate::config::DatasetRef::Id("dir:/not/there".into())];
        Ok(())
    })
    .unwrap();
    let before = st.config_read().clone();
    let revision = st.config.revision();
    let save = |body: &str| post("/v1/benchmark/goal", body);
    for bad in ["1.2", "-0.1", "x", "NaN"] {
        let (s, v) = call(
            &st,
            save(&format!("optimize_for=grade&accuracy_weight={bad}")),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}: {v}");
        assert!(
            v["message"].as_str().unwrap().contains("accuracy_weight"),
            "{v}"
        );
        assert_eq!(*st.config_read(), before, "{bad}");
    }
    let (s, v) = call(&st, save("optimize_for=grade&accuracy_weight=0.9")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let b = st.config_read().benchmark.clone();
    assert_eq!(b.goal.optimize_for.to_string(), "grade");
    assert!((b.weights.accuracy_share() - 0.9).abs() < 1e-9);
    assert_eq!(st.config.revision(), revision + 1, "one save");
    // The saved results follow the new weight, as the settings do it.
    assert!(v["message"].as_str().unwrap().contains("re-ranked"), "{v}");
    // Without a weight the weight stays.
    let (s, v) = call(&st, save("optimize_for=f1")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!((st.config_read().benchmark.weights.accuracy_share() - 0.9).abs() < 1e-9);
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
