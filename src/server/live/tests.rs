//! Tests of the live config ([`super`]): the Models card's writes, the cached answer of the config
//! poll and the texts of a threshold cell. A benchmark fixture other tests use is here too.

use super::*;
use crate::config::ModelConfig;
use crate::server::test_util::*;
use axum::body::Body;
use axum::http::Request;

fn cfg() -> Config {
    let mut c = Config {
        models: ["m", "n"]
            .iter()
            .map(|n| ModelConfig {
                name: Some(n.to_string()),
                path: format!("models/{n}.onnx").into(),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    c.models[0].confidence_threshold = Some(0.38);
    c.models[0].device_thresholds = [("ort:coreml".to_string(), 0.3)].into();
    c.normalize();
    c
}

fn form(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    let mut f: Vec<(String, String)> = vec![
        ("enabled".into(), "m".into()),
        ("enabled".into(), "n".into()),
    ];
    f.extend(pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())));
    f
}

fn edit(c: &Config, pairs: &[(&str, &str)]) -> anyhow::Result<Config> {
    let mut c = c.clone();
    models_card_edit(&mut c, &form(pairs))?;
    Ok(c)
}

#[test]
fn card_object_filter_global_empty_and_list() {
    let c = cfg();
    let out = edit(&c, &[("object_filter.m", " Person, car ,")]).unwrap();
    assert_eq!(
        out.models[0].object_filter,
        Some(vec!["Person".to_string(), "car".to_string()])
    );
    assert_eq!(out.models[1].object_filter, None);
    // Empty = every class; `__global__` = no per-model filter.
    let all = edit(&out, &[("object_filter.m", "")]).unwrap();
    assert_eq!(all.models[0].object_filter, Some(vec![]));
    let global = edit(&all, &[("object_filter.m", "__global__")]).unwrap();
    assert_eq!(global.models[0].object_filter, None);
    // A field for another model leaves this one alone; nothing named is refused.
    assert_eq!(
        edit(&out, &[("object_filter.n", "dog")]).unwrap().models[0].object_filter,
        out.models[0].object_filter
    );
    assert!(edit(&c, &[("object_filter.m", " , ")]).is_err());
    assert!(edit(&c, &[("object_filter.zzz", "dog")]).is_err());
}

#[test]
fn card_threshold_with_a_device_key_writes_that_profile() {
    let c = cfg();
    // A new profile under the canonical key; the model default stays.
    let out = edit(&c, &[("threshold.m", "0.34"), ("threshold_key.m", "CPU")]).unwrap();
    let m = &out.models[0];
    assert_eq!(m.confidence_threshold, Some(0.38));
    assert_eq!(
        m.device_thresholds,
        [
            ("openvino:cpu".to_string(), 0.34),
            ("ort:coreml".to_string(), 0.3)
        ]
        .into()
    );
    // Changing an existing one; another spelling of the same device replaces it.
    let out = edit(
        &c,
        &[("threshold.m", "0.25"), ("threshold_key.m", " ORT:CoreML ")],
    )
    .unwrap();
    assert_eq!(
        out.models[0].device_thresholds,
        [("ort:coreml".to_string(), 0.25)].into()
    );
    // Empty removes the profile (the device then uses the model default).
    let out = edit(
        &c,
        &[("threshold.m", ""), ("threshold_key.m", "ort:coreml")],
    )
    .unwrap();
    assert!(out.models[0].device_thresholds.is_empty());
    assert_eq!(out.models[0].confidence_threshold, Some(0.38));
    // Unchanged value: nothing changes.
    let out = edit(
        &c,
        &[("threshold.m", "0.30"), ("threshold_key.m", "ort:coreml")],
    )
    .unwrap();
    assert_eq!(out, c);
    // `auto` and nonsense are not one device; bad values are named.
    for key in ["auto", "vulkan"] {
        let e = format!(
            "{:#}",
            edit(&c, &[("threshold.m", "0.3"), ("threshold_key.m", key)]).unwrap_err()
        );
        assert!(e.contains("is not one device"), "{e}");
    }
    let e = format!(
        "{:#}",
        edit(
            &c,
            &[("threshold.m", "abc"), ("threshold_key.m", "ort:cpu")]
        )
        .unwrap_err()
    );
    assert!(e.contains("'abc' is not a number"), "{e}");
    let e = format!(
        "{:#}",
        edit(
            &c,
            &[("threshold.m", "1.5"), ("threshold_key.m", "ort:cpu")]
        )
        .unwrap_err()
    );
    assert!(e.contains("outside 0 to 1"), "{e}");
    let e = format!(
        "{:#}",
        edit(
            &c,
            &[("threshold.zz", "0.3"), ("threshold_key.zz", "ort:cpu")]
        )
        .unwrap_err()
    );
    assert!(e.contains("not one of the configured models"), "{e}");
}

#[test]
fn card_threshold_without_a_key_writes_the_model_threshold() {
    let c = cfg();
    for pairs in [
        vec![("threshold.n", "0.4")],
        vec![("threshold.n", "0.4"), ("threshold_key.n", "  ")],
    ] {
        let out = edit(&c, &pairs).unwrap();
        assert_eq!(out.models[1].confidence_threshold, Some(0.4));
        assert!(out.models[1].device_thresholds.is_empty());
    }
    let out = edit(&c, &[("threshold.m", "")]).unwrap();
    assert_eq!(out.models[0].confidence_threshold, None, "empty = global");
    assert_eq!(
        out.models[0].device_thresholds,
        c.models[0].device_thresholds
    );
}

#[test]
fn card_default_and_profile_removal() {
    let mut c = cfg();
    c.models[0]
        .device_thresholds
        .insert("openvino:gpu".into(), 0.2);
    // The default for other devices; the profile field for the shown device in the same post.
    let out = edit(
        &c,
        &[
            ("threshold_default.m", "0.45"),
            ("threshold.m", "0.30"),
            ("threshold_key.m", "ort:coreml"),
        ],
    )
    .unwrap();
    assert_eq!(out.models[0].confidence_threshold, Some(0.45));
    assert_eq!(out.models[0].device_thresholds.len(), 2);
    let out = edit(&c, &[("threshold_default.m", "")]).unwrap();
    assert_eq!(out.models[0].confidence_threshold, None);
    let e = format!(
        "{:#}",
        edit(&c, &[("threshold_default.m", "x")]).unwrap_err()
    );
    assert!(e.contains("default threshold for 'm'"), "{e}");
    // Remove (repeatable, any spelling); a removal wins over the shown device's value.
    let out = edit(
        &c,
        &[
            ("threshold.m", "0.30"),
            ("threshold_key.m", "ort:coreml"),
            ("profile_remove.m", "ort:coreml"),
            ("profile_remove.m", "GPU.0"),
            ("profile_remove.m", ""),
        ],
    )
    .unwrap();
    assert!(out.models[0].device_thresholds.is_empty());
    assert_eq!(out.models[0].confidence_threshold, Some(0.38));
    // Removing a profile that does not exist changes nothing.
    let out = edit(&c, &[("profile_remove.m", "ort:cpu")]).unwrap();
    assert_eq!(out, c);
}

/// Saves benchmark results for `ipcam-general` beside `state`'s config: the overall best
/// 0.35 on ort:coreml, per device 0.30 on ort:coreml and 0.34 on openvino:cpu.
pub(in crate::server) fn write_profiled_bench(state: &AppState) {
    let (mut results, _) = crate::benchmark::current::tests::advised_fixture();
    let m = &mut results.models[0];
    m.model = "ipcam-general".into();
    let a = m.threshold.as_mut().unwrap();
    let pick = |t: f32| {
        let mut p = a.best.clone().unwrap();
        p.threshold = t;
        Some(p)
    };
    a.by_device = vec![
        crate::benchmark::threshold::DevicePick {
            device: "ort:coreml".into(),
            best: pick(0.3),
        },
        crate::benchmark::threshold::DevicePick {
            device: "openvino:cpu".into(),
            best: pick(0.34),
        },
    ];
    results
        .save(&crate::benchmark::results_path(&state.config_path))
        .unwrap();
}

#[test]
fn payload_carries_the_per_device_thresholds() {
    let state = test_state_with(|c| {
        let m = &mut c.models[0];
        m.device = Some("openvino:cpu".into());
        m.confidence_threshold = Some(0.38);
        m.device_thresholds = [("openvino:cpu".to_string(), 0.3)].into();
    });
    write_profiled_bench(&state);
    let j = payload(&state);
    let m = &j["models"][0];
    assert_eq!(m["deviceThresholds"], json!({"openvino:cpu": 0.3}), "{m}");
    assert_eq!(m["thresholdKey"], "openvino:cpu");
    assert_eq!(m["thresholdSource"], "profile for openvino:cpu");
    assert_eq!(m["effectiveThreshold"], 0.3);
    assert_eq!(
        m["fallback"],
        json!({"value": 0.38, "source": "model default", "text": "0.38 model default"})
    );
    let by = &m["bench"]["byDevice"];
    assert_eq!(
        by,
        &json!([
            {"device": "ort:coreml", "p50Ms": null, "best": 0.3},
            {"device": "openvino:cpu", "p50Ms": null, "best": 0.34}
        ]),
        "{m}"
    );
    assert_eq!(m["bench"]["bestHere"], 0.34);
    assert_eq!(m["bench"]["bestThreshold"], 0.35);
    assert_eq!(m["bench"]["thresholdInUse"], false);
    // The other model has no profile: global, no benchmark.
    let n = &j["models"][1];
    assert_eq!(n["deviceThresholds"], json!({}));
    assert_eq!(n["fallback"]["source"], "global");
    assert!(n["bench"].is_null());
}

fn config_get(etag: Option<&str>) -> axum::http::Request<axum::body::Body> {
    let mut r = axum::http::Request::get("/v1/config").header(header::ACCEPT, "application/json");
    if let Some(e) = etag {
        r = r.header(header::IF_NONE_MATCH, e);
    }
    r.body(axum::body::Body::empty()).unwrap()
}

/// RR-C2: a poll with nothing changed builds nothing (304 or the same 200 from the cache),
/// and every input of the answer invalidates it: a save, an edit on disk, a file error,
/// what runs, the benchmark file, a worker's state.
#[tokio::test]
async fn config_answer_is_cached_until_an_input_changes() {
    let state = test_state();
    let (s, h, first) = call(&state, config_get(None)).await;
    assert_eq!(s, StatusCode::OK);
    let etag = h[header::ETAG].to_str().unwrap().to_string();
    assert_eq!(answers_built(&state), 1);
    for _ in 0..3 {
        let (s, h, b) = call(&state, config_get(Some(&etag))).await;
        assert_eq!((s, b.len()), (StatusCode::NOT_MODIFIED, 0));
        assert_eq!(h[header::ETAG].to_str().unwrap(), etag);
    }
    let (s, h, b) = call(&state, config_get(None)).await;
    assert_eq!((s, &b), (StatusCode::OK, &first));
    assert_eq!(h["x-config-revision"], "1");
    assert_eq!(answers_built(&state), 1, "an unchanged poll builds nothing");
    // The cached answer is what a fresh build gives.
    assert_eq!(
        serde_json::from_slice::<Value>(&b).unwrap(),
        payload(&state)
    );

    let mut built = 1;
    let mut etag = etag;
    let mut changed = async |what: &str, state: &Arc<AppState>| {
        let (s, h, _) = call(state, config_get(Some(&etag))).await;
        assert_eq!(s, StatusCode::OK, "{what}: a new answer");
        built += 1;
        assert_eq!(answers_built(state), built, "{what}: built once");
        let (s, _, _) = call(state, config_get(Some(h[header::ETAG].to_str().unwrap()))).await;
        assert_eq!(s, StatusCode::NOT_MODIFIED, "{what}: then cached again");
        assert_eq!(answers_built(state), built);
        etag = h[header::ETAG].to_str().unwrap().to_string();
    };
    // A save (new revision).
    super::super::save_config(&state, "test", |c| {
        c.nms_iou = 0.45;
        Ok(())
    })
    .unwrap();
    changed("a save", &state).await;
    // An edit on disk, picked up by the poll.
    let mut other = Config::load(&state.config_path).unwrap();
    other.port = 4321;
    other.save(&state.config_path).unwrap();
    changed("an edit on disk", &state).await;
    // A file that does not validate: no new revision, but `fileError`.
    std::fs::write(&state.config_path, "{ not json").unwrap();
    changed("a file error", &state).await;
    // What runs, swapped by an apply.
    state.running.store(Arc::new(Config::default()));
    changed("what runs", &state).await;
    // The benchmark results.
    write_profiled_bench(&state);
    changed("the benchmark file", &state).await;
    // A worker's state.
    state.registry.workers()[0]
        .state
        .set_initializing("waiting for x");
    changed("a worker's state", &state).await;
}

/// U1: a client that polls with its ETag gets `fileError` and `fileNotice` when the config file
/// on disk is refused and loses them when it is repaired, though the revision stays the same.
/// Neither the text nor the file's path is in anything a request that is not signed in gets.
#[tokio::test]
async fn a_refused_file_comes_and_goes_for_a_poll_with_its_etag() {
    let state = test_state();
    super::super::save_config(&state, "test", |c| {
        c.port = 4000;
        Ok(())
    })
    .unwrap();
    let good = std::fs::read(&state.config_path).unwrap();
    let mut etag: Option<String> = None;
    let mut poll = async |status: StatusCode| -> Value {
        let (s, h, b) = call(&state, config_get(etag.as_deref())).await;
        assert_eq!(s, status);
        etag = Some(h[header::ETAG].to_str().unwrap().to_string());
        serde_json::from_slice(&b).unwrap_or_default()
    };
    let j = poll(StatusCode::OK).await;
    assert_eq!(
        (&j["fileError"], &j["fileNotice"]),
        (&Value::Null, &Value::Null)
    );
    let revision = j["revision"].clone();
    poll(StatusCode::NOT_MODIFIED).await;

    std::fs::write(&state.config_path, "{ not json").unwrap();
    let j = poll(StatusCode::OK).await;
    let path = state.config_path.display().to_string();
    assert!(j["fileError"].as_str().unwrap().contains(&path), "{j}");
    let notice = &j["fileNotice"];
    let line = notice["line"].as_str().unwrap().to_string();
    assert!(line.contains("cannot use it"), "{line}");
    assert!(notice["more"].as_array().unwrap().len() >= 3, "{notice}");
    let question = notice["saveQuestion"].as_str().unwrap();
    assert!(question.ends_with("Save anyway?"), "{question}");
    assert_eq!(notice["kind"], "error");
    assert_eq!(j["revision"], revision, "no change of the config");
    poll(StatusCode::NOT_MODIFIED).await;

    // Meanwhile, for everyone else.
    for uri in ["/v1/config", "/v1/status", "/login", "/setup"] {
        let req = Request::get(uri).body(Body::empty()).unwrap();
        let (_, _, b) = call(&state, anonymous(from_peer(req, REMOTE))).await;
        let text = String::from_utf8_lossy(&b);
        for secret in ["fileError", "fileNotice", "file-notice", &path, &line] {
            assert!(!text.contains(secret), "{uri} holds {secret}: {text}");
        }
    }
    // Every page of someone signed in has the banner's empty box.
    let req = Request::get("/").header("accept", "text/html");
    let (_, _, b) = call(&state, req.body(Body::empty()).unwrap()).await;
    assert!(String::from_utf8_lossy(&b).contains("id=\"file-notice\""));

    std::fs::write(&state.config_path, &good).unwrap();
    let j = poll(StatusCode::OK).await;
    assert_eq!(
        (&j["fileError"], &j["fileNotice"]),
        (&Value::Null, &Value::Null)
    );
    assert_eq!(j["revision"], revision);
    poll(StatusCode::NOT_MODIFIED).await;

    // A save over a refused file, by any route: every page says where the file is kept, until the
    // next error takes its place.
    std::fs::write(&state.config_path, "{ not json").unwrap();
    let up = state.config.update("training page", |c| {
        c.port = 4001;
        Ok(())
    });
    let copy = up.unwrap().kept.unwrap().copy.display().to_string();
    let j = poll(StatusCode::OK).await;
    let notice = &j["fileNotice"];
    assert_eq!(
        (&notice["kind"], &notice["saveQuestion"], &j["fileError"]),
        (&json!("replaced"), &Value::Null, &Value::Null)
    );
    assert!(notice["line"].as_str().unwrap().contains(&copy), "{notice}");
    poll(StatusCode::NOT_MODIFIED).await;
    std::fs::write(&state.config_path, "{ not json either").unwrap();
    assert_eq!(poll(StatusCode::OK).await["fileNotice"]["kind"], "error");
}

/// N65: a misspelled setting is on every page of someone signed in, by name only, and comes and goes
/// for a poll with its ETag though no setting changes. An error or a replaced file comes first.
/// Nobody else gets the name.
#[tokio::test]
async fn an_unknown_setting_comes_and_goes_for_a_poll_with_its_etag() {
    fn port(port: u16) -> impl FnOnce(&mut Config) -> anyhow::Result<()> {
        move |c| {
            c.port = port;
            Ok(())
        }
    }
    let state = test_state();
    super::super::save_config(&state, "test", port(4000)).unwrap();
    let good = std::fs::read_to_string(&state.config_path).unwrap();
    let odd = good.replacen('{', "{\"confidence_treshold\": \"hunter2\",", 1);
    let mut etag: Option<String> = None;
    let mut poll = async |status: StatusCode| -> Value {
        let (s, h, b) = call(&state, config_get(etag.as_deref())).await;
        assert_eq!(s, status);
        etag = Some(h[header::ETAG].to_str().unwrap().to_string());
        assert!(!String::from_utf8_lossy(&b).contains("hunter2"));
        serde_json::from_slice(&b).unwrap_or_default()
    };
    let j = poll(StatusCode::OK).await;
    assert_eq!(j["fileNotice"], Value::Null);
    let revision = j["revision"].clone();

    std::fs::write(&state.config_path, &odd).unwrap();
    let j = poll(StatusCode::OK).await;
    let notice = &j["fileNotice"];
    assert_eq!(
        (&notice["kind"], &notice["saveQuestion"], &j["fileError"]),
        (&json!("unknown"), &Value::Null, &Value::Null)
    );
    let line = notice["line"].as_str().unwrap().to_string();
    assert!(line.contains("\"confidence_treshold\""), "{line}");
    let more = notice["more"].to_string();
    assert!(more.contains("did you mean"), "{more}");
    assert_eq!(j["revision"], revision, "no change of the config");
    poll(StatusCode::NOT_MODIFIED).await;

    // Meanwhile, for everyone else.
    for uri in ["/v1/config", "/v1/status", "/login", "/setup"] {
        let req = Request::get(uri).body(Body::empty()).unwrap();
        let (_, _, b) = call(&state, anonymous(from_peer(req, REMOTE))).await;
        let text = String::from_utf8_lossy(&b);
        for secret in ["fileNotice", "treshold", "hunter2"] {
            assert!(!text.contains(secret), "{uri} holds {secret}: {text}");
        }
    }

    std::fs::write(&state.config_path, "{ not json").unwrap();
    assert_eq!(poll(StatusCode::OK).await["fileNotice"]["kind"], "error");
    std::fs::write(&state.config_path, &odd).unwrap();
    assert_eq!(poll(StatusCode::OK).await["fileNotice"]["kind"], "unknown");
    std::fs::write(&state.config_path, &good).unwrap();
    assert_eq!(poll(StatusCode::OK).await["fileNotice"], Value::Null);
    std::fs::write(&state.config_path, &odd).unwrap();
    assert_eq!(poll(StatusCode::OK).await["fileNotice"]["kind"], "unknown");
    super::super::save_config(&state, "test", port(4001)).unwrap();
    assert_eq!(poll(StatusCode::OK).await["fileNotice"], Value::Null);

    std::fs::write(&state.config_path, "{ not json").unwrap();
    super::super::save_config(&state, "test", port(4002)).unwrap();
    std::fs::write(&state.config_path, &odd).unwrap();
    let j = poll(StatusCode::OK).await;
    assert_eq!(j["fileNotice"]["kind"], "replaced");
}

/// The minimal answer (a request that is not signed in) is cached as well, and follows the
/// store.
#[tokio::test]
async fn minimal_answer_is_cached() {
    let state = test_state();
    let remote = |etag: Option<&str>| anonymous(from_peer(config_get(etag), REMOTE));
    let (s, h, b) = call(&state, remote(None)).await;
    assert_eq!(s, StatusCode::OK);
    let j: Value = serde_json::from_slice(&b).unwrap();
    assert!(j.get("config").is_none(), "{j}");
    let etag = h[header::ETAG].to_str().unwrap().to_string();
    let (s, _, _) = call(&state, remote(Some(&etag))).await;
    assert_eq!(s, StatusCode::NOT_MODIFIED);
    assert_eq!(
        answers_built(&state),
        0,
        "no full answer when not signed in"
    );
    super::super::save_config(&state, "test", |c| {
        c.port = 4000;
        Ok(())
    })
    .unwrap();
    let (s, _, b) = call(&state, remote(Some(&etag))).await;
    assert_eq!(s, StatusCode::OK);
    let j: Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(
        (j["revision"].as_u64(), j["pendingCount"].as_u64()),
        (Some(2), Some(1))
    );
}

/// RR-Q3 end to end: while a save from a page is inside its file write (holding
/// `apply_lock` and the store's writer lock), `GET /v1/config` (full and minimal) and the
/// request handlers' config reads answer with the previous config; after it, the new one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn config_poll_does_not_wait_for_a_save() {
    const STEP: std::time::Duration = std::time::Duration::from_secs(20);
    let state = test_state();
    // Write the file once, so the parked save below is a change.
    let (s, _, _) = call(&state, config_get(None)).await;
    assert_eq!(s, StatusCode::OK);
    let (entered_tx, entered) = std::sync::mpsc::channel();
    let (release, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = Mutex::new(release_rx);
    state.config.set_write_hook(Some(Arc::new(move || {
        entered_tx.send(()).unwrap();
        release_rx
            .lock_recover()
            .recv_timeout(STEP)
            .expect("released");
    })));
    let saver = {
        let state = state.clone();
        std::thread::spawn(move || {
            super::super::save_config(&state, "config page", |c| {
                c.port = 4000;
                Ok(())
            })
            .unwrap()
        })
    };
    tokio::task::spawn_blocking(move || entered.recv_timeout(STEP))
        .await
        .unwrap()
        .expect("the save reached its write");
    assert!(
        state.apply_lock.try_lock().is_err(),
        "the save holds apply_lock"
    );
    let polls = async {
        let full = call(&state, config_get(None)).await;
        let minimal = call(&state, from_peer(config_get(None), REMOTE)).await;
        (full, minimal, state.config_read().port)
    };
    let ((full, minimal, port), _) = (
        tokio::time::timeout(STEP, polls)
            .await
            .expect("a poll waited for the save"),
        (),
    );
    assert_eq!(full.0, StatusCode::OK);
    let j: Value = serde_json::from_slice(&full.2).unwrap();
    assert_eq!(j["revision"], 1);
    assert_eq!(j["config"]["port"], crate::DEFAULT_PORT);
    let j: Value = serde_json::from_slice(&minimal.2).unwrap();
    assert_eq!(j["revision"], 1);
    assert_eq!(port, crate::DEFAULT_PORT);
    release.send(()).unwrap();
    let msg = tokio::task::spawn_blocking(move || saver.join().unwrap())
        .await
        .unwrap();
    assert!(msg.starts_with("Saved to "), "{msg}");
    let (_, _, b) = call(&state, config_get(None)).await;
    let j: Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(
        (j["revision"].as_u64(), j["config"]["port"].as_u64()),
        (Some(2), Some(4000))
    );
    state.config.set_write_hook(None);
}

/// Work and bytes per `GET /v1/config` poll (run with `--ignored --nocapture`). What the polls answer
/// is checked by [`config_answer_is_cached_until_an_input_changes`].
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "a measurement: prints what a poll costs"]
async fn measure_config_poll() {
    use axum::body::Body;
    use axum::http::Request;
    let state = test_state();
    write_profiled_bench(&state);
    let get = |etag: Option<String>| {
        let mut r = Request::get("/v1/config").header(header::ACCEPT, "application/json");
        if let Some(e) = etag {
            r = r.header(header::IF_NONE_MATCH, e);
        }
        r.body(Body::empty()).unwrap()
    };
    let (s, h, b) = call(&state, get(None)).await;
    assert_eq!(s, StatusCode::OK);
    let etag = h[header::ETAG].to_str().unwrap().to_string();
    let n = 500;
    let t = std::time::Instant::now();
    let mut bytes = 0;
    for _ in 0..n {
        let (s, _, b) = call(&state, get(Some(etag.clone()))).await;
        assert_eq!(s, StatusCode::NOT_MODIFIED);
        bytes += b.len();
    }
    let per_304 = t.elapsed() / n;
    let t = std::time::Instant::now();
    for _ in 0..n {
        let (s, _, _) = call(&state, get(None)).await;
        assert_eq!(s, StatusCode::OK);
    }
    let per_200 = t.elapsed() / n;
    let t = std::time::Instant::now();
    for _ in 0..n {
        std::hint::black_box(payload(&state).to_string());
    }
    let per_build = t.elapsed() / n;
    let t = std::time::Instant::now();
    for _ in 0..n {
        let r = Request::get("/static/no-such-file")
            .body(Body::empty())
            .unwrap();
        std::hint::black_box(call(&state, r).await);
    }
    let per_route = t.elapsed() / n;
    println!(
        "full body {} bytes; 304 poll {per_304:?} ({} body bytes); 200 poll {per_200:?}; \
             build+stringify {per_build:?}; test router round trip alone {per_route:?}; \
             answers built over {} polls: {}",
        b.len(),
        bytes / n as usize,
        2 * n + 1,
        answers_built(&state)
    );
}

#[test]
fn threshold_cell_texts() {
    let c = cfg();
    let cell = ThresholdCell::new(&c.models[0], 0.5, "ort:coreml");
    assert_eq!((cell.profile, cell.effective()), (Some(0.3), 0.3));
    assert_eq!(cell.source_text(), "profile");
    assert_eq!(cell.placeholder(), "0.38 model default");
    let cell = ThresholdCell::new(&c.models[0], 0.5, "openvino:cpu");
    assert_eq!(cell.source_text(), "model default 0.38");
    let cell = ThresholdCell::new(&c.models[1], 0.5, "");
    assert_eq!((cell.profile, cell.effective()), (None, 0.5));
    assert_eq!(cell.source_text(), "global 0.50");
    assert_eq!(device_key(Some("GPU")), "openvino:gpu");
    assert_eq!(device_key(Some("auto")), "");
    assert_eq!(device_key(None), "");
}

/// N142: a `benchmark.json` that does not load is no "No benchmark results yet." on the Config
/// page, which names the file and the reason. One that cannot be read now has the same stamp when it
/// can be read again: its answer is kept for [`UNREADABLE_KEPT`] only.
#[tokio::test]
async fn results_that_do_not_load_are_named_on_the_config_page() {
    let state = test_state_with(|c| *c = cfg());
    let path = crate::benchmark::results_path(&state.config_path);
    let page = async || get_text(&state, "/config").await.1;
    assert!(page().await.contains("No benchmark results yet."));

    std::fs::write(&path, "{ broken").unwrap();
    let html = page().await;
    assert!(!html.contains("No benchmark results yet."), "{html}");
    assert!(html.contains("benchmark results did not load"), "{html}");
    assert!(html.contains("benchmark.json"), "{html}");

    write_profiled_bench(&state);
    let html = page().await;
    assert!(html.contains("Last benchmark: "), "{html}");
}

/// See [`results_that_do_not_load_are_named_on_the_config_page`].
#[cfg(unix)]
#[test]
fn results_that_can_be_read_again_are_read_again() {
    use std::os::unix::fs::PermissionsExt;
    let state = test_state_with(|c| *c = cfg());
    write_profiled_bench(&state);
    let path = crate::benchmark::results_path(&state.config_path);
    let mode = |m| {
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(m)).unwrap();
    };
    let cache = Mutex::new(None);
    let start = Instant::now();
    let error = |now| {
        let summary = bench_summary_at(&cache, &path, now);
        summary.as_ref().as_ref().unwrap().error.clone()
    };
    mode(0o000);
    if std::fs::read(&path).is_ok() {
        return; // root reads everything
    }
    let closed = error(start);
    mode(0o644);
    assert!(closed.unwrap().contains("cannot be read now"));
    assert!(error(start).is_some(), "not read again for every question");
    assert_eq!(error(start + UNREADABLE_KEPT), None);
}
