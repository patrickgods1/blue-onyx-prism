//! Tests of applying a changed config ([`super`]): the forms, stale pages, the config endpoint and
//! what a restart is asked for.

use super::*;

use crate::server::test_util::*;

use crate::cli::LogReloadHandle;
use crate::config::{Config, LogLevel};

use axum::http::{StatusCode, header};

use super::super::config_page::ConfigView;
use axum::body::Body;
use axum::http::Request;
use std::sync::Arc;
use std::time::Duration;

/// The main form as a browser posts it from a page rendered from `c`, with the user's
/// `edits`.
fn server_form_body(c: &Config, edits: &[(&str, &str)]) -> String {
    let view = serde_json::to_value(ConfigView::from_config(c)).unwrap();
    let mut pairs: Vec<(String, String)> = Vec::new();
    for (k, v) in view.as_object().unwrap() {
        match v {
            serde_json::Value::Bool(true) => pairs.push((k.clone(), "on".into())),
            serde_json::Value::String(s) => pairs.push((k.clone(), s.clone())),
            _ => {}
        }
    }
    for (k, v) in edits {
        pairs.retain(|(x, _)| x != k);
        pairs.push((k.to_string(), v.to_string()));
    }
    pairs.push(("download_settings".into(), "1".into()));
    pairs
        .iter()
        .map(|(k, v)| format!("{}={}", urlencode(k), urlencode(v)))
        .collect::<Vec<_>>()
        .join("&")
}

fn post_json(uri: &str, body: &str) -> Request<Body> {
    Request::post(uri)
        .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
        .header(header::ACCEPT, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn first_model(state: &AppState) -> (Option<String>, Option<f32>) {
    let c = state.config_read();
    (c.models[0].device.clone(), c.models[0].confidence_threshold)
}

/// Last write wins: a Config page opened before a Benchmark apply and saved afterwards
/// writes what it shows (no 409, no merge); the change log records both writes. The page
/// no longer carries a `base`, and one posted by an old cached page is ignored.
#[tokio::test]
async fn stale_config_page_last_write_wins() {
    let state = test_state();
    state.config.update("test", |_| Ok(())).unwrap();
    let (_, page) = get_text(&state, "/config").await;
    assert!(!page.contains("name=\"base\""), "{page}");
    assert!(!page.contains("resolve_all"), "{page}");
    let stale = state.config_read().clone();
    let (s, _, b) = call(
        &state,
        post_form(
            "/v1/benchmark/apply",
            "model=ipcam-general&device=openvino:cpu",
            false,
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    let (s, _, b) = call(
        &state,
        post_form(
            "/v1/benchmark/apply-threshold",
            "model=ipcam-general&threshold=0.35",
            false,
        ),
    )
    .await;
    let text = String::from_utf8(b).unwrap();
    assert_eq!(s, StatusCode::OK, "{text}");
    // Rounded in the API answer (was 0.3499999940395355).
    assert!(text.contains("\"to\":0.35"), "{text}");
    assert!(!text.contains("0.34999"), "{text}");
    let applied = (Some("openvino:cpu".to_string()), Some(0.35));
    assert_eq!(first_model(&state), applied);

    // The stale main form (its models JSON predates the apply) overwrites the model entry.
    let body = server_form_body(&stale, &[("port", "4000")]);
    let body = format!("{body}&base=%7B%7D&base_revision=1");
    let (s, _, b) = call(&state, post_json("/config", &body)).await;
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(s, StatusCode::OK, "{j}");
    assert_eq!(j["success"], true);
    assert_eq!(state.config_read().port, 4000);
    assert_eq!(first_model(&state), (None, None));
    let file = Config::load(&state.config_path).unwrap();
    assert_eq!(file, *state.config_read());
    let last = state.config.changes(1).pop().unwrap();
    assert_eq!(last.source, "config page");
    assert!(
        last.summary.contains("Port \u{2192} 4000"),
        "{}",
        last.summary
    );
    assert!(
        last.summary.contains("device \u{2192} global"),
        "{}",
        last.summary
    );

    // The Models card writes its rows as posted.
    let evil = urlencode("<b>evil</b>");
    let card = format!(
        "enabled=ipcam-general&enabled={evil}&default_model=ipcam-general&device.ipcam-general=\
             ort:cpu&device.{evil}=&threshold.ipcam-general=&threshold.{evil}=0.6&action=save"
    );
    let (s, _, b) = call(&state, post_json("/config/models", &card)).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    assert_eq!(first_model(&state), (Some("ort:cpu".to_string()), None));
    assert_eq!(
        state.config_read().models[1].confidence_threshold,
        Some(0.6)
    );
    let last = state.config.changes(1).pop().unwrap();
    assert_eq!(last.source, "config page (Models card)");
}

#[tokio::test]
async fn forms_apply_as_submitted() {
    let state = test_state();
    let (s, _, _) = call(
        &state,
        post_form(
            "/config/models",
            "enabled=ipcam-general&device.ipcam-general=openvino:cpu&threshold.ipcam-general=0.456&action=save",
            true,
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        first_model(&state),
        (Some("openvino:cpu".to_string()), Some(0.46))
    );
}

/// The Models card's Night model select: set, rejected when it would chain, cleared; the
/// page lists the other model as an option.
#[tokio::test]
async fn models_card_sets_the_night_model() {
    let state = test_state();
    let evil = urlencode("<b>evil</b>");
    let form =
        format!("enabled=ipcam-general&enabled={evil}&night.ipcam-general={evil}&action=save");
    let (s, _, b) = call(&state, post_json("/config/models", &form)).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    assert_eq!(
        state.config_read().models[0].night_model.as_deref(),
        Some("<b>evil</b>")
    );
    // Live: no reload, nothing pending.
    let last = state.config.changes(1).pop().unwrap();
    assert!(last.summary.contains("night model"), "{}", last.summary);
    let (_, page) = get_text(&state, "/config").await;
    assert!(page.contains("name=\"night.ipcam-general\""), "{page}");
    assert!(
        page.contains("<option value=\"&#60;b&#62;evil&#60;/b&#62;\" selected>"),
        "{page}"
    );
    // A chain is rejected and keeps the config.
    let before = state.config_read().clone();
    let form =
        format!("enabled=ipcam-general&enabled={evil}&night.{evil}=ipcam-general&action=save");
    let (s, _, b) = call(&state, post_json("/config/models", &form)).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert!(
        j["message"].as_str().unwrap().contains("do not chain"),
        "{j}"
    );
    assert_eq!(*state.config_read(), before);
    // "" clears it.
    let form = format!("enabled=ipcam-general&enabled={evil}&night.ipcam-general=&action=save");
    let (s, _, _) = call(&state, post_json("/config/models", &form)).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(state.config_read().models[0].night_model, None);
}

/// The Night model select's "same model, night threshold": saves `night_threshold` without
/// a `night_model`, live; needs a value in range; another choice clears it.
#[tokio::test]
async fn models_card_sets_a_night_threshold_on_the_same_model() {
    let state = test_state();
    let save = |night: &str, thr: &str| {
        format!(
            "enabled=ipcam-general&night.ipcam-general={}&night_threshold.ipcam-general={thr}&action=save",
            urlencode(night)
        )
    };
    let (s, _, b) = call(&state, post_json("/config/models", &save("@self", "0.3"))).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    let m = state.config_read().models[0].clone();
    assert_eq!((m.night_model, m.night_threshold), (None, Some(0.3)));
    let last = state.config.changes(1).pop().unwrap();
    assert!(last.summary.contains("night threshold"), "{}", last.summary);
    let (_, page) = get_text(&state, "/config").await;
    assert!(page.contains("<option value=\"@self\" selected>"), "{page}");
    assert!(
        page.contains("name=\"night_threshold.ipcam-general\""),
        "{page}"
    );
    // Empty or out of range: refused, the config kept.
    for thr in ["", "1.5", "x"] {
        let (s, _, _) = call(&state, post_json("/config/models", &save("@self", thr))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{thr}");
        assert_eq!(state.config_read().models[0].night_threshold, Some(0.3));
    }
    // "none" clears it (a stale threshold field is ignored).
    let (s, _, _) = call(&state, post_json("/config/models", &save("", "0.3"))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(state.config_read().models[0].night_threshold, None);
}

/// SV-14: the Models card rejects a per-model threshold outside 0..=1 (the browser's
/// `max="1"` is not enforced by curl or a hand-typed value) and keeps the config.
#[tokio::test]
async fn models_card_rejects_out_of_range_threshold() {
    let state = test_state();
    let before = state.config_read().clone();
    for bad in ["1.5", "-1", "NaN", "abc"] {
        let form = format!(
            "enabled=ipcam-general&threshold.ipcam-general={}&action=save",
            urlencode(bad)
        );
        let (s, _, b) = call(&state, post_json("/config/models", &form)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}");
        let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
        let msg = j["message"].as_str().unwrap();
        assert!(msg.contains("threshold for 'ipcam-general'"), "{msg}");
        assert!(msg.contains("between 0 and 1"), "{msg}");
        assert_eq!(*state.config_read(), before, "{bad}");
    }
    for ok in ["0", "1"] {
        let form = format!("enabled=ipcam-general&threshold.ipcam-general={ok}&action=save");
        let (s, _, b) = call(&state, post_json("/config/models", &form)).await;
        assert_eq!(s, StatusCode::OK, "{ok}: {}", String::from_utf8_lossy(&b));
    }
}

#[tokio::test]
async fn config_endpoint_etag_pending_and_disk_changes() {
    let state = test_state();
    let get = |etag: Option<&str>| {
        let mut r = Request::get("/v1/config");
        if let Some(e) = etag {
            r = r.header(header::IF_NONE_MATCH, e);
        }
        r.body(Body::empty()).unwrap()
    };
    let (s, h, b) = call(&state, get(None)).await;
    assert_eq!(s, StatusCode::OK);
    let etag = h[header::ETAG].to_str().unwrap().to_string();
    assert!(etag.starts_with("W/\"1-"), "{etag}");
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(j["revision"], 1);
    assert_eq!(j["restartNeeded"], false);
    assert_eq!(j["models"][0]["name"], "ipcam-general");
    assert_eq!(j["models"][0]["running"]["present"], true);
    assert_eq!(j["models"][0]["running"]["threshold"], 0.5);
    assert_eq!(j["models"][0]["default"], true);
    assert!(j["forms"]["server"].get("base").is_none());
    assert_eq!(
        j["forms"]["server"]["view"]["port"],
        crate::DEFAULT_PORT.to_string()
    );
    // Unchanged: 304.
    let (s, h, b) = call(&state, get(Some(&etag))).await;
    assert_eq!(s, StatusCode::NOT_MODIFIED);
    assert!(b.is_empty());
    assert_eq!(h[header::ETAG].to_str().unwrap(), etag);

    // A change: new revision, applied live (no restart), the change log entry.
    let (s, _, _) = call(
        &state,
        post_form(
            "/v1/benchmark/apply-threshold",
            "model=ipcam-general&threshold=0.35",
            false,
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let (s, h, b) = call(&state, get(Some(&etag))).await;
    assert_eq!(s, StatusCode::OK);
    assert_ne!(h[header::ETAG].to_str().unwrap(), etag);
    let text = String::from_utf8(b).unwrap();
    assert!(text.contains("\"threshold\":0.35"), "{text}");
    assert!(!text.contains("0.34999"), "{text}");
    let j: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(j["revision"], 2);
    assert_eq!(j["restartNeeded"], false);
    assert_eq!(j["pendingCount"], 0);
    assert_eq!(j["models"][0]["restartNeeded"], false);
    // Running: what the worker uses, already the new threshold.
    assert_eq!(j["models"][0]["running"]["threshold"], 0.35);
    assert_eq!(j["models"][1]["restartNeeded"], false);
    assert_eq!(j["changes"][0]["source"], "benchmark apply-threshold");
    assert_eq!(
        j["changes"][0]["summary"],
        "ipcam-general threshold \u{2192} 0.35"
    );
    assert_eq!(j["changes"][0]["live"][0], "ipcam-general \u{b7} threshold");
    // The config file says 0.35, too.
    let file = std::fs::read_to_string(&state.config_path).unwrap();
    assert!(file.contains("\"confidence_threshold\": 0.35"), "{file}");
    let (_, home) = get_text(&state, "/").await;
    assert!(!home.contains("title=\"threshold"), "{home}");
    let (_, cfg) = get_text(&state, "/config").await;
    assert!(cfg.contains("value=\"0.35\" placeholder=\"0.50\""), "{cfg}");

    // Another process edits the file (the CLI, an editor): picked up on the next poll.
    std::thread::sleep(Duration::from_millis(20));
    let mut other = Config::load(&state.config_path).unwrap();
    other.port = 4321;
    other.save(&state.config_path).unwrap();
    let (_, _, b) = call(&state, get(None)).await;
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(j["revision"], 3);
    assert_eq!(j["changes"][1]["source"], "file changed on disk");
    assert_eq!(j["changes"][1]["summary"], "Port \u{2192} 4321");
    assert_eq!(
        j["pending"]["process"][0],
        "Port: 32168 \u{2192} 4321 (needs a process restart)"
    );
    assert_eq!(j["pendingCount"], 1);
    assert_eq!(state.config_read().port, 4321);
}

#[tokio::test]
#[allow(
    clippy::await_holding_lock,
    reason = "the test lock serializes the tests that set the process-wide zone"
)]
async fn log_level_writer_bumps_the_revision() {
    let _zone = crate::clock::TEST_LOCK.lock_recover();
    let mut st = Arc::try_unwrap(test_state()).ok().unwrap();
    let log = LogReloadHandle::detached(LogLevel::Info);
    st.log_reload = Some(log.clone());
    let state = Arc::new(st);
    let (s, _, _) = call(&state, post_form("/v1/logs/level", "level=debug", false)).await;
    assert_eq!((s, log.level()), (StatusCode::OK, LogLevel::Debug));
    let last = state.config.changes(1).pop().unwrap();
    assert_eq!((last.source.as_str(), last.revision), ("log level", 2));
    assert_eq!(last.summary, "Log level \u{2192} debug");
    // The log level applies now: no restart needed for it.
    let (_, _, b) = call(
        &state,
        Request::get("/v1/config").body(Body::empty()).unwrap(),
    )
    .await;
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(j["restartNeeded"], false);
}

/// A state on the fake runtime whose generation started without OpenVINO, which was put in
/// place since; its model is switched off.
fn state_with_a_new_runtime(dir: &std::path::Path) -> Arc<AppState> {
    use crate::resources::provision::Provisioner;
    use crate::resources::status::ResourcesCtx;
    let model = dir.join("m.onnx");
    std::fs::write(&model, b"fake").unwrap();
    // Any ONNX Runtime will do: the model's CPU fallback must not be missing.
    let ort = dir.join("onnxruntime").join("cpu");
    std::fs::create_dir_all(&ort).unwrap();
    std::fs::write(
        ort.join(crate::backend::libs::ort_library_file_name()),
        b"x",
    )
    .unwrap();
    let config = Config {
        download_dir: Some(dir.to_path_buf()),
        onnxruntime_dir: Some(ort),
        models: vec![crate::config::ModelConfig {
            name: Some("m".into()),
            path: model,
            device: Some("openvino:cpu".into()),
            enabled: false,
            ..Default::default()
        }],
        ..Default::default()
    };
    let provisioner = Arc::new(Provisioner::new());
    let provision = Arc::new(provisioner.prepare(&config, None));
    assert!(!provision.has_needs());
    let registry = crate::registry::ModelRegistry::fake_for_test(
        &config,
        Some(&provision),
        Default::default(),
        Default::default(),
    );
    let mut state = AppState::new(
        Arc::new(registry),
        Arc::new(crate::metrics::Metrics::new("0")),
        config,
        dir.join("cfg.json"),
    );
    state.resources = Some(ResourcesCtx {
        provisioner,
        provision,
        openvino_loaded: false,
        ort_loaded: None,
    });
    let openvino = dir.join("openvino");
    std::fs::create_dir_all(&openvino).unwrap();
    // This version: an older one would be updated, by a real download.
    let here = Platform::current();
    let version = catalog::openvino_runtime(here.os, here.arch)
        .unwrap()
        .version;
    std::fs::write(openvino.join("VERSION"), version).unwrap();
    Arc::new(state)
}

/// Whoever applies the change asks for the generation that loads the runtime: a save, which
/// says so, and a page's poll that finds the file edited.
#[test]
fn a_change_to_a_runtime_installed_since_the_start_restarts_the_server() {
    use std::sync::atomic::Ordering;
    let asked = |s: &AppState| {
        assert_eq!(
            s.restart.is_cancelled(),
            s.runtime_restart.load(Ordering::SeqCst)
        );
        s.restart.is_cancelled()
    };
    let on = |c: &mut Config| {
        c.models[0].enabled = true;
        Ok(())
    };
    let dir = crate::test_dirs::TempDir::new("apply-runtime");
    let state = state_with_a_new_runtime(&dir);
    let text = "The server restarts to load OpenVINO runtime (already installed).";
    let msg = crate::server::save_config(&state, "test", |c| {
        c.confidence_threshold = 0.61;
        Ok(())
    });
    assert!(!msg.unwrap().contains(text));
    assert!(!asked(&state), "no model was reloaded");
    let msg = crate::server::save_config(&state, "test", on).unwrap();
    assert!(msg.contains(text), "{msg}");
    assert!(asked(&state));
    state.registry.shutdown();

    let dir = crate::test_dirs::TempDir::new("apply-runtime");
    let state = state_with_a_new_runtime(&dir);
    state.config.update("test", on).unwrap();
    assert!(!asked(&state));
    crate::server::live::payload(&state);
    assert!(asked(&state));
    state.registry.shutdown();
}

/// That restart applies what waited for one, so the message asks for none by hand; only a
/// setting for the next process still waits.
#[test]
fn the_message_of_a_restart_for_a_runtime_asks_for_no_other() {
    for (port, rest) in [
        (None, ""),
        (Some(4321), "Restart the service or the program to apply"),
    ] {
        let dir = crate::test_dirs::TempDir::new("apply-runtime-message");
        let state = state_with_a_new_runtime(&dir);
        let msg = crate::server::save_config(&state, "test", |c| {
            c.models[0].enabled = true;
            c.intra_threads = 3;
            c.port = port.unwrap_or(c.port);
            Ok(())
        });
        let msg = msg.unwrap();
        assert!(!msg.contains("Downloading"), "{msg}");
        assert!(msg.contains("The server restarts to load"), "{msg}");
        assert!(msg.contains(rest), "{msg}");
        assert!(!msg.contains("Restart the server"), "{msg}");
        assert_eq!(msg.contains("still waits"), port.is_some(), "{msg}");
        state.registry.shutdown();
    }
}

/// A device applied from the benchmark page: its answer tells of the restart the save asked
/// for. (Without the feature `ort:cpu` runs on OpenVINO, so the first save asks already.)
#[cfg(feature = "onnxruntime")]
#[tokio::test]
async fn a_benchmark_device_on_an_installed_runtime_says_the_server_restarts() {
    let dir = crate::test_dirs::TempDir::new("apply-runtime-benchmark");
    let state = state_with_a_new_runtime(&dir);
    let on = |c: &mut Config| {
        c.models[0].enabled = true;
        c.models[0].device = Some("ort:cpu".into());
        Ok(())
    };
    let msg = crate::server::save_config(&state, "test", on).unwrap();
    assert!(!state.restart.is_cancelled(), "{msg}");
    assert!(!msg.contains("Downloading"), "a real download: {msg}");
    let form = "model=m&device=openvino:cpu";
    let (s, _, b) = call(&state, post_form("/v1/benchmark/apply", form, false)).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert!(state.restart.is_cancelled(), "{j}");
    let msg = j["message"].as_str().unwrap();
    let text =
        " The server restarts by itself to load a runtime a model needs (already installed).";
    assert!(msg.ends_with(text), "{msg}");
    assert_eq!(msg.matches("The server restarts").count(), 1, "{msg}");
    assert_eq!(j["restarting"], true);
    assert_eq!(j["needsRestart"], false);
    state.registry.shutdown();
}

/// N61: a device saved on the Tune step that needs a download says so, also with `auto_download`
/// off: the person picked the device.
#[cfg(feature = "onnxruntime")]
#[tokio::test]
async fn a_benchmark_device_that_needs_a_download_names_it() {
    let dir = crate::test_dirs::TempDir::new("apply-download-benchmark");
    // Held until the download thread has stopped: the queued download waits, so nothing is fetched.
    let downloads = crate::resources::manager::DownloadLock::try_acquire(&dir).unwrap();
    assert!(downloads.is_some());
    let state = state_with_a_new_runtime(&dir);
    let mut running = (*state.running()).clone();
    running.auto_download = false;
    state.running.store(Arc::new(running));
    let on = |c: &mut Config| {
        c.auto_download = false;
        c.models[0].enabled = true;
        c.models[0].device = Some("ort:cpu".into());
        Ok(())
    };
    let msg = crate::server::save_config(&state, "test", on).unwrap();
    assert!(!msg.contains("Downloading"), "{msg}");
    std::fs::remove_dir_all(dir.join("openvino")).unwrap();
    let form = "use=openvino%3Acpu%7Cm";
    let (s, _, b) = call(
        &state,
        post_form("/v1/benchmark/apply-profiles", form, false),
    )
    .await;
    // Before anything here can fail and let go of the lock with the download still queued.
    let ctx = state.resources.as_ref().unwrap();
    ctx.provisioner
        .stop_for_exit(std::time::Instant::now() + Duration::from_secs(20));
    drop(downloads);
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    let msg = j["message"].as_str().unwrap();
    let (_, download) = msg.split_once(" Downloading ").expect(msg);
    assert!(download.starts_with("OpenVINO"), "{msg}");
    assert!(!msg.contains("no restart needed"), "{msg}");
    assert_eq!(j["restarting"], false);
    assert_eq!(j["needsRestart"], false);
    state.registry.shutdown();
}
