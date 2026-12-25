//! Tests of `GET /v1/status` ([`super`]): the overall state of a mix of models, retried downloads,
//! and the threshold it reports.

use super::*;
use crate::config::Config;
use crate::metrics::{Metrics, ModelMetrics};
use crate::registry::{ModelRegistry, RuntimeInfo};
use crate::server::test_util::*;
use crate::worker::WorkerHandle;

fn state_with(models: &[(&str, ModelState)]) -> Arc<AppState> {
    let metrics = Metrics::new("0.0.0");
    let workers = models
        .iter()
        .map(|(n, s)| {
            let mm = Arc::new(ModelMetrics::new(*n, "CPU", ""));
            metrics.models.write().unwrap().push(mm.clone());
            let h = WorkerHandle::failed(*n, "x", mm);
            h.state.set(s.clone());
            h
        })
        .collect();
    let info = RuntimeInfo {
        openvino_version: "t".into(),
        available_devices: vec![],
        has_gpu: false,
    };
    let registry = ModelRegistry::from_handles(workers, Some(0), info);
    let dir = std::env::temp_dir().join(format!("bo_st_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    Arc::new(AppState::new(
        Arc::new(registry),
        Arc::new(metrics),
        Config::default(),
        dir.join("cfg.json"),
    ))
}

async fn get(state: &Arc<AppState>) -> (StatusCode, serde_json::Value) {
    let resp = readiness(State(state.clone())).await;
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

#[test]
fn overall_table() {
    use Kind::*;
    assert_eq!(overall(&[]), Overall::Failed);
    assert_eq!(overall(&[Failed]), Overall::Failed);
    assert_eq!(overall(&[Ready]), Overall::Ready);
    assert_eq!(overall(&[Ready, Lazy]), Overall::Ready);
    assert_eq!(overall(&[Lazy]), Overall::Ready);
    assert_eq!(overall(&[Ready, Failed]), Overall::Degraded);
    // QA-069: a usable model next to one still loading serves: degraded, 200.
    assert_eq!(overall(&[Ready, Initializing]), Overall::Degraded);
    assert_eq!(overall(&[Lazy, Initializing]), Overall::Degraded);
    assert_eq!(overall(&[Initializing]), Overall::Initializing);
    assert_eq!(overall(&[Failed, Initializing]), Overall::Initializing);
    assert_eq!(overall(&[Lazy, Failed, Initializing]), Overall::Degraded);
    assert_eq!(Overall::Degraded.http(), StatusCode::OK);
    assert_eq!(
        Overall::Initializing.http(),
        StatusCode::SERVICE_UNAVAILABLE
    );
}

/// What the tray makes of an answer: its health and status line, through the tray's own
/// parser and display model.
fn tray_view(code: StatusCode, body: &[u8]) -> (crate::tray::model::Health, String) {
    use crate::tray::model::{Inputs, display};
    use crate::tray::probe::{HttpStatus, parse_body};
    let report = parse_body(code.as_u16(), body).expect("the tray reads the answer");
    let http = HttpStatus::Answer(report);
    let d = display(&Inputs {
        service: Some(crate::service_ctl::ServiceState::Running),
        http: Some(&http),
        ..Inputs::default()
    });
    (d.health, d.status_line)
}

/// QA-206: the tray reads the labels this route writes. Real answers for ready, degraded,
/// initializing and failed models go through the tray's parser and display model; a lazy
/// model (no fake worker accepts while initializing) through an answer built from the same
/// labels. A label renamed on one side only fails here.
#[tokio::test]
async fn the_tray_reads_every_label() {
    use crate::tray::model::Health;
    let cases: [(&[(&str, ModelState)], Health); 4] = [
        (&[("a", ModelState::Ready)], Health::Ready),
        (
            &[
                ("a", ModelState::Ready),
                ("b", ModelState::Failed("x".into())),
            ],
            Health::Degraded,
        ),
        (&[("a", ModelState::Initializing)], Health::Starting),
        (&[("a", ModelState::Failed("boom".into()))], Health::Failed),
    ];
    for (models, want) in cases {
        let resp = readiness(State(state_with(models))).await;
        let code = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let (health, line) = tray_view(code, &bytes);
        assert_eq!(health, want, "{models:?}: {line}");
    }
    let (_, line) = tray_view(
        StatusCode::OK,
        &serde_json::to_vec(&json!({
            "status": overall(&[Kind::Ready, Kind::Lazy]).label(),
            "models": [
                {"name": "a", "state": Kind::Ready.label()},
                {"name": "b", "state": Kind::Lazy.label()},
            ],
        }))
        .unwrap(),
    );
    assert!(line.ends_with("2 models ready"), "{line}");
    let (health, line) = tray_view(
        StatusCode::OK,
        &serde_json::to_vec(&json!({
            "status": overall(&[Kind::Ready, Kind::Initializing]).label(),
            "models": [
                {"name": "a", "state": Kind::Ready.label()},
                {"name": "b", "state": Kind::Initializing.label()},
            ],
        }))
        .unwrap(),
    );
    assert_eq!(health, Health::Degraded);
    assert!(line.ends_with("1 of 2 models loading"), "{line}");
}

#[tokio::test]
async fn all_failed_is_503() {
    let (code, v) = get(&test_state()).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(v["status"], "failed");
    assert_eq!(v["ready"], false);
    assert_eq!(v["success"], true);
    assert_eq!(v["models"].as_array().unwrap().len(), 2);
    assert_eq!(v["models"][0]["state"], "failed");
}

#[tokio::test]
async fn no_models_is_failed() {
    let (code, v) = get(&state_with(&[])).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(v["status"], "failed");
}

#[tokio::test]
async fn ready_degraded_initializing() {
    let (code, v) = get(&state_with(&[("a", ModelState::Ready)])).await;
    assert_eq!(code, StatusCode::OK);
    assert_eq!(v["status"], "ready");
    assert_eq!(v["ready"], true);
    assert_eq!(v["generation"], 1);
    // Tests log to no file, so the file log is never capped here.
    assert_eq!(v["fileLogCapped"], false);
    assert_eq!(v["loading"], json!([]));

    let (code, v) = get(&state_with(&[
        ("a", ModelState::Ready),
        ("b", ModelState::Failed("boom".into())),
    ]))
    .await;
    assert_eq!(code, StatusCode::OK);
    assert_eq!(v["status"], "degraded");
    // The reason is for signed-in users and the log; the key stays.
    assert_eq!(v["models"][1]["detail"], serde_json::Value::Null);
    assert!(v["models"][1].as_object().unwrap().contains_key("detail"));
    assert!(!v.to_string().contains("boom"), "{v}");

    let (code, v) = get(&state_with(&[
        ("a", ModelState::Ready),
        ("b", ModelState::Initializing),
    ]))
    .await;
    // QA-069: "a" serves Blue Iris while "b" downloads or compiles.
    assert_eq!(code, StatusCode::OK);
    assert_eq!(v["status"], "degraded");
    assert_eq!(v["ready"], true);
    assert_eq!(v["models"][1]["state"], "initializing");
    assert_eq!(v["loading"], json!(["b"]));

    let (code, v) = get(&state_with(&[
        ("a", ModelState::Failed("boom".into())),
        ("b", ModelState::Initializing),
    ]))
    .await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(v["status"], "initializing");
    assert_eq!(v["ready"], false);
    assert_eq!(v["loading"], json!(["b"]));
}

/// A model that waits for a download shows the progress, and of a failed try that it is
/// tried again, never the error (also once the retry is due and not started yet).
#[tokio::test]
async fn a_retrying_download_is_shown_without_its_error() {
    use crate::resources::manager::State as Download;
    let state = state_with(&[("a", ModelState::Initializing)]);
    let worker = state.registry.workers().remove(0);
    let shown = async |d: Download| {
        worker
            .state
            .set_waiting_for_download(d.describe_for("OpenVINO runtime"));
        let (_, v) = get(&state).await;
        v["models"][0]["detail"].as_str().unwrap().to_string()
    };
    let progress = Download::Downloading {
        bytes: 18_000_000,
        total: 44_000_000,
    };
    assert_eq!(
        shown(progress).await,
        "downloading OpenVINO runtime 40% (18/44 MB)"
    );
    for retry_at in [1, u64::MAX / 2] {
        let text = shown(Download::Failed {
            error: "proxy http://user:pw@10.0.0.9 refused".into(),
            retry_at: Some(retry_at),
            attempts: 1,
        })
        .await;
        assert!(!text.contains("10.0.0.9"), "{text}");
        assert!(
            text.starts_with("download of OpenVINO runtime failed; retrying"),
            "{text}"
        );
    }
}

#[tokio::test]
async fn reports_the_threshold_of_the_loaded_device() {
    let state = state_with(&[("a", ModelState::Ready), ("b", ModelState::Ready)]);
    let workers = state.registry.workers();
    let mut m = crate::config::ModelConfig::default();
    m.device_thresholds.insert("openvino:cpu".into(), 0.3);
    workers[0].set_live(crate::worker::LiveSettings::for_model(
        &Config::default(),
        &m,
    ));
    *workers[0].device.write().unwrap() = Some(crate::backend::DeviceInfo {
        spec: "openvino:cpu".into(),
        ..crate::backend::DeviceInfo::default()
    });
    let (_, v) = get(&state).await;
    assert_eq!(v["models"][0]["threshold"], 0.3);
    assert_eq!(
        v["models"][0]["thresholdSource"],
        "profile for openvino:cpu"
    );
    // Not loaded: the fallback.
    assert_eq!(v["models"][1]["threshold"], 0.5);
    assert_eq!(v["models"][1]["thresholdSource"], "global");
}
