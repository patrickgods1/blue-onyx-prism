//! Tests of the device snapshot ([`super`]): `GET /v1/devices`, the memory readings, and what the
//! pages say of the devices.

use crate::server::test_util::*;

use axum::http::{StatusCode, header};

use axum::body::Body;
use axum::http::Request;

#[tokio::test]
async fn devices_endpoint_and_pages() {
    let state = test_state();
    let (s, h, b) = call(
        &state,
        Request::get("/v1/devices").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(
        h[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("application/json")
    );
    let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(v["success"], true);
    assert!(v["hardware"]["gpus"].is_array());
    assert!(v["gpuMemory"].is_array());
    assert_eq!(v["runtimes"]["openvino"]["version"], "2026.0.0-test");
    assert_eq!(v["runtimes"]["openvino"]["devices"][0], "CPU");
    let opts = v["selection"]["options"].as_array().unwrap();
    let cpu = opts
        .iter()
        .find(|o| o["spec"] == "openvino:cpu")
        .expect("cpu option");
    assert_eq!(cpu["runnable"], true);
    assert!(opts.iter().any(|o| o["spec"] == "ort:cpu"));
    assert!(v["selection"]["auto"].is_array());
    assert_eq!(v["autoPick"], v["selection"]["auto"][0]);

    let (_, cfg) = get_text(&state, "/config").await;
    assert!(
        cfg.contains("<select name=\"device\" id=\"device\">"),
        "{cfg}"
    );
    assert!(cfg.contains("<option value=\"auto\""));
    assert!(cfg.contains("currently:"));
    let (_, home) = get_text(&state, "/").await;
    assert!(
        home.contains("ONNX Runtime") && home.contains("GPUs") && home.contains("auto would pick")
    );
}

#[test]
fn gpu_memory_lists_readings_with_their_models() {
    use crate::backend::vram::{Holder, MemoryKind, Source, VramReading};
    let r = VramReading {
        index: 1,
        name: "NVIDIA GeForce GTX 1070 Ti".into(),
        vendor: crate::backend::detect::GpuVendor::Nvidia,
        kind: MemoryKind::Dedicated,
        total_mb: 8192,
        free_mb: 6144,
        source: Source::Nvml,
    };
    let h = |adapter| Holder {
        model: "IPcam-general".into(),
        device: "ort:cuda:0".into(),
        adapter,
        held_mb: Some(410),
    };
    let v = super::gpu_memory_json(&[r], &[h(1), h(0)]);
    assert_eq!(v.as_array().unwrap().len(), 1);
    let g = &v[0];
    assert_eq!(g["index"], 1);
    assert_eq!(g["totalMb"], 8192);
    assert_eq!(g["freeMb"], 6144);
    assert_eq!(g["usedMb"], 2048);
    assert_eq!(g["kind"], "dedicated");
    assert_eq!(g["text"], "6.0 GB free of 8.0 GB");
    assert_eq!(g["models"].as_array().unwrap().len(), 1, "{g}");
    assert_eq!(g["models"][0]["heldMb"], 410);
    assert_eq!(super::gpu_memory_json(&[], &[]), serde_json::json!([]));
}

#[tokio::test]
async fn devices_report_the_hardware_profile() {
    let json = |b: &[u8]| serde_json::from_slice::<serde_json::Value>(b).unwrap();
    let state = test_state();
    let req = || Request::get("/v1/devices").body(Body::empty()).unwrap();
    let (s, _, b) = call(&state, req()).await;
    assert_eq!(s, StatusCode::OK);
    let p = &json(&b)["profile"];
    assert!(
        ["low", "mid", "high"].contains(&p["class"].as_str().unwrap()),
        "{p}"
    );
    assert_eq!(p["forced"], false);
    assert!(p["cores"].as_u64().unwrap() >= 1);
    assert!(p["preprocessThreads"].as_u64().unwrap() >= 1);
    assert!(p["inflight"].as_u64().unwrap() >= 1);
    assert!(p["gpuClass"].is_string());
    assert!(!p["recommendedSizes"].as_array().unwrap().is_empty());
    assert!(!p["reasons"].as_array().unwrap().is_empty());
    let (_, home) = get_text(&state, "/").await;
    assert!(home.contains("Hardware profile"), "{home}");

    let state = test_state_with(|c| {
        c.hardware_profile = crate::profile::HardwareProfile::High;
        c.preprocess_threads = 5;
    });
    let (_, _, b) = call(&state, req()).await;
    let p = &json(&b)["profile"];
    assert_eq!(p["class"], "high");
    assert_eq!(p["forced"], true);
    assert_eq!(p["preprocessThreads"], 5);
    assert_eq!(p["recommendedSizes"], serde_json::json!(["m", "l", "x"]));
    let (_, home) = get_text(&state, "/").await;
    assert!(home.contains("high-spec"), "{home}");
}

/// Apple silicon with the CoreML flavor loaded, as a generation records it at startup.
fn coreml_startup() -> crate::registry::StartupDevices {
    use crate::backend::select::{EpStatus, OpenVinoProbe, OrtProbe, RuntimeProbe};
    use crate::backend::spec::Target;
    crate::registry::StartupDevices {
        hardware: crate::backend::HardwareInfo::new("macos", "aarch64", Vec::new()),
        probe: RuntimeProbe {
            openvino: OpenVinoProbe::with_device_names(&["CPU".to_string()]),
            ort: OrtProbe::installed(
                "coreml",
                vec![
                    EpStatus::usable(Target::CoreMl),
                    EpStatus::usable(Target::Cpu),
                ],
            )
            .with_version("1.24.4"),
        },
        onnxruntime_version: Some("1.24.4".into()),
    }
}

/// While a worker compiles it holds the runtimes lock: `/v1/devices`, Home and Config answer
/// from the probe the generation recorded at startup (ONNX Runtime options runnable, `auto`
/// on CoreML), never the OpenVINO-only guess that called every `ort:*` option unavailable.
#[tokio::test]
async fn devices_answer_from_the_startup_probe_while_a_worker_compiles() {
    use std::sync::{Arc, mpsc};
    let dir = std::env::temp_dir().join(format!("bo_srv_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let startup = coreml_startup();
    // The live runtimes (a fake) differ from the startup facts, so each answer shows which
    // one it came from.
    let rt = crate::backend::Runtimes::fake(crate::backend::fake::FakeScript::new(1, (64, 64)));
    let registry = crate::registry::ModelRegistry::idle_for_test(rt, startup.clone());
    let config = crate::config::Config {
        download_dir: Some(dir.clone()),
        ..Default::default()
    };
    let state = Arc::new(crate::server::AppState::new(
        Arc::new(registry),
        Arc::new(crate::metrics::Metrics::new("0.0.0")),
        config,
        dir.join("cfg.json"),
    ));

    // A "compiling worker": holds the runtimes lock until told to stop.
    let runtimes = state.registry.runtimes().unwrap().clone();
    let (locked_tx, locked_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        let _held = runtimes.lock().unwrap();
        locked_tx.send(()).unwrap();
        let _ = release_rx.recv();
    });
    locked_rx.recv().unwrap();
    assert!(state.registry.runtimes().unwrap().try_lock().is_err());

    let snap = super::devices_snapshot(&state);
    assert_eq!(snap.probe, startup.probe);
    assert_eq!(snap.hardware, startup.hardware);
    let coreml = snap
        .selection
        .options
        .iter()
        .find(|o| o.spec.to_string() == "ort:coreml")
        .expect("ort:coreml option");
    assert!(coreml.runnable, "{coreml:?}");
    assert_eq!(
        snap.selection.auto_pick().map(|o| o.spec.to_string()),
        Some("ort:coreml".to_string())
    );
    assert!(
        snap.selection
            .options
            .iter()
            .filter(|o| o.spec.to_string().starts_with("ort:"))
            .all(|o| o.runnable),
        "{:?}",
        snap.selection.options
    );
    assert!(snap.auto_pick_label().starts_with("ort:coreml"));
    assert_eq!(
        super::super::pages::ort_version(&state.registry).as_deref(),
        Some("1.24.4")
    );

    let (s, _, b) = call(
        &state,
        Request::get("/v1/devices").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(v["autoPick"], "ort:coreml", "{v}");
    assert_eq!(v["hardware"]["os"], "macos");
    let (_, home) = get_text(&state, "/").await;
    assert!(home.contains("ort:coreml"), "{home}");
    let (_, cfg) = get_text(&state, "/config").await;
    assert!(cfg.contains("Auto \u{2014} currently: ort:coreml"), "{cfg}");
    assert!(!cfg.contains("ort:coreml \u{2014} not available"), "{cfg}");

    // Free again: the live runtimes answer (the fake has no ONNX Runtime).
    release_tx.send(()).unwrap();
    holder.join().unwrap();
    let snap = super::devices_snapshot(&state);
    assert_eq!(snap.probe, crate::backend::select::RuntimeProbe::default());
    assert_eq!(super::super::pages::ort_version(&state.registry), None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn force_cpu_note_on_home_and_config() {
    let state = test_state();
    state
        .config
        .update("test", |c| {
            c.force_cpu = true;
            c.device = "auto".into();
            Ok(())
        })
        .unwrap();
    let (_, home) = get_text(&state, "/").await;
    assert!(
        home.contains("Force CPU is on \u{2014} overrides device auto (would use "),
        "{home}"
    );
    let (_, cfg) = get_text(&state, "/config").await;
    assert!(cfg.contains("<select name=\"device\" id=\"device\" disabled>"));
    assert!(cfg.contains("Overridden by Force CPU: Force CPU is on"));
}
