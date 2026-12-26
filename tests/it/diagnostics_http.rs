//! The command `diagnostics` against a running service: it saves the service's own zip, which has the recent
//! log that only the service holds.
//!
//! `#[ignore]`d: needs `models/IPcam-general.{onnx,yaml}` and `openvino/` under
//! `common::test_root()`. Run with `cargo test --test it diagnostics_http -- --ignored --nocapture`.

use crate::common;

use blue_onyx_prism::config::{Config, LogLevel, ModelConfig};
use blue_onyx_prism::diagnostics;
use blue_onyx_prism::model::ModelFamilyKind;
use common::{Server, temp_dir};

#[tokio::test]
#[ignore = "needs models/ and the runtime libraries; see tests/common"]
async fn the_command_saves_the_zip_of_the_running_service() {
    let config = Config {
        cache_dir: common::cache_dir("diagnostics"),
        openvino_dir: Some(common::require_openvino()),
        device: "CPU".into(),
        log_level: LogLevel::Warn,
        auto_download: false,
        models: vec![ModelConfig {
            path: common::require_ipcam(),
            family: ModelFamilyKind::Yolo5,
            ..Default::default()
        }],
        ..Default::default()
    };
    let dir = temp_dir("diagnostics");
    let path = dir.join("cfg.json");
    let served = Server::start(config, path.clone()).await;
    // Returns once HTTPS answers; the command makes a client of its own.
    served.admin_client().await;

    let out = dir.join("out");
    // The command has a runtime of its own, so it runs outside this one.
    let written = tokio::task::spawn_blocking(move || diagnostics::command(&path, Some(&out)))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(written.notes, Vec::<String>::new());
    let file = std::fs::File::open(&written.path).unwrap();
    let saved = zip::ZipArchive::new(file).unwrap();
    let names: Vec<String> = saved
        .file_names()
        .map(|n| n.unwrap().into_owned())
        .collect();
    let has = |part: &str| names.iter().any(|n| n == part);
    for part in ["logs/recent.txt", "metrics.txt", "devices.json"] {
        assert!(has(part), "{part}: {names:?}");
    }
    assert!(!has("problems-command.txt"), "{names:?}");
    served.stop().await;
}
