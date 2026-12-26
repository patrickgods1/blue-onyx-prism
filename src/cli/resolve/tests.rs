//! Tests of the config a start runs with ([`super`]): options and `--model` merged into it, and the note
//! about the default model.

use super::*;
use crate::cli::Command;
use crate::cli::tests::temp_cfg;
use clap::Parser;

#[test]
fn access_flags_are_merged_only_when_given() {
    let cli =
        Cli::try_parse_from(["x", "--bind-address", "127.0.0.1", "--allow-remote-admin"]).unwrap();
    let mut cfg = Config::default();
    merge_cli(&mut cfg, &cli);
    assert_eq!(cfg.bind_address.to_string(), "127.0.0.1");
    // The retired flag still parses (old service units pass it) and changes nothing.
    assert!(cli.allow_remote_admin);
    assert!(!cfg.allow_remote_admin);
    // Absent flags keep the config's values.
    let mut cfg = Config {
        bind_address: "::".parse().unwrap(),
        ..Default::default()
    };
    merge_cli(&mut cfg, &Cli::default());
    assert_eq!(cfg.bind_address.to_string(), "::");
    assert!(Cli::try_parse_from(["x", "--bind-address", "localhost"]).is_err());
}

#[test]
fn default_model_flag_is_merged() {
    let cli = Cli::try_parse_from(["x", "--default-model", "yolo26s"]).unwrap();
    let mut cfg = Config::default();
    merge_cli(&mut cfg, &cli);
    assert_eq!(cfg.default_model.as_deref(), Some("yolo26s"));
    let mut cfg = Config {
        default_model: Some("a".into()),
        ..Default::default()
    };
    merge_cli(&mut cfg, &Cli::default());
    assert_eq!(cfg.default_model.as_deref(), Some("a"));
    let cli = Cli::try_parse_from(["x", "download-models", "--all", "--add-to-config"]).unwrap();
    assert!(matches!(
        cli.command,
        Some(Command::DownloadModels {
            add_to_config: true,
            ..
        })
    ));
}

#[test]
fn model_is_appended_when_not_configured() {
    let path = temp_cfg();
    let existing = ModelConfig {
        name: Some("old".into()),
        path: "models/old.xml".into(),
        enabled: false,
        ..Default::default()
    };
    let other = ModelConfig {
        name: Some("other".into()),
        path: "models/other.onnx".into(),
        ..Default::default()
    };
    Config {
        models: vec![existing.clone(), other.clone()],
        default_model: Some("other".into()),
        ..Default::default()
    }
    .save(&path)
    .unwrap();
    let cli = Cli {
        config: Some(path.clone()),
        model: Some("models/new.onnx".into()),
        family: Some(ModelFamilyKind::Yolo5),
        classes: Some("c.yaml".into()),
        ..Default::default()
    };
    let (c, _) = resolve_config(&cli).unwrap();
    let cwd = std::env::current_dir().unwrap();
    // The other entries are kept as they were (CO-01), the new one is appended enabled.
    assert_eq!(c.models.len(), 3);
    assert_eq!(c.models[0], existing);
    assert_eq!(c.models[1], other);
    assert_eq!(c.default_model.as_deref(), Some("other"));
    assert_eq!(c.models[2].path, cwd.join("models/new.onnx"));
    assert_eq!(c.models[2].family, ModelFamilyKind::Yolo5);
    assert_eq!(c.models[2].classes, Some(cwd.join("c.yaml")));
    assert!(c.models[2].enabled);
    assert_eq!(Config::load(&path).unwrap(), c);

    // Already present: list is untouched, and the file is not rewritten.
    let before = std::fs::metadata(&path).unwrap().modified().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    let cli = Cli {
        config: Some(path.clone()),
        model: Some("models/new.onnx".into()),
        ..Default::default()
    };
    let (c2, _) = resolve_config(&cli).unwrap();
    assert_eq!(c2.models, c.models);
    assert_eq!(
        std::fs::metadata(&path).unwrap().modified().unwrap(),
        before
    );

    // A new file whose stem is taken by another entry gets a distinct name.
    let mut cfg = c2.clone();
    let cli = Cli {
        model: Some(cwd.join("elsewhere/old.xml")),
        ..Default::default()
    };
    merge_cli(&mut cfg, &cli);
    assert_eq!(cfg.models.len(), 4);
    assert_eq!(cfg.models[3].name.as_deref(), Some("old-2"));
    assert!(cfg.validate().is_ok());
}

#[test]
fn model_matches_a_relative_config_entry() {
    // A relative entry (what `download-models --add-to-config` writes) resolves under
    // `download_dir`; `--model` with the same file enables it instead of adding a copy.
    let root = std::env::temp_dir().join(format!("bo_cli_root_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(root.join("models")).unwrap();
    std::fs::write(root.join("models/IPcam-general.onnx"), b"x").unwrap();
    let mut cfg = Config {
        download_dir: Some(root.clone()),
        models: vec![
            ModelConfig {
                name: Some("IPcam-general".into()),
                path: "models/IPcam-general.onnx".into(),
                enabled: false,
                ..Default::default()
            },
            ModelConfig {
                name: Some("b".into()),
                path: "models/b.onnx".into(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let before = cfg.clone();
    // The CLI path as `absolutized` makes it from the install dir (with a `.` segment that
    // only canonicalization removes).
    let cli = Cli {
        model: Some(root.join(".").join("models/IPcam-general.onnx")),
        ..Default::default()
    };
    merge_cli(&mut cfg, &cli);
    assert_eq!(cfg.models.len(), 2);
    assert!(cfg.models[0].enabled);
    assert_eq!(cfg.models[0].path, before.models[0].path);
    assert_eq!(cfg.models[1], before.models[1]);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn cli_paths_are_absolutized_against_cwd() {
    let base = if cfg!(windows) {
        PathBuf::from(r"C:\work")
    } else {
        PathBuf::from("/work")
    };
    let other_abs = if cfg!(windows) {
        PathBuf::from(r"D:\abs\m.xml")
    } else {
        PathBuf::from("/abs/m.xml")
    };
    let cli = Cli::try_parse_from([
        "x",
        "--model",
        "target/release/models/ipcam-bird.onnx",
        "--classes",
        "c.yaml",
        "--cache-dir",
        "target/release/cache",
        "--log-path",
        "logs",
        "--save-image-path",
        "imgs",
        "--openvino-dir",
        "ov",
        "--onnxruntime-dir",
        "ort",
        "--config",
        "cfg.json",
    ])
    .unwrap()
    .absolutized(&base);
    assert_eq!(
        cli.model.as_deref(),
        Some(base.join("target/release/models/ipcam-bird.onnx").as_path())
    );
    assert_eq!(cli.classes, Some(base.join("c.yaml")));
    assert_eq!(
        cli.cache_dir.as_deref().map(PathBuf::from),
        Some(base.join("target/release/cache"))
    );
    assert_eq!(cli.log_path, Some(base.join("logs")));
    assert_eq!(cli.save_image_path, Some(base.join("imgs")));
    assert_eq!(cli.openvino_dir, Some(base.join("ov")));
    assert_eq!(cli.onnxruntime_dir, Some(base.join("ort")));
    assert_eq!(cli.config, Some(base.join("cfg.json")));

    // Absolute paths, empty cache dir (= disabled) and absent options are unchanged.
    let cli = Cli {
        model: Some(other_abs.clone()),
        cache_dir: Some(String::new()),
        ..Default::default()
    }
    .absolutized(&base);
    assert_eq!(cli.model, Some(other_abs));
    assert_eq!(cli.cache_dir.as_deref(), Some(""));
    assert_eq!(cli.log_path, None);

    // Merged into the config, the absolute path survives `resolve_path` (no exe-dir join).
    let mut cfg = Config::default();
    let cli = Cli::try_parse_from(["x", "--model", "m/a.onnx", "--cache-dir", "cache"])
        .unwrap()
        .absolutized(&base);
    merge_cli(&mut cfg, &cli);
    assert_eq!(
        crate::resolve_path(&cfg.models[0].path),
        base.join("m/a.onnx")
    );
    assert_eq!(cfg.cache_dir_path(), Some(base.join("cache")));

    // Subcommand paths too.
    let cli = Cli::try_parse_from(["x", "download-models", "--name", "a", "--dir", "d"])
        .unwrap()
        .absolutized(&base);
    match cli.command {
        Some(Command::DownloadModels { dir, .. }) => assert_eq!(dir, Some(base.join("d"))),
        _ => panic!("wrong command"),
    }
}

#[test]
fn the_seeded_model_note_names_its_license() {
    assert_eq!(
        seeded_model_note(crate::config::DEFAULT_MODEL_NAME, true),
        "default model IPcam-general (license: AGPL-3.0) added to the config; its weights \
             download now"
    );
    assert!(seeded_model_note("IPcam-general", false).contains("auto_download is off"));
    assert!(seeded_model_note("no-such-model", true).contains("license: unknown"));
}
