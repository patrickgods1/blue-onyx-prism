//! Tests of the service's config file ([`super`]): the first start, a file of an older format, and where
//! a new one keeps its data.

use super::*;
use crate::cli::tests::temp_cfg;
use crate::cli::{Cli, resolve_config};

/// S2b review: the service's start loads a config with nothing to move without the config
/// lock, so a command holding it (an `add-model`, a `train` job's save) never delays it.
#[test]
fn a_service_start_with_nothing_to_move_takes_no_lock() {
    let path = temp_cfg();
    let current = format!(
        r#"{{"format": {}, "port": 4000, "max_image_pixels": 50000000}}"#,
        crate::config::CONFIG_FORMAT
    );
    std::fs::write(&path, &current).unwrap();
    let held = crate::config_file::lock(&path, std::time::Duration::from_secs(1)).unwrap();
    let t0 = std::time::Instant::now();
    let c = upgrade_service_config(&path).unwrap();
    assert!(
        t0.elapsed() < std::time::Duration::from_secs(5),
        "waited {:?} for the lock",
        t0.elapsed()
    );
    assert_eq!((c.port, c.max_image_pixels), (4000, 50_000_000));
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        current,
        "not written"
    );
    drop(held);
    std::fs::remove_dir_all(path.parent().unwrap()).ok();
}

/// S2b: a config of an older format holding the old `max_image_pixels` default is written in
/// the current format at the start (the service's and the command line's), so the move
/// happens and is logged once; a file of the current format is not rewritten.
#[test]
fn a_start_writes_an_older_format_once() {
    // With the byte order mark some Windows editors write first.
    let old = "\u{feff}{\"port\": 4000, \"max_image_pixels\": 50000000, \"models\": [{\"name\": \"m\", \"path\": \"m.onnx\"}]}";
    let path = temp_cfg();
    std::fs::write(&path, old).unwrap();
    let exe_dir = path.parent().unwrap().to_path_buf();
    let c = for_service_at_in(&path, &exe_dir).unwrap();
    assert_eq!(c.max_image_pixels, crate::image::MAX_IMAGE_PIXELS_DEFAULT);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(crate::config::format_moves(&text).is_empty(), "{text}");
    assert_eq!(Config::load(&path).unwrap().port, 4000);
    // The command line's start.
    let path = temp_cfg();
    std::fs::write(&path, old).unwrap();
    let cli = Cli {
        config: Some(path.clone()),
        ..Cli::default()
    };
    let (c, _) = resolve_config(&cli).unwrap();
    assert_eq!(c.max_image_pixels, crate::image::MAX_IMAGE_PIXELS_DEFAULT);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(crate::config::format_moves(&text).is_empty(), "{text}");
    // This format: left as it is, the user's 50000000 included.
    let mine = format!(
        r#"{{"format": {}, "max_image_pixels": 50000000}}"#,
        crate::config::CONFIG_FORMAT
    );
    std::fs::write(&path, &mine).unwrap();
    let (c, _) = resolve_config(&cli).unwrap();
    assert_eq!(c.max_image_pixels, 50_000_000);
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        mine,
        "not rewritten"
    );
}

/// CO-05: the service's first start (no file) and a service config with an empty models
/// list both get the default model, so the server binds and serves the UI.
#[test]
fn service_config_is_seeded_with_the_default_model() {
    let path = temp_cfg();
    let exe_dir = path.parent().unwrap().to_path_buf();
    let c = for_service_at_in(&path, &exe_dir).unwrap();
    assert_eq!(c.log_level, LogLevel::Info);
    assert_eq!(c.log_path.as_deref(), Some(Path::new(SERVICE_LOG_DIR)));
    assert_eq!(c.models.len(), 1);
    assert!(crate::config::validate_config(&c).is_ok());
    assert_eq!(Config::load(&path).unwrap().models.len(), 1);
    let path = temp_cfg();
    Config {
        port: 4000,
        ..Default::default()
    }
    .save(&path)
    .unwrap();
    let c = for_service_at(&path).unwrap();
    assert_eq!((c.port, c.models.len()), (4000, 1));
}

/// A service config created next to the exe keeps today's relative defaults.
#[test]
fn service_config_in_the_exe_dir_keeps_relative_defaults() {
    let path = temp_cfg();
    let dir = path.parent().unwrap().to_path_buf();
    // A differently spelled path to the same folder still counts as the exe dir.
    let exe_dir = dir.join(".").join("sub").join("..");
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    let c = for_service_at_in(&path, &exe_dir).unwrap();
    let d = Config::default();
    assert_eq!(c.log_path.as_deref(), Some(Path::new(SERVICE_LOG_DIR)));
    assert_eq!(c.cache_dir, d.cache_dir);
    assert_eq!(c.download_dir, None);
    let saved = Config::load(&path).unwrap();
    assert_eq!(saved.download_dir, None);
    assert_eq!(saved.cache_dir, d.cache_dir);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A service config created outside the exe dir (`--config`, MSI data folder) keeps its
/// downloads, cache and logs next to it; the folder is created when missing.
#[test]
fn service_config_outside_the_exe_dir_keeps_data_next_to_it() {
    let root = temp_cfg().parent().unwrap().to_path_buf();
    let exe_dir = root.join("app");
    std::fs::create_dir_all(&exe_dir).unwrap();
    let data = root.join("data").join("nested");
    let path = data.join("cfg.json");
    let c = for_service_at_in(&path, &exe_dir).unwrap();
    assert!(path.is_file());
    assert_eq!(c.log_level, LogLevel::Info);
    assert_eq!(c.download_dir.as_deref(), Some(data.as_path()));
    assert_eq!(c.log_path, Some(data.join(SERVICE_LOG_DIR)));
    assert_eq!(PathBuf::from(&c.cache_dir), data.join("cache"));
    // Everything resolves under that folder, not the exe dir.
    assert_eq!(c.data_root(), data);
    assert_eq!(c.cache_dir_path(), Some(data.join("cache")));
    assert_eq!(
        c.data_path(Path::new("models/x.onnx")),
        data.join("models/x.onnx")
    );
    assert_eq!(
        c.ort_options().default_dir,
        Some(data.join(crate::backend::libs::ORT_DIR_NAME))
    );
    std::fs::create_dir_all(data.join(crate::backend::libs::BUNDLED_DIR_NAME)).unwrap();
    assert_eq!(
        c.openvino_dir_effective(),
        Some(data.join(crate::backend::libs::BUNDLED_DIR_NAME))
    );
    assert!(crate::config::validate_config(&c).is_ok());
    let saved = Config::load(&path).unwrap();
    assert_eq!(saved.download_dir, c.download_dir);
    assert_eq!(saved.cache_dir, c.cache_dir);
    assert_eq!(saved.log_path, c.log_path);
    // An existing file is loaded as is (no seeding of paths).
    let c2 = for_service_at_in(&path, &data).unwrap();
    assert_eq!(c2.download_dir, c.download_dir);
    let _ = std::fs::remove_dir_all(&root);
}
