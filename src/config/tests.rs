//! Tests of the config ([`super`]): defaults, round trips, older files, each validation rule,
//! thresholds and devices per model, and that `docs/reference/config.md` has every key.

/// QA-205: a model entry is found by its name or file stem, in any case, with or without
/// `.onnx` / `.xml`; disabled entries count, and the first match wins.
#[test]
fn model_lookup_by_name_stem_case_and_suffix() {
    use super::{Config, ModelConfig};
    let mut c = Config {
        models: vec![
            ModelConfig {
                path: "models/IPcam-general.onnx".into(),
                enabled: false,
                ..Default::default()
            },
            ModelConfig {
                name: Some("Night".into()),
                path: "models/other.xml".into(),
                ..Default::default()
            },
            ModelConfig {
                name: Some("night".into()),
                path: "models/second.onnx".into(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    assert_eq!(c.models[0].key(), "ipcam-general");
    assert_eq!(c.model_index("IPcam-general"), Some(0));
    assert_eq!(c.model_index("ipcam-general.onnx"), Some(0));
    assert_eq!(c.model_index(" IPCAM-GENERAL.XML "), Some(0));
    assert_eq!(c.model_index("NIGHT"), Some(1));
    assert_eq!(
        c.model_index("other"),
        None,
        "a named entry is not found by its stem"
    );
    assert_eq!(c.model_index("nope"), None);
    assert!(c.models[1].is_named("night.onnx"));
    assert_eq!(
        c.model("night").map(|m| m.path.clone()),
        Some("models/other.xml".into())
    );
    if let Some(m) = c.model_mut("Night") {
        m.enabled = false;
    }
    assert!(!c.models[1].enabled);
    assert!(c.models[2].enabled);
}

/// QA-130: a path under the data root is stored relative to it (also under its canonical
/// spelling); one outside it stays as it is.
#[test]
fn relative_to_data_root_plain_canonical_and_outside() {
    use std::path::Path;
    let root = crate::test_dirs::TempDir::new("relroot");
    let other = crate::test_dirs::TempDir::new("relother");
    let c = super::Config {
        download_dir: Some(root.to_path_buf()),
        ..Default::default()
    };
    let plain = root.join("models").join("x.onnx");
    assert_eq!(
        c.relative_to_data_root(&plain),
        Path::new("models").join("x.onnx")
    );
    let canon = std::fs::canonicalize(&*root)
        .unwrap()
        .join("models")
        .join("y.onnx");
    assert_eq!(
        c.relative_to_data_root(&canon),
        Path::new("models").join("y.onnx")
    );
    let outside = other.join("z.onnx");
    assert_eq!(c.relative_to_data_root(&outside), outside);
    let rel = Path::new("models").join("r.onnx");
    assert_eq!(c.relative_to_data_root(&rel), rel);
}

/// `timezone` defaults to local, round-trips, and a bad value names the key.
#[test]
fn timezone_config_round_trip() {
    use crate::clock::Zone;
    assert_eq!(Config::default().timezone, Zone::Local);
    let c: Config = serde_json::from_str("{}").unwrap();
    assert_eq!(c.timezone, Zone::Local);
    let c: Config = serde_json::from_str(r#"{"timezone":"Europe/Berlin"}"#).unwrap();
    let text = serde_json::to_string(&c).unwrap();
    assert!(text.contains(r#""timezone":"Europe/Berlin""#), "{text}");
    assert!(!text.contains("log_timezone"), "{text}");
    let back: Config = serde_json::from_str(&text).unwrap();
    assert_eq!(back.timezone, c.timezone);
    assert_eq!(back, c);
    // The default is written too.
    let text = Config::default().saved_text().unwrap();
    assert!(text.contains(r#""timezone": "local""#), "{text}");
    let err = serde_json::from_str::<Config>(r#"{"timezone":"mars"}"#)
        .unwrap_err()
        .to_string();
    assert!(err.contains("timezone") && err.contains("mars"), "{err}");
}

/// The retired `log_timezone`: its old default `"utc"` (written by every save) means local,
/// any other value becomes `timezone`, `timezone` wins when both are there, and the key is
/// never written back.
#[test]
fn log_timezone_is_read_into_timezone() {
    use crate::clock::Zone;
    let read = |text: &str| serde_json::from_str::<Config>(text).unwrap();
    let berlin: Zone = "Europe/Berlin".parse().unwrap();
    for (text, want) in [
        (r#"{"log_timezone":"utc"}"#, Zone::Local),
        (r#"{"log_timezone":" UTC "}"#, Zone::Local),
        (r#"{"log_timezone":"Europe/Berlin"}"#, berlin),
        (r#"{"log_timezone":"local"}"#, Zone::Local),
        (r#"{"log_timezone":"+08:00"}"#, "+08:00".parse().unwrap()),
        (
            r#"{"timezone":"utc","log_timezone":"Europe/Berlin"}"#,
            Zone::Utc,
        ),
        (
            r#"{"log_timezone":"Europe/Berlin","timezone":"local"}"#,
            Zone::Local,
        ),
        (
            r#"{"timezone":"Europe/Berlin","log_timezone":"utc"}"#,
            berlin,
        ),
    ] {
        let c = read(text);
        assert_eq!(c.timezone, want, "{text}");
        assert_eq!(c.log_timezone, None, "{text}");
        let saved = c.saved_text().unwrap();
        assert!(!saved.contains("log_timezone"), "{saved}");
        assert_eq!(read(&saved).timezone, want, "{text}");
    }
    // A bad retired value is still an error that names it (the file needs fixing).
    let err = serde_json::from_str::<Config>(r#"{"log_timezone":"mars"}"#)
        .unwrap_err()
        .to_string();
    assert!(err.contains("mars"), "{err}");
    // Through `serde_json::Value` (config_merge) and `parse_file` alike.
    let v = serde_json::json!({"log_timezone": "Asia/Tokyo"});
    let c: Config = serde_json::from_value(v).unwrap();
    assert_eq!(c.timezone, "Asia/Tokyo".parse().unwrap());
    let dir = std::env::temp_dir().join(format!("bop-cfg-tz-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("c.json");
    std::fs::write(&path, r#"{"log_timezone":"Asia/Tokyo"}"#).unwrap();
    let parsed = Config::parse_file(&path).map(|c| c.timezone);
    let loaded = Config::load(&path).map(|c| c.timezone);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(parsed, Some("Asia/Tokyo".parse().unwrap()));
    assert_eq!(loaded.unwrap(), "Asia/Tokyo".parse().unwrap());
}

/// The sentinel for an absent `timezone` is no value a file can hold.
#[test]
fn the_unset_timezone_cannot_be_parsed() {
    let unset = super::timezone_unset();
    assert_ne!(unset, crate::clock::Zone::default());
    assert!(unset.to_string().parse::<crate::clock::Zone>().unwrap() != unset);
    assert!("+23:59".parse::<crate::clock::Zone>().unwrap() != unset);
}

#[test]
fn dir_setting_accepts_own_folders() {
    use super::validate_dir_setting;
    use std::path::{Path, PathBuf};
    let root = Path::new("/srv/prism");
    assert_eq!(validate_dir_setting("log_path", "", root).unwrap(), None);
    assert_eq!(validate_dir_setting("cache_dir", "  ", root).unwrap(), None);
    assert_eq!(
        validate_dir_setting("log_path", "logs", root).unwrap(),
        Some(root.join("logs"))
    );
    assert_eq!(
        validate_dir_setting("save_image_path", "\"/data/shots\"", root).unwrap(),
        Some(PathBuf::from("/data/shots"))
    );
    // Under the data root anything goes, even when the data root is under /usr.
    let usr = Path::new("/usr/local/prism");
    assert_eq!(
        validate_dir_setting("cache_dir", "cache", usr).unwrap(),
        Some(usr.join("cache"))
    );
    assert!(validate_dir_setting("cache_dir", "/usr/local/prism/x", usr).is_ok());
    assert!(validate_dir_setting("models_dir", "C:\\prism\\models", root).is_ok());
    assert!(validate_dir_setting("models_dir", "/home/me/Program Files", root).is_ok());
    assert!(validate_dir_setting("models_dir", "/etcetera", root).is_ok());
    let err = validate_dir_setting("models_dir", "", root).unwrap_err();
    assert!(err.to_string().contains("models_dir: must not be empty"));
}

#[test]
fn dir_setting_rejects_nul() {
    let e =
        super::validate_dir_setting("log_path", "a\0b", std::path::Path::new("/r")).unwrap_err();
    assert!(e.to_string().contains("NUL"), "{e}");
}

#[test]
fn dir_setting_rejects_long_component() {
    let long = "x".repeat(256);
    let e = super::validate_dir_setting("log_path", &long, std::path::Path::new("/r")).unwrap_err();
    assert!(e.to_string().contains("component"), "{e}");
    assert!(
        super::validate_dir_setting("log_path", &"y".repeat(255), std::path::Path::new("/r"))
            .is_ok()
    );
}

#[test]
fn dir_setting_rejects_long_path() {
    let long = "ab/".repeat(1400);
    let e = super::validate_dir_setting("log_path", &long, std::path::Path::new("/r")).unwrap_err();
    assert!(e.to_string().contains("longer than 4096"), "{e}");
}

#[test]
fn dir_setting_rejects_verbatim_prefix() {
    let r = std::path::Path::new("/r");
    for p in [r"\\?\C:\x", r"\??\C:\x", "//?/C:/x"] {
        let e = super::validate_dir_setting("log_path", p, r).unwrap_err();
        assert!(e.to_string().contains("verbatim"), "{p}: {e}");
    }
}

#[test]
fn dir_setting_rejects_unc_prefix() {
    let r = std::path::Path::new("/r");
    for p in [r"\\server\share\x", "//server/share"] {
        for key in ["log_path", "cache_dir", "save_image_path"] {
            let e = super::validate_dir_setting(key, p, r)
                .unwrap_err()
                .to_string();
            assert!(e.starts_with(&format!("{key}: UNC")), "{p}: {e}");
            assert!(e.contains("map the share to a drive letter"), "{p}: {e}");
        }
    }
    // Verbatim paths keep their own message; other path fields keep the plain one.
    let e = super::validate_dir_setting("log_path", r"\\?\UNC\s\x", r).unwrap_err();
    assert!(e.to_string().contains("verbatim"), "{e}");
    let e = super::check_path_syntax("path", r"\\server\share").unwrap_err();
    assert!(!e.to_string().contains("drive letter"), "{e}");
}

/// S5: any two leading separators are a UNC path to Windows, whichever way they lean.
#[test]
fn every_spelling_of_a_unc_prefix_is_refused() {
    let r = std::path::Path::new("/r");
    for p in [
        r"\\host\share",
        "//host/share",
        r"\/host/share",
        r"/\host\share",
    ] {
        let e = super::check_path_syntax("path", p).unwrap_err().to_string();
        assert!(e.contains("UNC"), "{p}: {e}");
        let e = super::validate_dir_setting("log_path", p, r)
            .unwrap_err()
            .to_string();
        assert!(e.contains("UNC"), "{p}: {e}");
        assert!(e.contains("map the share to a drive letter"), "{p}: {e}");
    }
    // One separator, or one in the second place only, is an ordinary path.
    assert!(super::check_path_syntax("path", "/usr/x").is_ok());
    assert!(super::check_path_syntax("path", r"\usr\x").is_ok());
    assert!(super::check_path_syntax("path", "a//b").is_ok());
    assert!(super::validate_dir_setting("log_path", "/data/x", r).is_ok());
    // Verbatim prefixes keep their own message.
    for p in [r"\\?\C:\x", r"\??\C:\x", "//?/C:/x"] {
        let e = super::check_path_syntax("path", p).unwrap_err().to_string();
        assert!(e.contains("verbatim"), "{p}: {e}");
    }
}

#[test]
fn dir_setting_refuses_an_existing_file() {
    let dir = std::env::temp_dir().join(format!("bop-dirset-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("f.txt");
    std::fs::write(&file, b"x").unwrap();
    // Absolute, and relative to the root.
    for raw in [file.display().to_string(), "f.txt".to_string()] {
        let e = super::validate_dir_setting("log_path", &raw, &dir)
            .unwrap_err()
            .to_string();
        assert!(e.starts_with("log_path: "), "{e}");
        assert!(e.contains("is not a folder"), "{e}");
    }
    // A folder, and a folder that does not exist yet, stay fine.
    let got = super::validate_dir_setting("log_path", &dir.display().to_string(), &dir);
    assert_eq!(got.unwrap(), Some(dir.clone()));
    let got = super::validate_dir_setting("log_path", "not-yet", &dir).unwrap();
    assert_eq!(got, Some(dir.join("not-yet")));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dir_setting_rejects_drive_relative() {
    let r = std::path::Path::new("/r");
    for p in ["C:foo", "c:", "D:..\\x"] {
        let e = super::validate_dir_setting("log_path", p, r).unwrap_err();
        assert!(e.to_string().contains("drive-relative"), "{p}: {e}");
    }
}

#[test]
fn dir_setting_rejects_dot_dot() {
    let r = std::path::Path::new("/r");
    for p in ["../x", "a/../b", "/data/../etc", r"C:\x\..\y", ".."] {
        let e = super::validate_dir_setting("log_path", p, r).unwrap_err();
        assert!(e.to_string().contains("'..'"), "{p}: {e}");
    }
    // A name that merely contains dots is fine.
    assert!(super::validate_dir_setting("log_path", "a/..b/...", r).is_ok());
}

#[test]
fn dir_setting_rejects_system_dirs() {
    let r = std::path::Path::new("/srv/prism");
    for p in [
        "/etc",
        "/etc/",
        "/ETC/cron.d",
        "/bin",
        "/sbin/x",
        "/usr",
        "/usr/share/x",
        "/System/Library",
        "/Library/LaunchDaemons",
        r"C:\Windows",
        r"c:\windows\system32\drivers\etc",
        "C:/Windows/Temp",
        r"C:\Program Files",
        r"C:\Program Files (x86)\x",
        r"D:\Program Files\y",
    ] {
        let e = super::validate_dir_setting("save_image_path", p, r).unwrap_err();
        assert!(e.to_string().contains("system directory"), "{p}: {e}");
    }
    assert!(!super::is_system_dir(std::path::Path::new(
        "/var/lib/prism"
    )));
    assert!(!super::is_system_dir(std::path::Path::new(
        r"C:\Users\me\Program Files"
    )));
    assert!(!super::is_system_dir(std::path::Path::new(r"C:\Windowsx")));
}

/// S1: a web edit may not point a folder setting at a drive root, `C:\Users`,
/// `C:\ProgramData`, `/home`, ... (exactly), while folders below them stay allowed; a config
/// file holding one still passes the load-time check.
#[test]
fn folder_edits_refuse_exact_system_folders_only() {
    use std::path::Path;
    let r = Path::new("/srv/prism");
    for p in [
        r"C:\",
        "c:/",
        "C:",
        r"D:\",
        r"C:\Users",
        r"c:\users\",
        r"C:\ProgramData",
        r"E:\ProgramData",
        "/",
        "/var",
        "/opt/",
        "/root",
        "/home",
        "/Users",
        r"C:\Windows\Temp",
    ] {
        let e = super::check_folder_edit("collect.dir", Path::new(p), r).unwrap_err();
        assert!(e.to_string().starts_with("collect.dir: "), "{p}: {e}");
        assert!(super::is_system_dir(Path::new(p)), "{p}");
    }
    for p in [
        r"C:\Users\x\data",
        r"C:\ProgramData\BlueOnyxPrism\dataset",
        r"D:\dataset",
        "/home/x/data",
        "/var/lib/prism/dataset",
        "/opt/prism/shots",
        r"C:\Usersx",
    ] {
        assert!(
            super::check_folder_edit("collect.dir", Path::new(p), r).is_ok(),
            "{p}"
        );
    }
    // Loading never fails over the new exact entries.
    for p in [r"D:\", r"C:\Users", "/home", "/var"] {
        assert!(
            super::validate_dir_setting("collect.dir", p, r).is_ok(),
            "{p}"
        );
    }
}

/// S1: a folder setting may not be, hold or lie inside the data root's `auth`, `tools`,
/// `openvino` or `onnxruntime` (so not the data root itself), also through a link.
#[test]
fn folder_edits_refuse_protected_data_folders() {
    let root = crate::test_dirs::TempDir::new("protected");
    std::fs::create_dir_all(root.join("auth").join("tls")).unwrap();
    std::fs::create_dir_all(root.join("tools").join("hf")).unwrap();
    for p in [
        root.to_path_buf(),
        root.join("auth"),
        root.join("auth").join("tls"),
        root.join("tools").join("hf"),
        root.join("openvino"),
        root.join("onnxruntime").join("cuda"),
    ] {
        let e = super::check_folder_edit("save_image_path", &p, &root).unwrap_err();
        assert!(e.to_string().contains("secrets"), "{}: {e}", p.display());
    }
    for p in [
        root.join("data"),
        root.join("openvino-cache"),
        root.join("dataset").join("auth"),
    ] {
        assert!(
            super::check_folder_edit("save_image_path", &p, &root).is_ok(),
            "{}",
            p.display()
        );
    }
    assert_eq!(
        super::inside_protected(&root.join("auth").join("users.json"), &root),
        Some(root.join("auth"))
    );
    assert_eq!(super::inside_protected(&root.join("models"), &root), None);
    // A folder that is not there yet counts by the name Windows would make it with.
    for name in ["openvino.", "openvino. .", "OpenVINO "] {
        let found = super::inside_protected(&root.join(name).join("x"), &root);
        assert_eq!(found.is_some(), cfg!(windows), "{name:?}: {found:?}");
    }
    // A link to `auth` counts as `auth`.
    let link = root.join("link");
    #[cfg(unix)]
    std::os::unix::fs::symlink(root.join("auth"), &link).unwrap();
    #[cfg(windows)]
    {
        let out = std::process::Command::new("cmd")
            .args(["/c", "mklink", "/J"])
            .arg(&link)
            .arg(root.join("auth"))
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
    }
    assert!(super::protected_conflict(&link, &root).is_some());
    assert!(super::inside_protected(&link.join("users.json"), &root).is_some());
}

/// A config file holding such a folder loads; the start names it.
#[test]
fn protected_folders_in_the_file_are_start_warnings() {
    let root = crate::test_dirs::TempDir::new("protected-warn");
    let mut c = super::Config {
        download_dir: Some(root.to_path_buf()),
        ..super::Config::default()
    };
    assert!(super::protected_dir_warnings(&c).is_empty());
    c.save_image_path = Some(root.to_path_buf());
    // A drive root (absolute on either OS).
    let drive = if cfg!(windows) { r"D:\" } else { "/home" };
    c.collect.dir = Some(std::path::PathBuf::from(drive));
    let w = super::protected_dir_warnings(&c);
    assert_eq!(w.len(), 2, "{w:?}");
    assert!(w[0].starts_with("save_image_path: "), "{w:?}");
    assert!(w[1].starts_with("collect.dir: "), "{w:?}");
    assert!(c.validate().is_ok());
}

/// S1 review: each warning says what the service does about it: retention skips only the
/// saved-image folder and the dataset; the other folders are only named. A training folder
/// others may write in is named too (its permission check is passed in here).
#[test]
fn start_warnings_say_what_happens_and_name_an_open_training_folder() {
    use crate::private_dir::Openness;
    let root = crate::test_dirs::TempDir::new("protected-words");
    let runs = root.join("runs");
    std::fs::create_dir_all(&runs).unwrap();
    let mut c = super::Config {
        download_dir: Some(root.to_path_buf()),
        save_image_path: Some(root.join("auth")),
        log_path: Some(root.join("tools")),
        ..super::Config::default()
    };
    c.training.dir = Some(runs.clone());
    let closed = |_: &std::path::Path| -> anyhow::Result<Openness> { Ok(Openness::Closed) };
    let w = super::protected_dir_warnings_with(&c, &closed);
    assert_eq!(w.len(), 2, "{w:?}");
    assert!(w[0].starts_with("save_image_path: "), "{w:?}");
    assert!(w[0].contains("retention prunes nothing there"), "{w:?}");
    assert!(w[1].starts_with("log_path: "), "{w:?}");
    assert!(!w[1].contains("retention"), "{w:?}");
    let open = |_: &std::path::Path| -> anyhow::Result<Openness> {
        Ok(Openness::OpenTo(vec!["Users".into()]))
    };
    let w = super::protected_dir_warnings_with(&c, &open);
    assert_eq!(w.len(), 3, "{w:?}");
    assert!(w[2].starts_with("training.dir: "), "{w:?}");
    assert!(w[2].contains("lets Users write"), "{w:?}");
    // A training folder that does not exist yet is not looked at.
    c.training.dir = Some(root.join("later"));
    assert_eq!(super::protected_dir_warnings_with(&c, &open).len(), 2);
}

/// S1 review: each start warning says what its cause changes. Only a saved-image folder that
/// is, holds or lies inside a protected folder is left unpruned; a saved-image folder that is
/// a system folder is still pruned of the service's own images, and the dataset folder is
/// pruned by the collector inside its own day folders, so neither says "prunes nothing".
#[test]
fn start_warnings_name_their_cause() {
    let root = crate::test_dirs::TempDir::new("protected-cause");
    let system = std::path::PathBuf::from(if cfg!(windows) { r"D:\" } else { "/home" });
    let closed = |_: &std::path::Path| -> anyhow::Result<crate::private_dir::Openness> {
        Ok(crate::private_dir::Openness::Closed)
    };
    let mut c = super::Config {
        download_dir: Some(root.to_path_buf()),
        save_image_path: Some(system.clone()),
        ..super::Config::default()
    };
    c.collect.dir = Some(root.join("auth"));
    let w = super::protected_dir_warnings_with(&c, &closed);
    assert_eq!(w.len(), 2, "{w:?}");
    assert!(w[0].starts_with("save_image_path: "), "{w:?}");
    assert!(!w[0].contains("prunes nothing"), "{w:?}");
    assert!(w[0].contains("only the images the service saved"), "{w:?}");
    assert!(w[1].starts_with("collect.dir: "), "{w:?}");
    assert!(!w[1].contains("prunes nothing"), "{w:?}");
    c.save_image_path = Some(root.join("auth"));
    let w = super::protected_dir_warnings_with(&c, &closed);
    assert!(w[0].contains("retention prunes nothing there"), "{w:?}");
}

/// S1 review: a data root inside a system tree (an archive install in `C:\Program Files`,
/// macOS's `/usr/local/var/...`) still takes folder edits under it, as
/// [`super::validate_dir_setting`] does; its protected folders and system folders outside it
/// stay refused, and a default config there starts without a warning.
#[test]
fn folder_edits_under_a_data_root_in_a_system_tree_are_accepted() {
    let root = std::path::PathBuf::from(if cfg!(windows) {
        r"C:\Program Files\BlueOnyxPrism"
    } else {
        "/usr/local/var/x"
    });
    assert!(super::is_system_dir(&root));
    for p in [
        root.join("dataset2"),
        root.join("models"),
        root.join("logs"),
    ] {
        assert!(
            super::check_folder_edit("collect.dir", &p, &root).is_ok(),
            "{}",
            p.display()
        );
    }
    for p in [
        root.clone(),
        root.join("auth"),
        root.join("tools").join("hf"),
    ] {
        assert!(
            super::check_folder_edit("collect.dir", &p, &root).is_err(),
            "{}",
            p.display()
        );
    }
    let outside = if cfg!(windows) {
        r"C:\Program Files\Other"
    } else {
        "/usr/local/var/other"
    };
    assert!(super::check_folder_edit("collect.dir", Path::new(outside), &root).is_err());
    // `..` never counts as under the root.
    let up = root.join("..").join("Other");
    assert!(super::check_folder_edit("collect.dir", &up, &root).is_err());
    let c = super::Config {
        download_dir: Some(root.clone()),
        ..super::Config::default()
    };
    let w = super::protected_dir_warnings(&c);
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn threshold_objective_parsing_and_defaults() {
    use crate::benchmark::threshold::Objective;
    // Old files (no key, or a benchmark section without it) get f1.
    let c: super::Config = serde_json::from_str(r#"{"benchmark":{"warmup":2}}"#).unwrap();
    assert_eq!(c.benchmark.threshold_objective, Objective::F1);
    assert_eq!(c.benchmark.warmup, 2);
    let c: super::Config =
        serde_json::from_str(r#"{"benchmark":{"threshold_objective":"precision:0.9"}}"#).unwrap();
    assert_eq!(c.benchmark.threshold_objective, Objective::Precision(0.9));
    let text = serde_json::to_string(&c).unwrap();
    assert!(
        text.contains(r#""threshold_objective":"precision:0.9""#),
        "{text}"
    );
    let back: super::Config = serde_json::from_str(&text).unwrap();
    assert_eq!(back, c);
    // A bad objective is an error, not a silent default.
    assert!(
        serde_json::from_str::<super::Config>(r#"{"benchmark":{"threshold_objective":"f3"}}"#)
            .is_err()
    );
}

#[test]
fn accuracy_metric_parsing_and_defaults() {
    use crate::benchmark::grade::AccuracyMetric;
    use crate::benchmark::threshold::Objective;
    // Old files get ap50.
    let c: super::Config = serde_json::from_str(r#"{"benchmark":{"warmup":2}}"#).unwrap();
    assert_eq!(c.benchmark.accuracy_metric, AccuracyMetric::Ap50);
    let c: super::Config = serde_json::from_str(r#"{"port":1}"#).unwrap();
    assert_eq!(c.benchmark.accuracy_metric, AccuracyMetric::Ap50);
    let c: super::Config = serde_json::from_str(
        r#"{"benchmark":{"accuracy_metric":"roc_auc","threshold_objective":"youden"}}"#,
    )
    .unwrap();
    assert_eq!(c.benchmark.accuracy_metric, AccuracyMetric::RocAuc);
    assert_eq!(c.benchmark.threshold_objective, Objective::Youden);
    let text = serde_json::to_string(&c).unwrap();
    assert!(text.contains(r#""accuracy_metric":"roc_auc""#), "{text}");
    assert!(text.contains(r#""threshold_objective":"youden""#), "{text}");
    let back: super::Config = serde_json::from_str(&text).unwrap();
    assert_eq!(back, c);
    let c: super::Config =
        serde_json::from_str(r#"{"benchmark":{"threshold_objective":"fpr:0.05"}}"#).unwrap();
    assert_eq!(c.benchmark.threshold_objective, Objective::Fpr(0.05));
    for (text, o) in [
        ("f05", Objective::F05),
        ("recall_at_fa:5", Objective::RecallAtFa(5.0)),
    ] {
        let json = format!(r#"{{"benchmark":{{"threshold_objective":"{text}"}}}}"#);
        let c: super::Config = serde_json::from_str(&json).unwrap();
        assert_eq!(c.benchmark.threshold_objective, o);
        // Written for release 0.2.0 as the nearest objective it parses; the goal keeps it.
        let back = serde_json::to_string(&c).unwrap();
        assert!(back.contains(r#""threshold_objective":"f1""#), "{back}");
        assert!(
            back.contains(&format!(r#""optimize_for":"{text}""#)),
            "{back}"
        );
        let again: super::Config = serde_json::from_str(&back).unwrap();
        assert_eq!(again.benchmark.goal, c.benchmark.goal);
    }
    assert!(
        serde_json::from_str::<super::Config>(r#"{"benchmark":{"accuracy_metric":"map"}}"#)
            .is_err()
    );
}

/// `benchmark.goal` from the legacy keys of an older file, the legacy keys written from the
/// goal for an older binary, and `goal` winning when both are present.
#[test]
fn benchmark_goal_migrates_from_and_to_the_legacy_keys() {
    use crate::benchmark::eval::{Goal, Optimize};
    use crate::benchmark::grade::AccuracyMetric;
    use crate::benchmark::threshold::Objective;
    let read = |j: &str| serde_json::from_str::<super::Config>(j).unwrap().benchmark;
    // An older file: the goal comes from the legacy keys.
    let b = read(r#"{"benchmark":{"threshold_objective":"precision:0.9"}}"#);
    assert_eq!(
        b.goal.optimize_for,
        Optimize::Threshold(Objective::Precision(0.9))
    );
    let b = read(r#"{"benchmark":{"accuracy_metric":"roc_auc","threshold_objective":"f2"}}"#);
    assert_eq!(
        (b.goal.optimize_for, b.goal.tune_for),
        (Optimize::RocAuc, Objective::F2)
    );
    // Written: the goal and both legacy keys, so an older binary reads the same objective.
    let text = serde_json::to_string(&super::Config {
        benchmark: b.clone(),
        ..Default::default()
    })
    .unwrap();
    assert!(
        text.contains(r#""goal":{"optimize_for":"roc_auc","tune_for":"f2""#),
        "{text}"
    );
    assert!(text.contains(r#""threshold_objective":"f2""#), "{text}");
    assert!(text.contains(r#""accuracy_metric":"roc_auc""#), "{text}");
    let back: super::Config = serde_json::from_str(&text).unwrap();
    assert_eq!(back.benchmark, b);
    // Both present: the goal wins, and the legacy keys follow it.
    let b = read(
        r#"{"benchmark":{"goal":{"optimize_for":"ap50_95","tune_for":"youden",
               "classes":["person"],"speed_budget_ms":250},
               "threshold_objective":"f1","accuracy_metric":"roc_auc"}}"#,
    );
    assert_eq!(b.goal.optimize_for, Optimize::Ap5095);
    assert_eq!(b.goal.classes, ["person"]);
    assert_eq!(b.goal.speed_budget_ms, Some(250.0));
    assert_eq!(b.threshold_objective, Objective::Youden);
    assert_eq!(b.accuracy_metric, AccuracyMetric::Ap50);
    // `goal: null` is an absent goal (a bad goal: see
    // `a_bad_benchmark_goal_falls_back_and_older_binaries_read_the_legacy_keys`).
    let b = read(r#"{"benchmark":{"goal":null,"threshold_objective":"f05"}}"#);
    assert_eq!(b.goal.optimize_for, Optimize::Threshold(Objective::F05));
    // The old form's objective / metric pair: unchanged keeps the goal, changed maps onto it.
    let mut b = super::BenchmarkConfig::default();
    b.set_goal(Goal {
        optimize_for: Optimize::Ap5095,
        classes: vec!["car".into()],
        ..Goal::default()
    });
    assert_eq!(
        (b.threshold_objective, b.accuracy_metric),
        (Objective::F1, AccuracyMetric::Ap50)
    );
    b.set_legacy(Objective::F1, AccuracyMetric::Ap50);
    assert_eq!(
        b.goal.optimize_for,
        Optimize::Ap5095,
        "an unchanged pair keeps the goal"
    );
    b.set_legacy(Objective::F2, AccuracyMetric::Ap50);
    assert_eq!(
        (b.goal.optimize_for, b.goal.tune_for),
        (Optimize::Ap5095, Objective::F2)
    );
    b.set_legacy(Objective::F2, AccuracyMetric::RocAuc);
    assert_eq!(b.goal.optimize_for, Optimize::RocAuc);
    assert_eq!(b.goal.classes, ["car"]);
    assert_eq!(b.accuracy_metric, AccuracyMetric::RocAuc);
}

/// D5: a goal that does not validate, names an unknown `optimize_for` or a target no finite
/// set can show loads as the legacy keys' goal (a warning, never a config the service cannot
/// start with); the legacy keys are written in spellings the previous release reads.
#[test]
fn a_bad_benchmark_goal_falls_back_and_older_binaries_read_the_legacy_keys() {
    use crate::benchmark::eval::Optimize;
    use crate::benchmark::threshold::Objective;
    let read = |j: &str| serde_json::from_str::<super::Config>(j).unwrap().benchmark;
    for bad in [
        r#"{"speed_budget_ms":-1}"#,
        r#"{"optimize_for":"f3"}"#,
        r#"{"optimize_for":"precision:1"}"#,
        r#"{"optimize_for":"f1","tune_for":"fpr:0"}"#,
        r#"{"classes":[""]}"#,
        r#"[1,2]"#,
    ] {
        let b = read(&format!(
            r#"{{"benchmark":{{"goal":{bad},"threshold_objective":"f2"}}}}"#
        ));
        assert_eq!(
            b.goal.optimize_for,
            Optimize::Threshold(Objective::F2),
            "{bad}: the legacy keys' goal"
        );
    }
    // An older file whose legacy objective is a 100% target still loads.
    let b = read(r#"{"benchmark":{"threshold_objective":"precision:1"}}"#);
    assert_eq!(b.goal.optimize_for, Optimize::Threshold(Objective::F1));
    // Objectives the previous release cannot parse are written as the nearest it knows; the
    // goal keeps the new one and wins on the next read.
    for (goal, legacy) in [
        ("f05", "f1"),
        ("recall_at_fa:5", "f1"),
        ("f2", "f2"),
        ("precision:0.9", "precision:0.9"),
        ("youden", "youden"),
    ] {
        let b = read(&format!(
            r#"{{"benchmark":{{"goal":{{"optimize_for":"{goal}"}}}}}}"#
        ));
        let text = serde_json::to_string(&super::Config {
            benchmark: b.clone(),
            ..Default::default()
        })
        .unwrap();
        assert!(
            text.contains(&format!(r#""threshold_objective":"{legacy}""#)),
            "{goal}: {text}"
        );
        let back: super::Config = serde_json::from_str(&text).unwrap();
        assert_eq!(back.benchmark.goal, b.goal, "{goal}");
    }
    // A rank-only goal tuned for F0.5 too.
    let b = read(r#"{"benchmark":{"goal":{"optimize_for":"roc_auc","tune_for":"f05"}}}"#);
    let text = serde_json::to_string(&b).unwrap();
    assert!(text.contains(r#""threshold_objective":"f1""#), "{text}");
    assert!(text.contains(r#""accuracy_metric":"roc_auc""#), "{text}");
}

#[test]
fn benchmark_section_defaults_and_round_trip() {
    // Old files without the key get the defaults.
    let c: super::Config = serde_json::from_str(r#"{"port":1234}"#).unwrap();
    assert_eq!(c.benchmark, super::BenchmarkConfig::default());
    let ids: Vec<String> = c.benchmark.datasets.iter().map(|d| d.label()).collect();
    assert_eq!(ids, ["cameras", "coco-cctv", "bmd45-cctv", "exdark-night"]);
    // A file that stores its own list keeps it.
    let c: super::Config =
        serde_json::from_str(r#"{"benchmark":{"datasets":["coco-cctv"]}}"#).unwrap();
    let ids: Vec<String> = c.benchmark.datasets.iter().map(|d| d.label()).collect();
    assert_eq!(ids, ["coco-cctv"]);
    assert_eq!((c.benchmark.warmup, c.benchmark.repeat_per_image), (3, 1));
    assert!(c.benchmark.auto_download_datasets);
    assert!((c.benchmark.weights.accuracy - 0.6).abs() < 1e-12);
    assert!(c.benchmark.low_priority);
    let c: super::Config = serde_json::from_str(r#"{"benchmark":{"low_priority":false}}"#).unwrap();
    assert!(!c.benchmark.low_priority);
    assert_eq!(c.benchmark.warmup, 3);
    let text = serde_json::to_string(&c).unwrap();
    assert!(text.contains(r#""low_priority":false"#), "{text}");
    // Partial sections keep the other defaults; all dataset spellings parse.
    let c: super::Config = serde_json::from_str(
        r#"{"benchmark":{"datasets":["coco-cctv","dir:/srv/alerts",
                {"dir":"/srv/x","gt":"/srv/x/gt.json","name":"porch"}],
                "max_images_per_dataset":25,"weights":{"accuracy":1,"speed":1}}}"#,
    )
    .unwrap();
    let b = &c.benchmark;
    assert_eq!(b.max_images_per_dataset, 25);
    assert_eq!(b.warmup, 3);
    assert_eq!(b.datasets[1].dir().unwrap().0, PathBuf::from("/srv/alerts"));
    assert_eq!(b.datasets[2].label(), "porch");
    assert_eq!(
        b.datasets[2].dir().unwrap().1,
        Some(PathBuf::from("/srv/x/gt.json"))
    );
    assert!(b.datasets[0].dir().is_none());
    let text = serde_json::to_string(&c).unwrap();
    let back: super::Config = serde_json::from_str(&text).unwrap();
    assert_eq!(back, c);
}

#[test]
fn ort_lookup_searches_download_dir() {
    // The status page and the loader share `ort_options().lookup()`; an install under
    // `download_dir` (not next to the exe) must be found.
    if std::env::var_os(crate::backend::libs::ENV_ORT_DYLIB_PATH).is_some() {
        return;
    }
    let root = std::env::temp_dir().join(format!("bop-ortdl-{}", uuid::Uuid::new_v4()));
    let flavor = root.join(crate::backend::libs::ORT_DIR_NAME).join("cpu");
    std::fs::create_dir_all(&flavor).unwrap();
    let lib = flavor.join(crate::backend::libs::ort_library_file_name());
    std::fs::write(&lib, b"").unwrap();
    let c = super::Config {
        download_dir: Some(root.clone()),
        ..Default::default()
    };
    assert_eq!(
        c.ort_options().lookup().library.as_deref(),
        Some(lib.as_path())
    );
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn legacy_config_is_renamed_once() {
    let dir = std::env::temp_dir().join(format!("bop-legacy-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    // No files: the current name is returned and nothing is created.
    let p = super::migrate_legacy(&dir, super::CONFIG_FILE, super::LEGACY_CONFIG_FILE);
    assert_eq!(p, dir.join(super::CONFIG_FILE));
    assert!(!p.exists());
    // Only the legacy file: it is renamed.
    std::fs::write(dir.join(super::LEGACY_CONFIG_FILE), "{}").unwrap();
    let p = super::migrate_legacy(&dir, super::CONFIG_FILE, super::LEGACY_CONFIG_FILE);
    assert!(p.is_file() && !dir.join(super::LEGACY_CONFIG_FILE).exists());
    // Both present: the current one wins and the legacy file is left alone.
    std::fs::write(dir.join(super::LEGACY_CONFIG_FILE), "{\"port\":1}").unwrap();
    let p = super::migrate_legacy(&dir, super::CONFIG_FILE, super::LEGACY_CONFIG_FILE);
    assert_eq!(std::fs::read_to_string(&p).unwrap(), "{}");
    assert!(dir.join(super::LEGACY_CONFIG_FILE).exists());
    std::fs::remove_dir_all(&dir).ok();
}

use super::*;

#[test]
fn roundtrip_and_defaults() {
    let mut c = Config::default();
    c.models.push(ModelConfig {
        path: "models/yolo26s.xml".into(),
        family: ModelFamilyKind::Yolo26,
        ..Default::default()
    });
    let s = serde_json::to_string(&c).unwrap();
    let back: Config = serde_json::from_str(&s).unwrap();
    assert_eq!(c, back);
    assert_eq!(back.models[0].effective_name(), "yolo26s");
    assert_eq!(back.default_model_index(), Some(0));
    let named = Config {
        default_model: Some("YOLO26S.xml".into()),
        ..back.clone()
    };
    assert_eq!(named.default_model_index(), Some(0));
    let empty: Config = serde_json::from_str("{}").unwrap();
    assert_eq!(empty.port, crate::DEFAULT_PORT);
    // New configs default to `auto`; existing ones that say "GPU" keep OpenVINO GPU.
    assert_eq!(empty.device, "auto");
    assert_eq!(empty.onnxruntime_dir, None);
    let old: Config = serde_json::from_str(r#"{"device":"GPU"}"#).unwrap();
    assert_eq!(
        old.device_spec_for(&ModelConfig::default())
            .unwrap()
            .to_string(),
        "openvino:gpu"
    );
    let with_dir: Config = serde_json::from_str(r#"{"onnxruntime_dir":"rt/onnxruntime"}"#).unwrap();
    assert_eq!(
        with_dir.onnxruntime_dir,
        Some(PathBuf::from("rt/onnxruntime"))
    );
}

#[test]
fn unnamed_models_are_named_on_load_and_save() {
    let dir = std::env::temp_dir().join(format!("bo-cfg-names-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("c.json");
    std::fs::write(
        &path,
        r#"{"models":[{"name":null,"path":"models/IPcam-general.onnx"},
                {"name":"custom","path":"models/x.onnx"},{"name":" ","path":"m/y.xml"}]}"#,
    )
    .unwrap();
    let c = Config::load(&path).unwrap();
    let names: Vec<_> = c.models.iter().map(|m| m.name.as_deref()).collect();
    assert_eq!(names, [Some("IPcam-general"), Some("custom"), Some("y")]);

    // Write-back names entries that were added without a name.
    let mut c = c;
    c.models.push(ModelConfig {
        path: "models/dfine-s.onnx".into(),
        ..Default::default()
    });
    c.save(&path).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains(r#""name": "dfine-s""#), "{text}");
    assert!(!text.contains(r#""name": null"#), "{text}");
    // The in-memory config is left as it was.
    assert_eq!(c.models[3].name, None);
    assert_eq!(
        Config::load(&path).unwrap().models[3].effective_name(),
        "dfine-s"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn enabled_defaults_to_true_and_round_trips() {
    let m: ModelConfig = serde_json::from_str(r#"{"path":"models/a.onnx"}"#).unwrap();
    assert!(m.enabled);
    let c: Config =
        serde_json::from_str(r#"{"models":[{"path":"a.onnx"},{"path":"b.onnx"}]}"#).unwrap();
    assert!(c.models.iter().all(|m| m.enabled));

    let m: ModelConfig =
        serde_json::from_str(r#"{"path":"models/a.onnx","enabled":false}"#).unwrap();
    assert!(!m.enabled);
    let text = serde_json::to_string(&m).unwrap();
    assert!(text.contains(r#""enabled":false"#), "{text}");
    let back: ModelConfig = serde_json::from_str(&text).unwrap();
    assert_eq!(back, m);
}

fn three_models() -> Config {
    Config {
        models: ["a", "b", "c"]
            .iter()
            .map(|n| ModelConfig {
                path: format!("models/{n}.onnx").into(),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    }
}

#[test]
fn effective_default_skips_disabled_models() {
    let mut c = three_models();
    assert_eq!(c.effective_default_index(), Some(0));
    c.models[0].enabled = false;
    assert_eq!(c.effective_default_index(), Some(1));
    c.default_model = Some("C".into());
    assert_eq!(c.effective_default_index(), Some(2));
    c.models[2].enabled = false;
    assert_eq!(c.effective_default_index(), Some(1));
    c.default_model = Some("nope".into());
    assert_eq!(c.effective_default_index(), Some(1));
    c.models[1].enabled = false;
    assert_eq!(c.effective_default_index(), None);
    assert_eq!(c.enabled_models().count(), 0);
}

#[test]
fn add_model_if_absent_skips_duplicates() {
    let mut c = Config::default();
    let m = |name: &str, path: &str| ModelConfig {
        name: Some(name.into()),
        path: path.into(),
        ..Default::default()
    };
    assert!(c.add_model_if_absent(m("IPcam-general", "models/IPcam-general.onnx")));
    assert!(!c.add_model_if_absent(m("ipcam-general.onnx", "other/x.onnx")));
    assert!(!c.add_model_if_absent(m("different", "models/IPcam-general.onnx")));
    assert!(c.add_model_if_absent(ModelConfig {
        path: "models/delivery.onnx".into(),
        ..Default::default()
    }));
    assert_eq!(c.models.len(), 2);
}

#[test]
fn device_resolution() {
    let mut c = Config::default();
    let m = ModelConfig::default();
    assert_eq!(c.device_for(&m), "auto");
    c.gpu_index = 1;
    assert_eq!(c.device_for(&m), "auto", "auto takes no index");
    c.device = "GPU".into();
    assert_eq!(c.device_for(&m), "GPU.1");
    c.force_cpu = true;
    assert_eq!(c.device_for(&m), "CPU");
    c.force_cpu = false;
    let m2 = ModelConfig {
        device: Some("CPU".into()),
        ..Default::default()
    };
    assert_eq!(c.device_for(&m2), "CPU");
}

#[test]
fn device_spec_resolution() {
    use crate::backend::spec::parse;
    let spec = |c: &Config, m: &ModelConfig| c.device_spec_for(m).unwrap().to_string();
    let mut c = Config::default();
    let m = ModelConfig::default();
    assert_eq!(spec(&c, &m), "auto");
    c.device = "GPU".into();
    assert_eq!(spec(&c, &m), "openvino:gpu");
    c.gpu_index = 2;
    assert_eq!(c.device_for(&m), "GPU.2");
    assert_eq!(spec(&c, &m), "openvino:gpu.2");
    for (global, want) in [
        ("openvino:gpu", "openvino:gpu.2"),
        ("openvino:gpu.1", "openvino:gpu.1"),
        ("ort:cuda", "ort:cuda:2"),
        ("ort:directml", "ort:directml:2"),
        ("ORT:TensorRT", "ort:tensorrt:2"),
        ("ort:cuda:0", "ort:cuda:0"),
        ("ort:coreml", "ort:coreml"),
        ("CPU", "openvino:cpu"),
        ("auto", "auto"),
    ] {
        c.device = global.into();
        assert_eq!(spec(&c, &m), want, "{global}");
        assert_eq!(parse(&c.device_for(&m)).unwrap().to_string(), want);
    }
    // Per-model overrides are used verbatim (gpu_index only applies to the global device).
    let over = |d: &str| ModelConfig {
        device: Some(d.into()),
        ..Default::default()
    };
    assert_eq!(spec(&c, &over("GPU")), "openvino:gpu");
    assert_eq!(spec(&c, &over("ort:cpu")), "ort:cpu");
    // force_cpu wins over everything.
    c.force_cpu = true;
    assert_eq!(spec(&c, &over("ort:cuda")), "openvino:cpu");
    c.force_cpu = false;
    let err = c.device_spec_for(&over("G P U")).unwrap_err();
    assert!(format!("{err:#}").contains("device"), "{err:#}");
    c.device = "nonsense".into();
    assert!(c.device_spec_for(&m).is_err());
}

/// `validate` on a default config with `edit` applied: Ok, or the error text.
fn check(edit: impl FnOnce(&mut Config)) -> std::result::Result<(), String> {
    let mut c = Config::default();
    edit(&mut c);
    c.validate().map_err(|e| format!("{e:#}"))
}

/// The error names `key` and the range.
fn rejects(edit: impl FnOnce(&mut Config), key: &str, range: &str) {
    let err = check(edit).unwrap_err();
    assert!(err.contains(key), "{err}");
    assert!(err.contains(range), "{err}");
}

#[test]
fn validate_accepts_defaults_and_an_empty_model_list() {
    assert_eq!(check(|_| {}), Ok(()));
    // `validate_config` (what the server runs with) still wants a model.
    assert!(validate_config(&Config::default()).is_err());
    assert!(validate_config(&three_models()).is_ok());
}

#[test]
fn validate_port() {
    rejects(|c| c.port = 0, "port", "between 1 and 65535, got 0");
    assert!(check(|c| c.port = 65535).is_ok());
}

#[test]
fn validate_https_port() {
    assert_eq!(Config::default().https_port, crate::DEFAULT_HTTPS_PORT);
    rejects(|c| c.https_port = c.port, "https_port", "also `port`");
    rejects(
        |c| {
            c.port = 4000;
            c.https_port = 4000;
        },
        "https_port",
        "such as 32169",
    );
    rejects(
        |c| {
            c.port = crate::DEFAULT_HTTPS_PORT;
            c.https_port = crate::DEFAULT_HTTPS_PORT;
        },
        "https_port",
        "such as 32168",
    );
    rejects(|c| c.https_port = 0, "https_port", "between 1 and 65535");
    assert!(check(|c| c.https_port = 443).is_ok());
    assert!(check(|c| c.https_port = 65535).is_ok());
    // An old file without the key gets the default.
    let c: Config = serde_json::from_str(r#"{"port": 4000}"#).unwrap();
    assert_eq!(c.https_port, crate::DEFAULT_HTTPS_PORT);
}

/// An install whose `port` is the default HTTPS port (32169) still starts after the upgrade:
/// normalizing moves the defaulted `https_port` aside, at load and after the CLI merge.
/// Only a clash the user chose stays refused.
#[test]
fn a_port_on_the_default_https_port_moves_https_aside() {
    for text in [
        r#"{"port": 32169}"#,
        r#"{"port": 32169, "https_port": 32169}"#,
    ] {
        let mut c: Config = serde_json::from_str(text).unwrap();
        c.normalize();
        assert_eq!(c.port, crate::DEFAULT_HTTPS_PORT, "{text}");
        assert_eq!(c.https_port, crate::DEFAULT_HTTPS_PORT + 1, "{text}");
        assert!(validate_https(&c).is_ok(), "{text}");
    }
    // `--port 32169` on a default config (the CLI merge path).
    let mut c = Config {
        port: crate::DEFAULT_HTTPS_PORT,
        ..Default::default()
    };
    c.move_default_https_port();
    assert_eq!(c.https_port, crate::DEFAULT_HTTPS_PORT + 1);
    // Nothing moves without a clash, or for a clash on other ports.
    let mut c = Config::default();
    c.normalize();
    assert_eq!(
        (c.port, c.https_port),
        (crate::DEFAULT_PORT, crate::DEFAULT_HTTPS_PORT)
    );
    let mut c: Config = serde_json::from_str(r#"{"port": 4000, "https_port": 4000}"#).unwrap();
    c.normalize();
    assert_eq!(c.https_port, 4000);
    assert!(validate_https(&c).is_err());
}

#[test]
fn validate_tls_files_both_or_neither() {
    rejects(
        |c| c.tls_cert_path = Some("cert.pem".into()),
        "tls_key_path",
        "missing",
    );
    rejects(
        |c| c.tls_key_path = Some("key.pem".into()),
        "tls_cert_path",
        "missing",
    );
    rejects(
        |c| {
            c.tls_cert_path = Some(PathBuf::new());
            c.tls_key_path = Some("key.pem".into());
        },
        "tls_cert_path",
        "empty",
    );
    assert!(
        check(|c| {
            c.tls_cert_path = Some("cert.pem".into());
            c.tls_key_path = Some("key.pem".into());
        })
        .is_ok()
    );
    // Unset paths are not written, so a default config's file has neither key.
    let v = serde_json::to_value(Config::default()).unwrap();
    assert!(v.get("tls_cert_path").is_none() && v.get("tls_key_path").is_none());
    assert_eq!(v["https_port"], crate::DEFAULT_HTTPS_PORT);
}

#[test]
fn validate_request_timeout() {
    rejects(
        |c| c.request_timeout_secs = 0,
        "request_timeout_secs",
        "between 1 and 3600",
    );
    rejects(
        |c| c.request_timeout_secs = u64::MAX,
        "request_timeout_secs",
        "between 1 and 3600",
    );
    assert!(check(|c| c.request_timeout_secs = 3600).is_ok());
}

#[test]
fn validate_worker_queue_size() {
    rejects(
        |c| c.worker_queue_size = 1_000_000_000,
        "worker_queue_size",
        "between 0 and 1024",
    );
    assert!(check(|c| c.worker_queue_size = 1024).is_ok());
    assert!(check(|c| c.worker_queue_size = 0).is_ok());
}

#[test]
fn validate_night_model_references() {
    let entry = |name: &str, night: Option<&str>| ModelConfig {
        name: Some(name.into()),
        path: format!("{name}.onnx").into(),
        night_model: night.map(str::to_string),
        ..Default::default()
    };
    let err = |models: &[ModelConfig]| format!("{:#}", validate_models(models).unwrap_err());
    // A plain reference (case-insensitive, `.onnx` ignored); a disabled target is fine.
    let mut ok = vec![entry("day", Some("Night.onnx")), entry("night", None)];
    validate_models(&ok).unwrap();
    ok[1].enabled = false;
    validate_models(&ok).unwrap();
    // Two models may share one night model.
    validate_models(&[
        entry("a", Some("night")),
        entry("b", Some("night")),
        entry("night", None),
    ])
    .unwrap();
    let e = err(&[entry("day", Some("nope")), entry("night", None)]);
    assert!(e.contains("'nope' is not a configured model"), "{e}");
    let e = err(&[entry("day", Some("DAY"))]);
    assert!(e.contains("names the model itself"), "{e}");
    let e = err(&[entry("day", Some("  "))]);
    assert!(e.contains("night_model: is empty"), "{e}");
    // Chains and cycles.
    let e = err(&[
        entry("a", Some("b")),
        entry("b", Some("c")),
        entry("c", None),
    ]);
    assert!(
        e.contains("'a' night_model: 'b' has a night_model of its own"),
        "{e}"
    );
    let e = err(&[entry("a", Some("b")), entry("b", Some("a"))]);
    assert!(e.contains("do not chain"), "{e}");
    // Round trip: written only when set.
    let text = serde_json::to_string(&entry("day", None)).unwrap();
    assert!(!text.contains("night_model"), "{text}");
    let back: ModelConfig = serde_json::from_str(&serde_json::to_string(&ok[0]).unwrap()).unwrap();
    assert_eq!(back.night_model.as_deref(), Some("Night.onnx"));
}

#[test]
fn night_threshold_validates_and_round_trips() {
    let m = |t: Option<f32>| ModelConfig {
        name: Some("day".into()),
        path: "day.onnx".into(),
        night_threshold: t,
        ..Default::default()
    };
    validate_models(&[m(Some(0.3))]).unwrap();
    let e = format!("{:#}", validate_models(&[m(Some(1.5))]).unwrap_err());
    assert!(e.contains("'day' night_threshold"), "{e}");
    assert!(
        !serde_json::to_string(&m(None))
            .unwrap()
            .contains("night_threshold")
    );
    let back: ModelConfig =
        serde_json::from_str(&serde_json::to_string(&m(Some(0.3))).unwrap()).unwrap();
    assert_eq!(back.night_threshold, Some(0.3));
}

#[test]
fn validate_thresholds_global_and_per_model() {
    rejects(
        |c| c.confidence_threshold = 5.0,
        "confidence_threshold",
        "must be between 0 and 1, got 5",
    );
    rejects(
        |c| c.confidence_threshold = -1.0,
        "confidence_threshold",
        "0 and 1",
    );
    rejects(
        |c| c.confidence_threshold = f32::NAN,
        "confidence_threshold",
        "0 and 1",
    );
    rejects(|c| c.nms_iou = 2.0, "nms_iou", "0 and 1");
    assert!(check(|c| c.confidence_threshold = 0.0).is_ok());
    assert!(check(|c| c.nms_iou = 1.0).is_ok());
    let mut c = three_models();
    c.models[1].confidence_threshold = Some(1.5);
    let err = format!("{:#}", c.validate().unwrap_err());
    assert!(err.contains("'b' confidence_threshold"), "{err}");
    c.models[1].confidence_threshold = Some(0.0);
    assert!(c.validate().is_ok());
}

#[test]
fn validate_save_image_retention() {
    let d = Config::default();
    assert_eq!(d.save_image_max_age_days, 30);
    assert_eq!(d.save_image_max_mb, 2048);
    rejects(
        |c| c.save_image_max_age_days = 3651,
        "save_image_max_age_days",
        "between 0 and 3650",
    );
    rejects(
        |c| c.save_image_max_mb = 1_000_001,
        "save_image_max_mb",
        "between 0 and 1000000",
    );
    assert!(
        check(|c| {
            c.save_image_max_age_days = 0;
            c.save_image_max_mb = 0;
        })
        .is_ok()
    );
    let old: Config = serde_json::from_str("{}").unwrap();
    assert_eq!(old.save_image_max_age_days, 30);
}

#[test]
fn validate_thread_and_concurrency_counts() {
    rejects(
        |c| c.intra_threads = 257,
        "intra_threads",
        "between 0 and 256",
    );
    rejects(
        |c| c.preprocess_threads = 10_000,
        "preprocess_threads",
        "between 0 and 256",
    );
    rejects(|c| c.inflight = 65, "inflight", "between 0 and 64");
    rejects(|c| c.ort_sessions = 17, "ort_sessions", "between 0 and 16");
    rejects(|c| c.gpu_index = 65, "gpu_index", "between 0 and 64");
    assert!(
        check(|c| {
            c.intra_threads = 256;
            c.preprocess_threads = 256;
            c.inflight = 64;
            c.ort_sessions = 16;
            c.gpu_index = 64;
        })
        .is_ok()
    );
    let mut c = three_models();
    c.models[0].inflight = Some(100);
    let err = format!("{:#}", c.validate().unwrap_err());
    assert!(
        err.contains("'a' inflight") && err.contains("0 and 64"),
        "{err}"
    );
}

#[test]
fn validate_max_image_pixels() {
    rejects(
        |c| c.max_image_pixels = 0,
        "max_image_pixels",
        "between 1000 and 1000000000",
    );
    rejects(
        |c| c.max_image_pixels = 2_000_000_000,
        "max_image_pixels",
        "1000000000",
    );
    assert!(check(|c| c.max_image_pixels = 1_000).is_ok());
}

#[test]
fn validate_paths() {
    rejects(|c| c.models_dir = PathBuf::new(), "models_dir", "empty");
    // An empty cache dir disables the cache.
    assert!(check(|c| c.cache_dir = String::new()).is_ok());
    let mut c = three_models();
    c.models[2].path = PathBuf::new();
    assert!(format!("{:#}", c.validate().unwrap_err()).contains("path"));
    // Duplicate names.
    let mut c = three_models();
    c.models[1].name = Some("A".into());
    assert!(format!("{:#}", c.validate().unwrap_err()).contains("duplicate"));
}

#[test]
fn validate_allowed_hosts_entries() {
    let hosts = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    for good in [
        hosts(&[]),
        hosts(&[
            "nas.local",
            "prism",
            "my-nas.home.arpa",
            "blue_onyx",
            "10.0.0.5",
        ]),
        hosts(&[" NAS.Local. "]),
    ] {
        assert!(super::validate_allowed_hosts(&good).is_ok(), "{good:?}");
    }
    for (bad, want) in [
        ("", "empty"),
        ("   ", "empty"),
        ("http://nas.local", "not a host name"),
        ("nas.local:32168", "not a host name"),
        ("nas.local/config", "not a host name"),
        ("*.local", "not a host name"),
        ("a..b", "not a host name"),
        (".local", "not a host name"),
        ("nas local", "not a host name"),
        ("[::1]", "not a host name"),
        ("caf\u{e9}.local", "not a host name"),
    ] {
        let e = super::validate_allowed_hosts(&hosts(&[bad])).unwrap_err();
        let e = e.to_string();
        assert!(e.starts_with("allowed_hosts: "), "{bad}: {e}");
        assert!(e.contains(want), "{bad}: {e}");
    }
    let label = "a".repeat(64);
    assert!(super::validate_allowed_hosts(&hosts(&[&label])).is_err());
    let long = ["a"; 128].join(".");
    assert!(super::validate_allowed_hosts(&hosts(&[&long])).is_err());
    // The limit, and one past it.
    let many: Vec<String> = (0..=super::MAX_ALLOWED_HOSTS)
        .map(|i| format!("h{i}.local"))
        .collect();
    let (fit, _) = many.split_at(super::MAX_ALLOWED_HOSTS);
    assert!(super::validate_allowed_hosts(fit).is_ok());
    let e = super::validate_allowed_hosts(&many).unwrap_err();
    assert!(e.to_string().contains("at most 32"), "{e}");
    // Through `validate`, so a config file is held to it too; old files have no key.
    rejects(
        |c| c.allowed_hosts = vec!["nas.local:1".into()],
        "allowed_hosts",
        "host name",
    );
    let c: Config = serde_json::from_str("{}").unwrap();
    assert!(c.allowed_hosts.is_empty());
    // Stored lower-case, once, with no trailing dot.
    let mut c = Config {
        allowed_hosts: hosts(&[" NAS.Local. ", "nas.local", "Other"]),
        ..Config::default()
    };
    c.normalize();
    assert_eq!(c.allowed_hosts, hosts(&["nas.local", "other"]));
}

#[test]
fn validate_allowed_networks_entries() {
    let nets = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    for good in [
        nets(&[]),
        nets(&[
            "100.64.0.0/10",
            "fd7a:115c:a1e0::/48",
            "203.0.113.5",
            "2001:db8::1",
        ]),
        nets(&[" 10.8.0.0/24 ", "0.0.0.0/1"]),
    ] {
        assert!(super::validate_allowed_networks(&good).is_ok(), "{good:?}");
    }
    for (bad, want) in [
        ("", "empty"),
        ("  ", "empty"),
        ("0.0.0.0/0", "every address"),
        ("::/0", "every address"),
        ("8.8.8.8/0", "every address"),
        ("10.0.0.0/33", "not a network"),
        ("10.0.0/8", "not a network"),
        ("tailscale", "not a network"),
        ("100.64.0.0/10,", "not a network"),
        ("http://10.0.0.1", "not a network"),
        ("10.0.0.1:80", "not a network"),
        ("::ffff:10.0.0.0/104", "IPv4"),
    ] {
        let e = super::validate_allowed_networks(&nets(&[bad])).unwrap_err();
        let e = e.to_string();
        assert!(e.starts_with("allowed_networks: "), "{bad}: {e}");
        assert!(e.contains(want), "{bad}: {e}");
    }
    // Listed twice, in any spelling (seen before `normalize` merges them).
    let e = super::validate_allowed_networks(&nets(&["10.8.0.0/24", "10.8.0.9/24"])).unwrap_err();
    assert!(e.to_string().contains("listed twice"), "{e}");
    // The limit, and one past it.
    let many: Vec<String> = (0..=super::MAX_ALLOWED_NETWORKS)
        .map(|i| format!("10.0.{i}.0/24"))
        .collect();
    let (fit, _) = many.split_at(super::MAX_ALLOWED_NETWORKS);
    assert!(super::validate_allowed_networks(fit).is_ok());
    let e = super::validate_allowed_networks(&many).unwrap_err();
    assert!(e.to_string().contains("at most 32"), "{e}");
    // Through `validate`, so a config file is held to it too; old files have no key.
    rejects(
        |c| c.allowed_networks = vec!["0.0.0.0/0".into()],
        "allowed_networks",
        "every address",
    );
    rejects(
        |c| c.allowed_networks = vec!["garbage".into()],
        "allowed_networks",
        "not a network",
    );
    let c: Config = serde_json::from_str("{}").unwrap();
    assert!(c.allowed_networks.is_empty());
    // Stored in network form, once; a bare address as a single-address network; what does
    // not parse stays for `validate` to name.
    let mut c = Config {
        allowed_networks: nets(&[
            " 192.168.5.7/24 ",
            "192.168.5.0/24",
            "203.0.113.5",
            "2001:DB8::1",
            "nope",
        ]),
        ..Config::default()
    };
    c.normalize();
    assert_eq!(
        c.allowed_networks,
        nets(&[
            "192.168.5.0/24",
            "203.0.113.5/32",
            "2001:db8::1/128",
            "nope"
        ])
    );
    let parsed: Vec<String> = c.extra_networks().iter().map(|n| n.to_string()).collect();
    assert_eq!(
        parsed,
        nets(&["192.168.5.0/24", "203.0.113.5/32", "2001:db8::1/128"])
    );
    // Saved and loaded back unchanged.
    let text = serde_json::to_string(&c).unwrap();
    let back: Config = serde_json::from_str(&text).unwrap();
    assert_eq!(back.allowed_networks, c.allowed_networks);
}

#[test]
fn validate_devices() {
    rejects(|c| c.device = "xpu".into(), "device", "");
    assert!(check(|c| c.device = "ort:cuda:1".into()).is_ok());
    let mut c = three_models();
    c.models[0].device = Some("G P U".into());
    assert!(format!("{:#}", c.validate().unwrap_err()).contains("'a' device"));
}

#[test]
fn validate_benchmark_section() {
    rejects(
        |c| c.benchmark.warmup = 1001,
        "benchmark.warmup",
        "0 and 1000",
    );
    rejects(
        |c| c.benchmark.repeat_per_image = 5000,
        "benchmark.repeat_per_image",
        "0 and 1000",
    );
    rejects(
        |c| c.benchmark.weights.accuracy = 2.0,
        "benchmark.weights.accuracy",
        "0 and 1",
    );
    rejects(
        |c| c.benchmark.weights.speed = f64::INFINITY,
        "benchmark.weights.speed",
        "0 and 1",
    );
    assert!(check(|c| c.benchmark.max_images_per_dataset = usize::MAX).is_ok());
}

/// `benchmark.burst`: off by default at 8 x 4 x 500 ms; each load key is range-checked by
/// name (cameras 1-32, images 1-20, interval 50-5000 ms) whether or not the test is on.
#[test]
fn validate_benchmark_burst() {
    let b = Config::default().benchmark.burst;
    assert_eq!(
        (b.enabled, b.cameras, b.images, b.interval_ms),
        (false, 8, 4, 500)
    );
    let parsed: BurstConfig = serde_json::from_str(r#"{"enabled": true}"#).unwrap();
    assert_eq!(
        parsed,
        BurstConfig {
            enabled: true,
            ..BurstConfig::default()
        }
    );
    rejects(
        |c| c.benchmark.burst.cameras = 0,
        "benchmark.burst.cameras",
        "1 and 32",
    );
    rejects(
        |c| c.benchmark.burst.cameras = 33,
        "benchmark.burst.cameras",
        "1 and 32",
    );
    rejects(
        |c| c.benchmark.burst.images = 21,
        "benchmark.burst.images",
        "1 and 20",
    );
    rejects(
        |c| c.benchmark.burst.interval_ms = 49,
        "benchmark.burst.interval_ms",
        "50 and 5000",
    );
    rejects(
        |c| c.benchmark.burst.interval_ms = 5001,
        "benchmark.burst.interval_ms",
        "50 and 5000",
    );
    for (c, k, i) in [(1, 1, 50), (32, 20, 5000)] {
        assert!(
            check(|cfg| {
                cfg.benchmark.burst = BurstConfig {
                    enabled: true,
                    cameras: c,
                    images: k,
                    interval_ms: i,
                }
            })
            .is_ok()
        );
    }
    assert_eq!(b.describe(), "8 cameras x 4 images, 500 ms apart");
}

// One test per validation rule of `Config::validate`, `validate_models` and `validate_config`
// (PR-5 test gap): break exactly one field of a valid config, assert the error names it.

/// `validate_config` on `three_models()` with `edit` applied: the error text.
fn run_err(edit: impl FnOnce(&mut Config)) -> String {
    let mut c = three_models();
    edit(&mut c);
    format!("{:#}", validate_config(&c).unwrap_err())
}

#[test]
fn rule_port_zero() {
    assert!(check(|c| c.port = 0).unwrap_err().contains("port:"));
}

#[test]
fn rule_request_timeout_secs_out_of_range() {
    let e = check(|c| c.request_timeout_secs = 0).unwrap_err();
    assert!(e.contains("request_timeout_secs:"), "{e}");
}

#[test]
fn rule_worker_queue_size_too_large() {
    let e = check(|c| c.worker_queue_size = 5000).unwrap_err();
    assert!(e.contains("worker_queue_size:"), "{e}");
}

#[test]
fn rule_confidence_threshold_above_one() {
    let e = check(|c| c.confidence_threshold = 1.5).unwrap_err();
    assert!(e.contains("confidence_threshold:"), "{e}");
}

#[test]
fn rule_nms_iou_not_finite() {
    let e = check(|c| c.nms_iou = f32::INFINITY).unwrap_err();
    assert!(e.contains("nms_iou:"), "{e}");
}

#[test]
fn rule_intra_threads_too_large() {
    let e = check(|c| c.intra_threads = 300).unwrap_err();
    assert!(e.contains("intra_threads:"), "{e}");
}

#[test]
fn rule_preprocess_threads_too_large() {
    let e = check(|c| c.preprocess_threads = 300).unwrap_err();
    assert!(e.contains("preprocess_threads:"), "{e}");
}

#[test]
fn rule_inflight_too_large() {
    let e = check(|c| c.inflight = 65).unwrap_err();
    assert!(e.contains("inflight:"), "{e}");
}

#[test]
fn performance_hint_parses_defaults_and_round_trips() {
    use crate::profile::PerformanceHint::{Latency, Throughput};
    // Unset by default and absent from writes (top level and model entry).
    let c: Config = serde_json::from_str(r#"{"models": [{"path": "a.onnx"}]}"#).unwrap();
    assert_eq!(c.performance_hint, None);
    assert_eq!(c.models[0].performance_hint, None);
    assert_eq!(Config::default().performance_hint, None);
    let text = serde_json::to_string(&c).unwrap();
    assert!(!text.contains("performance_hint"), "{text}");
    assert_eq!(c.hint_for(&c.models[0]), None);
    assert_eq!(c.concurrency_overrides(&c.models[0]).hint, None);
    // Set: read, the model's own value wins, written back as given.
    let c: Config = serde_json::from_str(
        r#"{"performance_hint": "throughput",
                "models": [{"path": "a.onnx"}, {"path": "b.onnx", "performance_hint": "latency"}]}"#,
    )
    .unwrap();
    assert_eq!(c.performance_hint, Some(Throughput));
    assert_eq!(c.hint_for(&c.models[0]), Some(Throughput));
    assert_eq!(c.hint_for(&c.models[1]), Some(Latency));
    assert_eq!(c.concurrency_overrides(&c.models[1]).hint, Some(Latency));
    let back: Config = serde_json::from_value(serde_json::to_value(&c).unwrap()).unwrap();
    assert_eq!(back.performance_hint, Some(Throughput));
    assert_eq!(back.models[1].performance_hint, Some(Latency));
    let v = serde_json::to_value(&c).unwrap();
    assert_eq!(v["performance_hint"], "throughput");
    assert_eq!(v["models"][1]["performance_hint"], "latency");
    assert!(v["models"][0].get("performance_hint").is_none());
    assert!(validate_config(&c).is_ok());
    // Anything else is a parse error naming the key.
    let e = serde_json::from_str::<Config>(r#"{"performance_hint": "fast"}"#)
        .unwrap_err()
        .to_string();
    assert!(e.contains("fast") || e.contains("variant"), "{e}");
    assert!(
        serde_json::from_str::<Config>(
            r#"{"models": [{"path": "a.onnx", "performance_hint": "THROUGHPUT"}]}"#
        )
        .is_err()
    );
}

#[test]
fn rule_ort_gpu_mem_limit() {
    assert!(check(|c| c.ort_gpu_mem_limit_mb = None).is_ok());
    assert!(check(|c| c.ort_gpu_mem_limit_mb = Some(2048)).is_ok());
    for bad in [0, 63, MAX_ORT_GPU_MEM_LIMIT_MB + 1] {
        let e = check(|c| c.ort_gpu_mem_limit_mb = Some(bad)).unwrap_err();
        assert!(e.contains("ort_gpu_mem_limit_mb:"), "{e}");
    }
    // Absent from a file that does not set it, read back when set.
    let c: Config = serde_json::from_str("{}").unwrap();
    assert_eq!(c.ort_gpu_mem_limit_mb, None);
    assert!(
        !serde_json::to_string(&c)
            .unwrap()
            .contains("ort_gpu_mem_limit_mb")
    );
    let c: Config = serde_json::from_str(r#"{"ort_gpu_mem_limit_mb": 1536}"#).unwrap();
    assert_eq!(c.ort_gpu_mem_limit_mb, Some(1536));
}

#[test]
fn concurrency_overrides_mark_the_default_model() {
    let model = |name: &str, enabled: bool| ModelConfig {
        name: Some(name.into()),
        enabled,
        ..ModelConfig::default()
    };
    let mut c = Config {
        models: vec![model("off", false), model("a", true), model("b", true)],
        ..Config::default()
    };
    // No default_model: the first enabled model.
    let marks = |c: &Config| -> Vec<bool> {
        c.models
            .iter()
            .map(|m| c.concurrency_overrides(m).default_model)
            .collect()
    };
    assert_eq!(marks(&c), [false, true, false]);
    c.default_model = Some("B".into());
    assert_eq!(marks(&c), [false, false, true]);
}

#[test]
fn rule_ort_sessions_too_large() {
    let e = check(|c| c.ort_sessions = 17).unwrap_err();
    assert!(e.contains("ort_sessions:"), "{e}");
}

#[test]
fn rule_gpu_index_too_large() {
    let e = check(|c| c.gpu_index = 65).unwrap_err();
    assert!(e.contains("gpu_index:"), "{e}");
}

#[test]
fn rule_max_image_pixels_too_small() {
    let e = check(|c| c.max_image_pixels = 1).unwrap_err();
    assert!(e.contains("max_image_pixels:"), "{e}");
}

#[test]
fn rule_save_image_max_age_days_too_large() {
    let e = check(|c| c.save_image_max_age_days = 4000).unwrap_err();
    assert!(e.contains("save_image_max_age_days:"), "{e}");
}

#[test]
fn rule_save_image_max_mb_too_large() {
    let e = check(|c| c.save_image_max_mb = 2_000_000).unwrap_err();
    assert!(e.contains("save_image_max_mb:"), "{e}");
}

#[test]
fn rule_models_dir_empty() {
    let e = check(|c| c.models_dir = PathBuf::new()).unwrap_err();
    assert!(e.contains("models_dir:"), "{e}");
}

#[test]
fn rule_device_unparsable() {
    let e = check(|c| c.device = "xpu".into()).unwrap_err();
    assert!(e.contains("device:"), "{e}");
}

#[test]
fn rule_benchmark_warmup_too_large() {
    let e = check(|c| c.benchmark.warmup = 5000).unwrap_err();
    assert!(e.contains("benchmark.warmup:"), "{e}");
}

#[test]
fn rule_benchmark_repeat_per_image_too_large() {
    let e = check(|c| c.benchmark.repeat_per_image = 5000).unwrap_err();
    assert!(e.contains("benchmark.repeat_per_image:"), "{e}");
}

#[test]
fn rule_benchmark_weights_accuracy_above_one() {
    let e = check(|c| c.benchmark.weights.accuracy = 1.5).unwrap_err();
    assert!(e.contains("benchmark.weights.accuracy:"), "{e}");
}

#[test]
fn rule_benchmark_weights_speed_negative() {
    let e = check(|c| c.benchmark.weights.speed = -0.1).unwrap_err();
    assert!(e.contains("benchmark.weights.speed:"), "{e}");
}

#[test]
fn rule_models_path_empty() {
    let e = run_err(|c| c.models[0].path = PathBuf::new());
    assert!(e.contains("models:") && e.contains("`path`"), "{e}");
}

#[test]
fn rule_models_name_duplicate() {
    let e = run_err(|c| c.models[1].name = Some("A".into()));
    assert!(e.contains("models:") && e.contains("duplicate"), "{e}");
}

#[test]
fn rule_models_device_unparsable() {
    let e = run_err(|c| c.models[0].device = Some("xpu".into()));
    assert!(e.contains("'a' device"), "{e}");
}

#[test]
fn rule_models_confidence_threshold_above_one() {
    let e = run_err(|c| c.models[0].confidence_threshold = Some(2.0));
    assert!(e.contains("'a' confidence_threshold"), "{e}");
}

#[test]
fn rule_models_inflight_too_large() {
    let e = run_err(|c| c.models[0].inflight = Some(65));
    assert!(e.contains("'a' inflight"), "{e}");
}

#[test]
fn rule_models_empty_list() {
    let e = validate_models(&[]).unwrap_err().to_string();
    assert!(e.contains("models: at least one model"), "{e}");
    let e = run_err(|c| c.models.clear());
    assert!(e.contains("models: at least one model"), "{e}");
}

#[test]
fn rule_models_none_enabled() {
    let e = run_err(|c| c.models.iter_mut().for_each(|m| m.enabled = false));
    assert!(e.contains("models:") && e.contains("enabled"), "{e}");
}

#[test]
fn rule_default_model_unknown() {
    let e = run_err(|c| c.default_model = Some("nope".into()));
    assert!(e.contains("default_model:"), "{e}");
}

#[test]
fn rule_check_threshold_and_range_helpers() {
    assert!(
        check_threshold("x", -0.5)
            .unwrap_err()
            .to_string()
            .starts_with("x:")
    );
    assert!(
        check_range("y", 9u32, 0, 3)
            .unwrap_err()
            .to_string()
            .starts_with("y:")
    );
}

#[test]
fn load_rejects_invalid_values_naming_the_key() {
    let dir = std::env::temp_dir().join(format!("bop-cfg-val-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("c.json");
    std::fs::write(&path, r#"{"confidence_threshold":5}"#).unwrap();
    let err = format!("{:#}", Config::load(&path).unwrap_err());
    assert!(
        err.contains("confidence_threshold: must be between 0 and 1, got 5"),
        "{err}"
    );
    std::fs::write(&path, r#"{"port":4000}"#).unwrap();
    assert_eq!(Config::load(&path).unwrap().port, 4000);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn format_is_written_and_a_file_without_one_is_read_into_the_current_format() {
    let old: Config = serde_json::from_str(r#"{"port": 4000}"#).unwrap();
    assert_eq!(old.format, CONFIG_FORMAT, "a 0.2.0 file has no format");
    let text = old.saved_text().unwrap();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["format"], CONFIG_FORMAT);
    assert!(
        text.trim_start_matches(['{', '\n', ' '])
            .starts_with("\"format\""),
        "{text}"
    );
    // A file of an older format is saved in the current one.
    let older = Config {
        format: 0,
        ..Config::default()
    };
    older.validate().unwrap();
    let v: serde_json::Value = serde_json::from_str(&older.saved_text().unwrap()).unwrap();
    assert_eq!(v["format"], CONFIG_FORMAT);
}

#[test]
fn a_config_of_a_later_format_is_refused_and_left_alone() {
    let dir = std::env::temp_dir().join(format!("bop-cfg-fmt-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("c.json");
    let later = CONFIG_FORMAT + 1;
    // A later format may change a value's type: still the format error, not a parse error.
    for text in [
        format!(r#"{{"format": {later}, "port": 4000}}"#),
        format!(r#"{{"format": {later}, "port": "a later shape"}}"#),
        format!(r#"{{"format": {}, "port": 4000}}"#, u64::from(u32::MAX) + 1),
    ] {
        std::fs::write(&path, &text).unwrap();
        let err = format!("{:#}", Config::load(&path).unwrap_err());
        assert!(err.contains("written by a later version"), "{err}");
        assert!(
            err.contains(&format!("this version reads format {CONFIG_FORMAT}")),
            "{err}"
        );
        assert!(err.contains("--config"), "names a way out: {err}");
        assert!(err.contains(&path.display().to_string()), "{err}");
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            text,
            "left as it is"
        );
    }
    // Parsed some other way (a disk edit adopted while running), validation refuses it.
    let c: Config = serde_json::from_str(&format!(r#"{{"format": {later}}}"#)).unwrap();
    let err = c.validate().unwrap_err().to_string();
    assert!(err.starts_with("format: "), "{err}");
    // The current format, an older one, and a file without one all load.
    for text in [
        format!(r#"{{"format": {CONFIG_FORMAT}, "port": 4000}}"#),
        r#"{"format": 0, "port": 4000}"#.to_string(),
        r#"{"port": 4000}"#.to_string(),
    ] {
        std::fs::write(&path, &text).unwrap();
        assert_eq!(Config::load(&path).unwrap().port, 4000, "{text}");
    }
    // Not a number: the ordinary parse error.
    std::fs::write(&path, r#"{"format": "two"}"#).unwrap();
    let err = format!("{:#}", Config::load(&path).unwrap_err());
    assert!(err.contains("cannot be used"), "{err}");
    assert!(err.contains("not of the kind its setting takes"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

/// S2b: `max_image_pixels` moved from 50 MP to 24 MP. A file of an older format (or none, as
/// 0.2.0 wrote) holding exactly the old default gets the new one, and the move is named for
/// the start's log; any other value, and the old number in a file of this format (set by the
/// user after the move), is kept. A load writes nothing.
#[test]
fn the_old_pixel_default_moves_once_through_the_format() {
    use crate::image::{MAX_IMAGE_PIXELS_DEFAULT, OLD_MAX_IMAGE_PIXELS_DEFAULT};
    assert_eq!(MAX_IMAGE_PIXELS_DEFAULT, 24_000_000);
    assert_eq!(OLD_MAX_IMAGE_PIXELS_DEFAULT, 50_000_000);
    assert_eq!(Config::default().max_image_pixels, 24_000_000);
    let dir = std::env::temp_dir().join(format!("bop-cfg-px-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("c.json");
    let cur = CONFIG_FORMAT;
    for (text, want, moved) in [
        (
            r#"{"format": 1, "max_image_pixels": 50000000}"#.to_string(),
            24_000_000,
            true,
        ),
        (
            r#"{"max_image_pixels": 50000000}"#.to_string(),
            24_000_000,
            true,
        ),
        (
            r#"{"format": 0, "max_image_pixels": 50000000}"#.to_string(),
            24_000_000,
            true,
        ),
        (
            format!(r#"{{"format": {cur}, "max_image_pixels": 50000000}}"#),
            50_000_000,
            false,
        ),
        (
            r#"{"format": 1, "max_image_pixels": 50000001}"#.to_string(),
            50_000_001,
            false,
        ),
        (
            r#"{"max_image_pixels": 30000000}"#.to_string(),
            30_000_000,
            false,
        ),
        (
            format!(r#"{{"format": {cur}, "max_image_pixels": 30000000}}"#),
            30_000_000,
            false,
        ),
        (r#"{"format": 1}"#.to_string(), 24_000_000, false),
        ("{}".to_string(), 24_000_000, false),
    ] {
        std::fs::write(&path, &text).unwrap();
        let c = Config::load(&path).unwrap();
        assert_eq!(c.max_image_pixels, want, "{text}");
        assert_eq!(c.format, CONFIG_FORMAT, "{text}");
        let notes = format_moves(&text);
        assert_eq!(!notes.is_empty(), moved, "{text}: {notes:?}");
        if moved {
            assert!(
                notes[0].contains("50000000") && notes[0].contains("24000000"),
                "{notes:?}"
            );
        }
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            text,
            "a load writes nothing"
        );
        // Saved, it is this format, so the move happens once.
        c.save(&path).unwrap();
        let again = std::fs::read_to_string(&path).unwrap();
        assert!(format_moves(&again).is_empty(), "{again}");
        assert_eq!(Config::load(&path).unwrap().max_image_pixels, want);
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Extra 49: the one "file, else the default" loader of the commands that edit the config.
/// A missing file is the default; a broken one is an error naming the way out, never the
/// default (which a save would write over the user's file).
#[test]
fn load_or_default_never_replaces_a_broken_file_with_the_default() {
    let dir = std::env::temp_dir().join(format!("bop-cfg-lod-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("c.json");
    assert_eq!(Config::load_or_default(&path).unwrap(), Config::default());
    assert!(!path.exists(), "loading creates nothing");
    std::fs::write(&path, r#"{"port": 4000}"#).unwrap();
    assert_eq!(Config::load_or_default(&path).unwrap().port, 4000);
    std::fs::write(&path, r#"{"port": "#).unwrap();
    let err = format!("{:#}", Config::load_or_default(&path).unwrap_err());
    assert!(
        err.starts_with("fix the config file, or pass --config <another file>"),
        "{err}"
    );
    assert!(err.contains(&path.display().to_string()), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

/// A config file in a folder this account may not look into is not a missing one: an error that
/// names the file, the system's reason and how to run the command, never the default config.
#[cfg(unix)]
#[test]
fn a_config_file_that_may_not_be_looked_at_is_an_error() {
    use std::os::unix::fs::PermissionsExt;
    let dir = crate::test_dirs::TempDir::new("cfg-closed");
    let closed = dir.join("data");
    std::fs::create_dir_all(&closed).unwrap();
    let path = closed.join("c.json");
    std::fs::write(&path, r#"{"port": 4000}"#).unwrap();
    let mode = |m| std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(m));
    mode(0o000).unwrap();
    // Root looks everywhere.
    let root = std::fs::metadata(&path).is_ok();
    let got = Config::load_or_default(&path);
    mode(0o700).unwrap();
    if root {
        return;
    }
    let err = format!("{:#}", got.expect_err("not the default config"));
    assert!(err.contains(&path.display().to_string()), "{err}");
    assert!(err.contains("ermission denied"), "{err}");
    assert!(err.contains(&crate::cli::shown::rights_hint()), "{err}");
}

#[test]
fn save_is_atomic_and_leaves_no_temp_file() {
    let dir = std::env::temp_dir().join(format!("bop-cfg-save-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("c.json");
    std::fs::write(&path, "old").unwrap();
    let c = Config {
        port: 4321,
        ..Default::default()
    };
    c.save(&path).unwrap();
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        c.saved_text().unwrap()
    );
    let names = || -> Vec<String> {
        let mut n: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        n.sort();
        n
    };
    assert_eq!(names(), ["c.json"], "no temporary file is left");
    // A failed write (the target is a directory) keeps nothing behind.
    let bad = dir.join("sub");
    std::fs::create_dir_all(bad.join("x")).unwrap();
    let err = format!("{:#}", c.save(&bad).unwrap_err());
    assert!(err.starts_with("writing config "), "{err}");
    assert_eq!(names(), ["c.json", "sub"]);
    std::fs::remove_dir_all(&dir).ok();
}

/// Saves keep the file's mode: the installers' `chmod 0640` survives the service's first save.
#[cfg(unix)]
#[test]
fn save_keeps_the_files_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("bop-cfg-mode-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("c.json");
    std::fs::write(&path, "{}").unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
    Config::default().save(&path).unwrap();
    let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o640);
    std::fs::remove_dir_all(&dir).ok();
}

/// Two writers saving the same file at once (as the service and a CLI command can) never
/// leave a mixed file: every read loads as one of the two configs.
#[test]
fn concurrent_saves_never_mix() {
    let dir = std::env::temp_dir().join(format!("bop-cfg-race-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = std::sync::Arc::new(dir.join("c.json"));
    let configs: Vec<Config> = [1111u16, 2222]
        .into_iter()
        .map(|port| Config {
            port,
            allowed_hosts: if port == 1111 {
                (0..30)
                    .map(|i| format!("camera-host-{i}-{}.example", "x".repeat(40)))
                    .collect()
            } else {
                Vec::new()
            },
            ..Default::default()
        })
        .collect();
    let texts: Vec<String> = configs.iter().map(|c| c.saved_text().unwrap()).collect();
    let writers: Vec<_> = configs
        .into_iter()
        .map(|c| {
            let path = path.clone();
            std::thread::spawn(move || {
                for _ in 0..50 {
                    c.save(&path).unwrap();
                }
            })
        })
        .collect();
    for w in writers {
        w.join().unwrap();
    }
    let got = std::fs::read_to_string(&*path).unwrap();
    assert!(texts.contains(&got));
    Config::load(&path).unwrap();
    let left: Vec<_> = std::fs::read_dir(&dir).unwrap().collect();
    assert_eq!(left.len(), 1, "no temporary file is left");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn log_format_parses_and_names_the_key_on_error() {
    let c: Config = serde_json::from_str(r#"{"log_format":"json"}"#).unwrap();
    assert_eq!(c.log_format, LogFormat::Json);
    let c: Config = serde_json::from_str("{}").unwrap();
    assert_eq!(c.log_format, LogFormat::Text);
    let err = serde_json::from_str::<Config>(r#"{"log_format":"xml"}"#)
        .unwrap_err()
        .to_string();
    assert!(err.contains("log_format") && err.contains("xml"), "{err}");
    let text = serde_json::to_string(&Config::default()).unwrap();
    assert!(text.contains(r#""log_format":"text""#), "{text}");
    assert_eq!(" JSON ".parse::<LogFormat>().unwrap(), LogFormat::Json);
}

#[test]
fn seed_default_model_only_fills_an_empty_list() {
    let mut c = Config::default();
    assert_eq!(c.seed_default_model().as_deref(), Some(DEFAULT_MODEL_NAME));
    assert_eq!(c.models.len(), 1);
    let m = &c.models[0];
    assert_eq!(m.path, Path::new("models").join("IPcam-general.onnx"));
    assert_eq!(m.family, ModelFamilyKind::Yolo5);
    assert!(m.enabled);
    // The seeded config is one the server runs with.
    assert!(validate_config(&c).is_ok());
    assert_eq!(c.seed_default_model(), None);
    assert_eq!(c.models.len(), 1);
}

/// Every config key (top level, model entry, `benchmark.*`) has a row `| `key` |` in
/// docs/reference/config.md. The keys are serde's field lists ([`serde_fields`]), so a
/// key written only while set (`skip_serializing_if`) or never written (a retired one still
/// read) is covered too.
#[test]
fn config_reference_documents_every_key() {
    let readme = include_str!("../../docs/reference/config.md");
    let mut missing = Vec::new();
    let mut check = |key: String| {
        if !readme.contains(&format!("| `{key}` |")) {
            missing.push(key);
        }
    };
    let top = serde_fields(Config::deserialize);
    let model = serde_fields(ModelConfig::deserialize);
    let bench = serde_fields(BenchmarkConfig::deserialize);
    // The lists are the real ones: they hold every key a fully set value serializes, and the
    // keys left out while unset.
    let holds_written = |fields: &[&str], v: serde_json::Value| {
        for k in v.as_object().expect("an object").keys() {
            assert!(fields.contains(&k.as_str()), "{k} is not in {fields:?}");
        }
    };
    holds_written(top, serde_json::to_value(night_rules_config()).unwrap());
    holds_written(model, serde_json::to_value(night_rules_model()).unwrap());
    holds_written(
        bench,
        serde_json::to_value(BenchmarkConfig::default()).unwrap(),
    );
    let unset = [
        "ort_gpu_mem_limit_mb",
        "tls_cert_path",
        "allow_remote_admin",
    ];
    assert!(unset.iter().all(|k| top.contains(k)), "{top:?}");
    assert!(model.contains(&"inflight") && model.contains(&"verify"));
    for k in top.iter().chain(model) {
        check((*k).to_string());
    }
    for k in bench {
        check(format!("benchmark.{k}"));
    }
    for k in serde_fields(BurstConfig::deserialize) {
        check(format!("benchmark.burst.{k}"));
    }
    assert!(
        missing.is_empty(),
        "docs/reference/config.md has no `| `key` |` row for: {missing:?}"
    );
}

/// A config with every night / IR rule set (globals and one model).
fn night_rules_config() -> Config {
    Config {
        night_confidence_threshold: Some(0.6),
        label_thresholds: BTreeMap::from([("car".to_string(), 0.7)]),
        night_label_thresholds: BTreeMap::from([("person".to_string(), 0.65)]),
        person_aspect: Some([0.2, 0.9]),
        min_box_area_frac: Some(0.001),
        suppress_overlaps: vec![OverlapRule {
            drop: "person".into(),
            if_overlaps: "potted plant".into(),
            iou: 0.45,
            night_only: true,
        }],
        static_suppression: StaticSuppression {
            enabled: true,
            ..Default::default()
        },
        preprocess: Some(Preprocess::Gamma(0.8)),
        night_preprocess: Some(Preprocess::CLAHE),
        verify: Some(crate::verify::VerifyConfig::with_model("m")),
        models: vec![night_rules_model()],
        ..Config::default()
    }
}

fn night_rules_model() -> ModelConfig {
    ModelConfig {
        name: Some("m".into()),
        path: "m.onnx".into(),
        night_confidence_threshold: Some(0.7),
        label_thresholds: Some(BTreeMap::from([("person".to_string(), 0.55)])),
        night_label_thresholds: Some(BTreeMap::new()),
        person_aspect: Some([0.25, 0.8]),
        min_box_area_frac: Some(0.0005),
        suppress_overlaps: Some(Vec::new()),
        static_suppression: Some(StaticSuppression::default()),
        preprocess: Some(Preprocess::None),
        night_preprocess: Some(Preprocess::Clahe {
            clip: 3.0,
            tiles: 4,
        }),
        ..Default::default()
    }
}

#[test]
fn old_config_without_night_rules_round_trips_unchanged() {
    let mut c = Config::default();
    c.models.push(ModelConfig {
        name: Some("a".into()),
        path: "models/a.onnx".into(),
        ..Default::default()
    });
    let text = c.saved_text().unwrap();
    for key in [
        "night_confidence_threshold",
        "label_thresholds",
        "night_label_thresholds",
        "person_aspect",
        "min_box_area_frac",
        "suppress_overlaps",
        "static_suppression",
        "\"preprocess\"",
        "night_preprocess",
        "verify",
    ] {
        assert!(!text.contains(key), "{key} written by default: {text}");
    }
    let back: Config = serde_json::from_str(&text).unwrap();
    assert_eq!(back, c);
    assert_eq!(back.saved_text().unwrap(), text);
}

#[test]
fn night_rules_round_trip_with_clean_numbers() {
    let c = night_rules_config();
    c.validate().unwrap();
    let text = c.saved_text().unwrap();
    let back: Config = serde_json::from_str(&text).unwrap();
    assert_eq!(back, c);
    assert_eq!(back.saved_text().unwrap(), text);
    // Through serde_json::Value (what config_merge compares) the numbers stay as typed.
    let v = serde_json::to_value(&c).unwrap().to_string();
    for want in [
        r#""night_confidence_threshold":0.6"#,
        r#""person_aspect":[0.2,0.9]"#,
        r#""min_box_area_frac":0.001"#,
        r#""night_label_thresholds":{"person":0.65}"#,
        r#""iou":0.45"#,
        r#""iou":0.85"#,
        r#""preprocess":"gamma:0.8""#,
        r#""night_preprocess":"clahe""#,
        r#""night_preprocess":"clahe:3,4""#,
    ] {
        assert!(v.contains(want), "{want} not in {v}");
    }
    // A static_suppression with only `enabled` gets the defaults.
    let c: Config = serde_json::from_str(r#"{"static_suppression":{"enabled":true}}"#).unwrap();
    assert!(c.static_suppression.enabled);
    assert_eq!(c.static_suppression.hits, 5);
}

#[test]
fn validate_verify_references() {
    use crate::verify::VerifyConfig;
    let entry = |name: &str, verify: Option<VerifyConfig>| ModelConfig {
        name: Some(name.into()),
        path: format!("{name}.onnx").into(),
        verify,
        ..Default::default()
    };
    let check = |c: Config| c.validate().map_err(|e| format!("{e:#}"));
    let v = |m: &str| Some(VerifyConfig::with_model(m));
    let ok = Config {
        models: vec![entry("a", v("B.onnx")), entry("b", None)],
        ..Config::default()
    };
    check(ok.clone()).unwrap();
    // Unknown, itself, out of range.
    let e = check(Config {
        models: vec![entry("a", v("c")), entry("b", None)],
        ..Config::default()
    })
    .unwrap_err();
    assert!(
        e.contains("'a' verify.model: 'c' is not a configured model"),
        "{e}"
    );
    let e = check(Config {
        models: vec![entry("a", v("A"))],
        ..Config::default()
    })
    .unwrap_err();
    assert!(
        e.contains("'a' verify.model: names the model itself"),
        "{e}"
    );
    let bad = VerifyConfig {
        max_crops: 0,
        ..VerifyConfig::with_model("b")
    };
    let e = check(Config {
        models: vec![entry("a", Some(bad)), entry("b", None)],
        ..Config::default()
    })
    .unwrap_err();
    assert!(e.contains("models: 'a' verify.max_crops"), "{e}");
    // A disabled entry is not checked; verifiers may verify each other (checks never
    // cascade).
    let off = VerifyConfig {
        enabled: false,
        ..VerifyConfig::default()
    };
    check(Config {
        models: vec![
            entry("a", Some(off)),
            entry("b", v("a")),
            entry("c", v("a")),
        ],
        ..ok.clone()
    })
    .unwrap();
    check(Config {
        models: vec![entry("a", v("b")), entry("b", v("a"))],
        ..Config::default()
    })
    .unwrap();
    // The global default names a configured model (it never verifies that model itself).
    check(Config {
        verify: v("b"),
        ..ok.clone()
    })
    .unwrap();
    let e = check(Config {
        verify: v("zzz"),
        ..ok.clone()
    })
    .unwrap_err();
    assert!(
        e.contains("verify.model: 'zzz' is not a configured model"),
        "{e}"
    );
    let e = check(Config {
        verify: Some(VerifyConfig {
            pad: -1.0,
            ..VerifyConfig::with_model("b")
        }),
        ..ok
    })
    .unwrap_err();
    assert!(e.starts_with("verify.pad"), "{e}");
}

#[test]
fn verify_round_trips_and_resolves_per_model() {
    use crate::verify::VerifyConfig;
    let text = r#"{"verify":{"model":"b","aliases":{"vehicle":"car"}},"models":[
            {"name":"a","path":"a.onnx"},
            {"name":"b","path":"b.onnx"},
            {"name":"c","path":"c.onnx","verify":{"enabled":false}},
            {"name":"d","path":"d.onnx","verify":{"model":"a","mode":"frame","night_only":false}}]}"#;
    let c: Config = serde_json::from_str(text).unwrap();
    c.validate().unwrap();
    let back: Config = serde_json::from_str(&c.saved_text().unwrap()).unwrap();
    assert_eq!(back, c);
    let live = |i: usize| crate::worker::verify_settings(&c, &c.models[i]);
    let a = live(0).unwrap();
    assert_eq!(a.model, "b");
    assert_eq!(a.aliases.get("vehicle").map(String::as_str), Some("car"));
    assert_eq!(live(1), None, "the verifier is never verified by itself");
    assert_eq!(live(2), None, "turned off for this model");
    let d = live(3).unwrap();
    assert_eq!(
        (d.model.as_str(), d.mode, d.night_only),
        ("a", crate::verify::VerifyMode::Frame, false)
    );
    assert_eq!(d.labels, VerifyConfig::default().labels);
}

#[test]
fn preprocess_modes_resolve_per_field() {
    let mut c = Config::default();
    let mut m = ModelConfig::default();
    assert!(c.preprocess_modes(&m).is_noop());
    c.preprocess = Some(Preprocess::Grayscale);
    c.night_preprocess = Some(Preprocess::CLAHE);
    let g = c.preprocess_modes(&m);
    assert_eq!(g.preprocess, Preprocess::Grayscale);
    assert_eq!(g.night_preprocess, Some(Preprocess::CLAHE));
    // The model's own value wins per field; `none` turns a global mode off.
    m.preprocess = Some(Preprocess::None);
    let own = c.preprocess_modes(&m);
    assert_eq!(own.preprocess, Preprocess::None);
    assert_eq!(own.night_preprocess, Some(Preprocess::CLAHE));
    m.night_preprocess = Some(Preprocess::Gamma(0.6));
    assert_eq!(
        c.preprocess_modes(&m).night_preprocess,
        Some(Preprocess::Gamma(0.6))
    );
    // A bad mode is a parse error that lists the accepted forms.
    let e = serde_json::from_str::<Config>(r#"{"preprocess":"sharpen"}"#)
        .unwrap_err()
        .to_string();
    assert!(e.contains("not a mode") && e.contains("clahe"), "{e}");
}

#[test]
fn validate_night_rules() {
    let night = |f: fn(&mut Config)| {
        let mut c = Config::default();
        f(&mut c);
        c.validate().map_err(|e| format!("{e:#}"))
    };
    assert!(night(|c| *c = night_rules_config()).is_ok());
    let e = night(|c| c.night_confidence_threshold = Some(1.5)).unwrap_err();
    assert!(
        e.contains("night_confidence_threshold: must be between 0 and 1"),
        "{e}"
    );
    let e = night(|c| {
        c.label_thresholds.insert("person".into(), -0.1);
    })
    .unwrap_err();
    assert!(e.contains("label_thresholds.person"), "{e}");
    let e = night(|c| {
        c.night_label_thresholds.insert(" ".into(), 0.5);
    })
    .unwrap_err();
    assert!(
        e.contains("night_label_thresholds: has an empty label"),
        "{e}"
    );
    for bad in [
        [0.9, 0.2],
        [0.5, 0.5],
        [-0.1, 0.9],
        [0.2, 50.0],
        [f32::NAN, 1.0],
    ] {
        let c = Config {
            person_aspect: Some(bad),
            ..Config::default()
        };
        let e = format!("{:#}", c.validate().unwrap_err());
        assert!(e.contains("person_aspect: must be [min, max]"), "{e}");
    }
    let e = night(|c| c.min_box_area_frac = Some(2.0)).unwrap_err();
    assert!(e.contains("min_box_area_frac"), "{e}");
    let rule = |drop: &str, iou: f32| OverlapRule {
        drop: drop.into(),
        if_overlaps: "potted plant".into(),
        iou,
        night_only: false,
    };
    let mut c = Config {
        suppress_overlaps: vec![rule("person", 0.5), rule("", 0.5)],
        ..Config::default()
    };
    let e = format!("{:#}", c.validate().unwrap_err());
    assert!(e.contains("suppress_overlaps[1]"), "{e}");
    c.suppress_overlaps = vec![rule("person", 0.0)];
    let e = format!("{:#}", c.validate().unwrap_err());
    assert!(
        e.contains("suppress_overlaps[0].iou: must be above 0"),
        "{e}"
    );
    // QA-044: a same-label rule still loads (it is skipped and warned about once).
    c.suppress_overlaps = vec![OverlapRule {
        if_overlaps: "Person".into(),
        ..rule("person", 0.5)
    }];
    c.validate().unwrap();
    assert!(first_self_overlap("test-only:suppress_overlaps[0]:x"));
    assert!(!first_self_overlap("test-only:suppress_overlaps[0]:x"));
    let e = night(|c| c.static_suppression.hits = 0).unwrap_err();
    assert!(e.contains("static_suppression.hits"), "{e}");
    // Per model: the error names the model.
    let mut c = Config::default();
    c.models.push(ModelConfig {
        person_aspect: Some([1.0, 0.5]),
        ..night_rules_model()
    });
    let e = format!("{:#}", c.validate().unwrap_err());
    assert!(e.contains("models: 'm' person_aspect"), "{e}");
    let mut c = Config::default();
    c.models.push(ModelConfig {
        static_suppression: Some(StaticSuppression {
            window_minutes: 0,
            ..Default::default()
        }),
        ..night_rules_model()
    });
    let e = format!("{:#}", c.validate().unwrap_err());
    assert!(
        e.contains("models: 'm' static_suppression.window_minutes"),
        "{e}"
    );
}

/// The warning about a rule with one label on both sides is said once. The start's check comes before
/// logging is set up: it is kept for the log then, not lost.
#[test]
fn a_rule_without_effect_is_in_the_log_of_a_start() {
    if !crate::test_dirs::in_own_process(
        "config::tests::a_rule_without_effect_is_in_the_log_of_a_start",
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("selfrule");
    let path = dir.join("config.json");
    let text = r#"{"suppress_overlaps": [{"drop": "person", "if_overlaps": "Person"}]}"#;
    std::fs::write(&path, text).unwrap();
    for lines in [1, 0] {
        Config::load(&path).unwrap();
        let said = crate::logbuf::take_early();
        assert_eq!(said.len(), lines, "{said:?}");
        assert!(
            said.iter()
                .all(|(_, m)| m.contains("the rule has no effect"))
        );
    }
}

fn profiled(map: &[(&str, f32)]) -> Config {
    let mut c = Config {
        models: vec![ModelConfig {
            name: Some("m".into()),
            path: "models/m.onnx".into(),
            device_thresholds: map.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
            ..Default::default()
        }],
        ..Default::default()
    };
    c.normalize();
    c
}

#[test]
fn device_thresholds_round_trip_and_skip_when_empty() {
    let c = profiled(&[]);
    let text = serde_json::to_string(&c).unwrap();
    assert!(!text.contains("device_thresholds"), "{text}");
    // An old file without the key loads with an empty map.
    let back: Config = serde_json::from_str(&text).unwrap();
    assert!(back.models[0].device_thresholds.is_empty());

    let c = profiled(&[("ort:coreml", 0.299_999), ("openvino:cpu", 0.344)]);
    let text = serde_json::to_string(&c).unwrap();
    assert!(
        text.contains(r#""device_thresholds":{"openvino:cpu":0.34,"ort:coreml":0.3}"#),
        "{text}"
    );
    let mut back: Config = serde_json::from_str(&text).unwrap();
    back.normalize();
    assert_eq!(back, c);
    assert!(back.validate().is_ok());
}

#[test]
fn device_threshold_keys_are_canonical() {
    for (raw, want) in [
        ("GPU", "openvino:gpu"),
        ("gpu.1", "openvino:gpu.1"),
        (" ORT:CoreML ", "ort:coreml"),
        ("ort:cuda:0", "ort:cuda:0"),
        ("CPU", "openvino:cpu"),
    ] {
        assert_eq!(device_threshold_key(raw).unwrap(), want, "{raw}");
    }
    let e = format!("{:#}", device_threshold_key("auto").unwrap_err());
    assert!(e.contains("one device"), "{e}");
    assert!(device_threshold_key("nonsense").is_err());
    assert!(device_threshold_key("ort:coreml:1").is_err());

    // normalize canonicalizes keys and rounds values; bad keys stay for validation.
    let c = profiled(&[("GPU", 0.333), ("auto", 0.5), ("bogus", 0.4)]);
    let keys: Vec<&String> = c.models[0].device_thresholds.keys().collect();
    assert_eq!(keys, ["auto", "bogus", "openvino:gpu"]);
    assert_eq!(c.models[0].device_thresholds["openvino:gpu"], 0.33);
    // Two spellings of one device: both kept as written, validation names them.
    let c = profiled(&[("GPU", 0.3), ("openvino:gpu", 0.4)]);
    let keys: Vec<&String> = c.models[0].device_thresholds.keys().collect();
    assert_eq!(keys, ["GPU", "openvino:gpu"]);
}

#[test]
fn device_thresholds_validation() {
    let err = |map: &[(&str, f32)]| format!("{:#}", profiled(map).validate().unwrap_err());
    let e = err(&[("auto", 0.3)]);
    assert!(
        e.contains("models: 'm' device_thresholds 'auto'") && e.contains("one device"),
        "{e}"
    );
    let e = err(&[("nonsense", 0.3)]);
    assert!(e.contains("device_thresholds 'nonsense'"), "{e}");
    let e = err(&[("GPU", 0.3), ("openvino:gpu", 0.4)]);
    assert!(e.contains("name the same device"), "{e}");
    let e = err(&[("openvino:gpu", 0.3), ("openvino:gpu.0", 0.4)]);
    assert!(e.contains("name the same device"), "{e}");
    let e = err(&[("ort:cpu", 1.5)]);
    assert!(
        e.contains("device_thresholds 'ort:cpu': must be between 0 and 1"),
        "{e}"
    );
    assert!(profiled(&[("ort:cpu", f32::NAN)]).validate().is_err());
    assert!(profiled(&[("ort:cpu", -0.1)]).validate().is_err());
    // Distinct indices are distinct devices; 0 and 1 are in range.
    let ok = profiled(&[
        ("openvino:gpu", 0.0),
        ("openvino:gpu.1", 1.0),
        ("ort:cuda", 0.4),
    ]);
    assert!(ok.validate().is_ok());
}

#[test]
fn threshold_on_prefers_profile_then_model_then_global() {
    let mut m = profiled(&[
        ("ort:coreml", 0.3),
        ("openvino:gpu", 0.25),
        ("ort:cuda:1", 0.2),
    ])
    .models
    .remove(0);
    let src = |s: &str| ThresholdSource::Device(s.into());
    assert_eq!(
        m.threshold_on(Some("ort:coreml"), 0.5),
        (0.3, src("ort:coreml"))
    );
    // No model value: the global one.
    assert_eq!(
        m.threshold_on(Some("openvino:cpu"), 0.5),
        (0.5, ThresholdSource::Global)
    );
    assert_eq!(m.threshold_on(None, 0.5), (0.5, ThresholdSource::Global));
    assert_eq!(
        m.threshold_on(Some("auto"), 0.5),
        (0.5, ThresholdSource::Global)
    );
    m.confidence_threshold = Some(0.38);
    assert_eq!(
        m.threshold_on(Some("openvino:cpu"), 0.5),
        (0.38, ThresholdSource::Model)
    );
    assert_eq!(m.threshold_on(None, 0.5), (0.38, ThresholdSource::Model));
    // gpu == gpu.0, any spelling; gpu.1 is another device.
    for d in ["openvino:gpu", "openvino:gpu.0", "GPU", "GPU.0"] {
        assert_eq!(
            m.threshold_on(Some(d), 0.5),
            (0.25, src("openvino:gpu")),
            "{d}"
        );
    }
    assert_eq!(
        m.threshold_on(Some("openvino:gpu.1"), 0.5).1,
        ThresholdSource::Model
    );
    // ort:cuda:1 only matches index 1; ort:cuda (index 0) does not.
    assert_eq!(m.threshold_on(Some("ort:cuda:1"), 0.5).0, 0.2);
    assert_eq!(
        m.threshold_on(Some("ort:cuda"), 0.5).1,
        ThresholdSource::Model
    );
    assert_eq!(
        lookup_device_threshold(&m.device_thresholds, "ort:coreml"),
        Some(0.3)
    );
    assert_eq!(
        lookup_device_threshold(&m.device_thresholds, "ort:cpu"),
        None
    );
    // An exact key wins over a tolerant match.
    let map: BTreeMap<String, f32> = [
        ("openvino:gpu".to_string(), 0.1),
        ("openvino:gpu.0".to_string(), 0.2),
    ]
    .into();
    assert_eq!(lookup_device_threshold(&map, "openvino:gpu.0"), Some(0.2));
    assert_eq!(lookup_device_threshold(&map, "openvino:gpu"), Some(0.1));
}

#[test]
fn threshold_source_labels_and_serializes() {
    let d = ThresholdSource::Device("ort:coreml".into());
    assert_eq!(d.label(), "profile for ort:coreml");
    assert_eq!(ThresholdSource::Model.to_string(), "model");
    assert_eq!(
        serde_json::to_string(&ThresholdSource::Global).unwrap(),
        r#""global""#
    );
    assert_eq!(
        serde_json::to_string(&d).unwrap(),
        r#""profile for ort:coreml""#
    );
}
