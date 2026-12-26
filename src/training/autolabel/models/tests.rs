//! Tests of the models a run can label with ([`super`]): the list and its order, ids, and the
//! config entry a chosen one becomes.

use super::*;

struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn setup() -> (Tmp, Config) {
    let d = std::env::temp_dir().join(format!("bop-al-models-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(d.join("models")).unwrap();
    let mut c = Config {
        download_dir: Some(d.clone()),
        ..Config::default()
    };
    c.seed_default_model();
    (Tmp(d), c)
}

fn opt(source: Source, name: &str, enabled: bool, size: u64) -> ModelOption {
    ModelOption {
        id: name.into(),
        source,
        name: name.into(),
        installed: true,
        in_config: source == Source::Config,
        enabled,
        family: "auto".into(),
        classes: None,
        coco: false,
        size_bytes: size,
        needs_export: false,
        large: false,
        license: String::new(),
        note: String::new(),
        device: "auto".into(),
        confirm_license: false,
    }
}

#[test]
fn options_sort_config_enabled_first_then_local_then_catalog_by_size() {
    let mut v = vec![
        opt(Source::Catalog, "small", false, 10),
        opt(Source::Local, "zeta", false, 1),
        opt(Source::Config, "off", false, 0),
        opt(Source::Catalog, "big", false, 100),
        opt(Source::Local, "alpha", false, 1),
        opt(Source::Config, "on", true, 0),
        opt(Source::Config, "on2", true, 0),
    ];
    sort_options(&mut v);
    let names: Vec<&str> = v.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(names, ["on", "on2", "off", "alpha", "zeta", "big", "small"]);
}

#[test]
fn catalog_options_carry_size_licence_export_and_the_large_gate() {
    let ready = CatalogFacts {
        installed: false,
        toolchain_ready: true,
        toolchain_download: 0,
    };
    let rf = res_catalog::model("rfdetr-base").unwrap();
    let o = catalog_option(rf, ready, "auto");
    assert_eq!(o.id, "resource:model:rfdetr-base");
    assert_eq!(
        (o.source, o.name.as_str()),
        (Source::Catalog, "rfdetr-base")
    );
    assert_eq!(
        (o.classes, o.coco, o.family.as_str()),
        (Some(80), true, "rfdetr")
    );
    assert_eq!(o.size_bytes, rf.size());
    assert!(!o.needs_export && !o.large && !o.installed);
    assert_eq!(o.license, "Apache-2.0");
    // An export: the toolchain not set up makes it large; its notice is the note.
    let y = res_catalog::export_model("yolo26n").unwrap();
    let fresh = CatalogFacts {
        installed: false,
        toolchain_ready: false,
        toolchain_download: 400_000_000,
    };
    let o = catalog_option(y, fresh, "openvino:cpu");
    assert!(o.needs_export && o.large, "{o:?}");
    assert!(o.note.contains("400 MB"), "{}", o.note);
    assert_eq!(o.device, "openvino:cpu");
    let o = catalog_option(y, ready, "auto");
    assert!(o.needs_export && !o.large);
    let done = CatalogFacts {
        installed: true,
        ..fresh
    };
    let o = catalog_option(y, done, "auto");
    assert!(!o.needs_export && !o.large && o.installed);
    // A non-commercial model says so.
    let d = res_catalog::export_model("deimv2-s").unwrap();
    let o = catalog_option(d, ready, "auto");
    assert!(restricted_license(&o.license), "{}", o.license);
    assert!(o.note.contains("confirm the licence"), "{}", o.note);
    // MegaDetector: three classes, not COCO.
    let md = res_catalog::EXPORT_MODELS
        .iter()
        .find(|r| r.model_name().is_some_and(|n| n.starts_with("mdv6-")))
        .unwrap();
    let o = catalog_option(md, ready, "auto");
    assert_eq!((o.classes, o.coco), (Some(3), false));
    // The JSON contract.
    let v = serde_json::to_value(&o).unwrap();
    for k in [
        "id",
        "source",
        "name",
        "installed",
        "in_config",
        "enabled",
        "family",
        "classes",
        "coco",
        "size_bytes",
        "needs_export",
        "large",
        "license",
        "note",
        "device",
    ] {
        assert!(v.get(k).is_some(), "{k}: {v}");
    }
    assert_eq!(v["source"], "catalog");
}

#[test]
fn the_list_has_config_local_and_catalog_models() {
    let (t, mut c) = setup();
    let models = t.0.join("models");
    std::fs::write(models.join("mine.onnx"), b"x").unwrap();
    std::fs::write(models.join("mine.yaml"), "names: [person, motorbike]\n").unwrap();
    std::fs::write(models.join("night.onnx"), b"x").unwrap();
    std::fs::write(models.join("night.yaml"), "names: [cat]\nfamily: rfdetr\n").unwrap();
    c.models.push(ModelConfig {
        name: Some("off".into()),
        path: models.join("gone.onnx"),
        enabled: false,
        ..ModelConfig::default()
    });
    let v = model_options(&c);
    let first = &v[0];
    assert_eq!(
        (first.source, first.name.as_str(), first.enabled),
        (Source::Config, "IPcam-general", true)
    );
    assert!(!first.installed && first.note.contains("not there yet"));
    assert_eq!(v[1].name, "off");
    let local = v.iter().find(|o| o.source == Source::Local).unwrap();
    assert_eq!(local.id, "local:mine.onnx");
    assert_eq!((local.classes, local.coco), (Some(2), true));
    assert_eq!(local.family, "auto");
    assert!(local.note.contains("auto (detected when"), "{local:?}");
    let trained = v.iter().find(|o| o.id == "local:night.onnx").unwrap();
    assert_eq!(trained.family, "rfdetr");
    assert!(trained.note.contains("auto (rfdetr when"), "{trained:?}");
    // The seeded IPcam-general is in the config: not offered again from the catalog.
    assert!(
        !v.iter()
            .any(|o| o.source == Source::Catalog && o.name == "IPcam-general")
    );
    let cat: Vec<&ModelOption> = v.iter().filter(|o| o.source == Source::Catalog).collect();
    assert!(cat.iter().any(|o| o.name == "rfdetr-base"), "{cat:?}");
    assert!(cat.windows(2).all(|w| w[0].size_bytes >= w[1].size_bytes));
}

#[test]
fn ids_resolve_to_config_local_and_catalog_models() {
    let (t, c) = setup();
    let models = t.0.join("models");
    std::fs::write(models.join("mine.onnx"), b"x").unwrap();
    let p = resolve(&c, "ipcam-general", None).unwrap();
    assert_eq!(
        p.target,
        Target::Config {
            name: "IPcam-general".into()
        }
    );
    assert_eq!(p.labeler(), "model:IPcam-general@auto");
    let p = resolve(&c, "IPcam-general", Some("CPU")).unwrap();
    assert_eq!(p.device, "openvino:cpu");
    assert!(resolve(&c, "IPcam-general", Some("tpu")).is_err());
    let p = resolve(&c, "local:mine.onnx", None).unwrap();
    assert_eq!(p.name, "mine");
    assert!(matches!(p.target, Target::Local { .. }));
    for bad in ["local:../x.onnx", "local:nope.onnx", "local:"] {
        assert!(resolve(&c, bad, None).is_err(), "{bad}");
    }
    let p = resolve(&c, "resource:model:rfdetr-base", None).unwrap();
    assert_eq!(p.install, Some(Install::Download));
    assert_eq!(p.labeler(), "model:rfdetr-base@auto");
    let p = resolve(&c, "resource:model:rfdetr-large", None).unwrap();
    assert_eq!(p.install, Some(Install::Export));
    // A plain catalog name works too; an export needs one.
    let p = resolve(&c, "yolo26n", None).unwrap();
    assert_eq!(p.install, Some(Install::Export));
    let p = resolve(&c, "resource:model:deimv2-s", None).unwrap();
    assert!(p.restricted.is_some());
    // The catalog id of a configured model is that entry.
    let p = resolve(&c, "resource:model:IPcam-general", None).unwrap();
    assert!(matches!(p.target, Target::Config { .. }), "{p:?}");
    let e = resolve(&c, "unicorn", None).unwrap_err().to_string();
    assert!(e.contains("/v1/autolabel/models"), "{e}");
    assert!(resolve(&c, "resource:openvino-runtime", None).is_err());
}

#[test]
fn local_and_catalog_models_are_added_disabled() {
    let (t, mut c) = setup();
    let models = t.0.join("models");
    std::fs::write(models.join("mine.onnx"), b"x").unwrap();
    let p = resolve(&c, "local:mine.onnx", None).unwrap();
    let msg = add_disabled(&mut c, &p).unwrap();
    assert!(msg.contains("disabled"), "{msg}");
    let m = entry_of(&c, &p).unwrap();
    assert!(!m.enabled);
    assert_eq!(m.family, ModelFamilyKind::Auto);
    assert_eq!(c.models.len(), 2);
    // Once added, the same id is the config entry.
    assert!(matches!(
        resolve(&c, "local:mine.onnx", None).unwrap().target,
        Target::Config { .. }
    ));
    assert!(add_disabled(&mut c, &p).unwrap().contains("already"));
    // Also when no model is enabled (Add to config would enable the first one).
    let mut empty = Config {
        download_dir: Some(t.0.clone()),
        ..Config::default()
    };
    let p = resolve(&empty, "local:mine.onnx", None).unwrap();
    add_disabled(&mut empty, &p).unwrap();
    assert!(!empty.models[0].enabled);
    // A catalog model (installed by the run first; here by hand).
    let rf = res_catalog::model("rfdetr-base").unwrap();
    let p = resolve(&c, "resource:model:rfdetr-base", None).unwrap();
    assert!(add_disabled(&mut c, &p).is_err(), "not installed yet");
    for part in rf.parts {
        std::fs::write(models.join(part.file_name), b"x").unwrap();
    }
    add_disabled(&mut c, &p).unwrap();
    let m = entry_of(&c, &p).unwrap();
    assert!(!m.enabled);
    assert_eq!(m.family, ModelFamilyKind::RfDetr);
    // Another entry with the name: refused with the fix.
    let mut clash = c.clone();
    clash.models.retain(|m| m.effective_name() != "mine");
    clash.models.push(ModelConfig {
        name: Some("mine".into()),
        path: models.join("other.onnx"),
        ..ModelConfig::default()
    });
    let p = Plan::local(&models, "mine.onnx");
    let e = add_disabled(&mut clash, &p).unwrap_err().to_string();
    assert!(e.contains("rename"), "{e}");
}

/// Test plans built by hand.
struct Plan;
impl Plan {
    fn local(models: &Path, file: &str) -> ModelPlan {
        ModelPlan {
            id: format!("local:{file}"),
            target: Target::Local {
                file: file.into(),
                path: models.join(file),
            },
            name: Path::new(file)
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .to_string(),
            device: "auto".into(),
            install: None,
            restricted: None,
        }
    }
}

#[test]
fn the_file_writer_saves_the_edit() {
    let (t, _) = setup();
    let path = t.0.join("cfg.json");
    let w = FileConfigWriter { path: path.clone() };
    let (c, msg) = w
        .update(&mut |c| {
            c.collect.classes = vec!["person".into()];
            Ok(())
        })
        .unwrap();
    assert!(msg.contains("cfg.json"));
    assert_eq!(c.collect.classes, ["person"]);
    assert_eq!(Config::load(&path).unwrap().collect.classes, ["person"]);
    // QA-017: an edit that changes nothing (the Review folder it already has) leaves the
    // file alone, bytes and modification time, and does not say "saved".
    let dir = t.0.join("review");
    std::fs::create_dir_all(&dir).unwrap();
    w.update(&mut |c| crate::collect::config::set_review_dir(c, Some(dir.clone())))
        .unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
    let (c, msg) = w
        .update(&mut |c| crate::collect::config::set_review_dir(c, Some(dir.clone())))
        .unwrap();
    assert!(!msg.contains("saved"), "{msg}");
    assert!(
        msg.starts_with("unchanged ") && msg.contains("cfg.json"),
        "{msg}"
    );
    assert_eq!(c.collect.classes, ["person"]);
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), mtime);
}
