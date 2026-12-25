//! Tests of Remove ([`super`]): the config entries that block it or go with it, and a pending
//! update.

use super::*;
use crate::config::ModelConfig;

/// A data root with `download_dir` pointing at it; removed on drop.
struct Root(PathBuf);

impl Drop for Root {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn setup(models: Vec<ModelConfig>) -> (Root, Config) {
    let root = std::env::temp_dir().join(format!("bop-remove-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(root.join("models")).unwrap();
    let config = Config {
        download_dir: Some(root.clone()),
        models,
        ..Default::default()
    };
    (Root(root), config)
}

fn entry(name: &str, path: &str, enabled: bool) -> ModelConfig {
    ModelConfig {
        name: Some(name.into()),
        path: path.into(),
        enabled,
        ..Default::default()
    }
}

fn names(c: &Config) -> Vec<String> {
    c.models.iter().map(|m| m.effective_name()).collect()
}

fn dfine_m() -> &'static Resource {
    catalog::model("dfine-m").expect("dfine-m is in the catalog")
}

fn install(root: &Path, res: &Resource) {
    for p in res.parts {
        std::fs::write(root.join("models").join(p.file_name), b"x").unwrap();
    }
}

/// RA resources-11: a runtime's downloaded update whose install is gone (deleted by hand) is
/// still removable; nothing else is touched.
#[test]
fn remove_deletes_a_pending_update_without_its_install() {
    let (root, c) = setup(Vec::new());
    let p = catalog::Platform::current();
    let Some(res) = catalog::openvino_runtime(p.os, p.arch) else {
        return;
    };
    let dir = target_dir(&c, res);
    assert!(!dir.exists());
    let e = remove(None, &c, res.id).unwrap_err();
    assert!(e.message().contains("not installed"), "{e}");
    let pending = manager::pending_dir(&dir).unwrap();
    std::fs::create_dir_all(&pending).unwrap();
    std::fs::write(pending.join("lib.bin"), b"x").unwrap();
    let m = manager::Manifest {
        id: res.id.into(),
        version: res.version.into(),
        sha256: Vec::new(),
        files: vec!["lib.bin".into()],
    };
    std::fs::write(
        pending.join(manager::MANIFEST_FILE),
        serde_json::to_vec(&m).unwrap(),
    )
    .unwrap();
    let other = root.0.join("models").join("keep.onnx");
    std::fs::write(&other, b"x").unwrap();
    remove(None, &c, res.id).unwrap();
    assert!(!pending.exists() && !dir.exists());
    assert!(other.exists());
}

#[test]
fn remove_returns_the_disabled_entries_of_its_files() {
    let res = dfine_m();
    let file = format!("models/{}", res.parts[0].file_name);
    let (root, mut c) = setup(vec![
        entry("ipcam", "models/ipcam.onnx", true),
        entry("dfine-m", &file, false),
        entry("unrelated", "models/unrelated.onnx", false),
    ]);
    c.default_model = Some("DFINE-M".into());
    install(&root.0, res);
    let removed = remove(None, &c, res.id).unwrap();
    assert_eq!(removed.config_entries, ["dfine-m"]);
    assert!(!root.0.join(&file).exists());

    let dropped = drop_config_entries(&mut c, &removed.config_entries);
    assert_eq!(dropped, ["dfine-m"]);
    assert_eq!(names(&c), ["ipcam", "unrelated"]);
    // The default named the dropped entry: cleared, the first enabled model serves.
    assert_eq!(c.default_model, None);
    assert_eq!(c.effective_default_index(), Some(0));
    crate::config::validate_config(&c).unwrap();
    assert!(
        removed
            .describe(&dropped)
            .ends_with("and its config entry 'dfine-m'"),
        "{}",
        removed.describe(&dropped)
    );
}

#[test]
fn an_enabled_entry_blocks_remove() {
    let res = dfine_m();
    let file = format!("models/{}", res.parts[0].file_name);
    let (root, c) = setup(vec![entry("dfine-m", &file, true)]);
    install(&root.0, res);
    let e = remove(None, &c, res.id).unwrap_err();
    assert_eq!(e.status(), 409, "{e}");
    assert!(e.message().contains("disable them first"), "{e}");
    assert!(root.0.join(&file).is_file(), "nothing removed");
}

#[test]
fn remove_without_config_entries_names_none() {
    let res = dfine_m();
    let (root, c) = setup(vec![entry("ipcam", "models/ipcam.onnx", true)]);
    install(&root.0, res);
    let removed = remove(None, &c, res.id).unwrap();
    assert!(removed.config_entries.is_empty());
    assert_eq!(removed.describe(&[]), removed.message);
    assert!(
        removed.message.starts_with("removed "),
        "{}",
        removed.message
    );
}

#[test]
fn leftover_ir_of_an_export_takes_its_entry() {
    let Some(res) = find(None, "model:yolo26n") else {
        return; // no exports on this platform
    };
    let (root, mut c) = setup(vec![
        entry("ipcam", "models/ipcam.onnx", true),
        entry("yolo26n", "models/yolo26n.xml", false),
    ]);
    // Only the IR of an earlier export is left.
    for f in ["yolo26n.xml", "yolo26n.bin"] {
        std::fs::write(root.0.join("models").join(f), b"x").unwrap();
    }
    let removed = remove(None, &c, res.id).unwrap();
    assert_eq!(removed.config_entries, ["yolo26n"]);
    assert!(!root.0.join("models/yolo26n.xml").exists());
    assert_eq!(
        drop_config_entries(&mut c, &removed.config_entries),
        ["yolo26n"]
    );
    assert_eq!(names(&c), ["ipcam"]);
}

#[test]
fn drop_config_entries_keeps_enabled_and_unnamed() {
    let (_root, mut c) = setup(vec![
        entry("a", "models/a.onnx", true),
        entry("b", "models/b.onnx", false),
        entry("c", "models/c.onnx", false),
    ]);
    c.default_model = Some("a".into());
    let dropped = drop_config_entries(&mut c, &["A".into(), "B".into()]);
    assert_eq!(dropped, ["b"]);
    assert_eq!(names(&c), ["a", "c"]);
    assert_eq!(c.default_model.as_deref(), Some("a"));
}

#[test]
fn remove_config_entry_rules() {
    let (root, mut c) = setup(vec![
        entry("a", "models/a.onnx", true),
        entry("Gone", "models/gone.onnx", false),
        entry("kept", "models/kept.onnx", false),
    ]);
    std::fs::write(root.0.join("models/kept.onnx"), b"x").unwrap();
    c.default_model = Some("gone".into());

    let e = remove_config_entry(&mut c, "nope").unwrap_err();
    assert_eq!(e.status(), 404, "{e}");
    let e = remove_config_entry(&mut c, "A").unwrap_err();
    assert_eq!(e.status(), 409, "{e}");
    assert!(e.message().contains("disable it first"), "{e}");
    assert_eq!(c.models.len(), 3);

    // Missing file: no word about files; the default naming it is cleared.
    let msg = remove_config_entry(&mut c, " gone ")
        .unwrap()
        .delete_files();
    assert_eq!(msg, "removed 'Gone' from the config");
    assert_eq!(c.default_model, None);
    // An existing file in the models folder is deleted and the answer says so.
    let msg = remove_config_entry(&mut c, "kept").unwrap().delete_files();
    assert!(
        msg.contains("and deleted ") && msg.contains("kept.onnx"),
        "{msg}"
    );
    assert!(!root.0.join("models/kept.onnx").exists());
    assert_eq!(names(&c), ["a"]);
}

/// N114: a class file stays while another model file of its stem does, in the config or not; it is
/// what gives that model its class names.
#[test]
fn a_removed_entry_leaves_the_class_file_another_model_needs() {
    for (gone, stays) in [("cam.xml", "cam.onnx"), ("cam.onnx", "cam.xml")] {
        for named in [false, true] {
            let mut m = entry("cam", &format!("models/{gone}"), false);
            m.classes = named.then(|| "models/cam.yaml".into());
            let (root, mut c) = setup(vec![m]);
            let dir = root.0.join("models");
            let files = ["cam.bin", "cam.yaml", "cam.provenance.json", gone, stays];
            for f in files {
                std::fs::write(dir.join(f), b"x").unwrap();
            }
            let msg = remove_config_entry(&mut c, "cam").unwrap().delete_files();
            assert!(!dir.join(gone).exists(), "{msg}");
            for f in ["cam.yaml", "cam.provenance.json", stays] {
                assert!(dir.join(f).is_file(), "{f} went: {msg}");
            }
            assert!(
                msg.contains("cam.yaml stays") && msg.contains(stays),
                "{msg}"
            );
        }
    }
    // The last model file of the stem takes them with it.
    let (root, mut c) = setup(vec![entry("cam", "models/cam.onnx", false)]);
    let dir = root.0.join("models");
    for f in [
        "cam.onnx",
        "cam.yaml",
        "cam.provenance.json",
        "cam2.onnx",
        "cam2.yaml",
    ] {
        std::fs::write(dir.join(f), b"x").unwrap();
    }
    remove_config_entry(&mut c, "cam").unwrap().delete_files();
    for (f, there) in [
        ("cam.onnx", false),
        ("cam.yaml", false),
        ("cam.provenance.json", false),
        ("cam2.onnx", true),
        ("cam2.yaml", true),
    ] {
        assert_eq!(dir.join(f).exists(), there, "{f}");
    }
}

/// N114: so does the class file of a catalog model whose files are deleted.
#[test]
fn a_removed_catalog_model_leaves_the_class_file_of_its_openvino_form() {
    let res = catalog::model("IPcam-general").unwrap();
    for xml in [true, false] {
        let (root, c) = setup(Vec::new());
        install(&root.0, res);
        let dir = root.0.join("models");
        if xml {
            std::fs::write(dir.join("IPcam-general.xml"), b"x").unwrap();
        }
        let msg = remove(None, &c, res.id).unwrap().message;
        assert!(!dir.join("IPcam-general.onnx").exists(), "{msg}");
        assert_eq!(dir.join("IPcam-general.yaml").exists(), xml, "{msg}");
        assert_eq!(msg.contains("IPcam-general.yaml stays"), xml, "{msg}");
    }
}

/// N113: *Delete files…* of trained files under a catalog name takes their provenance file along (not
/// from another model of the name): it would stop the next download, which works now.
#[test]
fn a_model_can_be_downloaded_after_its_files_were_deleted() {
    use crate::resources::catalog::{Layout, Part, Provides};
    use crate::resources::provision::{ProvisionOptions, Provisioner};
    let part = |file_name, data: &[u8]| Part {
        url: "http://127.0.0.1:9/none",
        sha256: Box::leak(manager::sha256_hex(data).into_boxed_str()),
        size: data.len() as u64,
        file_name,
        archive: None,
        layout: Layout::File,
    };
    let res: &'static Resource = Box::leak(Box::new(Resource {
        id: "model:own-test",
        kind: ResourceKind::Model,
        version: "1",
        platform: None,
        parts: Box::leak(Box::new([
            part("own-test.onnx", b"the catalog's"),
            part("own-test.yaml", b"names: [person]"),
        ])),
        dest: "models",
        provides: Provides::Model {
            name: "own-test",
            family: ModelFamilyKind::Yolo5,
        },
        title: "Model own-test",
        description: "",
        license: "MIT",
    }));
    for xml in [true, false] {
        let (root, mut c) = setup(Vec::new());
        c.auto_download = false;
        let dir = root.0.join("models");
        install(&root.0, res);
        let provenance = dir.join("own-test.provenance.json");
        std::fs::write(&provenance, b"{}").unwrap();
        if xml {
            std::fs::write(dir.join("own-test.xml"), b"x").unwrap();
        }
        let provisioner = std::sync::Arc::new(Provisioner::with_options(ProvisionOptions {
            extra_models: vec![res],
            ..Default::default()
        }));
        let provision = std::sync::Arc::new(provisioner.prepare(&c, None));
        let ctx = ResourcesCtx {
            provisioner,
            provision,
            openvino_loaded: false,
            ort_loaded: None,
        };
        remove(Some(&ctx), &c, res.id).unwrap();
        assert_eq!(provenance.exists(), xml);
        if !xml {
            // Complete already, so that nothing is requested.
            std::fs::write(dir.join("own-test.onnx.partial"), b"the catalog's").unwrap();
            std::fs::write(dir.join("own-test.yaml.partial"), b"names: [person]").unwrap();
            let opts = manager::ManagerOptions::new(&root.0);
            manager::install_all(opts, vec![Job::into_dir(res, dir)]).unwrap();
        }
    }
}
