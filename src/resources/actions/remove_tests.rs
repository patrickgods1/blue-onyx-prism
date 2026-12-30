//! Tests of Remove ([`super`]): the config entries that block it or go with it, a pending update, who
//! else uses the files, and files that are the user's own.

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

/// A download with a class file and, where this platform exports, an export.
fn with_class_file() -> Vec<&'static Resource> {
    let download = catalog::model("IPcam-general").unwrap();
    std::iter::once(download)
        .chain(find(None, "model:yolo26n"))
        .collect()
}

/// The names of the model files of `res`: the model, then its class file.
fn file_names(res: &Resource) -> Vec<String> {
    match catalog::export_files(res) {
        Some((onnx, yaml)) => vec![onnx, yaml],
        None => res.parts.iter().map(|p| p.file_name.into()).collect(),
    }
}

/// What a download or export of `res`, of an older version, leaves: its files, `x` each, and their
/// manifest.
fn install(root: &Path, res: &Resource) {
    let dir = root.join("models");
    for f in file_names(res) {
        std::fs::write(dir.join(f), b"x").unwrap();
    }
    write_manifest(&dir, res, true);
}

/// The manifest of [`install`]; an older one has no sizes (a download before 0.3.0, an export before
/// 0.3.1).
fn write_manifest(dir: &Path, res: &Resource, sizes: bool) {
    let names = || file_names(res).into_iter();
    let m = manager::Manifest {
        id: res.id.into(),
        version: "old".into(),
        sha256: names().map(|_| manager::sha256_hex(b"x")).collect(),
        files: names().collect(),
    };
    let mut m = serde_json::to_value(&m).unwrap();
    if sizes {
        let sizes: serde_json::Map<_, _> = names().map(|n| (n, 1.into())).collect();
        m["sizes"] = sizes.into();
    }
    std::fs::write(manager::manifest_path(res, dir), m.to_string()).unwrap();
}

/// The lock file `path`, opened as another program would.
fn lock_file(path: &Path) -> std::fs::File {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut o = std::fs::OpenOptions::new();
    let o = o.read(true).write(true).create(true).truncate(false);
    o.open(path).unwrap()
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

/// N119: no export writes an OpenVINO IR, so one of its name is the user's own, with its config entry.
#[test]
fn an_openvino_model_under_the_name_of_an_export_stays() {
    let Some(res) = find(None, "model:yolo26n") else {
        return; // no exports on this platform
    };
    let (root, c) = setup(vec![
        entry("ipcam", "models/ipcam.onnx", true),
        entry("yolo26n", "models/yolo26n.xml", false),
    ]);
    let ir = ["yolo26n.xml", "yolo26n.bin"].map(|f| root.0.join("models").join(f));
    for f in &ir {
        std::fs::write(f, b"x").unwrap();
    }
    let e = remove(None, &c, res.id).unwrap_err();
    assert!(e.message().contains("not installed"), "{e}");
    install(&root.0, res);
    let removed = remove(None, &c, res.id).unwrap();
    assert!(!root.0.join("models/yolo26n.onnx").exists());
    assert!(ir.iter().all(|f| f.is_file()));
    // It uses the class file.
    assert!(root.0.join("models/yolo26n.yaml").is_file());
    assert_eq!(removed.config_entries, [""; 0]);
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

/// N1: an export or a training, of any process, may read the weights and the files of an export.
#[test]
fn an_export_is_not_removed_while_a_tool_lock_is_held() {
    let Some(res) = find(None, "model:yolo26n") else {
        return; // no exports on this platform
    };
    let (root, c) = setup(Vec::new());
    let files =
        ["models/yolo26n.onnx", "tools/export-weights/yolo26n/w.pt"].map(|f| root.0.join(f));
    std::fs::create_dir_all(files[1].parent().unwrap()).unwrap();
    std::fs::write(&files[1], b"x").unwrap();
    install(&root.0, res);
    for name in [".train.lock", ".model-export.lock"] {
        let held = lock_file(&root.0.join("tools").join(name));
        held.lock().unwrap();
        let e = remove(None, &c, res.id).unwrap_err();
        assert_eq!(e.status(), 409, "{e}");
        assert!(e.message().contains("Train area"), "{e}");
        assert!(files.iter().all(|f| f.is_file()), "nothing removed");
        held.unlock().unwrap();
        // Shared, as another look holds it for a moment: no holder for a row, but the removal waits for
        // it in vain here and refuses, naming the file.
        held.lock_shared().unwrap();
        assert_eq!(export::tools_in_use(&export::Paths::for_config(&c)), None);
        let e = remove(None, &c, res.id).unwrap_err();
        assert_eq!(e.status(), 409, "{e}");
        assert!(e.message().contains(name), "{e}");
        assert!(files.iter().all(|f| f.is_file()), "nothing removed");
        held.unlock().unwrap();
    }
    remove(None, &c, res.id).unwrap();
    assert!(!files.iter().any(|f| f.exists()));
}

/// N1: a tool lock taken after the look at the locks is a refusal too, for both removals.
#[test]
fn a_tool_lock_that_is_held_is_a_conflict() {
    let res = dfine_m();
    let e = tools_error(res, export::ToolsBusy("busy".into()).into());
    assert_eq!(e.status(), 409, "{e}");
    assert!(e.message().contains(res.title) && e.message().contains("busy"));
    assert_eq!(tools_error(res, anyhow::anyhow!("disk")).status(), 500);
}

/// Every runtime of this platform.
fn runtimes() -> impl Iterator<Item = &'static Resource> {
    let p = Platform::current();
    catalog::for_platform(p.os, p.arch).filter(|r| r.kind.is_runtime())
}

/// An install of `res` in `dir`: a library and its manifest.
fn install_runtime(dir: &Path, res: &Resource) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("lib.bin"), b"x").unwrap();
    let m = manager::Manifest {
        id: res.id.into(),
        version: res.version.into(),
        sha256: Vec::new(),
        files: vec!["lib.bin".into()],
    };
    let text = serde_json::to_vec(&m).unwrap();
    std::fs::write(dir.join(manager::MANIFEST_FILE), text).unwrap();
}

/// N115: another program has the runtime loaded (its shared lock): nothing of it goes.
#[test]
fn a_runtime_another_program_has_loaded_is_not_removed() {
    for res in runtimes() {
        let (_root, c) = setup(Vec::new());
        let dir = target_dir(&c, res);
        let pending = manager::pending_dir(&dir).unwrap();
        install_runtime(&dir, res);
        install_runtime(&pending, res);
        let lock = manager::lock_path(&dir).unwrap();
        let other = lock_file(&lock);
        other.lock_shared().unwrap();
        let e = remove(None, &c, res.id).unwrap_err();
        assert_eq!(e.status(), 409, "{e}");
        assert!(e.message().contains("another program"), "{e}");
        for d in [&dir, &pending] {
            assert!(d.join("lib.bin").is_file(), "{} went", res.id);
            assert!(d.join(manager::MANIFEST_FILE).is_file(), "{} went", res.id);
        }
        other.unlock().unwrap();
        remove(None, &c, res.id).unwrap();
        assert!(!dir.exists() && !pending.exists());
        assert!(lock.is_file(), "a lock file is never deleted");
    }
}

/// N115: a runtime is marked in use before it is loaded, so one that then failed to start, which no
/// flag of the server names, is not removed under this process either.
#[test]
fn a_runtime_this_process_holds_is_not_removed() {
    for res in runtimes() {
        let (_root, c) = setup(Vec::new());
        let dir = target_dir(&c, res);
        install_runtime(&dir, res);
        manager::before_load(&dir);
        let e = remove(None, &c, res.id).unwrap_err();
        assert_eq!(e.status(), 409, "{e}");
        let by_hand = format!("delete the folder {} by hand", dir.display());
        assert!(e.message().contains(&by_hand), "{e}");
        assert!(dir.join("lib.bin").is_file());
    }
}

/// N115: a lock file that does not open (here a folder; another account's file) cannot say that nobody
/// uses the runtime: nothing goes, and the answer names the file.
#[test]
fn a_runtime_whose_lock_file_does_not_open_is_not_removed() {
    let res = runtimes().next().unwrap();
    let (_root, c) = setup(Vec::new());
    let dir = target_dir(&c, res);
    install_runtime(&dir, res);
    let lock = manager::lock_path(&dir).unwrap();
    std::fs::create_dir(&lock).unwrap();
    let e = remove(None, &c, res.id).unwrap_err();
    assert_eq!(e.status(), 500, "{e}");
    assert!(e.message().contains(&lock.display().to_string()), "{e}");
    assert!(e.message().contains("delete that file"), "{e}");
    assert!(dir.join("lib.bin").is_file());
}

/// N115: nor when the lock file cannot be made, as on a drive that cannot lock: no file to delete
/// helps there, so the answer says how to remove the runtime by hand.
#[cfg(unix)]
#[test]
fn a_runtime_without_a_working_lock_is_removed_by_hand() {
    let res = runtimes().next().unwrap();
    let (root, c) = setup(Vec::new());
    let dir = target_dir(&c, res);
    install_runtime(&dir, res);
    let lock = manager::lock_path(&dir).unwrap();
    std::os::unix::fs::symlink(root.0.join("missing/lock"), &lock).unwrap();
    let e = remove(None, &c, res.id).unwrap_err();
    assert_eq!(e.status(), 500, "{e}");
    assert!(e.message().contains(&remove_by_hand(&dir)), "{e}");
    assert!(!e.message().contains("delete that file"), "{e}");
    assert!(dir.join("lib.bin").is_file());
}

/// Benchmark images are never loaded: no lock file is made for them.
#[test]
fn removing_benchmark_images_leaves_nothing() {
    let p = Platform::current();
    let mut all = catalog::for_platform(p.os, p.arch);
    let res = all.find(|r| r.kind == ResourceKind::BenchImages).unwrap();
    let (_root, c) = setup(Vec::new());
    let dir = target_dir(&c, res);
    std::fs::create_dir_all(&dir).unwrap();
    for part in res.parts {
        std::fs::write(dir.join(part.file_name), b"x").unwrap();
    }
    let m = manager::Manifest {
        id: res.id.into(),
        version: res.version.into(),
        sha256: Vec::new(),
        files: res.parts.iter().map(|p| p.file_name.into()).collect(),
    };
    let text = serde_json::to_vec(&m).unwrap();
    std::fs::write(dir.join(manager::MANIFEST_FILE), text).unwrap();
    remove(None, &c, res.id).unwrap();
    assert_eq!(dir.parent().unwrap().read_dir().unwrap().count(), 0);
}

/// N119: the user's own model under the name of a download or an export keeps the class file beside it,
/// also ours, and its config entry. Its size tells the row; for one of the size we put there the hash
/// tells Remove.
#[test]
fn the_users_own_model_is_not_deleted() {
    let cases = [
        ("trained here", true, false),
        ("trained here", false, false),
        ("y", true, true),
    ];
    let all = with_class_file()
        .into_iter()
        .flat_map(|r| cases.map(|c| (r, c)));
    for (res, (own, with_manifest, offered)) in all {
        let files = file_names(res);
        let (model, yaml) = (&files[0], &files[1]);
        let file = format!("models/{model}");
        let (root, c) = setup(vec![entry("mine", &file, false)]);
        let dir = root.0.join("models");
        install(&root.0, res);
        let manifest = manager::manifest_path(res, &dir);
        if !with_manifest {
            std::fs::remove_file(&manifest).unwrap();
        }
        std::fs::write(root.0.join(&file), own).unwrap();
        let rows = super::super::status::rows(None, &c);
        let row = rows.into_iter().find(|r| r.id == res.id).unwrap();
        assert_eq!(row.removable, offered, "{row:?}");
        if !offered {
            let why = row.remove_blocked.unwrap();
            assert!(why.contains("is your own file"), "{why}");
            assert!(!why.contains("stays"), "nobody pressed anything: {why}");
        }
        let e = remove(None, &c, res.id).unwrap_err();
        assert_eq!(e.status(), 409, "{e}");
        assert!(e.message().contains(&format!("{model} is your own")), "{e}");
        assert_eq!(std::fs::read_to_string(root.0.join(&file)).unwrap(), own);
        assert!(dir.join(yaml).is_file());
        assert_eq!(manifest.is_file(), with_manifest);
    }
}

/// N119: a class file the user edited stays, and the answer says so; the model and its manifest go.
/// An older manifest, without sizes, vouches for its files by their hashes.
#[test]
fn an_edited_class_file_stays_when_the_model_is_deleted() {
    // The class file is edited; the manifest has sizes; the class file is there.
    let cases = [
        (true, true, true),
        (true, false, true),
        (false, false, true),
        (false, false, false),
    ];
    let all = with_class_file()
        .into_iter()
        .flat_map(|r| cases.map(|c| (r, c)));
    for (res, (edited, sizes, there)) in all {
        if !there && res.kind == ResourceKind::Model {
            continue; // a download without its class file is not installed
        }
        let files = file_names(res);
        let (model, class_file) = (&files[0], &files[1]);
        let file = format!("models/{model}");
        let (root, c) = setup(vec![entry("cam", &file, false)]);
        let dir = root.0.join("models");
        install(&root.0, res);
        write_manifest(&dir, res, sizes);
        let yaml = dir.join(class_file);
        if edited {
            std::fs::write(&yaml, b"y").unwrap();
        }
        if !there {
            std::fs::remove_file(&yaml).unwrap();
        }
        let removed = remove(None, &c, res.id).unwrap();
        assert!(!root.0.join(&file).exists());
        assert!(!manager::manifest_path(res, &dir).exists());
        assert_eq!(yaml.exists(), edited);
        let msg = removed.describe(&removed.config_entries);
        assert!(msg.ends_with("and its config entry 'cam'"), "{msg}");
        let how = manager::how(res);
        let stays = format!("{class_file} is your own file, or a damaged {how}, and stays");
        assert_eq!(msg.contains(&stays), edited, "{msg}");
        // The class file that stays is no leftover of an export.
        let e = remove(None, &c, res.id).unwrap_err();
        assert!(e.message().contains("not installed"), "{e}");
    }
}

/// N119: a class file that an entry which stays names in `classes` is kept, ours or edited, of a download
/// or an export, and the answer names the model that uses it. The provenance file stays only beside one of
/// theirs.
#[test]
fn a_class_file_another_entry_names_stays() {
    for res in with_class_file() {
        let files = file_names(res);
        let (model, class_file) = (&files[0], &files[1]);
        let file = format!("models/{model}");
        let classes = |name: &str, path: &str| ModelConfig {
            classes: Some(format!("models/{class_file}").into()),
            ..entry(name, path, false)
        };
        for edited in [false, true] {
            let (root, c) = setup(vec![
                classes("cam", &file),
                classes("mine", "models/mine.onnx"),
            ]);
            let dir = root.0.join("models");
            install(&root.0, res);
            let yaml = dir.join(class_file);
            let provenance = yaml.with_extension("provenance.json");
            std::fs::write(&provenance, b"{}").unwrap();
            if edited {
                std::fs::write(&yaml, b"y").unwrap();
            }
            let removed = remove(None, &c, res.id).unwrap();
            assert_eq!(removed.config_entries, ["cam"]);
            assert!(!dir.join(model).exists());
            assert!(yaml.is_file());
            assert_eq!(provenance.exists(), edited);
            let msg = removed.message;
            assert!(msg.contains(&format!("{class_file} stays")), "{msg}");
            assert!(msg.contains("mine.onnx uses it"), "{msg}");
            assert!(!msg.contains("your own"), "{msg}");
        }
        // The entry that goes along does not keep it.
        let (root, c) = setup(vec![classes("cam", &file)]);
        install(&root.0, res);
        remove(None, &c, res.id).unwrap();
        assert!(!root.0.join("models").join(class_file).exists());
    }
}

/// N119: Remove of a config entry does not send the user to *Resources* for a model of their own under
/// the name of a download or an export: that refuses it too.
#[test]
fn a_removed_entry_says_whose_the_model_under_a_catalog_name_is() {
    for res in with_class_file() {
        let file = format!("models/{}", file_names(res)[0]);
        for own in [false, true] {
            let (root, mut c) = setup(vec![entry("cam", &file, false)]);
            install(&root.0, res);
            let model = root.0.join(&file);
            if own {
                std::fs::write(&model, b"trained here").unwrap();
            }
            let msg = remove_config_entry(&mut c, "cam").unwrap().delete_files();
            assert!(model.is_file());
            let how = manager::how(res);
            let says = format!("is your own file, or a damaged {how}, and stays");
            assert_eq!(msg.contains(&says), own, "{msg}");
            assert_eq!(msg.contains("remove it under Resources"), !own, "{msg}");
        }
    }
}

/// N119: an empty file is what a full disk or a crash left, nobody's model or class names.
#[test]
fn an_empty_file_is_deleted() {
    let res = catalog::model("IPcam-general").unwrap();
    for empty in res.parts {
        let (root, c) = setup(Vec::new());
        let dir = root.0.join("models");
        install(&root.0, res);
        std::fs::write(dir.join(empty.file_name), b"").unwrap();
        remove(None, &c, res.id).unwrap();
        assert_eq!(dir.read_dir().unwrap().count(), 0, "{}", empty.file_name);
    }
}

/// N119: without a manifest, a file with the pinned hash is ours, and no other.
#[test]
fn a_download_without_a_manifest_is_known_by_the_pinned_hash() {
    let (root, _c) = setup(Vec::new());
    let dir = root.0.join("models");
    let part = catalog::Part {
        sha256: Box::leak(manager::sha256_hex(b"x").into_boxed_str()),
        size: 1,
        ..dfine_m().parts[0]
    };
    let res = Resource {
        parts: Box::leak(Box::new([part])),
        ..*dfine_m()
    };
    for (data, ours) in [(&b"x"[..], true), (&b"y"[..], false)] {
        std::fs::write(dir.join(part.file_name), data).unwrap();
        let stop = std::sync::atomic::AtomicBool::new(false);
        let answer = manager::is_ours(&res, &dir, part.file_name, &stop);
        assert_eq!(answer.unwrap(), ours);
    }
}

/// N113: a class file left by a trained model stays also where the catalog's model has none, and the
/// answer names it. The provenance file then stays too: it stops the next download, which would
/// otherwise serve the catalog's model with the names of the trained one.
#[test]
fn a_leftover_class_file_keeps_its_provenance_file() {
    let res = dfine_m();
    for with_yaml in [true, false] {
        let (root, c) = setup(Vec::new());
        let dir = root.0.join("models");
        install(&root.0, res);
        let [yaml, provenance] =
            ["yaml", "provenance.json"].map(|e| dir.join(format!("dfine-m.{e}")));
        std::fs::write(&provenance, b"{}").unwrap();
        if with_yaml {
            std::fs::write(&yaml, b"names: [heron]").unwrap();
        }
        let msg = remove(None, &c, res.id).unwrap().describe(&[]);
        assert!(!dir.join(res.parts[0].file_name).exists());
        assert_eq!(yaml.exists(), with_yaml);
        assert_eq!(provenance.exists(), with_yaml);
        let named = msg.contains("dfine-m.yaml is your own file, or a damaged download, and stays");
        assert_eq!(named, with_yaml, "{msg}");
    }
}

/// N113: *Delete files…* of a downloaded model takes the provenance file of a trained one that was there
/// before along (not from another model of the name): it would stop the next download, which works now.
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
