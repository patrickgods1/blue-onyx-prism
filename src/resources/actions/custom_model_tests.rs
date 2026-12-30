//! Tests of adding a model by path and removing its entry ([`super`]): the paths, files and class
//! names taken, and what is deleted.

use super::*;
use crate::config::ModelConfig;

/// A folder outside the data root; both are in one scratch folder removed on drop.
struct Dirs {
    base: crate::test_dirs::TempDir,
    outside: PathBuf,
}

fn setup() -> (Dirs, Config) {
    let base = crate::test_dirs::TempDir::new("custom");
    let root = base.join("root");
    let outside = base.join("outside");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    let config = Config {
        download_dir: Some(root.clone()),
        ..Default::default()
    };
    (Dirs { base, outside }, config)
}

fn touch(p: &Path) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, b"x").unwrap();
}

fn req(path: &Path) -> CustomModel {
    CustomModel {
        path: path.to_string_lossy().to_string(),
        ..Default::default()
    }
}

const YAML: &str = "names:\n- a\n- b\n";

fn entry(name: &str, path: &Path, enabled: bool) -> ModelConfig {
    ModelConfig {
        name: Some(name.into()),
        path: path.to_path_buf(),
        enabled,
        ..Default::default()
    }
}

/// The Models card's Remove deletes a trained model's files in the models folder (after the
/// save), keeps files outside it, catalog models and files another entry uses.
#[test]
fn remove_entry_deletes_owned_files() {
    let (d, mut c) = setup();
    let models = c.data_path(&c.models_dir);
    let mine = models.join("mine.onnx");
    let sidecars = [
        models.join("mine.yaml"),
        models.join("mine.provenance.json"),
    ];
    let shared = models.join("classes.yaml");
    let other = models.join("other.onnx");
    let outside = d.outside.join("ext.onnx");
    for f in [&mine, &shared, &other, &outside]
        .into_iter()
        .chain(sidecars.iter())
    {
        touch(f);
    }
    c.models = vec![
        entry("keep", &other, true),
        ModelConfig {
            classes: Some(shared.clone()),
            ..entry("mine", &mine, false)
        },
        ModelConfig {
            classes: Some(shared.clone()),
            ..entry("other2", &models.join("x.onnx"), false)
        },
        entry("ext", &outside, false),
    ];

    let r = remove_config_entry(&mut c, "mine").unwrap();
    assert!(mine.exists(), "nothing is deleted before the save");
    let mut want = vec![mine.clone()];
    want.extend(sidecars.iter().cloned());
    assert_eq!(r.files, want, "the shared classes file stays");
    let msg = r.delete_files();
    assert!(
        msg.starts_with("removed 'mine' from the config and deleted "),
        "{msg}"
    );
    assert!(!mine.exists() && sidecars.iter().all(|f| !f.exists()));
    assert!(shared.exists() && other.exists());

    let r = remove_config_entry(&mut c, "ext").unwrap();
    assert!(r.files.is_empty());
    assert!(r.delete_files().contains("outside the models folder"));
    assert!(outside.exists());

    let cat = models.join(catalog::MODELS[0].parts[0].file_name);
    touch(&cat);
    c.models.push(entry("cat", &cat, false));
    let r = remove_config_entry(&mut c, "cat").unwrap();
    // Not the catalog's size: the user's own, which *Resources* does not remove either.
    assert!(r.files.is_empty() && r.kept.unwrap().contains("is your own file"));
    assert!(cat.exists());
}

/// S1 (HIGH): Remove deletes only model files, their sidecars and a `.yaml` / `.yml`
/// classes file, never a secret: an entry naming `auth/users.json` (models folder = the data
/// root) or a model inside `auth`, `tools`, `openvino` or `onnxruntime` deletes nothing, and a
/// `.txt` classes file stays.
#[test]
fn remove_entry_deletes_only_model_files_and_never_secrets() {
    let (_d, mut c) = setup();
    let root = c.data_root();
    c.models_dir = root.clone();
    let users = root.join("auth").join("users.json");
    let in_auth = root.join("auth").join("x.onnx");
    let in_tools = root.join("tools").join("hf").join("y.onnx");
    let in_ov = root.join("openvino").join("z.xml");
    let ov_bin = root.join("openvino").join("z.bin");
    let notes = root.join("notes.txt");
    let mine = root.join("mine.xml");
    let mine_bin = root.join("mine.bin");
    let mine_classes = root.join("mine-classes.yml");
    let token = root.join("auth").join("token.yaml");
    for f in [
        &users,
        &in_auth,
        &in_tools,
        &in_ov,
        &ov_bin,
        &notes,
        &mine,
        &mine_bin,
        &mine_classes,
        &token,
    ] {
        touch(f);
    }
    c.models = vec![
        entry("a", Path::new("other.onnx"), true),
        entry("users", &users, false),
        ModelConfig {
            classes: Some(notes.clone()),
            ..entry("in-auth", &in_auth, false)
        },
        entry("in-tools", &in_tools, false),
        entry("in-ov", &in_ov, false),
        ModelConfig {
            classes: Some(token.clone()),
            ..entry("mine", &mine, false)
        },
    ];

    let r = remove_config_entry(&mut c, "users").unwrap();
    assert!(r.files.is_empty(), "{:?}", r.files);
    let msg = r.delete_files();
    assert!(msg.contains("which Remove never touches"), "{msg}");
    for name in ["in-auth", "in-tools", "in-ov"] {
        let r = remove_config_entry(&mut c, name).unwrap();
        assert!(r.files.is_empty(), "{name}: {:?}", r.files);
        assert!(r.delete_files().contains("never touches"), "{name}");
    }
    assert!(
        [&users, &in_auth, &in_tools, &in_ov, &ov_bin, &notes]
            .iter()
            .all(|f| f.exists())
    );

    // A model of its own: the .xml and its .bin go; a classes file inside `auth` stays.
    let r = remove_config_entry(&mut c, "mine").unwrap();
    assert_eq!(r.files, vec![mine.clone(), mine_bin.clone()]);
    r.delete_files();
    assert!(!mine.exists() && !mine_bin.exists() && token.exists());

    // A `.txt` classes file stays; a `.yml` one goes; a non-model `path` stays.
    let other = root.join("m.onnx");
    touch(&other);
    c.models.push(ModelConfig {
        classes: Some(notes.clone()),
        ..entry("txt", &other, false)
    });
    let r = remove_config_entry(&mut c, "txt").unwrap();
    assert_eq!(r.files, vec![other.clone()]);
    r.delete_files();
    assert!(notes.exists() && !other.exists());
    touch(&other);
    c.models.push(ModelConfig {
        classes: Some(mine_classes.clone()),
        ..entry("yml", &other, false)
    });
    let r = remove_config_entry(&mut c, "yml").unwrap();
    assert_eq!(r.files, vec![other.clone(), mine_classes.clone()]);
    r.delete_files();
    assert!(!mine_classes.exists());
    c.models.push(entry("notes", &notes, false));
    let r = remove_config_entry(&mut c, "notes").unwrap();
    assert!(r.files.is_empty());
    assert!(r.delete_files().contains("not a model file"));
    assert!(notes.exists());
}

/// QA-081: a `..` in an entry's path or classes never reaches outside the models folder:
/// `models/../outside/x.onnx` is lexically "under" `models` (`..` is just a component).
#[test]
fn remove_entry_with_dot_dot_deletes_nothing_outside_models() {
    let (_d, mut c) = setup();
    let root = c.data_root();
    let models = c.data_path(&c.models_dir);
    let escaped = root.join("outside").join("x.onnx");
    let escaped_classes = root.join("x.json");
    let mine = models.join("mine.onnx");
    for f in [&escaped, &escaped_classes, &mine] {
        touch(f);
    }
    let dotted = Path::new("models")
        .join("..")
        .join("outside")
        .join("x.onnx");
    assert!(
        c.data_path(&dotted).starts_with(&models),
        "the lexical trap"
    );
    c.models = vec![
        entry("esc", &dotted, false),
        ModelConfig {
            classes: Some(Path::new("models").join("..").join("x.json")),
            ..entry("mine", &mine, false)
        },
    ];

    let r = remove_config_entry(&mut c, "esc").unwrap();
    assert!(r.files.is_empty(), "{:?}", r.files);
    assert!(r.delete_files().contains("outside the models folder"));
    assert!(escaped.exists());

    let r = remove_config_entry(&mut c, "mine").unwrap();
    assert_eq!(r.files, vec![mine.clone()], "the classes file stays");
    r.delete_files();
    assert!(escaped_classes.exists() && !mine.exists());

    assert!(!under_root(&models.join(".."), &models));
    assert!(!under_root(&models, &models.join("sub").join("..")));
    // A path that does not exist falls back to the lexical test.
    assert!(under_root(&models.join("gone.onnx"), &models));
    assert!(!under_root(&root.join("gone.onnx"), &models));
}

#[test]
fn file_path_and_family() {
    let (d, mut c) = setup();
    let f = d.outside.join("mine.onnx");
    touch(&f);
    let r = CustomModel {
        family: ModelFamilyKind::RfDetr,
        ..req(&f)
    };
    let msg = add_custom_model(&mut c, &r).unwrap();
    assert!(
        msg.contains("added 'mine'") && msg.contains("family rfdetr"),
        "{msg}"
    );
    assert_eq!(c.models[0].path, f);
    assert_eq!(c.models[0].family, ModelFamilyKind::RfDetr);
    assert_eq!(c.models[0].classes, None);
}

#[test]
fn dir_with_one_model_and_onnx_preferred() {
    let (d, mut c) = setup();
    touch(&d.outside.join("x.onnx"));
    touch(&d.outside.join("x.xml"));
    touch(&d.outside.join("x.bin"));
    add_custom_model(&mut c, &req(&d.outside)).unwrap();
    assert_eq!(c.models[0].path, d.outside.join("x.onnx"));
}

#[test]
fn dir_with_two_stems_conflicts() {
    let (d, mut c) = setup();
    // Outside the data root the names are not listed (RS-16), only the count.
    touch(&d.outside.join("a.onnx"));
    touch(&d.outside.join("b.onnx"));
    let e = add_custom_model(&mut c, &req(&d.outside)).unwrap_err();
    assert!(matches!(e, ActionError::Conflict(_)), "{e}");
    assert!(!e.message().contains("a.onnx"), "{e}");
    assert!(e.message().contains("2 model files"), "{e}");
    // Under the data root they are.
    let inside = c.data_root().join("custom");
    touch(&inside.join("a.onnx"));
    touch(&inside.join("b.onnx"));
    let e = add_custom_model(&mut c, &req(&inside)).unwrap_err();
    assert!(matches!(e, ActionError::Conflict(_)), "{e}");
    assert!(
        e.message().contains("a.onnx") && e.message().contains("file"),
        "{e}"
    );
    let e = add_custom_model(&mut c, &req(Path::new("custom"))).unwrap_err();
    assert!(e.message().contains("b.onnx"), "{e}");
    // QA-081: `<root>/../outside` starts with the data root lexically; its names stay hidden.
    let dotted = c.data_root().join("..").join("outside");
    let e = add_custom_model(&mut c, &req(&dotted)).unwrap_err();
    assert!(e.message().contains("2 model files"), "{e}");
    assert!(!e.message().contains("a.onnx"), "{e}");
}

#[test]
fn classes_file_size_is_capped() {
    let (d, mut c) = setup();
    let f = d.outside.join("m.onnx");
    touch(&f);
    let big = d.outside.join("big.yaml");
    let mut text = String::from("names:\n");
    while (text.len() as u64) <= MAX_CLASSES_FILE_BYTES {
        text.push_str("- aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n");
    }
    std::fs::write(&big, &text).unwrap();
    let r = CustomModel {
        classes: Some(big.to_string_lossy().to_string()),
        ..req(&f)
    };
    let e = add_custom_model(&mut c, &r).unwrap_err();
    assert_eq!(e.status(), 400);
    assert!(e.message().contains("limit"), "{e}");
    // An oversized sidecar is ignored instead of adopted.
    std::fs::write(d.outside.join("data.yaml"), &text).unwrap();
    add_custom_model(&mut c, &req(&f)).unwrap();
    assert_eq!(c.models[0].classes, None);
}

#[test]
fn onnx_subdir_is_scanned() {
    let (d, mut c) = setup();
    touch(&d.outside.join("onnx/model.onnx"));
    add_custom_model(&mut c, &req(&d.outside)).unwrap();
    assert_eq!(c.models[0].path, d.outside.join("onnx/model.onnx"));
    assert_eq!(c.models[0].effective_name(), "model");
}

#[test]
fn missing_and_empty_dir_not_found() {
    let (d, mut c) = setup();
    let e = add_custom_model(&mut c, &req(&d.outside.join("nope.onnx"))).unwrap_err();
    assert!(matches!(e, ActionError::NotFound(_)));
    let e = add_custom_model(&mut c, &req(&d.outside)).unwrap_err();
    assert!(matches!(e, ActionError::NotFound(_)));
    assert!(e.message().contains("no .onnx or .xml model"));
    let e = add_custom_model(&mut c, &req(Path::new("  "))).unwrap_err();
    assert_eq!(e.status(), 400);
}

#[test]
fn xml_needs_bin() {
    let (d, mut c) = setup();
    let f = d.outside.join("ir.xml");
    touch(&f);
    let e = add_custom_model(&mut c, &req(&f)).unwrap_err();
    assert!(matches!(e, ActionError::NotFound(_)), "{e}");
    touch(&d.outside.join("ir.bin"));
    add_custom_model(&mut c, &req(&f)).unwrap();
}

#[test]
fn wrong_extension_rejected() {
    let (d, mut c) = setup();
    let f = d.outside.join("notes.txt");
    touch(&f);
    assert_eq!(
        add_custom_model(&mut c, &req(&f)).unwrap_err().status(),
        400
    );
}

/// A path pasted with quotes (Windows "Copy as path") adds the same entry as the bare path;
/// unmatched quotes are part of the name and find no file.
#[test]
fn quoted_path() {
    let (d, mut c) = setup();
    let f = d.outside.join("q.onnx");
    touch(&f);
    let before = c.models.len();
    let added = |c: &Config| {
        assert_eq!(c.models.len(), before + 1);
        let m = c.models.last().unwrap();
        (m.effective_name(), m.path.clone())
    };
    let mut plain = c.clone();
    add_custom_model(&mut plain, &req(&f)).unwrap();
    let want = added(&plain);
    assert_eq!(want, ("q".to_string(), f.clone()));
    for q in ['"', '\''] {
        let mut c2 = c.clone();
        let r = CustomModel {
            path: format!("  {q}{}{q} ", f.display()),
            ..Default::default()
        };
        add_custom_model(&mut c2, &r).unwrap();
        assert_eq!(added(&c2), want, "quoted with {q}");
    }
    let r = CustomModel {
        path: format!("\"{}'", f.display()),
        ..Default::default()
    };
    let e = add_custom_model(&mut c, &r).unwrap_err();
    assert!(matches!(e, ActionError::NotFound(_)), "{e}");
    assert_eq!(c.models.len(), before);
}

#[test]
fn duplicates_conflict() {
    let (d, mut c) = setup();
    let f = d.outside.join("one.onnx");
    let g = d.outside.join("sub/two.onnx");
    touch(&f);
    touch(&g);
    add_custom_model(&mut c, &req(&f)).unwrap();
    // Same name, other file.
    let r = CustomModel {
        name: Some("ONE".into()),
        ..req(&g)
    };
    let e = add_custom_model(&mut c, &r).unwrap_err();
    assert!(matches!(e, ActionError::Conflict(_)));
    assert!(
        e.message().contains("a model named 'ONE' is already"),
        "{e}"
    );
    // Same file, other name.
    let r = CustomModel {
        name: Some("other".into()),
        ..req(&f)
    };
    let e = add_custom_model(&mut c, &r).unwrap_err();
    assert!(matches!(e, ActionError::Conflict(_)));
    assert!(
        e.message().contains("already in the config as 'one'"),
        "{e}"
    );
    assert_eq!(c.models.len(), 1);
}

#[test]
fn classes_validation_and_discovery() {
    let (d, mut c) = setup();
    let f = d.outside.join("m.onnx");
    touch(&f);
    let bad = d.outside.join("bad.yaml");
    std::fs::write(&bad, "foo: 1\n").unwrap();
    let r = CustomModel {
        classes: Some(bad.to_string_lossy().to_string()),
        ..req(&f)
    };
    let e = add_custom_model(&mut c, &r).unwrap_err();
    assert_eq!(e.status(), 400);
    assert!(
        e.message().contains("NAMES") || e.message().contains("names"),
        "{e}"
    );
    assert!(c.models.is_empty());

    std::fs::write(d.outside.join("data.yaml"), YAML).unwrap();
    add_custom_model(&mut c, &req(&f)).unwrap();
    assert_eq!(c.models[0].classes, Some(d.outside.join("data.yaml")));
}

#[test]
fn sidecar_wins_over_data_yaml() {
    let (d, mut c) = setup();
    let f = d.outside.join("m.onnx");
    touch(&f);
    std::fs::write(d.outside.join("m.yaml"), YAML).unwrap();
    std::fs::write(d.outside.join("data.yaml"), YAML).unwrap();
    add_custom_model(&mut c, &req(&f)).unwrap();
    assert_eq!(c.models[0].classes, None);
}

#[test]
fn paths_relative_to_data_root() {
    let (d, mut c) = setup();
    touch(&d.base.join("root/models/in.onnx"));
    touch(&d.outside.join("out.onnx"));
    std::fs::write(d.base.join("root/models/in.yaml"), YAML).unwrap();
    let r = CustomModel {
        classes: Some("models/in.yaml".into()),
        ..req(Path::new("models/in.onnx"))
    };
    add_custom_model(&mut c, &r).unwrap();
    assert_eq!(c.models[0].path, PathBuf::from("models/in.onnx"));
    assert_eq!(c.models[0].classes, Some(PathBuf::from("models/in.yaml")));
    add_custom_model(&mut c, &req(&d.outside.join("out.onnx"))).unwrap();
    assert_eq!(c.models[1].path, d.outside.join("out.onnx"));
    let _: &ModelConfig = &c.models[1];
}

#[test]
fn invalid_names_rejected() {
    let (d, mut c) = setup();
    let f = d.outside.join("n.onnx");
    touch(&f);
    for bad in ["a/b", "a\\b", "a?b", "a#b", "a\nb"] {
        let r = CustomModel {
            name: Some(bad.into()),
            ..req(&f)
        };
        let e = add_custom_model(&mut c, &r).unwrap_err();
        assert_eq!(e.status(), 400, "{bad}");
    }
    assert!(c.models.is_empty());
}
