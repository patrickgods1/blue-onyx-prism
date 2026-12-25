//! Tests of the file browser ([`super`]): its roots, filters and errors, links out of a root and
//! which typed paths are accepted.

use super::*;

/// Extra [16]: a folder name that is not valid UTF-8 keeps its bytes (no U+FFFD spelling of
/// a folder that does not exist).
/// QA-241: the one verbatim stripper of browse and pick (UNC, drive, and a path without the
/// prefix left as it is).
#[test]
fn strip_verbatim_drops_only_the_verbatim_prefix() {
    assert_eq!(strip_verbatim(r"\\?\C:\data\x"), r"C:\data\x");
    assert_eq!(strip_verbatim(r"\\?\UNC\nas\share\x"), r"\\nas\share\x");
    assert_eq!(strip_verbatim(r"C:\data"), r"C:\data");
    assert_eq!(strip_verbatim(r"\\nas\share"), r"\\nas\share");
    assert_eq!(strip_verbatim("/srv/x"), "/srv/x");
}

#[cfg(unix)]
#[test]
fn plain_keeps_a_name_that_is_not_utf8() {
    use std::os::unix::ffi::OsStrExt as _;
    let p = Path::new("/srv").join(std::ffi::OsStr::from_bytes(b"caf\xe9"));
    assert_eq!(plain(&p), p);
    assert_eq!(plain(Path::new("/srv/x")), Path::new("/srv/x"));
}

fn setup() -> (PathBuf, Config) {
    let root = std::env::temp_dir().join(format!("bop-browse-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    // What `allowed_path` returns: canonical, without Windows' `\\?\`.
    let root = plain(&root.canonicalize().unwrap());
    std::fs::create_dir_all(root.join("models/Zdir")).unwrap();
    std::fs::create_dir_all(root.join("models/adir")).unwrap();
    for f in [
        "models/b.ONNX",
        "models/a.xml",
        "models/c.yaml",
        "models/d.yml",
        "models/e.txt",
        "models/.hidden.onnx",
    ] {
        std::fs::write(root.join(f), b"x").unwrap();
    }
    let cfg = Config {
        download_dir: Some(root.clone()),
        ..Default::default()
    };
    (root, cfg)
}

trait CanonOrSelf {
    fn canonicalize_or_self(self) -> PathBuf;
}
impl CanonOrSelf for PathBuf {
    fn canonicalize_or_self(self) -> PathBuf {
        std::fs::create_dir_all(&self).ok();
        self.canonicalize().unwrap_or(self)
    }
}

fn names(l: &Listing) -> Vec<&str> {
    l.entries.iter().map(|e| e.name.as_str()).collect()
}

#[cfg(unix)]
#[test]
fn mounted_drives_are_roots_but_a_link_to_the_system_disk_is_not() {
    let (root, _cfg) = setup();
    let base = root.join("volumes");
    std::fs::create_dir_all(base.join("plain/inner")).unwrap();
    std::os::unix::fs::symlink("/", base.join("Macintosh HD")).unwrap();
    let mut found = Vec::new();
    mount_points_under(&base, 2, &mut found);
    assert!(found.is_empty(), "no mount point here: {found:?}");
    mount_points_under(&root.join("missing"), 2, &mut found);
    assert!(found.is_empty());
    // This machine's own volumes: none of them makes the whole disk browsable.
    for v in mounted_volumes() {
        let c = v.canonicalize().unwrap_or_else(|_| v.clone());
        assert_ne!(c, Path::new("/"), "{} resolves to /", v.display());
        assert!(
            !std::fs::symlink_metadata(&v)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }
}

#[test]
fn default_start_is_models_dir() {
    let (root, cfg) = setup();
    let l = list(&cfg, None, None).unwrap();
    assert_eq!(l.path, display(&root.join("models")));
    assert!(l.selected.is_none());
    let l2 = list(&cfg, Some("  "), None).unwrap();
    assert_eq!(l2.path, l.path);
    assert!(l.roots.iter().any(|r| r.label == "Data root"));
}

#[test]
fn default_falls_back_to_data_root() {
    let (root, cfg) = setup();
    std::fs::remove_dir_all(root.join("models")).unwrap();
    assert_eq!(list(&cfg, None, None).unwrap().path, display(&root));
}

#[test]
fn filters_sorts_and_hides_dotfiles() {
    let (_root, cfg) = setup();
    let l = list(&cfg, None, Some("model")).unwrap();
    assert_eq!(names(&l), ["adir", "Zdir", "a.xml", "b.ONNX"]);
    assert_eq!(l.entries[2].size, Some(1));
    assert_eq!(l.entries[2].size_text, "1 B");
    assert!(l.entries[0].dir && l.entries[0].size.is_none());
    let c = list(&cfg, None, Some("classes")).unwrap();
    assert_eq!(names(&c), ["adir", "Zdir", "c.yaml", "d.yml"]);
    // Videos only for the import picker.
    for f in ["clip.MP4", "b.mkv", "c.avi", "d.mov", "e.bvr"] {
        std::fs::write(_root.join("models").join(f), b"x").unwrap();
    }
    let v = list(&cfg, None, Some("video")).unwrap();
    assert_eq!(
        names(&v),
        ["adir", "Zdir", "b.mkv", "c.avi", "clip.MP4", "d.mov"]
    );
    let m = list(&cfg, None, Some("model")).unwrap();
    assert!(!names(&m).contains(&"clip.MP4"), "not in the model picker");
    assert!(!l.truncated);
}

#[test]
fn folder_kind_lists_dirs_only() {
    let (_root, cfg) = setup();
    let l = list(&cfg, None, Some("folder")).unwrap();
    assert_eq!(names(&l), ["adir", "Zdir"]);
    assert!(l.entries.iter().all(|e| e.dir));
}

#[test]
fn file_path_lists_parent_and_selects() {
    let (root, cfg) = setup();
    let f = root.join("models/a.xml");
    // `display` strips the Windows verbatim prefix the canonical temp dir carries (the UI
    // never sends one; the syntax check refuses it).
    let l = list(&cfg, Some(&format!("\"{}\"", display(&f))), None).unwrap();
    assert_eq!(l.path, display(&root.join("models")));
    assert_eq!(l.selected.as_deref(), Some("a.xml"));
}

#[test]
fn relative_path_is_under_data_root() {
    let (root, cfg) = setup();
    let l = list(&cfg, Some("models/adir"), None).unwrap();
    assert_eq!(l.path, display(&root.join("models").join("adir")));
    assert_eq!(l.parent, Some(display(&root.join("models"))));
}

#[test]
fn errors() {
    let (_root, cfg) = setup();
    assert_eq!(
        list(&cfg, Some("nope/zzz"), None).unwrap_err().status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        list(&cfg, None, Some("bogus")).unwrap_err().status(),
        StatusCode::BAD_REQUEST
    );
}

#[test]
fn data_root_lists_with_its_parent_hidden_from_browsing() {
    let (root, cfg) = setup();
    let l = list(&cfg, Some(&display(&root)), None).unwrap();
    assert_eq!(l.path, display(&root));
    assert!(l.roots.iter().all(|r| r.label != "/"), "{:?}", l.roots);
    // The parent of a root is outside every root (not on Windows, where every drive is
    // a root of its own).
    #[cfg(unix)]
    {
        let parent = root.parent().unwrap();
        let e = list(&cfg, Some(&display(parent)), None).unwrap_err();
        assert_eq!(e.status(), StatusCode::FORBIDDEN);
        assert!(
            e.message().contains("outside the browsable folders"),
            "{}",
            e.message()
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn outside_paths_are_refused() {
    let (root, cfg) = setup();
    // On Windows every drive is a browsable root, so nothing on a drive is "outside".
    #[cfg(unix)]
    {
        let top = root.ancestors().last().unwrap().to_path_buf();
        for p in [
            top.to_string_lossy().to_string(),
            "/etc".into(),
            "/no/such/dir".into(),
        ] {
            let e = list(&cfg, Some(&p), None).unwrap_err();
            assert_eq!(e.status(), StatusCode::FORBIDDEN, "{p}: {}", e.message());
            // The resolved absolute path of the server is not in the message.
            assert!(!e.message().contains("not found"), "{p}: {}", e.message());
        }
    }
    // Missing inside a root: 404, naming only what was asked for.
    let e = list(&cfg, Some("models/zzz"), None).unwrap_err();
    assert_eq!(e.status(), StatusCode::NOT_FOUND);
    assert_eq!(e.message(), "not found: models/zzz");
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn symlink_escaping_a_root_is_refused() {
    let (root, cfg) = setup();
    let other = std::env::temp_dir().join(format!("bop-browse-out-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(other.join("m.onnx"), b"x").unwrap();
    std::os::unix::fs::symlink(&other, root.join("models/link")).unwrap();
    let e = list(&cfg, Some("models/link"), None).unwrap_err();
    assert_eq!(e.status(), StatusCode::FORBIDDEN, "{}", e.message());
    let e = allowed_path(&cfg, "models/link/m.onnx").unwrap_err();
    assert_eq!(e.status(), StatusCode::FORBIDDEN);
    // A symlink inside the root is fine.
    std::os::unix::fs::symlink(root.join("models/adir"), root.join("models/inner")).unwrap();
    assert!(list(&cfg, Some("models/inner"), None).is_ok());
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&other);
}

#[test]
fn bad_path_syntax_is_rejected() {
    let (root, cfg) = setup();
    for (p, needle) in [
        (r"\\?\C:\x".to_string(), "verbatim"),
        (r"\\server\share".to_string(), "UNC"),
        ("C:models".to_string(), "drive-relative"),
        ("models/\u{0}".to_string(), "NUL"),
        ("x".repeat(300), "component"),
        (format!("models/{}", "a/".repeat(2100)), "longer than"),
        ("models/../etc".to_string(), "'..'"),
    ] {
        let e = list(&cfg, Some(&p), None).unwrap_err();
        assert_eq!(
            e.status(),
            StatusCode::BAD_REQUEST,
            "{needle}: {}",
            e.message()
        );
        assert!(e.message().contains(needle), "{needle}: {}", e.message());
        let e = allowed_path(&cfg, &p).unwrap_err();
        assert_eq!(e.status(), StatusCode::BAD_REQUEST, "{needle}");
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(windows)]
#[test]
fn inside_any_ignores_the_verbatim_prefix() {
    let cfg = Config {
        download_dir: Some(PathBuf::from(r"C:\data")),
        ..Default::default()
    };
    let roots = vec![("r".to_string(), PathBuf::from(r"\\?\C:\root"))];
    assert!(inside_any(Path::new(r"C:\root\x"), &roots, &cfg));
    assert!(inside_any(Path::new(r"\\?\C:\root\x"), &roots, &cfg));
    assert!(inside_any(Path::new(r"\\?\C:\data\m"), &roots, &cfg));
    assert!(!inside_any(Path::new(r"C:\rootx"), &roots, &cfg));
    assert!(!inside_any(Path::new(r"D:\root\x"), &roots, &cfg));
}

/// A folder outside every root (another volume, in real use) is refused until the native
/// dialog returns it; then it and its children are accepted by the forms' check, but the
/// page still cannot list it, and a symlink out of it is still refused.
#[cfg(unix)]
#[test]
fn natively_picked_paths_are_trusted_by_the_forms_only() {
    let (root, cfg) = setup();
    let other = std::env::temp_dir().join(format!("bop-browse-pick-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(other.join("clips")).unwrap();
    std::fs::write(other.join("clips/m.onnx"), b"x").unwrap();
    let sibling = PathBuf::from(format!("{}-2", other.display()));
    std::fs::create_dir_all(&sibling).unwrap();
    let outside = std::env::temp_dir().join(format!("bop-browse-esc-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&outside).unwrap();
    std::os::unix::fs::symlink(&outside, other.join("escape")).unwrap();
    let s = |p: &Path| p.to_string_lossy().into_owned();

    let e = allowed_path(&cfg, &s(&other)).unwrap_err();
    assert_eq!(e.status(), StatusCode::FORBIDDEN, "{}", e.message());
    let e = allowed_path(&cfg, &s(&other.join("nope"))).unwrap_err();
    assert_eq!(
        e.status(),
        StatusCode::FORBIDDEN,
        "no probing before a pick"
    );

    super::super::pick::record_pick(&s(&other));
    let canon = other.canonicalize().unwrap();
    assert_eq!(allowed_path(&cfg, &s(&other)).unwrap(), canon);
    assert_eq!(
        allowed_path(&cfg, &format!("\"{}\"", s(&other.join("clips/m.onnx")))).unwrap(),
        canon.join("clips/m.onnx")
    );
    assert_eq!(
        allowed_path(&cfg, &s(&canon.join("clips"))).unwrap(),
        canon.join("clips")
    );
    assert_eq!(
        allowed_path(&cfg, &s(&other.join("nope")))
            .unwrap_err()
            .status(),
        StatusCode::NOT_FOUND
    );
    for p in [
        sibling.clone(),
        other.parent().unwrap().to_path_buf(),
        other.join("escape"),
    ] {
        let e = allowed_path(&cfg, &s(&p)).unwrap_err();
        assert_eq!(
            e.status(),
            StatusCode::FORBIDDEN,
            "{}: {}",
            p.display(),
            e.message()
        );
    }
    // The page's listing keeps the roots rule.
    let e = list(&cfg, Some(&s(&other)), Some("folder")).unwrap_err();
    assert_eq!(e.status(), StatusCode::FORBIDDEN);
    for d in [&root, &other, &sibling, &outside] {
        let _ = std::fs::remove_dir_all(d);
    }
}

#[test]
fn unc_rest_takes_shares_only() {
    assert_eq!(unc_rest(r"\\nas\clips"), Some(r"nas\clips"));
    assert_eq!(unc_rest("//nas/clips"), Some("nas/clips"));
    for raw in [
        r"\\?\C:\x",
        r"\\.\pipe\x",
        "//?/C:/x",
        r"\\\x",
        "/x",
        r"C:\x",
        r"\\",
    ] {
        assert_eq!(unc_rest(raw), None, "{raw}");
    }
    // An unpicked share is still refused by the syntax check.
    let (root, cfg) = setup();
    let e = allowed_path(&cfg, r"\\nas-never-picked\share\m.onnx").unwrap_err();
    assert_eq!(e.status(), StatusCode::BAD_REQUEST);
    assert!(e.message().contains("UNC"), "{}", e.message());
    let _ = std::fs::remove_dir_all(&root);
}

/// A missing file is accepted when it would land inside a root (a model not downloaded
/// yet), never outside one, nor through a symlink that leaves the roots.
#[test]
fn missing_paths_inside_roots_are_accepted_for_saving() {
    let (root, cfg) = setup();
    let ok = |raw: &str| allowed_or_missing_inside_roots(&cfg, raw);
    assert_eq!(ok("models/a.xml").unwrap(), root.join("models/a.xml"));
    assert_eq!(
        ok("models/later.onnx").unwrap(),
        root.join("models/later.onnx")
    );
    assert_eq!(
        ok("not-yet/sub/later.onnx").unwrap(),
        root.join("not-yet/sub/later.onnx")
    );
    let other = std::env::temp_dir()
        .join(format!("bop-browse-miss-{}", uuid::Uuid::new_v4()))
        .canonicalize_or_self();
    std::fs::create_dir_all(&other).unwrap();
    let in_home = ["HOME", "USERPROFILE"].iter().any(|v| {
        std::env::var_os(v)
            .and_then(|h| PathBuf::from(h).canonicalize().ok())
            .is_some_and(|h| other.starts_with(h))
    });
    if !in_home {
        let e = ok(&other.join("m.onnx").to_string_lossy()).unwrap_err();
        assert_eq!(e.status(), StatusCode::FORBIDDEN, "{}", e.message());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&other, root.join("models/out")).unwrap();
            let e = ok("models/out/new.onnx").unwrap_err();
            assert_eq!(e.status(), StatusCode::FORBIDDEN, "{}", e.message());
        }
    }
    let e = ok("models/../../x.onnx").unwrap_err();
    assert_eq!(e.status(), StatusCode::BAD_REQUEST);
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&other);
}

#[test]
fn allowed_path_canonicalizes_inside_roots() {
    let (root, cfg) = setup();
    assert_eq!(
        allowed_path(&cfg, " \"models/a.xml\" ").unwrap(),
        root.join("models/a.xml")
    );
    assert_eq!(
        allowed_path(&cfg, &display(&root.join("models"))).unwrap(),
        root.join("models")
    );
    assert_eq!(
        allowed_path(&cfg, "models/nope.onnx").unwrap_err().status(),
        StatusCode::NOT_FOUND
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// S1: nothing inside `<data root>/auth` is listed or accepted, by any spelling, also when
/// it does not exist yet.
#[test]
fn the_auth_folder_is_never_browsed_or_accepted() {
    let (root, cfg) = setup();
    let auth = root.join("auth");
    std::fs::create_dir_all(auth.join("tls")).unwrap();
    std::fs::write(auth.join("users.json"), b"{}").unwrap();
    for raw in [
        display(&auth),
        display(&auth.join("users.json")),
        "auth".to_string(),
        "auth/tls".to_string(),
        "AUTH/users.json".to_string(),
        "auth/missing.onnx".to_string(),
    ] {
        if raw.starts_with("AUTH") && !cfg!(windows) {
            continue;
        }
        let e = allowed_path(&cfg, &raw).unwrap_err();
        assert_eq!(e.status(), StatusCode::FORBIDDEN, "{raw}: {}", e.message());
        assert!(e.message().contains("secrets"), "{raw}: {}", e.message());
        assert!(list(&cfg, Some(&raw), Some("folder")).is_err(), "{raw}");
    }
    let l = list(&cfg, Some(&display(&root)), Some("folder")).unwrap();
    assert!(
        l.entries.iter().all(|e| e.name != "auth"),
        "{:?}",
        l.entries
    );
    assert!(l.entries.iter().any(|e| e.name == "models"));
    let _ = std::fs::remove_dir_all(&root);
}
