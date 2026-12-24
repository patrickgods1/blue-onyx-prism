//! Tests of the model caches ([`super`]): the names, what is an orphan, and that a sweep deletes only
//! that.

use super::*;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("bop-caches-{tag}-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn rewrite_names_parse_from_the_right() {
    assert_eq!(
        parse_rewrite_name("IPcam-general-3b338be21f271a29-v1.onnx"),
        Some(("IPcam-general", "3b338be21f271a29", 1))
    );
    assert_eq!(
        parse_rewrite_name("a-0123456789abcdef-v12.onnx").unwrap().2,
        12
    );
    for bad in [
        "model.onnx",
        "x-0123-v1.onnx",
        "-0123456789abcdef-v1.onnx",
        "x-0123456789abcdeg-v1.onnx",
        "x-0123456789abcdef-v.onnx",
        "x-0123456789abcdef-v1.bin",
    ] {
        assert_eq!(parse_rewrite_name(bad), None, "{bad}");
    }
}

#[test]
fn a_rewrite_is_an_orphan_only_when_no_model_file_matches() {
    let sources = vec![
        PathBuf::from("/m/IPcam-general.onnx"),
        PathBuf::from("/m/other.onnx"),
    ];
    let mut hash = |p: &Path| -> Option<String> {
        (p.ends_with("IPcam-general.onnx")).then(|| "3B338BE21F271A29".to_string())
    };
    let name = "IPcam-general-3b338be21f271a29-v1.onnx";
    assert_eq!(rewrite_orphan(name, &sources, 1, &mut hash), None);
    assert!(
        rewrite_orphan(name, &sources, 2, &mut hash)
            .unwrap()
            .contains("older rewriter")
    );
    let changed = "IPcam-general-0000000000000000-v1.onnx";
    assert!(
        rewrite_orphan(changed, &sources, 1, &mut hash)
            .unwrap()
            .contains("the file changed")
    );
    let gone = "deleted-0000000000000000-v1.onnx";
    assert!(
        rewrite_orphan(gone, &sources, 1, &mut hash)
            .unwrap()
            .contains("gone")
    );
    // A source that cannot be read keeps the rewrite: nothing is deleted on a guess.
    let mut unreadable = |_: &Path| -> Option<String> { None };
    assert_eq!(rewrite_orphan(changed, &sources, 1, &mut unreadable), None);
    // Not a rewrite name at all: never touched.
    assert_eq!(rewrite_orphan("notes.onnx", &[], 1, &mut hash), None);
}

#[test]
fn compiled_models_go_when_their_file_is_gone_or_replaced() {
    let t = |s: u64| UNIX_EPOCH + Duration::from_secs(s);
    let entry = |dir: &str, model: &str, at: u64| CompiledEntry {
        dir: PathBuf::from(dir),
        model: PathBuf::from(model),
        modified: t(at),
    };
    let entries = vec![
        entry("/c/old", "/m/a.onnx", 10),
        entry("/c/new", "/m/a.onnx", 20),
        entry("/c/gone", "/m/deleted.onnx", 30),
        entry("/c/b", "/m/b.onnx", 5),
    ];
    let exists = |p: &Path| p != Path::new("/m/deleted.onnx");
    let mut out: Vec<PathBuf> = compiled_orphans(&entries, &exists, "CoreML")
        .into_iter()
        .map(|(p, _)| p)
        .collect();
    out.sort();
    assert_eq!(out, [PathBuf::from("/c/gone"), PathBuf::from("/c/old")]);
}

#[test]
fn unused_needs_a_marker_and_sixty_days() {
    let now = UNIX_EPOCH + Duration::from_secs(400 * 86_400);
    assert!(!is_unused(None, now), "no marker: never deleted on a guess");
    assert!(!is_unused(Some(now - DAY * 59), now));
    assert!(is_unused(Some(now - DAY * 60), now));
    assert!(!is_unused(Some(now + DAY), now), "a future time is not old");
}

#[test]
fn the_sweep_deletes_only_old_cache_folders_it_made() {
    let root = tmp("sweep");
    let now = SystemTime::now();
    let old = root.join("openvino-gpu-f16");
    let fresh = root.join("openvino-cpu-f32");
    let unmarked = root.join("tensorrt");
    let foreign = root.join("photos");
    for d in [&old, &fresh, &unmarked, &foreign] {
        std::fs::create_dir_all(d).unwrap();
        std::fs::write(d.join("blob"), vec![0u8; 100]).unwrap();
    }
    write_marker(&old, now - DAY * 61).unwrap();
    write_marker(&fresh, now - DAY * 2).unwrap();
    write_marker(&foreign, now - DAY * 900).unwrap();
    let old_bytes = super::super::size_of(&old);
    let mut out = Vec::new();
    sweep_unused(&root, now, &mut out);
    assert_eq!(out.len(), 1, "{out:?}");
    assert_eq!(out[0].path, old);
    assert_eq!(out[0].bytes, old_bytes);
    assert!(!old.exists());
    assert!(fresh.join("blob").is_file());
    assert!(foreign.join("blob").is_file(), "not a cache folder of ours");
    assert!(
        last_used(&unmarked).is_some(),
        "an unmarked folder gets a marker, starting its clock"
    );
    assert!(unmarked.join("blob").is_file());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_folder_this_process_uses_is_never_swept() {
    let root = tmp("inuse");
    let dir = root.join("coreml");
    std::fs::create_dir_all(&dir).unwrap();
    write_marker(&dir, SystemTime::now() - DAY * 90).unwrap();
    touch(&dir);
    assert!(in_use(&dir));
    assert!(
        last_used(&dir).is_some_and(|t| age(SystemTime::now(), t) < DAY),
        "touch rewrote the old marker"
    );
    // Even when the marker says 90 days again (a clock jump), the sweep keeps it.
    write_marker(&dir, SystemTime::now() - DAY * 90).unwrap();
    let mut out = Vec::new();
    sweep_unused(&root, SystemTime::now(), &mut out);
    assert!(out.is_empty(), "{out:?}");
    assert!(dir.is_dir());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn coreml_orphans_are_swept_and_live_entries_kept() {
    let root = tmp("coreml");
    let models = root.join("models");
    let cache = root.join("cache").join("coreml");
    std::fs::create_dir_all(&models).unwrap();
    std::fs::create_dir_all(&cache).unwrap();
    let live = models.join("live.onnx");
    std::fs::write(&live, b"live model").unwrap();
    let sha = file_sha16(&live).unwrap();
    let v = crate::backend::onnx_rewrite::REWRITER_VERSION;
    let rewrite_live = cache.join(format!("live-{sha}-v{v}.onnx"));
    let rewrite_gone = cache.join(format!("gone-0123456789abcdef-v{v}.onnx"));
    std::fs::write(&rewrite_live, b"r").unwrap();
    std::fs::write(&rewrite_gone, b"r").unwrap();
    // Compiled models: of the live file, of the deleted rewrite, of a deleted model.
    let mk = |key: &str, model: &Path| {
        let d = cache.join(key);
        std::fs::create_dir_all(d.join("0_dynamic_mlprogram")).unwrap();
        std::fs::write(d.join("model.txt"), model.display().to_string()).unwrap();
        d
    };
    let c_live = mk("1111", &live);
    let c_rewrite = mk("2222", &rewrite_gone);
    let c_gone = mk("3333", &models.join("deleted.onnx"));
    let unknown = cache.join("4444");
    std::fs::create_dir_all(&unknown).unwrap();
    let mut out = Vec::new();
    sweep_coreml(
        &cache,
        std::slice::from_ref(&live),
        SystemTime::now(),
        &mut out,
    );
    let mut gone: Vec<&PathBuf> = out.iter().map(|r| &r.path).collect();
    gone.sort();
    let mut want = vec![&rewrite_gone, &c_rewrite, &c_gone];
    want.sort();
    assert_eq!(gone, want);
    assert!(rewrite_live.is_file() && c_live.is_dir());
    assert!(unknown.is_dir(), "no model.txt: not judged");
    assert!(live.is_file(), "a model file is never touched");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn the_model_key_follows_path_size_and_time() {
    let t = UNIX_EPOCH + Duration::from_nanos(1_700_000_000_123_456_700);
    let p = Path::new("/m/a.onnx");
    let k = model_key(p, 100, t);
    assert_eq!(k.len(), 16);
    assert!(
        k.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    );
    assert_eq!(model_key(p, 100, t), k, "deterministic");
    assert_ne!(model_key(p, 101, t), k, "size");
    // 1 µs, not 1 ns: Windows' SystemTime counts 100 ns ticks, so `t + 1 ns` is `t` there.
    assert_ne!(
        model_key(p, 100, t + Duration::from_micros(1)),
        k,
        "sub-second mtime"
    );
    assert_ne!(model_key(Path::new("/m/b.onnx"), 100, t), k, "path");
    // Before 1970 counts as 0, never a panic.
    let _ = model_key(p, 0, UNIX_EPOCH - Duration::from_secs(5));
}

#[test]
fn subfolder_names_are_safe_and_parse_back() {
    let key = "0123456789abcdef";
    assert_eq!(
        model_dir_name(Path::new("/m/IPcam-general.onnx"), key),
        "IPcam-general-0123456789abcdef"
    );
    assert_eq!(
        model_dir_name(Path::new("/m/CON.x.onnx"), key),
        "CON_x-0123456789abcdef",
        "no dot: never a Windows device name"
    );
    assert_eq!(
        model_dir_name(Path::new("/m/a b/é.xml"), key),
        "_-0123456789abcdef"
    );
    assert_eq!(model_dir_name(Path::new(""), key), "model-0123456789abcdef");
    let long = model_dir_name(Path::new(&format!("/m/{}.onnx", "x".repeat(99))), key);
    assert_eq!(long.len(), MAX_STEM + 17);
    assert_eq!(
        parse_model_dir_name("IPcam-general-0123456789abcdef"),
        Some(("IPcam-general", key))
    );
    for bad in [
        "x-0123456789ABCDEF",
        "x-0123456789abcde",
        "-0123456789abcdef",
        "0123456789abcdef",
        "x-0123456789abcdeg",
    ] {
        assert_eq!(parse_model_dir_name(bad), None, "{bad}");
    }
}

#[test]
fn only_exact_flat_shapes_are_legacy() {
    for (folder, file) in [
        ("openvino-gpu-f16", "4574847747418676496.blob"),
        ("openvino-cpu-f32", "123.cl_cache"),
        (
            "tensorrt",
            "TensorrtExecutionProvider_TRTKernel_graph_main_1_0_0_sm86.engine",
        ),
        (
            "tensorrt",
            "TensorrtExecutionProvider_TRTKernel_graph_main_1_0_0_sm86.profile",
        ),
        ("tensorrt", "TensorrtExecutionProvider_cache_sm86.timing"),
    ] {
        assert!(is_flat_compiled(folder, file), "{folder}/{file}");
    }
    for (folder, file) in [
        ("openvino-gpu-f16", "model.blob"),
        ("openvino-gpu-f16", ".blob"),
        ("openvino-gpu-f16", "123.blob.tmp"),
        ("openvino-gpu-f16", LAST_USED_FILE),
        ("tensorrt", "123.blob"),
        ("tensorrt", "TensorrtExecutionProvider_.engine"),
        ("tensorrt", "mine.engine"),
        ("tensorrt", "TensorrtExecutionProvider_x.onnx"),
        ("coreml", "123.blob"),
        ("photos", "TensorrtExecutionProvider_x.engine"),
    ] {
        assert!(!is_flat_compiled(folder, file), "{folder}/{file}");
    }
}

#[test]
fn a_model_gets_its_own_subfolder_with_its_path() {
    let root = tmp("subdir");
    let folder = root.join("openvino-cpu-f32");
    let model = root.join("m.onnx");
    std::fs::write(&model, b"model v1").unwrap();
    let sub = model_cache_dir(&folder, &model).unwrap();
    let (canonical, key) = model_identity(&model).unwrap();
    assert_eq!(sub, folder.join(format!("m-{key}")));
    assert_eq!(
        std::fs::read_to_string(sub.join(MODEL_FILE)).unwrap(),
        format!("{}\n", canonical.display())
    );
    assert!(in_use(&sub) && in_use(&folder), "both are this process's");
    assert!(last_used(&sub).is_some() && last_used(&folder).is_some());
    assert_eq!(model_cache_dir(&folder, &model).unwrap(), sub, "stable");
    // A retrain at the same path: a new subfolder, so an old engine is never found.
    std::fs::write(&model, b"model v2, longer").unwrap();
    let again = model_cache_dir(&folder, &model).unwrap();
    assert_ne!(again, sub);
    assert!(model_cache_dir(&folder, &root.join("missing.onnx")).is_err());
    let _ = std::fs::remove_dir_all(&root);
}

/// A subfolder as an older process left it: `model.txt` naming `model`, a blob, a fresh
/// marker (not touched by this process, so not in use).
fn compiled(folder: &Path, name: &str, model: &Path) -> PathBuf {
    let d = folder.join(name);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join(MODEL_FILE), format!("{}\n", model.display())).unwrap();
    std::fs::write(d.join("123.blob"), vec![0u8; 64]).unwrap();
    write_marker(&d, SystemTime::now()).unwrap();
    d
}

fn removed(out: &[Removed]) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = out.iter().map(|r| r.path.clone()).collect();
    v.sort();
    v
}

#[test]
fn the_compiled_sweep_removes_what_is_superseded_inside_folders_in_use() {
    let root = tmp("compiled");
    let models = root.join("models");
    std::fs::create_dir_all(&models).unwrap();
    let live = models.join("live.onnx");
    let other = models.join("unconfigured.onnx");
    let retrained = models.join("retrained.onnx");
    for m in [&live, &other, &retrained] {
        std::fs::write(m, b"weights").unwrap();
    }
    let key_of = |m: &Path| model_identity(m).unwrap();
    let (live_c, live_k) = key_of(&live);
    let (other_c, other_k) = key_of(&other);
    let (retrained_c, retrained_k) = key_of(&retrained);
    let gpu = root.join("openvino-gpu-f16");
    let trt = root.join("tensorrt");
    // The folder is in use (the daily model loads from it): its entries are judged anyway.
    std::fs::create_dir_all(&gpu).unwrap();
    touch(&gpu);
    let c_live = compiled(&gpu, &format!("live-{live_k}"), &live_c);
    let c_other = compiled(&trt, &format!("unconfigured-{other_k}"), &other_c);
    let c_retrained_now = compiled(&gpu, &format!("retrained-{retrained_k}"), &retrained_c);
    let c_retrained_old = compiled(&gpu, "retrained-0000000000000000", &retrained_c);
    let c_gone = compiled(
        &trt,
        "deleted-1111111111111111",
        &models.join("deleted.onnx"),
    );
    let unknown = gpu.join("somebody-else");
    std::fs::create_dir_all(&unknown).unwrap();
    std::fs::write(unknown.join("x.blob"), b"x").unwrap();
    let empty = gpu.join("empty-2222222222222222");
    std::fs::create_dir_all(&empty).unwrap();
    std::fs::write(
        empty.join(format!(".{MODEL_FILE}.{}.tmp", "a".repeat(32))),
        b"",
    )
    .unwrap();
    // This process compiled into it: kept even with its model gone (a mapped blob).
    let c_mine = compiled(&gpu, "mine-3333333333333333", &models.join("gone-too.onnx"));
    touch(&c_mine);
    // An unmarked live entry gets a marker.
    let c_unmarked = compiled(&trt, &format!("live-{live_k}"), &live_c);
    std::fs::remove_file(c_unmarked.join(LAST_USED_FILE)).unwrap();
    // Flat-layout files: fresh ones stay (an older binary may be writing them).
    std::fs::write(gpu.join("4574847747418676496.blob"), b"old").unwrap();
    std::fs::write(
        trt.join("TensorrtExecutionProvider_cache_sm86.timing"),
        b"t",
    )
    .unwrap();
    std::fs::write(gpu.join("notes.blob"), b"keep").unwrap();
    // Not a keyed folder: never judged here.
    let coreml = root.join("coreml");
    compiled(&coreml, "k", &models.join("deleted.onnx"));

    let sources = vec![live.clone()];
    let mut out = Vec::new();
    sweep_compiled(&root, &sources, SystemTime::now(), &mut out);
    let mut want = vec![c_retrained_old.clone(), c_gone.clone()];
    want.sort();
    assert_eq!(removed(&out), want, "{out:?}");
    for keep in [
        &c_live,
        &c_other,
        &c_retrained_now,
        &unknown,
        &empty,
        &c_mine,
    ] {
        assert!(keep.is_dir(), "{} removed", keep.display());
    }
    assert!(coreml.join("k").is_dir());
    assert!(
        last_used(&c_unmarked).is_some(),
        "the unmarked entry's clock started"
    );
    assert!(gpu.join("4574847747418676496.blob").is_file());
    for m in [&live, &other, &retrained] {
        assert!(m.is_file(), "a model file is never touched");
    }

    // Two hours on: the crash-made empty subfolder goes; the flat files are not a day old.
    let mut out = Vec::new();
    sweep_compiled(&root, &sources, SystemTime::now() + 2 * TMP_AGE, &mut out);
    assert_eq!(removed(&out), std::slice::from_ref(&empty), "{out:?}");
    // Two days on: the flat files go, `notes.blob` (not the exact shape) stays.
    let mut out = Vec::new();
    sweep_compiled(&root, &sources, SystemTime::now() + 2 * DAY, &mut out);
    let mut want = vec![
        gpu.join("4574847747418676496.blob"),
        trt.join("TensorrtExecutionProvider_cache_sm86.timing"),
    ];
    want.sort();
    assert_eq!(removed(&out), want, "{out:?}");
    assert!(gpu.join("notes.blob").is_file());
    // 61 days on, every entry not used since by its own marker goes, in use or not around it;
    // this process's own entry stays.
    let mut out = Vec::new();
    sweep_compiled(&root, &sources, SystemTime::now() + 61 * DAY, &mut out);
    let mut want = vec![
        c_live.clone(),
        c_other.clone(),
        c_retrained_now.clone(),
        c_unmarked,
    ];
    want.sort();
    assert_eq!(removed(&out), want, "{out:?}");
    assert!(c_mine.is_dir() && unknown.is_dir() && gpu.is_dir());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn compiled_entries_report_each_model_and_what_is_superseded() {
    let root = tmp("entries");
    let model = root.join("a.onnx");
    std::fs::write(&model, b"weights").unwrap();
    let (canonical, key) = model_identity(&model).unwrap();
    let folder = root.join("tensorrt");
    let now = compiled(&folder, &format!("a-{key}"), &canonical);
    let old = compiled(&folder, "a-0000000000000000", &canonical);
    let gone = compiled(&folder, "b-1111111111111111", &root.join("b.onnx"));
    let bare = folder.join("bare");
    std::fs::create_dir_all(&bare).unwrap();
    std::fs::write(folder.join("TensorrtExecutionProvider_x.engine"), b"e").unwrap();
    let got = compiled_entries(&folder);
    let row = |p: &Path| got.iter().find(|u| u.path == p).unwrap().clone();
    assert_eq!(got.len(), 4, "subfolders only: {got:?}");
    assert!(!row(&now).superseded && row(&now).model.as_deref() == Some(canonical.as_path()));
    assert!(row(&now).bytes >= 64);
    assert!(row(&old).superseded && row(&gone).superseded);
    assert!(!row(&bare).superseded && row(&bare).model.is_none());
    // CoreML's compiled folders: gone or replaced by a newer folder of the same file.
    let coreml = root.join("coreml");
    let c_gone = compiled(&coreml, "k1", &root.join("b.onnx"));
    let c_live = compiled(&coreml, "k2", &canonical);
    let got = compiled_entries(&coreml);
    assert_eq!(got.len(), 2);
    assert!(got.iter().any(|u| u.path == c_gone && u.superseded));
    assert!(got.iter().any(|u| u.path == c_live && !u.superseded));
    assert!(compiled_entries(&root.join("none")).is_empty());
    let _ = std::fs::remove_dir_all(&root);
}
