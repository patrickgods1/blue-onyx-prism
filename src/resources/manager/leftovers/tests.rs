//! Tests of the download leftover cleanup ([`super`]): what is removed, what is put back and what
//! is left alone.

use super::*;

struct TempDir(PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tmp(tag: &str) -> TempDir {
    let d = std::env::temp_dir().join(format!("bop-left-{tag}-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    TempDir(d)
}

/// Set `p`'s modification time `by` into the past. Folders only on Unix (Windows opens no
/// folder with `File::open`); the tests that age folders are Unix-only.
fn age(p: &Path, by: Duration) {
    let f = if p.is_dir() {
        std::fs::File::open(p).unwrap()
    } else {
        std::fs::OpenOptions::new().write(true).open(p).unwrap()
    };
    f.set_modified(SystemTime::now() - by).unwrap();
}

/// A complete install of `id` at `version` in `dir`.
fn install(dir: &Path, id: &str, version: &str) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("lib.bin"), version.as_bytes()).unwrap();
    let m = Manifest {
        id: id.into(),
        version: version.into(),
        sha256: Vec::new(),
        files: vec!["lib.bin".into()],
    };
    write_manifest(&dir.join(MANIFEST_FILE), &m, dir).unwrap();
}

fn version(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("lib.bin")).unwrap()
}

fn run(root: &Path, models: &[PathBuf]) -> Vec<Removed> {
    let mut out = Vec::new();
    assert!(clean(root, models, SystemTime::now(), &mut out, &|| false));
    out
}

#[test]
fn name_shapes_are_exact() {
    assert_eq!(staging_stem(".yolo.staging"), Some("yolo"));
    assert_eq!(staging_stem(".cuda-libs.staging"), Some("cuda-libs"));
    for n in [
        ".staging",
        "..staging",
        "yolo.staging",
        ".x.export-staging",
        ".cam.staging.train-staging",
        ".old-cam.train-staging",
    ] {
        assert_eq!(staging_stem(n), None, "{n}");
    }
    assert_eq!(set_aside_name(".yolo.old-123"), Some(("yolo", 123)));
    assert_eq!(set_aside_name(".a.onnx.old-7"), Some(("a.onnx", 7)));
    for n in [
        ".old-cam.train-staging",
        ".old-123",
        ".yolo.old-",
        ".yolo.old-12a",
        "yolo.old-1",
        ".cpu.in-use",
        ".openvino.pending",
        ".yolo.old-99999999999999999999",
    ] {
        assert_eq!(set_aside_name(n), None, "{n}");
    }
    assert_eq!(manifest_temp_of(".installed.json.tmp"), Some(""));
    assert_eq!(manifest_temp_of(".yolo.installed.json.tmp"), Some("yolo"));
    assert_eq!(manifest_temp_of("..installed.json.tmp"), None);
    assert_eq!(manifest_temp_of("x.installed.json.tmp"), None);
    assert_eq!(manifest_temp_of(".installed.json"), None);
}

/// QA-035: only the shapes installs make are removed; a live training staging folder of a
/// model named `old-cam` or `cam.staging`, an export's staging, the in-use lock and a staged
/// update survive, however old.
#[cfg(unix)]
#[test]
fn cleanup_removes_stale_partials_and_staging_only() {
    let t = tmp("cleanup");
    let root = &t.0;
    let dl = root.join(DOWNLOADS_DIR);
    let models = root.join("models");
    std::fs::create_dir_all(&dl).unwrap();
    std::fs::create_dir_all(models.join(".yolo.staging/inner")).unwrap();
    std::fs::write(models.join(".yolo.staging/inner/f"), b"x").unwrap();
    // `.yolo.old-123` beside an intact `yolo`: the swap finished.
    install(&models.join("yolo"), "x", "1");
    std::fs::create_dir_all(models.join(".yolo.old-123")).unwrap();
    std::fs::create_dir_all(models.join(".fresh.staging")).unwrap();
    let keep = [
        ".old-cam.train-staging",
        ".cam.staging.train-staging",
        ".x.export-staging",
        ".openvino.pending",
    ];
    for d in keep {
        std::fs::create_dir_all(models.join(d)).unwrap();
    }
    std::fs::write(models.join(".cpu.in-use"), b"").unwrap();
    let old = dl.join("a.zip.partial");
    let fresh = dl.join("b.zip.partial");
    for p in [&old, &fresh] {
        std::fs::write(p, b"x").unwrap();
    }
    age(&old, STALE_PARTIAL_AGE + Duration::from_secs(60));
    for d in [".yolo.staging", ".yolo.old-123"]
        .iter()
        .chain(keep.iter())
        .chain([".cpu.in-use"].iter())
    {
        age(&models.join(d), STALE_PARTIAL_AGE * 2);
    }
    let out = run(root, &[]);
    assert_eq!(out.len(), 3, "{out:?}");
    assert!(!old.exists());
    assert!(fresh.exists());
    assert!(!models.join(".yolo.staging").exists());
    assert!(!models.join(".yolo.old-123").exists());
    assert!(models.join(".fresh.staging").exists());
    assert!(models.join("yolo").join("lib.bin").exists());
    for d in keep.iter().chain([".cpu.in-use"].iter()) {
        assert!(models.join(d).exists(), "{d} must survive");
    }
    assert!(run(root, &[]).is_empty());
}

/// RA resources-7: the walk stays at the download destinations; a dataset tree with names
/// that look like leftovers is never entered, while a models folder outside the root is.
#[test]
fn the_walk_never_enters_a_dataset_and_reaches_outside_model_folders() {
    let t = tmp("scope");
    let root = &t.0;
    let day = root.join("dataset/day/cam1/2026-11-01");
    std::fs::create_dir_all(day.join(".x.staging")).unwrap();
    std::fs::write(day.join("f.jpg.partial"), b"x").unwrap();
    #[cfg(unix)]
    age(&day.join(".x.staging"), STALE_PARTIAL_AGE * 2);
    age(&day.join("f.jpg.partial"), STALE_PARTIAL_AGE * 2);
    let o = tmp("outside");
    let partial = o.0.join("m.onnx.partial");
    std::fs::write(&partial, b"x").unwrap();
    age(&partial, STALE_PARTIAL_AGE * 2);
    // One level below a destination: export weights.
    let w = root.join("tools/export-weights/yolo26s");
    std::fs::create_dir_all(&w).unwrap();
    std::fs::write(w.join("yolo26s.pt.partial"), b"x").unwrap();
    age(&w.join("yolo26s.pt.partial"), STALE_PARTIAL_AGE * 2);
    let out = run(root, std::slice::from_ref(&o.0));
    assert_eq!(out.len(), 2, "{out:?}");
    assert!(!partial.exists());
    assert!(!w.join("yolo26s.pt.partial").exists());
    assert!(day.join(".x.staging").exists());
    assert!(day.join("f.jpg.partial").exists());
}

/// RA resources-6: another process downloading (the lock held) means nothing is touched.
#[test]
fn a_held_download_lock_removes_nothing() {
    let t = tmp("held");
    let root = &t.0;
    let p = root.join(DOWNLOADS_DIR).join("a.zip.partial");
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(&p, b"x").unwrap();
    age(&p, STALE_PARTIAL_AGE * 2);
    let held = DownloadLock::try_acquire(root).unwrap().unwrap();
    let mut out = Vec::new();
    assert!(!clean(root, &[], SystemTime::now(), &mut out, &|| false));
    assert!(out.is_empty() && p.exists());
    drop(held);
    // A child another test forks shares the lock file's open description until it execs
    // (flock), so the lock can read as held for a moment after the drop; a cleanup that finds
    // it held changes nothing, so try again.
    let removed = (0..400)
        .map(|_| {
            let n = run(root, &[]).len();
            if n == 0 {
                std::thread::sleep(Duration::from_millis(25));
            }
            n
        })
        .find(|&n| n > 0)
        .unwrap_or(0);
    assert_eq!(removed, 1);
    assert!(!p.exists());
}

/// RA resources-10: a crash between `swap_owned`'s two renames leaves `.x.old-<pid>` and no
/// `x`: the previous install is put back, never deleted.
#[test]
fn a_swap_cut_between_its_renames_is_restored() {
    let t = tmp("restore");
    let parent = t.0.join("onnxruntime");
    let old = parent.join(".x.old-123");
    install(&old, "onnxruntime-cpu", "1.0");
    let out = run(&t.0, &[]);
    assert!(out.is_empty(), "{out:?}");
    assert!(!old.exists());
    assert_eq!(version(&parent.join("x")), "1.0");
    // A set-aside folder without an intact install is no copy to put back: left alone.
    let broken = parent.join(".y.old-5");
    std::fs::create_dir_all(&broken).unwrap();
    assert!(run(&t.0, &[]).is_empty());
    assert!(broken.exists() && !parent.join("y").exists());
}

/// RA resources-10: when the complete update is still beside the cut swap, it goes in and the
/// set-aside previous install is deleted; the staged copy of the catalog's version wins.
#[test]
fn a_cut_swap_with_its_update_beside_finishes_the_swap() {
    let t = tmp("finish");
    let res = resources()
        .find(|r| r.kind == ResourceKind::OpenVinoRuntime)
        .unwrap();
    let target = t.0.join(res.dest);
    let parent = target.parent().unwrap();
    let name = target.file_name().unwrap().to_str().unwrap();
    install(&parent.join(format!(".{name}.old-77")), res.id, "0.1-old");
    install(
        &parent.join(format!(".{name}.staging")),
        res.id,
        "0.2-other",
    );
    install(&pending_dir(&target).unwrap(), res.id, res.version);
    let out = run(&t.0, &[]);
    assert_eq!(version(&target), res.version);
    assert!(!parent.join(format!(".{name}.old-77")).exists());
    assert_eq!(out.len(), 1, "{out:?}");
}

/// A set-aside install of a runtime that a process has loaded is left alone (its swap may be
/// running under the in-use lock).
#[test]
fn a_loaded_runtime_set_aside_is_left_alone() {
    let t = tmp("inuse");
    let parent = t.0.join("onnxruntime");
    install(&parent.join("x"), "id", "2");
    let old = parent.join(".x.old-9");
    install(&old, "id", "1");
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path(&parent.join("x")).unwrap())
        .unwrap();
    lock.try_lock_shared().unwrap();
    assert!(run(&t.0, &[]).is_empty());
    assert!(old.exists());
    lock.unlock().unwrap();
    assert_eq!(run(&t.0, &[]).len(), 1);
    assert!(!old.exists());
}

/// This process's own set-aside folder is a swap in progress: never touched.
#[test]
fn this_process_set_aside_is_left_alone() {
    let t = tmp("own");
    let old = t.0.join(format!(".x.old-{}", std::process::id()));
    install(&old, "id", "1");
    assert!(run(&t.0, &[]).is_empty());
    assert!(old.exists() && !t.0.join("x").exists());
}

/// `recover_missing` (startup, `before_load`) puts a cut swap's runtime back.
#[test]
fn recover_missing_restores_a_runtime() {
    let t = tmp("recover");
    let target = t.0.join("openvino");
    assert!(!recover_missing(&t.0, &target));
    install(&t.0.join(".openvino.old-4242"), "openvino-runtime", "1");
    assert!(recover_missing(&t.0, &target));
    assert_eq!(version(&target), "1");
    assert!(recover_missing(&t.0, &target));
}

/// S1d S2: an elevated run (`recover_missing`, the manager's and the sweep's `clean`) neither
/// restores nor removes a set-aside install; an ordinary run then settles it.
#[test]
fn an_elevated_run_leaves_set_aside_installs() {
    use crate::backend::load_guard::{Class, Elevation, with_test_policy};
    let t = tmp("elevated");
    let target = t.0.join("openvino");
    let old = t.0.join(".openvino.old-4242");
    install(&old, "openvino-runtime", "1");
    let other = t.0.join("onnxruntime");
    let superseded = other.join(".x.old-9");
    install(&other.join("x"), "id", "2");
    install(&superseded, "id", "1");
    with_test_policy(
        "blue-onyx-prism list-devices",
        Class::LoadsRuntime,
        Elevation::Administrator,
        || {
            assert!(!recover_missing(&t.0, &target));
            // Review round 5 C: no download lock taken, so nothing is written in `root`.
            assert!(!t.0.join(LOCK_FILE).exists());
            assert!(run(&t.0, &[]).is_empty());
        },
    );
    assert!(old.exists() && !target.exists());
    assert!(superseded.exists());
    assert!(recover_missing(&t.0, &target));
    assert_eq!(version(&target), "1");
    assert_eq!(run(&t.0, &[]).len(), 1);
    assert!(!superseded.exists());
}

#[test]
fn root_of_strips_the_destination() {
    let root = Path::new("data");
    let ov = resources()
        .find(|r| r.kind == ResourceKind::OpenVinoRuntime)
        .unwrap();
    assert_eq!(
        root_of(&root.join(ov.dest), ov.id),
        Some(root.to_path_buf())
    );
    let cpu = resources()
        .find(|r| r.kind == ResourceKind::OnnxRuntime(catalog::Flavor::Cpu))
        .unwrap();
    assert_eq!(
        root_of(&root.join(cpu.dest), cpu.id),
        Some(root.to_path_buf())
    );
    assert_eq!(root_of(Path::new("elsewhere/x"), cpu.id), None);
}

/// RA resources-6: verified archives that nothing needs go after a week; one of an installed
/// pin, one no pin names; a kept one (`keep_downloads`) and a fresh one stay.
#[test]
fn superseded_archives_go_kept_ones_stay() {
    let t = tmp("archives");
    let root = &t.0;
    let dl = root.join(DOWNLOADS_DIR);
    std::fs::create_dir_all(&dl).unwrap();
    let res = resources()
        .find(|r| {
            r.kind == ResourceKind::OpenVinoRuntime && r.parts.iter().all(|p| p.archive.is_some())
        })
        .unwrap();
    let part = res.parts.first().unwrap().file_name;
    let unknown = dl.join("openvino-0.0.1-old.tgz");
    let installed = dl.join(part);
    let kept = dl.join("kept-0.0.1.zip");
    let fresh = dl.join("fresh-0.0.1.zip");
    for p in [&unknown, &installed, &kept, &fresh] {
        std::fs::write(p, b"x").unwrap();
    }
    std::fs::write(keep_marker(&kept), b"").unwrap();
    for p in [&unknown, &installed, &kept] {
        age(p, STALE_PARTIAL_AGE * 2);
    }
    // Not installed yet: the pinned archive stays (a retry extracts it without downloading).
    let out = run(root, &[]);
    assert_eq!(out.len(), 1, "{out:?}");
    assert!(!unknown.exists() && installed.exists());
    let target = root.join(res.dest);
    install(&target, res.id, res.version);
    assert_eq!(run(root, &[]).len(), 1);
    assert!(!installed.exists());
    assert!(kept.exists() && keep_marker(&kept).exists() && fresh.exists());
    // A marker whose archive was deleted by hand goes with it.
    std::fs::remove_file(&kept).unwrap();
    run(root, &[]);
    assert!(!keep_marker(&kept).exists());
}

/// Manifest temps of a cut write go after an hour; an exported model's is the export's.
#[test]
fn manifest_temps_go_except_an_exports() {
    let t = tmp("temps");
    let models = t.0.join("models");
    std::fs::create_dir_all(&models).unwrap();
    let export = catalog::EXPORT_MODELS
        .iter()
        .find_map(Resource::model_name)
        .unwrap();
    let mine = models.join(".IPcam-general.installed.json.tmp");
    let theirs = models.join(format!(".{export}.installed.json.tmp"));
    let fresh = models.join(".other.installed.json.tmp");
    for p in [&mine, &theirs, &fresh] {
        std::fs::write(p, b"{}").unwrap();
    }
    age(&mine, STALE_STAGING_AGE * 2);
    age(&theirs, STALE_STAGING_AGE * 2);
    assert_eq!(run(&t.0, &[]).len(), 1);
    assert!(!mine.exists() && theirs.exists() && fresh.exists());
}

/// The sweep stops between items.
#[test]
fn stop_ends_the_walk() {
    let t = tmp("stop");
    let p = t.0.join(DOWNLOADS_DIR).join("a.zip.partial");
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(&p, b"x").unwrap();
    age(&p, STALE_PARTIAL_AGE * 2);
    let mut out = Vec::new();
    clean(&t.0, &[], SystemTime::now(), &mut out, &|| true);
    assert!(out.is_empty() && p.exists());
}
