//! Tests of the export leftover sweep ([`super`]): which staging and work folders go, and under
//! which lock.

use super::*;

struct TempDir(PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn paths(tag: &str) -> (TempDir, Paths) {
    let d = std::env::temp_dir().join(format!("bop-exleft-{tag}-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(d.join("tools")).unwrap();
    let p = Paths::new(&d, d.join("models"));
    std::fs::create_dir_all(&p.models).unwrap();
    (TempDir(d), p)
}

fn sweep(p: &Paths) -> Vec<Removed> {
    let mut out = Vec::new();
    sweep_paths(p, &mut out, &|| false);
    out
}

fn put(f: &Path) {
    std::fs::create_dir_all(f.parent().unwrap()).unwrap();
    std::fs::write(f, b"x").unwrap();
}

#[test]
fn staging_names_are_exact() {
    assert_eq!(
        export_staging_stem(".yolo26n.export-staging"),
        Some("yolo26n")
    );
    for n in [
        ".export-staging",
        "yolo.export-staging",
        ".yolo.train-staging",
        ".yolo.staging",
        ".yolo.export-staging.busy",
    ] {
        assert_eq!(export_staging_stem(n), None, "{n}");
    }
}

/// A crashed export (unlocked marker) loses its staging folder and marker; a running one
/// (marker held) keeps both, even while the sweep holds the export lock.
#[test]
fn crashed_staging_goes_live_staging_stays() {
    let (_t, p) = paths("crash");
    let crashed = p.staging("yolo26n");
    put(&crashed.join("yolo26n.onnx"));
    // What a crash leaves: the marker, unlocked.
    put(&busy::marker_of(&crashed));
    let live = p.staging("yolo26s");
    let held = crate::storage::Busy::hold(&live);
    put(&live.join("yolo26s.onnx"));
    let out = sweep(&p);
    assert_eq!(out.len(), 1, "{out:?}");
    assert!(!crashed.exists() && !busy::marker_of(&crashed).exists());
    assert!(live.join("yolo26s.onnx").exists());
    drop(held);
}

/// A staging folder without a marker (an older version's, or one whose removal failed) goes
/// only while no export holds the lock.
#[test]
fn unmarked_staging_goes_only_under_the_export_lock() {
    let (_t, p) = paths("legacy");
    let s = p.staging("yolo26n");
    put(&s.join("yolo26n.onnx"));
    let held = ExportLock::try_acquire(&p.lock_file()).unwrap().unwrap();
    assert!(sweep(&p).is_empty());
    assert!(s.exists());
    drop(held);
    assert_eq!(sweep(&p).len(), 1);
    assert!(!s.exists());
}

/// With the lock: work folders, set-aside files (deleted beside their file, renamed back
/// without it) and manifest temps go; this process's set-aside file and other models' files
/// stay. With the lock held by an export, nothing of it is touched.
#[test]
fn work_set_aside_and_temps_under_the_lock() {
    let (_t, p) = paths("lock");
    let res = catalog::export_model("yolo26n").unwrap();
    let work = p.work.join("yolo26n");
    put(&work.join("tmp.onnx"));
    put(&p.work.join(super::super::SCRIPT_NAME));
    put(&p.models.join("yolo26n.onnx"));
    let aside_beside = p.models.join(".yolo26n.onnx.old-123");
    let aside_alone = p.models.join(".yolo26n.yaml.old-124");
    std::fs::write(&aside_beside, b"old onnx").unwrap();
    std::fs::write(&aside_alone, b"old yaml").unwrap();
    let own = p
        .models
        .join(format!(".yolo26n.xml.old-{}", std::process::id()));
    let mine = p
        .models
        .join(format!(".yolo26n.onnx.old-{}", std::process::id()));
    let foreign = p.models.join(".mine.onnx.old-5");
    for f in [&own, &mine, &foreign] {
        put(f);
    }
    let temp = manager::manifest_path(res, &p.models).with_extension("json.tmp");
    put(&temp);

    let held = ExportLock::try_acquire(&p.lock_file()).unwrap().unwrap();
    assert!(sweep(&p).is_empty());
    assert!(work.exists() && aside_beside.exists() && temp.exists());
    drop(held);

    // A child another test forks shares the lock file's open description until it execs
    // (flock), so the lock can read as held for a moment after the drop; a sweep that finds
    // it held changes nothing, so try again.
    let out = (0..400)
        .find_map(|_| {
            let out = sweep(&p);
            if out.is_empty() {
                std::thread::sleep(std::time::Duration::from_millis(25));
                None
            } else {
                Some(out)
            }
        })
        .unwrap_or_default();
    assert_eq!(out.len(), 3, "{out:?}");
    assert!(!work.exists() && !aside_beside.exists() && !temp.exists());
    assert!(p.work.join(super::super::SCRIPT_NAME).exists());
    assert!(!aside_alone.exists());
    assert_eq!(
        std::fs::read(p.models.join("yolo26n.yaml")).unwrap(),
        b"old yaml"
    );
    assert!(own.exists() && mine.exists() && foreign.exists());
}

/// No `tools/`: no lock file is created, and only crashed staging is looked at.
#[test]
fn without_a_toolchain_no_lock_file_is_made() {
    let (t, p) = paths("notools");
    std::fs::remove_dir_all(t.0.join("tools")).unwrap();
    let s = p.staging("yolo26n");
    put(&s.join("x"));
    assert!(sweep(&p).is_empty());
    assert!(s.exists() && !p.tools.exists());
}

/// RA resources-3: a cancel that lands after the exporter exited successfully (or any early
/// return after the staging folder was made) leaves neither staging, its marker nor work.
#[test]
fn an_export_that_ends_early_leaves_no_staging_or_work() {
    use super::super::fake::Fake;
    let (t, _) = paths("early");
    let j = super::super::ExportJob {
        resource: catalog::export_model("yolo26n").unwrap(),
        paths: Paths::new(&t.0, t.0.join("models")),
        platform: catalog::Platform::MACOS_ARM64,
        timeouts: super::super::Timeouts::default(),
        system_dir: None,
        free_space: |_| None,
        task: "export",
    };
    let fake = Fake::new();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    // Cancel as the exporter finishes: its run returns Ok, the next check sees the cancel.
    let r = super::super::run_export(
        &j,
        &fake,
        &fake,
        &mut |pr| {
            if let super::super::Progress::Line {
                stage: super::super::Stage::Export,
                ..
            } = pr
            {
                cancel.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        },
        &cancel,
    );
    let e = r.unwrap_err();
    assert!(e.cancelled, "{}", e.message);
    let staging = j.paths.staging("yolo26n");
    assert!(!staging.exists(), "staging left behind");
    assert!(!busy::marker_of(&staging).exists());
    assert!(!j.paths.work.join("yolo26n").exists());
}
