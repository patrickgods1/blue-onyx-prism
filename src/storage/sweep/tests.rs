//! Tests of the storage sweep ([`super`]) on temporary data roots: what goes once old, what a running
//! job holds, and that data is never touched.

use super::*;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("bop-sweep-{tag}-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn put(p: &Path, n: usize) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, vec![1u8; n]).unwrap();
}

fn settings(root: &Path) -> Settings {
    let mut c = Config {
        download_dir: Some(root.to_path_buf()),
        cache_dir: root.join("cache").display().to_string(),
        log_path: Some(root.join("logs")),
        ..Config::default()
    };
    c.models.clear();
    Settings::for_config(&c)
}

/// Set `p`'s modification time `age` ago.
fn age(p: &Path, age: Duration) {
    let f = std::fs::File::options().write(true).open(p).unwrap();
    f.set_modified(SystemTime::now() - age).unwrap();
}

#[test]
fn crash_left_temp_files_go_once_old_and_nothing_else_does() {
    let root = tmp("temps");
    let s = settings(&root).with_config_path(&root.join("cfg").join("prism.json"));
    let auth = root.join("auth");
    let tls = auth.join("tls");
    let cfg = root.join("cfg");
    let training = s.training_dir();
    for d in [&auth, &tls, &cfg, &training] {
        std::fs::create_dir_all(d).unwrap();
    }
    let id = "0123456789abcdef0123456789abcdef";
    let hour = Duration::from_secs(3600);
    let old_temps = [
        auth.join(format!(".users.json.{id}.tmp")),
        tls.join(format!(".cert.pem.{id}.tmp")),
        cfg.join(format!(".prism.json.{id}.tmp")),
        cfg.join("prism.json.tmp"),
        training.join("runs.json.tmp"),
        root.join(format!(".children.json.{id}.tmp")),
    ];
    let kept = [
        // Too young: a write may be in progress.
        (
            auth.join(format!(".sessions.json.{}.tmp", "f".repeat(32))),
            Duration::ZERO,
        ),
        // Not the exact shape.
        (auth.join(".users.json.tmp"), 2 * hour),
        (
            cfg.join(format!(".prism.json.{}.tmp", "g".repeat(32))),
            2 * hour,
        ),
        (cfg.join("prism.json"), 2 * hour),
        // A folder of the right name is never a temp file.
        (training.join(format!(".x.{id}.tmp")), 2 * hour),
    ];
    for p in &old_temps {
        put(p, 3);
        age(p, 2 * hour);
    }
    for (p, a) in &kept {
        if p.ends_with(format!(".x.{id}.tmp")) {
            std::fs::create_dir_all(p).unwrap();
            continue;
        }
        put(p, 3);
        age(p, *a);
    }
    let mut out = Vec::new();
    sweep_temp_files(&s, SystemTime::now(), &mut out);
    for p in &old_temps {
        assert!(!p.exists(), "{} should be gone", p.display());
    }
    for (p, _) in &kept {
        assert!(p.exists(), "{} should stay", p.display());
    }
    assert_eq!(out.len(), old_temps.len());
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn staging_names() {
    assert!(is_staging_name(".m.train-staging"));
    assert!(!is_staging_name(".train-staging"));
    assert!(!is_staging_name("m.train-staging"));
    assert!(!is_staging_name(".m.train-staging.busy"));
}

#[test]
fn clear_ids_parse_and_refuse_paths() {
    assert_eq!(Clear::parse("staging"), Some(Clear::Staging));
    assert_eq!(
        Clear::parse("cache:openvino-cpu-f16"),
        Some(Clear::Cache("openvino-cpu-f16".into()))
    );
    assert_eq!(Clear::parse("cache:../models"), None);
    assert_eq!(Clear::parse("cache:"), None);
    assert_eq!(Clear::parse("models"), None);
    assert_eq!(Clear::parse("uv-cache"), Some(Clear::UvCache));
}

#[test]
fn staging_goes_unless_a_run_holds_it() {
    let root = tmp("staging");
    let s = settings(&root);
    let models = s.models_dir();
    let held_dir = models.join(".live.train-staging");
    let left = models.join(".crashed.train-staging");
    let no_marker = models.join(".old.train-staging");
    let held = busy::Busy::hold(&held_dir);
    for d in [&held_dir, &left, &no_marker] {
        put(&d.join("model.onnx"), 10);
    }
    // A crash: the marker stays behind, unlocked.
    std::fs::write(busy::marker_of(&left), b"1\n").unwrap();
    // A stray marker whose folder is already gone.
    std::fs::write(busy::marker_of(&models.join(".gone.train-staging")), b"1\n").unwrap();
    put(&models.join("keep.onnx"), 5);
    let mut out = Vec::new();
    sweep_staging(&models, &mut out);
    let mut gone: Vec<&PathBuf> = out.iter().map(|r| &r.path).collect();
    gone.sort();
    assert_eq!(gone, [&left, &no_marker]);
    assert!(
        held_dir.join("model.onnx").is_file(),
        "a running run's staging stays"
    );
    assert!(!busy::marker_of(&left).exists());
    assert!(!busy::marker_of(&models.join(".gone.train-staging")).exists());
    assert!(models.join("keep.onnx").is_file());
    drop(held);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn crashed_import_and_overlap_work_goes_kept_and_running_work_stays() {
    let root = tmp("work");
    let s = settings(&root);
    let t = s.training_dir();
    let crashed = t.join("imports/20261107-1");
    let kept = t.join("imports/20261107-2");
    let running = t.join("overlaps/20261107-3");
    let crashed_ov = t.join("overlaps/20261107-4");
    for d in [&crashed, &kept, &running, &crashed_ov] {
        put(&d.join("frames/a.jpg"), 100);
    }
    std::fs::write(busy::marker_of(&crashed), b"1\n").unwrap();
    std::fs::write(busy::marker_of(&crashed_ov), b"1\n").unwrap();
    let hold = busy::Busy::hold(&running);
    // A failed training run's checkpoint: never a work folder of these jobs.
    put(&t.join("20261107-run/work/best.pt"), 50);
    assert_eq!(crashed_work(&t).len(), 2);
    let mut rep = Report::default();
    sweep_work(&s, &mut rep);
    assert_eq!(rep.removed.len(), 2, "{rep:?}");
    assert!(!crashed.exists() && !crashed_ov.exists());
    assert!(!busy::marker_of(&crashed).exists());
    assert!(kept.join("frames/a.jpg").is_file(), "kept on purpose");
    assert!(running.join("frames/a.jpg").is_file(), "running");
    assert!(t.join("20261107-run/work/best.pt").is_file());
    assert_eq!(
        kept_work(&t).iter().map(|w| &w.dir).collect::<Vec<_>>(),
        [&kept]
    );
    drop(hold);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn the_near_dataset_folder_lies_beside_the_review_folder_never_inside_a_dataset() {
    let root = tmp("near-base");
    let (ds, review) = (root.join("dataset"), root.join("dataset/review"));
    assert_eq!(
        near_dataset_base(&ds, std::slice::from_ref(&ds)),
        Some(root.join(NEAR_DATASET_DIR))
    );
    // A review folder inside the dataset folder: its parent is the dataset folder.
    assert_eq!(
        near_dataset_base(&review, &[ds.clone(), review.clone()]),
        None
    );
    // A dataset folder that holds the parent (a drive root): none either.
    assert_eq!(near_dataset_base(&ds, &[root.clone(), ds.clone()]), None);
    let s = settings(&root);
    let dirs = s.dataset_dirs();
    assert_eq!(
        s.near_dataset_bases(),
        dirs.iter()
            .filter_map(|d| near_dataset_base(d, &dirs))
            .collect::<Vec<_>>()
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_crashed_dataset_checks_fold_folder_near_the_dataset_goes_like_its_work_folder() {
    let root = tmp("near-work");
    let s = settings(&root);
    let t = s.training_dir();
    let base = s.near_dataset_bases()[0].clone();
    // A crashed check: its work folder names its fold folder near the dataset.
    let work = t.join("refine/20261118-1");
    let far = base.join("refine/20261118-1");
    put(&work.join("tighten.jsonl"), 10);
    put(&far.join("fold-1/export/images/a.jpg"), 100);
    std::fs::write(work.join(ELSEWHERE_FILE), far.display().to_string()).unwrap();
    std::fs::write(busy::marker_of(&work), b"1\n").unwrap();
    std::fs::write(busy::marker_of(&far), b"1\n").unwrap();
    // A crashed fold folder whose work folder is gone already: found by its own marker.
    let lone = base.join("refine/20261118-2");
    put(&lone.join("fold-2/model/m.onnx"), 100);
    std::fs::write(busy::marker_of(&lone), b"1\n").unwrap();
    // A running check's fold folder stays.
    let running = base.join("refine/20261118-3");
    put(&running.join("fold-1/data/x.jpg"), 100);
    let hold = busy::Busy::hold(&running);
    // A work folder naming a folder that is not a near fold folder: that one is never touched.
    let other = t.join("refine/20261118-4");
    let stray = root.join("photos/20261118-4");
    put(&stray.join("keep.jpg"), 100);
    put(&other.join("x"), 1);
    std::fs::write(other.join(ELSEWHERE_FILE), stray.display().to_string()).unwrap();
    std::fs::write(busy::marker_of(&other), b"1\n").unwrap();
    let crashed: Vec<_> = crashed_all(&s).into_iter().map(|w| w.dir).collect();
    assert!(crashed.contains(&work) && crashed.contains(&far) && crashed.contains(&lone));
    assert!(!crashed.contains(&running));
    let mut rep = Report::default();
    sweep_work(&s, &mut rep);
    for gone in [&work, &far, &lone, &other] {
        assert!(!gone.exists(), "{} stayed: {rep:?}", gone.display());
        assert!(!busy::marker_of(gone).exists(), "{}", gone.display());
    }
    assert!(running.join("fold-1/data/x.jpg").is_file(), "running");
    assert!(
        stray.join("keep.jpg").is_file(),
        "never a folder a stray file names"
    );
    drop(hold);
    // Ended in order but not removed: listed as kept, like a work folder.
    put(&base.join("refine/20261118-5/fold-1/a"), 1);
    assert!(
        kept_all(&s)
            .iter()
            .any(|w| w.dir == base.join("refine/20261118-5"))
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn an_export_is_removed_by_name_only() {
    let root = tmp("export");
    let t = root.join("training");
    put(&t.join("exports/e1/classes.txt"), 4);
    put(&t.join("exports/e1/images/a.jpg"), 4);
    put(&t.join("exports/notes/readme.txt"), 4);
    assert!(remove_export(&t, "../training", &[], &[]).is_err());
    assert!(
        remove_export(&t, "notes", &[], &[]).is_err(),
        "not an export"
    );
    // An export the config lists stays.
    let listed = [t.join("exports/e1")];
    let e = remove_export(&t, "e1", &[], &listed)
        .unwrap_err()
        .to_string();
    assert!(e.contains("training.datasets"), "{e}");
    assert!(t.join("exports/e1/classes.txt").is_file());
    let r = remove_export(&t, "e1", &[], &[]).unwrap();
    assert_eq!(r.bytes, 8);
    assert!(!t.join("exports/e1").exists());
    assert!(t.join("exports/notes/readme.txt").is_file());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn old_logs_keep_the_newest_and_todays() {
    let root = tmp("logs");
    let old = root.join("blue_onyx_prism.log.2026-10-01");
    let newest = root.join("blue_onyx_prism.log.2026-10-02");
    let other = root.join("notes.txt");
    for p in [&old, &newest, &other] {
        put(p, 3);
    }
    let later = SystemTime::now() + Duration::from_secs(3 * 86_400);
    // The newest file always stays, whatever its age.
    let f = std::fs::File::options().write(true).open(&newest).unwrap();
    f.set_modified(SystemTime::now() + Duration::from_secs(60))
        .unwrap();
    assert_eq!(old_logs(&root, later), std::slice::from_ref(&old));
    assert!(
        old_logs(&root, SystemTime::now()).is_empty(),
        "written today"
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// Audit 2026-11 phase 1: a stop between two items ends the sweep there; what it did not
/// reach (a crashed job's marker included) waits for the next sweep.
#[test]
fn a_stopped_sweep_ends_between_items_and_the_next_one_goes_on() {
    let root = tmp("stop");
    let s = settings(&root);
    let t = s.training_dir();
    let crashed: Vec<PathBuf> = (1..=3)
        .map(|i| t.join(format!("imports/20261122-{i}")))
        .collect();
    for d in &crashed {
        put(&d.join("frames/a.jpg"), 10);
        std::fs::write(busy::marker_of(d), b"1\n").unwrap();
    }
    let id = "0123456789abcdef0123456789abcdef";
    let temp = root.join(format!(".children.json.{id}.tmp"));
    put(&temp, 3);
    age(&temp, Duration::from_secs(2 * 3600));
    // Cancelled before anything: nothing goes.
    let cancel = tokio_util::sync::CancellationToken::new();
    cancel.cancel();
    let rep = run(&s, &cancel);
    assert!(rep.stopped && rep.removed.is_empty(), "{rep:?}");
    assert!(temp.is_file());
    // Stop once the first work folder is gone: the other two stay, markers and all.
    let first_gone = || !crashed[0].exists();
    let rep = run_until(&s, &first_gone);
    assert!(rep.stopped);
    assert_eq!(
        rep.removed.len(),
        2,
        "the temp file and one work folder: {rep:?}"
    );
    assert!(!temp.exists());
    for d in &crashed[1..] {
        assert!(d.join("frames/a.jpg").is_file(), "{}", d.display());
        assert!(busy::marker_of(d).exists(), "{}", d.display());
    }
    let rep = run(&s, &tokio_util::sync::CancellationToken::new());
    assert!(!rep.stopped);
    assert_eq!(rep.removed.len(), 2);
    assert!(crashed.iter().all(|d| !d.exists()));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_full_sweep_never_touches_data() {
    let root = tmp("data");
    let s = settings(&root);
    let t = s.training_dir();
    let data = [
        s.models_dir().join("m.onnx"),
        s.models_dir().join("m.yaml"),
        t.join("exports/e1/classes.txt"),
        t.join("exports/e1/images/train/a.jpg"),
        t.join("20261107-run/work/weights/best.pt"),
        t.join("runs.json"),
        t.join("tasks.json"),
        s.dataset_dirs()[0].join("night/cam/2026-11-07/a.jpg"),
        s.dataset_dirs()[0].join("night/cam/2026-11-07/a.labels.json"),
        root.join("logs/blue_onyx_prism.log.2026-01-01"),
        root.join("cfg.json"),
        // Benchmark results and the labels Your cameras was scored against.
        root.join("benchmark.json"),
        root.join(crate::benchmark::cameras::snapshot::FILE),
    ];
    for p in &data {
        put(p, 7);
    }
    // Also a cache folder unused for long: the only thing that goes.
    let cache = root.join("cache/tensorrt");
    put(&cache.join("engine"), 9);
    std::fs::write(
        cache.join(caches::LAST_USED_FILE),
        "1000000\n", // 1970
    )
    .unwrap();
    let rep = run(&s, &tokio_util::sync::CancellationToken::new());
    assert!(!rep.stopped);
    assert_eq!(
        rep.removed.iter().map(|r| &r.path).collect::<Vec<_>>(),
        [&cache]
    );
    for p in &data {
        assert!(p.is_file(), "{} must stay", p.display());
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// 32 lowercase hex digits, as a scratch folder's id.
fn hex(i: u128) -> String {
    format!("{i:032x}")
}

/// Leave a crashed job's marker beside `target`: there, unlocked.
fn crash(target: &Path) {
    std::fs::create_dir_all(target.parent().unwrap()).unwrap();
    std::fs::write(busy::marker_of(target), b"1\n").unwrap();
}

#[test]
fn building_names_are_matched_exactly() {
    let id = hex(0xabc_def);
    assert!(is_building_name(&format!(".building-{id}")));
    assert!(is_building_name(&format!(".20261123-1200.building-{id}")));
    assert!(is_building_name(&format!(".export-20261123.building-{id}")));
    assert!(!is_building_name(&format!("x.building-{id}")));
    assert!(!is_building_name(&format!("..building-{id}")));
    assert!(!is_building_name(&format!(".building-{}", &id[1..])));
    assert!(!is_building_name(&format!(".building-{id}0")));
    assert!(!is_building_name(&format!(
        ".building-{}",
        id.to_uppercase()
    )));
    assert!(!is_building_name(&format!(".building-{id}.busy")));
    assert!(!is_building_name("building"));
}

/// Audit 2026-11 phase 2 (RA-055, RA-060, RA-056a): a crashed review export's scratch folder
/// under exports/ goes (beside a new target, inside an existing one); a running export's, one
/// without a marker (an older version's, or a complete export kept on purpose) and anything of
/// another shape or deeper stay.
#[test]
fn a_crashed_exports_scratch_goes_a_running_or_kept_one_stays() {
    let root = tmp("building");
    let s = settings(&root);
    let ex = s.training_dir().join("exports");
    let crashed_new = ex.join(format!(".20261123-1200.building-{}", hex(1)));
    let crashed_inside = ex.join("chosen").join(format!(".building-{}", hex(2)));
    let crashed_beside = ex
        .join("full")
        .join(format!(".export-20261123-1200.building-{}", hex(3)));
    let running = ex.join(format!(".run.building-{}", hex(4)));
    let unmarked = ex.join(format!(".old.building-{}", hex(5)));
    let lone = ex.join(format!(".gone.building-{}", hex(6)));
    let too_deep = ex.join("a/b").join(format!(".building-{}", hex(7)));
    let other_shapes = [
        ex.join(format!("x.building-{}", hex(8))),
        ex.join(format!(".x.building-{}", &hex(9)[1..])),
    ];
    let crashed = [&crashed_new, &crashed_inside, &crashed_beside];
    for d in crashed.iter().copied().chain([&unmarked, &too_deep]) {
        put(&d.join("export/images/a.jpg"), 10);
    }
    for d in crashed.iter().copied().chain([&lone, &too_deep]) {
        crash(d);
    }
    for d in &other_shapes {
        put(&d.join("a"), 1);
        crash(d);
    }
    let hold = busy::Busy::hold(&running);
    put(&running.join("export/images/a.jpg"), 10);
    put(&ex.join("e1/classes.txt"), 3);
    put(&ex.join("full/old-export/classes.txt"), 3);

    let mut listed = export_scratch(&s);
    listed.sort_by(|a, b| a.path.cmp(&b.path));
    let mut want: Vec<ExportScratch> = crashed
        .iter()
        .map(|p| ExportScratch {
            path: (*p).clone(),
            crashed: true,
        })
        .chain([ExportScratch {
            path: unmarked.clone(),
            crashed: false,
        }])
        .collect();
    want.sort_by(|a, b| a.path.cmp(&b.path));
    assert_eq!(listed, want);

    let mut out = Vec::new();
    sweep_export_scratch(&s, SystemTime::now(), &mut out);
    let mut gone: Vec<&PathBuf> = out.iter().map(|r| &r.path).collect();
    gone.sort();
    let mut want: Vec<&PathBuf> = crashed.to_vec();
    want.sort();
    assert_eq!(gone, want);
    for d in crashed.iter().copied().chain([&lone]) {
        assert!(
            !d.exists() && !busy::marker_of(d).exists(),
            "{}",
            d.display()
        );
    }
    assert!(running.join("export/images/a.jpg").is_file(), "running");
    assert!(busy::marker_of(&running).is_file());
    assert!(unmarked.join("export/images/a.jpg").is_file(), "no marker");
    assert!(too_deep.join("export/images/a.jpg").is_file(), "too deep");
    for d in &other_shapes {
        assert!(d.join("a").is_file(), "{}", d.display());
    }
    assert!(ex.join("e1/classes.txt").is_file());
    assert!(ex.join("full/old-export/classes.txt").is_file());
    assert!(ex.join("chosen").is_dir(), "the user's folder stays");
    // Clear 'staging' does the same.
    let again = ex.join(format!(".again.building-{}", hex(10)));
    put(&again.join("export/a.jpg"), 4);
    crash(&again);
    let rep = clear(&s, &Clear::Staging).unwrap();
    assert_eq!(rep.removed.len(), 1, "{rep:?}");
    assert!(!again.exists());
    drop(hold);
    let _ = std::fs::remove_dir_all(&root);
}

/// An export into a folder of the user's choice is found through its record: a crashed one
/// goes with its record; a running one, one about to start and one kept on purpose stay; a
/// record naming anything but its own scratch folder never removes what it names.
#[test]
fn an_export_elsewhere_is_found_through_its_record() {
    let root = tmp("export-record");
    let s = settings(&root);
    let pending = s.training_dir().join(EXPORTS_PENDING_DIR);
    let user = root.join("my exports");
    let hour = Duration::from_secs(3600);

    let crashed = user.join(format!(".mine.building-{}", hex(1)));
    let rec_crashed = write_export_record(&pending, &crashed).unwrap();
    assert_eq!(rec_crashed, pending.join(format!("{}.txt", hex(1))));
    put(&crashed.join("export/images/a.jpg"), 10);
    crash(&crashed);

    let running = user.join(format!(".building-{}", hex(2)));
    let rec_running = write_export_record(&pending, &running).unwrap();
    let hold = busy::Busy::hold(&running);
    put(&running.join("a.jpg"), 10);
    age(&rec_running, 2 * hour);

    // Recorded, not yet held or made.
    let starting = user.join(format!(".s.building-{}", hex(3)));
    let rec_starting = write_export_record(&pending, &starting).unwrap();

    // A complete export whose final move failed: kept, its record goes once old.
    let kept = user.join(format!(".k.building-{}", hex(4)));
    let rec_kept = write_export_record(&pending, &kept).unwrap();
    put(&kept.join("export/classes.txt"), 3);
    age(&rec_kept, 2 * hour);

    // A record naming a folder of the user's, crashed marker and all: never removed.
    let photos = root.join("photos");
    put(&photos.join("keep.jpg"), 3);
    crash(&photos);
    assert!(write_export_record(&pending, &photos).is_err());
    let rec_stray = pending.join(format!("{}.txt", hex(5)));
    std::fs::write(&rec_stray, photos.display().to_string()).unwrap();
    age(&rec_stray, 2 * hour);
    // A record whose id is not its folder's.
    let other = user.join(format!(".o.building-{}", hex(6)));
    put(&other.join("export/a.jpg"), 3);
    crash(&other);
    let rec_other = pending.join(format!("{}.txt", hex(7)));
    std::fs::write(&rec_other, other.display().to_string()).unwrap();

    let mut out = Vec::new();
    sweep_export_scratch(&s, SystemTime::now(), &mut out);
    assert_eq!(
        out.iter().map(|r| &r.path).collect::<Vec<_>>(),
        [&crashed],
        "{out:?}"
    );
    assert!(!crashed.exists() && !busy::marker_of(&crashed).exists());
    assert!(!rec_crashed.exists(), "its record goes with it");
    assert!(running.join("a.jpg").is_file() && rec_running.is_file());
    assert!(
        rec_starting.is_file(),
        "too young to tell from a starting export"
    );
    assert!(kept.join("export/classes.txt").is_file());
    assert!(!rec_kept.exists());
    assert!(photos.join("keep.jpg").is_file() && busy::marker_of(&photos).is_file());
    assert!(
        !rec_stray.exists(),
        "an old record naming no scratch folder goes"
    );
    assert!(
        other.join("export/a.jpg").is_file(),
        "not its record's folder"
    );
    assert!(rec_other.is_file(), "young");
    drop(hold);
    let _ = std::fs::remove_dir_all(&root);
}

/// Audit 2026-11 phase 2 (RA-071, RA-056c): a crashed run's staging in an install folder a run
/// record names goes; a running one's stays; runs.json is only read.
#[test]
fn staging_in_an_install_folder_a_run_names_goes_too() {
    let root = tmp("install-dir");
    let s = settings(&root);
    let custom = root.join("srv-models");
    let runs = crate::training::runs_file(s.config());
    let recipe =
        crate::training::TrainRecipe::new(crate::resources::catalog::TrainFamily::Yolo26, "n")
            .unwrap();
    let record = |id: &str, install: Option<&str>| {
        serde_json::json!({
            "id": id, "name": "m", "created": "",
            "request": {"recipe": recipe, "datasets": [], "install_dir": install},
            "device": "cpu", "state": crate::training::service::RunState::Failed,
            "stage": "train", "step": 1, "steps": 8,
            "percent": 10, "detail": "", "run_dir": root.join(id)
        })
    };
    let list = serde_json::json!([
        record("r1", Some(&custom.display().to_string())),
        record("r2", Some("rel-models")),
        record("r3", None),
    ]);
    put(&runs, 1);
    std::fs::write(&runs, list.to_string()).unwrap();
    let mut want = vec![s.models_dir(), custom.clone(), root.join("rel-models")];
    want.sort();
    assert_eq!(s.staging_dirs(), want);

    let crashed = custom.join(".a.train-staging");
    let live = custom.join(".b.train-staging");
    let rel = root.join("rel-models/.c.train-staging");
    put(&crashed.join("m.onnx"), 10);
    crash(&crashed);
    put(&rel.join("m.onnx"), 10);
    let hold = busy::Busy::hold(&live);
    put(&live.join("m.onnx"), 10);
    put(&custom.join("keep.onnx"), 10);
    put(&custom.join(".notes/x"), 1);
    let mut want = vec![crashed.clone(), rel.clone()];
    want.sort();
    assert_eq!(leftover_staging_all(&s), want);
    let rep = run(&s, &tokio_util::sync::CancellationToken::new());
    assert!(
        !crashed.exists() && !busy::marker_of(&crashed).exists(),
        "{rep:?}"
    );
    assert!(!rel.exists());
    assert!(
        live.join("m.onnx").is_file(),
        "a running run's staging stays"
    );
    assert!(custom.join("keep.onnx").is_file() && custom.join(".notes/x").is_file());
    // Clear 'staging' covers it too.
    put(&crashed.join("m.onnx"), 10);
    crash(&crashed);
    let rep = clear(&s, &Clear::Staging).unwrap();
    assert_eq!(rep.removed.len(), 1, "{rep:?}");
    drop(hold);

    // A damaged runs.json: the models folder only, and the file is left as it is.
    std::fs::write(&runs, b"[{not json").unwrap();
    assert_eq!(s.staging_dirs(), [s.models_dir()]);
    assert_eq!(std::fs::read(&runs).unwrap(), b"[{not json");
    let aside = std::fs::read_dir(runs.parent().unwrap())
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().contains("corrupt"))
        .count();
    assert_eq!(aside, 0, "never moved aside");
    let _ = std::fs::remove_dir_all(&root);
}

/// Audit 2026-11 phase 2 (RA-045): once the last crashed fold folder near the dataset is
/// removed, the empty `refine/` and `.blue-onyx-prism-work/` go too; a base holding anything
/// else stays, and so does a training folder's emptied `refine/`.
#[test]
fn the_empty_near_folders_go_with_the_last_crashed_fold_folder() {
    let root = tmp("near-empty");
    let s = settings(&root);
    let t = s.training_dir();
    let base = s.near_dataset_bases()[0].clone();
    let work = t.join("refine/20261123-1");
    let far = base.join("refine/20261123-1");
    put(&work.join("tighten.jsonl"), 1);
    put(&far.join("fold-1/export/a.jpg"), 10);
    std::fs::write(work.join(ELSEWHERE_FILE), far.display().to_string()).unwrap();
    crash(&work);
    crash(&far);
    let lone = base.join("refine/20261123-2");
    put(&lone.join("fold-2/m.onnx"), 10);
    crash(&lone);
    let mut rep = Report::default();
    sweep_work(&s, &mut rep);
    assert!(!far.exists() && !lone.exists() && !work.exists(), "{rep:?}");
    assert!(
        !base.exists(),
        "the empty program folder in the user's folder goes"
    );
    assert!(t.join("refine").is_dir(), "the training folder's own stays");

    // Something else in the base: only the emptied refine/ goes.
    let lone = base.join("refine/20261123-3");
    put(&lone.join("fold-1/a.jpg"), 1);
    crash(&lone);
    put(&base.join("notes.txt"), 1);
    let mut rep = Report::default();
    sweep_work(&s, &mut rep);
    assert!(!base.join("refine").exists());
    assert!(base.join("notes.txt").is_file());
    let _ = std::fs::remove_dir_all(&root);
}

/// Audit 2026-11 phase 2 (RA-074): hard-link probes a crash left go once old, in the folders
/// probes are made in; the frame they name keeps its bytes.
#[test]
fn hard_link_probes_a_crash_left_go_once_old() {
    let root = tmp("probes");
    let s = settings(&root);
    let t = s.training_dir();
    let runs = t.join("runs");
    let base = s.near_dataset_bases()[0].clone();
    let frame = s.dataset_dirs()[0].join("night/cam/2026-11-23/a.jpg");
    put(&frame, 5);
    let hour = Duration::from_secs(3600);
    let probe = |dir: &Path, tag: &str| dir.join(format!("{LINK_PROBE_PREFIX}{tag}"));
    let old = [
        probe(&runs, "11111111-1111-1111-1111-111111111111"),
        probe(&base, "2"),
        probe(&t, "3"),
    ];
    for p in &old {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::hard_link(&frame, p).unwrap();
        age(p, 2 * hour);
    }
    // Another frame: the links of one share its modification time.
    let other_frame = s.dataset_dirs()[0].join("night/cam/2026-11-23/b.jpg");
    put(&other_frame, 5);
    let young = probe(&runs, "young");
    std::fs::hard_link(&other_frame, &young).unwrap();
    let elsewhere = probe(&s.dataset_dirs()[0], "x");
    put(&elsewhere, 1);
    age(&elsewhere, 2 * hour);
    let bare = runs.join(LINK_PROBE_PREFIX);
    put(&bare, 1);
    age(&bare, 2 * hour);
    let folder = probe(&runs, "dir");
    std::fs::create_dir_all(&folder).unwrap();
    let mut out = Vec::new();
    sweep_link_probes(&s, SystemTime::now() + Duration::from_secs(1), &mut out);
    let mut gone: Vec<&PathBuf> = out.iter().map(|r| &r.path).collect();
    gone.sort();
    let mut want: Vec<&PathBuf> = old.iter().collect();
    want.sort();
    assert_eq!(gone, want);
    assert_eq!(
        std::fs::read(&frame).unwrap(),
        vec![1u8; 5],
        "the frame stays"
    );
    for p in [&young, &elsewhere, &bare, &folder] {
        assert!(p.exists(), "{} stays", p.display());
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Audit 2026-11 phase 2 (RA-066, RA-065): temporary files in the dataset and review folders'
/// `spots/` and `refine/`, in a separate review folder's day folders and in the export records'
/// folder go once old; the dataset folder's day folders are the prune's, nothing deeper is
/// looked at.
#[test]
fn temps_in_spots_refine_and_a_separate_review_folders_days_go() {
    let root = tmp("temps-review");
    let mut c = settings(&root).config().clone();
    c.collect.review_dir = Some(root.join("review"));
    let s = Settings::for_config(&c);
    let dirs = s.dataset_dirs();
    assert_eq!(dirs.len(), 2);
    let (dataset, review) = (&dirs[0], &dirs[1]);
    let id = hex(0xfeed);
    let tmp_in = |d: &Path, name: &str| d.join(format!(".{name}.{id}.tmp"));
    let old = [
        tmp_in(&dataset.join("spots"), "cam.json"),
        tmp_in(&review.join("spots"), "cam.json"),
        tmp_in(&review.join("refine"), "report.json"),
        tmp_in(&review.join("night/cam/2026-11-07"), "a.labels.json"),
        tmp_in(&s.training_dir().join(EXPORTS_PENDING_DIR), "x.txt"),
    ];
    let kept = [
        // The dataset folder's day folders are the dataset prune's.
        tmp_in(&dataset.join("night/cam/2026-11-07"), "a.labels.json"),
        // Deeper than the known layout.
        tmp_in(&review.join("night/cam/2026-11-07/sub"), "a.json"),
        tmp_in(&review.join("night/cam/not-a-day"), "a.json"),
    ];
    for p in old.iter().chain(&kept) {
        put(p, 2);
        age(p, Duration::from_secs(7200));
    }
    let mut out = Vec::new();
    sweep_temp_files(&s, SystemTime::now(), &mut out);
    for p in &old {
        assert!(!p.exists(), "{} should be gone", p.display());
    }
    for p in &kept {
        assert!(p.exists(), "{} should stay", p.display());
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Audit 2026-11 phase 4: annotated image saves go through `fsx::write_atomic`, so a crash
/// can leave `.<name>.<32 hex>.tmp` in `save_image_path`; the temp sweep looks there (only
/// at the exact shape, and never at the saved images).
#[test]
fn temps_in_the_saved_image_folder_go_once_old() {
    let root = tmp("temps-saved");
    let mut c = settings(&root).config().clone();
    let shots = root.join("shots");
    c.save_image_path = Some(shots.clone());
    let s = Settings::for_config(&c);
    assert!(s.temp_dirs().contains(&shots), "{:?}", s.temp_dirs());
    let left = shots.join(format!(".cam_od.jpg.{}.tmp", hex(0xbeef)));
    let image = shots.join("cam_od.jpg");
    for p in [&left, &image] {
        put(p, 3);
        age(p, Duration::from_secs(7200));
    }
    let mut out = Vec::new();
    sweep_temp_files(&s, SystemTime::now(), &mut out);
    assert!(!left.exists(), "the crash-left temp goes");
    assert!(image.exists(), "a saved image stays");
    // Unset or empty: no folder of the saver's to look at.
    c.save_image_path = Some(PathBuf::new());
    let empty = Settings::for_config(&c).temp_dirs();
    c.save_image_path = None;
    assert_eq!(empty, Settings::for_config(&c).temp_dirs());
    let _ = std::fs::remove_dir_all(&root);
}

/// Hold `tools/.model-export.lock` as an export or a training setup does.
fn hold_export_lock(p: &crate::resources::export::Paths) -> std::fs::File {
    std::fs::create_dir_all(&p.tools).unwrap();
    let f = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(p.lock_file())
        .unwrap();
    fs4::FileExt::try_lock(&f).unwrap();
    f
}

/// Audit 2026-11 (RA-058): `tools/uv-cache` left by a failed or cancelled setup goes once a
/// day old while no export or setup holds the export lock; a fresh one, and one a running
/// uv may be filling, stay. The lock file is never deleted.
#[test]
fn a_left_uv_cache_goes_once_old_while_the_export_lock_is_free() {
    let root = tmp("uv-cache");
    let s = settings(&root);
    let p = crate::resources::export::Paths::for_config(s.config());
    let wheel = p.uv_cache.join("wheels-v5").join("a.whl");
    put(&wheel, 100);
    let later = SystemTime::now() + UV_CACHE_MIN_AGE + Duration::from_secs(3600);
    let why = "test";
    let mut out = Vec::new();

    // Fresh: a retry within a day resumes from it.
    assert_eq!(
        remove_uv_cache(&p, Some(UV_CACHE_MIN_AGE), SystemTime::now(), why, &mut out),
        Err(UvCacheKept::Fresh)
    );
    sweep_uv_cache(&s, SystemTime::now(), &mut out);
    assert!(wheel.is_file() && out.is_empty());

    // Old, but an export or a setup holds the lock: kept, by the sweep and by Clear.
    let held = hold_export_lock(&p);
    assert!(matches!(
        remove_uv_cache(&p, Some(UV_CACHE_MIN_AGE), later, why, &mut out),
        Err(UvCacheKept::Busy(_))
    ));
    sweep_uv_cache(&s, later, &mut out);
    let e = clear(&s, &Clear::UvCache).unwrap_err();
    assert!(format!("{e:#}").contains(".model-export.lock"), "{e:#}");
    assert!(
        wheel.is_file() && out.is_empty(),
        "nothing removed under a held lock"
    );
    fs4::FileExt::unlock(&held).unwrap();
    drop(held);

    // Old and the lock free: gone (the lock try has LOCK_GRACE for a lock just dropped).
    sweep_uv_cache(&s, later, &mut out);
    assert!(!p.uv_cache.exists(), "the left cache is gone");
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].bytes, 100);
    assert!(p.lock_file().is_file(), "the lock file stays");
    assert_eq!(
        remove_uv_cache(&p, None, later, why, &mut out),
        Err(UvCacheKept::Missing)
    );

    // Clear removes a fresh one while the lock is free.
    put(&wheel, 7);
    let rep = clear(&s, &Clear::UvCache).unwrap();
    assert_eq!(super::super::total(&rep.removed), 7);
    assert!(!p.uv_cache.exists());
    assert!(p.lock_file().is_file());
    let _ = std::fs::remove_dir_all(&root);
}

/// The age is the newest top-level entry's (or the folder's own): a cache whose folder and
/// entries are old goes, one with a fresh entry stays.
#[cfg(unix)]
#[test]
fn the_uv_caches_age_is_its_newest_top_level_entry() {
    let root = tmp("uv-cache-age");
    let s = settings(&root);
    let p = crate::resources::export::Paths::for_config(s.config());
    let old = p.uv_cache.join("archive-v0");
    put(&old, 5);
    let days = |n: u64| Duration::from_secs(n * 24 * 60 * 60);
    let set = |path: &Path, ago: Duration| {
        std::fs::File::open(path)
            .unwrap()
            .set_modified(SystemTime::now() - ago)
            .unwrap();
    };
    set(&old, days(3));
    set(&p.uv_cache, days(3));
    assert!(
        newest_top_level(&p.uv_cache)
            .is_some_and(|t| SystemTime::now().duration_since(t).unwrap() >= days(2))
    );
    let fresh = p.uv_cache.join("CACHEDIR.TAG");
    put(&fresh, 1);
    set(&p.uv_cache, days(3));
    let mut out = Vec::new();
    sweep_uv_cache(&s, SystemTime::now(), &mut out);
    assert!(old.is_file(), "a fresh entry keeps the cache");
    set(&fresh, days(2));
    set(&p.uv_cache, days(3));
    sweep_uv_cache(&s, SystemTime::now(), &mut out);
    assert!(!p.uv_cache.exists(), "every entry a day old: gone");
    let _ = std::fs::remove_dir_all(&root);
}
