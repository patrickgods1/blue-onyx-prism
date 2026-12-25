//! Tests of what steers the Recommended order ([`super`]): the kept tables, when each is built
//! again, and damaged files.

use super::*;
use crate::benchmark::ClassRecall;
use crate::resources::catalog::TrainFamily;
use crate::training::job::{BenchSummary, RecallCells, TrainOutput, TrainRequest};
use crate::training::recipe::TrainRecipe;
use crate::training::service::RunState;
use std::cell::Cell;

fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("bop_steer_{name}_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A finished run measured over every scene (person: `gt` objects, `missed` missed).
fn run(id: &str, gt: usize, missed: usize) -> serde_json::Value {
    let mut cells = RecallCells::default();
    cells
        .by_scene
        .insert("all".into(), vec![ClassRecall::new("person", gt, missed)]);
    cells
        .by_scene
        .insert("day".into(), vec![ClassRecall::new("person", gt, missed)]);
    let b = BenchSummary {
        heldout_fingerprint: Some("fp".into()),
        recall_cells: cells,
        ..BenchSummary::default()
    };
    let r = RunRecord {
        id: id.into(),
        name: id.into(),
        created: "2026-11-01T10:00:00Z".into(),
        request: TrainRequest {
            recipe: TrainRecipe::new(TrainFamily::Yolo26, "n").unwrap(),
            datasets: Vec::new(),
            include_public: false,
            scene: Default::default(),
            classes: None,
            rename: Default::default(),
            benchmark_sets: Vec::new(),
            benchmark_devices: Vec::new(),
            allow_large: false,
            install_dir: None,
            gpu: None,
            excluded: Default::default(),
            balance: Default::default(),
            compare_group: None,
            train_seed: None,
            ignore_memory_check: false,
        },
        device: "cpu".into(),
        state: RunState::Done,
        stage: None,
        step: 8,
        steps: 8,
        percent: 100,
        detail: String::new(),
        progress: None,
        log: Vec::new(),
        dataset: None,
        output: Some(TrainOutput {
            name: id.into(),
            onnx: PathBuf::from(format!("/models/{id}.onnx")),
            yaml: PathBuf::from(format!("/models/{id}.yaml")),
            provenance: PathBuf::new(),
            family: crate::model::ModelFamilyKind::Yolo26,
            classes: vec!["person".into()],
            license: String::new(),
            heldout: None,
            device: String::new(),
            train_seconds: 0.0,
        }),
        registered: None,
        benchmark: Some(b),
        benchmark_error: None,
        baseline: None,
        error: None,
        finished: Some("2026-11-01T11:00:00Z".into()),
        run_dir: PathBuf::from(format!("/training/{id}")),
        retrying: false,
        resources: None,
    };
    serde_json::to_value(r).unwrap()
}

fn write(path: &Path, runs: &[serde_json::Value]) {
    std::fs::write(path, serde_json::to_vec(runs).unwrap()).unwrap();
}

fn read(path: &Path) -> Vec<RunRecord> {
    crate::training::service::load_bare_records(path)
}

#[test]
fn the_table_is_cached_until_runs_json_changes() {
    let dir = temp("cache");
    let path = dir.join("runs.json");
    let cache = Mutex::new(None);
    let reads = Cell::new(0);
    let get = || {
        cached(&cache, &path, || {
            reads.set(reads.get() + 1);
            Ok(read(&path))
        })
    };
    // Missing: None, and nothing read.
    assert!(get().is_none());
    assert_eq!(reads.get(), 0);
    write(&path, &[run("a", 40, 4)]);
    // The record format must parse, or this test proves nothing.
    assert_eq!(read(&path).len(), 1);
    let first = get().unwrap();
    assert_eq!(reads.get(), 1);
    assert_eq!(first.overall.as_ref().unwrap().run.id, "a");
    // Unchanged: the same table, not read again.
    let again = get().unwrap();
    assert!(Arc::ptr_eq(&first, &again));
    assert_eq!(reads.get(), 1);
    // Changed (another length): read again.
    write(&path, &[run("a", 40, 4), run("bb", 50, 5)]);
    let next = get().unwrap();
    assert_eq!(reads.get(), 2);
    assert_eq!(next.overall.as_ref().unwrap().class("person").gt, 50);
    // Removed: None.
    std::fs::remove_file(&path).unwrap();
    assert!(get().is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_damaged_or_empty_runs_json_is_none() {
    let dir = temp("damaged");
    let path = dir.join("runs.json");
    let cache = Mutex::new(None);
    std::fs::write(&path, b"{ not json").unwrap();
    assert!(cached(&cache, &path, || Ok(read(&path))).is_none());
    std::fs::write(&path, b"[]").unwrap();
    assert!(cached(&cache, &path, || Ok(read(&path))).is_none());
    // A run without recall cells measures nothing.
    let mut r = run("a", 40, 4);
    r["benchmark"]["recall_cells"] = serde_json::json!({});
    write(&path, &[r]);
    assert!(cached(&cache, &path, || Ok(read(&path))).is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The listed held-out days: none without the file, the file's keys cached until it changes
/// (the same `Arc` while unchanged, and for the same list read again), none for a newer or
/// damaged file; and the file is only read: byte for byte, nothing beside it.
#[test]
fn the_listed_days_are_cached_until_the_file_changes() {
    use crate::collect::labels::heldout::FILE;
    let dir = temp("listed");
    let cache = Mutex::new(None);
    let get = || listed_in(&cache, &dir);
    assert!(get().is_empty());
    let day = |camera: &str, date: &str| {
        serde_json::json!({"camera": camera, "date": date, "added": "2026-11-01T00:00:00Z",
            "reason": "hash"})
    };
    let write = |days: Vec<serde_json::Value>| {
        let v = serde_json::json!({"version": 1, "days": days});
        std::fs::write(dir.join(FILE), serde_json::to_vec_pretty(&v).unwrap()).unwrap();
    };
    write(vec![day("drive", "2026-10-21"), day("yard", "2026-10-22")]);
    let first = get();
    let want: BTreeSet<String> = ["drive/2026-10-21".to_string(), "yard/2026-10-22".into()]
        .into_iter()
        .collect();
    assert_eq!(*first, want);
    assert!(Arc::ptr_eq(&first, &get()), "unchanged: the same Arc");
    // Another length, the same days (one twice): the same list, the same Arc.
    write(vec![
        day("drive", "2026-10-21"),
        day("yard", "2026-10-22"),
        day("yard", "2026-10-22"),
    ]);
    assert!(Arc::ptr_eq(&first, &get()));
    write(vec![day("drive", "2026-10-21")]);
    assert_eq!(get().len(), 1);
    // Newer, damaged: nothing listed, and the file stays as it is.
    let newer = br#"{"version": 9, "days": []}"#;
    std::fs::write(dir.join(FILE), newer).unwrap();
    assert!(get().is_empty());
    std::fs::write(dir.join(FILE), b"{ not json").unwrap();
    assert!(get().is_empty());
    assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), b"{ not json");
    let names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .collect();
    assert_eq!(names, [FILE.to_string()], "nothing written beside it");
    std::fs::remove_file(dir.join(FILE)).unwrap();
    assert!(get().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Through the app state: a config whose training folder has no `runs.json` answers None.
#[test]
fn the_state_without_runs_is_none() {
    let state = crate::server::test_util::test_state();
    assert!(recall(&state).is_none());
}

/// The snapshot of a folder without reviewed frames steers by nothing: no recall, no spot.
#[test]
fn a_snapshot_of_a_new_folder_is_neutral() {
    let state = crate::server::test_util::test_state();
    let dir = temp("snapshot");
    let s = snapshot(&state, &dir, &["car".to_string()], &[]);
    assert!(s.recall.is_none());
    assert!(s.spots.is_empty());
    // Held-out steering is on, with no listed day.
    assert!(s.heldout_listed.as_ref().unwrap().is_empty());
    assert_eq!(SPOTS_EVERY, std::time::Duration::from_secs(600));
    assert_eq!(SPOTS_INDEXED_EVERY, std::time::Duration::from_secs(60));
    // Without an index the builder walks (nothing here), with no stamp.
    let (stamp, t) = build(&job_for(&dir, "k", None));
    assert!(stamp.is_none() && t.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

fn job_for(dir: &Path, key: &str, stamp: Option<u64>) -> Job {
    Job {
        key: key.into(),
        stamp,
        dir: dir.to_path_buf(),
        classes: vec!["car".into()],
        hidden: Vec::new(),
    }
}

/// A table of `n` made-up spots of camera `cam` (each a car parked on two days).
fn table(cam: &str, n: usize) -> statics::Table {
    let obs = (0..n).flat_map(|s| {
        (0..12).map(move |i| statics::Obs {
            camera: cam.into(),
            frame: format!("{s}-{i}"),
            day: if i < 6 { "d1" } else { "d2" }.into(),
            scene: "day".into(),
            label: "car".into(),
            bbox: [0.2 * s as f32, 0.0, 0.2 * s as f32 + 0.1, 0.1],
        })
    });
    statics::Table::build(obs)
}

#[test]
fn a_table_is_rebuilt_after_its_interval_or_when_its_rows_changed() {
    let (min, hour) = (Duration::from_secs(60), Duration::from_secs(3600));
    // Never built: due, whatever the stamp.
    assert!(refresh_due(None, None, hour));
    assert!(refresh_due(None, Some(3), hour));
    // Within the interval: never.
    assert!(!refresh_due(Some((None, min)), None, hour));
    assert!(!refresh_due(Some((Some(1), min)), Some(2), hour));
    // No index (a walked folder): after the interval, always (its files may have changed).
    assert!(refresh_due(Some((None, hour)), None, min));
    assert!(refresh_due(Some((None, min)), None, min));
    // With an index: after the interval, only when the rows changed.
    assert!(!refresh_due(Some((Some(1), hour)), Some(1), min));
    assert!(refresh_due(Some((Some(1), hour)), Some(2), min));
    // An index built since a walk (or the other way): a change.
    assert!(refresh_due(Some((None, hour)), Some(1), min));
    assert!(refresh_due(Some((Some(1), hour)), None, min));
}

#[test]
fn the_spot_cache_builds_once_serves_the_last_and_keeps_an_unchanged_table() {
    let cache = SpotCache::new();
    let dir = PathBuf::from("/nowhere");
    let every = Duration::from_secs(3600);
    // Nothing built: empty, and a build is due.
    let (t, due) = cache.get(job_for(&dir, "a", Some(1)), every);
    assert!(t.is_empty());
    let due = due.unwrap();
    // While it runs, a second ask for another folder waits; one for the same is no build.
    assert!(cache.get(job_for(&dir, "b", Some(7)), every).1.is_none());
    assert!(cache.get(job_for(&dir, "a", Some(1)), every).1.is_none());
    // The build of `a`, then the latest asked for (`a` again, which is no new work).
    let built = std::cell::Cell::new(0);
    cache.run(due, &|j| {
        built.set(built.get() + 1);
        (j.stamp, table("cam", if j.key == "a" { 1 } else { 2 }))
    });
    assert_eq!(built.get(), 1, "the queued job was the one just built");
    let first = cache.table_of("a").unwrap();
    assert_eq!(first.len(), 1);
    // The same key: served, nothing due while the rows did not change, nor within `every`.
    let (t, due) = cache.get(job_for(&dir, "a", Some(1)), every);
    assert!(Arc::ptr_eq(&t, &first) && due.is_none());
    assert!(cache.get(job_for(&dir, "a", Some(2)), every).1.is_none());
    // Past `every` the changed rows rebuild, the old table serving meanwhile; the same table
    // again keeps its `Arc` (the index's need cache keys on it).
    let (t, due) = cache.get(job_for(&dir, "a", Some(2)), Duration::ZERO);
    assert!(Arc::ptr_eq(&t, &first));
    // Another key while that build runs: queued, built right after.
    assert!(cache.get(job_for(&dir, "b", Some(9)), every).1.is_none());
    let seen = std::cell::RefCell::new(Vec::new());
    cache.run(due.unwrap(), &|j| {
        seen.borrow_mut().push(j.key.clone());
        (j.stamp, table("cam", if j.key == "a" { 1 } else { 2 }))
    });
    assert_eq!(*seen.borrow(), ["a", "b"]);
    assert!(Arc::ptr_eq(&cache.table_of("a").unwrap(), &first));
    let (t, due) = cache.get(job_for(&dir, "b", Some(9)), every);
    assert_eq!(t.len(), 2);
    assert!(due.is_none());
    // A switch back serves the key's own table, nothing due.
    let (t, due) = cache.get(job_for(&dir, "a", Some(2)), every);
    assert!(Arc::ptr_eq(&t, &first) && due.is_none());
    // A table that changed is a new `Arc`.
    let (_, due) = cache.get(job_for(&dir, "a", Some(3)), Duration::ZERO);
    cache.run(due.unwrap(), &|j| (j.stamp, table("cam", 3)));
    assert_eq!(cache.table_of("a").unwrap().len(), 3);
    // At most SLOTS keys: the oldest goes.
    for k in ["c", "d", "e", "f"] {
        let (_, due) = cache.get(job_for(&dir, k, None), every);
        cache.run(due.unwrap(), &|_| (None, table("cam", 1)));
    }
    assert!(cache.table_of("b").is_none() && cache.table_of("f").is_some());
}

/// A rescan ([`forget_spots`]) makes the folder's tables due without their interval, the old
/// table serving meanwhile; a build it overtook stores its table still due; other folders'
/// tables are left alone; an indexed table waits for its rows to change.
#[test]
fn a_rescan_makes_its_folders_tables_due_and_a_build_it_overtook_stays_due() {
    let cache = SpotCache::new();
    let (dir, other) = (PathBuf::from("/rescanned"), PathBuf::from("/other"));
    let key = |d: &Path| format!("{}\u{1f}car\u{1f}", d.display());
    let job = |d: &Path, stamp: Option<u64>| job_for(d, &key(d), stamp);
    let every = Duration::from_secs(3600);
    for d in [&dir, &other] {
        let (_, due) = cache.get(job(d, None), every);
        cache.run(due.unwrap(), &|j| (j.stamp, table("cam", 1)));
    }
    assert!(cache.get(job(&dir, None), every).1.is_none(), "fresh");
    cache.forget(&dir);
    let (t, due) = cache.get(job(&dir, None), every);
    assert_eq!(t.len(), 1, "the old table serves");
    assert!(
        cache.get(job(&other, None), every).1.is_none(),
        "other folder"
    );
    // A rescan while that build runs: its table is in, and due again.
    cache.run(due.unwrap(), &|j| {
        cache.forget(&dir);
        (j.stamp, table("cam", 2))
    });
    assert_eq!(cache.table_of(&key(&dir)).unwrap().len(), 2);
    let (_, due) = cache.get(job(&dir, None), every);
    cache.run(due.unwrap(), &|j| (j.stamp, table("cam", 2)));
    assert!(cache.get(job(&dir, None), every).1.is_none(), "built after");
    // Indexed: the same rows make the same table; changed rows are due at once.
    let (_, due) = cache.get(job(&dir, Some(5)), Duration::ZERO);
    cache.run(due.unwrap(), &|j| (j.stamp, table("cam", 2)));
    cache.forget(&dir);
    assert!(cache.get(job(&dir, Some(5)), every).1.is_none());
    assert!(cache.get(job(&dir, Some(6)), every).1.is_some());
}

#[test]
fn a_panicking_spot_build_waits_its_interval_and_keeps_the_old_table() {
    let cache = SpotCache::new();
    let dir = PathBuf::from("/nowhere");
    let hour = Duration::from_secs(3600);
    let panics = || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let due = cache.get(job_for(&dir, "a", Some(2)), Duration::ZERO).1;
            cache.run(due.expect("due"), &|_| panic!("a build that fails"));
        }))
        .is_err()
    };
    // A first build that panics: no table, and no new try within the interval.
    assert!(panics());
    let (t, due) = cache.get(job_for(&dir, "a", Some(2)), hour);
    assert!(t.is_empty() && due.is_none(), "no respawn on every request");
    // After it: a try again, which builds.
    let due = cache.get(job_for(&dir, "a", Some(2)), Duration::ZERO).1;
    cache.run(due.expect("due again"), &|j| (j.stamp, table("cam", 1)));
    let good = cache.table_of("a").unwrap();
    assert_eq!(good.len(), 1);
    // A later build that panics keeps the table it had, and waits again.
    assert!(panics());
    let (t, due) = cache.get(job_for(&dir, "a", Some(5)), hour);
    assert!(Arc::ptr_eq(&t, &good) && due.is_none());
    // The stamp kept is the one built, so the changed rows are still due after the interval.
    assert!(
        cache
            .get(job_for(&dir, "a", Some(5)), Duration::ZERO)
            .1
            .is_some()
    );
}

/// A car parked at one place on two days: 12 reviewed frames of camera `lot`, 640x480.
fn parked_folder(dir: &Path) -> Vec<String> {
    use crate::collect::labels::{BoxState, Frame, LabelBox, LabelFile, Source, Status};
    (0..12u32)
        .map(|i| {
            let date = if i < 6 { "2026-10-20" } else { "2026-10-21" };
            let stem = format!("{}T{:02}0000000Z_p{i}", date.replace('-', ""), 1 + i);
            let day = dir.join("day").join("lot").join(date);
            std::fs::create_dir_all(&day).unwrap();
            image::RgbImage::from_pixel(8, 6, image::Rgb([90, 90, 90]))
                .save(day.join(format!("{stem}.jpg")))
                .unwrap();
            let mut r = crate::collect::record::empty_record();
            r.id = stem.clone();
            r.scene = "day".into();
            r.camera = "lot".into();
            r.timestamp = format!("{date}T{:02}:00:00Z", 1 + i);
            r.width = 640;
            r.height = 480;
            std::fs::write(
                day.join(format!("{stem}.json")),
                serde_json::to_vec(&r).unwrap(),
            )
            .unwrap();
            let rel = format!("day/lot/{date}/{stem}.jpg");
            crate::collect::layout::append_review(dir, std::slice::from_ref(&rel)).unwrap();
            let labels = LabelFile {
                status: Status::Reviewed,
                reviewed_at: Some("2026-10-22T00:00:00Z".into()),
                boxes: vec![LabelBox {
                    label: "car".into(),
                    bbox: [64.4, 48.0, 192.0, 144.6],
                    source: Source::Human,
                    state: BoxState::Accepted,
                    ..crate::collect::labels::bulk::test_support::auto_box(
                        "car",
                        0.9,
                        crate::collect::labels::Triage::Review,
                    )
                }],
                ..LabelFile::default()
            };
            let frame = Frame::resolve(dir, &rel).unwrap();
            crate::collect::labels::write(&frame.labels, &labels).unwrap();
            rel
        })
        .collect()
}

/// The service's path without its thread: a walked folder's table, then the index's once it
/// is built (the same table, so the same `Arc`), rebuilt when its rows change.
#[test]
fn the_spot_table_follows_the_index_rows() {
    use crate::collect::labels::{index, queue};
    let dir = temp("rows");
    let rels = parked_folder(&dir);
    let classes = vec!["car".to_string()];
    let cache = SpotCache::new();
    let get = || cache.get_now(job_of(&dir, &classes, &[]), Duration::ZERO, &build);
    // No index: walked, and every ask walks again (the interval is zero here).
    let walked = get();
    assert_eq!(walked.camera("lot").len(), 1, "{walked:?}");
    assert!(Arc::ptr_eq(&get(), &walked), "the same table, the same Arc");
    // An index of the folder: its rows give the same table, under a stamp.
    index::tests::force(&dir);
    let f = queue::Filters {
        wanted: Some((classes.clone(), Vec::new())),
        ..queue::Filters::default()
    };
    assert!(index::answer(&dir, &f, None, None).is_some());
    let stamp = index::rows_version(&dir, Some(&(classes.clone(), Vec::new()))).unwrap();
    assert_eq!(job_of(&dir, &classes, &[]).stamp, Some(stamp));
    let (built, t) = build(&job_of(&dir, &classes, &[]));
    assert_eq!((built, &t), (Some(stamp), &*walked));
    assert!(Arc::ptr_eq(&get(), &walked));
    // A frame reopened with a pending box leaves the spot's evidence (the export's rule).
    for rel in &rels[..4] {
        let frame = crate::collect::labels::Frame::resolve(&dir, rel).unwrap();
        crate::collect::labels::update(&frame.labels, |l| {
            let mut l = l.unwrap();
            if let Some(b) = l.boxes.first_mut() {
                b.state = crate::collect::labels::BoxState::Pending;
            }
            Ok(Some(l))
        })
        .unwrap();
    }
    assert!(index::answer(&dir, &f, None, None).is_some());
    let moved = index::rows_version(&dir, Some(&(classes.clone(), Vec::new()))).unwrap();
    assert_ne!(moved, stamp);
    let after = get();
    assert!(!Arc::ptr_eq(&after, &walked));
    assert!(
        after.camera("lot").is_empty(),
        "8 frames are too few: {after:?}"
    );
    index::tests::unforce(&dir);
    let _ = std::fs::remove_dir_all(&dir);
}

/// N134: a damaged file is read once: repairing it changes its time or length.
#[test]
fn a_damaged_file_is_not_read_again_until_it_changes() {
    let dir = crate::test_dirs::TempDir::new("steer-damaged");
    let path = dir.join("runs.json");
    std::fs::write(&path, b"{ not json").unwrap();
    let (cache, reads) = (Mutex::new(None), Cell::new(0));
    for _ in 0..3 {
        let got = cached(&cache, &path, || {
            reads.set(reads.get() + 1);
            crate::training::task::try_read_records(&path)
        });
        assert!(got.is_none());
    }
    assert_eq!(reads.get(), 1);
    let listed = Mutex::new(None);
    let file = dir.join(crate::collect::labels::heldout::FILE);
    std::fs::write(&file, b"{ not json").unwrap();
    assert!(listed_in(&listed, &dir).is_empty());
    assert_eq!(listed.lock_recover().as_ref().unwrap().key, key_of(&file));
    assert!(key_of(&file).is_some());
}

/// N134: a file this account may not read for a while steers again once it may: getting its rights back
/// changes neither its time nor its length.
#[cfg(unix)]
#[test]
fn a_file_that_could_not_be_read_is_read_again() {
    use std::os::unix::fs::PermissionsExt as _;
    let mode = |path: &Path, mode: u32| {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    };
    let dir = crate::test_dirs::TempDir::new("steer-rights");
    let days = dir.join(crate::collect::labels::heldout::FILE);
    let list = serde_json::json!({"version": 1, "days": [{"camera": "drive", "date": "2026-10-21",
        "added": "2026-11-01T00:00:00Z", "reason": "hash"}]});
    std::fs::write(&days, serde_json::to_vec(&list).unwrap()).unwrap();
    let runs = dir.join("runs.json");
    write(&runs, &[run("a", 40, 4)]);
    let keys = || (key_of(&days), key_of(&runs));
    let before = keys();
    for path in [&days, &runs] {
        mode(path, 0o000);
    }
    if std::fs::read(&days).is_ok() {
        // Running as root: permissions do not stop a read.
        return;
    }
    let (listed, recalled, reads) = (Mutex::new(None), Mutex::new(None), Cell::new(0));
    let recall = || {
        cached(&recalled, &runs, || {
            reads.set(reads.get() + 1);
            crate::training::task::try_read_records(&runs)
        })
    };
    let none = listed_in(&listed, &dir);
    assert!(none.is_empty());
    assert!(
        Arc::ptr_eq(&none, &listed_in(&listed, &dir)),
        "one empty list"
    );
    for _ in 0..2 {
        assert!(recall().is_none());
    }
    assert_eq!(reads.get(), 2, "tried at each ask");
    for path in [&days, &runs] {
        mode(path, 0o644);
    }
    assert_eq!(keys(), before, "nothing but the rights changed");
    assert_eq!(listed_in(&listed, &dir).len(), 1);
    assert!(recall().is_some());
    // Read: kept again.
    assert!(recall().is_some());
    assert_eq!(reads.get(), 3);
}

/// N134: the log tells of a held-out list that cannot be read once, however often it is asked for, and
/// again when it cannot be read after it could.
#[cfg(unix)]
#[test]
fn a_held_out_list_that_cannot_be_read_is_warned_about_once() {
    use std::os::unix::fs::PermissionsExt as _;
    use tracing_subscriber::layer::SubscriberExt as _;
    let dir = crate::test_dirs::TempDir::new("steer-warn");
    let file = dir.join(crate::collect::labels::heldout::FILE);
    let mode = |mode: u32| {
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(mode)).unwrap();
    };
    let write = |dates: &[&str]| {
        let days: Vec<serde_json::Value> = dates
            .iter()
            .map(|d| {
                serde_json::json!({"camera": "drive", "date": d, "added": "2026-11-01T00:00:00Z",
                    "reason": "hash"})
            })
            .collect();
        let list = serde_json::json!({"version": 1, "days": days});
        std::fs::write(&file, serde_json::to_vec(&list).unwrap()).unwrap();
    };
    write(&["2026-10-21"]);
    mode(0o000);
    if std::fs::read(&file).is_ok() {
        // Running as root: permissions do not stop a read.
        return;
    }
    let run = || {
        let cache = Mutex::new(None);
        for dates in [&["2026-10-21"][..], &["2026-10-21", "2026-10-22"]] {
            // Another length each time, so a list that was read is looked at again.
            mode(0o644);
            write(dates);
            mode(0o000);
            for _ in 0..3 {
                assert!(listed_in(&cache, &dir).is_empty());
            }
            mode(0o644);
            assert_eq!(listed_in(&cache, &dir).len(), dates.len());
        }
    };
    // As in `config_store`'s test of the log: met here first, and with two subscribers.
    run();
    let _second = tracing::Dispatch::new(tracing_subscriber::registry());
    let logged = crate::logbuf::LogBuffer::new(100);
    let _here =
        tracing::subscriber::set_default(tracing_subscriber::registry().with(logged.clone()));
    run();
    let told: Vec<String> = logged
        .since(0, None, 100)
        .entries
        .into_iter()
        .map(|e| e.message)
        .filter(|m| m.contains("cannot be read ("))
        .collect();
    assert_eq!(told.len(), 2, "one each time it stops reading: {told:?}");
}
