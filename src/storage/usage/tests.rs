//! Tests of the Storage card's numbers ([`super`]): what counts as safe to clear and what as data, and
//! one measurement shared by several looks.

use super::*;

#[test]
fn cache_titles() {
    assert_eq!(cache_title("openvino-gpu-f16"), "OpenVINO cache (GPU, f16)");
    assert_eq!(cache_title("openvino-cpu-f32"), "OpenVINO cache (CPU, f32)");
    assert!(cache_title("coreml").starts_with("CoreML"));
    assert!(cache_title("tensorrt").starts_with("TensorRT"));
}

#[test]
fn ages_read_as_days() {
    let now = UNIX_EPOCH + Duration::from_secs(100 * 86_400);
    assert_eq!(days_ago(100 * 86_400 - 5, now), "today");
    assert_eq!(days_ago(99 * 86_400 - 5, now), "yesterday");
    assert_eq!(days_ago(88 * 86_400, now), "12 days ago");
    assert_eq!(days_ago(200 * 86_400, now), "today", "a future time");
}

#[test]
fn a_report_counts_only_for_the_folders_it_measured() {
    let settings = |tag: &str| {
        let root = crate::test_dirs::TempDir::new(&format!("usage-{tag}"));
        let mut c = crate::config::Config {
            download_dir: Some(root.to_path_buf()),
            cache_dir: root.join("cache").display().to_string(),
            ..Default::default()
        };
        c.models.clear();
        (root, Settings::for_config(&c))
    };
    let (_ra, a) = settings("a");
    let (_rb, b) = settings("b");
    assert_ne!(key_of(&a), key_of(&b));
    let long = Duration::from_secs(60);
    // Other tests share the process-wide cache: wait for each answer to be complete.
    let (first, running) = current(a.clone(), Vec::new(), long);
    assert!(!running);
    let first = first.unwrap();
    let (other, running) = current(b, Vec::new(), long);
    assert!(!running);
    let other = other.unwrap();
    assert!(!Arc::ptr_eq(&first, &other), "b got a's report");
    // a measures again rather than reusing b's report.
    let (again, _) = current(a, Vec::new(), long);
    assert!(!Arc::ptr_eq(&again.unwrap(), &other));
}

/// A caller that keeps measuring other folders never starves ours: each set of folders keeps
/// its own report (with one shared slot this failed 10 of 10 runs; on Linux CI two tests of
/// this module starved each other that way until their 60 s waits ran out).
#[test]
fn a_look_gets_its_report_while_others_measure() {
    let settings = |tag: &str| {
        let root = crate::test_dirs::TempDir::new(&format!("usage-{tag}"));
        let mut c = crate::config::Config {
            download_dir: Some(root.to_path_buf()),
            cache_dir: root.join("cache").display().to_string(),
            ..Default::default()
        };
        c.models.clear();
        (root, Settings::for_config(&c))
    };
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (_other_root, other) = settings("other");
    let st = stop.clone();
    let t = std::thread::spawn(move || {
        while !st.load(std::sync::atomic::Ordering::SeqCst) {
            let _ = current(other.clone(), Vec::new(), Duration::ZERO);
            std::thread::sleep(Duration::from_millis(1));
        }
    });
    std::thread::sleep(Duration::from_millis(50));
    let (_mine_root, mine) = settings("mine");
    let (r, running) = current(mine, Vec::new(), Duration::from_secs(30));
    stop.store(true, std::sync::atomic::Ordering::SeqCst);
    t.join().unwrap();
    assert!(
        r.is_some() && !running,
        "starved (still running: {running})"
    );
}

/// Audit 2026-11 phase 1: a panic while measuring must not leave the card "measuring" for
/// good; the next look measures again.
#[test]
fn a_panic_while_measuring_lets_the_next_look_measure_again() {
    let root = crate::test_dirs::TempDir::new("usage-panic");
    let mut c = crate::config::Config {
        download_dir: Some(root.to_path_buf()),
        cache_dir: root.join("cache").display().to_string(),
        ..Default::default()
    };
    c.models.clear();
    let s = Settings::for_config(&c);
    *PANIC_FOR.lock().unwrap() = Some(c.data_root());
    // Other tests share the cache and may be measuring their own folders: wait for ours.
    let deadline = Instant::now() + Duration::from_secs(60);
    while !PANICKED.load(std::sync::atomic::Ordering::SeqCst) {
        let (r, _) = current(s.clone(), Vec::new(), Duration::ZERO);
        assert!(r.is_none(), "nothing measured yet");
        assert!(Instant::now() < deadline, "the measurement never started");
        std::thread::sleep(Duration::from_millis(10));
    }
    while CACHE.lock_recover().running {
        assert!(
            Instant::now() < deadline,
            "still running long after the measuring thread panicked"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    *PANIC_FOR.lock().unwrap() = None;
    let (r, running) = current(s, Vec::new(), Duration::from_secs(60));
    assert!(r.is_some() && !running);
}

/// QA-076: a measurement that was running when a Clear forgot the cache stores nothing, so
/// the next look measures again rather than showing the cleared sizes as fresh.
#[test]
fn a_measurement_running_across_a_clear_is_not_kept() {
    let root = crate::test_dirs::TempDir::new("usage-epoch");
    let s = settings_at(&root);
    let (entered_tx, entered) = std::sync::mpsc::channel();
    let (release, release_rx) = std::sync::mpsc::channel();
    let (done_tx, done) = std::sync::mpsc::channel();
    *HOLD_FOR.lock_recover() = Some(Hold {
        root: s.config().data_root(),
        entered: entered_tx,
        release: release_rx,
        done: done_tx,
    });
    // Other tests share the cache and may be measuring their own folders: look until ours
    // starts (and is held before it measures).
    let step = Duration::from_secs(60);
    let deadline = Instant::now() + step;
    loop {
        let _ = current(s.clone(), Vec::new(), Duration::ZERO);
        if entered.recv_timeout(Duration::from_millis(10)).is_ok() {
            break;
        }
        assert!(Instant::now() < deadline, "the measurement never started");
    }
    invalidate();
    release.send(()).unwrap();
    done.recv_timeout(step).expect("the measurement ended");
    let key = key_of(&s);
    assert!(
        CACHE.lock_recover().last.iter().all(|l| l.key != key),
        "a report measured before the Clear was kept"
    );
    // The next look measures again.
    let (r, running) = current(s, Vec::new(), step);
    assert!(r.is_some() && !running);
}

#[test]
fn the_card_splits_safe_from_data() {
    let root = crate::test_dirs::TempDir::unmade("usage");
    let put = |p: &Path, n: usize| {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, vec![0u8; n]).unwrap();
    };
    let mut c = crate::config::Config {
        download_dir: Some(root.to_path_buf()),
        cache_dir: root.join("cache").display().to_string(),
        ..Default::default()
    };
    c.models.clear();
    let s = Settings::for_config(&c);
    put(&root.join("cache/openvino-cpu-f16/blob"), 1000);
    put(&s.models_dir().join("m.onnx"), 300);
    put(&s.models_dir().join(".m.train-staging/x.onnx"), 50);
    let t = s.training_dir();
    put(&t.join("exports/e1/classes.txt"), 10);
    put(&t.join("imports/20261107-1/frames/a.jpg"), 70);
    std::fs::write(
        super::super::busy::marker_of(&t.join("imports/20261107-1")),
        b"1",
    )
    .unwrap();
    let r = measure(&s, &[]);
    let ids = |v: &[Item]| v.iter().map(|i| i.id.clone()).collect::<Vec<_>>();
    assert_eq!(
        ids(&r.safe),
        ["cache:openvino-cpu-f16", "staging", "work"],
        "{r:?}"
    );
    assert!(ids(&r.data).contains(&"export:e1".to_string()));
    let models = r.data.iter().find(|i| i.id == "models").unwrap();
    assert_eq!(
        models.bytes,
        Some(300),
        "staging is counted under safe, not twice"
    );
    let e = r.data.iter().find(|i| i.id == "export:e1").unwrap();
    assert_eq!((e.bytes, e.action), (Some(10), Some("remove")));
    assert!(r.safe.iter().all(|i| i.action == Some("clear")));
    assert!(
        r.data
            .iter()
            .all(|i| i.action.is_none() || i.id.starts_with("export:"))
    );
}

/// QA-079: a review folder inside the dataset folder (or the reverse) keeps its row, noted
/// as included in the other, and its bytes count once in `data_bytes`.
#[test]
fn a_nested_review_folder_is_counted_once() {
    let root = crate::test_dirs::TempDir::unmade("usage-nest");
    let put = |p: &Path, n: usize| {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, vec![0u8; n]).unwrap();
    };
    let mut c = crate::config::Config {
        download_dir: Some(root.to_path_buf()),
        cache_dir: root.join("cache").display().to_string(),
        ..Default::default()
    };
    c.models.clear();
    put(&root.join("ds/day/cam/a.jpg"), 1000);
    put(&root.join("ds/review/day/cam/b.jpg"), 300);
    let total = |r: &Report, id: &str| r.data.iter().find(|i| i.id == id).unwrap().clone();
    for (dir, review, inner, outer_title) in [
        ("ds", "ds/review", "review-folder", "Dataset"),
        ("ds/review", "ds", "dataset", "Folder under review"),
    ] {
        c.collect.dir = Some(root.join(dir));
        c.collect.review_dir = Some(root.join(review));
        let s = Settings::for_config(&c);
        assert_eq!(s.dataset_dirs().len(), 2);
        let r = measure(&s, &[]);
        let outer_id = if inner == "dataset" {
            "review-folder"
        } else {
            "dataset"
        };
        let (inner_row, outer_row) = (total(&r, inner), total(&r, outer_id));
        assert_eq!(
            (outer_row.bytes, inner_row.bytes),
            (Some(1300), Some(300)),
            "{r:?}"
        );
        assert!(
            inner_row
                .note
                .starts_with(&format!("included in {outer_title}")),
            "{}",
            inner_row.note
        );
        assert!(outer_row.note.is_empty(), "{}", outer_row.note);
        let rest: u64 = r
            .data
            .iter()
            .filter(|i| i.id != "dataset" && i.id != "review-folder")
            .filter_map(|i| i.bytes)
            .sum();
        assert_eq!(r.data_bytes, 1300 + rest, "the review folder counts once");
    }
    // Side by side: both count.
    c.collect.dir = Some(root.join("ds/day"));
    c.collect.review_dir = Some(root.join("ds/review"));
    let r = measure(&Settings::for_config(&c), &[]);
    assert!(r.data.iter().all(|i| !i.note.starts_with("included in")));
}

/// Audit 2026-11 phase 2: a crashed review export's scratch folder is safe to clear (in the
/// staging row); one without a marker is the user's to look at, listed with its size.
#[test]
fn export_scratch_rows_split_crashed_from_kept() {
    let root = crate::test_dirs::TempDir::unmade("usage-scratch");
    let put = |p: &Path, n: usize| {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, vec![0u8; n]).unwrap();
    };
    let mut c = crate::config::Config {
        download_dir: Some(root.to_path_buf()),
        cache_dir: String::new(),
        ..Default::default()
    };
    c.models.clear();
    let s = Settings::for_config(&c);
    let ex = s.training_dir().join("exports");
    let id = |i: u128| format!("{i:032x}");
    let crashed = ex.join(format!(".a.building-{}", id(1)));
    let kept = ex.join(format!(".b.building-{}", id(2)));
    put(&crashed.join("export/images/a.jpg"), 40);
    std::fs::write(super::super::busy::marker_of(&crashed), b"1").unwrap();
    put(&kept.join("export/images/a.jpg"), 25);
    put(&ex.join("e1/classes.txt"), 10);
    let r = measure(&s, &[]);
    let staging = r.safe.iter().find(|i| i.id == "staging").unwrap();
    assert_eq!(
        (staging.bytes, staging.title.as_str()),
        (Some(40), "Unfinished review exports")
    );
    assert!(
        staging.note.contains(&*crashed.to_string_lossy()),
        "{}",
        staging.note
    );
    let unfinished = r
        .data
        .iter()
        .find(|i| i.id == "unfinished-exports")
        .unwrap();
    assert_eq!(unfinished.bytes, Some(25));
    assert_eq!(unfinished.action, None, "never removed from the card");
    assert!(unfinished.note.contains(&*kept.to_string_lossy()));
    assert_eq!(
        r.data_bytes,
        r.data.iter().filter_map(|i| i.bytes).sum::<u64>()
    );
}

fn put(p: &Path, n: usize) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, vec![0u8; n]).unwrap();
}

fn settings_at(root: &Path) -> Settings {
    let mut c = crate::config::Config {
        download_dir: Some(root.to_path_buf()),
        cache_dir: root.join("cache").display().to_string(),
        ..Default::default()
    };
    c.models.clear();
    Settings::for_config(&c)
}

/// Audit 2026-11 phase 4: the uv cache is a "safe to clear" row of its own, model export
/// leftovers are counted in the staging row (and not again under Models), and the tools/
/// folders are "your data" rows with their folders as parts, the uv cache and the export
/// work folders in neither.
#[test]
fn tools_rows_and_export_leftovers_are_counted_once() {
    let root = crate::test_dirs::TempDir::unmade("usage-tools");
    let s = settings_at(&root);
    let e = crate::resources::export::Paths::for_config(s.config());
    let t = crate::resources::export::train::TrainPaths::for_config(s.config());
    put(&e.uv_cache.join("wheels-v5/a.whl"), 100);
    put(&e.env.join("lib/x.py"), 20);
    put(&e.python_installs.join("bin/python"), 30);
    put(&t.export.env.join("lib/y.py"), 40);
    put(&t.weights.join("sam3/w.pt"), 50);
    put(&e.work.join("yolo26s/tmp.onnx"), 7);
    let crashed = e.models.join(".yolo26s.export-staging");
    put(&crashed.join("yolo26s.onnx"), 9);
    // Empty: the Models row counts the few bytes of a real marker beside the folder.
    std::fs::write(super::super::busy::marker_of(&crashed), b"").unwrap();
    put(&e.models.join("m.onnx"), 300);
    let r = measure(&s, &[]);
    let uv = r.safe.iter().find(|i| i.id == "uv-cache").unwrap();
    assert_eq!((uv.bytes, uv.action), (Some(100), Some("clear")));
    let staging = r.safe.iter().find(|i| i.id == "staging").unwrap();
    assert_eq!(
        staging.bytes,
        Some(16),
        "the crashed staging and the work folder"
    );
    assert_eq!(staging.title, "Leftover model export folders");
    let models = r.data.iter().find(|i| i.id == "models").unwrap();
    assert_eq!(
        models.bytes,
        Some(300),
        "export staging is counted under safe only"
    );
    let export = r.data.iter().find(|i| i.id == "tools-export").unwrap();
    assert_eq!(
        export.bytes,
        Some(50),
        "env + python, not the uv cache or the work folders"
    );
    assert_eq!(export.action, None);
    assert!(
        export.note.contains("Remove export toolchain"),
        "{}",
        export.note
    );
    assert_eq!(export.parts.len(), 2, "{:?}", export.parts);
    let train = r.data.iter().find(|i| i.id == "tools-train").unwrap();
    assert_eq!((train.bytes, train.action), (Some(90), None));
    assert!(train.note.contains("Remove training environment"));
    assert!(train.parts.iter().all(|p| !p.path.contains("uv-cache")));
    assert_eq!(
        r.safe_bytes,
        r.safe.iter().filter_map(|i| i.bytes).sum::<u64>()
    );
    // The tools rows are rebuilt when needed: counted in `rebuilt_bytes` apart from the
    // data, still in `data_bytes` (its meaning is unchanged); the Models row is data.
    assert!(export.rebuilt && train.rebuilt && !models.rebuilt);
    assert_eq!(r.rebuilt_bytes, 50 + 90);
    assert!(r.data_bytes >= r.rebuilt_bytes + 300);
    let json = serde_json::to_value(&r).unwrap();
    assert_eq!(json["rebuilt_bytes"], 140);
    let row = |id: &str| {
        json["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|i| i["id"] == id)
            .cloned()
            .unwrap()
    };
    assert_eq!(row("tools-train")["rebuilt"], true);
    assert!(row("models").get("rebuilt").is_none(), "false is left out");
    assert!(row("dataset").get("rebuilt").is_none() && row("runs").get("rebuilt").is_none());

    // A running export (its staging held, the export lock held) is no leftover.
    let held = super::super::busy::Busy::hold(&crashed);
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(e.lock_file())
        .unwrap();
    fs4::FileExt::try_lock(&lock).unwrap();
    assert!(export_leftovers(&e).is_empty());
    fs4::FileExt::unlock(&lock).unwrap();
    drop(held);
}

/// Run folders no record names are listed (report only) with their sizes; a recorded run is
/// not.
#[test]
fn run_folders_no_record_names_are_listed() {
    let root = crate::test_dirs::TempDir::unmade("usage-unlisted");
    let s = settings_at(&root);
    let training = s.training_dir();
    put(&training.join("20261101-lost/train.log"), 11);
    put(&training.join("20261101-lost/work/last.pt"), 22);
    put(&training.join("exports/e1/classes.txt"), 1);
    let r = measure(&s, &[]);
    let row = r.data.iter().find(|i| i.id == "unlisted-runs").unwrap();
    assert_eq!((row.bytes, row.action), (Some(33), None));
    assert_eq!(row.parts.len(), 1);
    assert_eq!(row.parts[0].title, "20261101-lost");
    assert!(row.note.contains("train list"), "{}", row.note);
    assert!(unlisted_runs_item(&root.join("nope"), &[], &mut Disk::default()).is_none());
}

/// ONNX Runtime builds this config does not load are listed, report only, and the loaded one
/// is not; `cuda-libs` only while another build loads; the old flat layout's files only
/// when the library is not loaded from there.
#[test]
fn runtimes_this_config_does_not_load_are_listed() {
    let root = crate::test_dirs::TempDir::unmade("usage-ort");
    let ort = root.join("onnxruntime");
    let lib = crate::backend::libs::ort_library_file_name();
    put(&ort.join("cpu").join(lib), 10);
    put(&ort.join("cuda").join(lib), 20);
    put(&ort.join("cuda-libs/libcudart.so.12"), 30);
    let ids = |v: &[Item]| v.iter().map(|i| i.id.clone()).collect::<Vec<_>>();

    // The CPU build loads: CUDA and its libraries are unused.
    let items = runtime_items(&ort, Some(&ort.join("cpu").join(lib)), &mut Disk::default());
    assert_eq!(
        ids(&items),
        ["runtime:onnxruntime-cuda", "runtime:cuda-libs"],
        "{items:?}"
    );
    assert_eq!(items[0].bytes, Some(20));
    assert_eq!(items[1].bytes, Some(30));
    assert!(items.iter().all(|i| i.action.is_none() && i.rebuilt));
    assert!(
        items[0].note.contains("Resources card"),
        "{}",
        items[0].note
    );

    // The CUDA build loads: the CPU one is unused, the CUDA libraries are not.
    let items = runtime_items(
        &ort,
        Some(&ort.join("cuda").join(lib)),
        &mut Disk::default(),
    );
    assert_eq!(ids(&items), ["runtime:onnxruntime-cpu"]);

    // A library of the old flat layout in the root, not loaded: listed with its files.
    put(&ort.join(lib), 5);
    put(&ort.join("flavor.txt"), 4);
    put(&ort.join("active.txt"), 4);
    let items = runtime_items(
        &ort,
        Some(&ort.join("cuda").join(lib)),
        &mut Disk::default(),
    );
    let flat = items
        .iter()
        .find(|i| i.id == "runtime:onnxruntime-flat")
        .unwrap();
    assert_eq!(
        flat.bytes,
        Some(9),
        "the library and flavor.txt, not active.txt"
    );
    // Loaded from the root itself: nothing of the flat layout is listed.
    let items = runtime_items(&ort, Some(&ort.join(lib)), &mut Disk::default());
    assert!(!ids(&items).contains(&"runtime:onnxruntime-flat".to_string()));
}

/// The compiled models of an OpenVINO or TensorRT cache are parts of its row (from
/// [`caches::compiled_entries`]; a hand-built list here), superseded ones first and named in
/// the row's note.
#[test]
fn compiled_entries_are_listed_under_their_cache() {
    assert!(has_compiled_entries("openvino-gpu-f16"));
    assert!(has_compiled_entries("tensorrt"));
    assert!(!has_compiled_entries("coreml"));
    let entries = vec![
        caches::CompiledUse {
            path: PathBuf::from("cache").join("openvino-gpu-f16").join("a"),
            model: Some(PathBuf::from("models").join("yolo.onnx")),
            bytes: 2_000,
            superseded: false,
        },
        caches::CompiledUse {
            path: PathBuf::from("cache").join("openvino-gpu-f16").join("b"),
            model: Some(PathBuf::from("models").join("old.onnx")),
            bytes: 1_000,
            superseded: true,
        },
        caches::CompiledUse {
            path: PathBuf::from("cache").join("openvino-gpu-f16").join("c"),
            model: None,
            bytes: 3_000,
            superseded: false,
        },
    ];
    let parts = compiled_parts(&entries);
    let titles: Vec<&str> = parts.iter().map(|p| p.title.as_str()).collect();
    assert_eq!(
        titles,
        [
            "old.onnx",
            "compiled model (its model file is not recorded)",
            "yolo.onnx"
        ]
    );
    assert!(parts[0].note.starts_with("superseded"), "{}", parts[0].note);
    assert_eq!(parts[0].size, format_size(1_000));
    assert!(parts[2].note.contains("yolo.onnx"));
    let note = superseded_note(&entries);
    assert!(note.contains("1 superseded compiled model(s)"), "{note}");
    assert_eq!(superseded_note(&entries[..1]), "");
    assert!(compiled_parts(&[]).is_empty());
}

/// The card writes a path one way: no verbatim prefix, and on Windows no forward slash.
#[test]
fn paths_are_written_one_way() {
    if cfg!(windows) {
        assert_eq!(path_text(Path::new(r"\\?\D:\data\cache")), r"D:\data\cache");
        assert_eq!(
            path_text(&Path::new("D:/data").join("cache")),
            r"D:\data\cache"
        );
        assert_eq!(
            path_text(Path::new(r"\\?\UNC\nas\share/x")),
            r"\\nas\share\x"
        );
    } else {
        assert_eq!(path_text(Path::new("/srv/data/cache")), "/srv/data/cache");
    }
    let p = Part::new("t", Path::new(r"\\?\C:\x"), 1);
    assert!(!p.path.starts_with(r"\\?\"), "{}", p.path);
}

/// The size of the row `id`; None when it is not known.
fn size_of_row(r: &Report, id: &str) -> Option<u64> {
    row(r, id).bytes
}

fn row<'a>(r: &'a Report, id: &str) -> &'a Item {
    r.data
        .iter()
        .find(|i| i.id == id)
        .unwrap_or_else(|| panic!("no row {id}: {r:?}"))
}

fn link(from: &Path, to: &Path) {
    std::fs::create_dir_all(to.parent().unwrap()).unwrap();
    std::fs::hard_link(from, to).unwrap();
}

/// N83: an exported image is a hard link to the dataset's. It counted in neither row, so exporting
/// a frame made the dataset smaller.
#[test]
fn an_exported_image_counts_with_the_dataset() {
    let root = crate::test_dirs::TempDir::new("usage-shared");
    let mut c = settings_at(&root).config().clone();
    c.collect.dir = Some(root.join("ds"));
    let s = Settings::for_config(&c);
    put(&root.join("ds/day/cam/a.jpg"), 1000);
    put(&root.join("ds/day/cam/b.jpg"), 500);
    let e = s.training_dir().join("exports/e1");
    put(&e.join("classes.txt"), 10);
    let before = measure(&s, &[]);
    assert_eq!(size_of_row(&before, "dataset"), Some(1500));
    // One image in two folders of the export (`images/` and `benchmark/images/`).
    link(
        &root.join("ds/day/cam/a.jpg"),
        &e.join("images/train/a.jpg"),
    );
    link(
        &root.join("ds/day/cam/a.jpg"),
        &e.join("benchmark/images/a.jpg"),
    );
    let r = measure(&s, &[]);
    assert_eq!(size_of_row(&r, "dataset"), Some(1500), "{r:?}");
    assert_eq!(
        size_of_row(&r, "export:e1"),
        Some(10),
        "what Remove frees: the images stay the dataset's"
    );
    assert_eq!(r.data_bytes, before.data_bytes);
    let note = &row(&r, "export:e1").note;
    assert!(
        note.contains(&format!("{} more", format_size(1000))) && note.contains("counted there"),
        "{note}"
    );
}

/// N83: two exports of a frame the dataset has since deleted. Removing one frees nothing, so
/// neither row counts the image, but it is on the disk: in the total, once.
#[test]
fn an_image_only_exports_still_have_is_in_the_total() {
    let root = crate::test_dirs::TempDir::new("usage-exports");
    let s = settings_at(&root);
    let ex = s.training_dir().join("exports");
    put(&ex.join("e1/classes.txt"), 10);
    put(&ex.join("e2/classes.txt"), 10);
    put(&ex.join("e1/images/train/a.jpg"), 1000);
    link(
        &ex.join("e1/images/train/a.jpg"),
        &ex.join("e2/images/train/a.jpg"),
    );
    let r = measure(&s, &[]);
    assert_eq!(size_of_row(&r, "export:e1"), Some(10));
    assert_eq!(size_of_row(&r, "export:e2"), Some(10));
    assert_eq!(r.data_bytes, 1020, "{r:?}");
    let note = &row(&r, "export:e1").note;
    assert!(note.contains("the total counts it once"), "{note}");
}

/// N83: with `training.dir` inside the dataset folder, what is in it counts once, and a crashed
/// job's folder there only as safe to clear.
#[test]
fn a_training_folder_inside_the_dataset_counts_once() {
    let root = crate::test_dirs::TempDir::new("usage-inside");
    let mut c = settings_at(&root).config().clone();
    c.collect.dir = Some(root.join("ds"));
    c.training.dir = Some(root.join("ds/training"));
    let s = Settings::for_config(&c);
    let t = s.training_dir();
    assert!(t.starts_with(root.join("ds")));
    put(&root.join("ds/day/cam/a.jpg"), 1000);
    put(&t.join("exports/e1/classes.txt"), 10);
    put(&t.join("20261101-lost/train.log"), 20);
    put(&t.join("imports/20261107-1/frames/a.jpg"), 70);
    // Empty: the dataset's row counts the marker, which is beside the folder.
    std::fs::write(
        super::super::busy::marker_of(&t.join("imports/20261107-1")),
        b"",
    )
    .unwrap();
    let r = measure(&s, &[]);
    assert_eq!(r.safe_bytes, 70, "{r:?}");
    assert_eq!(size_of_row(&r, "dataset"), Some(1030));
    assert_eq!(size_of_row(&r, "export:e1"), Some(10));
    assert_eq!(size_of_row(&r, "unlisted-runs"), Some(20));
    assert_eq!(r.data_bytes, 1030);
    for id in ["export:e1", "unlisted-runs"] {
        let note = &row(&r, id).note;
        assert!(note.starts_with("included in Dataset folder"), "{note}");
    }
}

/// N83: a chosen folder whose drive is gone has no known size: 0 B reads as an empty dataset. The
/// default folder that was never made is empty.
#[test]
fn a_dataset_folder_whose_drive_is_gone_is_unknown() {
    let root = crate::test_dirs::TempDir::new("usage-gone");
    let mut c = settings_at(&root).config().clone();
    let r = measure(&Settings::for_config(&c), &[]);
    assert_eq!(size_of_row(&r, "dataset"), Some(0));
    c.collect.dir = Some(root.join("drive/ds"));
    c.collect.review_dir = Some(root.join("drive/review"));
    let r = measure(&Settings::for_config(&c), &[]);
    for id in ["dataset", "review-folder"] {
        assert_eq!(size_of_row(&r, id), None, "{id}");
        let i = row(&r, id);
        assert_eq!(i.size, "unknown");
        assert!(i.note.contains("is not available"), "{}", i.note);
        assert!(i.note.contains("not in the total"), "{}", i.note);
        assert!(serde_json::to_value(i).unwrap()["bytes"].is_null());
    }
    assert_eq!(r.data_bytes, 0);
    // Back again: measured.
    put(&root.join("drive/ds/day/cam/a.jpg"), 40);
    let r = measure(&Settings::for_config(&c), &[]);
    assert_eq!(size_of_row(&r, "dataset"), Some(40));
    assert_eq!(size_of_row(&r, "review-folder"), None);
}

/// N83: a package file uv linked into both environments is in the total once, among what is
/// rebuilt: the page shows the total less `rebuilt_bytes` as the user's data.
#[test]
fn a_file_two_environments_share_is_rebuilt_data_once() {
    let root = crate::test_dirs::TempDir::new("usage-envs");
    let s = settings_at(&root);
    let e = crate::resources::export::Paths::for_config(s.config());
    let t = crate::resources::export::train::TrainPaths::for_config(s.config());
    put(&e.env.join("lib/x.py"), 400);
    link(&e.env.join("lib/x.py"), &t.export.env.join("lib/x.py"));
    put(&t.export.env.join("lib/y.py"), 30);
    let r = measure(&s, &[]);
    assert_eq!(size_of_row(&r, "tools-export"), Some(400));
    assert_eq!(size_of_row(&r, "tools-train"), Some(430));
    assert_eq!((r.data_bytes, r.rebuilt_bytes), (430, 430));
}

/// Run folders no record names are one row: a file two of them share is freed with both, and the
/// note says what they share with the dataset, as on the other rows.
#[test]
fn run_folders_no_record_names_count_together() {
    let root = crate::test_dirs::TempDir::new("usage-unlisted-shared");
    let mut c = settings_at(&root).config().clone();
    c.collect.dir = Some(root.join("ds"));
    let s = Settings::for_config(&c);
    let t = s.training_dir();
    let (a, b) = (t.join("20261101-a"), t.join("20261102-b"));
    put(&a.join("train.log"), 1);
    put(&b.join("train.log"), 2);
    put(&a.join("data/copy.jpg"), 300);
    link(&a.join("data/copy.jpg"), &b.join("data/copy.jpg"));
    put(&root.join("ds/day/cam/a.jpg"), 1000);
    link(&root.join("ds/day/cam/a.jpg"), &a.join("data/a.jpg"));
    let r = measure(&s, &[]);
    assert_eq!(size_of_row(&r, "unlisted-runs"), Some(303), "{r:?}");
    let lost = row(&r, "unlisted-runs");
    let parts: Vec<u64> = lost.parts.iter().map(|p| p.bytes).collect();
    assert_eq!(parts, [301, 2], "the parts add up to the row");
    assert!(
        lost.note
            .contains(&format!("{} more is images", format_size(1000))),
        "{}",
        lost.note
    );
    assert_eq!(r.data_bytes, 1303);
}

/// The Config page saves a folder in the data folder with its full path. Not made yet, or deleted by
/// hand, it is empty: no drive is missing. The training folder's row says what the Train area says
/// ([`crate::training::folder_problem`]): only the default one is made with the folders above it.
#[test]
fn a_full_path_in_the_data_folder_that_was_never_made_is_empty() {
    let root = crate::test_dirs::TempDir::new("usage-never-made");
    let mut c = settings_at(&root).config().clone();
    c.training.dir = Some(root.join("a/b/training"));
    c.models_dir = root.join("a/b/models");
    let s = Settings::for_config(&c);
    let r = measure(&s, &[]);
    assert_eq!(
        size_of_row(&r, "models"),
        Some(0),
        "{}",
        row(&r, "models").note
    );
    assert_eq!(size_of_row(&r, "runs"), None);
    let why = crate::training::folder_problem(&c).unwrap();
    assert!(
        row(&r, "runs").note.contains(&why),
        "{}",
        row(&r, "runs").note
    );
    for dir in [None, Some(root.join("my-runs"))] {
        c.training.dir = dir;
        let r = measure(&Settings::for_config(&c), &[]);
        assert_eq!(size_of_row(&r, "runs"), Some(0), "{}", row(&r, "runs").note);
    }
    put(&root.join("a/b/models/m.onnx"), 7);
    assert_eq!(size_of_row(&measure(&s, &[]), "models"), Some(7));
    std::fs::remove_dir_all(root.join("a")).unwrap();
    assert_eq!(size_of_row(&measure(&s, &[]), "models"), Some(0));
    // Written as if it were in the data folder, and beside it.
    c.models_dir = root.join("../usage-never-made-gone/models");
    let r = measure(&Settings::for_config(&c), &[]);
    assert_eq!(size_of_row(&r, "models"), None);
}

/// A run folder that is gone has no resolved path. It took the note from the whole row where the
/// data folder is reached through a link (on Windows everywhere: a resolved path starts with `\\?\`).
#[test]
fn a_deleted_run_folder_does_not_hide_where_the_runs_are() {
    let root = crate::test_dirs::TempDir::new("usage-run-gone");
    std::fs::create_dir_all(root.join("data")).unwrap();
    let data = root.join("link");
    crate::test_dirs::link_dir(&root.join("data"), &data);
    let mut c = settings_at(&data).config().clone();
    c.collect.dir = Some(data.join("ds"));
    c.training.dir = Some(data.join("ds/training"));
    let recipe =
        crate::training::TrainRecipe::new(crate::resources::catalog::TrainFamily::Yolo26, "n")
            .unwrap();
    let run = |id: &str| -> RunRecord {
        serde_json::from_value(serde_json::json!({
            "id": id, "name": "my-model", "created": "",
            "request": {"recipe": recipe, "datasets": []},
            "device": "mps", "state": "done", "stage": null, "step": 8, "steps": 8,
            "percent": 100, "detail": "", "run_dir": data.join("ds/training").join(id)
        }))
        .unwrap()
    };
    put(&data.join("ds/training/r1/train.log"), 5);
    let r = measure(&Settings::for_config(&c), &[run("r1"), run("r2")]);
    assert_eq!(size_of_row(&r, "runs"), Some(5));
    let note = &row(&r, "runs").note;
    assert!(note.starts_with("included in Dataset folder"), "{note}");
}

/// A chosen training or models folder whose drive is gone is not empty either.
#[test]
fn a_training_or_models_folder_whose_drive_is_gone_is_unknown() {
    let root = crate::test_dirs::TempDir::new("usage-gone-dirs");
    let mut c = settings_at(&root).config().clone();
    // Not made yet, in the data folder.
    c.training.dir = Some("new-training".into());
    c.models_dir = "new/models".into();
    let r = measure(&Settings::for_config(&c), &[]);
    for id in ["runs", "models"] {
        assert_eq!(size_of_row(&r, id), Some(0), "{id}");
    }
    let elsewhere = crate::test_dirs::TempDir::new("usage-gone-drive");
    c.training.dir = Some(elsewhere.join("drive/training"));
    c.models_dir = elsewhere.join("drive/models");
    let r = measure(&Settings::for_config(&c), &[]);
    for (id, what) in [
        ("runs", "The training folder"),
        ("models", "The models folder"),
    ] {
        assert_eq!(size_of_row(&r, id), None, "{id}");
        assert!(row(&r, id).note.starts_with(what), "{}", row(&r, id).note);
    }
    put(&elsewhere.join("drive/training/20261101-a/train.log"), 5);
    put(&elsewhere.join("drive/models/m.onnx"), 7);
    let r = measure(&Settings::for_config(&c), &[]);
    assert_eq!(size_of_row(&r, "unlisted-runs"), Some(5));
    assert_eq!(size_of_row(&r, "models"), Some(7));
}

/// N149: the row says that run folders can go only when every record of `runs.json` is known.
#[test]
fn run_folders_are_kept_while_records_are_unknown() {
    let root = crate::test_dirs::TempDir::new("usage-unlisted-unknown");
    let s = settings_at(&root);
    let run = s.training_dir().join("20261101-a");
    put(&run.join("train.log"), 11);
    let store = s.training_dir().join("runs.json");
    let file = store.display().to_string();
    let unknown = |what: &str, why: &str| {
        let r = measure(&s, &[]);
        let it = row(&r, "unlisted-runs");
        assert_eq!(it.bytes, Some(11), "{what}");
        assert_eq!(it.title, "Run folders without a known record", "{what}");
        assert!(it.note.contains(why), "{what}: {}", it.note);
        assert!(it.note.contains("Keep them"), "{what}: {}", it.note);
        for wrong in ["do not need", "lost"] {
            assert!(!it.note.contains(wrong), "{what}: {}", it.note);
        }
    };
    unknown("no file", &format!("{file} is not there"));
    std::fs::write(&store, "[{\"id\":").unwrap();
    unknown("damaged", &format!("{file} is damaged"));
    // The queue shown did not read it at its start; it can be read now, and names the folder.
    let named = serde_json::json!([{
        "id": "20261101-a", "name": "mine", "created": "", "state": "done", "stage": null,
        "step": 8, "steps": 8, "percent": 100, "detail": "", "device": "cuda", "run_dir": run,
        "request": {
            "recipe": crate::training::recipe::TrainRecipe::new(
                crate::resources::catalog::TrainFamily::Yolo26, "n").unwrap(),
            "datasets": []
        }
    }]);
    std::fs::write(&store, named.to_string()).unwrap();
    unknown("not in the queue", &format!("{file} names some of them"));
    let aside = store.with_file_name("runs.json.corrupt-20261102-030405");
    std::fs::write(&store, "[]").unwrap();
    std::fs::write(&aside, "[{").unwrap();
    unknown("set aside", &aside.display().to_string());

    std::fs::remove_file(&aside).unwrap();
    let training = crate::storage::Busy::hold(&run);
    unknown(
        "in training",
        &format!("a training is using {}", run.display()),
    );
    drop(training);
    let r = measure(&s, &[]);
    let it = row(&r, "unlisted-runs");
    assert_eq!(it.title, "Run folders no record names");
    for part in ["was not saved", "you removed", "only what you do not need"] {
        assert!(it.note.contains(part), "{}", it.note);
    }
}
