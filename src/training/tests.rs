//! Tests of the training area's shared rules ([`super`]): the training folder, planning a run and
//! its preview, the measured peaks, the loader workers and the held-out days.

use super::*;
use crate::backend::detect::{HardwareInfo, apple_gpu};
use crate::resources::catalog::TrainFamily;
use crate::resources::export::train::TrainPaths;

/// A chosen folder that could not be made is missing for the queue and the pages alike; the
/// default one may still be made.
#[test]
fn a_folder_that_could_not_be_made_is_missing_from_then_on() {
    let root = crate::test_dirs::TempDir::new("not-made");
    let (chosen, default) = (root.join("runs"), root.join("training"));
    let problem = |dir: &Path| folder_problem_at(dir, Some(&root));
    assert_eq!(problem(&chosen), None, "new, in a folder that is there");
    let why = folder_not_made(&chosen, Some(&root)).unwrap();
    assert!(
        why.starts_with("The training folder is not available: "),
        "{why}"
    );
    assert_eq!(problem(&chosen), Some(why));
    assert_eq!(folder_not_made(&default, Some(&root)), None);
    std::fs::create_dir(&chosen).unwrap();
    assert_eq!(problem(&chosen), None);
}

fn mac() -> Capability {
    capability::capability(
        &HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]),
        Some(16.0),
    )
}

/// A run record of `recipe` on `device` whose epochs peaked at `mem_gb`.
fn record(created: &str, recipe: &TrainRecipe, device: &str, mem_gb: &[f64]) -> service::RunRecord {
    let history: Vec<serde_json::Value> = mem_gb
        .iter()
        .enumerate()
        .map(|(i, g)| serde_json::json!({"epoch": i + 1, "elapsed_s": 1.0, "metrics": {"mem_gb": g}}))
        .collect();
    serde_json::from_value(serde_json::json!({
        "id": created, "name": "x", "created": created,
        "request": {"recipe": recipe, "datasets": []},
        "device": device, "state": "done", "stage": null, "step": 8, "steps": 8, "percent": 100,
        "detail": "", "progress": {"history": history}, "run_dir": "/tmp/x"
    }))
    .unwrap()
}

#[test]
fn measured_peaks_replace_the_table_batch() {
    let mut cap = mac();
    let accel = cap.accelerator.clone().unwrap();
    let dev = accel.describe();
    let size = |c: &Capability| {
        c.family(TrainFamily::Rfdetr)
            .unwrap()
            .sizes
            .iter()
            .find(|s| s.size == "nano")
            .unwrap()
            .clone()
    };
    assert_eq!(size(&cap).suggested_batch, Some(4));
    assert!(!size(&cap).measured);
    let mut r = TrainRecipe::new(TrainFamily::Rfdetr, "nano").unwrap();
    r.batch = 4;
    let mut other = r.clone();
    other.imgsz = 448;
    let runs = vec![
        // Newest of the matching ones wins: 3 GB at batch 4 -> 16.
        record("2026-10-27T10:00:00Z", &r, &dev, &[2.0, 3.0]),
        record("2026-10-26T10:00:00Z", &r, &dev, &[7.0]),
        // Other input size, other GPU, no memory reported: ignored.
        record("2026-10-28T10:00:00Z", &other, &dev, &[0.5]),
        record("2026-10-28T11:00:00Z", &r, "NVIDIA X (cuda:0)", &[0.5]),
        record("2026-10-28T12:00:00Z", &r, &dev, &[]),
    ];
    let peaks = measured_peaks(&runs, &accel);
    assert_eq!(peaks.len(), 4);
    assert_eq!(peaks[0].peak_mb, 7.0 * 1024.0);
    assert!(peaks[0].multi_scale);
    cap.apply_measured(&peaks);
    let s = size(&cap);
    assert!(s.measured);
    assert_eq!(s.suggested_batch, Some(16));
    // Without runs the table stays.
    let mut cap = mac();
    cap.apply_measured(&[]);
    assert!(!size(&cap).measured);
}

/// An 8 GB card that peaked at 7600 MB with 8 images: they stay the suggestion after a training that
/// ended with them. One that ran out of memory after a few epochs suggests the 4 that keep 10% free,
/// also once Retry export has made it a finished run.
#[test]
fn a_batch_that_ran_out_of_memory_is_not_suggested_again() {
    use crate::backend::detect::{ComputeCapability, CudaInfo, GpuAdapter, GpuVendor};
    use service::RunState;
    let gpu = GpuAdapter {
        vendor: GpuVendor::Nvidia,
        name: "RTX 2080".into(),
        vram_mb: 8192,
        index: 0,
        discrete: true,
        cuda: Some(CudaInfo {
            ordinal: 0,
            compute_capability: ComputeCapability::new(7, 5),
        }),
    };
    let hw = HardwareInfo::new("linux", "x86_64", vec![gpu]).with_cuda_driver(12, 6);
    let mut recipe = TrainRecipe::new(TrainFamily::Rfdetr, "nano").unwrap();
    recipe.batch = 8;
    recipe.multi_scale = recipe::MultiScale::On;
    let suggested = |state: RunState, training_ended: bool| {
        let mut cap = capability::capability(&hw, None);
        let accel = cap.accelerator.clone().unwrap();
        let peak = [7600.0 / 1024.0; 4];
        let mut r = record("2026-12-26T10:00:00Z", &recipe, &accel.describe(), &peak);
        r.state = state;
        r.progress.as_mut().unwrap().phase = training_ended.then(|| "export".into());
        cap.apply_measured(&measured_peaks(&[r], &accel));
        let nano = &cap.family(TrainFamily::Rfdetr).unwrap().sizes[0];
        assert_eq!((nano.size, nano.measured), ("nano", true));
        nano.suggested_batch
    };
    assert_eq!(suggested(RunState::Done, true), Some(8));
    assert_eq!(suggested(RunState::Failed, false), Some(4));
    assert_eq!(suggested(RunState::Failed, true), Some(4), "failed export");
    assert_eq!(suggested(RunState::Done, false), Some(4), "retried export");
}

fn request(family: TrainFamily, size: &str) -> TrainRequest {
    TrainRequest {
        recipe: TrainRecipe {
            epochs: 1,
            patience: 0,
            ..TrainRecipe::new(family, size).unwrap()
        },
        datasets: vec!["exports/a".into()],
        include_public: false,
        scene: dataset::SceneFilter::NIGHT_IR,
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
    }
}

/// A review export of `n` frames per camera / day (flat names: scene, camera, date), every
/// fourth one empty, one raccoon per IR group.
fn tiny_export(dir: &Path) {
    std::fs::create_dir_all(dir.join("images")).unwrap();
    std::fs::create_dir_all(dir.join("labels")).unwrap();
    std::fs::write(dir.join("classes.txt"), "person\nraccoon\n").unwrap();
    for cam in ["a", "b", "c"] {
        for (scene, date, n) in [("day", "2026-10-01", 9), ("ir", "2026-10-02", 3)] {
            for i in 0..n {
                let stem = format!("{scene}.{cam}.{date}.f{i}");
                std::fs::write(dir.join("images").join(format!("{stem}.jpg")), b"x").unwrap();
                let label = match (scene, i % 4) {
                    (_, 3) => "",
                    ("ir", 0) => "1 0.5 0.5 0.2 0.2\n",
                    _ => "0 0.5 0.5 0.2 0.4\n",
                };
                std::fs::write(dir.join("labels").join(format!("{stem}.txt")), label).unwrap();
            }
        }
    }
}

#[test]
fn preview_plan_is_the_jobs_plan() {
    let root = std::env::temp_dir().join(format!("bop-preview-{}", uuid::Uuid::new_v4()));
    tiny_export(&root.join("exports").join("a"));
    let c = Config {
        download_dir: Some(root.clone()),
        ..Config::default()
    };
    let mut req = request(TrainFamily::Yolo26, "n");
    req.scene = dataset::SceneFilter::ALL_SCENES;
    req.balance = dataset::Balance {
        axes: dataset::Balance::parse_axes("class,scene").unwrap(),
        cap_dominant: Some(3.0),
        ..dataset::Balance::default()
    };
    let preview = preview_plan(&c, &req).unwrap();
    assert!(preview.balance.is_some());
    // What the job's dataset stage plans: its sources and options.
    let j = plan_job(&c, req.clone(), &mac(), None).unwrap();
    assert_eq!(j.options.balance, req.balance);
    assert_eq!(j.options, options_for(&c, &req).unwrap());
    let sources = job::read_sources(&j.request.datasets, None).unwrap();
    let job_plan =
        preflight::planned(&sources, &job::request_options(&j.options, &j.request)).unwrap();
    assert_eq!(preview, job_plan);
    // A repeat with another training seed: the same frames.
    let mut seeded = req.clone();
    seeded.train_seed = Some(2);
    assert_eq!(
        options_for(&c, &seeded).unwrap(),
        options_for(&c, &req).unwrap()
    );
    assert_eq!(preview_plan(&c, &seeded).unwrap(), preview);
    // training.datasets when the request names none.
    let mut cfg = c.clone();
    cfg.training.datasets = vec!["exports/a".into()];
    let mut bare = req.clone();
    bare.datasets.clear();
    assert_eq!(preview_plan(&cfg, &bare).unwrap(), preview);
    // The public subset, not downloaded: left out and said first.
    let mut public = req.clone();
    public.include_public = true;
    let p = preview_plan(&c, &public).unwrap();
    assert!(p.warnings[0].contains("not downloaded"), "{:?}", p.warnings);
    assert_eq!(p.train, preview.train);
    // Nothing was written.
    assert!(!training_dir(&c).exists());
    // A bad balance or no dataset: refused.
    let mut bad = req.clone();
    bad.balance.max_repeat = 0;
    assert!(preview_plan(&c, &bad).is_err());
    assert!(plan_job(&c, bad, &mac(), None).is_err());
    let e = preview_plan(&c, &bare).unwrap_err().to_string();
    assert!(e.contains("no dataset"), "{e}");
    let _ = std::fs::remove_dir_all(&root);
}

const GB: u64 = 1 << 30;

fn gb(v: f64) -> u64 {
    (v * GB as f64) as u64
}

/// A commit reading with `growable_gb` of paging file growth and `ram_gb` of RAM available.
fn mem(limit_gb: f64, free_gb: f64, growable_gb: f64, ram_gb: Option<f64>) -> Option<WorkerMemory> {
    Some(WorkerMemory {
        commit: Commit {
            limit: gb(limit_gb),
            available: gb(free_gb),
        },
        growable: gb(growable_gb),
        ram_available: ram_gb.map(gb),
    })
}

/// A fixed paging file, RAM not read: the commit bound alone.
fn commit(limit_gb: f64, free_gb: f64) -> Option<WorkerMemory> {
    mem(limit_gb, free_gb, 0.0, None)
}

/// Fixed paging files. The reserve went from 6 to the measured 8 GB, so every free commit
/// below moved up by 2 GB to keep its result (10.0 now gives 0 where it gave 1).
#[test]
fn workers_follow_the_cores_and_on_windows_the_free_commit() {
    let rf = worker_loaders(catalog::Trainer::RfDetr);
    let w = |os, cpus, c, loaders| workers_for(os, cpus, c, loaders).workers;
    // This box: 6 cores, 2 GB of commit free -> none (load in the training process).
    assert_eq!(w("windows", 6, commit(21.3, 2.0), rf), 0);
    // Train + val loaders: (10.8 - 8) / (2 x 1.37 GiB) = 1; (13.5 - 8) / 2.73 = 2.
    assert_eq!(w("windows", 6, commit(32.0, 10.0), 2), 0);
    assert_eq!(w("windows", 6, commit(32.0, 10.8), 2), 1);
    assert_eq!(w("windows", 6, commit(32.0, 13.4), 2), 1);
    assert_eq!(w("windows", 6, commit(32.0, 13.5), 2), 2);
    // Plenty free: the cores rule.
    assert_eq!(w("windows", 6, commit(64.0, 60.0), rf), 5);
    // Ultralytics' validation loader doubles the count: 3 processes per worker.
    assert_eq!(worker_loaders(catalog::Trainer::Ultralytics), 3);
    assert_eq!(w("windows", 16, commit(32.0, 13.0), 3), 1);
    assert_eq!(w("windows", 16, commit(32.0, 16.0), 3), 1);
    assert_eq!(w("windows", 16, commit(32.0, 16.5), 3), 2);
    assert_eq!(worker_loaders(catalog::Trainer::Transformers), 2);
    // Exactly at the reserve, or below it: none.
    assert_eq!(w("windows", 6, commit(10.0, 8.0), rf), 0);
    assert_eq!(w("windows", 6, commit(8.0, 0.5), rf), 0);
    // No commit reading: the cores rule (all but one, 1..=8).
    assert_eq!(w("windows", 6, None, rf), 5);
    assert_eq!(w("windows", 1, None, rf), 1);
    assert_eq!(w("windows", 64, None, rf), MAX_AUTO_WORKERS);
    // Linux overcommits: the commit is not a limit there; macOS never spawns workers.
    assert_eq!(w("linux", 6, commit(8.0, 0.5), rf), 5);
    assert_eq!(w("macos", 8, None, rf), 0);
    assert_eq!(w("macos", 8, commit(8.0, 8.0), rf), 0);
    // The log line.
    let c = workers_for("windows", 6, commit(21.3, 5.1), rf);
    assert_eq!(
        c.describe(),
        "memory: commit 21.3 GB limit, 5.1 GB free -> 0 data loader workers (cores allow 5, \
             commit 0)"
    );
    let c = workers_for("windows", 6, commit(21.3, 10.8), rf);
    assert_eq!(c.workers, 1);
    assert!(
        c.describe().contains("-> 1 data loader worker (cores"),
        "{}",
        c.describe()
    );
    assert_eq!(
        workers_for("linux", 6, commit(1.0, 1.0), rf).describe(),
        "data loader workers: 5 (cores allow 5)"
    );
}

/// The measured box (GTX 1070 Ti, i5-8600K: 6 cores, 15.9 GB RAM, `c:\pagefile.sys 2935
/// 24576`, 19 GB free on C:): commit 23.3 GB limit, 5.4 GB free, 7.6 GB RAM available before a
/// run. 2 workers trained 32% faster than none; 4 were no faster and ran out of memory. The
/// main case gives C: 31 GB free, so the paging file's growth is not capped below 15 GB.
#[test]
fn a_growable_paging_file_allows_workers_and_the_ram_caps_them() {
    use crate::backend::memory::{growable_bytes, parse_paging_files, volume_root};
    let rf = worker_loaders(catalog::Trainer::RfDetr);
    let ram = gb(15.9);
    let files = parse_paging_files(&[r"c:\pagefile.sys 2935 24576".to_string()]);
    let grow = |limit: u64, disk_free: u64| {
        growable_bytes(
            &files,
            limit,
            ram,
            |f| volume_root(f, &[], Some("C:")),
            |root| (root == r"C:\").then_some(disk_free),
        )
    };
    // 24 GB max less 7.4 GB now = 16.6, but 31 GB free on C: keeps 16: 15.
    let growable = grow(gb(23.3), gb(31.0));
    assert_eq!(growable, 15 * GB);
    // With the 19 GB C: had when measured, the 16 GB kept leaves 3 GB of growth: no worker
    // (commit (5.4 + 3 - 8) / 2.8 < 1), which keeps the recordings' drive from filling.
    let tight = WorkerMemory {
        commit: Commit {
            limit: gb(23.3),
            available: gb(5.4),
        },
        growable: grow(gb(23.3), gb(19.0)),
        ram_available: Some(gb(7.6)),
    };
    assert_eq!(tight.growable, 3 * GB);
    assert_eq!(workers_for("windows", 6, Some(tight), rf).workers, 0);
    let measured = WorkerMemory {
        commit: Commit {
            limit: gb(23.3),
            available: gb(5.4),
        },
        growable,
        ram_available: Some(gb(7.6)),
    };
    let c = workers_for("windows", 6, Some(measured), rf);
    // Commit: (5.4 + 15 - 8) / 2.73 = 4; RAM: (7.6 - 2.6 - 2) / (2 x 0.75) = 2, exactly.
    assert_eq!(
        (c.workers, c.by_cores, c.by_commit, c.by_ram),
        (2, 5, Some(4), Some(2))
    );
    assert_eq!(
        c.describe(),
        "memory: commit 23.3 GB limit (can grow to 38.3 GB), 5.4 GB free, RAM 7.6 GB free -> \
             2 data loader workers (cores allow 5, commit 4, RAM 2)"
    );
    // A fixed file (the free commit only, as before) gives this box none.
    let fixed = mem(23.3, 5.4, 0.0, Some(7.6));
    assert_eq!(workers_for("windows", 6, fixed, rf).workers, 0);
    // Without the RAM reading the growable file alone allows the 4 that ran out of memory.
    let no_ram = mem(23.3, 5.4, 15.0, None);
    assert_eq!(workers_for("windows", 6, no_ram, rf).workers, 4);
    // The RAM bound: 4 workers need 10.6 GB available, 1 needs 6.1.
    let by_ram = |ram_gb| workers_for("windows", 6, mem(64.0, 60.0, 0.0, Some(ram_gb)), rf);
    assert_eq!(by_ram(7.5).workers, 1);
    assert_eq!(by_ram(9.0).workers, 2);
    assert_eq!(by_ram(10.7).workers, 4);
    assert_eq!(by_ram(6.0).workers, 0);
    assert_eq!(by_ram(4.0).workers, 0);
    assert_eq!(by_ram(1.0).workers, 0);
    assert_eq!(by_ram(64.0).workers, 5, "the cores still cap");
    // Ultralytics: 3 worker processes per worker.
    let ul = worker_loaders(catalog::Trainer::Ultralytics);
    assert_eq!(
        workers_for("windows", 6, mem(64.0, 60.0, 0.0, Some(9.2)), ul).workers,
        2
    );
    // A full disk: no growth, so the free commit alone (none here).
    assert_eq!(grow(gb(23.3), gb(3.0)), 0);
    let full = Some(WorkerMemory {
        growable: grow(gb(23.3), gb(3.0)),
        ..measured
    });
    assert_eq!(workers_for("windows", 6, full, rf).workers, 0);
    // The file at its maximum: no growth either.
    assert_eq!(grow(gb(15.9 + 25.0), gb(100.0)), 0);
    // Elsewhere neither bound applies (Linux forks, macOS uses none).
    assert_eq!(workers_for("linux", 6, Some(measured), rf).workers, 5);
    assert_eq!(workers_for("linux", 6, Some(measured), rf).by_ram, None);
    assert_eq!(workers_for("macos", 6, Some(measured), rf).workers, 0);
}

/// This machine's reading (shown with `--nocapture`): every bound present on Windows only,
/// and the choice is their minimum.
#[test]
fn workers_now_reads_every_bound_on_windows() {
    let c = workers_now(catalog::Trainer::RfDetr);
    println!("{}", c.describe());
    let windows = cfg!(windows);
    assert_eq!(c.commit.is_some(), windows, "{c:?}");
    assert_eq!(c.by_commit.is_some(), windows, "{c:?}");
    assert_eq!(c.by_ram.is_some(), windows, "{c:?}");
    let min = [Some(c.by_cores), c.by_commit, c.by_ram]
        .into_iter()
        .flatten()
        .min();
    assert_eq!(Some(c.workers), min, "{c:?}");
}

#[test]
fn requests_without_balance_read_as_off() {
    let req = request(TrainFamily::Yolo26, "n");
    let mut v = serde_json::to_value(&req).unwrap();
    assert!(v.get("balance").is_none(), "off is not written: {v}");
    v.as_object_mut().unwrap().remove("balance");
    let old: TrainRequest = serde_json::from_value(v).unwrap();
    assert!(old.balance.is_off());
    assert_eq!(old, req);
    let mut on = req.clone();
    on.balance.axes = dataset::Balance::parse_axes("camera-day").unwrap();
    let text = serde_json::to_string(&on).unwrap();
    assert!(
        text.contains(r#""balance":{"axes":["camera-day"]"#),
        "{text}"
    );
    assert_eq!(serde_json::from_str::<TrainRequest>(&text).unwrap(), on);
}

#[test]
fn plan_job_names_and_places_the_run() {
    let c = Config {
        download_dir: Some("/data".into()),
        ..Config::default()
    };
    let j = plan_job(&c, request(TrainFamily::Yolo26, "n"), &mac(), None).unwrap();
    assert!(j.name.starts_with("night-yolo26n-"), "{}", j.name);
    // The data root as the config resolves it ("/data" is "D:/data" on Windows).
    let root = c.data_root();
    assert_eq!(j.request.datasets, [root.join("exports").join("a")]);
    assert!(
        j.run_dir.starts_with(root.join("training")),
        "{}",
        j.run_dir.display()
    );
    assert_eq!(j.accelerator.device_arg(), "mps");
    assert_eq!(j.options.negative_share, c.training.negative_share);
    // Workers: sized when training starts, unless training.workers forces a count.
    assert_eq!(j.workers, job::Workers::Auto);
    let mut forced = c.clone();
    forced.training.workers = Some(0);
    let j0 = plan_job(&forced, request(TrainFamily::Yolo26, "n"), &mac(), None).unwrap();
    assert_eq!(j0.workers, job::Workers::Fixed(0));
    let named = plan_job(
        &c,
        request(TrainFamily::Rfdetr, "nano"),
        &mac(),
        Some("raccoon-v1".into()),
    )
    .unwrap();
    assert_eq!(named.name, "raccoon-v1");
}

#[test]
fn plan_job_resolves_the_install_folder() {
    let c = Config {
        download_dir: Some("/data".into()),
        ..Config::default()
    };
    let root = c.data_root();
    let models = TrainPaths::for_config(&c).export.models;
    // Default: the models folder.
    let j = plan_job(&c, request(TrainFamily::Yolo26, "n"), &mac(), None).unwrap();
    assert_eq!(j.request.install_dir, None);
    assert_eq!(j.install_dir(), models.as_path());
    // Relative: under the data root; absolute as given.
    let mut r = request(TrainFamily::Yolo26, "n");
    r.install_dir = Some("custom/models".into());
    let j = plan_job(&c, r, &mac(), None).unwrap();
    assert_eq!(j.install_dir(), root.join("custom").join("models"));
    let abs = std::env::temp_dir().join("bop-install-elsewhere");
    let mut r = request(TrainFamily::Yolo26, "n");
    r.install_dir = Some(abs.clone());
    assert_eq!(plan_job(&c, r, &mac(), None).unwrap().install_dir(), abs);
    // The models folder itself or an empty path: the default.
    for d in [models.clone(), PathBuf::new()] {
        let mut r = request(TrainFamily::Yolo26, "n");
        r.install_dir = Some(d);
        assert_eq!(
            plan_job(&c, r, &mac(), None).unwrap().request.install_dir,
            None
        );
    }
    // An existing model of that name in the chosen folder is refused; a file is no folder.
    let dir = std::env::temp_dir().join(format!("bop-install-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("taken.onnx"), b"x").unwrap();
    let mut r = request(TrainFamily::Yolo26, "n");
    r.install_dir = Some(dir.clone());
    let e = plan_job(&c, r, &mac(), Some("taken".into())).unwrap_err();
    assert!(e.to_string().contains("taken.onnx already exists"), "{e}");
    let mut r = request(TrainFamily::Yolo26, "n");
    r.install_dir = Some(dir.join("taken.onnx"));
    let e = plan_job(&c, r, &mac(), None).unwrap_err();
    assert!(e.to_string().contains("is not a folder"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// N125: a file under any name of the model refuses the name when the run is planned, before any GPU
/// time. A missing drive of the install folder does too, and one seen here is known when the run's turn
/// comes.
#[test]
fn plan_job_asks_for_what_the_install_would_meet() {
    let t = crate::test_dirs::TempDir::new("plan-install");
    let (data, drive) = (t.join("data"), t.join("drive"));
    std::fs::create_dir(&data).unwrap();
    let c = Config {
        download_dir: Some(data),
        ..Config::default()
    };
    let into = drive.join("models");
    let plan = |name: &str| {
        let mut r = request(TrainFamily::Yolo26, "n");
        r.install_dir = Some(into.clone());
        plan_job(&c, r, &mac(), Some(name.into())).map_err(|e| format!("{e:#}"))
    };
    let gone = "The folder to install the model in is not available: ";
    assert!(plan("free").unwrap_err().contains(gone));
    std::fs::create_dir_all(&into).unwrap();
    let job = plan("free").unwrap();
    for ext in ["onnx", "xml", "yaml", "provenance.json"] {
        std::fs::write(into.join(format!("{ext}-taken.{ext}")), b"mine").unwrap();
        let e = plan(&format!("{ext}-taken")).unwrap_err();
        assert!(
            e.contains(&format!("{ext}-taken.{ext} already exists")),
            "{e}"
        );
        assert!(e.contains("choose another model name"), "{e}");
    }
    std::fs::remove_dir_all(&into).unwrap();
    assert!(job::install_folder_problem(&job).unwrap().contains(gone));
}

/// N124: the new environment takes the place of an outdated one, so a run that is queued needs no room for
/// it. One that was never finished is not there yet; the base weights come on top.
#[test]
fn an_outdated_environment_needs_no_room_for_a_run() {
    use crate::resources::export::{ENV_MARKER, train::TrainLane};
    let root = crate::test_dirs::TempDir::new("tools-needs");
    let c = Config {
        download_dir: Some(root.to_path_buf()),
        ..Config::default()
    };
    let recipe = request(TrainFamily::Yolo26, "n").recipe;
    let weights = recipe.base().unwrap().size();
    let need = |lane| tools_needs(&c, std::slice::from_ref(&recipe), lane)[0].bytes;
    let lane = TrainLane::Cu126;
    let full = lane.estimate().1 + weights;
    assert_eq!(need(Some(lane)), full);

    let env = TrainPaths::for_config(&c).export.env;
    std::fs::create_dir_all(&env).unwrap();
    std::fs::write(env.join("x"), b"x").unwrap();
    assert_eq!(need(Some(lane)), full, "never finished");
    std::fs::write(env.join(ENV_MARKER), b"{}").unwrap();
    assert_eq!(need(Some(lane)), weights, "finished once");
    assert_eq!(need(None), weights);
}

#[test]
fn the_public_subset_needs_the_large_download_gate() {
    use crate::resources::export::Fetcher;
    let Some(lila) = crate::resources::catalog::lila_night() else {
        panic!("the public night subset is pinned");
    };
    assert!(
        lila.is_large(),
        "the subset is over the large-download limit"
    );
    let root = std::env::temp_dir().join(format!("bop-train-public-{}", uuid::Uuid::new_v4()));
    let c = Config {
        download_dir: Some(root.clone()),
        ..Config::default()
    };
    let mut req = request(TrainFamily::Yolo26, "n");
    req.include_public = true;
    // Not downloaded, not allowed: refused with the way out.
    let e = plan_job(&c, req.clone(), &mac(), None).unwrap_err();
    let msg = e.to_string();
    assert!(msg.contains("large download"), "{msg}");
    assert!(msg.contains("--allow-large"), "{msg}");
    assert!(msg.contains("allow_large_downloads"), "{msg}");
    assert!(msg.contains("train-data:lila-night"), "{msg}");
    // Without the subset: no gate.
    let mut plain = req.clone();
    plain.include_public = false;
    assert!(
        !plan_job(&c, plain, &mac(), None)
            .unwrap()
            .request
            .allow_large
    );
    // --allow-large / the page's confirmation.
    let mut allowed = req.clone();
    allowed.allow_large = true;
    assert!(
        plan_job(&c, allowed, &mac(), None)
            .unwrap()
            .request
            .allow_large
    );
    // allow_large_downloads is folded into the request (the job re-checks it).
    let open = Config {
        allow_large_downloads: true,
        ..c.clone()
    };
    let j = plan_job(&open, req.clone(), &mac(), None).unwrap();
    assert!(j.request.allow_large);
    // Downloaded already: nothing to gate.
    let fake = crate::resources::export::fake::Fake::new();
    fake.fetch(
        lila,
        &public_subset_dir(&root),
        &mut |_, _| {},
        &std::sync::atomic::AtomicBool::new(false),
    )
    .unwrap();
    assert!(public_subset_installed(&root));
    assert!(!plan_job(&c, req, &mac(), None).unwrap().request.allow_large);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn plan_job_trains_on_the_chosen_gpu() {
    use crate::backend::detect::{ComputeCapability, CudaInfo, GpuAdapter, GpuVendor};
    let gpu = |name: &str, cc: (u32, u32), vram_mb: u64, ordinal: u32| GpuAdapter {
        vendor: GpuVendor::Nvidia,
        name: name.into(),
        vram_mb,
        index: ordinal,
        discrete: true,
        cuda: Some(CudaInfo {
            ordinal,
            compute_capability: ComputeCapability::new(cc.0, cc.1),
        }),
    };
    let cap = capability::capability(
        &HardwareInfo::new(
            "linux",
            "x86_64",
            vec![
                gpu("RTX 3090", (8, 6), 24576, 0),
                gpu("RTX 5060", (12, 0), 8192, 1),
            ],
        )
        .with_cuda_driver(13, 0),
        None,
    );
    let c = Config::default();
    let j = plan_job(&c, request(TrainFamily::Yolo26, "n"), &cap, None).unwrap();
    assert_eq!(j.accelerator.device_arg(), "cuda:0");
    assert_eq!(j.request.gpu, None);
    let mut r = request(TrainFamily::Yolo26, "n");
    r.gpu = Some(" CUDA:1".into());
    let j = plan_job(&c, r, &cap, None).unwrap();
    assert_eq!(j.accelerator.device_arg(), "cuda:1");
    assert_eq!(
        j.accelerator.lane(),
        crate::resources::export::train::TrainLane::Cu130
    );
    assert_eq!(j.request.gpu.as_deref(), Some("cuda:1"), "canonical");
    let mut r = request(TrainFamily::Yolo26, "n");
    r.gpu = Some("cuda:4".into());
    let e = plan_job(&c, r, &cap, None).unwrap_err().to_string();
    assert!(
        e.contains("no such CUDA device") && e.contains("RTX 5060"),
        "{e}"
    );
    let mut r = request(TrainFamily::Yolo26, "n");
    r.gpu = Some("cuda:0".into());
    let e = plan_job(&c, r, &mac(), None).unwrap_err().to_string();
    assert!(e.contains("no GPU to choose"), "{e}");
}

#[test]
fn plan_job_refuses_what_cannot_run() {
    let c = Config::default();
    let e = plan_job(&c, request(TrainFamily::Dfine, "s"), &mac(), None).unwrap_err();
    assert!(e.to_string().contains("MPS"), "{e}");
    let none = capability::capability(&HardwareInfo::new("windows", "x86_64", vec![]), None);
    let e = plan_job(&c, request(TrainFamily::Yolo26, "n"), &none, None).unwrap_err();
    assert!(e.to_string().contains("not available"), "{e}");
    let mut empty = request(TrainFamily::Yolo26, "n");
    empty.datasets.clear();
    let e = plan_job(&c, empty, &mac(), None).unwrap_err();
    assert!(e.to_string().contains("no dataset"), "{e}");
    let e = plan_job(
        &c,
        request(TrainFamily::Yolo26, "n"),
        &mac(),
        Some("bad/name".into()),
    )
    .unwrap_err();
    assert!(e.to_string().contains("model name"), "{e}");
    let mut taken = Config::default();
    taken.seed_default_model();
    let e = plan_job(
        &taken,
        request(TrainFamily::Yolo26, "n"),
        &mac(),
        Some("IPcam-general".into()),
    )
    .unwrap_err();
    assert!(e.to_string().contains("already has a model"), "{e}");
}

#[test]
fn seen_days_are_every_runs_train_and_valid_days() {
    let root = std::env::temp_dir().join(format!("bop-seen-{}", uuid::Uuid::new_v4()));
    let c = Config {
        download_dir: Some(root.clone()),
        ..Config::default()
    };
    let dir = training_dir(&c);
    // Nothing trained yet: no day seen.
    assert_eq!(seen_days(&c), Some(std::collections::BTreeSet::new()));
    let write = |run: &str, list: &str, text: &str| {
        let data = dir.join(run).join("data");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join(list), text).unwrap();
    };
    write(
        "20261101-1",
        "train.txt",
        "./images/s0-day.back.2026-10-25.20261025T010203004Z_ab.jpg\n\
             ./images/s0-day.back.2026-10-25.20261025T010203004Z_ab.jpg\n\
             ./images/s1-night.drive.2026-10-26.x.jpg\n\
             ./images/s2-lila_0001.jpg\n\n",
    );
    write(
        "20261101-1",
        "valid.txt",
        "./images/s0-ir.nook.2026-10-27.y.jpg\n",
    );
    write(
        "20261102-1",
        "train.txt",
        "./images/s3-day.alley.2026-11-01.z.jpg\n",
    );
    // Not runs: the exports folder, a run that never wrote its lists, a file.
    std::fs::create_dir_all(dir.join("exports").join("x")).unwrap();
    std::fs::create_dir_all(dir.join("20261103-1").join("data")).unwrap();
    std::fs::write(dir.join("runs.json"), "[]").unwrap();
    let day = |c: &str, d: &str| (c.to_string(), d.to_string());
    assert_eq!(
        seen_days(&c),
        Some(
            [
                day("back", "2026-10-25"),
                day("drive", "2026-10-26"),
                day("nook", "2026-10-27"),
                day("alley", "2026-11-01"),
            ]
            .into()
        )
    );
    // QA-104: a name the dataset cut (here the whole name, extension included, as datasets
    // before QA-040 did) names its day through the run's image_sources.json.
    let porch = format!("porch-{}", "p".repeat(54));
    let long = format!("day.{porch}.2026-11-02.{}.jpg", "x".repeat(60));
    let cut = dataset::names::legacy_spelling(0, &long);
    assert!(!cut.ends_with(".jpg"), "{cut}");
    write("20261105-1", "train.txt", &format!("./images/{cut}\n"));
    write(
        "20261105-1",
        dataset::IMAGE_SOURCES_FILE,
        &serde_json::json!({ cut.clone(): format!("/exports/e/images/train/{long}") }).to_string(),
    );
    assert!(
        seen_days(&c).unwrap().contains(&day(&porch, "2026-11-02")),
        "{cut}"
    );
    // A list that does not read: nothing can be called unseen.
    let bad = dir.join("20261104-1").join("data");
    std::fs::create_dir_all(bad.join("train.txt")).unwrap();
    assert_eq!(seen_days(&c), None);
    let _ = std::fs::remove_dir_all(&root);
}

/// N153: a run that waits in the queue has no lists yet. Every day of its export counts as seen, since the
/// run may split the held-out ones again, so an export meanwhile does not hold them out for good; not
/// while the queue is gone.
#[test]
fn the_days_a_queued_run_will_train_on_are_seen() {
    let root = crate::test_dirs::TempDir::new("seen-queued");
    let c = Config {
        download_dir: Some(root.to_path_buf()),
        ..Config::default()
    };
    let dir = training_dir(&c);
    let run_dir = dir.join("20261106-1");
    std::fs::create_dir_all(&dir).unwrap();
    let put = |export: &Path, split: &str, day: &str| {
        let name = format!("day.porch.{day}.20261103T010203004Z_ab");
        for (kind, ext) in [("images", "jpg"), ("labels", "txt")] {
            let to = export.join(kind).join(split);
            std::fs::create_dir_all(&to).unwrap();
            std::fs::write(to.join(format!("{name}.{ext}")), b"").unwrap();
        }
        std::fs::write(export.join("classes.txt"), "person\n").unwrap();
    };
    let (both, ours) = (root.join("both"), root.join("ours"));
    put(&both, "train", "2026-11-03");
    put(&both, "val", "2026-11-04");
    // An export of this program names its days itself: its frames are not asked for.
    std::fs::create_dir_all(&ours).unwrap();
    let report = |text: &str| std::fs::write(ours.join("export.json"), text).unwrap();
    report(
        r#"{"frames": 2, "splits": [
            {"camera": "porch", "date": "2026-11-05", "split": "val", "frames": 1},
            {"camera": "porch", "date": "2026-11-06", "split": "train", "frames": 1}]}"#,
    );
    let runs = dir.join(service::RUNS_FILE);
    let save = |state: service::RunState, export: &Path| {
        let recipe = TrainRecipe::new(TrainFamily::Yolo26, "n").unwrap();
        let mut r = record("2026-11-06T10:00:00Z", &recipe, "x", &[]);
        (r.state, r.run_dir) = (state, run_dir.clone());
        r.request.datasets = vec![export.to_path_buf()];
        std::fs::write(&runs, serde_json::to_vec(&[r]).unwrap()).unwrap();
    };
    let porch = |d: &str| ("porch".to_string(), d.to_string());
    let seen = |days: &[&str]| -> Option<std::collections::BTreeSet<(String, String)>> {
        Some(days.iter().map(|d| porch(d)).collect())
    };
    let queue = || {
        let lock = task::queue_lock_file(&runs);
        task::QueueLock::try_take(&lock, std::time::Duration::ZERO)
            .unwrap()
            .unwrap()
    };
    let owner = queue();
    save(service::RunState::Queued, &both);
    assert_eq!(seen_days(&c), seen(&["2026-11-03", "2026-11-04"]));
    save(service::RunState::Queued, &ours);
    assert_eq!(seen_days(&c), seen(&["2026-11-05", "2026-11-06"]));
    // A label file that does not read says nothing of the days either.
    let labels = ours.join("labels/train");
    std::fs::create_dir_all(&labels).unwrap();
    std::fs::write(labels.join("a.txt"), "x").unwrap();
    assert_eq!(seen_days(&c), seen(&["2026-11-05", "2026-11-06"]));
    // Neither a list of days nor frames: not known.
    report("{}");
    assert_eq!(seen_days(&c), None);
    // Its dataset is being written, then finished: from then on its lists say what it trains on.
    save(service::RunState::Running, &both);
    let data = run_dir.join("data");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::write(
        data.join("train.txt"),
        "./images/s0-day.porch.2026-11-02.x.jpg\n",
    )
    .unwrap();
    assert_eq!(
        seen_days(&c),
        seen(&["2026-11-02", "2026-11-03", "2026-11-04"])
    );
    std::fs::write(data.join("dataset.json"), "{}").unwrap();
    assert_eq!(seen_days(&c), seen(&["2026-11-02"]));
    std::fs::remove_dir_all(&run_dir).unwrap();
    // An export that does not read, and records that do not: nothing can be called unseen.
    save(service::RunState::Queued, &root.join("not-there"));
    assert_eq!(seen_days(&c), None);
    save(service::RunState::Queued, &both);
    drop(owner);
    assert_eq!(seen_days(&c), seen(&[]), "no queue will start it");
    std::fs::remove_file(&runs).unwrap();
    assert_eq!(seen_days(&c), seen(&[]));
    std::fs::create_dir(&runs).unwrap();
    assert_eq!(seen_days(&c), None);
}

/// Run records that are not found but not gone either (a dangling link here, a share that dropped for a
/// moment) are not an empty queue.
#[cfg(unix)]
#[test]
fn records_not_known_to_be_gone_leave_no_day_unseen() {
    let root = crate::test_dirs::TempDir::new("seen-unread");
    let c = Config {
        download_dir: Some(root.to_path_buf()),
        ..Config::default()
    };
    let dir = training_dir(&c);
    std::fs::create_dir_all(&dir).unwrap();
    assert_eq!(seen_days(&c), Some(std::collections::BTreeSet::new()));
    std::os::unix::fs::symlink("gone", dir.join(service::RUNS_FILE)).unwrap();
    assert_eq!(seen_days(&c), None);
}

/// A damaged list, or a record this version cannot read, may be a queued run. What the queue set aside is
/// one it does not have any more.
#[test]
fn records_that_do_not_read_leave_no_day_unseen() {
    let root = crate::test_dirs::TempDir::new("seen-damaged");
    let c = Config {
        download_dir: Some(root.to_path_buf()),
        ..Config::default()
    };
    let dir = training_dir(&c);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(service::RUNS_FILE);
    for bad in [r#"[{"run_id":"#, r#"[{"format":999,"run_id":"later"}]"#] {
        std::fs::write(&file, bad).unwrap();
        assert_eq!(seen_days(&c), None, "{bad}");
    }
    std::fs::write(&file, "[]").unwrap();
    let aside = format!("{}.corrupt-20261226T010203Z", service::RUNS_FILE);
    std::fs::write(dir.join(aside), "[{").unwrap();
    assert!(
        task::read_known::<service::RunRecord>(&file)
            .unknown
            .is_some()
    );
    assert_eq!(seen_days(&c), Some(std::collections::BTreeSet::new()));
}

/// The training folder's drive is away: the runs on it may have trained on any day, so none is
/// called unseen and held out for good.
#[test]
fn no_day_is_known_unseen_while_the_training_folder_is_away() {
    let root = crate::test_dirs::TempDir::new("seen-away");
    let mut c = Config {
        download_dir: Some(root.to_path_buf()),
        ..Config::default()
    };
    let training = root.join("drive").join("training");
    c.training.dir = Some(training.clone());
    assert_eq!(seen_days(&c), None);
    std::fs::create_dir_all(&training).unwrap();
    assert_eq!(seen_days(&c), Some(std::collections::BTreeSet::new()));
}

#[test]
fn the_runs_options_hold_the_frozen_days_and_a_damaged_list_stops_them() {
    let root = std::env::temp_dir().join(format!("bop-frozen-{}", uuid::Uuid::new_v4()));
    let c = Config {
        download_dir: Some(root.clone()),
        ..Config::default()
    };
    let req = request(TrainFamily::Yolo26, "n");
    assert!(options_for(&c, &req).unwrap().frozen_heldout.is_empty());
    let review = c.collect.resolved_review_dir(&c.data_root());
    std::fs::create_dir_all(&review).unwrap();
    let file = review.join(crate::collect::labels::heldout::FILE);
    std::fs::write(
        &file,
        r#"{"version":1,"days":[{"camera":"nook","date":"2026-10-27","added":"2026-11-18T00:00:00.000Z","reason":"camera-minimum"}]}"#,
    )
    .unwrap();
    let o = options_for(&c, &req).unwrap();
    assert_eq!(o.frozen_heldout, ["nook/2026-10-27".to_string()].into());
    // The service's job and the preview share them.
    assert_eq!(plan_job(&c, req.clone(), &mac(), None).unwrap().options, o);
    std::fs::write(&file, "{").unwrap();
    let e = options_for(&c, &req).unwrap_err().to_string();
    assert!(e.contains("damaged") && e.contains("none starts"), "{e}");
    assert!(plan_job(&c, req.clone(), &mac(), None).is_err());
    assert_eq!(std::fs::read(&file).unwrap(), b"{");
    let _ = std::fs::remove_dir_all(&root);
}

/// The list of a folder that is not there (its drive is unplugged) is not an empty list: no run
/// and no preview starts without it. Only the default folder still to be made has none: a chosen
/// one that is not there may be on a drive this process never saw, its parent an empty mount point.
#[test]
fn no_run_starts_while_the_folder_of_the_held_out_days_is_missing() {
    let root = std::env::temp_dir().join(format!("bop-frozen-gone-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let req = request(TrainFamily::Yolo26, "n");
    let with = |dir: Option<PathBuf>, review_dir: Option<PathBuf>| {
        let mut c = Config {
            download_dir: Some(root.clone()),
            ..Config::default()
        };
        c.collect.dir = dir;
        c.collect.review_dir = review_dir;
        c
    };
    let fresh = with(None, None);
    assert_eq!(frozen_heldout(&fresh).unwrap(), Default::default());
    plan_job(&fresh, req.clone(), &mac(), None).unwrap();
    // Chosen, in a folder that is there: the collector may make it, a run does not take it for
    // empty; asking changes nothing about that.
    let new = root.join("frames");
    let chosen = with(Some(new.clone()), None);
    for _ in 0..2 {
        let e = plan_job(&chosen, req.clone(), &mac(), None)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(&new.display().to_string())
                && e.contains(
                    "onnect its drive, or create the folder if nothing was ever collected there"
                )
                && e.contains("none starts until"),
            "{e}"
        );
        assert_eq!(chosen.collect.review_folder_problem(&new), None);
    }
    std::fs::create_dir(&new).unwrap();
    plan_job(&chosen, req.clone(), &mac(), None).unwrap();
    // Known to this process and gone: only its drive helps.
    std::fs::remove_dir(&new).unwrap();
    let e = plan_job(&chosen, req.clone(), &mac(), None)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("onnect its drive.") && !e.contains("create"),
        "{e}"
    );
    let gone = root.join("drive").join("frames");
    for c in [
        with(Some(gone.clone()), None),
        with(None, Some(gone.clone())),
    ] {
        for e in [
            plan_job(&c, req.clone(), &mac(), None).unwrap_err(),
            preview_plan(&c, &req).unwrap_err(),
        ] {
            let e = e.to_string();
            assert!(
                e.contains(&gone.display().to_string()) && e.contains("none starts until"),
                "{e}"
            );
            // Advice that would start it on the held-out days.
            assert!(
                !e.contains("create") && !e.contains("another folder"),
                "{e}"
            );
        }
    }
    assert!(!gone.exists() && !root.join("drive").exists());
    let _ = std::fs::remove_dir_all(&root);
}
