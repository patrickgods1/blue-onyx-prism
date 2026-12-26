//! Tests of the training environment ([`super`]): the locks, shared paths, setup, removal and the
//! Python command.

use super::super::fake::{Fake, free};
use super::*;

fn tmp(tag: &str) -> crate::test_dirs::TempDir {
    crate::test_dirs::TempDir::new(&format!("train-env-{tag}"))
}

fn resource(id: &'static str, provides: catalog::Provides) -> Resource {
    Resource {
        id,
        kind: ResourceKind::Model,
        version: "1",
        platform: None,
        parts: &[],
        dest: "x",
        provides,
        title: "t",
        description: "d",
        license: "l",
    }
}

/// As `a_dropped_export_lock_is_free_while_a_child_shares_it`.
#[cfg(unix)]
#[test]
fn a_dropped_train_lock_is_free_while_a_child_shares_it() {
    let root = crate::test_dirs::TempDir::new("train-unlock");
    let path = root.join("lock");
    let lock = TrainLock::try_acquire(&path).unwrap();
    let _child = lock.file.try_clone().unwrap();
    drop(lock);
    assert!(!super::super::lock_held_now(&path).unwrap());
}

#[test]
fn weights_dir_by_id_prefix() {
    let paths = TrainPaths::new(Path::new("/root"), PathBuf::from("/root/models"));
    // A labeler checkpoint: `tools/train-weights/<key>`.
    let labeler = resource("autolabel:mm-gdino-tiny", catalog::Provides::CudaLibs);
    assert_eq!(
        paths.weights_dir(&labeler),
        paths.weights.join("mm-gdino-tiny")
    );
    // Not a labeler and not a model: the id without the training-base prefix.
    let base = resource("train-base:rfdetr-l", catalog::Provides::CudaLibs);
    assert_eq!(paths.weights_dir(&base), paths.weights.join("rfdetr-l"));
    // A model pin: the export's weights directory.
    let model = resource(
        "model:yolo26s",
        catalog::Provides::Model {
            name: "yolo26s",
            family: crate::model::ModelFamilyKind::Yolo26,
        },
    );
    assert_eq!(
        paths.weights_dir(&model),
        paths.export.weights_of("yolo26s")
    );
}

#[test]
fn locks_exist_per_lane_and_are_hashed() {
    for (os, arch, lane, backend) in [
        ("macos", "aarch64", TrainLane::Mps, None),
        ("windows", "x86_64", TrainLane::Cu126, Some("cu126")),
        ("linux", "x86_64", TrainLane::Cu126, Some("cu126")),
        ("windows", "x86_64", TrainLane::Cu130, Some("cu130")),
        ("linux", "x86_64", TrainLane::Cu130, Some("cu130")),
    ] {
        let l = train_lock(os, arch, lane).unwrap();
        assert_eq!(l.torch_backend, backend);
        assert!(l.text.contains("--hash=sha256:"), "{}", l.name);
        for pkg in [
            "ultralytics==",
            "rfdetr==",
            "transformers==",
            "accelerate==",
            "onnxruntime==",
            // Footage import and auto-labelling.
            "av==",
            "yt-dlp==",
        ] {
            assert!(l.text.contains(pkg), "{} lacks {pkg}", l.name);
        }
        // One OpenCV build only (a second would overwrite cv2).
        assert!(!l.text.contains("opencv-python-headless=="), "{}", l.name);
        if let Some(b) = backend {
            assert!(l.text.contains(&format!("torch==2.14.1+{b}")), "{}", l.name);
        }
    }
    assert!(train_lock("macos", "aarch64", TrainLane::Cu126).is_none());
    assert!(train_lock("linux", "aarch64", TrainLane::Cu126).is_none());
    assert!(train_lock("windows", "x86_64", TrainLane::Mps).is_none());
}

#[test]
fn paths_share_uv_and_python_with_the_export() {
    let root = Path::new("/data");
    let p = TrainPaths::new(root, root.join("models"));
    let e = Paths::new(root, root.join("models"));
    assert_eq!(p.export.env, root.join("tools/train-env"));
    assert_eq!(p.export.uv_dir, e.uv_dir);
    assert_eq!(p.export.python_installs, e.python_installs);
    assert_eq!(p.export.lock_file(), e.lock_file());
    let yolo = catalog::export_model("yolo26n").unwrap();
    assert_eq!(p.weights_dir(yolo), e.weights_of("yolo26n"));
    let rf = catalog::base_weights(catalog::TrainFamily::Rfdetr, "nano").unwrap();
    assert_eq!(
        p.weights_dir(rf),
        root.join("tools/train-weights/rfdetr-nano")
    );
    assert!(!p.removable().contains(&e.uv_dir));
    assert!(!p.removable().contains(&e.python_installs));
    assert!(p.removable().contains(&e.uv_cache));
}

/// Audit 2026-11 (RA-058): a failed or cancelled setup leaves `tools/uv-cache` (GBs of wheels
/// on the CUDA lanes); "Remove training environment" deletes it, under the tool locks: while
/// an export or a setup holds `.model-export.lock` (its uv may be filling the cache) nothing
/// goes. uv and Python stay for the export, and so do the lock files.
#[test]
fn removing_the_env_deletes_a_left_uv_cache_under_the_tool_locks() {
    let root = tmp("remove-uv-cache");
    let p = TrainPaths::new(&root, root.join("models"));
    for d in [
        &p.export.env,
        &p.export.uv_cache,
        &p.export.uv_dir,
        &p.export.python_installs,
        &p.weights,
    ] {
        std::fs::create_dir_all(d.join("sub")).unwrap();
        std::fs::write(d.join("sub").join("f"), b"x").unwrap();
    }
    let held = ExportLock::try_acquire(&p.export.lock_file())
        .unwrap()
        .unwrap();
    let e = remove_train_env(&p).unwrap_err();
    assert!(e.is::<ToolsBusy>(), "{e:#}");
    assert!(p.export.uv_cache.join("sub/f").is_file(), "nothing removed");
    assert!(p.export.env.join("sub/f").is_file(), "nothing removed");
    drop(held);
    // The removal's own lock try has LOCK_GRACE for a lock just dropped.
    remove_train_env(&p).unwrap();
    assert!(!p.export.uv_cache.exists(), "the cache is gone");
    assert!(!p.export.env.exists() && !p.weights.exists());
    assert!(p.export.uv_dir.join("sub/f").is_file(), "uv stays");
    assert!(p.export.python_installs.join("sub/f").is_file());
    assert!(p.export.lock_file().is_file() && p.train_lock_file().is_file());
}

#[test]
fn env_setup_installs_the_cuda_lock_with_its_torch_index() {
    let root = tmp("setup");
    let p = TrainPaths::new(&root, root.join("models"));
    let fake = Fake::new();
    let res = catalog::export_model("yolo26n").unwrap();
    let job = env_job(&p, res, Platform::LINUX_X64);
    let cancel = AtomicBool::new(false);
    let mut stages = Vec::new();
    prepare_train_env(
        &job,
        TrainLane::Cu126,
        &fake,
        &fake,
        &mut |pr| {
            if let Progress::Stage { stage, .. } = pr {
                stages.push(stage);
            }
        },
        &cancel,
    )
    .unwrap();
    let cmds = fake.cmds();
    let pip = cmds.iter().find(|c| c.contains(" pip install ")).unwrap();
    assert!(pip.contains("--torch-backend cu126"), "{pip}");
    assert!(pip.contains("--require-hashes"), "{pip}");
    assert!(
        pip.contains(&root.join("tools").join("train-env").display().to_string()),
        "{pip}"
    );
    assert!(train_env_ready(&p, Platform::LINUX_X64, TrainLane::Cu126));
    assert!(!train_env_ready(&p, Platform::LINUX_X64, TrainLane::Cu130));
    assert!(stages.contains(&Stage::Packages));
    // The export environment is untouched.
    assert!(!Paths::new(&root, root.join("models")).env.exists());
    // A second setup reuses it.
    let n = fake.runs.load(Ordering::SeqCst);
    prepare_train_env(&job, TrainLane::Cu126, &fake, &fake, &mut |_| {}, &cancel).unwrap();
    assert_eq!(fake.runs.load(Ordering::SeqCst), n);
}

/// N124: every job of the training area sets its environment up here, and is refused before anything is
/// fetched or run when the environment of its lane does not fit.
#[test]
fn an_env_setup_without_room_is_refused_by_the_size_of_its_lane() {
    const ROOM: u64 = 6_500_000_000 + crate::training::import::disk::MIN_MARGIN;
    let root = tmp("no-room");
    let p = TrainPaths::new(&root, root.join("models"));
    let fake = Fake::new();
    let res = catalog::export_model("yolo26n").unwrap();
    let mut job = env_job(&p, res, Platform::LINUX_X64);
    let cancel = AtomicBool::new(false);
    let setup = |job: &ExportJob| {
        prepare_train_env(job, TrainLane::Cu126, &fake, &fake, &mut |_| {}, &cancel)
    };

    job.space = free::<{ ROOM - 1 }>;
    let e = setup(&job).unwrap_err();
    assert_eq!((e.stage, e.cancelled), (None, false));
    assert!(e.message.contains("needs about 6.5 GB"), "{}", e.message);
    assert!(fake.cmds().is_empty() && fake.fetched.lock().unwrap().is_empty());

    job.space = free::<ROOM>;
    setup(&job).unwrap();
    assert!(train_env_ready(&p, Platform::LINUX_X64, TrainLane::Cu126));
}

/// QA-084: a full disk while the training environment's packages install is worded for the
/// setup ("then try again"), never for an export.
#[test]
fn a_failed_env_setup_is_not_worded_for_an_export() {
    let root = tmp("setup-disk");
    let p = TrainPaths::new(&root, root.join("models"));
    let fake = Fake {
        fail_on: Some(" pip install "),
        fail_lines: vec!["error: failed to write: No space left on device (os error 28)"],
        ..Fake::new()
    };
    let res = catalog::export_model("yolo26n").unwrap();
    let job = env_job(&p, res, Platform::LINUX_X64);
    let cancel = AtomicBool::new(false);
    let e =
        prepare_train_env(&job, TrainLane::Cu126, &fake, &fake, &mut |_| {}, &cancel).unwrap_err();
    assert_eq!(e.stage, Some(Stage::Packages));
    assert!(!e.cancelled);
    let first = e.message.split(" [").next().unwrap_or_default();
    assert!(
        first.starts_with("the disk holding") && first.ends_with("then try again"),
        "{}",
        e.message
    );
    assert!(!e.message.contains("export again"), "{}", e.message);
}

#[test]
fn train_lock_is_exclusive() {
    let root = tmp("lock");
    let path = root.join(".train.lock");
    let held = TrainLock::try_acquire(&path).unwrap();
    let e = TrainLock::try_acquire(&path).unwrap_err();
    assert!(format!("{e:#}").contains("another process"), "{e:#}");
    drop(held);
    TrainLock::try_acquire(&path).unwrap();
}

#[test]
fn export_threads_keep_a_core_free() {
    assert_eq!(export_threads(0), 1);
    assert_eq!(export_threads(1), 1);
    assert_eq!(export_threads(2), 1);
    assert_eq!(export_threads(6), 5);
}

#[test]
fn python_cmd_is_offline_with_the_mps_fallback() {
    let p = TrainPaths::new(Path::new("/d"), PathBuf::from("/d/models"));
    let c = train_python_cmd(
        &p,
        Platform::MACOS_ARM64,
        Stage::Export,
        Path::new("/w"),
        Duration::from_secs(5),
        vec!["x.py".into()],
    );
    assert_eq!(
        c.program,
        Path::new("/d")
            .join("tools")
            .join("train-env")
            .join("bin")
            .join("python")
    );
    assert_eq!(
        c.args[..6],
        ["-X", "faulthandler", "-X", "utf8", "-u", "-I"].map(OsString::from)
    );
    let get = |k: &str| c.env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
    assert_eq!(get("HF_HUB_OFFLINE"), Some("1".into()));
    assert_eq!(get("YOLO_OFFLINE"), Some("1".into()));
    assert_eq!(get("USE_HUB_KERNELS"), Some("NO".into()));
    assert_eq!(get("PYTORCH_ENABLE_MPS_FALLBACK"), Some("1".into()));
    assert!(c.low_priority, "training helpers run below normal priority");
    let threads = get("BOP_EXPORT_THREADS").unwrap();
    let n: usize = threads.to_str().unwrap().parse().unwrap();
    assert!(n >= 1);
    assert_eq!(
        get("HF_HOME"),
        Some(
            Path::new("/d")
                .join("tools")
                .join("train-config")
                .join("huggingface")
                .into_os_string()
        )
    );
}
