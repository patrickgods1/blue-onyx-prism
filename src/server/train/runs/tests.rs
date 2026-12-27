//! The training routes' tests: the queue slot, the forms, the page and its JSON, the actions.
//! `record` builds a run record for other modules' tests too.

use super::fields::*;
use super::routes::*;
use super::view::*;
use super::*;
use crate::backend::detect::{HardwareInfo, apple_gpu};
use crate::config::Config;
use crate::model::ModelFamilyKind;
use crate::resources::export::train::{self as env, TrainPaths};
use crate::server::train::{JOBS, MODELS, TRAIN};
use crate::training::capability::Capability;
use crate::training::compare;
use crate::training::dataset::{Balance, BalanceAxis, Excluded, SceneFilter};
use crate::training::job::Hooks;
use crate::training::job::{BenchSummary, TrainOutput, TrainRequest};
use crate::training::recipe::Augment;
use crate::training::recipe::{self, TrainRecipe};
use crate::training::service::{RunState, TrainingService};
use axum::http::StatusCode;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

/// The in-process restart (audit RA-006 / RA-008 / RA-021): once the run stopped, its slot is
/// empty, nothing of the queue keeps the run's `AppState` alive (not even a request still
/// holding the stopped queue), a late request of that run gets a closed queue instead of a new
/// one, and the next run gets a fresh queue on its own state.
#[test]
fn a_stopped_run_leaves_no_queue_and_keeps_no_state_alive() {
    let control = crate::server::test_util::test_state();
    let control_weak = Arc::downgrade(&control);
    drop(control);
    assert!(control_weak.upgrade().is_none(), "a test state alone frees");

    let slot = QueueSlot::new();
    let state = crate::server::test_util::test_state();
    let weak = Arc::downgrade(&state);
    let shared = Shared::from(state.clone());
    let svc = slot.get_or_start(&shared);
    assert!(!svc.stopped());
    assert!(Arc::ptr_eq(&svc, &slot.get_or_start(&shared)), "one queue");
    assert!(slot.get().is_some_and(|s| Arc::ptr_eq(&s, &svc)));

    slot.stop_for_exit(std::time::Instant::now() + std::time::Duration::from_secs(10));
    assert!(slot.get().is_none(), "the slot is empty");
    assert!(svc.stopped());
    // A late request of the stopped run: a closed queue, never stored.
    let late = slot.get_or_start(&shared);
    assert!(late.stopped());
    assert!(slot.get().is_none());
    drop(late);
    drop((shared, state));
    assert!(
        weak.upgrade().is_none(),
        "the stopped queue (still held by a request) keeps no AppState"
    );
    drop(svc);

    // The next run of the process.
    let next = crate::server::test_util::test_state();
    let next_shared = Shared::from(next.clone());
    let fresh = slot.get_or_start(&next_shared);
    assert!(!fresh.stopped());
    assert!(slot.get().is_some());
    slot.stop_for_exit(std::time::Instant::now() + std::time::Duration::from_secs(10));
}

/// S7: the service's start checks what an interrupted training run left, without waiting for the
/// first use of the queue; with nothing to check no queue starts (it would own the folder and
/// refuse `train` commands); and a folder switched to before the queue's first use stays as it is.
#[test]
fn a_run_that_begins_checks_its_folders_interrupted_runs_only() {
    use crate::training::ledger::{Ledger, State};
    let family = crate::resources::catalog::TrainFamily::Yolo26;
    let root = crate::test_dirs::TempDir::new("runs-begin");
    let state_on = |folder: &str| {
        let folder = root.join(folder);
        crate::server::test_util::test_state_with(|c| {
            c.download_dir = Some(root.to_path_buf());
            c.training.dir = Some(folder);
        })
    };
    let open = |folder: &str, run: &str| {
        let dir = root.join(folder).join(run);
        let weights = dir.join("work/run/weights");
        std::fs::create_dir_all(&weights).unwrap();
        std::fs::write(weights.join("best.pt"), b"trained").unwrap();
        std::fs::create_dir(dir.join("data")).unwrap();
        std::fs::write(dir.join("data/dataset.json"), b"{}").unwrap();
        let ledger = Ledger::in_root(&root);
        assert!(ledger.open(run, &root.join(folder), family).unwrap());
    };
    let entry = |run: &str| {
        let v = Ledger::in_root(&root).entries().unwrap();
        v.into_iter().find(|e| e.run == run).unwrap().state
    };
    let until = |what: &str, done: &dyn Fn() -> bool| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !done() {
            assert!(std::time::Instant::now() < deadline, "waiting for {what}");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    };
    let end = || std::time::Instant::now() + std::time::Duration::from_secs(10);
    let new_slot = || -> &'static QueueSlot { Box::leak(Box::new(QueueSlot::new())) };
    // The begin thread holds a clone of the run's `Shared` until it is done.
    let begun = |slot: &'static QueueSlot, state: &Arc<AppState>| {
        let shared = Shared::from(state.clone());
        slot.begin(&shared);
        until("the check", &|| {
            Arc::strong_count(&shared.current) == 1 || slot.get().is_some()
        });
        shared
    };

    // Nothing interrupted in `a`: no queue, whatever other folders have.
    open("b", "run-b");
    let (slot, a) = (new_slot(), state_on("a"));
    let shared = begun(slot, &a);
    assert!(slot.get().is_none());
    // Switched to `b` before the first use: its entry stays open.
    shared.swap(state_on("b"));
    let svc = slot.get_or_start(&shared);
    svc.wait_settled("run-b");
    assert_eq!(entry("run-b"), State::Open);
    slot.stop_for_exit(end());

    // A service that starts with `b` checks it at once.
    let (slot, b) = (new_slot(), state_on("b"));
    let _shared = begun(slot, &b);
    until("the hash", &|| entry("run-b") != State::Open);
    assert!(matches!(
        entry("run-b"),
        State::Failed {
            checkpoint: Some(_)
        }
    ));
    slot.stop_for_exit(end());

    // Of a run that is not in the folder nothing can be checked: no queue, and the entry stays open.
    open("c", "run-c");
    std::fs::remove_dir_all(root.join("c").join("run-c")).unwrap();
    let slot = new_slot();
    let _shared = begun(slot, &state_on("c"));
    assert!(slot.get().is_none());
    assert_eq!(entry("run-c"), State::Open);
    // With the folder away the queue starts, to open it once it is there.
    open("d/training", "run-d");
    std::fs::remove_dir_all(root.join("d")).unwrap();
    let slot = new_slot();
    let _shared = begun(slot, &state_on("d/training"));
    until("the queue", &|| slot.get().is_some());
    assert_eq!(entry("run-d"), State::Open);
    slot.stop_for_exit(end());
}

/// A run whose stop request came (its `shutdown` token) never starts a queue.
#[test]
fn a_stopping_run_gets_a_closed_queue() {
    let slot = QueueSlot::new();
    let state = crate::server::test_util::test_state();
    state.shutdown.cancel();
    let svc = slot.get_or_start(&Shared::from(state.clone()));
    assert!(svc.stopped());
    assert!(slot.get().is_none());
    let weak = Arc::downgrade(&state);
    drop(state);
    assert!(weak.upgrade().is_none());
    drop(svc);
}

/// The hooks follow a generation restart (the run's `Shared` swaps its state) and fail with a
/// message, never act on a dead run, once detached.
#[test]
fn the_target_follows_the_run_until_it_is_detached() {
    let first = crate::server::test_util::test_state();
    let shared = Shared::from(first.clone());
    let target = Target::new(&shared);
    assert!(target.state().is_some_and(|s| Arc::ptr_eq(&s, &first)));
    let second = crate::server::test_util::test_state();
    shared.swap(second.clone());
    assert!(target.state().is_some_and(|s| Arc::ptr_eq(&s, &second)));
    target.detach();
    assert!(target.state().is_none());
    let e = target
        .require("add m to the config")
        .unwrap_err()
        .to_string();
    assert!(
        e.starts_with("cannot add m to the config: the server is stopping"),
        "{e}"
    );
    let hooks = ServerHooks {
        target: target.clone(),
    };
    let out = TrainOutput {
        name: "m".into(),
        onnx: "m.onnx".into(),
        yaml: "m.yaml".into(),
        provenance: "m.provenance.json".into(),
        family: ModelFamilyKind::Yolo26,
        classes: vec!["person".into()],
        license: "test".into(),
        heldout: None,
        device: "cpu".into(),
        train_seconds: 1.0,
    };
    assert!(
        hooks.register(&out).is_err(),
        "nothing is saved for a stopped run"
    );
    let fetch = RunFetcher::new(target);
    let res = crate::resources::catalog::all().next().unwrap();
    let e = crate::resources::export::Fetcher::fetch(
        &fetch,
        res,
        Path::new("/nonexistent"),
        &mut |_, _| {},
        &AtomicBool::new(false),
    )
    .unwrap_err();
    assert!(e.to_string().contains("the server is stopping"), "{e}");
}

#[test]
fn the_preview_counts_unreviewed_frames_from_the_strips_walk_and_never_walks_itself() {
    use crate::collect::labels::bulk::test_support::put_frame;
    use crate::collect::labels::{self, Frame, LabelFile, Status};
    let root = crate::test_dirs::TempDir::unmade("unrev");
    let dir = root.join("review");
    let mut config = Config::default();
    config.collect.review_dir = Some(dir.clone());
    // No folder: not known, and no walk was started for it.
    assert_eq!(unreviewed_now(&config), None);
    put_frame(&dir, "open", None, vec![]);
    let done = put_frame(&dir, "done", None, vec![]);
    let reviewed = LabelFile {
        status: Status::Reviewed,
        ..LabelFile::default()
    };
    labels::write(&Frame::resolve(&dir, &done).unwrap().labels, &reviewed).unwrap();
    // The first answer may take the walk's own time on a busy machine; it is the same number.
    let walked = crate::server::train::tally_of(&dir, std::time::Duration::from_secs(60));
    assert_eq!(walked.unwrap().to_review, 1);
    assert_eq!(
        unreviewed_now(&config),
        crate::training::unreviewed_frames(&config)
    );
}

fn form(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn mac() -> Capability {
    crate::training::capability::capability(
        &HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]),
        Some(16.0),
    )
}

/// The queue form's "Start anyway" reaches every request it makes (each seed is checked at its
/// own start); without it, none.
#[test]
fn the_queue_form_carries_start_anyway() {
    let cap = mac();
    let training = crate::training::config::TrainingConfig::default();
    let base = [("model", "yolo26n"), ("dataset", "/x"), ("seeds", "2")];
    let (reqs, _) = requests_from_form(&form(&base), &cap, &training).unwrap();
    assert!(!reqs.is_empty() && reqs.iter().all(|r| !r.ignore_memory_check));
    let mut on = base.to_vec();
    on.push(("ignore_memory_check", "1"));
    let (reqs, _) = requests_from_form(&form(&on), &cap, &training).unwrap();
    assert_eq!(reqs.len(), 2);
    assert!(reqs.iter().all(|r| r.ignore_memory_check));
}

/// QA-094: the queue form reads a false-like checkbox as unticked (`confirm_large=0` allowed
/// the multi-GB training environment before).
#[test]
fn the_queue_form_reads_false_like_checkboxes_as_unticked() {
    let cap = mac();
    let training = crate::training::config::TrainingConfig::default();
    for v in crate::server::form::FALSE_LIKE {
        let f = form(&[
            ("model", "yolo26n"),
            ("dataset", "/x"),
            ("confirm_large", v),
            ("ignore_memory_check", v),
            ("public", v),
        ]);
        let (reqs, _) = requests_from_form(&f, &cap, &training).unwrap();
        assert!(!reqs.is_empty(), "{v:?}");
        for r in reqs {
            assert!(!r.allow_large, "{v:?}");
            assert!(!r.ignore_memory_check && !r.include_public, "{v:?}");
        }
    }
    let f = form(&[
        ("model", "yolo26n"),
        ("dataset", "/x"),
        ("confirm_large", "on"),
    ]);
    let (reqs, _) = requests_from_form(&f, &cap, &training).unwrap();
    assert!(reqs.iter().all(|r| r.allow_large));
}

/// The form and `train run` build their recipe through `recipe::build_recipe`: the same
/// typed values give the same recipe whichever edge parsed them.
#[test]
fn the_form_recipe_is_the_shared_builder_s() {
    let cap = mac();
    let training = crate::training::config::TrainingConfig::default();
    let f = form(&[
        ("model", "yolo26n"),
        ("dataset", "/x"),
        ("epochs", "12"),
        ("patience", "4"),
        ("batch", "3"),
        ("imgsz", "480"),
        ("lr", "0.002"),
        ("lr_schedule", "cosine"),
        ("lr_min_factor", "0.05"),
        ("night_aug", "1"),
        ("multi_scale", "off"),
    ]);
    let (reqs, _) = requests_from_form(&f, &cap, &training).unwrap();
    let direct = recipe::build_recipe(
        crate::resources::catalog::TrainFamily::Yolo26,
        "n",
        &recipe::RecipeInputs {
            epochs: Some(12),
            patience: Some(4),
            imgsz: Some(480),
            batch: Some(3),
            lr: Some(0.002),
            lr_schedule: Some(recipe::LrSchedule::Cosine),
            lr_min_factor: Some(0.05),
            select_metric: None,
            augment: Augment::NIGHT,
            multi_scale: recipe::MultiScale::parse("off").unwrap(),
        },
        &training,
        &cap,
    )
    .unwrap();
    assert_eq!(reqs[0].recipe, direct);
}

#[test]
fn the_queue_form_takes_a_gpu_and_suggests_its_batch() {
    use crate::backend::detect::{ComputeCapability, CudaInfo, GpuAdapter, GpuVendor};
    let gpu = |name: &str, vram_mb: u64, ordinal: u32| GpuAdapter {
        vendor: GpuVendor::Nvidia,
        name: name.into(),
        vram_mb,
        index: ordinal,
        discrete: true,
        cuda: Some(CudaInfo {
            ordinal,
            compute_capability: ComputeCapability::new(8, 6),
        }),
    };
    let cap = crate::training::capability::capability(
        &HardwareInfo::new(
            "linux",
            "x86_64",
            vec![gpu("RTX 3090", 24576, 0), gpu("RTX 3050", 4096, 1)],
        )
        .with_cuda_driver(12, 8),
        None,
    );
    let post = |g: &str| {
        requests_from_form(
            &form(&[("model", "rfdetr-medium"), ("dataset", "/x"), ("gpu", g)]),
            &cap,
            &Default::default(),
        )
        .map(|(r, _)| r.into_iter().next().unwrap())
    };
    let auto = post("").unwrap();
    assert_eq!(auto.gpu, None);
    let small = post("cuda:1").unwrap();
    assert_eq!(small.gpu.as_deref(), Some("cuda:1"));
    assert!(
        small.recipe.batch < auto.recipe.batch,
        "4 GB suggests a smaller batch: {} vs {}",
        small.recipe.batch,
        auto.recipe.batch
    );
    let e = post("cuda:5").unwrap_err().to_string();
    assert!(
        e.contains("no such CUDA device") && e.contains("RTX 3050"),
        "{e}"
    );
    let e = requests_from_form(
        &form(&[("model", "yolo26n"), ("dataset", "/x"), ("gpu", "cuda:0")]),
        &mac(),
        &Default::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("no GPU to choose"), "{e}");
}

#[test]
fn the_queue_form_takes_benchmark_devices_else_the_setting() {
    let training = crate::training::config::TrainingConfig {
        benchmark_devices: vec!["ort:cuda:0".into()],
        ..Default::default()
    };
    // The fieldset sent: its ticks, canonical and deduplicated, in order.
    let f = form(&[
        ("model", "yolo26n"),
        ("dataset", "/x"),
        ("benchmark_devices_form", "1"),
        ("benchmark_device", "GPU"),
        ("benchmark_device", "ort:cpu"),
        ("benchmark_device", "openvino:gpu"),
    ]);
    let (reqs, _) = requests_from_form(&f, &mac(), &training).unwrap();
    assert_eq!(reqs[0].benchmark_devices, ["openvino:gpu", "ort:cpu"]);
    // The fieldset with nothing ticked: the device the model would load on.
    let f = form(&[
        ("model", "yolo26n"),
        ("dataset", "/x"),
        ("benchmark_devices_form", "1"),
    ]);
    let (reqs, _) = requests_from_form(&f, &mac(), &training).unwrap();
    assert!(reqs[0].benchmark_devices.is_empty());
    // No fieldset (a script): the saved setting.
    let f = form(&[("model", "yolo26n"), ("dataset", "/x")]);
    let (reqs, _) = requests_from_form(&f, &mac(), &training).unwrap();
    assert_eq!(reqs[0].benchmark_devices, ["ort:cuda:0"]);
    // `auto` is not one device.
    let f = form(&[
        ("model", "yolo26n"),
        ("dataset", "/x"),
        ("benchmark_devices_form", "1"),
        ("benchmark_device", "auto"),
    ]);
    let e = requests_from_form(&f, &mac(), &training)
        .unwrap_err()
        .to_string();
    assert!(e.contains("benchmark devices"), "{e}");
}

#[test]
fn seeds_repeat_every_run_in_one_group() {
    let f = form(&[
        ("model", "yolo26n"),
        ("dataset", "/x"),
        ("scene", "day"),
        ("scene", "night+ir"),
        ("seeds", "3"),
    ]);
    let (reqs, name) = requests_from_form(&f, &mac(), &Default::default()).unwrap();
    assert_eq!(name, None);
    assert_eq!(reqs.len(), 6);
    let seeds: Vec<Option<u64>> = reqs.iter().map(|r| r.train_seed).collect();
    assert_eq!(
        seeds,
        [Some(0), Some(1), Some(2), Some(0), Some(1), Some(2)]
    );
    let group = reqs[0].compare_group.clone();
    assert!(group.is_some() && reqs.iter().all(|r| r.compare_group == group));
    // One scene, one model, three seeds: still a group; a typed name is allowed.
    let f = form(&[
        ("model", "yolo26n"),
        ("dataset", "/x"),
        ("seeds", "3"),
        ("name", "cam"),
    ]);
    let (reqs, name) = requests_from_form(&f, &mac(), &Default::default()).unwrap();
    assert_eq!((reqs.len(), name.as_deref()), (3, Some("cam")));
    assert!(reqs[0].compare_group.is_some());
    // One seed (the default): no train seed, no group.
    for extra in [&[][..], &[("seeds", "1")][..]] {
        let mut v = vec![("model", "yolo26n"), ("dataset", "/x")];
        v.extend_from_slice(extra);
        let (reqs, _) = requests_from_form(&form(&v), &mac(), &Default::default()).unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].train_seed, None);
        assert_eq!(reqs[0].compare_group, None);
    }
    for bad in ["0", "4", "x"] {
        let f = form(&[("model", "yolo26n"), ("dataset", "/x"), ("seeds", bad)]);
        let e = requests_from_form(&f, &mac(), &Default::default())
            .unwrap_err()
            .to_string();
        assert!(e.contains("seeds"), "{e}");
    }
}

#[test]
fn the_queue_form_makes_one_request_per_model() {
    let f = form(&[
        ("model", "yolo26n"),
        ("model", "rfdetr-nano"),
        ("dataset", "/exports/a"),
        ("dataset_path", "/exports/b"),
        ("scene", "night+ir"),
        ("classes", "cat, raccoon"),
        ("night_aug", "on"),
        ("aug_noise", "0.1"),
        ("epochs", "3"),
        ("benchmark_set", "nir-night"),
        ("benchmark_set", "evil"),
    ]);
    let (reqs, name) = requests_from_form(&f, &mac(), &Default::default()).unwrap();
    assert_eq!(name, None);
    assert_eq!(reqs.len(), 2);
    let r = &reqs[1];
    assert_eq!(r.recipe.label(), "rfdetr-nano");
    assert_eq!(r.recipe.epochs, 3);
    assert_eq!(
        r.recipe.augment,
        Augment {
            dark: 0.5,
            noise: 0.1,
            gray: 0.5
        }
    );
    assert_eq!(
        r.datasets,
        [PathBuf::from("/exports/a"), PathBuf::from("/exports/b")]
    );
    assert_eq!(r.scene, SceneFilter::NIGHT_IR);
    assert_eq!(
        r.classes.as_deref(),
        Some(&["cat".to_string(), "raccoon".to_string()][..])
    );
    assert_eq!(r.benchmark_sets, ["nir-night"]);
    assert!(r.recipe.batch >= 1 && r.recipe.batch <= 16);
    assert!(!r.include_public && !r.allow_large);
    // The download confirmation also allows the public night subset.
    let (reqs, _) = requests_from_form(
        &form(&[
            ("model", "yolo26n"),
            ("dataset", "/x"),
            ("public", "on"),
            ("confirm_large", "on"),
        ]),
        &mac(),
        &Default::default(),
    )
    .unwrap();
    assert!(reqs[0].include_public && reqs[0].allow_large);
    assert_eq!(reqs[0].install_dir, None);
    let (reqs, _) = requests_from_form(
        &form(&[("model", "yolo26n"), ("install_dir", " /srv/models ")]),
        &mac(),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(reqs[0].install_dir, Some(PathBuf::from("/srv/models")));
    let e =
        requests_from_form(&form(&[("dataset", "/x")]), &mac(), &Default::default()).unwrap_err();
    assert!(e.to_string().contains("no model ticked"));
    let e = requests_from_form(
        &form(&[("model", "yolo26n"), ("epochs", "lots")]),
        &mac(),
        &Default::default(),
    )
    .unwrap_err();
    assert!(e.to_string().contains("epochs"));
    let e = requests_from_form(
        &form(&[("model", "yolo26n"), ("model", "yolo26s"), ("name", "x")]),
        &mac(),
        &Default::default(),
    )
    .unwrap_err();
    assert!(e.to_string().contains("one ticked model"));
}

#[test]
fn form_epochs_and_patience_fall_back_to_the_config_then_the_family() {
    let post = |extra: &[(&str, &str)], t: &crate::training::config::TrainingConfig| {
        let mut f = vec![("model", "yolo26n"), ("model", "dfine-s")];
        f.extend_from_slice(extra);
        let (reqs, _) = requests_from_form(&form(&f), &mac(), t).unwrap();
        reqs.iter()
            .map(|r| (r.recipe.epochs, r.recipe.patience))
            .collect::<Vec<_>>()
    };
    let none = crate::training::config::TrainingConfig::default();
    assert_eq!(post(&[], &none), [(100, 15), (80, 10)]);
    assert_eq!(
        post(&[("epochs", ""), ("patience", "")], &none),
        [(100, 15), (80, 10)]
    );
    let set = crate::training::config::TrainingConfig {
        epochs: Some(12),
        patience: Some(4),
        ..none.clone()
    };
    assert_eq!(post(&[], &set), [(12, 4), (12, 4)]);
    assert_eq!(
        post(&[("epochs", "6"), ("patience", "0")], &set),
        [(6, 0), (6, 0)]
    );
    // A recommended patience above typed epochs is capped by them.
    assert_eq!(post(&[("epochs", "5")], &none), [(5, 5), (5, 5)]);
}

#[test]
fn form_learning_rate_settings_fall_back_to_the_config_then_the_family() {
    use crate::training::recipe::LrSchedule;
    type Lr = (Option<f32>, Option<LrSchedule>, Option<f32>);
    let post = |models: &[&str],
                extra: &[(&str, &str)],
                t: &crate::training::config::TrainingConfig|
     -> anyhow::Result<Vec<Lr>> {
        let mut f: Vec<(&str, &str)> = models.iter().map(|m| ("model", *m)).collect();
        f.extend_from_slice(extra);
        let (reqs, _) = requests_from_form(&form(&f), &mac(), t)?;
        Ok(reqs
            .iter()
            .map(|r| (r.recipe.lr, r.recipe.lr_schedule, r.recipe.lr_min_factor))
            .collect())
    };
    let none = crate::training::config::TrainingConfig::default();
    let both = ["yolo26n", "dfine-s"];
    assert_eq!(
        post(&both, &[], &none).unwrap(),
        [(None, None, None), (None, None, None)]
    );
    assert_eq!(
        post(
            &both,
            &[
                ("lr", ""),
                ("lr_schedule", "default"),
                ("lr_min_factor", "")
            ],
            &none
        )
        .unwrap(),
        [(None, None, None), (None, None, None)]
    );
    let typed = [
        ("lr", "0.002"),
        ("lr_schedule", "cosine"),
        ("lr_min_factor", "0.05"),
    ];
    let want = (Some(0.002), Some(LrSchedule::Cosine), Some(0.05));
    assert_eq!(post(&both, &typed, &none).unwrap(), [want, want]);
    // The config fills blank fields; a stored schedule a family does not take is its default.
    let set = crate::training::config::TrainingConfig {
        lr: Some(1e-4),
        lr_schedule: Some(LrSchedule::Step),
        lr_min_factor: Some(0.2),
        ..none.clone()
    };
    assert_eq!(
        post(&["rfdetr-nano", "yolo26n"], &[], &set).unwrap(),
        [
            (Some(1e-4), Some(LrSchedule::Step), Some(0.2)),
            (Some(1e-4), None, Some(0.2))
        ]
    );
    assert_eq!(post(&both, &typed, &set).unwrap(), [want, want]);
    // Bad values name the field.
    let e = post(&both, &[("lr_schedule", "exp")], &none).unwrap_err();
    assert!(e.to_string().contains("LR schedule"), "{e}");
    let e = post(&both, &[("lr_min_factor", "lots")], &none).unwrap_err();
    assert!(e.to_string().contains("final LR factor"), "{e}");
}

#[test]
fn the_selected_metric_comes_from_the_form_else_the_config() {
    use crate::training::config::TrainingConfig;
    use crate::training::recipe::SelectMetric;
    type Queued = (SelectMetric, Option<u64>, Option<String>);
    let post = |extra: &[(&str, &str)], t: &TrainingConfig| -> anyhow::Result<Vec<Queued>> {
        let mut f: Vec<(&str, &str)> = vec![("model", "yolo26n"), ("dataset", "/x")];
        f.extend_from_slice(extra);
        let (reqs, _) = requests_from_form(&form(&f), &mac(), t)?;
        Ok(reqs
            .into_iter()
            .map(|r| (r.recipe.select_metric, r.train_seed, r.compare_group))
            .collect())
    };
    let none = TrainingConfig::default();
    let metric = |v: &[Queued]| v[0].0;
    assert_eq!(metric(&post(&[], &none).unwrap()), SelectMetric::Map);
    assert_eq!(
        metric(&post(&[("select_metric", "")], &none).unwrap()),
        SelectMetric::Map
    );
    assert_eq!(
        metric(&post(&[("select_metric", "f0_5")], &none).unwrap()),
        SelectMetric::F05
    );
    // The form wins over the config, also with the default.
    let set = TrainingConfig {
        select_metric: Some(SelectMetric::Iou),
        ..none.clone()
    };
    assert_eq!(metric(&post(&[], &set).unwrap()), SelectMetric::Iou);
    assert_eq!(
        metric(&post(&[("select_metric", "map")], &set).unwrap()),
        SelectMetric::Map
    );
    // Every seed and scene of a compare group carries it.
    let group = post(
        &[
            ("select_metric", "f2"),
            ("seeds", "2"),
            ("scene", "day"),
            ("scene", "night"),
        ],
        &none,
    )
    .unwrap();
    assert_eq!(group.len(), 4);
    assert!(group.iter().all(|r| r.0 == SelectMetric::F2));
    assert!(group.iter().all(|r| r.2.is_some() && r.2 == group[0].2));
    let e = post(&[("select_metric", "f3")], &none)
        .unwrap_err()
        .to_string();
    assert!(e.contains("select best by") && e.contains("f0_5"), "{e}");
}

#[test]
fn dataset_folders_are_offered_or_allowed() {
    let offered = [PathBuf::from("/exports/a"), PathBuf::from("exports/rel")];
    let allow = |raw: &str| -> Result<PathBuf, String> {
        if raw.starts_with("/ok/") {
            Ok(PathBuf::from(format!("/canon{raw}")))
        } else {
            Err(format!("{raw} is outside the browsable folders"))
        }
    };
    // Offered ones as they are (a relative saved entry too), others through the check.
    let f = form(&[
        ("dataset", "/exports/a"),
        ("dataset", "exports/rel"),
        ("dataset", "/ok/b"),
        ("dataset_path", "/ok/c"),
    ]);
    assert_eq!(
        checked_datasets(&f, &offered, &allow).unwrap(),
        [
            PathBuf::from("/exports/a"),
            PathBuf::from("exports/rel"),
            PathBuf::from("/canon/ok/b"),
            PathBuf::from("/canon/ok/c")
        ]
    );
    // A ticked value the page did not offer.
    let e = checked_datasets(&form(&[("dataset", "/etc/x")]), &offered, &allow).unwrap_err();
    assert!(
        e.to_string().starts_with("datasets: /etc/x is outside"),
        "{e}"
    );
    // The typed folder is always checked, even when it is an offered one.
    let e =
        checked_datasets(&form(&[("dataset_path", "/exports/a")]), &offered, &allow).unwrap_err();
    assert!(e.to_string().starts_with("another folder:"), "{e}");
    assert!(
        checked_datasets(&form(&[("dataset_path", " ")]), &offered, &allow)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn folder_settings_are_checked() {
    let dir = crate::test_dirs::TempDir::new("train-folder");
    let file = dir.join("f.txt");
    std::fs::write(&file, b"x").unwrap();
    let allow = |raw: &str| -> Result<PathBuf, String> {
        std::path::Path::new(raw)
            .canonicalize()
            .map_err(|_| format!("{raw} does not exist"))
    };
    let root = &*dir;
    assert_eq!(checked_folder("x", None, root, &allow).unwrap(), None);
    assert_eq!(checked_folder("x", Some("  "), root, &allow).unwrap(), None);
    assert_eq!(
        checked_folder("x", Some(&dir.display().to_string()), root, &allow).unwrap(),
        Some(dir.canonicalize().unwrap())
    );
    // Relative: under the data root.
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    assert_eq!(
        checked_folder("x", Some("sub"), root, &allow).unwrap(),
        Some(dir.join("sub").canonicalize().unwrap())
    );
    let e = checked_folder("install the model in", Some("nope"), root, &allow).unwrap_err();
    assert!(e.to_string().starts_with("install the model in: "), "{e}");
    let e = checked_folder("x", Some(&file.display().to_string()), root, &allow).unwrap_err();
    assert!(e.to_string().contains("is not a folder"), "{e}");
    let e = checked_folder("training folder", Some("/usr/lib"), root, &allow).unwrap_err();
    assert!(e.to_string().contains("system directory"), "{e}");
}

/// *Install the model in* takes no folder inside the data root's protected folders, also through a
/// link; the folder holding the data root passes (no dataset is ticked, so nothing is queued).
#[tokio::test]
async fn install_into_a_protected_folder_is_refused() {
    use crate::server::test_util::{call, post_form, test_state_with};
    let _queue = QUEUE_TEST_LOCK.lock().await;
    let outer = crate::test_dirs::TempDir::new("install-protected");
    let root = outer.join("data");
    for d in ["tools/x", "onnxruntime"] {
        std::fs::create_dir_all(root.join(d)).unwrap();
    }
    crate::test_dirs::link_dir(&root.join("tools"), &root.join("link"));
    crate::server::pick::record_pick(&outer.display().to_string());
    let r = root.clone();
    let state = test_state_with(move |c| c.download_dir = Some(r));
    let post = |dir: PathBuf| {
        let state = state.clone();
        let enc = crate::server::encode_uri_component(&dir.display().to_string());
        async move {
            let body = format!("model=yolo26n&install_dir={enc}");
            let (_, _, b) = call(&state, post_form("/train/train/queue", &body, true)).await;
            String::from_utf8(b).unwrap()
        }
    };
    for bad in ["tools", "tools/x", "onnxruntime", "link", "link/x"] {
        let html = post(root.join(bad)).await;
        assert!(
            html.contains("Not queued: install the model in: ")
                && html.contains("the programs it runs"),
            "{bad}: {html}"
        );
    }
    let html = post(outer.to_path_buf()).await;
    assert!(
        html.contains("Not queued: ") && !html.contains("install the model in: "),
        "{html}"
    );
}

/// S1: the training folder is refused when other accounts may write in it, or when it is the
/// data root or one of its protected folders; an owner-only folder and a drive without
/// permissions (exFAT, warned) are accepted.
#[test]
fn the_training_folder_refuses_folders_others_can_write() {
    use crate::private_dir::Openness;
    let root = crate::test_dirs::TempDir::new("train-dir");
    let runs = root.join("runs");
    std::fs::create_dir_all(&runs).unwrap();
    std::fs::create_dir_all(root.join("tools")).unwrap();
    let allow = |raw: &str| -> Result<PathBuf, String> {
        std::path::Path::new(raw)
            .canonicalize()
            .map_err(|_| format!("{raw} does not exist"))
    };
    let raw = runs.display().to_string();
    let with =
        |o: Openness| move |_: &std::path::Path| -> anyhow::Result<Openness> { Ok(o.clone()) };
    let ok = checked_training_dir(Some(&raw), &root, &allow, &with(Openness::Closed)).unwrap();
    assert_eq!(ok, Some(runs.canonicalize().unwrap()));
    let no_acls = checked_training_dir(Some(&raw), &root, &allow, &with(Openness::NoAcls));
    assert!(no_acls.unwrap().is_some());
    let open = Openness::OpenTo(vec!["Users".into(), "Everyone".into()]);
    let e = checked_training_dir(Some(&raw), &root, &allow, &with(open)).unwrap_err();
    assert!(e.to_string().contains("lets Users, Everyone write"), "{e}");
    for bad in [root.to_path_buf(), root.join("tools")] {
        let bad = bad.display().to_string();
        let e =
            checked_training_dir(Some(&bad), &root, &allow, &with(Openness::Closed)).unwrap_err();
        assert!(e.to_string().starts_with("training folder: "), "{e}");
    }
    // The real check: a folder only this account, SYSTEM and Administrators may change (as the
    // user's training folder under the profile is) is accepted.
    let real = || {
        checked_training_dir(
            Some(&raw),
            &root,
            &allow,
            &crate::private_dir::open_to_others,
        )
    };
    #[cfg(windows)]
    {
        let icacls = |args: &[String]| {
            let out = std::process::Command::new("icacls")
                .arg(&runs)
                .args(args)
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
        };
        icacls(&[
            "/inheritance:r".into(),
            "/grant:r".into(),
            "*S-1-5-32-544:(OI)(CI)F".into(),
            "*S-1-5-18:(OI)(CI)F".into(),
            format!("{}:(OI)(CI)F", whoami()),
        ]);
        assert!(real().is_ok(), "{:?}", real());
        // Users with modify: refused.
        icacls(&["/grant".into(), "*S-1-5-32-545:(OI)(CI)M".into()]);
        let e = real().unwrap_err();
        assert!(e.to_string().contains("lets Users write"), "{e}");
    }
    #[cfg(not(windows))]
    assert!(real().is_ok(), "{:?}", real());
}

/// The account of this process as `whoami` names it, for an icacls grant in a test.
#[cfg(windows)]
fn whoami() -> String {
    let out = std::process::Command::new("whoami").output().unwrap();
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

#[test]
fn the_datasets_form_reads_the_queue_forms_buttons() {
    // A saved folder's Remove button inside the queue form: only that folder.
    let f = form(&[
        ("dataset", "/exports/a"),
        ("dataset_path", "/exports/new"),
        ("model", "yolo26n"),
        ("epochs", "50"),
        ("remove", "/exports/a"),
    ]);
    assert_eq!(
        dataset_edit(&f).unwrap(),
        DatasetEdit::Remove(PathBuf::from("/exports/a"))
    );
    // Save folder: the "Another folder" field.
    let f = form(&[
        ("dataset", "/exports/a"),
        ("dataset_path", " /exports/new "),
    ]);
    assert_eq!(
        dataset_edit(&f).unwrap(),
        DatasetEdit::Add(PathBuf::from("/exports/new"))
    );
    // The older form's `add`.
    assert_eq!(
        dataset_edit(&form(&[("add", "/x")])).unwrap(),
        DatasetEdit::Add(PathBuf::from("/x"))
    );
    let e = dataset_edit(&form(&[("dataset_path", ""), ("model", "yolo26n")])).unwrap_err();
    assert!(e.to_string().contains("another folder"), "{e}");
}

#[test]
fn latency_hints_split_into_class_and_text() {
    assert_eq!(
        latency_parts("light: runs anywhere"),
        ("light", "runs anywhere")
    );
    assert_eq!(latency_parts("odd"), ("", "odd"));
}

#[test]
fn use_as_writes_the_default_night_and_verify_models() {
    let dir = crate::test_dirs::TempDir::new("train-use");
    let onnx = dir.join("night-x.onnx");
    std::fs::write(&onnx, vec![1u8; 2048]).unwrap();
    let yaml = dir.join("night-x.yaml");
    std::fs::write(&yaml, "NAMES:\n  - cat\n").unwrap();
    let out = TrainOutput {
        name: "night-x".into(),
        onnx,
        yaml,
        provenance: dir.join("night-x.provenance.json"),
        family: ModelFamilyKind::Yolo26,
        classes: vec!["cat".into()],
        license: "AGPL-3.0".into(),
        heldout: None,
        device: "mps".into(),
        train_seconds: 1.0,
    };
    let mut c = Config::default();
    c.seed_default_model();
    let opts = UseOptions::default();
    apply_use(&mut c, &out, "night", None, &opts).unwrap();
    assert_eq!(c.models[0].night_model.as_deref(), Some("night-x"));
    assert!(
        c.models
            .iter()
            .any(|m| m.effective_name() == "night-x" && m.enabled)
    );
    apply_use(&mut c, &out, "verify", Some("IPcam-general"), &opts).unwrap();
    assert_eq!(c.models[0].verify.as_ref().unwrap().model, "night-x");
    apply_use(&mut c, &out, "default", None, &opts).unwrap();
    assert_eq!(c.default_model.as_deref(), Some("night-x"));
    assert!(apply_use(&mut c, &out, "night", Some("night-x"), &opts).is_err());
    assert!(apply_use(&mut c, &out, "boss", None, &opts).is_err());
    assert!(apply_use(&mut c, &out, "night", Some("nope"), &opts).is_err());
}

#[test]
fn use_as_verifier_asks_before_replacing_and_default_refuses_a_stale_page() {
    let dir = crate::test_dirs::TempDir::new("train-use-as");
    let onnx = dir.join("new-x.onnx");
    std::fs::write(&onnx, vec![1u8; 2048]).unwrap();
    let yaml = dir.join("new-x.yaml");
    std::fs::write(&yaml, "NAMES:\n  - person\n").unwrap();
    let out = TrainOutput {
        name: "new-x".into(),
        onnx,
        yaml,
        provenance: dir.join("new-x.provenance.json"),
        family: ModelFamilyKind::Yolo26,
        classes: vec!["person".into()],
        license: "AGPL-3.0".into(),
        heldout: None,
        device: "mps".into(),
        train_seconds: 1.0,
    };
    let mut c = Config::default();
    c.seed_default_model();
    c.models.push(crate::config::ModelConfig {
        name: Some("checker".into()),
        path: "models/checker.onnx".into(),
        ..Default::default()
    });
    c.models[0].verify = Some(crate::verify::VerifyConfig::with_model("checker"));
    let default = UseOptions::default();
    let e = apply_use(&mut c, &out, "verify", Some("IPcam-general"), &default).unwrap_err();
    assert!(e.to_string().contains("checker already verifies"), "{e}");
    assert_eq!(c.models[0].verify.as_ref().unwrap().model, "checker");
    let yes = UseOptions {
        replace_verifier: Some("checker".into()),
        ..Default::default()
    };
    apply_use(&mut c, &out, "verify", Some("IPcam-general"), &yes).unwrap();
    assert_eq!(c.models[0].verify.as_ref().unwrap().model, "new-x");
    // The preview showed another default: nothing is switched on stale facts.
    let stale = UseOptions {
        expect_current: Some("checker".into()),
        ..Default::default()
    };
    let e = apply_use(&mut c, &out, "default", None, &stale).unwrap_err();
    assert!(e.to_string().contains("changed to IPcam-general"), "{e}");
    assert_eq!(c.default_model, None);
    let msg = apply_use(&mut c, &out, "default", None, &UseOptions::default()).unwrap();
    assert!(msg.contains("new-x is now the default model"), "{msg}");
    let p = c.previous_default.as_ref().unwrap();
    assert_eq!(p.model, "IPcam-general");
}

#[tokio::test]
async fn the_home_and_training_pages_offer_revert_and_revert_applies() {
    use crate::config::PreviousDefault;
    use crate::server::test_util::{call, get_text, post_form, test_state_with};
    let _queue = QUEUE_TEST_LOCK.lock().await;
    let root = crate::test_dirs::TempDir::new("train-rev");
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| {
        c.download_dir = Some(r2);
        c.default_model = Some("<b>evil</b>".into());
        c.previous_default = Some(PreviousDefault {
            model: "ipcam-general".into(),
            default_model: Some("ipcam-general".into()),
            switched_to: "<b>evil</b>".into(),
            at: "2026-11-05T10:00:00Z".into(),
            ..Default::default()
        });
    });
    for page in ["/", "/train/models"] {
        let (_, html) = get_text(&state, page).await;
        assert!(html.contains("Revert to ipcam-general"), "{page}");
        assert!(html.contains("action=\"/train/models/revert\""), "{page}");
        assert!(
            !html.contains("switched from <code>ipcam-general</code> to <code><b>"),
            "{page}"
        );
    }
    let (_, _, b) = call(&state, post_form("/train/models/revert", "", true)).await;
    let html = String::from_utf8(b).unwrap();
    assert!(html.contains("Back to ipcam-general"), "{html}");
    assert_eq!(
        state.config_read().default_model.as_deref(),
        Some("ipcam-general")
    );
    let (_, html) = get_text(&state, "/").await;
    assert!(
        html.contains("Revert to &#60;b&#62;evil") || html.contains("Revert to &lt;b&gt;evil"),
        "the undo of the undo"
    );
    // A record that cannot be used can be dropped.
    let (_, _, _) = call(&state, post_form("/train/models/revert", "forget=1", true)).await;
    assert_eq!(state.config_read().previous_default, None);
    let (_, _, b) = call(&state, post_form("/train/models/revert", "", true)).await;
    assert!(
        String::from_utf8(b)
            .unwrap()
            .contains("Not reverted: no default switch")
    );
    // The preview of an unknown run says what to do.
    let (s, text) = get_text(&state, "/v1/train/switch-preview?id=nope").await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert!(text.contains("no run nope"), "{text}");
}

#[tokio::test]
async fn the_poll_answer_is_the_light_one_only_when_asked_and_jobs_carry_tasks() {
    use crate::server::test_util::{get_text, test_state_with};
    let _queue = QUEUE_TEST_LOCK.lock().await;
    let root = crate::test_dirs::TempDir::new("train-poll");
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r2));
    let get = |path: &'static str| {
        let state = state.clone();
        async move {
            let (s, text) = get_text(&state, path).await;
            assert_eq!(s, StatusCode::OK, "{path}: {text}");
            serde_json::from_str::<serde_json::Value>(&text).unwrap()
        }
    };
    let full = get("/v1/train").await;
    assert!(full.get("capability").is_some() && full.get("metrics").is_some());
    let first = get("/v1/train?poll=1").await;
    assert!(first.get("capability").is_none(), "{first}");
    assert!(first.get("metrics").is_some() && first.get("runs").is_some());
    let next = get("/v1/train?poll=1&have=").await;
    assert!(next.get("metrics").is_none() && next.get("tasks").is_some());
    // poll=0 is the full answer.
    assert!(get("/v1/train?poll=0").await.get("capability").is_some());
    let jobs = get("/v1/train/jobs").await;
    assert!(jobs.get("task").is_none() && jobs["jobs"].get("active").is_some());
    let jobs = get("/v1/train/jobs?task=nope&tasks=busy").await;
    assert!(jobs["task"].is_null() && jobs["tasks"].is_array(), "{jobs}");
}

#[tokio::test]
async fn the_page_and_json_render_and_bad_forms_say_why() {
    use crate::server::test_util::{call, get_text, post_form, test_state_with};
    let _queue = QUEUE_TEST_LOCK.lock().await;
    let root = crate::test_dirs::TempDir::new("train-page");
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r2));
    let (s, page) = get_text(&state, "/train/train").await;
    assert_eq!(s, StatusCode::OK);
    assert!(
        page.contains("<a href=\"/train/train\" aria-current=\"page\">"),
        "nav"
    );
    assert!(page.contains("This machine"));
    assert!(page.contains("/static/train-train.js"));
    let (s, json) = get_text(&state, "/v1/train").await;
    assert_eq!(s, StatusCode::OK);
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(
        v["capability"]["families"].as_array().unwrap().len() == 6,
        "{v}"
    );
    assert!(v["runs"].as_array().unwrap().is_empty());
    // No model ticked: refused before anything is queued.
    let (_, _, b) = call(
        &state,
        post_form("/train/train/queue", "dataset=%2Fx", true),
    )
    .await;
    let html = String::from_utf8(b).unwrap();
    assert!(
        html.contains("Not queued") || html.contains("not available"),
        "{html}"
    );
    let (_, _, b) = call(
        &state,
        post_form("/train/models/use", "id=nope&role=night", true),
    )
    .await;
    assert!(String::from_utf8(b).unwrap().contains("no run nope"));
    let (_, _, b) = call(
        &state,
        post_form("/train/train/datasets", "add=%2Fno%2Fsuch%2Fdir", true),
    )
    .await;
    assert!(String::from_utf8(b).unwrap().contains("Not saved"));
    // Save folder from the queue form, with its other fields: the same check.
    let (_, _, b) = call(
        &state,
        post_form(
            "/train/train/datasets",
            "dataset_path=%2Fno%2Fsuch%2Fdir&model=yolo26n&epochs=50&save=1",
            true,
        ),
    )
    .await;
    assert!(String::from_utf8(b).unwrap().contains("Not saved"));
    assert!(state.config_read().training.datasets.is_empty());
    // A real export folder is saved, then removed by its button.
    let export = root.join("exports/review-1");
    std::fs::create_dir_all(&export).unwrap();
    std::fs::write(export.join("classes.txt"), "person\n").unwrap();
    let enc = crate::server::encode_uri_component(&export.display().to_string());
    let (_, _, b) = call(
        &state,
        post_form(
            "/train/train/datasets",
            &format!("dataset_path={enc}&model=yolo26n"),
            true,
        ),
    )
    .await;
    let html = String::from_utf8(b).unwrap();
    assert!(!html.contains("Not saved"), "{html}");
    assert_eq!(
        state.config_read().training.datasets,
        [crate::server::browse::plain(
            &export.canonicalize().unwrap()
        )]
    );
    let enc = crate::server::encode_uri_component(
        &crate::server::browse::plain(&export.canonicalize().unwrap())
            .display()
            .to_string(),
    );
    // Enter in a text field of the queue form submits its first submit button (HTML's implicit
    // submission): Queue training, never a folder's Remove, which posts its own form. Where
    // training is not available (no supported GPU, as on CI's Linux and Windows runners) the
    // form only saves folders, so Enter saves the typed one.
    let first = default_submit(&html, "id=\"train\"");
    if html.contains("id=\"train-queue\"") {
        assert_eq!(first, "Queue training", "{html}");
    } else {
        assert!(
            html.contains("Training is not available on this machine"),
            "{html}"
        );
        assert_eq!(first, "Save folder", "{html}");
    }
    assert!(
        html.contains("form=\"train-datasets-form\" name=\"remove\""),
        "{html}"
    );
    assert!(html.contains("<form method=\"post\" action=\"/train/train/datasets\" id=\"train-datasets-form\" hidden></form>"));
    // The Remove button's own form posts nothing but the button.
    let (_, _, _) = call(
        &state,
        post_form("/train/train/datasets", &format!("remove={enc}"), true),
    )
    .await;
    assert!(state.config_read().training.datasets.is_empty());
    // Queue: a dataset the page did not offer, outside the browsable folders, is refused
    // and named; so is an install folder outside them.
    let (_, _, b) = call(
        &state,
        post_form(
            "/train/train/queue",
            "model=yolo26n&dataset=%2Fno%2Fsuch%2Fexport",
            true,
        ),
    )
    .await;
    let html = String::from_utf8(b).unwrap();
    // Refused either way: outside the roots, or (Windows: drive-relative, so under the
    // data root) not found.
    assert!(
        html.contains("Not queued: datasets: ") && html.contains("/no/such/export"),
        "{html}"
    );
    let (_, _, b) = call(
        &state,
        post_form(
            "/train/train/queue",
            &format!("model=yolo26n&dataset={enc}&install_dir=%2Fno%2Fsuch%2Fdir"),
            true,
        ),
    )
    .await;
    let html = String::from_utf8(b).unwrap();
    assert!(
        html.contains("Not queued: install the model in: "),
        "{html}"
    );
    // The training folder: shown, set to a folder under the data root, back to the default
    // (once the process's queue is idle: another test's job may still run).
    assert!(page.contains("action=\"/train/train/dir\""));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    while started_queue().is_some_and(|s| s.busy()) {
        assert!(std::time::Instant::now() < deadline, "the queue stays busy");
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    let runs = root.join("my-runs");
    std::fs::create_dir_all(&runs).unwrap();
    let (s, _, b) = call(
        &state,
        post_form("/train/train/dir", "training_dir=my-runs", true),
    )
    .await;
    let html = String::from_utf8(b).unwrap();
    assert_eq!(s, StatusCode::OK);
    assert!(html.contains("stay there (not moved)"), "{html}");
    let runs = crate::server::browse::plain(&runs.canonicalize().unwrap());
    assert_eq!(state.config_read().training.dir, Some(runs.clone()));
    assert_eq!(crate::training::training_dir(&state.config_read()), runs);
    let (_, _, b) = call(
        &state,
        post_form("/train/train/dir", "training_dir=%2Fno%2Fsuch%2Fdir", true),
    )
    .await;
    assert!(
        String::from_utf8(b)
            .unwrap()
            .contains("Not saved: training folder: ")
    );
    assert!(state.config_read().training.dir.is_some());
    let (_, _, _) = call(&state, post_form("/train/train/dir", "training_dir=", true)).await;
    assert_eq!(state.config_read().training.dir, None);
}

/// A running job shows Pause and Cancel, a paused one Resume and Cancel; the JSON says
/// `paused`; pausing a job that is not on the queue's thread is refused.
#[tokio::test]
async fn metric_columns_are_listed_saved_and_checked() {
    use crate::server::test_util::{REMOTE, call, from_peer, get_text, test_state_with};
    use axum::body::Body;
    use axum::http::{Request, header};
    let root = crate::test_dirs::TempDir::new("train-cols");
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r2));
    let post = |body: &str| {
        Request::post("/v1/train/metric-columns")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    };
    let json = |b: Vec<u8>| -> serde_json::Value { serde_json::from_slice(&b).unwrap() };
    let (s, text) = get_text(&state, "/v1/train").await;
    assert_eq!(s, StatusCode::OK);
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        v["metric_columns"],
        serde_json::json!([
            "map",
            "map50",
            "iou",
            "f1",
            "f2",
            "precision",
            "recall",
            "loss"
        ])
    );
    let metrics = v["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), crate::training::progress::METRICS.len());
    let map = metrics.iter().find(|m| m["id"] == "map").unwrap();
    assert_eq!(map["label"], "mAP 50-95");
    assert_eq!(map["short"], "mAP");
    assert_eq!(map["higher_better"], true);
    assert_eq!(map["format"], "fixed3");

    // Saved (trimmed), raw names allowed, answered and served.
    let (s, _, b) = call(
        &state,
        post(r#"{"columns": [" f2 ", "map", "val/AP/raccoon"]}"#),
    )
    .await;
    let v = json(b);
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["success"], true);
    assert_eq!(
        v["columns"],
        serde_json::json!(["f2", "map", "val/AP/raccoon"])
    );
    assert_eq!(
        state.config_read().training.metric_columns,
        ["f2", "map", "val/AP/raccoon"]
    );
    let (_, text) = get_text(&state, "/v1/train").await;
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        v["metric_columns"],
        serde_json::json!(["f2", "map", "val/AP/raccoon"])
    );

    // Bad lists: 400, nothing changes.
    let too_many: Vec<String> = (0..21).map(|i| format!("m{i}")).collect();
    for bad in [
        r#"{"columns": []}"#.to_string(),
        r#"{"columns": ["map", ""]}"#.to_string(),
        r#"{"columns": ["map", "map"]}"#.to_string(),
        format!(r#"{{"columns": ["{}"]}}"#, "x".repeat(65)),
        serde_json::json!({ "columns": too_many }).to_string(),
        r#"{"columns": "map"}"#.to_string(),
    ] {
        let (s, _, b) = call(&state, post(&bad)).await;
        let v = json(b);
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}: {v}");
        assert_eq!(v["success"], false);
        assert!(v["message"].as_str().is_some_and(|m| !m.is_empty()));
    }
    assert_eq!(
        state.config_read().training.metric_columns,
        ["f2", "map", "val/AP/raccoon"]
    );
    // Not JSON: 415.
    let form = Request::post("/v1/train/metric-columns")
        .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
        .body(Body::from("columns=map"))
        .unwrap();
    let (s, _, _) = call(&state, form).await;
    assert_eq!(s, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    // Over the small-body cap: a JSON 413 (axum's plain-text one before).
    let big = format!(
        r#"{{"columns": ["{}"]}}"#,
        "x".repeat(crate::server::review::SMALL_BODY_LIMIT)
    );
    let (s, _, b) = call(&state, post(&big)).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(json(b)["success"], false);
    // Admin only: a request that is not signed in is refused.
    let (s, _, _) = call(
        &state,
        crate::server::test_util::anonymous(from_peer(post(r#"{"columns": ["map"]}"#), REMOTE)),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    // The default list is stored as empty (not written to the config file).
    let (s, _, _) = call(
        &state,
        post(r#"{"columns": ["map", "map50", "iou", "f1", "f2", "precision", "recall", "loss"]}"#),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(state.config_read().training.metric_columns.is_empty());
}

#[tokio::test]
async fn busy_jobs_show_pause_resume_and_cancel() {
    use crate::server::test_util::{call, get_text, post_form, test_state_with};
    use crate::training::task::{TaskKind, TaskRecord};
    let root = crate::test_dirs::TempDir::new("train-pause");
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r2));
    let _queue = own_queue(&state).await;
    let svc = service(&Shared::from(state.clone()));
    let rec = |id: &str, st: RunState| TaskRecord {
        id: id.into(),
        kind: TaskKind::Autolabel,
        title: format!("auto-label {id}"),
        created: String::new(),
        state: st,
        stage: Some("labelling".into()),
        step: 2,
        steps: 3,
        percent: 40,
        detail: "5 of 9 frames".into(),
        log: vec![],
        summary: None,
        result: None,
        error: None,
        finished: None,
        after: None,
        uses: Vec::new(),
    };
    let (run, paused) = ("pause-test-running", "pause-test-paused");
    svc.put_task_record(rec(run, RunState::Running));
    svc.put_task_record(rec(paused, RunState::Paused));
    let (s, page) = get_text(&state, "/train/jobs").await;
    assert_eq!(s, StatusCode::OK);
    let row = |id: &str| {
        let i = page
            .find(&format!("data-task=\"{id}\""))
            .expect("the job's row");
        let j = i + page[i..].find("</tr>").unwrap();
        page[i..j].to_string()
    };
    let (r, p) = (row(run), row(paused));
    let shown = |form: &str| {
        format!("action=\"/train/jobs/{form}\" class=\"inline\" data-field=\"{form}\">")
    };
    let hidden = |form: &str| {
        format!("action=\"/train/jobs/{form}\" class=\"inline\" data-field=\"{form}\" hidden>")
    };
    assert!(
        r.contains(&shown("pause")) && r.contains(&hidden("resume")),
        "{r}"
    );
    assert!(
        p.contains(&hidden("pause")) && p.contains(&shown("resume")),
        "{p}"
    );
    assert!(r.contains("/train/jobs/cancel") && p.contains("/train/jobs/cancel"));
    assert!(p.contains("paused (labelling 2/3): 5 of 9 frames"), "{p}");
    assert!(r.contains("GPU memory stays in use"), "the tooltip");
    let (_, json) = get_text(&state, "/v1/train").await;
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    let st = v["tasks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["id"] == paused)
        .map(|t| t["state"].clone());
    assert_eq!(st, Some(serde_json::json!("paused")));
    // Not the job on the queue's thread: nothing to pause or resume.
    let (s, _, b) = call(
        &state,
        post_form("/train/jobs/pause", &format!("id={run}"), true),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(String::from_utf8(b).unwrap().contains("No running job"));
    let (_, _, b) = call(
        &state,
        post_form("/train/jobs/resume", &format!("id={paused}"), true),
    )
    .await;
    assert!(String::from_utf8(b).unwrap().contains("No paused job"));
    // Finish now: only a training run on the queue's thread.
    for id in [run, "no-such-run"] {
        let (s, _, b) = call(
            &state,
            post_form("/train/jobs/finish", &format!("id={id}"), true),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        let b = String::from_utf8(b).unwrap();
        assert!(b.contains("Not finished:"), "{id}");
    }
    for id in [run, paused] {
        svc.put_task_record(rec(id, RunState::Cancelled));
        svc.remove(id).unwrap();
    }
}

#[test]
fn scenes_times_models_queue_a_comparison_group() {
    let f = form(&[
        ("model", "yolo26n"),
        ("model", "rfdetr-nano"),
        ("scene", "day"),
        ("scene", "night+ir"),
        ("scene", "all"),
        ("scene", "ir+night"),
        ("scene", ""),
    ]);
    let (reqs, name) = requests_from_form(&f, &mac(), &Default::default()).unwrap();
    assert_eq!(name, None);
    let got: Vec<(String, &str)> = reqs
        .iter()
        .map(|r| (r.recipe.label(), r.scene.as_str()))
        .collect();
    assert_eq!(
        got,
        [
            ("yolo26n".to_string(), "day"),
            ("yolo26n".to_string(), "night+ir"),
            ("yolo26n".to_string(), "all"),
            ("rfdetr-nano".to_string(), "day"),
            ("rfdetr-nano".to_string(), "night+ir"),
            ("rfdetr-nano".to_string(), "all"),
        ]
    );
    let group = reqs[0].compare_group.clone().unwrap();
    assert!(group.starts_with("cmp-") && group.len() == "cmp-20261027-120000".len());
    assert!(
        reqs.iter()
            .all(|r| r.compare_group.as_ref() == Some(&group))
    );
    // Every run gets its own default name within the same stamp.
    let mut names: Vec<String> = reqs
        .iter()
        .map(|r| r.recipe.default_name(r.scene.label(), "20261027-1200"))
        .collect();
    assert_eq!(
        names[..3],
        [
            "day-yolo26n-20261027-1200",
            "night-yolo26n-20261027-1200",
            "custom-yolo26n-20261027-1200"
        ]
    );
    names.sort();
    names.dedup();
    assert_eq!(names.len(), 6);
    // One scene: no group, even with several models; none ticked = all.
    let (reqs, _) = requests_from_form(
        &form(&[
            ("model", "yolo26n"),
            ("model", "yolo26s"),
            ("scene", "night"),
        ]),
        &mac(),
        &Default::default(),
    )
    .unwrap();
    assert!(reqs.iter().all(|r| r.compare_group.is_none()));
    assert_eq!(reqs[0].scene, SceneFilter::new(false, true, false));
    let (reqs, _) =
        requests_from_form(&form(&[("model", "yolo26n")]), &mac(), &Default::default()).unwrap();
    assert_eq!(reqs[0].scene, SceneFilter::ALL_SCENES);
    assert_eq!(reqs[0].compare_group, None);
    // A typed name: one run only, scenes included.
    let e = requests_from_form(
        &form(&[
            ("model", "yolo26n"),
            ("scene", "day"),
            ("scene", "all"),
            ("name", "x"),
        ]),
        &mac(),
        &Default::default(),
    )
    .unwrap_err();
    assert!(e.to_string().contains("one run only"), "{e}");
    let (reqs, name) = requests_from_form(
        &form(&[("model", "yolo26n"), ("scene", "day"), ("name", "x")]),
        &mac(),
        &Default::default(),
    )
    .unwrap();
    assert_eq!((reqs.len(), name.as_deref()), (1, Some("x")));
    let e = requests_from_form(
        &form(&[("model", "yolo26n"), ("scene", "dusk")]),
        &mac(),
        &Default::default(),
    )
    .unwrap_err();
    assert!(e.to_string().starts_with("scene: 'dusk'"), "{e}");
}

#[test]
fn classes_repeat_or_comma_and_excluded_parses() {
    let (reqs, _) = requests_from_form(
        &form(&[
            ("model", "yolo26n"),
            ("classes", "person"),
            ("classes", "car, dog"),
            ("classes", " person "),
            ("classes", ""),
            ("excluded", "drop-frame"),
        ]),
        &mac(),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        reqs[0].classes.as_deref(),
        Some(&["person".to_string(), "car".into(), "dog".into()][..])
    );
    assert_eq!(reqs[0].excluded, Excluded::DropFrame);
    let (reqs, _) =
        requests_from_form(&form(&[("model", "yolo26n")]), &mac(), &Default::default()).unwrap();
    assert_eq!(reqs[0].classes, None);
    assert_eq!(reqs[0].excluded, Excluded::Background);
    let e = requests_from_form(
        &form(&[("model", "yolo26n"), ("excluded", "maybe")]),
        &mac(),
        &Default::default(),
    )
    .unwrap_err();
    assert!(
        e.to_string()
            .starts_with("objects of unticked classes: 'maybe'"),
        "{e}"
    );
}

#[test]
fn rename_repeats_or_commas_and_empty_to_drops() {
    let (reqs, _) = requests_from_form(
        &form(&[
            ("model", "yolo26n"),
            ("model", "yolo26s"),
            ("scene", "day"),
            ("scene", "night"),
            ("seeds", "2"),
            ("rename", "truck=car"),
            ("rename", "van = car, tree="),
            ("rename", "truck=bus"),
            ("rename", ""),
        ]),
        &mac(),
        &Default::default(),
    )
    .unwrap();
    // Every model x scene x seed request carries the merges; a later duplicate wins.
    assert_eq!(reqs.len(), 8);
    for r in &reqs {
        assert_eq!(
            r.rename,
            BTreeMap::from([
                ("truck".to_string(), "bus".to_string()),
                ("van".to_string(), "car".to_string()),
                ("tree".to_string(), String::new()),
            ])
        );
    }
    let (reqs, _) =
        requests_from_form(&form(&[("model", "yolo26n")]), &mac(), &Default::default()).unwrap();
    assert!(reqs[0].rename.is_empty());
    let e = requests_from_form(
        &form(&[("model", "yolo26n"), ("rename", "truck=car, =x")]),
        &mac(),
        &Default::default(),
    )
    .unwrap_err();
    assert_eq!(e.to_string(), "class merges: '=x' is not from=to");
    let e = rename_of(&form(&[("rename", "truck")])).unwrap_err();
    assert!(e.to_string().starts_with("class merges: 'truck'"), "{e}");
}

#[test]
fn mixed_renames_warn_in_a_comparison_and_equal_ones_do_not() {
    let mk = |rename: &[(&str, &str)]| {
        let mut r = crate::training::compare::CompareRun {
            name: "n".into(),
            model: "yolo26n".into(),
            scene: SceneFilter::ALL_SCENES,
            classes: vec!["car".into()],
            rename: rename
                .iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect(),
            excluded: Excluded::Background,
            ignore: None,
            negative_share: None,
            static_cap: None,
            workers: None,
            balance: Default::default(),
            best_epoch: None,
            stopped_epoch: None,
            seed: None,
            select_metric: Default::default(),
            select_classes: None,
            bench: None,
        };
        r.name = format!("r{}", rename.len());
        r
    };
    let merged = [("truck", "car")];
    let c = compare::compare(&[mk(&merged), mk(&merged), mk(&[])]);
    assert!(
        c.warnings
            .iter()
            .any(|w| w.contains("merge classes differently")
                && w.contains("truck \u{2192} car on 2 of 3")),
        "{:?}",
        c.warnings
    );
    for runs in [[mk(&merged), mk(&merged)], [mk(&[]), mk(&[])]] {
        let c = compare::compare(&runs);
        assert!(
            !c.warnings.iter().any(|w| w.contains("merge classes")),
            "{:?}",
            c.warnings
        );
    }
    assert_eq!(merges_text(&BTreeMap::new()), "");
    assert_eq!(
        merges_text(&BTreeMap::from([
            ("truck".to_string(), "car".to_string()),
            ("tree".to_string(), String::new()),
        ])),
        "merged: truck \u{2192} car; dropped: tree"
    );
}

fn truck_export(dir: &std::path::Path) {
    std::fs::create_dir_all(dir.join("images")).unwrap();
    std::fs::create_dir_all(dir.join("labels")).unwrap();
    std::fs::write(dir.join("classes.txt"), "person\ncar\ntruck\n").unwrap();
    for cam in ["a", "b", "c"] {
        for i in 0..12 {
            let stem = format!("day.{cam}.2026-10-01.f{i}");
            std::fs::write(dir.join("images").join(format!("{stem}.jpg")), b"x").unwrap();
            let label = match i % 3 {
                0 => "1 0.5 0.5 0.2 0.4\n",
                1 => "2 0.5 0.5 0.2 0.4\n",
                _ => "0 0.5 0.5 0.2 0.4\n",
            };
            std::fs::write(dir.join("labels").join(format!("{stem}.txt")), label).unwrap();
        }
    }
}

#[tokio::test]
async fn merged_classes_count_in_the_preview_and_the_class_list() {
    use crate::server::test_util::{call, get_text, post_form, test_state_with};
    let root = crate::test_dirs::TempDir::new("train-mrg");
    let export = root.join("exports/review-1");
    truck_export(&export);
    let (r2, e2) = (root.to_path_buf(), export.clone());
    let state = test_state_with(move |c| {
        c.download_dir = Some(r2);
        c.training.datasets = vec![e2];
    });
    let enc = crate::server::encode_uri_component(&export.display().to_string());
    let total = |v: &serde_json::Value, name: &str| -> Option<u64> {
        v["runs"][0]["preflight"]["classes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == name)
            .map(|c| {
                ["train", "valid", "heldout"]
                    .iter()
                    .map(|k| c[*k].as_u64().unwrap())
                    .sum()
            })
    };
    let preview = |extra: &str| {
        let state = &state;
        let body = format!("dataset={enc}&scene=all{extra}");
        async move {
            let (s, _, b) = call(state, post_form("/v1/train/balance-preview", &body, false)).await;
            assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
            serde_json::from_slice::<serde_json::Value>(&b).unwrap()
        }
    };
    let plain = preview("").await;
    let (car0, truck0) = (
        total(&plain, "car").unwrap(),
        total(&plain, "truck").unwrap(),
    );
    assert!(car0 > 0 && truck0 > 0, "{plain}");
    let merged = preview("&rename=truck%3Dcar").await;
    assert_eq!(total(&merged, "car"), Some(car0 + truck0), "{merged}");
    assert_eq!(total(&merged, "truck"), None, "{merged}");
    // The dataset's drive is gone, and with it the list of days held out for good: the page is
    // answered, with the reason in the plan's place.
    let gone = root.join("drive/frames");
    let (r2, e2, g2) = (root.to_path_buf(), export.clone(), gone.clone());
    let unplugged = test_state_with(move |c| {
        c.download_dir = Some(r2);
        c.training.datasets = vec![e2];
        c.collect.review_dir = Some(g2);
    });
    let body = format!("dataset={enc}&scene=all");
    let (s, _, b) = call(
        &unplugged,
        post_form("/v1/train/balance-preview", &body, false),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
    let why = v["runs"][0]["error"].as_str().unwrap();
    assert!(
        why.contains(&gone.display().to_string()) && why.contains("none starts until"),
        "{v}"
    );
    assert!(
        v["runs"][0]["report"].is_null() && v["success"] == true,
        "{v}"
    );

    // The class picker's answer: car summed, truck out of the order, kept as a source.
    let (s, text) = get_text(
        &state,
        &format!("/v1/train/dataset-classes?dataset={enc}&rename=truck%3Dcar"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{text}");
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    let car = v["classes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "car")
        .unwrap();
    assert_eq!(car["boxes"], 24);
    assert!(
        v["classes"]
            .as_array()
            .unwrap()
            .iter()
            .all(|c| c["name"] != "truck")
    );
    assert_eq!(v["order"], serde_json::json!(["person", "car"]));
    assert_eq!(
        v["source_classes"],
        serde_json::json!([
            {"name": "person", "boxes": 12},
            {"name": "car", "boxes": 12},
            {"name": "truck", "boxes": 12},
        ])
    );
    // A dropped class leaves the order too; a bad merge is a 400 naming it.
    let (_, text) = get_text(
        &state,
        &format!("/v1/train/dataset-classes?dataset={enc}&rename=truck%3D"),
    )
    .await;
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["order"], serde_json::json!(["person", "car"]));
    let (s, text) = get_text(
        &state,
        &format!("/v1/train/dataset-classes?dataset={enc}&rename=%3Dcar"),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{text}");
    assert!(
        text.contains("class merges: '=car' is not from=to"),
        "{text}"
    );
}

/// N133: while a `train` command of another process trains, the page shows its run as busy, with the
/// buttons. They answer whose it is, also before this process's queue has started, never that there
/// is no such run.
#[tokio::test]
async fn the_buttons_of_another_processes_run_say_whose_it_is() {
    use crate::server::test_util::{call, post_form, test_state_with};
    use crate::training::task::{QueueLock, queue_lock_file};
    let empty_slot =
        || stop_for_exit(std::time::Instant::now() + std::time::Duration::from_secs(10));
    /// The next test finds no queue left that is a guest of this one's folder.
    struct AtEnd<F: Fn()>(F);
    impl<F: Fn()> Drop for AtEnd<F> {
        fn drop(&mut self) {
            (self.0)();
        }
    }
    let root = crate::test_dirs::TempDir::new("foreign-run");
    let r = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r));
    let _queue = own_queue(&state).await;
    let _at_end = AtEnd(empty_slot);
    empty_slot();
    let runs = crate::training::runs_file(&state.config_read());
    let folder = runs.parent().unwrap();
    let _owner = QueueLock::try_take(&queue_lock_file(&runs), std::time::Duration::from_secs(10))
        .unwrap()
        .expect("the stopped queue let the folder go");
    let mut rec = record("r1", SceneFilter::ALL_SCENES, None, RunState::Running, None);
    rec.run_dir = folder.join("r1");
    std::fs::write(&runs, serde_json::to_vec(&[rec]).unwrap()).unwrap();
    for started in [false, true] {
        if started {
            assert!(service(&Shared::from(state.clone())).foreign_owner());
        }
        assert_eq!(
            started_queue().is_some(),
            started,
            "a test uses the queue without QUEUE_TEST_LOCK"
        );
        let ctrl_c = "Ctrl+C in that command cancels all of them";
        // Ctrl+C alone would lose the training that Finish now is to keep.
        let finish = format!(
            "While the run trains, create the file {}: the run ends after its current epoch and \
             makes a model of its best one. {ctrl_c}, and a cancelled training makes no model.",
            crate::training::job::stop_file(&folder.join("r1")).display()
        );
        let ctrl_c = format!("{ctrl_c}.");
        for (action, not_done, instead) in [
            ("cancel", "Not cancelled", &ctrl_c),
            ("finish", "Not finished", &finish),
            ("pause", "Not paused", &ctrl_c),
            ("resume", "Not resumed", &ctrl_c),
        ] {
            let url = format!("/train/jobs/{action}");
            let (s, _, b) = call(&state, post_form(&url, "id=r1", true)).await;
            assert_eq!(s, StatusCode::OK);
            let html = String::from_utf8(b).unwrap();
            let why = format!(
                "{not_done}: another blue-onyx-prism process (a `train` command) is using the \
                 training folder {}, so this page cannot act on its jobs. {instead}",
                folder.display()
            );
            assert!(html.contains(&why), "{action}, started: {started}: {html}");
        }
    }
}

/// A refused queue form leaves the queue as it was: a started one owns the folder, and `train` commands
/// are refused from then on. Refused here at the plan: no dataset, or no GPU to train on.
#[tokio::test]
async fn a_refused_form_does_not_start_the_queue() {
    use crate::server::test_util::{call, post_form, test_state_with};
    let root = crate::test_dirs::TempDir::new("refused-form");
    let r = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r));
    let _queue = own_queue(&state).await;
    stop_for_exit(std::time::Instant::now() + std::time::Duration::from_secs(10));
    let form = post_form("/train/train/queue", "model=yolo26n&confirm_large=1", true);
    let (_, _, b) = call(&state, form).await;
    let html = String::from_utf8(b).unwrap();
    assert!(html.contains("Not queued: "), "{html}");
    assert!(started_queue().is_none());
}

#[test]
fn default_names_get_a_suffix_when_taken() {
    let taken = ["day-yolo26n-1", "day-yolo26n-1-2"];
    let t = |n: &str| taken.contains(&n);
    assert_eq!(unique_name("night-yolo26n-1", t), "night-yolo26n-1");
    assert_eq!(unique_name("day-yolo26n-1", t), "day-yolo26n-1-3");
    assert!(recipe::valid_model_name(&unique_name("day-yolo26n-1", t)).is_ok());
}

/// A tiny export: `person` boxes in day and night frames, `car` in one IR frame.
fn tiny_export(dir: &std::path::Path) {
    std::fs::create_dir_all(dir.join("images")).unwrap();
    std::fs::create_dir_all(dir.join("labels")).unwrap();
    std::fs::write(dir.join("classes.txt"), "person\ncar\nbus\n").unwrap();
    for (stem, labels) in [
        (
            "day.cam1.2026-10-01.a",
            "0 0.5 0.5 0.2 0.4\n0 0.2 0.2 0.1 0.2\n",
        ),
        ("night.cam1.2026-10-02.b", "0 0.5 0.5 0.2 0.4\n"),
        ("ir.cam2.2026-10-02.c", "1 0.5 0.5 0.3 0.2\n"),
        ("plain", ""),
    ] {
        std::fs::write(dir.join("images").join(format!("{stem}.jpg")), b"x").unwrap();
        std::fs::write(dir.join("labels").join(format!("{stem}.txt")), labels).unwrap();
    }
}

#[tokio::test]
async fn dataset_classes_lists_counts_per_scene_and_refuses_other_folders() {
    use crate::server::test_util::{REMOTE, call, from_peer, get_text, test_state_with};
    let root = crate::test_dirs::TempDir::new("train-cls");
    let export = root.join("exports/review-1");
    tiny_export(&export);
    let (r2, e2) = (root.to_path_buf(), export.clone());
    let state = test_state_with(move |c| {
        c.download_dir = Some(r2);
        c.training.datasets = vec![e2];
    });
    let enc = crate::server::encode_uri_component(&export.display().to_string());
    let (s, text) = get_text(
        &state,
        &format!("/v1/train/dataset-classes?dataset={enc}&dataset=%2Fno%2Fsuch%2Fexport"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{text}");
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["success"], true);
    let classes = v["classes"].as_array().unwrap();
    assert_eq!(classes[0]["name"], "person");
    assert_eq!(classes[0]["boxes"], 3);
    assert_eq!(classes[0]["frames"], 2);
    assert_eq!(
        classes[0]["by_scene"],
        serde_json::json!({"day": 2, "night": 1, "ir": 0, "unknown": 0})
    );
    assert_eq!(classes[1]["name"], "car");
    assert_eq!(classes[1]["by_scene"]["ir"], 1);
    // A listed class without a box is still offered; the order is the class list's.
    assert_eq!(classes[2]["name"], "bus");
    assert_eq!(classes[2]["boxes"], 0);
    assert_eq!(v["order"], serde_json::json!(["person", "car", "bus"]));
    assert_eq!(
        v["frames"],
        serde_json::json!({"day": 1, "night": 1, "ir": 1, "unknown": 1})
    );
    // The folder outside the offered and browsable ones is refused and named.
    let errors = v["errors"].as_array().unwrap();
    assert_eq!(errors.len(), 1, "{v}");
    assert_eq!(errors[0]["dataset"], "/no/such/export");
    assert!(errors[0]["message"].as_str().is_some_and(|m| !m.is_empty()));
    // Nothing ticked: nothing listed.
    let (_, text) = get_text(&state, "/v1/train/dataset-classes").await;
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert!(v["classes"].as_array().unwrap().is_empty());
    // Admin only.
    let req = axum::http::Request::get("/v1/train/dataset-classes")
        .body(axum::body::Body::empty())
        .unwrap();
    let (s, _, _) = call(
        &state,
        crate::server::test_util::anonymous(from_peer(req, REMOTE)),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
}

fn scene_ap(v: f64) -> crate::training::job::SceneAp {
    crate::training::job::SceneAp {
        ap50: Some(v + 0.2),
        ap50_95: Some(v),
        images: 10,
        ap_basis: None,
    }
}

/// A run record of comparison `group` (benchmarked with day / night / IR AP when `ap`).
pub(in crate::server) fn record(
    id: &str,
    scene: SceneFilter,
    group: Option<&str>,
    st: RunState,
    ap: Option<(f64, f64, f64)>,
) -> RunRecord {
    use crate::resources::catalog::TrainFamily;
    let request = TrainRequest {
        recipe: TrainRecipe::new(TrainFamily::Yolo26, "n").unwrap(),
        datasets: vec!["/exports/a".into()],
        include_public: false,
        scene,
        classes: Some(vec!["person".into()]),
        rename: Default::default(),
        benchmark_sets: Vec::new(),
        benchmark_devices: Vec::new(),
        allow_large: false,
        install_dir: None,
        gpu: None,
        excluded: Excluded::Background,
        balance: Default::default(),
        compare_group: group.map(str::to_string),
        ignore_memory_check: false,
        train_seed: None,
    };
    let benchmark = ap.map(|(d, n, i)| BenchSummary {
        trained_on_share: None,
        datasets: vec![format!("heldout-{id}")],
        device: Some("ort:coreml".into()),
        ms_p50: Some(10.0 + d),
        ap50: Some(d + 0.2),
        ap50_95: Some(d),
        images: 30,
        by_scene: [
            ("day", d),
            ("night", n),
            ("ir", i),
            ("all", (d + n + i) / 3.0),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), scene_ap(v)))
        .collect(),
        in_scope: Some(scene_ap(d.max(n))),
        heldout_fingerprint: Some("f1".into()),
        heldout_labels: None,
        threshold: Some(0.5),
        person_recall: Some(d),
        vehicle_recall: None,
        empty_frames: Some(40),
        empty_frame_alerts: Some((10.0 * n).round() as usize),
        random: None,
        ap_basis: None,
        person_free_frames: None,
        person_false_alerts: None,
        recall_cells: Default::default(),
    });
    RunRecord {
        baseline: None,
        id: id.into(),
        name: format!("{}-yolo26n-{id}", scene.label()),
        created: String::new(),
        request,
        device: "mps".into(),
        state: st,
        stage: None,
        step: 0,
        steps: 8,
        percent: 0,
        detail: String::new(),
        progress: Some(crate::training::progress::TrainProgress {
            epoch: 27,
            epochs: 100,
            patience: 15,
            stopped: Some(crate::training::progress::Stop {
                reason: "converged".into(),
                epoch: 27,
                best_epoch: 12,
            }),
            ..Default::default()
        }),
        log: Vec::new(),
        dataset: None,
        output: None,
        registered: None,
        benchmark,
        benchmark_error: None,
        error: None,
        finished: None,
        run_dir: PathBuf::from("/runs").join(id),
        retrying: false,
        resources: None,
        drive_went: false,
    }
}

#[test]
fn the_switch_preview_compares_the_default_with_the_trained_model() {
    use crate::server::test_util::test_state_with;
    use crate::training::job::Baseline;
    let root = crate::test_dirs::TempDir::new("train-prev");
    std::fs::create_dir_all(root.join("models")).unwrap();
    let yaml = |name: &str, classes: &str| {
        let p = root.join("models").join(name);
        std::fs::write(&p, format!("NAMES:\n{classes}")).unwrap();
        p
    };
    let old = yaml("old.yaml", "  - person\n  - dog\n");
    let new = yaml("trained.yaml", "  - person\n");
    let onnx = root.join("models/trained.onnx");
    std::fs::write(&onnx, vec![1u8; 2048]).unwrap();
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| {
        c.download_dir = Some(r2);
        c.models[0].classes = Some(old);
        c.models[0].confidence_threshold = Some(0.7);
    });
    let mut rec = record("r1", SceneFilter::DAY, None, RunState::Done, None);
    rec.output = Some(TrainOutput {
        name: "trained".into(),
        onnx,
        yaml: new,
        provenance: root.join("models/trained.provenance.json"),
        family: ModelFamilyKind::Yolo26,
        classes: vec!["person".into()],
        license: "AGPL-3.0".into(),
        heldout: None,
        device: "mps".into(),
        train_seconds: 1.0,
    });
    rec.benchmark = Some(BenchSummary {
        datasets: vec!["heldout-trained".into()],
        images: 20,
        trained_on_share: Some(0.5),
        ..BenchSummary::default()
    });
    rec.baseline = Some(Baseline {
        model: "ipcam-general".into(),
        summary: None,
        note: Some("ipcam-general is not loaded".into()),
        ..Baseline::default()
    });
    // The model is not in the config yet: the preview does not add it.
    let p = crate::server::train::switch::preview_of(&state, &rec).unwrap();
    assert!(
        !state
            .config_read()
            .models
            .iter()
            .any(|m| m.effective_name() == "trained")
    );
    let v = serde_json::to_value(&p).unwrap();
    assert_eq!(v["already_default"], false);
    assert_eq!(
        (v["current"].as_str(), v["new"].as_str()),
        (Some("ipcam-general"), Some("trained"))
    );
    assert_eq!(v["classes"]["lost"], serde_json::json!(["dog"]));
    assert!(
        v["rows"][0]["current"]
            .as_str()
            .unwrap()
            .starts_with("0.70"),
        "{v}"
    );
    assert!(v["copy"]["copied"][0]["value"] == "0.70", "{v}");
    assert!(
        v["no_suggestion"]
            .as_str()
            .unwrap()
            .contains("no benchmark yet"),
        "{v}"
    );
    assert!(v["compare"].as_str().unwrap().contains("not loaded"), "{v}");
    assert!(v["trained_on"].as_str().unwrap().contains("50%"), "{v}");
}

fn group_records() -> Vec<RunRecord> {
    let mut running = record("r9", SceneFilter::DAY, None, RunState::Running, None);
    running.stage = Some(crate::training::job::TrainStage::Train);
    running.progress = Some(crate::training::progress::TrainProgress {
        epoch: 4,
        epochs: 100,
        patience: 15,
        since_best: 1,
        extension: Some(crate::training::progress::ExtensionNotice {
            text: "Early stop reached at epoch 3 (best epoch 2); validation still improving."
                .into(),
            keep_epoch: 2,
            extension: 1,
        }),
        ..Default::default()
    });
    let mut queued = record("r8", SceneFilter::DAY, None, RunState::Queued, None);
    queued.progress = None;
    vec![
        record(
            "old1",
            SceneFilter::DAY,
            Some("cmp-old"),
            RunState::Done,
            Some((0.5, 0.1, 0.1)),
        ),
        record(
            "old2",
            SceneFilter::ALL_SCENES,
            Some("cmp-old"),
            RunState::Done,
            Some((0.4, 0.3, 0.2)),
        ),
        record(
            "a",
            SceneFilter::DAY,
            Some("cmp-new"),
            RunState::Done,
            Some((0.6, 0.2, 0.1)),
        ),
        record(
            "b",
            SceneFilter::NIGHT_IR,
            Some("cmp-new"),
            RunState::Done,
            Some((0.3, 0.5, 0.45)),
        ),
        record(
            "c",
            SceneFilter::ALL_SCENES,
            Some("cmp-new"),
            RunState::Running,
            None,
        ),
        record(
            "solo",
            SceneFilter::DAY,
            Some("cmp-solo"),
            RunState::Done,
            Some((0.1, 0.1, 0.1)),
        ),
        queued,
        running,
    ]
}

#[test]
fn comparison_groups_rows_and_json() {
    let recs = group_records();
    let groups = compare_groups(&recs);
    let names: Vec<&str> = groups.iter().map(|(g, _)| g.as_str()).collect();
    assert_eq!(
        names,
        ["cmp-new", "cmp-old"],
        "newest first, single runs left out"
    );
    let (runs, c) = group_comparison(&recs, "cmp-new").unwrap();
    assert_eq!(runs.len(), 3);
    assert!(c.comparable);
    assert_eq!(c.rows.len(), 4, "3 runs and the routed row");
    assert!(c.rows[3].routed);
    assert_eq!(c.best_per_column["day"], 0);
    assert_eq!(c.best_per_column["night"], 1);
    assert_eq!(c.rows[0].best_epoch, Some(12));
    assert_eq!(c.rows[0].stopped_epoch, Some(27));
    assert_eq!(c.rows[2].day.ap50_95, None, "the running run has no AP yet");
    assert!(group_comparison(&recs, "cmp-none").is_none());
    let cards = compare_cards(&recs);
    assert_eq!(cards.len(), 2);
    assert!(cards[0].open && !cards[1].open);
    let r = &cards[0].rows;
    assert!(r[0].cells[0].best && !r[1].cells[0].best);
    assert_eq!(r[0].cells[0].ap, "0.600");
    assert_eq!(r[0].cells[0].ap50, "0.800");
    assert_eq!(r[0].epochs, "best 12 / stopped 27");
    assert_eq!(r[2].cells[0].ap, "\u{2014}");
    assert_eq!(r[2].state, "running");
    assert!(r[3].routed && !r[3].cells[1].best);
    // Alerting columns: person recall, vehicle recall (none recorded), false alerts, false
    // person alerts (none recorded).
    let texts = |k: usize| -> Vec<&str> { r[k].alerts.iter().map(|a| a.text.as_str()).collect() };
    assert_eq!(texts(0), ["0.60", "\u{2014}", "2/40", "\u{2014}"]);
    assert_eq!(texts(1), ["0.30", "\u{2014}", "5/40", "\u{2014}"]);
    assert!(r[0].alerts[0].best && r[0].alerts[2].best && !r[0].alerts[1].best);
    assert!(!r[1].alerts[0].best && !r[1].alerts[2].best);
    assert_eq!(r[0].alerts[0].title, "recall at threshold 0.50, IoU 0.5");
    assert_eq!(
        r[0].alerts[2].title,
        "2 of 40 frames without any object alerted (5.0%) at threshold 0.50"
    );
    assert_eq!(texts(2), ["\u{2014}"; 4], "the running run");
    assert_eq!(texts(3), ["\u{2014}"; 4], "the routed row");
    // False person alerts, when recorded: the count and what it covers.
    let mut with_person = recs.clone();
    // Records `a` and `b` of the newest group.
    for (k, (a, f)) in [(2, (2, 210)), (3, (5, 200))] {
        let b = with_person[k].benchmark.as_mut().unwrap();
        b.person_false_alerts = Some(a);
        b.person_free_frames = Some(f);
    }
    let cards = compare_cards(&with_person);
    let pr = &cards[0].rows;
    assert_eq!(pr[0].alerts[3].text, "2/210");
    assert_eq!(
        pr[0].alerts[3].title,
        "2 of 210 frames without a person had a person detection (1.0%) at threshold 0.50"
    );
    assert!(pr[0].alerts[3].best && !pr[1].alerts[3].best);
    assert!(r[3].alerts.iter().all(|a| !a.best && a.title.is_empty()));
    // A different held-out set: not comparable, said so.
    let mut recs = recs;
    recs[3].benchmark.as_mut().unwrap().heldout_fingerprint = Some("f2".into());
    let cards = compare_cards(&recs);
    assert!(!cards[0].comparable);
    assert!(!cards[0].warnings.is_empty());
    // The JSON shape.
    let (_, c) = group_comparison(&recs, "cmp-old").unwrap();
    let v = serde_json::to_value(&c).unwrap();
    assert_eq!(v["comparable"], true);
    assert_eq!(v["rows"][0]["day"]["ap50_95"], 0.5);
    assert_eq!(v["best_per_column"]["night"], 1);
    assert_eq!(v["random_column"], false);
    // No random picks: no column.
    assert!(!cards[0].random && cards[0].random_tip.is_empty());
}

/// `group_records` with `n` held-out random picks on the benchmarked runs of `cmp-new`.
fn records_with_random_picks(n: usize) -> Vec<RunRecord> {
    let mut recs = group_records();
    for (id, ap) in [("a", 0.31), ("b", 0.42)] {
        let r = recs.iter_mut().find(|r| r.id == id).unwrap();
        r.benchmark.as_mut().unwrap().random = Some(crate::training::job::SubsetScore {
            images: n,
            gt: 85,
            ap50: Some(ap + 0.2),
            ap50_95: Some(ap),
            recall: Some(0.7),
            ap_basis: None,
        });
    }
    recs
}

#[test]
fn the_random_picks_column_follows_the_fifty_frame_rule() {
    let cards = compare_cards(&records_with_random_picks(60));
    let card = &cards[0];
    assert!(card.random);
    assert_eq!(
        card.random_tip,
        "AP50-95 on held-out frames the queue picked at random (60 frames, 85 objects): \
         nobody chose them, so this is the least biased score. Hidden under 50 frames."
    );
    let (a, b) = (&card.rows[0].random, &card.rows[1].random);
    assert_eq!((a.text.as_str(), b.text.as_str()), ("0.310", "0.420"));
    assert!(!a.best && b.best);
    assert_eq!(
        a.title,
        "AP50-95 on 60 held-out frames picked at random (85 objects), AP50 0.510, recall 0.70 \
         at threshold 0.50"
    );
    // The running run and the routed row: dashes, never the best.
    for r in &card.rows[2..] {
        assert_eq!(r.random.text, "\u{2014}");
        assert!(r.random.title.is_empty() && !r.random.best);
    }
    // Under 50 in a run: hidden.
    let cards = compare_cards(&records_with_random_picks(49));
    assert!(!cards[0].random && cards[0].random_tip.is_empty());
    assert!(!cards[0].rows[1].random.best);
}

#[tokio::test]
async fn the_comparison_card_draws_the_random_picks_column_only_when_shown() {
    use crate::server::test_util::test_state_with;
    let root = crate::test_dirs::TempDir::new("train-rnd");
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r2));
    let render = |recs: Vec<RunRecord>| {
        let page = view_with(
            &state,
            MODELS,
            None,
            None,
            recs,
            crate::training::capability::host_for_tests(),
        )
        .unwrap();
        let i = page.find("id=\"compare\"").expect("the Comparison card");
        page[i..].to_string()
    };
    let shown = render(records_with_random_picks(60));
    assert!(
        shown.contains(
            "<th class=\"num\"><button type=\"button\" class=\"term\" data-tip=\"AP50-95 on \
             held-out frames the queue picked at random (60 frames, 85 objects): nobody chose \
             them, so this is the least biased score. Hidden under 50 frames.\">Random \
             picks</button></th>"
        ),
        "{shown}"
    );
    assert!(
        shown.contains(
            "<td class=\"num best-val\"><button type=\"button\" class=\"term\" \
             data-tip=\"AP50-95 on 60 held-out frames picked at random (85 objects), AP50 \
             0.620, recall 0.70 at threshold 0.50\">0.420</button></td>"
        ),
        "{shown}"
    );
    // The header and the run rows keep the same number of cells.
    let section = shown.split("cmp-old").next().unwrap();
    let heads = section.matches("<th>").count() + section.matches("<th class").count();
    let row = section.split("<tbody>").nth(1).unwrap();
    let first = row.split("</tr>").next().unwrap();
    assert_eq!(first.matches("<td").count(), heads, "{first}");
    let hidden = render(records_with_random_picks(49));
    assert!(!hidden.contains(">Random picks</button>"), "{hidden}");
    assert!(!hidden.contains("picked at random ("), "{hidden}");
}

#[tokio::test]
async fn a_failed_run_shows_its_warnings_files_and_retry_export() {
    use crate::server::test_util::{call, post_form, test_state_with};
    // The retry route moves the process's queue to this test's folder.
    let _queue = QUEUE_TEST_LOCK.lock().await;
    let root = crate::test_dirs::TempDir::new("train-retry");
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r2));
    let mut recs = group_records();
    let dir = root.join("training").join("r9");
    let r9 = recs.iter_mut().find(|r| r.id == "r9").unwrap();
    r9.state = RunState::Failed;
    r9.run_dir.clone_from(&dir);
    r9.progress = None;
    r9.dataset = Some(crate::training::service::DatasetCounts {
        warnings: vec!["no frame is held out: <check>".into()],
        ..Default::default()
    });
    std::fs::create_dir_all(dir.join("work/run/weights")).unwrap();
    std::fs::create_dir_all(dir.join("data")).unwrap();
    std::fs::write(dir.join("data/dataset.json"), "{}").unwrap();
    std::fs::write(dir.join("work/run/weights/best.pt"), vec![0u8; 3000]).unwrap();
    let cap = crate::training::capability::host_for_tests();
    let row_of = |recs: &[RunRecord]| {
        let page = view_with(&state, JOBS, None, None, recs.to_vec(), cap.clone()).unwrap();
        let row = page.split("<tr data-run=\"r9\"").nth(1).unwrap();
        row.split("tr-metrics-row").next().unwrap().to_string()
    };
    // The training ledger decides on the button: none for a run it does not know, a finished one, or
    // one that left no checkpoint, whatever the record and the folder say.
    let offered = |recs: &[RunRecord]| row_of(recs).contains("/train/jobs/retry-export");
    assert!(!offered(&recs), "no entry");
    let (folder, work) = (root.join("training"), dir.join("work"));
    let family = recs
        .iter()
        .find(|r| r.id == "r9")
        .unwrap()
        .request
        .recipe
        .family;
    let ledger = crate::training::ledger::Ledger::in_root(&root);
    let file = root.join(crate::training::ledger::FILE);
    ledger.open("r9", &folder, family).unwrap();
    ledger.close("r9", &folder).unwrap();
    assert!(!offered(&recs), "finished");
    std::fs::remove_file(&file).unwrap();
    ledger.open("r9", &folder, family).unwrap();
    ledger.fail("r9", &folder, None).unwrap();
    assert!(!offered(&recs), "no checkpoint");
    std::fs::remove_file(&file).unwrap();
    ledger.open("r9", &folder, family).unwrap();
    assert!(offered(&recs), "not checked yet: the click says what to do");
    let left =
        crate::training::ledger::Checkpoint::read(family.trainer(), &work, &AtomicBool::new(false))
            .unwrap();
    ledger.fail("r9", &folder, left).unwrap();
    let page = view_with(&state, JOBS, None, None, recs.clone(), cap.clone()).unwrap();
    let row = page.split("<tr data-run=\"r9\"").nth(1).unwrap();
    let row = row.split("tr-metrics-row").next().unwrap();
    assert!(
        row.contains("no frame is held out: &#60;check&#62;")
            || row.contains("no frame is held out: &lt;check&gt;"),
        "{row}"
    );
    assert!(!row.contains("data-field=\"warnings\" hidden"), "{row}");
    // A failed row: its state a red chip, its outcome a line plus More (no "failed while ...:"
    // prefix the State column repeats); the history's filter box sits beside its label.
    assert!(
        row.contains("<span class=\"chip bad\" data-field=\"state\">failed</span>"),
        "{row}"
    );
    assert!(!row.contains("data-field=\"describe\""), "{row}");
    assert!(row.contains("data-field=\"outcome\""), "{row}");
    assert!(!row.contains(">failed while"), "{row}");
    assert!(
        page.contains(
            "<label class=\"check\"><input type=\"checkbox\" name=\"failed\" value=\"1\">"
        ),
        "the Failed only box and its label on one line"
    );
    assert!(row.contains("action=\"/train/jobs/retry-export\""), "{row}");
    assert!(
        row.contains("Run files: 3.0 kB on disk, 3.0 kB of it checkpoints")
            || row.contains("Run files: 3 kB on disk"),
        "{row}"
    );
    assert!(
        row.contains("A successful retry or Remove frees them"),
        "{row}"
    );
    assert!(row.contains("Remove and delete files"), "{row}");
    assert!(row.contains("data-confirm="), "{row}");
    assert!(row.contains("name=\"delete_files\""), "{row}");
    // Another checkpoint in its place: no button.
    let best = dir.join("work/run/weights/best.pt");
    std::fs::write(&best, vec![0u8; 3001]).unwrap();
    assert!(!offered(&recs), "changed");
    // The checkpoint gone: no button, the files line stays.
    std::fs::remove_dir_all(dir.join("work")).unwrap();
    let page = view_with(&state, JOBS, None, None, recs, cap).unwrap();
    let row = page.split("<tr data-run=\"r9\"").nth(1).unwrap();
    let row = row.split("tr-metrics-row").next().unwrap();
    assert!(!row.contains("/train/jobs/retry-export"), "{row}");
    // The route names what is wrong.
    let (_, _, b) = call(
        &state,
        post_form("/train/jobs/retry-export", "id=nope", true),
    )
    .await;
    assert!(String::from_utf8(b).unwrap().contains("no run nope"));
}

/// N144: the queue owns the folder only with the lock file that is there. On Linux its own can lie under the
/// mount of a drive connected since, and another process trains on the drive: its list then says which
/// exports are in use, and one that does not read keeps them. In a folder of its own the queue knows its
/// runs, whatever a crash left in the file.
#[tokio::test]
async fn a_queue_whose_lock_file_was_replaced_asks_the_list_of_the_one_that_is_there() {
    use crate::server::test_util::{call, post_form, test_state_with};
    use crate::training::task::{QueueLock, queue_lock_file};
    let root = crate::test_dirs::TempDir::new("train-unknown-run");
    let r = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r));
    let (file, training) = {
        let c = state.config_read();
        (
            crate::training::runs_file(&c),
            crate::training::training_dir(&c),
        )
    };
    let export = training.join("exports/e1");
    let make = || {
        std::fs::create_dir_all(&export).unwrap();
        std::fs::write(export.join("classes.txt"), "person\n").unwrap();
    };
    make();
    // A queue with a run of its own: one without opens a file that appears.
    let mut own = record("ours", SceneFilter::DAY, None, RunState::Done, None);
    own.run_dir = training.join("ours");
    std::fs::write(&file, serde_json::to_vec(&[own]).unwrap()).unwrap();
    let _queue = own_queue(&state).await;
    let owner = started_queue().unwrap();
    assert!(!owner.foreign_owner());
    assert_eq!(owner.records().len(), 1);
    let write = |run_state| {
        let mut other = record("theirs", SceneFilter::DAY, None, run_state, None);
        other.run_dir = training.join("theirs");
        other.request.datasets = vec![export.clone()];
        std::fs::write(&file, serde_json::to_vec(&[other]).unwrap()).unwrap();
    };
    let remove = || async {
        let form = post_form("/v1/storage/exports/remove", "name=e1", true);
        let (code, _, body) = call(&state, form).await;
        (code, String::from_utf8(body).unwrap())
    };
    // The queue's own folder: nobody runs what the file says.
    assert!(owner.owns_folder());
    write(RunState::Running);
    let (code, why) = remove().await;
    assert_eq!(code, StatusCode::OK, "{why}");
    assert!(!export.exists());

    make();
    let lock = queue_lock_file(&file);
    std::fs::rename(&lock, training.join("lock under the mount")).unwrap();
    assert!(!owner.owns_folder(), "no lock file there");
    let _other = QueueLock::try_take(&lock, std::time::Duration::ZERO)
        .unwrap()
        .expect("another file, so nobody holds it");
    assert!(!owner.owns_folder() && !owner.foreign_owner());
    let (code, why) = remove().await;
    assert_eq!(code, StatusCode::CONFLICT, "{why}");
    assert!(why.contains("theirs"), "{why}");
    // A save that is refused because of the other's lock leaves this queue without one.
    owner.remove("ours").unwrap();
    assert!(!owner.owns_folder() && !owner.foreign_owner());
    let (code, why) = remove().await;
    assert_eq!(code, StatusCode::CONFLICT, "{why}");
    std::fs::write(&file, "{ not json").unwrap();
    let (code, why) = remove().await;
    assert_eq!(code, StatusCode::CONFLICT, "{why}");
    assert!(why.contains("another blue-onyx-prism process"), "{why}");
    assert!(export.is_dir());
    write(RunState::Done);
    let (code, why) = remove().await;
    assert_eq!(code, StatusCode::OK, "{why}");
    assert!(!export.exists());
}

/// The runs' files may have second names in another run, an export or a staging folder, and deleting a
/// run frees only what has none. Once this process deleted such a folder, the next page shows the new
/// size, also the page that answers the removal.
#[tokio::test]
async fn a_removal_changes_the_sizes_of_the_other_runs_at_once() {
    use crate::server::test_util::{call, get_text, post_form, test_state_with};
    let root = crate::test_dirs::TempDir::new("train-sizes");
    let r = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r));
    let (file, training) = {
        let c = state.config_read();
        (
            crate::training::runs_file(&c),
            crate::training::training_dir(&c),
        )
    };
    let run = |id: &str| {
        let mut r = record(id, SceneFilter::DAY, None, RunState::Done, None);
        r.run_dir = training.join(id);
        r.finished = Some("2026-12-01T17:09:00Z".into());
        r.output = Some(TrainOutput {
            name: r.name.clone(),
            onnx: root.join(format!("{id}.onnx")),
            yaml: root.join(format!("{id}.yaml")),
            provenance: root.join(format!("{id}.provenance.json")),
            family: ModelFamilyKind::Yolo26,
            classes: vec!["person".into()],
            license: "AGPL-3.0".into(),
            heldout: None,
            device: "mps".into(),
            train_seconds: 1.0,
        });
        r
    };
    let data = training.join("keep/data");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::write(data.join("own.bin"), vec![0u8; 1_000_000]).unwrap();
    for (other, megabytes) in [
        (training.join("gone/data"), 2),
        (root.join("models/.m.train-staging"), 8),
        (training.join("exports/e1"), 4),
    ] {
        std::fs::create_dir_all(&other).unwrap();
        let image = other.join(format!("{megabytes}.bin"));
        std::fs::write(&image, vec![0u8; megabytes * 1_000_000]).unwrap();
        std::fs::hard_link(&image, data.join(format!("{megabytes}.bin"))).unwrap();
    }
    std::fs::write(training.join("exports/e1/classes.txt"), "person\n").unwrap();
    // The newest run is measured first, whatever time the page has.
    let records = serde_json::to_vec(&[run("gone"), run("keep")]).unwrap();
    std::fs::write(&file, records).unwrap();
    let _queue = own_queue(&state).await;
    let shows = |page: &str, size: &str| {
        let row = page.split("id=\"run-keep\"").nth(1).expect("the run's row");
        let button = format!(">Remove and delete files ({size})</button>");
        assert!(
            row.split("</tr>").next().unwrap().contains(&button),
            "{size}: {row}"
        );
    };
    shows(&get_text(&state, "/train/models").await.1, "1.0 MB");

    let form = "id=gone&delete_files=1&tab=models";
    let (_, _, page) = call(&state, post_form("/train/jobs/remove", form, true)).await;
    let page = String::from_utf8(page).unwrap();
    assert!(page.contains("Removed run"), "{page}");
    assert!(!training.join("gone").exists());
    shows(&page, "3.0 MB");

    for (uri, form, size) in [
        ("/v1/storage/clear", "id=staging", "11 MB"),
        ("/v1/storage/exports/remove", "name=e1", "15 MB"),
    ] {
        let (code, _, body) = call(&state, post_form(uri, form, false)).await;
        assert_eq!(code, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        shows(&get_text(&state, "/train/models").await.1, size);
    }
}

/// The Models tab's results list: groups of runs whose held-out scores compare (fingerprint,
/// classes, merges), newest group first, each led by its header row and best first (person
/// R, vehicle R, AP50-95), with the three figures as sortable columns.
#[test]
fn the_results_list_groups_runs_by_comparable_heldout_set() {
    use crate::server::test_util::test_state_with;
    let root = crate::test_dirs::TempDir::new("train-groups");
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r2));
    let done = |id: &str, person: Option<f64>, print: Option<&str>| {
        let mut r = record(
            id,
            SceneFilter::DAY,
            None,
            RunState::Done,
            person.map(|p| (p, 0.2, 0.1)),
        );
        if let Some(b) = r.benchmark.as_mut() {
            b.heldout_fingerprint = print.map(str::to_string);
        }
        r.finished = Some("2026-12-01T17:09:00Z".into());
        r.output = Some(TrainOutput {
            name: r.name.clone(),
            onnx: root.join(format!("{id}.onnx")),
            yaml: root.join(format!("{id}.yaml")),
            provenance: root.join(format!("{id}.provenance.json")),
            family: ModelFamilyKind::Yolo26,
            classes: vec!["person".into()],
            license: "AGPL-3.0".into(),
            heldout: None,
            device: "mps".into(),
            train_seconds: 1.0,
        });
        r
    };
    let mut merged = done("g3", Some(0.9), Some("f1f1f1f1"));
    merged.request.rename = [("truck".to_string(), "car".to_string())].into();
    // Queue order, oldest first.
    let recs = vec![
        done("g1a", Some(0.5), Some("f1f1f1f1")),
        done("g1b", Some(0.7), Some("f1f1f1f1")),
        done("g2", Some(0.1), Some("f2abcdef99")),
        done("old", Some(0.3), None),
        done("nob", None, None),
        done("g1c", Some(0.6), Some("f1f1f1f1")),
        merged,
    ];
    let page = view_with(
        &state,
        MODELS,
        None,
        None,
        recs,
        crate::training::capability::host_for_tests(),
    )
    .unwrap();
    let i = page.find("id=\"use\"").expect("the Use card");
    let card = &page[i..page[i..].find("</table>").map_or(page.len(), |e| i + e)];
    assert!(
        card.contains("data-sort=\"results\" data-sort-default=\"best\" data-sort-cols=\",,,,,-\""),
        "{card}"
    );
    // The rows in page order: group heads and runs.
    let order: Vec<String> = card
        .split("<tr")
        .skip(1)
        .filter_map(|t| {
            if t.starts_with(" class=\"tr-group\" data-sort-group><td colspan=\"6\">") {
                let head = t
                    .split("<td colspan=\"6\">")
                    .nth(1)?
                    .split("</td>")
                    .next()?;
                Some(format!("# {head}"))
            } else if t.starts_with(" data-best=\"") {
                let best = t.split('"').nth(1)?;
                let name = t.split("<code>").nth(1)?.split("</code>").next()?;
                Some(format!("{best} {name}"))
            } else {
                None
            }
        })
        .collect();
    assert_eq!(
        order,
        [
            "# 1 run scored on its held-out frames (set f1f1f1\u{2026}), classes person (merged: \
             truck \u{2192} car)",
            "1 day-yolo26n-g3",
            "# 3 runs scored on the same held-out frames (set f1f1f1\u{2026}), classes person",
            "1 day-yolo26n-g1b",
            "2 day-yolo26n-g1c",
            "3 day-yolo26n-g1a",
            "# No held-out score yet",
            "1 day-yolo26n-nob",
            "# Scored before held-out sets were recorded (an older version): compares with no \
             other run",
            "1 day-yolo26n-old",
            "# 1 run scored on its held-out frames (set f2abcd\u{2026})",
            "1 day-yolo26n-g2",
        ],
        "{card}"
    );
    // The figures beside the sentence; a dash without a benchmark.
    assert!(
        card.contains("<td class=\"num\" data-label=\"Person R (held-out)\">0.70</td>"),
        "{card}"
    );
    assert!(card.contains("<td class=\"num\" data-label=\"Vehicle R (held-out)\">\u{2014}</td>"));
    assert!(
        card.contains("<td class=\"num\" data-label=\"AP50-95\">0.333</td>"),
        "{card}"
    );
    // The detail rows follow their run and span every column; Details is closed (its charts are
    // drawn when it opens) and Remove asks first, from the row's menu.
    assert!(
        card.contains("<tr class=\"tr-switch-row\" data-sort-follow hidden><td colspan=\"6\">")
    );
    assert!(
        card.contains(
            "<tr class=\"tr-details-row\" data-sort-follow><td colspan=\"6\"><details \
             class=\"tr-charts\" data-run=\""
        ),
        "{card}"
    );
    assert!(
        card.contains("<details class=\"row-menu\"><summary aria-label=\"More actions for "),
        "{card}"
    );
    assert!(
        card.contains("data-confirm=\"Remove run day-yolo26n-g3 from the list? Its files stay.\""),
        "{card}"
    );
    // Remove from list in the menu is a secondary button, as everywhere (it keeps the files).
    assert!(
        card.contains(
            "<button type=\"submit\" class=\"small secondary\">Remove from list</button>"
        ),
        "{card}"
    );
    assert!(!card.contains("class=\"small\">Remove from list"), "{card}");
    // Every row's Use as default is a secondary button (the page's one primary action is none of
    // sixteen equal ones), the family and date under the name, and a run never compared with the
    // default points at the Benchmark page.
    assert!(
        card.contains(
            "<button type=\"submit\" class=\"small secondary\">Use as default&hellip;</button>"
        ),
        "{card}"
    );
    assert!(!card.contains("class=\"small\">Use as default"), "{card}");
    assert!(
        card.contains("&middot; trained <span class=\"nowrap\">"),
        "{card}"
    );
    assert!(
        card.contains("Not compared with the default yet. <a href=\"/benchmark/compare"),
        "{card}"
    );
    assert!(
        card.contains("<td class=\"num tr-speed\" data-label=\"Speed\">"),
        "{card}"
    );
    every_row_spans_the_header(card);
}

/// Every full-width row of the Models table (`colspan`) spans exactly its header's columns: a
/// column added or dropped in one place and not the other breaks this.
fn every_row_spans_the_header(card: &str) {
    let head = card
        .split("<thead>")
        .nth(1)
        .and_then(|t| t.split("</thead>").next())
        .expect("the header");
    let columns = head.matches("<th").count();
    let spans: Vec<&str> = card
        .split("colspan=\"")
        .skip(1)
        .filter_map(|t| t.split('"').next())
        .collect();
    assert!(!spans.is_empty(), "{card}");
    for s in spans {
        assert_eq!(s, columns.to_string(), "{card}");
    }
}

/// A configured default that is disabled: the card says nothing is served and links Config;
/// the run's row says it is the default, disabled.
#[test]
fn a_disabled_default_is_said_on_the_models_tab() {
    use crate::server::test_util::test_state_with;
    let root = crate::test_dirs::TempDir::new("train-off");
    let mut r = record(
        "off",
        SceneFilter::DAY,
        None,
        RunState::Done,
        Some((0.5, 0.2, 0.1)),
    );
    r.finished = Some("2026-12-01T17:09:00Z".into());
    let name = r.name.clone();
    r.output = Some(TrainOutput {
        name: name.clone(),
        onnx: root.join("off.onnx"),
        yaml: root.join("off.yaml"),
        provenance: root.join("off.provenance.json"),
        family: ModelFamilyKind::Yolo26,
        classes: vec!["person".into()],
        license: "AGPL-3.0".into(),
        heldout: None,
        device: "mps".into(),
        train_seconds: 1.0,
    });
    let (r2, n2) = (root.to_path_buf(), name.clone());
    let state = test_state_with(move |c| {
        c.download_dir = Some(r2);
        c.models = vec![crate::config::ModelConfig {
            name: Some(n2.clone()),
            enabled: false,
            ..Default::default()
        }];
        c.default_model = Some(n2);
    });
    let page = view_with(
        &state,
        MODELS,
        None,
        None,
        vec![r],
        crate::training::capability::host_for_tests(),
    )
    .unwrap();
    assert!(
        page.contains(&format!(
            "<p class=\"tr-current warn\">Default: <code>{name}</code>, disabled: nothing is \
             being served. Enable a model on the <a href=\"/config#at-models\">Config</a> page.</p>"
        )),
        "{page}"
    );
    assert!(!page.contains("Current default:"), "{page}");
    assert!(
        page.contains("<span class=\"chip warn\">default (disabled)</span>"),
        "{page}"
    );
    assert!(
        !page.contains("<span class=\"chip ok\">default</span>"),
        "{page}"
    );
}

#[test]
fn a_default_with_runs_only_in_history_links_them() {
    use crate::server::test_util::test_state_with;
    let state = test_state_with(|c| {
        c.models = vec![crate::config::ModelConfig {
            name: Some("IPcam-general".into()),
            ..Default::default()
        }];
        c.default_model = Some("IPcam-general".into());
    });
    let render = || {
        view_with(
            &state,
            MODELS,
            None,
            None,
            Vec::new(),
            crate::training::capability::host_for_tests(),
        )
        .unwrap()
    };
    let never = render();
    assert!(
        never.contains(
            "<span class=\"muted\">not benchmarked yet:</span> <a href=\"/benchmark/run\">\
             Benchmark</a>"
        ),
        "{never}"
    );
    // benchmark.json lost the model (a save after a hardware change) while history keeps it:
    // two runs History shows (an entry without `run_id` / `model` is not one).
    let history = crate::benchmark::history::history_path(&crate::benchmark::results_path(
        &state.config_path,
    ));
    std::fs::write(
        &history,
        r#"{"version": 1, "models": {"IPcam-general": [
            {"run_id": "r1", "model": "IPcam-general"},
            {"run_id": "r2", "model": "IPcam-general"}, {}]}}"#,
    )
    .unwrap();
    let kept = render();
    assert!(
        kept.contains(
            "<span class=\"muted\">no current benchmark results:</span> <a \
             href=\"/benchmark/history?model=IPcam-general\">2 earlier runs on History</a> \
             &middot; <a href=\"/benchmark/run\">Benchmark</a>"
        ),
        "{kept}"
    );
    assert!(!kept.contains("not benchmarked yet"), "{kept}");
}

#[tokio::test]
async fn the_page_shows_runs_comparisons_finish_and_the_new_fields() {
    use crate::server::test_util::{get_text, test_state_with};
    let root = crate::test_dirs::TempDir::new("train-cmp");
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r2));
    let mut recs = group_records();
    recs[2].output = Some(TrainOutput {
        name: recs[2].name.clone(),
        onnx: root.join("a.onnx"),
        yaml: root.join("a.yaml"),
        provenance: root.join("a.provenance.json"),
        family: ModelFamilyKind::Yolo26,
        classes: vec!["person".into()],
        license: "AGPL-3.0".into(),
        heldout: None,
        device: "mps".into(),
        train_seconds: 1.0,
    });
    let r9 = recs.iter_mut().find(|r| r.id == "r9").unwrap();
    r9.dataset = Some(crate::training::service::DatasetCounts {
        train_images: 412,
        balance_summary: Some("209 → 412 images/epoch; raccoon 32→118 boxes".into()),
        ..Default::default()
    });
    let page = view_with(
        &state,
        TRAIN,
        None,
        None,
        recs.clone(),
        crate::training::capability::host_for_tests(),
    )
    .unwrap();
    // The run's dataset line carries its balance summary (its row on the Jobs tab).
    let jobs = view_with(
        &state,
        JOBS,
        None,
        None,
        recs.clone(),
        crate::training::capability::host_for_tests(),
    )
    .unwrap();
    let i = jobs.find("<tr data-run=\"r9\"").unwrap();
    let j = i + jobs[i..].find("</tr>").unwrap();
    assert!(
        jobs[i..j]
            .contains("412 train / 0 val / 0 held out \u{b7} balanced: 209 → 412 images/epoch"),
        "{}",
        &jobs[i..j]
    );
    // No dataset listed: the bar says so. Queue training is served enabled (train-train.js
    // makes it wait for a dataset and a model; the server refuses without them, so a page
    // without JS can still send an Another folder path).
    if page.contains("Nothing to train on yet") {
        assert!(
            page.contains(
                "id=\"train-summary\" aria-live=\"polite\">No dataset yet: export your reviewed \
                 frames first.</span><button type=\"submit\" id=\"train-queue\">"
            ),
            "{page}"
        );
    } else {
        assert!(page.contains("id=\"train-queue\">Queue training"), "{page}");
    }
    // The Balance fieldset (collapsed, off by default) and the preview's holder.
    assert!(page.contains("<details class=\"tr-more tr-balance\" id=\"train-balance\">"));
    for a in ["class", "scene", "camera", "camera-day"] {
        assert!(
            page.contains(&format!("name=\"balance\" value=\"{a}\">")),
            "axis {a} unticked"
        );
    }
    assert!(page.contains("evens out day / night / IR frame counts"));
    assert!(page.contains("name=\"balance_strength\" value=\"0.5\" checked>"));
    assert!(page.contains("name=\"balance_strength\" value=\"1\">"));
    assert!(
        page.contains("name=\"balance_max_repeat\" min=\"1\" max=\"10\" step=\"1\" value=\"4\">")
    );
    assert!(page.contains("name=\"balance_cap_on\" id=\"train-bal-cap-on\">"));
    assert!(page.contains("name=\"balance_cap\" id=\"train-bal-cap\""));
    assert!(page.contains("id=\"train-balance-preview\""));
    // Finish now: shown for the running run in its training stage only.
    let row = |id: &str| {
        let i = jobs
            .find(&format!("<tr data-run=\"{id}\""))
            .unwrap_or_else(|| panic!("row {id}"));
        let j = i + jobs[i..].find("</tr>").unwrap();
        jobs[i..j].to_string()
    };
    let shown = "action=\"/train/jobs/finish\" class=\"inline\" data-field=\"finish\">";
    let hidden = "action=\"/train/jobs/finish\" class=\"inline\" data-field=\"finish\" hidden>";
    let (running, queued) = (row("r9"), row("r8"));
    assert!(running.contains(shown), "{running}");
    assert!(running.contains("Stop after this epoch and keep the best checkpoint"));
    // What Pause / Resume / Finish now do, for a finger as well as a mouse.
    assert!(
        running.contains("class=\"term term-q\" data-tip=\"Pause: its processes stop where they are;")
            && running.contains("Finish now: it stops after this epoch and keeps the best checkpoint.\" aria-label=\"What Pause, Resume and Finish now do\">?</button>"),
        "{running}"
    );
    assert!(
        queued.contains(hidden) && !queued.contains(shown),
        "{queued}"
    );
    let c = row("c");
    assert!(c.contains(hidden), "running but not training: {c}");
    assert_eq!(jobs.matches(shown).count(), 1);
    // Past an early-stop point: the notice, Stop now (the finish action) and Continue.
    assert!(
        running.contains(
            "data-field=\"extend\" data-run=\"r9\" data-ext=\"1\"><span data-field=\"extend-text\">Early stop reached at epoch 3"
        ),
        "{running}"
    );
    assert!(
        running.contains(">Stop now and keep epoch 2</button>"),
        "{running}"
    );
    assert!(running.contains("data-action=\"extend-continue\""));
    assert!(queued.contains("data-ext=\"0\" hidden>"), "{queued}");
    // The Comparison card, on the Models tab: the newest group open, the routed row, the best
    // cells.
    let models = view_with(
        &state,
        MODELS,
        None,
        None,
        recs,
        crate::training::capability::host_for_tests(),
    )
    .unwrap();
    let i = models.find("id=\"compare\"").expect("the Comparison card");
    let card = &models[i..];
    assert!(
        card.contains("<details class=\"tr-compare\" open>"),
        "{card}"
    );
    assert!(card.find("cmp-new").unwrap() < card.find("cmp-old").unwrap());
    assert!(card.contains("day-yolo26n-a"));
    assert!(card.contains("class=\"tr-routed\""));
    assert!(card.contains("day + night+ir routed"));
    assert!(card.contains("class=\"num best-val\""));
    assert!(!card.contains("cmp-solo"));
    // The column help and each cell's detail open on a tap too (a title shows on hover only).
    assert!(card.contains(
        "<th class=\"num\"><button type=\"button\" class=\"term\" data-tip=\"Recall of person on every held-out frame at the confidence threshold the model runs with (IoU 0.5)\">Person R</button></th>"
    ));
    assert!(card.contains(">False alerts</button></th>"));
    assert!(!card.contains("<th class=\"num\" title="), "{card}");
    assert!(
        card.contains("<td class=\"num best-val\"><button type=\"button\" class=\"term\" data-tip=\"2 of 40 frames without any object alerted (5.0%) at threshold 0.50\">2/40</button></td>"),
        "{card}"
    );
    assert!(card.contains("held-out images\">0.600</button>"), "{card}");
    // The Runs checkboxes, Patience, the recommendation and the class picker's fields.
    assert!(page.contains("name=\"scene\" value=\"all\" data-prefix=\"custom\" checked>"));
    assert!(page.contains("name=\"scene\" value=\"night+ir\" data-prefix=\"night\">"));
    assert!(page.contains("name=\"scene\" value=\"ir\" data-prefix=\"ir\">"));
    assert!(page.contains("name=\"patience\""));
    assert!(
        page.contains(
            "name=\"epochs\" min=\"1\" max=\"1000\" value=\"\" placeholder=\"recommended\""
        )
    );
    assert!(page.contains("100 ep \u{b7} patience 15"));
    assert!(page.contains("80 ep \u{b7} patience 10"));
    // The learning rate: the family defaults in the recommendation, on every size checkbox
    // (the placeholder follows the ticked family) and in the hints.
    assert!(page.contains("100 ep \u{b7} patience 15 \u{b7} lr auto (optimizer picks)"));
    assert!(page.contains("lr 1e-4 (5e-5 under 1000 unique frames)"));
    assert!(page.contains(
        "value=\"yolo26n\" aria-label=\"yolo26n\" data-default-lr=\"auto (optimizer picks)\""
    ));
    // No inputmode: a decimal keypad could not type `1e-4`.
    assert!(page.contains("name=\"lr\" autocomplete=\"off\""));
    assert!(!page.contains("name=\"lr\" inputmode"));
    assert!(page.contains("placeholder=\"recommended\""));
    assert!(page.contains("RF-DETR: cosine (default) or step, final factor 0.1"));
    assert!(page.contains("<option value=\"\" selected>default</option>"));
    assert!(page.contains("name=\"lr_min_factor\""));
    // Select best by: the one list, with hints; mAP preselected.
    assert!(page.contains("name=\"select_metric\""));
    for o in recipe::SELECT_METRICS {
        assert!(page.contains(&format!("<option value=\"{}\"", o.metric.id())));
        assert!(page.contains(o.label), "{}", o.label);
    }
    assert!(page.contains("ignores missed objects"));
    assert!(page.contains("<option value=\"map\" data-hint"));
    assert!(page.contains("held-out benchmark is the number to trust"));
    assert!(page.contains("id=\"train-picker\""));
    assert!(page.contains("id=\"train-merges\""));
    assert!(page.contains("name=\"rename\""));
    assert!(page.contains("name=\"excluded\" value=\"drop-frame\""));
    // The per-run summary of a finished run: AP50-95 per scene and in scope.
    assert!(
        models.contains("AP50-95 day 0.600 / night 0.200 / IR 0.100 \u{b7} in scope 0.600"),
        "the result row"
    );
    // The live page renders too, and the compare JSON answers 400 / 404.
    let (s, _) = get_text(&state, "/train/models").await;
    assert_eq!(s, StatusCode::OK);
    let (s, text) = get_text(&state, "/v1/train/compare").await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{text}");
    let (s, text) = get_text(&state, "/v1/train/compare?group=cmp-nope").await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{text}");
    assert!(text.contains("cmp-nope"));
}

#[test]
fn a_trained_model_links_to_compare_on_its_held_out_images() {
    let b: BenchSummary = serde_json::from_value(serde_json::json!({
        "datasets": ["heldout-a b", "coco-cctv"],
        "device": null,
        "ms_p50": null,
        "ap50": null,
        "ap50_95": null,
        "images": 0,
    }))
    .unwrap();
    assert_eq!(
        compare_href(Some(&b)),
        "/benchmark/compare?set=heldout-a%20b"
    );
    assert_eq!(compare_href(None), "/benchmark/compare");
}

#[test]
fn bench_text_reads_well() {
    let b = BenchSummary {
        datasets: vec!["heldout-x".into()],
        device: Some("openvino:cpu".into()),
        ms_p50: Some(12.34),
        ap50: Some(0.5),
        ap50_95: None,
        images: 20,
        ..BenchSummary::default()
    };
    assert_eq!(
        bench_text(Some(&b), None),
        "AP50 0.500 \u{b7} 12.3 ms on openvino:cpu \u{b7} 20 images (heldout-x)"
    );
    assert_eq!(bench_text(None, Some("x")), "benchmark failed: x");
    // The classes the AP averages, when recorded.
    let mut based = b.clone();
    based.ap_basis = Some(crate::benchmark::metrics::ApBasis {
        min_gt: 20,
        classes: vec!["car".into(), "person".into()],
        fell_back: false,
    });
    assert!(
        bench_text(Some(&based), None).starts_with("AP50 0.500 (car, person) \u{b7} 12.3 ms"),
        "{}",
        bench_text(Some(&based), None)
    );
    based.ap_basis.as_mut().unwrap().fell_back = true;
    assert!(
        bench_text(Some(&based), None)
            .starts_with("AP50 0.500 (every class: none had 20 objects) \u{b7}"),
        "{}",
        bench_text(Some(&based), None)
    );
    // Per scene (only scenes with held-out frames) and in scope.
    let mut b = b;
    b.by_scene.insert("day".into(), scene_ap(0.61));
    b.by_scene.insert("ir".into(), scene_ap(0.3));
    b.by_scene.insert(
        "night".into(),
        crate::training::job::SceneAp {
            images: 0,
            ..scene_ap(0.1)
        },
    );
    b.in_scope = Some(scene_ap(0.55));
    assert!(
        bench_text(Some(&b), None)
            .ends_with(" \u{b7} AP50-95 day 0.610 / IR 0.300 \u{b7} in scope 0.550"),
        "{}",
        bench_text(Some(&b), None)
    );
    // Alerting at the threshold: only the parts present.
    b.threshold = Some(0.5);
    b.person_recall = Some(0.391);
    assert!(
        bench_text(Some(&b), None)
            .ends_with(" \u{b7} in scope 0.550 \u{b7} person recall 0.39 @ 0.50"),
        "{}",
        bench_text(Some(&b), None)
    );
    b.vehicle_recall = Some(0.666);
    b.empty_frames = Some(130);
    b.empty_frame_alerts = Some(0);
    assert!(
        bench_text(Some(&b), None).ends_with(
            " \u{b7} person recall 0.39 \u{b7} vehicle recall 0.67 \u{b7} false alerts 0/130 empty \
             frames @ 0.50"
        ),
        "{}",
        bench_text(Some(&b), None)
    );
    // False person alerts on frames without a person (a parked car does not hide them).
    b.person_free_frames = Some(210);
    b.person_false_alerts = Some(3);
    assert!(
        bench_text(Some(&b), None).ends_with(
            "false alerts 0/130 empty frames \u{b7} person alerts 3/210 frames without a person \
             @ 0.50"
        ),
        "{}",
        bench_text(Some(&b), None)
    );
    b.person_free_frames = None;
    // No empty frames: no false-alert part.
    b.empty_frames = Some(0);
    assert!(bench_text(Some(&b), None).ends_with("vehicle recall 0.67 @ 0.50"));
}

#[test]
fn balance_fields_parse_default_from_the_config_and_name_bad_values() {
    use crate::training::config::TrainingConfig;
    use std::collections::BTreeSet;
    let t = TrainingConfig::default();
    let axes = |v: &[BalanceAxis]| v.iter().copied().collect::<BTreeSet<_>>();
    // Repeated checkboxes and a comma list, strength, max repeat and the gated cap.
    let b = balance_of(
        &form(&[
            ("balance", "class"),
            ("balance", "scene, camera-day"),
            ("balance_strength", "1"),
            ("balance_max_repeat", "6"),
            ("balance_cap_on", "on"),
            ("balance_cap", "2.5"),
        ]),
        &t,
    )
    .unwrap();
    assert_eq!(
        b.axes,
        axes(&[
            BalanceAxis::Class,
            BalanceAxis::Scene,
            BalanceAxis::CameraDay
        ])
    );
    assert_eq!((b.strength, b.max_repeat), (1.0, 6));
    assert_eq!(b.cap_dominant, Some(2.5));
    // The cap applies only with its box; a blank cap is the default 3.
    let b = balance_of(&form(&[("balance", "camera"), ("balance_cap", "2")]), &t).unwrap();
    assert_eq!(b.cap_dominant, None);
    assert_eq!((b.strength, b.max_repeat), (0.5, 4), "defaults");
    let b = balance_of(
        &form(&[
            ("balance", "camera"),
            ("balance_cap_on", "on"),
            ("balance_cap", ""),
        ]),
        &t,
    )
    .unwrap();
    assert_eq!(b.cap_dominant, Some(3.0));
    // No balance field at all: training.balance, else off.
    let configured = TrainingConfig {
        balance: Some(Balance {
            axes: axes(&[BalanceAxis::Class]),
            strength: 1.0,
            ..Balance::default()
        }),
        ..TrainingConfig::default()
    };
    let none = form(&[("dataset", "/x")]);
    assert_eq!(
        &balance_of(&none, &configured).unwrap(),
        configured.balance.as_ref().unwrap()
    );
    assert!(balance_of(&none, &t).unwrap().is_off());
    // A form with the fieldset but no axis ticked: off, whatever the config or the other
    // fields say.
    let off = form(&[("balance_strength", "7"), ("balance_max_repeat", "4")]);
    assert_eq!(balance_of(&off, &configured).unwrap(), Balance::default());
    // Bad values name the field.
    let err = |pairs: &[(&str, &str)]| {
        let mut v = vec![("balance", "class")];
        v.extend_from_slice(pairs);
        format!("{:#}", balance_of(&form(&v), &t).unwrap_err())
    };
    let e = format!(
        "{:#}",
        balance_of(&form(&[("balance", "class,colour")]), &t).unwrap_err()
    );
    assert!(e.contains("balance") && e.contains("'colour'"), "{e}");
    let e = err(&[("balance_strength", "lots")]);
    assert!(
        e.contains("balance strength") && e.contains("'lots'"),
        "{e}"
    );
    assert!(err(&[("balance_strength", "1.5")]).contains("balance.strength"));
    assert!(err(&[("balance_strength", "NaN")]).contains("balance.strength"));
    assert!(err(&[("balance_max_repeat", "0")]).contains("balance.max_repeat"));
    assert!(err(&[("balance_max_repeat", "11")]).contains("balance.max_repeat"));
    assert!(err(&[("balance_max_repeat", "-1")]).contains("balance max repeat"));
    assert!(err(&[("balance_cap_on", "on"), ("balance_cap", "0.5")]).contains("cap_dominant"));
    // Every run of a scenes x models batch gets the same balance.
    let (reqs, _) = requests_from_form(
        &form(&[
            ("model", "yolo26n"),
            ("model", "yolo26s"),
            ("scene", "day"),
            ("scene", "night+ir"),
            ("balance", "class,scene"),
            ("balance_strength", "0.5"),
            ("balance_max_repeat", "5"),
        ]),
        &mac(),
        &t,
    )
    .unwrap();
    assert_eq!(reqs.len(), 4);
    for r in &reqs {
        assert_eq!(
            r.balance.axes,
            axes(&[BalanceAxis::Class, BalanceAxis::Scene])
        );
        assert_eq!(r.balance.max_repeat, 5);
    }
    // A bad balance refuses the queue form.
    let e = requests_from_form(
        &form(&[
            ("model", "yolo26n"),
            ("balance", "class"),
            ("balance_max_repeat", "0"),
        ]),
        &mac(),
        &t,
    )
    .unwrap_err();
    assert!(format!("{e:#}").contains("balance.max_repeat"), "{e:#}");
}

/// A review export of 3 cameras x (9 day + 3 IR frames), every fourth one empty, a
/// raccoon in the first IR frame of each camera, persons elsewhere.
fn skewed_export(dir: &std::path::Path) {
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

#[tokio::test]
async fn the_balance_preview_shows_before_and_after_per_run_and_checks_folders() {
    use crate::server::test_util::{REMOTE, call, from_peer, post_form, test_state_with};
    let root = crate::test_dirs::TempDir::new("train-bal");
    let export = root.join("exports/review-1");
    skewed_export(&export);
    std::fs::write(export.join("manifest.json"), "another tool's").unwrap();
    let (r2, e2) = (root.to_path_buf(), export.clone());
    let state = test_state_with(move |c| {
        c.download_dir = Some(r2);
        c.training.datasets = vec![e2];
    });
    let enc = crate::server::encode_uri_component(&export.display().to_string());
    let post = |body: String| post_form("/v1/train/balance-preview", &body, false);
    let json = |b: &[u8]| -> serde_json::Value { serde_json::from_slice(b).unwrap() };
    // Class balance over two runs (all scenes, day): the raccoon frames repeat.
    let (s, _, b) = call(
        &state,
        post(format!(
            "dataset={enc}&scene=all&scene=day&balance=class&balance_strength=1&\
             balance_max_repeat=4"
        )),
    )
    .await;
    let v = json(&b);
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["success"], true);
    assert_eq!(v["balance"]["axes"], serde_json::json!(["class"]));
    let runs = v["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 2);
    assert_eq!(runs[0]["scene"], "all");
    assert_eq!(runs[0]["title"], "All scenes (mixed)");
    assert_eq!(runs[1]["scene"], "day");
    let r = &runs[0];
    assert!(r["error"].is_null(), "{r}");
    let rep = &r["report"];
    let before = rep["before"]["boxes_per_class"]["raccoon"]
        .as_u64()
        .unwrap();
    let after = rep["after"]["boxes_per_class"]["raccoon"].as_u64().unwrap();
    assert!(before > 0 && after > before, "{rep}");
    assert_eq!(
        rep["before"]["boxes_per_class"]["person"],
        rep["after"]["boxes_per_class"]["person"]
    );
    assert!(rep["after"]["images"].as_u64() > rep["before"]["images"].as_u64());
    assert_eq!(r["train_images"], rep["after"]["images"]);
    assert!(r["train_frames"].as_u64().unwrap() > 0);
    assert!(r["heldout_frames"].as_u64().unwrap() > 0, "{r}");
    // What the read warned about comes before the run too, once in each list.
    for list in [&r["warnings"], &r["preflight"]["warnings"]] {
        let said = list.as_array().unwrap().iter();
        let said = said.filter(|w| w.as_str().unwrap().contains("not a benchmark manifest"));
        assert_eq!(said.count(), 1, "{list}");
    }
    // The pre-flight report and the disk come with every answer.
    let pre = &r["preflight"];
    assert_eq!(pre["train_frames"], r["train_frames"]);
    assert_eq!(pre["heldout_frames"], r["heldout_frames"]);
    assert!(
        pre["classes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["name"] == "raccoon")
    );
    assert!(pre["refusals"].as_array().unwrap().is_empty(), "{pre}");
    assert!(
        v["disk"]["lines"].as_array().is_some_and(|l| !l.is_empty()),
        "{v}"
    );
    assert!(
        v["disk"]["lines"][0]["text"]
            .as_str()
            .unwrap()
            .contains("needed under")
    );
    // Balance off: no report, the counts still.
    let (s, _, b) = call(&state, post(format!("dataset={enc}&balance_strength=0.5"))).await;
    let v = json(&b);
    assert_eq!(s, StatusCode::OK, "{v}");
    let r = &v["runs"][0];
    assert!(r["report"].is_null(), "{r}");
    assert_eq!(r["train_images"], r["train_frames"]);
    // A folder outside the offered and browsable ones, a bad field: 400 naming it.
    let (s, _, b) = call(
        &state,
        post("dataset_path=%2Fno%2Fsuch%2Fexport&balance=class".into()),
    )
    .await;
    let v = json(&b);
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["success"], false);
    assert!(
        v["message"].as_str().unwrap().contains("another folder"),
        "{v}"
    );
    let (s, _, b) = call(&state, post(format!("dataset={enc}&balance=colour"))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(json(&b)["message"].as_str().unwrap().contains("'colour'"));
    // A class the datasets do not have: that run's error.
    let (_, _, b) = call(
        &state,
        post(format!("dataset={enc}&classes=zebra&balance=class")),
    )
    .await;
    let v = json(&b);
    assert!(
        v["runs"][0]["error"]
            .as_str()
            .is_some_and(|e| !e.is_empty()),
        "{v}"
    );
    // Cross-site browser requests and requests that are not signed in are refused.
    let mut req = post(format!("dataset={enc}&balance=class"));
    req.headers_mut()
        .insert("sec-fetch-site", "cross-site".parse().unwrap());
    let (s, _, _) = call(&state, req).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let (s, _, _) = call(
        &state,
        crate::server::test_util::anonymous(from_peer(post(format!("dataset={enc}")), REMOTE)),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    // Over the route's cap: a JSON 413 (axum's plain-text one before).
    let big = format!(
        "dataset={enc}&pad={}",
        "x".repeat(crate::server::train::runs::BALANCE_PREVIEW_LIMIT)
    );
    let (s, _, b) = call(&state, post(big)).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(json(&b)["success"], false);
}

#[test]
fn the_balance_fieldset_starts_from_training_balance() {
    let state = crate::server::test_util::test_state_with(|c| {
        c.training.balance = Some(Balance {
            axes: Balance::parse_axes("scene,camera-day").unwrap(),
            strength: 0.7,
            max_repeat: 6,
            cap_dominant: Some(2.5),
        });
    });
    let page = view_with(
        &state,
        TRAIN,
        None,
        None,
        Vec::new(),
        crate::training::capability::host_for_tests(),
    )
    .unwrap();
    assert!(page.contains("<details class=\"tr-more tr-balance\" id=\"train-balance\" open>"));
    assert!(page.contains("name=\"balance\" value=\"scene\" checked>"));
    assert!(page.contains("name=\"balance\" value=\"camera-day\" checked>"));
    assert!(page.contains("name=\"balance\" value=\"class\">"));
    // A configured strength that is neither preset: its own radio, checked.
    assert!(page.contains("name=\"balance_strength\" value=\"0.5\">"));
    assert!(page.contains("name=\"balance_strength\" value=\"0.7\" checked> Configured (0.7)"));
    assert!(page.contains("value=\"6\">"));
    assert!(page.contains("name=\"balance_cap_on\" id=\"train-bal-cap-on\" checked>"));
    assert!(page.contains("value=\"2.5\""));
}

/// N132: while the training folder is not there, the Train, Trained models and Jobs tabs name it and
/// none says "nothing yet".
#[test]
fn no_tab_says_nothing_yet_while_the_training_folder_is_away() {
    let dir = crate::test_dirs::TempDir::new("runs-away");
    let training = dir.join("drive").join("training");
    let state = {
        let (dir, training) = (dir.to_path_buf(), training.clone());
        crate::server::test_util::test_state_with(move |c| {
            c.download_dir = Some(dir);
            c.training.dir = Some(training);
        })
    };
    let page = |tab| {
        let cap = crate::training::capability::host_for_tests();
        view_with(&state, tab, None, None, Vec::new(), cap).unwrap()
    };
    let nothing = [
        (TRAIN, "Nothing to train on yet"),
        (MODELS, "No trained model yet"),
        (JOBS, "Start with an <a"),
    ];
    // By its id: a job of another test, in this process's queue, can have failed with the same words.
    let said = "id=\"training-missing\"";
    for (tab, words) in nothing {
        let html = page(tab);
        assert!(html.contains(said), "{tab}");
        assert!(!html.contains(words), "{tab}");
    }
    std::fs::create_dir_all(&training).unwrap();
    for (tab, words) in nothing {
        let html = page(tab);
        assert!(!html.contains(said), "{tab}");
        // The Jobs tab also lists what other tests queued in this process.
        assert!(tab == JOBS || html.contains(words), "{tab}");
    }
}

/// The supervisor asks all the time whether the queue is busy: that never looks for an away folder or
/// opens it. A page does.
#[test]
fn asking_whether_the_queue_is_busy_does_not_open_a_folder_that_came_back() {
    let dir = crate::test_dirs::TempDir::new("busy-away");
    let training = dir.join("drive").join("training");
    let state = {
        let (dir, training) = (dir.to_path_buf(), training.clone());
        crate::server::test_util::test_state_with(move |c| {
            c.download_dir = Some(dir);
            c.training.dir = Some(training);
        })
    };
    let slot = QueueSlot::new();
    let svc = slot.get_or_start(&Shared::from(state));
    std::fs::create_dir_all(&training).unwrap();
    let tasks = serde_json::json!([{
        "id": "old-task", "kind": "import", "title": "import", "state": "done",
        "created": "2020-10-01T09:00:00Z", "step": 1, "steps": 1, "percent": 100,
    }]);
    std::fs::write(
        training.join(crate::training::task::TASKS_FILE),
        tasks.to_string(),
    )
    .unwrap();
    assert!(!busy_now(&svc));
    assert!(svc.tasks().is_empty(), "not opened");
    svc.refresh();
    assert_eq!(svc.tasks().len(), 1);
    slot.stop_for_exit(std::time::Instant::now() + std::time::Duration::from_secs(10));
}

/// A task that ends at once, or (`hold`) runs until cancelled.
struct EnvTask {
    id: &'static str,
    hold: bool,
}

impl crate::training::task::Task for EnvTask {
    fn id(&self) -> &str {
        self.id
    }
    fn kind(&self) -> crate::training::task::TaskKind {
        crate::training::task::TaskKind::Import
    }
    fn title(&self) -> String {
        self.id.into()
    }
    fn steps(&self) -> usize {
        1
    }
    fn run(
        &self,
        _ctx: crate::training::task::TaskContext<'_>,
        _report: &mut dyn FnMut(crate::training::task::TaskReport<'_>),
        cancel: &AtomicBool,
    ) -> anyhow::Result<crate::training::task::TaskOutcome> {
        while self.hold && !cancel.load(std::sync::atomic::Ordering::Relaxed) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        Ok(crate::training::task::TaskOutcome {
            summary: "done".into(),
            result: serde_json::Value::Null,
        })
    }
}

fn env_queue() -> Arc<TrainingService> {
    let fake = Arc::new(crate::resources::export::fake::Fake::new());
    TrainingService::start(
        fake.clone(),
        fake,
        Arc::new(crate::training::job::NoHooks),
        None,
    )
}

/// A training environment on disk under a fresh root.
fn env_on_disk(tag: &str) -> (PathBuf, TrainPaths) {
    let root = crate::test_dirs::of_this_test(&format!("remove-env-{tag}"));
    let paths = TrainPaths::new(&root, root.join("models"));
    std::fs::create_dir_all(&paths.export.env).unwrap();
    std::fs::write(paths.export.env.join("pyvenv.cfg"), b"home = x").unwrap();
    (root, paths)
}

/// Audit 2026-11 (QA-021): Remove training environment and the training folder's save run
/// with every enqueue held off: a job queued from another request while the action runs
/// waits until it returns, so no job starts on an environment being deleted or is queued
/// into the old folder.
#[test]
fn an_enqueue_waits_for_the_idle_action() {
    let q = env_queue();
    let entered = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    let queued = Arc::new(AtomicBool::new(false));
    let action = {
        let (q, entered, release) = (q.clone(), entered.clone(), release.clone());
        std::thread::spawn(move || {
            while_queue_idle(Some(&q), || {
                entered.wait();
                release.wait();
            })
        })
    };
    entered.wait();
    let enqueue = {
        let (q, queued) = (q.clone(), queued.clone());
        std::thread::spawn(move || {
            q.enqueue_task(Box::new(EnvTask {
                id: "after",
                hold: false,
            }))
            .unwrap();
            queued.store(true, std::sync::atomic::Ordering::SeqCst);
        })
    };
    std::thread::sleep(std::time::Duration::from_millis(300));
    assert!(
        !queued.load(std::sync::atomic::Ordering::SeqCst),
        "the enqueue waits for the action"
    );
    release.wait();
    action.join().unwrap().unwrap();
    enqueue.join().unwrap();
    assert!(queued.load(std::sync::atomic::Ordering::SeqCst));
    // A busy queue refuses the action without running it.
    q.enqueue_task(Box::new(EnvTask {
        id: "holds",
        hold: true,
    }))
    .unwrap();
    let ran = AtomicBool::new(false);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !q.busy() {
        assert!(std::time::Instant::now() < deadline);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(
        while_queue_idle(Some(&q), || ran
            .store(true, std::sync::atomic::Ordering::SeqCst))
        .is_err()
    );
    assert!(!ran.load(std::sync::atomic::Ordering::SeqCst));
    q.cancel("holds");
    q.shutdown();
}

/// Audit 2026-11 (RA-052, QA-021): a training, import or auto-label of another process (here
/// another handle) holds `tools/.train.lock`: 409 and nothing removed, with or without a
/// queue in this process. Once free, the environment goes and the lock file stays.
#[test]
fn remove_env_refuses_a_held_training_lock() {
    let (root, paths) = env_on_disk("locked");
    let q = env_queue();
    let held = env::TrainLock::try_acquire(&paths.train_lock_file()).unwrap();
    for queue in [None, Some(&*q)] {
        let (code, message) = remove_env_in(queue, &paths).unwrap_err();
        assert_eq!(code, StatusCode::CONFLICT, "{message}");
        assert!(message.contains("wait for it to finish"), "{message}");
        assert!(
            paths.export.env.join("pyvenv.cfg").exists(),
            "nothing removed"
        );
    }
    drop(held);
    assert_eq!(
        remove_env_in(Some(&q), &paths).unwrap(),
        "Removed the training environment."
    );
    assert!(!paths.export.env.exists());
    assert!(paths.train_lock_file().is_file(), "the lock file stays");
    q.shutdown();
    std::fs::remove_dir_all(&root).ok();
}

/// A job queued or running in this process: 409 with the page's sentence, nothing removed.
#[test]
fn remove_env_refuses_a_busy_queue() {
    let (root, paths) = env_on_disk("busy");
    let q = env_queue();
    q.enqueue_task(Box::new(EnvTask {
        id: "holds",
        hold: true,
    }))
    .unwrap();
    let (code, message) = remove_env_in(Some(&q), &paths).unwrap_err();
    assert_eq!(code, StatusCode::CONFLICT);
    assert_eq!(message, "A run is queued or running; cancel it first.");
    assert!(paths.export.env.exists());
    q.cancel("holds");
    q.shutdown();
    std::fs::remove_dir_all(&root).ok();
}

/// QA-243: the routes themselves, not only [`remove_env_in`]. While a job of this process's queue
/// runs, `POST /train/train/remove-env` and `POST /train/train/dir` answer 409 and change nothing; while
/// another process (here another handle) holds `tools/.train.lock`, remove-env answers 409 and
/// removes nothing. Once both are gone, remove-env deletes the environment (200, the lock file
/// stays) and the training folder saves.
#[tokio::test]
async fn remove_env_and_training_dir_routes_refuse_while_busy() {
    use crate::server::test_util::{call, post_form, test_state_with};
    let root = crate::test_dirs::TempDir::new("remove-env-route");
    std::fs::create_dir_all(root.join("my-runs")).unwrap();
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r2));
    let paths = TrainPaths::for_config(&state.config_read());
    std::fs::create_dir_all(&paths.export.env).unwrap();
    std::fs::write(paths.export.env.join("pyvenv.cfg"), b"home = x").unwrap();
    let html = |b: Vec<u8>| String::from_utf8(b).unwrap();
    async fn busy_until(want: bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while started_queue().is_some_and(|s| s.busy()) != want {
            assert!(std::time::Instant::now() < deadline, "queue busy != {want}");
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    }

    let _queue = own_queue(&state).await;
    let svc = service(&Shared::from(state.clone()));
    let id = "remove-env-route-holds";
    svc.enqueue_task(Box::new(EnvTask { id, hold: true }))
        .unwrap();
    busy_until(true).await;
    let (s, _, b) = call(&state, post_form("/train/train/remove-env", "", true)).await;
    let page = html(b);
    assert_eq!(s, StatusCode::CONFLICT, "{page}");
    assert!(
        page.contains("A run is queued or running; cancel it first."),
        "{page}"
    );
    assert!(
        paths.export.env.join("pyvenv.cfg").exists(),
        "nothing removed"
    );
    let (s, _, b) = call(
        &state,
        post_form("/train/train/dir", "training_dir=my-runs", true),
    )
    .await;
    let page = html(b);
    assert_eq!(s, StatusCode::CONFLICT, "{page}");
    assert!(
        page.contains("Not saved: a training run, import or auto-label job is queued or running"),
        "{page}"
    );
    assert_eq!(state.config_read().training.dir, None, "nothing saved");
    assert!(svc.cancel(id));
    busy_until(false).await;

    // A training of another process holds the tool lock.
    let held = env::TrainLock::try_acquire(&paths.train_lock_file()).unwrap();
    let (s, _, b) = call(&state, post_form("/train/train/remove-env", "", true)).await;
    let page = html(b);
    assert_eq!(s, StatusCode::CONFLICT, "{page}");
    assert!(page.contains("wait for it to finish"), "{page}");
    assert!(
        paths.export.env.join("pyvenv.cfg").exists(),
        "nothing removed"
    );
    drop(held);

    let (s, _, b) = call(&state, post_form("/train/train/remove-env", "", true)).await;
    let page = html(b);
    assert_eq!(s, StatusCode::OK, "{page}");
    assert!(page.contains("Removed the training environment."), "{page}");
    assert!(!paths.export.env.exists());
    assert!(paths.train_lock_file().is_file(), "the lock file stays");
    let (s, _, b) = call(
        &state,
        post_form("/train/train/dir", "training_dir=my-runs", true),
    )
    .await;
    let page = html(b);
    assert_eq!(s, StatusCode::OK, "{page}");
    assert!(page.contains("stay there (not moved)"), "{page}");
    assert!(state.config_read().training.dir.is_some());
    let (s, _, _) = call(&state, post_form("/train/train/dir", "training_dir=", true)).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(state.config_read().training.dir, None);
}

/// The text of the button an Enter in a text field of the form marked `form_attr` submits: its
/// first submit button in tree order that belongs to it (a button with `form="..."` belongs to
/// another form; the Train form has no `<input type="submit">`).
fn default_submit(html: &str, form_attr: &str) -> String {
    let start = html
        .find(&format!("{form_attr}>"))
        .or_else(|| html.find(form_attr))
        .expect("the form");
    let body = &html[start..];
    let body = &body[..body.find("</form>").expect("the form's end")];
    let mut rest = body;
    while let Some(i) = rest.find("<button") {
        let tag_end = rest[i..].find('>').expect("a tag") + i;
        let tag = &rest[i..tag_end];
        let text_end = rest[tag_end..].find("</button>").expect("a button") + tag_end;
        // A button without a type is a submit button too.
        let submits = !tag.contains("type=\"button\"") && !tag.contains("type=\"reset\"");
        if submits && !tag.contains(" form=\"") {
            return rest[tag_end + 1..text_end].trim().to_string();
        }
        rest = &rest[text_end..];
    }
    panic!("no submit button in the form")
}

/// A lock file that cannot be opened does not say that a `train` command has the jobs: the buttons name
/// the file, and no command to press Ctrl+C in.
#[tokio::test]
async fn the_buttons_name_a_lock_file_that_cannot_be_opened() {
    use crate::server::test_util::{call, post_form, test_state_with};
    let root = crate::test_dirs::TempDir::new("unknown-owner");
    let r = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r));
    let _queue = own_queue(&state).await;
    stop_for_exit(std::time::Instant::now() + std::time::Duration::from_secs(10));
    let runs = crate::training::runs_file(&state.config_read());
    let lock = crate::training::task::queue_lock_file(&runs);
    let _ = std::fs::remove_file(&lock);
    std::fs::create_dir_all(&lock).unwrap();
    for action in ["cancel", "finish", "pause", "resume"] {
        let url = format!("/train/jobs/{action}");
        let (_, _, b) = call(&state, post_form(&url, "id=r1", true)).await;
        let html = String::from_utf8(b).unwrap();
        assert!(html.contains("cannot tell whether"), "{action}: {html}");
        assert!(
            html.contains(&lock.display().to_string()),
            "{action}: {html}"
        );
        assert!(!html.contains("Ctrl+C in that command"), "{action}: {html}");
    }
}

/// N152: a run that has ended but still shows as running is not one there never was.
#[tokio::test]
async fn the_buttons_of_a_run_that_just_ended_say_so() {
    use crate::server::test_util::{call, post_form, test_state_with};
    /// Its record never ends: the next test gets another queue.
    struct StopAtEnd;
    impl Drop for StopAtEnd {
        fn drop(&mut self) {
            stop_for_exit(std::time::Instant::now() + std::time::Duration::from_secs(10));
        }
    }
    let root = crate::test_dirs::TempDir::new("just-ended");
    let r = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r));
    let _queue = own_queue(&state).await;
    let _stop = StopAtEnd;
    let svc = service(&Shared::from(state.clone()));
    let id = "just-ended-run";
    svc.put_run_record(record(
        id,
        SceneFilter::ALL_SCENES,
        None,
        RunState::Running,
        None,
    ));
    for (action, not_done) in [
        ("cancel", "Not cancelled"),
        ("finish", "Not finished"),
        ("pause", "Not paused"),
    ] {
        let url = format!("/train/jobs/{action}");
        let (_, _, b) = call(&state, post_form(&url, &format!("id={id}"), true)).await;
        let html = String::from_utf8(b).unwrap();
        let want = format!("{not_done}: run {id} has ended");
        assert!(html.contains(&want), "{action}: {html}");
    }
}
