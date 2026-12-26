//! Tests of the benchmark command ([`super`]): its flags and the goal they give, the choice of
//! image sets, saving thresholds, several GPUs, Ctrl-C and the breadcrumb.

use super::*;
use clap::Parser;

#[derive(Debug, Parser)]
struct Cli {
    #[command(flatten)]
    args: BenchArgs,
}

fn parse(argv: &[&str]) -> Result<BenchArgs, clap::Error> {
    Cli::try_parse_from(argv).map(|c| c.args)
}

/// S2: `--goal`, `--tune-for` and `--threshold-objective` refuse a 100% target.
#[test]
fn a_target_no_finite_set_can_show_is_refused_on_the_command_line() {
    for flag in ["--goal", "--tune-for", "--threshold-objective"] {
        let e = parse(&["x", flag, "precision:1"]).unwrap_err().to_string();
        assert!(e.contains("100%"), "{flag}: {e}");
    }
}

/// `--goal` and its companions set the run's goal; the old flags map onto it.
#[test]
fn goal_flags_and_the_old_flags_map_onto_the_goal() {
    use crate::benchmark::eval::Optimize;
    let config = Config::default();
    let a = parse(&[
        "x",
        "--goal",
        "ap50_95",
        "--tune-for",
        "f2",
        "--goal-classes",
        "person,car",
        "--speed-budget",
        "1.5s",
    ])
    .unwrap();
    let g = goal_of(&a, &config).unwrap();
    assert_eq!(g.optimize_for, Optimize::Ap5095);
    assert_eq!(g.tune_for, Objective::F2);
    assert_eq!(g.classes, ["person", "car"]);
    assert_eq!(g.speed_budget_ms, Some(1500.0));
    assert_eq!(g.legacy(), (Objective::F2, AccuracyMetric::Ap50));
    // The old flags.
    let a = parse(&[
        "x",
        "--accuracy-metric",
        "roc_auc",
        "--threshold-objective",
        "youden",
    ])
    .unwrap();
    let g = goal_of(&a, &config).unwrap();
    assert_eq!(
        (g.optimize_for, g.tune_for),
        (Optimize::RocAuc, Objective::Youden)
    );
    let a = parse(&["x", "--threshold-objective", "precision:0.9"]).unwrap();
    assert_eq!(
        goal_of(&a, &config).unwrap().optimize_for,
        Optimize::Threshold(Objective::Precision(0.9))
    );
    // The config's goal is the default; bad values are refused by clap.
    let mut c = Config::default();
    c.benchmark.set_goal(crate::benchmark::eval::Goal {
        optimize_for: Optimize::Grade,
        ..Default::default()
    });
    assert_eq!(
        goal_of(&parse(&["x"]).unwrap(), &c).unwrap().optimize_for,
        Optimize::Grade
    );
    assert!(parse(&["x", "--goal", "f3"]).is_err());
    assert!(parse(&["x", "--speed-budget", "-1"]).is_err());
    assert!(parse(&["x", "--tune-for", "ap50"]).is_err());
}

/// `--burst`: bare = the config's load turned on, `C,K,I` sets it, out-of-range or malformed
/// values are refused by clap; without the flag `benchmark.burst.enabled` decides.
#[test]
fn the_burst_flag() {
    use crate::config::BurstConfig;
    let mut config = Config::default();
    assert_eq!(burst_of(&parse(&["x"]).unwrap(), &config), None);
    config.benchmark.burst.cameras = 6;
    let bare = parse(&["x", "--burst", "--all-devices"]).unwrap();
    assert!(bare.all_devices, "a bare --burst takes no value");
    assert_eq!(
        burst_of(&bare, &config),
        Some(BurstConfig {
            enabled: true,
            cameras: 6,
            ..BurstConfig::default()
        })
    );
    assert_eq!(
        burst_of(&parse(&["x", "--burst", "5,3,250"]).unwrap(), &config),
        Some(BurstConfig {
            enabled: true,
            cameras: 5,
            images: 3,
            interval_ms: 250
        })
    );
    for bad in [
        "0,3,250",
        "33,3,250",
        "5,21,250",
        "5,3,49",
        "5,3",
        "a,b,c",
        "5,3,250,1",
    ] {
        assert!(parse(&["x", "--burst", bad]).is_err(), "{bad}");
    }
    config.benchmark.burst.enabled = true;
    assert_eq!(
        burst_of(&parse(&["x"]).unwrap(), &config).map(|b| b.cameras),
        Some(6)
    );
}

/// `--served` with `--variants` is refused with a message saying why; `benchmark.served`
/// is the default, and `--variants` runs instead of it.
#[test]
fn served_mode_and_its_refusal() {
    let mut config = Config::default();
    let both = parse(&["x", "--served", "--variants", "filters"]).unwrap();
    let e = served_mode(&both, &config).unwrap_err().to_string();
    assert!(
        e.contains("--served and --variants cannot be combined"),
        "{e}"
    );
    let mut errors = Vec::new();
    let e = jobs(&both, &config, &mut errors).err().unwrap().to_string();
    assert!(e.contains("cannot be combined"), "{e}");
    assert!(served_mode(&parse(&["x", "--served"]).unwrap(), &config).unwrap());
    assert!(!served_mode(&parse(&["x"]).unwrap(), &config).unwrap());
    config.benchmark.served = true;
    assert!(served_mode(&parse(&["x"]).unwrap(), &config).unwrap());
    let variants = parse(&["x", "--json", "--variants", "filters"]).unwrap();
    assert!(!served_mode(&variants, &config).unwrap());
}

#[test]
fn timing_cache_and_arg_checks() {
    let config = Config::default();
    let one = vec![ImageSet::sample()];
    let two = vec![ImageSet::sample(), ImageSet::sample()];
    let args = parse(&["x"]).unwrap();
    let b = &config.benchmark;
    assert_eq!(
        timing_settings(&args, &config, &one),
        (SINGLE_IMAGE_REPEAT, b.warmup, b.weights)
    );
    assert_eq!(
        timing_settings(&args, &config, &two),
        (b.repeat_per_image.max(1), b.warmup, b.weights)
    );
    let args = parse(&[
        "x",
        "--repeat",
        "7",
        "--warmup",
        "2",
        "--accuracy-weight",
        "0.25",
    ])
    .unwrap();
    let (repeat, warmup, w) = timing_settings(&args, &config, &one);
    assert_eq!((repeat, warmup, w.accuracy, w.speed), (7, 2, 0.25, 0.75));

    assert_eq!(
        cache_dir_arg(&parse(&["x", "--cache-dir", " "]).unwrap(), &config),
        None
    );
    assert_eq!(
        cache_dir_arg(&parse(&["x", "--cache-dir", "c2"]).unwrap(), &config),
        Some(PathBuf::from("c2"))
    );
    assert_eq!(
        cache_dir_arg(&parse(&["x"]).unwrap(), &config),
        config.cache_dir_path()
    );

    let missing = Path::new("/nonexistent/blue-onyx-prism/cfg.json");
    assert!(check_args(&parse(&["x"]).unwrap(), missing).is_ok());
    let err = check_args(&parse(&["x", "--apply-threshold"]).unwrap(), missing).unwrap_err();
    assert!(
        err.to_string()
            .starts_with("--apply-threshold needs a config file")
    );
    // Out-of-range weights are rejected by the argument parser.
    assert!(parse(&["x", "--accuracy-weight", "1.5"]).is_err());
}

#[test]
fn args_parse() {
    let a = parse(&[
        "x",
        "--model",
        "a.onnx",
        "--model",
        "b.xml",
        "--family",
        "yolo5",
        "--repeat",
        "20",
        "--compare-cpu",
        "--json",
    ])
    .unwrap();
    assert_eq!(a.model.len(), 2);
    assert_eq!(a.repeat, Some(20));
    assert_eq!(a.warmup, None);
    assert!(a.compare_cpu && a.json);
    let a = parse(&["x"]).unwrap();
    assert_eq!(a.repeat, None);
    assert!(!a.all_devices && !a.apply && !a.no_save && !a.no_low_priority);
    assert!(parse(&["x", "--no-low-priority"]).unwrap().no_low_priority);
    let a = parse(&[
        "x",
        "--dataset",
        "coco-cctv",
        "--dataset",
        "dir:/srv/a",
        "--max-images",
        "10",
        "--report",
        "r.html",
        "--accuracy-weight",
        "0.5",
    ])
    .unwrap();
    assert_eq!(a.dataset, ["coco-cctv", "dir:/srv/a"]);
    assert_eq!(a.max_images, Some(10));
    assert!(parse(&["x", "--image", "a.jpg", "--dataset", "sample"]).is_err());
    assert!(
        parse(&["x", "--gt", "g.json"]).is_err(),
        "--gt needs --images"
    );
    assert!(parse(&["x", "--report", "r.md", "--device", "cpu"]).is_err());
}

#[test]
fn device_all_devices_and_apply_flags() {
    let a = parse(&["x", "--device", "ORT:CUDA:1"]).unwrap();
    assert_eq!(a.device.as_deref(), Some("ORT:CUDA:1"));
    assert!(parse(&["x", "--device", "vulkan"]).is_err());
    let a = parse(&["x", "--all-devices"]).unwrap();
    assert!(a.all_devices);
    assert!(parse(&["x", "--all-devices", "--device", "cpu"]).is_err());
    assert!(parse(&["x", "--all-devices", "--force-cpu"]).is_err());
    let a = parse(&["x", "--all-devices", "--apply", "--config", "c.json"]).unwrap();
    assert!(a.apply);
    assert!(parse(&["x", "--apply", "--model", "a.onnx"]).is_err());
    assert!(parse(&["x", "--apply", "--device", "cpu"]).is_err());
    // Thresholds: separate from --apply, both allowed together.
    let a = parse(&[
        "x",
        "--apply",
        "--apply-threshold",
        "--threshold-objective",
        "precision:0.9",
    ])
    .unwrap();
    assert!(a.apply && a.apply_threshold);
    assert_eq!(a.threshold_objective, Some(Objective::Precision(0.9)));
    let a = parse(&["x", "--apply-threshold"]).unwrap();
    assert!(a.apply_threshold && !a.apply && a.threshold_objective.is_none());
    assert!(parse(&["x", "--threshold-objective", "f3"]).is_err());
    let a = parse(&[
        "x",
        "--threshold-search",
        "--threshold-objective",
        "recall_at_fa:5",
    ])
    .unwrap();
    assert_eq!(a.threshold_objective, Some(Objective::RecallAtFa(5.0)));
    let a = parse(&["x", "--threshold-objective", "f0.5"]).unwrap();
    assert_eq!(a.threshold_objective, Some(Objective::F05));
    assert!(parse(&["x", "--threshold-objective", "recall_at_fa:0"]).is_err());
    assert!(parse(&["x", "--apply-threshold", "--model", "a.onnx"]).is_err());
    assert!(parse(&["x", "--apply-threshold", "--min-confidence", "0.3"]).is_err());
}

#[test]
fn apply_needs_an_existing_config() {
    let dir = std::env::temp_dir().join(format!("bop-bcli-{}", uuid::Uuid::new_v4()));
    let a = parse(&[
        "x",
        "--apply",
        "--config",
        dir.join("missing.json").to_str().unwrap(),
    ])
    .unwrap();
    let err = run(a).unwrap_err();
    assert!(
        format!("{err:#}").contains("needs a config file"),
        "{err:#}"
    );
    let a = parse(&[
        "x",
        "--apply-threshold",
        "--config",
        dir.join("missing.json").to_str().unwrap(),
    ])
    .unwrap();
    let err = run(a).unwrap_err();
    assert!(
        format!("{err:#}").contains("--apply-threshold needs a config file"),
        "{err:#}"
    );
}

#[test]
fn threshold_search_uses_stored_predictions() {
    assert!(
        parse(&["x", "--tag", "night"]).is_err(),
        "--tag needs --threshold-search"
    );
    assert!(parse(&["x", "--threshold-search", "--device", "cpu"]).is_err());
    let a = parse(&[
        "x",
        "--threshold-search",
        "--tag",
        "night",
        "--class",
        "person",
        "--iou",
        "0.6",
        "--threshold-objective",
        "recall:0.9",
    ])
    .unwrap();
    assert_eq!((a.tag.len(), a.class.len(), a.iou), (1, 1, Some(0.6)));
    assert_eq!(a.threshold_objective, Some(Objective::Recall(0.9)));

    let dir = std::env::temp_dir().join(format!("bop-bsearch-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = dir.join("cfg.json");
    Config::default().save(&cfg).unwrap();
    let (results, preds) = crate::benchmark::search::tests::fixture();
    results.save(&results_path(&cfg)).unwrap();
    preds
        .save(&crate::benchmark::search::preds_path(&cfg))
        .unwrap();
    let c = cfg.to_str().unwrap();
    assert!(run(parse(&["x", "--threshold-search", "--json", "--config", c]).unwrap()).unwrap());
    assert!(
        run(parse(&[
            "x",
            "--threshold-search",
            "--tag",
            "night",
            "--search-device",
            "openvino:cpu",
            "--config",
            c
        ])
        .unwrap())
        .unwrap()
    );
    // A model without stored predictions: reported, not fatal; exit status false.
    assert!(
        !run(parse(&[
            "x",
            "--threshold-search",
            "--search-model",
            "m",
            "--search-model",
            "zzz",
            "--json",
            "--config",
            c
        ])
        .unwrap())
        .unwrap()
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// `--apply-threshold` writes the suggestions (the Tune view's picks, the web UI's rule) of
/// the configured models into their profiles; an unsavable one stays as it was.
#[test]
fn apply_thresholds_writes_the_suggestions() {
    use crate::benchmark::eval::tune::{Suggested, suggestions};
    let dir = std::env::temp_dir().join(format!("bop-bthr-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("cfg.json");
    let cfg = Config {
        models: ["ipcam-general", "dfine-s"]
            .iter()
            .map(|n| ModelConfig {
                name: Some(n.to_string()),
                path: format!("models/{n}.onnx").into(),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    cfg.save(&path).unwrap();
    let (results, preds) = crate::benchmark::eval::tests::fixture(10, 10);
    let goal = crate::benchmark::eval::Goal::default();
    let mut s = suggestions(&results, &preds, &goal, Default::default(), None);
    assert_eq!(s.len(), 3, "every stored combo");
    assert!(
        s.iter()
            .all(|x| x.threshold.is_some() && x.refusal.is_none()),
        "{s:?}"
    );
    // One the page would refuse, and one of a model that is not configured.
    s[2].refusal = Some("not savable: a flat curve".into());
    s.push(Suggested {
        model: "removed".into(),
        device: "ort:cpu".into(),
        threshold: Some(0.4),
        refusal: None,
        low_confidence: None,
        recommended: true,
        figures: None,
    });
    let changes = apply_thresholds(&s, &path, true).unwrap();
    let want: Vec<(String, String, Option<f32>, Option<f32>)> = s[..2]
        .iter()
        .map(|x| (x.model.clone(), x.device.clone(), None, x.threshold))
        .collect();
    assert_eq!(
        changes
            .iter()
            .map(|c| (c.model.clone(), c.device.clone(), c.from, c.to))
            .collect::<Vec<_>>(),
        want
    );
    let saved = Config::load(&path).unwrap();
    assert_eq!(saved.models[0].device_thresholds.len(), 2);
    assert!(
        saved.models[1].device_thresholds.is_empty(),
        "refused: unchanged"
    );
    assert_eq!(saved.models[0].confidence_threshold, None);
    // Again: nothing to change (and printing works).
    assert!(apply_thresholds(&s, &path, false).unwrap().is_empty());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn dataset_precedence() {
    let mut config = Config::default();
    config.benchmark.datasets = vec![DatasetRef::Id("sample".into())];
    let a = parse(&["x"]).unwrap();
    assert_eq!(dataset_refs(&a, &config), config.benchmark.datasets);
    let a = parse(&[
        "x",
        "--dataset",
        "coco-cctv",
        "--images",
        "/srv/a",
        "--gt",
        "/srv/g.json",
    ])
    .unwrap();
    let refs = dataset_refs(&a, &config);
    assert_eq!(refs[0], DatasetRef::Id("coco-cctv".into()));
    assert_eq!(refs[1].dir().unwrap().1, Some(PathBuf::from("/srv/g.json")));
    // An unknown dataset is a clear error before any runtime is loaded.
    let a = parse(&["x", "--dataset", "nope", "--model", "m.onnx"]).unwrap();
    let err = load_sets(&a, &config).unwrap_err();
    assert!(format!("{err:#}").contains("valid ids"), "{err:#}");
}

fn selection_of(opts: &[(&str, bool)]) -> crate::backend::Selection {
    let options: Vec<_> = opts
        .iter()
        .map(|&(s, runnable)| crate::backend::select::DeviceOption {
            spec: *spec::parse(s).unwrap().device().unwrap(),
            label: format!("label of {s}"),
            runnable,
            reason: (!runnable).then(|| "not runnable".to_string()),
            download: None,
            after_restart: false,
        })
        .collect();
    crate::backend::Selection {
        auto: options
            .iter()
            .filter(|o| o.runnable)
            .map(|o| o.spec)
            .collect(),
        options,
        auto_measured: false,
    }
}

fn names(gpus: &[(spec::Device, String)]) -> Vec<String> {
    gpus.iter().map(|(d, _)| d.to_string()).collect()
}

/// The GTX 1070 Ti + UHD 630 machine: what a sweep would touch, and the refusal.
#[test]
fn a_sweep_over_several_gpus_needs_a_confirmation() {
    let sel = selection_of(&[
        ("ort:cuda:0", true),
        ("ort:tensorrt:0", false),
        ("openvino:gpu.0", true),
        ("ort:directml:1", true),
        ("openvino:cpu", true),
        ("ort:cpu", true),
    ]);
    let all = sweep_gpus(&sel, None);
    assert_eq!(
        names(&all),
        ["ort:cuda:0", "openvino:gpu.0", "ort:directml:1"],
        "runnable GPU-class options only"
    );
    let dev = |s: &str| *spec::parse(s).unwrap().device().unwrap();
    let one = [
        dev("openvino:cpu"),
        dev("ort:cuda:0"),
        dev("ort:tensorrt:0"),
    ];
    assert_eq!(names(&sweep_gpus(&sel, Some(&one))), ["ort:cuda:0"]);
    assert!(sweep_gpus(&sel, Some(&[])).is_empty());
    let msg = several_gpus_refusal(&all);
    assert!(msg.contains("3 GPU devices"), "{msg}");
    // The gate: one GPU device goes, two need the confirmation, which lets them through.
    assert!(gpu_gate(&all[..1], false).is_none(), "one GPU device");
    assert!(gpu_gate(&[], false).is_none());
    assert_eq!(
        gpu_gate(&all[..2], false),
        Some(several_gpus_refusal(&all[..2]))
    );
    assert!(gpu_gate(&all, true).is_none(), "confirmed");
    assert!(
        msg.contains("ort:cuda:0 (label of ort:cuda:0), openvino:gpu.0 (label of"),
        "{msg}"
    );
    assert!(msg.contains("has hung a machine"), "{msg}");
    assert!(msg.contains("--confirm-gpus") && msg.contains("benchmark.devices"));
    assert!(
        parse(&["x", "--apply", "--confirm-gpus"])
            .unwrap()
            .confirm_gpus
    );
    assert!(!parse(&["x", "--apply"]).unwrap().confirm_gpus);
}

/// A sweep's breadcrumb is the service's: noted before a device starts, held while the CLI
/// lives (so the service never reports it), left behind when the process dies there.
#[test]
fn the_cli_trail_is_the_service_breadcrumb() {
    let dir = std::env::temp_dir().join(format!("bop-bcrumb-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(breadcrumb::BREADCRUMB_FILE);
    let trail = Trail::new(&dir);
    trail.note("ort:cuda:0", "IPcam-general");
    assert!(file.exists());
    assert_eq!(
        breadcrumb::left_behind(&dir),
        None,
        "a live run is not interrupted"
    );
    drop(trail);
    assert!(!file.exists(), "a run that ends leaves nothing");
    std::fs::remove_dir_all(&dir).ok();
}

/// Interrupts from a channel (None: it closed), for [`interrupt_loop`].
struct Fake(tokio::sync::mpsc::UnboundedReceiver<()>);

impl Interrupt for Fake {
    async fn next(&mut self) -> Option<()> {
        self.0.recv().await
    }
}

/// Never an interrupt.
struct Quiet;

impl Interrupt for Quiet {
    async fn next(&mut self) -> Option<()> {
        std::future::pending().await
    }
}

/// Audit 2026-11 phase 1: the first interrupt cancels the run, a second quits; a run that
/// ends stops the listening.
#[tokio::test]
async fn the_first_interrupt_cancels_and_the_second_quits() {
    // Two interrupts.
    let (sig_tx, sig_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    let (_done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
    let (cancel, quit) = (AtomicBool::new(false), AtomicBool::new(false));
    sig_tx.send(()).unwrap();
    sig_tx.send(()).unwrap();
    let mut fake = Fake(sig_rx);
    interrupt_loop(done_rx, &mut fake, &cancel, || {
        quit.store(true, Ordering::SeqCst);
    })
    .await;
    assert!(cancel.load(Ordering::SeqCst) && quit.load(Ordering::SeqCst));

    // One interrupt, then the run ends: cancelled, never quit.
    let (sig_tx, sig_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
    let (cancel, quit) = (AtomicBool::new(false), AtomicBool::new(false));
    sig_tx.send(()).unwrap();
    let ended = async {
        while !cancel.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
        done_tx.send(()).unwrap();
    };
    let mut fake = Fake(sig_rx);
    let listen = interrupt_loop(done_rx, &mut fake, &cancel, || {
        quit.store(true, Ordering::SeqCst);
    });
    tokio::join!(listen, ended);
    assert!(cancel.load(Ordering::SeqCst) && !quit.load(Ordering::SeqCst));
    drop(sig_tx);

    // No interrupt: the run's end stops it, nothing cancelled.
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
    let cancel = AtomicBool::new(false);
    done_tx.send(()).unwrap();
    interrupt_loop(done_rx, &mut Quiet, &cancel, || panic!("quit")).await;
    assert!(!cancel.load(Ordering::SeqCst));
    // Signals that cannot be listened to: nothing happens either.
    let (sig_tx, sig_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    drop(sig_tx);
    let (_keep, done_rx) = tokio::sync::oneshot::channel::<()>();
    interrupt_loop(done_rx, &mut Fake(sig_rx), &cancel, || panic!("quit")).await;
    assert!(!cancel.load(Ordering::SeqCst));
}

#[test]
fn a_cancelled_run_says_what_was_saved() {
    let p = Path::new("/cfg/benchmark.json");
    let m = cancelled_message(2, Some(p));
    assert!(
        m.contains("2 model(s)") && m.contains("benchmark.json"),
        "{m}"
    );
    assert!(cancelled_message(0, Some(p)).contains("nothing was saved"));
    assert!(cancelled_message(3, None).contains("nothing was saved"));
}

#[test]
fn float_and_count_flags_are_range_checked() {
    for bad in ["nan", "inf", "-0.1", "1.5", "x"] {
        let e = parse(&["x", &format!("--min-confidence={bad}")])
            .unwrap_err()
            .to_string();
        assert!(e.contains("0 to 1"), "{bad}: {e}");
        assert!(
            parse(&["x", &format!("--accuracy-weight={bad}")]).is_err(),
            "{bad}"
        );
        assert!(
            parse(&["x", "--threshold-search", &format!("--iou={bad}")]).is_err(),
            "{bad}"
        );
    }
    let a = parse(&["x", "--min-confidence", "0.4", "--accuracy-weight", "1"]).unwrap();
    assert_eq!(
        (a.min_confidence, a.accuracy_weight),
        (Some(0.4), Some(1.0))
    );
    assert!(parse(&["x", "--repeat", "0"]).is_err());
    assert!(parse(&["x", "--repeat", "1001"]).is_err());
    assert!(parse(&["x", "--repeat", "18446744073709551615"]).is_err());
    assert!(parse(&["x", "--warmup", "101"]).is_err());
    let a = parse(&["x", "--repeat", "1000", "--warmup", "0"]).unwrap();
    assert_eq!((a.repeat, a.warmup), (Some(1000), Some(0)));
}

/// RA-078: a CLI run over the service's cap is cut with a warning; `--no-image-cap` keeps all.
#[test]
fn cli_runs_are_capped_unless_told_not_to() {
    let set = |n: usize| {
        let mut s = ImageSet::sample();
        let img = s.images[0].clone();
        s.images = (0..n)
            .map(|i| {
                let mut x = img.clone();
                x.file = format!("{i}.jpg");
                x
            })
            .collect();
        s
    };
    let cap = crate::benchmark::service::MAX_IMAGES_PER_RUN;
    let (mut sets, mut warnings) = (vec![set(cap + 500)], Vec::new());
    cap_run(&mut sets, &mut warnings, cap, false);
    assert!(sets[0].images.len() <= cap);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    let (mut sets, mut warnings) = (vec![set(cap + 500)], Vec::new());
    cap_run(&mut sets, &mut warnings, cap, true);
    assert_eq!(sets[0].images.len(), cap + 500);
    assert!(warnings.is_empty());
    let a = parse(&["x", "--no-image-cap"]).unwrap();
    assert!(a.no_image_cap && !parse(&["x"]).unwrap().no_image_cap);
}
