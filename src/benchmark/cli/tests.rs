//! Tests of the benchmark command ([`super`]): its flags and the goal they give, as served or not, the
//! stored predictions, the progress, the breadcrumb. The parts have their own.

use super::plan::served_mode;
use super::*;
use crate::benchmark::grade::AccuracyMetric;
use crate::benchmark::images::ImageSet;
use crate::benchmark::threshold::Objective;
use crate::config::ModelConfig;
use crate::test_dirs::TempDir;
use clap::Parser;

#[derive(Debug, Parser)]
struct Cli {
    #[command(flatten)]
    args: BenchArgs,
}

pub(super) fn parse(argv: &[&str]) -> Result<BenchArgs, clap::Error> {
    Cli::try_parse_from(argv).map(|c| c.args)
}

/// A run saved in `dir`: the config file, the results and the predictions of "ipcam-general" (on
/// ort:coreml and openvino:cpu) and "dfine-s" (ort:coreml), both in the config.
pub(super) fn stored_run(
    dir: &Path,
) -> (
    PathBuf,
    BenchmarkResults,
    crate::benchmark::search::StoredPreds,
) {
    let path = dir.join("cfg.json");
    Config {
        models: ["ipcam-general", "dfine-s"]
            .iter()
            .map(|n| ModelConfig {
                name: Some(n.to_string()),
                path: format!("models/{n}.onnx").into(),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    }
    .save(&path)
    .unwrap();
    let (results, preds) = crate::benchmark::eval::tests::fixture(10, 10);
    results.save(&results_path(&path)).unwrap();
    preds
        .save(&crate::benchmark::search::preds_path(&path))
        .unwrap();
    (path, results, preds)
}

/// B7: every inference of a run says how far it is, one on a single device too.
#[test]
fn every_bench_of_a_run_reports_its_progress() {
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let progress = |_: &crate::benchmark::Progress| {
        calls.fetch_add(1, Ordering::SeqCst);
    };
    let cancel = AtomicBool::new(false);
    let shared = Shared {
        cache_dir: None,
        cancel: &cancel,
        progress: &progress,
        priority: None,
    };
    let params = PostParams {
        confidence_threshold: 0.5,
        nms_iou: 0.5,
    };
    let bench = shared.bench(&[], 0, 1, params);
    let say = bench.progress.expect("a callback");
    say(&crate::benchmark::Progress {
        model: "m",
        device: "openvino:cpu",
        phase: Phase::Loading,
        done: 0,
        total: 1,
        image: "",
        priority: None,
    });
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(bench.cancel.is_some());
}

/// C7: `--rescore` measures nothing, so it has no report to write.
#[test]
fn rescore_with_a_report_is_refused() {
    assert!(parse(&["x", "--rescore"]).is_ok());
    assert!(parse(&["x", "--rescore", "--report", "r.html"]).is_err());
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
    let dir = TempDir::unmade("bcli");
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
    // B3: checked also when stored predictions are there to search.
    let dir = TempDir::new("bcli-search");
    let (path, ..) = stored_run(&dir);
    std::fs::remove_file(&path).unwrap();
    let file = path.to_str().unwrap();
    let a = parse(&["x", "--threshold-search", "--apply", "--config", file]).unwrap();
    let err = run(a).unwrap_err();
    assert!(
        format!("{err:#}").contains("needs a config file"),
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
    // What the search would refuse after a run is refused before it.
    for bad in ["0", "1", "0.0", "-0.1", "nan"] {
        let iou = format!("--iou={bad}");
        assert!(parse(&["x", "--threshold-search", &iou]).is_err(), "{bad}");
    }

    let dir = TempDir::new("bsearch");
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
}

/// A sweep's breadcrumb is the service's: noted before a device starts, held while the CLI
/// lives (so the service never reports it), left behind when the process dies there.
#[test]
fn the_cli_trail_is_the_service_breadcrumb() {
    let dir = TempDir::new("bcrumb");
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
