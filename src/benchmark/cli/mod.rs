//! Command line front end of the benchmark: the `blue-onyx-prism-benchmark` binary and the
//! `blue-onyx-prism benchmark` subcommand both parse [`BenchArgs`] and call [`main`].
//!
//! ```text
//! blue-onyx-prism-benchmark --model models/IPcam-general.onnx --family yolo5 --device CPU --repeat 20
//! blue-onyx-prism-benchmark --model models/yolo26s.xml --compare-cpu      # GPU vs CPU + confidence diff
//! blue-onyx-prism-benchmark --json                                         # every enabled model in the config
//! blue-onyx-prism-benchmark --all-devices --apply                          # sweep, save, set per-model devices
//! blue-onyx-prism-benchmark --apply-threshold --threshold-objective f2      # also set per-model thresholds
//! blue-onyx-prism-benchmark --threshold-search --tag night --threshold-objective recall:0.9
//!                                                       # search the stored predictions, no inference
//! blue-onyx-prism-benchmark --all-devices --accuracy-metric roc_auc --threshold-objective youden
//!                                                       # grade by frame ROC AUC, pick by Youden's J
//! blue-onyx-prism-benchmark --threshold-search --threshold-objective recall_at_fa:5
//!                                                       # most found, <= 5 false alerts / 100 empty frames
//! ```
//!
//! Ctrl-C (SIGINT; SIGTERM on Unix; Ctrl-Break on Windows) cancels a run cleanly ([`Interrupts`]):
//! the device in hand stops at its next timed iteration (a compile in progress ends first), the
//! models a sweep finished are saved as the service saves a cancelled run's, and the run's
//! breadcrumb goes, so the next start reports no interrupted run. A second Ctrl-C quits at once
//! (exit 130), leaving the breadcrumb: a run that does not stop may be a device that hung.
//!
//! Its parts:
//! - `args`: [`BenchArgs`] (the doc comments are the help text);
//! - `plan`: what a run is made of: its jobs, datasets, timing, runtimes and GPUs;
//! - `run_ctx`: the steps of a run: pseudo ground truth, the jobs, saving;
//! - `interrupts`: Ctrl-C;
//! - `search`: `--threshold-search`;
//! - `apply`: `--apply`, `--apply-threshold` and `--report`, on fresh and on stored results;
//! - `print`: every table, and the report `--json` prints.
//!
//! This file has the entry point, the order of a run ([`run`]), its goal, `--rescore` and the Compare view.

use crate::backend::{libs, priority};
use crate::benchmark::report::{HardwareSummary, RuntimeVersions};
use crate::benchmark::service::breadcrumb::{self, Trail};
use crate::benchmark::{Bench, BenchmarkResults, Phase, results_path};
use crate::config::Config;
use crate::model::PostParams;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

mod apply;
mod args;
mod interrupts;
mod plan;
mod print;
mod run_ctx;
mod search;

pub use args::BenchArgs;
pub(crate) use args::SINGLE_IMAGE_REPEAT;
use interrupts::{Interrupts, cancelled_message};
pub(crate) use plan::burst_of;
use plan::{
    OwnSets, cache_dir_arg, gpu_gate, jobs, list_datasets, load_sets, open_runtimes, sweep_gpus,
    timing_settings,
};
pub(crate) use print::{BLUE_IRIS_NOTE, agreement_text};
use print::{Report, print_header};
use run_ctx::RunCtx;
use search::stored_threshold_search;

/// Parse-independent entry point of both programs, run inside [`crate::cli::start`] (which prints the
/// error): set up logging, run, map the outcome to an exit code. `config_fallback` is the main binary's
/// `--config` (used when the subcommand has none).
pub fn main(mut args: BenchArgs, config_fallback: Option<PathBuf>) -> Result<ExitCode> {
    if args.config.is_none() {
        args.config = config_fallback;
    }
    let level = if args.verbose { "info" } else { "warn" };
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(level))
        .with_writer(std::io::stderr)
        .try_init();
    // An elevated or root run has read the config before this.
    crate::logbuf::replay_early();
    Ok(if run(args)? {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn load_config(path: &Path) -> Result<Config> {
    Config::load_or_default(path)
}

/// `--rescore`: the stored predictions of Your cameras scored against the labels now.
fn rescore_cli(args: &BenchArgs, config: &Config, config_path: &Path) -> Result<bool> {
    let r = crate::benchmark::cameras::rescore::rescore(
        config,
        &results_path(config_path),
        &crate::benchmark::search::preds_path(config_path),
    )?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&r)?);
    } else {
        println!(
            "{}: re-scored {} run(s) of {} model(s) on {} frames; {} frame(s) had changed labels, {} left the reviewed set, {} reviewed since need a run",
            crate::benchmark::cameras::TITLE,
            r.runs,
            r.models,
            r.frames,
            r.changes.changed,
            r.changes.left,
            r.need_run
        );
        for n in &r.not_rescored {
            println!("  not re-scored (no stored predictions): {n}");
        }
        if !r.unknown.is_empty() {
            println!(
                "  {} frame(s) could not be read this time and kept their labels: {}",
                r.unknown.len(),
                r.unknown.join(", ")
            );
        }
    }
    Ok(true)
}

/// The goal of a run: the config's, with `--threshold-objective` / `--accuracy-metric` mapped
/// onto it ([`crate::benchmark::eval::Goal::with_legacy`]), then `--goal`, `--tune-for`,
/// `--goal-classes` and `--speed-budget`.
pub(crate) fn goal_of(args: &BenchArgs, config: &Config) -> Result<crate::benchmark::eval::Goal> {
    let g = config
        .benchmark
        .goal
        .with_legacy(args.threshold_objective, args.accuracy_metric);
    g.try_with(
        args.goal.as_deref(),
        args.tune_for.as_deref(),
        args.goal_classes.as_deref(),
        args.speed_budget.as_deref(),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}

/// Run the benchmark described by `args`. Ok(false) when some model failed.
pub fn run(args: BenchArgs) -> Result<bool> {
    let config_path = args
        .config
        .clone()
        .unwrap_or_else(Config::default_config_path);
    let config = load_config(&config_path)?;
    if args.list_datasets {
        list_datasets(&config, args.config.as_deref());
        return Ok(true);
    }
    if args.rescore {
        return rescore_cli(&args, &config, &config_path);
    }
    check_args(&args, &config_path)?;
    if args.threshold_search
        && let Some(found) =
            stored_threshold_search(&args, &config, &config_path, &HardwareSummary::current)?
    {
        if args.json {
            println!("{}", serde_json::to_string_pretty(&found)?);
        }
        return Ok(found.ok());
    }
    let low_priority = !args.no_low_priority && config.benchmark.low_priority;
    let goal = goal_of(&args, &config)?;
    let (objective, metric) = goal.legacy();
    let all_devices = args.all_devices
        || args.apply
        || args.apply_threshold
        || args.threshold_search
        || args.report.is_some();
    let openvino_dir = config.openvino_dir_effective();
    libs::prepare_environment(openvino_dir.as_deref()).map_err(anyhow::Error::msg)?;

    // `--repeat` is 1..=MAX_REPEAT by its parser (`args::parse_repeat_arg`).
    let mut errors = Vec::new();
    let jobs = jobs(&args, &config, &mut errors)?;
    let variant_names: std::collections::HashSet<String> = jobs
        .iter()
        .filter(|p| p.job.variant.is_some())
        .map(|p| p.job.name.clone())
        .collect();
    let (mut sets, warnings, cameras) = load_sets(&args, &config)?;
    let (repeat, warmup, weights) = timing_settings(&args, &config, &sets);
    let cache_dir = cache_dir_arg(&args, &config);
    // Unix: before the runtimes exist, so their thread pools inherit the nice value, and only
    // for a run whose devices are all CPUs (it cannot be raised again); held to the end of the
    // run. Windows switches per device instead (`bench.priority`).
    let cpu_only = !all_devices
        && !jobs.is_empty()
        && jobs.iter().all(|p| priority::lowers_device(&p.job.device));
    let _prio = priority::lower_up_front(low_priority, cpu_only);
    let per_device = priority::DevicePriority::new(low_priority);
    let runtimes = open_runtimes(
        &args,
        &config,
        &config_path,
        cache_dir.clone(),
        openvino_dir,
    )?;
    // `benchmark.devices` of the config limits the sweep, as on the web UI's Benchmark page,
    // and the pseudo-ground-truth device.
    let sweep_devices = crate::benchmark::service::parse_devices(&config.benchmark.devices)
        .context("benchmark.devices in the config")?;
    if all_devices && !args.confirm_gpus {
        let gpus = jobs.iter().fold(Vec::new(), |mut acc, p| {
            let sel = runtimes.selection(Some(&p.job.path));
            for g in sweep_gpus(&sel, sweep_devices.as_deref()) {
                if !acc.contains(&g) {
                    acc.push(g);
                }
            }
            acc
        });
        if let Some(refusal) = gpu_gate(&gpus, args.confirm_gpus) {
            bail!("{refusal}");
        }
    }
    let info = runtimes.info();
    let versions = RuntimeVersions::of(&runtimes);
    // Shared: the burst test's temporary workers compile through the same runtimes.
    let runtimes = Arc::new(Mutex::new(runtimes));
    let mut report = Report::new(info, errors, &sets, warnings);
    // A sweep of this run takes the breadcrumb over: report the one a run that never ended left.
    let data_root = config.data_root();
    // The header prints the warnings so far.
    if all_devices && let Some(left) = breadcrumb::left_behind(&data_root) {
        report.warnings.push(left.message());
    }
    // Declared before the trail, so it is dropped after it: a cancelled run unwinds normally.
    let cancel = Arc::new(AtomicBool::new(false));
    let _interrupts = Interrupts::cancel(cancel.clone());
    let trail = Trail::new(&data_root);
    if !args.json {
        print_header(
            &report,
            &versions,
            cache_dir.as_deref(),
            &sets,
            warmup,
            repeat,
        );
    }

    let params = PostParams {
        confidence_threshold: args.min_confidence.unwrap_or(config.confidence_threshold),
        nms_iou: config.nms_iou,
    };
    let progress = cli_progress(args.json);
    let shared = Shared {
        cache_dir: cache_dir.as_deref(),
        cancel: &cancel,
        progress: &progress,
        priority: priority::PER_DEVICE.then_some(&per_device),
    };

    let ctx = RunCtx {
        args: &args,
        config: &config,
        config_path: &config_path,
        runtimes: &runtimes,
        sweep_devices: &sweep_devices,
        objective,
        metric,
        goal: &goal,
        weights,
        variant_names: &variant_names,
        trail: &trail,
    };

    // Pseudo ground truth for datasets without it (accuracy relative to a reference model).
    if sets.iter().any(|s| !s.annotated()) {
        let pb = shared.bench(&[], 0, 1, params);
        ctx.pseudo_ground_truth(&pb, &jobs, &mut sets, &mut report);
    }

    // Per job: Your cameras without the frames its model trained or validated on.
    let own_sets: Vec<OwnSets> = jobs
        .iter()
        .map(|p| match &p.entry {
            Some(m) => crate::benchmark::cameras::sets_for_model(&config, m, &sets),
            None => (None, None),
        })
        .collect();
    let mut bench = shared.bench(&sets, warmup, repeat, params);
    bench.object_filter = &config.object_filter;
    bench.weights = weights;
    bench.threshold_objective = objective;
    bench.accuracy_metric = metric;
    // Windows: the GPU's video-decode load during each timed phase (another process's decode,
    // such as Blue Iris', shares the iGPU).
    bench.video_decode = true;
    let burst = burst_of(&args, &config)
        .map(|b| crate::benchmark::burst::Burst::new(b, &runtimes, &config));
    if let Some(b) = burst.as_ref().filter(|_| !args.json) {
        eprintln!(
            "burst test after each device's timed runs: {}, {} bursts",
            b.settings.describe(),
            b.bursts
        );
    }
    bench.burst = burst.as_ref();

    let run_id = crate::benchmark::history::new_run_id();
    let mut swept = ctx.run_jobs(
        &mut bench,
        &jobs,
        (&sets, &own_sets),
        all_devices,
        &mut report,
    )?;
    for m in &mut swept {
        m.run_id = Some(run_id.clone());
    }

    if cancel.load(Ordering::SeqCst) {
        // The finished models are kept, as the service keeps a cancelled run's.
        let saved = if all_devices && !swept.is_empty() {
            let results =
                BenchmarkResults::new(HardwareSummary::current(), versions, swept.clone())
                    .with_sets(&sets);
            let end = ctx.save_results(results, &sets, cameras.as_ref(), &mut report);
            // No document is printed after a Ctrl-C, so what it would say goes to stderr.
            for w in report.warnings.iter().filter(|_| args.json) {
                eprintln!("warning: {w}");
            }
            end?;
            (!args.no_save).then(|| results_path(&config_path))
        } else {
            None
        };
        bail!("{}", cancelled_message(swept.len(), saved.as_deref()));
    }

    if all_devices && !swept.is_empty() {
        ctx.finish_sweep(&sets, cameras.as_ref(), versions, &swept, &mut report);
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    }
    Ok(report.ok())
}

/// What every inference of a run has in common.
struct Shared<'a> {
    cache_dir: Option<&'a Path>,
    cancel: &'a AtomicBool,
    progress: &'a (dyn Fn(&crate::benchmark::Progress) + Sync),
    priority: Option<&'a priority::DevicePriority>,
}

impl<'a> Shared<'a> {
    /// A bench over `sets` with them.
    fn bench(
        &self,
        sets: &'a [crate::benchmark::images::ImageSet],
        warmup: usize,
        repeat: usize,
        params: PostParams,
    ) -> Bench<'a> {
        let mut b = Bench::new(sets, warmup, repeat, params);
        b.cache_dir = self.cache_dir;
        b.cancel = Some(self.cancel);
        b.progress = Some(self.progress);
        b.priority = self.priority;
        b
    }
}

/// The checks of `args` that need no runtime: `--apply` / `--apply-threshold` need an existing
/// config file, `--accuracy-weight` is within 0..1.
fn check_args(args: &BenchArgs, config_path: &Path) -> Result<()> {
    if (args.apply || args.apply_threshold) && !config_path.exists() {
        bail!(
            "{} needs a config file; {} does not exist",
            if args.apply {
                "--apply"
            } else {
                "--apply-threshold"
            },
            config_path.display()
        );
    }
    if let Some(w) = args.accuracy_weight
        && !(0.0..=1.0).contains(&w)
    {
        bail!("--accuracy-weight must be between 0 and 1");
    }
    Ok(())
}

/// Progress lines on stderr (none when `quiet`): each model/device load and every 50 timed
/// requests of long runs.
fn cli_progress(quiet: bool) -> impl Fn(&crate::benchmark::Progress) + Sync {
    move |p: &crate::benchmark::Progress| {
        if quiet {
            return;
        }
        if p.phase == Phase::Loading {
            eprintln!("  {} on {} ...", p.model, p.device);
        } else if p.phase == Phase::Burst && p.done == 0 {
            eprintln!("    burst test, {} requests ...", p.total);
        } else if p.phase == Phase::Timing
            && p.total >= 50
            && p.done > 0
            && p.done.is_multiple_of(50)
        {
            eprintln!("    {}/{} requests", p.done, p.total);
        }
    }
}

/// The Compare view of `results` on its default set (pure but for the config's training
/// records and model files, [`crate::benchmark::combos::Parts`]).
pub(crate) fn compare_view(
    config: &Config,
    results: &BenchmarkResults,
    preds: &crate::benchmark::search::StoredPreds,
    now: &std::collections::HashMap<String, crate::benchmark::current::ModelNow>,
    goal: &crate::benchmark::eval::Goal,
    weights: crate::benchmark::grade::Weights,
) -> crate::benchmark::eval::compare::CompareView {
    use crate::benchmark::combos::{Inputs, Parts};
    let parts = Parts::of(results, config);
    let default_model = crate::training::switch::current_default(config);
    let inputs = Inputs {
        results,
        preds: Some(preds),
        now,
        default_model: default_model.as_deref(),
        configured: &parts.configured,
        trained: &parts.trained,
        seen: &parts.seen,
        reachable: &|s| s.dir.as_deref().is_some_and(Path::is_dir),
    };
    crate::benchmark::eval::compare::build(
        &inputs,
        crate::benchmark::eval::compare::Request {
            goal,
            weights,
            set: None,
            scene: None,
        },
    )
}

#[cfg(test)]
mod tests;
