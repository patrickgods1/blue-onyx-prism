//! `train run`: the jobs of its models, scenes and seeds, queued together and followed to their end, with
//! the lines a run prints and the comparison of a `--scene` group. [`CliHooks`] adds a trained model to
//! the config file and benchmarks it.

use super::args::RunArgs;
use super::{follow, load_config};
use crate::config::Config;
use crate::resources::catalog;
use crate::resources::export::train::{self as env, TrainPaths};
use crate::training::compare::{self, CompareRun};
use crate::training::dataset::SceneFilter;
use crate::training::job::{BenchSummary, Hooks, TrainJob, TrainOutput, TrainRequest};
use crate::training::recipe::{self, Augment, TrainRecipe};
use crate::training::service::{self, RunState, TrainingService};
use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

/// `train run`: one or several training runs in a row, followed until they end.
pub(super) fn cmd_run(config: &Config, path: &Path, a: RunArgs) -> Result<bool> {
    let RunArgs {
        models,
        data,
        epochs,
        patience,
        batch,
        imgsz,
        lr,
        lr_schedule,
        lr_min_factor,
        select_metric,
        multi_scale,
        night_aug,
        aug_dark,
        aug_noise,
        aug_gray,
        seeds,
        name,
        allow_large,
        install_dir,
        gpu,
        no_register,
        no_benchmark,
        benchmark_sets,
        benchmark_devices,
        keep_work,
        ignore_memory_check,
        verbose,
    } = a;
    let scenes = data.scenes();
    if name.is_some() && (models.len() > 1 || scenes.len() > 1) {
        bail!("--name needs exactly one --model and one --scene");
    }
    // `--static-cap` and `--ignore` over the config's (in memory only; the hooks read the
    // file again).
    let config = data.with_plan_flags(config);
    // Several runs of different scenes or seeds are compared on the same held-out frames.
    let group = (scenes.len() as u64 * seeds > 1).then(|| {
        format!(
            "cmp-{}",
            crate::clock::name_stamp(std::time::SystemTime::now())
        )
    });
    // A chosen GPU: its lane, memory and suggested batches.
    let cap = super::super::capability_now().for_gpu(gpu.as_deref())?;
    eprintln!("{}", cap.summary());
    let Some(accel) = cap.accelerator.clone() else {
        for r in &cap.reasons {
            eprintln!("  {r}");
        }
        return Ok(false);
    };
    let paths = TrainPaths::for_config(&config);
    let platform = catalog::Platform::current();
    if !env::train_env_ready(&paths, platform, accel.lane())
        && !(allow_large || config.allow_large_downloads)
    {
        let (dl, disk) = accel.lane().estimate();
        bail!(
            "the training environment (PyTorch {} and the trainers) is a large download \
             (about {} GB, {} GB on disk under {}); rerun with --allow-large",
            accel.lane().as_str(),
            dl / 1_000_000_000,
            disk / 1_000_000_000,
            paths.export.tools.display()
        );
    }
    let mut base = Augment::default();
    if night_aug {
        base = Augment::NIGHT;
    }
    let augment = Augment {
        dark: aug_dark.unwrap_or(base.dark),
        noise: aug_noise.unwrap_or(base.noise),
        gray: aug_gray.unwrap_or(base.gray),
    };
    let benchmark_devices =
        super::super::config::benchmark_devices(if benchmark_devices.is_empty() {
            &config.training.benchmark_devices
        } else {
            &benchmark_devices
        })?;
    let balance = data.balance(&config)?;
    if !balance.is_off() {
        eprintln!("balance: {}", balance.describe());
    }
    let mut jobs = Vec::new();
    for m in &models {
        let (family, size) = recipe::parse_label(m).with_context(|| {
            format!("unknown model label '{m}' (e.g. yolo26n, rfdetr-nano, rt-detrv2-s, dfine-s)")
        })?;
        let r = recipe::build_recipe(
            family,
            size,
            &recipe::RecipeInputs {
                epochs,
                patience,
                imgsz,
                batch,
                lr,
                lr_schedule: lr_schedule.as_deref().and_then(recipe::LrSchedule::parse),
                lr_min_factor,
                select_metric,
                augment,
                multi_scale: recipe::MultiScale::parse(&multi_scale).unwrap_or_default(),
            },
            &config.training,
            &cap,
        )?;
        for (scene, i) in scenes.iter().flat_map(|s| (0..seeds).map(move |i| (s, i))) {
            let req = TrainRequest {
                recipe: r.clone(),
                datasets: data.datasets.clone(),
                include_public: data.public,
                scene: *scene,
                classes: data.class_list(),
                rename: data.rename.iter().cloned().collect::<BTreeMap<_, _>>(),
                benchmark_sets: benchmark_sets.clone(),
                benchmark_devices: benchmark_devices.clone(),
                allow_large,
                install_dir: install_dir.clone(),
                gpu: gpu.clone(),
                excluded: data.excluded,
                balance: balance.clone(),
                compare_group: group.clone(),
                train_seed: (seeds > 1).then_some(i),
                ignore_memory_check,
            };
            let run_name = seed_run_name(name.as_deref(), &req.recipe, req.scene, i);
            let mut job = super::super::plan_job(&config, req, &cap, run_name)?;
            job.keep_work = keep_work;
            jobs.push(job);
        }
    }
    super::super::check_jobs(&config, &jobs)?;
    let hooks: Arc<dyn Hooks> = Arc::new(CliHooks {
        config_path: path.to_path_buf(),
        register: !no_register,
        benchmark: !no_register && !no_benchmark,
    });
    if !no_register && !no_benchmark {
        eprintln!("{BASELINE_NOTE}");
    }
    let fetcher = Arc::new(crate::resources::export::cli_fetcher(&config.data_root()));
    let svc = TrainingService::start_owner(
        Arc::new(crate::resources::export::SystemRunner),
        fetcher,
        hooks,
        super::super::runs_file(&config),
        super::super::ledger::Ledger::in_root(&config.data_root()),
    )
    .map_err(anyhow::Error::msg)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let _ctrl_c = crate::resources::export::CtrlC::cancels_named(cancel.clone(), "the training");
    let ids = queue_runs(&svc, jobs)?;
    let mut ok = true;
    let mut finished: Vec<service::RunRecord> = Vec::new();
    for id in &ids {
        let mut balance_shown = false;
        // One line per stage or percent change, else at most every 10 s.
        let end = follow::follow(
            || svc.wait_logged(id, Duration::from_secs(1)),
            |r: &service::RunRecord| follow::Shown {
                busy: r.state.is_busy(),
                running: r.state == RunState::Running,
                line: run_line(r),
                key: (r.stage, r.percent),
                log: &r.log,
            },
            (None, 0),
            &cancel,
            &|| {
                for i in &ids {
                    svc.cancel(i);
                }
            },
            verbose,
            &mut |r: &service::RunRecord| {
                if let Some(b) = balance_note(r.dataset.as_ref(), &mut balance_shown) {
                    eprintln!("[{}] balanced: {b}", r.name);
                }
            },
            &mut |l| eprintln!("{l}"),
        );
        if let Some(r) = end {
            report_run(&r);
            ok &= r.state == RunState::Done;
            finished.push(r);
        }
    }
    svc.shutdown();
    if group.is_some() {
        println!();
        println!("{}", compare_text(&finished));
    }
    Ok(ok)
}

/// Queue the runs of one `train run`, all or none ([`TrainingService::enqueue_all`]), and list them
/// when there are several; returns their ids.
pub(super) fn queue_runs(svc: &TrainingService, jobs: Vec<TrainJob>) -> Result<Vec<String>> {
    let listed: Vec<String> = jobs
        .iter()
        .map(|j| format!("  {} ({})", j.name, j.request.scene.as_str()))
        .collect();
    let ids = svc.enqueue_all(jobs).map_err(anyhow::Error::msg)?;
    if listed.len() > 1 {
        eprintln!("queued {} runs:\n{}", listed.len(), listed.join("\n"));
    }
    Ok(ids)
}

/// The comparison table of the finished runs of a `--scene` group.
fn compare_text(runs: &[service::RunRecord]) -> String {
    let runs: Vec<CompareRun> = runs
        .iter()
        .map(|r| CompareRun {
            name: r.name.clone(),
            model: r.request.recipe.label(),
            scene: r.request.scene,
            classes: r.dataset.as_ref().map_or_else(
                || r.request.classes.clone().unwrap_or_default(),
                |d| d.classes.clone(),
            ),
            rename: r.request.rename.clone(),
            excluded: r.request.excluded,
            ignore: r
                .progress
                .as_ref()
                .and_then(|p| p.settings.as_ref())
                .map(super::super::progress::RunSettings::ignore_mode),
            negative_share: r
                .progress
                .as_ref()
                .and_then(|p| p.settings.as_ref())
                .and_then(|s| s.negative_share),
            static_cap: r
                .progress
                .as_ref()
                .and_then(|p| p.settings.as_ref())
                .and_then(|s| s.static_cap),
            workers: r
                .progress
                .as_ref()
                .and_then(|p| p.settings.as_ref())
                .and_then(|s| s.workers),
            balance: r.request.balance.clone(),
            best_epoch: r
                .progress
                .as_ref()
                .and_then(|p| p.best.as_ref())
                .map(|b| b.epoch),
            stopped_epoch: r
                .progress
                .as_ref()
                .and_then(|p| p.stopped.as_ref())
                .map(|s| s.epoch),
            seed: r.request.train_seed,
            select_metric: r.select_metric(),
            select_classes: super::super::progress::selected_classes(r.progress.as_ref()),
            bench: r.benchmark.clone(),
        })
        .collect();
    compare::compare(&runs).render_text()
}

/// The balance result a run's record carries, the first time it does (`shown` remembers it).
/// QA-100: read from [`service::DatasetCounts::balance_summary`], never parsed out of log text
/// (the job writes its `dataset: balanced:` line to train.log only).
pub(super) fn balance_note<'a>(
    d: Option<&'a service::DatasetCounts>,
    shown: &mut bool,
) -> Option<&'a str> {
    if *shown {
        return None;
    }
    let b = d?.balance_summary.as_deref()?;
    *shown = true;
    Some(b)
}

/// A run's progress line: "[<name>]  40% <describe>".
pub(super) fn run_line(r: &service::RunRecord) -> String {
    format!("[{}] {:>3}% {}", r.name, r.percent, r.describe())
}

pub(super) fn report_run(r: &service::RunRecord) {
    println!("{}: {}", r.name, r.describe());
    if let Some(d) = &r.dataset {
        println!(
            "  dataset: {} training, {} validation, {} held-out images; classes {}",
            d.train_images,
            d.valid_images,
            d.heldout_images,
            d.classes.join(", ")
        );
        for w in &d.warnings {
            println!("  warning: {w}");
        }
    }
    if let Some(o) = &r.output {
        println!(
            "  model: {} (family {}, licence {}), provenance {}",
            o.onnx.display(),
            o.family,
            o.license,
            o.provenance.display()
        );
    }
    if let Some(m) = &r.registered {
        println!("  {m}");
    }
    if let Some(b) = &r.benchmark {
        println!(
            "  benchmark on {}: {} images, {} on {}, AP50 {}",
            b.datasets.join(", "),
            b.images,
            b.ms_p50
                .map_or_else(|| "?".into(), |m| format!("{m:.1} ms")),
            b.device.as_deref().unwrap_or("?"),
            b.ap50.map_or_else(|| "n/a".into(), |a| format!("{a:.3}"))
        );
    }
    if let Some(e) = &r.benchmark_error {
        println!("  benchmark failed: {e}");
    }
}

/// The name of repeat `i` of a run: none (the default name) or the typed one for the first;
/// `-s<i>` after it for the others (default names of repeats are made here: they share the
/// stamp's minute).
pub(super) fn seed_run_name(
    name: Option<&str>,
    recipe: &TrainRecipe,
    scene: SceneFilter,
    i: u64,
) -> Option<String> {
    if i == 0 {
        return name.map(str::to_string);
    }
    let base = name.map(str::to_string).unwrap_or_else(|| {
        let stamp = crate::clock::zone()
            .wall(std::time::SystemTime::now())
            .format("%Y%m%d-%H%M")
            .to_string();
        recipe.default_name(scene.label(), &stamp)
    });
    Some(format!("{base}-s{i}"))
}

/// Printed before a run that benchmarks: `CliHooks` has no `baseline`, so the comparison with the
/// current default model happens on the Train tab only.
pub(super) const BASELINE_NOTE: &str = "note: the comparison with the current default model is on the Train tab only; this command benchmarks the new model alone";

/// The CLI's [`Hooks`]: the config file is edited like `add-model` does; the benchmark runs in
/// this process with its own runtimes.
pub(super) struct CliHooks {
    pub(super) config_path: PathBuf,
    pub(super) register: bool,
    pub(super) benchmark: bool,
}

impl Hooks for CliHooks {
    fn register(&self, out: &TrainOutput) -> Result<String> {
        if !self.register {
            return Ok(format!(
                "{} installed (--no-register: not added to the config)",
                out.name
            ));
        }
        // Under the config lock (QA-016): a page save of a running service is never undone.
        let edited = crate::config_file::edit_file(
            &self.config_path,
            crate::config_file::Missing::Default,
            |cfg| add_trained_model(cfg, out),
        )?;
        Ok(format!("{} ({})", edited.value, self.config_path.display()))
    }

    fn config_has_model(&self, name: &str) -> bool {
        // A config that does not load is left to `register`, which names the problem.
        load_config(&self.config_path).is_ok_and(|c| {
            c.models
                .iter()
                .any(|m| crate::model::name::same_model_name(&m.effective_name(), name))
        })
    }

    fn benchmark(
        &self,
        out: &TrainOutput,
        extra: &[String],
        devices: &[String],
        cancel: &AtomicBool,
    ) -> Result<Option<BenchSummary>> {
        if !self.benchmark {
            return Ok(None);
        }
        let svc = crate::benchmark::service::BenchmarkService::new();
        let path = self.config_path.clone();
        let ctx = move || crate::benchmark::service::RunContext {
            config: load_config(&path).unwrap_or_default(),
            results_path: crate::benchmark::results_path(&path),
            runtimes: None,
            loaded: Default::default(),
            resources: None,
            profile: None,
            metrics: None,
        };
        super::super::bench::run(
            &svc,
            &ctx,
            &out.name,
            super::super::bench::datasets(&out.name, out.heldout.as_deref(), extra),
            devices,
            cancel,
        )
    }
}

/// Add the trained model to `cfg` the way `add-model` does (path, name, family, classes).
pub fn add_trained_model(cfg: &mut Config, out: &TrainOutput) -> Result<String> {
    let req = crate::resources::actions::CustomModel {
        path: out.onnx.to_string_lossy().into_owned(),
        name: Some(out.name.clone()),
        family: out.family,
        classes: Some(out.yaml.to_string_lossy().into_owned()),
    };
    crate::resources::actions::add_custom_model(cfg, &req)
        .map_err(|e| anyhow::anyhow!("{}", e.message()))
}
