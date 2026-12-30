//! The training stage: what the dataset calls for on top of the recipe ([`train_settings`]), the
//! script's arguments, the data loader workers of the first attempt, and the trainer itself, run
//! until an attempt ends without a restart ([`train_attempts`]; the rule is
//! [`attempt::next_attempt`]).

use super::super::attempt::{self, Ended, Tries};
use super::*;

/// What the training command trains with beyond the request's recipe ([`train_settings`]).
pub(super) struct TrainSettings {
    /// The recipe with the patience the validation split's size calls for.
    recipe: TrainRecipe,
    /// The patience was doubled for a small validation split.
    patience_doubled: bool,
    /// RF-DETR's epochs of a lowered learning rate at a stop point (0 = none).
    anneal: u32,
    lr: Option<super::super::super::recipe::LearningRate>,
    /// The family's convergence rule (one for every trainer, `Convergence` in the script).
    rec: super::super::super::recipe::Recommended,
}

/// Stage 5's start: the patience, anneal and learning rate the dataset calls for, written to the
/// log (early stopping off is reported too).
pub(super) fn train_settings(
    job: &TrainJob,
    prepared: &Prepared,
    log: &mut Log,
    report: &mut dyn FnMut(TrainReport<'_>),
    current: &mut Option<TrainStage>,
) -> TrainSettings {
    let recipe = &job.request.recipe;
    enter(
        current,
        report,
        TrainStage::Train,
        0,
        "starting the trainer",
    );
    // A small validation split: a recommended patience doubles (its metrics are noisy).
    let (patience, convergence_line) = recipe.convergence_patience(prepared.valid_images);
    let patience_doubled = patience != recipe.patience;
    let recipe = TrainRecipe {
        patience,
        ..recipe.clone()
    };
    // RF-DETR: at a stop point the learning rate is lowered over a few more epochs first.
    let anneal = recipe.anneal_epochs();
    let anneal_text = if anneal > 0 {
        format!(
            "; at a stop point the learning rate is lowered over {anneal} more epochs, then \
             training stops"
        )
    } else {
        String::new()
    };
    log.line(&format!("# {convergence_line}{anneal_text}"));
    if let Some(seed) = job.request.train_seed {
        log.line(&format!(
            "# training seed {seed} (the frames are the same for every seed)"
        ));
    }
    // RF-DETR on a small training split: a lower learning rate than rfdetr's default. Unique
    // frames: balancing repeats do not make a dataset larger.
    let lr = recipe.effective_lr(prepared.train_frames);
    log.line(&format!("# {}", recipe.lr_line(prepared.train_frames)));
    if !recipe.early_stopping() {
        let w = format!(
            "early stopping is off (patience {} of {} epochs): every epoch runs; the best one is \
             still exported",
            recipe.patience, recipe.epochs
        );
        log.line(&format!("# {w}"));
        report(TrainReport::Line(&w));
    }
    TrainSettings {
        rec: super::super::super::recipe::recommended(recipe.family),
        recipe,
        patience_doubled,
        anneal,
        lr,
    }
}

/// The training command's arguments at `batch` and `workers`: [`common_args`] with the base
/// weights and the training's settings, then the learning rate, the convergence stop, the stop
/// file and RF-DETR's multi-scale choice.
fn train_args(
    job: &TrainJob,
    t: &TrainSettings,
    scripts: &Scripts,
    dirs: &Dirs,
    weights: &Path,
    (batch, workers): (u32, u32),
) -> Vec<OsString> {
    let recipe = &t.recipe;
    let family = recipe.family;
    // RF-DETR's multi-scale training (`auto`: on when the estimate fits batch 4 with it).
    let multi_scale = recipe.multi_scale_on(job.accelerator.memory_mb(), job.accelerator.target());
    let between: Vec<OsString> = vec![
        "--epochs".into(),
        recipe.epochs.to_string().into(),
        "--batch".into(),
        batch.to_string().into(),
        "--device".into(),
        job.accelerator.device_arg().into(),
        "--workers".into(),
        workers.to_string().into(),
        "--seed".into(),
        job.request
            .trainer_seed(job.options.seed)
            .to_string()
            .into(),
        "--aug-dark".into(),
        recipe.augment.dark.to_string().into(),
        "--aug-noise".into(),
        recipe.augment.noise.to_string().into(),
        "--aug-gray".into(),
        recipe.augment.gray.to_string().into(),
    ];
    let mut args = common_args(recipe, &job.name, scripts, dirs, Some(weights), between);
    if let Some(lr) = t.lr {
        args.push("--lr".into());
        args.push(lr.lr.to_string().into());
        if let Some(e) = lr.encoder {
            args.push("--lr-encoder".into());
            args.push(e.to_string().into());
        }
    }
    // Only when set: the script resolves each trainer's own default.
    if let Some(s) = recipe.lr_schedule {
        args.push("--lr-scheduler".into());
        args.push(s.as_str().into());
    }
    if let Some(f) = recipe.lr_min_factor {
        args.push("--lr-min-factor".into());
        args.push(f.to_string().into());
    }
    if !recipe.select_metric.is_default() {
        args.push("--select-metric".into());
        args.push(recipe.select_metric.id().into());
    }
    // The convergence stop (one rule for every trainer, `Convergence` in the script).
    let rec = &t.rec;
    for (k, v) in [
        ("--patience", recipe.patience.to_string()),
        ("--min-epochs", rec.min_epochs.to_string()),
        ("--min-delta", rec.min_delta.to_string()),
        ("--smooth", rec.smooth.to_string()),
        ("--anneal", t.anneal.to_string()),
    ] {
        args.push(k.into());
        args.push(v.into());
    }
    args.push("--stop-file".into());
    args.push(stop_file(&job.run_dir).into_os_string());
    if family == TrainFamily::Rfdetr {
        args.push("--multi-scale".into());
        args.push(if multi_scale { "on" } else { "off" }.into());
    }
    args
}

/// The data loader workers of the first attempt: the automatic count ([`Workers::Auto`]: the
/// limit of the memory free now, then what earlier runs of this machine and key taught,
/// [`super::super::super::workers::learned`], never above that limit) or the configured one, each
/// logged. Returns (workers, the commit seen when choosing, the automatic limit).
fn first_workers(
    job: &TrainJob,
    recipe: &TrainRecipe,
    machine: &super::super::super::workers::Machine,
    log: &mut Log,
) -> (u32, Option<super::super::super::Commit>, Option<u32>) {
    match job.workers {
        Workers::Auto => {
            let c = super::super::super::workers_now(recipe.family.trainer());
            log.line(&format!("# {}", c.describe()));
            let (n, why) = super::super::super::workers::learned(
                machine,
                &super::super::super::workers::WorkerKey::of(recipe),
                &job.past_runs,
                c.workers,
            );
            let line = super::super::super::workers::sentence(n, &why, c.workers);
            log.line(&format!("# {line}"));
            tracing::info!("training {}: {line}", job.name);
            (n, c.commit, Some(c.workers))
        }
        Workers::Fixed(n) => {
            log.line(&format!(
                "# {}",
                super::super::super::workers::forced_sentence(n)
            ));
            (n, None, None)
        }
    }
}

/// Empties `work` for a restart, but for the user's stop request `stop` in it: Finish now may write
/// that file at any moment, also while this deletes gigabytes. A `work` that is a link is not
/// followed: what it leads to is not this run's to delete.
fn clear_for_restart(work: &Path, stop: &Path) {
    if !std::fs::symlink_metadata(work).is_ok_and(|m| m.is_dir()) {
        let _ = manager::remove_any(work);
        return;
    }
    for e in std::fs::read_dir(work).into_iter().flatten().flatten() {
        if e.path() != stop {
            let _ = manager::remove_any(&e.path());
        }
    }
}

/// Stage 5: the trainer, run until an attempt ends without a restart ([`attempt::next_attempt`]:
/// out of memory early, it restarts with fewer workers or a smaller batch, the user's Finish
/// request carried over), then its resources reported. Returns the recipe at the batch that
/// trained and the script's `done` report; a failure removes `staging` and says why.
#[allow(clippy::too_many_arguments)]
pub(super) fn train_attempts(
    s: &Seams<'_>,
    t: &TrainSettings,
    scripts: &Scripts,
    dirs: &Dirs,
    wdir: &Path,
    opts: &dataset::Options,
    log: &mut Log,
    report: &mut dyn FnMut(TrainReport<'_>),
) -> Result<(TrainRecipe, Option<TrainEvent>)> {
    let job = s.job;
    let paths = &job.paths;
    let recipe = &t.recipe;
    let family = recipe.family;
    let base = s.base;
    let weights = match family.trainer() {
        catalog::Trainer::Transformers => wdir.to_path_buf(),
        _ => wdir.join(
            base.parts
                .first()
                .ok_or_else(|| anyhow!("{} has no file", base.id))?
                .file_name,
        ),
    };
    let machine = super::super::super::workers::Machine::now(&job.accelerator);
    let (workers, start_commit, limit) = first_workers(job, recipe, &machine, log);
    let loaders = super::super::super::worker_loaders(family.trainer());
    // The latest attempt that ran out of host memory (the fewest workers): its workers and
    // median speed.
    let mut host_oom_at: Option<(u32, Option<f64>)> = None;
    let mut at = Tries {
        batch: recipe.batch,
        workers,
        gpu_retries: 0,
        host_retries: 0,
    };
    let mut note: Option<String> = None;
    // A finish request of an earlier run does not end this one at its first epoch. Removed once:
    // one made during an attempt that is retried carries over to the retry (QA-103).
    let stop = stop_file(&job.run_dir);
    if let Err(e) = std::fs::remove_file(&stop)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        bail!("cannot remove the old stop request {}: {e}", stop.display());
    }
    let (res, done, usage, attempt) = loop {
        let mut cmd = env::train_python_cmd(
            paths,
            job.platform,
            Stage::Export,
            &job.run_dir,
            job.timeout,
            train_args(job, t, scripts, dirs, &weights, (at.batch, at.workers)),
        );
        if matches!(job.accelerator, Accelerator::Mps { .. }) {
            for (k, v) in MPS_WATERMARKS {
                // A value in the service's own environment wins (e.g. 0.0 = no limit).
                if std::env::var_os(k).is_none() {
                    cmd.env.push((k.to_string(), v.into()));
                }
            }
        }
        let started = Instant::now();
        let mut tp = TrainProgress {
            note: note.clone(),
            patience: recipe.patience,
            min_delta: t.rec.min_delta_f64(),
            min_epochs: t.rec.min_epochs,
            smooth: t.rec.smooth,
            batch_size: Some(at.batch),
            imgsz: Some(recipe.imgsz),
            settings: Some(progress::RunSettings {
                lr: t.lr.map(|l| l.lr),
                lr_encoder: t.lr.and_then(|l| l.encoder),
                lr_schedule: recipe.effective_lr_schedule(),
                lr_min_factor: recipe.effective_lr_min_factor(),
                select_metric: recipe.select_metric,
                epochs: recipe.epochs,
                patience: recipe.patience,
                patience_doubled: t.patience_doubled,
                batch: recipe.batch,
                workers: Some(at.workers),
                loaders: Some(loaders),
                seed: job.request.train_seed,
                scene: Some(job.request.scene.as_str().to_string()),
                gpu: Some(job.accelerator.name().to_string()),
                ignore: Some(opts.ignore),
                negative_share: Some(opts.negative_share),
                static_cap: Some(
                    opts.static_cap
                        .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX)),
                ),
            }),
            ..TrainProgress::default()
        };
        let mut done: Option<TrainEvent> = None;
        // Commit, RAM and page-ins from here to the export (the baseline is read first).
        let sampler = super::super::super::workers::sampler::Sampler::start();
        let res = s.runner.run(
            &cmd,
            &mut |l| {
                log.line(l);
                match progress::parse_line(l) {
                    Some(ev @ TrainEvent::Done { .. }) => done = Some(ev),
                    Some(ev) => {
                        tp.apply(&ev, started.elapsed().as_secs_f64());
                        if tp.phase.is_some() {
                            sampler.stop();
                        }
                        let pct =
                            super::super::super::estimate::to_u64(tp.fraction() * 100.0).min(100);
                        let d = tp.describe();
                        report(TrainReport::Stage {
                            stage: TrainStage::Train,
                            percent: u8::try_from(pct).unwrap_or(100),
                            detail: &d,
                        });
                        report(TrainReport::Progress(&tp));
                    }
                    None => report(TrainReport::Line(l)),
                }
            },
            s.cancel,
        );
        let usage = sampler.finish();
        let speed = (
            super::super::super::workers::median_metric(&tp.history, "img_s"),
            super::super::super::workers::median_metric(&tp.history, "data_wait"),
        );
        let lines = res.as_ref().err().and_then(|e| {
            e.downcast_ref::<crate::resources::export::ChildFailed>()
                .map(|c| c.lines.as_slice())
        });
        let end = Ended {
            host_oom: lines.is_some_and(|l| host_out_of_memory_line(l).is_some()),
            gpu_oom: lines.is_some_and(|l| out_of_memory_line(l).is_some()),
            cancelled: s.cancel.load(Ordering::Relaxed),
            keep: keeps_checkpoints(&tp, family.trainer(), &dirs.work),
            epochs: tp.history.len(),
        };
        if end.host_oom {
            // Each restart halves the workers: the latest such attempt has the fewest.
            host_oom_at = Some((at.workers, speed.0));
        }
        if let Some(retry) = attempt::next_attempt(&end, &at) {
            at = retry.next(at);
            let msg = retry.message();
            tracing::warn!("training {}: {msg}", job.id);
            log.line(&format!("# {msg}"));
            report(TrainReport::Line(&msg));
            if let Some(b) = retry.new_batch() {
                report(TrainReport::Batch(b));
            }
            report(TrainReport::Stage {
                stage: TrainStage::Train,
                percent: 0,
                detail: &msg,
            });
            clear_for_restart(&dirs.work, &stop);
            reset_staging(&dirs.staging)?;
            if stop.exists() {
                // QA-103: the user's Finish now holds for the retry, which stops after its first
                // epoch and exports it, rather than training to the end.
                let line = "finish requested: the retry stops after its first epoch";
                log.line(&format!("# {line}"));
                report(TrainReport::Line(line));
            }
            note = Some(msg);
            continue;
        }
        break (res, done, usage, speed);
    };
    let workers = at.workers;
    let resources = super::super::super::workers::RunResources {
        workers,
        loaders,
        forced: matches!(job.workers, Workers::Fixed(_)),
        limit,
        machine,
        img_s: attempt.0,
        data_wait: attempt.1,
        commit_start: usage.commit_start,
        commit_peak: usage.commit_peak,
        commit_limit_at_peak: usage.commit_limit_at_peak,
        ram_start: usage.ram_start,
        ram_min: usage.ram_min,
        page_ins_peak: usage.page_ins_peak,
        samples: usage.samples,
        host_oom: host_oom_at.map(|(n, _)| n),
        // The measured attempt's own speed is `img_s`.
        host_oom_img_s: host_oom_at
            .filter(|(n, _)| *n != workers)
            .and_then(|(_, v)| v),
    };
    log.line(&format!("# {}", resources.describe()));
    report(TrainReport::Resources(&resources));
    let finished_recipe = TrainRecipe {
        batch: at.batch,
        ..recipe.clone()
    };
    if let Err(e) = res {
        let _ = manager::remove_any(&dirs.staging);
        if super::super::super::import::disk::is_disk_full(&e) {
            return Err(explain_full_disk(e, &job.run_dir));
        }
        if let Some(why) = e
            .downcast_ref::<crate::resources::export::ChildFailed>()
            .and_then(|c| {
                let host = HostMemory {
                    windows: job.platform.os == "windows",
                    workers,
                    commit: start_commit,
                };
                classify_train_failure(&c.lines, &finished_recipe, &host)
            })
        {
            return Err(e.context(why));
        }
        return Err(env::explain_train_failure(
            e,
            paths,
            job.platform,
            TRAINING_TASK,
        ));
    }
    Ok((finished_recipe, done))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// A restart begins with an empty `work` folder, in which only a stop request stays, whenever it
    /// was written (Finish now during the deletion was lost).
    #[test]
    fn a_restart_clears_all_but_the_stop_request() {
        let run = crate::test_dirs::TempDir::new("job-restart");
        let (work, stop) = (run.join("work"), stop_file(&run));
        // No such folder yet: nothing to do.
        clear_for_restart(&work, &stop);
        std::fs::create_dir_all(work.join("run/weights")).unwrap();
        std::fs::write(work.join("run/weights/last.pt"), "w").unwrap();
        std::fs::write(work.join("args.yaml"), "a").unwrap();
        // The same name elsewhere is no stop request.
        std::fs::write(work.join("run/stop-request"), "x").unwrap();
        std::fs::write(&stop, "now").unwrap();
        clear_for_restart(&work, &stop);
        let left: Vec<PathBuf> = std::fs::read_dir(&work)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(left, std::slice::from_ref(&stop));
        assert_eq!(std::fs::read_to_string(&stop).unwrap(), "now");
    }

    #[test]
    fn a_restart_deletes_nothing_behind_a_linked_work_folder() {
        let t = crate::test_dirs::TempDir::new("job-restart-link");
        let (mine, work) = (t.join("mine"), t.join("run/work"));
        std::fs::create_dir_all(&mine).unwrap();
        std::fs::create_dir_all(t.join("run")).unwrap();
        std::fs::write(mine.join("photo.jpg"), "p").unwrap();
        crate::test_dirs::link_dir(&mine, &work);
        clear_for_restart(&work, &work.join("stop-request"));
        assert!(mine.join("photo.jpg").is_file());
    }
}
