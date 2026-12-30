//! The stages of one run ([`stages`], the driver behind [`super::run_training`]), one function
//! each, in order: the run's checks and its log, lock and busy marker, then [`setup_env`],
//! [`self_check`], either [`export_retry`] (an export-only run) or [`fetch_weights`],
//! [`assemble_dataset`], [`train_settings`] and [`train_attempts`] (both in `stages/attempts.rs`: the
//! trainer, restarted on running out of memory by [`super::attempt::next_attempt`]), and then
//! [`Finish::run`] (install, register, benchmark). Every stage reports through `report` and records
//! the stage a failure happens in through `current` ([`enter`]); both are passed apart, as `&mut`.

use super::*;

mod attempts;

use attempts::{train_attempts, train_settings};

/// What every stage reads: the job and the run's seams (never the report, which the stages take
/// apart, as `&mut`).
#[derive(Clone, Copy)]
struct Seams<'a> {
    job: &'a TrainJob,
    /// The recipe's base weights ([`TrainRecipe::base`]).
    base: &'static Resource,
    runner: &'a dyn CommandRunner,
    fetcher: &'a dyn Fetcher,
    cancel: &'a AtomicBool,
}

/// The scripts [`env::write_scripts`] wrote for the run.
struct Scripts {
    train: PathBuf,
    export: PathBuf,
}

/// The folders the trainer reads and writes.
struct Dirs {
    /// The prepared dataset (`<run>/data`).
    data: PathBuf,
    /// Where it writes the exported model (`<models>/.<name>.train-staging`).
    staging: PathBuf,
    /// Its checkpoints and scratch (`<run>/work`).
    work: PathBuf,
}

/// The arguments the training and the export-only commands share, in their order: the script,
/// the model (trainer, family, size, name), `--weights` when given, the dataset and input size,
/// `between` (the training's own settings), then where the script writes.
fn common_args(
    recipe: &TrainRecipe,
    name: &str,
    scripts: &Scripts,
    dirs: &Dirs,
    weights: Option<&Path>,
    between: Vec<OsString>,
) -> Vec<OsString> {
    let family = recipe.family;
    let mut args: Vec<OsString> = vec![
        scripts.train.clone().into_os_string(),
        "--trainer".into(),
        family.trainer().as_str().into(),
        "--family".into(),
        family.as_str().into(),
        "--size".into(),
        recipe.size.clone().into(),
        "--name".into(),
        name.into(),
    ];
    if let Some(w) = weights {
        args.push("--weights".into());
        args.push(w.as_os_str().to_owned());
    }
    args.extend([
        "--data".into(),
        dirs.data.clone().into_os_string(),
        "--imgsz".into(),
        recipe.imgsz.to_string().into(),
    ]);
    args.extend(between);
    args.extend([
        "--out-dir".into(),
        dirs.staging.clone().into_os_string(),
        "--work".into(),
        dirs.work.clone().into_os_string(),
        "--export-script".into(),
        scripts.export.clone().into_os_string(),
    ]);
    args
}

/// An empty `staging` folder: whatever an earlier attempt left there removed. The caller holds
/// its busy guard ([`crate::storage::Busy`]). Only in an install folder that is there: made with its
/// whole path, it would be in the place of a drive that went during the training.
fn reset_staging(staging: &Path) -> Result<()> {
    manager::remove_any(staging)?;
    crate::collect::layout::create_folder(staging)
        .with_context(|| format!("creating {}", staging.display()))
}

/// `<models>/.<name>.train-staging`.
fn staging_dir(models: &Path, name: &str) -> PathBuf {
    models.join(format!(".{name}.train-staging"))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stages(
    job: &TrainJob,
    held: Option<&TrainLock>,
    runner: &dyn CommandRunner,
    fetcher: &dyn Fetcher,
    hooks: &dyn Hooks,
    report: &mut dyn FnMut(TrainReport<'_>),
    cancel: &AtomicBool,
    current: &mut Option<TrainStage>,
) -> Result<RunOutcome> {
    let recipe = &job.request.recipe;
    recipe.validate()?;
    super::super::recipe::valid_model_name(&job.name)?;
    let paths = &job.paths;
    let models = job.install_dir();
    let family = recipe.family;
    let base = recipe.base()?;
    let s = Seams {
        job,
        base,
        runner,
        fetcher,
        cancel,
    };
    // The drive may have gone since the run was queued.
    if let Some(why) = install_folder_problem(job) {
        bail!("{why}");
    }
    if let Some(what) = in_the_way(models, &job.name, Some(&job.id))? {
        // An export keeps its run's name.
        if job.export_only.is_some() {
            bail!("{what}");
        }
        bail!("{what}, or choose another model name");
    }
    if hooks.config_has_model(&job.name) {
        bail!(
            "the config already has a model named {} (added after this run was queued); remove \
             that model first, or train again under another name",
            job.name
        );
    }
    if let Some(r) = &job.export_only {
        if !r.checkpoint.exists() {
            bail!(
                "the checkpoint {} is gone; train the model again",
                r.checkpoint.display()
            );
        }
        preflight::check_disk(vec![preflight::VolumeNeed {
            dir: models.to_path_buf(),
            bytes: super::super::retry::EXPORT_BYTES,
            advice: preflight::MODELS_ADVICE,
        }])?;
    }
    std::fs::create_dir_all(&job.run_dir)
        .with_context(|| format!("creating {}", job.run_dir.display()))?;
    let mut log = Log::open(&job.run_dir.join(LOG_FILE));
    log.line(&format!(
        "# {} {} on {} ({})",
        crate::long_version(),
        recipe.label(),
        job.accelerator.describe(),
        job.id
    ));
    // Taken here, or held by the task this run is part of (for the whole task).
    let _lock = match held {
        Some(l) if l.path() == paths.train_lock_file() => None,
        Some(l) => bail!(
            "the training lock held is {}, not this run's {}",
            l.path().display(),
            paths.train_lock_file().display()
        ),
        None => Some(TrainLock::try_acquire(&paths.train_lock_file())?),
    };
    // The run's liveness marker (`<run dir>.busy`, [`crate::storage::busy`]) for the whole run: a
    // queue that opens the folder, Remove with files and Retry export tell from it a run another
    // process trains from one a crash left ([`super::super::service::run_in_use`]). Its folder
    // stays when the run ends. A fold of a dataset check (`held`) is no queue run and holds none.
    let _alive = held
        .is_none()
        .then(|| crate::storage::Busy::hold(&job.run_dir));

    // The memory commit, before the run's first Python process (the environment's tools, the
    // self-check, the trainer). Each run of a queue (a seed, another model) is checked at its own
    // start; an export retry trains nothing and is not checked.
    if job.export_only.is_none() {
        super::super::commit::gate(
            &super::super::trainer_commit_need(family, job.workers),
            (job.headroom)().as_ref(),
            job.request.ignore_memory_check,
            &mut |l| {
                log.line(l);
                report(TrainReport::Line(l));
            },
        )?;
    }

    // 1. Environment.
    setup_env(&s, &mut log, report, current)?;
    check(cancel)?;

    // 2. Self-check.
    let scripts = self_check(&s, &mut log, report, current)?;
    check(cancel)?;
    let finish = Finish {
        job,
        base,
        hooks,
        cancel,
    };
    if let Some(retry) = &job.export_only {
        return export_retry(&s, retry, &scripts, &finish, &mut log, report, current);
    }

    // 3. Weights (and the public subset).
    let (wdir, public_dir) = fetch_weights(&s, report, current)?;

    // 4. Dataset.
    let (opts, prepared) = assemble_dataset(&s, &public_dir, &mut log, report, current)?;
    check(cancel)?;

    // 5. Train (the script also exports and checks the ONNX).
    let settings = train_settings(job, &prepared, &mut log, report, current);
    // Before the busy marker, which would make the folder with its whole path.
    make_install_folder(job)?;
    let staging = staging_dir(models, &job.name);
    // Held until this returns, then removed (also on the early errors that skip their own
    // cleanup): a crash leaves it to the storage sweep ([`crate::storage::sweep`]).
    let _staging = crate::storage::Busy::hold(&staging).remove_target_on_drop();
    reset_staging(&staging)?;
    let dirs = Dirs {
        data: job.run_dir.join("data"),
        staging,
        work: job.run_dir.join("work"),
    };
    let (finished_recipe, done) = train_attempts(
        &s, &settings, &scripts, &dirs, &wdir, &opts, &mut log, report,
    )?;
    check(cancel)?;
    finish.run(
        &finished_recipe,
        prepared,
        done,
        &dirs.staging,
        &mut log,
        report,
        current,
    )
}

/// Stage 1: the training environment (uv, Python, the lock's packages, the Visual C++ runtime),
/// its progress mapped onto the setup stage.
fn setup_env(
    s: &Seams<'_>,
    log: &mut Log,
    report: &mut dyn FnMut(TrainReport<'_>),
    current: &mut Option<TrainStage>,
) -> Result<()> {
    let job = s.job;
    enter(
        current,
        report,
        TrainStage::Setup,
        0,
        "checking the toolchain",
    );
    let ej = env::env_job(&job.paths, s.base, job.platform);
    env::prepare_train_env(
        &ej,
        job.accelerator.lane(),
        s.runner,
        s.fetcher,
        &mut |p| match p {
            Progress::Stage {
                stage,
                percent,
                detail,
            } => {
                let pct = pyenv::setup_share(stage, percent);
                let d = format!("{}: {detail}", stage.label());
                report(TrainReport::Stage {
                    stage: TrainStage::Setup,
                    percent: u8::try_from(pct.min(100)).unwrap_or(100),
                    detail: &d,
                });
            }
            Progress::Line { line, .. } => {
                log.line(line);
                report(TrainReport::Line(line));
            }
        },
        s.cancel,
    )
    .map_err(pyenv::env_error)?;
    Ok(())
}

/// Stage 2: the scripts written, then `train_model.py --self-check` (PyTorch imports and sees the
/// run's GPU), skipped when nothing it checks changed since the last one passed
/// ([`super::super::self_check`]; any doubt runs it).
fn self_check(
    s: &Seams<'_>,
    log: &mut Log,
    report: &mut dyn FnMut(TrainReport<'_>),
    current: &mut Option<TrainStage>,
) -> Result<Scripts> {
    let job = s.job;
    let paths = &job.paths;
    enter(
        current,
        report,
        TrainStage::SelfCheck,
        0,
        "importing PyTorch and the trainer",
    );
    let (train_script, export_script) = env::write_scripts(paths)?;
    let trainer = job.request.recipe.family.trainer().as_str();
    // Skipped when nothing it checks changed since the last check that passed; any doubt runs it.
    let check_marker = super::super::self_check::marker_path(paths);
    let check_key = super::super::self_check::key(trainer, &job.accelerator.device_arg());
    let check_fp =
        super::super::self_check::fingerprint(paths, job.platform, &job.accelerator, trainer);
    let skipped_since = check_fp.as_ref().and_then(|fp| {
        super::super::self_check::skip_since(
            &check_marker,
            &check_key,
            fp,
            std::time::SystemTime::now(),
        )
    });
    if let Some(at) = skipped_since {
        let l = format!(
            "self-check skipped (unchanged since {}: the same environment, scripts, GPU and \
             trainer passed it then)",
            crate::clock::display(std::time::UNIX_EPOCH + Duration::from_secs(at))
        );
        log.line(&format!("# {l}"));
        report(TrainReport::Line(&l));
        enter(current, report, TrainStage::SelfCheck, 100, &l);
        return Ok(Scripts {
            train: train_script,
            export: export_script,
        });
    }
    let lane = job.accelerator.lane();
    let cmd = env::train_python_cmd(
        paths,
        job.platform,
        Stage::SelfCheck,
        &paths.scripts,
        SELF_CHECK_TIMEOUT,
        vec![
            train_script.clone().into_os_string(),
            "--self-check".into(),
            "--trainer".into(),
            trainer.into(),
            // The test kernel runs on the run's GPU (another GPU may have other kernels).
            "--device".into(),
            job.accelerator.device_arg().into(),
        ],
    );
    let mut seen: Option<TrainEvent> = None;
    s.runner
        .run(
            &cmd,
            &mut |l| {
                log.line(l);
                report(TrainReport::Line(l));
                if let Some(ev @ TrainEvent::SelfCheck { .. }) = progress::parse_line(l) {
                    seen = Some(ev);
                }
            },
            s.cancel,
        )
        .map_err(|e| env::explain_train_failure(e, paths, job.platform, TRAINING_TASK))
        .context("the training environment's self-check failed")?;
    match seen {
        Some(TrainEvent::SelfCheck {
            cuda, mps, cuda_ok, ..
        }) => match &job.accelerator {
            Accelerator::Cuda { name, .. } if !cuda => bail!(
                "PyTorch does not see the NVIDIA GPU {name}: the driver may be too old for the \
                 PyTorch {} build; update the NVIDIA driver and try again",
                lane.as_str()
            ),
            Accelerator::Cuda {
                name,
                compute_capability,
                ..
            } if cuda_ok == Some(false) => bail!(
                "a test kernel failed on {name} (compute capability {compute_capability}): the \
                 PyTorch {} build has no kernels for it",
                lane.as_str()
            ),
            Accelerator::Mps { .. } if !mps => bail!(
                "PyTorch reports no Apple MPS device (macOS 14 or newer on Apple silicon is needed)"
            ),
            _ => {}
        },
        _ => bail!("the self-check printed no device report; the training script is damaged"),
    }
    if let Some(fp) = &check_fp
        && let Err(e) = super::super::self_check::record(
            &check_marker,
            &check_key,
            fp,
            std::time::SystemTime::now(),
        )
    {
        tracing::warn!("training {}: {e:#} (the next run checks again)", job.id);
    }
    enter(
        current,
        report,
        TrainStage::SelfCheck,
        100,
        "PyTorch sees the GPU",
    );
    Ok(Scripts {
        train: train_script,
        export: export_script,
    })
}

/// An export-only run ([`TrainJob::export_only`]) after its self-check: the failed run's best
/// checkpoint exported on its own dataset, then [`Finish::run`].
fn export_retry(
    s: &Seams<'_>,
    retry: &ExportRetry,
    scripts: &Scripts,
    finish: &Finish<'_>,
    log: &mut Log,
    report: &mut dyn FnMut(TrainReport<'_>),
    current: &mut Option<TrainStage>,
) -> Result<RunOutcome> {
    let job = s.job;
    let (paths, models) = (&job.paths, job.install_dir());
    let data_dir = job.run_dir.join("data");
    let prepared = dataset::read_prepared(&data_dir)?;
    let work = super::super::retry::work_dir(&job.run_dir);
    // The script reads its own scratch back (RF-DETR's copy of the checkpoint), and a link in its
    // place would make it load another file: it starts without any.
    for scratch in ["export", "rfdetr-export-weights"] {
        manager::remove_any(&work.join(scratch))?;
    }
    make_install_folder(job)?;
    let staging = staging_dir(models, &job.name);
    // Held until this returns, then removed: a crash leaves it to the storage sweep.
    let _staging = crate::storage::Busy::hold(&staging).remove_target_on_drop();
    reset_staging(&staging)?;
    enter(
        current,
        report,
        TrainStage::Train,
        0,
        "exporting the best checkpoint",
    );
    let dirs = Dirs {
        data: data_dir,
        staging,
        work,
    };
    let mut args = common_args(
        &job.request.recipe,
        &job.name,
        scripts,
        &dirs,
        None,
        Vec::new(),
    );
    // Last, just before the script loads it: the environment's setup above can take minutes.
    let Some(kept) = &retry.kept else {
        bail!("this export was not checked against the training ledger; queue it again");
    };
    let trainer = job.request.recipe.family.trainer();
    let checkpoint = kept.verify(trainer, &dirs.work, s.cancel);
    check(s.cancel)?;
    args.push("--export-only".into());
    args.push(checkpoint?.into_os_string());
    let cmd = env::train_python_cmd(
        paths,
        job.platform,
        Stage::Export,
        &job.run_dir,
        EXPORT_ONLY_TIMEOUT,
        args,
    );
    let mut done: Option<TrainEvent> = None;
    let res = s.runner.run(
        &cmd,
        &mut |l| {
            log.line(l);
            match progress::parse_line(l) {
                Some(ev @ TrainEvent::Done { .. }) => done = Some(ev),
                Some(TrainEvent::Phase { detail, .. }) => report(TrainReport::Stage {
                    stage: TrainStage::Train,
                    percent: 50,
                    detail: &detail,
                }),
                Some(_) => {}
                None => report(TrainReport::Line(l)),
            }
        },
        s.cancel,
    );
    if let Err(e) = res {
        let _ = manager::remove_any(&dirs.staging);
        let e = explain_full_disk(e, models);
        return Err(env::explain_train_failure(
            e,
            paths,
            job.platform,
            "the export retry",
        ));
    }
    check(s.cancel)?;
    finish.run(
        &job.request.recipe,
        prepared,
        done,
        &dirs.staging,
        log,
        report,
        current,
    )
}

/// Stage 3: the pinned base weights, and the public subset when the request mixes it in, each
/// downloaded unless installed. Returns their folders (weights, public subset).
fn fetch_weights(
    s: &Seams<'_>,
    report: &mut dyn FnMut(TrainReport<'_>),
    current: &mut Option<TrainStage>,
) -> Result<(PathBuf, PathBuf)> {
    let job = s.job;
    let wdir = job.paths.weights_dir(s.base);
    let mut downloads: Vec<(&'static Resource, PathBuf)> = vec![(s.base, wdir.clone())];
    let public_dir = super::super::public_subset_dir(&job.root);
    if job.request.include_public {
        let Some(public) = catalog::lila_night() else {
            bail!(
                "the public night subset is not pinned in this build (its manifest lists no \
                 image); train without it"
            );
        };
        super::super::check_public_download(&job.root, job.request.allow_large)?;
        downloads.push((public, public_dir.clone()));
    }
    // Every report enters the stage: a failure while downloading is the weights stage's.
    let downloaded = pyenv::fetch_all(
        s.fetcher,
        &downloads,
        &mut |pct, detail| enter(current, report, TrainStage::Weights, pct, detail),
        s.cancel,
    )?;
    if !downloaded {
        enter(
            current,
            report,
            TrainStage::Weights,
            100,
            "already downloaded",
        );
    }
    Ok((wdir, public_dir))
}

/// Stage 4: the request's exports (and the public subset) read, planned, checked against the
/// disk and written into `<run>/data` ([`dataset::write_reusing`], linking from an identical
/// dataset of `job.reuse_from`). Returns the options it was assembled with and what was written.
fn assemble_dataset(
    s: &Seams<'_>,
    public_dir: &Path,
    log: &mut Log,
    report: &mut dyn FnMut(TrainReport<'_>),
    current: &mut Option<TrainStage>,
) -> Result<(dataset::Options, Prepared)> {
    let job = s.job;
    let recipe = &job.request.recipe;
    enter(
        current,
        report,
        TrainStage::Dataset,
        0,
        "reading the exports",
    );
    if job.request.datasets.is_empty() {
        bail!("no dataset: choose at least one review export folder");
    }
    let sources = read_sources(
        &job.request.datasets,
        job.request.include_public.then_some(public_dir),
    )?;
    let opts = dataset::Options {
        // Train / valid images at what the trainer reads of them at most; the held-out frames
        // stay full size.
        prepared_short_side: Some(recipe.prepared_short_side(
            recipe.multi_scale_on(job.accelerator.memory_mb(), job.accelerator.target()),
        )),
        ..request_options(&job.options, &job.request)
    };
    let plan = preflight::planned(&sources, &opts)?;
    preflight::check_plan(&plan, &sources, &opts)?;
    let data_dir = job.run_dir.join("data");
    manager::remove_any(&data_dir)?;
    preflight::check_disk(preflight::run_needs(
        &plan,
        &sources,
        recipe,
        &job.run_dir,
        job.install_dir(),
    )?)?;
    if let Some(w) = preflight::gpu_warning(recipe, &job.accelerator) {
        log.line(&format!("gpu: {w}"));
        tracing::warn!("training {}: {w}", job.name);
    }
    let (prepared, reused) =
        dataset::write_reusing(&sources, &plan, &opts, &data_dir, &job.reuse_from, s.cancel)
            .map_err(|e| explain_full_disk(e, &job.run_dir))?;
    if let Some(l) = reused.describe() {
        log.line(&format!("dataset: {l}"));
        report(TrainReport::Line(&l));
    }
    if let Some(short) = opts.prepared_short_side {
        log.line(&format!(
            "dataset: train / valid images with a short side over {short} px written at {short} \
             px (what the trainer reads at most); held-out frames full size"
        ));
    }
    for w in &prepared.warnings {
        log.line(&format!("dataset: {w}"));
    }
    if let Some(t) = dataset::valid_groups_text(&prepared.valid_groups) {
        log.line(&format!("dataset: {t}"));
    }
    if let Some(b) = &prepared.balance_summary {
        log.line(&format!("dataset: balanced: {b}"));
    }
    report(TrainReport::Prepared(&prepared));
    let detail = format!(
        "{} training, {} validation, {} held-out images; classes {}",
        prepared.train_images,
        prepared.valid_images,
        prepared.heldout_images,
        prepared.classes.join(", ")
    );
    enter(current, report, TrainStage::Dataset, 100, &detail);
    if recipe.family.service_family() == ModelFamilyKind::Detr && prepared.classes.len() == 91 {
        bail!("91 classes look like a COCO category-id head to the service; add or drop a class");
    }
    Ok((opts, prepared))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dirs() -> (Scripts, Dirs) {
        let p = |s: &str| PathBuf::from("r").join(s);
        (
            Scripts {
                train: p("train_model.py"),
                export: p("export_model.py"),
            },
            Dirs {
                data: p("data"),
                staging: p("staging"),
                work: p("work"),
            },
        )
    }

    fn text(args: &[OsString]) -> Vec<String> {
        args.iter()
            .map(|a| a.to_string_lossy().replace('\\', "/"))
            .collect()
    }

    #[test]
    fn both_commands_share_their_start_and_end() {
        let recipe = TrainRecipe::new(TrainFamily::Yolo26, "n").unwrap();
        let (scripts, dirs) = dirs();
        let export = common_args(&recipe, "m", &scripts, &dirs, None, Vec::new());
        assert_eq!(
            text(&export),
            [
                "r/train_model.py",
                "--trainer",
                "ultralytics",
                "--family",
                "yolo26",
                "--size",
                "n",
                "--name",
                "m",
                "--data",
                "r/data",
                "--imgsz",
                &recipe.imgsz.to_string(),
                "--out-dir",
                "r/staging",
                "--work",
                "r/work",
                "--export-script",
                "r/export_model.py",
            ]
        );
        let train = common_args(
            &recipe,
            "m",
            &scripts,
            &dirs,
            Some(Path::new("w.pt")),
            vec!["--epochs".into(), "9".into()],
        );
        let train = text(&train);
        // The weights after the name, the training's own settings after the input size.
        assert_eq!(train[9..11], ["--weights", "w.pt"]);
        assert_eq!(train[15..17], ["--epochs", "9"]);
        let mut without: Vec<String> = train.clone();
        without.drain(15..17);
        without.drain(9..11);
        assert_eq!(without, text(&export));
    }

    #[test]
    fn staging_is_reset_to_an_empty_folder() {
        let t = crate::test_dirs::TempDir::new("job-staging");
        let staging = staging_dir(&t, "night");
        assert_eq!(staging, t.join(".night.train-staging"));
        reset_staging(&staging).unwrap();
        assert!(staging.is_dir());
        std::fs::write(staging.join("left.onnx"), b"x").unwrap();
        reset_staging(&staging).unwrap();
        assert_eq!(std::fs::read_dir(&staging).unwrap().count(), 0);
        // The drive of the install folder went during the training: nothing is made in its place.
        let gone = t.join("drive");
        reset_staging(&staging_dir(&gone.join("models"), "night")).unwrap_err();
        assert!(!gone.exists());
    }
}
