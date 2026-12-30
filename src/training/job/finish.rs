//! The stages after the script exported a model, trained or from a checkpoint ([`Finish`]): its report
//! checked, then install, register and benchmark, with the default model measured on the same frames.

use super::*;

/// What a run does once the script exported a model, trained or from a checkpoint.
pub(super) struct Finish<'a> {
    pub(super) job: &'a TrainJob,
    pub(super) base: &'static Resource,
    pub(super) hooks: &'a dyn Hooks,
    pub(super) cancel: &'a AtomicBool,
}

impl Finish<'_> {
    /// The script's `done` report against the run: it must exist, name the family the recipe
    /// exports and carry the dataset's classes. Returns the service family and the export's
    /// device and seconds (from the retried run when the training ran earlier). A failure leaves
    /// the staging folder to the caller (`run` removes it; the job's guard is the backstop).
    fn validate(
        family: TrainFamily,
        classes_expected: &[String],
        done: Option<TrainEvent>,
        export_only: Option<&ExportRetry>,
    ) -> Result<(ModelFamilyKind, Option<String>, Option<f64>)> {
        let Some(TrainEvent::Done {
            family: fam,
            classes,
            device,
            seconds,
            ..
        }) = done
        else {
            bail!("the trainer finished without reporting its exported model");
        };
        let service_family: ModelFamilyKind = fam.parse()?;
        if service_family != family.service_family() {
            bail!(
                "the trainer exported a {service_family} model, expected {}",
                family.service_family()
            );
        }
        if classes != classes_expected {
            bail!("the trained model has classes {classes:?}, the dataset {classes_expected:?}");
        }
        // Trained earlier: the script reports the export's own device and seconds.
        Ok(match export_only {
            Some(r) => (service_family, Some(r.device.clone()), r.train_seconds),
            None => (service_family, device, seconds),
        })
    }

    /// Check the script's report, install (on the record at once), register (the checkpoints go
    /// then: nothing is left to redo) and benchmark.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &self,
        recipe: &TrainRecipe,
        prepared: Prepared,
        done: Option<TrainEvent>,
        staging: &Path,
        log: &mut Log,
        report: &mut dyn FnMut(TrainReport<'_>),
        current: &mut Option<TrainStage>,
    ) -> Result<RunOutcome> {
        let Self {
            job,
            base,
            hooks,
            cancel,
        } = *self;
        let family = recipe.family;
        let (service_family, device, seconds) =
            match Self::validate(family, &prepared.classes, done, job.export_only.as_ref()) {
                Ok(v) => v,
                Err(e) => {
                    let _ = manager::remove_any(staging);
                    return Err(e);
                }
            };

        // 6. Install.
        enter(
            current,
            report,
            TrainStage::Install,
            0,
            "checking the output",
        );
        let installed = install(
            job,
            recipe,
            staging,
            &prepared,
            base,
            service_family,
            device.as_deref(),
            seconds,
        );
        let _ = manager::remove_any(staging);
        let output = installed.map_err(|e| explain_full_disk(e, job.install_dir()))?;
        report(TrainReport::Installed(&output));
        enter(
            current,
            report,
            TrainStage::Install,
            100,
            &output.onnx.display().to_string(),
        );
        check(cancel)?;

        // 7. Register.
        enter(current, report, TrainStage::Register, 0, &output.name);
        let registered = hooks.register(&output)?;
        report(TrainReport::Registered(&registered));
        if !job.keep_work {
            let _ = manager::remove_any(&super::super::retry::work_dir(&job.run_dir));
        }
        enter(current, report, TrainStage::Register, 100, &registered);

        // 8. Benchmark (best effort).
        let (benchmark, benchmark_error) =
            if output.heldout.is_some() || !job.request.benchmark_sets.is_empty() {
                enter(
                    current,
                    report,
                    TrainStage::Benchmark,
                    0,
                    "waiting for the benchmark runner",
                );
                match hooks.benchmark(
                    &output,
                    &job.request.benchmark_sets,
                    &job.request.benchmark_devices,
                    cancel,
                ) {
                    Ok(b) => (b, None),
                    Err(e) if e.downcast_ref::<Cancelled>().is_some() => {
                        // Why its result is not saved, if so: the run itself only says cancelled.
                        log.line(&format!("benchmark ended: {e}"));
                        return Err(e);
                    }
                    Err(e) => {
                        let msg = format!("{e:#}");
                        log.line(&format!("benchmark failed: {msg}"));
                        (None, Some(msg))
                    }
                }
            } else {
                (None, None)
            };
        // 8b. The current default on the same frames (best effort too).
        let baseline = if benchmark.is_some() {
            enter(
                current,
                report,
                TrainStage::Benchmark,
                50,
                "comparing with the default model",
            );
            match hooks.baseline(
                &output,
                &job.request.benchmark_sets,
                &job.request.benchmark_devices,
                &job.run_dir,
                cancel,
            ) {
                // Its recall cells are read by nothing (the Review queue steers by the trained
                // model's): kept out of `runs.json`.
                Ok(b) => b.map(|mut b| {
                    if let Some(s) = b.summary.as_mut() {
                        s.recall_cells = RecallCells::default();
                    }
                    b
                }),
                Err(e) if e.downcast_ref::<Cancelled>().is_some() => {
                    log.line(&format!("comparison with the default model ended: {e}"));
                    return Err(e);
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    log.line(&format!("comparison with the default model failed: {msg}"));
                    Some(Baseline {
                        note: Some(msg),
                        ..Baseline::default()
                    })
                }
            }
        } else {
            None
        };
        if let Some(b) = &baseline
            && let Some(from) = &b.reused_from
        {
            let l = format!(
                "baseline reused from {from}: {} was measured there on the same held-out frames, \
                 model file, devices and benchmark settings",
                b.model
            );
            log.line(&format!("# {l}"));
            report(TrainReport::Line(&l));
        }
        enter(current, report, TrainStage::Benchmark, 100, "done");
        Ok(RunOutcome {
            output,
            prepared,
            registered,
            benchmark,
            benchmark_error,
            baseline,
        })
    }
}
