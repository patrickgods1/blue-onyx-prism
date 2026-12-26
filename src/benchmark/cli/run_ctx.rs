//! The steps of a run once its runtimes are open ([`RunCtx`]): the pseudo ground truth, every job, and
//! after a sweep the ranking, saving the results and what the options ask of them ([`super::apply`]).

use super::apply::{Done, Found, asked, earlier_preds};
use super::plan::{OwnSets, Planned};
use super::print::{
    ModelReport, Report, model_report, print_all_devices, print_compare, print_frame_roc,
    print_model, print_ranking, print_thresholds,
};
use super::search::threshold_search;
use super::{BenchArgs, compare_view};
use crate::backend::{Runtimes, spec};
use crate::benchmark::export::saves::Kept;
use crate::benchmark::grade::AccuracyMetric;
use crate::benchmark::images::{self, ImageSet};
use crate::benchmark::report::{HardwareSummary, RuntimeVersions};
use crate::benchmark::save::{self, Save, SaveState};
use crate::benchmark::search::StoredPreds;
use crate::benchmark::service::breadcrumb::Trail;
use crate::benchmark::threshold::Objective;
use crate::benchmark::{
    Bench, BenchmarkResults, Job, ModelResult, SweepOptions, configured_device, job_for_config,
    no_pseudo_gt_device, pick_reference, pseudo_ground_truth, pseudo_gt_device, results_path,
};
use crate::config::{Config, ModelConfig};
use crate::sync::LockExt;
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

/// What the steps of [`super::run`] share once the runtimes are open.
pub(super) struct RunCtx<'a> {
    pub(super) args: &'a BenchArgs,
    pub(super) config: &'a Config,
    pub(super) config_path: &'a Path,
    pub(super) runtimes: &'a Mutex<Runtimes>,
    /// `benchmark.devices` of the config (None = every runnable option).
    pub(super) sweep_devices: &'a Option<Vec<spec::Device>>,
    pub(super) objective: Objective,
    pub(super) metric: AccuracyMetric,
    /// The goal of this run (the config's, with the flags).
    pub(super) goal: &'a crate::benchmark::eval::Goal,
    pub(super) weights: crate::benchmark::grade::Weights,
    /// Names of the variant jobs (`<model>+<variant>`): never applied to the config.
    pub(super) variant_names: &'a std::collections::HashSet<String>,
    /// The run's breadcrumb (see [`crate::benchmark::service::breadcrumb`]): noted before each
    /// device of a sweep and the pseudo-ground-truth reference starts, so a run killed there is
    /// reported like the service's.
    pub(super) trail: &'a Trail,
}

impl RunCtx<'_> {
    /// The device selection for the model at `path`.
    fn selection(&self, path: &Path) -> crate::backend::Selection {
        self.runtimes.lock_recover().selection(Some(path))
    }

    /// Fill the ground truth of the sets without it from the reference model; a failure only
    /// warns (accuracy is then not scored on those sets).
    pub(super) fn pseudo_ground_truth(
        &self,
        pb: &Bench,
        jobs: &[Planned],
        sets: &mut [ImageSet],
        report: &mut Report,
    ) {
        let (args, config) = (self.args, self.config);
        let reference = pick_reference(
            config,
            args.reference_model
                .as_deref()
                .or(config.benchmark.reference_model.as_deref()),
        )
        .and_then(|m| job_for_config(config, m, None));
        let outcome = reference.and_then(|job| {
            let sel = self.selection(&job.path);
            let allowed = self.sweep_devices.as_deref();
            let device =
                pseudo_gt_device(&sel, allowed).with_context(|| no_pseudo_gt_device(allowed))?;
            if !args.json {
                eprintln!("pseudo ground truth: {} on {device} ...", job.name);
            }
            // Its As served / variant jobs too, by the scoring's own rule (B10, QA-027).
            if jobs
                .iter()
                .any(|p| crate::benchmark::variant::owned_by(&p.job.name, &job.name))
            {
                report.warn(
                    args.json,
                    format!(
                        "{} is also the pseudo-ground-truth reference: it is not scored on the \
                         datasets without ground truth (their labels are its own detections)",
                        job.name
                    ),
                );
            }
            self.trail.note(&device.to_string(), &job.name);
            pseudo_ground_truth(pb, self.runtimes, &job, device, sets)
        });
        if let Err(e) = outcome {
            report.warn(
                args.json,
                format!("accuracy is not scored for datasets without ground truth: {e:#}"),
            );
        }
    }

    /// Run every job: a device sweep each with `all_devices` (returned), else one run on its
    /// device (printed and recorded in `report`).
    pub(super) fn run_jobs<'b>(
        &self,
        bench: &mut Bench<'b>,
        jobs: &[Planned],
        (sets, own_sets): (&'b [ImageSet], &'b [OwnSets]),
        all_devices: bool,
        report: &mut Report,
    ) -> Result<Vec<ModelResult>> {
        let mut swept: Vec<ModelResult> = Vec::new();
        for (k, Planned { job, entry }) in jobs.iter().enumerate() {
            if bench.cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
                break;
            }
            let (own, left_out) = own_sets
                .get(k)
                .map_or((None, None), |(s, l)| (s.as_deref(), l.clone()));
            bench.sets = own.unwrap_or(sets);
            if bench.sets.is_empty() {
                report.error(
                    self.args.json,
                    format!(
                        "{}: {}",
                        job.name,
                        crate::benchmark::cameras::nothing_left(left_out.as_ref())
                    ),
                );
                continue;
            }
            if let Some(w) = left_out.as_ref().and_then(|l| l.unknown.as_deref()) {
                report.warn(
                    self.args.json,
                    format!(
                        "{w}; it is scored on every frame of {}",
                        crate::benchmark::cameras::TITLE
                    ),
                );
            }
            if all_devices {
                let mut result = match self.sweep_job(bench, job, entry.as_ref(), report) {
                    Ok(r) => r,
                    // Ctrl-C: the models finished so far are the run's.
                    Err(e) if crate::benchmark::is_cancelled(&e) => break,
                    Err(e) => return Err(e),
                };
                if let Some(l) = left_out.as_ref().filter(|_| !self.args.json) {
                    println!(
                        "  {}: {} ({} of the set's frames run)",
                        crate::benchmark::cameras::TITLE,
                        l.why(),
                        bench
                            .sets
                            .iter()
                            .find(|s| s.id == crate::benchmark::cameras::ID)
                            .map_or(0, |s| s.images.len())
                    );
                }
                result.left_out = left_out;
                swept.push(result);
                continue;
            }
            if let Some(model_report) = self.run_job(bench, job, report) {
                if !self.args.json {
                    print_model(&model_report);
                }
                report.models.push(model_report);
            }
        }
        Ok(swept)
    }

    /// `--all-devices` for one job: sweep its devices, print and record the model report.
    fn sweep_job(
        &self,
        bench: &Bench,
        job: &Job,
        entry: Option<&ModelConfig>,
        report: &mut Report,
    ) -> Result<ModelResult> {
        let configured = entry.and_then(|m| {
            let sel = self.selection(&job.path);
            configured_device(self.config, m, &sel)
        });
        let opts = SweepOptions {
            devices: self.sweep_devices.clone(),
            configured,
            threshold_objective: self.objective,
        };
        let mut result = crate::benchmark::sweep::sweep_with(
            bench,
            self.runtimes,
            job,
            &opts,
            &mut |device| self.trail.note(&device.to_string(), &job.name),
            &mut |_| {},
        )?;
        if let Some(m) = entry {
            let files = bench
                .sets
                .iter()
                .flat_map(|s| s.images.iter())
                .map(|i| i.file.as_str());
            let (share, warning) = crate::benchmark::trained_on::of_model(self.config, m, files);
            result.trained_on_share = share;
            if let Some(w) = warning {
                tracing::warn!("{w}");
            }
        }
        match model_report(&result) {
            Ok(m) => {
                if !self.args.json {
                    print_all_devices(&result, &m);
                }
                report.models.push(m);
            }
            Err(e) => report.error(self.args.json, format!("{}: {e:#}", job.name)),
        }
        Ok(result)
    }

    /// One job on its device (and on CPU with `--compare-cpu`); None (error recorded) when it
    /// failed.
    fn run_job(&self, bench: &Bench, job: &Job, report: &mut Report) -> Option<ModelReport> {
        let primary = match bench.run(self.runtimes, job, &job.device) {
            Ok(r) => r,
            Err(e) if crate::benchmark::is_cancelled(&e) => return None,
            Err(e) => {
                report.error(self.args.json, format!("{}: {e:#}", job.name));
                return None;
            }
        };
        let mut model_report = ModelReport {
            primary,
            cpu: None,
            comparison: None,
            note: None,
            all_devices: Vec::new(),
            skipped_devices: Vec::new(),
            recommended: None,
            recommendation: None,
            reference: None,
            threshold: None,
        };
        if self.args.compare_cpu {
            if model_report.primary.device == "CPU" {
                model_report.note =
                    Some("--compare-cpu skipped: the model already runs on CPU".into());
            } else {
                match bench.run(self.runtimes, job, "CPU") {
                    Ok(cpu) => {
                        // QA-049: both runs at one threshold, paired by image name, like the
                        // sweep's agreement (saved device profiles are no disagreement).
                        let c = crate::benchmark::report::paired_comparison(
                            &model_report.primary,
                            &cpu,
                        )
                        .map(|(c, _, _)| c)
                        .unwrap_or_default();
                        model_report.comparison = Some(c);
                        model_report.cpu = Some(cpu);
                    }
                    Err(e) => report.error(self.args.json, format!("{} on CPU: {e:#}", job.name)),
                }
            }
        }
        Some(model_report)
    }

    /// After an `--all-devices` sweep: rank, print the summaries, save the results, compare, then what
    /// `--apply`, `--apply-threshold`, `--report` and `--threshold-search` ask. The devices are measured by
    /// now, so nothing here ends the run: what fails goes into the errors of `report`.
    pub(super) fn finish_sweep(
        &self,
        sets: &[ImageSet],
        cameras: Option<&images::CamerasLoaded>,
        versions: RuntimeVersions,
        swept: &[ModelResult],
        report: &mut Report,
    ) {
        let args = self.args;
        let results = BenchmarkResults::new(HardwareSummary::current(), versions, swept.to_vec())
            .with_sets(sets);
        report.ranking = results.ranking();
        if !args.json && report.ranking.len() > 1 {
            print_ranking(swept, &report.ranking);
        }
        if !args.json {
            print_thresholds(swept, self.objective);
            print_frame_roc(swept);
        }
        let (merged, kept) = match self.save_results(results, sets, cameras, report) {
            Ok(saved) => saved,
            Err(e) => return report.error(false, not_saved(args, &e)),
        };
        let (earlier, unread) = match earlier_preds(self.config_path, args.no_save) {
            Ok(p) => (p, None),
            Err(e) => (None, Some(format!("{e:#}"))),
        };
        if let Some(why) = &unread {
            report.warn(
                args.json,
                format!(
                    "the stored predictions could not be read, so the models of earlier runs have \
                     no figures in the comparison and the report: {why}"
                ),
            );
        }
        let preds = StoredPreds::merge(earlier, &merged, swept);
        let device = |config: &Config, m: &ModelConfig| {
            let sel = self.selection(&config.data_path(&m.path));
            configured_device(config, m, &sel)
        };
        let now = crate::benchmark::current::from_config(
            self.config,
            &|m| device(self.config, m),
            &|_| None,
        );
        let view = compare_view(self.config, &merged, &preds, &now, self.goal, self.weights);
        if !args.json {
            print_compare(&view);
        }
        report.compare = Some(view);
        // Variants are measurements only: the config gets the plain pipeline's picks.
        let plain = swept
            .iter()
            .filter(|m| !self.variant_names.contains(&m.model));
        let found = Found {
            args,
            config: self.config,
            config_path: self.config_path,
            results: &merged,
            preds: &preds,
            plain: asked(args, plain),
            goal: self.goal,
            weights: self.weights,
            device: &device,
            elsewhere: None,
            unread,
            kept,
            fresh: true,
        };
        follow_up(&found, report);
    }

    /// Merge `results` into `benchmark.json` (and the stored predictions) beside the config
    /// and record the models in the run history unless `--no-save`; returns what was saved
    /// (`results` itself with `--no-save`), and whether a later save has it.
    pub(super) fn save_results(
        &self,
        results: BenchmarkResults,
        sets: &[ImageSet],
        cameras: Option<&images::CamerasLoaded>,
        report: &mut Report,
    ) -> Result<(BenchmarkResults, Kept)> {
        if self.args.no_save {
            return Ok((results, Kept::NotSaved));
        }
        let path = results_path(self.config_path);
        let saved = save::save(
            Save {
                path: &path,
                results,
                sets,
                cameras,
                goal: self.goal,
                metric: self.metric,
                weights: self.weights,
                // After a Ctrl-C the finished models are still saved; a second one quits.
                cancelled: None,
            },
            &mut SaveState::default(),
            BenchmarkResults::merge,
        )?;
        for w in saved.merge_warning.into_iter().chain(saved.warnings) {
            report.warn(self.args.json, w);
        }
        if !self.args.json {
            println!("\nresults saved to {}", path.display());
        }
        report.results_file = Some(path.display().to_string());
        let kept = if saved.preds_saved {
            Kept::Stored
        } else {
            Kept::PredictionsNotSaved
        };
        Ok((saved.merged, kept))
    }
}

/// Do what the options ask of the results of a run, and put what came of it into `report`.
fn follow_up(found: &Found<'_>, report: &mut Report) {
    let Done {
        applied,
        applied_thresholds,
        suggested,
        warnings,
        errors,
    } = found.apply_and_report();
    report.applied = applied;
    report.applied_thresholds = applied_thresholds;
    report.suggested = suggested;
    report.warnings.extend(warnings);
    report.errors.extend(errors);
    if !found.args.apply_threshold && !found.args.json {
        found.show_saves();
    }
    if found.args.threshold_search {
        match threshold_search(found.args, found.config, found.results, found.preds) {
            Ok(search) => report.search = Some(search),
            Err(e) => report.error(false, format!("--threshold-search: {e:#}")),
        }
    }
}

/// The error of a run whose results could not be saved, with the options that were then left out.
fn not_saved(args: &BenchArgs, e: &anyhow::Error) -> String {
    let left: Vec<&str> = [
        ("--apply", args.apply),
        ("--apply-threshold", args.apply_threshold),
        ("--report", args.report.is_some()),
        ("--threshold-search", args.threshold_search),
    ]
    .iter()
    .filter_map(|&(flag, given)| given.then_some(flag))
    .collect();
    let left = if left.is_empty() {
        String::new()
    } else {
        format!("; not done for that reason: {}", left.join(", "))
    };
    format!("the results could not be saved: {e:#}{left}")
}

#[cfg(test)]
mod tests;
