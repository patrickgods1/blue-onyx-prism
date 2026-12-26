//! One run of the service ([`run`]): its datasets and runtimes, pseudo ground truth, every model
//! over its devices with progress ([`ServiceRun`], [`OverallProgress`]), and the save of each model
//! as it finishes ([`Saver`]).

use super::download::download_datasets;
use super::{MAX_IMAGES_PER_RUN, ProgressView, RunHandle, RunRequest, breadcrumb, parse_devices};
use crate::backend::spec::Device;
use crate::backend::{CoreOptions, Runtimes};
use crate::benchmark::images::{self, ImageSet};
use crate::benchmark::report::{HardwareSummary, RuntimeVersions};
use crate::benchmark::{
    Bench, BenchmarkResults, ModelResult, Phase, Progress, SweepOptions, configured_device,
    find_model, is_cancelled, job_for_config, no_pseudo_gt_device, pick_reference,
    pseudo_ground_truth, pseudo_gt_device,
};
use crate::config::Config;
use crate::model::PostParams;
use crate::sync::LockExt;
use anyhow::{Result, bail};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

/// Everything a run needs from the server.
pub struct RunContext {
    /// The in-memory config (models, thresholds, cache dir, data root).
    pub config: Config,
    /// Where results are merged and saved (`results_path(config_path)`).
    pub results_path: PathBuf,
    /// The registry's runtimes; None = initialize dedicated ones.
    pub runtimes: Option<Arc<Mutex<Runtimes>>>,
    /// Normalized model name -> device spec the model is loaded on now.
    pub loaded: HashMap<String, String>,
    /// Download manager access (auto-download of built-in datasets).
    pub resources: Option<crate::resources::status::ResourcesCtx>,
    /// The serving registry's hardware profile: models compile with their worker's tuning
    /// (B4). None = this machine's profile under the config's `hardware_profile`.
    pub profile: Option<crate::profile::Profile>,
    /// The service's metrics: the live detection requests answered during each device's timed
    /// phase are recorded ([`super::super::RunResult::live_requests`]). None outside a server.
    pub metrics: Option<Arc<crate::metrics::Metrics>>,
}

impl std::fmt::Debug for RunContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunContext")
            .field("results_path", &self.results_path)
            .field("runtimes", &self.runtimes.is_some())
            .field("loaded", &self.loaded)
            .field("resources", &self.resources.is_some())
            .field("profile", &self.profile.is_some())
            .field("metrics", &self.metrics.is_some())
            .finish_non_exhaustive()
    }
}

/// Default models of a run: the enabled config models whose files are present.
pub fn default_models(config: &Config) -> Vec<String> {
    config
        .enabled_models()
        .filter(|m| config.data_path(&m.path).is_file())
        .map(|m| m.effective_name())
        .collect()
}

/// A request without devices: the one device `configured` names. Never every device of the
/// machine, which only an explicit list or `--all-devices` asks for; None only when the model has
/// no device at all, so the sweep has nothing runnable to touch and lists why.
fn own_device(configured: Option<&str>) -> Option<Vec<Device>> {
    parse_devices(&[configured?.to_string()]).ok().flatten()
}

/// Benchmark the requested models on the requested devices over the requested datasets,
/// publishing progress and partial results, then merge the finished models into the results
/// file (also when cancelled).
pub fn run(ctx: &RunContext, req: &RunRequest, h: &RunHandle) -> Result<String> {
    let devices = req.parsed_devices()?;
    let (mut sets, cameras) = resolve_sets(ctx, req, h)?;
    let runtimes = run_runtimes(ctx)?;
    let versions = RuntimeVersions::of(&runtimes.lock_recover());
    let run = ServiceRun {
        ctx,
        req,
        h,
        runtimes,
        devices,
        params: PostParams {
            confidence_threshold: ctx.config.confidence_threshold,
            nms_iou: ctx.config.nms_iou,
        },
        cache_dir: ctx.config.cache_dir_path(),
        run_id: super::super::history::new_run_id(),
        trail: h.trail(&ctx.config.data_root()),
        priority: crate::backend::priority::DevicePriority::new(req.low_priority),
        cameras,
    };
    let image_count: usize = sets.iter().map(|s| s.images.len()).sum();

    // Pseudo ground truth for datasets without ground truth.
    if sets.iter().any(|s| !s.annotated()) {
        run.pseudo_ground_truth(&mut sets)?;
    }

    let names: Vec<String> = if req.models.is_empty() {
        default_models(&ctx.config)
    } else {
        req.models.clone()
    };
    if names.is_empty() {
        bail!("no model to benchmark: enable a model whose file is present, or choose models");
    }
    let entries: Vec<(String, Option<crate::config::ModelConfig>)> = names
        .iter()
        .map(|n| (n.clone(), find_model(&ctx.config, n).cloned()))
        .collect();
    let overall = OverallProgress {
        runs_done: std::sync::atomic::AtomicUsize::new(0),
        runs_total: run.runs_total(&entries),
        model_count: entries.len(),
        started: Instant::now(),
        burst: req.burst.enabled,
    };
    // Summaries of the finished models (the full results are saved as each model finishes and
    // dropped: BM-11).
    let mut finished: Vec<ModelResult> = Vec::new();
    let mut outcome: Result<()> = Ok(());
    let mut saver = Saver {
        hardware: HardwareSummary::current(),
        versions,
        retain_sets: None,
        finalized: false,
        bookkeeping_ms: 0.0,
        snapshot_written: false,
        snapshot: None,
    };

    for (mi, (name, entry)) in entries.iter().enumerate() {
        if h.is_cancelled() {
            outcome = Err(super::super::Cancelled.into());
            break;
        }
        match run.bench_model(&sets, &overall, mi, name, entry.as_ref()) {
            Ok(r) => {
                let last = mi + 1 == entries.len();
                let mut r = r;
                finished.push(r.summary_in_place());
                run.save(&mut saver, &sets, r, last)?;
            }
            Err(e) => {
                outcome = Err(e);
                break;
            }
        }
    }

    if !finished.is_empty() && !saver.finalized {
        run.finalize(&saver)?;
    }
    if !finished.is_empty() {
        tracing::info!(
            "benchmark: results bookkeeping {:.0} ms in total for {} model(s)",
            saver.bookkeeping_ms,
            finished.len()
        );
    }
    outcome?;
    Ok(run_summary(
        &finished,
        image_count,
        &sets,
        &ctx.results_path,
    ))
}

/// The datasets of a run, downloading missing built-in sets first when the config allows it;
/// resolution problems become run warnings. "Your cameras" comes from the config's review folder
/// (what the run keeps of it for its snapshot beside).
fn resolve_sets(
    ctx: &RunContext,
    req: &RunRequest,
    h: &RunHandle,
) -> Result<(Vec<ImageSet>, Option<images::CamerasLoaded>)> {
    let root = ctx.config.data_root();
    let cameras = super::super::cameras::Source::of(&ctx.config);
    let resolve = || images::resolve_with(&req.datasets, &root, req.max_images, Some(&cameras));
    let mut resolved = resolve()?;
    if !resolved.not_downloaded.is_empty() && ctx.config.benchmark.auto_download_datasets {
        for w in download_datasets(ctx, &resolved.not_downloaded, h)? {
            h.warn(w);
        }
        resolved = resolve()?;
    }
    for w in &resolved.warnings {
        h.warn(w.clone());
    }
    let mut sets = resolved.sets;
    if let Some(w) = cap_images(&mut sets, MAX_IMAGES_PER_RUN) {
        h.warn(w);
    }
    Ok((sets, resolved.cameras))
}

/// Cut `sets` to about `cap` images in total (evenly spread within each set, each set keeping
/// a share proportional to its size and at least one image); the warning to show, or None when
/// they fit.
pub(crate) fn cap_images(sets: &mut [ImageSet], cap: usize) -> Option<String> {
    let total: usize = sets.iter().map(|s| s.images.len()).sum();
    if total <= cap || cap == 0 {
        return None;
    }
    for s in sets.iter_mut() {
        let len = s.images.len();
        // len * cap / total < len because cap < total; no overflow for realistic sizes.
        let quota = (len.saturating_mul(cap) / total).max(1);
        s.limit(quota);
    }
    let kept: usize = sets.iter().map(|s| s.images.len()).sum();
    Some(format!(
        "the datasets have {total} images; a run benchmarks at most {cap} \
         (max_images 0 = all, up to that cap): using {kept}, spread over {}",
        sets.iter()
            .map(|s| format!("{} ({})", s.id, s.images.len()))
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

/// The registry's shared runtimes, else dedicated ones from the config.
pub(crate) fn run_runtimes(ctx: &RunContext) -> Result<Arc<Mutex<Runtimes>>> {
    Ok(match &ctx.runtimes {
        Some(rt) => rt.clone(),
        None => {
            let c = &ctx.config;
            crate::backend::libs::prepare_environment(c.openvino_dir_effective().as_deref())
                .map_err(anyhow::Error::msg)?;
            let rt = Runtimes::new_with(
                &CoreOptions {
                    cache_dir: c.cache_dir_path(),
                    intra_threads: c.intra_threads,
                    openvino_dir: c.openvino_dir_effective(),
                },
                &c.ort_options(),
            );
            rt.require_any()?;
            Arc::new(Mutex::new(rt))
        }
    })
}

/// The completion message of a run.
fn run_summary(
    finished: &[ModelResult],
    image_count: usize,
    sets: &[ImageSet],
    results_path: &std::path::Path,
) -> String {
    let recs: Vec<String> = finished
        .iter()
        .map(|m| match &m.recommended {
            Some(d) => format!("{}: {d}", m.model),
            None => format!("{}: none", m.model),
        })
        .collect();
    format!(
        "Benchmarked {} model(s) on {image_count} image(s) from {}; recommended {}. Results saved \
         to {}.",
        finished.len(),
        sets.iter()
            .map(|s| s.id.as_str())
            .collect::<Vec<_>>()
            .join(", "),
        recs.join(", "),
        results_path.display()
    )
}

/// Overall progress of a run across its models and devices (percentage and ETA).
struct OverallProgress {
    /// Device runs finished.
    runs_done: std::sync::atomic::AtomicUsize,
    /// Total device runs, for the overall percentage.
    runs_total: usize,
    model_count: usize,
    started: Instant,
    /// The run has a burst test after each device's timed runs.
    burst: bool,
}

impl OverallProgress {
    /// The status view of `p`, the progress of model `mi` (0-based).
    fn view(&self, mi: usize, p: &Progress) -> ProgressView {
        let done = self.runs_done.load(Ordering::Relaxed);
        let frac = if p.total == 0 {
            0.0
        } else {
            p.done as f64 / p.total as f64
        };
        // Loading and warm-up count as the first 10% of a device run, timing as the rest; with
        // the burst test, timing to 70% and the burst the last 30%.
        let timing_share = if self.burst { 0.6 } else { 0.9 };
        let within = match p.phase {
            Phase::Loading => 0.0,
            Phase::Warmup => 0.1 * frac,
            Phase::Timing => 0.1 + timing_share * frac,
            Phase::Burst => 0.1 + timing_share + (0.9 - timing_share) * frac,
        };
        let percent = if self.runs_total == 0 {
            0.0
        } else {
            ((done as f64 + within) / self.runs_total as f64 * 100.0).min(100.0)
        };
        let elapsed = self.started.elapsed().as_secs_f64();
        let eta_secs = (percent > 1.0).then(|| elapsed * (100.0 - percent) / percent);
        ProgressView {
            stage: "benchmark".into(),
            model: p.model.to_string(),
            model_index: mi + 1,
            model_count: self.model_count,
            device: p.device.to_string(),
            phase: phase_name(p.phase),
            done: p.done,
            total: p.total,
            image: p.image.to_string(),
            runs_done: done,
            runs_total: self.runs_total,
            percent,
            eta_secs,
            text: String::new(),
            priority: priority_text(p),
        }
    }
}

/// The progress line's priority text of `p` (empty without one).
fn priority_text(p: &Progress) -> String {
    p.priority
        .map(|a| a.describe().to_string())
        .unwrap_or_default()
}

/// One benchmark run of the service once its datasets and runtimes are ready.
struct ServiceRun<'a> {
    ctx: &'a RunContext,
    req: &'a RunRequest,
    h: &'a RunHandle,
    runtimes: Arc<Mutex<Runtimes>>,
    /// The requested devices (None = each model on the device it runs on).
    devices: Option<Vec<Device>>,
    params: PostParams,
    cache_dir: Option<PathBuf>,
    /// The run's id (its start time), stamped on every model result.
    run_id: String,
    /// Goes with the run, on every way out: see [`breadcrumb`]. Shared only (weakly) with
    /// [`super::BenchmarkService::stop_for_exit`].
    trail: Arc<breadcrumb::Trail>,
    /// `benchmark.low_priority`: below normal while a CPU device runs, restored for the other
    /// devices and when the run ends (drop).
    priority: crate::backend::priority::DevicePriority,
    /// "Your cameras" as resolved, for the snapshot the first save writes.
    cameras: Option<images::CamerasLoaded>,
}

impl ServiceRun<'_> {
    fn lock(&self) -> MutexGuard<'_, Runtimes> {
        self.runtimes.lock_recover()
    }

    /// Fill the ground truth of the sets without it from the reference model. Only
    /// cancellation fails; any other problem is a warning (accuracy not scored on those sets).
    fn pseudo_ground_truth(&self, sets: &mut [ImageSet]) -> Result<()> {
        let (ctx, h, devices) = (self.ctx, self.h, self.devices.as_deref());
        // The guard of `lock()` is dropped before pseudo ground truth locks the runtimes again.
        let reference = pick_reference(&ctx.config, self.req.reference_model.as_deref())
            .and_then(|m| job_for_config(&ctx.config, m, None))
            .map(|job| {
                let sel = self.lock().selection(Some(&job.path));
                (pseudo_gt_device(&sel, devices), job)
            });
        match reference {
            Ok((Some(device), job)) => {
                let pseudo_images: usize = sets
                    .iter()
                    .filter(|s| !s.annotated())
                    .map(|s| s.images.len())
                    .sum();
                let progress = |p: &Progress| {
                    h.set_progress(ProgressView {
                        stage: "pseudo-gt".into(),
                        model: p.model.to_string(),
                        device: p.device.to_string(),
                        phase: phase_name(p.phase),
                        done: p.done,
                        total: p.total,
                        image: p.image.to_string(),
                        text: format!(
                            "pseudo ground truth: {} on {} ({}/{} images)",
                            p.model, p.device, p.done, pseudo_images
                        ),
                        priority: priority_text(p),
                        ..Default::default()
                    })
                };
                let mut pb = Bench::new(&[], 0, 1, self.params);
                pb.cache_dir = self.cache_dir.as_deref();
                pb.cancel = Some(h.cancel_flag());
                pb.progress = Some(&progress);
                pb.priority = Some(&self.priority);
                self.trail.note(&device.to_string(), &job.name);
                match pseudo_ground_truth(&pb, &self.runtimes, &job, device, sets) {
                    Ok(_) => {
                        if self.in_run(&job.name) {
                            h.warn(format!(
                                "{} is also the pseudo-ground-truth reference: it is not scored \
                                 on the datasets without ground truth (their labels are its own \
                                 detections)",
                                job.name
                            ));
                        }
                    }
                    Err(e) if is_cancelled(&e) => return Err(e),
                    Err(e) => h.warn(format!(
                        "pseudo ground truth failed, accuracy is not scored for the datasets \
                         without ground truth: {e:#}"
                    )),
                }
            }
            Ok((None, _)) => h.warn(format!(
                "{}; accuracy is not scored for the datasets without ground truth",
                no_pseudo_gt_device(devices)
            )),
            Err(e) => h.warn(format!(
                "{e:#}; accuracy is not scored for the datasets without ground truth"
            )),
        }
        Ok(())
    }

    /// Whether the model `name` is benchmarked by this run (a requested name that is `name`'s
    /// As served or variant result counts, the scoring's rule: B10, QA-027).
    fn in_run(&self, name: &str) -> bool {
        let owned = |m: &String| super::super::variant::owned_by(m, name);
        self.req.models.is_empty() && default_models(&self.ctx.config).iter().any(owned)
            || self.req.models.iter().any(owned)
    }

    /// Total device runs of `entries` (unknown models count none).
    fn runs_total(&self, entries: &[(String, Option<crate::config::ModelConfig>)]) -> usize {
        let per_model = self.devices.as_ref().map_or(1, Vec::len);
        entries
            .iter()
            .filter(|(_, m)| m.is_some())
            .map(|_| per_model)
            .sum()
    }

    /// Sweep model `mi` (`name`, its config `entry`) over the devices, publishing progress and
    /// the result. A model that is not configured or cannot be loaded is a failed result; an
    /// error (cancellation, a failed sweep) ends the run.
    fn bench_model(
        &self,
        sets: &[ImageSet],
        overall: &OverallProgress,
        mi: usize,
        name: &str,
        entry: Option<&crate::config::ModelConfig>,
    ) -> Result<ModelResult> {
        let (ctx, req, h) = (self.ctx, self.req, self.h);
        let Some(m) = entry else {
            let mut r =
                ModelResult::failed(name, "", format!("'{name}' is not a configured model"));
            r.run_id = Some(self.run_id.clone());
            h.push_done(r.clone());
            return Ok(r);
        };
        // Compiled with its worker's tuning and thresholded per device as it serves (B4, B5).
        let mut job = match super::super::job_as_served(&ctx.config, m, None, ctx.profile.clone()) {
            Ok(j) => j,
            Err(e) => {
                let path = ctx.config.data_path(&m.path).display().to_string();
                let mut r = ModelResult::failed(&m.effective_name(), &path, format!("{e:#}"));
                r.run_id = Some(self.run_id.clone());
                h.push_done(r.clone());
                return Ok(r);
            }
        };
        let configured = ctx
            .loaded
            .get(&crate::registry::normalize_name(&job.name))
            .cloned()
            .or_else(|| configured_device(&ctx.config, m, &self.lock().selection(Some(&job.path))));
        // As served: the model's serving settings on top, a result of its own.
        if req.served {
            let v = super::super::PipelineVariant::served(&ctx.config, m, ctx.profile.clone());
            job.name = super::super::variant::served_name(&job.name);
            tracing::info!(model = %job.name, "benchmark as served: {}", v.describe());
            job.variant = Some(v);
        }
        let progress = |p: &Progress| h.set_progress(overall.view(mi, p));
        // "Your cameras" without the frames the model trained or validated on.
        let (own_sets, left_out) = super::super::cameras::sets_for_model(&ctx.config, m, sets);
        if let Some(w) = left_out.as_ref().and_then(|l| l.unknown.clone()) {
            h.warn(format!(
                "{w}; it is scored on every frame of {}",
                super::super::cameras::TITLE
            ));
        }
        let sets = own_sets.as_deref().unwrap_or(sets);
        if sets.is_empty() {
            let path = ctx.config.data_path(&m.path).display().to_string();
            let mut r = ModelResult::failed(
                &job.name,
                &path,
                super::super::cameras::nothing_left(left_out.as_ref()),
            );
            r.run_id = Some(self.run_id.clone());
            r.left_out = left_out;
            h.push_done(r.clone());
            return Ok(r);
        }
        let mut bench = Bench::new(sets, req.warmup, req.repeat, self.params);
        bench.object_filter = &ctx.config.object_filter;
        bench.cache_dir = self.cache_dir.as_deref();
        bench.cancel = Some(h.cancel_flag());
        bench.progress = Some(&progress);
        bench.weights = req.weights;
        bench.threshold_objective = req.threshold_objective;
        bench.accuracy_metric = req.accuracy_metric;
        bench.priority = Some(&self.priority);
        let live = ctx.metrics.clone().map(|m| move || m.detection_requests());
        let live_ref = live.as_ref().map(|f| f as &(dyn Fn() -> u64 + Sync));
        bench.live_requests = live_ref;
        bench.video_decode = true;
        // The burst test on the registry's runtimes, with the run's config (never registered:
        // the serving workers keep answering Blue Iris beside it).
        let burst = req
            .burst
            .enabled
            .then(|| super::super::burst::Burst::new(req.burst, &self.runtimes, &ctx.config));
        bench.burst = burst.as_ref();
        let devices = self
            .devices
            .clone()
            .or_else(|| own_device(configured.as_deref()));
        let opts = SweepOptions {
            devices,
            configured,
            threshold_objective: req.threshold_objective,
        };
        let run_id = self.run_id.clone();
        let mut r = super::super::sweep::sweep_with(
            &bench,
            &self.runtimes,
            &job,
            &opts,
            &mut |device| self.trail.note(&device.to_string(), &job.name),
            &mut |partial| {
                overall.runs_done.fetch_add(1, Ordering::Relaxed);
                let mut p = partial.summary();
                p.run_id = Some(run_id.clone());
                h.set_current(p);
            },
        )?;
        r.run_id = Some(self.run_id.clone());
        r.left_out = left_out;
        for w in r.shared_load_warnings() {
            h.warn(w);
        }
        let files = sets
            .iter()
            .flat_map(|s| s.images.iter())
            .map(|i| i.file.as_str());
        let (share, warning) = super::super::trained_on::of_model(&ctx.config, m, files);
        r.trained_on_share = share;
        if let Some(w) = warning {
            h.warn(w);
        }
        h.push_done(r.summary_in_place());
        Ok(r)
    }

    /// Merge one finished model into the results file (and the stored predictions) as soon as
    /// it finishes, so a run holds one model's full results at a time (BM-11), and record it in
    /// the run history (a failed model is not recorded; a history problem is only a warning).
    /// `last`: the run's last model, whose save also drops the image sets no model refers to
    /// any more.
    fn save(
        &self,
        saver: &mut Saver,
        sets: &[ImageSet],
        model: ModelResult,
        last: bool,
    ) -> Result<()> {
        let (ctx, req) = (self.ctx, self.req);
        let key = crate::registry::normalize_name(&model.model);
        let t = Instant::now();
        // One load-modify-save of the results and the files saved with them at a time, in this
        // process and against a `benchmark` command.
        let _held = super::super::results_io::lock(
            &ctx.results_path,
            super::super::results_io::Holder::Writer,
        )?;
        let results =
            BenchmarkResults::new(saver.hardware.clone(), saver.versions.clone(), vec![model])
                .with_sets(sets);
        let (prev, warnings) = BenchmarkResults::load_for_merge(&ctx.results_path)?;
        if !saver.snapshot_written {
            // The labels Your cameras is scored against, before the results that leave them out;
            // with the frames the kept runs of `prev` still score.
            saver.snapshot = super::super::cameras::write_snapshot(
                &ctx.results_path,
                sets,
                self.cameras.as_ref(),
                prev.as_ref(),
            )?;
            saver.snapshot_written = true;
        }
        let load_ms = super::super::run::ms(t.elapsed());
        for w in warnings {
            self.h.warn(w);
        }
        let name = results.models.first().map(|m| m.model.clone());
        let snapshot = saver.snapshot.clone();
        let super::super::save::Committed {
            merged,
            seeds,
            merge_warning,
            write,
        } = super::super::save::commit(
            &ctx.results_path,
            prev,
            results,
            |prev, new| saver.merge(prev, new, last),
            snapshot.as_ref(),
            (req.accuracy_metric, req.weights),
        )?;
        if let Some(w) = merge_warning {
            self.h.warn(w);
        }
        let save_ms = super::super::run::ms(write);
        let merge_ms = super::super::run::ms(t.elapsed()) - load_ms - save_ms;
        // The goal in force, with what this run's form chose.
        let mut bench_cfg = ctx.config.benchmark.clone();
        bench_cfg.set_legacy(req.threshold_objective, req.accuracy_metric);
        for w in super::super::history::record(
            &ctx.results_path,
            &seeds,
            &merged,
            name.as_slice(),
            Some((&bench_cfg.goal, req.weights)),
        ) {
            self.h.warn(w);
        }
        let history_ms = super::super::run::ms(t.elapsed()) - load_ms - merge_ms - save_ms;
        // The model's entry in `merged` still has its evaluation predictions (not serialized).
        let new = merged
            .models
            .iter()
            .find(|m| crate::registry::normalize_name(&m.model) == key);
        for w in super::super::search::save_beside(
            &ctx.results_path,
            &merged,
            new.map_or(&[][..], std::slice::from_ref),
        ) {
            self.h.with(|g| g.warnings.push(w));
        }
        let total_ms = super::super::run::ms(t.elapsed());
        let preds_ms = total_ms - load_ms - merge_ms - save_ms - history_ms;
        saver.bookkeeping_ms += total_ms;
        tracing::info!(
            "benchmark {}: results bookkeeping {total_ms:.0} ms (read {load_ms:.0}, merge and \
             regrade {merge_ms:.0}, write benchmark.json {save_ms:.0}, history {history_ms:.0}, \
             predictions {preds_ms:.0})",
            name.as_deref().unwrap_or("?")
        );
        saver.finalized = last;
        Ok(())
    }

    /// After a run that stopped before its last model: drop the image sets no model refers
    /// to, like the last model's save would have.
    fn finalize(&self, saver: &Saver) -> Result<()> {
        if saver.retain_sets != Some(true) {
            return Ok(());
        }
        let path = &self.ctx.results_path;
        let _held = super::super::results_io::lock(path, super::super::results_io::Holder::Writer)?;
        let Some(mut r) = BenchmarkResults::load(path)? else {
            return Ok(());
        };
        let before = r.image_sets.len();
        r.retain_referenced_sets();
        if r.image_sets.len() != before {
            r.save(path)?;
        }
        Ok(())
    }
}

/// How a run merges its models into the results file one at a time (BM-11) so that the final
/// file is the one a single merge of all its models would give ([`BenchmarkResults::merge`]):
/// the image sets no model refers to are dropped only at the end, and only when the file the
/// run started from was comparable (same hardware and runtimes), as the single merge does.
struct Saver {
    /// Taken once per run: a model merged with other hardware facts would drop the run's
    /// earlier models as not comparable.
    hardware: HardwareSummary,
    versions: RuntimeVersions,
    /// Whether the file the run started from existed and was comparable; None before the
    /// first save.
    retain_sets: Option<bool>,
    /// The last save dropped the unreferenced image sets (nothing left to do at the end).
    finalized: bool,
    /// Wall time of every [`ServiceRun::save`] so far (reading and rewriting benchmark.json, the
    /// history and benchmark-preds.json), logged at the end of the run.
    bookkeeping_ms: f64,
    /// The run's "Your cameras" snapshot is written (before its first save).
    snapshot_written: bool,
    /// Its identity, recorded in every save of the run ([`super::super::cameras::snapshot::stamp`]).
    snapshot: Option<super::super::cameras::snapshot::SnapshotId>,
}

impl Saver {
    fn merge(
        &mut self,
        prev: Option<BenchmarkResults>,
        new: BenchmarkResults,
        last: bool,
    ) -> BenchmarkResults {
        let comparable = prev
            .as_ref()
            .is_some_and(|p| p.incomparable(&new).is_none());
        let retain = *self.retain_sets.get_or_insert(comparable);
        // The unreferenced sets are kept until the end.
        let mut merged = BenchmarkResults::merge_keep_sets(prev, new);
        if last && retain {
            merged.retain_referenced_sets();
        }
        merged
    }
}

fn phase_name(p: Phase) -> String {
    serde_json::to_value(p)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests;
