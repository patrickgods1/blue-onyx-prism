//! Planning a training run: its dataset options ([`options_for`]) with the camera days held out for good
//! ([`frozen_heldout`]), the days any run saw or may see ([`seen_days`]), the preview of its plan
//! ([`preview_plan`], [`preview_parts`]), what it still has to download ([`tools_needs`]), the checks
//! before it queues ([`check_jobs`]) and the job itself ([`plan_job`]). Writes nothing.

use super::capability::Capability;
use super::job::{TrainJob, TrainRequest};
use super::recipe::TrainRecipe;
use super::{
    capability, check_public_download, commit, dataset, folder_problem, job, preflight,
    public_subset_dir, public_subset_installed, recipe, service, task, training_dir,
};
use crate::config::Config;
use crate::resources::catalog::Platform;
use crate::resources::export::ENV_MARKER;
use crate::resources::export::train::TrainPaths;
use crate::storage::busy;
use anyhow::{Context, Result, bail};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The dataset options of `request` on `config`: the `training` section's assembly defaults
/// (shares, oversampling, static cap, ignore mode), `collect.size_floor` (the exports' floors are
/// compared with it), the camera days held out for good ([`frozen_heldout`]) and the request's
/// scene, classes, renames, excluded mode, balance and input size. The job ([`plan_job`]) and
/// [`preview_plan`] both build them here, so a preview is the run's plan. Fails when the list of
/// days held out for good does not read: a run could then train on one of them.
pub fn options_for(config: &Config, request: &TrainRequest) -> Result<dataset::Options> {
    Ok(options_with(config, request, frozen_heldout(config)?))
}

/// [`options_for`] with the camera days held out for good given.
pub(crate) fn options_with(
    config: &Config,
    request: &TrainRequest,
    frozen_heldout: std::collections::BTreeSet<String>,
) -> dataset::Options {
    let t = &config.training;
    let base = dataset::Options {
        negative_share: t.negative_share,
        heldout_share: t.heldout_share,
        oversample: t.oversample,
        static_cap: t.static_cap_option(),
        ignore: t.ignore,
        size_floor: config.collect.size_floor,
        frozen_heldout,
        ..dataset::Options::default()
    };
    job::request_options(&base, request)
}

/// The `camera/day` keys of the folder under review's camera days held out for good
/// (`collect.review_dir`, else the dataset folder;
/// [`crate::collect::labels::heldout`]): [`dataset::Options::frozen_heldout`]. Empty without the
/// file; an error when it is newer, damaged or does not read, and when the folder is not there, which
/// is not an empty list. Only the default folder may be missing (nothing was collected yet). A chosen
/// one may be on a drive this process never saw, whatever is in the drive's place, so it is refused
/// also where the collector may still make it; then the advice names that, and never otherwise.
pub fn frozen_heldout(config: &Config) -> Result<std::collections::BTreeSet<String>> {
    use crate::collect::{config::Absent, labels::heldout};
    let c = &config.collect;
    let dir = c.resolved_review_dir(&config.data_root());
    let file = heldout::load(&dir).and_then(|file| {
        // Asked after the read, so that a drive that goes in between is seen.
        let new = match (c.review_folder_problem(&dir), c.review_absent()) {
            (None, absent) if absent == Absent::Make || dir.is_dir() => return Ok(file),
            (None, _) => ", or create the folder if nothing was ever collected there",
            (Some(_), _) => "",
        };
        bail!(
            "The list of camera days held out for good ({}) cannot be read: the folder under review \
             is not there: {}. Connect its drive{new}",
            heldout::FILE,
            dir.display()
        )
    });
    let file = file.map_err(|e| {
        anyhow::anyhow!(
            "{e:#}. A training run reads it to keep those camera days out of training, so none \
             starts until it reads"
        )
    })?;
    Ok(file.keys())
}

/// The camera days (`camera`, `date`) any training run trained or validated on: the frames of
/// every `<training dir>/<run>/data/train.txt` and `valid.txt`, each image as the frame it was made
/// from ([`dataset::seen_sources`]; public images name no day). A run folder without `train.txt`
/// (a run that never wrote its dataset) adds nothing. With them the days a queued run may train on
/// ([`coming_days`]). None when the training folder is not available ([`folder_problem`]) or it, a
/// list, the run records or the export of a queued run does not read: a day may then have been trained
/// on unseen ([`crate::collect::labels::heldout::HeldoutPolicy::seen`]).
pub fn seen_days(config: &Config) -> Option<BTreeSet<(String, String)>> {
    if let Some(why) = folder_problem(config) {
        tracing::warn!("which days were trained on is not known: {why}");
        return None;
    }
    seen_days_in(&training_dir(config))
}

fn seen_days_in(dir: &Path) -> Option<BTreeSet<(String, String)>> {
    // Nothing was ever trained. From here on a folder that is not found went away.
    if crate::collect::config::nothing_at(dir) {
        return Some(BTreeSet::new());
    }
    // Before the run folders: a run that writes its lists meanwhile is then in one of the two.
    let mut days = match coming_days(dir) {
        Ok(d) => d,
        Err(e) => {
            tracing::warn!("which days a queued run may train on is not known: {e:#}");
            return None;
        }
    };
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => {
            tracing::warn!("{}: {e}", dir.display());
            return None;
        }
    };
    for entry in rd {
        let data = match entry {
            Ok(e) => e.path().join("data"),
            Err(e) => {
                tracing::warn!("{}: {e}", dir.display());
                return None;
            }
        };
        if !data.is_dir() {
            continue;
        }
        // A prepared dataset writes both lists, `train.txt` first; a folder without it trained on
        // nothing.
        match data.join("train.txt").try_exists() {
            Ok(true) => {}
            Ok(false) => continue,
            Err(e) => {
                tracing::warn!("{}: {e}", data.display());
                return None;
            }
        }
        // QA-104: each image as the frame it was made from (`image_sources.json`).
        let seen = match dataset::seen_sources(&data) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("{e:#}");
                return None;
            }
        };
        for f in seen.train.iter().chain(&seen.valid) {
            if let Some(r) = crate::collect::labels::export::parse_flat_name(f) {
                days.insert((r.camera, r.date));
            }
        }
    }
    Some(days)
}

/// The camera days the queued and running runs of the training folder `dir` may train or validate on:
/// those of their exports ([`export_days`]), as long as a run's dataset is not finished
/// (`dataset.json`, written last); then its own lists say it. A record whose queue is gone waits for
/// nothing ([`task::queue_owned`], [`busy::probe`]). An error when the records or an export do not read.
fn coming_days(dir: &Path) -> Result<BTreeSet<(String, String)>> {
    let file = dir.join(service::RUNS_FILE);
    let runs = run_records(&file, dir)?;
    let owned = task::queue_owned(&task::queue_lock_file(&file));
    let exports: BTreeSet<&PathBuf> = runs
        .iter()
        .filter(|r| r.state.is_busy())
        .filter(|r| owned || matches!(busy::probe(&r.run_dir), busy::State::Live))
        .filter(|r| !r.run_dir.join("data").join("dataset.json").is_file())
        .flat_map(|r| &r.request.datasets)
        .collect();
    let mut days = BTreeSet::new();
    for export in exports {
        days.extend(export_days(export)?);
    }
    Ok(days)
}

/// The run records in `file` of the training folder `dir`; none when the file is certainly not there.
/// "Not found" alone may be a share that is away. An error when the file may hold runs that are not among
/// them: it cannot be read, is damaged or holds records of a newer version ([`task::read_present`]).
fn run_records(file: &Path, dir: &Path) -> Result<Vec<service::RunRecord>> {
    let known = task::read_present(file);
    if let Some(why) = known.unknown {
        bail!(why);
    }
    if !known.there && !crate::collect::layout::file_gone(file, dir) {
        bail!("{} is not found, but not known to be gone", file.display());
    }
    Ok(known.records)
}

/// The camera days of the export folder `dir`, held out there or not: a run whose exports' split leaves
/// nothing to train on splits their days again. From the `splits` of its `export.json`; a folder without them
/// (exported by another program, say) is read frame by frame.
fn export_days(dir: &Path) -> Result<BTreeSet<(String, String)>> {
    #[derive(serde::Deserialize)]
    struct Day {
        camera: String,
        date: String,
    }
    #[derive(serde::Deserialize)]
    struct Report {
        splits: Vec<Day>,
    }
    let report = std::fs::read(dir.join("export.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Report>(&b).ok());
    if let Some(r) = report {
        return Ok(r.splits.into_iter().map(|d| (d.camera, d.date)).collect());
    }
    let source = dataset::read_export(dir).with_context(|| format!("reading {}", dir.display()))?;
    Ok(source
        .frames
        .into_iter()
        .map(|f| (f.camera, f.day))
        .collect())
}

/// The plan a run of `request` would train on, without writing anything: the sources read like
/// the job reads them (relative dataset paths against the data root, `training.datasets` when
/// the request names none) and [`options_for`]. The public subset is read only when it is
/// installed; asked for but missing, the plan leaves it out and says so first in its warnings.
pub fn preview_plan(config: &Config, request: &TrainRequest) -> Result<dataset::Plan> {
    Ok(preview_parts(config, request)?.plan)
}

/// A preview: the sources read, the options and the plan.
#[derive(Debug)]
pub struct Preview {
    pub sources: Vec<dataset::Source>,
    pub options: dataset::Options,
    pub plan: dataset::Plan,
}

/// [`preview_plan`] with what it read, for [`preflight::report`] and [`preflight::run_needs`].
pub fn preview_parts(config: &Config, request: &TrainRequest) -> Result<Preview> {
    preview_with(config, request, options_for(config, request)?)
}

/// [`preview_parts`] with `options` of the caller's: `train prepare --dry-run` has no model, so no
/// input size ([`dataset::Options::imgsz`] None).
pub fn preview_with(
    config: &Config,
    request: &TrainRequest,
    options: dataset::Options,
) -> Result<Preview> {
    request.balance.validate()?;
    let datasets = if request.datasets.is_empty() {
        &config.training.datasets
    } else {
        &request.datasets
    };
    if datasets.is_empty() {
        bail!(
            "no dataset: choose a review export folder or set training.datasets (export reviewed \
             frames from the Dataset tab in YOLO format first)"
        );
    }
    let datasets: Vec<PathBuf> = datasets.iter().map(|d| config.data_path(d)).collect();
    let root = config.data_root();
    let public_dir = public_subset_dir(&root);
    let public = request.include_public && public_subset_installed(&root);
    let sources = job::read_sources(&datasets, public.then_some(public_dir.as_path()))?;
    let mut plan = preflight::planned(&sources, &options)?;
    if request.include_public && !public {
        plan.warnings.insert(
            0,
            "the public night subset is not downloaded yet: this preview leaves it out (the run \
             downloads and mixes it in, repeating your frames training.oversample times)"
                .into(),
        );
    }
    Ok(Preview {
        sources,
        options,
        plan,
    })
}

/// Frames of the folder under review that are not reviewed yet (`collect.review_dir`, or the
/// dataset folder), for the pre-flight report. Reads every label file; None when the folder is not
/// there.
pub fn unreviewed_frames(config: &Config) -> Option<u64> {
    use crate::collect::labels::queue;
    let dir = config.collect.resolved_review_dir(&config.data_root());
    dir.is_dir().then(|| {
        let f = queue::Filters {
            source: queue::QueueSource::All,
            ..queue::Filters::default()
        };
        queue::build(&dir, &f).counts.remaining
    })
}

/// Disk the training environment and base weights still need under the tools folder, for
/// `recipes` (one download per weights) on `lane` (None = no GPU, nothing can run). An outdated
/// environment, which was finished once and so has its marker, needs nothing: the new one takes its place.
/// The setup measures it (`prepare_env`); walking its tens of thousands of files takes too long here, where
/// the Train form asks at every change.
pub fn tools_needs(
    config: &Config,
    recipes: &[TrainRecipe],
    lane: Option<crate::resources::export::train::TrainLane>,
) -> Vec<preflight::VolumeNeed> {
    let paths = TrainPaths::for_config(config);
    let mut bytes = lane
        .filter(|l| {
            !crate::resources::export::train::train_env_ready(&paths, Platform::current(), *l)
        })
        .filter(|_| !paths.export.env.join(ENV_MARKER).is_file())
        .map_or(0, |l| l.estimate().1);
    let mut seen: Vec<&str> = Vec::new();
    for base in recipes.iter().filter_map(|r| r.base().ok()) {
        if !seen.contains(&base.id)
            && !crate::resources::manager::is_installed(base, &paths.weights_dir(base))
        {
            seen.push(base.id);
            bytes = bytes.saturating_add(base.size());
        }
    }
    vec![preflight::VolumeNeed {
        dir: paths.export.tools,
        bytes,
        advice: preflight::TOOLS_ADVICE,
    }]
}

/// Refuse `jobs` before they queue: data no run can use ([`preflight::check_plan`], naming the run
/// when there are several) and the disk they need together. The run checks again when it starts,
/// the disk may have filled up by then.
pub fn check_jobs(config: &Config, jobs: &[TrainJob]) -> Result<()> {
    let mut needs = Vec::new();
    for j in jobs {
        // Not downloaded yet: the plan without it may look unusable, and the run downloads it.
        if j.request.include_public && !public_subset_installed(&config.data_root()) {
            continue;
        }
        let p = preview_parts(config, &j.request)?;
        preflight::check_plan(&p.plan, &p.sources, &p.options).map_err(|e| {
            if jobs.len() > 1 {
                e.context(format!("run {}", j.name))
            } else {
                e
            }
        })?;
        needs.extend(preflight::run_needs(
            &p.plan,
            &p.sources,
            &j.request.recipe,
            &j.run_dir,
            j.install_dir(),
        )?);
    }
    let recipes: Vec<TrainRecipe> = jobs.iter().map(|j| j.request.recipe.clone()).collect();
    needs.extend(tools_needs(
        config,
        &recipes,
        jobs.first().map(|j| j.accelerator.lane()),
    ));
    preflight::check_disk(needs)
}

/// Build the job of `request` on `config` and `cap` (see the checks below; `request.gpu` picks
/// one of `cap`'s GPUs, else the automatic pick). `name`: the model name, default
/// `<scene label>-<model>-<stamp>` (`custom-`, `day-`, `night-`, ...).
pub fn plan_job(
    config: &Config,
    request: TrainRequest,
    cap: &Capability,
    name: Option<String>,
) -> Result<TrainJob> {
    let job = plan_job_with(config, request, cap, name, &frozen_heldout)?;
    // Not for a fold of the dataset check: the check makes its folder when the fold starts.
    if let Some(why) = job::install_folder_problem(&job) {
        bail!("{why}");
    }
    Ok(job)
}

/// [`plan_job`] with the camera days held out for good from `held`: a fold of the dataset check
/// splits its own way and needs no list.
pub(crate) fn plan_job_with(
    config: &Config,
    mut request: TrainRequest,
    cap: &Capability,
    name: Option<String>,
    held: &dyn Fn(&Config) -> Result<std::collections::BTreeSet<String>>,
) -> Result<TrainJob> {
    // A chosen GPU: its accelerator, lane and fits.
    let cap = &cap.for_gpu(request.gpu.as_deref())?;
    let Some(accel) = cap.accelerator.clone() else {
        bail!("{}", cap.summary());
    };
    // Stored as the device it resolved to (`auto` / empty = the automatic pick, None).
    request.gpu = capability::gpu_arg(request.gpu.as_deref())?.map(|_| accel.device_arg());
    let recipe = &request.recipe;
    recipe.validate()?;
    if let Some(f) = cap.family(recipe.family)
        && !f.available
    {
        bail!(
            "{} cannot train here: {}",
            recipe.family.title(),
            f.why.as_deref().unwrap_or("not supported")
        );
    }
    request.allow_large |= config.allow_large_downloads;
    if request.include_public {
        check_public_download(&config.data_root(), request.allow_large)?;
    }
    if request.datasets.is_empty() {
        request.datasets = config.training.datasets.clone();
    }
    if request.datasets.is_empty() {
        bail!(
            "no dataset: pass --dataset <review export folder> or set training.datasets (export \
             reviewed frames from the Dataset tab in YOLO format first)"
        );
    }
    request.datasets = request
        .datasets
        .iter()
        .map(|d| config.data_path(d))
        .collect();
    let stamp = crate::clock::zone()
        .wall(std::time::SystemTime::now())
        .format("%Y%m%d-%H%M")
        .to_string();
    let name = name
        .map(|n| n.trim().to_string())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| request.recipe.default_name(request.scene.label(), &stamp));
    recipe::valid_model_name(&name)?;
    let paths = TrainPaths::for_config(config);
    request.install_dir = request
        .install_dir
        .take()
        .filter(|d| !d.as_os_str().is_empty())
        .map(|d| config.data_path(&d))
        .filter(|d| *d != paths.export.models);
    if let Some(d) = &request.install_dir
        && d.exists()
        && !d.is_dir()
    {
        bail!(
            "install the model in: {} is not a folder; choose a folder or leave it empty for the \
             models folder",
            d.display()
        );
    }
    let install = request
        .install_dir
        .as_deref()
        .unwrap_or(&paths.export.models);
    if let Some(what) = job::in_the_way(install, &name, None)? {
        bail!("{what}, or choose another model name");
    }
    if config
        .models
        .iter()
        .any(|m| crate::model::name::same_model_name(&m.effective_name(), &name))
    {
        bail!("the config already has a model named {name}; choose another name");
    }
    request.balance.validate()?;
    let id = service::new_run_id();
    let t = &config.training;
    let options = options_with(config, &request, held(config)?);
    Ok(TrainJob {
        run_dir: training_dir(config).join(&id),
        id,
        request,
        name,
        paths,
        platform: Platform::current(),
        accelerator: accel,
        options,
        root: config.data_root(),
        timeout: t.timeout(),
        workers: t.workers.map_or(job::Workers::Auto, job::Workers::Fixed),
        past_runs: Vec::new(),
        keep_work: false,
        export_only: None,
        headroom: commit::now,
        reuse_from: Vec::new(),
    })
}
