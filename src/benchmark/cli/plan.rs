//! What a run of the benchmark command is made of, from its flags and the config: the jobs (plain, as
//! served, or one per variant), the burst test, the datasets, the timing, the runtimes, and whether a
//! sweep may touch several GPUs. Also `--list-datasets`.

use super::{BenchArgs, SINGLE_IMAGE_REPEAT};
use crate::backend::{CoreOptions, OrtOptions, Runtimes, spec};
use crate::benchmark::images::{self, ImageSet};
use crate::benchmark::{
    BenchmarkResults, Job, config_models, job_as_served, job_for_file, results_path,
};
use crate::config::{Config, DatasetRef, ModelConfig};
use anyhow::{Result, bail};
use std::path::{Path, PathBuf};

/// One job, with its config entry when it came from the config file.
pub(super) struct Planned {
    pub(super) job: Job,
    pub(super) entry: Option<ModelConfig>,
}

/// A job's own sets (Your cameras without what its model saw; None = the run's) and what was left
/// out.
pub(super) type OwnSets = (
    Option<Vec<ImageSet>>,
    Option<crate::benchmark::report::LeftOut>,
);

pub(super) fn jobs(
    args: &BenchArgs,
    config: &Config,
    errors: &mut Vec<String>,
) -> Result<Vec<Planned>> {
    let served = served_mode(args, config)?;
    let device_override = if args.force_cpu {
        Some("CPU".to_string())
    } else {
        args.device.clone()
    };
    let mut out = Vec::new();
    if !args.model.is_empty() {
        for p in &args.model {
            out.push(Planned {
                job: job_for_file(
                    p,
                    args.family,
                    args.classes.as_deref(),
                    device_override.as_deref(),
                )?,
                entry: None,
            });
        }
    } else {
        // Each model compiled and thresholded as its worker would (B4, B5).
        for m in config_models(config)? {
            match job_as_served(config, m, device_override.as_deref(), None) {
                Ok(job) => out.push(Planned {
                    job,
                    entry: Some(m.clone()),
                }),
                Err(e) => errors.push(format!("{}: {e:#}", m.effective_name())),
            }
        }
    }
    for p in &mut out {
        if let Some(f) = args.family {
            p.job.family = f;
        }
        if let Some(c) = args.min_confidence {
            // Asked for on the command line: this threshold on every device.
            p.job.confidence_threshold = Some(c);
            p.job.device_thresholds.clear();
        }
    }
    if served {
        return Ok(as_served(out, args, config));
    }
    Ok(with_variants(out, args, config, errors))
}

/// The burst test of this run: `--burst C,K,I`, `--burst` alone with `benchmark.burst`'s load,
/// else `benchmark.burst` when it is enabled; None = no burst test.
pub(crate) fn burst_of(args: &BenchArgs, config: &Config) -> Option<crate::config::BurstConfig> {
    match args.burst {
        Some(Some(b)) => Some(b),
        Some(None) => Some(crate::config::BurstConfig {
            enabled: true,
            ..config.benchmark.burst
        }),
        None => config
            .benchmark
            .burst
            .enabled
            .then_some(config.benchmark.burst),
    }
}

/// What `--served` and `--variants` refused together say.
pub(crate) const SERVED_WITH_VARIANTS: &str = "--served and --variants cannot be combined: \
     --served runs each model with its own serving settings (results `<model>+served`), \
     --variants tries other settings on the plain model; run them separately";

/// Whether this run benchmarks the models as served: `--served`, else `benchmark.served` unless
/// `--variants` asks for other settings (said on stderr). `--served` with `--variants` is
/// refused.
pub(crate) fn served_mode(args: &BenchArgs, config: &Config) -> Result<bool> {
    match (args.served, args.variants.is_some()) {
        (true, true) => bail!("{SERVED_WITH_VARIANTS}"),
        (true, false) => Ok(true),
        (false, true) => {
            if config.benchmark.served && !args.json {
                eprintln!(
                    "benchmark.served is on, but --variants runs instead (the two do not combine)"
                );
            }
            Ok(false)
        }
        (false, false) => Ok(config.benchmark.served),
    }
}

/// Every job as served ([`crate::benchmark::PipelineVariant::served`], named
/// `<model>+served`); a `--model` file gets the global settings.
fn as_served(jobs: Vec<Planned>, args: &BenchArgs, config: &Config) -> Vec<Planned> {
    jobs.into_iter()
        .map(|mut p| {
            let file_entry = ModelConfig {
                path: p.job.path.clone(),
                ..ModelConfig::default()
            };
            let entry = p.entry.as_ref().unwrap_or(&file_entry);
            let v = crate::benchmark::PipelineVariant::served(config, entry, None);
            p.job.name = crate::benchmark::variant::served_name(&p.job.name);
            if !args.json {
                eprintln!("as served {}: {}", p.job.name, v.describe());
            }
            p.job.variant = Some(v);
            p
        })
        .collect()
}

/// Every job once per `--variants` entry (in that order per model; the plain pipeline keeps
/// the model's name, a variant is `<model>+<variant>`). A variant that cannot be resolved (an
/// unknown `verify:<model>`) is skipped with an error.
fn with_variants(
    jobs: Vec<Planned>,
    args: &BenchArgs,
    config: &Config,
    errors: &mut Vec<String>,
) -> Vec<Planned> {
    let Some(list) = &args.variants else {
        return jobs;
    };
    let mut out = Vec::with_capacity(jobs.len() * list.0.len());
    for p in jobs {
        for spec in &list.0 {
            let mut job = p.job.clone();
            job.variant = match spec.resolve(config, p.entry.as_ref(), &p.job.name) {
                Ok(v) => v,
                Err(e) => {
                    errors.push(format!("{}+{}: {e:#}", p.job.name, spec.name));
                    continue;
                }
            };
            if let Some(v) = &job.variant {
                job.name = crate::benchmark::variant::variant_name(&job.name, v);
                if !args.json {
                    eprintln!("variant {}: {}", job.name, v.describe());
                }
            }
            out.push(Planned {
                job,
                entry: p.entry.clone(),
            });
        }
    }
    out
}

/// A path typed on the command line: a relative one is under the current folder (as typed when that is
/// not known).
pub(super) fn typed_path(cwd: Option<&Path>, path: &Path) -> PathBuf {
    match cwd {
        Some(cwd) if path.is_relative() => {
            // Through its components: `./pics` is the folder `pics`.
            let there: PathBuf = cwd.join(path).components().collect();
            // Windows: `C:pics` is under the current folder of that drive, which the system knows.
            std::path::absolute(&there).unwrap_or(there)
        }
        _ => path.to_path_buf(),
    }
}

/// The folder typed as `path`, as its set is named (`dir:<this>`). A relative one that leads into the data
/// folder gets the short name the config and the runs of the service give it, so that all of them share
/// one set: as `benchmark.datasets` spells it, else its path under the data folder. Any other is
/// [`typed_path`].
pub(super) fn typed_dir(config: &Config, cwd: Option<&Path>, path: &Path) -> PathBuf {
    let there = typed_path(cwd, path);
    if cwd.is_none() || path.is_absolute() {
        return there;
    }
    // `sub/../pics` is compared as the folder it leads to.
    let up = |c| c == std::path::Component::ParentDir;
    let real = if there.components().any(up) {
        std::fs::canonicalize(&there).unwrap_or_else(|_| there.clone())
    } else {
        there.clone()
    };
    let spelled = config.benchmark.datasets.iter().filter_map(DatasetRef::dir);
    let mut folders = spelled.filter(|(_, gt, name)| gt.is_none() && name.is_none());
    if let Some((dir, ..)) = folders.find(|(dir, ..)| config.data_path(dir) == real) {
        return dir;
    }
    let short = config.relative_to_data_root(&real);
    if short.is_relative() && short.components().next().is_some() {
        short
    } else {
        there
    }
}

/// The datasets of a run: `--dataset`/`--images`, else the config's (`--image` is handled before). A
/// folder typed here is under the current folder `cwd` ([`typed_dir`]), one of the config under the data root.
fn dataset_refs(args: &BenchArgs, config: &Config, cwd: Option<&Path>) -> Vec<DatasetRef> {
    let typed = |id: &String| match DatasetRef::Id(id.clone()).dir() {
        Some((dir, ..)) => DatasetRef::Id(format!(
            "{}{}",
            images::DIR_PREFIX,
            typed_dir(config, cwd, &dir).display()
        )),
        None => DatasetRef::Id(id.clone()),
    };
    let mut refs: Vec<DatasetRef> = args.dataset.iter().map(typed).collect();
    if let Some(dir) = &args.images {
        refs.push(DatasetRef::Dir {
            dir: typed_dir(config, cwd, dir),
            gt: args.gt.as_deref().map(|p| typed_path(cwd, p)),
            name: None,
        });
    }
    if refs.is_empty() {
        refs = config.benchmark.datasets.clone();
    }
    refs
}

/// The datasets of a run and what it keeps of Your cameras for its snapshot.
type LoadedSets = (Vec<ImageSet>, Vec<String>, Option<images::CamerasLoaded>);

/// Resolve the datasets, downloading missing built-in sets first when the config allows it.
pub(super) fn load_sets(args: &BenchArgs, config: &Config) -> Result<LoadedSets> {
    if let Some(p) = &args.image {
        return Ok((vec![ImageSet::single_file(p)?], Vec::new(), None));
    }
    let refs = dataset_refs(args, config, std::env::current_dir().ok().as_deref());
    let max = args
        .max_images
        .unwrap_or(config.benchmark.max_images_per_dataset);
    let root = config.data_root();
    let cameras = crate::benchmark::cameras::Source::of(config);
    let resolve = || images::resolve_with(&refs, &root, max, Some(&cameras));
    let mut r = resolve()?;
    if !r.not_downloaded.is_empty() && config.benchmark.auto_download_datasets {
        let req = crate::resources::commands::FetchRequest {
            for_config: false,
            resources: r
                .not_downloaded
                .iter()
                .map(|id| format!("{}{id}", crate::resources::catalog::BENCH_ID_PREFIX))
                .collect(),
            all_for_platform: false,
            allow_large: false,
        };
        // With `--json` stdout holds the report alone.
        let say = |line: &str| {
            if args.json {
                eprintln!("{line}");
            } else {
                println!("{line}");
            }
        };
        match crate::resources::commands::fetch_saying(config, &req, &say) {
            Ok(()) => r = resolve()?,
            Err(e) => r
                .warnings
                .push(format!("downloading datasets failed: {e:#}")),
        }
    }
    cap_run(
        &mut r.sets,
        &mut r.warnings,
        crate::benchmark::service::MAX_IMAGES_PER_RUN,
        args.no_image_cap,
    );
    Ok((r.sets, r.warnings, r.cameras))
}

/// Cut the run to the service's image cap (RA-078: the CLI holds every result in memory until the
/// run ends) and add its warning, unless `--no-image-cap` was given.
fn cap_run(sets: &mut [ImageSet], warnings: &mut Vec<String>, cap: usize, no_cap: bool) {
    if no_cap {
        return;
    }
    if let Some(w) = crate::benchmark::service::cap_images(sets, cap) {
        warnings.push(w);
    }
}

/// `--list-datasets`; `config_file` is the config file that was named.
pub(super) fn list_datasets(config: &Config, config_file: Option<&Path>) {
    let root = config.data_root();
    let selected: Vec<String> = config
        .benchmark
        .datasets
        .iter()
        .map(|d| d.label())
        .collect();
    println!(
        "  {:<16} {:>7} {:>9} {:<12} {:<10} TITLE / LICENSE",
        "ID", "IMAGES", "SIZE", "STATE", "SELECTED"
    );
    let mark = |id: &str| {
        if selected.iter().any(|s| s.eq_ignore_ascii_case(id)) {
            "yes"
        } else {
            ""
        }
    };
    {
        use crate::benchmark::cameras::{self, Load, Source, TITLE};
        let src = Source::of(config);
        let (count, state, about) = match cameras::load(&src) {
            Load::Ready(l) => (
                l.set.images.len().to_string(),
                "reviewed",
                format!("{TITLE}: {} ({})", l.survey.line(), src.dir.display()),
            ),
            Load::Empty(_) => (
                "0".to_string(),
                "no frames",
                format!("{TITLE}: no reviewed frame yet ({})", src.dir.display()),
            ),
            Load::Missing(why) => ("-".to_string(), "missing", format!("{TITLE}: {why}")),
        };
        println!(
            "  {:<16} {:>7} {:>9} {:<12} {:<10} {}",
            cameras::ID,
            count,
            "-",
            state,
            mark(cameras::ID),
            about
        );
    }
    let sample = ImageSet::sample();
    println!(
        "  {:<16} {:>7} {:>9} {:<12} {:<10} {}",
        images::SAMPLE_ID,
        1,
        "-",
        "embedded",
        mark(images::SAMPLE_ID),
        sample.title
    );
    for id in images::KNOWN_SET_IDS {
        if images::builtin_manifest(id).is_none() {
            println!(
                "  {:<16} {:>7} {:>9} {:<12} {:<10} (not in this build)",
                id,
                "-",
                "-",
                "-",
                mark(id)
            );
        }
    }
    for m in images::builtin_manifests() {
        let (set, missing) = ImageSet::from_manifest(m, &images::builtin_dir(&root, &m.id));
        let state = if missing == 0 {
            "installed".to_string()
        } else if set.images.is_empty() {
            "available".to_string()
        } else {
            format!("{}/{}", set.images.len(), m.images.len())
        };
        println!(
            "  {:<16} {:>7} {:>9} {:<12} {:<10} {} ({})",
            m.id,
            m.images.len(),
            crate::resources::catalog::format_size(m.size()),
            state,
            mark(&m.id),
            m.title,
            m.license
        );
    }
    for d in &config.benchmark.datasets {
        if let Some((dir, _, _)) = d.dir() {
            println!(
                "  {:<16} {:>7} {:>9} {:<12} {:<10} {}",
                d.label(),
                "-",
                "-",
                if config.data_path(&dir).is_dir() {
                    "folder"
                } else {
                    "missing"
                },
                "yes",
                config.data_path(&dir).display()
            );
        }
    }
    let how = "Download a set with `blue-onyx-prism fetch --resource bench:<id>`; select datasets with \
               --dataset <id|dir:path> or `benchmark.datasets` in the config.";
    println!("{how}");
    crate::cli::shown::explain(how, config_file);
}

/// (timed runs per image, warm-up iterations, grade weights) of a run over `sets`: the flags,
/// else the config (a single image defaults to [`SINGLE_IMAGE_REPEAT`] runs).
pub(super) fn timing_settings(
    args: &BenchArgs,
    config: &Config,
    sets: &[ImageSet],
) -> (usize, usize, crate::benchmark::grade::Weights) {
    let image_total: usize = sets.iter().map(|s| s.images.len()).sum();
    let repeat = args.repeat.unwrap_or(if image_total == 1 {
        SINGLE_IMAGE_REPEAT
    } else {
        config.benchmark.repeat_per_image.max(1)
    });
    let warmup = args.warmup.unwrap_or(config.benchmark.warmup);
    (repeat, warmup, weights_of(args, config))
}

/// The grade weights: `--accuracy-weight`, else the config's.
pub(super) fn weights_of(args: &BenchArgs, config: &Config) -> crate::benchmark::grade::Weights {
    match args.accuracy_weight {
        Some(a) => crate::benchmark::grade::Weights {
            accuracy: a,
            speed: 1.0 - a,
        },
        None => config.benchmark.weights,
    }
}

/// The compiled-model cache directory: `--cache-dir` ("" disables), else the config's.
pub(super) fn cache_dir_arg(args: &BenchArgs, config: &Config) -> Option<PathBuf> {
    match &args.cache_dir {
        Some(d) if d.trim().is_empty() => None,
        Some(d) => Some(PathBuf::from(d)),
        None => config.cache_dir_path(),
    }
}

/// The runtimes of a run, with `auto` models resolved as the server would run them (the
/// configured device of a sweep, ordered by the stored results).
pub(super) fn open_runtimes(
    args: &BenchArgs,
    config: &Config,
    config_path: &Path,
    cache_dir: Option<PathBuf>,
    openvino_dir: Option<PathBuf>,
) -> Result<Runtimes> {
    let opts = CoreOptions {
        cache_dir,
        intra_threads: args.threads.unwrap_or(config.intra_threads),
        openvino_dir,
    };
    let ort_opts: OrtOptions = config.ort_options();
    let mut runtimes = Runtimes::new_with(&opts, &ort_opts);
    runtimes.require_any()?;
    // `auto` models resolve as the server would run them (the configured device of a sweep).
    let orders = crate::benchmark::auto_orders(
        BenchmarkResults::load_or_warn(&results_path(config_path)).as_ref(),
        config,
        config.enabled_models(),
        runtimes.hardware(),
    );
    runtimes.set_measured_orders(orders);
    Ok(runtimes)
}

/// The GPUs a sweep of a model with selection `sel` runs, as [`sweep_with`] plans them: the
/// runnable GPU-class options (`allowed` = `benchmark.devices` limits them). A device of each
/// runtime counts on its own, as on the service's Benchmark page: the spec does not tell which of
/// them share a card.
///
/// [`sweep_with`]: crate::benchmark::sweep::sweep_with
pub(super) fn sweep_gpus(
    sel: &crate::backend::Selection,
    allowed: Option<&[spec::Device]>,
) -> Vec<(spec::Device, String)> {
    let mut out: Vec<(spec::Device, String)> = Vec::new();
    for o in &sel.options {
        let listed = allowed.is_none_or(|a| a.contains(&o.spec));
        if o.runnable && listed && o.spec.is_gpu_like() && !out.iter().any(|(d, _)| *d == o.spec) {
            out.push((o.spec, o.label.clone()));
        }
    }
    out
}

/// Whether a sweep over `gpus` may start: None = yes; else the refusal. Two or more GPU devices
/// need `--confirm-gpus` (`confirmed`), as the web UI asks before such a sweep.
pub(super) fn gpu_gate(gpus: &[(spec::Device, String)], confirmed: bool) -> Option<String> {
    (gpus.len() > 1 && !confirmed).then(|| several_gpus_refusal(gpus))
}

/// The refusal of a sweep over `gpus` (two or more) without `--confirm-gpus`.
fn several_gpus_refusal(gpus: &[(spec::Device, String)]) -> String {
    let names: Vec<String> = gpus
        .iter()
        .map(|(d, label)| {
            if label.is_empty() || *label == d.to_string() {
                d.to_string()
            } else {
                format!("{d} ({label})")
            }
        })
        .collect();
    format!(
        "this sweep would benchmark {} GPU devices: {}. {} To run them anyway, add \
         --confirm-gpus; to sweep fewer, list the devices in benchmark.devices of the config \
         (--apply, --apply-threshold, --threshold-search and --report sweep every device).",
        gpus.len(),
        names.join(", "),
        crate::benchmark::service::SEVERAL_GPUS_WARNING
    )
}

#[cfg(test)]
mod tests;
