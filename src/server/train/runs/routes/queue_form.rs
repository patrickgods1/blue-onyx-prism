//! What the queue form (`POST /train/train/queue`, [`super::queue`]) asks for, as the runs to queue
//! ([`plan_batch`]): the form's fields ([`requests_from_form`]), its folders checked, the first
//! environment download confirmed, a name for every run, each run planned. Nothing is queued or
//! written here.

use super::super::fields::{
    allow_in, checked_datasets, checked_folder, offered_datasets, requests_from_form, unique_name,
};
use crate::config::Config;
use crate::resources::catalog::{self, Platform};
use crate::resources::export::train::{self as env, TrainPaths};
use crate::server::form::{checked, field};
use crate::training::capability::Capability;
use crate::training::job::TrainJob;

/// The runs of a queue form, and the benchmark devices it ticks.
pub(super) struct Batch {
    pub jobs: Vec<TrainJob>,
    pub bench_devices: Vec<String>,
}

/// The runs form `f` asks for on `cap`, in the order they are queued. `busy`: the names of the
/// queued and running runs, which a default name leaves alone; `stamp`: the time in default names
/// (to the minute). Errors name the field.
pub(super) fn plan_batch(
    f: &[(String, String)],
    config: &Config,
    cap: &Capability,
    busy: &[String],
    stamp: &str,
) -> anyhow::Result<Batch> {
    let (mut reqs, name) = requests_from_form(f, cap, &config.training)?;
    let bench_devices = reqs
        .first()
        .map(|r| r.benchmark_devices.clone())
        .unwrap_or_default();
    // Only folders the page offers, or ones the file browser may show / picked natively.
    let allow = allow_in(config);
    let datasets = checked_datasets(f, &offered_datasets(config), &allow)?;
    let install_dir = checked_folder(
        "install the model in",
        field(f, "install_dir"),
        &config.data_root(),
        &allow,
    )?;
    if let Some(d) = &install_dir {
        crate::config::check_output_folder("install the model in", d, &config.data_root())?;
    }
    for r in &mut reqs {
        r.datasets.clone_from(&datasets);
        r.install_dir.clone_from(&install_dir);
    }
    let paths = TrainPaths::for_config(config);
    // The chosen GPU's lane (another GPU may need the other PyTorch build).
    if let Some(a) = &cap.resolve_gpu(field(f, "gpu"))?
        && !env::train_env_ready(&paths, Platform::current(), a.lane())
        && !config.allow_large_downloads
        && !checked(f, "confirm_large")
    {
        let (dl, _) = a.lane().estimate();
        anyhow::bail!(
            "the training environment (PyTorch {}) is a large download (about {}): tick \"Allow \
             downloads over 500 MB\" to confirm, or enable allow_large_downloads",
            a.lane().as_str(),
            catalog::format_size(dl)
        );
    }
    // Default names, made unique here: a comparison queued again within the minute (the stamp's
    // resolution) gets `-2`, ... instead of a refusal.
    let mut names: Vec<String> = Vec::new();
    let mut jobs = Vec::new();
    for r in reqs {
        // Repeats of a seed beyond the first: `-s<i>` after the typed / default name.
        let seed_suffix = match r.train_seed {
            Some(i) if i > 0 => format!("-s{i}"),
            _ => String::new(),
        };
        let typed = name.as_ref().map(|n| format!("{n}{seed_suffix}"));
        let name = typed.unwrap_or_else(|| {
            let base = format!(
                "{}{seed_suffix}",
                r.recipe.default_name(r.scene.label(), stamp)
            );
            let dir = r.install_dir.as_deref().unwrap_or(&paths.export.models);
            unique_name(&base, |n| {
                names.iter().chain(busy).any(|o| o.eq_ignore_ascii_case(n))
                    || config
                        .models
                        .iter()
                        .any(|m| m.effective_name().eq_ignore_ascii_case(n))
                    // One that cannot be looked at is refused with its reason below.
                    || matches!(crate::training::job::in_the_way(dir, n, None), Ok(Some(_)))
            })
        });
        names.push(name.clone());
        jobs.push(crate::training::plan_job(config, r, cap, Some(name))?);
    }
    Ok(Batch {
        jobs,
        bench_devices,
    })
}

/// A run in the page's "Queued: ..." list.
pub(super) fn label(job: &TrainJob) -> String {
    let on = job
        .request
        .gpu
        .as_ref()
        .map(|_| format!(" on {}", job.accelerator.device_arg()))
        .unwrap_or_default();
    format!("{} ({}{on})", job.name, job.request.recipe.label())
}

#[cfg(test)]
mod tests;
