//! In-app model training (docs/training/train.md): fine-tune YOLO26 / YOLO11 / YOLOv8 (Ultralytics,
//! AGPL-3.0), RF-DETR, RT-DETRv2 or D-FINE (Apache-2.0) on the frames reviewed on the Review tab,
//! export a static ONNX, install it next to the other models, add it to the config and benchmark
//! it on held-out frames it did not train on (whole camera days when there are several, a share of
//! the frames when there is one; other days of a held-out camera may train).
//!
//! - [`capability`]: can this machine train, on which GPU, which families and sizes fit (pure).
//! - [`recipe`]: [`TrainRecipe`] (family, size, base weights, input size, epochs, batch, learning
//!   rate, night augmentation) and its validation.
//! - [`estimate`]: rough VRAM / time per epoch table.
//! - [`dataset`]: review exports (+ the optional public night subset) -> the trainer's input
//!   (YOLO + COCO) and a held-out benchmark `dir:` set.
//! - [`job`]: one run's stage machine over the model export's seams (`CommandRunner`, `Fetcher`;
//!   the environment is `tools/train-env`, [`crate::resources::export::train`]).
//! - [`oom`]: a helper's out-of-memory failure, host or GPU, from its log lines.
//! - `plan`: a run's options, preview, checks and job from its request ([`plan_job`]), and the camera
//!   days no run may train on ([`frozen_heldout`]).
//! - [`preflight`]: the report shown before a run, the refusals and the disk check.
//! - [`commit`]: the memory commit check before a job starts a Python model process (Windows).
//! - [`retry`]: a failed run's kept checkpoints: Retry export, disk use, deleting run files.
//! - [`ledger`]: the runs this installation trained and the hash of what each failed one left, in
//!   the data root: the only thing that decides whether a run may be retried.
//! - [`self_check`]: when a run may skip its separate self-check process (nothing it checked
//!   changed since the last one passed); [`file_id`]: the file identity the reuse checks compare.
//! - [`service`]: the queue (one run at a time, cancellable, records in `runs.json`).
//! - [`workers`]: what a run used (workers, commit, RAM, page-ins; sampled while it trains) and the
//!   worker count learned from earlier runs of the same machine and recipe; `workers::memory`: the
//!   count the cores and the memory allow ([`workers_for`]).
//! - [`overlaps`]: the overlap check, suggestions for nested and partly overlapping boxes.
//! - [`refine`]: the dataset check (`train refine`), short fold models that never saw a camera
//!   day suggest missing boxes, labels to verify and other classes.
//! - [`finish`]: the steps after an import chain (reject low-scoring auto boxes, accept the
//!   settled frames, switch the Review folder).
//! - [`bench`]: the benchmark at the end of a run, and the current default on the same frames.
//! - [`switch`]: making a trained model the default safely: the diff, copied settings, the
//!   suggested threshold, Revert.
//! - [`cli`]: `blue-onyx-prism train ...`. The Train tab is `crate::server::train` (`/train/train`).
//!
//! Like the export, training is user-triggered only (never by `auto_download`), runs downloaded
//! code only from pinned, hashed sources, and keeps everything under `<data root>/tools` (the
//! environment) and the training folder (`training.dir`, the runs).
//!
//! This file has the training folder and its rule ([`folder_problem_at`]), the exports training is
//! offered, the public subset, and this machine's capability.

pub mod autolabel;
pub mod bench;
pub mod capability;
pub mod cli;
pub mod commit;
pub mod compare;
pub mod config;
pub mod dataset;
pub mod estimate;
pub mod eta;
pub mod file_id;
pub mod finish;
pub mod import;
pub mod job;
pub mod ledger;
pub mod oom;
pub mod overlaps;
mod plan;
pub mod preflight;
pub mod progress;
pub mod pyenv;
pub mod recipe;
pub mod refine;
pub mod retry;
pub mod self_check;
pub mod service;
pub mod switch;
pub mod task;
pub(crate) mod text;
pub mod workers;

pub use capability::{Accelerator, Capability};
pub use config::TrainingConfig;
pub use job::{TrainJob, TrainRequest};
pub use plan::{
    Preview, check_jobs, frozen_heldout, options_for, plan_job, preview_parts, preview_plan,
    preview_with, seen_days, tools_needs, unreviewed_frames,
};
pub(crate) use plan::{options_with, plan_job_with};
pub use recipe::{Augment, TrainRecipe};
pub use workers::memory::{
    MAIN_COMMIT_RESERVE_BYTES, MAIN_RAM_BYTES, MAX_AUTO_WORKERS, RAM_RESERVE_BYTES,
    WORKER_COMMIT_BYTES, WORKER_RAM_BYTES, WorkerChoice, WorkerMemory, gib, trainer_commit_need,
    worker_loaders, workers_for, workers_now, workers_text,
};

pub use crate::backend::memory::Commit;
use crate::config::Config;
use crate::resources::catalog;
use anyhow::{Result, bail};
use std::path::{Path, PathBuf};

/// What this machine can train (detected hardware, cached).
pub fn capability_now() -> Capability {
    capability::capability(
        crate::backend::detect::hardware(),
        crate::system_info::total_memory_gb(),
    )
}

/// [`capability_now`] with the batch suggestions of earlier runs' measured peaks
/// ([`measured_peaks`] of `runs`).
pub fn capability_with_runs(runs: &[service::RunRecord]) -> Capability {
    let mut cap = capability_now();
    if let Some(a) = cap.accelerator.clone() {
        cap.apply_measured(&measured_peaks(runs, &a));
    }
    cap
}

/// The peak GPU memory of every run that reported `mem_gb` for a finished epoch, oldest first
/// (by `created`); `accel` resolves RF-DETR's `auto` multi-scale as the run did.
pub fn measured_peaks(
    runs: &[service::RunRecord],
    accel: &capability::Accelerator,
) -> Vec<capability::MeasuredPeak> {
    let mut v: Vec<(&str, capability::MeasuredPeak)> = runs
        .iter()
        .filter_map(|r| {
            let progress = r.progress.as_ref()?;
            let peak = progress
                .history
                .iter()
                .filter_map(|p| p.metrics.get("mem_gb").copied())
                .filter(|g| g.is_finite() && *g > 0.0)
                .fold(None, |m: Option<f64>, g| Some(m.map_or(g, |m| m.max(g))))?;
            let recipe = &r.request.recipe;
            Some((
                r.created.as_str(),
                capability::MeasuredPeak {
                    family: recipe.family,
                    size: recipe.size.clone(),
                    imgsz: recipe.imgsz,
                    multi_scale: recipe.multi_scale_on(accel.memory_mb(), accel.target()),
                    device: r.device.clone(),
                    batch: recipe.batch,
                    peak_mb: peak * 1024.0,
                    // Done alone is not enough: a training that ran out of memory is Done too once
                    // Retry export made its model. `phase` is set when the training itself ended.
                    finished: r.state == service::RunState::Done && progress.phase.is_some(),
                },
            ))
        })
        .collect();
    v.sort_by(|a, b| a.0.cmp(b.0));
    v.into_iter().map(|(_, p)| p).collect()
}

/// The training folder of `config`.
pub fn training_dir(config: &Config) -> PathBuf {
    config.training.dir_in(&config.data_root())
}

/// Why the training folder of `config` cannot be used now, in plain words naming it; None when it is
/// there or may be made ([`folder_problem_at`]).
pub fn folder_problem(config: &Config) -> Option<String> {
    folder_problem_at(&training_dir(config), Some(&config.data_root()))
}

/// [`folder_problem`] of the training folder `dir` of the data root `data_root`, by the dataset folder's
/// rule ([`crate::collect::config::folder_problem`]): the default folder may be made, any other one when
/// the folder above it is there and this process never saw it. Without a data root (tests) every folder
/// is the default.
pub fn folder_problem_at(dir: &Path, data_root: Option<&Path>) -> Option<String> {
    use crate::collect::config::{Absent, folder_problem};
    let absent = if is_chosen(dir, data_root) {
        Absent::MakeInParent
    } else {
        Absent::Make
    };
    folder_problem("The training folder", dir, absent)
}

/// [`folder_problem_at`] of a folder that could not be made: a chosen one is missing from now on, so
/// that the queue and the pages say the same and nothing tries to make it again. None for the default
/// folder, which may always be made.
fn folder_not_made(dir: &Path, data_root: Option<&Path>) -> Option<String> {
    use crate::collect::config::{Absent, folder_problem};
    if is_chosen(dir, data_root) {
        let _ = folder_problem("The training folder", dir, Absent::Never);
    }
    folder_problem_at(dir, data_root)
}

/// `dir` is not the default training folder of `data_root`.
fn is_chosen(dir: &Path, data_root: Option<&Path>) -> bool {
    data_root.is_some_and(|root| dir != TrainingConfig::default().dir_in(root))
}

/// `runs.json` of `config`'s training folder.
pub fn runs_file(config: &Config) -> PathBuf {
    training_dir(config).join(service::RUNS_FILE)
}

/// Review exports found under `<training dir>/exports/` (the Review tab's default export
/// folder), newest first, at most 20: folders with a `classes.txt` or `data.yaml`.
pub fn discover_exports(config: &Config) -> Vec<PathBuf> {
    let mut v = all_exports(config);
    v.truncate(EXPORTS_LISTED);
    v
}

/// Most exports [`discover_exports`] lists (the newest); the Dataset tab says how many more there
/// are ([`exports_found`]).
pub const EXPORTS_LISTED: usize = 20;

/// Every export folder under `<training dir>/exports`, newest first.
fn all_exports(config: &Config) -> Vec<PathBuf> {
    let root = training_dir(config).join("exports");
    let Ok(rd) = std::fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut v: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir() && (p.join("classes.txt").is_file() || p.join("data.yaml").is_file())
        })
        .collect();
    v.sort();
    v.reverse();
    v
}

/// How many export folders `<training dir>/exports` holds, past [`EXPORTS_LISTED`] too.
pub fn exports_found(config: &Config) -> usize {
    all_exports(config).len()
}

/// A dataset folder training is offered ([`offered_exports`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OfferedExport {
    /// As saved in `training.datasets`, else the export's path: the Train form's value.
    pub path: PathBuf,
    /// Where it is ([`Config::data_path`] of a saved one).
    pub dir: PathBuf,
    /// Saved in `training.datasets`.
    pub saved: bool,
}

/// The one list of "exports": the dataset folders training is offered, `training.datasets` as
/// saved, then the [`discover_exports`] folders not saved. The Train tab's Datasets list, the
/// Dataset tab's Exports card and the Train area's count all read it.
pub fn offered_exports(config: &Config) -> Vec<OfferedExport> {
    offered_exports_of(config, discover_exports(config))
}

/// [`offered_exports`] with the [`discover_exports`] folders already read (the Train area's
/// summary reads them once for both).
pub fn offered_exports_of(config: &Config, discovered: Vec<PathBuf>) -> Vec<OfferedExport> {
    let mut v: Vec<OfferedExport> = config
        .training
        .datasets
        .iter()
        .map(|d| OfferedExport {
            path: d.clone(),
            dir: config.data_path(d),
            saved: true,
        })
        .collect();
    for d in discovered {
        if !v.iter().any(|o| o.dir == d || o.path == d) {
            v.push(OfferedExport {
                path: d.clone(),
                dir: d,
                saved: false,
            });
        }
    }
    v
}

/// Install folder of the public night subset (`train-data:lila-night`) under the download root.
pub fn public_subset_dir(root: &Path) -> PathBuf {
    root.join(crate::resources::catalog::LILA_NIGHT_DEST)
}

/// Whether the public night subset is downloaded and complete under `root`.
pub fn public_subset_installed(root: &Path) -> bool {
    crate::resources::catalog::lila_night()
        .is_some_and(|r| crate::resources::manager::is_installed(r, &public_subset_dir(root)))
}

/// The large-download gate of the public night subset (about 926 MB, over the 500 MB limit like
/// the training environment): refuse a run that would download it unless `allowed`
/// (`--allow-large`, the Train tab's download confirmation, or `allow_large_downloads`).
/// Nothing to refuse when it is downloaded already.
pub fn check_public_download(root: &Path, allowed: bool) -> Result<()> {
    let Some(r) = catalog::lila_night() else {
        bail!(
            "the public night subset is not pinned in this build (its manifest lists no image); \
             train without it"
        );
    };
    if allowed || !r.is_large() || public_subset_installed(root) {
        return Ok(());
    }
    bail!(
        "the public night subset ({}, {} images) is a large download ({}, over the 500 MB \
         limit) and is not downloaded yet under {}: rerun with --allow-large (Train area: tick \
         \"Download what is missing\"), enable allow_large_downloads, or train without the \
         public subset",
        r.id,
        r.parts.len(),
        catalog::format_size(r.size()),
        public_subset_dir(root).display()
    )
}

#[cfg(test)]
mod tests;
