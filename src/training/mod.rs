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
//! - [`preflight`]: the report shown before a run, the refusals and the disk check.
//! - [`commit`]: the memory commit check before a job starts a Python model process (Windows).
//! - [`retry`]: a failed run's kept checkpoints: Retry export, disk use, deleting run files.
//! - [`ledger`]: the runs this installation trained and the hash of what each failed one left, in
//!   the data root: the only thing that decides whether a run may be retried.
//! - [`self_check`]: when a run may skip its separate self-check process (nothing it checked
//!   changed since the last one passed); [`file_id`]: the file identity the reuse checks compare.
//! - [`service`]: the queue (one run at a time, cancellable, records in `runs.json`).
//! - [`workers`]: what a run used (workers, commit, RAM, page-ins; sampled while it trains) and the
//!   worker count learned from earlier runs of the same machine and recipe.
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
pub use recipe::{Augment, TrainRecipe};

pub use crate::backend::memory::Commit;
use crate::config::Config;
use crate::resources::catalog::{self, Platform};
use crate::resources::export::train::TrainPaths;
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
            let peak = r
                .progress
                .as_ref()?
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

/// Data loader workers the core count allows at most (CUDA GPUs outrun one decoding process; more
/// than 8 did not help).
pub const MAX_AUTO_WORKERS: u32 = 8;
/// Commit one data loader worker takes on Windows: each is a spawned Python that imports PyTorch
/// (measured ~0.9 GB commit for `import torch` alone), plus its prefetched batches (measured
/// ~1.4 GB per spawned worker during an RF-DETR nano run; re-measured 1.43 GB per worker process
/// on a GTX 1070 Ti / i5-8600K box, RF-DETR nano 384, batch 8).
pub const WORKER_COMMIT_BYTES: u64 = 1400 << 20;
/// Commit kept free for the training process itself (model, optimizer, CUDA context, pinned
/// memory) before any worker is counted: measured 8.0 GB private commit for the RF-DETR nano 384,
/// batch 8 trainer process on a GTX 1070 Ti / i5-8600K box (5.5 GB in an earlier, smaller run).
pub const MAIN_COMMIT_RESERVE_BYTES: u64 = 8 << 30;
/// RAM the training process itself keeps in its working set on Windows (measured ~2.6 GB for the
/// same RF-DETR nano 384, batch 8 trainer); the rest of its commit may sit in the paging file.
pub const MAIN_RAM_BYTES: u64 = (26 << 30) / 10;
/// Available RAM kept after the trainer and its workers: below that the measured box paged in
/// 2.8k pages/s with 2 workers (2.06 GB left) and 12k/s with 4 (0.87 GB left, then out of memory).
pub const RAM_RESERVE_BYTES: u64 = 2 << 30;
/// RAM one data loader worker process keeps in its working set on Windows (measured ~0.75 GB per
/// spawned worker, RF-DETR nano 384, batch 8).
pub const WORKER_RAM_BYTES: u64 = (3 << 30) / 4;

/// What [`workers_for`] reads of the host's memory (Windows).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerMemory {
    /// The commit limit and what is free of it now.
    pub commit: Commit,
    /// Bytes the paging files can still grow by ([`crate::system_info::paging_growth`]; 0 for a
    /// fixed paging file, a full disk or a failed read).
    pub growable: u64,
    /// Physical RAM available now (`ullAvailPhys`); None when it was not read (no RAM bound).
    pub ram_available: Option<u64>,
}

/// Worker processes alive at once per `--workers` of `trainer`, read from the pinned packages:
/// - RF-DETR (rfdetr 1.11.2, `training/module_data.py` `train_dataloader` and `val_dataloader`):
///   both loaders get `num_workers` and `persistent_workers` (`train_model.py` sets it), so the
///   validation workers spawned at the end of epoch 1 join the training ones: 2.
/// - Ultralytics (8.4.163, `models/yolo/detect/train.py` `get_dataloader`): the validation
///   loader gets `workers * 2`, and both are `InfiniteDataLoader`s (`data/build.py`) that keep
///   their workers for the whole run: 1 + 2 = 3.
/// - transformers' `Trainer` (5.17.0, `trainer.py` `get_eval_dataloader`): with
///   `dataloader_persistent_workers` the evaluation loader is cached with its workers next to
///   the training one: 2.
pub const fn worker_loaders(trainer: catalog::Trainer) -> u32 {
    match trainer {
        catalog::Trainer::RfDetr | catalog::Trainer::Transformers => 2,
        catalog::Trainer::Ultralytics => 3,
    }
}

/// How many data loader workers a run gets, and why (logged at the start of training).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerChoice {
    /// `--workers` of the trainer (0 = load in the training process).
    pub workers: u32,
    /// What the cores alone allow.
    pub by_cores: u32,
    /// The commit seen when choosing (Windows only).
    pub commit: Option<Commit>,
    /// Bytes the paging files could still grow by then (0 without a commit reading).
    pub growable: u64,
    /// What the commit (free + growable) allows (Windows only).
    pub by_commit: Option<u32>,
    /// Physical RAM available then (Windows only).
    pub ram_available: Option<u64>,
    /// What the available RAM allows (Windows only).
    pub by_ram: Option<u32>,
}

impl WorkerChoice {
    /// The log line: "memory: commit 23.3 GB limit (can grow to 38.3 GB), 5.4 GB free, RAM 7.6 GB
    /// free -> 2 data loader workers (cores allow 5, commit 4, RAM 2)"; without growth no
    /// "(can grow ...)", without a RAM reading no RAM parts.
    pub fn describe(&self) -> String {
        let n = workers_text(self.workers);
        let Some(c) = self.commit else {
            return format!(
                "data loader workers: {} (cores allow {})",
                self.workers, self.by_cores
            );
        };
        let grow = if self.growable > 0 {
            format!(
                " (can grow to {:.1} GB)",
                gib(c.limit.saturating_add(self.growable))
            )
        } else {
            String::new()
        };
        let ram = self
            .ram_available
            .map(|b| format!(", RAM {:.1} GB free", gib(b)))
            .unwrap_or_default();
        let mut bounds = format!("cores allow {}", self.by_cores);
        if let Some(k) = self.by_commit {
            bounds.push_str(&format!(", commit {k}"));
        }
        if let Some(r) = self.by_ram {
            bounds.push_str(&format!(", RAM {r}"));
        }
        format!(
            "memory: commit {:.1} GB limit{grow}, {:.1} GB free{ram} -> {n} ({bounds})",
            gib(c.limit),
            gib(c.available),
        )
    }
}

/// The host memory commit (Windows) of one training run of `family` with `workers`, for the check
/// before its first Python process ([`commit`], in [`job`]): [`MAIN_COMMIT_RESERVE_BYTES`] (the
/// measured trainer process, 8.0 GB) plus, only when `training.workers` forces a count,
/// [`WORKER_COMMIT_BYTES`] per worker per loader ([`worker_loaders`]). Automatic workers add
/// nothing: [`workers_for`] gives a run only the workers the commit holds beyond the trainer's
/// reserve when it starts (0 when none), and the count learned from earlier runs
/// ([`workers::learned`]) is never above that limit, so an automatic run never commits more workers
/// than its own start-time reading holds. Counting them here would refuse a run the limit would
/// shrink to fit. [`commit::COMMIT_SLACK_BYTES`] comes on top in the check.
pub fn trainer_commit_need(family: catalog::TrainFamily, workers: job::Workers) -> commit::Need {
    let trainer = MAIN_COMMIT_RESERVE_BYTES;
    let n = match workers {
        job::Workers::Auto => 0,
        job::Workers::Fixed(n) => n,
    };
    let per = WORKER_COMMIT_BYTES * u64::from(worker_loaders(family.trainer()));
    let extra = per.saturating_mul(u64::from(n));
    let mut detail = format!("the training process {:.1} GB", gib(trainer));
    if extra > 0 {
        detail.push_str(&format!(
            " + {} {:.1} GB (training.workers)",
            workers_text(n),
            gib(extra)
        ));
    }
    commit::Need {
        what: "this training run".into(),
        bytes: trainer.saturating_add(extra),
        detail,
        lighter: (extra > 0).then(|| {
            "let training choose its data loader workers (remove training.workers)".to_string()
        }),
    }
}

/// "1 data loader worker", "3 data loader workers".
pub fn workers_text(n: u32) -> String {
    format!("{n} data loader worker{}", if n == 1 { "" } else { "s" })
}

/// Bytes in GiB, for messages.
pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1u32 << 30)
}

/// Data loader workers on `os` with `cpus` logical cores, `memory` (Windows) and `loaders`
/// ([`worker_loaders`]): none on macOS (measured on an M1: 2 or 4 spawned workers did not speed
/// up RF-DETR nano, which is GPU-bound there, and Ultralytics uses none on MPS;
/// docs/training/train.md "Data loader workers"), else all cores but one, 1..=[`MAX_AUTO_WORKERS`].
///
/// On Windows every worker is a fresh (spawned) Python importing PyTorch, so there also the
/// smaller of
/// - commit: `(free commit + growable paging file - MAIN_COMMIT_RESERVE_BYTES) / (WORKER_COMMIT_BYTES
///   x loaders)`; a fixed paging file runs out of commit long before RAM (WinError 1455), a growable
///   one is grown by Windows on demand;
/// - RAM: `(available RAM - MAIN_RAM_BYTES - RAM_RESERVE_BYTES) / (WORKER_RAM_BYTES x loaders)`;
///   a commit the paging file can back still pages: 4 workers on a 16 GB box left 0.87 GB of RAM,
///   paged in 12k pages/s and ran out of memory, 2 were as fast;
///
/// each down to 0. Elsewhere neither: Linux overcommits and forks its workers (copy-on-write, so
/// the spawned workers' RAM figures do not apply), and macOS uses none.
pub fn workers_for(
    os: &str,
    cpus: usize,
    memory: Option<WorkerMemory>,
    loaders: u32,
) -> WorkerChoice {
    let by_cores = if os == "macos" {
        0
    } else {
        u32::try_from(cpus.saturating_sub(1))
            .unwrap_or(u32::MAX)
            .clamp(1, MAX_AUTO_WORKERS)
    };
    let memory = memory.filter(|_| os == "windows");
    let loaders = u64::from(loaders.max(1));
    let count = |n: u64| u32::try_from(n).unwrap_or(u32::MAX);
    let by_commit = memory.map(|m| {
        let free = m.commit.available.saturating_add(m.growable);
        count(free.saturating_sub(MAIN_COMMIT_RESERVE_BYTES) / (WORKER_COMMIT_BYTES * loaders))
    });
    let ram_available = memory.and_then(|m| m.ram_available);
    let by_ram = ram_available.map(|b| {
        let left = b.saturating_sub(MAIN_RAM_BYTES + RAM_RESERVE_BYTES);
        count(left / (WORKER_RAM_BYTES * loaders))
    });
    let workers = [Some(by_cores), by_commit, by_ram]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(by_cores);
    WorkerChoice {
        workers,
        by_cores,
        commit: memory.map(|m| m.commit),
        growable: memory.map_or(0, |m| m.growable),
        by_commit,
        ram_available,
        by_ram,
    }
}

/// [`workers_for`] on this machine now, for `trainer`: the commit, the available RAM and how far
/// the paging files can grow, read when training starts.
pub fn workers_now(trainer: catalog::Trainer) -> WorkerChoice {
    let cpus = std::thread::available_parallelism().map_or(2, std::num::NonZero::get);
    let memory = crate::system_info::commit().map(|commit| {
        let physical = crate::system_info::physical();
        WorkerMemory {
            commit,
            growable: physical.map_or(0, |p| {
                crate::system_info::paging_growth(commit.limit, p.total)
            }),
            ram_available: physical.map(|p| p.available),
        }
    });
    workers_for(std::env::consts::OS, cpus, memory, worker_loaders(trainer))
}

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
/// (a run that never wrote its dataset) adds nothing. None when the training folder is not
/// available ([`folder_problem`]) or it or a list does not read: a day may then have been trained on
/// unseen ([`crate::collect::labels::heldout::HeldoutPolicy::seen`]).
pub fn seen_days(config: &Config) -> Option<std::collections::BTreeSet<(String, String)>> {
    if let Some(why) = folder_problem(config) {
        tracing::warn!("which days were trained on is not known: {why}");
        return None;
    }
    seen_days_in(&training_dir(config))
}

fn seen_days_in(dir: &Path) -> Option<std::collections::BTreeSet<(String, String)>> {
    let mut days = std::collections::BTreeSet::new();
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some(days),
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
/// `recipes` (one download per weights) on `lane` (None = no GPU, nothing can run).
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
    plan_job_with(config, request, cap, name, &frozen_heldout)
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
        .unwrap_or(&paths.export.models)
        .join(format!("{name}.onnx"));
    if install.exists() {
        bail!("{} exists; choose another model name", install.display());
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

#[cfg(test)]
mod tests;
