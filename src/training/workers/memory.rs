//! How many data loader workers a run gets from the cores and the memory of the host: the measured
//! sizes, [`workers_for`] (pure) and [`workers_now`] (this machine, when training starts), and the
//! commit a run needs before it starts ([`trainer_commit_need`]). Callers use the names of
//! [`crate::training`], which re-exports them. What earlier runs teach is [`super::learned`].

use crate::backend::memory::Commit;
use crate::resources::catalog;
use crate::training::{commit, job};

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
/// ([`super::learned`]) is never above that limit, so an automatic run never commits more workers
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
