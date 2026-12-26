//! Whether a failed training attempt restarts, and how ([`next_attempt`], pure): the out-of-memory
//! rules of a run (docs/ARCHITECTURE.md "Protection"). Out of system memory (commit): the next
//! attempt has half the data loader workers and the same batch (the worker count does not change
//! the result), at most [`OOM_RETRIES`] times and while there are workers to halve. Out of GPU
//! memory: half the batch (down to 1), at most [`OOM_RETRIES`] times and only before
//! [`OOM_RETRY_EPOCHS`] finished epochs (later, the batch had fitted). Neither restarts a run whose
//! checkpoints are worth more than a restart ([`super::keeps_checkpoints`]) or one that was
//! cancelled. A system memory failure is judged first: a run out of both restarts with fewer
//! workers.

use super::{OOM_RETRIES, OOM_RETRY_EPOCHS};

/// Where the attempts of a run stand: what the next one runs with, and the restarts so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Tries {
    pub batch: u32,
    pub workers: u32,
    /// Restarts for running out of GPU memory.
    pub gpu_retries: u32,
    /// Restarts for running out of system memory.
    pub host_retries: u32,
}

/// How an attempt ended, as far as restarting goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Ended {
    /// Its output names an out-of-system-memory failure ([`super::host_out_of_memory_line`]).
    pub host_oom: bool,
    /// Its output names an out-of-GPU-memory failure ([`super::out_of_memory_line`]).
    pub gpu_oom: bool,
    pub cancelled: bool,
    /// Its checkpoints are kept rather than restarted over ([`super::keeps_checkpoints`]).
    pub keep: bool,
    /// Epochs it finished.
    pub epochs: usize,
}

/// A restart of a failed attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Retry {
    /// Out of system memory: `from` workers become `to`, the batch stays.
    FewerWorkers { from: u32, to: u32 },
    /// Out of GPU memory: the batch `from` becomes `to`.
    SmallerBatch { from: u32, to: u32 },
}

/// The restart after an attempt that ended as `end` with `at`, or None (the run fails).
pub(super) fn next_attempt(end: &Ended, at: &Tries) -> Option<Retry> {
    if end.host_oom
        && !end.cancelled
        && !end.keep
        && at.host_retries < OOM_RETRIES
        && at.workers > 0
    {
        Some(Retry::FewerWorkers {
            from: at.workers,
            to: at.workers / 2,
        })
    } else if end.gpu_oom
        && !end.cancelled
        && at.gpu_retries < OOM_RETRIES
        && !end.keep
        && at.batch > 1
        && end.epochs < OOM_RETRY_EPOCHS
    {
        Some(Retry::SmallerBatch {
            from: at.batch,
            to: (at.batch / 2).max(1),
        })
    } else {
        None
    }
}

impl Retry {
    /// The run log's, the report's and the progress note's sentence.
    pub fn message(&self) -> String {
        match *self {
            Retry::FewerWorkers { from, to } => format!(
                "out of system memory with {}, retrying with {to}",
                super::super::workers_text(from)
            ),
            Retry::SmallerBatch { from, to } => {
                format!("out of GPU memory at batch {from}, retrying with batch {to}")
            }
        }
    }

    /// The batch the restart trains at, when it changes ([`super::TrainReport::Batch`]).
    pub fn new_batch(&self) -> Option<u32> {
        match *self {
            Retry::FewerWorkers { .. } => None,
            Retry::SmallerBatch { to, .. } => Some(to),
        }
    }

    /// `at` after this restart.
    pub fn next(&self, at: Tries) -> Tries {
        match *self {
            Retry::FewerWorkers { to, .. } => Tries {
                workers: to,
                host_retries: at.host_retries + 1,
                ..at
            },
            Retry::SmallerBatch { to, .. } => Tries {
                batch: to,
                gpu_retries: at.gpu_retries + 1,
                ..at
            },
        }
    }
}

#[cfg(test)]
mod tests;
