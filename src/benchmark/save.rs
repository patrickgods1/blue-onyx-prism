//! Saving a run's finished models: the one path of the command line (`benchmark`, one save of the
//! whole run) and the service (one save per finished model, BM-11).
//!
//! [`save`] does everything a save is, under the results lock ([`super::results_io`]): it loads
//! the results to merge into, writes the "Your cameras" labels snapshot (the run's first save),
//! merges, stamps and regrades, puts into the history what the save would leave nowhere
//! ([`super::history::keep_replaced`]), writes `benchmark.json`, then records the models in the
//! history and saves their predictions. The callers keep the merge rule, the logs and the texts.
//!
//! No save takes away the only saved result of a model: it is in the history before
//! `benchmark.json` is replaced. When the history cannot take it, the whole file is copied aside
//! first, and when that fails too, nothing is saved.

use anyhow::{Context, Result};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use super::cameras::snapshot::SnapshotId;
use super::eval::Goal;
use super::grade::{AccuracyMetric, Weights};
use super::history::{self, HistoryEntry};
use super::images::{CamerasLoaded, ImageSet};
use super::results_io::{self, Holder};
use super::{BenchmarkResults, ModelResult};

/// What one save writes, and where.
pub(crate) struct Save<'a> {
    /// `benchmark.json`; the other files are beside it.
    pub path: &'a Path,
    /// The finished models of this save, which still hold their evaluation predictions, with the
    /// hardware, the runtimes and the image sets of the run.
    pub results: BenchmarkResults,
    /// The run's image sets.
    pub sets: &'a [ImageSet],
    /// What the run kept of "Your cameras" for its snapshot.
    pub cameras: Option<&'a CamerasLoaded>,
    /// The goal in force: the history records its metric.
    pub goal: &'a Goal,
    /// What every saved model is graded on.
    pub metric: AccuracyMetric,
    pub weights: Weights,
    /// The run's cancel flag, which shortens the wait for another process
    /// ([`results_io::lock_for_run`]); None: a save that comes after a cancel waits like any other.
    pub cancelled: Option<&'a AtomicBool>,
}

/// The labels snapshot of a run, which its first save writes and every save stamps into the
/// results.
#[derive(Debug, Default)]
pub(crate) struct RunSnapshot {
    written: bool,
    id: Option<SnapshotId>,
}

/// What [`save`] did.
#[derive(Debug)]
pub(crate) struct Saved {
    /// The results as saved (with this run's evaluation predictions, which are not serialized).
    pub merged: BenchmarkResults,
    /// The merge dropped the earlier results ([`BenchmarkResults::merge_warning`]).
    pub merge_warning: Option<String>,
    /// What else the person who runs the benchmark should know; all logged.
    pub warnings: Vec<String>,
    pub took: Took,
}

/// How long the parts of a [`save`] took.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Took {
    /// Waiting for the lock, reading, and the snapshot.
    pub load: Duration,
    pub merge: Duration,
    /// `benchmark.json`, with [`history::keep_replaced`].
    pub write: Duration,
    pub history: Duration,
    pub preds: Duration,
}

impl Took {
    pub fn total(&self) -> Duration {
        self.load + self.merge + self.write + self.history + self.preds
    }
}

/// Save `run` (see the module doc). `merge` folds its results into those of the file. A failed
/// history or predictions write is only a warning.
pub(crate) fn save(
    run: Save<'_>,
    snapshot: &mut RunSnapshot,
    merge: impl FnOnce(Option<BenchmarkResults>, BenchmarkResults) -> BenchmarkResults,
) -> Result<Saved> {
    let path = run.path;
    let mut took = Took::default();
    let mut t = Instant::now();
    let mut lap = || std::mem::replace(&mut t, Instant::now()).elapsed();
    // One load-modify-save of the results and the files saved with them at a time, in this
    // process and against another one.
    let _held = match run.cancelled {
        Some(c) => results_io::lock_for_run(path, c)?,
        None => results_io::lock(path, Holder::Writer)?,
    };
    let (prev, mut warnings) = BenchmarkResults::load_for_merge(path)?;
    if !snapshot.written {
        // The labels Your cameras is scored against, before the results that leave them out;
        // with the frames the kept runs of `prev` still score.
        snapshot.id = super::cameras::write_snapshot(path, run.sets, run.cameras, prev.as_ref())?;
        snapshot.written = true;
    }
    took.load = lap();

    let merge_warning = BenchmarkResults::merge_warning(prev.as_ref(), &run.results);
    let names: Vec<String> = run.results.models.iter().map(|m| m.model.clone()).collect();
    let seeds = prev.as_ref().map(history::seed_entries).unwrap_or_default();
    let mut merged = merge(prev, run.results);
    if let Some(id) = &snapshot.id {
        super::cameras::snapshot::stamp(&mut merged, id);
    }
    // Models kept from earlier runs are graded like this run's.
    merged.regrade(run.metric, run.weights);
    took.merge = lap();

    warnings.extend(replace(path, &seeds, &merged)?);
    took.write = lap();

    let goal = Some((run.goal, run.weights));
    warnings.extend(history::record(path, &seeds, &merged, &names, goal));
    took.history = lap();

    // This save's models in `merged` still have their evaluation predictions.
    let new: Vec<&ModelResult> = names.iter().filter_map(|n| merged.find(n)).collect();
    warnings.extend(super::search::save_beside(path, &merged, &new));
    took.preds = lap();
    Ok(Saved {
        merged,
        merge_warning,
        warnings,
        took,
    })
}

/// Write `merged` over the results file `path`, whose results `seeds` are of, once what that takes
/// away is somewhere else.
fn replace(path: &Path, seeds: &[HistoryEntry], merged: &BenchmarkResults) -> Result<Vec<String>> {
    let warnings = keep_replaced(path, seeds, merged)?;
    merged.save(path)?;
    Ok(warnings)
}

/// [`history::keep_replaced`]; when the history cannot take the results at risk, a copy of the
/// whole results file ([`crate::json_aside`]) keeps them. An error means that neither worked and
/// the file must not be replaced.
fn keep_replaced(
    path: &Path,
    seeds: &[HistoryEntry],
    merged: &BenchmarkResults,
) -> Result<Vec<String>> {
    let e = match history::keep_replaced(path, seeds, merged) {
        Ok(warnings) => return Ok(warnings),
        Err(e) => e,
    };
    let (copy, _) =
        crate::json_aside::copy_aside(path, super::report::ASIDE_TAG).with_context(|| {
            format!(
                "not overwriting {}: this run replaces earlier results that are not in History, \
                 they could not be added to it ({e:#}), and the file could not be copied aside \
                 either; check the disk and the permissions of its folder",
                path.display()
            )
        })?;
    let w = format!(
        "This run replaces earlier results that are not in History, and they could not be added \
         to it ({e:#}). They are kept in {}, a copy of the results file.",
        copy.display()
    );
    tracing::warn!("{w}");
    Ok(vec![w])
}

#[cfg(test)]
mod tests;
