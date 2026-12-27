//! Saving a run's finished models: the one path of the command line (`benchmark`, one save of the
//! whole run) and the service (one save per finished model, BM-11).
//!
//! [`save`] does everything a save is, under the results lock ([`super::results_io`]): it loads
//! the results to merge into, merges, puts into the history what the save would leave nowhere
//! ([`super::history::keep_replaced`]), writes the "Your cameras" labels snapshot (the run's first
//! save), stamps and regrades, writes `benchmark.json`, then records the models in the history and
//! saves their predictions. The callers keep the merge rule, the logs and the texts.
//!
//! No save takes away the only saved result of a model: it is in the history before
//! `benchmark.json` is replaced. When the history cannot take it, the whole file is copied aside
//! first (once per run while that copy holds what is at risk), and when that fails too, nothing is
//! saved: neither the results nor the labels snapshot.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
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

/// What the saves of one run share.
#[derive(Debug, Default)]
pub(crate) struct SaveState {
    /// The labels snapshot is written: by the first save; every save stamps it into the results.
    snapshot_written: bool,
    snapshot: Option<SnapshotId>,
    /// The copy made of the results file because the history could not take what a save replaced.
    copy: Option<Copied>,
}

/// A copy of the results file, and the runs in it (model, run id).
#[derive(Debug)]
struct Copied {
    file: PathBuf,
    runs: Vec<(String, String)>,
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
    /// This run's predictions are stored too; if not, the file holds those of earlier runs at most.
    pub preds_saved: bool,
    pub took: Took,
}

/// How long the parts of a [`save`] took.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Took {
    /// Waiting for the lock, and reading.
    pub load: Duration,
    pub merge: Duration,
    /// `benchmark.json`, with [`history::keep_replaced`] and the labels snapshot before it.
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
    state: &mut SaveState,
    merge: impl FnOnce(Option<BenchmarkResults>, BenchmarkResults) -> BenchmarkResults,
) -> Result<Saved> {
    save_with(run, state, merge, &|path| {
        crate::json_aside::copy_aside(path, super::report::ASIDE_TAG).map(|(copy, _)| copy)
    })
}

/// [`save`] with the copy of the results file given (tests make it fail, as a full disk does).
fn save_with(
    run: Save<'_>,
    state: &mut SaveState,
    merge: impl FnOnce(Option<BenchmarkResults>, BenchmarkResults) -> BenchmarkResults,
    copy: &dyn Fn(&Path) -> std::io::Result<PathBuf>,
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
    took.load = lap();

    let merge_warning = BenchmarkResults::merge_warning(prev.as_ref(), &run.results);
    let names: Vec<String> = run.results.models.iter().map(|m| m.model.clone()).collect();
    let seeds = prev.as_ref().map(history::seed_entries).unwrap_or_default();
    // The snapshot below keeps the frames the kept runs of `prev` still score.
    let before = (!state.snapshot_written && run.cameras.is_some())
        .then(|| prev.clone())
        .flatten();
    let mut merged = merge(prev, run.results);
    took.merge = lap();

    // Before anything is written: this can refuse the save.
    warnings.extend(keep_replaced(path, &seeds, &merged, &mut state.copy, copy)?);
    if !state.snapshot_written {
        // The labels Your cameras is scored against, before the results that leave them out.
        state.snapshot =
            super::cameras::write_snapshot(path, run.sets, run.cameras, before.as_ref())?;
        state.snapshot_written = true;
    }
    if let Some(id) = &state.snapshot {
        super::cameras::snapshot::stamp(&mut merged, id);
    }
    // Models kept from earlier runs are graded like this run's.
    merged.regrade(run.metric, run.weights);
    merged.save(path)?;
    took.write = lap();

    let goal = Some((run.goal, run.weights));
    warnings.extend(history::record(path, &seeds, &merged, &names, goal));
    took.history = lap();

    // This save's models in `merged` still have their evaluation predictions.
    let new: Vec<&ModelResult> = names.iter().filter_map(|n| merged.find(n)).collect();
    let preds = super::search::save_beside(path, &merged, &new);
    warnings.extend(preds.warnings);
    took.preds = lap();
    Ok(Saved {
        merged,
        merge_warning,
        warnings,
        preds_saved: preds.saved,
        took,
    })
}

/// [`history::keep_replaced`]; when the history cannot take the results at risk, a copy of the
/// whole results file ([`crate::json_aside`]) keeps them, unless `copied`, the run's copy, holds
/// them already. An error means that neither worked and the file must not be replaced.
fn keep_replaced(
    path: &Path,
    seeds: &[HistoryEntry],
    merged: &BenchmarkResults,
    copied: &mut Option<Copied>,
    copy: &dyn Fn(&Path) -> std::io::Result<PathBuf>,
) -> Result<Vec<String>> {
    let not = match history::keep_replaced(path, seeds, merged) {
        Ok(warnings) => return Ok(warnings),
        Err(not) => not,
    };
    if let Some(c) = copied
        && c.file.is_file()
        && not.at_risk.iter().all(|r| c.runs.contains(r))
    {
        return Ok(Vec::new());
    }
    let what = if not.read {
        "This run replaces earlier results that are not in History, and they could not be added \
         to it"
    } else {
        "This run replaces earlier results. History could not be read, so they may not be in it"
    };
    let what = format!("{what} ({:#}).", not.error);
    let file = copy(path).with_context(|| {
        format!(
            "not overwriting {}. {what} The file could not be copied aside either; check the \
             disk and the permissions of its folder",
            path.display()
        )
    })?;
    let w = format!(
        "{what} The earlier results are kept in {}, a copy of the results file.",
        file.display()
    );
    tracing::warn!("{w}");
    let runs = seeds
        .iter()
        .map(|s| (s.model.clone(), s.run_id.clone()))
        .collect();
    *copied = Some(Copied { file, runs });
    Ok(vec![w])
}

#[cfg(test)]
mod tests;
