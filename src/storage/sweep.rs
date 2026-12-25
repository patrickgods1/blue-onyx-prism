//! The storage sweep: at startup and once a day on the retention thread
//! ([`crate::retention::spawn_sweeper`]), and piece by piece from the Storage card's Clear.
//!
//! What it removes, in order, each shape matched exactly and only when its owner is provably gone:
//! - crash-left temporary files of the atomic writes ([`sweep_temp_files`]: `.<name>.<32 hex>.tmp`
//!   and the old fixed names, at least [`TEMP_MIN_AGE`] old) in [`Settings::temp_dirs`];
//! - hard-link probes (`.bop-link-probe-*`, [`LINK_PROBE_PREFIX`], at least [`TEMP_MIN_AGE`] old)
//!   in [`Settings::link_probe_dirs`];
//! - cache folders unused for [`super::caches::UNUSED_DAYS`] and the CoreML orphans
//!   ([`super::caches`]);
//! - `.<name>.train-staging` folders no running training holds, in the models folder and every
//!   `install_dir` a run record names ([`Settings::staging_dirs`]);
//! - review exports' scratch folders (`.<name>.building-<32 hex>`, `.building-<32 hex>`,
//!   [`is_building_name`]) whose export crashed ([`super::busy`] says so): in
//!   `<training dir>/exports`, in its first-level folders, and wherever a record in
//!   [`EXPORTS_PENDING_DIR`] names one; one with no marker (an older version, or a finished export
//!   whose final move failed and was kept on purpose) is only listed ([`export_scratch`]);
//! - work folders of auto-label, import, overlap and dataset-check jobs that crashed
//!   ([`super::busy`]; a dataset check's fold folders on the dataset's volume too,
//!   [`NEAR_WORK_DIRS`], [`ELSEWHERE_FILE`], and the then empty `<sub>/` and [`NEAR_DATASET_DIR`]
//!   above them), an auto-label's finished proposals written to their frames first
//!   ([`crate::training::autolabel::job::recover_crashed`], the folder kept and the reason logged
//!   when that fails);
//! - download and model-export leftovers ([`crate::resources::manager::sweep_stale`],
//!   [`crate::resources::export::sweep_leftovers`]);
//! - `tools/uv-cache` ([`sweep_uv_cache`]): the wheels a failed, timed-out or cancelled
//!   environment setup downloaded (a finished setup deletes the cache itself), once its newest
//!   top-level entry is [`UV_CACHE_MIN_AGE`] old (an immediate retry resumes from it) and only
//!   while this sweep holds `tools/.model-export.lock` without waiting: every uv run (an export's
//!   and a training setup's) holds that lock, so with it in hand nothing writes the cache;
//! - then `review-queue.jsonl` compaction of the dataset and review folders
//!   ([`crate::collect::layout::compact_review`]).
//!
//! Every removal is logged with its size ([`super::remove_counted`]), and the sweep ends with one
//! summary line.
//!
//! Stopping: [`run`] takes the retention thread's cancel token and checks it between items (each
//! temporary file or probe, the two cache steps, each staging or scratch folder, each crashed work
//! folder, each compaction). An item is never cut in the middle, and one not reached stays for the
//! next sweep: a crashed job's busy claim is dropped unfinished, so its marker stays. Not
//! interruptible inside one item: a large folder's removal, or an auto-label recovery writing its
//! frames ([`crate::training::autolabel::job::recover_crashed`]).
//!
//! Its parts:
//! - `settings`: what a sweep looks at, resolved from the config ([`Settings`]);
//! - `temps`: the leftovers that carry no job's marker: temporary files, hard-link probes, the
//!   cache folders and `tools/uv-cache`;
//! - `scratch`: the staging folders of training runs and the scratch folders of review exports;
//! - `work`: the work folders of the training queue's jobs;
//! - `clear`: the Storage card's Clear actions and the removal of a review export.
//!
//! This file holds the order of the steps ([`run`]) and what a sweep reports ([`Report`]).

mod clear;
mod scratch;
mod settings;
mod temps;
mod work;

pub use clear::{Clear, clear, old_logs, remove_export};
pub use scratch::{
    EXPORTS_PENDING_DIR, ExportScratch, export_scratch, is_building_name, is_staging_name,
    leftover_staging, leftover_staging_all, sweep_export_scratch, sweep_staging,
    write_export_record,
};
pub use settings::Settings;
pub use temps::{
    LINK_PROBE_PREFIX, TEMP_MIN_AGE, UV_CACHE_MIN_AGE, UvCacheKept, is_leftover_temp,
    is_link_probe, remove_uv_cache, sweep_caches, sweep_link_probes, sweep_temp_files,
    sweep_uv_cache,
};
pub use work::{
    CrashedWork, ELSEWHERE_FILE, NEAR_DATASET_DIR, NEAR_WORK_DIRS, WORK_DIRS, WorkKind,
    crashed_all, crashed_work, elsewhere_of, kept_all, kept_work, near_dataset_base, sweep_work,
};

use super::Removed;
use scratch::{export_scratch_until, staging_until};
use std::path::PathBuf;
use std::time::{Duration, SystemTime};
use temps::{link_probes_until, sweep_caches_until, temp_files_until};
use work::work_until;

/// Time between storage sweeps.
pub const INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);

/// What one sweep did.
#[derive(Debug, Default)]
pub struct Report {
    pub removed: Vec<Removed>,
    /// What looked like a leftover (or was to be cleared) and stayed, with why: also what could not
    /// be deleted.
    pub kept: Vec<String>,
    /// Review queues compacted: (folder, lines dropped).
    pub compacted: Vec<(PathBuf, usize)>,
    /// The sweep ended early for a stop; what it did not reach waits for the next one.
    pub stopped: bool,
}

/// The [`Report::kept`] line of `paths`, which could not be deleted; None without any.
fn not_deleted(paths: &[PathBuf]) -> Option<String> {
    let first = paths.first()?.display();
    let what = match paths.len() {
        1 => first.to_string(),
        n => format!("{n} items, such as {first},"),
    };
    Some(format!(
        "{what} could not be deleted (a file may be open in another program); the log says why"
    ))
}

/// One full sweep (see the module docs), ending between two items once `cancel` is cancelled.
pub fn run(s: &Settings, cancel: &tokio_util::sync::CancellationToken) -> Report {
    run_until(s, &|| cancel.is_cancelled())
}

/// [`run`], asking `stop` between two items.
pub fn run_until(s: &Settings, stop: &dyn Fn() -> bool) -> Report {
    let now = SystemTime::now();
    let mut rep = Report::default();
    temp_files_until(s, now, &mut rep.removed, stop);
    if !stop() {
        link_probes_until(s, now, &mut rep.removed, stop);
    }
    if !stop() {
        sweep_caches_until(s, now, &mut rep.removed, stop);
    }
    for dir in s.staging_dirs() {
        if stop() {
            break;
        }
        staging_until(&dir, &mut rep.removed, stop);
    }
    if !stop() {
        export_scratch_until(s, now, &mut rep.removed, stop);
    }
    if !stop() {
        work_until(s, &mut rep, stop);
    }
    if !stop() {
        crate::resources::manager::sweep_stale(s.config(), &mut rep.removed, stop);
    }
    if !stop() {
        crate::resources::export::sweep_leftovers(s.config(), &mut rep.removed, stop);
    }
    if !stop() {
        sweep_uv_cache(s, now, &mut rep.removed);
    }
    for dir in s.dataset_dirs() {
        if stop() {
            break;
        }
        match crate::collect::layout::compact_review(&dir) {
            Ok(Some(c)) if c.dropped() > 0 => {
                tracing::info!(
                    "storage: review queue of {} compacted: {} duplicate and {} gone frame line(s) \
                     dropped, {} kept",
                    dir.display(),
                    c.duplicates,
                    c.gone,
                    c.kept
                );
                rep.compacted.push((dir, c.dropped()));
            }
            Ok(_) => {}
            Err(e) => tracing::warn!(
                "storage: compacting the review queue of {}: {e:#}; it is tried again tomorrow",
                dir.display()
            ),
        }
    }
    rep.stopped = stop();
    let freed = super::total(&rep.removed);
    if !rep.removed.is_empty() || !rep.kept.is_empty() || rep.stopped {
        tracing::info!(
            "storage sweep: {} item(s) removed, {} freed{}{}",
            rep.removed.len(),
            crate::resources::catalog::format_size(freed),
            if rep.kept.is_empty() {
                String::new()
            } else {
                format!("; kept: {}", rep.kept.join("; "))
            },
            if rep.stopped {
                "; stopped early because the service is stopping, the next sweep goes on"
            } else {
                ""
            }
        );
    }
    rep
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
