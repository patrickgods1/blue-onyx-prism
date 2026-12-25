//! The Jobs tab's row of a training run ([`run_row`], shown by [`super::super::history`]), and what
//! rows of the Jobs and Models tabs share: the run's files on disk ([`RunFiles`]) and its dataset's
//! warnings ([`warnings_of`]).

use super::super::history::{Outcome, outcome};
use crate::resources::catalog;
use crate::training::ledger::Offers;
use crate::training::retry;
use crate::training::service::{RunRecord, RunState};

pub(in crate::server::train::runs) struct RunRow {
    pub(in crate::server::train::runs) id: String,
    pub(in crate::server::train::runs) name: String,
    pub(in crate::server::train::runs) model: String,
    pub(in crate::server::train::runs) state: &'static str,
    pub(in crate::server::train::runs) busy: bool,
    /// Finish now applies: running (or paused) in its training stage, not stopped yet.
    pub(in crate::server::train::runs) can_finish: bool,
    /// The Stop now / Continue notice while the run trains past an early-stop point (validation
    /// still improving); empty otherwise.
    pub(in crate::server::train::runs) extend: String,
    /// The epoch Stop now keeps, and the point's extension number (Continue dismisses it).
    pub(in crate::server::train::runs) extend_keep: u32,
    pub(in crate::server::train::runs) extend_no: u32,
    pub(in crate::server::train::runs) percent: u8,
    pub(in crate::server::train::runs) describe: String,
    /// A finished run's line and More (empty while busy).
    pub(in crate::server::train::runs) outcome: Outcome,
    pub(in crate::server::train::runs) dataset: String,
    /// The dataset's warnings, shown on the row.
    pub(in crate::server::train::runs) warnings: Vec<String>,
    /// A failed run with a checkpoint the training ledger knows ([`Offers::retry`]): the Retry
    /// export button.
    pub(in crate::server::train::runs) can_retry: bool,
    /// What the retry exports when training did not end, else empty.
    pub(in crate::server::train::runs) retry_note: String,
    pub(in crate::server::train::runs) files: RunFiles,
    /// Remove and delete files' confirmation ([`RunFiles::confirm`]).
    pub(in crate::server::train::runs) confirm: String,
    /// It ended with its model made: its row links to the Models tab.
    pub(in crate::server::train::runs) done: bool,
    /// Its charts' row shows: the run is busy or wrote a history (`history.jsonl`).
    pub(in crate::server::train::runs) charts: bool,
    pub(in crate::server::train::runs) log_tail: String,
}

/// What a finished run leaves on disk.
pub(in crate::server::train::runs) struct RunFiles {
    /// "1.2 GB" (bytes deleting the folder frees), empty when there is nothing.
    pub(in crate::server::train::runs) size: String,
    /// "1.2 GB on disk, 900 MB of it checkpoints", empty when there is nothing.
    pub(in crate::server::train::runs) text: String,
}

impl RunFiles {
    /// Nothing to show (not measured).
    fn none() -> Self {
        Self {
            size: String::new(),
            text: String::new(),
        }
    }

    /// The files of `r`; nothing is measured while it is busy.
    pub(super) fn of(r: &RunRecord) -> Self {
        let total = if r.state.is_busy() {
            0
        } else {
            retry::disk_use(&r.run_dir)
        };
        if total == 0 {
            return Self::none();
        }
        let size = catalog::format_size(total);
        let work = retry::disk_use(&retry::work_dir(&r.run_dir));
        let text = if work > 0 {
            format!(
                "Run files: {size} on disk, {} of it checkpoints",
                catalog::format_size(work)
            )
        } else {
            format!("Run files: {size} on disk")
        };
        Self { size, text }
    }

    /// The Remove button's confirmation. The installed model is not in the run's folder.
    pub(super) fn confirm(&self, r: &RunRecord) -> String {
        let model = if r.output.is_some() {
            " The installed model stays, but its held-out frames go, so it can no longer be \
             benchmarked on them."
        } else {
            ""
        };
        format!(
            "Delete the files of run {} ({}) from this machine?{model}",
            r.name, self.size
        )
    }
}

/// Finish now applies to `r`: running or paused in its training stage, not stopped and not
/// exporting yet ([`TrainingService::finish`] checks the same).
fn can_finish(r: &RunRecord) -> bool {
    r.state.is_active()
        && !r.retrying
        && r.stage == Some(crate::training::job::TrainStage::Train)
        && r.progress
            .as_ref()
            .is_none_or(|p| p.stopped.is_none() && p.phase.is_none())
}

/// The Stop now / Continue notice of `r`: while it can still finish and trains past an
/// early-stop point.
fn extension(r: &RunRecord) -> Option<&crate::training::progress::ExtensionNotice> {
    if !can_finish(r) {
        return None;
    }
    r.progress.as_ref()?.extension.as_ref()
}

/// The dataset's warnings of `r` (none without a dataset report).
pub(super) fn warnings_of(r: &RunRecord) -> Vec<String> {
    r.dataset
        .as_ref()
        .map_or_else(Vec::new, |d| d.warnings.clone())
}

/// The Jobs tab's row of run `r` ([`super::super::history`]); `offers`: the training ledger, which
/// decides on the Retry export button.
pub(in crate::server::train::runs) fn run_row(r: &RunRecord, offers: &Offers) -> RunRow {
    let can_retry = offers.retry(r);
    // Measured only where deleting the files is the row's question: a failed or cancelled run
    // (a finished model's files are the Models tab's). The history lists up to 100 finished
    // runs, and each measure walks the run's folder.
    let files = if matches!(r.state, RunState::Failed | RunState::Cancelled) {
        RunFiles::of(r)
    } else {
        RunFiles::none()
    };
    RunRow {
        warnings: warnings_of(r),
        can_retry,
        retry_note: if can_retry {
            retry::partial_note(r)
        } else {
            String::new()
        },
        // A model was made: the Models tab has its row (`#run-<id>`).
        done: r.state == RunState::Done && r.output.is_some(),
        confirm: files.confirm(r),
        // A queued run has nothing to draw yet; one that runs, or wrote a history, has.
        charts: matches!(r.state, RunState::Running | RunState::Paused)
            || r.run_dir
                .join(crate::training::service::history::HISTORY_FILE)
                .is_file(),
        files,
        id: r.id.clone(),
        name: r.name.clone(),
        model: r.request.recipe.label(),
        state: r.state.as_str(),
        busy: r.state.is_busy(),
        can_finish: can_finish(r),
        extend: extension(r).map_or_else(String::new, |n| n.text.clone()),
        extend_keep: extension(r).map_or(0, |n| n.keep_epoch),
        extend_no: extension(r).map_or(0, |n| n.extension),
        percent: r.percent,
        describe: r.describe(),
        outcome: match (r.state, &r.output) {
            (s, _) if s.is_busy() => Outcome::default(),
            (RunState::Failed, _) => outcome(
                RunState::Failed,
                r.stage.map(crate::training::job::TrainStage::label),
                r.error.as_deref().unwrap_or("unknown error"),
            ),
            (RunState::Done, Some(o)) => Outcome {
                head: format!("Made {}.", o.name),
                more: o.onnx.display().to_string(),
            },
            (s, _) => outcome(s, None, &r.describe()),
        },
        dataset: r.dataset.as_ref().map_or_else(String::new, |d| {
            let mut t = format!(
                "{} train / {} val / {} held out",
                d.train_images, d.valid_images, d.heldout_images
            );
            if let Some(b) = &d.balance_summary {
                t.push_str(&format!(" \u{b7} balanced: {b}"));
            }
            t
        }),
        log_tail: r
            .log
            .iter()
            .rev()
            .take(6)
            .rev()
            .cloned()
            .collect::<Vec<_>>()
            .join("\n"),
    }
}
