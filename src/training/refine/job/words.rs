//! The words of a check: its messages by whose pass they are about ([`Who`]), the parts of its
//! summary ([`Finished`], [`looked_text`]), and a fold's training run as the check shows it
//! ([`fold_stage_text`]).

use super::super::report::RefineReport;
use super::super::tighten;
use super::RefineResult;
use crate::training::job::TrainStage;
use std::path::PathBuf;
use std::time::Instant;

/// The start of the sentence a failed training run adds to its message about its kept checkpoint
/// and `train retry-export <id>` (`job::kept_note`). A fold has no run record to retry: the job
/// drops that sentence and says what to do instead.
const KEPT_NOTE: &str = ". Its best checkpoint is kept (";

/// Whose pass wrote a set of suggestions, as the check's messages name it.
#[derive(Debug, Clone, Copy)]
pub(super) enum Who<'a> {
    /// Fold `n` of `k` of the full check.
    Fold { n: usize, k: usize },
    /// A quick check's model, by name.
    Model(&'a str),
}

impl Who<'_> {
    /// The warning for `missing` frames the model gave no result.
    pub(super) fn missing(self, missing: usize) -> String {
        match self {
            Who::Fold { n, k } => format!(
                "fold {n} of {k}: {missing} frame(s) got no result from the fold model (the image \
                 is gone or cannot be read); they were not checked"
            ),
            Who::Model(name) => format!(
                "{missing} frame(s) got no result from {name} (the image is gone or cannot be \
                 read); they were not checked"
            ),
        }
    }

    /// The error when none of the pass's `frames` got a result.
    pub(super) fn none_read(self, frames: usize) -> String {
        match self {
            Who::Fold { n, k } => format!(
                "fold {n} of {k}: the fold model gave no result for any of its {frames} frame(s) (no \
                 image could be read); nothing of this fold was saved"
            ),
            Who::Model(name) => format!(
                "{name} gave no result for any of the {frames} frame(s) (no image could be read); \
                 nothing was saved"
            ),
        }
    }

    /// The error when the folder under review went during the pass (`why`:
    /// [`crate::collect::config::CollectConfig::review_folder_problem`]), after `written` frames got
    /// their suggestions.
    pub(super) fn folder_gone(self, why: &str, written: usize) -> String {
        let prefix = match self {
            Who::Fold { n, k } => format!("fold {n} of {k}: "),
            Who::Model(_) => String::new(),
        };
        let saved = if written > 0 {
            format!(" The suggestions of {written} frame(s) were written before it went.")
        } else {
            String::new()
        };
        format!("{prefix}{why}{saved}")
    }

    /// The error when none of the `attempted` frames could be written (`why`: the first failure).
    pub(super) fn none_written(self, attempted: usize, why: &str) -> String {
        match self {
            Who::Fold { n, k } => format!(
                "fold {n} of {k}: none of its {attempted} frames could be written ({why}); nothing \
                 of this fold was saved"
            ),
            Who::Model(name) => format!(
                "none of the {attempted} frames {name} checked could be written ({why}); nothing \
                 was saved"
            ),
        }
    }

    /// The warning when the pass's loose labels could not be kept for the closer look (`e`).
    pub(super) fn not_kept(self, e: &anyhow::Error) -> String {
        let prefix = match self {
            Who::Fold { n, k } => format!("fold {n} of {k}: "),
            Who::Model(_) => String::new(),
        };
        format!(
            "{prefix}its loose labels could not be kept for the closer look ({e:#}); they get no \
             better-fitting box in this check"
        )
    }
}

/// A check's report once written ([`super::RefineJob::finish_report`]): the report, where it went
/// (None when it could not be written), the first frames written.
pub(super) struct Finished {
    pub(super) rep: RefineReport,
    pub(super) report_path: Option<PathBuf>,
    pub(super) sample: Vec<String>,
}

impl Finished {
    /// The summary's parts on the suggestions found: the missing boxes at static spots, and the
    /// better-fitting boxes when the check took a closer look (`look`).
    pub(super) fn found_parts(&self, look: bool) -> (String, String) {
        let n = crate::training::text::thousands;
        let at_spots = if self.rep.adds_at_spots > 0 {
            format!(" ({} at static spots)", n(self.rep.adds_at_spots))
        } else {
            String::new()
        };
        let better = if look {
            format!(
                ", {} better-fitting boxes for loose labels",
                n(self.rep.found.tighten)
            )
        } else {
            String::new()
        };
        (at_spots, better)
    }

    /// The summary's end: where the report is, and how many warnings it has.
    pub(super) fn summary_end(&self) -> String {
        let mut out = String::new();
        if let Some(p) = &self.report_path {
            out.push_str(&format!("; report: {}", p.display()));
        }
        if !self.rep.warnings.is_empty() {
            out.push_str(&format!("; {} warnings", self.rep.warnings.len()));
        }
        // Kept out of `warnings` (the report's `left_out.unreadable_files` names them).
        let unreadable = self.rep.left_out.unreadable;
        if unreadable > 0 {
            out.push_str(&format!(
                "; {unreadable} label {} could not be read",
                if unreadable == 1 { "file" } else { "files" }
            ));
        }
        out
    }

    /// The task's result, `started` being when the check began (seconds to a tenth).
    pub(super) fn result(self, started: Instant) -> RefineResult {
        RefineResult {
            report: self.rep,
            report_path: self.report_path,
            sample: self.sample,
            seconds: (started.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        }
    }
}

/// What a fold calls the end of its training run: the model files go into the fold's folder.
pub(super) const FOLD_MODEL: &str = "preparing the fold model";

/// What the closer look did after a failed fold (`zoom`: how it ended, None when it did not run;
/// `rep`: its counts), for the task's error: empty without a look.
pub(super) fn look_after_failed_fold(
    zoom: Option<&tighten::ZoomEnd>,
    rep: &RefineReport,
) -> String {
    let n = crate::training::text::thousands;
    match zoom {
        None => String::new(),
        Some(z) if z.failed.is_some() => format!(
            ", and the closer look at their loose labels then failed (see the report's \
             warnings){}",
            if rep.found.tighten > 0 {
                format!(
                    " after saving {} better-fitting boxes",
                    n(rep.found.tighten)
                )
            } else {
                String::new()
            }
        ),
        Some(z) => format!(
            ", and the closer look at their loose labels {} {} of {} and saved {} better-fitting \
             boxes",
            if z.cancelled {
                "was stopped by Cancel after"
            } else {
                "then answered"
            },
            n(rep.zoomed),
            n(rep.tighten_candidates),
            n(rep.found.tighten)
        ),
    }
}

/// What a fold's training run shows of its stage `stage` at `percent` with `detail` (None:
/// nothing). A fold model is never added to the config nor benchmarked
/// ([`crate::training::job::NoHooks`] does neither), so those two stages are not shown at all, and
/// the install is [`FOLD_MODEL`] without the fold folder's path. Ordinary training runs keep
/// [`TrainStage::label`]; only this adapter rewords.
pub(super) fn fold_stage_text(stage: TrainStage, percent: u8, detail: &str) -> Option<String> {
    match stage {
        TrainStage::Register | TrainStage::Benchmark => None,
        TrainStage::Install if percent >= 100 => Some(format!("{FOLD_MODEL}: done")),
        TrainStage::Install => Some(format!("{FOLD_MODEL}: {detail}")),
        s => Some(format!("{}: {detail}", s.label())),
    }
}

/// What a fold's failure message names as the stage that failed ([`fold_stage_text`]'s words).
pub(super) fn fold_stage_label(stage: TrainStage) -> &'static str {
    match stage {
        TrainStage::Install | TrainStage::Register | TrainStage::Benchmark => FOLD_MODEL,
        s => s.label(),
    }
}

/// The training run's failure message without its retry advice ([`KEPT_NOTE`]).
pub(super) fn without_kept_note(message: &str) -> &str {
    message.find(KEPT_NOTE).map_or(message, |at| &message[..at])
}

/// The summary's part on the closer look (`zoom`: how it ended, None when it did not run).
pub(super) fn looked_text(zoom: Option<&tighten::ZoomEnd>, rep: &RefineReport) -> String {
    let n = crate::training::text::thousands;
    match zoom {
        Some(z) if z.failed.is_some() => {
            "; the closer look at them failed (see the warnings), the other suggestions were saved"
                .to_string()
        }
        Some(_) => format!(
            ", {} of {} sent to a closer look answered{}",
            n(rep.zoomed),
            n(rep.tighten_candidates),
            if rep.tighten_left_out > 0 {
                format!(
                    " ({} more not sent: over the closer look's limit of {})",
                    n(rep.tighten_left_out),
                    n(tighten::MAX_TIGHTEN_CANDIDATES)
                )
            } else {
                String::new()
            }
        ),
        None => String::new(),
    }
}
