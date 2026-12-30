//! The one suggested next action of the Train area's strip: what it is decided from ([`Summary`], which
//! is also the answer of `GET /v1/train/summary`), the pure rule ([`next_step`]) and the counts from
//! which a step is worth suggesting.

use super::{AUTOLABEL, BENCHMARK, COLLECT, DATASET, IMPORT, JOBS, MODELS, REFINE, REVIEW, TRAIN};
use serde::Serialize;

/// Reviewed frames that make a first export (and later ones) worth suggesting.
pub(super) const ENOUGH_TO_EXPORT: u64 = 50;

/// Frames no auto-label run has seen before Auto-label is suggested: a few new frames from the
/// collector should not send the owner back there.
pub(super) const ENOUGH_TO_AUTOLABEL: u64 = 20;

/// Unreviewed night and IR frames the labelers never looked at before a run is suggested ahead of an
/// export ([`autolabel_gap`]): one default run's worth (`autolabel::DEFAULT_LIMIT`, 200 frames). The
/// camera's model misses most at night, and only a labeler's box can bring such a frame up in the
/// Review queue, so this many frames left unlabelled is where recall is lost; fewer is not worth
/// putting ahead of an export of frames already reviewed.
pub(crate) const ENOUGH_NIGHT_TO_AUTOLABEL: u64 = 200;

/// Unreviewed frames that arrived since the last auto-label run (the time in their name after its
/// start) and the labelers never looked at, before a run is suggested ahead of an export: one
/// default run's worth, as [`ENOUGH_NIGHT_TO_AUTOLABEL`]. Imported footage named by its capture time
/// counts as arrived then. The labelers' marker alone counts ([`AutoGap`]).
pub(crate) const ENOUGH_NEW_TO_AUTOLABEL: u64 = 200;

/// Where a job is: working, paused or waiting for its turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum JobState {
    Running,
    Paused,
    Queued,
}

impl JobState {
    /// "running", "paused", "queued".
    const fn word(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Paused => "paused",
            Self::Queued => "queued",
        }
    }
}

/// A job on the queue, as the strip words it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct Job {
    /// The run's or task's id: its row on the Jobs tab is `#job-<id>`.
    pub(crate) id: String,
    /// "Training", "An import", ...
    pub(crate) what: String,
    /// The tab the job belongs to (where it was started).
    pub(crate) tab: &'static str,
    pub(crate) state: JobState,
}

/// The jobs the Jobs tab lists (the queue's and those beside it: dataset exports, X-AnyLabeling
/// imports, a benchmark run, model exports), by where they are; the rail's Jobs badge.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub(crate) struct JobCounts {
    pub(crate) running: u64,
    pub(crate) paused: u64,
    pub(crate) queued: u64,
}

/// What the strip shows and [`next_step`] decides from.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub(crate) struct Summary {
    /// `collect.enabled`.
    pub(crate) collecting: bool,
    /// Frames collected: the frames the dataset folder's index files list (the collector's own
    /// count, `collect::global().brief_for`; what Home and the Collect tab show).
    pub(crate) frames_collected: u64,
    /// The review counts below are known; false while the first walk of a folder runs.
    pub(crate) counted: bool,
    /// Every frame of the folder under review not reviewed or skipped yet, in the Review list or
    /// not ([`Tally::to_review`]).
    pub(crate) frames_to_review: u64,
    /// Of those, in the review queue (the Review tab's default list): what the strip and the
    /// rail call "frames to review" ([`Tally::queued_to_review`]). The Review tab's Remaining
    /// without filters plus the frames whose details file (sidecar) is missing or unreadable:
    /// this walk reads no sidecar, and Review lists those frames as unreadable.
    pub(crate) frames_queued: u64,
    /// Of `frames_to_review`, frames never sent to the Review list (`source=all` lists them).
    pub(crate) frames_not_sent: u64,
    /// Pending boxes of every frame to review (`frames_to_review`).
    pub(crate) boxes_to_review: u64,
    /// Pending boxes of the frames in the Review list (`frames_queued`).
    pub(crate) boxes_queued: u64,
    /// Of `frames_queued`, frames with no label file: `boxes_queued` undercounts while above 0.
    pub(crate) unfiled_queued: u64,
    pub(crate) never_auto_labelled: u64,
    pub(crate) frames_reviewed: u64,
    /// Label files, index files and folders the walk could not read ([`Tally::unreadable`]): the
    /// review counts here leave their frames out.
    pub(crate) unreadable: u64,
    /// Review export folders offered to training ([`crate::training::offered_exports`]: the
    /// Train tab's Datasets list and the Dataset tab's Exports card).
    pub(crate) exports: u64,
    /// Frames of the newest export (0 without one, and with `export_unread`).
    pub(crate) exported_frames: u64,
    /// The newest export's `export.json` is there but does not say how many frames it holds
    /// ([`super::ExportRow::report_unread`]): how many were reviewed since is not known, so no step says it,
    /// and the last one says why.
    pub(crate) export_unread: bool,
    /// Every training run on the list.
    pub(crate) runs: u64,
    /// Runs that made a model.
    pub(crate) models: u64,
    /// The newest such model, when it is neither the default nor a night model or verifier.
    pub(crate) unused_model: Option<String>,
    /// The run that made `unused_model` (its row on the Models tab is `#run-<id>`).
    pub(crate) unused_run: Option<String>,
    /// `unused_model` has results in `benchmark.json` (a speed on this machine's devices).
    pub(crate) unused_benchmarked: bool,
    /// The newest run ended in failure.
    pub(crate) last_run_failed: bool,
    /// The queue's running job, else its paused one, else its first queued one.
    pub(crate) job: Option<Job>,
    /// Every job the Jobs tab lists.
    pub(crate) jobs: JobCounts,
    /// This machine can train.
    pub(crate) can_train: bool,
    /// Why not, for the steps that lead to it
    /// ([`crate::training::capability::Capability::no_training_note`]).
    #[serde(skip)]
    pub(crate) no_training: Option<&'static str>,
    /// This machine can run the open-vocabulary labelers.
    pub(crate) can_autolabel: bool,
    /// Why the folder under review cannot be used (an unplugged drive), as the page words it.
    pub(crate) folder_problem: Option<String>,
    /// Why the training folder is not available: the runs, models and exports above are then not known.
    #[serde(skip)]
    pub(crate) training_missing: Option<String>,
    /// Frames to review with no label file: their boxes are in sidecars only, so
    /// `boxes_to_review` undercounts while this is above 0.
    pub(crate) unfiled_to_review: u64,
    /// Of `never_auto_labelled`, night and of IR frames ([`AutoGap`]).
    pub(crate) night_never_auto_labelled: u64,
    pub(crate) ir_never_auto_labelled: u64,
    /// Of `never_auto_labelled`, frames that arrived after the last auto-label run started (all of
    /// them when none has run).
    pub(crate) new_never_auto_labelled: u64,
    /// Distinct (camera, date) among the reviewed frames: a check needs 2.
    pub(crate) reviewed_camera_days: u64,
    /// The dataset check's open `relabel` and `add` suggestions (the fixes that matter most); None
    /// while they are not counted yet (the count runs on its own thread, never on this route).
    pub(crate) open_relabel_add: Option<(u64, u64)>,
    /// Frames the last check judged (`frames_checked` of the newer of the full and the quick
    /// check's reports: a quick check judges only the frames its model never saw, a cancelled check
    /// only its finished folds); None when no check has run.
    pub(crate) check_covered: Option<u64>,
    /// A model trained here can run the quick check.
    pub(crate) quick_model: bool,
}

/// The one suggested action: a plain sentence, the link that does it. Never an order: every tab
/// stays one click away.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct NextStep {
    /// Which rule answered (tests and the page's styling).
    pub(crate) key: &'static str,
    pub(crate) text: String,
    /// Where the action is: a tab, with a query or fragment when it helps.
    pub(crate) link: String,
    pub(crate) label: String,
    /// The tab `link` opens ([`BENCHMARK`] for the Benchmark page).
    pub(crate) tab: &'static str,
}

fn step(key: &'static str, tab: &'static str, text: String, link: String, label: &str) -> NextStep {
    NextStep {
        key,
        text,
        link,
        label: label.to_string(),
        tab,
    }
}

/// `n frames` / `1 frame`.
fn frames(n: u64) -> String {
    counted_noun(n, "frame", "frames")
}

/// `n <one>` / `n <many>`.
fn counted_noun(n: u64, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// Reviewed frames the last check left unchecked before a new one is suggested: a check covering
/// under this share of them is old.
const CHECK_COVER_NUM: u64 = 3;

const CHECK_COVER_DEN: u64 = 4;

/// The next step of `s`, the first rule that applies: a job in progress, a folder that is not there (the
/// one under review, the training folder: no advice from counts that are not known), a finished model nobody
/// decided about, nothing to work on yet, the dataset check's likely fixes to answer, many night / IR
/// or newly arrived frames no auto-label run has seen ([`autolabel_gap`]), enough new
/// reviewed frames to export, frames to label and review, a dataset check over the frames reviewed
/// since the last one, an export not trained on, a failed run, and otherwise nothing to do.
pub(crate) fn next_step(s: &Summary) -> NextStep {
    if let Some(j) = &s.job {
        let verb = j.state.word();
        return step(
            "job",
            JOBS,
            format!(
                "{} is {verb}. You can keep working on the other tabs.",
                j.what
            ),
            format!("/train/jobs#job-{}", j.id),
            "See its progress",
        );
    }
    if let Some(why) = &s.folder_problem {
        return step(
            "folder_missing",
            REVIEW,
            why.clone(),
            "/train/review".to_string(),
            "Open Review",
        );
    }
    if let Some(why) = &s.training_missing {
        return step(
            "training_folder_missing",
            TRAIN,
            why.clone(),
            "/train/train".to_string(),
            "Open Train",
        );
    }
    if let Some(m) = &s.unused_model {
        if !s.unused_benchmarked {
            return step(
                "benchmark_model",
                BENCHMARK,
                format!(
                    "{m} finished training without benchmark results. Benchmark it to compare it \
                     with your other models on this machine's devices."
                ),
                "/benchmark/run".to_string(),
                "Benchmark it",
            );
        }
        return step(
            "use_model",
            MODELS,
            format!(
                "{m} finished training. Compare it with the default on its Models row and make \
                 it the default if it does better."
            ),
            s.unused_run
                .as_ref()
                .map_or("/train/models".to_string(), |id| {
                    format!("/train/models#run-{id}")
                }),
            "Make it the default",
        );
    }
    let none_yet = s.frames_collected == 0;
    if !s.counted {
        if none_yet && !s.collecting {
            return collect_or_import(s);
        }
        return step(
            "counting",
            REVIEW,
            "Counting your frames...".to_string(),
            "/train/review".to_string(),
            "Open Review",
        );
    }
    if none_yet && s.frames_to_review + s.frames_reviewed == 0 {
        return collect_or_import(s);
    }
    if let Some(n) = answer_check(s) {
        return n;
    }
    if let Some(n) = autolabel_gap(s) {
        return n;
    }
    let unexported = if s.export_unread {
        0
    } else {
        s.frames_reviewed.saturating_sub(s.exported_frames)
    };
    if s.frames_reviewed >= ENOUGH_TO_EXPORT && unexported >= ENOUGH_TO_EXPORT {
        return export_step(unexported);
    }
    if s.frames_to_review > 0 {
        if s.can_autolabel && s.never_auto_labelled >= ENOUGH_TO_AUTOLABEL {
            return step(
                "autolabel",
                AUTOLABEL,
                format!(
                    "{} have no proposed boxes yet. Auto-label them, then you only confirm or \
                     correct.",
                    frames(s.never_auto_labelled)
                ),
                "/train/autolabel".to_string(),
                "Auto-label",
            );
        }
        // The Review list first: its frames are the ones the strip calls "to review".
        if s.frames_queued == 0 {
            return step(
                "review",
                REVIEW,
                format!(
                    "{} never sent to the Review list.",
                    counted_noun(
                        s.frames_not_sent,
                        "unreviewed frame was",
                        "unreviewed frames were"
                    )
                ),
                "/train/review?source=all".to_string(),
                "Review them",
            );
        }
        // Effort is boxes more than frames; the count is whole only when every frame to review
        // has a label file (a sidecar's boxes are not read by the walk).
        let text = if s.boxes_queued > 0 && s.unfiled_queued == 0 {
            format!(
                "{} on {} to review.",
                counted_noun(s.boxes_queued, "box", "boxes"),
                frames(s.frames_queued)
            )
        } else if s.boxes_queued > 0 {
            format!(
                "{} ({} boxes) to review.",
                frames(s.frames_queued),
                s.boxes_queued
            )
        } else {
            format!("{} to review.", frames(s.frames_queued))
        };
        return step(
            "review",
            REVIEW,
            text,
            "/train/review".to_string(),
            "Review them",
        );
    }
    if let Some(n) = run_check(s) {
        return n;
    }
    if unexported > 0 {
        return export_step(unexported);
    }
    if s.last_run_failed {
        return step(
            "run_failed",
            JOBS,
            "The last training run failed. Its log says why.".to_string(),
            "/train/jobs?kind=training&failed=1".to_string(),
            "See the run",
        );
    }
    if s.exports > 0 && s.runs == 0 {
        if s.can_train {
            return step(
                "train",
                TRAIN,
                "Your export is ready. Train a model on it.".to_string(),
                "/train/train".to_string(),
                "Set up training",
            );
        }
        return step(
            "cannot_train",
            TRAIN,
            format!("Your export is ready.{}", cannot_train_here(s)),
            "/train/train".to_string(),
            "Why not",
        );
    }
    if s.export_unread && s.frames_reviewed > 0 {
        return step(
            "export_unread",
            DATASET,
            "The export.json of your newest export cannot be read or gives no frame count, so how many \
             reviewed frames are new since then is not known. Export again, or delete that export's \
             folder."
                .to_string(),
            "/train/dataset#exports".to_string(),
            "See the exports",
        );
    }
    if s.collecting {
        return step(
            "done",
            COLLECT,
            "All caught up. New frames will show here as they are collected.".to_string(),
            "/train/collect".to_string(),
            "See what was collected",
        );
    }
    step(
        "done",
        COLLECT,
        format!(
            "All caught up. Turn on collecting to gather more frames from your cameras.{}",
            cannot_train_here(s)
        ),
        "/train/collect".to_string(),
        "Turn on collecting",
    )
}

/// An auto-label run ahead of an export, when many frames to review are unlabelled where it matters:
/// [`ENOUGH_NIGHT_TO_AUTOLABEL`] night and IR frames (the link filters the scene with more of them,
/// so the run takes those first, where the enhanced copy and MegaDetector apply), else
/// [`ENOUGH_NEW_TO_AUTOLABEL`] frames that arrived since the last run. Only on a machine that can run
/// the labelers; the link fills the Auto-label tab, which starts nothing by itself.
fn autolabel_gap(s: &Summary) -> Option<NextStep> {
    if !s.can_autolabel || s.frames_to_review == 0 {
        return None;
    }
    let night = s.night_never_auto_labelled + s.ir_never_auto_labelled;
    if night >= ENOUGH_NIGHT_TO_AUTOLABEL {
        let scene = if s.ir_never_auto_labelled >= s.night_never_auto_labelled {
            "ir"
        } else {
            "night"
        };
        return Some(step(
            "autolabel_night",
            AUTOLABEL,
            format!(
                "{} night and IR {} no proposed boxes yet ({} night, {} IR). Your camera's model \
                 misses most in the dark: auto-label them so animals and people there reach the \
                 Review queue. MegaDetector v6, under Advanced, adds a camera-trap detector.",
                night,
                if night == 1 {
                    "frame has"
                } else {
                    "frames have"
                },
                s.night_never_auto_labelled,
                s.ir_never_auto_labelled
            ),
            format!("/train/autolabel?scene={scene}"),
            "Auto-label them",
        ));
    }
    if s.new_never_auto_labelled >= ENOUGH_NEW_TO_AUTOLABEL {
        return Some(step(
            "autolabel_new",
            AUTOLABEL,
            format!(
                "{} arrived since the last auto-label run and {} no proposed boxes yet. Auto-label \
                 them, then you only confirm or correct.",
                frames(s.new_never_auto_labelled),
                if s.new_never_auto_labelled == 1 {
                    "has"
                } else {
                    "have"
                }
            ),
            "/train/autolabel".to_string(),
            "Auto-label them",
        ));
    }
    None
}

/// Nothing collected, imported or reviewed. While something could not be read, no text says that there
/// are no frames.
fn collect_or_import(s: &Summary) -> NextStep {
    let unread = s.unreadable > 0;
    if s.collecting {
        let none = if unread {
            "there are no frames in what could be read"
        } else {
            "no frames have arrived yet"
        };
        step(
            "wait_frames",
            IMPORT,
            format!(
                "Collecting is on and {none}. You can import footage you already have while you wait."
            ),
            "/train/import".to_string(),
            "Import footage",
        )
    } else {
        let none = if unread {
            "No frames in what could be read."
        } else {
            "No frames yet."
        };
        step(
            "start_collecting",
            COLLECT,
            format!(
                "{none} Turn on collecting, or import footage you already have.{}",
                cannot_train_here(s)
            ),
            "/train/collect".to_string(),
            "Turn on collecting",
        )
    }
}

/// The sentence for a step that leads to weeks of collecting on a machine that cannot train.
fn cannot_train_here(s: &Summary) -> String {
    s.no_training.map(|n| format!(" {n}")).unwrap_or_default()
}

/// The dataset check's open wrong-class (`relabel`) and missing-box (`add`) suggestions, before any
/// export: a wrong class costs a model the most per error and a missing box is the commonest error,
/// and both would reach the export as they are. Verify and tighten suggestions wait on the Review
/// tab without a nudge.
fn answer_check(s: &Summary) -> Option<NextStep> {
    let (relabel, add) = s.open_relabel_add?;
    let total = relabel + add;
    if total == 0 {
        return None;
    }
    let parts: Vec<String> = [
        (
            relabel,
            counted_noun(relabel, "wrong class", "wrong classes"),
        ),
        (add, counted_noun(add, "missing box", "missing boxes")),
    ]
    .into_iter()
    .filter(|(n, _)| *n > 0)
    .map(|(_, t)| t)
    .collect();
    let why = if relabel > 0 {
        "wrong classes hurt a model most"
    } else {
        "a missing box teaches a model that the object is background"
    };
    Some(step(
        "answer_check",
        REVIEW,
        format!(
            "The refine check found {} ({}). Answer them before you export: {why}.",
            counted_noun(total, "likely fix", "likely fixes"),
            parts.join(", ")
        ),
        "/train/review?auto=refine".to_string(),
        "Answer them",
    ))
}

/// A dataset check over the reviewed frames, once nothing is left to review: when this machine
/// can train, there are enough reviewed frames on 2 camera days for a check
/// ([`crate::training::refine::MIN_FRAMES`]), and no check has run or the last one judged under
/// three quarters of them ([`Summary::check_covered`]: the frames it judged, not those it
/// selected). A model trained here makes it the quick check, minutes instead of an hour.
fn run_check(s: &Summary) -> Option<NextStep> {
    let reviewed = s.frames_reviewed;
    let enough = s.can_train
        && reviewed >= crate::training::refine::MIN_FRAMES as u64
        && s.reviewed_camera_days >= 2;
    let old = s
        .check_covered
        .is_none_or(|c| c * CHECK_COVER_DEN < reviewed * CHECK_COVER_NUM);
    if !(enough && old) {
        return None;
    }
    let since = match s.check_covered {
        Some(c) => format!(
            "{} the last refine check did not judge.",
            counted_noun(
                reviewed.saturating_sub(c),
                "reviewed frame",
                "reviewed frames"
            )
        ),
        None => format!(
            "{} and no refine check yet.",
            counted_noun(reviewed, "reviewed frame", "reviewed frames")
        ),
    };
    let (quick, label) = if s.quick_model {
        (
            " A quick check with a model you trained takes minutes.",
            "Quick check",
        )
    } else {
        ("", "Run the check")
    };
    Some(step(
        "run_check",
        REFINE,
        format!("{since} A check finds some wrong labels before you train.{quick}"),
        if s.quick_model {
            "/train/refine#quick-check".to_string()
        } else {
            "/train/refine#refine-check".to_string()
        },
        label,
    ))
}

fn export_step(unexported: u64) -> NextStep {
    step(
        "export",
        DATASET,
        format!(
            "{} reviewed since the last export. Export them so training can use them.",
            frames(unexported)
        ),
        "/train/dataset#export".to_string(),
        "Export",
    )
}
