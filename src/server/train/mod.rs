//! The Train area: nine tabs at their own URLs, each an item of the app's side rail
//! ([`crate::server::page::RAIL`]: Collect, Import, Auto-label, Review, Refine, Dataset, Train, Models,
//! Jobs). This file holds what the tabs share: the tab list,
//! `GET /train` (the most useful tab), `GET /v1/train/summary` (the counts of the status strip and the one suggested
//! next action) with the pure rule [`next_step`], and the Dataset tab. The other tabs render in
//! [`crate::server::train::collect`], [`super::review`], [`super::refine`] and [`crate::server::train::runs`].
//!
//! Nothing here walks the frames on the request path: the walk ([`queue::tally`], then [`auto_gap`]
//! for the frames no auto-label run has seen) runs on its own thread and its answer is kept
//! ([`tally_of`], [`walked_of`]), so a large dataset delays neither the pages (the strip and the
//! rail's badges are filled by `assets/train-area.js` / `assets/shell.js` after the page is up) nor
//! this route.

pub(super) mod collect;
pub(super) mod jobs;
pub(super) mod runs;
pub(super) mod sam3_access;
pub(super) mod switch;
pub(super) mod tasks;

use super::{AppState, blocking, encode_uri_component, render};
use crate::collect::CollectSettings;
use crate::collect::labels::export::export_when;
use crate::collect::labels::queue::{self, ClassCoverage, Tally};
use crate::collect::layout::SCENES;
use crate::server::Shared;
use crate::server::page::Page;
use crate::sync::LockExt;
use crate::training::service::{RunRecord, RunState};
use crate::training::task::TaskKind;
use askama::Template;
use axum::Json;
use axum::extract::DefaultBodyLimit;
use axum::extract::State;
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::{MethodRouter, get, post};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub(super) const COLLECT: &str = "collect";
pub(super) const IMPORT: &str = "import";
pub(super) const AUTOLABEL: &str = "autolabel";
pub(super) const REVIEW: &str = "review";
pub(super) const REFINE: &str = "refine";
pub(super) const DATASET: &str = "dataset";
pub(super) const TRAIN: &str = "train";
pub(super) const MODELS: &str = "models";
pub(super) const JOBS: &str = "jobs";
/// Not a tab of the area: the one [`NextStep`] that leads out of it (`/benchmark/run`).
const BENCHMARK: &str = "benchmark";

/// The tabs in nav order: id, title.
pub(super) const TABS: [(&str, &str); 9] = [
    (COLLECT, "Collect"),
    (IMPORT, "Import"),
    (AUTOLABEL, "Auto-label"),
    (REVIEW, "Review"),
    (REFINE, "Refine"),
    (DATASET, "Dataset"),
    (TRAIN, "Train"),
    (MODELS, "Trained models"),
    (JOBS, "Jobs"),
];

/// The tab a job action's form came from (its hidden `tab` field: the Jobs tab's history, the
/// Models tab's rows, Refine's check), so its answer lands where it was pressed; `default` for
/// anything else.
pub(super) fn jobs_tab(field: Option<&str>, default: &'static str) -> &'static str {
    [IMPORT, AUTOLABEL, REFINE, TRAIN, MODELS, JOBS]
        .into_iter()
        .find(|t| field == Some(*t))
        .unwrap_or(default)
}

/// The title of tab `id`.
pub(super) fn tab_title(id: &str) -> &'static str {
    TABS.iter().find(|(t, _)| *t == id).map_or("Train", |t| t.1)
}

// ---------------------------------------------------------------------------------------------
// The next step

/// Reviewed frames that make a first export (and later ones) worth suggesting.
const ENOUGH_TO_EXPORT: u64 = 50;
/// Frames no auto-label run has seen before Auto-label is suggested: a few new frames from the
/// collector should not send the owner back there.
const ENOUGH_TO_AUTOLABEL: u64 = 20;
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
    /// Review export folders offered to training ([`crate::training::offered_exports`]: the
    /// Train tab's Datasets list and the Dataset tab's Exports card).
    pub(crate) exports: u64,
    /// Frames of the newest export.
    pub(crate) exported_frames: u64,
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

/// The next step of `s`, the first rule that applies: a job in progress, a finished model nobody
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
    let unexported = s.frames_reviewed.saturating_sub(s.exported_frames);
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

fn collect_or_import(s: &Summary) -> NextStep {
    if s.collecting {
        step(
            "wait_frames",
            IMPORT,
            "Collecting is on and no frames have arrived yet. You can import footage you already \
             have while you wait."
                .to_string(),
            "/train/import".to_string(),
            "Import footage",
        )
    } else {
        step(
            "start_collecting",
            COLLECT,
            format!(
                "No frames yet. Turn on collecting, or import footage you already have.{}",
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

// ---------------------------------------------------------------------------------------------
// The counts

/// One folder's walk, kept.
#[derive(Default)]
struct Kept {
    /// When the kept answer was made, how long it took; `None` before the first one.
    done: Option<(Instant, Duration, Walked)>,
    /// A walk is running.
    walking: bool,
    /// Dropped by a rescan ([`forget_tally`]): what is kept is not fresh, whatever its age, until
    /// a walk that started after the drop is in.
    redo: bool,
}

/// The walks, per folder: the review folder, and few others ([`prune_kept`], RA-099).
static KEPT: Mutex<BTreeMap<PathBuf, Kept>> = Mutex::new(BTreeMap::new());

/// Folders [`KEPT`] holds at most besides those being walked, as refine's `OPEN_KEEP` and the
/// coverage `KEEP` bound theirs: the review folder and the few the user switched between lately.
const KEPT_MAX: usize = 4;

/// Whether [`walked_of`] prunes the process-wide [`KEPT`]. Off in unit tests only: their scratch
/// folders share the one map from parallel threads, and a prune by one test would evict another
/// test's entry between its two asks. The rule itself is tested on a map of its own.
const PRUNE_KEPT: bool = !cfg!(test);

/// Drop from `kept` the entries other than `asked`'s that no walk is filling and whose answer is
/// past its time ([`keep_for`]) or missing (a walk that failed), then, past `max`, the oldest
/// answers among the rest. An entry being walked is never dropped ([`WalkDone`] would find it
/// gone, which it tolerates, but its answer would be lost).
fn prune_kept(kept: &mut BTreeMap<PathBuf, Kept>, asked: &Path, now: Instant, max: usize) {
    kept.retain(|dir, k| {
        dir == asked
            || k.walking
            || k.done
                .as_ref()
                .is_some_and(|(at, took, _)| now.saturating_duration_since(*at) < keep_for(*took))
    });
    while kept.len() > max {
        let oldest = kept
            .iter()
            .filter(|(dir, k)| *dir != asked && !k.walking)
            .min_by_key(|(_, k)| k.done.as_ref().map(|d| d.0))
            .map(|(dir, _)| dir.clone());
        match oldest {
            Some(dir) => drop(kept.remove(&dir)),
            None => break,
        }
    }
}
static WALKED: Condvar = Condvar::new();

/// How long a walk's answer is kept: at least 10 s, and 20 times what it took, so a walk of
/// seconds over a large dataset takes under 5% of a core however often the strip asks.
fn keep_for(took: Duration) -> Duration {
    (took * 20).max(Duration::from_secs(10))
}

/// What one walk of a folder found: the [`Tally`] and the [`AutoGap`].
type Walked = (Arc<Tally>, Arc<AutoGap>);

/// Marks a walk over when dropped, panic included, so one failure does not stop the next.
struct WalkDone<'a>(&'a Path, Option<(Tally, AutoGap, Duration)>);

impl Drop for WalkDone<'_> {
    fn drop(&mut self) {
        if let Some(k) = KEPT.lock_recover().get_mut(self.0) {
            k.walking = false;
            if let Some((t, g, took)) = self.1.take() {
                k.done = Some((Instant::now(), took, (Arc::new(t), Arc::new(g))));
            }
        }
        WALKED.notify_all();
    }
}

/// The frames to review that the labelers never looked at, for [`autolabel_gap`]: night and IR
/// ones, and the time in each one's name (to count those that arrived since the last run when the
/// summary is asked, so a run that finishes needs no new walk to be taken into account). Only the
/// labelers' marker counts ([`labelers_looked`]): a run with a model, its marker or its votes, is no
/// labelers run, since the labelers are what finds what the camera's model missed. The queue's own
/// `auto=none` treats any marker or auto evidence as labelled (`collect/labels`, not changed here),
/// so the strip's link names only the scene and the run's own marker check skips the frames the
/// labelers looked at.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct AutoGap {
    pub(crate) night: u64,
    pub(crate) ir: u64,
    /// Seconds since the Unix epoch of each such frame's name stamp
    /// ([`crate::clock::parse_frame_stamp`]), sorted.
    arrived: Vec<i64>,
    /// Such frames whose name holds no stamp: counted only when no run has finished.
    undated: u64,
}

impl AutoGap {
    /// Such frames named after `t` (seconds since the epoch); every one with None.
    pub(crate) fn newer_than(&self, t: Option<i64>) -> u64 {
        match t {
            None => self.arrived.len() as u64 + self.undated,
            Some(t) => (self.arrived.len() - self.arrived.partition_point(|a| *a <= t)) as u64,
        }
    }
}

/// Whether the labelers looked at a frame whose label file is `f`: its `auto_run` marker is a
/// labelers run's, not a run with a model's.
fn labelers_looked(f: Option<&crate::collect::labels::LabelFile>) -> bool {
    f.and_then(|f| f.auto_run.as_ref()).is_some_and(|r| {
        !r.labeler
            .starts_with(crate::training::autolabel::models::MODEL_MARKER_PREFIX)
    })
}

/// Label files read per piece of [`auto_gap`]'s parallel walk.
const GAP_CHUNK: usize = 512;

/// The [`AutoGap`] of `dir`: the label file of every frame of [`queue::candidates`] (as
/// [`queue::tally`] reads them), on the walk's threads at background priority; the arrival time comes
/// from the frame's name, no file is stat'ed. Frames whose label file does not read are left out,
/// as the tally leaves them out of its counts.
pub(crate) fn auto_gap(dir: &Path) -> AutoGap {
    use crate::collect::labels::queue::QueueSource;
    use crate::collect::labels::{Frame, Status};
    let all = queue::candidates(dir, QueueSource::All);
    let chunks: Vec<&[queue::Candidate]> = all.chunks(GAP_CHUNK).collect();
    let threads = crate::parallel::walk_threads_over(all.len());
    let walker = crate::collect::layout::Walker::new(dir);
    let parts = crate::parallel::map_all_at(
        chunks.len(),
        threads,
        crate::parallel::Spawned::Background,
        &|i| {
            let mut walker = walker.clone();
            let mut g = AutoGap::default();
            for c in chunks.get(i).copied().unwrap_or_default() {
                let Some(frame) = Frame::resolve_in(&mut walker, &c.rel) else {
                    continue;
                };
                let Ok(labels) = frame.labels() else {
                    continue;
                };
                let open = labels
                    .as_ref()
                    .is_none_or(|l| l.status == Status::Unreviewed);
                if !open || labelers_looked(labels.as_ref()) {
                    continue;
                }
                match c.scene.as_str() {
                    "night" => g.night += 1,
                    "ir" => g.ir += 1,
                    _ => {}
                }
                let stem = c.rel.rsplit('/').next().unwrap_or_default();
                match crate::clock::parse_frame_stamp(stem) {
                    Some(t) => g.arrived.push(t.timestamp()),
                    None => g.undated += 1,
                }
            }
            g
        },
    );
    let mut g = AutoGap::default();
    for p in parts {
        g.night += p.night;
        g.ir += p.ir;
        g.undated += p.undated;
        g.arrived.extend(p.arrived);
    }
    g.arrived.sort_unstable();
    g
}

/// The [`Tally`] of `dir`: what is kept, however old, while a new walk runs on its own thread. With
/// nothing kept, waits up to `wait` for the walk (None past that: the page says it is counting and
/// asks again).
pub(super) fn tally_of(dir: &Path, wait: Duration) -> Option<Arc<Tally>> {
    walked_of(dir, wait).map(|w| w.0)
}

/// [`tally_of`] with the [`AutoGap`] of the same walk.
pub(super) fn walked_of(dir: &Path, wait: Duration) -> Option<Walked> {
    walked_with(dir, wait, Duration::ZERO, spawn_walk)
}

/// The least time between two walks a rail ask starts (`GET /v1/train/summary?rail=1`, every
/// signed-in page off the Train tabs, `assets/shell.js`): an open Home or Stats tab on the
/// machine that runs Blue Iris walks the review folder at most this often. A Train tab asks
/// without it and gets [`keep_for`]'s spacing.
const RAIL_GAP: Duration = Duration::from_secs(5 * 60);

/// Starts a walk's thread (the seam [`walked_with`] takes, so a test can make it fail).
type SpawnWalk = fn(Box<dyn FnOnce() + Send>) -> std::io::Result<()>;

/// The real [`SpawnWalk`]: a named thread; the OS refusing one is an error, not a panic.
fn spawn_walk(walk: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
    std::thread::Builder::new()
        .name("train-tally".into())
        .spawn(walk)
        .map(drop)
}

/// A walk's thread that could not start, logged at most once a minute (the strip polls).
static SPAWN_WARNS: crate::logthrottle::Throttle =
    crate::logthrottle::Throttle::new(Duration::from_secs(60));

/// [`walked_of`] with the thread start passed in. A walk whose thread does not start leaves the
/// folder not walking (QA-092: it stayed "counting" until a restart), so the next ask tries again.
/// An answer younger than `gap` is fresh whatever [`keep_for`] or a rescan says ([`RAIL_GAP`]);
/// such an ask leaves the rescan's mark for the next ask without one.
fn walked_with(dir: &Path, wait: Duration, gap: Duration, spawn: SpawnWalk) -> Option<Walked> {
    let mut kept = KEPT.lock_recover();
    if !kept.contains_key(dir) {
        kept.insert(dir.to_path_buf(), Kept::default());
    }
    if PRUNE_KEPT {
        prune_kept(&mut kept, dir, Instant::now(), KEPT_MAX);
    }
    let k = kept.get_mut(dir)?;
    let fresh = k.done.as_ref().is_some_and(|(at, took, _)| {
        let age = at.elapsed();
        age < gap || (!k.redo && age < keep_for(*took))
    });
    if !fresh && !k.walking {
        k.walking = true;
        // Under the lock and before the walk reads a file: a drop after this redoes it again.
        k.redo = false;
        let owned = dir.to_path_buf();
        let started = spawn(Box::new(move || {
            crate::backend::priority::lower_this_thread(
                crate::backend::priority::ThreadRole::Background,
            );
            let mut done = WalkDone(&owned, None);
            let start = Instant::now();
            let t = queue::tally(&owned);
            let g = auto_gap(&owned);
            done.1 = Some((t, g, start.elapsed()));
        }));
        if let Err(e) = started {
            // Still under the lock: no `WalkDone` will clear it, so clear it here.
            k.walking = false;
            WALKED.notify_all();
            if let Some(held) = SPAWN_WARNS.allow_now() {
                tracing::warn!(
                    similar_since_last_warning = held,
                    "could not start counting the frames of {}: {e}. The system refused a new \
                     thread (too many threads or too little memory); the Train strip says \
                     \"counting\" and tries again on its next refresh.",
                    dir.display()
                );
            }
        }
    }
    let until = Instant::now() + wait;
    loop {
        let k = kept.get(dir)?;
        if let Some((_, _, w)) = &k.done {
            return Some(w.clone());
        }
        let left = until.saturating_duration_since(Instant::now());
        if !k.walking || left.is_zero() {
            return None;
        }
        kept = WALKED
            .wait_timeout(kept, left)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

/// The folder `dir` was rescanned: the next ask walks it again. What is kept still answers
/// meanwhile, as when it is old; a walk running now stores its answer, which is not fresh (it may
/// have read the files before), so the ask after it walks again. No thread is started here.
pub(super) fn forget_tally(dir: &Path) {
    if let Some(k) = KEPT.lock_recover().get_mut(dir) {
        k.redo = true;
    }
}

/// One review export folder, for the Dataset tab, the Train tab's list and the summary.
pub(super) struct ExportRow {
    pub(super) path: String,
    /// "2026-11-06 06:47 PST" (the zone's time), or the folder's name.
    pub(super) when: String,
    /// `frames` of its `export.json`; None without one.
    pub(super) frames: Option<u64>,
    /// "17 train, 9 held out".
    pub(super) split: String,
    /// "person 27, bicycle 1".
    pub(super) classes: String,
    pub(super) formats: String,
    /// The Train tab with this folder ticked.
    pub(super) train_link: String,
    /// Saved on the Train tab (`training.datasets`), not found under the exports folder.
    pub(super) saved: bool,
    /// A saved folder that is not there any more.
    pub(super) missing: bool,
}

/// The Train tab with dataset folder `path` ticked (`?dataset=`, the form's value).
fn train_link(path: &Path) -> String {
    format!(
        "/train/train?dataset={}",
        encode_uri_component(&path.display().to_string())
    )
}

/// The row of export folder `dir`, its report read when it has one.
pub(super) fn export_row(dir: &Path) -> ExportRow {
    let report: Option<serde_json::Value> = std::fs::read(dir.join("export.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok());
    let num = |k: &str| report.as_ref().and_then(|r| r.get(k)?.as_u64());
    let mut per: Vec<(String, u64)> = report
        .as_ref()
        .and_then(|r| r.get("per_class")?.as_object())
        .map(|m| {
            m.iter()
                .map(|(k, v)| (k.clone(), v.as_u64().unwrap_or(0)))
                .collect()
        })
        .unwrap_or_default();
    per.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ExportRow {
        saved: false,
        missing: false,
        train_link: train_link(dir),
        path: dir.display().to_string(),
        when: export_when(
            &dir.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
        ),
        frames: num("frames"),
        split: match (num("train"), num("val")) {
            (Some(t), Some(v)) => format!("{t} train, {v} held out"),
            _ => String::new(),
        },
        classes: per
            .iter()
            .map(|(k, v)| format!("{k} {v}"))
            .collect::<Vec<_>>()
            .join(", "),
        formats: report
            .as_ref()
            .and_then(|r| r.get("formats")?.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|f| f.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default(),
    }
}

/// The tab with the jobs of `kind`.
pub(super) const fn task_tab(kind: TaskKind) -> &'static str {
    match kind {
        TaskKind::Import => IMPORT,
        // The overlap check is started from Review and shows with the auto-label jobs.
        TaskKind::Autolabel | TaskKind::Overlaps => AUTOLABEL,
        TaskKind::Refine => REFINE,
    }
}

/// `noun` with its indefinite article, starting a sentence: "An auto-label run", "A dataset
/// check".
fn with_article(noun: &str) -> String {
    let article = if noun.starts_with(['a', 'e', 'i', 'o', 'u']) {
        "An"
    } else {
        "A"
    };
    format!("{article} {noun}")
}

/// The job the strip names: a running one, else a paused one, else the first queued; training
/// before the rest.
fn current_job(runs: &[RunRecord], tasks: &[crate::training::task::TaskRecord]) -> Option<Job> {
    let run = |s: RunState, state: JobState| {
        runs.iter().find(|r| r.state == s).map(|r| Job {
            id: r.id.clone(),
            what: "Training".to_string(),
            tab: TRAIN,
            state,
        })
    };
    let task = |s: RunState, state: JobState| {
        tasks.iter().find(|t| t.state == s).map(|t| Job {
            id: t.id.clone(),
            what: with_article(t.kind.noun()),
            tab: task_tab(t.kind),
            state,
        })
    };
    [
        (RunState::Running, JobState::Running),
        (RunState::Paused, JobState::Paused),
        (RunState::Queued, JobState::Queued),
    ]
    .into_iter()
    .find_map(|(s, state)| run(s, state).or_else(|| task(s, state)))
}

/// [`JobCounts`] of the Jobs tab's list ([`jobs::view`]; memory only, as that tab's poll).
fn job_counts(list: &jobs::Jobs) -> JobCounts {
    let paused = list.active.iter().filter(|l| l.paused).count();
    JobCounts {
        running: (list.active.len() - paused) as u64,
        paused: paused as u64,
        queued: list.queued.len() as u64,
    }
}

/// The newest model when nothing uses it: not the default, no night model or verifier; with the
/// id of the run that made it.
fn unused_model(cfg: &crate::config::Config, runs: &[RunRecord]) -> Option<(String, String)> {
    let (run, newest) = runs
        .iter()
        .rev()
        .filter(|r| r.state == RunState::Done)
        .find_map(|r| Some((r, r.output.as_ref()?)))?;
    let name = newest.name.as_str();
    // Names compare as every config lookup does (`normalize_name` on each raw name).
    let same = |other: &str| crate::model::name::same_model_name(other, name);
    let current = crate::training::switch::current_default(cfg).unwrap_or_default();
    let used = same(&current)
        || cfg.models.iter().any(|m| {
            m.night_model.as_deref().is_some_and(same)
                || m.verify.as_ref().is_some_and(|v| same(&v.model))
        });
    (!used).then(|| (name.to_string(), run.id.clone()))
}

/// Whether `benchmark.json` beside the config holds results of model `name` (asked only while a
/// model waits for a decision: [`next_step`] asks to benchmark it first). Only the model names
/// are read, never the "Your cameras" snapshot, and nothing is logged, moved or written. The
/// summary is polled (the rail's badges, every Train tab) and the file can be tens of MB, so the
/// names are kept in [`BENCHMARKED`], read again only when the file's stamp (length, modified
/// time) changes. A file that does not parse counts as no results.
fn benchmarked(config_path: &Path, name: &str) -> bool {
    benchmarked_in(&BENCHMARKED, config_path, name)
}

/// The normalized model names of a `benchmark.json`, keyed by its path and stamp.
type BenchmarkedCache = crate::benchmark::search::IdleCache<
    (PathBuf, crate::benchmark::search::FileStamp),
    Arc<std::collections::BTreeSet<String>>,
>;

/// The process's [`benchmarked`] names (one file: the config's).
static BENCHMARKED: BenchmarkedCache =
    crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE);

/// [`benchmarked`] with the cache given (tests).
fn benchmarked_in(cache: &'static BenchmarkedCache, config_path: &Path, name: &str) -> bool {
    let path = crate::benchmark::results_path(config_path);
    // The stamp taken before reading: a file replaced while it was read is read again next time
    // instead of being kept under the new stamp.
    let key = (path.clone(), crate::benchmark::search::file_stamp(&path));
    let names = match cache.get(&key) {
        Some(names) => names,
        None => {
            let names = Arc::new(benchmark_names(&path));
            cache.put(key, names.clone());
            names
        }
    };
    names.contains(&crate::registry::normalize_name(name))
}

/// The normalized names of the models `benchmark.json` at `path` holds results of; empty when it
/// is missing or does not parse. Streamed from the file (only the names are kept).
fn benchmark_names(path: &Path) -> std::collections::BTreeSet<String> {
    #[derive(serde::Deserialize)]
    struct Names {
        #[serde(default)]
        models: Vec<Named>,
    }
    #[derive(serde::Deserialize)]
    struct Named {
        #[serde(default)]
        model: String,
    }
    #[cfg(test)]
    BENCHMARK_READS.with(|n| n.set(n.get() + 1));
    let Ok(file) = std::fs::File::open(path) else {
        return Default::default();
    };
    serde_json::from_reader::<_, Names>(std::io::BufReader::new(file)).map_or_else(
        |_| Default::default(),
        |n| {
            n.models
                .iter()
                .map(|m| crate::registry::normalize_name(&m.model))
                .collect()
        },
    )
}

#[cfg(test)]
thread_local! {
    /// How many times this thread read a `benchmark.json` for [`benchmarked`] (tests).
    static BENCHMARK_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Model `name`'s runs in `benchmark-history.json` beside the config: the name the file keys it
/// by and how many runs it keeps; None when it has none. History keeps runs that `benchmark.json`
/// no longer holds (a save after a hardware or runtime change keeps only the new run's models),
/// so the Models tab's current-default line can point there instead of saying "not benchmarked".
/// Counted by History's own loader ([`crate::benchmark::history::History::load_with_warnings`]),
/// so the link names runs History shows. Cached like [`benchmarked`] in [`HISTORY_RUNS`], read
/// again only when the file's stamp changes; a file that does not load counts as no runs.
/// Nothing is moved or written.
pub(super) fn history_runs(config_path: &Path, name: &str) -> Option<(String, usize)> {
    history_runs_in(&HISTORY_RUNS, config_path, name)
}

/// The models of a `benchmark-history.json` (normalized name -> the file's key, runs), keyed by
/// its path and stamp.
type HistoryRunsCache = crate::benchmark::search::IdleCache<
    (PathBuf, crate::benchmark::search::FileStamp),
    Arc<std::collections::BTreeMap<String, (String, usize)>>,
>;

/// The process's [`history_runs`] (one file: the config's).
static HISTORY_RUNS: HistoryRunsCache =
    crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE);

/// [`history_runs`] with the cache given (tests).
fn history_runs_in(
    cache: &'static HistoryRunsCache,
    config_path: &Path,
    name: &str,
) -> Option<(String, usize)> {
    let path =
        crate::benchmark::history::history_path(&crate::benchmark::results_path(config_path));
    // The stamp taken before reading, as in `benchmarked_in`.
    let key = (path.clone(), crate::benchmark::search::file_stamp(&path));
    let models = match cache.get(&key) {
        Some(models) => models,
        None => {
            let models = Arc::new(history_models(&path));
            cache.put(key, models.clone());
            models
        }
    };
    models
        .get(&crate::registry::normalize_name(name))
        .filter(|(_, runs)| *runs > 0)
        .cloned()
}

/// The models `benchmark-history.json` at `path` keeps runs of: normalized name -> (its key in
/// the file, how many runs), with History's rules: an entry that does not load (no `run_id` or
/// `model`) is not counted, a model whose history is not a list drops only that model, and a
/// file of a later format, or one that does not load, has none. Only the names and counts are
/// kept; the loader's warnings are History's to show.
fn history_models(path: &Path) -> std::collections::BTreeMap<String, (String, usize)> {
    #[cfg(test)]
    HISTORY_READS.with(|n| n.set(n.get() + 1));
    let Ok((Some(history), _warnings)) =
        crate::benchmark::history::History::load_with_warnings(path)
    else {
        return Default::default();
    };
    let mut out = std::collections::BTreeMap::new();
    for (key, runs) in history.models {
        let entry = out
            .entry(crate::registry::normalize_name(&key))
            .or_insert_with(|| (key.clone(), 0));
        entry.1 += runs.len();
    }
    out
}

#[cfg(test)]
thread_local! {
    /// How many times this thread read a `benchmark-history.json` for [`history_runs`] (tests).
    static HISTORY_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// When the newest auto-label run that finished was queued (seconds since the epoch); None when none
/// has finished.
fn last_autolabel(tasks: &[crate::training::task::TaskRecord]) -> Option<i64> {
    tasks
        .iter()
        .filter(|t| t.kind == TaskKind::Autolabel && t.state == RunState::Done)
        .filter_map(|t| chrono::DateTime::parse_from_rfc3339(&t.created).ok())
        .map(|t| t.timestamp())
        .max()
}

/// The strip's counts now. `wait`: see [`tally_of`]; `gap`: see [`walked_with`].
pub(super) fn summary_of(
    state: &AppState,
    wait: Duration,
    gap: Duration,
) -> (Summary, Option<Arc<Tally>>) {
    let config = state.config_read().clone();
    let review_dir = config.collect.resolved_review_dir(&config.data_root());
    let walked = walked_with(&review_dir, wait, gap, spawn_walk);
    let tally = walked.as_ref().map(|w| w.0.clone());
    let gap = walked.map(|w| w.1);
    let brief = crate::collect::global().brief_for(&CollectSettings::for_config(&config));
    let runs = crate::server::train::runs::records(state);
    let tasks = crate::server::train::runs::tasks(state);
    // The exports folder is listed once, for the newest export's frames and the offered count.
    let exports = crate::training::discover_exports(&config);
    let exported_frames = exports
        .first()
        .and_then(|d| export_row(d).frames)
        .unwrap_or(0);
    let offered = crate::training::offered_exports_of(&config, exports).len();
    let cap = crate::training::capability_now();
    let t = tally.as_deref();
    let g = gap.as_deref();
    let folder_problem = config.collect.review_folder_problem(&review_dir);
    let unused = unused_model(&config, &runs);
    let unused_benchmarked = unused
        .as_ref()
        .is_some_and(|(name, _)| benchmarked(&state.config_path, name));
    // Nothing is read from a folder that is not there; the counts never wait for a walk.
    let (open, covered) = if folder_problem.is_none() {
        (
            super::refine::open_cached(
                &review_dir,
                &config.collect.classes,
                &super::review::in_list_spelling(
                    &config.collect.hidden_classes,
                    &config.collect.classes,
                ),
                &super::refine::queue_stamp(&tasks),
            ),
            super::refine::check_covered(&review_dir),
        )
    } else {
        (None, None)
    };
    (
        Summary {
            unfiled_to_review: t.map_or(0, |t| t.unfiled_to_review),
            night_never_auto_labelled: g.map_or(0, |g| g.night),
            ir_never_auto_labelled: g.map_or(0, |g| g.ir),
            new_never_auto_labelled: g.map_or(0, |g| g.newer_than(last_autolabel(&tasks))),
            reviewed_camera_days: t.map_or(0, Tally::reviewed_camera_days),
            open_relabel_add: open.map(|o| (o.relabel as u64, o.add as u64)),
            check_covered: covered,
            quick_model: super::refine::quick_model_ready(&config, state.config.revision()),
            folder_problem,
            collecting: config.collect.enabled,
            frames_collected: brief.summary.frames,
            counted: t.is_some(),
            frames_to_review: t.map_or(0, |t| t.to_review),
            frames_queued: t.map_or(0, |t| t.queued_to_review),
            frames_not_sent: t.map_or(0, |t| t.to_review.saturating_sub(t.queued_to_review)),
            boxes_to_review: t.map_or(0, |t| t.pending_boxes),
            boxes_queued: t.map_or(0, |t| t.queued_pending_boxes),
            unfiled_queued: t.map_or(0, |t| t.queued_unfiled),
            never_auto_labelled: t.map_or(0, |t| t.never_auto_labelled),
            frames_reviewed: t.map_or(0, |t| t.reviewed),
            exported_frames,
            exports: offered as u64,
            runs: runs.len() as u64,
            models: runs
                .iter()
                .filter(|r| r.state == RunState::Done && r.output.is_some())
                .count() as u64,
            unused_run: unused.as_ref().map(|u| u.1.clone()),
            unused_model: unused.map(|u| u.0),
            unused_benchmarked,
            last_run_failed: runs.last().is_some_and(|r| r.state == RunState::Failed),
            job: current_job(&runs, &tasks),
            jobs: job_counts(&jobs::view(&runs, &tasks, &|_| None, &jobs::beside(state))),
            can_train: cap.available,
            no_training: cap.no_training_note(),
            can_autolabel: cap.accelerator.is_some(),
        },
        tally,
    )
}

/// `GET /v1/train/summary`: the strip's counts, the rail's badges (every signed-in page asks,
/// `assets/shell.js`) and [`next_step`]. It never waits for a walk: the last answer, however old,
/// while a new one runs ([`keep_for`] spaces the walks; `?rail=1`, the rail's ask off the Train
/// tabs, [`RAIL_GAP`]), and `counted: false` until the first walk of a folder ends; ask again.
pub(super) async fn summary(
    State(state): State<Arc<AppState>>,
    axum::extract::RawQuery(query): axum::extract::RawQuery,
) -> Response {
    let fields = super::form::parse(query.unwrap_or_default().as_bytes());
    let gap = if super::form::checked(&fields, "rail") {
        RAIL_GAP
    } else {
        Duration::ZERO
    };
    blocking(move || {
        let (s, _) = summary_of(&state, Duration::ZERO, gap);
        let next = next_step(&s);
        Json(serde_json::json!({ "success": true, "summary": s, "next": next })).into_response()
    })
    .await
}

/// `GET /train`: the tab [`next_step`] points at ([`entry_link`]). It never waits long: a folder
/// still being counted opens Review, which counts for itself.
pub(super) async fn entry(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        let (s, _) = summary_of(&state, Duration::from_millis(400), Duration::ZERO);
        let link = entry_link(next_step(&s));
        // The server's redirect drops the fragment on some clients; the tab is what matters.
        let at = link.split('#').next().unwrap_or(&link).to_string();
        Redirect::temporary(&at).into_response()
    })
    .await
}

/// Where `GET /train` goes for `next`: its link, except the one step that leads out of the area
/// (*Benchmark it*), which opens the Models tab: `/train` stays in the area.
fn entry_link(next: NextStep) -> String {
    if next.tab == BENCHMARK {
        "/train/models".to_string()
    } else {
        next.link
    }
}

// ---------------------------------------------------------------------------------------------
// The Dataset tab

/// Most camera columns of the coverage table; the rest add up in "Other cameras".
const COVERAGE_CAMERAS: usize = 8;

/// A class in the coverage table.
struct CoverageRow {
    class: String,
    total: u64,
    /// In the order of [`SCENES`].
    scenes: Vec<u64>,
    /// In the order of `coverage_cameras`.
    cameras: Vec<u64>,
    other: u64,
}

/// The boxes reviewed of `t` by wanted class: each label in the class list's spelling (aliases
/// merged), unwanted and hidden classes left out, as an export trains on them (before the size
/// floor) and as the Refine tab's Coverage card counts them.
fn wanted_coverage(
    t: &Tally,
    wanted: &crate::collect::labels::bulk::Wanted<'_>,
) -> BTreeMap<String, ClassCoverage> {
    let mut out: BTreeMap<String, ClassCoverage> = BTreeMap::new();
    for (label, row) in &t.coverage {
        let Some(class) = wanted.class_of(label) else {
            continue;
        };
        let to = out.entry(class.to_string()).or_default();
        to.boxes += row.boxes;
        for (k, n) in &row.by_scene {
            *to.by_scene.entry(k.clone()).or_default() += n;
        }
        for (k, n) in &row.by_camera {
            *to.by_camera.entry(k.clone()).or_default() += n;
        }
    }
    out
}

/// The coverage table of `coverage` (per class, [`wanted_coverage`]): classes with the most boxes
/// first, the cameras with the most boxes as columns.
fn coverage(coverage: &BTreeMap<String, ClassCoverage>) -> (Vec<CoverageRow>, Vec<String>, bool) {
    let mut per_camera: BTreeMap<&str, u64> = BTreeMap::new();
    for row in coverage.values() {
        for (c, n) in &row.by_camera {
            *per_camera.entry(c).or_default() += n;
        }
    }
    let mut cameras: Vec<(&str, u64)> = per_camera.into_iter().collect();
    cameras.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let shown: Vec<String> = cameras
        .iter()
        .take(COVERAGE_CAMERAS)
        .map(|c| c.0.to_string())
        .collect();
    let mut rows: Vec<CoverageRow> = coverage
        .iter()
        .map(|(class, row)| {
            let cams: Vec<u64> = shown
                .iter()
                .map(|c| row.by_camera.get(c).copied().unwrap_or(0))
                .collect();
            let sum: u64 = cams.iter().sum();
            CoverageRow {
                class: class.clone(),
                total: row.boxes,
                scenes: SCENES
                    .iter()
                    .map(|s| row.by_scene.get(*s).copied().unwrap_or(0))
                    .collect(),
                other: row.boxes - sum,
                cameras: cams,
            }
        })
        .collect();
    rows.sort_by(|a, b| b.total.cmp(&a.total).then_with(|| a.class.cmp(&b.class)));
    let other = cameras.len() > COVERAGE_CAMERAS;
    (rows, shown, other)
}

#[derive(Template)]
#[template(path = "train/dataset.html")]
struct DatasetTabTemplate {
    page: Page,
    tab: &'static str,
    tab_title: &'static str,
    classes_json: String,
    classes_text: String,
    exports_dir: String,
    /// [`crate::training::offered_exports`].
    exports: Vec<ExportRow>,
    /// Export folders under `exports_dir`, and how many of them are past the newest
    /// [`crate::training::EXPORTS_LISTED`] (not listed).
    exports_found: usize,
    more_exports: usize,
    /// The folder the coverage counts describe.
    dir: String,
    /// The folder under review is not available: nothing is known of its boxes.
    folder_missing: bool,
    /// Still counted: the coverage table says so instead of waiting.
    counting: bool,
    reviewed: u64,
    coverage: Vec<CoverageRow>,
    coverage_cameras: Vec<String>,
    coverage_other: bool,
    coverage_scenes: [&'static str; 3],
    /// "Size floor: ..." when `collect.size_floor` is saved: the export leaves such objects out.
    size_floor_line: Option<String>,
}

/// The export card's line about the saved size floor (`collect.size_floor`): an export writes the
/// objects under it as ignore regions (X-AnyLabeling keeps them as boxes). None for no floor or
/// one that is off. The pixels print as the Refine tab prints them (`RefineFloor.phrase`): two
/// decimals at most, the f32's tail dropped.
fn size_floor_line(floor: Option<crate::collect::labels::SizeFloor>) -> Option<String> {
    let f = floor.filter(crate::collect::labels::SizeFloor::is_on)?;
    let px = format!("{:.2}", f.px);
    let px = px.trim_end_matches('0').trim_end_matches('.');
    Some(format!(
        "Size floor: objects under {px} px at {} are exported as ignore regions (out of the YOLO \
         labels, listed in ignore.json, marked difficult in COCO), while the X-AnyLabeling format \
         keeps them as boxes.",
        f.input
    ))
}

/// `GET /train/dataset`.
pub(super) async fn dataset_page(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        let config = state.config_read().clone();
        let dir = config.collect.resolved_review_dir(&config.data_root());
        let folder_missing = config.collect.review_folder_problem(&dir).is_some();
        let tally = (!folder_missing)
            .then(|| tally_of(&dir, Duration::from_millis(1000)))
            .flatten();
        let exports: Vec<ExportRow> = crate::training::offered_exports(&config)
            .iter()
            .map(|o| {
                let missing = o.saved && !o.dir.is_dir();
                ExportRow {
                    saved: o.saved,
                    missing,
                    // The folder as saved (a relative one stays relative), so the Train tab
                    // ticks its saved row instead of adding it again; none for a missing one.
                    train_link: if missing {
                        String::new()
                    } else {
                        train_link(&o.path)
                    },
                    ..export_row(&o.dir)
                }
            })
            .collect();
        let found = crate::training::exports_found(&config);
        let hidden = super::review::in_list_spelling(
            &config.collect.hidden_classes,
            &config.collect.classes,
        );
        let wanted = crate::collect::labels::bulk::Wanted {
            classes: &config.collect.classes,
            hidden: &hidden,
        };
        let (rows, cameras, other) = tally.as_deref().map_or_else(
            || (Vec::new(), Vec::new(), false),
            |t| coverage(&wanted_coverage(t, &wanted)),
        );
        let classes = config.collect.classes.clone();
        render(&DatasetTabTemplate {
            page: Page::new("dataset"),
            tab: DATASET,
            tab_title: tab_title(DATASET),
            classes_json: serde_json::to_string(&classes).unwrap_or_else(|_| "[]".into()),
            classes_text: classes.join(", "),
            exports_dir: crate::training::training_dir(&state.config_read())
                .join("exports")
                .display()
                .to_string(),
            more_exports: found.saturating_sub(crate::training::EXPORTS_LISTED),
            exports_found: found,
            exports,
            dir: dir.display().to_string(),
            folder_missing,
            counting: tally.is_none(),
            reviewed: tally.as_ref().map_or(0, |t| t.reviewed),
            coverage: rows,
            coverage_cameras: cameras,
            coverage_other: other,
            coverage_scenes: SCENES,
            size_floor_line: size_floor_line(config.collect.size_floor),
        })
    })
    .await
}

/// The Train area's routes (admin, [`crate::server::admin_routes`]): the tabs, their forms and
/// their JSON, with their body limits.
pub(super) fn routes() -> Vec<(&'static str, MethodRouter<Shared>)> {
    vec![
        ("/train", get(entry)),
        ("/train/collect", get(collect::page)),
        ("/train/import", get(runs::import_tab)),
        ("/train/autolabel", get(runs::autolabel_tab)),
        ("/train/dataset", get(dataset_page)),
        ("/train/train", get(runs::train_tab)),
        ("/train/models", get(runs::models_tab)),
        ("/train/jobs", get(runs::jobs_page)),
        ("/v1/train/summary", get(summary)),
        ("/v1/train/jobs", get(jobs::jobs)),
        ("/train/collect/settings", post(collect::settings)),
        ("/train/collect/review", post(collect::review)),
        ("/train/collect/resume", post(collect::resume)),
        ("/v1/dataset/image", get(collect::image)),
        ("/v1/dataset/sidecar", get(collect::sidecar)),
        ("/v1/dataset", get(collect::json)),
        ("/v1/train", get(runs::json)),
        (
            "/v1/train/metric-columns",
            super::small(post(runs::metric_columns)),
        ),
        ("/v1/train/dataset-classes", get(runs::dataset_classes)),
        (
            "/v1/train/balance-preview",
            post(runs::balance_preview).layer(DefaultBodyLimit::max(runs::BALANCE_PREVIEW_LIMIT)),
        ),
        ("/v1/train/compare", get(runs::compare_json)),
        ("/train/train/queue", post(runs::queue)),
        ("/train/jobs/cancel", post(runs::cancel)),
        ("/train/jobs/finish", post(runs::finish)),
        ("/train/jobs/pause", post(runs::pause)),
        ("/train/jobs/resume", post(runs::resume)),
        ("/train/jobs/remove", post(runs::remove)),
        ("/train/jobs/retry-export", post(runs::retry_export)),
        ("/train/models/use", post(runs::use_model)),
        ("/train/models/revert", post(switch::revert)),
        ("/v1/train/switch-preview", get(switch::preview)),
        ("/train/train/datasets", post(runs::datasets)),
        ("/train/train/dir", post(runs::set_dir)),
        ("/train/train/remove-env", post(runs::remove_env)),
        ("/train/import/start", post(tasks::import)),
        ("/v1/import/preview", get(tasks::import_preview)),
        ("/train/autolabel/start", post(tasks::autolabel)),
        ("/v1/autolabel/preview", post(tasks::autolabel_preview)),
        ("/v1/autolabel/models", get(tasks::autolabel_models)),
        ("/v1/autolabel/sam3", get(sam3_access::status)),
        ("/v1/autolabel/sam3/download", post(sam3_access::download)),
        ("/v1/autolabel/sam3/remove", post(sam3_access::remove)),
    ]
}

#[cfg(test)]
mod tests;
