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
mod tests {
    use super::super::test_util::{call, get_text, post_form, test_state_with};
    use super::*;
    use crate::server::train::runs::{QUEUE_TEST_LOCK, own_queue};
    use axum::body::Body;
    use axum::http::{Request, StatusCode, header};

    fn counted() -> Summary {
        Summary {
            counted: true,
            can_train: true,
            can_autolabel: true,
            ..Summary::default()
        }
    }

    fn key(s: &Summary) -> &'static str {
        next_step(s).key
    }

    /// Before anyone collects for weeks: the step that leads to it says that this machine cannot
    /// train, once, and says nothing of it where it can.
    #[test]
    fn turning_on_collecting_says_that_this_machine_cannot_train() {
        const NOTE: &str = "This machine cannot train, says the capability.";
        let no = Summary {
            can_train: false,
            no_training: Some(NOTE),
            ..counted()
        };
        let caught_up = Summary {
            frames_collected: 80,
            frames_reviewed: 80,
            exported_frames: 80,
            exports: 1,
            runs: 1,
            ..no.clone()
        };
        for s in [no.clone(), caught_up.clone()] {
            let n = next_step(&s);
            assert_eq!((n.label.as_str(), n.tab), ("Turn on collecting", COLLECT));
            assert_eq!(n.text.matches(NOTE).count(), 1, "{}", n.text);
            let yes = Summary {
                can_train: true,
                no_training: None,
                ..s
            };
            assert!(
                !next_step(&yes).text.contains("train"),
                "{:?}",
                next_step(&yes)
            );
        }
        // The export's own step uses the same words.
        let exported = Summary {
            runs: 0,
            ..caught_up
        };
        let n = next_step(&exported);
        assert_eq!(n.key, "cannot_train");
        assert!(n.text.contains(NOTE), "{}", n.text);
    }

    #[test]
    fn with_nothing_it_points_at_collecting_or_importing() {
        let n = next_step(&counted());
        assert_eq!(
            (n.key, n.tab, n.link.as_str()),
            ("start_collecting", COLLECT, "/train/collect")
        );
        let s = Summary {
            collecting: true,
            ..counted()
        };
        let n = next_step(&s);
        assert_eq!((n.key, n.tab), ("wait_frames", IMPORT));
    }

    /// An unplugged drive is not an empty dataset: never advice to collect or import.
    #[test]
    fn a_missing_review_folder_is_said_before_any_advice_on_frames() {
        let why = "The folder under review is not available: /v/x; connect the drive".to_string();
        let s = Summary {
            folder_problem: Some(why.clone()),
            ..Summary::default()
        };
        let n = next_step(&s);
        assert_eq!((n.key, n.tab), ("folder_missing", REVIEW));
        assert_eq!(n.text, why);
        // A running job still comes first: it is what the user can act on.
        let busy = Summary {
            job: Some(Job {
                id: "t1".to_string(),
                tab: IMPORT,
                what: "An import".to_string(),
                state: JobState::Running,
            }),
            ..s
        };
        assert_eq!(next_step(&busy).key, "job");
    }

    #[test]
    fn frames_nobody_labelled_go_to_auto_label_when_this_machine_can() {
        let s = Summary {
            frames_collected: 188,
            frames_to_review: 188,
            never_auto_labelled: 188,
            ..counted()
        };
        let n = next_step(&s);
        assert_eq!((n.key, n.tab), ("autolabel", AUTOLABEL));
        assert!(n.text.starts_with("188 frames have"), "{}", n.text);
        // Without a GPU, or for a few new frames, Review is the answer.
        let no_gpu = Summary {
            can_autolabel: false,
            ..s.clone()
        };
        assert_eq!(key(&no_gpu), "review");
        let few = Summary {
            never_auto_labelled: ENOUGH_TO_AUTOLABEL - 1,
            ..s
        };
        assert_eq!(key(&few), "review");
    }

    #[test]
    fn night_frames_nobody_auto_labelled_come_before_an_export() {
        let s = Summary {
            frames_collected: 900,
            frames_to_review: 600,
            never_auto_labelled: 600,
            night_never_auto_labelled: 50,
            ir_never_auto_labelled: 150,
            frames_reviewed: 300,
            ..counted()
        };
        let n = next_step(&s);
        assert_eq!((n.key, n.tab), ("autolabel_night", AUTOLABEL));
        assert_eq!(n.link, "/train/autolabel?scene=ir");
        assert!(
            n.text.starts_with(
                "200 night and IR frames have no proposed boxes yet (50 night, 150 IR)"
            ),
            "{}",
            n.text
        );
        // The scene with more of them is the link's.
        let night = Summary {
            night_never_auto_labelled: 151,
            ..s.clone()
        };
        assert_eq!(next_step(&night).link, "/train/autolabel?scene=night");
        // Under the floor: the export of the reviewed frames comes first.
        let few = Summary {
            ir_never_auto_labelled: ENOUGH_NIGHT_TO_AUTOLABEL - 51,
            ..s.clone()
        };
        assert_eq!(key(&few), "export");
        // Not on a machine that cannot run the labelers, and never before the dataset check's fixes.
        let no_gpu = Summary {
            can_autolabel: false,
            ..s.clone()
        };
        assert_eq!(key(&no_gpu), "export");
        let fixes = Summary {
            open_relabel_add: Some((2, 1)),
            ..s.clone()
        };
        assert_ne!(key(&fixes), "autolabel_night");
        // Nothing to review: no suggestion, whatever the counts say.
        let done = Summary {
            frames_to_review: 0,
            ..s
        };
        assert_ne!(key(&done), "autolabel_night");
    }

    #[test]
    fn frames_new_since_the_last_run_come_before_an_export() {
        let s = Summary {
            frames_collected: 900,
            frames_to_review: 600,
            never_auto_labelled: 600,
            new_never_auto_labelled: ENOUGH_NEW_TO_AUTOLABEL,
            frames_reviewed: 300,
            ..counted()
        };
        let n = next_step(&s);
        assert_eq!((n.key, n.tab), ("autolabel_new", AUTOLABEL));
        assert_eq!(n.link, "/train/autolabel");
        assert!(n.text.starts_with("200 frames arrived since"), "{}", n.text);
        let few = Summary {
            new_never_auto_labelled: ENOUGH_NEW_TO_AUTOLABEL - 1,
            ..s
        };
        assert_eq!(key(&few), "export");
    }

    #[test]
    fn the_gap_counts_frames_newer_than_the_last_run() {
        let g = AutoGap {
            night: 0,
            ir: 0,
            arrived: vec![10, 20, 20, 30],
            undated: 2,
        };
        assert_eq!(g.newer_than(None), 6, "no run yet: every one, dated or not");
        assert_eq!(g.newer_than(Some(20)), 1);
        assert_eq!(g.newer_than(Some(5)), 4);
        assert_eq!(g.newer_than(Some(30)), 0);
        let rec = |kind: TaskKind, state: RunState, created: &str| {
            serde_json::from_value::<crate::training::task::TaskRecord>(serde_json::json!({
                "id": "t", "kind": kind, "title": "t", "created": created, "state": state,
                "step": 0, "steps": 0, "percent": 0,
            }))
            .unwrap()
        };
        let tasks = [
            rec(TaskKind::Autolabel, RunState::Done, "2026-11-01T00:00:10Z"),
            rec(
                TaskKind::Autolabel,
                RunState::Failed,
                "2026-11-03T00:00:00Z",
            ),
            rec(TaskKind::Import, RunState::Done, "2026-11-04T00:00:00Z"),
            rec(TaskKind::Autolabel, RunState::Done, "2026-11-02T00:00:00Z"),
        ];
        let want = chrono::DateTime::parse_from_rfc3339("2026-11-02T00:00:00Z")
            .unwrap()
            .timestamp();
        assert_eq!(last_autolabel(&tasks), Some(want));
        assert_eq!(last_autolabel(&tasks[1..3]), None);
    }

    #[test]
    fn the_gap_walk_counts_open_frames_no_run_has_seen() {
        use crate::collect::labels::bulk::test_support::{auto_box, put_frame};
        use crate::collect::labels::{AutoRun, Frame, Status, Triage};
        let dir = scratch();
        // Named by their time (UTC, then the zone's form), and one without a stamp.
        put_frame(&dir, "20261020T010203004Z_a", None, Vec::new());
        put_frame(&dir, "20261022T010203004-0700_b", None, Vec::new());
        put_frame(&dir, "plain", None, Vec::new());
        // The labelers' marker or a review: not in the gap.
        let ran = put_frame(&dir, "c", None, Vec::new());
        let reviewed = put_frame(&dir, "e", None, Vec::new());
        // A model's marker, or auto evidence a model run left: still in it, no labelers looked.
        let model = put_frame(&dir, "f", None, Vec::new());
        put_frame(&dir, "d", None, vec![auto_box("cat", 0.4, Triage::Review)]);
        for (rel, edit) in [
            (
                &ran,
                Box::new(|f: &mut crate::collect::labels::LabelFile| {
                    f.auto_run = Some(AutoRun {
                        at: "2026-11-01T00:00:00Z".into(),
                        labeler: "mm-gdino-tiny".into(),
                        classes: Vec::new(),
                    });
                }) as Box<dyn Fn(&mut crate::collect::labels::LabelFile)>,
            ),
            (
                &reviewed,
                Box::new(|f: &mut crate::collect::labels::LabelFile| {
                    f.status = Status::Reviewed;
                    f.empty_confirmed = true;
                }),
            ),
            (
                &model,
                Box::new(|f: &mut crate::collect::labels::LabelFile| {
                    f.auto_run = Some(AutoRun {
                        at: "2026-11-01T00:00:00Z".into(),
                        labeler: "model:mine@auto".into(),
                        classes: Vec::new(),
                    });
                }),
            ),
        ] {
            let frame = Frame::resolve(&dir, rel).unwrap();
            let mut f = frame.labels().unwrap().unwrap();
            edit(&mut f);
            crate::collect::labels::write(&frame.labels, &f).unwrap();
        }
        let g = auto_gap(&dir);
        assert_eq!((g.night, g.ir), (0, 5), "{g:?}");
        assert_eq!(g.newer_than(None), 5);
        // The arrival is the name's time: 2026-10-22 08:02:03 UTC for the second frame.
        let day_21 = chrono::DateTime::parse_from_rfc3339("2026-10-21T00:00:00Z")
            .unwrap()
            .timestamp();
        assert_eq!(g.newer_than(Some(day_21)), 1);
        assert_eq!(g.newer_than(Some(i64::MAX)), 0);
    }

    #[test]
    fn frames_to_review_say_how_many_and_open_the_list_that_holds_them() {
        // 12 frames in the Review list, 20 more never sent to it: the list's count is said.
        let s = Summary {
            frames_collected: 40,
            frames_to_review: 32,
            frames_queued: 12,
            frames_not_sent: 20,
            boxes_to_review: 50,
            boxes_queued: 30,
            ..counted()
        };
        let n = next_step(&s);
        assert_eq!((n.key, n.link.as_str()), ("review", "/train/review"));
        // Every frame to review has a label file: the box count is whole, and effort is boxes.
        assert_eq!(n.text, "30 boxes on 12 frames to review.");
        let one = Summary {
            frames_queued: 1,
            boxes_queued: 1,
            ..s.clone()
        };
        assert_eq!(next_step(&one).text, "1 box on 1 frame to review.");
        // Frames with only sidecar predictions: their boxes are not counted, so frames lead.
        let unfiled = Summary {
            unfiled_queued: 2,
            ..s.clone()
        };
        assert_eq!(next_step(&unfiled).text, "12 frames (30 boxes) to review.");
        // Unfiled frames outside the list do not touch the list's count.
        let outside = Summary {
            unfiled_to_review: 2,
            ..s.clone()
        };
        assert_eq!(next_step(&outside).text, n.text);
        let no_boxes = Summary {
            boxes_queued: 0,
            ..s.clone()
        };
        assert_eq!(next_step(&no_boxes).text, "12 frames to review.");
        // Collected but never sent to review: the default list would be empty, so the link opens
        // every frame and the sentence says why.
        let n = next_step(&Summary {
            frames_queued: 0,
            boxes_queued: 0,
            frames_not_sent: 32,
            ..s
        });
        assert_eq!(n.link, "/train/review?source=all");
        assert_eq!(
            n.text,
            "32 unreviewed frames were never sent to the Review list."
        );
    }

    /// Reviewed frames, nothing left to review, few enough unexported that no export is due: what a
    /// dataset check is suggested on.
    fn checkable() -> Summary {
        Summary {
            frames_collected: 60,
            frames_reviewed: 60,
            exported_frames: 30,
            exports: 1,
            reviewed_camera_days: 2,
            ..counted()
        }
    }

    #[test]
    fn the_checks_likely_fixes_come_before_any_export_and_say_what_they_are() {
        // Enough new reviewed frames for an export and frames to review: the fixes come first.
        let s = Summary {
            frames_collected: 300,
            frames_to_review: 100,
            frames_reviewed: 60,
            open_relabel_add: Some((2, 3)),
            ..counted()
        };
        let n = next_step(&s);
        assert_eq!((n.key, n.tab), ("answer_check", REVIEW));
        assert_eq!(
            n.text,
            "The refine check found 5 likely fixes (2 wrong classes, 3 missing boxes). Answer them \
             before you export: wrong classes hurt a model most."
        );
        assert_eq!(
            (n.link.as_str(), n.label.as_str()),
            ("/train/review?auto=refine", "Answer them")
        );
        // A zero part is left out, one is singular.
        let one = Summary {
            open_relabel_add: Some((1, 0)),
            ..s.clone()
        };
        assert_eq!(
            next_step(&one).text,
            "The refine check found 1 likely fix (1 wrong class). Answer them before you export: \
             wrong classes hurt a model most."
        );
        let adds = Summary {
            open_relabel_add: Some((0, 1)),
            ..s.clone()
        };
        let t = next_step(&adds).text;
        assert!(
            t.starts_with("The refine check found 1 likely fix (1 missing box)."),
            "{t}"
        );
        assert!(!t.contains("wrong class"), "{t}");
        // Nothing open, or not counted yet: the export as before.
        for open in [Some((0, 0)), None] {
            let s = Summary {
                open_relabel_add: open,
                ..s.clone()
            };
            assert_eq!(key(&s), "export", "{open:?}");
        }
        // Nothing to export and nothing to review: still the fixes.
        let done = Summary {
            open_relabel_add: Some((0, 2)),
            ..checkable()
        };
        assert_eq!(key(&done), "answer_check");
        // A job, a missing folder and a finished model still come first.
        let model = Summary {
            unused_model: Some("m".into()),
            ..s.clone()
        };
        assert_eq!(key(&model), "benchmark_model");
        let gone = Summary {
            folder_problem: Some("gone".into()),
            ..s
        };
        assert_eq!(key(&gone), "folder_missing");
    }

    #[test]
    fn a_dataset_check_is_suggested_once_the_review_is_done_and_the_last_one_is_old() {
        let n = next_step(&checkable());
        assert_eq!((n.key, n.tab), ("run_check", REFINE));
        assert_eq!(
            n.text,
            "60 reviewed frames and no refine check yet. A check finds some wrong labels before \
             you train."
        );
        assert_eq!(
            (n.link.as_str(), n.label.as_str()),
            ("/train/refine#refine-check", "Run the check")
        );
        // A check that judged under three quarters of the reviewed frames is old: 44 of 60.
        let old = Summary {
            check_covered: Some(44),
            ..checkable()
        };
        let n = next_step(&old);
        assert_eq!(n.key, "run_check");
        assert!(
            n.text
                .starts_with("16 reviewed frames the last refine check did not judge. A check"),
            "{}",
            n.text
        );
        // 45 of 60 is three quarters: no check; the export comes next.
        let recent = Summary {
            check_covered: Some(45),
            ..checkable()
        };
        assert_eq!(key(&recent), "export");
        // Too few frames, one camera day, no GPU to train on: no check.
        for s in [
            Summary {
                frames_reviewed: crate::training::refine::MIN_FRAMES as u64 - 1,
                exported_frames: 0,
                ..checkable()
            },
            Summary {
                reviewed_camera_days: 1,
                ..checkable()
            },
            Summary {
                can_train: false,
                ..checkable()
            },
        ] {
            assert_eq!(key(&s), "export", "{s:?}");
        }
        assert_eq!(
            key(&Summary {
                frames_reviewed: crate::training::refine::MIN_FRAMES as u64,
                exported_frames: crate::training::refine::MIN_FRAMES as u64 - 1,
                ..checkable()
            }),
            "run_check"
        );
        // Frames to review come first; enough new reviewed frames for an export too.
        let review = Summary {
            frames_to_review: 5,
            ..checkable()
        };
        assert_eq!(key(&review), "review");
        let export = Summary {
            frames_reviewed: 200,
            exported_frames: 100,
            ..checkable()
        };
        assert_eq!(key(&export), "export");
        // Everything exported: the check before training.
        let exported = Summary {
            exported_frames: 60,
            ..checkable()
        };
        assert_eq!(key(&exported), "run_check");
        let checked = Summary {
            check_covered: Some(60),
            ..exported
        };
        assert_eq!(key(&checked), "train");
        // With a model trained here, the quick check.
        let quick = Summary {
            quick_model: true,
            ..checkable()
        };
        let n = next_step(&quick);
        assert_eq!(
            (n.key, n.link.as_str(), n.label.as_str()),
            ("run_check", "/train/refine#quick-check", "Quick check")
        );
        assert!(
            n.text
                .ends_with(" A quick check with a model you trained takes minutes."),
            "{}",
            n.text
        );
    }

    #[test]
    fn enough_new_reviewed_frames_come_before_more_review() {
        let s = Summary {
            frames_collected: 300,
            frames_to_review: 100,
            frames_reviewed: 60,
            ..counted()
        };
        let n = next_step(&s);
        assert_eq!((n.key, n.tab), ("export", DATASET));
        assert_eq!(n.link, "/train/dataset#export");
        // Under the bar, reviewing goes on.
        let s = Summary {
            frames_reviewed: ENOUGH_TO_EXPORT - 1,
            ..s
        };
        assert_eq!(key(&s), "review");
        // Already exported: only what is new counts.
        let s = Summary {
            frames_reviewed: 60,
            exported_frames: 55,
            exports: 1,
            ..s
        };
        assert_eq!(key(&s), "review");
    }

    #[test]
    fn nothing_left_to_review_exports_the_few_reviewed_frames() {
        let s = Summary {
            frames_collected: 8,
            frames_reviewed: 8,
            ..counted()
        };
        assert_eq!(key(&s), "export");
        assert!(next_step(&s).text.contains("8 frames reviewed"));
        let one = Summary {
            frames_reviewed: 1,
            ..s
        };
        assert!(next_step(&one).text.starts_with("1 frame reviewed"));
    }

    #[test]
    fn an_export_nothing_trained_on_goes_to_train_or_says_why_not() {
        let s = Summary {
            frames_collected: 80,
            frames_reviewed: 80,
            exported_frames: 80,
            exports: 1,
            ..counted()
        };
        assert_eq!(next_step(&s).tab, TRAIN);
        assert_eq!(key(&s), "train");
        let no = Summary {
            can_train: false,
            ..s
        };
        assert_eq!(key(&no), "cannot_train");
    }

    #[test]
    fn a_finished_model_comes_before_more_work() {
        let s = Summary {
            frames_collected: 300,
            frames_to_review: 100,
            unused_model: Some("custom-yolo26s".into()),
            ..counted()
        };
        // Not benchmarked yet: benchmark it first (the one step that leads out of the area).
        let n = next_step(&s);
        assert_eq!(
            (n.key, n.tab, n.link.as_str()),
            ("benchmark_model", BENCHMARK, "/benchmark/run")
        );
        assert!(n.text.contains("custom-yolo26s"), "{}", n.text);
        assert_eq!(n.label, "Benchmark it");
        // Benchmarked: make it the default, on its row of the Models tab.
        let n = next_step(&Summary {
            unused_benchmarked: true,
            unused_run: Some("r7".into()),
            ..s.clone()
        });
        assert_eq!(
            (n.key, n.tab, n.link.as_str()),
            ("use_model", MODELS, "/train/models#run-r7")
        );
        assert_eq!(n.label, "Make it the default");
        // A run id is always known in practice; without one the tab itself.
        let n = next_step(&Summary {
            unused_benchmarked: true,
            ..s.clone()
        });
        assert_eq!(n.link, "/train/models");
        // `/train` stays in the area: the Models tab, not the Benchmark page.
        assert_eq!(entry_link(next_step(&s)), "/train/models");
        // No benchmark file: not benchmarked. A file listing the model: benchmarked (the names
        // only, any spelling `normalize_name` folds).
        assert!(!benchmarked(
            std::path::Path::new("/no/such/config.json"),
            "m"
        ));
        let dir = std::env::temp_dir().join(format!("bop-bench-names-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = dir.join("blue_onyx_prism_config.json");
        std::fs::write(
            crate::benchmark::results_path(&cfg),
            r#"{"format": 9, "models": [{"model": "Custom-YOLO26s", "devices": []}]}"#,
        )
        .unwrap();
        assert!(benchmarked(&cfg, "custom-yolo26s"));
        assert!(!benchmarked(&cfg, "custom-rfdetr"));
        std::fs::write(crate::benchmark::results_path(&cfg), "{not json").unwrap();
        assert!(
            !benchmarked(&cfg, "custom-yolo26s"),
            "a damaged file: no results"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_benchmark_names_are_read_again_only_when_the_file_changes() {
        static CACHE: BenchmarkedCache =
            crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE);
        let reads = || BENCHMARK_READS.with(|n| n.get());
        let dir = std::env::temp_dir().join(format!("bop-bench-reads-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = dir.join("blue_onyx_prism_config.json");
        let results = crate::benchmark::results_path(&cfg);
        std::fs::write(&results, r#"{"models": [{"model": "a"}]}"#).unwrap();
        let before = reads();
        assert!(benchmarked_in(&CACHE, &cfg, "a"));
        assert_eq!(reads(), before + 1, "the first ask reads the file");
        for name in ["a", "b", "A"] {
            benchmarked_in(&CACHE, &cfg, name);
        }
        assert_eq!(reads(), before + 1, "an unchanged file is not read again");
        // Another length: read again.
        std::fs::write(&results, r#"{"models": [{"model": "a"}, {"model": "b"}]}"#).unwrap();
        assert!(benchmarked_in(&CACHE, &cfg, "b"));
        assert_eq!(reads(), before + 2);
        // Gone: not benchmarked, and the missing file is kept as such too.
        std::fs::remove_file(&results).unwrap();
        assert!(!benchmarked_in(&CACHE, &cfg, "a"));
        assert!(!benchmarked_in(&CACHE, &cfg, "a"));
        assert_eq!(reads(), before + 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn history_runs_are_counted_per_model_and_read_again_only_when_the_file_changes() {
        static CACHE: HistoryRunsCache =
            crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE);
        let reads = || HISTORY_READS.with(|n| n.get());
        let dir = std::env::temp_dir().join(format!("bop-hist-runs-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = dir.join("blue_onyx_prism_config.json");
        let history =
            crate::benchmark::history::history_path(&crate::benchmark::results_path(&cfg));
        assert_eq!(
            history_runs_in(&CACHE, &cfg, "IPcam-general"),
            None,
            "no file"
        );
        let run = |id: &str, model: &str| format!(r#"{{"run_id": "{id}", "model": "{model}"}}"#);
        std::fs::write(
            &history,
            format!(
                r#"{{"version": 1, "models": {{"IPcam-general": [{}, {}, {}], "Empty": []}}}}"#,
                run("a", "IPcam-general"),
                run("b", "IPcam-general"),
                run("c", "IPcam-general")
            ),
        )
        .unwrap();
        let before = reads();
        // Any spelling `normalize_name` folds; the answer names the file's own key.
        assert_eq!(
            history_runs_in(&CACHE, &cfg, "ipcam-general.onnx"),
            Some(("IPcam-general".to_string(), 3))
        );
        assert_eq!(history_runs_in(&CACHE, &cfg, "empty"), None, "no runs kept");
        assert_eq!(history_runs_in(&CACHE, &cfg, "other"), None);
        assert_eq!(reads(), before + 1, "an unchanged file is read once");
        std::fs::write(&history, "{not json").unwrap();
        assert_eq!(
            history_runs_in(&CACHE, &cfg, "IPcam-general"),
            None,
            "a damaged file: no runs"
        );
        assert_eq!(reads(), before + 2);
        // History's rules: entries without `run_id` / `model` are dropped, a model whose history
        // is not a list drops only that model.
        std::fs::write(
            &history,
            format!(
                r#"{{"version": 1, "models": {{"a": [{{}}, {{}}], "b": [{}, {{}}], "c": "x"}}}}"#,
                run("r1", "b")
            ),
        )
        .unwrap();
        assert_eq!(history_runs_in(&CACHE, &cfg, "a"), None, "no entry loads");
        assert_eq!(
            history_runs_in(&CACHE, &cfg, "b"),
            Some(("b".to_string(), 1)),
            "the entry that loads"
        );
        assert_eq!(history_runs_in(&CACHE, &cfg, "c"), None, "not a list");
        // A later format is no history this build reads (History ignores it too).
        std::fs::write(
            &history,
            format!(
                r#"{{"version": 99, "models": {{"b": [{}]}}}}"#,
                run("r1", "b")
            ),
        )
        .unwrap();
        assert_eq!(history_runs_in(&CACHE, &cfg, "b"), None, "a newer format");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_job_comes_first_and_names_its_tab() {
        let s = Summary {
            frames_to_review: 5,
            unused_model: Some("m".into()),
            job: Some(Job {
                id: "t2".to_string(),
                what: "An import".to_string(),
                tab: IMPORT,
                state: JobState::Paused,
            }),
            ..counted()
        };
        let n = next_step(&s);
        assert_eq!((n.key, n.link.as_str()), ("job", "/train/jobs#job-t2"));
        assert_eq!(n.tab, JOBS);
        assert!(n.text.contains("An import is paused"), "{}", n.text);
    }

    /// A queued job is said queued (it read "running"), and the rail's counts cover every job.
    #[test]
    fn a_queued_job_is_said_queued() {
        let rec = |id: &str, s: RunState| {
            runs::tests::record(
                id,
                crate::training::dataset::SceneFilter::default(),
                None,
                s,
                None,
            )
        };
        let job = current_job(&[rec("q", RunState::Queued)], &[]).unwrap();
        assert_eq!(job.state, JobState::Queued);
        let n = next_step(&Summary {
            job: Some(job),
            ..counted()
        });
        assert!(n.text.starts_with("Training is queued."), "{}", n.text);
        let all = [
            rec("d", RunState::Done),
            rec("q", RunState::Queued),
            rec("p", RunState::Paused),
            rec("r", RunState::Running),
        ];
        assert_eq!(current_job(&all, &[]).unwrap().state, JobState::Running);
        let list = jobs::view(&all, &[], &|_| None, &jobs::Beside::default());
        assert_eq!(
            job_counts(&list),
            JobCounts {
                running: 1,
                paused: 1,
                queued: 1
            }
        );
    }

    #[test]
    fn a_failed_run_is_named_once_the_frames_are_done() {
        let s = Summary {
            frames_collected: 80,
            frames_reviewed: 80,
            exported_frames: 80,
            exports: 1,
            runs: 1,
            last_run_failed: true,
            ..counted()
        };
        assert_eq!(key(&s), "run_failed");
    }

    #[test]
    fn with_everything_done_it_says_so() {
        let s = Summary {
            frames_collected: 80,
            frames_reviewed: 80,
            exported_frames: 80,
            exports: 1,
            runs: 1,
            models: 1,
            ..counted()
        };
        assert_eq!(key(&s), "done");
        assert!(next_step(&s).text.contains("Turn on collecting"));
        let on = Summary {
            collecting: true,
            ..s
        };
        assert_eq!(key(&on), "done");
        assert!(!next_step(&on).text.contains("Turn on"));
    }

    #[test]
    fn while_counting_it_does_not_guess() {
        let s = Summary {
            counted: false,
            frames_collected: 5000,
            ..counted()
        };
        assert_eq!(key(&s), "counting");
        // Nothing collected and collection off needs no count.
        let s = Summary {
            counted: false,
            ..counted()
        };
        assert_eq!(key(&s), "start_collecting");
    }

    #[test]
    fn every_link_is_a_tab_of_the_area() {
        for s in [
            counted(),
            Summary {
                frames_to_review: 3,
                ..counted()
            },
            Summary {
                frames_reviewed: 3,
                ..counted()
            },
            Summary {
                open_relabel_add: Some((1, 1)),
                ..checkable()
            },
            checkable(),
            Summary {
                quick_model: true,
                ..checkable()
            },
            Summary {
                unused_model: Some("m".into()),
                ..counted()
            },
            Summary {
                unused_model: Some("m".into()),
                unused_run: Some("r1".into()),
                unused_benchmarked: true,
                ..counted()
            },
        ] {
            let n = next_step(&s);
            // The one step that leads out of the area: the Benchmark page.
            if n.tab == BENCHMARK {
                assert_eq!(n.link, "/benchmark/run");
                continue;
            }
            assert!(n.link.starts_with(&format!("/train/{}", n.tab)), "{n:?}");
            assert!(TABS.iter().any(|(t, _)| *t == n.tab));
        }
    }

    #[test]
    fn the_jobs_forms_land_on_their_tab() {
        assert_eq!(jobs_tab(Some("import"), TRAIN), IMPORT);
        assert_eq!(jobs_tab(Some("models"), TRAIN), MODELS);
        assert_eq!(jobs_tab(Some("refine"), TRAIN), REFINE);
        assert_eq!(jobs_tab(Some("jobs"), TRAIN), JOBS);
        assert_eq!(jobs_tab(None, MODELS), MODELS);
        assert_eq!(jobs_tab(Some("../x"), TRAIN), TRAIN);
        assert_eq!(jobs_tab(Some("review"), TRAIN), TRAIN);
    }

    #[test]
    fn every_kind_of_task_has_its_tab() {
        assert_eq!(task_tab(TaskKind::Import), IMPORT);
        assert_eq!(task_tab(TaskKind::Autolabel), AUTOLABEL);
        assert_eq!(task_tab(TaskKind::Overlaps), AUTOLABEL);
        assert_eq!(task_tab(TaskKind::Refine), REFINE);
        // The strip's job link opens the job's row in the Jobs tab's history.
        let s = Summary {
            job: Some(Job {
                id: "c1".to_string(),
                what: "A refine check".to_string(),
                tab: task_tab(TaskKind::Refine),
                state: JobState::Running,
            }),
            ..counted()
        };
        let n = next_step(&s);
        assert_eq!(n.link, "/train/jobs#job-c1");
    }

    #[test]
    fn export_rows_read_the_report_and_survive_without_one() {
        use crate::collect::labels::export::export_when_in;
        let dir = scratch();
        let e = dir.join("20261106T064704883Z");
        std::fs::create_dir_all(&e).unwrap();
        std::fs::write(
            e.join("export.json"),
            r#"{"frames":26,"train":17,"val":9,"formats":["yolo","benchmark"],
                "per_class":{"bicycle":1,"person":27}}"#,
        )
        .unwrap();
        let r = export_row(&e);
        assert_eq!(
            export_when_in(crate::clock::Zone::Utc, "20261106T064704883Z"),
            "2026-11-06 06:47 UTC"
        );
        let la: crate::clock::Zone = "America/Los_Angeles".parse().unwrap();
        assert_eq!(
            export_when_in(la, "20261106T064704883Z"),
            "2026-11-05 22:47 PST"
        );
        assert_eq!(
            export_when_in(la, "20261105T224704883-0800"),
            "2026-11-05 22:47 PST"
        );
        assert_eq!(export_when_in(la, "my-export"), "my-export");
        assert!(r.when.starts_with("2026-11-0"), "{}", r.when);
        assert_eq!(r.frames, Some(26));
        assert_eq!(r.split, "17 train, 9 held out");
        assert_eq!(r.classes, "person 27, bicycle 1");
        assert_eq!(r.formats, "yolo, benchmark");
        let plain = dir.join("my-export");
        std::fs::create_dir_all(&plain).unwrap();
        let r = export_row(&plain);
        assert_eq!((r.when.as_str(), r.frames), ("my-export", None));
        assert!(r.split.is_empty() && r.classes.is_empty());
    }

    #[test]
    fn coverage_lists_classes_by_boxes_and_folds_the_cameras_past_the_limit() {
        let mut t = Tally::default();
        let mut person = queue::ClassCoverage {
            boxes: 12,
            ..Default::default()
        };
        person.by_scene.insert("day".into(), 9);
        person.by_scene.insert("ir".into(), 3);
        for i in 0..10 {
            person
                .by_camera
                .insert(format!("cam{i}"), if i < 2 { 2 } else { 1 });
        }
        t.coverage.insert("person".into(), person);
        t.coverage.insert(
            "car".into(),
            queue::ClassCoverage {
                boxes: 1,
                by_scene: [("night".to_string(), 1)].into(),
                by_camera: [("cam0".to_string(), 1)].into(),
            },
        );
        let one = |n: u64, cam: &str| queue::ClassCoverage {
            boxes: n,
            by_scene: [("day".to_string(), n)].into(),
            by_camera: [(cam.to_string(), n)].into(),
        };
        // Spellings of one class merge into the list's; classes off the list and hidden ones
        // count nowhere, as an export and the Refine tab's Coverage card count them.
        t.coverage.insert("motorbike".into(), one(2, "cam0"));
        t.coverage.insert("motorcycle".into(), one(1, "cam1"));
        t.coverage.insert("toilet".into(), one(5, "cam0"));
        t.coverage.insert("dog".into(), one(4, "cam0"));
        let classes: Vec<String> = ["person", "car", "motorcycle", "dog"]
            .iter()
            .map(|c| (*c).to_string())
            .collect();
        let hidden = vec!["dog".to_string()];
        let wanted = crate::collect::labels::bulk::Wanted {
            classes: &classes,
            hidden: &hidden,
        };
        let merged = wanted_coverage(&t, &wanted);
        assert_eq!(
            merged.keys().map(String::as_str).collect::<Vec<_>>(),
            ["car", "motorcycle", "person"]
        );
        assert_eq!(merged["motorcycle"].boxes, 3);
        assert_eq!(merged["motorcycle"].by_camera["cam0"], 2);
        let (rows, cameras, other) = coverage(&merged);
        assert_eq!(rows[0].class, "person");
        assert_eq!(rows[0].scenes, vec![9, 0, 3], "{SCENES:?}");
        assert_eq!(cameras.len(), COVERAGE_CAMERAS);
        assert!(other);
        assert_eq!(rows[0].other, 2);
        assert_eq!(rows[1].class, "motorcycle");
        assert_eq!(rows[2].scenes, vec![0, 1, 0]);
    }

    /// The tabs' URLs as a server sees them.
    const PAGES: [(&str, &str); 9] = [
        ("/train/collect", "collect"),
        ("/train/import", "import"),
        ("/train/autolabel", "autolabel"),
        ("/train/review", "review"),
        ("/train/refine", "refine"),
        ("/train/dataset", "dataset"),
        ("/train/train", "train"),
        ("/train/models", "models"),
        ("/train/jobs", "jobs"),
    ];

    /// A folder of its own for a test (under the system's temp folder).
    fn scratch() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bo_area_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A state whose dataset, training and download folders are `dir`'s.
    fn state_in(dir: &Path) -> Arc<AppState> {
        let dir = dir.to_path_buf();
        test_state_with(move |c| {
            c.download_dir = Some(dir.clone());
            c.collect.dir = Some(dir.join("dataset"));
            c.training.dir = Some(dir.join("training"));
        })
    }

    /// Finishes the first walk of `state`'s review folder: `GET /train` waits 400 ms for it and
    /// the summary not at all, a busy machine can take longer, and what is kept is answered at
    /// once however old.
    fn walk_finished(state: &AppState) {
        let config = state.config_read().clone();
        let dir = config.collect.resolved_review_dir(&config.data_root());
        assert!(
            tally_of(&dir, Duration::from_secs(60)).is_some(),
            "no walk of {} in 60 s",
            dir.display()
        );
    }

    /// QA-237: the strip's words for each job kind, derived from [`TaskKind::noun`], read as they
    /// did when each was written out.
    #[test]
    fn each_job_kind_is_named_with_its_article() {
        let words: Vec<String> = [
            TaskKind::Import,
            TaskKind::Autolabel,
            TaskKind::Overlaps,
            TaskKind::Refine,
        ]
        .into_iter()
        .map(|k| with_article(k.noun()))
        .collect();
        assert_eq!(
            words,
            [
                "An import",
                "An auto-label run",
                "An overlap check",
                "A refine check"
            ]
        );
    }

    #[test]
    fn the_size_floor_line_names_the_floor_or_is_absent() {
        use crate::collect::labels::SizeFloor;
        let line = |px: f32, input: u32| size_floor_line(Some(SizeFloor { px, input }));
        assert_eq!(
            line(10.0, 384).as_deref(),
            Some(
                "Size floor: objects under 10 px at 384 are exported as ignore regions (out of the \
                 YOLO labels, listed in ignore.json, marked difficult in COCO), while the \
                 X-AnyLabeling format keeps them as boxes."
            )
        );
        // The f32's tail is dropped, as the Refine tab prints it.
        assert!(line(7.3, 640).unwrap().contains("under 7.3 px at 640"));
        assert!(line(7.25, 640).unwrap().contains("under 7.25 px at 640"));
        assert_eq!(size_floor_line(None), None);
        assert_eq!(line(0.0, 384), None, "a floor that is off says nothing");
        assert_eq!(line(10.0, 0), None);
    }

    #[tokio::test]
    async fn the_export_card_has_the_open_suggestions_line_and_the_saved_floor() {
        let dir = scratch();
        let state = state_in(&dir);
        let (s, html) = get_text(&state, "/train/dataset").await;
        assert_eq!(s, StatusCode::OK);
        // The line is there for the script to fill, hidden, before the Export button; no floor,
        // no floor line.
        let open = html.find("id=\"export-open\"").expect("open line");
        let button = html
            .find("<button type=\"submit\">Export</button>")
            .unwrap();
        assert!(open < button);
        assert!(html[open..button].contains("hidden"));
        assert!(!html.contains("id=\"export-size-floor\""));
        assert!(!html.contains("Size floor:"));
        // A saved floor shows, before the button too.
        let dir2 = scratch();
        let state = {
            let dir = dir2.clone();
            test_state_with(move |c| {
                c.download_dir = Some(dir.clone());
                c.collect.dir = Some(dir.join("dataset"));
                c.training.dir = Some(dir.join("training"));
                c.collect.size_floor = Some(crate::collect::labels::SizeFloor {
                    px: 10.0,
                    input: 384,
                });
            })
        };
        let (_, html) = get_text(&state, "/train/dataset").await;
        let at = html.find("id=\"export-size-floor\"").expect("floor line");
        let button = html
            .find("<button type=\"submit\">Export</button>")
            .unwrap();
        assert!(at < button);
        assert!(html.contains(
            "Size floor: objects under 10 px at 384 are exported as ignore regions (out of the \
             YOLO labels, listed in ignore.json, marked difficult in COCO), while the \
             X-AnyLabeling format keeps them as boxes."
        ));
        assert!(html.contains("/static/train-dataset.js?v="));
    }

    /// Review round 1 of P1: with the folder under review missing, what the reviewed boxes cover is not
    /// known, not "none yet".
    #[tokio::test]
    async fn the_coverage_of_a_missing_folder_is_not_known() {
        for review in [true, false] {
            let dir = scratch();
            let gone = dir.join("drive").join("dataset");
            let state = {
                let (dir, gone) = (dir.clone(), gone.clone());
                test_state_with(move |c| {
                    c.download_dir = Some(dir.clone());
                    c.training.dir = Some(dir.join("training"));
                    if review {
                        c.collect.review_dir = Some(gone);
                    } else {
                        c.collect.dir = Some(gone);
                    }
                })
            };
            let (s, html) = get_text(&state, "/train/dataset").await;
            assert_eq!(s, StatusCode::OK);
            assert!(!html.contains("No reviewed boxes yet"), "{html}");
            assert!(
                html.contains("Not known while the folder under review is not available"),
                "{html}"
            );
            assert!(!gone.exists());
        }
    }

    #[tokio::test]
    async fn a_saved_folder_is_trained_on_as_saved_and_a_missing_one_not_at_all() {
        let dir = scratch();
        std::fs::create_dir_all(dir.join("mine")).unwrap();
        let state = {
            let dir = dir.clone();
            test_state_with(move |c| {
                c.download_dir = Some(dir.clone());
                c.collect.dir = Some(dir.join("dataset"));
                c.training.dir = Some(dir.join("training"));
                c.training.datasets = vec!["mine".into(), "gone".into()];
            })
        };
        let (_, html) = get_text(&state, "/train/dataset").await;
        // The relative path as saved: the Train tab ticks that row, never a second spelling.
        assert!(
            html.contains("href=\"/train/train?dataset=mine\""),
            "{html}"
        );
        assert_eq!(html.matches(">Train on it</a>").count(), 1, "{html}");
        assert!(html.contains("folder missing"));
    }
    async fn status_and_location(state: &Arc<AppState>, url: &str) -> (StatusCode, String) {
        let (s, h, _) = call(state, Request::get(url).body(Body::empty()).unwrap()).await;
        let at = h
            .get(header::LOCATION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_string();
        (s, at)
    }

    #[tokio::test]
    async fn train_goes_to_the_tab_of_the_next_step() {
        let dir = scratch();
        let state = state_in(&dir);
        let _queue = own_queue(&state).await;
        walk_finished(&state);
        let (s, at) = status_and_location(&state, "/train").await;
        assert_eq!(s, StatusCode::TEMPORARY_REDIRECT);
        assert_eq!(at, "/train/collect");
    }

    #[tokio::test]
    async fn the_summary_route_answers_counts_and_a_next_step() {
        let dir = scratch();
        let state = state_in(&dir);
        let _queue = own_queue(&state).await;
        walk_finished(&state);
        let (s, body) = get_text(&state, "/v1/train/summary").await;
        assert_eq!(s, StatusCode::OK);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["success"], true);
        assert_eq!(v["summary"]["counted"], true, "{v}");
        assert_eq!(v["summary"]["frames_to_review"], 0);
        assert_eq!(v["next"]["key"], "start_collecting");
        assert_eq!(v["next"]["link"], "/train/collect");
    }

    #[tokio::test]
    async fn the_jobs_route_answers_with_no_queue_yet() {
        let dir = scratch();
        let state = state_in(&dir);
        let (s, body) = get_text(&state, "/v1/train/jobs").await;
        assert_eq!(s, StatusCode::OK);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["success"], true);
        assert!(v["jobs"]["active"].is_array(), "{v}");
        assert!(v["jobs"]["queued"].is_array(), "{v}");
    }

    #[tokio::test]
    async fn the_jobs_tab_says_when_nothing_runs_and_every_tab_links_to_it() {
        let dir = scratch();
        let state = state_in(&dir);
        let (s, html) = get_text(&state, "/train/jobs").await;
        assert_eq!(s, StatusCode::OK);
        assert!(html.contains(r#"id="train-jobs-empty""#), "{html}");
        assert!(html.contains(r#"id="train-jobs""#), "{html}");
        for (url, _) in PAGES {
            let (_, page) = get_text(&state, url).await;
            assert!(page.contains(r#"<a href="/train/jobs""#), "{url}");
            // A running or paused job shows on the rail's Jobs item (shell.js).
            assert!(page.contains(r#"data-badge="jobs""#), "{url}");
        }
    }

    #[tokio::test]
    async fn every_tab_renders_with_its_assets_and_the_nav_marks_it() {
        let dir = scratch();
        let state = state_in(&dir);
        for (url, tab) in PAGES {
            let (s, html) = get_text(&state, url).await;
            assert_eq!(s, StatusCode::OK, "{url}");
            assert!(html.contains("href=\"/train/collect\""), "{url}: rail");
            assert!(
                html.contains(&format!("<a href=\"{url}\" aria-current=\"page\">")),
                "{url}: its rail item"
            );
            assert!(html.contains(&format!("id=\"train-strip\" data-tab=\"{tab}\"")));
            let mut rest = html.as_str();
            let mut seen = 0;
            while let Some(i) = rest.find("/static/") {
                rest = &rest[i..];
                let end = rest.find('"').unwrap();
                let (path, after) = rest.split_at(end);
                rest = after;
                let tag = crate::server::pages::asset_tag();
                assert!(
                    path.ends_with(&format!("?v={tag}")),
                    "{url}: {path} has no tag"
                );
                let (s, _) = get_text(&state, path).await;
                assert_eq!(s, StatusCode::OK, "{url}: {path}");
                seen += 1;
            }
            assert!(seen >= 3, "{url}: {seen} assets");
        }
    }

    /// What a tab must and must not hold: the split of the old pages.
    #[tokio::test]
    async fn each_tab_holds_its_own_content() {
        let dir = scratch();
        let state = state_in(&dir);
        let cases: [(&str, &[&str], &[&str]); 9] = [
            (
                "/train/collect",
                &["action=\"/train/collect/settings\"", "name=\"enabled\""],
                &["id=\"rv-export\"", "id=\"import-form\""],
            ),
            (
                "/train/import",
                &["id=\"import-form\"", "id=\"jobs\""],
                &["id=\"autolabel-form\"", "id=\"train\""],
            ),
            (
                "/train/autolabel",
                &["id=\"autolabel-form\"", "id=\"jobs\"", "id=\"al-advanced\""],
                &["id=\"import-form\"", "id=\"train\""],
            ),
            (
                "/train/review",
                &[
                    "id=\"rv-canvas\"",
                    "id=\"rv-filters\"",
                    "id=\"rv-bulk\"",
                    "id=\"rv-autolabel-link\"",
                ],
                &[
                    "id=\"rv-autolabel\"",
                    "id=\"rv-export\"",
                    "id=\"rv-classes\"",
                    "id=\"jobs\"",
                ],
            ),
            (
                "/train/refine",
                &[
                    "id=\"refine-form\"",
                    "id=\"refine-findings\"",
                    "id=\"refine-coverage\"",
                    "id=\"jobs\"",
                ],
                &["id=\"rv-canvas\"", "id=\"autolabel-form\""],
            ),
            (
                "/train/dataset",
                &[
                    "id=\"rv-export\"",
                    "id=\"rv-import\"",
                    "id=\"rv-classes\"",
                    "id=\"coverage\"",
                ],
                &["id=\"rv-canvas\"", "id=\"jobs\""],
            ),
            (
                "/train/train",
                &["id=\"train\"", "id=\"jobs\"", "id=\"train-advanced\""],
                &["id=\"import-form\"", "id=\"use\""],
            ),
            (
                "/train/models",
                &["id=\"use\""],
                &["id=\"train\"", "id=\"autolabel-form\"", "id=\"jobs\""],
            ),
            (
                "/train/jobs",
                &["id=\"train-jobs\"", "id=\"history\""],
                &["id=\"use\"", "id=\"train\"", "id=\"jobs\""],
            ),
        ];
        for (url, has, hasnt) in cases {
            let (_, html) = get_text(&state, url).await;
            for h in has {
                assert!(html.contains(h), "{url} should hold {h}");
            }
            for h in hasnt {
                assert!(!html.contains(h), "{url} should not hold {h}");
            }
        }
    }

    /// A form's answer is the tab it belongs to, whichever address it posted to.
    #[tokio::test]
    async fn forms_answer_with_their_tab() {
        // These forms reach `training::service`, which moves the process's queue to this test's
        // folder and would replace the jobs another test is waiting on.
        let _queue = QUEUE_TEST_LOCK.lock().await;
        let dir = scratch();
        let state = state_in(&dir);
        let on_tab = |html: &str, tab: &str| html.contains(&format!("data-tab=\"{tab}\""));
        for (url, form, tab) in [
            ("/train/train/queue", "dataset=%2Fx", "train"),
            ("/train/train/datasets", "add=%2Fno%2Fsuch", "train"),
            ("/train/import/start", "source=path", "import"),
            ("/train/autolabel/start", "mode=model", "autolabel"),
            ("/train/models/use", "id=nope&role=night", "models"),
            ("/train/models/revert", "forget=1", "models"),
            ("/train/jobs/cancel", "id=nope", "train"),
            ("/train/jobs/cancel", "id=nope&tab=import", "import"),
            ("/train/jobs/pause", "id=nope&tab=autolabel", "autolabel"),
            ("/train/jobs/remove", "id=nope&tab=models", "models"),
            ("/train/collect/settings", "enabled=on&max_gb=0", "collect"),
        ] {
            let (_, _, b) = call(&state, post_form(url, form, true)).await;
            let html = String::from_utf8(b).unwrap();
            assert!(on_tab(&html, tab), "{url} {form}: not on {tab}");
        }
    }

    #[test]
    fn a_walk_answers_and_is_kept_while_the_next_one_runs() {
        let dir = scratch();
        let first = tally_of(&dir, Duration::from_secs(60)).expect("a walk of an empty folder");
        assert_eq!(first.frames, 0);
        // Kept: the same answer, no new walk needed.
        let again = tally_of(&dir, Duration::ZERO).unwrap();
        assert!(Arc::ptr_eq(&first, &again));
        // Past its time it still answers at once, while a new walk runs behind it.
        let old = Instant::now().checked_sub(Duration::from_secs(60)).unwrap();
        if let Some(k) = KEPT.lock_recover().get_mut(&dir) {
            k.done.as_mut().unwrap().0 = old;
        }
        let stale = tally_of(&dir, Duration::ZERO).unwrap();
        assert!(Arc::ptr_eq(&first, &stale));
    }

    /// QA-092: a walk whose thread the OS refuses leaves the folder not walking, so the next ask
    /// starts one (it stayed "counting" until a restart, and the handler panicked).
    #[test]
    fn a_walk_whose_thread_fails_to_start_is_tried_again() {
        let dir = scratch();
        let refused: SpawnWalk = |_| Err(std::io::Error::other("no threads left"));
        assert!(walked_with(&dir, Duration::from_secs(1), Duration::ZERO, refused).is_none());
        assert!(!KEPT.lock_recover().get(&dir).unwrap().walking);
        let w =
            walked_with(&dir, Duration::from_secs(60), Duration::ZERO, spawn_walk).expect("walked");
        assert_eq!(w.0.frames, 0);
    }

    /// The rail's asks off the Train tabs ([`RAIL_GAP`]): an answer younger than the gap serves
    /// without a walk, past [`keep_for`] and after a rescan too (whose mark stays for a Train
    /// tab's ask); an older one starts a walk.
    #[test]
    fn a_rail_ask_walks_at_most_once_per_gap() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static STARTS: AtomicUsize = AtomicUsize::new(0);
        // Counts the walk without running it (it would wait for the lock `walked_with` holds).
        let counting: SpawnWalk = |_| {
            STARTS.fetch_add(1, Ordering::SeqCst);
            Ok(())
        };
        let dir = scratch();
        let first = tally_of(&dir, Duration::from_secs(60)).expect("walked");
        // The kept answer made `secs` ago, no walk running.
        let made_ago = |secs: u64| {
            let mut kept = KEPT.lock_recover();
            let k = kept.get_mut(&dir).unwrap();
            k.walking = false;
            k.done.as_mut().unwrap().0 = Instant::now()
                .checked_sub(Duration::from_secs(secs))
                .unwrap();
        };
        let walks = |gap: Duration| {
            let before = STARTS.load(Ordering::SeqCst);
            let w = walked_with(&dir, Duration::ZERO, gap, counting).expect("kept");
            assert!(Arc::ptr_eq(&w.0, &first), "the kept answer serves");
            STARTS.load(Ordering::SeqCst) - before
        };
        made_ago(60); // past keep_for of a quick walk (10 s)
        assert_eq!(walks(RAIL_GAP), 0, "a rail ask inside the gap");
        assert_eq!(walks(Duration::ZERO), 1, "a Train tab's ask");
        made_ago(60);
        forget_tally(&dir);
        assert_eq!(walks(RAIL_GAP), 0, "a rescan waits for the gap");
        assert!(
            KEPT.lock_recover().get(&dir).unwrap().redo,
            "its mark stays"
        );
        assert_eq!(walks(Duration::ZERO), 1, "for a Train tab's ask");
        made_ago(RAIL_GAP.as_secs() + 1);
        assert_eq!(walks(RAIL_GAP), 1, "past the gap");
        KEPT.lock_recover().get_mut(&dir).unwrap().walking = false;
    }

    /// A rescan: the kept answer still serves at once, a new walk starts; one running at the
    /// drop is not taken as fresh.
    #[test]
    fn a_forgotten_tally_is_walked_again_and_serves_meanwhile() {
        let dir = scratch();
        let first = tally_of(&dir, Duration::from_secs(60)).unwrap();
        forget_tally(&dir);
        let served = tally_of(&dir, Duration::ZERO).unwrap();
        assert!(Arc::ptr_eq(&first, &served), "served while the walk runs");
        let walk_in = |was: &Arc<Tally>| {
            let until = Instant::now() + Duration::from_secs(30);
            loop {
                {
                    let kept = KEPT.lock_recover();
                    let k = kept.get(&dir).unwrap();
                    let now = k.done.as_ref().map(|d| d.2.0.clone()).unwrap();
                    if !k.walking && !Arc::ptr_eq(&now, was) {
                        return now;
                    }
                }
                assert!(Instant::now() < until, "no new walk");
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        let second = walk_in(&first);
        // A drop while a walk runs: its answer lands, and is not fresh.
        KEPT.lock_recover().get_mut(&dir).unwrap().walking = true;
        forget_tally(&dir);
        KEPT.lock_recover().get_mut(&dir).unwrap().walking = false;
        tally_of(&dir, Duration::ZERO).unwrap();
        let third = walk_in(&second);
        // Walked after the drop: fresh, kept.
        let again = tally_of(&dir, Duration::ZERO).unwrap();
        assert!(Arc::ptr_eq(&third, &again));
    }

    /// RA-099: other folders' answers past their time go, at most [`KEPT_MAX`] folders stay
    /// (the oldest answers go first), and neither the asked folder nor one being walked is ever
    /// dropped.
    #[test]
    fn kept_walks_are_pruned_but_never_the_asked_or_a_walking_one() {
        let now = Instant::now();
        let ago = |s: u64| now.checked_sub(Duration::from_secs(s)).unwrap();
        let walked = || (Arc::new(Tally::default()), Arc::new(AutoGap::default()));
        let done = |at: Instant| Kept {
            done: Some((at, Duration::from_millis(5), walked())),
            ..Kept::default()
        };
        let p = |n: &str| PathBuf::from(n);
        let mut kept = BTreeMap::new();
        kept.insert(p("asked"), done(ago(600)));
        kept.insert(p("stale"), done(ago(600)));
        kept.insert(
            p("walking"),
            Kept {
                walking: true,
                ..done(ago(600))
            },
        );
        kept.insert(p("failed"), Kept::default());
        kept.insert(p("fresh"), done(ago(1)));
        prune_kept(&mut kept, Path::new("asked"), now, KEPT_MAX);
        let names: Vec<_> = kept.keys().cloned().collect();
        assert_eq!(names, [p("asked"), p("fresh"), p("walking")]);

        // Past the cap: the oldest answers go, the asked and walking ones stay.
        for i in 0..6 {
            kept.insert(p(&format!("f{i}")), done(ago(9 - i)));
        }
        prune_kept(&mut kept, Path::new("asked"), now, KEPT_MAX);
        assert_eq!(kept.len(), KEPT_MAX);
        assert!(kept.contains_key(&p("asked")) && kept.contains_key(&p("walking")));
        assert!(kept.contains_key(&p("fresh")), "the newest answer");
        assert!(kept.contains_key(&p("f5")), "the next newest");

        // Every other entry walking: over the cap rather than drop one.
        let mut busy: BTreeMap<PathBuf, Kept> = (0..6)
            .map(|i| {
                (
                    p(&format!("w{i}")),
                    Kept {
                        walking: true,
                        ..Kept::default()
                    },
                )
            })
            .collect();
        prune_kept(&mut busy, Path::new("w0"), now, KEPT_MAX);
        assert_eq!(busy.len(), 6);
    }

    #[test]
    fn slow_walks_are_kept_longer() {
        assert_eq!(keep_for(Duration::from_millis(5)), Duration::from_secs(10));
        assert_eq!(keep_for(Duration::from_secs(3)), Duration::from_secs(60));
    }

    /// Rescan folder sits in the folder form, after its submit button, as a plain button (Enter
    /// in the path still submits "Review this folder"), with no inline handler or style.
    #[tokio::test]
    async fn the_review_tab_has_its_rescan_button_in_the_folder_form() {
        let dir = scratch();
        let state = state_in(&dir);
        let (_, html) = get_text(&state, "/train/review").await;
        let form = html
            .find("<form id=\"rv-folder\"")
            .expect("the folder form");
        let end = form + html[form..].find("</form>").unwrap();
        let button = html.find("id=\"rv-rescan\"").expect("the rescan button");
        assert!(form < button && button < end, "inside #rv-folder");
        assert_eq!(html.matches("id=\"rv-rescan\"").count(), 1);
        let submit = form + html[form..end].find("type=\"submit\"").unwrap();
        assert!(submit < button, "after the submit button");
        let open = html[..button].rfind('<').unwrap();
        let tag = &html[open..button + html[button..].find('>').unwrap()];
        assert!(tag.starts_with("<button type=\"button\""), "{tag}");
        assert!(!tag.contains(" on") && !tag.contains("style="), "{tag}");
        assert!(html[button..end].contains(">Rescan folder</button>"));
    }

    #[tokio::test]
    async fn the_advanced_sections_start_closed() {
        let dir = scratch();
        let state = state_in(&dir);
        let (_, html) = get_text(&state, "/train/autolabel").await;
        assert!(html.contains("<details class=\"tr-more\" id=\"al-advanced\">"));
        let (_, html) = get_text(&state, "/train/train").await;
        assert!(html.contains("<details class=\"tr-more\" id=\"train-advanced\">"));
        let (_, html) = get_text(&state, "/train/collect").await;
        assert!(html.contains("<details class=\"tr-more\" id=\"collect-advanced\">"));
        let (_, html) = get_text(&state, "/train/review").await;
        // Review's help is one line and its colours a legend under the frame, nothing to open.
        assert!(html.contains("<p class=\"rv-help muted\">"));
        assert!(html.contains("<p class=\"rv-legend\" role=\"group\""));
        assert!(html.contains("<details class=\"card rv-bulk\" id=\"rv-bulk\">"));
        assert!(html.contains("<details id=\"rv-stats\" class=\"rv-stats\">"));
    }
}
