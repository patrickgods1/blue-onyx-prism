//! `GET /v1/train/summary`: the strip's counts gathered from the kept walk, the runs and jobs, the
//! exports, the refine check and the benchmark's files ([`summary_of`]). The names in `benchmark.json`
//! and the runs in `benchmark-history.json` are kept per file stamp, since the route is polled.

use super::counts::{RAIL_GAP, spawn_walk, walked_with};
use super::next_step::{Job, JobCounts, JobState, Summary, next_step};
use super::{TRAIN, export_row, jobs, task_tab};
use crate::collect::CollectSettings;
use crate::collect::labels::queue::Tally;
use crate::server::{AppState, blocking, form, refine, review};
use crate::training::service::{RunRecord, RunState};
use crate::training::task::TaskKind;
use axum::Json;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// `noun` with its indefinite article, starting a sentence: "An auto-label run", "A dataset
/// check".
pub(super) fn with_article(noun: &str) -> String {
    let article = if noun.starts_with(['a', 'e', 'i', 'o', 'u']) {
        "An"
    } else {
        "A"
    };
    format!("{article} {noun}")
}

/// The job the strip names: a running one, else a paused one, else the first queued; training
/// before the rest.
pub(super) fn current_job(
    runs: &[RunRecord],
    tasks: &[crate::training::task::TaskRecord],
) -> Option<Job> {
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
pub(super) fn job_counts(list: &jobs::Jobs) -> JobCounts {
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
pub(super) fn benchmarked(config_path: &Path, name: &str) -> bool {
    benchmarked_in(&BENCHMARKED, config_path, name)
}

/// The normalized model names of a `benchmark.json`, keyed by its path and stamp.
pub(super) type BenchmarkedCache = crate::benchmark::search::IdleCache<
    (PathBuf, crate::benchmark::search::FileStamp),
    Arc<std::collections::BTreeSet<String>>,
>;

/// The process's [`benchmarked`] names (one file: the config's).
static BENCHMARKED: BenchmarkedCache =
    crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE);

/// [`benchmarked`] with the cache given (tests).
pub(super) fn benchmarked_in(
    cache: &'static BenchmarkedCache,
    config_path: &Path,
    name: &str,
) -> bool {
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
    pub(super) static BENCHMARK_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Model `name`'s runs in `benchmark-history.json` beside the config: the name the file keys it
/// by and how many runs it keeps; None when it has none. History keeps runs that `benchmark.json`
/// no longer holds (a save after a hardware or runtime change keeps only the new run's models),
/// so the Models tab's current-default line can point there instead of saying "not benchmarked".
/// Counted by History's own loader ([`crate::benchmark::history::History::load_with_warnings`]),
/// so the link names runs History shows. Cached like [`benchmarked`] in [`HISTORY_RUNS`], read
/// again only when the file's stamp changes; a file that does not load counts as no runs.
/// Nothing is moved or written.
pub(in crate::server) fn history_runs(config_path: &Path, name: &str) -> Option<(String, usize)> {
    history_runs_in(&HISTORY_RUNS, config_path, name)
}

/// The models of a `benchmark-history.json` (normalized name -> the file's key, runs), keyed by
/// its path and stamp.
pub(super) type HistoryRunsCache = crate::benchmark::search::IdleCache<
    (PathBuf, crate::benchmark::search::FileStamp),
    Arc<std::collections::BTreeMap<String, (String, usize)>>,
>;

/// The process's [`history_runs`] (one file: the config's).
static HISTORY_RUNS: HistoryRunsCache =
    crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE);

/// [`history_runs`] with the cache given (tests).
pub(super) fn history_runs_in(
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
    pub(super) static HISTORY_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// When the newest auto-label run that finished was queued (seconds since the epoch); None when none
/// has finished.
pub(super) fn last_autolabel(tasks: &[crate::training::task::TaskRecord]) -> Option<i64> {
    tasks
        .iter()
        .filter(|t| t.kind == TaskKind::Autolabel && t.state == RunState::Done)
        .filter_map(|t| chrono::DateTime::parse_from_rfc3339(&t.created).ok())
        .map(|t| t.timestamp())
        .max()
}

/// The strip's counts now. `wait`: see [`tally_of`]; `gap`: see [`walked_with`].
pub(in crate::server) fn summary_of(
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
    let newest = exports.first().map(|d| export_row(d));
    let exported_frames = newest.as_ref().and_then(|r| r.frames).unwrap_or(0);
    let export_unread = newest.is_some_and(|r| r.report_unread);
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
            refine::open_cached(
                &review_dir,
                &config.collect.classes,
                &review::in_list_spelling(&config.collect.hidden_classes, &config.collect.classes),
                &refine::queue_stamp(&tasks),
            ),
            refine::check_covered(&review_dir),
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
            quick_model: refine::quick_model_ready(&config, state.config.revision()),
            folder_problem,
            training_missing: crate::training::folder_problem(&config),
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
            unreadable: t.map_or(0, |t| t.unreadable),
            exported_frames,
            export_unread,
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
    let fields = form::parse(query.unwrap_or_default().as_bytes());
    let gap = if form::checked(&fields, "rail") {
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
