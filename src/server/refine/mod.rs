//! The Refine tab of the Train area (`GET /train/refine`, admin only): starts the dataset check
//! ([`crate::training::refine`]) and shows what it found. Three JSON routes serve the page
//! (`assets/train-refine.js`):
//!
//! - `GET /v1/refine`: the folder under review, the parsed `refine/report.json` of the last full
//!   check (`report`; null when there is none, with `report_problem` when it is damaged or newer
//!   than this build) and `refine/report-quick.json` of the last quick check (`quick_report`,
//!   `quick_report_problem`), the open suggestions
//!   per kind (a walk of the label files, off the async workers, kept 60 s per folder and class
//!   list and dropped when a check starts or ends or a save changes a frame's suggestions; the
//!   Train area's strip reads them through [`open_cached`], which never waits for a walk and takes
//!   a kept count up to 10 min old), the check in the queue, the newest finished
//!   one, and what the form needs of this machine;
//! - `GET /v1/refine/preview`: what a check would do ([`refine::preview`]), no GPU, download or
//!   write;
//! - `POST /v1/refine/check`: plans the check, hands it the registry's runtimes for the fold models'
//!   predictions (no second OpenVINO / ONNX Runtime instance) and queues it on the one-at-a-time
//!   queue. Refusals come back as `{success: false, message}` in the check's own words. A check
//!   that would replace open suggestions on the frames it checks asks first: 409 with
//!   `needs_confirm` and the counts, until the request says `replace_open: true`.
//!
//! A quick check (`model` in the preview's query and the start's body, never with folds or epochs;
//! [`check::quick`]) runs a model trained here on the reviewed frames it never saw: `GET /v1/refine`
//! `capability.models` lists the usable ones (read from their training records, no frame walk, kept
//! a few seconds), and
//! the replace count of its 409 covers only the frames it checks.
//!
//! The check writes suggestions and the report only; nothing here changes a box. The Static
//! objects card's routes (`GET /v1/refine/spots`, `POST /v1/refine/accept-spot`,
//! `POST /v1/refine/static-cap`) are in [`crate::server::refine::spots`], the one place of this tab that
//! writes boxes (through [`suggestions::accept`]) or the config.

pub(super) mod coverage;
pub(super) mod floor;
pub(super) mod spots;

use super::answer::{json_body, json_fail};
use super::review::{folder_unavailable, review_ctx};
use super::walk_cache::{WalkCache, wanted_key};
use super::{AppState, Shared, blocking, render, train::runs};
use crate::collect::labels::LabelFile;
use crate::collect::labels::bulk::Wanted;
use crate::collect::labels::queue::{self, Filters};
use crate::collect::labels::refine::{self as suggestions, Kind};
use crate::config::Config;
use crate::server::page::Page;
use crate::server::train::{REFINE, tab_title};
use crate::sync::LockExt;
use crate::training::capability::Capability;
use crate::training::eta::JobTiming;
use crate::training::refine::predict::LocalPredictor;
use crate::training::refine::report::{self, RefineReport};
use crate::training::refine::{self as check, RefineFrames, RefineJob, RefineRequest};
use crate::training::service::{NotQueued, RunRecord, RunState};
use crate::training::task::{Task, TaskKind, TaskRecord};
use askama::Template;
use axum::Json;
use axum::body::Bytes;
use axum::extract::DefaultBodyLimit;
use axum::extract::rejection::BytesRejection;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{MethodRouter, get, post};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

/// Largest request body of `POST /v1/refine/check` (its scene and camera lists).
pub(super) const BODY_LIMIT: usize = 16 * 1024;
/// Largest request body of the cards' POST routes (`refine::floor`, `refine::spots`): a few small
/// fields each.
pub(super) const CARD_BODY_LIMIT: usize = 4 * 1024;
/// How long a walk's counts answer the Refine tab.
const OPEN_TTL: Duration = Duration::from_secs(60);
/// How long a walk's counts answer the Train area's strip without a new walk: it polls every 30 s
/// on every Train tab, and a drop ([`forget_counts`]) or a change of the queue's checks ends the
/// count sooner.
const STRIP_OPEN_TTL: Duration = Duration::from_secs(10 * 60);
/// The strip starts at most one walk per key in this long.
const STRIP_WALK_EVERY: Duration = Duration::from_secs(60);
/// Most walks' answers kept at once (folders under review x class lists).
const OPEN_KEEP: usize = 8;

// ---------------------------------------------------------------------------------------------
// The page

/// One option of the GPU select.
struct GpuOption {
    value: String,
    label: String,
}

/// The GPUs the form offers: only when there is a choice, as the Auto-label and Train forms do.
fn gpu_options(cap: &Capability) -> Vec<GpuOption> {
    if !cap.has_gpu_choice() {
        return Vec::new();
    }
    cap.cuda_options
        .iter()
        .map(|a| GpuOption {
            value: a.device_arg(),
            label: a.choice_label(),
        })
        .collect()
}

#[derive(Template)]
#[template(path = "train/refine.html")]
struct RefineTemplate {
    page: Page,
    tab: &'static str,
    tab_title: &'static str,
    scenes: [&'static str; 3],
    gpu_choices: Vec<GpuOption>,
    folds_min: usize,
    folds_max: usize,
    folds_default: usize,
    epochs_min: u32,
    epochs_max: u32,
    epochs_default: u32,
    /// The "Propose better boxes for loose labels" box starts ticked: RF-DETR L's weights are on
    /// disk ([`check::tighten_weights_ready`]), the check's own default.
    tighten_default: bool,
}

/// `GET /train/refine`. The cards are filled by `assets/train-refine.js` from `GET /v1/refine`,
/// so the page never waits for a walk of the label files.
pub(super) async fn page(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        let config = state.config_read().clone();
        render(&RefineTemplate {
            page: Page::new("refine"),
            tab: REFINE,
            tab_title: tab_title(REFINE),
            scenes: crate::collect::layout::SCENES,
            gpu_choices: gpu_options(&crate::training::capability_now()),
            folds_min: *check::FOLDS.start(),
            folds_max: *check::FOLDS.end(),
            folds_default: check::DEFAULT_FOLDS,
            epochs_min: *check::EPOCHS.start(),
            epochs_max: *check::EPOCHS.end(),
            epochs_default: check::DEFAULT_EPOCHS,
            tighten_default: check::tighten_weights_ready(&config),
        })
    })
    .await
}

// ---------------------------------------------------------------------------------------------
// GET /v1/refine

/// Live suggestions over the folder under review, per kind that exists today.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub(super) struct Open {
    pub(super) add: usize,
    pub(super) verify: usize,
    pub(super) relabel: usize,
    /// Better-fitting boxes for loose labels (the check's closer look).
    pub(super) tighten: usize,
    /// Frames holding at least one.
    pub(super) frames: usize,
}

/// The open suggestions of the label files of `dir` ([`suggestions::live`]: answered, stale and
/// skipped-frame ones are not counted), judged against the class list as the Review routes are.
pub(super) fn count_open(dir: &Path, classes: &[String], hidden: &[String]) -> Open {
    let wanted = Wanted { classes, hidden };
    let per_frame = queue::labelled_map(dir, &Filters::default(), &|_| true, &|_rel, file| {
        let live = suggestions::live(&file, Some(&wanted));
        if live.is_empty() {
            return None;
        }
        let mut n = [0usize; 4];
        for l in &live {
            match l.suggestion.kind {
                Kind::Add => n[0] += 1,
                Kind::Verify => n[1] += 1,
                Kind::Relabel => n[2] += 1,
                Kind::Tighten => n[3] += 1,
                Kind::Unknown => {}
            }
        }
        (n.iter().sum::<usize>() > 0).then_some(n)
    });
    let mut open = Open::default();
    for n in per_frame {
        open.add += n[0];
        open.verify += n[1];
        open.relabel += n[2];
        open.tighten += n[3];
        open.frames += 1;
    }
    open
}

/// The walks' answers per folder and class list, and what keeps their walks in check. One per
/// process ([`OPEN`]); tests make their own. Derefs to its [`WalkCache`] of answers (by
/// [`wanted_key`]; fresh for [`OPEN_TTL`], kept up to [`STRIP_OPEN_TTL`] for [`open_cached`], at
/// most [`OPEN_KEEP`]), whose `forget` drops every kept answer.
pub(super) struct OpenStore {
    /// The kept answers.
    counts: WalkCache<Open>,
    /// Keys whose walk [`open_cached`] started and that has not ended: one background walk per key.
    refreshing: Mutex<BTreeSet<String>>,
    /// When [`open_cached`] last started a walk, per key: at most one per [`STRIP_WALK_EVERY`].
    started: Mutex<BTreeMap<String, Instant>>,
    /// Walks run (tests).
    walks: AtomicUsize,
}

impl std::ops::Deref for OpenStore {
    type Target = WalkCache<Open>;

    fn deref(&self) -> &Self::Target {
        &self.counts
    }
}

impl OpenStore {
    const fn new() -> Self {
        Self {
            counts: WalkCache::new(OPEN_KEEP, OPEN_TTL, STRIP_OPEN_TTL),
            refreshing: Mutex::new(BTreeSet::new()),
            started: Mutex::new(BTreeMap::new()),
            walks: AtomicUsize::new(0),
        }
    }
}

/// The process's walks.
static OPEN: OpenStore = OpenStore::new();

/// [`count_open`], kept [`OPEN_TTL`]. `stamp` names the checks on the queue (ids and states): when
/// one starts, ends or is cancelled the kept answer is dropped.
fn open_counts(dir: &Path, classes: &[String], hidden: &[String], stamp: &str) -> Open {
    open_counts_in(&OPEN, dir, classes, hidden, stamp)
}

fn open_counts_in(
    store: &OpenStore,
    dir: &Path,
    classes: &[String],
    hidden: &[String],
    stamp: &str,
) -> Open {
    open_counts_with(store, dir, classes, hidden, stamp, || {
        count_open(dir, classes, hidden)
    })
}

/// [`open_counts_in`] with its walk (`count`).
fn open_counts_with(
    store: &OpenStore,
    dir: &Path,
    classes: &[String],
    hidden: &[String],
    stamp: &str,
    count: impl FnOnce() -> Open,
) -> Open {
    store.get_or_walk(wanted_key(dir, classes, hidden), stamp, || {
        store.walks.fetch_add(1, Ordering::SeqCst);
        count()
    })
}

/// Takes its key out of [`OpenStore::refreshing`] when dropped, panic included, so a failed walk
/// does not stop the next one.
struct Refreshed(&'static OpenStore, String);

impl Drop for Refreshed {
    fn drop(&mut self) {
        self.0.refreshing.lock_recover().remove(&self.1);
    }
}

/// [`open_counts`] for a caller that must not wait (the Train area's strip, which polls every 30 s
/// on every Train tab): the kept answer of the same queue, None before the first walk, after a drop
/// ([`forget_counts`]) and once the queue's checks changed. An answer under [`STRIP_OPEN_TTL`] old
/// is given with no walk; otherwise a walk starts on its own thread (at most one per key at a time
/// and one started per key per [`STRIP_WALK_EVERY`]), which still waits its turn on the one walk at
/// a time, so never two walks at once, and a later call finds its answer. An older answer of the
/// same queue is given meanwhile.
pub(super) fn open_cached(
    dir: &Path,
    classes: &[String],
    hidden: &[String],
    stamp: &str,
) -> Option<Open> {
    open_cached_in(&OPEN, dir, classes, hidden, stamp)
}

fn open_cached_in(
    store: &'static OpenStore,
    dir: &Path,
    classes: &[String],
    hidden: &[String],
    stamp: &str,
) -> Option<Open> {
    let key = wanted_key(dir, classes, hidden);
    // Another queue: the answer is of the checks before, and no number is better than its.
    let kept = store
        .peek(&key, stamp)
        .map(|(open, age)| (open, age < STRIP_OPEN_TTL));
    if kept.as_ref().is_some_and(|(_, young)| *young) {
        return kept.map(|(open, _)| open);
    }
    let may_start = {
        let mut started = store.started.lock_recover();
        started.retain(|_, at| at.elapsed() < STRIP_WALK_EVERY);
        if started.contains_key(&key) {
            false
        } else if store.refreshing.lock_recover().insert(key.clone()) {
            started.insert(key.clone(), Instant::now());
            true
        } else {
            false
        }
    };
    if may_start {
        // Moved into the thread; dropped with the closure when the thread does not start.
        let done = Refreshed(store, key);
        let (dir, classes, hidden, stamp) = (
            dir.to_path_buf(),
            classes.to_vec(),
            hidden.to_vec(),
            stamp.to_string(),
        );
        let spawned = std::thread::Builder::new()
            .name("refine-open".into())
            .spawn(move || {
                // This walk starts from a poll nobody waits for: yield to detection like the
                // other background walks. Only here, never in `open_counts_in`, which the
                // Refine tab also runs on pooled blocking threads.
                crate::backend::priority::lower_this_thread(
                    crate::backend::priority::ThreadRole::Background,
                );
                let _done = done;
                open_counts_in(store, &dir, &classes, &hidden, &stamp);
            });
        if let Err(e) = spawned {
            tracing::warn!("could not start counting the refine check's open suggestions: {e}");
        }
    }
    kept.map(|(open, _)| open)
}

/// Drop every kept count: a review save that answered or changed suggestions changed what a walk
/// would find, so the strip shows no count until the next walk and the Refine tab walks again.
/// Other label writes call [`label_files_changed`].
pub(super) fn forget_counts() {
    OPEN.forget();
}

/// Drop every Refine cache of the process: the kept open counts and the static spots', size
/// floor's and coverage's answers. Each reads the label files, so every label write the Review and
/// Refine routes make outside a single review save (a bulk tool or spot edit that changed a frame,
/// an import, a rescan, the Refine tab's own writes) calls this, all four alike: dropping some
/// left the others stale (QA-091).
pub(super) fn label_files_changed() {
    OPEN.forget();
    crate::server::refine::spots::CACHE.forget();
    crate::server::refine::floor::CACHE.forget();
    crate::server::refine::coverage::CACHE.forget();
}

/// Count the open suggestions of `dir` now and keep the answer, as the Refine tab does; whether
/// it was kept (a drop elsewhere during the walk keeps nothing). Tests of other modules.
#[cfg(test)]
pub(super) fn keep_open_now(dir: &Path, classes: &[String], hidden: &[String]) -> bool {
    open_counts(dir, classes, hidden, "");
    kept_open(dir, classes, hidden).is_some()
}

/// The kept open count of `dir`, whatever the queue. Tests of other modules.
#[cfg(test)]
pub(super) fn kept_open(dir: &Path, classes: &[String], hidden: &[String]) -> Option<Open> {
    let key = wanted_key(dir, classes, hidden);
    OPEN.kept.lock_recover().get(&key).map(|k| k.value.clone())
}

/// Whether a review save of `before` (the stored file, None when there was none) as `after` can
/// change the open count ([`count_open`]): either holds an unanswered suggestion. Answered ones are
/// never open, so a frame whose suggestions were all answered before and after changes nothing.
pub(super) fn save_changes_open(before: Option<&LabelFile>, after: &LabelFile) -> bool {
    let unanswered = |f: &LabelFile| f.refine.iter().any(|s| !s.answered());
    before.is_some_and(unanswered) || unanswered(after)
}

/// The full check's report in `dir` and what is wrong with it: `(None, None)` when there is none
/// (never an error), `(None, Some(why))` when it does not read or is a later build's.
pub(super) fn read_report(dir: &Path) -> (Option<RefineReport>, Option<String>) {
    report::read(&report::report_path(dir))
}

/// The quick check's report in `dir` (`refine/report-quick.json`), as [`read_report`] reads.
pub(super) fn read_quick_report(dir: &Path) -> (Option<RefineReport>, Option<String>) {
    report::read(&report::quick_report_path(dir))
}

/// The report the recall tables are drawn from (the Coverage and Too small cards, the coverage
/// route's recall columns, the floor's suggested input): the full check's when one reads, else the
/// quick check's; each says which it is by its `mode`.
pub(super) fn recall_report(dir: &Path) -> Option<RefineReport> {
    read_report(dir).0.or_else(|| read_quick_report(dir).0)
}

/// The frames the last check of `dir` judged (`frames_checked` of the newer of the full and the
/// quick check's reports, by `created`, as the Findings card picks it: `RefineFloor.reports`); None
/// when neither reads. Judged, not selected: a quick check judges only the frames its model never
/// saw, and a cancelled or failed full check only its finished folds' frames. Read again only when
/// either file changed ([`COVERED`]): the strip asks on every poll.
pub(super) fn check_covered(dir: &Path) -> Option<u64> {
    check_covered_in(&COVERED, dir, &|p| report::read(p).0)
}

/// A report file as [`COVERED`] keys it: not there, or its length and modification time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FileStamp {
    Missing,
    File(u64, SystemTime),
}

/// The stamp of `path`; None when it cannot be told (then nothing is kept). Stricter than
/// [`crate::benchmark::search::file_stamp`], where an unreadable file is a missing one: a report
/// that cannot be stamped is read again at every ask, never answered from an old read.
fn file_stamp(path: &Path) -> Option<FileStamp> {
    match std::fs::metadata(path) {
        Ok(m) => Some(FileStamp::File(m.len(), m.modified().ok()?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(FileStamp::Missing),
        Err(_) => None,
    }
}

/// [`check_covered`]'s answer per review folder, with the stamps of the two reports it was read
/// from (full, quick).
type CoveredCache = Mutex<BTreeMap<std::path::PathBuf, ([FileStamp; 2], Option<u64>)>>;

/// The process's [`check_covered`] answers.
static COVERED: CoveredCache = Mutex::new(BTreeMap::new());
/// Most folders whose answer is kept.
const COVERED_KEEP: usize = 8;

/// [`check_covered`] with its cache and its reader (`read`: the report at a path, None when it is
/// not there, damaged or newer): stamps first, then the reads, so a file changed between the two is
/// kept under its older stamp and read again next time.
fn check_covered_in(
    cache: &CoveredCache,
    dir: &Path,
    read: &dyn Fn(&Path) -> Option<RefineReport>,
) -> Option<u64> {
    let paths = [report::report_path(dir), report::quick_report_path(dir)];
    let stamps = match (file_stamp(&paths[0]), file_stamp(&paths[1])) {
        (Some(f), Some(q)) => Some([f, q]),
        _ => None,
    };
    if let Some(st) = stamps
        && let Some((_, frames)) = cache.lock_recover().get(dir).filter(|(k, _)| *k == st)
    {
        return *frames;
    }
    let newer = match (read(&paths[0]), read(&paths[1])) {
        (Some(f), Some(q)) => Some(if q.created > f.created { q } else { f }),
        (Some(r), None) | (None, Some(r)) => Some(r),
        (None, None) => None,
    };
    let frames = newer.map(|r| r.frames_checked as u64);
    if let Some(st) = stamps {
        let mut kept = cache.lock_recover();
        if kept.len() >= COVERED_KEEP && !kept.contains_key(dir) {
            kept.clear();
        }
        kept.insert(dir.to_path_buf(), (st, frames));
    }
    frames
}

/// A configured model a quick check can use exists ([`quick_models`], kept [`MODELS_TTL`]).
pub(super) fn quick_model_ready(config: &Config, revision: u64) -> bool {
    !quick_models(&MODELS, config, revision, MODELS_TTL)
        .0
        .is_empty()
}

/// The check in the queue (running, paused or queued) as the Jobs list words it, plus its state;
/// None when there is none.
pub(super) fn job_of(
    runs: &[RunRecord],
    tasks: &[TaskRecord],
    timing: &dyn Fn(&str) -> Option<JobTiming>,
) -> Option<serde_json::Value> {
    let rec = tasks
        .iter()
        .find(|t| t.kind == TaskKind::Refine && t.state.is_busy())?;
    let jobs = crate::server::train::jobs::view(
        runs,
        tasks,
        timing,
        &crate::server::train::jobs::Beside::default(),
    );
    let line = jobs
        .active
        .iter()
        .chain(jobs.queued.iter())
        .find(|l| l.id == rec.id)?;
    let mut v = serde_json::to_value(line).ok()?;
    if let Some(o) = v.as_object_mut() {
        o.insert("state".into(), rec.state.as_str().into());
    }
    Some(v)
}

/// The newest check that is over: how it ended, in the words the queue recorded.
fn last_of(tasks: &[TaskRecord]) -> Option<serde_json::Value> {
    let t = tasks
        .iter()
        .rev()
        .find(|t| t.kind == TaskKind::Refine && !t.state.is_busy())?;
    Some(serde_json::json!({
        "id": t.id,
        "state": t.state.as_str(),
        "title": t.title,
        "summary": t.summary,
        "error": t.error,
        "finished": t.finished,
    }))
}

/// Ids and states of the checks on the queue: the kept counts are dropped when it changes.
pub(super) fn queue_stamp(tasks: &[TaskRecord]) -> String {
    tasks
        .iter()
        .filter(|t| t.kind == TaskKind::Refine)
        .map(|t| format!("{}:{}", t.id, t.state.as_str()))
        .collect::<Vec<_>>()
        .join(",")
}

/// What the form needs of this machine; `tighten_default`: the closer look's weights are on disk,
/// so a check looks closer at its loose labels unless told not to. `can_check` is the full check's
/// (it trains, so it needs a GPU); a quick check runs its model on the model's own device, so
/// `models` (the configured models a quick check can use, [`check::quick::models`], newest first:
/// `{name, run, recipe, imgsz, enabled}`) is offered without one, and `unusable` names the models
/// with a training record it cannot use, with why. The frames each never saw are counted on Preview
/// (a walk of the label files). The list is kept a few seconds ([`quick_models`]).
fn capability_bits(
    cap: &Capability,
    tighten_default: bool,
    config: &Config,
    revision: u64,
) -> serde_json::Value {
    let (models, unusable) = quick_models(&MODELS, config, revision, MODELS_TTL);
    serde_json::json!({
        "can_check": cap.accelerator.is_some(),
        "tighten_default": tighten_default,
        "why": cap.accelerator.is_none().then(|| cap.summary()),
        "gpus": gpu_options(cap)
            .into_iter()
            .map(|g| serde_json::json!({ "value": g.value, "label": g.label }))
            .collect::<Vec<_>>(),
        "models": models,
        "unusable": unusable,
    })
}

/// How long the quick check's models list is kept: `GET /v1/refine` is read on every load of the
/// Refine and Dataset tabs, and the list reads `runs.json` and every model's training record.
const MODELS_TTL: Duration = Duration::from_secs(5);

/// The kept models list ([`quick_models`]): one answer, so it stays small.
struct KeptModels {
    at: Instant,
    key: String,
    value: (Vec<check::quick::QuickModel>, Vec<check::quick::Unusable>),
}

/// The process's kept models list.
static MODELS: Mutex<Option<KeptModels>> = Mutex::new(None);

/// What the kept list is valid for: the config's revision and data root, and each configured
/// model's training record as a stat sees it (size, time), so a record written or removed between
/// two reads is never served stale (a run folder or model file that goes is, for [`MODELS_TTL`]).
fn models_key(config: &Config, revision: u64) -> String {
    let mut key = format!("{revision}\u{1f}{}", config.data_root().display());
    for m in &config.models {
        let record = check::quick::record_path(config, m);
        let stamp = std::fs::metadata(&record)
            .map(|md| format!("{}:{:?}", md.len(), md.modified().ok()))
            .unwrap_or_else(|_| "-".into());
        key.push_str(&format!("\u{1f}{}={stamp}", record.display()));
    }
    key
}

/// [`check::quick::models`] of `config` (at `revision`), kept `ttl` ([`MODELS_TTL`]) in `slot`
/// while [`models_key`] is the same.
fn quick_models(
    slot: &Mutex<Option<KeptModels>>,
    config: &Config,
    revision: u64,
    ttl: Duration,
) -> (Vec<check::quick::QuickModel>, Vec<check::quick::Unusable>) {
    let key = models_key(config, revision);
    if let Some(k) = slot
        .lock_recover()
        .as_ref()
        .filter(|k| k.key == key && k.at.elapsed() < ttl)
    {
        return k.value.clone();
    }
    let value = check::quick::models(config);
    *slot.lock_recover() = Some(KeptModels {
        at: Instant::now(),
        key,
        value: value.clone(),
    });
    value
}

/// The answer of `GET /v1/refine`: the full check's report (`report`, `report_problem`) and the
/// quick check's (`quick_report`, `quick_report_problem`), each its mode's last one.
fn status_of(state: &AppState, cap: &Capability) -> serde_json::Value {
    let revision = state.config.revision();
    let ctx = review_ctx(state);
    let (config, dir) = (&ctx.config, &ctx.dir);
    let runs = runs::records(state);
    let tasks = runs::tasks(state);
    let mut v = serde_json::json!({
        "success": true,
        "review_folder": dir.display().to_string(),
        "folder_missing": false,
        "report": null,
        "quick_report": null,
        "open": null,
        "job": job_of(&runs, &tasks, &runs::job_timing),
        "last": last_of(&tasks),
        "capability": capability_bits(
            cap,
            check::tighten_weights_ready(config),
            config,
            revision,
        ),
        "limits": {
            "folds": [check::FOLDS.start(), check::FOLDS.end()],
            "epochs": [check::EPOCHS.start(), check::EPOCHS.end()],
        },
    });
    let Some(o) = v.as_object_mut() else {
        return v;
    };
    // An unplugged drive is never an empty dataset: nothing is read from it.
    if let Some(why) = ctx.folder_problem() {
        o.insert("folder_missing".into(), true.into());
        o.insert("message".into(), why.into());
        return v;
    }
    for (key, (report, problem)) in [
        ("report", read_report(dir)),
        ("quick_report", read_quick_report(dir)),
    ] {
        o.insert(key.into(), serde_json::to_value(report).unwrap_or_default());
        if let Some(p) = problem {
            o.insert(format!("{key}_problem"), p.into());
        }
    }
    let open = open_counts(dir, &ctx.classes, &ctx.hidden, &queue_stamp(&tasks));
    o.insert(
        "open".into(),
        serde_json::to_value(open).unwrap_or_default(),
    );
    v
}

/// `GET /v1/refine`: see the module docs.
pub(super) async fn status(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        let cap = crate::training::capability_now();
        Json(status_of(&state, &cap)).into_response()
    })
    .await
}

// ---------------------------------------------------------------------------------------------
// The request

/// A check's fields as the page sends them.
#[derive(Debug, Default)]
struct Fields<'a> {
    folds: Option<usize>,
    epochs: Option<u32>,
    scenes: &'a [String],
    cameras: &'a [String],
    gpu: Option<String>,
    allow_large: bool,
    tighten: Option<bool>,
    /// A quick check's model; empty = none.
    model: Option<String>,
}

/// A check's request from the page's fields; the bounds are [`RefineRequest::validate`]'s. A quick
/// check (`model`) trains nothing, so folds or epochs with it are a mistake, said as one.
fn build_request(f: Fields<'_>) -> Result<RefineRequest, String> {
    let Fields {
        folds,
        epochs,
        scenes,
        cameras,
        gpu,
        allow_large,
        tighten,
        model,
    } = f;
    let model = model
        .map(|m| m.trim().to_string())
        .filter(|m| !m.is_empty());
    if model.is_some() && (folds.is_some() || epochs.is_some()) {
        return Err(
            "folds and epochs are for the full check: a quick check with a model trains nothing"
                .into(),
        );
    }
    let mut frames = RefineFrames::default();
    for s in scenes.iter().map(|s| s.trim()).filter(|s| !s.is_empty()) {
        // The CLI's parse words the error.
        let one = RefineFrames::parse(&format!("scene={s}")).map_err(|e| format!("{e:#}"))?;
        frames.scenes.extend(one.scenes);
    }
    for c in cameras.iter().map(|c| c.trim()).filter(|c| !c.is_empty()) {
        if c.len() > 255 || c.chars().any(char::is_control) {
            return Err(
                "a camera name is a folder name: up to 255 characters, no control \
                        characters"
                    .into(),
            );
        }
        frames.cameras.push(c.to_string());
    }
    frames.scenes.sort();
    frames.scenes.dedup();
    frames.cameras.sort();
    frames.cameras.dedup();
    let request = RefineRequest {
        folds: folds.unwrap_or(check::DEFAULT_FOLDS),
        epochs: epochs.unwrap_or(check::DEFAULT_EPOCHS),
        frames,
        gpu: gpu.map(|g| g.trim().to_string()).filter(|g| !g.is_empty()),
        allow_large,
        tighten,
        model,
        ignore_memory_check: false,
    };
    request.validate().map_err(|e| format!("{e:#}"))?;
    Ok(request)
}

/// Query of `GET /v1/refine/preview`: every field optional and read here, so a bad one is named
/// in the answer (`scene` and `camera` are comma lists).
#[derive(Debug, Default, Deserialize)]
pub(super) struct PreviewQuery {
    #[serde(default)]
    folds: Option<String>,
    #[serde(default)]
    epochs: Option<String>,
    #[serde(default)]
    scene: Option<String>,
    #[serde(default)]
    camera: Option<String>,
    #[serde(default)]
    gpu: Option<String>,
    #[serde(default)]
    allow_large: Option<String>,
    /// `1` / `0`: the closer look at loose labels asked for or not; absent: the check's default.
    #[serde(default)]
    tighten: Option<String>,
    /// A quick check with this configured model; absent or empty: the full check.
    #[serde(default)]
    model: Option<String>,
}

/// A yes/no query field: `1`, `true`, `on`, `yes` or `0`, `false`, `off`, `no`; absent or empty:
/// None; anything else an error naming `field`.
fn yes_no(field: &str, v: Option<&str>) -> Result<Option<bool>, String> {
    match v.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(None),
        Some("1" | "true" | "on" | "yes") => Ok(Some(true)),
        Some("0" | "false" | "off" | "no") => Ok(Some(false)),
        Some(v) => Err(format!("{field} must be 1 or 0, got '{v}'")),
    }
}

fn whole<T: std::str::FromStr>(field: &str, v: Option<&str>) -> Result<Option<T>, String> {
    match v.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(None),
        Some(v) => v
            .parse()
            .map(Some)
            .map_err(|_| format!("{field} must be a whole number, got '{v}'")),
    }
}

fn comma_list(v: Option<&str>) -> Vec<String> {
    v.map(|v| v.split(',').map(str::to_string).collect())
        .unwrap_or_default()
}

impl PreviewQuery {
    fn request(&self) -> Result<RefineRequest, String> {
        build_request(Fields {
            folds: whole("folds", self.folds.as_deref())?,
            epochs: whole("epochs", self.epochs.as_deref())?,
            scenes: &comma_list(self.scene.as_deref()),
            cameras: &comma_list(self.camera.as_deref()),
            gpu: self.gpu.clone(),
            allow_large: matches!(
                self.allow_large.as_deref().map(str::trim),
                Some("1" | "true" | "on" | "yes")
            ),
            tighten: yes_no("tighten", self.tighten.as_deref())?,
            model: self.model.clone(),
        })
    }
}

/// `GET /v1/refine/preview?folds=&epochs=&scene=&camera=&gpu=&allow_large=&tighten=&model=`: 200
/// `{success: true, ...}` ([`check::RefinePreview`]; `refused` says why a start would be refused,
/// `folder_missing` that the review folder is unplugged), or 400 `{success: false, message}` for a
/// bad field. Reads every label file of the folder, so the page asks on a click only.
pub(super) async fn preview(
    State(state): State<Arc<AppState>>,
    Query(q): Query<PreviewQuery>,
) -> Response {
    blocking(move || {
        let request = match q.request() {
            Ok(r) => r,
            Err(m) => return json_fail(StatusCode::BAD_REQUEST, m),
        };
        let config = state.config_read().clone();
        let cap = crate::training::capability_now();
        match check::preview(&config, &request, &cap) {
            Ok(p) => {
                let mut v = serde_json::to_value(&p).unwrap_or_default();
                if let Some(o) = v.as_object_mut() {
                    o.insert("success".into(), true.into());
                    o.insert("text".into(), check::preview_text(&p).into());
                }
                Json(v).into_response()
            }
            Err(e) => json_fail(StatusCode::BAD_REQUEST, format!("{e:#}")),
        }
    })
    .await
}

/// Body of `POST /v1/refine/check`.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckBody {
    #[serde(default)]
    folds: Option<usize>,
    #[serde(default)]
    epochs: Option<u32>,
    #[serde(default)]
    scenes: Vec<String>,
    #[serde(default)]
    cameras: Vec<String>,
    #[serde(default)]
    gpu: Option<String>,
    #[serde(default)]
    allow_large: bool,
    /// The closer look at loose labels (`true` / `false`); absent: the check's default (on when
    /// RF-DETR L's weights are on disk).
    #[serde(default)]
    tighten: Option<bool>,
    /// The user confirmed that the check replaces the open suggestions of the frames it checks
    /// (the second click after a `needs_confirm` refusal).
    #[serde(default)]
    replace_open: bool,
    /// A quick check with this configured model (no folds or epochs with it); absent: the full
    /// check.
    #[serde(default)]
    model: Option<String>,
    /// Start even when the memory commit check would refuse (the preview's "Start anyway").
    #[serde(default)]
    ignore_memory_check: bool,
}

/// Why a check was not queued.
#[derive(Debug, PartialEq, Eq)]
struct Refusal {
    status: StatusCode,
    message: String,
    /// The folder under review is unplugged.
    folder_missing: bool,
    /// The check would replace open suggestions and the request did not say `replace_open`:
    /// (open suggestions of the folds' kinds, open `tighten` the closer look may replace, frames
    /// holding them).
    needs_confirm: Option<(usize, usize, usize)>,
}

impl Refusal {
    fn bad(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            folder_missing: false,
            needs_confirm: None,
        }
    }
}

impl IntoResponse for Refusal {
    fn into_response(self) -> Response {
        if self.folder_missing {
            return folder_unavailable(self.message);
        }
        let body = match self.needs_confirm {
            Some((open, tightens, frames)) => serde_json::json!({
                "success": false,
                "needs_confirm": true,
                "open_suggestions": open,
                "open_tightens": tightens,
                "open_frames": frames,
                "folder_missing": false,
                "message": self.message,
            }),
            None => serde_json::json!({
                "success": false,
                "folder_missing": false,
                "message": self.message,
            }),
        };
        (self.status, Json(body)).into_response()
    }
}

/// The page's words for a refusal the CLI words with its flag.
fn for_the_page(message: &str) -> String {
    message.replace("--allow-large", "\"Allow downloads over 500 MB\"")
}

/// The rule a queue checks under its own lock before it takes a job
/// ([`crate::training::service::TrainingService::enqueue_task_unless`]): a reason to refuse, or
/// None.
type QueueRule<'a> = &'a dyn Fn(&[TaskRecord]) -> Option<String>;

/// How [`start_check`] queues a job: with the rule the queue must check under its own lock.
type Enqueue<'a> = &'a dyn Fn(RefineJob, QueueRule<'_>) -> Result<String, NotQueued>;

/// "A check is already queued or running" for the task list `tasks`, in the page's words; None
/// when no check is.
fn busy_message(tasks: &[TaskRecord]) -> Option<String> {
    let t = tasks
        .iter()
        .find(|t| t.kind == TaskKind::Refine && t.state.is_busy())?;
    Some(format!(
        "Not queued: a refine check is already {} ({}). Wait for it, or cancel it first.",
        if t.state == RunState::Queued {
            "queued"
        } else {
            "running"
        },
        t.title
    ))
}

fn conflict(message: String) -> Refusal {
    Refusal {
        status: StatusCode::CONFLICT,
        message,
        folder_missing: false,
        needs_confirm: None,
    }
}

/// Plan `request` and queue it through `enqueue`, which gets the job with its predictor set
/// (`runtimes`: resolves the current generation's at each prediction). Refuses, before anything is queued, when a check is already
/// queued or running, the folder under review is unplugged, the frames could not be checked
/// ([`check::preview`]'s `refused`: too few reviewed frames, ...), the check would replace open
/// suggestions without `replace_open` (409 with `needs_confirm`: the preview's count, so no
/// second walk) or the plan fails (no GPU to train on, a large download not allowed). Returns the
/// task id and title.
///
/// `tasks` is a copy taken before the walks of the preview and the plan (seconds): a check
/// another request queued meanwhile is not in it. So "a check is already queued" is asked twice:
/// first on `tasks` (no walk for nothing), then by the queue itself under its lock, together with
/// the queueing ([`busy_message`] as the [`QueueRule`]), so two starts at once queue one check.
fn start_check(
    config: &Config,
    request: RefineRequest,
    replace_open: bool,
    cap: &Capability,
    tasks: &[TaskRecord],
    runtimes: Option<crate::training::autolabel::relabel::RuntimesResolver>,
    enqueue: Enqueue<'_>,
) -> Result<(String, String), Refusal> {
    if let Some(m) = busy_message(tasks) {
        return Err(conflict(m));
    }
    let dir = config.collect.resolved_review_dir(&config.data_root());
    if let Some(why) = config.collect.review_folder_problem(&dir) {
        return Err(Refusal {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: format!("Not queued: {why}"),
            folder_missing: true,
            needs_confirm: None,
        });
    }
    let p = check::preview(config, &request, cap)
        .map_err(|e| Refusal::bad(format!("Not queued: {e:#}")))?;
    if let Some(why) = p.refused {
        return Err(Refusal::bad(format!("Not queued: {}", for_the_page(&why))));
    }
    // A rerun replaces the open suggestions of the frames it checks (with the closer look, also
    // open `tighten` of the labels it answers): asked once, never silently.
    if p.open_suggestions + p.open_tightens > 0 && !replace_open {
        return Err(Refusal {
            status: StatusCode::CONFLICT,
            message: format!("Not queued: {}.", p.replace_text()),
            folder_missing: false,
            needs_confirm: Some((p.open_suggestions, p.open_tightens, p.open_frames)),
        });
    }
    let mut job = check::plan_refine(config, request, cap)
        .map_err(|e| Refusal::bad(format!("Not queued: {}", for_the_page(&format!("{e:#}")))))?;
    job.predictor = Some(Arc::new(match runtimes {
        Some(r) => LocalPredictor::resolving(config.clone(), r),
        None => LocalPredictor::new(config.clone(), None),
    }));
    let title = Task::title(&job);
    let id = enqueue(job, &busy_message).map_err(|e| match e {
        NotQueued::Refused(m) => conflict(m),
        NotQueued::Failed(m) => Refusal::bad(format!("Not queued: {m}")),
    })?;
    Ok((id, title))
}

/// `POST /v1/refine/check` with `{folds?, epochs?, scenes?, cameras?, gpu?, allow_large?,
/// replace_open?, ignore_memory_check?}` (the last: start even when the memory commit check would
/// refuse): queue the dataset check; 200 `{success: true, id, message}` (the task id, in
/// `GET /v1/train/jobs` and `GET /v1/train` `tasks[]`), or a refusal `{success: false, message,
/// folder_missing}`: 400 for a bad field, too few frames or a plan that cannot run, 409 for a check
/// already in the queue, 503 for an unplugged review folder. A check that would replace open
/// suggestions on the frames it checks (with the closer look, open `tighten` too: `open_tightens`,
/// a bound) is 409 `{success: false, needs_confirm: true, open_suggestions, open_tightens,
/// open_frames, folder_missing: false, message}` unless `replace_open` is true; nothing is queued
/// then.
pub(super) async fn start(
    State(shared): State<Shared>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let b: CheckBody = match json_body(&headers, body) {
        Ok(b) => b,
        Err((status, message)) => return json_fail(status, message),
    };
    blocking(move || {
        let request = match build_request(Fields {
            folds: b.folds,
            epochs: b.epochs,
            scenes: &b.scenes,
            cameras: &b.cameras,
            gpu: b.gpu,
            allow_large: b.allow_large,
            tighten: b.tighten,
            model: b.model,
        }) {
            Ok(r) => check::RefineRequest {
                ignore_memory_check: b.ignore_memory_check,
                ..r
            },
            Err(m) => return json_fail(StatusCode::BAD_REQUEST, m),
        };
        let state = shared.current();
        let config = state.config_read().clone();
        let cap = crate::training::capability_now();
        let tasks = runs::tasks(&state);
        let queue = runs::service(&shared);
        // Resolved at each prediction: a queued check pins no retired generation's runtimes.
        let runtimes: Option<crate::training::autolabel::relabel::RuntimesResolver> = Some({
            let s = shared.clone();
            Arc::new(move || s.current().registry.runtimes().cloned())
        });
        match start_check(
            &config,
            request,
            b.replace_open,
            &cap,
            &tasks,
            runtimes,
            &|job, rule| queue.enqueue_task_unless(Box::new(job), rule),
        ) {
            Ok((id, title)) => Json(serde_json::json!({
                "success": true,
                "id": id,
                "message": format!(
                    "Queued: {title}. It writes suggestions only: no box changes until you \
                     confirm one on the Review tab."
                ),
            }))
            .into_response(),
            Err(r) => r.into_response(),
        }
    })
    .await
}

/// The Refine tab's routes (admin, [`crate::server::admin_routes`]), with their body limits.
pub(super) fn routes() -> Vec<(&'static str, MethodRouter<Shared>)> {
    vec![
        ("/train/refine", get(page)),
        ("/v1/refine", get(status)),
        ("/v1/refine/preview", get(preview)),
        (
            "/v1/refine/check",
            post(start).layer(DefaultBodyLimit::max(BODY_LIMIT)),
        ),
        ("/v1/refine/spots", get(spots::spots)),
        ("/v1/refine/coverage", get(coverage::coverage)),
        (
            "/v1/refine/accept-spot",
            post(spots::accept_spot_route).layer(DefaultBodyLimit::max(CARD_BODY_LIMIT)),
        ),
        (
            "/v1/refine/static-cap",
            post(spots::static_cap).layer(DefaultBodyLimit::max(CARD_BODY_LIMIT)),
        ),
        ("/v1/refine/floor", get(floor::floor)),
        (
            "/v1/refine/size-floor",
            post(floor::size_floor).layer(DefaultBodyLimit::max(CARD_BODY_LIMIT)),
        ),
        (
            "/v1/refine/ignore-mode",
            post(floor::ignore_mode).layer(DefaultBodyLimit::max(CARD_BODY_LIMIT)),
        ),
        (
            "/v1/refine/resolve-small",
            post(floor::resolve_small).layer(DefaultBodyLimit::max(CARD_BODY_LIMIT)),
        ),
    ]
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
