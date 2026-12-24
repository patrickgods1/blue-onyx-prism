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

use super::busy::{self, State};
use super::{Removed, caches, remove_counted};
use crate::config::Config;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Name prefix of the hard-link probe files ([`crate::training::preflight`], the dataset check's
/// placement): made in folders the sweep owns, so one a crash left is removed after
/// [`TEMP_MIN_AGE`].
pub const LINK_PROBE_PREFIX: &str = ".bop-link-probe-";

/// The folder of the training folder that holds one record per review export being built
/// ([`write_export_record`]): `<32 hex>.txt`, naming the export's scratch folder, written before
/// the folder is made and removed once it is dealt with. A sweep after a crash finds the scratch
/// folder of an export into a folder of the user's choice through it (one under
/// `<training dir>/exports` is found by its name too).
pub const EXPORTS_PENDING_DIR: &str = "exports-pending";

/// Time between storage sweeps.
pub const INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);

/// The work folders of the training queue's jobs: `<training dir>/<sub>/<task id>`.
pub const WORK_DIRS: [(&str, WorkKind); 4] = [
    ("autolabel", WorkKind::Autolabel),
    ("imports", WorkKind::Import),
    ("overlaps", WorkKind::Overlaps),
    ("refine", WorkKind::Refine),
];

/// The work that may live on the dataset's volume instead, in [`NEAR_DATASET_DIR`]
/// ([`near_dataset_base`]): the dataset check's fold folders, so their exports hard-link the
/// frames ([`crate::training::refine::job`]).
pub const NEAR_WORK_DIRS: [(&str, WorkKind); 1] = [("refine", WorkKind::Refine)];

/// The folder beside the folder under review that holds [`NEAR_WORK_DIRS`]:
/// `<parent>/.blue-onyx-prism-work/<sub>/<task id>`, held busy like any work folder.
pub const NEAR_DATASET_DIR: &str = ".blue-onyx-prism-work";

/// The file in a work folder naming its part elsewhere (one absolute path): written before that
/// part is made, so a sweep that removes a crashed job's work folder removes that part too
/// ([`elsewhere_of`]), wherever the configured folders point by then.
pub const ELSEWHERE_FILE: &str = "elsewhere.txt";

/// `<parent of review_dir>/.blue-onyx-prism-work`; None when `review_dir` has no parent, or that
/// folder would lie inside one of `dataset_dirs` (the dataset's walkers and exports never see work
/// folders).
pub fn near_dataset_base(review_dir: &Path, dataset_dirs: &[PathBuf]) -> Option<PathBuf> {
    let abs = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    let review = abs(review_dir);
    let parent = review.parent().filter(|p| !p.as_os_str().is_empty())?;
    let base = parent.join(NEAR_DATASET_DIR);
    let inside = |d: &Path| {
        let d = abs(d);
        base.starts_with(&d)
            || d.canonicalize()
                .ok()
                .zip(parent.canonicalize().ok())
                .is_some_and(|(d, p)| p.join(NEAR_DATASET_DIR).starts_with(d))
    };
    (!dataset_dirs.iter().any(|d| inside(d))).then_some(base)
}

/// Whose work folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkKind {
    Autolabel,
    Import,
    Overlaps,
    /// A dataset check: its fold exports and fold models, all rebuildable.
    Refine,
}

impl WorkKind {
    pub fn as_str(self) -> &'static str {
        match self {
            WorkKind::Autolabel => "auto-label",
            WorkKind::Import => "import",
            WorkKind::Overlaps => "overlap check",
            WorkKind::Refine => "refine check",
        }
    }
}

/// What a sweep looks at, resolved from the config.
#[derive(Debug, Clone)]
pub struct Settings {
    config: Box<Config>,
    /// The config file, when known: its folder holds the config's and the benchmark files' temps.
    config_path: Option<PathBuf>,
}

impl Settings {
    pub fn for_config(config: &Config) -> Self {
        Self {
            config: Box::new(config.clone()),
            config_path: None,
        }
    }

    /// The same, also sweeping the temporary files beside the config file `path`.
    pub fn with_config_path(mut self, path: &Path) -> Self {
        self.config_path = Some(path.to_path_buf());
        self
    }

    /// The folders whose crash-left temporary files [`sweep_temp_files`] removes (not recursive):
    /// the config's folder, the data root, `auth/` and `auth/tls/`, `tools/hf/`, the ONNX Runtime
    /// folder, the training folder and its [`EXPORTS_PENDING_DIR`], the dataset and review folders
    /// with their `spots/` and `refine/`, the review folder's day folders when it is not the
    /// dataset folder, and `save_image_path`. The dataset folder's day folders are covered by the
    /// dataset prune ([`crate::retention`]).
    pub fn temp_dirs(&self) -> Vec<PathBuf> {
        let root = self.config.data_root();
        let auth = root.join(crate::private_dir::DIR_NAME);
        let training = self.training_dir();
        let mut v = vec![
            root.clone(),
            auth.join(crate::tls::DIR_NAME),
            auth,
            root.join(crate::resources::export::TOOLS_DIR).join("hf"),
            root.join("onnxruntime"),
            training.join(EXPORTS_PENDING_DIR),
            training,
        ];
        let dataset_dirs = self.dataset_dirs();
        for d in &dataset_dirs {
            v.push(d.join(crate::collect::labels::spots::SPOTS_DIR));
            v.push(d.join(crate::training::refine::report::REPORT_DIR));
        }
        // The review folder's day folders: label saves write there, and only the dataset folder's
        // are pruned. Listed from the known layout (scene/camera/day), never deeper.
        if let [dataset, review] = dataset_dirs.as_slice()
            && dataset != review
        {
            v.extend(crate::collect::layout::day_dirs(review));
        }
        if let Some(dir) = self.config_path.as_deref().and_then(Path::parent) {
            v.push(if dir.as_os_str().is_empty() {
                PathBuf::from(".")
            } else {
                dir.to_path_buf()
            });
        }
        v.extend(dataset_dirs);
        // Annotated image saves go through `fsx::write_atomic` (`crate::image::save_annotated`),
        // flat in that folder; resolved as the saver and the retention prune resolve it.
        if let Some(p) = self
            .config
            .save_image_path
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty())
        {
            v.push(crate::resolve_path(p));
        }
        v.sort();
        v.dedup();
        v
    }

    /// Fixed temporary names that writers used before [`crate::fsx::write_atomic`]: a crash of
    /// an older version may have left one, and nothing writes them any more.
    fn legacy_temp_names(&self) -> Vec<String> {
        let mut v = vec![
            "runs.json.tmp".to_string(),
            "tasks.json.tmp".to_string(),
            format!("{}.tmp", crate::backend::libs::ORT_ACTIVE_FILE),
        ];
        if let Some(name) = self
            .config_path
            .as_deref()
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
        {
            v.push(format!("{name}.tmp"));
        }
        v
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// `cache_dir`, None when caching is off.
    pub fn cache_root(&self) -> Option<PathBuf> {
        self.config.cache_dir_path()
    }

    pub fn models_dir(&self) -> PathBuf {
        self.config.data_path(&self.config.models_dir)
    }

    pub fn training_dir(&self) -> PathBuf {
        crate::training::training_dir(&self.config)
    }

    /// Where training runs stage their model (`.<name>.train-staging`): the models folder and
    /// every distinct `install_dir` the run records name. `runs.json` is only read
    /// ([`crate::training::task::read_records`]: never moved aside or written, whatever it holds;
    /// the training queue deals with damage).
    pub fn staging_dirs(&self) -> Vec<PathBuf> {
        let runs: Vec<crate::training::service::RunRecord> =
            crate::training::task::read_records(&crate::training::runs_file(&self.config));
        let mut v = vec![self.models_dir()];
        v.extend(runs.iter().filter_map(|r| {
            r.request
                .install_dir
                .as_deref()
                .filter(|d| !d.as_os_str().is_empty())
                .map(|d| self.config.data_path(d))
        }));
        v.sort();
        v.dedup();
        v
    }

    /// Where hard-link probes ([`LINK_PROBE_PREFIX`]) are made: `<training dir>/runs` (a run's
    /// preflight), each [`Settings::near_dataset_bases`] (the dataset check's placement), and the
    /// training folder itself (where versions before the probes had a folder of their own made
    /// them).
    pub fn link_probe_dirs(&self) -> Vec<PathBuf> {
        let training = self.training_dir();
        let mut v = vec![
            training.join(crate::training::preflight::LINK_PROBE_DIR),
            training,
        ];
        v.extend(self.near_dataset_bases());
        v.sort();
        v.dedup();
        v
    }

    /// The model files there are now: `.onnx` files of the models folder and every configured
    /// model's path.
    pub fn model_files(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = std::fs::read_dir(self.models_dir())
            .map(|rd| {
                rd.flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.extension()
                            .is_some_and(|x| x.eq_ignore_ascii_case("onnx"))
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.extend(
            self.config
                .models
                .iter()
                .map(|m| self.config.data_path(&m.path)),
        );
        out.sort();
        out.dedup();
        out
    }

    /// Where [`NEAR_WORK_DIRS`] may be: [`near_dataset_base`] of each dataset folder.
    pub fn near_dataset_bases(&self) -> Vec<PathBuf> {
        let dirs = self.dataset_dirs();
        let mut out: Vec<PathBuf> = dirs
            .iter()
            .filter_map(|d| near_dataset_base(d, &dirs))
            .collect();
        out.dedup();
        out
    }

    /// The dataset folder and the folder under review (one entry when they are the same).
    pub fn dataset_dirs(&self) -> Vec<PathBuf> {
        let root = self.config.data_root();
        let mut v = vec![
            self.config.collect.resolved_dir(&root),
            self.config.collect.resolved_review_dir(&root),
        ];
        v.dedup();
        v
    }

    /// The log folder (`log_path`), None when logs go to stdout.
    pub fn log_dir(&self) -> Option<PathBuf> {
        self.config.log_path.as_deref().map(crate::resolve_path)
    }
}

/// What one sweep did.
#[derive(Debug, Default)]
pub struct Report {
    pub removed: Vec<Removed>,
    /// Folders kept although they looked like leftovers, with why.
    pub kept: Vec<String>,
    /// Review queues compacted: (folder, lines dropped).
    pub compacted: Vec<(PathBuf, usize)>,
    /// The sweep ended early for a stop; what it did not reach waits for the next one.
    pub stopped: bool,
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

/// How old a temporary file must be before [`sweep_temp_files`] removes it: an atomic write lives
/// for milliseconds, so one this old was left by a crash, a kill or a full disk.
pub const TEMP_MIN_AGE: Duration = Duration::from_secs(60 * 60);

/// Whether `name` in one of [`Settings::temp_dirs`] is a temporary file of an atomic write:
/// the [`crate::fsx::is_temp_name`] shape, or one of the `legacy` fixed names.
pub fn is_leftover_temp(name: &str, legacy: &[String]) -> bool {
    crate::fsx::is_temp_name(name) || legacy.iter().any(|l| l == name)
}

/// Remove the temporary files of atomic writes that a crash, a kill or a full disk left in
/// [`Settings::temp_dirs`]: regular files only, of the exact shapes [`is_leftover_temp`]
/// accepts, last modified at least [`TEMP_MIN_AGE`] before `now` (a write in progress is never
/// that old).
pub fn sweep_temp_files(s: &Settings, now: SystemTime, out: &mut Vec<Removed>) {
    temp_files_until(s, now, out, &|| false);
}

/// [`sweep_temp_files`], asking `stop` before each file.
fn temp_files_until(
    s: &Settings,
    now: SystemTime,
    out: &mut Vec<Removed>,
    stop: &dyn Fn() -> bool,
) {
    let legacy = s.legacy_temp_names();
    for dir in s.temp_dirs() {
        let done = old_files_in(
            &dir,
            now,
            &|name| is_leftover_temp(name, &legacy),
            "temporary file of a write a crash cut off",
            out,
            stop,
        );
        if !done {
            return;
        }
    }
}

/// Whether `name` is a hard-link probe's ([`LINK_PROBE_PREFIX`] and something after it).
pub fn is_link_probe(name: &str) -> bool {
    name.len() > LINK_PROBE_PREFIX.len() && name.starts_with(LINK_PROBE_PREFIX)
}

/// Remove the hard-link probes a crash left between their link and unlink in
/// [`Settings::link_probe_dirs`]: regular files named [`is_link_probe`], at least
/// [`TEMP_MIN_AGE`] old (a probe lives for microseconds). A probe is a second name of a frame:
/// removing it frees nothing but lets the frame's own deletion free its bytes.
pub fn sweep_link_probes(s: &Settings, now: SystemTime, out: &mut Vec<Removed>) {
    link_probes_until(s, now, out, &|| false);
}

/// [`sweep_link_probes`], asking `stop` before each file.
fn link_probes_until(
    s: &Settings,
    now: SystemTime,
    out: &mut Vec<Removed>,
    stop: &dyn Fn() -> bool,
) {
    for dir in s.link_probe_dirs() {
        let done = old_files_in(
            &dir,
            now,
            &is_link_probe,
            "hard-link probe a crash left (a second name of a frame)",
            out,
            stop,
        );
        if !done {
            return;
        }
    }
}

/// Whether `p` was last modified at least [`TEMP_MIN_AGE`] before `now` (False when unknown).
fn old_enough(p: &Path, now: SystemTime) -> bool {
    std::fs::symlink_metadata(p)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|m| now.duration_since(m).ok())
        .is_some_and(|age| age >= TEMP_MIN_AGE)
}

/// Remove the regular files directly in `dir` (never a folder or a link's target) whose name
/// `wanted` accepts and that are at least [`TEMP_MIN_AGE`] old. False when `stop` ended it.
fn old_files_in(
    dir: &Path,
    now: SystemTime,
    wanted: &dyn Fn(&str) -> bool,
    why: &str,
    out: &mut Vec<Removed>,
    stop: &dyn Fn() -> bool,
) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return true;
    };
    for e in rd.flatten() {
        if stop() {
            return false;
        }
        if !e.file_name().to_str().is_some_and(wanted) {
            continue;
        }
        let p = e.path();
        let is_file = std::fs::symlink_metadata(&p).is_ok_and(|m| m.is_file());
        if is_file && old_enough(&p, now) {
            remove_counted(&p, why, out);
        }
    }
    true
}

/// Unused cache folders and the CoreML orphans.
pub fn sweep_caches(s: &Settings, now: SystemTime, out: &mut Vec<Removed>) {
    sweep_caches_until(s, now, out, &|| false);
}

/// [`sweep_caches`], asking `stop` between its two steps.
fn sweep_caches_until(
    s: &Settings,
    now: SystemTime,
    out: &mut Vec<Removed>,
    stop: &dyn Fn() -> bool,
) {
    let Some(root) = s.cache_root() else { return };
    caches::sweep_unused(&root, now, out);
    if !stop() {
        caches::sweep_compiled(&root, &s.model_files(), now, out);
    }
    let coreml = root.join("coreml");
    if coreml.is_dir() && !stop() {
        caches::sweep_coreml(&coreml, &s.model_files(), now, out);
    }
}

/// How long `tools/uv-cache` stays after its newest top-level entry last changed before the
/// sweep removes it: a retry of a failed setup within a day resumes from the wheels it holds.
pub const UV_CACHE_MIN_AGE: Duration = Duration::from_secs(24 * 60 * 60);

/// `tools/.model-export.lock` held by this process for a removal under `tools/`: unlocked when
/// dropped (a child forked by another thread may share the descriptor until it execs, so closing
/// alone could leave the lock held for that moment).
pub(super) struct ExportLockHeld(std::fs::File);

impl Drop for ExportLockHeld {
    fn drop(&mut self) {
        let _ = fs4::FileExt::unlock(&self.0);
    }
}

/// Take the export lock of `paths` (in an existing `tools/` folder; the lock file is created
/// there like the export creates it, never deleted) without waiting past `grace` (a lock dropped
/// a moment ago may still look held, [`crate::resources::export::train::LOCK_GRACE`]). None while
/// an export or a training environment setup holds it, or when there is no `tools/` folder.
///
/// Only this lock, not `tools/.train.lock`: every uv run holds the export lock (an export's
/// stages and a training setup's `prepare_env`), while a training
/// run, which never runs uv, takes the training lock without waiting and would fail if a sweep
/// held it during a long removal.
pub(super) fn try_export_lock(
    paths: &crate::resources::export::Paths,
    grace: Duration,
) -> std::io::Result<Option<ExportLockHeld>> {
    if !paths.tools.is_dir() {
        return Ok(None);
    }
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(paths.lock_file())?;
    let waited = crate::fsx::lock_wait_with(
        &file,
        crate::fsx::LockKind::Exclusive,
        crate::fsx::deadline_after(grace),
        crate::fsx::Pauses::fixed(Duration::from_millis(20)),
        || true,
    )?;
    Ok((waited == crate::fsx::Waited::Held).then_some(ExportLockHeld(file)))
}

/// The newest modification time of `dir` and its top-level entries (None when `dir` is missing).
fn newest_top_level(dir: &Path) -> Option<SystemTime> {
    let own = std::fs::symlink_metadata(dir).ok()?.modified().ok();
    let entries = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| std::fs::symlink_metadata(e.path()).ok()?.modified().ok());
    own.into_iter().chain(entries).max()
}

/// Why the uv cache was not removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UvCacheKept {
    /// There is none.
    Missing,
    /// Changed less than the minimum age ago.
    Fresh,
    /// An export or a training environment setup holds the export lock (its uv may be filling
    /// the cache), with the message to show.
    Busy(String),
    /// The removal failed (logged by [`super::remove_counted`]).
    Failed,
}

/// Remove `tools/uv-cache` of `paths` when it is at least `min_age` old by
/// [`newest_top_level`] (None = whatever its age, the Storage card's Clear) and the export lock
/// is free ([`try_export_lock`]); recorded in `out`.
pub fn remove_uv_cache(
    paths: &crate::resources::export::Paths,
    min_age: Option<Duration>,
    now: SystemTime,
    why: &str,
    out: &mut Vec<Removed>,
) -> Result<(), UvCacheKept> {
    let dir = &paths.uv_cache;
    if !std::fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        return Err(UvCacheKept::Missing);
    }
    if let Some(min) = min_age {
        let old = newest_top_level(dir)
            .and_then(|t| now.duration_since(t).ok())
            .is_some_and(|age| age >= min);
        if !old {
            return Err(UvCacheKept::Fresh);
        }
    }
    let busy = || {
        UvCacheKept::Busy(format!(
            "an export or a training environment setup is running (in this service or a \
             `blue-onyx-prism fetch` / `train` command) and holds {}; its uv may be using {}. \
             Wait for it to finish, then clear again",
            paths.lock_file().display(),
            dir.display()
        ))
    };
    let _held = match try_export_lock(paths, crate::resources::export::train::LOCK_GRACE) {
        Ok(Some(h)) => h,
        Ok(None) => return Err(busy()),
        Err(e) => {
            tracing::debug!("storage: locking {}: {e}", paths.lock_file().display());
            return Err(busy());
        }
    };
    if remove_counted(dir, why, out) {
        Ok(())
    } else {
        Err(UvCacheKept::Failed)
    }
}

/// The sweep's step for `tools/uv-cache` (see the module docs): removed once
/// [`UV_CACHE_MIN_AGE`] old while no export or training setup holds the export lock.
pub fn sweep_uv_cache(s: &Settings, now: SystemTime, out: &mut Vec<Removed>) {
    let paths = crate::resources::export::Paths::for_config(s.config());
    if let Err(UvCacheKept::Busy(why)) = remove_uv_cache(
        &paths,
        Some(UV_CACHE_MIN_AGE),
        now,
        "uv package cache a failed or cancelled environment setup left (rebuildable)",
        out,
    ) {
        tracing::debug!("storage: kept the uv cache for now: {why}");
    }
}

/// Whether `name` is a training run's staging folder (`.<name>.train-staging`).
pub fn is_staging_name(name: &str) -> bool {
    name.len() > ".train-staging".len() + 1
        && name.starts_with('.')
        && name.ends_with(".train-staging")
}

/// The staging folders under `models_dir` no running training holds (a staging folder outlives
/// its run only after a crash or a failed cleanup: nothing keeps one on purpose).
pub fn leftover_staging(models_dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(models_dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter(|e| e.file_name().to_str().is_some_and(is_staging_name))
        .map(|e| e.path())
        .filter(|p| !matches!(busy::probe(p), State::Live))
        .collect();
    out.sort();
    out
}

/// Remove the leftover staging folders of `models_dir` and the markers of crashed runs.
pub fn sweep_staging(models_dir: &Path, out: &mut Vec<Removed>) {
    staging_until(models_dir, out, &|| false);
}

/// [`sweep_staging`], asking `stop` before each folder.
fn staging_until(models_dir: &Path, out: &mut Vec<Removed>, stop: &dyn Fn() -> bool) {
    let Ok(rd) = std::fs::read_dir(models_dir) else {
        return;
    };
    let mut targets: Vec<PathBuf> = Vec::new();
    for e in rd.flatten() {
        let Some(name) = e.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let path = e.path();
        if is_staging_name(&name) && e.file_type().is_ok_and(|t| t.is_dir()) {
            targets.push(path);
        } else if let Some(t) = busy::target_of(&path)
            && t.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(is_staging_name)
        {
            targets.push(t);
        }
    }
    targets.sort();
    targets.dedup();
    for t in targets {
        if stop() {
            return;
        }
        match busy::probe(&t) {
            State::Live => {}
            State::Ended => {
                if t.exists() {
                    remove_counted(&t, "staging folder of an interrupted training run", out);
                }
            }
            State::Crashed(claim) => {
                if !t.exists()
                    || remove_counted(&t, "staging folder of a training run that crashed", out)
                {
                    claim.finish();
                }
            }
        }
    }
}

/// [`leftover_staging`] of every [`Settings::staging_dirs`] entry.
pub fn leftover_staging_all(s: &Settings) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = s
        .staging_dirs()
        .iter()
        .flat_map(|d| leftover_staging(d))
        .collect();
    out.sort();
    out.dedup();
    out
}

/// The 32 hex digits of a review export's scratch folder name (`.building-<id>` inside an
/// existing target, `.<target name>.building-<id>` beside a new one), None for any other name.
fn building_id(name: &str) -> Option<&str> {
    let (head, id) = name.rsplit_once(".building-")?;
    let hex = id.len() == 32
        && id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    let head_ok = head.is_empty() || (head.len() > 1 && head.starts_with('.'));
    (hex && head_ok).then_some(id)
}

/// Whether `name` is a review export's scratch folder
/// ([`crate::collect::labels::export`]'s staging): `.building-<32 hex>` or
/// `.<name>.building-<32 hex>`, nothing else.
pub fn is_building_name(name: &str) -> bool {
    building_id(name).is_some()
}

/// Write the record of the export scratch folder `scratch` into `pending_dir`
/// ([`EXPORTS_PENDING_DIR`]) before the folder is made; the export removes it once the folder is
/// dealt with. Its path, or why it could not be written (`scratch` must have an
/// [`is_building_name`] name).
pub fn write_export_record(pending_dir: &Path, scratch: &Path) -> std::io::Result<PathBuf> {
    let id = scratch
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(building_id)
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{} is no export scratch folder", scratch.display()),
            )
        })?;
    let record = pending_dir.join(format!("{id}.txt"));
    let abs = std::path::absolute(scratch)?;
    let opts = crate::fsx::Options {
        create_parent: true,
        ..Default::default()
    };
    crate::fsx::write_atomic_with(&record, abs.to_string_lossy().as_bytes(), &opts)
        .map_err(std::io::Error::from)?;
    Ok(record)
}

/// One record of [`EXPORTS_PENDING_DIR`]: the file, and the scratch folder it names when it names
/// one that can only be that export's (an absolute path whose name is a scratch folder's with the
/// record's id; anything else in the file is ignored, so a sweep never removes a folder a stray
/// file names).
struct ExportRecord {
    file: PathBuf,
    scratch: Option<PathBuf>,
}

fn export_records(pending_dir: &Path) -> Vec<ExportRecord> {
    let Ok(rd) = std::fs::read_dir(pending_dir) else {
        return Vec::new();
    };
    let mut out: Vec<ExportRecord> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_string();
            let id = name.strip_suffix(".txt").filter(|id| {
                id.len() == 32
                    && id
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            })?;
            let scratch = std::fs::read_to_string(e.path())
                .ok()
                .map(|t| PathBuf::from(t.trim()))
                .filter(|p| {
                    p.is_absolute()
                        && p.file_name().and_then(|n| n.to_str()).and_then(building_id) == Some(id)
                });
            Some(ExportRecord {
                file: e.path(),
                scratch,
            })
        })
        .collect();
    out.sort_by(|a, b| a.file.cmp(&b.file));
    out
}

/// The scratch folders (and the markers of scratch folders) directly in `dir`.
fn scratch_in(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let path = e.path();
        let Ok(kind) = e.file_type() else { continue };
        if kind.is_dir() && e.file_name().to_str().is_some_and(is_building_name) {
            out.push(path);
        } else if kind.is_file()
            && let Some(t) = busy::target_of(&path)
            && t.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(is_building_name)
        {
            out.push(t);
        }
    }
}

/// The scratch folders under `<training dir>/exports`: in it and in each of its first-level
/// folders (an export into an existing folder builds inside it), never deeper or through a link.
fn scratch_under_exports(training_dir: &Path) -> Vec<PathBuf> {
    let exports = training_dir.join("exports");
    let mut out = Vec::new();
    scratch_in(&exports, &mut out);
    if let Ok(rd) = std::fs::read_dir(&exports) {
        for e in rd.flatten() {
            let named_scratch = e.file_name().to_str().is_some_and(is_building_name);
            if e.file_type().is_ok_and(|t| t.is_dir()) && !named_scratch {
                scratch_in(&e.path(), &mut out);
            }
        }
    }
    out
}

/// A review export's scratch folder no running export holds ([`export_scratch`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ExportScratch {
    pub path: PathBuf,
    /// Its export crashed (the sweep removes it); else there is no marker: an older version's,
    /// or a finished export whose final move failed, kept on purpose (only listed).
    pub crashed: bool,
}

/// The scratch folders of review exports that exist and that no running export holds: under
/// `<training dir>/exports` and those the [`EXPORTS_PENDING_DIR`] records name.
pub fn export_scratch(s: &Settings) -> Vec<ExportScratch> {
    let training = s.training_dir();
    let mut paths = scratch_under_exports(&training);
    paths.extend(
        export_records(&training.join(EXPORTS_PENDING_DIR))
            .into_iter()
            .filter_map(|r| r.scratch),
    );
    paths.sort();
    paths.dedup();
    paths
        .into_iter()
        .filter(|p| p.is_dir())
        .filter_map(|path| match busy::probe(&path) {
            State::Live => None,
            State::Ended => Some(ExportScratch {
                path,
                crashed: false,
            }),
            // Probed without keeping the claim: the sweep claims it again.
            State::Crashed(_) => Some(ExportScratch {
                path,
                crashed: true,
            }),
        })
        .collect()
}

/// Remove the scratch folders of review exports that crashed (and their markers), then the
/// [`EXPORTS_PENDING_DIR`] records nothing needs any more.
pub fn sweep_export_scratch(s: &Settings, now: SystemTime, out: &mut Vec<Removed>) {
    export_scratch_until(s, now, out, &|| false);
}

/// [`sweep_export_scratch`], asking `stop` before each folder and record.
fn export_scratch_until(
    s: &Settings,
    now: SystemTime,
    out: &mut Vec<Removed>,
    stop: &dyn Fn() -> bool,
) {
    let training = s.training_dir();
    let records = export_records(&training.join(EXPORTS_PENDING_DIR));
    let mut targets = scratch_under_exports(&training);
    targets.extend(records.iter().filter_map(|r| r.scratch.clone()));
    targets.sort();
    targets.dedup();
    let mut removed: Vec<PathBuf> = Vec::new();
    for t in targets {
        if stop() {
            return;
        }
        // Only a crash is provably orphan: a folder with no marker may be a finished export
        // kept on purpose, or an older version's (listed on the Storage card, never removed).
        if let State::Crashed(claim) = busy::probe(&t)
            && (!t.exists()
                || remove_counted(&t, "unfinished review export a crash or stop cut off", out))
        {
            claim.finish();
            removed.push(t);
        }
    }
    for r in records {
        if stop() {
            return;
        }
        // A record goes once its folder is dealt with: removed now, or ended (no marker) for at
        // least TEMP_MIN_AGE, which a record made just before its export's marker never is.
        let done = match &r.scratch {
            Some(t) if removed.contains(t) => true,
            Some(t) => matches!(busy::probe(t), State::Ended) && old_enough(&r.file, now),
            None => old_enough(&r.file, now),
        };
        if done
            && let Err(e) = std::fs::remove_file(&r.file)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::debug!(
                "storage: removing the export record {}: {e}",
                r.file.display()
            );
        }
    }
}

/// A work folder of a job that crashed.
#[derive(Debug, Clone, PartialEq)]
pub struct CrashedWork {
    pub kind: WorkKind,
    pub dir: PathBuf,
}

/// Work folders that are neither running nor crashed: kept on purpose (an import's keep work, an
/// auto-label's proposals it could not write) or left by a version without busy markers.
pub fn kept_work(training_dir: &Path) -> Vec<CrashedWork> {
    kept_in(training_dir, &WORK_DIRS)
}

/// [`kept_work`] of the training folder and of [`Settings::near_dataset_bases`].
pub fn kept_all(s: &Settings) -> Vec<CrashedWork> {
    let mut out = kept_work(&s.training_dir());
    for base in s.near_dataset_bases() {
        out.extend(kept_in(&base, &NEAR_WORK_DIRS));
    }
    out
}

fn kept_in(root: &Path, dirs: &[(&str, WorkKind)]) -> Vec<CrashedWork> {
    let mut out = Vec::new();
    for &(sub, kind) in dirs {
        let Ok(rd) = std::fs::read_dir(root.join(sub)) else {
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            if e.file_type().is_ok_and(|t| t.is_dir()) && !busy::marker_of(&p).exists() {
                out.push(CrashedWork { kind, dir: p });
            }
        }
    }
    out.sort_by(|a, b| a.dir.cmp(&b.dir));
    out
}

/// The markers of crashed jobs under `training_dir` (their folders may be gone already).
pub fn crashed_work(training_dir: &Path) -> Vec<CrashedWork> {
    crashed_in(training_dir, &WORK_DIRS)
}

/// [`crashed_work`] of the training folder, then of [`Settings::near_dataset_bases`] (the
/// dataset check's fold folders on the dataset's volume).
pub fn crashed_all(s: &Settings) -> Vec<CrashedWork> {
    let mut out = crashed_work(&s.training_dir());
    for base in s.near_dataset_bases() {
        out.extend(crashed_in(&base, &NEAR_WORK_DIRS));
    }
    out
}

fn crashed_in(root: &Path, dirs: &[(&str, WorkKind)]) -> Vec<CrashedWork> {
    let mut out = Vec::new();
    for &(sub, kind) in dirs {
        let Ok(rd) = std::fs::read_dir(root.join(sub)) else {
            continue;
        };
        for e in rd.flatten() {
            let Some(t) = busy::target_of(&e.path()) else {
                continue;
            };
            if !e.file_type().is_ok_and(|t| t.is_file()) {
                continue;
            }
            // Probed without keeping the claim: the sweep claims it again.
            if matches!(busy::probe(&t), State::Crashed(_)) {
                out.push(CrashedWork { kind, dir: t });
            }
        }
    }
    out.sort_by(|a, b| a.dir.cmp(&b.dir));
    out
}

/// Deal with the crashed work folders: an auto-label's proposals are written first; then the
/// folder goes. A folder whose proposals could not all be written stays (with its marker, so the
/// next sweep tries again) and the reason goes to `rep.kept`.
pub fn sweep_work(s: &Settings, rep: &mut Report) {
    work_until(s, rep, &|| false);
}

/// [`sweep_work`], asking `stop` before each folder (one not reached keeps its marker).
fn work_until(s: &Settings, rep: &mut Report, stop: &dyn Fn() -> bool) {
    for w in crashed_all(s) {
        if stop() {
            return;
        }
        let State::Crashed(claim) = busy::probe(&w.dir) else {
            continue;
        };
        if !w.dir.exists() {
            claim.finish();
            continue;
        }
        if w.kind == WorkKind::Autolabel
            && let Err(why) = recover_autolabel(&w.dir, s.config())
        {
            tracing::warn!("storage: kept {}: {why}", w.dir.display());
            rep.kept.push(format!("{}: {why}", w.dir.display()));
            continue;
        }
        let article = if w.kind == WorkKind::Refine {
            "a"
        } else {
            "an"
        };
        let why = format!("work folder of {article} {} that crashed", w.kind.as_str());
        // Its part on another volume first (the folder names it, [`ELSEWHERE_FILE`]).
        if let Some(far) = elsewhere_of(&w)
            && !sweep_elsewhere(&far, &why, rep)
        {
            continue;
        }
        if remove_counted(&w.dir, &why, &mut rep.removed) {
            claim.finish();
            remove_empty_near(&w.dir);
        }
    }
}

/// After a fold folder near the dataset (`<..>/.blue-onyx-prism-work/<sub>/<id>`) is removed, its
/// `<sub>/` and the [`NEAR_DATASET_DIR`] above it when they are empty now, as the check's own end
/// does: they sit in the user's folder. Nothing for any other path (a work folder in the training
/// folder); a folder that is not empty stays (`remove_dir` refuses it).
fn remove_empty_near(removed: &Path) {
    let Some(sub) = removed.parent() else { return };
    let Some(base) = sub.parent() else { return };
    if base.file_name().is_some_and(|n| n == NEAR_DATASET_DIR) {
        let _ = std::fs::remove_dir(sub);
        let _ = std::fs::remove_dir(base);
    }
}

/// The part elsewhere of the work folder `w` ([`ELSEWHERE_FILE`]), when it names one that can only
/// be this job's: `<..>/.blue-onyx-prism-work/<w's sub>/<w's name>` (an absolute path; anything
/// else in the file is ignored, so the sweep never removes a folder a stray file names).
pub fn elsewhere_of(w: &CrashedWork) -> Option<PathBuf> {
    let text = std::fs::read_to_string(w.dir.join(ELSEWHERE_FILE)).ok()?;
    let far = PathBuf::from(text.trim());
    let sub = NEAR_WORK_DIRS.iter().find(|(_, k)| *k == w.kind)?.0;
    let name = far.file_name()?;
    let in_sub = far.parent()?;
    let base = in_sub.parent()?;
    let ok = far.is_absolute()
        && Some(name) == w.dir.file_name()
        && in_sub.file_name().is_some_and(|n| n == sub)
        && base.file_name().is_some_and(|n| n == NEAR_DATASET_DIR);
    ok.then_some(far)
}

/// Remove `far`, the part elsewhere of a crashed job's work folder, unless a running job holds
/// it. Whether it is gone (the work folder may go too).
fn sweep_elsewhere(far: &Path, why: &str, rep: &mut Report) -> bool {
    match busy::probe(far) {
        State::Live => {
            rep.kept
                .push(format!("{}: a running job holds it", far.display()));
            false
        }
        State::Crashed(claim) => {
            let gone = !far.exists() || remove_counted(far, why, &mut rep.removed);
            if gone {
                claim.finish();
                remove_empty_near(far);
            }
            gone
        }
        State::Ended => {
            let gone = !far.exists() || remove_counted(far, why, &mut rep.removed);
            if gone {
                remove_empty_near(far);
            }
            gone
        }
    }
}

/// Write the finished proposals of the crashed auto-label in `work` to their frames. Err (why the
/// folder must stay) when some could not be written.
fn recover_autolabel(work: &Path, config: &Config) -> Result<(), String> {
    if !work
        .join(crate::training::autolabel::job::PROPOSALS_FILE)
        .is_file()
    {
        return Ok(());
    }
    match crate::training::autolabel::job::recover_crashed(work, config) {
        Ok(r) if r.frames_failed == 0 => {
            tracing::info!(
                "storage: {}: wrote the {} finished frame(s) of a crashed auto-label to their \
                 label files ({} queued for review)",
                work.display(),
                r.frames_saved,
                r.queued
            );
            Ok(())
        }
        Ok(r) => Err(format!(
            "{} of {} label files of a crashed auto-label could not be written (first: {}); \
             free disk space or fix the dataset folder's permissions, the next sweep tries again",
            r.frames_failed,
            r.frames_failed + r.frames_saved,
            r.first_error.as_deref().unwrap_or("unknown")
        )),
        Err(e) => Err(format!(
            "the finished frames of a crashed auto-label could not be written ({e:#}); the next \
             sweep tries again, or delete the folder by hand to drop them"
        )),
    }
}

/// Old log files under `dir`: `blue_onyx_prism.log*` files except the newest and any written in
/// the last day (the current day's file is never touched).
pub fn old_logs(dir: &Path, now: SystemTime) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<(PathBuf, SystemTime)> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("blue_onyx_prism.log"))
        })
        .filter_map(|e| Some((e.path(), e.metadata().ok()?.modified().ok()?)))
        .collect();
    files.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    files.pop();
    let day = Duration::from_secs(24 * 60 * 60);
    files
        .into_iter()
        .filter(|(_, m)| now.duration_since(*m).is_ok_and(|a| a >= day))
        .map(|(p, _)| p)
        .collect()
}

/// What the Storage card's Clear can act on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Clear {
    /// One cache folder, by name.
    Cache(String),
    Staging,
    /// The crashed work folders.
    Work,
    Logs,
    /// `tools/uv-cache`, whatever its age, while the export lock is free.
    UvCache,
}

impl Clear {
    /// From the card's id: `cache:<name>`, `staging`, `work`, `logs`, `uv-cache`.
    pub fn parse(id: &str) -> Option<Self> {
        match id {
            "staging" => Some(Self::Staging),
            "work" => Some(Self::Work),
            "logs" => Some(Self::Logs),
            "uv-cache" => Some(Self::UvCache),
            _ => id
                .strip_prefix("cache:")
                .filter(|n| caches::is_cache_name(n))
                .map(|n| Self::Cache(n.to_string())),
        }
    }
}

/// Run one Clear. The cache is looked up among the folders listed, never joined from the name.
pub fn clear(s: &Settings, what: &Clear) -> anyhow::Result<Report> {
    let mut rep = Report::default();
    match what {
        Clear::Cache(name) => {
            let root = s
                .cache_root()
                .ok_or_else(|| anyhow::anyhow!("caching is off (cache_dir is empty)"))?;
            let dir = caches::cache_dirs(&root)
                .into_iter()
                .find(|d| d.file_name().is_some_and(|n| n == name.as_str()))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "there is no cache folder {name} in {}; reload the page",
                        root.display()
                    )
                })?;
            caches::clear(&dir, &mut rep.removed);
        }
        Clear::Staging => {
            for dir in s.staging_dirs() {
                sweep_staging(&dir, &mut rep.removed);
            }
            sweep_export_scratch(s, SystemTime::now(), &mut rep.removed);
            crate::resources::export::sweep_leftovers(s.config(), &mut rep.removed, &|| false);
        }
        Clear::Work => sweep_work(s, &mut rep),
        Clear::UvCache => {
            let paths = crate::resources::export::Paths::for_config(s.config());
            match remove_uv_cache(
                &paths,
                None,
                SystemTime::now(),
                "uv package cache, cleared from the Storage card",
                &mut rep.removed,
            ) {
                Ok(()) | Err(UvCacheKept::Missing) | Err(UvCacheKept::Fresh) => {}
                Err(UvCacheKept::Busy(why)) => anyhow::bail!("{why}"),
                Err(UvCacheKept::Failed) => anyhow::bail!(
                    "{} could not be removed (a file may be open in another program, such as an \
                     antivirus scan); see the log, then clear again or delete it by hand",
                    paths.uv_cache.display()
                ),
            }
        }
        Clear::Logs => {
            if let Some(dir) = s.log_dir() {
                for p in old_logs(&dir, SystemTime::now()) {
                    remove_counted(
                        &p,
                        "old log file, cleared from the Storage card",
                        &mut rep.removed,
                    );
                }
            }
        }
    }
    Ok(rep)
}

/// Remove the review export `name` of `training_dir`'s `exports` folder (the Storage card's
/// Remove). The name must be one the card lists, never a path; an export a queued or running
/// training run reads is refused (also one whose run's busy marker another process holds,
/// [`crate::training::service::run_in_use`]), and so is one `configured` (`training.datasets`, resolved)
/// lists, which `train run` and the Train tab would then miss.
pub fn remove_export(
    training_dir: &Path,
    name: &str,
    runs: &[crate::training::service::RunRecord],
    configured: &[std::path::PathBuf],
) -> anyhow::Result<Removed> {
    let dir = super::usage::exports(training_dir)
        .into_iter()
        .find(|p| p.file_name().is_some_and(|n| n == name))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "there is no export {name} in {}; reload the page",
                training_dir.join("exports").display()
            )
        })?;
    let same = |p: &Path| {
        p == dir
            || p.canonicalize()
                .ok()
                .zip(dir.canonicalize().ok())
                .is_some_and(|(a, b)| a == b)
    };
    if let Some(r) = runs
        .iter()
        .find(|r| r.state.is_busy() && r.request.datasets.iter().any(|d| same(d)))
    {
        anyhow::bail!(
            "training run {} ({}) uses the export {name}; wait for it to finish or cancel it, \
             then remove the export",
            r.name,
            r.id
        );
    }
    // Whatever its record says (another process may run it, or a record read before it
    // started): a run whose busy marker is held is training on it now.
    if let Some(r) = runs.iter().find(|r| {
        r.request.datasets.iter().any(|d| same(d)) && matches!(busy::probe(&r.run_dir), State::Live)
    }) {
        anyhow::bail!(
            "a training in another process (run {}, {}) is using the export {name}; wait for it \
             to finish, then remove the export",
            r.name,
            r.id
        );
    }
    if configured.iter().any(|d| same(d)) {
        anyhow::bail!(
            "the export {name} is listed in training.datasets in the config; take it off that list \
             (Train tab or the config file) first, then remove the export"
        );
    }
    let mut out = Vec::new();
    if !remove_counted(
        &dir,
        "review export removed from the Storage card",
        &mut out,
    ) {
        anyhow::bail!(
            "{} could not be removed (a file may be open in another program); see the log",
            dir.display()
        );
    }
    out.pop()
        .ok_or_else(|| anyhow::anyhow!("internal: the removal was not recorded"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
