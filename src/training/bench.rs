//! The benchmark at the end of a run: the trained model on its held-out frames (a `dir:` set)
//! and optional built-in sets, through the regular [`BenchmarkService`] (so the results land in
//! `benchmark.json` and its history like any other run), summarized for the Train tab.
//! It runs on the chosen devices one after the other (`training.benchmark_devices`, the Train
//! form), else on the one device the model would load on, never on every device of the machine
//! (a GTX 1070 Ti + UHD 630 box hard-hung within seconds of that sweep starting, twice).
//! A cancelled run waits for its own benchmark to stop (up to [`STOP_WAIT`]) before it returns,
//! so the queue never starts its next GPU job beside a model compile that cannot be interrupted.
//! Its own benchmark is told apart by the run id the service answers at the start: a benchmark
//! started from the Benchmark page right after it ended is neither waited on, read as its result
//! nor cancelled ([`wait_own`], [`own_status`]).
//!
//! Per-scene AP comes from the benchmark's per-tag breakdowns of the held-out manifest's own tags
//! ([`dataset::heldout_tags`]: `heldout:day|night|ir|all|in-scope`), which are exact AP over
//! those images and never mix in the built-in sets run beside it (their bare `day` / `night` tags
//! would). Held-out sets of older versions only carry the bare scene tags: they are read when the
//! held-out set was the only dataset of the run, and give no `in_scope`. The Review queue's random
//! picks among the held-out frames (`heldout:random`) are read the same way into
//! [`BenchSummary::random`].
//!
//! Recall per class ([`BenchSummary::recall_cells`]) comes from the same tags' per-class recall
//! (`Breakdown::per_class`, every class the held-out set scores, custom animals included): per
//! scene (`heldout:<scene>`, `heldout:all`), per camera (`heldout:cam:<camera>`) and per camera in
//! a scene (`heldout:camscene:<scene>:<camera>`), only when the held-out set's own tags are there
//! ([`cells_of`]). [`measured_recall`] folds the runs' cells into the one table the Review queue
//! steers by ([`Measured`]; its rule is documented there): per scene the newest finished run that
//! trained on the scene, over every scene the newest that trained on all of them.
//!
//! The current default model then runs on the same sets and devices ([`baseline_skip`] says when
//! it cannot), so the Use card compares like with like ([`compare_text`]). Its results stay in
//! the run's folder: a set of a few hundred frames must not replace the default model's saved
//! benchmark, its threshold advice or its `auto` device order. A run of a comparison group whose
//! baseline inputs equal those of a baseline already measured for another run of the group (the
//! same default model file, held-out frames, devices, settings and build: [`baseline_key`]) takes
//! that result over instead of benchmarking again ([`reusable_baseline`]; the run's log says
//! "baseline reused from <run>"), as the seeds of one group do.

use super::dataset;
use super::file_id::FileId;
use super::job::{Baseline, BenchSummary, CameraSceneRecall, RecallCells, SceneAp, SubsetScore};
use crate::backend::DeviceSpec;
use crate::benchmark::report::ModelResult;
use crate::benchmark::service::{
    BenchmarkService, RunContext, RunRequest, RunState, StartError, says_more_than_cancelled,
};
use crate::benchmark::{Breakdown, ClassRecall};
use crate::collect::labels::recall::{self, Measured};
use crate::config::DatasetRef;
use crate::resources::export::Cancelled;
use crate::sync::LockExt;
use anyhow::{Result, anyhow, bail};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Longest wait for another benchmark to finish before this one starts.
pub const BUSY_WAIT: Duration = Duration::from_secs(60 * 60);
/// Longest wait for a cancelled benchmark of this run to stop before the run returns: a model
/// compile in progress cannot be interrupted (minutes for a large model on an OpenVINO GPU), and
/// the queue must not start its next GPU job beside it (one GPU job at a time, audit RA-037).
/// Bounded, so a compile that hangs cannot hold a cancel for good.
pub const STOP_WAIT: Duration = Duration::from_secs(10 * 60);
/// How often that wait says it is still waiting.
const STOP_LOG_EVERY: Duration = Duration::from_secs(30);

/// The waits of [`run_with`] (tests shorten them).
#[derive(Debug, Clone, Copy)]
struct Waits {
    /// Longest wait for another benchmark ([`BUSY_WAIT`]).
    busy: Duration,
    /// How often a busy service is asked again.
    retry: Duration,
    /// Longest wait for our cancelled benchmark to stop ([`STOP_WAIT`]).
    stop: Duration,
    /// How often our benchmark is checked while it runs.
    poll: Duration,
    /// How often the wait for a cancelled benchmark says it is still waiting.
    log_every: Duration,
}

/// The waits of a run.
const WAITS: Waits = Waits {
    busy: BUSY_WAIT,
    retry: Duration::from_secs(2),
    stop: STOP_WAIT,
    poll: Duration::from_millis(500),
    log_every: STOP_LOG_EVERY,
};

/// How [`run_with`] starts its benchmark: [`BenchmarkService::start_run`] in a run, a fake job in
/// tests. Answers the service's run id.
type Start<'a> = dyn Fn(RunContext, RunRequest) -> Result<u64, StartError> + 'a;

/// Wait while the benchmark run `ours` (its service run id) runs (checked every `poll`).
/// `cancel` cancels it (only it: [`BenchmarkService::cancel_run`]), then waits for it to stop, up
/// to `stop_wait` (logged every `log_every`), before answering [`Cancelled`]: the queue's next
/// job must not start beside a benchmark that is still compiling. What the benchmark said beyond
/// the cancel (its finished model was not saved) is that error's text.
fn wait_own(
    svc: &BenchmarkService,
    ours: u64,
    cancel: &AtomicBool,
    stop_wait: Duration,
    poll: Duration,
    log_every: Duration,
) -> Result<()> {
    let running = || svc.is_run_running(ours);
    while running() {
        if cancel.load(Ordering::Relaxed) {
            svc.cancel_run(ours);
            let started = Instant::now();
            let mut logged = Instant::now();
            while running() {
                if started.elapsed() >= stop_wait {
                    tracing::warn!(
                        "the cancelled benchmark has not stopped after {} s (a model compile \
                         cannot be interrupted); the run ends anyway",
                        stop_wait.as_secs()
                    );
                    break;
                }
                if logged.elapsed() >= log_every {
                    tracing::info!(
                        "waiting for the cancelled benchmark to stop ({} s; a model compile \
                         cannot be interrupted)",
                        started.elapsed().as_secs()
                    );
                    logged = Instant::now();
                }
                std::thread::sleep(poll);
            }
            let said = svc
                .status_of(ours)
                .filter(|s| s.state == RunState::Cancelled)
                .and_then(|s| s.message)
                .filter(|m| says_more_than_cancelled(m));
            let cancelled = anyhow!(Cancelled);
            return Err(match said {
                Some(m) => cancelled.context(m),
                None => cancelled,
            });
        }
        std::thread::sleep(poll);
    }
    Ok(())
}

/// The status of this run's own benchmark `ours` once it ended; an error when another benchmark
/// started since (the results are then in `benchmark.json` only, and the service holds the other
/// run's): never another run's results read as this model's.
fn own_status(svc: &BenchmarkService, ours: u64) -> Result<crate::benchmark::service::Status> {
    svc.status_of(ours).ok_or_else(|| {
        anyhow!(
            "another benchmark started right after this run's own ended, so its results could \
             not be read here; they are saved: see the Benchmark page"
        )
    })
}

/// The datasets of the run: the held-out set, then `extra` built-in ids.
pub fn datasets(name: &str, heldout: Option<&Path>, extra: &[String]) -> Vec<DatasetRef> {
    let mut v = Vec::new();
    if let Some(h) = heldout {
        v.push(DatasetRef::Dir {
            dir: h.to_path_buf(),
            gt: None,
            name: Some(format!("heldout-{name}")),
        });
    }
    v.extend(extra.iter().map(|e| DatasetRef::Id(e.clone())));
    v
}

/// The devices of the run: `chosen` when given, else the one device the model `name` would load
/// on (its configured device, `auto` resolved to its first pick on this machine).
fn devices_for(c: &mut RunContext, name: &str, chosen: &[String]) -> Result<Vec<String>> {
    if !chosen.is_empty() {
        return Ok(chosen.to_vec());
    }
    let m = crate::benchmark::find_model(&c.config, name)
        .ok_or_else(|| anyhow!("'{name}' is not in the config"))?;
    if let DeviceSpec::Device(d) = c.config.device_spec_for(m)? {
        return Ok(vec![d.to_string()]);
    }
    let path = c.config.data_path(&m.path);
    // The service reuses these runtimes (the CLI has none until now).
    let rt = crate::benchmark::service::run_runtimes(c)?;
    c.runtimes = Some(rt.clone());
    let pick = rt
        .lock_recover()
        .selection(Some(&path))
        .auto_pick()
        .map(|o| o.spec.to_string());
    pick.map(|d| vec![d])
        .ok_or_else(|| anyhow!("no device can run {name} on this machine"))
}

/// Benchmark `name` on `sets` on `devices` one after the other (see the module docs). `ctx`
/// builds the run context when the service is free (the config must already list the model).
/// Waits for a running benchmark up to [`BUSY_WAIT`]; `cancel` stops the wait and the run.
pub fn run(
    svc: &Arc<BenchmarkService>,
    ctx: &dyn Fn() -> RunContext,
    name: &str,
    sets: Vec<DatasetRef>,
    devices: &[String],
    cancel: &AtomicBool,
) -> Result<Option<BenchSummary>> {
    let start = |c: RunContext, req: RunRequest| svc.start_run(c, req);
    run_with(svc, &start, ctx, name, sets, devices, cancel, WAITS)
}

/// [`run`] with its start and its waits as parameters (the tests' seam).
#[allow(
    clippy::too_many_arguments,
    reason = "run's parameters plus the two seams"
)]
fn run_with(
    svc: &BenchmarkService,
    start: &Start<'_>,
    ctx: &dyn Fn() -> RunContext,
    name: &str,
    sets: Vec<DatasetRef>,
    devices: &[String],
    cancel: &AtomicBool,
    waits: Waits,
) -> Result<Option<BenchSummary>> {
    if sets.is_empty() {
        return Ok(None);
    }
    let mut c = ctx();
    let devices = devices_for(&mut c, name, devices)?;
    let mut req = RunRequest::defaults(&c.config.benchmark);
    req.models = vec![name.to_string()];
    let fingerprint = sets.iter().find_map(|s| match s {
        DatasetRef::Dir { dir, .. } => dataset::read_heldout_fingerprint(dir),
        _ => None,
    });
    let heldout = sets.iter().find_map(|s| match s {
        DatasetRef::Dir { name, .. } => name.clone(),
        _ => None,
    });
    req.datasets = sets;
    req.devices = devices;
    req.reference_model = None;
    // The held-out scores of a trained model, not its latency under load: no burst test (the
    // Benchmark page runs one when asked).
    req.burst.enabled = false;
    req.validate()?;
    let started = Instant::now();
    let mut pending = Some(c);
    // This run's benchmark, told from any later one by its id.
    let ours = loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!(Cancelled));
        }
        let c = match pending.take() {
            Some(c) => c,
            None => ctx(),
        };
        match start(c, req.clone()) {
            Ok(id) => break id,
            // Only a busy service is worth waiting for; a thread that could not start fails
            // now (QA-047).
            Err(e @ StartError::Spawn(_)) => return Err(anyhow!(e)),
            Err(StartError::Busy) if started.elapsed() < waits.busy => {
                std::thread::sleep(waits.retry);
            }
            Err(StartError::Busy) => bail!(
                "another benchmark kept running for {} min; benchmark the model from the \
                 Benchmark page",
                waits.busy.as_secs() / 60
            ),
        }
    };
    wait_own(svc, ours, cancel, waits.stop, waits.poll, waits.log_every)?;
    let st = own_status(svc, ours)?;
    if st.state == RunState::Failed {
        bail!(
            "the benchmark failed: {}",
            st.error.unwrap_or_else(|| "unknown error".into())
        );
    }
    let m = st
        .models
        .iter()
        .rfind(|m| m.model == name)
        .ok_or_else(|| anyhow!("the benchmark finished without a result for {name}"))?;
    if let Some(e) = &m.error {
        bail!("benchmarking {name} failed: {e}");
    }
    Ok(Some(BenchSummary {
        heldout_fingerprint: fingerprint,
        heldout_labels: heldout.and_then(|id| m.label_prints.get(&id).cloned()),
        ..summarize(m)
    }))
}

/// Why the current default cannot be compared on a run's frames; None = it can. `default` is the
/// current default's name, `loaded` whether it is loaded, `default_classes` the classes it
/// reports (None = could not be read: the run itself will tell).
pub fn baseline_skip(
    default: Option<&str>,
    new: &str,
    new_classes: &[String],
    default_classes: Option<&[String]>,
    loaded: bool,
) -> Option<String> {
    use super::autolabel::catalog::same_class;
    let Some(default) = default else {
        return Some("no model is enabled as the default".to_string());
    };
    if crate::model::name::same_model_name(default, new) {
        return Some(format!(
            "{new} is the default model itself, so there is nothing to compare it with"
        ));
    }
    if !loaded {
        return Some(format!(
            "{default} is not loaded, so it could not run; once it is, benchmark it on the \
             Benchmark page"
        ));
    }
    if let Some(classes) = default_classes.filter(|c| !c.is_empty())
        && !new_classes.is_empty()
        && !classes
            .iter()
            .any(|c| new_classes.iter().any(|n| same_class(c, n)))
    {
        return Some(format!(
            "{default} reports none of the classes of {new} ({}), so the same frames say nothing \
             about it",
            new_classes.join(", ")
        ));
    }
    None
}

/// Format of [`baseline_key`]: a change of what it covers bumps it, so older keys never match.
pub const BASELINE_KEY_FORMAT: u32 = 1;

/// One dataset of a baseline as [`baseline_key`] sees it: what its result depends on, never its
/// display name (`heldout-<new model>` differs from run to run).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SetIdentity {
    /// A built-in set: pinned with its hashes in this build's catalog.
    Builtin(String),
    /// A folder (the held-out frames): SHA-256 of its manifest and class file, its held-out
    /// fingerprint, the size of every image and the identity of a ground-truth file.
    Dir {
        manifest_sha256: Option<String>,
        classes_sha256: Option<String>,
        heldout_fingerprint: Option<String>,
        images: Vec<(String, u64)>,
        gt: Option<FileId>,
    },
}

/// Everything a baseline measurement depends on: equal inputs measure the same thing, so a result
/// of equal inputs is reused instead of benchmarking again ([`reusable_baseline`]).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct BaselineInputs {
    /// The default model's name (normalized) and its config entry as configured.
    pub model: String,
    pub entry: serde_json::Value,
    /// The model file and its class file, with their identity.
    pub files: Vec<(PathBuf, FileId)>,
    /// The config without its model list (registering a trained model only adds to that list;
    /// any other change, a threshold or a benchmark setting, makes another key).
    pub config: serde_json::Value,
    pub sets: Vec<SetIdentity>,
    /// The devices it runs on, resolved ([`resolve_devices`]).
    pub devices: Vec<String>,
    /// This build ([`crate::long_version`]): another build may score differently.
    pub build: String,
}

/// Hex SHA-256 of `inputs` (with [`BASELINE_KEY_FORMAT`]). Pure.
pub fn baseline_key(inputs: &BaselineInputs) -> String {
    let bytes = serde_json::to_vec(&(BASELINE_KEY_FORMAT, inputs)).unwrap_or_default();
    crate::resources::manager::sha256_hex(&bytes)
}

/// The identity of the dataset `set` (see [`SetIdentity`]); None when a folder's files cannot be
/// read (then nothing is reused).
pub fn set_identity(set: &DatasetRef) -> Option<SetIdentity> {
    let sha = |p: &Path| {
        std::fs::read(p)
            .ok()
            .map(|b| crate::resources::manager::sha256_hex(&b))
    };
    match set {
        DatasetRef::Id(id) => Some(SetIdentity::Builtin(id.clone())),
        DatasetRef::Dir { dir, gt, .. } => {
            let mut images = Vec::new();
            for e in std::fs::read_dir(dir.join("images")).ok()? {
                let p = e.ok()?.path();
                // Through the file, never the directory entry (stale for a hard link on NTFS).
                let len = std::fs::metadata(&p).ok()?.len();
                images.push((p.file_name()?.to_string_lossy().into_owned(), len));
            }
            images.sort();
            let gt = match gt {
                Some(g) => Some(FileId::of(g)?),
                None => None,
            };
            Some(SetIdentity::Dir {
                manifest_sha256: sha(&dir.join("manifest.json")),
                classes_sha256: sha(&dir.join("classes.txt")),
                heldout_fingerprint: dataset::read_heldout_fingerprint(dir),
                images,
                gt,
            })
        }
    }
}

/// The inputs of a baseline of the default model `default` on `sets` and the resolved `devices`
/// under `config`; None when anything cannot be read (the model is not configured, its file has
/// no identity, a set's files do not read): then it is measured as before.
pub fn baseline_inputs(
    config: &crate::config::Config,
    default: &str,
    sets: &[DatasetRef],
    devices: Vec<String>,
) -> Option<BaselineInputs> {
    let m = crate::benchmark::find_model(config, default)?;
    let mut files = vec![{
        let p = config.data_path(&m.path);
        let id = FileId::of(&p)?;
        (p, id)
    }];
    if let Some(c) = &m.classes {
        let p = config.data_path(c);
        let id = FileId::of(&p)?;
        files.push((p, id));
    }
    let mut cfg = serde_json::to_value(config).ok()?;
    cfg.as_object_mut()?.remove("models");
    Some(BaselineInputs {
        model: crate::registry::normalize_name(default),
        entry: serde_json::to_value(m).ok()?,
        files,
        config: cfg,
        sets: sets.iter().map(set_identity).collect::<Option<_>>()?,
        devices,
        build: crate::long_version(),
    })
}

/// The devices a benchmark of `name` runs on: `chosen`, else the one device it would load on (as
/// [`run`] resolves them).
pub fn resolve_devices(c: &mut RunContext, name: &str, chosen: &[String]) -> Result<Vec<String>> {
    devices_for(c, name, chosen)
}

/// A baseline measured for another run of the comparison group of the run in `run_dir`, with the
/// same `key` and a result (never a note, a failure or a result without a device), marked
/// [`Baseline::reused_from`] that run (or the run it was reused from in turn). The first such run
/// in queue order. None: measure it. Pure over `records`.
pub fn reusable_baseline(
    records: &[super::service::RunRecord],
    run_dir: &Path,
    key: &str,
) -> Option<Baseline> {
    let me = records.iter().find(|r| r.run_dir == run_dir)?;
    let group = me.request.compare_group.as_deref()?;
    records
        .iter()
        .filter(|r| r.id != me.id && r.request.compare_group.as_deref() == Some(group))
        .find_map(|r| {
            let b = r.baseline.as_ref()?;
            let usable = b.key.as_deref() == Some(key)
                && b.note.is_none()
                && b.summary.as_ref().is_some_and(|s| s.device.is_some());
            usable.then(|| Baseline {
                reused_from: Some(b.reused_from.clone().unwrap_or_else(|| r.id.clone())),
                ..b.clone()
            })
        })
}

/// The chip of a benchmark that includes the model's own training frames; None without any.
pub fn trained_chip(share: f64) -> Option<String> {
    (share.is_finite() && share > 0.0).then(|| {
        let p = (share * 100.0).round().max(1.0);
        format!("{p:.0}% of these frames are its own training frames")
    })
}

/// `finds 91% of people, 84% of vehicles, false alerts 3 on 120 empty frames, person alerts 2 on
/// 210 frames without a person (threshold 0.50)`.
fn finds_text(b: &BenchSummary) -> String {
    let pct = |v: Option<f64>| {
        v.filter(|v| v.is_finite())
            .map(|v| format!("{:.0}%", v * 100.0))
    };
    let mut finds = Vec::new();
    if let Some(p) = pct(b.person_recall) {
        finds.push(format!("{p} of people"));
    }
    if let Some(p) = pct(b.vehicle_recall) {
        finds.push(format!("{p} of vehicles"));
    }
    let mut s = if finds.is_empty() {
        "finds n/a".to_string()
    } else {
        format!("finds {}", finds.join(", "))
    };
    match (b.empty_frame_alerts, b.empty_frames.filter(|e| *e > 0)) {
        (Some(a), Some(e)) => s.push_str(&format!(", false alerts {a} on {e} empty frames")),
        _ => s.push_str(", false alerts n/a (no empty frames)"),
    }
    // Frames with a parked car are not empty: false person alerts show here.
    if let (Some(a), Some(f)) = (
        b.person_false_alerts,
        b.person_free_frames.filter(|f| *f > 0),
    ) {
        s.push_str(&format!(
            ", person alerts {a} on {f} frames without a person"
        ));
    }
    if let Some(t) = b.threshold {
        s.push_str(&format!(" (threshold {t:.2})"));
    }
    s
}

/// The line of the Models tab's Details: the new model and the default it had when it trained
/// (the baseline benchmarked then, which may no longer be the default) on the same frames, or why
/// they were not compared. Empty when no comparison was tried.
pub fn compare_text(new: Option<&BenchSummary>, baseline: Option<&Baseline>) -> String {
    let (Some(new), Some(b)) = (new, baseline) else {
        return String::new();
    };
    let Some(cur) = &b.summary else {
        let why = b.note.as_deref().unwrap_or("no result");
        return format!("Not compared with the default model it had when it trained: {why}.");
    };
    let frames = if new.datasets.len() > 1 {
        format!("{} frames ({})", new.images, new.datasets.join(" + "))
    } else {
        format!("{} held-out frames", new.images)
    };
    let mut s = format!(
        "On {frames}: new {}; the default when it trained ({}) {}.",
        finds_text(new),
        b.model,
        finds_text(cur)
    );
    if let Some(c) = cur.trained_on_share.and_then(trained_chip) {
        s.push_str(&format!(" For {}, {c}, so it has an unfair lead.", b.model));
    }
    s
}

/// The Train tab's view of a benchmark result: the recommended device (else the first that
/// ran), its p50 time and AP50 (over every class of the model when the set annotates others),
/// and the alerting figures of its overall score (person / vehicle recall, false alerts on empty
/// frames, false person alerts on frames without a person) at the benchmark's configured
/// threshold. Like the overall AP, those cover every dataset of the run (the held-out set and any
/// built-in set run beside it). Each AP carries the classes it averages (`ap_basis`).
pub fn summarize(m: &ModelResult) -> BenchSummary {
    let dev = m
        .devices
        .iter()
        .find(|d| d.ok() && m.recommended.as_deref() == Some(d.device.as_str()))
        .or_else(|| m.devices.iter().find(|d| d.ok()));
    let acc = dev
        .and_then(|d| d.run.as_ref())
        .and_then(|r| r.accuracy.as_ref());
    let (ap50, ap50_95, ap_basis) = match acc {
        Some(a) => match &a.all_classes {
            Some(all) if all.ap50.is_some() => (all.ap50, all.ap50_95, all.ap_basis.clone()),
            _ => (
                a.overall.ap50,
                a.overall.ap50_95,
                a.overall.ap_basis.clone(),
            ),
        },
        None => (None, None, None),
    };
    let tags: &[Breakdown] = acc.map(|a| a.by_tag.as_slice()).unwrap_or_default();
    let ap = |b: &Breakdown| SceneAp {
        ap50: b.ap50,
        ap50_95: b.ap50_95,
        images: b.images,
        ap_basis: b.ap_basis.clone(),
    };
    let tagged = |key: &str| tags.iter().find(|b| b.key == key).map(ap);
    let mut by_scene = std::collections::BTreeMap::new();
    let mut in_scope = None;
    let mut recall_cells = RecallCells::default();
    if tagged(dataset::HELDOUT_ALL).is_some() {
        for s in ["day", "night", "ir", "all"] {
            if let Some(a) = tagged(&format!("{}{s}", dataset::HELDOUT_TAG)) {
                by_scene.insert(s.to_string(), a);
            }
        }
        in_scope = tagged(dataset::HELDOUT_IN_SCOPE);
        recall_cells = cells_of(
            tags.iter()
                .filter(|b| !b.relative)
                .map(|b| (b.key.as_str(), b.per_class.as_slice())),
        );
    } else if acc.is_none()
        && let Some(r) = dev.and_then(|d| d.run.as_ref())
        && r.tag_recall.iter().any(|t| t.key == dataset::HELDOUT_ALL)
    {
        // No accuracy (a model without any CCTV class): its held-out tags' recall only.
        recall_cells = cells_of(
            r.tag_recall
                .iter()
                .map(|t| (t.key.as_str(), t.per_class.as_slice())),
        );
    } else if m.datasets.len() == 1
        && let Some(a) = acc
    {
        // An older held-out set alone: its bare scene tags are its own.
        for s in ["day", "night", "ir"] {
            if let Some(b) = tagged(s) {
                by_scene.insert(s.to_string(), b);
            }
        }
        by_scene.insert(
            "all".into(),
            SceneAp {
                ap50: a.overall.ap50,
                ap50_95: a.overall.ap50_95,
                images: a.overall.images,
                ap_basis: a.overall.ap_basis.clone(),
            },
        );
    }
    // The Review queue's random picks among the held-out frames: their own breakdown, so the
    // same AP as the scene columns, and the recall over every scored class at the threshold.
    let random = tags
        .iter()
        .find(|b| b.key == dataset::HELDOUT_RANDOM)
        .filter(|b| b.images > 0)
        .map(|b| SubsetScore {
            images: b.images,
            gt: b.gt,
            ap50: b.ap50,
            ap50_95: b.ap50_95,
            recall: b.recall,
            ap_basis: b.ap_basis.clone(),
        });
    // Alerting at the configured threshold, from the overall score (scored CCTV classes).
    let o = acc.map(|a| &a.overall);
    let person = o.and_then(|o| o.class_alert("person"));
    BenchSummary {
        datasets: m.datasets.clone(),
        device: dev.map(|d| d.device.clone()),
        ms_p50: dev.and_then(|d| d.total_p50()),
        ap50,
        ap50_95,
        images: m.images,
        threshold: acc.map(|a| a.threshold),
        person_recall: o.and_then(|o| o.person_recall),
        vehicle_recall: o.and_then(|o| o.vehicle_recall),
        empty_frames: o.and_then(|o| o.empty_frames),
        empty_frame_alerts: o.and_then(|o| o.empty_frame_alerts),
        by_scene,
        in_scope,
        heldout_fingerprint: None,
        heldout_labels: None,
        trained_on_share: m.trained_on_share,
        random,
        ap_basis,
        person_free_frames: person.map(|p| p.frames_without),
        person_false_alerts: person.map(|p| p.alerts),
        recall_cells,
    }
}

/// The recall cells of a run ([`RecallCells`]) from the per-class recall of the held-out
/// manifest's own tags, `(tag, cells)`: `heldout:<scene>` (and `heldout:all`),
/// `heldout:cam:<camera>`, `heldout:camscene:<scene>:<camera>` ([`dataset::cell_tag`]). Never
/// from bare tags: a built-in set run beside the held-out frames has its own `night` or `camera:`
/// images. The caller leaves out breakdowns against pseudo ground truth.
fn cells_of<'a>(tags: impl IntoIterator<Item = (&'a str, &'a [ClassRecall])>) -> RecallCells {
    let mut c = RecallCells::default();
    for (key, cells) in tags.into_iter().filter(|(_, c)| !c.is_empty()) {
        let classes = cells.to_vec();
        if let Some(cell) = dataset::cell_tag(key) {
            match cell {
                dataset::CellTag::Camera(camera) => {
                    c.by_camera.insert(camera.to_string(), classes);
                }
                dataset::CellTag::CameraScene { scene, camera } => {
                    c.by_camera_scene.push(CameraSceneRecall {
                        camera: camera.to_string(),
                        scene: scene.to_string(),
                        classes,
                    });
                }
            }
        } else if let Some(scene) = key.strip_prefix(dataset::HELDOUT_TAG)
            && matches!(scene, "day" | "night" | "ir" | "all")
        {
            c.by_scene.insert(scene.to_string(), classes);
        }
    }
    c
}

/// The measured recall the Review queue steers by, from the training runs `records` (pure; the
/// rule of [`Measured`]):
///
/// - Only finished runs (`done`) with their model's output (its classes) whose benchmark has a
///   held-out fingerprint (the held-out frames were chosen from the review folder, before the
///   scene filter) and recall cells count, newest first (by `finished`, else `created`; equal
///   stamps: the later record).
/// - Per scene (`day` / `night` / `ir`): the newest such run whose scene filter keeps the scene
///   and that has cells for it, with its camera-in-scene cells. A night model also has day
///   frames among its held-out frames, but it never trained on them: its day recall says
///   nothing about what the day model misses.
/// - Over every scene (per class and per camera): the newest run whose filter keeps every scene;
///   none without one (a scene-filtered model never trained on some of those frames).
/// - Each slice carries its run's model classes and renames ([`recall::Run`]).
///
/// None when no run measured anything.
pub fn measured_recall(records: &[super::service::RunRecord]) -> Option<Measured> {
    use super::service::RunState;
    let mut runs: Vec<(usize, &super::service::RunRecord, &RecallCells)> = records
        .iter()
        .enumerate()
        .filter(|(_, r)| r.state == RunState::Done)
        .filter_map(|(i, r)| {
            let b = r.benchmark.as_ref()?;
            b.heldout_fingerprint.as_ref()?;
            r.output.as_ref()?;
            (!b.recall_cells.is_empty()).then_some((i, r, &b.recall_cells))
        })
        .collect();
    // What the run's model can detect: its classes (after the renames) and the renames.
    let run_of = |r: &super::service::RunRecord| recall::Run {
        id: r.id.clone(),
        classes: r
            .output
            .as_ref()
            .map(|o| o.classes.clone())
            .unwrap_or_default(),
        rename: r.request.rename.clone(),
    };
    // RFC 3339 UTC stamps (`service::now`): their text order is their time order.
    fn stamp(r: &super::service::RunRecord) -> &str {
        r.finished.as_deref().unwrap_or(&r.created)
    }
    runs.sort_by(|a, b| stamp(b.1).cmp(stamp(a.1)).then(b.0.cmp(&a.0)));
    let has = |c: &RecallCells, s: &str| c.by_scene.get(s).is_some_and(|v| !v.is_empty());
    let mut m = Measured::default();
    for s in recall::SCENES {
        let Some((_, r, c)) = runs
            .iter()
            .find(|(_, r, c)| r.request.scene.keeps(Some(s)) && has(c, s))
        else {
            continue;
        };
        let cams = c
            .by_camera_scene
            .iter()
            .filter(|x| x.scene == s)
            .map(|x| (x.camera.as_str(), x.classes.as_slice()));
        let classes = c.by_scene.get(s).map(Vec::as_slice).unwrap_or_default();
        m.scenes
            .insert(s.to_string(), recall::Slice::new(run_of(r), classes, cams));
    }
    let overall = runs
        .iter()
        .find(|(_, r, c)| r.request.scene.is_all() && has(c, "all"));
    if let Some((_, r, c)) = overall {
        let classes = c.by_scene.get("all").map(Vec::as_slice).unwrap_or_default();
        let cams = c.by_camera.iter().map(|(k, v)| (k.as_str(), v.as_slice()));
        m.overall = Some(recall::Slice::new(run_of(r), classes, cams));
    }
    (!m.is_empty()).then_some(m)
}

#[cfg(test)]
mod tests;
