//! Benchmark run endpoints: start (`POST /v1/benchmark`, refused while a job of the training
//! queue runs, and for several GPUs until confirmed), cancel, save the form as the
//! `benchmark` config defaults, drop a saved folder dataset (`POST /v1/benchmark/datasets/remove`),
//! and the per-image drill-down (`/v1/benchmark/images`) with the image file itself
//! (`/v1/benchmark/image`, only files listed in the saved results, through a cached index keyed
//! by the results file stamp). File I/O runs in `server::blocking`.

use super::{is_unreadable, json_fail, run_context};
use crate::benchmark::images;
use crate::benchmark::search::file_stamp;
use crate::benchmark::service::{RunRequest, SEVERAL_GPUS_WARNING, parse_devices};
use crate::benchmark::{BenchmarkResults, results_path};
use crate::config::DatasetRef;
use crate::server::{AppState, form, save_config};
use crate::training::service::RunRecord;
use crate::training::task::TaskRecord;
use axum::Json;
use axum::extract::rejection::{FormRejection, QueryRejection};
use axum::extract::{Form, Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use std::collections::HashMap;
use std::sync::Arc;
use tracing::info;

/// The folder set `id` names in `results`: a folder dataset with a name instead of a `dir:` id.
/// The results record the images folder; `load_dir` wants the folder holding it.
fn named_folder(results: &BenchmarkResults, id: &str) -> Option<DatasetRef> {
    // Your cameras is an id of its own: the review folder is no flat folder of images.
    if id.starts_with(images::DIR_PREFIX) || id == crate::benchmark::cameras::ID {
        return None;
    }
    let set = results
        .image_sets
        .iter()
        .find(|s| s.id == id && s.kind == images::SetKind::Dir)?;
    let dir = set.dir.as_ref()?;
    let root = match (dir.file_name(), dir.parent()) {
        (Some(n), Some(p)) if n == "images" => p.to_path_buf(),
        _ => dir.clone(),
    };
    Some(DatasetRef::Dir {
        dir: root,
        gt: None,
        name: Some(id.to_string()),
    })
}

/// Parse a start/settings form over the configured defaults and check the datasets: a folder
/// set (`dir:<path>`) the config does not already list must be a browsable folder or one
/// picked with Browse... ([`crate::server::browse::allowed_path`]), like `add_folder`.
fn parse_request(state: &AppState, form: &[(String, String)]) -> anyhow::Result<RunRequest> {
    let cfg = state.config_read().clone();
    let mut req = RunRequest::from_form(form, &cfg.benchmark)?;
    let mut configured: Vec<std::path::PathBuf> = cfg
        .benchmark
        .datasets
        .iter()
        .filter_map(|d| d.dir().map(|(dir, _, _)| cfg.data_path(&dir)))
        .collect();
    // A named folder set of the saved results (a training run's held-out frames, offered by
    // Compare's "Run on these images"): the form can only name it, the results know where it is.
    let saved = BenchmarkResults::load_or_warn(&results_path(&state.config_path));
    for d in &mut req.datasets {
        if let Some(named) = saved.as_ref().and_then(|r| named_folder(r, &d.label())) {
            if let Some((dir, _, _)) = named.dir() {
                configured.push(cfg.data_path(&dir));
            }
            *d = named;
        }
    }
    for d in &req.datasets {
        let Some((dir, _, _)) = d.dir() else {
            continue;
        };
        if configured.contains(&cfg.data_path(&dir)) {
            continue;
        }
        crate::server::browse::allowed_path(&cfg, &dir.to_string_lossy()).map_err(|e| {
            anyhow::anyhow!(
                "dataset {}: {}; choose the folder with Browse... (or one inside the browsable \
                 folders)",
                d.label(),
                e.into_parts().1
            )
        })?;
    }
    images::validate(&req.datasets, &cfg.data_root())?;
    Ok(req)
}

/// Form field that accepts a run of several GPUs ([`gpu_devices`]).
pub(super) const CONFIRM_GPUS: &str = "confirm_gpus";

/// The GPUs among `devices`: more than one needs [`CONFIRM_GPUS`]. A device of each runtime counts
/// on its own: the spec does not tell which of them share a card.
pub(super) fn gpu_devices(devices: &[String]) -> Vec<String> {
    parse_devices(devices)
        .ok()
        .flatten()
        .unwrap_or_default()
        .iter()
        .filter(|d| d.is_gpu_like())
        .map(ToString::to_string)
        .collect()
}

/// The job of the training queue that holds the queue's thread now, in words: a GPU and the
/// machine's memory are its own while it runs. Only this process's queue: a `train` command in
/// another process is not seen here.
fn running_job(runs: &[RunRecord], tasks: &[TaskRecord]) -> Option<String> {
    let run = runs
        .iter()
        .find(|r| r.state.is_active())
        .map(|r| format!("Training run '{}'", r.name));
    run.or_else(|| {
        tasks
            .iter()
            .find(|t| t.state.is_active())
            .map(|t| format!("{} '{}'", crate::text::capitalized(t.kind.noun()), t.title))
    })
}

/// `POST /v1/benchmark` (urlencoded; every field optional, defaults from the `benchmark`
/// config): `model`, `device`, `dataset` (repeated), `max_images`, `repeat`, `warmup`,
/// `reference_model`, `accuracy_weight`, and [`CONFIRM_GPUS`] for more than one GPU. No devices
/// anywhere = each model on the device it runs on. Starts a run in the background: 202, 400 (bad
/// input) or 409 (a run or a job of the training queue is in progress, or several GPUs without
/// the confirmation).
pub(in crate::server) async fn start(
    State(state): State<Arc<AppState>>,
    form: Result<Form<Vec<(String, String)>>, FormRejection>,
) -> Response {
    let form = match form {
        Ok(Form(f)) => f,
        Err(e) => return form::rejected(e).into_response(),
    };
    crate::server::blocking(move || start_blocking(&state, &form)).await
}

/// [`start`] off the runtime threads: checking the datasets stats directories and building the
/// run context clones the config (SV-06).
fn start_blocking(state: &AppState, form: &[(String, String)]) -> Response {
    let req = match parse_request(state, form) {
        Ok(r) => r,
        Err(e) => return json_fail(StatusCode::BAD_REQUEST, format!("{e:#}")),
    };
    if state.benchmark.is_running() {
        return json_fail(
            StatusCode::CONFLICT,
            "a benchmark is already running; cancel it or wait for it to finish",
        );
    }
    let job = running_job(
        // Run states only: no epoch history read or copied.
        &crate::server::train::runs::records(state),
        &crate::server::train::runs::tasks(state),
    );
    if let Some(job) = job {
        return json_fail(
            StatusCode::CONFLICT,
            format!(
                "{job} is running, and a benchmark would compete with it for the same CPU and \
                 GPU. Wait for it to finish or cancel it on the Jobs tab of Train, then start \
                 the benchmark."
            ),
        );
    }
    let gpus = gpu_devices(&req.devices);
    if gpus.len() > 1 && !form::checked(form, CONFIRM_GPUS) {
        return (
            StatusCode::CONFLICT,
            Json(serde_json::json!({
                "success": false,
                "message": format!(
                    "{} GPU devices were chosen ({}). {SEVERAL_GPUS_WARNING} To run them anyway, \
                     send {CONFIRM_GPUS}=1.",
                    gpus.len(),
                    gpus.join(", ")
                ),
                "confirm": CONFIRM_GPUS,
            })),
        )
            .into_response();
    }
    let ctx = run_context(state, results_path(&state.config_path));
    info!(
        models = ?req.models,
        devices = ?req.devices,
        datasets = ?req.datasets.iter().map(DatasetRef::label).collect::<Vec<_>>(),
        repeat = req.repeat,
        warmup = req.warmup,
        low_priority = req.low_priority,
        "benchmark started from the web UI"
    );
    // Not while a Re-score holds the saved results (it checks for a run under the same lock).
    let _starting = match crate::benchmark::results_io::hold_for_start(&ctx.results_path) {
        Ok(h) => h,
        Err(e) => return json_fail(StatusCode::CONFLICT, e.to_string()),
    };
    match state.benchmark.start(ctx, req) {
        Ok(()) => (
            StatusCode::ACCEPTED,
            Json(serde_json::json!({
                "success": true,
                "message": "benchmark started; poll GET /v1/benchmark?only=run for progress",
            })),
        )
            .into_response(),
        // A run in progress is a conflict; a thread that could not start is the server's fault
        // (QA-047).
        Err(e @ crate::benchmark::service::StartError::Busy) => {
            json_fail(StatusCode::CONFLICT, e.to_string())
        }
        Err(e @ crate::benchmark::service::StartError::Spawn(_)) => {
            json_fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
        }
    }
}

/// `POST /v1/benchmark/settings`: the same fields as a start, saved as the `benchmark` config
/// defaults (plus `add_folder` = a directory to add as `dir:<path>`). The saved results are
/// then re-graded for the accuracy metric and weight and their threshold advice recomputed for
/// the objective ([`crate::benchmark::rescore`], no inference); `regraded` says whether they
/// changed.
pub(in crate::server) async fn settings(
    State(state): State<Arc<AppState>>,
    form: Result<Form<Vec<(String, String)>>, FormRejection>,
) -> Response {
    let mut form = match form {
        Ok(Form(f)) => f,
        Err(e) => return form::rejected(e).into_response(),
    };
    crate::server::blocking(move || {
        if let Err(r) = add_folder(&state, &mut form) {
            return *r;
        }
        settings_blocking(&state, &form)
    })
    .await
}

/// The form's `add_folder` (a typed or picked folder, with or without `dir:`) as a `dataset`
/// field of its canonical path: only a directory inside the browsable folders or picked with
/// Browse... in the last hour ([`crate::server::browse::allowed_path`]); otherwise the error
/// answer.
fn add_folder(state: &AppState, form: &mut Vec<(String, String)>) -> Result<(), Box<Response>> {
    let Some(raw) = form::field(form, "add_folder").map(str::to_string) else {
        return Ok(());
    };
    let shown = raw.strip_prefix(images::DIR_PREFIX).unwrap_or(&raw).trim();
    let cfg = state.config_read().clone();
    let path = crate::server::browse::allowed_path(&cfg, shown).map_err(|e| {
        let (status, message) = e.into_parts();
        Box::new(json_fail(
            status,
            format!(
                "The folder was not added: {message}. Choose it with Browse... (or type a folder \
                 inside the browsable folders)."
            ),
        ))
    })?;
    if !path.is_dir() {
        return Err(Box::new(json_fail(
            StatusCode::BAD_REQUEST,
            format!(
                "The folder was not added: {shown} is a file, not a folder. Use Browse... to \
                 choose the folder that holds the images."
            ),
        )));
    }
    let v = format!("{}{}", images::DIR_PREFIX, path.display());
    form.retain(|(k, _)| k != "add_folder");
    if !form.iter().any(|(k, x)| k == "dataset" && *x == v) {
        form.push(("dataset".into(), v));
    }
    Ok(())
}

/// [`settings`] off the runtime threads: dataset checks and the config write (SV-06).
fn settings_blocking(state: &Arc<AppState>, form: &[(String, String)]) -> Response {
    let req = match parse_request(state, form) {
        Ok(r) => r,
        Err(e) => return json_fail(StatusCode::BAD_REQUEST, format!("{e:#}")),
    };
    match save_config(state, "benchmark settings", |c| {
        req.to_config(&mut c.benchmark);
        Ok(())
    }) {
        Ok(_) => {
            let (regraded, note) = rescore_saved(state, &req);
            let message = format!(
                "Benchmark defaults saved to {} (datasets: {}).{note}",
                state.config_path.display(),
                req.datasets
                    .iter()
                    .map(DatasetRef::label)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            Json(serde_json::json!({
                "success": true,
                "message": message,
                "regraded": regraded,
            }))
            .into_response()
        }
        Err(e) => json_fail(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

/// `POST /v1/benchmark/datasets/remove` (form field `dataset` = the row's value, a saved
/// folder dataset's label such as `dir:/srv/alerts`): drop that folder from the saved
/// `benchmark.datasets` and nothing else. It does not go through [`settings`]: that handler
/// keeps the saved list when the form has no `dataset` field (so removing the last one was a
/// no-op) and checks every remaining dataset, so a folder that is gone from the disk could never
/// be removed. The list may end up empty; a run then asks for a dataset. Built-in set ids are
/// not removed here (untick them); a value that is not a saved folder answers 404 and writes
/// nothing.
pub(in crate::server) async fn remove_dataset(
    State(state): State<Arc<AppState>>,
    form: Result<Form<Vec<(String, String)>>, FormRejection>,
) -> Response {
    let form = match form {
        Ok(Form(f)) => f,
        Err(e) => return form::rejected(e).into_response(),
    };
    crate::server::blocking(move || remove_dataset_blocking(&state, &form)).await
}

/// [`remove_dataset`] off the runtime threads: the config write (SV-06).
fn remove_dataset_blocking(state: &AppState, form: &[(String, String)]) -> Response {
    let Some(value) = form::field(form, "dataset").map(str::to_string) else {
        return json_fail(
            StatusCode::BAD_REQUEST,
            "give `dataset`, the folder dataset to remove",
        );
    };
    let is_it = |d: &DatasetRef| d.dir().is_some() && d.label() == value;
    if !state.config_read().benchmark.datasets.iter().any(is_it) {
        return json_fail(
            StatusCode::NOT_FOUND,
            format!(
                "'{value}' is not a saved folder dataset; it may have been removed already \
                 (reload the page). Built-in datasets are unticked, not removed."
            ),
        );
    }
    let mut left = 0;
    match save_config(state, "benchmark dataset removed", |c| {
        c.benchmark.datasets.retain(|d| !is_it(d));
        left = c.benchmark.datasets.len();
        Ok(())
    }) {
        Ok(_) => {
            info!(dataset = %value, left, "benchmark folder dataset removed from the web UI");
            let mut message = format!("Removed {value} from the benchmark datasets.");
            if left == 0 {
                message.push_str(" No dataset is selected; tick one before starting a run.");
            }
            Json(serde_json::json!({ "success": true, "message": message })).into_response()
        }
        Err(e) => json_fail(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

/// Re-grade the saved results for `req`'s metric, weight and objective and save them when
/// they changed: whether they did, and what the answer adds to its message (" The saved results
/// were ...", or empty).
pub(super) fn rescore_saved(state: &AppState, req: &RunRequest) -> (bool, String) {
    match rescore_files(state, req) {
        (true, _) => (
            true,
            " The saved results were re-ranked for these settings.".into(),
        ),
        (false, note) => (false, note.map_or_else(String::new, |n| format!(" {n}"))),
    }
}

/// [`rescore_saved`]: (changed, a note when it was not done).
fn rescore_files(state: &AppState, req: &RunRequest) -> (bool, Option<String>) {
    use crate::benchmark::search::{StoredPreds, preds_path};
    let path = results_path(&state.config_path);
    // The load-modify-save under the results lock; the run check under it too (a run's saves
    // take the same lock).
    let _held = match crate::benchmark::results_io::lock(
        &path,
        crate::benchmark::results_io::Holder::Writer,
    ) {
        Ok(h) => h,
        Err(e) => {
            return (
                false,
                Some(format!("The saved results were not re-ranked: {e:#}.")),
            );
        }
    };
    if state.benchmark.is_running() {
        return (
            false,
            Some(
                "A benchmark is running; the saved results are re-ranked when it saves them."
                    .into(),
            ),
        );
    }
    let mut results = match BenchmarkResults::load_with_warnings(&path) {
        Ok((Some(r), w)) if w.is_empty() => r,
        Ok((None, _)) => return (false, None),
        Ok((Some(_), w)) => {
            return (
                false,
                Some(format!(
                    "The saved results were not re-ranked: {} (run the benchmark again to \
                     replace the entries that do not load).",
                    w.join("; ")
                )),
            );
        }
        Err(e) => {
            return (
                false,
                Some(format!("The saved results were not re-ranked: {e:#}.")),
            );
        }
    };
    // Without the file (results of older versions) the 0.05 grid; one that is there and does not
    // load is no reason to save coarser advice over the exact one.
    let preds = match StoredPreds::load_cached(&preds_path(&state.config_path)) {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!("{e:#}");
            let why = super::why_not_loaded(super::PREDICTIONS, &e);
            return (
                false,
                Some(format!("The saved results were not re-ranked. {why}")),
            );
        }
    };
    let r = crate::benchmark::rescore::rescore(
        &mut results,
        preds.as_deref(),
        req.accuracy_metric,
        req.weights,
        req.threshold_objective,
    );
    if !r.changed {
        return (false, None);
    }
    if let Err(e) = results.save(&path) {
        tracing::warn!("re-ranking the saved benchmark results: {e:#}");
        return (
            false,
            Some(format!(
                "The saved results were not re-ranked: {e:#}. Check that the folder is writable."
            )),
        );
    }
    info!(
        exact = r.exact,
        grid = r.grid,
        "benchmark results re-ranked for new settings"
    );
    (true, None)
}

/// `POST /v1/benchmark/cancel`: 200 when a run was asked to stop, 409 when none runs.
pub(in crate::server) async fn cancel(State(state): State<Arc<AppState>>) -> Response {
    if state.benchmark.cancel() {
        info!("benchmark cancel requested from the web UI");
        Json(serde_json::json!({ "success": true, "message": "cancelling the benchmark" }))
            .into_response()
    } else {
        json_fail(StatusCode::CONFLICT, "no benchmark is running")
    }
}

/// `GET /v1/benchmark/images?model=&device=`: the images of a model's run on a device with
/// their ground truth and predictions (TP/FP flags, matched/missed objects).
pub(in crate::server) async fn images_detail(
    State(state): State<Arc<AppState>>,
    query: Result<Query<HashMap<String, String>>, QueryRejection>,
) -> Response {
    let q = match query {
        Ok(Query(q)) => q,
        Err(e) => return form::rejected(e).into_response(),
    };
    crate::server::blocking(move || images_detail_blocking(&state, &q)).await
}

/// [`images_detail`] off the runtime threads: it parses `benchmark.json` (SV-06).
fn images_detail_blocking(state: &AppState, q: &HashMap<String, String>) -> Response {
    let (Some(model), Some(device)) = (q.get("model"), q.get("device")) else {
        return json_fail(StatusCode::BAD_REQUEST, "give `model` and `device`");
    };
    let results = match BenchmarkResults::load(&results_path(&state.config_path)) {
        Ok(Some(r)) => r,
        Ok(None) => return json_fail(StatusCode::NOT_FOUND, "no benchmark results yet"),
        Err(e) => return super::not_loaded(super::RESULTS, &e).into_response(),
    };
    let Some(m) = results.find(model) else {
        return json_fail(StatusCode::NOT_FOUND, format!("no results for '{model}'"));
    };
    let Some(run) = m
        .devices
        .iter()
        .find(|d| d.device == *device)
        .and_then(|d| d.run.as_ref())
    else {
        return json_fail(
            StatusCode::NOT_FOUND,
            format!("'{model}' did not run on {device}"),
        );
    };
    let images: Vec<serde_json::Value> = run
        .per_image
        .iter()
        .map(|r| {
            let info = results
                .image_set(&r.set)
                .and_then(|s| s.images.iter().find(|i| i.file == r.file));
            serde_json::json!({
                "set": r.set,
                "file": r.file,
                "width": info.map(|i| i.width),
                "height": info.map(|i| i.height),
                // Without the held-out set's per-camera tags (`camera:` names the camera).
                "tags": info
                    .map(|i| {
                        i.tags
                            .iter()
                            .filter(|t| !crate::training::dataset::is_cell_tag(t))
                            .cloned()
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default(),
                "objects": info.and_then(|i| i.objects.clone()),
                "gtMatched": r.gt_matched,
                "preds": r.preds,
                "counts": r.counts,
                "totalMs": r.total_ms,
                "inferMs": r.infer_ms,
                // The scene the service computes for the frame (None: an older run).
                "scene": r.scene.or(info.and_then(|i| i.scene)),
            })
        })
        .collect();
    Json(serde_json::json!({
        "success": true,
        "model": m.model,
        "device": device,
        "groundTruth": run.accuracy.as_ref().map(|a| a.ground_truth.clone()),
        "images": images,
    }))
    .into_response()
}

/// `GET /v1/benchmark/image?set=&file=`: an image of the saved results (the embedded sample, or
/// a file listed in the results under its dataset's directory; nothing else is served).
pub(in crate::server) async fn image_file(
    State(state): State<Arc<AppState>>,
    query: Result<Query<HashMap<String, String>>, QueryRejection>,
) -> Response {
    let q = match query {
        Ok(Query(q)) => q,
        Err(e) => return form::rejected(e).into_response(),
    };
    let (Some(set), Some(file)) = (q.get("set"), q.get("file")) else {
        return json_fail(StatusCode::BAD_REQUEST, "give `set` and `file`");
    };
    let ctype = |f: &str| {
        if f.to_ascii_lowercase().ends_with(".png") {
            "image/png"
        } else {
            "image/jpeg"
        }
    };
    if set == images::SAMPLE_ID {
        return (
            [(header::CONTENT_TYPE, "image/jpeg")],
            crate::benchmark::DEFAULT_IMAGE,
        )
            .into_response();
    }
    let (set, file) = (set.clone(), file.clone());
    crate::server::blocking(move || {
        let paths = match image_paths(&results_path(&state.config_path)) {
            Ok(p) => p,
            Err(why) => return json_fail(StatusCode::INTERNAL_SERVER_ERROR, why),
        };
        let Some(path) = paths.get(&(set, file.clone())) else {
            return json_fail(StatusCode::NOT_FOUND, "not an image of the saved results");
        };
        match std::fs::read(path) {
            Ok(bytes) => (
                [
                    (header::CONTENT_TYPE, ctype(&file)),
                    (header::CACHE_CONTROL, "private, max-age=600"),
                ],
                bytes,
            )
                .into_response(),
            Err(e) => json_fail(StatusCode::NOT_FOUND, format!("{}: {e}", path.display())),
        }
    })
    .await
}

/// (dataset id, file) -> path of every image of the saved results that may be served
/// ([`crate::benchmark::report::ImageSetInfo::image_path`]).
type ImagePaths = HashMap<(String, String), std::path::PathBuf>;

/// The last [`ImagePaths`], or why the results are damaged, keyed by the results file and the
/// stamps it was built from: the drill-down asks for every image of a run, which must not parse
/// `benchmark.json` (tens of MB) per image (SV-06). Not kept while the results or the labels
/// snapshot cannot be read now: the file's stamp stays the same once it can be read again. Dropped
/// after [`crate::benchmark::search::CACHE_IDLE`] unread (RA-098).
type ImagePathsCache = crate::benchmark::search::IdleCache<String, Result<Arc<ImagePaths>, String>>;
static IMAGE_PATHS: ImagePathsCache =
    crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE);

/// The servable images of the results at `path`, cached by the file's stamp, or why the results
/// do not load.
fn image_paths(path: &std::path::Path) -> Result<Arc<ImagePaths>, String> {
    image_paths_in(&IMAGE_PATHS, path)
}

/// [`image_paths`] with the cache given (tests).
fn image_paths_in(
    cache: &'static ImagePathsCache,
    path: &std::path::Path,
) -> Result<Arc<ImagePaths>, String> {
    use crate::benchmark::cameras::{self, snapshot};
    let gt = snapshot::path_beside(path);
    let key = format!(
        "{}|{:?}|{:?}",
        path.display(),
        file_stamp(path),
        file_stamp(&gt)
    );
    if let Some(v) = cache.get(&key) {
        return v;
    }
    let results = match BenchmarkResults::load(path) {
        Ok(r) => r,
        Err(e) => {
            super::log_not_loaded(&e);
            let why = super::why_not_loaded(super::RESULTS, &e);
            if !is_unreadable(&e) {
                cache.put(key, Err(why.clone()));
            }
            return Err(why);
        }
    };
    let mut map = ImagePaths::new();
    let mut keep = true;
    if let Some(r) = results {
        // Your cameras: only the frames of its snapshot, the frames a run scored.
        let snap = snapshot::GtSnapshot::load(&gt).unwrap_or_else(|e| {
            super::log_not_loaded(&e);
            keep = !is_unreadable(&e);
            None
        });
        let snapped: std::collections::HashSet<&str> = snap
            .as_ref()
            .map(|s| s.frames.iter().map(|f| f.file.as_str()).collect())
            .unwrap_or_default();
        for s in &r.image_sets {
            let cams = s.id == cameras::ID;
            for i in &s.images {
                if cams && !snapped.contains(i.file.as_str()) {
                    continue;
                }
                if let Some(p) = s.image_path(&i.file) {
                    map.entry((s.id.clone(), i.file.clone())).or_insert(p);
                }
            }
        }
    }
    let map = Arc::new(map);
    if keep {
        cache.put(key, Ok(map.clone()));
    }
    Ok(map)
}

#[cfg(test)]
mod tests;
