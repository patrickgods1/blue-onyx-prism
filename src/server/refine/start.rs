//! A dataset check from the form to the queue: the request built from the page's fields
//! ([`build_request`]), what it would do (`GET /v1/refine/preview`, [`preview`]) and its start
//! (`POST /v1/refine/check`, [`start`]), which plans the check and queues it ([`start_check`]) or
//! answers why not ([`Refusal`]).

use crate::config::Config;
use crate::server::answer::{json_body, json_fail};
use crate::server::form::Params;
use crate::server::review::folder_unavailable;
use crate::server::{AppState, Shared, blocking, train::runs};
use crate::training::capability::Capability;
use crate::training::refine::predict::LocalPredictor;
use crate::training::refine::{self as check, RefineFrames, RefineJob, RefineRequest};
use crate::training::service::{NotQueued, RunState};
use crate::training::task::{Task, TaskKind, TaskRecord};
use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::extract::rejection::BytesRejection;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use std::sync::Arc;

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
/// bad or repeated field. Reads every label file of the folder, so the page asks on a click only.
pub(super) async fn preview(
    State(state): State<Arc<AppState>>,
    Params(q): Params<PreviewQuery>,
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
