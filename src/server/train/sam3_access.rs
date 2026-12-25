//! SAM 3's gated download, for the Auto-label tab's panel. Admin only.
//!
//! - `GET /v1/autolabel/sam3`: the state ([`Sam3State`]), where the token comes from (its source,
//!   never its value), the login command, the size and the progress. No network.
//! - `POST /v1/autolabel/sam3/download` is the user's "I have access", so it is also the opt-in to
//!   the 3.4 GB. In order: files already there at their pinned sizes are queued straight away, with
//!   no token and no large-download gate, so the manager adopts the folder by hash without a request;
//!   otherwise one request for the pinned `config.json` answers `needs_login` or `needs_access` at
//!   once, then free space is checked, then the download is queued.
//! - `POST /v1/autolabel/sam3/remove`: refused while a run uses the folder, decided under the
//!   training queue's admission lock (`TrainingService::while_idle`: refused while any job is
//!   queued or running) and the training lock (a `train` command in another process).
//!
//! A refusal is remembered per data root and token, without keeping the token (only its hash), so
//! the panel can still show step 3 after a reload and a new login clears it.

use crate::config::Config;
use crate::resources::catalog::{self, Gated, Part, Resource};
use crate::resources::export::train::{TrainLock, TrainPaths};
use crate::resources::hf_token::{self, Access, HfToken, Lookup, Refusal};
use crate::resources::manager::{self, Job, Manager, State as JobState};
use crate::server::answer::json_fail;
use crate::server::{AppState, Shared, blocking};
use crate::sync::LockExt;
use crate::training::pyenv;
use crate::training::service::TrainingService;
use crate::training::task::{TaskKind, TaskRecord};
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Where SAM 3 stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::server) enum Sam3State {
    NotRequested,
    NeedsLogin,
    TokenUnreadable,
    NeedsAccess,
    Checking,
    Downloading,
    Installed,
    Failed,
}

/// The answer of all three routes. Holds the token's source, never its value.
#[derive(Debug, Serialize)]
pub(in crate::server) struct Sam3Status {
    success: bool,
    state: Sam3State,
    message: String,
    /// Where the token in use comes from; None without one.
    token_source: Option<&'static str>,
    /// `HF_TOKEN` hides a login on disk, so signing in again changes nothing here.
    token_env_overrides: bool,
    command: String,
    command_note: String,
    size: u64,
    size_text: String,
    /// Percent while downloading.
    progress: Option<u8>,
    /// Every file is here at its pinned size: no login needed.
    parts_on_disk: bool,
    /// An auto-label run uses the folder: Remove is refused.
    in_use: bool,
    repo_url: &'static str,
    license: &'static str,
    /// macOS: SAM 3 was never measured on an Apple GPU.
    apple: bool,
}

/// What the routes act on. The real one is SAM 3 on Hugging Face; tests give it a fixture.
struct Target {
    res: &'static Resource,
    gated: &'static Gated,
    /// The host that gets the token.
    host: String,
    lookup: Box<dyn Fn() -> Lookup + Send + Sync>,
    /// Free bytes on the volume of a folder.
    free_space: fn(&Path) -> Option<u64>,
}

impl Target {
    fn real(root: PathBuf) -> Option<Arc<Self>> {
        let res = hf_token::sam3_resource()?;
        Some(Arc::new(Self {
            res,
            gated: catalog::gated(res.id)?,
            host: hf_token::HF_HOST.to_string(),
            lookup: Box::new(move || hf_token::lookup(&root)),
            free_space: crate::retention::free_bytes,
        }))
    }
}

/// Last refusal per data root: the refusal and the hash of the token it was for.
type Refused = BTreeMap<PathBuf, (Refusal, Option<String>)>;
static REFUSED: Mutex<Refused> = Mutex::new(BTreeMap::new());

fn remember_refusal(root: &Path, refusal: Refusal, token: Option<&HfToken>) {
    let hash = token.map(HfToken::fingerprint);
    REFUSED
        .lock_recover()
        .insert(root.to_path_buf(), (refusal, hash));
}

fn clear_refusal(root: &Path) {
    REFUSED.lock_recover().remove(root);
}

/// The remembered refusal, if it was for the token in use now.
fn last_refusal(root: &Path, token: Option<&HfToken>) -> Option<Refusal> {
    let hash = token.map(HfToken::fingerprint);
    REFUSED
        .lock_recover()
        .get(root)
        .filter(|(_, was)| *was == hash)
        .map(|(r, _)| *r)
}

/// What [`state_of`] decides from.
struct Facts<'a> {
    installed: bool,
    parts_on_disk: bool,
    job: Option<&'a JobState>,
    lookup: &'a Lookup,
    refused: Option<Refusal>,
}

/// A job that is doing something now, not waiting for a retry.
fn running(s: &JobState) -> bool {
    matches!(
        s,
        JobState::Queued
            | JobState::Downloading { .. }
            | JobState::Verifying
            | JobState::Extracting
    )
}

/// The state and its sentence. A folder on disk needs no login, so the token is only looked at
/// when there is nothing to adopt.
fn state_of(f: &Facts<'_>, gated: &Gated) -> (Sam3State, String) {
    if f.installed {
        return (Sam3State::Installed, "SAM 3 is installed.".to_string());
    }
    match f.job {
        Some(JobState::Verifying) => return checking(),
        Some(JobState::Queued) if f.parts_on_disk => return checking(),
        Some(s @ JobState::Failed { retry_at: None, .. }) => {
            return (Sam3State::Failed, s.describe());
        }
        Some(s) if !matches!(s, JobState::Installed) => {
            return (Sam3State::Downloading, s.describe());
        }
        _ => {}
    }
    if f.parts_on_disk {
        return (
            Sam3State::NotRequested,
            "The files are already in this folder. The button checks them by hash; nothing is \
             downloaded."
                .to_string(),
        );
    }
    if let Some(problem) = f.lookup.problem() {
        return (Sam3State::TokenUnreadable, problem);
    }
    let source = f.lookup.token().map(HfToken::source);
    match f.refused {
        Some(r) => (
            match r {
                Refusal::NeedsLogin => Sam3State::NeedsLogin,
                Refusal::NeedsAccess => Sam3State::NeedsAccess,
            },
            hf_token::refusal_message(r, gated, source),
        ),
        None => (Sam3State::NotRequested, String::new()),
    }
}

fn checking() -> (Sam3State, String) {
    (
        Sam3State::Checking,
        "Checking the files against their pinned hashes; this reads all 3.4 GB and can take minutes.".to_string(),
    )
}

/// A queued or running auto-label run with SAM 3 reads the checkpoint.
fn run_uses_folder(tasks: &[TaskRecord], res: &Resource) -> bool {
    tasks.iter().any(|t| {
        t.kind == TaskKind::Autolabel && t.state.is_busy() && t.uses.iter().any(|u| u == res.id)
    })
}

fn folder_of(cfg: &Config, res: &Resource) -> PathBuf {
    pyenv::weights_dir(&TrainPaths::for_config(cfg), res)
}

fn job_status(state: &AppState, key: &str) -> Option<JobState> {
    let manager = state.resources.as_ref()?.provisioner.manager()?;
    manager.status(key).map(|s| s.state)
}

/// The panel's view now. Reads the disk (blocking).
fn view(state: &AppState, t: &Target, tasks: &[TaskRecord]) -> Sam3Status {
    let cfg = state.config_read().clone();
    let root = cfg.data_root();
    let dir = folder_of(&cfg, t.res);
    let job = job_status(state, &Job::into_dir(t.res, dir.clone()).key());
    let lookup = (t.lookup)();
    let parts_on_disk = hf_token::parts_present(t.res, &dir);
    let facts = Facts {
        installed: manager::is_installed(t.res, &dir),
        parts_on_disk,
        job: job.as_ref(),
        lookup: &lookup,
        refused: last_refusal(&root, lookup.token()),
    };
    let (status, message) = state_of(&facts, t.gated);
    let progress = match &job {
        Some(JobState::Downloading { bytes, total }) if status == Sam3State::Downloading => {
            Some(manager::percent(*bytes, *total))
        }
        _ => None,
    };
    let command = hf_token::login_command_for(&state.config_path);
    Sam3Status {
        success: true,
        state: status,
        message,
        token_source: lookup.token().map(|t| t.source().label()),
        token_env_overrides: hf_token::env_overrides_login(&root),
        command: command.command,
        command_note: command.note,
        size: t.res.size(),
        size_text: catalog::format_size(t.res.size()),
        progress,
        parts_on_disk,
        in_use: run_uses_folder(tasks, t.res),
        repo_url: t.gated.repo_url,
        license: t.gated.license,
        apple: std::env::consts::OS == "macos",
    }
}

async fn view_now(state: &Arc<AppState>, t: &Arc<Target>) -> Sam3Status {
    let (state, t) = (state.clone(), t.clone());
    blocking(move || {
        let tasks = crate::server::train::runs::tasks(&state);
        view(&state, &t, &tasks)
    })
    .await
}

fn reply(code: StatusCode, mut body: Sam3Status) -> Response {
    body.success = code.is_success();
    (code, Json(body)).into_response()
}

/// A failure of the route itself, shown as `failed` over the state of the moment.
fn failure(code: StatusCode, mut body: Sam3Status, message: String) -> Response {
    tracing::warn!("SAM 3 download not started: {message}");
    body.state = Sam3State::Failed;
    body.message = message;
    reply(code, body)
}

fn no_pin() -> Response {
    json_fail(
        StatusCode::INTERNAL_SERVER_ERROR,
        "this build has no SAM 3 pin; update Blue Onyx Prism",
    )
}

/// `GET /v1/autolabel/sam3`.
pub(in crate::server) async fn status(State(state): State<Arc<AppState>>) -> Response {
    let root = state.config_read().data_root();
    let Some(t) = Target::real(root) else {
        return no_pin();
    };
    let body = view_now(&state, &t).await;
    reply(StatusCode::OK, body)
}

/// `POST /v1/autolabel/sam3/download`.
pub(in crate::server) async fn download(State(state): State<Arc<AppState>>) -> Response {
    let root = state.config_read().data_root();
    let Some(t) = Target::real(root) else {
        return no_pin();
    };
    download_with(state, t).await
}

/// Bytes still to fetch into `dir`: a file at its pinned size counts as there (the manager hashes
/// it), a `.partial` as far as it got.
fn missing_bytes(res: &Resource, dir: &Path) -> u64 {
    let there = |p: &Part| {
        std::fs::metadata(dir.join(p.file_name)).is_ok_and(|m| m.is_file() && m.len() == p.size)
    };
    manager::unfetched_bytes(res.parts.iter().filter(|p| !there(p)), dir)
}

async fn download_with(state: Arc<AppState>, t: Arc<Target>) -> Response {
    let cfg = state.config_read().clone();
    let Some(ctx) = state.resources.as_ref() else {
        return json_fail(
            StatusCode::SERVICE_UNAVAILABLE,
            "this server has no download manager; run the service",
        );
    };
    let provisioner = ctx.provisioner.clone();
    let (manager, installed, present, dir): (Arc<Manager>, bool, bool, PathBuf) = {
        let (cfg, res, provisioner) = (cfg.clone(), t.res, provisioner.clone());
        blocking(move || {
            let dir = folder_of(&cfg, res);
            (
                provisioner.manager_for(&cfg),
                manager::is_installed(res, &dir),
                hf_token::parts_present(res, &dir),
                dir,
            )
        })
        .await
    };
    let job = Job::into_dir(t.res, dir.clone());
    let key = job.key();
    // One that is stopping is asked for again.
    let busy =
        manager.status(&key).is_some_and(|s| running(&s.state)) && !manager.is_cancelled(&key);
    if installed || busy {
        return reply(StatusCode::OK, view_now(&state, &t).await);
    }
    if !present {
        let root = cfg.data_root();
        let lookup = (t.lookup)();
        if lookup.problem().is_some() {
            return reply(StatusCode::CONFLICT, view_now(&state, &t).await);
        }
        let Some(url) = hf_token::probe_url(t.res) else {
            return no_pin();
        };
        let client = match manager::http_client() {
            Ok(c) => c,
            Err(e) => {
                let body = view_now(&state, &t).await;
                return failure(StatusCode::INTERNAL_SERVER_ERROR, body, format!("{e:#}"));
            }
        };
        match hf_token::probe(&client, url, lookup.token(), &t.host).await {
            Ok(Access::Granted) => clear_refusal(&root),
            Ok(Access::Refused(r)) => {
                remember_refusal(&root, r, lookup.token());
                return reply(StatusCode::CONFLICT, view_now(&state, &t).await);
            }
            Err(e) => {
                let body = view_now(&state, &t).await;
                return failure(
                    StatusCode::BAD_GATEWAY,
                    body,
                    format!("could not reach Hugging Face: {e:#}"),
                );
            }
        }
        // The manager asks too; here the answer comes at once.
        let (res, free_space, target) = (t.res, t.free_space, dir.clone());
        let room = blocking(move || {
            let needed = missing_bytes(res, &target);
            manager::check_space(&target, needed, free_space(&target), "try again")
        })
        .await;
        if let Err(problem) = room {
            let body = view_now(&state, &t).await;
            return failure(StatusCode::INSUFFICIENT_STORAGE, body, problem.to_string());
        }
    }
    // A remembered "installed" from before the files went, or an old failure, would make the
    // enqueue a no-op or leave its text on the panel. Asked for again: a restart may have replaced the
    // manager meanwhile.
    blocking(move || {
        let manager = provisioner.manager_for(&cfg);
        manager.forget(&key);
        manager.enqueue(job);
    })
    .await;
    reply(StatusCode::OK, view_now(&state, &t).await)
}

/// `POST /v1/autolabel/sam3/remove`.
pub(in crate::server) async fn remove(State(shared): State<Shared>) -> Response {
    let state = shared.current();
    drop(shared);
    let root = state.config_read().data_root();
    let Some(t) = Target::real(root) else {
        return no_pin();
    };
    blocking(move || {
        // The queue only when it was started: a Remove never makes this process the owner of
        // the training folder. Without one, the training lock covers a job of another process.
        let queue = crate::server::train::runs::started_queue();
        let tasks = crate::server::train::runs::tasks(&state);
        remove_with(&state, &t, queue.as_deref(), &tasks)
    })
    .await
}

/// Remove the SAM 3 folder. Refused (409) while an auto-label run with SAM 3 is queued or
/// running (`tasks`, the friendly early answer), while SAM 3 downloads, and while `queue` has any
/// job queued or running: the removal runs with every enqueue held off and decides on the
/// queue's task list of that moment ([`TrainingService::while_idle`]), so no auto-label run is
/// queued between the check and the delete. It also holds the training lock (refused while a
/// training, import or auto-label of another process holds it).
fn remove_with(
    state: &AppState,
    t: &Target,
    queue: Option<&TrainingService>,
    tasks: &[TaskRecord],
) -> Response {
    let cfg = state.config_read().clone();
    let dir = folder_of(&cfg, t.res);
    let refuse = |code, message: String| {
        let fresh = queue.map(TrainingService::tasks);
        let mut body = view(state, t, fresh.as_deref().unwrap_or(tasks));
        body.message = message;
        reply(code, body)
    };
    const IN_USE: &str =
        "an auto-label run with SAM 3 is queued or running; wait for it or cancel it, then remove";
    if run_uses_folder(tasks, t.res) {
        return refuse(StatusCode::CONFLICT, IN_USE.to_string());
    }
    let key = Job::into_dir(t.res, dir.clone()).key();
    let manager = state
        .resources
        .as_ref()
        .and_then(|c| c.provisioner.manager());
    if manager
        .as_ref()
        .and_then(|m| m.status(&key))
        .is_some_and(|s| running(&s.state))
    {
        return refuse(
            StatusCode::CONFLICT,
            "SAM 3 is downloading or being checked; wait for it to finish, then remove".to_string(),
        );
    }
    let lock_file = TrainPaths::for_config(&cfg).train_lock_file();
    let delete = || -> Result<(), (StatusCode, String)> {
        let _lock = TrainLock::try_acquire(&lock_file)
            .map_err(|e| (StatusCode::CONFLICT, format!("{e:#}")))?;
        manager::remove_any(&dir).map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("{e:#}; if another program has the files open, close it and try again"),
            )
        })
    };
    let done = match queue {
        Some(q) => q
            .while_idle(
                &|_, fresh| run_uses_folder(fresh, t.res).then(|| IN_USE.to_string()),
                delete,
            )
            .unwrap_or_else(|why| Err((StatusCode::CONFLICT, why))),
        None => delete(),
    };
    if let Err((code, message)) = done {
        return refuse(code, message);
    }
    if let Some(m) = manager {
        m.forget(&key);
    }
    clear_refusal(&cfg.data_root());
    let fresh = queue.map(TrainingService::tasks);
    let mut body = view(state, t, fresh.as_deref().unwrap_or(tasks));
    body.message = format!("Removed {}.", dir.display());
    reply(StatusCode::OK, body)
}

#[cfg(test)]
mod tests;
