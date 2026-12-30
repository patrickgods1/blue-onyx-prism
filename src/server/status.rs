//! `GET /v1/status`: machine-readable readiness for container orchestrators, systemd wrappers
//! and Blue Iris watchdogs. Cheap (no file I/O) and open to every client; `curl -f` works
//! because the HTTP status is 503 while the service cannot serve detections: no model is usable
//! (ready or lazy). A usable model next to one still downloading or compiling is `degraded` with
//! 200 (audit 2026-11, QA-069: a model added on the Config page, or a download that keeps
//! failing, must not mark a container that serves Blue Iris unhealthy); `loading` names the
//! models still initializing, so that case is told apart from a failed one. `fileLogCapped`
//! says today's log file reached its cap ([`crate::cli::file_log_capped`]): only errors still
//! reach it until tomorrow, so something logs far more than usual. A model's `detail` is its
//! loading progress; why a model failed is not said here, since nobody has signed in (the log
//! and the signed-in pages do).

use super::AppState;
use crate::startup::ModelState;
use crate::tray::probe::label;
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;
use std::sync::Arc;

/// Overall readiness derived from the per-model states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Overall {
    Ready,
    Initializing,
    Degraded,
    Failed,
}

impl Overall {
    fn label(self) -> &'static str {
        match self {
            Self::Ready => label::READY,
            Self::Initializing => label::INITIALIZING,
            Self::Degraded => label::DEGRADED,
            Self::Failed => label::FAILED,
        }
    }

    /// HTTP status: 200 when the service can serve (ready or degraded), 503 otherwise.
    pub(super) fn http(self) -> StatusCode {
        match self {
            Self::Ready | Self::Degraded => StatusCode::OK,
            Self::Initializing | Self::Failed => StatusCode::SERVICE_UNAVAILABLE,
        }
    }
}

/// Per-model state as reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Ready,
    Initializing,
    Lazy,
    Failed,
}

impl Kind {
    /// A model's `state` in the answer ([`label`], shared with the tray).
    fn label(self) -> &'static str {
        match self {
            Self::Ready => label::READY,
            Self::Initializing => label::INITIALIZING,
            Self::Lazy => label::LAZY,
            Self::Failed => label::FAILED,
        }
    }
}

/// Combine model states. A lazy model (loads on its first request) can serve, so it counts as
/// usable like a Ready one. Usable: ready when every other model is usable too, else degraded
/// (another one failed or is still initializing; both answer 200). Nothing usable but something
/// initializing = initializing. Otherwise failed (also with no models).
pub(super) fn overall(kinds: &[Kind]) -> Overall {
    let has = |k| kinds.contains(&k);
    let usable = has(Kind::Ready) || has(Kind::Lazy);
    if usable {
        if has(Kind::Failed) || has(Kind::Initializing) {
            Overall::Degraded
        } else {
            Overall::Ready
        }
    } else if has(Kind::Initializing) {
        Overall::Initializing
    } else {
        Overall::Failed
    }
}

/// A worker's [`Kind`]: what `/v1/status` reports for it and what Home's first line reads
/// ([`super::home`]). A lazy model not loaded yet is [`Kind::Lazy`] (it serves).
pub(super) fn kind_of(w: &crate::worker::WorkerHandle) -> Kind {
    kind_in(&w.state.get(), w)
}

/// [`kind_of`] for a state already read (one read gives the kind and its detail).
fn kind_in(state: &ModelState, w: &crate::worker::WorkerHandle) -> Kind {
    match state {
        ModelState::Ready => Kind::Ready,
        ModelState::Failed(_) => Kind::Failed,
        ModelState::Initializing if w.accepts_while_initializing() => Kind::Lazy,
        ModelState::Initializing => Kind::Initializing,
    }
}

#[allow(clippy::unused_async, reason = "axum handlers are async")]
pub(super) async fn readiness(State(state): State<Arc<AppState>>) -> Response {
    let workers = state.registry.workers();
    let mut kinds = Vec::with_capacity(workers.len());
    let mut models = Vec::with_capacity(workers.len());
    let mut loading = Vec::new();
    for w in &workers {
        let kind = kind_in(&w.state.get(), w);
        // `detail()` answers for an initializing model only, so a failure that comes in between
        // gives nothing.
        let detail = (kind == Kind::Initializing)
            .then(|| w.state.detail())
            .flatten();
        kinds.push(kind);
        if kind == Kind::Initializing {
            loading.push(w.name.clone());
        }
        // The threshold that runs: the profile for the device it loaded on, else the model's /
        // global value (additive fields; the Blue Iris response shape is untouched).
        let (threshold, source) = w.effective_threshold();
        models.push(json!({
            "name": w.name,
            "state": kind.label(),
            "device": w.metrics.device(),
            "detail": detail,
            "threshold": crate::config::round_threshold_f64(threshold),
            "thresholdSource": source.label(),
        }));
    }
    let overall = overall(&kinds);
    let body = json!({
        "success": true,
        "ready": matches!(overall, Overall::Ready | Overall::Degraded),
        "status": overall.label(),
        "uptimeSecs": state.metrics.uptime().as_secs(),
        "generation": state.config.generation(),
        "models": models,
        // Additive: non-lazy models still downloading or compiling (QA-069).
        "loading": loading,
        "version": crate::VERSION,
        "fileLogCapped": crate::cli::file_log_capped(),
    });
    (overall.http(), Json(body)).into_response()
}

#[cfg(test)]
mod tests;
