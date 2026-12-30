//! `GET /v1/diagnostics` (admin): the diagnostics zip of the running service
//! ([`crate::diagnostics`]), with the live parts only the service has: the `/v1/devices` and
//! `/v1/resources` answers, the metrics and the in-memory log.

use super::{AppState, blocking};
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use std::sync::Arc;

/// Largest JSON answer of a sibling handler read back into the bundle.
const PART_LIMIT: usize = 16 * 1024 * 1024;

/// The JSON body of a sibling handler's answer (None when it is not JSON).
async fn json_of(resp: Response) -> Option<serde_json::Value> {
    let bytes = axum::body::to_bytes(resp.into_body(), PART_LIMIT)
        .await
        .ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// The in-memory log as text, one event per line, oldest first.
fn recent_log(state: &AppState) -> Option<String> {
    let page = state.log_buffer()?.since(0, None, usize::MAX);
    Some(
        page.entries
            .iter()
            .map(|e| format!("{} {:5} {}: {}\n", e.ts, e.level, e.target, e.message))
            .collect(),
    )
}

pub(super) async fn download(State(state): State<Arc<AppState>>) -> Response {
    let devices = super::devices_json(State(state.clone())).await.0;
    let resources = json_of(super::resources_json(State(state.clone())).await).await;
    let metrics = crate::metrics::render_prometheus(&state.metrics, &state.registry.gauges());
    let live = crate::diagnostics::Live {
        devices: Some(devices),
        resources,
        metrics: Some(metrics),
        running: Some(state.running()),
        auth_root: Some(state.auth.data_root().to_path_buf()),
        recent_logs: recent_log(&state),
        notes: Vec::new(),
    };
    let built = blocking(move || {
        let config = state.config_read().clone();
        crate::diagnostics::build(&config, &state.config_path, live)
    })
    .await;
    match built {
        Ok(bytes) => (
            [
                (header::CONTENT_TYPE, "application/zip".to_string()),
                (
                    header::CONTENT_DISPOSITION,
                    format!(
                        "attachment; filename=\"{}\"",
                        crate::diagnostics::file_name()
                    ),
                ),
                (header::CACHE_CONTROL, "no-store".to_string()),
            ],
            bytes,
        )
            .into_response(),
        Err(e) => super::answer::json_fail(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!(
                "could not build the diagnostics zip: {e:#}. Try `blue-onyx-prism \
                 diagnostics --out <dir>` on this machine, or check the log"
            ),
        ),
    }
}

#[cfg(test)]
mod tests;
