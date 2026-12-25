//! The Storage card of the Config page's Resources tab. Admin only.
//!
//! - `GET /v1/storage`: the card ([`crate::storage::usage::Report`]): "safe to clear" and "your
//!   data", with sizes. Measured on its own thread and kept a minute; while a measurement runs the
//!   answer has `computing: true` (and the previous report, if any), and the page asks again.
//! - `POST /v1/storage/clear` (`id`: `cache:<name>`, `staging`, `work`, `logs`, `uv-cache`): one
//!   Clear. Only rebuildable files go; a crashed auto-label's finished frames are written to their
//!   label files before its folder goes; the uv cache is refused (409) while an export or a
//!   training environment setup holds the export lock.
//! - `POST /v1/storage/exports/remove` (`name`): delete one review export; refused while a queued
//!   or running training run reads it.
//!
//! Both POSTs answer 400 for a form without their field ([`form::missing`]).

use super::answer::{Answer, Refused, json_fail};
use super::{AppState, blocking, form};
use crate::resources::catalog::format_size;
use crate::storage::{self, sweep, usage};
use axum::Json;
use axum::extract::rejection::FormRejection;
use axum::extract::{Form, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

/// How long `GET /v1/storage` waits for a measurement before answering `computing`.
const WAIT: Duration = Duration::from_millis(1500);

/// `GET /v1/storage`.
pub(super) async fn status(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        let s = sweep::Settings::for_config(&state.config_read());
        let runs = crate::server::train::runs::records(&state);
        let (report, computing) = usage::current(s, runs, WAIT);
        Json(serde_json::json!({
            "success": true,
            "computing": computing,
            "report": report.as_deref(),
        }))
        .into_response()
    })
    .await
}

/// The required field `key` of the form: 400 when the request could not be read or lacks it.
fn required(
    posted: Result<Form<HashMap<String, String>>, FormRejection>,
    key: &str,
) -> Result<String, Refused> {
    let Form(f) = posted.map_err(form::rejected)?;
    form::field_in(&f, key)
        .map(str::to_string)
        .ok_or_else(|| form::missing(key))
}

/// `POST /v1/storage/clear` (`id`).
pub(super) async fn clear(
    State(state): State<Arc<AppState>>,
    posted: Result<Form<HashMap<String, String>>, FormRejection>,
) -> Answer {
    let id = required(posted, "id")?;
    Ok(blocking(move || {
        let Some(what) = sweep::Clear::parse(&id) else {
            return json_fail(
                StatusCode::BAD_REQUEST,
                format!("'{id}' is not something the Storage card can clear; reload the page"),
            );
        };
        let s = sweep::Settings::for_config(&state.config_read());
        let result = sweep::clear(&s, &what);
        usage::invalidate();
        match result {
            Ok(rep) => {
                let freed = storage::total(&rep.removed);
                let mut message = if rep.removed.is_empty() {
                    "nothing to clear".to_string()
                } else {
                    format!(
                        "removed {} item(s), {} freed",
                        rep.removed.len(),
                        format_size(freed)
                    )
                };
                if !rep.kept.is_empty() {
                    message.push_str(&format!("; kept: {}", rep.kept.join("; ")));
                }
                Json(serde_json::json!({
                    "success": rep.kept.is_empty(),
                    "message": message,
                    "freed": freed,
                    "removed": rep.removed,
                }))
                .into_response()
            }
            Err(e) => json_fail(StatusCode::CONFLICT, format!("{e:#}")),
        }
    })
    .await)
}

/// `POST /v1/storage/exports/remove` (`name`).
pub(super) async fn remove_export(
    State(state): State<Arc<AppState>>,
    posted: Result<Form<HashMap<String, String>>, FormRejection>,
) -> Answer {
    let name = required(posted, "name")?;
    Ok(blocking(move || {
        let config = state.config_read().clone();
        let runs = crate::server::train::runs::records(&state);
        let training = crate::training::training_dir(&config);
        let configured: Vec<_> = config
            .training
            .datasets
            .iter()
            .map(|d| config.data_path(d))
            .collect();
        let result = sweep::remove_export(&training, &name, &runs, &configured);
        usage::invalidate();
        match result {
            Ok(r) => Json(serde_json::json!({
                "success": true,
                "message": format!("removed the export {name} ({} freed)", format_size(r.bytes)),
                "freed": r.bytes,
            }))
            .into_response(),
            Err(e) => json_fail(StatusCode::CONFLICT, format!("{e:#}")),
        }
    })
    .await)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
