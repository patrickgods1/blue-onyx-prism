//! The Logs page (`GET /logs`) and the captured log events it polls (`GET /v1/logs`).

use crate::config::LogLevel;
use crate::server::answer::json_error;
use crate::server::config_page::LevelChoice;
use crate::server::page::Page;
use crate::server::{AppState, form, render};
use askama::Template;
use axum::Json;
use axum::extract::rejection::QueryRejection;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Template)]
#[template(path = "logs.html")]
struct LogsTemplate {
    page: Page,
    log_levels: Vec<LevelChoice>,
    /// Log capture is available (this process initialized logging).
    available: bool,
    capacity: usize,
    /// Today's log file reached its cap ([`crate::cli::file_log_capped`]).
    file_capped: bool,
}

pub(in crate::server) fn level_choices(current: &str) -> Vec<LevelChoice> {
    [
        LogLevel::Trace,
        LogLevel::Debug,
        LogLevel::Info,
        LogLevel::Warn,
        LogLevel::Error,
    ]
    .iter()
    .map(|l| LevelChoice {
        value: l.as_str(),
        selected: l.as_str().eq_ignore_ascii_case(current.trim()),
    })
    .collect()
}

pub(in crate::server) async fn logs_page(State(state): State<Arc<AppState>>) -> Response {
    let level = state.config_read().log_level.as_str().to_string();
    render(&LogsTemplate {
        page: Page::new("logs"),
        log_levels: level_choices(&level),
        available: state.log_buffer().is_some(),
        capacity: crate::logbuf::DEFAULT_CAPACITY,
        file_capped: crate::cli::file_log_capped(),
    })
}

/// What `/v1/logs` answers in a process that captures no log (both `message` and `error`, as
/// its refusals: [`json_error`]).
const NO_LOG_CAPTURE: &str = "log capture is not available in this process";

/// `GET /v1/logs?after=<seq>&level=<min>&limit=<n>`: captured log events newer than `after`
/// at `level` or more severe, oldest first. `last` is the cursor for the next poll; a `last`
/// below the client's cursor means the process restarted. 400 ([`json_error`]) for a bad
/// `after` / `level` or a query that cannot be read.
pub(in crate::server) async fn logs_json(
    State(state): State<Arc<AppState>>,
    query: Result<Query<HashMap<String, String>>, QueryRejection>,
) -> Response {
    let q = match query {
        Ok(Query(q)) => q,
        Err(e) => {
            let (status, message) = form::rejected(e).into_parts();
            return json_error(status, message);
        }
    };
    let bad = |msg: String| json_error(StatusCode::BAD_REQUEST, msg);
    let after = match form::field_in(&q, "after") {
        None => 0,
        Some(v) => match v.parse::<u64>() {
            Ok(n) => n,
            Err(_) => return bad(format!("after: '{v}' is not a number")),
        },
    };
    let min = match form::field_in(&q, "level") {
        None => None,
        Some(v) if v.eq_ignore_ascii_case("all") => None,
        Some(v) => match crate::logbuf::parse_level(v) {
            Some(l) => Some(l),
            None => return bad(format!("level: '{v}' is not trace|debug|info|warn|error")),
        },
    };
    let limit = form::field_in(&q, "limit")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(crate::logbuf::MAX_PAGE)
        .clamp(1, crate::logbuf::MAX_PAGE);
    let level = state.config_read().log_level.as_str();
    match state.log_buffer() {
        Some(buf) => {
            let page = buf.since(after, min, limit);
            Json(serde_json::json!({
                "success": true,
                "level": level,
                "entries": page.entries,
                "last": page.last,
                "first": page.first,
                "truncated": page.truncated,
            }))
            .into_response()
        }
        None => Json(serde_json::json!({
            "success": false,
            "message": NO_LOG_CAPTURE,
            "error": NO_LOG_CAPTURE,
            "level": level,
            "entries": [],
            "last": 0,
            "first": 1,
            "truncated": false,
        }))
        .into_response(),
    }
}

#[cfg(test)]
mod tests;
