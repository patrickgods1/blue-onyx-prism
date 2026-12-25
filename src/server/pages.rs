//! Read-only pages and assets: welcome, stats, test, logs, static files.
//!
//! # Parts
//! - `static_files`: the files under `/static/` and the root icons, their tables and the `?v=` tag.
//! - `welcome`: Home. `stats`: Stats, `/v1/stats` and `/prometheus`. `test_page`: the Test page.
//!   `logs`: the Logs page and `/v1/logs`.
//!
//! Here: the uptime text of Home and Stats, and the update check.

use super::AppState;
use axum::Json;
use axum::extract::State;
use axum::response::IntoResponse;
use std::sync::Arc;
use std::time::Duration;

mod logs;
mod static_files;
mod stats;
mod test_page;
mod welcome;

pub(super) use logs::{level_choices, logs_json, logs_page};
pub(crate) use static_files::asset_tag;
pub(super) use static_files::{apple_touch_icon, favicon, live_js, static_asset, style_css};
pub(super) use stats::{prometheus, stats_json, stats_page};
pub(super) use test_page::{test_page, test_submit};
pub(super) use welcome::welcome;

// What only tests outside this folder ask for.
#[cfg(test)]
pub(super) use static_files::{STATIC_FILES, static_file};
#[cfg(test)]
pub(super) use stats::ort_version;

/// `1d 2h 3m 4s`, leading zero units omitted.
fn format_uptime(d: Duration) -> String {
    let s = d.as_secs();
    let (days, h, m, sec) = (s / 86_400, s / 3600 % 24, s / 60 % 60, s % 60);
    match (days, h, m) {
        (0, 0, 0) => format!("{sec}s"),
        (0, 0, _) => format!("{m}m {sec}s"),
        (0, _, _) => format!("{h}h {m}m {sec}s"),
        _ => format!("{days}d {h}h {m}m {sec}s"),
    }
}

pub(super) async fn update_available(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    if !state.config_read().check_updates {
        return Json(crate::update::check_off(crate::VERSION));
    }
    Json(crate::update::check_update(crate::VERSION).await)
}

#[cfg(test)]
mod tests;
