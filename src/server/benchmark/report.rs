//! `POST /v1/benchmark/report`: save the standalone HTML report of the saved results
//! (`benchmark.json` beside the config, shown against the config now, the same view as the page
//! and the CLI's `--report`) into a folder the admin chose, as
//! `benchmark-report-<UTC time>.html`. The folder must pass [`crate::server::browse::allowed_path`]
//! (inside the browsable folders or natively picked) and not lie inside the data root's protected
//! folders ([`crate::config::check_output_folder`]); the file is written atomically. The results
//! themselves never move: `auto` device ordering reads them beside the config.

use super::{devices_snapshot, json_fail, models_now};
use crate::benchmark::{BenchmarkResults, results_path};
use crate::server::{AppState, form};
use axum::Json;
use axum::extract::rejection::FormRejection;
use axum::extract::{Form, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::info;

/// `POST /v1/benchmark/report` (urlencoded `dir`): 200 `{success, path, message}`; 400 without a
/// folder or with a file, 403/404 for a folder outside the browsable folders (or inside a protected
/// one) or missing, 404 when
/// there are no saved results, 500 when the file cannot be written.
pub(in crate::server) async fn save_report(
    State(state): State<Arc<AppState>>,
    form: Result<Form<Vec<(String, String)>>, FormRejection>,
) -> Response {
    let form = match form {
        Ok(Form(f)) => f,
        Err(e) => return form::rejected(e).into_response(),
    };
    let dir = form::field(&form, "dir").unwrap_or_default().to_string();
    crate::server::blocking(move || save_blocking(&state, &dir)).await
}

/// [`save_report`] off the runtime threads: it parses the results and writes the file.
fn save_blocking(state: &AppState, raw: &str) -> Response {
    if raw.is_empty() {
        return json_fail(
            StatusCode::BAD_REQUEST,
            "No folder given: choose the folder to save the report in with Browse...",
        );
    }
    let cfg = state.config_read().clone();
    let dir = match crate::server::browse::allowed_path(&cfg, raw) {
        Ok(d) => d,
        Err(e) => {
            let (status, message) = e.into_parts();
            return json_fail(
                status,
                format!(
                    "The report was not saved: {message}. Choose the folder with Browse... (or \
                     type a folder inside the browsable folders)."
                ),
            );
        }
    };
    if let Err(e) = crate::config::check_output_folder("folder", &dir, &cfg.data_root()) {
        return json_fail(
            StatusCode::FORBIDDEN,
            format!("The report was not saved: {e:#}."),
        );
    }
    if !dir.is_dir() {
        return json_fail(
            StatusCode::BAD_REQUEST,
            format!(
                "The report was not saved: {raw} is a file, not a folder. Use Browse... to choose \
                 a folder."
            ),
        );
    }
    let results = results_path(&state.config_path);
    if !results.exists() {
        return json_fail(
            StatusCode::NOT_FOUND,
            format!(
                "No benchmark results to report yet ({} does not exist): run a benchmark in \
                 step 1 Run first.",
                results.display()
            ),
        );
    }
    let Some(mut r) = BenchmarkResults::load_or_warn(&results) else {
        return json_fail(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!(
                "The report was not saved: {} could not be read (see the log); run the benchmark \
                 again to replace it.",
                results.display()
            ),
        );
    };
    // Shown against the config now, like the page and the CLI's --report.
    let snap = devices_snapshot(state);
    let (_, now_cfg) = state.config.snapshot();
    let now = models_now(state, &now_cfg, &snap);
    let preds = crate::benchmark::search::StoredPreds::load_cached(
        &crate::benchmark::search::preds_path(&state.config_path),
    )
    .map_err(|e| tracing::warn!("{e:#}"))
    .ok()
    .flatten();
    crate::benchmark::current::rebase(&mut r, preds.as_deref(), &now);
    let path = report_path(&dir, crate::clock::zone(), chrono::Utc::now());
    let saves = crate::benchmark::export::Saves::of(
        &r,
        preds.as_deref(),
        &now_cfg.benchmark.goal,
        now_cfg.benchmark.weights,
        &now_cfg,
    );
    let html = crate::benchmark::export::html(&r, &saves);
    if let Err(e) = crate::collect::layout::write_atomic(&path, html.as_bytes()) {
        return json_fail(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!(
                "The report was not saved: writing {} failed: {e}. Check that the folder is \
                 writable or choose another one.",
                path.display()
            ),
        );
    }
    info!(path = %path.display(), "benchmark report saved from the web UI");
    Json(serde_json::json!({
        "success": true,
        "path": path.display().to_string(),
        "message": format!("Report saved to {}.", path.display()),
    }))
    .into_response()
}

/// `<dir>/benchmark-report-<YYYYMMDD-HHMMSS>.html`, the wall time in `zone`.
fn report_path(dir: &Path, zone: crate::clock::Zone, at: chrono::DateTime<chrono::Utc>) -> PathBuf {
    dir.join(format!("benchmark-report-{}.html", zone.name_stamp(at)))
}

#[cfg(test)]
mod tests;
