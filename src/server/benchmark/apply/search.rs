//! `/v1/benchmark/threshold-search`: what can be searched ([`search_options`]) and the exact search
//! over the stored predictions ([`threshold_search`]). It reads the saved files and writes nothing.

use super::BLUE_IRIS_THRESHOLD_NOTE;
use crate::benchmark::{BenchmarkResults, results_path};
use crate::config::Config;
use crate::server::AppState;
use crate::server::answer::{Refused, json_fail};
use crate::server::form;
use axum::Json;
use axum::extract::rejection::FormRejection;
use axum::extract::{Form, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::collections::HashMap;
use std::sync::Arc;

/// The saved results and stored predictions, or a 400 telling to run a benchmark first.
fn search_data(
    state: &AppState,
) -> Result<(BenchmarkResults, Arc<crate::benchmark::search::StoredPreds>), Refused> {
    use crate::benchmark::search::{StoredPreds, preds_path};
    let none = || {
        Refused::new(
            StatusCode::BAD_REQUEST,
            "no stored predictions: run a benchmark first (it stores the predictions the \
             threshold search needs)",
        )
    };
    let results = match BenchmarkResults::load(&results_path(&state.config_path)) {
        Ok(Some(r)) => r,
        Ok(None) => return Err(none()),
        Err(e) => {
            return Err(Refused::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("{e:#}"),
            ));
        }
    };
    match StoredPreds::load_cached(&preds_path(&state.config_path)) {
        Ok(Some(p)) if !p.runs.is_empty() => Ok((results, p)),
        Ok(_) => Err(none()),
        Err(e) => Err(Refused::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("{e:#}"),
        )),
    }
}

/// Normalized model name -> its effective confidence threshold in the config (2 decimals).
fn current_thresholds(cfg: &Config) -> HashMap<String, f64> {
    cfg.models
        .iter()
        .map(|m| {
            (
                m.key(),
                crate::config::round_threshold_f64(
                    m.confidence_threshold.unwrap_or(cfg.confidence_threshold),
                ),
            )
        })
        .collect()
}

/// `GET /v1/benchmark/threshold-search`: the searchable models (with their stored devices and
/// recommended device), datasets, tags and classes, the configured objective and thresholds.
/// With nothing to search yet (no results or no stored predictions) it answers 200 with
/// `available: false` and the message, so the page's empty state is not a console error.
pub(in crate::server) async fn search_options(State(state): State<Arc<AppState>>) -> Response {
    crate::server::blocking(move || {
        let (results, preds) = match search_data(&state) {
            Ok(d) => d,
            Err(Refused((StatusCode::BAD_REQUEST, message))) => {
                return Json(serde_json::json!({
                    "success": true,
                    "available": false,
                    "message": message,
                }))
                .into_response();
            }
            Err(e) => return e.into_response(),
        };
        let cfg = state.config_read().clone();
        Json(serde_json::json!({
            "success": true,
            "available": true,
            "options": crate::benchmark::search::options(&results, &preds),
            "objective": cfg.benchmark.threshold_objective,
            "thresholds": current_thresholds(&cfg),
        }))
        .into_response()
    })
    .await
}

/// `POST /v1/benchmark/threshold-search` (urlencoded): `model` (repeated or comma separated;
/// `all` or none = every model), `device` (none = recommended), `dataset`, `tag`, `class`
/// (repeated), `objective` (`f1`, `f2`, `f05`, `precision:<p>`, `recall:<r>`,
/// `recall_at_fa:<N>`, `youden`, `fpr:<x>`; default the configured one), `iou` (0.5). Answers per model the best threshold, P/R/F1/F2/FP per image at the best
/// and the configured thresholds, the exact curve and the 0.05 grid, per-dataset and per-class
/// bests. 400 on bad input, when nothing is stored ("run a benchmark first") or nothing
/// matches.
pub(in crate::server) async fn threshold_search(
    State(state): State<Arc<AppState>>,
    form: Result<Form<Vec<(String, String)>>, FormRejection>,
) -> Response {
    let form = match form {
        Ok(Form(f)) => f,
        Err(e) => return form::rejected(e).into_response(),
    };
    crate::server::blocking(move || threshold_search_blocking(&state, &form)).await
}

/// [`threshold_search`] off the runtime threads: it parses the results and the stored
/// predictions and runs the exhaustive search (SV-06, BQ-04).
fn threshold_search_blocking(state: &AppState, form: &[(String, String)]) -> Response {
    let cfg = state.config_read().clone();
    let req = match crate::benchmark::search::SearchRequest::from_form(
        form,
        cfg.benchmark.threshold_objective,
    ) {
        Ok(r) => r,
        Err(e) => return json_fail(StatusCode::BAD_REQUEST, format!("{e:#}")),
    };
    let (results, preds) = match search_data(state) {
        Ok(d) => d,
        Err(e) => return e.into_response(),
    };
    // The device's profile, else the model's, else the global threshold (QA-029), at the
    // 2 decimals the page shows.
    let lookup = |m: &str, device: &str| {
        crate::benchmark::search::configured_threshold(&cfg, m, device).map(|t| {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "a confidence threshold (0..1); f32 is the precision the models use"
            )]
            let t = crate::config::round_threshold_f64(t) as f32;
            t
        })
    };
    match crate::benchmark::search::search(&results, &preds, &req, &lookup) {
        Ok(out) if out.results.is_empty() => json_fail(
            StatusCode::BAD_REQUEST,
            format!("nothing to search: {}", out.errors.join("; ")),
        ),
        Ok(out) => {
            let csv = crate::benchmark::search::to_csv(&out);
            Json(serde_json::json!({
                "success": true,
                "request": req,
                "results": out.results,
                "errors": out.errors,
                "elapsedMs": out.elapsed_ms,
                "csv": csv,
                "note": BLUE_IRIS_THRESHOLD_NOTE,
            }))
            .into_response()
        }
        Err(e) => json_fail(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}
