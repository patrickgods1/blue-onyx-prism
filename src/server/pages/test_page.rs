//! The Test page (`GET /test`) and its form without JavaScript (`POST /test`): the detection runs
//! as an API request does, and the page shows the image with its boxes drawn.

use crate::server::detect::{Upload, new_request_id, parse_detection_body, run_detection};
use crate::server::page::Page;
use crate::server::{AppState, default_name, render};
use askama::Template;
use axum::extract::State;
use axum::response::Response;
use base64::Engine as _;
use std::sync::Arc;
use std::time::Instant;

struct ModelChoice {
    value: String,
    selected: bool,
    is_default: bool,
    /// After the name in the option: "not loaded", "still loading", ... ("" when ready).
    note: &'static str,
    /// What Detect does with it now ([`model_warning`]; "" when it answers).
    warning: String,
}

/// The Test page's note and warning for a served model of [`crate::server::status::Kind`] `kind`: what a
/// Detect gets while it is not ready (a lazy model's first request starts its load and is
/// answered without detections, as a loading one's; a failed one is refused).
fn model_warning(name: &str, kind: crate::server::status::Kind) -> (&'static str, String) {
    use crate::server::status::Kind;
    match kind {
        Kind::Ready => ("", String::new()),
        Kind::Lazy => (
            "not loaded yet",
            format!(
                "{name} is not loaded yet: the first Detect starts loading it and gets no \
                 detections; press Detect again once it is loaded."
            ),
        ),
        Kind::Initializing => (
            "still loading",
            format!("{name} is still loading: Detect gets no detections until it is loaded."),
        ),
        Kind::Failed => (
            "not loaded",
            format!(
                "{name} is not loaded: it failed, so Detect is refused. Home says why and how to \
                 fix it."
            ),
        ),
    }
}

struct TestResult {
    summary: String,
    /// The sentence shown when nothing was found ([`no_objects_line`]); empty otherwise.
    none_found: String,
    /// Its hint (how to see weaker boxes); empty when there is none.
    none_hint: &'static str,
    /// `data:image/jpeg;base64,...` of the annotated image; empty when it could not be drawn.
    image_data_uri: String,
    json: String,
}

/// A threshold as the Test page shows it: two decimals, three when they matter (0.375).
fn fmt_threshold(t: f32) -> String {
    let s = format!("{t:.3}");
    s.strip_suffix('0').map(str::to_string).unwrap_or(s)
}

/// The Test page's sentence for a detection that found nothing: the threshold it ran at, as the
/// worker reads it ([`crate::worker::effective_threshold`]: the form's Threshold field
/// (`min_confidence`) when it is set, a value over 1 being a percentage, else the model's `model` threshold, with its
/// `night` threshold named when it differs), and how to see weaker boxes ([`LOWER_HINT`],
/// unless the threshold is already the floor). `assets/test.js` `noneLine` is its twin.
fn no_objects_line(min_confidence: &str, model: f32, night: Option<f32>) -> (String, &'static str) {
    use crate::worker::effective_threshold;
    let asked = min_confidence.trim().parse::<f32>().unwrap_or(0.0);
    let t = effective_threshold(asked, model);
    let from_request = t != effective_threshold(0.0, model);
    let night = night
        .filter(|_| !from_request)
        .map(|n| effective_threshold(asked, n))
        .filter(|n| fmt_threshold(*n) != fmt_threshold(t));
    let mut line = format!("No objects at or above {}", fmt_threshold(t));
    if let Some(n) = night {
        line.push_str(&format!(" ({} on night and IR frames)", fmt_threshold(n)));
    }
    line.push('.');
    let hint = if t.min(night.unwrap_or(t)) > crate::model::nms::MIN_CONFIDENCE_FLOOR {
        LOWER_HINT
    } else {
        ""
    };
    (line, hint)
}

/// The hint under "No objects at or above ..." (also in `assets/test.js`).
const LOWER_HINT: &str = "Lower the threshold to see weaker detections.";

#[derive(Template)]
#[template(path = "test.html")]
struct TestTemplate {
    page: Page,
    models: Vec<ModelChoice>,
    /// The selected model's [`ModelChoice::warning`] (test.js follows the select).
    warning: String,
    /// `{"<model>": {"t": <threshold now>, "night": <night_threshold>|null}}`: what test.js
    /// names when a detection finds nothing (the select's `data-thresholds`).
    thresholds: String,
    min_confidence: String,
    error: Option<String>,
    result: Option<TestResult>,
}

fn test_template(
    state: &AppState,
    selected: &str,
    min_confidence: String,
    error: Option<String>,
    result: Option<TestResult>,
) -> TestTemplate {
    let default = default_name(&state.registry);
    let selected = if selected.is_empty() {
        default.as_str()
    } else {
        selected
    };
    let models = state
        .registry
        .workers()
        .iter()
        .map(|w| {
            let (note, warning) = model_warning(&w.name, crate::server::status::kind_of(w));
            ModelChoice {
                selected: crate::registry::normalize_name(&w.name)
                    == crate::registry::normalize_name(selected),
                is_default: w.name == default,
                note,
                warning,
                value: w.name.clone(),
            }
        })
        .collect::<Vec<_>>();
    let warning = models
        .iter()
        .find(|m| m.selected)
        .map(|m| m.warning.clone())
        .unwrap_or_default();
    let thresholds: serde_json::Map<String, serde_json::Value> = models
        .iter()
        .filter_map(|m| {
            let h = state.registry.by_name(&m.value)?;
            // Three decimals, as shown (an f32 0.21 would read 0.20999999344348907).
            let round = |t: f32| (f64::from(t) * 1000.0).round() / 1000.0;
            let t = serde_json::json!({
                "t": round(h.effective_threshold().0),
                "night": h.live().night_threshold.map(round),
            });
            Some((m.value.clone(), t))
        })
        .collect();
    TestTemplate {
        page: Page::new("test"),
        warning,
        models,
        thresholds: serde_json::Value::Object(thresholds).to_string(),
        min_confidence,
        error,
        result,
    }
}

pub(in crate::server) async fn test_page(State(state): State<Arc<AppState>>) -> Response {
    render(&test_template(&state, "", String::new(), None, None))
}

/// Same dispatch path as the API (metrics and queues behave identically), except that the upload
/// is no camera's frame and stays out of the dataset; then draws the predictions on the uploaded
/// image off the async thread.
pub(in crate::server) async fn test_submit(
    State(state): State<Arc<AppState>>,
    upload: Upload,
) -> Response {
    let start = Instant::now();
    let id = new_request_id();
    let (mut req, fields) = match parse_detection_body(upload).await {
        Ok(v) => v,
        Err(e) => {
            e.record(&state);
            return render(&test_template(
                &state,
                "",
                String::new(),
                Some(e.message),
                None,
            ));
        }
    };

    let model = fields.get("model").map(|s| s.trim()).unwrap_or_default();
    let min_conf = fields.get("min_confidence").cloned().unwrap_or_default();
    let (handle, command) = if model.is_empty() {
        (state.registry.default_model(), "detect")
    } else {
        (state.registry.by_name(model), "custom")
    };
    let Some(handle) = handle else {
        let e = if model.is_empty() {
            "No default model: enable a model on the Config page".to_string()
        } else {
            format!("Unknown model '{model}'")
        };
        return render(&test_template(&state, model, min_conf, Some(e), None));
    };

    req.no_collect = true;
    let image = req.image_data.clone();
    let resp = run_detection(&state, &handle, Ok(req), start, command, &id).await;
    let json = serde_json::to_string_pretty(&resp).unwrap_or_default();
    let mut summary = if resp.success {
        format!(
            "{} object(s) from model '{}' on {}: inference {} ms, process {} ms, round trip {} ms.",
            resp.count,
            handle.name,
            resp.executionProvider,
            resp.inferenceMs,
            resp.processMs,
            resp.analysisRoundTripMs
        )
    } else {
        format!("Detection failed: {}", resp.message)
    };
    let (none_found, none_hint) = if resp.success && resp.predictions.is_empty() {
        no_objects_line(
            &min_conf,
            handle.effective_threshold().0,
            handle.live().night_threshold,
        )
    } else {
        (String::new(), "")
    };
    let mut image_data_uri = String::new();
    if resp.success {
        let preds = resp.predictions.clone();
        let drawn = tokio::task::spawn_blocking(move || -> anyhow::Result<String> {
            let img = crate::image::decode(&image)?;
            let jpeg =
                crate::image::encode_jpeg(&crate::image::draw_predictions(&img, &preds), 85)?;
            Ok(format!(
                "data:image/jpeg;base64,{}",
                base64::engine::general_purpose::STANDARD.encode(jpeg)
            ))
        })
        .await;
        match drawn {
            Ok(Ok(uri)) => image_data_uri = uri,
            Ok(Err(e)) => summary.push_str(&format!(" (could not draw the image: {e:#})")),
            Err(e) => summary.push_str(&format!(" (could not draw the image: {e})")),
        }
    }
    let selected = handle.name.clone();
    render(&test_template(
        &state,
        &selected,
        min_conf,
        None,
        Some(TestResult {
            summary,
            none_found,
            none_hint,
            image_data_uri,
            json,
        }),
    ))
}

#[cfg(test)]
mod tests;
