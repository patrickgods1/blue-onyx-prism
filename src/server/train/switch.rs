//! The safe default switch of the Models tab's Use card: `GET /v1/train/switch-preview`
//! (what changes, the settings copied, the suggested threshold, the comparison with the current
//! default) and `POST /train/models/revert` (also on Home). The pure part is
//! [`crate::training::switch`]; `POST /train/models/use` ([`crate::server::train::runs`]) does the switch.

use crate::benchmark::{BenchmarkResults, configured_device, find_model, results_path};
use crate::config::{Config, ModelConfig};
use crate::server::answer::{Refused, json_error};
use crate::server::form::{Params, field, missing};
use crate::server::train::MODELS;
use crate::server::train::runs::{flash, records};
use crate::server::{AppState, DevicesSnapshot, blocking, devices_snapshot};
use crate::training::autolabel::catalog::{ModelClasses, model_classes};
use crate::training::job::TrainOutput;
use crate::training::switch::{self, Side, Suggestion, SwitchDiff};
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use std::cell::OnceCell;
use std::collections::HashMap;
use std::sync::Arc;

/// A model's name for the registry's map of loaded devices.
fn key(name: &str) -> String {
    crate::registry::normalize_name(name)
}

/// What [`Devices::device_of`] reads of the registry and the hardware, once per request: the
/// loaded devices, and the device snapshot (it probes the installed runtimes), taken the first
/// time a model is not loaded.
struct Devices<'a> {
    state: &'a AppState,
    loaded: HashMap<String, String>,
    snap: OnceCell<DevicesSnapshot>,
}

impl<'a> Devices<'a> {
    fn of(state: &'a AppState) -> Self {
        Self {
            state,
            loaded: crate::server::benchmark::loaded_devices(state),
            snap: OnceCell::new(),
        }
    }

    /// The device `m` runs on: the loaded one, else what the config resolves it to, else its
    /// spec.
    fn device_of(&self, cfg: &Config, m: &ModelConfig) -> String {
        if let Some(d) = self.loaded.get(&m.key()) {
            return d.clone();
        }
        let snap = self.snap.get_or_init(|| devices_snapshot(self.state));
        configured_device(cfg, m, &snap.model_selection(self.state, cfg, m))
            .unwrap_or_else(|| cfg.device_for(m))
    }
}

/// What the page's threshold line shows, and what "Use as" with `use_threshold` saves: the
/// Tune view's cross-validated suggestion of the model on the device it runs on, for the saved
/// goal ([`crate::benchmark::eval::tune::suggestions`], see [`switch::suggest`]). Unlike the
/// Benchmark's saves of several ([`crate::benchmark::eval::tune::to_save`]) it does not leave out a
/// pick on images the model trained on.
pub(in crate::server) fn suggestion_for(
    state: &AppState,
    cfg: &Config,
    m: &ModelConfig,
) -> Result<Suggestion, String> {
    suggestion_on(state, cfg, m, &Devices::of(state).device_of(cfg, m))
}

/// [`suggestion_for`] of `m` on `device`, the device it runs on.
fn suggestion_on(
    state: &AppState,
    cfg: &Config,
    m: &ModelConfig,
    device: &str,
) -> Result<Suggestion, String> {
    let name = m.effective_name();
    let results = BenchmarkResults::load(&results_path(&state.config_path))
        .map_err(|e| format!("the saved benchmark results do not read: {e:#}"))?
        .ok_or_else(|| format!("{name} has no benchmark yet"))?;
    let r = results
        .models
        .iter()
        .find(|r| key(&r.model) == m.key())
        .ok_or_else(|| format!("{name} has no benchmark yet"))?;
    let preds = crate::benchmark::search::StoredPreds::load_cached(
        &crate::benchmark::search::preds_path(&state.config_path),
    )
    .map_err(|e| format!("the stored benchmark predictions do not read: {e:#}"))?
    .ok_or_else(|| format!("{name} has no stored benchmark predictions; benchmark it again"))?;
    let picks = crate::benchmark::eval::tune::suggestions(
        &results,
        &preds,
        &cfg.benchmark.goal,
        cfg.benchmark.weights,
        Some(std::slice::from_ref(&name)),
    );
    switch::suggest(r, &name, Some(device), &picks)
}

/// `GET /v1/train/switch-preview` answer.
#[derive(Debug, Serialize)]
pub(in crate::server) struct Preview {
    /// The new model is the default already: only its threshold can change.
    already_default: bool,
    #[serde(flatten)]
    diff: SwitchDiff,
    /// The threshold line, or why there is none.
    suggestion: Option<Suggestion>,
    no_suggestion: Option<String>,
    /// The new model and the current default on the same frames.
    compare: String,
    /// A share of the benchmark above that is its own training frames.
    trained_on: Option<String>,
}

#[derive(Deserialize)]
pub(in crate::server) struct PreviewQuery {
    id: Option<String>,
}

/// The classes of `name` for one side of the diff, from `all` (or `fallback` for a trained
/// model whose class file cannot be read).
fn classes_of(
    all: &[ModelClasses],
    name: &str,
    fallback: &[String],
) -> (Vec<String>, Option<String>) {
    match all.iter().find(|m| key(&m.name) == key(name)) {
        Some(m) if !m.classes.is_empty() => (m.classes.clone(), None),
        Some(m) if fallback.is_empty() => (Vec::new(), m.error.clone()),
        _ => (fallback.to_vec(), None),
    }
}

pub(in crate::server) fn preview_of(
    state: &AppState,
    rec: &crate::training::service::RunRecord,
) -> anyhow::Result<Preview> {
    let out: &TrainOutput = rec
        .output
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("run {} has no installed model", rec.id))?;
    let mut cfg = state.config_read().clone();
    let from = switch::current_default(&cfg);
    if find_model(&cfg, &out.name).is_none() {
        crate::training::cli::add_trained_model(&mut cfg, out)?;
    }
    let new = find_model(&cfg, &out.name)
        .ok_or_else(|| anyhow::anyhow!("no configured model named {}", out.name))?
        .clone();
    let cur = from
        .as_deref()
        .and_then(|f| find_model(&cfg, f))
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("no model is enabled as the default"))?;
    let classes = model_classes(&cfg);
    let (cur_classes, cur_unknown) = classes_of(&classes, &cur.effective_name(), &[]);
    let (new_classes, new_unknown) = classes_of(&classes, &out.name, &out.classes);
    let devices = Devices::of(state);
    let cur_device = devices.device_of(&cfg, &cur);
    let new_device = devices.device_of(&cfg, &new);
    let diff = switch::diff(
        &cfg,
        &cur,
        &new,
        Side {
            classes: &cur_classes,
            unknown: cur_unknown.as_deref(),
            device: &cur_device,
        },
        Side {
            classes: &new_classes,
            unknown: new_unknown.as_deref(),
            device: &new_device,
        },
    );
    let (suggestion, no_suggestion) = match suggestion_on(state, &cfg, &new, &new_device) {
        Ok(s) => (Some(s), None),
        Err(e) => (None, Some(e)),
    };
    let bench = rec.benchmark.as_ref();
    Ok(Preview {
        already_default: cur.key() == key(&out.name),
        diff,
        suggestion,
        no_suggestion,
        compare: crate::training::bench::compare_text(bench, rec.baseline.as_ref()),
        trained_on: bench
            .and_then(|b| b.trained_on_share)
            .and_then(crate::training::bench::trained_chip),
    })
}

/// `GET /v1/train/switch-preview?id=<run>`: what "Use as default" would change, nothing
/// saved. 400 without an `id`, 404 for an unknown run or one without a model; the page reads
/// `error` of either.
pub(in crate::server) async fn preview(
    State(state): State<Arc<AppState>>,
    query: Result<Params<PreviewQuery>, Refused>,
) -> Response {
    let id = match query.and_then(|Params(q)| q.id.ok_or_else(|| missing("id"))) {
        Ok(id) => id,
        Err(e) => {
            let (status, message) = e.into_parts();
            return json_error(status, message);
        }
    };
    blocking(move || {
        let rec = records(&state).into_iter().find(|r| r.id == id);
        let answer = rec
            .ok_or_else(|| anyhow::anyhow!("no run {id}"))
            .and_then(|r| preview_of(&state, &r));
        match answer {
            Ok(p) => Json(p).into_response(),
            Err(e) => (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({
                    "error": format!(
                        "The switch cannot be previewed: {e:#}. Reload the page; if the run was \
                         removed, pick another."
                    )
                })),
            )
                .into_response(),
        }
    })
    .await
}

/// `POST /train/models/revert`: undo the last default switch (`forget=1`: drop a record that cannot
/// be used). Answers with the Models tab, from Home too: that is where the message shows.
pub(in crate::server) async fn revert(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    blocking(move || {
        let f = crate::server::form::parse(&body);
        let forget = field(&f, "forget").is_some();
        let mut message = String::new();
        let saved = crate::server::save_config(&state, "default switch", |c| {
            if forget {
                c.previous_default = None;
                message = "The record of the last switch was dropped.".to_string();
            } else {
                let at = chrono::Utc::now().to_rfc3339();
                message = switch::revert(c, &at)?.message();
            }
            Ok(())
        });
        let saved = saved
            .map(|m| format!("{message} {m}"))
            .map_err(|e| format!("Not reverted: {e:#}."));
        flash(&state, MODELS, saved)
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::test_util::test_state_with;

    /// S1: the threshold "Use as" saves is the Tune view's suggestion for the device the model
    /// runs on, for the saved goal (as every other save of a suggestion), and a low-confidence
    /// one asks for the confirmation.
    #[test]
    fn use_as_takes_the_tune_views_suggestion() {
        let state = test_state_with(|c| c.models[0].device = Some("openvino:cpu".into()));
        let (mut results, preds) = crate::benchmark::eval::tests::fixture(10, 10);
        results.models[0].datasets = vec!["heldout-ipcam-general".into(), "own".into()];
        results.save(&results_path(&state.config_path)).unwrap();
        preds
            .save(&crate::benchmark::search::preds_path(&state.config_path))
            .unwrap();
        let cfg = state.config_read().clone();
        let m = find_model(&cfg, "ipcam-general").unwrap().clone();
        let s = suggestion_for(&state, &cfg, &m).unwrap();
        let want = crate::benchmark::eval::tune::suggestions(
            &results,
            &preds,
            &cfg.benchmark.goal,
            cfg.benchmark.weights,
            Some(&["ipcam-general".to_string()]),
        );
        let on_cpu = want.iter().find(|p| p.device == "openvino:cpu").unwrap();
        assert_eq!(Some(s.threshold), on_cpu.threshold);
        assert_eq!(s.device.as_deref(), Some("openvino:cpu"));
        assert!(!s.confirm);
        // P17 is a rule of the benchmark's saves: a new default gets its threshold all the same.
        results.models[0].trained_on_share = Some(0.4);
        results.save(&results_path(&state.config_path)).unwrap();
        let trained = suggestion_for(&state, &cfg, &m).unwrap();
        assert_eq!((trained.threshold, trained.confirm), (s.threshold, false));
        // Too little data: the same pick, with the confirmation.
        let (mut small, preds) = crate::benchmark::eval::tests::fixture(3, 10);
        small.models[0].datasets = vec!["heldout-ipcam-general".into()];
        small.save(&results_path(&state.config_path)).unwrap();
        preds
            .save(&crate::benchmark::search::preds_path(&state.config_path))
            .unwrap();
        let s = suggestion_for(&state, &cfg, &m).unwrap();
        assert!(s.confirm && s.low_confidence.is_some(), "{s:?}");
    }
}
