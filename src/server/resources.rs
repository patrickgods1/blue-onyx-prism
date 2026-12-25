//! Resource, model-add and model-export endpoints of the admin API.

use super::answer::json_fail;
use super::apply::apply_config;
use super::config_page::config_template;
use super::save::save_config;
use super::{AppState, blocking, form, render, wants_html};
use axum::Json;
use axum::extract::rejection::FormRejection;
use axum::extract::{Form, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use std::collections::HashMap;
use std::sync::Arc;
use tracing::{info, warn};

// ---------------------------------------------------------------------------------------------
// Resources (phase 7.5)

/// `GET /v1/resources`: every downloadable resource for this platform with its state, size,
/// what it provides and which models wait for it. Serialized inside `blocking`, off the tokio
/// workers.
pub(super) async fn resources_json(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        let cfg = state.config_read().clone();
        let rows = crate::resources::status::rows(state.resources.as_ref(), &cfg);
        let hw = crate::backend::detect::hardware();
        let manual = state
            .resources
            .as_ref()
            .and_then(|r| r.provision.resolution.manual_message());
        Json(serde_json::json!({
            "success": true,
            "platform": format!("{}-{}", hw.os, hw.arch),
            "autoDownload": cfg.auto_download,
            "allowLargeDownloads": cfg.allow_large_downloads,
            "downloadRoot": cfg.data_root().display().to_string(),
            "manualMessage": manual,
            "resources": rows,
            "localModels": crate::resources::status::local_models(state.resources.as_ref(), &cfg),
        }))
        .into_response()
    })
    .await
}

/// The form (or urlencoded API) fields of a resource action.
struct Action {
    /// The resource (trimmed, never empty).
    id: String,
    /// `confirm_large` ([`form::checked_in`]: `0`, `no`, `false`, `off` or empty do not confirm).
    confirm_large: bool,
    fields: HashMap<String, String>,
}

/// The [`Action`] of a posted form; else the answer ([`action_outcome`]) of a form that could
/// not be read or names no `id`: 400.
fn action_form(
    state: &AppState,
    headers: &HeaderMap,
    posted: Result<Form<HashMap<String, String>>, FormRejection>,
) -> Result<Action, Box<Response>> {
    let read = posted.map_err(form::rejected).and_then(|Form(fields)| {
        let id = form::field_in(&fields, "id")
            .ok_or_else(|| form::missing("id"))?
            .to_string();
        let confirm_large = form::checked_in(&fields, "confirm_large");
        Ok(Action {
            id,
            confirm_large,
            fields,
        })
    });
    read.map_err(|e| Box::new(action_outcome(state, headers, "", Err(e.into_parts()))))
}

/// Answer a resource action: the config page (browsers) or `{success, message}` JSON with
/// 200 / 404 / 409 / 500 / 503.
fn action_response(
    state: &AppState,
    headers: &HeaderMap,
    id: &str,
    result: Result<String, crate::resources::actions::ActionError>,
) -> Response {
    action_outcome(
        state,
        headers,
        id,
        result.map_err(|e| {
            (
                StatusCode::from_u16(e.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
                e.to_string(),
            )
        }),
    )
}

/// [`action_response`] with the refusal as a status and message.
fn action_outcome(
    state: &AppState,
    headers: &HeaderMap,
    id: &str,
    result: Result<String, (StatusCode, String)>,
) -> Response {
    if let Err((status, e)) = &result {
        warn!(%status, "resource action refused: {e}");
    }
    if wants_html(headers) {
        let (msg, err) = match result {
            Ok(m) => (Some(m), None),
            Err((_, e)) => (None, Some(e)),
        };
        // Shown in the resource's row (the form posts to `#resource-<id>`), else at the top of
        // the Resources section (with that anchor) when the row is gone (added, removed).
        let mut t = config_template(state, msg, err, None);
        let has_row = t
            .resource_groups
            .iter()
            .flat_map(|g| g.rows.iter())
            .any(|r| r.id == id)
            || t.local_models.iter().any(|l| l.id == id)
            || id == crate::resources::actions::CUSTOM_MODEL_ROW;
        t.at = if has_row {
            "resources-row"
        } else {
            "resources"
        };
        t.at_row = id.to_string();
        // The answer is in that row: its group opens.
        for g in &mut t.resource_groups {
            if g.rows.iter().any(|r| r.id == id) {
                g.open = true;
            }
        }
        return render(&t);
    }
    match result {
        Ok(m) => Json(serde_json::json!({"success": true, "message": m})).into_response(),
        Err((status, e)) => json_fail(status, e),
    }
}

fn no_manager() -> crate::resources::actions::ActionError {
    crate::resources::actions::ActionError::Failed(
        "this server has no download manager (run the service, or use `blue-onyx-prism fetch`)"
            .into(),
    )
}

/// `POST /v1/resources/download` (`id`, `confirm_large` for large resources).
pub(super) async fn resources_download(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    posted: Result<Form<HashMap<String, String>>, FormRejection>,
) -> Response {
    blocking(move || {
        let Action {
            id, confirm_large, ..
        } = match action_form(&state, &headers, posted) {
            Ok(a) => a,
            Err(r) => return *r,
        };
        let cfg = state.config_read().clone();
        let result = match &state.resources {
            Some(ctx) => crate::resources::actions::download(ctx, &cfg, &id, confirm_large),
            None => Err(no_manager()),
        };
        action_response(&state, &headers, &id, result)
    })
    .await
}

/// `POST /v1/resources/remove` (`id`). A model's disabled config entries go with its files
/// (saved like the other config writers); an enabled one refuses the removal.
pub(super) async fn resources_remove(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    posted: Result<Form<HashMap<String, String>>, FormRejection>,
) -> Response {
    blocking(move || {
        use crate::resources::actions;
        let id = match action_form(&state, &headers, posted) {
            Ok(a) => a.id,
            Err(r) => return *r,
        };
        let cfg = state.config_read().clone();
        let result = actions::remove(state.resources.as_ref(), &cfg, &id).map(|removed| {
            if removed.config_entries.is_empty() {
                return removed.message;
            }
            let mut dropped = Vec::new();
            match save_config(&state, "resources remove", |c| {
                dropped = actions::drop_config_entries(c, &removed.config_entries);
                Ok(())
            }) {
                // Enabled or removed meanwhile.
                Ok(_) if dropped.is_empty() => removed.message,
                Ok(msg) => {
                    // Their benchmark results go too (the Benchmark page lists what they hold).
                    let results = crate::benchmark::results_path(&state.config_path);
                    let keep = crate::benchmark::forget::configured_names(&state.config_read());
                    for n in &dropped {
                        if let Err(e) = crate::benchmark::forget::forget_model(&results, n, &keep) {
                            warn!("benchmark results of '{n}' not dropped: {e:#}");
                        }
                    }
                    format!("{}. {msg}", removed.describe(&dropped))
                }
                Err(e) => {
                    warn!("removed {id} but not its config entries: {e:#}");
                    format!(
                        "{}; its config entries ({}) were not removed: {e:#}. Remove them on \
                         the Models card",
                        removed.message,
                        removed.config_entries.join(", ")
                    )
                }
            }
        });
        action_response(&state, &headers, &id, result)
    })
    .await
}

/// `POST /v1/resources/add-to-config` (`id` of an installed model): appends it to `models`,
/// saves the config file and starts its worker (no restart).
pub(super) async fn resources_add_to_config(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    posted: Result<Form<HashMap<String, String>>, FormRejection>,
) -> Response {
    blocking(move || {
        let id = match action_form(&state, &headers, posted) {
            Ok(a) => a.id,
            Err(r) => return *r,
        };
        let mut outcome = String::new();
        let saved = save_config(&state, "resources add-to-config", |c| {
            outcome = crate::resources::actions::add_to_config(state.resources.as_ref(), c, &id)
                .map_err(|e| anyhow::anyhow!(e))?;
            Ok(())
        });
        let result = match saved {
            Ok(msg) => Ok(format!("{outcome}. {msg}")),
            Err(e) => match e.downcast::<crate::resources::actions::ActionError>() {
                Ok(a) => Err(a),
                Err(e) => Err(crate::resources::actions::ActionError::Failed(format!(
                    "{e:#}"
                ))),
            },
        };
        action_response(&state, &headers, &id, result)
    })
    .await
}

/// `POST /v1/models/add` (`path`, optional `name`, `family`, `classes`): appends a custom model
/// (a file, or the directory holding one) to `models`, saves the config file and starts its
/// worker (no restart).
pub(super) async fn models_add(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    posted: Result<Form<HashMap<String, String>>, FormRejection>,
) -> Response {
    blocking(move || {
        use crate::config_form::{check_classes_file, check_new_classes};
        use crate::resources::actions::{ActionError, CUSTOM_MODEL_ROW, CustomModel, unquote};
        let fields = match posted {
            Ok(Form(f)) => f,
            Err(e) => {
                let e = form::rejected(e).into_parts();
                return action_outcome(&state, &headers, CUSTOM_MODEL_ROW, Err(e));
            }
        };
        let field = |k| form::field_in(&fields, k).unwrap_or_default().to_string();
        let some = |s: String| (!s.is_empty()).then_some(s);
        let family = match field("family").to_ascii_lowercase().as_str() {
            "" => Ok(crate::model::ModelFamilyKind::Auto),
            f => f.parse::<crate::model::ModelFamilyKind>().map_err(|_| {
                ActionError::BadRequest(format!(
                    "unknown family '{f}'; valid: {}",
                    family_names().join(", ")
                ))
            }),
        };
        let req = family.map(|family| CustomModel {
            path: field("path"),
            name: some(field("name")),
            family,
            classes: some(field("classes")),
        });
        let refused = |e: ActionError| {
            (
                StatusCode::from_u16(e.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
                e.to_string(),
            )
        };
        // The same root check as the file browser (SV-10): the model and classes files must
        // lie inside a browsable root; the message names only what the client sent.
        let req = req.map_err(refused).and_then(|req| {
            let cfg = state.config_read().clone();
            for raw in std::iter::once(&req.path).chain(req.classes.iter()) {
                if raw.trim().is_empty() {
                    continue;
                }
                super::browse::allowed_path(&cfg, raw).map_err(|e| e.into_parts())?;
            }
            // Before the file is read.
            if let Some(c) = req
                .classes
                .as_deref()
                .map(unquote)
                .filter(|c| !c.is_empty())
            {
                check_classes_file(&cfg.data_path(std::path::Path::new(c)), &cfg.data_root())
                    .map_err(|e| refused(ActionError::BadRequest(format!("{e:#}"))))?;
            }
            Ok(req)
        });
        let result = match req {
            Err(e) => Err(e),
            Ok(req) => {
                let mut outcome = String::new();
                let saved = save_config(&state, "config page (add model by path)", |c| {
                    let before = c.clone();
                    outcome = crate::resources::actions::add_custom_model(c, &req)
                        .map_err(|e| anyhow::anyhow!(e))?;
                    // Also the one found beside the model.
                    check_new_classes(&before, c)
                        .map_err(|e| anyhow::anyhow!(ActionError::BadRequest(format!("{e:#}"))))
                });
                match saved {
                    Ok(msg) => Ok(format!("{outcome}. {msg}")),
                    Err(e) => match e.downcast::<ActionError>() {
                        Ok(a) => Err(refused(a)),
                        Err(e) => Err(refused(ActionError::Failed(format!("{e:#}")))),
                    },
                }
            }
        };
        action_outcome(&state, &headers, CUSTOM_MODEL_ROW, result)
    })
    .await
}

fn family_names() -> Vec<String> {
    crate::model::ModelFamilyKind::ALL
        .iter()
        .map(ToString::to_string)
        .collect()
}

/// Options of the "Add a model by path" family select (auto is the empty default option).
pub(super) fn family_choices() -> Vec<FamilyChoice> {
    use crate::model::ModelFamilyKind as K;
    K::ALL
        .iter()
        .filter(|k| **k != K::Auto)
        .map(|k| FamilyChoice {
            value: k.to_string(),
            label: match k {
                K::Auto => "auto",
                K::Yolo26 => "yolo26 - YOLO26 / YOLOv10 end-to-end [1,300,6]",
                K::Yolo5 => "yolo5 - YOLOv5 [1,N,5+C]",
                K::Yolo8 => "yolo8 - YOLOv8/9/11/12 [1,4+C,8400]",
                K::RtDetr => "rtdetr - RT-DETRv2, DEIMv2",
                K::Detr => "detr - D-FINE (Hugging Face DETR ports)",
                K::RfDetr => "rfdetr - RF-DETR incl. fine-tuned",
            }
            .to_string(),
        })
        .collect()
}

/// One `<option>` of the family select.
pub(super) struct FamilyChoice {
    pub(super) value: String,
    pub(super) label: String,
}

/// `POST /v1/resources/export` (`id` of an exportable model, `confirm_large` when the export
/// toolchain is not installed yet, `add_to_config` to append it to `models` when done): queues the
/// export (one at a time). It runs the model's exporter locally; see `resources::export`.
pub(super) async fn resources_export(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    posted: Result<Form<HashMap<String, String>>, FormRejection>,
) -> Response {
    blocking(move || {
        let Action {
            id,
            confirm_large,
            fields,
        } = match action_form(&state, &headers, posted) {
            Ok(a) => a,
            Err(r) => return *r,
        };
        let add = form::checked_in(&fields, "add_to_config");
        let cfg = state.config_read().clone();
        let on_done: Option<crate::resources::export::OnDone> = add.then(|| {
            let config = state.config.clone();
            // Weak: an export can outlive this generation (a restart must not wait for it).
            let generation = Arc::downgrade(&state);
            let id = id.clone();
            Box::new(move |_: &crate::resources::export::ExportOutput| {
                add_export_to_config(&config, &id);
                // Start the model's worker now (a later generation reads the file anyway, and
                // `sync_config` catches up with a generation that started meanwhile).
                if let Some(state) = generation.upgrade() {
                    apply_config(&state);
                }
            }) as crate::resources::export::OnDone
        });
        let result = match &state.resources {
            Some(ctx) => crate::resources::actions::export(ctx, &cfg, &id, confirm_large, on_done)
                .map(|m| {
                    if add {
                        format!("{m}; it is added to the config when done")
                    } else {
                        m
                    }
                }),
            None => Err(no_manager()),
        };
        action_response(&state, &headers, &id, result)
    })
    .await
}

/// After an export: append the model to the config (through the config store, which first
/// picks up changes made to the file meanwhile, writes the file and logs the change).
fn add_export_to_config(config: &crate::config_store::ConfigStore, id: &str) {
    let mut msg = String::new();
    match config.update("resources export", |c| {
        msg = crate::resources::actions::add_to_config(None, c, id)
            .map_err(|e| anyhow::anyhow!(e))?;
        Ok(())
    }) {
        Ok(_) => info!("{msg} ({})", config.path().display()),
        Err(e) => warn!("not adding {id} to the config: {e:#}"),
    }
}

/// `POST /v1/resources/export/cancel` (`id`): cancels a queued or running export (the exporter
/// process is stopped).
pub(super) async fn resources_export_cancel(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    posted: Result<Form<HashMap<String, String>>, FormRejection>,
) -> Response {
    blocking(move || {
        let id = match action_form(&state, &headers, posted) {
            Ok(a) => a.id,
            Err(r) => return *r,
        };
        let result = match &state.resources {
            Some(ctx) => crate::resources::actions::cancel_export(ctx, &id),
            None => Err(no_manager()),
        };
        action_response(&state, &headers, &id, result)
    })
    .await
}

#[cfg(test)]
mod tests;
