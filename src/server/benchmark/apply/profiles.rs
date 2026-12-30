//! `POST /v1/benchmark/apply-profiles` ([`apply_profiles`]): per-device confidence profiles and
//! per-model devices in one save, with the form pairs that undo it.

use super::{
    BLUE_IRIS_THRESHOLD_NOTE, Beside, device_outcome, form_models, kept_note, nothing_to_apply,
    previous_profile, suggested,
};
use crate::config_form::{
    DeviceChange, ProfileChange, apply_device_thresholds, apply_model_devices,
};
use crate::server::answer::{Refused, json_fail};
use crate::server::form::{self, checked};
use crate::server::{AppState, save_config_parts};
use axum::Json;
use axum::extract::rejection::FormRejection;
use axum::extract::{Form, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;
use tracing::{info, warn};

/// `POST /v1/benchmark/apply-profiles` (urlencoded): write per-device confidence profiles
/// ([`crate::config::ModelConfig::device_thresholds`]) and per-model devices in one
/// `save_config_parts` (one revision, one Undo):
/// - `all=1` (optionally limited by repeated `model`): every measured device's suggested
///   confidence of every configured model of the saved results (the Tune view's
///   cross-validated pick for the saved goal; not savable picks and those on images the model
///   trained on are left out and named, and low-confidence ones too unless `confirm=1`; results of
///   other hardware are said);
/// - `use=<device>|<model>`: set the model's device (`global` = follow the global device);
/// - `profile=<device>|<0.xx|none>|<model>`: one profile (`none` removes it); split on the first
///   two `|`, so the model name may contain `|`.
///
/// Any mix and repetition is allowed; devices are applied first, a later profile entry for the
/// same model and device wins. `restart=1` restarts the server when a device change cannot be
/// applied by a per-model reload. Answers `{success, message, changes: {devices, profiles},
/// undo: [[key, value], ...], needsRestart, restarting}`: `undo` posted back to this endpoint
/// restores the previous config. 400 on bad input (nothing changes), 404 when `all` finds no
/// results or nothing to apply.
pub(in crate::server) async fn apply_profiles(
    State(state): State<Arc<AppState>>,
    form: Result<Form<Vec<(String, String)>>, FormRejection>,
) -> Response {
    let form = match form {
        Ok(Form(f)) => f,
        Err(e) => return form::rejected(e).into_response(),
    };
    crate::server::blocking(move || apply_profiles_blocking(&state, &form)).await
}

/// What an apply-profiles form asks for: device changes, then profile entries.
#[derive(Debug, Default, PartialEq)]
struct ProfileForm {
    uses: Vec<(String, Option<String>)>,
    profiles: Vec<(String, String, Option<f32>)>,
    /// What `all=1` says beside what it saves.
    beside: Beside,
}

/// Parse an apply-profiles form (see [`apply_profiles`]); `all=1` reads the saved results.
fn profile_form(state: &AppState, form: &[(String, String)]) -> Result<ProfileForm, Refused> {
    let bad = |m: String| Refused::new(StatusCode::BAD_REQUEST, m);
    let mut out = ProfileForm::default();
    for (k, v) in form {
        match k.as_str() {
            "use" => {
                let Some((device, model)) = v.split_once('|') else {
                    return Err(bad(format!(
                        "use: '{v}' is not <device>|<model> (e.g. ort:coreml|IPcam-general)"
                    )));
                };
                let model = model.trim();
                if model.is_empty() {
                    return Err(bad(format!("use: '{v}' names no model")));
                }
                out.uses
                    .push((model.to_string(), Some(device.trim().to_string())));
            }
            "profile" => {
                let mut parts = v.splitn(3, '|');
                let (Some(device), Some(value), Some(model)) =
                    (parts.next(), parts.next(), parts.next())
                else {
                    return Err(bad(format!(
                        "profile: '{v}' is not <device>|<0.xx or none>|<model> \
                         (e.g. ort:coreml|0.35|IPcam-general)"
                    )));
                };
                let (device, value, model) = (device.trim(), value.trim(), model.trim());
                if model.is_empty() {
                    return Err(bad(format!("profile: '{v}' names no model")));
                }
                let value = if value.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(value.parse::<f32>().map_err(|_| {
                        bad(format!(
                            "profile: '{value}' is not a number (or `none` to remove the profile)"
                        ))
                    })?)
                };
                out.profiles
                    .push((model.to_string(), device.to_string(), value));
            }
            _ => {}
        }
    }
    if checked(form, "all") {
        let models = form_models(form);
        let only = (!models.is_empty()).then_some(models.as_slice());
        let confirm = checked(form, "confirm");
        let (ok, beside) = suggested(state, only, confirm)?;
        let all: Vec<(String, String, Option<f32>)> = ok
            .into_iter()
            .map(|s| (s.model, s.device, s.threshold))
            .collect();
        out.beside = beside;
        if all.is_empty() && out.uses.is_empty() && out.profiles.is_empty() {
            return Err(nothing_to_apply(
                &out.beside.skipped,
                "the saved results have no per-device suggested confidence for these models",
            ));
        }
        // Explicit entries come after, so they win over the measured ones.
        out.profiles.splice(0..0, all);
    } else if out.uses.is_empty() && out.profiles.is_empty() {
        return Err(bad(
            "give `all=1`, `use=<device>|<model>` or `profile=<device>|<0.xx or none>|<model>`"
                .into(),
        ));
    }
    Ok(out)
}

/// [`apply_profiles`] off the runtime threads: it parses the results, writes the config once
/// and reloads the models whose device changed (SV-06).
fn apply_profiles_blocking(state: &Arc<AppState>, form: &[(String, String)]) -> Response {
    let restart = checked(form, "restart");
    let asked = match profile_form(state, form) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let mut devices: Vec<DeviceChange> = Vec::new();
    let mut profiles: Vec<ProfileChange> = Vec::new();
    let mut undo: Vec<[String; 2]> = Vec::new();
    let saved = match save_config_parts(state, "benchmark apply-profiles", |c| {
        let before = c.clone();
        devices = apply_model_devices(c, &asked.uses)?;
        profiles = apply_device_thresholds(c, &asked.profiles)?;
        undo = devices
            .iter()
            .map(|d| {
                let from = d.from.clone().unwrap_or_else(|| "global".into());
                ["use".to_string(), format!("{from}|{}", d.model)]
            })
            .chain(profiles.iter().map(|p| {
                let (device, value) = previous_profile(&before, p);
                [
                    "profile".to_string(),
                    format!("{device}|{value}|{}", p.model),
                ]
            }))
            .collect();
        Ok(())
    }) {
        Ok(s) => s,
        Err(e) => {
            warn!("benchmark apply-profiles refused: {e:#}");
            return json_fail(StatusCode::BAD_REQUEST, format!("{e:#}"));
        }
    };
    let described: Vec<String> = devices
        .iter()
        .map(DeviceChange::describe)
        .chain(profiles.iter().map(ProfileChange::describe))
        .collect();
    let mut message = if described.is_empty() {
        "No change: the config already has these devices and confidence profiles.".to_string()
    } else {
        format!(
            "Saved {}: {}.",
            state.config_path.display(),
            described.join("; ")
        )
    };
    message.push_str(&kept_note(&saved));
    let (mut restarting, mut needs_restart) = (false, false);
    if !devices.is_empty() {
        let (rest, r, n) = device_outcome(state, &devices, restart, saved.applied);
        message.push_str(&rest);
        (restarting, needs_restart) = (r, n);
    }
    if !profiles.is_empty() {
        message.push_str(
            " Confidence profiles apply now: the next detections on those devices use them. ",
        );
        message.push_str(BLUE_IRIS_THRESHOLD_NOTE);
    }
    message.push_str(&asked.beside.note());
    info!("benchmark apply-profiles: {message}");
    Json(serde_json::json!({
        "success": true,
        "message": message,
        "changes": {"devices": devices, "profiles": profiles},
        "undo": undo,
        "needsRestart": needs_restart,
        "restarting": restarting,
    }))
    .into_response()
}
