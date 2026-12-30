//! "Use as" of the Models tab (`POST /train/models/use`, [`use_model`]): a trained model becomes
//! the default model, or the night model or verifier of another one ([`apply_use`]).

use super::super::records;
use super::super::view::flash;
use crate::server::form::{checked, field};
use crate::server::train::MODELS;
use crate::server::{AppState, blocking, save_config};
use crate::training::job::TrainOutput;
use axum::extract::State;
use axum::response::Response;
use std::sync::Arc;

/// `POST /train/models/use` (`id`, `role` = `default` | `night` | `verify`, `target`): use a
/// trained model as the default model, or as the night model / verifier of `target`. Default:
/// `copy` copies the settings of the current default, `use_threshold` takes the suggested
/// threshold (the Tune view's cross-validated suggestion for the saved goal, recomputed here,
/// [`crate::server::train::switch::suggestion_for`]; refused when it must not be saved, and a
/// low-confidence one only with `confirm=1`, as the Tune step asks), `expect_current` the
/// default the page's preview compared with. Verifier: `replace_verifier` names the existing
/// verifier it may replace.
pub(in crate::server) async fn use_model(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    blocking(move || {
        let f = crate::server::form::parse(&body);
        let mut message = String::new();
        let result = (|| -> anyhow::Result<String> {
            let id = field(&f, "id").ok_or_else(|| anyhow::anyhow!("no run id"))?;
            let rec = records(&state)
                .into_iter()
                .find(|r| r.id == id)
                .ok_or_else(|| anyhow::anyhow!("no run {id}"))?;
            let out = rec
                .output
                .ok_or_else(|| anyhow::anyhow!("run {id} has no installed model"))?;
            let role = field(&f, "role").unwrap_or("default").to_string();
            let target = field(&f, "target").map(str::to_string);
            let threshold = if checked(&f, "use_threshold") {
                let config = state.config_read().clone();
                let m = crate::benchmark::find_model(&config, &out.name).ok_or_else(|| {
                    anyhow::anyhow!("{} is not in the config, so it has no benchmark", out.name)
                })?;
                let s = crate::server::train::switch::suggestion_for(&state, &config, m)
                    .map_err(anyhow::Error::msg)?;
                if s.confirm && !checked(&f, "confirm") {
                    anyhow::bail!(
                        "the suggested threshold {:.2} rests on little data ({}); confirm to \
                         save it anyway (send confirm=1), or keep the threshold",
                        s.threshold,
                        s.low_confidence.as_deref().unwrap_or("low confidence")
                    );
                }
                Some(crate::training::switch::Accepted::from(&s))
            } else {
                None
            };
            let opts = UseOptions {
                copy: checked(&f, "copy"),
                threshold,
                expect_current: field(&f, "expect_current").map(str::to_string),
                replace_verifier: field(&f, "replace_verifier").map(str::to_string),
                at: chrono::Utc::now().to_rfc3339(),
            };
            save_config(&state, "training page", |c| {
                message = apply_use(c, &out, &role, target.as_deref(), &opts)?;
                Ok(())
            })
        })();
        let result = result
            .map(|m| format!("{message} {m}"))
            .map_err(|e| format!("Not saved: {e:#}"));
        flash(&state, MODELS, result)
    })
    .await
}

/// The choices of a "Use as" action ([`use_model`]).
#[derive(Debug, Clone, Default)]
pub(crate) struct UseOptions {
    /// Default: copy the current default's settings.
    pub copy: bool,
    /// Default: the suggested threshold, accepted.
    pub threshold: Option<crate::training::switch::Accepted>,
    /// Default: refuse when the default is no longer this one (the page's preview went stale).
    pub expect_current: Option<String>,
    /// Verifier: the existing verifier the owner agreed to replace.
    pub replace_verifier: Option<String>,
    /// RFC 3339 time of the action.
    pub at: String,
}

/// Apply a "Use as" action to `c` (the trained model is added first when missing); returns what
/// happened, for the page.
pub(crate) fn apply_use(
    c: &mut crate::config::Config,
    out: &TrainOutput,
    role: &str,
    target: Option<&str>,
    opts: &UseOptions,
) -> anyhow::Result<String> {
    use crate::training::switch;
    let idx = |c: &crate::config::Config, n: &str| {
        c.models
            .iter()
            .position(|m| m.effective_name().eq_ignore_ascii_case(n))
    };
    let from = switch::current_default(c);
    if role == "default"
        && let (Some(expected), Some(now)) = (&opts.expect_current, &from)
        && crate::registry::normalize_name(expected) != crate::registry::normalize_name(now)
    {
        anyhow::bail!(
            "the default model changed to {now} while this page was open, so what it showed is \
             out of date; open Use as default again and check it"
        );
    }
    let before = idx(c, &out.name).and_then(|i| c.models.get(i)).cloned();
    if idx(c, &out.name).is_none() {
        crate::training::cli::add_trained_model(c, out)?;
    }
    if let Some(i) = idx(c, &out.name)
        && let Some(m) = c.models.get_mut(i)
    {
        m.enabled = true;
    }
    match role {
        "default" => {
            // Added by this switch: a Revert leaves the entry, not loaded.
            let before = before.or_else(|| {
                let m = idx(c, &out.name).and_then(|i| c.models.get(i))?;
                Some(crate::config::ModelConfig {
                    enabled: false,
                    ..m.clone()
                })
            });
            let outcome = switch::apply_switch(
                c,
                &out.name,
                switch::SwitchOptions {
                    from,
                    before,
                    copy: opts.copy,
                    classes: out.classes.clone(),
                    threshold: opts.threshold.clone(),
                    at: opts.at.clone(),
                },
            )?;
            Ok(outcome.message(&out.name))
        }
        "night" | "verify" => {
            let t = match target {
                Some(t) => t.to_string(),
                None => c
                    .effective_default_index()
                    .and_then(|i| c.models.get(i))
                    .map(|m| m.effective_name())
                    .ok_or_else(|| anyhow::anyhow!("no model to attach it to"))?,
            };
            if t.eq_ignore_ascii_case(&out.name) {
                anyhow::bail!("{} cannot be its own {role} model", out.name);
            }
            let i = idx(c, &t).ok_or_else(|| anyhow::anyhow!("no configured model named {t}"))?;
            let entry = c
                .models
                .get(i)
                .ok_or_else(|| anyhow::anyhow!("no configured model named {t}"))?;
            if role == "verify" {
                switch::check_verifier(c, entry, &out.name, opts.replace_verifier.as_deref())?;
            }
            let m = c
                .models
                .get_mut(i)
                .ok_or_else(|| anyhow::anyhow!("no configured model named {t}"))?;
            if role == "night" {
                m.night_model = Some(out.name.clone());
                Ok(format!("{} is now the night model of {t}.", out.name))
            } else {
                m.verify = Some(crate::verify::VerifyConfig::with_model(out.name.clone()));
                Ok(format!("{} now verifies {t}.", out.name))
            }
        }
        other => anyhow::bail!("role: '{other}' is not default, night or verify"),
    }
}
