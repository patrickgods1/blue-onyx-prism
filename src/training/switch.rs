//! A safe switch of the default model, pure (no I/O; `crate::server` feeds it the facts): what
//! changes between the current default and a trained model ([`diff()`]), which per-model settings
//! carry over ([`copy_settings`]), the threshold the held-out benchmark suggests ([`suggest()`]),
//! the switch itself with its [`PreviousDefault`] record ([`apply_switch`]), and Revert
//! ([`revert`]), which writes the opposite record, so a second Revert redoes the switch.
//!
//! Classes and the device belong to the model. Device profiles and every other threshold are
//! not the same kind of thing: profiles are measurements of the old model and stay behind, while
//! the thresholds the owner set by hand carry over, because they say how strict the cameras
//! should be. Settings naming a class the new model does not have are narrowed or left out.
//!
//! Its parts:
//! - `copy`: the settings that carry over;
//! - `diff`: the page's table of what changes;
//! - `words`: the value of every setting in words, for both;
//! - `suggest`: the suggested threshold.
//!
//! This file has the switch, Revert and the verifier.

use crate::config::{Config, ModelConfig, PreviousDefault};
use crate::config_merge::field_label;
use crate::model::name::same_model_name as same_name;
use crate::registry::normalize_name;
use anyhow::{Result, anyhow, bail};
use serde::Serialize;
use std::collections::BTreeMap;

mod copy;
mod diff;
mod suggest;
mod words;

pub use copy::{Copied, CopyReport, NotCopied, copy_settings};
pub use diff::{ClassDiff, DiffRow, Side, SwitchDiff, diff};
pub use suggest::{Suggestion, suggest};

/// The fields a switch can change on a model entry, with the helpers that work on them by name.
macro_rules! switch_fields {
    ($($field:ident),* $(,)?) => {
        /// The per-model settings a switch can change.
        pub const SWITCH_FIELDS: &[&str] = &[$(stringify!($field)),*];

        fn swap_field(a: &mut ModelConfig, b: &mut ModelConfig, name: &str) {
            match name {
                $(stringify!($field) => std::mem::swap(&mut a.$field, &mut b.$field),)*
                _ => {}
            }
        }

        fn field_differs(a: &ModelConfig, b: &ModelConfig, name: &str) -> bool {
            match name {
                $(stringify!($field) => a.$field != b.$field,)*
                _ => false,
            }
        }
    };
}

switch_fields!(
    enabled,
    confidence_threshold,
    device_thresholds,
    object_filter,
    night_confidence_threshold,
    label_thresholds,
    night_label_thresholds,
    person_aspect,
    min_box_area_frac,
    suppress_overlaps,
    static_suppression,
    preprocess,
    night_preprocess,
    night_model,
    night_threshold,
    verify,
);

/// `models`' entry named `name` (spelled as the registry does).
fn entry<'a>(models: &'a [ModelConfig], name: &str) -> Option<&'a ModelConfig> {
    let key = normalize_name(name);
    models.iter().find(|m| m.key() == key)
}

fn entry_mut<'a>(models: &'a mut [ModelConfig], name: &str) -> Option<&'a mut ModelConfig> {
    let key = normalize_name(name);
    models.iter_mut().find(|m| m.key() == key)
}

/// The model serving `/v1/vision/detection` now (the name of the entry), if any.
pub fn current_default(c: &Config) -> Option<String> {
    c.effective_default_index()
        .and_then(|i| c.models.get(i))
        .map(ModelConfig::effective_name)
}

/// The classes a model reports: `classes` narrowed by its own `object_filter`, else `global`.
/// An empty filter keeps every class.
pub fn reported(classes: &[String], own: Option<&[String]>, global: &[String]) -> Vec<String> {
    let filter = own.unwrap_or(global);
    if filter.is_empty() {
        return classes.to_vec();
    }
    classes
        .iter()
        .filter(|c| filter.iter().any(|f| f.eq_ignore_ascii_case(c)))
        .cloned()
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Switching and reverting
// ---------------------------------------------------------------------------------------------

/// How a switch runs. The new model's entry must already be in the config and enabled
/// (`crate::server` adds it through the trained-model code).
#[derive(Debug, Clone, Default)]
pub struct SwitchOptions {
    /// The current default, read before the new model was added or enabled.
    pub from: Option<String>,
    /// The new model's entry before it was added or enabled; None = as it stands.
    pub before: Option<ModelConfig>,
    /// Copy the settings of `from` ([`copy_settings`]).
    pub copy: bool,
    /// The new model's classes.
    pub classes: Vec<String>,
    /// A suggested threshold the owner accepted ([`Suggestion`]).
    pub threshold: Option<Accepted>,
    /// The time of the switch (RFC 3339).
    pub at: String,
}

/// A threshold to write: `device`'s confidence profile, else the model's own threshold.
#[derive(Debug, Clone, PartialEq)]
pub struct Accepted {
    pub threshold: f32,
    pub device: Option<String>,
}

impl From<&Suggestion> for Accepted {
    fn from(s: &Suggestion) -> Self {
        Self {
            threshold: s.threshold,
            device: s.device.clone(),
        }
    }
}

/// What [`apply_switch`] did.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SwitchOutcome {
    /// The new model was the default already (only an accepted threshold was written).
    pub already_default: bool,
    pub from: Option<String>,
    /// Labels of the settings of the new model that changed.
    pub changed: Vec<String>,
    pub copy: CopyReport,
}

impl SwitchOutcome {
    /// One sentence for the page.
    pub fn message(&self, name: &str) -> String {
        if self.already_default {
            return if self.changed.is_empty() {
                format!("{name} is the default model already; nothing changed.")
            } else {
                format!("{name} stays the default model; its threshold was saved.")
            };
        }
        let mut s = format!("{name} is now the default model.");
        if let Some(from) = &self.from {
            s.push_str(&format!(" {from} stays loaded; Revert goes back to it."));
        }
        if !self.copy.copied.is_empty() {
            let list: Vec<String> = self
                .copy
                .copied
                .iter()
                .map(|c| format!("{} {}", c.label.to_lowercase(), c.value))
                .collect();
            s.push_str(&format!(" Copied: {}.", list.join("; ")));
        }
        s
    }
}

fn write_threshold(c: &mut Config, name: &str, a: &Accepted) -> Result<()> {
    match &a.device {
        Some(d) => {
            crate::config_form::apply_device_thresholds(
                c,
                &[(name.to_string(), d.clone(), Some(a.threshold))],
            )?;
        }
        None => {
            if let Some(m) = entry_mut(&mut c.models, name) {
                m.confidence_threshold = Some(crate::config::round_threshold(a.threshold));
            }
        }
    }
    Ok(())
}

/// Make `name` the default model and write the [`PreviousDefault`] record (see the module docs).
/// Switching to the model that is the default already writes no record, only `opts.threshold`:
/// Revert keeps meaning the last real switch.
pub fn apply_switch(c: &mut Config, name: &str, opts: SwitchOptions) -> Result<SwitchOutcome> {
    let before = opts
        .before
        .clone()
        .or_else(|| entry(&c.models, name).cloned())
        .ok_or_else(|| anyhow!("no configured model named {name}"))?;
    if opts.from.as_deref().is_some_and(|f| same_name(f, name)) {
        if let Some(a) = &opts.threshold {
            write_threshold(c, name, a)?;
        }
        let changed = entry(&c.models, name)
            .map(|m| changed_fields(&before, m))
            .unwrap_or_default();
        return Ok(SwitchOutcome {
            already_default: true,
            from: opts.from,
            changed: changed.iter().map(|f| field_label(f)).collect(),
            copy: CopyReport::default(),
        });
    }
    let raw = c.default_model.clone();
    let mut copy = CopyReport::default();
    if opts.copy
        && let Some(from) = opts
            .from
            .as_deref()
            .and_then(|f| entry(&c.models, f))
            .cloned()
    {
        let models = c.models.clone();
        let target = entry_mut(&mut c.models, name)
            .ok_or_else(|| anyhow!("no configured model named {name}"))?;
        copy = copy_settings(&from, target, &opts.classes, &models);
    }
    if let Some(a) = &opts.threshold {
        write_threshold(c, name, a)?;
    }
    let after = entry(&c.models, name)
        .ok_or_else(|| anyhow!("no configured model named {name}"))?
        .clone();
    let changed = changed_fields(&before, &after);
    c.default_model = Some(after.effective_name());
    let labels = changed.iter().map(|f| field_label(f)).collect();
    if let Some(from) = &opts.from {
        c.previous_default = Some(PreviousDefault {
            model: from.clone(),
            default_model: raw,
            switched_to: after.effective_name(),
            settings: (!changed.is_empty()).then_some(before),
            changed,
            at: opts.at,
        });
    }
    Ok(SwitchOutcome {
        already_default: false,
        from: opts.from,
        changed: labels,
        copy,
    })
}

fn changed_fields(a: &ModelConfig, b: &ModelConfig) -> Vec<String> {
    SWITCH_FIELDS
        .iter()
        .filter(|f| field_differs(a, b, f))
        .map(|f| (*f).to_string())
        .collect()
}

/// Why a Revert cannot run, for a record that still applies.
fn revert_blocked(c: &Config, p: &PreviousDefault) -> Option<String> {
    entry(&c.models, &p.model).is_none().then(|| {
        format!(
            "{} is no longer in the config, so there is no model to go back to. Add it again \
             (Config page, Add a model by path), or forget this record.",
            p.model
        )
    })
}

/// Whether `p` still describes the default: a default changed by hand since makes it stale.
fn applies(c: &Config, p: &PreviousDefault) -> bool {
    current_default(c).is_some_and(|d| same_name(&d, &p.switched_to))
}

/// What the page shows about a [`PreviousDefault`] record.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RevertView {
    /// The model a Revert goes back to.
    pub to: String,
    /// The default now.
    pub from: String,
    /// The day of the switch (or empty).
    pub at: String,
    /// Labels of the settings a Revert restores.
    pub restores: String,
    /// Why it cannot run; the page offers to forget the record instead.
    pub blocked: Option<String>,
}

/// The day of the RFC 3339 `at` in `zone`; the first 10 characters when it is not one.
fn switch_day(zone: crate::clock::Zone, at: &str) -> String {
    chrono::DateTime::parse_from_rfc3339(at)
        .map_or_else(|_| at.chars().take(10).collect(), |t| zone.display_date(t))
}

/// The view of `c`'s record; None without one or when it is stale.
pub fn revert_view(c: &Config) -> Option<RevertView> {
    revert_view_in(crate::clock::zone(), c)
}

/// [`revert_view`] with the switch's day in `zone`.
pub fn revert_view_in(zone: crate::clock::Zone, c: &Config) -> Option<RevertView> {
    let p = c.previous_default.as_ref().filter(|p| applies(c, p))?;
    Some(RevertView {
        to: p.model.clone(),
        from: p.switched_to.clone(),
        at: switch_day(zone, &p.at),
        restores: p
            .changed
            .iter()
            .map(|f| field_label(f))
            .collect::<Vec<_>>()
            .join(", "),
        blocked: revert_blocked(c, p),
    })
}

/// What [`revert`] did.
#[derive(Debug, Clone, PartialEq)]
pub struct RevertOutcome {
    pub to: String,
    pub from: String,
    /// Labels of the settings restored.
    pub restored: Vec<String>,
}

impl RevertOutcome {
    pub fn message(&self) -> String {
        let mut s = format!(
            "Back to {} as the default model. Revert again to return to {}.",
            self.to, self.from
        );
        if !self.restored.is_empty() {
            s.push_str(&format!(" Restored: {}.", self.restored.join(", ")));
        }
        s
    }
}

/// Undo the last switch: `default_model` and the fields the switch changed go back, a setting
/// the switch did not touch stays as it is now. The record becomes its opposite (the values
/// replaced here and the other model), so reverting twice ends where it began. Refused, with
/// `c` unchanged, when the model to go back to is gone or the default changed by hand since.
pub fn revert(c: &mut Config, at: &str) -> Result<RevertOutcome> {
    let p = c
        .previous_default
        .clone()
        .ok_or_else(|| anyhow!("no default switch is recorded, so there is nothing to revert"))?;
    if !applies(c, &p) {
        bail!(
            "the default model is now {}, not {}: it was changed after the switch, so going back \
             to {} would undo that change too. Choose the default on the Config page (Models)",
            current_default(c).unwrap_or_else(|| "none".to_string()),
            p.switched_to,
            p.model
        );
    }
    if let Some(why) = revert_blocked(c, &p) {
        bail!("{why}");
    }
    let mut n = c.clone();
    let raw = n.default_model.clone();
    let mut settings = p.settings.clone();
    if let Some(saved) = &mut settings {
        // Gone since the switch: nothing to restore on it, and nothing to give back later.
        match entry_mut(&mut n.models, &saved.effective_name()) {
            Some(live) => {
                for f in &p.changed {
                    swap_field(live, saved, f);
                }
            }
            None => settings = None,
        }
    }
    let changed = if settings.is_some() {
        p.changed.clone()
    } else {
        Vec::new()
    };
    n.default_model = p.default_model.clone();
    if !current_default(&n).is_some_and(|d| same_name(&d, &p.model)) {
        n.default_model = Some(p.model.clone());
    }
    if !current_default(&n).is_some_and(|d| same_name(&d, &p.model)) {
        bail!(
            "{} is not enabled, so it cannot serve as the default model. Tick Load for it on the \
             Models card (Config page), then revert",
            p.model
        );
    }
    let restored = changed.iter().map(|f| field_label(f)).collect();
    n.previous_default = Some(PreviousDefault {
        model: p.switched_to.clone(),
        default_model: raw,
        switched_to: p.model.clone(),
        changed,
        settings,
        at: at.to_string(),
    });
    *c = n;
    Ok(RevertOutcome {
        to: p.model,
        from: p.switched_to,
        restored,
    })
}

// ---------------------------------------------------------------------------------------------
// The verifier
// ---------------------------------------------------------------------------------------------

/// The verifier `target` uses now: its own, else the global one (an enabled one only).
pub fn current_verifier(c: &Config, target: &ModelConfig) -> Option<String> {
    target
        .verify
        .as_ref()
        .or(c.verify.as_ref())
        .filter(|v| v.enabled && !v.model.trim().is_empty())
        .map(|v| v.model.clone())
}

/// Refuse to replace `target`'s verifier by `new` unless `confirmed` names the one replaced, so
/// a page opened before someone changed it cannot confirm something else.
pub fn check_verifier(
    c: &Config,
    target: &ModelConfig,
    new: &str,
    confirmed: Option<&str>,
) -> Result<()> {
    let Some(existing) = current_verifier(c, target).filter(|v| !same_name(v, new)) else {
        return Ok(());
    };
    if confirmed.is_some_and(|x| same_name(x, &existing)) {
        return Ok(());
    }
    bail!(
        "{existing} already verifies {}, and a model has one verifier. To replace it (and its \
         verifier settings), press Apply again and confirm; to keep it, choose another model",
        target.effective_name()
    )
}

/// `{model name: verifier}` of every model with one (the page's confirm names it).
pub fn verifiers(c: &Config) -> BTreeMap<String, String> {
    c.models
        .iter()
        .filter_map(|m| Some((m.effective_name(), current_verifier(c, m)?)))
        .collect()
}

#[cfg(test)]
mod tests;
