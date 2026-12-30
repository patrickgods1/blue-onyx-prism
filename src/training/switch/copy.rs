//! Copying the settings of the model that serves now onto the one that takes over ([`copy_settings`]):
//! what the new model can use, and what was left out and why ([`CopyReport`]).

use super::words::{
    area_text, aspect_text, filter_text, join, map_text, overlap_text, preprocess_text,
    static_text, verify_text,
};
use crate::config::ModelConfig;
use crate::model::name::same_model_name as same_name;
use crate::training::autolabel::catalog::same_class;
use serde::Serialize;
use std::collections::BTreeMap;

/// A setting that carried over, with the value it has now.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Copied {
    pub label: String,
    pub value: String,
}

/// A setting that did not carry over, and why.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NotCopied {
    pub label: String,
    pub why: String,
}

/// What [`copy_settings`] did.
#[derive(Debug, Clone, PartialEq, Default, Serialize)]
pub struct CopyReport {
    pub copied: Vec<Copied>,
    pub not_copied: Vec<NotCopied>,
}

impl CopyReport {
    fn yes(&mut self, label: &str, value: String) {
        self.copied.push(Copied {
            label: label.to_string(),
            value,
        });
    }

    fn no(&mut self, label: &str, why: impl Into<String>) {
        self.not_copied.push(NotCopied {
            label: label.to_string(),
            why: why.into(),
        });
    }
}

/// Whether the class list has `name`; an unknown list (empty) has everything.
fn has_class(classes: &[String], name: &str) -> bool {
    classes.is_empty() || classes.iter().any(|c| same_class(c, name))
}

/// `name` in the spelling of `classes` (a filter's `motorbike` on a `motorcycle` model).
fn spelled(classes: &[String], name: &str) -> String {
    classes
        .iter()
        .find(|c| same_class(c, name))
        .cloned()
        .unwrap_or_else(|| name.to_string())
}

/// The part of a per-label map the model can use: (kept, dropped labels).
fn narrow_map(
    map: &BTreeMap<String, f32>,
    classes: &[String],
) -> (BTreeMap<String, f32>, Vec<String>) {
    let mut kept = BTreeMap::new();
    let mut dropped = Vec::new();
    for (k, v) in map {
        if has_class(classes, k) {
            kept.insert(spelled(classes, k), *v);
        } else {
            dropped.push(k.clone());
        }
    }
    (kept, dropped)
}

/// Copy `from`'s behaviour settings onto `to`, the entry of the model that takes over, limited to
/// what still makes sense for it. `classes` are `to`'s classes (empty = unknown, nothing is
/// narrowed); `models` the configured entries. Settings `from` does not set leave `to` as it is.
pub fn copy_settings(
    from: &ModelConfig,
    to: &mut ModelConfig,
    classes: &[String],
    models: &[ModelConfig],
) -> CopyReport {
    let mut r = CopyReport::default();
    let source = from.effective_name();
    let name = to.effective_name();
    r.no(
        "Classes",
        "they belong to the model: it reports what it was trained on",
    );
    r.no(
        "Device",
        "it stays where this model runs; the machine may suit it differently",
    );
    if !from.device_thresholds.is_empty() {
        r.no(
            "Threshold per device",
            format!("measured for {source}, not for this model; use the suggestion instead"),
        );
    }
    if let Some(t) = from.confidence_threshold {
        to.confidence_threshold = Some(t);
        r.yes("Confidence threshold", format!("{t:.2}"));
    }
    if let Some(f) = &from.object_filter {
        let (kept, dropped): (Vec<&String>, Vec<&String>) =
            f.iter().partition(|l| has_class(classes, l));
        if kept.is_empty() && !f.is_empty() {
            r.no(
                "Object filter",
                format!("it names none of this model's classes ({})", join(f)),
            );
        } else {
            let list: Vec<String> = kept.iter().map(|l| spelled(classes, l)).collect();
            r.yes("Object filter", filter_text(&list));
            to.object_filter = Some(list);
            if !dropped.is_empty() {
                r.no(
                    "Object filter entries",
                    format!(
                        "this model has no such class: {}",
                        dropped
                            .iter()
                            .map(|s| s.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                );
            }
        }
    }
    if let Some(n) = &from.night_model {
        let used_by = models.iter().find(|m| {
            m.night_model
                .as_deref()
                .is_some_and(|x| same_name(x, &name))
        });
        if same_name(n, &name) {
            r.no("Night model", "that is this model itself");
        } else if let Some(u) = used_by {
            r.no(
                "Night model",
                format!(
                    "{} uses this model as its night model, and night models do not chain",
                    u.effective_name()
                ),
            );
        } else {
            to.night_model = Some(n.clone());
            r.yes("Night model", n.clone());
        }
    }
    if let Some(t) = from.night_threshold {
        to.night_threshold = Some(t);
        r.yes("Night threshold (same model)", format!("{t:.2}"));
    }
    if let Some(t) = from.night_confidence_threshold {
        to.night_confidence_threshold = Some(t);
        r.yes("Night minimum confidence", format!("{t:.2}"));
    }
    let maps = [
        ("Label thresholds", &from.label_thresholds, 0),
        ("Night label thresholds", &from.night_label_thresholds, 1),
    ];
    for (label, map, which) in maps {
        let Some(map) = map else { continue };
        let (kept, dropped) = narrow_map(map, classes);
        if !dropped.is_empty() {
            r.no(
                label,
                format!("this model has no such class: {}", dropped.join(", ")),
            );
        }
        if !kept.is_empty() {
            r.yes(label, map_text(&kept));
            let slot = if which == 0 {
                &mut to.label_thresholds
            } else {
                &mut to.night_label_thresholds
            };
            *slot = Some(kept);
        }
    }
    if let Some(a) = from.person_aspect {
        if has_class(classes, "person") {
            to.person_aspect = Some(a);
            r.yes("Person aspect", aspect_text(Some(a)));
        } else {
            r.no("Person aspect", "this model has no person class");
        }
    }
    if let Some(a) = from.min_box_area_frac {
        to.min_box_area_frac = Some(a);
        r.yes("Min box area", area_text(Some(a)));
    }
    if let Some(rules) = &from.suppress_overlaps {
        let (kept, dropped): (Vec<_>, Vec<_>) = rules
            .iter()
            .cloned()
            .partition(|o| has_class(classes, &o.drop) && has_class(classes, &o.if_overlaps));
        if !dropped.is_empty() {
            r.no(
                "Overlap rules",
                format!("{} name a class this model does not have", dropped.len()),
            );
        }
        if !kept.is_empty() || rules.is_empty() {
            r.yes("Overlap rules", overlap_text(&kept));
            to.suppress_overlaps = Some(kept);
        }
    }
    if let Some(s) = &from.static_suppression {
        to.static_suppression = Some(s.clone());
        r.yes("Static-box suppression", static_text(s));
    }
    if let Some(p) = from.preprocess {
        to.preprocess = Some(p);
        r.yes("Image enhancement", preprocess_text(Some(p)));
    }
    if let Some(p) = from.night_preprocess {
        to.night_preprocess = Some(p);
        r.yes("Night image enhancement", preprocess_text(Some(p)));
    }
    if let Some(v) = &from.verify {
        let some_label = v.labels.is_empty() || v.labels.iter().any(|l| has_class(classes, l));
        if v.enabled && same_name(&v.model, &name) {
            r.no("Verifier", "that is this model itself");
        } else if !some_label {
            r.no(
                "Verifier",
                format!(
                    "it checks {}, which this model does not report",
                    v.labels.join(", ")
                ),
            );
        } else {
            to.verify = Some(v.clone());
            r.yes("Verifier", verify_text(Some(v)));
        }
    }
    r
}
