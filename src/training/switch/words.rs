//! The settings of a model entry in words, one function per kind of value (filters, thresholds per label,
//! boxes, overlap rules, the verifier): what the switch's table (`diff`) and the report of the copied
//! settings (`copy`) both show.

use std::collections::BTreeMap;

pub(super) fn join(list: &[String]) -> String {
    list.join(", ")
}

/// A class list, shortened: the page's table stays readable with a COCO head.
pub(super) fn class_text(list: &[String]) -> String {
    const SHOWN: usize = 12;
    match list.len() {
        0 => "none".to_string(),
        n if n <= SHOWN => join(list),
        n => format!(
            "{} and {} more",
            list.iter()
                .take(SHOWN)
                .cloned()
                .collect::<Vec<_>>()
                .join(", "),
            n - SHOWN
        ),
    }
}

pub(super) fn filter_text(list: &[String]) -> String {
    if list.is_empty() {
        "every class of the model".to_string()
    } else {
        class_text(list)
    }
}

pub(super) fn map_text(m: &BTreeMap<String, f32>) -> String {
    if m.is_empty() {
        return "none".to_string();
    }
    m.iter()
        .map(|(k, v)| format!("{k} {v:.2}"))
        .collect::<Vec<_>>()
        .join(", ")
}

pub(super) fn aspect_text(a: Option<[f32; 2]>) -> String {
    a.map_or_else(
        || "off".to_string(),
        |[lo, hi]| format!("width/height {lo:.2} to {hi:.2}"),
    )
}

pub(super) fn area_text(a: Option<f32>) -> String {
    a.map_or_else(
        || "off".to_string(),
        |a| format!("{:.2}% of the image", a * 100.0),
    )
}

pub(super) fn overlap_text(rules: &[crate::model::filters::OverlapRule]) -> String {
    if rules.is_empty() {
        return "none".to_string();
    }
    rules
        .iter()
        .map(|r| {
            let night = if r.night_only { " (night)" } else { "" };
            format!("drop {} over {}{night}", r.drop, r.if_overlaps)
        })
        .collect::<Vec<_>>()
        .join(", ")
}

pub(super) fn static_text(s: &crate::static_memory::StaticSuppression) -> String {
    if !s.enabled {
        return "off".to_string();
    }
    format!(
        "on ({} after {} repeats within {} min)",
        if s.labels.is_empty() {
            "every label".to_string()
        } else {
            s.labels.join(", ")
        },
        s.hits,
        s.window_minutes
    )
}

pub(super) fn preprocess_text(p: Option<crate::model::enhance::Preprocess>) -> String {
    p.map_or_else(|| "none".to_string(), String::from)
}

pub(super) fn verify_text(v: Option<&crate::verify::VerifyConfig>) -> String {
    match v.filter(|v| v.enabled) {
        Some(v) => format!(
            "{} checks {}{}",
            v.model,
            if v.labels.is_empty() {
                "every label".to_string()
            } else {
                v.labels.join(", ")
            },
            if v.night_only { " at night" } else { "" }
        ),
        None => "off".to_string(),
    }
}
