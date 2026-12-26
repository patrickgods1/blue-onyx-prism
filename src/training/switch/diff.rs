//! What a switch changes ([`diff()`]): every compared setting in words, on either side and with the
//! settings copied, and the classes gained and lost.

use super::copy::{CopyReport, copy_settings};
use super::reported;
use super::words::{
    area_text, aspect_text, class_text, filter_text, map_text, overlap_text, preprocess_text,
    static_text, verify_text,
};
use crate::config::{Config, ModelConfig, ThresholdSource};
use crate::training::autolabel::catalog::same_class;
use serde::Serialize;
use std::collections::BTreeMap;

fn off_or(t: Option<f32>) -> String {
    t.map_or_else(|| "off".to_string(), |t| format!("{t:.2}"))
}

/// `global` with `own`'s entries over it (the merge the filters use).
fn merged(global: &BTreeMap<String, f32>, own: Option<&BTreeMap<String, f32>>) -> String {
    let mut m = global.clone();
    if let Some(own) = own {
        m.extend(own.iter().map(|(k, v)| (k.clone(), *v)));
    }
    map_text(&m)
}

/// The value of every compared setting of `m` as it would run (`(key, label, text)`): its own
/// setting, else the global one.
fn setting_texts(c: &Config, m: &ModelConfig, device: &str) -> Vec<(&'static str, String, String)> {
    let (t, source) = m.threshold_on(Some(device), c.confidence_threshold);
    let source = match source {
        ThresholdSource::Device(k) => format!("profile for {k}"),
        ThresholdSource::Model => "this model's own".to_string(),
        _ => "global default".to_string(),
    };
    let filter = m.object_filter.as_deref().unwrap_or(&c.object_filter);
    let row = |key: &'static str, label: &str, text: String| (key, label.to_string(), text);
    vec![
        row(
            "confidence_threshold",
            "Confidence threshold",
            format!("{t:.2} ({source})"),
        ),
        row("object_filter", "Object filter", filter_text(filter)),
        row(
            "night_model",
            "Night model",
            m.night_model.clone().unwrap_or_else(|| "none".to_string()),
        ),
        row(
            "night_threshold",
            "Night threshold (same model)",
            off_or(m.night_threshold),
        ),
        row(
            "night_confidence_threshold",
            "Night minimum confidence",
            off_or(
                m.night_confidence_threshold
                    .or(c.night_confidence_threshold),
            ),
        ),
        row(
            "label_thresholds",
            "Label thresholds",
            merged(&c.label_thresholds, m.label_thresholds.as_ref()),
        ),
        row(
            "night_label_thresholds",
            "Night label thresholds",
            merged(&c.night_label_thresholds, m.night_label_thresholds.as_ref()),
        ),
        row(
            "person_aspect",
            "Person aspect",
            aspect_text(m.person_aspect.or(c.person_aspect)),
        ),
        row(
            "min_box_area_frac",
            "Min box area",
            area_text(m.min_box_area_frac.or(c.min_box_area_frac)),
        ),
        row(
            "suppress_overlaps",
            "Overlap rules",
            overlap_text(
                m.suppress_overlaps
                    .as_deref()
                    .unwrap_or(&c.suppress_overlaps),
            ),
        ),
        row(
            "static_suppression",
            "Static-box suppression",
            static_text(
                m.static_suppression
                    .as_ref()
                    .unwrap_or(&c.static_suppression),
            ),
        ),
        row(
            "preprocess",
            "Image enhancement",
            preprocess_text(m.preprocess.or(c.preprocess)),
        ),
        row(
            "night_preprocess",
            "Night image enhancement",
            preprocess_text(m.night_preprocess.or(c.night_preprocess)),
        ),
        row(
            "verify",
            "Verifier",
            verify_text(m.verify.as_ref().or(c.verify.as_ref())),
        ),
    ]
}

/// One line of the diff: the setting now, on the new model as it stands, and on the new model
/// with the settings copied (the page's checkbox picks one).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DiffRow {
    pub key: String,
    pub label: String,
    pub current: String,
    pub new: String,
    pub with_copy: String,
}

/// The classes on either side of a switch.
#[derive(Debug, Clone, PartialEq, Default, Serialize)]
pub struct ClassDiff {
    pub current: String,
    pub new: String,
    /// Reported today, not after the switch: the loud part, Blue Iris may filter on labels.
    pub lost: Vec<String>,
    /// Reported only after the switch, on the new model as it stands.
    pub gained: Vec<String>,
    /// [`ClassDiff::gained`] with the settings copied (the copied filter narrows it).
    pub gained_with_copy: Vec<String>,
    /// Why the classes could not be compared.
    pub unknown: Option<String>,
}

/// What differs between the current default and the new model.
#[derive(Debug, Clone, PartialEq, Default, Serialize)]
pub struct SwitchDiff {
    pub current: String,
    pub new: String,
    pub rows: Vec<DiffRow>,
    pub classes: ClassDiff,
    pub copy: CopyReport,
}

/// One side of [`diff`].
#[derive(Debug, Clone, Copy)]
pub struct Side<'a> {
    /// The model's classes; empty = not known.
    pub classes: &'a [String],
    /// Why they are not known.
    pub unknown: Option<&'a str>,
    /// The device it runs on, or would.
    pub device: &'a str,
}

fn minus(a: &[String], b: &[String]) -> Vec<String> {
    a.iter()
        .filter(|x| !b.iter().any(|y| same_class(x, y)))
        .cloned()
        .collect()
}

/// The diff between the entries `current` and `new` of `c` (the model must be in `c`). `rows`
/// holds every compared setting with a difference in one of the two outcomes, and the threshold
/// always (the page's accepted suggestion lands in that row).
pub fn diff(
    c: &Config,
    current: &ModelConfig,
    new: &ModelConfig,
    cur_side: Side<'_>,
    new_side: Side<'_>,
) -> SwitchDiff {
    let mut copied = new.clone();
    let copy = copy_settings(current, &mut copied, new_side.classes, &c.models);
    let a = setting_texts(c, current, cur_side.device);
    let b = setting_texts(c, new, new_side.device);
    let d = setting_texts(c, &copied, new_side.device);
    let mut rows: Vec<DiffRow> = a
        .into_iter()
        .zip(b)
        .zip(d)
        .filter(|(((key, _, x), (_, _, y)), (_, _, z))| {
            *key == "confidence_threshold" || x != y || x != z
        })
        .map(
            |(((key, label, current), (_, _, new)), (_, _, with_copy))| DiffRow {
                key: key.to_string(),
                label,
                current,
                new,
                with_copy,
            },
        )
        .collect();
    if cur_side.device != new_side.device {
        rows.push(DiffRow {
            key: "device".to_string(),
            label: "Device".to_string(),
            current: cur_side.device.to_string(),
            new: new_side.device.to_string(),
            with_copy: new_side.device.to_string(),
        });
    }
    let side_reported = |side: Side<'_>, m: &ModelConfig| {
        reported(side.classes, m.object_filter.as_deref(), &c.object_filter)
    };
    let old = side_reported(cur_side, current);
    let now = side_reported(new_side, new);
    let then = side_reported(new_side, &copied);
    let known = !cur_side.classes.is_empty() && !new_side.classes.is_empty();
    let unknown = cur_side
        .unknown
        .or(new_side.unknown)
        .map(str::to_string)
        .or_else(|| (!known).then(|| "the class list of a model could not be read".to_string()));
    let classes = ClassDiff {
        current: class_text(&old),
        new: class_text(&now),
        lost: if known { minus(&old, &now) } else { vec![] },
        gained: if known { minus(&now, &old) } else { vec![] },
        gained_with_copy: if known { minus(&then, &old) } else { vec![] },
        unknown,
    };
    SwitchDiff {
        current: current.effective_name(),
        new: new.effective_name(),
        rows,
        classes,
        copy,
    }
}
