//! The fingerprint of the labels a model was scored on ([`super::report::ModelResult::label_prints`]):
//! equal for equal images with equal labels, so History and the Trained models tab can tell a better
//! model from corrected labels.
//!
//! It covers the images with labels (their names and boxes: class, position, ignore, crowd) and the
//! classes the set scores, in no order that matters. An image counts without the `s<N>-` prefix of a
//! training run's copy (`N` is only the place of its export in that run's list). Sets labelled by a
//! reference model have none: those labels differ a little at every run.

use super::images::{ImageSet, SetImage};
use super::metrics::GtBox;
use crate::training::dataset::names::split_source;
use std::collections::BTreeMap;

/// Hex digits kept of the SHA-256.
const DIGITS: usize = 16;

fn hash(value: &impl serde::Serialize) -> String {
    let bytes = serde_json::to_vec(value).unwrap_or_default();
    let mut hex = crate::resources::manager::sha256_hex(&bytes);
    hex.truncate(DIGITS);
    hex
}

/// The fingerprint of `images` of `set`; None for a set without ground truth of its own or when none
/// of the images is labelled.
pub(super) fn of<'a>(
    set: &ImageSet,
    images: impl IntoIterator<Item = &'a SetImage>,
) -> Option<String> {
    if !set.ground_truth.is_real() {
        return None;
    }
    // JSON, so no name or class can read as another list. A float is its shortest decimal form.
    let box_text = |b: &GtBox| {
        serde_json::to_string(&(&b.label, b.bbox, b.ignore, b.crowd)).unwrap_or_default()
    };
    let mut labelled: Vec<(&str, Vec<String>)> = images
        .into_iter()
        .filter_map(|i| {
            let mut boxes: Vec<String> = i.gt.as_ref()?.iter().map(box_text).collect();
            boxes.sort_unstable();
            Some((
                split_source(&i.file).map_or(i.file.as_str(), |s| s.1),
                boxes,
            ))
        })
        .collect();
    if labelled.is_empty() {
        return None;
    }
    // By name, then boxes: images of two exports can share a name once the prefix is off.
    labelled.sort_unstable();
    let mut scored = set.scored_labels.clone();
    if let Some(s) = &mut scored {
        s.sort_unstable();
    }
    Some(hash(&("v1", scored, labelled)))
}

/// Dataset id -> [`of`] every image, for the `sets` that have one.
pub(super) fn of_sets(sets: &[ImageSet]) -> BTreeMap<String, String> {
    sets.iter()
        .filter_map(|s| Some((s.id.clone(), of(s, &s.images)?)))
        .collect()
}

/// The fingerprint of a result whose devices are scored on two states of the labels: like that of
/// no run, so nothing is taken for scored on the same labels.
pub(super) fn mixed(old: &str, new: &str) -> String {
    hash(&("mixed", old, new))
}

#[cfg(test)]
mod tests;
