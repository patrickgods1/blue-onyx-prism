//! The image sets models can be compared on: every dataset of the saved results, every list of
//! datasets a model ran as a whole, and the held-out frames of a set that carries a `split:val`
//! tag. Each set knows its exact images, so "the same images" means the same files, and
//! [`default_set`] picks the one to open with.

use super::super::images::SetKind;
use crate::benchmark::report::{BenchmarkResults, ImageInfo, ImageSetInfo};
use serde::Serialize;

/// The tag of an export's held-out frames (`split:train` are the others).
pub const HELD_OUT_TAG: &str = "split:val";
/// The name prefix of a training run's held-out set (`training::bench::datasets`).
const HELD_OUT_PREFIX: &str = "heldout-";

/// What a set is, for the owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SetRole {
    /// Own frames kept out of training.
    HeldOut,
    /// Own frames.
    OwnCamera,
    /// Public images.
    Public,
}

impl SetRole {
    pub fn what(self) -> &'static str {
        match self {
            SetRole::HeldOut => "Your own frames, kept out of training",
            SetRole::OwnCamera => "Your own camera frames",
            SetRole::Public => "Public images",
        }
    }

    /// The word for its pictures.
    pub fn unit(self) -> &'static str {
        match self {
            SetRole::Public => "images",
            SetRole::HeldOut | SetRole::OwnCamera => "frames",
        }
    }
}

/// One scored image of a set.
#[derive(Debug, Clone, Copy)]
pub struct SetImage<'a> {
    pub set: &'a ImageSetInfo,
    pub info: &'a ImageInfo,
}

/// A set of images to compare on.
#[derive(Debug, Clone)]
pub struct CompareSet<'a> {
    /// `<dataset>`, `<dataset>+<dataset>` or `<dataset>#split:val`.
    pub id: String,
    pub title: String,
    pub role: SetRole,
    /// Its datasets, as the run form names them.
    pub datasets: Vec<&'a ImageSetInfo>,
    /// The images with labels, in dataset order.
    pub images: Vec<SetImage<'a>>,
}

fn scored<'a>(set: &'a ImageSetInfo, tag: Option<&str>) -> Vec<SetImage<'a>> {
    set.images
        .iter()
        .filter(|i| i.objects.is_some())
        .filter(|i| tag.is_none_or(|t| i.tags.iter().any(|x| x == t)))
        .map(|info| SetImage { set, info })
        .collect()
}

fn role_of(set: &ImageSetInfo) -> SetRole {
    if set.id.starts_with(HELD_OUT_PREFIX) {
        SetRole::HeldOut
    } else if set.kind == SetKind::Dir {
        SetRole::OwnCamera
    } else {
        SetRole::Public
    }
}

fn title_of(set: &ImageSetInfo) -> String {
    if set.title.is_empty() {
        set.id.clone()
    } else {
        set.title.clone()
    }
}

/// Every set of `results` with labelled images: each dataset, its held-out frames, and each list
/// of several datasets a model ran.
pub fn compare_sets(results: &BenchmarkResults) -> Vec<CompareSet<'_>> {
    let mut out: Vec<CompareSet<'_>> = Vec::new();
    for set in &results.image_sets {
        let images = scored(set, None);
        if images.is_empty() {
            continue;
        }
        let role = role_of(set);
        let held = scored(set, Some(HELD_OUT_TAG));
        if !held.is_empty() && held.len() < images.len() {
            out.push(CompareSet {
                id: format!("{}#{HELD_OUT_TAG}", set.id),
                title: format!("Held-out frames of {}", title_of(set)),
                role: SetRole::HeldOut,
                datasets: vec![set],
                images: held,
            });
        }
        out.push(CompareSet {
            id: set.id.clone(),
            title: title_of(set),
            role,
            datasets: vec![set],
            images,
        });
    }
    for m in &results.models {
        if m.datasets.len() < 2 {
            continue;
        }
        let mut ids: Vec<&String> = m.datasets.iter().collect();
        ids.sort();
        ids.dedup();
        let id = ids.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("+");
        if out.iter().any(|s| s.id == id) {
            continue;
        }
        let sets: Vec<&ImageSetInfo> = ids
            .iter()
            .filter_map(|i| results.image_sets.iter().find(|s| s.id == **i))
            .collect();
        if sets.len() != ids.len() {
            continue; // a dataset of the list is no longer recorded
        }
        let images: Vec<SetImage<'_>> = sets.iter().flat_map(|s| scored(s, None)).collect();
        if images.is_empty() {
            continue;
        }
        out.push(CompareSet {
            title: sets
                .iter()
                .map(|s| title_of(s))
                .collect::<Vec<_>>()
                .join(" + "),
            role: if sets.iter().all(|s| role_of(s) == SetRole::Public) {
                SetRole::Public
            } else {
                SetRole::OwnCamera
            },
            id,
            datasets: sets,
            images,
        });
    }
    out
}

/// What [`default_set`] weighs of a set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub id: String,
    /// Models scored on it.
    pub models: usize,
    pub role: SetRole,
    /// Models scored on it that trained on none of its frames.
    pub fair_models: usize,
    pub images: usize,
    /// It is "Your cameras" ([`crate::benchmark::cameras::ID`]), all of it: the headline set.
    pub cameras: bool,
}

/// The order of [`default_set`], larger first.
pub fn rank(c: &Candidate) -> (usize, usize, bool, u8, usize) {
    let role = match c.role {
        SetRole::HeldOut => 2,
        SetRole::OwnCamera => 1,
        SetRole::Public => 0,
    };
    (c.models, c.fair_models, c.cameras, role, c.images)
}

/// The set to open with: the one the most models share; among those, the one where the most
/// models are judged fairly, "Your cameras", held-out frames, then own frames, then the most
/// images. None when no model is scored on any set.
pub fn default_set(candidates: &[Candidate]) -> Option<&str> {
    candidates
        .iter()
        .filter(|c| c.models > 0)
        // The first of equals: `max_by_key` would answer the last.
        .rev()
        .max_by_key(|c| rank(c))
        .map(|c| c.id.as_str())
}

#[cfg(test)]
mod tests;
