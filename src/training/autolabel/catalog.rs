//! The class catalog behind the Review tab's class picker (`GET /v1/review/class-catalog`):
//! every class name worth offering (the review list `collect.classes`, the auto-labeler's
//! default phrases, its vehicle and animal names, the 80 COCO classes RF-DETR knows, and the
//! classes of every configured model), each with its category, its prompt phrases, whether
//! RF-DETR can propose it ([`coco_class`], the Rust twin of `scripts/autolabel.py`'s
//! `coco_class`) and which models emit it; plus [`relevant_classes`], the review classes the
//! enabled models actually report (their object filters applied). Pure apart from
//! [`model_classes`] and [`ClassCatalog::for_config`], which read the models' class files.

use super::{ANIMALS, Category, DEFAULT_SYNONYMS, VEHICLES, synonyms};
use crate::config::Config;
pub use crate::model::coco::{COCO_ALIASES, COCO_NAMES, coco_class, same_class};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// A configured model's classes, as the catalog answers them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelClasses {
    /// The model's effective name.
    pub name: String,
    pub enabled: bool,
    /// Its class names in head order (empty when they could not be read).
    pub classes: Vec<String>,
    /// The model's own `object_filter`: None = the global one, empty = every class.
    pub object_filter: Option<Vec<String>>,
    /// Why its class names could not be read.
    pub error: Option<String>,
}

/// The classes of every configured model (disabled ones too), read from their class files
/// (`classes`, else `<model>.yaml`, else COCO-80, like the registry). A model whose file and
/// class file are both missing gets an error instead of COCO-80 (its names are not known
/// until it is downloaded).
pub fn model_classes(config: &Config) -> Vec<ModelClasses> {
    config
        .models
        .iter()
        .map(|m| {
            let path = config.data_path(&m.path);
            let classes_path = m.classes.as_deref().map(|c| config.data_path(c));
            let res = if classes_path.is_none()
                && !path.is_file()
                && !path.with_extension("yaml").is_file()
            {
                Err(format!(
                    "{} is not there yet (not downloaded or exported); its classes are known \
                     once it is",
                    path.display()
                ))
            } else {
                crate::model::classes::resolve_class_names(&path, classes_path.as_deref())
                    .map_err(|e| format!("{e:#}"))
            };
            let (classes, error) = match res {
                Ok(c) => (c, None),
                Err(e) => (Vec::new(), Some(e)),
            };
            ModelClasses {
                name: m.effective_name(),
                enabled: m.enabled,
                classes,
                object_filter: m.object_filter.clone(),
                error,
            }
        })
        .collect()
}

fn contains_ci(list: &[String], name: &str) -> bool {
    list.iter().any(|x| x.eq_ignore_ascii_case(name))
}

fn contains_same(list: &[String], name: &str) -> bool {
    list.iter().any(|x| same_class(x, name))
}

/// The review classes the enabled models report: per enabled model its effective filter (its
/// own `object_filter`, else `global_filter`; empty = every class of the model) limited to the
/// model's classes (a filter name the model does not have never matches; with unreadable class
/// names the filter is taken as is), united over the models, then intersected with
/// `review_classes` (case-insensitive), in `review_classes` order and spelling.
pub fn relevant_classes(
    review_classes: &[String],
    global_filter: &[String],
    models: &[ModelClasses],
) -> Vec<String> {
    let mut emitted: Vec<String> = Vec::new();
    for m in models.iter().filter(|m| m.enabled) {
        let filter = m.object_filter.as_deref().unwrap_or(global_filter);
        if filter.is_empty() {
            emitted.extend(m.classes.iter().cloned());
        } else if m.error.is_some() && m.classes.is_empty() {
            emitted.extend(filter.iter().cloned());
        } else {
            emitted.extend(
                filter
                    .iter()
                    .filter(|f| contains_ci(&m.classes, f))
                    .cloned(),
            );
        }
    }
    review_classes
        .iter()
        .filter(|c| contains_same(&emitted, c))
        .cloned()
        .collect()
}

/// One class of the catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CatalogEntry {
    pub name: String,
    pub category: Category,
    /// In `collect.classes`.
    pub in_list: bool,
    /// In `collect.hidden_classes` (kept, hidden from the Review pickers).
    pub hidden: bool,
    /// RF-DETR L (COCO) can propose it; otherwise MM-Grounding-DINO alone, always `review`.
    pub coco: bool,
    /// Configured models that have this class.
    pub models: Vec<String>,
    /// MM-Grounding-DINO prompt phrases ([`synonyms`]).
    pub phrases: Vec<String>,
}

fn category_rank(c: Category) -> u8 {
    match c {
        Category::Person => 0,
        Category::Vehicle => 1,
        Category::Animal => 2,
        Category::Object => 3,
    }
}

/// The catalog entries: every name of `review_classes`, `hidden`, the default phrase keys,
/// [`VEHICLES`], [`ANIMALS`], [`COCO_NAMES`] and the models' classes, once each
/// (case-insensitive; the first spelling wins, `review_classes` first). Order: `review_classes`
/// as listed, then the rest by category (person, vehicle, animal, object), alphabetical
/// (case-insensitive) within.
pub fn class_catalog(
    review_classes: &[String],
    hidden: &[String],
    overrides: &BTreeMap<String, Vec<String>>,
    models: &[ModelClasses],
) -> Vec<CatalogEntry> {
    let mut seen = BTreeSet::new();
    let mut names: Vec<String> = Vec::new();
    let mut add = |names: &mut Vec<String>, n: &str| {
        let n = n.trim();
        // Alias spellings of one COCO class (`pottedplant`, `potted plant`) are one entry.
        let key = coco_class(n).map_or_else(|| n.to_lowercase(), str::to_string);
        if !n.is_empty() && seen.insert(key) {
            names.push(n.to_string());
        }
    };
    for n in review_classes {
        add(&mut names, n);
    }
    let listed = names.len();
    for n in hidden {
        add(&mut names, n);
    }
    for n in DEFAULT_SYNONYMS
        .iter()
        .map(|(k, _)| *k)
        .chain(VEHICLES)
        .chain(ANIMALS)
        .chain(COCO_NAMES)
    {
        add(&mut names, n);
    }
    for m in models {
        for n in &m.classes {
            add(&mut names, n);
        }
    }
    if let Some(rest) = names.get_mut(listed..) {
        rest.sort_by(|a, b| {
            category_rank(Category::of(a))
                .cmp(&category_rank(Category::of(b)))
                .then_with(|| a.to_lowercase().cmp(&b.to_lowercase()))
                .then_with(|| a.cmp(b))
        });
    }
    let phrases = synonyms(&names, overrides);
    names
        .iter()
        .map(|n| CatalogEntry {
            name: n.clone(),
            category: Category::of(n),
            in_list: contains_ci(review_classes, n),
            hidden: contains_ci(hidden, n),
            coco: coco_class(n).is_some(),
            models: models
                .iter()
                .filter(|m| contains_same(&m.classes, n))
                .map(|m| m.name.clone())
                .collect(),
            phrases: phrases.get(n).cloned().unwrap_or_else(|| vec![n.clone()]),
        })
        .collect()
}

/// `GET /v1/review/class-catalog` (see docs/training/autolabel.md "Choosing classes").
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ClassCatalog {
    /// `collect.classes`, in order.
    pub classes: Vec<String>,
    /// `collect.hidden_classes`.
    pub hidden: Vec<String>,
    /// [`relevant_classes`].
    pub relevant: Vec<String>,
    /// The global `object_filter`.
    pub global_object_filter: Vec<String>,
    pub models: Vec<ModelClasses>,
    pub entries: Vec<CatalogEntry>,
}

impl ClassCatalog {
    /// From the parts (pure).
    pub fn build(config: &Config, models: Vec<ModelClasses>) -> Self {
        let c = &config.collect;
        Self {
            relevant: relevant_classes(&c.classes, &config.object_filter, &models),
            entries: class_catalog(
                &c.classes,
                &c.hidden_classes,
                &config.training.synonyms,
                &models,
            ),
            classes: c.classes.clone(),
            hidden: c.hidden_classes.clone(),
            global_object_filter: config.object_filter.clone(),
            models,
        }
    }

    /// Of `config`, reading the models' class files.
    pub fn for_config(config: &Config) -> Self {
        Self::build(config, model_classes(config))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
