//! Cross-validated confidence picks: how well the pick procedure does on frames it did not see.
//!
//! Groups are each image's camera day on every set whose images name one ("Your cameras",
//! held-out and exported sets), else the image itself (built-in sets are independent photos):
//! [`crate::benchmark::report::ImageInfo::group_key`]. [`folds`] assigns them to
//! K = min([`MAX_FOLDS`], groups) folds, stable and balanced: groups sorted by the SHA-256 of
//! their id, dealt round-robin (fold sizes differ by at most one group; the same groups always
//! land in the same folds, whatever order they come in). For each fold the confidence is picked
//! ([`super::pick::pick`]) on the other folds
//! and that fold is counted at it; the images' counts at their fold's pick, pooled, are the
//! out-of-fold figures ([`Cv::oof`]). The suggested confidence is the pick on every frame
//! ([`Cv::all`]): cross-validation measures the procedure, the suggestion uses all the data.
//!
//! A fold whose other folds cannot be picked on (no objects there, or no frame without one for an
//! objective that needs them: [`Cv::missing`]) is counted at the pick on every frame instead
//! ([`Cv::borrowed`]; the assessment then flags the figures low confidence, partly in-sample);
//! with fewer than two groups there is no cross-validation at all and the out-of-fold figures are
//! the in-sample ones.

use super::pick::{GridPick, lacks, pick};
use super::tally::{At, ImageTally};
use crate::benchmark::threshold::Objective;
use sha2::{Digest, Sha256};
use std::collections::HashMap;

/// Folds at most.
pub const MAX_FOLDS: usize = 5;

/// The fold of each of `groups` (distinct ids) and K (see the module docs).
pub fn folds(groups: &[String]) -> (usize, Vec<usize>) {
    let k = groups.len().min(MAX_FOLDS);
    if k == 0 {
        return (0, Vec::new());
    }
    let mut order: Vec<(Vec<u8>, usize)> = groups
        .iter()
        .enumerate()
        .map(|(i, g)| (Sha256::digest(g.as_bytes()).to_vec(), i))
        .collect();
    // Ties (two equal ids) by input position, so the order is total.
    order.sort();
    let mut fold = vec![0; groups.len()];
    for (pos, (_, i)) in order.iter().enumerate() {
        if let Some(f) = fold.get_mut(*i) {
            *f = pos % k;
        }
    }
    (k, fold)
}

/// The groups of a set of images: distinct ids in first-seen order, and each image's group.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Groups {
    pub ids: Vec<String>,
    /// Per image: its index in `ids`.
    pub of_image: Vec<usize>,
}

impl Groups {
    /// From each image's group id.
    pub fn new<'a>(ids: impl IntoIterator<Item = &'a str>) -> Self {
        let mut index: HashMap<&str, usize> = HashMap::new();
        let mut out = Self::default();
        for id in ids {
            let next = out.ids.len();
            let g = *index.entry(id).or_insert(next);
            if g == next {
                out.ids.push(id.to_string());
            }
            out.of_image.push(g);
        }
        out
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// A cross-validation of one combo on one set (see the module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct Cv {
    pub k: usize,
    /// Per group: its fold.
    pub fold_of_group: Vec<usize>,
    /// Per fold: the grid index picked on the other folds.
    pub fold_pick: Vec<Option<GridPick>>,
    /// Per image: the grid index it was counted at (its fold's pick).
    pub image_index: Vec<Option<usize>>,
    /// The pick on every image: the suggestion.
    pub all: Option<GridPick>,
    /// Folds counted at the pick on every image (their other folds could not be picked on).
    pub borrowed: usize,
    /// What the other folds of those lacked, for a sentence ("no ..."; each once).
    pub missing: Vec<&'static str>,
    /// Per group: its images' counts at their fold's pick.
    pub oof: Vec<At>,
}

impl Cv {
    /// Cross-validated at all (two groups or more).
    pub fn validated(&self) -> bool {
        self.k >= 2
    }
}

/// Per group and grid value: the summed counts of its images.
pub fn group_sums(images: &[ImageTally], groups: &Groups, n: usize) -> Vec<Vec<At>> {
    let mut out = vec![vec![At::default(); n]; groups.len()];
    for (img, &g) in images.iter().zip(&groups.of_image) {
        if let Some(row) = out.get_mut(g) {
            for (k, a) in row.iter_mut().enumerate() {
                a.add_image(img, k, 1);
            }
        }
    }
    out
}

/// Per grid value: the counts of the groups `use_group(g)` selects.
fn points_on(sums: &[Vec<At>], n: usize, use_group: impl Fn(usize) -> bool) -> Vec<At> {
    let mut points = vec![At::default(); n];
    for (g, row) in sums.iter().enumerate() {
        if use_group(g) {
            for (p, a) in points.iter_mut().zip(row) {
                p.add(a);
            }
        }
    }
    points
}

/// Cross-validate `objective` over `images` in `groups` on a grid of `n` values.
pub fn cross_validate(
    objective: Objective,
    images: &[ImageTally],
    groups: &Groups,
    n: usize,
) -> Cv {
    let sums = group_sums(images, groups, n);
    let (k, fold_of_group) = folds(&groups.ids);
    let all = pick(objective, &points_on(&sums, n, |_| true));
    let mut fold_pick = Vec::with_capacity(k);
    let mut borrowed = 0;
    let mut missing: Vec<&'static str> = Vec::new();
    let validated = k >= 2;
    for f in 0..k {
        if !validated {
            fold_pick.push(all);
            continue;
        }
        let others = points_on(&sums, n, |g| fold_of_group.get(g) != Some(&f));
        let p = pick(objective, &others);
        if p.is_none() && all.is_some() {
            borrowed += 1;
            // Enough labels and still no pick: a precision has no bound without a detection.
            let what = others
                .first()
                .and_then(|a| lacks(objective, a))
                .unwrap_or("detection of the counted classes");
            if !missing.contains(&what) {
                missing.push(what);
            }
        }
        fold_pick.push(p.or(all));
    }
    let index_of_group = |g: usize| -> Option<usize> {
        let f = *fold_of_group.get(g)?;
        fold_pick.get(f).copied().flatten().map(|p| p.index)
    };
    let image_index: Vec<Option<usize>> =
        groups.of_image.iter().map(|&g| index_of_group(g)).collect();
    let oof = sums
        .iter()
        .enumerate()
        .map(|(g, row)| {
            index_of_group(g)
                .and_then(|i| row.get(i).copied())
                .unwrap_or_default()
        })
        .collect();
    Cv {
        k,
        fold_of_group,
        fold_pick,
        image_index,
        all,
        borrowed,
        missing,
        oof,
    }
}

#[cfg(test)]
mod tests;
