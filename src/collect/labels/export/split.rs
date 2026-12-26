//! The split of an export ([`assign_splits`]): whole (camera, day) groups, so frames of one camera
//! on one day never sit on both sides. Other days of a held-out group's camera still train, unless a
//! camera is named. Explicit `holdout_cameras` / `holdout_days` decide when given;
//! else a (camera, date) group is held out when the first 8 bytes of SHA-256(`camera/date`), as a
//! fraction of 2^64, are below `holdout_fraction` ([`hash_heldout`], stable when days are added;
//! the Review queue's held-out steering asks the same function), with at least
//! one group on each side once there are two groups. With [`super::ExportRequest::heldout`] (the
//! Dataset tab's export only) the review folder's `heldout-days.json` ([`super::super::heldout`])
//! holds out every day it lists too, and an export of the default split that names no class adds its
//! held-out days to it, plus days for cameras with fewer than two ([`super::ExportReport::heldout`]),
//! never one a run trained on: also not as the one group held out when none hashes below the fraction.
//! Exports of other settings or with a class filter only read it. Selections for other uses ([`super::reviewed_frames_filtered`],
//! [`super::run_selected`], the dataset check's folds) never touch it.

use super::ExportFrame;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Default share of (camera, day) groups held out for validation.
pub const DEFAULT_HOLDOUT_FRACTION: f32 = 0.2;

/// Train or validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Split {
    Train,
    Val,
}

impl Split {
    pub fn as_str(self) -> &'static str {
        match self {
            Split::Train => "train",
            Split::Val => "val",
        }
    }
}

/// How frames are split (see the module doc).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SplitConfig {
    /// Cameras whose frames all go to `val`.
    pub holdout_cameras: Vec<String>,
    /// Dates (`YYYY-MM-DD`) whose frames all go to `val`.
    pub holdout_days: Vec<String>,
    /// Share of (camera, day) groups held out when no camera or day is named (0..=1).
    pub holdout_fraction: f32,
}

impl Default for SplitConfig {
    fn default() -> Self {
        Self {
            holdout_cameras: Vec::new(),
            holdout_days: Vec::new(),
            holdout_fraction: DEFAULT_HOLDOUT_FRACTION,
        }
    }
}

/// A (camera, date) group.
pub type Group = (String, String);

/// First 8 bytes of SHA-256(`camera/date`): the rank of a group in the split.
pub fn group_hash(g: &Group) -> u64 {
    day_hash(&g.0, &g.1)
}

/// [`group_hash`] of the camera day `camera`, `date`.
fn day_hash(camera: &str, date: &str) -> u64 {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(camera.as_bytes());
    h.update(b"/");
    h.update(date.as_bytes());
    let d = h.finalize();
    let mut b = [0u8; 8];
    for (o, i) in b.iter_mut().zip(d.iter()) {
        *o = *i;
    }
    u64::from_be_bytes(b)
}

/// Whether the hash split holds the camera day `camera`, `date` out at fraction `frac` (0..=1):
/// its [`group_hash`] as a fraction of 2^64 is below `frac`. The per-day rule of
/// [`assign_splits`] when no camera or day is named, before its "one group on each side" guard
/// (which looks at every group of an export); the Review queue's held-out steering
/// ([`super::super::need::Need::heldout_day`]) asks it at [`DEFAULT_HOLDOUT_FRACTION`].
pub fn hash_heldout(camera: &str, date: &str, frac: f64) -> bool {
    #[allow(clippy::cast_precision_loss, reason = "a fraction of 2^64")]
    let x = day_hash(camera, date) as f64 / 18_446_744_073_709_551_616.0;
    x < frac
}

/// The split of every group (see the module doc). Pure and deterministic.
pub fn assign_splits(groups: &BTreeSet<Group>, cfg: &SplitConfig) -> BTreeMap<Group, Split> {
    let explicit = !cfg.holdout_cameras.is_empty() || !cfg.holdout_days.is_empty();
    if explicit {
        return groups
            .iter()
            .map(|g| {
                let val = cfg.holdout_cameras.contains(&g.0) || cfg.holdout_days.contains(&g.1);
                (g.clone(), if val { Split::Val } else { Split::Train })
            })
            .collect();
    }
    let frac = f64::from(cfg.holdout_fraction.clamp(0.0, 1.0));
    let mut out: BTreeMap<Group, Split> = groups
        .iter()
        .map(|g| {
            let val = hash_heldout(&g.0, &g.1, frac);
            (g.clone(), if val { Split::Val } else { Split::Train })
        })
        .collect();
    if groups.len() >= 2 && frac > 0.0 {
        let ranked = || {
            let mut v: Vec<&Group> = groups.iter().collect();
            v.sort_by_key(|g| (group_hash(g), (*g).clone()));
            v
        };
        if !out.values().any(|s| *s == Split::Val)
            && let Some(g) = ranked().first()
        {
            out.insert((*g).clone(), Split::Val);
        }
        if !out.values().any(|s| *s == Split::Train)
            && let Some(g) = ranked().last()
        {
            out.insert((*g).clone(), Split::Train);
        }
    }
    out
}

/// The (camera, day) groups of `frames`: the unit a split assigns.
pub(super) fn groups_of(frames: &[ExportFrame]) -> BTreeSet<Group> {
    frames.iter().map(group_of).collect()
}

/// The group of one frame ([`groups_of`]).
fn group_of(f: &ExportFrame) -> Group {
    (f.rel.camera.clone(), f.rel.date.clone())
}

/// Give each frame its group's split from `splits`; a frame whose group is not there trains.
pub(super) fn set_splits(frames: &mut [ExportFrame], splits: &BTreeMap<Group, Split>) {
    for f in frames {
        f.split = splits.get(&group_of(f)).copied().unwrap_or(Split::Train);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
