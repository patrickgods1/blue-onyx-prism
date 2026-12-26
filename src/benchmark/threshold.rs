//! Confidence-threshold sweep: the best confidence threshold of a model for an objective.
//!
//! Every device run stores, next to its AP, the precision / recall / F1 / F2 / false positives
//! per image curve over [`SWEEP_THRESHOLDS`] ([`ThresholdSweep`]: overall, per dataset, per
//! tag group and per class), computed from the predictions the run already made at the
//! evaluation threshold (no extra inference; exact, see [`super::metrics`]). [`advise`] picks
//! the best threshold of a model from its recommended device's curves for the configured
//! [`Objective`] (config `benchmark.threshold_objective`):
//!
//! - `f1` (default): the highest F1, precision and recall balanced;
//! - `f2`: the highest F2, recall weighted 4x (fewer missed people, more false alerts);
//! - `f05`: the highest F0.5, precision weighted 4x (fewer false alerts, more missed objects);
//! - `precision:<p>`: the highest recall with precision >= p (e.g. `precision:0.9` to limit false
//!   alerts). When no threshold reaches p, the most precise threshold is picked, with a note;
//! - `recall:<r>`: the highest precision with recall >= r (e.g. `recall:0.9`: miss at most 10%).
//!   When no threshold reaches r, the threshold with the highest recall is picked, with a note;
//! - `recall_at_fa:<N>`: the highest box recall with at most N false alerts per 100 empty frames
//!   (N in (0, 100]; empty frames and false alerts as [`super::metrics::AlertStats`] counts
//!   them: frames with no object of a scored class their dataset annotates, alerting when a
//!   detection of such a class outside every ignore region is at or above the threshold). When
//!   no threshold reaches N, the threshold with the fewest false alerts is picked, with a note;
//! - `youden`: the highest frame-level Youden's J, TPR - FPR (alert rate on frames with an
//!   object minus false-alert rate on frames without);
//! - `fpr:<x>`: the highest frame TPR with frame FPR <= x (e.g. `fpr:0.05`: at most 5% of the
//!   frames without an object alert).
//!
//! The frame objectives use one sample per frame ([`super::metrics::SweepImage::alert_sample`],
//! [`ThresholdPoint::per_frame`]): positive when the frame has a non-ignored object of a scored
//! class its dataset annotates, negative when it has none (frames whose only such boxes are
//! ignore regions are left out); its score is the highest confidence of its scored-class
//! detections outside every ignore region (0 without one). The pooled (frame, class) samples of
//! the frame ROC AUC ([`super::roc`]) would let the rare classes' negatives (every frame without
//! a dog) dominate the FPR and push the pick low.
//!
//! The pick is evaluated exactly on the 0.01 grid ([`grid`], [`exact_pick`]): every value t
//! from [`MIN_THRESHOLD`] (the evaluation pass's floor) to [`MAX_THRESHOLD`] is scored with the
//! detections of confidence >= t ([`Breakpoints::point_at`]). The grid values scoring within
//! [`PLATEAU`] of the best grid value form runs of consecutive values; the widest run wins
//! (equally wide runs: the higher one) and its middle value is the pick (the lower middle for
//! an even count): a lone spike between two drops is not chosen over a broad flat top, and the
//! pick is always a configurable value within [`PLATEAU`] of the best one (B3: rounding the
//! midpoint of a range narrower than 0.01 could land outside it). Target objectives
//! (`precision:`, `recall:`, `recall_at_fa:`, `fpr:`) count only the grid values meeting the
//! target on these point estimates; when none does, the fallback above applies (`met: false`,
//! never applied). The 0.05 grid ([`SWEEP_THRESHOLDS`]) is only used for the curve tables and
//! charts.
//!
//! A pick fitted on pseudo ground truth (another model's detections, [`Pick::relative`]) is
//! never written into the config ([`ThresholdAdvice::apply_value`], [`NOT_ON_LABELS`]).
//!
//! The server's threshold is what the model reports; Blue Iris can send its own
//! `min_confidence` per request (it then replaces the server threshold for that request) and
//! filters the returned objects again with each camera's minimum confidence.
//!
//! This file has the pick itself: the grid, the plateau rule, the fallback of an unmet target and a
//! group's [`Curve`]. The parts, their items re-exported here:
//!
//! - `objective`: the [`Objective`]s: what each maximizes, their spelling and their words.
//! - `advice`: a run's curves ([`ThresholdSweep`]) made into a model's [`ThresholdAdvice`]
//!   ([`advise`]), which value may be written into the config, and the rows of its tables.

use super::metrics::{Breakpoints, ThresholdPoint};
use serde::{Deserialize, Serialize};

mod advice;
mod objective;

#[cfg(test)]
pub(crate) use advice::test_advice;
pub use advice::{
    DevicePick, GroupPick, NowSource, NowThreshold, SMALL_KEY, SWEEP_TAGS, ThresholdAdvice,
    ThresholdSweep, advise, frame_rates, objectives, prf, table_points,
};
pub use objective::Objective;
use objective::{num0, pct0};

/// Scores this close count as equal (the higher threshold wins).
const TIE: f64 = 1e-12;
/// Grid values scoring within this of the best form the plateau whose middle is picked.
pub const PLATEAU: f64 = 0.002;
/// Lowest threshold a pick can have: the floor of the evaluation pass.
pub const MIN_THRESHOLD: f32 = super::EVAL_CONFIDENCE;
/// Highest threshold a pick can have (above every prediction's confidence nothing is kept).
pub const MAX_THRESHOLD: f32 = 1.0;
/// Why a pick fitted on pseudo ground truth is not applied (apply endpoints, CLI).
pub const NOT_ON_LABELS: &str = "fitted on another model's detections, not on labels";

/// The thresholds a pick is chosen from: every 0.01 from [`MIN_THRESHOLD`] to
/// [`MAX_THRESHOLD`], ascending (`k / 100` in f32, so 0.35 is the literal `0.35`).
pub fn grid() -> Vec<f32> {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "both bounds are thresholds in 0..=1, so the cents are in 0..=100"
    )]
    let cents = |t: f32| (f64::from(t) * 100.0).round() as u32;
    (cents(MIN_THRESHOLD)..=cents(MAX_THRESHOLD))
        .map(|k| k as f32 / 100.0)
        .collect()
}

/// The best threshold of a curve for an objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pick {
    /// Objective (`f1`, `f2`, `precision:0.9`).
    pub objective: String,
    pub threshold: f32,
    pub point: ThresholdPoint,
    /// False when a target is reached at no threshold (the closest one was picked instead).
    pub met: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// The best value of the 0.01 grid ([`grid`]; ties: the highest), before the plateau rule.
    /// Results of versions before the grid hold the exact optimum over every distinct
    /// confidence; None for a pick from the 0.05 grid only (results of older versions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_threshold: Option<f32>,
    /// Objective score at `exact_threshold`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_score: Option<f64>,
    /// The run of grid values `[first, last]` within [`PLATEAU`] of the best score whose middle
    /// is the pick (`[t, t]` for a fallback).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plateau: Option<[f32; 2]>,
    /// Fitted on pseudo ground truth (another model's detections): shown, never applied
    /// ([`NOT_ON_LABELS`]). Set from the curve it was fitted on ([`Curve::best`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub relative: bool,
}

/// Round down to a multiple of 0.01 (a hair of tolerance so 0.35 stays 0.35 in f32): the tests'
/// check that every grid value is a whole cent.
#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    reason = "a threshold in 0..=1: the f64 -> f32 narrowing only drops precision"
)]
pub fn floor_cent(t: f64) -> f32 {
    ((t * 100.0 + 1e-4).floor() / 100.0) as f32
}

/// The run of grid values a pick is taken from: indices into the grid scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridRun {
    /// The best-scoring value (ties: the highest).
    pub best: usize,
    /// First and last value of the widest run within the tolerance of the best (ties: the
    /// higher run).
    pub first: usize,
    pub last: usize,
}

impl GridRun {
    /// The picked value: the middle of the run, the lower one for an even count.
    pub fn middle(&self) -> usize {
        self.first + (self.last - self.first) / 2
    }
}

/// The plateau rule over `scores` (one per grid value, ascending thresholds; None = undefined
/// or the target missed): the best value, then the widest run of consecutive values scoring at
/// least `best - tol` (ties: the higher run). None when no value has a score.
pub fn grid_run(scores: &[Option<f64>], tol: f64) -> Option<GridRun> {
    let mut best: Option<(usize, f64)> = None;
    for (i, v) in scores.iter().enumerate() {
        if let Some(v) = *v
            && best.is_none_or(|(_, b)| v >= b - TIE)
        {
            best = Some((i, v));
        }
    }
    let (best, top) = best?;
    let ok = |i: usize| {
        scores
            .get(i)
            .copied()
            .flatten()
            .is_some_and(|v| v >= top - tol - TIE)
    };
    let mut out: Option<(usize, usize)> = None;
    let mut i = 0;
    while i < scores.len() {
        if !ok(i) {
            i += 1;
            continue;
        }
        let first = i;
        while ok(i + 1) {
            i += 1;
        }
        if out.is_none_or(|(a, b)| i - first >= b - a) {
            out = Some((first, i));
        }
        i += 1;
    }
    let (first, last) = out?;
    Some(GridRun { best, first, last })
}

/// The best threshold of `bp` for `objective`, every value of the 0.01 grid scored exactly (see
/// the module docs): None without ground truth (frame objectives: without frames with and
/// without objects; `recall_at_fa`: without empty frames).
pub fn exact_pick(bp: &Breakpoints, objective: Objective) -> Option<Pick> {
    if bp.npos == 0 && !objective.is_frame() {
        return None;
    }
    if objective.is_frame()
        && !bp
            .per_frame
            .as_ref()
            .is_some_and(|f| f.positives > 0 && f.negatives > 0)
    {
        return None;
    }
    if objective.is_alerts() && !bp.empty.as_ref().is_some_and(|e| e.negatives > 0) {
        return None;
    }
    let thresholds = grid();
    let points: Vec<ThresholdPoint> = thresholds.iter().map(|&t| bp.point_at(t)).collect();
    let scores: Vec<Option<f64>> = points.iter().map(|p| objective.score(p)).collect();
    let at = |i: usize| thresholds.get(i).copied().unwrap_or(MIN_THRESHOLD);
    if let Some(run) = grid_run(&scores, PLATEAU) {
        let k = run.middle();
        let p = points.get(k).copied()?;
        let note = (p.counts.tp == 0).then(|| "no threshold finds any object".to_string());
        // Every value of the run meets the target (a missed target scores None).
        let met = objective.target_met(&p) != Some(false);
        return Some(Pick {
            objective: objective.to_string(),
            threshold: p.threshold,
            point: p,
            met,
            note,
            exact_threshold: Some(at(run.best)),
            exact_score: scores.get(run.best).copied().flatten(),
            plateau: Some([at(run.first), at(run.last)]),
            relative: false,
        });
    }
    // Target not reached: the best grid value on the constrained metric (then the other
    // metric, then the higher threshold; the grid is ascending).
    let p = *fallback_point(&points, objective)?;
    Some(Pick {
        objective: objective.to_string(),
        threshold: p.threshold,
        point: p,
        met: false,
        note: Some(unreached_note(objective, &p)),
        exact_threshold: Some(p.threshold),
        exact_score: None,
        plateau: Some([p.threshold, p.threshold]),
        relative: false,
    })
}

/// The best point of `points` for `objective`; ties go to the higher threshold. None without
/// ground truth (or, for a precision target, without any detection).
pub fn pick(points: &[ThresholdPoint], objective: Objective) -> Option<Pick> {
    let mut sorted: Vec<&ThresholdPoint> = points.iter().filter(|p| p.recall.is_some()).collect();
    sorted.sort_by(|a, b| a.threshold.total_cmp(&b.threshold));
    let best_by = |score: &dyn Fn(&ThresholdPoint) -> Option<f64>| {
        let mut best: Option<(&ThresholdPoint, f64)> = None;
        for p in &sorted {
            if let Some(s) = score(p)
                && best.is_none_or(|(_, b)| s >= b - TIE)
            {
                best = Some((p, s));
            }
        }
        best.map(|(p, _)| *p)
    };
    let make = |p: &ThresholdPoint, met: bool, note: Option<String>| Pick {
        objective: objective.to_string(),
        threshold: p.threshold,
        point: *p,
        met,
        note,
        exact_threshold: None,
        exact_score: None,
        plateau: None,
        relative: false,
    };
    if let Some(p) = best_by(&|p| objective.score(p)) {
        let note = (p.counts.tp == 0).then(|| "no threshold finds any object".to_string());
        return Some(make(&p, true, note));
    }
    // Target not reached: the best on the constrained metric (then the other one).
    let p = fallback_point(sorted.iter().copied(), objective)?;
    Some(make(p, false, Some(unreached_note(objective, p))))
}

type Metric = fn(&ThresholdPoint) -> Option<f64>;

/// The point closest to an unmet target of `objective` (None for an objective without one, or
/// when no point has the constrained metric): the best on the constrained metric, a tie within
/// [`TIE`] going to the better (or equal) other metric. `points` must be in ascending
/// threshold order: a full tie goes to the later point, the higher threshold.
fn fallback_point<'a>(
    points: impl IntoIterator<Item = &'a ThresholdPoint>,
    objective: Objective,
) -> Option<&'a ThresholdPoint> {
    let (_, primary, secondary) = fallback_keys(objective)?;
    let mut best: Option<&ThresholdPoint> = None;
    for p in points {
        let Some(v) = primary(p) else { continue };
        let better = match best {
            None => true,
            Some(b) => {
                let bv = primary(b).unwrap_or(0.0);
                v > bv + TIE
                    || ((v - bv).abs() <= TIE
                        && secondary(p).unwrap_or(0.0) >= secondary(b).unwrap_or(0.0) - TIE)
            }
        };
        if better {
            best = Some(p);
        }
    }
    best
}

/// For a target objective: (target, the constrained metric, the maximized one).
fn fallback_keys(objective: Objective) -> Option<(f64, Metric, Metric)> {
    match objective {
        Objective::Precision(t) => Some((t, |p| p.precision, |p| p.recall)),
        Objective::Recall(t) => Some((t, |p| p.recall, |p| p.precision)),
        // Maximize 1 - FPR (the lowest false-alert rate), then TPR.
        Objective::Fpr(t) => Some((
            t,
            |p| p.alert_rates()?.fpr.map(|v| 1.0 - v),
            |p| p.alert_rates()?.tpr,
        )),
        // Maximize 1 - the share of empty frames alerting (the fewest false alerts), then
        // recall.
        Objective::RecallAtFa(n) => Some((
            n,
            |p| p.false_alerts?.per_100().map(|v| 1.0 - v / 100.0),
            |p| p.recall,
        )),
        _ => None,
    }
}

/// "precision 95% is not reached at any threshold; the most precise is 80% at 0.30".
fn unreached_note(objective: Objective, p: &ThresholdPoint) -> String {
    let Some((target, metric, _)) = fallback_keys(objective) else {
        return String::new();
    };
    let (name, most) = match objective {
        Objective::Recall(_) => ("recall", "the highest recall"),
        Objective::Fpr(_) => {
            return format!(
                "frame FPR {}% is not reached at any threshold; the lowest is {}% at {:.2}",
                pct0(target),
                pct0(1.0 - metric(p).unwrap_or(0.0)),
                p.threshold
            );
        }
        Objective::RecallAtFa(_) => {
            return format!(
                "{} false alerts per 100 empty frames is not reached at any threshold; the \
                 fewest is {} at {:.2}",
                num0(target),
                num0(100.0 * (1.0 - metric(p).unwrap_or(0.0))),
                p.threshold
            );
        }
        _ => ("precision", "the most precise"),
    };
    format!(
        "{name} {}% is not reached at any threshold; {most} is {}% at {:.2}",
        pct0(target),
        pct0(metric(p).unwrap_or(0.0)),
        p.threshold
    )
}

/// A curve of one group of images or objects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Curve {
    /// "overall", dataset id, tag, `size:small` or class.
    pub key: String,
    pub images: usize,
    /// Scored ground-truth objects.
    pub gt: usize,
    /// Against pseudo ground truth.
    #[serde(default)]
    pub relative: bool,
    /// At [`SWEEP_THRESHOLDS`].
    pub points: Vec<ThresholdPoint>,
    /// At the run's configured threshold (also when it is not on the grid).
    pub configured: ThresholdPoint,
    /// Grid picks ([`exact_pick`]) for the run's objective and [`Objective::STANDARD`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub picks: Vec<Pick>,
    /// The exact curve, thinned to at most [`EXACT_POINTS`] points (overall curve only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exact: Vec<ThresholdPoint>,
    /// Frame ROC AUC of the group (macro over classes; the class's own for a class curve).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roc_auc: Option<f64>,
}

/// Points of the thinned exact curve.
pub const EXACT_POINTS: usize = 150;

impl Curve {
    /// The best threshold for `objective`: the grid pick when the run computed it, else from
    /// the 0.05 grid; marked [`Pick::relative`] on a curve of pseudo ground truth.
    pub fn best(&self, objective: Objective) -> Option<Pick> {
        let key = objective.to_string();
        self.picks
            .iter()
            .find(|p| p.objective == key)
            .cloned()
            .or_else(|| pick(&self.points, objective))
            .map(|mut p| {
                p.relative |= self.relative;
                p
            })
    }
}

#[cfg(test)]
mod tests;
