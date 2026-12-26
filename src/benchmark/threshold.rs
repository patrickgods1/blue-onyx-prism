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

use super::metrics::{Breakpoints, ThresholdPoint};
use super::report::DeviceResult;
use super::roc::{FrameRates, FrameRoc};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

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

/// What the best threshold optimizes.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum Objective {
    /// Highest F1.
    #[default]
    F1,
    /// Highest F2 (recall-weighted).
    F2,
    /// Highest F0.5 (precision-weighted: precision counts twice as much as recall in beta).
    F05,
    /// Highest recall with precision at or above the target (0..1].
    Precision(f64),
    /// Highest precision with recall at or above the target (0..1].
    Recall(f64),
    /// Highest frame-level Youden's J (TPR - FPR over frames, classes pooled).
    Youden,
    /// Highest frame TPR with frame FPR at or below the target [0..1).
    Fpr(f64),
    /// Highest box recall with at most this many false alerts per 100 empty frames (0..100].
    RecallAtFa(f64),
}

impl Objective {
    /// The objectives every report shows for comparison.
    pub const STANDARD: [Objective; 4] = [
        Objective::F1,
        Objective::F2,
        Objective::Precision(0.9),
        Objective::Youden,
    ];

    /// Scored on frame-level rates ([`super::roc`]) rather than box counts.
    pub fn is_frame(&self) -> bool {
        matches!(self, Objective::Youden | Objective::Fpr(_))
    }

    /// Scored on false alerts per 100 empty frames ([`ThresholdPoint::false_alerts`]).
    pub fn is_alerts(&self) -> bool {
        matches!(self, Objective::RecallAtFa(_))
    }

    /// The value maximized at `p`: F1, F2, F0.5, or recall when the precision target is met.
    pub fn score(&self, p: &ThresholdPoint) -> Option<f64> {
        match self {
            Objective::F1 => p.f1,
            Objective::F2 => p.f2,
            Objective::F05 => p.counts.f_beta(0.5),
            Objective::Precision(target) => {
                p.precision.filter(|&v| v >= target - TIE).and(p.recall)
            }
            Objective::Recall(target) => p.recall.filter(|&v| v >= target - TIE).and(p.precision),
            Objective::Youden => p.alert_rates().and_then(FrameRates::youden),
            Objective::Fpr(target) => {
                let f = p.alert_rates()?;
                f.fpr.filter(|&v| v <= target + TIE).and(f.tpr)
            }
            Objective::RecallAtFa(n) => {
                let fa = p.false_alerts?.per_100()?;
                p.recall.filter(|_| fa <= n + TIE)
            }
        }
    }

    /// Whether `p` meets the objective's target (precision, recall, frame FPR, false alerts
    /// per 100 empty frames), None without one.
    fn target_met(&self, p: &ThresholdPoint) -> Option<bool> {
        match self {
            Objective::Precision(t) => Some(p.precision.is_some_and(|v| v >= t - TIE)),
            Objective::Recall(t) => Some(p.recall.is_some_and(|v| v >= t - TIE)),
            Objective::Fpr(t) => Some(
                p.alert_rates()
                    .and_then(|f| f.fpr)
                    .is_some_and(|v| v <= t + TIE),
            ),
            Objective::RecallAtFa(n) => Some(
                p.false_alerts
                    .and_then(|f| f.per_100())
                    .is_some_and(|v| v <= n + TIE),
            ),
            _ => None,
        }
    }

    /// Human-readable: "F1", "F2 (favor recall)", "recall at precision >= 90%".
    pub fn describe(&self) -> String {
        match self {
            Objective::F1 => "F1".into(),
            Objective::F2 => "F2 (favor recall)".into(),
            Objective::F05 => "F0.5 (favor precision)".into(),
            Objective::Precision(p) => format!("recall at precision \u{2265} {}%", pct0(*p)),
            Objective::Recall(r) => format!("precision at recall \u{2265} {}%", pct0(*r)),
            Objective::Youden => "Youden's J (frame TPR \u{2212} FPR)".into(),
            Objective::Fpr(x) => format!("frame TPR at frame FPR \u{2264} {}%", pct0(*x)),
            Objective::RecallAtFa(n) => format!(
                "recall at \u{2264} {} false alerts per 100 empty frames",
                num0(*n)
            ),
        }
    }
}

/// `5`, `2.5`: a count per 100 frames without a trailing `.0`.
fn num0(v: f64) -> String {
    let s = format!("{v:.1}");
    s.strip_suffix(".0").map(str::to_string).unwrap_or(s)
}

fn pct0(v: f64) -> String {
    let s = format!("{:.1}", v * 100.0);
    s.strip_suffix(".0").map(str::to_string).unwrap_or(s)
}

impl fmt::Display for Objective {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Objective::F1 => f.write_str("f1"),
            Objective::F2 => f.write_str("f2"),
            Objective::F05 => f.write_str("f05"),
            Objective::Precision(p) => write!(f, "precision:{p}"),
            Objective::Recall(r) => write!(f, "recall:{r}"),
            Objective::Youden => f.write_str("youden"),
            Objective::Fpr(x) => write!(f, "fpr:{x}"),
            Objective::RecallAtFa(n) => write!(f, "recall_at_fa:{n}"),
        }
    }
}

impl FromStr for Objective {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let t = s.trim().to_ascii_lowercase();
        match t.as_str() {
            "f1" | "" => Ok(Objective::F1),
            "f2" => Ok(Objective::F2),
            "f05" | "f0.5" => Ok(Objective::F05),
            "youden" | "youden_j" | "j" => Ok(Objective::Youden),
            _ => {
                if let Some(x) = t
                    .strip_prefix("recall_at_fa:")
                    .or_else(|| t.strip_prefix("recall_at_fa="))
                {
                    let v: f64 = x.trim().parse().map_err(|_| {
                        format!(
                            "threshold objective '{s}': '{x}' is not a number (e.g. recall_at_fa:5)"
                        )
                    })?;
                    if !(v > 0.0 && v <= 100.0) {
                        return Err(format!(
                            "threshold objective '{s}': the false alerts per 100 empty frames \
                             must be in (0, 100]"
                        ));
                    }
                    return Ok(Objective::RecallAtFa(v));
                }
                if let Some(x) = t.strip_prefix("fpr:").or_else(|| t.strip_prefix("fpr=")) {
                    let v: f64 = x.trim().parse().map_err(|_| {
                        format!("threshold objective '{s}': '{x}' is not a number (e.g. fpr:0.05)")
                    })?;
                    if !(0.0..1.0).contains(&v) {
                        return Err(format!(
                            "threshold objective '{s}': the fpr target must be in [0, 1)"
                        ));
                    }
                    return Ok(Objective::Fpr(v));
                }
                let (kind, p) = if let Some(p) = t
                    .strip_prefix("precision:")
                    .or_else(|| t.strip_prefix("precision="))
                {
                    ("precision", p)
                } else if let Some(p) = t
                    .strip_prefix("recall:")
                    .or_else(|| t.strip_prefix("recall="))
                {
                    ("recall", p)
                } else {
                    return Err(format!(
                        "threshold objective '{s}': use f1, f2, f05, precision:<0..1>, \
                         recall:<0..1>, recall_at_fa:<N per 100 empty frames>, youden or \
                         fpr:<0..1>"
                    ));
                };
                let v: f64 = p.trim().parse().map_err(|_| {
                    format!("threshold objective '{s}': '{p}' is not a number (e.g. {kind}:0.9)")
                })?;
                if !(v > 0.0 && v <= 1.0) {
                    return Err(format!(
                        "threshold objective '{s}': the {kind} target must be in (0, 1]"
                    ));
                }
                Ok(if kind == "precision" {
                    Objective::Precision(v)
                } else {
                    Objective::Recall(v)
                })
            }
        }
    }
}

impl Objective {
    /// Why a target no finite set can show is refused where a user sets one (a goal, a flag, a
    /// form): precision or recall 1, or a false positive rate of 0, is met only when the 95%
    /// Wilson bound reaches it, which it never does on a finite count. Stored objectives (older
    /// results, older configs) still parse ([`FromStr`] accepts them).
    pub fn reachable(&self) -> Result<(), String> {
        let unreachable = match *self {
            Objective::Precision(v) | Objective::Recall(v) => v >= 1.0,
            Objective::Fpr(v) => v <= 0.0,
            _ => false,
        };
        if unreachable {
            return Err(format!(
                "threshold objective '{self}': a 100% target can never be shown on a finite set \
                 (its 95% bound never reaches it); use 0.99 or lower (for fpr, 0.01 or higher)"
            ));
        }
        Ok(())
    }

    /// The nearest objective release 0.2.0 parses (it knows `f1`, `f2`, `precision:<p>`,
    /// `recall:<r>`, `youden` and `fpr:<x>`): `f05` and `recall_at_fa:<N>` become `f1`. What the
    /// config's legacy `threshold_objective` is written as, so an older binary still loads the
    /// file (the goal, which it ignores, stays authoritative for this one).
    pub fn for_previous_release(self) -> Self {
        match self {
            Objective::F05 | Objective::RecallAtFa(_) => Objective::F1,
            o => o,
        }
    }

    /// `s` parsed and [`Self::reachable`]: an objective a user sets.
    pub fn parse_target(s: &str) -> Result<Self, String> {
        let o: Self = s.parse()?;
        o.reachable()?;
        Ok(o)
    }
}

impl TryFrom<String> for Objective {
    type Error = String;
    fn try_from(s: String) -> Result<Self, String> {
        s.parse()
    }
}

impl From<Objective> for String {
    fn from(o: Objective) -> String {
        o.to_string()
    }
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

/// The objectives a run computes exact picks for: `objective` and [`Objective::STANDARD`].
pub fn objectives(objective: Objective) -> Vec<Objective> {
    let mut v = vec![objective];
    for o in Objective::STANDARD {
        if !v.contains(&o) {
            v.push(o);
        }
    }
    v
}

/// Threshold curves of one device run (in its [`super::AccuracyReport`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThresholdSweep {
    /// The run's configured confidence threshold.
    pub configured: f32,
    pub overall: Curve,
    #[serde(default)]
    pub by_dataset: Vec<Curve>,
    /// Day / night / small-objects tags and `size:small` (objects under 32x32 px).
    #[serde(default)]
    pub by_tag: Vec<Curve>,
    #[serde(default)]
    pub per_class: Vec<Curve>,
    /// Frame-level ROC of the overall images, with its thinned curve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roc: Option<FrameRoc>,
}

/// Tags that get their own curve (when present).
pub const SWEEP_TAGS: [&str; 5] = ["day", "night", "ir", "hard-negative", "small-objects"];
/// Key of the small-object curve.
pub const SMALL_KEY: &str = "size:small";

/// The best threshold of one group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupPick {
    pub key: String,
    pub images: usize,
    pub gt: usize,
    #[serde(default)]
    pub relative: bool,
    pub configured: ThresholdPoint,
    pub best: Option<Pick>,
    /// Frame ROC AUC of the group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roc_auc: Option<f64>,
    /// At the threshold in the config now ([`ThresholdAdvice::now`]); filled when results are
    /// served or exported ([`super::current`]), never stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub now: Option<ThresholdPoint>,
}

impl GroupPick {
    fn of(c: &Curve, objective: Objective) -> Self {
        Self {
            key: c.key.clone(),
            images: c.images,
            gt: c.gt,
            relative: c.relative,
            configured: c.configured,
            best: c.best(objective),
            roc_auc: c.roc_auc,
            now: None,
        }
    }
}

/// The best threshold on one device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DevicePick {
    pub device: String,
    pub best: Option<Pick>,
}

/// A model's threshold advice (on [`super::ModelResult`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThresholdAdvice {
    /// Objective of [`ThresholdAdvice::best`].
    pub objective: String,
    /// Device whose curves were used (the recommended one when it has them).
    pub device: String,
    /// Scored against pseudo ground truth.
    #[serde(default)]
    pub relative: bool,
    /// The configured threshold of the run, and its overall counts.
    pub configured: ThresholdPoint,
    pub best: Option<Pick>,
    /// The best threshold for each of [`Objective::STANDARD`] (comparison).
    #[serde(default)]
    pub alternatives: Vec<Pick>,
    /// Overall curve on [`ThresholdAdvice::device`] at [`SWEEP_THRESHOLDS`] (tables, chart).
    pub curve: Vec<ThresholdPoint>,
    /// The exact overall curve, thinned (chart).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exact: Vec<ThresholdPoint>,
    #[serde(default)]
    pub by_dataset: Vec<GroupPick>,
    #[serde(default)]
    pub by_tag: Vec<GroupPick>,
    #[serde(default)]
    pub per_class: Vec<GroupPick>,
    /// Best threshold per device that ran.
    #[serde(default)]
    pub by_device: Vec<DevicePick>,
    /// Frame-level ROC on [`ThresholdAdvice::device`] (AUCs and the curve).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roc: Option<FrameRoc>,
    /// The threshold in the config now and the counts there; filled when results are served or
    /// exported ([`super::current`]), never stored. [`ThresholdAdvice::configured`] stays the
    /// threshold of the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub now: Option<NowThreshold>,
}

/// How [`NowThreshold::point`] was evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NowSource {
    /// The run's own configured threshold (unchanged since the run).
    Run,
    /// The stored predictions (`benchmark-preds.json`): exact at any threshold.
    Preds,
    /// A point the results store at exactly this threshold (0.05 grid, best, alternatives).
    Curve,
    /// Not evaluated (no stored predictions; P/R unknown).
    None,
}

/// A model's threshold advice at the confidence threshold in the config now.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NowThreshold {
    /// Effective confidence threshold in the config (the model's own, else the global one).
    pub threshold: f32,
    /// What the loaded model runs with, when that differs (a restart is pending).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub running: Option<f32>,
    /// Overall counts at [`NowThreshold::threshold`]; None when they could not be evaluated
    /// exactly.
    pub point: Option<ThresholdPoint>,
    pub source: NowSource,
}

fn pct(v: Option<f64>) -> String {
    v.map_or("-".into(), |v| format!("{:.1}%", v * 100.0))
}

/// "P 82.1% R 74.0% F1 78.0%".
pub fn prf(p: &ThresholdPoint) -> String {
    format!(
        "P {} R {} F1 {}",
        pct(p.precision),
        pct(p.recall),
        pct(p.f1)
    )
}

/// "frame TPR 91.0% FPR 6.2%" (empty without frame rates), one sample per frame
/// ([`ThresholdPoint::alert_rates`]).
pub fn frame_rates(p: &ThresholdPoint) -> String {
    p.alert_rates().map_or(String::new(), |f| {
        format!("frame TPR {} FPR {}", pct(f.tpr), pct(f.fpr))
    })
}

/// [`prf`] followed by [`frame_rates`] when there are frame rates.
fn prf_frame(p: &ThresholdPoint) -> String {
    match frame_rates(p) {
        f if f.is_empty() => prf(p),
        f => format!("{}, {f}", prf(p)),
    }
}

impl ThresholdAdvice {
    /// The objective, parsed.
    pub fn objective(&self) -> Objective {
        self.objective.parse().unwrap_or_default()
    }

    /// The threshold configured now: [`ThresholdAdvice::now`] when filled, else the run's.
    pub fn now_threshold(&self) -> f32 {
        self.now
            .as_ref()
            .map_or(self.configured.threshold, |n| n.threshold)
    }

    /// The overall counts at [`ThresholdAdvice::now_threshold`] (None: not evaluated).
    pub fn now_point(&self) -> Option<&ThresholdPoint> {
        match &self.now {
            Some(n) => n.point.as_ref(),
            None => Some(&self.configured),
        }
    }

    /// A group's counts at [`ThresholdAdvice::now_threshold`] (None: not evaluated).
    pub fn group_now<'a>(&self, g: &'a GroupPick) -> Option<&'a ThresholdPoint> {
        match &self.now {
            Some(_) => g.now.as_ref(),
            None => Some(&g.configured),
        }
    }

    /// A stored overall point at exactly `t` (the run's configured threshold, the best and the
    /// alternative picks, the 0.05 grid); exact, as every stored point is.
    pub fn known_point_at(&self, t: f32) -> Option<ThresholdPoint> {
        let near = |p: &ThresholdPoint| (p.threshold - t).abs() < 1e-6;
        std::iter::once(&self.configured)
            .chain(self.best.iter().map(|b| &b.point))
            .chain(self.alternatives.iter().map(|b| &b.point))
            .chain(&self.curve)
            .find(|p| near(p))
            .map(|p| ThresholdPoint { threshold: t, ..*p })
    }

    /// "best confidence threshold 0.35 (F1): P 82.1% R 74.0% F1 78.0%; configured 0.50: P ..",
    /// compared with the threshold configured now ([`ThresholdAdvice::now`]) when filled.
    pub fn summary(&self) -> Option<String> {
        let b = self.best.as_ref()?;
        let mut s = format!(
            "P/R at the best confidence threshold {:.2} ({}): {}",
            b.threshold,
            self.objective().describe(),
            prf_frame(&b.point)
        );
        let now = self.now_threshold();
        let running = self
            .now
            .as_ref()
            .and_then(|n| n.running)
            .filter(|r| (r - now).abs() > 1e-6);
        if (b.threshold - now).abs() > 1e-6 {
            match self.now_point() {
                Some(p) => s.push_str(&format!(" vs {} at the configured {now:.2}", prf_frame(p))),
                None => s.push_str(&format!(" (configured {now:.2}, not evaluated)")),
            }
        } else {
            s.push_str(" (the configured threshold)");
        }
        if let Some(r) = running {
            s.push_str(&format!(" (running {r:.2} until a restart)"));
        }
        if let Some(n) = &b.note {
            s.push_str(&format!(" ({n})"));
        }
        Some(s)
    }

    /// The threshold to write into the config: the best one, when the objective was met, it
    /// finds objects and it was fitted on real labels (an unreachable precision target, a
    /// model that finds nothing or a pick on pseudo ground truth changes nothing).
    pub fn apply_value(&self) -> Option<f32> {
        if self.relative {
            return None;
        }
        applicable(self.best.as_ref())
    }

    /// Why the best threshold is not applied when it was fitted on pseudo ground truth
    /// ([`NOT_ON_LABELS`]); None otherwise.
    pub fn not_on_labels(&self) -> Option<&'static str> {
        (self.relative || self.best.as_ref().is_some_and(|b| b.relative)).then_some(NOT_ON_LABELS)
    }

    /// The threshold to write into `device`'s confidence profile
    /// ([`crate::config::ModelConfig::device_thresholds`]): that device's best
    /// ([`ThresholdAdvice::by_device`]) under the rule of [`ThresholdAdvice::apply_value`].
    /// `device` matches a row exactly, else as the same device ([`crate::config::same_device`]). None when the device did not run or its pick does not
    /// apply.
    pub fn apply_value_on(&self, device: &str) -> Option<f32> {
        let pick = self
            .by_device
            .iter()
            .find(|p| p.device == device)
            .or_else(|| {
                self.by_device
                    .iter()
                    .find(|p| crate::config::same_device(&p.device, device))
            })?;
        applicable(pick.best.as_ref())
    }
}

/// A pick's threshold when it may be written into the config: the objective was met, the
/// model finds objects there and the pick was fitted on real labels (not [`Pick::relative`]).
fn applicable(pick: Option<&Pick>) -> Option<f32> {
    pick.filter(|b| b.met && !b.relative && b.point.counts.tp > 0)
        .map(|b| b.threshold)
}

/// The sweep of a device row, when it ran and was scored.
fn sweep_of(d: &DeviceResult) -> Option<&ThresholdSweep> {
    d.run
        .as_ref()
        .filter(|_| d.ok())
        .and_then(|r| r.accuracy.as_ref())
        .and_then(|a| a.sweep.as_ref())
}

/// The threshold advice of a model from its device rows: curves of `recommended` when it has
/// them, else of the CPU reference device, else of the first scored device.
pub fn advise(
    devices: &[DeviceResult],
    recommended: Option<&str>,
    objective: Objective,
) -> Option<ThresholdAdvice> {
    let reference = super::REFERENCE_DEVICES.map(|d| d.to_string());
    let chosen = recommended
        .and_then(|r| {
            devices
                .iter()
                .find(|d| d.device == r && sweep_of(d).is_some())
        })
        .or_else(|| {
            reference.iter().find_map(|r| {
                devices
                    .iter()
                    .find(|d| d.device == *r && sweep_of(d).is_some())
            })
        })
        .or_else(|| devices.iter().find(|d| sweep_of(d).is_some()))?;
    let sweep = sweep_of(chosen)?;
    let groups = |cs: &[Curve]| -> Vec<GroupPick> {
        cs.iter().map(|c| GroupPick::of(c, objective)).collect()
    };
    Some(ThresholdAdvice {
        objective: objective.to_string(),
        device: chosen.device.clone(),
        relative: sweep.overall.relative,
        configured: sweep.overall.configured,
        best: sweep.overall.best(objective),
        alternatives: Objective::STANDARD
            .iter()
            .filter_map(|o| sweep.overall.best(*o))
            .collect(),
        curve: sweep.overall.points.clone(),
        exact: sweep.overall.exact.clone(),
        by_dataset: groups(&sweep.by_dataset),
        by_tag: groups(&sweep.by_tag),
        per_class: groups(&sweep.per_class),
        by_device: devices
            .iter()
            .filter_map(|d| {
                let s = sweep_of(d)?;
                Some(DevicePick {
                    device: d.device.clone(),
                    best: s.overall.best(objective),
                })
            })
            .collect(),
        roc: sweep.roc.clone(),
        now: None,
    })
}

/// Rows of the compact threshold table: 0.20 .. 0.80, plus the configured and best thresholds
/// when outside that range or off the grid.
pub fn table_points(curve: &[ThresholdPoint], extra: &[ThresholdPoint]) -> Vec<ThresholdPoint> {
    let mut v: Vec<ThresholdPoint> = curve
        .iter()
        .filter(|p| p.threshold >= 0.2 - 1e-6 && p.threshold <= 0.8 + 1e-6)
        .copied()
        .collect();
    for e in extra {
        if !v.iter().any(|p| (p.threshold - e.threshold).abs() < 1e-6) {
            v.push(*e);
        }
    }
    v.sort_by(|a, b| a.threshold.total_cmp(&b.threshold));
    v
}

/// Advice whose best threshold is `t` (tests of the apply paths).
#[cfg(test)]
pub(crate) fn test_advice(t: f32) -> ThresholdAdvice {
    use super::metrics::Counts;
    let p = |t: f32| {
        ThresholdPoint::new(
            t,
            Counts {
                tp: 3,
                fp: 1,
                fn_: 1,
            },
            2,
        )
    };
    ThresholdAdvice {
        objective: "f1".into(),
        device: "openvino:cpu".into(),
        relative: false,
        configured: p(0.5),
        best: Some(Pick {
            objective: "f1".into(),
            threshold: t,
            point: p(t),
            met: true,
            note: None,
            exact_threshold: Some(t),
            exact_score: p(t).f1,
            plateau: Some([t, t]),
            relative: false,
        }),
        alternatives: vec![],
        curve: super::metrics::SWEEP_THRESHOLDS
            .iter()
            .map(|&t| p(t))
            .collect(),
        exact: vec![],
        by_dataset: vec![],
        by_tag: vec![],
        per_class: vec![],
        by_device: vec![],
        roc: None,
        now: None,
    }
}

#[cfg(test)]
mod tests;
