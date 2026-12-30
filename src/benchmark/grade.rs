//! Letter grades for a model on a device.
//!
//! - **Accuracy** from the accuracy score of the configured [`AccuracyMetric`]
//!   (`benchmark.accuracy_metric`):
//!   - `ap50` (default): AP@0.5 over the scored CCTV classes, blended with small-object recall
//!     when the images have small objects
//!     (`score = (1 - SMALL_RECALL_WEIGHT) * AP50 + SMALL_RECALL_WEIGHT * small recall`), against
//!     [`ACCURACY_THRESHOLDS`]: A >= 0.70, B >= 0.60, C >= 0.50, D >= 0.40, else F.
//!   - `roc_auc`: the macro frame-level ROC AUC (see [`super::roc`]: does a frame with an object
//!     score higher than a frame without?), against [`ROC_AUC_THRESHOLDS`]: A >= 0.95,
//!     B >= 0.90, C >= 0.80, D >= 0.70, else F (0.5 is chance). There is no small-object
//!     component: a frame-level alert has no object size, and small objects already lower the
//!     scores of the frames they are in.
//! - **Speed** from the full-request p50 (decode + preprocess + inference + postprocess) against
//!   [`SPEED_THRESHOLDS_MS`]: A < 50 ms, B < 100, C < 200, D < 400, else F.
//! - **Overall**: the weighted mean of the grade points (A = 4 .. F = 0), default 60% accuracy /
//!   40% speed (config `benchmark.weights`), back to a letter at 3.5 / 2.5 / 1.5 / 0.5. Without
//!   an accuracy score the overall grade is the speed grade.

use serde::{Deserialize, Serialize};

/// Accuracy score lower bounds of A, B, C, D (AP50 metric).
pub const ACCURACY_THRESHOLDS: [f64; 4] = [0.70, 0.60, 0.50, 0.40];
/// Macro frame ROC AUC lower bounds of A, B, C, D (ROC AUC metric).
pub const ROC_AUC_THRESHOLDS: [f64; 4] = [0.95, 0.90, 0.80, 0.70];

/// What the accuracy grade (and the ranking, and the device recommendation's accuracy tie) is
/// computed from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, Hash)]
pub enum AccuracyMetric {
    /// AP@0.5 (box level) blended with small-object recall.
    #[default]
    #[serde(rename = "ap50")]
    Ap50,
    /// Macro frame-level ROC AUC.
    #[serde(rename = "roc_auc")]
    RocAuc,
}

impl AccuracyMetric {
    pub const ALL: [AccuracyMetric; 2] = [AccuracyMetric::Ap50, AccuracyMetric::RocAuc];

    /// `ap50` / `roc_auc`.
    pub fn as_str(self) -> &'static str {
        match self {
            AccuracyMetric::Ap50 => "ap50",
            AccuracyMetric::RocAuc => "roc_auc",
        }
    }

    /// "AP50" / "ROC AUC".
    pub fn label(self) -> &'static str {
        match self {
            AccuracyMetric::Ap50 => "AP50",
            AccuracyMetric::RocAuc => "ROC AUC",
        }
    }

    /// Grade lower bounds of A, B, C, D.
    pub fn thresholds(self) -> &'static [f64; 4] {
        match self {
            AccuracyMetric::Ap50 => &ACCURACY_THRESHOLDS,
            AccuracyMetric::RocAuc => &ROC_AUC_THRESHOLDS,
        }
    }

    /// Whether `score` is above what a model gets that finds nothing: 0 for AP50; 0.5 for the ROC
    /// AUC, where every frame then has the same score and each tie counts one half (as for one
    /// that guesses). A mean of such halves may miss 0.5 in its last digit.
    pub fn above_nothing(self, score: f64) -> bool {
        let nothing = match self {
            AccuracyMetric::Ap50 => 0.0,
            AccuracyMetric::RocAuc => 0.5,
        };
        score > nothing + 1e-9
    }

    /// Scores this close to a model's best count as equally accurate when picking its device
    /// (numeric noise between devices that agree): 0.015 AP50, 0.01 AUC (the AUC's useful range,
    /// 0.5 .. 1, is half as wide).
    pub fn tie(self) -> f64 {
        match self {
            AccuracyMetric::Ap50 => 0.015,
            AccuracyMetric::RocAuc => 0.01,
        }
    }

    /// The configured device is kept when its score is within this of the best (and its speed
    /// within the noise margin).
    pub fn keep_tie(self) -> f64 {
        match self {
            AccuracyMetric::Ap50 => 0.01,
            AccuracyMetric::RocAuc => 0.005,
        }
    }
}

impl std::fmt::Display for AccuracyMetric {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for AccuracyMetric {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_")
            .as_str()
        {
            "ap50" | "ap" | "map50" | "" => Ok(AccuracyMetric::Ap50),
            "roc_auc" | "auc" | "rocauc" | "roc" => Ok(AccuracyMetric::RocAuc),
            _ => Err(format!("accuracy metric '{s}': use ap50 or roc_auc")),
        }
    }
}
/// Full-request p50 upper bounds (ms, exclusive) of A, B, C, D.
pub const SPEED_THRESHOLDS_MS: [f64; 4] = [50.0, 100.0, 200.0, 400.0];
/// Share of small-object recall in the accuracy score (when there are small objects).
pub(crate) const SMALL_RECALL_WEIGHT: f64 = 0.2;
/// Default share of accuracy in the overall grade (speed gets the rest).
pub(crate) const DEFAULT_ACCURACY_WEIGHT: f64 = 0.6;
/// Overall-points lower bounds of A, B, C, D.
const OVERALL_THRESHOLDS: [f64; 4] = [3.5, 2.5, 1.5, 0.5];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Hash)]
pub enum Grade {
    A,
    B,
    C,
    D,
    F,
}

impl Grade {
    const ALL: [Grade; 5] = [Grade::A, Grade::B, Grade::C, Grade::D, Grade::F];

    pub fn points(self) -> f64 {
        match self {
            Grade::A => 4.0,
            Grade::B => 3.0,
            Grade::C => 2.0,
            Grade::D => 1.0,
            Grade::F => 0.0,
        }
    }

    pub fn letter(self) -> &'static str {
        match self {
            Grade::A => "A",
            Grade::B => "B",
            Grade::C => "C",
            Grade::D => "D",
            Grade::F => "F",
        }
    }

    /// Grade of a higher-is-better value against descending lower bounds.
    fn at_least(v: f64, bounds: &[f64; 4]) -> Self {
        bounds
            .iter()
            .zip(Self::ALL)
            .find(|(b, _)| v >= **b)
            .map_or(Grade::F, |(_, g)| g)
    }

    /// Grade of an accuracy score of `metric`.
    pub fn accuracy_for(metric: AccuracyMetric, score: f64) -> Self {
        Self::at_least(score, metric.thresholds())
    }

    pub fn speed(p50_ms: f64) -> Self {
        SPEED_THRESHOLDS_MS
            .iter()
            .zip(Self::ALL)
            .find(|(b, _)| p50_ms < **b)
            .map_or(Grade::F, |(_, g)| g)
    }

    pub fn from_points(p: f64) -> Self {
        Self::at_least(p, &OVERALL_THRESHOLDS)
    }
}

impl std::fmt::Display for Grade {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.letter())
    }
}

/// Accuracy vs speed weights of the overall grade (normalized when used).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Weights {
    pub accuracy: f64,
    pub speed: f64,
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            accuracy: DEFAULT_ACCURACY_WEIGHT,
            speed: 1.0 - DEFAULT_ACCURACY_WEIGHT,
        }
    }
}

impl Weights {
    /// Accuracy share in 0..=1 (the default when both weights are 0 or invalid).
    pub fn accuracy_share(&self) -> f64 {
        let (a, s) = (self.accuracy.max(0.0), self.speed.max(0.0));
        if !(a + s).is_finite() || a + s <= 0.0 {
            DEFAULT_ACCURACY_WEIGHT
        } else {
            a / (a + s)
        }
    }
}

/// Accuracy score: AP@0.5 blended with small-object recall (see the module docs).
pub(crate) fn accuracy_score(ap50: f64, small_recall: Option<f64>) -> f64 {
    match small_recall {
        Some(r) => (1.0 - SMALL_RECALL_WEIGHT) * ap50 + SMALL_RECALL_WEIGHT * r,
        None => ap50,
    }
}

/// Stand-in for a p50 that is not a finite number (serde_json writes those as `null`).
const NO_P50_MS: f64 = f64::MAX;

fn no_p50() -> f64 {
    NO_P50_MS
}

fn p50_or_sentinel<'de, D: serde::Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    Ok(Option::<f64>::deserialize(d)?
        .filter(|v| v.is_finite())
        .unwrap_or(NO_P50_MS))
}

/// The grades of one model on one device.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Grades {
    pub accuracy: Option<Grade>,
    pub accuracy_score: Option<f64>,
    pub speed: Grade,
    /// Full-request p50 the speed grade is based on. `f64::MAX` stands for a non-finite p50
    /// (graded F); a stored `null` loads as that sentinel.
    #[serde(default = "no_p50", deserialize_with = "p50_or_sentinel")]
    pub p50_ms: f64,
    pub overall: Grade,
    /// Weighted grade points, 0..4 (ranking key).
    pub overall_points: f64,
    /// Accuracy was measured against pseudo ground truth.
    #[serde(default)]
    pub relative: bool,
    /// What `accuracy_score` is (results of older versions: AP50).
    #[serde(default)]
    pub metric: AccuracyMetric,
}

impl Grades {
    /// Grades with an AP50 accuracy score.
    pub fn new(accuracy_score: Option<f64>, p50_ms: f64, weights: Weights, relative: bool) -> Self {
        Self::with_metric(
            AccuracyMetric::Ap50,
            accuracy_score,
            p50_ms,
            weights,
            relative,
        )
    }

    /// Grades with an accuracy score of `metric`.
    pub fn with_metric(
        metric: AccuracyMetric,
        accuracy_score: Option<f64>,
        p50_ms: f64,
        weights: Weights,
        relative: bool,
    ) -> Self {
        // Non-finite values would round-trip through benchmark.json as `null`: a NaN/inf p50
        // becomes the F-graded sentinel, a NaN/inf score means "unscored".
        let p50_ms = if p50_ms.is_finite() {
            p50_ms
        } else {
            NO_P50_MS
        };
        let accuracy_score = accuracy_score.filter(|s| s.is_finite());
        let speed = Grade::speed(p50_ms);
        let accuracy = accuracy_score.map(|s| Grade::accuracy_for(metric, s));
        let points = match accuracy {
            Some(a) => {
                let w = weights.accuracy_share();
                w * a.points() + (1.0 - w) * speed.points()
            }
            None => speed.points(),
        };
        Self {
            accuracy,
            accuracy_score,
            speed,
            p50_ms,
            overall: Grade::from_points(points),
            overall_points: points,
            relative,
            metric,
        }
    }

    /// Ranking order: overall points, then accuracy score, then speed (best first).
    pub fn rank_cmp(a: &Grades, b: &Grades) -> std::cmp::Ordering {
        // Unscored (no class of the model in the datasets) ranks after every scored entry: its
        // overall grade is speed alone.
        a.accuracy
            .is_none()
            .cmp(&b.accuracy.is_none())
            .then_with(|| b.overall_points.total_cmp(&a.overall_points))
            .then_with(|| {
                b.accuracy_score
                    .unwrap_or(-1.0)
                    .total_cmp(&a.accuracy_score.unwrap_or(-1.0))
            })
            .then_with(|| a.p50_ms.total_cmp(&b.p50_ms))
    }
}

#[cfg(test)]
mod tests;
