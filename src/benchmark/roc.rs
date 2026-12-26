//! Frame-level (image-level) ROC: how well a model's per-frame confidence separates frames that
//! contain an object of a class from frames that do not, which is the decision Blue Iris makes
//! per frame (alert or not). Box-level ROC is undefined for detection (there are no true
//! negative boxes), so the samples are frames.
//!
//! For each scored class `c` (the [`super::metrics::ClassMap`] classes, so `vehicle` stands for
//! car/truck/bus ground truth and bird species for `bird`), every image is one binary sample:
//!
//! - **positive** when it has at least one non-ignored ground-truth box of `c`;
//! - **negative** when it has no ground truth of `c` at all;
//! - **excluded** when its only boxes of `c` are `ignore` regions (crowd, pseudo ground truth
//!   between 0.3 and 0.5), and for classes its dataset does not annotate (`scored_labels`).
//!
//! The sample's score is the highest confidence of a prediction of `c` in the image, from the
//! stored low-threshold pass ([`super::EVAL_CONFIDENCE`], 0.05); an image without a prediction
//! of `c` scores 0, below every threshold. Scores under 0.05 are therefore unknown (clipped to
//! 0), which ties those negatives and positives at the bottom and can only understate the AUC
//! slightly.
//!
//! The AUC is exact: the Mann-Whitney U statistic over the samples (a positive scoring above a
//! negative counts 1, a tie 0.5), divided by `positives * negatives` ([`auc`]); this equals the
//! trapezoidal area under the ROC curve through every distinct score. It is undefined (None)
//! without positives or without negatives. Reported per class, as the macro mean (the headline
//! `roc_auc`) and micro (all class samples pooled). The macro mean follows the class-average rule
//! of AP ([`super::metrics::supported`]): it averages the classes with a defined AUC and at least
//! [`super::metrics::MIN_CLASS_GT`] positive frames, else (none has) every class with a defined
//! AUC; [`FrameRoc::auc_basis`] names them, [`FrameRoc::auc_all`] keeps the mean over every
//! defined class.
//!
//! The alert decision at a confidence threshold `t` is "max confidence >= t": frame TPR (alert
//! rate on positive frames) and FPR (false-alert rate on negative frames) at `t` come from the
//! same samples ([`FrameSteps`]), pooled over classes for a single threshold
//! ([`super::metrics::ThresholdPoint::frame`], drawn with the ROC curve). The threshold
//! objectives `youden` and `fpr:<x>` and the rates shown beside their picks use one sample per
//! frame instead ([`super::metrics::SweepImage::alert_sample`],
//! [`super::metrics::ThresholdPoint::per_frame`]): pooled, every frame without a dog would be a
//! negative, and the rare classes' negatives would decide the FPR.

use serde::{Deserialize, Serialize};

use super::metrics::{ApBasis, EvalImage};

/// Points of a stored (decimated) ROC curve.
pub const ROC_POINTS: usize = 100;

/// One frame sample of one class.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameSample {
    /// Scored class.
    pub class: String,
    pub positive: bool,
    /// Highest confidence of a prediction of the class in the frame (0 = none).
    pub score: f32,
    /// A run with serving rules ([`super::metrics::PredBox::window`]): the thresholds at which
    /// the frame has a prediction of the class, as disjoint `(after, until]` stretches; None for
    /// a plain run (it does exactly when `score >= t`). The rates at a threshold
    /// ([`FrameSteps`]) follow them; the AUC ranks by `score`.
    pub spans: Option<Vec<(f32, f32)>>,
}

/// The frame samples of one image (labels in the scored label space) for `classes`, the
/// classes annotated in its dataset. Classes whose only boxes are ignore regions are excluded.
pub fn frame_samples(img: &EvalImage, classes: &[String]) -> Vec<FrameSample> {
    classes
        .iter()
        .filter_map(|c| {
            let positive = img.gt.iter().any(|g| !g.ignore && g.label == *c);
            let any = img.gt.iter().any(|g| g.label == *c);
            if any && !positive {
                return None;
            }
            let mine = || img.preds.iter().filter(|p| p.label == *c);
            let score = mine().map(|p| p.confidence).fold(0.0f32, f32::max);
            let spans = mine()
                .any(|p| p.window.is_some())
                .then(|| super::metrics::union_spans(mine().map(|p| p.span()).collect()));
            Some(FrameSample {
                class: c.clone(),
                positive,
                score,
                spans,
            })
        })
        .collect()
}

/// Exact ROC AUC of `(score, positive)` samples by the Mann-Whitney U statistic: the share of
/// (positive, negative) pairs where the positive scores higher, ties counting one half. None
/// without positives or without negatives.
pub fn auc(samples: &[(f32, bool)]) -> Option<f64> {
    let pos = samples.iter().filter(|s| s.1).count();
    let neg = samples.len() - pos;
    if pos == 0 || neg == 0 {
        return None;
    }
    let mut s: Vec<(f32, bool)> = samples.to_vec();
    s.sort_by(|a, b| a.0.total_cmp(&b.0));
    // U = sum over positives of (negatives below + half the negatives tied with it), computed
    // per group of equal scores; twice U is an integer, so the sum is exact in f64.
    let mut u2: u128 = 0;
    let mut neg_below: u128 = 0;
    // `chunk_by` with `total_cmp` equality: a NaN score forms its own group instead of
    // looping forever (NaN != NaN).
    for group in s.chunk_by(|a, b| a.0.total_cmp(&b.0).is_eq()) {
        let p = group.iter().filter(|x| x.1).count() as u128;
        let n = group.len() as u128 - p;
        u2 += p * (2 * neg_below + n);
        neg_below += n;
    }
    Some(u2 as f64 / (2.0 * pos as f64 * neg as f64))
}

/// Frame-level counts and rates at one threshold (frames alert when their score >= it).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrameRates {
    /// Positive frames that alert.
    pub tp: usize,
    /// Negative frames that alert (false alerts).
    pub fp: usize,
    pub positives: usize,
    pub negatives: usize,
    /// Alert rate on positive frames (None without positives).
    pub tpr: Option<f64>,
    /// False-alert rate on negative frames (None without negatives).
    pub fpr: Option<f64>,
}

impl FrameRates {
    pub fn new(tp: usize, fp: usize, positives: usize, negatives: usize) -> Self {
        Self {
            tp,
            fp,
            positives,
            negatives,
            tpr: (positives > 0).then(|| tp as f64 / positives as f64),
            fpr: (negatives > 0).then(|| fp as f64 / negatives as f64),
        }
    }

    /// Youden's J, TPR - FPR (None when either is undefined).
    pub fn youden(&self) -> Option<f64> {
        Some(self.tpr? - self.fpr?)
    }
}

/// Cumulative frame counts at every distinct score (descending): TPR and FPR only change there.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FrameSteps {
    pub positives: usize,
    pub negatives: usize,
    /// `(score, TP, FP)` with every frame at or above `score` alerting, by descending score
    /// (one entry per distinct score, frames without a prediction at score 0).
    pub steps: Vec<(f32, usize, usize)>,
}

impl FrameSteps {
    /// None without samples.
    pub fn new<'a>(samples: impl IntoIterator<Item = &'a FrameSample>) -> Option<Self> {
        let samples: Vec<&FrameSample> = samples.into_iter().collect();
        if samples.iter().all(|s| s.spans.is_none()) {
            return Self::of_pairs(samples.iter().map(|s| (s.score, s.positive)).collect());
        }
        let plain: Vec<[(f32, f32); 1]> = samples
            .iter()
            .map(|s| [(f32::NEG_INFINITY, s.score)])
            .collect();
        Self::of_spans(
            samples
                .iter()
                .zip(&plain)
                .map(|(s, p)| (s.spans.as_deref().unwrap_or(p), s.positive))
                .collect(),
        )
    }

    /// The steps of frames alerting on disjoint `(after, until]` stretches of thresholds
    /// (`(spans, positive)` per frame; a plain frame's is `[(-inf, score)]`, which gives
    /// [`Self::of_pairs`]'s steps). A frame adds 1 from each `until` down and takes it back at
    /// its `after`, so the counts at `t` are the frames with a stretch holding `t`. None
    /// without frames.
    pub fn of_spans(v: Vec<(&[(f32, f32)], bool)>) -> Option<Self> {
        if v.is_empty() {
            return None;
        }
        let positives = v.iter().filter(|s| s.1).count();
        let mut entries: Vec<(f32, bool, i64)> = Vec::new();
        for (spans, p) in &v {
            for &(a, u) in *spans {
                entries.push((u, *p, 1));
                if a.is_finite() {
                    entries.push((a, *p, -1));
                }
            }
        }
        entries.sort_by(|a, b| b.0.total_cmp(&a.0));
        let count = |n: i64| usize::try_from(n.max(0)).unwrap_or(usize::MAX);
        let mut steps = Vec::new();
        let (mut tp, mut fp) = (0i64, 0i64);
        for (i, &(c, p, w)) in entries.iter().enumerate() {
            if p {
                tp += w;
            } else {
                fp += w;
            }
            if entries.get(i + 1).is_none_or(|n| n.0 != c) {
                steps.push((c, count(tp), count(fp)));
            }
        }
        Some(Self {
            positives,
            negatives: v.len() - positives,
            steps,
        })
    }

    /// The steps of `(score, positive)` samples; None without samples.
    pub fn of_pairs(mut v: Vec<(f32, bool)>) -> Option<Self> {
        if v.is_empty() {
            return None;
        }
        v.sort_by(|a, b| b.0.total_cmp(&a.0));
        let positives = v.iter().filter(|s| s.1).count();
        let mut steps = Vec::new();
        let (mut tp, mut fp) = (0, 0);
        for (i, &(c, p)) in v.iter().enumerate() {
            if p {
                tp += 1;
            } else {
                fp += 1;
            }
            if v.get(i + 1).is_none_or(|n| n.0 != c) {
                steps.push((c, tp, fp));
            }
        }
        Some(Self {
            positives,
            negatives: v.len() - positives,
            steps,
        })
    }

    /// Rates when frames scoring at or above `t` alert.
    pub fn rates_at(&self, t: f32) -> FrameRates {
        let n = self.steps.partition_point(|s| s.0 >= t);
        let (tp, fp) = n
            .checked_sub(1)
            .and_then(|i| self.steps.get(i))
            .map_or((0, 0), |s| (s.1, s.2));
        FrameRates::new(tp, fp, self.positives, self.negatives)
    }

    /// The ROC curve: one point per distinct score, by descending threshold (rising FPR / TPR),
    /// ending at (1, 1); (0, 0) is implied. Thinned to at most `max` points keeping the ends.
    pub fn curve(&self, max: usize) -> Vec<RocPoint> {
        if self.positives == 0 || self.negatives == 0 {
            return Vec::new();
        }
        let pts: Vec<RocPoint> = self
            .steps
            .iter()
            .map(|&(t, tp, fp)| RocPoint {
                threshold: t,
                tpr: tp as f64 / self.positives as f64,
                fpr: fp as f64 / self.negatives as f64,
            })
            .collect();
        thin(pts, max)
    }

    /// The trapezoidal area under the full curve (the tests' check that it equals [`auc`]).
    #[cfg(test)]
    pub fn trapezoid_auc(&self) -> Option<f64> {
        if self.positives == 0 || self.negatives == 0 {
            return None;
        }
        let (mut area, mut x, mut y) = (0.0, 0.0, 0.0);
        for &(_, tp, fp) in &self.steps {
            let nx = fp as f64 / self.negatives as f64;
            let ny = tp as f64 / self.positives as f64;
            area += (nx - x) * (y + ny) / 2.0;
            x = nx;
            y = ny;
        }
        Some(area)
    }
}

/// Keep at most `max` points of `pts`, evenly by index, keeping the first and the last.
fn thin<T: Copy>(pts: Vec<T>, max: usize) -> Vec<T> {
    if pts.len() <= max || max < 2 {
        return pts;
    }
    let last = pts.len() - 1;
    // (i * last + (max-1)/2) / (max-1) <= last for i < max, so every index is in bounds.
    (0..max)
        .filter_map(|i| pts.get((i * last + (max - 1) / 2) / (max - 1)).copied())
        .collect()
}

/// One point of a ROC curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RocPoint {
    /// Confidence threshold (frames scoring at or above it alert).
    #[serde(rename = "t")]
    pub threshold: f32,
    pub tpr: f64,
    pub fpr: f64,
}

/// Frame ROC of one class.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassRoc {
    pub class: String,
    /// Frames with the class.
    pub positives: usize,
    /// Frames without it.
    pub negatives: usize,
    pub auc: Option<f64>,
}

/// Frame-level ROC of a set of images.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct FrameRoc {
    /// Macro mean of the per-class AUCs of [`FrameRoc::auc_basis`] (the headline `roc_auc`).
    /// Results of older versions hold the mean over every defined class.
    pub auc: Option<f64>,
    /// AUC over every class's samples pooled.
    pub micro_auc: Option<f64>,
    /// Pooled sample counts (a frame counts once per class).
    pub positives: usize,
    pub negatives: usize,
    pub per_class: Vec<ClassRoc>,
    /// Pooled ROC curve, thinned (absent in summaries that do not chart it).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub curve: Vec<RocPoint>,
    /// The classes `auc` averages; its `min_gt` counts positive frames (frames with the class).
    /// None: results of older versions, or no class with a defined AUC.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auc_basis: Option<ApBasis>,
    /// Macro mean over every class with a defined AUC (None in results of older versions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auc_all: Option<f64>,
}

impl FrameRoc {
    /// The ROC of `samples` over `classes` (in that order), with a pooled curve of at most
    /// `curve_points` points (0 = none).
    pub fn of<'a>(
        samples: impl IntoIterator<Item = &'a FrameSample>,
        classes: &[String],
        curve_points: usize,
    ) -> Self {
        let samples: Vec<&FrameSample> = samples.into_iter().collect();
        let per_class: Vec<ClassRoc> = classes
            .iter()
            .map(|c| {
                let v: Vec<(f32, bool)> = samples
                    .iter()
                    .filter(|s| s.class == *c)
                    .map(|s| (s.score, s.positive))
                    .collect();
                let positives = v.iter().filter(|s| s.1).count();
                ClassRoc {
                    class: c.clone(),
                    positives,
                    negatives: v.len() - positives,
                    auc: auc(&v),
                }
            })
            .filter(|c| c.positives + c.negatives > 0)
            .collect();
        let defined: Vec<&ClassRoc> = per_class.iter().filter(|c| c.auc.is_some()).collect();
        let names: Vec<&str> = defined.iter().map(|c| c.class.as_str()).collect();
        let positives_of: Vec<usize> = defined.iter().map(|c| c.positives).collect();
        let (basis, idx) = ApBasis::of(&names, &positives_of);
        let mean = |v: &[f64]| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
        let every: Vec<f64> = defined.iter().filter_map(|c| c.auc).collect();
        let averaged: Vec<f64> = idx
            .iter()
            .filter_map(|&i| defined.get(i).and_then(|c| c.auc))
            .collect();
        let pooled: Vec<(f32, bool)> = samples
            .iter()
            .filter(|s| classes.contains(&s.class))
            .map(|s| (s.score, s.positive))
            .collect();
        let positives = pooled.iter().filter(|s| s.1).count();
        let curve = if curve_points > 0 {
            FrameSteps::new(
                samples
                    .iter()
                    .copied()
                    .filter(|s| classes.contains(&s.class)),
            )
            .map(|f| f.curve(curve_points))
            .unwrap_or_default()
        } else {
            Vec::new()
        };
        Self {
            auc: mean(&averaged),
            auc_all: mean(&every),
            auc_basis: (!idx.is_empty()).then_some(basis),
            micro_auc: auc(&pooled),
            positives,
            negatives: pooled.len() - positives,
            per_class,
            curve,
        }
    }

    /// The AUC of `class`.
    pub fn class_auc(&self, class: &str) -> Option<f64> {
        self.per_class
            .iter()
            .find(|c| c.class == class)
            .and_then(|c| c.auc)
    }
}

#[cfg(test)]
mod tests;
