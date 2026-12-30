//! The threshold sweep: each image matched once ([`SweepImage`]), then the counts and rates at one
//! confidence threshold ([`sweep_counts`], [`ThresholdPoint`]) or the exact curve over every
//! distinct confidence ([`Breakpoints`]). The module docs of [`super`] say why one matching is
//! enough.

use super::super::roc::{FrameRates, FrameSample, FrameSteps, frame_samples};
use super::{BBox, Counts, EvalImage, PredBox, SMALL_AREA, area, match_image};
use serde::{Deserialize, Serialize};

/// Confidence thresholds of the threshold sweep: 0.05 to 0.95 by 0.05.
pub const SWEEP_THRESHOLDS: [f32; 19] = [
    0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85,
    0.9, 0.95,
];

/// Counts and rates at one confidence threshold (IoU 0.5).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThresholdPoint {
    pub threshold: f32,
    #[serde(flatten)]
    pub counts: Counts,
    /// None without detections.
    pub precision: Option<f64>,
    /// None without ground truth.
    pub recall: Option<f64>,
    /// [`Counts::f_beta`] with beta 1 and 2.
    pub f1: Option<f64>,
    pub f2: Option<f64>,
    /// False positives per image (0 without images).
    pub fp_per_image: f64,
    /// Frame-level alert rates at this threshold over the pooled (frame, class) samples of the
    /// frame ROC ([`super::super::roc`], what its curve is drawn from); None when the curve has no
    /// frame samples (small-object scope, results of older versions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<FrameRates>,
    /// Frame-level alert rates over one sample per frame ([`SweepImage::alert_sample`]): what
    /// the `youden` and `fpr:<x>` objectives and the TPR / FPR shown beside their picks use.
    /// None like `frame` (and in results of older versions, which have `frame` only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_frame: Option<FrameRates>,
    /// False alerts on the empty frames at this threshold (the `recall_at_fa:<N>` objective;
    /// defined as [`AlertStats::empty_frame_alerts`](super::AlertStats::empty_frame_alerts)). None
    /// without empty frames (or frame samples).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub false_alerts: Option<FalseAlerts>,
}

impl ThresholdPoint {
    pub fn new(threshold: f32, counts: Counts, images: usize) -> Self {
        Self {
            threshold,
            counts,
            precision: counts.precision(),
            recall: counts.recall(),
            f1: counts.f_beta(1.0),
            f2: counts.f_beta(2.0),
            fp_per_image: if images == 0 {
                0.0
            } else {
                counts.fp as f64 / images as f64
            },
            frame: None,
            per_frame: None,
            false_alerts: None,
        }
    }

    /// With frame-level rates.
    pub fn with_frame(mut self, frame: Option<FrameRates>) -> Self {
        self.frame = frame;
        self
    }

    /// The frame rates of the frame objectives: [`ThresholdPoint::per_frame`], else (results of
    /// older versions) the pooled [`ThresholdPoint::frame`].
    pub fn alert_rates(&self) -> Option<&FrameRates> {
        self.per_frame.as_ref().or(self.frame.as_ref())
    }

    /// Without any frame-level figure (the group curves' 0.05 grids keep `benchmark.json`
    /// small).
    pub fn without_frames(mut self) -> Self {
        self.frame = None;
        self.per_frame = None;
        self.false_alerts = None;
        self
    }
}

/// False alerts on the empty frames at one threshold: frames with no non-ignored object of a
/// scored class their dataset annotates, alerting when one of their detections of such a class
/// outside every ignore region is at or above the threshold ([`AlertStats`](super::AlertStats)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FalseAlerts {
    pub empty_frames: usize,
    /// Of `empty_frames`, those that alert.
    pub alerts: usize,
}

impl FalseAlerts {
    /// False alerts per 100 empty frames (None without empty frames).
    pub fn per_100(&self) -> Option<f64> {
        (self.empty_frames > 0).then(|| 100.0 * self.alerts as f64 / self.empty_frames as f64)
    }
}

/// A scored prediction after matching, for the threshold sweep.
#[derive(Debug, Clone, PartialEq)]
pub struct SweepPred {
    /// Counted at thresholds `t` with `after < t <= confidence`: a plain run's prediction at
    /// every threshold up to its confidence (`after` = -inf); one of a run with serving rules
    /// ([`PredBox::window`]) once per stretch of thresholds over which its outcome stays the
    /// same ([`SweepImage::with_iou`]).
    pub confidence: f32,
    pub after: f32,
    /// The box's own confidence, whatever stretch it counts on: what a frame ranks by
    /// ([`AlertSample::score`]). Equal to `confidence` on a plain run; a box returned at every
    /// threshold ([`super::Window::ALWAYS`]) has `confidence` 2.
    pub score: f32,
    /// Scored class.
    pub class: String,
    pub tp: bool,
    /// Counts in the small-object scope: a true positive of a small object, or a small false
    /// positive.
    pub small: bool,
}

/// One image matched once (at IoU 0.5) for the threshold sweep: its non-ignored ground truth
/// and its scored (non-ignored) predictions.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SweepImage {
    /// Non-ignored ground truth: (class, small).
    pub gt: Vec<(String, bool)>,
    /// Predictions outside every ignore region (a prediction the matching ignores is left
    /// out).
    pub preds: Vec<SweepPred>,
    /// Classes with an ignore region in the image (deduplicated).
    pub ignored: Vec<String>,
    /// Frame samples of the classes annotated in the image ([`super::super::roc`]); empty unless
    /// added with [`SweepImage::with_frames`].
    pub frames: Vec<FrameSample>,
    /// The scored classes the image's dataset annotates; empty unless added with
    /// [`SweepImage::with_frames`] (then the image gives no [`SweepImage::alert_sample`]).
    pub frame_classes: Vec<String>,
}

/// One frame's alert sample in a scope ([`SweepImage::alert_sample`]).
#[derive(Debug, Clone, PartialEq)]
pub struct AlertSample {
    /// The frame has a non-ignored object of a class in scope.
    pub positive: bool,
    /// Not positive, but it has an ignore region of a class in scope.
    pub ignore_only: bool,
    /// The highest own confidence ([`SweepPred::score`]) of its detections of a class in scope
    /// outside every ignore region (0 without one).
    pub score: f32,
    /// The thresholds `t` at which the frame alerts, as disjoint `(after, until]` stretches
    /// ascending: `[(-inf, score)]` for a plain run (it alerts exactly when `score >= t`), the
    /// union of its predictions' stretches for a run with serving rules.
    pub spans: Vec<(f32, f32)>,
}

impl SweepImage {
    /// Match `img` (predictions at the low evaluation threshold) once; see the module docs for
    /// why every higher threshold follows exactly.
    pub fn of(img: &EvalImage) -> Self {
        Self::with_iou(img, 0.5)
    }

    /// [`SweepImage::of`] with matches at IoU >= `iou`. An image with windowed predictions (a
    /// run with serving rules) is matched once per stretch of thresholds over which the same
    /// boxes are returned ([`windowed_preds`]): greedy matching of what is returned there.
    pub fn with_iou(img: &EvalImage, iou: f32) -> Self {
        let is_small = |b: &BBox| area(b) < SMALL_AREA;
        let preds = if img.preds.iter().any(|p| p.window.is_some()) {
            windowed_preds(img, iou)
        } else {
            let m = match_image(&img.preds, &img.gt, iou);
            img.preds
                .iter()
                .zip(m.pred.iter().zip(&m.pred_gt))
                .filter_map(|(p, (r, j))| {
                    let tp = (*r)?;
                    let small = match j {
                        Some(j) => img.gt.get(*j).is_some_and(|g| is_small(&g.bbox)),
                        None => is_small(&p.bbox),
                    };
                    Some(SweepPred {
                        confidence: p.confidence,
                        after: f32::NEG_INFINITY,
                        score: p.confidence,
                        class: p.label.clone(),
                        tp,
                        small,
                    })
                })
                .collect()
        };
        let mut ignored: Vec<String> = img
            .gt
            .iter()
            .filter(|g| g.ignore)
            .map(|g| g.label.clone())
            .collect();
        ignored.sort();
        ignored.dedup();
        Self {
            gt: img
                .gt
                .iter()
                .filter(|g| !g.ignore)
                .map(|g| (g.label.clone(), is_small(&g.bbox)))
                .collect(),
            preds,
            ignored,
            frames: Vec::new(),
            frame_classes: Vec::new(),
        }
    }

    /// With the frame samples of `img` for `classes` (the scored classes its dataset
    /// annotates): the per-class samples of the frame ROC and the classes of
    /// [`SweepImage::alert_sample`].
    pub fn with_frames(mut self, img: &EvalImage, classes: &[String]) -> Self {
        self.frames = frame_samples(img, classes);
        self.frame_classes = classes.to_vec();
        self
    }

    /// The frame as one alert sample over the classes of `scope` its dataset annotates (None:
    /// it annotates none of them, the small-object scope, or no frame classes were added). A
    /// prediction's match does not depend on the threshold (greedy matching, see the module
    /// docs), and neither does a prediction falling in an ignore region; so "the frame alerts
    /// at `t`" is exactly "`score >= t`" on a plain run, for empty frames and frames with objects
    /// alike; with serving rules it is what `spans` says.
    pub fn alert_sample(&self, scope: SweepScope) -> Option<AlertSample> {
        if matches!(scope, SweepScope::Small) {
            return None;
        }
        let in_scope = |c: &str| scope.gt(c, false) && self.frame_classes.iter().any(|f| f == c);
        if !self.frame_classes.iter().any(|c| scope.gt(c, false)) {
            return None;
        }
        let positive = self.gt.iter().any(|(c, _)| in_scope(c));
        let mine = || self.preds.iter().filter(|p| in_scope(&p.class));
        let spans = union_spans(mine().map(|p| (p.after, p.confidence)).collect());
        Some(AlertSample {
            positive,
            ignore_only: !positive && self.ignored.iter().any(|c| in_scope(c)),
            score: mine().map(|p| p.score).fold(0.0f32, f32::max),
            spans: if spans.is_empty() {
                vec![(f32::NEG_INFINITY, 0.0)]
            } else {
                spans
            },
        })
    }
}

/// The sweep predictions of an image with windowed predictions ([`PredBox::window`]). The
/// returned boxes change only at their windows' ends, so between two consecutive ends
/// (`(lower, t]`) the same boxes are returned at every threshold: they are matched as a
/// run at `t` would match them ([`match_image`]), and each scored one counts on that stretch
/// (extended over the stretches above while its outcome, TP or FP and small or not, stays the
/// same). Exact at every threshold, not only on a grid.
#[allow(
    clippy::indexing_slicing,
    reason = "every index comes from enumerate() over the slice it indexes; `open` and `next` have \
              img.preds.len() entries, `out` indices come from its own pushes"
)]
fn windowed_preds(img: &EvalImage, iou: f32) -> Vec<SweepPred> {
    let is_small = |b: &BBox| area(b) < SMALL_AREA;
    let mut keys: Vec<f32> = img
        .preds
        .iter()
        .flat_map(|p| {
            let (a, u) = p.span();
            [a, u]
        })
        .filter(|k| k.is_finite())
        .collect();
    keys.sort_by(f32::total_cmp);
    keys.dedup();
    let n = img.preds.len();
    let mut out: Vec<SweepPred> = Vec::new();
    // Per prediction: its entry on the stretch just below (index into `out`, TP, small).
    let mut open: Vec<Option<(usize, bool, bool)>> = vec![None; n];
    let mut lower = f32::NEG_INFINITY;
    for &t in &keys {
        let idx: Vec<usize> = (0..n).filter(|&i| img.preds[i].at(t)).collect();
        let present: Vec<PredBox> = idx.iter().map(|&i| img.preds[i].clone()).collect();
        let m = match_image(&present, &img.gt, iou);
        let mut next: Vec<Option<(usize, bool, bool)>> = vec![None; n];
        for (k, &i) in idx.iter().enumerate() {
            let Some(tp) = m.pred[k] else {
                continue;
            };
            let small = match m.pred_gt[k] {
                Some(j) => img.gt.get(j).is_some_and(|g| is_small(&g.bbox)),
                None => is_small(&present[k].bbox),
            };
            next[i] = Some(match open[i] {
                Some((e, otp, osmall)) if otp == tp && osmall == small => {
                    out[e].confidence = t;
                    (e, tp, small)
                }
                _ => {
                    out.push(SweepPred {
                        confidence: t,
                        after: lower,
                        score: present[k].confidence,
                        class: present[k].label.clone(),
                        tp,
                        small,
                    });
                    (out.len() - 1, tp, small)
                }
            });
        }
        open = next;
        lower = t;
    }
    out
}

/// The union of `(after, until]` stretches as disjoint stretches, ascending (empty ones
/// dropped; touching ones joined).
pub(crate) fn union_spans(mut v: Vec<(f32, f32)>) -> Vec<(f32, f32)> {
    v.retain(|(a, u)| a < u);
    v.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out: Vec<(f32, f32)> = Vec::new();
    for (a, u) in v {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(u),
            _ => out.push((a, u)),
        }
    }
    out
}

/// Which objects and predictions a curve counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepScope<'a> {
    /// Every scored class.
    All,
    /// One scored class.
    Class(&'a str),
    /// Small objects (< 32x32 px): recall over small ground truth; a true positive of a larger
    /// object is not counted, and a false positive only when its box is small (COCO's area
    /// range rule).
    Small,
}

impl SweepScope<'_> {
    fn gt(&self, class: &str, small: bool) -> bool {
        match self {
            SweepScope::All => true,
            SweepScope::Class(c) => *c == class,
            SweepScope::Small => small,
        }
    }

    fn pred(&self, p: &SweepPred) -> bool {
        self.gt(&p.class, p.small)
    }

    /// Frame samples in scope: every class, or one; none for small objects (a frame-level
    /// alert has no object size).
    fn frame(&self, f: &FrameSample) -> bool {
        match self {
            SweepScope::All => true,
            SweepScope::Class(c) => *c == f.class,
            SweepScope::Small => false,
        }
    }
}

/// A running count of `+1` / `-1` entries as a count (never below 0: an entry's `-1` sorts
/// below its `+1`).
fn count(n: i64) -> usize {
    usize::try_from(n.max(0)).unwrap_or(usize::MAX)
}

/// Counts over `images` at `threshold` (the predictions counted there: confidence >=
/// `threshold`, and above their `after`).
pub fn sweep_counts(images: &[&SweepImage], scope: SweepScope, threshold: f32) -> Counts {
    let mut c = Counts::default();
    for img in images {
        let npos = img.gt.iter().filter(|(l, s)| scope.gt(l, *s)).count();
        let mut tp = 0;
        for p in img
            .preds
            .iter()
            .filter(|p| p.after < threshold && p.confidence >= threshold && scope.pred(p))
        {
            if p.tp {
                tp += 1;
            } else {
                c.fp += 1;
            }
        }
        c.tp += tp;
        c.fn_ += npos - tp;
    }
    c
}

/// The curve over `thresholds` (the tests' check of [`sweep_counts`]).
#[cfg(test)]
pub fn threshold_curve(
    images: &[&SweepImage],
    scope: SweepScope,
    thresholds: &[f32],
) -> Vec<ThresholdPoint> {
    thresholds
        .iter()
        .map(|&t| ThresholdPoint::new(t, sweep_counts(images, scope, t), images.len()))
        .collect()
}

/// Cumulative counts at every distinct prediction confidence of a scope: precision, recall
/// and F only change at those values, so this is the exact curve. Built with one sort and one
/// pass with running TP / FP counts (FN = scored ground truth - TP; predictions in ignore
/// regions are not in [`SweepImage::preds`]).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Breakpoints {
    /// Scored (non-ignored) ground truth in the scope.
    pub npos: usize,
    pub images: usize,
    /// `(confidence, TP, FP)` with every prediction at or above `confidence`, by descending
    /// confidence (one entry per distinct confidence).
    pub steps: Vec<(f32, usize, usize)>,
    /// Frame-level steps of the scope's frame samples, pooled over classes (None without
    /// samples).
    pub frames: Option<FrameSteps>,
    /// Frame-level steps over one sample per frame ([`SweepImage::alert_sample`]): positive
    /// with an object in scope, negative without (frames whose only boxes in scope are ignore
    /// regions are left out). None without samples.
    pub per_frame: Option<FrameSteps>,
    /// The empty frames' alert scores as negative samples (frames without an object in scope,
    /// ignore-only frames included): [`ThresholdPoint::false_alerts`]. None without samples.
    pub empty: Option<FrameSteps>,
}

impl Breakpoints {
    pub fn new(images: &[&SweepImage], scope: SweepScope) -> Self {
        // (threshold, TP, +1 / -1): a prediction counts from its confidence down to just
        // above its `after` (a plain run's: down to every threshold).
        let mut preds: Vec<(f32, bool, i64)> = Vec::new();
        let mut npos = 0;
        for img in images {
            npos += img.gt.iter().filter(|(l, s)| scope.gt(l, *s)).count();
            for p in img.preds.iter().filter(|p| scope.pred(p)) {
                preds.push((p.confidence, p.tp, 1));
                if p.after.is_finite() {
                    preds.push((p.after, p.tp, -1));
                }
            }
        }
        preds.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut steps: Vec<(f32, usize, usize)> = Vec::new();
        let (mut tp, mut fp) = (0i64, 0i64);
        for (i, &(c, is_tp, w)) in preds.iter().enumerate() {
            if is_tp {
                tp += w;
            } else {
                fp += w;
            }
            // Close the step after the last prediction of this confidence.
            if preds.get(i + 1).is_none_or(|n| n.0 != c) {
                steps.push((c, count(tp), count(fp)));
            }
        }
        let frames = FrameSteps::new(
            images
                .iter()
                .flat_map(|i| i.frames.iter())
                .filter(|f| scope.frame(f)),
        );
        let samples: Vec<AlertSample> = images
            .iter()
            .filter_map(|i| i.alert_sample(scope))
            .collect();
        // Some (with no sample) whenever there are pooled samples, so an old point's pooled
        // rates are never taken for these ([`ThresholdPoint::alert_rates`]).
        let per_frame = FrameSteps::of_spans(
            samples
                .iter()
                .filter(|a| a.positive || !a.ignore_only)
                .map(|a| (a.spans.as_slice(), a.positive))
                .collect(),
        )
        .or_else(|| frames.as_ref().map(|_| FrameSteps::default()));
        let empty = FrameSteps::of_spans(
            samples
                .iter()
                .filter(|a| !a.positive)
                .map(|a| (a.spans.as_slice(), false))
                .collect(),
        );
        Self {
            npos,
            images: images.len(),
            steps,
            frames,
            per_frame,
            empty,
        }
    }

    /// Pooled frame rates at `t` (None without frame samples).
    pub fn frame_at(&self, t: f32) -> Option<FrameRates> {
        self.frames.as_ref().map(|f| f.rates_at(t))
    }

    /// Frame rates at `t` over one sample per frame (None without samples).
    pub fn per_frame_at(&self, t: f32) -> Option<FrameRates> {
        self.per_frame.as_ref().map(|f| f.rates_at(t))
    }

    /// False alerts on the empty frames at `t` (None without frame samples).
    pub fn false_alerts_at(&self, t: f32) -> Option<FalseAlerts> {
        self.empty.as_ref().map(|e| FalseAlerts {
            empty_frames: e.negatives,
            alerts: e.rates_at(t).fp,
        })
    }

    /// Counts with the predictions at or above `t` (binary search over the steps).
    pub fn counts_at(&self, t: f32) -> Counts {
        let n = self.steps.partition_point(|s| s.0 >= t);
        let (tp, fp) = n
            .checked_sub(1)
            .and_then(|i| self.steps.get(i))
            .map_or((0, 0), |s| (s.1, s.2));
        Counts {
            tp,
            fp,
            fn_: self.npos - tp,
        }
    }

    pub fn point_at(&self, t: f32) -> ThresholdPoint {
        ThresholdPoint {
            per_frame: self.per_frame_at(t),
            false_alerts: self.false_alerts_at(t),
            ..ThresholdPoint::new(t, self.counts_at(t), self.images).with_frame(self.frame_at(t))
        }
    }

    /// The exact curve (one point per distinct confidence, ascending threshold) thinned to at
    /// most `max` points, keeping the first and the last (for charts).
    pub fn decimated(&self, max: usize) -> Vec<ThresholdPoint> {
        let pts: Vec<ThresholdPoint> = self
            .steps
            .iter()
            .rev()
            .map(|&(c, tp, fp)| {
                ThresholdPoint::new(
                    c,
                    Counts {
                        tp,
                        fp,
                        fn_: self.npos - tp,
                    },
                    self.images,
                )
            })
            .collect();
        if pts.len() <= max || max < 2 {
            return pts;
        }
        let last = pts.len() - 1;
        // (i * last + (max-1)/2) / (max-1) <= last for i < max, so every index is in bounds.
        (0..max)
            .filter_map(|i| pts.get((i * last + (max - 1) / 2) / (max - 1)).copied())
            .collect()
    }
}
