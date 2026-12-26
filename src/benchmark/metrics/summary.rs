//! The accuracy of a set of images at one threshold ([`evaluate`], a [`Summary`]): AP
//! ([`average_precision`]) and the classes it is averaged over ([`supported`], [`ApBasis`]), the
//! [`Counts`] with their rates, recall per class and object size, and the false alerts
//! ([`AlertStats`]). Several of these are stored in `benchmark.json`: the order of their fields is
//! the order in the file.

use super::{EvalImage, GtBox, ImageMatch, PredBox, is_vehicle_label, match_image, size_bucket};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// IoU thresholds of AP@[0.5:0.95].
pub const IOU_THRESHOLDS: [f32; 10] = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95];
/// Detections kept per image and class for AP (COCO `maxDets`).
pub const MAX_DETS: usize = 100;

/// A class counts in a class average (AP, F-scores, frame ROC AUC, the trainer's checkpoint choice)
/// only with at least this many ground-truth boxes in the evaluated set. With fewer, one box moves
/// the class by more than 5 points, and a class of 1-7 boxes (a dog, a cat, a bicycle) would
/// weigh as much as hundreds of persons. Twin: `MIN_CLASS_BOXES` in `scripts/train_model.py`.
pub const MIN_CLASS_GT: usize = 20;

/// The indexes of the classes a class average is taken over: those with at least `min`
/// ground-truth boxes; when none has, every class with ground truth and `true` (fell back).
/// Twin: `supported_rows` in `scripts/train_model.py`.
pub fn supported(gts: &[usize], min: usize) -> (Vec<usize>, bool) {
    let with = |keep: &dyn Fn(usize) -> bool| -> Vec<usize> {
        gts.iter()
            .enumerate()
            .filter(|&(_, &n)| keep(n))
            .map(|(i, _)| i)
            .collect()
    };
    let strong = with(&|n| n >= min.max(1));
    if strong.is_empty() {
        (with(&|n| n > 0), true)
    } else {
        (strong, false)
    }
}

/// Which classes a class average was taken over ([`supported`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApBasis {
    /// The [`MIN_CLASS_GT`] in force.
    pub min_gt: usize,
    /// The averaged classes.
    pub classes: Vec<String>,
    /// No class reached `min_gt`: every class with ground truth was averaged.
    #[serde(default)]
    pub fell_back: bool,
}

impl ApBasis {
    /// The basis of `names` with ground-truth counts `gts` (same order).
    pub fn of(names: &[&str], gts: &[usize]) -> (Self, Vec<usize>) {
        let (idx, fell_back) = supported(gts, MIN_CLASS_GT);
        let basis = ApBasis {
            min_gt: MIN_CLASS_GT,
            classes: idx
                .iter()
                .filter_map(|&i| names.get(i).map(|n| n.to_string()))
                .collect(),
            fell_back,
        };
        (basis, idx)
    }

    /// What the average covers, in plain words: `over car, person (>= 20 objects each)`, or
    /// `every class: none had 20 objects` (CLI, reports, the page's tooltips say the same).
    pub fn describe(&self) -> String {
        if self.fell_back {
            format!("every class: none had {} objects", self.min_gt)
        } else {
            format!(
                "over {} (\u{2265} {} objects each)",
                self.classes.join(", "),
                self.min_gt
            )
        }
    }
}

/// AP of one class: 101-point interpolated precision. `scored` holds (confidence, is TP) of
/// every non-ignored detection of the class over all images; `npos` the non-ignored ground
/// truth. None when `npos` is 0.
pub fn average_precision(scored: &mut [(f32, bool)], npos: usize) -> Option<f64> {
    if npos == 0 {
        return None;
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut recall = Vec::with_capacity(scored.len());
    let mut precision = Vec::with_capacity(scored.len());
    for &(_, is_tp) in scored.iter() {
        if is_tp {
            tp += 1;
        } else {
            fp += 1;
        }
        recall.push(tp as f64 / npos as f64);
        precision.push(tp as f64 / (tp + fp) as f64);
    }
    // Monotone envelope from the right.
    let mut right_max = f64::NEG_INFINITY;
    for p in precision.iter_mut().rev() {
        if right_max > *p {
            *p = right_max;
        } else {
            right_max = *p;
        }
    }
    let mut sum = 0.0;
    for k in 0..=100 {
        let r = k as f64 / 100.0;
        // First index with recall >= r (recall is non-decreasing).
        let idx = recall.partition_point(|&x| x < r - 1e-12);
        if let Some(p) = precision.get(idx) {
            sum += p;
        }
    }
    Some(sum / 101.0)
}

/// AP and counts of one class.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassMetrics {
    pub class: String,
    /// Non-ignored ground-truth objects.
    pub gt: usize,
    pub ap50: Option<f64>,
    pub ap50_95: Option<f64>,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
}

/// Recall of one class at the confidence threshold, IoU 0.5, with its integer counts (a tag's
/// [`super::super::Breakdown::per_class`], a training run's recall cells): `gt` non-ignored
/// ground-truth objects, `missed` of them unmatched. Integers, so cells add up exactly in any
/// order. The recall itself is derived ([`ClassRecall::recall`]) and never written: a
/// `"recall"` key in older JSON is ignored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassRecall {
    pub class: String,
    pub gt: usize,
    pub missed: usize,
}

impl ClassRecall {
    /// The cell of `class` with `gt` objects, `missed` of them unmatched (clamped to `gt`).
    pub fn new(class: &str, gt: usize, missed: usize) -> Self {
        Self {
            class: class.to_string(),
            gt,
            missed: missed.min(gt),
        }
    }

    /// `(gt - missed) / gt`; None without ground truth.
    pub fn recall(&self) -> Option<f64> {
        (self.gt > 0).then(|| self.gt.saturating_sub(self.missed) as f64 / self.gt as f64)
    }
}

/// Recall per class of `classes` (in their order) over `images` at `threshold`, IoU 0.5, counted
/// exactly as [`evaluate`] counts its per-class recall (every prediction at or above the
/// threshold, greedy matching, an ignore region never a miss); classes without ground truth are
/// left out. Cheaper than [`evaluate`]: no AP.
pub fn class_recall(images: &[EvalImage], classes: &[String], threshold: f32) -> Vec<ClassRecall> {
    let mut counts: HashMap<&str, (usize, usize)> = HashMap::new();
    for img in images {
        let (_, _, m) = image_counts(img, threshold);
        // `gt_matched` has one entry per ground-truth box.
        for (g, &hit) in img.gt.iter().zip(&m.gt_matched) {
            if g.ignore {
                continue;
            }
            let e = counts.entry(g.label.as_str()).or_default();
            e.0 += 1;
            e.1 += usize::from(!hit);
        }
    }
    classes
        .iter()
        .filter_map(|c| {
            let &(gt, missed) = counts.get(c.as_str())?;
            (gt > 0).then(|| ClassRecall::new(c, gt, missed))
        })
        .collect()
}

/// Recall at the confidence threshold for one object-size bucket.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SizeRecall {
    pub bucket: String,
    pub gt: usize,
    pub recall: Option<f64>,
}

/// Counts and rates at the confidence threshold, IoU 0.5.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct Counts {
    pub tp: usize,
    pub fp: usize,
    #[serde(rename = "fn")]
    pub fn_: usize,
}

impl Counts {
    pub fn add(&mut self, o: Counts) {
        self.tp += o.tp;
        self.fp += o.fp;
        self.fn_ += o.fn_;
    }

    /// None without detections.
    pub fn precision(&self) -> Option<f64> {
        let d = self.tp + self.fp;
        (d > 0).then(|| self.tp as f64 / d as f64)
    }

    /// None without ground truth.
    pub fn recall(&self) -> Option<f64> {
        let g = self.tp + self.fn_;
        (g > 0).then(|| self.tp as f64 / g as f64)
    }

    /// [`Counts::f_beta`] with beta 1, the harmonic mean of precision and recall: None without
    /// ground truth, 0 when no object is found (also without any detection).
    pub fn f1(&self) -> Option<f64> {
        self.f_beta(1.0)
    }
}

impl Counts {
    /// F-beta from the counts, `(1 + b^2) TP / ((1 + b^2) TP + b^2 FN + FP)` (beta 1 = F1,
    /// beta 2 weighs recall four times as much as precision, beta 0.5 precision four times as
    /// much as recall). One rule for every F (B11): None without ground truth (recall is
    /// undefined), 0 when there are objects and none is found, with or without detections
    /// (precision alone is undefined without detections).
    pub fn f_beta(&self, beta: f64) -> Option<f64> {
        if self.tp + self.fn_ == 0 {
            return None;
        }
        let b2 = beta * beta;
        let tp = (1.0 + b2) * self.tp as f64;
        Some(tp / (tp + b2 * self.fn_ as f64 + self.fp as f64))
    }
}

/// Summary metrics over a set of images.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Summary {
    pub images: usize,
    pub counts: Counts,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub f1: Option<f64>,
    /// Mean over the [`supported`] classes ([`Summary::ap_basis`]): those with at least
    /// [`MIN_CLASS_GT`] ground-truth boxes, else every class with ground truth. Results of older
    /// versions (no `ap_basis`) hold the mean over every class with ground truth; they are never
    /// recomputed on load.
    pub ap50: Option<f64>,
    pub ap50_95: Option<f64>,
    pub per_class: Vec<ClassMetrics>,
    pub by_size: Vec<SizeRecall>,
    /// Alerting view at the threshold, see [`AlertStats`]. Results of older versions have
    /// none of these.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub person_recall: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vehicle_recall: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empty_frames: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empty_frame_alerts: Option<usize>,
    /// The classes `ap50` / `ap50_95` average (None: results of older versions, or no ground
    /// truth at all).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ap_basis: Option<ApBasis>,
    /// AP50 / AP50-95 averaged over every class with ground truth (the headline before
    /// [`MIN_CLASS_GT`]); None in results of older versions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ap50_all: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ap50_95_all: Option<f64>,
    /// Per scored class, false alerts on the frames without it ([`AlertStats::class_alerts`]),
    /// `person` first. Empty in results of older versions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub class_alerts: Vec<ClassAlerts>,
}

/// False alerts of one class at the threshold: frames that have no object of the class but a
/// detection of it (unmatched, not in an ignore region). A camera with parked cars has no empty
/// frame, but plenty of frames without a person: this is where its false person alerts show.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassAlerts {
    pub class: String,
    /// Frames with no ground-truth box of the class (a frame whose only boxes of it are ignore
    /// regions is left out: whether its detection is an alert cannot be judged).
    pub frames_without: usize,
    /// Of `frames_without`, those with a detection of the class at or above the threshold.
    pub alerts: usize,
}

impl ClassAlerts {
    /// `alerts / frames_without` (None without such frames).
    pub fn rate(&self) -> Option<f64> {
        (self.frames_without > 0).then(|| self.alerts as f64 / self.frames_without as f64)
    }
}

impl Summary {
    /// The false alerts of `class` ([`Summary::class_alerts`]).
    pub fn class_alert(&self, class: &str) -> Option<&ClassAlerts> {
        self.class_alerts.iter().find(|c| c.class == class)
    }
}

/// What CCTV alerting needs at the configured threshold (IoU 0.5, the matching of the counts):
///
/// - `person_recall`: recall of class `person` (the per-class recall; None without person
///   ground truth or when the model has no `person` class).
/// - `vehicle_recall`: recall over vehicle objects, classes merged ([`is_vehicle_label`]): every
///   non-ignored ground-truth box of `vehicle`/`car`/`truck`/`bus` and every detection of those
///   classes are relabelled `vehicle` and matched once more ([`match_image`], greedy by
///   confidence, one detection per object). A car taken by a `truck` detection is a hit here
///   (a miss plus a false positive in the per-class counts), the same as a model with an
///   IPcam-style `vehicle` class is scored. None without vehicle ground truth.
/// - `empty_frames`: images with no non-ignored ground truth of any scored class their dataset
///   annotates ([`EvalImage::annotated`]; ignore regions alone still make a frame empty). An
///   image whose dataset annotates none of the scored classes is no empty frame.
/// - `empty_frame_alerts`: empty frames with at least one detection of a scored, annotated
///   class at or above the threshold that is not inside an ignore region (a false positive by
///   the matching; a detection on a crowd / "other" region is not counted, like everywhere
///   else). On an empty frame nothing can be matched, so whether a detection falls in an
///   ignore region does not depend on the threshold: the frame alerts at `t` exactly when its
///   most confident such detection is at or above `t` (the sweep's
///   [`SweepImage::alert_sample`](super::SweepImage::alert_sample) relies on it).
/// - `class_alerts`: per scored class `c` ([`ClassAlerts`], `person` first, then `classes`
///   order): frames whose dataset annotates `c` and that have no ground-truth box of `c` at all
///   (a frame whose only `c` boxes are ignore regions is left out), and of those, the frames
///   with a `c` detection at or above the threshold that the matching calls a false positive.
///   Unlike `empty_frame_alerts`, a frame with a parked car still counts as a frame without a
///   person; a frame of a vehicle-only set (no person labels) never does (B1).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AlertStats {
    pub person_recall: Option<f64>,
    pub vehicle_recall: Option<f64>,
    pub empty_frames: usize,
    pub empty_frame_alerts: usize,
    pub class_alerts: Vec<ClassAlerts>,
}

impl AlertStats {
    /// Over `images` for the scored `classes` at `threshold`.
    pub fn of(images: &[EvalImage], classes: &[String], threshold: f32) -> Self {
        let scored = |l: &str| classes.iter().any(|c| c == l);
        let mut person = Counts::default();
        let mut vehicle = Counts::default();
        let mut empty = 0;
        let mut alerts = 0;
        // Person first, then the scored classes in their order.
        let mut order: Vec<&String> = classes.iter().filter(|c| *c == "person").collect();
        order.extend(classes.iter().filter(|c| *c != "person"));
        let mut class_alerts: Vec<ClassAlerts> = order
            .iter()
            .map(|c| ClassAlerts {
                class: (*c).clone(),
                frames_without: 0,
                alerts: 0,
            })
            .collect();
        for img in images {
            // Only the scored classes the image's dataset annotates count on it (B1).
            let counted = |l: &str| scored(l) && img.annotates(l);
            let kept: Vec<PredBox> = img
                .preds
                .iter()
                .filter(|p| p.at(threshold) && counted(&p.label))
                .cloned()
                .collect();
            let gt: Vec<GtBox> = img
                .gt
                .iter()
                .filter(|g| counted(&g.label))
                .cloned()
                .collect();
            let m = match_image(&kept, &gt, 0.5);
            for (g, &hit) in gt.iter().zip(&m.gt_matched) {
                if !g.ignore && g.label == "person" {
                    person.tp += usize::from(hit);
                    person.fn_ += usize::from(!hit);
                }
            }
            if classes.iter().any(|c| img.annotates(c)) && gt.iter().all(|g| g.ignore) {
                empty += 1;
                alerts += usize::from(m.pred.contains(&Some(false)));
            }
            for ca in &mut class_alerts {
                // A class the dataset does not label, or any box of the class (an object, or
                // an ignore region that cannot be judged), takes the frame out.
                if !img.annotates(&ca.class) || gt.iter().any(|g| g.label == ca.class) {
                    continue;
                }
                ca.frames_without += 1;
                let alerted = kept
                    .iter()
                    .zip(&m.pred)
                    .any(|(p, r)| p.label == ca.class && *r == Some(false));
                ca.alerts += usize::from(alerted);
            }
            // Vehicles, classes merged.
            let as_vehicle = |label: &str| is_vehicle_label(label).then(|| "vehicle".to_string());
            let vg: Vec<GtBox> = gt
                .iter()
                .filter_map(|g| as_vehicle(&g.label).map(|label| GtBox { label, ..g.clone() }))
                .collect();
            if vg.iter().any(|g| !g.ignore) {
                let vp: Vec<PredBox> = kept
                    .iter()
                    .filter_map(|p| {
                        as_vehicle(&p.label).map(|label| PredBox { label, ..p.clone() })
                    })
                    .collect();
                let vm = match_image(&vp, &vg, 0.5);
                for (g, &hit) in vg.iter().zip(&vm.gt_matched) {
                    if !g.ignore {
                        vehicle.tp += usize::from(hit);
                        vehicle.fn_ += usize::from(!hit);
                    }
                }
            }
        }
        Self {
            person_recall: person.recall(),
            vehicle_recall: vehicle.recall(),
            empty_frames: empty,
            empty_frame_alerts: alerts,
            class_alerts,
        }
    }
}

/// Counts of one image at `threshold` (IoU 0.5), and its match (for drawing).
pub fn image_counts(img: &EvalImage, threshold: f32) -> (Counts, Vec<PredBox>, ImageMatch) {
    let kept: Vec<PredBox> = img
        .preds
        .iter()
        .filter(|p| p.at(threshold))
        .cloned()
        .collect();
    let m = match_image(&kept, &img.gt, 0.5);
    let tp = m.pred.iter().filter(|x| **x == Some(true)).count();
    let fp = m.pred.iter().filter(|x| **x == Some(false)).count();
    let npos = img.gt.iter().filter(|g| !g.ignore).count();
    (
        Counts {
            tp,
            fp,
            fn_: npos - tp,
        },
        kept,
        m,
    )
}

/// The distinct detections of `preds` for the threshold-free metrics (AP; every caller of AP
/// goes through [`cap`]): an As served box returned on two separate threshold stretches is
/// stored once per stretch ([`super::super::served::windows`]) and is one detection, not two (the
/// copy would count as an unmatched false positive). Copies are equal in label, box and confidence
/// and differ only in their [`PredBox::window`]; the first is kept. Plain runs have none.
fn distinct(preds: &[PredBox]) -> Vec<&PredBox> {
    let mut out: Vec<&PredBox> = Vec::with_capacity(preds.len());
    for p in preds {
        let copy = p.window.is_some()
            && out.iter().any(|q| {
                q.window.is_some()
                    && q.label == p.label
                    && q.confidence.to_bits() == p.confidence.to_bits()
                    && q.bbox.map(f32::to_bits) == p.bbox.map(f32::to_bits)
            });
        if !copy {
            out.push(p);
        }
    }
    out
}

/// Keep the `MAX_DETS` most confident distinct predictions ([`distinct`]) per class.
pub(crate) fn cap(preds: &[PredBox]) -> Vec<PredBox> {
    let mut by: BTreeMap<&str, Vec<&PredBox>> = BTreeMap::new();
    for p in distinct(preds) {
        by.entry(p.label.as_str()).or_default().push(p);
    }
    let mut out = Vec::new();
    for (_, mut v) in by {
        v.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        out.extend(v.into_iter().take(MAX_DETS).cloned());
    }
    out
}

/// Metrics over `images` for `classes`, with P/R/F1 at `threshold`.
pub fn evaluate(images: &[EvalImage], classes: &[String], threshold: f32) -> Summary {
    let capped: Vec<Vec<PredBox>> = images.iter().map(|i| cap(&i.preds)).collect();
    let mut per_class = Vec::new();
    // Per-class counts at the threshold.
    let mut class_counts: HashMap<&str, Counts> = HashMap::new();
    let mut counts = Counts::default();
    let mut size: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    for img in images {
        let (c, kept, m) = image_counts(img, threshold);
        counts.add(c);
        // `gt_matched` has one entry per ground-truth box.
        for (g, &hit) in img.gt.iter().zip(&m.gt_matched) {
            if g.ignore {
                continue;
            }
            let e = size.entry(size_bucket(&g.bbox)).or_default();
            e.0 += 1;
            e.1 += usize::from(hit);
            let cc = class_counts.entry(g.label.as_str()).or_default();
            if hit {
                cc.tp += 1;
            } else {
                cc.fn_ += 1;
            }
        }
        for (p, r) in kept.iter().zip(&m.pred) {
            if *r == Some(false)
                && let Some(c) = classes.iter().find(|c| **c == p.label)
            {
                class_counts.entry(c.as_str()).or_default().fp += 1;
            }
        }
    }
    for class in classes {
        let npos: usize = images
            .iter()
            .map(|i| {
                i.gt.iter()
                    .filter(|g| !g.ignore && g.label == *class)
                    .count()
            })
            .sum();
        let mut aps = Vec::new();
        for &t in &IOU_THRESHOLDS {
            let mut scored = Vec::new();
            for (img, preds) in images.iter().zip(&capped) {
                let preds: Vec<PredBox> = preds
                    .iter()
                    .filter(|p| p.label == *class)
                    .cloned()
                    .collect();
                let gt: Vec<GtBox> = img
                    .gt
                    .iter()
                    .filter(|g| g.label == *class)
                    .cloned()
                    .collect();
                let m = match_image(&preds, &gt, t);
                for (p, r) in preds.iter().zip(m.pred) {
                    if let Some(tp) = r {
                        scored.push((p.confidence, tp));
                    }
                }
            }
            aps.push(average_precision(&mut scored, npos));
        }
        let ap50 = aps.first().copied().flatten();
        let ap50_95 = ap50.map(|_| aps.iter().flatten().sum::<f64>() / IOU_THRESHOLDS.len() as f64);
        let cc = class_counts
            .get(class.as_str())
            .copied()
            .unwrap_or_default();
        per_class.push(ClassMetrics {
            class: class.clone(),
            gt: npos,
            ap50,
            ap50_95,
            precision: cc.precision(),
            recall: cc.recall(),
        });
    }
    let mean = |v: &[f64]| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
    // Every class with ground truth (the old headline), then the supported ones.
    let with_gt: Vec<&ClassMetrics> = per_class.iter().filter(|c| c.ap50.is_some()).collect();
    let ap50s: Vec<f64> = with_gt.iter().filter_map(|c| c.ap50).collect();
    let ap_all: Vec<f64> = with_gt.iter().filter_map(|c| c.ap50_95).collect();
    let names: Vec<&str> = with_gt.iter().map(|c| c.class.as_str()).collect();
    let gts: Vec<usize> = with_gt.iter().map(|c| c.gt).collect();
    let (basis, idx) = ApBasis::of(&names, &gts);
    let pick = |f: fn(&ClassMetrics) -> Option<f64>| -> Vec<f64> {
        idx.iter()
            .filter_map(|&i| with_gt.get(i).and_then(|c| f(c)))
            .collect()
    };
    let (ap50, ap50_95) = (pick(|c| c.ap50), pick(|c| c.ap50_95));
    let alert = AlertStats::of(images, classes, threshold);
    Summary {
        person_recall: alert.person_recall,
        vehicle_recall: alert.vehicle_recall,
        empty_frames: Some(alert.empty_frames),
        empty_frame_alerts: Some(alert.empty_frame_alerts),
        class_alerts: alert.class_alerts,
        images: images.len(),
        counts,
        precision: counts.precision(),
        recall: counts.recall(),
        f1: counts.f1(),
        ap50: mean(&ap50),
        ap50_95: mean(&ap50_95),
        ap50_all: mean(&ap50s),
        ap50_95_all: mean(&ap_all),
        ap_basis: (!idx.is_empty()).then_some(basis),
        per_class,
        by_size: ["small", "medium", "large"]
            .iter()
            .filter_map(|b| {
                size.get(b).map(|&(gt, hit)| SizeRecall {
                    bucket: b.to_string(),
                    gt,
                    recall: (gt > 0).then(|| hit as f64 / gt as f64),
                })
            })
            .collect(),
    }
}
