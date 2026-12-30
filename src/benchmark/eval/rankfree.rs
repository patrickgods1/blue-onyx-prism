//! The rank-only metrics (no threshold) with group weights, for their cluster bootstrap: AP50,
//! AP50-95 and the frame ROC AUC recomputed from the resampled images' match records.
//!
//! - AP: the records of [`crate::benchmark::metrics::evaluate`] (per class, the
//!   [`crate::benchmark::metrics::MAX_DETS`] most confident predictions per image, matched once
//!   per IoU of [`IOU_THRESHOLDS`], 101-point interpolated precision), kept with the group of
//!   their image. A record of a group drawn `w` times counts `w` times (the same as `w` copies
//!   of its image: copies of a record are adjacent in the confidence order, and the precision
//!   envelope only looks at the end of such a run). The classes averaged are those of the full
//!   sample ([`ApBasis`]), fixed across resamples; a class with no object in a resample is left
//!   out of that resample's mean. With every weight 1 this equals `evaluate`'s AP (tested).
//! - ROC AUC: one sample per frame ([`crate::benchmark::metrics::SweepImage::alert_sample`]:
//!   positive with a counted object, negative without one or an ignore region of one), scored by
//!   its highest counted-class confidence outside every ignore region (0 without one); the
//!   weighted Mann-Whitney statistic (a tie counts half).

use super::cv::Groups;
use crate::benchmark::metrics::{
    ApBasis, EvalImage, GtBox, IOU_THRESHOLDS, PredBox, SweepImage, SweepScope, cap, match_image,
};

/// AP inputs of a set of images (see the module docs).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ApData {
    pub classes: Vec<String>,
    /// Indices into `classes` of the averaged classes.
    pub basis: Vec<usize>,
    /// Per class, per IoU index: (confidence, true positive, group) by descending confidence.
    records: Vec<Vec<Vec<(f32, bool, u32)>>>,
    /// Per class, per group: non-ignored objects.
    npos: Vec<Vec<u32>>,
    /// IoU thresholds matched: 1 (AP50 only) or all of [`IOU_THRESHOLDS`].
    ious: usize,
}

impl ApData {
    /// The records of `images` (counted classes only) in `groups`; `all_ious` also matches
    /// IoU 0.55..0.95 (AP50-95).
    pub fn new(images: &[EvalImage], groups: &Groups, classes: &[String], all_ious: bool) -> Self {
        let ious = if all_ious { IOU_THRESHOLDS.len() } else { 1 };
        let mut records = vec![vec![Vec::new(); ious]; classes.len()];
        let mut npos = vec![vec![0u32; groups.len()]; classes.len()];
        for (img, &g) in images.iter().zip(&groups.of_image) {
            let capped = cap(&img.preds);
            let gid = u32::try_from(g).unwrap_or(u32::MAX);
            for (ci, class) in classes.iter().enumerate() {
                let preds: Vec<PredBox> = capped
                    .iter()
                    .filter(|p| p.label == *class)
                    .cloned()
                    .collect();
                let gt: Vec<GtBox> = img
                    .gt
                    .iter()
                    .filter(|b| b.label == *class)
                    .cloned()
                    .collect();
                if let Some(n) = npos.get_mut(ci).and_then(|v| v.get_mut(g)) {
                    *n += u32::try_from(gt.iter().filter(|b| !b.ignore).count()).unwrap_or(0);
                }
                for (ii, &t) in IOU_THRESHOLDS.iter().take(ious).enumerate() {
                    let m = match_image(&preds, &gt, t);
                    if let Some(r) = records.get_mut(ci).and_then(|v| v.get_mut(ii)) {
                        for (p, res) in preds.iter().zip(m.pred) {
                            if let Some(tp) = res {
                                r.push((p.confidence, tp, gid));
                            }
                        }
                    }
                }
            }
        }
        // Stable: equal confidences keep image order, as `evaluate` sorts.
        for per_iou in &mut records {
            for r in per_iou {
                r.sort_by(|a, b| b.0.total_cmp(&a.0));
            }
        }
        let gts: Vec<usize> = npos
            .iter()
            .map(|v| v.iter().map(|&n| n as usize).sum())
            .collect();
        let with_gt: Vec<usize> = (0..classes.len())
            .filter(|&i| gts.get(i).is_some_and(|&n| n > 0))
            .collect();
        let names: Vec<&str> = with_gt
            .iter()
            .filter_map(|&i| classes.get(i).map(String::as_str))
            .collect();
        let counts: Vec<usize> = with_gt
            .iter()
            .filter_map(|&i| gts.get(i).copied())
            .collect();
        let (_, idx) = ApBasis::of(&names, &counts);
        Self {
            classes: classes.to_vec(),
            basis: idx
                .iter()
                .filter_map(|&i| with_gt.get(i).copied())
                .collect(),
            records,
            npos,
            ious,
        }
    }

    /// AP of class `ci` at IoU index `ii` with group weights `w` (None = every weight 1).
    fn ap(&self, ci: usize, ii: usize, w: Option<&[u32]>) -> Option<f64> {
        let weight = |g: u32| w.map_or(1, |w| w.get(g as usize).copied().unwrap_or(0));
        let npos: u64 = self
            .npos
            .get(ci)?
            .iter()
            .enumerate()
            .map(|(g, &n)| u64::from(n) * u64::from(weight(u32::try_from(g).unwrap_or(u32::MAX))))
            .sum();
        if npos == 0 {
            return None;
        }
        let recs = self.records.get(ci)?.get(ii)?;
        let mut recall = Vec::with_capacity(recs.len());
        let mut precision = Vec::with_capacity(recs.len());
        let (mut tp, mut fp) = (0u64, 0u64);
        for &(_, is_tp, g) in recs {
            let k = u64::from(weight(g));
            if k == 0 {
                continue;
            }
            if is_tp {
                tp += k;
            } else {
                fp += k;
            }
            recall.push(tp as f64 / npos as f64);
            precision.push(tp as f64 / (tp + fp) as f64);
        }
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
            let r = f64::from(k) / 100.0;
            let idx = recall.partition_point(|&x| x < r - 1e-12);
            if let Some(p) = precision.get(idx) {
                sum += p;
            }
        }
        Some(sum / 101.0)
    }

    /// Mean AP50 over the basis classes with objects in this sample.
    pub fn ap50(&self, w: Option<&[u32]>) -> Option<f64> {
        mean(self.basis.iter().filter_map(|&c| self.ap(c, 0, w)))
    }

    /// Mean AP50-95 (None unless built with every IoU).
    pub fn ap50_95(&self, w: Option<&[u32]>) -> Option<f64> {
        if self.ious < IOU_THRESHOLDS.len() {
            return None;
        }
        mean(self.basis.iter().filter_map(|&c| {
            let v: Vec<f64> = (0..self.ious).filter_map(|i| self.ap(c, i, w)).collect();
            (!v.is_empty()).then(|| v.iter().sum::<f64>() / IOU_THRESHOLDS.len() as f64)
        }))
    }

    /// AP50 of one class (all weights 1).
    pub fn class_ap50(&self, class: &str) -> Option<f64> {
        let ci = self.classes.iter().position(|c| c == class)?;
        self.ap(ci, 0, None)
    }
}

fn mean(it: impl Iterator<Item = f64>) -> Option<f64> {
    let v: Vec<f64> = it.collect();
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

/// Frame samples for the ROC AUC: (score, positive, group), ascending score.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AucData {
    samples: Vec<(f32, bool, u32)>,
}

impl AucData {
    /// The samples of `images` (matched, with frame classes) in `groups`.
    pub fn new(images: &[SweepImage], groups: &Groups) -> Self {
        let mut samples: Vec<(f32, bool, u32)> = images
            .iter()
            .zip(&groups.of_image)
            .filter_map(|(img, &g)| {
                let a = img.alert_sample(SweepScope::All)?;
                (a.positive || !a.ignore_only)
                    .then(|| (a.score, a.positive, u32::try_from(g).unwrap_or(u32::MAX)))
            })
            .collect();
        samples.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self { samples }
    }

    /// The weighted AUC (None without both kinds of frames).
    pub fn auc(&self, w: Option<&[u32]>) -> Option<f64> {
        let weight = |g: u32| f64::from(w.map_or(1, |w| w.get(g as usize).copied().unwrap_or(0)));
        let (mut below_neg, mut sum, mut pos_w, mut neg_w) = (0.0, 0.0, 0.0, 0.0);
        let mut i = 0;
        while i < self.samples.len() {
            let score = self.samples.get(i).map_or(0.0, |s| s.0);
            let (mut bp, mut bn) = (0.0, 0.0);
            // The group's first sample is always taken: a NaN score (never equal to itself)
            // forms its own group instead of looping forever (QA-188).
            let start = i;
            while let Some(&(s, pos, g)) = self.samples.get(i) {
                if i > start && s != score {
                    break;
                }
                if pos {
                    bp += weight(g);
                } else {
                    bn += weight(g);
                }
                i += 1;
            }
            sum += bp * below_neg + 0.5 * bp * bn;
            below_neg += bn;
            pos_w += bp;
            neg_w += bn;
        }
        (pos_w > 0.0 && neg_w > 0.0).then(|| sum / (pos_w * neg_w))
    }
}

#[cfg(test)]
mod tests;
