//! How a device's detections compare with the CPU reference's: image by image over the images both
//! ran, at one threshold ([`run_agreement`], [`paired_comparison`]), and the [`Verdict`] on it.

use super::super::{Comparison, Detection, MATCH_IOU, RunResult, compare};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// How a device's detections compare with the CPU reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    /// This device is the reference.
    Reference,
    /// Same objects, confidences within a few hundredths.
    Agrees,
    /// Mostly the same objects (e.g. one borderline detection more or less). Reported, never
    /// recommended (B7: a device down to half the objects matched is weak evidence).
    Minor,
    /// Different objects or confidences: the device computes something else (precision
    /// problem, broken kernel). Never recommended.
    Disagrees,
    /// No CPU reference ran for this model (or the two shared no image): nothing was compared.
    /// Recommended only as the one device of its model that ran
    /// ([`DeviceResult::eligible`](super::DeviceResult::eligible)).
    #[serde(rename = "not_checked")]
    NotChecked,
}

impl Verdict {
    /// Checked and close enough to be recommended (the reference itself, or agreeing).
    pub fn acceptable(self) -> bool {
        matches!(self, Verdict::Reference | Verdict::Agrees)
    }
}

/// Agreement of one device's detections with the reference device's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Agreement {
    /// Reference device spec ("openvino:cpu" or "ort:cpu"); empty when not checked.
    pub reference: String,
    pub matched: usize,
    /// Detections only this device found.
    pub only_device: usize,
    /// Reference detections this device missed.
    pub only_reference: usize,
    pub max_confidence_diff: f32,
    pub mean_confidence_diff: f32,
    /// Mean over the images both ran of `matched / max(device, reference)` detections (1 for
    /// an image where both found nothing); results of older versions pooled every image.
    pub score: f32,
    pub verdict: Verdict,
    /// Images compared (by set and file name; [`run_agreement`]). 0 in results of older
    /// versions and for an unchecked device.
    #[serde(default)]
    pub images: usize,
}

impl Agreement {
    /// The agreement of a device no reference checked ([`Verdict::NotChecked`]).
    pub fn not_checked() -> Self {
        Self {
            reference: String::new(),
            matched: 0,
            only_device: 0,
            only_reference: 0,
            max_confidence_diff: 0.0,
            mean_confidence_diff: 0.0,
            score: 0.0,
            verdict: Verdict::NotChecked,
            images: 0,
        }
    }
}

/// Mean per-image score at or above which (with small confidence differences) a device agrees.
const AGREE_SCORE: f32 = 0.8;
const AGREE_CONF: f32 = 0.05;
/// Below this score (or above this mean confidence difference) a device disagrees.
const MINOR_SCORE: f32 = 0.5;
const MINOR_CONF: f32 = 0.15;

/// Compare `device` detections with `reference` detections of one image (IoU >= [`MATCH_IOU`],
/// same label).
pub(crate) fn agreement(
    device: &[Detection],
    reference: &[Detection],
    reference_spec: &str,
) -> Agreement {
    let (c, score) = detections_comparison(device, reference);
    let mut a = verdict_of(&c, score, reference_spec);
    a.images = 1;
    a
}

/// One image's comparison and its [`image_score`].
fn detections_comparison(device: &[Detection], reference: &[Detection]) -> (Comparison, f32) {
    let c: Comparison = compare(device, reference, MATCH_IOU);
    let score = image_score(&c, device.len(), reference.len());
    (c, score)
}

/// One image's agreement score: `matched / max(n_device, n_reference)`, 1 when both are empty.
fn image_score(c: &Comparison, n_device: usize, n_reference: usize) -> f32 {
    match n_device.max(n_reference) {
        0 => 1.0,
        n => c.matched as f32 / n as f32,
    }
}

/// Agreement of `device`'s detections with `reference`'s: [`paired_comparison`] turned into a
/// verdict; runs that share no image are [`Verdict::NotChecked`].
pub(crate) fn run_agreement(
    device: &RunResult,
    reference: &RunResult,
    reference_spec: &str,
) -> Agreement {
    if device.per_image.is_empty() && reference.per_image.is_empty() {
        return agreement(&device.detections, &reference.detections, reference_spec);
    }
    let Some((c, score, images)) = paired_comparison(device, reference) else {
        return Agreement {
            reference: reference_spec.to_string(),
            ..Agreement::not_checked()
        };
    };
    let mut a = verdict_of(&c, score, reference_spec);
    a.images = images;
    a
}

/// `device`'s detections against `reference`'s, image by image over the images both ran
/// (matched by set and file name, B7), both at the same threshold, so the only difference left
/// is the hardware path (a broken kernel, an FP16 overflow), never the user's saved confidence
/// profiles: [`agreement_threshold`] applied to both sides ([`agreement_dets`]). Returns the
/// summed comparison (`only_primary` = only on `device`), the mean per-image score
/// ([`image_score`]) and the images compared. Two runs without per-image results (results of
/// old versions) compare their first image's detections; None = the runs share no image. The
/// sweep's agreement ([`run_agreement`]) and `--compare-cpu` both use it (QA-049).
pub(crate) fn paired_comparison(
    device: &RunResult,
    reference: &RunResult,
) -> Option<(Comparison, f32, usize)> {
    if device.per_image.is_empty() && reference.per_image.is_empty() {
        let (c, score) = detections_comparison(&device.detections, &reference.detections);
        return Some((c, score, 1));
    }
    let (source, t) = agreement_threshold(device, reference);
    // A name listed twice (a hand-made set) pairs its occurrences in order.
    let mut by_name: HashMap<(&str, &str), std::collections::VecDeque<usize>> = HashMap::new();
    for (k, i) in reference.per_image.iter().enumerate() {
        by_name
            .entry((i.set.as_str(), i.file.as_str()))
            .or_default()
            .push_back(k);
    }
    let mut total = Comparison::default();
    let (mut sum, mut n) = (0.0f64, 0usize);
    for (k, img) in device.per_image.iter().enumerate() {
        let Some(r) = by_name
            .get_mut(&(img.set.as_str(), img.file.as_str()))
            .and_then(std::collections::VecDeque::pop_front)
        else {
            continue;
        };
        let a = agreement_dets(device, k, source, t);
        let b = agreement_dets(reference, r, source, t);
        let c = compare(&a, &b, MATCH_IOU);
        sum += f64::from(image_score(&c, a.len(), b.len()));
        n += 1;
        total.merge(&c);
    }
    if n == 0 {
        return None;
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a mean of scores in 0..=1, kept as f32 like the other fields"
    )]
    let score = (sum / n as f64) as f32;
    Some((total, score, n))
}

/// Which predictions [`run_agreement`] compares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AgreementSource {
    /// The 0.05 evaluation predictions of both runs (a run in memory; the same class mapping
    /// and no object filter or cap on either side).
    Eval,
    /// The stored per-image predictions (results loaded from `benchmark.json`, which keeps no
    /// evaluation predictions): each holds only boxes at or above its own served threshold.
    Stored,
}

/// The predictions and the one threshold both sides are compared at: the evaluation predictions
/// at the checked `device`'s served threshold when both runs hold them for every image (and
/// they are not empty everywhere while the stored ones are not: a model without a scored class
/// has no evaluation boxes); else the stored predictions at the higher of the two served
/// thresholds (below it one side kept nothing). None = no threshold recorded (results of
/// older versions): the stored predictions as they are.
fn agreement_threshold(
    device: &RunResult,
    reference: &RunResult,
) -> (AgreementSource, Option<f32>) {
    let has_eval = |r: &RunResult| {
        r.eval_preds.len() == r.per_image.len()
            && (r.eval_preds.iter().any(|v| !v.is_empty())
                || r.per_image.iter().all(|i| i.preds.is_empty()))
    };
    if has_eval(device) && has_eval(reference) {
        let t = device
            .served_threshold
            .unwrap_or(super::super::EVAL_CONFIDENCE);
        return (AgreementSource::Eval, Some(t));
    }
    let t = match (device.served_threshold, reference.served_threshold) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    (AgreementSource::Stored, t)
}

/// Image `k`'s predictions of `run` for [`run_agreement`], at or above `t`.
fn agreement_dets(
    run: &RunResult,
    k: usize,
    source: AgreementSource,
    t: Option<f32>,
) -> Vec<Detection> {
    let keep = |c: f32| t.is_none_or(|t| c >= t);
    match source {
        AgreementSource::Eval => run
            .eval_preds
            .get(k)
            .map(|v| {
                v.iter()
                    .filter(|p| keep(p.confidence))
                    .map(|p| {
                        Detection::from(&super::super::ImagePred {
                            label: p.label.clone(),
                            confidence: p.confidence,
                            bbox: p.bbox,
                            tp: None,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default(),
        AgreementSource::Stored => run
            .per_image
            .get(k)
            .map(|i| {
                i.preds
                    .iter()
                    .filter(|p| keep(p.confidence))
                    .map(Detection::from)
                    .collect()
            })
            .unwrap_or_default(),
    }
}

fn verdict_of(c: &Comparison, score: f32, reference_spec: &str) -> Agreement {
    let verdict = if score >= AGREE_SCORE && c.mean_confidence_diff <= AGREE_CONF {
        Verdict::Agrees
    } else if score >= MINOR_SCORE && c.mean_confidence_diff <= MINOR_CONF {
        Verdict::Minor
    } else {
        Verdict::Disagrees
    };
    Agreement {
        reference: reference_spec.to_string(),
        matched: c.matched,
        only_device: c.only_primary,
        only_reference: c.only_cpu,
        max_confidence_diff: c.max_confidence_diff,
        mean_confidence_diff: c.mean_confidence_diff,
        score,
        verdict,
        images: 0,
    }
}
