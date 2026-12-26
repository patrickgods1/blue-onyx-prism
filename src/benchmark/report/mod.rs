//! Benchmark results: per-device agreement with the CPU reference (image by image over the
//! images both ran, the mean per-image share of matched objects; "not checked" without a CPU
//! reference, B7), the recommended device per model (only a device that agrees, or the one
//! device of a run without a reference), what a run shared the machine with
//! ([`shared_load_text`]), and the persisted `benchmark.json` (the latest run of every model,
//! next to the config file) that the CLI and the web UI both read and write.
//!
//! A load-modify-save of `benchmark.json`, its history and its stored predictions goes through
//! [`load_or_move_aside`] ([`crate::json_aside`]'s policy, tag `bad`): a file that cannot be read
//! is refused and left alone, one that does not parse is set aside as `<name>.bad-<time>`, and
//! one whose entries were dropped is first copied aside whole, so a save never loses them.

use super::grade::{AccuracyMetric, Grade, Grades, Weights};
use super::images::{GroundTruth, ImageSet, SetKind};
use super::metrics::GtBox;
use super::threshold::{Objective, ThresholdAdvice};
use super::{Bench, Comparison, Detection, Job, MATCH_IOU, REFERENCE_DEVICES, RunResult, compare};
use crate::backend::detect::HardwareInfo;
use crate::backend::spec::Device;
use crate::config::{Config, ModelConfig};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

mod recommend;
#[cfg(test)]
pub(crate) mod test_support;

pub use recommend::{ACCURACY_TIE, Recommendation, auto_orders, recommend, speed_order};

/// File name of the persisted results, in the config file's directory.
pub(crate) const RESULTS_FILE: &str = "benchmark.json";
/// Devices within this fraction of the fastest total p50 count as equally fast (timing noise);
/// among them the configured device is kept.
pub(crate) const NOISE_MARGIN: f64 = 0.05;

/// `benchmark.json` beside `config_path`.
pub fn results_path(config_path: &Path) -> PathBuf {
    config_path
        .parent()
        .map(|d| d.join(RESULTS_FILE))
        .unwrap_or_else(|| PathBuf::from(RESULTS_FILE))
}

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
    /// Recommended only as the one device of its model that ran ([`DeviceResult::eligible`]).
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
        let t = device.served_threshold.unwrap_or(super::EVAL_CONFIDENCE);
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
                        Detection::from(&super::ImagePred {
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

/// One device of a model's sweep: the run, or why it did not run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceResult {
    /// Device spec ("openvino:cpu", "ort:coreml").
    pub device: String,
    /// Option label ("ONNX Runtime CoreML (Apple M1)").
    pub label: String,
    /// Why it could not run (not runnable, compile or inference error).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<RunResult>,
}

impl DeviceResult {
    pub fn ran(device: &Device, label: &str, run: RunResult) -> Self {
        Self {
            device: device.to_string(),
            label: label.to_string(),
            error: None,
            run: Some(run),
        }
    }

    pub fn failed(device: &Device, label: &str, error: String) -> Self {
        Self {
            device: device.to_string(),
            label: label.to_string(),
            error: Some(error),
            run: None,
        }
    }

    /// Ran on the requested device itself (a fallback run does not count).
    pub fn ok(&self) -> bool {
        self.run.as_ref().is_some_and(|r| !r.fell_back)
    }

    /// Full per-request p50 (ms) of a successful run.
    pub fn total_p50(&self) -> Option<f64> {
        self.run
            .as_ref()
            .filter(|_| self.ok())
            .map(|r| r.stages_ms.total.p50)
    }

    pub fn agreement(&self) -> Option<&Agreement> {
        self.run.as_ref().and_then(|r| r.agreement.as_ref())
    }

    pub fn grades(&self) -> Option<&Grades> {
        self.run
            .as_ref()
            .filter(|_| self.ok())
            .and_then(|r| r.grades.as_ref())
    }

    /// Ran, and may be recommended among `devices` (its model's sweep, this one included): its
    /// detections were checked and agree with the CPU reference (or it is the reference), or
    /// nothing was checked ([`Verdict::NotChecked`], no agreement at all) and it is the only
    /// device of the sweep that ran: a default run (each model on its own device) still
    /// recommends the configured device, and an unchecked device is never put over a checked
    /// one (B7).
    pub fn eligible(&self, devices: &[DeviceResult]) -> bool {
        if !self.ok() {
            return false;
        }
        match self.agreement().map(|a| a.verdict) {
            Some(v) if v != Verdict::NotChecked => v.acceptable(),
            _ => devices.iter().filter(|d| d.ok()).count() == 1,
        }
    }
}

/// One model's sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelResult {
    /// Model name (config `name` / file stem).
    pub model: String,
    #[serde(default)]
    pub path: String,
    /// Configured family ("auto" when detected at load time; each run reports the actual one).
    #[serde(default)]
    pub family: String,
    /// RFC 3339 time the sweep started.
    #[serde(default)]
    pub timestamp: String,
    /// The run this result belongs to: the run's start time (RFC 3339, the same for every model
    /// of one run; [`super::history::new_run_id`]). None in files of older versions.
    #[serde(default)]
    pub run_id: Option<String>,
    /// Dataset ids, comma separated.
    #[serde(default)]
    pub image: String,
    /// Dataset ids.
    #[serde(default)]
    pub datasets: Vec<String>,
    #[serde(default)]
    pub images: usize,
    #[serde(default)]
    pub warmup: usize,
    #[serde(default)]
    pub repeat: usize,
    /// Device the model was configured to run on at benchmark time.
    #[serde(default)]
    pub configured: Option<String>,
    /// Device whose detections the others were compared with.
    #[serde(default)]
    pub reference: Option<String>,
    #[serde(default)]
    pub devices: Vec<DeviceResult>,
    /// Options not tried because they cannot run here (sweeps over every runnable option).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped: Vec<String>,
    pub recommended: Option<String>,
    #[serde(default)]
    pub recommendation: String,
    /// Why the model could not be benchmarked at all (e.g. the file is missing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// What the best confidence threshold optimizes (config `benchmark.threshold_objective`).
    #[serde(default)]
    pub threshold_objective: Objective,
    /// Best confidence threshold (from the recommended device's curves).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<ThresholdAdvice>,
    /// Share of the benchmarked frames the model trained on, 0..=1
    /// ([`super::trained_on`]); None = unknown (no training record, or the run's list is gone).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trained_on_share: Option<f64>,
    /// "Your cameras" frames left out of this model's run because it trained or validated on
    /// them ([`super::cameras::for_model`]); None for a model without a training record or a run
    /// without the set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_out: Option<LeftOut>,
    /// An As served result (`<model>+served`, [`super::variant`]): the serving settings it ran
    /// with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served: Option<ServedSettings>,
    /// Answers only (`GET /v1/benchmark`, [`super::current::rebase`]): the model's serving
    /// settings changed since this As served run (their fingerprint differs now); None for a
    /// bare result or a model no longer configured. Never read from a file.
    #[serde(default, skip_deserializing, skip_serializing_if = "Option::is_none")]
    pub stale_rules: Option<bool>,
}

/// The frames of a set left out of one model's run ([`ModelResult::left_out`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeftOut {
    /// The set ([`super::cameras::ID`]).
    pub set: String,
    /// Frames left out: `trained + validated`.
    pub frames: usize,
    /// In its training run's `train.txt`.
    pub trained: usize,
    /// In its training run's `valid.txt`.
    pub validated: usize,
    /// Its training record exists but its lists do not read: nothing could be left out (why).
    /// Such a model is scored on every frame and never "best" on the set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unknown: Option<String>,
}

impl LeftOut {
    /// Why, in one sentence.
    pub fn why(&self) -> String {
        if let Some(u) = &self.unknown {
            return u.clone();
        }
        match (self.trained, self.validated) {
            (0, 0) => "it trained and validated on none of these frames".into(),
            (t, 0) => format!("{t} frame(s) it trained on left out"),
            (0, v) => format!("{v} frame(s) it validated on left out"),
            (t, v) => format!("{t} frame(s) it trained on and {v} it validated on left out"),
        }
    }
}

/// The serving settings of an As served result ([`ModelResult::served`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServedSettings {
    /// [`super::variant::served_fingerprint`] at the run.
    pub fingerprint: String,
    /// What ran ([`super::PipelineVariant::describe`]).
    #[serde(default)]
    pub rules: String,
}

/// What [`ModelResult::summary_in_place`] moves aside: per-image runs, eval predictions and the
/// threshold sweep.
type RunDetails = (
    Vec<super::ImageRun>,
    Vec<Vec<super::PredBox>>,
    Option<super::threshold::ThresholdSweep>,
);

impl ModelResult {
    /// An empty result for `job` (devices are added by the sweep).
    pub fn new(job: &Job, bench: &Bench, configured: Option<String>) -> Self {
        Self {
            model: job.name.clone(),
            path: job.path.display().to_string(),
            family: job.family.to_string(),
            timestamp: now(),
            run_id: None,
            image: bench.describe_sets(),
            datasets: bench.sets.iter().map(|s| s.id.clone()).collect(),
            images: bench.image_count(),
            warmup: bench.warmup,
            repeat: bench.repeat,
            configured,
            reference: None,
            devices: Vec::new(),
            skipped: Vec::new(),
            recommended: None,
            recommendation: String::new(),
            error: None,
            threshold_objective: Objective::default(),
            threshold: None,
            trained_on_share: None,
            left_out: None,
            served: job.variant.as_ref().and_then(|v| {
                v.served.as_ref().map(|s| ServedSettings {
                    fingerprint: s.fingerprint.clone(),
                    rules: v.describe(),
                })
            }),
            stale_rules: None,
        }
    }

    /// A model that could not be benchmarked.
    pub fn failed(model: &str, path: &str, error: String) -> Self {
        Self {
            model: model.to_string(),
            path: path.to_string(),
            family: String::new(),
            timestamp: now(),
            run_id: None,
            image: String::new(),
            datasets: Vec::new(),
            images: 0,
            warmup: 0,
            repeat: 0,
            configured: None,
            reference: None,
            devices: Vec::new(),
            skipped: Vec::new(),
            recommended: None,
            recommendation: String::new(),
            error: Some(error),
            threshold_objective: Objective::default(),
            threshold: None,
            trained_on_share: None,
            left_out: None,
            served: None,
            stale_rules: None,
        }
    }

    /// Recompute the reference, each device's agreement and the recommendation.
    pub fn finish(&mut self) {
        // The reference run is taken out of its slot and put back, never cloned (BM-11).
        let found = REFERENCE_DEVICES.iter().find_map(|r| {
            let spec = r.to_string();
            self.devices
                .iter()
                .position(|d| d.device == spec && d.ok())
                .map(|i| (i, spec))
        });
        let mut reference = found.and_then(|(i, spec)| {
            let run = self.devices.get_mut(i)?.run.take()?;
            Some((i, spec, run))
        });
        self.reference = reference.as_ref().map(|(_, s, _)| s.clone());
        if let Some((_, spec, run)) = reference.as_mut() {
            run.agreement = Some(Agreement {
                reference: spec.clone(),
                // Every image's detections (the first image's for results of old versions).
                matched: if run.per_image.is_empty() {
                    run.detections.len()
                } else {
                    run.per_image.iter().map(|i| i.preds.len()).sum()
                },
                only_device: 0,
                only_reference: 0,
                max_confidence_diff: 0.0,
                mean_confidence_diff: 0.0,
                score: 1.0,
                verdict: Verdict::Reference,
                images: run.per_image.len().max(1),
            });
        }
        for d in &mut self.devices {
            let ok = d.ok();
            let Some(run) = d.run.as_mut() else { continue };
            run.agreement = match &reference {
                Some((_, spec, reference)) if ok => Some(run_agreement(run, reference, spec)),
                None if ok => Some(Agreement::not_checked()),
                _ => None,
            };
        }
        if let Some((i, _, run)) = reference
            && let Some(d) = self.devices.get_mut(i)
        {
            d.run = Some(run);
        }
        let rec = recommend(&self.devices, self.configured.as_deref(), NOISE_MARGIN);
        self.recommended = rec.device;
        self.recommendation = match &self.reference {
            Some(_) => rec.reason,
            None if self.recommended.is_some() => format!(
                "{} (no CPU reference ran, detections not checked against CPU)",
                rec.reason
            ),
            None => rec.reason,
        };
        self.threshold = super::threshold::advise(
            &self.devices,
            self.recommended.as_deref(),
            self.threshold_objective,
        );
        if self.recommended.is_some()
            && let Some(t) = self.threshold.as_ref().and_then(ThresholdAdvice::summary)
        {
            self.recommendation.push_str("; ");
            self.recommendation.push_str(&t);
        }
    }

    /// What the run shared the machine with, one sentence per device that ran beside live
    /// detection requests ([`RunResult::live_requests`]) or GPU video decode
    /// ([`RunResult::video_decode_pct`], mean of at least [`SHOWN_DECODE_PCT`]): the run's
    /// warnings and the page say so next to its numbers.
    pub fn shared_load_warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        for d in &self.devices {
            let Some(r) = d.run.as_ref() else { continue };
            if let Some(w) = shared_load_text(r) {
                out.push(format!("{} on {}: {w}", self.model, d.device));
            }
        }
        out
    }

    /// Grades of the recommended device (tests).
    #[cfg(test)]
    pub fn recommended_grades(&self) -> Option<&Grades> {
        let rec = self.recommended.as_deref()?;
        self.devices.iter().find(|d| d.device == rec)?.grades()
    }

    /// A copy without per-image details and per-device threshold curves (for polling; the
    /// threshold advice keeps the chosen device's curve).
    pub fn summary(&self) -> Self {
        let mut m = self.clone();
        for d in &mut m.devices {
            if let Some(r) = d.run.as_mut() {
                r.per_image.clear();
                r.eval_preds.clear();
                if let Some(a) = r.accuracy.as_mut() {
                    a.sweep = None;
                }
            }
        }
        m
    }

    /// [`Self::summary`] without cloning the details (BM-11): they are moved aside, the
    /// rest is cloned, and they are moved back, so `self` is unchanged afterwards.
    pub fn summary_in_place(&mut self) -> Self {
        let details: Vec<Option<RunDetails>> = self
            .devices
            .iter_mut()
            .map(|d| {
                d.run.as_mut().map(|r| {
                    (
                        std::mem::take(&mut r.per_image),
                        std::mem::take(&mut r.eval_preds),
                        r.accuracy.as_mut().and_then(|a| a.sweep.take()),
                    )
                })
            })
            .collect();
        let summary = self.clone();
        for (d, det) in self.devices.iter_mut().zip(details) {
            if let (Some(r), Some((per_image, eval_preds, sweep))) = (d.run.as_mut(), det) {
                r.per_image = per_image;
                r.eval_preds = eval_preds;
                if let Some(a) = r.accuracy.as_mut() {
                    a.sweep = sweep;
                }
            }
        }
        summary
    }

    /// The device row with the lowest total p50 among successful runs.
    pub fn fastest(&self) -> Option<&DeviceResult> {
        self.devices
            .iter()
            .filter_map(|d| d.total_p50().map(|p| (d, p)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(d, _)| d)
    }
}

/// A mean GPU video-decode load below this (percent) is not worth a warning (an idle engine
/// reads 0-1%).
pub const SHOWN_DECODE_PCT: f64 = 1.0;

/// What a run shared the machine with: "measured while serving 14 requests/min; Blue Iris /
/// other video decode on the GPU: 31% during the run (max 48%)"; None when neither was seen.
pub fn shared_load_text(r: &RunResult) -> Option<String> {
    let mut parts = Vec::new();
    if let (Some(n), Some(per_min)) = (r.live_requests, r.live_requests_per_min)
        && n > 0
    {
        parts.push(format!(
            "measured while serving {} requests/min ({n} live requests during the timed runs)",
            round_rate(per_min)
        ));
    }
    if let Some(v) = r.video_decode_pct
        && v.mean >= SHOWN_DECODE_PCT
    {
        parts.push(format!(
            "Blue Iris / other video decode on the GPU: {:.0}% during the run (max {:.0}%)",
            v.mean, v.max
        ));
    }
    (!parts.is_empty()).then(|| parts.join("; "))
}

/// A run's first load (compile + request creation) as shown: "2.1 s, cached" (an OpenVINO /
/// TensorRT / CoreML cache hit), "24 s, compiled" (a miss: compiled and cached now), "0.8 s" (a
/// runtime without a compile cache), "3.0 s, cache off", "3.0 s, cache unknown". Twin:
/// `BenchCore.loadText` in `assets/bench-core.js` (tests/it/js_bench.rs).
pub fn first_load_text(compile_ms: f64, cache: &str) -> String {
    let s = compile_ms.max(0.0) / 1e3;
    let secs = if s >= 10.0 {
        format!("{s:.0} s")
    } else {
        format!("{s:.1} s")
    };
    match cache {
        "hit" => format!("{secs}, cached"),
        "miss" => format!("{secs}, compiled"),
        "disabled" => format!("{secs}, cache off"),
        "unknown" => format!("{secs}, cache unknown"),
        _ => secs,
    }
}

/// A requests/min figure as shown: whole numbers from 10 up, one decimal below.
fn round_rate(per_min: f64) -> String {
    if per_min >= 10.0 {
        format!("{per_min:.0}")
    } else {
        format!("{per_min:.1}")
    }
}

/// Host facts recorded with the results.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct HardwareSummary {
    #[serde(default)]
    pub os: String,
    #[serde(default)]
    pub arch: String,
    #[serde(default)]
    pub cpu: String,
    #[serde(default)]
    pub gpus: Vec<String>,
}

impl HardwareSummary {
    /// The results were measured on `hw`'s GPUs: same OS/arch and the same GPUs (index and
    /// name) in the same order, so `ort:directml:N` / `openvino:gpu.N` still name the same
    /// devices. Other GPU facts (VRAM, CUDA details) may differ.
    pub fn same_gpus(&self, hw: &HardwareInfo) -> bool {
        self.os == hw.os
            && self.arch == hw.arch
            && self.gpus.len() == hw.gpus.len()
            && self
                .gpus
                .iter()
                .zip(&hw.gpus)
                .all(|(s, g)| s.starts_with(&format!("#{} {} (", g.index, g.name)))
    }

    /// `#0 Name` of a recorded GPU string, without the trailing `(vendor, kind, VRAM, CUDA)`
    /// facts ([`GpuAdapter`]'s Display; the facts themselves contain no parenthesis).
    pub(crate) fn gpu_key(s: &str) -> &str {
        s.rfind(" (").map_or(s, |i| &s[..i]).trim()
    }

    /// Why results recorded on `self` are not comparable with ones measured on `other`, or
    /// None when they are: same OS/arch, the same GPUs (index and name, in order; VRAM and
    /// CUDA facts may differ, like [`Self::same_gpus`]) and the same CPU when both name one.
    pub fn difference(&self, other: &Self) -> Option<String> {
        if self.os != other.os || self.arch != other.arch {
            return Some(format!(
                "the platform changed ({} {} -> {} {})",
                self.os, self.arch, other.os, other.arch
            ));
        }
        let (a, b) = (self.cpu.trim(), other.cpu.trim());
        if !a.is_empty() && !b.is_empty() && a != b {
            return Some(format!("the CPU changed ({a} -> {b})"));
        }
        let a: Vec<&str> = self.gpus.iter().map(|g| Self::gpu_key(g)).collect();
        let b: Vec<&str> = other.gpus.iter().map(|g| Self::gpu_key(g)).collect();
        if a != b {
            let list = |v: &[&str]| {
                if v.is_empty() {
                    "none".to_string()
                } else {
                    v.join(", ")
                }
            };
            return Some(format!("the GPUs changed ({} -> {})", list(&a), list(&b)));
        }
        None
    }

    pub fn current() -> Self {
        let hw = crate::backend::detect::hardware();
        Self {
            os: hw.os.clone(),
            arch: hw.arch.clone(),
            cpu: crate::system_info::cpu_name(),
            gpus: hw.gpus.iter().map(|g| g.to_string()).collect(),
        }
    }
}

/// Runtime versions recorded with the results.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct RuntimeVersions {
    pub openvino: Option<String>,
    pub onnxruntime: Option<String>,
    pub onnxruntime_flavor: Option<String>,
}

impl RuntimeVersions {
    pub fn of(rt: &crate::backend::Runtimes) -> Self {
        let info = rt.info();
        Self {
            openvino: (!info.openvino_version.is_empty()).then_some(info.openvino_version),
            onnxruntime: rt.onnxruntime_version(),
            onnxruntime_flavor: rt
                .has_ort()
                .then(|| rt.probe().ort.flavor.clone())
                .flatten(),
        }
    }
}

/// One image of a dataset as recorded in the results (for the drill-down).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageInfo {
    pub file: String,
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub tags: Vec<String>,
    /// Ground truth (or pseudo ground truth) used for scoring.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objects: Option<Vec<GtBox>>,
    /// The scene the service computes for the frame ([`super::ImageRun::scene`], filled from
    /// the runs by [`BenchmarkResults::with_sets`]); None in results saved before it was
    /// recorded (the scene splits then read the manifest's tags, [`super::images::in_split`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<crate::image_stats::Scene>,
    /// The image's cross-validation group: its camera day (`<camera>/<date>`) on "Your cameras"
    /// ([`super::cameras::group_of`]); None on every other set (folded image by image).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
}

impl ImageInfo {
    /// The camera day (`<camera>/<date>`) the image is from: its [`Self::group`], else its
    /// `camera:` and `date:` tags (held-out and exported sets, which are folded image by image);
    /// None without both, or with the date the trainer writes for one it does not know.
    pub fn camera_day(&self) -> Option<String> {
        let undated =
            |t: &String| t.strip_prefix("date:") == Some(crate::training::dataset::UNKNOWN);
        self.group.clone().or_else(|| {
            super::cameras::group_of(&self.tags).filter(|_| !self.tags.iter().any(undated))
        })
    }
}

/// A dataset as recorded in the results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageSetInfo {
    pub id: String,
    #[serde(default)]
    pub title: String,
    pub kind: SetKind,
    /// Directory of the images (None for the embedded sample).
    #[serde(default)]
    pub dir: Option<std::path::PathBuf>,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub attribution: String,
    #[serde(default)]
    pub source: String,
    pub ground_truth: GroundTruth,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scored_labels: Option<Vec<String>>,
    pub images: Vec<ImageInfo>,
    /// "Your cameras" only: the ground-truth snapshot these results were saved with
    /// ([`super::cameras::snapshot::SnapshotId`]); `overlay` compares it with the file beside.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<super::cameras::snapshot::SnapshotId>,
    /// Set by a load whose snapshot is not the one recorded in [`Self::snapshot`]: why (the
    /// page offers a Re-score). Never written.
    #[serde(skip)]
    pub labels_stale: Option<String>,
}

impl ImageSetInfo {
    pub fn of(s: &ImageSet) -> Self {
        Self {
            snapshot: None,
            labels_stale: None,
            id: s.id.clone(),
            title: s.title.clone(),
            kind: s.kind,
            dir: s.dir.clone(),
            license: s.license.clone(),
            attribution: s.attribution.clone(),
            source: s.source.clone(),
            ground_truth: s.ground_truth.clone(),
            scored_labels: s.scored_labels.clone(),
            images: s
                .images
                .iter()
                .map(|i| ImageInfo {
                    file: i.file.clone(),
                    width: i.width,
                    height: i.height,
                    tags: i.tags.clone(),
                    objects: i.gt.clone(),
                    scene: None,
                    group: (s.id == super::cameras::ID)
                        .then(|| super::cameras::group_of(&i.tags))
                        .flatten(),
                })
                .collect(),
        }
    }

    /// The file of image `file`, when it is one of this set's images (no other path is ever
    /// served). None for the embedded sample. On "Your cameras" the name is the export's flat
    /// name of a review frame: its `<scene>/<camera>/<date>/<stem>.jpg` must parse and resolve to
    /// a regular file inside the folder ([`crate::collect::layout::resolve`]: no symlink out).
    pub fn image_path(&self, file: &str) -> Option<std::path::PathBuf> {
        if !super::images::safe_file_name(file) || !self.images.iter().any(|i| i.file == file) {
            return None;
        }
        let dir = self.dir.as_ref()?;
        if self.id == super::cameras::ID {
            let rel = crate::collect::labels::export::parse_flat_name(file)?;
            return crate::collect::layout::resolve(dir, &rel.jpg(), "jpg");
        }
        Some(dir.join(file))
    }
}

/// One row of the cross-model ranking: a model on its recommended device (or, in
/// [`BenchmarkResults::points`], on any device that ran).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RankRow {
    pub rank: usize,
    pub model: String,
    pub device: String,
    pub overall: Grade,
    pub overall_points: f64,
    pub accuracy: Option<Grade>,
    pub speed: Grade,
    pub p50_ms: f64,
    pub ap50: Option<f64>,
    /// Macro frame ROC AUC.
    pub roc_auc: Option<f64>,
    /// What the accuracy grade (and the ranking) was computed from.
    pub metric: AccuracyMetric,
    /// The accuracy score of `metric`.
    pub accuracy_score: Option<f64>,
    pub relative: bool,
    pub datasets: Vec<String>,
    /// `openvino` or `onnxruntime`.
    pub runtime: String,
    /// No other row of the same list is both at least as fast and at least as accurate
    /// (and strictly better in one): [`super::history::pareto`].
    pub best_tradeoff: bool,
    /// The run the model's result is from.
    pub run_id: Option<String>,
    /// From the newest run of the results.
    pub this_run: bool,
    pub trust: super::history::Trust,
    /// Recall / precision at the model's best confidence threshold on this device (the
    /// advice), else at the run's configured threshold.
    pub recall: Option<f64>,
    pub precision: Option<f64>,
    /// The threshold `recall` / `precision` are at.
    pub threshold: Option<f32>,
}

impl RankRow {
    /// The row of device `d` of `m`; None when it has no grades (did not run, fell back).
    fn of(m: &ModelResult, d: &DeviceResult, latest: Option<&str>) -> Option<(Self, Grades)> {
        let g = *d.grades()?;
        let run = d.run.as_ref()?;
        let acc = run.accuracy.as_ref();
        // At the best threshold of this device when the advice has one, else the configured.
        let best = m.threshold.as_ref().and_then(|a| {
            if a.device == d.device {
                a.best.clone()
            } else {
                a.by_device
                    .iter()
                    .find(|p| p.device == d.device)
                    .and_then(|p| p.best.clone())
            }
        });
        let (recall, precision, threshold) = match &best {
            Some(b) => (b.point.recall, b.point.precision, Some(b.threshold)),
            None => (
                acc.and_then(|a| a.overall.recall),
                acc.and_then(|a| a.overall.precision),
                acc.map(|a| a.threshold),
            ),
        };
        Some((
            Self {
                rank: 0,
                model: m.model.clone(),
                device: d.device.clone(),
                overall: g.overall,
                overall_points: g.overall_points,
                accuracy: g.accuracy,
                speed: g.speed,
                p50_ms: g.p50_ms,
                ap50: acc.and_then(|a| a.overall.ap50),
                roc_auc: acc.and_then(|a| a.roc_auc()),
                metric: g.metric,
                accuracy_score: g.accuracy_score,
                relative: g.relative,
                datasets: m.datasets.clone(),
                runtime: super::history::runtime_of(&d.device).to_string(),
                best_tradeoff: false,
                run_id: m.run_id.clone(),
                this_run: latest.is_some() && m.run_id.as_deref() == latest,
                trust: super::history::trust::device_trust(m, d),
                recall,
                precision,
                threshold,
            },
            g,
        ))
    }
}

/// `rows` (a [`BenchmarkResults::ranking`] or [`BenchmarkResults::points`]) in the order of
/// the goal's Compare view ([`crate::benchmark::eval::compare`] on the default set): a row's
/// place is its (model, device) position there, else the best position of its model; rows the
/// view does not have keep their order after those. `rank` is renumbered 1, 2, ...
pub fn follow_order(rows: Vec<RankRow>, order: &[(String, String)]) -> Vec<RankRow> {
    let key = crate::registry::normalize_name;
    // (position, 0 for the combo itself / 1 for its model's best place): a combo the view has
    // goes before another device of its model placed by that model's best combo.
    let place = |r: &RankRow| {
        let m = key(&r.model);
        order
            .iter()
            .position(|(om, od)| key(om) == m && *od == r.device)
            .map(|p| (p, 0))
            .or_else(|| {
                order
                    .iter()
                    .position(|(om, _)| key(om) == m)
                    .map(|p| (p, 1))
            })
    };
    type Keyed = (Option<(usize, u8)>, usize, RankRow);
    let mut keyed: Vec<Keyed> = rows
        .into_iter()
        .enumerate()
        .map(|(i, r)| (place(&r), i, r))
        .collect();
    keyed.sort_by_key(|(p, i, _)| (p.is_none(), p.unwrap_or((0, 0)), *i));
    keyed
        .into_iter()
        .enumerate()
        .map(|(n, (_, _, mut r))| {
            r.rank = n + 1;
            r
        })
        .collect()
}

/// Rank `rows` (best first, [`Grades::rank_cmp`]) and mark the best trade-offs among them.
fn ranked(mut rows: Vec<(RankRow, Grades)>) -> Vec<RankRow> {
    rows.sort_by(|a, b| Grades::rank_cmp(&a.1, &b.1));
    let marks = super::history::pareto(
        &rows
            .iter()
            .map(|(r, _)| (r.p50_ms, r.accuracy_score))
            .collect::<Vec<_>>(),
    );
    rows.into_iter()
        .zip(marks)
        .enumerate()
        .map(|(i, ((mut r, _), best))| {
            r.rank = i + 1;
            r.best_tradeoff = best;
            r
        })
        .collect()
}

/// The persisted results file: the latest sweep of every benchmarked model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkResults {
    /// Blue Onyx Prism version that wrote the file.
    #[serde(default)]
    pub version: String,
    /// RFC 3339 time of the last update.
    #[serde(default)]
    pub timestamp: String,
    #[serde(default)]
    pub hardware: HardwareSummary,
    #[serde(default)]
    pub runtimes: RuntimeVersions,
    #[serde(default)]
    pub models: Vec<ModelResult>,
    /// Datasets the models were run on (images, tags, ground truth).
    #[serde(default)]
    pub image_sets: Vec<ImageSetInfo>,
}

/// Tag of the benchmark stores' asides ([`crate::json_aside`]): `<name>.bad-<time>`.
pub(crate) const ASIDE_TAG: &str = "bad";

/// A benchmark store that exists and could not be read (as opposed to one read and found
/// damaged): kept in a load's error chain so [`load_or_move_aside`] refuses the save and never
/// sets the file aside (QA-032).
#[derive(Debug)]
pub(crate) struct Unreadable(pub std::io::Error);

impl std::fmt::Display for Unreadable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for Unreadable {}

/// The error of store `path` that could not be read (`e`, after the retries).
pub(crate) fn unreadable(path: &Path, e: std::io::Error) -> anyhow::Error {
    anyhow::Error::new(Unreadable(e)).context(format!("reading {}", path.display()))
}

/// Whether `e` says a store could not be read ([`Unreadable`]), not that it is damaged.
pub(crate) fn is_unreadable(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.is::<Unreadable>())
}

/// The text of `path`; None when it does not exist. A failed read is tried again
/// ([`crate::json_aside::read_retrying`]) and then an [`Unreadable`] error; text that is not
/// UTF-8 was read and is damaged (a plain error).
pub(crate) fn read_if_exists(path: &Path) -> Result<Option<String>> {
    let Some(bytes) = crate::json_aside::read_retrying(path).map_err(|e| unreadable(path, e))?
    else {
        return Ok(None);
    };
    String::from_utf8(bytes)
        .map(Some)
        .with_context(|| format!("parsing {}: not UTF-8 text", path.display()))
}

/// Parse the JSON object `text` (the file `path`) as `T` with its array field `list` taken
/// out and deserialized entry by entry as `E`. Entries that fail are dropped with a warning
/// naming the file and the entry (its `model` and `device` when present, else its position).
pub(crate) fn parse_lenient<T, E>(
    text: &str,
    list: &str,
    path: &Path,
) -> Result<(T, Vec<E>, Vec<String>)>
where
    T: serde::de::DeserializeOwned,
    E: serde::de::DeserializeOwned,
{
    let ctx = || format!("parsing {}", path.display());
    let mut v: serde_json::Value = serde_json::from_str(text).with_context(ctx)?;
    let obj = v
        .as_object_mut()
        .with_context(|| format!("parsing {}: not a JSON object", path.display()))?;
    let entries = match obj.remove(list) {
        None | Some(serde_json::Value::Null) => Vec::new(),
        Some(serde_json::Value::Array(a)) => a,
        Some(_) => anyhow::bail!("parsing {}: `{list}` is not a list", path.display()),
    };
    let head: T = serde_json::from_value(v).with_context(ctx)?;
    let mut items = Vec::with_capacity(entries.len());
    let mut warnings = Vec::new();
    for (i, e) in entries.into_iter().enumerate() {
        let name = entry_name(i + 1, &e);
        match serde_json::from_value::<E>(e) {
            Ok(x) => items.push(x),
            Err(err) => warnings.push(format!(
                "{}: dropped `{list}` entry {name}, which does not load: {err}",
                path.display()
            )),
        }
    }
    Ok((head, items, warnings))
}

/// How a warning names entry `n` (1-based) of a results list that does not load: `#3 ('model'
/// on device)`, `#3 ('model')` or `#3`, from the entry's `model` / `device` strings.
pub(super) fn entry_name(n: usize, e: &serde_json::Value) -> String {
    let field = |k: &str| e.get(k).and_then(|x| x.as_str());
    match (field("model"), field("device")) {
        (Some(m), Some(d)) => format!("#{n} ('{m}' on {d})"),
        (Some(m), None) => format!("#{n} ('{m}')"),
        _ => format!("#{n}"),
    }
}

/// What a lenient load of a store read: the value (None: no file), its warnings, and how many
/// entries it dropped (each also has a warning; other warnings may be there too).
pub(crate) struct Load<T> {
    pub value: Option<T>,
    pub warnings: Vec<String>,
    pub dropped: usize,
}

/// `load(path)` for a load-modify-save (the caller holds the store's lock), keeping what the
/// save could lose ([`crate::json_aside`]'s policy, QA-032 / QA-033 / QA-126):
///
/// - a file that cannot be read ([`Unreadable`], after the retries) is an error: nothing is set
///   aside or saved over it;
/// - a file that was read and does not load is moved aside to `<name>.bad-<time>` (copied when
///   the rename fails, once per content) with a warning, and the caller starts without it;
///   when it cannot be set aside at all, an error;
/// - a file that loaded but dropped entries (a later version's, a hand edit) is copied whole
///   to such an aside before the caller's save drops them for good (once per content); when
///   that copy fails, an error.
///
/// Warnings are logged and returned. An error means the caller must not save.
pub(crate) fn load_or_move_aside<T>(
    path: &Path,
    load: impl Fn(&Path) -> Result<Load<T>>,
) -> Result<(Option<T>, Vec<String>)> {
    load_or_move_aside_with(path, load, &|from, to| std::fs::rename(from, to))
}

/// [`load_or_move_aside`] with the rename step given (tests make it fail, as Windows does for a
/// file another process holds).
pub(crate) fn load_or_move_aside_with<T>(
    path: &Path,
    load: impl Fn(&Path) -> Result<Load<T>>,
    rename: &dyn Fn(&Path, &Path) -> std::io::Result<()>,
) -> Result<(Option<T>, Vec<String>)> {
    match load(path) {
        Ok(Load {
            value,
            mut warnings,
            dropped,
        }) => {
            if dropped > 0 {
                let (aside, new) =
                    crate::json_aside::copy_aside(path, ASIDE_TAG).with_context(|| {
                        format!(
                            "not overwriting {}: {dropped} entr{} that do not load could not be \
                         copied aside first; check the disk and the permissions of its folder",
                            path.display(),
                            if dropped == 1 { "y" } else { "ies" }
                        )
                    })?;
                warnings.push(if new {
                    format!(
                        "{}: kept a copy of the whole file, with the {dropped} dropped entr{}, \
                         in {} before saving; restore from it by hand with a version that \
                         reads them",
                        path.display(),
                        if dropped == 1 { "y" } else { "ies" },
                        aside.display()
                    )
                } else {
                    format!(
                        "{}: the dropped entries are already kept in {}",
                        path.display(),
                        aside.display()
                    )
                });
            }
            for w in &warnings {
                tracing::warn!("{w}");
            }
            Ok((value, warnings))
        }
        Err(e) if is_unreadable(&e) => Err(e).with_context(|| {
            format!(
                "not overwriting {}: it cannot be read (another program may hold it, or this \
                 account may not be allowed to read it); check its permissions and try again",
                path.display()
            )
        }),
        Err(e) => {
            let (dest, how) = crate::json_aside::move_or_copy_aside_with(path, ASIDE_TAG, rename)
                .with_context(|| {
                format!(
                    "{} does not load ({e:#}) and could not be set aside; not overwriting it",
                    path.display()
                )
            })?;
            let w = match how {
                crate::json_aside::Aside::Moved => format!(
                    "{} does not load ({e:#}); moved it aside to {} and started a new file",
                    path.display(),
                    dest.display()
                ),
                _ => format!(
                    "{} does not load ({e:#}); it could not be moved (another program may hold \
                     it), so it was {} {} and the new file replaces it",
                    path.display(),
                    how.verb(),
                    dest.display()
                ),
            };
            tracing::warn!("{w}");
            Ok((None, vec![w]))
        }
    }
}

fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

impl BenchmarkResults {
    pub fn new(
        hardware: HardwareSummary,
        runtimes: RuntimeVersions,
        models: Vec<ModelResult>,
    ) -> Self {
        Self {
            version: crate::VERSION.to_string(),
            timestamp: now(),
            hardware,
            runtimes,
            models,
            image_sets: Vec::new(),
        }
    }

    /// With the datasets the models ran on.
    /// The results with `sets` as their image sets, each image's computed scene taken from the
    /// runs ([`super::ImageRun::scene`]: every run of the same frame computes the same one).
    pub fn with_sets(mut self, sets: &[ImageSet]) -> Self {
        self.image_sets = sets.iter().map(ImageSetInfo::of).collect();
        let mut scenes: HashMap<(String, String), crate::image_stats::Scene> = HashMap::new();
        for m in &self.models {
            for r in m.devices.iter().filter_map(|d| d.run.as_ref()) {
                for i in &r.per_image {
                    if let Some(sc) = i.scene {
                        scenes.entry((i.set.clone(), i.file.clone())).or_insert(sc);
                    }
                }
            }
        }
        for set in &mut self.image_sets {
            for img in &mut set.images {
                img.scene = scenes.get(&(set.id.clone(), img.file.clone())).copied();
            }
        }
        self
    }

    pub fn image_set(&self, id: &str) -> Option<&ImageSetInfo> {
        self.image_sets.iter().find(|s| s.id == id)
    }

    /// Models ranked by the grades of their recommended device (best first): "the best model
    /// for this machine" is the first row.
    pub fn ranking(&self) -> Vec<RankRow> {
        let latest = super::history::view::latest_run_id(self);
        ranked(
            self.models
                .iter()
                .filter_map(|m| {
                    let rec = m.recommended.as_deref()?;
                    let d = m.devices.iter().find(|d| d.device == rec)?;
                    RankRow::of(m, d, latest.as_deref())
                })
                .collect(),
        )
    }

    /// Every model on every device that ran (with grades), ranked like [`Self::ranking`], the
    /// best trade-offs marked over all of them (the Compare scatter).
    pub fn points(&self) -> Vec<RankRow> {
        let latest = super::history::view::latest_run_id(self);
        ranked(
            self.models
                .iter()
                .flat_map(|m| {
                    m.devices
                        .iter()
                        .filter_map(|d| RankRow::of(m, d, latest.as_deref()))
                        .collect::<Vec<_>>()
                })
                .collect(),
        )
    }

    /// The metric the grades were computed from (the first graded run's; AP50 without any).
    pub fn accuracy_metric(&self) -> AccuracyMetric {
        self.models
            .iter()
            .flat_map(|m| m.devices.iter())
            .find_map(|d| d.run.as_ref()?.grades.filter(|g| g.accuracy.is_some()))
            .map_or(AccuracyMetric::Ap50, |g| g.metric)
    }

    /// Re-grade every run on `metric` with `weights` from its stored accuracy and speed, and
    /// recompute each model's recommendation: models kept from earlier runs (merged results)
    /// are then graded like the new ones, so the ranking compares like with like.
    pub fn regrade(&mut self, metric: AccuracyMetric, weights: Weights) {
        for m in &mut self.models {
            let mut changed = false;
            for d in &mut m.devices {
                let Some(run) = d.run.as_mut() else { continue };
                let Some(old) = run.grades else { continue };
                // A score against the model's own pseudo labels (results of older versions) is
                // no accuracy (B10).
                let score = run
                    .accuracy
                    .as_ref()
                    .filter(|a| !a.scored_on_own_labels(&m.model))
                    .and_then(|a| a.score(metric));
                let g = Grades::with_metric(metric, score, old.p50_ms, weights, old.relative);
                if g != old {
                    run.grades = Some(g);
                    changed = true;
                }
            }
            if changed {
                m.finish();
            }
        }
    }

    /// A copy without per-image details (for polling).
    pub fn summary(&self) -> Self {
        let mut r = self.clone();
        r.models = r.models.iter().map(ModelResult::summary).collect();
        for s in &mut r.image_sets {
            for i in &mut s.images {
                i.objects = None;
            }
        }
        r
    }

    /// The file at `path`; None when it does not exist. Model entries that do not load are
    /// dropped (logged); see [`Self::load_with_warnings`].
    pub fn load(path: &Path) -> Result<Option<Self>> {
        let (r, warnings) = Self::load_with_warnings(path)?;
        for w in warnings {
            tracing::warn!("{w}");
        }
        Ok(r)
    }

    /// [`Self::load`] returning the warnings instead of logging them: the `models` list is
    /// deserialized entry by entry, so one bad entry drops only that entry (with a warning
    /// naming it). An unreadable or unparsable file is an error.
    pub fn load_with_warnings(path: &Path) -> Result<(Option<Self>, Vec<String>)> {
        Self::load_counted(path).map(|l| (l.value, l.warnings))
    }

    /// [`Self::load_with_warnings`] with the count of model entries dropped.
    fn load_counted(path: &Path) -> Result<Load<Self>> {
        let Some(text) = read_if_exists(path)? else {
            return Ok(Load {
                value: None,
                warnings: Vec::new(),
                dropped: 0,
            });
        };
        let (mut r, models, mut warnings) =
            parse_lenient::<Self, ModelResult>(&text, "models", path)?;
        let dropped = warnings.len();
        r.models = models;
        // "Your cameras" is scored against its snapshot, kept beside the file.
        warnings.extend(super::cameras::snapshot::overlay(&mut r, path));
        Ok(Load {
            value: Some(r),
            warnings,
            dropped,
        })
    }

    /// The previous results to merge a new run into before saving ([`load_or_move_aside`]):
    /// like [`Self::load_with_warnings`], but a file that does not load is set aside with a
    /// warning instead of being overwritten by the next save, and a file whose entries were
    /// dropped is first copied aside whole. Errors when the file cannot be read, or what the
    /// save would lose cannot be kept (the caller must then not save).
    pub fn load_for_merge(path: &Path) -> Result<(Option<Self>, Vec<String>)> {
        load_or_move_aside(path, Self::load_counted)
    }

    /// [`Self::load`], logging (not returning) errors.
    pub fn load_or_warn(path: &Path) -> Option<Self> {
        Self::load(path)
            .map_err(|e| tracing::warn!("{e:#}"))
            .ok()
            .flatten()
    }

    /// Write pretty JSON through a temporary file of its own and a rename (readers never see
    /// half a file, [`super::results_io::write_atomic`]). The labels of "Your cameras" stay out
    /// (they are its snapshot's, [`super::cameras::snapshot::strip`]). A load-modify-save holds
    /// [`super::results_io::lock`].
    pub fn save(&self, path: &Path) -> Result<()> {
        let text = serde_json::to_string_pretty(&*super::cameras::snapshot::strip(self))?;
        super::results_io::write_atomic(path, text.as_bytes())
    }

    /// Why `self`'s results (an earlier run) are not comparable with `new`'s, or None: the
    /// hardware differs ([`HardwareSummary::difference`]) or a runtime version changed.
    pub fn incomparable(&self, new: &Self) -> Option<String> {
        if let Some(d) = self.hardware.difference(&new.hardware) {
            return Some(d);
        }
        if self.runtimes != new.runtimes {
            let v = |r: &RuntimeVersions| {
                format!(
                    "OpenVINO {}, ONNX Runtime {}{}",
                    r.openvino.as_deref().unwrap_or("none"),
                    r.onnxruntime.as_deref().unwrap_or("none"),
                    r.onnxruntime_flavor
                        .as_deref()
                        .map(|f| format!(" ({f})"))
                        .unwrap_or_default()
                )
            };
            return Some(format!(
                "the runtime versions changed ({} -> {})",
                v(&self.runtimes),
                v(&new.runtimes)
            ));
        }
        None
    }

    /// The warning for a merge of `new` into `previous` that drops the previous results
    /// ([`Self::merge`]), naming what changed and how many models are lost; None when they are
    /// kept (or there are none).
    pub fn merge_warning(previous: Option<&Self>, new: &Self) -> Option<String> {
        let prev = previous?;
        let reason = prev.incomparable(new)?;
        let new_keys: Vec<String> = new
            .models
            .iter()
            .map(|m| crate::registry::normalize_name(&m.model))
            .collect();
        let lost: Vec<&str> = prev
            .models
            .iter()
            .filter(|m| !new_keys.contains(&crate::registry::normalize_name(&m.model)))
            .map(|m| m.model.as_str())
            .collect();
        if lost.is_empty() {
            return None;
        }
        Some(format!(
            "The earlier benchmark results of {} were dropped. They were measured with other \
             hardware or runtimes: {reason}, so their timings are not comparable. Benchmark \
             those models again to rank them with this run.",
            lost.join(", ")
        ))
    }

    /// Fold `new` into the previous results: models in `new` replace their previous entries
    /// (matched by normalized name), other models are kept, unless the hardware or runtime
    /// versions changed ([`Self::incomparable`]; then the previous results are dropped as not
    /// comparable, see [`Self::merge_warning`]). A set of `new` replaces the previous one but
    /// keeps the previous images the kept models' runs still score ([`upsert_sets`]): a later
    /// run of fewer frames leaves the earlier runs their frames.
    pub fn merge(previous: Option<Self>, new: Self) -> Self {
        let (mut merged, comparable) = Self::merge_parts(previous, new);
        if comparable {
            merged.retain_referenced_sets();
        }
        merged
    }

    /// [`Self::merge`] without dropping the image sets no model refers to: a run that saves
    /// its models one at a time drops them after its last model ([`Self::retain_referenced_sets`]).
    pub(super) fn merge_keep_sets(previous: Option<Self>, new: Self) -> Self {
        Self::merge_parts(previous, new).0
    }

    /// The merged results with every image set kept, and whether `previous` was merged (it
    /// existed and was comparable).
    fn merge_parts(previous: Option<Self>, new: Self) -> (Self, bool) {
        let Some(prev) = previous else {
            return (new, false);
        };
        if prev.incomparable(&new).is_some() {
            return (new, false);
        }
        let key = |m: &ModelResult| crate::registry::normalize_name(&m.model);
        let mut models: Vec<ModelResult> = prev.models;
        for m in new.models {
            match models.iter_mut().find(|p| key(p) == key(&m)) {
                Some(slot) => *slot = m,
                None => models.push(m),
            }
        }
        let image_sets = upsert_sets(prev.image_sets, new.image_sets, &models);
        let merged = Self {
            models,
            image_sets,
            ..new
        };
        (merged, true)
    }

    /// Keep only the image sets some model still refers to.
    pub(super) fn retain_referenced_sets(&mut self) {
        let models = &self.models;
        self.image_sets
            .retain(|s| models.iter().any(|m| m.datasets.contains(&s.id)));
    }

    /// The latest result for model `name` (normalized match).
    pub fn find(&self, name: &str) -> Option<&ModelResult> {
        let key = crate::registry::normalize_name(name);
        self.models
            .iter()
            .find(|m| crate::registry::normalize_name(&m.model) == key)
    }

    /// The measured `auto` order of model `name` on `hw` ([`speed_order`] of its latest sweep):
    /// None when it has no results, they were measured on other GPUs
    /// ([`HardwareSummary::same_gpus`]) or no device qualified. Specs that no longer parse are
    /// dropped.
    pub fn auto_order(&self, name: &str, hw: &HardwareInfo) -> Option<Vec<Device>> {
        if !self.hardware.same_gpus(hw) {
            return None;
        }
        let order: Vec<Device> = speed_order(&self.find(name)?.devices)
            .into_iter()
            .filter_map(|s| crate::backend::spec::parse(s).ok()?.device().copied())
            .collect();
        (!order.is_empty()).then_some(order)
    }

    /// `(model, recommended device)` of every model with a recommendation, optionally limited
    /// to `only` (normalized names).
    pub fn recommendations(&self, only: Option<&[String]>) -> Vec<(String, String)> {
        let wanted = |name: &str| {
            only.is_none_or(|o| {
                o.iter().any(|n| {
                    crate::registry::normalize_name(n) == crate::registry::normalize_name(name)
                })
            })
        };
        self.models
            .iter()
            .filter(|m| wanted(&m.model))
            .filter_map(|m| m.recommended.as_ref().map(|d| (m.model.clone(), d.clone())))
            .collect()
    }
}

/// `sets` with each of `new` in the place of the set of the same id (else appended): the new
/// set, followed by the images of the previous one it does not hold that a run of `models`
/// still scores (`per_image` of that set; the new set's labels win for the images both hold).
pub fn upsert_sets(
    mut sets: Vec<ImageSetInfo>,
    new: Vec<ImageSetInfo>,
    models: &[ModelResult],
) -> Vec<ImageSetInfo> {
    for s in new {
        match sets.iter_mut().find(|p| p.id == s.id) {
            Some(slot) => {
                let old = std::mem::replace(slot, s);
                let scored: std::collections::HashSet<&str> = models
                    .iter()
                    .flat_map(|m| m.devices.iter())
                    .filter_map(|d| d.run.as_ref())
                    .flat_map(|r| r.per_image.iter())
                    .filter(|i| i.set == old.id)
                    .map(|i| i.file.as_str())
                    .collect();
                let have: std::collections::HashSet<String> =
                    slot.images.iter().map(|i| i.file.clone()).collect();
                slot.images.extend(
                    old.images
                        .into_iter()
                        .filter(|i| scored.contains(i.file.as_str()) && !have.contains(&i.file)),
                );
            }
            None => sets.push(s),
        }
    }
    sets
}

#[cfg(test)]
mod tests;
