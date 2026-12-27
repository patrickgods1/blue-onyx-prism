//! One model's sweep as `benchmark.json` keeps it ([`ModelResult`]): each device's run
//! ([`DeviceResult`]), the frames left out ([`LeftOut`]), what [`ModelResult::finish`] concludes
//! from the runs, and the sentences on what a run shared the machine with ([`shared_load_text`])
//! and on its first load ([`first_load_text`]). The order of the fields is the order in the file.

use super::super::burst::{refused_text, refused_too_many};
use super::super::grade::Grades;
use super::super::threshold::{Objective, ThresholdAdvice};
use super::super::{Bench, Job, REFERENCE_DEVICES, RunResult};
use super::{Agreement, NOISE_MARGIN, Verdict, now, recommend, run_agreement};
use crate::backend::spec::Device;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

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

    /// The refused and the sent requests of its burst test when it refused too many
    /// ([`refused_too_many`]; also when none was answered). None without a burst test and with one
    /// that sent nothing: that says nothing about the device.
    fn burst_refused(&self) -> Option<(usize, usize)> {
        let b = self.run.as_ref()?.burst.as_ref()?;
        let refused = b.unanswered();
        refused_too_many(refused, b.requests).then_some((refused, b.requests))
    }

    /// "refused 126 of 144 burst requests" when its burst test refused too many; else None.
    pub fn burst_refusal(&self) -> Option<String> {
        self.burst_refused()
            .map(|(refused, sent)| refused_text(refused, sent))
    }

    /// The device that did better in the burst test first: one that did not refuse too many, then
    /// the lower refused share. Two that did not are equal.
    pub(super) fn burst_cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self.burst_refused(), other.burst_refused()) {
            (Some((a, n)), Some((b, m))) => (a as u128 * m as u128).cmp(&(b as u128 * n as u128)),
            (a, b) => a.is_some().cmp(&b.is_some()),
        }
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
    /// of one run; [`super::super::history::new_run_id`]). None in files of older versions.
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
    /// ([`super::super::trained_on`]); None = unknown (no training record, or the run's list is
    /// gone).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trained_on_share: Option<f64>,
    /// "Your cameras" frames left out of this model's run because it trained or validated on
    /// them ([`super::super::cameras::for_model`]); None for a model without a training record or a
    /// run without the set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_out: Option<LeftOut>,
    /// Dataset id -> the fingerprint of the labels the devices' accuracy rests on
    /// (`benchmark::label_print`), for the datasets with ground truth of their own. Empty in
    /// files of versions before 0.3.1. A run records it; a re-score renews it
    /// ([`super::super::cameras::rescore`]).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub label_prints: BTreeMap<String, String>,
    /// An As served result (`<model>+served`, [`super::super::variant`]): the serving settings it
    /// ran with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served: Option<ServedSettings>,
    /// Answers only (`GET /v1/benchmark`, [`super::super::current::rebase`]): the model's serving
    /// settings changed since this As served run (their fingerprint differs now); None for a
    /// bare result or a model no longer configured. Never read from a file.
    #[serde(default, skip_deserializing, skip_serializing_if = "Option::is_none")]
    pub stale_rules: Option<bool>,
}

/// The frames of a set left out of one model's run ([`ModelResult::left_out`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeftOut {
    /// The set ([`super::super::cameras::ID`]).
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
    /// [`super::super::variant::served_fingerprint`] at the run.
    pub fingerprint: String,
    /// What ran ([`super::super::PipelineVariant::describe`]).
    #[serde(default)]
    pub rules: String,
}

/// What [`ModelResult::summary_in_place`] moves aside: per-image runs, eval predictions and the
/// threshold sweep.
type RunDetails = (
    Vec<super::super::ImageRun>,
    Vec<Vec<super::super::PredBox>>,
    Option<super::super::threshold::ThresholdSweep>,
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
            label_prints: super::super::label_print::of_sets(bench.sets),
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
            label_prints: BTreeMap::new(),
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
        self.threshold = super::super::threshold::advise(
            &self.devices,
            self.recommended.as_deref(),
            self.threshold_objective,
        );
    }

    /// [`Self::recommendation`] without the threshold sentence versions before 0.3.1 wrote at its
    /// end: that is the best of the curve on every frame, not the threshold a save writes
    /// ([`super::super::eval::tune::suggestions`]).
    pub fn recommendation_text(&self) -> &str {
        self.recommendation
            .split_once("; P/R at the best confidence threshold ")
            .map_or(self.recommendation.as_str(), |(text, _)| text)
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
