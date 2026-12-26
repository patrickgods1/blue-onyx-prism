//! What the timed loop collects: one request's stage times ([`Sample`]), the stages overall and per
//! resolution bucket ([`Timings`]), one image's record ([`image_run`]), and the figures a run
//! records beside them ([`per_minute`], [`run_tuning`]).

use super::to_pred;
use crate::api::Prediction;
use crate::backend::Backend;
use crate::backend::spec::Runtime;
use crate::benchmark::images::{self, ImageSet};
use crate::benchmark::metrics::PredBox;
use crate::benchmark::{BucketSpeed, ImagePred, ImageRun, RunTuning, StageStats, Stats};
use crate::image_stats::Scene;
use std::collections::BTreeMap;
use std::time::Duration;

/// One request's timings (decode, preprocess, infer, postprocess; ms).
pub(in crate::benchmark) struct Sample {
    pub(in crate::benchmark) stages: [f64; 4],
    pub(in crate::benchmark) predictions: Vec<Prediction>,
    /// The evaluation boxes (with their windows for a variant, [`super::super::served`]).
    pub(in crate::benchmark) eval: Vec<PredBox>,
    /// The frame's computed scene (the service's, after decode).
    pub(in crate::benchmark) scene: Scene,
    /// The night model answered it (As served).
    pub(in crate::benchmark) routed: bool,
}

/// `n` events over `over` as a rate per minute (0 over no time).
pub(in crate::benchmark) fn per_minute(n: u64, over: Duration) -> f64 {
    let min = over.as_secs_f64() / 60.0;
    if min > 0.0 { n as f64 / min } else { 0.0 }
}

/// What a compiled backend records of its tuning ([`super::RunResult::tuning`]): OpenVINO's hint as it
/// compiled, the in-flight requests it created (after its clamps) and the ONNX Runtime sessions.
pub(super) fn run_tuning(backend: &Backend, tuning: &crate::profile::DeviceTuning) -> RunTuning {
    let ov = backend.info().device.runtime == Runtime::OpenVino;
    RunTuning {
        hint: ov.then(|| backend.hint_and_streams().0.as_str().to_string()),
        inflight: backend.slots(),
        ort_sessions: if ov { 1 } else { tuning.ort_sessions },
    }
}

/// What the timed runs of [`super::Bench::time`] collect.
pub(super) struct Timings {
    /// Per run: decode, preprocess, infer, postprocess, total (ms).
    pub(super) samples: [Vec<f64>; 5],
    /// Per resolution bucket: pre (decode + preprocess), infer, post, total samples (ms) and
    /// the image count.
    pub(super) by_res: BTreeMap<&'static str, ([Vec<f64>; 4], usize)>,
    pub(super) per_image: Vec<ImageRun>,
    /// Per image: the last run's predictions at the evaluation threshold.
    pub(super) eval_preds: Vec<Vec<PredBox>>,
    pub(super) total_iters: usize,
    /// Time of the timed iterations (throughput): each run's wait for its frame plus its served
    /// stages, at least its frame's decode ([`super::iteration_time`]; B6).
    pub(super) loop_time: Duration,
    /// The frames were read and decoded ahead ([`super::Bench::timed_runs_ahead`]).
    pub(super) pipelined: bool,
    /// Images the night model answered (As served).
    pub(super) routed: usize,
}

impl Timings {
    /// Add one run's stage timings (overall and to its resolution bucket); returns its total.
    pub(super) fn record(&mut self, bucket: &'static str, sample: &Sample) -> f64 {
        let total: f64 = sample.stages.iter().sum();
        for (dst, v) in self.samples.iter_mut().zip(sample.stages) {
            dst.push(v);
        }
        self.samples[4].push(total);
        let e = self.by_res.entry(bucket).or_default();
        e.0[0].push(sample.stages[0] + sample.stages[1]);
        e.0[1].push(sample.stages[2]);
        e.0[2].push(sample.stages[3]);
        e.0[3].push(total);
        total
    }

    pub(super) fn stage_stats(&self) -> StageStats {
        StageStats {
            decode: Stats::from_samples(&self.samples[0]),
            preprocess: Stats::from_samples(&self.samples[1]),
            infer: Stats::from_samples(&self.samples[2]),
            postprocess: Stats::from_samples(&self.samples[3]),
            total: Stats::from_samples(&self.samples[4]),
        }
    }

    /// Speed per resolution bucket with images, in [`images::RESOLUTION_BUCKETS`] order.
    pub(super) fn by_resolution(&self) -> Vec<BucketSpeed> {
        images::RESOLUTION_BUCKETS
            .iter()
            .filter_map(|b| {
                let (s, n) = self.by_res.get(b)?;
                let t = Stats::from_samples(&s[3]);
                Some(BucketSpeed {
                    bucket: b.to_string(),
                    images: *n,
                    pre_p50: Stats::from_samples(&s[0]).p50,
                    infer_p50: Stats::from_samples(&s[1]).p50,
                    post_p50: Stats::from_samples(&s[2]).p50,
                    total_p50: t.p50,
                    total_p95: t.p95,
                })
            })
            .collect()
    }
}

/// The drill-down record of one image from its last run (stored predictions, most confident
/// first, at most `max_preds`; p50 timings) and that run's evaluation predictions.
pub(in crate::benchmark) fn image_run(
    set: &ImageSet,
    img: &images::SetImage,
    last: &Sample,
    totals: &[f64],
    infers: &[f64],
    max_preds: usize,
) -> (ImageRun, Vec<PredBox>) {
    let mut preds: Vec<ImagePred> = last
        .predictions
        .iter()
        .map(|p| {
            let b = to_pred(p);
            ImagePred {
                label: b.label,
                confidence: b.confidence,
                bbox: b.bbox,
                tp: None,
            }
        })
        .collect();
    preds.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    preds.truncate(max_preds);
    let eval = last.eval.clone();
    let run = ImageRun {
        set: set.id.clone(),
        file: img.file.clone(),
        total_ms: Stats::from_samples(totals).p50,
        infer_ms: Stats::from_samples(infers).p50,
        preds,
        gt_matched: Vec::new(),
        counts: None,
        scene: Some(last.scene),
    };
    (run, eval)
}
