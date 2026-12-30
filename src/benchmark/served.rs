//! What the service returns for one frame after the family's post-processing, at one threshold
//! ([`returned_at`]) and at every threshold of a sweep at once ([`windows`]): the benchmark's
//! scoring of a run with serving rules (`--served`, `--variants filters` / `verify:`) without
//! re-implementing any rule.
//!
//! [`returned_at`] is the worker's order (`worker::run::finish`, then the verify lane): the
//! family's detections at or above the threshold, the filter rules
//! ([`crate::model::filters::apply`], evidence from those detections only), the conversion to
//! predictions with the object filter ([`crate::model::to_predictions`]), then the verifier
//! ([`crate::verify::plan`] on that answer, [`crate::verify::outcomes`],
//! [`crate::verify::apply`]). The evaluation copy is the same without the object filter: a box
//! of a label the object filter drops is never a verifier candidate (the service does not even
//! return it) and stays unverified there. Static-box memory is not applied: it is per-camera
//! history of a live stream, which a set of independent images is not.
//!
//! B2 (why a sweep cannot just filter one low-threshold pass): with overlap rules the evidence
//! is the detections at or above the threshold, so a 0.07 `potted plant` drops a 0.8 `person`
//! at threshold 0.05 but not at 0.5; and the verifier checks the `max_crops` most confident
//! candidates of what is returned. What is returned at `t` is therefore not "the 0.05 answer
//! with confidence >= t". It changes only where the family's input changes, at the distinct
//! detection scores: on `(s_next, s]` between two consecutive scores the family returns the same
//! detections, so everything after it does too. [`windows`] runs [`returned_at`] once at every
//! distinct score at or above the floor and records for each box the stretches of thresholds at
//! which it is returned ([`Window`]; a box returned on two separate stretches is stored once per
//! stretch). A box whose stretch is "every threshold up to its own score" keeps no window, so a
//! run whose rules change nothing stores exactly what a plain run stores. Exact at every
//! threshold at or above the floor, not only on the 0.01 grid; the sweep
//! ([`super::metrics::SweepImage::with_iou`]) matches each stretch's boxes on their own.
//!
//! On a frame whose threshold does not follow the swept one ([`Threshold::Fixed`]: a night /
//! IR frame with `night_threshold`, a frame the night model answers) the answer at that
//! threshold is returned at every threshold ([`Window::ALWAYS`]).
//!
//! The verifier's verdict on a candidate depends on its crop (box, `pad`, frame) or on the whole
//! frame, never on the threshold; so each crop is asked once ([`Answers`] implementations cache)
//! and the threshold only decides which candidates are checked (the `max_crops` most confident
//! of what is returned there). A crop the verifier cannot answer leaves the candidate unverified
//! (kept), as the service's fail-open does.

use super::metrics::{PredBox, Window};
use crate::api::Prediction;
use crate::image_stats::Scene;
use crate::model::filters::FilterRules;
use crate::model::{Detection, PreprocessCtx};
use crate::verify::{CropRect, Outcome, VerifyConfig, VerifyMode};

/// What runs after the family's post-processing, as the worker applies it.
#[derive(Debug, Clone, Copy)]
pub struct PostRules<'a> {
    /// The model's labels (class id -> label).
    pub classes: &'a [String],
    /// The filter rules (None or all off: none).
    pub filters: Option<&'a FilterRules>,
    /// Only report these labels (None or empty: all).
    pub object_filter: Option<&'a [String]>,
    /// The verifier settings (None: no verifier).
    pub verify: Option<&'a VerifyConfig>,
}

impl PostRules<'_> {
    /// Nothing changes what a plain run returns at any threshold (no filter rule, no verifier).
    pub fn is_plain(&self) -> bool {
        self.filters.is_none_or(FilterRules::is_noop) && self.verify.is_none()
    }
}

/// The verifier's answers on one frame: what it reports on a crop (mode `crop`) or on the whole
/// frame (mode `frame`); None when it could not check (unverified, kept).
pub trait Answers {
    fn crop(&mut self, r: CropRect) -> Option<Vec<Prediction>>;
    fn frame(&mut self) -> Option<Vec<Prediction>>;
}

/// No verifier: every candidate unverified.
#[derive(Debug)]
pub struct NoAnswers;

impl Answers for NoAnswers {
    fn crop(&mut self, _: CropRect) -> Option<Vec<Prediction>> {
        None
    }
    fn frame(&mut self) -> Option<Vec<Prediction>> {
        None
    }
}

/// What the service returns at one threshold.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Returned {
    /// The answer (object filter applied, the verifier's rejections removed).
    pub predictions: Vec<Prediction>,
    /// The same without the object filter, each with the index of its detection in the input.
    pub eval: Vec<(usize, Prediction)>,
}

/// What the service returns for `dets` (the family's detections of one frame of `scene` at a
/// threshold at or below `t`, in post-processing order) at threshold `t` (see the module docs).
pub fn returned_at(
    dets: &[Detection],
    ctx: &PreprocessCtx,
    scene: Scene,
    t: f32,
    rules: &PostRules,
    answers: &mut dyn Answers,
) -> Returned {
    // The family at `t`: the detections at or above it, in order (its prefix property).
    let family: Vec<usize> = (0..dets.len())
        .filter(|&i| dets.get(i).is_some_and(|d| d.score >= t))
        .collect();
    let input: Vec<Detection> = family
        .iter()
        .filter_map(|&i| dets.get(i).cloned())
        .collect();
    let kept: Vec<usize> = match rules.filters.filter(|r| !r.is_noop()) {
        Some(r) => {
            let (out, _) = crate::model::filters::apply(
                input.clone(),
                rules.classes,
                ctx.orig_w,
                ctx.orig_h,
                scene,
                r,
            );
            subsequence(&input, &out)
                .into_iter()
                .filter_map(|k| family.get(k).copied())
                .collect()
        }
        None => family,
    };
    let mut eval: Vec<(usize, Prediction)> = Vec::new();
    // Indices into `eval` of the answer's predictions, in order.
    let mut answer: Vec<usize> = Vec::new();
    for i in kept {
        let Some(d) = dets.get(i) else { continue };
        let one = std::slice::from_ref(d);
        let Some(p) = crate::model::to_predictions(one, ctx, rules.classes, None).pop() else {
            continue;
        };
        if !crate::model::to_predictions(one, ctx, rules.classes, rules.object_filter).is_empty() {
            answer.push(eval.len());
        }
        eval.push((i, p));
    }
    let predictions: Vec<Prediction> = answer
        .iter()
        .filter_map(|&k| eval.get(k).map(|(_, p)| p.clone()))
        .collect();
    let Some(cfg) = rules.verify else {
        return Returned { predictions, eval };
    };
    let plan = crate::verify::plan(&predictions, ctx.orig_w, ctx.orig_h, scene, cfg);
    if plan.is_empty() {
        return Returned { predictions, eval };
    }
    let found: Vec<Option<Vec<Prediction>>> = match cfg.mode {
        VerifyMode::Crop => plan
            .checks
            .iter()
            .map(|c| c.crop.and_then(|r| answers.crop(r)))
            .collect(),
        VerifyMode::Frame => {
            if plan.checks.is_empty() {
                Vec::new()
            } else {
                vec![answers.frame()]
            }
        }
    };
    let outcomes = crate::verify::outcomes(&plan, &found, cfg);
    let rejected: Vec<usize> = outcomes
        .iter()
        .filter(|(_, o)| *o == Outcome::Rejected)
        .filter_map(|(k, _)| answer.get(*k).copied())
        .collect();
    let (predictions, _) = crate::verify::apply(predictions, &outcomes);
    let eval = eval
        .into_iter()
        .enumerate()
        .filter(|(k, _)| !rejected.contains(k))
        .map(|(_, e)| e)
        .collect();
    Returned { predictions, eval }
}

/// The positions in `all` of `sub`, a subsequence of it (greedy, in order).
fn subsequence(all: &[Detection], sub: &[Detection]) -> Vec<usize> {
    let mut out = Vec::with_capacity(sub.len());
    let mut j = 0;
    for s in sub {
        while let Some(a) = all.get(j) {
            j += 1;
            if a == s {
                out.push(j - 1);
                break;
            }
        }
    }
    out
}

/// The threshold of one frame in a sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Threshold {
    /// The swept threshold (a day frame; a night / IR frame without `night_threshold`).
    Sweep,
    /// This threshold whatever the sweep's (`night_threshold` on a night / IR frame, the night
    /// model's own on a frame it answers).
    Fixed(f32),
}

/// Every box the service returns for `dets` (the family's detections at `floor`, the lowest
/// threshold the sweep scores) at some threshold at or above `floor`, with the stretches of
/// thresholds it is returned at ([`PredBox::window`]; see the module docs), in the order of the
/// answer at the lowest threshold. Labels are the model's (not yet mapped to scored classes).
pub fn windows(
    dets: &[Detection],
    ctx: &PreprocessCtx,
    scene: Scene,
    threshold: Threshold,
    floor: f32,
    rules: &PostRules,
    answers: &mut dyn Answers,
) -> Vec<PredBox> {
    let pred = |p: &Prediction, window: Option<Window>| PredBox {
        window,
        ..super::run::to_pred(p)
    };
    if let Threshold::Fixed(t) = threshold {
        return returned_at(dets, ctx, scene, t, rules, answers)
            .eval
            .iter()
            .map(|(_, p)| pred(p, Some(Window::ALWAYS)))
            .collect();
    }
    if rules.is_plain() {
        return returned_at(dets, ctx, scene, floor, rules, answers)
            .eval
            .iter()
            .map(|(_, p)| pred(p, None))
            .collect();
    }
    // Distinct scores at or above the floor, highest first: the answer is the same on
    // (next lower score, score].
    let mut keys: Vec<f32> = dets
        .iter()
        .map(|d| d.score)
        .filter(|s| *s >= floor && s.is_finite())
        .collect();
    keys.sort_by(|a, b| b.total_cmp(a));
    keys.dedup();
    let answers_at: Vec<Returned> = keys
        .iter()
        .map(|&t| returned_at(dets, ctx, scene, t, rules, answers))
        .collect();
    // Per detection: its prediction and the stretches it is returned on (built from the top).
    let mut boxes: Vec<(usize, Prediction, Vec<Window>)> = Vec::new();
    for (k, r) in answers_at.iter().enumerate() {
        let lower = keys.get(k + 1).copied().unwrap_or(f32::NEG_INFINITY);
        let upper = keys.get(k).copied().unwrap_or(f32::NEG_INFINITY);
        for (i, p) in &r.eval {
            let entry = match boxes.iter_mut().position(|b| b.0 == *i) {
                Some(e) => e,
                None => {
                    boxes.push((*i, p.clone(), Vec::new()));
                    boxes.len() - 1
                }
            };
            let Some((_, _, spans)) = boxes.get_mut(entry) else {
                continue;
            };
            match spans.last_mut() {
                // Returned on the stretch just above too: one stretch.
                Some(w) if w.after == upper => w.after = lower,
                _ => spans.push(Window {
                    after: lower,
                    until: upper,
                }),
            }
        }
    }
    // The order of the answer at the lowest threshold, then the boxes only higher ones return.
    let order: Vec<usize> = answers_at
        .last()
        .map(|r| r.eval.iter().map(|(i, _)| *i).collect())
        .unwrap_or_default();
    boxes.sort_by_key(|b| order.iter().position(|i| *i == b.0).unwrap_or(usize::MAX));
    let mut out = Vec::new();
    for (i, p, spans) in boxes {
        let score = dets.get(i).map_or(f32::NAN, |d| d.score);
        for w in spans {
            let plain = w.after == f32::NEG_INFINITY && w.until == score;
            out.push(pred(&p, (!plain).then_some(w)));
        }
    }
    out
}

#[cfg(test)]
mod tests;
