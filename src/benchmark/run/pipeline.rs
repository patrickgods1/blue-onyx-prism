//! One compiled model with the stages the service runs per request ([`Pipeline`]): how a run builds
//! it ([`Bench::base_pipeline`], [`Bench::night_pipeline`] for the night model of an As served
//! run), the timed stages ([`Pipeline::serve`]), the untimed evaluation after them
//! ([`Pipeline::evaluate`]) and the verifier ([`Verifier`]).

use super::frames::Decoded;
use super::load::NightLoaded;
use super::timings::Sample;
use super::{Bench, ms, to_pred};
use crate::api::Prediction;
use crate::backend::Backend;
use crate::benchmark::metrics::{ClassMap, PredBox};
use crate::benchmark::{EVAL_CONFIDENCE, Job, PipelineVariant};
use crate::image_stats::Scene;
use crate::model::PostParams;
use crate::model::preprocess::Preprocessor;
use anyhow::Result;
#[cfg(test)]
use std::time::Duration;
use std::time::Instant;

/// Verifier runs an image's evaluation may make beyond those of its timed request (the sweep
/// asks about the candidates of every threshold, [`super::super::served`]): crowded frames with many
/// verified candidates are bounded. Past it a candidate stays unverified (kept) at the
/// thresholds that would check it, as a crop the service cannot check does; the run counts
/// such images ([`super::super::ServedRun::verify_capped_images`]).
pub const SWEEP_VERIFY_CAP: usize = 32;

/// One compiled model with the production per-request stages (the code `worker.rs` runs).
pub(super) struct Pipeline<'j> {
    backend: Backend,
    pub(super) family: Box<dyn crate::model::Family>,
    pre: Preprocessor,
    /// The served threshold (a day frame's; the night model's own on the night pipeline).
    params: PostParams,
    eval_params: PostParams,
    classes: &'j [String],
    filter: Option<&'j [String]>,
    /// Enhancement, filter rules and verifier on top of the plain stages ([`super::super::variant`]).
    variant: Option<&'j PipelineVariant>,
    /// The verifier of the variant.
    verifier: Option<Verifier<'j>>,
    /// As served: the threshold of night / IR frames run here (`night_threshold`).
    pub(super) night_threshold: Option<f32>,
    /// As served: the night model's pipeline (night / IR frames go there).
    pub(super) night: Option<Box<Pipeline<'j>>>,
    /// The night model's pipeline: its threshold stays whatever threshold the sweep scores.
    fixed: bool,
    /// Images whose evaluation hit [`SWEEP_VERIFY_CAP`].
    pub(super) verify_capped: usize,
    /// Test only: a pause in [`Pipeline::evaluate`] (untimed work).
    #[cfg(test)]
    pub(super) slow_eval: Option<Duration>,
}

/// The confidence thresholds of a [`Pipeline`]: `served` the production threshold
/// (`Pipeline::params`), `eval` the lower one its detections are kept at for the sweep
/// (`Pipeline::eval_params`).
#[derive(Debug, Clone, Copy)]
pub(super) struct PipelineThresholds {
    pub(super) served: f32,
    pub(super) eval: f32,
}

/// The device spec a backend loaded on (`spec`), else its runtime device (`actual`): what the
/// service looks up device thresholds and read-ahead by.
pub(super) fn loaded_spec(dev: &crate::backend::device::DeviceInfo) -> &str {
    if dev.spec.is_empty() {
        &dev.actual
    } else {
        &dev.spec
    }
}

impl Bench<'_> {
    /// The night model's pipeline of an As served run: its own stages, threshold
    /// (`threshold_for_scene` on the device it loaded on: its `night_threshold`, else its served
    /// threshold there; every frame it gets is a night / IR one), filters, object filter and
    /// verifier; never routed again.
    pub(super) fn night_pipeline<'s>(&'s self, n: NightLoaded<'s>) -> Result<Pipeline<'s>> {
        let NightLoaded {
            job,
            variant,
            backend,
            verifier,
        } = n;
        let info = backend.info();
        let family = crate::model::make_family(
            &info.path,
            job.family,
            &info.inputs,
            &info.outputs,
            job.classes.len(),
        )?;
        let threshold = match variant.served.as_ref().and_then(|s| s.night_threshold) {
            Some(t) => t,
            None => self.served_threshold(job, loaded_spec(&info.device)).0,
        };
        let mut pipe = self.base_pipeline(
            job,
            backend,
            family,
            Some(variant),
            verifier,
            PipelineThresholds {
                served: threshold,
                eval: EVAL_CONFIDENCE.min(threshold),
            },
        )?;
        pipe.fixed = true;
        Ok(pipe)
    }

    /// The stages of `job` on `backend` (its `family` made from the backend's ports): the
    /// resize, `thresholds`, the job's object filter, `variant` and the verifier `verifier`
    /// runs for the variant's `verify`. No night routing, not fixed: [`Self::time`] adds the
    /// As served night pipeline, [`Self::night_pipeline`] fixes its threshold.
    pub(super) fn base_pipeline<'s>(
        &'s self,
        job: &'s Job,
        backend: Backend,
        family: Box<dyn crate::model::Family>,
        variant: Option<&'s PipelineVariant>,
        verifier: Option<Backend>,
        thresholds: PipelineThresholds,
    ) -> Result<Pipeline<'s>> {
        let (in_w, in_h) = backend.info().input_size;
        Ok(Pipeline {
            pre: Preprocessor::for_family(in_w, in_h, family.as_ref()),
            family,
            backend,
            params: PostParams {
                confidence_threshold: thresholds.served,
                nms_iou: self.params.nms_iou,
            },
            eval_params: PostParams {
                confidence_threshold: thresholds.eval,
                nms_iou: self.params.nms_iou,
            },
            classes: &job.classes,
            filter: self.object_filter_for(job),
            variant,
            verifier: match (verifier, variant.and_then(|v| v.verify.as_ref())) {
                (Some(b), Some(v)) => Some(Verifier::new(b, v, self.params)?),
                _ => None,
            },
            night_threshold: None,
            night: None,
            fixed: false,
            verify_capped: 0,
            #[cfg(test)]
            slow_eval: None,
        })
    }

    /// The object filter of `job`'s production predictions: its own (an empty list = none),
    /// else the global one (empty = none).
    fn object_filter_for<'s>(&'s self, job: &'s Job) -> Option<&'s [String]> {
        match &job.object_filter {
            Some(f) if !f.is_empty() => Some(f),
            Some(_) => None,
            None => (!self.object_filter.is_empty()).then_some(self.object_filter),
        }
    }
}

/// The second model of a `verify:<model>` variant (and of an As served model with `verify`):
/// the stages the verifier's worker runs on a verifier check (`worker::Purpose::Verify`): its
/// own enhancement for the frame's scene, the resize, inference, and its raw detections at
/// `min_confidence` (no night rules, no object filter).
struct Verifier<'j> {
    backend: Backend,
    family: Box<dyn crate::model::Family>,
    pre: Preprocessor,
    params: PostParams,
    classes: &'j [String],
    variant: &'j super::super::variant::VerifyVariant,
}

impl<'j> Verifier<'j> {
    fn new(
        backend: Backend,
        v: &'j super::super::variant::VerifyVariant,
        bench: PostParams,
    ) -> Result<Self> {
        let info = backend.info();
        let (in_w, in_h) = info.input_size;
        let family = crate::model::make_family(
            &info.path,
            v.job.family,
            &info.inputs,
            &info.outputs,
            v.job.classes.len(),
        )?;
        let configured = v
            .job
            .confidence_threshold
            .unwrap_or(bench.confidence_threshold);
        Ok(Self {
            pre: Preprocessor::for_family(in_w, in_h, family.as_ref()),
            family,
            backend,
            params: PostParams {
                confidence_threshold: crate::worker::effective_threshold(
                    v.config.min_confidence,
                    configured,
                ),
                nms_iou: bench.nms_iou,
            },
            classes: &v.job.classes,
            variant: v,
        })
    }

    /// The verifier's predictions on `img` (a crop or the frame) of a frame of `scene`.
    fn detect(&mut self, mut img: crate::image::RgbImage, scene: Scene) -> Result<Vec<Prediction>> {
        crate::model::enhance::apply(&mut img, self.variant.modes.for_scene(scene));
        let (chw, ctx) = self.pre.run(&img.rgb, img.width, img.height)?;
        let extra = self.family.extra_inputs(&ctx);
        let outputs = self.backend.infer(chw, &extra)?;
        let dets = self.family.postprocess(&outputs, &ctx, &self.params)?;
        Ok(crate::model::to_predictions(
            &dets,
            &ctx,
            self.classes,
            None,
        ))
    }
}

/// The verifier's answers on one frame so far (each crop asked once per image, the timed
/// request's answers reused by the evaluation).
#[derive(Debug, Default)]
struct AnswerCache {
    crops: Vec<(crate::verify::CropRect, Option<Vec<Prediction>>)>,
    frame: Option<Option<Vec<Prediction>>>,
}

/// [`super::super::served::Answers`] from the verifier model on the original frame (fail-open: no
/// verifier, no frame, an error or the evaluation's cap leaves a candidate unverified).
struct VerifierAnswers<'a, 'j> {
    verifier: Option<&'a mut Verifier<'j>>,
    frame: Option<&'a crate::image::RgbImage>,
    scene: Scene,
    cache: &'a mut AnswerCache,
    /// Verifier runs still allowed (None: no cap, the timed request).
    budget: Option<usize>,
    capped: bool,
}

impl VerifierAnswers<'_, '_> {
    /// One more verifier run allowed (the budget counted down).
    fn spend(&mut self) -> bool {
        match self.budget.as_mut() {
            Some(0) => {
                self.capped = true;
                false
            }
            Some(n) => {
                *n -= 1;
                true
            }
            None => true,
        }
    }
}

impl super::super::served::Answers for VerifierAnswers<'_, '_> {
    fn crop(&mut self, r: crate::verify::CropRect) -> Option<Vec<Prediction>> {
        if let Some((_, a)) = self.cache.crops.iter().find(|(c, _)| *c == r) {
            return a.clone();
        }
        if self.verifier.is_none() || self.frame.is_none() || !self.spend() {
            return None;
        }
        let (v, frame) = (self.verifier.as_deref_mut()?, self.frame?);
        let a = v.detect(crate::verify::crop(frame, r), self.scene).ok();
        self.cache.crops.push((r, a.clone()));
        a
    }

    fn frame(&mut self) -> Option<Vec<Prediction>> {
        if let Some(a) = &self.cache.frame {
            return a.clone();
        }
        if self.verifier.is_none() || self.frame.is_none() || !self.spend() {
            return None;
        }
        let (v, frame) = (self.verifier.as_deref_mut()?, self.frame?);
        let a = v.detect(frame.clone(), self.scene).ok();
        self.cache.frame = Some(a.clone());
        a
    }
}

/// One request after the served stages ([`Pipeline::serve`]): its stage times and production
/// predictions, and what the untimed evaluation ([`Pipeline::evaluate`]) post-processes again.
pub(super) struct Served {
    stages: [f64; 4],
    predictions: Vec<Prediction>,
    outputs: Vec<crate::model::NamedOutput>,
    ctx: crate::model::PreprocessCtx,
    scene: Scene,
    /// The night model answered it (As served).
    routed: bool,
    /// The frame before enhancement (for the evaluation's verifier checks).
    frame: Option<crate::image::RgbImage>,
    /// The verifier's answers of the timed request.
    answers: AnswerCache,
}

impl Pipeline<'_> {
    /// The frame before enhancement is needed (a verifier here, or on the night model a night /
    /// IR frame of `scene` goes to).
    pub(super) fn needs_original(&self, scene: Scene) -> bool {
        match &self.night {
            Some(n) if scene.is_night() => n.needs_original(scene),
            _ => self.verifier.is_some(),
        }
    }

    /// The threshold of a frame of `scene` ([`crate::worker::LiveSettings::threshold_for_scene`]):
    /// `night_threshold` on night / IR frames when set, else the served one.
    fn threshold_for(&self, scene: Scene) -> f32 {
        match self.night_threshold {
            Some(t) if scene.is_night() && !self.fixed => t,
            _ => self.params.confidence_threshold,
        }
    }

    /// One request from the decoded frame on through the worker's stages, serially, with
    /// per-stage timings; its decode time is `frame.decode_ms` (measured where it was decoded,
    /// possibly the read-ahead thread). The set's `transform` (an image-set property, not a
    /// production stage) was applied after decode and is not part of any stage time.
    /// `original` is the frame before enhancement, for the verifier (None without one).
    ///
    /// A variant adds what the service does with the same options: the enhancement for the
    /// frame's scene counts as preprocess time; the threshold of the frame's scene, the filter
    /// rules, the object filter and the verifier ([`super::super::served::returned_at`]) count as
    /// postprocess time (the service adds the verifier to processMs). As served, a night / IR
    /// frame of a model with a night model runs this model's enhancement and resize (the
    /// service's prep pool does before routing; preprocess time), then the night model's
    /// stages on the original frame.
    pub(super) fn serve(
        &mut self,
        frame: Decoded,
        original: Option<crate::image::RgbImage>,
    ) -> Result<Served> {
        let Decoded {
            mut img,
            decode_ms: decode,
            scene,
        } = frame;

        if scene.is_night()
            && let Some(night) = self.night.as_mut()
        {
            let t = Instant::now();
            let mut mine = img.clone();
            if let Some(v) = self.variant {
                crate::model::enhance::apply(&mut mine, v.modes().for_scene(scene));
            }
            let _ = self.pre.run(&mine.rgb, mine.width, mine.height)?;
            let before = ms(t.elapsed());
            let mut served = night.serve(
                Decoded {
                    img,
                    decode_ms: decode,
                    scene,
                },
                original,
            )?;
            served.stages[1] += before;
            served.routed = true;
            return Ok(served);
        }

        let t = Instant::now();
        if let Some(v) = self.variant {
            crate::model::enhance::apply(&mut img, v.modes().for_scene(scene));
        }
        let (chw, ctx) = self.pre.run(&img.rgb, img.width, img.height)?;
        let extra = self.family.extra_inputs(&ctx);
        let preprocess = ms(t.elapsed());

        let t = Instant::now();
        let outputs = self.backend.infer(chw, &extra)?;
        let infer = ms(t.elapsed());

        let t = Instant::now();
        let threshold = self.threshold_for(scene);
        let params = PostParams {
            confidence_threshold: threshold,
            nms_iou: self.params.nms_iou,
        };
        let dets = self.family.postprocess(&outputs, &ctx, &params)?;
        let mut answers = AnswerCache::default();
        let preds = match self.variant {
            None => crate::model::to_predictions(&dets, &ctx, self.classes, self.filter),
            Some(v) => {
                let (filters, verify) = variant_rules(v);
                let rules = super::super::served::PostRules {
                    classes: self.classes,
                    filters,
                    object_filter: self.filter,
                    verify,
                };
                let mut ask = VerifierAnswers {
                    verifier: self.verifier.as_mut(),
                    frame: original.as_ref(),
                    scene,
                    cache: &mut answers,
                    budget: None,
                    capped: false,
                };
                super::super::served::returned_at(&dets, &ctx, scene, threshold, &rules, &mut ask)
                    .predictions
            }
        };
        let postprocess = ms(t.elapsed());
        Ok(Served {
            stages: [decode, preprocess, infer, postprocess],
            predictions: preds,
            outputs,
            ctx,
            scene,
            routed: false,
            frame: original,
            answers,
        })
    }

    /// The benchmark's own work after a served request (untimed): with `eval`, the same outputs
    /// post-processed again at the evaluation threshold without the object filter; with a
    /// variant, every box the pipeline returns at some threshold of the sweep, with where
    /// ([`super::super::served::windows`], B2). A frame the night model answered is evaluated by it,
    /// its labels scored as this model's classes ([`night_labels`]).
    pub(super) fn evaluate(&mut self, served: Served, eval: bool) -> Result<Sample> {
        #[cfg(test)]
        if let Some(d) = self.slow_eval.filter(|_| eval) {
            std::thread::sleep(d);
        }
        if served.routed
            && let Some(night) = self.night.as_mut()
        {
            let mut sample = night.evaluate(served, eval)?;
            night_labels(&ClassMap::for_model(self.classes), &mut sample.eval);
            sample.routed = true;
            return Ok(sample);
        }
        let Served {
            stages,
            predictions,
            outputs,
            ctx,
            scene,
            routed,
            frame,
            mut answers,
        } = served;
        let eval = if eval {
            let dets = self.family.postprocess(&outputs, &ctx, &self.eval_params)?;
            match self.variant {
                None => crate::model::to_predictions(&dets, &ctx, self.classes, None)
                    .iter()
                    .map(to_pred)
                    .collect(),
                Some(v) => {
                    let threshold = match (self.fixed, self.night_threshold) {
                        (true, _) => {
                            super::super::served::Threshold::Fixed(self.params.confidence_threshold)
                        }
                        (false, Some(t)) if scene.is_night() => {
                            super::super::served::Threshold::Fixed(t)
                        }
                        _ => super::super::served::Threshold::Sweep,
                    };
                    let (filters, verify) = variant_rules(v);
                    let rules = super::super::served::PostRules {
                        classes: self.classes,
                        filters,
                        object_filter: self.filter,
                        verify,
                    };
                    let mut ask = VerifierAnswers {
                        verifier: self.verifier.as_mut(),
                        frame: frame.as_ref(),
                        scene,
                        cache: &mut answers,
                        budget: Some(SWEEP_VERIFY_CAP),
                        capped: false,
                    };
                    let w = super::super::served::windows(
                        &dets,
                        &ctx,
                        scene,
                        threshold,
                        self.eval_params.confidence_threshold,
                        &rules,
                        &mut ask,
                    );
                    if ask.capped {
                        self.verify_capped += 1;
                    }
                    w
                }
            }
        } else {
            Vec::new()
        };
        Ok(Sample {
            stages,
            predictions,
            eval,
            scene,
            routed,
        })
    }
}

/// The filter rules and verifier settings of `v` ([`super::super::served::PostRules`]).
fn variant_rules(
    v: &PipelineVariant,
) -> (
    Option<&crate::model::filters::FilterRules>,
    Option<&crate::verify::VerifyConfig>,
) {
    (v.filters.as_ref(), v.verify.as_ref().map(|vv| &vv.config))
}

/// Labels of the night model's evaluation boxes the model's class map does not score, scored as
/// the class its ground truth maps them to (a night model's `car` is a `vehicle` of a model with
/// a `vehicle` class, as a `car` label is for its ground truth).
fn night_labels(map: &ClassMap, preds: &mut [PredBox]) {
    for p in preds {
        if map.pred_class(&p.label).is_none()
            && let Some(c) = map.gt_class(&p.label)
        {
            p.label = c.to_string();
        }
    }
}
