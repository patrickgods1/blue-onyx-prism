//! Accuracy scoring of a finished run: AP against real or pseudo ground truth (`score`), the
//! per-image TP/FP drill-down flags, frame-level ROC curves and the pseudo ground truth run
//! on a reference device. Pure over stored predictions apart from `pseudo_ground_truth`.

use super::*;

/// Score the run: overall accuracy (over the images with real ground truth, else those with
/// pseudo ground truth), per dataset and per tag; marks each stored prediction TP/FP and each
/// ground-truth object matched/missed in `per_image`. Each held-out tag (`heldout:*`, the only
/// ones a training run reads them from; other tags would only grow `benchmark.json`) also gets
/// its per-class recall ([`Breakdown::per_class`]) over every class of the model the sets score:
/// a custom model's raccoon or fox is no CCTV class, so it is in no AP here, but it has its
/// recall per tag. A model without any CCTV class gets no accuracy at all; [`tag_recall_only`]
/// gives its held-out tags' recall.
pub(super) fn score(
    job: &Job,
    all: &[(&ImageSet, &images::SetImage)],
    per_image: &mut [ImageRun],
    eval_preds: &[Vec<PredBox>],
    threshold: f32,
    objective: threshold::Objective,
) -> (Option<AccuracyReport>, Option<String>) {
    let map = ClassMap::for_model(&job.classes);
    if map.is_empty() {
        return (
            None,
            Some("the model has none of the scored CCTV classes".to_string()),
        );
    }
    if !all.iter().any(|(_, i)| i.gt.is_some()) {
        return (
            None,
            Some("no ground truth (and no pseudo ground truth) for these images".to_string()),
        );
    }
    // B10: the pseudo ground truth of these sets is this model's own detections.
    let own = reference_sets(&job.name, all);
    let labelled = |s: &ImageSet| !own.contains(&s.id);
    if !all.iter().any(|(s, i)| i.gt.is_some() && labelled(s)) {
        return (
            None,
            Some(format!(
                "the labels of these images are its own detections (it is the pseudo-ground-truth \
                 reference of {}): it is not scored against itself",
                own.join(", ")
            )),
        );
    }
    // Per image: the scene the service computed (the scene splits and `scene:*` tags).
    let scenes: Vec<Option<crate::image_stats::Scene>> = (0..all.len())
        .map(|k| per_image.get(k).and_then(|r| r.scene))
        .collect();
    // Per image: the eval input (None = no ground truth).
    let mut evals: Vec<Option<EvalImage>> = Vec::with_capacity(all.len());
    // Per image: the classes its dataset annotates (frame samples).
    let mut fclasses: Vec<Vec<String>> = Vec::with_capacity(all.len());
    for (k, (set, img)) in all.iter().enumerate() {
        // `per_image` and `eval_preds` are parallel to `all`; a missing entry scores as
        // "no ground truth" rather than panicking.
        let (Some(gt), Some(preds), Some(run), true) = (
            &img.gt,
            eval_preds.get(k),
            per_image.get_mut(k),
            labelled(set),
        ) else {
            evals.push(None);
            fclasses.push(Vec::new());
            continue;
        };
        let (eval, classes) = score_image(&map, set, gt, preds, run, threshold);
        fclasses.push(classes);
        evals.push(Some(eval));
    }
    let scored = Scored::new(all, evals, fclasses, scenes);
    let chosen = &scored.chosen;
    let relative = scored.relative;
    let overall = metrics::evaluate(&scored.subset(chosen), &map.classes, threshold);
    // Every class of the model the sets score (raccoon, fox, ... besides the CCTV classes):
    // the all-classes AP and each tag's per-class recall.
    let wide = ClassMap::all_classes(&job.classes);
    let wide = (wide.classes.len() > map.classes.len()).then(|| {
        let evals = wide_evals(&wide, all, eval_preds);
        (wide, evals)
    });
    let all_classes = wide
        .as_ref()
        .map(|(m, evals)| all_classes_ap(m, evals, chosen, threshold));
    // The per-class recall of the images `ks`: over every class when the model has more than
    // the CCTV ones (the AP of a tag stays on the CCTV classes, the headline's basis).
    let class_recall = |ks: &[usize]| match &wide {
        Some((m, evals)) => {
            let imgs: Vec<EvalImage> = ks
                .iter()
                .filter_map(|&k| evals.get(k).cloned().flatten())
                .collect();
            metrics::class_recall(&imgs, &m.classes, threshold)
        }
        None => metrics::class_recall(&scored.subset(ks), &map.classes, threshold),
    };
    let ground_truth = ground_truth_desc(all, relative);
    // Per dataset (each with its own kind of ground truth).
    let by_dataset = scored
        .dataset_groups()
        .into_iter()
        .map(|(s, ks)| {
            let sum = metrics::evaluate(&scored.subset(&ks), &map.classes, threshold);
            Breakdown::of(
                &s.id,
                &sum,
                !s.ground_truth.is_real(),
                scored.frame_roc(&ks, &map.classes, 0).auc,
            )
        })
        .collect();
    // Per tag, over the images of the overall score: the manifest's tags and the computed
    // scene's `scene:<day|night|ir>`.
    let mut tags: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for &k in chosen {
        let Some((_, img)) = all.get(k) else { continue };
        for t in &img.tags {
            tags.entry(t.clone()).or_default().push(k);
        }
        if let Some(sc) = scored.scenes.get(k).copied().flatten() {
            tags.entry(images::scene_tag(sc)).or_default().push(k);
        }
    }
    let by_tag = tags
        .iter()
        .map(|(t, ks)| (t.as_str(), ks.as_slice()))
        .map(|(t, ks)| {
            let sum = metrics::evaluate(&scored.subset(ks), &map.classes, threshold);
            Breakdown {
                per_class: if t.starts_with(HELDOUT_TAG) {
                    class_recall(ks)
                } else {
                    Vec::new()
                },
                ..Breakdown::of(t, &sum, relative, scored.frame_roc(ks, &map.classes, 0).auc)
            }
        })
        .collect();
    let sweep = scored.threshold_sweep(&map.classes, threshold, objective);
    (
        Some(AccuracyReport {
            ground_truth,
            relative,
            classes: map.classes.clone(),
            threshold,
            overall,
            by_dataset,
            by_tag,
            all_classes,
            sweep: Some(sweep),
            frame_roc: Some(scored.frame_roc(chosen, &map.classes, 0)),
        }),
        None,
    )
}

/// The sets of `all` whose pseudo ground truth is the detections of the model `name` (B10):
/// that model is never scored on them (it would score itself). Set ids, first-seen order.
pub(crate) fn reference_sets(name: &str, all: &[(&ImageSet, &images::SetImage)]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (s, _) in all {
        if let GroundTruth::Pseudo(r) = &s.ground_truth
            && is_reference(r, name)
            && !out.contains(&s.id)
        {
            out.push(s.id.clone());
        }
    }
    out
}

// The tag prefix whose breakdowns carry `Breakdown::per_class` (the held-out set's own tags).
use crate::training::dataset::HELDOUT_TAG;

/// Per image of `all`: its eval input in `map`'s label space (None = no ground truth).
fn wide_evals(
    map: &ClassMap,
    all: &[(&ImageSet, &images::SetImage)],
    eval_preds: &[Vec<PredBox>],
) -> Vec<Option<EvalImage>> {
    all.iter()
        .enumerate()
        .map(|(k, (set, img))| {
            let gt = img.gt.as_ref()?;
            let preds = eval_preds.get(k)?;
            Some(eval_input(map, set.scored_labels.as_deref(), gt, preds).1)
        })
        .collect()
}

/// The per-class recall of each held-out tag (`heldout:*`) of a run that [`score`] gave no
/// accuracy: a model without any CCTV class (a custom raccoon / opossum / fox model) still gets
/// what a training run reads, [`RunResult::tag_recall`]. Over the images with real ground truth
/// only, every class of the model the sets score; nothing else (no AP, no headline, no grade).
/// Empty without such images or classes.
pub(super) fn tag_recall_only(
    job: &Job,
    all: &[(&ImageSet, &images::SetImage)],
    eval_preds: &[Vec<PredBox>],
    threshold: f32,
) -> Vec<TagRecall> {
    let wide = ClassMap::all_classes(&job.classes);
    if wide.is_empty() {
        return Vec::new();
    }
    let evals = wide_evals(&wide, all, eval_preds);
    let mut tags: BTreeMap<&str, Vec<EvalImage>> = BTreeMap::new();
    for (k, (set, img)) in all.iter().enumerate() {
        let Some(Some(e)) = evals.get(k) else {
            continue;
        };
        if !set.ground_truth.is_real() {
            continue;
        }
        for t in img.tags.iter().filter(|t| t.starts_with(HELDOUT_TAG)) {
            tags.entry(t.as_str()).or_default().push(e.clone());
        }
    }
    tags.into_iter()
        .map(|(t, imgs)| TagRecall {
            key: t.to_string(),
            images: imgs.len(),
            per_class: metrics::class_recall(&imgs, &wide.classes, threshold),
        })
        .collect()
}

/// Score one image with ground truth `gt`: flags its stored (production) predictions TP/FP
/// and its ground-truth objects matched/missed (drill-down), sets its counts at `threshold`.
/// Returns the image's eval input and the classes its dataset annotates.
pub(super) fn score_image(
    map: &ClassMap,
    set: &ImageSet,
    gt: &[GtBox],
    eval_preds: &[PredBox],
    run: &mut ImageRun,
    threshold: f32,
) -> (EvalImage, Vec<String>) {
    let (mapped, eval, allowed) = eval_input(map, set.scored_labels.as_deref(), gt, eval_preds);
    let classes = frame_classes(map, allowed.as_deref());
    let gt_list = eval.gt.clone();
    // Drill-down flags on the stored (production) predictions.
    let scored: Vec<(usize, PredBox)> = run
        .preds
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            map.pred_class(&p.label)
                .filter(|c| allowed.as_ref().is_none_or(|a| a.iter().any(|x| x == c)))
                .map(|c| {
                    (
                        i,
                        PredBox {
                            label: c.to_string(),
                            confidence: p.confidence,
                            bbox: p.bbox,
                            window: None,
                        },
                    )
                })
        })
        .collect();
    let preds: Vec<PredBox> = scored.iter().map(|(_, p)| p.clone()).collect();
    let m = metrics::match_image(&preds, &gt_list, 0.5);
    for ((i, _), r) in scored.iter().zip(&m.pred) {
        if let Some(p) = run.preds.get_mut(*i) {
            p.tp = *r;
        }
    }
    let mut j = 0;
    run.gt_matched = mapped
        .iter()
        .map(|g| match g {
            Some(g) => {
                // One `gt_matched` entry per mapped ground-truth box, in order.
                let hit = m.gt_matched.get(j).copied().unwrap_or_default();
                j += 1;
                (!g.ignore).then_some(hit)
            }
            None => None,
        })
        .collect();
    run.counts = Some(metrics::image_counts(&eval, threshold).0);
    (eval, classes)
}

/// AP over every class of the model (`all_map`, wider than the scored CCTV classes) on the
/// images `chosen` of the overall score, averaged like the overall AP (the classes with
/// [`metrics::MIN_CLASS_GT`] objects or more, recorded in its `ap_basis`). `evals`: per image of
/// the run, its eval input in `all_map`'s label space (None = no ground truth).
pub(super) fn all_classes_ap(
    all_map: &ClassMap,
    evals: &[Option<EvalImage>],
    chosen: &[usize],
    threshold: f32,
) -> AllClasses {
    let imgs: Vec<EvalImage> = chosen
        .iter()
        .filter_map(|&k| evals.get(k).cloned().flatten())
        .collect();
    let s = metrics::evaluate(&imgs, &all_map.classes, threshold);
    AllClasses {
        classes: s.per_class.iter().filter(|c| c.gt > 0).count(),
        ap50: s.ap50,
        ap50_95: s.ap50_95,
        ap_basis: s.ap_basis,
    }
}

/// [`AccuracyReport::ground_truth`]: "ground truth", or the pseudo ground truth references.
pub(super) fn ground_truth_desc(all: &[(&ImageSet, &images::SetImage)], relative: bool) -> String {
    if relative {
        images::relative_desc(all.iter().filter_map(|(s, _)| match &s.ground_truth {
            GroundTruth::Pseudo(r) => Some(r.clone()),
            _ => None,
        }))
    } else {
        "ground truth".to_string()
    }
}

/// The scored images of a run: evaluation inputs and frame samples per image (None / empty =
/// image not scored) and the images of the overall score.
pub(super) struct Scored<'a> {
    all: &'a [(&'a ImageSet, &'a images::SetImage)],
    evals: Vec<Option<EvalImage>>,
    /// Per image: the classes its dataset annotates.
    frame_classes: Vec<Vec<String>>,
    frames: Vec<Vec<roc::FrameSample>>,
    /// Per image: the scene the service computed (None in old results' re-scores).
    scenes: Vec<Option<crate::image_stats::Scene>>,
    /// The images with real ground truth, else every scored image (pseudo ground truth).
    chosen: Vec<usize>,
    /// `chosen` is scored against pseudo ground truth.
    relative: bool,
}

impl<'a> Scored<'a> {
    fn new(
        all: &'a [(&'a ImageSet, &'a images::SetImage)],
        evals: Vec<Option<EvalImage>>,
        frame_classes: Vec<Vec<String>>,
        scenes: Vec<Option<crate::image_stats::Scene>>,
    ) -> Self {
        let real: Vec<usize> = all
            .iter()
            .zip(&evals)
            .enumerate()
            .filter(|(_, ((s, _), e))| e.is_some() && s.ground_truth.is_real())
            .map(|(k, _)| k)
            .collect();
        let (chosen, relative) = if real.is_empty() {
            (
                evals
                    .iter()
                    .take(all.len())
                    .enumerate()
                    .filter(|(_, e)| e.is_some())
                    .map(|(k, _)| k)
                    .collect::<Vec<_>>(),
                true,
            )
        } else {
            (real, false)
        };
        let frames: Vec<Vec<roc::FrameSample>> = evals
            .iter()
            .zip(&frame_classes)
            .map(|(e, c)| e.as_ref().map_or(Vec::new(), |e| roc::frame_samples(e, c)))
            .collect();
        Self {
            all,
            evals,
            frame_classes,
            frames,
            scenes,
            chosen,
            relative,
        }
    }

    /// The eval inputs of the images `ks` (scored ones only).
    fn subset(&self, ks: &[usize]) -> Vec<EvalImage> {
        ks.iter()
            .filter_map(|&k| self.evals.get(k).cloned().flatten())
            .collect()
    }

    /// Frame ROC over the frame samples of the images `ks`.
    fn frame_roc(&self, ks: &[usize], classes: &[String], curve: usize) -> roc::FrameRoc {
        roc::FrameRoc::of(
            ks.iter().filter_map(|&k| self.frames.get(k)).flatten(),
            classes,
            curve,
        )
    }

    /// The scored images of each dataset, in first-seen order (datasets without any omitted).
    fn dataset_groups(&self) -> Vec<(&'a ImageSet, Vec<usize>)> {
        let all = self.all;
        let mut out = Vec::new();
        let mut seen: Vec<&str> = Vec::new();
        for (s, _) in all {
            if seen.contains(&s.id.as_str()) {
                continue;
            }
            seen.push(&s.id);
            let ks: Vec<usize> = all
                .iter()
                .zip(&self.evals)
                .enumerate()
                .filter(|(_, ((t, _), e))| t.id == s.id && e.is_some())
                .map(|(k, _)| k)
                .collect();
            if !ks.is_empty() {
                out.push((*s, ks));
            }
        }
        out
    }

    /// Threshold curves of the run: overall (over `chosen`), per dataset, per tag of
    /// [`threshold::SWEEP_TAGS`], for small objects and per class.
    fn threshold_sweep(
        &self,
        classes: &[String],
        configured: f32,
        objective: threshold::Objective,
    ) -> threshold::ThresholdSweep {
        use metrics::{SweepImage, SweepScope};
        let (all, chosen, relative) = (self.all, &self.chosen[..], self.relative);
        let curves = CurveMaker {
            matched: self
                .evals
                .iter()
                .zip(&self.frame_classes)
                .map(|(e, c)| e.as_ref().map(|e| SweepImage::of(e).with_frames(e, c)))
                .collect(),
            objectives: threshold::objectives(objective),
            classes,
            configured,
        };
        let mut by_dataset: Vec<threshold::Curve> = self
            .dataset_groups()
            .into_iter()
            .map(|(s, ks)| curves.curve(&s.id, &ks, SweepScope::All, !s.ground_truth.is_real()))
            .collect();
        let mut by_tag = Vec::new();
        // Day / night / IR by the computed scene (the service's split), other tags as tagged.
        for tag in threshold::SWEEP_TAGS {
            let ks: Vec<usize> = chosen
                .iter()
                .copied()
                .filter(|&k| {
                    all.get(k).is_some_and(|(_, i)| {
                        images::in_split(&i.tags, self.scenes.get(k).copied().flatten(), tag)
                    })
                })
                .collect();
            if !ks.is_empty() {
                by_tag.push(curves.curve(tag, &ks, SweepScope::All, relative));
            }
        }
        let small = curves.curve(threshold::SMALL_KEY, chosen, SweepScope::Small, relative);
        if small.gt > 0 {
            by_tag.push(small);
        }
        let mut overall = curves.curve("overall", chosen, SweepScope::All, relative);
        let imgs = curves.images(chosen);
        overall.exact =
            metrics::Breakpoints::new(&imgs, SweepScope::All).decimated(threshold::EXACT_POINTS);
        let roc = curves.roc_of(&imgs, SweepScope::All, roc::ROC_POINTS);
        let mut per_class: Vec<threshold::Curve> = classes
            .iter()
            .map(|c| curves.curve(c, chosen, SweepScope::Class(c), relative))
            .filter(|c| c.gt > 0)
            .collect();
        // Group curves keep frame rates at the configured threshold and in their picks; their
        // 0.05 grids drop them (only the overall grid is charted and tabled with frame rates),
        // which keeps `benchmark.json` small.
        for c in by_dataset
            .iter_mut()
            .chain(by_tag.iter_mut())
            .chain(per_class.iter_mut())
        {
            for p in &mut c.points {
                *p = p.without_frames();
            }
        }
        threshold::ThresholdSweep {
            configured,
            overall,
            by_dataset,
            by_tag,
            per_class,
            roc: Some(roc),
        }
    }
}

/// Builds the threshold curves of [`Scored::threshold_sweep`].
pub(super) struct CurveMaker<'c> {
    /// Per image: the sweep input (None = image not scored).
    matched: Vec<Option<metrics::SweepImage>>,
    objectives: Vec<threshold::Objective>,
    classes: &'c [String],
    configured: f32,
}

impl CurveMaker<'_> {
    /// The sweep inputs of the scored images among `ks`.
    fn images(&self, ks: &[usize]) -> Vec<&metrics::SweepImage> {
        ks.iter()
            .filter_map(|&k| self.matched.get(k).and_then(Option::as_ref))
            .collect()
    }

    fn roc_of(
        &self,
        imgs: &[&metrics::SweepImage],
        scope: metrics::SweepScope,
        curve: usize,
    ) -> roc::FrameRoc {
        let cls: Vec<String> = match scope {
            metrics::SweepScope::Class(c) => vec![c.to_string()],
            _ => self.classes.to_vec(),
        };
        roc::FrameRoc::of(imgs.iter().flat_map(|i| i.frames.iter()), &cls, curve)
    }

    /// The curve `key` over the images `ks`.
    fn curve(
        &self,
        key: &str,
        ks: &[usize],
        scope: metrics::SweepScope,
        relative: bool,
    ) -> threshold::Curve {
        let imgs = self.images(ks);
        let bp = metrics::Breakpoints::new(&imgs, scope);
        threshold::Curve {
            key: key.to_string(),
            images: imgs.len(),
            gt: bp.npos,
            relative,
            points: metrics::SWEEP_THRESHOLDS
                .iter()
                .map(|&t| bp.point_at(t))
                .collect(),
            configured: bp.point_at(self.configured),
            picks: self
                .objectives
                .iter()
                .filter_map(|o| threshold::exact_pick(&bp, *o))
                .map(|p| threshold::Pick { relative, ..p })
                .collect(),
            exact: Vec::new(),
            roc_auc: match scope {
                metrics::SweepScope::Small => None,
                _ => self.roc_of(&imgs, scope, 0).auc,
            },
        }
    }
}

/// Fill the ground truth of every set without it with the detections of `reference` on
/// `device`: confidence >= [`PSEUDO_GT_CONFIDENCE`] are objects, down to
/// [`PSEUDO_IGNORE_CONFIDENCE`] ignore regions. Returns the reference description
/// ("rt-detrv2-x on openvino:cpu"), or None when every set already had ground truth.
pub(crate) fn pseudo_ground_truth(
    bench: &Bench,
    runtimes: &Mutex<Runtimes>,
    reference: &Job,
    device: Device,
    sets: &mut [ImageSet],
) -> Result<Option<String>> {
    let subset: Vec<ImageSet> = sets.iter().filter(|s| !s.annotated()).cloned().collect();
    if subset.is_empty() {
        return Ok(None);
    }
    let mut job = reference.clone();
    job.confidence_threshold = Some(PSEUDO_IGNORE_CONFIDENCE);
    job.object_filter = Some(Vec::new());
    let pb = Bench {
        sets: &subset,
        warmup: 0,
        repeat: 1,
        params: PostParams {
            confidence_threshold: PSEUDO_IGNORE_CONFIDENCE,
            nms_iou: bench.params.nms_iou,
        },
        object_filter: &[],
        cache_dir: bench.cache_dir,
        cancel: bench.cancel,
        progress: bench.progress,
        on_image: None,
        weights: bench.weights,
        threshold_objective: bench.threshold_objective,
        accuracy_metric: bench.accuracy_metric,
        // Every reference detection >= PSEUDO_IGNORE_CONFIDENCE becomes ground truth, not
        // only the 100 most confident (BM-10).
        max_stored_preds: usize::MAX,
        // The reference model of a regular benchmark: cached like the run itself.
        no_cache: false,
        priority: bench.priority,
        // Only its detections are kept, so the time per frame is all that counts.
        read_ahead: super::ReadAhead::Always,
        warmup_rule: super::WarmupRule::DEFAULT,
        // Labels, not a measurement: nothing else to record.
        live_requests: None,
        video_decode: false,
        // Labels: no burst test.
        burst: None,
        #[cfg(test)]
        slow_eval: None,
        #[cfg(test)]
        slow_read: None,
        reapers: bench.reapers,
    };
    let run = pb
        .run_exact(runtimes, &job, device)
        .with_context(|| format!("pseudo ground truth with {} on {device}", job.name))?;
    let desc = format!("{} on {device}", job.name);
    // `run.per_image` holds one entry per image of `subset`, in order.
    let mut runs = run.per_image.iter();
    for set in sets.iter_mut().filter(|s| !s.annotated()) {
        for img in &mut set.images {
            let r = runs
                .next()
                .context("pseudo ground truth run returned fewer images than requested")?;
            img.gt = Some(pseudo_gt_boxes(&r.preds));
        }
        set.ground_truth = GroundTruth::Pseudo(desc.clone());
    }
    Ok(Some(desc))
}

/// Pseudo ground truth from a reference run's predictions of one image: confidence >=
/// [`PSEUDO_GT_CONFIDENCE`] are objects, the rest ignore regions.
pub(super) fn pseudo_gt_boxes(preds: &[ImagePred]) -> Vec<GtBox> {
    preds
        .iter()
        .map(|p| GtBox {
            label: metrics::canonical_label(&p.label),
            bbox: p.bbox,
            ignore: p.confidence < PSEUDO_GT_CONFIDENCE,
            crowd: false,
        })
        .collect()
}

/// CPU devices whose detections serve as the agreement reference, in order of preference.
pub(crate) const REFERENCE_DEVICES: [Device; 2] = [
    Device::OPENVINO_CPU,
    Device {
        runtime: Runtime::Ort,
        target: Target::Cpu,
        index: None,
    },
];

/// The first runnable CPU device of `sel` (pseudo ground truth runs there unless
/// `benchmark.devices` limits it, see [`pseudo_gt_device`]).
pub(crate) fn reference_device(sel: &Selection) -> Option<Device> {
    REFERENCE_DEVICES
        .into_iter()
        .find(|d| sel.option(d).is_some_and(|o| o.runnable))
}

/// The device pseudo ground truth runs on. `allowed` (`benchmark.devices`; None or empty = no
/// limit) keeps it within the user's devices, so a GPU-only list never runs anything on a CPU:
/// a listed runnable [`REFERENCE_DEVICES`] entry, else the first listed runnable device in the
/// list's order. Without a limit, [`reference_device`]. None when nothing allowed can run.
pub(crate) fn pseudo_gt_device(sel: &Selection, allowed: Option<&[Device]>) -> Option<Device> {
    let allowed = match allowed {
        Some(a) if !a.is_empty() => a,
        _ => return reference_device(sel),
    };
    let runnable = |d: &Device| sel.option(d).is_some_and(|o| o.runnable);
    REFERENCE_DEVICES
        .into_iter()
        .find(|d| allowed.contains(d) && runnable(d))
        .or_else(|| allowed.iter().copied().find(|d| runnable(d)))
}

/// Why [`pseudo_gt_device`] found no device.
pub(crate) fn no_pseudo_gt_device(allowed: Option<&[Device]>) -> String {
    match allowed {
        Some(a) if !a.is_empty() => format!(
            "none of the benchmark devices ({}) can run the reference model for pseudo ground truth",
            a.iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => "no CPU device can run the reference model for pseudo ground truth".to_string(),
    }
}

#[cfg(test)]
mod tests;
