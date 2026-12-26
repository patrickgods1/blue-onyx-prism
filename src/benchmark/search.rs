//! Confidence-threshold search over stored predictions: no inference.
//!
//! Every benchmark run keeps, per model and device, the predictions it made at the evaluation
//! threshold ([`super::EVAL_CONFIDENCE`]) in a scored class, per image, in post-processing
//! order. They are persisted in `PREDS_FILE` beside `benchmark.json` (kept out of the main
//! file so polling stays light) as `[class index, confidence, x_min, y_min, x_max, y_max]`
//! (integer pixel boxes, exactly what was scored). The ground truth (or pseudo ground truth) is
//! the one recorded in `benchmark.json`'s `image_sets`.
//!
//! [`search`] re-runs the exact sorted sweep ([`super::metrics::Breakpoints`],
//! [`super::threshold::exact_pick`]) over any subset: datasets, images carrying given tags
//! (e.g. `night`), scored classes, IoU and objective. Filtering the stored predictions at a
//! higher threshold is exact for every family (see [`super::metrics`]), so the search equals a
//! benchmark run at that threshold, without running one.
//!
//! The same stored predictions give the frame-level ROC ([`super::roc`]): a frame's score for a
//! class is its most confident stored prediction of that class, so the search reports frame ROC
//! AUC (overall, per dataset, per class) and can optimize the frame objectives (`youden`,
//! `fpr:<x>`) without inference.
//!
//! The file of stored predictions ([`StoredPreds`]: its format, load, merge, save and which run of
//! a model is opened) is in `stored`. This file has the search and its CSV ([`to_csv`]).

use super::images::GroundTruth;
use super::metrics::{
    Breakpoints, ClassMap, EvalImage, SWEEP_THRESHOLDS, SweepImage, SweepScope, ThresholdPoint,
};
use super::report::{BenchmarkResults, ImageInfo, ImageSetInfo};
use super::roc::{FrameRoc, ROC_POINTS};
use super::threshold::{GroupPick, Objective, Pick, exact_pick};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;

mod stored;

pub(crate) use stored::{
    MAX_STORED_PREDS_PER_IMAGE, NoRun, PREDS_FILE, capped_images, save_beside,
};
pub use stored::{StoredImage, StoredPred, StoredPreds, StoredRun, preds_path};

// The benchmark, its routes and the Train area name them by this path.
pub(crate) use crate::idle_cache::{CACHE_IDLE, FileStamp, IdleCache, file_stamp};

/// Points of the exact curve a search returns.
pub(crate) const SEARCH_EXACT_POINTS: usize = 200;

/// What to search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchRequest {
    /// Model names; empty = every model with stored predictions.
    pub models: Vec<String>,
    /// Device spec; None = each model's recommended device.
    pub device: Option<String>,
    /// Dataset ids; empty = all.
    pub datasets: Vec<String>,
    /// Only images carrying every one of these tags; `day`, `night` and `ir` go by the computed
    /// scene where there is one ([`super::images::in_split`]).
    pub tags: Vec<String>,
    /// Scored classes to count (model label space, e.g. `person`); empty = all.
    pub classes: Vec<String>,
    pub objective: Objective,
    /// Matching IoU.
    pub iou: f32,
}

impl Default for SearchRequest {
    fn default() -> Self {
        Self {
            models: Vec::new(),
            device: None,
            datasets: Vec::new(),
            tags: Vec::new(),
            classes: Vec::new(),
            objective: Objective::F1,
            iou: 0.5,
        }
    }
}

impl SearchRequest {
    /// Form fields: `model` (repeated, or `all`), `device` ("" = recommended), `dataset`, `tag`,
    /// `class` (repeated), `objective` (`f1`, `f2`, `precision:<p>`, `recall:<r>`), `iou`.
    pub fn from_form(form: &[(String, String)], default_objective: Objective) -> Result<Self> {
        let all = |k: &str| -> Vec<String> {
            form.iter()
                .filter(|(key, _)| key == k)
                .flat_map(|(_, v)| v.split(','))
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .collect()
        };
        let one = |k: &str| {
            form.iter()
                .find(|(key, _)| key == k)
                .map(|(_, v)| v.trim())
                .filter(|v| !v.is_empty())
        };
        let mut models = all("model");
        if models.iter().any(|m| m.eq_ignore_ascii_case("all")) {
            models.clear();
        }
        let req = Self {
            models,
            device: one("device")
                .filter(|d| !d.eq_ignore_ascii_case("recommended"))
                .map(str::to_string),
            datasets: all("dataset"),
            tags: all("tag"),
            classes: all("class"),
            objective: match one("objective") {
                Some(o) => Objective::parse_target(o).map_err(|e: String| anyhow::anyhow!(e))?,
                None => default_objective,
            },
            iou: match one("iou") {
                Some(v) => v
                    .parse()
                    .map_err(|_| anyhow::anyhow!("iou: '{v}' is not a number"))?,
                None => 0.5,
            },
        };
        req.validate()?;
        Ok(req)
    }

    pub fn validate(&self) -> Result<()> {
        if !(self.iou.is_finite() && self.iou > 0.0 && self.iou < 1.0) {
            bail!("iou: must be between 0 and 1 (e.g. 0.5)");
        }
        if let Some(d) = &self.device {
            crate::backend::spec::parse(d).map_err(|e| anyhow::anyhow!("device: {e}"))?;
        }
        Ok(())
    }
}

/// The search result of one model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResult {
    pub model: String,
    pub device: String,
    pub objective: String,
    pub iou: f32,
    /// "ground truth" or "relative to `<reference>`, not ground truth".
    pub ground_truth: String,
    pub relative: bool,
    pub images: usize,
    /// Scored ground-truth objects.
    pub gt: usize,
    /// Classes counted.
    pub classes: Vec<String>,
    /// At the threshold the run was configured with.
    pub configured: ThresholdPoint,
    /// At the threshold configured now on the run's device (the model's confidence profile for
    /// that device, else its threshold in the config, else the run's): what the summary's
    /// "configured" columns and the gain compare against.
    pub now: ThresholdPoint,
    /// At the model's threshold in the config now on the run's device (when it differs from the
    /// run's).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current: Option<ThresholdPoint>,
    pub best: Option<Pick>,
    /// The best for each standard objective (comparison).
    pub alternatives: Vec<Pick>,
    /// At [`SWEEP_THRESHOLDS`].
    pub grid: Vec<ThresholdPoint>,
    /// The exact curve, thinned to `SEARCH_EXACT_POINTS`.
    pub exact: Vec<ThresholdPoint>,
    pub by_dataset: Vec<GroupPick>,
    pub per_class: Vec<GroupPick>,
    /// Frame-level ROC of the searched images (macro / micro / per class AUC and the curve).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roc: Option<FrameRoc>,
    /// Images of the searched device run with more scored predictions than were stored
    /// ([`MAX_STORED_PREDS_PER_IMAGE`], [`super::RunResult::preds_capped_images`]): below their
    /// least confident stored prediction this search can differ from the run (B12).
    #[serde(default)]
    pub preds_capped_images: usize,
}

/// A search over several models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchOutput {
    pub results: Vec<SearchResult>,
    /// Models that could not be searched, and why.
    pub errors: Vec<String>,
    pub elapsed_ms: f64,
}

/// What can be searched (the page's controls).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchOptions {
    /// (model, devices with stored predictions, recommended device).
    pub models: Vec<SearchModel>,
    pub datasets: Vec<String>,
    pub tags: Vec<String>,
    pub classes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchModel {
    pub model: String,
    pub devices: Vec<String>,
    pub recommended: Option<String>,
}

/// The controls of the search page from the stored predictions and results.
pub fn options(results: &BenchmarkResults, preds: &StoredPreds) -> SearchOptions {
    let mut models: Vec<SearchModel> = Vec::new();
    let mut datasets: Vec<String> = Vec::new();
    let mut classes: Vec<String> = Vec::new();
    for r in &preds.runs {
        match models.iter_mut().find(|m| m.model == r.model) {
            Some(m) => m.devices.push(r.device.clone()),
            None => models.push(SearchModel {
                model: r.model.clone(),
                devices: vec![r.device.clone()],
                recommended: results.find(&r.model).and_then(|m| m.recommended.clone()),
            }),
        }
        for i in &r.images {
            if !datasets.contains(&i.set) {
                datasets.push(i.set.clone());
            }
        }
        for c in &r.classes {
            if !classes.contains(c) {
                classes.push(c.clone());
            }
        }
    }
    let mut tags: Vec<String> = results
        .image_sets
        .iter()
        .filter(|s| datasets.contains(&s.id))
        .flat_map(|s| s.images.iter())
        // The tags the image is found by in a search ([`super::images::in_split`]).
        .flat_map(|i| {
            let by_scene = |t: &&String| super::images::SCENE_KEYS.contains(&t.as_str());
            let tags = i
                .tags
                .iter()
                .filter(move |t| i.scene.is_none() || !by_scene(t));
            tags.cloned().chain(i.scene.map(|s| s.as_str().to_string()))
        })
        // The held-out set's per-camera tags only feed a training run's recall cells; the
        // `camera:` tags offer each camera already.
        .filter(|t| !crate::training::dataset::is_cell_tag(t))
        .collect();
    tags.sort();
    tags.dedup();
    SearchOptions {
        models,
        datasets,
        tags,
        classes,
    }
}

/// [`super::RunResult::preds_capped_images`] of the device run `run` was stored from (0 when the
/// results no longer have it).
fn capped_of(results: &BenchmarkResults, run: &StoredRun) -> usize {
    results
        .find(&run.model)
        .and_then(|m| m.devices.iter().find(|d| d.device == run.device))
        .and_then(|d| d.run.as_ref())
        .map_or(0, |r| r.preds_capped_images)
}

/// The threshold the config gives the result `model` on `device` now (QA-029): the owning
/// model's ([`super::variant::owner`]) confidence profile for that device, else its own
/// threshold, else the global one ([`crate::config::ModelConfig::threshold_on`], the rule the
/// workers serve with). None: no configured model owns the result.
pub fn configured_threshold(
    config: &crate::config::Config,
    model: &str,
    device: &str,
) -> Option<f32> {
    super::variant::owner(config, model)
        .map(|m| m.threshold_on(Some(device), config.confidence_threshold).0)
}

/// Search the stored predictions (see the module docs). `current` gives a model's threshold in
/// the config now on a device (model, device spec; usually [`configured_threshold`]). Errors
/// when there are no stored predictions at all.
pub fn search(
    results: &BenchmarkResults,
    preds: &StoredPreds,
    req: &SearchRequest,
    current: &dyn Fn(&str, &str) -> Option<f32>,
) -> Result<SearchOutput> {
    let started = Instant::now();
    if preds.runs.is_empty() {
        bail!("no stored predictions; run a benchmark first");
    }
    req.validate()?;
    let mut names: Vec<String> = if req.models.is_empty() {
        let mut v: Vec<String> = Vec::new();
        for r in &preds.runs {
            if !v.contains(&r.model) {
                v.push(r.model.clone());
            }
        }
        v
    } else {
        req.models.clone()
    };
    // One search per model: `a,b,a` and `YOLO` + `yolo` are the same model (first spelling wins).
    let mut seen = std::collections::HashSet::new();
    names.retain(|n| seen.insert(crate::registry::normalize_name(n)));
    let sets: HashMap<&str, &ImageSetInfo> = results
        .image_sets
        .iter()
        .map(|s| (s.id.as_str(), s))
        .collect();
    let mut out = SearchOutput {
        results: Vec::new(),
        errors: Vec::new(),
        elapsed_ms: 0.0,
    };
    for name in &names {
        if preds.runs_of(name).is_empty() {
            out.errors.push(format!(
                "{name}: no stored predictions; run a benchmark of this model first"
            ));
            continue;
        }
        let recommended = results.find(name).and_then(|m| m.recommended.as_deref());
        let run = match preds.run_for(name, req.device.as_deref(), recommended) {
            Ok(r) => r,
            Err(e) => {
                out.errors.push(format!("{name}: {e}"));
                continue;
            }
        };
        match search_run(run, &sets, req, current(&run.model, &run.device)) {
            Ok(mut r) => {
                r.preds_capped_images = capped_of(results, run);
                out.results.push(r);
            }
            Err(e) => out.errors.push(format!("{name}: {e:#}")),
        }
    }
    out.elapsed_ms = started.elapsed().as_secs_f64() * 1e3;
    Ok(out)
}

/// The pseudo ground truth of `set` is the detections of `model` (B10): never scored on it.
fn own_labels(set: &ImageSetInfo, model: &str) -> bool {
    matches!(&set.ground_truth, GroundTruth::Pseudo(r) if super::is_reference(r, model))
}

/// (set, image info, eval input, scored classes the set annotates) of one stored image.
type Input<'a> = (&'a ImageSetInfo, &'a ImageInfo, EvalImage, Vec<String>);

/// The scored images of a stored run matching the request's datasets and tags, restricted to
/// the `wanted` classes.
fn scored_inputs<'a>(
    run: &StoredRun,
    sets: &HashMap<&str, &'a ImageSetInfo>,
    map: &ClassMap,
    req: &SearchRequest,
    wanted: &[String],
) -> Vec<Input<'a>> {
    let mut inputs: Vec<Input<'a>> = Vec::new();
    for (k, img) in run.images.iter().enumerate() {
        if !req.datasets.is_empty() && !req.datasets.contains(&img.set) {
            continue;
        }
        let Some(set) = sets.get(img.set.as_str()).copied() else {
            continue;
        };
        if own_labels(set, &run.model) {
            continue;
        }
        let Some(info) = set.images.iter().find(|i| i.file == img.file) else {
            continue;
        };
        // As the run's own columns split: `night` is what the service would call the frame.
        let has = |t: &String| super::images::in_split(&info.tags, info.scene, t);
        if !req.tags.iter().all(has) {
            continue;
        }
        let Some(gt) = &info.objects else { continue };
        let (_, mut eval, allowed) =
            super::eval_input(map, set.scored_labels.as_deref(), gt, &run.preds(k));
        eval.gt.retain(|g| wanted.contains(&g.label));
        eval.preds.retain(|p| wanted.contains(&p.label));
        if let Some(a) = &mut eval.annotated {
            a.retain(|c| wanted.contains(c));
        }
        let mut fc = super::frame_classes(map, allowed.as_deref());
        fc.retain(|c| wanted.contains(c));
        inputs.push((set, info, eval, fc));
    }
    inputs
}

/// The inputs of the overall score: those with real ground truth, else every input; `true`
/// when that is pseudo ground truth (relative). The run's own advice chooses its images the
/// same way, which `points_at`'s `at_run` relies on.
fn chosen_inputs(inputs: &[Input<'_>]) -> (Vec<usize>, bool) {
    let real: Vec<usize> = inputs
        .iter()
        .enumerate()
        .filter(|(_, i)| i.0.ground_truth.is_real())
        .map(|(k, _)| k)
        .collect();
    if real.is_empty() {
        ((0..inputs.len()).collect(), true)
    } else {
        (real, false)
    }
}

/// The indexes of `inputs` per dataset, the datasets in the order they first appear.
fn by_set<'a>(inputs: &[Input<'a>]) -> Vec<(&'a ImageSetInfo, Vec<usize>)> {
    let mut out: Vec<(&'a ImageSetInfo, Vec<usize>)> = Vec::new();
    for (k, (set, _, _, _)) in inputs.iter().enumerate() {
        match out.iter_mut().find(|(s, _)| s.id == set.id) {
            Some((_, ks)) => ks.push(k),
            None => out.push((set, vec![k])),
        }
    }
    out
}

/// A stored run evaluated at one threshold, grouped like the run's own threshold sweep (see
/// [`super::threshold::ThresholdAdvice`]).
#[derive(Debug, Clone, PartialEq)]
pub struct PointsAt {
    /// Over the images of the overall score (real ground truth, else all).
    pub overall: ThresholdPoint,
    /// Overall at the run's configured threshold: equal to the advice's `configured` when the
    /// stored predictions and ground truth are the ones the run scored.
    pub at_run: ThresholdPoint,
    /// Per dataset id, per tag ([`super::threshold::SWEEP_TAGS`] and
    /// [`super::threshold::SMALL_KEY`]) and per class.
    pub by_dataset: HashMap<String, ThresholdPoint>,
    pub by_tag: HashMap<String, ThresholdPoint>,
    pub per_class: HashMap<String, ThresholdPoint>,
}

/// The exact counts of a stored run at `t` (every class, every dataset, IoU 0.5; ground truth
/// from `image_sets` of the results), overall and per group. None when nothing of the run is
/// scored.
pub fn points_at(image_sets: &[ImageSetInfo], run: &StoredRun, t: f32) -> Option<PointsAt> {
    use super::threshold::{SMALL_KEY, SWEEP_TAGS};
    let sets: HashMap<&str, &ImageSetInfo> =
        image_sets.iter().map(|s| (s.id.as_str(), s)).collect();
    let map = ClassMap::for_model(&run.classes);
    let wanted = map.classes.clone();
    let inputs = scored_inputs(run, &sets, &map, &SearchRequest::default(), &wanted);
    if inputs.is_empty() {
        return None;
    }
    let matched: Vec<SweepImage> = inputs
        .iter()
        .map(|(_, _, e, fc)| SweepImage::of(e).with_frames(e, fc))
        .collect();
    let (chosen, _) = chosen_inputs(&inputs);
    let refs =
        |ks: &[usize]| -> Vec<&SweepImage> { ks.iter().filter_map(|&k| matched.get(k)).collect() };
    let overall = Breakpoints::new(&refs(&chosen), SweepScope::All);
    let mut by_dataset = HashMap::new();
    for (s, ks) in by_set(&inputs) {
        let bp = Breakpoints::new(&refs(&ks), SweepScope::All);
        by_dataset.insert(s.id.clone(), bp.point_at(t));
    }
    let mut by_tag = HashMap::new();
    for tag in SWEEP_TAGS {
        let ks: Vec<usize> = chosen
            .iter()
            .copied()
            .filter(|&k| {
                inputs
                    .get(k)
                    .is_some_and(|i| super::images::in_split(&i.1.tags, i.1.scene, tag))
            })
            .collect();
        if !ks.is_empty() {
            let bp = Breakpoints::new(&refs(&ks), SweepScope::All);
            by_tag.insert(tag.to_string(), bp.point_at(t));
        }
    }
    let small = Breakpoints::new(&refs(&chosen), SweepScope::Small);
    if small.npos > 0 {
        by_tag.insert(SMALL_KEY.to_string(), small.point_at(t));
    }
    let per_class = wanted
        .iter()
        .map(|c| (c, Breakpoints::new(&refs(&chosen), SweepScope::Class(c))))
        .filter(|(_, bp)| bp.npos > 0)
        .map(|(c, bp)| (c.clone(), bp.point_at(t)))
        .collect();
    Some(PointsAt {
        overall: overall.point_at(t),
        at_run: overall.point_at(run.configured),
        by_dataset,
        by_tag,
        per_class,
    })
}

/// The exact best threshold for `objective` over every scored image of a stored run (the
/// run's own overall curve, IoU 0.5): what a run with that objective would have picked. None
/// when nothing of the run is scored or the objective has no pick.
pub(crate) fn exact_overall_pick(
    image_sets: &[ImageSetInfo],
    run: &StoredRun,
    objective: Objective,
) -> Option<Pick> {
    let sets: HashMap<&str, &ImageSetInfo> =
        image_sets.iter().map(|s| (s.id.as_str(), s)).collect();
    let req = SearchRequest {
        objective,
        ..SearchRequest::default()
    };
    search_run(run, &sets, &req, None).ok()?.best
}

/// Search one stored run.
fn search_run(
    run: &StoredRun,
    sets: &HashMap<&str, &ImageSetInfo>,
    req: &SearchRequest,
    current: Option<f32>,
) -> Result<SearchResult> {
    let map = ClassMap::for_model(&run.classes);
    let wanted = wanted_classes(&map, &req.classes)?;
    let inputs = scored_inputs(run, sets, &map, req, &wanted);
    if inputs.is_empty() {
        let own = run.images.iter().any(|i| {
            (req.datasets.is_empty() || req.datasets.contains(&i.set))
                && sets
                    .get(i.set.as_str())
                    .is_some_and(|s| own_labels(s, &run.model))
        });
        if own {
            bail!(
                "the labels of these images are its own detections (the pseudo-ground-truth \
                 reference): it is not scored against itself"
            );
        }
        bail!("no scored images match these filters");
    }
    let (chosen, relative) = chosen_inputs(&inputs);
    let matched: Vec<SweepImage> = inputs
        .iter()
        .map(|(_, _, e, fc)| SweepImage::with_iou(e, req.iou).with_frames(e, fc))
        .collect();
    let roc_of = |ks: &[usize], classes: &[String], points: usize| {
        FrameRoc::of(
            ks.iter()
                .filter_map(|&k| matched.get(k))
                .flat_map(|m| m.frames.iter()),
            classes,
            points,
        )
    };
    let refs =
        |ks: &[usize]| -> Vec<&SweepImage> { ks.iter().filter_map(|&k| matched.get(k)).collect() };
    let overall = Breakpoints::new(&refs(&chosen), SweepScope::All);
    if overall.npos == 0 {
        bail!("no ground-truth objects of these classes in the matching images");
    }
    // The threshold configured now (the run's when the config has none for the model).
    let now = current.unwrap_or(run.configured);
    // A pick on pseudo ground truth is marked so it is never applied (B10).
    let fit = |bp: &Breakpoints, o: Objective, relative: bool| {
        exact_pick(bp, o).map(|p| Pick { relative, ..p })
    };
    let group = |key: &str, bp: &Breakpoints, relative: bool, roc_auc: Option<f64>| GroupPick {
        key: key.to_string(),
        images: bp.images,
        gt: bp.npos,
        relative,
        configured: bp.point_at(run.configured),
        best: fit(bp, req.objective, relative),
        roc_auc,
        now: Some(bp.point_at(now)),
    };
    let mut by_dataset = Vec::new();
    for (s, ks) in by_set(&inputs) {
        let bp = Breakpoints::new(&refs(&ks), SweepScope::All);
        if bp.npos > 0 {
            let auc = roc_of(&ks, &wanted, 0).auc;
            by_dataset.push(group(&s.id, &bp, !s.ground_truth.is_real(), auc));
        }
    }
    let roc = roc_of(&chosen, &wanted, ROC_POINTS);
    let per_class = wanted
        .iter()
        .map(|c| (c, Breakpoints::new(&refs(&chosen), SweepScope::Class(c))))
        .filter(|(_, bp)| bp.npos > 0)
        .map(|(c, bp)| group(c, &bp, relative, roc.class_auc(c)))
        .collect();
    let ground_truth = ground_truth_desc(&inputs, &chosen, relative);
    Ok(SearchResult {
        model: run.model.clone(),
        device: run.device.clone(),
        objective: req.objective.to_string(),
        iou: req.iou,
        ground_truth,
        relative,
        images: overall.images,
        gt: overall.npos,
        classes: wanted.clone(),
        configured: overall.point_at(run.configured),
        now: overall.point_at(now),
        current: current
            .filter(|c| (c - run.configured).abs() > 1e-6)
            .map(|c| overall.point_at(c)),
        best: fit(&overall, req.objective, relative),
        alternatives: Objective::STANDARD
            .iter()
            .filter_map(|o| fit(&overall, *o, relative))
            .collect(),
        grid: SWEEP_THRESHOLDS
            .iter()
            .map(|&t| overall.point_at(t))
            .collect(),
        exact: overall.decimated(SEARCH_EXACT_POINTS),
        by_dataset,
        per_class,
        roc: (roc.positives + roc.negatives > 0).then_some(roc),
        preds_capped_images: 0,
    })
}

/// The scored classes of `map` a search is limited to: `requested` (any label naming a scored
/// class, deduplicated), else every scored class.
fn wanted_classes(map: &ClassMap, requested: &[String]) -> Result<Vec<String>> {
    if requested.is_empty() {
        return Ok(map.classes.clone());
    }
    let mut v = Vec::new();
    for c in requested {
        let class = map.scored_class(c).with_context(|| {
            format!(
                "class '{c}' is not scored for this model (scored: {})",
                map.classes.join(", ")
            )
        })?;
        if !v.contains(class) {
            v.push(class.clone());
        }
    }
    Ok(v)
}

/// [`SearchResult::ground_truth`] of the `chosen` inputs.
fn ground_truth_desc(inputs: &[Input], chosen: &[usize], relative: bool) -> String {
    if relative {
        super::images::relative_desc(chosen.iter().filter_map(|&k| {
            match &inputs.get(k)?.0.ground_truth {
                GroundTruth::Pseudo(r) => Some(r.clone()),
                _ => None,
            }
        }))
    } else {
        "ground truth".to_string()
    }
}

/// CSV of the search summary (the `configured` columns at the threshold configured now) and
/// each model's 0.05 grid.
pub fn to_csv(out: &SearchOutput) -> String {
    let f = |v: Option<f64>| v.map_or(String::new(), |v| format!("{v:.4}"));
    let ft = |p: Option<&ThresholdPoint>| p.and_then(|p| p.frame).and_then(|f| f.tpr);
    let ff = |p: Option<&ThresholdPoint>| p.and_then(|p| p.frame).and_then(|f| f.fpr);
    let mut s = String::from(
        "model,device,objective,configured,configured_precision,configured_recall,configured_f1,best,best_precision,best_recall,best_f1,f1_gain,roc_auc,roc_auc_micro,configured_frame_tpr,configured_frame_fpr,best_frame_tpr,best_frame_fpr\n",
    );
    for r in &out.results {
        let b = r.best.as_ref();
        let roc = r.roc.as_ref();
        s.push_str(&format!(
            "{},{},{},{:.2},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            csv_field(&r.model),
            csv_field(&r.device),
            csv_field(&r.objective),
            r.now.threshold,
            f(r.now.precision),
            f(r.now.recall),
            f(r.now.f1),
            b.map_or(String::new(), |b| format!("{:.2}", b.threshold)),
            f(b.and_then(|b| b.point.precision)),
            f(b.and_then(|b| b.point.recall)),
            f(b.and_then(|b| b.point.f1)),
            f(b.and_then(|b| Some(b.point.f1? - r.now.f1?))),
            f(roc.and_then(|x| x.auc)),
            f(roc.and_then(|x| x.micro_auc)),
            f(ft(Some(&r.now))),
            f(ff(Some(&r.now))),
            f(ft(b.map(|b| &b.point))),
            f(ff(b.map(|b| &b.point))),
        ));
    }
    s.push_str(
        "\nmodel,threshold,tp,fp,fn,precision,recall,f1,f2,fp_per_image,frame_tpr,frame_fpr\n",
    );
    for r in &out.results {
        for p in &r.grid {
            s.push_str(&format!(
                "{},{:.2},{},{},{},{},{},{},{},{:.4},{},{}\n",
                csv_field(&r.model),
                p.threshold,
                p.counts.tp,
                p.counts.fp,
                p.counts.fn_,
                f(p.precision),
                f(p.recall),
                f(p.f1),
                f(p.f2),
                p.fp_per_image,
                f(ft(Some(p))),
                f(ff(Some(p))),
            ));
        }
    }
    s.push_str("\nmodel,class,positive_frames,negative_frames,roc_auc\n");
    for r in &out.results {
        for c in r.roc.iter().flat_map(|x| &x.per_class) {
            s.push_str(&format!(
                "{},{},{},{},{}\n",
                csv_field(&r.model),
                csv_field(&c.class),
                c.positives,
                c.negatives,
                f(c.auc)
            ));
        }
    }
    s
}

/// One CSV text field: quoted when it holds a separator or quote, and prefixed with `'` when a
/// spreadsheet would read it as a formula (`=`, `+`, `-`, `@`, tab or CR first).
fn csv_field(s: &str) -> String {
    let guarded;
    let s = if s.starts_with(['=', '+', '-', '@', '\t', '\r']) {
        guarded = format!("'{s}");
        guarded.as_str()
    } else {
        s
    };
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

#[cfg(test)]
pub(crate) mod tests;
