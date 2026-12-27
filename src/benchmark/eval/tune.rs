//! The Tune view of one combo (`GET /v1/benchmark/tune`) and its example frames
//! (`GET /v1/benchmark/tune/images`).
//!
//! The combo is scored on the frames of one compare set it ran (its run already left out the
//! frames its model trained or validated on), in its own label space (the classes it is scored
//! on, IPcam's `vehicle` taking car, truck and bus labels; limited to the goal's classes), so
//! the confidence it suggests is the one to save for it. Every 0.01 grid value from 0.05 is
//! listed with its counts and rates; the suggestion is the pick on every frame
//! ([`super::assess`]), with the out-of-fold figure of the pick procedure and its interval.
//!
//! Saving: never for a pick on another model's detections (pseudo labels: relative,
//! [`crate::benchmark::threshold::NOT_ON_LABELS`]) or a target not met on its bound; a
//! low-confidence pick may be saved after a confirmation (`confirm`). A pick on images its model
//! trained on, or may have, is saved alone after a confirmation and never by a save of several
//! ([`TuneView::trained_on`], [`to_save`]). The page's table and its Save all show and save the same
//! views' suggestions ([`Pick`]).

use super::assess::{Assessment, FLAT_NOTE, assess};
use super::compare::GoalView;
use super::frames::Frames;
use super::goal::{Goal, objective_short};
use super::pick::{bound, met, score, target, value};
use super::stats::Estimate;
use super::tally::sum_all;
use crate::benchmark::combos::Parts;
use crate::benchmark::combos::sets::{CompareSet, compare_sets};
use crate::benchmark::images::GroundTruth;
use crate::benchmark::metrics::{ClassMap, image_counts};
use crate::benchmark::report::{BenchmarkResults, ImageInfo};
use crate::benchmark::search::{StoredPreds, StoredRun};
use crate::benchmark::threshold::{NOT_ON_LABELS, grid};
use crate::benchmark::{RunResult, eval_input, is_reference};
use crate::registry::normalize_name;
use anyhow::{Context, Result, bail};
use serde::Serialize;
use std::collections::HashMap;

/// What [`build`] reads.
#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    pub model: &'a str,
    /// Device spec; None = the model's recommended device, else its first stored run.
    pub device: Option<&'a str>,
    /// Compare set id; None = the largest set the run covers.
    pub set: Option<&'a str>,
    pub goal: &'a Goal,
    pub weights: crate::benchmark::grade::Weights,
    /// The confidence saved for this combo now and where it comes from ("profile for
    /// openvino:gpu", "model", "global").
    pub saved: Option<(f32, &'a str)>,
}

/// One grid value.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GridRow {
    pub threshold: f32,
    pub tp: usize,
    pub fp: usize,
    #[serde(rename = "fn")]
    pub fn_: usize,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub f1: Option<f64>,
    pub f2: Option<f64>,
    pub f05: Option<f64>,
    pub fa100: Option<f64>,
    /// Frames with a missed object (`fn` is their missed objects), the Misses strip's total.
    pub miss_frames: usize,
    /// Frames with a false positive (`fp` is their boxes), the False alerts strip's total.
    pub fp_frames: usize,
    /// Empty frames that alert (`fa100` x `emptyFrames` / 100, exactly).
    pub empty_alerts: usize,
    pub tpr: Option<f64>,
    pub fpr: Option<f64>,
    /// The tuning objective's score (None where its target is not met on the bound).
    pub score: Option<f64>,
    /// The target's bound here (None without a target).
    pub bound: Option<f64>,
    /// The tuning objective's value ([`super::pick::value`]), whether its target is met or not.
    pub value: Option<f64>,
}

/// The suggested confidence.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Suggestion {
    pub threshold: f32,
    pub plateau: [f32; 2],
    /// The best-scoring grid value (before the plateau rule).
    pub best: f32,
    /// The objective's value at the suggestion on every frame (in-sample).
    pub in_sample: Option<f64>,
    /// The goal's tuning objective as the procedure scores on frames it did not see
    /// (out-of-fold; in-sample when `folds` is 0), with its 95% interval.
    pub metric: Option<Estimate>,
}

/// A target's state.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TargetState {
    pub value: f64,
    /// Met on the bound of the reported (out-of-fold) counts.
    pub met: bool,
    pub bound: Option<f64>,
    /// The bound at the suggestion on every frame.
    pub bound_in_sample: Option<f64>,
    /// "met (95% bound 0.91 ≥ 0.90)" / "not met: best bound 0.86".
    pub text: String,
}

/// The saved confidence.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Saved {
    pub threshold: f32,
    pub source: String,
}

/// The view.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TuneView {
    pub model: String,
    pub device: String,
    pub devices: Vec<String>,
    pub set: String,
    pub set_title: String,
    pub sets: Vec<String>,
    pub goal: GoalView,
    /// The objective the confidence is picked for.
    pub objective: String,
    pub objective_name: String,
    pub frames: usize,
    pub objects: usize,
    pub empty_frames: usize,
    pub groups: usize,
    pub folds: usize,
    /// See [`super::assess::Assessment::partly_in_sample`].
    pub partly_in_sample: bool,
    pub classes: Vec<String>,
    pub grid: Vec<GridRow>,
    pub suggested: Option<Suggestion>,
    pub low_confidence: Option<String>,
    pub pick_informative: bool,
    pub flat_note: Option<String>,
    pub target: Option<TargetState>,
    pub saved: Option<Saved>,
    /// The confidence the run served with on this device, and where it came from.
    pub served_threshold: Option<f32>,
    pub served_source: Option<String>,
    pub relative: bool,
    pub savable: bool,
    /// Why Save is off (None = savable).
    pub not_savable: Option<String>,
    /// Save asks for a confirmation first (low confidence).
    pub confirm: bool,
    /// Why the suggestion may not fit new images: its model trained on the ones it was picked on,
    /// or that cannot be told ([`Parts::pick_caution`]). Save asks before it saves the suggestion,
    /// a save of several leaves it out. Only of a view that was asked for it ([`build_for`]).
    pub trained_on: Option<String>,
    pub elapsed_ms: f64,
    /// What the groups are: `camera days`, `images`, or `camera days and single images`.
    pub group_unit: String,
    /// Which classes are counted here and whose they are ("Counted: person, car: this model's own
    /// classes.").
    pub classes_note: String,
}

/// The run of `model` to tune ([`StoredPreds::run_for`], the rule Search uses) and its result.
fn pick_run<'a>(
    results: &'a BenchmarkResults,
    preds: &'a StoredPreds,
    model: &str,
    device: Option<&str>,
) -> Result<(&'a StoredRun, Option<&'a RunResult>)> {
    if preds.runs_of(model).is_empty() {
        bail!("{model}: no stored predictions; run a benchmark of this model first");
    }
    let m = results.find(model);
    let run = preds
        .run_for(model, device, m.and_then(|m| m.recommended.as_deref()))
        .map_err(|e| match e {
            crate::benchmark::search::NoRun::Empty => anyhow::anyhow!("{e}"),
            crate::benchmark::search::NoRun::NotOn { .. } => anyhow::anyhow!("{model}: {e}"),
        })?;
    let rr = m
        .and_then(|m| m.devices.iter().find(|d| d.device == run.device))
        .and_then(|d| d.run.as_ref());
    Ok((run, rr))
}

/// The scored classes of `map` the goal counts: its classes (any label naming a scored
/// class), else every scored class.
fn counted(map: &ClassMap, goal: &Goal) -> Vec<String> {
    if goal.classes.is_empty() {
        return map.classes.clone();
    }
    let mut v: Vec<String> = Vec::new();
    for class in goal.classes.iter().filter_map(|c| map.scored_class(c)) {
        if !v.contains(class) {
            v.push(class.clone());
        }
    }
    v
}

/// The frames of `run` on `cs` in the model's own label space, counted classes only, and per
/// frame its set's id and its image.
fn frames_of<'a>(
    cs: &CompareSet<'a>,
    run: &StoredRun,
    map: &ClassMap,
    classes: &[String],
) -> (Frames, Vec<(&'a str, &'a ImageInfo)>) {
    let index: HashMap<(&str, &str), usize> = run
        .images
        .iter()
        .enumerate()
        .map(|(k, i)| ((i.set.as_str(), i.file.as_str()), k))
        .collect();
    let mut frames = Frames::default();
    let mut infos = Vec::new();
    for img in &cs.images {
        let (set, info) = (img.set.id.as_str(), img.info);
        let (Some(&k), Some(gt)) = (
            index.get(&(set, info.file.as_str())),
            info.objects.as_deref(),
        ) else {
            continue;
        };
        let (_, eval, _) = eval_input(map, img.set.scored_labels.as_deref(), gt, &run.preds(k));
        frames.push(set, info, eval, classes);
        infos.push((set, info));
    }
    (frames, infos)
}

/// The sets `run` covers (its images of each, real labels first): (set, its images in the run).
fn sets_of<'a>(results: &'a BenchmarkResults, run: &StoredRun) -> Vec<(CompareSet<'a>, usize)> {
    let have: std::collections::HashSet<(&str, &str)> = run
        .images
        .iter()
        .map(|i| (i.set.as_str(), i.file.as_str()))
        .collect();
    let mut out: Vec<(CompareSet<'a>, usize)> = compare_sets(results)
        .into_iter()
        .filter(|s| {
            !s.datasets.iter().any(|d| {
                matches!(&d.ground_truth, GroundTruth::Pseudo(r) if is_reference(r, &run.model))
            })
        })
        .map(|s| {
            let n = s
                .images
                .iter()
                .filter(|i| have.contains(&(i.set.id.as_str(), i.info.file.as_str())))
                .count();
            (s, n)
        })
        .filter(|(_, n)| *n > 0)
        .collect();
    // Real labels first, then Your cameras, then the most frames.
    out.sort_by_key(|(s, n)| {
        let relative = s.datasets.iter().any(|d| !d.ground_truth.is_real());
        (
            relative,
            s.id != crate::benchmark::cameras::ID,
            std::cmp::Reverse(*n),
        )
    });
    out
}

/// The combo's frames and their assessment (shared by [`build`] and [`images`]).
#[derive(Debug)]
struct Prepared<'a> {
    run: &'a StoredRun,
    rr: Option<&'a RunResult>,
    set: CompareSet<'a>,
    sets: Vec<String>,
    classes: Vec<String>,
    frames: Frames,
    /// Per frame: its set's id and its image.
    infos: Vec<(&'a str, &'a ImageInfo)>,
    relative: bool,
}

fn prepare<'a>(
    results: &'a BenchmarkResults,
    preds: &'a StoredPreds,
    model: &str,
    device: Option<&str>,
    set: Option<&str>,
    goal: &Goal,
) -> Result<Prepared<'a>> {
    let (run, rr) = pick_run(results, preds, model, device)?;
    let sets = sets_of(results, run);
    let ids: Vec<String> = sets.iter().map(|(s, _)| s.id.clone()).collect();
    let chosen = match set {
        Some(id) => sets
            .into_iter()
            .find(|(s, _)| s.id == id)
            .map(|(s, _)| s)
            .with_context(|| {
                format!(
                    "{model} on {} has no scored frames of the set {id} (its sets: {})",
                    run.device,
                    ids.join(", ")
                )
            })?,
        None => sets
            .into_iter()
            .next()
            .map(|(s, _)| s)
            .with_context(|| format!("{model} on {}: no scored frames", run.device))?,
    };
    let map = ClassMap::for_model(&run.classes);
    let classes = counted(&map, goal);
    if classes.is_empty() {
        bail!(
            "none of the goal's classes ({}) is scored for {model} (scored: {})",
            goal.classes.join(", "),
            map.classes.join(", ")
        );
    }
    let (frames, infos) = frames_of(&chosen, run, &map, &classes);
    let relative = chosen.datasets.iter().any(|d| !d.ground_truth.is_real());
    Ok(Prepared {
        run,
        rr,
        set: chosen,
        sets: ids,
        classes,
        frames,
        infos,
        relative,
    })
}

fn assess_prepared(
    p: &Prepared<'_>,
    goal: &Goal,
    weights: crate::benchmark::grade::Weights,
) -> Assessment {
    // The set's p50, as Compare grades it.
    let p50_ms = p.rr.and_then(|r| {
        let keys = p.infos.iter().map(|(set, i)| (*set, i.file.as_str()));
        super::compare::p50_on(&r.per_image, keys)
    });
    assess(
        p.frames
            .input(&p.classes, goal, p50_ms, weights, p.relative),
    )
}

/// [`TuneView::classes_note`]. It names what Compare counts otherwise, since the two pages then
/// show other figures for one combo.
fn classes_note(p: &Prepared<'_>, goal: &Goal) -> String {
    let limit = if goal.classes.is_empty() {
        ""
    } else {
        ", limited to the goal's"
    };
    let split = |c: &String| crate::benchmark::combos::score::fold(c) != c;
    let vehicle = if p.classes.iter().any(split) {
        " Compare counts car, truck and bus as one vehicle."
    } else {
        ""
    };
    format!(
        "Counted: {}: this model's own classes{limit}.{vehicle}",
        p.classes.join(", ")
    )
}

/// The Tune view (see the module docs), without [`TuneView::trained_on`].
pub fn build(
    results: &BenchmarkResults,
    preds: &StoredPreds,
    req: Request<'_>,
) -> Result<TuneView> {
    view_of(results, preds, req, None)
}

/// [`build`] with [`TuneView::trained_on`], from the training records in `parts`.
pub fn build_for(
    results: &BenchmarkResults,
    preds: &StoredPreds,
    req: Request<'_>,
    parts: &Parts,
) -> Result<TuneView> {
    view_of(results, preds, req, Some(parts))
}

fn view_of(
    results: &BenchmarkResults,
    preds: &StoredPreds,
    req: Request<'_>,
    parts: Option<&Parts>,
) -> Result<TuneView> {
    let started = std::time::Instant::now();
    let p = prepare(results, preds, req.model, req.device, req.set, req.goal)?;
    let a = assess_prepared(&p, req.goal, req.weights);
    let g = grid();
    let o = a.objective;
    let points = sum_all(&a.tallies, g.len());
    // Frames with a miss and with a false positive per grid value, from the same per-image
    // counts as `tp` / `fp` / `fn` (so the page's counts line never mixes sources).
    let frames_with =
        |k: usize, f: &dyn Fn(&super::tally::ImageTally, super::tally::Step) -> bool| {
            a.tallies
                .iter()
                .filter(|img| f(img, img.steps.get(k).copied().unwrap_or_default()))
                .count()
        };
    let grid_rows: Vec<GridRow> = g
        .iter()
        .zip(&points)
        .enumerate()
        .map(|(k, (&t, x))| GridRow {
            threshold: t,
            tp: x.tp,
            fp: x.fp,
            fn_: x.fn_,
            precision: x.precision(),
            recall: x.recall(),
            f1: x.f_beta(1.0),
            f2: x.f_beta(2.0),
            f05: x.f_beta(0.5),
            fa100: x.fa100(),
            miss_frames: frames_with(k, &|img, s| img.objects > s.tp),
            fp_frames: frames_with(k, &|_, s| s.fp > 0),
            empty_alerts: x.empty_alerts,
            tpr: x.tpr(),
            fpr: x.fpr(),
            score: score(o, x),
            bound: bound(o, x),
            value: value(o, x),
        })
        .collect();
    // The tuning objective's out-of-fold value and interval, and whether they rest on too little
    // (the goal metric's when the goal is a threshold objective; else recomputed for the tuning
    // objective: the pick is what is saved here).
    let (metric, low_confidence) = if req.goal.optimize_for.rank_only() {
        let tuned = Goal {
            optimize_for: super::goal::Optimize::Threshold(o),
            ..req.goal.clone()
        };
        let tuned = assess_prepared(&p, &tuned, req.weights);
        (tuned.metric, tuned.low_confidence)
    } else {
        (a.metric, a.low_confidence.clone())
    };
    let suggested = a.suggested.and_then(|s| {
        Some(Suggestion {
            threshold: *g.get(s.index)?,
            plateau: [*g.get(s.first)?, *g.get(s.last)?],
            best: *g.get(s.best)?,
            in_sample: points.get(s.index).and_then(|x| value(o, x)),
            metric,
        })
    });
    let in_sample_at = a.suggested.and_then(|s| points.get(s.index));
    let target_state = target(o).map(|t| {
        let met_oof = met(o, &a.pooled) == Some(true);
        let b = bound(o, &a.pooled);
        let b_in = in_sample_at.and_then(|x| bound(o, x));
        let fmt = |v: f64| match o {
            crate::benchmark::threshold::Objective::RecallAtFa(_) => format!("{v:.1}"),
            _ => format!("{v:.2}"),
        };
        let (rel, word) = match o {
            crate::benchmark::threshold::Objective::Precision(_)
            | crate::benchmark::threshold::Objective::Recall(_) => ("\u{2265}", "lower"),
            _ => ("\u{2264}", "upper"),
        };
        let text = match (met_oof, b) {
            (true, Some(b)) => format!("met (95% {word} bound {} {rel} {})", fmt(b), fmt(t)),
            (false, Some(b)) => format!(
                "not met: 95% {word} bound {} (needs {rel} {})",
                fmt(b),
                fmt(t)
            ),
            (_, None) => "not met: nothing to judge it on".to_string(),
        };
        TargetState {
            value: t,
            met: met_oof,
            bound: b,
            bound_in_sample: b_in,
            text,
        }
    });
    let not_savable = if p.relative {
        Some(format!("not savable: {NOT_ON_LABELS}"))
    } else if target_state.as_ref().is_some_and(|t| !t.met) {
        Some("not savable: the target is not met on its 95% bound".to_string())
    } else if suggested.is_none() {
        Some("not savable: no confidence could be picked on these frames".to_string())
    } else if !a.pick_informative() {
        Some(format!("not savable: {FLAT_NOTE}"))
    } else {
        None
    };
    let trained_on = parts.zip(results.find(req.model)).and_then(|(parts, m)| {
        let files = p.infos.iter().map(|(_, i)| i.file.as_str());
        parts.pick_caution(m, &p.set.datasets, files)
    });
    let devices: Vec<String> = preds
        .runs_of(req.model)
        .iter()
        .map(|r| r.device.clone())
        .collect();
    let rr = p.rr;
    Ok(TuneView {
        model: p.run.model.clone(),
        device: p.run.device.clone(),
        devices,
        set: p.set.id.clone(),
        set_title: p.set.title.clone(),
        sets: p.sets.clone(),
        goal: GoalView::of(req.goal),
        objective: o.to_string(),
        objective_name: objective_short(o),
        frames: p.infos.len(),
        objects: a.objects,
        empty_frames: points.first().map_or(0, |x| x.empty),
        groups: a.groups.len(),
        folds: if a.in_sample { 0 } else { a.cv.k },
        partly_in_sample: a.partly_in_sample(),
        classes: p.classes.clone(),
        grid: grid_rows,
        suggested,
        confirm: low_confidence.is_some(),
        low_confidence,
        trained_on: trained_on.map(str::to_string),
        pick_informative: a.pick_informative(),
        flat_note: (!a.pick_informative()).then(|| FLAT_NOTE.to_string()),
        target: target_state,
        saved: req.saved.map(|(t, s)| Saved {
            threshold: t,
            source: s.to_string(),
        }),
        served_threshold: rr.and_then(|r| r.served_threshold),
        served_source: rr.and_then(|r| r.served_threshold_source.clone()),
        relative: p.relative,
        savable: not_savable.is_none(),
        not_savable,
        elapsed_ms: started.elapsed().as_secs_f64() * 1e3,
        group_unit: p.frames.group_unit().to_string(),
        classes_note: classes_note(&p, req.goal),
    })
}

/// One combo in the Tune page's table: its own Tune view on the shown set and goal, so the table,
/// the card and Save all hold the same suggestion (a Compare row's is picked on the classes every
/// compared model knows).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Pick {
    pub model: String,
    pub device: String,
    /// The suggestion.
    pub threshold: Option<f32>,
    pub plateau: Option<[f32; 2]>,
    /// Why it must not be saved ([`TuneView::not_savable`]); None = savable.
    pub not_savable: Option<String>,
    pub low_confidence: Option<String>,
    /// Why Save all leaves it out though it can be saved alone ([`TuneView::trained_on`]).
    pub trained_on: Option<String>,
    /// The confidence saved for the combo now ([`TuneView::saved`]).
    pub saved: Option<f32>,
    /// The figures there; None without a saved value or when it is off the grid.
    pub at_saved: Option<PickPoint>,
    pub at_suggested: Option<PickPoint>,
}

/// The figures at one grid value ([`GridRow`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PickPoint {
    /// The tuning objective's value.
    pub value: Option<f64>,
    pub fa100: Option<f64>,
}

impl Pick {
    pub fn of(v: &TuneView) -> Self {
        let suggested = v.suggested.as_ref();
        let saved = v.saved.as_ref().map(|s| s.threshold);
        Self {
            model: v.model.clone(),
            device: v.device.clone(),
            threshold: suggested.map(|s| s.threshold),
            plateau: suggested.map(|s| s.plateau),
            not_savable: v.not_savable.clone(),
            low_confidence: v.low_confidence.clone(),
            trained_on: v.trained_on.clone(),
            saved,
            at_saved: saved.and_then(|t| PickPoint::at(v, t)),
            at_suggested: suggested.and_then(|s| PickPoint::at(v, s.threshold)),
        }
    }

    /// The pick of a combo whose Tune view failed: nothing to save, and why.
    pub fn failed(model: &str, device: &str, why: &str) -> Self {
        Self {
            model: model.to_string(),
            device: device.to_string(),
            threshold: None,
            plateau: None,
            not_savable: Some(format!("not savable: {why}")),
            low_confidence: None,
            trained_on: None,
            saved: None,
            at_saved: None,
            at_suggested: None,
        }
    }
}

impl PickPoint {
    /// At the grid value nearest `t`, which rounds to it (a saved value has two decimals).
    fn at(v: &TuneView, t: f32) -> Option<Self> {
        v.grid
            .iter()
            .min_by(|a, b| {
                let far = |r: &GridRow| (r.threshold - t).abs();
                far(a).total_cmp(&far(b))
            })
            .filter(|r| (r.threshold - t).abs() <= 0.006)
            .map(|r| Self {
                value: r.value,
                fa100: r.fa100,
            })
    }
}

/// One combo's suggested confidence ([`suggestions`]), as every "apply all" writes it ([`to_save`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Suggested {
    pub model: String,
    pub device: String,
    /// The suggestion; None when nothing could be picked (or the view failed: `refusal`).
    pub threshold: Option<f32>,
    /// Why it must not be saved (pseudo labels, a target not met on its bound, a flat curve, no
    /// pick; in [`to_save`] also [`TuneView::trained_on`]); None = savable.
    pub refusal: Option<String>,
    /// Too little data to rely on: saved only when asked for (the page confirms first).
    pub low_confidence: Option<String>,
    /// The model's recommended device of the saved results.
    pub recommended: bool,
    /// What the suggestion found on the frames it was picked on (in-sample, at the
    /// suggestion); None without one.
    pub figures: Option<PickFigures>,
}

/// The in-sample figures at a suggestion ([`Suggested::figures`]): what "Use as" puts in words.
#[derive(Debug, Clone, PartialEq)]
pub struct PickFigures {
    /// The compare set it was picked on and its frames.
    pub set: String,
    pub frames: usize,
    pub recall: Option<f64>,
    pub precision: Option<f64>,
}

impl PickFigures {
    fn of(v: &TuneView) -> Option<Self> {
        let t = v.suggested.as_ref()?.threshold;
        let row = v.grid.iter().find(|r| (r.threshold - t).abs() < 1e-6)?;
        Some(Self {
            set: v.set.clone(),
            frames: v.frames,
            recall: row.recall,
            precision: row.precision,
        })
    }
}

/// The suggested confidence of every bare combo (no `+served` variant) with stored
/// predictions, models in result order, devices in stored order, limited to `only` (normalized
/// names): the Tune view's pick ([`build`] on its default set), the one rule behind every save of
/// a suggestion. It does not look at what a model trained on: *Use as default* saves the threshold
/// of a trained model all the same.
pub fn suggestions(
    results: &BenchmarkResults,
    preds: &StoredPreds,
    goal: &Goal,
    weights: crate::benchmark::grade::Weights,
    only: Option<&[String]>,
) -> Vec<Suggested> {
    suggested_by(results, preds, goal, weights, only, None)
}

/// The [`suggestions`] as a save of several takes them (`apply-threshold` / `apply-profiles` `all=1`,
/// the CLI's `--apply-threshold`) and the report lists them: one that was picked on images its model
/// trained on, or may have, is refused with that reason. `parts` holds the training records.
pub fn to_save(
    results: &BenchmarkResults,
    preds: &StoredPreds,
    goal: &Goal,
    weights: crate::benchmark::grade::Weights,
    only: Option<&[String]>,
    parts: &Parts,
) -> Vec<Suggested> {
    suggested_by(results, preds, goal, weights, only, Some(parts))
}

fn suggested_by(
    results: &BenchmarkResults,
    preds: &StoredPreds,
    goal: &Goal,
    weights: crate::benchmark::grade::Weights,
    only: Option<&[String]>,
    parts: Option<&Parts>,
) -> Vec<Suggested> {
    let mut out = Vec::new();
    for m in &results.models {
        let key = normalize_name(&m.model);
        if crate::benchmark::variant::base_name(&m.model) != m.model
            || only.is_some_and(|o| !o.iter().any(|x| normalize_name(x) == key))
        {
            continue;
        }
        for run in preds.runs_of(&m.model) {
            let recommended = m.recommended.as_deref() == Some(run.device.as_str());
            let req = Request {
                model: &m.model,
                device: Some(&run.device),
                set: None,
                goal,
                weights,
                saved: None,
            };
            out.push(match view_of(results, preds, req, parts) {
                Ok(v) => Suggested {
                    model: m.model.clone(),
                    device: run.device.clone(),
                    threshold: v.suggested.as_ref().map(|s| s.threshold),
                    refusal: v.not_savable.clone().or_else(|| v.trained_on.clone()),
                    low_confidence: v.low_confidence.clone(),
                    recommended,
                    figures: PickFigures::of(&v),
                },
                Err(e) => Suggested {
                    model: m.model.clone(),
                    device: run.device.clone(),
                    threshold: None,
                    refusal: Some(format!("not savable: {e:#}")),
                    low_confidence: None,
                    recommended,
                    figures: None,
                },
            });
        }
    }
    out
}

/// Which frames [`images`] lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Frames with missed objects, the most missed first.
    Miss,
    /// Frames with false positives, the most confident one first.
    Fa,
    /// Every frame, the most errors (missed objects and false positives) first.
    All,
}

impl std::str::FromStr for Kind {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "miss" | "misses" | "" => Ok(Kind::Miss),
            "fa" | "false_alerts" | "false-alerts" | "fp" => Ok(Kind::Fa),
            "all" => Ok(Kind::All),
            _ => Err(format!("kind '{s}': use miss, fa or all")),
        }
    }
}

/// A box of an example frame.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FrameBox {
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    pub bbox: [f32; 4],
    /// Ground truth: matched; prediction: true positive. None = ignored.
    pub ok: Option<bool>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ignore: bool,
}

/// An example frame.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExampleFrame {
    pub set: String,
    pub file: String,
    /// The image's size in pixels (the boxes' space).
    pub width: u32,
    pub height: u32,
    /// Your cameras: the frame's id in the review folder (`<scene>/<camera>/<date>/<stem>.jpg`,
    /// for a link into Review).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub review: Option<String>,
    pub camera: Option<String>,
    pub scene: Option<String>,
    pub date: Option<String>,
    pub missed: usize,
    pub false_positives: usize,
    /// The most confident false positive.
    pub top_false: Option<f32>,
    pub gt: Vec<FrameBox>,
    pub preds: Vec<FrameBox>,
}

/// The example frames.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Examples {
    pub model: String,
    pub device: String,
    pub set: String,
    pub threshold: f32,
    pub kind: String,
    /// Frames of the kind and filters (before `offset` and the limit).
    pub total: usize,
    /// Frames skipped before the first one listed.
    pub offset: usize,
    /// The cameras of the set's frames (Your cameras), for a filter.
    pub cameras: Vec<String>,
    pub frames: Vec<ExampleFrame>,
}

/// What [`images`] lists.
#[derive(Debug, Clone, Copy)]
pub struct ImagesRequest<'a> {
    pub model: &'a str,
    pub device: Option<&'a str>,
    pub set: Option<&'a str>,
    pub goal: &'a Goal,
    pub threshold: f32,
    pub kind: Kind,
    /// Only frames of this camera (`camera:` tag).
    pub camera: Option<&'a str>,
    /// Only frames of this scene (`day`, `night`, `ir`).
    pub scene: Option<&'a str>,
    pub offset: usize,
    pub limit: usize,
}

/// Frames for the Tune strips and the Images page: at `threshold`, the frames with misses or
/// false positives (or every frame), worst first, of one camera and scene when asked, from
/// `offset`, at most `limit`.
pub fn images(
    results: &BenchmarkResults,
    preds: &StoredPreds,
    req: ImagesRequest<'_>,
) -> Result<Examples> {
    let ImagesRequest {
        model,
        device,
        set,
        goal,
        threshold,
        kind,
        camera,
        scene,
        offset,
        limit,
    } = req;
    let p = prepare(results, preds, model, device, set, goal)?;
    let tag = |tags: &[String], prefix: &str| {
        tags.iter()
            .find_map(|t| t.strip_prefix(prefix))
            .map(str::to_string)
    };
    let scene_of = |f: &ImageInfo| {
        f.scene.map(|s| s.as_str().to_string()).or_else(|| {
            ["day", "night", "ir"]
                .iter()
                .find(|s| f.tags.iter().any(|t| t == *s))
                .map(|s| (*s).to_string())
        })
    };
    let mut cameras: Vec<String> = p
        .infos
        .iter()
        .filter_map(|(_, f)| tag(&f.tags, "camera:"))
        .collect();
    cameras.sort();
    cameras.dedup();
    let cameras_set = p.set.id == crate::benchmark::cameras::ID;
    let mut frames: Vec<ExampleFrame> = p
        .infos
        .iter()
        .zip(&p.frames.images)
        .filter(|((_, f), _)| camera.is_none_or(|c| tag(&f.tags, "camera:").as_deref() == Some(c)))
        .filter(|((_, f), _)| scene.is_none_or(|s| scene_of(f).as_deref() == Some(s)))
        .filter_map(|(&(set, f), eval)| {
            let (c, kept, m) = image_counts(eval, threshold);
            let top_false = kept
                .iter()
                .zip(&m.pred)
                .filter(|(_, r)| **r == Some(false))
                .map(|(p, _)| p.confidence)
                .fold(None, |a: Option<f32>, x| Some(a.map_or(x, |a| a.max(x))));
            let wanted = match kind {
                Kind::Miss => c.fn_ > 0,
                Kind::Fa => c.fp > 0,
                Kind::All => true,
            };
            wanted.then(|| ExampleFrame {
                set: set.to_string(),
                file: f.file.clone(),
                width: f.width,
                height: f.height,
                review: cameras_set
                    .then(|| crate::collect::labels::export::parse_flat_name(&f.file))
                    .flatten()
                    .map(|rel| rel.jpg()),
                camera: tag(&f.tags, "camera:"),
                scene: scene_of(f),
                date: tag(&f.tags, "date:"),
                missed: c.fn_,
                false_positives: c.fp,
                top_false,
                gt: eval
                    .gt
                    .iter()
                    .zip(&m.gt_matched)
                    .map(|(g, &hit)| FrameBox {
                        label: g.label.clone(),
                        confidence: None,
                        bbox: g.bbox,
                        ok: (!g.ignore).then_some(hit),
                        ignore: g.ignore,
                    })
                    .collect(),
                preds: kept
                    .iter()
                    .zip(&m.pred)
                    .map(|(p, r)| FrameBox {
                        label: p.label.clone(),
                        confidence: Some(p.confidence),
                        bbox: p.bbox,
                        ok: *r,
                        ignore: false,
                    })
                    .collect(),
            })
        })
        .collect();
    match kind {
        Kind::Miss => frames.sort_by(|a, b| b.missed.cmp(&a.missed).then(a.file.cmp(&b.file))),
        Kind::Fa => frames.sort_by(|a, b| {
            b.top_false
                .unwrap_or(0.0)
                .total_cmp(&a.top_false.unwrap_or(0.0))
                .then(a.file.cmp(&b.file))
        }),
        Kind::All => frames.sort_by(|a, b| {
            (b.missed + b.false_positives)
                .cmp(&(a.missed + a.false_positives))
                .then(a.file.cmp(&b.file))
        }),
    }
    let total = frames.len();
    let frames: Vec<ExampleFrame> = frames.into_iter().skip(offset).take(limit).collect();
    Ok(Examples {
        model: p.run.model.clone(),
        device: p.run.device.clone(),
        set: p.set.id.clone(),
        threshold,
        kind: match kind {
            Kind::Miss => "miss",
            Kind::Fa => "fa",
            Kind::All => "all",
        }
        .to_string(),
        total,
        offset,
        cameras,
        frames,
    })
}

/// The normalized model name of a view (cache keys).
pub fn key_of(model: &str) -> String {
    normalize_name(model)
}

/// The goal metric of one device run on its own frames, for the run history
/// ([`crate::benchmark::history::DeviceSnap::goal`]).
#[derive(Debug, Clone, PartialEq, Serialize, serde::Deserialize)]
pub struct GoalSnap {
    /// `optimize_for` of the goal it was computed for.
    pub optimize_for: String,
    /// The tuning objective (the confidence pick).
    #[serde(default)]
    pub tuning: String,
    pub value: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high: Option<f64>,
    /// The suggested confidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    /// The figures rest on too little data ([`super::assess::Assessment::low_confidence`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub low_confidence: bool,
    /// The camera days (images where none is known) that hold its labelled objects
    /// ([`super::assess::Assessment::object_days`]); None in entries of versions before 0.3.1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object_days: Option<usize>,
    /// Frames and objects it rests on.
    #[serde(default)]
    pub frames: usize,
    #[serde(default)]
    pub objects: usize,
    /// The classes counted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub classes: Vec<String>,
    /// The accuracy share a grade was weighted with ([`crate::benchmark::grade::Weights`], 0 to
    /// 1); None for another metric, and in entries of versions before 0.3.1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accuracy_weight: Option<f64>,
}

impl GoalSnap {
    /// Whether `other` is the metric of the same goal: the same metric over the same classes, a
    /// grade with the same accuracy weight. An entry that does not say its weight counts as the
    /// same. Figures of two goals do not compare.
    pub fn same_goal(&self, other: &Self) -> bool {
        // The shares are quotients read back from text: equal but for the last digits.
        let same_weight = self
            .accuracy_weight
            .zip(other.accuracy_weight)
            .is_none_or(|(a, b)| (a - b).abs() < 1e-6);
        self.optimize_for == other.optimize_for && self.classes == other.classes && same_weight
    }

    /// The goal in words beside `other`, which is another one ([`Self::same_goal`]): the metric's
    /// name, and when both have that, what else is different. Two weights are told apart: with two
    /// decimals, and more only where those are the same.
    pub fn name_beside(&self, other: &Self) -> String {
        let name = self.metric_name();
        if name != other.metric_name() {
            return name;
        }
        match self.accuracy_weight {
            Some(w) if self.classes == other.classes => {
                let text = |w: f64, digits: usize| format!("{w:.digits$}");
                let theirs = other.accuracy_weight.unwrap_or(w);
                let digits = (2..=7)
                    .find(|&d| text(w, d) != text(theirs, d))
                    .unwrap_or(2);
                format!("{name} with accuracy weight {}", text(w, digits))
            }
            _ => format!("{name} over other classes"),
        }
    }

    /// The goal metric's short name ("F1"); as stored when this version does not know it.
    pub fn metric_name(&self) -> String {
        self.optimize_for
            .parse::<super::goal::Optimize>()
            .map_or_else(|_| self.optimize_for.clone(), |o| o.short())
    }

    /// The 95% interval; None without one, and for one without width, with low confidence, of a
    /// version before 0.3.1 (no [`Self::object_days`]): those stored it for a run on one camera
    /// day, where it says nothing ([`super::assess::Assessment::too_few`]).
    pub fn interval(&self) -> Option<(f64, f64)> {
        self.low
            .zip(self.high)
            .filter(|(l, h)| self.object_days.is_some() || !self.low_confidence || l != h)
    }
}

/// The [`GoalSnap`] of `run` (the stored form of a device run) over every frame it scored with
/// real labels (else every scored frame, relative); None when nothing is scored. A grade's
/// speed is the p50 of `per_image` (the device run's request times) on those frames, as
/// Compare grades a set.
pub fn run_snapshot(
    image_sets: &[crate::benchmark::report::ImageSetInfo],
    run: &StoredRun,
    per_image: &[crate::benchmark::ImageRun],
    goal: &Goal,
    weights: crate::benchmark::grade::Weights,
) -> Option<GoalSnap> {
    let sets: HashMap<&str, &crate::benchmark::report::ImageSetInfo> =
        image_sets.iter().map(|s| (s.id.as_str(), s)).collect();
    let infos: HashMap<(&str, &str), &ImageInfo> = image_sets
        .iter()
        .flat_map(|s| {
            s.images
                .iter()
                .map(move |i| ((s.id.as_str(), i.file.as_str()), i))
        })
        .collect();
    let map = ClassMap::for_model(&run.classes);
    let classes = counted(&map, goal);
    if classes.is_empty() {
        return None;
    }
    let mut scored = Vec::new();
    for (k, img) in run.images.iter().enumerate() {
        let Some(&set) = sets.get(img.set.as_str()) else {
            continue;
        };
        if matches!(&set.ground_truth, GroundTruth::Pseudo(r) if is_reference(r, &run.model)) {
            continue;
        }
        let Some(&info) = infos.get(&(img.set.as_str(), img.file.as_str())) else {
            continue;
        };
        if let Some(gt) = &info.objects {
            scored.push((k, set, info, gt));
        }
    }
    let real = scored
        .iter()
        .any(|(_, set, _, _)| set.ground_truth.is_real());
    scored.retain(|(_, set, _, _)| set.ground_truth.is_real() == real);
    if scored.is_empty() {
        return None;
    }
    let mut frames = Frames::default();
    for &(k, set, info, gt) in &scored {
        let (_, eval, _) = eval_input(&map, set.scored_labels.as_deref(), gt, &run.preds(k));
        frames.push(&set.id, info, eval, &classes);
    }
    let keys = scored
        .iter()
        .map(|(_, set, info, _)| (set.id.as_str(), info.file.as_str()));
    let p50_ms = super::compare::p50_on(per_image, keys);
    let a = assess(frames.input(&classes, goal, p50_ms, weights, !real));
    let m = a.metric?;
    Some(GoalSnap {
        optimize_for: goal.optimize_for.to_string(),
        tuning: a.objective.to_string(),
        value: m.value,
        low: m.low,
        high: m.high,
        confidence: a.suggested_threshold(),
        low_confidence: a.low_confidence.is_some(),
        object_days: Some(a.object_days),
        frames: scored.len(),
        objects: a.objects,
        classes,
        accuracy_weight: (goal.optimize_for == super::goal::Optimize::Grade)
            .then(|| weights.accuracy_share()),
    })
}
