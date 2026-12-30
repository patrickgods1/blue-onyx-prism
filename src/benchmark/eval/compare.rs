//! The Compare view (`GET /v1/benchmark/compare`): every combo (model x device) on one image
//! set, judged for the goal ([`super::assess`]), ranked with rank groups ([`super::rank`]), with
//! a headline of one or two sentences and the breakdowns (scenes, classes, cameras, speed).
//!
//! - **Frames**: a set's frames that every listed combo ran and no listed model trained or
//!   validated on ([`crate::benchmark::combos`]'s rules; the left-out count is shown), optionally
//!   one scene (`day`, `night`, `ir`). Every combo is scored on exactly these frames, so their
//!   groups and bootstrap resamples are the same and two combos compare pair by pair.
//! - **Classes**: the classes every combo is scored on (car, truck and bus are one `vehicle`, as
//!   on every Compare set), limited to the goal's classes when it names some (`ignoredClasses`: named
//!   but not scored here).
//! - **Speed**: one-at-a-time p50 / p95 / p99 of the whole request on these frames (each frame's
//!   p50 over its timed runs). A row is "too slow" ([`too_slow`], the reason in
//!   [`Flags::too_slow_why`]) when it refused more than 5% of its burst test's requests
//!   ([`crate::benchmark::burst::refused_too_many`]), with or without a budget, or when its p95 is
//!   over the budget: the burst test's request p95 once burst requests were sent
//!   ([`crate::benchmark::burst`]: latency under load, queue wait included; never the idle time
//!   then, also when none was answered), else the one-at-a-time p95. Stage split, first load
//!   (compile, warm-up, cache) and the burst's figures are the run's.
//! - **Rank**: [`super::rank`]; a too slow row ranks after the others, a target not met on its
//!   bound is "unmet", a model that trained on these frames (or whose training lists do not
//!   read) is shown, never ranked among the fair rows.
//! - **Breakdowns**, all at each row's reported (cross-validated) picks: per scene (metric,
//!   recall, FA/100, objects; cells under [`crate::benchmark::cameras::MIN_OBJECTS`] objects
//!   flagged), per class (objects, P, R, F2, AP50, false alerts per 100 frames without the
//!   class), per camera on "Your cameras" (frames, objects, recall, FA/100, worst scene).

use super::assess::{FLAT_NOTE, TooFew, assess};
use super::cv::Groups;
use super::frames::Frames;
use super::goal::{Goal, Optimize, ms_text, objective_short};
use super::pick::{bound, target, value};
use super::rank::{Block, Place, Rankable, rank};
use super::rankfree::{ApData, AucData};
use super::stats::{Difference, Estimate};
use crate::benchmark::burst::{refused_text, refused_too_many};
use crate::benchmark::cameras::MIN_OBJECTS;
use crate::benchmark::combos::sets::{CompareSet, compare_sets, default_set};
use crate::benchmark::combos::{Combo, ComboSet, Inputs, Missing, RunHint, combos_on, score};
use crate::benchmark::grade::{AccuracyMetric, Weights};
use crate::benchmark::images::in_split;
use crate::benchmark::metrics::{ClassMap, EvalImage, SweepScope, sweep_counts};
use crate::benchmark::report::ImageInfo;
use crate::benchmark::threshold::grid;
use crate::registry::normalize_name;
use serde::Serialize;
use std::collections::HashMap;

/// The scenes of the breakdown and the `scene=` filter.
pub const SCENES: [&str; 3] = crate::collect::layout::SCENES;

/// What [`build`] reads besides the combos' inputs ([`crate::benchmark::combos::Inputs`]).
#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    pub goal: &'a Goal,
    pub weights: Weights,
    /// A compare set id; None = the default set.
    pub set: Option<&'a str>,
    /// `day`, `night` or `ir`; None = every frame.
    pub scene: Option<&'a str>,
}

/// The goal as the view uses it.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GoalView {
    pub optimize_for: String,
    pub tune_for: String,
    pub classes: Vec<String>,
    pub speed_budget_ms: Option<f64>,
    /// "F2 · person, car · budget 1 s".
    pub summary: String,
    /// The metric column's name ("F2", "AP50").
    pub metric: String,
    pub rank_only: bool,
    /// The objective each row's confidence is picked for.
    pub tuning: String,
}

impl GoalView {
    pub fn of(g: &Goal) -> Self {
        Self {
            optimize_for: g.optimize_for.to_string(),
            tune_for: g.tune_for.to_string(),
            classes: g.classes.clone(),
            speed_budget_ms: g.speed_budget_ms,
            summary: g.describe(),
            metric: g.optimize_for.short(),
            rank_only: g.optimize_for.rank_only(),
            tuning: objective_short(g.tuning()),
        }
    }
}

/// A set to choose from.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SetOption {
    pub id: String,
    pub title: String,
    /// Fair frames (see the module docs).
    pub frames: usize,
    pub combos: usize,
}

/// The chosen set.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SetInfo {
    pub id: String,
    pub title: String,
    pub what: String,
    /// `frames` or `images`.
    pub unit: String,
    /// Frames compared (after the scene filter).
    pub frames: usize,
    /// Frames out because a listed model trained or validated on them.
    pub frames_left_out: usize,
    pub left_out_by: Vec<String>,
    /// `day`, `night`, `ir` or None (every frame).
    pub scene: Option<String>,
    /// Frames per scene of the fair set.
    pub scenes: Vec<SceneCount>,
    /// Labelled objects of the counted classes.
    pub objects: usize,
    pub empty_frames: usize,
    pub relative: bool,
    pub reference: Option<String>,
    /// The counted classes.
    pub classes: Vec<String>,
    /// Every class all combos here are scored on (what the goal may count; the Goal dialog's
    /// choices).
    pub scored_classes: Vec<String>,
    /// Classes the goal names that no combo here is scored on.
    pub ignored_classes: Vec<String>,
    /// Cross-validation groups ([`crate::benchmark::report::ImageInfo::group_key`]).
    pub groups: usize,
    pub run: RunHint,
    /// What the groups are: `camera days`, `images`, or `camera days and single images`.
    pub group_unit: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SceneCount {
    pub scene: String,
    pub frames: usize,
}

/// First load of a combo (the run's).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FirstLoad {
    pub compile_ms: f64,
    pub warmup_ms: f64,
    /// `hit`, `miss`, `unknown`, `none`, `disabled` (empty in older results).
    pub cache: String,
}

/// Speed of a combo on the frames.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Speed {
    pub p50_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub p99_ms: Option<f64>,
    /// Frames timed.
    pub frames: usize,
    /// Run-level stage p50s (every frame of the run).
    pub decode_ms: f64,
    pub preprocess_ms: f64,
    pub infer_ms: f64,
    pub postprocess_ms: f64,
    /// The burst test's request p95 over the answered requests (None: no burst ran on this combo,
    /// or none was answered).
    pub burst_p95_ms: Option<f64>,
    /// The burst test's figures (None: none ran).
    pub burst: Option<BurstSpeed>,
    pub first_load: FirstLoad,
}

impl Speed {
    /// Burst requests were sent (a burst whose worker did not load sent none: not tested).
    pub fn burst_tested(&self) -> bool {
        self.burst.as_ref().is_some_and(|b| b.requests > 0)
    }

    /// The p95 the speed budget is judged on: the burst's once burst requests were sent (None:
    /// no answer), else the one-at-a-time one. Twin: `BenchCore.speedOf`.
    pub fn judged_p95_ms(&self) -> Option<f64> {
        if self.burst_tested() {
            self.burst_p95_ms
        } else {
            self.p95_ms
        }
    }
}

/// What a combo's burst test measured ([`crate::benchmark::burst::BurstResult`]), for the page.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BurstSpeed {
    /// "8 x 4 x 500 ms" (cameras x images x interval).
    pub load: String,
    pub cameras: usize,
    pub images: usize,
    pub interval_ms: u64,
    pub bursts: usize,
    pub requests: usize,
    pub answered: usize,
    /// Request latency from the intended send time (queue wait included).
    pub p50_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub p99_ms: Option<f64>,
    pub max_ms: Option<f64>,
    /// Per trigger: from its first intended send to its last answer.
    pub last_answer_p50_ms: Option<f64>,
    pub last_answer_p95_ms: Option<f64>,
    pub triggers: usize,
    pub triggers_incomplete: usize,
    pub refused: u64,
    /// "queue_full 3, timeout 1".
    pub refused_by: String,
    pub max_queue_depth: usize,
    pub queue_capacity: usize,
    pub inflight: usize,
    pub served: bool,
    /// Why it measured nothing.
    pub error: Option<String>,
    pub notes: Vec<String>,
    /// Detection requests per minute the service answered meanwhile.
    pub live_load: Option<f64>,
}

impl BurstSpeed {
    pub fn of(b: &crate::benchmark::burst::BurstResult) -> Self {
        let measured = b.error.is_none() && b.answered > 0;
        let some = |v: f64| measured.then_some(v);
        let last = b.last_answers();
        Self {
            load: b.load_text(),
            cameras: b.cameras,
            images: b.images,
            interval_ms: b.interval_ms,
            bursts: b.bursts,
            requests: b.requests,
            answered: b.answered,
            p50_ms: some(b.latency_ms.p50),
            p95_ms: some(b.latency_ms.p95),
            p99_ms: some(b.latency_ms.p99),
            max_ms: some(b.latency_ms.max),
            last_answer_p50_ms: last.map(|t| t.p50),
            last_answer_p95_ms: last.map(|t| t.p95),
            triggers: b.triggers,
            triggers_incomplete: b.triggers_incomplete,
            refused: b.refused_total(),
            refused_by: b.refused_by(),
            max_queue_depth: b.max_queue_depth,
            queue_capacity: b.queue_capacity,
            inflight: b.inflight,
            served: b.served,
            error: b.error.clone(),
            notes: b.notes.clone(),
            live_load: b.live_requests_per_min,
        }
    }

    /// (refused, sent) when more than 5% were ([`refused_too_many`]).
    fn refused_too_many(&self) -> Option<(usize, usize)> {
        let refused = self.requests.saturating_sub(self.answered);
        refused_too_many(refused, self.requests).then_some((refused, self.requests))
    }
}

/// Why a combo of speed `s` is too slow for `budget_ms` (None: it is not): see the module docs.
fn too_slow(s: &Speed, budget_ms: Option<f64>) -> Option<String> {
    let refused = s
        .burst
        .as_ref()
        .and_then(BurstSpeed::refused_too_many)
        .map(|(refused, sent)| format!("{} (over 5%)", refused_text(refused, sent)));
    let why: Vec<String> = [refused, over_budget(s, budget_ms)]
        .into_iter()
        .flatten()
        .collect();
    (!why.is_empty()).then(|| why.join("; "))
}

/// The p95 of `s` over `budget_ms`, in words (None: it is not, or nobody was answered).
fn over_budget(s: &Speed, budget_ms: Option<f64>) -> Option<String> {
    let budget = budget_ms?;
    let what = if s.burst_tested() { "burst p95" } else { "p95" };
    let p95 = s.judged_p95_ms()?;
    let b = ms_text(budget);
    let mut p = ms_text(p95);
    if p == b {
        p = format!("{p95:.1} ms");
    }
    (p95 > budget).then(|| format!("{what} {p} is over the {b} budget"))
}

/// Flags of a row.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Flags {
    pub too_slow: bool,
    /// Why ("refused 12 of 96 burst requests (over 5%)", "burst p95 1.4 s is over the 1 s
    /// budget", or both); the page and the CLI show it as it is.
    pub too_slow_why: Option<String>,
    /// The target is not met on its bound.
    pub unmet: bool,
    /// Trained on some of these frames, or what it saw cannot be told: never ranked fairly.
    pub trained_here: bool,
    pub trained_on_share: Option<f64>,
    pub unknown_seen: Option<String>,
    pub relative: bool,
    /// An As served result (`<model>+served`).
    pub served: bool,
    /// Its serving rules changed since the run.
    pub stale_rules: bool,
    pub low_confidence: Option<String>,
    /// Detection requests per minute the service answered while it ran.
    pub live_load: Option<f64>,
    /// The GPU's video-decode load while it ran (Windows), percent.
    pub video_decode: Option<f64>,
    /// The pick is not informative (flat curve).
    pub flat: bool,
}

/// A row's target, when the objective has one.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Target {
    pub value: f64,
    pub met: bool,
    /// The bound the target is judged on, of the reported counts (FA/100 in per 100 frames).
    pub bound: Option<f64>,
}

/// One scene of a row.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneRow {
    pub scene: String,
    pub frames: usize,
    pub objects: usize,
    pub metric: Option<f64>,
    pub recall: Option<f64>,
    pub fa100: Option<f64>,
    /// Fewer than [`MIN_OBJECTS`] objects: shown greyed.
    pub few_objects: bool,
}

/// One class of a row.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ClassRow {
    pub class: String,
    pub objects: usize,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub f2: Option<f64>,
    pub ap50: Option<f64>,
    /// Frames whose set labels the class and that have no box of it.
    pub frames_without: usize,
    /// False alerts of the class per 100 of those frames.
    pub fa100: Option<f64>,
}

/// One camera of a row (Your cameras).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CameraRow {
    pub camera: String,
    pub frames: usize,
    pub objects: usize,
    pub recall: Option<f64>,
    pub fa100: Option<f64>,
    /// The scene with the lowest recall (with objects).
    pub worst_scene: Option<String>,
}

/// A combo's in-sample figures at one confidence on every frame of the view (Tune's "now ->
/// new": the saved confidence against the suggested one, on the same frames).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AtPoint {
    /// The grid value the figures are at.
    pub threshold: f32,
    /// The tuning objective's value ([`super::pick::value`]).
    pub value: Option<f64>,
    pub recall: Option<f64>,
    pub precision: Option<f64>,
    pub fa100: Option<f64>,
}

/// [`AtPoint`] of `a` at the grid value nearest `t` (None off the grid's range).
fn at_point(a: &super::assess::Assessment, t: f32) -> Option<AtPoint> {
    let g = grid();
    let k = g
        .iter()
        .enumerate()
        .min_by(|x, y| (x.1 - t).abs().total_cmp(&(y.1 - t).abs()))
        .filter(|(_, v)| (*v - t).abs() <= 0.006)
        .map(|(k, _)| k)?;
    let mut at = super::tally::At::default();
    for img in &a.tallies {
        at.add_image(img, k, 1);
    }
    Some(AtPoint {
        threshold: *g.get(k)?,
        value: value(a.objective, &at),
        recall: at.recall(),
        precision: at.precision(),
        fa100: at.fa100(),
    })
}

/// One combo.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Row {
    pub model: String,
    pub device: String,
    pub device_label: String,
    pub is_default: bool,
    /// The goal metric (out-of-fold for a threshold goal) and its 95% interval.
    pub metric: Option<Estimate>,
    pub position: usize,
    pub rank: usize,
    pub block: Block,
    /// Its rank group's leader (`model on device`), when not itself.
    pub leader: Option<String>,
    pub vs_leader: Option<Difference>,
    /// Its paired difference from the best row (the first of the `ok` block), for the rows of
    /// that block but the best itself: what the headline's "not clearly different" reads. None
    /// in every row where none is the best ([`none_scores`]).
    pub vs_best: Option<Difference>,
    pub recall: Option<f64>,
    pub precision: Option<f64>,
    pub f1: Option<f64>,
    pub f2: Option<f64>,
    pub f05: Option<f64>,
    pub fa100: Option<f64>,
    pub tpr: Option<f64>,
    pub fpr: Option<f64>,
    pub ap50: Option<f64>,
    pub ap50_95: Option<f64>,
    pub roc_auc: Option<f64>,
    pub grade: Option<String>,
    pub grade_points: Option<f64>,
    /// The suggested confidence (the pick on every frame).
    pub confidence: Option<f32>,
    pub plateau: Option<[f32; 2]>,
    pub pick_informative: bool,
    pub target: Option<Target>,
    /// The confidence the config gives this combo now.
    pub served_threshold: Option<f32>,
    /// In-sample figures at the confidence saved now and at the suggested one.
    pub at_saved: Option<AtPoint>,
    pub at_suggested: Option<AtPoint>,
    /// Cross-validation folds (0 or 1: none).
    pub folds: usize,
    /// See [`super::assess::Assessment::partly_in_sample`].
    pub partly_in_sample: bool,
    pub speed: Speed,
    /// The CPU agreement verdict (`match`, `minor`, ..., `not_checked`).
    pub agreement: Option<String>,
    pub flags: Flags,
    pub scenes: Vec<SceneRow>,
    pub classes: Vec<ClassRow>,
    pub cameras: Vec<CameraRow>,
}

/// The view.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CompareView {
    pub goal: GoalView,
    pub sets: Vec<SetOption>,
    pub set: Option<SetInfo>,
    /// One or two sentences ([`headline`]).
    pub headline: String,
    /// The headline's facts (None when no row is the best, because none meets the goal or none
    /// scores: `headline` says why).
    pub headline_parts: Option<HeadlineParts>,
    /// Best first.
    pub rows: Vec<Row>,
    pub missing: Vec<Missing>,
    /// Shown under the table.
    pub notes: Vec<String>,
    pub elapsed_ms: f64,
}

/// The p-th nearest-rank percentile of `v`.
fn pct_of(v: &[f64], p: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    Some(crate::benchmark::percentile(&s, p))
}

/// The frames of one combo on `set`, counted classes only, and per frame its image.
fn frames_of<'a>(
    set: &CompareSet<'a>,
    map: &ClassMap,
    c: &Combo<'_>,
    classes: &[String],
) -> (Frames, Vec<&'a ImageInfo>) {
    let index = score::index_of(c.stored);
    let mut frames = Frames::default();
    let mut infos = Vec::new();
    for img in &set.images {
        let Some(&k) = index.get(&(img.set.id.as_str(), img.info.file.as_str())) else {
            continue;
        };
        let eval = score::eval_of(img, map, c.stored, k);
        frames.push(&img.set.id, img.info, eval, classes);
        infos.push(img.info);
    }
    (frames, infos)
}

/// The one-at-a-time request times (ms) of `per_image` on the frames `frames` names (set id,
/// file), in their order: the basis of a set's p50 / p95 / p99 and of the grade's speed
/// wherever a grade is shown (Compare, Tune, the history's goal metric).
pub(crate) fn times_on<'a>(
    per_image: &[crate::benchmark::ImageRun],
    frames: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Vec<f64> {
    let by: HashMap<(&str, &str), f64> = per_image
        .iter()
        .map(|i| ((i.set.as_str(), i.file.as_str()), i.total_ms))
        .collect();
    frames
        .into_iter()
        .filter_map(|k| by.get(&k).copied())
        .filter(|t| t.is_finite())
        .collect()
}

/// The p50 of [`times_on`]: the grade's speed on those frames.
pub(crate) fn p50_on<'a>(
    per_image: &[crate::benchmark::ImageRun],
    frames: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Option<f64> {
    pct_of(&times_on(per_image, frames), 50.0)
}

fn speed_of(set: &CompareSet<'_>, c: &Combo<'_>) -> Speed {
    let times = times_on(
        &c.run.per_image,
        set.images
            .iter()
            .map(|i| (i.set.id.as_str(), i.info.file.as_str())),
    );
    let st = &c.run.stages_ms;
    let burst = c.run.burst.as_ref().map(BurstSpeed::of);
    Speed {
        p50_ms: pct_of(&times, 50.0),
        p95_ms: pct_of(&times, 95.0),
        p99_ms: pct_of(&times, 99.0),
        frames: times.len(),
        decode_ms: st.decode.p50,
        preprocess_ms: st.preprocess.p50,
        infer_ms: st.infer.p50,
        postprocess_ms: st.postprocess.p50,
        burst_p95_ms: burst.as_ref().and_then(|b| b.p95_ms),
        burst,
        first_load: FirstLoad {
            compile_ms: c.run.compile_ms,
            warmup_ms: c.run.warmup_ms,
            cache: c.run.cache.clone(),
        },
    }
}

/// The scene breakdown of an assessment.
fn scene_rows(
    a: &super::assess::Assessment,
    f: &Frames,
    infos: &[&ImageInfo],
    goal: &Goal,
) -> Vec<SceneRow> {
    SCENES
        .iter()
        .filter_map(|scene| {
            let keep: Vec<usize> = infos
                .iter()
                .enumerate()
                .filter(|(_, i)| in_split(&i.tags, i.scene, scene))
                .map(|(k, _)| k)
                .collect();
            if keep.is_empty() {
                return None;
            }
            let at = a.pooled_where(|i| keep.binary_search(&i).is_ok());
            let metric = match goal.optimize_for {
                Optimize::Threshold(o) => value(o, &at),
                rank_only => rank_only_of(a, f, &keep, rank_only),
            };
            Some(SceneRow {
                scene: (*scene).to_string(),
                frames: keep.len(),
                objects: at.objects(),
                metric,
                recall: at.recall(),
                fa100: at.fa100(),
                few_objects: at.objects() < MIN_OBJECTS,
            })
        })
        .collect()
}

/// A rank-only metric over the images `keep` of an assessment, without an interval: AP50,
/// AP50-95 or the frame ROC AUC; a grade goal's scene cell shows the scene's AP50 (a grade per
/// scene would mix the set's speed into it).
fn rank_only_of(
    a: &super::assess::Assessment,
    f: &Frames,
    keep: &[usize],
    optimize: Optimize,
) -> Option<f64> {
    let images: Vec<EvalImage> = keep
        .iter()
        .filter_map(|&i| f.images.get(i).cloned())
        .collect();
    let groups = Groups::new(
        keep.iter()
            .map(|&i| f.groups.get(i).map_or("", String::as_str)),
    );
    match optimize {
        Optimize::RocAuc => {
            let sweep: Vec<_> = keep
                .iter()
                .filter_map(|&i| a.sweep.get(i).cloned())
                .collect();
            AucData::new(&sweep, &groups).auc(None)
        }
        Optimize::Ap5095 => ApData::new(&images, &groups, &a.ap.classes, true).ap50_95(None),
        _ => ApData::new(&images, &groups, &a.ap.classes, false).ap50(None),
    }
}

/// The per-class breakdown at the reported picks.
fn class_rows(a: &super::assess::Assessment, f: &Frames, classes: &[String]) -> Vec<ClassRow> {
    classes
        .iter()
        .map(|c| {
            let mut counts = crate::benchmark::metrics::Counts::default();
            let (mut without, mut alerts) = (0usize, 0usize);
            for (i, sw) in a.sweep.iter().enumerate() {
                let Some(t) = a.threshold_of(i) else { continue };
                counts.add(sweep_counts(&[sw], SweepScope::Class(c), t));
                let labels = f.frame_classes.get(i).is_some_and(|fc| fc.contains(c));
                let has_box = sw.gt.iter().any(|(l, _)| l == c) || sw.ignored.contains(c);
                if labels && !has_box {
                    without += 1;
                    alerts += usize::from(
                        sw.preds
                            .iter()
                            .any(|p| p.class == *c && !p.tp && p.after < t && p.confidence >= t),
                    );
                }
            }
            ClassRow {
                class: c.clone(),
                objects: counts.tp + counts.fn_,
                precision: counts.precision(),
                recall: counts.recall(),
                f2: counts.f_beta(2.0),
                ap50: a.ap.class_ap50(c),
                frames_without: without,
                fa100: (without > 0).then(|| 100.0 * alerts as f64 / without as f64),
            }
        })
        .collect()
}

/// The per-camera breakdown (Your cameras: `camera:` tags).
fn camera_rows(a: &super::assess::Assessment, infos: &[&ImageInfo]) -> Vec<CameraRow> {
    let camera = |i: usize| {
        infos
            .get(i)
            .and_then(|f| f.tags.iter().find_map(|x| x.strip_prefix("camera:")))
    };
    let mut names: Vec<&str> = (0..infos.len()).filter_map(camera).collect();
    names.sort_unstable();
    names.dedup();
    let mut rows: Vec<CameraRow> = names
        .iter()
        .map(|name| {
            let mine = |i: usize| camera(i) == Some(*name);
            let at = a.pooled_where(mine);
            let worst = SCENES
                .iter()
                .filter_map(|s| {
                    let sa = a.pooled_where(|i| {
                        mine(i) && infos.get(i).is_some_and(|f| in_split(&f.tags, f.scene, s))
                    });
                    Some((*s, sa.recall()?, sa.objects()))
                })
                .min_by(|x, y| x.1.total_cmp(&y.1).then(y.2.cmp(&x.2)))
                .map(|(s, _, _)| s.to_string());
            CameraRow {
                camera: (*name).to_string(),
                frames: (0..infos.len()).filter(|&i| mine(i)).count(),
                objects: at.objects(),
                recall: at.recall(),
                fa100: at.fa100(),
                worst_scene: worst,
            }
        })
        .collect();
    // Worst first: the lowest recall, then the most false alerts.
    rows.sort_by(|x, y| {
        x.recall
            .unwrap_or(2.0)
            .total_cmp(&y.recall.unwrap_or(2.0))
            .then(y.fa100.unwrap_or(0.0).total_cmp(&x.fa100.unwrap_or(0.0)))
    });
    rows
}

/// The compare sets that have combos, and the one to show.
pub(crate) fn sets_with_combos<'a>(inputs: &Inputs<'a>) -> Vec<(CompareSet<'a>, ComboSet<'a>)> {
    compare_sets(inputs.results)
        .into_iter()
        .filter_map(|s| {
            let c = combos_on(&s, inputs)?;
            Some((s, c))
        })
        .collect()
}

/// The id of the default set among `sets` ([`default_set`]).
pub(crate) fn default_id(sets: &[(CompareSet<'_>, ComboSet<'_>)]) -> Option<String> {
    let candidates: Vec<_> = sets.iter().map(|(_, c)| c.candidate.clone()).collect();
    default_set(&candidates).map(str::to_string)
}

/// How the figures of `rows` were counted ([`super::assess`]), and what the ± and a shared rank say:
/// the note under the page's table and the command line's. None when no row has a figure. For a goal that
/// needs no threshold it speaks of the figures that do. `unit`: what the folds are made of
/// ([`SetInfo::group_unit`]).
pub(crate) fn counted_note(goal: &GoalView, rows: &[Row], unit: &str) -> Option<String> {
    let folds: Vec<usize> = rows
        .iter()
        .filter(|r| r.metric.is_some())
        .map(|r| r.folds)
        .collect();
    if folds.is_empty() {
        return None;
    }
    let what = if goal.rank_only {
        "Recall, precision and false alerts"
    } else {
        "Figures"
    };
    let validated = format!(
        "are cross-validated over {unit}: the threshold is picked on the other folds and counted on \
         each fold"
    );
    let how = match (folds.iter().any(|&k| k > 0), folds.contains(&0)) {
        (true, false) => validated,
        (true, true) => format!(
            "{validated}. In the rows with too little data for that they are counted on the frames \
             the threshold was picked on, which flatters them"
        ),
        (false, _) => {
            "are not cross-validated (too little data): they are counted on the frames the \
                       threshold was picked on, which flatters them"
                .to_string()
        }
    };
    Some(format!(
        "{what} {how}. \u{b1} is the 95% interval of a cluster bootstrap. Rows sharing a rank are not \
         clearly different, or cannot be told apart (no \u{b1})."
    ))
}

/// The Compare view (see the module docs).
pub fn build(inputs: &Inputs<'_>, req: Request<'_>) -> CompareView {
    let started = std::time::Instant::now();
    let goal = req.goal;
    let all = sets_with_combos(inputs);
    let options: Vec<SetOption> = all
        .iter()
        .map(|(_, c)| SetOption {
            id: c.fair.id.clone(),
            title: c.fair.title.clone(),
            frames: c.fair.images.len(),
            combos: c.combos.len(),
        })
        .collect();
    let wanted = req.set.map(str::to_string).or_else(|| default_id(&all));
    let mut view = CompareView {
        goal: GoalView::of(goal),
        sets: options,
        set: None,
        headline: String::new(),
        headline_parts: None,
        rows: Vec::new(),
        missing: Vec::new(),
        notes: Vec::new(),
        elapsed_ms: 0.0,
    };
    let Some((_, combo_set)) = all
        .iter()
        .find(|(_, c)| Some(c.fair.id.as_str()) == wanted.as_deref())
    else {
        view.headline = match &wanted {
            Some(id) if req.set.is_some() => {
                format!("No combo was scored on the set {id}: run a benchmark on it first.")
            }
            _ => "Nothing to compare yet: run a benchmark on labelled images first.".to_string(),
        };
        view.elapsed_ms = started.elapsed().as_secs_f64() * 1e3;
        return view;
    };
    let scene = req.scene.filter(|s| SCENES.contains(s));
    let fair = &combo_set.fair;
    let set = CompareSet {
        images: fair
            .images
            .iter()
            .filter(|i| scene.is_none_or(|s| in_split(&i.info.tags, i.info.scene, s)))
            .copied()
            .collect(),
        ..fair.clone()
    };
    // The classes every combo is scored on, limited to the goal's.
    let lists: Vec<Vec<String>> = combo_set
        .combos
        .iter()
        .map(|c| score::folded_classes(c.stored))
        .collect();
    let common = score::common_classes(&lists);
    let named: Vec<String> = goal
        .classes
        .iter()
        .map(|c| score::fold(&crate::benchmark::metrics::canonical_label(c)).to_string())
        .collect();
    let classes: Vec<String> = if named.is_empty() {
        common.clone()
    } else {
        common
            .iter()
            .filter(|c| named.contains(c))
            .cloned()
            .collect()
    };
    let mut ignored: Vec<String> = goal
        .classes
        .iter()
        .zip(&named)
        .filter(|(_, n)| !common.contains(n))
        .map(|(c, _)| c.clone())
        .collect();
    ignored.dedup();
    let map = ClassMap::for_model(&common);
    let default_key = inputs.default_model.map(normalize_name);
    let mut rows = Vec::new();
    let mut assessed = Vec::new();
    let mut first_frames: Option<(usize, usize, usize, &'static str)> = None;
    let mut too_few = None;
    for c in &combo_set.combos {
        let (f, infos) = frames_of(&set, &map, c, &classes);
        let speed = speed_of(&set, c);
        let a = assess(f.input(
            &classes,
            goal,
            speed.p50_ms,
            req.weights,
            combo_set.relative,
        ));
        if first_frames.is_none() {
            first_frames = Some((a.objects, a.pooled.empty, a.groups.len(), f.group_unit()));
            // The same for every combo: the frames and labels are.
            too_few = a.too_few;
        }
        let now = inputs
            .now
            .get(&crate::benchmark::combos::owner_key(inputs, &c.m.model));
        let too_slow_why = too_slow(&speed, goal.speed_budget_ms);
        let tgt = target(a.objective).map(|t| Target {
            value: t,
            met: a.met() == Some(true),
            bound: bound(a.objective, &a.pooled),
        });
        let unmet = tgt.as_ref().is_some_and(|t| !t.met);
        let g = grid();
        let plateau = a
            .suggested
            .and_then(|p| Some([*g.get(p.first)?, *g.get(p.last)?]));
        let label =
            c.m.devices
                .iter()
                .find(|d| d.device == c.device)
                .map(|d| d.label.clone())
                .unwrap_or_default();
        let p = &a.pooled;
        let served_threshold = now.map(|n| n.threshold_for(c.device));
        rows.push(Row {
            model: c.m.model.clone(),
            device: c.device.to_string(),
            device_label: label,
            is_default: default_key.as_deref() == Some(normalize_name(&c.m.model).as_str()),
            metric: a.metric,
            position: 0,
            rank: 0,
            block: Block::Ok,
            leader: None,
            vs_leader: None,
            vs_best: None,
            recall: p.recall(),
            precision: p.precision(),
            f1: p.f_beta(1.0),
            f2: p.f_beta(2.0),
            f05: p.f_beta(0.5),
            fa100: p.fa100(),
            tpr: p.tpr(),
            fpr: p.fpr(),
            ap50: a.ap50,
            ap50_95: a.ap50_95,
            roc_auc: a.roc_auc,
            grade: a.grade.map(|g| g.overall.letter().to_string()),
            grade_points: a.grade.map(|g| g.overall_points),
            confidence: a.suggested_threshold(),
            plateau,
            pick_informative: a.pick_informative(),
            target: tgt,
            served_threshold,
            at_saved: served_threshold.and_then(|t| at_point(&a, t)),
            at_suggested: a.suggested_threshold().and_then(|t| at_point(&a, t)),
            folds: if a.in_sample { 0 } else { a.cv.k },
            partly_in_sample: a.partly_in_sample(),
            agreement: c
                .run
                .agreement
                .as_ref()
                .and_then(|x| serde_json::to_value(x.verdict).ok())
                .and_then(|v| v.as_str().map(str::to_string)),
            flags: Flags {
                too_slow: too_slow_why.is_some(),
                too_slow_why,
                unmet,
                trained_here: c.excluded,
                trained_on_share: c.share,
                unknown_seen: c.unknown_seen.map(str::to_string),
                relative: combo_set.relative,
                served: crate::benchmark::variant::is_served(&c.m.model),
                stale_rules: c.m.stale_rules == Some(true),
                low_confidence: a.low_confidence.clone(),
                live_load: c.run.live_requests_per_min,
                video_decode: c.run.video_decode_pct.as_ref().map(|v| v.mean),
                flat: !a.pick_informative(),
            },
            scenes: scene_rows(&a, &f, &infos, goal),
            classes: class_rows(&a, &f, &classes),
            cameras: if set.id == crate::benchmark::cameras::ID {
                camera_rows(&a, &infos)
            } else {
                Vec::new()
            },
            speed,
        });
        assessed.push(a);
    }
    let rankable: Vec<Rankable<'_>> = rows
        .iter()
        .zip(&assessed)
        .map(|(r, a)| Rankable {
            metric: r.metric.map(|m| m.value),
            resampled: &a.resampled,
            too_slow: r.flags.too_slow,
            unmet: r.flags.unmet,
            unfair: r.flags.trained_here,
            p95_ms: r.speed.p95_ms,
        })
        .collect();
    let (order, places) = rank(&rankable);
    let name = |i: usize| {
        rows.get(i)
            .map(|r| format!("{} on {}", r.model, r.device))
            .unwrap_or_default()
    };
    let leaders: Vec<Option<String>> = places
        .iter()
        .enumerate()
        .map(|(i, p): (usize, &Place)| (p.leader != i).then(|| name(p.leader)))
        .collect();
    for ((r, p), l) in rows.iter_mut().zip(&places).zip(leaders) {
        r.position = p.position;
        r.rank = p.rank;
        r.block = p.block;
        r.vs_leader = p.vs_leader;
        r.vs_best = p.vs_best;
        r.leader = l;
    }
    let mut by_index: Vec<Option<Row>> = rows.into_iter().map(Some).collect();
    view.rows = order
        .iter()
        .filter_map(|&i| by_index.get_mut(i).and_then(Option::take))
        .collect();
    if none_scores(&view.rows, goal).is_some() {
        for r in &mut view.rows {
            r.vs_best = None;
        }
    }
    let (objects, empty, groups, group_unit) = first_frames.unwrap_or_default();
    let no_objects = objects == 0 && !classes.is_empty();
    view.headline = headline(&view.rows, goal, too_few, no_objects);
    view.headline_parts = headline_parts(&view.rows, goal, too_few);
    if !classes.is_empty() && view.rows.iter().all(|r| r.metric.is_none()) {
        let why = if no_objects && !view.rows.is_empty() {
            ": no labelled object of the counted classes"
        } else {
            ""
        };
        view.notes.push(format!(
            "No combo has a figure for {} on these frames{why}.",
            goal.optimize_for.short()
        ));
    }
    view.notes.extend(classes_note(&classes, !named.is_empty()));
    if goal.optimize_for.rank_only() {
        view.notes.push(format!(
            "{} needs no threshold; each row's threshold is picked for {}.",
            goal.optimize_for.short(),
            objective_short(goal.tune_for)
        ));
    }
    if let Some(note) = counted_note(&view.goal, &view.rows, group_unit) {
        view.notes.push(note);
    }
    if view.rows.iter().any(|r| !r.pick_informative) {
        view.notes.push(FLAT_NOTE.to_string());
    }
    view.set = Some(SetInfo {
        id: set.id.clone(),
        title: set.title.clone(),
        what: set.role.what().to_string(),
        unit: set.role.unit().to_string(),
        frames: set.images.len(),
        frames_left_out: combo_set.frames_left_out,
        left_out_by: combo_set.left_out_by.clone(),
        scene: scene.map(str::to_string),
        scenes: SCENES
            .iter()
            .map(|s| SceneCount {
                scene: (*s).to_string(),
                frames: fair
                    .images
                    .iter()
                    .filter(|i| in_split(&i.info.tags, i.info.scene, s))
                    .count(),
            })
            .filter(|c| c.frames > 0)
            .collect(),
        objects,
        empty_frames: empty,
        relative: combo_set.relative,
        reference: combo_set.reference.clone(),
        classes,
        scored_classes: common,
        ignored_classes: ignored,
        groups,
        run: RunHint {
            datasets: fair.datasets.iter().map(|d| d.id.clone()).collect(),
            max_images: fair
                .datasets
                .iter()
                .map(|d| d.images.len())
                .max()
                .unwrap_or(0),
        },
        group_unit: group_unit.to_string(),
    });
    view.missing = combo_set.missing.clone();
    view.elapsed_ms = started.elapsed().as_secs_f64() * 1e3;
    view
}

/// Which classes Compare counts and why these ("Counted: person, vehicle: the classes every model
/// here has."); `limited`: the goal names classes. None when none is counted.
pub(crate) fn classes_note(classes: &[String], limited: bool) -> Option<String> {
    if classes.is_empty() {
        return None;
    }
    let limit = if limited {
        ", limited to the goal's"
    } else {
        ""
    };
    let vehicle = if classes.iter().any(|c| c == "vehicle") {
        " Car, truck and bus count as one vehicle."
    } else {
        ""
    };
    Some(format!(
        "Counted: {}: the classes every model here has{limit}.{vehicle}",
        classes.join(", ")
    ))
}

/// One combo of the headline with its goal metric.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HeadlineCombo {
    pub model: String,
    pub device: String,
    pub value: Option<f64>,
}

impl HeadlineCombo {
    fn of(r: &Row) -> Self {
        Self {
            model: r.model.clone(),
            device: r.device.clone(),
            value: r.metric.as_ref().map(|m| m.value),
        }
    }
}

/// The facts of [`headline`], for the page to word its ties its own way: the best ok row, exactly
/// the ok rows the sentence calls not clearly different ([`ties_of`]), the goal metric's range over
/// them, and the device they all run on when they share one.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HeadlineParts {
    pub best: HeadlineCombo,
    /// Empty also when too few camera days tell the best from the other ok rows.
    pub ties: Vec<HeadlineCombo>,
    /// The goal metric's short name ("F2").
    pub metric: String,
    /// The goal has a speed budget, which the best and its ties keep. The sentence says so only
    /// without `among`, which names the budget itself where it leaves rows out.
    pub within_budget: bool,
    /// Whom the best is the best of, for the sentence (" of the combos that are not too slow"):
    /// what keeps the other rows out of the `ok` block. Empty when every row is in it.
    pub among: String,
    /// Other ok rows exist and every one is clearly below the best.
    pub others_worse: bool,
    /// The sentence after the headline when some rows had a burst test and others not (they are
    /// judged by different rules), with its leading space.
    pub not_burst_tested: Option<String>,
    pub low_confidence: bool,
    /// The lowest and highest goal metric of the best and its ties (None without values).
    pub range: Option<[f64; 2]>,
    /// The device of the best and every tie, when they share one.
    pub same_device: Option<String>,
}

/// The ok rows after the best whose paired difference from it is not clearly below 0, whatever
/// rank group a row landed in: the headline's "not clearly different" ones (S4).
fn ties_of(rows: &[Row]) -> impl Iterator<Item = &Row> {
    rows.iter()
        .skip(1)
        .filter(|r| r.block == Block::Ok && !r.vs_best.is_some_and(|d| d.clearly_below()))
}

/// The ok rows (best first: the first rows).
fn ok_rows(rows: &[Row]) -> usize {
    rows.iter().filter(|r| r.block == Block::Ok).count()
}

/// The rows that are too slow because they refused too many burst requests.
fn refused_rows(rows: &[Row]) -> usize {
    rows.iter()
        .filter(|r| r.block == Block::TooSlow)
        .filter_map(|r| r.speed.burst.as_ref()?.refused_too_many())
        .count()
}

/// Why none of the ok rows is the best although they meet the goal: none scores above what a model
/// gets that finds nothing ([`AccuracyMetric::above_nothing`]), so there is nothing to be best at,
/// and their order says nothing. The words come after "No combo" (None: the first ok row is the
/// best, or no row is ok).
///
/// That is 0 for every goal but one. An F-score, AP50, AP50-95, precision, recall or the alert rate
/// of frames with an object is 0 when nothing is found, and Youden's J is 0 (or below) when the
/// alerts are as frequent on empty frames. The ROC AUC is 0.5 then. A Grade counts speed too, so
/// above 0 it can be the speed's alone: where no combo has an AP50 above 0 the fastest one would be
/// called the best at finding nothing (as without a labelled object, [`super::assess`]). Where one
/// does find something, its Grade is what the goal asks for, the speed in it included.
fn none_scores(rows: &[Row], goal: &Goal) -> Option<String> {
    let scale = match goal.optimize_for {
        Optimize::RocAuc => AccuracyMetric::RocAuc,
        _ => AccuracyMetric::Ap50,
    };
    let above = |v: Option<f64>| v.is_some_and(|v| scale.above_nothing(v));
    let mut ok = rows.iter().filter(|r| r.block == Block::Ok).peekable();
    ok.peek()?;
    let grade = goal.optimize_for == Optimize::Grade;
    if grade && !ok.clone().any(|r| above(r.ap50)) {
        return Some("scores above 0.00 for AP50 on these frames, so none is the best".to_string());
    }
    if ok.any(|r| above(r.metric.map(|m| m.value))) {
        return None;
    }
    Some(match goal.optimize_for {
        Optimize::Grade => "has a Grade above F on these frames, so none is the best".to_string(),
        Optimize::RocAuc => "does better than guessing on these frames (a ROC AUC above 0.50), so \
                             none is the best"
            .to_string(),
        other => format!(
            "scores above 0.00 for {} on these frames, so none is the best",
            other.short()
        ),
    })
}

/// [`HeadlineParts::not_burst_tested`] of `rows`. It names the best one: its idle time was
/// compared with the others' time under load.
fn not_burst_tested(rows: &[Row], goal: &Goal) -> Option<String> {
    let tested = |r: &Row| r.speed.burst_tested();
    let (n, of) = (rows.iter().filter(|r| !tested(r)).count(), rows.len());
    let best = rows
        .first()
        .is_some_and(|r| r.block == Block::Ok && !tested(r))
        && none_scores(rows, goal).is_none();
    let (were, which) = match (n, best) {
        (1, true) => ("was", ": the best one"),
        (1, false) => ("was", ""),
        (_, true) => ("were", ", the best one among them"),
        (_, false) => ("were", ""),
    };
    (n > 0 && n < of).then(|| {
        format!(
            " {n} of {of} combos {were} not burst-tested (timed one image at a time only){which}."
        )
    })
}

/// [`HeadlineParts::among`] of `rows`. "Within budget" only when time alone keeps rows out: the
/// answered requests of one that refused too many may well be within it.
fn among(rows: &[Row], goal: &Goal) -> String {
    let speed = if goal.speed_budget_ms.is_some() && refused_rows(rows) == 0 {
        "are within budget"
    } else {
        "are not too slow"
    };
    let what: Vec<&str> = [
        (Block::TooSlow, speed),
        (Block::Unmet, "meet the target"),
        (Block::Unfair, "can be judged fairly"),
    ]
    .into_iter()
    .filter(|(b, _)| rows.iter().any(|r| r.block == *b))
    .map(|(_, text)| text)
    .collect();
    match what.split_last() {
        None => String::new(),
        Some((last, [])) => format!(" of the combos that {last}"),
        Some((last, before)) => {
            format!(" of the combos that {} and {last}", before.join(", "))
        }
    }
}

/// [`HeadlineParts`] of `rows` (best first); None when the first row does not meet the goal, or no
/// row that does scores above a model that finds nothing ([`none_scores`]).
/// `too_few`: [`super::assess::Assessment::too_few`] of their frames.
pub fn headline_parts(rows: &[Row], goal: &Goal, too_few: Option<TooFew>) -> Option<HeadlineParts> {
    let best = rows.first().filter(|r| r.block == Block::Ok)?;
    if none_scores(rows, goal).is_some() {
        return None;
    }
    let ties: Vec<&Row> = if too_few.is_some() {
        Vec::new()
    } else {
        ties_of(rows).collect()
    };
    let values: Vec<f64> = std::iter::once(best)
        .chain(ties.iter().copied())
        .filter_map(|r| r.metric.as_ref().map(|m| m.value))
        .collect();
    let range = values
        .iter()
        .copied()
        .reduce(f64::min)
        .zip(values.iter().copied().reduce(f64::max))
        .map(|(lo, hi)| [lo, hi]);
    let same_device = ties
        .iter()
        .all(|r| r.device == best.device)
        .then(|| best.device.clone());
    Some(HeadlineParts {
        best: HeadlineCombo::of(best),
        ties: ties.iter().map(|r| HeadlineCombo::of(r)).collect(),
        metric: goal.optimize_for.short(),
        within_budget: goal.speed_budget_ms.is_some(),
        among: among(rows, goal),
        others_worse: ties.is_empty() && ok_rows(rows) > 1 && too_few.is_none(),
        not_burst_tested: not_burst_tested(rows, goal),
        low_confidence: best.flags.low_confidence.is_some(),
        range,
        same_device,
    })
}

/// The best combo and the ok rows not clearly different from it ([`Row::vs_best`]), or that too
/// few camera days tell them apart, or that none is the best ([`none_scores`]), or why nothing
/// meets the goal; then, when only some rows had a burst test, a second sentence saying so. The CLI
/// prints it and the page shows it, but for one with ties, which the page words from
/// [`HeadlineParts`] (`BenchCore.headlineText`: twin).
/// `too_few`: see [`headline_parts`]; `no_objects`: the counted classes have no labelled object on
/// these frames.
pub fn headline(rows: &[Row], goal: &Goal, too_few: Option<TooFew>, no_objects: bool) -> String {
    let first = match (headline_parts(rows, goal, too_few), none_scores(rows, goal)) {
        (Some(p), _) => best_sentence(&p, too_few, ok_rows(rows) > 1),
        (None, Some(why)) => {
            let whom = match among(rows, goal) {
                all if all.is_empty() => "No combo".to_string(),
                some => format!("None{some}"),
            };
            let low = rows
                .first()
                .is_some_and(|r| r.flags.low_confidence.is_some());
            format!("{whom} {why}{}.", low_text(low, too_few))
        }
        (None, None) => nothing_sentence(rows, goal, no_objects),
    };
    first + &not_burst_tested(rows, goal).unwrap_or_default()
}

/// The end of a sentence on figures of `low` confidence; `too_few`: what it has not named yet.
fn low_text(low: bool, too_few: Option<TooFew>) -> String {
    match too_few {
        _ if !low => String::new(),
        Some(few) => format!(" (low confidence: too few {})", few.text()),
        None => " (low confidence)".to_string(),
    }
}

/// The first sentence of [`headline`] with a best row; `others`: it is not the only ok one.
fn best_sentence(p: &HeadlineParts, too_few: Option<TooFew>, others: bool) -> String {
    let so_far = if too_few.is_some() && others {
        " so far"
    } else {
        ""
    };
    let whom = if p.among.is_empty() && p.within_budget {
        " within budget"
    } else {
        &p.among
    };
    let ties: Vec<String> = p
        .ties
        .iter()
        .map(|c| format!("{} on {}", c.model, c.device))
        .collect();
    let rest = match (too_few, ties.as_slice()) {
        (Some(few), _) if others => {
            format!("; too few {} to tell it from the others", few.text())
        }
        (_, [tie]) => format!("; {tie} is not clearly different"),
        (_, [_, ..]) => format!("; {} are not clearly different", ties.join(", ")),
        _ if !p.others_worse => String::new(),
        _ if p.among.is_empty() => "; every other combo is clearly worse".to_string(),
        _ => "; every other one of them is clearly worse".to_string(),
    };
    let low = low_text(p.low_confidence, too_few.filter(|_| !others));
    format!(
        "{} on {} has the best {}{so_far}{whom}{rest}{low}.",
        p.best.model, p.best.device, p.metric
    )
}

/// The first sentence of [`headline`] when no row meets the goal: how many rows each reason keeps
/// out. By block, so a row counts once.
fn nothing_sentence(rows: &[Row], goal: &Goal, no_objects: bool) -> String {
    if rows.is_empty() {
        return "No combo is scored on these frames.".to_string();
    }
    let of = |b: Block| rows.iter().filter(|r| r.block == b).count();
    let (unmet, unfair, refused) = (of(Block::Unmet), of(Block::Unfair), refused_rows(rows));
    let slow = of(Block::TooSlow) - refused;
    let why = if unfair == rows.len() && no_objects {
        "no labelled object of the counted classes on these frames".to_string()
    } else if unfair == rows.len() {
        "none can be judged fairly on these frames".to_string()
    } else {
        let misses = if unmet == 1 { "misses" } else { "miss" };
        let is = if slow == 1 { "is" } else { "are" };
        [
            (unmet, format!("{misses} the target on its 95% bound")),
            (refused, "refused over 5% of the burst requests".to_string()),
            (slow, format!("{is} over the speed budget")),
            (
                unfair,
                "cannot be judged fairly on these frames".to_string(),
            ),
        ]
        .iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, text)| format!("{n} {text}"))
        .collect::<Vec<_>>()
        .join(", ")
    };
    format!("Nothing meets the goal ({}): {why}.", goal.describe())
}
