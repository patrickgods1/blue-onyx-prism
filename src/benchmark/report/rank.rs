//! The rows of the cross-model ranking ([`RankRow`]): a model on a device with its grades, their
//! order ([`ranked`]), and the order of the goal's Compare view put over them ([`follow_order`]).

use super::super::grade::{AccuracyMetric, Grade, Grades};
use super::{DeviceResult, ModelResult};
use serde::Serialize;
use std::collections::BTreeMap;

/// One row of the cross-model ranking: a model on its recommended device (or, in
/// [`BenchmarkResults::points`], on any device that ran).
///
/// [`BenchmarkResults::points`]: super::BenchmarkResults::points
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
    /// (and strictly better in one): [`super::super::history::pareto`].
    pub best_tradeoff: bool,
    /// The run the model's result is from.
    pub run_id: Option<String>,
    /// From the newest run of the results.
    pub this_run: bool,
    pub trust: super::super::history::Trust,
    /// Recall / precision at the model's best confidence threshold on this device (the
    /// advice), else at the run's configured threshold.
    pub recall: Option<f64>,
    pub precision: Option<f64>,
    /// The threshold `recall` / `precision` are at.
    pub threshold: Option<f32>,
}

impl RankRow {
    /// The row of device `d` of `m`; None when it has no grades (did not run, fell back).
    pub(super) fn of(
        m: &ModelResult,
        d: &DeviceResult,
        latest: Option<&str>,
    ) -> Option<(Self, Grades)> {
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
                runtime: super::super::history::runtime_of(&d.device).to_string(),
                best_tradeoff: false,
                run_id: m.run_id.clone(),
                this_run: latest.is_some() && m.run_id.as_deref() == latest,
                trust: super::super::history::trust::device_trust(m, d),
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
///
/// [`BenchmarkResults::ranking`]: super::BenchmarkResults::ranking
/// [`BenchmarkResults::points`]: super::BenchmarkResults::points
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

/// What a ranking (`rows` as [`BenchmarkResults::ranking`] orders them, the results `models`) says of
/// its first row: the best one only when the ranked models ran on the same images with the same labels
/// (as far as both recorded them, [`ModelResult::label_prints`]) and trained on none of them; else
/// their figures do not compare, and it says where they do. None is the best where no accuracy score
/// is above that of a model that finds nothing ([`AccuracyMetric::above_nothing`]), nor where none was
/// scored: only the speed is known then.
/// Nor is a first row that finds nothing itself: it leads for its speed.
///
/// [`BenchmarkResults::ranking`]: super::BenchmarkResults::ranking
pub fn best_text(models: &[ModelResult], rows: &[RankRow]) -> String {
    let Some(best) = rows.first() else {
        return String::new();
    };
    let ran: Vec<&ModelResult> = rows
        .iter()
        .filter_map(|r| models.iter().find(|m| m.model == r.model))
        .collect();
    let on = |m: &ModelResult| {
        let mut sets = m.datasets.clone();
        sets.sort();
        (sets, m.images)
    };
    let mut prints: BTreeMap<&str, &str> = BTreeMap::new();
    let relabelled = ran
        .iter()
        .flat_map(|m| &m.label_prints)
        .any(|(set, print)| *prints.entry(set).or_insert(print) != print);
    // A trained model that saw none of the frames ran on them all, like one without a record. Where both
    // have a print of the set, it says more than the counts of the frames left out: `relabelled` asks it.
    let left = |m: &ModelResult| m.left_out.clone().filter(|l| l.frames > 0);
    let printed = |m: &ModelResult| m.label_prints.contains_key(super::super::cameras::ID);
    let same = ran.windows(2).all(|w| match w {
        [a, b] => on(a) == on(b) && (left(a) == left(b) || (printed(a) && printed(b))),
        _ => true,
    });
    let trained = ran.iter().any(|m| {
        m.trained_on_share.is_some_and(|s| s > 0.0)
            || m.left_out.as_ref().is_some_and(|l| l.unknown.is_some())
    });
    let mut scored = rows
        .iter()
        .filter_map(|r| Some((r.metric, r.accuracy_score?)))
        .peekable();
    let Some(&(metric, _)) = scored.peek() else {
        return match rows {
            [_] => format!(
                "{} on {} was not scored for accuracy, only for speed.",
                best.model, best.device
            ),
            _ => "No model here was scored for accuracy, so none is the best: their order is by \
                  speed alone."
                .to_string(),
        };
    };
    if !scored.any(|(metric, score)| metric.above_nothing(score)) {
        // The ROC AUC as the tables beside this print it, in percent.
        return match metric {
            AccuracyMetric::Ap50 => "No model here has an accuracy above 0, so none is the best.",
            AccuracyMetric::RocAuc => {
                "No model here does better than guessing (a ROC AUC above 50.0), so none is the best."
            }
        }
        .to_string();
    }
    if rows.len() > 1 && (!same || relabelled || trained) {
        "These models were scored on different images or labels, or on frames they trained on, so \
         their order here does not say which is best; Compare on the Benchmark page judges them on \
         the same frames."
            .to_string()
    } else if !best
        .accuracy_score
        .is_some_and(|s| best.metric.above_nothing(s))
    {
        // The grade counts the speed too: a fast model that finds nothing can lead it.
        let found = match best.metric {
            AccuracyMetric::Ap50 => "its accuracy is 0",
            AccuracyMetric::RocAuc => "it does no better than guessing",
        };
        format!(
            "{} on {} is first for its speed alone ({found}), so it is not called the best.",
            best.model, best.device
        )
    } else {
        format!("Best: {} on {}.", best.model, best.device)
    }
}

/// Rank `rows` (best first, [`Grades::rank_cmp`]) and mark the best trade-offs among them.
pub(super) fn ranked(mut rows: Vec<(RankRow, Grades)>) -> Vec<RankRow> {
    rows.sort_by(|a, b| Grades::rank_cmp(&a.1, &b.1));
    let marks = super::super::history::pareto(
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
