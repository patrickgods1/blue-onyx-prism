//! The best epoch ([`best_by`]) and the convergence rule ([`convergence_run`]) over the epochs of
//! a run ([`EpochPoint`]), computed as `scripts/train_model.py` computes them (parity-tested).

use super::super::recipe::SelectMetric;
use super::metric;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// One finished epoch's metrics (canonical ids where known, raw keys otherwise).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct EpochPoint {
    pub epoch: u32,
    /// Seconds since training started when the epoch was reported.
    pub elapsed_s: f64,
    pub metrics: BTreeMap<String, f64>,
}

/// The best epoch on the selected metric ([`SelectMetric`]), by default the primary one (`map`,
/// else `map50`, else the lowest `val_loss`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Best {
    pub metric: String,
    pub epoch: u32,
    pub value: f64,
}

/// A best epoch's metric as the status lines name it.
pub(super) fn best_label(id: &str) -> &str {
    match id {
        "map" => "mAP50-95",
        "map50" => "mAP50",
        "map_sup" => "mAP50-95 (\u{2265}20)",
        "map50_sup" => "mAP50 (\u{2265}20)",
        "val_loss" => "val loss",
        other => metric(other).map_or(other, |m| m.short),
    }
}

/// The primary metrics, in order of preference, with "larger is better".
const PRIMARY: [(&str, bool); 3] = [("map", true), ("map50", true), ("val_loss", false)];

/// The best epoch of `history` on `select` (see [`Best`]); the earliest epoch wins a tie.
pub fn best_of(history: &[EpochPoint], select: SelectMetric) -> Option<Best> {
    best_by(history, select.id())
}

/// [`best_of`] by a rule key ([`TrainProgress::rule_key`]: a [`SelectMetric`] id or its
/// supported-class twin `<id>_sup`): `map` is the primary metric's, anything else the highest
/// [`rule_values_by`] value (named by the id it read: `map50_sup` for a `map_sup` no epoch has).
///
/// [`TrainProgress::rule_key`]: super::TrainProgress::rule_key
pub fn best_by(history: &[EpochPoint], key: &str) -> Option<Best> {
    if key != SelectMetric::Map.id() {
        let id = rule_id(history, key);
        let mut best: Option<Best> = None;
        for (epoch, v) in rule_values_by(history, key) {
            let Some(v) = v else { continue };
            if best.as_ref().is_none_or(|b| v > b.value) {
                best = Some(Best {
                    metric: id.to_string(),
                    epoch,
                    value: v,
                });
            }
        }
        if best.is_some() {
            return best;
        }
    }
    PRIMARY.iter().find_map(|&(id, up)| {
        let mut best: Option<Best> = None;
        for p in history {
            let Some(&v) = p.metrics.get(id) else {
                continue;
            };
            let better = best
                .as_ref()
                .is_none_or(|b| if up { v > b.value } else { v < b.value });
            if better {
                best = Some(Best {
                    metric: id.to_string(),
                    epoch: p.epoch,
                    value: v,
                });
            }
        }
        best
    })
}

/// The value of the convergence rule and the best epoch for each row of `history`, as the
/// script's `pick_metric`: `map` (`map50` when no epoch has it), `map50`, or the macro F / mean
/// IoU, which a validated epoch without one (nothing matched) counts as 0.
pub fn rule_values(history: &[EpochPoint], select: SelectMetric) -> Vec<(u32, Option<f64>)> {
    rule_values_by(history, select.id())
}

/// The id [`rule_values_by`] reads for `key`: `map` (`map_sup`) is `map50` (`map50_sup`) when no
/// epoch of `history` has it.
fn rule_id<'a>(history: &[EpochPoint], key: &'a str) -> &'a str {
    let base = key.strip_suffix("_sup").unwrap_or(key);
    if base != "map" || history.iter().any(|p| p.metrics.contains_key(key)) {
        key
    } else if base == key {
        "map50"
    } else {
        "map50_sup"
    }
}

/// [`rule_values`] by a rule key ([`TrainProgress::rule_key`]), the script's `pick_metric`: a
/// supported-class twin follows its metric's rules (`map_sup` falls to `map50_sup`, a missing
/// `f2_sup` at a validated epoch is 0).
///
/// [`TrainProgress::rule_key`]: super::TrainProgress::rule_key
pub fn rule_values_by(history: &[EpochPoint], key: &str) -> Vec<(u32, Option<f64>)> {
    let id = rule_id(history, key);
    let base = key.strip_suffix("_sup").unwrap_or(key);
    let zero = !matches!(base, "map" | "map50");
    history
        .iter()
        .map(|p| {
            let validated = p.metrics.contains_key("map") || p.metrics.contains_key("map50");
            let v = p.metrics.get(id).copied();
            (p.epoch, v.or((zero && validated).then_some(0.0)))
        })
        .collect()
}

/// Extensions past a stop point while the selected metric still rises (the script's
/// `MAX_EXTENSIONS`).
pub const MAX_EXTENSIONS: u32 = 2;

/// Left-to-right sum / count, as the script's `mean` (no compensated summation).
pub(super) fn mean(v: &[f64]) -> f64 {
    let mut s = 0.0;
    for x in v {
        s += x;
    }
    s / v.len() as f64
}

/// Mean of the earlier and of the later `n / 2` finite values of `values` (an odd middle value
/// counts in neither); None below 4 values. The script's `halves`.
pub fn halves(values: &[Option<f64>]) -> Option<(f64, f64)> {
    let v: Vec<f64> = values
        .iter()
        .flatten()
        .copied()
        .filter(|x| x.is_finite())
        .collect();
    let half = v.len() / 2;
    if half < 2 {
        return None;
    }
    Some((mean(v.get(..half)?), mean(v.get(v.len() - half..)?)))
}

/// Whether the selected metric still rises over `trend` (its smoothed values in epoch order):
/// the later half's mean exceeds the earlier half's by more than `min_delta` ([`halves`]; too
/// few values: false). The training loss is not consulted: a DETR's keeps falling long after its
/// validation peaked (12 of 14 runs measured here extended on it, a third of their time after
/// the first stop point, the best epoch before it in 8). The twin of the script's
/// `metric_rising` (parity-tested).
pub fn metric_rising(trend: &[Option<f64>], min_delta: f64) -> bool {
    halves(trend).is_some_and(|(early, late)| late > early + min_delta)
}

/// The convergence rule's settings (the script's `Convergence` arguments).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rule {
    /// Epochs without a gain before a stop point (0 = never).
    pub patience: u32,
    /// No stop point before this epoch.
    pub min_epochs: u32,
    /// Smallest gain of the smoothed value that counts.
    pub min_delta: f64,
    /// The gain is measured on the mean of the last `smooth` values (0 and 1 = the raw value).
    pub smooth: u32,
    /// The run's epochs (0 = unknown): no extension at the last one.
    pub epochs: u32,
    /// Epochs trained with a lowered learning rate after the first stop point that would stop
    /// (at most up to `epochs`; 0 = stop there).
    pub anneal: u32,
}

/// Where [`convergence_run`] stopped and the stop points it went past.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ConvergenceRun {
    pub stop: Option<u32>,
    /// Epochs of the `converge_point`s (validation still rising: extended).
    pub points: Vec<u32>,
    /// The stop point that started the anneal (the `anneal` event's epoch).
    pub anneal: Option<u32>,
}

/// The convergence rule over `(epoch, value of the selected metric ([`rule_values`]))` in epoch
/// order (a repeated or older epoch is ignored): a stop point once `epoch >= min_epochs` and
/// `patience` epochs passed since the last gain of more than `min_delta` in the mean of the last
/// `smooth` values (or since the last extension). At a stop point the run goes on while those
/// smoothed values still rise over the last `patience` epochs ([`metric_rising`]), at most
/// [`MAX_EXTENSIONS`] times and before its last epoch; else, with `anneal` > 0 and before its
/// last epoch, it anneals until `epoch + anneal` (at most `epochs`; later stop points are
/// ignored) and stops there; else it stops. The twin of the script's `Convergence`
/// (parity-tested).
pub fn convergence_run(epochs: &[(u32, Option<f64>)], rule: &Rule) -> ConvergenceRun {
    let mut t = Tracker::new(rule.min_delta, rule.smooth);
    let mut trend: Vec<Option<f64>> = Vec::new();
    let (mut restart, mut out) = (0, ConvergenceRun::default());
    let mut anneal_until = 0;
    for &(epoch, v) in epochs {
        let Some(smoothed) = t.update(epoch, v) else {
            continue;
        };
        trend.push(smoothed);
        if anneal_until > 0 {
            if epoch >= anneal_until {
                out.stop = Some(epoch);
                break;
            }
            continue;
        }
        if rule.patience == 0
            || t.best.is_none()
            || epoch < rule.min_epochs
            || epoch - t.best_epoch.max(restart) < rule.patience
        {
            continue;
        }
        let recent = trend
            .get(trend.len().saturating_sub(rule.patience as usize)..)
            .unwrap_or_default();
        let room = rule.epochs == 0 || epoch < rule.epochs;
        if metric_rising(recent, rule.min_delta)
            && out.points.len() < MAX_EXTENSIONS as usize
            && room
        {
            restart = epoch;
            out.points.push(epoch);
        } else if rule.anneal > 0 && room {
            let until = epoch.saturating_add(rule.anneal);
            anneal_until = if rule.epochs == 0 {
                until
            } else {
                until.min(rule.epochs)
            };
            out.anneal = Some(epoch);
        } else {
            out.stop = Some(epoch);
            break;
        }
    }
    out
}

/// The epoch [`convergence_run`] stops at for the per-epoch `values`, after an anneal of
/// `anneal` epochs; None when it does not stop.
pub fn convergence_decision(
    values: &[(u32, f64)],
    patience: u32,
    min_epochs: u32,
    min_delta: f64,
    smooth: u32,
    anneal: u32,
) -> Option<u32> {
    let epochs: Vec<_> = values.iter().map(|&(e, v)| (e, Some(v))).collect();
    let rule = Rule {
        patience,
        min_epochs,
        min_delta,
        smooth,
        epochs: 0,
        anneal,
    };
    convergence_run(&epochs, &rule).stop
}

/// The rule's state: the last epoch seen, the last gain of the smoothed value and the highest
/// raw value.
#[derive(Debug, Default)]
pub(super) struct Tracker {
    pub(super) last: u32,
    pub(super) best: Option<f64>,
    pub(super) best_epoch: u32,
    pub(super) top: Option<f64>,
    pub(super) top_epoch: u32,
    min_delta: f64,
    smooth: usize,
    window: Vec<f64>,
}

impl Tracker {
    pub(super) fn new(min_delta: f64, smooth: u32) -> Self {
        Self {
            min_delta,
            smooth: usize::try_from(smooth.max(1)).unwrap_or(1),
            ..Self::default()
        }
    }

    /// Fold one epoch in: `Some(smoothed value)` (None inside without a finite value); None for
    /// a repeated or older epoch.
    pub(super) fn update(&mut self, epoch: u32, v: Option<f64>) -> Option<Option<f64>> {
        if epoch <= self.last {
            return None;
        }
        self.last = epoch;
        let mut smoothed = None;
        if let Some(v) = v.filter(|v| v.is_finite()) {
            self.window.push(v);
            if self.window.len() > self.smooth {
                self.window.remove(0);
            }
            let m = mean(&self.window);
            smoothed = Some(m);
            if self.best.is_none_or(|b| m > b + self.min_delta) {
                self.best = Some(m);
                self.best_epoch = epoch;
            }
            if self.top.is_none_or(|t| v > t) {
                self.top = Some(v);
                self.top_epoch = epoch;
            }
        }
        Some(smoothed)
    }
}
