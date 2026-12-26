//! The training script's progress events (`@train {json}` lines on its stdout, see
//! `scripts/train_model.py`) and the run's progress derived from them ([`TrainProgress`]:
//! percent of the training stage, epoch, ETA, every scalar metric per epoch in
//! [`TrainProgress::history`], the best epoch and the convergence stop, whose rule
//! [`convergence_run`] mirrors the script's `Convergence`, with its smoothing window and the
//! extensions while the smoothed validation value still rises ([`metric_rising`], [`ConvergePoint`]; the page's
//! Stop now / Continue notice is [`TrainProgress::extension`]) and the anneal before the stop
//! ([`Anneal`]: a lowered learning rate for a few epochs, then the stop). The rule and the best epoch
//! follow [`TrainProgress::rule_key`]: the selected metric averaged over the classes with at least
//! `MIN_CLASS_GT` validation boxes (`<id>_sup`, the script's [`Support`] event), the trainer's own
//! all-class value when no class has that many, mAP over all classes after a [`SelectFallback`].
//! Raw metric keys of the trainers (rfdetr, Ultralytics, transformers) map to stable ids
//! ([`canonical`], described by [`METRICS`]); unknown keys (`class/<name>/ap50`) are kept under
//! their raw name. Pure.

use super::recipe::SelectMetric;
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;

/// The tag of the training script's events (`@train {json}`, read by
/// [`super::pyenv::parse_event`]).
pub const TAG: &str = "train";

/// One event of the training script.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum TrainEvent {
    /// `--self-check`: what PyTorch sees.
    SelfCheck {
        #[serde(default)]
        cuda: bool,
        #[serde(default)]
        mps: bool,
        #[serde(default)]
        cuda_ok: Option<bool>,
        #[serde(default)]
        torch: Option<String>,
        #[serde(default)]
        devices: Vec<serde_json::Value>,
    },
    Start {
        #[serde(default)]
        device: String,
        #[serde(default)]
        train_images: usize,
        #[serde(default)]
        valid_images: usize,
        #[serde(default)]
        epochs: u32,
        /// The input size the trainer was given.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        imgsz: Option<u32>,
        /// The batch size the trainer was given (after an out-of-memory retry, the halved one).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        batch: Option<u32>,
    },
    Batch {
        epoch: u32,
        epochs: u32,
        batch: u32,
        batches: u32,
        /// The main parameter group's learning rate after this batch (None: unreadable, or an
        /// older script).
        #[serde(
            default,
            deserialize_with = "finite_opt",
            skip_serializing_if = "Option::is_none"
        )]
        lr: Option<f64>,
    },
    Epoch {
        epoch: u32,
        epochs: u32,
        #[serde(default, deserialize_with = "finite_opt")]
        loss: Option<f64>,
        #[serde(default, deserialize_with = "finite_opt")]
        map50: Option<f64>,
        #[serde(default, deserialize_with = "finite_opt")]
        map: Option<f64>,
        #[serde(default, deserialize_with = "finite_opt")]
        elapsed_s: Option<f64>,
        /// Every scalar metric of the epoch, raw key -> value ([`canonical`] maps the keys).
        #[serde(
            default,
            deserialize_with = "finite_metrics",
            skip_serializing_if = "BTreeMap::is_empty"
        )]
        metrics: BTreeMap<String, f64>,
    },
    Eval {
        #[serde(default)]
        epoch: u32,
        #[serde(default, deserialize_with = "finite_opt")]
        val_loss: Option<f64>,
        #[serde(
            default,
            deserialize_with = "finite_metrics",
            skip_serializing_if = "BTreeMap::is_empty"
        )]
        metrics: BTreeMap<String, f64>,
    },
    Phase {
        phase: String,
        #[serde(default)]
        detail: String,
    },
    /// The convergence rule (`converged`) or a finish request (`finish`, the stop file) ended
    /// training after `epoch`; the best checkpoint is exported.
    Stop {
        reason: String,
        epoch: u32,
        #[serde(default)]
        best_epoch: u32,
        #[serde(default, deserialize_with = "finite_opt")]
        best: Option<f64>,
    },
    /// The rule reached a stop point while the smoothed validation value still rose: training
    /// goes on.
    ConvergePoint(ConvergePoint),
    /// The rule reached a stop point and anneals: a lowered learning rate until `until`, then
    /// the stop.
    Anneal(Anneal),
    /// The selected metric's source failed: the run goes on by mAP.
    SelectFallback(SelectFallback),
    /// The first validation decided which classes the run's class averages are taken over.
    Support(Support),
    Done {
        onnx: String,
        yaml: String,
        family: String,
        #[serde(default)]
        classes: Vec<String>,
        #[serde(default)]
        imgsz: u32,
        #[serde(default, deserialize_with = "finite_opt")]
        seconds: Option<f64>,
        #[serde(default)]
        device: Option<String>,
    },
}

/// The event in `line`, if it carries one (anywhere in the line: a progress bar may precede it
/// on the same line; the one rule of [`super::pyenv::parse_event`]). Unknown events and bad JSON
/// are None.
pub fn parse_line(line: &str) -> Option<TrainEvent> {
    super::pyenv::parse_event(line, TAG).and_then(|v| serde_json::from_value(v).ok())
}

/// Longest metric key kept.
pub const MAX_METRIC_KEY: usize = 64;
/// Most metrics kept per epoch (known ids first, then raw keys in order); the script's
/// `MAX_METRICS` (parity-tested).
pub const MAX_METRICS_PER_EPOCH: usize = 96;
/// Most epochs kept in [`TrainProgress::history`] (the oldest go first).
pub const MAX_HISTORY: usize = super::config::MAX_EPOCHS as usize;

/// How the page prints a metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricFormat {
    /// Three decimals (`0.711`).
    Fixed3,
    /// Scientific (`1.0e-4`), learning rates.
    Sci,
    /// Percent of 0..1 (`71.1%`).
    Pct,
    /// Integer.
    Int,
    /// Gigabytes, one decimal.
    Gb,
    /// Per second, one decimal.
    Rate,
}

/// One canonical metric id (`GET /v1/train` `metrics`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct MetricInfo {
    pub id: &'static str,
    /// "mAP 50-95".
    pub label: &'static str,
    /// Column header: "mAP".
    pub short: &'static str,
    /// Larger is better (true), smaller (false), neither (None: learning rate, memory).
    pub higher_better: Option<bool>,
    pub format: MetricFormat,
}

const fn m(
    id: &'static str,
    label: &'static str,
    short: &'static str,
    higher_better: Option<bool>,
    format: MetricFormat,
) -> MetricInfo {
    MetricInfo {
        id,
        label,
        short,
        higher_better,
        format,
    }
}

/// Every canonical metric id, in the page's default order.
pub const METRICS: &[MetricInfo] = {
    use MetricFormat::*;
    const UP: Option<bool> = Some(true);
    const DOWN: Option<bool> = Some(false);
    &[
        m("map", "mAP 50-95", "mAP", UP, Fixed3),
        m("map50", "mAP 50", "mAP50", UP, Fixed3),
        m("map75", "mAP 75", "mAP75", UP, Fixed3),
        m("mar", "mAR (max detections)", "mAR", UP, Fixed3),
        m("iou", "Mean IoU of matched boxes", "IoU", UP, Fixed3),
        m(
            "precision",
            "Precision (at the best F1 threshold)",
            "P",
            UP,
            Fixed3,
        ),
        m(
            "recall",
            "Recall (at the best F1 threshold)",
            "R",
            UP,
            Fixed3,
        ),
        m("f1", "F1 (macro, best threshold)", "F1", UP, Fixed3),
        m(
            "f1_thr",
            "Best F1 confidence threshold",
            "F1 thr",
            None,
            Fixed3,
        ),
        m(
            "f2",
            "F2 (recall-weighted, best threshold)",
            "F2",
            UP,
            Fixed3,
        ),
        m(
            "f2_thr",
            "Best F2 confidence threshold",
            "F2 thr",
            None,
            Fixed3,
        ),
        m(
            "f2_precision",
            "Precision at the best F2 threshold",
            "F2 P",
            UP,
            Fixed3,
        ),
        m(
            "f2_recall",
            "Recall at the best F2 threshold",
            "F2 R",
            UP,
            Fixed3,
        ),
        m(
            "f0_5",
            "F0.5 (precision-weighted, best threshold)",
            "F0.5",
            UP,
            Fixed3,
        ),
        m(
            "f0_5_thr",
            "Best F0.5 confidence threshold",
            "F0.5 thr",
            None,
            Fixed3,
        ),
        m(
            "f0_5_precision",
            "Precision at the best F0.5 threshold",
            "F0.5 P",
            UP,
            Fixed3,
        ),
        m(
            "f0_5_recall",
            "Recall at the best F0.5 threshold",
            "F0.5 R",
            UP,
            Fixed3,
        ),
        // The averages over the classes with at least `MIN_CLASS_GT` (20) validation boxes (the
        // script's `class_metrics`; a test checks the 20).
        m(
            "map_sup",
            "mAP 50-95 (classes with \u{2265}20 validation boxes)",
            "mAP (\u{2265}20)",
            UP,
            Fixed3,
        ),
        m(
            "map50_sup",
            "mAP 50 (classes with \u{2265}20 validation boxes)",
            "mAP50 (\u{2265}20)",
            UP,
            Fixed3,
        ),
        m(
            "f1_sup",
            "F1 (classes with \u{2265}20 validation boxes)",
            "F1 (\u{2265}20)",
            UP,
            Fixed3,
        ),
        m(
            "f1_sup_thr",
            "Best F1 (\u{2265}20) confidence threshold",
            "F1 (\u{2265}20) thr",
            None,
            Fixed3,
        ),
        m(
            "f1_sup_precision",
            "Precision at the best F1 (\u{2265}20) threshold",
            "F1 (\u{2265}20) P",
            UP,
            Fixed3,
        ),
        m(
            "f1_sup_recall",
            "Recall at the best F1 (\u{2265}20) threshold",
            "F1 (\u{2265}20) R",
            UP,
            Fixed3,
        ),
        m(
            "f2_sup",
            "F2 (classes with \u{2265}20 validation boxes)",
            "F2 (\u{2265}20)",
            UP,
            Fixed3,
        ),
        m(
            "f2_sup_thr",
            "Best F2 (\u{2265}20) confidence threshold",
            "F2 (\u{2265}20) thr",
            None,
            Fixed3,
        ),
        m(
            "f2_sup_precision",
            "Precision at the best F2 (\u{2265}20) threshold",
            "F2 (\u{2265}20) P",
            UP,
            Fixed3,
        ),
        m(
            "f2_sup_recall",
            "Recall at the best F2 (\u{2265}20) threshold",
            "F2 (\u{2265}20) R",
            UP,
            Fixed3,
        ),
        m(
            "f0_5_sup",
            "F0.5 (classes with \u{2265}20 validation boxes)",
            "F0.5 (\u{2265}20)",
            UP,
            Fixed3,
        ),
        m(
            "f0_5_sup_thr",
            "Best F0.5 (\u{2265}20) confidence threshold",
            "F0.5 (\u{2265}20) thr",
            None,
            Fixed3,
        ),
        m(
            "f0_5_sup_precision",
            "Precision at the best F0.5 (\u{2265}20) threshold",
            "F0.5 (\u{2265}20) P",
            UP,
            Fixed3,
        ),
        m(
            "f0_5_sup_recall",
            "Recall at the best F0.5 (\u{2265}20) threshold",
            "F0.5 (\u{2265}20) R",
            UP,
            Fixed3,
        ),
        m("loss", "Training loss", "Loss", DOWN, Fixed3),
        m("val_loss", "Validation loss", "Val loss", DOWN, Fixed3),
        m("lr", "Learning rate", "LR", None, Sci),
        m("mem_gb", "Peak GPU memory (GB)", "Mem", None, Gb),
        m("img_s", "Training images per second", "img/s", UP, Rate),
        // Display only, like the two above (the script's `EpochMeter`): the whole GPU's busy share
        // from NVML (CUDA only) and the share of the training time waiting for the next batch.
        m("gpu_util", "GPU busy (training)", "GPU busy", None, Pct),
        m(
            "data_wait",
            "Waiting for data (training)",
            "Data wait",
            None,
            Pct,
        ),
        m("ema_map", "mAP 50-95 (EMA)", "EMA mAP", UP, Fixed3),
        m("ema_map50", "mAP 50 (EMA)", "EMA mAP50", UP, Fixed3),
        m("ema_map75", "mAP 75 (EMA)", "EMA mAP75", UP, Fixed3),
        m("ema_mar", "mAR (EMA)", "EMA mAR", UP, Fixed3),
    ]
};

/// The [`MetricInfo`] of `id`.
pub fn metric(id: &str) -> Option<&'static MetricInfo> {
    METRICS.iter().find(|m| m.id == id)
}

/// The stable id of a trainer's raw metric key (rfdetr `val/mAP_50_95`, Ultralytics
/// `metrics/mAP50-95(B)`, transformers `eval_loss`, the script's own `f2`), None for keys
/// without one (they are kept under their raw name). rfdetr's `val/ema_*` keys map to `ema_<id>`.
pub fn canonical(raw: &str) -> Option<&'static str> {
    if let Some(rest) = raw.strip_prefix("val/ema_") {
        let id = canonical(&format!("val/{rest}"))?;
        return METRICS
            .iter()
            .find(|m| m.id.strip_prefix("ema_") == Some(id))
            .map(|m| m.id);
    }
    if let Some(m) = metric(raw) {
        return Some(m.id);
    }
    Some(match raw {
        // rfdetr (Lightning callback metrics).
        "val/mAP_50_95" => "map",
        "val/mAP_50" => "map50",
        "val/mAP_75" => "map75",
        "val/mAR" => "mar",
        "val/F1" => "f1",
        "val/precision" => "precision",
        "val/recall" => "recall",
        "val/loss" => "val_loss",
        "train/loss" | "train/loss_epoch" => "loss",
        "train/lr" => "lr",
        // Ultralytics.
        "metrics/mAP50-95(B)" => "map",
        "metrics/mAP50(B)" => "map50",
        "metrics/mAP75(B)" => "map75",
        "metrics/precision(B)" => "precision",
        "metrics/recall(B)" => "recall",
        "lr/pg0" => "lr",
        // transformers (Trainer logs and the script's compute_metrics).
        "eval_loss" => "val_loss",
        "learning_rate" => "lr",
        "eval_map" => "map",
        "eval_map_50" => "map50",
        "eval_map_75" => "map75",
        "eval_mar_100" => "mar",
        "eval_precision" => "precision",
        "eval_recall" => "recall",
        "eval_f1" => "f1",
        "eval_f1_thr" => "f1_thr",
        "eval_f2" => "f2",
        "eval_f2_thr" => "f2_thr",
        "eval_f0_5" => "f0_5",
        _ => return None,
    })
}

/// Counters a trainer logs beside its metrics (transformers' `epoch`, Lightning's `step`); the
/// history keys points by epoch already.
const COUNTER_KEYS: &[&str] = &["epoch", "step", "global_step", "eval_epoch"];

/// A finite number, else None: a `null`, a string or an infinity read as a number does not lose
/// the event. A bare `NaN` / `Infinity` token is no JSON, so a line holding one never parses at
/// all; the scripts write those as `null` (`jsonable` in `scripts/train_model.py`, QA-073).
fn finite_opt<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
    let v: Option<serde_json::Value> = Option::deserialize(d)?;
    Ok(v.and_then(|v| v.as_f64()).filter(|f| f.is_finite()))
}

/// A JSON object of metrics, keeping finite numbers only (a `null` or a string does not lose the
/// whole event; a bare `NaN` token would, see [`finite_opt`]) and no [`COUNTER_KEYS`].
fn finite_metrics<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeMap<String, f64>, D::Error> {
    let raw: Option<BTreeMap<String, serde_json::Value>> = Option::deserialize(d)?;
    Ok(raw
        .unwrap_or_default()
        .into_iter()
        .filter(|(k, _)| !COUNTER_KEYS.contains(&k.as_str()))
        .filter_map(|(k, v)| v.as_f64().filter(|f| f.is_finite()).map(|f| (k, f)))
        .collect())
}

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
fn best_label(id: &str) -> &str {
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

/// Why training ended before its last epoch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stop {
    /// `converged` (no improvement for the patience) or `finish` (asked to finish now).
    pub reason: String,
    pub epoch: u32,
    pub best_epoch: u32,
}

/// The script's `converge_point` event: the rule reached a stop point at `epoch` while the
/// smoothed selected metric still rose ([`metric_rising`]), so the run goes on to `next_check`
/// (the stop point after it). Records from before that rule extended on a falling training loss
/// (`loss_falling`, `loss_from`, `loss_to`); those keys are ignored when read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ConvergePoint {
    pub epoch: u32,
    /// The epoch whose checkpoint a stop now keeps (highest raw value of the selected metric).
    pub best_epoch: u32,
    pub best: Option<f64>,
    pub rising: bool,
    /// Mean smoothed value of the earlier / later half of the patience window ([`halves`]).
    pub value_from: Option<f64>,
    pub value_to: Option<f64>,
    /// 1 for the first extension, at most [`MAX_EXTENSIONS`].
    pub extension: u32,
    pub next_check: u32,
}

/// The script's `anneal` event: the rule reached a stop point at `epoch` (no extension left
/// or the validation no longer rising) and trains on with a lowered learning rate until `until`, where
/// it stops.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Anneal {
    pub epoch: u32,
    pub until: u32,
    /// The epoch whose checkpoint a stop now keeps (highest raw value so far).
    pub best_epoch: u32,
    pub best: Option<f64>,
    pub rising: bool,
    pub extensions: u32,
}

/// The script's `select_fallback` event: `metric`'s source failed at `epoch`, so from there the
/// run selects by mAP; the checkpoint and the rule start again at that epoch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SelectFallback {
    pub metric: String,
    pub epoch: u32,
    pub reason: String,
}

/// The script's `support` event, at the first validation: the run's class averages (the
/// selected metric, the best epoch, the convergence rule) are taken over `classes`, those with at
/// least `min_boxes` validation boxes (`crate::benchmark::metrics::supported`); `fell_back` = no
/// class had that many, so every class with boxes (`reason` says why). `key` is the metric id the
/// run selects by ([`TrainProgress::rule_key`]): `<id>_sup` while supported, else the id.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Support {
    pub min_boxes: usize,
    /// Validation boxes per class.
    pub boxes: BTreeMap<String, usize>,
    pub classes: Vec<String>,
    pub fell_back: bool,
    pub key: String,
    pub reason: Option<String>,
}

/// The classes a run's best epoch was picked over: its `support` event's classes when it
/// selected on them; None = every class (no class had enough validation boxes, the selection
/// fell back, or a run from before the rule).
pub fn selected_classes(p: Option<&TrainProgress>) -> Option<Vec<String>> {
    let p = p?;
    if p.select_fallback.is_some() {
        return None;
    }
    p.support
        .as_ref()
        .filter(|s| !s.fell_back && !s.classes.is_empty())
        .map(|s| s.classes.clone())
}

/// Extensions past a stop point while the selected metric still rises (the script's
/// `MAX_EXTENSIONS`).
pub const MAX_EXTENSIONS: u32 = 2;

/// Left-to-right sum / count, as the script's `mean` (no compensated summation).
fn mean(v: &[f64]) -> f64 {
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
struct Tracker {
    last: u32,
    best: Option<f64>,
    best_epoch: u32,
    top: Option<f64>,
    top_epoch: u32,
    min_delta: f64,
    smooth: usize,
    window: Vec<f64>,
}

impl Tracker {
    fn new(min_delta: f64, smooth: u32) -> Self {
        Self {
            min_delta,
            smooth: usize::try_from(smooth.max(1)).unwrap_or(1),
            ..Self::default()
        }
    }

    /// Fold one epoch in: `Some(smoothed value)` (None inside without a finite value); None for
    /// a repeated or older epoch.
    fn update(&mut self, epoch: u32, v: Option<f64>) -> Option<Option<f64>> {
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

/// The page's notice while a run is in an extension ([`TrainProgress::extension`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ExtensionNotice {
    /// "Early stop reached at epoch 15 (best epoch 5, mAP 0.835); validation still improving
    /// (mAP 0.790 -> 0.812). Continuing to epoch 25."
    pub text: String,
    /// The epoch a stop now keeps.
    pub keep_epoch: u32,
    /// The point's extension number (the page's Continue dismisses one point).
    pub extension: u32,
}

/// The settings a run trains with, set by the job when the trainer starts (the page's run
/// settings line; `GET /v1/train` `runs[].progress.settings`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSettings {
    /// Learning rate (`--lr`); None = the trainer's own (YOLO: the optimizer picks).
    pub lr: Option<f32>,
    /// RF-DETR's backbone learning rate (`--lr-encoder`); None = none or the trainer's own.
    pub lr_encoder: Option<f32>,
    /// The schedule in effect (the family's default when none is set).
    pub lr_schedule: super::recipe::LrSchedule,
    /// The final learning rate factor in effect (the family's default when none is set).
    pub lr_min_factor: f32,
    /// What picks the exported epoch and drives the convergence rule (a record from before the
    /// setting: `map`).
    #[serde(default)]
    pub select_metric: SelectMetric,
    /// Epochs (a cap while early stopping is on).
    pub epochs: u32,
    /// Patience in effect (0 = off), after a small validation split doubled it.
    pub patience: u32,
    /// The recommended patience was doubled for a small validation split.
    pub patience_doubled: bool,
    /// The batch size asked for (the progress' `batch_size` is the one training).
    pub batch: u32,
    /// Data loader workers of this attempt.
    pub workers: Option<u32>,
    /// Loaders keeping workers alive at once (`training::worker_loaders`: 2 for RF-DETR and
    /// transformers, 3 for Ultralytics); None = a record from before this was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loaders: Option<u32>,
    /// The trainer's seed of a "Repeat with N seeds" run; None = the options' seed.
    pub seed: Option<u64>,
    /// The scene filter (`all`, `day`, `night`, `day+night`, ... `SceneFilter::as_str`).
    pub scene: Option<String>,
    /// The GPU's name.
    pub gpu: Option<String>,
    /// What its train / valid frames with ignore regions became (`training.ignore`). None in
    /// records from before the setting, whose runs left every such frame out (`drop-frame`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ignore: Option<super::dataset::IgnoreMode>,
    /// The share of empty training frames the plan kept (`training.negative_share`, 0..1). None
    /// = a record from before this was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_share: Option<f32>,
    /// The most frames kept per static spot (`training.static_cap`); `Some(0)` = the cap was
    /// off. None = a record from before this was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub static_cap: Option<u32>,
}

impl RunSettings {
    /// [`Self::ignore`], earlier versions' `drop-frame` for a record without it.
    pub fn ignore_mode(&self) -> super::dataset::IgnoreMode {
        self.ignore.unwrap_or(super::dataset::IgnoreMode::DropFrame)
    }
}

/// What the run reports while the script trains.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct TrainProgress {
    pub device: Option<String>,
    pub epoch: u32,
    pub epochs: u32,
    pub batch: u32,
    pub batches: u32,
    pub loss: Option<f64>,
    pub val_loss: Option<f64>,
    pub map50: Option<f64>,
    /// Seconds since the first batch event.
    pub elapsed_s: f64,
    /// Estimated seconds left (None until one batch is done).
    pub eta_s: Option<f64>,
    /// `export` once the script exports.
    pub phase: Option<String>,
    /// Loss per finished epoch. Like `history`, kept out of the stored record
    /// ([`Self::without_history`]); a reader's copy is rebuilt from the history's `loss`.
    pub losses: Vec<f64>,
    /// Every metric per epoch, merged by epoch (an `eval` event fills its epoch's row), at most
    /// [`MAX_HISTORY`] points. Full in the running job's copy and in what readers get
    /// (`TrainingService::runs`, `service::load_records`); a stored run record holds none, its
    /// epochs are in `<run dir>/history.jsonl` (`crate::training::service::history`). A record
    /// of an older `runs.json` holds them here until the queue moves them to that file.
    pub history: Vec<EpochPoint>,
    /// The best epoch so far ([`best_of`]).
    pub best: Option<Best>,
    /// Why this attempt restarted ("out of GPU memory at batch 16, retrying with batch 8").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// The run's patience (0 = off), set from the recipe when it starts.
    pub patience: u32,
    /// The run's min_delta (the convergence rule's), set with `patience`.
    #[serde(skip_serializing_if = "is_zero")]
    pub min_delta: f64,
    /// The run's minimum epochs (the rule never stops before), set with `patience`.
    #[serde(skip_serializing_if = "is_zero_u32")]
    pub min_epochs: u32,
    /// The rule's smoothing window (mean of the last N values; 0 = 1), set with `patience`.
    #[serde(skip_serializing_if = "is_zero_u32")]
    pub smooth: u32,
    /// Epochs since the last improvement of the rule's metric ([`Self::select_metric`]; mAP 50-95,
    /// else mAP 50, by default), or since the last extension: the run reaches a stop point when
    /// this reaches `patience` (past the minimum epochs).
    pub since_best: u32,
    /// The last stop point the run went past because the validation still improved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub converge_point: Option<ConvergePoint>,
    /// The anneal the run is in (or ended with): a lowered learning rate until `until`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anneal: Option<Anneal>,
    /// The page's Stop now / Continue notice while the run trains past `converge_point` or
    /// anneals.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extension: Option<ExtensionNotice>,
    /// Training ended early (converged or finished on request).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopped: Option<Stop>,
    /// The current learning rate: the latest batch event's, else the latest epoch's `lr`.
    pub lr: Option<f64>,
    /// The epoch the convergence rule stops after when nothing improves from now on
    /// ([`Self::stop_epoch`]); None while early stopping is off and once the run stopped.
    pub stop_epoch: Option<u32>,
    /// The batch size training (the start event's; the job sets the attempt's beforehand).
    pub batch_size: Option<u32>,
    /// The input size training (the start event's).
    pub imgsz: Option<u32>,
    /// The run's settings (None for a run recorded before they were kept).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub settings: Option<RunSettings>,
    /// The selected metric's source failed: the run went on by mAP.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub select_fallback: Option<SelectFallback>,
    /// The classes the run's class averages are taken over (the script's `support` event; None
    /// before the first validation and in records from before it).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub support: Option<Support>,
    /// Changes with every change of [`Self::history`] (never saved, equal in every comparison):
    /// the history file's writer skips a report whose history it has seen.
    #[serde(skip)]
    pub history_rev: HistoryRev,
}

/// A process-wide unique stamp of a [`TrainProgress::history`] state: two progresses with the
/// same non-zero stamp hold the same history (a clone keeps it). 0 = never changed. Compares
/// equal to any other, so it never makes two progresses differ.
#[derive(Debug, Clone, Copy, Default)]
pub struct HistoryRev(pub u64);

impl PartialEq for HistoryRev {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl HistoryRev {
    fn next() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

impl TrainProgress {
    /// A copy without the per-epoch lists ([`Self::history`], [`Self::losses`]), which a run
    /// keeps in its history file (`crate::training::service::history`): what the run record
    /// holds and `runs.json` saves. Every other field is copied (an added field fails to compile
    /// here until it is listed).
    pub fn without_history(&self) -> Self {
        let Self {
            device,
            epoch,
            epochs,
            batch,
            batches,
            loss,
            val_loss,
            map50,
            elapsed_s,
            eta_s,
            phase,
            losses: _,
            history: _,
            best,
            note,
            patience,
            min_delta,
            min_epochs,
            smooth,
            since_best,
            converge_point,
            anneal,
            extension,
            stopped,
            lr,
            stop_epoch,
            batch_size,
            imgsz,
            settings,
            select_fallback,
            support,
            history_rev: _,
        } = self;
        Self {
            device: device.clone(),
            epoch: *epoch,
            epochs: *epochs,
            batch: *batch,
            batches: *batches,
            loss: *loss,
            val_loss: *val_loss,
            map50: *map50,
            elapsed_s: *elapsed_s,
            eta_s: *eta_s,
            phase: phase.clone(),
            losses: Vec::new(),
            history: Vec::new(),
            best: best.clone(),
            note: note.clone(),
            patience: *patience,
            min_delta: *min_delta,
            min_epochs: *min_epochs,
            smooth: *smooth,
            since_best: *since_best,
            converge_point: converge_point.clone(),
            anneal: anneal.clone(),
            extension: extension.clone(),
            stopped: stopped.clone(),
            lr: *lr,
            stop_epoch: *stop_epoch,
            batch_size: *batch_size,
            imgsz: *imgsz,
            settings: settings.clone(),
            select_fallback: select_fallback.clone(),
            support: support.clone(),
            history_rev: HistoryRev::default(),
        }
    }

    /// Recompute [`Self::best`] and [`Self::since_best`] from [`Self::history`], as the events
    /// set them: for a stored record whose progress was saved before its last epochs (an
    /// interrupted run; its history file is current).
    pub fn recompute_best(&mut self) {
        if self.history.is_empty() {
            return;
        }
        self.best = best_by(self.rule_history(), self.rule_key());
        self.since_best = self.since_improvement();
    }

    /// Fold `ev` in; `elapsed_s` is the wall time since training started.
    pub fn apply(&mut self, ev: &TrainEvent, elapsed_s: f64) {
        self.elapsed_s = elapsed_s;
        match ev {
            TrainEvent::Start {
                device,
                epochs,
                imgsz,
                batch,
                ..
            } => {
                self.device = Some(device.clone());
                self.epochs = *epochs;
                if imgsz.is_some() {
                    self.imgsz = *imgsz;
                }
                if batch.is_some() {
                    self.batch_size = *batch;
                }
            }
            TrainEvent::Batch {
                epoch,
                epochs,
                batch,
                batches,
                lr,
            } => {
                self.epoch = *epoch;
                self.epochs = *epochs;
                self.batch = *batch;
                self.batches = *batches;
                if let Some(lr) = lr.filter(|v| v.is_finite()) {
                    self.lr = Some(lr);
                }
            }
            TrainEvent::Epoch {
                epoch,
                epochs,
                loss,
                map50,
                map,
                elapsed_s: at,
                metrics,
            } => {
                self.epoch = *epoch;
                self.epochs = *epochs;
                self.batch = self.batches;
                if let Some(l) = loss {
                    self.loss = Some(*l);
                    self.losses.push(*l);
                }
                if map50.is_some() {
                    self.map50 = *map50;
                }
                let named = [("loss", *loss), ("map50", *map50), ("map", *map)];
                self.merge(*epoch, at.unwrap_or(elapsed_s), metrics, &named);
                if let Some(&lr) = self
                    .history
                    .iter()
                    .find(|p| p.epoch == *epoch)
                    .and_then(|p| p.metrics.get("lr"))
                {
                    self.lr = Some(lr);
                }
            }
            TrainEvent::Eval {
                epoch,
                val_loss,
                metrics,
            } => {
                if val_loss.is_some() {
                    self.val_loss = *val_loss;
                }
                let e = if *epoch == 0 { self.epoch } else { *epoch };
                self.merge(e, elapsed_s, metrics, &[("val_loss", *val_loss)]);
            }
            TrainEvent::Phase { phase, .. } => self.phase = Some(phase.clone()),
            TrainEvent::Stop {
                reason,
                epoch,
                best_epoch,
                ..
            } => {
                self.stopped = Some(Stop {
                    reason: reason.clone(),
                    epoch: *epoch,
                    best_epoch: *best_epoch,
                });
            }
            TrainEvent::ConvergePoint(p) => {
                self.converge_point = Some(p.clone());
                self.since_best = self.since_improvement();
            }
            TrainEvent::Anneal(a) => self.anneal = Some(a.clone()),
            TrainEvent::SelectFallback(f) => {
                self.select_fallback = Some(f.clone());
                self.best = best_by(self.rule_history(), self.rule_key());
                self.since_best = self.since_improvement();
            }
            TrainEvent::Support(s) => {
                self.support = Some(s.clone());
                self.best = best_by(self.rule_history(), self.rule_key());
                self.since_best = self.since_improvement();
            }
            TrainEvent::SelfCheck { .. } | TrainEvent::Done { .. } => {}
        }
        self.extension = self.extension_notice();
        let early_stop = self.patience > 0 && (self.epochs == 0 || self.patience < self.epochs);
        self.stop_epoch = (early_stop && self.stopped.is_none()).then(|| self.stop_epoch());
        let f = self.fraction();
        self.eta_s = (f > 0.0 && f < 1.0).then(|| elapsed_s * (1.0 - f) / f);
        if self.phase.is_some() {
            self.eta_s = None;
        }
    }

    /// Fold one event's metrics into `epoch`'s row of the history (created when new): raw keys
    /// under their [`canonical`] id (the first key of an id wins), the event's named fields
    /// (`loss`, `map50`, `map`, `val_loss`) over them.
    fn merge(
        &mut self,
        epoch: u32,
        elapsed_s: f64,
        raw: &BTreeMap<String, f64>,
        named: &[(&str, Option<f64>)],
    ) {
        if epoch == 0 {
            return;
        }
        let mut known: BTreeMap<String, f64> = BTreeMap::new();
        let mut other: Vec<(String, f64)> = Vec::new();
        for (k, &v) in raw {
            if !v.is_finite() || k.is_empty() || k.chars().count() > MAX_METRIC_KEY {
                continue;
            }
            match canonical(k) {
                // A key that is the id itself (the script's explicit `lr` beside Ultralytics'
                // `lr/pg0`, its bias group on older versions) wins over the trainer's raw keys.
                Some(id) if id == k => {
                    known.insert(id.to_string(), v);
                }
                Some(id) => {
                    known.entry(id.to_string()).or_insert(v);
                }
                None => other.push((k.clone(), v)),
            }
        }
        // The event's own fields are the script's choice among the trainer's keys: they win.
        for (id, v) in named {
            if let Some(v) = v.filter(|v| v.is_finite()) {
                known.insert((*id).to_string(), v);
            }
        }
        if known.is_empty() && other.is_empty() {
            return;
        }
        let at = match self.history.iter().position(|p| p.epoch >= epoch) {
            Some(i) if self.history.get(i).is_some_and(|p| p.epoch == epoch) => i,
            Some(i) => {
                self.history.insert(i, EpochPoint::default());
                i
            }
            None => {
                self.history.push(EpochPoint::default());
                self.history.len() - 1
            }
        };
        let newest = at + 1 == self.history.len();
        self.history_rev = HistoryRev::next();
        let Some(p) = self.history.get_mut(at) else {
            return;
        };
        p.epoch = epoch;
        p.elapsed_s = p.elapsed_s.max(elapsed_s);
        for (k, v) in known.into_iter().chain(other) {
            if p.metrics.len() < MAX_METRICS_PER_EPOCH || p.metrics.contains_key(&k) {
                p.metrics.insert(k, v);
            }
        }
        // The newest epoch's values are the run's current ones.
        if newest {
            if let Some(&v) = p.metrics.get("map50") {
                self.map50 = Some(v);
            }
            if let Some(&v) = p.metrics.get("val_loss") {
                self.val_loss = Some(v);
            }
        }
        while self.history.len() > MAX_HISTORY {
            self.history.remove(0);
        }
        self.best = best_by(self.rule_history(), self.rule_key());
        self.since_best = self.since_improvement();
    }

    /// The metric the run selects by: its setting, `map` from a [`SelectFallback`] on (and for a
    /// record from before the setting).
    pub fn select_metric(&self) -> SelectMetric {
        match &self.settings {
            Some(s) if self.select_fallback.is_none() => s.select_metric,
            _ => SelectMetric::Map,
        }
    }

    /// The metric id the best epoch and the rule follow, as the script's `Selection.key`: after a
    /// [`SelectFallback`] `map` (mAP over all classes, else mAP 50); while [`Self::support`] found
    /// classes with enough validation boxes its `key` (`f2_sup`: the average over them; `iou` has
    /// no such twin); else the selected metric's id (its all-class value).
    pub fn rule_key(&self) -> &str {
        let id = self.select_metric().id();
        if self.select_fallback.is_some() {
            return id;
        }
        match &self.support {
            Some(s)
                if !s.fell_back
                    && s.key.strip_suffix("_sup") == Some(id)
                    && metric(&s.key).is_some() =>
            {
                &s.key
            }
            _ => id,
        }
    }

    /// The history the best epoch and the rule see: all of it, or from a [`SelectFallback`] on
    /// (the script forgets the earlier values there).
    fn rule_history(&self) -> &[EpochPoint] {
        let from = self.select_fallback.as_ref().map_or(0, |f| f.epoch);
        let at = self.history.partition_point(|p| p.epoch < from);
        self.history.get(at..).unwrap_or_default()
    }

    /// The rule's state over the history ([`rule_values`] of the selected metric).
    fn rule_state(&self) -> Tracker {
        let mut t = Tracker::new(self.min_delta, self.smooth);
        for (epoch, v) in rule_values_by(self.rule_history(), self.rule_key()) {
            t.update(epoch, v);
        }
        t
    }

    /// Epochs since the rule's last improvement over the history, or since the last extension
    /// ([`Self::converge_point`]); 0 without a value.
    fn since_improvement(&self) -> u32 {
        let t = self.rule_state();
        if t.best.is_none() {
            return 0;
        }
        let restart = self.converge_point.as_ref().map_or(0, |p| p.epoch);
        t.last.saturating_sub(t.best_epoch.max(restart))
    }

    /// The Stop now / Continue notice: while training past the last `converge_point` or in the
    /// anneal, not stopped or exporting. The kept epoch is the highest raw value so far (the
    /// exported checkpoint).
    fn extension_notice(&self) -> Option<ExtensionNotice> {
        if self.stopped.is_some() || self.phase.is_some() {
            return None;
        }
        let t = self.rule_state();
        let key = self.rule_key();
        let label = metric(key).map_or(key, |m| m.short);
        let kept = |epoch: u32, value: Option<f64>| {
            let (keep, best) = match t.top {
                Some(v) if t.top_epoch > 0 => (t.top_epoch, Some(v)),
                _ => (epoch, value),
            };
            (
                keep,
                best.map_or_else(String::new, |b| format!(", {label} {b:.3}")),
            )
        };
        if let Some(a) = &self.anneal {
            let (keep, best) = kept(a.best_epoch, a.best);
            return Some(ExtensionNotice {
                text: format!(
                    "Early stop reached at epoch {} (best epoch {keep}{best}). Lowering the \
                     learning rate until epoch {}, then stopping.",
                    a.epoch, a.until
                ),
                keep_epoch: keep,
                // Its own number: a Continue on an earlier extension does not hide it.
                extension: MAX_EXTENSIONS + 1,
            });
        }
        let p = self.converge_point.as_ref()?;
        let (keep, best) = kept(p.best_epoch, p.best);
        let trend = match (p.value_from, p.value_to) {
            (Some(a), Some(b)) => format!(" ({label} {a:.3} \u{2192} {b:.3})"),
            _ => String::new(),
        };
        Some(ExtensionNotice {
            text: format!(
                "Early stop reached at epoch {} (best epoch {keep}{best}); validation still \
                 improving{trend}. Continuing to epoch {}.",
                p.epoch,
                self.stop_epoch()
            ),
            keep_epoch: keep,
            extension: p.extension,
        })
    }

    /// The epoch the rule stops after when nothing improves from now on:
    /// `max(min_epochs, last improvement + patience)`, at most the run's epochs.
    pub fn stop_epoch(&self) -> u32 {
        if let Some(a) = &self.anneal {
            return a.until;
        }
        let last = self.history.last().map_or(self.epoch, |p| p.epoch);
        let improved = last.saturating_sub(self.since_best);
        let n = self.min_epochs.max(improved.saturating_add(self.patience));
        if self.epochs > 0 {
            n.min(self.epochs)
        } else {
            n
        }
    }

    /// One short line for the Jobs tab: `epoch 12 of 50, best mAP50-95 0.402 at epoch 9`. None
    /// before the epochs are known.
    pub fn brief(&self) -> Option<String> {
        if self.phase.is_some() {
            return Some("exporting the trained model".to_string());
        }
        if let Some(t) = self.stop_text() {
            return Some(t);
        }
        if self.epochs == 0 {
            return None;
        }
        let mut s = format!("epoch {} of {}", self.epoch.max(1), self.epochs);
        if let Some(b) = &self.best {
            let label = best_label(&b.metric);
            s.push_str(&format!(
                ", best {label} {:.3} at epoch {}",
                b.value, b.epoch
            ));
        }
        Some(s)
    }

    /// Seconds of training left, least to most: the run stopping at [`Self::stop_epoch`] (nothing
    /// improves from now on) and the run reaching the epoch cap. `paused_s` of the elapsed time
    /// did no work, so it is the training stage's pauses only. None before the first batch and once the epochs are over.
    pub fn time_left(&self, paused_s: f64) -> Option<(f64, f64)> {
        let f = self.fraction();
        if self.phase.is_some() || f <= 0.0 || f >= 1.0 {
            return None;
        }
        let epochs = f64::from(self.epochs);
        let done = f * epochs;
        let per_epoch = (self.elapsed_s - paused_s).max(0.0) / done;
        let cap = (epochs - done) * per_epoch;
        let stop = self
            .stop_epoch
            .map_or(cap, |e| (f64::from(e) - done).max(0.0) * per_epoch);
        Some((stop.min(cap), cap))
    }

    /// Share of the training done, 0..1: finished epochs plus the share of the current one.
    pub fn fraction(&self) -> f64 {
        if self.stopped.is_some() {
            return 1.0;
        }
        if self.epochs == 0 {
            return 0.0;
        }
        let in_epoch = if self.batches > 0 {
            f64::from(self.batch.min(self.batches)) / f64::from(self.batches)
        } else {
            0.0
        };
        let done = f64::from(self.epoch.saturating_sub(1)) + in_epoch;
        (done / f64::from(self.epochs)).clamp(0.0, 1.0)
    }

    /// "converged at epoch 24 (best 12)" / "finished on request at epoch 7 (best 6)".
    pub fn stop_text(&self) -> Option<String> {
        let s = self.stopped.as_ref()?;
        Some(if s.reason == "finish" {
            format!(
                "finished on request at epoch {} (best {})",
                s.epoch, s.best_epoch
            )
        } else {
            format!("converged at epoch {} (best {})", s.epoch, s.best_epoch)
        })
    }

    /// "epoch 3/50, batch 12/40, loss 2.31, about 40 min left".
    pub fn describe(&self) -> String {
        if let Some(p) = &self.phase {
            let stop = self
                .stop_text()
                .map_or_else(String::new, |t| format!(" ({t})"));
            return format!("{p}: exporting the trained model to ONNX and checking it{stop}");
        }
        if let Some(t) = self.stop_text() {
            return t;
        }
        let note = self
            .note
            .as_ref()
            .map_or_else(String::new, |n| format!(" ({n})"));
        if self.epochs == 0 {
            return format!("starting{note}");
        }
        let mut s = format!("epoch {}/{}", self.epoch.max(1), self.epochs);
        if self.batches > 0 && self.batch < self.batches {
            s.push_str(&format!(", batch {}/{}", self.batch, self.batches));
        }
        if let Some(l) = self.loss {
            s.push_str(&format!(", loss {l:.3}"));
        }
        if let Some(m) = self.map50 {
            s.push_str(&format!(", val mAP50 {m:.3}"));
        }
        if let Some(b) = &self.best {
            let label = best_label(&b.metric);
            s.push_str(&format!(
                ", best {label} {:.3} @ epoch {}",
                b.value, b.epoch
            ));
        }
        if let Some(a) = &self.anneal {
            s.push_str(&format!(
                ", lowering the learning rate until epoch {}, then stopping",
                a.until
            ));
        } else if self.patience > 0 && self.patience < self.epochs && self.since_best > 0 {
            s.push_str(&format!(
                ", {} without improvement (stops after epoch {} if no gain)",
                plural(self.since_best, "epoch"),
                self.stop_epoch()
            ));
        }
        if let Some(p) = self
            .converge_point
            .as_ref()
            .filter(|_| self.anneal.is_none())
        {
            s.push_str(&format!(
                ", extended past epoch {} (validation still improving, {} of {MAX_EXTENSIONS})",
                p.epoch, p.extension
            ));
        }
        if let Some(lr) = self.lr {
            s.push_str(&format!(", lr {}", sci(lr)));
        }
        if let Some(e) = self.eta_s {
            s.push_str(&format!(
                ", about {} left",
                super::estimate::format_duration(e)
            ));
        }
        s.push_str(&note);
        s
    }
}

/// `2.3e-4`: two significant digits (`1e-4` when the second is 0).
pub fn sci(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return format!("{v}");
    }
    let s = format!("{v:.1e}");
    match s.split_once('e') {
        Some((m, e)) => format!("{}e{e}", m.strip_suffix(".0").unwrap_or(m)),
        None => s,
    }
}

fn plural(n: u32, word: &str) -> String {
    format!("{n} {word}{}", if n == 1 { "" } else { "s" })
}

#[cfg(test)]
pub(crate) mod test_python;

#[cfg(test)]
mod tests;
