//! The training script's events: one `@train {json}` line each ([`TrainEvent`], [`parse_line`]),
//! and what the longer ones carry.

use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;

/// The tag of the training script's events (`@train {json}`, read by
/// [`super::super::pyenv::parse_event`]).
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
        ///
        /// [`canonical`]: super::canonical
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
/// on the same line; the one rule of [`super::super::pyenv::parse_event`]). Unknown events and bad JSON
/// are None.
pub fn parse_line(line: &str) -> Option<TrainEvent> {
    super::super::pyenv::parse_event(line, TAG).and_then(|v| serde_json::from_value(v).ok())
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
///
/// [`metric_rising`]: super::metric_rising
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ConvergePoint {
    pub epoch: u32,
    /// The epoch whose checkpoint a stop now keeps (highest raw value of the selected metric).
    pub best_epoch: u32,
    pub best: Option<f64>,
    pub rising: bool,
    /// Mean smoothed value of the earlier / later half of the patience window ([`halves`]).
    ///
    /// [`halves`]: super::halves
    pub value_from: Option<f64>,
    pub value_to: Option<f64>,
    /// 1 for the first extension, at most [`MAX_EXTENSIONS`].
    ///
    /// [`MAX_EXTENSIONS`]: super::MAX_EXTENSIONS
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
///
/// [`TrainProgress::rule_key`]: super::TrainProgress::rule_key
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
