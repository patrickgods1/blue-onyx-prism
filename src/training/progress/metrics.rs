//! The metrics of an epoch: the stable ids with their names and formats ([`METRICS`]), the id of a
//! trainer's raw key ([`canonical`]), and how much of them is kept.

use serde::Serialize;

/// Longest metric key kept.
pub const MAX_METRIC_KEY: usize = 64;
/// Most metrics kept per epoch (known ids first, then raw keys in order); the script's
/// `MAX_METRICS` (parity-tested).
pub const MAX_METRICS_PER_EPOCH: usize = 96;
/// Most epochs kept in [`TrainProgress::history`] (the oldest go first).
///
/// [`TrainProgress::history`]: super::TrainProgress::history
pub const MAX_HISTORY: usize = super::super::config::MAX_EPOCHS as usize;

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
