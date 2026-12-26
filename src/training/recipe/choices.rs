//! The choices of a recipe that are more than a number, with their defaults and what a family's
//! trainer takes: night augmentation ([`Augment`]), RF-DETR's multi-scale training
//! ([`MultiScale`]), the learning-rate schedule ([`LrSchedule`], [`lr_schedules`]) and the metric that
//! picks the best epoch ([`SelectMetric`], [`SELECT_METRICS`]).

use super::*;

/// Synthetic night augmentation, as per-image probabilities (applied by the trainer, see
/// `scripts/train_model.py`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Augment {
    /// Under-exposure (exposure x0.05-0.4 in linear light).
    pub dark: f32,
    /// Shot and read noise.
    pub noise: f32,
    /// Grayscale (IR-like).
    pub gray: f32,
}

impl Augment {
    /// The night preset (plan: darkness, noise and grayscale at p = 0.5, 0.3, 0.5).
    pub const NIGHT: Augment = Augment {
        dark: 0.5,
        noise: 0.3,
        gray: 0.5,
    };

    pub fn is_off(&self) -> bool {
        self.dark == 0.0 && self.noise == 0.0 && self.gray == 0.0
    }
}

/// RF-DETR multi-scale training (rfdetr resizes every batch to one of ~11 sizes up to about
/// 1.4x the input size, see [`super::super::estimate::rfdetr_max_side`]): better accuracy, about twice
/// the memory of the input size alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum MultiScale {
    /// On when the estimate fits a batch of at least [`MULTI_SCALE_MIN_BATCH`] with it on the
    /// run's GPU, else off ([`TrainRecipe::multi_scale_on`]).
    #[default]
    Auto,
    On,
    Off,
}

/// Smallest batch `auto` keeps multi-scale training for.
pub const MULTI_SCALE_MIN_BATCH: u32 = 4;

impl MultiScale {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Some(Self::Auto),
            "on" | "true" | "1" => Some(Self::On),
            "off" | "false" | "0" => Some(Self::Off),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }

    pub fn is_auto(&self) -> bool {
        *self == Self::Auto
    }
}

/// How the learning rate decays over a run (`--lr-scheduler`). Which ones a family takes, and
/// its default, are in [`lr_schedules`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LrSchedule {
    /// Half a cosine from the learning rate down to `lr_min_factor` x it.
    Cosine,
    /// A straight line down to `lr_min_factor` x it.
    Linear,
    /// RF-DETR's step schedule (x0.1 after its drop epoch, 100 by default).
    Step,
}

impl LrSchedule {
    pub const ALL: [LrSchedule; 3] = [Self::Cosine, Self::Linear, Self::Step];

    /// `cosine`, `linear`, `step` (case-insensitive); None for anything else (`""` / `default`
    /// are the caller's "unset").
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cosine" | "cos" => Some(Self::Cosine),
            "linear" => Some(Self::Linear),
            "step" => Some(Self::Step),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::Linear => "linear",
            Self::Step => "step",
        }
    }
}

impl std::fmt::Display for LrSchedule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The metric a run optimizes (`--select-metric`, one of [`SELECT_METRICS`]): it picks the epoch
/// whose weights are exported and is the value of the convergence rule, so a run never stops on
/// one metric and keeps another's best. Ids are [`super::super::progress::METRICS`]'; all are on a 0..1
/// scale, so the family's `min_delta` suits every one. All but `iou` are averaged over the classes
/// with at least [`crate::benchmark::metrics::MIN_CLASS_GT`] validation boxes, every class when none
/// has (the script's `support` event, [`super::super::progress::TrainProgress::rule_key`]); the hints say
/// 20 (a test checks it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SelectMetric {
    #[default]
    Map,
    Map50,
    F1,
    F2,
    #[serde(rename = "f0_5")]
    F05,
    Iou,
}

/// One choice of "Select best by".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectOption {
    pub metric: SelectMetric,
    /// The dropdown's text.
    pub label: &'static str,
    /// What choosing it does, one line.
    pub hint: &'static str,
}

/// Every choice of "Select best by", the default first: the one list behind validation, the
/// page and the CLI.
pub const SELECT_METRICS: [SelectOption; 6] = [
    SelectOption {
        metric: SelectMetric::Map,
        label: "mAP 50-95 (default)",
        hint: "Average precision over IoU 0.5-0.95, averaged over the classes with at least 20 \
               validation boxes: rewards finding objects and tight boxes.",
    },
    SelectOption {
        metric: SelectMetric::Map50,
        label: "mAP 50",
        hint: "Average precision at IoU 0.5, averaged over the classes with at least 20 \
               validation boxes: finding objects counts, exact box fit does not.",
    },
    SelectOption {
        metric: SelectMetric::F1,
        label: "F1",
        hint: "Weighs catching objects and false alarms equally. Averaged over the classes with \
               at least 20 validation boxes at its best confidence threshold, not person or \
               vehicle specific.",
    },
    SelectOption {
        metric: SelectMetric::F2,
        label: "F2 (catch more)",
        hint: "Favours catching objects over false alarms. Averaged over the classes with at \
               least 20 validation boxes at its best confidence threshold, not person or vehicle \
               specific.",
    },
    SelectOption {
        metric: SelectMetric::F05,
        label: "F0.5 (fewer false alarms)",
        hint: "Favours fewer false alarms over catching objects. Averaged over the classes with \
               at least 20 validation boxes at its best confidence threshold, not person or \
               vehicle specific.",
    },
    SelectOption {
        metric: SelectMetric::Iou,
        label: "Mean IoU (box tightness)",
        hint: "Box tightness of the matched boxes only: it ignores missed objects, so it can \
               prefer a model that misses more.",
    },
];

impl SelectMetric {
    /// The metric id (`map`, `f0_5`, ...), as in [`super::super::progress::METRICS`] and the script.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Map => "map",
            Self::Map50 => "map50",
            Self::F1 => "f1",
            Self::F2 => "f2",
            Self::F05 => "f0_5",
            Self::Iou => "iou",
        }
    }

    /// The name in notices and logs (the metric's `short`: `mAP`, `F0.5`); the script's
    /// `SELECT_LABELS` (parity-tested).
    pub fn short(self) -> &'static str {
        super::super::progress::metric(self.id()).map_or(self.id(), |m| m.short)
    }

    /// An id of [`SELECT_METRICS`] (case-insensitive); see [`select_metric_error`].
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        SELECT_METRICS
            .iter()
            .map(|o| o.metric)
            .find(|m| m.id().eq_ignore_ascii_case(s))
    }

    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// "'x' is not one of map, map50, f1, f2, f0_5, iou".
pub fn select_metric_error(value: &str) -> String {
    let ids: Vec<&str> = SELECT_METRICS.iter().map(|o| o.metric.id()).collect();
    format!("'{value}' is not one of {}", ids.join(", "))
}

/// The learning-rate schedules a family's trainer supports.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LrSchedules {
    /// The trainer's schedule when none is set.
    pub default: LrSchedule,
    /// Every schedule the trainer takes (`default` first).
    pub allowed: &'static [LrSchedule],
    /// The final learning rate as a share of the starting one when none is set (Ultralytics'
    /// `lrf` 0.01; the script's RF-DETR cosine and anneal 0.1; transformers decays to 0).
    pub min_factor: f32,
}

/// The schedules of `family`'s trainer: YOLO (Ultralytics) linear | cosine, final factor 0.01;
/// RF-DETR cosine | step, 0.1 (also its anneal's); RT-DETRv2 / D-FINE (transformers) cosine |
/// linear, 0 (a factor above 0 needs cosine: transformers' linear schedule always ends at 0).
pub const fn lr_schedules(family: TrainFamily) -> LrSchedules {
    match family.trainer() {
        catalog::Trainer::Ultralytics => LrSchedules {
            default: LrSchedule::Linear,
            allowed: &[LrSchedule::Linear, LrSchedule::Cosine],
            min_factor: 0.01,
        },
        catalog::Trainer::RfDetr => LrSchedules {
            default: LrSchedule::Cosine,
            allowed: &[LrSchedule::Cosine, LrSchedule::Step],
            min_factor: 0.1,
        },
        catalog::Trainer::Transformers => LrSchedules {
            default: LrSchedule::Cosine,
            allowed: &[LrSchedule::Cosine, LrSchedule::Linear],
            min_factor: 0.0,
        },
    }
}

/// The default learning rate of `family`, for the page's placeholder and hints.
pub const fn default_lr_label(family: TrainFamily) -> &'static str {
    match family.trainer() {
        catalog::Trainer::Ultralytics => "auto (optimizer picks)",
        catalog::Trainer::RfDetr => "1e-4 (5e-5 under 1000 unique frames)",
        catalog::Trainer::Transformers => "1e-4",
    }
}

/// Why `schedule` / `min_factor` do not suit `family` (None = they do; None values are the
/// family's defaults and always suit).
pub fn lr_schedule_error(
    family: TrainFamily,
    schedule: Option<LrSchedule>,
    min_factor: Option<f32>,
) -> Option<String> {
    let s = lr_schedules(family);
    if let Some(f) = min_factor
        && !(f.is_finite() && (0.0..=1.0).contains(&f))
    {
        return Some(format!(
            "the final learning rate factor must be between 0 and 1, got {f}"
        ));
    }
    if let Some(sch) = schedule
        && !s.allowed.contains(&sch)
    {
        let names: Vec<&str> = s.allowed.iter().map(|x| x.as_str()).collect();
        return Some(format!(
            "{} has no '{sch}' learning rate schedule; choose {} (default {}) or leave it on \
             default",
            family.title(),
            names.join(" or "),
            s.default
        ));
    }
    if family.trainer() == catalog::Trainer::Transformers
        && schedule == Some(LrSchedule::Linear)
        && min_factor.is_some_and(|f| f > 0.0)
    {
        return Some(format!(
            "{}'s linear schedule always decays to 0: pick the cosine schedule for a final \
             learning rate factor above 0, or leave the factor empty",
            family.title()
        ));
    }
    None
}
