//! [`TrainRecipe`]: what to train (family, size, base weights, input size, epochs, patience,
//! batch, learning rate, night augmentation), its validation, the per-family starting points
//! ([`recommended`]) and the trained model's default name.

use crate::resources::catalog::{self, Resource, TrainFamily};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// Most images per batch.
pub const MAX_BATCH: u32 = 256;
/// Input size bounds.
pub const MIN_IMGSZ: u32 = 160;
pub const MAX_IMGSZ: u32 = 1536;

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
/// 1.4x the input size, see [`super::estimate::rfdetr_max_side`]): better accuracy, about twice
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

/// The short side rfdetr's scale-jitter branch resizes a training image to before its random crop
/// (`SmallestMaxSize` 400 / 500 / 600 in `rfdetr.datasets.coco`, on by default): a prepared image
/// keeps at least this ([`TrainRecipe::prepared_short_side`]).
pub const RFDETR_JITTER_FLOOR: u32 = 600;
/// Ultralytics' prepared short side as a fraction of `imgsz` (3 / 2).
pub const ULTRALYTICS_PREPARED_FACTOR: (u32, u32) = (3, 2);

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
/// one metric and keeps another's best. Ids are [`super::progress::METRICS`]'; all are on a 0..1
/// scale, so the family's `min_delta` suits every one. All but `iou` are averaged over the classes
/// with at least [`crate::benchmark::metrics::MIN_CLASS_GT`] validation boxes, every class when none
/// has (the script's `support` event, [`super::progress::TrainProgress::rule_key`]); the hints say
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
    /// The metric id (`map`, `f0_5`, ...), as in [`super::progress::METRICS`] and the script.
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
        super::progress::metric(self.id()).map_or(self.id(), |m| m.short)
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

/// A family's starting point for fine-tuning: with early stopping on, `epochs` is a cap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Recommended {
    pub epochs: u32,
    /// Epochs without an improvement of more than `min_delta` before the run stops.
    pub patience: u32,
    /// No convergence stop before this epoch.
    pub min_epochs: u32,
    /// Smallest gain of the selected metric ([`SelectMetric`], all 0..1) that counts as an
    /// improvement.
    pub min_delta: f32,
    /// The gain is measured on the mean of its last `smooth` values, so one noisy peak of a small
    /// validation split does not start the countdown (1 = the raw value).
    pub smooth: u32,
    /// Learning rate; None = the trainer's default (rfdetr and the transformers recipe: 1e-4).
    pub lr: Option<f32>,
}

impl Recommended {
    /// `min_delta` as the f64 the training script parses from its decimal text (`0.001`), so the
    /// display twin of its rule ([`super::progress::convergence_decision`]) decides alike.
    pub fn min_delta_f64(&self) -> f64 {
        self.min_delta.to_string().parse().unwrap_or(0.0)
    }
}

/// The starting point of `family`. Sources: the Ultralytics fine-tuning guide
/// (<https://docs.ultralytics.com/guides/finetuning-guide>: patience 10-20 when fine-tuning) and
/// the RF-DETR training docs (<https://rfdetr.roboflow.com/learn/train/>: 100 epochs, lr 1e-4,
/// patience 10, min_delta 0.001); RT-DETRv2 / D-FINE converge in fewer epochs from COCO weights.
pub const fn recommended(family: TrainFamily) -> Recommended {
    let (epochs, patience) = match family {
        TrainFamily::Yolo26 | TrainFamily::Yolo11 | TrainFamily::Yolov8 => (100, 15),
        TrainFamily::Rfdetr => (100, 10),
        TrainFamily::Rtdetrv2 | TrainFamily::Dfine => (80, 10),
    };
    Recommended {
        epochs,
        patience,
        min_epochs: 10,
        min_delta: 0.001,
        smooth: 3,
        lr: None,
    }
}

/// Validation splits below this many images make the per-epoch mAP noisy (run
/// 20261030-010233-b69d: 16 images, +-0.05 between epochs): a recommended patience doubles there.
pub const SMALL_VALID_IMAGES: usize = 50;

/// Training splits below this many unique frames get RF-DETR's [`SMALL_DATASET_LR`] when no
/// learning rate is typed: its default 1e-4 (encoder 1.5e-4) is sized for larger sets and
/// overshoots a few hundred images (run 20261031-025744-2a83). Unique: repeats add no new images,
/// 423 frames balanced to 1,019 lines overshot like 423.
pub const SMALL_TRAIN_IMAGES: usize = 1000;
/// RF-DETR's learning rate on a small training split ([`SMALL_TRAIN_IMAGES`]).
pub const SMALL_DATASET_LR: f32 = 5e-5;
/// RF-DETR's backbone (encoder) learning rate is this multiple of its learning rate (its
/// defaults: 1e-4 / 1.5e-4).
pub const RFDETR_ENCODER_LR_RATIO: f64 = 1.5;
/// Shortest anneal ([`TrainRecipe::anneal_epochs`]).
pub const MIN_ANNEAL_EPOCHS: u32 = 5;

/// The learning rates a run trains with ([`TrainRecipe::effective_lr`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LearningRate {
    /// `--lr`.
    pub lr: f32,
    /// `--lr-encoder` (RF-DETR's backbone); None for families without one.
    pub encoder: Option<f32>,
    /// The small-dataset default ([`SMALL_DATASET_LR`]), not a typed rate.
    pub small_dataset: bool,
}

/// `x * factor` rounded to the nearest f32 of the decimal value (the script parses the decimal
/// text: `1e-4 * 1.5` is passed as `0.00015`, not `0.00015000001`).
fn scaled(x: f32, factor: f64) -> f32 {
    let exact: f64 = x.to_string().parse().unwrap_or(f64::from(x));
    (exact * factor).to_string().parse().unwrap_or(x)
}

/// One training run's model choice and hyper-parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainRecipe {
    pub family: TrainFamily,
    /// As the family spells it (`n`, `nano`, `s`, ...).
    pub size: String,
    /// Base weights resource id (`model:yolo26n`, `train-base:rfdetr-nano`); None = the family's
    /// pin for the size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_weights: Option<String>,
    pub imgsz: u32,
    pub epochs: u32,
    /// Stop after this many epochs without an improvement of the selected metric (0 = off; a
    /// recipe queued before early stopping existed reads as 0, its old behaviour).
    #[serde(default)]
    pub patience: u32,
    /// `patience` is the family's recommendation (nothing typed, `training.patience` unset), so a
    /// small validation split may double it ([`Self::convergence_patience`]); a typed patience is
    /// never changed (a recipe queued before this field existed reads as typed).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub patience_recommended: bool,
    pub batch: u32,
    /// Learning rate; None = the trainer's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lr: Option<f32>,
    /// Learning-rate schedule (`--lr-scheduler`); None = the family's default
    /// ([`lr_schedules`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lr_schedule: Option<LrSchedule>,
    /// Final learning rate as a share of the starting one (`--lr-min-factor`, 0-1); None = the
    /// family's default ([`lr_schedules`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lr_min_factor: Option<f32>,
    /// What picks the exported epoch and drives the convergence rule (`--select-metric`, passed
    /// only when not the default).
    #[serde(default, skip_serializing_if = "SelectMetric::is_default")]
    pub select_metric: SelectMetric,
    #[serde(default)]
    pub augment: Augment,
    /// RF-DETR only (other families ignore it).
    #[serde(default, skip_serializing_if = "MultiScale::is_auto")]
    pub multi_scale: MultiScale,
}

impl TrainRecipe {
    /// Defaults for `family` / `size`: the size's input size, the [`recommended`] epochs and
    /// patience, batch 8 (4 for RF-DETR), no augmentation. Errors when the size is not one of the
    /// family's.
    pub fn new(family: TrainFamily, size: &str) -> Result<Self> {
        let Some(size) = family.size(size) else {
            bail!(
                "{} has no size '{size}'; choose one of {}",
                family.title(),
                family.sizes().join(", ")
            );
        };
        let rec = recommended(family);
        Ok(Self {
            family,
            size: size.to_string(),
            base_weights: None,
            imgsz: family.default_imgsz(size),
            epochs: rec.epochs,
            patience: rec.patience,
            patience_recommended: true,
            batch: if family == TrainFamily::Rfdetr { 4 } else { 8 },
            lr: rec.lr,
            lr_schedule: None,
            lr_min_factor: None,
            select_metric: SelectMetric::Map,
            augment: Augment::default(),
            multi_scale: MultiScale::Auto,
        })
    }

    /// The patience the run trains with on `valid_images` validation images, and the `train.log`
    /// line that explains the rule: a recommended patience doubles below [`SMALL_VALID_IMAGES`]
    /// (at most the epochs); a typed one is kept. Unless the run selects by `iou`, the line says
    /// the metric is averaged over the classes with at least
    /// [`crate::benchmark::metrics::MIN_CLASS_GT`] validation boxes (the script names them at its
    /// first validation).
    pub fn convergence_patience(&self, valid_images: usize) -> (u32, String) {
        let smooth = recommended(self.family).smooth;
        let metric = self.select_metric.short();
        let window = if smooth > 1 {
            format!("{metric} averaged over the last {smooth} epochs")
        } else {
            format!("{metric} of each epoch")
        };
        let over = if self.select_metric == SelectMetric::Iou {
            String::new()
        } else {
            format!(
                " (by the classes with at least {} validation boxes, every class when none has)",
                crate::benchmark::metrics::MIN_CLASS_GT
            )
        };
        if self.patience_recommended && self.patience > 0 && valid_images < SMALL_VALID_IMAGES {
            let p = self.patience.saturating_mul(2).min(self.epochs);
            if p != self.patience {
                return (
                    p,
                    format!(
                        "convergence{over}: {valid_images} validation images (< \
                         {SMALL_VALID_IMAGES}): patience {p} instead of {}; {window}",
                        self.patience
                    ),
                );
            }
        }
        let typed = if self.patience_recommended {
            ""
        } else {
            " (set)"
        };
        (
            self.patience,
            format!(
                "convergence{over}: {valid_images} validation images: patience {}{typed}; \
                 {window}",
                self.patience
            ),
        )
    }

    /// Whether the convergence stop can end the run before its last epoch (patience on and
    /// below the epochs); else the run gets a warning that early stopping is off.
    pub fn early_stopping(&self) -> bool {
        self.patience > 0 && self.patience < self.epochs
    }

    /// The learning rates of a run on `train_frames` unique training frames (balancing and
    /// oversampling repeats counted once); None = the trainer's defaults. RF-DETR: a typed `lr` with an encoder rate of [`RFDETR_ENCODER_LR_RATIO`] x it,
    /// else below [`SMALL_TRAIN_IMAGES`] the [`SMALL_DATASET_LR`] (encoder 7.5e-5), else None.
    /// Other families: the typed `lr` only (no separate encoder rate).
    pub fn effective_lr(&self, train_frames: usize) -> Option<LearningRate> {
        let rfdetr = self.family == TrainFamily::Rfdetr;
        let (lr, small_dataset) = match self.lr {
            Some(lr) => (lr, false),
            None if rfdetr && train_frames < SMALL_TRAIN_IMAGES => (SMALL_DATASET_LR, true),
            None => return None,
        };
        Some(LearningRate {
            lr,
            encoder: rfdetr.then(|| scaled(lr, RFDETR_ENCODER_LR_RATIO)),
            small_dataset,
        })
    }

    /// The schedule the run trains with: `lr_schedule`, else the family's default.
    pub fn effective_lr_schedule(&self) -> LrSchedule {
        self.lr_schedule
            .unwrap_or(lr_schedules(self.family).default)
    }

    /// The final learning-rate factor the run trains with: `lr_min_factor`, else the family's
    /// default.
    pub fn effective_lr_min_factor(&self) -> f32 {
        self.lr_min_factor
            .unwrap_or(lr_schedules(self.family).min_factor)
    }

    /// The `train.log` line of [`Self::effective_lr`] ("lr: ..."), with the schedule and its
    /// final factor ("; schedule cosine (default), final factor 0.1 (default)").
    pub fn lr_line(&self, train_frames: usize) -> String {
        let tag = |set: bool| if set { " (set)" } else { " (default)" };
        let factor = if self.effective_lr_schedule() == LrSchedule::Step {
            // rfdetr's step drop is its own; the factor only ends the anneal.
            "anneal factor"
        } else {
            "final factor"
        };
        format!(
            "{}; schedule {}{}, {factor} {}{}",
            self.lr_rate_text(train_frames),
            self.effective_lr_schedule(),
            tag(self.lr_schedule.is_some()),
            self.effective_lr_min_factor(),
            tag(self.lr_min_factor.is_some()),
        )
    }

    fn lr_rate_text(&self, train_frames: usize) -> String {
        match self.effective_lr(train_frames) {
            None => format!("lr: {train_frames} unique training frames: the trainer's default"),
            Some(r) => {
                let enc = r
                    .encoder
                    .map_or_else(String::new, |e| format!(", encoder {e}"));
                let why = if r.small_dataset {
                    format!(
                        " ({train_frames} unique training frames < {SMALL_TRAIN_IMAGES}: lower than \
                         RF-DETR's default 0.0001 for small datasets)"
                    )
                } else {
                    " (set)".into()
                };
                format!("lr: {}{enc}{why}", r.lr)
            }
        }
    }

    /// Epochs the script's convergence rule trains on with a lowered learning rate once it
    /// reaches a stop point (`--anneal`, 0 = stop there): RF-DETR, with early stopping on,
    /// `max(5, ceil(patience / 2))`; its step schedule would otherwise never decay before a stop.
    /// 0 for the other trainers (their schedules already decay over the run).
    pub fn anneal_epochs(&self) -> u32 {
        if self.family != TrainFamily::Rfdetr || !self.early_stopping() {
            return 0;
        }
        MIN_ANNEAL_EPOCHS.max(self.patience.div_ceil(2))
    }

    /// Whether RF-DETR trains multi-scale on a GPU with `memory_mb` for the estimate (0 =
    /// unknown) on `target` (CUDA and MPS memory are estimated apart): `on` / `off` as set;
    /// `auto` = on when the estimate with it on fits a batch of at least
    /// [`MULTI_SCALE_MIN_BATCH`]. Always false for the other families.
    pub fn multi_scale_on(&self, memory_mb: u64, target: super::estimate::Target) -> bool {
        if self.family != TrainFamily::Rfdetr {
            return false;
        }
        match self.multi_scale {
            MultiScale::On => true,
            MultiScale::Off => false,
            MultiScale::Auto => {
                memory_mb == 0
                    || super::estimate::suggest_batch_with(
                        self.family,
                        &self.size,
                        self.imgsz,
                        memory_mb,
                        true,
                        target,
                    )
                    .is_some_and(|b| b >= MULTI_SCALE_MIN_BATCH)
            }
        }
    }

    /// The short side, in pixels, the run's train and validation images are re-encoded to when
    /// the dataset is prepared (`dataset::Options::prepared_short_side`; never upscaled, the
    /// held-out frames stay full size), with RF-DETR's multi-scale training on or off
    /// ([`Self::multi_scale_on`]). What each trainer reads of an image at most:
    /// - RF-DETR: the larger of its largest training side ([`super::estimate::rfdetr_max_side`]
    ///   with multi-scale on, else `imgsz`; its square resize stretches to it) and
    ///   [`RFDETR_JITTER_FLOOR`], the short side its scale-jitter branch resizes to before the crop
    ///   (rfdetr's `draft_size_for_transforms`, which decodes no smaller than this either);
    /// - Ultralytics: [`ULTRALYTICS_PREPARED_FACTOR`] x `imgsz` (it resizes the long side to
    ///   `imgsz` before its augmentations, so this leaves room for its zoom);
    /// - transformers (RT-DETRv2, D-FINE): `imgsz` (its image processor stretches to `imgsz` x
    ///   `imgsz`). Pure.
    pub fn prepared_short_side(&self, multi_scale: bool) -> u32 {
        match self.family.trainer() {
            catalog::Trainer::RfDetr => {
                let side = if multi_scale {
                    super::estimate::rfdetr_max_side(&self.size, self.imgsz)
                } else {
                    self.imgsz
                };
                side.max(RFDETR_JITTER_FLOOR)
            }
            catalog::Trainer::Ultralytics => {
                (self.imgsz * ULTRALYTICS_PREPARED_FACTOR.0).div_ceil(ULTRALYTICS_PREPARED_FACTOR.1)
            }
            catalog::Trainer::Transformers => self.imgsz,
        }
    }

    /// `yolo26n`, `rfdetr-nano`, `rt-detrv2-s`, `dfine-s`.
    pub fn label(&self) -> String {
        self.family.base_name(&self.size)
    }

    /// The base weights resource (explicit, else the family's pin).
    pub fn base(&self) -> Result<&'static Resource> {
        match &self.base_weights {
            Some(id) => {
                let Some(r) = catalog::find_base_weights(id) else {
                    bail!("unknown base weights '{id}'");
                };
                let ok = match self.family.trainer() {
                    catalog::Trainer::Ultralytics => r.model_name().is_some_and(|n| {
                        n.starts_with(match self.family {
                            TrainFamily::Yolo26 => "yolo26",
                            TrainFamily::Yolo11 => "yolo11",
                            _ => "yolov8",
                        })
                    }),
                    _ => r.id.contains(match self.family {
                        TrainFamily::Rfdetr => ":rfdetr-",
                        TrainFamily::Rtdetrv2 => ":rtdetrv2-",
                        _ => ":dfine-",
                    }),
                };
                if !ok {
                    bail!(
                        "base weights '{id}' are not {} weights",
                        self.family.title()
                    );
                }
                Ok(r)
            }
            None => catalog::base_weights(self.family, &self.size).ok_or_else(|| {
                anyhow::anyhow!("no base weights for {} {}", self.family.title(), self.size)
            }),
        }
    }

    /// Check every field; errors say what is allowed.
    pub fn validate(&self) -> Result<()> {
        let Some(size) = self.family.size(&self.size) else {
            bail!(
                "{} has no size '{}'; choose one of {}",
                self.family.title(),
                self.size,
                self.family.sizes().join(", ")
            );
        };
        if size != self.size {
            bail!("size '{}' must be spelled '{size}'", self.size);
        }
        let step = self.family.imgsz_step(size);
        if !(MIN_IMGSZ..=MAX_IMGSZ).contains(&self.imgsz) || !self.imgsz.is_multiple_of(step) {
            bail!(
                "input size {} must be a multiple of {step} between {MIN_IMGSZ} and {MAX_IMGSZ} \
                 (default {})",
                self.imgsz,
                self.family.default_imgsz(size)
            );
        }
        if !(1..=super::config::MAX_EPOCHS).contains(&self.epochs) {
            bail!(
                "epochs must be between 1 and {}, got {}",
                super::config::MAX_EPOCHS,
                self.epochs
            );
        }
        if self.patience > self.epochs {
            bail!(
                "patience ({}) must not exceed the epochs ({}); 0 turns early stopping off",
                self.patience,
                self.epochs
            );
        }
        if !(1..=MAX_BATCH).contains(&self.batch) {
            bail!(
                "batch must be between 1 and {MAX_BATCH}, got {}",
                self.batch
            );
        }
        if let Some(lr) = self.lr
            && !(lr.is_finite() && lr > 0.0 && lr < 1.0)
        {
            bail!("learning rate must be above 0 and below 1, got {lr}");
        }
        if let Some(e) = lr_schedule_error(self.family, self.lr_schedule, self.lr_min_factor) {
            bail!("{e}");
        }
        for (k, p) in [
            ("darkness", self.augment.dark),
            ("noise", self.augment.noise),
            ("grayscale", self.augment.gray),
        ] {
            if !(p.is_finite() && (0.0..=1.0).contains(&p)) {
                bail!("{k} augmentation probability must be between 0 and 1, got {p}");
            }
        }
        self.base()?;
        Ok(())
    }

    /// Default name of the trained model: `<prefix>-yolo26n-20261022-1930`, the prefix being the
    /// scene filter's label (`custom`, `day`, `night`, `ir`, ... see `SceneFilter::label`;
    /// `stamp` = `YYYYMMDD-HHMM`).
    pub fn default_name(&self, prefix: &str, stamp: &str) -> String {
        format!("{prefix}-{}-{stamp}", self.label())
    }
}

/// `(family, size)` of a model label: `yolo26n`, `yolo11s`, `yolov8m`, `rfdetr-nano`,
/// `rf-detr-small`, `rt-detrv2-s`, `rtdetrv2-m`, `dfine-l`, `d-fine-x` (case-insensitive).
pub fn parse_label(label: &str) -> Option<(TrainFamily, &'static str)> {
    let l = label.trim().to_ascii_lowercase().replace('_', "-");
    for (prefix, family) in [
        ("yolo26", TrainFamily::Yolo26),
        ("yolo11", TrainFamily::Yolo11),
        ("yolov8", TrainFamily::Yolov8),
        ("rf-detr-", TrainFamily::Rfdetr),
        ("rfdetr-", TrainFamily::Rfdetr),
        ("rt-detrv2-", TrainFamily::Rtdetrv2),
        ("rtdetrv2-", TrainFamily::Rtdetrv2),
        ("d-fine-", TrainFamily::Dfine),
        ("dfine-", TrainFamily::Dfine),
    ] {
        if let Some(rest) = l.strip_prefix(prefix) {
            let rest = rest.trim_start_matches('-');
            return family.size(rest).map(|s| (family, s));
        }
    }
    None
}

/// A model name that is safe in a URL path and as a file stem on every OS: a Windows reserved
/// device name (`nul`, `aux.v2`, `COM1`, [`crate::fsx::is_windows_reserved`]) is refused
/// everywhere, so a config stays portable (on Windows `<name>.onnx` would open the device).
pub fn valid_model_name(name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        && !name.starts_with('.');
    if !ok {
        bail!(
            "model name '{name}' must be 1-64 characters of letters, digits, '-', '_' and '.' (not \
             starting with '.')"
        );
    }
    if crate::fsx::is_windows_reserved(name) {
        bail!(
            "model name '{name}' is a Windows device name (CON, PRN, AUX, NUL, COM0-9, LPT0-9, \
             before the first '.'), which cannot be a file name there; choose another name"
        );
    }
    Ok(())
}

/// What a queue form or `train run` typed for a run, already parsed (string parsing stays at the
/// two edges, where its errors are worded for the form or the command line); `None` = not given.
#[derive(Debug, Clone, Copy)]
pub struct RecipeInputs {
    pub epochs: Option<u32>,
    pub patience: Option<u32>,
    pub imgsz: Option<u32>,
    pub batch: Option<u32>,
    pub lr: Option<f32>,
    pub lr_schedule: Option<LrSchedule>,
    pub lr_min_factor: Option<f32>,
    pub select_metric: Option<SelectMetric>,
    pub augment: Augment,
    pub multi_scale: MultiScale,
}

/// The recipe of one run of `family` / `size`: the typed values over the saved `training` settings
/// over the family's recommendation; the batch is the chosen GPU's suggestion (`cap`, at most 16)
/// when none was typed. The one place both `train run` and the Train tab's queue form build it.
pub fn build_recipe(
    family: TrainFamily,
    size: &str,
    typed: &RecipeInputs,
    training: &super::config::TrainingConfig,
    cap: &super::capability::Capability,
) -> Result<TrainRecipe> {
    let mut r = TrainRecipe::new(family, size)?;
    r.epochs = typed.epochs.unwrap_or_else(|| training.epochs_for(family));
    // A typed patience is checked against the epochs; a default one is capped by them.
    r.patience = typed
        .patience
        .unwrap_or_else(|| training.patience_for(family).min(r.epochs));
    r.patience_recommended = typed.patience.is_none() && training.patience.is_none();
    if let Some(i) = typed.imgsz {
        r.imgsz = i;
    }
    r.batch = typed.batch.unwrap_or_else(|| {
        cap.family(family)
            .and_then(|x| x.sizes.iter().find(|s| s.size == size))
            .and_then(|s| s.suggested_batch)
            .unwrap_or(r.batch)
            .min(16)
    });
    training.apply_lr(&mut r, typed.lr, typed.lr_schedule, typed.lr_min_factor);
    r.select_metric = training.select_metric_for(typed.select_metric);
    r.augment = typed.augment;
    r.multi_scale = typed.multi_scale;
    Ok(r)
}

#[cfg(test)]
mod tests;
