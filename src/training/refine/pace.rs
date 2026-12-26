//! The fold models' recipe ([`choose_recipe`]: the newest finished training run's, else RF-DETR
//! nano) and how long a check takes: the pace that run measured ([`pace_of`]), else a guess
//! ([`check_seconds`]).

use super::super::capability::Capability;
use super::super::progress::EpochPoint;
use super::super::recipe::TrainRecipe;
use super::super::service::{RunRecord, RunState};
use super::super::task::Known;
use super::report::RecipeInfo;
use crate::config::Config;
use crate::resources::catalog::TrainFamily;
use anyhow::Result;
use serde::{Deserialize, Serialize};

/// The default recipe when no training run finished: RF-DETR nano, the model that fits a UHD 630.
pub const DEFAULT_FAMILY: TrainFamily = TrainFamily::Rfdetr;
pub const DEFAULT_SIZE: &str = "nano";
/// Cost of a fold beyond its training epochs, seconds: the environment self-check, the fold's
/// dataset export, the wait for memory and the ONNX export with its check, loading the fold model,
/// its detections on the held-out frames and the writes.
///
/// Measured (November 2026, GTX 1070 Ti, RF-DETR nano at 384 px, batch 8, 8 epochs, 851 frames
/// in 4 folds: 638 training and about 213 held-out frames per fold; two checks of 4,204 s and
/// 4,096 s): a fold took about 1,010 s, of which the 8 epochs (with their validation) took about
/// 576 s (72 s each) and everything else about 430 s. The detections are in this one figure: the
/// measurement does not separate them from the other steps, so no per-frame cost is claimed.
pub const FOLD_OVERHEAD_S: f64 = 430.0;

/// The training runs of `config`'s `runs.json`, read once per plan or preview: the records that
/// parse, and whether there may be others ([`super::super::task::read_known`]: read only, `runs.json` is
/// never written, moved or repaired here).
pub fn read_runs(config: &Config) -> Known<RunRecord> {
    super::super::task::read_known(&super::super::runs_file(config))
}

/// The recipe of the newest finished (Done) training run of `runs`, by its `created` time; None
/// when there is none.
pub fn newest_done_recipe(runs: &[RunRecord]) -> Option<TrainRecipe> {
    newest_done_run(runs).map(|r| r.request.recipe.clone())
}

/// The record of [`newest_done_recipe`]'s run (the last of the newest on a tie).
fn newest_done_run(runs: &[RunRecord]) -> Option<&RunRecord> {
    runs.iter()
        .filter(|r| r.state == RunState::Done)
        .max_by(|a, b| a.created.cmp(&b.created))
}

/// The fold models' recipe ([`choose_recipe`]) and, when it is the newest finished run's, that
/// run's record (for its measured pace, [`pace_of`]).
pub(super) struct Chosen {
    pub(super) recipe: TrainRecipe,
    pub(super) from: String,
    pub(super) run: Option<RunRecord>,
}

/// The fold models' recipe and where it came from: the newest finished training run's model, input
/// size, batch and multi-scale choice (a batch it finished with fits the GPU), else RF-DETR nano at
/// the GPU's suggested batch; `epochs` epochs with early stopping off (patience 0: every epoch
/// runs, the best raw epoch is exported), the default learning rate and no augmentation.
pub fn choose_recipe(
    config: &Config,
    epochs: u32,
    cap: &Capability,
) -> Result<(TrainRecipe, String)> {
    let c = choose(&read_runs(config), epochs, cap)?;
    Ok((c.recipe, c.from))
}

/// [`choose_recipe`] from the runs `known` ([`read_runs`]), keeping the run record the recipe came
/// from.
pub(super) fn choose(known: &Known<RunRecord>, epochs: u32, cap: &Capability) -> Result<Chosen> {
    let usable =
        |r: &TrainRecipe| cap.family(r.family).is_none_or(|f| f.available) && r.validate().is_ok();
    let previous = newest_done_run(&known.records)
        .filter(|run| usable(&run.request.recipe))
        .and_then(|run| {
            let p = &run.request.recipe;
            let mut r = TrainRecipe::new(p.family, &p.size).ok()?;
            r.imgsz = p.imgsz;
            r.batch = p.batch;
            r.multi_scale = p.multi_scale;
            r.base_weights = p.base_weights.clone();
            Some((r, run))
        });
    let run = previous.as_ref().map(|(_, run)| (*run).clone());
    let (mut r, from) = match previous.map(|(r, _)| r) {
        Some(r) => {
            let from = format!("the newest finished training run ({})", r.label());
            (r, from)
        }
        None => {
            let mut r = TrainRecipe::new(DEFAULT_FAMILY, DEFAULT_SIZE)?;
            r.batch = cap
                .family(DEFAULT_FAMILY)
                .and_then(|f| f.sizes.iter().find(|s| s.size == DEFAULT_SIZE))
                .and_then(|s| s.suggested_batch)
                .unwrap_or(r.batch)
                .clamp(1, 16);
            let from = match &known.unknown {
                Some(why) => format!(
                    "the default, RF-DETR nano (it is not known whether a training run has finished: \
                     {why})"
                ),
                None => "the default, RF-DETR nano (no training run has finished)".to_string(),
            };
            (r, from)
        }
    };
    r.epochs = epochs;
    r.patience = 0;
    r.patience_recommended = false;
    Ok(Chosen {
        recipe: r,
        from,
        run,
    })
}

/// What a finished training run measured on its GPU ([`pace_of`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pace {
    /// Seconds of one epoch (its training and its validation) per image the epoch went through
    /// (training and validation images).
    pub s_per_image: f64,
}

impl Pace {
    /// Seconds of `epochs` epochs over `frames` images (a fold model's training frames, which its
    /// run splits into training and validation).
    pub fn train_s(self, frames: usize, epochs: u32) -> f64 {
        self.s_per_image * frames as f64 * f64::from(epochs)
    }
}

/// The GPU the run record `run` trained on: `progress.settings.gpu`, else the name that starts its
/// `device` (`NVIDIA GeForce GTX 1070 Ti (compute capability 6.1, ...)`).
fn run_gpu(run: &RunRecord) -> Option<String> {
    let settings = run
        .progress
        .as_ref()
        .and_then(|p| p.settings.as_ref())
        .and_then(|s| s.gpu.as_deref());
    let device = || {
        let d = run.device.as_str();
        Some(d.split_once(" (").map_or(d, |(name, _)| name))
    };
    settings
        .or_else(device)
        .map(str::trim)
        .filter(|g| !g.is_empty())
        .map(str::to_string)
}

/// The median of `v` (sorted here); None when empty.
fn median(mut v: Vec<f64>) -> Option<f64> {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    match n {
        0 => None,
        _ if n % 2 == 1 => v.get(n / 2).copied(),
        _ => Some((v.get(n / 2 - 1)? + v.get(n / 2)?) / 2.0),
    }
}

/// Seconds per epoch of a run's `history` (its `history.jsonl` rows): the median time between
/// two consecutive epochs, so a pause or a slow first epoch does not count (pauses are not
/// recorded, and the clock runs through them); with fewer than two such pairs, the last row's
/// time over its epoch. None for no row with a time.
fn epoch_s_of(history: &[EpochPoint]) -> Option<f64> {
    let steps: Vec<f64> = history
        .windows(2)
        .filter_map(|w| match w {
            [a, b] if b.epoch == a.epoch + 1 && b.elapsed_s > a.elapsed_s && a.elapsed_s > 0.0 => {
                Some(b.elapsed_s - a.elapsed_s)
            }
            _ => None,
        })
        .collect();
    if steps.len() >= 2 {
        return median(steps);
    }
    let last = history
        .iter()
        .rfind(|p| p.epoch > 0 && p.elapsed_s.is_finite() && p.elapsed_s > 0.0)?;
    Some(last.elapsed_s / f64::from(last.epoch))
}

/// The pace the finished run `run` (an entry of `runs.json`) measured, when it trained on the GPU
/// named `gpu` (another GPU, or one it does not name: None). One epoch's time comes from its
/// `history` ([`epoch_s_of`]), else from the record (`progress.elapsed_s` over `progress.epoch`);
/// the images of an epoch are `dataset.train_images` (repeats from balancing included) plus
/// `dataset.valid_images`. None when anything is missing or not positive.
pub fn pace_of(run: &RunRecord, history: &[EpochPoint], gpu: &str) -> Option<Pace> {
    if run_gpu(run).as_deref() != Some(gpu.trim()) {
        return None;
    }
    let epoch_s = epoch_s_of(history).or_else(|| {
        let p = run.progress.as_ref()?;
        (p.epoch > 0).then(|| p.elapsed_s / f64::from(p.epoch))
    })?;
    let d = run.dataset.as_ref()?;
    let images = d.train_images + d.valid_images;
    let s_per_image = epoch_s / images as f64;
    (images > 0 && s_per_image.is_finite() && s_per_image > 0.0).then_some(Pace { s_per_image })
}

/// [`pace_of`] of the run record `run`, its history read from `<run_dir>/history.jsonl` (read only).
pub(super) fn measured_pace(run: &RunRecord, gpu: &str) -> Option<Pace> {
    let history = super::super::service::history::read(
        &super::super::service::history::history_path(&run.run_dir),
    );
    pace_of(run, &history, gpu)
}

/// Where a check's time estimate came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeBasis {
    /// The pace the newest finished training run (whose recipe the folds use) measured on this
    /// GPU ([`pace_of`]).
    LastRun,
    /// The generic training estimate ([`super::super::estimate::estimate`]), or a quick check's
    /// guess ([`super::quick::QUICK_S_PER_FRAME`]): a rough guess.
    Guess,
    /// A quick check: what the last quick check with the same model measured, its load once and
    /// its time per frame ([`super::report::RefineReport::predict_load_s`],
    /// [`super::report::RefineReport::predict_s_per_frame`]).
    LastCheck,
}

impl TimeBasis {
    /// `from your last training run`, `a rough guess`, `from the last quick check with this model`.
    pub const fn describe(self) -> &'static str {
        match self {
            TimeBasis::LastRun => "from your last training run",
            TimeBasis::Guess => "a rough guess",
            TimeBasis::LastCheck => "from the last quick check with this model",
        }
    }
}

/// Seconds of a check whose folds train on `train_frames` frames each, `epochs` epochs: per fold
/// its training (`pace`'s when there is one, else `guess` of the frame count, 0 when that has
/// none either) plus [`FOLD_OVERHEAD_S`].
pub fn check_seconds(
    train_frames: &[usize],
    epochs: u32,
    pace: Option<Pace>,
    guess: impl Fn(usize) -> Option<f64>,
) -> f64 {
    train_frames
        .iter()
        .map(|&n| {
            let train = match pace {
                Some(p) => p.train_s(n, epochs),
                None => guess(n).unwrap_or(0.0),
            };
            train + FOLD_OVERHEAD_S
        })
        .sum()
}

/// [`RecipeInfo`] of `r`.
pub fn recipe_info(r: &TrainRecipe, from: &str) -> RecipeInfo {
    RecipeInfo {
        model: r.label(),
        imgsz: r.imgsz,
        epochs: r.epochs,
        batch: r.batch,
        from: from.to_string(),
    }
}
