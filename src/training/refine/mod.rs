//! The dataset check (`blue-onyx-prism train refine`): a cross-check of the reviewed frames of the
//! folder under review by short throwaway fold models. The camera days of the reviewed frames are
//! split into K folds ([`folds::assign`]); for each fold a model trains on the other folds' frames
//! (the existing training run, [`crate::training::job::run_training`], in the job's work folder),
//! runs on the fold's frames it never saw ([`predict`]), and [`judge`] compares what it found with
//! the labels: missing boxes (`add`), labels no model found (`verify`), another class (`relabel`),
//! loose labels (counted); an `add` at a static spot of the selection (the same object labelled at
//! the place on other days, [`crate::collect::labels::statics`], [`Selected::spots`]) is made from
//! a lower score. The suggestions go on the label files for a reviewer to confirm
//! ([`crate::collect::labels::refine`]); the recall per camera, scene, class and size goes to
//! `<review folder>/refine/report.json` ([`report`]).
//!
//! **It changes nothing else**: no box, frame status, config entry, models folder file,
//! `runs.json` or `benchmark.json`. A fold model is installed in the job's work folder, registered
//! nowhere and benchmarked never ([`crate::training::job::NoHooks`]), and the whole work folder
//! (`<training dir>/refine/<id>`, and the fold folders' place on the dataset's volume when they
//! went there, [`place`]) is deleted at the end.
//!
//! Each stage is a file:
//!
//! - [`folds`]: whole camera days per fold, pure;
//! - [`job`]: the stage machine ([`RefineJob`], a task of the training queue);
//! - [`place`]: where the fold folders go (on the volume of the folder under review when the
//!   training folder is on another one, so the fold exports hard-link the frames);
//! - [`predict`]: a fold model over its frames, in this process ([`predict::FoldPredictor`]; a
//!   fold model compiles without the OpenVINO model cache);
//! - [`judge`]: one frame's labels against the detections, pure (and
//!   [`judge::tighten_verdict`], the decision on a loose label from two looks);
//! - [`write`]: the suggestions, re-judged under the label write lock;
//! - [`tighten`]: the zoom stage after the last fold, a closer look at the loose labels by RF-DETR
//!   L on a crop of each (the overlap check's script), proposing better-fitting boxes;
//! - [`report`]: the report and its Wilson intervals.
//!
//! What a check is asked for and what it would do is in four more, their items re-exported here:
//!
//! - `request`: what to check, with its bounds ([`RefineRequest`], [`RefineFrames`]);
//! - `pace`: the fold models' recipe and the time a check takes ([`choose_recipe`],
//!   [`check_seconds`]);
//! - `selection`: the reviewed frames of a check and their folds ([`select`], [`Selected`]);
//! - `outlook`: the preview and the warnings of a start, in words ([`preview`], [`preview_text`],
//!   [`start_warnings`], [`commit_need`]).
//!
//! This file plans the job ([`plan_refine`]).
//!
//! A route plans a check like the overlap check: [`plan_refine`] then the queue's `enqueue_task`;
//! [`preview`] answers the page's (and `--dry-run`'s) question of what a check would do, without a
//! GPU, a download or a write.
//!
//! **A quick check** ([`quick`], [`RefineRequest::model`]) judges the reviewed frames a model the
//! user trained here never trained or validated on, with that model instead of fold models: no
//! training, the same judge and writer, the same promise of changing nothing but suggestions and
//! the report.

pub mod folds;
pub mod job;
pub mod judge;
mod outlook;
mod pace;
pub mod place;
pub mod predict;
pub mod quick;
pub mod report;
mod request;
mod selection;
pub mod tighten;
pub mod write;

pub use job::RefineJob;
use outlook::commit_warning;
pub use outlook::{
    FoldPreview, RefinePreview, commit_need, preview, preview_text, replace_warning,
    replace_warning_by, start_warnings, weak_epochs, weak_epochs_warning,
};
pub use pace::{
    DEFAULT_FAMILY, DEFAULT_SIZE, FOLD_OVERHEAD_S, Pace, TimeBasis, check_seconds, choose_recipe,
    newest_done_recipe, pace_of, read_runs, recipe_info,
};
pub use report::Mode;
pub use request::{
    DEFAULT_EPOCHS, DEFAULT_FOLDS, EPOCHS, FOLDS, MAX_MODEL_NAME, RefineFrames, RefineRequest,
    tighten_on, tighten_weights_ready,
};
pub(crate) use selection::select_parts;
pub use selection::{
    FOLD_SEED, MIN_FRAMES, OpenCounts, Selected, class_boxes, open_to_replace, select, spot_table,
};

use super::capability::Capability;
use super::dataset::SceneFilter;
use super::job::TrainRequest;
use crate::config::Config;
use crate::resources::catalog::Platform;
use crate::resources::export::train::{self as env, TrainPaths};
use anyhow::{Result, bail};
use pace::{Chosen, choose};
use std::collections::BTreeMap;

// What only the tests below and in `tests.rs` name.
#[cfg(test)]
use super::{job::Workers, progress::EpochPoint, recipe::TrainRecipe, service::RunRecord};
#[cfg(test)]
use crate::collect::labels::{
    bulk::Wanted,
    export::{self, ExportFrame},
};
#[cfg(test)]
use crate::resources::catalog::TrainFamily;
#[cfg(test)]
use pace::measured_pace;
#[cfg(test)]
use report::{LeftOut, RecipeInfo};
#[cfg(test)]
use std::path::PathBuf;

/// The name of fold `k`'s model (1-based).
pub fn fold_model_name(k: usize) -> String {
    format!("refine-fold-{k}")
}

/// Plan a check of `request` on `config` and `cap`: fails fast on a bad request, a missing folder, no GPU to train
/// on, the training environment or base weights to download without `allow_large` (or
/// `allow_large_downloads`). The frames are read when it runs. Work folder:
/// `<training dir>/refine/<id>`.
///
/// With a `model` it plans a quick check instead ([`quick::plan`]): no GPU needed unless the
/// closer look runs, and the frames are counted now for the title.
pub fn plan_refine(config: &Config, request: RefineRequest, cap: &Capability) -> Result<RefineJob> {
    let mut request = request;
    request.validate()?;
    if let Some(name) = request.quick_model().map(str::to_string) {
        return quick::plan(config, request, cap, &name);
    }
    let dir = config.collect.resolved_review_dir(&config.data_root());
    if let Some(why) = config.collect.review_folder_problem(&dir) {
        bail!("{why}");
    }
    let paths = TrainPaths::for_config(config);
    let platform = Platform::current();
    let allow_large = request.allow_large || config.allow_large_downloads;
    let Some(accelerator) = cap.resolve_gpu(request.gpu.as_deref())? else {
        bail!(
            "the refine check trains fold models in the training environment, which needs an \
             NVIDIA GPU or Apple silicon: {}",
            cap.summary()
        );
    };
    if !env::train_env_ready(&paths, platform, accelerator.lane()) && !allow_large {
        let (dl, _) = accelerator.lane().estimate();
        bail!(
            "the refine check trains in the training environment (about {} download); rerun \
             with --allow-large (or enable allow_large_downloads)",
            crate::resources::catalog::format_size(dl)
        );
    }
    // `runs.json` once: the recipe's run and the past runs' worker counts.
    let runs = read_runs(config);
    let Chosen { recipe, from, .. } = choose(&runs, request.epochs, cap)?;
    let base = recipe.base()?;
    super::pyenv::check_large(&[(base, paths.weights_dir(base))], allow_large)?;
    // The closer look: on by default only when its weights are here; asked for, they come with
    // the check under the same gate as the overlap check's.
    let tighten = tighten_on(config, &request);
    if tighten {
        super::pyenv::check_large(
            &[crate::training::overlaps::rfdetr_weights(&paths)?],
            allow_large,
        )?;
    }
    request.tighten = Some(tighten);
    request.allow_large = allow_large;
    let id = super::service::new_run_id();
    let work = super::training_dir(config).join("refine").join(&id);
    let first = work.join("fold-1");
    let train_request = TrainRequest {
        recipe,
        datasets: vec![first.join("export")],
        include_public: false,
        scene: SceneFilter::ALL_SCENES,
        classes: None,
        rename: BTreeMap::new(),
        benchmark_sets: Vec::new(),
        benchmark_devices: Vec::new(),
        allow_large,
        install_dir: Some(first.join("model")),
        gpu: request.gpu.clone(),
        excluded: Default::default(),
        balance: Default::default(),
        compare_group: None,
        train_seed: None,
        ignore_memory_check: false,
    };
    let name = Some(fold_model_name(1));
    let mut train =
        super::plan_job_with(
            config,
            train_request,
            cap,
            name,
            &|_| Ok(Default::default()),
        )?;
    train.run_dir = first;
    train.id = format!("{id}-fold1");
    // The folds are not recorded in `runs.json`, but learn their worker count from the runs that are.
    train.past_runs = runs
        .records
        .into_iter()
        .filter(|r| r.resources.is_some())
        .collect();
    Ok(RefineJob {
        dataset_dir: dir,
        classes: config.collect.classes.clone(),
        hidden: config.collect.hidden_classes.clone(),
        work,
        train: Some(train),
        quick: None,
        recipe_from: from,
        predictor: None,
        config: Box::new(config.clone()),
        min_frames: MIN_FRAMES,
        headroom: crate::training::commit::now,
        id,
        request,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod commit_tests {
    use super::*;
    use crate::training::commit::tests::{headroom, this_box};
    use crate::training::commit::tests_reading;

    /// The quick check's only Python process is the closer look (2.6 GB + 1 spare): this box runs
    /// it, a fixed paging file with 1 GB free would skip it. The full check's need is the trainer's.
    #[test]
    fn the_preview_line_names_the_trainer_or_the_look() {
        let family = TrainFamily::Rfdetr;
        tests_reading::set(Some(this_box()));
        let full = commit_warning(Some(commit_need(family, Workers::Auto)), false).map(|w| w.0);
        let look = commit_warning(None, true).map(|w| w.0);
        tests_reading::set(Some(headroom(
            &[r"c:\pagefile.sys 4096 4096"],
            19.9,
            1.0,
            &[],
        )));
        let short_look = commit_warning(None, true).map(|w| w.0);
        let no_look = commit_warning(None, false).map(|w| w.0);
        tests_reading::set(None);
        let full = full.unwrap();
        assert!(
            full.starts_with("This check would be refused if it started now: the refine check"),
            "{full}"
        );
        assert_eq!(look, None);
        let short_look = short_look.unwrap();
        assert!(
            short_look.starts_with(
                "The closer look at loose labels would be skipped if it started now (the other \
                 suggestions are still written): the closer look at loose labels needs about 3.6 GB"
            ),
            "{short_look}"
        );
        assert_eq!(no_look, None);
        // A fixed `training.workers` counts its workers; automatic ones are chosen to fit.
        let auto = commit_need(family, Workers::Auto);
        assert_eq!(auto.bytes, crate::training::MAIN_COMMIT_RESERVE_BYTES);
        assert_eq!(auto.detail, "a fold model's training process 8.0 GB");
        let fixed = commit_need(TrainFamily::Yolo26, Workers::Fixed(1));
        assert_eq!(
            fixed.bytes,
            crate::training::MAIN_COMMIT_RESERVE_BYTES + 3 * crate::training::WORKER_COMMIT_BYTES
        );
        assert_eq!(
            fixed.detail,
            "a fold model's training process 8.0 GB + 1 data loader worker 4.1 GB \
             (training.workers)"
        );
    }
}
