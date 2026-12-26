//! What a check would do, before it starts: [`preview`] (the page's question and `--dry-run`'s),
//! its words ([`preview_text`]), and the warnings of a start ([`start_warnings`]): open suggestions
//! it replaces, fold models too short to judge, too little memory ([`commit_need`]).

use super::super::capability::Capability;
use super::super::commit::Need;
use super::super::job::Workers;
use super::pace::{
    Chosen, TimeBasis, check_seconds, choose, measured_pace, read_runs, recipe_info,
};
use super::report::{self, LeftOut, Mode, RecipeInfo};
use super::request::{RefineRequest, tighten_on};
use super::selection::{MIN_FRAMES, Selected, select};
use super::{judge, quick, tighten};
use crate::config::Config;
use crate::resources::catalog::{Platform, TrainFamily};
use crate::resources::export::train::{self as env, TrainPaths};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// `n` `one`, or `n` `many`.
fn counted(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// The warning of a check that replaces `open` open suggestions of the folds' kinds and up to
/// `tightens` open proposed boxes of the closer look on `frames` frames ([`super::open_to_replace`],
/// [`super::OpenCounts::for_check`]): the preview, the CLI and the start's confirmation say it.
pub fn replace_warning(open: usize, tightens: usize, frames: usize) -> String {
    replace_warning_by(open, tightens, frames, "what its fold models find")
}

/// [`replace_warning`] of a check whose suggestions come from `finder` (`what its fold models
/// find`, `what <model> finds`).
pub fn replace_warning_by(open: usize, tightens: usize, frames: usize, finder: &str) -> String {
    let boxes = format!(
        "up to {} for loose labels",
        counted(tightens, "open proposed box", "open proposed boxes")
    );
    let what = match (open, tightens) {
        (_, 0) => format!(
            "the {} on {} with {finder}",
            counted(open, "open suggestion", "open suggestions"),
            counted(frames, "frame", "frames"),
        ),
        (0, _) => format!(
            "{boxes} on {} with what its closer look finds",
            counted(frames, "frame", "frames"),
        ),
        _ => format!(
            "the {} on {} with {finder}, and {boxes} with what its closer look finds",
            counted(open, "open suggestion", "open suggestions"),
            counted(frames, "frame", "frames"),
        ),
    };
    format!(
        "this check replaces {what}; answered ones stay. Answer them on the Review tab first, or \
         run it to recompute them"
    )
}

/// Whether fold models of `family` trained `epochs` epochs are too short to judge labels: under
/// half of the family's [`super::super::recipe::Recommended::min_epochs`] (the epochs before which no
/// training run may stop: still settling). With every family's 10, 1 to 4 epochs. Measured: on the
/// same 851 frames, 4 folds of 8 epochs found 123 missing boxes and 2 folds of 1 epoch none.
pub fn weak_epochs(family: TrainFamily, epochs: u32) -> bool {
    epochs.saturating_mul(2) < super::super::recipe::recommended(family).min_epochs
}

/// The warning of [`weak_epochs`]; `open` = the open suggestions the check replaces.
pub fn weak_epochs_warning(family: TrainFamily, epochs: u32, open: usize) -> String {
    let min = super::super::recipe::recommended(family).min_epochs;
    format!(
        "{} per fold model is under half the {min} epochs {} training takes before it may stop: \
         fold models this short find little (on one dataset, fold models of 1 epoch found no \
         missing box where fold models of 8 epochs found 123), so the check says little about \
         the labels{}",
        counted(epochs as usize, "epoch", "epochs"),
        family.title(),
        if open > 0 {
            ", and the open suggestions it replaces likely came from stronger fold models"
        } else {
            ""
        }
    )
}

/// One fold of a [`RefinePreview`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoldPreview {
    /// 1-based.
    pub fold: usize,
    pub camera_days: usize,
    /// Frames checked in this fold (its model trains on the others).
    pub frames: usize,
}

/// What a check would do ([`preview`]; `train refine --dry-run`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefinePreview {
    pub dataset_dir: PathBuf,
    /// [`super::RefineFrames::describe`].
    pub filter: String,
    /// Frames the check would judge.
    pub frames: usize,
    pub left_out: LeftOut,
    pub camera_days: usize,
    pub folds: Vec<FoldPreview>,
    pub recipe: RecipeInfo,
    /// Rough time of the whole check, seconds; None without a GPU to train on.
    pub seconds: Option<f64>,
    /// Where `seconds` came from; None with no `seconds`. With `tighten` the seconds include a
    /// rough figure for the closer look ([`tighten::estimate_seconds`]), whatever the basis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_basis: Option<TimeBasis>,
    /// The check would look closer at its loose labels ([`tighten_on`]).
    #[serde(default)]
    pub tighten: bool,
    pub warnings: Vec<String>,
    /// Open suggestions on the selected frames that the check replaces with what its fold models
    /// find ([`super::open_to_replace`]): a start asks first (`POST /v1/refine/check` `replace_open`).
    #[serde(default)]
    pub open_suggestions: usize,
    /// With the closer look (`tighten`), the open `tighten` on the selected frames it may replace
    /// (those of the labels it answers: at most this many); 0 without it, which touches none. A
    /// start asks first for these too.
    #[serde(default)]
    pub open_tightens: usize,
    /// Frames holding them (both kinds counted).
    #[serde(default)]
    pub open_frames: usize,
    /// Why the check would be refused; None = it can run.
    pub refused: Option<String>,
    /// The folder under review is not available (an unplugged drive): `refused` says so, and
    /// nothing was counted. Never an empty dataset.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub folder_missing: bool,
    /// Fold models, or a quick check with a model ([`quick`]): then `folds` is empty, `recipe` is
    /// the model's own, `frames` the reviewed frames it never saw and `open_*` count only those.
    #[serde(default)]
    pub mode: Mode,
    /// A quick check's model: its run, input size, the frames skipped as trained or validated on,
    /// the classes it lacks, the device it is configured for. Only `name` when its frames could
    /// not be determined (`refused` says why).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<report::ModelInfo>,
    /// A start now would be refused for memory commit (Windows), or a quick check's closer look
    /// skipped: the refusal and the words of the page's "Start anyway" checkbox; also first in
    /// `warnings` (the closer look's at their end).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<crate::training::commit::Preview>,
}

impl RefinePreview {
    /// [`replace_warning`] in this check's words (a quick check names its model).
    pub fn replace_text(&self) -> String {
        match (&self.mode, &self.model) {
            (Mode::Model, Some(m)) => replace_warning_by(
                self.open_suggestions,
                self.open_tightens,
                self.open_frames,
                &format!("what {} finds", m.name),
            ),
            _ => replace_warning(self.open_suggestions, self.open_tightens, self.open_frames),
        }
    }
}

/// What a check of `request` on `config` would do: no GPU, login or download needed, nothing
/// written. Errors only on a bad request.
pub fn preview(
    config: &Config,
    request: &RefineRequest,
    cap: &Capability,
) -> Result<RefinePreview> {
    request.validate()?;
    if let Some(name) = request.quick_model() {
        return quick::preview(config, request, cap, name);
    }
    let dir = config.collect.resolved_review_dir(&config.data_root());
    // An unavailable folder (an unplugged drive) is its own answer, never an empty dataset.
    let missing = config.collect.review_folder_problem(&dir);
    let mut s = match &missing {
        Some(_) => Selected::default(),
        None => select(
            &dir,
            &config.collect.classes,
            &config.collect.hidden_classes,
            &request.frames,
            request.folds,
            MIN_FRAMES,
        ),
    };
    if missing.is_some() {
        s.refused.clone_from(&missing);
    }
    let Chosen {
        recipe,
        from,
        run: recipe_run,
    } = choose(&read_runs(config), request.epochs, cap)?;
    let tighten = tighten_on(config, request);
    let (open_suggestions, open_tightens, open_frames) = s.open.for_check(tighten);
    // What a start asks about comes first.
    let mut warnings = Vec::new();
    if open_suggestions + open_tightens > 0 {
        warnings.push(replace_warning(
            open_suggestions,
            open_tightens,
            open_frames,
        ));
    }
    if weak_epochs(recipe.family, request.epochs) {
        warnings.push(weak_epochs_warning(
            recipe.family,
            request.epochs,
            open_suggestions,
        ));
    }
    warnings.extend(s.warnings.iter().cloned());
    warnings.extend(s.fold_warnings(&config.collect.classes, &config.collect.hidden_classes));
    let mut folds: Vec<FoldPreview> = (0..s.k)
        .map(|i| FoldPreview {
            fold: i + 1,
            camera_days: 0,
            frames: 0,
        })
        .collect();
    for (g, f) in &s.folds {
        if let Some(p) = folds.get_mut(*f) {
            p.camera_days += 1;
            p.frames += s.groups.get(g).copied().unwrap_or(0);
        }
    }
    if s.k > 0 && s.k < request.folds {
        warnings.push(format!(
            "{} folds asked for, {} camera days: {} folds",
            request.folds,
            s.groups.len(),
            s.k
        ));
    }
    let accelerator = cap.resolve_gpu(request.gpu.as_deref()).ok().flatten();
    let (seconds, time_basis) = match &accelerator {
        Some(a) => {
            let total = s.frames.len();
            // Each fold model trains on every frame but its fold's.
            let train: Vec<usize> = folds
                .iter()
                .map(|p| total.saturating_sub(p.frames))
                .collect();
            // The run the recipe came from, when it trained on this GPU, says how fast this
            // machine trains it; else the generic estimate.
            let pace = recipe_run
                .as_ref()
                .and_then(|run| measured_pace(run, a.name()));
            let guess = |n: usize| {
                super::super::estimate::estimate(
                    recipe.family,
                    &recipe.size,
                    recipe.imgsz,
                    recipe.batch,
                    n,
                    recipe.epochs,
                    a.target(),
                )
                .map(|e| e.total_s)
            };
            let mut secs = check_seconds(&train, recipe.epochs, pace, guess);
            if tighten {
                secs += tighten::estimate_seconds(total);
            }
            let basis = if pace.is_some() {
                TimeBasis::LastRun
            } else {
                TimeBasis::Guess
            };
            if folds.is_empty() {
                (None, None)
            } else {
                (Some(secs), Some(basis))
            }
        }
        None => {
            warnings.push(format!(
                "the check trains fold models in the training environment, which needs an \
                 NVIDIA GPU or Apple silicon: {}",
                cap.summary()
            ));
            (None, None)
        }
    };
    if let Some(a) = &accelerator {
        let paths = TrainPaths::for_config(config);
        if !env::train_env_ready(&paths, Platform::current(), a.lane())
            && !(request.allow_large || config.allow_large_downloads)
        {
            let (dl, _) = a.lane().estimate();
            warnings.push(format!(
                "the training environment is not set up yet (about {} download): allow large \
                 downloads to run the check",
                crate::resources::catalog::format_size(dl)
            ));
        }
    }
    let rare: Vec<String> = s
        .class_boxes
        .iter()
        .filter(|(_, n)| **n < judge::MIN_CLASS_BOXES)
        .map(|(c, n)| format!("{c} ({n})"))
        .collect();
    if !rare.is_empty() {
        warnings.push(format!(
            "fewer than {} training boxes: {}; their labels get no verify suggestion",
            judge::MIN_CLASS_BOXES,
            rare.join(", ")
        ));
    }
    // Off by default only for want of the weights: say so, and how to get them.
    if !tighten && request.tighten.is_none() {
        warnings.push(tighten::skipped_warning());
    }
    // A check that would train: first, it matters more than anything about its frames.
    let memory = accelerator
        .is_some()
        .then(|| commit_warning(Some(commit_need(recipe.family, workers_of(config))), false))
        .flatten()
        .map(|(w, m)| {
            warnings.insert(0, w);
            m
        });
    Ok(RefinePreview {
        dataset_dir: dir,
        filter: request.frames.describe(),
        frames: s.frames.len(),
        left_out: s.left_out,
        camera_days: s.groups.len(),
        folds,
        recipe: recipe_info(&recipe, &from),
        seconds,
        time_basis,
        tighten,
        warnings,
        open_suggestions,
        open_tightens,
        open_frames,
        refused: s.refused,
        folder_missing: missing.is_some(),
        mode: Mode::Folds,
        model: None,
        memory,
    })
}

/// The warnings `train refine` prints before it starts (it is an explicit command: it asks
/// nothing): [`replace_warning`] when the check replaces open suggestions,
/// [`weak_epochs_warning`] when its fold models (of `family`; None for a quick check, which trains
/// none) are short, a quick check's frames of camera days its model trained on
/// ([`quick::same_day_warning`]), and [`tighten::skipped_warning`] when it runs without the closer
/// look for want of the weights.
pub fn start_warnings(p: &RefinePreview, family: Option<TrainFamily>) -> Vec<String> {
    let mut out = Vec::new();
    if p.open_suggestions + p.open_tightens > 0 {
        out.push(p.replace_text());
    }
    if let Some(family) = family
        && weak_epochs(family, p.recipe.epochs)
    {
        out.push(weak_epochs_warning(
            family,
            p.recipe.epochs,
            p.open_suggestions,
        ));
    }
    if let Some(m) = p.model.as_ref().filter(|m| m.same_day > 0) {
        out.push(quick::same_day_warning(m.same_day, p.frames, &m.name));
    }
    let skipped = tighten::skipped_warning();
    if p.warnings.contains(&skipped) {
        out.push(skipped);
    }
    out
}

/// The `--dry-run` text of `p`.
pub fn preview_text(p: &RefinePreview) -> String {
    if let Some(why) = p.refused.as_ref().filter(|_| p.folder_missing) {
        return format!("refused: {why}\n");
    }
    let quick = p.mode == Mode::Model;
    let mut t = match (&p.model, quick) {
        (Some(m), true) => {
            let mut t = format!(
                "quick refine check of {} in {} with {}: {} frames it never saw on {} camera \
                 days\n",
                p.filter,
                p.dataset_dir.display(),
                m.name,
                p.frames,
                p.camera_days
            );
            if !m.run.is_empty() {
                t.push_str(&format!(
                    "model: {} ({} at {} px, training run {}{}); skipped: {} frames it trained \
                     on, {} it validated on\n",
                    m.name,
                    m.recipe,
                    m.imgsz,
                    m.run,
                    if m.device.is_empty() {
                        String::new()
                    } else {
                        format!(", runs on {}", m.device)
                    },
                    m.trained_on,
                    m.validated_on
                ));
                t.push_str(if m.by_source {
                    "frames matched by name and by the run's record of its image sources\n"
                } else {
                    "frames matched by name (the run has no record of its image sources)\n"
                });
            }
            t
        }
        _ => format!(
            "refine check of {} in {}: {} frames on {} camera days\n",
            p.filter,
            p.dataset_dir.display(),
            p.frames,
            p.camera_days
        ),
    };
    let l = &p.left_out;
    if l.frames() + l.unreadable_folders > 0 {
        t.push_str(&format!(
            "left out: {} with pending boxes, {} with labels off the class list, {} with a file \
             gone, {} unreadable, {} by the frame filter{}\n",
            l.pending,
            l.off_class_list,
            l.lost,
            l.unreadable,
            l.filtered,
            if l.unreadable_folders > 0 {
                format!("; {} folders could not be listed", l.unreadable_folders)
            } else {
                String::new()
            }
        ));
    }
    // The frames whose label file or sidecar did not read, each with its error (the page puts
    // them under Details; `warnings` no longer holds them).
    for f in &l.unreadable_files {
        t.push_str(&format!("unreadable: {f}\n"));
    }
    let r = &p.recipe;
    if !quick {
        t.push_str(&format!(
            "{} folds, each a {} model at {} px trained {} epochs (batch {}; {})\n",
            p.folds.len(),
            r.model,
            r.imgsz,
            r.epochs,
            r.batch,
            r.from
        ));
    }
    for f in &p.folds {
        t.push_str(&format!(
            "  fold {}: {} frames on {} camera days\n",
            f.fold, f.frames, f.camera_days
        ));
    }
    t.push_str(match (p.tighten, quick) {
        (true, false) => {
            "loose labels: a closer look by RF-DETR L after the last fold proposes better-fitting \
             boxes\n"
        }
        (true, true) => {
            "loose labels: a closer look by RF-DETR L after the model's pass proposes \
             better-fitting boxes\n"
        }
        _ => "loose labels: counted only (no closer look)\n",
    });
    if let Some(s) = p.seconds {
        t.push_str(&format!(
            "about {} {}({}){}\n",
            super::super::estimate::format_duration(s),
            if quick { "" } else { "on this GPU " },
            p.time_basis.unwrap_or(TimeBasis::Guess).describe(),
            if p.tighten {
                format!("; {}", tighten::time_line())
            } else {
                String::new()
            }
        ));
    }
    for w in &p.warnings {
        t.push_str(&format!("warning: {w}\n"));
    }
    match &p.refused {
        Some(r) => t.push_str(&format!("refused: {r}\n")),
        None => t.push_str("nothing was run or written (--dry-run)\n"),
    }
    t
}

/// The host memory commit (Windows) of a dataset check whose fold models are `family` trained with
/// `workers`, for the check before its first fold ([`crate::training::commit`]). The folds train
/// one at a time, and the closer look (2.6 GB, [`crate::training::overlaps::zoom::ZOOM_COMMIT_BYTES`])
/// runs after the last one, alone, so the peak is one fold's training
/// ([`super::super::trainer_commit_need`]). The folds are not checked again at their own starts.
pub fn commit_need(family: TrainFamily, workers: Workers) -> Need {
    let mut need = super::super::trainer_commit_need(family, workers);
    need.what = "the refine check".into();
    need.detail =
        need.detail
            .replacen("the training process", "a fold model's training process", 1);
    need.lighter = Some(
        "run a quick check with a trained model instead (Quick check with a model, or \
         --with-model), which trains nothing"
            .into(),
    );
    need
}

/// The preview's line when the check would be refused for memory now ([`commit_need`]), or for its
/// closer look only (`look`: [`crate::training::overlaps::zoom::commit_need`], a quick check's
/// only Python process). None when it fits, off Windows or without a reading.
pub(super) fn commit_warning(
    need: Option<Need>,
    look: bool,
) -> Option<(String, crate::training::commit::Preview)> {
    use crate::training::commit;
    let reading = commit::now();
    if let Some(n) = need
        && let Some(m) = commit::preview(&n, reading.as_ref())
    {
        let line = format!(
            "This check would be refused if it started now: {} The memory is read again when it \
             starts.",
            m.refusal
        );
        return Some((line, m));
    }
    if !look {
        return None;
    }
    let need = crate::training::overlaps::zoom::commit_need(tighten::LOOK_WHAT);
    commit::preview(&need, reading.as_ref()).map(|m| {
        let line = format!(
            "The closer look at loose labels would be skipped if it started now (the other \
             suggestions are still written): {}",
            m.refusal
        );
        (line, m)
    })
}

/// The data loader workers of `config`'s training runs (`training.workers`; absent = automatic),
/// as [`super::super::plan_job`] sets them.
fn workers_of(config: &Config) -> Workers {
    config
        .training
        .workers
        .map_or(Workers::Auto, Workers::Fixed)
}
