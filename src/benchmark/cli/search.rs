//! `--threshold-search`, over the stored predictions or those of the run that just ended. What it found is
//! one value ([`SearchFound`]), printed as tables or, with `--json`, as part of the run's one document.

use super::apply::{Done, Found, asked, is_plain, named_device};
use super::plan::{typed_path, weights_of};
use super::print::{class_aucs, cv_pick_line, pct1, print_search_detail, print_search_summary};
use super::{BLUE_IRIS_NOTE, BenchArgs, goal_of};
use crate::benchmark::eval::stats::Estimate;
use crate::benchmark::eval::tune::TuneView;
use crate::benchmark::report::ImageSetInfo;
use crate::benchmark::search::{SearchOutput, SearchRequest, StoredPreds, preds_path};
use crate::benchmark::{BenchmarkResults, results_path};
use crate::config::{Config, DatasetRef};
use anyhow::Result;
use serde::Serialize;
use std::path::Path;

/// What `--threshold-search` found.
#[derive(Debug, Clone, Serialize)]
pub(super) struct SearchFound {
    #[serde(flatten)]
    pub(super) out: SearchOutput,
    /// The cross-validated pick of each searched model and device.
    pub(super) cross_validated: Vec<CvPick>,
}

impl SearchFound {
    /// Whether every model could be searched.
    pub(super) fn ok(&self) -> bool {
        self.out.errors.is_empty()
    }
}

/// A search over the stored predictions, with no run: the search's own fields as they always were, then
/// what the other options did.
#[derive(Debug, Clone, Serialize)]
pub(super) struct StoredFound {
    #[serde(flatten)]
    pub(super) search: SearchFound,
    #[serde(flatten)]
    pub(super) done: Done,
}

impl StoredFound {
    pub(super) fn ok(&self) -> bool {
        self.search.ok()
    }
}

/// The cross-validated pick of one model on one device ([`crate::benchmark::eval::tune`]), or why there
/// is none.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct CvPick {
    model: String,
    device: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    threshold: Option<f32>,
    /// The band of thresholds that do about as well.
    #[serde(skip_serializing_if = "Option::is_none")]
    plateau: Option<[f32; 2]>,
    /// The objective's value, on frames the pick did not see when `folds` is not 0.
    #[serde(skip_serializing_if = "Option::is_none")]
    metric: Option<Estimate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    folds: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    partly_in_sample: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    low_confidence: Option<String>,
    /// Why it must not be saved.
    #[serde(skip_serializing_if = "Option::is_none")]
    not_savable: Option<String>,
    /// Why there is no pick.
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

impl CvPick {
    fn of(model: &str, device: &str, view: &Result<TuneView>) -> Self {
        let v = view.as_ref().ok();
        let s = v.and_then(|v| v.suggested.as_ref());
        Self {
            model: model.to_string(),
            device: device.to_string(),
            threshold: s.map(|s| s.threshold),
            plateau: s.map(|s| s.plateau),
            metric: s.and_then(|s| s.metric),
            folds: v.map(|v| v.folds),
            partly_in_sample: v.map(|v| v.partly_in_sample),
            low_confidence: v.and_then(|v| v.low_confidence.clone()),
            not_savable: v.and_then(|v| v.not_savable.clone()),
            error: view.as_ref().err().map(|e| format!("{e:#}")),
        }
    }
}

/// `--threshold-search` over the predictions stored beside the config, and what `--apply`,
/// `--apply-threshold` and `--report` ask of the stored results. None (after a note) when there are no
/// predictions: the benchmark must run first.
pub(super) fn stored_threshold_search(
    args: &BenchArgs,
    config: &Config,
    config_path: &Path,
) -> Result<Option<StoredFound>> {
    let results = BenchmarkResults::load(&results_path(config_path))?;
    let preds = StoredPreds::load(&preds_path(config_path))?;
    let (Some(results), Some(preds)) = (results, preds.filter(|p| !p.runs.is_empty())) else {
        if !args.json {
            eprintln!(
                "--threshold-search: no stored predictions beside {}; running the benchmark first",
                config_path.display()
            );
        }
        return Ok(None);
    };
    let unused = not_used(args);
    if let Some(w) = unused.as_ref().filter(|_| !args.json) {
        eprintln!("warning: {w}");
    }
    let search = threshold_search(args, config, &results, &preds)?;
    let plain = results.models.iter().filter(|m| is_plain(config, &m.model));
    let mut done = Found {
        args,
        config,
        config_path,
        results: &results,
        preds: &preds,
        plain: asked(args, plain),
        goal: &goal_of(args, config)?,
        weights: weights_of(args, config),
        // No runtime is loaded for a search.
        device: &named_device,
    }
    .apply_and_report()?;
    if let Some(w) = unused {
        done.warnings.insert(0, w);
    }
    Ok(Some(StoredFound { search, done }))
}

/// The options that say what to run, which nothing is with stored predictions.
fn not_used(args: &BenchArgs) -> Option<String> {
    let given: Vec<&str> = [
        ("--model", !args.model.is_empty()),
        ("--image", args.image.is_some()),
        ("--images", args.images.is_some()),
        ("--served", args.served),
        ("--variants", args.variants.is_some()),
    ]
    .iter()
    .filter_map(|&(flag, given)| given.then_some(flag))
    .collect();
    (!given.is_empty()).then(|| {
        format!(
            "{} not used: the stored predictions are searched and nothing is run. Choose among them \
             with --search-model, --search-device and --dataset, or leave out --threshold-search to \
             run the benchmark.",
            given.join(", ")
        )
    })
}

/// `--threshold-search`: search `preds`, and print what was found unless `--json`.
pub(super) fn threshold_search(
    args: &BenchArgs,
    config: &Config,
    results: &BenchmarkResults,
    preds: &StoredPreds,
) -> Result<SearchFound> {
    let cwd = std::env::current_dir().ok();
    let req = search_request(args, config, results, cwd.as_deref());
    let current =
        |m: &str, device: &str| crate::benchmark::search::configured_threshold(config, m, device);
    let out = crate::benchmark::search::search(results, preds, &req, &current)?;
    // The cross-validated pick of each searched combo for the objective (on its default set).
    let goal = crate::benchmark::eval::Goal {
        optimize_for: crate::benchmark::eval::Optimize::Threshold(req.objective),
        ..goal_of(args, config)?
    };
    let picks: Vec<Result<TuneView>> = out
        .results
        .iter()
        .map(|r| {
            crate::benchmark::eval::tune::build(
                results,
                preds,
                crate::benchmark::eval::tune::Request {
                    model: &r.model,
                    device: Some(&r.device),
                    set: None,
                    goal: &goal,
                    weights: weights_of(args, config),
                    saved: None,
                },
            )
        })
        .collect();
    if !args.json {
        print_found(&req, &out, &picks);
    }
    let cross_validated = out
        .results
        .iter()
        .zip(&picks)
        .map(|(r, p)| CvPick::of(&r.model, &r.device, p))
        .collect();
    Ok(SearchFound {
        out,
        cross_validated,
    })
}

/// The tables of a search.
fn print_found(req: &SearchRequest, out: &SearchOutput, picks: &[Result<TuneView>]) {
    print_search_summary(req, out);
    for r in &out.results {
        if let Some(roc) = &r.roc {
            println!(
                "  {} frame ROC AUC: macro {} micro {} ({} positive / {} negative frame samples); {}",
                r.model,
                pct1(roc.auc),
                pct1(roc.micro_auc),
                roc.positives,
                roc.negatives,
                class_aucs(roc)
            );
        }
    }
    for r in &out.results {
        print_search_detail(r);
    }
    for (r, pick) in out.results.iter().zip(picks) {
        match pick {
            Ok(t) => println!("{}", cv_pick_line(t)),
            Err(e) => println!(
                "  {} on {}: no cross-validated pick ({e:#})",
                r.model, r.device
            ),
        }
    }
    for e in &out.errors {
        eprintln!("error: {e}");
    }
    println!("{BLUE_IRIS_NOTE}");
}

/// The `--threshold-search` request of `args` (defaults from `config`).
fn search_request(
    args: &BenchArgs,
    config: &Config,
    results: &BenchmarkResults,
    cwd: Option<&Path>,
) -> SearchRequest {
    SearchRequest {
        models: args.search_model.clone(),
        device: args.search_device.clone(),
        datasets: dataset_ids(&args.dataset, results, cwd),
        tags: args.tag.clone(),
        classes: args.class.clone(),
        objective: goal_of(args, config)
            .map(|g| g.tuning())
            .unwrap_or(config.benchmark.threshold_objective),
        iou: args.iou.unwrap_or(0.5),
    }
}

/// The ids of the stored sets `--dataset` names: as typed, and for a `dir:<folder>` each stored set of
/// that folder (its id is the path as it was given to its run).
fn dataset_ids(typed: &[String], results: &BenchmarkResults, cwd: Option<&Path>) -> Vec<String> {
    let mut ids = typed.to_vec();
    for t in typed {
        let Some((dir, ..)) = DatasetRef::Id(t.clone()).dir() else {
            continue;
        };
        let dir = typed_path(cwd, &dir);
        let of_folder = |s: &&ImageSetInfo| {
            let ran = s.dir.as_deref();
            // The pictures may be in its `images/` folder.
            ran.is_some_and(|d| d == dir || d == dir.join("images"))
                || DatasetRef::Id(s.id.clone())
                    .dir()
                    .is_some_and(|(d, ..)| d == dir)
        };
        for s in results.image_sets.iter().filter(of_folder) {
            if !ids.contains(&s.id) {
                ids.push(s.id.clone());
            }
        }
    }
    ids
}

#[cfg(test)]
mod tests;
