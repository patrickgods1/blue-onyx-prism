//! `--threshold-search`, over the stored predictions or those of the run that just ended, and
//! `--apply-threshold`, which writes the suggested confidences into the config.

use super::print::{class_aucs, pct1, print_cv_pick, print_search_detail, print_search_summary};
use super::{BLUE_IRIS_NOTE, BenchArgs, goal_of};
use crate::benchmark::{BenchmarkResults, results_path};
use crate::config::Config;
use crate::config_form::{ProfileChange, apply_device_thresholds};
use anyhow::Result;
use std::path::Path;

/// `--threshold-search` over the predictions stored beside the config: Some(outcome) when
/// there are any, None (after a note) when the benchmark must run first.
pub(super) fn stored_threshold_search(
    args: &BenchArgs,
    config: &Config,
    config_path: &Path,
) -> Result<Option<bool>> {
    let results = BenchmarkResults::load(&results_path(config_path))?;
    let preds = crate::benchmark::search::StoredPreds::load(
        &crate::benchmark::search::preds_path(config_path),
    )?;
    match (results, preds) {
        (Some(r), Some(p)) if !p.runs.is_empty() => {
            threshold_search_cli(args, config, &r, &p).map(Some)
        }
        _ => {
            if !args.json {
                eprintln!(
                    "--threshold-search: no stored predictions beside {}; running the benchmark first",
                    config_path.display()
                );
            }
            Ok(None)
        }
    }
}

/// `--threshold-search`: search the stored predictions and print the results.
pub(super) fn threshold_search_cli(
    args: &BenchArgs,
    config: &Config,
    results: &BenchmarkResults,
    preds: &crate::benchmark::search::StoredPreds,
) -> Result<bool> {
    let req = search_request(args, config);
    let current =
        |m: &str, device: &str| crate::benchmark::search::configured_threshold(config, m, device);
    let out = crate::benchmark::search::search(results, preds, &req, &current)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(out.errors.is_empty());
    }
    print_search_summary(&req, &out);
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
    // The cross-validated pick of each searched combo for the objective (on its default set).
    let goal = goal_of(args, config)?;
    let goal = crate::benchmark::eval::Goal {
        optimize_for: crate::benchmark::eval::Optimize::Threshold(req.objective),
        ..goal
    };
    for r in &out.results {
        let saved = None;
        match crate::benchmark::eval::tune::build(
            results,
            preds,
            crate::benchmark::eval::tune::Request {
                model: &r.model,
                device: Some(&r.device),
                set: None,
                goal: &goal,
                weights: config.benchmark.weights,
                saved,
            },
        ) {
            Ok(t) => print_cv_pick(&t),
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
    Ok(out.errors.is_empty())
}

/// The `--threshold-search` request of `args` (defaults from `config`).
fn search_request(args: &BenchArgs, config: &Config) -> crate::benchmark::search::SearchRequest {
    crate::benchmark::search::SearchRequest {
        models: args.search_model.clone(),
        device: args.search_device.clone(),
        datasets: args.dataset.clone(),
        tags: args.tag.clone(),
        classes: args.class.clone(),
        objective: goal_of(args, config)
            .map(|g| g.tuning())
            .unwrap_or(config.benchmark.threshold_objective),
        iou: args.iou.unwrap_or(0.5),
    }
}

/// `--apply-threshold`: write the suggested confidence of every device each config model ran on
/// (`suggested`, [`crate::benchmark::eval::tune::suggestions`]: the Tune view's cross-validated
/// pick for the run's goal, the same rule as the web UI's Save all) into its confidence profiles
/// (`device_thresholds`, [`apply_device_thresholds`]); the model's `confidence_threshold` is left
/// alone. A pick that must not be saved (pseudo labels, a target not met on its bound, a flat
/// curve) is left alone and named; a low-confidence one is written (the command asked for it) and
/// marked. Prints one line per model and device.
pub(super) fn apply_thresholds(
    suggested: &[crate::benchmark::eval::tune::Suggested],
    config_path: &Path,
    quiet: bool,
) -> Result<Vec<ProfileChange>> {
    // Under the config lock (QA-016): a page save of a running service is never undone.
    let (configured, changes) =
        crate::config_file::edit_file(config_path, crate::config_file::Missing::Error, |cfg| {
            // Results may name models that are not configured (--model files): skip those.
            let configured: Vec<&crate::benchmark::eval::tune::Suggested> = suggested
                .iter()
                .filter(|s| crate::benchmark::find_model(cfg, &s.model).is_some())
                .collect();
            let entries: Vec<(String, String, Option<f32>)> = configured
                .iter()
                .filter(|s| s.refusal.is_none())
                .filter_map(|s| Some((s.model.clone(), s.device.clone(), Some(s.threshold?))))
                .collect();
            let changes = apply_device_thresholds(cfg, &entries)?;
            Ok((configured, changes))
        })?
        .value;
    if !quiet {
        println!();
        if changes.is_empty() {
            println!(
                "--apply-threshold: {} already has these confidence profiles; nothing changed",
                config_path.display()
            );
        } else {
            println!(
                "--apply-threshold: updated the confidence profiles in {} (the threshold each \
                 model uses on that device):",
                config_path.display()
            );
        }
        for s in &configured {
            let changed = changes.iter().find(|c| {
                crate::registry::normalize_name(&c.model)
                    == crate::registry::normalize_name(&s.model)
                    && crate::config::same_device(&c.device, &s.device)
            });
            let low = s
                .low_confidence
                .as_ref()
                .map(|l| format!(" ({l})"))
                .unwrap_or_default();
            match (changed, s.threshold, &s.refusal) {
                (_, _, Some(r)) => println!("  {} on {}: unchanged ({r})", s.model, s.device),
                (Some(c), _, None) => println!("  {}{low}", c.describe()),
                (None, Some(t), None) => {
                    println!("  {} on {}: {t:.2} (unchanged){low}", s.model, s.device)
                }
                (None, None, None) => {
                    println!("  {} on {}: unchanged (no suggestion)", s.model, s.device)
                }
            }
        }
        if !changes.is_empty() {
            println!(
                "A running server applies them from the file within seconds (no restart \
                 needed); a device without a profile keeps the model's threshold."
            );
        }
        println!("{BLUE_IRIS_NOTE}");
    }
    Ok(changes)
}
