//! The tables about confidence thresholds: `--threshold-search`, the threshold curve per model with
//! its best value, the frame ROC, the cross-validated pick, and what a save writes ([`print_saves`]).

use super::compare::{Checked, checked, estimate_text};
use super::pct1;
use crate::benchmark::eval::Goal;
use crate::benchmark::eval::tune::Suggested;
use crate::benchmark::export::saves::Kept;
use crate::benchmark::threshold::{Objective, ThresholdAdvice};
use crate::benchmark::{ModelResult, find_model};
use crate::config::Config;

/// The heading of a threshold search and one summary row per model.
pub(in crate::benchmark::cli) fn print_search_summary(
    req: &crate::benchmark::search::SearchRequest,
    out: &crate::benchmark::search::SearchOutput,
) {
    let mut filters = Vec::new();
    if !req.datasets.is_empty() {
        filters.push(format!("datasets {}", req.datasets.join(", ")));
    }
    if !req.tags.is_empty() {
        filters.push(format!("tags {}", req.tags.join(" + ")));
    }
    if !req.classes.is_empty() {
        filters.push(format!("classes {}", req.classes.join(", ")));
    }
    println!(
        "== Confidence threshold search ({}; IoU {}; {}; {:.1} ms, no inference; best = the curve's, not \
         what is saved)",
        req.objective.describe(),
        req.iou,
        if filters.is_empty() {
            "all images".to_string()
        } else {
            filters.join("; ")
        },
        out.elapsed_ms
    );
    println!(
        "  {:<20} {:<14} {:>5} {:>5} {:>5} {:>5}   {:>5} {:>5} {:>5} {:>5} {:>6}  {:>4} {:>4}  {:>5} {:>11} {:>11}",
        "model",
        "device",
        "conf",
        "P",
        "R",
        "F1",
        "best",
        "P",
        "R",
        "F1",
        "dF1",
        "imgs",
        "objs",
        "AUC",
        "TPR/FPR cf",
        "TPR/FPR bs"
    );
    for r in &out.results {
        // "conf": the threshold configured now (the gain is against it).
        let c = &r.now;
        let b = r.best.as_ref();
        println!(
            "  {:<20} {:<14} {:>5.2} {:>5} {:>5} {:>5}   {:>5} {:>5} {:>5} {:>5} {:>6}  {:>4} {:>4}  {:>5} {:>11} {:>11}{}",
            r.model,
            r.device,
            c.threshold,
            pct1(c.precision),
            pct1(c.recall),
            pct1(c.f1),
            b.map_or("-".into(), |b| format!(
                "{:.2}{}",
                b.threshold,
                if b.met { "" } else { "!" }
            )),
            pct1(b.and_then(|b| b.point.precision)),
            pct1(b.and_then(|b| b.point.recall)),
            pct1(b.and_then(|b| b.point.f1)),
            match (b.and_then(|b| b.point.f1), c.f1) {
                (Some(x), Some(y)) => format!("{:+.1}", (x - y) * 100.0),
                _ => "-".into(),
            },
            r.images,
            r.gt,
            pct1(r.roc.as_ref().and_then(|x| x.auc)),
            tpr_fpr(c),
            b.map_or("-".into(), |b| tpr_fpr(&b.point)),
            if r.relative { "  (relative)" } else { "" }
        );
    }
    for r in &out.results {
        if r.relative && r.best.is_some() {
            println!(
                "  {} on {}: not applied, {}",
                r.model,
                r.device,
                crate::benchmark::threshold::NOT_ON_LABELS
            );
        }
        if r.preds_capped_images > 0 {
            println!(
                "  {} on {}: {} image(s) had more than {} predictions; only the most confident \
                 were stored, so below their least confident stored one this search can differ \
                 from the run",
                r.model,
                r.device,
                r.preds_capped_images,
                crate::benchmark::search::MAX_STORED_PREDS_PER_IMAGE
            );
        }
    }
}

/// The threshold table of one searched model (nothing without a best threshold), with the
/// best thresholds and frame ROC AUCs per dataset / class.
pub(in crate::benchmark::cli) fn print_search_detail(r: &crate::benchmark::search::SearchResult) {
    let Some(b) = &r.best else { return };
    println!();
    println!(
        "  {} on {}: curve's best {:.2} (best 0.01 step {:.2}, near-optimal range {}){}",
        r.model,
        r.device,
        b.threshold,
        b.exact_threshold.unwrap_or(b.threshold),
        b.plateau
            .map_or("-".into(), |[lo, hi]| format!("{lo:.2}..{hi:.2}")),
        b.note.as_ref().map_or(String::new(), |n| format!("; {n}"))
    );
    println!(
        "    {:>5} {:>6} {:>6} {:>6} {:>6} {:>7} {:>6} {:>6} {:>6}",
        "conf", "P", "R", "F1", "F2", "FP/img", "TPR", "FPR", "FA/100"
    );
    let mut extra = vec![r.configured, b.point];
    if let Some(c) = r.current {
        extra.push(c);
    }
    for p in crate::benchmark::threshold::table_points(&r.grid, &extra) {
        let mut marks = Vec::new();
        if (b.threshold - p.threshold).abs() < 1e-6 {
            marks.push("curve's best");
        }
        if (r.configured.threshold - p.threshold).abs() < 1e-6 {
            marks.push("configured");
        }
        if r.current
            .is_some_and(|c| (c.threshold - p.threshold).abs() < 1e-6)
        {
            marks.push("in config now");
        }
        println!(
            "    {:>5.2} {:>6} {:>6} {:>6} {:>6} {:>7.2} {:>6} {:>6} {:>6}{}",
            p.threshold,
            pct1(p.precision),
            pct1(p.recall),
            pct1(p.f1),
            pct1(p.f2),
            p.fp_per_image,
            pct1(p.alert_rates().and_then(|f| f.tpr)),
            pct1(p.alert_rates().and_then(|f| f.fpr)),
            fa100(&p),
            if marks.is_empty() {
                String::new()
            } else {
                format!("  <- {}", marks.join(", "))
            }
        );
    }
    let groups: Vec<String> = r
        .by_dataset
        .iter()
        .chain(&r.per_class)
        .filter_map(|g| Some(format!("{} {:.2}", g.key, g.best.as_ref()?.threshold)))
        .collect();
    if !groups.is_empty() {
        println!("    best by dataset/class: {}", groups.join(", "));
    }
    let aucs: Vec<String> = r
        .by_dataset
        .iter()
        .filter_map(|g| Some(format!("{} {}", g.key, pct1(Some(g.roc_auc?)))))
        .collect();
    if !aucs.is_empty() {
        println!("    frame ROC AUC by dataset: {}", aucs.join(", "));
    }
}

/// How the server threshold relates to Blue Iris's own confidence settings.
pub(crate) const BLUE_IRIS_NOTE: &str = "note: Blue Iris can send its own min_confidence with each request (it then replaces the server threshold for that request), and each camera's minimum confidence filters the returned objects again on top.";

/// "91.0/6.2": frame TPR / FPR in %, over one sample per frame (`ThresholdPoint::alert_rates`); "-"
/// without frame rates.
pub(super) fn tpr_fpr(p: &crate::benchmark::metrics::ThresholdPoint) -> String {
    p.alert_rates()
        .map_or("-".into(), |f| format!("{}/{}", pct1(f.tpr), pct1(f.fpr)))
}

/// False alerts per 100 empty frames, `-` without empty frames.
fn fa100(p: &crate::benchmark::metrics::ThresholdPoint) -> String {
    p.false_alerts
        .and_then(|f| f.per_100())
        .map_or("-".into(), |v| format!("{v:.1}"))
}

/// "person 97.1 (120+/80-), vehicle 93.0 (..)".
pub(in crate::benchmark::cli) fn class_aucs(roc: &crate::benchmark::roc::FrameRoc) -> String {
    roc.per_class
        .iter()
        .map(|c| {
            format!(
                "{} {} ({}+/{}-)",
                c.class,
                pct1(c.auc),
                c.positives,
                c.negatives
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Frame-level ROC per model on the advice device: AUC, and frame TPR / FPR at the configured
/// and the best threshold.
pub(in crate::benchmark::cli) fn print_frame_roc(swept: &[ModelResult]) {
    let rows: Vec<(
        &ModelResult,
        &ThresholdAdvice,
        &crate::benchmark::roc::FrameRoc,
    )> = swept
        .iter()
        .filter_map(|m| {
            let a = m.threshold.as_ref()?;
            Some((m, a, a.roc.as_ref()?))
        })
        .collect();
    if rows.is_empty() {
        return;
    }
    println!();
    println!(
        "== Frame-level ROC per model (a frame alerts when its top confidence >= the threshold; %; best = \
         the curve's, not what is saved)"
    );
    println!(
        "  {:<20} {:<14} {:>5} {:>5}  {:>5} {:>11}  {:>5} {:>11}  per class",
        "model", "device", "AUC", "micro", "conf", "TPR/FPR", "best", "TPR/FPR"
    );
    for (m, a, roc) in rows {
        println!(
            "  {:<20} {:<14} {:>5} {:>5}  {:>5.2} {:>11}  {:>5} {:>11}  {}",
            m.model,
            a.device,
            pct1(roc.auc),
            pct1(roc.micro_auc),
            a.configured.threshold,
            tpr_fpr(&a.configured),
            a.best
                .as_ref()
                .map_or("-".into(), |b| format!("{:.2}", b.threshold)),
            a.best.as_ref().map_or("-".into(), |b| tpr_fpr(&b.point)),
            class_aucs(roc)
        );
    }
    println!(
        "  (AUC from the 0.05+ predictions: frames below 0.05 score 0, which slightly understates it)"
    );
}

/// What a save writes for each combo ([`crate::benchmark::eval::tune::to_save`]): the one value to
/// type into a config, unlike the curves' own best ones. `kept`: whether a save still has them.
pub(in crate::benchmark::cli) fn print_saves(
    suggested: &[Suggested],
    goal: &Goal,
    config: &Config,
    kept: Kept,
) {
    for l in saves_lines(suggested, goal, config, kept) {
        println!("{l}");
    }
}

/// The lines of [`print_saves`]; none without a suggestion.
pub(super) fn saves_lines(
    suggested: &[Suggested],
    goal: &Goal,
    config: &Config,
    kept: Kept,
) -> Vec<String> {
    if suggested.is_empty() {
        return Vec::new();
    }
    let mut out = vec![
        String::new(),
        format!(
            "== Confidence threshold to save (goal: {})",
            goal.describe()
        ),
    ];
    let mut any = false;
    for s in suggested {
        let known = find_model(config, &s.model).is_some();
        let note = if known {
            s.refusal.as_deref().or(s.low_confidence.as_deref())
        } else {
            Some("not in the config: nothing to save it to")
        };
        let value = match (s.threshold, &s.refusal) {
            (Some(t), None) if known => {
                any = true;
                let on = s.figures.as_ref().map(|f| format!("  on {}", f.set));
                format!("{:>5}{}", format!("{t:.2}"), on.unwrap_or_default())
            }
            _ => format!("{:>5}", "-"),
        };
        out.push(format!(
            "  {:<20} {:<14} {value}{}",
            s.model,
            s.device,
            note.map_or(String::new(), |n| format!("  ({n})"))
        ));
    }
    if any {
        out.push(format!("  {}", kept.how(goal, &config.benchmark.goal)));
    }
    out
}

/// The best of each model's threshold curve, across models.
pub(in crate::benchmark::cli) fn print_thresholds(swept: &[ModelResult], objective: Objective) {
    let rows: Vec<(&ModelResult, &ThresholdAdvice)> = swept
        .iter()
        .filter_map(|m| m.threshold.as_ref().map(|a| (m, a)))
        .collect();
    if rows.is_empty() {
        return;
    }
    println!();
    println!(
        "== Threshold curve on all frames per model ({}; P/R/F1 in %; best = the curve's, not \
         what is saved)",
        objective.describe()
    );
    println!(
        "  {:<20} {:<14} {:>5} {:>5} {:>5} {:>5}   {:>5} {:>5} {:>5} {:>5}  {:>4} {:>4} {:>5}  night",
        "model", "device", "conf", "P", "R", "F1", "best", "P", "R", "F1", "F2", "P90", "dF1"
    );
    for (m, a) in rows {
        let c = &a.configured;
        let alt = |o: Objective| {
            a.alternatives
                .iter()
                .find(|p| p.objective == o.to_string())
                .map_or("-".to_string(), |p| {
                    format!("{:.2}{}", p.threshold, if p.met { "" } else { "!" })
                })
        };
        let night = a
            .by_dataset
            .iter()
            .chain(&a.by_tag)
            .find(|g| g.key.contains("night"))
            .and_then(|g| {
                g.best
                    .as_ref()
                    .map(|b| format!("{:.2} ({})", b.threshold, g.key))
            })
            .unwrap_or_else(|| "-".into());
        match &a.best {
            Some(b) => println!(
                "  {:<20} {:<14} {:>5.2} {:>5} {:>5} {:>5}   {:>5.2} {:>5} {:>5} {:>5}  {:>4} {:>4} {:>5}  {}{}",
                m.model,
                a.device,
                c.threshold,
                pct1(c.precision),
                pct1(c.recall),
                pct1(c.f1),
                b.threshold,
                pct1(b.point.precision),
                pct1(b.point.recall),
                pct1(b.point.f1),
                alt(Objective::F2),
                alt(Objective::Precision(0.9)),
                match (b.point.f1, c.f1) {
                    (Some(x), Some(y)) => format!("{:+.1}", (x - y) * 100.0),
                    _ => "-".into(),
                },
                night,
                if a.relative { "  (relative)" } else { "" }
            ),
            None => println!(
                "  {:<20} {:<14} no ground truth for a curve",
                m.model, a.device
            ),
        }
    }
    println!("  (! = precision 90% not reached; the most precise threshold is shown)");
}

/// The compact threshold table of one model's advice.
pub(super) fn print_threshold_table(a: &ThresholdAdvice) {
    let best = a.best.as_ref().map(|b| b.threshold);
    let mut extra = vec![a.configured];
    if let Some(b) = &a.best {
        extra.push(b.point);
    }
    println!(
        "  threshold curve on {} ({}{}):",
        a.device,
        a.objective().describe(),
        if a.relative { ", relative" } else { "" }
    );
    if let Some(why) = a.not_on_labels() {
        println!("    relative: {why}");
    }
    println!(
        "    {:>5} {:>6} {:>6} {:>6} {:>6} {:>7} {:>6} {:>6} {:>6}",
        "conf", "P", "R", "F1", "F2", "FP/img", "TPR", "FPR", "FA/100"
    );
    for p in crate::benchmark::threshold::table_points(&a.curve, &extra) {
        let mut marks = Vec::new();
        if best.is_some_and(|b| (b - p.threshold).abs() < 1e-6) {
            marks.push("curve's best");
        }
        if (a.configured.threshold - p.threshold).abs() < 1e-6 {
            marks.push("configured");
        }
        println!(
            "    {:>5.2} {:>6} {:>6} {:>6} {:>6} {:>7.2} {:>6} {:>6} {:>6}{}",
            p.threshold,
            pct1(p.precision),
            pct1(p.recall),
            pct1(p.f1),
            pct1(p.f2),
            p.fp_per_image,
            pct1(p.alert_rates().and_then(|f| f.tpr)),
            pct1(p.alert_rates().and_then(|f| f.fpr)),
            fa100(&p),
            if marks.is_empty() {
                String::new()
            } else {
                format!("  <- {}", marks.join(", "))
            }
        );
    }
    let groups: Vec<String> = a
        .by_dataset
        .iter()
        .chain(&a.by_tag)
        .filter_map(|g| {
            let b = g.best.as_ref()?;
            Some(format!("{} {:.2}", g.key, b.threshold))
        })
        .collect();
    if !groups.is_empty() {
        println!("    best by dataset/tag: {}", groups.join(", "));
    }
    let classes: Vec<String> = a
        .per_class
        .iter()
        .filter_map(|g| Some(format!("{} {:.2}", g.key, g.best.as_ref()?.threshold)))
        .collect();
    if !classes.is_empty() {
        println!("    best by class: {}", classes.join(", "));
    }
}

/// One line per searched combo ([`crate::benchmark::eval::tune`]): the pick, its figure with the interval,
/// and on which frames the figure was counted (in the words of the page's Tune view).
pub(in crate::benchmark::cli) fn cv_pick_line(
    t: &crate::benchmark::eval::tune::TuneView,
) -> String {
    let Some(s) = &t.suggested else {
        return format!(
            "  {} on {} ({}): no suggested confidence for {}",
            t.model, t.device, t.set_title, t.objective_name
        );
    };
    let checked = match checked(t.folds, t.partly_in_sample) {
        Checked::InSample => "counted on the frames it was picked on".to_string(),
        Checked::Partly => format!("checked partly on frames the pick saw, {} folds", t.folds),
        Checked::Unseen => format!("checked on frames the pick never saw, {} folds", t.folds),
    };
    let mut extra = Vec::new();
    if let Some(l) = &t.low_confidence {
        extra.push(l.clone());
    }
    if let Some(why) = &t.trained_on {
        extra.push(why.clone());
    }
    if let Some(tg) = &t.target {
        extra.push(tg.text.clone());
    }
    if !t.pick_informative {
        extra.push("pick not informative (flat curve)".to_string());
    }
    format!(
        "  {} on {} ({}, {} frames): suggested confidence {:.2} (plateau {:.2}-{:.2}), {} {} \
         ({checked}){}",
        t.model,
        t.device,
        t.set_title,
        t.frames,
        s.threshold,
        s.plateau[0],
        s.plateau[1],
        t.objective_name,
        estimate_text(s.metric.as_ref()),
        if extra.is_empty() {
            String::new()
        } else {
            format!("; {}", extra.join("; "))
        }
    )
}
