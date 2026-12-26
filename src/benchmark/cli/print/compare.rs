//! The tables that compare models: the Compare view of the default set ([`print_compare`]) and the
//! ranking on the recommended devices ([`print_ranking`]).

use super::pct1;
use crate::benchmark::grade::AccuracyMetric;

pub(in crate::benchmark::cli) fn print_ranking(
    models: &[crate::benchmark::ModelResult],
    rows: &[crate::benchmark::report::RankRow],
) {
    println!();
    let metric = rows.first().map_or(AccuracyMetric::Ap50, |r| r.metric);
    println!(
        "== Best model for this machine (each on its recommended device; accuracy graded by {})",
        metric.label()
    );
    println!(
        "  {:>2} {:<20} {:<16} {:>7} {:>8} {:>5} {:>9} {:>6} {:>6}",
        "#", "model", "device", "overall", "accuracy", "speed", "p50 ms", "AP50", "AUC"
    );
    for r in rows {
        println!(
            "  {:>2} {:<20} {:<16} {:>7} {:>8} {:>5} {:>9.1} {:>6} {:>6}",
            r.rank,
            r.model,
            r.device,
            r.overall.to_string(),
            r.accuracy.map_or("-".to_string(), |a| {
                if r.relative {
                    format!("{a}*")
                } else {
                    a.to_string()
                }
            }),
            r.speed.to_string(),
            r.p50_ms,
            r.ap50
                .map_or("-".to_string(), |v| format!("{:.1}", v * 100.0)),
            pct1(r.roc_auc)
        );
    }
    println!("  {}", crate::benchmark::report::best_text(models, rows));
}

/// "0.812 ± 0.021" of an estimate (`-` without one).
pub(super) fn estimate_text(e: Option<&crate::benchmark::eval::stats::Estimate>) -> String {
    match e {
        None => "-".to_string(),
        Some(e) => match e.half_width() {
            Some(h) => format!("{:.3} \u{b1} {h:.3}", e.value),
            None => format!("{:.3}", e.value),
        },
    }
}

/// The "p95 ms" cell of a Compare row: the p95 the speed budget is judged on
/// ([`Speed::judged_p95_ms`](crate::benchmark::eval::compare::Speed::judged_p95_ms)), a burst's
/// marked "b", "no answer" for a burst nobody answered.
fn p95_cell(s: &crate::benchmark::eval::compare::Speed) -> String {
    match (s.judged_p95_ms(), s.burst_tested()) {
        (Some(b), true) => format!("{b:.1}b"),
        (Some(p), false) => format!("{p:.1}"),
        (None, true) => "no answer".to_string(),
        (None, false) => "-".to_string(),
    }
}

/// The Compare view of the default set: per combo the goal metric (out-of-fold) with its 95%
/// interval, the rank group, the cross-validated pick and the flags.
pub(in crate::benchmark::cli) fn print_compare(v: &crate::benchmark::eval::compare::CompareView) {
    let Some(set) = &v.set else {
        println!("\n== Compare: {}", v.headline);
        return;
    };
    println!();
    println!(
        "== Compare on {} ({} {}, {} cross-validation groups; goal: {})",
        set.title, set.frames, set.unit, set.groups, v.goal.summary
    );
    if set.frames_left_out > 0 {
        println!(
            "  {} {} left out: {} trained or validated on them",
            set.frames_left_out,
            set.unit,
            set.left_out_by.join(", ")
        );
    }
    println!(
        "  {:>3} {:<24} {:<14} {:>17} {:>6} {:>6} {:>6} {:>5} {:>9}  flags",
        "#", "model", "device", v.goal.metric, "recall", "prec", "FA/100", "conf", "p95 ms"
    );
    for r in &v.rows {
        let mut flags: Vec<String> = Vec::new();
        if let Some(why) = &r.flags.too_slow_why {
            flags.push(format!("too slow: {why}"));
        }
        if let Some(t) = &r.target
            && !t.met
        {
            flags.push(format!(
                "unmet (bound {})",
                t.bound.map_or("-".to_string(), |b| format!("{b:.3}"))
            ));
        }
        if r.flags.low_confidence.is_some() {
            flags.push("low confidence".into());
        }
        if r.flags.flat {
            flags.push("pick not informative".into());
        }
        if r.flags.trained_here {
            flags.push("trained on these frames".into());
        }
        if r.flags.relative {
            flags.push("relative".into());
        }
        if r.flags.stale_rules {
            flags.push("serving rules changed".into());
        }
        if let Some(l) = r.flags.live_load.filter(|l| *l > 0.0) {
            flags.push(format!("measured while serving {l:.0} req/min"));
        }
        let f = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:.3}"));
        println!(
            "  {:>3} {:<24} {:<14} {:>17} {:>6} {:>6} {:>6} {:>5} {:>9}  {}",
            r.rank,
            r.model,
            r.device,
            estimate_text(r.metric.as_ref()),
            f(r.recall),
            f(r.precision),
            r.fa100.map_or("-".to_string(), |v| format!("{v:.1}")),
            r.confidence.map_or("-".to_string(), |c| format!("{c:.2}")),
            p95_cell(&r.speed),
            flags.join(", ")
        );
    }
    if v.rows.iter().any(|r| r.speed.burst_tested()) {
        println!(
            "  p95 ms with b = the burst test's request p95 over the answered requests (queue \
             wait included; the speed budget applies to it), else one image at a time. Over 5% \
             refused burst requests is too slow, with or without a budget."
        );
    }
    println!("  {}", v.headline);
    for m in &v.missing {
        println!("  not on these images: {} ({})", m.model, m.why);
    }
    println!(
        "  # = rank group (rows sharing it are not clearly different, paired bootstrap, or cannot \
         be told apart without an interval); conf = \
         the suggested confidence (picked on every frame); figures cross-validated over camera \
         days (single images where none is known), \u{b1} = 95% interval."
    );
}

#[cfg(test)]
mod tests;
