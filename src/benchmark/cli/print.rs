//! Human-readable output of the benchmark command line: the report structures printed as JSON
//! with `--json`, and every table (devices, accuracy breakdown, thresholds, ranking, search).
//! Printing only: nothing here runs inference or touches the config file.
//!
//! Its parts:
//! - `report`: what `--json` prints ([`Report`]), and the banner of a run;
//! - `thresholds`: the threshold search, the best thresholds and the frame ROC;
//! - `compare`: the Compare view and the ranking of the models.
//!
//! This file has the tables of the devices ([`print_all_devices`]) and of one run ([`print_model`]).

mod compare;
mod report;
mod thresholds;

pub(super) use compare::{print_compare, print_ranking};
pub(super) use report::{ModelReport, Report, model_report, print_header};
pub(crate) use thresholds::BLUE_IRIS_NOTE;
use thresholds::print_threshold_table;
pub(super) use thresholds::{
    class_aucs, print_cv_pick, print_frame_roc, print_saves, print_search_detail,
    print_search_summary, print_thresholds,
};

use crate::benchmark::report::Verdict;
use crate::benchmark::{MATCH_IOU, ModelResult, RunResult, Stats};

pub(super) fn pct1(v: Option<f64>) -> String {
    v.map_or("-".to_string(), |v| format!("{:.1}", v * 100.0))
}

/// Short agreement text for tables: "ref", "ok", "minor (2/3)", "BAD (0/3)", "unchecked",
/// "-".
pub(crate) fn agreement_text(r: &RunResult) -> String {
    match &r.agreement {
        None => "-".to_string(),
        Some(a) => {
            let total = a
                .matched
                .saturating_add(a.only_device.max(a.only_reference));
            match a.verdict {
                Verdict::Reference => "ref".to_string(),
                Verdict::Agrees => "ok".to_string(),
                Verdict::Minor => format!("minor ({}/{total})", a.matched),
                Verdict::Disagrees => format!("BAD ({}/{total})", a.matched),
                Verdict::NotChecked => "unchecked".to_string(),
            }
        }
    }
}

/// Comparison table of an `--all-devices` model report, fastest first, with grades, then the
/// recommended device's accuracy breakdown.
pub(super) fn print_all_devices(result: &ModelResult, m: &ModelReport) {
    print_device_table(result, m);
    for s in &m.skipped_devices {
        println!("  skipped {s}");
    }
    for d in &result.devices {
        if let Some(s) = d.run.as_ref().and_then(|r| r.served.as_ref()) {
            let text = s.describe();
            if !text.is_empty() {
                println!("  as served on {}: {text}", d.device);
            }
        }
    }
    match &m.recommended {
        Some(d) => println!("  recommended: {d} ({})", result.recommendation_text()),
        None => println!("  recommended: none ({})", result.recommendation_text()),
    }
    let p = &m.primary;
    print_accuracy_breakdown(p);
    if let Some(a) = &result.threshold {
        print_threshold_table(a);
    }
    if p.images > 1 {
        print_resolution_speeds(p);
    }
}

/// The heading and one row per device run of [`print_all_devices`], fastest first.
pub(super) fn print_device_table(result: &ModelResult, m: &ModelReport) {
    println!();
    println!(
        "== {}: all runnable devices ({} images x {} runs, ms)",
        m.primary.model, m.primary.images, m.primary.repeat
    );
    println!(
        "  {:<16} {:<26} {:>16} {:>9} {:>9} {:>9} {:>9} {:>7} {:>6} {:>6} {:>6} {:>5} {:>5} {:<7} {:<12}",
        "requested",
        "device",
        "first load",
        "infer p50",
        "total p50",
        "total p95",
        "total p99",
        "req/s",
        "AP50",
        "AP-95",
        "AUC",
        "P",
        "R",
        "O/A/S",
        "agreement"
    );
    let mut runs: Vec<&RunResult> = m.all_devices.iter().collect();
    runs.sort_by(|a, b| a.stages_ms.total.p50.total_cmp(&b.stages_ms.total.p50));
    let fastest = runs
        .first()
        .map(|r| r.stages_ms.total.p50)
        .unwrap_or_default();
    for r in &runs {
        let mut marks = Vec::new();
        if r.stages_ms.total.p50 == fastest && runs.len() > 1 {
            marks.push("fastest");
        }
        if m.recommended.as_deref() == Some(r.requested_device.as_str()) {
            marks.push("recommended");
        }
        if result.configured.as_deref() == Some(r.requested_device.as_str()) {
            marks.push("configured");
        }
        println!("{}", device_row(r, &marks));
    }
    if let Some(note) = runs.iter().find_map(|r| ap_footnote(r)) {
        println!("  {note}");
    }
    for r in &runs {
        if let Some(w) = crate::benchmark::report::shared_load_text(r) {
            println!("  {}: {w}", r.requested_device);
        }
    }
    for r in &runs {
        for line in burst_lines(r) {
            println!("  {}: {line}", r.requested_device);
        }
    }
}

/// The burst test of `r` ([`crate::benchmark::burst`]): its numbers, then its notes; nothing
/// when it did not run.
pub(super) fn burst_lines(r: &RunResult) -> Vec<String> {
    let Some(b) = &r.burst else {
        return Vec::new();
    };
    let mut out = vec![b.describe()];
    if b.error.is_none() {
        out.push(format!(
            "  {} triggers ({} incomplete), {} frames from {}, worker loaded in {}, longest send              lag {}{}",
            b.triggers,
            b.triggers_incomplete,
            b.frames,
            b.frame_sets.join(", "),
            crate::benchmark::burst::ms_text(b.load_ms),
            crate::benchmark::burst::ms_text(b.max_send_lag_ms),
            b.live_requests_per_min
                .filter(|v| *v > 0.0)
                .map_or(String::new(), |v| format!(
                    ", measured while serving {v:.1} requests/min"
                ))
        ));
    }
    if let Some(e) = &b.first_refusal {
        out.push(format!("  first refusal: {e}"));
    }
    out.extend(b.notes.iter().map(|n| format!("  note: {n}")));
    out
}

/// `AP50 / AP50-95: average over car, person (>= 20 objects each)`, or None without a recorded
/// basis (results of older versions, no accuracy).
pub(super) fn ap_footnote(r: &RunResult) -> Option<String> {
    let b = r.accuracy.as_ref()?.overall.ap_basis.as_ref()?;
    Some(format!("AP50 / AP50-95: average {}", b.describe()))
}

/// One row of [`print_device_table`] with its `marks` ("fastest", "recommended", ...).
pub(super) fn device_row(r: &RunResult, marks: &[&str]) -> String {
    let name = if r.device_name.is_empty() {
        r.device.clone()
    } else {
        format!("{} ({})", r.device, r.device_name)
    };
    let name: String = name.chars().take(26).collect();
    let acc = r.accuracy.as_ref().map(|a| &a.overall);
    let grades = r.grades.as_ref().map_or("-".to_string(), |g| {
        format!(
            "{}/{}{}/{}",
            g.overall,
            g.accuracy.map_or("-".to_string(), |a| a.to_string()),
            if g.relative { "*" } else { "" },
            g.speed
        )
    });
    format!(
        "  {:<16} {:<26} {:>16} {:>9.2} {:>9.2} {:>9.2} {:>9} {:>7.1} {:>6} {:>6} {:>6} {:>5} {:>5} {:<7} {:<12}{}",
        r.requested_device,
        name,
        crate::benchmark::report::first_load_text(r.compile_ms, &r.cache),
        r.stages_ms.infer.p50,
        r.stages_ms.total.p50,
        r.stages_ms.total.p95,
        r.stages_ms
            .total
            .p99_of()
            .map_or("-".to_string(), |v| format!("{v:.2}")),
        r.throughput_fps,
        pct1(acc.and_then(|a| a.ap50)),
        pct1(acc.and_then(|a| a.ap50_95)),
        pct1(r.accuracy.as_ref().and_then(|a| a.roc_auc())),
        pct1(acc.and_then(|a| a.precision)),
        pct1(acc.and_then(|a| a.recall)),
        grades,
        agreement_text(r),
        if marks.is_empty() {
            String::new()
        } else {
            format!("  <- {}", marks.join(", "))
        }
    )
}

/// The accuracy of `p` overall, per dataset and per tag (or why it is not scored).
pub(super) fn print_accuracy_breakdown(p: &RunResult) {
    match &p.accuracy {
        Some(a) => {
            println!(
                "  accuracy on {} ({}; P/R at {:.2}): {} | small/medium/large recall {}",
                p.requested_device,
                a.ground_truth,
                a.threshold,
                a.classes.join(", "),
                a.overall
                    .by_size
                    .iter()
                    .map(|b| format!("{} {}", b.bucket, pct1(b.recall)))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            for b in a.by_dataset.iter().chain(a.shown_tags()) {
                println!(
                    "    {:<24} {:>4} img {:>5} obj  AP50 {:>5}  AUC {:>5}  P {:>5}  R {:>5}{}",
                    b.key,
                    b.images,
                    b.gt,
                    pct1(b.ap50),
                    pct1(b.roc_auc),
                    pct1(b.precision),
                    pct1(b.recall),
                    if b.relative { "  (relative)" } else { "" }
                );
            }
            if !p.reference_for.is_empty() {
                println!(
                    "    not scored on {}: their labels are its own detections (the \
                     pseudo-ground-truth reference)",
                    p.reference_for.join(", ")
                );
            }
        }
        None => {
            if let Some(n) = &p.accuracy_note {
                println!("  accuracy not scored: {n}");
            }
        }
    }
}

/// Speed per resolution bucket of `p`: every bucket; one without images is n/a (it does not
/// enter any grade).
pub(super) fn print_resolution_speeds(p: &RunResult) {
    for bucket in crate::benchmark::images::RESOLUTION_BUCKETS {
        match p.by_resolution.iter().find(|b| b.bucket == bucket) {
            Some(b) => println!(
                "    res:{:<6} {:>4} img  pre {:>7.2}  infer {:>7.2}  post {:>6.2}  total p50 {:>7.2} p95 {:>7.2}",
                b.bucket, b.images, b.pre_p50, b.infer_p50, b.post_p50, b.total_p50, b.total_p95
            ),
            None => println!("    res:{bucket:<6}    0 img  n/a"),
        }
    }
}

pub(super) fn stats_row(name: &str, s: &Stats) -> String {
    format!(
        "  {name:<12} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9} {:>9.2}",
        s.min,
        s.mean,
        s.p50,
        s.p95,
        s.p99_of().map_or("-".to_string(), |v| format!("{v:.2}")),
        s.max
    )
}

/// The run's setup line: first load, compile tuning, warm-up and the served threshold.
pub(super) fn setup_line(r: &RunResult) -> String {
    let mut parts = vec![format!(
        "first load {}",
        crate::benchmark::report::first_load_text(r.compile_ms, &r.cache)
    )];
    if let Some(t) = &r.tuning {
        parts.push(format!("compiled as served: {}", t.describe()));
    }
    parts.push(if r.warmup_runs > 0 || r.warmup_iterations == 0 {
        format!(
            "warm-up {} runs in {:.0} ms (at least {})",
            r.warmup_runs, r.warmup_ms, r.warmup_iterations
        )
    } else {
        format!("warm-up {} x in {:.1} ms", r.warmup_iterations, r.warmup_ms)
    });
    if let Some(t) = r.served_threshold {
        parts.push(format!(
            "threshold {t:.2} ({})",
            r.served_threshold_source.as_deref().unwrap_or("?")
        ));
    }
    format!("  {}", parts.join(" | "))
}

pub(super) fn print_run(r: &RunResult) {
    println!();
    println!(
        "== {} [{}] on {} ({}){}",
        r.model,
        r.family,
        r.device,
        if r.device_name.is_empty() {
            "?"
        } else {
            &r.device_name
        },
        if r.fell_back {
            format!(" -- FELL BACK from {}", r.requested_device)
        } else {
            String::new()
        }
    );
    println!(
        "  path {} | input {} | image {}",
        r.path, r.input, r.image_size
    );
    println!("{}", setup_line(r));
    println!(
        "  {:<12} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}   (ms, {} runs)",
        "stage", "min", "mean", "p50", "p95", "p99", "max", r.repeat
    );
    let s = &r.stages_ms;
    println!("{}", stats_row("decode", &s.decode));
    println!("{}", stats_row("preprocess", &s.preprocess));
    println!("{}", stats_row("infer", &s.infer));
    println!("{}", stats_row("postprocess", &s.postprocess));
    println!("{}", stats_row("total", &s.total));
    println!(
        "  throughput {:.1} img/s ({}) | {} detections (first image) | {} image(s): {}",
        r.throughput_fps,
        if r.pipelined {
            "one request at a time, the next image decoded during it; the service overlaps more"
        } else {
            "one image at a time"
        },
        r.detections.len(),
        r.images,
        r.image
    );
    if let Some(a) = &r.accuracy {
        let pct = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{:.1}", v * 100.0));
        println!(
            "  accuracy ({}): AP50 {} AP50-95 {} frame ROC AUC {} P {} R {} F1 {}",
            a.ground_truth,
            pct(a.overall.ap50),
            pct(a.overall.ap50_95),
            pct(a.roc_auc()),
            pct(a.overall.precision),
            pct(a.overall.recall),
            pct(a.overall.f1)
        );
        if let Some(note) = ap_footnote(r) {
            println!("  {note}");
        }
    }
    if let Some(w) = crate::benchmark::report::shared_load_text(r) {
        println!("  {w}");
    }
    for line in burst_lines(r) {
        println!("  {line}");
    }
    if let Some(s) = r
        .served
        .as_ref()
        .map(|s| s.describe())
        .filter(|s| !s.is_empty())
    {
        println!("  as served: {s}");
    }
    if let Some(g) = &r.grades {
        println!(
            "  grades: overall {} (accuracy {} by {}, speed {})",
            g.overall,
            g.accuracy.map_or("-".to_string(), |a| a.to_string()),
            g.metric.label(),
            g.speed
        );
    }
    for d in &r.detections {
        println!(
            "    {:<14} {:.3}  [{}, {}, {}, {}]",
            d.label, d.confidence, d.x_min, d.y_min, d.x_max, d.y_max
        );
    }
}

pub(super) fn print_model(m: &ModelReport) {
    print_run(&m.primary);
    if let Some(note) = &m.note {
        println!("  note: {note}");
    }
    let (Some(cpu), Some(c)) = (&m.cpu, &m.comparison) else {
        return;
    };
    print_run(cpu);
    let p = &m.primary;
    println!();
    println!("== {}: {} vs CPU (ms)", p.model, p.device);
    println!("  {:<12} {:>12} {:>12} {:>9}", "", p.device, "CPU", "ratio");
    let row = |name: &str, a: f64, b: f64| {
        let ratio = if a > 0.0 { b / a } else { 0.0 };
        println!("  {name:<12} {a:>12.2} {b:>12.2} {ratio:>8.2}x");
    };
    row("compile", p.compile_ms, cpu.compile_ms);
    row("infer p50", p.stages_ms.infer.p50, cpu.stages_ms.infer.p50);
    row(
        "infer mean",
        p.stages_ms.infer.mean,
        cpu.stages_ms.infer.mean,
    );
    row("total p50", p.stages_ms.total.p50, cpu.stages_ms.total.p50);
    row("total p95", p.stages_ms.total.p95, cpu.stages_ms.total.p95);
    println!(
        "  {:<12} {:>12.1} {:>12.1}",
        "img/s", p.throughput_fps, cpu.throughput_fps
    );
    println!(
        "  {:<12} {:>12} {:>12}",
        "detections",
        p.detections.len(),
        cpu.detections.len()
    );
    println!(
        "  matched {} (IoU >= {MATCH_IOU}, same label), only {} {}, only CPU {}; confidence diff max {:.4}, mean {:.4}",
        c.matched,
        p.device,
        c.only_primary,
        c.only_cpu,
        c.max_confidence_diff,
        c.mean_confidence_diff
    );
    if p.stages_ms.infer.p50 > cpu.stages_ms.infer.p50 && p.device != "CPU" {
        println!("  WARNING: {} inference is slower than CPU", p.device);
    }
}

#[cfg(test)]
mod tests;
