//! Standalone benchmark reports from [`BenchmarkResults`]: Markdown (`--report out.md`) and a
//! self-contained HTML page (`--report out.html`, inline CSS, light/dark, no external files;
//! its one script is the inlined table sorter `assets/sort.js`, so every table sorts by a click
//! on a header opened from disk too, numeric cells carry their value as `data-v`). Both show the machine, the datasets, the cross-model ranking, and per model
//! the device table with grades plus the recommended device's breakdown by dataset, tag and
//! resolution, the confidence threshold to save per model and device ([`Saves`]), the
//! confidence-threshold curve on all frames (its best value per model, a compact P/R/F1/F2 table
//! per model; never what is saved), and the frame-level ROC (AUC per class with the positive and
//! negative frame counts, frame TPR / FPR at the configured threshold and the curve's best).

use super::grade::{
    ACCURACY_THRESHOLDS, AccuracyMetric, ROC_AUC_THRESHOLDS, SMALL_RECALL_WEIGHT,
    SPEED_THRESHOLDS_MS,
};
use super::metrics::ThresholdPoint;
use super::report::{BenchmarkResults, DeviceResult, ModelResult};
use super::threshold::{GroupPick, Pick, ThresholdAdvice, table_points};
use super::{AccuracyReport, Breakdown, RunResult};
use anyhow::{Context, Result, bail};
use std::fmt::Write as _;
use std::path::Path;

pub(crate) mod saves;
pub use saves::Saves;

/// A table: title, header, rows of cells.
struct Table {
    title: String,
    head: Vec<String>,
    rows: Vec<Vec<String>>,
    /// The HTML report's sort values (Markdown ignores them).
    numbers: Numbers,
}

/// Sort values of a table's cells for the HTML report: `values[row][col]` is a cell's `data-v`
/// (None or a short row: the sorter reads the text), `desc[col]` a column whose first click puts
/// the highest value first (`data-sort-first="desc"`). Empty = none.
#[derive(Default)]
struct Numbers {
    values: Vec<Vec<Option<f64>>>,
    desc: Vec<bool>,
}

/// The table sorter of the pages (`PrismSort`), inlined into the HTML report.
const SORT_JS: &str = include_str!("../../assets/sort.js");

/// A report section: heading, paragraphs, tables.
struct Section {
    heading: String,
    level: u8,
    paragraphs: Vec<String>,
    tables: Vec<Table>,
}

fn pct(v: Option<f64>) -> String {
    v.map_or("-".into(), |v| format!("{:.1}", v * 100.0))
}

fn msf(v: f64) -> String {
    format!("{v:.1}")
}

fn grade_cells(r: &RunResult) -> [String; 3] {
    match &r.grades {
        Some(g) => [
            g.overall.to_string(),
            g.accuracy.map_or("-".into(), |a| {
                if g.relative {
                    format!("{a}*")
                } else {
                    a.to_string()
                }
            }),
            g.speed.to_string(),
        ],
        None => ["-".into(), "-".into(), "-".into()],
    }
}

fn device_row(m: &ModelResult, d: &DeviceResult) -> Vec<String> {
    let mut marks = Vec::new();
    if m.recommended.as_deref() == Some(d.device.as_str()) {
        marks.push("recommended".to_string());
    }
    if m.configured.as_deref() == Some(d.device.as_str()) {
        marks.push("configured".to_string());
    }
    if m.fastest().is_some_and(|f| f.device == d.device) {
        marks.push("fastest".to_string());
    }
    marks.extend(d.burst_refusal());
    let mut device = d.device.clone();
    if !marks.is_empty() {
        device.push_str(&format!(" ({})", marks.join(", ")));
    }
    match (&d.run, &d.error) {
        (Some(r), _) if d.ok() => {
            let acc = r.accuracy.as_ref().map(|a| &a.overall);
            let [o, a, s] = grade_cells(r);
            vec![
                device,
                super::report::first_load_text(r.compile_ms, &r.cache),
                msf(r.stages_ms.infer.p50),
                msf(r.stages_ms.total.p50),
                msf(r.stages_ms.total.p95),
                r.stages_ms.total.p99_of().map_or("-".to_string(), msf),
                format!("{:.1}", r.throughput_fps),
                pct(acc.and_then(|s| s.ap50)),
                pct(acc.and_then(|s| s.ap50_95)),
                pct(r.accuracy.as_ref().and_then(|a| a.roc_auc())),
                pct(acc.and_then(|s| s.precision)),
                pct(acc.and_then(|s| s.recall)),
                o,
                a,
                s,
                super::cli::agreement_text(r),
            ]
        }
        (Some(r), _) => {
            let mut v = vec![device, format!("fell back to {}", r.device)];
            v.resize(16, String::new());
            v
        }
        (None, e) => {
            let mut v = vec![
                device,
                format!("failed: {}", e.as_deref().unwrap_or("did not run")),
            ];
            v.resize(16, String::new());
            v
        }
    }
}

fn breakdown_table<'a>(title: &str, rows: impl IntoIterator<Item = &'a Breakdown>) -> Table {
    Table {
        title: title.to_string(),
        numbers: Numbers::default(),
        head: [
            "", "images", "objects", "AP50", "AP50-95", "ROC AUC", "P", "R", "F1",
        ]
        .map(String::from)
        .to_vec(),
        rows: rows
            .into_iter()
            .map(|b| {
                vec![
                    if b.relative {
                        format!("{} (relative)", b.key)
                    } else {
                        b.key.clone()
                    },
                    b.images.to_string(),
                    b.gt.to_string(),
                    pct(b.ap50),
                    pct(b.ap50_95),
                    pct(b.roc_auc),
                    pct(b.precision),
                    pct(b.recall),
                    pct(b.f1),
                ]
            })
            .collect(),
    }
}

fn pick_cell(p: Option<&Pick>) -> String {
    match p {
        Some(p) if p.met => format!("{:.2}", p.threshold),
        Some(p) => format!("{:.2} (target not reached)", p.threshold),
        None => "-".into(),
    }
}

/// Frame TPR or FPR at a point, one sample per frame ("-" without frame rates).
fn tpr(p: Option<&ThresholdPoint>) -> String {
    pct(p.and_then(|p| p.alert_rates()).and_then(|f| f.tpr))
}

fn fpr(p: Option<&ThresholdPoint>) -> String {
    pct(p.and_then(|p| p.alert_rates()).and_then(|f| f.fpr))
}

/// "0.35", or "0.35 (running 0.50 until a restart)" while a restart is pending.
fn now_cell(a: &ThresholdAdvice) -> String {
    let t = a.now_threshold();
    match a.now.as_ref().and_then(|n| n.running) {
        Some(r) => format!("{t:.2} (running {r:.2} until a restart)"),
        None => format!("{t:.2}"),
    }
}

fn delta(a: Option<f64>, b: Option<f64>) -> String {
    match (a, b) {
        (Some(a), Some(b)) => format!("{:+.1}", (a - b) * 100.0),
        _ => "-".into(),
    }
}

/// The best of each model's threshold curve, across models.
fn threshold_summary(r: &BenchmarkResults) -> Option<Section> {
    let rows: Vec<(&ModelResult, &ThresholdAdvice)> = r
        .models
        .iter()
        .filter_map(|m| m.threshold.as_ref().map(|a| (m, a)))
        .collect();
    if rows.is_empty() {
        return None;
    }
    let alt =
        |a: &ThresholdAdvice, o: &str| pick_cell(a.alternatives.iter().find(|p| p.objective == o));
    let night = |a: &ThresholdAdvice| {
        a.by_dataset
            .iter()
            .chain(&a.by_tag)
            .filter(|g| g.key.contains("night"))
            .map(|g| format!("{} {}", g.key, pick_cell(g.best.as_ref())))
            .collect::<Vec<_>>()
            .join(", ")
    };
    Some(Section {
        heading: "Threshold curve on all frames".into(),
        level: 2,
        paragraphs: vec![
            "Per model on its recommended device: precision / recall / F1 (%, IoU 0.5) at the configured threshold and at the curve's best one for the objective. The curve pools every frame of the run, so its best is not the threshold that Tune saves: that one is in \"Confidence threshold to save\". The curve's best is exact on the 0.01 grid (every step from 0.05 is scored), the middle of the widest run of steps scoring within 0.002 of the best one; F2, precision:0.9 and youden show what those objectives would pick (youden over one sample per frame). A curve on pseudo ground truth (another model's detections) is marked relative."
                .into(),
            "Frame level: a frame alerts for a class when its most confident prediction of the class reaches the threshold. ROC AUC is the macro mean over classes of the chance that a frame with the class scores higher than a frame without it (ties count half); TPR is the alert rate on frames with an object, FPR the false-alert rate on frames without one (classes pooled). Computed from the 0.05+ predictions: frames below 0.05 score 0, which can only understate the AUC slightly."
                .into(),
        ],
        tables: vec![Table {
            title: String::new(),
            numbers: Numbers::default(),
            head: [
                "model",
                "device",
                "objective",
                "configured",
                "P",
                "R",
                "F1",
                "curve's best",
                "P",
                "R",
                "F1",
                "F1 gain",
                "f2 pick",
                "precision:0.9 pick",
                "youden pick",
                "ROC AUC",
                "frame TPR / FPR configured",
                "frame TPR / FPR best",
                "night",
            ]
            .map(String::from)
            .to_vec(),
            rows: rows
                .iter()
                .map(|(m, a)| {
                    // At the threshold configured now (see `super::current`).
                    let c = a.now_point();
                    let b = a.best.as_ref();
                    vec![
                        if a.relative {
                            format!("{} (relative)", m.model)
                        } else {
                            m.model.clone()
                        },
                        a.device.clone(),
                        a.objective.clone(),
                        now_cell(a),
                        pct(c.and_then(|c| c.precision)),
                        pct(c.and_then(|c| c.recall)),
                        pct(c.and_then(|c| c.f1)),
                        pick_cell(b),
                        pct(b.and_then(|b| b.point.precision)),
                        pct(b.and_then(|b| b.point.recall)),
                        pct(b.and_then(|b| b.point.f1)),
                        delta(b.and_then(|b| b.point.f1), c.and_then(|c| c.f1)),
                        alt(a, "f2"),
                        alt(a, "precision:0.9"),
                        alt(a, "youden"),
                        pct(a.roc.as_ref().and_then(|r| r.auc)),
                        format!("{} / {}", tpr(c), fpr(c)),
                        format!(
                            "{} / {}",
                            tpr(b.map(|b| &b.point)),
                            fpr(b.map(|b| &b.point))
                        ),
                        night(a),
                    ]
                })
                .collect(),
        }],
    })
}

fn group_table(title: &str, a: &ThresholdAdvice, groups: &[GroupPick]) -> Table {
    Table {
        title: title.to_string(),
        numbers: Numbers::default(),
        head: [
            "",
            "images",
            "objects",
            "best",
            "P",
            "R",
            "F1",
            "configured F1",
            "ROC AUC",
        ]
        .map(String::from)
        .to_vec(),
        rows: groups
            .iter()
            .map(|g| {
                let b = g.best.as_ref();
                vec![
                    if g.relative {
                        format!("{} (relative)", g.key)
                    } else {
                        g.key.clone()
                    },
                    g.images.to_string(),
                    g.gt.to_string(),
                    pick_cell(b),
                    pct(b.and_then(|b| b.point.precision)),
                    pct(b.and_then(|b| b.point.recall)),
                    pct(b.and_then(|b| b.point.f1)),
                    pct(a.group_now(g).and_then(|p| p.f1)),
                    pct(g.roc_auc),
                ]
            })
            .collect(),
    }
}

/// The threshold-curve tables of one model.
fn threshold_tables(a: &ThresholdAdvice, paragraphs: &mut Vec<String>, tables: &mut Vec<Table>) {
    let obj = a.objective().describe();
    match &a.best {
        Some(b) => {
            let c = a.now_point();
            let mut p = format!(
                "Threshold curve on all frames ({obj}, on {}): best {:.2} with P {} R {} F1 {}, configured {} with P {} R {} F1 {} (F1 {}).",
                a.device,
                b.threshold,
                pct(b.point.precision),
                pct(b.point.recall),
                pct(b.point.f1),
                now_cell(a),
                pct(c.and_then(|c| c.precision)),
                pct(c.and_then(|c| c.recall)),
                pct(c.and_then(|c| c.f1)),
                delta(b.point.f1, c.and_then(|c| c.f1)),
            );
            if let (Some(e), Some([lo, hi])) = (b.exact_threshold, b.plateau) {
                p.push_str(&format!(
                    " Best 0.01 step {e:.2}; near-optimal range {lo:.2}..{hi:.2}."
                ));
            }
            if let Some(why) = a.not_on_labels() {
                p.push_str(&format!(" Relative: {why}."));
            }
            if let (Some(c), Some(f)) = (
                c.and_then(|c| c.alert_rates().copied()),
                b.point.alert_rates().copied(),
            ) {
                p.push_str(&format!(
                    " Frame TPR / FPR: {} / {} at the best, {} / {} at the configured.",
                    pct(f.tpr),
                    pct(f.fpr),
                    pct(c.tpr),
                    pct(c.fpr)
                ));
            }
            if let Some(n) = &b.note {
                p.push_str(&format!(" Note: {n}."));
            }
            paragraphs.push(p);
        }
        None => paragraphs.push(format!(
            "Threshold curve on all frames ({obj}, on {}): no ground truth for a curve.",
            a.device
        )),
    }
    let best = a.best.as_ref().map(|b| b.threshold);
    let now = a.now_threshold();
    let mut extra: Vec<ThresholdPoint> = a.now_point().copied().into_iter().collect();
    if let Some(b) = &a.best {
        extra.push(b.point);
    }
    tables.push(Table {
        title: format!("Threshold curve on {} (%, IoU 0.5)", a.device),
        numbers: Numbers::default(),
        head: ["confidence", "P", "R", "F1", "F2", "FP / image", ""]
            .map(String::from)
            .to_vec(),
        rows: table_points(&a.curve, &extra)
            .iter()
            .map(|p| {
                let mut marks = Vec::new();
                if best.is_some_and(|b| (b - p.threshold).abs() < 1e-6) {
                    marks.push("curve's best");
                }
                if (now - p.threshold).abs() < 1e-6 {
                    marks.push("configured");
                }
                vec![
                    format!("{:.2}", p.threshold),
                    pct(p.precision),
                    pct(p.recall),
                    pct(p.f1),
                    pct(p.f2),
                    format!("{:.2}", p.fp_per_image),
                    marks.join(", "),
                ]
            })
            .collect(),
    });
    let groups: Vec<GroupPick> = a.by_dataset.iter().chain(&a.by_tag).cloned().collect();
    if !groups.is_empty() {
        tables.push(group_table("Curve's best by dataset and tag", a, &groups));
    }
    if !a.per_class.is_empty() {
        tables.push(group_table("Curve's best by class", a, &a.per_class));
    }
    if a.by_device.len() > 1 {
        tables.push(Table {
            title: "Curve's best by device".into(),
            numbers: Numbers::default(),
            head: ["device", "best", "P", "R", "F1"]
                .map(String::from)
                .to_vec(),
            rows: a
                .by_device
                .iter()
                .map(|d| {
                    let b = d.best.as_ref();
                    vec![
                        d.device.clone(),
                        pick_cell(b),
                        pct(b.and_then(|b| b.point.precision)),
                        pct(b.and_then(|b| b.point.recall)),
                        pct(b.and_then(|b| b.point.f1)),
                    ]
                })
                .collect(),
        });
    }
}

fn sections(r: &BenchmarkResults, saves: &Saves<'_>) -> Vec<Section> {
    let mut out = vec![machine_section(r), datasets_section(r)];
    let ranking = r.ranking();
    let metric = r.accuracy_metric();
    if !ranking.is_empty() {
        out.push(ranking_section(&r.models, &ranking, metric));
    }
    out.extend(saves.section(r));
    if let Some(s) = threshold_summary(r) {
        out.push(s);
    }
    for m in &r.models {
        out.push(model_section(m));
    }
    out.push(grades_section(metric));
    out
}

/// Hardware and runtime versions.
fn machine_section(r: &BenchmarkResults) -> Section {
    let hw = &r.hardware;
    let rt = &r.runtimes;
    Section {
        heading: "Machine".into(),
        level: 2,
        paragraphs: vec![
            format!(
                "{} {} | CPU {} | GPUs: {}",
                hw.os,
                hw.arch,
                if hw.cpu.is_empty() { "?" } else { &hw.cpu },
                if hw.gpus.is_empty() {
                    "none".to_string()
                } else {
                    hw.gpus.join("; ")
                }
            ),
            format!(
                "OpenVINO {} | ONNX Runtime {}{} | Blue Onyx Prism {} | updated {}",
                rt.openvino.as_deref().unwrap_or("not loaded"),
                rt.onnxruntime.as_deref().unwrap_or("not loaded"),
                rt.onnxruntime_flavor
                    .as_deref()
                    .map(|f| format!(" ({f})"))
                    .unwrap_or_default(),
                r.version,
                crate::clock::display_stored(&r.timestamp)
            ),
        ],
        tables: vec![],
    }
}

/// The image sets with their ground truth and licenses.
fn datasets_section(r: &BenchmarkResults) -> Section {
    Section {
        heading: "Datasets".into(),
        level: 2,
        paragraphs: vec![],
        tables: vec![Table {
            title: String::new(),
            numbers: Numbers::default(),
            head: [
                "dataset",
                "images",
                "scored against",
                "license",
                "attribution",
            ]
            .map(String::from)
            .to_vec(),
            rows: r
                .image_sets
                .iter()
                .map(|s| {
                    vec![
                        format!("{} ({})", s.id, s.title),
                        s.images.len().to_string(),
                        s.ground_truth.describe(),
                        s.license.clone(),
                        s.attribution.clone(),
                    ]
                })
                .collect(),
        }],
    }
}

/// The models ranked on their recommended devices (`ranking` is not empty).
fn ranking_section(
    models: &[ModelResult],
    ranking: &[super::report::RankRow],
    metric: AccuracyMetric,
) -> Section {
    Section {
        heading: "Best model for this machine".into(),
        level: 2,
        paragraphs: vec![format!(
            "Each model on its recommended device, ranked by overall grade, then accuracy, then \
             speed; accuracy graded by {}. Models with no class in the datasets are not \
             scored for accuracy and rank last. {}",
            metric.label(),
            super::report::best_text(models, ranking)
        )],
        tables: vec![Table {
            title: String::new(),
            // Rank, the grades' points and score, p50, AP50, ROC AUC; the rows are written in rank
            // order, the table's own order.
            numbers: Numbers {
                values: ranking
                    .iter()
                    .map(|k| {
                        vec![
                            Some(k.rank as f64),
                            None,
                            None,
                            Some(k.overall_points),
                            k.accuracy_score,
                            Some(k.speed.points()),
                            Some(k.p50_ms).filter(|v| *v < f64::MAX),
                            k.ap50,
                            k.roc_auc,
                        ]
                    })
                    .collect(),
                desc: vec![false, false, false, true, true, true, false, true, true],
            },
            head: [
                "#", "model", "device", "overall", "accuracy", "speed", "p50 ms", "AP50", "ROC AUC",
            ]
            .map(String::from)
            .to_vec(),
            rows: ranking
                .iter()
                .map(|k| {
                    vec![
                        k.rank.to_string(),
                        k.model.clone(),
                        k.device.clone(),
                        if k.accuracy.is_none() {
                            format!("{} (speed only)", k.overall)
                        } else {
                            k.overall.to_string()
                        },
                        k.accuracy.map_or("not scored".into(), |a| {
                            if k.relative {
                                format!("{a}*")
                            } else {
                                a.to_string()
                            }
                        }),
                        k.speed.to_string(),
                        msf(k.p50_ms),
                        pct(k.ap50),
                        pct(k.roc_auc),
                    ]
                })
                .collect(),
        }],
    }
}

/// One model: run settings, recommendation, device table, the recommended device's accuracy
/// and speed breakdowns and the threshold tables.
fn model_section(m: &ModelResult) -> Section {
    let mut paragraphs = vec![format!(
        "{} | datasets {} ({} images) | {} timed run(s) per image after {} warm-up | {}",
        m.path,
        m.datasets.join(", "),
        m.images,
        m.repeat,
        m.warmup,
        crate::clock::display_stored(&m.timestamp)
    )];
    if let Some(e) = &m.error {
        paragraphs.push(format!("Not benchmarked: {e}"));
    }
    paragraphs.push(match &m.recommended {
        Some(d) => format!("Recommended device: {d} ({})", m.recommendation_text()),
        None => format!("No recommendation: {}", m.recommendation_text()),
    });
    if !m.skipped.is_empty() {
        paragraphs.push(format!("Not runnable here: {}", m.skipped.join("; ")));
    }
    paragraphs.extend(m.shared_load_warnings());
    let mut tables = vec![Table {
        title: "Devices".into(),
        numbers: Numbers::default(),
        head: [
            "device",
            "first load",
            "infer p50",
            "total p50",
            "total p95",
            "total p99",
            "req/s",
            "AP50",
            "AP50-95",
            "ROC AUC",
            "P",
            "R",
            "overall",
            "accuracy",
            "speed",
            "agreement",
        ]
        .map(String::from)
        .to_vec(),
        rows: m.devices.iter().map(|d| device_row(m, d)).collect(),
    }];
    if let Some(t) = burst_table(m) {
        paragraphs.push(
            "Burst test: cameras triggering together, each sending its images a fixed time \
             apart, three bursts per device on a temporary worker of the serving code; each \
             request is timed from when it was due (queue wait included), a trigger until its \
             last answer."
                .into(),
        );
        tables.push(t);
    }
    let best = m
        .recommended
        .as_ref()
        .and_then(|rec| m.devices.iter().find(|d| &d.device == rec))
        .and_then(|d| d.run.as_ref());
    if let Some(run) = best {
        if let Some(a) = &run.accuracy {
            accuracy_tables(run, a, &mut paragraphs, &mut tables);
        } else if let Some(n) = &run.accuracy_note {
            paragraphs.push(format!("Accuracy not scored: {n}."));
        }
        if !run.by_resolution.is_empty() {
            tables.push(resolution_table(run));
        }
    }
    if let Some(a) = &m.threshold {
        threshold_tables(a, &mut paragraphs, &mut tables);
    }
    Section {
        heading: m.model.clone(),
        level: 2,
        paragraphs,
        tables,
    }
}

/// The accuracy `a` of the recommended device's `run`: by dataset, tag, class, frame-level ROC
/// and object size.
fn accuracy_tables(
    run: &RunResult,
    a: &AccuracyReport,
    paragraphs: &mut Vec<String>,
    tables: &mut Vec<Table>,
) {
    paragraphs.push(format!(
        "Accuracy of {} ({}; classes {}; P/R at confidence {:.2}, IoU 0.5).",
        run.requested_device,
        a.ground_truth,
        a.classes.join(", "),
        a.threshold
    ));
    if let Some(b) = &a.overall.ap_basis {
        paragraphs.push(ap_basis_note(b));
    }
    tables.push(breakdown_table("By dataset", &a.by_dataset));
    tables.push(breakdown_table("By tag", a.shown_tags()));
    tables.push(Table {
        title: "By class".into(),
        numbers: Numbers::default(),
        head: ["class", "objects", "AP50", "AP50-95", "P", "R"]
            .map(String::from)
            .to_vec(),
        rows: a
            .overall
            .per_class
            .iter()
            .map(|c| {
                vec![
                    c.class.clone(),
                    c.gt.to_string(),
                    pct(c.ap50),
                    pct(c.ap50_95),
                    pct(c.precision),
                    pct(c.recall),
                ]
            })
            .collect(),
    });
    if let Some(roc) = &a.frame_roc {
        paragraphs.push(format!(
            "Frame-level ROC AUC of {}: macro {}, micro {} ({} positive and {} negative frame samples; a frame counts once per class).",
            run.requested_device,
            pct(roc.auc),
            pct(roc.micro_auc),
            roc.positives,
            roc.negatives
        ));
        if let Some(b) = &roc.auc_basis {
            paragraphs.push(format!(
                "The macro ROC AUC averages {} (counted in frames with the class).",
                b.describe()
            ));
        }
        tables.push(Table {
            title: "Frame-level ROC by class".into(),
            numbers: Numbers::default(),
            head: ["class", "frames with", "frames without", "ROC AUC"]
                .map(String::from)
                .to_vec(),
            rows: roc
                .per_class
                .iter()
                .map(|c| {
                    vec![
                        c.class.clone(),
                        c.positives.to_string(),
                        c.negatives.to_string(),
                        pct(c.auc),
                    ]
                })
                .collect(),
        });
    }
    tables.push(Table {
        title: "Recall by object size".into(),
        numbers: Numbers::default(),
        head: ["size", "objects", "recall"].map(String::from).to_vec(),
        rows: a
            .overall
            .by_size
            .iter()
            .map(|b| vec![b.bucket.clone(), b.gt.to_string(), pct(b.recall)])
            .collect(),
    });
}

/// The footnote naming the classes AP50 / AP50-95 average.
fn ap_basis_note(b: &super::metrics::ApBasis) -> String {
    if b.fell_back {
        format!(
            "AP50 and AP50-95 average {}, so they rest on few objects.",
            b.describe()
        )
    } else {
        format!(
            "AP50 and AP50-95 average {}; classes with fewer objects are scored in the By class \
             table only.",
            b.describe()
        )
    }
}

/// The burst test of each device of `m` that ran one ([`super::burst`]); None when none did.
fn burst_table(m: &ModelResult) -> Option<Table> {
    let ran: Vec<(&str, &super::burst::BurstResult)> = m
        .devices
        .iter()
        .filter_map(|d| Some((d.device.as_str(), d.run.as_ref()?.burst.as_ref()?)))
        .collect();
    if ran.is_empty() {
        return None;
    }
    let rows: Vec<Vec<String>> = ran
        .iter()
        .map(|(dev, b)| {
            let mut row = vec![dev.to_string(), b.load_text(), b.requests.to_string()];
            if let Some(e) = &b.error {
                row.push(format!("not measured: {e}"));
                row.resize(10, String::new());
                return row;
            }
            let time = |ms: f64| {
                if b.answered > 0 {
                    msf(ms)
                } else {
                    "no answer".into()
                }
            };
            let last = |f: fn(&crate::benchmark::Stats) -> f64| {
                b.last_answers().map_or_else(|| "-".into(), |t| msf(f(t)))
            };
            let refused = b.refused_total();
            row.extend([
                time(b.latency_ms.p50),
                time(b.latency_ms.p95),
                time(b.latency_ms.p99),
                last(|t| t.p50),
                last(|t| t.p95),
                if refused == 0 {
                    "0".into()
                } else {
                    format!("{refused} ({})", b.refused_by())
                },
                b.max_queue_depth.to_string(),
            ]);
            row
        })
        .collect();
    Some(Table {
        title: "Burst test (ms)".into(),
        numbers: Numbers::default(),
        head: [
            "device",
            "load (cameras x images x interval)",
            "requests",
            "request p50",
            "request p95",
            "request p99",
            "last answer p50",
            "last answer p95",
            "refused",
            "most waiting",
        ]
        .map(String::from)
        .to_vec(),
        rows,
    })
}

/// Speed per resolution bucket of `run` (every bucket; one without images is n/a).
fn resolution_table(run: &RunResult) -> Table {
    Table {
        title: format!("Speed by resolution on {} (ms)", run.requested_device),
        numbers: Numbers::default(),
        head: [
            "resolution",
            "images",
            "decode+pre p50",
            "infer p50",
            "post p50",
            "total p50",
            "total p95",
        ]
        .map(String::from)
        .to_vec(),
        rows: super::images::RESOLUTION_BUCKETS
            .iter()
            .map(
                |bucket| match run.by_resolution.iter().find(|b| b.bucket == *bucket) {
                    Some(b) => vec![
                        b.bucket.clone(),
                        b.images.to_string(),
                        msf(b.pre_p50),
                        msf(b.infer_p50),
                        msf(b.post_p50),
                        msf(b.total_p50),
                        msf(b.total_p95),
                    ],
                    None => {
                        let mut v = vec![bucket.to_string(), "0".into()];
                        v.resize(7, "n/a".into());
                        v
                    }
                },
            )
            .collect(),
    }
}

/// How the speed, accuracy and overall grades are computed.
fn grades_section(metric: AccuracyMetric) -> Section {
    Section {
        heading: "How grades are computed".into(),
        level: 2,
        paragraphs: vec![
            format!(
                "Speed: full request p50 (decode, preprocess, inference, postprocess) A < {} ms, B < {}, C < {}, D < {}, else F.",
                SPEED_THRESHOLDS_MS[0], SPEED_THRESHOLDS_MS[1], SPEED_THRESHOLDS_MS[2], SPEED_THRESHOLDS_MS[3]
            ),
            format!(
                "Accuracy is graded by {} (config benchmark.accuracy_metric).",
                metric.label()
            ),
            format!(
                "Accuracy, AP50 metric: AP@0.5 over the CCTV classes the model has (person, bicycle, car, motorcycle, bus, truck, dog, cat, bird, horse; IPcam 'vehicle' = car/truck/bus), averaged over the classes with at least {} ground-truth objects (every class when none has that many; rarer classes are scored per class only), blended {:.0}% with small-object recall when there are small objects: A >= {:.2}, B >= {:.2}, C >= {:.2}, D >= {:.2}, else F. * = relative to a reference model, not ground truth.",
                super::metrics::MIN_CLASS_GT,
                SMALL_RECALL_WEIGHT * 100.0,
                ACCURACY_THRESHOLDS[0], ACCURACY_THRESHOLDS[1], ACCURACY_THRESHOLDS[2], ACCURACY_THRESHOLDS[3]
            ),
            format!(
                "Accuracy, ROC AUC metric: macro frame-level ROC AUC over the same classes (those with at least {} frames with the class; no small-object component): A >= {:.2}, B >= {:.2}, C >= {:.2}, D >= {:.2}, else F (0.5 is chance).",
                super::metrics::MIN_CLASS_GT,
                ROC_AUC_THRESHOLDS[0], ROC_AUC_THRESHOLDS[1], ROC_AUC_THRESHOLDS[2], ROC_AUC_THRESHOLDS[3]
            ),
            "Overall: weighted mean of the grade points (A=4 .. F=0), default 60% accuracy, 40% speed (config benchmark.weights). Devices whose detections disagree with the CPU reference are never recommended.".into(),
        ],
        tables: vec![],
    }
}

/// Text for a Markdown heading, paragraph or table title: one line, inline HTML neutralized,
/// leading block syntax escaped and every `[` escaped, so no link or image (`![x](url)`, a
/// remote image a viewer would fetch) forms anywhere in the text; a `\` before ASCII
/// punctuation is escaped too, so the text's own `\[` cannot undo that (BM-08, QA-060: model
/// names, dataset ids and runtime error strings are not ours). Other backslashes (Windows
/// paths) stay as they are.
fn md_text(s: &str) -> String {
    md_escape(s, false)
}

/// Text for a Markdown table cell: [`md_text`] plus every `\` and `|` escaped (a `\` before
/// `|` would otherwise defeat the `\|`).
fn md_cell(s: &str) -> String {
    md_escape(s, true)
}

/// [`md_text`] (`cell` false) and [`md_cell`] (`cell` true).
fn md_escape(s: &str, cell: bool) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    let mut first = true;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\n' | '\r' => out.push(' '),
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\\' if cell || chars.peek().is_some_and(char::is_ascii_punctuation) => {
                out.push_str("\\\\");
            }
            '|' if cell || first => out.push_str("\\|"),
            '#' | '*' | '_' | '`' | '-' | '+' if first => {
                out.push('\\');
                out.push(c);
            }
            '[' => out.push_str("\\["),
            c => out.push(c),
        }
        first = first && c.is_whitespace();
    }
    out
}

/// Markdown report.
pub fn markdown(r: &BenchmarkResults, saves: &Saves<'_>) -> String {
    let mut out = String::from("# Blue Onyx Prism benchmark report\n\n");
    for s in sections(r, saves) {
        let _ = writeln!(
            out,
            "{} {}\n",
            "#".repeat(s.level as usize),
            md_text(&s.heading)
        );
        for p in &s.paragraphs {
            let _ = writeln!(out, "{}\n", md_text(p));
        }
        for t in &s.tables {
            if t.rows.is_empty() {
                continue;
            }
            if !t.title.is_empty() {
                let _ = writeln!(out, "**{}**\n", md_text(&t.title));
            }
            let _ = writeln!(
                out,
                "| {} |",
                t.head
                    .iter()
                    .map(|h| md_cell(h))
                    .collect::<Vec<_>>()
                    .join(" | ")
            );
            let _ = writeln!(out, "|{}", " --- |".repeat(t.head.len()));
            for row in &t.rows {
                let _ = writeln!(
                    out,
                    "| {} |",
                    row.iter()
                        .map(|c| md_cell(c))
                        .collect::<Vec<_>>()
                        .join(" | ")
                );
            }
            out.push('\n');
        }
    }
    out
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Self-contained HTML report.
pub fn html(r: &BenchmarkResults, saves: &Saves<'_>) -> String {
    let mut out = String::from(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\
         <title>Blue Onyx Prism benchmark report</title><style>\
         :root{--bg:#f6f7f9;--fg:#1d2330;--muted:#5d6677;--card:#fff;--border:#d9dde5}\
         @media (prefers-color-scheme: dark){:root{--bg:#12151b;--fg:#dfe4ec;--muted:#949db0;--card:#1b2029;--border:#2d3442}}\
         body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,'Segoe UI',Roboto,sans-serif}\
         main{max-width:1200px;margin:0 auto;padding:1.5rem}p{color:var(--muted)}\
         .scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--border);margin:.5rem 0 1rem}\
         th,td{padding:.35rem .6rem;border-bottom:1px solid var(--border);text-align:left;white-space:nowrap}\
         th{font-size:.85rem;color:var(--muted)}h3{font-size:1rem}\
         th.th-sortable{cursor:pointer;user-select:none}\
         th .th-sort{margin-left:.25rem;padding:0 .2rem;border:0;background:none;color:inherit;font:inherit;font-size:.8em;cursor:pointer}\
         th .th-sort .th-sort-arrow{opacity:.45}th .th-sort.on .th-sort-arrow{opacity:1}th .th-sort .th-sort-rank{font-weight:700}\
         .sort-tools{display:flex;justify-content:flex-end;gap:.6rem;font-size:.85rem}\
         .sort-tools[hidden],.sort-tools [hidden]{display:none}.sort-tools .sort-by{display:none}\
         @media (max-width:700px){.sort-tools{justify-content:flex-start}.sort-tools .sort-by{display:inline-flex}}\
         .sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}\
         </style></head><body><main>\n<h1>Blue Onyx Prism benchmark report</h1>\n",
    );
    let mut index = 0;
    for s in sections(r, saves) {
        let _ = writeln!(out, "<h{l}>{}</h{l}>", html_escape(&s.heading), l = s.level);
        for p in &s.paragraphs {
            let _ = writeln!(out, "<p>{}</p>", html_escape(p));
        }
        for t in &s.tables {
            if t.rows.is_empty() {
                continue;
            }
            if !t.title.is_empty() {
                let _ = writeln!(out, "<h3>{}</h3>", html_escape(&t.title));
            }
            // Each table sorts on its own (PrismSort, attached by its `data-sort` key).
            index += 1;
            let _ = write!(
                out,
                "<div class=\"scroll\"><table data-sort=\"report-{index}\"><thead><tr>"
            );
            for (i, h) in t.head.iter().enumerate() {
                let first = if t.numbers.desc.get(i).copied().unwrap_or(false) {
                    " data-sort-first=\"desc\""
                } else {
                    ""
                };
                let _ = write!(out, "<th{first}>{}</th>", html_escape(h));
            }
            out.push_str("</tr></thead><tbody>\n");
            for (k, row) in t.rows.iter().enumerate() {
                out.push_str("<tr>");
                for (i, c) in row.iter().enumerate() {
                    let v = t
                        .numbers
                        .values
                        .get(k)
                        .and_then(|v| v.get(i).copied().flatten())
                        .filter(|v| v.is_finite());
                    match v {
                        Some(v) => {
                            let _ = write!(out, "<td data-v=\"{v}\">{}</td>", html_escape(c));
                        }
                        None => {
                            let _ = write!(out, "<td>{}</td>", html_escape(c));
                        }
                    }
                }
                out.push_str("</tr>\n");
            }
            out.push_str("</tbody></table></div>\n");
        }
    }
    // The sorter inline (opened from disk: no server to load it from); `</` escaped so nothing in
    // it can close the element early.
    out.push_str("</main>\n<script>\n");
    out.push_str(&SORT_JS.replace("</", "<\\/"));
    out.push_str("\n</script></body></html>\n");
    out
}

/// Write the report for `path` by its extension (`.html`/`.htm` or `.md`/`.markdown`).
pub fn write(r: &BenchmarkResults, saves: &Saves<'_>, path: &Path) -> Result<()> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let text = match ext.as_str() {
        "html" | "htm" => html(r, saves),
        "md" | "markdown" => markdown(r, saves),
        _ => bail!("--report {}: use a .html or .md file name", path.display()),
    };
    std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests;
