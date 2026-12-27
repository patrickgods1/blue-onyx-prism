//! The Models tab's Comparison cards ([`compare_cards`]): one per `compare_group`, the table of
//! [`crate::training::compare`] in the page's words. [`group_comparison`] is that table for one
//! group (`GET /v1/train/compare`).

use crate::training::compare::{self, CompareRun, Comparison};
use crate::training::service::{RunRecord, RunState};

/// One cell of a comparison table (AP50-95, AP50 beneath).
pub(in crate::server::train::runs) struct CompareCell {
    pub(in crate::server::train::runs) ap: String,
    pub(in crate::server::train::runs) ap50: String,
    pub(in crate::server::train::runs) images: usize,
    pub(in crate::server::train::runs) best: bool,
}

pub(in crate::server::train::runs) struct CompareRowView {
    pub(in crate::server::train::runs) name: String,
    /// The training seed of a repeat (shown as `seed 1` beside the model).
    pub(in crate::server::train::runs) seed: Option<u64>,
    pub(in crate::server::train::runs) model: String,
    pub(in crate::server::train::runs) scene: String,
    pub(in crate::server::train::runs) routed: bool,
    /// The run's state while it has no benchmark (`running`, `failed`); empty when benchmarked.
    pub(in crate::server::train::runs) state: String,
    /// `best 12 / stopped 27`.
    pub(in crate::server::train::runs) epochs: String,
    /// Day, night, IR, all.
    pub(in crate::server::train::runs) cells: Vec<CompareCell>,
    pub(in crate::server::train::runs) in_scope: String,
    pub(in crate::server::train::runs) ms: String,
    pub(in crate::server::train::runs) ms_best: bool,
    /// Person recall, vehicle recall, false alerts ([`ALERT_COLUMNS`]).
    pub(in crate::server::train::runs) alerts: Vec<AlertCell>,
    /// AP50-95 on the held-out random picks (shown with [`CompareCard::random`]).
    pub(in crate::server::train::runs) random: AlertCell,
    /// Its place in the card's Best first order ([`compare::best_order`], `data-best`); None for
    /// a routed row, and for every row of runs that do not compare.
    pub(in crate::server::train::runs) best: Option<usize>,
}

/// The "mean of N seeds" row of a Comparison card.
pub(in crate::server::train::runs) struct SeedSummaryView {
    pub(in crate::server::train::runs) label: String,
    pub(in crate::server::train::runs) model: String,
    pub(in crate::server::train::runs) scene: String,
    /// Day, night, IR, all, in scope, random picks (only with [`CompareCard::random`]), p50 ms,
    /// person R, vehicle R, false alerts, person false alerts: `mean (min-max)`.
    pub(in crate::server::train::runs) cells: Vec<String>,
}

/// `0.412 (0.398–0.431)` of a [`compare::Spread`] with `decimals` places (`scale` 100 = percent):
/// mean, then min to max joined by an en dash.
fn spread_text(s: Option<&compare::Spread>, decimals: usize, scale: f64, unit: &str) -> String {
    s.map_or_else(
        || "\u{2014}".into(),
        |s| {
            format!(
                "{:.d$}{unit} ({:.d$}\u{2013}{:.d$}{unit})",
                s.mean * scale,
                s.min * scale,
                s.max * scale,
                d = decimals
            )
        },
    )
}

fn seed_summary_view(sm: &compare::SeedSummary, random: bool) -> SeedSummaryView {
    let col =
        |c: &str, d: usize, scale: f64, unit: &str| spread_text(sm.columns.get(c), d, scale, unit);
    let mut cells = vec![
        col("day", 3, 1.0, ""),
        col("night", 3, 1.0, ""),
        col("ir", 3, 1.0, ""),
        col("all", 3, 1.0, ""),
        "\u{2014}".into(),
        col("ms_p50", 1, 1.0, ""),
        col("person_recall", 2, 1.0, ""),
        col("vehicle_recall", 2, 1.0, ""),
        col("false_alerts", 1, 100.0, "%"),
        col("person_false_alerts", 1, 100.0, "%"),
    ];
    if random {
        // After `in scope`, as in the table's head.
        cells.insert(5, col("random", 3, 1.0, ""));
    }
    SeedSummaryView {
        label: sm.label.clone(),
        model: sm.model.clone(),
        scene: sm.scene.clone(),
        cells,
    }
}

/// Text and hover text of a comparison row's random-picks cell: AP50-95, and what it covers.
fn random_cell(row: &compare::Row) -> (String, String) {
    let Some(s) = row
        .random
        .as_ref()
        .filter(|s| s.ap50_95.is_some_and(f64::is_finite))
    else {
        return ("\u{2014}".into(), String::new());
    };
    let mut title = format!(
        "AP50-95 on {} held-out frames picked at random ({} objects)",
        s.images, s.gt
    );
    if let Some(a) = s.ap50.filter(|a| a.is_finite()) {
        title.push_str(&format!(", AP50 {a:.3}"));
    }
    if let Some(r) = s.recall.filter(|r| r.is_finite()) {
        let at = row
            .threshold
            .map_or_else(String::new, |t| format!(" at threshold {t:.2}"));
        title.push_str(&format!(", recall {r:.2}{at}"));
    }
    (ap_text(s.ap50_95), title)
}

/// The tip of the Comparison card's random-picks column head (`frames`, `objects` of the first
/// run that has them; runs whose counts differ are warned about).
fn random_tip(frames: usize, objects: usize) -> String {
    format!(
        "AP50-95 on held-out frames the queue picked at random ({frames} frames, {objects} \
         objects): nobody chose them, so this is the least biased score. Hidden under {} frames.",
        compare::MIN_RANDOM_HELDOUT
    )
}

/// One alerting cell of a comparison row: `0.39`, `3/130`, a dash when unknown.
pub(in crate::server::train::runs) struct AlertCell {
    pub(in crate::server::train::runs) text: String,
    /// Hover text (the threshold, the false-alert rate).
    pub(in crate::server::train::runs) title: String,
    pub(in crate::server::train::runs) best: bool,
}

/// The alerting columns of the Comparison card, in table order ([`compare::COLUMNS`] ids).
const ALERT_COLUMNS: [&str; 4] = [
    "person_recall",
    "vehicle_recall",
    "false_alerts",
    "person_false_alerts",
];

/// The Comparison card of one `compare_group`.
pub(in crate::server::train::runs) struct CompareCard {
    pub(in crate::server::train::runs) group: String,
    /// The latest group (and the latest with a result) starts open; older ones collapsed.
    pub(in crate::server::train::runs) open: bool,
    pub(in crate::server::train::runs) comparable: bool,
    pub(in crate::server::train::runs) warnings: Vec<String>,
    pub(in crate::server::train::runs) rows: Vec<CompareRowView>,
    /// "Mean of N seeds" rows (runs that differ only by training seed).
    pub(in crate::server::train::runs) seed_summaries: Vec<SeedSummaryView>,
    /// The random-picks column is shown ([`compare::Comparison::random_column`]).
    pub(in crate::server::train::runs) random: bool,
    /// Its head's tip ([`random_tip`]); empty when hidden.
    pub(in crate::server::train::runs) random_tip: String,
}

/// An AP as shown (`0.512`), a dash when unknown.
pub(super) fn ap_text(v: Option<f64>) -> String {
    v.filter(|v| v.is_finite())
        .map_or_else(|| "\u{2014}".into(), |v| format!("{v:.3}"))
}

/// The runs of each `compare_group` in `records` (queue order), groups by their latest run,
/// the newest group first; only groups of two runs or more.
pub(in crate::server::train::runs) fn compare_groups(
    records: &[RunRecord],
) -> Vec<(String, Vec<&RunRecord>)> {
    let mut groups: Vec<(String, Vec<&RunRecord>, usize)> = Vec::new();
    for (i, r) in records.iter().enumerate() {
        let Some(g) = r.request.compare_group.as_deref() else {
            continue;
        };
        match groups.iter_mut().find(|(k, _, _)| k == g) {
            Some((_, v, last)) => {
                v.push(r);
                *last = i;
            }
            None => groups.push((g.to_string(), vec![r], i)),
        }
    }
    groups.retain(|(_, v, _)| v.len() >= 2);
    groups.sort_by_key(|g| std::cmp::Reverse(g.2));
    groups.into_iter().map(|(g, v, _)| (g, v)).collect()
}

/// A run record as a row of [`compare::compare`].
fn compare_run(r: &RunRecord) -> CompareRun {
    let p = r.progress.as_ref();
    let stop = p.and_then(|p| p.stopped.as_ref());
    CompareRun {
        name: r.name.clone(),
        model: r.request.recipe.label(),
        scene: r.request.scene,
        // A run that asked for no classes trained those of its exports.
        classes: r.dataset.as_ref().map_or_else(
            || r.request.classes.clone().unwrap_or_default(),
            |d| d.classes.clone(),
        ),
        rename: r.request.rename.clone(),
        excluded: r.request.excluded,
        ignore: p
            .and_then(|p| p.settings.as_ref())
            .map(crate::training::progress::RunSettings::ignore_mode),
        negative_share: p
            .and_then(|p| p.settings.as_ref())
            .and_then(|s| s.negative_share),
        static_cap: p
            .and_then(|p| p.settings.as_ref())
            .and_then(|s| s.static_cap),
        workers: p.and_then(|p| p.settings.as_ref()).and_then(|s| s.workers),
        balance: r.request.balance.clone(),
        best_epoch: stop
            .map(|s| s.best_epoch)
            .or_else(|| p.and_then(|p| p.best.as_ref()).map(|b| b.epoch)),
        // A run that trained to its end stopped at its last epoch.
        stopped_epoch: stop.map(|s| s.epoch).or_else(|| {
            p.filter(|p| p.epoch > 0 && (r.state == RunState::Done || p.phase.is_some()))
                .map(|p| p.epoch)
        }),
        seed: r.request.train_seed,
        select_metric: r.select_metric(),
        select_classes: crate::training::progress::selected_classes(p),
        bench: r.benchmark.clone(),
    }
}

/// The comparison of `group` in `records`: its runs and the table; None when no run has it.
pub(in crate::server::train::runs) fn group_comparison<'a>(
    records: &'a [RunRecord],
    group: &str,
) -> Option<(Vec<&'a RunRecord>, Comparison)> {
    let runs: Vec<&RunRecord> = records
        .iter()
        .filter(|r| r.request.compare_group.as_deref() == Some(group))
        .collect();
    if runs.is_empty() {
        return None;
    }
    let c = compare::compare(&runs.iter().map(|r| compare_run(r)).collect::<Vec<_>>());
    Some((runs, c))
}

/// The Comparison cards of `records` (see [`compare_groups`]); older groups start collapsed.
pub(in crate::server::train::runs) fn compare_cards(records: &[RunRecord]) -> Vec<CompareCard> {
    let groups = compare_groups(records);
    // Open: the newest group, and the newest one with a result when that one has none yet.
    let with_results = groups
        .iter()
        .position(|(_, runs)| runs.iter().any(|r| r.benchmark.is_some()));
    groups
        .into_iter()
        .enumerate()
        .map(|(i, (group, runs))| {
            let c = compare::compare(&runs.iter().map(|r| compare_run(r)).collect::<Vec<_>>());
            let best = |row: usize, col: &str| c.best_per_column.get(col) == Some(&row);
            let order = compare::best_order(&c);
            let rows = c
                .rows
                .iter()
                .enumerate()
                .map(|(k, row)| {
                    let state = runs
                        .get(k)
                        .filter(|r| !row.routed && r.benchmark.is_none())
                        .map(|r| {
                            if r.state == RunState::Done {
                                "no held-out score".to_string()
                            } else {
                                r.state.as_str().to_string()
                            }
                        })
                        .unwrap_or_default();
                    let cells = [
                        ("day", &row.day),
                        ("night", &row.night),
                        ("ir", &row.ir),
                        ("all", &row.all),
                    ]
                    .into_iter()
                    .map(|(col, cell)| CompareCell {
                        ap: ap_text(cell.ap50_95),
                        ap50: cell.ap50.map_or_else(String::new, |a| format!("{a:.3}")),
                        images: cell.images,
                        best: !row.routed && best(k, col),
                    })
                    .collect();
                    let by = row.selected_by();
                    let epochs = match (row.best_epoch, row.stopped_epoch) {
                        (Some(b), Some(s)) => format!("best {b}{by} / stopped {s}"),
                        (Some(b), None) => format!("best {b}{by}"),
                        (None, Some(s)) => format!("stopped {s}"),
                        (None, None) => "\u{2014}".into(),
                    };
                    CompareRowView {
                        best: order.iter().position(|&i| i == k).map(|p| p + 1),
                        name: row.name.clone(),
                        seed: row.seed,
                        model: row.model.clone(),
                        scene: row.scene.clone(),
                        routed: row.routed,
                        state,
                        epochs,
                        cells,
                        in_scope: ap_text(row.in_scope),
                        ms: row
                            .ms_p50
                            .map_or_else(|| "\u{2014}".into(), |m| format!("{m:.1}")),
                        ms_best: !row.routed && best(k, "ms_p50"),
                        alerts: ALERT_COLUMNS
                            .iter()
                            .map(|col| {
                                let (text, title) = alert_cell(row, col);
                                AlertCell {
                                    text,
                                    title,
                                    best: !row.routed && best(k, col),
                                }
                            })
                            .collect(),
                        random: {
                            let (text, title) = random_cell(row);
                            AlertCell {
                                text,
                                title,
                                best: !row.routed && best(k, "random"),
                            }
                        },
                    }
                })
                .collect();
            let random_tip = c
                .rows
                .iter()
                .find_map(|r| r.random.as_ref())
                .filter(|_| c.random_column)
                .map_or_else(String::new, |s| random_tip(s.images, s.gt));
            CompareCard {
                group,
                open: i == 0 || Some(i) == with_results,
                comparable: c.comparable,
                warnings: c.warnings,
                rows,
                seed_summaries: c
                    .seed_summaries
                    .iter()
                    .map(|sm| seed_summary_view(sm, c.random_column))
                    .collect(),
                random: c.random_column,
                random_tip,
            }
        })
        .collect()
}

/// Text and hover text of alerting column `col` of a comparison row (a dash when the run has
/// no such figure: not benchmarked, an older version, a routed row).
fn alert_cell(row: &compare::Row, col: &str) -> (String, String) {
    let at = row
        .threshold
        .map_or_else(String::new, |t| format!(" at threshold {t:.2}"));
    let dash = || ("\u{2014}".to_string(), String::new());
    match col {
        "person_recall" | "vehicle_recall" => {
            let v = if col == "person_recall" {
                row.person_recall
            } else {
                row.vehicle_recall
            };
            v.filter(|v| v.is_finite()).map_or_else(dash, |v| {
                (format!("{v:.2}"), format!("recall{at}, IoU 0.5"))
            })
        }
        "person_false_alerts" => row.person_false_alerts.map_or_else(dash, |f| {
            let rate = f
                .rate()
                .map_or_else(String::new, |r| format!(" ({:.1}%)", r * 100.0));
            (
                f.text(),
                format!(
                    "{} of {} frames without a person had a person detection{rate}{at}",
                    f.alerts, f.frames
                ),
            )
        }),
        "false_alerts" => row.false_alerts.map_or_else(dash, |f| {
            let rate = f
                .rate()
                .map_or_else(String::new, |r| format!(" ({:.1}%)", r * 100.0));
            (
                f.text(),
                format!(
                    "{} of {} frames without any object alerted{rate}{at}",
                    f.alerts, f.empty_frames
                ),
            )
        }),
        _ => dash(),
    }
}

#[cfg(test)]
mod tests;
