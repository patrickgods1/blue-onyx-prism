//! Day / night / mixed comparison of runs queued together (`TrainRequest.compare_group`): one
//! row per run with its held-out AP per scene ([`BenchSummary::by_scene`]) and speed, the best
//! value of each column, and a "routed" row per model when the group has a day run and a night
//! (or IR) run: the day run's day AP beside the night run's night / IR AP, as a service with
//! `night_model` routing would score. Scenes are scored separately, so no combined AP is made
//! up. Beside AP, the alerting figures of the post-training benchmark at its configured threshold
//! (every held-out frame): person recall, vehicle recall (car/truck/bus merged) and false alerts
//! on frames without any object, and false person alerts on frames without a person (a parked car
//! does not hide them; best = highest recall, lowest false-alert rate). A warning names runs whose
//! AP averages different classes (a class counts with at least
//! [`crate::benchmark::metrics::MIN_CLASS_GT`] held-out objects). Pure; the
//! Train tab and `train run --scene ... --scene ...` render it. Runs that differ only by
//! training seed (`--seeds`, "Repeat with N seeds") also get a "mean of N seeds" summary
//! ([`SeedSummary`]: mean and range per column; never the best of a column). A "random picks"
//! column holds AP50-95 on the held-out frames the Review queue picked at random
//! ([`BenchSummary::random`], the least biased score), shown only when every benchmarked run has
//! at least [`MIN_RANDOM_HELDOUT`] of them ([`Comparison::random_column`]).

use super::dataset::{Balance, Excluded, IgnoreMode, SceneFilter};
use super::job::{BenchSummary, SceneAp, SubsetScore};
use super::recipe::SelectMetric;
use serde::Serialize;
use std::collections::BTreeMap;

/// One finished (or failed) run of a group.
#[derive(Debug, Clone, PartialEq)]
pub struct CompareRun {
    /// The trained model's name.
    pub name: String,
    /// Model label (`yolo26n`, `rfdetr-nano`).
    pub model: String,
    pub scene: SceneFilter,
    /// The run's classes (head order); empty = not known yet (it asked for none and has no dataset).
    pub classes: Vec<String>,
    /// Its class merges (`TrainRequest.rename`; an empty target drops the label).
    pub rename: BTreeMap<String, String>,
    pub excluded: Excluded,
    /// What its training frames with ignore regions became (`RunSettings::ignore_mode`); None
    /// while the run has not started training.
    pub ignore: Option<IgnoreMode>,
    /// The share of empty training frames it kept (`RunSettings::negative_share`); None =
    /// unknown (not started, or a record from before it was recorded).
    pub negative_share: Option<f32>,
    /// The most frames per static spot (`RunSettings::static_cap`, `Some(0)` = off); None =
    /// unknown.
    pub static_cap: Option<u32>,
    /// Data loader workers it trained with (`RunSettings::workers`); None = unknown.
    pub workers: Option<u32>,
    /// How the run balanced its training frames (off for older runs).
    pub balance: Balance,
    /// Best epoch (1-based) and the epoch training stopped at, when known.
    pub best_epoch: Option<u32>,
    pub stopped_epoch: Option<u32>,
    /// The run's training seed (`TrainRequest.train_seed`; None = not a repeat).
    pub seed: Option<u64>,
    /// The metric that picked its best epoch (`RunRecord::select_metric`).
    pub select_metric: SelectMetric,
    /// The classes its best epoch was picked over (the trainer's `support` event: classes with at
    /// least `MIN_CLASS_GT` validation boxes); None = every class (no such class, or a run from
    /// before the rule).
    pub select_classes: Option<Vec<String>>,
    /// None while the run has no benchmark (running, failed, or nothing held out).
    pub bench: Option<BenchSummary>,
}

/// AP50-95 and AP50 of a column.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Default)]
pub struct Cell {
    pub ap50_95: Option<f64>,
    pub ap50: Option<f64>,
    pub images: usize,
}

impl From<&SceneAp> for Cell {
    fn from(a: &SceneAp) -> Self {
        Self {
            ap50_95: a.ap50_95,
            ap50: a.ap50,
            images: a.images,
        }
    }
}

/// One row of the table.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Row {
    /// Run name, or `<day run> + <night run>` for a routed row.
    pub name: String,
    pub model: String,
    /// Canonical scene filter (`day+night routed` for a routed row).
    pub scene: String,
    /// A routed row (copies of other rows' cells, not a run).
    pub routed: bool,
    /// The run's training seed, when it is one of several repeats.
    pub seed: Option<u64>,
    pub best_epoch: Option<u32>,
    pub stopped_epoch: Option<u32>,
    /// The metric that picked `best_epoch` (None for a routed row).
    pub select_metric: Option<SelectMetric>,
    pub day: Cell,
    pub night: Cell,
    pub ir: Cell,
    /// Every held-out frame (None for a routed row).
    pub all: Cell,
    /// AP50-95 over the scenes the run trained on.
    pub in_scope: Option<f64>,
    pub ms_p50: Option<f64>,
    /// Confidence threshold of the alerting figures below (None for a routed row and runs of
    /// older versions, like the figures).
    pub threshold: Option<f32>,
    /// Recall of `person` at `threshold` over every held-out frame.
    pub person_recall: Option<f64>,
    /// Recall of vehicles (car/truck/bus/vehicle merged) at `threshold`.
    pub vehicle_recall: Option<f64>,
    /// False alerts on held-out frames without any object.
    pub false_alerts: Option<FalseAlerts>,
    /// False person alerts on held-out frames without a person (other objects allowed: a
    /// parked car does not hide them); None for a routed row and runs of older versions.
    pub person_false_alerts: Option<PersonAlerts>,
    /// The held-out frames the Review queue picked at random ([`BenchSummary::random`]; None for a
    /// routed row, a run without any and runs of older versions). Its AP50-95 is the `random`
    /// column, shown only with [`Comparison::random_column`].
    pub random: Option<SubsetScore>,
}

/// Empty frames (no scored object) that alerted at the threshold, of all empty frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FalseAlerts {
    pub alerts: usize,
    pub empty_frames: usize,
}

impl FalseAlerts {
    /// From a benchmark summary; None when it has no empty-frame counts.
    pub fn of(b: &BenchSummary) -> Option<Self> {
        Some(Self {
            alerts: b.empty_frame_alerts?,
            empty_frames: b.empty_frames?,
        })
    }

    /// Share of the empty frames that alerted (None without empty frames).
    pub fn rate(&self) -> Option<f64> {
        (self.empty_frames > 0).then(|| self.alerts as f64 / self.empty_frames as f64)
    }

    /// `3/130`.
    pub fn text(&self) -> String {
        format!("{}/{}", self.alerts, self.empty_frames)
    }
}

/// Frames without a person that got a person detection at the threshold, of all such frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PersonAlerts {
    pub alerts: usize,
    pub frames: usize,
}

impl PersonAlerts {
    /// From a benchmark summary; None when it has no person counts.
    pub fn of(b: &BenchSummary) -> Option<Self> {
        Some(Self {
            alerts: b.person_false_alerts?,
            frames: b.person_free_frames?,
        })
    }

    /// Share of the frames without a person that alerted (None without such frames).
    pub fn rate(&self) -> Option<f64> {
        (self.frames > 0).then(|| self.alerts as f64 / self.frames as f64)
    }

    /// `2/210`.
    pub fn text(&self) -> String {
        format!("{}/{}", self.alerts, self.frames)
    }
}

/// Which way a column improves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Better {
    Higher,
    Lower,
}

/// Column ids of [`Comparison::best_per_column`] and the direction each improves in. A new
/// column is one entry here plus its arm in [`value`].
pub const COLUMNS: [(&str, Better); 14] = [
    ("day", Better::Higher),
    ("night", Better::Higher),
    ("ir", Better::Higher),
    ("all", Better::Higher),
    ("day_ap50", Better::Higher),
    ("night_ap50", Better::Higher),
    ("ir_ap50", Better::Higher),
    ("all_ap50", Better::Higher),
    ("ms_p50", Better::Lower),
    ("person_recall", Better::Higher),
    ("vehicle_recall", Better::Higher),
    // The false-alert rate (alerts / empty frames).
    ("false_alerts", Better::Lower),
    // False person alerts / frames without a person.
    ("person_false_alerts", Better::Lower),
    // AP50-95 on the held-out random picks (only with `Comparison::random_column`).
    ("random", Better::Higher),
];

/// Fewest held-out random picks ([`BenchSummary::random`]) every benchmarked run needs before the
/// Comparison shows its `random` column: AP over fewer frames moves too much from frame to frame.
pub const MIN_RANDOM_HELDOUT: usize = 50;

/// Mean and range of one column over the runs of a [`SeedSummary`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Spread {
    pub mean: f64,
    pub min: f64,
    pub max: f64,
}

/// "Mean of N seeds": the repeats of one model on one scene filter.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SeedSummary {
    /// `mean of 3 seeds`.
    pub label: String,
    pub model: String,
    pub scene: String,
    /// Runs summarised.
    pub runs: usize,
    /// Column id ([`COLUMNS`]) -> spread over the runs that have a value for it.
    pub columns: BTreeMap<String, Spread>,
}

fn seed_summaries(rows: &[Row], random_column: bool) -> Vec<SeedSummary> {
    let mut keys: Vec<(&str, &str)> = Vec::new();
    for r in rows.iter().filter(|r| !r.routed && r.seed.is_some()) {
        let k = (r.model.as_str(), r.scene.as_str());
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    let mut out = Vec::new();
    for (model, scene) in keys {
        let set: Vec<&Row> = rows
            .iter()
            .filter(|r| !r.routed && r.seed.is_some() && r.model == model && r.scene == scene)
            .collect();
        if set.len() < 2 {
            continue;
        }
        let mut columns = BTreeMap::new();
        for (col, _) in COLUMNS
            .into_iter()
            .filter(|(c, _)| random_column || *c != "random")
        {
            let vals: Vec<f64> = set.iter().filter_map(|r| value(r, col)).collect();
            if vals.is_empty() {
                continue;
            }
            columns.insert(
                col.to_string(),
                Spread {
                    mean: vals.iter().sum::<f64>() / vals.len() as f64,
                    min: vals.iter().copied().fold(f64::INFINITY, f64::min),
                    max: vals.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                },
            );
        }
        out.push(SeedSummary {
            label: format!("mean of {} seeds", set.len()),
            model: model.to_string(),
            scene: scene.to_string(),
            runs: set.len(),
            columns,
        });
    }
    out
}

/// The comparison of a group.
#[derive(Debug, Clone, PartialEq, Serialize, Default)]
pub struct Comparison {
    pub rows: Vec<Row>,
    /// Column id ([`COLUMNS`]: AP50-95 per scene, `<scene>_ap50`, `ms_p50`, `person_recall`,
    /// `vehicle_recall`, `false_alerts`) -> index of the best run row (highest AP / recall,
    /// lowest time / false-alert rate; ties: the first). Routed rows never count. Without
    /// [`Self::comparable`] only `ms_p50`: it is the one figure that does not rest on the held-out
    /// images and their labels.
    pub best_per_column: BTreeMap<String, usize>,
    /// One summary per set of two or more runs of the same model and scene that differ only by
    /// training seed. Never counted for `best_per_column`.
    pub seed_summaries: Vec<SeedSummary>,
    /// False when the runs were not benchmarked on the same held-out frames and labels.
    pub comparable: bool,
    /// Whether the `random` column is shown: every benchmarked run has at least
    /// [`MIN_RANDOM_HELDOUT`] held-out random picks. Without it the column is neither shown nor
    /// in `best_per_column` or the seed summaries (the rows still carry `random`).
    pub random_column: bool,
    pub warnings: Vec<String>,
}

fn row_of(r: &CompareRun) -> Row {
    let cell = |s: &str| -> Cell {
        r.bench
            .as_ref()
            .and_then(|b| b.by_scene.get(s))
            .map(Cell::from)
            .unwrap_or_default()
    };
    Row {
        name: r.name.clone(),
        model: r.model.clone(),
        scene: r.scene.as_str().to_string(),
        routed: false,
        seed: r.seed,
        best_epoch: r.best_epoch,
        stopped_epoch: r.stopped_epoch,
        select_metric: Some(r.select_metric),
        day: cell("day"),
        night: cell("night"),
        ir: cell("ir"),
        all: cell("all"),
        in_scope: r
            .bench
            .as_ref()
            .and_then(|b| b.in_scope.as_ref())
            .and_then(|a| a.ap50_95),
        ms_p50: r.bench.as_ref().and_then(|b| b.ms_p50),
        threshold: r.bench.as_ref().and_then(|b| b.threshold),
        person_recall: r.bench.as_ref().and_then(|b| b.person_recall),
        vehicle_recall: r.bench.as_ref().and_then(|b| b.vehicle_recall),
        false_alerts: r.bench.as_ref().and_then(FalseAlerts::of),
        person_false_alerts: r.bench.as_ref().and_then(PersonAlerts::of),
        random: r.bench.as_ref().and_then(|b| b.random.clone()),
    }
}

impl Row {
    /// " by F2" beside the best epoch of a run not selected by mAP (empty otherwise).
    pub fn selected_by(&self) -> String {
        self.select_metric
            .filter(|m| !m.is_default())
            .map_or_else(String::new, |m| format!(" by {}", m.short()))
    }
}

/// The value of column `c` of a row.
fn value(r: &Row, c: &str) -> Option<f64> {
    match c {
        "day" => r.day.ap50_95,
        "night" => r.night.ap50_95,
        "ir" => r.ir.ap50_95,
        "all" => r.all.ap50_95,
        "day_ap50" => r.day.ap50,
        "night_ap50" => r.night.ap50,
        "ir_ap50" => r.ir.ap50,
        "all_ap50" => r.all.ap50,
        "ms_p50" => r.ms_p50,
        "person_recall" => r.person_recall,
        "vehicle_recall" => r.vehicle_recall,
        "false_alerts" => r.false_alerts.and_then(|f| f.rate()),
        "person_false_alerts" => r.person_false_alerts.and_then(|f| f.rate()),
        "random" => r.random.as_ref().and_then(|s| s.ap50_95),
        _ => None,
    }
    .filter(|v| v.is_finite())
}

/// The figures of the Models tab's "Best first" order, in order: person recall, vehicle recall,
/// AP50-95 on every held-out frame (higher is better each). What alerting sees comes first: a
/// missed person is the costliest error of a camera model.
pub type BestKeys = [Option<f64>; 3];

/// [`BestKeys`] of a run's held-out benchmark (all None without one).
pub fn best_keys(b: Option<&BenchSummary>) -> BestKeys {
    let Some(b) = b else {
        return [None; 3];
    };
    [
        b.person_recall,
        b.vehicle_recall,
        b.by_scene.get("all").and_then(|a| a.ap50_95),
    ]
}

/// Indices of `keys` best first: by each figure of [`BestKeys`] in turn, highest first, a
/// missing (or not finite) figure after every present one; rows equal on all three keep their
/// given order. Plain values, no noise rule: these are one run's figures on one held-out set,
/// with no repeat to measure a noise from.
pub fn best_order_by(keys: &[BestKeys]) -> Vec<usize> {
    use std::cmp::Ordering;
    // Highest first, a missing figure last.
    let one = |x: Option<f64>, y: Option<f64>| match (
        x.filter(|v| v.is_finite()),
        y.filter(|v| v.is_finite()),
    ) {
        (Some(x), Some(y)) => y.total_cmp(&x),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    };
    let mut idx: Vec<(usize, &BestKeys)> = keys.iter().enumerate().collect();
    idx.sort_by(|(_, a), (_, b)| {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| one(*x, *y))
            .find(|o| o.is_ne())
            .unwrap_or(Ordering::Equal)
    });
    idx.into_iter().map(|(i, _)| i).collect()
}

/// The run rows of a comparison best first (indices into its `rows`; [`best_order_by`] over person
/// R, vehicle R, all AP50-95): the Comparison card's `data-best`. Routed rows are left out
/// (they copy other rows' cells and stay pinned under the runs). Empty when the runs are not
/// [`Comparison::comparable`]: they keep the order they were queued in.
pub fn best_order(c: &Comparison) -> Vec<usize> {
    if !c.comparable {
        return Vec::new();
    }
    let runs: Vec<(usize, BestKeys)> = c
        .rows
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.routed)
        .map(|(i, r)| (i, [r.person_recall, r.vehicle_recall, r.all.ap50_95]))
        .collect();
    let keys: Vec<BestKeys> = runs.iter().map(|(_, k)| *k).collect();
    best_order_by(&keys)
        .into_iter()
        .filter_map(|k| runs.get(k).map(|(i, _)| *i))
        .collect()
}

/// The values of `it` without repeats, in first-seen order (told apart by `==` on the values
/// themselves, before any formatting).
fn distinct<T: PartialEq>(it: impl IntoIterator<Item = T>) -> Vec<T> {
    let mut out: Vec<T> = Vec::new();
    for v in it {
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

/// Push `msg(labels joined by " / ")` when there are two or more `labels` (distinct values).
fn warn_if_mixed(warnings: &mut Vec<String>, labels: &[String], msg: impl FnOnce(&str) -> String) {
    if labels.len() > 1 {
        warnings.push(msg(&labels.join(" / ")));
    }
}

/// Build the comparison of `runs` (in queue order).
pub fn compare(runs: &[CompareRun]) -> Comparison {
    let (comparable, mut warnings) = fingerprint_warnings(runs);
    warnings.extend(setting_warnings(runs));
    let rows: Vec<Row> = runs.iter().map(row_of).collect();
    let (random_column, picks_warning) = random_picks(&rows, runs);
    warnings.extend(picks_warning);
    let mut best_per_column = best_per_column(&rows, random_column);
    if !comparable {
        best_per_column.retain(|col, _| col == "ms_p50");
    }
    let seed_summaries = seed_summaries(&rows, random_column);
    let mut c = Comparison {
        comparable,
        warnings,
        rows,
        best_per_column,
        seed_summaries,
        random_column,
    };
    c.rows.extend(routed_rows(runs));
    c
}

/// Whether the runs were benchmarked on the same held-out frames and labels, and the warning when not
/// (or when some recorded no fingerprint of the frames).
fn fingerprint_warnings(runs: &[CompareRun]) -> (bool, Vec<String>) {
    let prints: Vec<(&str, Option<&str>)> = runs
        .iter()
        .filter_map(|r| {
            r.bench
                .as_ref()
                .map(|b| (r.name.as_str(), b.heldout_fingerprint.as_deref()))
        })
        .collect();
    let known: Vec<&str> = prints.iter().filter_map(|(_, f)| *f).collect();
    if known.iter().any(|f| Some(f) != known.first()) {
        return (
            false,
            vec![
                "the runs were benchmarked on different held-out frames (the exports changed \
                 between them), so their AP is not comparable; queue the comparison again"
                    .into(),
            ],
        );
    }
    // Of runs with the same classes only: others are scored on other labels by their settings.
    let mut labels: BTreeMap<_, &String> = BTreeMap::new();
    let relabelled = runs.iter().any(|r| {
        let print = r.bench.as_ref().and_then(|b| b.heldout_labels.as_ref());
        print.is_some_and(|p| *labels.entry((&r.classes, &r.rename)).or_insert(p) != p)
    });
    if relabelled {
        return (
            false,
            vec![
                "the runs were not all scored on the same held-out images and labels (labels were \
                 changed between them, or a run was scored on fewer images), so their AP is not \
                 comparable; queue the comparison again"
                    .into(),
            ],
        );
    }
    let mut warnings = Vec::new();
    if !known.is_empty() && known.len() < prints.len() {
        let names: Vec<&str> = prints
            .iter()
            .filter(|(_, f)| f.is_none())
            .map(|(n, _)| *n)
            .collect();
        warnings.push(format!(
            "{} recorded no held-out fingerprint (an older version): the held-out frames may \
             differ",
            names.join(", ")
        ));
    }
    (true, warnings)
}

/// The warnings on settings that differ between the runs, in this order: classes, merges,
/// untrained classes, ignore mode, empty-frame share, static cap, threshold, balancing, AP
/// classes, selection classes, workers, selection metric. Each set of values is told apart on
/// the values themselves, except the empty-frame share (as printed, whole percent); balancing
/// and the selection metric warn when any run differs from the first, even when their texts
/// read the same.
fn setting_warnings(runs: &[CompareRun]) -> Vec<String> {
    let mut w = Vec::new();
    let Some(first) = runs.first() else {
        return w;
    };
    let known = runs.iter().map(|r| &r.classes).filter(|c| !c.is_empty());
    if distinct(known).len() > 1 {
        w.push("the runs train different classes: AP is averaged over different classes".into());
    }
    if runs.iter().any(|r| r.rename != first.rename) {
        w.push(rename_warning(runs));
    }
    if runs.iter().any(|r| r.excluded != first.excluded) {
        w.push(
            "the runs treat objects of untrained classes differently (background / frame left \
             out)"
                .into(),
        );
    }
    let modes: Vec<String> = distinct(runs.iter().filter_map(|r| r.ignore))
        .iter()
        .map(|m| m.as_str().to_string())
        .collect();
    warn_if_mixed(&mut w, &modes, |l| {
        format!(
            "the runs treat frames with an unsure or too-small object differently ({l}): their \
             training and validation frames differ, so AP differences may come from that"
        )
    });
    let shares = distinct(
        runs.iter()
            .filter_map(|r| r.negative_share)
            .map(|n| format!("{:.0}%", n * 100.0)),
    );
    warn_if_mixed(&mut w, &shares, |l| {
        format!(
            "the runs keep different shares of empty training frames ({l}): their training frames differ, so differences in false alerts may come from that"
        )
    });
    let caps: Vec<String> = distinct(runs.iter().filter_map(|r| r.static_cap))
        .iter()
        .map(|n| {
            if *n == 0 {
                "off".to_string()
            } else {
                n.to_string()
            }
        })
        .collect();
    warn_if_mixed(&mut w, &caps, |l| {
        format!(
            "the runs cap static objects differently ({l}): their training frames differ, so AP differences may come from that"
        )
    });
    let thresholds: Vec<String> = distinct(
        runs.iter()
            .filter_map(|r| r.bench.as_ref().and_then(|b| b.threshold)),
    )
    .iter()
    .map(|t| format!("{t:.2}"))
    .collect();
    warn_if_mixed(&mut w, &thresholds, |l| {
        format!(
            "the runs were benchmarked at different confidence thresholds ({l}): their recall \
             and false alerts are not comparable"
        )
    });
    if runs.iter().any(|r| r.balance != first.balance) {
        let kinds = distinct(runs.iter().map(|r| r.balance.describe()));
        w.push(format!(
            "the runs balance their training frames differently ({}): AP differences may come \
             from the balancing",
            kinds.join(" / ")
        ));
    }
    // The classes each run's AP averages (only runs that recorded them).
    let bases = distinct(
        runs.iter()
            .filter_map(|r| r.bench.as_ref().and_then(|b| b.ap_basis.as_ref()))
            .map(|b| {
                let mut names = b.classes.clone();
                names.sort();
                names.join(", ")
            }),
    );
    warn_if_mixed(&mut w, &bases, |l| {
        format!(
            "the runs' AP averages different classes ({l}): a class counts in the average only \
             with at least {} held-out objects, so their AP columns are not comparable",
            crate::benchmark::metrics::MIN_CLASS_GT
        )
    });
    let picked = distinct(runs.iter().map(|r| {
        r.select_classes
            .as_ref()
            .map_or_else(|| "every class".to_string(), |c| c.join(", "))
    }));
    warn_if_mixed(&mut w, &picked, |l| {
        format!(
            "the runs picked their best epoch over different classes ({l}): a class counts only \
             with at least {} validation boxes, so their best epochs were chosen on different \
             evidence",
            crate::benchmark::metrics::MIN_CLASS_GT
        )
    });
    // Each worker draws its own random augmentations: the same seed with another count is not
    // the same run.
    let counts: Vec<String> = distinct(runs.iter().filter_map(|r| r.workers))
        .iter()
        .map(u32::to_string)
        .collect();
    warn_if_mixed(&mut w, &counts, |l| {
        format!(
            "the runs used different numbers of data loader workers ({l}): each worker draws its \
             own random augmentations, so even the same seed trained on other images; small AP \
             differences may come from that"
        )
    });
    if runs.iter().any(|r| r.select_metric != first.select_metric) {
        let names = distinct(runs.iter().map(|r| r.select_metric.short()));
        w.push(format!(
            "the runs picked their best epoch by different metrics ({}): AP differences may come \
             from that choice",
            names.join(" / ")
        ));
    }
    w
}

/// "the runs merge classes differently (truck → car on 1 of 2, ...)": each merge not every run
/// makes, in first-seen order.
fn rename_warning(runs: &[CompareRun]) -> String {
    let seen = distinct(runs.iter().flat_map(|r| r.rename.iter()));
    let parts: Vec<String> = seen
        .iter()
        .filter_map(|(from, to)| {
            let n = runs
                .iter()
                .filter(|r| r.rename.get(*from) == Some(*to))
                .count();
            (n < runs.len()).then(|| {
                let to = if to.is_empty() {
                    "dropped"
                } else {
                    to.as_str()
                };
                format!("{from} \u{2192} {to} on {n} of {}", runs.len())
            })
        })
        .collect();
    format!("the runs merge classes differently ({})", parts.join(", "))
}

/// Whether the random-picks column shows (every benchmarked run has enough), and the warning
/// when the runs' pick counts differ (the exports marked other frames as picks; the frames
/// themselves are the fingerprint's).
fn random_picks(rows: &[Row], runs: &[CompareRun]) -> (bool, Option<String>) {
    let picks: Vec<Option<SubsetScore>> = rows
        .iter()
        .zip(runs)
        .filter(|(_, r)| r.bench.is_some())
        .map(|(row, _)| row.random.clone())
        .collect();
    let shown = !picks.is_empty()
        && picks
            .iter()
            .all(|p| p.as_ref().is_some_and(|p| p.images >= MIN_RANDOM_HELDOUT));
    let counts: Vec<String> = distinct(picks.iter().flatten().map(|p| p.images))
        .iter()
        .map(usize::to_string)
        .collect();
    let warning = (counts.len() > 1).then(|| {
        format!(
            "the runs have different numbers of random picks among their held-out frames ({}): \
             the label files changed between their exports, so their random-pick scores are not \
             comparable; queue the comparison again",
            counts.join(" / ")
        )
    });
    (shown, warning)
}

/// Column id -> the best run row of each column ([`COLUMNS`]; ties: the first; `random` only
/// when `random_column`).
fn best_per_column(rows: &[Row], random_column: bool) -> BTreeMap<String, usize> {
    let mut out = BTreeMap::new();
    for (col, better) in COLUMNS {
        if col == "random" && !random_column {
            continue;
        }
        let lower = better == Better::Lower;
        let mut best: Option<(usize, f64)> = None;
        for (i, r) in rows.iter().enumerate() {
            let Some(v) = value(r, col) else { continue };
            let better = match best {
                None => true,
                Some((_, b)) if lower => v < b,
                Some((_, b)) => v > b,
            };
            if better {
                best = Some((i, v));
            }
        }
        if let Some((i, _)) = best {
            out.insert(col.to_string(), i);
        }
    }
    out
}

/// One routed row per model with a benchmarked day run and night (or IR) run: the day run's day
/// AP beside the night run's night / IR AP.
fn routed_rows(runs: &[CompareRun]) -> Vec<Row> {
    let models = distinct(runs.iter().map(|r| r.model.as_str()));
    let mut out = Vec::new();
    for m in models {
        let of_model = || {
            runs.iter()
                .filter(move |r| r.model == m && r.bench.is_some())
        };
        let day = of_model().find(|r| r.scene == SceneFilter::DAY);
        let night = of_model()
            .find(|r| r.scene == SceneFilter::NIGHT_IR)
            .or_else(|| of_model().find(|r| r.scene.is_night()));
        let (Some(d), Some(n)) = (day, night) else {
            continue;
        };
        let (dr, nr) = (row_of(d), row_of(n));
        out.push(Row {
            name: format!("{} + {}", d.name, n.name),
            model: m.to_string(),
            scene: format!("day + {} routed", n.scene),
            routed: true,
            seed: None,
            best_epoch: None,
            stopped_epoch: None,
            select_metric: None,
            day: dr.day,
            night: nr.night,
            ir: nr.ir,
            all: Cell::default(),
            in_scope: None,
            ms_p50: None,
            threshold: None,
            person_recall: None,
            vehicle_recall: None,
            false_alerts: None,
            person_false_alerts: None,
            random: None,
        });
    }
    out
}

fn fmt_ap(v: Option<f64>) -> String {
    v.map_or_else(|| "-".into(), |v| format!("{v:.3}"))
}

impl Comparison {
    /// A plain-text table (the CLI): AP50-95 per scene (`*` = best of the column), in-scope AP,
    /// AP50-95 on the random picks (with [`Comparison::random_column`]), p50 time, then the
    /// warnings.
    pub fn render_text(&self) -> String {
        let best = |i: usize, col: &str| self.best_per_column.get(col) == Some(&i);
        // The random picks' column goes after `in-scope` when shown.
        const RANDOM_AT: usize = 9;
        let with_random = |mut cells: Vec<String>, random: String| {
            if self.random_column {
                cells.insert(RANDOM_AT, random);
            }
            cells
        };
        let header = [
            "run",
            "model",
            "scene",
            "epochs",
            "day",
            "night",
            "ir",
            "all",
            "in-scope",
            "p50 ms",
            "person R",
            "vehicle R",
            "false alerts",
            "person FA",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let mut table: Vec<Vec<String>> = vec![with_random(header, "random".into())];
        for (i, r) in self.rows.iter().enumerate() {
            let mark = |col: &str| if !r.routed && best(i, col) { "*" } else { "" };
            let ap = |col: &str, v: Option<f64>| format!("{}{}", fmt_ap(v), mark(col));
            let recall = |col: &str, v: Option<f64>| {
                v.map_or_else(|| "-".into(), |v| format!("{v:.2}{}", mark(col)))
            };
            let by = r.selected_by();
            let epochs = match (r.best_epoch, r.stopped_epoch) {
                (Some(b), Some(s)) => format!("best {b}{by}/{s}"),
                (Some(b), None) => format!("best {b}{by}"),
                (None, Some(s)) => format!("{s}"),
                (None, None) => "-".into(),
            };
            let ms = r
                .ms_p50
                .map_or_else(|| "-".into(), |v| format!("{v:.1}{}", mark("ms_p50")));
            let alerts = r.false_alerts.map_or_else(
                || "-".into(),
                |f| format!("{}{}", f.text(), mark("false_alerts")),
            );
            let person_alerts = r.person_false_alerts.map_or_else(
                || "-".into(),
                |f| format!("{}{}", f.text(), mark("person_false_alerts")),
            );
            let name = match r.seed {
                Some(seed) => format!("{} (seed {seed})", r.name),
                None => r.name.clone(),
            };
            let random = ap("random", r.random.as_ref().and_then(|s| s.ap50_95));
            table.push(with_random(
                vec![
                    name,
                    r.model.clone(),
                    r.scene.clone(),
                    epochs,
                    ap("day", r.day.ap50_95),
                    ap("night", r.night.ap50_95),
                    ap("ir", r.ir.ap50_95),
                    ap("all", r.all.ap50_95),
                    fmt_ap(r.in_scope),
                    ms,
                    recall("person_recall", r.person_recall),
                    recall("vehicle_recall", r.vehicle_recall),
                    alerts,
                    person_alerts,
                ],
                random,
            ));
        }
        for sm in &self.seed_summaries {
            let ap = |col: &str| {
                sm.columns.get(col).map_or_else(
                    || "-".into(),
                    |s| format!("{:.3} ({:.3}-{:.3})", s.mean, s.min, s.max),
                )
            };
            let recall = |col: &str| {
                sm.columns.get(col).map_or_else(
                    || "-".into(),
                    |s| format!("{:.2} ({:.2}-{:.2})", s.mean, s.min, s.max),
                )
            };
            let pct = |col: &str| {
                sm.columns.get(col).map_or_else(
                    || "-".into(),
                    |s| {
                        format!(
                            "{:.0}% ({:.0}-{:.0}%)",
                            s.mean * 100.0,
                            s.min * 100.0,
                            s.max * 100.0
                        )
                    },
                )
            };
            let ms = sm.columns.get("ms_p50").map_or_else(
                || "-".into(),
                |s| format!("{:.1} ({:.1}-{:.1})", s.mean, s.min, s.max),
            );
            table.push(with_random(
                vec![
                    sm.label.clone(),
                    sm.model.clone(),
                    sm.scene.clone(),
                    "-".into(),
                    ap("day"),
                    ap("night"),
                    ap("ir"),
                    ap("all"),
                    "-".into(),
                    ms,
                    recall("person_recall"),
                    recall("vehicle_recall"),
                    pct("false_alerts"),
                    pct("person_false_alerts"),
                ],
                ap("random"),
            ));
        }
        let widths: Vec<usize> = (0..table.first().map_or(0, Vec::len))
            .map(|k| {
                table
                    .iter()
                    .map(|row| row.get(k).map_or(0, |c| c.chars().count()))
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        let mut out = String::from("Held-out AP50-95 per scene");
        let mut thresholds: Vec<f32> = self.rows.iter().filter_map(|r| r.threshold).collect();
        thresholds.dedup();
        match thresholds.as_slice() {
            [] => {}
            [t] => out.push_str(&format!(
                "; recall and false alerts (empty frames that alert; person FA: frames without a \
                 person that alert for one) at {t:.2}"
            )),
            _ => out.push_str(
                "; recall and false alerts (empty frames that alert; person FA: frames without a \
                 person that alert for one) at each run's threshold",
            ),
        }
        out.push_str(" (* = best)\n");
        for row in &table {
            let line: Vec<String> = row
                .iter()
                .zip(&widths)
                .map(|(c, w)| format!("{c:<w$}"))
                .collect();
            out.push_str(line.join("  ").trim_end());
            out.push('\n');
        }
        for w in &self.warnings {
            out.push_str(&format!("warning: {w}\n"));
        }
        out
    }
}

#[cfg(test)]
mod tests;
