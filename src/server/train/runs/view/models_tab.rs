//! The Models tab ([`ModelsTab`]): the current default's line ([`CurrentDefault`]) and the finished
//! runs that made a model ([`result_items`]), in groups whose held-out scores compare
//! ([`result_groups`]). Its Comparison cards are [`super::compare`].

use super::TrainPage;
use super::compare::{CompareCard, ap_text, compare_cards};
use super::run_row::{RunFiles, warnings_of};
use crate::training::job::BenchSummary;
use crate::training::retry::sizes::PageSizes;
use crate::training::service::{RunRecord, RunState};
use crate::training::{bench, compare};
use askama::Template;
use std::collections::BTreeMap;

pub(super) struct ResultRow {
    pub(super) id: String,
    pub(super) name: String,
    pub(super) family: String,
    pub(super) license: String,
    pub(super) classes: String,
    /// "merged: truck \u{2192} car" (empty without merges).
    pub(super) merges: String,
    pub(super) benchmark: String,
    /// `/benchmark/compare?set=...`: Compare on the run's held-out images.
    pub(super) compare_href: String,
    /// The new model and the current default on the same frames, in words.
    pub(super) compare: String,
    /// It was compared with the default it had when it trained (else Details points at the
    /// Benchmark page).
    pub(super) compared: bool,
    /// The share of the benchmark that is its own training frames, in words (empty: none).
    pub(super) trained_on: String,
    /// It is the default model now.
    pub(super) is_default: bool,
    /// The configured `default_model` names this model's entry, which is disabled (nothing
    /// serves as it: "default (disabled)").
    pub(super) default_disabled: bool,
    /// What else it serves: "night model of IPcam", "verifier of IPcam" (the row's chips).
    pub(super) roles: Vec<String>,
    /// "12.3 ms · GPU": its benchmark's median time per image and the device it ran on (a dash
    /// without a benchmark).
    pub(super) speed: String,
    pub(super) finished: String,
    pub(super) in_config: bool,
    pub(super) warnings: Vec<String>,
    pub(super) files: RunFiles,
    /// The Remove button's confirmation.
    pub(super) confirm: String,
    /// Held-out person recall, vehicle recall and AP50-95 on every held-out frame (a dash
    /// without a benchmark): the sortable columns beside the sentence.
    pub(super) person_r: String,
    pub(super) vehicle_r: String,
    pub(super) ap: String,
    /// Its place in its group's Best first order ([`compare::best_order_by`], `data-best`).
    pub(super) best: usize,
}

/// Runs whose held-out scores compare: the same held-out frames
/// ([`BenchSummary::heldout_fingerprint`]), trained classes and class merges.
type HeldoutKey = (String, Vec<String>, BTreeMap<String, String>);

/// [`HeldoutKey`] of a finished run; None without a benchmark or a fingerprint (a run of an
/// older version): such a run compares with nothing and is a group of its own.
fn heldout_key(r: &RunRecord) -> Option<HeldoutKey> {
    let fp = r.benchmark.as_ref()?.heldout_fingerprint.clone()?;
    let classes = r.output.as_ref()?.classes.clone();
    Some((fp, classes, r.request.rename.clone()))
}

/// One group of the Models tab's results list: the runs of one [`HeldoutKey`] (or one run
/// that compares with nothing), best first.
pub(super) struct ResultGroup {
    /// The group's header row ("3 runs scored on the same held-out frames (set 3f2a1c...)").
    pub(super) head: String,
    pub(super) rows: Vec<ResultRow>,
}

/// One finished run for [`result_groups`].
pub(super) struct GroupItem {
    pub(super) key: Option<HeldoutKey>,
    pub(super) benchmarked: bool,
    /// [`BenchSummary::heldout_labels`].
    pub(super) labels: Option<String>,
    pub(super) keys: compare::BestKeys,
    pub(super) row: ResultRow,
}

/// What a group's head adds when its runs were not all scored on the same images and labels, or when
/// that is not known of some. The group's key names the whole held-out set: not its labels, nor that an
/// image limit (`benchmark.max_images_per_dataset`, the most images of one benchmark) scored fewer of
/// its frames. Nothing when it is known of none (every run is of a version before 0.3.1): a line on
/// every old group would say nothing new.
fn labels_note(items: &[GroupItem]) -> &'static str {
    let mut known: Vec<&str> = items.iter().filter_map(|i| i.labels.as_deref()).collect();
    let missing = known.len() < items.len();
    known.sort_unstable();
    known.dedup();
    match known.len() {
        0 => "",
        1 if !missing => "",
        1 => {
            ". Some of these runs did not record the labels they were scored on (an older version): \
             if labels were changed since, or a run was scored on fewer of these frames, the order may \
             not be right"
        }
        _ => {
            ". But labels were changed between the runs, or a run was scored on fewer of these frames, \
             so the order may not be right"
        }
    }
}

/// The results list in groups of runs whose held-out scores compare (`items` newest first): the
/// groups in the order of their newest run, each best first ([`compare::best_order_by`]: person
/// R, vehicle R, AP50-95; equal ones newest first), `best` set to the place in the group.
pub(super) fn result_groups(items: Vec<GroupItem>) -> Vec<ResultGroup> {
    let mut groups: Vec<(Option<HeldoutKey>, bool, Vec<GroupItem>)> = Vec::new();
    for it in items {
        match groups.iter_mut().find(|g| g.0.is_some() && g.0 == it.key) {
            Some(g) => g.2.push(it),
            None => groups.push((it.key.clone(), it.benchmarked, vec![it])),
        }
    }
    // A held-out set two groups share (other classes or merges) names what differs.
    let shared = |fp: &str| {
        groups
            .iter()
            .filter(|g| g.0.as_ref().is_some_and(|k| k.0 == fp))
            .count()
            > 1
    };
    let heads: Vec<String> = groups
        .iter()
        .map(|(key, benchmarked, items)| match key {
            Some((fp, classes, rename)) => {
                let short: String = fp.chars().take(6).collect();
                let n = items.len();
                let mut head = if n == 1 {
                    format!("1 run scored on its held-out frames (set {short}\u{2026})")
                } else {
                    format!("{n} runs scored on the same held-out frames (set {short}\u{2026})")
                };
                if shared(fp) {
                    head.push_str(&format!(", classes {}", classes.join(", ")));
                    let merges = merges_text(rename);
                    if !merges.is_empty() {
                        head.push_str(&format!(" ({merges})"));
                    }
                }
                head.push_str(labels_note(items));
                head
            }
            None if *benchmarked => "Scored before held-out sets were recorded (an older \
                                     version): compares with no other run"
                .to_string(),
            None => "No held-out score yet".to_string(),
        })
        .collect();
    groups
        .into_iter()
        .zip(heads)
        .map(|((_, _, items), head)| {
            let keys: Vec<compare::BestKeys> = items.iter().map(|i| i.keys).collect();
            let order = compare::best_order_by(&keys);
            let mut slots: Vec<Option<GroupItem>> = items.into_iter().map(Some).collect();
            let rows = order
                .into_iter()
                .enumerate()
                .filter_map(|(place, i)| {
                    let mut row = slots.get_mut(i)?.take()?.row;
                    row.best = place + 1;
                    Some(row)
                })
                .collect();
            ResultGroup { head, rows }
        })
        .collect()
}

/// A recall as the Models tab shows it (`0.39`; a dash when unknown).
fn recall_text(v: Option<f64>) -> String {
    v.filter(|v| v.is_finite())
        .map_or_else(|| "\u{2014}".into(), |v| format!("{v:.2}"))
}

/// The Models tab (`train/models.html`).
#[derive(Template)]
#[template(path = "train/models.html")]
pub(in crate::server) struct ModelsTab {
    pub(super) shared: TrainPage,
    /// Finished runs in groups whose held-out scores compare ([`result_groups`]).
    results: Vec<ResultGroup>,
    /// Day / night / mixed comparisons of runs queued together, the latest first.
    comparisons: Vec<CompareCard>,
    models: Vec<String>,
    default_model: String,
    /// The card's first line: the default model and what serves it.
    pub(super) current: CurrentDefault,
    /// The last default switch, while it can be reverted.
    revert: Option<crate::training::switch::RevertView>,
    /// `{model: verifier}` as JSON: the Use card's confirm names the one replaced.
    verifiers: String,
}

/// The Models card's "Current default: ..." line: the model serving `/v1/vision/detection`
/// (`Config::effective_default_index`), and the configured `default_model` when that is not it.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct CurrentDefault {
    /// The model that serves, empty when no model is enabled.
    pub(super) name: String,
    /// The configured `default_model` when it does not serve (disabled or not in the config),
    /// else empty; `configured_state` says which ("disabled", "not in the config").
    pub(super) configured: String,
    pub(super) configured_state: &'static str,
    /// No model is enabled and no `default_model` is set: nothing is served.
    pub(super) idle: bool,
    /// Its night model and verifier, empty when none.
    pub(super) night: String,
    pub(super) verifier: String,
    /// Its results on the Benchmark page's Compare step, empty when it has none.
    pub(super) bench_href: String,
    /// Without results: its earlier runs on the Benchmark page's History step and how many
    /// ("3 earlier runs"), empty when history keeps none either ([`CurrentDefault::with_history`]).
    pub(super) history_href: String,
    pub(super) history_runs: String,
}

impl CurrentDefault {
    /// The default of `config`; `benchmarked` says whether a (normalized) name has results.
    fn of(config: &crate::config::Config, benchmarked: impl Fn(&str) -> bool) -> Self {
        // The configured default, when it is not what serves (raw name in, as every lookup).
        let (configured, configured_state) = match config.default_model.as_deref() {
            Some(d) => match config.model(d) {
                Some(m) if m.enabled => (String::new(), ""),
                Some(m) => (m.effective_name(), "disabled"),
                None => (d.to_string(), "not in the config"),
            },
            None => (String::new(), ""),
        };
        let Some(m) = config
            .effective_default_index()
            .and_then(|i| config.models.get(i))
        else {
            return Self {
                idle: configured.is_empty() && !config.models.is_empty(),
                configured,
                configured_state,
                ..Self::default()
            };
        };
        let name = m.effective_name();
        Self {
            configured,
            configured_state,
            idle: false,
            night: m.night_model.clone().unwrap_or_default(),
            verifier: crate::training::switch::verifiers(config)
                .remove(&name)
                .unwrap_or_default(),
            bench_href: if benchmarked(&crate::model::name::normalize_name(&name)) {
                format!(
                    "/benchmark/compare?model={}",
                    crate::server::form::encode_uri_component(&name)
                )
            } else {
                String::new()
            },
            name,
            ..Self::default()
        }
    }

    /// The line's third state: a default without results whose runs `benchmark-history.json`
    /// still keeps (`history` gives the file's name for it and its run count) links them instead
    /// of saying it was never benchmarked.
    pub(super) fn with_history(
        mut self,
        history: impl Fn(&str) -> Option<(String, usize)>,
    ) -> Self {
        if self.name.is_empty() || !self.bench_href.is_empty() {
            return self;
        }
        if let Some((key, runs)) = history(&self.name) {
            self.history_href = format!(
                "/benchmark/history?model={}",
                crate::server::form::encode_uri_component(&key)
            );
            self.history_runs = if runs == 1 {
                "1 earlier run".to_string()
            } else {
                format!("{runs} earlier runs")
            };
        }
        self
    }
}

/// The Benchmark's Compare step on the images a run was benchmarked on: its held-out set comes
/// first in `datasets`. Without a benchmark the step opens on its default set.
pub(in crate::server::train::runs) fn compare_href(b: Option<&BenchSummary>) -> String {
    match b.and_then(|b| b.datasets.first()) {
        Some(set) => format!(
            "/benchmark/compare?set={}",
            crate::server::form::encode_uri_component(set)
        ),
        None => "/benchmark/compare".to_string(),
    }
}

pub(in crate::server::train::runs) fn bench_text(
    b: Option<&BenchSummary>,
    err: Option<&str>,
) -> String {
    match (b, err) {
        (Some(b), _) => {
            let mut s = format!(
                "AP50 {}{} \u{b7} {} on {} \u{b7} {} images ({})",
                b.ap50.map_or_else(|| "n/a".into(), |a| format!("{a:.3}")),
                b.ap_basis
                    .as_ref()
                    .filter(|_| b.ap50.is_some())
                    .map_or_else(String::new, basis_short),
                b.ms_p50
                    .map_or_else(|| "?".into(), |m| format!("{m:.1} ms")),
                b.device.as_deref().unwrap_or("?"),
                b.images,
                b.datasets.join(", ")
            );
            // AP50-95 per scene of the held-out frames, and over the scenes it trained on.
            let scenes: Vec<String> = ["day", "night", "ir"]
                .iter()
                .filter_map(|k| {
                    let a = b.by_scene.get(*k).filter(|a| a.images > 0)?;
                    Some(format!("{} {}", scene_name(k), ap_text(a.ap50_95)))
                })
                .collect();
            if !scenes.is_empty() {
                s.push_str(&format!(" \u{b7} AP50-95 {}", scenes.join(" / ")));
            }
            if let Some(a) = b.in_scope.as_ref().and_then(|a| a.ap50_95) {
                s.push_str(&format!(" \u{b7} in scope {a:.3}"));
            }
            // Alerting at the configured threshold (only the figures present).
            let mut alerting = Vec::new();
            if let Some(r) = b.person_recall.filter(|r| r.is_finite()) {
                alerting.push(format!("person recall {r:.2}"));
            }
            if let Some(r) = b.vehicle_recall.filter(|r| r.is_finite()) {
                alerting.push(format!("vehicle recall {r:.2}"));
            }
            if let (Some(a), Some(e)) = (b.empty_frame_alerts, b.empty_frames.filter(|e| *e > 0)) {
                alerting.push(format!("false alerts {a}/{e} empty frames"));
            }
            if let (Some(a), Some(f)) = (
                b.person_false_alerts,
                b.person_free_frames.filter(|f| *f > 0),
            ) {
                alerting.push(format!("person alerts {a}/{f} frames without a person"));
            }
            if !alerting.is_empty() {
                s.push_str(&format!(" \u{b7} {}", alerting.join(" \u{b7} ")));
                if let Some(t) = b.threshold {
                    s.push_str(&format!(" @ {t:.2}"));
                }
            }
            s
        }
        (None, Some(e)) => format!("benchmark failed: {e}"),
        (None, None) => "no held-out score".into(),
    }
}

/// ` (car, person)`: the classes an AP averages, or ` (every class: none had 20 objects)`.
fn basis_short(b: &crate::benchmark::metrics::ApBasis) -> String {
    if b.fell_back {
        format!(" ({})", b.describe())
    } else {
        format!(" ({})", b.classes.join(", "))
    }
}

/// `day`, `night`, `IR`.
fn scene_name(k: &str) -> &str {
    if k == "ir" { "IR" } else { k }
}

/// The Models tab; `benchmarked` says whether a model (by normalized name) has saved benchmark
/// results, `sizes` what the runs' files take.
pub(super) fn models_tab(
    page: TrainPage,
    config: &crate::config::Config,
    all: &[RunRecord],
    benchmarked: impl Fn(&str) -> bool,
    sizes: &PageSizes<'_>,
) -> ModelsTab {
    let names: Vec<String> = config.models.iter().map(|m| m.effective_name()).collect();
    let current = crate::training::switch::current_default(config).unwrap_or_default();
    let shown = CurrentDefault::of(config, benchmarked);
    let disabled_default = if shown.configured_state == "disabled" {
        shown.configured.as_str()
    } else {
        ""
    };
    ModelsTab {
        shared: page,
        results: result_groups(result_items(
            all,
            &names,
            &current,
            disabled_default,
            &roles_of(config),
            sizes,
        )),
        comparisons: compare_cards(all),
        default_model: config
            .effective_default_index()
            .and_then(|i| config.models.get(i))
            .map(|m| m.effective_name())
            .unwrap_or_default(),
        current: shown,
        models: names,
        revert: crate::training::switch::revert_view(config),
        verifiers: serde_json::to_string(&crate::training::switch::verifiers(config))
            .unwrap_or_default(),
    }
}

/// What each configured model serves for others, by [`normalize_name`] of the name it is set
/// under (raw names in, as every config lookup): "night model of X",
/// "verifier of X" (the Models tab's chips).
fn roles_of(config: &crate::config::Config) -> BTreeMap<String, Vec<String>> {
    use crate::model::name::normalize_name;
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for m in config.models.iter().filter(|m| m.enabled) {
        let name = m.effective_name();
        if let Some(n) = &m.night_model {
            out.entry(normalize_name(n))
                .or_default()
                .push(format!("night model of {name}"));
        }
        if let Some(v) = &m.verify {
            out.entry(normalize_name(&v.model))
                .or_default()
                .push(format!("verifier of {name}"));
        }
    }
    out
}

/// "12.3 ms · GPU" of a benchmark: its median time per image and device; a dash without one.
fn speed_text(b: Option<&BenchSummary>) -> String {
    match b.and_then(|b| b.ms_p50.map(|m| (m, b.device.as_deref()))) {
        Some((m, Some(d))) => format!("{m:.1} ms \u{b7} {d}"),
        Some((m, None)) => format!("{m:.1} ms"),
        None => "\u{2014}".to_string(),
    }
}

/// The finished runs of `all` that installed a model, newest first, for [`result_groups`]:
/// `names` are the configured models, `current` the default model's name, `disabled_default`
/// the configured default's entry when it is disabled (else empty), `roles` what each serves for
/// others ([`roles_of`]); `sizes` is asked for the newest run first.
pub(super) fn result_items(
    all: &[RunRecord],
    names: &[String],
    current: &str,
    disabled_default: &str,
    roles: &BTreeMap<String, Vec<String>>,
    sizes: &PageSizes<'_>,
) -> Vec<GroupItem> {
    all.iter()
        .rev()
        .filter(|r| r.state == RunState::Done)
        .filter_map(|r| {
            let o = r.output.as_ref()?;
            let keys = compare::best_keys(r.benchmark.as_ref());
            let files = RunFiles::of(r, sizes);
            Some(GroupItem {
                key: heldout_key(r),
                benchmarked: r.benchmark.is_some(),
                labels: r.benchmark.as_ref().and_then(|b| b.heldout_labels.clone()),
                keys,
                row: ResultRow {
                    person_r: recall_text(keys[0]),
                    vehicle_r: recall_text(keys[1]),
                    ap: ap_text(keys[2]),
                    best: 0,
                    id: r.id.clone(),
                    name: o.name.clone(),
                    family: format!("{} ({})", r.request.recipe.label(), o.family),
                    license: o.license.clone(),
                    classes: o.classes.join(", "),
                    merges: merges_text(&r.request.rename),
                    benchmark: bench_text(r.benchmark.as_ref(), r.benchmark_error.as_deref()),
                    compare_href: compare_href(r.benchmark.as_ref()),
                    compare: bench::compare_text(r.benchmark.as_ref(), r.baseline.as_ref()),
                    compared: r.benchmark.is_some()
                        && r.baseline.as_ref().is_some_and(|b| b.summary.is_some()),
                    trained_on: r
                        .benchmark
                        .as_ref()
                        .and_then(|b| b.trained_on_share)
                        .and_then(bench::trained_chip)
                        .unwrap_or_default(),
                    is_default: names
                        .iter()
                        .any(|n| crate::model::name::same_model_name(n, &o.name))
                        && crate::model::name::same_model_name(&o.name, current),
                    default_disabled: !disabled_default.is_empty()
                        && crate::model::name::same_model_name(&o.name, disabled_default),
                    roles: roles
                        .get(&crate::model::name::normalize_name(&o.name))
                        .cloned()
                        .unwrap_or_default(),
                    speed: speed_text(r.benchmark.as_ref()),
                    finished: r
                        .finished
                        .as_deref()
                        .map(crate::clock::display_stored)
                        .unwrap_or_default(),
                    in_config: names
                        .iter()
                        .any(|n| crate::model::name::same_model_name(n, &o.name)),
                    warnings: warnings_of(r),
                    confirm: files.confirm(r),
                    files,
                },
            })
        })
        .collect()
}

/// "merged: truck -> car; dropped: tree" for the Models tab; empty without merges.
pub(in crate::server::train::runs) fn merges_text(rename: &BTreeMap<String, String>) -> String {
    let merged: Vec<String> = rename
        .iter()
        .filter(|(_, to)| !to.is_empty())
        .map(|(from, to)| format!("{from} \u{2192} {to}"))
        .collect();
    let dropped: Vec<&str> = rename
        .iter()
        .filter(|(_, to)| to.is_empty())
        .map(|(from, _)| from.as_str())
        .collect();
    let mut parts = Vec::new();
    if !merged.is_empty() {
        parts.push(format!("merged: {}", merged.join(", ")));
    }
    if !dropped.is_empty() {
        parts.push(format!("dropped: {}", dropped.join(", ")));
    }
    parts.join("; ")
}

#[cfg(test)]
mod tests;
